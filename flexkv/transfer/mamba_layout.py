"""Layer-packed Mamba host slots and same-layer transfer plans.

A Mamba host slot is one contiguous snapshot (``slot_stride == snapshot_bytes``)
so SSD and Mooncake can keep moving it as a single object.  Inside that
snapshot the default order is group-major: every local layer of group 0, then
every local layer of group 1.  A layer whose temporal state and conv state
live in different groups is therefore not one byte range, and a batch of slots
of that layer is a strided gather per group.

``layer_contiguous=True`` repacks the per-rank slice so each stage-local layer's
members sit in one contiguous span, while the slot as a whole stays one byte
range.  Stages are packed one after another.  Stage-local layer ids are not
comparable across PP stages (each stage renumbers from zero), so a layer id is
never merged across a stage boundary.

The legacy transfer kernel addresses a group as ``base + local_layer * stride``.
That formula is valid only when those offsets form an arithmetic sequence
(``stride_uniform``).  Otherwise each original layer is moved by one
explicit-offset kernel (``batched_layer_kernel``).

Block-id placement, relative to the data copy stream:

* ``copy`` — index H2D is queued on the data copy stream (historical CE path).
* ``index`` — index H2D is queued on a side stream; the data stream waits.
* ``host+copy`` — the batched kernel reads pinned slot ids in place; the small
  member-table H2D stays on the data stream.
* ``host+index`` — pinned slot ids, and the member-table H2D is on the side
  stream.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from flexkv.common.config import LayerGroupSpec
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.transfer.template import HostRegion, compile_host_regions, compile_stage_host_regions


@dataclass(frozen=True)
class MambaMemberLoc:
    """One state tensor inside one rank's slice of a slot."""
    group_index: int
    local_layer: int
    nbytes: int
    offset_in_layer: int
    offset_in_slot: int  # absolute, within the per-rank slice


@dataclass(frozen=True)
class MambaLayerSpan:
    """Members of one stage-local original layer."""
    original_layer: int
    stage_index: int
    offset_in_slot: int
    nbytes: int
    contiguous: bool
    members: Tuple[MambaMemberLoc, ...]


@dataclass(frozen=True)
class MambaSlotLayout:
    """Byte map of one host slot.  ``rank_bytes * tp_size == slot_stride``."""
    packing: str  # "group_major" or "layer_contiguous"
    slot_stride: int
    rank_bytes: int
    tp_size: int
    stride_uniform: bool
    layers: Tuple[MambaLayerSpan, ...]
    # One region per group, global group order.  The legacy kernel may use
    # these only when ``stride_uniform`` is true (or packing is group-major,
    # which always is).
    host_regions: Tuple[HostRegion, ...]


@dataclass(frozen=True)
class MambaLayerLaunch:
    """One kernel covering every slot in the batch for one stage-local layer.

    A non-batched plan emits one launch per member instead, which is the
    historical per-group granularity.  ``host_offset + member.offset_in_layer``
    equals ``member.offset_in_slot`` either way.
    """
    original_layer: int
    host_offset: int
    nbytes: int
    slot_stride: int
    rank_bytes: int
    members: Tuple[MambaMemberLoc, ...]
    index_placement: str


@dataclass(frozen=True)
class BatchRole:
    """How one already-built transfer request participates in a layer batch."""
    index: int
    role: str  # "leader", "covered", or "other"
    original_layer: int
    host_offset: int = 0
    nbytes: int = 0
    member_group_indices: Tuple[int, ...] = ()
    member_local_layers: Tuple[int, ...] = ()
    member_offsets_in_layer: Tuple[int, ...] = ()
    member_nbytes: Tuple[int, ...] = ()


def index_placement(*, batched_kernel: bool, index_off_copy_stream: bool) -> str:
    """Where slot-id / member-table bytes are prepared vs the data copy stream."""
    if batched_kernel and index_off_copy_stream:
        return "host+index"
    if batched_kernel:
        return "host+copy"
    if index_off_copy_stream:
        return "index"
    return "copy"


def _member_nbytes(group: LayerGroupSpec) -> int:
    if group.dtype is None:
        raise ValueError("Mamba layer packing requires LayerGroupSpec.dtype on every group")
    if group.compress_ratio != 1:
        raise ValueError("Mamba state groups are uncompressed (compress_ratio=1)")
    nbytes = group.num_kv_heads * group.head_size * group.dtype.itemsize
    if nbytes <= 0 or nbytes % 8 != 0:
        raise ValueError(
            "Mamba state rows must be a positive multiple of 8 bytes, "
            f"got {nbytes} for group heads={group.num_kv_heads} "
            f"head_size={group.head_size} dtype={group.dtype}"
        )
    return nbytes


def _stage_ranges(
    num_groups: int,
    stage_group_counts: Optional[Sequence[int]],
) -> List[Tuple[int, int]]:
    if not stage_group_counts:
        return [(0, num_groups)]
    counts = tuple(int(c) for c in stage_group_counts)
    if any(c < 0 for c in counts) or sum(counts) != num_groups:
        raise ValueError(
            f"stage_group_counts {counts} do not partition {num_groups} groups"
        )
    ranges: List[Tuple[int, int]] = []
    cursor = 0
    for count in counts:
        ranges.append((cursor, cursor + count))
        cursor += count
    return ranges


def _host_layout_for(groups: Sequence[LayerGroupSpec], tp_size: int) -> KVCacheLayout:
    return KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST,
        num_layer=1,
        num_block=1,
        tokens_per_block=1,
        num_head=1,
        head_size=1,
        kv_dim=1,
        num_kv_heads=max(2, tp_size),
        layer_groups=list(groups),
        tp_size=tp_size,
    )


def _spans_from_offsets(
    groups: Sequence[LayerGroupSpec],
    stage_group_counts: Optional[Sequence[int]],
    offset_of,  # (group_index, local_layer) -> int
) -> Tuple[MambaLayerSpan, ...]:
    """Group members that share a stage-local layer id.  Stages are not merged."""
    ranges = _stage_ranges(len(groups), stage_group_counts)
    spans: List[MambaLayerSpan] = []
    for stage_index, (start, end) in enumerate(ranges):
        buckets: Dict[int, List[MambaMemberLoc]] = {}
        for gi in range(start, end):
            group = groups[gi]
            nbytes = _member_nbytes(group)
            for local, orig in enumerate(group.layer_indices):
                buckets.setdefault(int(orig), []).append(MambaMemberLoc(
                    group_index=gi,
                    local_layer=local,
                    nbytes=nbytes,
                    offset_in_layer=0,  # filled once the span order is known
                    offset_in_slot=offset_of(gi, local),
                ))
        for orig in sorted(buckets):
            members = tuple(sorted(buckets[orig], key=lambda m: m.group_index))
            ordered = tuple(sorted(members, key=lambda m: m.offset_in_slot))
            cursor = ordered[0].offset_in_slot
            contiguous = True
            for member in ordered:
                if member.offset_in_slot != cursor:
                    contiguous = False
                    break
                cursor += member.nbytes
            base = ordered[0].offset_in_slot
            total = sum(m.nbytes for m in members)
            placed: List[MambaMemberLoc] = []
            for member in members:
                placed.append(MambaMemberLoc(
                    group_index=member.group_index,
                    local_layer=member.local_layer,
                    nbytes=member.nbytes,
                    offset_in_layer=member.offset_in_slot - base,
                    offset_in_slot=member.offset_in_slot,
                ))
            spans.append(MambaLayerSpan(
                original_layer=orig,
                stage_index=stage_index,
                offset_in_slot=base,
                nbytes=total,
                contiguous=contiguous,
                members=tuple(placed),
            ))
    return tuple(spans)


def _arithmetic_regions(
    groups: Sequence[LayerGroupSpec],
    spans: Sequence[MambaLayerSpan],
    slot_stride: int,
) -> Tuple[bool, Tuple[HostRegion, ...]]:
    """Legacy ``base + local * stride`` regions, if every group is arithmetic."""
    by_group: List[List[Optional[int]]] = [
        [None] * g.num_layers for g in groups
    ]
    nbytes_of = [_member_nbytes(g) for g in groups]
    for span in spans:
        for member in span.members:
            by_group[member.group_index][member.local_layer] = member.offset_in_slot
    uniform = True
    regions: List[HostRegion] = []
    for gi, group in enumerate(groups):
        offsets = by_group[gi]
        if any(off is None for off in offsets):
            raise RuntimeError(
                f"group {gi} is missing a packed offset for one of its local layers"
            )
        concrete = [int(off) for off in offsets]
        chunk = nbytes_of[gi]
        group_uniform = True
        if len(concrete) <= 1:
            stride = chunk
        else:
            stride = concrete[1] - concrete[0]
            group_uniform = stride > 0 and all(
                concrete[i] - concrete[0] == i * stride for i in range(len(concrete))
            )
            if not group_uniform:
                uniform = False
                stride = 0
        regions.append(HostRegion(
            group_index=gi,
            num_layers=group.num_layers,
            chunk_bytes=chunk,
            kv_stride=chunk,
            layer_stride=stride,
            block_stride=slot_stride,
            base_offset=concrete[0] if concrete else 0,
            # Owned bytes, not ``num_layers * layer_stride``: under layer
            # packing the stride jumps over other groups' bytes.
            span_bytes=group.num_layers * chunk,
        ))
    return uniform, tuple(regions)


def compile_mamba_slot_layout(
    layer_groups: Sequence[LayerGroupSpec],
    *,
    tp_size: int,
    layer_contiguous: bool,
    stage_group_counts: Optional[Sequence[int]] = None,
) -> MambaSlotLayout:
    """Byte map of one slot.  ``layer_contiguous=False`` matches group-major."""
    if tp_size <= 0:
        raise ValueError(f"tp_size must be positive, got {tp_size}")
    if not layer_groups:
        raise ValueError("Mamba slot layout requires at least one state group")
    groups = list(layer_groups)
    host_layout = _host_layout_for(groups, tp_size)
    group_major = compile_host_regions(groups, host_layout, 1, torch.uint8)
    slot_stride = int(host_layout.get_block_stride())
    rank_bytes = sum(region.span_bytes for region in group_major)
    if rank_bytes * tp_size != slot_stride:
        raise RuntimeError(
            f"Mamba rank slice {rank_bytes} * tp {tp_size} != slot stride {slot_stride}"
        )

    if not layer_contiguous:
        def group_major_at(gi: int, local: int) -> int:
            region = group_major[gi]
            return region.base_offset + local * region.layer_stride
        spans = _spans_from_offsets(groups, stage_group_counts, group_major_at)
        return MambaSlotLayout(
            packing="group_major",
            slot_stride=slot_stride,
            rank_bytes=rank_bytes,
            tp_size=tp_size,
            stride_uniform=True,
            layers=spans,
            host_regions=group_major,
        )

    # Layer-contiguous: pack each PP stage on its own, then concatenate.
    # Stage-local layer ids collide across stages and must not be merged.
    ranges = _stage_ranges(len(groups), stage_group_counts)
    cursor = 0
    placed: Dict[Tuple[int, int], int] = {}
    for start, end in ranges:
        buckets: Dict[int, List[Tuple[int, int, int]]] = {}
        for gi in range(start, end):
            nbytes = _member_nbytes(groups[gi])
            for local, orig in enumerate(groups[gi].layer_indices):
                buckets.setdefault(int(orig), []).append((gi, local, nbytes))
        for orig in sorted(buckets):
            for gi, local, nbytes in sorted(buckets[orig]):
                placed[(gi, local)] = cursor
                cursor += nbytes
    if cursor != rank_bytes:
        raise RuntimeError(
            f"layer-packed rank slice is {cursor} bytes, group-major slice is {rank_bytes}"
        )

    def packed_at(gi: int, local: int) -> int:
        return placed[(gi, local)]

    spans = _spans_from_offsets(groups, stage_group_counts, packed_at)
    if any(not span.contiguous for span in spans):
        raise RuntimeError("layer-contiguous packing produced a non-contiguous layer")
    uniform, regions = _arithmetic_regions(groups, spans, slot_stride)
    return MambaSlotLayout(
        packing="layer_contiguous",
        slot_stride=slot_stride,
        rank_bytes=rank_bytes,
        tp_size=tp_size,
        stride_uniform=uniform,
        layers=spans,
        host_regions=regions,
    )


def compile_mamba_stage_layout(
    all_layer_groups: Sequence[LayerGroupSpec],
    stage_group_slice: slice,
    *,
    tp_size: int,
    layer_contiguous: bool,
    stage_group_counts: Optional[Sequence[int]] = None,
) -> MambaSlotLayout:
    """One PP stage's view of a globally packed slot.

    Offsets stay in the full per-rank slice (so stage 1 does not restart at
    byte 0).  ``group_index`` is renumbered to be stage-local.  An empty stage
    keeps the full slot stride and has no layers.
    """
    full = compile_mamba_slot_layout(
        all_layer_groups,
        tp_size=tp_size,
        layer_contiguous=layer_contiguous,
        stage_group_counts=stage_group_counts,
    )
    start = 0 if stage_group_slice.start is None else stage_group_slice.start
    end = len(all_layer_groups) if stage_group_slice.stop is None else stage_group_slice.stop
    if start < 0 or end > len(all_layer_groups) or start > end:
        raise ValueError(f"bad Mamba stage slice [{start}:{end}]")

    def renumber(member: MambaMemberLoc) -> MambaMemberLoc:
        return MambaMemberLoc(
            group_index=member.group_index - start,
            local_layer=member.local_layer,
            nbytes=member.nbytes,
            offset_in_layer=member.offset_in_layer,
            offset_in_slot=member.offset_in_slot,
        )

    layers: List[MambaLayerSpan] = []
    for span in full.layers:
        owned = [m for m in span.members if start <= m.group_index < end]
        if not owned:
            continue
        if len(owned) != len(span.members):
            raise RuntimeError(
                f"layer {span.original_layer} on stage {span.stage_index} "
                "crosses a PP stage boundary"
            )
        layers.append(MambaLayerSpan(
            original_layer=span.original_layer,
            stage_index=span.stage_index,
            offset_in_slot=span.offset_in_slot,
            nbytes=span.nbytes,
            contiguous=span.contiguous,
            members=tuple(renumber(m) for m in span.members),
        ))
    regions = tuple(
        HostRegion(
            group_index=i,
            num_layers=region.num_layers,
            chunk_bytes=region.chunk_bytes,
            kv_stride=region.kv_stride,
            layer_stride=region.layer_stride,
            block_stride=region.block_stride,
            base_offset=region.base_offset,
            span_bytes=region.span_bytes,
        )
        for i, region in enumerate(full.host_regions[start:end])
    )
    stage_uniform = full.stride_uniform
    if layer_contiguous and regions:
        # A stage can be arithmetic even when another stage is not.  The
        # legacy kernel on this stage only needs *these* groups to be.
        stage_uniform = _stage_regions_are_uniform(regions, layers)
    return MambaSlotLayout(
        packing=full.packing,
        slot_stride=full.slot_stride,
        rank_bytes=full.rank_bytes,
        tp_size=full.tp_size,
        stride_uniform=stage_uniform if layer_contiguous else True,
        layers=tuple(layers),
        host_regions=regions,
    )


def _stage_regions_are_uniform(
    regions: Sequence[HostRegion],
    layers: Sequence[MambaLayerSpan],
) -> bool:
    by_group: List[List[Optional[int]]] = [
        [None] * region.num_layers for region in regions
    ]
    for span in layers:
        for member in span.members:
            by_group[member.group_index][member.local_layer] = member.offset_in_slot
    for gi, region in enumerate(regions):
        offsets = [int(off) for off in by_group[gi]]
        if len(offsets) <= 1:
            continue
        stride = offsets[1] - offsets[0]
        if stride <= 0 or any(offsets[i] - offsets[0] != i * stride for i in range(len(offsets))):
            return False
        if region.base_offset != offsets[0] or region.layer_stride != stride:
            return False
    return True


def compile_mamba_stage_host_regions(
    all_layer_groups: Sequence[LayerGroupSpec],
    stage_group_slice: slice,
    host_layout: KVCacheLayout,
    kv_dim: int,
    default_dtype: torch.dtype,
    *,
    layer_contiguous: bool,
    stage_group_counts: Optional[Sequence[int]] = None,
    block_stride_bytes: Optional[int] = None,
    allow_empty: bool = False,
) -> Tuple[HostRegion, ...]:
    """Host regions for one stage.  Flag off matches ``compile_stage_host_regions``."""
    if not layer_contiguous:
        return compile_stage_host_regions(
            all_layer_groups,
            stage_group_slice,
            host_layout,
            kv_dim,
            default_dtype,
            block_stride_bytes=block_stride_bytes,
            allow_empty=allow_empty,
        )
    layout = compile_mamba_stage_layout(
        all_layer_groups,
        stage_group_slice,
        tp_size=host_layout.tp_size,
        layer_contiguous=True,
        stage_group_counts=stage_group_counts,
    )
    if not layout.host_regions:
        if allow_empty:
            return ()
        raise ValueError(
            f"PP stage group slice {stage_group_slice} selects no Mamba host region"
        )
    if not layout.stride_uniform:
        raise ValueError(
            "this Mamba stage is not stride-uniform; transfer it with the "
            "batched layer kernel rather than legacy host regions"
        )
    return layout.host_regions


def plan_mamba_layer_launches(
    layout: MambaSlotLayout,
    *,
    batched: bool,
    index_off_copy_stream: bool,
) -> Tuple[MambaLayerLaunch, ...]:
    """One launch per original layer (batched) or per member (legacy granularity)."""
    placement = index_placement(
        batched_kernel=batched,
        index_off_copy_stream=index_off_copy_stream,
    )
    if batched:
        if layout.packing != "layer_contiguous":
            raise ValueError(
                "batched Mamba layer kernel requires layer-contiguous host slots"
            )
        if any(not span.contiguous for span in layout.layers):
            raise ValueError("batched Mamba layer kernel requires contiguous per-layer spans")
        return tuple(
            MambaLayerLaunch(
                original_layer=span.original_layer,
                host_offset=span.offset_in_slot,
                nbytes=span.nbytes,
                slot_stride=layout.slot_stride,
                rank_bytes=layout.rank_bytes,
                members=span.members,
                index_placement=placement,
            )
            for span in layout.layers
            if span.members
        )
    launches: List[MambaLayerLaunch] = []
    for span in layout.layers:
        for member in span.members:
            alone = MambaMemberLoc(
                group_index=member.group_index,
                local_layer=member.local_layer,
                nbytes=member.nbytes,
                offset_in_layer=0,
                offset_in_slot=member.offset_in_slot,
            )
            launches.append(MambaLayerLaunch(
                original_layer=span.original_layer,
                host_offset=member.offset_in_slot,
                nbytes=member.nbytes,
                slot_stride=layout.slot_stride,
                rank_bytes=layout.rank_bytes,
                members=(alone,),
                index_placement=placement,
            ))
    return tuple(launches)


def batch_roles_for_requests(
    pool_names: Sequence[str],
    milestones: Sequence[int],
    layout: MambaSlotLayout,
) -> Tuple[BatchRole, ...]:
    """Mark the first Mamba request of each original layer as the batch leader.

    Later Mamba requests of that layer are covered by the leader's kernel and
    must not launch a second copy.  Other pools are left as ``other``.
    """
    if len(pool_names) != len(milestones):
        raise ValueError("pool_names and milestones differ in length")
    by_layer = {span.original_layer: span for span in layout.layers}
    if len(by_layer) != len(layout.layers):
        raise ValueError(
            "batch roles need one stage's layout; original layer ids collide across PP stages"
        )
    first: Dict[int, int] = {}
    counts: Dict[int, int] = {}
    for index, (pool, milestone) in enumerate(zip(pool_names, milestones)):
        if pool != "MAMBA":
            continue
        if milestone not in by_layer:
            raise ValueError(
                f"Mamba request for original layer {milestone} has no packed span"
            )
        counts[milestone] = counts.get(milestone, 0) + 1
        first.setdefault(milestone, index)
    for milestone, count in counts.items():
        expected = len(by_layer[milestone].members)
        if count != expected:
            raise ValueError(
                f"original layer {milestone} has {count} Mamba requests, "
                f"packed span has {expected} members"
            )
    roles: List[BatchRole] = []
    for index, (pool, milestone) in enumerate(zip(pool_names, milestones)):
        if pool != "MAMBA":
            roles.append(BatchRole(index=index, role="other", original_layer=milestone))
            continue
        span = by_layer[milestone]
        if index != first[milestone]:
            roles.append(BatchRole(index=index, role="covered", original_layer=milestone))
            continue
        roles.append(BatchRole(
            index=index,
            role="leader",
            original_layer=milestone,
            host_offset=span.offset_in_slot,
            nbytes=span.nbytes,
            member_group_indices=tuple(m.group_index for m in span.members),
            member_local_layers=tuple(m.local_layer for m in span.members),
            member_offsets_in_layer=tuple(m.offset_in_layer for m in span.members),
            member_nbytes=tuple(m.nbytes for m in span.members),
        ))
    return tuple(roles)


def apply_layer_launch(
    host: bytearray,
    gpu: Dict[Tuple[int, int], bytearray],
    launch: MambaLayerLaunch,
    cpu_slots: Sequence[int],
    gpu_slots: Sequence[int],
    *,
    rank: int,
    is_host_to_device: bool,
) -> None:
    """Reference copy of one launch.  Same addressing as the CUDA kernel.

    ``gpu[(group_index, local_layer)]`` is that member's device buffer for this
    rank, packed as ``gpu_slot * nbytes`` with no extra stride.
    """
    if len(cpu_slots) != len(gpu_slots):
        raise ValueError("cpu and gpu slot lists differ in length")
    if rank < 0 or rank >= launch.slot_stride // launch.rank_bytes:
        raise ValueError(f"rank {rank} is outside tp {launch.slot_stride // launch.rank_bytes}")
    for cpu_slot, gpu_slot in zip(cpu_slots, gpu_slots):
        for member in launch.members:
            host_at = (
                cpu_slot * launch.slot_stride
                + rank * launch.rank_bytes
                + member.offset_in_slot
            )
            if launch.host_offset + member.offset_in_layer != member.offset_in_slot:
                raise RuntimeError("launch offset does not match the member's slot offset")
            buf = gpu[(member.group_index, member.local_layer)]
            gpu_at = gpu_slot * member.nbytes
            if host_at < 0 or host_at + member.nbytes > len(host):
                raise ValueError("host launch range is outside the slot buffer")
            if gpu_at < 0 or gpu_at + member.nbytes > len(buf):
                raise ValueError("gpu launch range is outside the member buffer")
            if is_host_to_device:
                buf[gpu_at:gpu_at + member.nbytes] = host[host_at:host_at + member.nbytes]
            else:
                host[host_at:host_at + member.nbytes] = buf[gpu_at:gpu_at + member.nbytes]


def paint_rank_slice(layout: MambaSlotLayout) -> bytearray:
    """Fill every byte of the per-rank slice exactly once.  Gaps or overlaps raise."""
    buf = bytearray(layout.rank_bytes)
    for span in layout.layers:
        for member in span.members:
            start = member.offset_in_slot
            end = start + member.nbytes
            if start < 0 or end > layout.rank_bytes:
                raise ValueError("member falls outside the rank slice")
            if any(buf[i] for i in range(start, end)):
                raise ValueError(
                    f"overlap at group {member.group_index} local {member.local_layer}"
                )
            for i in range(start, end):
                buf[i] = 1
            if start % 8 or member.nbytes % 8:
                raise ValueError("member is not 8-byte aligned")
    if any(b == 0 for b in buf):
        raise ValueError("rank slice has a hole")
    return buf
