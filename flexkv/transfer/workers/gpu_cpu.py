"""GPU <-> CPU transfers: every KV pool of one TP group on one worker.

The pools address the *same* physical resources -- the same pinned host buffer
and the same GPU tensors -- so they are pools inside one worker rather than one
worker each; ``op.pool_id`` selects which. Layerwise (per-layer eventfd)
delivery is a completion contract on this worker, not a separate class.
"""

import os
import time
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import torch
from torch.multiprocessing import Queue as MPQueue

from flexkv.c_ext import TPTransferThreadGroup
from flexkv.common.config import (
    GLOBAL_CONFIG_FROM_ENV,
    LayerGroupSpec,
    build_layer_member_map,
)
from flexkv.common.debug import flexkv_logger
from flexkv.common.memory_handle import TensorSharedHandle, release_vmm_tensor
from flexkv.common.pool import PoolId
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import TransferType
from flexkv.storage.allocator import HugePageTensorHandle, materialize_worker_tensor
from flexkv.transfer.completion import CompletionContract
from flexkv.transfer.compression.common.strategy import (
    CompressionStrategy,
    NullCompressionStrategy,
)
from flexkv.transfer.layer_eventfd import receive_layer_eventfds
from flexkv.transfer.region_batch import (
    RegionSpec,
    build_region_batch,
    make_requests,
    rank_share_mode,
    region_batch_available,
)
from flexkv.transfer.mamba_layout import (
    batch_roles_for_requests,
    compile_mamba_slot_layout,
    plan_mamba_layer_launches,
)
from flexkv.transfer.template import compile_gpu_regions, compile_host_regions
from flexkv.transfer.worker_op import (
    DEFERRED_COMPLETION,
    WorkerLayerwiseTransferOp,
    WorkerTransferOp,
)
from flexkv.transfer.workers.runtime import TransferWorkerBase

# Stand-in for the block ids of a cached layerwise request, which are rebound
# on every submit. Never read: a plan is only handed to cpp after every
# request's two tensors have been overwritten with the op's own.
_EMPTY_BLOCK_IDS = torch.empty(0, dtype=torch.int64)


class LayerwiseRequests(NamedTuple):
    """The static half of a layerwise transfer: everything but the block ids.

    A layerwise submit is two separable things. This is the part fixed by the
    worker's geometry -- which region carries which layer, in what order, at
    what CTA count and share mode -- and it is the same for every op of a given
    shape. The other part is the two block-id tensors per pool, which are all
    that actually changes from op to op; ``_layerwise_transfer_impl`` binds
    those onto ``requests`` just before submitting.

    Splitting them is what makes the plan cacheable: see ``_compiled_requests``
    for why it is built once, and for the serialization this reuse relies on.

    ``pool_of[i]`` names the pool whose ids belong on ``requests[i]``; the two
    lists are parallel and are always consumed zipped.
    """

    requests: List["c_ext.RegionRequest"]
    pool_of: List[PoolId]
    # Original model layers this shape launches nothing for. The consumer waits
    # on every layer's fd regardless, so these are posted up front or it hangs.
    empty_layers: List[int]


def _validate_multi_group_chunk_layout(
    group_chunk_size: int,
    layout_chunk_size: int,
    group_index: int,
    group_tpb: int,
    layout_tpb: int,
    head_size: int,
    compress_ratio: int,
) -> None:
    """Reject a transfer descriptor that disagrees with GPU storage.

    Only meaningful at tp_group_size == 1. Under TP the device layout holds
    this rank's *shard* of the heads, so its chunk is smaller than the
    whole-group chunk by construction and the two are supposed to differ.
    """
    if group_chunk_size != layout_chunk_size:
        raise ValueError(
            "Multi-group chunk/layout mismatch for group "
            f"{group_index}: group_chunk={group_chunk_size} B, "
            f"layout_chunk={layout_chunk_size} B, "
            f"group_tpb={group_tpb}, layout_tpb={layout_tpb}, "
            f"head_size={head_size}, compress_ratio={compress_ratio}"
        )


@dataclass
class _Pool:
    """One KV pool a CPU<->GPU worker moves, as regions plus a fallback.

    Main KV and SWA are two instances of this, not two workers. They are the
    same shape of thing -- a host buffer, per-rank device tensors, a stride
    table, N layer groups -- differing only in which slot-id space their block
    ids are drawn from, and a block id is an argument, not a class.

    ``region_indices`` are this pool's entries in the worker's single
    ``RegionBatchGroup``: one submit covering full KV *and* SWA is one fan-out
    instead of two workers' worth of processes, queues and joins.

    ``thread_groups`` is the pre-region fallback, kept for builds whose
    extension has no ``RegionBatchGroup``. Each entry is the per-group dict the
    old ``tp_group_transfer_groups`` loop consumed; a uniform (single-group)
    pool has exactly one.

    It is filled in lazily, from ``thread_group_thunks``, because whether it is
    needed at all is only known after ``_build_region_batch`` has run -- and
    that runs after every pool exists, since one batch spans them all. Each
    ``TPTransferThreadGroup`` costs a thread and a CUDA stream per rank plus a
    pinned pointer table, so on the normal path (region batch built, no
    nvcomp) none of them are constructed. See ``_materialize_thread_groups``.
    """
    pool_id: PoolId
    name: str
    kv_dim: int = 2
    num_kv_heads: int = 1
    regions: List[RegionSpec] = field(default_factory=list)
    region_indices: List[int] = field(default_factory=list)
    thread_groups: List[dict] = field(default_factory=list)
    # Deferred constructors for ``thread_groups``, one per group, in group
    # order. Emptied when they run, so materializing twice is a no-op.
    thread_group_thunks: List[Any] = field(default_factory=list)
    # ``layer_members[L]`` lists the ``(region_ordinal, local_layer_id)`` of
    # this pool that make up *original model* layer L. Region ordinal is
    # pool-local (an index into ``regions``/``region_indices``), because the
    # global region index is only assigned later, when every pool's regions
    # are concatenated into one RegionBatchGroup.
    #
    # An original layer this pool has no state for is an empty list, which a
    # per-layer completion check must read as "already satisfied" rather than
    # "never satisfied": a model with SWA on half its layers is the normal
    # case, not an error.
    layer_members: List[List[Tuple[int, int]]] = field(default_factory=list)
    # Bytes one whole block of this pool occupies across all its regions; used
    # for the transfer-rate log line.
    bytes_per_block: int = 0
    # Sum over groups of ``chunk_size * num_layers``, i.e. bytes_per_block
    # divided by kv_dim. Kept as its own field because ``launch_transfer``
    # reports it and used to derive it by walking ``thread_groups`` -- which is
    # empty whenever the region batch serves the transfer.
    chunk_layer_bytes: int = 0
    # Irregular layer packing cannot be addressed as base+local*stride.
    # Copies go through the fused per-layer kernel instead.
    mamba_fused_only: bool = False
    # Kept alive for the worker's lifetime: the C++ side stores only raw
    # data_ptr()s, so dropping these would release the CUDA IPC mapping and
    # leave those pointers dangling.
    keepalive: list = field(default_factory=list)


class GPUCPUTransferWorker(TransferWorkerBase):
    """CPU<->GPU transfers for a TP group of any size, including size 1.

    There used to be two of these: this one (then ``tpGPUCPUTransferWorker``)
    and a separate ``GPUCPUTransferWorker`` that took singular
    ``gpu_blocks``/``gpu_kv_layout`` and drove ``transfer_kv_blocks`` on a
    Python-side ``torch.cuda.Stream``. They were the same worker with the
    fan-out decided one level too high: how many device threads a transfer
    needs is a property of how many devices there are, which
    ``TPTransferThreadGroup`` already knows -- it spawns one thread and one
    stream per GPU, and ``num_gpus_ == 1`` *is* the non-TP case.

    Splitting on it in Python bought nothing and cost: two ``_transfer_impl``,
    two ``_control_suspend_gpu``, two nvcomp strategies bound to two different
    attribute shapes, and an ``effective_tp_size_per_node == 1`` branch at
    every construction site. It also meant only one of the two paths ever got
    a fix -- launch-then-wait completion landed on the non-TP side only.

    So: one worker, plural shape, thread count pushed down to cpp.
    """

    def __init__(self,
                 worker_id: int,
                 transfer_conn: Connection,
                 finished_ops_queue: MPQueue,
                 op_buffer_tensor: torch.Tensor,
                 gpu_blocks: List[List[TensorSharedHandle]],
                 cpu_blocks: Union[torch.Tensor, HugePageTensorHandle],
                 gpu_kv_layouts: List[KVCacheLayout],
                 cpu_kv_layout: KVCacheLayout,
                 dtype: torch.dtype,
                 tp_group_size: int,
                 use_ce_transfer_h2d: bool = False,
                 use_ce_transfer_d2h: bool = False,
                 transfer_num_cta_h2d: int = 4,
                 transfer_num_cta_d2h: int = 4,
                 compressor: Optional[CompressionStrategy] = None,
                 layer_groups: Optional[List[LayerGroupSpec]] = None,
                 gpu_blocks_per_group: Optional[List[List[List[TensorSharedHandle]]]] = None,
                 gpu_layouts_per_group: Optional[List[List[KVCacheLayout]]] = None,
                 # ---- SWA, as a second pool rather than a second worker ----
                 # All-or-nothing: supply the whole group or none of it. When
                 # present, this worker serves both is_swa=False and is_swa=True
                 # ops, and both pools' regions go out in one fan-out.
                 swa_gpu_blocks: Optional[List[List[TensorSharedHandle]]] = None,
                 swa_cpu_blocks: Optional[Union[torch.Tensor, HugePageTensorHandle]] = None,
                 swa_gpu_kv_layouts: Optional[List[KVCacheLayout]] = None,
                 swa_cpu_kv_layout: Optional[KVCacheLayout] = None,
                 swa_dtype: Optional[torch.dtype] = None,
                 swa_layer_groups: Optional[List[LayerGroupSpec]] = None,
                 swa_gpu_blocks_per_group: Optional[List[List[List[TensorSharedHandle]]]] = None,
                 swa_gpu_layouts_per_group: Optional[List[List[KVCacheLayout]]] = None,
                 stage_num_layers: Optional[int] = None,
                 stage_host_regions: Optional[Tuple] = None,
                 swa_stage_host_regions: Optional[Tuple] = None,
                 mamba_stage_host_regions: Optional[Tuple] = None,
                 mamba_cpu_blocks: Optional[Union[torch.Tensor, HugePageTensorHandle]] = None,
                 mamba_cpu_kv_layout: Optional[KVCacheLayout] = None,
                 mamba_layer_groups: Optional[List[LayerGroupSpec]] = None,
                 mamba_gpu_blocks_per_group: Optional[List[List[List[TensorSharedHandle]]]] = None,
                 mamba_gpu_layouts_per_group: Optional[List[List[KVCacheLayout]]] = None,
                 mamba_layer_contiguous_slots: bool = False,
                 mamba_batched_layer_kernel: bool = False,
                 mamba_index_off_copy_stream: bool = False,
                 mamba_slot_layout: Optional[Any] = None,
                 # ---- per-layer completion, as a contract rather than a class -
                 # ``completion=PER_LAYER`` makes this worker also serve
                 # TransferType.LAYERWISE: same pools, same regions, same
                 # fan-out, plus a per-layer eventfd post. WHOLE (the default)
                 # never opens the UDS and never records a marker.
                 completion: Union[str, CompletionContract, None] = None,
                 layerwise_eventfd_socket: Optional[str] = None):

        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)
        assert len(gpu_blocks) == tp_group_size
        cpu_blocks = materialize_worker_tensor(cpu_blocks)
        if completion is None:
            # No socket means the caller cannot possibly be asking for
            # PER_LAYER -- it has nothing to post to. Honouring the env
            # default here would make every plain H2D/D2H worker raise below,
            # which is an inverted default: the callers that omit the argument
            # are exactly the callers that cannot satisfy it.
            completion = (
                GLOBAL_CONFIG_FROM_ENV.layerwise_completion_contract
                if layerwise_eventfd_socket is not None
                else CompletionContract.WHOLE
            )
        if isinstance(completion, str):
            completion = CompletionContract.from_str(completion)
        # Bind primary GPU before any CUDA IPC import or host registration.
        if gpu_blocks and gpu_blocks[0]:
            self._ensure_cuda_device(gpu_blocks[0][0].device)
        # Layerwise IDs are staged separately; only whole-op workers consume
        # shared slots. Preserve their registration on the primary GPU before
        # importing IPC handles that may switch the current device.
        if not completion.needs_eventfd:
            self._pin_op_buffer()
        # Handle tensor import for multi-process case — set_device per GPU first.
        imported_gpu_blocks = []
        for handles_in_one_gpu in gpu_blocks:
            imported_gpu_blocks.append(self._import_tensor_handles(handles_in_one_gpu))
        self._gpu_block_counts = [len(handles) for handles in gpu_blocks]
        self.gpu_blocks = imported_gpu_blocks
        self.dtype = dtype # note this should be quantized data type
        self.kv_dim = gpu_kv_layouts[0].kv_dim
        self.num_kv_heads = gpu_kv_layouts[0].num_kv_heads

        self.num_gpus = len(self.gpu_blocks)
        self.tp_group_size = tp_group_size
        self.layer_groups = layer_groups
        self.cpu_tensor = cpu_blocks

        flexkv_logger.info(f"Pinning CPU Memory: {cpu_blocks.numel() * cpu_blocks.element_size() / (1024 ** 3):.2f} GB")
        self._register_host_tensor(cpu_blocks, "tp_cpu_kv_pool")

        self.num_layers = gpu_kv_layouts[0].num_layer
        # The *original model* layer count for this PP stage -- the index space
        # the consumer's per-layer eventfds are numbered in. With layer groups
        # a group's own num_layer is a subset of the stage (the indexer covers
        # every layer, SWA covers some), so only the CPU layout carries the
        # full count; using a group's would make layer_indices go out of range.
        self._num_original_layers = (
            int(stage_num_layers) if stage_num_layers is not None
            else (cpu_kv_layout.num_layer if layer_groups is not None
                  else self.num_layers)
        )

        self.transfer_num_cta_h2d = transfer_num_cta_h2d
        self.transfer_num_cta_d2h = transfer_num_cta_d2h
        self.use_ce_transfer_h2d = use_ce_transfer_h2d
        self.use_ce_transfer_d2h = use_ce_transfer_d2h

        # Read KV shared across ranks D2H mode from global config
        self.kv_shared_across_ranks_mode = GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode
        flexkv_logger.debug(f"[GPUCPUTransferWorker] kv_shared_across_ranks_mode={self.kv_shared_across_ranks_mode}")

        # Launch-then-wait completion. With sync=False cpp issues onto each
        # rank's stream and returns, and we drain every rank once at the end.
        # Two things this buys that per-call sync=True cannot:
        #   1. multi-group used to synchronize once *per group*, so group N+1
        #      could not be launched while group N drained.
        #   2. the binding holds the GIL across cudaStreamSynchronize, which
        #      stalls every other thread in this worker process (notably the
        #      mp.Queue feeder) for the whole transfer -- wait_all_streams
        #      releases it.
        # Off (FLEXKV_GPU_CPU_EVENT_SYNC=0) puts us back on the per-call
        # in-cpp synchronize, for bisecting.
        self._use_async_launch = bool(GLOBAL_CONFIG_FROM_ENV.gpu_cpu_event_sync)

        self._device_ids = [
            self.gpu_blocks[i][0].device.index for i in range(self.num_gpus)
        ]
        self.cpu_is_blockfirst = (
            cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST
        )
        # Region-batch is the default path; C++ handles the rank-sharing modes
        # (see RegionBatchGroup::build_args) so single-KV-head no longer opts
        # out. The per-group thread groups are built either way as the fallback
        # for a build whose extension predates RegionBatchGroup.
        self.region_batch = None
        self._rank_share_mode = None
        self._mamba_layer_contiguous_slots = bool(mamba_layer_contiguous_slots)
        self._mamba_batched_layer_kernel = bool(mamba_batched_layer_kernel)
        self._mamba_index_off_copy_stream = bool(mamba_index_off_copy_stream)
        self._mamba_layout = mamba_slot_layout

        # Pools this worker serves, keyed by the id an op names. Ordered by
        # PoolId, because that order fixes the region indices below and those
        # numbers cross into cpp -- a dict whose iteration order drifted would
        # silently renumber every region.
        self._pools: Dict[PoolId, _Pool] = {}

        if layer_groups is not None and gpu_blocks_per_group is not None and gpu_layouts_per_group is not None:
            main_pool = self._init_tp_multi_group(
                gpu_blocks_per_group, gpu_layouts_per_group,
                cpu_kv_layout, layer_groups, pool_id=PoolId.FULL_KV,
                host_regions_override=stage_host_regions,
            )
            # Read as a mode flag ("this worker has layer groups"), not only as
            # a list, so it must be non-None from here on even though the list
            # itself stays empty until _materialize_thread_groups -- and stays
            # empty for good when the region batch serves every transfer.
            self.tp_group_transfer_groups = main_pool.thread_groups
        else:
            main_pool = self._init_uniform(
                self.gpu_blocks, cpu_blocks, gpu_kv_layouts, cpu_kv_layout,
                self.dtype, pool_id=PoolId.FULL_KV, expose_on_self=True,
            )
            self.tp_group_transfer_groups = None
        self._pools[PoolId.FULL_KV] = main_pool

        # ---- SWA: a second pool on the same worker --------------------------
        # It used to be a second *worker* (TransferEngine._swa_worker_map), with
        # its own process, queue, dispatch branch and PP fan-out -- all of it a
        # copy of the main-KV path whose only real difference is that the block
        # ids index a different pool. The design doc's region model says what
        # varies is the region list, so that is what varies here.
        if swa_cpu_blocks is not None:
            if swa_cpu_kv_layout is None:
                raise ValueError("SWA pool needs swa_cpu_kv_layout")
            swa_multi_group = (swa_layer_groups is not None
                               and swa_gpu_blocks_per_group is not None
                               and swa_gpu_layouts_per_group is not None)
            if swa_multi_group and swa_gpu_blocks is not None:
                raise ValueError(
                    "pass either uniform swa_gpu_blocks or "
                    "swa_layer_groups/swa_gpu_blocks_per_group, not both")
            if not swa_multi_group and (swa_gpu_blocks is None
                                        or swa_gpu_kv_layouts is None):
                raise ValueError(
                    "uniform SWA pool needs swa_gpu_blocks and swa_gpu_kv_layouts")
            swa_cpu_tensor = materialize_worker_tensor(swa_cpu_blocks)
            self._register_host_tensor(swa_cpu_tensor, "tp_swa_cpu_kv_pool")
            self.swa_cpu_tensor = swa_cpu_tensor
            swa_dt = swa_dtype or self.dtype
            if swa_multi_group:
                swa_pool = self._init_tp_multi_group(
                    swa_gpu_blocks_per_group, swa_gpu_layouts_per_group,
                    swa_cpu_kv_layout, swa_layer_groups, pool_id=PoolId.SWA,
                    cpu_tensor=swa_cpu_tensor, dtype=swa_dt,
                    host_regions_override=swa_stage_host_regions,
                )
            else:
                imported_swa = [self._import_tensor_handles(h) for h in swa_gpu_blocks]
                swa_pool = self._init_uniform(
                    imported_swa, swa_cpu_tensor, swa_gpu_kv_layouts,
                    swa_cpu_kv_layout, swa_dt, pool_id=PoolId.SWA,
                )
                # Keep the imported SWA IPC tensors alive: the thread group and
                # the region descs hold only their raw data_ptr()s.
                swa_pool.keepalive.append(imported_swa)
            self._pools[PoolId.SWA] = swa_pool

        if mamba_cpu_blocks is not None:
            if (swa_cpu_blocks is not None
                    or mamba_cpu_kv_layout is None or not mamba_layer_groups
                    or mamba_gpu_blocks_per_group is None or mamba_gpu_layouts_per_group is None):
                raise ValueError("Mamba requires complete CPU registration without SWA")
            mamba_cpu_tensor = materialize_worker_tensor(mamba_cpu_blocks)
            self._register_host_tensor(mamba_cpu_tensor, "tp_mamba_cpu_pool")
            self.mamba_cpu_tensor = mamba_cpu_tensor
            if (self._mamba_layer_contiguous_slots and self._mamba_layout is None):
                # Non-PP workers can derive the map from the groups they own.
                # A PP stage must be handed the global-offset layout by the
                # engine; compiling stage-local groups here would restart at 0.
                self._mamba_layout = compile_mamba_slot_layout(
                    mamba_layer_groups,
                    tp_size=self.tp_group_size,
                    layer_contiguous=True,
                )
            host_regions = mamba_stage_host_regions
            fused_only = (
                self._mamba_layout is not None
                and not self._mamba_layout.stride_uniform
            )
            if self._mamba_layout is not None and self._mamba_layout.stride_uniform:
                if host_regions is None:
                    host_regions = self._mamba_layout.host_regions
            elif fused_only:
                # Legacy stride regions would describe the old group-major
                # order.  Keep them out of the copy path; GPU pointers are
                # still registered from the tensors below.
                host_regions = None
            mamba_pool = self._init_tp_multi_group(
                mamba_gpu_blocks_per_group, mamba_gpu_layouts_per_group,
                mamba_cpu_kv_layout, mamba_layer_groups, pool_id=PoolId.MAMBA,
                cpu_tensor=mamba_cpu_tensor, dtype=torch.uint8,
                host_regions_override=host_regions,
            )
            mamba_pool.mamba_fused_only = fused_only
            self._pools[PoolId.MAMBA] = mamba_pool

        self._build_region_batch(cpu_kv_layout)

        self._compressor = compressor or NullCompressionStrategy()
        # Before attach(): a compressor that transfers through the thread group
        # reads ``worker.tp_transfer_thread_group`` in attach() itself.
        self._materialize_thread_groups()

        self._init_completion(completion, layerwise_eventfd_socket,
                              tp_group_size)
        self._compressor.attach(self)

    def _ordered_pools(self) -> List["_Pool"]:
        """This worker's pools in PoolId order.

        The order is the region numbering: ``_build_region_batch`` assigns
        each pool a contiguous slice of the single RegionBatchGroup's index
        space in exactly this sequence, and those indices are what cpp
        addresses. Sorted rather than insertion-ordered so adding a pool at a
        different point in ``__init__`` cannot renumber the existing ones.
        """
        return [self._pools[pid] for pid in sorted(self._pools)]

    @staticmethod
    def _check_uniform_chunk_widths(
        pool_id: PoolId,
        gpu_kv_layouts: List[KVCacheLayout],
        gpu_chunk_sizes: List[int],
        cpu_kv_layout: KVCacheLayout,
        cpu_chunk_size: int,
        name: str,
    ) -> None:
        """Fail loudly when the host mirror is not as wide as the GPU buffer.

        ``chunk_size_in_bytes`` handed to cpp comes from the GPU layout while
        every CPU-side stride comes from the host layout (see the RegionSpec
        built below, and region_batch.cpp). Nothing downstream compares them,
        so a disagreement is silent:

        * host wider than GPU - every slot keeps an uninitialised tail that
          SSD / remote / mooncake still ship, the tiers over-allocate by the
          ratio, and ``is_full_block`` in region_batch.cpp turns false, quietly
          dropping the fast path;
        * host narrower than GPU - cpp copies ``chunk_size`` bytes from a base
          computed with the smaller stride, i.e. a host-side overrun.

        Only SWA is checked. The main pool legitimately differs here: its CPU
        layout carries the node-wide head count while each GPU layout carries
        this rank's shard, so the two chunk sizes are not expected to match
        under TP. SWA is single-head and single-region on both sides
        (``num_head=1, kv_dim=1``), which makes the per-token width directly
        comparable even when the page sizes differ (SM120 direct-SWA gives the
        GPU pool 64-token pages against the host's 256).
        """
        if not pool_id.is_swa:
            return
        cpu_tokens = cpu_kv_layout.tokens_per_block
        if cpu_tokens <= 0 or cpu_chunk_size % cpu_tokens:
            return
        cpu_width = cpu_chunk_size // cpu_tokens
        for i, (gpu_layout, gpu_chunk) in enumerate(
            zip(gpu_kv_layouts, gpu_chunk_sizes)
        ):
            gpu_tokens = gpu_layout.tokens_per_block
            if gpu_tokens <= 0 or gpu_chunk % gpu_tokens:
                continue
            gpu_width = gpu_chunk // gpu_tokens
            if gpu_width == cpu_width:
                continue
            raise ValueError(
                f"{name} pool geometry mismatch on gpu[{i}]: the host mirror is "
                f"{cpu_width} B/token/layer but the GPU buffer is {gpu_width} "
                f"(host chunk={cpu_chunk_size} over {cpu_tokens} tokens, "
                f"gpu chunk={gpu_chunk} over {gpu_tokens} tokens). The host "
                f"SWA width must be measured from the GPU pool - see "
                f"FlexKVConnector._sync_swa_bytes_per_token; a stale "
                f"cache_config.swa.bytes_per_token_per_layer is the usual cause "
                f"after a DSv4 KV layout change."
            )

    def _init_uniform(
        self,
        gpu_blocks: List[List[torch.Tensor]],
        cpu_tensor: torch.Tensor,
        gpu_kv_layouts: List[KVCacheLayout],
        cpu_kv_layout: KVCacheLayout,
        dtype: torch.dtype,
        *,
        pool_id: PoolId,
        expose_on_self: bool = False,
    ) -> "_Pool":
        """Geometry for a pool with no layer groups: one region, one stride table.

        ``expose_on_self`` publishes the derived numbers as the worker
        attributes the ANS compression strategy reads (``chunk_size_in_bytes``,
        ``cpu_*_stride_in_bytes``, ``tp_transfer_thread_group``, ...). Only the
        main pool does that: the compressor is sized for the main KV pool
        alone, and any other pool overwriting those would silently redirect it.
        """
        name = pool_id.name.lower()
        num_gpus = len(gpu_blocks)
        dtype_sz = dtype.itemsize
        tpb = gpu_kv_layouts[0].tokens_per_block
        kv_dim = gpu_kv_layouts[0].kv_dim
        num_kv_heads = gpu_kv_layouts[0].num_kv_heads
        num_layers = gpu_kv_layouts[0].num_layer

        # Compute GPU strides from the actual tensor to handle different
        # attention backend layouts (flash_attn: [2,N,B,H,D], triton:
        # [N,2,B,H,D]). Each GPU may differ, so compute per-GPU.
        gpu_chunk_sizes, gpu_kv_strides = [], []
        gpu_block_strides, gpu_layer_strides = [], []
        for i, gpu_kv_layout in enumerate(gpu_kv_layouts):
            gpu_strides = self._get_gpu_strides_from_tensor(
                gpu_blocks[i][0], tpb, dtype_sz, kv_dim,
            ) if len(gpu_blocks[i]) > 1 else None
            if gpu_strides is not None:
                kv_s, blk_s, layer_s = gpu_strides
            else:
                kv_s = gpu_kv_layout.get_kv_stride() * dtype_sz
                blk_s = gpu_kv_layout.get_block_stride() * dtype_sz
                layer_s = gpu_kv_layout.get_layer_stride() * dtype_sz
            gpu_chunk_sizes.append(gpu_kv_layout.get_chunk_size() * dtype_sz)
            gpu_kv_strides.append(kv_s)
            gpu_block_strides.append(blk_s)
            gpu_layer_strides.append(layer_s)

        cpu_block_stride = cpu_kv_layout.get_block_stride() * dtype_sz
        cpu_chunk_size = cpu_kv_layout.get_chunk_size() * dtype_sz
        self._check_uniform_chunk_widths(
            pool_id, gpu_kv_layouts, gpu_chunk_sizes, cpu_kv_layout,
            cpu_chunk_size, name,
        )
        # tp has effect on the layout of the cpu tensor: the tp dim is always
        # right after the block dim, on both BLOCKFIRST and LAYERFIRST.
        eff_cpu_layout = cpu_kv_layout
        if (cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST
                and num_kv_heads > 1):
            eff_cpu_layout = cpu_kv_layout.div_head(self.tp_group_size)
        cpu_layer_stride = eff_cpu_layout.get_layer_stride() * dtype_sz
        cpu_kv_stride = eff_cpu_layout.get_kv_stride() * dtype_sz
        cpu_tp_stride = cpu_block_stride // self.tp_group_size

        # Resolve pointers in Python (where storage is valid) and pass them to
        # C++: calling .data_ptr() there on a tensor that crossed the pybind11
        # boundary from a spawn'd subprocess raises "Tensor that doesn't have
        # storage" (shared memory / CUDA IPC).
        gpu_block_ptrs_flat = [
            gpu_blocks[i][j].data_ptr()
            for i in range(num_gpus)
            for j in range(len(gpu_blocks[i]))
        ]
        num_tensors_per_gpu = len(gpu_blocks[0])
        device_ids = [gpu_blocks[i][0].device.index for i in range(num_gpus)]

        # Deferred: see _Pool.thread_group_thunks. On the region-batch path
        # with no nvcomp this never runs, which is a thread and a stream per
        # rank plus a pinned table not allocated.
        def build_thread_group() -> "TPTransferThreadGroup":
            return TPTransferThreadGroup(
                num_gpus,
                gpu_block_ptrs_flat,
                num_tensors_per_gpu,
                cpu_tensor.data_ptr(),
                num_layers,
                gpu_kv_strides,
                gpu_block_strides,
                gpu_layer_strides,
                gpu_chunk_sizes,
                device_ids,
                GLOBAL_CONFIG_FROM_ENV.ce_segment_threshold,
                GLOBAL_CONFIG_FROM_ENV.ce_path_opt,
                GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d,
                (cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST),
                num_kv_heads,
                ce_gather_threads=GLOBAL_CONFIG_FROM_ENV.ce_gather_threads,
                ce_gather_nt=GLOBAL_CONFIG_FROM_ENV.ce_gather_nt,
            )

        if expose_on_self:
            self.gpu_chunk_sizes_in_bytes = gpu_chunk_sizes
            self.gpu_kv_strides_in_bytes = gpu_kv_strides
            self.gpu_block_strides_in_bytes = gpu_block_strides
            self.gpu_layer_strides_in_bytes = gpu_layer_strides
            self.cpu_block_stride_in_bytes = cpu_block_stride
            self.cpu_chunk_size_in_bytes = cpu_chunk_size
            self.chunk_size_in_bytes = cpu_chunk_size
            self.cpu_layer_stride_in_bytes = cpu_layer_stride
            self.cpu_kv_stride_in_bytes = cpu_kv_stride
            self.cpu_tp_stride_in_bytes = cpu_tp_stride
            # Bytes per KV block (all layers); used by transfer tracing for bw.
            self._bytes_per_block = cpu_chunk_size * num_layers * kv_dim

        pool = _Pool(pool_id=pool_id, name=pool_id.name.lower(),
                     kv_dim=kv_dim, num_kv_heads=num_kv_heads)
        pool.bytes_per_block = cpu_chunk_size * num_layers * kv_dim
        pool.chunk_layer_bytes = cpu_chunk_size * num_layers
        pool.regions.append(RegionSpec(
            name=name,
            cpu_ptr=cpu_tensor.data_ptr(),
            cpu_kv_stride=cpu_kv_stride,
            cpu_layer_stride=cpu_layer_stride,
            cpu_block_stride=cpu_block_stride,
            cpu_tp_stride=cpu_tp_stride,
            gpu_block_ptrs_flat=gpu_block_ptrs_flat,
            num_tensors_per_gpu=num_tensors_per_gpu,
            gpu_kv_strides=gpu_kv_strides,
            gpu_block_strides=gpu_block_strides,
            gpu_layer_strides=gpu_layer_strides,
            gpu_chunk_sizes=gpu_chunk_sizes,
            num_layers=num_layers,
            kv_dim=kv_dim,
            num_kv_heads=num_kv_heads,
        ))
        pool.thread_group_thunks.append(lambda: {
            'tp_thread_group': build_thread_group(),
            'cpu_kv_stride': cpu_kv_stride,
            'cpu_layer_stride': cpu_layer_stride,
            'cpu_block_stride': cpu_block_stride,
            'cpu_tp_stride': cpu_tp_stride,
            'cpu_offset_bytes': 0,
            'num_layers': num_layers,
            'chunk_size': cpu_chunk_size,
        })
        # One region covering every layer, so original layer L is exactly
        # region 0's local layer L.
        pool.layer_members = [[(0, layer)] for layer in range(num_layers)]
        return pool

    def _build_region_batch(self, cpu_kv_layout: KVCacheLayout) -> None:
        """One ``RegionBatchGroup`` over every pool's regions.

        Every pool in one group, not one group each: a request list can then
        name full-KV regions, SWA regions or both, and whatever it names goes
        out in a single fan-out. That is the "submit SWA / full / states /
        indexer as one batch" the design asks for -- the batch is the request
        list, so mixing pools costs nothing.

        Best-effort: an older extension has no ``RegionBatchGroup`` and every
        pool still has its thread groups, so ``_transfer_impl`` always has a
        path.
        """
        pools = self._ordered_pools()
        specs: List[RegionSpec] = []
        for pool in pools:
            pool.region_indices = list(
                range(len(specs), len(specs) + len(pool.regions)))
            specs.extend(pool.regions)

        if not (GLOBAL_CONFIG_FROM_ENV.region_batch and region_batch_available()):
            return
        # Parsed once: the string -> enum mapping (and its degrade-to-sharded
        # warning) belongs at init, not on every transfer.
        self._rank_share_mode = rank_share_mode(self.kv_shared_across_ranks_mode)
        try:
            self.region_batch = build_region_batch(
                specs, self._device_ids,
                ce_segment_threshold=GLOBAL_CONFIG_FROM_ENV.ce_segment_threshold,
                ce_path_opt=GLOBAL_CONFIG_FROM_ENV.ce_path_opt,
                ce_enable_memcpy2d=GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d,
                is_blockfirst=(cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST),
                num_kv_heads=self.num_kv_heads,
                ce_gather_threads=GLOBAL_CONFIG_FROM_ENV.ce_gather_threads,
                ce_gather_nt=GLOBAL_CONFIG_FROM_ENV.ce_gather_nt,
                index_off_copy_stream=self._mamba_index_off_copy_stream,
            )
        except Exception as e:  # noqa: BLE001 - fall back, do not fail init
            flexkv_logger.warning(
                f"region batch unavailable, using per-group transfers: {e}")
            self.region_batch = None
        flexkv_logger.info(
            f"GPUCPUTransferWorker pools={[p.name for p in pools]} "
            f"regions={len(specs)} "
            f"region_batch={'on' if self.region_batch is not None else 'off'}")

    def _materialize_thread_groups(self) -> None:
        """Build the per-group ``TPTransferThreadGroup``s, if anything needs them.

        They used to be built unconditionally, as "the fallback for a build
        whose extension predates RegionBatchGroup". But that is a property of
        the build, and it is already known by the time this runs: if the region
        batch got built, ``_transfer_impl`` and ``_layerwise_transfer_impl``
        both take the batched path and *no* pool's thread groups are ever
        called. The exception is nvcomp, whose compressed entry point exists
        only on the thread group -- so the compressor is asked rather than
        guessed at.

        Not free to keep around: each one is a thread and a CUDA stream per
        rank plus a pinned pointer table, per group, per pool, in every H2D and
        D2H worker. And each is a second copy of the GPU pointers, which is
        what made the hot-remap bug possible in the first place.
        """
        needed = (not self._use_region_batch()
                  or self._compressor.needs_gpu_cpu_thread_group)
        if not needed:
            flexkv_logger.debug(
                f"[worker {self.worker_id}] thread groups not built: "
                "region batch serves every transfer")
            return
        for pool in self._ordered_pools():
            while pool.thread_group_thunks:
                pool.thread_groups.append(pool.thread_group_thunks.pop(0)())
        main_pool = self._pools[PoolId.FULL_KV]
        if self.tp_group_transfer_groups is not None:
            # __init__ published the list object itself; it was empty then and
            # is filled now, but rebind rather than rely on that aliasing.
            self.tp_group_transfer_groups = main_pool.thread_groups
        else:
            self.tp_transfer_thread_group = \
                main_pool.thread_groups[0]['tp_thread_group']

    def _init_completion(
        self,
        completion: CompletionContract,
        layerwise_eventfd_socket: Optional[str],
        tp_group_size: int,
    ) -> None:
        """Decide what "done" means for this worker's CPU->GPU transfers.

        This is all that used to be ``LayerwiseTransferWorker``'s reason to
        exist. The launch shape (one batch per layer) is ``submit_layerwise``
        on the region batch, the stride table is the pools' regions -- neither
        needed a worker class. What is left is a contract: whether the consumer
        is told once at the end (WHOLE) or once per original layer (PER_LAYER),
        and PER_LAYER needs its eventfds, which is the handshake below.
        """
        self._completion = completion
        self._layer_milestones = self._build_layer_milestones()
        # One plan per active pool set, independent of each pool's slot ids.
        # See LayerwiseRequests and _compiled_requests.
        self._request_cache: Dict[FrozenSet[PoolId], LayerwiseRequests] = {}
        # Layers this model has no state for at all. Reported here only; the
        # list that gets posted is per transfer (see _layerwise_transfer_impl),
        # because an op that carries no SWA blocks leaves more layers uncovered
        # than this one.
        structurally_empty = sum(1 for m in self._layer_milestones if not m)
        self._layerwise_completion_timeout_s = float(
            GLOBAL_CONFIG_FROM_ENV.layerwise_completion_timeout_s)
        # Cross-batch pipelining state; see FLEXKV_LAYERWISE_PIPELINE.
        self._layerwise_pipeline = bool(
            GLOBAL_CONFIG_FROM_ENV.layerwise_pipeline)
        self._layerwise_max_inflight = max(
            1, int(GLOBAL_CONFIG_FROM_ENV.layerwise_max_inflight))
        # (token, op_id_or_ids, deadline, keepalive) per launched-but-undrained
        # op. ``keepalive`` is the whole reason this list holds tuples rather
        # than tokens: it pins the op's pinned block-id tensors, which the DMA
        # is still reading. Dropping them here would hand the allocator back
        # memory a copy engine is mid-flight on. ``op_id_or_ids`` is a tuple
        # when one submission covers several merged ops.
        self._layerwise_inflight: List[Tuple[int, Any, float, Any]] = []
        # Experimental: merge the layerwise ops of one prefill batch into a
        # single C++ submission. The C++ side already groups requests by
        # milestone_layer, so one submission orders the GPU kernels by layer
        # (as HiCache does) instead of by request, and records one marker per
        # layer that covers every request in the batch. Off by default.
        self._merge_layerwise_batch = (
            os.environ.get("FLEXKV_LAYERWISE_MERGE_BATCH", "0") == "1"
            and self._layerwise_pipeline)
        self._merge_pending: Dict[int, List[Any]] = {}
        if self._merge_layerwise_batch:
            flexkv_logger.info(
                "[worker %s] FLEXKV_LAYERWISE_MERGE_BATCH=1: batch layerwise "
                "ops are merged into one submission", self.worker_id)

        if not self._completion.needs_eventfd:
            return
        if self.region_batch is None:
            raise RuntimeError(
                "[worker %s] completion=per_layer needs the region batch "
                "path; this build's extension has no RegionBatchGroup"
                % self.worker_id)
        if layerwise_eventfd_socket is None:
            raise RuntimeError(
                "[worker %s] completion=per_layer without an eventfd socket "
                "path; nothing could ever signal a layer" % self.worker_id)

        notify_mode = GLOBAL_CONFIG_FROM_ENV.layerwise_notify_mode
        if self._layerwise_pipeline:
            # One switch, three coupled changes -- the notify mode is not
            # independently selectable here, because a pipelined worker whose
            # fds still meant "landed" would deadlock: the consumer would be
            # blocked reading a layer whose op has not been drained, and the
            # op cannot drain while the consumer holds the launch thread.
            notify_mode = "ipc_event"

        armed_ipc = False

        def _arm_ipc_events(num_counters: int, num_layers: int) -> bytes:
            nonlocal armed_ipc
            if not self._layerwise_pipeline:
                return b""
            self.region_batch.init_ipc_events(num_counters, num_layers)
            blob = self.region_batch.export_ipc_handles()
            armed_ipc = bool(blob)
            return blob

        fds = receive_layer_eventfds(
            layerwise_eventfd_socket, tp_group_size, self._num_original_layers,
            log_prefix=f"[worker {self.worker_id}]",
            on_shape_known=_arm_ipc_events,
        )
        if fds.numel() == 0:
            raise RuntimeError(
                "[worker %s] completion=per_layer but the consumer handed "
                "over no eventfds; nothing could ever signal a layer. Use "
                "FLEXKV_LAYERWISE_COMPLETION_CONTRACT=whole if the consumer "
                "does not want per-layer notification." % self.worker_id)
        if self._layerwise_pipeline and not armed_ipc:
            # The handshake completed without arming the event grid, so the
            # consumer has no handles and IPC_EVENT would fail on the first
            # record(). Fall back rather than refuse: the blocking path is
            # correct, merely slower, and this is reachable whenever the
            # handshake is bypassed (notably by tests that hand the fds over
            # directly). Loud, because silently losing the pipeline is the
            # kind of thing that only shows up as a benchmark regression.
            flexkv_logger.warning(
                "[worker %s] layerwise pipelining requested but the eventfd "
                "handshake armed no IPC events; falling back to the blocking "
                "path for this worker", self.worker_id)
            self._layerwise_pipeline = False
            notify_mode = GLOBAL_CONFIG_FROM_ENV.layerwise_notify_mode
        self.region_batch.set_layer_eventfds(
            fds, tp_group_size, self._num_original_layers, notify_mode,
        )
        flexkv_logger.info(
            f"[worker {self.worker_id}] per-layer completion armed: "
            f"layers={self._num_original_layers} "
            f"empty={structurally_empty} "
            f"notify={notify_mode} "
            f"pipeline={'on' if self._layerwise_pipeline else 'off'} "
            f"max_inflight={self._layerwise_max_inflight}")

    def _build_layer_milestones(self) -> List[List[Tuple[PoolId, int, int]]]:
        """Per original layer, the ``(pool_id, global_region_index, local_layer)``.

        Every pool contributes: an original layer of a model with SWA is not
        complete until both its full-KV region and its SWA region have landed,
        and the consumer waits on *one* fd for it. Pool-local region ordinals
        are lifted to the region batch's global indices here, which is the one
        place that knows both numberings.

        ``pool_id`` rides along because the pools' block ids are drawn from
        different slot-id spaces, so the request built for a member has to know
        which id tensor to read -- that is the only thing the pool has ever
        changed about a transfer.
        """
        milestones: List[List[Tuple[PoolId, int, int]]] = [
            [] for _ in range(self._num_original_layers)
        ]
        for pool in self._ordered_pools():
            for layer, members in enumerate(pool.layer_members):
                if layer >= self._num_original_layers:
                    # A pool declaring more layers than the stage has is a
                    # geometry bug, not something to silently truncate.
                    raise ValueError(
                        f"pool {pool.name!r} declares layer {layer} but this "
                        f"PP stage has {self._num_original_layers} layers")
                for region_ordinal, local_layer in members:
                    milestones[layer].append(
                        (pool.pool_id, pool.region_indices[region_ordinal],
                         local_layer))
        return milestones

    def _init_tp_multi_group(
        self,
        gpu_blocks_per_group: List[List[List[TensorSharedHandle]]],
        gpu_layouts_per_group: List[List[KVCacheLayout]],
        cpu_kv_layout: KVCacheLayout,
        layer_groups: List[LayerGroupSpec],
        *,
        pool_id: PoolId = PoolId.FULL_KV,
        cpu_tensor: Optional[torch.Tensor] = None,
        dtype: Optional[torch.dtype] = None,
        host_regions_override: Optional[Tuple] = None,
    ) -> "_Pool":
        """Compile one pool's layer groups into regions + per-group thread groups.

        CPU buffer is byte-flat (uint8) in multi-group mode: each block has
        size kv_shape[1] = bytes_per_block (see KVCacheLayout._compute_kv_shape).
        Per-group strides use g.dtype.itemsize so groups with different element
        sizes (e.g. bf16 main + uint8 indexer) interleave correctly within a
        block.

        ``cpu_tensor``/``dtype`` default to the main pool's; any other pool
        passes its own so the same compiler serves them all instead of a
        parallel copy per pool.
        """
        name = pool_id.name.lower()
        cpu_tensor = self.cpu_tensor if cpu_tensor is None else cpu_tensor
        dtype = self.dtype if dtype is None else dtype
        # Same host geometry as the non-TP worker: the CPU block layout does
        # not depend on how many GPUs write into it, only tp stride does.
        kv_dim = cpu_kv_layout.kv_dim if pool_id == PoolId.MAMBA else self.kv_dim
        # State is head-sharded even when MLA Full KV is shared across ranks.
        num_kv_heads = max(2, self.num_kv_heads) if pool_id == PoolId.MAMBA else self.num_kv_heads
        host_regions = (
            host_regions_override
            if host_regions_override is not None
            else compile_host_regions(
                layer_groups, cpu_kv_layout, kv_dim, dtype
            )
        )

        tpb = cpu_kv_layout.tokens_per_block
        cpu_layout_type = cpu_kv_layout.type

        # compile_host_regions already converted this to bytes, including the
        # uniform typed host used by an identity Recsys group.
        total_block_bytes = (
            host_regions[0].block_stride
            if host_regions and cpu_layout_type == KVCacheLayoutType.BLOCKFIRST
            else None
        )

        pool = _Pool(pool_id=pool_id, name=pool_id.name.lower(),
                     kv_dim=kv_dim, num_kv_heads=num_kv_heads)
        # pool.keepalive holds the imported CUDA-IPC tensors for the worker's
        # lifetime: TPTransferThreadGroup below stores only their raw
        # data_ptr()s, so if the tensors were dropped PyTorch would release the
        # IPC mapping and the pointers would dangle.
        for gi, (g, host) in enumerate(zip(layer_groups, host_regions)):
            # Per-group dtype: indexer uses uint8 even when main KV is bf16/fp16.
            dtype_size_g = (g.dtype or dtype).itemsize

            # gpu_blocks_per_group[gi] = list of per-GPU handle lists for this group
            # gpu_blocks_per_group[gi][gpu_idx] = handles for this group on GPU gpu_idx
            group_gpu_blocks_per_gpu = gpu_blocks_per_group[gi]

            # Import tensors from handles (bind CUDA device per GPU first)
            imported_group_blocks = []
            for handles_in_one_gpu in group_gpu_blocks_per_gpu:
                imported_group_blocks.append(self._import_tensor_handles(handles_in_one_gpu))
            pool.keepalive.append(imported_group_blocks)
            if pool_id == PoolId.MAMBA:
                if len(imported_group_blocks) != self.num_gpus:
                    raise ValueError("Mamba group is missing TP rank buffers")
                for rank, buffers in enumerate(imported_group_blocks):
                    layout = gpu_layouts_per_group[gi][rank]
                    if (len(buffers) != g.num_layers or layout.tokens_per_block != 1
                            or layout.kv_dim != 1 or any(
                                b.dtype != g.dtype or b.shape[0] != layout.num_block
                                or b[0].numel() != g.num_kv_heads * g.head_size
                                or not b[0].is_contiguous() or b.stride(0) != b[0].numel()
                                or b.data_ptr() % 8 or (b[0].numel() * b.element_size()) % 8
                                for b in buffers)):
                        raise ValueError("Mamba imported buffers disagree with state slot geometry")

            # Build flat pointer list for this group
            gpu_block_ptrs_flat = [
                imported_group_blocks[i][j].data_ptr()
                for i in range(self.num_gpus)
                for j in range(len(imported_group_blocks[i]))
            ]
            gpu_device_ids = [imported_group_blocks[i][0].device.index for i in range(self.num_gpus)]
            num_tensors_per_gpu = len(imported_group_blocks[0])

            # Per-group GPU strides: compute from the actual tensor to handle
            # different attention backend layouts (flash_attn vs
            # triton/flashinfer).  A GPU that exposes a single tensor carries no
            # recoverable per-layer dim, so its stride is left to the layout.
            group_gpu_layouts = gpu_layouts_per_group[gi]  # one layout per GPU
            gpu_regions = compile_gpu_regions(
                [g], [group_gpu_layouts], tpb, kv_dim, dtype,
                tensors_per_group_device=[[
                    (imported_group_blocks[i][0]
                     if len(imported_group_blocks[i]) > 1 else None)
                    for i in range(len(group_gpu_layouts))
                ]],
            )
            gpu_kv_strides = [r.kv_stride for r in gpu_regions]
            gpu_block_strides = [r.block_stride for r in gpu_regions]
            gpu_layer_strides = [r.layer_stride for r in gpu_regions]
            # Not gpu_regions[i].chunk_bytes: under TP the device layout holds
            # this rank's *shard* of the heads, so its chunk is smaller than the
            # whole-group chunk the CPU side uses.
            gpu_chunk_sizes = [
                layout.get_chunk_size() * dtype_size_g
                for layout in group_gpu_layouts
            ]

            # Fail closed before submitting a native transfer if the
            # declarative LayerGroupSpec disagrees with the actual tensor
            # layout. Catches page-packed GLM DSA indexer buffers (tpb=1, one
            # 8448-byte row) being described as tpb=64. Only at tp=1: under TP
            # the two are *meant* to differ by the head shard, see above.
            if self.tp_group_size == 1:
                group_tpb = tpb // g.compress_ratio
                group_chunk = (group_tpb * g.num_kv_heads * g.head_size
                               * dtype_size_g)
                for layout, layout_chunk in zip(group_gpu_layouts,
                                                gpu_chunk_sizes):
                    _validate_multi_group_chunk_layout(
                        group_chunk,
                        layout_chunk,
                        gi,
                        group_tpb,
                        layout.tokens_per_block,
                        g.head_size,
                        g.compress_ratio,
                    )

            # CPU strides for this group (all in bytes)
            cpu_block_stride = host.block_stride
            cpu_layer_stride = host.layer_stride
            cpu_kv_stride = host.kv_stride
            cpu_tp_stride = cpu_block_stride // self.tp_group_size

            # base_offset is bytes. data_ptr() is a byte address, so this is
            # correct for both the uint8 heterogeneous blob and a typed
            # uniform buffer (identity group, offset 0).
            cpu_blocks_ptr = cpu_tensor.data_ptr() + host.base_offset

            # Deferred: see _Pool.thread_group_thunks. Every name the body
            # reads is bound as a default argument -- these are loop variables,
            # and a thunk that closed over them late would build every group
            # from the last iteration's numbers.
            def make_group(
                *,
                gpu_block_ptrs_flat=gpu_block_ptrs_flat,
                num_tensors_per_gpu=num_tensors_per_gpu,
                cpu_blocks_ptr=cpu_blocks_ptr,
                num_layers_g=g.num_layers,
                gpu_kv_strides=gpu_kv_strides,
                gpu_block_strides=gpu_block_strides,
                gpu_layer_strides=gpu_layer_strides,
                gpu_chunk_sizes=gpu_chunk_sizes,
                gpu_device_ids=gpu_device_ids,
                cpu_kv_stride=cpu_kv_stride,
                cpu_layer_stride=cpu_layer_stride,
                cpu_block_stride=cpu_block_stride,
                cpu_tp_stride=cpu_tp_stride,
                base_offset=host.base_offset,
                chunk_bytes=host.chunk_bytes,
            ) -> dict:
                tp_thread_group = TPTransferThreadGroup(
                    self.num_gpus,
                    gpu_block_ptrs_flat,
                    num_tensors_per_gpu,
                    cpu_blocks_ptr,
                    num_layers_g,
                    gpu_kv_strides,
                    gpu_block_strides,
                    gpu_layer_strides,
                    gpu_chunk_sizes,
                    gpu_device_ids,
                    GLOBAL_CONFIG_FROM_ENV.ce_segment_threshold,
                    GLOBAL_CONFIG_FROM_ENV.ce_path_opt,
                    GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d,
                    (cpu_layout_type == KVCacheLayoutType.BLOCKFIRST),
                    # Deliberately the pool-wide head count, NOT g.num_kv_heads.
                    # See the note on the RegionSpec below: this argument selects an
                    # addressing mode for the whole block, and the block is laid out
                    # per rank whatever a single group's head count happens to be.
                    num_kv_heads,
                    index_off_copy_stream=self._mamba_index_off_copy_stream,
                )
                return {
                    'tp_thread_group': tp_thread_group,
                    'cpu_kv_stride': cpu_kv_stride,
                    'cpu_layer_stride': cpu_layer_stride,
                    'cpu_block_stride': cpu_block_stride,
                    'cpu_tp_stride': cpu_tp_stride,
                    'cpu_offset_bytes': base_offset,
                    'num_layers': num_layers_g,
                    'chunk_size': chunk_bytes,
                }

            pool.thread_group_thunks.append(make_group)

            # Same numbers, expressed as a region rather than as a group with
            # its own thread group. Collected here (not in a second loop) so
            # the two descriptions cannot drift.
            pool.regions.append(RegionSpec(
                name=f"{name}.group{gi}",
                cpu_ptr=cpu_blocks_ptr,
                cpu_kv_stride=cpu_kv_stride,
                cpu_layer_stride=cpu_layer_stride,
                cpu_block_stride=cpu_block_stride,
                cpu_tp_stride=cpu_tp_stride,
                gpu_block_ptrs_flat=gpu_block_ptrs_flat,
                num_tensors_per_gpu=num_tensors_per_gpu,
                gpu_kv_strides=gpu_kv_strides,
                gpu_block_strides=gpu_block_strides,
                gpu_layer_strides=gpu_layer_strides,
                gpu_chunk_sizes=gpu_chunk_sizes,
                num_layers=g.num_layers,
                kv_dim=kv_dim,
                # Pool-wide, not g.num_kv_heads -- this is an *addressing mode*
                # selector, not a shape. >1 means "each rank owns a private
                # stretch at rank*cpu_tp_stride"; ==1 means "every rank holds
                # identical bytes, so the rank-share modes get to divide the
                # write up". Which one is right is decided by how the CPU block
                # was allocated, and KVCacheLayout._compute_kv_shape multiplies
                # the summed group spans by tp_size for *every* group -- so a
                # 1-head indexer or state sidecar still has one private slot per
                # rank. Passing g.num_kv_heads here would send those groups down
                # the rank-shared branch and make ranks overwrite each other:
                # measured at TP=2 and TP=4, it corrupts the sidecar under all
                # three share modes (sharded/all_write/rank0_only) while the
                # pool-wide value round-trips byte-exact.
                num_kv_heads=num_kv_heads,
            ))

        # Bytes per block across every group of this pool: with layer groups a
        # "block" is the whole interleaved record, so its size is the sum of
        # the groups' spans rather than any single group's chunk.
        pool.bytes_per_block = sum(host.span_bytes for host in host_regions)
        # chunk_bytes * num_layers per group, exactly what the old
        # thread_groups loop in launch_transfer summed. Deliberately not
        # span_bytes: span is layer_stride * num_layers, and layer_stride
        # carries the kv_dim factor that the caller multiplies back in.
        pool.chunk_layer_bytes = sum(
            host.chunk_bytes * host.num_layers for host in host_regions)

        # Which of this pool's regions carry each original model layer. Group
        # ordinal == region ordinal here: the loop above appended exactly one
        # region per group, in group order.
        member_map = build_layer_member_map(
            list(layer_groups), self._num_original_layers)
        pool.layer_members = [list(m) for m in member_map.members]

        flexkv_logger.info(
            f"multi-group pool {name!r} initialized: {len(layer_groups)} groups, "
            f"num_original_layers={self._num_original_layers}, "
            f"total_block_bytes={total_block_bytes}"
        )
        return pool


    def _hot_remap_region_indices(self) -> List[int]:
        """Region-batch indices backed by ``self.gpu_blocks``.

        Hot remap re-imports exactly the uniform main pool's device tensors, so
        those are the regions whose pointer snapshot has to move with them.
        Empty when there is no region batch (older extension: the thread group
        is the only engine, and it is updated unconditionally).

        This exists because ``RegionBatchGroup`` copies the pointers into its
        own pinned table at construction. It is a *snapshot*, not a view, so
        updating the thread group alone leaves the batch dereferencing VMM
        mappings that suspend already released -- a use-after-free that only
        shows up on the first transfer after a resume.
        """
        if not self._use_region_batch():
            return []
        pool = self._pools[PoolId.FULL_KV]
        if len(pool.region_indices) != 1:
            # Multi-group is already refused above; a uniform pool is one
            # region by construction. Fail loudly rather than re-point a
            # region whose pointers came from somewhere else.
            raise NotImplementedError(
                "GPU hot remap expects the main pool to own exactly one "
                f"region, got {len(pool.region_indices)}"
            )
        if not hasattr(self.region_batch, "update_region_gpu_ptrs"):
            raise NotImplementedError(
                "GPU hot remap needs RegionBatchGroup::update_region_gpu_ptrs; "
                "this build's extension predates it. Rebuild, or set "
                "FLEXKV_REGION_BATCH=0 to stay on the per-group path."
            )
        return list(pool.region_indices)

    def _update_gpu_block_ptrs(self, gpu_block_ptrs_flat: List[int]) -> None:
        """Re-point every engine that holds a copy of these pointers.

        Whichever engines this worker actually built carry their own copy of
        the pointers -- ``RegionBatchGroup`` snapshots them into a pinned table
        at construction, and so does ``TPTransferThreadGroup``. Both are
        rewritten when both exist. Region batch first: it drains its streams
        before rewriting, so an in-flight copy cannot still be reading the old
        pointers when the thread group's table changes too.
        """
        for region_index in self._hot_remap_region_indices():
            self.region_batch.update_region_gpu_ptrs(
                region_index, gpu_block_ptrs_flat)
        # Absent when the region batch serves every transfer; see
        # _materialize_thread_groups.
        thread_group = getattr(self, "tp_transfer_thread_group", None)
        if thread_group is not None:
            thread_group.update_gpu_block_ptrs(gpu_block_ptrs_flat)

    def _control_suspend_gpu(self, payload: Any) -> int:
        if self.tp_group_transfer_groups is not None:
            raise NotImplementedError(
                "GPU hot remap does not support multi-group KV layouts"
            )
        if any(pool_id != PoolId.FULL_KV for pool_id in self._pools):
            # TransferEngine.suspend_gpu_mappings refuses this too, but the
            # worker owns the pointer tables, so it says no on its own rather
            # than trusting a caller to have checked: the SWA pool's device
            # tensors are not in self.gpu_blocks and would keep pointing at
            # freed memory.
            raise NotImplementedError(
                "GPU hot remap does not support SWA or Mamba pools"
            )
        if not self.gpu_blocks:
            return 0
        expected = sum(self._gpu_block_counts)
        # Zeroed before the mappings go away, so a transfer that somehow raced
        # this faults on a null pointer instead of reading freed memory.
        self._update_gpu_block_ptrs([0] * expected)
        old_blocks = self.gpu_blocks
        self.gpu_blocks = []
        released = sum(
            release_vmm_tensor(tensor)
            for blocks_in_one_gpu in old_blocks
            for tensor in blocks_in_one_gpu
        )
        if released != expected:
            raise RuntimeError(
                f"Expected {expected} VMM mappings, released {released}"
            )
        return released

    def _control_resume_gpu(
        self, gpu_blocks: List[List[TensorSharedHandle]]
    ) -> int:
        if self.gpu_blocks:
            raise RuntimeError("GPU blocks are already registered")
        counts = [len(handles) for handles in gpu_blocks]
        if counts != self._gpu_block_counts:
            raise ValueError(
                f"Expected GPU block counts {self._gpu_block_counts}, got {counts}"
            )
        imported_gpu_blocks = [
            self._import_tensor_handles(handles) for handles in gpu_blocks
        ]
        gpu_block_ptrs_flat = [
            tensor.data_ptr()
            for blocks_in_one_gpu in imported_gpu_blocks
            for tensor in blocks_in_one_gpu
        ]
        self._update_gpu_block_ptrs(gpu_block_ptrs_flat)
        self.gpu_blocks = imported_gpu_blocks
        return len(gpu_block_ptrs_flat)

    def _use_region_batch(self) -> bool:
        """Whether this transfer can go through the batched path.

        Built means usable.  This used to also require ``num_kv_heads > 1``,
        because the rank-sharing modes (sharded / all_write / rank0_only /
        layer_parallel / rank_rotate) rewrite the per-rank offsets, chunk size
        or layer range and that logic existed only in
        ``TPTransferThreadGroup``.  It now lives in ``RegionBatchGroup`` too --
        carried per request as ``rank_share_mode`` -- so the single-KV-head
        case no longer has to fall back to the per-group loop.
        """
        return getattr(self, "region_batch", None) is not None

    def _is_per_group(self, pool: "_Pool") -> bool:
        """Whether this pool's transfers are described per layer group.

        True for a multi-group worker, and for any pool other than the main one
        -- an SWA pool has its own geometry even when it holds a single group,
        because that geometry lives on the pool rather than on ``self``.

        Two callers, for two reasons that happen to coincide: it selects the
        per-group loop in ``_transfer_impl``, and in ``launch_transfer`` it
        rules out compression, which is sized for the main uniform pool only.
        """
        return (pool.pool_id is not PoolId.FULL_KV
                or self.tp_group_transfer_groups is not None)

    def _pool_for(self, op: Optional[WorkerTransferOp]) -> "_Pool":
        """Which pool an op addresses.

        The only thing the pool changes about a transfer is which slot-id space
        the block ids index -- same direction, same layout family, same worker.
        So it is a lookup here instead of a whole second worker upstream.
        """
        pool_id = PoolId.FULL_KV if op is None else getattr(
            op, "pool_id", PoolId.FULL_KV)
        pool = self._pools.get(pool_id)
        if pool is None:
            raise RuntimeError(
                f"[worker {self.worker_id}] got a {pool_id.name} op but this "
                f"worker has no {pool_id.name} pool registered")
        return pool

    def _transfer_impl(self,
                       src_block_ids: torch.Tensor,
                       dst_block_ids: torch.Tensor,
                       transfer_type: TransferType,
                       pool: Optional["_Pool"] = None,
                       **kwargs: Any,
                       )->None:
        assert src_block_ids.dtype == torch.int64
        assert dst_block_ids.dtype == torch.int64
        assert len(src_block_ids) == len(dst_block_ids)
        pool = self._pools[PoolId.FULL_KV] if pool is None else pool

        if transfer_type == TransferType.H2D:
            gpu_block_id_list = dst_block_ids
            cpu_block_id_list = src_block_ids
            use_ce_transfer = self.use_ce_transfer_h2d
            transfer_num_cta = self.transfer_num_cta_h2d
        elif transfer_type == TransferType.D2H:
            gpu_block_id_list = src_block_ids
            cpu_block_id_list = dst_block_ids
            use_ce_transfer = self.use_ce_transfer_d2h
            transfer_num_cta = self.transfer_num_cta_d2h
        else:
            raise ValueError(f"Invalid transfer type: {transfer_type} for GPUCPUTransferWorker")


        assert len(gpu_block_id_list) == len(cpu_block_id_list)

        if len(gpu_block_id_list) == 0:
            return

        # sync=False launches and returns; we drain below. The observable
        # contract of _transfer_impl is unchanged -- it still returns only once
        # the data has landed.
        launch_sync = not self._use_async_launch

        if pool.pool_id is PoolId.MAMBA and pool.mamba_fused_only:
            # Group-major strides do not describe this slot.  One kernel per
            # original layer, every slot in the batch, explicit byte offsets.
            if not self._mamba_batched_layer_kernel or self._mamba_layout is None:
                raise RuntimeError(
                    "irregular layer-packed Mamba slots require "
                    "mamba.batched_layer_kernel"
                )
            if self.region_batch is None:
                raise RuntimeError(
                    "irregular layer-packed Mamba transfer requires RegionBatchGroup"
                )
            self._submit_fused_mamba_slot(
                gpu_block_id_list,
                cpu_block_id_list,
                transfer_type == TransferType.H2D,
                transfer_num_cta,
                launch_sync,
            )
            return

        if self._use_region_batch():
            # Every region in one fan-out: each rank walks the request list on
            # its own stream, so region N+1's launch overlaps region N's copy
            # and there is a single join for the whole batch.
            #
            # region_indices restricts the batch to this pool's regions, so the
            # block ids are read against the pool they belong to. share_mode is
            # what used to be TPTransferThreadGroup's job: with it carried per
            # request, the single-KV-head case no longer has to fall back.
            self.region_batch.submit(
                make_requests(
                    self.region_batch.num_regions,
                    gpu_block_id_list,
                    cpu_block_id_list,
                    transfer_type == TransferType.H2D,
                    transfer_num_cta=transfer_num_cta,
                    use_ce_transfer=use_ce_transfer,
                    share_mode=self._rank_share_mode,
                    region_indices=pool.region_indices,
                ),
                launch_sync,
            )
            if self._use_async_launch:
                self.region_batch.wait_all_streams()
        elif self._is_per_group(pool):
            # One call per group. With launch_sync=False every group is in
            # flight at once instead of one at a time.
            for gp in pool.thread_groups:
                gp['tp_thread_group'].tp_group_transfer(
                    gpu_block_id_list,
                    cpu_block_id_list,
                    gp['cpu_kv_stride'],
                    gp['cpu_layer_stride'],
                    gp['cpu_block_stride'],
                    gp['cpu_tp_stride'],
                    transfer_num_cta,
                    transfer_type == TransferType.H2D,
                    use_ce_transfer,
                    0,                 # start_layer_id (always 0 within group)
                    gp['num_layers'],  # all layers in this group
                    pool.kv_dim if pool.pool_id == PoolId.MAMBA else self.kv_dim,
                    pool.num_kv_heads if pool.pool_id == PoolId.MAMBA else self.num_kv_heads,
                    self.kv_shared_across_ranks_mode,
                    0,                 # designated_rank
                    launch_sync,
                )
            if self._use_async_launch:
                for gp in pool.thread_groups:
                    gp['tp_thread_group'].wait_all_streams()
        else:
            self.tp_transfer_thread_group.tp_group_transfer(
                gpu_block_id_list,
                cpu_block_id_list,
                self.cpu_kv_stride_in_bytes,
                self.cpu_layer_stride_in_bytes,
                self.cpu_block_stride_in_bytes,
                self.cpu_tp_stride_in_bytes,
                transfer_num_cta,
                transfer_type == TransferType.H2D,
                use_ce_transfer,
                0,                  # start_layer_id (whole-model)
                self.num_layers,    # layer_granularity = all layers
                self.kv_dim,
                self.num_kv_heads,
                self.kv_shared_across_ranks_mode,
                0,                  # designated_rank
                launch_sync,
            )
            if self._use_async_launch:
                self.tp_transfer_thread_group.wait_all_streams()


    def _compiled_requests(
        self, active_pools: Union[FrozenSet[PoolId], bool],
    ) -> LayerwiseRequests:
        """The plan for one layerwise shape, built on first use and reused.

        Building it is not free -- at DSv4 scale it is 128 ``RegionRequest``
        constructions plus 11 pybind setter calls each, per transfer, for a
        result that is byte-identical every time. Since none of those 11 fields
        depend on the op (see ``LayerwiseRequests``), the whole thing is cached.

        Keyed on the pools with non-empty ids: skipped members change both
        the request list and the set of layers requiring an empty signal.
        A boolean is accepted for older callers (full KV plus optional SWA).

        Submissions are serialized on the worker thread. pybind11 copies each
        RegionRequest into the C++ vector, and launch_layerwise joins the
        launch threads before returning. Rebinding a cached request
        replaces its tensor handles, never the prior tensor's contents. Thus
        pipelining is safe too: C++ owns its copied handles during launch, and
        the caller's per-token keepalive owns all ids until the DMA drains.
        """
        if isinstance(active_pools, bool):
            active_pools = frozenset(
                (PoolId.FULL_KV, PoolId.SWA) if active_pools
                else (PoolId.FULL_KV,))
        else:
            active_pools = frozenset(active_pools)
        cached = self._request_cache.get(active_pools)
        if cached is not None:
            return cached

        requests: List["c_ext.RegionRequest"] = []
        pool_of: List[PoolId] = []
        # Per shape, not per worker: an op with no SWA blocks leaves every
        # SWA-only layer uncovered too.
        empty_layers: List[int] = []
        for layer, members in enumerate(self._layer_milestones):
            live = [m for m in members if m[0] in active_pools]
            if not live:
                empty_layers.append(layer)
                continue
            for pool_id, region_index, local_layer in live:
                req = make_requests(
                    self.region_batch.num_regions,
                    # Placeholders; every submit rebinds both tensors.
                    _EMPTY_BLOCK_IDS,
                    _EMPTY_BLOCK_IDS,
                    True,  # layerwise is CPU->GPU only
                    transfer_num_cta=self.transfer_num_cta_h2d,
                    use_ce_transfer=self.use_ce_transfer_h2d,
                    share_mode=self._rank_share_mode,
                    region_indices=[region_index],
                    layer_id=local_layer,
                    # PER_LAYER pins this to 1: a coarser batch would post
                    # layer L's fd only after L+1 had also landed, so the
                    # consumer would read a layer it was told was ready.
                    layer_granularity=self._completion.layer_granularity(1),
                )[0]
                req.milestone_layer = layer
                requests.append(req)
                pool_of.append(pool_id)

        if (self._mamba_batched_layer_kernel and self._mamba_layout is not None
                and any(pool_id is PoolId.MAMBA for pool_id in pool_of)):
            self._annotate_mamba_batch(requests, pool_of)

        compiled = LayerwiseRequests(requests, pool_of, empty_layers)
        self._request_cache[active_pools] = compiled
        return compiled

    def _annotate_mamba_batch(self, requests, pool_of) -> None:
        """One fused kernel per original layer; later Mamba members are covered."""
        if self._mamba_layout is None:
            raise RuntimeError("batched Mamba kernel requires a slot layout")
        roles = batch_roles_for_requests(
            ["MAMBA" if pool_id is PoolId.MAMBA else pool_id.name
             for pool_id in pool_of],
            [int(getattr(req, "milestone_layer", -1)) for req in requests],
            self._mamba_layout,
        )
        mamba_pool = self._pools[PoolId.MAMBA]
        host_base = int(self.mamba_cpu_tensor.data_ptr())
        for req, role in zip(requests, roles, strict=True):
            if role.role == "other":
                continue
            req.mamba_batch_leader = role.role == "leader"
            req.mamba_batch_covered = role.role == "covered"
            if role.role != "leader":
                continue
            req.mamba_host_base = host_base
            req.mamba_host_layer_offset = int(role.host_offset)
            req.mamba_slot_stride = int(self._mamba_layout.slot_stride)
            req.mamba_member_region = [
                int(mamba_pool.region_indices[group])
                for group in role.member_group_indices
            ]
            req.mamba_member_local_layer = [int(v) for v in role.member_local_layers]
            req.mamba_member_offset = [int(v) for v in role.member_offsets_in_layer]
            req.mamba_member_bytes = [int(v) for v in role.member_nbytes]

    def _submit_fused_mamba_slot(
        self,
        gpu_block_ids: torch.Tensor,
        cpu_block_ids: torch.Tensor,
        is_host_to_device: bool,
        transfer_num_cta: int,
        launch_sync: bool,
    ) -> None:
        """Whole-slot copy of an irregular layout: one kernel per original layer."""
        from flexkv.c_ext import RegionRequest

        if self._mamba_layout is None or self.region_batch is None:
            raise RuntimeError("fused Mamba slot copy is not available on this worker")
        mamba_pool = self._pools[PoolId.MAMBA]
        host_base = int(self.mamba_cpu_tensor.data_ptr())
        requests = []
        for launch in plan_mamba_layer_launches(
            self._mamba_layout,
            batched=True,
            index_off_copy_stream=self._mamba_index_off_copy_stream,
        ):
            req = RegionRequest()
            req.region_index = int(
                mamba_pool.region_indices[launch.members[0].group_index]
            )
            req.gpu_block_id_tensor = gpu_block_ids
            req.cpu_block_id_tensor = cpu_block_ids
            req.layer_id = 0
            req.layer_granularity = 1
            req.is_host_to_device = is_host_to_device
            req.transfer_num_cta = transfer_num_cta
            req.mamba_batch_leader = True
            req.mamba_host_base = host_base
            req.mamba_host_layer_offset = int(launch.host_offset)
            req.mamba_slot_stride = int(launch.slot_stride)
            req.mamba_member_region = [
                int(mamba_pool.region_indices[member.group_index])
                for member in launch.members
            ]
            req.mamba_member_local_layer = [
                int(member.local_layer) for member in launch.members
            ]
            req.mamba_member_offset = [
                int(member.offset_in_layer) for member in launch.members
            ]
            req.mamba_member_bytes = [int(member.nbytes) for member in launch.members]
            requests.append(req)
        self.region_batch.submit(requests, launch_sync)
        if self._use_async_launch:
            self.region_batch.wait_all_streams()

    def _layerwise_transfer_impl(
        self,
        cpu_block_ids: torch.Tensor,
        gpu_block_ids: torch.Tensor,
        swa_cpu_block_ids: Optional[torch.Tensor],
        swa_gpu_block_ids: Optional[torch.Tensor],
        counter_id: int,
        layer_id: int = 0,
        layer_granularity: int = -1,
        *,
        mamba_cpu_block_ids: Optional[torch.Tensor] = None,
        mamba_gpu_block_ids: Optional[torch.Tensor] = None,
    ) -> Optional[int]:
        """One H2D transfer, launched and notified one original layer at a time.

        Same regions and the same fan-out as a whole-block H2D; the only
        difference is that each request is tagged with the model layer it
        completes, so C++ can record a marker after that layer's last launch
        and post the consumer's eventfd when every rank's marker fires.

        The batch is one request per (region, layer) member across all active
        pools, in ascending layer order. Full KV, SWA and Mamba bind their own
        slot ids, and a layer posts once after all its members have landed.

        Returns ``None`` once the transfer has landed (the blocking path), or a
        completion token the caller must poll before recycling the source
        blocks (the pipelined path).
        """
        if self.region_batch is None:
            raise RuntimeError(
                f"[worker {self.worker_id}] layerwise transfer needs the "
                "region batch path; this build's extension has no "
                "RegionBatchGroup")
        ids_by_pool = {
            PoolId.FULL_KV: (gpu_block_ids, cpu_block_ids),
            PoolId.SWA: (swa_gpu_block_ids, swa_cpu_block_ids),
            PoolId.MAMBA: (mamba_gpu_block_ids, mamba_cpu_block_ids),
        }
        active_pools = set()
        for pool_id, (gpu_ids, cpu_ids) in ids_by_pool.items():
            cpu_count = 0 if cpu_ids is None else cpu_ids.numel()
            gpu_count = 0 if gpu_ids is None else gpu_ids.numel()
            if cpu_count != gpu_count:
                raise ValueError(
                    f"{pool_id.name} layerwise source/destination id count mismatch")
            if not cpu_count:
                continue
            if pool_id not in self._pools:
                raise RuntimeError(
                    f"[worker {self.worker_id}] layerwise op carries "
                    f"{pool_id.name} block ids but this worker has no "
                    f"{pool_id.name} pool registered")
            active_pools.add(pool_id)
        plan = self._compiled_requests(frozenset(active_pools))
        # Use the stage's original layer space, not the first Full-KV group's
        # size: hybrid stages can have Mamba-only (or entirely empty) layers.
        num_layers = getattr(self, "_num_original_layers", self.num_layers)
        start = int(layer_id or 0)
        if layer_granularity is None or int(layer_granularity) < 0:
            end = num_layers
        else:
            end = min(start + int(layer_granularity), num_layers)
        requests = []
        # strict: the two lists are built in lockstep, and a silent truncation
        # here would drop requests and hang the consumer on an unposted fd.
        for req, pool_id in zip(plan.requests, plan.pool_of, strict=True):
            milestone = int(getattr(req, "milestone_layer", -1))
            if milestone < start or milestone >= end:
                continue
            req.gpu_block_id_tensor, req.cpu_block_id_tensor = \
                ids_by_pool[pool_id]
            requests.append(req)
        empty_layers = [
            layer for layer in plan.empty_layers if start <= layer < end
        ]
        if not requests and not empty_layers:
            return None

        if not self._layerwise_pipeline:
            self.region_batch.submit_layerwise(
                requests, empty_layers, counter_id)
            # Launched, not landed. Returning here would let the engine recycle
            # the source blocks while DMA is still reading them -- and we cannot
            # drain inline before the posts, because the consumer is blocked on
            # the very eventfds this transfer still has to write.
            ok, err = self.region_batch.wait_layer_completion(
                self._layerwise_completion_timeout_s)
            if not ok:
                raise RuntimeError(
                    f"[worker {self.worker_id}] layerwise transfer did not "
                    f"complete: {err}")
            return None

        # Pipelined: the same launches, but the drain becomes a marker we poll
        # later. The source blocks still must not be recycled before it fires,
        # which is why the caller keeps the tensors alive via the returned
        # token's keepalive entry rather than relying on this frame.
        return self.region_batch.submit_layerwise_async(
            requests, empty_layers, counter_id)

    def has_deferred_completions(self) -> bool:
        return bool(self._layerwise_inflight)

    def poll_deferred_completions(self) -> None:
        if self._layerwise_inflight:
            self._reap_layerwise(block=False)

    def _drain_layerwise_failure(self) -> bool:
        """A failed marker/submit is not proof that source slots are reusable."""
        try:
            if self.region_batch is None:
                raise RuntimeError("no region batch to drain")
            self.region_batch.wait_all_streams()
            return True
        except Exception as exc:  # noqa: BLE001
            flexkv_logger.error(
                "[worker %s] cannot drain failed layerwise transfer; retaining "
                "source slots and block ids: %s", self.worker_id, exc,
                exc_info=True)
            return False

    def drain_deferred_completions(self) -> None:
        if not self._layerwise_inflight:
            return
        if self.region_batch is None:
            # No engine can prove that DMA stopped. Retain ids and do not tell
            # the engine to recycle their source slots, even during teardown.
            self._drain_layerwise_failure()
            return
        deadline = time.monotonic() + self._layerwise_completion_timeout_s
        while self._layerwise_inflight and time.monotonic() < deadline:
            self._reap_layerwise(block=False)
            if self._layerwise_inflight:
                time.sleep(0.0005)
        if self._layerwise_inflight:
            flexkv_logger.error(
                "[worker %s] %d deferred layerwise ops still undrained after "
                "%.1fs; draining streams before reporting failure",
                self.worker_id, len(self._layerwise_inflight),
                self._layerwise_completion_timeout_s)
            if not self._drain_layerwise_failure():
                return
            for token, op_id, _, _ in self._layerwise_inflight:
                if token:
                    self.region_batch.close_completion(token)
                self._report_layerwise_results(op_id, False)
            self._layerwise_inflight.clear()

    def _reap_layerwise(self, *, block: bool) -> None:
        """Report completion for launched layerwise ops whose drain has fired.

        ``block=False`` is the fast path off the worker's main loop: poll, free
        what is done, leave the rest. ``block=True`` is for the admission gate
        and shutdown, where we must not return while a slot is still needed.

        A failed or timed-out op is reported as a failure rather than retried:
        its graph has to learn about it, and the pinned source blocks cannot be
        released until the DMA is provably not reading them.
        """
        if not self._layerwise_inflight:
            return
        while self._layerwise_inflight:
            still: List[Tuple[int, Any, float, Any]] = []
            progressed = False
            for token, op_id, deadline, keepalive in self._layerwise_inflight:
                done, ok, err = (
                    self.region_batch.poll_layer_completion(token) if token
                    else (True, False, "submission failed before returning a token"))
                timed_out = time.monotonic() > deadline
                if not done and not timed_out:
                    still.append((token, op_id, deadline, keepalive))
                    continue
                if not ok or timed_out:
                    flexkv_logger.error(
                        "[worker %s] layerwise op %s failed or timed out: %s; "
                        "draining streams before reporting failure",
                        self.worker_id, op_id, err)
                    if not self._drain_layerwise_failure():
                        # An expired deadline also preserves failure if a
                        # subsequent marker query succeeds. Never report a
                        # timed-out op as success or release its ids early.
                        still.append((token, op_id, 0.0, keepalive))
                        continue
                    if token:
                        self.region_batch.close_completion(token)
                    ok = False
                progressed = True
                self._report_layerwise_results(op_id, bool(ok))
            self._layerwise_inflight = still
            if not block:
                return
            if len(still) < self._layerwise_max_inflight:
                return
            if not progressed:
                # Every slot is busy and nothing moved: yield rather than spin
                # a core. Short enough not to matter against a transfer.
                time.sleep(0.0002)

    def _report_layerwise_results(self, op_ids: Any, ok: bool) -> None:
        """One merged submission owns one token but several upstream op ids."""
        if isinstance(op_ids, (tuple, list)):
            for op_id in op_ids:
                self._report_layerwise_result(op_id, ok)
        else:
            self._report_layerwise_result(op_ids, ok)

    def _report_layerwise_result(self, op_id: int, ok: bool) -> None:
        try:
            self.finished_ops_queue.put(
                (op_id, True, None) if ok else (op_id, False, None))
        except Exception as e:  # noqa: BLE001
            flexkv_logger.error(
                "[worker %s] failed to report layerwise op %d: %s",
                self.worker_id, op_id, e, exc_info=True)

    def _launch_layerwise(self, transfer_op: WorkerLayerwiseTransferOp) -> bool:
        src = torch.from_numpy(
            transfer_op.src_block_ids_h2d).to(dtype=torch.int64).pin_memory()
        dst = torch.from_numpy(
            transfer_op.dst_block_ids_h2d).to(dtype=torch.int64).pin_memory()
        if transfer_op.swa_src_block_ids_h2d.size > 0:
            swa_src = torch.from_numpy(
                transfer_op.swa_src_block_ids_h2d).to(
                    dtype=torch.int64).pin_memory()
            swa_dst = torch.from_numpy(
                transfer_op.swa_dst_block_ids_h2d).to(
                    dtype=torch.int64).pin_memory()
        else:
            swa_src = swa_dst = None
        if len(getattr(transfer_op, "mamba_src_block_ids_h2d", ())) > 0:
            mamba_src = torch.from_numpy(
                transfer_op.mamba_src_block_ids_h2d).to(
                    dtype=torch.int64).pin_memory()
            mamba_dst = torch.from_numpy(
                transfer_op.mamba_dst_block_ids_h2d).to(
                    dtype=torch.int64).pin_memory()
        else:
            mamba_src = mamba_dst = None

        if self._layerwise_pipeline:
            # Make room before launching, not after: the bound is on ops whose
            # source blocks are pinned, and this one's are pinned from the
            # submit onwards.
            self._reap_layerwise(block=True)

        token = None
        keepalive = (src, dst, swa_src, swa_dst, mamba_src, mamba_dst)
        try:
            start_time = time.time()
            token = self._layerwise_transfer_impl(
                src, dst, swa_src, swa_dst, transfer_op.counter_id,
                layer_id=int(getattr(transfer_op, "layer_id", 0) or 0),
                layer_granularity=int(
                    getattr(transfer_op, "layer_granularity", -1) or -1),
                mamba_cpu_block_ids=mamba_src,
                mamba_gpu_block_ids=mamba_dst,
            )
            end_time = time.time()

            transfer_size = self._pools[PoolId.FULL_KV].bytes_per_block * len(src)
            for pool_id, ids in ((PoolId.SWA, swa_src), (PoolId.MAMBA, mamba_src)):
                pool = self._pools.get(pool_id)
                if ids is not None and pool is not None:
                    transfer_size += pool.bytes_per_block * len(ids)
            self._log_transfer_performance(
                transfer_op, transfer_size, start_time, end_time)
        except Exception:  # noqa: BLE001 - a partial submit may already have DMA
            flexkv_logger.error(
                "[worker %s] layerwise op %s submission failed",
                self.worker_id, transfer_op.transfer_op_id, exc_info=True)
            if self._drain_layerwise_failure():
                if token is not None:
                    self.region_batch.close_completion(token)
                raise
            # Zero denotes a failed submit without a completion token. The
            # ordinary reaper will retry the drain, retaining every pool's ids.
            self._layerwise_inflight.append((
                token or 0, transfer_op.transfer_op_id, 0.0, keepalive))
            return DEFERRED_COMPLETION

        if token is None:
            return True
        # Deferred: the op is not complete, so do not let the caller report it.
        # _reap_layerwise owns the reporting from here, and the keepalive keeps
        # the block-id tensors (which the DMA reads) alive until it does.
        self._layerwise_inflight.append((
            token,
            transfer_op.transfer_op_id,
            time.monotonic() + self._layerwise_completion_timeout_s,
            keepalive,
        ))
        return DEFERRED_COMPLETION

    def flush_layerwise_group(self) -> None:
        """Submit the ops collected since the last input-pipe drain.

        One prefill batch shares one counter_id. Submitting all of its ops in a
        single C++ call lets ``launch_layerwise`` group the kernels by
        milestone_layer, so the GPU executes layer 0 of every request before
        layer 1 of any request, and one marker per layer covers the whole
        batch. That is the ordering HiCache gets from ``merge_ops``.
        """
        if not self._merge_pending:
            return
        pending, self._merge_pending = self._merge_pending, {}
        for counter_id in sorted(pending):
            ops = pending[counter_id]
            if len(ops) == 1:
                self._submit_layerwise_single(ops[0])
            else:
                self._submit_layerwise_group(ops)

    def _submit_layerwise_single(self, op: Any) -> None:
        status = self._launch_layerwise(op)
        if status is DEFERRED_COMPLETION:
            return
        self._report_layerwise_result(op.transfer_op_id, bool(status))

    def _submit_layerwise_group(self, ops: List[Any]) -> None:
        ref = ops[0]
        compatible = all(
            o.counter_id == ref.counter_id
            and o.layer_id == ref.layer_id
            and o.layer_granularity == ref.layer_granularity
            and (o.src_block_ids_h2d.size > 0)
                == (ref.src_block_ids_h2d.size > 0)
            and (o.swa_src_block_ids_h2d.size > 0)
                == (ref.swa_src_block_ids_h2d.size > 0)
            and bool(len(getattr(o, "mamba_src_block_ids_h2d", ())))
                == bool(len(getattr(ref, "mamba_src_block_ids_h2d", ())))
            for o in ops[1:]
        )
        if not compatible:
            flexkv_logger.warning(
                "[worker %s] incompatible layerwise ops in counter %d; "
                "falling back to per-op submission",
                self.worker_id, ref.counter_id)
            for op in ops:
                self._submit_layerwise_single(op)
            return

        n = len(ops)
        num_layers = getattr(self, "_num_original_layers", self.num_layers)
        start_layer = int(getattr(ref, "layer_id", 0) or 0)
        granularity = int(getattr(ref, "layer_granularity", -1) or -1)
        end_layer = (num_layers if granularity < 0 else
                     min(start_layer + granularity, num_layers))
        all_layers = list(range(start_layer, end_layer))

        def post_tokens(count: int) -> None:
            # submit_layerwise([], all_layers) only calls post_empty() for each
            # layer: one eventfd token per layer, no kernel and no drain marker.
            for _ in range(count):
                try:
                    self.region_batch.submit_layerwise(
                        [], all_layers, ref.counter_id)
                except Exception as exc:  # noqa: BLE001
                    flexkv_logger.error(
                        "[worker %s] failed to post a layer token for counter "
                        "%d: %s", self.worker_id, ref.counter_id, exc)

        real_posted = False
        submit_started = False
        token = None
        keepalive = ()
        try:
            src = torch.from_numpy(np.concatenate(
                [o.src_block_ids_h2d for o in ops])).to(
                    dtype=torch.int64).pin_memory()
            dst = torch.from_numpy(np.concatenate(
                [o.dst_block_ids_h2d for o in ops])).to(
                    dtype=torch.int64).pin_memory()
            if ref.swa_src_block_ids_h2d.size > 0:
                swa_src = torch.from_numpy(np.concatenate(
                    [o.swa_src_block_ids_h2d for o in ops])).to(
                        dtype=torch.int64).pin_memory()
                swa_dst = torch.from_numpy(np.concatenate(
                    [o.swa_dst_block_ids_h2d for o in ops])).to(
                        dtype=torch.int64).pin_memory()
            else:
                swa_src = swa_dst = None
            if len(getattr(ref, "mamba_src_block_ids_h2d", ())) > 0:
                mamba_src = torch.from_numpy(np.concatenate(
                    [o.mamba_src_block_ids_h2d for o in ops])).to(
                        dtype=torch.int64).pin_memory()
                mamba_dst = torch.from_numpy(np.concatenate(
                    [o.mamba_dst_block_ids_h2d for o in ops])).to(
                        dtype=torch.int64).pin_memory()
            else:
                mamba_src = mamba_dst = None

            if self._layerwise_pipeline:
                self._reap_layerwise(block=True)
            # One real submission; C++ groups the merged block ids by layer and
            # records one IPC marker per layer covering all n requests.
            keepalive = (src, dst, swa_src, swa_dst, mamba_src, mamba_dst)
            start_time = time.time()
            submit_started = True
            token = self._layerwise_transfer_impl(
                src, dst, swa_src, swa_dst, ref.counter_id,
                layer_id=start_layer,
                layer_granularity=granularity,
                mamba_cpu_block_ids=mamba_src,
                mamba_gpu_block_ids=mamba_dst,
            )
            end_time = time.time()
            real_posted = True
            # The consumer expects one token per restore, so post the other
            # n-1 after the real markers are on the stream.
            post_tokens(n - 1)
            flexkv_logger.info(
                "[FlexKV-Merge] worker=%s counter=%d ops=%d layers=%d "
                "tokens_per_layer=%d", self.worker_id, ref.counter_id,
                n, len(all_layers), n)
            for op in ops:
                transfer_size = sum(
                    self._pools[pool_id].bytes_per_block * len(ids)
                    for pool_id, ids in (
                        (PoolId.FULL_KV, op.src_block_ids_h2d),
                        (PoolId.SWA, op.swa_src_block_ids_h2d),
                        (PoolId.MAMBA, getattr(op, "mamba_src_block_ids_h2d", ())),
                    ) if len(ids) and pool_id in self._pools)
                self._log_transfer_performance(
                    op, transfer_size, start_time, end_time)
            if token is None:
                for op in ops:
                    self._report_layerwise_result(op.transfer_op_id, True)
                return
            op_ids = tuple(o.transfer_op_id for o in ops)
            self._layerwise_inflight.append((
                token, op_ids,
                time.monotonic() + self._layerwise_completion_timeout_s,
                keepalive,
            ))
        except Exception as exc:  # noqa: BLE001
            flexkv_logger.error(
                "[worker %s] merged layerwise submission failed for %d ops in "
                "counter %d: %s", self.worker_id, n, ref.counter_id, exc,
                exc_info=True)
            # Keep the consumer out of a deadlock: it still expects n tokens
            # per layer even when the transfer itself failed.
            if not real_posted:
                post_tokens(n)
            if submit_started:
                if not self._drain_layerwise_failure():
                    self._layerwise_inflight.append((
                        token or 0, tuple(o.transfer_op_id for o in ops),
                        0.0, keepalive))
                    return
                if token is not None:
                    self.region_batch.close_completion(token)
            for op in ops:
                self._report_layerwise_result(op.transfer_op_id, False)

    def launch_transfer(self, transfer_op: WorkerTransferOp) -> bool:
        if isinstance(transfer_op, WorkerLayerwiseTransferOp):
            if self._merge_layerwise_batch:
                self._merge_pending.setdefault(
                    int(transfer_op.counter_id), []).append(transfer_op)
                return DEFERRED_COMPLETION
            return self._launch_layerwise(transfer_op)
        # Keep the unified worker safe if a whole-op transfer is sent to a
        # PER_LAYER instance. Register before exposing shared-slot ID views;
        # direct-ID inputs are independently pinned by get_transfer_block_ids.
        if (transfer_op.src_slot_id >= 0 or transfer_op.dst_slot_id >= 0) and not self._op_buffer_pinned:
            self._ensure_cuda_device(self._device_ids[0])
            self._pin_op_buffer()
        src_block_ids, dst_block_ids = self.get_transfer_block_ids(transfer_op)
        pool = self._pool_for(transfer_op)
        if self._is_per_group(pool):
            # No compression here: it is sized for the main uniform pool only.
            start_time = time.time()
            self._transfer_impl(
                src_block_ids,
                dst_block_ids,
                transfer_op.transfer_type,
                pool=pool,
            )
            end_time = time.time()

            # Same number the per-group loop used to sum here; precomputed on
            # the pool because thread_groups is empty on the region-batch path.
            transfer_size = (pool.chunk_layer_bytes * transfer_op.valid_block_num
                             * (pool.kv_dim if pool.pool_id == PoolId.MAMBA else self.kv_dim))

            self._log_transfer_performance(
                transfer_op,
                transfer_size,
                start_time,
                end_time,
            )
        else:
            # Uniform path — supports (optional) nvcomp compression.
            self._compressor.run(
                self, src_block_ids=src_block_ids,
                dst_block_ids=dst_block_ids, op=transfer_op)
        return True
