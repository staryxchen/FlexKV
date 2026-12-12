"""CPU tests for Mamba host layout packing, batch dispatch, and knob overrides.

Optimization #3 stays off unless yaml or an env var turns it on.  Env wins
when the variable is set.  The default fingerprint must stay the historical
group-major key; layer packing adds ``mpack=layer`` so L3 cannot mix the two.
"""
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from flexkv.common.config import (
    CacheConfig,
    LayerGroupSpec,
    MambaPoolConfig,
    ModelConfig,
    apply_mamba_transfer_knobs,
    configure_mamba_pool,
    mamba_config_from_user_dict,
    parse_mamba_knob_env,
)
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
def _load_fingerprint():
    # flexkv.external.__init__ pulls the native extension.  The key helper
    # itself is pure Python, so load that file directly.
    path = Path(__file__).resolve().parents[1] / "flexkv/external/mooncake_store_keys.py"
    spec = importlib.util.spec_from_file_location("mamba_layer_pack_keys", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_layout_fingerprint


build_layout_fingerprint = _load_fingerprint()

from flexkv.transfer.mamba_layout import (
    apply_layer_launch,
    batch_roles_for_requests,
    compile_mamba_slot_layout,
    compile_mamba_stage_host_regions,
    compile_mamba_stage_layout,
    index_placement,
    paint_rank_slice,
    plan_mamba_layer_launches,
)
from flexkv.transfer.template import compile_host_regions, compile_stage_host_regions


def _group(indices, head_size, dtype=torch.bfloat16, heads=1):
    return LayerGroupSpec(
        num_layers=len(indices),
        num_kv_heads=heads,
        head_size=head_size,
        layer_indices=list(indices),
        dtype=dtype,
    )


def _model(num_layers=8, tp=2, pp=1):
    model = ModelConfig(
        num_layers=num_layers,
        num_kv_heads=4,
        head_size=64,
        kv_dim=2,
        dtype=torch.bfloat16,
        tp_size=tp,
        pp_size=pp,
        cp_size=1,
        nnodes=1,
        layer_groups=[_group(list(range(num_layers)), 64, heads=4)],
    )
    model.freeze()
    return model


def _cache():
    return CacheConfig(
        tokens_per_block=16,
        enable_cpu=True,
        num_cpu_blocks=64,
        _user_cpu_cache_gb=1.0,
        cpu_mamba_cache_ratio=0.1,
    )


def _clear_knob_env(monkeypatch):
    for name in (
        "FLEXKV_MAMBA_LAYER_CONTIGUOUS_SLOTS",
        "FLEXKV_MAMBA_BATCHED_LAYER_KERNEL",
        "FLEXKV_MAMBA_INDEX_OFF_COPY_STREAM",
    ):
        monkeypatch.delenv(name, raising=False)


def test_knobs_default_off_and_env_overrides_yaml(monkeypatch, tmp_path):
    _clear_knob_env(monkeypatch)
    cfg = MambaPoolConfig(
        layer_contiguous_slots=True,
        batched_layer_kernel=True,
        index_off_copy_stream=True,
    )
    apply_mamba_transfer_knobs(cfg)
    assert cfg.layer_contiguous_slots and cfg.batched_layer_kernel
    assert cfg.index_off_copy_stream

    monkeypatch.setenv("FLEXKV_MAMBA_LAYER_CONTIGUOUS_SLOTS", "0")
    monkeypatch.setenv("FLEXKV_MAMBA_BATCHED_LAYER_KERNEL", "0")
    monkeypatch.setenv("FLEXKV_MAMBA_INDEX_OFF_COPY_STREAM", "yes")
    apply_mamba_transfer_knobs(cfg)
    assert cfg.layer_contiguous_slots is False
    assert cfg.batched_layer_kernel is False
    assert cfg.index_off_copy_stream is True

    path = tmp_path / "flexkv.yaml"
    path.write_text(
        "cpu_cache_gb: 16\n"
        "ssd_cache_gb: 0\n"
        "mamba:\n"
        "  layer_contiguous_slots: false\n"
        "  batched_layer_kernel: false\n"
        "  index_off_copy_stream: false\n"
        "  num_cpu_slots: 4\n"
    )
    monkeypatch.setenv("FLEXKV_MAMBA_LAYER_CONTIGUOUS_SLOTS", "1")
    monkeypatch.setenv("FLEXKV_MAMBA_BATCHED_LAYER_KERNEL", "true")
    monkeypatch.delenv("FLEXKV_MAMBA_INDEX_OFF_COPY_STREAM", raising=False)
    # The file loader also applies the prefetch/checkpoint env helpers, which
    # import the native extension. The knob contract is the yaml mapping plus
    # env override, so load that mapping directly.
    loaded = mamba_config_from_user_dict(yaml.safe_load(path.read_text())["mamba"])
    assert loaded.num_cpu_slots == 4
    assert loaded.layer_contiguous_slots is True
    assert loaded.batched_layer_kernel is True
    assert loaded.index_off_copy_stream is False


def test_knob_env_rejects_garbage_and_batched_without_packing(monkeypatch):
    _clear_knob_env(monkeypatch)
    monkeypatch.setenv("FLEXKV_MAMBA_LAYER_CONTIGUOUS_SLOTS", "maybe")
    with pytest.raises(ValueError, match="FLEXKV_MAMBA_LAYER_CONTIGUOUS_SLOTS"):
        parse_mamba_knob_env("FLEXKV_MAMBA_LAYER_CONTIGUOUS_SLOTS")

    _clear_knob_env(monkeypatch)
    cfg = MambaPoolConfig(batched_layer_kernel=True, layer_contiguous_slots=False)
    with pytest.raises(ValueError, match="must be set together"):
        apply_mamba_transfer_knobs(cfg)

    assert parse_mamba_knob_env("FLEXKV_MAMBA_INDEX_OFF_COPY_STREAM") is None


def test_configure_keeps_default_and_accepts_env(monkeypatch):
    _clear_knob_env(monkeypatch)
    groups = [_group([0, 1], 128), _group([0, 1], 64, dtype=torch.float32)]
    model, cache = _model(), _cache()
    configure_mamba_pool(model, cache, groups)
    assert cache.mamba.layer_contiguous_slots is False
    assert cache.mamba.batched_layer_kernel is False
    assert cache.mamba.index_off_copy_stream is False

    monkeypatch.setenv("FLEXKV_MAMBA_LAYER_CONTIGUOUS_SLOTS", "on")
    monkeypatch.setenv("FLEXKV_MAMBA_BATCHED_LAYER_KERNEL", "1")
    monkeypatch.setenv("FLEXKV_MAMBA_INDEX_OFF_COPY_STREAM", "off")
    cache.mamba = None
    configure_mamba_pool(model, cache, groups)
    assert cache.mamba.layer_contiguous_slots is True
    assert cache.mamba.batched_layer_kernel is True
    assert cache.mamba.index_off_copy_stream is False
    assert cache.mamba.snapshot_bytes > 0


def test_group_major_regions_match_the_historical_compiler():
    groups = [_group([0, 2], 128), _group([0, 2], 64, dtype=torch.float32)]
    layout = compile_mamba_slot_layout(groups, tp_size=2, layer_contiguous=False)
    host = _layout_for(groups, tp_size=2)
    historical = compile_host_regions(groups, host, 1, torch.uint8)
    assert layout.host_regions == historical
    assert layout.stride_uniform
    assert layout.packing == "group_major"
    assert layout.slot_stride == host.get_block_stride()
    assert layout.rank_bytes * layout.tp_size == layout.slot_stride
    paint_rank_slice(layout)
    # Same original layer, two groups: not one contiguous span.
    assert any(not span.contiguous for span in layout.layers)


def test_layer_packing_is_contiguous_and_same_size():
    groups = [_group([0, 2], 128), _group([0, 2], 64, dtype=torch.float32)]
    old = compile_mamba_slot_layout(groups, tp_size=2, layer_contiguous=False)
    new = compile_mamba_slot_layout(groups, tp_size=2, layer_contiguous=True)
    assert new.packing == "layer_contiguous"
    assert new.rank_bytes == old.rank_bytes
    assert new.slot_stride == old.slot_stride
    assert new.stride_uniform
    paint_rank_slice(new)
    by_layer = {span.original_layer: span for span in new.layers}
    assert set(by_layer) == {0, 2}
    for span in by_layer.values():
        assert span.contiguous
        assert span.offset_in_slot % 8 == 0 and span.nbytes % 8 == 0
        assert len(span.members) == 2
        # temporal (128 bf16 = 256 B) then conv (64 fp32 = 256 B), group order.
        assert span.members[0].offset_in_layer == 0
        assert span.members[1].offset_in_layer == span.members[0].nbytes
        assert span.members[0].nbytes == 1 * 128 * 2
        assert span.members[1].nbytes == 1 * 64 * 4
    # The two layers are separated by exactly one layer's bytes, not by a
    # whole group (group-major would put both of group 0 first).
    assert by_layer[2].offset_in_slot == by_layer[0].offset_in_slot + by_layer[0].nbytes
    assert new.host_regions[0].base_offset == by_layer[0].members[0].offset_in_slot
    assert new.host_regions[1].base_offset == by_layer[0].members[1].offset_in_slot
    assert new.host_regions[0].layer_stride == by_layer[0].nbytes


def test_pp_stage_local_ids_do_not_merge_and_partition_the_slot():
    # Each stage renumbers layer ids from 0.  They are different layers.
    groups = [_group([0, 1], 64), _group([0, 1], 64)]
    full = compile_mamba_slot_layout(
        groups, tp_size=1, layer_contiguous=True, stage_group_counts=(1, 1),
    )
    assert full.stride_uniform
    paint_rank_slice(full)
    stage0 = [span for span in full.layers if span.stage_index == 0]
    stage1 = [span for span in full.layers if span.stage_index == 1]
    assert [span.original_layer for span in stage0] == [0, 1]
    assert [span.original_layer for span in stage1] == [0, 1]
    assert stage0[-1].offset_in_slot + stage0[-1].nbytes == stage1[0].offset_in_slot
    # A stage-0 layer is only the first group, not both groups' "layer 0".
    assert len(stage0[0].members) == 1
    assert stage0[0].members[0].group_index == 0
    assert stage1[0].members[0].group_index == 1

    view = compile_mamba_stage_layout(
        groups, slice(1, 2), tp_size=1, layer_contiguous=True,
        stage_group_counts=(1, 1),
    )
    assert view.slot_stride == full.slot_stride
    assert view.rank_bytes == full.rank_bytes
    assert view.layers[0].members[0].group_index == 0  # renumbered
    assert view.layers[0].offset_in_slot == stage1[0].offset_in_slot
    assert view.host_regions[0].base_offset == stage1[0].offset_in_slot

    empty = compile_mamba_stage_layout(
        groups, slice(2, 2), tp_size=1, layer_contiguous=True,
        stage_group_counts=(1, 1),
    )
    assert empty.layers == () and empty.host_regions == ()
    assert empty.slot_stride == full.slot_stride


def test_flag_off_stage_regions_match_historical_compiler():
    groups = [_group([1, 3], 128), _group([1, 3], 64, dtype=torch.float32),
              _group([0, 2], 128), _group([0, 2], 64, dtype=torch.float32)]
    host = _layout_for(groups, tp_size=2)
    for stage in (slice(0, 2), slice(2, 4)):
        got = compile_mamba_stage_host_regions(
            groups, stage, host, 1, torch.uint8,
            layer_contiguous=False, allow_empty=True,
        )
        expected = compile_stage_host_regions(
            groups, stage, host, 1, torch.uint8, allow_empty=True,
        )
        assert got == expected


def test_irregular_packing_requires_the_batched_kernel(monkeypatch):
    _clear_knob_env(monkeypatch)
    # Three temporal layers, conv only on the ends: the temporal gaps differ.
    groups = [_group([0, 1, 2], 64), _group([0, 2], 64)]
    packed = compile_mamba_slot_layout(groups, tp_size=1, layer_contiguous=True)
    assert packed.packing == "layer_contiguous"
    assert not packed.stride_uniform
    paint_rank_slice(packed)
    layer1 = next(span for span in packed.layers if span.original_layer == 1)
    assert len(layer1.members) == 1
    assert layer1.contiguous

    model, cache = _model(num_layers=4, tp=1), _cache()
    cache.mamba = MambaPoolConfig(layer_contiguous_slots=True, batched_layer_kernel=False)
    with pytest.raises(ValueError, match="batched_layer_kernel"):
        configure_mamba_pool(model, cache, groups)

    cache = _cache()
    cache.mamba = MambaPoolConfig(layer_contiguous_slots=True, batched_layer_kernel=True)
    configure_mamba_pool(model, cache, groups)
    assert cache.mamba.enabled
    assert cache.mamba.snapshot_bytes == packed.slot_stride


def test_launch_plan_batches_one_layer_and_places_indexes():
    groups = [_group([0, 1], 128), _group([0, 1], 64, dtype=torch.float32)]
    layout = compile_mamba_slot_layout(groups, tp_size=2, layer_contiguous=True)
    per_member = plan_mamba_layer_launches(
        layout, batched=False, index_off_copy_stream=False,
    )
    batched = plan_mamba_layer_launches(
        layout, batched=True, index_off_copy_stream=True,
    )
    assert len(per_member) == 4  # 2 layers * 2 members
    assert len(batched) == 2
    assert all(len(launch.members) == 2 for launch in batched)
    assert [launch.original_layer for launch in batched] == [0, 1]
    assert batched[0].nbytes == sum(m.nbytes for m in batched[0].members)
    assert batched[0].index_placement == "host+index"
    assert per_member[0].index_placement == "copy"
    assert index_placement(batched_kernel=False, index_off_copy_stream=True) == "index"
    assert index_placement(batched_kernel=True, index_off_copy_stream=False) == "host+copy"

    group_major = compile_mamba_slot_layout(groups, tp_size=2, layer_contiguous=False)
    with pytest.raises(ValueError, match="layer-contiguous"):
        plan_mamba_layer_launches(group_major, batched=True, index_off_copy_stream=False)


def test_reference_copy_roundtrips_a_batch_of_slots_for_one_layer():
    groups = [_group([0, 1], 128), _group([0, 1], 64, dtype=torch.float32)]
    layout = compile_mamba_slot_layout(groups, tp_size=2, layer_contiguous=True)
    launches = plan_mamba_layer_launches(
        layout, batched=True, index_off_copy_stream=True,
    )
    nslots = 3
    host = bytearray(nslots * layout.slot_stride)
    gpu = {}
    for span in layout.layers:
        for member in span.members:
            gpu[(member.group_index, member.local_layer)] = bytearray(nslots * member.nbytes)
    # Paint rank 1's layer 0 with a recognizable pattern, both slots 0 and 2.
    launch = launches[0]
    assert launch.original_layer == 0
    for slot, value in ((0, 0x11), (2, 0x5A)):
        base = slot * layout.slot_stride + 1 * layout.rank_bytes + launch.host_offset
        for i in range(launch.nbytes):
            host[base + i] = (value + i) & 0xFF
    apply_layer_launch(
        host, gpu, launch, cpu_slots=[0, 2], gpu_slots=[2, 1],
        rank=1, is_host_to_device=True,
    )
    # Slot 1 on the host was not selected; GPU slot 4 must not contain it.
    member0 = launch.members[0]
    copied = gpu[(member0.group_index, member0.local_layer)]
    gpu_at = 2 * member0.nbytes
    assert copied[gpu_at:gpu_at + member0.nbytes] == host[
        0 * layout.slot_stride + layout.rank_bytes + member0.offset_in_slot:
        0 * layout.slot_stride + layout.rank_bytes + member0.offset_in_slot + member0.nbytes
    ]
    # D2H back into a fresh host region (slot 1, rank 0) from gpu slot 1,
    # which was filled from host slot 2.
    fresh = bytearray(nslots * layout.slot_stride)
    apply_layer_launch(
        fresh, gpu, launch, cpu_slots=[1], gpu_slots=[1],
        rank=0, is_host_to_device=False,
    )
    src = host[
        2 * layout.slot_stride + layout.rank_bytes + launch.host_offset:
        2 * layout.slot_stride + layout.rank_bytes + launch.host_offset + launch.nbytes
    ]
    dst = fresh[
        1 * layout.slot_stride + 0 * layout.rank_bytes + launch.host_offset:
        1 * layout.slot_stride + launch.host_offset + launch.nbytes
    ]
    assert dst == src
    # The other layer of the destination slot was not touched.
    other = 1 * layout.slot_stride + launches[1].host_offset
    assert all(b == 0 for b in fresh[other:other + launches[1].nbytes])


def test_batch_roles_collapse_one_layer_and_leave_other_pools():
    groups = [_group([0, 1], 128), _group([0, 1], 64, dtype=torch.float32)]
    layout = compile_mamba_stage_layout(
        groups, slice(0, 2), tp_size=1, layer_contiguous=True,
    )
    # Layer 0: full KV, then two Mamba members.  Layer 1: two Mamba members.
    pools = ["FULL_KV", "MAMBA", "MAMBA", "MAMBA", "MAMBA"]
    milestones = [0, 0, 0, 1, 1]
    roles = batch_roles_for_requests(pools, milestones, layout)
    assert [role.role for role in roles] == [
        "other", "leader", "covered", "leader", "covered",
    ]
    leader = roles[1]
    assert leader.member_group_indices == (0, 1)
    assert leader.member_offsets_in_layer[0] == 0
    assert leader.nbytes == layout.layers[0].nbytes
    assert roles[3].original_layer == 1


def test_fingerprint_changes_only_for_layer_packing(monkeypatch):
    _clear_knob_env(monkeypatch)
    groups = [_group([0, 1], 128), _group([0, 1], 64, dtype=torch.float32)]
    model = _model()
    model_off = _model()
    cache_off = _cache()
    configure_mamba_pool(model_off, cache_off, groups)
    fp_off = build_layout_fingerprint(model_off, cache_off)

    # A pre-field config object: no layer_contiguous_slots attribute at all.
    historical = SimpleNamespace(
        enabled=True,
        pp_stage_group_counts=cache_off.mamba.pp_stage_group_counts,
        layer_groups=cache_off.mamba.layer_groups,
    )
    cache_hist = SimpleNamespace(
        tokens_per_block=cache_off.tokens_per_block,
        mamba=historical,
    )
    fp_hist = build_layout_fingerprint(model_off, cache_hist)
    assert fp_off == fp_hist

    cache_off.mamba.index_off_copy_stream = True
    cache_off.mamba.batched_layer_kernel = False
    assert build_layout_fingerprint(model_off, cache_off) == fp_hist

    cache_on = _cache()
    cache_on.mamba = MambaPoolConfig(
        layer_contiguous_slots=True, batched_layer_kernel=True,
    )
    configure_mamba_pool(model, cache_on, groups)
    fp_on = build_layout_fingerprint(model, cache_on)
    assert fp_on != fp_off
    # The only added token is mpack=layer; rebuilding the historical string
    # plus that token must reproduce the new digest.
    manual = _historical_fingerprint_parts(model, cache_on)
    manual.append("mpack=layer")
    digest = hashlib.sha1("|".join(manual).encode("utf-8")).hexdigest()[:12]
    assert digest == fp_on


def _historical_fingerprint_parts(model_config, cache_config):
    mcfg = cache_config.mamba
    parts = [
        f"L={model_config.num_layers}",
        f"kvd={model_config.kv_dim}",
        f"pp={model_config.pp_size}",
        f"tp={model_config.tp_size}",
        f"dt={model_config.dtype}",
        f"pp_l={model_config.pp_stage_num_layers}",
        f"pp_g={model_config.pp_stage_group_counts}",
        "lg=" + ",".join(
            f"{g.num_layers}:{g.num_kv_heads}:{g.head_size}:{g.compress_ratio}:{g.dtype}:{g.layer_indices}"
            for g in (model_config.layer_groups or [])
        ),
        f"tpb={cache_config.tokens_per_block}",
        f"mamba={mcfg.pp_stage_group_counts}:" + ",".join(
            f"{g.num_layers}:{g.num_kv_heads}:{g.head_size}:{g.dtype}:{g.layer_indices}"
            for g in mcfg.layer_groups
        ),
    ]
    return parts


def _layout_for(groups, tp_size):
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


