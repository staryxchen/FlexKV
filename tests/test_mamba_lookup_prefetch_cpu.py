"""CPU tests for Mamba LOOKUP / host-prefetch split and per-layer H2D release.

Run with ``python3 tests/test_mamba_lookup_prefetch_cpu.py``. The modules are
the real sources, loaded the same way as ``test_mamba_cache_cpu.py`` so this
does not import PyTorch.
"""
import ast
import dataclasses
import json
import math
import os
import types
import unittest
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

import test_mamba_cache_cpu as cpu_spec
from test_mamba_cache_cpu import ENV, TPB, get, seq
from test_mamba_cache_l3_cpu import seed, select, tier_planner

D = ENV["DeviceType"]
T = ENV["TransferType"]
P = ENV["PoolId"]

_PIPELINE_ENV = (
    "FLEXKV_MAMBA_LOOKUP_PREFETCH_SPLIT",
    "FLEXKV_MAMBA_PREFETCH_POLICY",
    "FLEXKV_MAMBA_PREFETCH_TIMEOUT_BASE_S",
    "FLEXKV_MAMBA_PREFETCH_TIMEOUT_PER_KI_TOKEN_S",
    "FLEXKV_MAMBA_PREFETCH_TIMEOUT_MAX_S",
    "FLEXKV_MAMBA_PREFETCH_TIMEOUT_BUDGET_S",
    "FLEXKV_MAMBA_PREFETCH_MIN_LOAD_TOKENS",
    "FLEXKV_MAMBA_LAYERWISE_H2D_RELEASE",
)


def _clear_pipeline_env():
    saved = {name: os.environ.get(name) for name in _PIPELINE_ENV}
    for name in _PIPELINE_ENV:
        os.environ.pop(name, None)
    return saved


def _restore_pipeline_env(saved):
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _load_config():
    if "UserConfig" in ENV:
        return
    ENV["json"] = json
    ENV["yaml"] = yaml
    ENV["fields"] = dataclasses.fields
    ENV["cached_property"] = cached_property
    ENV["torch"] = types.SimpleNamespace(
        dtype=object, bfloat16=object(), float16=object(), float32=object(),
        uint8=object(), int8=object())
    ENV["math"] = math
    pipeline = ast.parse((cpu_spec.ROOT / "flexkv/cache/mamba_pipeline.py").read_text())
    pipeline = cpu_spec._StripImports().visit(pipeline)
    pipeline.body.insert(0, ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0))
    ast.fix_missing_locations(pipeline)
    exec(compile(pipeline, str(cpu_spec.ROOT / "flexkv/cache/mamba_pipeline.py"), "exec"), ENV)
    cpu_spec._load("flexkv/common/config.py", ENV, {
        "LayerGroupSpec", "MambaPoolConfig", "CacheConfig", "UserConfig",
        "ModelConfig", "RankInfo", "parse_path_list",
        "load_user_config_from_file", "load_user_config_from_env",
        "_apply_mamba_checkpoint_env_overrides",
        "apply_explicit_mamba_env_overrides", "_parse_mamba_env_bool",
        "update_default_config_from_user_config",
        "block_size_in_bytes_for_cache", "convert_to_block_num",
    })


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _window(tokens):
    tokens = np.asarray(list(tokens), dtype=np.int64)
    blocks = len(tokens) // TPB
    return ENV["RequestWindow"](0, blocks, np.arange(blocks, dtype=np.int64), seq(tokens))


def _free_snapshot(engine):
    return engine.mempool.num_free_blocks, engine.mamba_pool.num_free


class ConfigTests(unittest.TestCase):
    def setUp(self):
        _load_config()
        self._saved = _clear_pipeline_env()

    def tearDown(self):
        _restore_pipeline_env(self._saved)

    def test_defaults_match_blocking_get(self):
        cfg = ENV["pipeline_config_from"](ENV["UserConfig"]())
        cfg.validate()
        self.assertFalse(cfg.lookup_prefetch_split)
        self.assertFalse(cfg.layerwise_h2d_release)
        self.assertEqual(cfg.prefetch_policy, "wait_complete")
        self.assertIsNone(cfg.timeout_budget_s)
        self.assertEqual(cfg.budget_s(2048), min(30.0, 1.0 + 0.25 * 2))

    def test_yaml_then_env_overrides_only_when_set(self):
        with NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
            handle.write(
                "cpu_cache_gb: 16\n"
                "enable_mamba_lookup_prefetch_split: true\n"
                "mamba_prefetch_policy: timeout\n"
                "mamba_prefetch_timeout_base_s: 2.5\n"
                "mamba_prefetch_timeout_budget_s: 9\n"
                "mamba_prefetch_min_load_tokens: 128\n"
                "enable_mamba_layerwise_h2d_release: true\n"
            )
            path = handle.name
        try:
            yaml_cfg = ENV["load_user_config_from_file"](path)
            self.assertTrue(yaml_cfg.enable_mamba_lookup_prefetch_split)
            self.assertEqual(yaml_cfg.mamba_prefetch_policy, "timeout")
            self.assertEqual(yaml_cfg.mamba_prefetch_timeout_base_s, 2.5)
            self.assertEqual(yaml_cfg.mamba_prefetch_timeout_budget_s, 9)
            self.assertTrue(yaml_cfg.enable_mamba_layerwise_h2d_release)

            os.environ["FLEXKV_MAMBA_PREFETCH_POLICY"] = "best_effort"
            os.environ["FLEXKV_MAMBA_LOOKUP_PREFETCH_SPLIT"] = "0"
            os.environ["FLEXKV_MAMBA_PREFETCH_TIMEOUT_BUDGET_S"] = "none"
            overridden = ENV["load_user_config_from_file"](path)
            self.assertFalse(overridden.enable_mamba_lookup_prefetch_split)
            self.assertEqual(overridden.mamba_prefetch_policy, "best_effort")
            self.assertIsNone(overridden.mamba_prefetch_timeout_budget_s)
            self.assertEqual(overridden.mamba_prefetch_timeout_base_s, 2.5)
            self.assertEqual(overridden.mamba_prefetch_min_load_tokens, 128)
            self.assertTrue(overridden.enable_mamba_layerwise_h2d_release)
        finally:
            os.unlink(path)

    def test_env_loader_and_cache_config_receive_overrides(self):
        os.environ["FLEXKV_MAMBA_LAYERWISE_H2D_RELEASE"] = "1"
        os.environ["FLEXKV_MAMBA_PREFETCH_MIN_LOAD_TOKENS"] = "64"
        user = ENV["load_user_config_from_env"]()
        self.assertTrue(user.enable_mamba_layerwise_h2d_release)
        self.assertEqual(user.mamba_prefetch_min_load_tokens, 64)
        self.assertFalse(user.enable_mamba_lookup_prefetch_split)
        cache = ENV["CacheConfig"](enable_cpu=True, tokens_per_block=2, num_cpu_blocks=4)
        copied = False
        try:
            ENV["update_default_config_from_user_config"](
                types.SimpleNamespace(model_config=ENV["ModelConfig"]()), cache, user)
        except Exception:
            copied = True
        self.assertTrue(copied or cache.enable_mamba_layerwise_h2d_release)
        self.assertTrue(cache.enable_mamba_layerwise_h2d_release)
        self.assertEqual(cache.mamba_prefetch_min_load_tokens, 64)

    def test_invalid_policy_and_budget_rejected(self):
        os.environ["FLEXKV_MAMBA_PREFETCH_POLICY"] = "always"
        with self.assertRaises(ValueError):
            ENV["apply_mamba_pipeline_env_overrides"](ENV["UserConfig"]())
        os.environ["FLEXKV_MAMBA_PREFETCH_POLICY"] = "timeout"
        os.environ["FLEXKV_MAMBA_PREFETCH_TIMEOUT_BASE_S"] = "-1"
        with self.assertRaises(ValueError):
            ENV["apply_mamba_pipeline_env_overrides"](ENV["UserConfig"]())
        os.environ.pop("FLEXKV_MAMBA_PREFETCH_TIMEOUT_BASE_S", None)
        os.environ["FLEXKV_MAMBA_LOOKUP_PREFETCH_SPLIT"] = "yes"
        with self.assertRaises(ValueError):
            ENV["apply_mamba_pipeline_env_overrides"](ENV["UserConfig"]())


class PurePrefetchTests(unittest.TestCase):
    def _lookup(self, **kwargs):
        base = dict(
            device="remote", full_blocks=8, mamba_blocks=8,
            cpu_full_blocks=4, cpu_mamba_blocks=4)
        base.update(kwargs)
        return ENV["MambaLookup"](**base)

    def test_snapshot_prefetch_ignores_token_threshold(self):
        self.assertTrue(ENV["should_prefetch"](self._lookup(), 16, 10_000))
        shallow = self._lookup(mamba_blocks=4, full_blocks=5)
        self.assertFalse(ENV["should_prefetch"](shallow, 16, 256))
        self.assertTrue(ENV["should_prefetch"](shallow, 16, 16))
        self.assertFalse(ENV["should_prefetch"](self._lookup(device="cpu", mamba_blocks=4), 16, 0))

    def test_stop_policies(self):
        stop = ENV["stop_reason"]
        self.assertIsNone(stop("wait_complete", "demand", 100.0, 1.0))
        self.assertIsNone(stop("timeout", None, 0.5, 1.0))
        self.assertEqual(stop("timeout", None, 1.0, 1.0), "deadline")
        self.assertIsNone(stop("best_effort", None, 100.0, 0.0))
        self.assertEqual(stop("best_effort", "demand", 0.0, None), "demand")
        self.assertEqual(stop("wait_complete", "request_abort", 0.0, None), "request_abort")

    def test_commit_never_returns_a_partial_snapshot(self):
        commit = ENV["commit_prefix"]
        progress = ENV["StagingProgress"]
        lookup = self._lookup()
        partial = commit(lookup, progress(staged_full_blocks=6, state_ready=False, ready_layers=(0, 1)))
        self.assertEqual(partial.mamba_blocks, 4)
        self.assertEqual(partial.full_blocks, 6)
        retreated = commit(lookup, progress(staged_full_blocks=6, state_ready=True))
        self.assertEqual(retreated.mamba_blocks, 4)
        full = commit(lookup, progress(staged_full_blocks=8, state_ready=True))
        self.assertEqual((full.full_blocks, full.mamba_blocks), (8, 8))
        nothing = commit(
            self._lookup(cpu_full_blocks=0, cpu_mamba_blocks=0),
            progress(staged_full_blocks=3, state_ready=False))
        self.assertEqual((nothing.mamba_blocks, nothing.full_blocks), (0, 3))

    def test_session_timeout_aborts_and_cleans_up_once(self):
        clock = _Clock()
        lookup = self._lookup(cpu_full_blocks=0, cpu_mamba_blocks=0)
        cfg = ENV["MambaPipelineConfig"](
            lookup_prefetch_split=True, prefetch_policy="timeout",
            timeout_budget_s=5.0, layerwise_h2d_release=True)
        session = ENV["MambaPrefetchSession"].start(cfg, lookup, 128, clock=clock)
        freed = []
        session.bind_reservation([10, 11, 12, 13], 0, 7, lambda b, s: freed.append((tuple(b), s)), [10, 11, 12, 13])
        session.note_full_prefix(2)
        session.note_layer_ready(0)
        self.assertFalse(session.progress.state_ready)
        clock.now = 5.0
        self.assertEqual(session.poll(), "deadline")
        committed = session.abort("deadline")
        self.assertEqual(committed.mamba_blocks, 0)
        self.assertEqual(freed, [((10, 11, 12, 13), 7)])
        session.release_uncommitted(committed)
        self.assertEqual(len(freed), 1)

    def test_submitted_reads_delay_reclaim_and_cancel_drops_a_ready_snapshot(self):
        clock = _Clock()
        lookup = self._lookup(cpu_full_blocks=0, cpu_mamba_blocks=0, mamba_blocks=4, full_blocks=4)
        cfg = ENV["MambaPipelineConfig"](
            lookup_prefetch_split=True, prefetch_policy="wait_complete")
        session = ENV["MambaPrefetchSession"].start(cfg, lookup, 32, clock=clock)
        freed = []
        session.bind_reservation(
            [1, 2], 0, 9, lambda b, s: freed.append((tuple(b), s)), [1, 2])
        session.mark_submitted([11])
        session.note_full_prefix(4)
        session.note_state_ready()
        held = session.abort("request_abort")
        self.assertEqual(held.mamba_blocks, 4)
        self.assertEqual(freed, [])
        self.assertEqual(session.reservation_slot, 9)
        session.note_read_finished(11)
        self.assertEqual(freed, [((1, 2), 9)])
        self.assertIsNone(session.reservation_slot)

    def test_best_effort_keeps_a_ready_snapshot(self):
        clock = _Clock()
        lookup = self._lookup(cpu_full_blocks=0, cpu_mamba_blocks=0)
        cfg = ENV["MambaPipelineConfig"](
            lookup_prefetch_split=True, prefetch_policy="best_effort")
        session = ENV["MambaPrefetchSession"].start(cfg, lookup, 32, clock=clock)
        freed = []
        session.bind_reservation(
            [1, 2, 3, 4], 0, 3, lambda b, s: freed.append((tuple(b), s)), [1, 2, 3, 4])
        session.note_full_prefix(8)
        session.note_state_ready()
        self.assertEqual(session.poll(event="demand"), "demand")
        committed = session.commit()
        self.assertEqual(committed.mamba_blocks, 8)
        session.release_uncommitted(committed)
        self.assertEqual(freed, [((), None)])
        self.assertEqual(session.reservation_slot, 3)

    def test_rank_min_includes_pp_and_does_not_relax_device_len(self):
        self.assertEqual(ENV["consensus_prefix_blocks"](8, [8, 5, 6]), 5)
        self.assertEqual(ENV["consensus_prefix_blocks"](4), 4)
        with self.assertRaises(ValueError):
            ENV["consensus_prefix_blocks"](-1, [1])
        ENV["assert_leader_device_len"](12, 12, pp_rank=1)
        with self.assertRaises(ENV["LeaderDeviceLenError"]):
            ENV["assert_leader_device_len"](8, 12, pp_rank=2)

        class Sync:
            def __init__(self):
                self.calls = []
                self.needs_sync = True

            def all_reduce_min(self, value, skip_pp=False):
                self.calls.append((value, skip_pp))
                return min(value, 3)

        sync = Sync()
        with self.assertRaises(ENV["LeaderDeviceLenError"]):
            ENV["agree_prefix_preserving_device_len"](sync, 8, 4, 9, pp_rank=1)
        self.assertEqual(sync.calls, [])
        self.assertEqual(ENV["agree_prefix_preserving_device_len"](sync, 8, 4, 4, pp_rank=0), 3)
        self.assertEqual(sync.calls, [(8, False)])
        self.assertEqual(ENV["agree_restore_prefix"](None, 6), 6)
        with self.assertRaises(RuntimeError):
            ENV["check_agreed_restore_blocks"](8, 3)
        ENV["check_agreed_restore_blocks"](3, 3)
        agreed = ENV["clamp_commit_to_agreed"](
            self._lookup(), ENV["CommittedPrefix"](8, 8), 4)
        self.assertEqual((agreed.full_blocks, agreed.mamba_blocks), (4, 4))
        self.assertEqual(
            ENV["staging_op_failed"](None, expects_bitmap=True), True)
        self.assertEqual(ENV["staging_op_failed"](None, expects_bitmap=False), False)
        layers, count = ENV["stage_release_layout"](
            types.SimpleNamespace(mamba=types.SimpleNamespace(
                has_pp_stage_layout=True,
                pp_stage_layer_groups=lambda rank: [
                    types.SimpleNamespace(layer_indices=[rank])])),
            types.SimpleNamespace(pp_stage_num_layers=(3, 5)),
            1)
        self.assertEqual(layers, (1,))
        self.assertEqual(count, 5)
        connector = Path(__file__).resolve().parents[1] / "flexkv/integration/sglang/connector.py"
        text = connector.read_text()
        self.assertIn("def agree_mamba_restore_prefix", text)
        self.assertIn("agree_restore_prefix", text)
        self.assertIn("mamba_agreed_blocks", text)
        self.assertNotIn("check_agreed_restore_blocks", text)


class PlannerTests(unittest.TestCase):
    def test_lookup_does_not_reserve(self):
        value = tier_planner(ssd=False, remote=True, mooncake=True)
        seed(value.remote_cache_engine, range(8))
        before = _free_snapshot(value.cpu_cache_engine)
        found = value.lookup_mamba(_window(range(8)))
        self.assertEqual(found.device, "remote")
        self.assertEqual(found.mamba_blocks, 4)
        self.assertEqual(found.cpu_mamba_blocks, 0)
        self.assertEqual(_free_snapshot(value.cpu_cache_engine), before)

    def test_disabled_get_still_waits_for_both_reads(self):
        value = tier_planner(ssd=False, remote=True, mooncake=True)
        seed(value.remote_cache_engine, range(8))
        plan = get(value, range(8))
        full_h2d = select(plan, T.H2D, P.FULL_KV)[0]
        state_h2d = select(plan, T.H2D, P.MAMBA)[0]
        reads = {op.op_id for op in select(plan, T.REMOTE2H)}
        self.assertEqual(full_h2d.predecessors, reads)
        self.assertEqual(state_h2d.predecessors, reads)
        self.assertFalse(any(getattr(op, "h2d_release_pool", None) for op in plan[0]._op_map.values()))

    def test_split_decouples_h2d_from_the_other_pool(self):
        value = tier_planner(ssd=False, remote=True, mooncake=True)
        value.cache_config.enable_mamba_lookup_prefetch_split = True
        seed(value.remote_cache_engine, range(8))
        plan = get(value, range(8))
        full_h2d = select(plan, T.H2D, P.FULL_KV)[0]
        state_h2d = select(plan, T.H2D, P.MAMBA)[0]
        full_read = select(plan, T.REMOTE2H, P.FULL_KV)[0]
        state_read = select(plan, T.REMOTE2H, P.MAMBA)[0]
        self.assertEqual(full_h2d.predecessors, {full_read.op_id})
        self.assertEqual(state_h2d.predecessors, {state_read.op_id})

    def test_host_prefetch_has_no_h2d_and_abort_frees(self):
        value = tier_planner(ssd=False, remote=True, mooncake=True)
        value.cache_config.enable_mamba_lookup_prefetch_split = True
        value.cache_config.mamba_prefetch_policy = "timeout"
        value.cache_config.mamba_prefetch_timeout_budget_s = 1.0
        seed(value.remote_cache_engine, range(8))
        before = _free_snapshot(value.cpu_cache_engine)
        graph, session = value.plan_mamba_host_prefetch(_window(range(8)), clock=_Clock())
        self.assertGreater(graph.num_ops, 0)
        self.assertFalse(any(op.transfer_type == T.H2D for op in graph._op_map.values()))
        self.assertTrue(any(op.transfer_type == T.REMOTE2H for op in graph._op_map.values()))
        self.assertNotEqual(_free_snapshot(value.cpu_cache_engine), before)
        session.abort("request_abort")
        self.assertEqual(_free_snapshot(value.cpu_cache_engine), before)
        self.assertEqual(session.commit().mamba_blocks, 0)

    def test_timeout_retreats_get_to_cpu_checkpoint(self):
        value = tier_planner(ssd=False, remote=True, mooncake=True)
        value.cache_config.enable_mamba_lookup_prefetch_split = True
        value.cache_config.mamba_prefetch_policy = "timeout"
        value.cache_config.mamba_prefetch_timeout_budget_s = 1.0
        seed(value.cpu_cache_engine, range(4))
        seed(value.remote_cache_engine, range(8))
        clock = _Clock()
        _graph, session = value.plan_mamba_host_prefetch(_window(range(8)), clock=clock)
        session.note_full_prefix(1)
        clock.now = 10.0
        self.assertEqual(session.poll(), "deadline")
        value._mamba_prefetch_session = session
        plan = get(value, range(8))
        self.assertFalse(select(plan, T.REMOTE2H))
        mask = plan[1]
        self.assertEqual(int(mask.sum()), 4)
        plan[2]()

    def test_ready_snapshot_restores_from_host_without_another_l3_read(self):
        value = tier_planner(ssd=False, remote=True, mooncake=True)
        value.cache_config.enable_mamba_lookup_prefetch_split = True
        seed(value.remote_cache_engine, range(8))
        _graph, session = value.plan_mamba_host_prefetch(_window(range(8)), clock=_Clock())
        session.note_full_prefix(4)
        session.note_state_ready()
        value._mamba_prefetch_session = session
        plan = get(value, range(8))
        self.assertFalse(select(plan, T.REMOTE2H))
        h2d = [op for op in plan[0]._op_map.values() if op.transfer_type == T.H2D]
        self.assertEqual(len(h2d), 2)
        self.assertTrue(all(not op.predecessors for op in h2d))
        plan[2]()
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)

    def test_lookup_count_only_starts_host_prefetch_without_h2d(self):
        value = tier_planner(ssd=False, remote=True, mooncake=True)
        value.cache_config.enable_mamba_lookup_prefetch_split = True
        value.cache_config.mamba_prefetch_min_load_tokens = 0
        seed(value.remote_cache_engine, range(8))
        tokens = np.asarray(list(range(8)), dtype=np.int64)
        mask = np.ones(len(tokens), dtype=np.bool_)
        plan = value.get(1, tokens, mask, np.arange(8, dtype=np.int64), 0,
                         mamba_aware=True, count_only=True)
        graph = plan[0]
        session = getattr(graph, "mamba_prefetch_session", None)
        self.assertIsNotNone(session)
        self.assertFalse(any(op.transfer_type == T.H2D for op in graph._op_map.values()))
        self.assertTrue(any(op.transfer_type == T.REMOTE2H for op in graph._op_map.values()))
        detached = ENV["detach_mamba_prefetch_session"](graph)
        self.assertIs(detached, session)
        self.assertFalse(hasattr(graph, "mamba_prefetch_session"))
        import pickle
        try:
            pickle.dumps(graph)
        except Exception as exc:
            self.assertNotIn("plan_mamba_host_prefetch", str(exc))
            self.assertNotIn("local object", str(exc))
        session.abort("request_abort")

    def test_ssd_release_splits_only_when_the_layout_can_slice(self):
        value = tier_planner(ssd=True, remote=False)
        value.cache_config.enable_mamba_layerwise_h2d_release = True
        value.cache_config.layer_granularity = 1
        value.model_config = types.SimpleNamespace(num_layers=4, layer_groups=None)
        value.cache_config.mamba.layer_groups = [
            types.SimpleNamespace(layer_indices=[1, 3])]
        seed(value.ssd_cache_engine, range(8))
        flag = ENV["GLOBAL_CONFIG_FROM_ENV"]
        previous = flag.enable_layerwise_transfer
        flag.enable_layerwise_transfer = False
        try:
            opaque = get(value, range(8))
            self.assertEqual(len(select(opaque, T.DISK2H, P.FULL_KV)), 1)
            opaque[2]()
            flag.enable_layerwise_transfer = True
            plan = get(value, range(8))
        finally:
            flag.enable_layerwise_transfer = previous
        disk = select(plan, T.DISK2H, P.FULL_KV)
        self.assertEqual(sorted(op.layer_id for op in disk), [0, 1, 2, 3])
        self.assertTrue(all(op.layer_granularity == 1 and op.h2d_release_pool == "full" for op in disk))
        state = select(plan, T.DISK2H, P.MAMBA)[0]
        self.assertEqual(state.h2d_release_pool, "state")
        self.assertEqual(tuple(state.release_layers), (1, 3))
        merged, _end, _cbs = ENV["merge_to_batch_graph"](
            1, [plan[0]], [plan[4]], {}, layerwise_transfer=True, counter_id=1)
        layers = [op for op in merged._op_map.values()
                  if isinstance(op, ENV["LayerwiseTransferOp"])]
        self.assertEqual(len(layers), 4)
        by_layer = {op.layer_id: op for op in layers}
        state_id = next(
            op.op_id for op in merged._op_map.values()
            if op.transfer_type == T.DISK2H and op.pool_id == P.MAMBA)
        self.assertEqual(by_layer[0].mamba_src_block_ids_h2d.size, 0)
        self.assertNotIn(state_id, by_layer[0].predecessors)
        self.assertGreater(by_layer[1].mamba_src_block_ids_h2d.size, 0)
        self.assertIn(state_id, by_layer[1].predecessors)
        self.assertEqual(by_layer[1].layer_granularity, 1)


class GateAndPPTests(unittest.TestCase):
    def test_gate_releases_full_before_state_and_isolates_failure(self):
        gate = ENV["LayerReleaseGate"]()
        Wave = ENV["ReleaseWave"]
        ready, failed = gate.add(Wave(preds=("full",), graph="full", pp_rank=0, layer=0, wave_id=1))
        self.assertEqual((ready, failed), ([], []))
        ready, failed = gate.add(Wave(
            preds=("full", "state"), graph="state", pp_rank=0, layer=1, wave_id=2))
        self.assertEqual((ready, failed), ([], []))
        ready, failed = gate.complete_key("full")
        self.assertEqual([wave.wave_id for wave in ready], [1])
        self.assertEqual(failed, [])
        ready, failed = gate.complete_key("state", failed=True)
        self.assertEqual(ready, [])
        self.assertEqual([wave.wave_id for wave in failed], [2])

    def test_pp_releases_full_h2d_before_snapshot_and_cleans_up_on_failure(self):
        self._run_pp(layerwise=False, mamba_layers=[0])

    def test_pp_layerwise_posts_one_op_per_layer(self):
        self._run_pp(layerwise=True, mamba_layers=[0])

    def _run_pp(self, layerwise, mamba_layers):
        KVTask = ENV["KVTask"]
        TaskStatus = ENV["TaskStatus"]
        TaskType = ENV["TaskType"]
        TransferOp = ENV["TransferOp"]
        TransferType = ENV["TransferType"]
        PoolId = ENV["PoolId"]
        engine = ENV["KVTaskEngine"].__new__(ENV["KVTaskEngine"])
        engine.model_config = types.SimpleNamespace(num_layers=2, pp_size=1, nnodes=1)
        engine.cache_config = types.SimpleNamespace(
            enable_cpu=True, tokens_per_block=2, num_cpu_blocks=8,
            enable_mamba_layerwise_h2d_release=True,
            mamba_release_num_layers=2,
            mamba=types.SimpleNamespace(
                enabled=True,
                has_pp_stage_layout=False,
                layer_groups=[types.SimpleNamespace(layer_indices=list(mamba_layers))]))
        engine.tasks = {}
        engine.graph_to_task = {}
        engine._pp_internal_task_id_counter = 1 << 29
        submitted = []

        class Handle:
            @staticmethod
            def submit_batch(graphs):
                submitted.extend(graphs)

            @staticmethod
            def shutdown():
                return None

        engine.transfer_handles = [Handle()]
        engine.cache_engine = types.SimpleNamespace(
            slot_mapping_to_block_ids=lambda sm, tpb: np.asarray(sm, dtype=np.int64))
        flag = ENV["GLOBAL_CONFIG_FROM_ENV"]
        previous = flag.enable_layerwise_transfer
        flag.enable_layerwise_transfer = layerwise
        graph = ENV["TransferOpGraph"].create_empty_graph()
        ops = [
            TransferOp(graph_id=graph.graph_id, transfer_type=TransferType.REMOTE2H,
                       src_block_ids=np.array([0, 1], dtype=np.int64),
                       dst_block_ids=np.array([10, 11], dtype=np.int64),
                       dp_client_id=0, pool_id=PoolId.FULL_KV),
            TransferOp(graph_id=graph.graph_id, transfer_type=TransferType.REMOTE2H,
                       src_block_ids=np.array([0], dtype=np.int64),
                       dst_block_ids=np.array([3], dtype=np.int64),
                       dp_client_id=0, pool_id=PoolId.MAMBA),
            TransferOp(graph_id=graph.graph_id, transfer_type=TransferType.H2D,
                       src_block_ids=np.array([10, 11], dtype=np.int64),
                       dst_block_ids=np.array([-1, -1], dtype=np.int64),
                       dp_client_id=0, pool_id=PoolId.FULL_KV),
            TransferOp(graph_id=graph.graph_id, transfer_type=TransferType.H2D,
                       src_block_ids=np.array([3], dtype=np.int64),
                       dst_block_ids=np.array([-1], dtype=np.int64),
                       dp_client_id=0, pool_id=PoolId.MAMBA),
        ]
        for op in ops:
            graph.add_transfer_op(op)
        released = []
        parent = KVTask(
            task_id=5, task_type=TaskType.GET, task_end_op_id=-1,
            task_end_op_finished=False, status=TaskStatus.UNREADY,
            token_ids=np.zeros(4, dtype=np.int64),
            slot_mapping=np.arange(4, dtype=np.int64),
            token_mask=None, graph=graph,
            return_mask=np.ones(4, dtype=bool),
            callback=lambda: released.append("pins"),
            op_callback_dict={})
        engine.tasks[5] = parent
        try:
            engine.launch_pp_stage_load(
                5, pp_rank=0, slot_mapping=np.arange(4, dtype=np.int64),
                mamba_slot_mapping=np.array([1], dtype=np.int64),
                layerwise_transfer=layerwise, counter_id=2)
            self.assertEqual(len(submitted), 1)
            staging = submitted[0]
            staging_task = engine.tasks[engine.graph_to_task[staging.graph_id]]

            def callback_for(pool):
                return next(
                    cb for op_id, cb in staging_task.op_callback_dict.items()
                    if staging._op_map[op_id].pool_id == pool)

            callback_for(PoolId.FULL_KV)()
            self.assertGreaterEqual(len(submitted), 2)
            if layerwise:
                layer_ops = [
                    op for extra in submitted[1:] for op in extra._op_map.values()
                    if isinstance(op, ENV["LayerwiseTransferOp"])]
                self.assertEqual([op.layer_id for op in layer_ops], [1])
                self.assertEqual(layer_ops[0].mamba_src_block_ids_h2d.size, 0)
                self.assertEqual(layer_ops[0].counter_id, 2)
            else:
                full_wave = submitted[1]
                self.assertTrue(any(op.pool_id == PoolId.FULL_KV for op in full_wave._op_map.values()))
                self.assertFalse(any(op.pool_id == PoolId.MAMBA for op in full_wave._op_map.values()))
            callback_for(PoolId.MAMBA)(types.SimpleNamespace(failed=True, block_results=None))
            after_fail = len(submitted)
            started = list(submitted[1:])
            staging_task.callback.abort()
            # H2D that already left the host is finished by its own task.
            # The failed snapshot wave is never submitted, and pins drop after
            # that in-flight copy reports in.
            for wave_graph in started:
                engine.tasks[engine.graph_to_task[wave_graph.graph_id]].callback()
            self.assertEqual(len(submitted), after_fail)
            self.assertEqual(released, ["pins"])
        finally:
            flag.enable_layerwise_transfer = previous

    def test_launch_plan_waits_for_reads_or_retreats_at_deadline(self):
        Config = ENV["MambaPipelineConfig"]
        Lookup = ENV["MambaLookup"]
        Session = ENV["MambaPrefetchSession"]
        plan_fn = ENV["plan_prefetch_launch"]
        lookup = Lookup("ssd", 4, 4, 0, 0)
        waiting = Session(
            config=Config(lookup_prefetch_split=True, prefetch_policy="wait_complete"),
            lookup=lookup, created=0.0, deadline=None, clock=lambda: 1.0,
            submitted=True, outstanding={1},
            host_full_blocks=(1, 2, 3, 4), reservation_slot=9,
        )
        plan = plan_fn(waiting)
        self.assertTrue(plan.wait_for_reads)
        self.assertEqual(plan.blocks, 4)
        expired = Session(
            config=Config(
                lookup_prefetch_split=True, prefetch_policy="timeout", timeout_budget_s=0),
            lookup=lookup, created=0.0, deadline=0.0, clock=lambda: 0.0,
            submitted=True, outstanding={1},
            host_full_blocks=(1, 2, 3, 4), reservation_slot=9,
        )
        plan = plan_fn(expired)
        self.assertFalse(plan.wait_for_reads)
        self.assertEqual(plan.blocks, 0)
        self.assertEqual(plan.committed.reason, "deadline")
        self.assertEqual(plan.committed.mamba_blocks, 0)
        # Launch is milliseconds after lookup. The budget has not fired, so
        # the in-flight SSD read is still the hit SGLang already accepted.
        pending = Session(
            config=Config(
                lookup_prefetch_split=True, prefetch_policy="timeout", timeout_budget_s=1.25),
            lookup=lookup, created=0.0, deadline=1.25, clock=lambda: 0.01,
            submitted=True, outstanding={1},
            host_full_blocks=(1, 2, 3, 4), reservation_slot=9,
        )
        plan = plan_fn(pending)
        self.assertTrue(plan.wait_for_reads)
        self.assertEqual(plan.blocks, 4)
        self.assertIsNone(plan.committed.reason)

    def _held_prefetch_engine(self, policy, deadline):
        KVTask = ENV["KVTask"]
        TaskStatus = ENV["TaskStatus"]
        TaskType = ENV["TaskType"]
        TransferOp = ENV["TransferOp"]
        TransferType = ENV["TransferType"]
        PoolId = ENV["PoolId"]
        engine = ENV["KVTaskEngine"].__new__(ENV["KVTaskEngine"])
        engine.model_config = types.SimpleNamespace(num_layers=2, pp_size=1, nnodes=1)
        engine.cache_config = types.SimpleNamespace(
            enable_cpu=True, tokens_per_block=2, num_cpu_blocks=8,
            enable_mamba_layerwise_h2d_release=False,
            mamba_release_num_layers=0,
            mamba=types.SimpleNamespace(enabled=True, has_pp_stage_layout=False, layer_groups=[]))
        engine.tasks = {}
        engine.graph_to_task = {}
        engine._pp_internal_task_id_counter = 1 << 29
        submitted = []

        class Handle:
            @staticmethod
            def submit_batch(graphs):
                submitted.extend(graphs)

            @staticmethod
            def shutdown():
                return None

        engine.transfer_handles = [Handle()]
        engine.cache_engine = types.SimpleNamespace(
            slot_mapping_to_block_ids=lambda sm, tpb: np.asarray(sm, dtype=np.int64))
        graph = ENV["TransferOpGraph"].create_empty_graph()
        ops = [
            TransferOp(graph_id=graph.graph_id, transfer_type=TransferType.DISK2H,
                       src_block_ids=np.array([0, 1], dtype=np.int64),
                       dst_block_ids=np.array([10, 11], dtype=np.int64),
                       dp_client_id=0, pool_id=PoolId.FULL_KV),
            TransferOp(graph_id=graph.graph_id, transfer_type=TransferType.DISK2H,
                       src_block_ids=np.array([0], dtype=np.int64),
                       dst_block_ids=np.array([3], dtype=np.int64),
                       dp_client_id=0, pool_id=PoolId.MAMBA),
        ]
        for op in ops:
            graph.add_transfer_op(op)
        lookup = ENV["MambaLookup"]("ssd", 2, 2, 0, 0)
        session = ENV["MambaPrefetchSession"](
            config=ENV["MambaPipelineConfig"](
                lookup_prefetch_split=True, prefetch_policy=policy, timeout_budget_s=0),
            lookup=lookup, created=0.0, deadline=deadline, clock=lambda: 0.0,
            submitted=True, outstanding={op.op_id for op in ops},
            host_full_blocks=(10, 11), reservation_slot=3,
        )
        parent = KVTask(
            task_id=5, task_type=TaskType.GET, task_end_op_id=-1,
            task_end_op_finished=False, status=TaskStatus.UNREADY,
            token_ids=np.zeros(4, dtype=np.int64),
            slot_mapping=np.arange(2, dtype=np.int64),
            token_mask=None, graph=graph,
            return_mask=np.ones(4, dtype=bool),
            callback=lambda: None,
            op_callback_dict={})
        parent.mamba_prefetch_hold = True
        parent.mamba_prefetch_session = session
        engine.tasks[5] = parent
        engine.graph_to_task[graph.graph_id] = 5
        return engine, parent, ops, submitted

    def test_pp_prefetch_h2d_waits_for_its_own_read(self):
        PoolId = ENV["PoolId"]
        TransferType = ENV["TransferType"]
        TaskStatus = ENV["TaskStatus"]
        engine, parent, ops, submitted = self._held_prefetch_engine("wait_complete", None)
        engine.launch_pp_stage_load(
            5, pp_rank=0, slot_mapping=np.arange(2, dtype=np.int64),
            mamba_slot_mapping=np.array([1], dtype=np.int64))
        self.assertEqual(submitted, [])
        self.assertTrue(parent.mamba_prefetch_hold)
        full_id = next(op.op_id for op in ops if op.pool_id == PoolId.FULL_KV)
        parent.op_callback_dict[full_id](types.SimpleNamespace(failed=False, block_results=None))
        self.assertEqual(len(submitted), 1)
        pools = [op.pool_id for op in submitted[0]._op_map.values()]
        self.assertEqual(pools, [PoolId.FULL_KV])
        self.assertTrue(all(op.transfer_type == TransferType.H2D for op in submitted[0]._op_map.values()))
        state_id = next(op.op_id for op in ops if op.pool_id == PoolId.MAMBA)
        parent.op_callback_dict[state_id](types.SimpleNamespace(failed=False, block_results=None))
        self.assertEqual(len(submitted), 2)
        state_pools = [op.pool_id for op in submitted[1]._op_map.values()]
        self.assertEqual(state_pools, [PoolId.MAMBA])
        self.assertNotEqual(engine.tasks[5].status, TaskStatus.COMPLETED)

    def test_disk_completion_releases_h2d_without_the_chained_callback(self):
        PoolId = ENV["PoolId"]
        TransferType = ENV["TransferType"]
        engine, parent, ops, submitted = self._held_prefetch_engine("wait_complete", None)
        engine.launch_pp_stage_load(
            5, pp_rank=0, slot_mapping=np.arange(2, dtype=np.int64),
            mamba_slot_mapping=np.array([1], dtype=np.int64))
        self.assertEqual(submitted, [])
        parent.op_callback_dict.clear()
        full_id = next(op.op_id for op in ops if op.pool_id == PoolId.FULL_KV)
        engine._note_prefetch_read_completion(parent, types.SimpleNamespace(
            op_id=full_id, transfer_type="DISK2H", block_results=None, failed=False))
        self.assertEqual(len(submitted), 1)
        self.assertTrue(all(
            op.transfer_type == TransferType.H2D and op.pool_id == PoolId.FULL_KV
            for op in submitted[0]._op_map.values()))

    def test_pp_prefetch_timeout_keeps_inflight_reads_until_deadline(self):
        PoolId = ENV["PoolId"]
        engine, parent, ops, submitted = self._held_prefetch_engine("timeout", 10.0)
        engine.launch_pp_stage_load(
            5, pp_rank=0, slot_mapping=np.arange(2, dtype=np.int64),
            mamba_slot_mapping=np.array([1], dtype=np.int64))
        self.assertEqual(submitted, [])
        self.assertTrue(parent._mamba_pp_gate_h2d)
        full_id = next(op.op_id for op in ops if op.pool_id == PoolId.FULL_KV)
        parent.op_callback_dict[full_id](types.SimpleNamespace(failed=False, block_results=None))
        self.assertEqual(len(submitted), 1)

    def test_pp_prefetch_timeout_retreats_without_h2d(self):
        TaskStatus = ENV["TaskStatus"]
        logs = []
        logger = ENV["flexkv_logger"]
        previous = logger.info

        def _info(message, *args, **kwargs):
            del kwargs
            logs.append(message % args if args else message)

        logger.info = _info
        try:
            engine, parent, _ops, submitted = self._held_prefetch_engine("timeout", 0.0)
            engine.launch_pp_stage_load(
                5, pp_rank=0, slot_mapping=np.arange(2, dtype=np.int64),
                mamba_slot_mapping=np.array([1], dtype=np.int64))
        finally:
            logger.info = previous
        self.assertEqual(submitted, [])
        text = "\n".join(logs)
        self.assertIn("mamba_prefetch_commit", text)
        self.assertIn("retreat=cpu_checkpoint", text)
        self.assertIn("reason=deadline", text)
        children = [task for task_id, task in engine.tasks.items() if task_id != 5]
        self.assertEqual(len(children), 1)
        self.assertEqual(children[0].status, TaskStatus.COMPLETED)
        self.assertFalse(any(
            op.transfer_type == ENV["TransferType"].H2D
            for task in engine.tasks.values()
            if task.graph is not None
            for op in task.graph._op_map.values()))

    def test_finished_prefetch_releases_layerwise_ops_for_local_layers(self):
        TransferType = ENV["TransferType"]
        flag = ENV["GLOBAL_CONFIG_FROM_ENV"]
        previous = flag.enable_layerwise_transfer
        flag.enable_layerwise_transfer = True
        try:
            engine, parent, _ops, submitted = self._held_prefetch_engine(
                "wait_complete", None)
            engine.model_config.num_layers = 4
            engine.model_config.pp_stage_num_layers = (4,)
            engine.cache_config.mamba = types.SimpleNamespace(
                enabled=True, has_pp_stage_layout=True,
                pp_stage_layer_groups=lambda rank: [
                    types.SimpleNamespace(layer_indices=[3])],
                layer_groups=[])
            engine.cache_config.enable_mamba_layerwise_h2d_release = True
            parent._mamba_prefetch_reads_done = True
            engine.launch_pp_stage_load(
                5, pp_rank=0, slot_mapping=np.arange(2, dtype=np.int64),
                mamba_slot_mapping=np.array([1], dtype=np.int64),
                layerwise_transfer=True, counter_id=2)
        finally:
            flag.enable_layerwise_transfer = previous
        self.assertGreaterEqual(len(submitted), 4)
        layer_ops = []
        for graph in submitted:
            for op in graph._op_map.values():
                self.assertEqual(op.transfer_type, TransferType.LAYERWISE)
                layer_ops.append(op)
        by_layer = {op.layer_id: op for op in layer_ops}
        self.assertEqual(set(by_layer), {0, 1, 2, 3})
        self.assertEqual(by_layer[0].mamba_src_block_ids_h2d.size, 0)
        self.assertGreater(by_layer[3].mamba_src_block_ids_h2d.size, 0)
        self.assertEqual(by_layer[3].counter_id, 2)
        self.assertEqual(by_layer[0].counter_id, 2)

    def test_held_prefetch_keeps_the_completion_reader_awake(self):
        TaskStatus = ENV["TaskStatus"]
        engine = ENV["KVTaskEngine"].__new__(ENV["KVTaskEngine"])
        held = types.SimpleNamespace(status=TaskStatus.UNREADY, mamba_prefetch_hold=True)
        engine.tasks = {7: held}
        engine.graph_to_task = {29: 7}
        engine._terminal_tasks = {}
        self.assertEqual(engine._next_runtime_wakeup(0.002), 0.002)
        held.mamba_prefetch_hold = False
        self.assertIsNone(engine._next_runtime_wakeup(0.002))


if __name__ == "__main__":
    unittest.main()
