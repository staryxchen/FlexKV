"""CPU tests for demand-based Mamba slots and coordinated Full-tail eviction.

Run: python3 tests/test_mamba_demand_slots_cpu.py

Demand sizing and tail release default off, so a fixed cpu_mamba_cache_ratio and
the historical "drop the slot, keep Full" policy stay available for ablation.
Env vars replace yaml mamba: fields only when they are actually set.
"""
import ast
import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


class _StripImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None


def _load(relative, env, names):
    tree = ast.parse((ROOT / relative).read_text())
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    tree = _StripImports().visit(tree)
    tree.body.insert(0, ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0))
    ast.fix_missing_locations(tree)
    exec(compile(tree, str(ROOT / relative), "exec"), env)


class _Layout(Enum):
    BLOCKFIRST = "BLOCKFIRST"


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, message):
        self.lines.append(str(message))

    def warning(self, message):
        self.lines.append(str(message))

    def error(self, message):
        self.lines.append(str(message))


def _config_env():
    module = sys.modules.get("_mamba_demand_config")
    if module is None:
        module = type(sys)("_mamba_demand_config")
        sys.modules[module.__name__] = module
    env = module.__dict__
    env.update({key: value for key, value in globals().items() if not key.startswith("__")})
    env.update(dataclass=dataclass, field=field, fields=fields, replace=replace,
               cached_property=cached_property, json=json, math=math, Namespace=Namespace)
    env["torch"] = SimpleNamespace(
        bfloat16=np.dtype("float16"), float16=np.dtype("float16"),
        float32=np.dtype("float32"), uint8=np.dtype("uint8"), dtype=np.dtype)
    env["KVCacheLayoutType"] = _Layout
    env["KVCacheLayout"] = object
    env["flexkv_logger"] = _Log()
    env["build_layout_fingerprint"] = lambda *args, **kwargs: "fingerprint"
    env["GLOBAL_CONFIG_FROM_ENV"] = SimpleNamespace(
        enable_layerwise_transfer=False, enable_radixshmem=False,
        cpu_layout_type=_Layout.BLOCKFIRST, ssd_layout_type=_Layout.BLOCKFIRST,
        remote_layout_type=_Layout.BLOCKFIRST,
        kv_shared_across_ranks_mode="sharded")
    # Pipeline env overrides live in this module. Load it whole so the config
    # loaders can call them after the AST strip removes their import.
    pipeline = ast.parse((ROOT / "flexkv/cache/mamba_pipeline.py").read_text())
    pipeline = _StripImports().visit(pipeline)
    pipeline.body.insert(0, ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0))
    ast.fix_missing_locations(pipeline)
    exec(compile(pipeline, str(ROOT / "flexkv/cache/mamba_pipeline.py"), "exec"), env)
    _load("flexkv/common/config.py", env, {
        "LayerGroupSpec", "ModelConfig", "MambaPoolConfig", "CacheConfig", "UserConfig",
        "mamba_demand_slot_count", "align_mamba_tier_slots", "_ceil_scaled_slots",
        "configure_mamba_pool", "block_size_in_bytes_for_cache", "recompute_cache_block_counts",
        "apply_explicit_mamba_env_overrides", "_parse_mamba_env_bool",
        "_apply_mamba_checkpoint_env_overrides",
        "apply_mamba_transfer_knobs", "parse_mamba_knob_env", "_mamba_knob_env",
        "mamba_config_from_user_dict",
        "load_user_config_from_file", "load_user_config_from_env", "parse_path_list",
    })
    return env


CFG = _config_env()

MAMBA_ENV_KEYS = (
    "FLEXKV_MAMBA_DEMAND_SLOTS",
    "FLEXKV_MAMBA_NUM_ACTIVE_SESSIONS",
    "FLEXKV_MAMBA_DEVICE_POOL_SLOTS",
    "FLEXKV_MAMBA_DEVICE_POOL_FACTOR",
    "FLEXKV_MAMBA_SNAPSHOTS_PER_PATH",
    "FLEXKV_MAMBA_RELEASE_UNREACHABLE_FULL_TAIL",
    "FLEXKV_MAMBA_NUM_CPU_SLOTS",
    "FLEXKV_CPU_MAMBA_CACHE_RATIO",
    "FLEXKV_CPU_CACHE_GB",
    "FLEXKV_SSD_CACHE_GB",
    "FLEXKV_USE_MOONCAKE_STORE_BACKEND",
    "FLEXKV_MOONCAKE_STORE_CONFIG_PATH",
)


def _tree_module():
    path = ROOT / "tests" / "test_mamba_cache_cpu.py"
    spec = importlib.util.spec_from_file_location("mamba_cache_cpu_for_demand", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TREE = _tree_module()
TPB = TREE.TPB


def _groups():
    group = CFG["LayerGroupSpec"]
    model = CFG["ModelConfig"](
        num_layers=4, num_kv_heads=1, head_size=8, kv_dim=1, tp_size=2,
        layer_groups=[group(2, 1, 8, [0, 2], dtype=np.dtype("float16"))])
    groups = [group(2, 1, 12, [1, 3], dtype=np.dtype("float32")),
              group(2, 1, 8, [1, 3], dtype=np.dtype("float16"))]
    return model, groups


def _cache(mamba_kwargs, **overrides):
    kwargs = dict(tokens_per_block=4, enable_cpu=True, _user_cpu_cache_gb=1 / 1024,
                  cpu_mamba_cache_ratio=0.1)
    kwargs.update(overrides)
    kwargs["mamba"] = CFG["MambaPoolConfig"](**mamba_kwargs)
    return CFG["CacheConfig"](**kwargs)


def _configure(mamba_kwargs, **overrides):
    model, groups = _groups()
    cache = _cache(mamba_kwargs, **overrides)
    CFG["flexkv_logger"] = _Log()
    CFG["configure_mamba_pool"](model, cache, groups)
    return cache


def _chain(tree):
    """Three one-block nodes. Physical ids are 0, 1, 2 when inserted that way."""
    leaf = tree.insert(TREE.seq(range(6)), TREE.ids(0, 1, 2))
    mid = tree.split_node(leaf, 2)
    head = tree.split_node(mid, 1)
    return head, mid, leaf


class DemandMathTests(unittest.TestCase):
    def test_session_times_snapshots_and_device_pool_factor(self):
        count = CFG["mamba_demand_slot_count"]
        self.assertEqual(count(4, 0, 1.0, 2), 8)
        self.assertEqual(count(0, 4, 1.5, 2), 12)  # ceil(4 * 1.5) * 2
        self.assertEqual(count(3, 4, 2.0, 1), 8)   # max(3, 8)
        self.assertEqual(count(0, 3, 1.5, 1), 5)   # ceil(4.5)
        with self.assertRaisesRegex(ValueError, "num_active_sessions or device_pool"):
            count(0, 0, 1.0, 1)

    def test_align_clamps_to_budget_and_device_count(self):
        align = CFG["align_mamba_tier_slots"]
        # 1 MiB tier, 256-byte snapshot and full block → 4095 slots and 1 full block.
        self.assertEqual(align(100000, 1024 ** 2, 256, 256, 1), 4095)
        self.assertEqual(align(5, 1024 ** 2, 256, 256, 2), 4)
        self.assertEqual(align(1, 1024 ** 2, 256, 256, 2), 2)

    def test_ratio_path_unchanged_when_demand_disabled(self):
        ratio = _configure({"num_active_sessions": 1, "snapshots_per_path": 1})
        self.assertFalse(ratio.mamba.demand_slots)
        self.assertEqual(ratio.mamba.snapshot_bytes, 256)
        full_bytes = CFG["block_size_in_bytes_for_cache"](_groups()[0], ratio)
        self.assertEqual(full_bytes, 256)
        ratio_slots = int(1024 ** 2 * 0.1) // 256
        self.assertEqual(ratio.mamba.num_cpu_slots, ratio_slots)
        self.assertEqual(ratio.num_cpu_blocks, (1024 ** 2 - ratio_slots * 256) // 256)
        self.assertFalse(CFG["recompute_cache_block_counts"](_groups()[0], ratio))

    def test_demand_returns_saved_bytes_to_full_on_cpu(self):
        ratio = _configure({})
        demand = _configure({
            "demand_slots": True, "num_active_sessions": 4, "snapshots_per_path": 2,
        })
        self.assertEqual(demand.mamba.num_cpu_slots, 8)
        self.assertGreater(demand.num_cpu_blocks, ratio.num_cpu_blocks)
        self.assertEqual(
            demand.num_cpu_blocks - ratio.num_cpu_blocks,
            ratio.mamba.num_cpu_slots - demand.mamba.num_cpu_slots)
        self.assertTrue(any("full_kv_byte_delta=" in line for line in CFG["flexkv_logger"].lines))
        self.assertFalse(CFG["recompute_cache_block_counts"](_groups()[0], demand))
        self.assertEqual(demand.mamba.num_cpu_slots, 8)

    def test_positive_byte_delta_raises_num_cpu_blocks_the_engine_uses(self):
        """The GB->blocks estimate is not the live pool once demand returns bytes."""
        ratio = _configure({})
        model, groups = _groups()
        full_bytes = CFG["block_size_in_bytes_for_cache"](model, ratio)
        budget_blocks = (1024 ** 2) // full_bytes
        cache = _cache({
            "demand_slots": True,
            "num_active_sessions": 1,
            "snapshots_per_path": 1,
        })
        cache.num_cpu_blocks = budget_blocks
        cache._gb_estimated_num_cpu_blocks = budget_blocks
        CFG["flexkv_logger"] = _Log()
        CFG["configure_mamba_pool"](model, cache, groups)

        delta = ((ratio.mamba.num_cpu_slots - cache.mamba.num_cpu_slots)
                 * cache.mamba.snapshot_bytes)
        self.assertGreater(delta, 0)
        self.assertEqual(cache.mamba.num_cpu_slots, 1)
        self.assertGreater(cache.num_cpu_blocks, ratio.num_cpu_blocks)
        self.assertEqual(
            (cache.num_cpu_blocks - ratio.num_cpu_blocks) * full_bytes, delta)
        self.assertLess(cache.num_cpu_blocks, budget_blocks)
        self.assertTrue(any(
            f"num_cpu_blocks {budget_blocks} -> {cache.num_cpu_blocks}" in line
            for line in CFG["flexkv_logger"].lines))
        self.assertTrue(any(
            "Mamba capacity applied" in line for line in CFG["flexkv_logger"].lines))
        self.assertFalse(CFG["recompute_cache_block_counts"](model, cache))
        self.assertEqual(cache.num_cpu_blocks, (1024 ** 2 - cache.mamba.snapshot_bytes) // full_bytes)

        engine = TREE.ENV["CacheEngine"](
            TREE.ENV["DeviceType"].CPU, cache.num_cpu_blocks, TPB, 0.1,
            mamba_config=cache.mamba)
        self.assertEqual(engine.mempool.num_total_blocks, cache.num_cpu_blocks)
        self.assertGreater(engine.mempool.num_total_blocks, ratio.num_cpu_blocks)

    def test_demand_clamps_when_sessions_exceed_the_budget(self):
        demand = _configure({
            "demand_slots": True, "num_active_sessions": 100000, "snapshots_per_path": 1,
        })
        self.assertEqual(demand.mamba.num_cpu_slots, 4095)
        self.assertEqual(demand.num_cpu_blocks, 1)

    def test_explicit_cpu_slots_win_over_demand(self):
        cache = _configure({
            "num_cpu_slots": 17, "demand_slots": True, "num_active_sessions": 4,
        })
        self.assertEqual(cache.mamba.num_cpu_slots, 17)
        self.assertEqual(cache.num_cpu_blocks, (1024 ** 2 - 17 * 256) // 256)

    def test_ssd_and_remote_use_the_same_demand_and_return_bytes(self):
        common = dict(enable_ssd=True, _user_ssd_cache_gb=4 / 1024, ssd_cache_dir=["/ssd/a", "/ssd/b"])
        ratio = _configure({}, **common)
        demand = _configure({
            "demand_slots": True, "num_active_sessions": 5, "snapshots_per_path": 1,
        }, **common)
        self.assertEqual(demand.mamba.num_cpu_slots, 5)
        self.assertEqual(demand.mamba.num_ssd_slots, 4)  # two devices, round down from 5
        self.assertGreater(demand.num_ssd_blocks, ratio.num_ssd_blocks)
        self.assertEqual(
            (demand.num_ssd_blocks - ratio.num_ssd_blocks) * 256,
            (ratio.mamba.num_ssd_slots - demand.mamba.num_ssd_slots) * 256)
        self.assertFalse(CFG["recompute_cache_block_counts"](_groups()[0], demand))

        remote = dict(
            enable_remote=True, remote_cache_size_mode="file_size",
            remote_file_size=1024 ** 2,
            remote_cache_path=["/remote/a", "/remote/b"])
        remote_ratio = _configure({}, **remote)
        remote_demand = _configure({
            "demand_slots": True, "device_pool_slots": 4, "device_pool_factor": 1.0,
            "snapshots_per_path": 1,
        }, **remote)
        self.assertEqual(remote_demand.mamba.num_cpu_slots, 4)
        self.assertEqual(remote_demand.mamba.num_remote_slots, 4)
        self.assertGreater(remote_demand.num_remote_blocks, remote_ratio.num_remote_blocks)
        self.assertTrue(all(not path.endswith("_mamba") for path in remote_demand.remote_cache_path))

    def test_explicit_ssd_slots_stay_explicit_under_demand(self):
        cache = _configure({
            "demand_slots": True, "num_active_sessions": 4, "snapshots_per_path": 1,
            "num_ssd_slots": 2,
        }, enable_ssd=True, _user_ssd_cache_gb=1 / 1024, ssd_cache_dir="/ssd/only")
        self.assertEqual(cache.mamba.num_cpu_slots, 4)
        self.assertEqual(cache.mamba.num_ssd_slots, 2)

    def test_demand_without_a_base_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "num_active_sessions or device_pool"):
            _configure({"demand_slots": True})

    def test_invalid_pool_fields_rejected(self):
        with self.assertRaisesRegex(ValueError, "snapshots_per_path"):
            CFG["MambaPoolConfig"](snapshots_per_path=0)
        with self.assertRaisesRegex(ValueError, "device_pool_factor"):
            CFG["MambaPoolConfig"](device_pool_factor=0)
        with self.assertRaisesRegex(ValueError, "demand_slots"):
            CFG["MambaPoolConfig"](demand_slots="yes")
        coerced = CFG["MambaPoolConfig"](device_pool_factor=2)
        self.assertEqual(coerced.device_pool_factor, 2.0)
        tier = coerced.for_cache_tier(SimpleNamespace(name="CPU"))
        self.assertIsNone(tier)  # disabled until configure turns the pool on
        ready = CFG["MambaPoolConfig"](
            enabled=True, num_cpu_slots=4, num_ssd_slots=2,
            release_unreachable_full_tail=True, demand_slots=True, num_active_sessions=4)
        ssd = ready.for_cache_tier(SimpleNamespace(name="SSD"))
        self.assertTrue(ssd.release_unreachable_full_tail)
        self.assertTrue(ssd.demand_slots)
        self.assertEqual(ssd.num_cpu_slots, 2)


class EnvOverrideTests(unittest.TestCase):
    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in MAMBA_ENV_KEYS}
        for key in MAMBA_ENV_KEYS:
            os.environ.pop(key, None)

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _yaml(self, text):
        handle = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        handle.write(text)
        handle.close()
        self.addCleanup(os.remove, handle.name)
        return handle.name

    def test_yaml_values_used_when_env_is_unset(self):
        path = self._yaml(
            "cpu_cache_gb: 16\n"
            "ssd_cache_gb: 0\n"
            "cpu_mamba_cache_ratio: 0.2\n"
            "mamba:\n"
            "  demand_slots: true\n"
            "  num_active_sessions: 4\n"
            "  snapshots_per_path: 2\n"
            "  release_unreachable_full_tail: false\n"
        )
        user = CFG["load_user_config_from_file"](path)
        self.assertEqual(user.cpu_mamba_cache_ratio, 0.2)
        self.assertEqual(user.mamba["num_active_sessions"], 4)
        self.assertFalse(user.mamba["release_unreachable_full_tail"])
        cache = _configure(user.mamba, cpu_mamba_cache_ratio=user.cpu_mamba_cache_ratio)
        self.assertEqual(cache.mamba.num_cpu_slots, 8)
        self.assertFalse(cache.mamba.release_unreachable_full_tail)

    def test_explicit_env_overrides_yaml_and_blank_env_does_not(self):
        path = self._yaml(
            "cpu_cache_gb: 16\n"
            "ssd_cache_gb: 0\n"
            "cpu_mamba_cache_ratio: 0.2\n"
            "mamba:\n"
            "  demand_slots: true\n"
            "  num_active_sessions: 4\n"
            "  device_pool_slots: 1\n"
            "  snapshots_per_path: 1\n"
            "  release_unreachable_full_tail: false\n"
        )
        os.environ["FLEXKV_MAMBA_NUM_ACTIVE_SESSIONS"] = ""
        user = CFG["load_user_config_from_file"](path)
        self.assertEqual(user.mamba["num_active_sessions"], 4)

        os.environ["FLEXKV_MAMBA_NUM_ACTIVE_SESSIONS"] = "9"
        os.environ["FLEXKV_MAMBA_DEMAND_SLOTS"] = "0"
        os.environ["FLEXKV_MAMBA_RELEASE_UNREACHABLE_FULL_TAIL"] = "yes"
        os.environ["FLEXKV_CPU_MAMBA_CACHE_RATIO"] = "0.3"
        os.environ["FLEXKV_MAMBA_NUM_CPU_SLOTS"] = "6"
        user = CFG["load_user_config_from_file"](path)
        self.assertFalse(user.mamba["demand_slots"])
        self.assertEqual(user.mamba["num_active_sessions"], 9)
        self.assertTrue(user.mamba["release_unreachable_full_tail"])
        self.assertEqual(user.mamba["num_cpu_slots"], 6)
        self.assertEqual(user.mamba["device_pool_slots"], 1)  # yaml kept
        self.assertAlmostEqual(user.cpu_mamba_cache_ratio, 0.3)
        # Explicit slots still win, so turning demand off is observable as 6 slots.
        cache = _configure(user.mamba, cpu_mamba_cache_ratio=user.cpu_mamba_cache_ratio)
        self.assertEqual(cache.mamba.num_cpu_slots, 6)

    def test_env_only_load_picks_up_demand_knobs(self):
        os.environ["FLEXKV_CPU_CACHE_GB"] = "16"
        os.environ["FLEXKV_SSD_CACHE_GB"] = "0"
        os.environ["FLEXKV_MAMBA_DEMAND_SLOTS"] = "true"
        os.environ["FLEXKV_MAMBA_DEVICE_POOL_SLOTS"] = "3"
        os.environ["FLEXKV_MAMBA_DEVICE_POOL_FACTOR"] = "2"
        os.environ["FLEXKV_MAMBA_SNAPSHOTS_PER_PATH"] = "2"
        os.environ["FLEXKV_MAMBA_RELEASE_UNREACHABLE_FULL_TAIL"] = "on"
        user = CFG["load_user_config_from_env"]()
        self.assertEqual(user.mamba["device_pool_slots"], 3)
        self.assertEqual(user.mamba["snapshots_per_path"], 2)
        self.assertTrue(user.mamba["demand_slots"])
        self.assertTrue(user.mamba["release_unreachable_full_tail"])
        self.assertEqual(
            CFG["mamba_demand_slot_count"](0, 3, 2.0, 2), 12)
        cache = _configure(user.mamba)
        self.assertEqual(cache.mamba.num_cpu_slots, 12)

    def test_bad_env_values_raise(self):
        os.environ["FLEXKV_MAMBA_DEMAND_SLOTS"] = "maybe"
        with self.assertRaisesRegex(ValueError, "FLEXKV_MAMBA_DEMAND_SLOTS"):
            CFG["load_user_config_from_env"]()
        os.environ["FLEXKV_MAMBA_DEMAND_SLOTS"] = "1"
        os.environ["FLEXKV_CPU_MAMBA_CACHE_RATIO"] = "1"
        with self.assertRaisesRegex(ValueError, "cpu_mamba_cache_ratio"):
            CFG["load_user_config_from_env"]()
        os.environ["FLEXKV_CPU_MAMBA_CACHE_RATIO"] = "nope"
        with self.assertRaisesRegex(ValueError, "FLEXKV_CPU_MAMBA_CACHE_RATIO"):
            CFG["load_user_config_from_env"]()


class CoordinatedEvictionTests(unittest.TestCase):
    def setUp(self):
        self.tree = TREE.ENV["RadixTreeIndex"](TPB)

    def test_default_keeps_full_tail_after_internal_mamba_drop(self):
        head, mid, leaf = _chain(self.tree)
        self.tree.set_mamba(mid, 0)
        self.tree.set_mamba(head, 1)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual(count, 1)
        self.assertEqual(len(blocks), 0)
        self.assertEqual(self.tree.total_cached_blocks(), 3)
        self.assertFalse(mid.has_mamba())
        self.assertTrue(head.has_mamba())
        self.assertEqual(list(leaf.physical_blocks), [2])
        match = self.tree.match_prefix(TREE.seq(range(6)))
        self.assertEqual(match.num_matched_blocks, 3)
        self.assertEqual(match.mamba_hit_blocks, 1)

    def test_enabled_flag_frees_tail_past_the_surviving_checkpoint(self):
        self.tree.set_mamba_release_unreachable_full_tail(True)
        head, mid, _leaf = _chain(self.tree)
        self.tree.set_mamba(mid, 0)
        self.tree.set_mamba(head, 1)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual(count, 1)
        self.assertEqual(set(blocks), {1, 2})
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [0])
        self.assertTrue(head.has_mamba())
        self.assertEqual(list(head.physical_blocks), [0])
        self.assertEqual(self.tree.total_cached_blocks(), 1)
        match = self.tree.match_prefix(TREE.seq(range(6)))
        self.assertEqual(match.num_matched_blocks, 1)
        self.assertEqual(match.mamba_hit_blocks, 1)
        self.assertIs(match.last_mamba_node, head)

    def test_fork_ancestor_and_live_child_stay_dead_sibling_goes(self):
        self.tree.set_mamba_release_unreachable_full_tail(True)
        primary = self.tree.insert(TREE.seq(range(4)), TREE.ids(0, 1))
        ancestor = self.tree.split_node(primary, 1)
        sibling = self.tree.insert(TREE.seq([0, 1, 8, 9]), TREE.ids(2))
        self.tree.set_mamba(ancestor, 0)
        self.tree.set_mamba(primary, 1)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual(count, 1)
        self.assertEqual(set(blocks), {2})
        self.assertFalse(ancestor.has_mamba())
        self.assertTrue(primary.has_mamba())
        self.assertEqual(list(ancestor.physical_blocks), [0])
        self.assertEqual(list(primary.physical_blocks), [1])
        self.assertFalse(sibling.has_mamba())
        self.assertEqual(self.tree.total_cached_blocks(), 2)
        live = self.tree.match_prefix(TREE.seq(range(4)))
        self.assertEqual(live.num_matched_blocks, 2)
        self.assertEqual(live.mamba_hit_blocks, 2)
        dead = self.tree.match_prefix(TREE.seq([0, 1, 8, 9]))
        self.assertEqual(dead.num_matched_blocks, 1)
        self.assertEqual(dead.mamba_hit_blocks, 0)

    def test_mamba_lock_and_full_lock_protect_pages(self):
        self.tree.set_mamba_release_unreachable_full_tail(True)
        head, _mid, leaf = _chain(self.tree)
        self.tree.set_mamba(leaf, 0)
        self.tree.set_mamba(head, 1)
        leaf.inc_mamba_lock_ref()
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual((len(blocks), count), (0, 1))
        self.assertTrue(leaf.has_mamba())
        self.assertEqual(leaf.mamba_lock_ref, 1)
        self.assertFalse(head.has_mamba())
        self.assertEqual(self.tree.total_cached_blocks(), 3)
        self.assertEqual(self.tree.evict_mamba(1)[1], 0)
        leaf.dec_mamba_lock_ref()

        tree = TREE.ENV["RadixTreeIndex"](TPB)
        tree.set_mamba_release_unreachable_full_tail(True)
        head, _mid, leaf = _chain(tree)
        tree.set_mamba(leaf, 0)
        tree.set_mamba(head, 1)
        leaf.lock()
        blocks, count = tree.evict_mamba(1)
        self.assertEqual((len(blocks), count), (0, 1))
        self.assertFalse(leaf.has_mamba())
        self.assertEqual(list(leaf.physical_blocks), [2])
        leaf.unlock()
        blocks, count = tree.evict_mamba(1)
        self.assertEqual(count, 1)
        self.assertEqual(set(blocks), {0, 1, 2})
        self.assertTrue(tree.is_empty())

    def test_live_swa_and_swa_lock_keep_the_full_tail(self):
        self.tree.set_mamba_release_unreachable_full_tail(True)
        head, _mid, leaf = _chain(self.tree)
        self.tree.set_mamba(head, 0)
        self.tree.set_swa(leaf, 7)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual((len(blocks), count), (0, 1))
        self.assertTrue(leaf.has_swa())
        self.assertEqual(self.tree.total_cached_blocks(), 3)
        self.assertEqual(self.tree.drain_freed_swa_slots(), [])

        tree = TREE.ENV["RadixTreeIndex"](TPB)
        tree.set_mamba_release_unreachable_full_tail(True)
        head, _mid, leaf = _chain(tree)
        tree.set_mamba(leaf, 0)
        tree.set_mamba(head, 1)
        leaf.inc_swa_lock_ref()
        blocks, count = tree.evict_mamba(1)
        self.assertEqual((len(blocks), count), (0, 1))
        self.assertEqual(tree.total_cached_blocks(), 3)
        leaf.dec_swa_lock_ref()

    def test_split_keeps_suffix_checkpoint_and_merge_still_moves_the_slot(self):
        self.tree.set_mamba_release_unreachable_full_tail(True)
        leaf = self.tree.insert(TREE.seq(range(8)), TREE.ids(0, 1, 2, 3))
        prefix = self.tree.split_node(leaf, 2)
        self.tree.set_mamba(prefix, 0)
        self.tree.set_mamba(leaf, 1)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual((len(blocks), count), (0, 1))
        self.assertFalse(prefix.has_mamba())
        self.assertTrue(leaf.has_mamba())
        self.assertEqual(self.tree.total_cached_blocks(), 4)
        self.assertEqual(self.tree.match_prefix(TREE.seq(range(8))).mamba_hit_blocks, 4)

        tree = TREE.ENV["RadixTreeIndex"](TPB)
        tree.set_mamba_release_unreachable_full_tail(True)
        leaf = tree.insert(TREE.seq(range(8)), TREE.ids(0, 1, 2, 3))
        parent = tree.split_node(leaf, 2)
        tree.set_mamba(parent, 0)
        tree.set_mamba(leaf, 1)
        tree.merge_child(parent)
        self.assertEqual(parent.mamba_host_slot, 1)
        self.assertEqual(tree.drain_freed_mamba_slots(), [0])
        self.assertEqual(tree.total_cached_blocks(), 4)

    def test_live_swa_on_the_victim_leaf_keeps_full_pages(self):
        self.tree.set_mamba_release_unreachable_full_tail(True)
        leaf = self.tree.insert(TREE.seq(range(4)), TREE.ids(0, 1))
        self.tree.set_mamba(leaf, 0)
        self.tree.set_swa(leaf, 3)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual((len(blocks), count), (0, 1))
        self.assertFalse(leaf.has_mamba())
        self.assertTrue(leaf.has_swa())
        self.assertEqual(list(leaf.physical_blocks), [0, 1])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [])

    def test_checkpoint_free_sibling_is_freed_with_the_victim_branch(self):
        self.tree.set_mamba_release_unreachable_full_tail(True)
        head, mid, _leaf = _chain(self.tree)
        sibling = self.tree.insert(TREE.seq([0, 1, 8, 9]), TREE.ids(3))
        self.tree.set_mamba(mid, 0)
        self.tree.set_mamba(head, 1)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual(count, 1)
        self.assertEqual(set(blocks), {1, 2, 3})
        self.assertTrue(head.has_mamba())
        self.assertEqual(list(head.physical_blocks), [0])
        self.assertEqual(head.num_children(), 0)
        self.assertEqual(self.tree.total_cached_blocks(), 1)
        self.assertFalse(sibling.has_mamba())

    def test_deep_chain_does_not_recurse_off_the_stack(self):
        self.tree.set_mamba_release_unreachable_full_tail(True)
        depth = 1200
        leaf = self.tree.insert(TREE.seq(range(depth * TPB)), TREE.ids(*range(depth)))
        node = leaf
        for length in range(depth - 1, 0, -1):
            node = self.tree.split_node(node, length)
        head = node
        self.tree.set_mamba(head, 0)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual(count, 1)
        self.assertEqual(len(blocks), depth)
        self.assertTrue(self.tree.is_empty())

    def test_reset_keeps_the_flag(self):
        self.tree.set_mamba_release_unreachable_full_tail(True)
        self.tree.reset()
        self.assertTrue(self.tree._mamba_release_unreachable_full_tail)

    def test_cpu_and_ssd_engines_reclaim_only_their_own_tier(self):
        device = TREE.ENV["DeviceType"]
        cpu = TREE.ENV["CacheEngine"](
            device.CPU, 16, TPB, 0.1,
            mamba_config=SimpleNamespace(
                enabled=True, num_cpu_slots=4, release_unreachable_full_tail=True))
        ssd = TREE.ENV["CacheEngine"](
            device.SSD, 16, TPB, 0.1,
            mamba_config=SimpleNamespace(
                enabled=True, num_cpu_slots=4, release_unreachable_full_tail=False))
        self.assertTrue(cpu.index._mamba_release_unreachable_full_tail)
        self.assertFalse(ssd.index._mamba_release_unreachable_full_tail)

        def build(engine):
            blocks = engine.mempool.allocate_blocks(3).copy()
            leaf = engine.index.insert(TREE.seq(range(6)), blocks)
            mid = engine.index.split_node(leaf, 2)
            head = engine.index.split_node(mid, 1)
            mid_slot = int(engine.mamba_pool.allocate())
            head_slot = int(engine.mamba_pool.allocate())
            engine.index.set_mamba(mid, mid_slot)
            engine.index.set_mamba(head, head_slot)
            return head

        cpu_head = build(cpu)
        ssd_head = build(ssd)
        cpu_free = cpu.mempool.num_free_blocks
        ssd_free = ssd.mempool.num_free_blocks
        self.assertEqual(cpu._evict_mamba_slots(1), 1)
        self.assertEqual(ssd._evict_mamba_slots(1), 1)
        self.assertEqual(cpu.mempool.num_free_blocks, cpu_free + 2)
        self.assertEqual(ssd.mempool.num_free_blocks, ssd_free)
        self.assertEqual(cpu.index.total_cached_blocks(), 1)
        self.assertEqual(ssd.index.total_cached_blocks(), 3)
        self.assertTrue(cpu_head.has_mamba())
        self.assertTrue(ssd_head.has_mamba())
        self.assertEqual(cpu.mamba_pool.num_used, 1)
        self.assertEqual(ssd.mamba_pool.num_used, 1)
        self.assertEqual(cpu.index.match_prefix(TREE.seq(range(6))).mamba_hit_blocks, 1)
        self.assertEqual(ssd.index.match_prefix(TREE.seq(range(6))).num_matched_blocks, 3)


def _host_register_selector():
    env = {}
    _load("flexkv/transfer/workers/cpu_ssd.py", env, {"select_host_register_device"})
    return env["select_host_register_device"]


SELECT_HOST_REGISTER_DEVICE = _host_register_selector()


class HostRegisterDeviceTests(unittest.TestCase):
    """SSD workers must not pin until a CUDA context can be created.

    Under PP=8, GPU0 is already full of stage-0 weights. ``cudaHostRegister``
    with no bound device creates that context on cuda:0 and OOMs. The selector
    tries a configured device, then 0..count-1, and keeps the first success.
    """

    def test_preferred_device_is_used_when_its_context_succeeds(self):
        seen = []

        def probe(index):
            seen.append(index)

        chosen = SELECT_HOST_REGISTER_DEVICE(8, probe, preferred=1)
        self.assertEqual(chosen, 1)
        self.assertEqual(seen, [1])

    def test_oom_on_gpu0_falls_back_to_the_next_device(self):
        seen = []

        def probe(index):
            seen.append(index)
            if index == 0:
                raise RuntimeError("cudaErrorMemoryAllocation")

        self.assertEqual(SELECT_HOST_REGISTER_DEVICE(8, probe), 1)
        self.assertEqual(seen, [0, 1])

    def test_preferred_oom_continues_across_the_remaining_devices(self):
        def probe(index):
            if index in (0, 3):
                raise RuntimeError("cudaErrorMemoryAllocation")

        self.assertEqual(SELECT_HOST_REGISTER_DEVICE(4, probe, preferred="3"), 1)

    def test_every_device_oom_names_the_failures(self):
        def probe(index):
            raise RuntimeError(f"oom {index}")

        with self.assertRaisesRegex(RuntimeError, "cuda:0: oom 0"):
            SELECT_HOST_REGISTER_DEVICE(2, probe)

    def test_preferred_outside_the_device_range_is_rejected(self):
        def probe(index):
            raise AssertionError(f"probed {index}")

        with self.assertRaisesRegex(ValueError, "outside"):
            SELECT_HOST_REGISTER_DEVICE(4, probe, preferred=7)

    def test_no_devices_is_rejected_before_probing(self):
        def probe(index):
            raise AssertionError(f"probed {index}")

        with self.assertRaisesRegex(RuntimeError, "at least one CUDA device"):
            SELECT_HOST_REGISTER_DEVICE(0, probe)

    def test_ssd_worker_binds_before_it_pins(self):
        text = (ROOT / "flexkv/transfer/workers/cpu_ssd.py").read_text()
        init = text.split("def __init__", 1)[1].split("def _bind_cuda_before_host_pin", 1)[0]
        self.assertLess(
            init.index("self._bind_cuda_before_host_pin()"),
            init.index("self._pin_op_buffer()"))


if __name__ == "__main__":
    unittest.main()
