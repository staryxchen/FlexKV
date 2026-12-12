"""Numpy-only executable tests for independent Mamba indexing and CPU plans.

Run directly with ``python3 tests/test_mamba_cache_cpu.py`` on machines without
PyTorch/native extensions. AST loading executes the real index, allocator,
planner, task manager, transfer graph and commit code without their GPU import
side effects. Hashing (SHA256 test backend), tracing/logging, runtime scheduling
and transport polling are replaced. These tests are not native/CUDA or
byte-transfer validation; see test_mamba_cache_native.py.
"""
import ast
import hashlib
import math
import os
import heapq
import itertools
import logging
from operator import index
from dataclasses import dataclass, field, replace, InitVar
from enum import Enum, IntEnum, auto
from functools import partial, wraps
from pathlib import Path
import sys
import threading
import time
import types
from typing import *
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class _StripImports(ast.NodeTransformer):
    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None


def _load(relative, env, names=None):
    tree = ast.parse((ROOT / relative).read_text())
    if names is not None:
        tree.body = [node for node in tree.body
                     if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                     and node.name in names]
    else:
        tree.body = [node for node in tree.body if not isinstance(node, ast.If)]
    tree = _StripImports().visit(tree)
    tree.body.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
    ast.fix_missing_locations(tree)
    exec(compile(tree, str(ROOT / relative), "exec"), env)


class _Hasher:
    def __init__(self):
        self.reset()

    def reset(self):
        self.value = hashlib.sha256()

    def update(self, value):
        self.value.update(value.tobytes())

    def digest(self):
        return int.from_bytes(self.value.digest()[:8], "little", signed=True)


def _hashes(tokens, block_size, hasher):
    result = []
    for offset in range(0, len(tokens) // block_size * block_size, block_size):
        hasher.update(tokens[offset:offset + block_size])
        result.append(hasher.digest())
    return np.array(result, dtype=np.int64)


def _environment():
    module = types.ModuleType("_mamba_cpu_spec")
    sys.modules[module.__name__] = module
    env = module.__dict__
    env.update({key: value for key, value in globals().items() if not key.startswith("__")})
    noop = lambda *args, **kwargs: None
    env.update(Hasher=_Hasher, HashType=int, gen_hashes=_hashes,
               get_hash_size=lambda: 8, _INT64=np.dtype(np.int64),
               nvtx=types.SimpleNamespace(annotate=lambda *a, **kw: lambda f: f,
                   start_range=noop, end_range=noop, push_range=noop, pop_range=noop),
               flexkv_logger=types.SimpleNamespace(error=noop, debug=noop, info=noop,
                   is_enabled_for=lambda *a: False),
               log_hop=lambda *a, **k: None,
               summarize_id_tensor=lambda *a: "ids",
               eviction_log_aggregator=types.SimpleNamespace(record=noop),
               GLOBAL_CONFIG_FROM_ENV=types.SimpleNamespace(enable_layerwise_transfer=False),
               DEVICE_TYPE=["CPU", "GPU", "SSD", "REMOTE"],
               _VALID_EVICTION_POLICIES={"lru", "lfu", "slru", "fifo", "mru", "filo"})
    _load("flexkv/common/pool.py", env, {"PoolId"})
    _load("flexkv/common/block.py", env, {"SequenceMeta", "_get_namespace_hash_key", "format_block_hash"})
    _load("flexkv/common/type.py", env)
    _load("flexkv/common/transfer.py", env)
    _load("flexkv/cache/mamba_pipeline.py", env)
    _load("flexkv/cache/mempool.py", env)
    _load("flexkv/cache/radixtree.py", env, {"MatchResult", "RadixNode", "RadixTreeIndex"})
    _load("flexkv/cache/mamba_cache_engine.py", env)
    _load("flexkv/cache/swa_cache_engine.py", env, {"SWAPutChainOpIds", "SWAOpConstructor"})
    _load("flexkv/cache/cache_engine.py", env, {"CacheStrategy"})
    env["DEFAULT_CACHE_STRATEGY"] = env["CacheStrategy"]()
    _load("flexkv/cache/cache_engine.py", env, {
        "_synchronized_cache_tree", "TransferPlanHandle", "RequestWindow",
        "DeferredCacheInsert", "DeferredPublishResult", "DeferredRelease",
        "DeferredTierCommit", "PutTransferPlan", "GetTransferPlan",
        "CacheEngine", "GlobalCacheEngine"})
    env.update(on_runtime=lambda f=None, **kw: f if f is not None else (lambda f: f),
               get_nvtx_default_color=lambda: 0)
    _load("flexkv/common/request.py", env, {"StoreReservationError"})
    _load("flexkv/kvtask.py", env, {
        "TaskStatus", "TaskType", "KVTask", "KVTaskManager", "KVTaskEngine"})
    return env


ENV = _environment()
TPB = 2


def seq(values, namespace=None):
    return ENV["SequenceMeta"](np.array(values, dtype=np.int64), TPB, namespace)


def ids(*values):
    return np.array(values, dtype=np.int64)


def planner(slots=4, blocks=32, policy="dense", cap=None):
    cfg = types.SimpleNamespace(
        enabled=True, num_cpu_slots=slots,
        checkpoint_policy=policy, max_states_per_path=cap)
    engine = ENV["CacheEngine"](ENV["DeviceType"].CPU, blocks, TPB, 0,
                                 mamba_config=cfg)
    value = ENV["GlobalCacheEngine"].__new__(ENV["GlobalCacheEngine"])
    value.cpu_cache_engine = engine
    value.cache_engines = {ENV["DeviceType"].CPU: engine}
    value._cache_tree_lock = threading.RLock()
    value.tokens_per_block = TPB
    value._metrics_collector = None
    value.index_accel = False
    value.ssd_cache_engine = value.remote_cache_engine = None
    value.swa_op_constructor = types.SimpleNamespace(enabled=False)
    value._empty_put_return = lambda request_id: ENV["PutTransferPlan"].empty()
    value.cache_config = types.SimpleNamespace(
        mamba=cfg, tokens_per_block=TPB, enable_cpu=True,
        enable_mamba_transfer=True, enable_swa_transfer=False,
        enable_ssd=False, enable_remote=False, enable_gds=False,
        enable_p2p_cpu=False, enable_p2p_ssd=False)
    return value


def put(value, tokens, namespace=None, end=None, request_finished=None):
    tokens = np.asarray(tokens, dtype=np.int64)
    mask = None if end is None else np.arange(len(tokens)) < end
    size = len(tokens) if end is None else end
    kwargs = {}
    if request_finished is not None:
        kwargs["mamba_request_finished"] = request_finished
    return value.put(1, tokens, mask, np.arange(size, dtype=np.int64), 0,
                     namespace=namespace, mamba_aware=True, **kwargs)


def mamba_ops(graph):
    return [op for op in graph._op_map.values()
            if getattr(op, "pool_id", None) == ENV["PoolId"].MAMBA]


def get(value, tokens, namespace=None, end=None, begin=0, compact=False):
    tokens = np.asarray(tokens, dtype=np.int64)
    end = len(tokens) if end is None else end
    mask = (np.arange(len(tokens)) >= begin) & (np.arange(len(tokens)) < end)
    return value.get(1, tokens, mask, np.arange(end - begin, dtype=np.int64), 0,
                     namespace=namespace, mamba_aware=True, count_only=compact)


def complete(plan, failed=False):
    for callback in plan[3].values():
        callback(types.SimpleNamespace(failed=failed, block_results=None))
    plan[2]()


class MambaIndexTests(unittest.TestCase):
    def setUp(self):
        self.tree = ENV["RadixTreeIndex"](TPB)

    def test_existing_swa_python_invariants(self):
        path = "tests/test_swa_node_mount.py"
        tree = ast.parse((ROOT / path).read_text())
        names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)
                 and (node.name.startswith("test_py_")
                      or node.name.startswith("test_promote_swa_")
                      or node.name in {"_seq", "_phys", "_three_swa_leaves"})}
        # This one imports the production torch-bearing SWAPoolConfig; its
        # allocator/reset equivalent is tested independently below.
        names.discard("test_py_reset_rearms_swa_pool_via_host_pool")
        ENV["TPB"] = TPB
        _load(path, ENV, names)
        for name in sorted(names):
            if name.startswith("test_"):
                with self.subTest(existing=name):
                    ENV[name]()

    def test_split_and_exact_checkpoint_only(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        self.tree.set_mamba(node, 0)
        self.tree.set_swa(node, 0)
        prefix = self.tree.split_node(node, 2)
        self.assertFalse(prefix.has_mamba())
        self.assertFalse(prefix.has_swa())
        self.assertEqual(self.tree.match_prefix(seq(range(6))).mamba_hit_blocks, 0)
        self.tree.set_mamba(prefix, 1)
        result = self.tree.match_prefix(seq(range(6)))
        self.assertEqual(result.num_matched_blocks, 3)
        self.assertEqual(result.mamba_hit_blocks, 2)
        self.assertIs(result.last_mamba_node, prefix)
        self.assertEqual(self.tree.match_prefix(seq(range(8))).mamba_hit_blocks, 4)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [])

    def test_independent_lru_and_internal_eviction(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        prefix = self.tree.split_node(node, 2)
        self.tree.set_mamba(prefix, 0)
        self.tree.set_mamba(node, 1)
        self.tree.set_swa(prefix, 0)
        self.tree.set_swa(node, 1)
        self.tree.promote_swa(prefix)
        blocks, count = self.tree.evict_mamba(1)
        self.assertEqual(count, 1)
        self.assertEqual(len(blocks), 0)
        self.assertTrue(prefix.has_swa())
        self.assertFalse(prefix.has_mamba())
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [0])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [])
        self.assertEqual(self.tree.match_prefix(seq(range(8))).mamba_hit_blocks, 4)

    def test_cross_pool_pin_prevents_leaf_deletion(self):
        for victim, pin in (("mamba", "swa"), ("swa", "mamba")):
            tree = ENV["RadixTreeIndex"](TPB)
            node = tree.insert(seq(range(4)), ids(0, 1))
            tree.set_swa(node, 0)
            tree.set_mamba(node, 0)
            getattr(node, "inc_" + pin + "_lock_ref")()
            self.assertEqual(len(tree.evict(2)[0]), 0)
            blocks, count = getattr(tree, "evict_" + victim)(1)
            self.assertEqual((len(blocks), count), (0, 1))
            self.assertTrue(getattr(node, "has_" + pin)())
            getattr(node, "dec_" + pin + "_lock_ref")()
            blocks, _ = tree.evict(2)
            self.assertEqual(len(blocks), 2)
            self.assertEqual(tree.drain_freed_mamba_slots(), [0])
            self.assertEqual(tree.drain_freed_swa_slots(), [0])

    def test_leaf_deletion_cascades_but_stops_at_other_live_sidecar(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        prefix = self.tree.split_node(node, 2)
        self.tree.set_mamba(node, 0)
        self.tree.set_swa(prefix, 0)
        blocks, _ = self.tree.evict_mamba(1)
        self.assertEqual(list(blocks), [2, 3])
        self.assertEqual(self.tree.total_cached_blocks(), 2)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [0])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [])
        self.tree.record_freed_swa_slot(prefix)
        self.tree.insert(seq(range(8)), ids(2, 3))
        self.tree.set_mamba(self.tree.match_prefix(seq(range(8))).last_node, 1)
        blocks, _ = self.tree.evict_mamba(1)
        self.assertEqual(set(blocks), {0, 1, 2, 3})
        self.assertTrue(self.tree.is_empty())

    def test_full_shrink_frees_both_once(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        self.tree.set_mamba(node, 7)
        self.tree.set_swa(node, 7)
        self.assertEqual(list(self.tree.evict(1)[0]), [3])
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [7])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [7])
        self.tree.evict(3)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [])

    def test_mamba_pin_and_full_pin_have_distinct_effect(self):
        node = self.tree.insert(seq(range(4)), ids(0, 1))
        self.tree.set_mamba(node, 3)
        node.inc_mamba_lock_ref()
        self.assertEqual(self.tree.evict_mamba(1)[1], 0)
        node.dec_mamba_lock_ref()
        node.lock()
        self.assertEqual(self.tree.evict_mamba(1)[1], 1)
        self.assertEqual(self.tree.total_cached_blocks(), 2)
        node.unlock()

    def test_probe_does_not_heat_mamba_lru(self):
        a = self.tree.insert(seq(range(4)), ids(0, 1))
        b = self.tree.insert(seq(range(10, 14)), ids(2, 3))
        self.tree.set_mamba(a, 0)
        self.tree.set_mamba(b, 1)
        self.tree.match_prefix(seq(range(4)), update_cache_info=False)
        self.tree.evict_mamba(1)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [0])

    def test_merge_moves_both_sidecars_and_respects_pins(self):
        node = self.tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        parent = self.tree.split_node(node, 2)
        for pool in ("swa", "mamba"):
            getattr(self.tree, "set_" + pool)(parent, 0)
            getattr(self.tree, "set_" + pool)(node, 1)
        node.inc_mamba_lock_ref()
        with self.assertRaises(RuntimeError):
            self.tree.merge_child(parent)
        node.dec_mamba_lock_ref()
        self.tree.merge_child(parent)
        self.assertEqual(parent.mamba_host_slot, 1)
        self.assertEqual(parent.swa_host_slot, 1)
        self.assertEqual(self.tree.drain_freed_mamba_slots(), [0])
        self.assertEqual(self.tree.drain_freed_swa_slots(), [0])


class MambaPlannerTests(unittest.TestCase):
    def test_default_public_put_remains_full_only(self):
        value = planner()
        tokens = np.arange(8, dtype=np.int64)
        plan = value.put(1, tokens, None, tokens, 0)
        self.assertTrue(all(op.pool_id == ENV["PoolId"].FULL_KV
                            for op in plan[0]._op_map.values()))
        complete(plan)
        match = value.cpu_cache_engine.match(seq(range(8)))
        self.assertEqual(match.num_matched_blocks, 4)
        self.assertEqual(match.mamba_hit_blocks, 0)
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
        self.assertEqual(value.put(2, tokens, None, tokens, 0)[0].num_ops, 0)

    def test_joint_publish_and_get_barrier_pins(self):
        value = planner()
        plan = put(value, range(8))
        self.assertEqual(value.cpu_cache_engine.index.total_cached_blocks(), 0)
        self.assertEqual(len(plan[3]), 2)
        first = next(iter(plan[3].values()))
        first()
        self.assertEqual(value.cpu_cache_engine.index.total_cached_blocks(), 0)
        complete(plan)
        engine = value.cpu_cache_engine
        self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 4)
        self.assertEqual(engine.mamba_pool.num_used, 1)
        read = get(value, range(8))
        self.assertEqual(int(read[1].sum()), 8)
        graph = read[0]
        state = next(op for op in graph._op_map.values() if op.pool_id == ENV["PoolId"].MAMBA)
        self.assertEqual(state.dst_block_ids.tolist(), [-1])
        self.assertEqual(len(graph._op_map[read[4]].predecessors), 2)
        node = engine.match(seq(range(8))).last_mamba_node
        self.assertEqual(node.mamba_lock_ref, 1)
        self.assertEqual(engine._evict_mamba_slots(1), 0)
        read[2].abort()
        read[2]()  # idempotent, including abort/completion races
        self.assertEqual(node.mamba_lock_ref, 0)
        self.assertEqual(node.lock_cnt, 0)

    def test_full_only_is_not_a_checkpoint_then_state_only_backfill(self):
        value = planner()
        engine = value.cpu_cache_engine
        blocks = engine.take(4)
        engine.insert(seq(range(8)), blocks)
        self.assertEqual(get(value, range(8))[1].sum(), 0)
        plan = put(value, range(8))
        self.assertEqual(plan[1].sum(), 0)
        self.assertEqual(plan[0].num_ops, 1)
        state = next(iter(plan[0]._op_map.values()))
        self.assertEqual(state.pool_id, ENV["PoolId"].MAMBA)
        # Late binding has no Full op and therefore accepts an empty Full map.
        plan[0].set_gpu_blocks(ids(), None, ids(17))
        self.assertEqual(state.src_block_ids.tolist(), [17])
        complete(plan)
        read = get(value, range(8))
        self.assertEqual(read[1].sum(), 8)
        read[2]()

    def test_interior_checkpoint_and_bounded_get(self):
        value = planner()
        complete(put(value, range(8)))
        self.assertEqual(get(value, range(8), end=6)[1].sum(), 0)
        # Full already cached: split at exactly the earlier checkpoint boundary.
        complete(put(value, range(8), end=4))
        read = get(value, range(8), end=6)
        self.assertEqual(read[1].tolist(), [True] * 4 + [False] * 4)
        read[2]()
        read = get(value, range(8), begin=2, end=6, compact=True)
        self.assertEqual((read[1].start, read[1].stop), (2, 4))
        read[2]()

    def test_failed_and_cancelled_writers_never_publish(self):
        for fail in (True, False):
            value = planner()
            plan = put(value, range(8))
            if fail:
                complete(plan, failed=True)
            else:
                plan[2].abort()
            engine = value.cpu_cache_engine
            self.assertTrue(engine.index.is_empty())
            self.assertEqual(engine.mamba_pool.num_used, 0)
            self.assertEqual(engine.mempool.num_free_blocks, 32)
            plan[2].abort()

    def test_missing_writer_completion_fails_closed(self):
        value = planner()
        plan = put(value, range(8))
        next(iter(plan[3].values()))()
        plan[2]()
        self.assertTrue(value.cpu_cache_engine.index.is_empty())
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)

    def test_concurrent_writers_rematch_and_deduplicate(self):
        value = planner()
        a, b = put(value, range(8)), put(value, range(8))
        complete(b)
        complete(a)
        engine = value.cpu_cache_engine
        self.assertEqual(engine.index.total_cached_blocks(), 4)
        self.assertEqual(engine.mempool.num_used_blocks, 4)
        self.assertEqual(engine.mamba_pool.num_used, 1)

    def test_alloc_failure_does_not_leak(self):
        value = planner(blocks=2)
        plan = put(value, range(8))
        self.assertEqual(plan[0].num_ops, 0)
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
        self.assertEqual(value.cpu_cache_engine.mempool.num_free_blocks, 2)

    def test_namespace_and_reset(self):
        value = planner()
        complete(put(value, range(8), namespace=["tenant-a"]))
        self.assertEqual(get(value, range(8), namespace=["tenant-b"])[1].sum(), 0)
        engine = value.cpu_cache_engine
        engine.reset()
        self.assertTrue(engine.index.is_empty())
        self.assertEqual(engine.mamba_pool.num_used, 0)
        self.assertEqual(engine.mempool.num_free_blocks, 32)

    def test_capacity_evicts_leaf_and_recycles_full(self):
        value = planner(slots=1)
        complete(put(value, range(8)))
        complete(put(value, range(10, 18)))
        engine = value.cpu_cache_engine
        self.assertEqual(engine.mamba_pool.num_used, 1)
        self.assertEqual(engine.mempool.num_used_blocks, 4)
        self.assertEqual(engine.match(seq(range(8))).num_matched_blocks, 0)

    def test_unaligned_put_does_not_relabel_checkpoint(self):
        value = planner()
        with self.assertRaises(ValueError):
            put(value, range(7))
        with self.assertRaises(ValueError):
            put(value, range(8), end=5)
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
        self.assertEqual(value.cpu_cache_engine.mempool.num_used_blocks, 0)

    def test_unsupported_modes_rejected(self):
        for attr in ("enable_gds", "enable_p2p_cpu", "enable_p2p_ssd",
                     "enable_kv_sharing", "enable_3rd_remote", "enable_swa_transfer"):
            value = planner()
            setattr(value.cache_config, attr, True)
            with self.assertRaises(NotImplementedError):
                put(value, range(8))
        value = planner()
        value.cache_config.enable_mamba_transfer = False
        with self.assertRaises(ValueError):
            get(value, range(8))

    def test_pressure_and_inflight_plan_accounting(self):
        value = planner(slots=5, blocks=24)
        rng = np.random.RandomState(17)
        pending = []
        for step in range(400):
            if pending and (len(pending) >= 4 or rng.rand() < 0.4):
                plan, is_put = pending.pop(int(rng.randint(len(pending))))
                if rng.rand() < 0.3:
                    plan[2].abort()
                elif is_put:
                    complete(plan)
                else:
                    plan[2]()
            else:
                length = int(rng.randint(1, 5)) * 2
                tokens = np.arange(length) + int(rng.randint(6)) * 20
                is_put = rng.rand() < 0.65
                plan = put(value, tokens) if is_put else get(value, tokens)
                if plan[4] >= 0:
                    pending.append((plan, is_put))
        for plan, _ in pending:
            plan[2].abort()
        engine = value.cpu_cache_engine
        self.assertEqual(engine.mempool.num_used_blocks, engine.index.total_cached_blocks())
        self.assertEqual(engine.mamba_pool.num_used, engine.index.total_mamba_slots())
        queue = [engine.index.root_node]
        while queue:
            node = queue.pop()
            self.assertEqual(node.mamba_lock_ref, 0)
            self.assertEqual(node.lock_cnt, 0)
            queue.extend(node.children.values())
        engine.reset()
        self.assertEqual(engine.mempool.num_used_blocks, 0)
        self.assertEqual(engine.mamba_pool.num_used, 0)

    def test_direct_slot_bind_and_missing_slot_rejected(self):
        value = planner()
        plan = put(value, range(8))
        graph = plan[0]
        with self.assertRaises(ValueError):
            graph.set_gpu_blocks(ids(10, 11, 12, 13))
        graph.set_gpu_blocks(ids(10, 11, 12, 13), None, ids(17))
        state = next(op for op in graph._op_map.values() if op.pool_id == ENV["PoolId"].MAMBA)
        self.assertEqual(state.src_block_ids.tolist(), [17])
        plan[2].abort()


class MambaTaskIntegrationTests(unittest.TestCase):
    @staticmethod
    def task_engine(value):
        # Real task/planner methods, without starting runtime threads or DMA.
        engine = ENV["KVTaskEngine"].__new__(ENV["KVTaskEngine"])
        engine.cache_engine, engine.cache_config = value, value.cache_config
        engine.tasks, engine.graph_to_task = {}, {}
        engine.prefetch_tasks, engine.prefetch_jobs = {}, {}
        engine.task_id_counter, engine.task_id_lock = 1, threading.Lock()
        noop = lambda *args, **kwargs: None
        engine._update_tasks = noop
        engine._log_task_created = engine._log_task_terminal = noop
        engine.tracer = types.SimpleNamespace(trace_request=noop)
        return engine

    def test_state_only_put_retains_task_and_binds_raw_slot(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                value = planner()
                tokens = np.arange(4, dtype=np.int64)
                complete(value.put(0, tokens, None, tokens, 0))
                engine = self.task_engine(value)
                task_id, mask, needs_transfer = engine.put_match_batch([dict(
                    token_ids=tokens, compact_result=compact, mamba_aware=True,
                )])[0]
                count = mask.count if compact else int(np.count_nonzero(mask))
                self.assertEqual(count, 0)
                self.assertTrue(needs_transfer)
                task = engine.tasks[task_id]
                self.assertEqual(task.status, ENV["TaskStatus"].UNREADY)
                self.assertEqual(task.graph.num_ops, 1)
                state = next(iter(task.graph._op_map.values()))
                self.assertEqual(state.pool_id, ENV["PoolId"].MAMBA)
                engine.set_slot_mappings(
                    [task_id], [ids()], mamba_slot_mappings=[ids(7)])
                self.assertEqual(task.status, ENV["TaskStatus"].READY)
                self.assertEqual(state.src_block_ids.tolist(), [7])
                self.assertEqual(task.slot_mapping.size, 0)
                self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 1)
                engine._cancel_task(task_id)
                self.assertNotIn(task_id, engine.tasks)
                self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
                self.assertEqual(value.cpu_cache_engine.mempool.num_used_blocks, 2)
                node = value.cpu_cache_engine.match(seq(tokens)).last_node
                self.assertEqual(node.lock_cnt, 0)

    def test_get_count_only_hit_miss_and_cancel_releases_pins(self):
        value = planner()
        tokens = np.arange(4, dtype=np.int64)
        complete(put(value, tokens))
        engine = self.task_engine(value)
        task_id, count = engine.get_match(tokens, count_only=True, mamba_aware=True)
        self.assertIsInstance(count, int)
        self.assertEqual(count, 4)
        self.assertIn(task_id, engine.tasks)
        self.assertGreater(engine.tasks[task_id].graph.num_ops, 0)
        node = value.cpu_cache_engine.match(seq(tokens)).last_mamba_node
        self.assertEqual(node.mamba_lock_ref, 1)
        self.assertGreater(node.lock_cnt, 0)
        engine._cancel_task(task_id)
        self.assertEqual(node.mamba_lock_ref, 0)
        self.assertEqual(node.lock_cnt, 0)
        self.assertEqual(engine.get_match(
            np.arange(20, 24, dtype=np.int64), count_only=True, mamba_aware=True,
        ), (-1, 0))
        self.assertEqual(engine.tasks, {})
        self.assertEqual(engine.graph_to_task, {})

    def test_masked_put_reserves_only_selected_prefix_in_all_modes(self):
        for compact in (False, True):
            for mamba_aware in (False, True):
                with self.subTest(compact=compact, mamba_aware=mamba_aware):
                    value = planner()
                    engine = self.task_engine(value)
                    tokens = np.arange(4, dtype=np.int64)
                    selected = np.array([True, True, False, False])
                    task_id, mask, needs_transfer = engine.put_match_batch([dict(
                        token_ids=tokens, token_mask=selected,
                        compact_result=compact, mamba_aware=mamba_aware,
                    )])[0]
                    self.assertTrue(needs_transfer)
                    np.testing.assert_array_equal(
                        mask.to_mask() if compact else mask, selected)
                    task = engine.tasks[task_id]
                    self.assertEqual(task.slot_mapping.dtype, np.dtype(np.int64))
                    self.assertEqual(task.slot_mapping.shape, (2,))
                    state_ops = [op for op in task.graph._op_map.values()
                                 if op.pool_id == ENV["PoolId"].MAMBA]
                    self.assertEqual(len(state_ops), int(mamba_aware))
                    engine.set_slot_mappings(
                        [task_id], [ids(0, 1)],
                        mamba_slot_mappings=[ids(7)] if mamba_aware else None)
                    self.assertEqual(task.status, ENV["TaskStatus"].READY)
                    if mamba_aware:
                        self.assertEqual(state_ops[0].src_block_ids.tolist(), [7])
                    engine._cancel_task(task_id)
                    self.assertEqual(engine.tasks, {})
                    self.assertEqual(value.cpu_cache_engine.mempool.num_used_blocks, 0)
                    self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
                    self.assertTrue(value.cpu_cache_engine.index.is_empty())


class MambaLayerwisePPTests(unittest.TestCase):
    def setUp(self):
        ENV["GLOBAL_CONFIG_FROM_ENV"].enable_layerwise_transfer = True

    def tearDown(self):
        ENV["GLOBAL_CONFIG_FROM_ENV"].enable_layerwise_transfer = False

    def engine(self, staging=None, empty_mamba_stage=None):
        graph = ENV["TransferOpGraph"]()
        ops = []
        for pool, src, dst in (
            (ENV["PoolId"].FULL_KV, ids(3, 4), ids(-1, -1)),
            (ENV["PoolId"].MAMBA, ids(7), ids(-1)),
        ):
            op = ENV["TransferOp"](graph_id=graph.graph_id,
                transfer_type=ENV["TransferType"].H2D,
                src_block_ids=src, dst_block_ids=dst, pool_id=pool)
            graph.add_transfer_op(op)
            ops.append(op)
        if staging is not None:
            for op in ops:
                read = ENV["TransferOp"](graph_id=graph.graph_id,
                    transfer_type=staging, pool_id=op.pool_id,
                    src_block_ids=op.src_block_ids + 100,
                    dst_block_ids=op.src_block_ids.copy())
                graph.add_transfer_op(read)
                graph.add_dependency(op.op_id, read.op_id)
        released, submissions = [], []
        parent = ENV["KVTask"](
            task_id=1, task_type=ENV["TaskType"].GET,
            task_end_op_id=ops[-1].op_id, task_end_op_finished=False,
            status=ENV["TaskStatus"].READY, token_ids=np.arange(4),
            slot_mapping=ids(), token_mask=None, graph=graph,
            return_mask=np.ones(4, dtype=np.bool_),
            callback=lambda: released.append(True), op_callback_dict={})
        engine = ENV["KVTaskEngine"].__new__(ENV["KVTaskEngine"])
        engine.tasks, engine.graph_to_task = {1: parent}, {graph.graph_id: 1}
        engine.model_config = types.SimpleNamespace(pp_size=2, nnodes=1)
        engine.cache_config = types.SimpleNamespace(tokens_per_block=2,
            mamba=types.SimpleNamespace(has_pp_stage_layout=True,
                pp_stage_layer_groups=lambda rank: [] if rank == empty_mamba_stage else [1]))
        engine.cache_engine = types.SimpleNamespace(
            slot_mapping_to_block_ids=lambda mapping, tpb: mapping[::tpb] // tpb)
        engine.transfer_handles = [types.SimpleNamespace(submit_batch=submissions.extend)]
        engine.shutdown = lambda: None
        return engine, parent, submissions, released

    def test_stage_zero_layerwise_does_not_wait_for_stage_one_mapping(self):
        engine, parent, submissions, released = self.engine()
        first = engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        self.assertEqual(len(submissions), 1)
        op = next(iter(submissions[0]._op_map.values()))
        self.assertIsInstance(op, ENV["LayerwiseTransferOp"])
        self.assertEqual((op.target_pp_rank, op.counter_id), (0, 3))
        np.testing.assert_array_equal(op.dst_block_ids_h2d, ids(10, 11))
        np.testing.assert_array_equal(op.mamba_dst_block_ids_h2d, ids(20))
        engine.tasks[first].callback()
        self.assertEqual(parent._pp_stage_remaining, {1})
        self.assertEqual(released, [])
        second = engine.launch_pp_stage_load(1, 1, ids(40, 41, 42, 43), ids(31), True, 5)
        op = next(iter(submissions[1]._op_map.values()))
        self.assertEqual((op.target_pp_rank, op.counter_id), (1, 5))
        np.testing.assert_array_equal(op.dst_block_ids_h2d, ids(20, 21))
        np.testing.assert_array_equal(op.mamba_dst_block_ids_h2d, ids(31))
        engine.tasks[second].callback()
        self.assertEqual(released, [True])
        self.assertEqual(parent.status, ENV["TaskStatus"].COMPLETED)

    def test_no_mamba_stage_needs_no_state_slot(self):
        engine, _, submissions, _ = self.engine(empty_mamba_stage=1)
        engine.launch_pp_stage_load(1, 1, ids(40, 41, 42, 43), None, True, 2)
        op = next(iter(submissions[0]._op_map.values()))
        self.assertEqual(op.target_pp_rank, 1)
        self.assertEqual(op.mamba_src_block_ids_h2d.size, 0)
        self.assertEqual(op.mamba_dst_block_ids_h2d.size, 0)
        self.assertEqual(op.dst_block_ids_h2d.size, 2)

    def test_bad_mapping_fails_before_claiming_stage_or_staging_dma(self):
        engine, parent, submissions, released = self.engine(ENV["TransferType"].DISK2H)
        with self.assertRaises(ValueError):
            engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), None, True, 0)
        self.assertFalse(hasattr(parent, "_pp_stage_launched"))
        self.assertEqual(submissions, [])
        self.assertEqual(released, [])
        engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 0)
        self.assertEqual(len(submissions), 1)

    def test_ssd_staging_once_before_each_stage_layerwise(self):
        engine, parent, submissions, released = self.engine(ENV["TransferType"].DISK2H)
        first = engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        second = engine.launch_pp_stage_load(1, 1, ids(40, 41, 42, 43), ids(31), True, 5)
        self.assertEqual(len(submissions), 1)
        self.assertEqual({op.transfer_type for op in submissions[0]._op_map.values()},
                         {ENV["TransferType"].DISK2H})
        staging = engine.tasks[engine.graph_to_task[submissions[0].graph_id]]
        staging.callback()
        self.assertEqual(len(submissions), 3)
        self.assertEqual([next(iter(g._op_map.values())).target_pp_rank for g in submissions[1:]], [0, 1])
        engine.tasks[first].callback()
        self.assertEqual(released, [])
        engine.tasks[second].callback()
        self.assertEqual(released, [True])

    def test_staging_failure_never_submits_stage_dma(self):
        engine, parent, submissions, released = self.engine(ENV["TransferType"].DISK2H)
        child = engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        staging = engine.tasks[engine.graph_to_task[submissions[0].graph_id]]
        staging.transfer_failed = True
        staging.callback()
        self.assertEqual(len(submissions), 1)
        self.assertEqual(engine.tasks[child].status, ENV["TaskStatus"].FAILED)
        self.assertEqual(released, [])
        engine.cancel_pp_stage_load(1, 1)
        self.assertEqual(released, [True])

    def test_cancel_does_not_release_parent_before_launched_stage_drains(self):
        engine, parent, _, released = self.engine()
        child = engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        engine.cancel_pp_stage_load(1, 0)
        engine.cancel_pp_stage_load(1, 1)
        self.assertEqual(released, [])
        self.assertEqual(parent._pp_stage_inflight, {0})
        engine.tasks[child].callback()
        self.assertEqual(released, [True])
        self.assertEqual(parent.status, ENV["TaskStatus"].CANCELLED)

    def test_unknown_submit_keeps_pins_until_actual_completion(self):
        engine, parent, submissions, released = self.engine()
        def submit_then_raise(graphs):
            submissions.extend(graphs)
            raise RuntimeError("ACK lost after submission")
        engine.transfer_handles[0].submit_batch = submit_then_raise
        with self.assertRaisesRegex(RuntimeError, "ACK lost"):
            engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 3)
        engine.cancel_pp_stage_load(1, 0)
        engine.cancel_pp_stage_load(1, 1)
        self.assertEqual(released, [])
        child = engine.tasks[engine.graph_to_task[submissions[0].graph_id]]
        child.callback()
        self.assertEqual(released, [True])
        self.assertEqual(parent.status, ENV["TaskStatus"].FAILED)

    def test_remote_layerwise_rejected_before_mutating_parent(self):
        engine, parent, submissions, _ = self.engine(ENV["TransferType"].REMOTE2H)
        with self.assertRaisesRegex(ValueError, "remote"):
            engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20), True, 0)
        self.assertEqual(submissions, [])
        self.assertFalse(hasattr(parent, "_pp_stage_launched"))

    def test_nonlayerwise_stage_restore_keeps_original_path(self):
        engine, _, submissions, _ = self.engine()
        engine.launch_pp_stage_load(1, 0, ids(20, 21, 22, 23), ids(20))
        ops = list(submissions[0]._op_map.values())
        self.assertEqual(len(ops), 2)
        self.assertTrue(all(op.transfer_type == ENV["TransferType"].H2D for op in ops))
        self.assertTrue(all(op.target_pp_rank == 0 for op in ops))

    def test_layerwise_dispatch_targets_only_the_allocated_stage(self):
        _load("flexkv/transfer/completion.py", ENV, {"CompletionContract"})
        _load("flexkv/transfer/transfer_engine.py", ENV, {"TransferEngine"})
        ENV["register_op_to_buffer"] = lambda *args: None
        ENV["get_nvtx_range_color"] = lambda graph_id: 0
        engine = ENV["TransferEngine"].__new__(ENV["TransferEngine"])
        received = {0: [], 1: []}
        workers = {ENV["WorkerKey"](0, rank): types.SimpleNamespace(submit_transfer=received[rank].append)
                   for rank in received}
        engine._workers[ENV["PoolId"].FULL_KV] = {ENV["TransferType"].LAYERWISE: workers}
        engine.cache_config = types.SimpleNamespace(mamba=None)
        engine.pin_buffer = None
        engine._replica_op_id_counter = itertools.count(10000)
        engine._child_id_to_child, engine._child_to_parent_op_id = {}, {}
        engine.op_id_to_nvtx_range = {}
        op = ENV["LayerwiseTransferOp"](graph_id=1,
            src_block_ids_h2d=ids(3), dst_block_ids_h2d=ids(10),
            mamba_src_block_ids_h2d=ids(7), mamba_dst_block_ids_h2d=ids(20),
            target_pp_rank=0, counter_id=3)
        engine._assign_layerwise_op_to_workers(op)
        self.assertEqual(len(received[0]), 1)
        self.assertEqual(received[1], [])
        self.assertEqual(op.pending_count, 1)
        np.testing.assert_array_equal(received[0][0].mamba_dst_block_ids_h2d, ids(20))
        op.target_pp_rank = None
        with self.assertRaisesRegex(ValueError, "stage-local"):
            engine._assign_layerwise_op_to_workers(op)
        self.assertEqual(len(received[0]), 1)


def _quiet(test, engine):
    test.assertEqual(engine.mamba_pool.num_used, engine.index.total_mamba_slots())
    test.assertEqual(engine.mempool.num_used_blocks, engine.index.total_cached_blocks())
    queue = [engine.index.root_node]
    while queue:
        node = queue.pop()
        test.assertEqual(node.mamba_lock_ref, 0)
        test.assertEqual(node.lock_cnt, 0)
        queue.extend(node.children.values())


class MambaSparseCheckpointTests(unittest.TestCase):
    def test_policy_matrix_and_rejected_settings(self):
        decide = ENV["should_publish_mamba_checkpoint"]
        self.assertTrue(decide(
            "dense", False, end_blocks=4, full_hit_blocks=2, mamba_hit_blocks=0,
            boundary_children=1, split_boundary=False))
        self.assertTrue(decide(
            "sparse", None, end_blocks=4, full_hit_blocks=2, mamba_hit_blocks=0,
            boundary_children=1, split_boundary=False))
        self.assertTrue(decide(
            "sparse", True, end_blocks=4, full_hit_blocks=2, mamba_hit_blocks=0,
            boundary_children=1, split_boundary=False))
        self.assertFalse(decide(
            "sparse", False, end_blocks=4, full_hit_blocks=2, mamba_hit_blocks=0,
            boundary_children=0, split_boundary=False))
        self.assertFalse(decide(
            "sparse", False, end_blocks=4, full_hit_blocks=4, mamba_hit_blocks=0,
            boundary_children=1, split_boundary=False))
        self.assertTrue(decide(
            "sparse", False, end_blocks=4, full_hit_blocks=4, mamba_hit_blocks=0,
            boundary_children=2, split_boundary=False))
        self.assertTrue(decide(
            "sparse", False, end_blocks=4, full_hit_blocks=4, mamba_hit_blocks=0,
            boundary_children=None, split_boundary=True))
        self.assertFalse(decide(
            "sparse", False, end_blocks=4, full_hit_blocks=4, mamba_hit_blocks=4,
            boundary_children=2, split_boundary=True))
        settings = ENV["mamba_checkpoint_settings"]
        self.assertEqual(settings(types.SimpleNamespace(
            mamba=types.SimpleNamespace(checkpoint_policy="sparse"))), ("sparse", 1))
        self.assertEqual(settings(types.SimpleNamespace(
            mamba=types.SimpleNamespace(checkpoint_policy="dense"))), ("dense", -1))
        self.assertEqual(settings(types.SimpleNamespace(
            mamba=types.SimpleNamespace(
                checkpoint_policy="sparse", max_states_per_path=-1))), ("sparse", -1))
        for bad in (
            types.SimpleNamespace(checkpoint_policy="weekly"),
            types.SimpleNamespace(checkpoint_policy="sparse", max_states_per_path=0),
            types.SimpleNamespace(checkpoint_policy="dense", max_states_per_path=True),
        ):
            with self.assertRaises(ValueError):
                settings(types.SimpleNamespace(mamba=bad))

    def test_dense_unfinished_put_still_publishes(self):
        value = planner()
        plan = put(value, range(4), request_finished=False)
        self.assertEqual(len(mamba_ops(plan[0])), 1)
        complete(plan)
        engine = value.cpu_cache_engine
        self.assertEqual(engine.match(seq(range(4))).mamba_hit_blocks, 2)
        _quiet(self, engine)

    def test_continuation_keeps_only_the_request_end(self):
        value = planner(policy="sparse", cap=1)
        engine = value.cpu_cache_engine
        for length, finished in ((4, False), (8, False), (12, True)):
            plan = put(value, range(length), request_finished=finished)
            self.assertEqual(len(mamba_ops(plan[0])), int(finished))
            complete(plan)
            self.assertEqual(engine.match(seq(range(length))).num_matched_blocks,
                             length // TPB)
        final = engine.match(seq(range(12)))
        self.assertEqual(final.mamba_hit_blocks, 6)
        self.assertEqual(engine.index.total_mamba_slots(), 1)
        self.assertEqual(engine.match(seq(range(4))).mamba_hit_blocks, 0)
        self.assertEqual(engine.match(seq(range(4))).num_matched_blocks, 2)
        # Five blocks stop inside the tail node, so its checkpoint stays hidden.
        interior = engine.match(seq(range(10)))
        self.assertEqual(interior.num_matched_blocks, 5)
        self.assertEqual(interior.mamba_hit_blocks, 0)
        _quiet(self, engine)

    def test_repeated_unfinished_leaf_does_not_publish(self):
        value = planner(policy="sparse")
        complete(put(value, range(4), request_finished=False))
        plan = put(value, range(4), request_finished=False)
        self.assertEqual(plan[0].num_ops, 0)
        self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
        _quiet(self, value.cpu_cache_engine)

    def test_split_boundary_and_fork_are_published(self):
        value = planner(policy="sparse", cap=1)
        engine = value.cpu_cache_engine
        complete(put(value, range(8)))
        plan = put(value, range(4), request_finished=False)
        self.assertEqual(len(mamba_ops(plan[0])), 1)
        complete(plan)
        prefix = engine.match(seq(range(4)))
        self.assertEqual(prefix.mamba_hit_blocks, 2)
        self.assertEqual(prefix.last_mamba_node.num_children(), 1)
        # The original tail checkpoint survives the split on the suffix.
        self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 4)
        sibling = list(range(4)) + [100, 101, 102, 103]
        complete(put(value, sibling))
        fork = engine.match(seq(range(4))).last_mamba_node
        self.assertEqual(fork.num_children(), 2)
        self.assertTrue(fork.has_mamba())
        self.assertEqual(engine.match(seq(sibling)).mamba_hit_blocks, 4)
        # A later unfinished store that lands on the fork reuses it.
        again = put(value, range(4), request_finished=False)
        self.assertEqual(again[0].num_ops, 0)
        again[2]()
        self.assertTrue(fork.has_mamba())
        self.assertGreaterEqual(engine.index.total_mamba_slots(), 2)
        _quiet(self, engine)

    def test_path_cap_drops_linear_ancestors_and_keeps_pins(self):
        value = planner(policy="sparse", cap=1)
        engine = value.cpu_cache_engine
        complete(put(value, range(4)))
        first = engine.match(seq(range(4))).last_mamba_node
        first.inc_mamba_lock_ref()
        complete(put(value, range(8)))
        self.assertTrue(first.has_mamba())
        self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 4)
        first.dec_mamba_lock_ref()
        complete(put(value, range(12)))
        self.assertFalse(first.has_mamba())
        self.assertFalse(first.mamba_tombstone)
        self.assertEqual(engine.match(seq(range(12))).mamba_hit_blocks, 6)
        self.assertEqual(engine.match(seq(range(8))).num_matched_blocks, 4)
        self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 0)
        self.assertEqual(engine.index.total_mamba_slots(), 1)
        _quiet(self, engine)

    def test_explicit_unlimited_cap_keeps_the_linear_chain(self):
        value = planner(policy="sparse", cap=-1)
        engine = value.cpu_cache_engine
        complete(put(value, range(4)))
        complete(put(value, range(8)))
        self.assertEqual(engine.match(seq(range(4))).mamba_hit_blocks, 2)
        self.assertEqual(engine.match(seq(range(8))).mamba_hit_blocks, 4)
        self.assertEqual(engine.index.total_mamba_slots(), 2)
        _quiet(self, engine)

    def test_evict_leaf_keeps_anchored_full_prefix(self):
        value = planner(policy="sparse", cap=1)
        engine = value.cpu_cache_engine
        complete(put(value, range(4), request_finished=False))
        prefix = engine.match(seq(range(4))).last_node
        self.assertFalse(prefix.has_mamba())
        self.assertFalse(prefix.mamba_tombstone)
        complete(put(value, range(8)))
        freed_blocks, freed = engine.index.evict_mamba(1)
        self.assertEqual(freed, 1)
        self.assertEqual(set(freed_blocks.tolist()), {2, 3})
        self.assertEqual(engine.index.total_cached_blocks(), 2)
        self.assertIs(engine.match(seq(range(4))).last_node, prefix)
        self.assertEqual(engine.match(seq(range(4))).num_matched_blocks, 2)
        self.assertEqual(engine.match(seq(range(4))).mamba_hit_blocks, 0)
        engine.mempool.recycle_blocks(freed_blocks)
        engine._drain_unmounted_mamba_slots()
        _quiet(self, engine)

    def test_split_and_merge_preserve_checkpoint_and_full_anchor(self):
        tree = ENV["RadixTreeIndex"](TPB)
        node = tree.insert(seq(range(8)), ids(0, 1, 2, 3))
        tree.set_mamba(node, 5)
        prefix = tree.split_node(node, 2)
        self.assertFalse(prefix.has_mamba())
        self.assertTrue(prefix.mamba_tombstone)
        self.assertEqual(node.mamba_host_slot, 5)
        self.assertTrue(node.has_mamba())
        anchored = tree.insert(seq(range(20, 28)), ids(6, 7, 8, 9))
        anchored.mamba_tombstone = False
        anchor_prefix = tree.split_node(anchored, 2)
        self.assertFalse(anchor_prefix.mamba_tombstone)
        self.assertFalse(anchored.mamba_tombstone)
        self.assertFalse(anchor_prefix.has_mamba())
        tree.merge_child(anchor_prefix)
        self.assertFalse(anchor_prefix.mamba_tombstone)
        self.assertFalse(anchor_prefix.has_mamba())
        self.assertEqual(anchor_prefix.num_children(), 0)

    def test_direct_prune_skips_forks_leaves_and_pins(self):
        tree = ENV["RadixTreeIndex"](TPB)
        first = tree.insert(seq(range(4)), ids(0, 1))
        second = tree.insert(seq(range(8)), ids(2, 3))
        third = tree.insert(seq(range(12)), ids(4, 5))
        tree.set_mamba(first, 0)
        tree.set_mamba(second, 1)
        tree.set_mamba(third, 2)
        second.inc_mamba_lock_ref()
        self.assertEqual(tree.prune_mamba_path(third, 1), 1)
        self.assertFalse(first.has_mamba())
        self.assertFalse(first.mamba_tombstone)
        self.assertTrue(second.has_mamba())
        self.assertTrue(third.has_mamba())
        second.dec_mamba_lock_ref()
        self.assertEqual(tree.prune_mamba_path(third, 1), 1)
        self.assertFalse(second.has_mamba())
        self.assertEqual(tree.drain_freed_mamba_slots(), [0, 1])
        # A fork is not a linear continuation, so the cap leaves it mounted.
        fork = tree.match_prefix(seq(range(4))).last_node
        other = tree.insert(seq(list(range(4)) + [9, 9, 9, 9]), ids(6, 7))
        tree.set_mamba(fork, 3)
        tree.set_mamba(other, 4)
        self.assertEqual(fork.num_children(), 2)
        self.assertEqual(tree.prune_mamba_path(other, 1), 0)
        self.assertTrue(fork.has_mamba())
        self.assertTrue(other.has_mamba())

    def test_batch_forwards_request_finished(self):
        tokens = np.arange(4, dtype=np.int64)
        for policy, finished, expect_state in (
            ("dense", False, 1),
            ("sparse", False, 0),
            ("sparse", True, 1),
        ):
            with self.subTest(policy=policy, finished=finished):
                value = planner(policy=policy, cap=1)
                engine = MambaTaskIntegrationTests.task_engine(value)
                task_id, _mask, needs = engine.put_match_batch([dict(
                    token_ids=tokens, mamba_aware=True,
                    mamba_request_finished=finished,
                )])[0]
                self.assertTrue(needs)
                self.assertEqual(len(mamba_ops(engine.tasks[task_id].graph)), expect_state)
                engine._cancel_task(task_id)
                self.assertEqual(value.cpu_cache_engine.mamba_pool.num_used, 0)
                self.assertTrue(value.cpu_cache_engine.index.is_empty())


if __name__ == "__main__":
    unittest.main()
