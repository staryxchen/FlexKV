"""The cached layerwise request plan, driven through the worker method itself.

``_compiled_requests`` builds the ``RegionRequest`` list once per ``has_swa``
shape and keeps it; ``_layerwise_transfer_impl`` then rebinds only the two
block-id tensors before each submit.  That trade has exactly two ways to be
wrong, and neither raises:

* **a stale binding** -- if a rebind did not take (pybind11 moving out of the
  vector, an aliased tensor, a plan shared between shapes), the next transfer
  copies the *previous* op's blocks into the current op's destination.  Bytes
  land, the transfer reports success, and the consumer reads another request's
  KV.
* **the wrong pool's id tensor** -- SWA and full KV draw block ids from
  different slot-id spaces, so a request that reads the main tensor for an SWA
  region indexes the SWA pool with a main-pool slot id.

So the first test runs real H2D through ``_layerwise_transfer_impl`` twice,
with *different* block ids the second time, and compares bytes for both rounds
after both have run.  ``tests/test_layerwise_multi_group_swa.py`` covers the
same geometry but builds its requests itself, which is what left this method
uncovered: the 9846-case suite never called it once.

The remaining two are the plan's other two silent modes: a layer nobody posts
(the consumer waits on its fd forever) and an SWA op at a worker with no SWA
pool (valid main-pool integers, wrong slot space).

The SWA arm is the one e2e cannot reach -- Qwen3-8B has no SWA pool, and the
models that do need TP=8.

Run:
    pytest tests/test_layerwise_request_reuse.py -v
"""

from __future__ import annotations

from typing import Dict, Tuple

import pytest
import torch

from flexkv.common.config import LayerGroupSpec
from flexkv.common.pool import PoolId
from flexkv.transfer.completion import CompletionContract
from flexkv.transfer.region_batch import rank_share_mode, region_batch_available
from flexkv.transfer.workers.gpu_cpu import GPUCPUTransferWorker, _Pool

from test_layerwise_multi_group_swa import (
    MAIN_HEAD_SIZE,
    TOKENS_PER_BLOCK,
    MultiGroupFixture,
    _seed_main_cpu_layer,
    _seed_swa_cpu_layer,
    build_fixture,
)

requires_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and region_batch_available()),
    reason="CUDA + RegionBatchGroup required",
)

NUM_LAYERS = 4
# Two (cpu_src, gpu_dst) pairs per pool. The second transfer must land the
# second pair's bytes; reusing the first pair would hide a stale binding.
MAIN_BLOCKS = [(2, 5), (1, 4)]
SWA_BLOCKS = [(3, 6), (0, 7)]


def _worker(fx: MultiGroupFixture, *, with_swa_pool: bool) -> GPUCPUTransferWorker:
    """A worker holding only what the two methods under test read.

    ``object.__new__`` because a real one imports CUDA IPC handles from a live
    producer process; every field below is either the fixture's own geometry or
    a transfer knob, and the region indices are laid out the way
    ``_build_region_batch`` lays them out -- full KV's regions first, then
    SWA's -- because those integers are what cpp addresses.
    """
    w = object.__new__(GPUCPUTransferWorker)
    w.worker_id = 0
    w.num_layers = fx.layer_groups[0].num_layers
    w._num_original_layers = fx.num_original_layers
    w.region_batch = fx.group
    w.transfer_num_cta_h2d = 4
    w.use_ce_transfer_h2d = True
    w._rank_share_mode = rank_share_mode("sharded")
    w._completion = CompletionContract.PER_LAYER
    w._layerwise_pipeline = False
    w._layerwise_completion_timeout_s = 120.0
    w._request_cache = {}
    w._mamba_layer_contiguous_slots = False
    w._mamba_batched_layer_kernel = False
    w._mamba_index_off_copy_stream = False
    w._mamba_layout = None

    num_groups = len(fx.layer_groups)
    w._pools = {
        PoolId.FULL_KV: _Pool(
            pool_id=PoolId.FULL_KV,
            name="full_kv",
            regions=[object() for _ in range(num_groups)],
            region_indices=list(range(num_groups)),
            layer_members=[list(m) for m in fx.strides["layer_members"]],
            bytes_per_block=1024,
        ),
    }
    if with_swa_pool:
        w._pools[PoolId.SWA] = _Pool(
            pool_id=PoolId.SWA,
            name="swa",
            regions=[object()],
            region_indices=[num_groups],
            # SWA numbers its layers the model's way: one per original layer.
            layer_members=[[(0, layer)] for layer in range(fx.num_original_layers)],
            bytes_per_block=256,
        )
    w._layer_milestones = w._build_layer_milestones()
    return w


def _ids(*values: int) -> torch.Tensor:
    return torch.tensor(list(values), dtype=torch.int64)


def _seed_main(fx: MultiGroupFixture, cpu_block: int) -> Dict[Tuple[int, int, int], torch.Tensor]:
    member_map = fx.strides["layer_member_map"]
    expected: Dict[Tuple[int, int, int], torch.Tensor] = {}
    for orig in range(fx.num_original_layers):
        for gi, local_id in member_map.members_of(orig):
            expected[(orig, gi, local_id)] = _seed_main_cpu_layer(
                fx.cpu_blocks, cpu_block, orig, gi, local_id,
                fx.strides, fx.layer_groups, TOKENS_PER_BLOCK,
            )
    return expected


def _assert_main(fx: MultiGroupFixture, gpu_block: int,
                 expected: Dict[Tuple[int, int, int], torch.Tensor]) -> None:
    for (orig, gi, local_id), exp in expected.items():
        actual = fx.gpu_tensors_per_group[gi][local_id][gpu_block].cpu()
        assert torch.equal(actual, exp), (
            f"main group={gi} orig={orig} local={local_id} gpu_block={gpu_block}")


def _assert_swa(fx: MultiGroupFixture, gpu_block: int,
                expected: Dict[int, torch.Tensor]) -> None:
    assert fx.swa_gpu_tensors is not None
    for orig, exp in expected.items():
        actual = fx.swa_gpu_tensors[orig][gpu_block].cpu()
        assert torch.equal(actual, exp), f"SWA orig={orig} gpu_block={gpu_block}"


def _fixture() -> MultiGroupFixture:
    """DSv4's shape in miniature: a main group plus an indexer that skips
    layer 0, so ``has_swa=False`` really does leave a layer empty."""
    main = LayerGroupSpec(
        num_layers=NUM_LAYERS, num_kv_heads=1, head_size=MAIN_HEAD_SIZE,
        layer_indices=list(range(NUM_LAYERS)), dtype=torch.uint8,
    )
    return build_fixture([main], NUM_LAYERS, has_swa=True)


@requires_cuda
class TestLayerwiseRequestReuse:
    def test_second_transfer_rebinds_both_pools(self) -> None:
        """The stale-binding failure: run twice, second op's blocks must win.

        If the cached plan kept the first call's tensors, this passes its
        *source* check and fails here -- the second destination would hold the
        first source's bytes, which is one request reading another's KV.
        """
        fx = _fixture()
        w = _worker(fx, with_swa_pool=True)

        seen = []
        for (cpu_main, gpu_main), (cpu_swa, gpu_swa) in zip(MAIN_BLOCKS, SWA_BLOCKS):
            exp_main = _seed_main(fx, cpu_main)
            exp_swa = {
                # Salt per round so the two rounds' SWA bytes differ even
                # where the block ids happen not to.
                orig: _seed_swa_cpu_layer(
                    fx.swa_cpu, cpu_swa, orig, salt=0xB2 + len(seen))
                for orig in range(NUM_LAYERS)
            }
            w._layerwise_transfer_impl(
                _ids(cpu_main), _ids(gpu_main), _ids(cpu_swa), _ids(gpu_swa), 0)
            torch.cuda.synchronize()
            seen.append(((gpu_main, exp_main), (gpu_swa, exp_swa)))

        # Both rounds, checked after both ran: the first round's destination
        # must still hold the first round's bytes too, or the plan is aliasing
        # the destinations rather than rebinding them.
        for (gpu_main, exp_main), (gpu_swa, exp_swa) in seen:
            _assert_main(fx, gpu_main, exp_main)
            _assert_swa(fx, gpu_swa, exp_swa)

        # One plan built, reused the second time.
        assert list(w._request_cache) == [frozenset((PoolId.FULL_KV, PoolId.SWA))]

    def test_swa_only_layers_are_empty_without_swa(self) -> None:
        """A layer whose only state is SWA is empty in the no-SWA plan.

        The consumer waits on every layer's fd regardless of whether this op
        carries state for it, so such a layer has to be posted up front, and
        it is per *shape*: the same worker leaves layer 0 uncovered only when
        the op has no SWA blocks. Getting this wrong hangs the consumer on a
        fd that is never posted, which e2e surfaces as an undiagnosable
        timeout rather than a failure that names a layer.
        """
        main = LayerGroupSpec(
            num_layers=NUM_LAYERS - 1, num_kv_heads=1, head_size=MAIN_HEAD_SIZE,
            layer_indices=list(range(1, NUM_LAYERS)), dtype=torch.uint8,
        )
        fx = build_fixture([main], NUM_LAYERS, has_swa=True)
        w = _worker(fx, with_swa_pool=True)

        assert w._compiled_requests(True).empty_layers == []
        assert w._compiled_requests(False).empty_layers == [0]

    def test_swa_op_at_a_worker_without_an_swa_pool_raises(self) -> None:
        """The dangerous fall-through: SWA slot ids against full-KV regions.

        Nothing downstream can catch it -- the ids are valid integers in the
        main pool's space -- so it has to be refused here.
        """
        fx = _fixture()
        w = _worker(fx, with_swa_pool=False)
        with pytest.raises(RuntimeError, match="no SWA pool registered"):
            w._layerwise_transfer_impl(_ids(2), _ids(5), _ids(3), _ids(6), 0)


def _cpu_layerwise_worker():
    """Run production methods with CPU fakes, without importing the extension.

    Keeping the harness self-contained also permits AST-only execution on a
    developer machine without torch/pytest; it is not a second implementation
    of either the request planner or the worker's submit path.
    """
    import ast
    import copy
    import time
    from collections import namedtuple
    from enum import IntEnum
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    root = Path(__file__).resolve().parents[1]
    pool_source = ast.parse((root / "flexkv/common/pool.py").read_text())
    pool_class = next(n for n in pool_source.body
                      if isinstance(n, ast.ClassDef) and n.name == "PoolId")
    namespace = {"IntEnum": IntEnum}
    exec(compile(ast.Module(body=[pool_class], type_ignores=[]),
                 "pool.py", "exec"), namespace)
    pools = namespace["PoolId"]

    class Ids:
        def __init__(self, values=()):
            self.values = list(values)
            self.pinned = False

        def numel(self):
            return len(self.values)

        def __len__(self):
            return len(self.values)

        def to(self, **kwargs):
            return self

        def pin_memory(self):
            self.pinned = True
            return self

    class Batch:
        num_regions = 3
        fail_submit = False
        fail_drain = False
        done = True

        def __init__(self):
            self.calls = []
            self.closed = []
            self.drains = 0

        def submit_layerwise_async(self, requests, empty, counter):
            # pybind/C++ copy RegionRequests; rebinding a Python cache entry
            # must not rebind an earlier submission's tensor handles.
            self.calls.append(([copy.copy(r) for r in requests], list(empty), counter))
            if self.fail_submit:
                raise RuntimeError("partial launch")
            return len(self.calls)

        def submit_layerwise(self, requests, empty, counter):
            self.calls.append(([copy.copy(r) for r in requests], list(empty), counter))

        def wait_layer_completion(self, timeout):
            return True, ""

        def poll_layer_completion(self, token):
            return self.done, self.done, ""

        def wait_all_streams(self):
            self.drains += 1
            if self.fail_drain:
                raise RuntimeError("DMA still active")

        def close_completion(self, token):
            self.closed.append(token)

    def make_requests(num_regions, gpu, cpu, h2d, **kwargs):
        return [SimpleNamespace(region_index=kwargs["region_indices"][0],
                                gpu_block_id_tensor=gpu, cpu_block_id_tensor=cpu,
                                layer_id=kwargs["layer_id"])]

    methods = {
        "_compiled_requests", "_layerwise_transfer_impl", "_launch_layerwise",
        "_submit_layerwise_group", "_submit_layerwise_single", "_reap_layerwise",
        "_drain_layerwise_failure", "drain_deferred_completions",
        "_report_layerwise_results", "_report_layerwise_result",
    }
    worker_source = ast.parse((root / "flexkv/transfer/workers/gpu_cpu.py").read_text())
    worker_class = next(n for n in worker_source.body
                        if isinstance(n, ast.ClassDef) and n.name == "GPUCPUTransferWorker")
    worker_class.bases = []
    worker_class.body = [n for n in worker_class.body
                         if isinstance(n, ast.FunctionDef) and n.name in methods]
    quiet = lambda *args, **kwargs: None
    deferred = object()
    namespace.update({
        "torch": SimpleNamespace(from_numpy=Ids, int64="int64"),
        "np": np, "time": time, "_EMPTY_BLOCK_IDS": Ids(),
        "LayerwiseRequests": namedtuple("LayerwiseRequests", "requests pool_of empty_layers"),
        "make_requests": make_requests, "DEFERRED_COMPLETION": deferred,
        "flexkv_logger": SimpleNamespace(info=quiet, error=quiet, warning=quiet),
    })
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), worker_class], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "gpu_cpu.py", "exec"), namespace)
    w = namespace["GPUCPUTransferWorker"]()
    w.worker_id = 0
    w.num_layers = 2  # First Full-KV group is smaller than the original stage.
    w._num_original_layers = 4
    w.region_batch = Batch()
    w._pools = {p: SimpleNamespace(bytes_per_block=128 if p == pools.FULL_KV else 32)
                for p in pools}
    w._layer_milestones = [
        [(pools.FULL_KV, 0, 0)], [(pools.MAMBA, 2, 0)],
        [(pools.FULL_KV, 0, 1), (pools.SWA, 1, 0)], [(pools.MAMBA, 2, 1)],
    ]
    w._request_cache = {}
    w.transfer_num_cta_h2d = 4
    w.use_ce_transfer_h2d = True
    w._rank_share_mode = None
    w._completion = SimpleNamespace(layer_granularity=lambda value: value)
    w._layerwise_pipeline = True
    w._layerwise_completion_timeout_s = 60.0
    w._layerwise_max_inflight = 4
    w._layerwise_inflight = []
    w.results = []
    w.finished_ops_queue = SimpleNamespace(put=w.results.append)
    w.stats = []
    w._log_transfer_performance = lambda op, size, start, end: w.stats.append(size)
    w._mamba_layer_contiguous_slots = False
    w._mamba_batched_layer_kernel = False
    w._mamba_index_off_copy_stream = False
    w._mamba_layout = None

    def op(op_id=1, *, mamba=True, swa=False):
        result = SimpleNamespace(
            transfer_op_id=op_id, counter_id=0, layer_id=0, layer_granularity=-1,
            src_block_ids_h2d=np.array([op_id], dtype=np.int64),
            dst_block_ids_h2d=np.array([op_id + 10], dtype=np.int64),
            swa_src_block_ids_h2d=np.array([op_id + 20] if swa else [], dtype=np.int64),
            swa_dst_block_ids_h2d=np.array([op_id + 30] if swa else [], dtype=np.int64),
        )
        if mamba:
            result.mamba_src_block_ids_h2d = np.array([op_id + 40], dtype=np.int64)
            result.mamba_dst_block_ids_h2d = np.array([op_id + 50], dtype=np.int64)
        return result

    return SimpleNamespace(worker=w, ids=Ids, pools=pools, op=op, deferred=deferred)


def test_cpu_mamba_registration_accepts_layerwise_but_not_swa():
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    fx = _cpu_layerwise_worker()
    w = fx.worker
    source = Path(__file__).resolve().parents[1] / "flexkv/transfer/workers/gpu_cpu.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "GPUCPUTransferWorker")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name == "__init__")
    branch = next(n for n in init.body if isinstance(n, ast.If)
                  and ast.unparse(n.test) == "mamba_cpu_blocks is not None")
    calls = []
    w._register_host_tensor = lambda tensor, name: calls.append(name)

    class _PoolDouble(SimpleNamespace):
        def __getitem__(self, key):
            return getattr(self, key)

    w._init_tp_multi_group = lambda *args, **kwargs: _PoolDouble(**kwargs)
    namespace = {
        "self": w, "completion": SimpleNamespace(needs_eventfd=True),
        "swa_cpu_blocks": None, "mamba_cpu_blocks": object(),
        "mamba_cpu_kv_layout": object(), "mamba_layer_groups": [object()],
        "mamba_gpu_blocks_per_group": [[object()]],
        "mamba_gpu_layouts_per_group": [[object()]],
        "mamba_stage_host_regions": None, "PoolId": fx.pools,
        "materialize_worker_tensor": lambda tensor: tensor,
        "torch": SimpleNamespace(uint8="uint8"),
    }
    code = compile(ast.Module(body=[branch], type_ignores=[]), str(source), "exec")
    exec(code, namespace)
    assert calls == ["tp_mamba_cpu_pool"]
    registered = w._pools[fx.pools.MAMBA]
    assert registered.pool_id == fx.pools.MAMBA
    assert registered.mamba_fused_only is False
    namespace["swa_cpu_blocks"] = object()
    try:
        exec(code, namespace)
    except ValueError as exc:
        assert "without SWA" in str(exc)
    else:
        raise AssertionError("Mamba/SWA registration restriction was removed")


def test_cpu_active_pool_cache_and_empty_stage_layers():
    fx = _cpu_layerwise_worker()
    w, p = fx.worker, fx.pools
    full_mamba = frozenset((p.FULL_KV, p.MAMBA))
    plan = w._compiled_requests(full_mamba)
    assert plan.pool_of == [p.FULL_KV, p.MAMBA, p.FULL_KV, p.MAMBA]
    assert plan.empty_layers == []
    assert w._compiled_requests(full_mamba) is plan
    assert w._compiled_requests(False).empty_layers == [1, 3]
    assert w._compiled_requests(True).pool_of == [p.FULL_KV, p.FULL_KV, p.SWA]
    assert w._compiled_requests(frozenset((p.MAMBA,))).empty_layers == [0, 2]
    w._layerwise_transfer_impl(fx.ids(), fx.ids(), None, None, 0)
    assert w.region_batch.calls[-1][:2] == ([], [0, 1, 2, 3])
    # No-Mamba PP stage: the engine clears ids, but all stage layers signal.
    w._layerwise_transfer_impl(fx.ids([2]), fx.ids([3]), None, None, 1)
    assert w.region_batch.calls[-1][1] == [1, 3]
    assert [r.milestone_layer for r in w.region_batch.calls[-1][0]] == [0, 2]


def test_cpu_pipelined_mamba_rebind_preserves_inflight_ids():
    fx = _cpu_layerwise_worker()
    w = fx.worker
    w.region_batch.done = False
    first = fx.op(1)
    assert w._launch_layerwise(first) is fx.deferred
    assert w._launch_layerwise(fx.op(2)) is fx.deferred
    assert len(w._layerwise_inflight) == 2
    first_requests = w.region_batch.calls[0][0]
    second_requests = w.region_batch.calls[1][0]
    assert first_requests[1].cpu_block_id_tensor.values == [41]
    assert first_requests[1].gpu_block_id_tensor.values == [51]
    assert second_requests[1].cpu_block_id_tensor.values == [42]
    assert first_requests[0].cpu_block_id_tensor.values == [1]
    keepalive = w._layerwise_inflight[0][3]
    assert keepalive[4] is first_requests[1].cpu_block_id_tensor
    assert keepalive[5] is first_requests[1].gpu_block_id_tensor
    assert keepalive[4].pinned and keepalive[5].pinned
    assert w.stats == [160, 160]
    assert len(w._request_cache) == 1


def test_cpu_swa_legacy_op_and_mamba_only_window():
    fx = _cpu_layerwise_worker()
    w = fx.worker
    assert w._launch_layerwise(fx.op(mamba=False, swa=True)) is fx.deferred
    requests, empty, _ = w.region_batch.calls[-1]
    assert requests[-1].cpu_block_id_tensor.values == [21]
    assert requests[-1].gpu_block_id_tensor.values == [31]
    assert empty == [1, 3]
    w._layerwise_transfer_impl(fx.ids(), fx.ids(), None, None, 2, 1, 2,
                              mamba_cpu_block_ids=fx.ids([70]),
                              mamba_gpu_block_ids=fx.ids([80]))
    requests, empty, _ = w.region_batch.calls[-1]
    assert [r.milestone_layer for r in requests] == [1]
    assert empty == [2]
    assert requests[0].cpu_block_id_tensor.values == [70]


def test_cpu_mamba_ids_require_registered_pool_and_matching_counts():
    fx = _cpu_layerwise_worker()
    w = fx.worker
    del w._pools[fx.pools.MAMBA]
    for gpu_ids, expected in (([5], "no MAMBA pool registered"),
                              ([], "count mismatch")):
        try:
            w._layerwise_transfer_impl(fx.ids(), fx.ids(), None, None, 0,
                                      mamba_cpu_block_ids=fx.ids([4]),
                                      mamba_gpu_block_ids=fx.ids(gpu_ids))
        except (RuntimeError, ValueError) as exc:
            assert expected in str(exc)
        else:
            raise AssertionError("invalid Mamba ids were accepted")
    assert w.region_batch.calls == []


def test_cpu_merged_mamba_pins_ids_counts_signals_and_statistics():
    fx = _cpu_layerwise_worker()
    w = fx.worker
    w._submit_layerwise_group([fx.op(1), fx.op(2)])
    requests, empty, _ = w.region_batch.calls[0]
    assert empty == []
    assert requests[0].cpu_block_id_tensor.values == [1, 2]
    assert requests[1].cpu_block_id_tensor.values == [41, 42]
    assert requests[1].gpu_block_id_tensor.values == [51, 52]
    assert w.region_batch.calls[1][:2] == ([], [0, 1, 2, 3])
    assert w._layerwise_inflight[0][1] == (1, 2)
    assert w._layerwise_inflight[0][3][4] is requests[1].cpu_block_id_tensor
    assert w.stats == [160, 160]
    w._reap_layerwise(block=False)
    assert w.results == [(1, True, None), (2, True, None)]


def test_cpu_merged_legacy_swa_and_blocking_mamba_paths():
    fx = _cpu_layerwise_worker()
    w = fx.worker
    w._submit_layerwise_group([fx.op(1, mamba=False, swa=True),
                               fx.op(2, mamba=False, swa=True)])
    requests, empty, _ = w.region_batch.calls[0]
    assert requests[-1].cpu_block_id_tensor.values == [21, 22]
    assert requests[-1].gpu_block_id_tensor.values == [31, 32]
    assert empty == [1, 3]
    assert w.stats == [160, 160]
    assert w._layerwise_inflight[0][3][4:] == (None, None)
    fx = _cpu_layerwise_worker()
    w = fx.worker
    w._layerwise_pipeline = False
    assert w._launch_layerwise(fx.op()) is True
    assert w.region_batch.calls[0][0][1].cpu_block_id_tensor.values == [41]
    assert w._layerwise_inflight == []


def test_cpu_mixed_mamba_presence_falls_back_without_cross_pool_merge():
    fx = _cpu_layerwise_worker()
    w = fx.worker
    fallback = []
    w._submit_layerwise_single = fallback.append
    ops = [fx.op(1), fx.op(2, mamba=False)]
    w._submit_layerwise_group(ops)
    assert fallback == ops
    assert w.region_batch.calls == []


def test_cpu_merged_window_posts_only_requested_stage_layers():
    fx = _cpu_layerwise_worker()
    w = fx.worker
    ops = [fx.op(1), fx.op(2)]
    for op in ops:
        op.layer_id, op.layer_granularity = 1, 2
    w._submit_layerwise_group(ops)
    assert [r.milestone_layer for r in w.region_batch.calls[0][0]] == [1, 2]
    assert w.region_batch.calls[1][:2] == ([], [1, 2])


def test_cpu_timeout_retains_all_pool_ids_until_dma_drains():
    fx = _cpu_layerwise_worker()
    w = fx.worker
    w.region_batch.done = False
    w.region_batch.fail_drain = True
    w._launch_layerwise(fx.op())
    token, op_id, _, ids = w._layerwise_inflight[0]
    w._layerwise_inflight[0] = (token, op_id, 0.0, ids)
    w._reap_layerwise(block=False)
    assert w.results == [] and w.region_batch.closed == []
    assert w._layerwise_inflight[0][3] is ids
    w._layerwise_completion_timeout_s = 0.0
    w.drain_deferred_completions()
    assert w.results == [] and w._layerwise_inflight[0][3] is ids
    w.region_batch.fail_drain = False
    w.drain_deferred_completions()
    assert w.results == [(1, False, None)]
    assert w._layerwise_inflight == []
    assert w.region_batch.closed == [token]


def test_cpu_partial_submit_failure_retains_mamba_ids_single_and_merged():
    for merged in (False, True):
        fx = _cpu_layerwise_worker()
        w = fx.worker
        w.region_batch.fail_submit = True
        w.region_batch.fail_drain = True
        if merged:
            w._submit_layerwise_group([fx.op(1), fx.op(2)])
        else:
            assert w._launch_layerwise(fx.op(1)) is fx.deferred
        assert w.results == []
        assert len(w._layerwise_inflight) == 1
        assert w._layerwise_inflight[0][0] == 0
        assert w._layerwise_inflight[0][3][4].values == ([41, 42] if merged else [41])
        w.region_batch.fail_drain = False
        w._reap_layerwise(block=False)
        assert w._layerwise_inflight == []
        assert w.results == ([(1, False, None), (2, False, None)] if merged
                             else [(1, False, None)])
