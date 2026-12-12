import logging
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, List, Union, Tuple, Sequence
import threading
from enum import Enum
from dataclasses import dataclass, field, replace
from typing import Callable
import multiprocessing as mp
import copy
import nvtx
import numpy as np

from flexkv.prefetch.types import PrefetchCapabilities, PrefetchHandle, PrefetchOptions, PrefetchSnapshot
from flexkv.common.config import CacheConfig, ModelConfig, GLOBAL_CONFIG_FROM_ENV
from flexkv.prefetch.runtime import on_runtime
from flexkv.common.debug import flexkv_logger
from flexkv.common.block import hash_token
from flexkv.common.type import PutTokenRange
from flexkv.common.transfer import (
    CompletedOp,
    DeviceType,
    TransferOpGraph,
    TransferType,
    get_nvtx_default_color,
    invoke_op_callback,
    merge_to_batch_graph,
)
from flexkv.common.tracer import FlexKVTracer
from flexkv.cache.cache_engine import (
    GlobalCacheEngine,
    CacheStrategy,
    DEFAULT_CACHE_STRATEGY,
    CPUONLY_CACHE_STRATEGY,
)
from flexkv.transfer_manager import TransferManagerHandle, TransferManagerOnRemote
from flexkv.common.request import KVResponseStatus, KVResponse, StoreReservationError
from flexkv.cache.redis_meta import RedisMeta
from flexkv.integration.dynamo.collector import KVEventCollector
from flexkv.metrics.collector import get_global_collector
from flexkv.transfer_manager import TransferManagerMultiNodeHandle

class PPStageMappingCoordinator:
    """Async barrier-free collector for per-PP-stage FULL/Mamba GPU slot mappings.

    Each PP stage reports its own ``slot_mapping`` (and optional
    ``mamba_slot_mapping``) for a given ``task_id`` when its local scheduler
    reaches the operation — without blocking earlier stages from issuing the
    next microbatch. Once all ``pp_size`` stages report OK, ``on_ready`` fires
    exactly once with ``{pp_rank: slot_mapping}`` and ``{pp_rank: mamba_slots}``.
    If any stage reports ``failed=True``, ``on_abort`` fires exactly once and
    every stage (whether already reported or arriving later) observes
    ``"aborted"`` so all stages roll back consistently.
    """

    def __init__(
        self,
        pp_size: int,
        on_ready: Callable[
            [int, Dict[int, np.ndarray], Optional[Dict[int, np.ndarray]]], None
        ],
        on_abort: Callable[[int, str], None],
    ) -> None:
        if pp_size < 1:
            raise ValueError(f"pp_size must be >= 1, got {pp_size}")
        self._pp_size = int(pp_size)
        self._on_ready = on_ready
        self._on_abort = on_abort
        self._lock = threading.Lock()
        self._entries: Dict[int, Dict[str, Any]] = {}
        self._max_completed_entries: int = 4096

    def _prune_terminal_locked(self) -> None:
        if len(self._entries) <= self._max_completed_entries:
            return
        now = time.monotonic()
        stale = [
            tid for tid, e in self._entries.items()
            if e["status"] in ("launched", "aborted")
            and (now - e.get("done_ts", 0.0) > 300.0)
        ]
        for tid in stale:
            self._entries.pop(tid, None)
        if len(self._entries) > self._max_completed_entries:
            terminal = sorted(
                (e.get("done_ts", 0.0), tid)
                for tid, e in self._entries.items()
                if e["status"] in ("launched", "aborted")
            )
            excess = len(self._entries) - self._max_completed_entries
            for _, tid in terminal[:excess]:
                self._entries.pop(tid, None)

    def report(
        self,
        task_id: int,
        pp_rank: int,
        slot_mapping: Optional[np.ndarray] = None,
        mamba_slot_mapping: Optional[np.ndarray] = None,
        *,
        failed: bool = False,
        error: Optional[str] = None,
    ) -> str:
        if pp_rank < 0 or pp_rank >= self._pp_size:
            raise ValueError(f"pp_rank={pp_rank} out of range for pp_size={self._pp_size}")
        fire_ready = None
        fire_abort = None
        with self._lock:
            entry = self._entries.setdefault(
                task_id,
                {
                    "status": "pending",
                    "error": None,
                    "full": {},
                    "mamba": {},
                },
            )
            if entry["status"] == "aborted":
                return "aborted"
            if entry["status"] == "launched":
                return "launched"
            if failed:
                reason = error or f"pp_rank={pp_rank} failed stage mapping allocation"
                entry["status"] = "aborted"
                entry["error"] = reason
                entry["done_ts"] = time.monotonic()
                entry["full"].clear()
                entry["mamba"].clear()
                fire_abort = (task_id, reason)
                self._prune_terminal_locked()
            else:
                if slot_mapping is None:
                    raise ValueError(f"pp_rank={pp_rank} reported non-failed without slot_mapping")
                entry["full"][pp_rank] = np.asarray(slot_mapping, dtype=np.int64)
                if mamba_slot_mapping is not None:
                    entry["mamba"][pp_rank] = np.asarray(mamba_slot_mapping, dtype=np.int64)
                if len(entry["full"]) == self._pp_size:
                    has_mamba = len(entry["mamba"]) > 0
                    if has_mamba and len(entry["mamba"]) != self._pp_size:
                        reason = (
                            f"Inconsistent Mamba stage reports for task {task_id}: "
                            f"got {sorted(entry['mamba'].keys())} for pp_size={self._pp_size}"
                        )
                        entry["status"] = "aborted"
                        entry["error"] = reason
                        entry["done_ts"] = time.monotonic()
                        entry["full"].clear()
                        entry["mamba"].clear()
                        fire_abort = (task_id, reason)
                        self._prune_terminal_locked()
                    else:
                        entry["status"] = "launched"
                        entry["done_ts"] = time.monotonic()
                        fire_ready = (
                            task_id,
                            dict(entry["full"]),
                            dict(entry["mamba"]) if has_mamba else None,
                        )
                        entry["full"].clear()
                        entry["mamba"].clear()
                        self._prune_terminal_locked()
            result = entry["status"]
        if fire_abort is not None:
            self._on_abort(*fire_abort)
        elif fire_ready is not None:
            self._on_ready(*fire_ready)
        return result

    def status(self, task_id: int) -> Tuple[str, Optional[str]]:
        with self._lock:
            entry = self._entries.get(task_id)
            if entry is None:
                return ("unknown", None)
            return (entry["status"], entry["error"])

    def pop(self, task_id: int) -> None:
        with self._lock:
            self._entries.pop(task_id, None)


class TaskStatus(Enum):
    # slot mapping is not ready
    UNREADY = "unready"
    # waiting for the task to be launched
    READY = "ready"
    # in transfer
    RUNNING = "running"
    # transfer completed
    COMPLETED = "completed"
    # transfer cancelled
    CANCELLED = "cancelled"
    # transfer failed
    FAILED = "failed"

class TaskType(Enum):
    GET = "get"
    PUT = "put"
    PREFETCH = "prefetch"
    BATCH_GET = "batch_get"
    BATCH_PUT = "batch_put"

@dataclass
class KVTask:
    # task descriptor
    task_id: int
    task_type: TaskType
    task_end_op_id: int
    task_end_op_finished: bool
    status: TaskStatus

    # params
    token_ids: np.ndarray
    slot_mapping: np.ndarray
    token_mask: Optional[np.ndarray]

    # cache engine return
    graph: TransferOpGraph
    return_mask: Union[np.ndarray, list[np.ndarray]]
    callback: Optional[Union[Callable, List[Callable]]]
    op_callback_dict: Dict[int, Callable]
    transfer_failed: bool = False

    # SWA GPU slot_mapping (SWA-pool token index space), bound LATE at launch —
    # the SWA counterpart to slot_mapping. None when the request has no SWA ops.
    swa_slot_mapping: Optional[np.ndarray] = None
    mamba_slot_mapping: Optional[np.ndarray] = None
    created_ns: int = field(default_factory=time.perf_counter_ns)

    # True after wait()/try_wait() has produced a response for this task.
    request_returned: bool = False

    # Prefetch mooncake outcomes captured from CompletedOp (not from
    # task.graph ops — transfer engines may mutate a deepcopy).
    # Finalize return_mask (A) is the Full REMOTE2H success prefix clamped by
    # deferred publish; for joint SWA prefetch it is further gated so only
    # Full+SWA both succeeding reports a non-zero mask (else 0). SWA bitmaps
    # + ``prefetch_has_swa_remote`` also feed the joint outcome METRIC —
    # SWA lives in a separate slot space and is not summed into return_mask.
    prefetch_full_block_results: Optional[Tuple[bool, ...]] = None
    prefetch_swa_block_results: Optional[Tuple[bool, ...]] = None
    prefetch_has_swa_remote: bool = False
    prefetch_namespace: Optional[List[str]] = None
    prefetch_swa_aware: bool = False
    prefetch_job: Optional[Any] = None
    prefetch_local_hit_blocks: int = 0
    prefetch_planned_hit_blocks: int = 0
    cancel_requested: bool = False
    prefetch_key: Optional[int] = None

    def response_mask(self):
        if isinstance(self.return_mask, list):
            return [value.to_mask() if isinstance(value, PutTokenRange) else value
                    for value in self.return_mask]
        if isinstance(self.return_mask, PutTokenRange):
            return self.return_mask.to_mask()
        if isinstance(self.return_mask, (int, np.integer)):
            mask = np.zeros(len(self.token_ids), dtype=np.bool_)
            if self.token_mask is None:
                mask[:int(self.return_mask)] = True
            else:
                indices = np.flatnonzero(self.token_mask)[:int(self.return_mask)]
                mask[indices] = True
            return mask
        return self.return_mask

    def is_completed(self) -> bool:
        return self.status in [TaskStatus.COMPLETED, TaskStatus.CANCELLED, TaskStatus.FAILED]

    def shed_heavy_resources(self) -> None:
        # Keep status and return_mask so a task whose response has not been
        # returned can still be observed by wait().
        self.graph = None
        self.token_ids = None
        self.slot_mapping = None
        self.token_mask = None
        self.callback = None
        self.op_callback_dict = {}
        self.swa_slot_mapping = None
        self.mamba_slot_mapping = None

TASK_STATUS_TO_RESPONSE_STATUS = {
    TaskStatus.COMPLETED: KVResponseStatus.SUCCESS,
    TaskStatus.CANCELLED: KVResponseStatus.CANCELLED,
    TaskStatus.FAILED: KVResponseStatus.FAILED,
    TaskStatus.RUNNING: KVResponseStatus.SUCCESS, # for early return: still running, but success
}

def convert_to_response_status(task_status: TaskStatus) -> KVResponseStatus:
    return TASK_STATUS_TO_RESPONSE_STATUS[task_status]


def _longest_success_prefix(block_results: Tuple[bool, ...]) -> int:
    """Longest contiguous True prefix of per-block transfer results."""
    prefix = 0
    for succeeded in block_results:
        if not succeeded:
            break
        prefix += 1
    return prefix


class KVTaskManager:
    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 gpu_register_port: Optional[str] = None,
                 redis_meta: RedisMeta = None,
                 event_collector: Optional[KVEventCollector] = None,
                 ):
        if not cache_config.enable_cpu:
            raise ValueError("enable_cpu must be True")
        # Mooncake store is a remote backend that does not require local SSD.
        # Keep this aligned with CacheConfig validation in common/config.py.
        if (cache_config.enable_remote and not cache_config.enable_cpu):
            raise ValueError("enable_cpu must be True if enable_remote is True")
        if not cache_config.enable_cpu and not cache_config.enable_gds:
            raise ValueError("enable_gds must be True if enable_cpu is False")
        if cache_config.enable_gds and not cache_config.enable_ssd:
            raise ValueError("enable_ssd must be True if enable_gds is True")
        if cache_config.enable_kv_sharing and cache_config.enable_gds:
            raise ValueError("enable_kv_sharing and enable_gds cannot be used at the same time")
        if cache_config.enable_nixl and not cache_config.enable_gds:
            raise ValueError("enable_nixl requires enable_gds to be True")
        if cache_config.enable_nixl and model_config.effective_tp_size_per_node > 1:
            raise ValueError(
                "enable_nixl GPU-SSD path currently requires effective_tp_size_per_node==1 "
                "(NixlTransferWorker addresses one device's tensors)"
            )
        self.model_config = model_config
        self.cache_config = cache_config

        flexkv_logger.info(
            f"[KVTaskEngine] topology: {self.model_config}"
        )

        self.prefetch_jobs: Dict[int, Any] = {}
        if GLOBAL_CONFIG_FROM_ENV.enable_radixshmem:
            from flexkv.cache.radix_shmem_planner import RadixShmemCacheEngine
            from flexkv.server.shm_radix_bootstrap import adopt_radix_server
            adopt_radix_server(model_config, cache_config, label="KVTaskEngine")
            self.cache_engine = RadixShmemCacheEngine(
                cache_config, model_config, redis_meta, event_collector)
        else:
            self.cache_engine = GlobalCacheEngine(cache_config, model_config, redis_meta, event_collector)

        if not self.model_config.use_trtllm_subprocess:
            self.transfer_handles = [TransferManagerHandle(
                model_config,
                cache_config,
                mode="process",
                gpu_register_port=gpu_register_port
            )]
        else:
            # When using FlexKV with TensorRT-LLM, we use remote mode to transfer data
            #  to avoid the way we launch subprocess in FlexKV
            #  conflict with TensorRT-LLM's MPI initialization.
            sub_host = self.model_config.trtllm_subprocess_host
            sub_ports = self.model_config.trtllm_subprocess_ports
            self.remote_process = TransferManagerOnRemote.create_process(
                master_host=sub_host,
                master_ports=sub_ports,
            )
            self.transfer_handles = [
                TransferManagerHandle(
                    model_config,
                    cache_config,
                    mode="remote",
                    gpu_register_port=gpu_register_port,
                    master_host=sub_host,
                    master_ports=sub_ports,
                )
            ]
            self.transfer_handles[0]._handle.send_config_to_remotes()

        needs_remote_transfer_manager = self.model_config.local_dp_size is None
        if self.model_config.nnodes > 1 and needs_remote_transfer_manager:
            # Bind the handle rather than reading it back with a negative
            # index: release builds cythonize this module with
            # wraparound=False, so ``transfer_handles[-1]`` on a list reads off
            # the front of it instead of folding to len - 1.
            remote_handle = TransferManagerHandle(
                model_config,
                cache_config,
                mode="remote",
                gpu_register_port=gpu_register_port,
                master_host=self.model_config.master_host,
                master_ports=self.model_config.master_ports,
            )
            self.transfer_handles.append(remote_handle)
            remote_handle._handle.send_config_to_remotes()

        # Active transfers own blocks and callbacks until graph completion.
        # A TTL must never evict that ownership while DMA is still in flight.
        self.tasks: Dict[int, KVTask] = {}
        self._terminal_tasks: Dict[int, float] = OrderedDict()

        # hash(token_ids) -> task_id
        self.prefetch_tasks: Dict[int, int] = {}  # removed with the owning task
        self._gen_prefetch_key = lambda token_ids, namespace: hash_token(token_ids, namespace)

        self.graph_to_task: Dict[int, int] = {}

        # (graph_id, op_id) -> completed_count; graph-keyed so a failed
        # graph's stale per-op counters can be purged.
        self.uncompleted_ops: Dict[Tuple[int, int], int] = {}
        self.uncompleted_op_results: Dict[Tuple[int, int], CompletedOp] = {}
        # graph_id -> (terminal_count, any_failed) across the N handles.
        self.uncompleted_graphs: Dict[int, Tuple[int, bool]] = {}
        self.required_completed_count: int = len(self.transfer_handles)

        self.task_id_counter = 0
        self.task_id_lock = threading.Lock()

        self.running_tasks: int = 0

    def start(self) -> None:
        for transfer_handle in self.transfer_handles:
            transfer_handle.start()

    def is_ready(self) -> bool:
        if not all(transfer_handle.is_ready() for transfer_handle in self.transfer_handles):
            return False
        if not getattr(self, "_cpu_numa_configured", False):
            configure = getattr(self.cache_engine, "configure_cpu_numa", None)
            if configure is not None and len(self.transfer_handles) == 1:
                handle = next(iter(self.transfer_handles))
                configure(
                    getattr(handle, "cpu_numa_block_ranges", ()),
                    getattr(handle, "client_numa_nodes", {}),
                )
            self._cpu_numa_configured = True
        return True

    def __del__(self) -> None:
        self.shutdown()

    def shutdown(self) -> None:
        if hasattr(self, "transfer_handles") and self.transfer_handles is not None:
            for transfer_handle in self.transfer_handles:
                transfer_handle.shutdown()
        if hasattr(self, "remote_process") and self.remote_process is not None:
            assert self.remote_process.is_alive()
            self.remote_process.terminate()
            self.remote_process.join()
            self.remote_process.close()
            self.remote_process = None

    @staticmethod
    def _operation_name(task_type: TaskType) -> str:
        if task_type in (TaskType.GET, TaskType.BATCH_GET):
            return "get"
        if task_type in (TaskType.PUT, TaskType.BATCH_PUT):
            return "put"
        return "prefetch"

    def _log_task_created(self, task: KVTask) -> None:
        if not flexkv_logger.is_enabled_for(logging.DEBUG):
            return
        graph_id = task.graph.graph_id if task.graph is not None else -1
        tokens = len(task.token_ids) if task.token_ids is not None else 0
        flexkv_logger.debug(
            "[FlexKV-IO] operation=%s act=create status=%s blocks=%d "
            "flexkv_task_id=%d graph_id=%d tokens=%d graph_ops=%d",
            self._operation_name(task.task_type),
            task.status.value,
            tokens // self.cache_config.tokens_per_block,
            task.task_id,
            graph_id,
            tokens,
            task.graph.num_ops if task.graph is not None else 0,
        )

    def _log_task_terminal(self, task: KVTask, status: TaskStatus) -> None:
        graph_ops = task.graph.num_ops if task.graph is not None else 0
        if status == TaskStatus.COMPLETED:
            level = logging.INFO if graph_ops else logging.DEBUG
        else:
            level = logging.WARNING
        if not flexkv_logger.is_enabled_for(level):
            return
        graph_id = task.graph.graph_id if task.graph is not None else -1
        duration_s = (time.perf_counter_ns() - task.created_ns) / 1e9
        if level == logging.INFO:
            log = flexkv_logger.info
        elif level == logging.DEBUG:
            log = flexkv_logger.debug
        else:
            log = flexkv_logger.warning
        log(
            "[FlexKV-IO] operation=%s act=complete status=%s "
            "flexkv_task_id=%d graph_id=%d task_time=%.4fs",
            self._operation_name(task.task_type),
            convert_to_response_status(status).value,
            task.task_id,
            graph_id,
            duration_s,
        )

    def _inflight_prefetch_task(
            self,
            token_ids: np.ndarray,
            namespace: Optional[List[str]] = None,
    ) -> Optional[KVTask]:
        prefetch_id = self.prefetch_tasks.get(
            self._gen_prefetch_key(token_ids, namespace), None)
        if prefetch_id is None:
            return None
        task = self.tasks.get(prefetch_id)
        if task is None or task.task_type != TaskType.PREFETCH:
            return None
        if task.task_end_op_finished or task.status in (
                TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
            return None
        if not any(op.transfer_type == TransferType.DISK2H
                   for op in task.graph._op_map.values()):
            return None
        return task

    def _create_inherited_get_task(
            self,
            task_id: int,
            prefetch_task: KVTask,
            token_ids: np.ndarray,
            slot_mapping: np.ndarray,
            token_mask: Optional[np.ndarray],
            dp_client_id: int,
            is_fake_slot_mapping: bool,
    ) -> None:
        graph, task_end_op_id, cpu_blocks = self.cache_engine.build_inherited_get_graph(
            prefetch_task.graph, slot_mapping, dp_client_id)
        n_tokens = int(cpu_blocks.size) * int(self.cache_engine.tokens_per_block)
        return_mask = np.zeros(token_ids.shape[0], dtype=np.bool_)
        if token_mask is None:
            return_mask[:n_tokens] = True
        else:
            return_mask[:n_tokens] = np.asarray(token_mask[:n_tokens], dtype=np.bool_)
        self.tasks[task_id] = KVTask(
            task_id=task_id,
            task_type=TaskType.GET,
            task_end_op_id=task_end_op_id,
            task_end_op_finished=False,
            status=TaskStatus.UNREADY if is_fake_slot_mapping else TaskStatus.READY,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=token_mask,
            graph=graph,
            return_mask=return_mask,
            callback=None,
            op_callback_dict={})
        self.graph_to_task[graph.graph_id] = task_id
        self._log_task_created(self.tasks[task_id])
        flexkv_logger.info(
            "[FlexKV-IO] operation=get act=inherit status=ok "
            f"flexkv_task_id={task_id} prefetch_task_id={prefetch_task.task_id} "
            f"prefetch_graph_id={prefetch_task.graph.graph_id} "
            f"spans={sum(1 for op in graph._op_map.values() if op.io_skipped)}")

    def create_get_task(self,
                        task_id: int,
                        token_ids: np.ndarray,
                        slot_mapping: np.ndarray,
                        dp_client_id: int,
                        token_mask: Optional[np.ndarray] = None,
                        is_fake_slot_mapping: bool = False,
                        temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
                        namespace: Optional[List[str]] = None,
                        swa_aware: bool = False,
                        prepared_sequence=None,
                        count_only: bool = False,
                        mamba_aware: bool = False,
                        ) -> None:
        if task_id in self.tasks:
            raise ValueError(f"Task ID {task_id} already exists")
        prefetch_task = None if (swa_aware or mamba_aware) else self._inflight_prefetch_task(
            token_ids, namespace)
        if prefetch_task is not None:
            self._create_inherited_get_task(
                task_id, prefetch_task, token_ids, slot_mapping, token_mask,
                dp_client_id, is_fake_slot_mapping)
            return
        graph, return_mask, callback, op_callback_dict, task_end_op_id = self.cache_engine.get(
            request_id=task_id,
            token_ids=token_ids,
            token_mask=token_mask,
            slot_mapping=slot_mapping,
            dp_client_id=dp_client_id,
            temp_cache_strategy=temp_cache_strategy,
            namespace=namespace,
            swa_aware=swa_aware,
            **({"mamba_aware": True} if mamba_aware else {}),
            **({"count_only": True, "unbound_gpu_slots": is_fake_slot_mapping} if count_only else {}),
            **({"prepared_sequence": prepared_sequence} if prepared_sequence is not None else {}))
        if graph is None:
            return
        self.tasks[task_id] = KVTask(
            task_id=task_id,
            task_type=TaskType.GET,
            task_end_op_id=task_end_op_id,
            task_end_op_finished=False,
            status=TaskStatus.UNREADY if is_fake_slot_mapping else TaskStatus.READY,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=token_mask,
            graph=graph,
            return_mask=return_mask,
            callback=callback,
            op_callback_dict=op_callback_dict)

        self.graph_to_task[graph.graph_id] = task_id
        from flexkv.cache.mamba_pipeline import detach_mamba_prefetch_session
        session = detach_mamba_prefetch_session(graph)
        if session is not None:
            # LOOKUP has returned. Start the host reads now and hold the GET
            # open until launch rebuilds an H2D for the committed prefix.
            # The session stays on the task: submit pickles only the read ops.
            task = self.tasks[task_id]
            task.mamba_prefetch_session = session
            task.mamba_prefetch_hold = True
            session.mark_submitted(graph._op_map.keys())
            if getattr(self, "transfer_handles", None):
                for transfer_handle in self.transfer_handles:
                    transfer_handle.submit_batch([graph])
        self._log_task_created(self.tasks[task_id])

    def create_put_task(self,
                        task_id: int,
                        token_ids: np.ndarray,
                        slot_mapping: np.ndarray,
                        dp_client_id: int,
                        token_mask: Optional[np.ndarray] = None,
                        is_fake_slot_mapping: bool = False,
                        namespace: Optional[List[str]] = None,
                        compact_result: bool = False,
                        prepared_sequence=None,
                        mamba_aware: bool = False,
                        mamba_request_finished: Optional[bool] = None,
                        ) -> None:
        if task_id in self.tasks:
            raise ValueError(f"Task ID {task_id} already exists")
        graph, return_mask, callback, op_callback_dict, task_end_op_id = self.cache_engine.put(
            request_id=task_id,
            token_ids=token_ids,
            token_mask=token_mask,
            slot_mapping=slot_mapping,
            dp_client_id=dp_client_id,
            namespace=namespace,
            compact_result=compact_result,
            unbound_gpu_slots=is_fake_slot_mapping and compact_result,
            **({"mamba_aware": True} if mamba_aware else {}),
            **({"prepared_sequence": prepared_sequence} if prepared_sequence is not None else {}),
            **({"mamba_request_finished": mamba_request_finished}
               if mamba_request_finished is not None else {}))
        self.tasks[task_id] = KVTask(
            task_id=task_id,
            task_type=TaskType.PUT,
            task_end_op_id=task_end_op_id,
            task_end_op_finished=False,
            status=TaskStatus.UNREADY if is_fake_slot_mapping else TaskStatus.READY,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=token_mask,
            graph=graph,
            return_mask=return_mask,
            callback=callback,
            op_callback_dict=op_callback_dict)
        self.graph_to_task[graph.graph_id] = task_id
        self._log_task_created(self.tasks[task_id])

    def create_prefetch_task(self,
                            task_id: int,
                            token_ids: np.ndarray,
                            dp_client_id: int,
                            namespace: Optional[List[str]] = None,
                            swa_aware: bool = False,
                            ) -> None:
        if task_id in self.tasks:
            raise ValueError(f"Task ID {task_id} already exists")
        fake_slot_mapping = np.zeros_like(token_ids)
        fake_token_mask = np.ones_like(token_ids)
        temp_cache_strategy = copy.deepcopy(DEFAULT_CACHE_STRATEGY)
        temp_cache_strategy.ignore_gpu = True  # upload to CPU only
        temp_cache_strategy.ignore_gds = True
        graph, return_mask, callback, op_callback_dict, task_end_op_id = self.cache_engine.get(
            request_id=task_id,
            token_ids=token_ids,
            token_mask=fake_token_mask,
            slot_mapping=fake_slot_mapping,
            dp_client_id=dp_client_id,
            temp_cache_strategy=temp_cache_strategy,
            namespace=namespace,
            swa_aware=swa_aware)
        prefetch_has_swa_remote = any(
            op.transfer_type == TransferType.REMOTE2H and getattr(op, "is_swa", False)
            for op in graph._op_map.values()
        )
        self.tasks[task_id] = KVTask(
            task_id=task_id,
            task_type=TaskType.PREFETCH,
            task_end_op_id=task_end_op_id,
            task_end_op_finished=False,
            status=TaskStatus.READY,  # gpu slots are not needed for prefetch
            token_ids=token_ids,
            slot_mapping=fake_slot_mapping,  # ignore slot_mapping for prefetch
            token_mask=fake_token_mask,  # ignore token_mask for prefetch
            graph=graph,
            return_mask=return_mask,
            callback=callback,
            op_callback_dict=op_callback_dict,
            prefetch_has_swa_remote=prefetch_has_swa_remote,
            prefetch_namespace=namespace,
            prefetch_swa_aware=swa_aware)
        job = getattr(callback, "prefetch_job", None)
        if job is not None:
            task = self.tasks[task_id]
            task.prefetch_job = job
            task.prefetch_local_hit_blocks = int(callback.prefetch_local_hit_blocks)
            task.prefetch_planned_hit_blocks = int(callback.prefetch_planned_hit_blocks)
            self.prefetch_jobs[task_id] = job

        key = self._gen_prefetch_key(token_ids, namespace)
        self.tasks[task_id].prefetch_key = key
        self.prefetch_tasks[key] = task_id

        self.graph_to_task[graph.graph_id] = task_id
        self._log_task_created(self.tasks[task_id])

    def _launch_task(self, task_id: int) -> None:
        transfer_graph = self.check_task_ready(task_id)
        if transfer_graph is None:
            return
        nvtx.mark(f"launch task: task_id={task_id}, graph_id={transfer_graph.graph_id}")
        if transfer_graph.num_ops > 0:
            for transfer_handle in self.transfer_handles:
                # For remote handles: deepcopy graph and clear GPU blocks when
                # it's a cross-machine PP handle (different PP stages have
                # different GPU block_ids).  Cross-machine TP handles share
                # the same slot_mapping, so no clear is needed.
                if isinstance(transfer_handle._handle, TransferManagerMultiNodeHandle):
                    if self.model_config.nnodes > 1 and self.model_config.pp_size > 1:
                        # Cross-machine PP: each PP rank has different GPU blocks
                        graph_copy = copy.deepcopy(transfer_graph)
                        graph_copy.clear_gpu_blocks()
                        transfer_handle.submit(graph_copy, task_end_op_id=self.tasks[task_id].task_end_op_id)
                    else:
                        # Cross-machine TP: same slot_mapping across TP ranks
                        transfer_handle.submit(transfer_graph, task_end_op_id=self.tasks[task_id].task_end_op_id)
                else:
                    transfer_handle.submit(transfer_graph, task_end_op_id=self.tasks[task_id].task_end_op_id)

    def _update_tasks(self, timeout: float = 0.001) -> None:
        self._poll_prefetch_jobs()
        completed_ops = self._get_completed_ops(timeout)
        metrics_collector = get_global_collector()
        for completed_op in completed_ops:
            coordinator = getattr(self, "_prefetch", None)
            if coordinator is not None and coordinator.on_completion(completed_op):
                continue
            # Layerwise forward does not call wait(), so this loop is the only
            # place a finished DISK2H can open the H2D gate. Match the op id
            # even when the graph is no longer in graph_to_task.
            self._release_prefetch_read_by_op(completed_op)
            if completed_op.graph_id not in self.graph_to_task:
                kind = getattr(completed_op.transfer_type, "value", completed_op.transfer_type)
                if kind in ("DISK2H", "REMOTE2H"):
                    from flexkv.common.debug import log_hop
                    log_hop(
                        "task_drop", graph=completed_op.graph_id, op=completed_op.op_id,
                        type=kind, detail="unmapped",
                    )
                continue
            task_id = self.graph_to_task[completed_op.graph_id]
            task = self.tasks[task_id]
            if completed_op.is_graph_failed():
                self._fail_task(task_id)
                continue
            # A failed pull invalidates the current request and must trigger
            # fallback. Mooncake uploads retain the existing asynchronous PUT
            # completion contract (the task-end D2H may precede H2REMOTE).
            graph_op = getattr(task.graph, "_op_map", {}).get(
                completed_op.op_id)
            is_swa_op = graph_op is not None and getattr(graph_op, "is_swa", False)
            is_remote_load = (
                completed_op.transfer_type == TransferType.REMOTE2H.value
                or (graph_op is not None
                    and graph_op.transfer_type == TransferType.REMOTE2H)
            )
            expects_block_results = (
                graph_op is not None
                and (graph_op.mooncake_store_block_hashes is not None
                     or graph_op.mooncake_store_swa_block_hashes is not None)
            ) ## only mooncake store related ops expect block results now
            missing_results = (
                completed_op.block_results is None and expects_block_results)
            failed_blocks = (
                completed_op.block_results is not None
                and not all(completed_op.block_results)
            )
            # REMOTE2H policy + mooncake bitmap snapshot (CompletionOp itself;
            # do not rely on TransferOp.block_results on task.graph — engines
            # may mutate a submitted deepcopy).
            if is_remote_load:
                if is_swa_op:
                    # Joint prefetch: SWA partial/missing MUST NOT fail the task.
                    # Commit-time joint guard uses the bitmap with Full's mask.
                    if task.task_type == TaskType.PREFETCH:
                        task.prefetch_has_swa_remote = True
                        if completed_op.block_results is not None:
                            task.prefetch_swa_block_results = tuple(
                                bool(x) for x in completed_op.block_results)
                else:
                    if missing_results:
                        task.transfer_failed = True
                    elif failed_blocks:
                        # Prefetch: L==0 fails eagerly; L>0 waits for graph
                        # completion so joint SWA can still shape commit.
                        if task.task_type == TaskType.PREFETCH:
                            assert completed_op.block_results is not None
                            if _longest_success_prefix(
                                    tuple(completed_op.block_results)) == 0:
                                task.transfer_failed = True
                        else:
                            task.transfer_failed = True
                    if (task.task_type == TaskType.PREFETCH
                            and completed_op.block_results is not None):
                        task.prefetch_full_block_results = tuple(
                            bool(x) for x in completed_op.block_results)
            # Record transfer metrics for completed ops (post-completion statistics)
            # All three counters (ops_total, blocks_total, bytes_total) are updated
            # here after transfer completion, providing accurate post-transfer metrics.
            if metrics_collector is not None and completed_op.transfer_type is not None:
                if task.task_type in (TaskType.GET, TaskType.PREFETCH, TaskType.BATCH_GET):
                    operation = "get"
                elif task.task_type == TaskType.PUT:
                    operation = "put"
                else:
                    operation = "unknown"
                metrics_collector.record_transfer_completed(
                    completed_op.transfer_type,
                    completed_op.num_blocks,
                    completed_op.num_bytes,
                    operation,
                )
                metrics_collector.record_transfer_duration(
                    completed_op.transfer_type,
                    completed_op.wait_ms,
                    completed_op.xfer_ms,
                    completed_op.e2e_ms,
                )
            has_callback = completed_op.op_id in task.op_callback_dict
            # Open the layer gate before the chained callback. A false failure
            # inside that callback used to drop the waves first, and the
            # full-only layer then never posted its eventfd.
            self._note_prefetch_read_completion(task, completed_op)
            if has_callback:
                try:
                    invoke_op_callback(
                        task.op_callback_dict[completed_op.op_id], completed_op)
                except Exception:
                    task.transfer_failed = True
                    flexkv_logger.error(
                        "Transfer op callback failed: "
                        f"graph_id={completed_op.graph_id}, "
                        f"op_id={completed_op.op_id}",
                        exc_info=True,
                    )
            # Prefetch reads must open the H2D gate even when the chained
            # callback is missing. The call above already did that when the
            # staging-key map knows this op.
            if completed_op.is_graph_completed():
                # Host prefetch finishing must not complete the GET. Launch
                # still has to rebuild the H2D for the committed prefix.
                # Record that the reads are done even when this completion
                # arrives before PP launch has armed the release gate.
                if getattr(task, "mamba_prefetch_hold", False):
                    task._mamba_prefetch_reads_done = True
                    self._open_prefetch_release_keys(task)
                    continue
                # _mark_completed runs deferred commit first, then (for
                # prefetch) finalizes return_mask from the Full REMOTE2H
                # success bitmap — report "how much remote this task pulled".
                self._mark_completed(task_id)
            elif completed_op.op_id == task.task_end_op_id:
                self.tasks[task_id].task_end_op_finished = True
        if getattr(self, "_runtime", None) is None:
            self._reap_completed_tasks()

    def _narrow_return_mask_to_prefix_blocks(
            self, task: "KVTask", num_success_blocks: int) -> None:
        """Rewrite prefetch return_mask to the first ``num_success_blocks``.

        Prefetch builds a contiguous True span for planned REMOTE2H blocks.
        After partial mooncake success, only ``[:L]`` is published/usable.
        """
        mask = task.return_mask
        if mask is None or isinstance(mask, list):
            return
        if num_success_blocks <= 0:
            task.return_mask = np.zeros_like(mask, dtype=np.bool_)
            return
        true_idx = np.flatnonzero(mask)
        if true_idx.size == 0:
            return
        start = int(true_idx[0])
        orig_end = int(true_idx[true_idx.size - 1]) + 1
        tpb = self.cache_config.tokens_per_block
        end = min(start + num_success_blocks * tpb, orig_end, mask.shape[0])
        new_mask = np.zeros_like(mask, dtype=np.bool_)
        new_mask[start:end] = True
        task.return_mask = new_mask

    @staticmethod
    def _prefetch_published_remote_blocks(task: "KVTask") -> Optional[int]:
        """CPU deferred-publish remote block count after graph callback.

        Returns ``None`` when this task has no deferred-publish tracker
        (non-mooncake / legacy path). Returns ``0`` when commit discarded
        or failed to mount anything matchable.
        """
        callbacks = task.callback
        if callbacks is None:
            return None
        if not isinstance(callbacks, list):
            callbacks = [callbacks]
        saw_tracker = False
        published: Optional[int] = None
        for callback in callbacks:
            keywords = getattr(callback, "keywords", None) or {}
            for pending in keywords.get("deferred_inserts") or []:
                if getattr(pending, "device_type", None) != DeviceType.CPU:
                    continue
                publish_result = getattr(pending, "publish_result", None)
                if publish_result is None:
                    continue
                saw_tracker = True
                blocks = publish_result.published_remote_blocks
                if blocks is None or publish_result.failed:
                    blocks = 0
                published = (
                    int(blocks) if published is None
                    else min(published, int(blocks)))
        if not saw_tracker:
            return None
        return 0 if published is None else published

    def _finalize_prefetch_return_mask(self, task: "KVTask") -> None:
        """Report reusable Full REMOTE2H tokens for this prefetch (A).

        ``sum(return_mask)`` is the storage/L3 accounting number consumed by
        sglang as ``storage_hit_length``. It must NOT include a pre-existing
        CPU prefix (f1) or DISK2H.

        Base length is the longest success prefix of this task's Full mooncake
        REMOTE2H, clamped by CPU deferred-publish length so transfer-success /
        commit-discard cannot over-report.

        Joint Full+SWA prefetch (``prefetch_has_swa_remote``): subsequent
        ``swa_aware`` GET uses ``min(full, swa)`` and commit only mounts SWA
        when Full covers the whole planned span. Reporting therefore requires
        **both** Full transfer/publish complete (L == planned) **and** SWA
        transfer success; otherwise the mask is cleared to 0 even if Full
        alone was mounted. SWA tokens are never summed into the mask.

        Opaque backends without ``block_results`` leave the plan-time mask
        unchanged when there is no SWA remote op.
        """
        full_results = task.prefetch_full_block_results
        if full_results is not None:
            mounted_full_len = _longest_success_prefix(full_results)
        else:
            mounted_full_len = None

        published_remote = self._prefetch_published_remote_blocks(task)
        if published_remote is not None:
            if mounted_full_len is None:
                mounted_full_len = published_remote
            else:
                mounted_full_len = min(mounted_full_len, published_remote)

        # Length reported to callers (may be zeroed by the joint SWA gate).
        report_len = mounted_full_len
        if task.prefetch_has_swa_remote:
            swa_results = task.prefetch_swa_block_results
            swa_ok = (
                swa_results is not None
                and len(swa_results) > 0
                and all(swa_results)
            )
            if full_results is None:
                # Joint path without Full bitmaps cannot prove both succeeded.
                report_len = 0
            else:
                planned_full_len = len(full_results)
                if (report_len is None
                        or report_len != planned_full_len
                        or not swa_ok):
                    report_len = 0

        if report_len is not None:
            self._narrow_return_mask_to_prefix_blocks(task, report_len)

        # Joint / full-only outcome metric (mooncake bitmaps).
        # Classified from mounted Full length + SWA bitmap — not from the
        # caller-facing report_len gate — so full_only_swa_lost remains visible.
        if full_results is None:
            return

        assert mounted_full_len is not None
        if not task.prefetch_has_swa_remote:
            outcome = "full_only"
        else:
            planned_full_len = len(full_results)
            swa_results = task.prefetch_swa_block_results
            swa_ok = (
                swa_results is not None
                and len(swa_results) > 0
                and all(swa_results)
            )
            if mounted_full_len == 0:
                outcome = "all_failed"
            elif mounted_full_len == planned_full_len and swa_ok:
                outcome = "full_and_swa"
            elif mounted_full_len == planned_full_len and not swa_ok:
                outcome = "full_only_swa_lost"
            else:
                outcome = "partial_full"
        metrics_collector = get_global_collector()
        if metrics_collector is not None:
            metrics_collector.record_joint_prefetch_outcome(outcome)

    @staticmethod
    def _abort_task_plans(task: "KVTask") -> None:
        """Run the abort path of every plan handle the task carries (a batch
        task carries one per merged sub-task). Handles predating the abort API
        are skipped."""
        callbacks = task.callback if isinstance(task.callback, list) \
            else [task.callback]
        for callback in callbacks:
            abort = getattr(callback, "abort", None)
            if abort is not None:
                abort()

    def _fail_task(self, task_id: int) -> None:
        """A transfer op of this task's graph failed and the graph has fully
        drained. Roll the plan back instead of completing it: the abort is
        fail-closed, recycling every staged block and SWA slot that is still
        detached. A tier whose *own* writers all completed has already been
        published by its per-writer commit -- PUT reports success at its D2H,
        so the CPU copy is legitimately readable -- and is kept; only its pin
        is dropped. The task terminates as FAILED so wait() reports the
        failure instead of a misleading TIMEOUT."""
        if task_id not in self.tasks:
            return
        task = self.tasks[task_id]
        if task.is_completed():
            return
        flexkv_logger.error(f"[KVTaskEngine] task {task_id} FAILED: a transfer "
                            f"op of graph {task.graph.graph_id} failed")
        self._abort_task_plans(task)
        task.status = TaskStatus.CANCELLED if task.cancel_requested else TaskStatus.FAILED
        self._log_task_terminal(task, task.status)
        task.task_end_op_finished = True
        self.graph_to_task.pop(task.graph.graph_id, None)
        task.shed_heavy_resources()
        if hasattr(self, "_terminal_tasks"):
            self._terminal_tasks[task_id] = time.monotonic()
        if task.request_returned:
            self._release_task(task_id)

    def _cancel_task(self, task_id: int) -> None:
        task = self.tasks.get(task_id)
        if task is None:
            return
        task.request_returned = True
        job = getattr(self, "prefetch_jobs", {}).get(task_id)
        job_only = job is not None and task.graph is not None and task.graph.num_ops == 0
        if task.status == TaskStatus.RUNNING and not job_only:
            # Cancellation cannot stop submitted DMA. Keep graph mappings,
            # plan pins and allocations until every transfer handle drains.
            task.cancel_requested = True
            return
        if job is not None:
            # RadixShmem owns the peer-pull buffers. Its empty graph has no
            # submitted transfer handles or plan pins for this task to drain.
            job.cancel()
            self.prefetch_jobs.pop(task_id, None)
            task.prefetch_job = None
        if not task.is_completed():
            # A task whose graph never launched still holds everything its
            # plan acquired at create time: locked radix nodes and staging
            # blocks that only a completion callback could mount on the tree.
            # Dropping the task without aborting leaks all of it -- the staging
            # blocks become unreachable (mempool exhaustion) and the pinned
            # nodes stay unevictable. Abort rolls those back. Submitted
            # transfer graphs returned above and retain their ownership
            # until the handles drain.
            self._abort_task_plans(task)
            task.status = TaskStatus.CANCELLED
            self._log_task_terminal(task, task.status)
        self._release_task(task_id)

    def check_completed(self, task_id: int, completely: bool = False) -> bool:
        task = self.tasks[task_id]
        self._process_empty_graph(task_id)
        # Prefetch must wait for the graph terminal only. Joint Full+SWA graphs
        # may mark an early task_end (e.g. SWA REMOTE2H) while Full is still
        # in flight; SUCCESS before _finalize_prefetch_return_mask /
        # deferred commit would advertise a planned mask that is not yet ready.
        if task.task_type == TaskType.PREFETCH:
            completely = True
        if completely:
            return task.is_completed()
        # A partial-capable backend may finish the data-path sink after already
        # reporting failed blocks. Wait for graph completion so cleanup runs and
        # the caller observes FAILED instead of an early RUNNING-as-success result.
        if task.transfer_failed or task.cancel_requested:
            return task.is_completed()
        # For tasks with callback (e.g., PUT tasks that need to call insert_and_publish),
        # we must wait until _mark_completed is called (i.e., is_completed() returns True)
        # to ensure the callback is executed before returning success.
        #if task.callback is not None:
        #    return task.is_completed()
        return task.is_completed() or task.task_end_op_finished

    def set_slot_mappings(self,
                          task_ids: List[int],
                          slot_mappings: List[np.ndarray],
                          swa_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
                          mamba_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
                          pp_slot_mappings: Optional[List[Optional[Dict[int, np.ndarray]]]] = None,
                          pp_mamba_slot_mappings: Optional[List[Optional[Dict[int, np.ndarray]]]] = None) -> None:
        if swa_slot_mappings is None:
            swa_slot_mappings = [None] * len(task_ids)
        if mamba_slot_mappings is None:
            mamba_slot_mappings = [None] * len(task_ids)
        if pp_slot_mappings is None:
            pp_slot_mappings = [None] * len(task_ids)
        if pp_mamba_slot_mappings is None:
            pp_mamba_slot_mappings = [None] * len(task_ids)
        if not (len(task_ids) == len(slot_mappings) == len(swa_slot_mappings)
                == len(mamba_slot_mappings) == len(pp_slot_mappings) == len(pp_mamba_slot_mappings)):
            raise ValueError("Task and pool slot mapping counts must match")
        for task_id, slot_mapping, swa_slot_mapping, mamba_slot_mapping, pp_sm, pp_msm in zip(
            task_ids, slot_mappings, swa_slot_mappings, mamba_slot_mappings,
            pp_slot_mappings, pp_mamba_slot_mappings,
        ):
            self._set_slot_mapping_impl(
                task_id, slot_mapping, swa_slot_mapping, mamba_slot_mapping,
                pp_slot_mapping=pp_sm, pp_mamba_slot_mapping=pp_msm)

    def _set_slot_mapping_impl(self,
                               task_id: int,
                               slot_mapping: np.ndarray,
                               swa_slot_mapping: Optional[np.ndarray] = None,
                               mamba_slot_mapping: Optional[np.ndarray] = None,
                               pp_slot_mapping: Optional[Dict[int, np.ndarray]] = None,
                               pp_mamba_slot_mapping: Optional[Dict[int, np.ndarray]] = None) -> None:
        task = self.tasks[task_id]
        if task.status != TaskStatus.UNREADY:
            return
        if getattr(task, "mamba_prefetch_hold", False):
            self._settle_mamba_prefetch(task, slot_mapping)
        graph_ids = self.cache_engine.slot_mapping_to_block_ids(slot_mapping,
                                                                self.cache_config.tokens_per_block)
        pp_graph_ids = None
        if pp_slot_mapping is not None:
            pp_graph_ids = {
                int(pp_rank): self.cache_engine.slot_mapping_to_block_ids(
                    stage_sm, self.cache_config.tokens_per_block
                )
                for pp_rank, stage_sm in pp_slot_mapping.items()
            }
        # Late-bind the GPU-side SWA slots via the unified set_gpu_blocks(gpu,
        # swa_gpu) path (PR#191). SWA is page-granular, so the mapping folds by
        # the same stride as full-KV (slot_mapping_to_block_ids).
        # A None swa_slot_mapping leaves the graph's SWA ops at their built ids.
        swa_sm = swa_slot_mapping if swa_slot_mapping is not None else task.swa_slot_mapping
        swa_graph_ids = None
        if swa_sm is not None:
            swa_graph_ids = self.cache_engine.slot_mapping_to_block_ids(
                swa_sm, self.cache_config.tokens_per_block)
        mamba_sm = (mamba_slot_mapping if mamba_slot_mapping is not None
                    else getattr(task, "mamba_slot_mapping", None))
        pp_mamba_slots = None
        if pp_mamba_slot_mapping is not None:
            pp_mamba_slots = {}
            for pp_rank, stage_msm in pp_mamba_slot_mapping.items():
                arr = np.asarray(stage_msm)
                if (arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer)
                        or np.any(arr < 0)):
                    raise ValueError(f"Invalid Mamba slot mapping for pp_rank={pp_rank}")
                pp_mamba_slots[int(pp_rank)] = arr.astype(np.int64, copy=False)
        if mamba_sm is not None:
            mamba_sm = np.asarray(mamba_sm)
            if (mamba_sm.ndim != 1 or not np.issubdtype(mamba_sm.dtype, np.integer)
                    or np.any(mamba_sm < 0)):
                raise ValueError("Mamba slot mapping must contain non-negative integer slot ids")
            task.graph.set_gpu_blocks(
                graph_ids, swa_graph_ids,
                mamba_gpu_slots=mamba_sm.astype(np.int64, copy=False),
                pp_gpu_blocks=pp_graph_ids,
                pp_mamba_gpu_slots=pp_mamba_slots,
            )
        else:
            task.graph.set_gpu_blocks(
                graph_ids, swa_graph_ids, pp_gpu_blocks=pp_graph_ids,
            )
        task.mamba_slot_mapping = mamba_sm
        task.slot_mapping = slot_mapping
        task.status = TaskStatus.READY

    def _settle_mamba_prefetch(self, task, slot_mapping) -> None:
        """Turn a held host prefetch into the H2D restore for the committed prefix."""
        from flexkv.cache.cache_engine import RequestWindow
        from flexkv.cache.mamba_pipeline import clamp_commit_to_agreed
        from flexkv.common.block import SequenceMeta

        session = getattr(task, "mamba_prefetch_session", None)
        if session is None:
            session = getattr(getattr(task, "graph", None), "mamba_prefetch_session", None)
        if session is None:
            task.mamba_prefetch_hold = False
            return
        from flexkv.cache.mamba_pipeline import plan_prefetch_launch
        plan = plan_prefetch_launch(session)
        self._log_mamba_prefetch_commit(task, session, plan)
        # The snapshot is still arriving. Leave the in-flight reads on the
        # task and let launch gate each H2D on its own producer.
        if plan.wait_for_reads or session.keeps_snapshot(plan.committed):
            task._mamba_pp_gate_h2d = True
            return
        committed = plan.committed
        agreed = getattr(task, "mamba_agreed_blocks", None)
        if agreed is not None:
            committed = clamp_commit_to_agreed(session.lookup, committed, agreed)
            session.progress.staged_full_blocks = committed.full_blocks
            if committed.mamba_blocks < session.lookup.mamba_blocks:
                session.progress.state_ready = False
        tpb = int(self.cache_config.tokens_per_block)
        gpu = self.cache_engine.slot_mapping_to_block_ids(np.asarray(slot_mapping), tpb)
        tokens = np.asarray(task.token_ids)
        blocks = max(int(committed.mamba_blocks), 0)
        req = RequestWindow(0, max(blocks, 0), gpu, SequenceMeta(tokens, tpb, None))
        self.cache_engine._mamba_prefetch_session = session
        try:
            graph, _mask, handle, callbacks, end_id = self.cache_engine._get_mamba_from_session(
                req, len(tokens), 0, False, None, session)
        finally:
            self.cache_engine._mamba_prefetch_session = None
        old = task.graph
        if old is not None:
            self.graph_to_task.pop(getattr(old, "graph_id", None), None)
        task.graph = graph
        task.task_end_op_id = end_id
        task.callback = handle
        task.op_callback_dict = callbacks or {}
        task.mamba_prefetch_hold = False
        if graph is not None and getattr(graph, "num_ops", 0):
            self.graph_to_task[graph.graph_id] = task.task_id

    def _gen_task_id(self) -> int:
        with self.task_id_lock:
            old_value = self.task_id_counter
            self.task_id_counter += 1
            return old_value

    def check_task_ready(self, task_id: int) -> TransferOpGraph:
        task = self.tasks[task_id]
        if task.is_completed():
            return None
        if task.status != TaskStatus.READY:
            raise ValueError(f"Task {task_id} status is {task.status}, cannot launch")
        task.status = TaskStatus.RUNNING
        if flexkv_logger.is_enabled_for(logging.DEBUG):
            flexkv_logger.debug(
                "[FlexKV-IO] operation=%s act=launch status=running "
                "flexkv_task_id=%d graph_id=%d",
                self._operation_name(task.task_type),
                task.task_id,
                task.graph.graph_id,
            )
        return task.graph

    def _release_task(self, task_id: int) -> None:
        if task_id not in self.tasks:
            # reset_cache() drops self.tasks wholesale; the reaper must still be
            # able to retire the bookkeeping entry or it spins on a dead id.
            if hasattr(self, "_terminal_tasks"):
                self._terminal_tasks.pop(task_id, None)
            return
        task = self.tasks[task_id]
        if task.graph is not None:
            self.graph_to_task.pop(task.graph.graph_id, None)
        if task.prefetch_key is not None and self.prefetch_tasks.get(task.prefetch_key) == task_id:
            self.prefetch_tasks.pop(task.prefetch_key, None)
        self.tasks.pop(task_id, None)
        if hasattr(self, "_terminal_tasks"):
            self._terminal_tasks.pop(task_id, None)

    def _reap_completed_tasks(self):
        terminal = getattr(self, "_terminal_tasks", {})
        now = time.monotonic()
        while terminal:
            task_id, completed_at = next(iter(terminal.items()))
            if len(terminal) <= 100000 and now - completed_at < 1800:
                break
            self._release_task(task_id)

    def _mark_completed(self, task_id: int) -> None:
        task = self.tasks[task_id]
        if task.is_completed():
            return
        if task.cancel_requested:
            self._abort_task_plans(task)
        elif task.callback:
            callbacks = (
                task.callback if isinstance(task.callback, list)
                else [task.callback]
            )
            for callback in callbacks:
                if callback is None:
                    continue
                try:
                    callback()
                except Exception:
                    task.transfer_failed = True
                    flexkv_logger.error(
                        f"Transfer graph callback failed for task_id={task_id}",
                        exc_info=True,
                    )
        # Deferred commit (tree mount) has just run. Finalize return_mask from
        # the Full REMOTE2H success bitmap (how much remote this task pulled).
        # On fail we still finalize so outcome metrics (e.g. all_failed) land.
        if task.task_type == TaskType.PREFETCH:
            self._finalize_prefetch_return_mask(task)
        task.status = (
            TaskStatus.CANCELLED if task.cancel_requested else
            TaskStatus.FAILED if task.transfer_failed else TaskStatus.COMPLETED)
        task.task_end_op_finished = True
        self._log_task_terminal(task, task.status)
        self.graph_to_task.pop(task.graph.graph_id, None)
        task.shed_heavy_resources()
        if hasattr(self, "_terminal_tasks"):
            self._terminal_tasks[task_id] = time.monotonic()
        if task.request_returned:
            self._release_task(task_id)

    def _process_empty_graph(self, task_id: int) -> None:
        task = self.tasks[task_id]
        if task.graph is None:
            return
        if task.graph.num_ops == 0:
            if task.prefetch_job is not None:
                if task.prefetch_job.done():
                    self._complete_prefetch_job(task_id)
                return
            self._mark_completed(task_id)

    def _poll_prefetch_jobs(self) -> None:
        jobs = getattr(self, "prefetch_jobs", None)
        if not jobs:
            return
        for task_id in [tid for tid, job in jobs.items() if job.done()]:
            self._complete_prefetch_job(task_id)

    def _complete_prefetch_job(self, task_id: int) -> None:
        """A radixshmem peer pull finished (or failed, or was refused). The
        blocks it fetched are already published in the local tree by the
        RadixClient completer; report the pulled range as this prefetch's
        return_mask (what sglang books as storage hits) and complete the task."""
        job = self.prefetch_jobs.pop(task_id, None)
        task = self.tasks.get(task_id)
        if job is None or task is None:
            return
        result = None
        try:
            result = job.wait(0)
        except Exception as e:  # noqa: BLE001 - cancelled, or the completer failed
            flexkv_logger.warning(
                f"[KVTaskEngine] prefetch task {task_id}: peer pull job "
                f"{job.job_id} failed: {e}")
            task.transfer_failed = True
        tpb = self.cache_config.tokens_per_block
        mask = task.return_mask
        if isinstance(mask, np.ndarray):
            mask[:] = False
            if result is not None:
                lo = task.prefetch_local_hit_blocks * tpb
                hi = min(int(result.common_hit), task.prefetch_planned_hit_blocks) * tpb
                if hi > lo:
                    mask[lo:hi] = True
        if result is not None:
            result.finalize()   # lock=False job: nothing pinned, harmless
            planned = task.prefetch_planned_hit_blocks - task.prefetch_local_hit_blocks
            flexkv_logger.info(
                "[FlexKV-IO] operation=prefetch act=peer_pull status=%s "
                "flexkv_task_id=%d job=%d source_rank=%d planned_blocks=%d "
                "pulled_blocks=%d bytes=%d local_hit_after=%d",
                "success" if result.remote_blocks >= planned else "partial",
                task_id, job.job_id, result.source_rank, planned,
                result.remote_blocks, result.remote_bytes, result.common_hit)
            metrics_collector = get_global_collector()
            if metrics_collector is not None and result.remote_blocks > 0:
                metrics_collector.record_transfer_completed(
                    TransferType.PEERH2H.value, int(result.remote_blocks),
                    int(result.remote_bytes), "get")
        self._mark_completed(task_id)

    def _get_completed_ops(self, timeout: Optional[float] = None) -> List[CompletedOp]:
        results = []
        # Keep lightweight test/fallback managers created with ``__new__``
        # compatible with the pre-bitmap state shape.
        if not hasattr(self, "uncompleted_op_results"):
            self.uncompleted_op_results = {}
        for transfer_handle in self.transfer_handles:
            completed_ops = transfer_handle.wait(timeout)
            for completed_op in completed_ops:
                if completed_op.op_id == -1:
                    # Graph-level terminal message, completed OR failed. Every
                    # handle received the same graph, so the task terminates
                    # only after all of them have reported a terminal state --
                    # aborting on the first failure would recycle plan blocks
                    # a sibling engine is still writing into. Any failure
                    # among the N outcomes fails the graph.
                    graph_id = completed_op.graph_id
                    count, failed = self.uncompleted_graphs.get(graph_id, (0, False))
                    count += 1
                    failed = failed or completed_op.is_graph_failed()
                    if count == self.required_completed_count:
                        self.uncompleted_graphs.pop(graph_id, None)
                        if failed:
                            # A failed handle never finalizes some of the
                            # graph's ops, so their N-way per-op counters can
                            # never complete: purge them rather than leak.
                            # Safe because each handle's terminal message
                            # follows all its per-op messages (per-handle
                            # FIFO), so nothing can arrive for this graph
                            # after the Nth terminal and resurrect a counter.
                            stale = [key for key in self.uncompleted_ops
                                     if key[0] == graph_id]
                            for key in stale:
                                self.uncompleted_ops.pop(key, None)
                                self.uncompleted_op_results.pop(key, None)
                            results.append(CompletedOp.failed_graph(graph_id))
                        else:
                            results.append(completed_op)
                    else:
                        self.uncompleted_graphs[graph_id] = (count, failed)
                else:
                    op_key = (completed_op.graph_id, completed_op.op_id)
                    completed_count = self.uncompleted_ops.get(op_key, 0) + 1
                    aggregate = self._merge_completed_op(
                        self.uncompleted_op_results.get(op_key),
                        completed_op,
                    )
                    if completed_count == self.required_completed_count:
                        results.append(aggregate)
                        self.uncompleted_ops.pop(op_key, None)
                        self.uncompleted_op_results.pop(op_key, None)
                        kind = getattr(aggregate.transfer_type, "value", aggregate.transfer_type)
                        from flexkv.common.debug import log_hop
                        log_hop(
                            "task_aggregate", graph=aggregate.graph_id, op=aggregate.op_id,
                            type=kind, detail=f"count={completed_count}/{self.required_completed_count}",
                        )
                    else:
                        self.uncompleted_ops[op_key] = completed_count
                        self.uncompleted_op_results[op_key] = aggregate
                        kind = getattr(completed_op.transfer_type, "value", completed_op.transfer_type)
                        from flexkv.common.debug import log_hop
                        log_hop(
                            "task_aggregate", graph=completed_op.graph_id, op=completed_op.op_id,
                            type=kind,
                            detail=f"waiting={completed_count}/{self.required_completed_count}",
                        )
        return results

    @staticmethod
    def _merge_completed_op(
        current: Optional[CompletedOp],
        incoming: CompletedOp,
    ) -> CompletedOp:
        """Combine multi-handle outcomes; a block succeeds only everywhere."""
        if current is None:
            if incoming.block_results is None:
                return incoming
            expected_blocks = incoming.num_blocks or len(incoming.block_results)
            block_results = (
                tuple(bool(result) for result in incoming.block_results)
                if len(incoming.block_results) == expected_blocks
                else (False,) * expected_blocks
            )
            return replace(
                incoming,
                num_blocks=expected_blocks,
                block_results=block_results,
            )

        block_results = None
        if (current.block_results is not None
                or incoming.block_results is not None):
            # Once one handle reports a bitmap, every handle must report the
            # same width. Missing or malformed data is a fail-closed result.
            expected_blocks = max(
                current.num_blocks,
                incoming.num_blocks,
                len(current.block_results or ()),
                len(incoming.block_results or ()),
            )

            def normalize(results: Optional[Tuple[bool, ...]]) -> Tuple[bool, ...]:
                if results is None or len(results) != expected_blocks:
                    return (False,) * expected_blocks
                return tuple(bool(result) for result in results)

            left = normalize(current.block_results)
            right = normalize(incoming.block_results)
            block_results = tuple(a and b for a, b in zip(left, right))
        return replace(
            current,
            transfer_type=current.transfer_type or incoming.transfer_type,
            num_blocks=max(
                current.num_blocks,
                incoming.num_blocks,
                len(block_results or ()),
            ),
            num_bytes=max(current.num_bytes, incoming.num_bytes),
            block_results=block_results,
            # The op is only done once its slowest handle is done, so the
            # merged durations are the max. Without this the histogram would
            # silently keep whichever handle happened to arrive first.
            wait_ms=max(current.wait_ms, incoming.wait_ms),
            xfer_ms=max(current.xfer_ms, incoming.xfer_ms),
            e2e_ms=max(current.e2e_ms, incoming.e2e_ms),
        )

class KVTaskEngine(KVTaskManager):
    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 gpu_register_port: Optional[str] = None,
                 redis_meta: Optional[RedisMeta] = None,
                 event_collector: Optional[KVEventCollector] = None,
                 ):
        if cache_config.enable_chunked_prefetch:
            if (not cache_config.use_mooncake_store_backend or cache_config.enable_ssd
                    or cache_config.enable_kv_sharing or model_config.nnodes > 1
                    or model_config.use_trtllm_subprocess):
                raise ValueError(
                    "chunked prefetch v1 requires node-local Mooncake + CPU, "
                    "without SSD/P2P or TRT remote mode")
            from flexkv.prefetch.types import PrefetchOptions
            from flexkv.prefetch.coordinator import PrefetchCoordinator
            from flexkv.prefetch.planner import MooncakeChunkPlanner
            self._prefetch_options = PrefetchOptions(**(cache_config.prefetch_options or {}))
            self._prefetch_options.validate()
            for name in ("prefetch_max_sessions", "prefetch_max_reserved_bytes", "prefetch_max_pinned_bytes"):
                value = getattr(cache_config, name)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError("prefetch runtime limits must be integers")
            import math
            for limit in (cache_config.prefetch_max_sessions, cache_config.prefetch_max_reserved_bytes,
                          cache_config.prefetch_max_pinned_bytes, cache_config.prefetch_result_ttl_s):
                if not math.isfinite(limit) or limit <= 0:
                    raise ValueError("prefetch runtime limits must be finite and positive")
        super().__init__(model_config, cache_config, gpu_register_port, redis_meta, event_collector)
        self.tracer = FlexKVTracer()
        self.tracer.trace_config(model_config, cache_config, gpu_layout=None)

        self._runtime = None
        if cache_config.enable_chunked_prefetch:
            self._prefetch_backend = MooncakeChunkPlanner(self, cache_config.prefetch_max_pinned_bytes)
            self._prefetch = PrefetchCoordinator(
                self._prefetch_backend,
                max_sessions=cache_config.prefetch_max_sessions,
                max_reserved_bytes=cache_config.prefetch_max_reserved_bytes,
                result_ttl_s=cache_config.prefetch_result_ttl_s)

    def enable_background_runtime(self) -> None:
        """Explicitly opt a server into state ownership before or after start."""
        if self._runtime is not None:
            return
        self._background_runtime_enabled = True
        if getattr(self, "_transfer_handles_started", False):
            self._start_runtime()

    def _start_runtime(self) -> None:
        if self._runtime is not None:
            return
        from flexkv.prefetch.runtime import QueuedTransferHandle, TaskRuntime
        runtime = TaskRuntime(self)
        self.transfer_handles = [QueuedTransferHandle(h) for h in self.transfer_handles]
        self._runtime = runtime
        self._runtime.start()

    def start(self) -> None:
        super().start()
        self._transfer_handles_started = True
        # Embedded PP (the default, no KV server) only reads the result pipe
        # inside wait(). A held Mamba GET submits DISK2H and returns, and the
        # layerwise forward never waits on that task, so those completions
        # stay in the transfer process. The background runtime is the reader.
        if getattr(self.cache_config, "enable_mamba_lookup_prefetch_split", False):
            self._background_runtime_enabled = True
        if hasattr(self, "_prefetch") or getattr(self, "_background_runtime_enabled", False):
            self._start_runtime()
            if getattr(self.cache_config, "enable_mamba_lookup_prefetch_split", False):
                from flexkv.common.debug import log_hop
                log_hop("runtime_start", detail="mamba_prefetch_reads")

    def _next_runtime_wakeup(self, poll_s):
        # A held Mamba GET has already submitted its DISK2H reads. Those
        # completions only move the layer gate if this loop keeps polling.
        if any(getattr(self.tasks.get(tid), "mamba_prefetch_hold", False)
               for tid in self.graph_to_task.values()):
            return poll_s
        # Only RUNNING graphs require completion polling, including async PUT
        # tails after request return.
        if any(self.tasks[tid].status == TaskStatus.RUNNING
               for tid in self.graph_to_task.values()):
            return poll_s
        prefetch = getattr(self, "_prefetch", None)
        delay = prefetch.next_wakeup(poll_s) if prefetch is not None else None
        if self._terminal_tasks:
            completed_at = next(iter(self._terminal_tasks.values()))
            expiry = max(0, completed_at + 1800 - time.monotonic())
            delay = expiry if delay is None else min(delay, expiry)
        return delay

    @on_runtime
    def prefetch_capabilities(self) -> PrefetchCapabilities:
        if not hasattr(self, "_prefetch"):
            raise RuntimeError("chunked prefetch is not enabled")
        return PrefetchCapabilities(
            partial_swa_checkpoints=True, admission_observation=True,
            storage_metrics_observation=True,
        )

    def _canonical_prepared_prefix(self, prefix, client_id):
        from flexkv.common.block import PreparedPrefix

        if prefix is None:
            return None
        if not isinstance(prefix, PreparedPrefix):
            raise ValueError("Invalid prepared prefix")
        now = time.monotonic()
        records = getattr(self, "_prepared_prefix_records", None)
        if records is None:
            records = self._prepared_prefix_records = OrderedDict()
        for key, (_, timestamp) in tuple(records.items()):
            if now - timestamp >= 30:
                del records[key]
        key = client_id, prefix.transport_id
        prior = records.pop(key, None)
        if prior is not None:
            canonical = prior[0]
            if (canonical.tokens_per_block != prefix.tokens_per_block
                    or canonical.namespace != prefix.namespace
                    or not np.array_equal(canonical.tokens, prefix.tokens)):
                raise ValueError("Prepared prefix identity changed")
        else:
            canonical = prefix
        records[key] = canonical, now
        while len(records) > 64:
            records.popitem(last=False)
        return canonical

    def begin_prefetch_query(
        self, token_ids, options=None, namespace=None, dp_client_id=0, *, prepared_prefix=None,
    ):
        """Pure bootstrap metadata setup; admission and tree work stay on owner."""
        options = options or self._prefetch_options
        options.validate()
        if not options.bootstrap_query:
            return None
        if self._runtime is None:
            raise RuntimeError("start the task engine before submitting prefetch")
        if prepared_prefix is not None:
            from flexkv.common.block import PreparedPrefix

            if not isinstance(prepared_prefix, PreparedPrefix):
                raise ValueError("Invalid prepared prefix")
            if not prepared_prefix.covers(token_ids, self._prefetch.backend.block_size, namespace):
                raise ValueError("Prepared prefix does not match bootstrap query")
        return self._prefetch.backend.begin(
            token_ids, namespace, dp_client_id, options,
            **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
        )

    def cancel_unadopted_prefetch_query(self, context):
        if context is not None:
            self._prefetch.backend.cancel_unadopted(context)

    @on_runtime
    def start_prefetch(
        self, token_ids: np.ndarray, options: Optional[PrefetchOptions] = None,
        namespace: Optional[List[str]] = None, dp_client_id: int = 0, *, prepared_prefix=None,
        query_context=None,
    ) -> PrefetchHandle:
        self.prefetch_capabilities()
        if self._runtime is None:
            raise RuntimeError("start the task engine before submitting prefetch")
        prepared_prefix = self._canonical_prepared_prefix(prepared_prefix, dp_client_id)
        return self._prefetch.start(
            token_ids, options or self._prefetch_options, namespace, dp_client_id,
            **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
            **({"query_context": query_context} if query_context is not None else {}),
        )

    @on_runtime
    def start_prefetch_report(
        self, token_ids, options=None, namespace=None, dp_client_id=0, *, prepared_prefix=None,
        query_context=None,
    ):
        from flexkv.prefetch.types import (PrefetchAdmissionResult, PrefetchAdmissionClosed,
                                          PrefetchSessionCapacityExhausted)
        try:
            handle = self.start_prefetch(
                token_ids, options, namespace, dp_client_id,
                **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
                **({"query_context": query_context} if query_context is not None else {}),
            )
        except PrefetchSessionCapacityExhausted:
            return PrefetchAdmissionResult("capacity_rejected")
        except PrefetchAdmissionClosed:
            return PrefetchAdmissionResult("other_rejected")
        return PrefetchAdmissionResult("admitted", handle)

    @on_runtime
    def progress_prefetch(
        self, handles: Sequence[PrefetchHandle], demand_handles: Sequence[PrefetchHandle] = (),
        include_storage_metrics: bool = False,
    ):
        self.prefetch_capabilities()
        self._prefetch.demand(demand_handles)
        # Converge before snapshotting: a query that finished since the last
        # tick would otherwise report "planning" here, costing the caller
        # another round trip plus a tick to learn its real outcome. Runs on the
        # runtime thread like tick(), so this adds no concurrency.
        self._prefetch.converge()
        if include_storage_metrics:
            return self._prefetch.progress_report(handles)
        return {h: self._prefetch.snapshot(h) for h in handles}

    @on_runtime
    def stop_prefetch(self, handle: PrefetchHandle, reason: str = "request_abort") -> PrefetchSnapshot:
        return self._prefetch.stop(handle, reason)

    @on_runtime
    def release_prefetch(self, handle: PrefetchHandle) -> None:
        self._prefetch.release(handle)

    def _runtime_wait(self, task_ids, timeout, completely=False):
        deadline = time.monotonic() + max(0, timeout)
        responses = {}
        pending = list(task_ids)
        while pending:
            current = self._runtime.call(
                self._wait_impl, pending, timeout=0,
                completely=completely, only_return_finished=True)
            responses.update(current)
            pending = [tid for tid in pending if tid not in current]
            if not pending:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                responses.update({tid: KVResponse(KVResponseStatus.TIMEOUT, tid, None) for tid in pending})
                break
            with self._runtime.changed:
                self._runtime.changed.wait(min(remaining, 0.01))
        return responses

    def shutdown(self) -> None:
        runtime = getattr(self, "_runtime", None)
        if runtime is not None:
            if runtime.error:
                raise RuntimeError("runtime failed: registered buffers retained") from runtime.error
            runtime.call(runtime.close_background)
            prefetch = getattr(self, "_prefetch", None)
            if prefetch is not None:
                runtime.call(prefetch.stop_all, "shutdown")
            deadline = time.monotonic() + 30
            while not runtime.call(lambda: (prefetch is None or prefetch.drained) and
                                   all(t.status != TaskStatus.RUNNING for t in self.tasks.values())):
                if time.monotonic() >= deadline:
                    raise TimeoutError("shutdown drain timed out; inflight buffers retained")
                with runtime.changed:
                    runtime.changed.wait(0.01)
            runtime.call(lambda: [self._cancel_task(tid) for tid in list(self.tasks)])
            if prefetch is not None:
                runtime.call(lambda: [prefetch.release(h) for h in list(prefetch.sessions)])
            runtime.stop()
            self._runtime = None
            backend = getattr(self, "_prefetch_backend", None)
            if backend is not None:
                backend.shutdown()
        super().shutdown()

    @on_runtime
    def get_async(self,
                  token_ids: np.ndarray,
                  slot_mapping: np.ndarray,
                  dp_client_id: int = 0,
                  token_mask: Optional[np.ndarray] = None,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None) -> Tuple[int, np.ndarray]:
        # self._sync_prefetch(token_ids, namespace)
        task_id, return_mask = self._get_match_impl(token_ids,
                                                    slot_mapping,
                                                    is_fake_slot_mapping=False,
                                                    token_mask=token_mask,
                                                    dp_client_id=dp_client_id,
                                                    task_id=task_id,
                                                    namespace=namespace)
        # trace get request
        self.tracer.trace_request(
            request_type="GET",
            request_id=task_id,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=token_mask,
            dp_client_id=dp_client_id
        )
        self._launch_task(task_id)
        return task_id, return_mask

    @on_runtime
    def put_async(self,
                  token_ids: np.ndarray,
                  slot_mapping: np.ndarray,
                  dp_client_id: int = 0,
                  token_mask: Optional[np.ndarray] = None,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None) -> Tuple[int, np.ndarray]:
        task_id, return_mask = self._put_match_impl(token_ids,
                                                    slot_mapping,
                                                    is_fake_slot_mapping=False,
                                                    token_mask=token_mask,
                                                    dp_client_id=dp_client_id,
                                                    task_id=task_id,
                                                    namespace=namespace)
        # trace put request
        self.tracer.trace_request(
            request_type="PUT",
            request_id=task_id,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=token_mask,
            dp_client_id=dp_client_id
        )
        self._launch_task(task_id)
        return task_id, return_mask

    def _wait_impl(self,
                   task_ids: List[int],
                   timeout: float = 20.0,
                   completely: bool = False,
                   only_return_finished: bool = False,
                   ) -> Dict[int, KVResponse]:
        return_responses = {}
        start_time = time.time()
        is_timeout = timeout == 0.0

        self._update_tasks(timeout=0)

        for task_id in task_ids:
            nvtx_range = nvtx.start_range(message=f"KVTask.wait[{task_id}]", color="red")
            while True:
                if task_id not in self.tasks:
                    flexkv_logger.error(f"task_id {task_id} not submitted into flexKV")
                    return_responses[task_id] = KVResponse(
                        status=KVResponseStatus.NOTFOUND,
                        task_id=task_id,
                        return_mask=None
                    )
                    break
                elif self.tasks[task_id].status == TaskStatus.UNREADY:
                    flexkv_logger.warning(f"task_id {task_id} is unready")
                    return_responses[task_id] = KVResponse(
                        status=KVResponseStatus.UNREADY,
                        task_id=task_id,
                        return_mask=None
                    )
                    break
                elif self.check_completed(task_id, completely=completely):
                    task = self.tasks[task_id]
                    return_responses[task_id] = KVResponse(
                        status=convert_to_response_status(task.status),
                        task_id=task_id,
                        return_mask=task.response_mask()
                    )
                    task.request_returned = True
                    if task.is_completed():
                        self._release_task(task_id)
                    break
                elif only_return_finished:
                    break
                elif time.time() - start_time > timeout:
                    is_timeout = True
                if is_timeout:
                    return_responses[task_id] = KVResponse(
                        status=KVResponseStatus.TIMEOUT,
                        task_id=task_id,
                        return_mask=None
                    )
                    break
                self._update_tasks(timeout=0.001)
            nvtx.end_range(nvtx_range)
        return return_responses

    @on_runtime
    def try_wait(self, task_ids: Union[int, List[int]]) -> Dict[int, KVResponse]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        nvtx.mark(f"try_wait task_ids: {task_ids}")
        # trace try_wait request
        self.tracer.trace_wait_request(
            wait_type="try_wait",
            task_ids=task_ids,
            timeout=None,  # try_wait doesn't have explicit timeout
            completely=False
        )
        return_responses = self._wait_impl(task_ids,
                                           completely=False,
                                           only_return_finished=True)
        return return_responses

    def wait(self,
             task_ids: Union[int, List[int]],
             timeout: float = 20.0,
             completely: bool = False) -> Dict[int, KVResponse]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        runtime = getattr(self, "_runtime", None)
        if runtime is not None and not runtime.is_owner:
            return self._runtime_wait(task_ids, timeout, completely)
        nvtx.push_range(f"wait task_ids: {task_ids}", color=get_nvtx_default_color())
        # trace wait request
        self.tracer.trace_wait_request(
            wait_type="wait",
            task_ids=task_ids,
            timeout=timeout,
            completely=completely
        )
        return_responses = self._wait_impl(task_ids, timeout, completely=completely)
        nvtx.pop_range()
        return return_responses

    def _sync_prefetch(self, token_ids: np.ndarray, namespace: Optional[List[str]] = None) -> None:
        if not self.prefetch_tasks:
            return
        prefetch_task_id = self.prefetch_tasks.get(self._gen_prefetch_key(token_ids, namespace), None)
        if prefetch_task_id is not None:
            start_time = time.time()
            self.wait([prefetch_task_id], completely=True)
            end_time = time.time()
            flexkv_logger.debug(f"sync prefetch task {prefetch_task_id} cost {(end_time - start_time) * 1000} ms")

    @on_runtime(inline=True)
    def get_match_with_prefetch(self, token_ids, handle, token_mask=None, namespace=None,
                               swa_aware=False, dp_client_id=0, task_id=-1, prepared_prefix=None,
                               count_only=False):
        """Seal speculative reads and pin a real GET; caller retires the source lease."""
        session = self._prefetch.sessions.get(handle)
        snapshot = None
        same_prefix = False
        if session is not None:
            context = session.context
            if getattr(context, "client_id", dp_client_id) != dp_client_id:
                raise ValueError("prefetch source belongs to another client")
            owned = getattr(context, "tokens", None)
            if owned is not None:
                end = min(len(owned), len(token_ids)) // self.cache_config.tokens_per_block * self.cache_config.tokens_per_block
                same_prefix = (tuple(getattr(context, "namespace", None) or ()) == tuple(namespace or ())
                               and np.array_equal(owned[:end], token_ids[:end]))
            snapshot = self._prefetch.stop(handle, "lookup")
        task_id, mask = self.get_match(
            token_ids=token_ids, token_mask=token_mask, cpu_only=True, namespace=namespace,
            swa_aware=swa_aware, dp_client_id=dp_client_id, task_id=task_id,
            **({"count_only": True} if count_only else {}),
            **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
        )
        if session is not None:
            snapshot = self._prefetch.snapshot(handle)
        spans = []
        usable_result = (self.tasks[task_id].return_mask
                         if count_only and task_id in self.tasks else mask)
        if isinstance(usable_result, PutTokenRange):
            if same_prefix and snapshot is not None and snapshot.lease_valid:
                page = self.cache_config.tokens_per_block
                for begin, end in snapshot.l3_loaded_spans:
                    begin = max((begin + page - 1) // page * page, usable_result.start)
                    end = min(end // page * page, usable_result.stop)
                    if end > begin:
                        spans.append((begin, end))
            return task_id, mask, tuple(spans)
        if same_prefix and snapshot is not None and snapshot.lease_valid and isinstance(usable_result, np.ndarray):
            page = self.cache_config.tokens_per_block
            usable = np.asarray(usable_result, dtype=np.bool_)
            for begin, end in snapshot.l3_loaded_spans:
                begin = (begin + page - 1) // page * page
                end = min(end, len(usable)) // page * page
                if end <= begin:
                    continue
                blocks = np.flatnonzero(usable[begin:end].reshape(-1, page).all(axis=1))
                for group in np.split(blocks, np.flatnonzero(np.diff(blocks) != 1) + 1):
                    if group.size:
                        spans.append((begin + int(group[0]) * page, begin + (int(group[-1]) + 1) * page))
        return task_id, mask, tuple(spans)

    @on_runtime(inline=True)
    def get_match(self,
                  token_ids: np.ndarray,
                  dp_client_id: int = 0,
                  token_mask: Optional[np.ndarray] = None,
                  cpu_only: bool = False,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None,
                  swa_aware: bool = False, prepared_prefix=None,
                  count_only: bool = False,
                  mamba_aware: bool = False) -> Tuple[int, np.ndarray]:
        """Match a prefix and build the load graph; return (task_id, return_mask).

        With ``swa_aware=True`` the Full-KV transfer is clamped to the reusable
        SWA window (``usable = min(full_hit, swa_hit)``) from the same single radix
        match: past that window the Full-KV bytes would feed stale KV to the
        SWA-layer attention. The SWA window is the trailing block of the returned
        mask (page-granular), which the caller reads directly — there is no
        separate SWA mask. ``swa_aware=False`` (default) is the plain path,
        untouched.
        """
        nvtx.push_range(f"get match: task_id={task_id}", color=get_nvtx_default_color())
        # self._sync_prefetch(token_ids, namespace)
        # Flush pending D2H completions so their insert-after callbacks run
        # before we check the radix tree.  Without this, blocks offloaded
        # between scheduler steps stay unmounted until the next try_wait call,
        # which comes too late (after get_match).
        self._update_tasks(timeout=0)
        if token_mask is None and not count_only:
            token_mask = np.ones_like(token_ids, dtype=bool)
        count = len(token_ids) if token_mask is None else int(np.count_nonzero(token_mask))
        fake_slot_mapping = (np.broadcast_to(np.int64(0), (count,))
                             if count_only else np.zeros_like(token_ids[token_mask]))
        result_task_id, return_mask = self._get_match_impl(token_ids,
                                                           fake_slot_mapping,
                                                           is_fake_slot_mapping=True,
                                                           token_mask=token_mask,
                                                           dp_client_id=dp_client_id,
                                                           cpu_only=cpu_only,
                                                           task_id=task_id,
                                                           namespace=namespace,
                                                           swa_aware=swa_aware,
                                                           prepared_prefix=prepared_prefix,
                                                           count_only=count_only,
                                                           **({"mamba_aware": True} if mamba_aware else {}))
        # trace get match request
        self.tracer.trace_request(
            request_type="GET_MATCH",
            request_id=result_task_id,
            token_ids=token_ids,
            slot_mapping=fake_slot_mapping,
            token_mask=token_mask,
            dp_client_id=dp_client_id
        )
        nvtx.pop_range()
        return result_task_id, return_mask

    def _get_match_impl(self,
                  token_ids: np.ndarray,
                  slot_mapping: np.ndarray,
                  dp_client_id: int,
                  is_fake_slot_mapping: bool = False,
                  token_mask: Optional[np.ndarray] = None,
                  cpu_only: bool = False,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None,
                  swa_aware: bool = False, prepared_prefix=None,
                  count_only: bool = False,
                  mamba_aware: bool = False) -> Tuple[int, np.ndarray]:
        if token_mask is None and not count_only:
            token_mask = np.ones_like(token_ids)
        if task_id == -1:
            task_id = self._gen_task_id()
        temp_cache_strategy = DEFAULT_CACHE_STRATEGY
        if cpu_only:
            temp_cache_strategy = CPUONLY_CACHE_STRATEGY
        prepared_sequence = (
            prepared_prefix.match(token_ids, self.cache_config.tokens_per_block, namespace)
            if prepared_prefix is not None else None
        )
        nvtx.push_range(f"get match: task_id={task_id}", color=get_nvtx_default_color())
        self.create_get_task(task_id=task_id,
                             token_ids=token_ids,
                             slot_mapping=slot_mapping,
                             dp_client_id=dp_client_id,
                             token_mask=token_mask,
                             is_fake_slot_mapping=is_fake_slot_mapping,
                             temp_cache_strategy=temp_cache_strategy,
                             namespace=namespace,
                             swa_aware=swa_aware,
                             **({"mamba_aware": True} if mamba_aware else {}),
                             **({"count_only": True} if count_only else {}),
                             **({"prepared_sequence": prepared_sequence} if prepared_sequence is not None else {}))
        if count_only and task_id not in self.tasks:
            nvtx.pop_range()
            return -1, 0
        self._process_empty_graph(task_id)
        nvtx.pop_range()
        result = self.tasks[task_id].return_mask
        if count_only:
            count = result.count if isinstance(result, PutTokenRange) else int(np.count_nonzero(result))
            if count == 0:
                self._cancel_task(task_id)
                return -1, 0
            return task_id, count
        return task_id, result

    @on_runtime
    def put_match(self,
                  token_ids: np.ndarray,
                  dp_client_id: int = 0,
                  token_mask: Optional[np.ndarray] = None,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None,
                  compact_result: bool = False,
                  prepared_prefix=None, mamba_aware: bool = False,
                  mamba_request_finished: Optional[bool] = None) -> Tuple[int, np.ndarray]:
        return self.put_match_batch([dict(
            token_ids=token_ids, token_mask=token_mask, task_id=task_id,
            namespace=namespace, compact_result=compact_result, prepared_prefix=prepared_prefix,
            **({"mamba_aware": True} if mamba_aware else {}),
            **({"mamba_request_finished": mamba_request_finished}
               if mamba_request_finished is not None else {}),
        )], dp_client_id=dp_client_id)[0][:2]

    @on_runtime
    def put_match_batch(self, requests: List[dict], dp_client_id: int = 0):
        """Reserve a batch atomically with respect to task ownership.

        Prefix hashing, namespace matching, allocator and plan callbacks remain
        the ordinary PUT path. No graph is launched until all matches succeed.
        """
        self._update_tasks(timeout=0)
        allocated = []
        results = []
        try:
            for request in requests:
                task_id = request.get("task_id", -1)
                if task_id < 0:
                    task_id = self._gen_task_id()
                if task_id in self.tasks:
                    raise ValueError(f"Task ID {task_id} already exists")
                allocated.append(task_id)
                tokens = request["token_ids"]
                mask = request.get("token_mask")
                compact = bool(request.get("compact_result", False))
                selected_count = len(tokens) if mask is None else int(np.count_nonzero(mask))
                slots = (np.broadcast_to(np.int64(0), (selected_count,))
                         if compact else np.zeros(selected_count, dtype=np.int64))
                result = self._put_match_impl(
                    tokens, slots, is_fake_slot_mapping=True,
                    token_mask=mask, dp_client_id=dp_client_id,
                    task_id=task_id, namespace=request.get("namespace"),
                    compact_result=compact,
                    **({"mamba_aware": True} if request.get("mamba_aware", False) else {}),
                    **({"prepared_prefix": request["prepared_prefix"]} if request.get("prepared_prefix") is not None else {}),
                    **({"mamba_request_finished": request["mamba_request_finished"]}
                       if "mamba_request_finished" in request else {}),
                )
                graph = self.tasks[result[0]].graph
                results.append((*result, graph is not None and graph.num_ops > 0))
                self.tracer.trace_request(
                    request_type="PUT_MATCH", request_id=result[0],
                    token_ids=tokens, slot_mapping=slots, token_mask=mask,
                    dp_client_id=dp_client_id,
                )
        except Exception as exc:
            failed = []
            for task_id in allocated:
                try:
                    self._cancel_task(task_id)
                except Exception as cleanup_error:
                    failed.append((task_id, str(cleanup_error)))
            if failed:
                raise StoreReservationError(
                    f"{exc}; reservation rollback failed: {failed}",
                    [task_id for task_id, _ in failed],
                ) from exc
            raise
        return results

    def _put_match_impl(self,
                        token_ids: np.ndarray,
                        slot_mapping: np.ndarray,
                        dp_client_id: int,
                        is_fake_slot_mapping: bool = False,
                        token_mask: Optional[np.ndarray] = None,
                        task_id: int = -1,
                        namespace: Optional[List[str]] = None,
                        compact_result: bool = False,
                        prepared_prefix=None, mamba_aware: bool = False,
                        mamba_request_finished: Optional[bool] = None) -> Tuple[int, np.ndarray]:
        prepared_sequence = None
        if prepared_prefix is not None:
            prepared_sequence = prepared_prefix.match(token_ids, self.cache_config.tokens_per_block, namespace)
            if prepared_sequence is None:
                raise ValueError("Prepared PUT prefix differs from tokens/page/namespace")
        if token_mask is None and not compact_result:
            token_mask = np.ones_like(token_ids)
        if task_id == -1:
            task_id = self._gen_task_id()
        nvtx.push_range(f"put match: task_id={task_id}", color=get_nvtx_default_color())
        self.create_put_task(task_id=task_id,
                             token_ids=token_ids,
                             slot_mapping=slot_mapping,
                             dp_client_id=dp_client_id,
                             token_mask=token_mask,
                             is_fake_slot_mapping=is_fake_slot_mapping,
                             namespace=namespace,
                             compact_result=compact_result,
                             **({"mamba_aware": True} if mamba_aware else {}),
                             **({"prepared_sequence": prepared_sequence} if prepared_sequence is not None else {}),
                             **({"mamba_request_finished": mamba_request_finished}
                                if mamba_request_finished is not None else {}))
        self._process_empty_graph(task_id)
        nvtx.pop_range()
        return task_id, self.tasks[task_id].return_mask

    @on_runtime
    def prefetch_async(self,
                       token_ids: np.ndarray,
                       dp_client_id: int = 0,
                       task_id: int = -1,
                       namespace: Optional[List[str]] = None,
                       swa_aware: bool = False) -> int:
        """Launch a prefetch task; return its task_id.

        The launch call is fire-and-forget: it publishes the plan and hands the
        graph to the transfer engine. Progress and usable-token accounting are
        polled later via ``try_wait``/``wait`` — ``KVResponse.return_mask`` is
        rewritten in ``_finalize_prefetch_return_mask`` to the reusable Full
        REMOTE2H length (clamped by deferred publish; for joint SWA only when
        Full+SWA both succeed, else 0). Callers that want that count should
        read ``sum(return_mask)`` on the response, not any launch-time value.
        Compute H2D still comes from a subsequent local ``get_match``. If that
        prefetch is still in flight, GET inherits its CPU dst blocks and does
        not issue a second DISK2H; LAYERWISE/H2D wait on the prefetch spans.
        """
        if task_id == -1:
            task_id = self._gen_task_id()
        nvtx.push_range(f"prefetch match: task_id={task_id}", color=get_nvtx_default_color())
        self.create_prefetch_task(
            task_id, token_ids, dp_client_id=dp_client_id, namespace=namespace, swa_aware=swa_aware
        )
        self._process_empty_graph(task_id)
        nvtx.pop_range()
        # trace prefetch async request
        self.tracer.trace_request(
            request_type="PREFETCH_ASYNC",
            request_id=task_id,
            token_ids=token_ids,
            slot_mapping=np.zeros_like(token_ids),
            token_mask=np.ones_like(token_ids),
            dp_client_id=dp_client_id
        )
        self._launch_task(task_id)
        return task_id

    def merge_to_batch_kvtask(self,
                              batch_id: int,
                              task_ids: List[int],
                              batch_task_type: TaskType,
                              layerwise_transfer: bool = False,
                              counter_id: int = 0) -> TransferOpGraph:
        op_callback_dict = {}
        task_end_op_ids = []
        callbacks = []
        transfer_graphs = []
        return_masks = []
        expected_type = TaskType.GET if batch_task_type == TaskType.BATCH_GET else TaskType.PUT
        for task_id in task_ids:
            assert self.tasks[task_id].task_type == expected_type, \
                f"only {expected_type.value} task can be launched as {batch_task_type.value}"
            transfer_graph = self.check_task_ready(task_id)
            if transfer_graph is not None and transfer_graph.num_ops > 0:
                transfer_graphs.append(transfer_graph)
                op_callback_dict.update(self.tasks[task_id].op_callback_dict)
                task_end_op_ids.append(self.tasks[task_id].task_end_op_id)
                callbacks.append(self.tasks[task_id].callback)
                return_masks.append(self.tasks[task_id].return_mask)
        # When layerwise is on, SWA (+ optional C4 state sidecars) always folds
        # into the fused LAYERWISE op via launch_swa_h2d_layer_ /
        # launch_swa_mg_h2d_layer_.
        batch_task_graph, task_end_op_id, op_callback_dict = merge_to_batch_graph(
            batch_id,
            transfer_graphs,
            task_end_op_ids,
            op_callback_dict,
            layerwise_transfer,
            counter_id,
        )
        self.tasks[batch_id] = KVTask(
            task_id=batch_id,
            token_ids=np.concatenate([self.tasks[task_id].token_ids for task_id in task_ids]),
            slot_mapping=np.concatenate([self.tasks[task_id].slot_mapping for task_id in task_ids]),
            token_mask=np.concatenate([self.tasks[task_id].token_mask for task_id in task_ids]),
            task_type=batch_task_type,
            task_end_op_id=task_end_op_id,
            task_end_op_finished=False,
            status=TaskStatus.READY,
            graph=batch_task_graph,
            return_mask=return_masks,
            callback=callbacks,
            op_callback_dict=op_callback_dict,
        )
        self.graph_to_task[batch_task_graph.graph_id] = batch_id
        if flexkv_logger.is_enabled_for(logging.INFO):
            operation = self._operation_name(batch_task_type)
            flexkv_logger.info(
                "[FlexKV-IO] operation=%s act=merge status=ready direction=%s "
                "child_task_ids=%s flexkv_batch_task_id=%d graph_id=%d "
                "mode=%s graph_ops=%d",
                operation,
                "H2D" if operation == "get" else "D2H",
                ",".join(str(task_id) for task_id in task_ids),
                batch_id,
                batch_task_graph.graph_id,
                "layerwise" if layerwise_transfer else "no-layerwise",
                batch_task_graph.num_ops,
            )
        for task_id in task_ids:
            child_task = self.tasks[task_id]
            if child_task.graph is not None:
                self.graph_to_task.pop(child_task.graph.graph_id, None)
            self.tasks.pop(task_id, None)
        return batch_task_graph

    @on_runtime
    def launch_tasks(self,
                    task_ids: List[int],
                    slot_mappings: List[np.ndarray],
                    swa_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
                    as_batch: bool = False,
                    batch_id: int = -1,
                    layerwise_transfer: bool = False,
                    counter_id: int = 0,
                    mamba_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
                    pp_slot_mappings: Optional[List[Optional[Dict[int, np.ndarray]]]] = None,
                    pp_mamba_slot_mappings: Optional[List[Optional[Dict[int, np.ndarray]]]] = None) -> List[int]:
        assert isinstance(slot_mappings[0], np.ndarray)
        # trace launch tasks
        self.tracer.trace_launch_tasks(task_ids, slot_mappings, as_batch)
        self.set_slot_mappings(
            task_ids, slot_mappings, swa_slot_mappings,
            **({"mamba_slot_mappings": mamba_slot_mappings}
               if mamba_slot_mappings is not None else {}),
            **({"pp_slot_mappings": pp_slot_mappings}
               if pp_slot_mappings is not None else {}),
            **({"pp_mamba_slot_mappings": pp_mamba_slot_mappings}
               if pp_mamba_slot_mappings is not None else {}))

        # Batch optimization: collect all transfer graphs first
        nvtx_range = nvtx.start_range(message=f"KVTaskEngine.launch_tasks batch={len(task_ids)}", color="blue")

        all_get = all(self.tasks[tid].task_type == TaskType.GET for tid in task_ids)
        all_put = all(self.tasks[tid].task_type == TaskType.PUT for tid in task_ids)
        held_prefetch = any(
            getattr(self.tasks[tid], "mamba_prefetch_hold", False) for tid in task_ids)
        pp_size = int(getattr(self.model_config, "pp_size", 1) or 1)
        if (len(task_ids) > 1 or layerwise_transfer) and as_batch and (all_get or all_put) and not held_prefetch:
            if batch_id == -1:
                batch_id = self._gen_task_id()
            if layerwise_transfer:
                if not GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer:
                    flexkv_logger.warning("layerwise transfer is not enabled")
                    layerwise_transfer = False
                elif not all_get:
                    flexkv_logger.warning("only support layerwise get")
                    layerwise_transfer = False
            batch_task_type = TaskType.BATCH_GET if all_get else TaskType.BATCH_PUT
            batch_task_graph = self.merge_to_batch_kvtask(
                batch_id, task_ids, batch_task_type, layerwise_transfer, counter_id
            )
            transfer_graphs = [batch_task_graph]
            self.tasks[batch_id].status = TaskStatus.RUNNING
            task_ids = [batch_id]
        else:
            transfer_graphs = []
            for task_id in task_ids:
                task = self.tasks[task_id]
                if getattr(task, "mamba_prefetch_hold", False):
                    # The DISK2H/REMOTE2H graph was submitted at lookup. A
                    # second submit would race the host buffer. PP>1 launches
                    # from launch_pp_stage_load; a single rank restores here.
                    if pp_size <= 1:
                        self.launch_pp_stage_load(
                            task_id, 0, np.asarray(task.slot_mapping),
                            mamba_slot_mapping=getattr(task, "mamba_slot_mapping", None),
                            layerwise_transfer=layerwise_transfer,
                            counter_id=counter_id,
                        )
                    continue
                transfer_graph = self.check_task_ready(task_id)
                if transfer_graph is not None and transfer_graph.num_ops > 0:
                    if all_put and not as_batch:
                        # PP store sidebands address the reservation, not the
                        # independently numbered transfer graph. Merged loads
                        # keep their existing producer/manifest protocol.
                        transfer_graph.stage_local_task_id = task_id
                    transfer_graphs.append(transfer_graph)

        # Submit all graphs in batch to reduce IPC overhead
        if transfer_graphs:
            for transfer_handle in self.transfer_handles:
                transfer_handle.submit_batch(transfer_graphs)

        nvtx.end_range(nvtx_range)
        return task_ids

    def _pp_release_op_callback(self, parent, key, original, *, expects_bitmap=False):
        from flexkv.cache.mamba_pipeline import staging_op_failed
        from flexkv.common.transfer import CompletionAwareCallback, invoke_op_callback

        engine = self

        def _cb(completed_op=None, expects_bitmap=expects_bitmap):
            if original is not None:
                invoke_op_callback(original, completed_op)
            ready_failed = parent._pp_release_gate.complete_key(
                key, failed=staging_op_failed(
                    completed_op, expects_bitmap=expects_bitmap))
            engine._account_pp_release(parent, *ready_failed)

        return CompletionAwareCallback(_cb)

    def _complete_pp_release_keys(self, parent) -> None:
        gate = getattr(parent, "_pp_release_gate", None)
        if gate is None:
            return
        for key in list(getattr(parent, "_pp_release_keys", ())):
            if key in gate.failed:
                continue
            ready, failed = gate.complete_key(key, failed=False)
            self._account_pp_release(parent, ready, failed)

    def _fail_pp_release_keys(self, parent) -> None:
        gate = getattr(parent, "_pp_release_gate", None)
        if gate is None:
            return
        for key in list(getattr(parent, "_pp_release_keys", ())):
            ready, failed = gate.complete_key(key, failed=True)
            self._account_pp_release(parent, ready, failed)

    def _arm_pp_layer_release(self, parent, child_task, pp_rank, stage_graph,
                              layerwise, counter_id) -> None:
        from flexkv.cache.mamba_pipeline import (
            build_pp_release_waves, stage_release_layout, staging_release_key,
        )
        from flexkv.common.pool import PoolId
        from flexkv.common.transfer import TransferType

        import numpy as np

        h2d_ops = [
            op for op in stage_graph._op_map.values()
            if op.transfer_type == TransferType.H2D
        ]
        full_ops = [op for op in h2d_ops if op.pool_id == PoolId.FULL_KV]
        mamba_ops = [op for op in h2d_ops if op.pool_id == PoolId.MAMBA]
        empty = np.empty(0, dtype=np.int64)

        def _cat(ops, attr):
            if not ops:
                return empty
            return np.concatenate([getattr(op, attr) for op in ops])

        staging_keys = [
            staging_release_key(op)
            for op in parent.graph._op_map.values()
            if op.transfer_type in (TransferType.REMOTE2H, TransferType.DISK2H)
        ]
        mamba_layers, num_layers = stage_release_layout(
            self.cache_config, self.model_config, int(pp_rank))
        dp_client_id = next((op.dp_client_id for op in h2d_ops), 0)
        waves = build_pp_release_waves(
            full_src=_cat(full_ops, "src_block_ids"),
            full_dst=_cat(full_ops, "dst_block_ids"),
            mamba_src=_cat(mamba_ops, "src_block_ids"),
            mamba_dst=_cat(mamba_ops, "dst_block_ids"),
            staging_keys=staging_keys,
            num_layers=num_layers,
            mamba_layers=mamba_layers,
            layerwise=bool(layerwise),
            counter_id=int(counter_id),
            pp_rank=int(pp_rank),
            dp_client_id=int(dp_client_id),
        )
        flexkv_logger.info(
            "[FlexKV-Mamba] mamba_layer_release pp_rank=%s num_layers=%s "
            "mamba_layers=%s waves=%s layerwise=%s keys=%s",
            int(pp_rank), int(num_layers), list(mamba_layers), len(waves),
            bool(layerwise), list(staging_keys),
        )
        info = {
            "task": child_task,
            "pending": set(),
            "inflight": set(),
            "failed": False,
            "layerwise": bool(layerwise),
            "finished": False,
        }
        parent._pp_release_children[int(pp_rank)] = info
        for wave in waves:
            wave.wave_id = self._next_pp_internal_task_id()
            info["pending"].add(wave.wave_id)
            ready, failed = parent._pp_release_gate.add(wave)
            self._account_pp_release(parent, ready, failed)
        self._maybe_finish_release_child(parent, int(pp_rank))

    def _next_pp_internal_task_id(self) -> int:
        nxt = getattr(self, "_pp_internal_task_id_counter", 1 << 29)
        while nxt in self.tasks:
            nxt += 1
        self._pp_internal_task_id_counter = nxt + 1
        return nxt

    def _account_pp_release(self, parent, ready, failed_waves) -> None:
        for wave in failed_waves:
            info = parent._pp_release_children.get(wave.pp_rank)
            if info is None:
                continue
            info["pending"].discard(wave.wave_id)
            info["failed"] = True
            self._maybe_finish_release_child(parent, wave.pp_rank)
        if not ready:
            return
        graphs = []
        for wave in ready:
            info = parent._pp_release_children.get(wave.pp_rank)
            if info is None:
                from flexkv.common.debug import log_hop
                log_hop(
                    "h2d_submit", op=wave.wave_id, detail=f"pp={wave.pp_rank} layer={wave.layer} status=no_child",
                )
                continue
            info["pending"].discard(wave.wave_id)
            info["inflight"].add(wave.wave_id)
            graphs.append(wave.graph)
        if not graphs:
            return
        from flexkv.common.debug import log_hop
        log_hop(
            "h2d_submit",
            detail=(
                f"waves={len(graphs)} types="
                f"{[next(iter(graph._op_map.values())).transfer_type.name for graph in graphs if graph._op_map]} "
                f"layers="
                f"{[getattr(next(iter(graph._op_map.values())), 'layer_id', None) for graph in graphs if graph._op_map]}"
            ),
        )
        for wave in ready:
            if parent._pp_release_children.get(wave.pp_rank) is None:
                continue
            self._register_release_wave_task(parent, wave)
        try:
            for transfer_handle in self.transfer_handles:
                transfer_handle.submit_batch(graphs)
        except Exception as exc:
            flexkv_logger.error(
                f"[FlexKV-PP-Load] layer release submit failed: {exc}", exc_info=True)
            for wave in ready:
                info = parent._pp_release_children.get(wave.pp_rank)
                if info is None:
                    continue
                info["failed"] = True
                if info["layerwise"]:
                    # A failed submit ACK does not prove the copy was never
                    # issued. Keep the wave in the drain barrier until its own
                    # completion or abort callback.
                    info["task"].cancel_requested = True
                    info["task"].transfer_failed = True
                    continue
                info["inflight"].discard(wave.wave_id)
                self._maybe_finish_release_child(parent, wave.pp_rank)
            raise

    def _register_release_wave_task(self, parent, wave) -> None:
        from flexkv.cache.cache_engine import TransferPlanHandle

        engine = self

        def _done() -> None:
            info = parent._pp_release_children.get(wave.pp_rank)
            if info is None:
                return
            task = engine.tasks.get(wave.wave_id)
            info["inflight"].discard(wave.wave_id)
            if task is not None and (task.transfer_failed or task.cancel_requested):
                info["failed"] = True
            engine._maybe_finish_release_child(parent, wave.pp_rank)

        def _abort() -> None:
            info = parent._pp_release_children.get(wave.pp_rank)
            if info is None:
                return
            info["inflight"].discard(wave.wave_id)
            info["failed"] = True
            engine._maybe_finish_release_child(parent, wave.pp_rank)

        task = KVTask(
            task_id=wave.wave_id,
            task_type=TaskType.GET,
            task_end_op_id=next(iter(wave.graph._op_map)),
            task_end_op_finished=False,
            status=TaskStatus.RUNNING,
            token_ids=parent.token_ids,
            slot_mapping=parent.slot_mapping,
            token_mask=parent.token_mask,
            graph=wave.graph,
            return_mask=parent.return_mask,
            callback=TransferPlanHandle(_done, _abort),
            op_callback_dict={},
        )
        task._pp_layerwise = bool(
            parent._pp_release_children[wave.pp_rank]["layerwise"])
        self.tasks[wave.wave_id] = task
        self.graph_to_task[wave.graph.graph_id] = wave.wave_id

    def _maybe_finish_release_child(self, parent, pp_rank) -> None:
        info = parent._pp_release_children.get(int(pp_rank))
        if info is None or info["finished"]:
            return
        if info["pending"] or info["inflight"]:
            return
        info["finished"] = True
        child = info["task"]
        if info["failed"]:
            child.transfer_failed = True
        if child.task_id in self.tasks:
            self._mark_completed(child.task_id)

    def _log_mamba_prefetch_commit(self, task, session, plan) -> None:
        if getattr(task, "_mamba_prefetch_commit_logged", False):
            return
        task._mamba_prefetch_commit_logged = True
        keep = bool(session.keeps_snapshot(plan.committed))
        retreat = "none" if plan.wait_for_reads or keep else "cpu_checkpoint"
        flexkv_logger.info(
            "[FlexKV-Mamba] mamba_prefetch_commit task=%s policy=%s reason=%s "
            "full=%s mamba=%s lookup_mamba=%s cpu_mamba=%s wait_reads=%s "
            "keep_snapshot=%s retreat=%s",
            task.task_id,
            session.config.prefetch_policy,
            plan.committed.reason,
            plan.committed.full_blocks,
            plan.committed.mamba_blocks,
            session.lookup.mamba_blocks,
            session.lookup.cpu_mamba_blocks,
            plan.wait_for_reads,
            keep,
            retreat,
        )

    def _prepare_mamba_pp_prefetch(self, parent, slot_mapping) -> None:
        """Decide whether PP stages copy the in-flight snapshot or the CPU checkpoint.

        The host reads were submitted at lookup. This does not submit them again.
        """
        from flexkv.cache.mamba_pipeline import plan_prefetch_launch

        session = getattr(parent, "mamba_prefetch_session", None)
        if session is None:
            parent.mamba_prefetch_hold = False
            return
        plan = plan_prefetch_launch(session)
        self._log_mamba_prefetch_commit(parent, session, plan)
        can_restore = bool(session.host_full_blocks) and session.reservation_slot is not None
        if (plan.wait_for_reads or session.keeps_snapshot(plan.committed)) and can_restore:
            parent._mamba_pp_gate_h2d = True
            if getattr(parent, "_pp_staging_state", None) is None:
                parent._pp_staging_state = "done"
            self._chain_mamba_prefetch_release(parent)
            self._arm_mamba_prefetch_release(parent)
            return
        committed_blocks = int(plan.committed.mamba_blocks)
        if committed_blocks > 0:
            old_callbacks = dict(parent.op_callback_dict or {})
            old_graph = parent.graph
            self._settle_mamba_prefetch(parent, slot_mapping)
            if old_graph is not None and old_graph is not parent.graph:
                self.graph_to_task[old_graph.graph_id] = parent.task_id
                parent._mamba_prefetch_read_graph_id = old_graph.graph_id
            parent.op_callback_dict.update(old_callbacks)
        else:
            self._replace_prefetch_graph_empty(parent)
        # Disk completion must not finish the GET while stages are still
        # draining, and it must not be launched a second time.
        parent.mamba_prefetch_hold = True
        parent._mamba_pp_gate_h2d = False
        if getattr(parent, "_pp_staging_state", None) is None:
            parent._pp_staging_state = "done"
        self._arm_mamba_prefetch_release(parent)

    def _replace_prefetch_graph_empty(self, parent) -> None:
        old = parent.graph
        old_callbacks = dict(parent.op_callback_dict or {})
        empty = TransferOpGraph.create_empty_graph()
        if old is not None:
            self.graph_to_task[old.graph_id] = parent.task_id
            parent._mamba_prefetch_read_graph_id = old.graph_id
        parent.graph = empty
        parent.op_callback_dict = old_callbacks

    def _chain_mamba_prefetch_release(self, parent) -> None:
        """Point the already-submitted read callbacks at the H2D release gate."""
        if getattr(parent, "_mamba_release_chained", False):
            return
        from flexkv.cache.mamba_pipeline import LayerReleaseGate, staging_release_key
        from flexkv.common.transfer import TransferType

        parent._mamba_release_chained = True
        if getattr(parent, "_pp_release_gate", None) is None:
            parent._pp_release_gate = LayerReleaseGate()
            parent._pp_release_keys = set()
            parent._pp_release_children = {}
        session = parent.mamba_prefetch_session
        wrapped = {}
        reads_done = bool(getattr(parent, "_mamba_prefetch_reads_done", False))
        for op_id, op in list(parent.graph._op_map.items()):
            if op.transfer_type not in (TransferType.DISK2H, TransferType.REMOTE2H):
                continue
            key = staging_release_key(op)
            parent._pp_release_keys.add(key)
            expects = (
                op.mooncake_store_block_hashes is not None
                or op.mooncake_store_swa_block_hashes is not None)
            wrapped[op_id] = self._pp_release_op_callback(
                parent, key, parent.op_callback_dict.get(op_id), expects_bitmap=expects)
            already_finished = reads_done or (
                session.submitted and op_id not in session.outstanding)
            if already_finished:
                failed = False
                if not reads_done and key == "state":
                    failed = not session.progress.state_ready
                elif (not reads_done and session.progress.failed
                        and session.progress.staged_full_blocks <= 0):
                    failed = True
                ready, failed_waves = parent._pp_release_gate.complete_key(key, failed=failed)
                self._account_pp_release(parent, ready, failed_waves)
        parent.op_callback_dict.update(wrapped)
        parent._mamba_staging_keys = {
            op_id: staging_release_key(op)
            for op_id, op in parent.graph._op_map.items()
            if op.transfer_type in (TransferType.DISK2H, TransferType.REMOTE2H)
        }
        registry = getattr(self, "_mamba_read_ops", None)
        if registry is None:
            registry = self._mamba_read_ops = {}
        for op_id in parent._mamba_staging_keys:
            registry[int(op_id)] = parent.task_id

    def _release_prefetch_read_by_op(self, completed_op) -> None:
        registry = getattr(self, "_mamba_read_ops", None)
        if not registry or completed_op.op_id == -1:
            return
        task_id = registry.get(completed_op.op_id)
        if task_id is None and hasattr(completed_op.op_id, "__int__"):
            task_id = registry.get(int(completed_op.op_id))
        task = None if task_id is None else self.tasks.get(task_id)
        if task is None:
            return
        self._note_prefetch_read_completion(task, completed_op)

    def _note_prefetch_read_completion(self, task, completed_op) -> None:
        """Open the per-layer gate from the read completion itself.

        The chained callback is easy to miss: the op id on the completion can
        fail the dict lookup, or the callback can run before any wave exists.
        The staging-key map is fixed when the gate is armed.
        """
        gate = getattr(task, "_pp_release_gate", None)
        keys = getattr(task, "_mamba_staging_keys", None)
        if gate is None or not keys:
            return
        op_id = completed_op.op_id
        key = keys.get(op_id)
        if key is None and hasattr(op_id, "__int__"):
            key = keys.get(int(op_id))
        if key is None:
            kind = getattr(completed_op, "transfer_type", None)
            kind = getattr(kind, "value", kind)
            if kind in ("DISK2H", "REMOTE2H"):
                from flexkv.common.debug import log_hop
                log_hop(
                    "task_release", graph=getattr(completed_op, "graph_id", None),
                    op=op_id, type=kind, detail="key_missing",
                )
            return
        from flexkv.cache.mamba_pipeline import staging_op_failed
        graph_op = getattr(getattr(task, "graph", None), "_op_map", {}).get(op_id)
        if graph_op is None and hasattr(op_id, "__int__"):
            graph_op = getattr(getattr(task, "graph", None), "_op_map", {}).get(int(op_id))
        expects = False
        if graph_op is not None:
            expects = (
                graph_op.mooncake_store_block_hashes is not None
                or graph_op.mooncake_store_swa_block_hashes is not None)
        failed = staging_op_failed(completed_op, expects_bitmap=expects)
        # A false failure sticks in the gate and drops every layer that needs
        # this read, including a full-only layer whose eventfd never posts.
        if not failed and key in gate.failed:
            gate.failed.discard(key)
        from flexkv.common.debug import log_hop
        log_hop(
            "task_release", graph=getattr(completed_op, "graph_id", None),
            op=op_id, type=key, detail=f"task={task.task_id} failed={failed}",
        )
        ready, failed_waves = gate.complete_key(key, failed=failed)
        self._account_pp_release(task, ready, failed_waves)

    def _open_prefetch_release_keys(self, parent) -> None:
        """Release H2D for reads that already finished.

        The transfer completion can arrive before PP launch chains the
        callbacks. The gate then has to learn about those reads from the
        graph-completion flag, or the layer eventfd never gets its token.
        """
        gate = getattr(parent, "_pp_release_gate", None)
        if gate is None:
            return
        ready_all = []
        failed_all = []
        for key in list(getattr(parent, "_pp_release_keys", ())):
            if key in gate.completed or key in gate.failed:
                continue
            ready, failed = gate.complete_key(key, failed=False)
            ready_all.extend(ready)
            failed_all.extend(failed)
        if ready_all or failed_all:
            self._account_pp_release(parent, ready_all, failed_all)

    def _mamba_prefetch_h2d_graph(self, parent, pp_rank, slot_mapping, mamba_slot_mapping,
                                  layerwise_transfer=False):
        """H2D from the reserved host snapshot. Destinations are bound per stage."""
        from flexkv.common.pool import PoolId
        from flexkv.common.transfer import TransferOp, TransferType

        session = parent.mamba_prefetch_session
        graph = TransferOpGraph.create_empty_graph()
        gpu = self.cache_engine.slot_mapping_to_block_ids(
            np.asarray(slot_mapping), self.cache_config.tokens_per_block)
        host = np.asarray(session.host_full_blocks, dtype=np.int64)
        gpu = np.asarray(gpu, dtype=np.int64)
        count = int(min(host.size, gpu.size))
        dp_client_id = next((op.dp_client_id for op in parent.graph._op_map.values()), 0)
        if count > 0:
            graph.add_transfer_op(TransferOp(
                graph_id=graph.graph_id,
                transfer_type=TransferType.H2D,
                src_block_ids=host[:count],
                dst_block_ids=np.full(count, -1, dtype=np.int64),
                dp_client_id=dp_client_id,
                pool_id=PoolId.FULL_KV,
                target_pp_rank=int(pp_rank),
            ))
        mamba_blocks = int(session.lookup.mamba_blocks)
        state = False
        if (session.reservation_slot is not None and mamba_slot_mapping is not None
                and count >= mamba_blocks and mamba_blocks > 0):
            graph.add_transfer_op(TransferOp(
                graph_id=graph.graph_id,
                transfer_type=TransferType.H2D,
                src_block_ids=np.asarray([session.reservation_slot], dtype=np.int64),
                dst_block_ids=np.full(1, -1, dtype=np.int64),
                dp_client_id=dp_client_id,
                pool_id=PoolId.MAMBA,
                target_pp_rank=int(pp_rank),
            ))
            state = True
        flexkv_logger.info(
            "[FlexKV-Mamba] mamba_restore_h2d task=%s pp_rank=%s full_blocks=%s "
            "state=%s layerwise=%s",
            parent.task_id, int(pp_rank), count, state, bool(layerwise_transfer),
        )
        return graph

    def _arm_mamba_prefetch_release(self, parent) -> None:
        if getattr(parent, "_mamba_prefetch_release_armed", False):
            return
        parent._mamba_prefetch_release_armed = True
        previous = parent.callback
        session = getattr(parent, "mamba_prefetch_session", None)
        read_id = getattr(parent, "_mamba_prefetch_read_graph_id", None)
        engine = self

        def _release(previous=previous, session=session, read_id=read_id):
            try:
                engine._release_mamba_prefetch_buffers(session)
            finally:
                if read_id is not None:
                    current = engine.graph_to_task.get(read_id)
                    if current == parent.task_id:
                        engine.graph_to_task.pop(read_id, None)
                if previous is not None:
                    invoke_op_callback(previous)

        parent.callback = _release

    def _release_mamba_prefetch_buffers(self, session) -> None:
        if session is None or getattr(session, "_pp_buffers_released", False):
            return
        session._pp_buffers_released = True
        committed = session.commit()
        keep = bool(session.keeps_snapshot(committed))

        def _free_kept(session=session):
            resources = getattr(session, "_resources", None)
            planner = getattr(resources, "planner", None)
            if planner is None:
                return
            cpu = planner.cpu_cache_engine
            if session.reservation_slot is not None:
                cpu._free_mamba_slot(session.reservation_slot)
                session.reservation_slot = None
            if session.reservation_blocks:
                cpu.recycle(np.asarray(session.reservation_blocks, dtype=np.int64))
                session.reservation_blocks = ()
                session.host_full_blocks = ()

        if session.outstanding:
            if keep:
                session._after_reclaim = _free_kept
            session.release_uncommitted(committed)
            return
        session.release_uncommitted(committed)
        if keep:
            _free_kept()

    @on_runtime
    def launch_pp_stage_load(
        self,
        parent_task_id: int,
        pp_rank: int,
        slot_mapping: np.ndarray,
        mamba_slot_mapping: Optional[np.ndarray] = None,
        layerwise_transfer: bool = False,
        counter_id: int = 0,
    ) -> int:
        """Launch a stage-local restore, optionally using the shared layerwise path.

        Each PP stage calls this AFTER allocating its own GPU FULL pages and KDA state slot.
        The parent GET task's CPU/Mamba read pins stay alive until all ``pp_size`` stages
        have completed their stage-local H2D transfers.
        """
        from flexkv.cache.cache_engine import TransferPlanHandle
        from flexkv.common.pool import PoolId
        from flexkv.common.transfer import LayerwiseTransferOp, TransferOp

        parent = self.tasks.get(parent_task_id)
        if parent is None:
            raise ValueError(f"Parent GET task {parent_task_id} not found")
        if parent.task_type != TaskType.GET:
            raise ValueError(f"launch_pp_stage_load requires a GET task, got {parent.task_type}")
        pp_size = int(self.model_config.pp_size)
        if pp_rank < 0 or pp_rank >= pp_size:
            raise ValueError(f"pp_rank={pp_rank} out of range for pp_size={pp_size}")
        if parent.graph is None:
            if getattr(parent, "_pp_stage_aborted", False):
                raise RuntimeError(f"Parent GET task {parent_task_id} aborted")
            raise ValueError(f"Parent GET task {parent_task_id} has already drained")
        if layerwise_transfer:
            if not GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer:
                raise ValueError("Layerwise transfer is not enabled")
            if int(getattr(self.model_config, "nnodes", 1)) != 1:
                raise ValueError("Layerwise PP restore requires a single node")
            if counter_id < 0:
                raise ValueError("Layerwise counter_id must be non-negative")
            # Direct REMOTE2H inside a layerwise op is still rejected. The
            # release path stages that read on the shared host, then submits
            # per-layer H2D once those bytes arrive.
            remote_staged = any(
                op.transfer_type == TransferType.REMOTE2H
                for op in parent.graph._op_map.values())
            if remote_staged and not bool(getattr(
                    self.cache_config, "enable_mamba_layerwise_h2d_release", False)):
                raise ValueError("Mamba layerwise remote restore is not supported")

        # Validate and bind this stage before starting staging DMA or claiming
        # its place in the parent's drain barrier. Other stages need not exist yet.
        h2d_source = parent.graph
        if getattr(parent, "mamba_prefetch_hold", False):
            if not getattr(parent, "_mamba_pp_prepared", False):
                self._prepare_mamba_pp_prefetch(parent, np.asarray(slot_mapping))
                parent._mamba_pp_prepared = True
            if getattr(parent, "_mamba_pp_gate_h2d", False):
                # Host reads are already submitted. This stage only contributes
                # the H2D from those buffers, gated on each side's own read.
                h2d_source = self._mamba_prefetch_h2d_graph(
                    parent, pp_rank, slot_mapping, mamba_slot_mapping, layerwise_transfer)
            else:
                # A timeout or a kept CPU checkpoint replaced the read graph.
                h2d_source = parent.graph
        stage_graph = TransferOpGraph.create_empty_graph()
        last_op_id = -1
        mamba_config = getattr(self.cache_config, "mamba", None)
        has_stage_mamba = not (
            mamba_config is not None and mamba_config.has_pp_stage_layout
            and not mamba_config.pp_stage_layer_groups(pp_rank))
        for orig_op_id in h2d_source._gpu_transfer_op_id:
            orig_op = h2d_source._op_map[orig_op_id]
            if orig_op.transfer_type != TransferType.H2D:
                continue
            if orig_op.pool_id == PoolId.MAMBA and not has_stage_mamba:
                continue
            cloned = TransferOp(
                graph_id=stage_graph.graph_id,
                transfer_type=orig_op.transfer_type,
                src_block_ids=orig_op.src_block_ids.copy(),
                dst_block_ids=orig_op.dst_block_ids.copy(),
                dp_client_id=orig_op.dp_client_id,
                pool_id=orig_op.pool_id,
                gpu_bind_offset=orig_op.gpu_bind_offset,
                src_is_staged=orig_op.src_is_staged,
                layer_id=orig_op.layer_id,
                layer_granularity=orig_op.layer_granularity,
                target_pp_rank=int(pp_rank),
            )
            stage_graph.add_transfer_op(cloned)
            last_op_id = cloned.op_id
        graph_ids = self.cache_engine.slot_mapping_to_block_ids(
            np.asarray(slot_mapping), self.cache_config.tokens_per_block)
        mamba_slots = None
        if mamba_slot_mapping is not None and has_stage_mamba:
            mamba_slots = np.asarray(mamba_slot_mapping)
            if (mamba_slots.dtype != np.int64 or mamba_slots.ndim != 1
                    or np.any(mamba_slots < 0)):
                raise ValueError(f"Invalid Mamba slot mapping for pp_rank={pp_rank}")
        stage_graph.set_gpu_blocks(graph_ids, mamba_gpu_slots=mamba_slots)
        release_h2d = bool(getattr(
            self.cache_config, "enable_mamba_layerwise_h2d_release", False)) or bool(
            getattr(parent, "_mamba_pp_gate_h2d", False))
        parent_staging = [
            op for op in parent.graph._op_map.values()
            if op.transfer_type in (TransferType.REMOTE2H, TransferType.DISK2H)
        ]
        if layerwise_transfer and not (release_h2d and parent_staging):
            if stage_graph.num_ops:
                stage_graph, last_op_id, _ = merge_to_batch_graph(
                    parent_task_id, [stage_graph], [last_op_id], {},
                    layerwise_transfer=True, counter_id=counter_id)
            else:
                empty = np.empty(0, dtype=np.int64)
                ready = LayerwiseTransferOp(
                    graph_id=stage_graph.graph_id,
                    src_block_ids_h2d=empty, dst_block_ids_h2d=empty,
                    dp_client_id=next((op.dp_client_id for op in
                                       parent.graph._op_map.values()), 0),
                    target_pp_rank=int(pp_rank), counter_id=counter_id)
                stage_graph.add_transfer_op(ready)
                last_op_id = ready.op_id

        def _next_pp_internal_task_id() -> int:
            nxt = getattr(self, "_pp_internal_task_id_counter", 1 << 29)
            while nxt in self.tasks:
                nxt += 1
            self._pp_internal_task_id_counter = nxt + 1
            return nxt

        def _maybe_finalize_parent() -> None:
            rem = getattr(parent, "_pp_stage_remaining", None)
            if (rem or getattr(parent, "_pp_stage_inflight", set())
                    or getattr(parent, "_pp_staging_state", "done") == "running"):
                return
            if parent.status in (TaskStatus.RUNNING, TaskStatus.CANCELLED):
                if getattr(parent, "_pp_stage_failed", False):
                    parent.status = TaskStatus.FAILED
                elif getattr(parent, "_pp_stage_aborted", False):
                    parent.status = TaskStatus.CANCELLED
                else:
                    parent.status = TaskStatus.COMPLETED
                if parent.callback is not None:
                    cb = parent.callback
                    parent.callback = None
                    invoke_op_callback(cb)
                parent.request_returned = True
                if parent.graph is not None:
                    self.graph_to_task.pop(parent.graph.graph_id, None)
                parent.shed_heavy_resources()
                if hasattr(self, "_terminal_tasks"):
                    self._terminal_tasks[parent_task_id] = time.monotonic()

        remaining = getattr(parent, "_pp_stage_remaining", None)
        if remaining is None:
            remaining = set(range(pp_size))
            parent._pp_stage_remaining = remaining
            parent._pp_stage_launched = set()
            if parent.status != TaskStatus.CANCELLED:
                parent.status = TaskStatus.RUNNING
        if getattr(parent, "_pp_stage_aborted", False) or parent.status == TaskStatus.CANCELLED:
            remaining.discard(pp_rank)
            _maybe_finalize_parent()
            reason = getattr(parent, "_pp_stage_abort_reason", "cancelled")
            raise RuntimeError(f"Parent GET task {parent_task_id} aborted: {reason}")
        if pp_rank in parent._pp_stage_launched:
            raise ValueError(f"pp_rank={pp_rank} already launched for task {parent_task_id}")
        parent._pp_stage_launched.add(pp_rank)

        # If the parent GET plan pulls from L3 (REMOTE2H / DISK2H), execute those
        # staging reads once on the shared host CPU pool before dispatching any
        # per-stage H2D graph.
        staging_ops = [
            op for op in parent.graph._op_map.values()
            if op.transfer_type in (TransferType.REMOTE2H, TransferType.DISK2H)
        ]
        if release_h2d and staging_ops and getattr(parent, "_pp_release_gate", None) is None:
            from flexkv.cache.mamba_pipeline import LayerReleaseGate
            parent._pp_release_gate = LayerReleaseGate()
            parent._pp_release_keys = set()
            parent._pp_release_children = {}
        if staging_ops and getattr(parent, "_pp_staging_state", None) is None:
            parent._pp_staging_state = "running"
            parent._pp_waiting_stage_loads = []
            staging_graph = TransferOpGraph.create_empty_graph()
            staging_op_callbacks: Dict[int, Callable] = {}
            last_staging_op_id = -1
            for orig_op in staging_ops:
                cloned_staging = TransferOp(
                    graph_id=staging_graph.graph_id,
                    transfer_type=orig_op.transfer_type,
                    src_block_ids=orig_op.src_block_ids.copy(),
                    dst_block_ids=orig_op.dst_block_ids.copy(),
                    dp_client_id=orig_op.dp_client_id,
                    pool_id=orig_op.pool_id,
                    mooncake_store_block_hashes=(
                        orig_op.mooncake_store_block_hashes.copy()
                        if orig_op.mooncake_store_block_hashes is not None else None
                    ),
                    mooncake_store_swa_block_hashes=(
                        list(orig_op.mooncake_store_swa_block_hashes)
                        if orig_op.mooncake_store_swa_block_hashes is not None else None
                    ),
                )
                cloned_staging.layer_id = orig_op.layer_id
                cloned_staging.layer_granularity = orig_op.layer_granularity
                cloned_staging.h2d_release_pool = getattr(orig_op, "h2d_release_pool", None)
                cloned_staging.release_num_layers = int(getattr(orig_op, "release_num_layers", 0) or 0)
                cloned_staging.release_layers = tuple(getattr(orig_op, "release_layers", ()) or ())
                staging_graph.add_transfer_op(cloned_staging)
                original_cb = parent.op_callback_dict.get(orig_op.op_id)
                if release_h2d:
                    from flexkv.cache.mamba_pipeline import staging_release_key
                    key = staging_release_key(cloned_staging)
                    parent._pp_release_keys.add(key)
                    expects_bitmap = (
                        cloned_staging.mooncake_store_block_hashes is not None
                        or cloned_staging.mooncake_store_swa_block_hashes is not None)
                    staging_op_callbacks[cloned_staging.op_id] = self._pp_release_op_callback(
                        parent, key, original_cb, expects_bitmap=expects_bitmap)
                elif original_cb is not None:
                    staging_op_callbacks[cloned_staging.op_id] = original_cb
                last_staging_op_id = cloned_staging.op_id

            staging_task_id = _next_pp_internal_task_id()

            def _on_staging_abort() -> None:
                if getattr(parent, "_pp_staging_state", None) != "running":
                    return
                parent._pp_staging_state = "failed"
                parent._pp_stage_aborted = True
                parent._pp_stage_failed = True
                if not getattr(parent, "_pp_stage_abort_reason", None):
                    parent._pp_stage_abort_reason = "L3 staging transfer failed"
                staging_task.request_returned = True
                waiting = list(getattr(parent, "_pp_waiting_stage_loads", []))
                parent._pp_waiting_stage_loads = []
                for pending_child, pending_graph, pending_done in waiting:
                    self.graph_to_task.pop(pending_graph.graph_id, None)
                    pending_child.status = TaskStatus.FAILED
                    pending_child.transfer_failed = True
                    pending_done()
                self._fail_pp_release_keys(parent)
                _maybe_finalize_parent()

            def _on_staging_done() -> None:
                if getattr(parent, "_pp_staging_state", None) != "running":
                    return
                if (staging_task.transfer_failed
                        or staging_task.cancel_requested
                        or getattr(parent, "_pp_stage_aborted", False)):
                    _on_staging_abort()
                    return
                parent._pp_staging_state = "done"
                staging_task.request_returned = True
                if getattr(parent, "_pp_release_gate", None) is not None:
                    self._complete_pp_release_keys(parent)
                    _maybe_finalize_parent()
                    return
                waiting = list(getattr(parent, "_pp_waiting_stage_loads", []))
                parent._pp_waiting_stage_loads = []
                graphs_to_submit = [g for _, g, _ in waiting]
                if graphs_to_submit:
                    try:
                        for transfer_handle in self.transfer_handles:
                            transfer_handle.submit_batch(graphs_to_submit)
                    except Exception as exc:
                        flexkv_logger.error(
                            f"[FlexKV-PP-Load] parent_task={parent_task_id} H2D submit_batch failed: {exc}",
                            exc_info=True,
                        )
                        parent._pp_staging_state = "failed"
                        parent._pp_stage_aborted = True
                        parent._pp_stage_failed = True
                        if not getattr(parent, "_pp_stage_abort_reason", None):
                            parent._pp_stage_abort_reason = f"H2D submit failed: {exc}"
                        for pending_child, pending_graph, pending_done in waiting:
                            if getattr(pending_child, "_pp_layerwise", False):
                                # A failed submit ACK does not prove that DMA
                                # was never issued. Keep the drain barrier.
                                pending_child.cancel_requested = True
                                pending_child.transfer_failed = True
                                continue
                            self.graph_to_task.pop(pending_graph.graph_id, None)
                            pending_child.status = TaskStatus.FAILED
                            pending_child.transfer_failed = True
                            pending_done()
                _maybe_finalize_parent()

            staging_task = KVTask(
                task_id=staging_task_id,
                task_type=TaskType.GET,
                task_end_op_id=last_staging_op_id,
                task_end_op_finished=False,
                status=TaskStatus.RUNNING,
                token_ids=parent.token_ids,
                slot_mapping=parent.slot_mapping,
                token_mask=parent.token_mask,
                graph=staging_graph,
                return_mask=parent.return_mask,
                callback=TransferPlanHandle(_on_staging_done, _on_staging_abort),
                op_callback_dict=staging_op_callbacks,
            )
            self.tasks[staging_task_id] = staging_task
            self.graph_to_task[staging_graph.graph_id] = staging_task_id
            flexkv_logger.info(
                f"[FlexKV-PP-Load] parent_task={parent_task_id} launched L3 staging_task={staging_task_id} "
                f"ops={staging_graph.num_ops}"
            )
            try:
                for transfer_handle in self.transfer_handles:
                    transfer_handle.submit_batch([staging_graph])
            except Exception as exc:
                if layerwise_transfer:
                    staging_task.cancel_requested = True
                    parent._pp_stage_aborted = parent._pp_stage_failed = True
                    parent._pp_stage_abort_reason = f"Staging launch is unconfirmed: {exc}"
                    remaining.discard(pp_rank)
                    raise
                self.graph_to_task.pop(staging_graph.graph_id, None)
                self.tasks.pop(staging_task_id, None)
                staging_task.status = TaskStatus.FAILED
                staging_task.transfer_failed = True
                staging_task.request_returned = True
                if not getattr(parent, "_pp_stage_abort_reason", None):
                    parent._pp_stage_abort_reason = f"L3 staging submit failed: {exc}"
                _on_staging_abort()
                remaining.discard(pp_rank)
                _maybe_finalize_parent()
                raise

        child_task_id = _next_pp_internal_task_id()
        if not hasattr(parent, "_pp_stage_inflight"):
            parent._pp_stage_inflight = set()
        parent._pp_stage_inflight.add(pp_rank)

        def _on_stage_abort() -> None:
            parent._pp_stage_inflight.discard(pp_rank)
            parent._pp_stage_aborted = True
            parent._pp_stage_failed = True
            if not getattr(parent, "_pp_stage_abort_reason", None):
                parent._pp_stage_abort_reason = f"pp_rank={pp_rank} H2D failed"
            rem = getattr(parent, "_pp_stage_remaining", None)
            if rem is not None:
                rem.discard(pp_rank)
                _maybe_finalize_parent()

        def _on_stage_done() -> None:
            parent._pp_stage_inflight.discard(pp_rank)
            if child_task.transfer_failed or child_task.cancel_requested:
                _on_stage_abort()
                return
            rem = getattr(parent, "_pp_stage_remaining", None)
            if rem is not None:
                rem.discard(pp_rank)
                _maybe_finalize_parent()

        child_task = KVTask(
            task_id=child_task_id,
            task_type=TaskType.GET,
            task_end_op_id=last_op_id,
            task_end_op_finished=False,
            status=TaskStatus.RUNNING,
            token_ids=parent.token_ids,
            slot_mapping=np.asarray(slot_mapping),
            token_mask=parent.token_mask,
            graph=stage_graph,
            return_mask=parent.return_mask,
            callback=TransferPlanHandle(_on_stage_done, _on_stage_abort),
            op_callback_dict={},
            mamba_slot_mapping=mamba_slots,
        )
        child_task._pp_layerwise = layerwise_transfer
        self.tasks[child_task_id] = child_task
        self.graph_to_task[stage_graph.graph_id] = child_task_id

        flexkv_logger.info(
            f"[FlexKV-PP-Load] parent_task={parent_task_id} pp_rank={pp_rank} -> "
            f"stage_task={child_task_id} mamba_slot={mamba_slots.tolist() if mamba_slots is not None else None} "
            f"full_slots[:4]={np.asarray(slot_mapping)[:4].tolist()} "
            f"staging_state={getattr(parent, '_pp_staging_state', 'none')}"
        )
        if release_h2d and staging_ops:
            self._arm_pp_layer_release(
                parent, child_task, pp_rank, stage_graph,
                layerwise_transfer, counter_id)
            return child_task_id
        if stage_graph.num_ops == 0:
            child_task.status = TaskStatus.COMPLETED
            _on_stage_done()
        elif getattr(parent, "_pp_staging_state", "done") == "running":
            parent._pp_waiting_stage_loads.append((child_task, stage_graph, _on_stage_done))
        elif getattr(parent, "_pp_staging_state", "done") == "failed":
            self.graph_to_task.pop(stage_graph.graph_id, None)
            child_task.status = TaskStatus.FAILED
            child_task.transfer_failed = True
            _on_stage_done()
        else:
            try:
                for transfer_handle in self.transfer_handles:
                    transfer_handle.submit_batch([stage_graph])
            except Exception as exc:
                if layerwise_transfer:
                    child_task.cancel_requested = True
                    parent._pp_stage_aborted = parent._pp_stage_failed = True
                    parent._pp_stage_abort_reason = f"Stage launch is unconfirmed: {exc}"
                    raise
                self.graph_to_task.pop(stage_graph.graph_id, None)
                child_task.status = TaskStatus.FAILED
                child_task.transfer_failed = True
                if not getattr(parent, "_pp_stage_abort_reason", None):
                    parent._pp_stage_abort_reason = f"pp_rank={pp_rank} H2D submit failed: {exc}"
                _on_stage_abort()
                raise
        return child_task_id

    @on_runtime
    def cancel_pp_stage_load(
        self,
        parent_task_id: int,
        pp_rank: int,
        reason: Optional[str] = None,
    ) -> None:
        """Record a PP stage's cancellation/failure and release parent CPU pins once all stages settle."""
        parent = self.tasks.get(parent_task_id)
        if parent is None:
            return
        pp_size = int(self.model_config.pp_size)
        remaining = getattr(parent, "_pp_stage_remaining", None)
        if remaining is None:
            remaining = set(range(pp_size))
            parent._pp_stage_remaining = remaining
            parent._pp_stage_launched = set()
        parent._pp_stage_aborted = True
        if not getattr(parent, "_pp_stage_abort_reason", None):
            parent._pp_stage_abort_reason = reason or f"pp_rank={pp_rank} cancelled"
        remaining.discard(int(pp_rank))
        if (not remaining and not getattr(parent, "_pp_stage_inflight", set())
                and getattr(parent, "_pp_staging_state", "done") != "running"):
            parent.status = (
                TaskStatus.FAILED if getattr(parent, "_pp_stage_failed", False)
                else TaskStatus.CANCELLED
            )
            if parent.callback is not None:
                cb = parent.callback
                parent.callback = None
                invoke_op_callback(cb)
            parent.request_returned = True
            if parent.graph is not None:
                self.graph_to_task.pop(parent.graph.graph_id, None)
            parent.shed_heavy_resources()
            if hasattr(self, "_terminal_tasks"):
                self._terminal_tasks[parent_task_id] = time.monotonic()

    @on_runtime
    def cancel_tasks(self, task_ids: Union[int, List[int]]) -> None:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        for task_id in task_ids:
            self._cancel_task(task_id)

    @property
    def supports_queued_cpu_prefix_probe(self):
        return bool(self._runtime is not None and self.cache_engine.index_accel
                    and not self.cache_config.enable_p2p_cpu)

    def submit_cpu_prefix_probe(self, prefixes, *, swa_aware=False):
        from queue import Full
        prefixes = tuple(prefixes)
        if len(prefixes) > 1024:
            raise ValueError("CPU probe batch exceeds limit")
        if not self.supports_queued_cpu_prefix_probe:
            return None
        try:
            return self._runtime.submit(self._probe_prepared_cpu_prefixes, prefixes, swa_aware)
        except Full:
            return None

    def _probe_prepared_cpu_prefixes(self, prefixes, swa_aware):
        from flexkv.server.request import CpuPrefixProbeSpec
        specs = []
        for prefix in prefixes:
            sequence = prefix.sequence()
            specs.append(CpuPrefixProbeSpec(
                sequence.block_hashes.view(np.int64), 0, sequence.num_blocks,
                prefix.tokens_per_block, swa_aware,
            ))
        return self.peek_cpu_prefix_batch(specs)

    @on_runtime(inline=True)
    def peek_cpu_prefix_batch(self, specs):
        if not specs:
            return [], []
        self._update_tasks(timeout=0)
        return self.cache_engine.peek_cpu_prefix_batch(specs)

    def _clear_cpu_cache(self) -> None:
        self.cache_engine.cpu_cache_engine.reset()

    @on_runtime
    def reset_cache(self) -> None:
        """Invalidate the cache across ALL tiers (CPU + SSD + remote): drop the
        whole prefix tree and return every block to the mempool.

        Used after a weight update (e.g. verl RL rollout) so that KV computed
        against stale weights is never reused.

        The caller must drain transfers first, in both chunked-prefetch and
        legacy mode. Resetting a busy cache can recycle destinations while DMA
        still writes to them; clearing Python callbacks cannot make that safe.

        Chunked-prefetch mode additionally seals admission before the drain
        check, so a retry after the first call makes progress rather than
        racing newly admitted sessions.
        """
        coordinator = getattr(self, "_prefetch", None)
        if coordinator is not None:
            coordinator.stop_all("reset")
            if not coordinator.drained or any(t.status == TaskStatus.RUNNING for t in self.tasks.values()):
                raise RuntimeError("cache reset is draining; retry after all inflight tasks finish")
            for handle in list(coordinator.sessions):
                coordinator.release(handle)
            for task_id in list(self.tasks):
                self._cancel_task(task_id)
            coordinator.sessions.clear()
            coordinator.expired.clear()
            import uuid
            coordinator.epoch = uuid.uuid4().hex
            coordinator.accepting = True
        ongoing = sum(1 for t in list(self.tasks.values()) if not t.is_completed())
        if ongoing:
            raise RuntimeError(f"reset_cache requires drained transfers; {ongoing} task(s) active")

        prefetch_jobs = getattr(self, "prefetch_jobs", {})
        for task_id, job in list(prefetch_jobs.items()):
            job.cancel()
            task = self.tasks.get(task_id)
            if task is not None:
                task.prefetch_job = None
        prefetch_jobs.clear()
        # Only terminal response metadata remains after the drain boundary.
        self.tasks.clear()
        if hasattr(self, "_terminal_tasks"):
            self._terminal_tasks.clear()
        self.prefetch_tasks.clear()
        self.graph_to_task.clear()
        self.uncompleted_ops.clear()
        self.uncompleted_op_results.clear()
        self.uncompleted_graphs.clear()

        # Drop index (radix tree) + mempool on every tier. CRadixTreeIndex (C++)
        # and the pure-Python RadixTreeIndex both expose reset(); GlobalCacheEngine
        # fans out to whichever tier engines are enabled.
        self.cache_engine.reset()  # GlobalCacheEngine.reset()
