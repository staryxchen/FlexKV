"""Wrapper around FlexKV ``KVManager`` for sglang.

The public surface is small (see "Public API" below). The class owns:

* the FlexKV ``KVManager`` (server-client mode when ``dp_size > 1`` or
  multi-instance; in-process otherwise — handled by FlexKV itself);
* the per-rank ``KVTPClient`` that registers this rank's GPU KV cache
  with the FlexKV TransferManager;
* an optional ``FlexKVLayerDoneCounter`` plus the UDS-side handshake
  that wires its eventfds into the FlexKV layerwise transfer worker.

Cross-rank sync uses :class:`FlexKVComm`. Only the **sync leader**
(rank 0 of every PP × CP × TP axis) talks to ``KVManager``; other
ranks block on broadcast / barrier.

Modes:
  * **MP / synchronous** (default): ``retrieve_kv`` fires ``launch``
    and blocks on ``wait`` so the device slots are ready by the time
    sglang's prefill runs.
  * **Layerwise** (``FLEXKV_ENABLE_LAYERWISE_TRANSFER=1``): ``launch``
    is fired with ``layerwise_transfer=True`` and the per-layer hook
    registered via ``register_layer_transfer_counter`` blocks each
    forward layer on its own eventfd.

Queued prefetch retains its result lease while an exact, immutable CPU query
prepares a held GET on the existing state owner. Scheduler-thread progress
publishes readiness without waiting for that GET; lookup consumes it only if
tokens, namespace and the complete GPU-prefix mask still match.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import math
import os
import signal
import socket
import struct
import time
from collections import OrderedDict, deque
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from threading import RLock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flexkv.integration.sglang.comm import (
    CMD_LAYERWISE,
    FlexKVComm,
    FlexKVLayerDoneCounter,
    FlexKVScatterChannel,
    recv_exactly,
    send_fds,
)

from flexkv.common.block import as_immutable_int64_tokens
from flexkv.common.config import (
    GLOBAL_CONFIG_FROM_ENV,
    LayerGroupSpec,
    recompute_cache_block_counts,
    configure_mamba_pool,
)
from flexkv.common.request import KVResponseStatus
from flexkv.common.type import PutTokenRange
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.integration.config import FlexKVConfig
from flexkv.prefetch.types import PrefetchAdmissionResult, PrefetchTicketAdmission
from flexkv.kvmanager import KVManager
from flexkv.server.client import KVTPClient
from flexkv.transfer.layer_eventfd import build_layerwise_eventfd_socket_path
from flexkv.transfer_manager import TransferManagerOnRemote


def _radixshmem_distributed(model_config, cache_config) -> bool:
    """Whether this node's radix-server is part of a cluster (peer pulls
    possible). The server is the operator's process and knows; every TP rank
    asks it the same question once it is ready, so the prefetch gate below is
    the same in all ranks (the PREFETCH_START scatter needs that). The attach
    brings FlexKV's geometry, so the answer does not depend on which process
    configured the server first."""
    from flexkv.server.shm_radix_bootstrap import radix_server_is_distributed
    return radix_server_is_distributed(model_config, cache_config, label="FlexKVConnector")


logger = logging.getLogger(__name__)

_SGLANG_REQ_ID_UNSET = object()
_INFO_STATUSES = {"hit", "miss", "skipped", "success"}
_WARNING_STATUSES = {"cancelled", "failed", "missing", "not_found", "timeout"}
# Minimum gap between idle engine nudges in non-chunked mode (seconds).
_IDLE_DRIVE_INTERVAL_S = 0.1
# Leader-side pacing of non-blocking store-completion polls (one RPC each).
# The first poll after a launch is not delayed; each poll that finds nothing
# doubles the gap from MIN up to MAX (2, 4, 8, 16, 32 ms by default), and any
# completion restarts at MIN. A scheduler tick longer than the gap (a forward)
# still polls every tick. Store completion only releases lock refs (off the
# TTFT path), so idle polls can back off; MIN matches TaskRuntime's 2 ms
# state-advance period. Setting MIN to 0 disables pacing.
_STORE_POLL_MIN_INTERVAL_S = max(
    0.0, float(os.getenv("FLEXKV_STORE_POLL_MIN_INTERVAL_MS", "2")) / 1000.0
)
_STORE_POLL_MAX_INTERVAL_S = max(
    _STORE_POLL_MIN_INTERVAL_S,
    float(os.getenv("FLEXKV_STORE_POLL_MAX_INTERVAL_MS", "32")) / 1000.0,
)
# Leader-side pacing for poll-driven prefetch verdict refreshes. Prefetch
# readiness gates batch composition only, so the scheduler may drive it on every
# pass; _poll_queued_prefetch is already a no-op while its progress RPC is in
# flight, and this floor keeps a back-to-back progress stream off the
# single-inflight control channel that get_match/launch share. MIN matches
# TaskRuntime's 2 ms state-advance period. Setting it to 0 disables pacing.
_PREFETCH_DRIVE_MIN_INTERVAL_S = max(
    0.0, float(os.getenv("FLEXKV_PREFETCH_DRIVE_MIN_INTERVAL_MS", "2")) / 1000.0
)
# Arrival lookups (L2-only): the leader issues the admission GET when the
# request is queued, so admission does not pay one synchronous get_match RPC
# per request on the serial scheduler path. Unconsumed positive GETs pin CPU
# blocks, so outstanding lookups are bounded in count and age.
_ARRIVAL_LOOKUP_TTL_S = float(os.getenv("FLEXKV_ARRIVAL_LOOKUP_TTL_S", "120"))
_ARRIVAL_LOOKUP_MAX = int(os.getenv("FLEXKV_ARRIVAL_LOOKUP_MAX", "64"))
_ARRIVAL_LOOKUP_WAIT_S = 30.0


def _arrival_lookup_opt_in(prefetch_enabled: bool) -> bool:
    # Opt-in: an admission that never reaches lookup_kv (full L1 hit)
    # leaves its held GET pinning CPU blocks until TTL expiry.
    return not prefetch_enabled and os.getenv("FLEXKV_ARRIVAL_LOOKUP", "0") == "1"


def _prefetch_namespace(namespace):
    """Use one unscoped identity for None and empty namespace sequences."""
    return (tuple(namespace) or None) if namespace is not None else None


@dataclass
class _CacheOpContext:
    operation: str
    sglang_req_id: Optional[str]
    start_ns: int
    task_id: int = -1


@dataclass
class _PendingRetrieve:
    """One non-layerwise restore that has been launched but not waited on.

    The synchronous path (`retrieve_kv`) makes the scheduler thread block in
    ``kv_manager.wait`` for the whole H2D, serialised in front of the forward
    that needs the data. That is exactly the blocking handoff the layerwise
    path exists to avoid, and it is why turning layerwise off costs more than
    the copy itself.

    Deferring only the wait, not the launch, is enough to overlap it: the
    scheduler assembles batch N+1 while batch N is still in forward, so a wait
    issued at the batch seal finds the copy already finished. Data safety does
    not depend on the timing -- the destination slots are owned by the restore
    lease from launch until commit, and nothing reads them before the forward.
    """

    rid: str
    task_id: int
    context: _CacheOpContext
    start_ns: int
    slots: int
    swa_slots: int
    transfer_mode: str
    mapping_source: Optional[torch.Tensor] = None
    slot_mapping: Optional[torch.Tensor] = None
    swa_slot_mapping: Optional[torch.Tensor] = None
    mamba_slot_mapping: Optional[np.ndarray] = None
    launch_confirmed: bool = False
    drain_status: Optional[str] = None


@dataclass
class _PendingLayerwiseLaunch:
    """One restore that is registered on the open producer slot but not yet
    handed to FlexKV.

    Launching per request makes the transfer request-major: every request is
    its own ``launch`` call, so its 40 layer groups are enqueued back-to-back
    on the worker's single per-device stream before the next request's layer 0
    is even submitted. The layer-completion events are indexed by
    ``[slot, rank, layer]``, so each request re-records the same 40 events and
    the surviving recording is the last one -- i.e. "layer 0 is ready" really
    means "every earlier request finished all 40 layers". Layerwise degrades
    into wait-for-everything.

    Collecting a batch and launching once makes it layer-major instead:
    ``merge_to_batch_graph`` concatenates the block ids into a single
    ``LayerwiseTransferOp`` and the C++ launcher sorts the region requests by
    ``milestone_layer``, so layer L of all requests is enqueued together and
    its event is recorded once, behind exactly that layer.
    """

    rid: Optional[str]
    task_id: int
    slot_mapping: np.ndarray
    swa_slot_mapping: Optional[np.ndarray]
    context: _CacheOpContext
    start_ns: int
    producer_id: int
    generation: int
    slots: int
    swa_slots: int
    stage_ms: dict
    mamba_slot_mapping: Optional[np.ndarray] = None


@dataclass
class _StoreAdmission:
    """Owned CPU snapshots retained through reservation, launch, and reset."""

    stores: List[dict]
    prepared: list
    contexts: List[_CacheOpContext]
    positions: list
    requests: list
    future: Optional[Future] = None
    matches: Optional[list] = None
    starts: Optional[list] = None
    asynchronous: bool = False
    launch_started: bool = False
    resetting: bool = False
    result: Optional[List[int]] = None
    error: str = ""
    retain_slots: bool = False
    reset: bool = False



@dataclass(frozen=True)
class _PrefetchLookup:
    """Packed query identity and its unlaunched, asynchronously admitted GET."""

    token_ids: np.ndarray
    token_mask: np.ndarray
    namespace: Optional[Tuple[str, ...]]
    future: Future
    prepared_prefix: Any = None

@dataclass(frozen=True)
class _IndexerBufferGroup:
    """Physical indexer buffers plus their original layer ids."""

    buffers: Tuple[torch.Tensor, ...]
    layer_indices: Tuple[int, ...]
    logical_layer_count: int


def _status_value(response: Any) -> str:
    status = getattr(response, "status", None)
    value = getattr(status, "value", status)
    return str(value).lower() if value is not None else "missing"


def _is_terminal_status(status: str) -> bool:
    return status in {"success", "failed", "cancelled", "not_found"}


def _pack_dsv4_indexer_full_pages(
    buffers: Sequence[torch.Tensor],
    *,
    full_page_size: int,
    compress_ratio: int,
    physical_page_size: int,
) -> Tuple[List[torch.Tensor], int]:
    """View indexer rows so one GPU row is one FlexKV (full) page.

    V4.1 ratio-1/2 indexers page at 64 or 128 tokens, while FlexKV addresses
    every main-KV group by the full ``page_size`` id. SGLang's PD path already
    groups ``(full_page_size // ratio) / physical_page_size`` indexer rows
    into one transfer item; this view lets the existing DSv4
    ``LayerGroupSpec`` path do the same without a new transfer mode.

    Returns ``(buffers, logical_tokens_per_full_page)``.
    """
    if compress_ratio < 1 or full_page_size % compress_ratio != 0:
        raise RuntimeError(
            f"FlexKV DSv4 indexer compress_ratio={compress_ratio} does not "
            f"divide page_size={full_page_size}"
        )
    slots_per_full_page = full_page_size // compress_ratio
    if physical_page_size < 1 or slots_per_full_page % physical_page_size != 0:
        raise RuntimeError(
            f"FlexKV DSv4 ratio-{compress_ratio} indexer page_size="
            f"{physical_page_size} does not tile a full page of "
            f"{slots_per_full_page} slots"
        )
    pages_per = slots_per_full_page // physical_page_size
    if pages_per <= 1:
        return list(buffers), slots_per_full_page
    packed: List[torch.Tensor] = []
    for buf in buffers:
        if buf.ndim != 2:
            raise RuntimeError(
                "FlexKV DSv4 indexer buffers must be 2D page rows, "
                f"got shape={tuple(buf.shape)}"
            )
        usable_rows = (buf.shape[0] // pages_per) * pages_per
        if usable_rows == 0:
            raise RuntimeError(
                "FlexKV DSv4 indexer is shorter than one full page: "
                f"rows={buf.shape[0]}, pages_per_full_page={pages_per}"
            )
        packed.append(
            buf[:usable_rows].reshape(
                usable_rows // pages_per, pages_per * buf.shape[1]
            )
        )
    return packed, slots_per_full_page


class FlexKVHostReleaseShim:
    """HiCache-compatible host-release hook for ``release_host_resources``.

    Scheduler already does::

        host_pool = getattr(tree_cache, "token_to_kv_pool_host", None)
        if host_pool is not None:
            host_pool.destroy()

    FlexKV has no local pinned HostKVCache; ``destroy()`` forwards to
    ``FlexKVConnector.shutdown()`` so unpin stays on that same path.
    """

    def __init__(self, connector: FlexKVConnector) -> None:
        self._connector = connector

    def destroy(self) -> None:
        print(
            f"[FLEXKV] HostReleaseShim.destroy begin {self._connector._label}",
            flush=True,
        )
        self._connector.shutdown()
        print(
            f"[FLEXKV] HostReleaseShim.destroy done {self._connector._label}",
            flush=True,
        )


class FlexKVConnector:
    """A FlexKV-side façade used by :class:`FlexKVRadixCache`.

    This class manages connection lifecycle and provides a small,
    sgl-friendly contract over FlexKV's task-based API:

      * ``lookup_kv`` — page-aligned hit count + a held task id.
      * ``retrieve_kv`` — synchronous load (launch + wait).
      * ``start_load_kv_layerwise`` — layerwise async load.
      * ``store_kv`` — page-aligned write back.
      * ``check_completed_stores`` — drain async store completions.
      * ``prefetch_async`` / ``check_prefetch_progress`` /
        ``pop_prefetch_loaded_tokens`` / ``cancel_prefetch`` —
        opportunistic SSD/Remote → CPU staging (wired from the scheduler
        when ``--enable-flexkv`` is set).
      * ``release_pending`` — cancel a held task whose load won't run.
      * ``reset`` / ``shutdown``.
    """

    _chunked_namespace_supported = True

    @property
    def has_mamba(self) -> bool:
        mamba_cfg = getattr(getattr(self, "cache_config", None), "mamba", None)
        return bool(getattr(self, "_mamba_state_groups", ())) or bool(
            mamba_cfg is not None and mamba_cfg.enabled
        )

    @property
    def supports_cache_namespace(self) -> bool:
        """All enabled lookup/store/prefetch paths accept ``namespace``.

        A chunked-prefetch connector must opt in separately after forwarding
        the namespace through every chunk and its session identity.
        """
        return not getattr(self, "_chunked_prefetch", False) or getattr(
            self, "_chunked_namespace_supported", False
        ) is True

    def __init__(
        self,
        *,
        sgl_model_config: Any,
        server_args: Any,
        page_size: int,
        kvcache: Any,
        tp_rank: int,
        dp_rank: Optional[int],
        pp_rank: int,
        attn_cp_rank: int,
        pp_group: Any = None,
        attn_tp_group: Any = None,
        attn_cp_group: Any = None,
        state_groups: Optional[List[Dict[str, Any]]] = None,
        attention_layer_ids: Optional[List[int]] = None,
    ) -> None:
        self.page_size = int(page_size)
        self._mamba_state_groups = list(state_groups or [])
        self._attention_layer_ids = attention_layer_ids
        self._mamba_registration = {}

        # 1. Resolve FlexKV config from env + sglang server args.
        self.flexkv_config = FlexKVConfig.from_env()
        self.rank_info = self.flexkv_config.post_init_from_sglang_config(
            sglang_config=sgl_model_config,
            server_args=server_args,
            page_size=self.page_size,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
            dp_rank=dp_rank,  # None is resolved (or rejected) by the config
            attn_cp_rank=attn_cp_rank,
        )
        self.model_config = self.flexkv_config.model_config
        self.cache_config = self.flexkv_config.cache_config
        self._chunked_prefetch = bool(self.cache_config.enable_chunked_prefetch)
        if self._chunked_prefetch:
            from flexkv.prefetch.types import PrefetchOptions
            opts = dict(self.cache_config.prefetch_options or {})
            opts.setdefault(
                "policy",
                getattr(server_args, "hicache_storage_prefetch_policy", "wait_complete"),
            )
            self._chunked_prefetch_options = PrefetchOptions(**opts)
            self._chunked_prefetch_options.validate()
            self.cache_config.prefetch_options = opts
            # wait_complete needs the original whole-task path. Disable the
            # chunk runtime before KVManager is created, including its threads.
            if self._chunked_prefetch_options.policy == "wait_complete":
                self._chunked_prefetch = False
                self.cache_config.enable_chunked_prefetch = False
        self._prefetch_sessions = {}
        self._prefetch_result_sessions = {}
        self._prepared_lookups: Dict[str, _PrefetchLookup] = {}
        # Leader-only: rid -> (issue time, first masked token, arrival GET).
        self._arrival_lookups: Dict[str, Tuple[float, int, _PrefetchLookup]] = {}
        self._arrival_retirements: List[Future] = []
        # Leader-only: store rid -> (namespace, tokens, page-aligned length) for
        # stores that may still commit blocks an arrival GET could not see.
        self._arrival_store_guard: Dict[str, Tuple[Optional[Tuple[str, ...]], Any, int]] = {}
        self._prefetch_loaded_spans = {}
        self._queued_prefetch_l3_targets = {}
        self._prefetch_storage_metrics = {}
        self._queued_prefetch = (
            self._chunked_prefetch or self.model_config.dp_size > 1
            or self.model_config.instance_num > 1
            or GLOBAL_CONFIG_FROM_ENV.server_client_mode
        )
        self._label = f"[model_config={self.model_config}, rank_info={self.rank_info}]"

        # 2. Cross-rank sync context.
        world_rank = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )
        self._sync_ctx = FlexKVComm(
            rank_info=self.rank_info,
            world_rank=world_rank,
            pp_group=pp_group,
            attn_tp_group=attn_tp_group,
            attn_cp_group=attn_cp_group,
        )
        # Master switch: FLEXKV_ENABLE_COLLECTIVE_SYNC=0 disables all
        # cross-rank scatter/barrier/all_reduce. Every rank then acts
        # independently (TP-only deployments that share one FlexKV
        # instance per rank do not need collective sync).
        if not GLOBAL_CONFIG_FROM_ENV.enable_collective_sync:
            self._sync_ctx.needs_sync = False
            logger.info(
                "[FlexKV] Collective sync disabled "
                "(FLEXKV_ENABLE_COLLECTIVE_SYNC=0): "
                "scatter/barrier/all_reduce are skipped."
            )

        # 3. Align block counts across all ranks (MIN reduce) so each
        # rank's KVManager registers compatible sizes.
        for attr in ("num_cpu_blocks", "num_ssd_blocks", "num_remote_blocks"):
            orig = getattr(self.cache_config, attr, None)
            if orig is None or orig <= 0:
                continue
            aligned = self._sync_ctx.all_reduce_min(int(orig))
            if aligned != orig:
                logger.info(
                    "[FlexKV] Block count MIN alignment '%s': %d -> %d",
                    attr,
                    orig,
                    aligned,
                )
            setattr(self.cache_config, attr, aligned)

        # 4. Extract GPU buffers. DeepSeek V4 uses heterogeneous compressed
        # pools and is registered through FlexKV's multi-group API; regular
        # MLA/MHA models keep the single-layout path.
        self._kvcache = kvcache
        self._swa_kv_pool = getattr(kvcache, "swa_kv_pool", None)
        self._is_dsv4 = getattr(sgl_model_config, "is_deepseek_v4_arch", False)
        self._dsv4_layer_groups: List[Dict[str, Any]] = []
        self._dsv4_state_groups: List[Dict[str, Any]] = []
        self._deduplicate_indexer_group = os.getenv(
            "FLEXKV_DEDUP_INDEXER_GROUP", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}

        # Encoder bounded replay rebuilds the window from the full KV, so the
        # model has no paged SWA pool to register. The host SWA pool must go
        # with it: the cache engine plans SWA ops from that config alone, and
        # they would reach a transfer engine with no SWA GPU handle behind it.
        if self._swa_kv_pool is None or self.cache_config.swa is None:
            self._swa_kv_pool = None
            self.cache_config.swa = None
            self.cache_config.enable_swa_transfer = False
            logger.info(
                "[FlexKV] No paged SWA KV pool on this rank "
                "(encoder SWA bounded replay); disabling the FlexKV SWA pool %s",
                self._label,
            )

        kv_caches, indexer_group = self._resolve_kv_buffers(kvcache)
        if self._swa_kv_pool is not None and self.cache_config.swa is not None:
            buffers = self._swa_kv_pool.kv_buffer
            snapshot_bytes = sum(
                buffer[0].numel() * buffer.element_size() for buffer in buffers
            )
            for group in self._dsv4_state_groups:
                snapshot_bytes += sum(
                    int(group["sub_page_size"]) * buffer[0].numel() * buffer.element_size()
                    for buffer in group["buffers"]
                )
            self.cache_config.swa.snapshot_bytes = snapshot_bytes
            # Replace the bootstrap estimate with the width the GPU pool really
            # has. The estimate assumed the V4 paged layout (584 B/token padded
            # to 585 by the 576-byte page alignment); sglang picks the layout
            # from SGLANG_DSV4_KV_LAYOUT and the GPU arch, and V4.1 / V4.1-FP4
            # are 528 / 288 B/token. Measuring keeps the host pool byte-exact
            # with the GPU buffer for any of them, the same way the main KV
            # groups already derive their head_size from the live tensors.
            self._sync_swa_bytes_per_token()

        # Heterogeneous groups change the bytes represented by one logical
        # FlexKV block. Recompute CPU/SSD capacities before KVManager starts.
        has_any_mamba = (
            any(self._sync_ctx.all_gather_pp(bool(self._mamba_state_groups)))
            if self._uses_pp_stage_layout() and not self._is_dsv4
            else self.has_mamba
        )
        if has_any_mamba:
            self._configure_mamba_registration(kv_caches, indexer_group)
        self._apply_layer_groups_for_cache_sizing(kv_caches, indexer_group)
        if self._is_dsv4 and self.cache_config.swa is not None:
            swa_caches, _, swa_layer_groups, _, _ = self._build_dsv4_swa_registration()
            if self._uses_pp_stage_layout():
                local_swa_layers = 0 if swa_caches is None else len(
                    list(getattr(self._swa_kv_pool, "kv_buffer", []) or [])
                )
                gathered_swa = self._sync_ctx.all_gather_pp(
                    (local_swa_layers, list(swa_layer_groups or []))
                )
                all_swa_groups: List[LayerGroupSpec] = []
                swa_group_counts: List[int] = []
                total_swa_layers = 0
                for st_layers, st_groups in gathered_swa:
                    total_swa_layers += int(st_layers)
                    swa_group_counts.append(len(st_groups))
                    all_swa_groups.extend(st_groups)
                if all_swa_groups:
                    self.cache_config.swa.layer_groups = all_swa_groups
                    self.cache_config.swa.pp_stage_group_counts = tuple(swa_group_counts)
                    self.cache_config.swa.multi_group = True
                    self.cache_config.swa.num_swa_layers = total_swa_layers
            else:
                self.cache_config.swa.layer_groups = swa_layer_groups
        self._label = f"[model_config={self.model_config}, rank_info={self.rank_info}]"

        # 5. On multi-node setups, every node beyond node 0 needs a
        # TransferManagerOnRemote process (FlexKV side) before any rank
        # on that node can register GPU buffers.
        self._remote_process = None
        needs_remote_transfer_manager = self.model_config.local_dp_size is None
        if (
            needs_remote_transfer_manager
            and self.model_config.nnodes > 1
            and self.rank_info.node_rank > 0
            and self.rank_info.local_rank == 0
        ):
            self._remote_process = TransferManagerOnRemote.create_process(
                master_host=self.model_config.master_host,
                master_ports=self.model_config.master_ports,
            )
            logger.info(
                "[FlexKV] Launched TransferManagerOnRemote on node_rank=%d %s",
                self.rank_info.node_rank,
                self._label,
            )

        # 6. Bring up KVManager on the sync leader only.
        self.kv_manager: Optional[KVManager] = None
        if self._sync_ctx.is_sync_leader:
            self.kv_manager = KVManager(
                model_config=self.model_config,
                cache_config=self.cache_config,
                dp_client_id=self.rank_info.dp_client_id,
                local_dp_client_id=self.rank_info.local_dp_client_id,
                server_recv_port=self.flexkv_config.server_recv_port,
                gpu_register_port=self.flexkv_config.gpu_register_port,
            )
            self.kv_manager.start()
            if self._uses_pp_stage_mapping() and not self.kv_manager.server_client_mode:
                self._start_embedded_pp_stage_relay()

        # 7. Per-rank TP client registers this rank's GPU buffers.
        self.tp_client = KVTPClient(
            self.flexkv_config.gpu_register_port,
            dp_client_id=self.rank_info.dp_client_id,
            pp_rank=self.rank_info.pp_rank,
            intra_client_id=self.rank_info.intra_client_id,
            device_id=self.rank_info.local_rank,
        )
        self._register_with_retry(kv_caches, indexer_group)

        # 8. Layerwise transfer plumbing.
        self.enable_layerwise = bool(
            int(os.environ.get("FLEXKV_ENABLE_LAYERWISE_TRANSFER", "0"))
        )
        self._layerwise_socket = build_layerwise_eventfd_socket_path(
            dp_client_id=self.rank_info.dp_client_id,
            pp_rank=self.rank_info.pp_rank,
            model_config=self.model_config,
        )
        self._layerwise_eventfd_connect_max_retries = max(
            360,
            int(os.environ.get("FLEXKV_LAYERWISE_EVENTFD_CONNECT_MAX_RETRIES", "0")),
        )
        self.layer_done_counter: Optional[FlexKVLayerDoneCounter] = None
        if self.enable_layerwise:
            # FlexKVLayerDoneCounter defaults to 3 slots; pp>1 needs a larger
            # pipeline depth. Never pass None — that overrides the default.
            env_nc = int(os.environ.get("FLEXKV_LAYERWISE_NUM_COUNTERS", "0") or 0)
            if int(self.model_config.pp_size) > 1:
                lw_num_counters = max(env_nc, 16, 4 * int(self.model_config.pp_size))
            else:
                lw_num_counters = env_nc if env_nc > 0 else 3
            self.layer_done_counter = FlexKVLayerDoneCounter(
                self.rank_info.num_layers_per_pp_stage,
                num_counters=lw_num_counters,
                world_rank=world_rank,
            )
            self._send_eventfds_to_worker()
        self._layerwise_generation = 0
        # Non-layerwise restores normally block the scheduler on `launch` +
        # `wait`, which is the very handoff layerwise exists to avoid. Opting
        # in here keeps the same transfer mode but splits the wait out of
        # init_load_back, so the H2D overlaps the forward already in flight and
        # is only awaited when the batch is sealed. Meaningless (and off) when
        # layerwise is on: that path already hands the wait to the KV pool.
        self.defer_retrieve_wait = (not self.enable_layerwise) and bool(
            int(os.environ.get("FLEXKV_RESTORE_DEFER_WAIT", "0"))
        )

        # 9. Wait for the KVManager (and its remote subprocess) to be ready.
        if self._sync_ctx.is_sync_leader:
            self._wait_kv_manager_ready()
            configure_pause = getattr(self.kv_manager, "configure_forward_pause", None)
            if configure_pause is not None:
                configure_pause()

        if self._chunked_prefetch:
            status = {"error": None, "admission_observation": False, "storage_metrics_observation": False}
            if self._sync_ctx.is_sync_leader:
                try:
                    caps = self.kv_manager.prefetch_capabilities()
                    status["admission_observation"] = getattr(caps, "admission_observation", False)
                    status["storage_metrics_observation"] = getattr(caps, "storage_metrics_observation", False)
                    if not caps.stop_and_drain or caps.protocol_version != 1:
                        raise RuntimeError("server lacks chunked prefetch stop/drain support")
                    if self._swa_kv_pool is not None and not caps.partial_swa_checkpoints:
                        raise RuntimeError("server lacks SWA checkpoint prefetch support")
                except Exception as exc:
                    status["error"] = str(exc)
            if self._sync_ctx.needs_sync:
                status = self._sync_ctx.scatter(
                    status, channel=FlexKVScatterChannel.PREFETCH_START
                )
            self._admission_observation = status["admission_observation"]
            self._storage_metrics_observation = status["storage_metrics_observation"]
            if status["error"]:
                raise RuntimeError(status["error"])

        # 10. Per-rank in-flight tracking.
        # Loads
        self._pending_lookups: Dict[str, int] = {}  # rid -> fkv_task_id
        self._pending_lookup_contexts: Dict[str, _CacheOpContext] = {}
        self._inflight_loads: Dict[int, int] = {}  # producer_id -> rid hashlike
        self._completed_layerwise: List[int] = []
        self._launched_load_tids: List[int] = []  # leader-only, for periodic drain
        self._launched_load_contexts: Dict[int, _CacheOpContext] = {}
        # Mamba destinations outlive counter adoption. Preserve completion
        # proof even when the periodic sweep has consumed the engine response.
        self._layerwise_load_tasks: Dict[str, int] = {}
        self._layerwise_load_status: Dict[int, str] = {}
        # Leader-only: restores registered against the still-open producer slot
        # whose launch is deferred to the batch seal. See
        # _flush_layerwise_launch_batch for why the deferral is what makes
        # layerwise transfer actually layerwise.
        self._pending_layerwise_launch: List[_PendingLayerwiseLaunch] = []
        self._prepared_layerwise_loads: Dict[str, _PendingLayerwiseLaunch] = {}
        self._layerwise_batch_launch_error: Optional[str] = None
        self._batch_mapping_snapshots = (
            self.enable_layerwise
            and self._sync_ctx.pp_size == 1
            and os.getenv("FLEXKV_BATCH_MAPPING_SNAPSHOT", "1") == "1"
        )
        if self._sync_ctx.needs_sync:
            self._batch_mapping_snapshots = bool(
                self._sync_ctx.all_reduce_min(int(self._batch_mapping_snapshots))
            )
        # Every rank retains restore destinations until launch and full drain
        # are confirmed, including the synchronous non-layerwise handoff.
        self._pending_retrieves: List[_PendingRetrieve] = []
        self._retrieve_launch_error: Optional[str] = None
        # Stores
        self._inflight_stores: Dict[str, int] = {}  # rid -> fkv_task_id
        self._inflight_store_contexts: Dict[str, _CacheOpContext] = {}
        self._pending_store_batch: Optional[_StoreAdmission] = None
        self._store_poll_next_ts = 0.0  # leader-only, see _advance_store_poll
        self._store_poll_interval_s = _STORE_POLL_MIN_INTERVAL_S
        # Prefetches
        self._ongoing_prefetches: Dict[str, int] = {}  # rid -> fkv_task_id
        self._prefetch_contexts: Dict[str, _CacheOpContext] = {}
        self._prefetch_admissions = {}
        self._prefetch_planned_tokens: Dict[str, int] = {}
        self._prefetch_loaded_tokens: Dict[str, int] = {}
        self._prefetch_enabled = bool(
            self.cache_config.enable_ssd
            or self.cache_config.enable_remote
            or self.cache_config.enable_kv_sharing
            or (GLOBAL_CONFIG_FROM_ENV.enable_radixshmem
                and _radixshmem_distributed(self.model_config, self.cache_config))
        )
        # With a lower tier, prefetch must finish before a lookup can see its
        # blocks, so the early GET is only valid for an L2-only deployment.
        self._arrival_lookup_enabled = _arrival_lookup_opt_in(self._prefetch_enabled)
        self._shutdown_done = False

        # Keep FlexKV lifecycle self-contained (avoid scattering hooks in
        # scheduler / tokenizer / http_server):
        #   * Ignore process-group Ctrl+C so this scheduler process stays
        #     alive until ShutdownReq → process exit → atexit unpin.
        #   * atexit runs kv_manager.shutdown() (cudaHostUnregister).
        #   * Stretch the parent's scheduler-exit wait so kill_process_tree
        #     does not SIGKILL mid-unpin (generic env, not FlexKV-named in TM).
        with suppress(Exception):
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        # Graceful shutdown timeout hierarchy (see FlexKV config.py):
        #   tokenizer wait (this env)                   = 1200s
        #     > TM parent-side wait (FLEXKV_TRANSFER_MANAGER_SHUTDOWN_TIMEOUT_S) = 900s
        #       > per-worker wait   (FLEXKV_WORKER_SHUTDOWN_TIMEOUT_S)           = 600s
        # If you tune one, keep the ordering: worker < TM < scheduler-wait.
        # This must be >= FLEXKV_TRANSFER_MANAGER_SHUTDOWN_TIMEOUT_S + buffer,
        # otherwise tokenizer's kill_process_tree fires mid-unpin.
        os.environ.setdefault("SGLANG_SCHEDULER_SHUTDOWN_WAIT_S", "1200")
        # Compat with older server.sh / docs.
        os.environ.setdefault(
            "SGLANG_FLEXKV_SHUTDOWN_WAIT_S",
            os.environ["SGLANG_SCHEDULER_SHUTDOWN_WAIT_S"],
        )
        atexit.register(self.shutdown)

        logger.info(
            "[FlexKV] Connector ready %s: layerwise=%s, prefetch=%s",
            self._label,
            self.enable_layerwise,
            self._prefetch_enabled,
        )

    def _new_op_context(
        self,
        operation: str,
        tracking_key: Optional[str],
        sglang_req_id: Any = _SGLANG_REQ_ID_UNSET,
        task_id: int = -1,
    ) -> _CacheOpContext:
        if sglang_req_id is _SGLANG_REQ_ID_UNSET:
            sglang_req_id = tracking_key
        return _CacheOpContext(
            operation=operation,
            sglang_req_id=sglang_req_id,
            start_ns=time.perf_counter_ns(),
            task_id=task_id,
        )

    def _pop_context(
        self,
        attr: str,
        key: Any,
        operation: str,
        task_id: int,
    ) -> _CacheOpContext:
        context = getattr(self, attr, {}).pop(key, None)
        if context is None:
            context = self._new_op_context(operation, str(key), task_id=task_id)
        context.operation = operation
        context.task_id = task_id
        return context

    def _stage_timer(self):
        """Collect per-stage wall time for one operation, in milliseconds.

        Attributes a cost to the caller's thread, which is what matters on the
        scheduler path: a stage that merely queues work elsewhere reads as
        cheap here even when the transfer it starts is long. Returns a
        (measure, fields) pair; fields is ordered for a stable log column
        order, and a GPU-touching stage still only reports the time the host
        spent, so compare it against the device timeline rather than treating
        it as device-idle.
        """
        fields: "OrderedDict[str, float]" = OrderedDict()

        @contextmanager
        def measure(name: str):
            begin = time.perf_counter_ns()
            try:
                yield
            finally:
                fields[name] = (time.perf_counter_ns() - begin) / 1e6

        return measure, fields

    def _log_cache_op(
        self,
        context: _CacheOpContext,
        action: str,
        status: str,
        *,
        task_id: Optional[int] = None,
        start_ns: Optional[int] = None,
        **fields: Any,
    ) -> None:
        if not self._sync_ctx.is_sync_leader:
            return
        if status in _WARNING_STATUSES:
            level = logging.WARNING
        elif action == "launch" or status in _INFO_STATUSES:
            level = logging.INFO
        else:
            level = logging.DEBUG
        if not logger.isEnabledFor(level):
            return

        if start_ns is None and action == "complete":
            start_ns = context.start_ns
        elapsed_s = (
            (time.perf_counter_ns() - start_ns) / 1e9 if start_ns is not None else None
        )

        values = [
            ("operation", context.operation),
            ("act", action),
            ("status", status),
        ]
        for name in ("direction", "blocks", "op_id", "graph_id"):
            if name in fields:
                values.append((name, fields.pop(name)))
        values.extend(
            [
                ("sglang_req_id", context.sglang_req_id),
                (
                    "flexkv_task_id",
                    context.task_id if task_id is None else task_id,
                ),
            ]
        )
        for name in (
            "child_task_ids",
            "flexkv_batch_task_id",
            "flexkv_batch_task_ids",
            "flexkv_task_ids",
        ):
            if name in fields:
                values.append((name, fields.pop(name)))
        if "transfer_mode" in fields:
            values.append(("mode", fields.pop("transfer_mode")))
        error = fields.pop("error", None)
        values.extend((name, value) for name, value in fields.items())
        if elapsed_s is not None:
            values.append((f"{context.operation}_time", elapsed_s))
        if error is not None:
            values.append(("error", error))

        formatted = []
        for name, value in values:
            if value is None:
                continue
            if name in {"sglang_req_id", "error"}:
                value = json.dumps(str(value), ensure_ascii=True)
            elif isinstance(value, bool):
                value = str(value).lower()
            elif name.endswith("_time"):
                value = f"{value:.4f}s"
            elif isinstance(value, float):
                value = f"{value:.3f}"
            elif isinstance(value, (list, tuple)):
                value = ",".join(str(item) for item in value) or "-"
            formatted.append(f"{name}={value}")

        logger.log(
            level,
            "[%s][FlexKV-SGLang] %s",
            logging.getLevelName(level),
            " ".join(formatted),
        )

    # ------------------------------------------------------------------
    # Public API — lookup / load
    # ------------------------------------------------------------------

    def _pp_stage_hold_enabled(self) -> bool:
        """Hold a lookup's GET task open until every PP stage has launched.

        A stage-local restore clones its H2D from the parent GET graph, so a
        parent that finalizes first (a fast CPU hit drains its reads before the
        scheduler reaches init_load_back) leaves the stage with nothing to
        clone. The engine keeps such a task alive when this is set.
        """
        if os.getenv("FLEXKV_PP_STAGE_HOLD", "1") == "0":
            return False
        return bool(self._uses_pp_stage_mapping())

    def lookup_kv(
        self,
        token_ids: Sequence[int],
        token_mask: torch.Tensor,
        rid: Optional[str] = None,
        sglang_req_id: Any = _SGLANG_REQ_ID_UNSET,
        namespace: Optional[List[str]] = None,
    ) -> Tuple[int, int]:
        """Page-aligned prefix lookup against FlexKV.

        Args:
          token_ids: full token id sequence we'd like to check.
          token_mask: 1-D bool tensor or array, True for "this token is
            *not* already on GPU and is a candidate for load-back".
          rid: if set and hit > 0, the held FlexKV task id is stashed
            under this key so a later ``retrieve_kv(rid, slots)`` call
            can resolve it. If not set, the held task is cancelled when
            hit > 0 and the caller didn't ask to track it.
          sglang_req_id: business request ID used only for logs. This can be
            ``None`` when ``rid`` is an internal tracking key.

          namespace: cache identity components shared with store and prefetch.

        Returns:
          ``(fkv_task_id, hit_count)``. ``hit_count`` is page-aligned
          and may be smaller than the raw FlexKV match if the page
          floor truncated it.
        """
        context = self._new_op_context("lookup", rid, sglang_req_id)
        fkv_task_id = -1
        hit_length = 0
        lookup_error: Optional[Exception] = None
        settlement = None

        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            tids_np = np.asarray(token_ids, dtype=np.int64)
            mask_np = self._as_numpy_mask(token_mask)
            arrival = self._pop_arrival_lookup(rid)
            if not mask_np.any():
                # All tokens are already on GPU on the leader; skip querying
                # FlexKV but still run the LOOKUP scatter below so PP/TP peers
                # stay in lockstep on the collective channel.
                res = None
            else:
                try:
                    prepared = getattr(self, "_prepared_lookups", {}).get(rid)
                    active = getattr(self, "_prefetch_sessions", {}).get(rid)
                    if active is not None:
                        self._harvest_prefetch_admission(active)
                        prefix = active.get("prepared_prefix") or self._prepared_prefix_for(rid)
                        kwargs = dict(token_ids=tids_np, token_mask=mask_np, namespace=namespace,
                                      swa_aware=self._swa_kv_pool is not None)
                        if self.has_mamba:
                            kwargs["mamba_aware"] = True
                        if os.getenv("FLEXKV_LOOKUP_COUNT_ONLY", "1") != "0":
                            kwargs["count_only"] = True
                        if prefix is not None:
                            kwargs["prepared_prefix"] = prefix
                        if self._pp_stage_hold_enabled():
                            kwargs["pp_stage_restore"] = True
                        atomic_get = getattr(self.kv_manager, "get_match_with_prefetch", None)
                        if (getattr(self, "_chunked_prefetch", False)
                                and active.get("handle") is not None and callable(atomic_get)):
                            task_id, mask, spans = atomic_get(handle=active["handle"], **kwargs)
                            res = task_id, mask
                        else:
                            res = self.kv_manager.get_match(
                                cpu_only=getattr(self, "_chunked_prefetch", False), **kwargs,
                            )
                            spans = ()
                        settlement = (active["ticket"], tuple(spans))
                    elif prepared is not None and self._lookup_identity_matches(
                        prepared, tids_np, mask_np, namespace,
                    ):
                        # Consume the speculative match here, waiting only if it
                        # has not finished. It must not add an admission gate that
                        # leaves a runnable prefill batch underfilled.
                        try:
                            res = prepared.future.result(timeout=_ARRIVAL_LOOKUP_WAIT_S)
                        except Exception:
                            # A late GET may still hold CPU blocks: retire it
                            # together with its prefetch lease, never drop it.
                            self._release_prefetch_result(rid)
                            raise
                        self._prepared_lookups.pop(rid, None)
                    elif arrival is not None and self._lookup_identity_matches(
                        arrival, tids_np, mask_np, namespace,
                    ):
                        # Same query as a synchronous GET now: L1 prefix unchanged
                        # and no overlapping store could commit since issue.
                        lookup, arrival = arrival, None
                        try:
                            res = lookup.future.result(timeout=_ARRIVAL_LOOKUP_WAIT_S)
                        except Exception:
                            self._retire_arrival_lookup(lookup)
                            raise
                    else:
                        query_prefix = self._prepared_prefix_for(rid)
                        if query_prefix is None and prepared is not None:
                            query_prefix = prepared.prepared_prefix
                        # A DSv4 prefix must own its SWA/compress-state sidecars.
                        res = self.kv_manager.get_match(
                            token_ids=tids_np,
                            token_mask=mask_np,
                            cpu_only=getattr(self, "_chunked_prefetch", False),
                            swa_aware=self._swa_kv_pool is not None,
                            namespace=namespace,
                            pp_stage_restore=self._pp_stage_hold_enabled(),
                            **({"mamba_aware": True} if self.has_mamba else {}),
                            **({"count_only": True} if os.getenv("FLEXKV_LOOKUP_COUNT_ONLY", "1") != "0" else {}),
                            **({"prepared_prefix": query_prefix} if query_prefix is not None else {}),
                        )
                except Exception as exc:  # noqa: BLE001
                    lookup_error = exc
                    res = None
            if arrival is not None:
                # Superseded (identity changed or a prepared lookup won).
                self._retire_arrival_lookup(arrival)
            if res is None:
                fkv_task_id = -1
                hit_length = 0
            else:
                fkv_task_id, matched_mask = res
                hit_length = (int(matched_mask) if isinstance(matched_mask, (int, np.integer))
                              else int(np.count_nonzero(matched_mask)) if matched_mask is not None else 0)

        local_mask_np = self._as_numpy_mask(token_mask)
        local_device_len = int(len(local_mask_np) - int(np.count_nonzero(local_mask_np)))
        payload = {"task_id": fkv_task_id, "hit": hit_length}
        if getattr(self._sync_ctx, "is_pp_active", False):
            payload["leader_device_len"] = local_device_len
        if settlement is not None:
            payload["prefetch_settlement"] = settlement
        if self._sync_ctx.needs_sync:
            sync_kwargs = {}
            if getattr(self._sync_ctx, "_lookup_channel", None) is not None:
                n_tok = len(token_ids)
                sync_kwargs["check_tag"] = (
                    (n_tok << 32)
                    ^ (((int(token_ids[0]) & 0xFFFF) << 16) if n_tok else 0)
                    ^ ((int(token_ids[n_tok - 1]) & 0xFFFF) if n_tok else 0)
                )
            payload = self._sync_ctx.scatter(payload, channel=FlexKVScatterChannel.LOOKUP, **sync_kwargs)
        fkv_task_id = payload["task_id"]
        hit_length = payload["hit"]
        if getattr(self._sync_ctx, "is_pp_active", False) and "leader_device_len" in payload:
            leader_device_len = int(payload["leader_device_len"])
            if local_device_len != leader_device_len:
                pp_rank = getattr(getattr(self, "rank_info", None), "pp_rank", -1)
                raise RuntimeError(
                    f"[FlexKV-PP] Cross-PP L1 prefix divergence on pp_rank={pp_rank} "
                    f"for rid={rid}: local_device_len={local_device_len} != "
                    f"leader_device_len={leader_device_len}"
                )

        # Page-align: FlexKV transfers whole pages.
        if hit_length > 0 and self.page_size > 1:
            aligned = (hit_length // self.page_size) * self.page_size
            if aligned < hit_length:
                logger.debug(
                    "[FlexKV] lookup_kv: page-aligning hit %d -> %d (page=%d)",
                    hit_length,
                    aligned,
                    self.page_size,
                )
            hit_length = aligned

        context.task_id = fkv_task_id
        lookup_status = (
            "failed"
            if lookup_error is not None
            else ("hit" if hit_length > 0 else "miss")
        )
        self._log_cache_op(
            context,
            "complete",
            lookup_status,
            tokens=len(token_ids),
            hit_tokens=hit_length,
            hit_blocks=hit_length // self.page_size,
            error=str(lookup_error) if lookup_error is not None else None,
        )

        # Decide what to do with the held task. Three cases:
        #   1. hit_length > 0 and rid given → stash for retrieve_kv later.
        #   2. hit_length > 0 and rid is None → cancel; caller can't use it.
        #   3. hit_length == 0 → no work to do; FlexKV already marked the
        #      empty graph COMPLETED inside get_match, cancel would warn.
        if hit_length > 0 and rid is not None and fkv_task_id >= 0:
            # SGLang can call match_prefix more than once for the same request
            # before init_load_back consumes the held lookup.  Replacing the
            # rid entry without cancelling the old FlexKV task loses its only
            # handle while that task still pins its matched CPU radix leaf.
            # Under remote-hit pressure this leaked one leaf lock per duplicate
            # lookup until every historical leaf became unevictable.
            replaced_task_id = self._pending_lookups.pop(rid, -1)
            replaced_context = self._pending_lookup_contexts.pop(rid, None)
            if (
                replaced_task_id >= 0
                and replaced_task_id != fkv_task_id
                and self._sync_ctx.is_sync_leader
            ):
                assert self.kv_manager is not None
                self.kv_manager.cancel([replaced_task_id])
            if replaced_context is not None:
                replaced_context.operation = "load"
                self._log_cache_op(
                    replaced_context,
                    "complete",
                    "cancelled",
                    reason="lookup_replaced",
                    replacement_task_id=fkv_task_id,
                )
            self._pending_lookups[rid] = fkv_task_id
            self._pending_lookup_contexts[rid] = context
            # The held GET has pinned its CPU prefix; transfer the result lease.
            self._release_prefetch_result(rid)
        elif hit_length > 0 and fkv_task_id >= 0 and self._sync_ctx.is_sync_leader:
            assert self.kv_manager is not None
            self.kv_manager.cancel([fkv_task_id])

        if rid is not None:
            self._release_prefetch_result(rid)
            settled = payload.get("prefetch_settlement")
            if settled is not None:
                ticket, spans = settled
                entry = getattr(self, "_prefetch_sessions", {}).get(rid)
                if entry is not None and entry["ticket"] == ticket:
                    self._prefetch_sessions.pop(rid)
                    self._prefetch_loaded_spans[rid] = tuple(spans)
                    self._prefetch_loaded_tokens[rid] = sum(end - begin for begin, end in spans)
                    if self._sync_ctx.is_sync_leader:
                        self._retire_prefetch_admission(entry["admission"], entry.get("lookup"))
        return fkv_task_id, hit_length

    def _agree_restore_tokens(self, local_tokens: int) -> int:
        """Min the usable restore length across TP, CP and PP.

        A prefetch that retreats (or finds no CPU checkpoint) leaves this
        stage with nothing to restore. Every rank runs ``_post_retrieve``, so
        agreeing here keeps all PP stages on the same length and lets the
        caller degrade to a recompute instead of diverging.
        """
        sync = getattr(self, "_sync_ctx", None)
        if sync is None or not getattr(sync, "needs_sync", False):
            return int(local_tokens)
        return int(sync.all_reduce_min(int(local_tokens), skip_pp=False))

    def agree_mamba_restore_prefix(self, local_blocks: int) -> int:
        """Min the committed Mamba prefix across TP and PP.

        ``leader_device_len`` is not an input. Callers still check that
        equality separately; this reduction must not replace it.
        """
        from flexkv.cache.mamba_pipeline import agree_restore_prefix, pipeline_config_from

        pipe = pipeline_config_from(getattr(self, "cache_config", None))
        if not pipe.lookup_prefetch_split:
            return int(local_blocks)
        pipe.validate()
        return agree_restore_prefix(getattr(self, "_sync_ctx", None), int(local_blocks))

    def agree_device_prefix_match(
        self, local_length: int, swa_branch: Optional[int], full_length: int, *, rid: str
    ) -> Tuple[int, Optional[int], int]:
        """Agree on the usable L1 prefix before the leader builds a GET mask."""
        if not self._sync_ctx.needs_sync_without_pp:
            return local_length, swa_branch, full_length
        lows, highs = self._sync_ctx.all_reduce_minmax_values(
            (local_length, swa_branch or 0, full_length), skip_pp=True
        )
        if lows[0] != highs[0]:
            logger.warning(
                "FlexKV GPU prefix disagreement: rid=%s local=%d min=%d max=%d; "
                "retrying from a common L2 boundary",
                rid, local_length, lows[0], highs[0],
            )
            return 0, None, 0
        branch = lows[1] if lows[1] == highs[1] > local_length else None
        return local_length, branch, lows[2]

    def sync_load_ready(self, local_ready: bool) -> bool:
        """Agree on GPU allocation before any rank enters a restore launch."""
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            return bool(self._sync_ctx.all_reduce_min(int(local_ready), skip_pp=True))
        return bool(local_ready)

    @staticmethod
    def _lookup_identity_matches(lookup, token_ids, token_mask, namespace) -> bool:
        return (
            lookup.namespace == (tuple(namespace) if namespace is not None else None)
            and np.array_equal(lookup.token_ids, token_ids)
            and np.array_equal(lookup.token_mask, token_mask)
        )

    # ---- arrival lookups (leader-only, L2-only deployments) ----------------
    #
    # Correctness: an arrival GET returns what a synchronous GET at admission
    # would, provided (a) the admission query is identical (checked in
    # lookup_kv: same tokens, L1 prefix/mask and namespace) and (b) no block
    # in the masked range was committed in between. Positive hits are pinned
    # by the held GET, so (b) only concerns stores, and a store can only add
    # a hit if it covers the first masked page with the same tokens. Such a
    # store is either live at issue time (issue skipped) or submitted later
    # (pending arrival GETs invalidated in _prepare_store_batch).

    def _issue_arrival_lookup(self, rid, token_ids, namespace, start) -> None:
        if self.kv_manager is None:
            return
        self._drop_arrival_lookup(rid)
        now = time.monotonic()
        self._expire_arrival_lookups(now)
        self._reap_arrival_retirements()
        if len(self._arrival_lookups) >= _ARRIVAL_LOOKUP_MAX:
            return
        start = int(start)
        if start < 0 or start % self.page_size or start >= len(token_ids):
            return
        tokens = as_immutable_int64_tokens(token_ids)
        ns = tuple(namespace) if namespace is not None else None
        if self._live_store_covers(ns, tokens, start):
            return
        mask = np.zeros(tokens.size, dtype=np.bool_)
        mask[start:] = True
        mask.setflags(write=False)
        lookup = _PrefetchLookup(tokens, mask, ns, Future())
        try:
            future = self.kv_manager.get_match_async(
                token_ids=tokens,
                token_mask=mask,
                cpu_only=getattr(self, "_chunked_prefetch", False),
                swa_aware=self._swa_kv_pool is not None,
                namespace=list(ns) if ns is not None else None,
                pp_stage_restore=self._pp_stage_hold_enabled(),
                **({"mamba_aware": True} if self.has_mamba else {}),
                **({"count_only": True} if os.getenv("FLEXKV_LOOKUP_COUNT_ONLY", "1") != "0" else {}),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("[FlexKV] arrival lookup not issued rid=%s: %s", rid, exc)
            return
        future.add_done_callback(
            lambda done, target=lookup.future: self._finish_prefetch_lookup(target, done)
        )
        self._arrival_lookups[rid] = (now, start, lookup)

    def _pop_arrival_lookup(self, rid) -> Optional[_PrefetchLookup]:
        lookups = getattr(self, "_arrival_lookups", None)
        if not lookups or rid is None:
            return None
        entry = lookups.pop(rid, None)
        return None if entry is None else entry[2]

    def _drop_arrival_lookup(self, rid) -> None:
        lookup = self._pop_arrival_lookup(rid)
        if lookup is not None:
            self._retire_arrival_lookup(lookup)

    def _expire_arrival_lookups(self, now: float) -> None:
        lookups = self._arrival_lookups
        while lookups:
            rid, (issued, _, lookup) = next(iter(lookups.items()))
            if now - issued < _ARRIVAL_LOOKUP_TTL_S:
                break
            del lookups[rid]
            self._retire_arrival_lookup(lookup)

    def _retire_arrival_lookup(self, lookup: _PrefetchLookup) -> None:
        """Cancel the held task of an unconsumed GET once it is admitted.

        Runs from completion callbacks: no scheduler state or collectives.
        """
        retired = Future()
        manager = self.kv_manager

        def cancelled(future):
            try:
                future.result()
                retired.set_result(None)
            except Exception as exc:  # noqa: BLE001
                retired.set_exception(exc)

        def admitted(future):
            try:
                result = future.result()
            except Exception:  # noqa: BLE001
                result = None  # Failed admission created no held task.
            if result is not None:
                task_id, mask = result
                if task_id >= 0 and mask is not None and np.any(mask):
                    try:
                        manager.cancel_async([task_id]).add_done_callback(cancelled)
                    except Exception as exc:  # noqa: BLE001
                        retired.set_exception(exc)
                    return
            # Zero-hit GETs are already complete and must not be cancelled.
            retired.set_result(None)

        lookup.future.add_done_callback(admitted)
        self._arrival_retirements.append(retired)

    def _reap_arrival_retirements(self) -> None:
        pending = []
        for future in self._arrival_retirements:
            if not future.done():
                pending.append(future)
            elif future.exception() is not None:
                logger.warning(
                    "[FlexKV] arrival lookup cancel failed: %s", future.exception()
                )
        self._arrival_retirements = pending

    def _drain_arrival_lookups(self, timeout: float = 30.0) -> None:
        lookups = getattr(self, "_arrival_lookups", None)
        if lookups is None:
            return
        while lookups:
            _, (_, _, lookup) = lookups.popitem()
            self._retire_arrival_lookup(lookup)
        self._arrival_store_guard.clear()
        retirements, self._arrival_retirements = self._arrival_retirements, []
        for future in retirements:
            future.result(timeout=timeout)

    def _live_store_covers(self, ns, tokens: np.ndarray, start: int) -> bool:
        guard = self._arrival_store_guard
        if not guard:
            return False
        live = set(self._inflight_stores)
        pending = getattr(self, "_pending_store_batch", None)
        if pending is not None:
            live.update(store["rid"] for store in pending.stores)
        end = start + self.page_size
        page = tokens[start:end]
        covered = False
        for rid in list(guard):
            if rid not in live:
                del guard[rid]  # Completed (committed) or abandoned.
                continue
            store_ns, store_tokens, n = guard[rid]
            if (
                not covered and store_ns == ns and n >= end
                and np.array_equal(np.asarray(store_tokens[start:end], dtype=np.int64), page)
            ):
                covered = True
        return covered

    def _guard_arrival_lookups(self, stores, prepared) -> None:
        """Record new stores and invalidate arrival GETs they could stale."""
        lookups = self._arrival_lookups
        guard = self._arrival_store_guard
        # Only one admission is pending at a time and none is set yet, so a
        # guarded store that is not inflight has committed or been abandoned.
        # Prune here too: issue-time pruning stops when lookups are saturated.
        for rid in [rid for rid in guard if rid not in self._inflight_stores]:
            del guard[rid]
        starts = {start for _, start, _ in lookups.values()}
        for store, (_, _, n) in zip(stores, prepared):
            if not n:
                continue
            ns = store.get("namespace")
            ns = tuple(ns) if ns is not None else None
            tokens = store["token_ids"]
            self._arrival_store_guard[store["rid"]] = (ns, tokens, n)
            for start in starts:
                end = start + self.page_size
                if n < end:
                    continue
                page = np.asarray(tokens[start:end], dtype=np.int64)
                for rid, (_, lookup_start, lookup) in list(lookups.items()):
                    if (
                        lookup_start == start and lookup.namespace == ns
                        and np.array_equal(lookup.token_ids[start:end], page)
                    ):
                        del lookups[rid]
                        self._retire_arrival_lookup(lookup)

    def release_pending(self, rid: str) -> None:
        """Cancel the task held by an earlier ``lookup_kv(rid=...)`` that
        won't be followed by a ``retrieve_kv`` (e.g. allocation failed)."""
        self._assert_retrieve_release_safe(rid)
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Cannot cancel a layerwise batch with unknown launch status")
        prepared = getattr(self, "_prepared_layerwise_loads", {}).get(rid)
        if prepared is not None:
            if self._sync_ctx.is_sync_leader and prepared.task_id >= 0:
                self.kv_manager.cancel([prepared.task_id])
                if self.kv_manager.server_client_mode:
                    responses = self.kv_manager.wait(
                        [prepared.task_id], timeout=0.0, completely=True
                    ) or {}
                    response = responses.get(prepared.task_id)
                    if response is None or _status_value(response) not in {"cancelled", "not_found"}:
                        raise RuntimeError("Prepared layerwise cancellation is unconfirmed")
            del self._prepared_layerwise_loads[rid]
            self._log_cache_op(prepared.context, "complete", "cancelled",
                               reason="prepared_layerwise_cancel")
        fkv_task_id = self._pending_lookups.pop(rid, -1)
        context = getattr(self, "_pending_lookup_contexts", {}).pop(rid, None)
        if fkv_task_id >= 0:
            if self._uses_pp_stage_mapping():
                if self._sync_ctx.is_pp_stage_leader:
                    self._cancel_pp_stage_load(fkv_task_id, reason=f"release_pending:{rid}")
            elif self._sync_ctx.is_sync_leader:
                assert self.kv_manager is not None
                self.kv_manager.cancel([fkv_task_id])
        if context is not None:
            context.operation = "load"
            self._log_cache_op(
                context,
                "complete",
                "cancelled",
                reason="lookup_released",
            )

    def retrieve_kv(
        self,
        rid: str,
        slot_mapping: torch.Tensor,
        state_slot: Optional[int] = None,
    ) -> int:
        """Synchronous load: ``launch`` + ``wait``.

        Returns the number of slots actually loaded. The caller is
        responsible for having allocated ``slot_mapping`` of length
        equal to ``hit_length`` from a prior ``lookup_kv``.
        """
        entry = self._post_retrieve(rid, slot_mapping, state_slot)
        if entry is None:
            return 0
        return self._settle_retrieves([entry])[0]

    def retrieve_kv_launch(self, rid: str, slot_mapping: torch.Tensor,
                           state_slot: Optional[int] = None) -> bool:
        """Submit the H2D without waiting for it when the deferral is on.

        Returns whether a completion is outstanding for this rid. With
        ``defer_retrieve_wait`` set the completion is held in
        ``_pending_retrieves`` and collected at the batch seal instead, so the
        copy runs underneath the forward that is already in flight rather than
        in front of the scheduler.
        """
        if not self.defer_retrieve_wait:
            return self.retrieve_kv(rid, slot_mapping, state_slot=state_slot) > 0
        entry = self._post_retrieve(rid, slot_mapping, state_slot)
        if entry is None:
            return False
        return True

    def _assert_retrieve_release_safe(self, rid: Optional[str] = None) -> None:
        if getattr(self, "_retrieve_launch_error", None):
            raise RuntimeError("Non-layerwise restore has unknown launch status")
        if rid is not None and any(
            entry.rid == rid for entry in getattr(self, "_pending_retrieves", ())
        ):
            raise RuntimeError("Non-layerwise restore has not been completely drained")

    def _post_retrieve(
        self, rid: str, slot_mapping: torch.Tensor, state_slot: Optional[int] = None
    ) -> Optional[_PendingRetrieve]:
        """Retain destinations before issuing a confirmed, unmerged launch."""
        try:
            self._assert_retrieve_release_safe(rid)
        except Exception as exc:
            logger.error(
                "[FlexKV-PP] _post_retrieve abort before collectives: rid=%s pp_rank=%s err=%s",
                rid, getattr(getattr(self, "rank_info", None), "pp_rank", -1), exc,
            )
            raise
        fkv_task_id = self._pending_lookups.get(rid, -1)
        if fkv_task_id < 0:
            return None
        entry = _PendingRetrieve(
            rid=rid, task_id=fkv_task_id,
            context=self._pop_context("_pending_lookup_contexts", rid, "load", fkv_task_id),
            start_ns=time.perf_counter_ns(), slots=int(slot_mapping.numel()),
            swa_slots=0, transfer_mode="no-layerwise", mapping_source=slot_mapping,
        )
        self._pending_retrieves.append(entry)
        self._pending_lookups.pop(rid)
        self._retrieve_launch_error = "Non-layerwise restore launch is unresolved"
        sync = self._sync_ctx
        error = None
        try:
            entry.mamba_slot_mapping = self._mamba_slot_mapping(state_slot, required=True)
            entry.slot_mapping, entry.swa_slot_mapping = self._restore_slot_mappings(slot_mapping)
            entry.slots = int(entry.slot_mapping.numel())
            entry.swa_slots = (0 if entry.swa_slot_mapping is None
                               else int(entry.swa_slot_mapping.numel()))
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        ready = int(error is None)
        if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
            ready = sync.all_reduce_min(ready, skip_pp=True)
        if not ready:
            raise RuntimeError(error or "Another rank rejected non-layerwise restore mappings")
        if self.has_mamba and getattr(sync, "needs_sync_without_pp", sync.needs_sync):
            agreed_slot = sync.all_reduce_min(int(entry.mamba_slot_mapping[0]), skip_pp=True)
            if not sync.all_reduce_min(int(agreed_slot == int(entry.mamba_slot_mapping[0])), skip_pp=True):
                raise RuntimeError("Mamba restore state_slot differs across TP ranks")
        if self.has_mamba:
            from flexkv.cache.mamba_pipeline import pipeline_config_from
            pipe = pipeline_config_from(getattr(self, "cache_config", None))
            if pipe.lookup_prefetch_split:
                page = max(int(self.page_size), 1)
                planned_blocks = entry.slots // page
                local_blocks = planned_blocks
                session = None
                engine = getattr(getattr(self, "kv_manager", None), "kv_task_engine", None)
                task = None if engine is None else engine.tasks.get(fkv_task_id)
                if task is not None:
                    session = getattr(task, "mamba_prefetch_session", None)
                    if session is None and getattr(task, "graph", None) is not None:
                        session = getattr(task.graph, "mamba_prefetch_session", None)
                if session is not None:
                    from flexkv.cache.mamba_pipeline import plan_prefetch_launch
                    # wait_complete keeps the lookup length while the reads
                    # are in flight. timeout/best_effort commit now, which
                    # may be only the CPU checkpoint.
                    local_blocks = int(plan_prefetch_launch(session).blocks)
                agreed_blocks = self.agree_mamba_restore_prefix(local_blocks)
                if task is not None:
                    task.mamba_agreed_blocks = int(agreed_blocks)
                usable = min(entry.slots, int(agreed_blocks) * page)
                if os.getenv("FLEXKV_RESTORE_AGREE_DEBUG", "0") == "1":
                    logger.warning(
                        "[FlexKV-PP] restore-agree enter rid=%s pp_rank=%s local=%s agreed_blocks=%s",
                        rid, getattr(getattr(self, "rank_info", None), "pp_rank", -1),
                        usable, agreed_blocks,
                    )
                usable = self._agree_restore_tokens(usable)
                if os.getenv("FLEXKV_RESTORE_AGREE_DEBUG", "0") == "1":
                    logger.warning(
                        "[FlexKV-PP] restore-agree leave rid=%s pp_rank=%s usable=%s",
                        rid, getattr(getattr(self, "rank_info", None), "pp_rank", -1), usable,
                    )
                entry.slots = usable
                mapping = getattr(entry, "slot_mapping", None)
                if mapping is not None and len(mapping) > usable:
                    entry.slot_mapping = mapping[:usable]
        result = {"rid": rid, "task_id": fkv_task_id, "slots": entry.slots,
                  "swa_slots": entry.swa_slots, "task_ids": [], "error": None}
        try:
            if self._uses_pp_stage_mapping():
                if sync.is_pp_stage_leader:
                    stage_tid = self._launch_pp_stage_load(
                        fkv_task_id, entry.slot_mapping, entry.mamba_slot_mapping
                    )
                    result["task_ids"] = [stage_tid]
            else:
                if sync.should_send_slot_mapping_to_remote:
                    self._send_slot_mapping_to_remote(
                        fkv_task_id, entry.slot_mapping, entry.swa_slot_mapping
                    )
                if sync.is_sync_leader:
                    if self.kv_manager is None:
                        raise RuntimeError("Non-layerwise restore has no launch owner")
                    result["task_ids"] = self.kv_manager.launch(
                        task_ids=[fkv_task_id], slot_mappings=[entry.slot_mapping],
                        swa_slot_mappings=[entry.swa_slot_mapping], as_batch=False,
                        layerwise_transfer=False, confirm_launch=True,
                        **({"mamba_slot_mappings": [entry.mamba_slot_mapping]} if self.has_mamba else {}),
                    )
        except Exception as exc:  # noqa: BLE001
            error = result["error"] = str(exc)
        if self._uses_pp_stage_mapping():
            if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
                result = sync.scatter(result, channel=FlexKVScatterChannel.RESET, blocking=False, skip_pp=True)
            ack = result.get("task_ids")
            valid = (error is None and not result.get("error")
                     and result.get("rid") == rid and result.get("task_id") == fkv_task_id
                     and result.get("slots") == entry.slots
                     and isinstance(ack, list) and len(ack) == 1
                     and type(ack[0]) is int and ack[0] >= 0)
            if valid:
                entry.stage_task_id = ack[0]
        else:
            if sync.needs_sync:
                result = sync.scatter(result, channel=FlexKVScatterChannel.RESET, blocking=False)
            ack = result.get("task_ids")
            valid = (error is None and not result.get("error")
                     and result.get("rid") == rid and result.get("task_id") == fkv_task_id
                     and result.get("slots") == entry.slots
                     and result.get("swa_slots") == entry.swa_slots
                     and isinstance(ack, list) and len(ack) == 1
                     and type(ack[0]) is int and ack[0] == fkv_task_id)
        acknowledged = int(valid)
        if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
            acknowledged = sync.all_reduce_min(acknowledged, skip_pp=True)
        if not acknowledged:
            self._retrieve_launch_error = error or result.get("error") or "Invalid non-layerwise launch ACK"
            raise RuntimeError(self._retrieve_launch_error)
        entry.launch_confirmed = True
        self._retrieve_launch_error = None
        self._log_cache_op(
            entry.context, "launch", "running", direction="H2D",
            transfer_mode=entry.transfer_mode, slots=entry.slots, swa_slots=entry.swa_slots,
        )
        return entry

    def flush_pending_retrieves(self) -> int:
        """Settle every deferred restore in one RPC and release the batch.

        Returns the number of requests that could not be restored; the caller
        must treat a non-zero return as fatal, because admission already
        counted these slots as cached. One ``wait`` for the whole batch also
        keeps the per-request cost down to a single launch RPC.

        Skipping when empty is rank-symmetric: a restore is admitted, and so
        posted to ``_pending_retrieves``, on every rank or on none (the hit
        length and the task id both arrive through ``lookup_kv``'s scatter).
        That keeps share=0 batches -- which restore nothing -- free of any
        extra collective.
        """
        if not self._pending_retrieves:
            return 0
        entries = list(self._pending_retrieves)
        results = self._settle_retrieves(entries)
        return sum(1 for loaded, entry in zip(results, entries) if loaded < entry.slots)

    def _settle_retrieves(self, entries: List[_PendingRetrieve]) -> List[int]:
        """Wait on a group of non-layerwise restores and report each result.

        Only the leader talks to FlexKV; followers mirror the leader's verdict
        through the same collective the sync path used, so every rank agrees on
        what was loaded before the forward reads those slots.
        """
        self._assert_retrieve_release_safe()
        sync = self._sync_ctx
        members = [(entry.rid, entry.task_id) for entry in entries]
        result = {"members": members, "statuses": [], "error": None}
        if self._uses_pp_stage_mapping():
            if sync.is_pp_stage_leader:
                try:
                    pending = [
                        getattr(entry, "stage_task_id", entry.task_id)
                        for entry in entries if entry.drain_status is None
                    ]
                    responses = (
                        self._wait_pp_stage_load(pending, timeout=30.0) if pending else {}
                    )
                    for entry in entries:
                        if entry.drain_status is None:
                            stid = getattr(entry, "stage_task_id", entry.task_id)
                            status = _status_value(responses.get(stid))
                            if status in {"success", "failed", "cancelled"}:
                                entry.drain_status = status
                        result["statuses"].append(entry.drain_status)
                except Exception as exc:  # noqa: BLE001
                    result["error"] = str(exc)
            if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
                result = sync.scatter(result, channel=FlexKVScatterChannel.RESET, blocking=False, skip_pp=True)
        else:
            if sync.is_sync_leader:
                try:
                    if self.kv_manager is None:
                        raise RuntimeError("Non-layerwise restore has no drain owner")
                    pending = [entry.task_id for entry in entries if entry.drain_status is None]
                    responses = (self.kv_manager.wait(pending, timeout=30.0, completely=True) or {}
                                 if pending else {})
                    for entry in entries:
                        if entry.drain_status is None:
                            status = _status_value(responses.get(entry.task_id))
                            if status in {"success", "failed", "cancelled"}:
                                entry.drain_status = status
                        result["statuses"].append(entry.drain_status)
                except Exception as exc:  # noqa: BLE001
                    result["error"] = str(exc)
            if sync.needs_sync:
                result = sync.scatter(result, channel=FlexKVScatterChannel.RESET, blocking=False)
        statuses = result.get("statuses")
        drained = (not result.get("error") and result.get("members") == members
                   and isinstance(statuses, list) and len(statuses) == len(entries)
                   and all(status in {"success", "failed", "cancelled"} for status in statuses)
                   and all(entry.launch_confirmed for entry in entries))
        acknowledged = int(drained)
        if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
            acknowledged = sync.all_reduce_min(acknowledged, skip_pp=True)
        if not acknowledged:
            raise RuntimeError(result.get("error") or "Non-layerwise restores were not completely drained")
        loaded = []
        for entry, status in zip(entries, statuses, strict=True):
            entry.drain_status = status
            loaded.append(entry.slots if status == "success" else 0)
            self._log_cache_op(
                entry.context, "complete", status, start_ns=entry.start_ns,
                direction="H2D", transfer_mode=entry.transfer_mode,
                slots=entry.slots, swa_slots=entry.swa_slots,
                waited=(time.perf_counter_ns() - entry.start_ns) / 1e6,
            )
        settled = {id(entry) for entry in entries}
        self._pending_retrieves = [entry for entry in self._pending_retrieves if id(entry) not in settled]
        return loaded

    @property
    def validates_batched_restore_destinations(self) -> bool:
        return getattr(self, "_batch_mapping_snapshots", False)

    def start_load_kv_layerwise(
        self,
        rid: str,
        slot_mapping: torch.Tensor,
        state_slot: Optional[int] = None,
        *,
        defer_launch: bool = False,
    ) -> Tuple[int, int]:
        """Layerwise load. Fires ``launch(layerwise_transfer=True)`` and
        returns ``(n_slots, producer_id)`` after registering the producer
        with the layer hook so the KV pool blocks on the right eventfds.

        ``defer_launch=True`` retains destinations without readback or counter
        registration and returns ``(n_slots, -1)``. Flush the admitted request
        IDs collectively before sealing the producer and executing forward.
        """
        assert self.enable_layerwise and self.layer_done_counter is not None, (
            "start_load_kv_layerwise called but layerwise transfer is "
            "disabled. Set FLEXKV_ENABLE_LAYERWISE_TRANSFER=1."
        )
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Previous layerwise batch has unknown launch status")
        if defer_launch:
            if (not self.validates_batched_restore_destinations
                or self._sync_ctx.should_send_slot_mapping_to_remote):
                raise RuntimeError("Deferred mapping snapshots require layerwise PP1")
            return self._prepare_layerwise_mapping(rid, slot_mapping, state_slot)
        pp_stage = getattr(self, "has_mamba", False) and self._uses_pp_stage_mapping()
        sync = self._sync_ctx
        launch_leader = sync.is_pp_stage_leader if pp_stage else sync.is_sync_leader
        needs_sync = sync.needs_sync_without_pp if pp_stage else sync.needs_sync
        if getattr(self, "_prepared_layerwise_loads", {}):
            raise RuntimeError("Cannot mix registered and deferred mappings")
        fkv_task_id = self._pending_lookups.pop(rid, -1)
        context = self._pop_context(
            "_pending_lookup_contexts", rid, "load", fkv_task_id
        )
        load_start_ns = time.perf_counter_ns()
        stage, stage_ms = self._stage_timer()

        # The device-side translation and the copy back are separated because
        # they fail differently: "xlate" only enqueues a kernel, while "d2h"
        # is the one host wait of this call and therefore also absorbs
        # whatever the schedule stream had queued ahead of the allocation.
        with stage("d2h"):
            slot_mapping_cpu, swa_slot_mapping = self._restore_slot_mappings(
                slot_mapping
            )
        swa_slots = 0 if swa_slot_mapping is None else int(swa_slot_mapping.numel())
        n = slot_mapping_cpu.numel()

        mamba_slot_mapping, mapping_error = None, None
        try:
            if getattr(self, "has_mamba", False) or state_slot is not None:
                mamba_slot_mapping = self._mamba_slot_mapping(state_slot, required=True)
        except Exception as exc:
            mapping_error = str(exc)

        # Counter selection is shared by participating ranks. PP Mamba GETs
        # must select within their own stage: downstream admission only runs
        # after this stage returns, so a PP-wide manifest would deadlock.
        generation = getattr(self, "_layerwise_generation", 0)
        producer_id = -1
        expected_signal_count = -1
        selected_new_counter = False
        selection_error = mapping_error
        if launch_leader and selection_error is None:
            with stage("counter_pick"):
                try:
                    if fkv_task_id < 0:
                        raise RuntimeError(f"No pending FlexKV lookup for rid={rid}")
                    producer_id = self.layer_done_counter.update_producer()
                    selected_new_counter = (
                        self.layer_done_counter.consumer_index != producer_id
                    )
                    expected_signal_count = (
                        self.layer_done_counter.expected_transfer_count(
                            producer_id,
                            allow_unclaimed_active=selected_new_counter,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    selection_error = str(exc)

        manifest = {
            "cmd": CMD_LAYERWISE,
            "task_id": fkv_task_id,
            "producer_id": producer_id,
            "generation": generation,
            "slot_count": n,
            "expected_signal_count": expected_signal_count,
            "state_slot": None if mamba_slot_mapping is None else int(mamba_slot_mapping[0]),
            "error": selection_error,
        }
        if needs_sync:
            # Rank-collective: the cost here is the slowest rank's arrival, so
            # read it as a skew measure, not as transport time.
            with stage("scatter"):
                manifest = self._sync_ctx.scatter(
                    manifest,
                    channel=FlexKVScatterChannel.LAYERWISE_MANIFEST,
                    **({"skip_pp": True} if pp_stage else {}),
                )

        local_ok = 1
        local_error = None
        registered = False
        transfer_added = False
        try:
            if mapping_error:
                raise RuntimeError(mapping_error)
            if not isinstance(manifest, dict) or manifest.get("cmd") != CMD_LAYERWISE:
                raise RuntimeError("Invalid FlexKV layerwise manifest")
            if manifest.get("error"):
                raise RuntimeError(str(manifest["error"]))
            if int(manifest["generation"]) != generation:
                raise RuntimeError(
                    "FlexKV layerwise generation mismatch: "
                    f"local={generation}, leader={manifest.get('generation')}"
                )
            if int(manifest["task_id"]) != fkv_task_id or fkv_task_id < 0:
                raise RuntimeError(
                    "FlexKV layerwise task mismatch: "
                    f"local={fkv_task_id}, leader={manifest.get('task_id')}"
                )
            if int(manifest["slot_count"]) != n:
                raise RuntimeError(
                    "FlexKV layerwise slot-count mismatch: "
                    f"local={n}, leader={manifest.get('slot_count')}"
                )
            producer_id = int(manifest["producer_id"])
            expected_signal_count = int(manifest["expected_signal_count"])
            if not 0 <= producer_id < self.layer_done_counter.num_counters:
                raise RuntimeError(f"Invalid FlexKV producer_id={producer_id}")
            if expected_signal_count <= 0:
                raise RuntimeError(
                    f"Invalid FlexKV expected signal count {expected_signal_count}"
                )
            local_state_slot = None if mamba_slot_mapping is None else int(mamba_slot_mapping[0])
            if manifest.get("state_slot") != local_state_slot:
                raise RuntimeError("Mamba restore state_slot differs across TP ranks")
            if not launch_leader:
                local_expected = self.layer_done_counter.expected_transfer_count(
                    producer_id
                )
                if local_expected != expected_signal_count:
                    raise RuntimeError(
                        "FlexKV layerwise batch boundary differs across ranks: "
                        f"local_expected={local_expected}, "
                        f"leader_expected={expected_signal_count}"
                    )
        except Exception as exc:  # noqa: BLE001
            local_ok = 0
            local_error = str(exc)

        # Include remote slot metadata and local counter registration in the
        # same all-rank preflight. Nothing reaches KVManager.launch until every
        # rank reports that it is ready to consume the leader's counter.
        if local_ok and not pp_stage and self._sync_ctx.should_send_slot_mapping_to_remote:
            with stage("remote_slots"):
                try:
                    self._send_slot_mapping_to_remote(fkv_task_id, slot_mapping_cpu, swa_slot_mapping)
                except Exception as exc:  # noqa: BLE001
                    local_ok = 0
                    local_error = f"remote slot metadata failed: {exc}"

        if local_ok:
            with stage("counter_reg"):
                try:
                    if launch_leader:
                        self.layer_done_counter.register_task(fkv_task_id, producer_id)
                    else:
                        self.layer_done_counter.register_task_with_explicit_counter_id(
                            fkv_task_id, producer_id
                        )
                    registered = True
                    self.layer_done_counter.set_consumer(fkv_task_id)
                    transfer_added = True
                    local_signal_count = self.layer_done_counter.events[
                        producer_id
                    ].pending_transfers()
                    if local_signal_count != expected_signal_count:
                        raise RuntimeError(
                            "FlexKV layerwise signal-count changed during registration: "
                            f"local={local_signal_count}, leader={expected_signal_count}"
                        )
                except Exception as exc:  # noqa: BLE001
                    local_ok = 0
                    local_error = f"counter registration failed: {exc}"

        self._layerwise_generation = generation + 1
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            # Preflight agreement stays inside the PP stage (skip_pp=True) so
            # pp0 does not deadlock waiting for downstream stages that only
            # run get_new_batch_prefill after pp0 returns.
            with stage("preflight"):
                all_ranks_ok = self._sync_ctx.all_reduce_min(local_ok, skip_pp=True)
        else:
            all_ranks_ok = local_ok
        if all_ranks_ok == 0:
            cleanup_ok = 1
            cleanup_error = None
            try:
                if registered or transfer_added:
                    self.layer_done_counter.rollback_prepared_transfer(
                        fkv_task_id,
                        producer_id,
                        transfer_added=transfer_added,
                    )
                elif launch_leader and selected_new_counter:
                    self.layer_done_counter.abort_unregistered_selection(producer_id)
            except Exception as exc:  # noqa: BLE001
                cleanup_ok = 0
                cleanup_error = str(exc)
            all_cleanup_ok = (
                self._sync_ctx.all_reduce_min(cleanup_ok, skip_pp=True)
                if self._sync_ctx.needs_sync_without_pp
                else cleanup_ok
            )
            if launch_leader and (pp_stage or self.kv_manager is not None):
                try:
                    if fkv_task_id >= 0:
                        if pp_stage:
                            self._cancel_pp_stage_load(fkv_task_id, reason="layerwise_preflight")
                        else:
                            self.kv_manager.cancel([fkv_task_id])
                except Exception as exc:  # noqa: BLE001
                    self._log_cache_op(
                        context,
                        "cleanup",
                        "failed",
                        start_ns=load_start_ns,
                        direction="H2D",
                        transfer_mode="layerwise",
                        stage="prelaunch_cancel",
                        error=str(exc),
                    )
            if all_cleanup_ok == 0:
                raise RuntimeError(
                    "FlexKV layerwise counter rollback failed on at least one rank: "
                    f"{cleanup_error or 'remote rank failure'}"
                )
            self._log_cache_op(
                context,
                "complete",
                "failed",
                start_ns=load_start_ns,
                direction="H2D",
                transfer_mode="layerwise",
                stage="preflight",
                rank=self._sync_ctx.world_rank,
                generation=generation,
                producer_id=producer_id,
                **stage_ms,
                error=local_error or "another rank rejected the pre-launch state",
            )
            return 0, -1

        self._log_cache_op(
            context,
            "register",
            "ready",
            direction="H2D",
            transfer_mode="layerwise",
            rank=self._sync_ctx.world_rank,
            generation=generation,
            producer_id=producer_id,
            expected_signal_count=expected_signal_count,
        )

        if pp_stage or (launch_leader and self.kv_manager is not None):
            # PP followers retain entries for the stage-local launch ACK.
            # A producer slot is per batch, so pending entries always belong to
            # the open one. A different slot here means the previous batch was
            # never sealed (no restore reached ready_to_load_host_cache); flush
            # it rather than let its entries ride a foreign counter.
            if (
                self._pending_layerwise_launch
                and self._pending_layerwise_launch[0].producer_id != producer_id
            ):
                self._flush_layerwise_launch_batch(source="slot_rollover")
            self._pending_layerwise_launch.append(
                _PendingLayerwiseLaunch(
                    rid=rid,
                    task_id=fkv_task_id,
                    slot_mapping=slot_mapping_cpu,
                    swa_slot_mapping=swa_slot_mapping,
                    context=context,
                    start_ns=load_start_ns,
                    producer_id=producer_id,
                    generation=generation,
                    slots=n,
                    swa_slots=swa_slots,
                    stage_ms=dict(stage_ms),
                    mamba_slot_mapping=mamba_slot_mapping,
                )
            )
            # Without the pipeline there is no batch seal to flush on, so the
            # batch is exactly this one request and it goes out immediately.
            if not self.layerwise_pipelined:
                self._flush_layerwise_launch_batch(source="unpipelined")
            else:
                # "blocked" is the share of this call the scheduler thread
                # could not spend elsewhere. Deferral is the point of the
                # batching, so record what the per-request part cost; the
                # merged launch reports its own cost at flush.
                self._log_cache_op(
                    context,
                    "defer",
                    "pending",
                    direction="H2D",
                    transfer_mode="layerwise",
                    slots=n,
                    swa_slots=swa_slots,
                    producer_id=producer_id,
                    pending=len(self._pending_layerwise_launch),
                    blocked=(time.perf_counter_ns() - load_start_ns) / 1e6,
                    **stage_ms,
                )

        return n, producer_id

    @staticmethod
    def _mapping_version(value):
        try:
            return value._version
        except RuntimeError:
            return None

    def _prepare_layerwise_mapping(self, rid, slot_mapping, state_slot=None):
        mamba_slot_mapping = (
            self._mamba_slot_mapping(state_slot, required=True)
            if getattr(self, "has_mamba", False) or state_slot is not None else None
        )
        prepared = getattr(self, "_prepared_layerwise_loads", None)
        if prepared is None:
            prepared = self._prepared_layerwise_loads = {}
        if rid in prepared:
            raise RuntimeError(f"Duplicate prepared layerwise load: rid={rid}")
        if getattr(self, "_pending_layerwise_launch", []):
            raise RuntimeError("Cannot mix registered and deferred mappings")
        full, swa = slot_mapping, None
        version = self._mapping_version(slot_mapping)
        receipt = getattr(slot_mapping, "_l2_cpu_slot_receipt", None)
        owned = False
        if receipt is not None:
            owner, receipt_version, cpu_full, cpu_swa = receipt
            if owner() is slot_mapping and version is not None and version == receipt_version:
                if (
                    not isinstance(cpu_full, torch.Tensor)
                    or not isinstance(cpu_swa, torch.Tensor)
                    or cpu_full.device.type != "cpu"
                    or cpu_swa.device.type != "cpu"
                    or cpu_full.dtype != torch.int64
                    or cpu_swa.dtype != torch.int64
                    or cpu_full.ndim != 1
                    or cpu_swa.ndim != 1
                    or cpu_full.numel() != slot_mapping.numel()
                    or cpu_swa.numel() > cpu_full.numel()
                ):
                    raise RuntimeError("Invalid CPU allocation receipt")
                full = cpu_full
                swa = cpu_swa if self._swa_kv_pool is not None else None
                owned = True
        task_id = self._pending_lookups.pop(rid, -1)
        context = self._pop_context("_pending_lookup_contexts", rid, "load", task_id)
        member = _PendingLayerwiseLaunch(
            rid, task_id, full, swa, context, time.perf_counter_ns(), -1,
            getattr(self, "_layerwise_generation", 0), int(slot_mapping.numel()),
            0 if swa is None else int(swa.numel()), {},
            mamba_slot_mapping=mamba_slot_mapping,
        )
        member._mapping_source = (slot_mapping, version)
        member._owned_cpu_receipt = owned
        member._receipt_versions = (
            self._mapping_version(full), None if swa is None else self._mapping_version(swa)
        )
        prepared[rid] = member
        if owned:
            self._l2_cpu_slot_restores = getattr(self, "_l2_cpu_slot_restores", 0) + 1
        return int(slot_mapping.numel()), -1

    def _snapshot_layerwise_mappings(self, members):
        groups = {"cpu": [], "cuda": []}
        for member in members:
            source, version = member._mapping_source
            full, swa = member.slot_mapping, member.swa_slot_mapping
            unchanged = (
                version is not None and self._mapping_version(source) == version
                and self._mapping_version(full) is not None
                and (swa is None or self._mapping_version(swa) is not None)
                and member._receipt_versions == (
                    self._mapping_version(full),
                    None if swa is None else self._mapping_version(swa),
                )
            )
            if member._owned_cpu_receipt and unchanged:
                member.swa_slot_mapping = None if swa is None else self._trim_swa_slot_mapping(swa)
                self._l2_cpu_slot_nocopy = getattr(self, "_l2_cpu_slot_nocopy", 0) + 1
                continue
            translate = getattr(self._kvcache, "translate_loc_from_full_to_swa", None)
            member.slot_mapping = source
            member.swa_slot_mapping = (
                translate(source) if self._swa_kv_pool is not None and translate else None
            )
            groups[source.device.type].append(member)
        for group in groups.values():
            if not group:
                continue
            full = [member.slot_mapping for member in group]
            swa = [member.swa_slot_mapping for member in group if member.swa_slot_mapping is not None]
            for values in (full, swa):
                if values and any(value.ndim != 1 or value.device != values[0].device for value in values):
                    raise RuntimeError("Batch mappings must be vectors on one device")
            packed_full = torch.cat(full).to(torch.int64)
            packed_swa = torch.cat(swa).to(torch.int64) if swa else None
            if packed_full.is_cuda:
                cpu_full = torch.empty(packed_full.numel(), dtype=torch.int64, pin_memory=True)
                cpu_full.copy_(packed_full, non_blocking=True)
                cpu_swa = None
                if packed_swa is not None:
                    cpu_swa = torch.empty(packed_swa.numel(), dtype=torch.int64, pin_memory=True)
                    cpu_swa.copy_(packed_swa, non_blocking=True)
                torch.cuda.current_stream(packed_full.device).synchronize()
            else:
                cpu_full, cpu_swa = packed_full, packed_swa
            full_views = cpu_full.split([int(value.numel()) for value in full])
            offset = 0
            for member, view in zip(group, full_views, strict=True):
                raw_swa = member.swa_slot_mapping
                size = 0 if raw_swa is None else int(raw_swa.numel())
                member.slot_mapping = view
                member.swa_slot_mapping = (
                    None if raw_swa is None else self._trim_swa_slot_mapping(cpu_swa[offset : offset + size])
                )
                offset += size

    def _layerwise_destination_digest(self, members):
        config = getattr(self, "cache_config", None)
        full_stride = getattr(config, "tokens_per_block", 1)
        # C's task engine late-binds both FULL and SWA with the FULL page stride.
        swa_stride = full_stride
        digest = hashlib.sha256()
        for member in members:
            for slots, stride in ((member.slot_mapping, full_stride), (member.swa_slot_mapping, swa_stride)):
                if slots is None:
                    digest.update(b"\x00")
                    continue
                if slots.device.type != "cpu" or slots.dtype != torch.int64 or slots.ndim != 1:
                    raise RuntimeError("Invalid CPU restore destinations")
                if stride <= 0 or np.any(slots.numpy() < 0):
                    raise RuntimeError("Invalid physical restore destination")
                block_ids = (slots.numpy()[::stride] // stride).astype("<i8", copy=False)
                digest.update(b"\x01")
                digest.update(len(block_ids).to_bytes(8, "little"))
                digest.update(block_ids.tobytes())
            if getattr(self, "has_mamba", False):
                state_slots = member.mamba_slot_mapping
                digest.update(b"\x00" if state_slots is None else b"\x01" + state_slots.astype("<i8").tobytes())
        return digest.digest()

    def flush_layerwise_loads(self, request_ids: List[str]) -> None:
        """Validate and ACK a PP1 restore batch without sealing C's producer slot."""
        if not getattr(self, "_batch_mapping_snapshots", False):
            return
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Previous layerwise batch has unknown launch status")
        prepared = self._prepared_layerwise_loads
        members = [prepared[rid] for rid in request_ids if rid in prepared]
        sync, counter = self._sync_ctx, self.layer_done_counter
        generation = getattr(self, "_layerwise_generation", 0)
        entries, destinations, local_error = [], None, None
        try:
            if len(set(request_ids)) != len(request_ids):
                raise RuntimeError("Duplicate request in admitted layerwise batch")
            if set(prepared) - set(request_ids):
                raise RuntimeError("Prepared restore was not admitted to this batch")
            if getattr(self, "_pending_layerwise_launch", []):
                raise RuntimeError("Cannot mix registered and deferred mappings")
            self._snapshot_layerwise_mappings(members)
            entries = [(m.rid, m.task_id, int(m.slot_mapping.numel()),
                        0 if m.swa_slot_mapping is None else int(m.swa_slot_mapping.numel()))
                       for m in members]
            destinations = self._layerwise_destination_digest(members)
            task_ids = [m.task_id for m in members]
            if any(tid < 0 for tid in task_ids) or len(set(task_ids)) != len(task_ids):
                raise RuntimeError("Invalid or duplicate held layerwise GET task")
            if any(entry[2] <= 0 for entry in entries):
                raise RuntimeError("Layerwise restore destinations must be nonempty")
        except Exception as exc:
            local_error = str(exc)
        producer_id, selected = -1, False
        if sync.is_sync_leader and members and local_error is None:
            try:
                producer_id = counter.update_producer()
                selected = True
                if counter.expected_transfer_count(producer_id, allow_unclaimed_active=True) != 1:
                    selected = False
                    raise RuntimeError("Cannot mix registered and deferred mappings")
            except Exception as exc:
                local_error = str(exc)
        manifest = dict(entries=entries, destinations=destinations, generation=generation,
                        producer_id=producer_id, error=local_error)
        if sync.needs_sync:
            try:
                manifest = sync.scatter(manifest, channel=FlexKVScatterChannel.LAYERWISE_BATCH)
            except Exception:
                self._layerwise_batch_launch_error = "Layerwise batch manifest agreement is unresolved"
                raise
        registered = []
        try:
            if local_error or manifest["error"]:
                raise RuntimeError(local_error or manifest["error"])
            if manifest["entries"] != entries or manifest["generation"] != generation:
                raise RuntimeError("Layerwise batch members or generation differ across ranks")
            if manifest["destinations"] != destinations:
                raise RuntimeError("Layerwise restore destination blocks differ across ranks")
            producer_id = int(manifest["producer_id"])
            if members:
                if counter.expected_transfer_count(producer_id, allow_unclaimed_active=sync.is_sync_leader) != 1:
                    raise RuntimeError("Layerwise counter is not reusable on this rank")
            elif producer_id != -1:
                raise RuntimeError("Empty layerwise batch selected a producer")
            for index, member in enumerate(members):
                registered.append(member.task_id)
                if sync.is_sync_leader:
                    counter.register_task(member.task_id, producer_id)
                else:
                    counter.register_task_with_explicit_counter_id(member.task_id, producer_id)
                counter.set_consumer(member.task_id)
                if counter.events[producer_id].pending_transfers() != index + 1:
                    raise RuntimeError("Layerwise counter changed during registration")
        except Exception as exc:
            local_error = str(exc)
        self._layerwise_generation = generation + max(1, len(entries))
        ready = int(local_error is None)
        if sync.needs_sync_without_pp:
            try:
                ready = sync.all_reduce_min(ready, skip_pp=True)
            except Exception:
                self._layerwise_batch_launch_error = "Layerwise batch preflight agreement is unresolved"
                raise
        if not ready:
            cleanup_error = None
            try:
                added_ids = (counter._slot_task_ids.get(producer_id, [])
                             if counter.pipelined else counter._consumer_task_ids)
                for task_id in reversed(registered):
                    counter.rollback_prepared_transfer(task_id, producer_id,
                                                       transfer_added=task_id in added_ids)
                if sync.is_sync_leader and selected and not registered:
                    counter.abort_unregistered_selection(producer_id)
            except Exception as exc:
                cleanup_error = str(exc)
            clean = int(cleanup_error is None)
            if sync.needs_sync_without_pp:
                try:
                    clean = sync.all_reduce_min(clean, skip_pp=True)
                except Exception:
                    self._layerwise_batch_launch_error = "Layerwise counter rollback agreement is unresolved"
                    raise
            if not clean:
                self._layerwise_batch_launch_error = "Layerwise counter rollback failed"
            raise RuntimeError(local_error or cleanup_error or "Another rank rejected the layerwise batch")
        if not members:
            return
        for member in members:
            member.producer_id = producer_id
        # One merged operation emits one signal per layer, independently of
        # how many request destinations were registered on this producer slot.
        self._layerwise_batch_launch_error = "Layerwise batch launch is unresolved"
        counter.events[producer_id].collapse_transfers(1)
        result = {"error": None, "task_ids": []}
        if sync.is_sync_leader:
            try:
                result["task_ids"] = self.kv_manager.launch(
                    task_ids=[m.task_id for m in members],
                    slot_mappings=[m.slot_mapping for m in members],
                    swa_slot_mappings=[m.swa_slot_mapping for m in members],
                    as_batch=True, layerwise_transfer=True, counter_id=producer_id,
                    confirm_launch=True,
                    **({"mamba_slot_mappings": [m.mamba_slot_mapping for m in members]}
                       if getattr(self, "has_mamba", False) else {}),
                )
                if (not isinstance(result["task_ids"], list) or len(result["task_ids"]) != 1
                    or type(result["task_ids"][0]) is not int or result["task_ids"][0] < 0):
                    raise RuntimeError("Layerwise merge did not ACK one batch task")
                self._launched_load_tids.extend(result["task_ids"])
                if getattr(self, "has_mamba", False):
                    for member in members:
                        self.__dict__.setdefault("_layerwise_load_tasks", {})[member.rid] = result["task_ids"][0]
                for tid in result["task_ids"]:
                    self._launched_load_contexts[tid] = replace(
                        members[0].context, task_id=tid,
                        start_ns=min(m.start_ns for m in members),
                    )
            except Exception as exc:
                result["error"] = str(exc)
        if sync.needs_sync:
            result = sync.scatter(result, channel=FlexKVScatterChannel.LAYERWISE_BATCH, blocking=False)
        ack_error = None
        try:
            if result["error"]:
                raise RuntimeError(result["error"])
            if (not isinstance(result["task_ids"], list) or len(result["task_ids"]) != 1
                or type(result["task_ids"][0]) is not int or result["task_ids"][0] < 0):
                raise RuntimeError("Layerwise merge did not ACK one batch task")
        except Exception as exc:
            ack_error = str(exc)
        acknowledged = int(ack_error is None)
        if sync.needs_sync_without_pp:
            acknowledged = sync.all_reduce_min(acknowledged, skip_pp=True)
        if not acknowledged:
            self._layerwise_batch_launch_error = ack_error or "Another rank rejected the launch ACK"
            raise RuntimeError(f"Layerwise batch launch failed: {self._layerwise_batch_launch_error}")
        self._layerwise_batch_launch_error = None
        prepared.clear()
        for member in members:
            self._log_cache_op(member.context, "launch", "running", direction="H2D",
                               flexkv_batch_task_ids=result["task_ids"], transfer_mode="layerwise",
                               slots=int(member.slot_mapping.numel()), producer_id=producer_id,
                               merged_requests=len(members), expected_signal_count=1)

    def _flush_layerwise_launch_batch(self, source: str = "seal") -> None:
        """Launch the open slot; PP Mamba keeps each stage's GET independent."""
        pending = self._pending_layerwise_launch
        if not pending:
            return
        pp_stage = getattr(self, "has_mamba", False) and self._uses_pp_stage_mapping()
        sync = self._sync_ctx
        launch_leader = sync.is_pp_stage_leader if pp_stage else sync.is_sync_leader
        if not pp_stage and (not launch_leader or self.kv_manager is None):
            self._pending_layerwise_launch = []
            return
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Previous layerwise batch has unknown launch status")

        producer_id = pending[0].producer_id
        mismatched = [e.producer_id for e in pending if e.producer_id != producer_id]
        assert not mismatched, (
            "FlexKV layerwise batch mixes producer slots: "
            f"{producer_id} vs {mismatched}"
        )
        flush_start_ns = time.perf_counter_ns()
        self._layerwise_batch_launch_error = "Layerwise batch launch is unresolved"
        try:
            if pp_stage:
                parent_ids = [e.task_id for e in pending]
                result = dict(parents=parent_ids, producer_id=producer_id, task_ids=[], error=None)
                if launch_leader:
                    try:
                        for entry in pending:
                            child = self._launch_pp_stage_load(
                                entry.task_id, entry.slot_mapping, entry.mamba_slot_mapping,
                                layerwise_transfer=True, counter_id=producer_id,
                            )
                            if type(child) is not int or child < 0 or child in result["task_ids"]:
                                raise RuntimeError("Invalid PP layerwise child task ACK")
                            result["task_ids"].append(child)
                            # Track each ACK immediately, including a partially
                            # submitted batch. Never wait on its held parent.
                            self._launched_load_tids.append(child)
                            self._launched_load_contexts[child] = replace(entry.context, task_id=child)
                            self.__dict__.setdefault("_layerwise_load_tasks", {})[entry.rid] = child
                    except Exception as exc:
                        result["error"] = str(exc)
                if sync.needs_sync_without_pp:
                    result = sync.scatter(result, channel=FlexKVScatterChannel.LAYERWISE_BATCH,
                                          blocking=False, skip_pp=True)
                launched_task_ids = result.get("task_ids")
                valid = (not result.get("error") and result.get("parents") == parent_ids
                         and result.get("producer_id") == producer_id
                         and isinstance(launched_task_ids, list)
                         and len(launched_task_ids) == len(pending)
                         and all(type(tid) is int and tid >= 0 for tid in launched_task_ids)
                         and len(set(launched_task_ids)) == len(pending))
                acknowledged = int(valid)
                if sync.needs_sync_without_pp:
                    acknowledged = sync.all_reduce_min(acknowledged, skip_pp=True)
                if not acknowledged:
                    raise RuntimeError(result.get("error") or "Invalid PP layerwise launch ACK")
            else:
                launched_task_ids = self.kv_manager.launch(
                    task_ids=[e.task_id for e in pending],
                    slot_mappings=[e.slot_mapping for e in pending],
                    swa_slot_mappings=[e.swa_slot_mapping for e in pending],
                    as_batch=True,
                    layerwise_transfer=True,
                    counter_id=producer_id,
                    confirm_launch=True,
                    **({"mamba_slot_mappings": [e.mamba_slot_mapping for e in pending]}
                       if getattr(self, "has_mamba", False) else {}),
                )
                if (not isinstance(launched_task_ids, list) or len(launched_task_ids) != 1
                    or type(launched_task_ids[0]) is not int or launched_task_ids[0] < 0):
                    raise RuntimeError("Layerwise merge did not ACK one batch task")
        except Exception as exc:  # noqa: BLE001
            self._layerwise_batch_launch_error = str(exc) or "Layerwise batch launch is unresolved"
            for entry in pending:
                self._log_cache_op(
                    entry.context,
                    "complete",
                    "failed",
                    start_ns=entry.start_ns,
                    direction="H2D",
                    transfer_mode="layerwise",
                    stage="launch",
                    **entry.stage_ms,
                    error=str(exc),
                )
            raise
        # PP stage children were tracked on ACK above. Ordinary layerwise
        # batches must track the merged task, not the removed lookup IDs.
        if not pp_stage:
            self._launched_load_tids.extend(launched_task_ids)
            if getattr(self, "has_mamba", False):
                for entry in pending:
                    self.__dict__.setdefault("_layerwise_load_tasks", {})[entry.rid] = launched_task_ids[0]
            for launched_task_id in launched_task_ids:
                self._launched_load_contexts[launched_task_id] = replace(
                    pending[0].context,
                    task_id=launched_task_id,
                    start_ns=pending[0].start_ns,
                )
        self._pending_layerwise_launch = []
        self._layerwise_batch_launch_error = None
        launch_ms = (time.perf_counter_ns() - flush_start_ns) / 1e6
        for entry in pending:
            self._log_cache_op(
                entry.context,
                "launch",
                "running",
                direction="H2D",
                flexkv_batch_task_ids=launched_task_ids,
                transfer_mode="layerwise",
                slots=entry.slots,
                swa_slots=entry.swa_slots,
                producer_id=producer_id,
                merged=len(pending),
                merge_source=source,
                launch_ms=launch_ms,
                blocked=(time.perf_counter_ns() - entry.start_ns) / 1e6,
                **entry.stage_ms,
            )

    def drain_launched_loads(self, threshold: int = 1) -> None:
        """Poll launched batch/stage-child tasks without waiting for other PP stages."""
        pp_stage = getattr(self, "has_mamba", False) and self._uses_pp_stage_mapping()
        launch_leader = (self._sync_ctx.is_pp_stage_leader if pp_stage
                         else self._sync_ctx.is_sync_leader)
        if not launch_leader or (not pp_stage and self.kv_manager is None):
            return
        if not self._launched_load_tids:
            if pp_stage:
                return
            # Without chunked prefetch the engine only advances when a client
            # polls it, so a cancelled graph would keep its CPU blocks pinned
            # until the next request arrives. Nudge it at a bounded rate: the
            # scheduler calls this every idle tick, which would otherwise be
            # thousands of synchronous RPCs per second. Chunked prefetch runs
            # the TaskRuntime thread, which already drains graphs on its own.
            # Queued (server-mode) legacy prefetch has no TaskRuntime either:
            # its server only self-drives while a release is draining.
            if not getattr(self, "_chunked_prefetch", False):
                now = time.monotonic()
                last = getattr(self, "_last_idle_drive_ts", None)
                if last is None or now - last >= _IDLE_DRIVE_INTERVAL_S:
                    self._last_idle_drive_ts = now
                    self.kv_manager.try_wait(task_ids=[])
            return
        if len(self._launched_load_tids) < threshold:
            return
        task_ids = list(dict.fromkeys(self._launched_load_tids))
        contexts = getattr(self, "_launched_load_contexts", {})
        try:
            responses = (
                self._wait_pp_stage_load(task_ids, timeout=0.0) if pp_stage
                else self.kv_manager.wait(task_ids, timeout=0.0, completely=True)
            ) or {}
        except Exception as exc:  # noqa: BLE001
            context = next(
                (contexts[task_id] for task_id in task_ids if task_id in contexts),
                None,
            )
            context = context or self._new_op_context("load", "-")
            self._log_cache_op(
                context,
                "poll",
                "failed",
                task_id=-1,
                direction="H2D",
                flexkv_batch_task_ids=task_ids,
                transfer_mode="layerwise",
                error=str(exc),
            )
            return
        for task_id, response in responses.items():
            status = _status_value(response)
            if not _is_terminal_status(status):
                continue
            if task_id in getattr(self, "_layerwise_load_tasks", {}).values():
                self.__dict__.setdefault("_layerwise_load_status", {})[task_id] = status
            context = self._pop_context(
                "_launched_load_contexts", task_id, "load", task_id
            )
            self._log_cache_op(
                context,
                "complete",
                status,
                direction="H2D",
                transfer_mode="layerwise",
            )
        self._launched_load_tids = [
            task_id
            for task_id in task_ids
            if task_id not in responses
            or not _is_terminal_status(_status_value(responses[task_id]))
        ]

    def wait_layerwise_load(self, rid: str, timeout: float = 30.0) -> None:
        """Confirm a Mamba restore lease is safe to release after its seal.

        All TP/CP ranks in this stage must call with the same rid in order.
        This waits only on the existing merged task or PP stage child, never
        on a held PP parent or a downstream stage's admission. Failed/unknown
        completions retain the lease and fail closed.
        """
        pp_stage = getattr(self, "has_mamba", False) and self._uses_pp_stage_mapping()
        sync = self._sync_ctx
        owner = sync.is_pp_stage_leader if pp_stage else sync.is_sync_leader
        tasks = self.__dict__.setdefault("_layerwise_load_tasks", {})
        statuses = self.__dict__.setdefault("_layerwise_load_status", {})
        result = {"rid": rid, "status": None, "error": None}
        if owner:
            try:
                if getattr(self, "_layerwise_batch_launch_error", None):
                    raise RuntimeError("Layerwise launch status is unresolved; retain restore lease")
                task_id = tasks.get(rid)
                if task_id is None:
                    raise RuntimeError(f"No launched layerwise restore for rid={rid}")
                if task_id not in statuses:
                    responses = (
                        self._wait_pp_stage_load([task_id], timeout=timeout) if pp_stage
                        else self.kv_manager.wait([task_id], timeout=timeout, completely=True)
                    ) or {}
                    status = _status_value(responses.get(task_id))
                    if _is_terminal_status(status):
                        statuses[task_id] = status
                        self._launched_load_tids = [tid for tid in self._launched_load_tids if tid != task_id]
                        context = self._pop_context("_launched_load_contexts", task_id, "load", task_id)
                        self._log_cache_op(context, "complete", status, direction="H2D",
                                           transfer_mode="layerwise", source="lease_release")
                result["status"] = statuses.get(task_id)
                if result["status"] != "success":
                    raise RuntimeError(
                        f"Layerwise restore is not successfully drained: rid={rid}, status={result['status']}"
                    )
            except Exception as exc:
                result["error"] = str(exc)
        needs_sync = getattr(sync, "needs_sync_without_pp", sync.needs_sync)
        if needs_sync:
            result = sync.scatter(result, channel=FlexKVScatterChannel.LAYERWISE_BATCH,
                                  blocking=False, skip_pp=True)
        valid = int(result.get("rid") == rid and result.get("status") == "success" and not result.get("error"))
        if needs_sync:
            valid = sync.all_reduce_min(valid, skip_pp=True)
        if not valid:
            raise RuntimeError(result.get("error") or "Layerwise restore drain agreement failed")
        task_id = tasks.pop(rid, None)
        if task_id is not None and task_id not in tasks.values():
            statuses.pop(task_id, None)

    # ------------------------------------------------------------------
    # Public API — store
    # ------------------------------------------------------------------

    @property
    def is_store_sync_leader(self) -> bool:
        """Whether this rank owns the authoritative FlexKV store decision."""
        return bool(self._sync_ctx.is_sync_leader)

    @property
    def forward_pause_owner(self):
        if not self.is_store_sync_leader:
            return None
        return getattr(self.kv_manager, "forward_pause_owner", None)

    @property
    def supports_async_store_slot_mapping(self) -> bool:
        """Whether the ordinary adapter's leader-only pinned copy is safe.

        Hybrid stores carry explicit per-rank Full/SWA snapshots through
        store_kv_batch; the ordinary adapter still stages only the leader.
        """
        return not bool(getattr(self._sync_ctx, "is_pp_active", False)) and (
            self._swa_kv_pool is None
        )

    def sync_ready_store_rids(
        self, ready_rids: List[str], *, require_all_ranks: bool = False,
    ) -> List[str]:
        """Select the identical ready queue prefix, optionally on every rank."""
        payload = list(ready_rids) if self._sync_ctx.is_sync_leader else []
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload, channel=FlexKVScatterChannel.STORE_READY,
            )
            # An empty leader queue makes the MIN below necessarily 0. Every
            # rank decides from the same scattered payload, so the collective
            # sequence stays aligned while idle ticks skip a redundant reduce.
            # Under PP, stages advance staggered in pipeline order and cannot
            # run a bidirectional PP all_reduce here; truncating locally with
            # skip_pp=True would let PP0 enter STORE_START while a slower PP
            # stage skips it and strands the collective. Keep the leader's
            # scattered payload intact under PP so downstream stages wait on
            # their local copy events and enter STORE_START in lockstep.
            if require_all_ranks and payload and not getattr(self._sync_ctx, "is_pp_active", False):
                common = 0
                for local, leader in zip(ready_rids, payload):
                    if local != leader:
                        break
                    common += 1
                if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
                    payload = payload[:self._sync_ctx.all_reduce_min(common, skip_pp=True)]
                else:
                    payload = payload[:common]
        return list(payload)

    def store_kv(
        self,
        rid: str,
        token_ids: Sequence[int],
        kv_indices: torch.Tensor,
        sglang_req_id: Any = _SGLANG_REQ_ID_UNSET,
        namespace: Optional[List[str]] = None,
        state_slot: Optional[int] = None,
        mamba_request_finished: Optional[bool] = None,
    ) -> int:
        """Ordinary adapter entry point; snapshot before the shared batch path."""
        swa_indices = None
        if getattr(self, "_swa_kv_pool", None) is not None:
            translate = getattr(self._kvcache, "translate_loc_from_full_to_swa", None)
            if translate is not None:
                swa_indices = self._to_cpu_int64(translate(kv_indices))
        return self.store_kv_batch([dict(
            rid=rid, token_ids=token_ids,
            kv_indices=self._to_cpu_int64(kv_indices),
            swa_indices=swa_indices, sglang_req_id=sglang_req_id,
            namespace=namespace, state_slot=state_slot,
            **({} if mamba_request_finished is None else {
                "mamba_request_finished": bool(mamba_request_finished),
            }),
        )])[0]

    def store_kv_batch(self, stores: Sequence[dict]) -> List[int]:
        """Synchronously reserve and launch using the shared admission protocol."""
        owner = self.forward_pause_owner
        if owner is not None:
            owner.resume()
        if not stores:
            return []
        batch = self._prepare_store_batch(stores)
        self._pending_store_batch = batch
        self._match_store_batch(batch, asynchronous=False)
        try:
            return self._complete_store_batch(batch)
        except Exception:
            if not batch.retain_slots:
                self._pending_store_batch = None
            raise

    def submit_store_kv_batch(self, stores: Sequence[dict]) -> _StoreAdmission:
        """Queue CPU reservation and launch without blocking on their RPCs.

        All ranks call submit/poll in the same order on the scheduler thread.
        The owner only processes retained CPU token and slot snapshots, never
        reads GPU storage or enters a distributed collective. Callers retain
        source locks through native transfer completion or successful reset.
        ``ValueError`` means every rank rejected the batch before any
        reservation, so callers may release its sources immediately.
        """
        batch = self._prepare_store_batch(stores)
        self._pending_store_batch = batch
        self._match_store_batch(batch, asynchronous=True)
        return batch

    def poll_store_kv_batch(self, batch: _StoreAdmission) -> Optional[List[int]]:
        """Return None while reservation is pending; otherwise finalize once."""
        if batch.reset:
            raise RuntimeError("[FlexKV] store admission was reset")
        if batch.result is not None:
            return batch.result
        if batch is not getattr(self, "_pending_store_batch", None):
            raise ValueError("store admission does not belong to this connector")
        ready = (
            int(batch.future.done()) if self._sync_ctx.is_sync_leader else 1
        )
        if self._sync_ctx.pp_size > 1:
            ready = int(self._sync_ctx.scatter_pp(ready))
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            ready = self._sync_ctx.all_reduce_min(ready, skip_pp=True)
        if not ready:
            return None
        return self._complete_store_batch(batch)

    def _prepare_store_batch(self, stores: Sequence[dict]) -> _StoreAdmission:
        contexts = []
        prepared = []
        snapshots = []
        local_error = ""
        try:
            if getattr(self, "_pending_store_batch", None) is not None:
                raise ValueError("a store admission is already pending")
            seen = set()
            for store in stores:
                if store.get("validation_error"):
                    raise ValueError(store["validation_error"])
                rid = store["rid"]
                if rid in seen or rid in self._inflight_stores:
                    raise ValueError(f"duplicate inflight store rid: {rid!r}")
                seen.add(rid)
                tokens, slots = store["token_ids"], store["kv_indices"]
                swa = store.get("swa_indices")
                mamba_mapping = self._mamba_slot_mapping(store.get("state_slot"))
                if mamba_mapping is not None and len(tokens) % self.page_size:
                    raise ValueError("Mamba checkpoint must end exactly on a page boundary")
                if len(tokens) != len(slots):
                    raise ValueError("store token and slot lengths differ")
                for mapping in (slots, swa):
                    if mapping is not None and (
                        mapping.device.type != "cpu" or mapping.dtype != torch.int64
                        or mapping.ndim != 1 or len(mapping) != len(slots)
                    ):
                        raise ValueError("store sidebands must be equal-length CPU int64 vectors")
                n = len(tokens) // self.page_size * self.page_size
                owned = store.get("owned_cpu_snapshot", False)
                cpu_slots = slots[:n] if owned else slots[:n].clone()
                cpu_swa = (
                    None if swa is None else swa[:n] if owned else swa[:n].clone()
                )
                prepared.append((cpu_slots, cpu_swa, n))
                from flexkv.common.block import as_immutable_int64_tokens
                snapshots.append(dict(store, token_ids=as_immutable_int64_tokens(tokens)[:n],
                                      kv_indices=cpu_slots, swa_indices=cpu_swa,
                                      mamba_slot_mapping=mamba_mapping,
                                      namespace=None if store.get("namespace") is None else list(store["namespace"])))
                contexts.append(self._new_op_context(
                    "store", rid, store.get("sglang_req_id", _SGLANG_REQ_ID_UNSET),
                ))
        except Exception as exc:
            local_error = str(exc)
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            valid = self._sync_ctx.all_reduce_min(int(not local_error), skip_pp=True)
        else:
            valid = int(not local_error)
        if not valid:
            raise ValueError(local_error or "another rank rejected the store batch")
        if self.has_mamba and getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            local_slots = [int(s["mamba_slot_mapping"][0]) if s["mamba_slot_mapping"] is not None else -1
                           for s in snapshots]
            minimum, maximum = self._sync_ctx.all_reduce_minmax_values(local_slots, skip_pp=True)
            if minimum != maximum:
                raise ValueError("Mamba store state_slot differs across TP ranks")
            local_finished = [
                0 if s.get("mamba_request_finished") is False else 1 for s in snapshots]
            finished_min, finished_max = self._sync_ctx.all_reduce_minmax_values(
                local_finished, skip_pp=True)
            if finished_min != finished_max:
                raise ValueError("Mamba request-finished flag differs across TP ranks")
        if getattr(self, "_arrival_lookup_enabled", False) and self._sync_ctx.is_sync_leader:
            self._guard_arrival_lookups(snapshots, prepared)
        return _StoreAdmission(
            snapshots, prepared, contexts,
            [i for i, p in enumerate(prepared) if p[2]], [],
        )

    def _validate_store_snapshots(self, batch):
        page = self.page_size
        offsets = np.arange(page, dtype=np.int64)
        for slots, swa, n in batch.prepared:
            for mapping in (slots, None if swa is None else self._trim_swa_slot_mapping(swa.numpy())):
                if mapping is None:
                    continue
                values = np.asarray(mapping)
                if values.size == 0:
                    continue
                if values.size % page or np.any(values < 0):
                    raise ValueError("invalid GPU page mapping length or negative slot")
                pages = values.reshape(-1, page)
                reps = pages[:, 0]
                if (np.any(reps % page) or np.unique(reps).size != reps.size
                        or np.any(pages != reps[:, None] + offsets)):
                    raise ValueError("invalid GPU page mapping alignment, duplicates or contiguity")

    def _match_store_batch(self, batch: _StoreAdmission, *, asynchronous: bool) -> None:
        if not self._sync_ctx.is_sync_leader:
            return
        batch.future = Future()
        batch.asynchronous = asynchronous
        batch.starts = [
            dict(rid=s["rid"], task_id=-1, active=False, slot_count=p[2],
                 unmatched_count=0, unmatched_mask=[])
            for s, p in zip(batch.stores, batch.prepared)
        ]
        try:
            batch.requests = [
                dict(
                    token_ids=np.ascontiguousarray(
                        batch.stores[i]["token_ids"], dtype=np.int64,
                    )[:batch.prepared[i][2]],
                    token_mask=None, namespace=batch.stores[i].get("namespace"),
                    compact_result=os.getenv("FLEXKV_COMPACT_PUT", "1") != "0",
                    **({"mamba_aware": batch.stores[i].get("mamba_slot_mapping") is not None}
                       if self.has_mamba else {}),
                    **({} if ("mamba_request_finished" not in batch.stores[i]
                              or batch.stores[i]["mamba_request_finished"] is None)
                        else {"mamba_request_finished": bool(
                            batch.stores[i]["mamba_request_finished"])}),
                )
                for i in batch.positions
            ]
            if not batch.requests or self.kv_manager is None:
                batch.future.set_result([])
            elif asynchronous:
                reservation = self.kv_manager.put_match_batch_async(
                    batch.requests, validate_slots=lambda: self._validate_store_snapshots(batch))
                reservation.add_done_callback(
                    lambda done: self._continue_store_batch(batch, done)
                )
            else:
                batch.future.set_result(self.kv_manager.put_match_batch(
                    batch.requests, validate_slots=lambda: self._validate_store_snapshots(batch)))
        except Exception as exc:
            batch.future.set_exception(exc)

    def _prepare_store_launch(self, batch: _StoreAdmission):
        if len(batch.matches) != len(batch.positions):
            raise RuntimeError("store batch match response length mismatch")
        task_ids, mappings, swa_mappings, active_positions, skipped = [], [], [], [], []
        for i, (task_id, mask, needs_transfer) in zip(batch.positions, batch.matches):
            slots, swa, n = batch.prepared[i]
            compact = isinstance(mask, PutTokenRange)
            if compact:
                if mask.size != n:
                    raise ValueError("store match range length mismatch")
                count = mask.count
                selection = slice(mask.start, mask.stop)
            else:
                mask = np.asarray(mask, dtype=np.bool_)
                if mask.ndim != 1 or len(mask) != n:
                    raise ValueError("store match mask length mismatch")
                count = int(np.count_nonzero(mask))
                selection = mask
            if not needs_transfer:
                skipped.append(int(task_id))
                continue
            mappings.append(slots.numpy()[selection])
            swa_mappings.append(
                None if swa is None else self._trim_swa_slot_mapping(
                    swa.numpy()[selection] if count else swa.numpy()
                )
            )
            need_mask = (
                getattr(self._sync_ctx, "is_cross_node_pp", False)
                or self._uses_pp_stage_mapping()
            )
            if compact and need_mask:
                mask = mask.to_mask()
            # An empty Full mask can still own L2->L3 work and a SWA snapshot.
            task_ids.append(int(task_id))
            active_positions.append(i)
            batch.starts[i].update(
                task_id=int(task_id), unmatched_count=count,
                unmatched_mask=mask if need_mask else [],
            )
        return task_ids, mappings, swa_mappings, active_positions, skipped

    def _continue_store_batch(self, batch: _StoreAdmission, reservation: Future) -> None:
        # Owner callbacks only touch this batch's retained CPU snapshots. No
        # distributed operation or scheduler-owned bookkeeping runs here.
        try:
            batch.matches = reservation.result()
            if batch.resetting:
                batch.future.set_result(batch.matches)
                return
            task_ids, mappings, swa_mappings, active_positions, skipped = (
                self._prepare_store_launch(batch)
            )

            def launched(done):
                try:
                    done.result()
                    for i in active_positions:
                        batch.starts[i]["active"] = True
                    batch.future.set_result(batch.matches)
                except Exception as exc:
                    batch.future.set_exception(exc)

            def launch():
                try:
                    if batch.resetting or not task_ids:
                        batch.future.set_result(batch.matches)
                        return
                    batch.launch_started = True
                    if self._uses_pp_stage_mapping():
                        for tid, mapping, idx in zip(task_ids, mappings, active_positions):
                            self._report_pp_stage_mapping(
                                tid, mapping, batch.stores[idx]["mamba_slot_mapping"]
                            )
                        for i in active_positions:
                            batch.starts[i]["active"] = True
                        batch.future.set_result(batch.matches)
                    else:
                        self.kv_manager.launch_async(
                            task_ids=task_ids, slot_mappings=mappings,
                            swa_slot_mappings=swa_mappings,
                            layerwise_transfer=False,
                            **({"mamba_slot_mappings": [batch.stores[i]["mamba_slot_mapping"] for i in active_positions]}
                               if self.has_mamba else {}),
                        ).add_done_callback(launched)
                except Exception as exc:
                    batch.future.set_exception(exc)

            def retired(done):
                try:
                    done.result()
                    launch()
                except Exception as exc:
                    batch.future.set_exception(exc)

            if skipped:
                self.kv_manager.cancel_async(skipped).add_done_callback(retired)
            else:
                launch()
        except Exception as exc:
            batch.future.set_exception(exc)

    def _complete_store_batch(self, batch: _StoreAdmission) -> List[int]:
        if batch.error:
            raise RuntimeError(f"[FlexKV] store batch failed: {batch.error}")
        try:
            result = self._finalize_store_batch(batch)
        except Exception as exc:
            if not batch.error:
                # Failure after launch/publication cannot be retried as a
                # second launch. Keep the snapshots until reset proves drain.
                batch.error = str(exc)
                batch.retain_slots = True
            raise
        batch.result = result
        self._pending_store_batch = None
        return result

    def _finalize_store_batch(self, batch: _StoreAdmission) -> List[int]:
        stores, prepared, contexts = batch.stores, batch.prepared, batch.contexts

        starts = batch.starts if batch.starts is not None else [
            dict(rid=s["rid"], task_id=-1, active=False, slot_count=p[2],
                 unmatched_count=0, unmatched_mask=[])
            for s, p in zip(stores, prepared)
        ]
        payload = {"stores": starts, "error": ""}
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                batch.matches = batch.future.result()
                if not batch.asynchronous:
                    task_ids, mappings, swa_mappings, active_positions, skipped = (
                        self._prepare_store_launch(batch)
                    )
                    if skipped:
                        self.kv_manager.cancel(skipped)
                    if task_ids:
                        if self._uses_pp_stage_mapping():
                            for tid, sm, i in zip(task_ids, mappings, active_positions):
                                self._report_pp_stage_mapping(
                                    tid, sm, batch.stores[i]["mamba_slot_mapping"]
                                )
                        else:
                            batch.launch_started = True
                            self.kv_manager.launch(
                                task_ids=task_ids, slot_mappings=mappings,
                                swa_slot_mappings=swa_mappings, as_batch=False,
                                layerwise_transfer=False, confirm_launch=True,
                                **({"mamba_slot_mappings": [batch.stores[i]["mamba_slot_mapping"] for i in active_positions]}
                                   if self.has_mamba else {}),
                            )
                        for i in active_positions:
                            starts[i]["active"] = True
            except Exception as exc:
                payload["error"] = str(exc)
                allocated = [int(match[0]) for match in batch.matches or ()]
                recovery_task_ids = getattr(exc, "task_ids", None)
                if recovery_task_ids:
                    allocated = list(recovery_task_ids)
                    batch.matches = [(tid, None, None) for tid in allocated]
                if getattr(exc, "retain_slots", False):
                    payload["retain_slots"] = True
                if allocated:
                    try:
                        self.kv_manager.cancel(allocated)
                        if batch.launch_started or recovery_task_ids:
                            responses = self.kv_manager.wait(
                                allocated, timeout=30.0, completely=True,
                            ) or {}
                            if any(
                                tid not in responses
                                or not _is_terminal_status(_status_value(responses[tid]))
                                for tid in allocated
                            ):
                                raise RuntimeError("store launch drain incomplete; retain GPU slots")
                    except Exception as cleanup_error:
                        payload["error"] += f"; cleanup failed: {cleanup_error}"
                        payload["retain_slots"] = True
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload, channel=FlexKVScatterChannel.STORE_START,
            )
        if payload["error"]:
            batch.error = payload["error"]
            batch.retain_slots = bool(payload.get("retain_slots"))
            if payload.get("retain_slots"):
                for start, context in zip(payload["stores"], contexts):
                    if start["task_id"] >= 0:
                        context.task_id = start["task_id"]
                        self._inflight_stores[start["rid"]] = start["task_id"]
                        self._inflight_store_contexts[start["rid"]] = context
            raise RuntimeError(f"[FlexKV] store batch failed: {payload['error']}")
        starts = payload["stores"]
        if len(starts) != len(stores):
            raise RuntimeError("[FlexKV] store-start batch length mismatch")
        result = []
        for store, prepared_store, context, start in zip(stores, prepared, contexts, starts):
            rid = store["rid"]
            slots, swa, n = prepared_store
            if start["rid"] != rid or start["slot_count"] != n:
                raise RuntimeError("[FlexKV] store-start rid/slot mismatch")
            if not start["active"]:
                self._log_cache_op(
                    context, "complete", "skipped", direction="D2H",
                    reason="already_cached" if n else "partial_block", tokens=0,
                )
                result.append(-1)
                continue
            task_id = int(start["task_id"])
            if task_id < 0:
                raise RuntimeError("[FlexKV] invalid store task id")
            if self._uses_pp_stage_mapping() and self._sync_ctx.is_pp_stage_leader and not self._sync_ctx.is_sync_leader:
                mask = np.asarray(start["unmatched_mask"], dtype=np.bool_)
                if len(mask) != n:
                    raise RuntimeError("[FlexKV] invalid per-PP store mask")
                self._report_pp_stage_mapping(
                    task_id, slots.numpy()[mask], store["mamba_slot_mapping"]
                )
            elif self._sync_ctx.should_send_slot_mapping_to_remote:
                mask = np.asarray(start["unmatched_mask"], dtype=np.bool_)
                if len(mask) != n:
                    raise RuntimeError("[FlexKV] invalid cross-node store mask")
                swa_mapping = None if swa is None else self._trim_swa_slot_mapping(
                    swa[mask] if start["unmatched_count"] else swa
                )
                self._send_slot_mapping_to_remote(task_id, slots[mask], swa_mapping)
            context.task_id = task_id
            self._inflight_stores[rid] = task_id
            self._inflight_store_contexts[rid] = context
            self._note_store_launched()
            self._log_cache_op(
                context, "launch", "running", direction="D2H",
                transfer_mode="no-layerwise", tokens=start["unmatched_count"],
            )
            result.append(task_id)
        return result

    def _reset_store_poll(self) -> None:
        self._store_poll_next_ts = 0.0
        self._store_poll_interval_s = _STORE_POLL_MIN_INTERVAL_S

    def _note_store_launched(self) -> None:
        """A new store should be observed soon even if older ones backed off."""
        self._store_poll_interval_s = _STORE_POLL_MIN_INTERVAL_S
        self._store_poll_next_ts = min(
            getattr(self, "_store_poll_next_ts", 0.0),
            time.monotonic() + _STORE_POLL_MIN_INTERVAL_S,
        )

    def _store_poll_due(self) -> bool:
        return time.monotonic() >= getattr(self, "_store_poll_next_ts", 0.0)

    def _advance_store_poll(self, progressed: bool) -> None:
        """Schedule the next leader poll: restart at MIN on progress, otherwise
        use the current gap and double it (capped at MAX) for the one after."""
        if progressed:
            gap = _STORE_POLL_MIN_INTERVAL_S
        else:
            gap = getattr(self, "_store_poll_interval_s", _STORE_POLL_MIN_INTERVAL_S)
        self._store_poll_next_ts = time.monotonic() + gap
        self._store_poll_interval_s = min(
            _STORE_POLL_MAX_INTERVAL_S, max(gap * 2, _STORE_POLL_MIN_INTERVAL_S)
        )

    def check_completed_stores(self) -> List[str]:
        """Return rids whose stores no longer read their source GPU slots.

        A PUT reports at its task-end op (the D2H into L2, see
        ``KVTaskManager.check_completed``), so a rid is returned once its KV is
        in CPU and the caller may release the GPU lock. H2DISK/H2REMOTE keep
        running from the CPU staging, which FlexKV pins until the graph drains,
        and the engine/runtime keeps driving that tail without this rid.
        """
        completed_rids: List[str] = []
        completed_by_rid: Dict[str, Any] = {}

        # Every rank changes _inflight_stores only from collective payloads
        # (STORE_START / STORE_COMPLETION / STORE_RESET), so all ranks agree
        # that it is empty and skip the STORE_COMPLETION scatter together.
        if not self._inflight_stores:
            self._reset_store_poll()
            return completed_rids

        # Pacing is leader-local: when it skips the RPC, followers still get
        # the (empty) scatter, so the per-tick collective stays in lockstep.
        if (self._sync_ctx.is_sync_leader and self.kv_manager is not None
                and self._store_poll_due()):
            fk_to_rid = {v: k for k, v in self._inflight_stores.items()}
            try:
                # Not ``completely``: waiting for the whole graph would hold the
                # GPU lock behind L3 (H2REMOTE) latency. try_wait returns only
                # tasks past D2H (RUNNING maps to SUCCESS) or terminal ones.
                completed_dict = (
                    self.kv_manager.try_wait(list(fk_to_rid)) or {}
                )
            except Exception as exc:  # noqa: BLE001
                rid = next(iter(self._inflight_stores))
                context = getattr(self, "_inflight_store_contexts", {}).get(rid)
                context = context or self._new_op_context(
                    "store", rid, task_id=self._inflight_stores[rid]
                )
                self._log_cache_op(
                    context,
                    "poll",
                    "failed",
                    task_id=-1,
                    flexkv_task_ids=list(fk_to_rid),
                    error=str(exc),
                )
                completed_dict = {}
            for fk_tid, response in completed_dict.items():
                status = _status_value(response)
                if not _is_terminal_status(status):
                    continue
                rid = fk_to_rid[fk_tid]
                completed_rids.append(rid)
                completed_by_rid[rid] = response
            self._advance_store_poll(bool(completed_rids))

        if self._sync_ctx.needs_sync:
            completed_rids = self._sync_ctx.scatter(
                completed_rids,
                channel=FlexKVScatterChannel.STORE_COMPLETION,
            )
        for rid in completed_rids:
            fk_tid = self._inflight_stores.pop(rid, None)
            if fk_tid is None:
                continue
            if self._sync_ctx.is_sync_leader:
                context = self._pop_context(
                    "_inflight_store_contexts", rid, "store", fk_tid
                )
                response = completed_by_rid.get(rid)
                self._log_cache_op(
                    context,
                    "complete",
                    _status_value(response),
                    direction="D2H",
                    transfer_mode="no-layerwise",
                )
            else:
                getattr(self, "_inflight_store_contexts", {}).pop(rid, None)
        if not self._inflight_stores:
            self._reset_store_poll()
        return completed_rids

    def wait_store(self, rid: str, timeout: float = 30.0) -> bool:
        """Block until a single store task identified by ``rid`` finishes."""
        fkv_task_id = self._inflight_stores.get(rid, -1)
        if fkv_task_id < 0:
            return True
        context = getattr(self, "_inflight_store_contexts", {}).get(rid)
        context = context or self._new_op_context(
            "store", rid, task_id=fkv_task_id
        )
        if not self._sync_ctx.is_sync_leader or self.kv_manager is None:
            self._inflight_stores.pop(rid, None)
            getattr(self, "_inflight_store_contexts", {}).pop(rid, None)
            return True
        try:
            resp = self.kv_manager.wait(
                [fkv_task_id], timeout=timeout, completely=True
            ) or {}
        except Exception as exc:  # noqa: BLE001
            self._log_cache_op(
                context,
                "poll",
                "failed",
                direction="D2H",
                transfer_mode="no-layerwise",
                error=str(exc),
            )
            return False
        status = _status_value(resp.get(fkv_task_id))
        if not _is_terminal_status(status):
            self._log_cache_op(
                context,
                "poll",
                status,
                direction="D2H",
                transfer_mode="no-layerwise",
            )
            return False
        self._inflight_stores.pop(rid, None)
        self._pop_context(
            "_inflight_store_contexts", rid, "store", fkv_task_id
        )
        success = status == KVResponseStatus.SUCCESS.value
        self._log_cache_op(
            context,
            "complete",
            status,
            direction="D2H",
            transfer_mode="no-layerwise",
        )
        return success

    # ------------------------------------------------------------------
    # Public API — prefetch
    # ------------------------------------------------------------------

    def prefetch_async(
        self,
        rid: str,
        token_ids: Sequence[int],
        sglang_req_id: Any = _SGLANG_REQ_ID_UNSET,
        namespace: Optional[List[str]] = None,
        *, candidate_start_token: int = 0,
    ) -> int:
        if not self._prefetch_enabled or not rid:
            if (
                rid and getattr(self, "_arrival_lookup_enabled", False)
                and self._sync_ctx.is_sync_leader
            ):
                self._issue_arrival_lookup(rid, token_ids, namespace, candidate_start_token)
            return -1
        if self._uses_queued_prefetch():
            return self._start_chunked_prefetch(rid, token_ids, candidate_start_token, namespace)
        context = self._new_op_context("prefetch", rid, sglang_req_id)
        task_id = -1
        planned_tokens = 0
        prefetch_error: Optional[Exception] = None
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                prefetch_result = self.kv_manager.prefetch_async(
                    token_ids=np.asarray(token_ids, dtype=np.int64),
                    namespace=namespace,
                    swa_aware=self._swa_kv_pool is not None,
                )
                # KVManager currently returns
                # ``(task_id, actual_prefetch_tokens)`` even though older
                # versions annotated this API as returning an int.  Accept
                # both shapes so the SGLang connector remains compatible
                # across FlexKV versions and never scatters a tuple as the
                # task id.
                task_id = (
                    prefetch_result[0]
                    if isinstance(prefetch_result, tuple)
                    else prefetch_result
                )
                if isinstance(prefetch_result, tuple) and len(prefetch_result) > 1:
                    planned_tokens = int(prefetch_result[1])
            except Exception as exc:  # noqa: BLE001
                prefetch_error = exc
                task_id = -1
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                {"task_id": task_id, "planned_tokens": planned_tokens},
                channel=FlexKVScatterChannel.PREFETCH_START,
            )
            task_id = payload["task_id"]
            planned_tokens = int(payload["planned_tokens"])
        if task_id >= 0:
            context.task_id = task_id
            self._ongoing_prefetches[rid] = task_id
            self._prefetch_contexts[rid] = context
            self._prefetch_planned_tokens[rid] = planned_tokens
            self._log_cache_op(
                context,
                "launch",
                "running",
                tokens=len(token_ids),
            )
        elif self._sync_ctx.is_sync_leader:
            self._log_cache_op(
                context,
                "complete",
                "failed",
                reason="task_not_created" if prefetch_error is None else None,
                error=str(prefetch_error) if prefetch_error is not None else None,
            )
        return task_id

    def check_prefetch_progress(self, rid: str) -> bool:
        if self._uses_queued_prefetch():
            return self._check_chunked_prefetch(rid)
        if not self._prefetch_enabled:
            return True
        task_id = self._ongoing_prefetches.get(rid, -1)
        if task_id < 0:
            return True
        done = False
        status = "running"
        loaded_tokens = 0
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                completed = self.kv_manager.try_wait(task_ids=[task_id]) or {}
            except Exception as exc:  # noqa: BLE001
                context = getattr(self, "_prefetch_contexts", {}).get(rid)
                context = context or self._new_op_context(
                    "prefetch", rid, task_id=task_id
                )
                self._log_cache_op(
                    context,
                    "poll",
                    "failed",
                    error=str(exc),
                )
                completed = {}
            if task_id in completed:
                response = completed[task_id]
                status = _status_value(response)
                done = _is_terminal_status(status)
                if done and status == KVResponseStatus.SUCCESS.value:
                    # Current FlexKV finalizes the authoritative reusable L3
                    # prefix in KVResponse.return_mask after REMOTE2H commits
                    # into the CPU tree.  Launch-time prefetch_async returns
                    # only a task id, so using that result for accounting
                    # silently reports real storage hits as host hits.
                    return_mask = getattr(response, "return_mask", None)
                    if return_mask is None:
                        # Compatibility with older managers that returned the
                        # planned token count at launch and no completion mask.
                        loaded_tokens = self._prefetch_planned_tokens.get(rid, 0)
                    elif isinstance(return_mask, list):
                        loaded_tokens = sum(
                            int(np.count_nonzero(mask)) for mask in return_mask
                        )
                    else:
                        loaded_tokens = int(np.count_nonzero(return_mask))
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                {
                    "done": done,
                    "status": status,
                    "loaded_tokens": loaded_tokens,
                },
                channel=FlexKVScatterChannel.PREFETCH_PROGRESS,
            )
            done = payload["done"]
            status = payload["status"]
            loaded_tokens = int(payload["loaded_tokens"])
        if done:
            self._ongoing_prefetches.pop(rid, None)
            self._prefetch_planned_tokens.pop(rid, None)
            self._prefetch_loaded_tokens[rid] = loaded_tokens
            context = self._pop_context("_prefetch_contexts", rid, "prefetch", task_id)
            self._log_cache_op(
                context,
                "complete",
                status,
            )
        return done

    @property
    def is_prefetch_leader(self):
        return bool(self._sync_ctx.is_sync_leader)

    @property
    def supports_queued_cpu_prefix_probe(self):
        return bool(not self.has_mamba and self.is_prefetch_leader and self.kv_manager is not None
                    and self.kv_manager.supports_queued_cpu_prefix_probe)

    @property
    def supports_cpu_prefix_probe(self):
        return self.supports_queued_cpu_prefix_probe

    def prepare_tokenizer_prefix(self, tokens, namespace=None):
        from flexkv.common.block import PreparedPrefix
        return PreparedPrefix(tokens, self.page_size, namespace)

    def _prepared_lock(self):
        return self.__dict__.setdefault("_prepared_prefix_lock", RLock())

    def bind_tokenizer_prefix(self, rid, prefix):
        from flexkv.common.block import PreparedPrefix
        if not rid or not isinstance(prefix, PreparedPrefix) or prefix.tokens_per_block != self.page_size:
            raise ValueError("invalid prepared prefix binding")
        with self._prepared_lock():
            tracked = self.__dict__.setdefault("_prepared_cpu_prefixes", OrderedDict())
            tracked[rid] = prefix
            tracked.move_to_end(rid)
            while len(tracked) > 1024:
                tracked.popitem(last=False)

    def _prepared_prefix_for(self, rid):
        with self._prepared_lock():
            return getattr(self, "_prepared_cpu_prefixes", {}).get(rid)

    def release_prepared_cpu_prefix(self, rid):
        with self._prepared_lock():
            getattr(self, "_prepared_cpu_prefixes", {}).pop(rid, None)

    def release_tokenizer_prefix(self, prefix):
        """Drop only bindings for this object; never release a request's lease."""
        with self._prepared_lock():
            tracked = getattr(self, "_prepared_cpu_prefixes", {})
            for rid, current in tuple(tracked.items()):
                if current is prefix:
                    del tracked[rid]

    def probe_tokenizer_prefixes(self, prefixes):
        prefixes = tuple(prefixes)
        if len(prefixes) > 1024:
            raise ValueError("CPU probe batch exceeds limit")
        if not prefixes:
            future = Future()
            future.set_result(([], []))
            return future
        if self.supports_queued_cpu_prefix_probe:
            future = self.kv_manager.submit_cpu_prefix_probe(
                prefixes, swa_aware=self._swa_kv_pool is not None,
            )
            if future is not None:
                return future
        future = Future()
        future.set_result(([None] * len(prefixes), ["CPU prefix probe unavailable"] * len(prefixes)))
        return future

    def probe_tokenizer_prefix(self, prefix):
        return self.probe_tokenizer_prefixes((prefix,))

    def submit_cpu_prefix_probe(self, queries):
        queries = tuple(queries)
        if not self.is_prefetch_leader:
            return None
        if len(queries) > 1024:
            raise ValueError("CPU probe batch exceeds limit")
        prepared = []
        with self._prepared_lock():
            for rid, tokens, namespace in queries:
                prefix = self._prepared_prefix_for(rid)
                if (prefix is None or len(tokens) > len(prefix.tokens)
                        or not prefix.covers(tokens, self.page_size, namespace)):
                    prefix = self.prepare_tokenizer_prefix(tokens, namespace)
                    self.bind_tokenizer_prefix(rid, prefix)
                prepared.append(prefix.for_cpu_probe(len(tokens)))
        return self.probe_tokenizer_prefixes(prepared)

    def sync_cpu_prefix_probe(self, payload):
        if self._sync_ctx.needs_sync:
            return self._sync_ctx.scatter(payload, channel=FlexKVScatterChannel.CPU_PREFIX_PROBE)
        return payload

    def start_prefetch_local(self, rid, token_ids, namespace=None, candidate_start_token=0,
                             prepared_prefix=None, min_load_tokens=0, bootstrap_query=False):
        """Scheduler-leader local offer; never performs a rank collective."""
        if not self.is_prefetch_leader or not getattr(self, "_chunked_prefetch", False) or not rid:
            return -1
        return self._start_chunked_prefetch(
            rid, token_ids, candidate_start_token, namespace, local=True,
            prepared_prefix=prepared_prefix, min_load_tokens=min_load_tokens,
            bootstrap_query=bootstrap_query,
        )

    @staticmethod
    def _prefetch_latency_p90(samples):
        if len(samples) < 4:
            return None
        ordered = sorted(samples)
        return ordered[(9 * len(ordered) - 1) // 10]

    def queued_prefetch_query_p90(self):
        return self._prefetch_latency_p90(getattr(self, "_prefetch_query_latency", ()))

    def queued_prefetch_read_p90(self):
        return self._prefetch_latency_p90(getattr(self, "_prefetch_read_latency", ()))

    def _record_prefetch_latencies(self, entry):
        snapshot = entry.get("progress")
        for kind in ("query", "read"):
            field = kind + "_latency_s"
            recorded = field + "_recorded"
            value = getattr(snapshot, field, None)
            if (
                not entry.get(recorded)
                and not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(value)
                and value >= 0
            ):
                samples = self.__dict__.setdefault(
                    "_prefetch_" + kind + "_latency", deque(maxlen=64)
                )
                samples.append(value)
                entry[recorded] = True

    @staticmethod
    def _snapshot_l3_prefix_end(snapshot):
        if snapshot is None or not getattr(snapshot, "lease_valid", False):
            return 0
        loaded_end = max((end for _, end in getattr(snapshot, "l3_loaded_spans", ())), default=0)
        if (getattr(snapshot, "terminal", False)
                or getattr(snapshot, "stop_reason", None) not in (None, "complete")
                or getattr(snapshot, "error", None)):
            return loaded_end
        target = getattr(snapshot, "planned_end_token", None)
        start = getattr(snapshot, "planned_start_token", 0)
        return max(loaded_end, target if target is not None and target > start else 0)

    def observed_l3_prefix_end(self, rid):
        """Read an absolute L3 planning hint without RPCs, polling or collectives."""
        entry = getattr(self, "_prefetch_sessions", {}).get(rid)
        if entry is not None:
            if self.is_prefetch_leader:
                if entry.get("error") or not getattr(self, "_chunked_prefetch", False):
                    return 0
                return self._snapshot_l3_prefix_end(entry.get("progress"))
            return getattr(self, "_queued_prefetch_l3_targets", {}).get(rid, 0)
        return max((end for _, end in getattr(self, "_prefetch_loaded_spans", {}).get(rid, ())), default=0)

    def _cache_prefetch_storage_metrics(self, metrics):
        if not isinstance(metrics, dict):
            return
        if metrics == getattr(self, "_prefetch_storage_metrics", {}):
            return
        values = {
            name: value for name, value in metrics.items()
            if isinstance(name, str) and not isinstance(value, bool)
            and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
        }
        if values:
            self._prefetch_storage_metrics = values

    def get_recs_metrics(self):
        """Return the last owner observation; never issue a control request."""
        return dict(getattr(self, "_prefetch_storage_metrics", {}))

    def _prefetch_storage_metrics_delta(self):
        metrics = getattr(self, "_prefetch_storage_metrics", {})
        if not metrics or metrics == getattr(
            self, "_last_synced_prefetch_storage_metrics", None
        ):
            return None
        published = dict(metrics)
        self._last_synced_prefetch_storage_metrics = published
        return published

    def local_prefetch_snapshot(self, rid):
        """Inspect already received owner state without RPC, waits or collectives."""
        entry = getattr(self, "_prefetch_sessions", {}).get(rid)
        if entry is None:
            return None
        if self.is_prefetch_leader:
            self._harvest_prefetch_admission(entry)
        snapshot = entry.get("progress")
        terminal = bool(snapshot is not None and snapshot.terminal)
        lease_valid = bool(snapshot is not None and snapshot.lease_valid)
        return dict(
            ticket=entry["ticket"],
            admission_state=entry.get("admission_state", "pending"),
            terminal=terminal,
            lease_valid=lease_valid,
            reusable_end=snapshot.reusable_prefix_end_token if lease_valid else 0,
            spans=snapshot.l3_loaded_spans if lease_valid else (),
            metadata_complete=bool(
                snapshot is not None and snapshot.planned_end_token is not None
            ),
            metadata_done=bool(
                snapshot is not None
                and (getattr(snapshot, "query_latency_s", None) is not None or terminal)
            ),
            read_started_at=getattr(snapshot, "read_started_at", None),
            read_complete=bool(getattr(snapshot, "read_complete", False)),
            benefit_tokens=max(
                0,
                (getattr(snapshot, "planned_end_token", None) or 0)
                - getattr(snapshot, "planned_start_token", 0),
            ),
            error=entry.get("error") or getattr(snapshot, "error", None),
        )

    @property
    def has_queued_prefetch_commands(self):
        return any(
            entry.get("admission") is not None and not entry["admission"].done()
            for entry in getattr(self, "_prefetch_sessions", {}).values()
        )

    @property
    def formal_prefetch_query_backlog(self):
        pending = 0
        for entry in getattr(self, "_prefetch_sessions", {}).values():
            snapshot = entry.get("progress")
            if (
                not entry.get("bootstrap_query", False)
                and not getattr(snapshot, "terminal", False)
                and getattr(snapshot, "query_latency_s", None) is None
            ):
                pending += 1
        return pending > 1

    @property
    def tokenizer_prefetch_state(self):
        return {rid: self.local_prefetch_snapshot(rid)
                for rid in tuple(getattr(self, "_prefetch_sessions", {}))}

    def sync_early_prefetch(self, payload, *, retire_only=False):
        """One shared frame; only a newly synchronized ticket carries owned IDs."""
        previous = getattr(self, "_early_prefetch_sync_entries", {})
        retired = ()
        if self.is_prefetch_leader:
            if retire_only:
                payload = {"entries": previous}
            if not isinstance(payload, dict) or not isinstance(payload.get("entries", {}), dict):
                raise ValueError("early prefetch entries must be a RID dictionary")
            wire = dict(payload)
            wire_entries = {}
            for rid, record in payload.get("entries", {}).items():
                ticket = record["ticket"]
                session = self._prefetch_sessions.get(rid)
                admission = getattr(self, "_prefetch_admissions", {}).get(rid)
                live = session is not None and session["ticket"] == ticket
                retained = (rid in getattr(self, "_prefetch_result_sessions", {})
                            and admission is not None and admission.ticket == ticket)
                if not live and not retained:
                    continue
                item = dict(record)
                if previous.get(rid, {}).get("ticket") == ticket:
                    item.pop("token_ids", None)
                elif "token_ids" not in item:
                    if session is None:
                        raise ValueError("new early ticket requires token_ids")
                    item["token_ids"] = session["token_ids"]
                wire_entries[rid] = item
            wire["entries"] = wire_entries
            retired = tuple(getattr(self, "_early_prefetch_retired", ()))
            wire["retired"] = retired
            wire["l3_target_tokens"] = {
                rid: self.observed_l3_prefix_end(rid) for rid in wire_entries
            }
            wire.pop("storage_metrics", None)
            metrics_delta = self._prefetch_storage_metrics_delta()
            if metrics_delta is not None:
                wire["storage_metrics"] = metrics_delta
            for name in ("ready", "states", "wait"):
                if isinstance(wire.get(name), dict):
                    wire[name] = {rid: value for rid, value in wire[name].items() if rid in wire_entries}
        else:
            wire = payload
        if self._sync_ctx.needs_sync:
            wire = self._sync_ctx.scatter(wire, channel=FlexKVScatterChannel.EARLY_PREFETCH)
        if not isinstance(wire, dict) or not isinstance(wire.get("entries", {}), dict):
            raise ValueError("early prefetch entries must be a RID dictionary")
        entries = wire.get("entries", {})
        if len(entries) > 1024:
            raise ValueError("early prefetch sync batch exceeds limit")
        wire_retired = wire.get("retired", ())
        if not isinstance(wire_retired, (tuple, list)):
            raise ValueError("invalid retired prefetch identities")
        for identity in wire_retired:
            if (not isinstance(identity, (tuple, list)) or len(identity) != 2
                    or not isinstance(identity[0], str) or not identity[0]
                    or isinstance(identity[1], bool) or not isinstance(identity[1], int)
                    or identity[1] < 0):
                raise ValueError("invalid retired prefetch identity")
        if not self.is_prefetch_leader:
            for rid, ticket in wire_retired:
                existing = self._prefetch_sessions.get(rid)
                if existing is not None and existing["ticket"] == ticket:
                    self._prefetch_sessions.pop(rid)
                admission = getattr(self, "_prefetch_admissions", {}).get(rid)
                if admission is not None and admission.ticket == ticket:
                    self._prefetch_admissions.pop(rid)
        restored = {}
        for rid, record in entries.items():
            ticket = record["ticket"]
            old = previous.get(rid)
            existing = self._prefetch_sessions.get(rid)
            item = dict(record)
            ids = item.get("token_ids")
            if ids is None:
                if old is None or old["ticket"] != ticket:
                    raise ValueError("unknown early ticket has no token_ids")
                tokens = old["token_ids"]
            else:
                tokens = (np.asarray(ids, dtype=np.int64) if self.is_prefetch_leader
                          else np.array(ids, dtype=np.int64, copy=True))
                tokens.setflags(write=False)
            candidate = item.get("candidate_start_token", 0)
            namespace = _prefetch_namespace(item.get("namespace"))
            if (not isinstance(rid, str) or not rid or isinstance(ticket, bool)
                    or not isinstance(ticket, int) or ticket < 0 or tokens.ndim != 1
                    or isinstance(candidate, bool) or not isinstance(candidate, int)
                    or not 0 <= candidate <= len(tokens) or candidate % self.page_size
                    or any(not isinstance(part, str) for part in namespace or ())):
                raise ValueError("invalid early prefetch identity")
            item["token_ids"] = tokens
            item["namespace"] = namespace
            restored[rid] = item
            if not self.is_prefetch_leader:
                if existing is not None:
                    if existing["ticket"] != ticket:
                        if not existing.get("early"):
                            raise ValueError("early ticket conflicts with a formal request")
                        self._prefetch_sessions.pop(rid)
                        existing = None
                    elif (_prefetch_namespace(existing.get("namespace")) != namespace
                          or existing["candidate_start_token"] != candidate
                          or not np.array_equal(existing["token_ids"], tokens)):
                        raise ValueError("early ticket identity changed")
                known = old is not None and old["ticket"] == ticket
                if existing is None and not known:
                    self._prefetch_sessions[rid] = dict(
                        ticket=ticket, token_ids=tokens, namespace=namespace,
                        candidate_start_token=candidate, admission=None, handle=None,
                        progress=None, lookup=None, demand=False, error=None,
                        admission_state="pending", early=True,
                    )
                    self.__dict__.setdefault("_prefetch_admissions", {})[rid] = PrefetchTicketAdmission(ticket, "pending")
                    self._next_prefetch_ticket = max(getattr(self, "_next_prefetch_ticket", 0), ticket + 1)
        if not self.is_prefetch_leader:
            for rid in previous.keys() - restored.keys():
                existing = self._prefetch_sessions.get(rid)
                if (existing is not None and existing.get("early")
                        and existing["ticket"] == previous[rid]["ticket"]):
                    self._prefetch_sessions.pop(rid)
                    getattr(self, "_prefetch_admissions", {}).pop(rid, None)
                    getattr(self, "_queued_prefetch_l3_targets", {}).pop(rid, None)
            targets = self.__dict__.setdefault("_queued_prefetch_l3_targets", {})
            for rid, record in restored.items():
                entry = self._prefetch_sessions.get(rid)
                if entry is not None and entry["ticket"] == record["ticket"]:
                    target = wire.get("l3_target_tokens", {}).get(rid, 0)
                    if isinstance(target, int) and not isinstance(target, bool) and 0 <= target <= len(record["token_ids"]):
                        targets[rid] = target
            self._cache_prefetch_storage_metrics(wire.get("storage_metrics"))
        self._early_prefetch_sync_entries = restored
        self._early_prefetch_sync_active = True
        if self.is_prefetch_leader:
            getattr(self, "_early_prefetch_retired", set()).difference_update(retired)
        result = dict(wire)
        result["entries"] = restored
        return result

    def _uses_queued_prefetch(self):
        return bool(getattr(self, "_queued_prefetch", getattr(self, "_chunked_prefetch", False)))

    def _start_chunked_prefetch(self, rid, token_ids, candidate_start_token=0, namespace=None,
                                *, local=False, prepared_prefix=None, min_load_tokens=0,
                                bootstrap_query=False):
        if (isinstance(candidate_start_token, bool) or not isinstance(candidate_start_token, int)
                or not 0 <= candidate_start_token <= len(token_ids) or candidate_start_token % self.page_size):
            raise ValueError("candidate_start_token must be a page-aligned request offset")
        existing = self._prefetch_sessions.get(rid)
        if existing is not None:
            same = True
            if local or existing.get("early"):
                incoming = np.asarray(token_ids)
                owned = existing["token_ids"]
                same = (incoming.ndim == 1
                        and _prefetch_namespace(existing.get("namespace")) == _prefetch_namespace(namespace)
                        and len(incoming) >= len(owned)
                        and np.array_equal(owned, incoming[:len(owned)]))
                if local:
                    same = (same and len(incoming) == len(owned)
                            and existing["candidate_start_token"] == candidate_start_token)
                canonical = existing.get("prepared_prefix")
                if same and canonical is not None and len(incoming) <= len(canonical.tokens):
                    same = canonical.covers(incoming, self.page_size, namespace)
            if not same:
                if local:
                    raise ValueError("early prefetch identity differs from the formal request")
                self.cancel_prefetch(rid)
            else:
                if not local:
                    existing["early"] = False
                return existing["ticket"]
        self._release_prefetch_result(rid)
        getattr(self, "_queued_prefetch_l3_targets", {}).pop(rid, None)
        self._prefetch_loaded_spans.pop(rid, None)
        self._prefetch_loaded_tokens.pop(rid, None)
        ticket = getattr(self, "_next_prefetch_ticket", 0)
        self._next_prefetch_ticket = ticket + 1
        entry = dict(
            ticket=ticket,
            admission=None,
            handle=None,
            progress=None,
            demand=False,
            error=None,
            lookup=None,
            admission_state="pending",
            early=local,
            bootstrap_query=bootstrap_query,
            candidate_start_token=candidate_start_token,
        )
        payload = {"ticket": ticket, "error": None}
        if self._sync_ctx.is_sync_leader:
            try:
                # One packed snapshot owns the caller's mutable array. Both
                # admissions reuse this same read-only NumPy buffer.
                tokens = as_immutable_int64_tokens(token_ids)
                entry["token_ids"] = tokens
                entry["namespace"] = _prefetch_namespace(namespace)
                prefix = prepared_prefix if prepared_prefix is not None else self._prepared_prefix_for(rid)
                if prefix is not None and not prefix.covers(tokens, self.page_size, namespace):
                    prefix = None
                entry["prepared_prefix"] = prefix
                kwargs = dict(
                    token_ids=tokens,
                    namespace=list(entry["namespace"]) if entry["namespace"] is not None else None,
                )
                if self._chunked_prefetch:
                    kwargs["options"] = replace(
                        self._chunked_prefetch_options,
                        candidate_start_token=candidate_start_token,
                        swa_aware=self._swa_kv_pool is not None,
                        min_load_tokens=min_load_tokens,
                        bootstrap_query=bootstrap_query,
                    )
                    if prefix is not None:
                        kwargs["prepared_prefix"] = prefix
                else:
                    kwargs["swa_aware"] = self._swa_kv_pool is not None
                action = "legacy_start"
                if self._chunked_prefetch:
                    action = "start_report" if getattr(self, "_admission_observation", False) else "start"
                entry["admission"] = self.kv_manager.prefetch_control_async(action, **kwargs)
            except Exception as exc:
                payload["error"] = str(exc)
        if not local and self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload, channel=FlexKVScatterChannel.PREFETCH_START,
            )
        if payload["error"]:
            raise RuntimeError("FlexKV prefetch submission failed: " + payload["error"])
        entry["ticket"] = payload["ticket"]
        self._prefetch_sessions[rid] = entry
        if not hasattr(self, "_prefetch_admissions"):
            self._prefetch_admissions = {}
        self._prefetch_admissions[rid] = PrefetchTicketAdmission(entry["ticket"], "pending")
        # A ticket represents pending admission, not a cache miss. No scheduler
        # thread waits for the server to assign the actual handle.
        return entry["ticket"]

    @staticmethod
    def _finish_prefetch_lookup(target, completed):
        try:
            result = completed.result()
        except Exception as exc:
            target.set_exception(exc)
        else:
            target.set_result(result)

    def _prepare_completed_prefetch_lookups(self, progress, lookups):
        # Run on completion, not the next scheduler tick. These immutable
        # records own every possible late GET before cancellation can retire
        # its prefetch lease. No scheduler dictionaries or collectives here.
        try:
            snapshots = progress.result()
            if isinstance(snapshots, tuple):
                snapshots = snapshots[0]
        except Exception as exc:
            for _, lookup in lookups:
                lookup.future.set_exception(exc)
            return
        for handle, lookup in lookups:
            try:
                if not self._queued_prefetch_terminal(snapshots.get(handle)):
                    lookup.future.set_result(None)
                    continue
                future = self.kv_manager.get_match_async(
                    token_ids=lookup.token_ids,
                    token_mask=lookup.token_mask,
                    cpu_only=self._chunked_prefetch,
                    swa_aware=self._swa_kv_pool is not None,
                    namespace=list(lookup.namespace) if lookup.namespace is not None else None,
                    pp_stage_restore=self._pp_stage_hold_enabled(),
                    **({"mamba_aware": True} if self.has_mamba else {}),
                    **({"count_only": True} if os.getenv("FLEXKV_LOOKUP_COUNT_ONLY", "1") != "0" else {}),
                    **({"prepared_prefix": lookup.prepared_prefix} if lookup.prepared_prefix is not None else {}),
                )
                future.add_done_callback(
                    lambda done, target=lookup.future: self._finish_prefetch_lookup(target, done)
                )
            except Exception as exc:
                lookup.future.set_exception(exc)

    def poll_prefetch_progress(self):
        """Refresh queued-prefetch snapshots without deciding any request.

        Harvests completed progress RPCs and issues the next one, so a scheduler
        pass that builds no batch still advances readiness instead of leaving
        every verdict until the next batch is built -- a whole forward later
        when the scheduler yields to prefetch.

        The authoritative verdict stays in check_prefetch_progress: this takes
        no rank collective and runs on the sync leader only, so callers need not
        agree on how often they invoke it. Best effort by design -- a transport
        failure is surfaced and handled by that check, which every rank reaches
        together.
        """
        if not self._uses_queued_prefetch() or not self._sync_ctx.is_sync_leader:
            return
        if not self._prefetch_sessions:
            return
        now = time.monotonic()
        if now - getattr(self, "_prefetch_drive_at", 0.0) < _PREFETCH_DRIVE_MIN_INTERVAL_S:
            return
        self._prefetch_drive_at = now
        try:
            self._poll_queued_prefetch()
        except Exception as exc:
            logger.debug("[FlexKV] prefetch progress refresh deferred: %s", exc)

    def _harvest_prefetch_admission(self, entry):
        admission = entry.get("admission")
        if (entry["handle"] is not None or entry["error"] or admission is None
                or not admission.done()):
            return
        try:
            result = admission.result()
            if isinstance(result, PrefetchAdmissionResult):
                entry["admission_state"] = result.state
                if result.state != "admitted":
                    entry["error"] = result.state
                    return
                if result.handle is None:
                    raise RuntimeError("admitted prefetch lacks a handle")
                result = result.handle
            entry["handle"] = result
            entry["admission_state"] = "admitted"
        except Exception as exc:
            entry["admission_state"] = "transport_unknown"
            entry["error"] = str(exc)

    def observe_prefetch_admissions(self, rids):
        payload = {}
        if self._sync_ctx.is_sync_leader:
            for rid in rids:
                entry = self._prefetch_sessions.get(rid)
                if entry is not None:
                    self._harvest_prefetch_admission(entry)
                    payload[rid] = PrefetchTicketAdmission(
                        entry["ticket"], entry.get("admission_state", "pending"))
                else:
                    previous = getattr(self, "_prefetch_admissions", {}).get(rid)
                    if previous is not None:
                        payload[rid] = previous
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(payload, channel=FlexKVScatterChannel.PREFETCH_ADMISSION)
        if not hasattr(self, "_prefetch_admissions"):
            self._prefetch_admissions = {}
        self._prefetch_admissions.update(payload)
        return payload

    def _poll_queued_prefetch(self):
        for entry in self._prefetch_sessions.values():
            self._harvest_prefetch_admission(entry)
        pending = getattr(self, "_prefetch_progress_batch", None)
        if pending is not None:
            future, entries = pending
            if not future.done():
                return
            try:
                snapshots = future.result()
                report = isinstance(snapshots, tuple)
                if report:
                    snapshots, metrics = snapshots
                    self._cache_prefetch_storage_metrics(metrics)
                for entry in entries:
                    entry["progress"] = snapshots.get(entry["handle"])
                    self._record_prefetch_latencies(entry)
                    if not report:
                        self._cache_prefetch_storage_metrics(
                            getattr(entry["progress"], "storage_metrics", None)
                        )
            except Exception as exc:
                for entry in entries:
                    entry["error"] = str(exc)
            self._prefetch_progress_batch = None
        entries = [
            entry for entry in self._prefetch_sessions.values()
            if entry["handle"] is not None and not entry["error"]
            and not self._queued_prefetch_terminal(entry["progress"])
        ]
        if entries:
            handles = [entry["handle"] for entry in entries]
            if self._chunked_prefetch:
                kwargs = dict(
                    handles=handles,
                    demand_handles=[e["handle"] for e in entries if e["demand"]],
                )
                if getattr(self, "_storage_metrics_observation", False):
                    kwargs["include_storage_metrics"] = True
            else:
                kwargs = dict(task_ids=handles)
            lookups = []
            for entry in entries:
                previous = entry["lookup"]
                if previous is None:
                    mask = np.ones(entry["token_ids"].size, dtype=np.bool_)
                    mask[:entry["candidate_start_token"]] = False
                    mask.setflags(write=False)
                else:
                    mask = previous.token_mask
                lookup = _PrefetchLookup(
                    entry["token_ids"], mask, entry["namespace"], Future(), entry.get("prepared_prefix"),
                )
                entry["lookup"] = lookup
                lookups.append((entry["handle"], lookup))
            try:
                future = self.kv_manager.prefetch_control_async(
                    "progress" if self._chunked_prefetch else "legacy_progress", **kwargs,
                )
            except Exception as exc:
                for _, lookup in lookups:
                    lookup.future.set_exception(exc)
                raise
            self._prefetch_progress_batch = (future, entries)
            future.add_done_callback(
                lambda done: self._prepare_completed_prefetch_lookups(done, lookups)
            )
        self._reap_prefetch_retirements()

    def _queued_prefetch_terminal(self, snapshot):
        if snapshot is None:
            return False
        return (
            snapshot.terminal if self._chunked_prefetch
            else _is_terminal_status(_status_value(snapshot))
        )

    def _check_chunked_prefetch(self, rid):
        entry = self._prefetch_sessions.get(rid)
        if entry is None:
            return True
        entry["demand"] = True
        entry["early"] = False
        payload = dict(done=False, error=None, handle=None, loaded_tokens=0, spans=(),
                       l3_target_tokens=0,
                       admission=PrefetchTicketAdmission(entry["ticket"], "pending"))
        if self._sync_ctx.is_sync_leader:
            try:
                self._poll_queued_prefetch()
                payload["error"] = entry["error"]
                payload["admission"] = PrefetchTicketAdmission(
                    entry["ticket"], entry.get("admission_state", "pending"))
                snapshot = entry["progress"]
                payload["l3_target_tokens"] = self.observed_l3_prefix_end(rid)

                if (
                    self._queued_prefetch_terminal(snapshot)
                    and entry["lookup"] is not None
                ):
                    payload.update(done=True, handle=entry["handle"])
                    if self._chunked_prefetch:
                        if snapshot.lease_valid:
                            payload.update(loaded_tokens=snapshot.loaded_tokens, spans=snapshot.l3_loaded_spans)
                    elif _status_value(snapshot) == KVResponseStatus.SUCCESS.value:
                        mask = getattr(snapshot, "return_mask", None)
                        payload["loaded_tokens"] = (
                            sum(int(np.count_nonzero(m)) for m in mask)
                            if isinstance(mask, list) else int(np.count_nonzero(mask))
                        )
            except Exception as exc:
                payload["error"] = str(exc)
            metrics_delta = self._prefetch_storage_metrics_delta()
            if metrics_delta is not None:
                payload["storage_metrics"] = metrics_delta
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload, channel=FlexKVScatterChannel.PREFETCH_PROGRESS,
            )
        if not hasattr(self, "_prefetch_admissions"):
            self._prefetch_admissions = {}
        self._prefetch_admissions[rid] = payload["admission"]
        self.__dict__.setdefault("_queued_prefetch_l3_targets", {})[rid] = payload.get("l3_target_tokens", 0)
        self._cache_prefetch_storage_metrics(payload.get("storage_metrics"))
        if payload["error"]:
            # A failed prefetch denies this request an accelerator, not a
            # correct result: there is nothing for the scheduler to repair, and
            # raising here kills an engine that could have served the prefill
            # from scratch. Admission refusals ("prefetch session capacity
            # exhausted", "prefetch admission is closed") are the common case
            # and are expected under load, because the coordinator counts
            # retained result leases towards max_sessions.
            #
            # Every rank took the same branch: `error` travelled through the
            # scatter above, so abandoning here stays collective.
            self._abandon_queued_prefetch(rid, payload["error"])
            return True
        if not payload["done"]:
            return False
        self._prefetch_sessions.pop(rid)
        if self._sync_ctx.is_sync_leader:
            self._prepared_lookups[rid] = entry["lookup"]
        self._prefetch_result_sessions[rid] = payload["handle"]
        self._prefetch_loaded_tokens[rid] = payload["loaded_tokens"]
        self._prefetch_loaded_spans[rid] = payload["spans"]
        self._queued_prefetch_l3_targets[rid] = max((end for _, end in payload["spans"]), default=0)
        return True

    def _retire_prefetch_admission(self, admission, lookup=None):
        """Drain late GET admission/cancellation before releasing its source.

        Completion callbacks only enqueue work on the existing state owner;
        they never call a synchronous manager API or a rank collective.
        """
        retired = Future()
        manager, chunked = self.kv_manager, self._chunked_prefetch

        def released(future):
            try:
                future.result()
                retired.set_result(None)
            except Exception as exc:
                retired.set_exception(exc)

        def admitted(future):
            try:
                handle = future.result()
                if isinstance(handle, PrefetchAdmissionResult):
                    if handle.handle is None:
                        retired.set_result(None)
                        return
                    handle = handle.handle
            except Exception:
                retired.set_result(None)  # No session was created.
                return
            try:
                release = manager.prefetch_control_async(
                    "release" if chunked else "legacy_release",
                    **({"handle": handle} if chunked else {"task_ids": [handle]}),
                )
                release.add_done_callback(released)
            except Exception as exc:
                retired.set_exception(exc)

        def lookup_cancelled(future):
            try:
                future.result()
            except Exception as exc:
                # Retain the source lease if held-GET cleanup is not proven.
                retired.set_exception(exc)
                return
            admission.add_done_callback(admitted)

        def lookup_admitted(future):
            try:
                result = future.result()
            except Exception:
                result = None  # Failed admission created no held task.
            if result is not None:
                task_id, mask = result
                if task_id >= 0 and mask is not None and np.any(mask):
                    try:
                        manager.cancel_async([task_id]).add_done_callback(lookup_cancelled)
                    except Exception as exc:
                        retired.set_exception(exc)
                    return
            # Zero-hit GETs are already complete and must not be cancelled.
            admission.add_done_callback(admitted)

        if lookup is None:
            admission.add_done_callback(admitted)
        else:
            lookup.future.add_done_callback(lookup_admitted)
        self._prefetch_retirements = [
            future for future in getattr(self, "_prefetch_retirements", ())
            if not future.done() or future.exception() is not None
        ]
        self._prefetch_retirements.append(retired)

    def _reap_prefetch_retirements(self):
        """Settle finished retirements without failing the calling request.

        A retirement only releases a prefetch lease, so a failure here leaks
        nothing the scheduler could repair: either the server already freed the
        resources, or it retained them and its own TTL reap will.

        Two reasons this must not propagate. First, retirements are reaped from
        _poll_queued_prefetch(), which runs inside _check_chunked_prefetch(rid)
        for an unrelated rid -- raising reports one request's cleanup failure as
        another request's prefetch failure, and that error is then scattered to
        every CP rank and kills the engine. Second, the pending list has to be
        rebuilt before raising: the previous version raised beforehand, so a
        failed Future stayed in the list forever and every later poll re-raised
        it, leaving the connector permanently broken.
        """
        pending, failures = [], []
        for future in getattr(self, "_prefetch_retirements", ()):
            if not future.done():
                pending.append(future)
                continue
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001
                failures.append(exc)
        self._prefetch_retirements = pending
        if not failures:
            return
        # Rate limited: a transport-level fault fails every queued retirement
        # at once, and this runs on the scheduler's hot path once per tick.
        total = getattr(self, "_retirement_failures", 0) + len(failures)
        self._retirement_failures = total
        now = time.monotonic()
        if total - len(failures) < 5 or now - getattr(self, "_retirement_logged_at", 0) >= 60:
            self._retirement_logged_at = now
            logger.warning(
                "[FlexKV] prefetch lease retirement failed (lease dropped, "
                "total=%d): %s", total, failures[0],
            )

    def _release_prefetch_result(self, rid):
        getattr(self, "_queued_prefetch_l3_targets", {}).pop(rid, None)
        lookup = getattr(self, "_prepared_lookups", {}).pop(rid, None)
        handle = getattr(self, "_prefetch_result_sessions", {}).pop(rid, None)
        if handle is not None and self._sync_ctx.is_sync_leader:
            admission = Future()
            admission.set_result(handle)
            self._retire_prefetch_admission(admission, lookup)

    def _abandon_queued_prefetch(self, rid, error):
        """Drop a failed prefetch and let the request prefill uncached.

        Retires whatever the failed attempt may still own. A rejected
        admission created no session, and _retire_prefetch_admission already
        treats a failed admission Future as a no-op; an ambiguous transport
        failure may have created one on the server, which its TTL reap
        collects. Either way no lease can leak from here.
        """
        admission = getattr(self, "_prefetch_admissions", {}).get(rid)
        self.cancel_prefetch(rid)
        if admission is not None:
            self._prefetch_admissions[rid] = admission
        # Rate limited: admission refusals are a per-request event once the
        # coordinator is saturated, and this runs on the scheduler's hot path.
        total = getattr(self, "_abandoned_prefetches", 0) + 1
        self._abandoned_prefetches = total
        now = time.monotonic()
        if total <= 5 or now - getattr(self, "_abandoned_logged_at", 0) >= 60:
            self._abandoned_logged_at = now
            logger.warning(
                "[FlexKV] prefetch abandoned, serving the prefill uncached "
                "(total=%d): %s", total, error,
            )

    def _drain_queued_prefetch(self):
        for future in getattr(self, "_prefetch_retirements", ()):
            future.result(timeout=30)
        self._prefetch_retirements = []
        pending = getattr(self, "_prefetch_progress_batch", None)
        if pending is not None:
            pending[0].result(timeout=30)
            self._prefetch_progress_batch = None
        deadline = time.monotonic() + 30
        while not self.kv_manager.prefetch_control_async("drained").result(timeout=30):
            if time.monotonic() >= deadline:
                raise TimeoutError("prefetch reset drain timed out; resources retained")
            time.sleep(0.002)

    def peek_prefetch_loaded_span(self, rid):
        spans = getattr(self, "_prefetch_loaded_spans", {}).get(rid, ())
        tokens = int(getattr(self, "_prefetch_loaded_tokens", {}).get(rid, 0))
        return tokens, spans[0][0] if spans else None

    def pop_prefetch_loaded_span(self, rid):
        spans = getattr(self, "_prefetch_loaded_spans", {}).pop(rid, ())
        tokens = self.pop_prefetch_loaded_tokens(rid)
        return tokens, spans[0][0] if spans else None

    def pop_prefetch_loaded_tokens(self, rid: str) -> int:
        """Return the successfully materialized REMOTE2H prefix once."""
        return int(self._prefetch_loaded_tokens.pop(rid, 0))

    def cancel_prefetch(self, rid: str, *, ticket: Optional[int] = None):
        self._assert_retrieve_release_safe(rid)
        if ticket is not None:
            if isinstance(ticket, bool) or not isinstance(ticket, int) or ticket < 0:
                raise ValueError("prefetch ticket must be a nonnegative integer")
            entry = getattr(self, "_prefetch_sessions", {}).get(rid)
            admission = getattr(self, "_prefetch_admissions", {}).get(rid)
            current = entry["ticket"] if entry is not None else getattr(admission, "ticket", None)
            if current != ticket:
                return False
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Cannot cancel a layerwise batch with unknown launch status")
        if rid in getattr(self, "_prepared_layerwise_loads", {}):
            self.release_pending(rid)
        getattr(self, "_queued_prefetch_l3_targets", {}).pop(rid, None)
        self.release_prepared_cpu_prefix(rid)
        admission = getattr(self, "_prefetch_admissions", {}).pop(rid, None)
        self._drop_arrival_lookup(rid)
        if self._uses_queued_prefetch():
            entry = self._prefetch_sessions.pop(rid, None)
            if (self._sync_ctx.is_sync_leader and self._sync_ctx.needs_sync
                    and getattr(self, "_early_prefetch_sync_active", False)):
                retired_ticket = entry["ticket"] if entry is not None else getattr(admission, "ticket", None)
                if retired_ticket is not None:
                    self.__dict__.setdefault("_early_prefetch_retired", set()).add((rid, retired_ticket))
            if entry is not None and self._sync_ctx.is_sync_leader:
                self._retire_prefetch_admission(entry["admission"], entry["lookup"])
            self._release_prefetch_result(rid)
            self._prefetch_loaded_spans.pop(rid, None)
            self._prefetch_loaded_tokens.pop(rid, None)
            self.release_pending(rid)
            return
        lookup_task = self._pending_lookups.pop(rid, None)
        if lookup_task is not None and self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            self.kv_manager.cancel([lookup_task])
        lookup_context = getattr(self, "_pending_lookup_contexts", {}).pop(rid, None)
        if lookup_context is not None:
            lookup_context.operation = "load"
            self._log_cache_op(
                lookup_context,
                "complete",
                "cancelled",
                reason="caller_cancelled",
            )
        # Running tasks keep ownership until their graph drains (see
        # KVTaskManager._cancel_task); unlaunched tasks roll back immediately.
        task_id = self._ongoing_prefetches.pop(rid, -1)
        if task_id >= 0 and self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            self.kv_manager.cancel([task_id])
        self._prefetch_planned_tokens.pop(rid, None)
        self._prefetch_loaded_tokens.pop(rid, None)
        context = getattr(self, "_prefetch_contexts", {}).pop(rid, None)
        if context is not None:
            self._log_cache_op(
                context,
                "complete",
                "cancelled",
                task_id=task_id,
                reason="caller_cancelled",
            )

    # ------------------------------------------------------------------
    # Layerwise transfer hooks
    # ------------------------------------------------------------------

    def register_layer_transfer_counter(self, kvcache: Any) -> None:
        """Register the FlexKVLayerDoneCounter onto sglang's KV pool so
        each forward layer blocks on its eventfd. No-op when layerwise
        is disabled."""
        if (
            self.layer_done_counter is None
            or kvcache is None
            or not hasattr(kvcache, "register_layer_transfer_counter")
        ):
            return
        kvcache.register_layer_transfer_counter(self.layer_done_counter)

    @property
    def layerwise_pipelined(self) -> bool:
        """Are layerwise slot lifetimes GPU-driven rather than batch-bound?

        Decided by the worker during the eventfd handshake (it is the side
        that creates the events), so this is only meaningful afterwards.
        """
        return (
            self.layer_done_counter is not None
            and self.layer_done_counter.pipelined
        )

    def seal_layerwise_batch(self) -> int:
        """Close the batch under assembly and return the slot it loaded into.

        The scheduler calls this once per batch, after admission: from here on
        no further restore may join, and the returned slot travels with the
        batch to the forward that must wait on it. -1 means nothing was
        loaded.

        Only pipelined slots need this. Without it the slot is implicit --
        there can only be one live at a time -- which is exactly the property
        that prevented batch N+1's transfer from starting during batch N.
        """
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Cannot seal a layerwise batch with unknown launch status")
        if getattr(self, "_prepared_layerwise_loads", {}):
            raise RuntimeError("Deferred layerwise loads must be flushed before sealing")
        if self.layer_done_counter is None:
            return -1
        if not self.layer_done_counter.pipelined:
            return -1
        # Admission is over, so the batch's restores are all registered on the
        # open slot: this is the first and last moment at which they can be
        # merged into one layer-major transfer, and it is still ahead of the
        # forward that waits on the slot.
        self._flush_layerwise_launch_batch(source="seal")
        if getattr(self, "has_mamba", False) and self._uses_pp_stage_mapping():
            return self.layer_done_counter.seal_producer(collapse_transfers=False)
        return self.layer_done_counter.seal_producer()

    def activate_layerwise_consumer(self, counter_id: int) -> None:
        """Point the forward about to run at the slot its batch loaded into."""
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Cannot activate a layerwise batch with unknown launch status")
        if self.layer_done_counter is None:
            return
        self.layer_done_counter.activate_consumer(counter_id)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _drain_pending_store_batch(self) -> None:
        owner = self.forward_pause_owner
        if owner is not None:
            owner.resume()
        batch = getattr(self, "_pending_store_batch", None)
        if batch is None:
            return
        batch.resetting = True
        status = {"ok": True, "error": ""}
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                try:
                    # Reservation may already have filled matches while launch
                    # is still queued. Fence the complete owner pipeline first.
                    batch.matches = batch.future.result(timeout=30)
                except Exception as exc:
                    if not batch.future.done() or getattr(exc, "retain_slots", False):
                        raise
                    if batch.matches is None:
                        batch.matches = [
                            (tid, None, None) for tid in getattr(exc, "task_ids", ())
                        ]
                task_ids = [int(match[0]) for match in batch.matches]
                if task_ids:
                    self.kv_manager.cancel(task_ids)
                    responses = self.kv_manager.wait(
                        task_ids, timeout=30.0, completely=True,
                    ) or {}
                    if any(
                        tid not in responses
                        or not _is_terminal_status(_status_value(responses[tid]))
                        for tid in task_ids
                    ):
                        raise RuntimeError("store reservation drain incomplete; retain GPU slots")
            except Exception as exc:
                status = {"ok": False, "error": str(exc)}
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            status = self._sync_ctx.scatter(
                status,
                channel=FlexKVScatterChannel.STORE_RESET,
                blocking=True,
                skip_pp=True,
            )
        if not status["ok"]:
            raise RuntimeError("[FlexKV] store admission reset failed: " + status["error"])
        batch.reset = True
        self._pending_store_batch = None

    def reset(self) -> None:
        self._assert_retrieve_release_safe()
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Cannot reset a layerwise batch with unknown launch status")
        if getattr(self, "_pending_retrieves", ()) and self.flush_pending_retrieves():
            raise RuntimeError("Non-layerwise restores failed during reset after complete drain")
        for rid in list(getattr(self, "_prepared_layerwise_loads", {})):
            self.release_pending(rid)
        with self._prepared_lock():
            getattr(self, "_prepared_cpu_prefixes", {}).clear()
        self._early_prefetch_sync_entries = {}
        self._early_prefetch_sync_active = False
        getattr(self, "_early_prefetch_retired", set()).clear()
        self.__dict__.setdefault("_queued_prefetch_l3_targets", {}).clear()
        self._prefetch_storage_metrics = {}
        self._last_synced_prefetch_storage_metrics = None
        self._drain_pending_store_batch()
        # A deferred batch holds registered transfers that the counter is
        # already waiting for. Launch it before the drain below, or the wait
        # would be for tasks that were never handed over.
        self._flush_layerwise_launch_batch(source="reset")
        if self._uses_queued_prefetch():
            for rid in list(self._prefetch_sessions):
                self.cancel_prefetch(rid)
            for rid in list(self._prefetch_result_sessions):
                self._release_prefetch_result(rid)
            self._prefetch_loaded_spans.clear()
            prefetch_reset = {"ok": True, "error": ""}
            if self._sync_ctx.is_sync_leader:
                try:
                    self._drain_queued_prefetch()
                except Exception as exc:
                    prefetch_reset = {"ok": False, "error": str(exc)}
            if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
                prefetch_reset = self._sync_ctx.scatter(
                    prefetch_reset,
                    channel=FlexKVScatterChannel.RESET,
                    blocking=True,
                    skip_pp=True,
                )
            if not prefetch_reset["ok"]:
                raise RuntimeError("FlexKV prefetch reset failed: " + prefetch_reset["error"])
        # Layerwise launch merges the lookup task into a new batch task. Wait
        # for those returned batch task IDs before the scheduler clears GPU
        # slot ownership or the eventfd producer ring is reused. ``completely``
        # is required: an early task-end response is not sufficient to prove
        # that the worker has stopped writing layer completion eventfds.
        load_reset_status = {"ok": True, "error": ""}
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                self._drain_arrival_lookups()
            except Exception as exc:  # noqa: BLE001
                load_reset_status = {
                    "ok": False,
                    "error": f"releasing arrival lookups during reset failed: {exc}",
                }
        pp_stage = getattr(self, "has_mamba", False) and self._uses_pp_stage_mapping()
        load_owner = (self._sync_ctx.is_pp_stage_leader if pp_stage
                      else self._sync_ctx.is_sync_leader and self.kv_manager is not None)
        if load_owner:
            launched = list(dict.fromkeys(self._launched_load_tids))
            if launched:
                try:
                    responses = (
                        self._wait_pp_stage_load(launched, timeout=30.0) if pp_stage
                        else self.kv_manager.wait(launched, timeout=30.0, completely=True)
                    )
                    responses = responses or {}
                    for task_id, response in responses.items():
                        status = _status_value(response)
                        context = self._pop_context(
                            "_launched_load_contexts", task_id, "load", task_id
                        )
                        self._log_cache_op(
                            context,
                            "complete",
                            status,
                            direction="H2D",
                            transfer_mode="layerwise",
                            source="reset",
                        )
                    failed = [
                        task_id
                        for task_id in launched
                        if task_id not in responses
                        or responses[task_id].status != KVResponseStatus.SUCCESS
                    ]
                    if failed:
                        load_reset_status = {
                            "ok": False,
                            "error": (
                                "layerwise load tasks did not finish during reset: "
                                f"{failed}"
                            ),
                        }
                except Exception as exc:  # noqa: BLE001
                    load_reset_status = {
                        "ok": False,
                        "error": f"waiting for layerwise loads during reset failed: {exc}",
                    }
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            load_reset_status = self._sync_ctx.scatter(
                load_reset_status,
                channel=FlexKVScatterChannel.RESET,
                blocking=True,
                skip_pp=True,
            )
        if not load_reset_status["ok"]:
            raise RuntimeError(f"[FlexKV] {load_reset_status['error']}")

        # Drop pending lookups (cancel their held tasks on the leader).
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            pending = [tid for tid in self._pending_lookups.values() if tid >= 0]
            if pending:
                try:
                    self.kv_manager.cancel(pending)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("[FlexKV] reset cancel: %s", exc)
        for context in self._pending_lookup_contexts.values():
            context.operation = "load"
            self._log_cache_op(
                context, "complete", "cancelled", reason="connector_reset"
            )
        self._pending_lookup_contexts.clear()
        self._pending_lookups.clear()
        for context in self._prefetch_contexts.values():
            self._log_cache_op(
                context, "complete", "cancelled", reason="connector_reset"
            )
        self._prefetch_contexts.clear()
        getattr(self, "_prefetch_admissions", {}).clear()
        self._ongoing_prefetches.clear()
        getattr(self, "_prefetch_planned_tokens", {}).clear()
        getattr(self, "_prefetch_loaded_tokens", {}).clear()
        self._inflight_loads.clear()
        self._completed_layerwise.clear()
        self._launched_load_tids.clear()
        getattr(self, "_launched_load_contexts", {}).clear()
        getattr(self, "_layerwise_load_tasks", {}).clear()
        getattr(self, "_layerwise_load_status", {}).clear()
        # Store completion protects source GPU slots. Followers must not
        # return from reset and let SGLang free those slots before the leader
        # has observed a terminal (completely drained) response.
        store_reset_status = {"ok": True, "error": ""}
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            inflight = list(self._inflight_stores.items())
            task_ids = [fk_tid for _, fk_tid in inflight if fk_tid >= 0]
            store_responses: Dict[int, Any] = {}
            wait_error = ""
            if task_ids:
                try:
                    store_responses = self.kv_manager.wait(
                        task_ids, timeout=30.0, completely=True
                    ) or {}
                except Exception as exc:  # noqa: BLE001
                    wait_error = str(exc)
            unsafe = []
            for rid, fk_tid in inflight:
                if fk_tid < 0:
                    continue
                response = store_responses.get(fk_tid)
                status = _status_value(response)
                if response is None or not _is_terminal_status(status):
                    unsafe.append(fk_tid)
                context = self._pop_context(
                    "_inflight_store_contexts", rid, "store", fk_tid
                )
                self._log_cache_op(
                    context,
                    "complete",
                    status,
                    direction="D2H",
                    transfer_mode="no-layerwise",
                    source="reset",
                    error=wait_error or None,
                )
            if unsafe or wait_error:
                store_reset_status = {
                    "ok": False,
                    "error": (
                        "store tasks were not safely drained during reset: "
                        f"task_ids={unsafe}, error={wait_error or 'missing response'}"
                    ),
                }
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            store_reset_status = self._sync_ctx.scatter(
                store_reset_status,
                channel=FlexKVScatterChannel.STORE_RESET,
                blocking=True,
                skip_pp=True,
            )
        if not store_reset_status["ok"]:
            raise RuntimeError(f"[FlexKV] {store_reset_status['error']}")
        self._inflight_stores.clear()
        getattr(self, "_inflight_store_contexts", {}).clear()
        self._reset_store_poll()
        if self.layer_done_counter is not None:
            self.layer_done_counter.reset()

    def shutdown(self) -> None:
        """Idempotent: unpin FlexKV CPU host buffers via kv_manager.shutdown()."""
        if getattr(self, "_shutdown_done", False):
            return
        self._shutdown_done = True
        # print+flush: survives abrupt exit better than logger buffering into | tee.
        logger.info("[FlexKV] connector shutdown begin %s", self._label)
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            logger.info(
                f"[FLEXKV] kv_manager.shutdown begin {self._label}",
            )
            try:
                self.kv_manager.shutdown()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[FlexKV] kv_manager.shutdown: %s", exc)
            self.kv_manager = None
        else:
            logger.info(
                f"[FLEXKV] connector shutdown skip kv_manager "
                f"(leader={self._sync_ctx.is_sync_leader}) {self._label}",
            )
        if self._remote_process is not None:
            try:
                self._remote_process.terminate()
                self._remote_process.join(timeout=5.0)
                if self._remote_process.is_alive():
                    self._remote_process.kill()
                    self._remote_process.join()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[FlexKV] remote process shutdown: %s", exc)
            self._remote_process = None
        logger.info("[FlexKV] connector shutdown done %s", self._label)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _alias_empty_indexer_buffers(
        indexer_buffers: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        """Replace skip-topk zero-row placeholders with their source layer.

        SGLang intentionally allocates a ``(0, page_stride)`` tensor for a
        skip-topk layer because that layer reuses the preceding layer's
        indexer cache.  FlexKV keeps one physical indexer slot per model layer
        (matching HiCache sizing), so its pointer table must alias the same
        preceding buffer instead of exporting a null ``data_ptr()``.
        """
        resolved: List[torch.Tensor] = []
        previous: Optional[torch.Tensor] = None
        alias_count = 0
        for layer_idx, buffer in enumerate(indexer_buffers):
            if buffer.ndim != 2:
                raise RuntimeError(
                    f"FlexKV indexer layer {layer_idx} expects a 2D buffer, "
                    f"got shape={tuple(buffer.shape)}"
                )
            if buffer.shape[0] == 0:
                if previous is None:
                    raise RuntimeError(
                        "FlexKV cannot alias a leading skip-topk indexer layer: "
                        f"layer={layer_idx} has shape={tuple(buffer.shape)}"
                    )
                if buffer.shape[1] != previous.shape[1]:
                    raise RuntimeError(
                        "FlexKV skip-topk indexer placeholder width mismatch: "
                        f"layer={layer_idx} width={buffer.shape[1]} "
                        f"source_width={previous.shape[1]}"
                    )
                resolved.append(previous)
                alias_count += 1
                continue
            if previous is not None and buffer.shape != previous.shape:
                raise RuntimeError(
                    "FlexKV active indexer buffers must share one shape: "
                    f"layer={layer_idx} shape={tuple(buffer.shape)} "
                    f"previous={tuple(previous.shape)}"
                )
            previous = buffer
            resolved.append(buffer)
        if alias_count:
            logger.info(
                "[FlexKV] aliased %d skip-topk indexer placeholders to the "
                "preceding active layer",
                alias_count,
            )
        return resolved

    @staticmethod
    def _compact_indexer_buffers(
        indexer_buffers: Sequence[torch.Tensor],
        skip_topk_layers: Sequence[bool],
        *,
        layer_shard_enabled: bool,
    ) -> _IndexerBufferGroup:
        """Drop static ``skip_topk`` aliases from the FlexKV indexer group.

        This first implementation supports ordinary TP/CP, where every cache
        rank exposes the same physical Index-K buffers.  DSA cache layer split
        also represents non-owned *active* layers as zero-row tensors; those
        require an owner-aware registration protocol and must not be inferred
        from tensor shape here.
        """
        buffers = list(indexer_buffers)
        skip_mask = [bool(value) for value in skip_topk_layers]
        if layer_shard_enabled:
            raise RuntimeError(
                "FLEXKV_DEDUP_INDEXER_GROUP does not yet support "
                "CP DSA cache layer split; disable "
                "--enable-dsa-cache-layer-split or disable indexer dedup"
            )
        if len(skip_mask) != len(buffers):
            raise RuntimeError(
                "FlexKV indexer skip-topk metadata length mismatch: "
                f"mask={len(skip_mask)} buffers={len(buffers)}"
            )

        active_buffers: List[torch.Tensor] = []
        active_layer_indices: List[int] = []
        sample: Optional[torch.Tensor] = None
        for layer_idx, (buffer, skip_topk) in enumerate(zip(buffers, skip_mask, strict=True)):
            if buffer.ndim != 2:
                raise RuntimeError(
                    f"FlexKV indexer layer {layer_idx} expects a 2D buffer, "
                    f"got shape={tuple(buffer.shape)}"
                )
            if skip_topk:
                continue
            if buffer.shape[0] == 0:
                raise RuntimeError(
                    "FlexKV active indexer layer has no physical buffer: "
                    f"layer={layer_idx} shape={tuple(buffer.shape)}"
                )
            if sample is None:
                sample = buffer
            elif (
                buffer.shape != sample.shape
                or buffer.dtype != sample.dtype
                or buffer.device != sample.device
            ):
                raise RuntimeError(
                    "FlexKV active indexer buffers must share shape, dtype, "
                    f"and device: layer={layer_idx} shape={tuple(buffer.shape)} "
                    f"dtype={buffer.dtype} device={buffer.device}; "
                    f"expected_shape={tuple(sample.shape)} "
                    f"expected_dtype={sample.dtype} expected_device={sample.device}"
                )
            active_buffers.append(buffer)
            active_layer_indices.append(layer_idx)

        if not active_buffers:
            raise RuntimeError("FlexKV indexer dedup found no active Index-K layers")
        active_ptrs = [buffer.data_ptr() for buffer in active_buffers]
        if len(set(active_ptrs)) != len(active_ptrs):
            raise RuntimeError(
                "FlexKV active indexer buffers unexpectedly alias each other"
            )
        return _IndexerBufferGroup(
            buffers=tuple(active_buffers),
            layer_indices=tuple(active_layer_indices),
            logical_layer_count=len(buffers),
        )

    def _resolve_kv_buffers(
        self, kvcache: Any
    ) -> Tuple[List[torch.Tensor], Optional[_IndexerBufferGroup]]:
        """Resolve the GPU buffers and describe heterogeneous DSv4 pools."""
        if self.has_mamba:
            # HybridLinearKVPool owns Mamba and Full pools separately. Only
            # unwrap the local buffer source: self._kvcache must retain the
            # hybrid pool for registration guards and lifecycle callbacks.
            kvcache = getattr(kvcache, "full_kv_pool", kvcache)
        indexer_buffers = getattr(kvcache, "index_k_with_scale_buffer", None)
        if indexer_buffers:
            if self._deduplicate_indexer_group:
                indexer_group = self._compact_indexer_buffers(
                    indexer_buffers,
                    getattr(kvcache, "skip_topk_layers", ()),
                    layer_shard_enabled=bool(
                        getattr(kvcache, "layer_shard_enabled", False)
                    ),
                )
                logger.info(
                    "[FlexKV] compacted indexer group: logical_layers=%d "
                    "physical_layers=%d skipped_layers=%d layer_indices=%s",
                    indexer_group.logical_layer_count,
                    len(indexer_group.buffers),
                    indexer_group.logical_layer_count - len(indexer_group.buffers),
                    list(indexer_group.layer_indices),
                )
            else:
                aliased = self._alias_empty_indexer_buffers(list(indexer_buffers))
                indexer_group = _IndexerBufferGroup(
                    buffers=tuple(aliased),
                    layer_indices=tuple(range(len(aliased))),
                    logical_layer_count=len(aliased),
                )
        else:
            indexer_group = None
        if not self._is_dsv4:
            if hasattr(kvcache, "kv_buffer"):
                return list(kvcache.kv_buffer), indexer_group
            if hasattr(kvcache, "k_buffer"):
                if self.has_mamba and (self.model_config.kv_dim != 2
                        or len(kvcache.k_buffer) != len(self._attention_layer_ids)
                        or len(kvcache.v_buffer) != len(self._attention_layer_ids)):
                    raise ValueError("Mamba Full KV requires one K and one V buffer per attention layer")
                return (
                    list(kvcache.k_buffer) + list(kvcache.v_buffer),
                    indexer_group,
                )
            raise AttributeError(
                f"Unsupported KV cache type {type(kvcache).__name__}: "
                "expected kv_buffer, k_buffer/v_buffer, or DSv4 multi-pools."
            )

        if getattr(kvcache, "_unified_kv", False):
            raise NotImplementedError(
                "FlexKV DSv4 integration currently requires the split "
                "c4/c128/SWA GPU layout; unified_kv is not supported yet."
            )

        compression_ratios = list(kvcache.compression_ratios)
        stage_start = int(getattr(kvcache, "_stage_start", 0))
        stage_end = int(getattr(kvcache, "_stage_end", len(compression_ratios)))
        sources_by_ratio = getattr(kvcache, "sources_by_ratio", None) or {}
        # FlexKV's transfer workers and layerwise eventfds use PP-stage-local
        # layer coordinates. Keep the global ids only for indexing SGLang's
        # full-model state-pool arrays.

        def stage_global_layer_ids(ratio: int) -> List[int]:
            if ratio in sources_by_ratio:
                return [
                    i
                    for i in sources_by_ratio[ratio]
                    if stage_start <= i < stage_end
                ]
            return [
                i
                for i in range(stage_start, stage_end)
                if compression_ratios[i] == ratio
            ]

        def stage_local_layer_ids(ratio: int) -> List[int]:
            return [i - stage_start for i in stage_global_layer_ids(ratio)]

        def add_kv_group(
            name: str,
            ratio: int,
            layer_ids: List[int],
            buffers: List[torch.Tensor],
            sub_page_size: int,
            bytes_per_token: int,
        ) -> None:
            if buffers:
                self._dsv4_layer_groups.append(
                    {
                        "name": name,
                        "ratio": ratio,
                        "layer_ids": layer_ids,
                        "buffers": list(buffers),
                        "sub_page_size": int(sub_page_size),
                        "bytes_per_token": int(bytes_per_token),
                        "dtype": buffers[0].dtype,
                    }
                )

        kv_pools = getattr(kvcache, "kv_pools", None)
        if not isinstance(kv_pools, dict):
            kv_pools = {}
        else:
            kv_pools = dict(kv_pools)
        for ratio, attr in ((4, "c4_kv_pool"), (128, "c128_kv_pool")):
            if kv_pools.get(ratio) is None:
                pool = getattr(kvcache, attr, None)
                if pool is not None:
                    kv_pools[ratio] = pool

        for ratio in (4, 128, 1, 2):
            pool = kv_pools.get(ratio)
            if pool is None:
                continue
            layer_ids = stage_local_layer_ids(ratio)
            buffers = list(getattr(pool, "kv_buffer", None) or [])
            if not buffers or not layer_ids:
                continue
            if len(buffers) != len(layer_ids):
                raise RuntimeError(
                    f"FlexKV DSv4 group c{ratio}: {len(buffers)} GPU buffers "
                    f"vs {len(layer_ids)} source layers"
                )
            add_kv_group(
                f"c{ratio}",
                ratio,
                layer_ids,
                buffers,
                pool.page_size,
                pool.get_bytes_per_token(),
            )

        index_pools = getattr(kvcache, "index_pools", None)
        if not isinstance(index_pools, dict):
            index_pools = {}
        else:
            index_pools = dict(index_pools)
        if index_pools.get(4) is None:
            c4_indexer = getattr(kvcache, "c4_indexer_kv_pool", None)
            if c4_indexer is not None:
                index_pools[4] = c4_indexer

        for ratio in (4, 1, 2):
            indexer_pool = index_pools.get(ratio)
            if indexer_pool is None:
                continue
            raw_buffers = list(
                getattr(indexer_pool, "index_k_with_scale_buffer", None) or []
            )
            if not raw_buffers:
                continue
            layer_ids = stage_local_layer_ids(ratio)
            if not layer_ids:
                continue
            if len(raw_buffers) != len(layer_ids):
                raise RuntimeError(
                    f"FlexKV DSv4 group c{ratio}_indexer: {len(raw_buffers)} "
                    f"GPU buffers vs {len(layer_ids)} source layers"
                )
            packed, logical_page = _pack_dsv4_indexer_full_pages(
                raw_buffers,
                full_page_size=self.page_size,
                compress_ratio=ratio,
                physical_page_size=int(indexer_pool.page_size),
            )
            sample = packed[0]
            if sample.shape[1] % logical_page != 0:
                raise RuntimeError(
                    f"FlexKV DSv4 group c{ratio}_indexer page stride "
                    f"{sample.shape[1]} is not divisible by {logical_page}"
                )
            add_kv_group(
                f"c{ratio}_indexer",
                ratio,
                list(layer_ids),
                packed,
                logical_page,
                sample.shape[1] // logical_page,
            )

        # Compress states share the SWA physical-page mapping. Only paged
        # (non-request-scoped) pools tile a SWA page: classic DSv4 ratio-4
        # attention/indexer state. DSv4.1 ratio-2 pair state and ratio-128
        # online state are request-scoped rings and must not ride this path.
        # The FlexKV user option is tri-state: omitted/None enables the
        # correctness-preserving default; explicit false keeps SWA-only I/O.
        swa_multi_group = getattr(
            getattr(self.flexkv_config, "user_config", None),
            "swa_multi_group",
            None,
        )
        if getattr(self, "_swa_kv_pool", None) is None:
            logger.info(
                "[FlexKV-DSv4] no paged SWA pool; skipping SWA and "
                "compress-state sidecars"
            )
        elif not (
            swa_multi_group is False
            or (type(swa_multi_group) is int and swa_multi_group == 1)
        ):
            attn_state_pools = getattr(kvcache, "compress_state_pools", None) or []
            indexer_state_pools = (
                getattr(kvcache, "indexer_compress_state_pools", None) or []
            )
            for ratio in (4, 128, 1, 2):
                global_ids = stage_global_layer_ids(ratio)
                local_ids = stage_local_layer_ids(ratio)
                self._append_dsv4_state_group(
                    f"c{ratio}_attention_state",
                    local_ids,
                    [attn_state_pools[i] for i in global_ids]
                    if global_ids
                    else [],
                )
                self._append_dsv4_state_group(
                    f"c{ratio}_indexer_state",
                    local_ids,
                    [indexer_state_pools[i] for i in global_ids]
                    if global_ids
                    else [],
                )
        else:
            logger.info(
                "[FlexKV-DSv4] swa_multi_group=false; registering SWA without "
                "compress-state sidecars"
            )

        if self._dsv4_state_groups:
            if self.cache_config.swa is None:
                raise RuntimeError(
                    "FlexKV DSv4 state sidecars require an SWA cache config"
                )
            self.cache_config.swa.multi_group = True

        if not self._dsv4_layer_groups:
            raise RuntimeError("DSv4 KV cache has no buffers on this PP stage")
        flat_buffers = [
            buffer for group in self._dsv4_layer_groups for buffer in group["buffers"]
        ]
        logger.info(
            "[FlexKV-DSv4] resolved groups=%s state_groups=%s",
            [group["name"] for group in self._dsv4_layer_groups],
            [group["name"] for group in self._dsv4_state_groups],
        )
        return flat_buffers, None

    def _append_dsv4_state_group(
        self,
        name: str,
        layer_ids: List[int],
        pools: List[Any],
    ) -> None:
        if not pools:
            return
        if any(pool is None for pool in pools):
            if all(pool is None for pool in pools):
                return
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} has a mix of missing and "
                f"present compress-state pools for layers {layer_ids}"
            )
        if any(bool(getattr(pool, "request_scoped", False)) for pool in pools):
            logger.info(
                "[FlexKV-DSv4] skipping request-scoped state group %s "
                "(not SWA-page mapped)",
                name,
            )
            return
        if len(pools) != len(layer_ids):
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r}: {len(pools)} pools vs "
                f"{len(layer_ids)} layers"
            )
        ring_sizes = {int(pool.ring_size) for pool in pools}
        if len(ring_sizes) != 1:
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} has mixed ring sizes: "
                f"{sorted(ring_sizes)}"
            )
        ring_size = ring_sizes.pop()
        swa_page_size = int(getattr(self._kvcache, "swa_page_size", self.page_size))
        if swa_page_size != self.page_size or swa_page_size % ring_size != 0:
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} has incompatible "
                f"page_size={swa_page_size}, ring_size={ring_size}"
            )
        buffers = [pool.kv_score_buffer.kv_score for pool in pools]
        sample = buffers[0]
        if sample.ndim != 2 or not sample.is_contiguous():
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} expects contiguous 2D "
                f"buffers, got shape={tuple(sample.shape)}"
            )
        if any(
            buf.shape != sample.shape or buf.dtype != sample.dtype for buf in buffers
        ):
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} has inconsistent buffers"
            )
        self._dsv4_state_groups.append(
            {
                "name": name,
                "layer_ids": list(layer_ids),
                "buffers": buffers,
                "ratio": swa_page_size // ring_size,
                "sub_page_size": ring_size,
                "head_size": int(sample.shape[1]),
                "dtype": sample.dtype,
            }
        )

    def _build_dsv4_layer_group_specs(self) -> List[LayerGroupSpec]:
        specs = []
        for group in self._dsv4_layer_groups:
            sample = group["buffers"][0]
            sub_page_size = group["sub_page_size"]
            if sample.shape[1] % sub_page_size != 0:
                raise RuntimeError(
                    f"FlexKV DSv4 group {group['name']!r} has page bytes "
                    f"{sample.shape[1]} not divisible by {sub_page_size}"
                )
            specs.append(
                LayerGroupSpec(
                    num_layers=len(group["layer_ids"]),
                    num_kv_heads=1,
                    head_size=sample.shape[1] // sub_page_size,
                    layer_indices=list(group["layer_ids"]),
                    compress_ratio=group["ratio"],
                    dtype=group["dtype"],
                )
            )
        return specs

    def _build_indexer_layer_group_specs(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: _IndexerBufferGroup,
    ) -> List[LayerGroupSpec]:
        _, num_kv_heads, head_size = kv_caches[0].shape
        if indexer_group.logical_layer_count != self.rank_info.num_layers_per_pp_stage:
            raise RuntimeError(
                "FlexKV indexer logical layer count mismatch: "
                f"indexer={indexer_group.logical_layer_count} "
                f"pp_stage={self.rank_info.num_layers_per_pp_stage}"
            )
        indexer_buffers = indexer_group.buffers
        return [
            LayerGroupSpec(
                num_layers=self.rank_info.num_layers_per_pp_stage,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                layer_indices=list(range(self.rank_info.num_layers_per_pp_stage)),
                compress_ratio=1,
                dtype=kv_caches[0].dtype,
            ),
            LayerGroupSpec(
                num_layers=len(indexer_buffers),
                num_kv_heads=1,
                # GLM DSA stores one flattened index+scale row per complete
                # KV page: [num_pages, page_size * (head + scale)]. The
                # physical GPU layout therefore has tokens_per_block=1.
                # Describe that row as one page so the worker does not
                # multiply it by page_size a second time.
                head_size=indexer_buffers[0].shape[1],
                layer_indices=list(indexer_group.layer_indices),
                compress_ratio=self.page_size,
                dtype=indexer_buffers[0].dtype,
            ),
        ]

    def _uses_pp_stage_layout(self) -> bool:
        """Several PP stages of this replica share one node's FlexKV."""
        return (
            int(self.model_config.pp_size) > 1
            and int(self.model_config.nnodes) == 1
        )

    def _uses_pp_stage_mapping(self) -> bool:
        """Single-node PP + Mamba: each PP stage reports its own GPU mappings (both embedded and server-client)."""
        return (
            self._uses_pp_stage_layout()
            and self.has_mamba
            and bool(getattr(self.flexkv_config, "server_recv_port", None))
        )

    def _pp_stage_relay_endpoint(self) -> str:
        base = self.flexkv_config.server_recv_port
        if GLOBAL_CONFIG_FROM_ENV.server_client_mode:
            return base
        return f"{base}_pp_embedded"

    def _start_embedded_pp_stage_relay(self) -> None:
        """Background ZMQ relay inside PP0_TP0 for default FLEXKV_SERVER_CLIENT_MODE=0."""
        import threading
        import zmq
        from flexkv.kvtask import PPStageMappingCoordinator
        from flexkv.server.request import (
            CancelPPStageLoadRequest,
            LaunchPPStageLoadRequest,
            ReportPPStageMappingRequest,
            Response,
            WaitPPStageLoadRequest,
        )

        endpoint = self._pp_stage_relay_endpoint()
        if endpoint.startswith("ipc://"):
            try:
                os.unlink(endpoint.removeprefix("ipc://"))
            except FileNotFoundError:
                pass
        ctx = zmq.Context.instance()
        pull = ctx.socket(zmq.PULL)
        pull.bind(endpoint)
        engine = self.kv_manager.kv_task_engine

        def _on_ready(task_id, full_map, mamba_map):
            pp_summary = {
                r: (
                    int(mamba_map[r][0]) if mamba_map is not None and len(mamba_map[r]) else None,
                    full_map[r][:4].tolist() if len(full_map[r]) else [],
                )
                for r in sorted(full_map.keys())
            }
            logger.info(
                "[FlexKV-PP-Map] (embedded) launching task_id=%d per-PP mappings: %s",
                task_id, pp_summary,
            )
            engine.launch_tasks(
                task_ids=[task_id],
                slot_mappings=[full_map[0]],
                mamba_slot_mappings=[mamba_map[0]] if mamba_map is not None else None,
                pp_slot_mappings=[full_map],
                pp_mamba_slot_mappings=[mamba_map] if mamba_map is not None else None,
                as_batch=False,
                layerwise_transfer=False,
            )

        def _on_abort(task_id, reason):
            logger.warning("[FlexKV-PP-Map] (embedded) aborting task_id=%d: %s", task_id, reason)
            engine.cancel_tasks([task_id])

        coord = PPStageMappingCoordinator(
            pp_size=int(self.model_config.pp_size),
            on_ready=_on_ready,
            on_abort=_on_abort,
        )
        self._embedded_pp_coord = coord
        reply_socks: Dict[str, Any] = {}
        reply_lock = threading.Lock()

        def _reply(addr: str, resp: Response) -> None:
            with reply_lock:
                sock = reply_socks.get(addr)
                if sock is None:
                    sock = ctx.socket(zmq.PUSH)
                    sock.connect(addr)
                    reply_socks[addr] = sock
                sock.send_pyobj(resp)

        def _loop() -> None:
            while True:
                try:
                    req = pull.recv_pyobj()
                except Exception:
                    break
                if isinstance(req, ReportPPStageMappingRequest):
                    try:
                        coord.report(
                            task_id=req.task_id,
                            pp_rank=req.pp_rank,
                            slot_mapping=req.slot_mapping,
                            mamba_slot_mapping=req.mamba_slot_mapping,
                            failed=req.failed,
                            error=req.error,
                        )
                    except Exception as exc:
                        logger.error("[FlexKV-PP-Relay] report error: %s", exc)
                elif isinstance(req, LaunchPPStageLoadRequest):
                    err = None
                    stid = -1
                    try:
                        stid = engine.launch_pp_stage_load(
                            parent_task_id=req.task_id,
                            pp_rank=req.pp_rank,
                            slot_mapping=req.slot_mapping,
                            mamba_slot_mapping=req.mamba_slot_mapping,
                            layerwise_transfer=req.layerwise_transfer,
                            counter_id=req.counter_id,
                        )
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"
                    _reply(req.reply_addr, Response(dp_client_id=req.dp_client_id, task_id=stid, error_msg=err))
                elif isinstance(req, CancelPPStageLoadRequest):
                    try:
                        engine.cancel_pp_stage_load(
                            parent_task_id=req.task_id,
                            pp_rank=req.pp_rank,
                            reason=req.reason or None,
                        )
                    except Exception as exc:
                        logger.error("[FlexKV-PP-Relay] cancel error: %s", exc)
                elif isinstance(req, WaitPPStageLoadRequest):
                    def _do_wait(r=req):
                        err = None
                        status = None
                        try:
                            status = engine.wait(
                                r.wait_task_ids,
                                timeout=r.wait_timeout,
                                completely=r.completely,
                            )
                        except Exception as exc:
                            err = f"{type(exc).__name__}: {exc}"
                        _reply(r.reply_addr, Response(dp_client_id=r.dp_client_id, status=status, error_msg=err))
                    threading.Thread(target=_do_wait, daemon=True).start()

        t = threading.Thread(target=_loop, name="flexkv-embedded-pp-relay", daemon=True)
        t.start()
        self._embedded_pp_relay_thread = t

    def _report_pp_stage_mapping(
        self,
        task_id: int,
        slot_mapping: Optional[Any],
        mamba_slot_mapping: Optional[Any] = None,
        *,
        failed: bool = False,
        error: Optional[str] = None,
    ) -> None:
        import zmq
        from flexkv.server.request import ReportPPStageMappingRequest

        sock = getattr(self, "_pp_stage_report_zmq", None)
        if sock is None:
            ctx = zmq.Context.instance()
            sock = ctx.socket(zmq.PUSH)
            sock.connect(self._pp_stage_relay_endpoint())
            self._pp_stage_report_zmq = sock
        sm_np = (
            slot_mapping.numpy() if isinstance(slot_mapping, torch.Tensor)
            else (None if slot_mapping is None else np.asarray(slot_mapping))
        )
        msm_np = (
            mamba_slot_mapping.numpy() if isinstance(mamba_slot_mapping, torch.Tensor)
            else (None if mamba_slot_mapping is None else np.asarray(mamba_slot_mapping))
        )
        req = ReportPPStageMappingRequest(
            dp_client_id=int(getattr(self, "dp_client_id", 0) or 0),
            task_id=int(task_id),
            pp_rank=int(self.rank_info.pp_rank),
            slot_mapping=sm_np,
            mamba_slot_mapping=msm_np,
            failed=failed,
            error=error,
        )
        sock.send_pyobj(req)

    def _get_pp_stage_rpc_sockets(self):
        import zmq

        push = getattr(self, "_pp_stage_report_zmq", None)
        if push is None:
            ctx = zmq.Context.instance()
            push = ctx.socket(zmq.PUSH)
            push.connect(self._pp_stage_relay_endpoint())
            self._pp_stage_report_zmq = push
        pull = getattr(self, "_pp_stage_reply_zmq", None)
        reply_addr = getattr(self, "_pp_stage_reply_addr", None)
        if pull is None:
            ctx = zmq.Context.instance()
            seq = getattr(self, "_pp_stage_reply_seq", 0) + 1
            self._pp_stage_reply_seq = seq
            reply_addr = f"ipc:///tmp/flexkv_pp_reply_{os.getpid()}_{self.rank_info.pp_rank}_{seq}"
            try:
                os.unlink(reply_addr.removeprefix("ipc://"))
            except FileNotFoundError:
                pass
            pull = ctx.socket(zmq.PULL)
            pull.bind(reply_addr)
            self._pp_stage_reply_zmq = pull
            self._pp_stage_reply_addr = reply_addr
        return push, pull, reply_addr

    def _recv_pp_stage_reply(self, pull: Any, timeout_s: float, op_name: str) -> Any:
        timeout_ms = max(1, int(float(timeout_s) * 1000))
        if pull.poll(timeout_ms) == 0:
            old_addr = getattr(self, "_pp_stage_reply_addr", None)
            try:
                pull.close(linger=0)
            except Exception:
                pass
            if old_addr and old_addr.startswith("ipc://"):
                try:
                    os.unlink(old_addr.removeprefix("ipc://"))
                except FileNotFoundError:
                    pass
            self._pp_stage_reply_zmq = None
            self._pp_stage_reply_addr = None
            raise TimeoutError(
                f"PP stage RPC '{op_name}' timed out after {timeout_s:.1f}s "
                f"(pp_rank={self.rank_info.pp_rank})"
            )
        return pull.recv_pyobj()

    def _launch_pp_stage_load(
        self,
        task_id: int,
        slot_mapping: Any,
        mamba_slot_mapping: Optional[Any] = None,
        timeout: float = 30.0,
        *,
        layerwise_transfer: bool = False,
        counter_id: int = 0,
    ) -> int:
        from flexkv.server.request import LaunchPPStageLoadRequest

        push, pull, reply_addr = self._get_pp_stage_rpc_sockets()
        sm_np = slot_mapping.numpy() if isinstance(slot_mapping, torch.Tensor) else np.asarray(slot_mapping)
        msm_np = (
            mamba_slot_mapping.numpy() if isinstance(mamba_slot_mapping, torch.Tensor)
            else (None if mamba_slot_mapping is None else np.asarray(mamba_slot_mapping))
        )
        push.send_pyobj(LaunchPPStageLoadRequest(
            dp_client_id=int(getattr(self, "dp_client_id", 0) or 0),
            task_id=int(task_id),
            pp_rank=int(self.rank_info.pp_rank),
            slot_mapping=sm_np,
            mamba_slot_mapping=msm_np,
            reply_addr=reply_addr,
            layerwise_transfer=layerwise_transfer,
            counter_id=counter_id,
        ))
        resp = self._recv_pp_stage_reply(pull, timeout, "launch_pp_stage_load")
        if resp.error_msg:
            raise RuntimeError(f"PP stage load launch failed: {resp.error_msg}")
        return int(resp.task_id)

    def _wait_pp_stage_load(self, stage_task_ids: List[int], timeout: float = 30.0) -> dict:
        from flexkv.server.request import WaitPPStageLoadRequest

        push, pull, reply_addr = self._get_pp_stage_rpc_sockets()
        push.send_pyobj(WaitPPStageLoadRequest(
            dp_client_id=int(getattr(self, "dp_client_id", 0) or 0),
            wait_task_ids=[int(t) for t in stage_task_ids],
            wait_timeout=float(timeout),
            completely=True,
            reply_addr=reply_addr,
        ))
        resp = self._recv_pp_stage_reply(pull, max(float(timeout) + 5.0, 35.0), "wait_pp_stage_load")
        if resp.error_msg:
            raise RuntimeError(f"PP stage load wait failed: {resp.error_msg}")
        return resp.status or {}

    def _cancel_pp_stage_load(self, task_id: int, reason: str = "") -> None:
        from flexkv.server.request import CancelPPStageLoadRequest

        push, _, _ = self._get_pp_stage_rpc_sockets()
        push.send_pyobj(CancelPPStageLoadRequest(
            dp_client_id=int(getattr(self, "dp_client_id", 0) or 0),
            task_id=int(task_id),
            pp_rank=int(self.rank_info.pp_rank),
            reason=reason,
        ))

    def _configure_mamba_registration(self, kv_caches, indexer_group) -> None:
        if (self._is_dsv4 or getattr(self._kvcache, "swa_kv_pool", None) is not None
                or self._swa_kv_pool is not None):
            raise ValueError("Mamba currently supports plain FULL/DSA + MAMBA without SWA")
        if os.getenv("FLEXKV_SERVER_LAUNCH_MODE", "embedded").lower() == "external":
            raise ValueError("Mamba external server registration requires layout negotiation (not supported)")
        if self.model_config.tp_size > 1 and not self._sync_ctx.needs_sync:
            raise ValueError("Mamba TP registration requires collective slot agreement")
        if self._chunked_prefetch:
            raise ValueError("Mamba chunked prefetch is not supported")
        ids = self._attention_layer_ids
        if (not ids or len(set(ids)) != len(ids)
                or len(kv_caches) != len(ids) * self.model_config.kv_dim
                or any(i < 0 or i >= self.model_config.num_layers for i in ids)):
            raise ValueError("Mamba requires exact attention_layer_ids matching the Full KV buffers")
        sample = kv_caches[0]
        if (self.model_config.kv_dim not in (1, 2) or sample.ndim != 3
                or any(dim <= 0 for dim in sample.shape)
                or sample.dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.uint8)
                or any(b.shape != sample.shape or b.dtype != sample.dtype
                       or not b[0].is_contiguous() or b.stride(0) != b[0].numel()
                       for b in kv_caches)):
            raise ValueError("Mamba Full KV buffers require uniform contiguous 3D rows")
        if ((self.page_size * sample[0].numel() * sample.element_size()) % 8
                or any(b.data_ptr() % 8 for b in kv_caches)):
            raise ValueError("Mamba Full KV blocks must be 8-byte aligned for native transfer")
        global_heads = self.model_config.num_kv_heads
        tp_size = self.model_config.tp_size
        if ((global_heads == 1 and sample.shape[1] != 1)
                or (global_heads != 1 and (global_heads % tp_size != 0
                    or sample.shape[1] != global_heads // tp_size))):
            raise ValueError("Mamba Full KV heads must be shared MLA/MQA or exact TP shards")
        # GQA uses [K_layer0, K_layer1, ..., V_layer0, V_layer1, ...].
        # num_layers remains L, while its layout has kv_dim=2 and 2L handles;
        # the native SGLANG backend indexes kv_idx * num_layers + layer_idx.
        stage_offset = self.rank_info.pp_start_layer if self._uses_pp_stage_layout() else 0
        full_specs = [LayerGroupSpec(
            num_layers=len(ids), num_kv_heads=int(sample.shape[1]), head_size=int(sample.shape[2]),
            layer_indices=[i - stage_offset for i in ids], dtype=sample.dtype,
        )]
        if indexer_group is not None:
            idx_bufs = list(indexer_group.buffers)
            if indexer_group.logical_layer_count != len(ids):
                raise ValueError(
                    "Mamba indexer logical layer count must match Full KV layers: "
                    f"indexer={indexer_group.logical_layer_count} vs full={len(ids)}"
                )
            indexer_layer_indices = [
                ids[idx] - stage_offset for idx in indexer_group.layer_indices
            ]
            full_specs.append(LayerGroupSpec(
                num_layers=len(idx_bufs),
                num_kv_heads=1,
                head_size=int(idx_bufs[0].shape[1]),
                layer_indices=indexer_layer_indices,
                compress_ratio=self.page_size,
                dtype=idx_bufs[0].dtype,
            ))
        specs, layouts, handles = [], [], []
        state_slots = None
        names = set()
        for group in self._mamba_state_groups:
            buffers, layer_ids = list(group["buffers"]), list(group["layer_ids"])
            if not buffers or len(buffers) != len(layer_ids) or group["name"] in names:
                raise ValueError("Mamba groups need unique names and one buffer per layer")
            names.add(group["name"])
            if set(layer_ids) & set(ids):
                raise ValueError("Mamba and Full attention layer ids must be disjoint")
            sample = buffers[0]
            if sample.ndim < 2 or sample.shape[0] <= 0 or sample.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise ValueError("Mamba state must use non-empty, full-precision slot rows")
            if any(b.shape != sample.shape or b.dtype != sample.dtype or not b[0].is_contiguous()
                   or b.stride(0) != b[0].numel() for b in buffers):
                raise ValueError("Mamba state group requires identical shapes/dtypes and contiguous rows")
            if any(b.data_ptr() % 8 for b in buffers):
                raise ValueError("Mamba state buffers must be 8-byte aligned for native transfer")
            if state_slots is not None and state_slots != sample.shape[0]:
                raise ValueError("Every Mamba tensor group must share the same slot id space")
            state_slots = int(sample.shape[0])
            width = int(sample[0].numel())
            specs.append(LayerGroupSpec(num_layers=len(buffers), num_kv_heads=1,
                                       head_size=width,
                                       layer_indices=[i - stage_offset for i in layer_ids],
                                       dtype=sample.dtype))
            layouts.append(KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST,
                                         num_layer=len(buffers), num_block=state_slots,
                                         tokens_per_block=1, num_head=1, head_size=width,
                                         kv_dim=1, num_kv_heads=max(2, self.model_config.tp_size)))
            # Views only: no copy of a live checkpoint during registration.
            handles.append([b.view(state_slots, 1, width) for b in buffers])
        if self._uses_pp_stage_layout():
            gathered = self._sync_ctx.all_gather_pp(
                (full_specs, specs, int(self.rank_info.num_layers_per_pp_stage))
            )
            all_full_specs = [g for f_specs, _, _ in gathered for g in f_specs]
            full_pp_counts = tuple(len(f_specs) for f_specs, _, _ in gathered)
            full_pp_layers = tuple(int(n_layers) for _, _, n_layers in gathered)
            all_mamba_specs = [g for _, m_specs, _ in gathered for g in m_specs]
            mamba_pp_counts = tuple(len(m_specs) for _, m_specs, _ in gathered)
            model_config = replace(
                self.model_config,
                layer_groups=all_full_specs,
                pp_stage_group_counts=full_pp_counts,
                pp_stage_num_layers=full_pp_layers,
            )
            model_config.freeze()
            self.model_config = model_config
            self.flexkv_config.model_config = model_config
            self.rank_info = replace(self.rank_info, model_config=model_config)
            configure_mamba_pool(
                model_config,
                self.cache_config,
                all_mamba_specs,
                pp_stage_group_counts=mamba_pp_counts,
            )
        else:
            model_config = replace(self.model_config, layer_groups=full_specs)
            model_config.freeze()
            self.model_config = model_config
            self.flexkv_config.model_config = model_config
            self.rank_info = replace(self.rank_info, model_config=model_config)
            configure_mamba_pool(model_config, self.cache_config, specs)
        self._mamba_num_gpu_slots = state_slots or 0
        self._mamba_registration = dict(mamba_layer_groups=specs, mamba_gpu_layouts=layouts,
                                        mamba_handles_per_group=handles)

    def _mamba_slot_mapping(self, state_slot, *, required=False):
        if state_slot is None:
            if self.has_mamba and required and bool(self._mamba_state_groups):
                raise ValueError("Mamba restore requires a private state_slot")
            return None
        if not self.has_mamba:
            raise ValueError("state_slot supplied without a registered Mamba pool")
        if isinstance(state_slot, bool) or not isinstance(state_slot, (int, np.integer)):
            raise ValueError("state_slot must be a physical integer slot id")
        if state_slot < 0 or state_slot >= self._mamba_num_gpu_slots:
            raise ValueError("Mamba state_slot is outside the registered GPU pool")
        return np.array([state_slot], dtype=np.int64)

    def _apply_layer_groups_for_cache_sizing(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: Optional[_IndexerBufferGroup],
    ) -> None:
        if self.model_config.layer_groups is None:
            layer_groups = None
            if self._is_dsv4:
                layer_groups = self._build_dsv4_layer_group_specs()
            elif indexer_group is not None:
                layer_groups = self._build_indexer_layer_group_specs(
                    kv_caches, indexer_group
                )
            elif self._uses_pp_stage_layout():
                _, num_kv_heads, head_size = kv_caches[0].shape
                layer_groups = [
                    LayerGroupSpec(
                        num_layers=self.rank_info.num_layers_per_pp_stage,
                        num_kv_heads=num_kv_heads,
                        head_size=head_size,
                        layer_indices=list(range(self.rank_info.num_layers_per_pp_stage)),
                        compress_ratio=1,
                        dtype=kv_caches[0].dtype,
                    )
                ]
            else:
                return

            pp_stage_group_counts = None
            pp_stage_num_layers = None
            if self._uses_pp_stage_layout():
                gathered = self._sync_ctx.all_gather_pp(
                    (int(self.rank_info.num_layers_per_pp_stage), list(layer_groups))
                )
                all_groups: List[LayerGroupSpec] = []
                group_counts: List[int] = []
                stage_layers: List[int] = []
                for st_layers, st_groups in gathered:
                    stage_layers.append(int(st_layers))
                    group_counts.append(len(st_groups))
                    all_groups.extend(st_groups)
                layer_groups = all_groups
                pp_stage_group_counts = tuple(group_counts)
                pp_stage_num_layers = tuple(stage_layers)

            # FlexKV freezes ModelConfig at the end of its SGLang adapter.
            # Preserve that immutability contract by replacing the config
            # rather than mutating the frozen instance in place.
            model_config = replace(
                self.model_config,
                layer_groups=layer_groups,
                pp_stage_group_counts=pp_stage_group_counts,
                pp_stage_num_layers=pp_stage_num_layers,
            )
            model_config.freeze()
            self.model_config = model_config
            self.flexkv_config.model_config = model_config
            self.rank_info = replace(self.rank_info, model_config=model_config)

        old_cpu_blocks = self.cache_config.num_cpu_blocks
        changed = recompute_cache_block_counts(self.model_config, self.cache_config)
        baseline = getattr(self.cache_config, "_gb_estimated_num_cpu_blocks", None)
        final_cpu = self.cache_config.num_cpu_blocks
        # configure_mamba_pool may already have replaced the GB estimate, in
        # which case recompute is idempotent and would otherwise stay silent.
        capacity_moved = changed or (baseline is not None and baseline != final_cpu)
        if not capacity_moved:
            return
        logger.info(
            "[FlexKV] recomputed cache capacity for %d groups: %s -> %s CPU blocks",
            len(self.model_config.layer_groups or []),
            baseline if baseline is not None else old_cpu_blocks,
            final_cpu,
        )
        for attr in ("num_cpu_blocks", "num_ssd_blocks", "num_remote_blocks"):
            value = getattr(self.cache_config, attr, None)
            if value is not None and value > 0:
                setattr(
                    self.cache_config,
                    attr,
                    self._sync_ctx.all_reduce_min(int(value)),
                )

    def _build_swa_slot_mapping(
        self, full_indices: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Translate full-pool indices and keep only the mapped SWA tail."""
        if self._swa_kv_pool is None:
            return None
        translate = getattr(self._kvcache, "translate_loc_from_full_to_swa", None)
        if translate is None:
            return None
        swa_indices = translate(full_indices).to(device="cpu", dtype=torch.int64)
        return self._trim_swa_slot_mapping(swa_indices)

    def _restore_slot_mappings(
        self, slot_mapping: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Host copies of the full and SWA slot mappings with one host wait.

        Two independent ``.cpu()`` calls meant two *pageable* D2H copies, and
        each of those ends in ``cudaStreamSynchronize``. On the restore path
        that runs on the scheduler thread with a forward in flight, so the
        wait is not the 600KB -- it is whatever the schedule stream still has
        queued, twice over. Here both copies are issued non-blocking into the
        caching pinned allocator and a single stream synchronise retires them,
        which is also the only form the copy engine can run at full rate.

        The buffers are allocated per mapping rather than carved out of one
        block: these tensors are pickled onto the FlexKV control socket, and
        a view would serialise its whole base storage.
        """
        if not slot_mapping.is_cuda:
            return (
                self._to_cpu_int64(slot_mapping),
                self._build_swa_slot_mapping(slot_mapping),
            )

        full_device = slot_mapping.to(torch.int64)
        swa_device = None
        if self._swa_kv_pool is not None:
            translate = getattr(self._kvcache, "translate_loc_from_full_to_swa", None)
            if translate is not None:
                swa_device = translate(slot_mapping).to(torch.int64)

        slot_mapping_cpu = torch.empty(
            full_device.numel(), dtype=torch.int64, pin_memory=True
        )
        slot_mapping_cpu.copy_(full_device, non_blocking=True)
        swa_cpu = None
        if swa_device is not None:
            swa_cpu = torch.empty(
                swa_device.numel(), dtype=torch.int64, pin_memory=True
            )
            swa_cpu.copy_(swa_device, non_blocking=True)
        torch.cuda.current_stream(slot_mapping.device).synchronize()

        if swa_cpu is None:
            return slot_mapping_cpu, None
        swa_tail = self._trim_swa_slot_mapping(swa_cpu)
        # The tail is a short suffix of a long buffer; detach it so the
        # control frame carries the page, not the whole translation.
        return slot_mapping_cpu, None if swa_tail is None else swa_tail.clone()

    @staticmethod
    def _trim_swa_slot_mapping(
        swa_indices: torch.Tensor | np.ndarray,
    ) -> Optional[torch.Tensor | np.ndarray]:
        """Keep the mapped CPU suffix without dispatching Torch operations."""
        unmapped = np.flatnonzero(np.asarray(swa_indices) <= 0)
        if unmapped.size:
            swa_indices = swa_indices[int(unmapped[unmapped.size - 1]) + 1 :]
        return swa_indices if len(swa_indices) else None

    @staticmethod
    def _as_numpy_mask(mask) -> np.ndarray:
        if mask is None:
            return None
        if isinstance(mask, torch.Tensor):
            return mask.detach().cpu().numpy()
        return np.asarray(mask)

    @staticmethod
    def _to_cpu_int64(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_cuda:
            tensor = tensor.cpu()
        return tensor.to(torch.int64)

    def _wait_kv_manager_ready(self, poll_interval: float = 10.0) -> None:
        assert self.kv_manager is not None
        timeout = float(os.environ.get("FLEXKV_READY_TIMEOUT_S", "360"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("FLEXKV_READY_TIMEOUT_S must be finite and positive")
        start = time.monotonic()
        while not self.kv_manager.is_ready():
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                raise TimeoutError(f"FlexKV did not become ready within {timeout}s {self._label}")
            time.sleep(min(poll_interval, remaining))
            logger.info(
                "[FlexKV] Waiting for FlexKV ready %s (waited %.0fs)",
                self._label, time.monotonic() - start,
            )
        logger.info("[FlexKV] FlexKV is ready %s", self._label)

    def _register_with_retry(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: Optional[_IndexerBufferGroup] = None,
        max_retries: int = 360,
    ) -> None:
        """Retry GPU registration. On node_rank>0, the
        TransferManagerOnRemote may not be ready immediately; retry up
        to ~6 minutes."""
        for attempt in range(max_retries):
            try:
                self._register_to_server(kv_caches, indexer_group)
                return
            except Exception as exc:  # noqa: BLE001
                if attempt == max_retries - 1:
                    raise
                if attempt % 30 == 0:
                    logger.info(
                        "[FlexKV] GPU register retry %s attempt=%d/%d error=%s",
                        self._label,
                        attempt + 1,
                        max_retries,
                        exc,
                    )
                time.sleep(1.0)

    def _register_to_server(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: Optional[_IndexerBufferGroup] = None,
    ) -> None:
        assert len(kv_caches) > 0
        if self._is_dsv4:
            self._register_dsv4_to_server(kv_caches)
        else:
            self._register_standard_to_server(kv_caches, indexer_group)

    def _register_standard_to_server(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: Optional[_IndexerBufferGroup] = None,
    ) -> None:
        assert (
            kv_caches[0].ndim == 3
        ), f"Expected 3D KV cache tensor, got shape={kv_caches[0].shape}"

        kv_dim = self.model_config.kv_dim
        num_blocks, physical_num_kv_heads, head_size = kv_caches[0].shape
        global_num_kv_heads = self.model_config.num_kv_heads
        # FlexKV uses num_kv_heads == 1 for KV shared across all TP ranks.
        # TODO: represent partial KV-head replication when 1 < global heads < TP.

        gpu_layout = KVCacheLayout(
            type=KVCacheLayoutType.LAYERFIRST,
            num_layer=self.rank_info.num_layers_per_pp_stage,
            num_block=num_blocks // self.page_size,
            tokens_per_block=self.page_size,
            num_head=physical_num_kv_heads,
            head_size=head_size,
            kv_dim=kv_dim,
            num_kv_heads=global_num_kv_heads,
        )

        indexer_layout = None
        if indexer_group is not None:
            indexer_buffers = indexer_group.buffers
            indexer_tensor = indexer_buffers[0]
            assert indexer_tensor.ndim == 2, (
                f"Expected 2D indexer tensor (num_pages, page_stride_size), "
                f"got shape={indexer_tensor.shape}"
            )
            indexer_layout = KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=len(indexer_buffers),
                num_block=indexer_tensor.shape[0],
                tokens_per_block=1,
                num_head=1,
                head_size=indexer_tensor.shape[1],
                # Indexer: single-region single-head sidecar (kv_dim=1, num_kv_heads=1).
                kv_dim=1,
                num_kv_heads=1,
            )

        if indexer_group is not None and indexer_layout is not None:
            indexer_buffers = indexer_group.buffers
            if self.has_mamba:
                local_full_groups = (
                    self.model_config.pp_stage_layer_groups(self.rank_info.pp_rank)
                    if self.model_config.has_pp_stage_layout
                    else self.model_config.layer_groups
                )
                self.tp_client.register_to_server(
                    kv_caches=list(kv_caches) + list(indexer_buffers),
                    kv_layout=gpu_layout,
                    layer_groups=local_full_groups,
                    gpu_layouts=[
                        replace(gpu_layout, num_layer=len(self._attention_layer_ids)),
                        indexer_layout,
                    ],
                    handles_per_group=[list(kv_caches), list(indexer_buffers)],
                    **self._mamba_registration,
                )
            else:
                self.tp_client.register_to_server(
                    kv_caches=list(kv_caches) + list(indexer_buffers),
                    kv_layout=gpu_layout,
                    layer_groups=self._build_indexer_layer_group_specs(
                        kv_caches, indexer_group
                    ),
                    gpu_layouts=[gpu_layout, indexer_layout],
                    handles_per_group=[list(kv_caches), list(indexer_buffers)],
                )
        else:
            full_registration = {}
            if self.has_mamba:
                local_full_groups = (
                    self.model_config.pp_stage_layer_groups(self.rank_info.pp_rank)
                    if self.model_config.has_pp_stage_layout
                    else self.model_config.layer_groups
                )
                full_registration = dict(
                    layer_groups=local_full_groups,
                    gpu_layouts=[replace(gpu_layout, num_layer=len(self._attention_layer_ids))],
                    handles_per_group=[list(kv_caches)],
                    **self._mamba_registration,
                )
            self.tp_client.register_to_server(
                kv_caches=kv_caches,
                kv_layout=gpu_layout,
                **full_registration,
            )
        logger.info("[FlexKV] Registered KV caches to server %s", self._label)

    @staticmethod
    def _measure_swa_bytes_per_token(swa_pool: Any) -> Optional[int]:
        """Per-token-per-layer byte width of the SWA GPU buffer, measured.

        The DSv4 pools store each page as ``[num_pages, page_bytes]`` uint8,
        where ``page_bytes = kv_layout.page_bytes(page_size)`` already includes
        the layout's page-alignment padding. Dividing by the pool's own page
        size gives the per-token stride the host mirror must match, whatever
        KVLayout sglang chose (V4 585, V4.1 528, V4.1-FP4 288 at page_size=256).

        Returns None when the pool exposes no usable buffer, so callers can
        keep the configured value rather than crash on an unexpected pool.
        """
        buffers = list(getattr(swa_pool, "kv_buffer", []) or [])
        if not buffers:
            return None
        sample = buffers[0]
        page_size = int(getattr(swa_pool, "page_size", 0) or 0)
        if page_size <= 0 or sample.ndim != 2:
            return None
        if sample.shape[1] % page_size != 0:
            raise RuntimeError(
                f"FlexKV SWA buffer stride {sample.shape[1]} is not divisible "
                f"by the pool page size {page_size}; cannot derive a per-token "
                "byte width"
            )
        return int(sample.shape[1]) // page_size

    def _sync_swa_bytes_per_token(self) -> None:
        """Pin cache_config.swa.bytes_per_token_per_layer to the GPU buffer.

        ``storage_engine`` builds the CPU/SSD/REMOTE SWA layouts with
        ``head_size=bytes_per_token_per_layer``, and in the uniform (no state
        sidecar) path that number alone decides the host slot stride. DSv4.1
        has no SWA-page-mapped compress state, so it always takes that path and
        a stale estimate would silently over-allocate every SWA tier and leave
        an uninitialised tail inside each slot that SSD/remote/mooncake would
        then ship whole.
        """
        swa_cfg = self.cache_config.swa
        if swa_cfg is None or self._swa_kv_pool is None:
            return
        measured = self._measure_swa_bytes_per_token(self._swa_kv_pool)
        if measured is None:
            logger.warning(
                "[FlexKV] SWA pool %s exposes no measurable kv_buffer; keeping "
                "the configured bytes_per_token_per_layer=%d %s",
                type(self._swa_kv_pool).__name__,
                swa_cfg.bytes_per_token_per_layer,
                self._label,
            )
            return
        configured = int(swa_cfg.bytes_per_token_per_layer)
        if measured != configured:
            logger.warning(
                "[FlexKV] SWA bytes_per_token_per_layer %d -> %d (measured from "
                "the GPU pool: stride=%d / page_size=%d). The configured value "
                "assumed a different DSv4 KV layout; using the measured width "
                "so the host mirror stays byte-exact %s",
                configured,
                measured,
                int(self._swa_kv_pool.kv_buffer[0].shape[1]),
                int(self._swa_kv_pool.page_size),
                self._label,
            )
        swa_cfg.bytes_per_token_per_layer = measured

    def _build_dsv4_swa_registration(self):
        """SWA GPU pool geometry for DSv4: (caches, layout, layer_groups,
        gpu_layouts, handles_per_group), all None when the model has no SWA
        pool. Shared by the GPU registration and by the radixshmem bootstrap,
        which must know the sidecar groups before the TE sees a registration."""
        swa_caches = None
        swa_layout = None
        swa_layer_groups = None
        swa_gpu_layouts = None
        swa_handles_per_group = None
        if (
            self._swa_kv_pool is None
            or self.cache_config.swa is None
            or not self.cache_config.enable_swa_transfer
        ):
            return (None, None, None, None, None)
        swa_pool = self._swa_kv_pool
        swa_buffers = list(getattr(swa_pool, "kv_buffer", []))
        if swa_buffers:
            sample = swa_buffers[0]
            sub_page_size = int(swa_pool.page_size)
            if sample.ndim != 2 or sample.shape[1] % sub_page_size != 0:
                raise RuntimeError(
                    "FlexKV DSv4 SWA buffers must be 2D with a page-aligned stride"
                )
            # Same measurement the host pool width is pinned to in
            # _sync_swa_bytes_per_token; keep the two derived from one formula
            # so a layout change cannot move only one of them.
            head_size = self._measure_swa_bytes_per_token(swa_pool)
            swa_layout = KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=len(swa_buffers),
                num_block=sample.shape[0],
                tokens_per_block=sub_page_size,
                num_head=1,
                head_size=head_size,
                # SWA: single-region single-head sidecar (kv_dim=1, num_kv_heads=1).
                kv_dim=1,
                num_kv_heads=1,
            )
            swa_caches = list(swa_buffers)

            if self._dsv4_state_groups or self._uses_pp_stage_layout():
                swa_layer_ids = list(range(len(swa_buffers)))
                swa_layer_groups = [
                    LayerGroupSpec(
                        num_layers=len(swa_buffers),
                        num_kv_heads=1,
                        head_size=head_size,
                        layer_indices=swa_layer_ids,
                        compress_ratio=1,
                        dtype=sample.dtype,
                    )
                ]
                swa_gpu_layouts = [swa_layout]
                swa_handles_per_group = [list(swa_buffers)]

                for state_group in self._dsv4_state_groups:
                    state_buffers = state_group["buffers"]
                    ring_size = int(state_group["sub_page_size"])
                    state_pages = min(
                        int(buffer.shape[0]) // ring_size for buffer in state_buffers
                    )
                    if state_pages < sample.shape[0]:
                        raise RuntimeError(
                            f"FlexKV DSv4 state group {state_group['name']!r} "
                            f"has {state_pages} pages, SWA has {sample.shape[0]}"
                        )
                    state_layout = KVCacheLayout(
                        type=KVCacheLayoutType.LAYERFIRST,
                        num_layer=len(state_group["layer_ids"]),
                        num_block=state_pages,
                        tokens_per_block=ring_size,
                        num_head=1,
                        head_size=int(state_group["head_size"]),
                        # State sidecar: single-region single-head (kv_dim=1, num_kv_heads=1).
                        kv_dim=1,
                        num_kv_heads=1,
                    )
                    swa_layer_groups.append(
                        LayerGroupSpec(
                            num_layers=len(state_group["layer_ids"]),
                            num_kv_heads=1,
                            head_size=int(state_group["head_size"]),
                            layer_indices=list(state_group["layer_ids"]),
                            compress_ratio=int(state_group["ratio"]),
                            dtype=state_group["dtype"],
                        )
                    )
                    swa_gpu_layouts.append(state_layout)
                    swa_handles_per_group.append(list(state_buffers))
                    swa_caches.extend(state_buffers)

        return (swa_caches, swa_layout, swa_layer_groups, swa_gpu_layouts,
                swa_handles_per_group)

    def _register_dsv4_to_server(self, kv_caches: List[torch.Tensor]) -> None:
        """Register DSv4 main KV groups plus SWA/state sidecars."""
        layer_groups: List[LayerGroupSpec] = []
        gpu_layouts: List[KVCacheLayout] = []
        handles_per_group: List[List[torch.Tensor]] = []
        all_buffers: List[torch.Tensor] = []

        for group in self._dsv4_layer_groups:
            buffers = group["buffers"]
            sample = buffers[0]
            if sample.ndim != 2:
                raise RuntimeError(
                    f"FlexKV DSv4 group {group['name']!r} expects 2D page "
                    f"buffers, got shape={tuple(sample.shape)}"
                )
            if any(buf.shape != sample.shape for buf in buffers):
                raise RuntimeError(
                    f"FlexKV DSv4 group {group['name']!r} has mixed shapes"
                )
            sub_page_size = int(group["sub_page_size"])
            if self.page_size % int(group["ratio"]) != 0:
                raise RuntimeError(
                    f"FlexKV page_size={self.page_size} is not divisible by "
                    f"DSv4 ratio={group['ratio']}"
                )
            if sample.shape[1] % sub_page_size != 0:
                raise RuntimeError(
                    f"FlexKV DSv4 group {group['name']!r} page stride "
                    f"{sample.shape[1]} is not divisible by {sub_page_size}"
                )
            head_size = sample.shape[1] // sub_page_size
            layer_groups.append(
                LayerGroupSpec(
                    num_layers=len(group["layer_ids"]),
                    num_kv_heads=1,
                    head_size=head_size,
                    layer_indices=list(group["layer_ids"]),
                    compress_ratio=int(group["ratio"]),
                    dtype=group["dtype"],
                )
            )
            gpu_layouts.append(
                KVCacheLayout(
                    type=KVCacheLayoutType.LAYERFIRST,
                    num_layer=len(group["layer_ids"]),
                    num_block=sample.shape[0],
                    tokens_per_block=sub_page_size,
                    num_head=1,
                    head_size=head_size,
                    kv_dim=self.model_config.kv_dim,
                    num_kv_heads=self.model_config.num_kv_heads,
                )
            )
            handles_per_group.append(list(buffers))
            all_buffers.extend(buffers)

        if len(all_buffers) != len(kv_caches):
            raise RuntimeError(
                f"FlexKV DSv4 flattened {len(all_buffers)} buffers, expected "
                f"{len(kv_caches)}"
            )

        # The primary layout owns the full PP-stage layer-id namespace. Group
        # layouts remain local because several groups cover disjoint layer sets.
        first_layout = gpu_layouts[0]
        primary_layout = KVCacheLayout(
            type=first_layout.type,
            num_layer=self.rank_info.num_layers_per_pp_stage,
            num_block=first_layout.num_block,
            tokens_per_block=first_layout.tokens_per_block,
            num_head=first_layout.num_head,
            head_size=first_layout.head_size,
            kv_dim=first_layout.kv_dim,
            num_kv_heads=first_layout.num_kv_heads,
        )

        (swa_caches, swa_layout, swa_layer_groups, swa_gpu_layouts,
         swa_handles_per_group) = self._build_dsv4_swa_registration()

        self.tp_client.register_to_server(
            kv_caches=all_buffers,
            kv_layout=primary_layout,
            layer_groups=layer_groups,
            gpu_layouts=gpu_layouts,
            handles_per_group=handles_per_group,
            swa_caches=swa_caches,
            swa_layout=swa_layout,
            swa_layer_groups=swa_layer_groups,
            swa_gpu_layouts=swa_gpu_layouts,
            swa_handles_per_group=swa_handles_per_group,
        )
        logger.info(
            "[FlexKV-DSv4] registered %d main groups, SWA=%s, state_groups=%d",
            len(layer_groups),
            swa_caches is not None,
            len(self._dsv4_state_groups),
        )

    def _send_slot_mapping_to_remote(
        self, task_id: int, slot_mapping_cpu: torch.Tensor,
        swa_slot_mapping: Optional[torch.Tensor] = None,
    ) -> None:
        block_size = self.cache_config.tokens_per_block
        full_blocks = slot_mapping_cpu.numpy()[::block_size] // block_size
        swa_blocks = (
            None if swa_slot_mapping is None
            else swa_slot_mapping.numpy()[::block_size] // block_size
        )
        self.tp_client.set_slot_mapping(task_id, full_blocks, swa_blocks)

    def _send_eventfds_to_worker(self, retry_interval: float = 1.0) -> None:
        """UDS handshake with the FlexKV layerwise transfer worker.

        Sends per-counter eventfd FDs over a unix domain socket using
        ``SCM_RIGHTS``. Retries connect (worker may not yet be up) and
        retries the whole connect+send sequence on send error.
        """
        max_retries = self._layerwise_eventfd_connect_max_retries
        max_send_retries = 3
        last_error: Optional[BaseException] = None

        assert self.layer_done_counter is not None

        for send_attempt in range(max_send_retries):
            sock: Optional[socket.socket] = None
            try:
                # Phase 1: connect (worker may not yet be up).
                for attempt in range(max_retries):
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        sock.connect(self._layerwise_socket)
                        logger.info(
                            "[FlexKV] Eventfd connected %s socket=%s attempts=%d",
                            self._label,
                            self._layerwise_socket,
                            attempt + 1,
                        )
                        break
                    except (FileNotFoundError, ConnectionRefusedError) as exc:
                        sock.close()
                        sock = None
                        if attempt == max_retries - 1:
                            raise RuntimeError(
                                f"[FlexKV] Failed to connect to eventfd socket "
                                f"{self._layerwise_socket} after {max_retries} attempts"
                            ) from exc
                        time.sleep(retry_interval)
                assert sock is not None

                # Phase 2: send 16-byte metadata + per-counter FDs + read ACK.
                num_counters = self.layer_done_counter.num_counters
                metadata = struct.pack(
                    "iiii",
                    self.rank_info.effective_tp_rank,
                    self.model_config.effective_tp_size_per_node,
                    self.rank_info.num_layers_per_pp_stage,
                    num_counters,
                )
                sock.sendall(metadata)
                for counter_id in range(num_counters):
                    fds = self.layer_done_counter.events[counter_id].load_event_fds
                    send_fds(sock, fds, struct.pack("i", counter_id))
                sock.settimeout(30.0)
                try:
                    ack = sock.recv(1)
                except socket.timeout as exc:
                    raise RuntimeError(
                        "Timed out waiting for ACK from FlexKV layerwise worker"
                    ) from exc
                if not ack or ack[0] != 1:
                    raise RuntimeError(
                        f"FlexKV layerwise worker NACK'd eventfd transfer (ack={ack!r})"
                    )

                # Phase 3: the worker's IPC event handles, if it is running the
                # pipelined path. A length of 0 means it is not, and the fds
                # keep their original "layer landed" meaning -- so an old
                # worker and a new consumer still agree.
                #
                # Only read when we asked for pipelining. A worker from before
                # this protocol existed sends a bare ACK and nothing else, so
                # reading the length unconditionally would hang the default
                # path for 30s and then fail it -- a regression for everyone
                # who has not opted in.
                handle_blob = b""
                if GLOBAL_CONFIG_FROM_ENV.layerwise_pipeline:
                    try:
                        raw_len = recv_exactly(sock, 4)
                    except Exception as exc:  # noqa: BLE001
                        raise RuntimeError(
                            "FLEXKV_LAYERWISE_PIPELINE is set but the worker "
                            "did not send the IPC handle length; it is "
                            f"probably an older build: {exc}"
                        ) from exc
                    (blob_len,) = struct.unpack("i", raw_len)
                    if blob_len < 0:
                        raise RuntimeError(
                            f"Invalid IPC handle blob length {blob_len}"
                        )
                    if blob_len:
                        handle_blob = recv_exactly(sock, blob_len)
                        self.layer_done_counter.attach_ipc_handles(handle_blob)
                    else:
                        raise RuntimeError(
                            "FLEXKV_LAYERWISE_PIPELINE is set but the worker "
                            "exported no IPC handles; the consumer would "
                            "silently fall back to blocking waits"
                        )

                logger.info(
                    "[FlexKV] Eventfd handshake complete %s counters=%d "
                    "layers=%d pipelined=%s",
                    self._label,
                    num_counters,
                    self.rank_info.num_layers_per_pp_stage,
                    bool(handle_blob),
                )
                return
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning(
                    "[FlexKV] Eventfd handshake send_attempt=%d/%d failed: %s",
                    send_attempt + 1,
                    max_send_retries,
                    exc,
                )
            finally:
                if sock is not None:
                    sock.close()
                time.sleep(retry_interval)

        raise RuntimeError(
            f"[FlexKV] Failed to send eventfds to {self._layerwise_socket} "
            f"after {max_send_retries} attempts: {last_error}"
        )
