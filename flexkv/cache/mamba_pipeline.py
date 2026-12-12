# SPDX-License-Identifier: Apache-2.0
"""LOOKUP / host-prefetch split for Mamba checkpoints.

Default config keeps today's behavior: a GET waits for the whole Full read
and the whole snapshot read before either H2D may start, and prefetch runs
until that snapshot is staged.

When the knobs are on:

* LOOKUP is a tree match. It does not reserve host slots or build a transfer.
* Host prefetch is a separate read into CPU slots. ``timeout`` stops at a
  budget and ``best_effort`` stops when the GPU can start. Ranks take the
  minimum committed prefix, including PP stages, so they stay on one length.
* A checkpoint is usable only when the entire snapshot is staged. A short
  Full-page prefix may be kept; a prefix of a snapshot may not.
* ``leader_device_len`` stays an equality check. It is not folded into the min.
* Per-layer H2D release lets a layer's copy start when that layer's bytes are
  on the host. The eventfd contract is unchanged: one token per layer, posted
  by the existing layerwise op after that layer's members land.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_POLICIES = ("wait_complete", "timeout", "best_effort")

# Env vars override the same-named yaml fields only when the variable is set.
_ENV_SPEC = (
    ("FLEXKV_MAMBA_LOOKUP_PREFETCH_SPLIT", "enable_mamba_lookup_prefetch_split", "bool"),
    ("FLEXKV_MAMBA_PREFETCH_POLICY", "mamba_prefetch_policy", "policy"),
    ("FLEXKV_MAMBA_PREFETCH_TIMEOUT_BASE_S", "mamba_prefetch_timeout_base_s", "float"),
    ("FLEXKV_MAMBA_PREFETCH_TIMEOUT_PER_KI_TOKEN_S", "mamba_prefetch_timeout_per_ki_token_s", "float"),
    ("FLEXKV_MAMBA_PREFETCH_TIMEOUT_MAX_S", "mamba_prefetch_timeout_max_s", "float"),
    ("FLEXKV_MAMBA_PREFETCH_TIMEOUT_BUDGET_S", "mamba_prefetch_timeout_budget_s", "optional_float"),
    ("FLEXKV_MAMBA_PREFETCH_MIN_LOAD_TOKENS", "mamba_prefetch_min_load_tokens", "int"),
    ("FLEXKV_MAMBA_LAYERWISE_H2D_RELEASE", "enable_mamba_layerwise_h2d_release", "bool"),
)


class LeaderDeviceLenError(RuntimeError):
    """PP stages disagree on the L1 prefix. This is never resolved by min()."""


@dataclass(frozen=True)
class MambaPipelineConfig:
    """Knobs for optimization #2. Defaults match the blocking GET."""

    lookup_prefetch_split: bool = False
    prefetch_policy: str = "wait_complete"
    timeout_base_s: float = 1.0
    timeout_per_ki_token_s: float = 0.25
    timeout_max_s: float = 30.0
    timeout_budget_s: Optional[float] = None
    min_load_tokens: int = 256
    layerwise_h2d_release: bool = False

    def validate(self) -> None:
        if self.prefetch_policy not in _POLICIES:
            raise ValueError(
                f"mamba_prefetch_policy must be one of {_POLICIES}, "
                f"got {self.prefetch_policy!r}"
            )
        if type(self.min_load_tokens) is not int or self.min_load_tokens < 0:
            raise ValueError("mamba_prefetch_min_load_tokens must be a non-negative integer")
        for name in (
            "timeout_base_s",
            "timeout_per_ki_token_s",
            "timeout_max_s",
            "timeout_budget_s",
        ):
            value = getattr(self, name)
            if value is None and name == "timeout_budget_s":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"mamba_prefetch_{name} must be finite and non-negative")
        if type(self.lookup_prefetch_split) is not bool or type(self.layerwise_h2d_release) is not bool:
            raise ValueError("Mamba pipeline enable flags must be booleans")

    def budget_s(self, candidate_tokens: int) -> float:
        if self.timeout_budget_s is not None:
            return float(self.timeout_budget_s)
        tokens = max(0, int(candidate_tokens))
        return min(
            float(self.timeout_max_s),
            float(self.timeout_base_s) + float(self.timeout_per_ki_token_s) * tokens / 1024.0,
        )

    @property
    def active(self) -> bool:
        return bool(self.lookup_prefetch_split or self.layerwise_h2d_release)


def pipeline_config_from(config: Any) -> MambaPipelineConfig:
    """Read the knobs from a CacheConfig, UserConfig, or test stub."""
    if config is None:
        return MambaPipelineConfig()
    budget = getattr(config, "mamba_prefetch_timeout_budget_s", None)
    cfg = MambaPipelineConfig(
        lookup_prefetch_split=bool(getattr(config, "enable_mamba_lookup_prefetch_split", False)),
        prefetch_policy=str(getattr(config, "mamba_prefetch_policy", "wait_complete") or "wait_complete"),
        timeout_base_s=float(getattr(config, "mamba_prefetch_timeout_base_s", 1.0)),
        timeout_per_ki_token_s=float(getattr(config, "mamba_prefetch_timeout_per_ki_token_s", 0.25)),
        timeout_max_s=float(getattr(config, "mamba_prefetch_timeout_max_s", 30.0)),
        timeout_budget_s=None if budget is None else float(budget),
        min_load_tokens=int(getattr(config, "mamba_prefetch_min_load_tokens", 256)),
        layerwise_h2d_release=bool(getattr(config, "enable_mamba_layerwise_h2d_release", False)),
    )
    return cfg


def _parse_env_value(kind: str, raw: str, env_name: str):
    text = raw.strip()
    if kind == "bool":
        if text not in ("0", "1"):
            raise ValueError(f"{env_name} must be 0 or 1, got {raw!r}")
        return text == "1"
    if kind == "policy":
        policy = text.lower()
        if policy not in _POLICIES:
            raise ValueError(f"{env_name} must be one of {_POLICIES}, got {raw!r}")
        return policy
    if kind == "int":
        try:
            value = int(text)
        except ValueError as exc:
            raise ValueError(f"{env_name} must be an integer, got {raw!r}") from exc
        if value < 0:
            raise ValueError(f"{env_name} must be non-negative, got {value}")
        return value
    if kind == "optional_float":
        if text.lower() in ("", "none"):
            return None
        kind = "float"
    if kind == "float":
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"{env_name} must be a number, got {raw!r}") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{env_name} must be finite and non-negative, got {raw!r}")
        return value
    raise ValueError(f"unknown env kind {kind}")


def apply_mamba_pipeline_env_overrides(config: Any) -> Tuple[str, ...]:
    """Override yaml/user fields only for env vars that are actually set.

    Returns the attribute names that changed. Unset variables leave the
    object's current values, which is how a yaml file stays in effect.
    """
    applied = []
    for env_name, attr, kind in _ENV_SPEC:
        if env_name not in os.environ:
            continue
        setattr(config, attr, _parse_env_value(kind, os.environ[env_name], env_name))
        applied.append(attr)
    pipeline_config_from(config).validate()
    return tuple(applied)


@dataclass(frozen=True)
class MambaLookup:
    """Tree match only. No reservation and no transfer graph."""

    device: str
    full_blocks: int
    mamba_blocks: int
    cpu_full_blocks: int
    cpu_mamba_blocks: int

    def __post_init__(self) -> None:
        if self.mamba_blocks > self.full_blocks:
            raise ValueError("Mamba checkpoint cannot extend past the Full prefix")
        if self.cpu_mamba_blocks > self.cpu_full_blocks:
            raise ValueError("CPU Mamba checkpoint cannot extend past the CPU Full prefix")

    @property
    def on_cpu(self) -> bool:
        return self.device == "cpu"

    @property
    def needs_host_prefetch(self) -> bool:
        return self.device in ("ssd", "remote") and self.mamba_blocks > self.cpu_mamba_blocks


def should_prefetch(lookup: MambaLookup, tokens_per_block: int, min_load_tokens: int) -> bool:
    """A snapshot that is not on CPU is always worth fetching.

    The token threshold only suppresses a Full-page prefetch when the
    checkpoint itself is already on CPU. The snapshot has no token length;
    it is what lets the linear layers resume.
    """
    if lookup.device not in ("ssd", "remote"):
        return False
    if lookup.mamba_blocks > lookup.cpu_mamba_blocks:
        return True
    gap_blocks = max(0, lookup.full_blocks - lookup.cpu_full_blocks)
    return gap_blocks * int(tokens_per_block) >= int(min_load_tokens)


def stop_reason(policy: str, event: Optional[str], now: float, deadline: Optional[float]) -> Optional[str]:
    if policy not in _POLICIES:
        raise ValueError(f"unknown prefetch policy: {policy!r}")
    if event == "request_abort":
        return "request_abort"
    if policy == "wait_complete":
        return None
    if policy == "timeout":
        if deadline is not None and now >= deadline:
            return "deadline"
        return None
    if event == "demand":
        return "demand"
    return None


@dataclass
class StagingProgress:
    """Host progress. ``state_ready`` means the whole snapshot, never a prefix of it."""

    staged_full_blocks: int = 0
    state_ready: bool = False
    ready_layers: Tuple[int, ...] = ()
    failed: bool = False
    stop_reason: Optional[str] = None


@dataclass(frozen=True)
class CommittedPrefix:
    """Prefix the ranks may start from.

    ``mamba_blocks`` is a fully staged checkpoint (or zero). ``full_blocks``
    is the Full-page prefix that may be copied. It is never a half snapshot.
    """

    full_blocks: int
    mamba_blocks: int
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.mamba_blocks < 0 or self.full_blocks < 0:
            raise ValueError("committed prefix must be non-negative")
        if self.mamba_blocks > self.full_blocks:
            raise ValueError("checkpoint cannot extend past the Full prefix")


@dataclass(frozen=True)
class PrefetchLaunchPlan:
    """What launch should copy, decided without blocking the caller.

    ``wait_for_reads`` means the snapshot is still the plan: H2D for each
    side starts when that side's read completes. Otherwise ``blocks`` is the
    prefix already on the host, which may be only the CPU checkpoint.
    """

    blocks: int
    wait_for_reads: bool
    committed: CommittedPrefix


def plan_prefetch_launch(session: Any) -> PrefetchLaunchPlan:
    """Poll once, then choose the restore length launch may use.

    Reads that are already in flight stay the plan until a stop is recorded.
    ``timeout`` records ``deadline`` only after the budget. ``best_effort``
    records ``demand`` on this poll, so it commits whatever is staged now,
    including a retreat to the CPU checkpoint. A stop never keeps a partial
    snapshot.
    """
    session.poll(event="demand")
    committed = session.commit()
    reads_inflight = bool(getattr(session, "submitted", False) and getattr(session, "outstanding", ()))
    wait = (
        reads_inflight
        and session.progress.stop_reason is None
        and not session.progress.failed
        and not session.keeps_snapshot(committed)
    )
    blocks = int(session.lookup.mamba_blocks) if wait else int(committed.mamba_blocks)
    return PrefetchLaunchPlan(blocks=blocks, wait_for_reads=wait, committed=committed)


def commit_prefix(lookup: MambaLookup, progress: StagingProgress) -> CommittedPrefix:
    """Choose the prefix that is actually on the host.

    CPU-resident pages count even when L3 has not delivered anything. The
    deep checkpoint counts only when its snapshot is fully staged and every
    Full page up to that boundary is available. Otherwise the commit retreats
    to the CPU checkpoint, or to zero. It never returns a partial snapshot.
    """
    available_full = max(int(progress.staged_full_blocks), int(lookup.cpu_full_blocks))
    available_full = min(available_full, int(lookup.full_blocks))
    deep_ready = (
        bool(progress.state_ready)
        and not progress.failed
        and int(lookup.mamba_blocks) <= available_full
        and int(lookup.mamba_blocks) > int(lookup.cpu_mamba_blocks)
    )
    if deep_ready:
        mamba = int(lookup.mamba_blocks)
    elif int(lookup.cpu_mamba_blocks) <= available_full:
        mamba = int(lookup.cpu_mamba_blocks)
    else:
        mamba = 0
    # Full pages past the usable checkpoint stay available for a caller that
    # only needs Full KV. The linear boundary itself does not move past a
    # checkpoint whose snapshot is incomplete.
    full = available_full
    if mamba > full:
        mamba = full
    return CommittedPrefix(full_blocks=full, mamba_blocks=mamba, reason=progress.stop_reason)


def keeps_deep_snapshot(lookup: MambaLookup, progress: StagingProgress, committed: CommittedPrefix) -> bool:
    return (
        bool(progress.state_ready)
        and not progress.failed
        and committed.mamba_blocks == lookup.mamba_blocks
        and committed.mamba_blocks > lookup.cpu_mamba_blocks
    )


def consensus_prefix_blocks(local_blocks: int, peer_blocks: Iterable[int] = ()) -> int:
    """Min prefix across TP and PP ranks. An empty peer list returns ``local``."""
    values = [int(local_blocks)]
    values.extend(int(peer) for peer in peer_blocks)
    if any(value < 0 for value in values):
        raise ValueError("prefix blocks must be non-negative")
    return min(values)


def assert_leader_device_len(local_device_len: int, leader_device_len: int, *, pp_rank: int = -1) -> None:
    """PP L1 prefixes must match. Do not min-reduce this value."""
    if int(local_device_len) != int(leader_device_len):
        raise LeaderDeviceLenError(
            f"Cross-PP L1 prefix divergence on pp_rank={pp_rank}: "
            f"local_device_len={int(local_device_len)} != "
            f"leader_device_len={int(leader_device_len)}"
        )


def agree_restore_prefix(sync: Any, local_blocks: int) -> int:
    """All-reduce the committed prefix.

    ``skip_pp`` stays false so PP stages lockstep on one length. This does
    not read or write ``leader_device_len``.
    """
    local_blocks = int(local_blocks)
    if local_blocks < 0:
        raise ValueError("prefix blocks must be non-negative")
    if sync is None or not getattr(sync, "needs_sync", False):
        return local_blocks
    agreed = sync.all_reduce_min(local_blocks, skip_pp=False)
    return int(agreed)


def agree_prefix_preserving_device_len(
    sync: Any,
    local_blocks: int,
    local_device_len: int,
    leader_device_len: int,
    *,
    pp_rank: int = -1,
) -> int:
    """Check L1 equality first, then min the prefetch prefix."""
    assert_leader_device_len(local_device_len, leader_device_len, pp_rank=pp_rank)
    return agree_restore_prefix(sync, local_blocks)


def check_agreed_restore_blocks(planned_blocks: int, agreed_blocks: int) -> None:
    if int(agreed_blocks) != int(planned_blocks):
        raise RuntimeError(
            f"Mamba prefetch prefix consensus is {int(agreed_blocks)} blocks, "
            f"planned restore is {int(planned_blocks)}; rebuild the restore "
            "for the agreed prefix"
        )


@dataclass
class MambaPrefetchSession:
    """One request's host prefetch. The caller polls and then commits."""

    config: MambaPipelineConfig
    lookup: MambaLookup
    created: float
    deadline: Optional[float]
    progress: StagingProgress = field(default_factory=StagingProgress)
    clock: Callable[[], float] = field(default=lambda: 0.0, repr=False)
    reservation_blocks: Tuple[int, ...] = ()
    reservation_start: int = 0
    reservation_slot: Optional[int] = None
    host_full_blocks: Tuple[int, ...] = ()
    op_callbacks: Dict[int, Callable] = field(default_factory=dict)
    outstanding: set = field(default_factory=set)
    submitted: bool = False
    drop_all: bool = False
    _released: bool = False
    _reclaim_pending: bool = False
    _pending_commit: Optional[CommittedPrefix] = None
    _cleanup: Optional[Callable[[Sequence[int], Optional[int]], None]] = field(default=None, repr=False)

    @classmethod
    def start(
        cls,
        config: MambaPipelineConfig,
        lookup: MambaLookup,
        candidate_tokens: int,
        *,
        clock: Callable[[], float],
    ) -> "MambaPrefetchSession":
        config.validate()
        now = float(clock())
        deadline = None
        if config.prefetch_policy == "timeout":
            deadline = now + config.budget_s(candidate_tokens)
        return cls(
            config=config,
            lookup=lookup,
            created=now,
            deadline=deadline,
            clock=clock,
        )

    def bind_reservation(
        self,
        block_ids: Sequence[int],
        start_block: int,
        slot: Optional[int],
        cleanup: Callable[[Sequence[int], Optional[int]], None],
        host_full_blocks: Sequence[int],
    ) -> None:
        self.reservation_blocks = tuple(int(block) for block in block_ids)
        self.reservation_start = int(start_block)
        self.reservation_slot = None if slot is None else int(slot)
        self.host_full_blocks = tuple(int(block) for block in host_full_blocks)
        self._cleanup = cleanup

    def note_full_prefix(self, blocks: int) -> None:
        blocks = int(blocks)
        if blocks < 0:
            raise ValueError("staged full prefix must be non-negative")
        # Contiguous prefix only. A hole does not extend the committed length.
        self.progress.staged_full_blocks = max(self.progress.staged_full_blocks, blocks)

    def note_state_ready(self) -> None:
        self.progress.state_ready = True

    def note_layer_ready(self, layer: int) -> None:
        """Record that one layer's bytes are on the host.

        This does not mark the snapshot valid. A checkpoint still requires
        ``note_state_ready`` after every layer of that snapshot has landed.
        """
        layer = int(layer)
        if layer not in self.progress.ready_layers:
            self.progress.ready_layers = tuple(sorted((*self.progress.ready_layers, layer)))

    def note_failure(self, *, state: bool = False) -> None:
        self.progress.failed = True
        if state:
            self.progress.state_ready = False

    def poll(self, now: Optional[float] = None, event: Optional[str] = None) -> Optional[str]:
        if self.progress.stop_reason is not None:
            return self.progress.stop_reason
        current = self.clock() if now is None else float(now)
        reason = stop_reason(self.config.prefetch_policy, event, current, self.deadline)
        if reason:
            self.progress.stop_reason = reason
        return reason

    def commit(self) -> CommittedPrefix:
        return commit_prefix(self.lookup, self.progress)

    def keeps_snapshot(self, committed: Optional[CommittedPrefix] = None) -> bool:
        if self.drop_all:
            return False
        committed = self.commit() if committed is None else committed
        return keeps_deep_snapshot(self.lookup, self.progress, committed)

    def mark_submitted(self, op_ids: Iterable[int]) -> None:
        """Reads have been handed to the transfer engine. Do not reuse their buffers yet."""
        self.submitted = True
        self.outstanding.update(int(op_id) for op_id in op_ids)

    def note_read_finished(self, op_id: int) -> None:
        self.outstanding.discard(int(op_id))
        if self._reclaim_pending and not self.outstanding:
            self._reclaim_now(self._pending_commit)
            hook = getattr(self, "_after_reclaim", None)
            if hook is not None:
                self._after_reclaim = None
                hook()

    def release_uncommitted(self, committed: Optional[CommittedPrefix] = None) -> CommittedPrefix:
        """Free host blocks and the staging slot this commit does not keep.

        If reads are still in flight, reclamation waits until each of them
        has finished. A kept snapshot's slot stays allocated for restore.
        ``request_abort`` sets ``drop_all`` so nothing is kept.
        """
        committed = self.commit() if committed is None else committed
        if self._released:
            return committed
        if self._reclaim_pending:
            return self._pending_commit or committed
        if self.submitted and self.outstanding:
            self._reclaim_pending = True
            self._pending_commit = committed
            return committed
        return self._reclaim_now(committed)

    def _reclaim_now(self, committed: Optional[CommittedPrefix]) -> CommittedPrefix:
        committed = self.commit() if committed is None else committed
        if self._released:
            return committed
        self._released = True
        self._reclaim_pending = False
        if self._cleanup is None:
            return committed
        if self.keeps_snapshot(committed):
            free_blocks = [
                block
                for index, block in enumerate(self.reservation_blocks)
                if self.reservation_start + index >= committed.full_blocks
            ]
            free_slot = None
        else:
            free_blocks = list(self.reservation_blocks)
            free_slot = self.reservation_slot
        self._cleanup(free_blocks, free_slot)
        if free_slot is not None:
            self.reservation_slot = None
            self.reservation_blocks = ()
        return committed

    def abort(self, reason: str = "request_abort") -> CommittedPrefix:
        self.progress.stop_reason = reason
        if reason in ("request_abort", "reset", "shutdown", "cancelled"):
            self.drop_all = True
        return self.release_uncommitted()


@dataclass
class ReleaseWave:
    """One H2D submission gated on staging keys."""

    preds: Tuple[str, ...]
    graph: Any
    pp_rank: int
    layer: Optional[int] = None
    wave_id: int = 0


class LayerReleaseGate:
    """Release H2D waves as the staging keys they need complete.

    A failed key fails only the waves that depend on it. Other waves still
    run. ``full`` (the whole Full read) satisfies every ``full:<layer>``
    wait, and failing it fails those waits too.
    """

    def __init__(self) -> None:
        self.completed = set()
        self.failed = set()
        self._waves: List[ReleaseWave] = []
        self._waiting: List[ReleaseWave] = []

    def add(self, wave: ReleaseWave) -> Tuple[List[ReleaseWave], List[ReleaseWave]]:
        self._waiting.append(wave)
        return self._drain()

    def complete_key(self, key: str, *, failed: bool = False) -> Tuple[List[ReleaseWave], List[ReleaseWave]]:
        key = str(key)
        if failed:
            self.failed.add(key)
            self.completed.discard(key)
        elif key not in self.failed:
            self.completed.add(key)
        return self._drain()

    def _satisfied(self, key: str) -> bool:
        if key in self.completed:
            return True
        if key.startswith("full:") and "full" in self.completed:
            return True
        return False

    def _key_failed(self, key: str) -> bool:
        if key in self.failed:
            return True
        if key.startswith("full:") and "full" in self.failed:
            return True
        return False

    def _drain(self) -> Tuple[List[ReleaseWave], List[ReleaseWave]]:
        ready: List[ReleaseWave] = []
        failed: List[ReleaseWave] = []
        still: List[ReleaseWave] = []
        for wave in self._waiting:
            if any(self._key_failed(key) for key in wave.preds):
                failed.append(wave)
            elif all(self._satisfied(key) for key in wave.preds):
                ready.append(wave)
            else:
                still.append(wave)
        self._waiting = still
        self._waves.extend(ready)
        return ready, failed


def detach_mamba_prefetch_session(graph: Any) -> Any:
    """Remove the parent-process session before the graph is pickled to a worker.

    The session owns reservations and callbacks. Those closures cannot cross
    a spawn boundary, and the worker only needs the read ops.
    """
    session = getattr(graph, "mamba_prefetch_session", None)
    if session is not None:
        try:
            del graph.mamba_prefetch_session
        except AttributeError:
            pass
    return session


def staging_release_key(op: Any) -> str:
    pool = getattr(op, "pool_id", None)
    pool_name = getattr(pool, "name", str(pool))
    if pool_name == "MAMBA" or getattr(op, "h2d_release_pool", None) == "state":
        return "state"
    gran = int(getattr(op, "layer_granularity", -1) or -1)
    if gran > 0:
        return f"full:{int(getattr(op, 'layer_id', 0) or 0)}"
    return "full"


def mamba_layer_indices(cache_config: Any) -> Tuple[int, ...]:
    mamba = getattr(cache_config, "mamba", None)
    groups = getattr(mamba, "layer_groups", None) or []
    layers: List[int] = []
    for group in groups:
        layers.extend(int(layer) for layer in (getattr(group, "layer_indices", ()) or ()))
    return tuple(dict.fromkeys(layers))


def resolved_num_layers(model_config: Any, cache_config: Any, mamba_layers: Sequence[int]) -> int:
    explicit = int(getattr(cache_config, "mamba_release_num_layers", 0) or 0)
    if explicit > 0:
        return explicit
    num_layers = int(getattr(model_config, "num_layers", 0) or 0)
    if num_layers <= 0 and mamba_layers:
        num_layers = max(int(layer) for layer in mamba_layers) + 1
    return max(0, num_layers)


def _layer_preds(layer: int, keys: set, mamba_layer: bool) -> Tuple[str, ...]:
    preds = []
    specific = f"full:{layer}"
    if specific in keys:
        preds.append(specific)
    elif "full" in keys:
        preds.append("full")
    if mamba_layer and "state" in keys:
        preds.append("state")
    return tuple(preds)


def build_pp_release_waves(
    *,
    full_src,
    full_dst,
    mamba_src,
    mamba_dst,
    staging_keys: Sequence[str],
    num_layers: int,
    mamba_layers: Sequence[int],
    layerwise: bool,
    counter_id: int,
    pp_rank: int,
    dp_client_id: int,
) -> List[ReleaseWave]:
    """Build the H2D graphs a PP stage may submit before the other pool lands.

    Without layerwise transfer each pool is one H2D: the plain worker copies
    every layer of that pool, so the wave waits for every Full staging key.
    With layerwise transfer each original layer is its own op. The worker
    posts one eventfd token for that layer and does not post it twice.
    """
    import numpy as np

    from flexkv.common.transfer import LayerwiseTransferOp, TransferOp, TransferOpGraph, TransferType
    from flexkv.common.pool import PoolId

    keys = set(staging_keys)
    mamba_set = set(int(layer) for layer in mamba_layers)
    empty = np.empty(0, dtype=np.int64)
    full_src = np.asarray(full_src, dtype=np.int64)
    full_dst = np.asarray(full_dst, dtype=np.int64)
    mamba_src = np.asarray(mamba_src, dtype=np.int64)
    mamba_dst = np.asarray(mamba_dst, dtype=np.int64)
    waves: List[ReleaseWave] = []

    def _graph_with(op) -> Any:
        graph = TransferOpGraph()
        graph.add_transfer_op(op)
        return graph

    # A stage with only Full layers still needs one op per layer so its
    # eventfd tokens are posted. Mamba ids stay empty on those layers.
    use_layers = bool(layerwise and num_layers > 0 and (mamba_set or full_src.size))
    if not use_layers:
        if full_src.size:
            per_layer = [key for key in keys if key.startswith("full:")]
            preds = tuple(sorted(per_layer)) if per_layer else (("full",) if "full" in keys else ())
            op = TransferOp(
                graph_id=0,
                transfer_type=TransferType.H2D,
                src_block_ids=full_src,
                dst_block_ids=full_dst,
                dp_client_id=dp_client_id,
                pool_id=PoolId.FULL_KV,
                target_pp_rank=int(pp_rank),
            )
            waves.append(ReleaseWave(preds=preds, graph=_graph_with(op), pp_rank=int(pp_rank), layer=None))
        if mamba_src.size:
            preds = ("state",) if "state" in keys else ()
            op = TransferOp(
                graph_id=0,
                transfer_type=TransferType.H2D,
                src_block_ids=mamba_src,
                dst_block_ids=mamba_dst,
                dp_client_id=dp_client_id,
                pool_id=PoolId.MAMBA,
                target_pp_rank=int(pp_rank),
            )
            waves.append(ReleaseWave(preds=preds, graph=_graph_with(op), pp_rank=int(pp_rank), layer=None))
        return waves

    for layer in range(int(num_layers)):
        is_mamba = layer in mamba_set
        op = LayerwiseTransferOp(
            graph_id=0,
            src_block_ids_h2d=full_src if full_src.size else empty,
            dst_block_ids_h2d=full_dst if full_dst.size else empty,
            mamba_src_block_ids_h2d=mamba_src if is_mamba else empty,
            mamba_dst_block_ids_h2d=mamba_dst if is_mamba else empty,
            dp_client_id=dp_client_id,
            counter_id=int(counter_id),
            layer_id=layer,
            layer_granularity=1,
            target_pp_rank=int(pp_rank),
        )
        waves.append(ReleaseWave(
            preds=_layer_preds(layer, keys, is_mamba and mamba_src.size > 0),
            graph=_graph_with(op),
            pp_rank=int(pp_rank),
            layer=layer,
        ))
    return waves


def staging_op_failed(completed_op: Any, *, expects_bitmap: bool = False) -> bool:
    """A key-addressed read with no bitmap is not a hit.

    ``expects_bitmap`` is set for Mooncake REMOTE2H. A missing or short
    result must not release the H2D that depends on that read.
    """
    if completed_op is None:
        return bool(expects_bitmap)
    if bool(getattr(completed_op, "failed", False)):
        return True
    if bool(getattr(completed_op, "transfer_failed", False)):
        return True
    results = getattr(completed_op, "block_results", None)
    if expects_bitmap and results is None:
        return True
    if results is not None and (len(results) == 0 or not all(results)):
        return True
    return False


def clamp_commit_to_agreed(
    lookup: MambaLookup, committed: CommittedPrefix, agreed_blocks: int,
) -> CommittedPrefix:
    """Fit a commit to the prefix every rank agreed.

    A deep checkpoint that does not fit is dropped. The CPU checkpoint is
    kept only when it sits inside the agreed prefix. This never invents a
    checkpoint at an arbitrary shorter boundary.
    """
    agreed = int(agreed_blocks)
    if agreed < 0:
        raise ValueError("agreed prefix must be non-negative")
    full = min(int(committed.full_blocks), agreed)
    if int(committed.mamba_blocks) <= full:
        mamba = int(committed.mamba_blocks)
    elif int(lookup.cpu_mamba_blocks) <= full:
        mamba = int(lookup.cpu_mamba_blocks)
    else:
        mamba = 0
    return CommittedPrefix(full_blocks=full, mamba_blocks=mamba, reason=committed.reason)


def _stage_layer_count(model_config: Any, pp_rank: int) -> int:
    """How many original layers this PP stage's eventfd table has."""
    stage_layers = getattr(model_config, "pp_stage_num_layers", None)
    if stage_layers is not None:
        return int(stage_layers[int(pp_rank)])
    per_stage = getattr(model_config, "num_layers_per_pp_stage", None)
    pp_size = int(getattr(model_config, "pp_size", 1) or 1)
    if isinstance(per_stage, int) and per_stage > 0 and pp_size > 1:
        return int(per_stage)
    return int(getattr(model_config, "num_layers", 0) or 0)


def localize_stage_layers(
    indices: Sequence[int],
    pp_rank: int,
    num_layers: int,
    stage_counts: Optional[Sequence[int]] = None,
) -> Tuple[int, ...]:
    """Map original layer ids onto this stage's local eventfd indices.

    A stage group may store global ids. The layerwise worker and the
    consumer both index the stage from 0, so a global id past the stage
    length would never post that stage's layer token.
    """
    raw = [int(layer) for layer in indices]
    if num_layers <= 0:
        return tuple(dict.fromkeys(raw))
    if not raw or max(raw) < num_layers:
        return tuple(dict.fromkeys(layer for layer in raw if layer >= 0))
    if stage_counts is not None:
        start = sum(int(count) for count in list(stage_counts)[:int(pp_rank)])
    else:
        start = int(pp_rank) * num_layers
    local = [layer - start for layer in raw if start <= layer < start + num_layers]
    return tuple(dict.fromkeys(local))


def stage_release_layout(cache_config: Any, model_config: Any, pp_rank: int) -> Tuple[Tuple[int, ...], int]:
    """Mamba layers and layer count for one PP stage.

    Global group lists mix every stage's local indices. A stage must wait
    only on its own layers. A stage with no Mamba groups still reports its
    layer count so layerwise event tokens are posted.
    """
    mamba = getattr(cache_config, "mamba", None)
    stage_counts = getattr(model_config, "pp_stage_num_layers", None)
    num_layers = _stage_layer_count(model_config, pp_rank)
    if mamba is not None and getattr(mamba, "has_pp_stage_layout", False):
        groups = mamba.pp_stage_layer_groups(int(pp_rank))
        raw: List[int] = []
        for group in groups:
            raw.extend(int(layer) for layer in (getattr(group, "layer_indices", ()) or ()))
        if num_layers <= 0 and raw:
            num_layers = max(raw) + 1
        return localize_stage_layers(raw, pp_rank, num_layers, stage_counts), num_layers
    layers_all = mamba_layer_indices(cache_config)
    if num_layers <= 0:
        num_layers = resolved_num_layers(model_config, cache_config, layers_all)
    return localize_stage_layers(layers_all, pp_rank, num_layers, stage_counts), num_layers
