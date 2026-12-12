# SPDX-License-Identifier: Apache-2.0
"""Independent Mamba pools with the Full/SWA tier-management policy.

Each radix tier owns its own checkpoint slots. A checkpoint belongs to one
exact Full prefix; it is never rounded, clamped, or aliased to an SWA slot.

``checkpoint_policy='dense'`` publishes a snapshot at every PUT boundary.
``'sparse'`` publishes only at radix branch points and request ends, and drops
unpinned linear-continuation snapshots once a path exceeds
``max_states_per_path``.
"""
from functools import partial

import numpy as np

from flexkv.cache.mempool import Mempool
from flexkv.cache.radixtree import RadixTreeIndex
from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.common.block import SequenceMeta
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
from flexkv.common.pool import PoolId
from flexkv.common.transfer import (
    CompletionAwareCallback, DeviceType, TransferOp, TransferOpGraph,
    TransferType, add_virtual_op_for_multiple_finished_ops,
)
from flexkv.cache.mamba_pipeline import (
    MambaLookup, MambaPrefetchSession, mamba_layer_indices, pipeline_config_from,
    resolved_num_layers,
)
from flexkv.common.type import PutTokenRange

_MAMBA_CHECKPOINT_POLICIES = ("dense", "sparse")


def mamba_checkpoint_settings(config):
    """Return ``(policy, cap)`` for a cache config.

    ``cap < 0`` means unlimited. Sparse mode with an unset cap keeps one
    checkpoint per path, plus any fork or pinned snapshot the soft cap skips.
    """
    cfg = getattr(config, "mamba", None)
    policy = str(getattr(cfg, "checkpoint_policy", "dense") or "dense").strip().lower()
    if policy not in _MAMBA_CHECKPOINT_POLICIES:
        raise ValueError(
            f"mamba.checkpoint_policy must be 'dense' or 'sparse', got {policy!r}")
    raw_cap = getattr(cfg, "max_states_per_path", None)
    if raw_cap is None:
        cap = 1 if policy == "sparse" else -1
    else:
        if type(raw_cap) is not int or raw_cap == 0 or raw_cap < -1:
            raise ValueError(
                "mamba.max_states_per_path must be -1 or a positive integer")
        cap = raw_cap
    return policy, cap


def should_publish_mamba_checkpoint(
        policy, request_finished, *, end_blocks, full_hit_blocks,
        mamba_hit_blocks, boundary_children, split_boundary):
    """Whether this PUT should D2H a new checkpoint at ``end_blocks``.

    Dense mode publishes every missing boundary. Sparse mode publishes a
    request end, an existing radix fork (two or more children), or the split
    boundary this PUT lands on exactly. A leaf or a one-child node is a linear
    continuation and stays unpublished until the request ends.
    """
    if policy != "sparse":
        return True
    if request_finished is None or request_finished:
        return True
    if (end_blocks != full_hit_blocks or end_blocks <= mamba_hit_blocks
            or end_blocks <= 0):
        return False
    if split_boundary:
        return True
    return boundary_children is not None and boundary_children > 1


def _node_is_root(node):
    if node is None:
        return True
    is_root = getattr(node, "is_root", None)
    if callable(is_root):
        return bool(is_root())
    return getattr(node, "parent", None) is None


class MambaSlotPool:
    """Slot allocator with independent capacity and double-free detection."""

    def __init__(self, num_slots: int):
        if num_slots <= 0:
            raise ValueError("Mamba num_cpu_slots must be positive")
        self.num_slots = int(num_slots)
        self._pool = Mempool(self.num_slots)

    @property
    def num_free(self):
        return self._pool.num_free_blocks

    @property
    def num_used(self):
        return self.num_slots - self.num_free

    def allocate(self):
        if self.num_free == 0:
            return None
        return int(self._pool.allocate_blocks(1)[0])

    def free(self, slot):
        self._pool.recycle_blocks(np.array([slot], dtype=np.int64))

    def reset(self):
        self._pool.reset()


class MambaCacheEngineMixin:
    """Same allocator contract for Python and native radix engines."""

    def init_mamba(self, config):
        if not getattr(config, "enabled", False):
            return
        if not callable(getattr(self.index, "set_mamba", None)):
            raise NotImplementedError("Rebuild the native index with independent Mamba support")
        # for_cache_tier resolves the tier's capacity into num_cpu_slots.
        # Each engine has its own tree, so mamba_host_slot stays tier-local.
        self.mamba_pool = MambaSlotPool(config.num_cpu_slots)
        release = bool(getattr(config, "release_unreachable_full_tail", False))
        setter = getattr(self.index, "set_mamba_release_unreachable_full_tail", None)
        if release and not callable(setter):
            raise NotImplementedError(
                "Rebuild the native index to release unreachable Full tails with Mamba eviction")
        if callable(setter):
            setter(release)

    @property
    def mamba_enabled(self):
        return getattr(self, "mamba_pool", None) is not None

    def _alloc_mamba_slot(self, protected_node=None):
        if not self.mamba_enabled:
            return -1
        slot = self.mamba_pool.allocate()
        if slot is not None:
            return slot
        if protected_node is not None:
            self.lock_node(protected_node)
        try:
            self._evict_mamba_slots(1)
        finally:
            if protected_node is not None:
                self.unlock(protected_node)
        slot = self.mamba_pool.allocate()
        return -1 if slot is None else slot

    def _free_mamba_slot(self, slot):
        self.mamba_pool.free(int(slot))

    def _drain_unmounted_mamba_slots(self):
        if self.mamba_enabled:
            for slot in self.index.drain_freed_mamba_slots():
                self._free_mamba_slot(slot)

    def _evict_mamba_slots(self, count):
        if not self.mamba_enabled:
            return 0
        if isinstance(self.index, RadixTreeIndex):
            blocks, freed = self.index.evict_mamba(count)
        else:
            import torch
            output = torch.empty(0, dtype=torch.int64)
            freed = self.index.evict_mamba(output, count)
            blocks = output.numpy()
        self.mempool.recycle_blocks(blocks)
        self._drain_unmounted_mamba_slots()
        self._drain_unmounted_swa_slots()
        return freed


class _MambaPlanResources:
    """Own detached staging and pins until the entire DMA graph drains.

    Publication uses the same fresh-rematch Full transaction and deferred
    recycling as SWA. Only the sidecar mount differs: Mamba's independent read
    pin lets a completed CPU checkpoint become visible immediately, while L3
    writers continue reading it. Losing racing-writer buffers remain detached
    (not recycled) until the last consumer finishes.
    """

    def __init__(self, planner):
        from flexkv.cache.cache_engine import DeferredRelease
        self.planner = planner
        self.release = DeferredRelease()
        self.stages = []
        self.pins = []
        self.completed = {}
        self.closed = False

    def pin(self, engine, node, state=False):
        if node is None:
            return
        engine.lock_node(node)
        try:
            if state:
                node.inc_mamba_lock_ref()
        except Exception:
            engine.unlock(node)
            raise
        self.pins.append((engine, node, state))

    def stage(self, engine, sequence, start, end, blocks, slot):
        from flexkv.cache.cache_engine import DeferredCacheInsert
        stage = dict(
            engine=engine, slot=slot, mounted=False, handled=False,
            writers=set(), pending=DeferredCacheInsert(
                device_type=engine.device_type, sequence_meta=sequence,
                physical_blocks=blocks, staged_start_block=start,
                remote_start_block=start, requested_end_block=end))
        self.stages.append(stage)
        return stage

    def on_writer(self, op, completed_op=None):
        with self.planner._cache_tree_lock:
            if self.closed or op.op_id in self.completed:
                return
            results = getattr(completed_op, "block_results", None)
            failed = bool(getattr(completed_op, "failed", False))
            invalid_result = results is not None and len(results) != len(op.src_block_ids)
            if results is not None:
                failed |= invalid_result or not all(results)
            # A key-addressed get is partial-capable: no result is not a hit.
            if (op.transfer_type == TransferType.REMOTE2H
                    and op.mooncake_store_block_hashes is not None
                    and results is None):
                failed = True
            self.completed[op.op_id] = not failed
            if invalid_result:
                # The task engine also checks False bits, but all([]) is True:
                # a malformed bitmap must explicitly fail the request callback.
                raise ValueError("Mamba transfer returned an incomplete result bitmap")
            for stage in self.stages:
                writers = stage["writers"]
                if (stage["handled"] or not writers
                        or not writers.issubset(self.completed)
                        or not all(self.completed[i] for i in writers)):
                    continue
                self.publish(stage)

    def publish(self, stage):
        # Ownership of Full blocks passes to the common transaction, which
        # retains all rejected/duplicate blocks in release until graph drain.
        stage["handled"] = True
        planner, engine = self.planner, stage["engine"]
        pending = stage["pending"]
        planner._commit_deferred_insert(pending, release=self.release)
        current = engine.match(pending.sequence_meta)
        if int(current.num_matched_blocks) != pending.requested_end_block:
            return
        node = planner._matched_boundary_node(current, pending.requested_end_block)
        if node is None:
            node = engine.split_node_at_match(current)
        if node is None:
            return
        # A full-only stage (sparse continuation) has no snapshot to mount.
        # Clearing the default tombstone anchors the Full prefix so a later
        # leaf eviction does not cascade-delete it.
        if stage["slot"] is None:
            node.mamba_tombstone = False
        elif not node.has_mamba():
            engine.index.set_mamba(node, stage["slot"])
            stage["mounted"] = True
        self.pin(engine, node, state=stage["mounted"])
        if stage["mounted"]:
            planner._prune_mamba_path(engine, node)

    def callbacks(self, graph):
        return {op.op_id: CompletionAwareCallback(partial(self.on_writer, op))
                for op in graph._op_map.values()
                if op.transfer_type != TransferType.VIRTUAL}

    def finish(self):
        """Normal completion and abort both run only after in-flight DMA drains."""
        with self.planner._cache_tree_lock:
            if self.closed:
                return
            self.closed = True
            try:
                for stage in self.stages:
                    engine = stage["engine"]
                    if not stage["handled"]:
                        engine.recycle(stage["pending"].physical_blocks)
                    if stage["slot"] is not None and not stage["mounted"]:
                        engine._free_mamba_slot(stage["slot"])
                self.release.flush(self.planner._publish_pending_swa_slot)
            finally:
                for engine, node, state in reversed(self.pins):
                    if state:
                        node.dec_mamba_lock_ref()
                    engine.unlock(node)
                    engine._drain_unmounted_mamba_slots()
                self.pins.clear()


class MambaPlannerMixin:
    def _validate_mamba_config(self):
        cfg = self.cache_config
        enabled = bool(getattr(getattr(cfg, "mamba", None), "enabled", False))
        transfer = bool(getattr(cfg, "enable_mamba_transfer", False))
        if transfer and not enabled:
            raise ValueError("enable_mamba_transfer requires an enabled Mamba pool")
        if not enabled:
            return
        if not cfg.enable_cpu:
            raise NotImplementedError("Mamba checkpoints require the CPU cache")
        unsupported = ("enable_p2p_cpu", "enable_p2p_ssd",
                       "enable_kv_sharing", "enable_3rd_remote", "enable_gds")
        if any(getattr(cfg, name, False) for name in unsupported):
            raise NotImplementedError("Mamba P2P, KV sharing and GDS are not implemented")
        if transfer and getattr(cfg, "enable_swa_transfer", False):
            raise NotImplementedError("Joint SWA+Mamba transfer is not implemented")
        if (transfer and GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer
                and cfg.enable_remote
                and not getattr(cfg, "enable_mamba_layerwise_h2d_release", False)):
            raise NotImplementedError("Mamba layerwise remote restore is not implemented")

    def _require_mamba_transfer(self, strategy, swa_aware=False):
        self._validate_mamba_config()
        if swa_aware:
            raise NotImplementedError("Joint SWA+Mamba matching is not implemented")
        if (not getattr(self.cache_config, "enable_mamba_transfer", False)
                or not getattr(self.cpu_cache_engine, "mamba_enabled", False)):
            raise ValueError("Mamba-aware requests require enabled CPU Mamba transfer")
        if strategy.ignore_gpu:
            raise NotImplementedError("Mamba prefetch without GPU restore is not implemented")

    def _mamba_sequence(self, req, end=None):
        # Never min()/clamp a deeper checkpoint to a requested interior point.
        end = req.block_end_idx if end is None else end
        if req.sequence_meta.num_blocks == end:
            return req.sequence_meta
        return SequenceMeta(
            token_ids=req.sequence_meta.token_ids[:end * self.tokens_per_block],
            tokens_per_block=self.tokens_per_block,
            namespace=req.sequence_meta._namespace)

    def _mamba_tiers(self, strategy=None):
        yield DeviceType.CPU, self.cpu_cache_engine
        for device, name in ((DeviceType.SSD, "ssd"), (DeviceType.REMOTE, "remote")):
            if (getattr(self.cache_config, "enable_" + name, False)
                    and not getattr(strategy, "ignore_" + name, False)):
                engine = self.cache_engines.get(device)
                if engine is not None and getattr(engine, "mamba_enabled", False):
                    yield device, engine

    def _mamba_is_mooncake(self, device):
        return (device == DeviceType.REMOTE
                and getattr(self, "use_mooncake_store_backend", False))

    @staticmethod
    def _mamba_mask(token_count, lo, hi, compact):
        if compact:
            return PutTokenRange(lo, hi, token_count)
        mask = np.zeros(token_count, dtype=np.bool_)
        mask[lo:hi] = True
        return mask

    def _mamba_empty(self, token_count, compact=False, get=False):
        if get and compact:
            return None, 0, None, {}, -1
        return (TransferOpGraph.create_empty_graph(),
                self._mamba_mask(token_count, 0, 0, compact), lambda: None, {}, -1)

    def _mamba_reserve(self, resources, engine, sequence, start, end, client,
                       protected=None, with_state=True):
        slot = None
        if with_state:
            slot = engine._alloc_mamba_slot(protected)
            if slot < 0:
                return None
        blocks = np.empty(0, dtype=np.int64)
        try:
            if end > start:
                kwargs = dict(num_required_blocks=end - start,
                              protected_node=protected, strict=False)
                blocks = (self._take_cpu_blocks(client, **kwargs)
                          if engine.device_type == DeviceType.CPU
                          else engine.take(**kwargs))
                if len(blocks) != end - start:
                    engine.recycle(blocks)
                    if slot is not None:
                        engine._free_mamba_slot(slot)
                    return None
            return resources.stage(engine, sequence, start, end, blocks, slot)
        except Exception:
            engine.recycle(blocks)
            if slot is not None:
                engine._free_mamba_slot(slot)
            raise

    @staticmethod
    def _mamba_full_op(graph, transfer_type, src, dst, client, hashes=None,
                       layer_id=0, layer_granularity=-1):
        op = TransferOp(
            graph_id=graph.graph_id, transfer_type=transfer_type,
            src_block_ids=np.asarray(src, dtype=np.int64),
            dst_block_ids=np.asarray(dst, dtype=np.int64),
            dp_client_id=client, mooncake_store_block_hashes=hashes,
            layer_id=layer_id, layer_granularity=layer_granularity)
        graph.add_transfer_op(op)
        return op.op_id

    def _mamba_release_layout(self):
        layers = mamba_layer_indices(self.cache_config)
        num_layers = resolved_num_layers(
            getattr(self, "model_config", None), self.cache_config, layers)
        return num_layers, layers

    def _tag_mamba_release(self, op, pool, num_layers, layers):
        op.h2d_release_pool = pool
        op.release_num_layers = int(num_layers)
        op.release_layers = tuple(layers) if pool == "state" else tuple(range(num_layers))

    def _mamba_ssd_read_spans(self):
        """Same gate as ``CacheEngine._disk2h_layer_spans``.

        Opaque and multi-group CPU/SSD layouts ignore a layer span and would
        reread the whole block once per layer. Those stay one read.
        """
        if not getattr(GLOBAL_CONFIG_FROM_ENV, "enable_layerwise_transfer", False):
            return [(0, -1)]
        model = getattr(self, "model_config", None)
        groups = getattr(model, "layer_groups", None)
        num_layers = int(getattr(model, "num_layers", 0) or 0)
        if groups:
            identity = (
                len(groups) == 1
                and int(getattr(groups[0], "compress_ratio", 1) or 1) == 1
                and list(getattr(groups[0], "layer_indices", []) or []) == list(range(num_layers))
            )
            if not identity:
                return [(0, -1)]
        gran = int(getattr(self.cache_config, "layer_granularity", -1) or -1)
        if gran <= 0:
            try:
                gran = int(getattr(GLOBAL_CONFIG_FROM_ENV, "layer_granularity", -1) or -1)
            except (TypeError, ValueError):
                gran = -1
        if gran <= 0 or num_layers <= 0:
            return [(0, -1)]
        spans = []
        start = 0
        while start < num_layers:
            count = min(gran, num_layers - start)
            spans.append((start, count))
            start += count
        return spans

    def _stage_mamba_full_reads(self, graph, transfer, src, dst, client, hashes, pipe, device):
        """One Full read, or one read per layer when SSD can slice it.

        Remote objects stay one read: a layer slice would re-fetch the block.
        The layerwise merge still expands H2D from ``release_num_layers``.
        """
        num_layers, layers = self._mamba_release_layout()
        spans = self._mamba_ssd_read_spans() if device == DeviceType.SSD else [(0, -1)]
        split = (
            pipe.layerwise_h2d_release
            and device == DeviceType.SSD
            and hashes is None
            and any(gran > 0 for _start, gran in spans)
        )
        if not split:
            op_id = self._mamba_full_op(
                graph, transfer, src, dst, client, hashes=hashes)
            if pipe.layerwise_h2d_release and num_layers > 0:
                self._tag_mamba_release(graph._op_map[op_id], "full", num_layers, layers)
            return [op_id]
        op_ids = []
        for start, gran in spans:
            op_id = self._mamba_full_op(
                graph, transfer, src, dst, client,
                layer_id=start, layer_granularity=gran)
            self._tag_mamba_release(graph._op_map[op_id], "full", num_layers, layers)
            op_ids.append(op_id)
        return op_ids

    def lookup_mamba(self, req, strategy=None):
        """Match a checkpoint without reserving slots or building a transfer.

        This is the LOOKUP half of the split. ``get`` still builds the
        restore graph; call this when the request is only queued.
        """
        if strategy is None:
            from flexkv.cache.cache_engine import CacheStrategy
            strategy = CacheStrategy()
        self._require_mamba_transfer(strategy, False)
        sequence = self._mamba_sequence(req)
        cpu_match = self.cpu_cache_engine.match(sequence)
        cpu_full = int(cpu_match.num_matched_blocks)
        cpu_mamba = int(cpu_match.mamba_hit_blocks)
        source = None
        for device, engine in self._mamba_tiers(strategy):
            match = engine.match(sequence)
            end = int(match.mamba_hit_blocks)
            full = int(match.num_matched_blocks)
            if end <= req.block_start_idx:
                continue
            if end > req.block_end_idx or end > full:
                raise RuntimeError("Invalid Mamba checkpoint boundary from cache index")
            if not self._mamba_is_mooncake(device) and getattr(match, "last_mamba_node", None) is None:
                continue
            if source is None or end > source[0]:
                source = (end, full, device)
        if source is None:
            return MambaLookup("miss", cpu_full, 0, cpu_full, cpu_mamba)
        end, full, device = source
        name = {DeviceType.CPU: "cpu", DeviceType.SSD: "ssd", DeviceType.REMOTE: "remote"}[device]
        return MambaLookup(name, full, end, cpu_full, cpu_mamba)

    @staticmethod
    def _mamba_depend(graph, successors, predecessors):
        for successor in successors:
            for predecessor in predecessors:
                if successor is not None and predecessor is not None:
                    graph.add_dependency(successor, predecessor)

    def plan_mamba_host_prefetch(self, req, dp_client_id=0, strategy=None, clock=None):
        """Reserve a host slot and build L3 reads only. No H2D.

        LOOKUP stays ``lookup_mamba``. This is the prefetch half. Aborting
        the session returns the reservation; keeping it hands the bytes to
        ``_get_mamba_from_session``.
        """
        import time
        from flexkv.cache.mamba_pipeline import should_prefetch

        clock = time.monotonic if clock is None else clock
        pipe = pipeline_config_from(self.cache_config)
        pipe.validate()
        lookup = self.lookup_mamba(req, strategy)
        tokens = max(0, lookup.mamba_blocks - int(req.block_start_idx)) * self.tokens_per_block
        session = MambaPrefetchSession.start(pipe, lookup, tokens, clock=clock)
        if not should_prefetch(lookup, self.tokens_per_block, pipe.min_load_tokens):
            if lookup.cpu_mamba_blocks > 0:
                session.note_full_prefix(lookup.cpu_full_blocks)
                session.note_state_ready()
            return TransferOpGraph.create_empty_graph(), session

        resources = _MambaPlanResources(self)
        graph = TransferOpGraph()
        sidecar = SWAOpConstructor(self, pool_id=PoolId.MAMBA)
        sequence = self._mamba_sequence(req, lookup.mamba_blocks)
        device = {"ssd": DeviceType.SSD, "remote": DeviceType.REMOTE}[lookup.device]
        engine = self.cache_engines[device]
        match = engine.match(sequence)
        end = lookup.mamba_blocks
        node = getattr(match, "last_mamba_node", None)
        mooncake = self._mamba_is_mooncake(device)
        try:
            if not mooncake:
                resources.pin(engine, node, state=True)
            stage = self._mamba_reserve(
                resources, self.cpu_cache_engine, sequence, 0, end, dp_client_id)
            if stage is None:
                resources.finish()
                return TransferOpGraph.create_empty_graph(), session
            blocks, slot = stage["pending"].physical_blocks, stage["slot"]
            transfer = TransferType.DISK2H if device == DeviceType.SSD else TransferType.REMOTE2H
            full_ids = self._stage_mamba_full_reads(
                graph, transfer, match.physical_blocks[:end], blocks, dp_client_id,
                sequence.block_hashes[:end] if mooncake else None, pipe, device)
            remote_slot = np.array([0 if mooncake else node.mamba_host_slot], dtype=np.int64)
            before = set(graph._op_map)
            state_id = sidecar.build_get_chain(
                graph, np.array([-1], dtype=np.int64), np.array([slot], dtype=np.int64),
                ssd_slot_ids=remote_slot if device == DeviceType.SSD else None,
                remote_slot_ids=remote_slot if device == DeviceType.REMOTE else None,
                dp_client_id=dp_client_id,
                mooncake_tail_hashes=list(sequence.block_hashes[end - 1:end]) if mooncake else None)
            # Drop the H2D the sidecar always appends. Prefetch stops on the host.
            h2d = graph._op_map.pop(state_id)
            graph._gpu_transfer_op_id = [
                op_id for op_id in graph._gpu_transfer_op_id if op_id != state_id]
            graph._ready_ops.discard(state_id)
            for pred in list(h2d.predecessors):
                graph._op_map[pred].successors.discard(state_id)
            for op_id, op in graph._op_map.items():
                if not op.predecessors:
                    graph._ready_ops.add(op_id)
            state_read = next(op_id for op_id in graph._op_map if op_id not in before)
            if pipe.layerwise_h2d_release:
                num_layers, layers = self._mamba_release_layout()
                if num_layers > 0 and state_read in graph._op_map:
                    self._tag_mamba_release(graph._op_map[state_read], "state", num_layers, layers)
            stage["writers"] = set(full_ids) | {state_read}

            def cleanup(free_blocks, free_slot):
                del free_blocks, free_slot
                # Request cancellation drops every buffer. A kept snapshot
                # stays allocated for the following restore.
                if session.keeps_snapshot() and not session.drop_all:
                    resources.stages.clear()
                resources.finish()

            session.bind_reservation(
                blocks, 0, slot, cleanup, host_full_blocks=blocks)
            from flexkv.cache.mamba_pipeline import staging_op_failed
            from flexkv.common.transfer import CompletionAwareCallback

            def _watch(op_id, kind):
                op = graph._op_map[op_id]
                expects = op.mooncake_store_block_hashes is not None

                def _cb(completed_op=None, op_id=op_id, kind=kind, expects=expects):
                    failed = staging_op_failed(completed_op, expects_bitmap=expects)
                    if not failed and kind == "state":
                        session.note_state_ready()
                    elif not failed and kind == "full":
                        results = getattr(completed_op, "block_results", None)
                        if results is None:
                            session.note_full_prefix(end)
                        else:
                            ready = 0
                            for bit in results:
                                if not bit:
                                    break
                                ready += 1
                            session.note_full_prefix(ready)
                    elif failed and kind == "state":
                        session.note_failure(state=True)
                    session.note_read_finished(op_id)

                return CompletionAwareCallback(_cb)

            for op_id in full_ids:
                session.op_callbacks[op_id] = _watch(op_id, "full")
            session.op_callbacks[state_read] = _watch(state_read, "state")
        except Exception:
            resources.finish()
            raise
        session._resources = resources
        return graph, session

    def _get_mamba_from_session(self, req, token_count, dp_client_id, count_only,
                                strategy, session):
        """Rebuild a GET from a prefetch commit.

        A kept snapshot is copied from the host buffer with no second L3
        read. Anything else retreats to the CPU checkpoint and frees the
        staging buffer, including a partial snapshot.
        """
        from dataclasses import replace
        from flexkv.cache.cache_engine import CacheStrategy

        committed = session.commit()
        self._mamba_prefetch_applying = True
        saved = self._mamba_prefetch_session
        self._mamba_prefetch_session = None
        try:
            if session.keeps_snapshot(committed) and session.host_full_blocks:
                session.release_uncommitted(committed)
                return self._restore_mamba_from_host(
                    req, token_count, dp_client_id, count_only, session, committed)
            session.release_uncommitted(committed)
            if committed.mamba_blocks <= req.block_start_idx:
                return self._mamba_empty(token_count, count_only, get=True)
            count = committed.mamba_blocks - req.block_start_idx
            if len(req.gpu_block_ids) < count:
                raise ValueError("Insufficient Full GPU mappings for Mamba restore")
            narrowed = replace(
                req,
                block_end_idx=committed.mamba_blocks,
                gpu_block_ids=np.asarray(req.gpu_block_ids[:count], dtype=np.int64),
            )
            narrowed_strategy = replace(
                strategy or CacheStrategy(), ignore_ssd=True, ignore_remote=True)
            return self._get_mamba(
                narrowed, token_count, dp_client_id, count_only, narrowed_strategy)
        finally:
            self._mamba_prefetch_applying = False
            self._mamba_prefetch_session = saved

    def _restore_mamba_from_host(self, req, token_count, dp_client_id, count_only,
                                 session, committed):
        from flexkv.cache.cache_engine import TransferPlanHandle

        end = committed.mamba_blocks
        count = end - req.block_start_idx
        if count <= 0 or len(req.gpu_block_ids) < count:
            session.release_uncommitted(committed)
            return self._mamba_empty(token_count, count_only, get=True)
        blocks = np.asarray(session.host_full_blocks, dtype=np.int64)
        slot = session.reservation_slot
        graph = TransferOpGraph()
        sidecar = SWAOpConstructor(self, pool_id=PoolId.MAMBA)
        full_id = self._mamba_full_op(
            graph, TransferType.H2D, blocks[req.block_start_idx:end],
            req.gpu_block_ids[:count], dp_client_id)
        state_id = sidecar.build_get_chain(
            graph, np.array([-1], dtype=np.int64),
            np.array([slot], dtype=np.int64), dp_client_id=dp_client_id)
        graph, end_id = add_virtual_op_for_multiple_finished_ops(
            graph, [full_id, state_id], dp_client_id)

        def _release():
            # Staging bytes were not published into the radix. Return them
            # after the H2D plan is finished or cancelled.
            if session.reservation_slot is not None:
                self.cpu_cache_engine._free_mamba_slot(session.reservation_slot)
                session.reservation_slot = None
            if len(session.reservation_blocks):
                self.cpu_cache_engine.recycle(
                    np.asarray(session.reservation_blocks, dtype=np.int64))
                session.reservation_blocks = ()
            session._released = True

        handle = TransferPlanHandle(_release, _release)
        mask = self._mamba_mask(
            token_count, req.block_start_idx * self.tokens_per_block,
            end * self.tokens_per_block, count_only)
        return graph, mask, handle, {}, end_id

    def _get_mamba(self, req, token_count, dp_client_id, count_only=False,
                    strategy=None):
        from flexkv.cache.cache_engine import TransferPlanHandle
        pipe = pipeline_config_from(getattr(self, "cache_config", None))
        session = getattr(self, "_mamba_prefetch_session", None)
        if (session is not None and pipe.lookup_prefetch_split
                and not getattr(self, "_mamba_prefetch_applying", False)):
            return self._get_mamba_from_session(
                req, token_count, dp_client_id, count_only, strategy, session)
        if (count_only and pipe.lookup_prefetch_split
                and not getattr(self, "_mamba_prefetch_applying", False)):
            from flexkv.cache.mamba_pipeline import should_prefetch
            lookup = self.lookup_mamba(req, strategy)
            if should_prefetch(lookup, self.tokens_per_block, pipe.min_load_tokens):
                graph, prefetch = self.plan_mamba_host_prefetch(
                    req, dp_client_id, strategy)
                graph.mamba_prefetch_session = prefetch
                end = lookup.mamba_blocks
                mask = self._mamba_mask(
                    token_count, req.block_start_idx * self.tokens_per_block,
                    end * self.tokens_per_block, count_only)
                # The host graph must not complete the GET. Launch swaps in
                # the restore after the policy commits a prefix.
                return graph, mask, (lambda: None), dict(prefetch.op_callbacks), -1
        sequence = self._mamba_sequence(req)
        source = None
        for device, engine in self._mamba_tiers(strategy):
            match = engine.match(sequence)
            end = int(match.mamba_hit_blocks)
            if end <= req.block_start_idx:
                continue
            if end > req.block_end_idx or end > int(match.num_matched_blocks):
                raise RuntimeError("Invalid Mamba checkpoint boundary from cache index")
            mooncake = self._mamba_is_mooncake(device)
            node = getattr(match, "last_mamba_node", None)
            if not mooncake and node is None:
                continue
            # Iteration order supplies CPU preference on equal-depth hits.
            if source is None or end > source[3]:
                source = (device, engine, match, end, node, mooncake)
        if source is None:
            return self._mamba_empty(token_count, count_only, get=True)
        device, engine, match, end, node, mooncake = source
        count = end - req.block_start_idx
        if len(req.gpu_block_ids) < count:
            raise ValueError("Insufficient Full GPU mappings for Mamba restore")
        sequence = self._mamba_sequence(req, end)
        resources = _MambaPlanResources(self)
        graph = TransferOpGraph()
        sidecar = SWAOpConstructor(self, pool_id=PoolId.MAMBA)
        try:
            if not mooncake:
                resources.pin(engine, node, state=True)
            if device == DeviceType.CPU:
                blocks, slot = match.physical_blocks[:end], node.mamba_host_slot
                reads = []
                full_read_ids = []
                state_read = None
                state_id = sidecar.build_get_chain(
                    graph, np.array([-1], dtype=np.int64),
                    np.array([slot], dtype=np.int64), dp_client_id=dp_client_id)
            else:
                stage = self._mamba_reserve(
                    resources, self.cpu_cache_engine, sequence, 0, end, dp_client_id)
                if stage is None:
                    resources.finish()
                    return self._mamba_empty(token_count, count_only, get=True)
                blocks, slot = stage["pending"].physical_blocks, stage["slot"]
                transfer = (TransferType.DISK2H if device == DeviceType.SSD
                            else TransferType.REMOTE2H)
                pipe = pipeline_config_from(self.cache_config)
                full_read_ids = self._stage_mamba_full_reads(
                    graph, transfer, match.physical_blocks[:end], blocks, dp_client_id,
                    sequence.block_hashes[:end] if mooncake else None, pipe, device)
                remote_slot = np.array([0 if mooncake else node.mamba_host_slot], dtype=np.int64)
                before = set(graph._op_map)
                state_id = sidecar.build_get_chain(
                    graph, np.array([-1], dtype=np.int64),
                    np.array([slot], dtype=np.int64),
                    ssd_slot_ids=remote_slot if device == DeviceType.SSD else None,
                    remote_slot_ids=remote_slot if device == DeviceType.REMOTE else None,
                    dp_client_id=dp_client_id,
                    mooncake_tail_hashes=list(sequence.block_hashes[end - 1:end]) if mooncake else None)
                state_read = next(i for i in graph._op_map
                                  if i not in before and i != state_id)
                if pipe.layerwise_h2d_release:
                    num_layers, layers = self._mamba_release_layout()
                    if num_layers > 0:
                        self._tag_mamba_release(
                            graph._op_map[state_read], "state", num_layers, layers)
                reads = [*full_read_ids, state_read]
                stage["writers"] = set(reads)
            full_id = self._mamba_full_op(
                graph, TransferType.H2D, blocks[req.block_start_idx:end],
                req.gpu_block_ids[:count], dp_client_id)
            pipe = pipeline_config_from(self.cache_config)
            if pipe.active:
                pipe.validate()
            # Historical GET: neither GPU lane starts before both staging reads.
            # The pipeline knobs let each lane start from its own producer.
            # A partial snapshot is still not a checkpoint; the state lane is
            # one atomic read.
            if not reads or not pipe.active:
                self._mamba_depend(graph, [full_id, state_id], reads)
            else:
                self._mamba_depend(graph, [full_id], full_read_ids)
                self._mamba_depend(graph, [state_id], [state_read])
            graph, end_id = add_virtual_op_for_multiple_finished_ops(
                graph, [full_id, state_id], dp_client_id)
            callbacks = resources.callbacks(graph)
        except Exception:
            resources.finish()
            raise
        handle = TransferPlanHandle(resources.finish, resources.finish)
        mask = self._mamba_mask(token_count,
                                req.block_start_idx * self.tokens_per_block,
                                end * self.tokens_per_block, count_only)
        return graph, mask, handle, callbacks, end_id

    def _mamba_publish_decision(self, end, match, request_finished):
        policy, _cap = mamba_checkpoint_settings(self.cache_config)
        full_hit = int(match.num_matched_blocks)
        mamba_hit = int(getattr(match, "mamba_hit_blocks", 0) or 0)
        boundary = self._matched_boundary_node(match, end)
        last = getattr(match, "last_node", None)
        matched_len = int(getattr(match, "last_node_matched_length", 0) or 0)
        node_size = int(last.size()) if last is not None else 0
        split_boundary = (
            boundary is None and last is not None and not _node_is_root(last)
            and end == full_hit and 0 < matched_len < node_size)
        children = None if boundary is None else int(boundary.num_children())
        return should_publish_mamba_checkpoint(
            policy, request_finished, end_blocks=end, full_hit_blocks=full_hit,
            mamba_hit_blocks=mamba_hit, boundary_children=children,
            split_boundary=split_boundary)

    def _prune_mamba_path(self, engine, node):
        _policy, cap = mamba_checkpoint_settings(self.cache_config)
        if cap < 1 or node is None:
            return 0
        prune = getattr(engine.index, "prune_mamba_path", None)
        if not callable(prune):
            raise NotImplementedError(
                "Rebuild the native index for Mamba per-path checkpoint caps")
        freed = int(prune(node, cap))
        engine._drain_unmounted_mamba_slots()
        return freed

    def _put_mamba_tier_full(self, graph, resources, device, engine, sequence, end,
                             blocks, dp_client_id, cpu_writers, l3_writers):
        """Write missing Full blocks on a cold tier and skip the state snapshot."""
        target = engine.match(sequence)
        target_start = int(target.num_matched_blocks)
        if target_start >= end:
            return
        mooncake = self._mamba_is_mooncake(device)
        tier_stage = None
        if mooncake:
            target_blocks = np.arange(target_start, end, dtype=np.int64)
        else:
            protected = target.last_node if target_start > 0 else None
            resources.pin(engine, protected)
            tier_stage = self._mamba_reserve(
                resources, engine, sequence, target_start, end,
                dp_client_id, protected, with_state=False)
            if tier_stage is None:
                return
            target_blocks = tier_stage["pending"].physical_blocks
        if len(target_blocks) == 0:
            return
        transfer = (TransferType.H2DISK if device == DeviceType.SSD
                    else TransferType.H2REMOTE)
        writer = self._mamba_full_op(
            graph, transfer, blocks[target_start:end], target_blocks, dp_client_id,
            hashes=sequence.block_hashes[target_start:end] if mooncake else None)
        self._mamba_depend(graph, [writer], cpu_writers)
        if tier_stage is not None:
            tier_stage["writers"] = set(list(cpu_writers) + [writer])
        l3_writers.append(writer)

    def _put_mamba(self, req, token_count, dp_client_id, compact_result=False,
                    strategy=None, request_finished=None):
        from flexkv.cache.cache_engine import TransferPlanHandle
        sequence, end = self._mamba_sequence(req), req.block_end_idx
        if end == 0:
            return self._mamba_empty(token_count, compact_result)
        cpu = self.cpu_cache_engine
        match = cpu.match(sequence)
        start = int(match.num_matched_blocks)
        # Missing masked-out Full blocks cannot be invented from a GPU mapping.
        if start < req.block_start_idx:
            return self._mamba_empty(token_count, compact_result)
        offset = start - req.block_start_idx
        if len(req.gpu_block_ids) < offset + end - start:
            raise ValueError("Insufficient Full GPU mappings for Mamba store")
        boundary = self._matched_boundary_node(match, end)
        cached_state = boundary is not None and boundary.has_mamba()
        publish_state = cached_state or self._mamba_publish_decision(
            end, match, request_finished)
        resources = _MambaPlanResources(self)
        graph = TransferOpGraph()
        sidecar = SWAOpConstructor(self, pool_id=PoolId.MAMBA)
        cpu_writers, l3_writers = [], []
        try:
            pinned = match.last_node if start > 0 else None
            resources.pin(cpu, pinned, state=cached_state)
            if cached_state:
                blocks, slot = match.physical_blocks[:end], boundary.mamba_host_slot
                self._prune_mamba_path(cpu, boundary)
            elif publish_state:
                stage = self._mamba_reserve(
                    resources, cpu, sequence, start, end, dp_client_id, pinned)
                if stage is None:
                    resources.finish()
                    return self._mamba_empty(token_count, compact_result)
                new_blocks, slot = stage["pending"].physical_blocks, stage["slot"]
                blocks = np.concatenate((match.physical_blocks[:start], new_blocks))
                if len(new_blocks):
                    cpu_writers.append(self._mamba_full_op(
                        graph, TransferType.D2H,
                        req.gpu_block_ids[offset:offset + end - start],
                        new_blocks, dp_client_id))
                state_id = sidecar.build_put_chain(
                    graph, np.array([-1], dtype=np.int64),
                    np.array([slot], dtype=np.int64), dp_client_id=dp_client_id)
                cpu_writers.append(state_id)
                stage["writers"] = set(cpu_writers)
            else:
                # Linear continuation: keep the Full prefix, skip the snapshot.
                # A CPU hit still walks cold tiers so a missed SSD/remote prefix
                # can be backfilled from the blocks already on CPU.
                slot = None
                if end == start:
                    blocks = match.physical_blocks[:end]
                else:
                    stage = self._mamba_reserve(
                        resources, cpu, sequence, start, end, dp_client_id, pinned,
                        with_state=False)
                    if stage is None:
                        resources.finish()
                        return self._mamba_empty(token_count, compact_result)
                    new_blocks = stage["pending"].physical_blocks
                    blocks = np.concatenate((match.physical_blocks[:start], new_blocks))
                    if len(new_blocks):
                        cpu_writers.append(self._mamba_full_op(
                            graph, TransferType.D2H,
                            req.gpu_block_ids[offset:offset + end - start],
                            new_blocks, dp_client_id))
                    stage["writers"] = set(cpu_writers)

            for device, engine in self._mamba_tiers(strategy):
                if device == DeviceType.CPU:
                    continue
                if slot is None:
                    self._put_mamba_tier_full(
                        graph, resources, device, engine, sequence, end, blocks,
                        dp_client_id, cpu_writers, l3_writers)
                    continue
                target = engine.match(sequence)
                target_start = int(target.num_matched_blocks)
                mooncake = self._mamba_is_mooncake(device)
                if mooncake:
                    if int(target.mamba_hit_blocks) == end:
                        continue
                    # A key-addressed tier has neither a local pool nor a tree.
                    target_blocks = np.arange(target_start, end, dtype=np.int64)
                    target_slot, tier_stage = 0, None
                else:
                    target_node = self._matched_boundary_node(target, end)
                    if target_node is not None and target_node.has_mamba():
                        continue
                    protected = target.last_node if target_start > 0 else None
                    resources.pin(engine, protected)
                    tier_stage = self._mamba_reserve(
                        resources, engine, sequence, target_start, end,
                        dp_client_id, protected)
                    if tier_stage is None:
                        continue
                    target_blocks = tier_stage["pending"].physical_blocks
                    target_slot = tier_stage["slot"]
                transfer = (TransferType.H2DISK if device == DeviceType.SSD
                            else TransferType.H2REMOTE)
                writers = []
                if len(target_blocks):
                    writers.append(self._mamba_full_op(
                        graph, transfer, blocks[target_start:end], target_blocks,
                        dp_client_id,
                        hashes=sequence.block_hashes[target_start:end] if mooncake else None))
                state_id = sidecar.build_swa_op(
                    graph, transfer, np.array([slot], dtype=np.int64),
                    np.array([target_slot], dtype=np.int64), dp_client_id=dp_client_id,
                    mooncake_tail_hashes=list(sequence.block_hashes[end - 1:end]) if mooncake else None)
                # Order the Mooncake checkpoint after the Full writer. A
                # partial Full result may still run its successors; the joint
                # remote probe independently verifies the complete Full prefix.
                if mooncake:
                    self._mamba_depend(graph, [state_id], writers)
                writers.append(state_id)
                self._mamba_depend(graph, writers, cpu_writers)
                if tier_stage is not None:
                    tier_stage["writers"] = set(cpu_writers + writers)
                l3_writers.extend(writers)
            if graph.num_ops == 0:
                resources.finish()
                return self._mamba_empty(token_count, compact_result)
            # As with SWA, CPU completion releases the user's GPU source early;
            # resources.finish is the separate, entire-DAG lifetime barrier.
            graph, end_id = add_virtual_op_for_multiple_finished_ops(
                graph, cpu_writers or l3_writers, dp_client_id)
            callbacks = resources.callbacks(graph)
        except Exception:
            resources.finish()
            raise
        handle = TransferPlanHandle(resources.finish, resources.finish)
        mask = self._mamba_mask(token_count, start * self.tokens_per_block,
                                end * self.tokens_per_block, compact_result)
        return graph, mask, handle, callbacks, end_id
