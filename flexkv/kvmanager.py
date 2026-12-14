# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import subprocess
from concurrent.futures import Future
from threading import Lock
from typing import Optional, Tuple, List, Dict, Union, Iterable, Sequence
import time

import numpy as np
import torch

from flexkv import c_ext
from flexkv.server.client import KVDPClient
from flexkv.server.server import KVServer, DPClient
from flexkv.kvtask import KVTaskEngine, KVResponse
from flexkv.prefetch.types import PrefetchCapabilities, PrefetchHandle, PrefetchOptions, PrefetchSnapshot
from flexkv.common.block import PreparedPrefix
from flexkv.common.config import ModelConfig, CacheConfig, GLOBAL_CONFIG_FROM_ENV, MooncakeTransferEngineConfig
from flexkv.integration.dynamo.collector import KVEventCollector
from flexkv.common.debug import eviction_log_aggregator, flexkv_logger
from flexkv.cache.redis_meta import RedisMeta


class KVManager:
    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 dp_client_id: int = 0,
                 server_recv_port: str = "",
                 gpu_register_port: str = "",
                 event_collector: Optional[KVEventCollector] = None,
                 local_dp_client_id: Optional[int] = None):
        # Use the curated ``__str__`` summaries. Dataclass repr includes
        # credential-bearing fields such as ``redis_password``.
        flexkv_logger.info(
            "[FlexKV-CONFIG] operation=config act=load status=success "
            "component=kv_manager commit=%s model_config=%s cache_config=%s",
            getattr(c_ext, "__git_commit__", "unknown"),
            model_config,
            cache_config,
        )
        self.model_config = model_config
        self.cache_config = cache_config

        if server_recv_port != "":
            self.server_recv_port = server_recv_port
        else:
            self.server_recv_port = GLOBAL_CONFIG_FROM_ENV.server_recv_port
        if gpu_register_port != "":
            self.gpu_register_port = gpu_register_port
        else:
            self.gpu_register_port = self.server_recv_port + "_gpu_register"

        self.enable_radixshmem = GLOBAL_CONFIG_FROM_ENV.enable_radixshmem
        if self.enable_radixshmem and cache_config.enable_remote:
            raise ValueError(
                "radix_shmem and enable_remote (3rd-party remote storage) "
                "cannot be enabled at the same time"
            )
        if self.enable_radixshmem and cache_config.enable_ssd:
            raise ValueError(
                "radix_shmem backs the CPU tier only (index + SlotStore + peer "
                "pull); set ssd_cache_gb=0 / enable_ssd=False"
            )
        if self.enable_radixshmem and (cache_config.enable_p2p_cpu
                                     or cache_config.enable_p2p_ssd):
            raise ValueError(
                "radix_shmem does its own peer reuse; set enable_p2p_cpu=False "
                "and enable_p2p_ssd=False (cross-node reuse follows the "
                "radix-server's cluster flags)"
            )
        flexkv_logger.info(
            f"[KVManager] IPC ports: server_recv_port={self.server_recv_port}, "
            f"gpu_register_port={self.gpu_register_port}"

        )

        if self.enable_radixshmem:
            from flexkv.server.shm_radix_bootstrap import cpu_sizing_notice
            level, text = cpu_sizing_notice(cache_config, GLOBAL_CONFIG_FROM_ENV.radixshmem_server_name)
            getattr(flexkv_logger, level)(f"[KVManager] {text}")

        # Multi-instance mode also requires server_client_mode
        self.server_client_mode = (model_config.dp_size > 1 or
                                   model_config.instance_num > 1 or
                                   GLOBAL_CONFIG_FROM_ENV.server_client_mode)
        self.server_launch_mode = GLOBAL_CONFIG_FROM_ENV.server_launch_mode
        if self.server_launch_mode not in ("embedded", "external"):
            raise ValueError(
                "FLEXKV_SERVER_LAUNCH_MODE must be embedded or external, "
                f"got {self.server_launch_mode!r}"
            )
        if self.server_launch_mode == "external" and not self.server_client_mode:
            raise ValueError(
                "FLEXKV_SERVER_LAUNCH_MODE=external requires server-client mode"
            )

        self.dp_client_id = dp_client_id
        self.local_dp_client_id = (
            dp_client_id if local_dp_client_id is None else local_dp_client_id
        )

        flexkv_logger.info(
            f"[KVManager] instance_num={model_config.instance_num}, dp_size={model_config.dp_size}, "
            f"dp_client_id={self.dp_client_id}, "
            f"local_dp_client_id={self.local_dp_client_id}, "
            f"server_client_mode={self.server_client_mode}, "
            f"server_launch_mode={self.server_launch_mode}, "
            f"enable_radixshmem={self.enable_radixshmem}"
        )

        self.redis_meta_client = None
        self.enable_mps = GLOBAL_CONFIG_FROM_ENV.enable_mps
        self.owns_mps = self.enable_mps and self.server_launch_mode != "external"
        self.kv_task_engine = None
        self.server_handle = None

        if self.enable_radixshmem:
            from flexkv.server.shm_radix_bootstrap import adopt_radix_server
            adopt_radix_server(model_config, self.cache_config, label="KVManager")

        if self.server_client_mode:
            if self.server_launch_mode == "embedded" and self.local_dp_client_id == 0:
                self.server_handle = KVServer.create_server(model_config=model_config,
                                                            cache_config=cache_config,
                                                            gpu_register_port=self.gpu_register_port,
                                                            server_recv_port=self.server_recv_port,
                                                            inherit_env=False)

            else:
                self.server_handle = None
            self.dp_client = KVDPClient(
                self.server_recv_port,
                model_config=model_config,
                dp_client_id=dp_client_id,
                swa_enabled=bool(cache_config.swa is not None and cache_config.swa.enabled),
                mamba_enabled=bool(getattr(cache_config, "mamba", None)
                                   and cache_config.mamba.enabled),
            )
        else:
            # In non-server_client_mode, create RedisMeta here and pass to KVTaskEngine
            if self.cache_config.enable_kv_sharing:
                flexkv_logger.info(f"[kv manager] initializing RedisMeta and connection to "
                                   f"{self.cache_config.redis_host}:{self.cache_config.redis_port}")
                self.redis_meta_client = RedisMeta(
                    self.cache_config.redis_host,
                    self.cache_config.redis_port,
                    self.cache_config.redis_password,
                    self.cache_config.local_ip,
                    node_ttl_seconds=self.cache_config.node_ttl_seconds,
                )
                self.redis_meta_client.init_meta()
                # update distributed_node_id
                self.cache_config.distributed_node_id = self.redis_meta_client.get_node_id()

            self.server_handle = None
            self.kv_task_engine = KVTaskEngine(
                model_config,
                self.cache_config,
                self.gpu_register_port,
                redis_meta=self.redis_meta_client,
                event_collector=event_collector,
            )

    def start(self) -> None:
        if self.owns_mps:
            # try to start MPS
            subprocess.run(['nvidia-cuda-mps-control', '-d'], check=False)
            flexkv_logger.debug("MPS started")

        if not self.server_client_mode:
            self.kv_task_engine.start()
        else:
            # send the start request to the server
            self.dp_client.start_server_and_register()

    def is_ready(self) -> bool:
        if self.server_client_mode:
            return self.dp_client.is_ready()
        else:
            return self.kv_task_engine.is_ready()

    def configure_forward_pause(self) -> None:
        self._forward_pause_owner = None
        if os.getenv("SGLANG_FLEXKV_PAUSE_ON_FORWARD", "1") == "0":
            return
        if self.server_client_mode:
            try:
                supported = self.dp_client.control("forward_pause_capabilities")
            except Exception as exc:
                flexkv_logger.warning("[FlexKV] server forward hints unavailable: %s", exc)
                return
            if supported is True:
                from flexkv.server.forward_pause import ForwardPauseClient
                owner = ForwardPauseClient(self.dp_client.server_recv_port, self.dp_client_id)
                self.dp_client._forward_pause_owner = owner
                self._forward_pause_owner = owner
        else:
            runtime = getattr(self.kv_task_engine, "_runtime", None)
            if runtime is not None and hasattr(runtime, "pause"):
                self._forward_pause_owner = runtime

    @property
    def forward_pause_owner(self):
        return getattr(self, "_forward_pause_owner", None)

    def shutdown(self) -> None:
        flexkv_logger.info("[FLEXKV] KVManager.shutdown begin.")
        eviction_log_aggregator.flush()
        if self.server_client_mode:
            if self.server_launch_mode == "external":
                self.dp_client.unregister()
            else:
                self.dp_client.shutdown()
                # Wait for the server process to exit after sending shutdown request
                if self.server_handle is not None:
                    self.server_handle.shutdown()
                    self.server_handle = None
        else:
            if self.kv_task_engine is not None:
                self.kv_task_engine.shutdown()

        if self.owns_mps:
            flexkv_logger.info(
                "MPS is enabled. To stop MPS daemon manually, run: "
                "'echo quit | nvidia-cuda-mps-control'"
            )
        flexkv_logger.info("[FLEXKV] KVManager.shutdown done.")

    def get_async(self,
                  token_ids: Union[torch.Tensor, np.ndarray],
                  slot_mapping: Union[torch.Tensor, np.ndarray],
                  token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
                  namespace: Optional[List[str]] = None,
                  ) -> int:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if isinstance(slot_mapping, torch.Tensor):
            slot_mapping = slot_mapping.numpy()
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.numpy()
        if self.server_client_mode:
            task_id = self.dp_client.get_async(token_ids,
                                               slot_mapping,
                                               token_mask,
                                               namespace=namespace)
        else:
            task_id, _ = self.kv_task_engine.get_async(
                token_ids=token_ids,
                slot_mapping=slot_mapping,
                token_mask=token_mask,
                dp_client_id=self.dp_client_id,
                namespace=namespace,
            )
        return task_id

    def _prime_lookup_hashes(self, prepared_prefix, token_ids, namespace):
        if prepared_prefix is None or not hasattr(prepared_prefix, "sequence"):
            return
        runtime = None if self.server_client_mode else getattr(self.kv_task_engine, "_runtime", None)
        if self.server_client_mode or (runtime is not None and not runtime.is_owner and not runtime.can_run_inline()):
            page = prepared_prefix.tokens_per_block
            if prepared_prefix.covers(token_ids, page, namespace):
                prepared_prefix.sequence().gen_hashes()

    def get_match(self,
                  token_ids: Union[torch.Tensor, np.ndarray],
                  token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
                  cpu_only: bool = False,
                  namespace: Optional[List[str]] = None,
                  swa_aware: bool = False,
                  prepared_prefix=None,
                  count_only: bool = False,
                  mamba_aware: bool = False,
                  pp_stage_restore: bool = False,
                  ) -> Tuple[int, np.ndarray]:
        """Match a prefix and build the load graph; return (task_id, mask).

        ``swa_aware=True`` clamps the Full-KV transfer to the reusable SWA window
        (from the same single match); the SWA window is the trailing block of the
        returned mask, which the caller reads directly. ``swa_aware=False``
        (default) is the plain path.
        """
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.numpy()
        self._prime_lookup_hashes(prepared_prefix, token_ids, namespace)
        if self.server_client_mode:
            task_id, mask = self.dp_client.get_match(
                token_ids, token_mask, cpu_only=cpu_only, namespace=namespace,
                swa_aware=swa_aware,
                **({"mamba_aware": True} if mamba_aware else {}),
                **({"count_only": True} if count_only else {}),
                **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
            )
        else:
            task_id, mask = self.kv_task_engine.get_match(
                token_ids=token_ids,
                token_mask=token_mask,
                cpu_only=cpu_only,
                dp_client_id=self.dp_client_id,
                namespace=namespace,
                swa_aware=swa_aware,
                pp_stage_restore=pp_stage_restore,
                **({"mamba_aware": True} if mamba_aware else {}),
                **({"count_only": True} if count_only else {}),
                **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
            )
        return task_id, mask

    def get_match_with_prefetch(self, token_ids, handle, token_mask=None, namespace=None,
                               swa_aware=False, prepared_prefix=None, count_only=False,
                               pp_stage_restore=False):
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.numpy()
        self._prime_lookup_hashes(prepared_prefix, token_ids, namespace)
        if self.server_client_mode:
            return self.dp_client.get_match_with_prefetch_async(
                token_ids, handle, token_mask=token_mask, namespace=namespace, swa_aware=swa_aware,
                **({"count_only": True} if count_only else {}),
                **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
            ).result(timeout=30)
        return self.kv_task_engine.get_match_with_prefetch(
            token_ids=token_ids, handle=handle, token_mask=token_mask, namespace=namespace,
            swa_aware=swa_aware, dp_client_id=self.dp_client_id,
            pp_stage_restore=pp_stage_restore,
            **({"count_only": True} if count_only else {}),
                **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
        )

    def get_match_async(self,
                        token_ids: Union[torch.Tensor, np.ndarray],
                        token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
                        cpu_only: bool = False,
                        namespace: Optional[List[str]] = None,
                  swa_aware: bool = False, prepared_prefix=None, count_only=False,
                  mamba_aware: bool = False, pp_stage_restore: bool = False) -> Future:
        """Reserve an ordinary held GET on the existing state owner.

        Inputs must remain immutable until completion. Consume the eventual
        result even after abandoning the lookup: positive hits own resources
        until launch or cancellation, just like ``get_match``.
        """
        try:
            if isinstance(token_ids, torch.Tensor):
                token_ids = token_ids.numpy()
            if isinstance(token_mask, torch.Tensor):
                token_mask = token_mask.numpy()
            self._prime_lookup_hashes(prepared_prefix, token_ids, namespace)
            if self.server_client_mode:
                return self.dp_client.get_match_async(
                    token_ids, token_mask, cpu_only=cpu_only,
                    namespace=namespace, swa_aware=swa_aware,
                    **({"mamba_aware": True} if mamba_aware else {}),
                    **({"count_only": True} if count_only else {}),
                    **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
                )
            engine = self.kv_task_engine
            kwargs = dict(
                token_ids=token_ids, token_mask=token_mask, cpu_only=cpu_only,
                namespace=namespace, swa_aware=swa_aware,
                dp_client_id=self.dp_client_id,
                pp_stage_restore=pp_stage_restore,
            )
            if mamba_aware:
                kwargs["mamba_aware"] = True
            if prepared_prefix is not None:
                kwargs["prepared_prefix"] = prepared_prefix
            if count_only:
                kwargs["count_only"] = True
            runtime = getattr(engine, "_runtime", None)
            if runtime is not None:
                return runtime.submit(engine.get_match, **kwargs)
            # Legacy native mode retains scheduler-thread tree ownership.
            result = engine.get_match(**kwargs)
        except Exception as exc:
            future = Future()
            future.set_exception(exc)
            return future
        future = Future()
        future.set_result(result)
        return future

    def put_async(self,
                  token_ids: Union[torch.Tensor, np.ndarray],
                  slot_mapping: Union[torch.Tensor, np.ndarray],
                  token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
                  namespace: Optional[List[str]] = None,
                  ) -> int:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if isinstance(slot_mapping, torch.Tensor):
            slot_mapping = slot_mapping.numpy()
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.numpy()
        if self.server_client_mode:
            task_id = self.dp_client.put_async(token_ids, slot_mapping, token_mask,
                                               namespace=namespace)
        else:
            task_id, _ = self.kv_task_engine.put_async(
                token_ids=token_ids,
                slot_mapping=slot_mapping,
                token_mask=token_mask,
                dp_client_id=self.dp_client_id,
                namespace=namespace,
            )
        return task_id

    def put_match(self,
                  token_ids: Union[torch.Tensor, np.ndarray],
                  token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
                  namespace: Optional[List[str]] = None,
                  compact_result: bool = False,
                  mamba_aware: bool = False,
                  mamba_request_finished: Optional[bool] = None,
                  ) -> Tuple[int, np.ndarray]:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.numpy()
        page = getattr(getattr(self, "cache_config", None), "tokens_per_block", None)
        lookup = {"compact_result": True} if compact_result else {}
        if mamba_aware:
            lookup["mamba_aware"] = True
        if mamba_request_finished is not None:
            lookup["mamba_request_finished"] = bool(mamba_request_finished)
        if os.getenv("FLEXKV_PREHASH_PUT", "1") != "0" and type(page) is int and page > 0:
            from flexkv.common.block import prepare_put_requests
            request = prepare_put_requests([dict(token_ids=token_ids, namespace=namespace)], page)[0]
            token_ids = request["token_ids"]
            lookup["prepared_prefix"] = request["prepared_prefix"]
        if self.server_client_mode:
            task_id, mask = self.dp_client.put_match(token_ids, token_mask, namespace=namespace, **lookup)
        else:
            task_id, mask = self.kv_task_engine.put_match(
                token_ids=token_ids, token_mask=token_mask,
                dp_client_id=self.dp_client_id, namespace=namespace, **lookup,
            )
        return task_id, mask

    def put_match_batch(self, requests: Sequence[dict], *, validate_slots=None):
        """Match ordered PUT metadata in one IPC/runtime command."""
        return self._put_match_batch(requests, asynchronous=False, validate_slots=validate_slots)

    def put_match_batch_async(self, requests: Sequence[dict], *, validate_slots=None) -> Future:
        """Reserve on the existing owner, never a new tree-mutating thread."""
        return self._put_match_batch(requests, asynchronous=True, validate_slots=validate_slots)

    def _put_match_batch(self, requests: Sequence[dict], *, asynchronous: bool, validate_slots=None):
        prepared = [
            dict(
                request,
                token_ids=(
                    request["token_ids"].numpy()
                    if isinstance(request["token_ids"], torch.Tensor)
                    else request["token_ids"]
                ),
            )
            for request in requests
        ]
        page = getattr(getattr(self, "cache_config", None), "tokens_per_block", None)
        prehash = os.getenv("FLEXKV_PREHASH_PUT", "1") != "0" and type(page) is int and page > 0
        if self.server_client_mode:
            if prehash:
                future = self.dp_client.put_match_batch_async(
                    prepared, tokens_per_block=page, validate_slots=validate_slots)
                return future if asynchronous else future.result()
            if validate_slots is not None:
                validate_slots()
            if asynchronous:
                return self.dp_client.put_match_batch_async(prepared)
            return self.dp_client.put_match_batch(prepared)
        if prehash:
            from flexkv.common.block import prepare_put_requests
            prepared = prepare_put_requests(prepared, page, validate_slots)
        elif validate_slots is not None:
            validate_slots()
        engine = self.kv_task_engine
        if not asynchronous:
            return engine.put_match_batch(prepared, dp_client_id=self.dp_client_id)
        runtime = getattr(engine, "_runtime", None)
        if runtime is not None:
            return runtime.submit(
                engine.put_match_batch, prepared, dp_client_id=self.dp_client_id,
            )
        # Legacy native mode has no background tree owner. Preserve its
        # scheduler-thread ownership rather than introducing a competing one.
        future = Future()
        try:
            future.set_result(engine.put_match_batch(prepared, dp_client_id=self.dp_client_id))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def prefetch_async(self,
                       token_ids: np.ndarray,
                       namespace: Optional[List[str]] = None,
                       swa_aware: bool = False) -> int:
        """Launch prefetch; return the task_id.

        The prefetch is fire-and-forget at launch time. Callers poll progress
        via ``try_wait``/``wait`` — the returned ``KVResponse.return_mask`` is
        rewritten to the CPU-tree state at graph completion (post-commit), so
        ``sum(return_mask)`` is the authoritative usable-token count.

        ``swa_aware=True`` plans a joint Full+SWA REMOTE2H so the SWA snapshot
        lands on the local CPU SWA pool alongside the Full-KV prefix. The tree
        keeps the invariant "SWA present ⇒ Full ready up to this node" —
        partial Full or SWA failure frees the SWA slot; only the Full prefix
        (if any) stays on the tree.
        """
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if self.server_client_mode:
            task_id = self.dp_client.prefetch_async(
                token_ids, namespace=namespace, swa_aware=swa_aware)
        else:
            task_id = self.kv_task_engine.prefetch_async(
                token_ids,
                dp_client_id=self.dp_client_id,
                namespace=namespace,
                swa_aware=swa_aware,
            )
        return task_id

    def prefetch_control_async(self, action: str, **payload):
        """Submit to the existing state owner; never move tree work to IPC threads."""
        if "query_context" in payload:
            raise ValueError("query_context is internal")
        if self.server_client_mode:
            return self.dp_client.control_async(action, **payload)
        engine = self.kv_task_engine
        runtime = engine._runtime
        if runtime is None:
            raise RuntimeError("asynchronous prefetch control requires a server or task runtime")
        if action in ("start", "start_report"):
            payload.setdefault("dp_client_id", self.dp_client_id)
            start = engine.start_prefetch if action == "start" else engine.start_prefetch_report
            from flexkv.prefetch.types import PrefetchAdmissionResult, PrefetchSessionCapacityExhausted

            try:
                submit = (runtime.submit_background_with_setup
                          if os.getenv("FLEXKV_PREFETCH_BACKGROUND_ADMISSION", "1") != "0"
                          else runtime.submit_with_setup)
                return submit(
                    start, setup=lambda: engine.begin_prefetch_query(**payload),
                    cleanup=engine.cancel_unadopted_prefetch_query, **payload,
                )
            except PrefetchSessionCapacityExhausted:
                if action != "start_report":
                    raise
                receipt = Future()
                receipt.set_result(PrefetchAdmissionResult("capacity_rejected"))
                return receipt
        if action == "progress":
            return runtime.submit(engine.progress_prefetch, **payload)
        if action == "release":
            return runtime.submit(engine.release_prefetch, **payload)
        if action == "drained":
            return runtime.submit(lambda: engine._prefetch.drained)
        raise ValueError(f"unknown native prefetch action: {action}")

    @property
    def supports_queued_cpu_prefix_probe(self):
        if not self.server_client_mode:
            return self.kv_task_engine.supports_queued_cpu_prefix_probe
        lock = self.__dict__.setdefault("_cpu_probe_capability_lock", Lock())
        with lock:
            if "_cpu_probe_supported" not in self.__dict__:
                try:
                    caps = self.dp_client.control("cpu_prefix_probe_capabilities")
                    supported = (isinstance(caps, dict) and caps.get("protocol_version") == 1
                                 and caps.get("supported") is True)
                except (RuntimeError, TimeoutError):
                    supported = False
                self._cpu_probe_supported = supported
            return self._cpu_probe_supported

    @staticmethod
    def _validate_cpu_probe_result(result, lengths):
        if not isinstance(result, (list, tuple)) or len(result) != 2:
            raise RuntimeError("malformed CPU probe response")
        hits, errors = result
        if (not isinstance(hits, (list, tuple)) or not isinstance(errors, (list, tuple))
                or len(hits) != len(lengths) or len(errors) != len(lengths)):
            raise RuntimeError("CPU probe result count mismatch")
        for hit, error, (length, page_size) in zip(hits, errors, lengths):
            if error is not None:
                if not isinstance(error, str):
                    raise RuntimeError("malformed CPU probe error")
            elif (isinstance(hit, bool) or not isinstance(hit, int)
                  or not 0 <= hit <= length or hit % page_size):
                raise RuntimeError("CPU probe hit outside requested range")
        return list(hits), list(errors)

    def submit_cpu_prefix_probe(self, prefixes, *, swa_aware=False):
        from queue import Full
        prefixes = tuple(prefixes)
        if len(prefixes) > 1024:
            raise ValueError("CPU probe batch exceeds limit")
        if not prefixes:
            future = Future()
            future.set_result(([], []))
            return future
        if not self.supports_queued_cpu_prefix_probe:
            return None
        if not self.server_client_mode:
            return self.kv_task_engine.submit_cpu_prefix_probe(prefixes, swa_aware=swa_aware)
        try:
            submitted = self.dp_client.probe_control_async(
                "_prepared_cpu_prefix_probe", prefixes=prefixes, swa_aware=swa_aware,
            )
        except Full:
            return None
        target = Future()
        target.set_running_or_notify_cancel()
        lengths = [(len(prefix.tokens) if hasattr(prefix, "tokens") else prefix.length,
                    prefix.tokens_per_block) for prefix in prefixes]

        def completed(future):
            try:
                target.set_result(self._validate_cpu_probe_result(future.result(), lengths))
            except Exception as exc:
                target.set_exception(exc)

        submitted.add_done_callback(completed)
        return target

    def peek_cpu_prefix_batch(self, specs):
        specs = tuple(specs)
        if not specs:
            return [], []
        if self.server_client_mode:
            if not self.supports_queued_cpu_prefix_probe:
                raise NotImplementedError("server CPU prefix probes unavailable")
            result = self.dp_client.probe_control_async("cpu_prefix_probe", specs=specs).result(timeout=30)
            lengths = [((spec.block_end - spec.block_start) * spec.tokens_per_block,
                        spec.tokens_per_block) for spec in specs]
            return self._validate_cpu_probe_result(result, lengths)
        return self.kv_task_engine.peek_cpu_prefix_batch(specs)

    def prefetch_capabilities(self) -> PrefetchCapabilities:
        if self.server_client_mode:
            return self.dp_client.control("capabilities")
        return self.kv_task_engine.prefetch_capabilities()

    def start_prefetch(
        self, token_ids: Union[np.ndarray, torch.Tensor], options: Optional[PrefetchOptions] = None,
        namespace: Optional[List[str]] = None,
    ) -> PrefetchHandle:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if self.server_client_mode:
            return self.dp_client.control(
                "start", token_ids=token_ids, options=options, namespace=namespace)
        return self.kv_task_engine.start_prefetch(token_ids, options, namespace)

    def progress_prefetch(
        self, handles: Sequence[PrefetchHandle], demand_handles: Sequence[PrefetchHandle] = (),
        include_storage_metrics: bool = False,
    ) -> Union[Dict[PrefetchHandle, PrefetchSnapshot], Tuple[Dict[PrefetchHandle, PrefetchSnapshot], Dict]]:
        kwargs = {"include_storage_metrics": True} if include_storage_metrics else {}
        if self.server_client_mode:
            return self.dp_client.control("progress", handles=handles, demand_handles=demand_handles, **kwargs)
        return self.kv_task_engine.progress_prefetch(handles, demand_handles, **kwargs)

    def poll_prefetch(
        self, handles: Sequence[PrefetchHandle]
    ) -> Dict[PrefetchHandle, PrefetchSnapshot]:
        return self.progress_prefetch(handles)

    def notify_prefetch_demand(
        self, handles: Sequence[PrefetchHandle]
    ) -> Dict[PrefetchHandle, PrefetchSnapshot]:
        return self.progress_prefetch(handles, demand_handles=handles)

    def stop_prefetch(self, handle: PrefetchHandle, reason: str = "request_abort") -> PrefetchSnapshot:
        if self.server_client_mode:
            return self.dp_client.control("stop", handle=handle, reason=reason)
        return self.kv_task_engine.stop_prefetch(handle, reason)

    def release_prefetch(self, handle: PrefetchHandle) -> None:
        if self.server_client_mode:
            return self.dp_client.control("release", handle=handle)
        return self.kv_task_engine.release_prefetch(handle)

    def wait_prefetch(self, handle: PrefetchHandle, timeout_s: float = 20.0) -> PrefetchSnapshot:
        deadline = time.monotonic() + max(0, timeout_s)
        while True:
            snapshot = self.poll_prefetch([handle])[handle]
            if snapshot.terminal:
                return snapshot
            if time.monotonic() >= deadline:
                raise TimeoutError("prefetch wait timed out; session remains active")
            time.sleep(min(0.002, max(0, deadline - time.monotonic())))

    def launch(self,
               task_ids: Union[int, List[int]],
               slot_mappings: Union[np.ndarray, List[np.ndarray], torch.Tensor, List[torch.Tensor]],
               swa_slot_mappings: Optional[
                   Union[np.ndarray, List[Optional[np.ndarray]], torch.Tensor, List[Optional[torch.Tensor]]]
               ] = None,
               as_batch: bool = False,
               layerwise_transfer: bool = False,
               counter_id: int = 0,
               confirm_launch: bool = False,
               mamba_slot_mappings=None) -> List[int]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        if not isinstance(slot_mappings, List):
            slot_mappings = [slot_mappings]
        if isinstance(slot_mappings[0], torch.Tensor):
            slot_mappings = [slot_mapping.numpy() for slot_mapping in slot_mappings]
        # SWA GPU slot_mappings (optional): the connector supplies these only when
        # it registered an SWA GPU pool and the request has an SWA reuse window.
        if swa_slot_mappings is not None and not isinstance(swa_slot_mappings, List):
            swa_slot_mappings = [swa_slot_mappings]
        if isinstance(swa_slot_mappings, List):
            swa_slot_mappings = [
                sm.numpy() if isinstance(sm, torch.Tensor) else sm
                for sm in swa_slot_mappings
            ]
        if mamba_slot_mappings is not None:
            if not isinstance(mamba_slot_mappings, list):
                mamba_slot_mappings = [mamba_slot_mappings]
            mamba_slot_mappings = [
                sm.numpy() if isinstance(sm, torch.Tensor) else sm
                for sm in mamba_slot_mappings
            ]
        if self.server_client_mode:
            return self.dp_client.launch_tasks(
                task_ids=task_ids,
                slot_mappings=slot_mappings,
                swa_slot_mappings=swa_slot_mappings,
                **({"mamba_slot_mappings": mamba_slot_mappings}
                   if mamba_slot_mappings is not None else {}),
                as_batch=as_batch,
                layerwise_transfer=layerwise_transfer,
                counter_id=counter_id,
                confirm_launch=confirm_launch,
            )
        else:
            return self.kv_task_engine.launch_tasks(
                task_ids,
                slot_mappings,
                swa_slot_mappings=swa_slot_mappings,
                **({"mamba_slot_mappings": mamba_slot_mappings}
                   if mamba_slot_mappings is not None else {}),
                as_batch=as_batch,
                layerwise_transfer=layerwise_transfer,
                counter_id=counter_id,
            )

    def launch_async(
        self,
        task_ids: Union[int, List[int]],
        slot_mappings: Union[np.ndarray, List[np.ndarray], torch.Tensor, List[torch.Tensor]],
        swa_slot_mappings: Optional[
            Union[np.ndarray, List[Optional[np.ndarray]], torch.Tensor, List[Optional[torch.Tensor]]]
        ] = None,
        layerwise_transfer: bool = False,
        counter_id: int = 0,
        mamba_slot_mappings=None,
    ) -> Future[List[int]]:
        """Enqueue launch on the existing owner, including from its callbacks.

        Completion confirms native launch acceptance, not transfer completion.
        Keep mappings immutable until completion and retain transfer ownership
        until the returned task IDs finish. Tasks remain independent, preserving
        their reservation IDs even on partial launch failure. Legacy native mode
        without a runtime executes synchronously and returns a completed Future.
        """
        try:
            if isinstance(task_ids, int):
                task_ids = [task_ids]
            if not isinstance(slot_mappings, list):
                slot_mappings = [slot_mappings]
            slot_mappings = [
                sm.numpy() if isinstance(sm, torch.Tensor) else sm
                for sm in slot_mappings
            ]
            if swa_slot_mappings is not None:
                if not isinstance(swa_slot_mappings, list):
                    swa_slot_mappings = [swa_slot_mappings]
                swa_slot_mappings = [
                    sm.numpy() if isinstance(sm, torch.Tensor) else sm
                    for sm in swa_slot_mappings
                ]
            kwargs = dict(
                task_ids=task_ids,
                slot_mappings=slot_mappings,
                swa_slot_mappings=swa_slot_mappings,
                layerwise_transfer=layerwise_transfer,
                counter_id=counter_id,
            )
            if mamba_slot_mappings is not None:
                if not isinstance(mamba_slot_mappings, list):
                    mamba_slot_mappings = [mamba_slot_mappings]
                kwargs["mamba_slot_mappings"] = [
                    sm.numpy() if isinstance(sm, torch.Tensor) else sm
                    for sm in mamba_slot_mappings
                ]
            if self.server_client_mode:
                return self.dp_client.launch_tasks_async(**kwargs)
            engine = self.kv_task_engine
            runtime = getattr(engine, "_runtime", None)
            if runtime is not None:
                return runtime.submit(engine.launch_tasks, as_batch=False, **kwargs)
            result = engine.launch_tasks(as_batch=False, **kwargs)
        except Exception as exc:
            future = Future()
            future.set_exception(exc)
            return future
        future = Future()
        future.set_result(result)
        return future

    def cancel(self, task_ids: Union[int, List[int]]) -> None:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        if self.server_client_mode:
            self.dp_client.cancel_tasks(task_ids)
        else:
            self.kv_task_engine.cancel_tasks(task_ids)

    def cancel_async(self, task_ids: Union[int, List[int]]) -> Future:
        """Enqueue held-task cleanup, including from an owner Future callback.

        Completion acknowledges cancellation; failed cleanup remains an error
        and must not be treated as permission to release source ownership.
        """
        try:
            if isinstance(task_ids, int):
                task_ids = [task_ids]
            if self.server_client_mode:
                return self.dp_client.cancel_async(task_ids)
            engine = self.kv_task_engine
            runtime = getattr(engine, "_runtime", None)
            if runtime is not None:
                return runtime.submit(engine.cancel_tasks, task_ids)
            engine.cancel_tasks(task_ids)
        except Exception as exc:
            future = Future()
            future.set_exception(exc)
            return future
        future = Future()
        future.set_result(None)
        return future

    def wait(self,
             task_ids: Union[int, List[int]],
             timeout: float = 20.0,
             completely: bool = False) -> Dict[int, KVResponse]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        if self.server_client_mode:
            return self.dp_client.wait(task_ids, timeout, completely)
        else:
            return self.kv_task_engine.wait(task_ids, timeout, completely)

    def try_wait(self, task_ids: Union[int, List[int]]) -> Dict[int, KVResponse]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        if self.server_client_mode:
            return self.dp_client.try_wait(task_ids)
        else:
            return self.kv_task_engine.try_wait(task_ids)

    # Only for testing
    def _clear_cpu_cache(self) -> None:
        if self.server_client_mode:
            flexkv_logger.error("clear_cache is not supported in server client mode")
            return
        else:
            self.kv_task_engine._clear_cpu_cache()

    def reset(self) -> None:
        """Invalidate the cache across all tiers (CPU + SSD + remote): drop the
        radix tree and free the mempool.

        Call after a weight update so KV computed against stale weights is not
        reused. Works in both in-process and server-client mode. Cheap and
        idempotent (resetting an already-empty tree/mempool is a no-op).
        """
        if self.server_client_mode:
            restore_forward_pause = self.forward_pause_owner is not None
            self.dp_client.reset()
            self._forward_pause_owner = None
            if restore_forward_pause:
                self.configure_forward_pause()
        else:
            self.kv_task_engine.reset_cache()
