# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Select the Ascend worker while reusing the Core HiSparse scheduler."""

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector

from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker
from vllm_ascend.utils import vllm_version_is


def _has_pending_restore(coordinator, state) -> bool:
    if vllm_version_is("0.35.0"):
        return any(coordinator.pending_spills[i].restore for i in state.pending_pages.values())
    return any(coordinator.pending_transfers[i].is_restore for i in state.in_flight_transfers.values())


class HiSparseConnector(CoreHiSparseConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        self.connector_scheduler = None
        self.connector_worker = AscendHiSparseConnectorWorker(vllm_config, kv_cache_config)

    def update_state_before_preempt(self, request, block_ids, num_computed_tokens) -> bool:
        """Preempt locally when the request owns durable host pages.

        Published pages re-match by hash when the request is re-admitted, so
        only the tail beyond them is recomputed. Without them the request
        still goes back to P for a full recomputation.
        """
        scheduler = self.connector_scheduler
        coordinator = scheduler.coordinator if scheduler is not None else None
        if coordinator is None or coordinator.host_manager is None or num_computed_tokens <= 0:
            return False
        state = coordinator.request_states.get(request.request_id)
        return state is not None and state.ready_prefix_pages > 0

    _restoring: set[str] | None = None

    def enable_async_restore(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.async_restore = True
        else:
            self._restoring = set()

    def filter_restoring_requests(self, connector_output, metadata) -> None:
        waiting = self._restoring
        if waiting is None or not (waiting or connector_output.finished_recving):
            return
        if not connector_output.finished_recving and not (
            metadata and (metadata.completed_transfer_counts or metadata.enqueued_transfer_counts)
        ):
            return
        assert self.connector_scheduler is not None
        coordinator = self.connector_scheduler.coordinator
        waiting.update(connector_output.finished_recving or ())
        ready = set()
        for request_id in waiting:
            state = coordinator.request_states.get(request_id)
            # Ordinary spills do not block decode.
            if state is None or not _has_pending_restore(coordinator, state):
                ready.add(request_id)
        waiting.difference_update(ready)
        connector_output.finished_recving = ready or None
