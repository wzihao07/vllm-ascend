# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the HiSparse preempt hook.

``RecomputeScheduler`` calls ``update_state_before_preempt`` before a
decode-side preemption and preempts locally only when the hook returns True.
The hook grants that exactly when the request already owns published host
pages: they re-match by hash on re-admission, so only the tail is recomputed.
Every other shape (worker role, unbound coordinator, no host pool, unseen
request, empty prefix, nothing computed) must keep the fallback that sends
the request back to P.
"""

from types import SimpleNamespace

import pytest

from vllm_ascend.hisparse.connector import HiSparseConnector

_HOST_POOL = object()


def _connector(state=None, host_manager=_HOST_POOL, scheduler=True):
    connector = object.__new__(HiSparseConnector)
    request_states = {}
    if state is not None:
        request_states["r1"] = state
    coordinator = SimpleNamespace(host_manager=host_manager, request_states=request_states)
    connector.connector_scheduler = SimpleNamespace(coordinator=coordinator) if scheduler else None
    return connector


def _state(pages):
    return SimpleNamespace(ready_prefix_pages=pages)


def _request():
    return SimpleNamespace(request_id="r1")


@pytest.mark.parametrize("pages", [1, 3])
def test_local_preempt_when_pages_published(pages):
    assert _connector(_state(pages)).update_state_before_preempt(_request(), [7, 8], 4096) is True


@pytest.mark.parametrize(
    "connector",
    [
        # Zero published pages: nothing would re-match on re-admission.
        _connector(_state(0)),
        # Request unknown to the coordinator.
        _connector(None),
        # No host pool bound.
        _connector(_state(3), host_manager=None),
        # Worker role: the scheduler half does not exist.
        _connector(_state(3), scheduler=False),
    ],
)
def test_falls_back_to_p(connector):
    assert connector.update_state_before_preempt(_request(), [7, 8], 4096) is False


@pytest.mark.parametrize("num_computed_tokens", [0, -1])
def test_requires_computed_tokens(num_computed_tokens):
    assert _connector(_state(3)).update_state_before_preempt(_request(), [7], num_computed_tokens) is False
