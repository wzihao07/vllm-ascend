# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the node-wide host-pool commit gate (2026-12-17 postmortem).

The DP coordinator releases every engine's worker in the same second, so
single-TP engines used to race their 32 GiB HYBM commits into one window
(HalMemCreate ret:6). The gate makes leaders queue behind a node-wide flock;
followers must stay lock-free because they rendezvous with their leader via
broadcasts and would deadlock behind a foreign engine's leader.
"""

import threading
import time

import pytest

from vllm_ascend.hisparse import host_pool


def test_gate_passes_follower_through_without_lock_file(tmp_path, monkeypatch):
    monkeypatch.setattr(host_pool.tempfile, "gettempdir", lambda: str(tmp_path))
    with host_pool._node_pool_commit_gate(leader=False):
        pass
    assert list(tmp_path.iterdir()) == []


def test_gate_serializes_two_leaders(tmp_path, monkeypatch):
    monkeypatch.setattr(host_pool.tempfile, "gettempdir", lambda: str(tmp_path))
    order: list[str] = []
    holder_ready = threading.Event()
    release_holder = threading.Event()
    second_in = threading.Event()

    def first() -> None:
        with host_pool._node_pool_commit_gate(leader=True):
            order.append("first-in")
            holder_ready.set()
            assert release_holder.wait(timeout=5)
            order.append("first-out")

    def second() -> None:
        with host_pool._node_pool_commit_gate(leader=True):
            order.append("second-in")
            second_in.set()

    t1 = threading.Thread(target=first)
    t1.start()
    assert holder_ready.wait(timeout=5)
    t2 = threading.Thread(target=second)
    t2.start()
    time.sleep(0.3)
    # The second leader is still queued behind the holder.
    assert not second_in.is_set()
    release_holder.set()
    t1.join(timeout=5)
    assert second_in.wait(timeout=5)
    t2.join(timeout=5)
    assert order == ["first-in", "first-out", "second-in"]


def test_gate_releases_on_exception(tmp_path, monkeypatch):
    monkeypatch.setattr(host_pool.tempfile, "gettempdir", lambda: str(tmp_path))
    with pytest.raises(RuntimeError), host_pool._node_pool_commit_gate(leader=True):
        raise RuntimeError("boom")
    # The flock died with the scope: the next leader acquires immediately.
    with host_pool._node_pool_commit_gate(leader=True):
        pass
