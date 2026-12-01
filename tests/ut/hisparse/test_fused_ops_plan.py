# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for AscendHiSparseFusedOps plan_for_batch.

The fused LIM consumes ``request_state`` with the old fused-op readiness
protocol: -2 when the kernel's per-request history cannot be extended, -1 when
it can, -3 when the row needs no bookkeeping. These tests pin the content-based
readiness checks (first use, hot mapping fingerprint, sequence monotonicity)
and the stale hot-table row masking, on CPU, without the fused kernels.
"""

from types import SimpleNamespace

import torch

from vllm_ascend.hisparse.fused_ops import AscendHiSparseFusedOps

BLOCK = 128


def _make_ops(max_num_reqs=8, max_rows=64, max_union_rows=16):
    return AscendHiSparseFusedOps(
        device=torch.device("cpu"),
        max_num_reqs=max_num_reqs,
        max_rows=max_rows,
        max_union_rows=max_union_rows,
        mode="mock",
    )


def _make_handles(max_num_reqs=8, resident_pages=8, hot_width=6, region_stride=4):
    """A single-handle fake index group: the cache is its own leader.

    ``hot_block_table`` rows are pre-filled with plausible stale slot ids to
    mimic what the block-table gather leaves behind for requests without a
    live hot region; ``block_table`` rows start at the resident null block.
    """
    device_global_indices = torch.full((max_num_reqs, region_stride), -1, dtype=torch.int32)
    runtime = SimpleNamespace(
        _swap_step=0,
        max_swap_rows=64,
        request_state_indices=torch.full((max_num_reqs,), -1, dtype=torch.int32),
        is_group_leader=True,
        index_group=SimpleNamespace(device_global_indices=device_global_indices),
        hot_block_table=torch.arange(100, 100 + max_num_reqs * hot_width, dtype=torch.int32).view(
            max_num_reqs, hot_width
        ),
    )
    cache = SimpleNamespace(
        dummy_batch=False,
        draft_layer=False,
        block_table=torch.zeros(max_num_reqs, resident_pages, dtype=torch.int32),
        source_block_table=torch.zeros(max_num_reqs, 16, dtype=torch.int32),
        runtime=runtime,
    )
    return cache, cache


def _make_metadata(query_lens, seq_lens, block_size=BLOCK):
    num_decodes = len(query_lens)
    query_start_loc = torch.zeros(num_decodes + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.cumsum(torch.tensor(query_lens, dtype=torch.int32), 0)
    num_tokens = int(query_start_loc[-1])
    req_id_per_token = torch.repeat_interleave(
        torch.arange(num_decodes, dtype=torch.int32),
        torch.tensor(query_lens, dtype=torch.int32),
    )
    return SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decode_tokens=num_tokens,
        num_decodes=num_decodes,
        num_prefills=0,
        num_reqs=num_decodes,
        block_size=block_size,
        req_id_per_token=req_id_per_token,
        query_start_loc=query_start_loc,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        uses_pcp_sharded_layout=False,
        pcp_has_global_prefill=False,
    )


def test_first_call_rebuilds_and_masks_stale_hot_row():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert plan is not None
    assert plan.request_state[0] == -2
    # No live hot mapping: the stale gather row is masked to "no hot slot"
    # and the token count is zero.
    assert torch.all(plan.hot_table[0] == -1)
    assert plan.num_cache_tokens[0] == 0
    # Masking must be out-of-place: the shared input table keeps its ids.
    assert int(cache.runtime.hot_block_table[0, 0]) == 100


def test_steady_state_is_incremental_without_hot():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [257]))
    assert plan.request_state[0] == -1


def test_sequence_rewind_rebuilds():
    # A recycled state row (new, shorter request) or a preempted request
    # rewinds the sequence: the kernel history belongs to the old request.
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops.plan_for_batch(cache, leader, _make_metadata([1], [2000]))
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [100]))
    assert plan.request_state[0] == -2


def test_hot_mapping_change_rebuilds_then_settles():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [257])).request_state[0] == -1
    # The resolver / LIM fills the state row's hot slots (region admitted).
    dg = cache.runtime.index_group.device_global_indices
    dg[0, :2] = torch.tensor([7, 9], dtype=torch.int32)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [258]))
    assert plan.request_state[0] == -2
    # A live mapping keeps the gathered row: the whole hot row is valid.
    assert int(plan.hot_table[0, 0]) == 100
    assert plan.num_cache_tokens[0] == plan.hot_table.shape[1] * BLOCK
    # The next step sees the same fingerprint: incremental again.
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [259]))
    assert plan.request_state[0] == -1


def test_all_resident_skips_bookkeeping():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    # Two resident pages cover the whole 256-token sequence.
    cache.block_table[0, :2] = torch.tensor([5, 6], dtype=torch.int32)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert plan.request_state[0] == -3
    assert plan.num_cache_tokens[0] == 0
    # Skipped rows are not marked seen and keep no fingerprint: their first
    # real bookkeeping call rebuilds.
    assert int(ops._seen_state[0]) == -1


def test_skipped_row_rebuilds_when_hot_arrives():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    cache.block_table[0, :2] = torch.tensor([5, 6], dtype=torch.int32)
    ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    # Pages get unpinned to the host and a hot region arrives.
    cache.block_table[0, :2] = 0
    cache.runtime.index_group.device_global_indices[0, 0] = 7
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [257]))
    assert plan.request_state[0] == -2


def test_unbound_row_is_inert():
    ops = _make_ops()
    cache, leader = _make_handles()
    # request_state_indices[0] == -1: before the connector's first bind.
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert plan.request_state[0] == -3


def test_rows_are_independent():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    cache.runtime.request_state_indices[1] = 1
    cache.block_table[1, :2] = 5
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [256, 256]))
    assert plan.request_state[0] == -2
    assert plan.request_state[1] == -3


def test_draft_forward_falls_back_to_swap_in():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.draft_layer = True
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [256])) is None


def test_dummy_batch_falls_back():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.dummy_batch = True
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [256])) is None
