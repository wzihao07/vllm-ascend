# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused LIM + Copy-SFA plumbing for Ascend HiSparse.

Layering (design doc §5):

- Core ``HiSparseCacheHandle`` / ``HiSparseRuntime`` stay the single owner of the
  source / resident / hot tables, ``request_state_indices`` and the hot LRU state.
  This module only *aligns* them per batch (state row -> batch row) into persistent
  buffers; it never derives new residency information.
- ``AscendHiSparseFusedOps`` is created by ``AscendHiSparseBackend.create_cache_ops``
  and attached as ``cache_ops.fused``. The index-group leader owns one instance and
  followers share it, exactly like ``ResolverWorkspace``.
- ``sfa_hisparse.py`` only registers the indexer ``topk_selector`` and routes the
  ``copy_sfa`` branch; it contains no metadata derivation.
- Decode-only and mixed batches: decode rows are the prefix
  ``[0, num_decode_tokens)`` and go through LIM + Copy-SFA. In a mixed batch the
  prefill suffix keeps the ordinary Lightning-Indexer TopK (inside ``lim_select``)
  and the existing prefill attention path in ``AscendHiSparseImpl._execute_prefill``.

Operator mode (``VLLM_ASCEND_HISPARSE_FUSED_MODE``):

- ``mock`` (default until the rewritten kernels land): the LIM mock runs the
  ordinary Lightning-Indexer TopK and the existing HiSparse resolver + gather
  through ``leader.swap_in``; the Copy-SFA mock runs the existing packed-row sparse
  attention. Results are numerically identical to the non-fused path, so the Python
  plumbing (selector registration, plan lifetime, padding, graph capture) can be
  validated end to end before the kernels arrive. The mock does *not* emulate the
  LIM output contract (src/dst/miss lists); that contract is pinned by the CPU
  reference unit test described in the design doc §4.6.
- ``native``: calls ``npu_fused_(quant_)lightning_indexer_manage_v2`` and
  ``npu_fused_scatter_copy_sparse_flash_attention_v2`` with the HiSparse contract
  (source / resident / hot tables; ``dst_slot = -1`` means "no hot slot" (null);
  resident-vs-host is resolved by the kernel from ``resident_block_table`` plus
  the miss lists). ``request_state`` follows the old fused-op readiness protocol
  (sfa_kv_offload): -2 when the kernel's per-request history cannot be extended
  (first LIM call, recycled state row, hot-state reset or slot invalidation,
  rewound sequence), -1 when it can, -3 when the row needs no bookkeeping
  (padding, unbound, all-pages-resident, draft reuse).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch

from vllm_ascend.attention.indexer import INDEXER_K_CACHE_SLOT, INDEXER_SCALE_CACHE_SLOT
from vllm_ascend.device.device_op import DeviceOperator

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata

# Mirror the kernel constants of sfa_kv_offload (kept local to avoid importing
# the KV-offload manager from the HiSparse package).
LIM_TOPK = 2048
LIM_MAX_QUERY_ROWS = 14
LIM_CACHE_BLOCK_SIZE = 128

# Resolver rows packed per attention launch (same as sfa_hisparse._ATTENTION_CHUNK_ROWS).
_ATTENTION_CHUNK_ROWS = 32

_MODE_ENV = "VLLM_ASCEND_HISPARSE_FUSED_MODE"


def fused_ops_enabled() -> bool:
    """Bring-up switch; replace with an AscendConfig field once the kernel lands."""
    return os.environ.get("VLLM_ASCEND_HISPARSE_FUSED", "").lower() in ("1", "copy_sfa", "true")


def fused_ops_mode() -> str:
    mode = os.environ.get(_MODE_ENV, "mock").lower()
    if mode not in ("mock", "native"):
        raise ValueError(f"{_MODE_ENV} must be 'mock' or 'native', got {mode!r}")
    return mode


@dataclass
class FusedPlan:
    """Per-forward, group-level inputs shared by every layer of one index group."""

    num_decode_tokens: int
    num_prefill_tokens: int
    num_decodes: int
    block_size: int
    shared_rows: slice
    req_id_per_token: torch.Tensor
    num_valid_rows: torch.Tensor
    state_rows: torch.Tensor
    request_state: torch.Tensor
    query_ends: torch.Tensor
    seq_lens: torch.Tensor
    num_cache_tokens: torch.Tensor
    source_table: torch.Tensor
    resident_table: torch.Tensor
    hot_table: torch.Tensor
    # Mock only: physical rows resolved by the existing resolver for the leader layer.
    mock_physical_topk: torch.Tensor | None = None


class AscendHiSparseFusedOps:
    """Owns every fused-operator buffer and call for one HiSparse index group."""

    def __init__(
        self,
        *,
        device: torch.device,
        max_num_reqs: int,
        max_rows: int,
        max_union_rows: int,
        mode: str | None = None,
    ) -> None:
        self.device = device
        self.max_num_reqs = max_num_reqs
        self.max_rows = max_rows
        self.max_union_rows = max_union_rows
        self.mode = mode or fused_ops_mode()
        # Core's residency uses the block pool's null block id (0 unless a backend
        # relocates it); the resolver receives the same value as resident_null_block.
        self.resident_null_block = 0
        self._native = None
        self._resident_batch: torch.Tensor | None = None
        self.num_heads: int | None = None
        self.kv_lora_rank: int | None = None
        self.qk_rope_head_dim: int | None = None
        self.copy_out: torch.Tensor | None = None
        self._pack_latent = self._pack_rope = None
        self._pack_block_table = self._pack_indices = self._pack_query_ends = None

        rows, reqs = max_rows, max_num_reqs
        # LIM outputs (per speculative step row) and per-request union miss lists.
        self.topk_src = torch.full((rows, 1, LIM_TOPK), -1, dtype=torch.int32, device=device)
        self.topk_dst = torch.full_like(self.topk_src, -1)
        self.topk_miss_counts = torch.zeros(rows, dtype=torch.int32, device=device)
        self.miss_src = torch.full((reqs, max_union_rows), -1, dtype=torch.int32, device=device)
        self.miss_dst = torch.full_like(self.miss_src, -1)
        self.miss_counts = torch.zeros(reqs, dtype=torch.int32, device=device)
        # Aligned per-request metadata.
        self.state_rows = torch.zeros(reqs, dtype=torch.int32, device=device)
        self.request_state = torch.full((reqs,), -3, dtype=torch.int32, device=device)
        # State rows whose request already ran a fused LIM call that advanced the
        # kernel's history. -1 means "never seen", i.e. the row's first LIM call
        # must rebuild. The extra scratch slot absorbs padding rows so the
        # scatter stays unique.
        self._seen_state = torch.full((reqs + 1,), -1, dtype=torch.int32, device=device)
        # Content fingerprints of the last bookkeeping LIM call per state row,
        # the HiSparse analogue of the old op's lim_last_cache / lim_last_prefix
        # readiness check. A row is ready (-1) only if its hot mapping is
        # unchanged (device_global_indices row sum) and its sequence did not
        # rewind; otherwise the kernel history is stale and the row rebuilds (-2).
        # All three carry the same extra scratch slot as _seen_state: padding
        # rows scatter their unchanged values there so the scatter stays in bounds.
        self._last_hot_fp = torch.zeros(reqs + 1, dtype=torch.int64, device=device)
        self._last_seq = torch.zeros(reqs + 1, dtype=torch.int32, device=device)
        self.query_ends = torch.ones(reqs, dtype=torch.int32, device=device)
        self.seq_lens = torch.ones(reqs, dtype=torch.int32, device=device)
        self.num_cache_tokens = torch.zeros(reqs, dtype=torch.int32, device=device)
        self._page_ids = torch.zeros(0, dtype=torch.int32, device=device)

    # --------------------------------------------------------------- tables
    def configure_payload(
        self, *, num_heads: int, kv_lora_rank: int, qk_rope_head_dim: int, dtype: torch.dtype | None = None
    ) -> None:
        """Bind the model's payload geometry once, from the attention implementation.

        ``dtype`` (the bound KV dtype) allocates the payload buffers eagerly on the
        first forward, before profiling and graph capture, instead of on the first
        Copy-SFA call.
        """
        if self.num_heads is not None and self.num_heads != num_heads:
            raise RuntimeError("HiSparse fused ops head count changed after configuration")
        self.num_heads, self.kv_lora_rank, self.qk_rope_head_dim = num_heads, kv_lora_rank, qk_rope_head_dim
        if dtype is not None:
            self._ensure_payload(dtype)

    def _ensure_payload(self, dtype: torch.dtype) -> None:
        """Allocate Copy-SFA output and the mock pack workspace in the query dtype.

        ``configure_payload`` primes them with the KV dtype so the memory is
        profiled; a model whose activations differ re-typifies them on its first
        eager Copy-SFA call, before graph capture.
        """
        if self.copy_out is not None:
            if self.copy_out.dtype == dtype:
                return
        assert self.num_heads is not None and self.kv_lora_rank is not None and self.qk_rope_head_dim is not None
        device, rows = self.device, self.max_rows
        self.copy_out = torch.empty((rows, self.num_heads, self.kv_lora_rank), dtype=dtype, device=device)
        self._pack_latent = torch.empty(
            (_ATTENTION_CHUNK_ROWS, LIM_TOPK, 1, self.kv_lora_rank), dtype=dtype, device=device
        )
        self._pack_rope = torch.empty(
            (_ATTENTION_CHUNK_ROWS, LIM_TOPK, 1, self.qk_rope_head_dim), dtype=dtype, device=device
        )
        self._pack_block_table = torch.arange(
            _ATTENTION_CHUNK_ROWS * LIM_TOPK // LIM_CACHE_BLOCK_SIZE, dtype=torch.int32, device=device
        ).view(_ATTENTION_CHUNK_ROWS, LIM_TOPK // LIM_CACHE_BLOCK_SIZE)
        self._pack_indices = torch.arange(LIM_TOPK, dtype=torch.int32, device=device).view(1, 1, LIM_TOPK)
        self._pack_query_ends = torch.arange(1, _ATTENTION_CHUNK_ROWS + 1, dtype=torch.int32, device=device)

    def bind_resident_pages(self, pages: int) -> None:
        """Pre-allocate the aligned resident table before graph capture."""
        if self._resident_batch is None:
            self._resident_batch = torch.zeros((self.max_num_reqs, pages), dtype=torch.int32, device=self.device)
            self._page_ids = torch.arange(pages, dtype=torch.int32, device=self.device)
        elif self._resident_batch.shape[1] != pages:
            raise RuntimeError("HiSparse fused ops resident page count changed after binding")

    def _resident_buffer(self, pages: int) -> torch.Tensor:
        if self._resident_batch is None:
            # First (warm-up) forward: fixed geometry from then on.
            self.bind_resident_pages(pages)
        elif self._resident_batch.shape[1] < pages:
            raise RuntimeError("HiSparse resident table exceeds the fused-op buffer")
        return self._resident_batch[:, :pages]

    # ------------------------------------------------------------------ plan
    def plan_for_batch(
        self,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        attn_metadata: AscendSFAMetadata | None,
    ) -> FusedPlan | None:
        """Return this forward's plan, or ``None`` to fall back to ``swap_in``.

        Handles decode-only and mixed decode/prefill batches. LIM/Copy-SFA run
        on the decode prefix; prefill rows keep the ordinary TopK and the
        existing prefill attention path (design doc §4.5). One plan is built
        per layer forward: the leader layer runs LIM, the skip-topk followers
        consume its outputs from the same rows.
        """
        runtime = leader.runtime
        if attn_metadata is None or cache.dummy_batch:
            return None
        if cache.draft_layer or leader.draft_layer:
            # MTP draft steps reuse the target's TopK and never advance LIM
            # history (the old fused op passes request_state=-3 there). The
            # reuse plumbing is not built yet, so draft forwards keep the
            # swap_in path until the draft contract is settled.
            return None
        tokens = int(attn_metadata.num_actual_tokens)
        num_decode = int(attn_metadata.num_decode_tokens)
        num_prefill = tokens - num_decode
        num_reqs = attn_metadata.num_reqs
        num_decodes = attn_metadata.num_decodes
        num_prefills = attn_metadata.num_prefills
        if (
            num_decode <= 0
            or num_prefill < 0
            or num_decode > self.max_rows
            or num_decode > num_decodes * LIM_MAX_QUERY_ROWS
            or num_reqs != num_decodes + num_prefills
            or attn_metadata.block_size != LIM_CACHE_BLOCK_SIZE
            or attn_metadata.req_id_per_token is None
            or attn_metadata.query_start_loc is None
            or cache.block_table is None
            or cache.source_block_table is None
            or runtime.hot_block_table is None
            or runtime.request_state_indices is None
            # PCP shards the prefill query rows across ranks; the ordinary
            # decode/prefill split above does not describe that layout.
            or getattr(attn_metadata, "uses_pcp_sharded_layout", False)
            or getattr(attn_metadata, "pcp_has_global_prefill", False)
        ):
            return None
        # prepare_group_for_batch() runs begin_forward() for every runtime when
        # the group's leader layer starts its forward, and only the leader's
        # swap_in() (mock) consumes its step there. Derive the rows this layer's
        # swap_in() will use from its own runtime *without* consuming the step,
        # so every layer of the group lands on the same step-0 rows and the
        # followers read exactly what the leader's LIM wrote.
        layer_runtime = cache.runtime
        step = layer_runtime._swap_step
        shared_rows = slice(step * num_decode, (step + 1) * num_decode)
        if shared_rows.stop > layer_runtime.max_swap_rows:
            return None
        block = attn_metadata.block_size
        request_state_indices = runtime.request_state_indices
        # LIM/Copy-SFA take per-decode-request rows; decode requests are the
        # first num_decodes requests. With MTP a request owns several query rows,
        # so gather its first token row for every per-request input.
        req_starts = attn_metadata.query_start_loc[:num_decodes]
        req_ids = attn_metadata.req_id_per_token[:num_decode]
        req_ids_req = req_ids.index_select(0, req_starts.to(torch.long))
        num_valid = attn_metadata.query_start_loc[-1:]
        active_req = req_starts < num_valid
        # Padding tokens map to the last request (metadata builder); the clamp
        # keeps unbound ids in range and request_state=-3 below keeps them inert.
        raw_state_rows = request_state_indices.index_select(0, req_ids_req.clamp_min(0).to(torch.long))
        # Unbound rows (request_state_indices == -1, e.g. before the connector's
        # first start_load_kv) are inert: clamp the gather and mask them with -3.
        valid_state = raw_state_rows >= 0
        state_rows = raw_state_rows.clamp_min(0)
        state_rows_i64 = state_rows.to(torch.long)
        active_valid = active_req & valid_state
        resident = self._resident_buffer(cache.block_table.shape[1])[:num_decodes]
        resident.copy_(cache.block_table.index_select(0, state_rows))
        self.state_rows[:num_decodes].copy_(state_rows.to(torch.int32))
        seq_lens = attn_metadata.seq_lens[:num_decodes].to(torch.int32)
        self.seq_lens[:num_decodes].copy_(seq_lens)
        self.query_ends[:num_decodes].copy_(attn_metadata.query_start_loc[1 : num_decodes + 1].to(torch.int32))
        source_table = cache.source_block_table[:num_decodes]
        # The hot table row of a request without a live hot mapping is never
        # rewritten by the block-table gather (it writes [0, num_blocks) and
        # leaves older rows stale), so mask those rows to -1 before the kernel
        # or the token count reads them. device_global_indices holds one row per
        # state row with -1 for unused slots: the resolver / LIM fills it when a
        # hot region is live, and reset_hot_state / slot invalidation clear it.
        hot_table = runtime.hot_block_table[:num_decodes]
        dg_rows = runtime.index_group.device_global_indices.index_select(0, state_rows_i64)
        hot_fp = dg_rows.sum(dim=1, dtype=torch.int64)
        has_hot = (dg_rows >= 0).any(dim=1)
        hot_table = hot_table.masked_fill(~has_hot[:, None], -1)
        hot_tokens = (hot_table >= 0).sum(dim=1, dtype=torch.int32) * block
        pages = (seq_lens + block - 1) // block
        valid_page = self._page_ids[None, : resident.shape[1]] < pages[:, None]
        all_resident = ((resident != self.resident_null_block) | ~valid_page).all(dim=1) & active_req
        self.num_cache_tokens[:num_decodes].copy_(torch.where(all_resident, 0, hot_tokens))
        # request_state: the old fused-op readiness protocol. A row is ready (-1)
        # only if it ran bookkeeping LIM before (_seen_state), its hot mapping is
        # unchanged (hot_fp) and its sequence did not rewind. Content checks make
        # recycled state rows, hot-state resets, slot invalidations and preempted
        # requests rebuild (-2) without any extra hooks.
        seen = self._seen_state.index_select(0, state_rows_i64)
        last_hot_fp = self._last_hot_fp.index_select(0, state_rows_i64)
        last_seq = self._last_seq.index_select(0, state_rows_i64)
        ready = active_valid & (seen >= 0) & (last_hot_fp == hot_fp) & (last_seq <= seq_lens)
        state = torch.where(~active_valid, -3, torch.where(all_resident, -3, torch.where(ready, -1, -2)))
        self.request_state[:num_decodes].copy_(state.to(torch.int32))
        # Publish only the rows whose LIM call advances the kernel's history:
        # mark them seen and refresh their fingerprints. Padding rows go to the
        # scratch slot so state rows are written exactly once. Rows skipped as
        # -3 keep their old fingerprints because they ran no bookkeeping — a
        # later hot allocation then changes hot_fp and rebuilds via -2.
        scratch = torch.full_like(state_rows_i64, self.max_num_reqs)
        publish = active_valid & (state != -3)
        index = torch.where(publish, state_rows_i64, scratch)
        self._seen_state.scatter_(0, index, torch.where(publish, state_rows.to(torch.int32), seen))
        self._last_hot_fp.scatter_(0, index, torch.where(publish, hot_fp, last_hot_fp))
        self._last_seq.scatter_(0, index, torch.where(publish, seq_lens, last_seq))
        return FusedPlan(
            num_decode_tokens=num_decode,
            num_prefill_tokens=num_prefill,
            num_decodes=num_decodes,
            block_size=block,
            shared_rows=shared_rows,
            req_id_per_token=req_ids,
            num_valid_rows=num_valid,
            state_rows=self.state_rows[:num_decodes],
            request_state=self.request_state[:num_decodes],
            query_ends=self.query_ends[:num_decodes],
            seq_lens=self.seq_lens[:num_decodes],
            num_cache_tokens=self.num_cache_tokens[:num_decodes],
            source_table=source_table,
            resident_table=resident,
            hot_table=hot_table,
        )

    # ------------------------------------------------------------------- LIM
    def lim_select(
        self,
        plan: FusedPlan,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        query: torch.Tensor,
        weights: torch.Tensor,
        indexer: Any,
        indexer_metadata: Any,
        query_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run LIM on decode rows and ordinary TopK on prefill rows."""
        decode = self._lim_decode(plan, cache, leader, query, weights, indexer, indexer_metadata, query_scale)
        if plan.num_prefill_tokens == 0:
            return decode
        prefill = self._prefill_topk(plan, query, weights, indexer, indexer_metadata, query_scale)
        return torch.cat((decode, prefill), dim=0)

    def _lim_decode(
        self,
        plan: FusedPlan,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        query: torch.Tensor,
        weights: torch.Tensor,
        indexer: Any,
        indexer_metadata: Any,
        query_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run (or mock) the fused LIM on the decode prefix."""
        if self.mode == "native":
            return self._native_lim(plan, cache, query, weights, indexer, indexer_metadata, query_scale)
        return self._mock_lim(plan, cache, leader, query, weights, indexer, indexer_metadata, query_scale)

    def _prefill_topk(
        self,
        plan: FusedPlan,
        query: torch.Tensor,
        weights: torch.Tensor,
        indexer: Any,
        indexer_metadata: Any,
        query_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Ordinary Lightning-Indexer TopK for the prefill suffix of a mixed batch."""
        start = plan.num_decode_tokens
        end = start + plan.num_prefill_tokens
        n_head, head_dim = indexer.n_head, indexer.head_dim
        q = query.view(-1, n_head, head_dim)[start:end]
        q_scale = None if query_scale is None else query_scale.view(-1, n_head)[start:end]
        prefill_meta = SimpleNamespace(block_table=indexer_metadata.block_table[plan.num_decodes :])
        # actual_seq_lengths_query holds the cumulative query ends of the whole
        # batch (query_start_loc[1:]); rebase the prefill suffix onto its own
        # token origin, as _try_c8_resident_prefill does for its attention call.
        prefill_query_ends = indexer_metadata.actual_seq_lengths_query[plan.num_decodes :] - start
        logical = DeviceOperator.indexer_select_post_process(
            q,
            q_scale,
            q.shape if query_scale is not None else None,
            weights[start:end],
            indexer.k_cache.kv_cache,
            INDEXER_K_CACHE_SLOT,
            INDEXER_SCALE_CACHE_SLOT,
            prefill_meta,
            prefill_query_ends,
            indexer_metadata.actual_seq_lengths_key[plan.num_decodes :],
            indexer.enable_sparse_li_c8,
            getattr(indexer, "enable_sparse_li_c4", False),
            getattr(indexer, "use_torch_npu_lightning_indexer", False),
            topk=indexer.topk_tokens,
        )
        if isinstance(logical, tuple):
            logical = logical[0]
        if logical.ndim == 2:
            logical = logical.unsqueeze(1)
        return logical.to(torch.int32)

    def _native_lim(
        self,
        plan: FusedPlan,
        cache: HiSparseCacheHandle,
        query: torch.Tensor,
        weights: torch.Tensor,
        indexer: Any,
        indexer_metadata: Any,
        query_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        native = self._load_native()
        tokens, rows = plan.num_decode_tokens, plan.shared_rows
        group = cache.runtime.index_group
        n_head = indexer.n_head
        index_cache = indexer.k_cache.kv_cache[INDEXER_K_CACHE_SLOT].view(-1, LIM_CACHE_BLOCK_SIZE, 1, 128)
        if indexer.enable_sparse_li_c8:
            assert query_scale is not None, "C8 LIM requires query_dequant_scale from the indexer"
            key_scale = indexer.k_cache.kv_cache[INDEXER_SCALE_CACHE_SLOT]
            if key_scale.dim() == 4:
                key_scale = key_scale.squeeze(2)
            op = native.npu_fused_quant_lightning_indexer_manage_v2
            head_args = (
                weights[:tokens].contiguous(),
                query_scale.view(-1, n_head)[:tokens].contiguous(),
                query.view(-1, n_head, 128)[:tokens].contiguous(),
                key_scale.reshape(index_cache.shape[0], LIM_CACHE_BLOCK_SIZE, 1).contiguous(),
            )
        else:
            op = native.npu_fused_lightning_indexer_manage_v2
            head_args = (
                weights[:tokens].contiguous(),
                query.view(-1, n_head, 128)[:tokens].contiguous(),
            )
        # TODO(kernel): keyword names and the dequant-scale placeholders follow
        # the design doc §6.2 contract; non-C8 currently omits the scale args.
        op(
            *head_args,
            index_cache,
            indexer_metadata.block_table[: plan.num_decodes].contiguous(),
            plan.query_ends,
            plan.seq_lens,
            plan.source_table,
            plan.resident_table,
            plan.hot_table,
            plan.request_state,
            plan.state_rows,
            group.device_global_indices,
            group.lru_slots,
            self.topk_src[rows],
            self.topk_dst[rows],
            self.topk_miss_counts[rows],
            self.miss_src[: plan.num_decodes],
            self.miss_dst[: plan.num_decodes],
            self.miss_counts[: plan.num_decodes],
            resident_null_block=self.resident_null_block,
            block_size=plan.block_size,
        )
        return self.topk_src[rows]

    def _mock_lim(
        self,
        plan: FusedPlan,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        query: torch.Tensor,
        weights: torch.Tensor,
        indexer: Any,
        indexer_metadata: Any,
        query_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Ordinary TopK + existing resolver/gather; numerically equals swap_in."""
        tokens, rows = plan.num_decode_tokens, plan.shared_rows
        n_head, head_dim = indexer.n_head, indexer.head_dim
        q = query.view(-1, n_head, head_dim)[:tokens]
        q_scale = None if query_scale is None else query_scale.view(-1, n_head)[:tokens]
        decode_meta = SimpleNamespace(block_table=indexer_metadata.block_table[: plan.num_decodes])
        logical = DeviceOperator.indexer_select_post_process(
            q,
            q_scale,
            q.shape if query_scale is not None else None,
            weights[:tokens],
            indexer.k_cache.kv_cache,
            INDEXER_K_CACHE_SLOT,
            INDEXER_SCALE_CACHE_SLOT,
            decode_meta,
            indexer_metadata.actual_seq_lengths_query[: plan.num_decodes],
            indexer_metadata.actual_seq_lengths_key[: plan.num_decodes],
            indexer.enable_sparse_li_c8,
            getattr(indexer, "enable_sparse_li_c4", False),
            getattr(indexer, "use_torch_npu_lightning_indexer", False),
            topk=indexer.topk_tokens,
        )
        if isinstance(logical, tuple):
            logical = logical[0]
        if logical.ndim == 2:
            logical = logical.unsqueeze(1)
        self.topk_src[rows].copy_(logical.to(torch.int32))
        self.topk_dst[rows].fill_(-1)
        self.topk_miss_counts[rows].zero_()
        self.miss_counts[: plan.num_decodes].zero_()
        # The existing path resolves once for the group and stages every layer:
        # only the leader layer resolves; followers stage from the shared rows in
        # copy_sfa().
        if cache is leader:
            plan.mock_physical_topk = leader.swap_in(
                plan.req_id_per_token,
                block_table=leader.source_block_table,
                logical_topk_indices=logical.squeeze(1),
                block_size=plan.block_size,
                num_valid_rows=plan.num_valid_rows,
            )
        else:
            plan.mock_physical_topk = None
        return self.topk_src[rows]

    # -------------------------------------------------------------- Copy-SFA
    def copy_sfa(
        self,
        plan: FusedPlan,
        cache: HiSparseCacheHandle,
        leader: HiSparseCacheHandle,
        query: torch.Tensor,
        query_rope: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        """Run (or mock) Copy-SFA for this layer's decode rows; ``[T,N,512]``."""
        self._ensure_payload(query.dtype)
        if self.mode == "native":
            return self._native_copy_sfa(plan, cache, query, query_rope, scale)
        tokens = plan.num_decode_tokens
        physical = plan.mock_physical_topk
        if cache is not leader:
            # Followers reuse the group's resolution and stage their own rows.
            physical = cache.swap_in(
                plan.req_id_per_token,
                block_table=cache.source_block_table,
                logical_topk_indices=self.topk_src[plan.shared_rows].squeeze(1),
                block_size=plan.block_size,
                num_valid_rows=plan.num_valid_rows,
            )
        assert physical is not None and query_rope is not None
        return self._mock_attention(
            cache.runtime.hot.attention_cache, physical, query[:tokens], query_rope[:tokens], scale
        )

    def _native_copy_sfa(
        self,
        plan: FusedPlan,
        cache: HiSparseCacheHandle,
        query: torch.Tensor,
        query_rope: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        native = self._load_native()
        tokens, rows = plan.num_decode_tokens, plan.shared_rows
        assert query_rope is not None, "Copy-SFA requires RoPE queries"
        hot = cache.runtime.hot
        attention_block_stride = hot.attention_block_stride
        if attention_block_stride % hot.block_size:
            raise ValueError("HiSparse attention block stride must be a multiple of the block size")
        host = cache.runtime.host_cache
        host_blocks, host_remainder = divmod(host.shape[0], LIM_CACHE_BLOCK_SIZE)
        if host_remainder or host.shape[1] != self.kv_lora_rank + self.qk_rope_head_dim:
            raise ValueError("HiSparse host cache rows must be [128, 576] pages")
        host_pages = host.view(host_blocks, LIM_CACHE_BLOCK_SIZE, self.kv_lora_rank + self.qk_rope_head_dim)
        attention = hot.attention_cache
        out = self.copy_out[rows][:tokens]
        native.npu_fused_scatter_copy_sparse_flash_attention_v2(
            query_rope=query_rope[:tokens].contiguous(),
            query=query[:tokens].contiguous(),
            actual_seq_lengths_query=plan.query_ends,
            actual_seq_lengths_key=plan.seq_lens,
            num_cache_tokens=plan.num_cache_tokens,
            topk_dst_slots=self.topk_dst[rows],
            topk_src_ids=self.topk_src[rows],
            topk_miss_counts=self.topk_miss_counts[rows],
            miss_src_ids=self.miss_src[: plan.num_decodes],
            miss_dst_slots=self.miss_dst[: plan.num_decodes],
            miss_counts=self.miss_counts[: plan.num_decodes],
            source_block_table=plan.source_table,
            resident_block_table=plan.resident_table,
            hot_block_table=plan.hot_table,
            hbm_k_rope=attention[..., self.kv_lora_rank :],
            hbm_kv_cache=attention[..., : self.kv_lora_rank],
            dram_k_rope=host_pages[..., self.kv_lora_rank :],
            dram_kv_cache=host_pages[..., : self.kv_lora_rank],
            attention_block_stride=attention_block_stride,
            scale_value=scale,
            attention_out=out,
        )
        return out

    def _mock_attention(
        self,
        packed_cache: torch.Tensor,
        physical_topk: torch.Tensor,
        query: torch.Tensor,
        query_rope: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """Pack selected rows and run the existing sparse attention (as _attention_physical)."""
        from vllm_ascend.hisparse.cache_ops import pack_attention_rows

        positions = self._pack_indices.view(1, -1).to(torch.float32)
        outputs = []
        for start in range(0, query.shape[0], _ATTENTION_CHUNK_ROWS):
            end = min(start + _ATTENTION_CHUNK_ROWS, query.shape[0])
            count = end - start
            physical = physical_topk[start:end]
            keys = positions + (physical < 0).to(torch.float32) * physical.shape[-1]
            physical = physical.gather(1, keys.sort(dim=-1).indices)
            valid = physical >= 0
            valid_lengths = valid.sum(dim=-1, dtype=torch.int32)
            latent, rope = self._pack_latent[:count], self._pack_rope[:count]
            pack_attention_rows(packed_cache, physical, latent, rope, self.kv_lora_rank)
            selected_indices = torch.where(valid[:, None, :], self._pack_indices, -1)
            result = torch.ops._C_ascend.npu_sparse_flash_attention(
                query=query[start:end],
                key=latent.view(-1, LIM_CACHE_BLOCK_SIZE, 1, self.kv_lora_rank),
                value=latent.view(-1, LIM_CACHE_BLOCK_SIZE, 1, self.kv_lora_rank),
                sparse_indices=selected_indices,
                scale_value=scale,
                sparse_block_size=1,
                block_table=self._pack_block_table[:count],
                actual_seq_lengths_query=self._pack_query_ends[:count],
                actual_seq_lengths_kv=valid_lengths.clamp_min(1),
                query_rope=query_rope[start:end],
                key_rope=rope.view(-1, LIM_CACHE_BLOCK_SIZE, 1, self.qk_rope_head_dim),
                layout_query="TND",
                layout_kv="PA_BSND",
                sparse_mode=3,
                attention_mode=2,
            )
            if isinstance(result, tuple):
                result = result[0]
            outputs.append(result.masked_fill((valid_lengths == 0)[:, None, None], 0))
        return torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]

    # --------------------------------------------------------------- native
    def _load_native(self):
        if self._native is None:
            namespace = torch.ops._C_ascend
            names = (
                "npu_fused_lightning_indexer_manage_v2",
                "npu_fused_quant_lightning_indexer_manage_v2",
                "npu_fused_scatter_copy_sparse_flash_attention_v2",
            )
            missing = [name for name in names if not hasattr(namespace, name)]
            if missing:
                raise RuntimeError(
                    "Ascend HiSparse fused mode 'native' requires the rewritten kernels: "
                    f"missing {missing}. Rebuild vllm-ascend or set {_MODE_ENV}=mock."
                )
            self._native = namespace
        return self._native


def create_fused_ops(
    *,
    runtime: Any,
    leader_ops: Any | None,
) -> AscendHiSparseFusedOps:
    """Leader allocates; followers reuse the leader's group-level state."""
    if leader_ops is not None:
        fused = getattr(leader_ops, "fused", None)
        if fused is None:
            raise RuntimeError("Bind the HiSparse leader's fused ops before follower caches.")
        return fused
    if runtime.hot_block_table is None or runtime.request_state_indices is None:
        raise RuntimeError("HiSparse fused ops require bound hot tables and request state")
    return AscendHiSparseFusedOps(
        device=runtime.device,
        max_num_reqs=runtime.max_num_reqs,
        max_rows=runtime.max_swap_rows,
        max_union_rows=runtime.max_union_rows,
    )
