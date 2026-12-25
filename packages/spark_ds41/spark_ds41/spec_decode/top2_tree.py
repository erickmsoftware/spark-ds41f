# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Budget-neutral adaptive 1-token-leaf DSpark top-2 speculative tree verification.

Packs high-utility runner-up leaves (``draft_runner_up_tokens``) into the existing
``<= num_speculative_steps`` draft slots using zero extra DSpark backbone passes,
zero extra Markov head calls, zero extra target batch rows, and zero vLLM scheduler
changes. All decisions run on device with zero host sync (FULL CUDA graph safe).
"""

import os
from dataclasses import dataclass

import tilelang
import tilelang.language as T
import torch

from spark_ds41.sampling import tilelang_sampling as _ts

_PASS = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
_MAX_LEAVES = 4
_COMPACT_THREADS = 128
_SPAN = 1 << 40  # extent of a buffer reached through a pointer table, elements


_DEFAULT_P_HIT = (0.52, 0.40, 0.35, 0.10)


def _parse_p_hit(raw: str) -> tuple[float, float, float, float]:
    if not raw.strip():
        return _DEFAULT_P_HIT
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) != 4:
        raise ValueError(
            f"SPARK3_DSPARK_TOP2_P_HIT must have 4 comma-separated floats, got {raw!r}"
        )
    return (parts[0], parts[1], parts[2], parts[3])


@dataclass(frozen=True)
class TreeDecodeConfig:
    enabled: bool = False
    tau_leaf_c1: float = 0.15
    tau_free_c1: float = 0.28
    tau_leaf_batched: float = 0.15
    max_leaves: int = 2
    allow_swap: bool = True
    swap_margin: float = 0.02
    extra_slots: int = 0
    p_hit: tuple[float, float, float, float] = _DEFAULT_P_HIT
    stats_every: int = 0

    @classmethod
    def from_env(cls) -> "TreeDecodeConfig":
        raw = os.environ.get("SPARK3_DSPARK_TOP2_TREE", "").strip().lower()
        enabled = raw in ("1", "true", "yes", "on")
        tau_c1 = float(os.environ.get("SPARK3_DSPARK_TOP2_TAU_C1", "0.15"))
        tau_free_c1 = float(os.environ.get("SPARK3_DSPARK_TOP2_TAU_FREE_C1", "0.28"))
        tau_b = float(os.environ.get("SPARK3_DSPARK_TOP2_TAU_BATCHED", "0.15"))
        raw_leaves = int(os.environ.get("SPARK3_DSPARK_TOP2_MAX_LEAVES", "2"))
        max_leaves = max(1, min(_MAX_LEAVES, raw_leaves))
        raw_swap = os.environ.get("SPARK3_DSPARK_TOP2_ALLOW_SWAP", "1").strip().lower()
        allow_swap = raw_swap in ("1", "true", "yes", "on")
        swap_margin = float(os.environ.get("SPARK3_DSPARK_TOP2_SWAP_MARGIN", "0.02"))
        extra_slots = max(0, int(os.environ.get("SPARK3_DSPARK_TOP2_EXTRA_SLOTS", "0")))
        p_hit = _parse_p_hit(os.environ.get("SPARK3_DSPARK_TOP2_P_HIT", ""))
        stats_every = max(0, int(os.environ.get("SPARK3_DSPARK_TOP2_STATS_EVERY", "0")))
        return cls(
            enabled=enabled,
            tau_leaf_c1=tau_c1,
            tau_free_c1=tau_free_c1,
            tau_leaf_batched=tau_b,
            max_leaves=max_leaves,
            allow_swap=allow_swap,
            swap_margin=swap_margin,
            extra_slots=extra_slots,
            p_hit=p_hit,
            stats_every=stats_every,
        )

    def tau_for(self, num_reqs: int) -> float:
        if not self.enabled:
            return 2.0
        return self.tau_leaf_c1 if num_reqs <= 1 else self.tau_leaf_batched

    def tau_free_for(self, num_reqs: int) -> float:
        if not self.enabled:
            return 2.0
        return self.tau_free_c1 if num_reqs <= 1 else self.tau_leaf_batched


class TreeDecodeState:
    """Static persistent GPU buffers for CUDA-graph-safe top-2 tree verification."""

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        num_speculative_steps: int,
        device: torch.device,
        max_leaves: int = _MAX_LEAVES,
    ) -> None:
        self.max_num_reqs = int(max_num_reqs)
        self.max_num_tokens = int(max_num_tokens)
        self.num_speculative_steps = int(num_speculative_steps)
        self.max_leaves = int(max_leaves)
        self.device = device

        # Request-indexed DSpark runner-up buffers (scattered after propose()).
        self.runner_up_tokens = torch.full(
            (max_num_reqs, num_speculative_steps), -1, dtype=torch.int64, device=device
        )
        self.top2_margins = torch.full(
            (max_num_reqs, num_speculative_steps),
            1e6,
            dtype=torch.float32,
            device=device,
        )

        # Step-local token-indexed tree topology and scratch slot maps.
        self.tree_depth = torch.zeros(max_num_tokens, dtype=torch.int32, device=device)
        self.tree_parent = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )
        self.tree_is_leaf = torch.zeros(
            max_num_tokens, dtype=torch.uint8, device=device
        )
        self.tree_leaf_slot_id = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )
        self.tree_self_swa_slot = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )
        self.tree_self_idx_logical = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )
        self.tree_self_idx_slot = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )
        self.tree_self_k_slot = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )

        # Step-local request-indexed tree metadata and post-verify winners.
        self.tree_main_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.tree_num_leaves = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self.tree_leaf_depth = torch.full(
            (max_num_reqs, max_leaves), -1, dtype=torch.int32, device=device
        )
        self.tree_leaf_row = torch.full(
            (max_num_reqs, max_leaves), -1, dtype=torch.int32, device=device
        )
        self.tree_leaf_token = torch.full(
            (max_num_reqs, max_leaves), -1, dtype=torch.int64, device=device
        )
        self.tree_win_leaf = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=device
        )
        self.tree_win_src_row = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=device
        )
        self.tree_win_dst_row = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=device
        )
        # On-device telemetry counters (int32, zero host sync unless stats_every > 0):
        # 0: steps_req, 1: steps_nd1, 2: leaves_free, 3: leaves_swap, 4: leaves_won,
        # 5: rejects_total, 6: rejects_k0, 7: oracle_k0_hit,
        # 8..11: rejects_by_bucket[0..3], 12..15: oracle_hit_by_bucket[0..3],
        # 16..19: packed_by_bucket[0..3], 20..23: won_by_bucket[0..3].
        self.sink_flags_cut = torch.zeros(
            max_num_tokens, dtype=torch.int8, device=device
        )
        self.stats = torch.zeros(24, dtype=torch.int32, device=device)
        self._last_compacted_hidden_ptr: int = 0
        self._last_compacted_hidden_rows: int = 0


@tilelang.jit(pass_configs=_PASS)
def pack_top2_tree_kernel(max_drafts: int, max_leaves: int, idx_dtype: str = "int64"):
    """Select budget-neutral 1-token runner-up leaves inside each request's admitted
    draft slots, writing ``input_ids``, ``is_padding``, and tree topology tensors.

    One CTA (32 threads) per request; lane 0 runs the tiny deterministic greedy
    selection (``max_drafts <= 8``). Zero host synchronization.
    """
    num_reqs = T.dynamic("num_reqs")
    ids_len = T.dynamic("ids_len")
    pos_len = T.dynamic("pos_len")
    starts_len = T.dynamic("starts_len")
    seq_len = T.dynamic("seq_len")
    prefill_len_rows = T.dynamic("prefill_len_rows")
    cu_len = T.dynamic("cu_len")
    cut_len = T.dynamic("cut_len")
    conf_rows, conf_cols = T.dynamic("conf_rows, conf_cols")
    conf_stride = T.dynamic("conf_stride")
    ru_rows, ru_cols = T.dynamic("ru_rows, ru_cols")
    ru_stride = T.dynamic("ru_stride")
    mg_rows, mg_cols = T.dynamic("mg_rows, mg_cols")
    mg_stride = T.dynamic("mg_stride")
    pad_len = T.dynamic("pad_len")
    tok_len = T.dynamic("tok_len")
    req_out_len = T.dynamic("req_out_len")

    @T.prim_func
    def pack_top2_tree(
        input_ids: T.Tensor((ids_len,), T.int32),
        positions: T.Tensor((pos_len,), T.int64),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        seq_lens: T.Tensor((seq_len,), T.int32),
        prefill_len: T.Tensor((prefill_len_rows,), T.int32),
        cu_num_logits: T.Tensor((cu_len,), T.int32),
        dead_cut: T.Tensor((cut_len,), T.int32),
        confidence: T.StridedTensor(
            (conf_rows, conf_cols), (conf_stride, 1), T.float32
        ),
        runner_up_tokens: T.StridedTensor(
            (ru_rows, ru_cols), (ru_stride, 1), T.int64
        ),
        top2_margins: T.StridedTensor(
            (mg_rows, mg_cols), (mg_stride, 1), T.float32
        ),
        is_padding: T.Tensor((pad_len,), T.uint8),
        tree_depth: T.Tensor((tok_len,), T.int32),
        tree_parent: T.Tensor((tok_len,), T.int32),
        tree_is_leaf: T.Tensor((tok_len,), T.uint8),
        tree_leaf_slot_id: T.Tensor((tok_len,), T.int32),
        tree_main_len: T.Tensor((req_out_len,), T.int32),
        tree_num_leaves: T.Tensor((req_out_len,), T.int32),
        tree_leaf_depth: T.Tensor((req_out_len, max_leaves), T.int32),
        tree_leaf_row: T.Tensor((req_out_len, max_leaves), T.int32),
        tree_leaf_token: T.Tensor((req_out_len, max_leaves), T.int64),
        stats: T.Tensor((24,), T.int32),
        tau_leaf: T.float32,
        tau_free: T.float32,
        leaf_cap: T.int32,
        num_tokens_padded: T.int32,
        allow_swap: T.int32,
        swap_margin: T.float32,
        p_hit0: T.float32,
        p_hit1: T.float32,
        p_hit2: T.float32,
        p_hit3: T.float32,
        record_stats: T.int32,
    ):
        with T.Kernel(num_reqs + 1, threads=32) as b:
            tx = T.get_thread_binding()
            if b == num_reqs:
                tail_start = query_start_loc[num_reqs]
                tail_end = T.min(num_tokens_padded, tok_len)
                for r in T.serial(tail_start + tx, tail_end, 32):
                    tree_depth[r] = 0
                    tree_parent[r] = -1
                    tree_is_leaf[r] = T.uint8(0)
                    tree_leaf_slot_id[r] = -1
            elif tx == 0:
                req = T.cast(idx_mapping[b], T.int64)
                q_start = query_start_loc[b]
                q_end = query_start_loc[b + 1]
                q_len = q_end - q_start
                num_logits = cu_num_logits[b + 1] - cu_num_logits[b]
                num_drafts = num_logits - 1
                verify_start = q_end - num_logits
                is_verify_req = (
                    (seq_lens[b] > prefill_len[req])
                    & (num_drafts >= 1)
                    & (q_len >= num_logits)
                    & (verify_start == q_start)
                )
                if (record_stats != 0) & is_verify_req:
                    T.atomic_add(stats[0], 1)
                    if num_drafts == 1:
                        T.atomic_add(stats[1], 1)
                is_decode = (
                    is_verify_req
                    & (num_drafts >= 2)
                    & (tau_leaf <= T.float32(1.0))
                    & (leaf_cap > 0)
                )

                # Always initialize request leaf metadata to empty.
                for j in T.unroll(max_leaves):
                    tree_leaf_depth[b, j] = -1
                    tree_leaf_row[b, j] = -1
                    tree_leaf_token[b, j] = T.int64(-1)

                # Prefix tokens (if any) before the verification block stay linear.
                if q_start < verify_start:
                    for t in T.serial(q_start, verify_start):
                        tree_depth[t] = t - q_start
                        tree_parent[t] = T.if_then_else(t == q_start, -1, t - 1)
                        tree_is_leaf[t] = T.uint8(0)
                        tree_leaf_slot_id[t] = -1

                if not is_decode:
                    for t in T.serial(T.max(verify_start, q_start), q_end):
                        tree_depth[t] = t - q_start
                        tree_parent[t] = T.if_then_else(t == q_start, -1, t - 1)
                        tree_is_leaf[t] = T.uint8(0)
                        tree_leaf_slot_id[t] = -1
                    tree_main_len[b] = T.max(T.min(dead_cut[b], T.max(num_drafts, 0)), 0)
                    tree_num_leaves[b] = 0
                else:
                    nd = T.min(num_drafts, max_drafts)
                    S = T.alloc_local((max_drafts + 1,), T.float32)
                    p_arr = T.alloc_local((max_drafts,), T.float32)
                    ev = T.alloc_local((max_drafts,), T.float32)
                    used = T.alloc_local((max_drafts,), T.int32)
                    sel_k = T.alloc_local((max_leaves,), T.int32)
                    ru_arr = T.alloc_local((max_drafts,), T.int64)
                    bkt_arr = T.alloc_local((max_drafts,), T.int32)
                    sel_swap = T.alloc_local((max_leaves,), T.int32)

                    S[0] = T.float32(1.0)
                    for k in T.unroll(max_drafts):
                        if k < nd:
                            pk = T.max(
                                T.float32(0.0),
                                T.min(T.float32(1.0), confidence[req, k]),
                            )
                            p_arr[k] = pk
                            S[k + 1] = S[k] * pk
                            m = top2_margins[req, k]
                            bkt_arr[k] = T.if_then_else(
                                m < T.float32(0.5),
                                0,
                                T.if_then_else(
                                    m < T.float32(1.5),
                                    1,
                                    T.if_then_else(m < T.float32(2.5), 2, 3),
                                ),
                            )
                            p_hit = T.if_then_else(
                                bkt_arr[k] == 0,
                                p_hit0,
                                T.if_then_else(
                                    bkt_arr[k] == 1,
                                    p_hit1,
                                    T.if_then_else(bkt_arr[k] == 2, p_hit2, p_hit3),
                                ),
                            )
                            ev[k] = S[k] * (T.float32(1.0) - pk) * p_hit
                            ru_arr[k] = runner_up_tokens[req, k]
                        else:
                            p_arr[k] = T.float32(0.0)
                            S[k + 1] = T.float32(0.0)
                            ev[k] = T.float32(-1.0)
                            ru_arr[k] = T.int64(-1)
                            bkt_arr[k] = 3
                        used[k] = 0

                    L = T.alloc_var(T.int32, init=T.max(0, T.min(dead_cut[b], nd)))
                    M = T.alloc_var(T.int32, init=0)
                    max_sel_k = T.alloc_var(T.int32, init=-1)
                    max_m = T.min(T.min(max_leaves, leaf_cap), nd - 1)

                    for _it in T.serial(max_leaves):
                        if (L > 0) & (M < max_m):
                            best_k = T.alloc_var(T.int32, init=-1)
                            best_ev = T.alloc_var(T.float32, init=tau_leaf)
                            for k in T.unroll(max_drafts):
                                if (k < L) & (used[k] == 0) & (ru_arr[k] >= 0):
                                    # Deterministic lower-k tie break via strict >.
                                    if (best_k < 0) & (ev[k] >= tau_leaf):
                                        best_k = k
                                        best_ev = ev[k]
                                    elif (best_k >= 0) & (ev[k] > best_ev):
                                        best_k = k
                                        best_ev = ev[k]
                            if best_k >= 0:
                                take_free = (L + M < nd) & (best_ev >= tau_free)
                                take_swap = (
                                    (not take_free)
                                    & (allow_swap != 0)
                                    & (L > best_k + 1)
                                    & (L - 1 > max_sel_k)
                                    & (best_ev > S[L] + swap_margin)
                                )
                                if take_free | take_swap:
                                    if take_swap:
                                        L = L - 1
                                    used[best_k] = 1
                                    sel_k[M] = best_k
                                    sel_swap[M] = T.if_then_else(take_swap, 1, 0)
                                    M = M + 1
                                    if best_k > max_sel_k:
                                        max_sel_k = best_k
                                else:
                                    used[best_k] = 2

                    # Anchor + main chain linear rows [verify_start .. verify_start + L].
                    for k in T.serial(L + 1):
                        row = verify_start + k
                        tree_depth[row] = row - q_start
                        tree_parent[row] = T.if_then_else(row == q_start, -1, row - 1)
                        tree_is_leaf[row] = T.uint8(0)
                        tree_leaf_slot_id[row] = -1
                        is_padding[row] = T.uint8(0)

                    # Leaves packed immediately after the live main chain.
                    base_depth = verify_start - q_start
                    anchor_pos = positions[verify_start]
                    for j in T.serial(M):
                        k = sel_k[j]
                        row = verify_start + L + 1 + j
                        input_ids[row] = T.cast(ru_arr[k], T.int32)
                        positions[row] = anchor_pos + T.cast(k + 1, T.int64)
                        is_padding[row] = T.uint8(0)
                        tree_depth[row] = base_depth + k + 1
                        tree_parent[row] = verify_start + k
                        tree_is_leaf[row] = T.uint8(1)
                        tree_leaf_slot_id[row] = b * max_leaves + j
                        tree_leaf_depth[b, j] = k
                        tree_leaf_row[b, j] = row
                        tree_leaf_token[b, j] = ru_arr[k]
                        if record_stats != 0:
                            T.atomic_add(stats[2 + sel_swap[j]], 1)
                            T.atomic_add(stats[16 + bkt_arr[k]], 1)

                    # Unused trailing slots in the request's verification block are padding.
                    for r in T.serial(verify_start + L + 1 + M, q_end):
                        is_padding[r] = T.uint8(1)
                        tree_depth[r] = 0
                        tree_parent[r] = -1
                        tree_is_leaf[r] = T.uint8(0)
                        tree_leaf_slot_id[r] = -1

                    tree_main_len[b] = L
                    tree_num_leaves[b] = M

    return pack_top2_tree


def pack_top2_tree_into(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    cu_num_logits: torch.Tensor,
    dead_cut: torch.Tensor,
    confidence: torch.Tensor,
    is_padding: torch.Tensor,
    state: TreeDecodeState,
    *,
    tau_leaf: float,
    tau_free: float | None = None,
    max_leaves: int | None = None,
    num_tokens_padded: int | None = None,
    allow_swap: bool = True,
    swap_margin: float = 0.0,
    p_hit: tuple[float, float, float, float] = _DEFAULT_P_HIT,
    record_stats: bool = False,
) -> None:
    """Pack runner-up leaves into each request's existing draft slots on device."""
    num_reqs = int(idx_mapping.shape[0])
    if num_reqs == 0:
        return
    idx_dtype = "int32" if idx_mapping.dtype == torch.int32 else "int64"
    cap = (
        state.max_leaves
        if max_leaves is None
        else min(int(max_leaves), state.max_leaves)
    )
    nt_pad = (
        int(state.tree_depth.shape[0])
        if num_tokens_padded is None
        else min(int(num_tokens_padded), int(state.tree_depth.shape[0]))
    )
    kernel = pack_top2_tree_kernel(
        state.num_speculative_steps, state.max_leaves, idx_dtype
    )
    kernel(
        input_ids,
        positions,
        idx_mapping,
        query_start_loc,
        seq_lens,
        prefill_len,
        cu_num_logits,
        dead_cut,
        confidence,
        state.runner_up_tokens,
        state.top2_margins,
        is_padding.view(torch.uint8),
        state.tree_depth,
        state.tree_parent,
        state.tree_is_leaf,
        state.tree_leaf_slot_id,
        state.tree_main_len,
        state.tree_num_leaves,
        state.tree_leaf_depth,
        state.tree_leaf_row,
        state.tree_leaf_token,
        state.stats,
        float(tau_leaf),
        float(tau_leaf if tau_free is None else tau_free),
        int(cap),
        nt_pad,
        1 if allow_swap else 0,
        float(swap_margin),
        float(p_hit[0]),
        float(p_hit[1]),
        float(p_hit[2]),
        float(p_hit[3]),
        1 if record_stats else 0,
    )


@tilelang.jit(pass_configs=_PASS)
def tree_greedy_rejection_kernel(
    width: int,
    drafts_dtype: str,
    ranks: int,
    pair_width: int,
    max_leaves: int = _MAX_LEAVES,
    idx_dtype: str = "int64",
    idx_offset: int = 1,
):
    """Exact greedy tree verifier reusing ``tilelang_sampling._first_keep_or_take``."""
    num_reqs = T.dynamic("num_reqs")
    out_cols = T.dynamic("out_cols")
    out_stride = T.dynamic("out_stride")
    rows = T.dynamic("rows")
    pairs_cols = T.dynamic("pairs_cols")
    pairs_stride = T.dynamic("pairs_stride")
    drafts_len = T.dynamic("drafts_len")
    cu_len = T.dynamic("cu_len")
    qsl_len = T.dynamic("qsl_len")
    req_meta_len = T.dynamic("req_meta_len")
    ru_rows, ru_cols = T.dynamic("ru_rows, ru_cols")
    ru_stride = T.dynamic("ru_stride")
    mg_rows, mg_cols = T.dynamic("mg_rows, mg_cols")
    mg_stride = T.dynamic("mg_stride")
    flags_len = T.dynamic("flags_len")
    span = max(ranks, 1)
    passes = (width + 31) // 32

    @T.prim_func
    def tree_greedy_rejection(
        sampled: T.StridedTensor((num_reqs, out_cols), (out_stride, 1), T.int64),
        num_sampled: T.Tensor((num_reqs,), T.int32),
        pairs: T.StridedTensor((rows, pairs_cols), (pairs_stride, 1), T.float32),
        draft_sampled: T.Tensor((drafts_len,), drafts_dtype),
        cu_num_logits: T.Tensor((cu_len,), T.int32),
        query_start_loc: T.Tensor((qsl_len,), T.int32),
        tree_main_len: T.Tensor((req_meta_len,), T.int32),
        tree_num_leaves: T.Tensor((req_meta_len,), T.int32),
        tree_leaf_depth: T.Tensor((req_meta_len, max_leaves), T.int32),
        tree_leaf_row: T.Tensor((req_meta_len, max_leaves), T.int32),
        tree_leaf_token: T.Tensor((req_meta_len, max_leaves), T.int64),
        tree_win_leaf: T.Tensor((req_meta_len,), T.int32),
        tree_win_src_row: T.Tensor((req_meta_len,), T.int32),
        tree_win_dst_row: T.Tensor((req_meta_len,), T.int32),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        runner_up_tokens: T.StridedTensor(
            (ru_rows, ru_cols), (ru_stride, 1), T.int64
        ),
        top2_margins: T.StridedTensor(
            (mg_rows, mg_cols), (mg_stride, 1), T.float32
        ),
        stats: T.Tensor((24,), T.int32),
        sink_flags: T.Tensor((flags_len,), T.int8),
        has_sink_flags: T.int32,
        record_stats: T.int32,
    ):
        with T.Kernel(num_reqs, threads=32) as req:
            T.import_source(_ts._HEADER)
            tx = T.get_thread_binding()
            targets = T.alloc_shared((width,), T.int64)
            drafts = T.alloc_shared((width,), T.int64)
            values = T.alloc_local((span,), T.float32)
            indices = T.alloc_local((span,), T.int32)
            best = T.alloc_local((1,), T.float32)
            best_index = T.alloc_local((1,), T.int32)
            accepted = T.alloc_local((1,), T.int32)
            verifying = T.alloc_local((1,), T.int32)
            start = T.alloc_var(T.int64, init=T.cast(cu_num_logits[req], T.int64))
            num_drafts = T.alloc_var(
                T.int64, init=T.cast(cu_num_logits[req + 1], T.int64) - start - 1
            )
            q_end = T.alloc_var(T.int64, init=T.cast(query_start_loc[req + 1], T.int64))
            verify_start = q_end - (num_drafts + 1)
            for p in T.unroll(passes):
                pos = p * 32 + tx
                if (pos < width) & (T.cast(pos, T.int64) <= num_drafts):
                    for k in tuple(range(ranks)):
                        values[k] = pairs[start + pos, pair_width * k]
                        indices[k] = T.cast(
                            pairs[start + pos, pair_width * k + idx_offset], T.int32
                        )
                    best[0] = values[0]
                    best_index[0] = indices[0]
                    for k in tuple(range(1, ranks)):
                        _ts._first_keep_or_take(
                            best, best_index, values[k], indices[k]
                        )
                    if span > ranks:
                        _ts._first_keep_or_take(
                            best, best_index, -T.infinity(T.float32), _ts._MASKED_INDEX
                        )
                    targets[pos] = T.cast(best_index[0], T.int64)
                    if T.cast(pos, T.int64) < num_drafts:
                        drafts[pos] = T.cast(draft_sampled[start + pos + 1], T.int64)
            T.sync_threads()
            if tx == 0:
                main_len = T.alloc_var(
                    T.int32,
                    init=T.max(0, T.min(tree_main_len[req], T.cast(num_drafts, T.int32))),
                )
                n_leaves = T.alloc_var(
                    T.int32, init=T.max(0, T.min(tree_num_leaves[req], max_leaves))
                )
                accepted[0] = 0
                verifying[0] = 1
                win_j = T.alloc_var(T.int32, init=-1)
                win_src = T.alloc_var(T.int32, init=-1)
                win_dst = T.alloc_var(T.int32, init=-1)
                out_count = T.alloc_var(T.int32, init=1)
                for i in tuple(range(width - 1)):
                    if (main_len > i) & (verifying[0] != 0):
                        if (targets[i] == drafts[i]) & (drafts[i] >= 0):
                            sampled[req, i] = drafts[i]
                            accepted[0] = accepted[0] + 1
                        else:
                            tgt = targets[i]
                            sampled[req, i] = tgt
                            verifying[0] = 0
                            out_count = i + 1
                            for j in T.unroll(max_leaves):
                                if (j < n_leaves) & (win_j < 0):
                                    if (tree_leaf_depth[req, j] == i) & (
                                        tree_leaf_token[req, j] == tgt
                                    ):
                                        lrow = tree_leaf_row[req, j]
                                        lpos = lrow - T.cast(verify_start, T.int32)
                                        not_sunk = (has_sink_flags == 0) | (
                                            (lrow >= 0)
                                            & (lrow < flags_len)
                                            & (sink_flags[T.max(0, T.min(lrow, flags_len - 1))] == T.int8(0))
                                        )
                                        if (
                                            not_sunk
                                            & (lpos >= 0)
                                            & (lpos < width)
                                            & (T.cast(lpos, T.int64) <= num_drafts)
                                        ):
                                            sampled[req, i + 1] = targets[lpos]
                                            out_count = i + 2
                                            win_j = j
                                            win_src = lrow
                                            win_dst = T.cast(verify_start, T.int32) + i + 1
                            if record_stats != 0:
                                req_slot = T.cast(idx_mapping[req], T.int64)
                                rm = top2_margins[req_slot, i]
                                ru_tok = runner_up_tokens[req_slot, i]
                                rbkt = T.if_then_else(
                                    rm < T.float32(0.5),
                                    0,
                                    T.if_then_else(
                                        rm < T.float32(1.5),
                                        1,
                                        T.if_then_else(rm < T.float32(2.5), 2, 3),
                                    ),
                                )
                                T.atomic_add(stats[5], 1)
                                T.atomic_add(stats[8 + rbkt], 1)
                                if i == 0:
                                    T.atomic_add(stats[6], 1)
                                    if ru_tok == tgt:
                                        T.atomic_add(stats[7], 1)
                                if ru_tok == tgt:
                                    T.atomic_add(stats[12 + rbkt], 1)
                                if win_j >= 0:
                                    T.atomic_add(stats[4], 1)
                                    T.atomic_add(stats[20 + rbkt], 1)
                if accepted[0] == main_len:
                    sampled[req, main_len] = targets[main_len]
                    out_count = main_len + 1
                num_sampled[req] = out_count
                tree_win_leaf[req] = win_j
                tree_win_src_row[req] = win_src
                tree_win_dst_row[req] = win_dst

    return tree_greedy_rejection


def tree_greedy_rejection_sample(
    pairs: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_speculative_steps: int,
    state: TreeDecodeState,
    pair_width: int = 4,
    idx_offset: int = 1,
    idx_mapping: torch.Tensor | None = None,
    sink_flags: torch.Tensor | None = None,
    record_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact greedy verification over the packed top-2 tree."""
    num_reqs = int(cu_num_logits.shape[0]) - 1
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    if num_reqs > 0:
        if pairs.shape[1] % pair_width:
            raise ValueError(
                f"{pairs.shape[1]} pair columns are not whole {pair_width}-column pairs"
            )
        if idx_mapping is None:
            idx_mapping = torch.arange(
                num_reqs, dtype=torch.int64, device=pairs.device
            )
        idx_dtype = "int32" if idx_mapping.dtype == torch.int32 else "int64"
        kernel = tree_greedy_rejection_kernel(
            num_speculative_steps + 1,
            _ts._DTYPES[draft_sampled.dtype],
            pairs.shape[1] // pair_width,
            pair_width,
            state.max_leaves,
            idx_dtype,
            int(idx_offset),
        )
        kernel(
            sampled,
            num_sampled,
            pairs,
            draft_sampled,
            cu_num_logits,
            query_start_loc,
            state.tree_main_len,
            state.tree_num_leaves,
            state.tree_leaf_depth,
            state.tree_leaf_row,
            state.tree_leaf_token,
            state.tree_win_leaf,
            state.tree_win_src_row,
            state.tree_win_dst_row,
            idx_mapping,
            state.runner_up_tokens,
            state.top2_margins,
            state.stats,
            state.tree_is_leaf[:1].view(torch.int8) if sink_flags is None else sink_flags,
            0 if sink_flags is None else 1,
            1 if record_stats else 0,
        )
    return sampled, num_sampled


@tilelang.jit(pass_configs=_PASS)
def compact_paged_records_kernel(page_size: int, record_bytes: int):
    """Copy winning leaf records into canonical paged slots (byte-exact)."""
    pages = T.dynamic("pages")
    page_cols = T.dynamic("page_cols")
    page_stride = T.dynamic("page_stride")
    slot_len = T.dynamic("slot_len")

    @T.prim_func
    def compact_paged_records(
        records: T.StridedTensor((pages, page_cols), (page_stride, 1), T.uint8),
        src_slots: T.Tensor((slot_len,), T.int32),
        dst_slots: T.Tensor((slot_len,), T.int32),
    ):
        with T.Kernel(slot_len, threads=_COMPACT_THREADS) as b:
            tx = T.get_thread_binding()
            src = src_slots[b]
            dst = dst_slots[b]
            if (src >= 0) & (dst >= 0) & (src != dst):
                sp = src // page_size
                so = (src % page_size) * record_bytes
                dp = dst // page_size
                do = (dst % page_size) * record_bytes
                for off in T.serial(tx, record_bytes, _COMPACT_THREADS):
                    records[dp, do + off] = records[sp, so + off]

    return compact_paged_records


def compact_paged_records(
    records: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    page_size: int,
    record_bytes: int,
    num_reqs: int,
) -> None:
    """Copy winning leaf cache records byte-for-byte into canonical slots."""
    if num_reqs <= 0:
        return
    view = records.view(torch.uint8)
    if view.dim() > 2:
        view = view.flatten(1)
    kernel = compact_paged_records_kernel(int(page_size), int(record_bytes))
    kernel(view, src_slots[:num_reqs], dst_slots[:num_reqs])


@tilelang.jit(pass_configs=_PASS)
def compact_rows_bf16_kernel(width: int):
    """Copy winning leaf hidden-state rows into canonical positions (bit-exact)."""
    rows = T.dynamic("rows")
    row_stride = T.dynamic("row_stride")
    idx_len = T.dynamic("idx_len")

    @T.prim_func
    def compact_rows_bf16(
        tensor: T.StridedTensor((rows, width), (row_stride, 1), T.bfloat16),
        src_rows: T.Tensor((idx_len,), T.int32),
        dst_rows: T.Tensor((idx_len,), T.int32),
    ):
        with T.Kernel(idx_len, threads=_COMPACT_THREADS) as b:
            tx = T.get_thread_binding()
            src = src_rows[b]
            dst = dst_rows[b]
            if (src >= 0) & (dst >= 0) & (src != dst):
                for c in T.serial(tx, width, _COMPACT_THREADS):
                    tensor[dst, c] = tensor[src, c]

    return compact_rows_bf16


def compact_rows_bf16(
    tensor: torch.Tensor,
    src_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    num_reqs: int,
) -> None:
    """Copy winning leaf rows into canonical positions for aux hidden states."""
    if num_reqs <= 0:
        return
    kernel = compact_rows_bf16_kernel(int(tensor.shape[1]))
    kernel(tensor, src_rows[:num_reqs], dst_rows[:num_reqs])




@tilelang.jit(pass_configs=_PASS)
def reset_linear_tree_kernel():
    """Reset tree metadata to linear chain for non-tree steps (zero host sync)."""
    starts_len = T.dynamic("starts_len")
    tok_len = T.dynamic("tok_len")
    req_len = T.dynamic("req_len")

    @T.prim_func
    def reset_linear_tree(
        query_start_loc: T.Tensor((starts_len,), T.int32),
        tree_depth: T.Tensor((tok_len,), T.int32),
        tree_parent: T.Tensor((tok_len,), T.int32),
        tree_is_leaf: T.Tensor((tok_len,), T.uint8),
        tree_leaf_slot_id: T.Tensor((tok_len,), T.int32),
        tree_main_len: T.Tensor((req_len,), T.int32),
        tree_num_leaves: T.Tensor((req_len,), T.int32),
        num_reqs: T.int32,
        num_tokens: T.int32,
        num_tokens_padded: T.int32,
    ):
        with T.Kernel(num_reqs + 1, threads=32) as b:
            tx = T.get_thread_binding()
            if b == num_reqs:
                tail_end = T.min(num_tokens_padded, tok_len)
                for r in T.serial(num_tokens + tx, tail_end, 32):
                    tree_depth[r] = 0
                    tree_parent[r] = -1
                    tree_is_leaf[r] = T.uint8(0)
                    tree_leaf_slot_id[r] = -1
            else:
                q_start = query_start_loc[b]
                q_end = T.min(query_start_loc[b + 1], tok_len)
                for t in T.serial(q_start + tx, q_end, 32):
                    tree_depth[t] = t - q_start
                    tree_parent[t] = T.if_then_else(t == q_start, -1, t - 1)
                    tree_is_leaf[t] = T.uint8(0)
                    tree_leaf_slot_id[t] = -1
                if tx == 0:
                    tree_main_len[b] = 0
                    tree_num_leaves[b] = 0

    return reset_linear_tree


def reset_linear_tree(
    query_start_loc: torch.Tensor,
    state: TreeDecodeState,
    num_reqs: int,
    num_tokens: int,
    num_tokens_padded: int,
) -> None:
    """Populate linear tree buffers for non-tree steps (CUDA-graph safe)."""
    if num_reqs <= 0:
        return
    nt_pad = min(int(num_tokens_padded), int(state.tree_depth.shape[0]))
    nt = min(int(num_tokens), nt_pad)
    reset_linear_tree_kernel()(
        query_start_loc,
        state.tree_depth,
        state.tree_parent,
        state.tree_is_leaf,
        state.tree_leaf_slot_id,
        state.tree_main_len,
        state.tree_num_leaves,
        int(num_reqs),
        nt,
        nt_pad,
    )


@tilelang.jit(pass_configs=_PASS)
def compact_paged_records_by_row_kernel(page_size: int, record_bytes: int):
    """Copy winning leaf records resolving src/dst slots from row arrays on device."""
    pages = T.dynamic("pages")
    page_cols = T.dynamic("page_cols")
    page_stride = T.dynamic("page_stride", "int64")
    req_len = T.dynamic("req_len")
    src_tok_len = T.dynamic("src_tok_len")
    dst_tok_len = T.dynamic("dst_tok_len")

    @T.prim_func
    def compact_paged_records_by_row(
        records: T.StridedTensor((pages, page_cols), (page_stride, 1), T.uint8),
        win_src_row: T.Tensor((req_len,), T.int32),
        win_dst_row: T.Tensor((req_len,), T.int32),
        self_slot_per_tok: T.Tensor((src_tok_len,), T.int32),
        dst_slot_per_tok: T.Tensor((dst_tok_len,), T.int64),
    ):
        with T.Kernel(req_len, threads=_COMPACT_THREADS) as b:
            tx = T.get_thread_binding()
            sr = win_src_row[b]
            dr = win_dst_row[b]
            if (sr >= 0) & (dr >= 0) & (sr < src_tok_len) & (dr < dst_tok_len):
                src = T.Cast(T.int64, self_slot_per_tok[sr])
                dst = dst_slot_per_tok[dr]
                if (src >= 0) & (dst >= 0) & (src != dst):
                    sp = src // page_size
                    so = (src % page_size) * record_bytes
                    dp = dst // page_size
                    do = (dst % page_size) * record_bytes
                    for off in T.serial(tx, record_bytes, _COMPACT_THREADS):
                        records[dp, do + off] = records[sp, so + off]

    return compact_paged_records_by_row


def compact_paged_records_by_row(
    records: torch.Tensor,
    win_src_row: torch.Tensor,
    win_dst_row: torch.Tensor,
    self_slot_per_tok: torch.Tensor,
    dst_slot_per_tok: torch.Tensor,
    page_size: int,
    record_bytes: int,
    num_reqs: int,
) -> None:
    """Copy winning leaf cache records byte-for-byte resolving slots on device."""
    if num_reqs <= 0:
        return
    view = records.view(torch.uint8)
    if view.dim() > 2:
        view = view.flatten(1)
    compact_paged_records_by_row_kernel(int(page_size), int(record_bytes))(
        view,
        win_src_row[:num_reqs],
        win_dst_row[:num_reqs],
        self_slot_per_tok,
        dst_slot_per_tok,
    )


@tilelang.jit(pass_configs=_PASS)
def compact_indexer_k_records_by_row_kernel(page_size: int):
    """Copy winning leaf planar indexer K record (64B E2M1 + 4B UE8M0 scale)."""
    pages = T.dynamic("pages")
    page_cols = T.dynamic("page_cols")
    page_stride = T.dynamic("page_stride", "int64")
    req_len = T.dynamic("req_len")
    src_tok_len = T.dynamic("src_tok_len")
    dst_tok_len = T.dynamic("dst_tok_len")
    scale_base = page_size * 64

    @T.prim_func
    def compact_indexer_k_records_by_row(
        k_pool: T.StridedTensor((pages, page_cols), (page_stride, 1), T.uint8),
        win_src_row: T.Tensor((req_len,), T.int32),
        win_dst_row: T.Tensor((req_len,), T.int32),
        self_slot_per_tok: T.Tensor((src_tok_len,), T.int32),
        dst_slot_per_tok: T.Tensor((dst_tok_len,), T.int64),
    ):
        with T.Kernel(req_len, threads=64) as b:
            tx = T.get_thread_binding()
            sr = win_src_row[b]
            dr = win_dst_row[b]
            if (sr >= 0) & (dr >= 0) & (sr < src_tok_len) & (dr < dst_tok_len):
                src = T.Cast(T.int64, self_slot_per_tok[sr])
                dst = dst_slot_per_tok[dr]
                if (src >= 0) & (dst >= 0) & (src != dst):
                    sp = src // page_size
                    soff = src % page_size
                    dp = dst // page_size
                    doff = dst % page_size
                    k_pool[dp, doff * 64 + tx] = k_pool[sp, soff * 64 + tx]
                    if tx < 4:
                        k_pool[dp, scale_base + doff * 4 + tx] = k_pool[
                            sp, scale_base + soff * 4 + tx
                        ]

    return compact_indexer_k_records_by_row


def compact_indexer_k_records_by_row(
    k_pool: torch.Tensor,
    win_src_row: torch.Tensor,
    win_dst_row: torch.Tensor,
    self_slot_per_tok: torch.Tensor,
    dst_slot_per_tok: torch.Tensor,
    page_size: int,
    num_reqs: int,
) -> None:
    """Copy winning leaf planar MXFP4 indexer K + UE8M0 scale byte-for-byte."""
    if num_reqs <= 0:
        return
    view = k_pool.view(torch.uint8)
    if view.dim() > 2:
        view = view.flatten(1)
    compact_indexer_k_records_by_row_kernel(int(page_size))(
        view,
        win_src_row[:num_reqs],
        win_dst_row[:num_reqs],
        self_slot_per_tok,
        dst_slot_per_tok,
    )




@tilelang.jit(pass_configs=_PASS)
def compact_sink_state_kernel():
    """Copy winning leaf sink flag/value from win_src_row to win_dst_row (exact)."""
    req_len = T.dynamic("req_len")
    flags_len = T.dynamic("flags_len")
    vals_len = T.dynamic("vals_len")

    @T.prim_func
    def compact_sink_state(
        flags: T.Tensor((flags_len,), T.int8),
        values: T.Tensor((vals_len,), T.float32),
        win_src_row: T.Tensor((req_len,), T.int32),
        win_dst_row: T.Tensor((req_len,), T.int32),
        has_values: T.int32,
    ):
        with T.Kernel(req_len, threads=1) as b:
            sr = win_src_row[b]
            dr = win_dst_row[b]
            if (sr >= 0) & (dr >= 0) & (sr != dr) & (sr < flags_len) & (dr < flags_len):
                flags[dr] = flags[sr]
                if (has_values != 0) & (sr < vals_len) & (dr < vals_len):
                    values[dr] = values[sr]

    return compact_sink_state


def compact_sink_state(
    flags: torch.Tensor,
    values: torch.Tensor | None,
    win_src_row: torch.Tensor,
    win_dst_row: torch.Tensor,
    num_reqs: int,
) -> None:
    """Copy winning leaf sink flag (and optional row value) into canonical row."""
    if num_reqs <= 0:
        return
    has_vals = 1 if values is not None else 0
    vals_arg = (
        values
        if values is not None
        else win_src_row[:1].view(torch.float32)
    )
    compact_sink_state_kernel()(
        flags,
        vals_arg,
        win_src_row[:num_reqs],
        win_dst_row[:num_reqs],
        has_vals,
    )


@tilelang.jit(pass_configs=_PASS)
def compact_rows_f32_kernel():
    """Copy winning leaf FP32 rows (e.g. sink residual columns) into canonical rows."""
    rows = T.dynamic("rows")
    cols = T.dynamic("cols")
    row_stride = T.dynamic("row_stride", "int64")
    idx_len = T.dynamic("idx_len")

    @T.prim_func
    def compact_rows_f32(
        tensor: T.StridedTensor((rows, cols), (row_stride, 1), T.float32),
        src_rows: T.Tensor((idx_len,), T.int32),
        dst_rows: T.Tensor((idx_len,), T.int32),
    ):
        with T.Kernel(idx_len, threads=32) as b:
            tx = T.get_thread_binding()
            src = src_rows[b]
            dst = dst_rows[b]
            if (src >= 0) & (dst >= 0) & (src != dst) & (src < rows) & (dst < rows):
                for c in T.serial(tx, cols, 32):
                    tensor[dst, c] = tensor[src, c]

    return compact_rows_f32


def compact_rows_f32(
    tensor: torch.Tensor,
    src_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    num_reqs: int,
) -> None:
    """Copy winning leaf FP32 rows into canonical positions (exact)."""
    if num_reqs <= 0 or tensor.numel() == 0:
        return
    compact_rows_f32_kernel()(tensor, src_rows[:num_reqs], dst_rows[:num_reqs])




@tilelang.jit(pass_configs=_PASS)
def compact_all_caches_by_row_kernel():
    """Fused multi-target paged KV / indexer K compaction in one kernel launch."""
    num_targets = T.dynamic("num_targets")
    req_len = T.dynamic("req_len")

    @T.prim_func
    def compact_all_caches_by_row(
        cache_ptrs: T.Tensor((num_targets,), T.ptr),
        page_strides: T.Tensor((num_targets,), T.int64),
        self_slot_ptrs: T.Tensor((num_targets,), T.ptr),
        dst_slot_ptrs: T.Tensor((num_targets,), T.ptr),
        self_slot_lens: T.Tensor((num_targets,), T.int32),
        dst_slot_lens: T.Tensor((num_targets,), T.int32),
        page_sizes: T.Tensor((num_targets,), T.int32),
        rec_bytes: T.Tensor((num_targets,), T.int32),
        kinds: T.Tensor((num_targets,), T.int32),
        win_src_row: T.Tensor((req_len,), T.int32),
        win_dst_row: T.Tensor((req_len,), T.int32),
    ):
        with T.Kernel(num_targets, req_len, threads=_COMPACT_THREADS) as (t, b):
            tx = T.get_thread_binding()
            sr = win_src_row[b]
            dr = win_dst_row[b]
            if (sr >= 0) & (dr >= 0):
                slen = self_slot_lens[t]
                dlen = dst_slot_lens[t]
                if (sr < slen) & (dr < dlen):
                    self_slots = T.make_tensor(self_slot_ptrs[t], (_SPAN,), T.int32)
                    dst_slots = T.make_tensor(dst_slot_ptrs[t], (_SPAN,), T.int64)
                    src = T.Cast(T.int64, self_slots[sr])
                    dst = dst_slots[dr]
                    if (src >= 0) & (dst >= 0) & (src != dst):
                        ps = T.Cast(T.int64, page_sizes[t])
                        stride = page_strides[t]
                        sp = T.truncdiv(src, ps)
                        soff = T.truncmod(src, ps)
                        dp = T.truncdiv(dst, ps)
                        doff = T.truncmod(dst, ps)
                        kind = kinds[t]
                        if kind == 2:
                            # Fast 4-byte aligned contiguous paged copy (528B, 288B, 4096B).
                            rb_w = T.truncdiv(T.Cast(T.int64, rec_bytes[t]), 4)
                            stride_w = T.truncdiv(stride, 4)
                            src_base = sp * stride_w + soff * rb_w
                            dst_base = dp * stride_w + doff * rb_w
                            buf32 = T.make_tensor(cache_ptrs[t], (_SPAN,), T.int32)
                            for off in T.serial(tx, rb_w, _COMPACT_THREADS):
                                buf32[dst_base + off] = buf32[src_base + off]
                        elif kind == 0:
                            # Arbitrary-byte contiguous paged fallback.
                            rb = T.Cast(T.int64, rec_bytes[t])
                            src_base = sp * stride + soff * rb
                            dst_base = dp * stride + doff * rb
                            buf8 = T.make_tensor(cache_ptrs[t], (_SPAN,), T.uint8)
                            for off in T.serial(tx, rb, _COMPACT_THREADS):
                                buf8[dst_base + off] = buf8[src_base + off]
                        else:
                            # kind == 1: planar MXFP4 indexer K (64B E2M1 + 4B UE8M0 scale at ps * 64).
                            scale_base = ps * 64
                            src_p = sp * stride
                            dst_p = dp * stride
                            buf8 = T.make_tensor(cache_ptrs[t], (_SPAN,), T.uint8)
                            if tx < 64:
                                buf8[dst_p + doff * 64 + tx] = buf8[
                                    src_p + soff * 64 + tx
                                ]
                            if tx < 4:
                                buf8[dst_p + scale_base + doff * 4 + tx] = buf8[
                                    src_p + scale_base + soff * 4 + tx
                                ]

    return compact_all_caches_by_row


def compact_all_caches_by_row(
    cache_ptrs: torch.Tensor,
    page_strides: torch.Tensor,
    self_slot_ptrs: torch.Tensor,
    dst_slot_ptrs: torch.Tensor,
    self_slot_lens: torch.Tensor,
    dst_slot_lens: torch.Tensor,
    page_sizes: torch.Tensor,
    rec_bytes: torch.Tensor,
    kinds: torch.Tensor,
    win_src_row: torch.Tensor,
    win_dst_row: torch.Tensor,
    num_reqs: int,
    kernel=None,
) -> None:
    """Compact all KV / indexer-K caches in a single TileLang kernel launch."""
    if num_reqs <= 0 or cache_ptrs.shape[0] == 0:
        return
    fn = compact_all_caches_by_row_kernel() if kernel is None else kernel
    fn(
        cache_ptrs,
        page_strides,
        self_slot_ptrs,
        dst_slot_ptrs,
        self_slot_lens,
        dst_slot_lens,
        page_sizes,
        rec_bytes,
        kinds,
        win_src_row[:num_reqs],
        win_dst_row[:num_reqs],
    )


@tilelang.jit(pass_configs=_PASS)
def compact_rows_bf16_batch_kernel():
    """Bit-exact batched BF16 row compaction across multiple tensors in one launch."""
    num_tensors = T.dynamic("num_tensors")
    req_len = T.dynamic("req_len")

    @T.prim_func
    def compact_rows_bf16_batch(
        tensor_ptrs: T.Tensor((num_tensors,), T.ptr),
        row_strides: T.Tensor((num_tensors,), T.int64),
        row_counts: T.Tensor((num_tensors,), T.int32),
        widths: T.Tensor((num_tensors,), T.int32),
        aligned32: T.Tensor((num_tensors,), T.int32),
        win_src_row: T.Tensor((req_len,), T.int32),
        win_dst_row: T.Tensor((req_len,), T.int32),
    ):
        with T.Kernel(num_tensors, req_len, threads=_COMPACT_THREADS) as (t, b):
            tx = T.get_thread_binding()
            sr = win_src_row[b]
            dr = win_dst_row[b]
            if (sr >= 0) & (dr >= 0) & (sr != dr):
                rc = row_counts[t]
                if (sr < rc) & (dr < rc):
                    stride = row_strides[t]
                    width = widths[t]
                    if aligned32[t] != 0:
                        w32 = T.truncdiv(T.Cast(T.int64, width), 2)
                        s32 = T.truncdiv(stride, 2)
                        src_base = T.Cast(T.int64, sr) * s32
                        dst_base = T.Cast(T.int64, dr) * s32
                        buf32 = T.make_tensor(tensor_ptrs[t], (_SPAN,), T.int32)
                        for off in T.serial(tx, w32, _COMPACT_THREADS):
                            buf32[dst_base + off] = buf32[src_base + off]
                    else:
                        w16 = T.Cast(T.int64, width)
                        src_base = T.Cast(T.int64, sr) * stride
                        dst_base = T.Cast(T.int64, dr) * stride
                        buf16 = T.make_tensor(tensor_ptrs[t], (_SPAN,), T.int16)
                        for off in T.serial(tx, w16, _COMPACT_THREADS):
                            buf16[dst_base + off] = buf16[src_base + off]

    return compact_rows_bf16_batch


def compact_rows_bf16_batch(
    tensors: list[torch.Tensor],
    src_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    num_reqs: int,
    cache: dict | None = None,
) -> None:
    """Compact multiple 2D BF16 tensors bit-for-bit in a single kernel launch."""
    if num_reqs <= 0 or not tensors:
        return
    valid = [t for t in tensors if t is not None and t.numel() > 0]
    if not valid:
        return
    key = tuple(
        (int(t.data_ptr()), int(t.stride(0)), int(t.shape[0]), int(t.shape[1]))
        for t in valid
    )
    entry = cache.get(key) if cache is not None else None
    if entry is None:
        device = valid[0].device
        ptrs = torch.tensor([k[0] for k in key], dtype=torch.int64, device=device)
        strides = torch.tensor([k[1] for k in key], dtype=torch.int64, device=device)
        counts = torch.tensor([k[2] for k in key], dtype=torch.int32, device=device)
        widths = torch.tensor([k[3] for k in key], dtype=torch.int32, device=device)
        align = torch.tensor(
            [
                1 if (k[0] % 4 == 0 and k[1] % 2 == 0 and k[3] % 2 == 0) else 0
                for k in key
            ],
            dtype=torch.int32,
            device=device,
        )
        fn = compact_rows_bf16_batch_kernel()
        entry = (fn, ptrs, strides, counts, widths, align)
        if cache is not None:
            cache[key] = entry
    fn, ptrs, strides, counts, widths, align = entry
    fn(ptrs, strides, counts, widths, align, src_rows[:num_reqs], dst_rows[:num_reqs])


@tilelang.jit(pass_configs=_PASS)
def scatter_top2_buffers_kernel(max_drafts: int, idx_dtype: str = "int64"):
    """Zero-alloc scatter of runner-up tokens and top-2 margins into request slots."""
    dst_rows = T.dynamic("dst_rows")
    src_rows = T.dynamic("src_rows")
    src_mg_len = T.dynamic("src_mg_len")
    req_len = T.dynamic("req_len")

    @T.prim_func
    def scatter_top2_buffers(
        dst_ru: T.Tensor((dst_rows, max_drafts), T.int64),
        dst_mg: T.Tensor((dst_rows, max_drafts), T.float32),
        src_ru: T.Tensor((src_rows, max_drafts), T.int64),
        src_mg: T.Tensor((src_mg_len,), T.float32),
        idx_mapping: T.Tensor((req_len,), idx_dtype),
        src_mg_stride: T.int32,
        active_spec: T.int32,
        has_top2: T.int32,
    ):
        with T.Kernel(req_len, threads=32) as b:
            tx = T.get_thread_binding()
            if tx == 0:
                req = T.Cast(T.int32, idx_mapping[b])
                if (req >= 0) & (req < dst_rows):
                    for k in T.unroll(max_drafts):
                        if (has_top2 != 0) & (k < active_spec):
                            dst_ru[req, k] = src_ru[b, k]
                            dst_mg[req, k] = src_mg[b * src_mg_stride + k]
                        else:
                            dst_ru[req, k] = T.int64(-1)
                            dst_mg[req, k] = T.float32(1e6)

    return scatter_top2_buffers


def scatter_top2_buffers(
    dst_ru: torch.Tensor,
    dst_mg: torch.Tensor,
    src_ru: torch.Tensor,
    src_mg: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_reqs: int,
    active_spec: int,
    has_top2: bool,
) -> None:
    """Scatter draft runner-up tokens and margins in one zero-allocation launch."""
    if num_reqs <= 0:
        return
    max_drafts = int(dst_ru.shape[1])
    src_mg_stride = int(src_mg.shape[1])
    idx_dtype = "int32" if idx_mapping.dtype == torch.int32 else "int64"
    scatter_top2_buffers_kernel(max_drafts, idx_dtype)(
        dst_ru,
        dst_mg,
        src_ru,
        src_mg.reshape(-1),
        idx_mapping[:num_reqs],
        src_mg_stride,
        int(active_spec),
        1 if has_top2 else 0,
    )




@tilelang.jit(pass_configs=_PASS)
def mask_tree_sink_flags_kernel():
    """Mask padding rows in-place and write leaf-cleared cut flags in one launch."""
    n = T.dynamic("n")
    pad_len = T.dynamic("pad_len")
    leaf_len = T.dynamic("leaf_len")
    cut_len = T.dynamic("cut_len")

    @T.prim_func
    def mask_tree_sink_flags(
        sink_flags: T.Tensor((n,), T.int8),
        is_padding: T.Tensor((pad_len,), T.uint8),
        tree_is_leaf: T.Tensor((leaf_len,), T.uint8),
        out_cut_flags: T.Tensor((cut_len,), T.int8),
    ):
        with T.Kernel(T.ceildiv(n, 256), threads=256) as bx:
            tx = T.get_thread_binding()
            i = bx * 256 + tx
            if i < n:
                f = T.if_then_else(is_padding[i] != T.uint8(0), T.int8(0), sink_flags[i])
                sink_flags[i] = f
                out_cut_flags[i] = T.if_then_else(
                    tree_is_leaf[i] != T.uint8(0), T.int8(0), f
                )

    return mask_tree_sink_flags


def mask_tree_sink_flags(
    sink_flags: torch.Tensor,
    is_padding: torch.Tensor,
    tree_is_leaf: torch.Tensor,
    out_cut_flags: torch.Tensor,
) -> torch.Tensor:
    """In-place padding mask on ``sink_flags`` + leaf-cleared copy to ``out_cut_flags``."""
    n = int(sink_flags.shape[0])
    if n > 0:
        mask_tree_sink_flags_kernel()(
            sink_flags,
            is_padding.view(torch.uint8)[:n],
            tree_is_leaf[:n],
            out_cut_flags[:n],
        )
    return out_cut_flags[:n]


@tilelang.jit(pass_configs=_PASS)
def tree_greedy_rejection_fused_kernel(
    width: int,
    drafts_dtype: str,
    ranks: int,
    pair_width: int,
    max_leaves: int = _MAX_LEAVES,
    idx_dtype: str = "int64",
    idx_offset: int = 1,
    k: int = 0,
    num_alternates: int = 0,
):
    """Fused exact greedy tree verifier + token counting + optional sink alternates."""
    num_reqs = T.dynamic("num_reqs")
    out_cols = T.dynamic("out_cols")
    out_stride = T.dynamic("out_stride")
    rows = T.dynamic("rows")
    pairs_cols = T.dynamic("pairs_cols")
    pairs_stride = T.dynamic("pairs_stride")
    drafts_len = T.dynamic("drafts_len")
    cu_len = T.dynamic("cu_len")
    qsl_len = T.dynamic("qsl_len")
    req_meta_len = T.dynamic("req_meta_len")
    prefill_len_sz = T.dynamic("prefill_len_sz")
    ru_rows, ru_cols = T.dynamic("ru_rows, ru_cols")
    ru_stride = T.dynamic("ru_stride")
    mg_rows, mg_cols = T.dynamic("mg_rows, mg_cols")
    mg_stride = T.dynamic("mg_stride")
    flags_len = T.dynamic("flags_len")
    span = max(ranks, 1)
    passes = (width + 31) // 32
    with_alts = num_alternates > 0 and k > 0
    alt_cols = max(num_alternates, 1)
    candidates = ranks * k if with_alts else 0

    @T.prim_func
    def tree_greedy_rejection_fused(
        sampled: T.StridedTensor((num_reqs, out_cols), (out_stride, 1), T.int64),
        num_sampled: T.Tensor((num_reqs,), T.int32),
        num_rejected: T.Tensor((num_reqs,), T.int32),
        alternates: T.Tensor((num_reqs, alt_cols), T.int64),
        pairs: T.StridedTensor((rows, pairs_cols), (pairs_stride, 1), T.float32),
        draft_sampled: T.Tensor((drafts_len,), drafts_dtype),
        cu_num_logits: T.Tensor((cu_len,), T.int32),
        query_start_loc: T.Tensor((qsl_len,), T.int32),
        seq_lens: T.Tensor((num_reqs,), T.int32),
        prefill_len: T.Tensor((prefill_len_sz,), T.int32),
        tree_main_len: T.Tensor((req_meta_len,), T.int32),
        tree_num_leaves: T.Tensor((req_meta_len,), T.int32),
        tree_leaf_depth: T.Tensor((req_meta_len, max_leaves), T.int32),
        tree_leaf_row: T.Tensor((req_meta_len, max_leaves), T.int32),
        tree_leaf_token: T.Tensor((req_meta_len, max_leaves), T.int64),
        tree_win_leaf: T.Tensor((req_meta_len,), T.int32),
        tree_win_src_row: T.Tensor((req_meta_len,), T.int32),
        tree_win_dst_row: T.Tensor((req_meta_len,), T.int32),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        runner_up_tokens: T.StridedTensor(
            (ru_rows, ru_cols), (ru_stride, 1), T.int64
        ),
        top2_margins: T.StridedTensor(
            (mg_rows, mg_cols), (mg_stride, 1), T.float32
        ),
        stats: T.Tensor((24,), T.int32),
        sink_flags: T.Tensor((flags_len,), T.int8),
        has_sink_flags: T.int32,
        record_stats: T.int32,
    ):
        with T.Kernel(num_reqs, threads=32) as req:
            T.import_source(_ts._HEADER)
            tx = T.get_thread_binding()
            targets = T.alloc_shared((width,), T.int64)
            drafts = T.alloc_shared((width,), T.int64)
            s_bonus_row = T.alloc_shared((1,), T.int32)
            s_last = T.alloc_shared((1,), T.int64)
            values = T.alloc_local((span,), T.float32)
            indices = T.alloc_local((span,), T.int32)
            best = T.alloc_local((1,), T.float32)
            best_index = T.alloc_local((1,), T.int32)
            accepted = T.alloc_local((1,), T.int32)
            verifying = T.alloc_local((1,), T.int32)
            start = T.alloc_var(T.int64, init=T.cast(cu_num_logits[req], T.int64))
            num_drafts = T.alloc_var(
                T.int64, init=T.cast(cu_num_logits[req + 1], T.int64) - start - 1
            )
            q_end = T.alloc_var(T.int64, init=T.cast(query_start_loc[req + 1], T.int64))
            verify_start = q_end - (num_drafts + 1)
            for p in T.unroll(passes):
                pos = p * 32 + tx
                if (pos < width) & (T.cast(pos, T.int64) <= num_drafts):
                    for r_i in tuple(range(ranks)):
                        values[r_i] = pairs[start + pos, pair_width * r_i]
                        indices[r_i] = T.cast(
                            pairs[start + pos, pair_width * r_i + idx_offset], T.int32
                        )
                    best[0] = values[0]
                    best_index[0] = indices[0]
                    for r_i in tuple(range(1, ranks)):
                        _ts._first_keep_or_take(
                            best, best_index, values[r_i], indices[r_i]
                        )
                    if span > ranks:
                        _ts._first_keep_or_take(
                            best, best_index, -T.infinity(T.float32), _ts._MASKED_INDEX
                        )
                    targets[pos] = T.cast(best_index[0], T.int64)
                    if T.cast(pos, T.int64) < num_drafts:
                        drafts[pos] = T.cast(draft_sampled[start + pos + 1], T.int64)
            T.sync_threads()
            if tx == 0:
                main_len = T.alloc_var(
                    T.int32,
                    init=T.max(0, T.min(tree_main_len[req], T.cast(num_drafts, T.int32))),
                )
                n_leaves = T.alloc_var(
                    T.int32, init=T.max(0, T.min(tree_num_leaves[req], max_leaves))
                )
                accepted[0] = 0
                verifying[0] = 1
                win_j = T.alloc_var(T.int32, init=-1)
                win_src = T.alloc_var(T.int32, init=-1)
                win_dst = T.alloc_var(T.int32, init=-1)
                win_lpos = T.alloc_var(T.int32, init=-1)
                out_count = T.alloc_var(T.int32, init=1)
                for i in tuple(range(width - 1)):
                    if (main_len > i) & (verifying[0] != 0):
                        if (targets[i] == drafts[i]) & (drafts[i] >= 0):
                            sampled[req, i] = drafts[i]
                            accepted[0] = accepted[0] + 1
                        else:
                            tgt = targets[i]
                            sampled[req, i] = tgt
                            verifying[0] = 0
                            out_count = i + 1
                            for j in T.unroll(max_leaves):
                                if (j < n_leaves) & (win_j < 0):
                                    if (tree_leaf_depth[req, j] == i) & (
                                        tree_leaf_token[req, j] == tgt
                                    ):
                                        lrow = tree_leaf_row[req, j]
                                        lpos = lrow - T.cast(verify_start, T.int32)
                                        not_sunk = (has_sink_flags == 0) | (
                                            (lrow >= 0)
                                            & (lrow < flags_len)
                                            & (
                                                sink_flags[
                                                    T.max(0, T.min(lrow, flags_len - 1))
                                                ]
                                                == T.int8(0)
                                            )
                                        )
                                        if (
                                            not_sunk
                                            & (lpos >= 0)
                                            & (lpos < width)
                                            & (T.cast(lpos, T.int64) <= num_drafts)
                                        ):
                                            sampled[req, i + 1] = targets[lpos]
                                            out_count = i + 2
                                            win_j = j
                                            win_src = lrow
                                            win_dst = (
                                                T.cast(verify_start, T.int32) + i + 1
                                            )
                                            win_lpos = lpos
                            if record_stats != 0:
                                req_slot = T.cast(idx_mapping[req], T.int64)
                                rm = top2_margins[req_slot, i]
                                ru_tok = runner_up_tokens[req_slot, i]
                                rbkt = T.if_then_else(
                                    rm < T.float32(0.5),
                                    0,
                                    T.if_then_else(
                                        rm < T.float32(1.5),
                                        1,
                                        T.if_then_else(rm < T.float32(2.5), 2, 3),
                                    ),
                                )
                                T.atomic_add(stats[5], 1)
                                T.atomic_add(stats[8 + rbkt], 1)
                                if i == 0:
                                    T.atomic_add(stats[6], 1)
                                    if ru_tok == tgt:
                                        T.atomic_add(stats[7], 1)
                                if ru_tok == tgt:
                                    T.atomic_add(stats[12 + rbkt], 1)
                                if win_j >= 0:
                                    T.atomic_add(stats[4], 1)
                                    T.atomic_add(stats[20 + rbkt], 1)
                if accepted[0] == main_len:
                    sampled[req, main_len] = targets[main_len]
                    out_count = main_len + 1
                state_slot = idx_mapping[req]
                active = T.cast(seq_lens[req] >= prefill_len[state_slot], T.int32)
                final_sampled = active * out_count
                num_sampled[req] = final_sampled
                num_rejected[req] = active * (
                    T.cast(num_drafts + 1, T.int32) - out_count
                )
                tree_win_leaf[req] = win_j
                tree_win_src_row[req] = win_src
                tree_win_dst_row[req] = win_dst
                if with_alts:
                    last_pos = T.max(final_sampled - 1, 0)
                    bonus_lpos = T.if_then_else(win_j >= 0, win_lpos, last_pos)
                    s_bonus_row[0] = T.cast(start, T.int32) + bonus_lpos
                    s_last[0] = sampled[req, last_pos]
            if with_alts:
                T.sync_threads()
                picked = T.alloc_shared((alt_cols,), T.int32)
                take = T.alloc_local((1,), T.bool)
                bonus_row = T.alloc_var(T.int32, init=s_bonus_row[0])
                last = T.alloc_var(T.int64, init=s_last[0])
                for rank in T.unroll(num_alternates):
                    best[0] = -T.infinity(T.float32)
                    best_index[0] = _ts._NO_INDEX
                    for step in T.serial(T.ceildiv(candidates, 32)):
                        j = step * 32 + tx
                        if j < candidates:
                            val = pairs[bonus_row, (j // k) * 2 * k + j % k]
                            idx = T.cast(
                                pairs[bonus_row, (j // k) * 2 * k + k + j % k], T.int64
                            )
                            free = T.alloc_var(T.int32, init=1)
                            for r in T.serial(rank):
                                free = free & T.cast(picked[r] != j, T.int32)
                            score = T.if_then_else(
                                (idx == last) | T.isnan(val),
                                -T.infinity(T.float32),
                                val,
                            )
                            if free != 0:
                                _ts._ranks_above(best[0], best_index[0], score, j, take)
                                if take[0]:
                                    best[0] = score
                                    best_index[0] = j
                    _ts._exchange_best(best, best_index, take, 16)
                    _ts._exchange_best(best, best_index, take, 8)
                    _ts._exchange_best(best, best_index, take, 4)
                    _ts._exchange_best(best, best_index, take, 2)
                    _ts._exchange_best(best, best_index, take, 1)
                    if tx == 0:
                        picked[rank] = best_index[0]
                        if best[0] == -T.infinity(T.float32):
                            alternates[req, rank] = T.int64(-1)
                        else:
                            chosen = T.cast(
                                pairs[
                                    bonus_row,
                                    (best_index[0] // k) * 2 * k
                                    + k
                                    + best_index[0] % k,
                                ],
                                T.int64,
                            )
                            alternates[req, rank] = chosen
                    T.sync_threads()

    return tree_greedy_rejection_fused


def tree_greedy_rejection_sample_fused(
    pairs: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_speculative_steps: int,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    state: TreeDecodeState,
    idx_mapping: torch.Tensor,
    *,
    pair_width: int = 4,
    idx_offset: int = 1,
    k: int = 0,
    num_alternates: int = 0,
    sink_flags: torch.Tensor | None = None,
    record_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused exact greedy tree verification + token counting + optional alternates."""
    num_reqs = int(cu_num_logits.shape[0]) - 1
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    num_rejected = sampled.new_empty(num_reqs, dtype=torch.int32)
    with_alts = num_alternates > 0 and k > 0
    alternates = (
        sampled.new_empty(num_reqs, num_alternates, dtype=torch.int64)
        if with_alts
        else sampled.new_empty(num_reqs, 1, dtype=torch.int64)
    )
    if num_reqs > 0:
        if pairs.shape[1] % pair_width:
            raise ValueError(
                f"{pairs.shape[1]} pair columns are not whole {pair_width}-column pairs"
            )
        ranks = pairs.shape[1] // pair_width
        drafts_dtype = "int32" if draft_sampled.dtype == torch.int32 else "int64"
        idx_dtype = "int32" if idx_mapping.dtype == torch.int32 else "int64"
        kernel = tree_greedy_rejection_fused_kernel(
            num_speculative_steps + 1,
            drafts_dtype,
            ranks,
            pair_width,
            state.max_leaves,
            idx_dtype,
            int(idx_offset),
            int(k),
            int(num_alternates),
        )
        kernel(
            sampled,
            num_sampled,
            num_rejected,
            alternates,
            pairs,
            draft_sampled,
            cu_num_logits,
            query_start_loc,
            seq_lens[:num_reqs],
            prefill_len,
            state.tree_main_len,
            state.tree_num_leaves,
            state.tree_leaf_depth,
            state.tree_leaf_row,
            state.tree_leaf_token,
            state.tree_win_leaf,
            state.tree_win_src_row,
            state.tree_win_dst_row,
            idx_mapping[:num_reqs],
            state.runner_up_tokens,
            state.top2_margins,
            state.stats,
            state.tree_is_leaf[:1].view(torch.int8) if sink_flags is None else sink_flags,
            0 if sink_flags is None else 1,
            1 if record_stats else 0,
        )
    return sampled, num_sampled, num_rejected, (alternates if with_alts else None)


@tilelang.jit(pass_configs=_PASS)
def compact_post_verify_kernel(hidden_width: int):
    """Single-launch compaction of sample_hidden_states, sink state, and sink_cols."""
    h_rows = T.dynamic("h_rows")
    h_stride = T.dynamic("h_stride")
    flags_len = T.dynamic("flags_len")
    vals_len = T.dynamic("vals_len")
    sc_rows = T.dynamic("sc_rows")
    sc_cols = T.dynamic("sc_cols")
    sc_stride = T.dynamic("sc_stride")
    idx_len = T.dynamic("idx_len")

    @T.prim_func
    def compact_post_verify(
        hidden: T.StridedTensor((h_rows, hidden_width), (h_stride, 1), T.bfloat16),
        sink_flags: T.Tensor((flags_len,), T.int8),
        sink_values: T.Tensor((vals_len,), T.float32),
        sink_cols: T.StridedTensor((sc_rows, sc_cols), (sc_stride, 1), T.float32),
        src_rows: T.Tensor((idx_len,), T.int32),
        dst_rows: T.Tensor((idx_len,), T.int32),
        has_hidden: T.int32,
        has_sink: T.int32,
        has_sink_cols: T.int32,
    ):
        with T.Kernel(idx_len, threads=_COMPACT_THREADS) as b:
            tx = T.get_thread_binding()
            sr = src_rows[b]
            dr = dst_rows[b]
            if (sr >= 0) & (dr >= 0) & (sr != dr):
                if has_hidden != 0:
                    for c in T.serial(tx, hidden_width, _COMPACT_THREADS):
                        hidden[dr, c] = hidden[sr, c]
                if (has_sink != 0) & (tx == 0):
                    sink_flags[dr] = sink_flags[sr]
                    sink_values[dr] = sink_values[sr]
                if has_sink_cols != 0:
                    for c in T.serial(tx, sc_cols, _COMPACT_THREADS):
                        sink_cols[dr, c] = sink_cols[sr, c]

    return compact_post_verify


def compact_post_verify(
    sample_hidden_states: torch.Tensor | None,
    sink_flags: torch.Tensor | None,
    sink_row_values: torch.Tensor | None,
    sink_cols: torch.Tensor | None,
    src_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    num_reqs: int,
) -> None:
    """Compact sample_hidden_states, sink flags/values, and sink_cols in one launch."""
    if num_reqs <= 0:
        return
    has_hidden = (
        sample_hidden_states is not None
        and sample_hidden_states.dtype == torch.bfloat16
    )
    has_sink = sink_flags is not None and sink_row_values is not None
    has_sc = (
        sink_cols is not None
        and sink_cols.dim() == 2
        and sink_cols.dtype == torch.float32
    )
    if not (has_hidden or has_sink or has_sc):
        return
    assert has_hidden, "compact_post_verify expects bf16 sample_hidden_states"
    dev = sample_hidden_states.device
    dummy_flags = (
        sink_flags if has_sink else torch.empty((1,), dtype=torch.int8, device=dev)
    )
    dummy_vals = (
        sink_row_values
        if has_sink
        else torch.empty((1,), dtype=torch.float32, device=dev)
    )
    dummy_sc = (
        sink_cols if has_sc else torch.empty((1, 1), dtype=torch.float32, device=dev)
    )
    compact_post_verify_kernel(int(sample_hidden_states.shape[1]))(
        sample_hidden_states,
        dummy_flags,
        dummy_vals,
        dummy_sc,
        src_rows[:num_reqs],
        dst_rows[:num_reqs],
        1 if has_hidden else 0,
        1 if has_sink else 0,
        1 if has_sc else 0,
    )

__all__ = [
    "TreeDecodeConfig",
    "TreeDecodeState",
    "compact_all_caches_by_row",
    "compact_all_caches_by_row_kernel",
    "compact_indexer_k_records_by_row",
    "compact_indexer_k_records_by_row_kernel",
    "compact_paged_records",
    "compact_post_verify",
    "compact_post_verify_kernel",
    "mask_tree_sink_flags",
    "mask_tree_sink_flags_kernel",
    "tree_greedy_rejection_fused_kernel",
    "tree_greedy_rejection_sample_fused",
    "compact_paged_records_by_row",
    "compact_paged_records_by_row_kernel",
    "compact_paged_records_kernel",
    "compact_rows_bf16",
    "compact_rows_bf16_batch",
    "compact_rows_bf16_batch_kernel",
    "compact_rows_bf16_kernel",
    "compact_rows_f32",
    "compact_rows_f32_kernel",
    "compact_sink_state",
    "compact_sink_state_kernel",
    "pack_top2_tree_into",
    "pack_top2_tree_kernel",
    "reset_linear_tree",
    "reset_linear_tree_kernel",
    "scatter_top2_buffers",
    "scatter_top2_buffers_kernel",
    "tree_greedy_rejection_kernel",
    "tree_greedy_rejection_sample",
]
