# SPDX-License-Identifier: Apache-2.0
"""SM121 0-ULP GPU verification tests for DSpark top-2 speculative tree kernels."""

import pytest
import torch

from spark_ds41.sampling import tilelang_sampling as ts
from spark_ds41.spec_decode.top2_tree import (
    _DEFAULT_P_HIT,
    TreeDecodeState,
    compact_all_caches_by_row,
    compact_indexer_k_records_by_row,
    compact_paged_records,
    compact_paged_records_by_row,
    compact_rows_bf16,
    compact_rows_bf16_batch,
    compact_sink_state,
    pack_top2_tree_into,
    reset_linear_tree,
    scatter_top2_buffers,
    tree_greedy_rejection_sample,
)
from spark_ds41.tilelang import compress as tl_compress
from spark_ds41.tilelang import engram_hash as tl_engram
from spark_ds41.tilelang import indexer as tl_indexer
from spark_ds41.tilelang import metadata as tl_metadata
from spark_ds41.tilelang import sparse_mla as tl_sparse_mla


def _py_pack_ref(num_drafts, dead_cut, conf, margins, ru, tau_leaf, max_leaves=4):
    S = [1.0]
    for k in range(num_drafts):
        pk = max(0.0, min(1.0, float(conf[k])))
        S.append(S[-1] * pk)
    ev = []
    for k in range(num_drafts):
        pk = max(0.0, min(1.0, float(conf[k])))
        m = float(margins[k])
        p_hit = _DEFAULT_P_HIT[0] if m < 0.5 else (_DEFAULT_P_HIT[1] if m < 1.5 else (_DEFAULT_P_HIT[2] if m < 2.5 else _DEFAULT_P_HIT[3]))
        ev.append(S[k] * (1.0 - pk) * p_hit)
    L = max(1, min(int(dead_cut), num_drafts))
    used = [0] * num_drafts
    sel = []
    max_sel_k = -1
    max_m = min(max_leaves, num_drafts - 1)
    for _ in range(max_leaves):
        if len(sel) >= max_m:
            break
        best_k, best_ev = -1, tau_leaf
        for k in range(L):
            if used[k] == 0 and ru[k] >= 0:
                if best_k < 0 and ev[k] >= tau_leaf:
                    best_k, best_ev = k, ev[k]
                elif best_k >= 0 and ev[k] > best_ev:
                    best_k, best_ev = k, ev[k]
        if best_k < 0:
            break
        if L + len(sel) < num_drafts:
            used[best_k] = 1
            sel.append(best_k)
            max_sel_k = max(max_sel_k, best_k)
        elif L > best_k + 1 and L - 1 > max_sel_k and best_ev > S[L]:
            L -= 1
            used[best_k] = 1
            sel.append(best_k)
            max_sel_k = max(max_sel_k, best_k)
        else:
            used[best_k] = 2
    return L, sel


def test_pack_top2_tree_c1_and_c8():
    device = torch.device("cuda")
    torch.manual_seed(42)
    for num_reqs, tau in [(1, 0.35), (8, 0.15)]:
        n_spec = 5
        state = TreeDecodeState(num_reqs, num_reqs * 6, n_spec, device)
        # Req 0 is prefill when num_reqs == 8, rest are decode.
        seq_lens = torch.full((num_reqs,), 100, dtype=torch.int32, device=device)
        prefill_len = torch.full((num_reqs,), 10, dtype=torch.int32, device=device)
        if num_reqs == 8:
            seq_lens[0] = 5
        num_drafts_per = [5 if (i % 3 != 2) else 3 for i in range(num_reqs)]
        cu = [0]
        qsl = [0]
        for i, nd in enumerate(num_drafts_per):
            cu.append(cu[-1] + nd + 1)
            qsl.append(qsl[-1] + nd + 1)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
        qsl_t = torch.tensor(qsl, dtype=torch.int32, device=device)
        idx_map = torch.arange(num_reqs, dtype=torch.int64, device=device)
        input_ids = torch.arange(qsl[-1], dtype=torch.int32, device=device) + 1000
        positions = torch.arange(qsl[-1], dtype=torch.int64, device=device) + 100
        dead_cut = torch.tensor([min(nd, 4) if i % 2 == 0 else nd for i, nd in enumerate(num_drafts_per)], dtype=torch.int32, device=device)
        conf = torch.rand((num_reqs, n_spec), dtype=torch.float32, device=device) * 0.8 + 0.1
        margins = torch.rand((num_reqs, n_spec), dtype=torch.float32, device=device) * 3.0
        ru = torch.randint(10, 50000, (num_reqs, n_spec), dtype=torch.int64, device=device)
        state.runner_up_tokens.copy_(ru)
        state.top2_margins.copy_(margins)
        is_pad = torch.zeros(qsl[-1], dtype=torch.uint8, device=device)

        pack_top2_tree_into(
            input_ids, positions, idx_map, qsl_t, seq_lens, prefill_len, cu_t, dead_cut,
            conf, is_pad, state, tau_leaf=tau,
        )

        for b in range(num_reqs):
            nd = num_drafts_per[b]
            vs = qsl[b]
            if seq_lens[b].item() <= prefill_len[b].item():
                assert state.tree_main_len[b].item() == min(int(dead_cut[b].item()), nd)
                assert state.tree_num_leaves[b].item() == 0
                assert state.tree_is_leaf[vs : qsl[b + 1]].sum().item() == 0
                continue
            exp_L, exp_sel = _py_pack_ref(
                nd, dead_cut[b].item(), conf[b].tolist(), margins[b].tolist(), ru[b].tolist(), tau
            )
            got_L = state.tree_main_len[b].item()
            got_M = state.tree_num_leaves[b].item()
            assert got_L == exp_L, f"b={b} L {got_L} != {exp_L}"
            assert got_M == len(exp_sel), f"b={b} M {got_M} != {len(exp_sel)}"
            assert got_L + got_M <= nd <= n_spec
            for j, k in enumerate(exp_sel):
                assert 0 <= k < got_L
                lrow = vs + got_L + 1 + j
                assert state.tree_leaf_depth[b, j].item() == k
                assert state.tree_leaf_row[b, j].item() == lrow
                assert state.tree_leaf_token[b, j].item() == ru[b, k].item()
                assert input_ids[lrow].item() == ru[b, k].item()
                assert state.tree_depth[lrow].item() == k + 1
                assert state.tree_parent[lrow].item() == vs + k
                assert state.tree_is_leaf[lrow].item() == 1
                assert is_pad[lrow].item() == 0
            for r in range(vs + got_L + 1 + got_M, qsl[b + 1]):
                assert is_pad[r].item() == 1


def test_tree_greedy_rejection_sample_exact():
    device = torch.device("cuda")
    n_spec = 5
    ranks = 3
    pair_width = 4
    # 7 requests covering: main accept, main miss (no leaf), leaf wins at k=0,1,2,3,4
    num_reqs = 7
    state = TreeDecodeState(num_reqs, num_reqs * 6, n_spec, device)
    cu = torch.arange(num_reqs + 1, dtype=torch.int32, device=device) * 6
    qsl = cu.clone()
    pairs = torch.full((num_reqs * 6, ranks * pair_width), -1e9, dtype=torch.float32, device=device)
    drafts = torch.arange(num_reqs * 6, dtype=torch.int64, device=device) * 10 + 100

    def set_target(req, pos, tok, val=5.0, rank=1):
        row = req * 6 + pos
        pairs[row, rank * pair_width] = val
        pairs[row, rank * pair_width + 1] = float(tok)

    # req 0: all 5 main accepted -> emits bonus at pos 5
    state.tree_main_len[0] = 5
    state.tree_num_leaves[0] = 0
    for k in range(5):
        set_target(0, k, drafts[0 * 6 + k + 1].item())
    set_target(0, 5, 9990)

    # req 1: miss at k=1, no matching leaf -> emits 2 tokens
    state.tree_main_len[1] = 4
    state.tree_num_leaves[1] = 1
    state.tree_leaf_depth[1, 0] = 1
    state.tree_leaf_row[1, 0] = 1 * 6 + 5
    state.tree_leaf_token[1, 0] = 7777
    set_target(1, 0, drafts[1 * 6 + 1].item())
    set_target(1, 1, 8888)  # != 7777

    # reqs 2..6: leaf wins at depths 0, 1, 2, 3 (req 6 tests tie-break NaN/lower-idx parity)
    for req, k in [(2, 0), (3, 1), (4, 2), (5, 3)]:
        L = 4
        lrow = req * 6 + L + 1
        leaf_tok = 50000 + req
        bonus_tok = 60000 + req
        state.tree_main_len[req] = L
        state.tree_num_leaves[req] = 1
        state.tree_leaf_depth[req, 0] = k
        state.tree_leaf_row[req, 0] = lrow
        state.tree_leaf_token[req, 0] = leaf_tok
        for j in range(k):
            set_target(req, j, drafts[req * 6 + j + 1].item())
        set_target(req, k, leaf_tok)
        set_target(req, L + 1, bonus_tok)

    # req 6: exact tie across ranks (rank 2 has lower index -> wins)
    state.tree_main_len[6] = 3
    state.tree_num_leaves[6] = 1
    state.tree_leaf_depth[6, 0] = 0
    state.tree_leaf_row[6, 0] = 6 * 6 + 4
    state.tree_leaf_token[6, 0] = 42
    set_target(6, 0, 99, val=3.0, rank=0)
    set_target(6, 0, 42, val=3.0, rank=2)
    set_target(6, 4, 777, val=1.0, rank=1)

    sampled, num_sampled = tree_greedy_rejection_sample(
        pairs, drafts, cu, qsl, n_spec, state, pair_width=pair_width
    )

    assert num_sampled[0].item() == 6 and sampled[0, 5].item() == 9990
    assert state.tree_win_leaf[0].item() == -1
    assert num_sampled[1].item() == 2 and sampled[1, 1].item() == 8888
    assert state.tree_win_leaf[1].item() == -1
    for req, k in [(2, 0), (3, 1), (4, 2), (5, 3)]:
        assert num_sampled[req].item() == k + 2
        assert sampled[req, k].item() == 50000 + req
        assert sampled[req, k + 1].item() == 60000 + req
        assert state.tree_win_leaf[req].item() == 0
        assert state.tree_win_src_row[req].item() == req * 6 + 5
        assert state.tree_win_dst_row[req].item() == req * 6 + k + 1
    assert num_sampled[6].item() == 2
    assert sampled[6, 0].item() == 42 and sampled[6, 1].item() == 777


def test_engram_hash_tree_matches_linear_0ulp():
    device = torch.device("cuda")
    vocab = 1024
    layers = 2
    geo = tl_engram.build_geometry(layer_ids=(1, 14), base_table_size=10007, compressed_vocab_size=vocab)
    mult, primes, offsets = tl_engram.geometry_tensors(geo, device)
    tok_map = torch.arange(vocab, dtype=torch.int64, device=device)

    # Request 0: anchor=10, main=[11,12,13], leaves at depth 0 (tok=91), depth 1 (tok=92), depth 2 (tok=93)
    # Batch rows: [10, 11, 12, 13, 91, 92, 93]
    ids_tree = torch.tensor([10, 11, 12, 13, 91, 92, 93], dtype=torch.int32, device=device)
    starts_tree = torch.tensor([0, 7], dtype=torch.int32, device=device)
    history = torch.tensor([[7, 8, 9]], dtype=torch.int32, device=device)
    tree_depth = torch.tensor([0, 1, 2, 3, 1, 2, 3], dtype=torch.int32, device=device)
    out_tree = torch.empty((7, layers, 24), dtype=torch.int64, device=device)
    ns = torch.empty(1, dtype=torch.int32, device=device)
    nt = torch.empty(1, dtype=torch.int32, device=device)

    tl_engram.engram_hash(
        ids_tree, starts_tree, history, tok_map, mult, primes, offsets,
        out_tree, ns, nt, tree_depth=tree_depth,
    )

    # Linear reference for main chain
    ids_main = torch.tensor([10, 11, 12, 13], dtype=torch.int32, device=device)
    out_main = torch.empty((4, layers, 24), dtype=torch.int64, device=device)
    tl_engram.engram_hash(ids_main, torch.tensor([0, 4], dtype=torch.int32, device=device), history, tok_map, mult, primes, offsets, out_main, ns, nt)
    assert torch.equal(out_tree[:4], out_main)

    # Separate linear reference for each leaf path
    for leaf_row, seq in [
        (4, [10, 91]),
        (5, [10, 11, 92]),
        (6, [10, 11, 12, 93]),
    ]:
        ids_l = torch.tensor(seq, dtype=torch.int32, device=device)
        out_l = torch.empty((len(seq), layers, 24), dtype=torch.int64, device=device)
        tl_engram.engram_hash(ids_l, torch.tensor([0, len(seq)], dtype=torch.int32, device=device), history, tok_map, mult, primes, offsets, out_l, ns, nt)
        assert torch.equal(out_tree[leaf_row], out_l[-1]), f"leaf_row={leaf_row} mismatch"


def test_metadata_swa_and_idx_tree_matches_linear_0ulp():
    device = torch.device("cuda")
    page = 64
    window = 64
    starts = torch.tensor([0, 6], dtype=torch.int32, device=device)
    # p0 = 20 -> seq = 26
    seq = torch.tensor([26], dtype=torch.int32, device=device)
    table = torch.tensor([[3, 4]], dtype=torch.int32, device=device)
    input_slots = torch.arange(6, dtype=torch.int64, device=device)
    out_starts = torch.empty(2, dtype=torch.int32, device=device)
    req_pos = torch.empty(1, dtype=torch.int64, device=device)
    counts = torch.empty(2, dtype=torch.int32, device=device)
    positions = torch.empty(128, dtype=torch.int64, device=device)
    reqs = torch.empty(128, dtype=torch.int32, device=device)
    slots = torch.empty(128, dtype=torch.int64, device=device)
    visible = torch.empty(128, dtype=torch.int32, device=device)
    # Main len=3 (rows 0..3 -> depths 0..3), leaves at k=0 (depth=1, pos=21 odd) and k=1 (depth=2, pos=22 even)
    tree_depth = torch.tensor([0, 1, 2, 3, 1, 2], dtype=torch.int32, device=device)
    tree_is_leaf = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.uint8, device=device)
    tree_leaf_slot_id = torch.tensor([-1, -1, -1, -1, 4, 5], dtype=torch.int32, device=device)
    self_log = torch.full((6,), -1, dtype=torch.int32, device=device)
    self_slot = torch.full((6,), -1, dtype=torch.int32, device=device)

    # SWA (circular=True, ratio=1)
    tl_metadata.builder(
        starts, seq, table, input_slots, out_starts, req_pos, counts,
        positions, reqs, slots, visible, 1, 6, page=page, ratio=1, circular=True,
        tree_depth=tree_depth, tree_is_leaf=tree_is_leaf,
        tree_leaf_slot_id=tree_leaf_slot_id,
        tree_self_logical=self_log, tree_self_slot=self_slot, tree_scratch_page=-1,
    )
    # Leaf 4 (depth 1, pos 21) gets disjoint ring slot 3*64 + (20+4)%64 = 216
    assert positions[4].item() == 21 and slots[4].item() == 3 * 64 + 24
    assert positions[5].item() == 22 and slots[5].item() == 3 * 64 + 25
    assert self_slot[4].item() == 3 * 64 + 24 and self_slot[5].item() == 3 * 64 + 25
    # Verify SwaIndices overrides last slot for leaves
    swa = torch.full((6, window), -1, dtype=torch.int32, device=device)
    lengths = torch.empty(6, dtype=torch.int32, device=device)
    top_lengths = torch.empty(6, dtype=torch.int32, device=device)
    is_pad = torch.zeros(6, dtype=torch.uint8, device=device)
    tl_metadata.chunk(
        positions[:6], reqs[:6], table, swa, lengths, top_lengths, visible[:6],
        out_starts, req_pos, 0, 6, page=page, window=window, draft=False,
        is_padding=is_pad, self_slots=self_slot,
    )
    assert lengths[4].item() == 22 and swa[4, 21].item() == 3 * 64 + 24
    assert swa[4, 20].item() == 3 * 64 + 20  # parent token slot preserved!
    assert lengths[5].item() == 23 and swa[5, 22].item() == 3 * 64 + 25
    assert swa[5, 21].item() == 3 * 64 + 21  # parent token slot preserved!

    # IDX ratio=2 (circular=False, scratch_page=7)
    self_log.fill_(-1)
    self_slot.fill_(-1)
    tl_metadata.builder(
        starts, seq, table, input_slots, out_starts, req_pos, counts,
        positions, reqs, slots, visible, 1, 6, page=page, ratio=2, circular=False,
        tree_depth=tree_depth, tree_is_leaf=tree_is_leaf,
        tree_leaf_slot_id=tree_leaf_slot_id,
        tree_self_logical=self_log, tree_self_slot=self_slot, tree_scratch_page=7,
    )
    # Leaf 4 has pos=21 (odd -> emits logical 10 into scratch slot 7*64 + 4)
    assert positions[4].item() == 21 and slots[4].item() == 7 * 64 + 4
    assert self_log[4].item() == 10 and self_slot[4].item() == 7 * 64 + 4
    # Leaf 5 has pos=22 (even -> does not emit at ratio=2)
    assert positions[5].item() == 22 and slots[5].item() == -1
    assert self_log[5].item() == -1 and self_slot[5].item() == -1


def test_compress_ratio2_tree_matches_linear_0ulp():
    device = torch.device("cuda")
    torch.manual_seed(7)
    page = 64
    rows = 6
    # Anchor pos=20 (even): rows 0..3 -> pos 20,21,22,23; leaf 4 (parent=0, pos=21 odd); leaf 5 (parent=1, pos=22 even)
    values = torch.randn((rows, 512), dtype=torch.float32, device=device)
    gates = torch.randn((rows, 512), dtype=torch.float32, device=device)
    weight = torch.randn(512, dtype=torch.float32, device=device)
    starts = torch.tensor([0, 6], dtype=torch.int32, device=device)
    positions = torch.tensor([20], dtype=torch.int64, device=device)
    state_ids = torch.tensor([0], dtype=torch.int64, device=device)
    slots = torch.tensor([-1, 10, -1, 11, 70, -1], dtype=torch.int64, device=device)
    state_slots = torch.tensor([64 + 20, 64 + 21, 64 + 22, 64 + 23, 64 + 24, 64 + 25], dtype=torch.int64, device=device)
    counts = torch.tensor([6, 1], dtype=torch.int32, device=device)
    pv = torch.zeros((1, 512), dtype=torch.float32, device=device)
    pg = torch.zeros((1, 512), dtype=torch.float32, device=device)
    tags = torch.full((1,), -1, dtype=torch.int64, device=device)
    pool = torch.zeros((4, page * 1024), dtype=torch.float32, device=device)
    out_t = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
    em_t = torch.zeros(rows, dtype=torch.bool, device=device)
    ems_t = torch.zeros(rows, dtype=torch.int64, device=device)
    tree_parent = torch.tensor([-1, 0, 1, 2, 0, 1], dtype=torch.int32, device=device)
    tree_pos = torch.tensor([20, 21, 22, 23, 21, 22], dtype=torch.int64, device=device)

    tl_compress.compress(
        rows, 2, values, gates, weight, starts, positions, state_ids, slots, counts,
        out_t, em_t, ems_t, pending_values=pv, pending_gates=pg, tags=tags, pool=pool,
        state_slots=state_slots, page=page, tree_parent=tree_parent, tree_positions=tree_pos,
    )

    # Standalone linear run for [row 0, row 4] (pos 20, 21)
    v_ref = torch.stack([values[0], values[4]], dim=0)
    g_ref = torch.stack([gates[0], gates[4]], dim=0)
    out_r = torch.zeros((2, 512), dtype=torch.bfloat16, device=device)
    em_r = torch.zeros(2, dtype=torch.bool, device=device)
    ems_r = torch.zeros(2, dtype=torch.int64, device=device)
    pool_r = torch.zeros_like(pool)
    tl_compress.compress(
        2, 2, v_ref, g_ref, weight, torch.tensor([0, 2], dtype=torch.int32, device=device),
        positions, state_ids, torch.tensor([-1, 70], dtype=torch.int64, device=device),
        torch.tensor([2, 1], dtype=torch.int32, device=device),
        out_r, em_r, ems_r, pending_values=pv, pending_gates=pg, tags=tags, pool=pool_r,
        state_slots=torch.tensor([64 + 20, 64 + 21], dtype=torch.int64, device=device), page=page,
    )
    assert em_t[4].item() is True and ems_t[4].item() == 70
    assert em_t[5].item() is False
    assert torch.equal(out_t[4], out_r[1])


def test_sparse_mla_and_indexer_tree_matches_linear_0ulp():
    device = torch.device("cuda")
    torch.manual_seed(13)
    heads = 24
    swa_w = 128
    idx_w = 64
    idx_page = 64
    rows = 2  # row 0 = main, row 1 = leaf overriding logical pos 3 -> scratch slot 1*64 + 5

    q = torch.randn((rows, heads, 512), dtype=torch.bfloat16, device=device)
    swa_cache = torch.randint(0, 60, (4, 528), dtype=torch.uint8, device=device)
    idx_cache = torch.randint(0, 60, (4, idx_page * 288), dtype=torch.uint8, device=device)
    swa_idx = torch.full((rows, swa_w), -1, dtype=torch.int32, device=device)
    swa_idx[:, 0] = 1
    swa_len = torch.tensor([1, 1], dtype=torch.int32, device=device)
    idx_idx = torch.full((rows, idx_w), -1, dtype=torch.int32, device=device)
    idx_idx[:, :4] = torch.arange(4, dtype=torch.int32, device=device)
    idx_len = torch.tensor([4, 4], dtype=torch.int32, device=device)
    idx_pt = torch.full((rows, 2), 1, dtype=torch.int32, device=device)
    sinks = torch.zeros(heads, dtype=torch.float32, device=device)
    pos = torch.tensor([7, 7], dtype=torch.int64, device=device)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32, device=device)
    cos_sin[:, :32] = 1.0

    # Copy scratch slot (2*64+5) content into a clean page-1 copy for linear reference
    idx_cache_ref = idx_cache.clone()
    idx_cache_ref[1, 3 * 288 : 4 * 288] = idx_cache[2, 5 * 288 : 6 * 288]

    plan_tree = tl_sparse_mla.SparseMlaV41Plan(
        heads, swa_w, idx_w, idx_page, max_rows=8, emit_mxfp8=False, use_tree=True
    )
    plan_ref = tl_sparse_mla.SparseMlaV41Plan(
        heads, swa_w, idx_w, idx_page, max_rows=8, emit_mxfp8=False, use_tree=False
    )
    out_tree = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
    out_ref = torch.empty((1, heads, 512), dtype=torch.bfloat16, device=device)
    self_log = torch.tensor([-1, 3], dtype=torch.int32, device=device)
    self_slot = torch.tensor([-1, 2 * idx_page + 5], dtype=torch.int32, device=device)

    plan_tree.run(
        q, swa_cache, swa_idx, swa_len, sinks, pos, cos_sin, out_tree,
        idx_cache=idx_cache, idx_indices=idx_idx, idx_lengths=idx_len, idx_page_table=idx_pt,
        tree_self_logical=self_log, tree_self_idx_slot=self_slot,
    )
    plan_ref.run(
        q[1:2], swa_cache, swa_idx[1:2], swa_len[1:2], sinks, pos[1:2], cos_sin, out_ref,
        idx_cache=idx_cache_ref, idx_indices=idx_idx[1:2], idx_lengths=idx_len[1:2], idx_page_table=idx_pt[1:2],
    )
    assert torch.equal(out_tree[1], out_ref[0])

    # Sparse MLA mxfp8_out=True parity (0-ULP on both values and scales)
    plan_q_tree = tl_sparse_mla.SparseMlaV41Plan(
        heads, swa_w, idx_w, idx_page, max_rows=8, emit_mxfp8=True, use_tree=True
    )
    plan_q_ref = tl_sparse_mla.SparseMlaV41Plan(
        heads, swa_w, idx_w, idx_page, max_rows=8, emit_mxfp8=True, use_tree=False
    )
    out_q_tree = torch.empty((rows, heads, 512), dtype=torch.float8_e4m3fn, device=device)
    scale_q_tree = torch.empty((rows, heads, 512 // 32), dtype=torch.uint8, device=device)
    out_q_ref = torch.empty((1, heads, 512), dtype=torch.float8_e4m3fn, device=device)
    scale_q_ref = torch.empty((1, heads, 512 // 32), dtype=torch.uint8, device=device)
    plan_q_tree.run(
        q, swa_cache, swa_idx, swa_len, sinks, pos, cos_sin, (out_q_tree, scale_q_tree),
        idx_cache=idx_cache, idx_indices=idx_idx, idx_lengths=idx_len, idx_page_table=idx_pt,
        tree_self_logical=self_log, tree_self_idx_slot=self_slot,
    )
    plan_q_ref.run(
        q[1:2], swa_cache, swa_idx[1:2], swa_len[1:2], sinks, pos[1:2], cos_sin, (out_q_ref, scale_q_ref),
        idx_cache=idx_cache_ref, idx_indices=idx_idx[1:2], idx_lengths=idx_len[1:2], idx_page_table=idx_pt[1:2],
    )
    assert torch.equal(out_q_tree[1], out_q_ref[0])
    assert torch.equal(scale_q_tree[1], scale_q_ref[0])

    # Indexer dense tree test (0-ULP vs standalone ref where slot 3 holds scratch key)
    k_bytes = tl_indexer.page_bytes(idx_page)
    k_pool_u8 = torch.randint(0, 255, (4, k_bytes), dtype=torch.uint8, device=device)
    k_pool_ref_u8 = k_pool_u8.clone()
    scale_off = idx_page * 64
    k_pool_ref_u8[1, 3 * 64 : 4 * 64] = k_pool_u8[2, 5 * 64 : 6 * 64]
    k_pool_ref_u8[1, scale_off + 3 * 4 : scale_off + 4 * 4] = k_pool_u8[2, scale_off + 5 * 4 : scale_off + 6 * 4]

    iq = torch.randint(0, 127, (rows, 32, 64), dtype=torch.int8, device=device).view(torch.float4_e2m1fn_x2) if hasattr(torch, "float4_e2m1fn_x2") else None
    if iq is not None:
        iq_s = torch.full((rows, 32), 0x7F7F7F7F, dtype=torch.int32, device=device).view(torch.uint32)
        iw = torch.randn((rows, 32), dtype=torch.bfloat16, device=device)
        ipt = torch.full((rows, 2), 1, dtype=torch.int32, device=device)
        ilen = torch.tensor([4, 4], dtype=torch.int32, device=device)
        iact = torch.tensor([64], dtype=torch.int32, device=device)
        sc_tree = torch.empty((rows, 64), dtype=torch.bfloat16, device=device)
        sc_ref = torch.empty((1, 64), dtype=torch.bfloat16, device=device)
        k_tree_f = k_pool_u8.view(torch.float4_e2m1fn_x2)
        k_ref_f = k_pool_ref_u8.view(torch.float4_e2m1fn_x2)
        tl_indexer.indexer_score_v41(64, idx_page, False, use_tree=True)(
            iq, iq_s, iw, k_tree_f, k_pool_u8.view(torch.uint32), ipt, ilen, iact, sc_tree, self_log, self_slot
        )
        tl_indexer.indexer_score_v41(64, idx_page, False, use_tree=False)(
            iq[1:2], iq_s[1:2], iw[1:2], k_ref_f, k_pool_ref_u8.view(torch.uint32), ipt[1:2], ilen[1:2], iact, sc_ref
        )
        assert torch.equal(sc_tree[1, :4], sc_ref[0, :4])

        # Indexer candidates=True tree test (0-ULP on block 0 containing overridden pos 3 and masked block 1)
        blocks = 64 // tl_indexer.CANDIDATE_BLOCK
        cands = torch.full((rows, blocks), -1, dtype=torch.int32, device=device)
        cands[:, 0] = 0
        cand_len = torch.tensor([16, 16], dtype=torch.int32, device=device)
        csc_tree = torch.empty((rows, 64), dtype=torch.bfloat16, device=device)
        csc_ref = torch.empty((1, 64), dtype=torch.bfloat16, device=device)
        tl_indexer.indexer_score_v41(64, idx_page, True, use_tree=True)(
            iq, iq_s, iw, k_tree_f, k_pool_u8.view(torch.uint32), ipt, ilen, iact, cands, cand_len, csc_tree, self_log, self_slot
        )
        tl_indexer.indexer_score_v41(64, idx_page, True, use_tree=False)(
            iq[1:2], iq_s[1:2], iw[1:2], k_ref_f, k_pool_ref_u8.view(torch.uint32), ipt[1:2], ilen[1:2], iact, cands[1:2], cand_len[1:2], csc_ref
        )
        assert torch.equal(csc_tree[1, :16], csc_ref[0, :16])


def test_compact_tree_win_records_and_aux_0ulp():
    device = torch.device("cuda")
    page_size = 64
    rec_bytes = 288
    records = torch.randint(0, 255, (4, page_size * rec_bytes), dtype=torch.uint8, device=device)
    src = torch.tensor([2 * page_size + 7, -1], dtype=torch.int32, device=device)
    dst = torch.tensor([1 * page_size + 3, -1], dtype=torch.int32, device=device)
    expected = records[2, 7 * rec_bytes : 8 * rec_bytes].clone()
    untouched = records[1, 4 * rec_bytes : 5 * rec_bytes].clone()

    compact_paged_records(records, src, dst, page_size, rec_bytes, 2)
    assert torch.equal(records[1, 3 * rec_bytes : 4 * rec_bytes], expected)
    assert torch.equal(records[1, 4 * rec_bytes : 5 * rec_bytes], untouched)

    aux = torch.randn((8, 512), dtype=torch.bfloat16, device=device)
    src_r = torch.tensor([5, -1], dtype=torch.int32, device=device)
    dst_r = torch.tensor([1, -1], dtype=torch.int32, device=device)
    exp_aux = aux[5].clone()
    compact_rows_bf16(aux, src_r, dst_r, 2)
    assert torch.equal(aux[1], exp_aux)


def test_pack_top2_tree_c16_block0_slots_and_padding():
    device = torch.device("cuda")
    torch.manual_seed(77)
    num_reqs = 16
    n_spec = 4
    num_tokens = num_reqs * 5  # 80 > 64!
    num_tokens_padded = 96
    state = TreeDecodeState(num_reqs, num_tokens_padded, n_spec, device, max_leaves=2)
    seq_lens = torch.full((num_reqs,), 100, dtype=torch.int32, device=device)
    prefill_len = torch.full((num_reqs,), 10, dtype=torch.int32, device=device)
    qsl = torch.arange(0, num_reqs + 1, dtype=torch.int32, device=device) * 5
    cu = qsl.clone()
    idx_map = torch.arange(num_reqs, dtype=torch.int64, device=device)
    input_ids = torch.arange(num_tokens_padded, dtype=torch.int32, device=device) + 2000
    positions = torch.zeros(num_tokens_padded, dtype=torch.int64, device=device)
    for b in range(num_reqs):
        positions[b * 5 : (b + 1) * 5] = 50 + b * 10 + torch.arange(5, device=device)
    dead_cut = torch.full((num_reqs,), 2, dtype=torch.int32, device=device)
    conf = torch.full((num_reqs, n_spec), 0.3, dtype=torch.float32, device=device)
    margins = torch.full((num_reqs, n_spec), 0.4, dtype=torch.float32, device=device)
    ru = torch.randint(10, 50000, (num_reqs, n_spec), dtype=torch.int64, device=device)
    state.runner_up_tokens.copy_(ru)
    state.top2_margins.copy_(margins)
    is_pad = torch.zeros(num_tokens_padded, dtype=torch.uint8, device=device)
    # Seed stale leaf state in padded tail [80:96)
    state.tree_is_leaf[num_tokens:].fill_(1)
    state.tree_leaf_slot_id[num_tokens:].fill_(99)

    pack_top2_tree_into(
        input_ids, positions, idx_map, qsl, seq_lens, prefill_len, cu, dead_cut,
        conf, is_pad, state, tau_leaf=0.10, max_leaves=2, num_tokens_padded=num_tokens_padded,
    )

    leaf_mask = state.tree_is_leaf[:num_tokens] != 0
    assert leaf_mask.any()
    leaf_ids = state.tree_leaf_slot_id[:num_tokens][leaf_mask]
    assert int(leaf_ids.min().item()) >= 0
    assert int(leaf_ids.max().item()) <= 31
    assert leaf_ids.numel() == leaf_ids.unique().numel()
    for b in range(num_reqs):
        anchor_pos = int(positions[b * 5].item())
        for j in range(int(state.tree_num_leaves[b].item())):
            lrow = int(state.tree_leaf_row[b, j].item())
            k = int(state.tree_leaf_depth[b, j].item())
            assert int(positions[lrow].item()) == anchor_pos + k + 1
    assert int(state.tree_is_leaf[num_tokens:num_tokens_padded].sum().item()) == 0
    assert bool((state.tree_leaf_slot_id[num_tokens:num_tokens_padded] == -1).all())


def test_reset_linear_tree_restores_linear():
    device = torch.device("cuda")
    num_reqs = 4
    num_tokens = 20
    num_tokens_padded = 32
    state = TreeDecodeState(num_reqs, num_tokens_padded, 4, device, max_leaves=2)
    qsl = torch.tensor([0, 5, 10, 15, 20], dtype=torch.int32, device=device)
    state.tree_is_leaf.fill_(1)
    state.tree_leaf_slot_id.fill_(7)
    state.tree_depth.fill_(99)
    state.tree_parent.fill_(99)
    state.tree_main_len.fill_(3)
    state.tree_num_leaves.fill_(2)

    reset_linear_tree(qsl, state, num_reqs, num_tokens, num_tokens_padded)

    assert int(state.tree_is_leaf[:num_tokens_padded].sum().item()) == 0
    assert bool((state.tree_leaf_slot_id[:num_tokens_padded] == -1).all())
    assert int(state.tree_main_len[:num_reqs].sum().item()) == 0
    assert int(state.tree_num_leaves[:num_reqs].sum().item()) == 0
    for b in range(num_reqs):
        s = b * 5
        assert state.tree_depth[s : s + 5].tolist() == [0, 1, 2, 3, 4]
        assert state.tree_parent[s : s + 5].tolist() == [-1, s, s + 1, s + 2, s + 3]
    assert bool((state.tree_depth[num_tokens:num_tokens_padded] == 0).all())
    assert bool((state.tree_parent[num_tokens:num_tokens_padded] == -1).all())


@pytest.mark.parametrize("mxfp8_out", [False, True])
@pytest.mark.parametrize("kernel_mode", ["extend", "decode"])
def test_tp3_qfrag_tree_matches_linear_0ulp(mxfp8_out, kernel_mode):
    device = torch.device("cuda")
    torch.manual_seed(29)
    heads = 24
    swa_w = 128
    idx_w = 512
    idx_page = 64
    rows = 2

    q = torch.randn((rows, heads, 512), dtype=torch.bfloat16, device=device)
    swa_cache = torch.randint(0, 60, (4, 528), dtype=torch.uint8, device=device)
    idx_cache = torch.randint(0, 60, (4, idx_page * 288), dtype=torch.uint8, device=device)
    swa_idx = torch.full((rows, swa_w), -1, dtype=torch.int32, device=device)
    swa_idx[:, 0] = 1
    swa_len = torch.tensor([1, 1], dtype=torch.int32, device=device)
    idx_idx = torch.full((rows, idx_w), -1, dtype=torch.int32, device=device)
    idx_idx[:, :16] = torch.arange(16, dtype=torch.int32, device=device)
    idx_len = torch.tensor([16, 16], dtype=torch.int32, device=device)
    idx_pt = torch.full((rows, 2), 1, dtype=torch.int32, device=device)
    sinks = torch.zeros(heads, dtype=torch.float32, device=device)
    pos = torch.tensor([17, 17], dtype=torch.int64, device=device)
    cos_sin = torch.zeros((32, 64), dtype=torch.float32, device=device)
    cos_sin[:, :32] = 1.0

    idx_cache_ref = idx_cache.clone()
    idx_cache_ref[1, 9 * 288 : 10 * 288] = idx_cache[2, 11 * 288 : 12 * 288]
    self_log = torch.tensor([-1, 9], dtype=torch.int32, device=device)
    self_slot = torch.tensor([-1, 2 * idx_page + 11], dtype=torch.int32, device=device)

    plan_tree = tl_sparse_mla.SparseMlaV41Plan(
        heads, swa_w, idx_w, idx_page, max_rows=16, emit_mxfp8=mxfp8_out, use_tree=True
    )
    plan_ref = tl_sparse_mla.SparseMlaV41Plan(
        heads, swa_w, idx_w, idx_page, max_rows=16, emit_mxfp8=mxfp8_out, use_tree=False
    )
    assert plan_tree.use_tree is True

    if mxfp8_out:
        out_tree = torch.empty((rows, heads, 512), dtype=torch.float8_e4m3fn, device=device)
        sc_tree = torch.empty((rows, heads, 16), dtype=torch.uint8, device=device)
        out_ref = torch.empty((1, heads, 512), dtype=torch.float8_e4m3fn, device=device)
        sc_ref = torch.empty((1, heads, 16), dtype=torch.uint8, device=device)
        plan_tree.run(
            q, swa_cache, swa_idx, swa_len, sinks, pos, cos_sin, (out_tree, sc_tree),
            kernel=kernel_mode,
            idx_cache=idx_cache, idx_indices=idx_idx, idx_lengths=idx_len, idx_page_table=idx_pt,
            tree_self_logical=self_log, tree_self_idx_slot=self_slot,
        )
        plan_ref.run(
            q[1:2], swa_cache, swa_idx[1:2], swa_len[1:2], sinks, pos[1:2], cos_sin, (out_ref, sc_ref),
            kernel=kernel_mode,
            idx_cache=idx_cache_ref, idx_indices=idx_idx[1:2], idx_lengths=idx_len[1:2], idx_page_table=idx_pt[1:2],
        )
        assert torch.equal(out_tree[1], out_ref[0])
        assert torch.equal(sc_tree[1], sc_ref[0])
    else:
        out_tree = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
        out_ref = torch.empty((1, heads, 512), dtype=torch.bfloat16, device=device)
        plan_tree.run(
            q, swa_cache, swa_idx, swa_len, sinks, pos, cos_sin, out_tree,
            kernel=kernel_mode,
            idx_cache=idx_cache, idx_indices=idx_idx, idx_lengths=idx_len, idx_page_table=idx_pt,
            tree_self_logical=self_log, tree_self_idx_slot=self_slot,
        )
        plan_ref.run(
            q[1:2], swa_cache, swa_idx[1:2], swa_len[1:2], sinks, pos[1:2], cos_sin, out_ref,
            kernel=kernel_mode,
            idx_cache=idx_cache_ref, idx_indices=idx_idx[1:2], idx_lengths=idx_len[1:2], idx_page_table=idx_pt[1:2],
        )
        assert torch.equal(out_tree[1], out_ref[0])


def test_compact_by_row_and_indexer_k_0ulp():
    device = torch.device("cuda")
    torch.manual_seed(91)
    win_src_row = torch.tensor([3, -1], dtype=torch.int32, device=device)
    win_dst_row = torch.tensor([1, -1], dtype=torch.int32, device=device)

    for page_size, rec_bytes in [(128, 528), (64, 288), (8, 4096)]:
        cache = torch.randint(0, 255, (4, page_size * rec_bytes), dtype=torch.uint8, device=device)
        self_slots = torch.tensor([-1, -1, -1, 0 * page_size + 2], dtype=torch.int32, device=device)
        dst_slots = torch.tensor([-1, 1 * page_size + 3, -1, -1], dtype=torch.int64, device=device)
        expected = cache[0, 2 * rec_bytes : 3 * rec_bytes].clone()
        untouched = cache[1, 4 * rec_bytes : 5 * rec_bytes].clone()

        compact_paged_records_by_row(
            cache, win_src_row, win_dst_row, self_slots, dst_slots, page_size, rec_bytes, 2
        )
        assert torch.equal(cache[1, 3 * rec_bytes : 4 * rec_bytes], expected)
        assert torch.equal(cache[1, 4 * rec_bytes : 5 * rec_bytes], untouched)

    # Planar indexer K (64B E2M1 + 4B UE8M0 scale)
    idx_page = 64
    k_bytes = tl_indexer.page_bytes(idx_page)
    k_pool = torch.randint(0, 255, (4, k_bytes), dtype=torch.uint8, device=device)
    self_slots = torch.tensor([-1, -1, -1, 0 * idx_page + 5], dtype=torch.int32, device=device)
    dst_slots = torch.tensor([-1, 2 * idx_page + 7, -1, -1], dtype=torch.int64, device=device)
    scale_base = idx_page * 64
    exp_k = k_pool[0, 5 * 64 : 6 * 64].clone()
    exp_s = k_pool[0, scale_base + 5 * 4 : scale_base + 6 * 4].clone()
    untouched_k = k_pool[2, 6 * 64 : 7 * 64].clone()

    compact_indexer_k_records_by_row(
        k_pool, win_src_row, win_dst_row, self_slots, dst_slots, idx_page, 2
    )
    assert torch.equal(k_pool[2, 7 * 64 : 8 * 64], exp_k)
    assert torch.equal(k_pool[2, scale_base + 7 * 4 : scale_base + 8 * 4], exp_s)
    assert torch.equal(k_pool[2, 6 * 64 : 7 * 64], untouched_k)


@pytest.mark.parametrize("candidates", [False, True])
def test_indexer_v41_plan_tree_matches_linear_0ulp(candidates):
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("float4_e2m1fn_x2 unavailable")
    device = torch.device("cuda")
    torch.manual_seed(55)
    idx_page = 64
    width = 64
    topk = 8
    rows = 2
    k_bytes = tl_indexer.page_bytes(idx_page)
    k_pool = torch.randint(0, 255, (4, k_bytes), dtype=torch.uint8, device=device)
    k_pool_ref = k_pool.clone()
    scale_off = idx_page * 64
    k_pool_ref[1, 3 * 64 : 4 * 64] = k_pool[2, 5 * 64 : 6 * 64]
    k_pool_ref[1, scale_off + 3 * 4 : scale_off + 4 * 4] = k_pool[2, scale_off + 5 * 4 : scale_off + 6 * 4]

    iq = torch.randint(0, 127, (rows, 32, 64), dtype=torch.int8, device=device)
    iq_s = torch.full((rows, 32, 4), 0x7F, dtype=torch.uint8, device=device)
    iw = torch.randn((rows, 32), dtype=torch.bfloat16, device=device)
    ipt = torch.full((rows, 2), 1, dtype=torch.int32, device=device)
    ilen = torch.tensor([16, 16], dtype=torch.int32, device=device)
    iact = torch.tensor([width], dtype=torch.int32, device=device)
    self_log = torch.tensor([-1, 3], dtype=torch.int32, device=device)
    self_slot = torch.tensor([-1, 2 * idx_page + 5], dtype=torch.int32, device=device)

    plan_tree = tl_indexer.IndexerV41Plan(width, idx_page, topk=topk, candidates=candidates, use_tree=True)
    plan_ref = tl_indexer.IndexerV41Plan(width, idx_page, topk=topk, candidates=candidates, use_tree=False)

    if candidates:
        blocks = width // tl_indexer.CANDIDATE_BLOCK
        cands = torch.full((rows, blocks), -1, dtype=torch.int32, device=device)
        cands[:, 0] = 0
        cands[:, 1] = 1
        clen = torch.tensor([16, 16], dtype=torch.int32, device=device)
        out_t, _ = plan_tree.run(
            iq, iq_s, iw, k_pool, ipt, ilen, iact, cands, clen,
            tree_self_logical=self_log, tree_self_k_slot=self_slot,
        )
        out_r, _ = plan_ref.run(
            iq[1:2], iq_s[1:2], iw[1:2], k_pool_ref, ipt[1:2], ilen[1:2], iact, cands[1:2], clen[1:2],
        )
    else:
        out_t, _ = plan_tree.run(
            iq, iq_s, iw, k_pool, ipt, ilen, iact,
            tree_self_logical=self_log, tree_self_k_slot=self_slot,
        )
        out_r, _ = plan_ref.run(
            iq[1:2], iq_s[1:2], iw[1:2], k_pool_ref, ipt[1:2], ilen[1:2], iact,
        )
    assert torch.equal(out_t[1], out_r[0])


@pytest.mark.parametrize("mxfp8_out", [False, True])
@pytest.mark.parametrize("kernel_mode", ["extend", "decode"])
def test_tp4_qfrag_tree_matches_linear_0ulp(mxfp8_out, kernel_mode):
    device = torch.device("cuda")
    torch.manual_seed(31)
    heads = 16
    swa_w = 128
    idx_w = 512
    idx_page = 64
    rows = 2

    routes = tl_sparse_mla.SparseMlaV41Plan.routes(
        heads, swa_w, idx_w, idx_page, max_rows=16, emit_mxfp8=mxfp8_out, use_tree=True
    )
    assert routes.kernels["decode"][0] is tl_sparse_mla.sparse_mla_fwd_v41
    assert routes.kernels["extend"][0] is tl_sparse_mla.sparse_mla_fwd_v41
    assert routes.kernels["decode"][2].get("compact_smem") is True

    q = torch.randn((rows, heads, 512), dtype=torch.bfloat16, device=device)
    swa_cache = torch.randint(0, 60, (4, 528), dtype=torch.uint8, device=device)
    idx_cache = torch.randint(0, 60, (4, idx_page * 288), dtype=torch.uint8, device=device)
    swa_idx = torch.full((rows, swa_w), -1, dtype=torch.int32, device=device)
    swa_idx[:, 0] = 1
    swa_len = torch.tensor([1, 1], dtype=torch.int32, device=device)
    idx_idx = torch.full((rows, idx_w), -1, dtype=torch.int32, device=device)
    idx_idx[:, :16] = torch.arange(16, dtype=torch.int32, device=device)
    idx_len = torch.tensor([16, 16], dtype=torch.int32, device=device)
    idx_pt = torch.full((rows, 2), 1, dtype=torch.int32, device=device)
    sinks = torch.zeros(heads, dtype=torch.float32, device=device)
    pos = torch.tensor([17, 17], dtype=torch.int64, device=device)
    cos_sin = torch.zeros((32, 64), dtype=torch.float32, device=device)
    cos_sin[:, :32] = 1.0

    idx_cache_ref = idx_cache.clone()
    idx_cache_ref[1, 9 * 288 : 10 * 288] = idx_cache[2, 11 * 288 : 12 * 288]
    self_log = torch.tensor([-1, 9], dtype=torch.int32, device=device)
    self_slot = torch.tensor([-1, 2 * idx_page + 11], dtype=torch.int32, device=device)

    plan_tree = tl_sparse_mla.SparseMlaV41Plan(
        heads, swa_w, idx_w, idx_page, max_rows=16, emit_mxfp8=mxfp8_out, use_tree=True
    )
    plan_ref = tl_sparse_mla.SparseMlaV41Plan(
        heads, swa_w, idx_w, idx_page, max_rows=16, emit_mxfp8=mxfp8_out, use_tree=False
    )
    assert plan_tree.use_tree is True

    if mxfp8_out:
        out_tree = torch.empty((rows, heads, 512), dtype=torch.float8_e4m3fn, device=device)
        sc_tree = torch.empty((rows, heads, 16), dtype=torch.uint8, device=device)
        out_ref_lin = torch.empty((1, heads, 512), dtype=torch.float8_e4m3fn, device=device)
        sc_ref_lin = torch.empty((1, heads, 16), dtype=torch.uint8, device=device)
        out_ref = torch.empty((1, heads, 512), dtype=torch.float8_e4m3fn, device=device)
        sc_ref = torch.empty((1, heads, 16), dtype=torch.uint8, device=device)
        plan_tree.run(
            q, swa_cache, swa_idx, swa_len, sinks, pos, cos_sin, (out_tree, sc_tree),
            kernel=kernel_mode,
            idx_cache=idx_cache, idx_indices=idx_idx, idx_lengths=idx_len, idx_page_table=idx_pt,
            tree_self_logical=self_log, tree_self_idx_slot=self_slot,
        )
        plan_ref.run(
            q[0:1], swa_cache, swa_idx[0:1], swa_len[0:1], sinks, pos[0:1], cos_sin, (out_ref_lin, sc_ref_lin),
            kernel=kernel_mode,
            idx_cache=idx_cache, idx_indices=idx_idx[0:1], idx_lengths=idx_len[0:1], idx_page_table=idx_pt[0:1],
        )
        plan_ref.run(
            q[1:2], swa_cache, swa_idx[1:2], swa_len[1:2], sinks, pos[1:2], cos_sin, (out_ref, sc_ref),
            kernel=kernel_mode,
            idx_cache=idx_cache_ref, idx_indices=idx_idx[1:2], idx_lengths=idx_len[1:2], idx_page_table=idx_pt[1:2],
        )
        assert torch.equal(out_tree[0], out_ref_lin[0])
        assert torch.equal(sc_tree[0], sc_ref_lin[0])
        assert torch.equal(out_tree[1], out_ref[0])
        assert torch.equal(sc_tree[1], sc_ref[0])
    else:
        out_tree = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
        out_ref_lin = torch.empty((1, heads, 512), dtype=torch.bfloat16, device=device)
        out_ref = torch.empty((1, heads, 512), dtype=torch.bfloat16, device=device)
        plan_tree.run(
            q, swa_cache, swa_idx, swa_len, sinks, pos, cos_sin, out_tree,
            kernel=kernel_mode,
            idx_cache=idx_cache, idx_indices=idx_idx, idx_lengths=idx_len, idx_page_table=idx_pt,
            tree_self_logical=self_log, tree_self_idx_slot=self_slot,
        )
        plan_ref.run(
            q[0:1], swa_cache, swa_idx[0:1], swa_len[0:1], sinks, pos[0:1], cos_sin, out_ref_lin,
            kernel=kernel_mode,
            idx_cache=idx_cache, idx_indices=idx_idx[0:1], idx_lengths=idx_len[0:1], idx_page_table=idx_pt[0:1],
        )
        plan_ref.run(
            q[1:2], swa_cache, swa_idx[1:2], swa_len[1:2], sinks, pos[1:2], cos_sin, out_ref,
            kernel=kernel_mode,
            idx_cache=idx_cache_ref, idx_indices=idx_idx[1:2], idx_lengths=idx_len[1:2], idx_page_table=idx_pt[1:2],
        )
        assert torch.equal(out_tree[0], out_ref_lin[0])
        assert torch.equal(out_tree[1], out_ref[0])


def test_pack_dead_cut_zero_stays_anchor_only():
    device = torch.device("cuda")
    n_spec = 5
    state = TreeDecodeState(1, 6, n_spec, device)
    cu = torch.tensor([0, 6], dtype=torch.int32, device=device)
    qsl = cu.clone()
    idx_map = torch.tensor([0], dtype=torch.int64, device=device)
    seq_lens = torch.tensor([50], dtype=torch.int32, device=device)
    prefill_len = torch.tensor([10], dtype=torch.int32, device=device)
    dead_cut = torch.tensor([0], dtype=torch.int32, device=device)
    input_ids = torch.arange(6, dtype=torch.int32, device=device) + 100
    positions = torch.arange(6, dtype=torch.int64, device=device) + 10
    conf = torch.full((1, n_spec), 0.5, dtype=torch.float32, device=device)
    state.runner_up_tokens.fill_(999)
    state.top2_margins.fill_(0.1)
    is_pad = torch.zeros(6, dtype=torch.uint8, device=device)

    pack_top2_tree_into(
        input_ids, positions, idx_map, qsl, seq_lens, prefill_len, cu, dead_cut,
        conf, is_pad, state, tau_leaf=0.01, record_stats=True,
    )

    assert state.tree_main_len[0].item() == 0
    assert state.tree_num_leaves[0].item() == 0
    assert is_pad[0].item() == 0
    assert torch.equal(is_pad[1:], torch.ones(5, dtype=torch.uint8, device=device))
    assert state.stats[0].item() == 1
    assert state.stats[2].item() == 0 and state.stats[3].item() == 0

    pairs = torch.full((6, 3 * 4), -1e9, dtype=torch.float32, device=device)
    pairs[0, 0] = 5.0
    pairs[0, 1] = 1234.0
    drafts = torch.arange(6, dtype=torch.int64, device=device) + 200
    sampled, num_sampled = tree_greedy_rejection_sample(
        pairs, drafts, cu, qsl, n_spec, state, pair_width=4,
        idx_mapping=idx_map, record_stats=True,
    )
    assert num_sampled[0].item() == 1
    assert sampled[0, 0].item() == 1234
    assert state.tree_win_leaf[0].item() == -1
    assert state.stats[5].item() == 0


def test_pack_allow_swap_margin_and_custom_phit():
    device = torch.device("cuda")
    n_spec = 5
    # Force L=5 (no free slot). p=[0.5,0.9,0.9,0.9,0.9] -> S=[1.0,0.5,0.45,0.405,0.3645,0.32805].
    # At k=0, m=0.2 (bucket 0): with p_hit0=0.8 -> ev[0] = 1.0*0.5*0.8 = 0.40 > S[5]=0.32805 (diff 0.07195).
    for allow_swap, swap_margin, p_hit, exp_L, exp_M in [
        (False, 0.0, (0.8, 0.1, 0.1, 0.1), 5, 0),
        (True, 0.05, (0.8, 0.1, 0.1, 0.1), 4, 1),
        (True, 0.10, (0.8, 0.1, 0.1, 0.1), 5, 0),
        (True, 0.0, (0.2, 0.1, 0.1, 0.1), 5, 0),  # ev[0]=0.10 < S[5]
    ]:
        state = TreeDecodeState(1, 6, n_spec, device)
        cu = torch.tensor([0, 6], dtype=torch.int32, device=device)
        qsl = cu.clone()
        idx_map = torch.tensor([0], dtype=torch.int64, device=device)
        seq_lens = torch.tensor([50], dtype=torch.int32, device=device)
        prefill_len = torch.tensor([10], dtype=torch.int32, device=device)
        dead_cut = torch.tensor([5], dtype=torch.int32, device=device)
        input_ids = torch.arange(6, dtype=torch.int32, device=device)
        positions = torch.arange(6, dtype=torch.int64, device=device)
        conf = torch.tensor([[0.5, 0.9, 0.9, 0.9, 0.9]], dtype=torch.float32, device=device)
        state.runner_up_tokens.copy_(torch.tensor([[777, 888, 999, 111, 222]], dtype=torch.int64, device=device))
        state.top2_margins.copy_(torch.tensor([[0.2, 5.0, 5.0, 5.0, 5.0]], dtype=torch.float32, device=device))
        is_pad = torch.zeros(6, dtype=torch.uint8, device=device)

        pack_top2_tree_into(
            input_ids, positions, idx_map, qsl, seq_lens, prefill_len, cu, dead_cut,
            conf, is_pad, state, tau_leaf=0.05, max_leaves=2,
            allow_swap=allow_swap, swap_margin=swap_margin, p_hit=p_hit, record_stats=True,
        )
        assert state.tree_main_len[0].item() == exp_L, f"{allow_swap} {swap_margin} {p_hit}"
        assert state.tree_num_leaves[0].item() == exp_M
        assert state.stats[3].item() == exp_M  # swap leaf count
        assert state.stats[16 + 0].item() == exp_M  # bucket 0


def test_tree_stats_exact_with_permuted_idx_mapping():
    device = torch.device("cuda")
    n_spec = 5
    # 3 requests mapped to non-identity slots [2, 0, 1].
    # req 0 (slot 2): nd=1 -> steps_nd1++, main_len=1, miss at k=0, ru=555 == tgt -> oracle_k0_hit++, bkt=1 (m=1.0).
    # req 1 (slot 0): nd=5, dead_cut=3 -> 1 free leaf at k=1 (bkt=0, m=0.3, ru=666), miss at k=1 == 666 -> leaf wins!
    # req 2 (slot 1): nd=5, dead_cut=5 -> 1 swap leaf at k=0 (bkt=2, m=2.0, ru=777), miss at k=0 != 777 -> no win.
    state = TreeDecodeState(4, 18, n_spec, device)
    cu = torch.tensor([0, 2, 8, 14], dtype=torch.int32, device=device)
    qsl = cu.clone()
    idx_map = torch.tensor([2, 0, 1], dtype=torch.int64, device=device)
    seq_lens = torch.full((3,), 50, dtype=torch.int32, device=device)
    prefill_len = torch.full((4,), 10, dtype=torch.int32, device=device)
    dead_cut = torch.tensor([1, 3, 5], dtype=torch.int32, device=device)
    input_ids = torch.arange(14, dtype=torch.int32, device=device) + 10
    positions = torch.arange(14, dtype=torch.int64, device=device) + 10
    is_pad = torch.zeros(14, dtype=torch.uint8, device=device)

    conf = torch.full((4, n_spec), 0.9, dtype=torch.float32, device=device)
    state.runner_up_tokens.fill_(-1)
    state.top2_margins.fill_(1e6)

    # slot 2 (req 0): nd=1, k=0 m=1.0 (bkt 1), ru=555
    conf[2, 0] = 0.5
    state.runner_up_tokens[2, 0] = 555
    state.top2_margins[2, 0] = 1.0

    # slot 0 (req 1): dead_cut=3, k=1 m=0.3 (bkt 0), ru=666 (free leaf)
    conf[0, 1] = 0.2
    state.runner_up_tokens[0, 1] = 666
    state.top2_margins[0, 1] = 0.3

    # slot 1 (req 2): dead_cut=5, k=0 m=2.0 (bkt 2), ru=777 (swap leaf: p0=0.1 -> ev=0.9*0.35=0.315 > S[5]=0.06561)
    conf[1, 0] = 0.1
    state.runner_up_tokens[1, 0] = 777
    state.top2_margins[1, 0] = 2.0

    pack_top2_tree_into(
        input_ids, positions, idx_map, qsl, seq_lens, prefill_len, cu, dead_cut,
        conf, is_pad, state, tau_leaf=0.10, max_leaves=2,
        p_hit=(0.65, 0.45, 0.35, 0.10), record_stats=True,
    )

    drafts = torch.arange(14, dtype=torch.int64, device=device) + 1000
    pairs = torch.full((14, 3 * 4), -1e9, dtype=torch.float32, device=device)

    def set_tgt(row, tok):
        pairs[row, 0] = 5.0
        pairs[row, 1] = float(tok)

    # req 0 (verify_start=0): miss k=0 with tgt=555 (oracle hit, no leaf packed since nd=1)
    set_tgt(0, 555)
    # req 1 (verify_start=2): accept k=0, miss k=1 with tgt=666 (leaf wins! leaf row = 2+3+1=6)
    set_tgt(2, drafts[3].item())
    set_tgt(3, 666)
    set_tgt(6, 4242)
    # req 2 (verify_start=8): miss k=0 with tgt=888 != 777 (no win)
    set_tgt(8, 888)

    sampled, num_sampled = tree_greedy_rejection_sample(
        pairs, drafts, cu, qsl, n_spec, state, pair_width=4,
        idx_mapping=idx_map, record_stats=True,
    )
    assert num_sampled.tolist() == [1, 3, 1]
    assert sampled[1, 1].item() == 666 and sampled[1, 2].item() == 4242

    s = state.stats.tolist()
    assert s[0] == 3  # steps_req
    assert s[1] == 1  # steps_nd1
    assert s[2] == 1  # leaves_free (req 1)
    assert s[3] == 1  # leaves_swap (req 2)
    assert s[4] == 1  # leaves_won (req 1)
    assert s[5] == 3  # rejects_total
    assert s[6] == 2  # rejects_k0 (req 0, req 2)
    assert s[7] == 1  # oracle_k0_hit (req 0)
    assert s[8:12] == [1, 1, 1, 0]   # rejects_by_bucket
    assert s[12:16] == [1, 1, 0, 0]  # oracle_hit_by_bucket
    assert s[16:20] == [1, 0, 1, 0]  # packed_by_bucket
    assert s[20:24] == [1, 0, 0, 0]  # won_by_bucket


def test_tree_rejection_with_sink_flags_and_compaction():
    device = torch.device("cuda")
    n_spec = 5
    ranks = 3
    pair_width = 4
    num_reqs = 2
    state = TreeDecodeState(num_reqs, num_reqs * 6, n_spec, device)
    cu = torch.arange(num_reqs + 1, dtype=torch.int32, device=device) * 6
    qsl = cu.clone()
    idx_map = torch.arange(num_reqs, dtype=torch.int64, device=device)
    pairs = torch.full((num_reqs * 6, ranks * pair_width), -1e9, dtype=torch.float32, device=device)
    drafts = torch.arange(num_reqs * 6, dtype=torch.int64, device=device) * 10 + 100

    def set_tgt(req, pos, tok):
        row = req * 6 + pos
        pairs[row, 0] = 5.0
        pairs[row, 1] = float(tok)

    # req 0: miss at k=1, matching leaf at row 5 IS sunk (sink_flags[5] == 1) -> must NOT win.
    state.tree_main_len[0] = 4
    state.tree_num_leaves[0] = 1
    state.tree_leaf_depth[0, 0] = 1
    state.tree_leaf_row[0, 0] = 5
    state.tree_leaf_token[0, 0] = 7777
    set_tgt(0, 0, drafts[1].item())
    set_tgt(0, 1, 7777)
    set_tgt(0, 5, 9999)

    # req 1: miss at k=1, matching leaf at row 11 is NOT sunk (sink_flags[11] == 0),
    # even though rejected main-chain row 8 (win_dst_row = 6 + 1 + 1 = 8) IS sunk!
    state.tree_main_len[1] = 4
    state.tree_num_leaves[1] = 1
    state.tree_leaf_depth[1, 0] = 1
    state.tree_leaf_row[1, 0] = 11
    state.tree_leaf_token[1, 0] = 8888
    set_tgt(1, 0, drafts[7].item())
    set_tgt(1, 1, 8888)
    set_tgt(1, 5, 4321)

    sink_flags = torch.zeros(12, dtype=torch.int8, device=device)
    sink_flags[5] = 1   # req 0 leaf sunk
    sink_flags[8] = 1   # req 1 win_dst_row sunk (should be overwritten by leaf row 11 -> 0)
    sink_values = torch.arange(12, dtype=torch.float32, device=device) * 100.0
    row_topk = torch.arange(12 * 8, dtype=torch.float32, device=device).view(12, 8)

    sampled, num_sampled = tree_greedy_rejection_sample(
        pairs, drafts, cu, qsl, n_spec, state, pair_width=pair_width,
        idx_mapping=idx_map, sink_flags=sink_flags, record_stats=False,
    )
    assert num_sampled[0].item() == 2
    assert sampled[0, 1].item() == 7777
    assert state.tree_win_leaf[0].item() == -1
    assert num_sampled[1].item() == 3
    assert sampled[1, 1].item() == 8888 and sampled[1, 2].item() == 4321
    assert state.tree_win_leaf[1].item() == 0
    assert state.tree_win_src_row[1].item() == 11
    assert state.tree_win_dst_row[1].item() == 8

    expected_topk_11 = row_topk[11].clone()
    compact_rows_bf16(row_topk.view(torch.bfloat16), state.tree_win_src_row, state.tree_win_dst_row, num_reqs)
    compact_sink_state(sink_flags, sink_values, state.tree_win_src_row, state.tree_win_dst_row, num_reqs)

    assert sink_flags[8].item() == 0
    assert sink_values[8].item() == 1100.0
    assert torch.equal(row_topk[8], expected_topk_11)


def test_metadata_noncircular_ratio1_avoids_block0_and_crosses_page_boundary():
    """Regression for BLHNC Block-0 aliasing: non-circular ratio=1 caches (SWA and
    ratio=1 main/indexer) must place leaf scratch records in the request's own
    allocated lin_pos block (including across page boundaries), never in Block 0."""
    device = torch.device("cuda")
    page = 128
    starts = torch.tensor([0, 6], dtype=torch.int32, device=device)
    # anchor_pos = 125, seq_len = 131 -> rows 0..2 on page_col=0 (block 5), rows 3..5 on page_col=1 (block 9)
    seq = torch.tensor([131], dtype=torch.int32, device=device)
    table = torch.tensor([[5, 9]], dtype=torch.int32, device=device)
    input_slots = torch.arange(6, dtype=torch.int64, device=device)
    out_starts = torch.empty(2, dtype=torch.int32, device=device)
    req_pos = torch.empty(1, dtype=torch.int64, device=device)
    counts = torch.empty(2, dtype=torch.int32, device=device)
    positions = torch.empty(128, dtype=torch.int64, device=device)
    reqs = torch.empty(128, dtype=torch.int32, device=device)
    slots = torch.empty(128, dtype=torch.int64, device=device)
    visible = torch.empty(128, dtype=torch.int32, device=device)
    # Main chain L=2 (rows 0,1,2 -> pos 125,126,127 on block 5);
    # Leaves at rows 3,4 -> depths 1,2 (pos 126,127 on block 5, but lin_pos=128,129 on block 9!)
    tree_depth = torch.tensor([0, 1, 2, 1, 2, 0], dtype=torch.int32, device=device)
    tree_is_leaf = torch.tensor([0, 0, 0, 1, 1, 0], dtype=torch.uint8, device=device)
    tree_leaf_slot_id = torch.tensor([-1, -1, -1, 0, 1, -1], dtype=torch.int32, device=device)
    self_log = torch.full((6,), -1, dtype=torch.int32, device=device)
    self_slot = torch.full((6,), -1, dtype=torch.int32, device=device)

    tl_metadata.builder(
        starts, seq, table, input_slots, out_starts, req_pos, counts,
        positions, reqs, slots, visible, 1, 6, page=page, ratio=1, circular=False,
        tree_depth=tree_depth, tree_is_leaf=tree_is_leaf,
        tree_leaf_slot_id=tree_leaf_slot_id,
        tree_self_logical=self_log, tree_self_slot=self_slot, tree_scratch_page=0,
    )
    # Leaf 3: pos=126, lin_pos=128 -> block 9, off 0 (slot 9*128 + 0 = 1152), NEVER Block 0!
    assert positions[3].item() == 126
    assert slots[3].item() == 9 * 128 + 0
    assert self_log[3].item() == 126
    assert self_slot[3].item() == 9 * 128 + 0
    # Leaf 4: pos=127, lin_pos=129 -> block 9, off 1 (slot 9*128 + 1 = 1153), NEVER Block 0!
    assert positions[4].item() == 127
    assert slots[4].item() == 9 * 128 + 1
    assert self_log[4].item() == 127
    assert self_slot[4].item() == 9 * 128 + 1
    # Main chain rows 1,2 stay on block 5 (offsets 126, 127)
    assert slots[1].item() == 5 * 128 + 126
    assert slots[2].item() == 5 * 128 + 127


def test_blhnc_multi_group_zero_aliasing_and_sink_f32_compaction():
    """Simulate BLHNC unified pool where SWA group and ratio-2 main+indexer group
    alias on Block 0, verifying zero aliasing on writes and exact compaction +
    FP32 Sink residual column compaction."""
    from spark_ds41.spec_decode.top2_tree import compact_rows_f32

    device = torch.device("cuda")
    # Unified BLHNC pool: 16 blocks x 227840 bytes (exact DeepSeek-V4.1 page stride).
    pool = torch.zeros((16, 227840), dtype=torch.uint8, device=device)
    swa_a = pool[:, : 128 * 528]               # Group 0 SWA (bytes 0..67583)
    main_r2 = pool[:, : 128 * 288]             # Group 7 ratio-2 main KV (bytes 0..36863, aliases Block 0!)
    idx_r2 = pool[:, 128 * 288 : 128 * 288 + 128 * 68]  # Group 7 ratio-2 indexer K (disjoint within Group 7)

    # SWA leaf writes to its own block (block 1, off 4), main_r2 & idx_r2 write to Block 0 off 0.
    swa_leaf_bytes = torch.full((528,), 0xAA, dtype=torch.uint8, device=device)
    main_leaf_bytes = torch.full((288,), 0xBB, dtype=torch.uint8, device=device)
    idx_leaf_k = torch.full((64,), 0xCC, dtype=torch.uint8, device=device)
    idx_leaf_sf = torch.full((4,), 0x7F, dtype=torch.uint8, device=device)

    swa_a[1, 4 * 528 : 5 * 528] = swa_leaf_bytes
    main_r2[0, 0:288] = main_leaf_bytes
    idx_r2[0, 0:64] = idx_leaf_k
    idx_r2[0, 128 * 64 : 128 * 64 + 4] = idx_leaf_sf

    # Neither SWA nor idx_r2 overwrote main_r2's Block 0!
    assert torch.equal(main_r2[0, 0:288], main_leaf_bytes)
    assert torch.equal(swa_a[1, 4 * 528 : 5 * 528], swa_leaf_bytes)

    win_src = torch.tensor([4], dtype=torch.int32, device=device)
    win_dst = torch.tensor([2], dtype=torch.int32, device=device)
    swa_ss = torch.tensor([-1, -1, -1, -1, 1 * 128 + 4, -1], dtype=torch.int32, device=device)
    swa_sm = torch.tensor([128, 129, 130, 131, 132, -1], dtype=torch.int64, device=device)
    r2_ss = torch.tensor([-1, -1, -1, -1, 0, -1], dtype=torch.int32, device=device)
    r2_sm = torch.tensor([-1, 8 * 128 + 23, 8 * 128 + 24, -1, 0, -1], dtype=torch.int64, device=device)

    compact_paged_records_by_row(swa_a, win_src, win_dst, swa_ss, swa_sm, 128, 528, 1)
    compact_paged_records_by_row(main_r2, win_src, win_dst, r2_ss, r2_sm, 128, 288, 1)
    compact_indexer_k_records_by_row(idx_r2, win_src, win_dst, r2_ss, r2_sm, 128, 1)

    assert torch.equal(swa_a[1, 2 * 528 : 3 * 528], swa_leaf_bytes)
    assert torch.equal(main_r2[8, 24 * 288 : 25 * 288], main_leaf_bytes)
    assert torch.equal(idx_r2[8, 24 * 64 : 25 * 64], idx_leaf_k)
    assert torch.equal(idx_r2[8, 128 * 64 + 24 * 4 : 128 * 64 + 25 * 4], idx_leaf_sf)

    # Sink FP32 residual column compaction (clears runaway rejected draft at win_dst)
    cols = torch.zeros((6, 4), dtype=torch.float32, device=device)
    cols[2] = 1e9  # rejected main-chain draft runaway
    cols[4] = torch.tensor([1.5, -2.5, 3.5, -4.5], dtype=torch.float32, device=device)
    compact_rows_f32(cols, win_src, win_dst, 1)
    assert torch.equal(cols[2], cols[4])


def test_compact_all_caches_by_row_matches_individual_0ulp():
    device = torch.device("cuda")
    torch.manual_seed(123)
    num_reqs = 5
    num_toks = 40
    win_src = torch.tensor([3, -1, 17, 25, -1], dtype=torch.int32, device=device)
    win_dst = torch.tensor([1, 5, 14, 21, 30], dtype=torch.int32, device=device)

    # 3 distinct metadata groups matching real layout patterns
    group_slots = []
    for g in range(3):
        ss = torch.randint(1, 200, (num_toks,), dtype=torch.int32, device=device)
        ds = torch.randint(1, 200, (num_toks,), dtype=torch.int64, device=device)
        # Ensure winning src != dst and distinct across requests
        ss[3] = 20 + g
        ds[1] = 240 + g
        ss[17] = 60 + g
        ds[14] = 280 + g
        ss[25] = 100 + g
        ds[21] = 320 + g
        group_slots.append((ss, ds))

    specs = (
        [("paged", 64, 528, 0) for _ in range(40)]
        + [("paged", 64, 288, 1) for _ in range(4)]
        + [("indexer_k", 64, 68, 1) for _ in range(4)]
        + [("paged", 32, 4096, 2) for _ in range(3)]
        + [("paged", 32, 530, 0)]  # unaligned odd-4B fallback (kind=0)
    )
    pages = 12
    ref_caches = []
    got_caches = []
    c_ptrs, p_strides, s_ptrs, d_ptrs = [], [], [], []
    s_lens, d_lens, p_sizes, r_bytes, kinds = [], [], [], [], []

    for kind, ps, rb, g in specs:
        stride = ps * rb + (64 if kind == "paged" and rb == 528 else 0)
        buf = torch.randint(0, 256, (pages, stride), dtype=torch.uint8, device=device)
        buf_ref = buf.clone()
        buf_got = buf.clone()
        ss, ds = group_slots[g]
        if kind == "indexer_k":
            compact_indexer_k_records_by_row(buf_ref, win_src, win_dst, ss, ds, ps, num_reqs)
            k_id = 1
        else:
            compact_paged_records_by_row(buf_ref, win_src, win_dst, ss, ds, ps, rb, num_reqs)
            k_id = 2 if (int(buf_got.data_ptr()) % 4 == 0 and stride % 4 == 0 and rb % 4 == 0) else 0
        ref_caches.append(buf_ref)
        got_caches.append(buf_got)
        c_ptrs.append(int(buf_got.data_ptr()))
        p_strides.append(stride)
        s_ptrs.append(int(ss.data_ptr()))
        d_ptrs.append(int(ds.data_ptr()))
        s_lens.append(int(ss.shape[0]))
        d_lens.append(int(ds.shape[0]))
        p_sizes.append(ps)
        r_bytes.append(rb)
        kinds.append(k_id)

    compact_all_caches_by_row(
        torch.tensor(c_ptrs, dtype=torch.int64, device=device),
        torch.tensor(p_strides, dtype=torch.int64, device=device),
        torch.tensor(s_ptrs, dtype=torch.int64, device=device),
        torch.tensor(d_ptrs, dtype=torch.int64, device=device),
        torch.tensor(s_lens, dtype=torch.int32, device=device),
        torch.tensor(d_lens, dtype=torch.int32, device=device),
        torch.tensor(p_sizes, dtype=torch.int32, device=device),
        torch.tensor(r_bytes, dtype=torch.int32, device=device),
        torch.tensor(kinds, dtype=torch.int32, device=device),
        win_src,
        win_dst,
        num_reqs,
    )
    for i, (r, g) in enumerate(zip(ref_caches, got_caches)):
        assert torch.equal(r, g), f"mismatch on cache {i} ({specs[i]})"


def test_compact_rows_bf16_batch_matches_single_0ulp():
    device = torch.device("cuda")
    torch.manual_seed(456)
    num_reqs = 4
    win_src = torch.tensor([6, -1, 11, 2], dtype=torch.int32, device=device)
    win_dst = torch.tensor([1, 4, 8, 2], dtype=torch.int32, device=device)  # includes src==dst

    shapes = [
        (16, 4096, 4096),   # aligned even width
        (16, 4096, 4224),   # aligned non-contiguous stride
        (16, 4095, 4095),   # odd width fallback (16-bit copy)
        (16, 256, 256),     # small aligned
        (16, 513, 515),     # odd width + odd stride
        (16, 7168, 7168),   # DS4.1 hidden width
    ]
    refs, gots = [], []
    for rows, w, stride in shapes:
        base = torch.randn((rows, stride), dtype=torch.bfloat16, device=device)
        r = base.clone()[:, :w]
        g = base.clone()[:, :w]
        compact_rows_bf16(r, win_src, win_dst, num_reqs)
        refs.append(r)
        gots.append(g)

    cache = {}
    compact_rows_bf16_batch(gots, win_src, win_dst, num_reqs, cache=cache)
    # Second call exercises descriptor cache hit path
    compact_rows_bf16_batch(gots, win_src, win_dst, num_reqs, cache=cache)
    assert len(cache) == 1
    for i, (r, g) in enumerate(zip(refs, gots)):
        assert torch.equal(r.view(torch.int16), g.view(torch.int16)), f"mismatch on tensor {i}"


@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
def test_scatter_top2_buffers_exact(idx_dtype):
    device = torch.device("cuda")
    torch.manual_seed(789)
    max_reqs, num_reqs, n_spec = 8, 4, 5
    idx_map = torch.tensor([6, 2, 0, 5], dtype=idx_dtype, device=device)
    src_ru = torch.randint(10, 50000, (num_reqs, n_spec), dtype=torch.int64, device=device)
    src_mg = torch.rand((num_reqs, n_spec), dtype=torch.float32, device=device) * 4.0

    for has_top2, active_spec in [(True, n_spec), (True, 3), (False, n_spec)]:
        dst_ru = torch.full((max_reqs, n_spec), 99999, dtype=torch.int64, device=device)
        dst_mg = torch.full((max_reqs, n_spec), 77.0, dtype=torch.float32, device=device)
        scatter_top2_buffers(dst_ru, dst_mg, src_ru, src_mg, idx_map, num_reqs, active_spec, has_top2)
        mapped = set(idx_map.tolist())
        for r in range(max_reqs):
            if r not in mapped:
                assert (dst_ru[r] == 99999).all()
                assert (dst_mg[r] == 77.0).all()
        for b, r in enumerate(idx_map.tolist()):
            for k in range(n_spec):
                if has_top2 and k < active_spec:
                    assert dst_ru[r, k].item() == src_ru[b, k].item()
                    assert dst_mg[r, k].item() == src_mg[b, k].item()
                else:
                    assert dst_ru[r, k].item() == -1
                    assert dst_mg[r, k].item() == 1e6


def test_pack_tau_free_separates_free_from_swap():
    device = torch.device("cuda")
    n_spec = 5
    # nd=5, dead_cut=3 -> 2 free slots available.
    # p=[0.5,0.9,0.4,0.9,0.9] -> S=[1.0, 0.5, 0.45, 0.18, ...].
    # At k=0, m=0.2 (bucket 0), p_hit=(0.52,0.40,0.35,0.10): ev[0] = 1.0*0.5*0.52 = 0.26.
    for tau_leaf, tau_free, allow_swap, exp_L, exp_M, exp_free, exp_swap in [
        (0.15, 0.20, True, 3, 1, 1, 0),   # ev=0.26 >= tau_free=0.20 -> free slot
        (0.15, 0.28, True, 2, 1, 0, 1),   # ev=0.26 < tau_free=0.28 -> swap (0.26 > S[3]+0.02=0.20)
        (0.15, 0.28, False, 3, 0, 0, 0),  # ev=0.26 < tau_free=0.28, swap off -> no leaf
    ]:
        state = TreeDecodeState(1, 6, n_spec, device)
        cu = torch.tensor([0, 6], dtype=torch.int32, device=device)
        qsl = cu.clone()
        idx_map = torch.tensor([0], dtype=torch.int64, device=device)
        seq_lens = torch.tensor([50], dtype=torch.int32, device=device)
        prefill_len = torch.tensor([10], dtype=torch.int32, device=device)
        dead_cut = torch.tensor([3], dtype=torch.int32, device=device)
        input_ids = torch.arange(6, dtype=torch.int32, device=device)
        positions = torch.arange(6, dtype=torch.int64, device=device)
        conf = torch.tensor([[0.5, 0.9, 0.4, 0.9, 0.9]], dtype=torch.float32, device=device)
        state.runner_up_tokens.copy_(torch.tensor([[777, 888, 999, 111, 222]], dtype=torch.int64, device=device))
        state.top2_margins.copy_(torch.tensor([[0.2, 5.0, 5.0, 5.0, 5.0]], dtype=torch.float32, device=device))
        is_pad = torch.zeros(6, dtype=torch.uint8, device=device)

        pack_top2_tree_into(
            input_ids, positions, idx_map, qsl, seq_lens, prefill_len, cu, dead_cut,
            conf, is_pad, state, tau_leaf=tau_leaf, tau_free=tau_free, max_leaves=2,
            allow_swap=allow_swap, swap_margin=0.02, p_hit=(0.52, 0.40, 0.35, 0.10),
            record_stats=True,
        )
        assert state.tree_main_len[0].item() == exp_L
        assert state.tree_num_leaves[0].item() == exp_M
        assert state.stats[2].item() == exp_free
        assert state.stats[3].item() == exp_swap


def test_tree_greedy_rejection_row_topk_layout():
    """Verify tree_greedy_rejection_sample matches reference for c88 row_topk layout (pair_width=2*k, idx_offset=k)."""
    from spark_ds41.spec_decode.top2_tree import (
        TreeDecodeState,
        tree_greedy_rejection_sample,
    )

    device = "cuda"
    torch.manual_seed(2026)
    num_reqs = 2
    steps = 5
    k = 4
    tp = 3
    pair_width = 2 * k
    idx_offset = k
    max_leaves = 2
    ts = TreeDecodeState(num_reqs, 64, steps, device, max_leaves=max_leaves)

    # Req 0: 3 main drafts (10,20,30), leaf at depth 1 token 99 -> row 4
    # Req 1: 2 main drafts (40,50), leaf at depth 0 token 77 -> row 8
    ts.tree_main_len[:2].copy_(torch.tensor([3, 2], dtype=torch.int32, device=device))
    ts.tree_num_leaves[:2].copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
    ts.tree_leaf_depth[:2, 0].copy_(torch.tensor([1, 0], dtype=torch.int32, device=device))
    ts.tree_leaf_row[:2, 0].copy_(torch.tensor([4, 8], dtype=torch.int32, device=device))
    ts.tree_leaf_token[:2, 0].copy_(torch.tensor([99, 77], dtype=torch.int64, device=device))

    cu_num_logits = torch.tensor([0, 5, 9], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 5, 9], dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([0, 1], dtype=torch.int64, device=device)
    drafts = torch.tensor([0, 10, 20, 30, 99, 0, 40, 50, 77], dtype=torch.int64, device=device)

    # Build row_topk [9, tp * 2 * k] with highest logit in rank r, candidate c
    row_topk = torch.full((9, tp * pair_width), -1e9, dtype=torch.float32, device=device)
    # Req 0 targets: pos0=10 (rank 1), pos1=99 (rank 2, triggers leaf row 4!), pos4=123 (rank 0)
    # Req 1 targets: pos0=77 (rank 0, triggers leaf row 8!), pos3=456 (rank 2)
    def set_winner(row, rank, tok, val=10.0):
        row_topk[row, rank * pair_width + 0] = val
        row_topk[row, rank * pair_width + idx_offset] = float(tok)

    set_winner(0, 1, 10)
    set_winner(1, 2, 99)
    set_winner(2, 0, 22)
    set_winner(3, 0, 33)
    set_winner(4, 0, 123)
    set_winner(5, 0, 77)
    set_winner(6, 1, 55)
    set_winner(7, 1, 66)
    set_winner(8, 2, 456)

    sampled, num_sampled = tree_greedy_rejection_sample(
        row_topk,
        drafts,
        cu_num_logits,
        query_start_loc,
        steps,
        ts,
        pair_width=pair_width,
        idx_offset=idx_offset,
        idx_mapping=idx_mapping,
    )
    assert num_sampled[:2].tolist() == [3, 2]
    assert sampled[0, :3].tolist() == [10, 99, 123]
    assert sampled[1, :2].tolist() == [77, 456]
    assert ts.tree_win_src_row[:2].tolist() == [4, 8]
    assert ts.tree_win_dst_row[:2].tolist() == [2, 6]


@pytest.mark.parametrize("row_group", [3, 4])
def test_indexer_dense_fast_tree_0ulp(row_group):
    """Verify c88 __tl_score_rows_dense_fast_tree<R> matches reference 0-ULP when self slot overrides."""
    from spark_ds41.tilelang import indexer as tl_idx

    device = "cuda"
    torch.manual_seed(3000 + row_group)
    rows = 8
    page_size = 64
    width = 256
    pool_pages = 8
    pbytes = tl_idx.page_bytes(page_size)
    k_pool = torch.randint(0, 256, (pool_pages, pbytes), dtype=torch.uint8, device=device)
    # Give scales valid non-NaN UE8M0 range
    for p_i in range(pool_pages):
        k_pool[p_i, page_size * 64 :] = torch.randint(120, 132, (page_size * 4,), dtype=torch.uint8, device=device)
    q_packed = torch.randint(0, 256, (rows, 32, 64), dtype=torch.uint8, device=device)
    q_scales = torch.randint(120, 132, (rows, 32, 4), dtype=torch.uint8, device=device)
    weights = (torch.randn(rows, 32, dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
    page_table = torch.tensor(
        [[1, 2, 3, 4]] * rows, dtype=torch.int32, device=device
    )
    lengths = torch.full((rows,), 200, dtype=torch.int32, device=device)
    active = torch.tensor([width], dtype=torch.int32, device=device)

    # Set leaf self override on rows 1 and 5 pointing to scratch page 0 slots
    self_logical = torch.full((rows,), -1, dtype=torch.int32, device=device)
    self_k_slot = torch.full((rows,), -1, dtype=torch.int32, device=device)
    self_logical[1] = 199
    self_k_slot[1] = 5
    self_logical[5] = 73
    self_k_slot[5] = 17

    kern_tree = tl_idx.indexer_score_v41(
        width, page_size, False, max_ctas=144, row_group=row_group, use_tree=True
    )
    kern_lin = tl_idx.indexer_score_v41(
        width, page_size, False, max_ctas=144, row_group=row_group, use_tree=False
    )

    scores_tree = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    kern_tree(
        q_packed.view(torch.int8),
        q_scales.view(torch.uint32).reshape(rows, -1),
        weights,
        k_pool.view(torch.int8),
        k_pool.view(torch.uint32),
        page_table,
        lengths,
        active,
        scores_tree,
        self_logical,
        self_k_slot,
    )

    # Build materialized per-row cache copies with scratch slot copied into canonical slot
    for r in range(rows):
        kp = k_pool.clone()
        sl = int(self_logical[r].item())
        ss = int(self_k_slot[r].item())
        if sl >= 0 and ss >= 0:
            dst_pg = int(page_table[r, sl // page_size].item())
            dst_off = sl % page_size
            src_pg = ss // page_size
            src_off = ss % page_size
            kp[dst_pg, dst_off * 64 : (dst_off + 1) * 64] = k_pool[src_pg, src_off * 64 : (src_off + 1) * 64]
            sbase = page_size * 64
            kp[dst_pg, sbase + dst_off * 4 : sbase + (dst_off + 1) * 4] = k_pool[src_pg, sbase + src_off * 4 : sbase + (src_off + 1) * 4]
        sc_ref = torch.empty((1, width), dtype=torch.bfloat16, device=device)
        kern_lin(
            q_packed[r : r + 1].view(torch.int8),
            q_scales[r : r + 1].view(torch.uint32).reshape(1, -1),
            weights[r : r + 1],
            kp.view(torch.int8),
            kp.view(torch.uint32),
            page_table[r : r + 1],
            lengths[r : r + 1],
            active,
            sc_ref,
        )
        ext = int(lengths[r].item())
        assert torch.equal(
            scores_tree[r, :ext].view(torch.uint16),
            sc_ref[0, :ext].view(torch.uint16),
        ), f"row {r} mismatch in dense_fast_tree rg={row_group}"


def test_indexer_fast_cand_tree_0ulp():
    """Verify c88 fast_cand indexer_score_v41(..., use_tree=True) matches reference 0-ULP."""
    from spark_ds41.tilelang import indexer as tl_idx

    device = "cuda"
    torch.manual_seed(4040)
    rows = 4
    page_size = 64
    width = 128
    blocks = width // 8
    pool_pages = 8
    pbytes = tl_idx.page_bytes(page_size)
    k_pool = torch.randint(0, 256, (pool_pages, pbytes), dtype=torch.uint8, device=device)
    for p_i in range(pool_pages):
        k_pool[p_i, page_size * 64 :] = torch.randint(120, 132, (page_size * 4,), dtype=torch.uint8, device=device)
    q_packed = torch.randint(0, 256, (rows, 32, 64), dtype=torch.uint8, device=device)
    q_scales = torch.randint(120, 132, (rows, 32, 4), dtype=torch.uint8, device=device)
    weights = (torch.randn(rows, 32, dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
    page_table = torch.tensor([[1, 2, 3, 4]] * rows, dtype=torch.int32, device=device)
    lengths = torch.full((rows,), 256, dtype=torch.int32, device=device)
    active = torch.tensor([256], dtype=torch.int32, device=device)
    # Candidate blocks covering logical positions 0..119 (including partial tail block)
    cands = torch.arange(blocks, dtype=torch.int32, device=device).unsqueeze(0).repeat(rows, 1)
    cand_lens = torch.tensor([120, 128, 70, 95], dtype=torch.int32, device=device)

    self_logical = torch.tensor([11, 65, -1, 90], dtype=torch.int32, device=device)
    self_k_slot = torch.tensor([3, 12, -1, 21], dtype=torch.int32, device=device)

    kern_tree = tl_idx.indexer_score_v41(width, page_size, True, max_ctas=256, use_tree=True)
    kern_lin = tl_idx.indexer_score_v41(width, page_size, True, max_ctas=256, use_tree=False)

    scores_tree = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    kern_tree(
        q_packed.view(torch.int8),
        q_scales.view(torch.uint32).reshape(rows, -1),
        weights,
        k_pool.view(torch.int8),
        k_pool.view(torch.uint32),
        page_table,
        lengths,
        active,
        cands,
        cand_lens,
        scores_tree,
        self_logical,
        self_k_slot,
    )

    for r in range(rows):
        kp = k_pool.clone()
        sl = int(self_logical[r].item())
        ss = int(self_k_slot[r].item())
        if sl >= 0 and ss >= 0:
            dst_pg = int(page_table[r, sl // page_size].item())
            dst_off = sl % page_size
            src_pg = ss // page_size
            src_off = ss % page_size
            kp[dst_pg, dst_off * 64 : (dst_off + 1) * 64] = k_pool[src_pg, src_off * 64 : (src_off + 1) * 64]
            sbase = page_size * 64
            kp[dst_pg, sbase + dst_off * 4 : sbase + (dst_off + 1) * 4] = k_pool[src_pg, sbase + src_off * 4 : sbase + (src_off + 1) * 4]
        sc_ref = torch.empty((1, width), dtype=torch.bfloat16, device=device)
        kern_lin(
            q_packed[r : r + 1].view(torch.int8),
            q_scales[r : r + 1].view(torch.uint32).reshape(1, -1),
            weights[r : r + 1],
            kp.view(torch.int8),
            kp.view(torch.uint32),
            page_table[r : r + 1],
            lengths[r : r + 1],
            active,
            cands[r : r + 1],
            cand_lens[r : r + 1],
            sc_ref,
        )
        ext = int(cand_lens[r].item())
        assert torch.equal(
            scores_tree[r, :ext].view(torch.uint16),
            sc_ref[0, :ext].view(torch.uint16),
        ), f"row {r} mismatch in fast_cand tree"


def test_tree_greedy_rejection_sample_fused_matches_unfused_and_alts():
    """Verify fused tree greedy rejection + counting + alternates matches unfused path 0-ULP,
    even when cu_num_logits[req] != query_start_loc[req]."""
    from spark_ds41.spec_decode.top2_tree import (
        TreeDecodeState,
        tree_greedy_rejection_sample,
        tree_greedy_rejection_sample_fused,
    )

    device = "cuda"
    torch.manual_seed(777)
    num_reqs = 2
    steps = 5
    k = 4
    tp = 3
    n_alts = 3
    pair_width = 2 * k
    idx_offset = k
    ts_ref = TreeDecodeState(num_reqs, 64, steps, device, max_leaves=2)
    ts_fus = TreeDecodeState(num_reqs, 64, steps, device, max_leaves=2)

    # Deliberately offset query_start_loc by +3 relative to cu_num_logits to verify win_lpos math!
    cu_num_logits = torch.tensor([0, 5, 9], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([3, 8, 12], dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([1, 0], dtype=torch.int64, device=device)
    seq_lens = torch.tensor([20, 5], dtype=torch.int32, device=device)
    # Req 1 is inactive (seq_lens[1]=5 < prefill_len[0]=10) to verify active masking.
    prefill_len = torch.tensor([10, 10], dtype=torch.int32, device=device)
    drafts = torch.tensor([0, 10, 20, 30, 99, 0, 40, 50, 77], dtype=torch.int64, device=device)

    for ts in (ts_ref, ts_fus):
        ts.tree_main_len[:2].copy_(torch.tensor([3, 2], dtype=torch.int32, device=device))
        ts.tree_num_leaves[:2].copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
        ts.tree_leaf_depth[:2, 0].copy_(torch.tensor([1, 0], dtype=torch.int32, device=device))
        # Leaf row in query_start_loc coords: req0 verify_start=3 -> leaf at lpos=4 -> lrow=7
        ts.tree_leaf_row[:2, 0].copy_(torch.tensor([7, 11], dtype=torch.int32, device=device))
        ts.tree_leaf_token[:2, 0].copy_(torch.tensor([99, 77], dtype=torch.int64, device=device))

    row_topk = torch.full((9, tp * pair_width), -1e9, dtype=torch.float32, device=device)
    def set_cands(row, entries):
        for rank, cands in entries.items():
            for ci, (tok, val) in enumerate(cands):
                row_topk[row, rank * pair_width + ci] = val
                row_topk[row, rank * pair_width + idx_offset + ci] = float(tok)

    set_cands(0, {1: [(10, 10.0), (11, 5.0)]})
    set_cands(1, {2: [(99, 12.0), (98, 4.0)]})
    # Bonus row for winning leaf of req0 is lpos=4 (logits row 4, query_start_loc row 7)
    set_cands(4, {0: [(123, 20.0), (200, 15.0)], 1: [(201, 18.0)], 2: [(202, 11.0), (203, 9.0)]})
    set_cands(5, {0: [(77, 10.0), (78, 8.0)]})
    set_cands(8, {0: [(456, 15.0), (457, 14.0)], 1: [(458, 12.0)], 2: [(459, 11.0)]})

    sampled_r, ns_r = tree_greedy_rejection_sample(
        row_topk, drafts, cu_num_logits, query_start_loc, steps, ts_ref,
        pair_width=pair_width, idx_offset=idx_offset, idx_mapping=idx_mapping,
    )
    sampled_f, ns_f, nrej_f, alts_f = tree_greedy_rejection_sample_fused(
        row_topk, drafts, cu_num_logits, query_start_loc, steps,
        seq_lens, prefill_len, ts_fus, idx_mapping,
        pair_width=pair_width, idx_offset=idx_offset, k=k, num_alternates=n_alts,
    )
    assert torch.equal(sampled_f[0, :3], sampled_r[0, :3])
    assert sampled_f[0, :3].tolist() == [10, 99, 123]
    assert ns_f.tolist() == [3, 0]
    assert nrej_f.tolist() == [2, 0]
    assert alts_f is not None
    # Req0 bonus row 4 excluding 123: top-3 are 201 (18.0), 200 (15.0), 202 (11.0)
    assert alts_f[0].tolist() == [201, 200, 202]
    assert ts_fus.tree_win_leaf[:2].tolist() == ts_ref.tree_win_leaf[:2].tolist()
    assert ts_fus.tree_win_src_row[:2].tolist() == ts_ref.tree_win_src_row[:2].tolist()
    assert ts_fus.tree_win_dst_row[:2].tolist() == ts_ref.tree_win_dst_row[:2].tolist()


def test_mask_tree_sink_flags_and_compact_post_verify():
    """Verify fused mask_tree_sink_flags and compact_post_verify match unfused ops 0-ULP."""
    from spark_ds41.spec_decode.top2_tree import (
        compact_post_verify,
        compact_rows_bf16,
        compact_rows_f32,
        compact_sink_state,
        mask_tree_sink_flags,
    )

    device = "cuda"
    torch.manual_seed(999)
    n = 16
    flags = torch.randint(0, 2, (n,), dtype=torch.int8, device=device)
    is_pad = torch.zeros((n,), dtype=torch.uint8, device=device)
    is_pad[[1, 5, 12]] = 1
    is_leaf = torch.zeros((n,), dtype=torch.uint8, device=device)
    is_leaf[[2, 7, 12]] = 1

    flags_ref = flags.masked_fill(is_pad.bool(), 0)
    cut_ref = flags_ref.masked_fill(is_leaf.bool(), 0)

    flags_fus = flags.clone()
    cut_fus = torch.empty((n,), dtype=torch.int8, device=device)
    mask_tree_sink_flags(flags_fus, is_pad, is_leaf, cut_fus)
    assert torch.equal(flags_fus, flags_ref)
    assert torch.equal(cut_fus, cut_ref)

    hidden = torch.randn((n, 4096), dtype=torch.bfloat16, device=device)
    sflags = torch.randint(0, 2, (n,), dtype=torch.int8, device=device)
    svals = torch.randn((n,), dtype=torch.float32, device=device)
    scols = torch.randn((n, 16), dtype=torch.float32, device=device)
    src = torch.tensor([6, -1, 14, 9], dtype=torch.int32, device=device)
    dst = torch.tensor([2, -1, 10, 9], dtype=torch.int32, device=device)

    h_r, sf_r, sv_r, sc_r = hidden.clone(), sflags.clone(), svals.clone(), scols.clone()
    compact_rows_bf16(h_r, src, dst, 4)
    compact_sink_state(sf_r, sv_r, src, dst, 4)
    compact_rows_f32(sc_r, src, dst, 4)

    h_f, sf_f, sv_f, sc_f = hidden.clone(), sflags.clone(), svals.clone(), scols.clone()
    compact_post_verify(h_f, sf_f, sv_f, sc_f, src, dst, 4)

    assert torch.equal(h_f.view(torch.uint16), h_r.view(torch.uint16))
    assert torch.equal(sf_f, sf_r)
    assert torch.equal(sv_f.view(torch.uint32), sv_r.view(torch.uint32))
    assert torch.equal(sc_f.view(torch.uint32), sc_r.view(torch.uint32))



@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scatter_top2_buffers_compact_margin_stride():
    from spark_ds41.spec_decode.top2_tree import scatter_top2_buffers

    device = torch.device("cuda")
    max_reqs, num_reqs, max_drafts, active_spec = 8, 4, 7, 5
    dst_ru = torch.full((max_reqs, max_drafts), -99, dtype=torch.int64, device=device)
    dst_mg = torch.full((max_reqs, max_drafts), -99.0, dtype=torch.float32, device=device)
    src_ru = torch.arange(num_reqs * max_drafts, dtype=torch.int64, device=device).view(
        num_reqs, max_drafts
    ) + 100
    # Compact (num_reqs, active_spec) margin buffer as produced by DSpark 5/7 short-block steps.
    src_mg = torch.arange(num_reqs * active_spec, dtype=torch.float32, device=device).view(
        num_reqs, active_spec
    ) * 0.25 + 1.0
    idx_mapping = torch.tensor([5, 1, 7, 2], dtype=torch.int64, device=device)

    scatter_top2_buffers(
        dst_ru, dst_mg, src_ru, src_mg, idx_mapping, num_reqs, active_spec, True
    )
    for b in range(num_reqs):
        req = int(idx_mapping[b].item())
        assert torch.equal(dst_ru[req, :active_spec], src_ru[b, :active_spec])
        assert torch.equal(dst_mg[req, :active_spec], src_mg[b, :active_spec])
        assert torch.all(dst_ru[req, active_spec:] == -1)
        assert torch.all(dst_mg[req, active_spec:] == 1e6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dspark_propose_fullgraph_replay_margin_stride():
    """Verify DSparkSpeculator.propose() preserves compact margin stride across CUDA graph replay."""
    from types import SimpleNamespace
    from spark_ds41.spec_decode.dflash import DFlashSpeculator
    from spark_ds41.spec_decode.dspark import DSparkSpeculator

    device = torch.device("cuda")
    max_reqs, n_spec = 16, 7

    def _make_stub():
        s = object.__new__(DSparkSpeculator)
        s.num_speculative_steps = n_spec
        s.draft_runner_up_tokens = torch.zeros(
            (max_reqs, n_spec), dtype=torch.int64, device=device
        )
        s._draft_top2_margins_flat = torch.zeros(
            max_reqs * n_spec, dtype=torch.float32, device=device
        )
        s.draft_top2_margins = s._draft_top2_margins_flat.view(max_reqs, n_spec)
        s.draft_tokens = torch.zeros((max_reqs, n_spec), dtype=torch.int64, device=device)
        s._enable_top2_branch = True
        s.model = SimpleNamespace(draft_logits_local_layout=("bf16", 128, 64))
        s._graph_propose_meta = {}
        s._tree_state = SimpleNamespace(
            runner_up_tokens=torch.full((max_reqs, n_spec), -99, dtype=torch.int64, device=device),
            top2_margins=torch.full((max_reqs, n_spec), -99.0, dtype=torch.float32, device=device),
        )
        return s

    orig_propose = DFlashSpeculator.propose
    try:
        # 1) Compact query_len=5, num_reqs=16, batch_desc.num_tokens=80 (no _sample_sequential call).
        s = _make_stub()
        s._graph_propose_meta[(80, 5)] = (5, True, 5, True)
        expected_ru = torch.arange(16 * n_spec, dtype=torch.int64, device=device).view(16, n_spec) + 1000
        expected_mg = torch.arange(16 * 5, dtype=torch.float32, device=device).view(16, 5) * 0.1 + 0.5
        s.draft_runner_up_tokens.copy_(expected_ru)
        s._draft_top2_margins_flat[: 16 * 5].copy_(expected_mg.reshape(-1))
        # Poison tail beyond 16*5 with zeros so stride-7 misread would look like bucket-0!
        s._draft_top2_margins_flat[16 * 5 :].zero_()
        idx_map = torch.tensor(list(reversed(range(16))), dtype=torch.int64, device=device)
        ib = SimpleNamespace(num_reqs=16, idx_mapping=idx_map)

        def _fake_replay_compact(self, input_batch, *args, **kwargs):
            self._on_fullgraph_replay(SimpleNamespace(num_tokens=80), 5, 5, True)
            return self.draft_tokens[: input_batch.num_reqs]

        DFlashSpeculator.propose = _fake_replay_compact
        s.propose(ib, num_speculative_tokens=5)
        for b in range(16):
            req = int(idx_map[b].item())
            assert torch.equal(s._tree_state.runner_up_tokens[req, :5], expected_ru[b, :5])
            assert torch.equal(s._tree_state.top2_margins[req, :5], expected_mg[b, :5])
            assert torch.all(s._tree_state.runner_up_tokens[req, 5:] == -1)
            assert torch.all(s._tree_state.top2_margins[req, 5:] == 1e6)

        # 2) Padded compact replay: num_reqs=9, batch_desc.num_tokens=50, step_query_per_req=5.
        s = _make_stub()
        s._graph_propose_meta[(50, 5)] = (5, True, 5, True)
        expected_ru = torch.arange(10 * n_spec, dtype=torch.int64, device=device).view(10, n_spec) + 2000
        expected_mg = torch.arange(10 * 5, dtype=torch.float32, device=device).view(10, 5) * 0.25 + 1.0
        s.draft_runner_up_tokens[:10].copy_(expected_ru)
        s._draft_top2_margins_flat[: 10 * 5].copy_(expected_mg.reshape(-1))
        idx_map = torch.tensor([12, 3, 7, 1, 14, 0, 8, 5, 11], dtype=torch.int64, device=device)
        ib = SimpleNamespace(num_reqs=9, idx_mapping=idx_map)

        def _fake_replay_padded(self, input_batch, *args, **kwargs):
            self._on_fullgraph_replay(SimpleNamespace(num_tokens=50), 5, 5, True)
            return self.draft_tokens[: input_batch.num_reqs]

        DFlashSpeculator.propose = _fake_replay_padded
        s.propose(ib, num_speculative_tokens=5)
        for b in range(9):
            req = int(idx_map[b].item())
            assert torch.equal(s._tree_state.runner_up_tokens[req, :5], expected_ru[b, :5])
            assert torch.equal(s._tree_state.top2_margins[req, :5], expected_mg[b, :5])
            assert torch.all(s._tree_state.runner_up_tokens[req, 5:] == -1)
            assert torch.all(s._tree_state.top2_margins[req, 5:] == 1e6)

        # 3) Non-compact query_len=7 replay: num_reqs=2, batch_desc.num_tokens=14 (also tests fallback path).
        s = _make_stub()
        expected_ru = torch.arange(2 * n_spec, dtype=torch.int64, device=device).view(2, n_spec) + 3000
        expected_mg = torch.arange(2 * n_spec, dtype=torch.float32, device=device).view(2, n_spec) * 0.5 + 0.25
        s.draft_runner_up_tokens[:2].copy_(expected_ru)
        s.draft_top2_margins[:2].copy_(expected_mg)
        idx_map = torch.tensor([6, 2], dtype=torch.int64, device=device)
        ib = SimpleNamespace(num_reqs=2, idx_mapping=idx_map)

        def _fake_replay_full(self, input_batch, *args, **kwargs):
            self._on_fullgraph_replay(SimpleNamespace(num_tokens=14), 7, 7, False)
            return self.draft_tokens[: input_batch.num_reqs]

        DFlashSpeculator.propose = _fake_replay_full
        s.propose(ib, num_speculative_tokens=7)
        for b in range(2):
            req = int(idx_map[b].item())
            assert torch.equal(s._tree_state.runner_up_tokens[req], expected_ru[b])
            assert torch.equal(s._tree_state.top2_margins[req], expected_mg[b])

        # 4) num_speculative_tokens=0 early return invalidates runner-up/margins.
        def _fake_replay_zero(self, input_batch, *args, **kwargs):
            return self.draft_tokens[: input_batch.num_reqs]

        DFlashSpeculator.propose = _fake_replay_zero
        s.propose(ib, num_speculative_tokens=0)
        for b in range(2):
            req = int(idx_map[b].item())
            assert torch.all(s._tree_state.runner_up_tokens[req] == -1)
            assert torch.all(s._tree_state.top2_margins[req] == 1e6)
    finally:
        DFlashSpeculator.propose = orig_propose
