"""Parity tests for int/crf_device.py against int/tests/crf_agg_reference.py."""

from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from int.crf_device import make_crf_device_fn
from int.tokfun_loader import longest_slot_from_edges
from int.tests.crf_agg_reference import nll_and_grads

L = 16


def _random_rows(rng, M, N, S, d, n_rows_filled=None):
    """Random per-row DAGs in flat CSR form + gold single-byte paths.

    Returns (csr dict, per-row edge lists for the reference, gold arrays).
    Slots are drawn from a shared global pool so several edges (also across
    rows) share slots, exercising the fold-onto-slots gradient accumulation.
    """
    filled = M if n_rows_filled is None else n_rows_filled
    rows, ebs, dms, slots = [], [], [], []
    ref_edges = [[] for _ in range(M)]   # per row: (st, en, slot)
    ref_gold = [[] for _ in range(M)]    # per row: edge indices into ref_edges
    text_len = np.zeros(M, np.int32)
    D = N + 1
    gold_ends = np.zeros((M, D), np.int32)
    gold_valid = np.zeros((M, D), bool)
    gold_slot = np.full((M, D), -1, np.int32)
    for m in range(filled):
        tl = int(rng.integers(2, N + 1))
        text_len[m] = tl
        for en in range(1, tl + 1):
            # guaranteed single-byte edge (gold path), plus random extras.
            # Spans are unique per row (a span determines its byte content and
            # hence its slot in real data — the dense band has one cell each).
            spans = {(en - 1, en)}
            for _ in range(int(rng.integers(0, 3))):
                st = int(rng.integers(max(0, en - L), en))
                spans.add((st, en))
            for (st, en_) in sorted(spans):
                sl = int(rng.integers(0, S))
                ref_edges[m].append((st, en_, sl))
                rows.append(m)
                ebs.append(en_ - 1)
                dms.append(en_ - st - 1)
                slots.append(sl)
        # gold = the single-byte path
        single = {en: k for k, (st, en, sl) in enumerate(ref_edges[m])
                  if st == en - 1}
        ref_gold[m] = [single[b] for b in range(1, tl + 1)]
        gold_ends[m, :tl] = np.arange(1, tl + 1)
        gold_valid[m, :tl] = True
        gold_slot[m, :tl] = [ref_edges[m][e][2] for e in ref_gold[m]]
    csr = dict(
        row=np.asarray(rows, np.int64), eb=np.asarray(ebs, np.int64),
        dm=np.asarray(dms, np.int64), slot=np.asarray(slots, np.int64),
    )
    return (csr, ref_edges, ref_gold, text_len, gold_slot, gold_ends,
            gold_valid)


def _pad_csr(csr, E_pad):
    E = csr["row"].size
    assert E <= E_pad
    out = {}
    for k, fill in (("row", -1), ("eb", 0), ("dm", 0), ("slot", -1)):
        a = np.full(E_pad, fill, np.int32)
        a[:E] = csr[k]
        out[k] = a
    return out


def _no_ctx(S, M, N):
    """(u, v_tok, longest_slot) that switch the context term off."""
    z = jnp.zeros((S, 1), jnp.float32)
    return z, z, jnp.full((M, N + 1), -1, jnp.int32)


def _reference_totals(ref_edges, ref_gold, text_len, s, u, v):
    """Sum the per-row reference NLL/grads."""
    S, d = u.shape
    tot = dict(logZ=0.0, gold=0.0, gs=np.zeros(S), gu=np.zeros((S, d)),
               gvt=np.zeros((S, d)))
    for m, edges in enumerate(ref_edges):
        if not edges:
            continue
        nll, gs, gu, gvt, info = nll_and_grads(
            edges, ref_gold[m], s, u, v, int(text_len[m]))
        tot["logZ"] += info["logZ"]
        tot["gold"] += info["gold_score"]
        tot["gs"] += gs
        tot["gu"] += gu
        tot["gvt"] += gvt
    return tot


@pytest.mark.parametrize("custom_grad", [True, False])
@pytest.mark.parametrize("seed", [0, 1])
def test_parity_logz_gold_grads(seed, custom_grad):
    rng = np.random.default_rng(seed)
    M, N, S, d = 4, 12, 40, 3
    (csr, ref_edges, ref_gold, text_len, gold_slot, gold_ends,
     gold_valid) = _random_rows(rng, M, N, S, d, n_rows_filled=M - 1)
    ref = _reference_totals(
        ref_edges, ref_gold, text_len,
        s := rng.normal(size=S), u := rng.normal(size=(S, d)),
        v := rng.normal(size=(S, d)))

    E_pad = csr["row"].size + 17                # exercise CSR padding
    pad = _pad_csr(csr, E_pad)
    fn = make_crf_device_fn(M, N, L, d, custom_grad=custom_grad)
    args_tail = (
        jnp.asarray(pad["row"]), jnp.asarray(pad["eb"]),
        jnp.asarray(pad["dm"]), jnp.asarray(pad["slot"]),
    )
    gold_args = (jnp.asarray(text_len), jnp.asarray(gold_slot),
                 jnp.asarray(gold_ends), jnp.asarray(gold_valid))

    longest = longest_slot_from_edges(
        csr["row"], csr["eb"], csr["dm"], csr["slot"], M, N)

    def nll_fn(s_, u_, v_):
        logZ, gold, _ = fn(s_, u_, v_, *args_tail, jnp.asarray(longest),
                           *gold_args)
        return (logZ - gold).sum(), (logZ, gold)

    (nll, (logZ, gold)), grads = jax.value_and_grad(
        nll_fn, argnums=(0, 1, 2), has_aux=True)(
        jnp.asarray(s, jnp.float32), jnp.asarray(u, jnp.float32),
        jnp.asarray(v, jnp.float32))
    gs, gu, gvt = grads
    np.testing.assert_allclose(np.asarray(gu), ref["gu"], rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(np.asarray(gvt), ref["gvt"], rtol=2e-4, atol=2e-4)

    np.testing.assert_allclose(float(logZ.sum()), ref["logZ"], rtol=1e-5)
    np.testing.assert_allclose(float(gold.sum()), ref["gold"], rtol=1e-5)
    np.testing.assert_allclose(np.asarray(gs), ref["gs"], rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("custom_grad", [True, False])
def test_empty_rows_and_zero_text(custom_grad):
    fn = make_crf_device_fn(2, 8, L, 1, custom_grad=custom_grad)
    E = 5
    u, v, longest = _no_ctx(3, 2, 8)

    def nll_fn(s_):
        logZ, gold, _ = fn(
            s_, u, v,
            jnp.full((E,), -1, jnp.int32), jnp.zeros((E,), jnp.int32),
            jnp.zeros((E,), jnp.int32), jnp.full((E,), -1, jnp.int32),
            longest, jnp.zeros((2,), jnp.int32), jnp.full((2, 4), -1, jnp.int32),
            jnp.zeros((2, 4), jnp.int32), jnp.zeros((2, 4), bool))
        return (logZ - gold).sum(), (logZ, gold)

    (_, (logZ, gold)), gs = jax.value_and_grad(nll_fn, has_aux=True)(
        jnp.zeros((3,), jnp.float32))
    np.testing.assert_allclose(np.asarray(logZ), 0.0)
    np.testing.assert_allclose(np.asarray(gold), 0.0)
    np.testing.assert_allclose(np.asarray(gs), 0.0)


@pytest.mark.parametrize("custom_grad", [True, False])
def test_neutral_edges_no_grad(custom_grad):
    # slot == -1 edges are psi = 0 and valid, but carry no gradient: equivalent
    # to a reference run where the neutral edge is a real slot with s pinned to 0.
    rng = np.random.default_rng(3)
    M, N, S = 2, 8, 12
    (csr, ref_edges, ref_gold, text_len, gold_slot, gold_ends,
     gold_valid) = _random_rows(rng, M, N, S, 2)
    s = rng.normal(size=S)

    # one extra neutral whole-row edge per row (start 0 -> end text_len)
    neut_rows, neut_eb, neut_dm = [], [], []
    for m in range(M):
        tl = int(text_len[m])
        if 0 < tl <= L:
            neut_rows.append(m)
            neut_eb.append(tl - 1)
            neut_dm.append(tl - 1)
            ref_edges[m].append((0, tl, S))   # reference: real slot S, s=0
    csr_a = dict(
        row=np.concatenate([csr["row"], neut_rows]),
        eb=np.concatenate([csr["eb"], neut_eb]),
        dm=np.concatenate([csr["dm"], neut_dm]),
        slot=np.concatenate([csr["slot"], np.full(len(neut_rows), -1)]),
    )
    s_ref = np.concatenate([s, [0.0]])
    ref = _reference_totals(ref_edges, ref_gold, text_len, s_ref,
                            np.zeros((S + 1, 2)), np.zeros((S + 1, 2)))

    pad = _pad_csr(csr_a, csr_a["row"].size + 3)
    fn = make_crf_device_fn(M, N, L, 1, custom_grad=custom_grad)
    u, v, longest = _no_ctx(S, M, N)

    def nll_fn(s_):
        logZ, gold, _ = fn(
            s_, u, v, jnp.asarray(pad["row"]), jnp.asarray(pad["eb"]),
            jnp.asarray(pad["dm"]), jnp.asarray(pad["slot"]), longest,
            jnp.asarray(text_len), jnp.asarray(gold_slot),
            jnp.asarray(gold_ends), jnp.asarray(gold_valid))
        return (logZ - gold).sum(), logZ

    (nll, logZ), gs = jax.value_and_grad(nll_fn, has_aux=True)(
        jnp.asarray(s, jnp.float32))
    np.testing.assert_allclose(float(logZ.sum()), ref["logZ"], rtol=1e-5)
    np.testing.assert_allclose(np.asarray(gs), ref["gs"][:S], rtol=2e-4, atol=2e-4)


def _length_consistent_rows(rng, M, N, band, per_len):
    """Random DAGs whose slots have a well-defined token byte length.

    A real slot IS a token, so every edge carrying it spans the same number of
    bytes. `_random_rows` draws slots independently of span length and would
    break that invariant, which the score gauge depends on. Slots here are
    partitioned by length: slot j covers `slot_len[j]` bytes.
    """
    slot_len = np.repeat(np.arange(1, band + 1), per_len)         # [S]
    S = slot_len.size
    rows, ebs, dms, slots = [], [], [], []
    text_len = np.zeros(M, np.int32)
    D = N + 1
    gold_ends = np.zeros((M, D), np.int32)
    gold_valid = np.zeros((M, D), bool)
    gold_slot = np.full((M, D), -1, np.int32)

    def pick(length):
        return int((length - 1) * per_len + rng.integers(0, per_len))

    for m in range(M):
        tl = int(rng.integers(2, N + 1))
        text_len[m] = tl
        single = {}
        for en in range(1, tl + 1):
            spans = {(en - 1, en)}
            for _ in range(int(rng.integers(0, 3))):
                spans.add((int(rng.integers(max(0, en - band), en)), en))
            for (st, en_) in sorted(spans):
                sl = pick(en_ - st)
                rows.append(m); ebs.append(en_ - 1)
                dms.append(en_ - st - 1); slots.append(sl)
                if st == en_ - 1:
                    single[en_] = sl
        gold_ends[m, :tl] = np.arange(1, tl + 1)
        gold_valid[m, :tl] = True
        gold_slot[m, :tl] = [single[b] for b in range(1, tl + 1)]
    csr = dict(row=np.asarray(rows, np.int64), eb=np.asarray(ebs, np.int64),
               dm=np.asarray(dms, np.int64), slot=np.asarray(slots, np.int64))
    return csr, slot_len, text_len, gold_slot, gold_ends, gold_valid, S


def test_score_gauge_is_exactly_flat():
    """s += c * token_byte_length shifts every path by c * text_len: NLL invariant."""
    band, d = 6, 3
    rng = np.random.default_rng(17)
    M, N = 4, 10
    (csr, slot_len, text_len, gold_slot, gold_ends, gold_valid,
     S) = _length_consistent_rows(rng, M, N, band, per_len=4)
    pad = _pad_csr(csr, csr["row"].size + 7)
    longest = longest_slot_from_edges(
        csr["row"], csr["eb"], csr["dm"], csr["slot"], M, N)
    fn = make_crf_device_fn(M, N, band, d)

    s = jnp.asarray(rng.normal(size=S), jnp.float32)
    u = jnp.asarray(rng.normal(size=(S, d)), jnp.float32)
    v = jnp.asarray(rng.normal(size=(S, d)), jnp.float32)
    Lvec = jnp.asarray(slot_len, jnp.float32)

    def run(s_):
        return fn(s_, u, v, jnp.asarray(pad["row"]), jnp.asarray(pad["eb"]),
                  jnp.asarray(pad["dm"]), jnp.asarray(pad["slot"]),
                  jnp.asarray(longest), jnp.asarray(text_len),
                  jnp.asarray(gold_slot), jnp.asarray(gold_ends),
                  jnp.asarray(gold_valid))

    logZ0, gold0, _ = run(s)
    nll0 = np.asarray(logZ0 - gold0)
    for c in (-1.7, 0.4, 3.1):
        logZ, gold, _ = run(s + c * Lvec)
        # Each row shifts by exactly c * text_len, and the NLL not at all.
        np.testing.assert_allclose(
            np.asarray(logZ), np.asarray(logZ0) + c * text_len, rtol=2e-5, atol=2e-4)
        np.testing.assert_allclose(
            np.asarray(logZ - gold), nll0, rtol=2e-5, atol=2e-4)


def test_partition_edges_truncation():
    from int.crf_device import partition_edges
    rng = np.random.default_rng(11)
    M, n_shards, E = 8, 4, 60
    row = np.sort(rng.integers(0, M, E)).astype(np.int64)
    eb = rng.integers(0, 10, E).astype(np.int64)
    dm = np.minimum(rng.integers(0, L, E), eb)
    slot = rng.integers(0, 20, E).astype(np.int64)
    counts = [int((row // (M // n_shards) == k).sum()) for k in range(n_shards)]

    # roomy: nothing dropped, every edge present with localized rows
    er, eeb, edm, esl, offered = partition_edges(
        row, eb, dm, slot, M, n_shards, max(counts))
    np.testing.assert_array_equal(offered, counts)
    assert int((er >= 0).sum()) == E
    for k in range(n_shards):
        m = row // (M // n_shards) == k
        np.testing.assert_array_equal(er[k, :counts[k]],
                                      row[m] - k * (M // n_shards))
        np.testing.assert_array_equal(esl[k, :counts[k]], slot[m])

    # tight: tails dropped per shard, padding stays row == -1
    cap = max(1, max(counts) - 2)
    er2, _, _, _, offered2 = partition_edges(
        row, eb, dm, slot, M, n_shards, cap)
    np.testing.assert_array_equal(offered2, counts)
    dropped2 = int(np.maximum(offered2 - cap, 0).sum())
    assert dropped2 == sum(max(0, c - cap) for c in counts)
    assert int((er2 >= 0).sum()) == E - dropped2


def test_longest_slot_from_edges_bruteforce():
    rng = np.random.default_rng(7)
    M, N = 3, 10
    E = 60
    row = rng.integers(0, M, E)
    eb = rng.integers(0, N, E)
    dm = np.minimum(rng.integers(0, L, E), eb)
    slot = rng.integers(0, 20, E)
    got = longest_slot_from_edges(row.astype(np.int64), eb.astype(np.int64),
                                  dm.astype(np.int64), slot.astype(np.int64),
                                  M, N)
    want = np.full((M, N + 1), -1, np.int32)
    best = np.full((M, N + 1), -1, np.int64)
    for i in range(E):
        b = eb[i] + 1
        ln = dm[i] + 1
        if ln > best[row[i], b] or (ln == best[row[i], b]
                                    and slot[i] < want[row[i], b]):
            best[row[i], b] = ln
            want[row[i], b] = slot[i]
    np.testing.assert_array_equal(got, want)


def test_psi_l2_matches_autodiff():
    """psi^2 and its gradient (folded into the logZ coefficient) match autodiff."""
    rng = np.random.default_rng(7)
    M, N, S, d = 4, 12, 40, 3
    (csr, ref_edges, ref_gold, text_len, gold_slot, gold_ends,
     gold_valid) = _random_rows(rng, M, N, S, d, n_rows_filled=M - 1)
    pad = _pad_csr(csr, csr["row"].size + 17)
    longest = longest_slot_from_edges(
        csr["row"], csr["eb"], csr["dm"], csr["slot"], M, N)
    s = jnp.asarray(rng.normal(size=S), jnp.float32)
    u = jnp.asarray(rng.normal(size=(S, d)), jnp.float32)
    v = jnp.asarray(rng.normal(size=(S, d)), jnp.float32)

    def build(custom_grad):
        fn = make_crf_device_fn(M, N, L, d, custom_grad=custom_grad)

        def loss(s_, u_, v_):
            logZ, gold, psi_sq = fn(
                s_, u_, v_, jnp.asarray(pad["row"]), jnp.asarray(pad["eb"]),
                jnp.asarray(pad["dm"]), jnp.asarray(pad["slot"]),
                jnp.asarray(longest), jnp.asarray(text_len),
                jnp.asarray(gold_slot), jnp.asarray(gold_ends),
                jnp.asarray(gold_valid))
            return (logZ - gold).sum() + 0.37 * psi_sq.sum(), psi_sq
        return loss

    argnums = (0, 1, 2)
    (l_c, psq_c), g_c = jax.value_and_grad(
        build(True), argnums=argnums, has_aux=True)(s, u, v)
    (l_a, psq_a), g_a = jax.value_and_grad(
        build(False), argnums=argnums, has_aux=True)(s, u, v)

    np.testing.assert_allclose(np.asarray(psq_c), np.asarray(psq_a),
                               rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(l_c), float(l_a), rtol=1e-5)
    for a, b in zip(g_c, g_a):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b),
                                   rtol=2e-4, atol=2e-4)

    # Independent recomputation of sum over real edges of psi^2.
    C = np.where((longest >= 0)[..., None],
                 np.asarray(v)[np.clip(longest, 0, None)], 0.0)
    st = csr["eb"] - csr["dm"]
    psi = np.asarray(s)[csr["slot"]]
    psi = psi + (np.asarray(u)[csr["slot"]] * C[csr["row"], st]).sum(-1)
    expect = np.zeros(M)
    np.add.at(expect, csr["row"], psi ** 2)
    np.testing.assert_allclose(np.asarray(psq_c), expect, rtol=2e-5, atol=2e-5)


def test_psi_l2_gradient_is_zero_at_zero_psi():
    """No gradient from the penalty when psi is already 0 (2*psi == 0)."""
    M, N, S = 3, 8, 10
    rng = np.random.default_rng(11)
    (csr, _, _, text_len, gold_slot, gold_ends,
     gold_valid) = _random_rows(rng, M, N, S, 2)
    pad = _pad_csr(csr, csr["row"].size + 5)
    fn = make_crf_device_fn(M, N, L, 1)
    u, v, longest = _no_ctx(S, M, N)

    def psi_l2(s_):
        _, _, psi_sq = fn(
            s_, u, v, jnp.asarray(pad["row"]), jnp.asarray(pad["eb"]),
            jnp.asarray(pad["dm"]), jnp.asarray(pad["slot"]), longest,
            jnp.asarray(text_len), jnp.asarray(gold_slot),
            jnp.asarray(gold_ends), jnp.asarray(gold_valid))
        return psi_sq.sum()

    val, g = jax.value_and_grad(psi_l2)(jnp.zeros((S,), jnp.float32))
    np.testing.assert_allclose(float(val), 0.0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(g), 0.0, atol=1e-9)
