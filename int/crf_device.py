"""On-device semi-Markov CRF NLL for the tok-function loss (aggregate context).

The band is assembled from the loader's flat edge CSR:

  psi[row, eb, dm] = s[slot] + u[slot] . C[row, eb - dm]
  C[row, b] = v_tok[longest_slot[row, b]]   (longest real edge ending at b; -1 -> 0)

Edges: eb = last byte, dm = byte_len - 1, start = eb - dm. slot == -1 edges are
neutral (psi = 0, no gradient); row == -1 is CSR padding, scattered into a junk
tail (one cell per edge, so the scatter does not serialize) and sliced off.
The default backward is a fused custom VJP (beta scan + per-edge marginals folded
onto the slots); plain autodiff is kept as its test reference. All fp32.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from int.crf import _effective_psi, _forward, crf_log_partition, gold_path_score
from int.utils import LARGE_NEGATIVE

_REACHABLE = LARGE_NEGATIVE / 2


def _assemble_band(s, u, v_tok, edge_row, edge_eb, edge_dm, edge_slot,
                   longest_slot, M, N, L):
    """(psi, valid) dense band from scores + flat CSR, for the Viterbi kernel."""
    base = M * N * L
    present = edge_row >= 0
    real = present & (edge_slot >= 0)
    slot_c = jnp.clip(edge_slot, 0, None)
    C = jnp.where(
        (longest_slot >= 0)[..., None],
        v_tok.astype(jnp.float32)[jnp.clip(longest_slot, 0, None)],
        0.0,
    )
    row_c = jnp.clip(edge_row, 0, None)
    sb_c = jnp.clip(edge_eb - edge_dm, 0, None)
    psi_e = s.astype(jnp.float32)[slot_c]
    psi_e = psi_e + (u.astype(jnp.float32)[slot_c] * C[row_c, sb_c]).sum(-1)
    psi_e = jnp.where(real, psi_e, 0.0)
    E = psi_e.shape[0]
    dest = jnp.where(
        present,
        (edge_row * N + edge_eb) * L + edge_dm,
        base + jnp.arange(E, dtype=edge_row.dtype),
    )
    flat = jnp.full((base + E,), LARGE_NEGATIVE, jnp.float32).at[dest].set(psi_e)
    band = flat[:base].reshape(M, N, L)
    return band, band > _REACHABLE


def _make_local(M: int, N: int, L: int, custom_grad: bool):
    """Single-shard kernel over M (local) rows; see make_crf_device_fn.

    Under shard_map the backward returns per-shard partial slot gradients and
    shard_map's transpose psums them (an explicit psum would double-count)."""
    base = M * N * L

    def _scatter_band(vals, edge_row, edge_key, edge_dm, present):
        """Per-edge values -> dense [M, N, L] band (NEG elsewhere), keyed by
        `edge_key` (eb for the alpha band, start for the beta band)."""
        E = vals.shape[0]
        dest = jnp.where(
            present,
            (edge_row * N + edge_key) * L + edge_dm,
            base + jnp.arange(E, dtype=edge_row.dtype),
        )
        flat = jnp.full((base + E,), LARGE_NEGATIVE, jnp.float32).at[dest].set(vals)
        return flat[:base].reshape(M, N, L)

    def _build_C(token_vtok, longest_slot):
        return jnp.where(
            (longest_slot >= 0)[..., None],
            token_vtok.astype(jnp.float32)[jnp.clip(longest_slot, 0, None)],
            0.0,
        )                                                        # [M, N+1, d]

    def _psi_edges(s, u, C, edge_row, edge_eb, edge_dm, edge_slot):
        present = edge_row >= 0
        real = present & (edge_slot >= 0)
        slot_c = jnp.clip(edge_slot, 0, None)
        row_c = jnp.clip(edge_row, 0, None)
        sb_c = jnp.clip(edge_eb - edge_dm, 0, None)
        psi_e = s.astype(jnp.float32)[slot_c]
        psi_e = psi_e + (u.astype(jnp.float32)[slot_c] * C[row_c, sb_c]).sum(-1)
        return jnp.where(real, psi_e, 0.0), present, real, slot_c

    def _gold_score(s, u, C, gold_slot, gold_start, gold_valid):
        """Gold score read from the slots (gold edges are a subset of the edges)."""
        gslot = jnp.clip(gold_slot, 0, None)
        rows = jnp.arange(M, dtype=jnp.int32)[:, None]
        g = s.astype(jnp.float32)[gslot]                        # [M, D]
        g = g + (u.astype(jnp.float32)[gslot] * C[rows, gold_start]).sum(-1)
        return jnp.where(gold_valid, g, 0.0).sum(axis=1)

    def _beta(psi_start, text_len):
        """beta[m, b] = log total weight of suffix paths b -> text_len.
        `psi_start` [M, N, L]: psi of the edge starting at b with band dm."""
        tl = text_len.astype(jnp.int32)
        w0 = jnp.full((M, L), LARGE_NEGATIVE, jnp.float32)
        w0 = w0.at[:, 0].set(jnp.where(tl == N, 0.0, LARGE_NEGATIVE))
        psi_t = jnp.swapaxes(psi_start, 0, 1)[::-1]              # b = N-1 .. 0
        bs = jnp.arange(N - 1, -1, -1, dtype=jnp.int32)

        def step(w, xs):
            psi_b, b = xs
            # w[:, j] = beta[b + 1 + j]; edge (b, dm) reaches beta[b + dm + 1].
            val = jax.nn.logsumexp(psi_b + w, axis=-1)
            beta_b = jnp.where(
                b == tl, 0.0,
                jnp.where(b < tl, val, LARGE_NEGATIVE))
            w = jnp.concatenate([beta_b[:, None], w[:, : L - 1]], axis=1)
            return w, beta_b

        _, betas = jax.lax.scan(step, w0, (psi_t, bs))           # b = N-1 .. 0
        beta_n = jnp.where(tl == N, 0.0, LARGE_NEGATIVE)
        return jnp.concatenate([betas[::-1].T, beta_n[:, None]], axis=1)

    def _alpha_logz(psi_e, edge_row, edge_eb, edge_dm, present, text_len):
        band = _scatter_band(psi_e, edge_row, edge_eb, edge_dm, present)
        valid = band > _REACHABLE
        psi_eff = _effective_psi(band, valid, text_len)
        alpha = _forward(psi_eff, jax.nn.logsumexp)              # [M, N+1]
        logZ = jnp.take_along_axis(
            alpha, text_len[:, None].astype(jnp.int32), axis=1)[:, 0]
        return alpha, logZ

    def _psi_sq(psi_e, edge_row, real):
        """Per-row sum of psi^2 over real edges (per row so it shares the
        shard_map out_spec of logZ/gold)."""
        return jnp.zeros((M,), jnp.float32).at[jnp.clip(edge_row, 0, None)].add(
            jnp.where(real, psi_e * psi_e, 0.0))

    def _forward_impl(s, u, v_tok, edge_row, edge_eb, edge_dm, edge_slot,
                      longest_slot, text_len, gold_slot, gold_ends, gold_valid):
        C = _build_C(v_tok, longest_slot)
        psi_e, present, real, slot_c = _psi_edges(
            s, u, C, edge_row, edge_eb, edge_dm, edge_slot)
        alpha, logZ = _alpha_logz(psi_e, edge_row, edge_eb, edge_dm, present,
                                  text_len)
        prev_end = jnp.concatenate(
            [jnp.zeros_like(gold_ends[:, :1]), gold_ends[:, :-1]], axis=1)
        gold = _gold_score(s, u, C, gold_slot, prev_end, gold_valid)
        psi_sq = _psi_sq(psi_e, edge_row, real)
        return (logZ, gold, psi_sq), (psi_e, alpha, logZ, C, present, real,
                                      slot_c, prev_end)

    def fn(s, u, v_tok, edge_row, edge_eb, edge_dm, edge_slot, longest_slot,
           text_len, gold_slot, gold_ends, gold_valid):
        ints = (edge_row, edge_eb, edge_dm, edge_slot, longest_slot, text_len,
                gold_slot, gold_ends, gold_valid)

        @jax.custom_vjp
        def core(s, u, v_tok):
            out, _ = _forward_impl(s, u, v_tok, *ints)
            return out

        def core_fwd(s, u, v_tok):
            out, res = _forward_impl(s, u, v_tok, *ints)
            # ints ride the residuals: closing over forward-trace values breaks
            # under shard_map.
            return out, (res, u, ints)

        def core_bwd(saved, ct):
            (psi_e, alpha, logZ, C, present, real, slot_c,
             prev_end), u_in, ints_r = saved
            g_lz, g_gold, g_psq = ct                             # [M] each
            (edge_row, edge_eb, edge_dm, edge_slot, longest_slot, text_len,
             gold_slot, gold_ends, gold_valid) = ints_r

            row_c = jnp.clip(edge_row, 0, None)
            st_e = jnp.clip(edge_eb - edge_dm, 0, None)
            en_e = jnp.clip(edge_eb + 1, 0, N)

            psi_start = _scatter_band(psi_e, edge_row, st_e, edge_dm, present)
            beta = _beta(psi_start, text_len)
            a_e = alpha[row_c, st_e]
            b_e = beta[row_c, en_e]
            z_e = logZ[row_c]
            t = a_e + psi_e + b_e - z_e
            reachable = (
                present & (a_e > _REACHABLE) & (b_e > _REACHABLE)
                & (z_e > _REACHABLE)
            )
            mu = jnp.where(reachable, jnp.exp(jnp.minimum(t, 0.0)), 0.0)

            # dLoss/dpsi per edge: logZ marginal + the psi^2 term (2*psi); gold
            # folds separately with its own cotangent.
            c_e = jnp.where(
                real, g_lz[row_c] * mu + 2.0 * g_psq[row_c] * psi_e, 0.0)  # [E]
            gslot = jnp.clip(gold_slot, 0, None)                 # [M, D]
            c_g = jnp.where(gold_valid, g_gold[:, None], 0.0)    # [M, D]

            n_slots = u_in.shape[0]
            gs = jnp.zeros((n_slots,), jnp.float32).at[slot_c].add(c_e)
            gs = gs.at[gslot.reshape(-1)].add(c_g.reshape(-1))

            def fold_cols(n_rows, idx, w):
                # d scalar scatters: faster on TPU than one [K, d] scatter-add.
                return jnp.stack(
                    [jnp.zeros((n_rows,), jnp.float32).at[idx].add(w[:, j])
                     for j in range(w.shape[-1])], axis=1)

            rows = jnp.arange(M, dtype=jnp.int32)[:, None]
            C_e = C[row_c, st_e]                                 # [E, d]
            C_g = C[rows, prev_end]                              # [M, D, d]
            dd = C_e.shape[-1]
            gslot_f = gslot.reshape(-1)
            c_g_f = c_g.reshape(-1)
            idx_all = jnp.concatenate([slot_c, gslot_f])
            w_gu = jnp.concatenate(
                [c_e[:, None] * C_e, c_g_f[:, None] * C_g.reshape(-1, dd)])
            gu = fold_cols(n_slots, idx_all, w_gu)

            uf = u_in.astype(jnp.float32)
            bidx_all = jnp.concatenate([
                row_c * (N + 1) + st_e,
                (rows * (N + 1) + prev_end).reshape(-1),
            ])
            w_gc = jnp.concatenate(
                [c_e[:, None] * uf[slot_c], c_g_f[:, None] * uf[gslot_f]])
            gradC = fold_cols(M * (N + 1), bidx_all, w_gc)       # [M*(N+1), d]
            have = (longest_slot >= 0).reshape(-1)
            gvt = fold_cols(
                n_slots, jnp.clip(longest_slot, 0, None).reshape(-1),
                jnp.where(have[:, None], gradC, 0.0))
            return (gs, gu, gvt)

        core.defvjp(core_fwd, core_bwd)
        if custom_grad:
            return core(s, u, v_tok)
        return _autodiff_impl(s, u, v_tok, *ints)

    def _autodiff_impl(s, u, v_tok, edge_row, edge_eb, edge_dm, edge_slot,
                       longest_slot, text_len, gold_slot, gold_ends,
                       gold_valid):
        """Plain autodiff (gold read from the band): the custom VJP's reference."""
        C = _build_C(v_tok, longest_slot)
        psi_e, present, real, slot_c = _psi_edges(
            s, u, C, edge_row, edge_eb, edge_dm, edge_slot)
        band = _scatter_band(psi_e, edge_row, edge_eb, edge_dm, present)
        valid = band > _REACHABLE
        logZ = crf_log_partition(band, valid, text_len)
        prev_end = jnp.concatenate(
            [jnp.zeros_like(gold_ends[:, :1]), gold_ends[:, :-1]], axis=1)
        gold_band = gold_ends - prev_end
        gold = gold_path_score(band, gold_ends, gold_band, gold_valid)
        return logZ, gold, _psi_sq(psi_e, edge_row, real)

    return fn


def make_crf_viterbi_fn(M: int, N: int, L: int, ctx_dim: int,
                        n_row_shards: int = 1):
    """Max-plus Viterbi over the training band (metrics only, replicated).

    Takes the training batch's CSR (flat, or row-sharded [n_shards, E_local] with
    local rows) and the same arguments as make_crf_device_fn's kernel. Returns
    `argband [M, N] int32`, the winning dm per end byte (ties -> smallest dm).
    """
    assert ctx_dim > 0

    def _flatten_csr(edge_row, edge_eb, edge_dm, edge_slot):
        if n_row_shards == 1:
            return edge_row, edge_eb, edge_dm, edge_slot
        m_local = M // n_row_shards
        offs = (jnp.arange(n_row_shards, dtype=edge_row.dtype)
                * m_local)[:, None]
        row = jnp.where(edge_row >= 0, edge_row + offs, -1).reshape(-1)
        return (row, edge_eb.reshape(-1), edge_dm.reshape(-1),
                edge_slot.reshape(-1))

    def fn(s, u, v_tok, edge_row, edge_eb, edge_dm, edge_slot, longest_slot,
           text_len, gold_slot, gold_ends, gold_valid):
        del gold_slot, gold_ends, gold_valid
        edge_row, edge_eb, edge_dm, edge_slot = _flatten_csr(
            edge_row, edge_eb, edge_dm, edge_slot)
        psi, valid = _assemble_band(
            s, u, v_tok, edge_row, edge_eb, edge_dm, edge_slot, longest_slot,
            M, N, L)
        psi_eff = _effective_psi(psi, valid, text_len)
        s0 = jnp.full((M, L), LARGE_NEGATIVE, jnp.float32).at[:, 0].set(0.0)
        psi_t = jnp.swapaxes(psi_eff, 0, 1)                      # [N, M, L]

        def step(carry, psi_row):
            terms = psi_row + carry                              # [M, L]
            alpha_n = terms.max(axis=-1)
            arg_n = jnp.argmax(terms, axis=-1).astype(jnp.int32)
            carry = jnp.concatenate([alpha_n[:, None], carry[:, : L - 1]],
                                    axis=1)
            return carry, arg_n

        _, args = jax.lax.scan(step, s0, psi_t)                  # [N, M]
        return jnp.swapaxes(args, 0, 1)                          # [M, N]

    return fn


def viterbi_backtrace(argband, text_len):
    """Host backtrace of `argband` (all rows at once, one hop per iteration).
    Returns (map_ends [M, max_tokens] ascending exclusive ends, map_ntok [M])."""
    argband = np.asarray(argband)
    text_len = np.asarray(text_len).astype(np.int64)
    M = argband.shape[0]
    rows = np.arange(M)
    node = text_len.copy()
    ends_rev = []                       # per hop: current end per row (0 = done)
    active = node > 0
    while active.any():
        ends_rev.append(np.where(active, node, 0).astype(np.int32))
        hop = argband[rows, np.maximum(node - 1, 0)].astype(np.int64) + 1
        node = np.where(active, node - hop, node)
        active = node > 0
    if not ends_rev:
        return np.zeros((M, 1), np.int32), np.zeros(M, np.int32)
    ends_desc = np.stack(ends_rev, axis=1)          # [M, H], descending ends
    map_ntok = (ends_desc > 0).sum(axis=1).astype(np.int32)
    H = ends_desc.shape[1]
    # Left-aligned ascending order: map_ends[m, i] = ends_desc[m, ntok-1-i].
    src = map_ntok[:, None].astype(np.int64) - 1 - np.arange(H)[None, :]
    map_ends = np.take_along_axis(
        ends_desc, np.maximum(src, 0), axis=1) * (src >= 0)
    return map_ends.astype(np.int32), map_ntok


def boundary_metrics_from_map(map_ends, map_ntok, gold_ends):
    """Exact-match rate and micro precision/recall/f1 over internal boundaries
    of the MAP segmentation vs gold (rows without gold are skipped)."""
    me = np.asarray(map_ends)
    nt = np.asarray(map_ntok)
    gold_ends = np.asarray(gold_ends)
    placed = exact = 0
    tp = fp = fn = 0
    for r in range(gold_ends.shape[0]):
        ge = gold_ends[r]
        ge = ge[ge > 0].tolist()
        if not ge:
            continue
        placed += 1
        mp = me[r, : int(nt[r])].tolist()
        if mp == ge:
            exact += 1
        gset = set(ge[:-1])
        mset = set(mp[:-1])
        tp += len(gset & mset)
        fp += len(mset - gset)
        fn += len(gset - mset)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "exact_match": exact / max(1, placed),
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def partition_edges(row, eb, dm, slot, M: int, n_shards: int, e_local: int):
    """Bucket the flat CSR by row shard (contiguous blocks of M // n_shards),
    localize rows and pad each bucket to `e_local` (row == -1). An overfull
    bucket loses its edge tail. Returns four [n_shards, e_local] int32 arrays
    and the per-shard edge counts before truncation."""
    m_local = M // n_shards
    shard_of = row // m_local
    er = np.full((n_shards, e_local), -1, np.int32)
    eeb = np.zeros((n_shards, e_local), np.int32)
    edm = np.zeros((n_shards, e_local), np.int32)
    esl = np.full((n_shards, e_local), -1, np.int32)
    counts = np.zeros((n_shards,), np.int64)
    for k in range(n_shards):
        m = shard_of == k
        cnt = int(m.sum())
        counts[k] = cnt
        keep = min(cnt, e_local)
        er[k, :keep] = (row[m] - k * m_local)[:keep]
        eeb[k, :keep] = eb[m][:keep]
        edm[k, :keep] = dm[m][:keep]
        esl[k, :keep] = slot[m][:keep]
    return er, eeb, edm, esl, counts


def make_crf_device_fn(M: int, N: int, L: int, ctx_dim: int,
                       custom_grad: bool = True, mesh=None,
                       row_axes=("data", "fsdp")):
    """Build the jittable CRF loss kernel for fixed batch geometry.

    Returned fn (all arrays jnp, shapes static):
      cand_score [S] fp32          per-slot context-free score s
      token_u    [S, d] fp32       u
      token_vtok [S, d] fp32       v_tok
      edge_row/edge_eb/edge_dm/edge_slot                 flat CSR, row == -1 pad
      longest_slot [M, N + 1] int32   C winner per boundary, -1 none
      text_len   [M] int32
      gold_slot  [M, D] int32      flat slot of each gold token (-1 pad)
      gold_ends  [M, D] int32      exclusive gold segment ends, 0 pad
      gold_valid [M, D] bool
    Returns (logZ [M], gold_score [M], psi_sq [M]) fp32; psi_sq is the per-row
    sum of psi^2 over real edges.

    With a `mesh` whose `row_axes` hold more than one shard, the kernel is
    row-sharded via shard_map: the CSR comes as [n_shards, E_local] (from
    partition_edges), the other row arrays dim0-sharded, (s, u, v_tok)
    replicated.
    """
    assert ctx_dim > 0
    n_shards = 1
    if mesh is not None:
        n_shards = int(math.prod(mesh.shape[a] for a in row_axes))
    if n_shards == 1:
        return _make_local(M, N, L, custom_grad)
    assert M % n_shards == 0, (
        f"M={M} must be divisible by the row shard count {n_shards}"
    )
    local = _make_local(M // n_shards, N, L, custom_grad)
    rows = P(tuple(row_axes))
    rows2 = P(tuple(row_axes), None)
    repl = P()

    def inner(s, u, v_tok, er, eeb, edm, esl, lg, tl, gsl, ge, gv):
        return local(s, u, v_tok, er[0], eeb[0], edm[0], esl[0], lg, tl,
                     gsl, ge, gv)
    in_specs = (repl, repl, repl, rows2, rows2, rows2, rows2, rows2, rows,
                rows2, rows2, rows2)

    return jax.shard_map(inner, mesh=mesh, in_specs=in_specs,
                         out_specs=(rows, rows, rows), check_vma=False)
