"""Pure-numpy reference for the rust host CRF decode (int/host_decode.py):
searchsorted membership -> dense band -> Python Viterbi/FFBS -> id emit. Tests only."""

from __future__ import annotations

import numpy as np

from int.utils import LARGE_NEGATIVE

_POW8 = (256 ** np.arange(7, -1, -1)).astype(np.uint64)  # big-endian byte weights


def _membership_edges_searchsorted(text_bytes, text_len, token_bytes,
                                   token_lengths, total_tokens, N, L):
    """Find all real edges via per-length vectorized ``np.searchsorted``.

    The top 8 bytes of every text window are packed once into a uint64 (``V8``,
    big-endian so integer order == lexicographic byte order). For each token
    length ``ell``:
      * ``ell <= 8``: the window key is ``V8 >> (8*(8-ell))`` (top ``ell`` bytes);
        compare against uint64-packed tokens directly.
      * ``ell > 8``: prefilter windows by 8-byte prefix against the tokens'
        prefixes, then verify the full ``|S{ell}`` bytes on survivors.

    Returns ``(m_idx, eb, dm, tid)`` int arrays; duplicate surfaces resolve to
    the smallest token id (stable argsort + leftmost searchsorted hit).
    """
    tb = np.ascontiguousarray(text_bytes.astype(np.uint8))      # [M, maxlen]
    M, maxlen = tb.shape
    text_len = np.asarray(text_len).astype(np.int64)
    lengths = np.asarray(token_lengths)[:int(total_tokens)].astype(np.int64)
    tok = np.ascontiguousarray(token_bytes[:int(total_tokens)].astype(np.uint8))

    max_ell = min(int(lengths.max()) if lengths.size else 0, L, maxlen, N)
    m_out, eb_out, dm_out, tid_out = [], [], [], []
    if max_ell == 0:
        z = np.zeros((0,), dtype=np.int64)
        return z, z, z, z

    pad = max(8, max_ell)
    tpad = np.zeros((M, maxlen + pad), dtype=np.uint8)
    tpad[:, :maxlen] = tb
    win8 = np.lib.stride_tricks.sliding_window_view(tpad, 8, axis=1)[:, :maxlen, :]
    V8 = (win8.astype(np.uint64) * _POW8).sum(-1).reshape(-1)    # [M*maxlen] uint64
    s_flat = np.broadcast_to(np.arange(maxlen, dtype=np.int64), (M, maxlen)).reshape(-1)
    b_flat = np.repeat(np.arange(M, dtype=np.int64), maxlen)
    tl_flat = text_len[b_flat]

    def add(flat_idx, tids, ell):
        if flat_idx.size == 0:
            return
        b = b_flat[flat_idx]
        end = s_flat[flat_idx] + ell
        eb = end - 1
        keep = (end <= tl_flat[flat_idx]) & (eb < N)
        if not keep.any():
            return
        m_out.append(b[keep])
        eb_out.append(eb[keep])
        dm_out.append(np.full(int(keep.sum()), ell - 1, dtype=np.int64))
        tid_out.append(tids[keep])

    for ell in range(1, max_ell + 1):
        sel = np.nonzero(lengths == ell)[0]
        if sel.size == 0:
            continue
        if ell <= 8:
            tkey = (tok[sel, :ell].astype(np.uint64) * _POW8[8 - ell:]).sum(-1)
            order = np.argsort(tkey, kind="stable")
            tks = tkey[order]
            ids = sel[order].astype(np.int64)
            wkey = V8 >> np.uint64(8 * (8 - ell))
            pos = np.clip(np.searchsorted(tks, wkey), 0, tks.size - 1)
            matched = tks[pos] == wkey
            hit = np.nonzero(matched)[0]
            add(hit, ids[pos[hit]], ell)
        else:
            tpref = (tok[sel, :8].astype(np.uint64) * _POW8).sum(-1)
            pref_order = np.argsort(tpref, kind="stable")
            tpref_s = tpref[pref_order]
            ppos = np.clip(np.searchsorted(tpref_s, V8), 0, tpref_s.size - 1)
            cand = np.nonzero(tpref_s[ppos] == V8)[0]
            if cand.size == 0:
                continue
            sc = s_flat[cand]
            win_full = tpad[b_flat[cand][:, None], sc[:, None] + np.arange(ell)]
            wkey = np.ascontiguousarray(win_full).view(f"|S{ell}").reshape(-1)
            tfull = np.ascontiguousarray(tok[sel, :ell]).view(f"|S{ell}").reshape(-1)
            order = np.argsort(tfull, kind="stable")
            tks = tfull[order]
            ids = sel[order].astype(np.int64)
            pos = np.clip(np.searchsorted(tks, wkey), 0, tks.size - 1)
            matched = tks[pos] == wkey
            hit = np.nonzero(matched)[0]
            add(cand[hit], ids[pos[hit]], ell)

    if not m_out:
        z = np.zeros((0,), dtype=np.int64)
        return z, z, z, z
    return (np.concatenate(m_out), np.concatenate(eb_out),
            np.concatenate(dm_out), np.concatenate(tid_out))


def membership_band(text_bytes, text_len, token_bytes, token_lengths,
                    total_tokens, N, L):
    """Dense band-form membership: ``(real_valid[M,N,L] bool, match[M,N,L] int32)``."""
    text_bytes = np.asarray(text_bytes)
    text_len = np.asarray(text_len).astype(np.int64)
    M = text_bytes.shape[0]
    real_valid = np.zeros((M, N, L), dtype=bool)
    match = np.full((M, N, L), -1, dtype=np.int32)
    m_idx, eb, dm, tid = _membership_edges_searchsorted(
        text_bytes, text_len, token_bytes, token_lengths, total_tokens, N, L)
    if m_idx.size:
        real_valid[m_idx, eb, dm] = True
        match[m_idx, eb, dm] = tid.astype(np.int32)
    return real_valid, match


def _effective_psi(psi: np.ndarray, valid: np.ndarray, text_len: np.ndarray) -> np.ndarray:
    """Mask psi to NEG outside usable edges (valid, dm <= eb, eb < text_len)."""
    M, N, L = psi.shape
    eb = np.arange(N, dtype=np.int64)[None, :, None]
    dm = np.arange(L, dtype=np.int64)[None, None, :]
    in_bounds = (dm <= eb) & (eb < text_len[:, None, None])
    usable = valid & in_bounds
    return np.where(usable, psi.astype(np.float32), np.float32(LARGE_NEGATIVE))


def _viterbi(psi: np.ndarray, valid: np.ndarray, text_len: np.ndarray):
    """Max-plus forward + backtrace. Port of int/crf.py:crf_viterbi.

    Returns ``(boundary[M, N+1] bool, back_band[M, N+1] int32)``.
    """
    M, N, L = psi.shape
    psi_eff = _effective_psi(psi, valid, text_len)

    s = np.full((M, L), LARGE_NEGATIVE, dtype=np.float32)
    s[:, 0] = 0.0
    s_next = np.empty_like(s)
    argbands = np.zeros((N, M), dtype=np.int32)  # band-1 chosen at end node n=eb+1
    for n in range(1, N + 1):
        psi_row = psi_eff[:, n - 1, :]            # [M, L]
        cand = psi_row + s                        # [M, L]
        best = cand.max(axis=-1)                  # [M]
        argbands[n - 1] = cand.argmax(axis=-1).astype(np.int32)
        s_next[:, 0] = best
        s_next[:, 1:] = s[:, : L - 1]
        s, s_next = s_next, s
    argbands = argbands.T                         # [M, N]

    rows = np.arange(M, dtype=np.int64)
    n = np.clip(text_len, 0, N).astype(np.int64)
    boundary = np.zeros((M, N + 1), dtype=bool)
    boundary[rows, n] = True
    back_band = np.zeros((M, N + 1), dtype=np.int32)
    while np.any(n > 0):
        active = n > 0
        eb = np.clip(n - 1, 0, N - 1)
        band = argbands[rows, eb] + 1             # band d >= 1
        n_clip = np.clip(n, 0, N)
        cur = back_band[rows, n_clip]
        back_band[rows, n_clip] = np.where(active, band, cur)
        prev = np.clip(np.where(active, n - band, n), 0, N)
        curb = boundary[rows, prev]
        boundary[rows, prev] = np.where(active, True, curb)
        n = prev
    return boundary, back_band


def _ffbs(psi: np.ndarray, valid: np.ndarray, text_len: np.ndarray,
          temperature: float, rng: np.random.Generator):
    """Forward-Filtering Backward-Sampling for the semi-Markov CRF.

    Same layout as ``_viterbi``; samples a path from the CRF posterior at the
    given temperature.
    """
    from scipy.special import logsumexp as _logsumexp

    M, N, L = psi.shape
    psi_eff = _effective_psi(psi / temperature, valid, text_len)

    log_alpha = np.full((M, N + 1), LARGE_NEGATIVE, dtype=np.float32)
    log_alpha[:, 0] = 0.0
    s = np.full((M, L), LARGE_NEGATIVE, dtype=np.float32)
    s[:, 0] = 0.0
    s_next = np.empty_like(s)
    for n in range(1, N + 1):
        psi_row = psi_eff[:, n - 1, :]          # [M, L]
        cand = psi_row + s                       # [M, L]
        la_n = _logsumexp(cand, axis=-1)         # [M]
        log_alpha[:, n] = la_n
        s_next[:, 0] = la_n
        s_next[:, 1:] = s[:, :L - 1]
        s, s_next = s_next, s

    rows = np.arange(M, dtype=np.int64)
    dm_idx = np.arange(L, dtype=np.int64)
    n = np.clip(text_len, 0, N).astype(np.int64)
    boundary = np.zeros((M, N + 1), dtype=bool)
    boundary[rows, n] = True
    back_band = np.zeros((M, N + 1), dtype=np.int32)

    while np.any(n > 0):
        active = n > 0
        eb = np.clip(n - 1, 0, N - 1)           # [M]

        psi_row = psi_eff[rows, eb, :]           # [M, L]
        valid_row = valid[rows, eb, :]           # [M, L]

        start_idx = np.clip(eb[:, None] - dm_idx[None, :], 0, N)  # [M, L]
        prev_la = log_alpha[rows[:, None], start_idx]              # [M, L]
        la_n = log_alpha[rows, n]                                   # [M]

        log_w = psi_row + prev_la - la_n[:, None]                  # [M, L]
        valid_band = (dm_idx[None, :] < n[:, None]) & valid_row
        log_w = np.where(active[:, None] & valid_band, log_w, LARGE_NEGATIVE)

        gumbel = rng.gumbel(size=(M, L)).astype(np.float32)
        dm_chosen = (log_w + gumbel).argmax(axis=-1)               # [M]

        n_clip = np.clip(n, 0, N).astype(np.int64)
        cur_bb = back_band[rows, n_clip]
        back_band[rows, n_clip] = np.where(active, dm_chosen + 1, cur_bb)

        prev_n = np.where(active, n - (dm_chosen.astype(np.int64) + 1), n)
        prev_n = np.clip(prev_n, 0, N)
        cur_b = boundary[rows, prev_n]
        boundary[rows, prev_n] = np.where(active, True, cur_b)
        n = prev_n

    return boundary, back_band


def _emit_ids(boundary, back_band, match, text_len, N, L, max_block_size,
              vocab_size, truncation_side):
    """Map a MAP/sampled path (boundary, back_band) to left-to-right vocab ids."""
    M = boundary.shape[0]
    node = np.arange(N + 1, dtype=np.int64)
    is_tok_end = boundary & (node[None, :] >= 1) & (node[None, :] <= text_len[:, None])
    slot = np.cumsum(is_tok_end.astype(np.int64), axis=1) - 1   # [M, N+1]
    ebn = np.clip(node - 1, 0, N - 1)                          # [N+1]
    dmn = np.clip(back_band - 1, 0, L - 1)                     # [M, N+1]
    lin = ebn[None, :] * L + dmn                               # [M, N+1]
    rows = np.arange(M, dtype=np.int64)[:, None]
    chosen = match.reshape(M, N * L)[rows, lin]                # [M, N+1]

    invalid = is_tok_end & ((chosen < 0) | (chosen >= vocab_size))
    if invalid.any():
        bad = np.argwhere(invalid)[0]
        raise ValueError(
            "host decode selected an id outside the output vocab: "
            f"row={int(bad[0])}, node={int(bad[1])}, "
            f"chosen={int(chosen[tuple(bad)])}, vocab_size={vocab_size}."
        )

    if truncation_side == "right":
        write = is_tok_end & (slot < max_block_size)
        out_slot = slot
    elif truncation_side == "left":
        n_tokens = is_tok_end.sum(axis=1, dtype=np.int64)
        drop = np.maximum(n_tokens - max_block_size, 0)
        out_slot = slot - drop[:, None]
        write = is_tok_end & (slot >= drop[:, None])
    else:
        raise ValueError(
            f"truncation_side must be 'right' or 'left', got {truncation_side!r}"
        )
    slot_w = np.where(write, np.clip(out_slot, 0, max_block_size - 1), max_block_size)
    ids_pad = np.zeros((M, max_block_size + 1), dtype=np.int32)
    mask_pad = np.zeros((M, max_block_size + 1), dtype=bool)
    ids_pad[rows, slot_w] = np.where(write, chosen, 0)
    mask_pad[rows, slot_w] = write
    return ids_pad[:, :max_block_size], mask_pad[:, :max_block_size]


def _build_C_agg(match, N, token_vtok):
    """C[M, N+1, d]: v_tok of the longest edge ending at each boundary (tie ->
    smallest tid; 0 if none)."""
    M, _, _ = match.shape
    d = int(token_vtok.shape[1])
    C = np.zeros((M, N + 1, d), np.float32)
    sel = match >= 0
    if not sel.any():
        return C
    m_idx, eb_idx, dm_idx = np.nonzero(sel)
    tid = match[m_idx, eb_idx, dm_idx].astype(np.int64)
    flat = m_idx * (N + 1) + eb_idx + 1
    order = np.lexsort((-tid, dm_idx, flat))
    fs = flat[order]
    last = np.ones(order.shape[0], bool)
    last[:-1] = fs[1:] != fs[:-1]
    win = order[last]
    C.reshape(M * (N + 1), d)[flat[win]] = token_vtok[tid[win]]
    return C


def decode_chunk_unigram(text_bytes, text_len, token_scores, N, L,
                         max_block_size, vocab_size, token_bytes,
                         token_lengths, total_tokens,
                         temperature=0.0, rng=None, truncation_side="right"):
    """Context-free UnigramLM decode: psi[m, eb, dm] = token_scores[match[...]]."""
    M = text_bytes.shape[0]
    text_len = np.asarray(text_len).astype(np.int64)
    real_valid, match = membership_band(
        text_bytes, text_len, token_bytes, token_lengths, total_tokens, N, L)
    valid = real_valid
    psi = np.full((M, N, L), LARGE_NEGATIVE, dtype=np.float32)
    sel = match >= 0
    if sel.any():
        t = match[sel]
        psi[sel] = np.asarray(token_scores, dtype=np.float32)[t]

    if temperature > 0.0:
        if rng is None:
            rng = np.random.default_rng()
        boundary, back_band = _ffbs(psi, valid, text_len, temperature, rng)
    else:
        boundary, back_band = _viterbi(psi, valid, text_len)

    return _emit_ids(boundary, back_band, match, text_len, N, L, max_block_size,
                     vocab_size, truncation_side)


def decode_chunk_agg(text_bytes, text_len, token_scores, token_u, token_vtok,
                     N, L, max_block_size, vocab_size, token_bytes,
                     token_lengths, total_tokens,
                     temperature=0.0, rng=None, truncation_side="right"):
    """Aggregated-context UnigramLM decode: psi(edge) = token_scores[tid] +
    token_u[tid]·C[m, start], C built by ``_build_C_agg`` from the membership."""
    M = text_bytes.shape[0]
    text_len = np.asarray(text_len).astype(np.int64)
    real_valid, match = membership_band(
        text_bytes, text_len, token_bytes, token_lengths, total_tokens, N, L)
    valid = real_valid
    C = _build_C_agg(match, N, token_vtok)                    # [M, N+1, d]
    psi = np.full((M, N, L), LARGE_NEGATIVE, dtype=np.float32)
    sel = match >= 0
    if sel.any():
        m_idx, eb_idx, dm_idx = np.nonzero(sel)
        t = match[sel]
        start = eb_idx - dm_idx                               # start boundary
        psi[sel] = (np.asarray(token_scores, np.float32)[t]
                    + np.einsum("ed,ed->e", token_u[t], C[m_idx, start],
                                dtype=np.float32))

    if temperature > 0.0:
        if rng is None:
            rng = np.random.default_rng()
        boundary, back_band = _ffbs(psi, valid, text_len, temperature, rng)
    else:
        boundary, back_band = _viterbi(psi, valid, text_len)

    return _emit_ids(boundary, back_band, match, text_len, N, L, max_block_size,
                     vocab_size, truncation_side)
