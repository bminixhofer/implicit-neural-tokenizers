"""The segmentation policy gradient's host prep (zett.pg.compact_membership_rows +
int.infer._pack_vocab_rows) and a NumPy mirror of its psi assembly, against the
decode-time reference (membership_band + _build_C_agg)."""

import numpy as np

from int.host_decode import membership_band
from int.tests.host_decode_reference import _build_C_agg
from int.infer import _pack_vocab_rows
from zett.pg import compact_membership_rows

L_BAND = 3


def _vocab():
    # Length-sorted buffer + cumulative-count offsets (searchsorted depth
    # semantics). Single bytes cover the text alphabet (trie invariant).
    tokens = [b"a", b"b", b"c", b"ab", b"bc", b"ca", b"abc", b"cab"]
    tokens = sorted(tokens, key=len)
    C = max(len(t) for t in tokens)
    tb = np.zeros((len(tokens), C), dtype=np.uint8)
    for i, t in enumerate(tokens):
        tb[i, : len(t)] = np.frombuffer(t, dtype=np.uint8)
    lengths = np.array([len(t) for t in tokens])
    return tb, lengths.astype(np.int32)


def _texts():
    texts = [b"abcab", b"aab", b"cabc"]
    N = 6
    tbytes = np.zeros((len(texts), N), np.uint8)
    for i, t in enumerate(texts):
        tbytes[i, : len(t)] = np.frombuffer(t, np.uint8)
    tlen = np.array([len(t) for t in texts], np.int32)
    return tbytes, tlen, N


def _token_len(tlens, j):
    return int(np.asarray(tlens)[j])


def test_compact_membership_roundtrip():
    tb, tlen_v = _vocab()
    tbytes, tlen, N = _texts()
    _, match = membership_band(
        tbytes, tlen, tb, tlen_v, tb.shape[0], N, L_BAND
    )
    match_c, comp_bytes, comp_tlen, n_tok, ids = compact_membership_rows(
        tbytes, tlen, tb, tlen_v, N, L_BAND
    )
    uniq = np.unique(match[match >= 0])
    assert n_tok == uniq.size > 0
    # Same edge set; compact ids round-trip to the original ids.
    np.testing.assert_array_equal(match_c >= 0, match >= 0)
    np.testing.assert_array_equal(uniq[match_c[match_c >= 0]], match[match >= 0])
    # Depth semantics and byte content survive compaction.
    for j in range(n_tok):
        ell = _token_len(comp_tlen, j)
        assert ell == _token_len(tlen_v, int(uniq[j]))
        np.testing.assert_array_equal(comp_bytes[j, :ell], tb[uniq[j], :ell])
        assert not comp_bytes[j, ell:].any()


def test_pack_gather_points_at_last_byte():
    tb, tlen_v = _vocab()
    tbytes, tlen, N = _texts()
    _, comp_bytes, comp_tlen, n_tok, _ = compact_membership_rows(
        tbytes, tlen, tb, tlen_v, N, L_BAND
    )
    row_bytes, row_seg, row_pos, gather = _pack_vocab_rows(
        comp_bytes, comp_tlen, n_tok, comp_bytes.shape[1]
    )
    flat_b, flat_s, flat_p = (a.reshape(-1) for a in (row_bytes, row_seg, row_pos))
    for j in range(n_tok):
        ell = _token_len(comp_tlen, j)
        g = int(gather[j])
        # The gather index is the token's LAST byte; the token occupies the
        # ell preceding flat positions in one attention-isolated segment.
        np.testing.assert_array_equal(
            flat_b[g - ell + 1 : g + 1], comp_bytes[j, :ell]
        )
        assert flat_p[g] == ell - 1
        seg = flat_s[g - ell + 1 : g + 1]
        assert seg[0] > 0 and (seg == seg[0]).all()


def _psi_reference(match, s, u, v, N):
    """Decode-time psi: token_scores[match] + u . C_agg(longest)."""
    L = match.shape[-1]
    valid = match >= 0
    mid = match.clip(min=0)
    C_ref = _build_C_agg(match, N, v)  # [B, N+1, d]
    start = np.clip(np.arange(N)[:, None] - np.arange(L)[None, :], 0, None)
    psi = s[mid] + np.einsum("bnld,bnld->bnl", u[mid], C_ref[:, start, :])
    return np.where(valid, psi, -1e30), C_ref


def _psi_compact(match_c, s_c, u_c, v_c, N):
    """NumPy mirror of IntPolicyGradient's psi assembly (zett/pg.py)."""
    B, _, L = match_c.shape
    d = v_c.shape[1]
    valid = match_c >= 0
    mid = match_c.clip(min=0)
    lw = np.arange(1, L + 1)
    span = np.where(valid, lw[None, None, :], 0)
    lstar = span.argmax(-1)
    has_pred = valid.any(-1)
    tid_star = np.take_along_axis(mid, lstar[..., None], -1)[..., 0]
    Cb = v_c[tid_star] * has_pred[..., None]
    Cfull = np.concatenate([np.zeros((B, 1, d), np.float32), Cb], axis=1)
    start = np.clip(np.arange(N)[:, None] - np.arange(L)[None, :], 0, None)
    psi = s_c[mid] + np.einsum("bnld,bnld->bnl", u_c[mid], Cfull[:, start, :])
    return np.where(valid, psi, -1e30), Cfull


def test_psi_band_matches_decode_reference():
    tb, tlen_v = _vocab()
    tbytes, tlen, N = _texts()
    rng = np.random.default_rng(0)
    d = 4
    s = rng.normal(size=tb.shape[0]).astype(np.float32)
    u = rng.normal(size=(tb.shape[0], d)).astype(np.float32)
    v = rng.normal(size=(tb.shape[0], d)).astype(np.float32)

    _, match = membership_band(
        tbytes, tlen, tb, tlen_v, tb.shape[0], N, L_BAND
    )
    psi_ref, C_ref = _psi_reference(match, s, u, v, N)

    match_c, _, _, _, _ = compact_membership_rows(tbytes, tlen, tb, tlen_v, N, L_BAND)
    uniq = np.unique(match[match >= 0])
    psi, Cfull = _psi_compact(match_c, s[uniq], u[uniq], v[uniq], N)

    np.testing.assert_allclose(Cfull, C_ref, rtol=1e-6)
    np.testing.assert_allclose(psi, psi_ref, rtol=1e-6)


def test_psi_band_context_free():
    tb, tlen_v = _vocab()
    tbytes, tlen, N = _texts()
    rng = np.random.default_rng(1)
    s = rng.normal(size=tb.shape[0]).astype(np.float32)

    _, match = membership_band(
        tbytes, tlen, tb, tlen_v, tb.shape[0], N, L_BAND
    )
    valid = match >= 0
    psi_ref = np.where(valid, s[match.clip(min=0)], -1e30)

    match_c, _, _, _, _ = compact_membership_rows(tbytes, tlen, tb, tlen_v, N, L_BAND)
    uniq = np.unique(match[match >= 0])
    s_c = s[uniq]
    psi = np.where(match_c >= 0, s_c[match_c.clip(min=0)], -1e30)
    np.testing.assert_allclose(psi, psi_ref, rtol=1e-6)
