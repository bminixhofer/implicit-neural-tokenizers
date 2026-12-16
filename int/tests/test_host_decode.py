"""Parity: rust host decode (int/host_decode.py) == the numpy reference in
int/tests/host_decode_reference.py."""

import numpy as np
import pytest

pytest.importorskip("rust_utils")

from int.host_decode import (
    build_C_longest,
    host_tokenize_decode_unigram,
    membership_band,
    membership_edges,
)
from int.tests import host_decode_reference as ref

ALPHABET = b"abc"
D_CTX = 8


def _make_vocab(rng, texts):
    """Vocab: all single bytes of ALPHABET + random substrings of the texts +
    one duplicated surface (two ids, identical bytes). Length-sorted buffer +
    cumulative-count offsets (searchsorted depth semantics)."""
    tokens = [bytes([b]) for b in ALPHABET]
    for _ in range(24):
        t = texts[rng.integers(len(texts))]
        if len(t) < 2:
            continue
        start = int(rng.integers(0, len(t) - 1))
        ell = int(rng.integers(2, min(8, len(t) - start) + 1))
        tokens.append(t[start:start + ell])
    tokens = sorted(set(tokens), key=lambda t: (len(t), t))
    # Duplicate surface: repeat one multi-byte token under a second id.
    multi = [t for t in tokens if len(t) > 1]
    if multi:
        tokens.append(multi[int(rng.integers(len(multi)))])
        tokens = sorted(tokens, key=len)  # stable: smaller id first among dups
    C = max(len(t) for t in tokens)
    tb = np.zeros((len(tokens), C), dtype=np.uint8)
    for i, t in enumerate(tokens):
        tb[i, : len(t)] = np.frombuffer(t, dtype=np.uint8)
    return tb, np.array([len(t) for t in tokens], dtype=np.int32), len(tokens)


def _make_case(seed, M=5, maxlen=32):
    rng = np.random.default_rng(seed)
    text_len = rng.integers(1, maxlen + 1, size=M).astype(np.int32)
    text_len[0] = maxlen          # one full-length row
    text_len[1] = 1               # one single-byte row
    tbytes = np.zeros((M, maxlen), np.uint8)
    alpha = np.frombuffer(ALPHABET, np.uint8)
    for i in range(M):
        tbytes[i, : text_len[i]] = alpha[rng.integers(0, len(alpha), text_len[i])]
    texts = [tbytes[i, : text_len[i]].tobytes() for i in range(M)]
    tb, tlen, total = _make_vocab(rng, texts)
    scores = rng.normal(size=total).astype(np.float32)
    token_u = (rng.normal(size=(total, D_CTX)) * 0.5).astype(np.float32)
    token_vtok = (rng.normal(size=(total, D_CTX)) * 0.5).astype(np.float32)
    return dict(
        rng=rng, text_bytes=tbytes, text_len=text_len, token_bytes=tb,
        token_lengths=tlen, total_tokens=total, scores=scores,
        token_u=token_u, token_vtok=token_vtok, N=maxlen,
    )


L_BAND = 6


@pytest.mark.parametrize("seed", range(5))
def test_membership_parity(seed):
    c = _make_case(seed)
    rv_rust, match_rust = membership_band(
        c["text_bytes"], c["text_len"], c["token_bytes"], c["token_lengths"],
        c["total_tokens"], c["N"], L_BAND,
    )
    rv_ref, match_ref = ref.membership_band(
        c["text_bytes"], c["text_len"], c["token_bytes"], c["token_lengths"],
        c["total_tokens"], c["N"], L_BAND,
    )
    np.testing.assert_array_equal(rv_rust, rv_ref)
    np.testing.assert_array_equal(match_rust, match_ref)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("truncation_side", ["right", "left"])
def test_unigram_viterbi_parity(seed, truncation_side):
    c = _make_case(seed)
    for max_block_size in (c["N"], 4):   # no truncation / forced truncation
        ids, mask = host_tokenize_decode_unigram(
            text_bytes=c["text_bytes"], text_len=c["text_len"],
            token_scores=c["scores"], token_bytes=c["token_bytes"],
            token_lengths=c["token_lengths"], total_tokens=c["total_tokens"],
            max_block_size=max_block_size, vocab_size=c["total_tokens"],
            band_size=L_BAND, truncation_side=truncation_side,
        )
        ids_ref, mask_ref = ref.decode_chunk_unigram(
            c["text_bytes"], c["text_len"], c["scores"], c["N"], L_BAND,
            max_block_size, c["total_tokens"], c["token_bytes"],
            c["token_lengths"], c["total_tokens"],
            truncation_side=truncation_side,
        )
        np.testing.assert_array_equal(ids, ids_ref)
        np.testing.assert_array_equal(mask, mask_ref)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("truncation_side", ["right", "left"])
def test_agg_viterbi_parity(seed, truncation_side):
    c = _make_case(seed)
    for max_block_size in (c["N"], 4):
        ids, mask = host_tokenize_decode_unigram(
            text_bytes=c["text_bytes"], text_len=c["text_len"],
            token_scores=c["scores"], token_bytes=c["token_bytes"],
            token_lengths=c["token_lengths"], total_tokens=c["total_tokens"],
            max_block_size=max_block_size, vocab_size=c["total_tokens"],
            band_size=L_BAND, truncation_side=truncation_side,
            token_u=c["token_u"], token_vtok=c["token_vtok"],
        )
        ids_ref, mask_ref = ref.decode_chunk_agg(
            c["text_bytes"], c["text_len"], c["scores"], c["token_u"],
            c["token_vtok"], c["N"], L_BAND, max_block_size,
            c["total_tokens"], c["token_bytes"], c["token_lengths"],
            c["total_tokens"], truncation_side=truncation_side,
        )
        np.testing.assert_array_equal(ids, ids_ref)
        np.testing.assert_array_equal(mask, mask_ref)


@pytest.mark.parametrize("seed", range(5))
def test_build_C_longest_matches_dense(seed):
    c = _make_case(seed)
    m_idx, eb, dm, tid = membership_edges(
        c["text_bytes"], c["text_len"], c["token_bytes"], c["token_lengths"],
        c["total_tokens"], c["N"], L_BAND,
    )
    C_edges = build_C_longest(
        m_idx, eb, dm, tid, c["text_bytes"].shape[0], c["N"], c["token_vtok"],
    )
    _, match = ref.membership_band(
        c["text_bytes"], c["text_len"], c["token_bytes"], c["token_lengths"],
        c["total_tokens"], c["N"], L_BAND,
    )
    C_dense = ref._build_C_agg(match, c["N"], c["token_vtok"])
    np.testing.assert_array_equal(C_edges, C_dense)


def _surfaces(token_bytes, token_lengths, total_tokens):
    lengths = np.asarray(token_lengths)[:total_tokens]
    return [token_bytes[i, : int(lengths[i])].tobytes() for i in range(total_tokens)]


@pytest.mark.parametrize("agg", [False, True])
def test_ffbs_valid_and_reproducible(agg):
    c = _make_case(seed=0)
    surfaces = _surfaces(c["token_bytes"], c["token_lengths"], c["total_tokens"])
    ctx = dict(token_u=c["token_u"], token_vtok=c["token_vtok"]) if agg else {}

    def run(seed):
        return host_tokenize_decode_unigram(
            text_bytes=c["text_bytes"], text_len=c["text_len"],
            token_scores=c["scores"], token_bytes=c["token_bytes"],
            token_lengths=c["token_lengths"], total_tokens=c["total_tokens"],
            max_block_size=c["N"], vocab_size=c["total_tokens"],
            band_size=L_BAND, temperature=1.0,
            rng=np.random.default_rng(seed), **ctx,
        )

    ids_a, mask_a = run(123)
    ids_b, mask_b = run(123)
    np.testing.assert_array_equal(ids_a, ids_b)
    np.testing.assert_array_equal(mask_a, mask_b)

    # Sampled paths must reconstruct each text exactly (no block truncation here).
    for m in range(c["text_bytes"].shape[0]):
        n_m = int(mask_a[m].sum())
        recon = b"".join(surfaces[t] for t in ids_a[m, :n_m])
        assert recon == c["text_bytes"][m, : c["text_len"][m]].tobytes()


@pytest.mark.parametrize("agg", [False, True])
def test_ffbs_low_temperature_is_map(agg):
    """FFBS at near-zero temperature must recover the Viterbi MAP path (random
    fp32 scores make exact ties measure-zero)."""
    c = _make_case(seed=1)
    ctx = dict(token_u=c["token_u"], token_vtok=c["token_vtok"]) if agg else {}
    common = dict(
        text_bytes=c["text_bytes"], text_len=c["text_len"],
        token_scores=c["scores"], token_bytes=c["token_bytes"],
        token_lengths=c["token_lengths"], total_tokens=c["total_tokens"],
        max_block_size=c["N"], vocab_size=c["total_tokens"],
        band_size=L_BAND, **ctx,
    )
    ids_map, mask_map = host_tokenize_decode_unigram(**common)
    ids_s, mask_s = host_tokenize_decode_unigram(
        **common, temperature=1e-4, rng=np.random.default_rng(7),
    )
    np.testing.assert_array_equal(ids_s, ids_map)
    np.testing.assert_array_equal(mask_s, mask_map)


def test_vocab_size_overflow_raises():
    c = _make_case(seed=2)
    with pytest.raises(ValueError, match="cannot map reconstructed vocab ids"):
        host_tokenize_decode_unigram(
            text_bytes=c["text_bytes"], text_len=c["text_len"],
            token_scores=c["scores"], token_bytes=c["token_bytes"],
            token_lengths=c["token_lengths"], total_tokens=c["total_tokens"],
            max_block_size=c["N"], vocab_size=c["total_tokens"] - 1,
            band_size=L_BAND,
        )


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("agg", [False, True])
@pytest.mark.parametrize("band", [L_BAND, 64])
def test_segment_bits_is_the_fused_decode(seed, agg, band):
    """segment_bits_batch == END bits of host_tokenize_decode_unigram: same
    membership (duplicate surfaces, band), longest-edge context, tie rule.
    Scores are fp16-rounded on both sides (the store keeps fp16)."""
    from int.host_decode import boundary_bits_from_ids, segment_bits, vocab_blob

    c = _make_case(seed, M=6)
    d = D_CTX if agg else 0
    scores = c["scores"].astype(np.float16).astype(np.float32)
    u = c["token_u"][:, :d].astype(np.float16).astype(np.float32)
    vtok = c["token_vtok"][:, :d].astype(np.float16).astype(np.float32)
    ctx = dict(token_u=u, token_vtok=vtok) if agg else {}
    ids, mask = host_tokenize_decode_unigram(
        text_bytes=c["text_bytes"], text_len=c["text_len"], token_scores=scores,
        token_bytes=c["token_bytes"], token_lengths=c["token_lengths"],
        total_tokens=c["total_tokens"], max_block_size=c["N"], vocab_size=c["total_tokens"],
        band_size=band, **ctx,
    )
    want = boundary_bits_from_ids(ids, mask, c["token_lengths"], c["N"])
    blob, offsets = vocab_blob(c["token_bytes"], c["token_lengths"], c["total_tokens"])
    readout = np.concatenate([scores[:, None], u, vtok], axis=1)
    # Two tokenizers in one call: the case and a scrambled-score copy of it.
    other = readout.copy()
    other[:, 0] = other[::-1, 0]
    got, counts = segment_bits(c["text_bytes"], c["text_len"], [blob, blob], [offsets, offsets],
                               [readout, other], band)
    assert got.shape == (2, len(c["text_len"]), c["N"] // 8)
    np.testing.assert_array_equal(got[0], want)
    np.testing.assert_array_equal(counts[0], mask.sum(axis=1))
    ids2, mask2 = host_tokenize_decode_unigram(
        text_bytes=c["text_bytes"], text_len=c["text_len"], token_scores=other[:, 0].copy(),
        token_bytes=c["token_bytes"], token_lengths=c["token_lengths"],
        total_tokens=c["total_tokens"], max_block_size=c["N"], vocab_size=c["total_tokens"],
        band_size=band, **ctx,
    )
    np.testing.assert_array_equal(got[1], boundary_bits_from_ids(ids2, mask2, c["token_lengths"], c["N"]))
    # Full-width row: the final node is not a bit; shorter rows end with one.
    ends = np.unpackbits(got[0], axis=1)
    for b in range(len(c["text_len"])):
        if c["text_len"][b] < c["N"]:
            assert ends[b, c["text_len"][b]] == 1
