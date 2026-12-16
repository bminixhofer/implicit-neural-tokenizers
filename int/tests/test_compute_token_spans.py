"""Unit tests for the UNK-free span alignment in int.utils.

`compute_token_spans` is now a plain exact left-to-right tiler (every id resolves
via byte_vocab and tiles the stream exactly). The wildcard alignment lives in the
internal `align_with_unk` (ids absent from byte_vocab = wildcards), which
`expand_unk_to_single_bytes` uses to rewrite real UNK runs into single-byte ids.
"""

from int.utils import (
    align_with_unk,
    compute_token_spans,
    expand_unk_to_single_bytes,
)


# ---- compute_token_spans: exact tiling, no UNK ----

def test_exact_tiling():
    assert compute_token_spans(b"hello", [1, 2], {1: b"hel", 2: b"lo"}) == [(0, 3), (3, 5)]


def test_single_bytes():
    vocab = {1: b"a", 2: b"b", 3: b"c"}
    assert compute_token_spans(b"abc", [1, 2, 3], vocab) == [(0, 1), (1, 2), (2, 3)]


def test_mismatch_returns_none():
    assert compute_token_spans(b"hello", [1], {1: b"world"}) is None


def test_missing_vocab_returns_none():
    assert compute_token_spans(b"hi", [1, 7], {1: b"hi"}) is None


def test_partial_coverage_returns_none():
    # ids tile only a prefix -> not exact.
    assert compute_token_spans(b"abcd", [1], {1: b"ab"}) is None


def test_overrun_returns_none():
    assert compute_token_spans(b"ab", [1, 2], {1: b"ab", 2: b"c"}) is None


def test_empty():
    assert compute_token_spans(b"", [], {}) == []
    assert compute_token_spans(b"abc", [], {}) is None
    assert compute_token_spans(b"", [1], {1: b"a"}) is None


# ---- expand_unk_to_single_bytes: rewrite OOV runs to single-byte ids ----

# byte->id map for the single-byte fallback tokens (ids 256+byte here).
SB = {v: 256 + v for v in range(256)}


def test_expand_no_unk_unchanged():
    ids = [1, 2]
    out = expand_unk_to_single_bytes(ids, b"hello", {1: b"hel", 2: b"lo"}, SB)
    assert out == [1, 2]


def test_expand_trailing_unk():
    # id 99 is absent from byte_vocab -> UNK covering "XYZ" (3 bytes) -> 3 ids.
    out = expand_unk_to_single_bytes([1, 99], b"abXYZ", {1: b"ab"}, SB)
    assert out == [1, SB[ord("X")], SB[ord("Y")], SB[ord("Z")]]


def test_expand_leading_unk():
    out = expand_unk_to_single_bytes([99, 1], b"XYab", {1: b"ab"}, SB)
    assert out == [SB[ord("X")], SB[ord("Y")], 1]


def test_expand_all_unk():
    out = expand_unk_to_single_bytes([99], b"abc", {}, SB)
    assert out == [SB[ord("a")], SB[ord("b")], SB[ord("c")]]


def test_expand_then_tile_roundtrips():
    # After expansion the stream must tile exactly via compute_token_spans.
    vocab = {1: b"ab"}
    bv = dict(vocab)
    bv.update({SB[v]: bytes([v]) for v in range(256)})
    ids = expand_unk_to_single_bytes([1, 99], b"abXYZ", vocab, SB)
    assert compute_token_spans(b"abXYZ", ids, bv) == [(0, 2), (2, 3), (3, 4), (4, 5)]


def test_expand_byte_drop_returns_none():
    # Tokenizer token has a '\r' the normalized text lacks: no alignment.
    assert expand_unk_to_single_bytes([1, 99], b"ab", {1: b"a\rb"}, SB) is None


# ---- align_with_unk: the internal wildcard DP (regression coverage) ----

def test_align_multi_occurrence_anchor():
    # "Z" occurs at byte 2 and 4; the DP must place the fixed token at 4 so the
    # leading UNK run covers [0, 4) exactly (greedy would strand bytes).
    spans, is_unk = align_with_unk(b"aaZbZ", [99, 99, 1], {1: b"Z"})
    assert spans == [(0, 1), (1, 4), (4, 5)]
    assert is_unk == [True, True, False]


def test_align_multi_unk_run_around_fixed():
    spans, is_unk = align_with_unk(b"ppMIDDLEqq", [99, 99, 1, 99, 99], {1: b"MIDDLE"})
    assert spans == [(0, 1), (1, 2), (2, 8), (8, 9), (9, 10)]
    assert is_unk == [True, True, False, True, True]
