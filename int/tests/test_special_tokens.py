"""Reserved special-token invariants (zett/special_tokens.py + its consumers).

The point of reserving ids ``0..S-1`` is that they are FIXED across redraws and
that everything downstream treats them as ordinary tokens. The old design put a
single EOS at the TOP of the vocabulary, which forced a length-sorted buffer to
carry a token whose length could not be derived from its id; these tests pin the
replacement -- explicit ``token_lengths`` and a front-loaded block.
"""

import numpy as np
import pytest

from int.host_decode import membership_edges, token_lengths_from_offsets
from zett import special_tokens as special_lib


class Cfg:
    """Minimal stand-in for the ZettConfig fields zett.special_tokens reads."""

    def __init__(self, tokens=("<|endoftext|>", "<|im_start|>"), eos="<|endoftext|>",
                 bias=0.0, vocab_size=1024):
        self.int_special_tokens = tuple(tokens)
        self.int_eos_token = eos
        self.int_special_token_bias = bias
        self.vocab_size = vocab_size


def _recon(tokens: list[bytes], width: int = 16):
    """A length-sorted reconstruction buffer + its (bytes, lengths, total)."""
    tokens = sorted(tokens, key=len)
    buf = np.zeros((len(tokens), width), np.uint8)
    for i, tok in enumerate(tokens):
        buf[i, : len(tok)] = np.frombuffer(tok, np.uint8)
    lengths = np.array([len(t) for t in tokens], np.int32)
    return buf, lengths, len(tokens)


def test_disabled_is_fully_inert():
    cfg = Cfg(tokens=(), eos="")
    assert special_lib.num_special(cfg) == 0
    assert special_lib.eos_token_id(cfg) is None

    buf, lengths, total = _recon([b"a", b"bc"])
    out_b, out_l, out_n, n_dup, _, _ = special_lib.prepend(buf, lengths, total, cfg, capacity=1024)
    assert out_n == total
    np.testing.assert_array_equal(out_b, buf)
    np.testing.assert_array_equal(out_l, lengths)


def test_ids_are_the_configured_order_and_stable_across_redraws():
    cfg = Cfg()
    small, l_small, n_small = _recon([b"a"])
    big, l_big, n_big = _recon([b"a", b"b", b"cd", b"efg"])

    a_b, a_l, _, _, _, _ = special_lib.prepend(small, l_small, n_small, cfg, capacity=1024)
    b_b, b_l, _, _, _, _ = special_lib.prepend(big, l_big, n_big, cfg, capacity=1024)

    # The reserved block is byte-identical no matter what the VocabINT found --
    # that is what lets the engine pin stop_token_ids once.
    np.testing.assert_array_equal(a_b[:2], b_b[:2])
    np.testing.assert_array_equal(a_l[:2], b_l[:2])
    assert bytes(a_b[0, : a_l[0]]) == b"<|endoftext|>"
    assert bytes(a_b[1, : a_l[1]]) == b"<|im_start|>"
    assert special_lib.eos_token_id(cfg) == 0


def test_reconstructed_tokens_shift_up_by_s():
    cfg = Cfg()
    buf, lengths, total = _recon([b"a", b"b", b"cd"])
    out_b, out_l, out_n, n_dup, _, _ = special_lib.prepend(buf, lengths, total, cfg, capacity=1024)

    assert out_n == 2 + total
    # Byte fallback shifts too -- nothing is exempt.
    for i in range(total):
        assert bytes(out_b[2 + i, : out_l[2 + i]]) == bytes(buf[i, : lengths[i]])


def test_length_is_carried_not_derived():
    """A 13-byte token at id 0 is the case the old top-slot layout could not do."""
    cfg = Cfg()
    buf, lengths, total = _recon([b"a", b"b", b"cd"])
    _, out_l, _, _, _, _ = special_lib.prepend(buf, lengths, total, cfg, capacity=1024)
    assert int(out_l[0]) == len("<|endoftext|>")
    # Deriving from position (the old rule) would have called it a 1-byte token.
    assert int(out_l[0]) != 1


def test_duplicate_of_a_special_surface_is_relocated_and_counted():
    """No two ids may decode to the same bytes; the copy is RELOCATED, not lost.

    The source tokenizers really do contain these surfaces (37/100 of the
    training set carry "<|endoftext|>"), so this fires every step -- counting it
    as dropped capacity put a constant 1 in capacity/vocab_recon/dropped.
    """
    cfg = Cfg(tokens=("ab",), eos="")
    buf, lengths, total = _recon([b"a", b"ab", b"cd"])
    out_b, out_l, out_n, n_dup, _, _ = special_lib.prepend(buf, lengths, total, cfg, capacity=1024)

    assert out_n == 1 + 2  # the reconstructed "ab" was relocated to id 0
    assert n_dup == 1, "the duplicate must be reported, not silently absorbed"
    surfaces = [bytes(out_b[i, : out_l[i]]) for i in range(out_n)]
    assert surfaces == [b"ab", b"a", b"cd"]
    assert len(set(surfaces)) == len(surfaces)


def test_capacity_counts_the_reserved_ids():
    cfg = Cfg()
    buf, lengths, total = _recon([b"a", b"b", b"cd", b"efg"])
    _, _, out_n, _, _, _ = special_lib.prepend(buf, lengths, total, cfg, capacity=4)
    assert out_n == 4  # 2 reserved + the first 2 reconstructed


def test_membership_finds_a_special_token_in_text():
    """End to end: a reserved surface in the text is matchable as its own id."""
    cfg = Cfg(tokens=("<|endoftext|>",), eos="<|endoftext|>")
    buf, lengths, total = _recon([b"h", b"i"], width=32)
    tok_bytes, tok_lengths, n, _, _, _ = special_lib.prepend(
        buf, lengths, total, cfg, capacity=1024
    )

    text = b"hi<|endoftext|>"
    text_bytes = np.zeros((1, 32), np.uint8)
    text_bytes[0, : len(text)] = np.frombuffer(text, np.uint8)
    m_idx, eb, dm, tid = membership_edges(
        text_bytes, np.array([len(text)], np.int32),
        tok_bytes, tok_lengths, n, N=32, L=32,
    )
    # The 13-byte edge ending at the last byte is the reserved id 0.
    hits = [
        int(t) for e, d, t in zip(eb, dm, tid)
        if int(e) == len(text) - 1 and int(d) + 1 == len("<|endoftext|>")
    ]
    assert hits == [0]


def test_membership_drops_a_special_longer_than_the_band():
    """Unmatchable rather than silently mis-hashed at the wrong length."""
    cfg = Cfg(tokens=("<|endoftext|>",), eos="<|endoftext|>")
    buf, lengths, total = _recon([b"h"], width=32)
    tok_bytes, tok_lengths, n, _, _, _ = special_lib.prepend(
        buf, lengths, total, cfg, capacity=1024
    )
    text = b"h<|endoftext|>"
    text_bytes = np.zeros((1, 32), np.uint8)
    text_bytes[0, : len(text)] = np.frombuffer(text, np.uint8)
    _, _, _, tid = membership_edges(
        text_bytes, np.array([len(text)], np.int32),
        tok_bytes, tok_lengths, n, N=32, L=4,   # band < 13
    )
    assert 0 not in [int(t) for t in tid]


def test_validate_rejects_a_surface_over_the_band():
    cfg = Cfg(tokens=("<|endoftext|>",), eos="<|endoftext|>")
    with pytest.raises(ValueError, match="could never be produced"):
        special_lib.validate(cfg, max_token_bytes=128, band=4)
    special_lib.validate(cfg, max_token_bytes=128, band=128)  # fits


def test_eos_token_must_be_one_of_the_reserved_surfaces():
    with pytest.raises(ValueError, match="not in int_special_tokens"):
        special_lib.eos_token_id(Cfg(tokens=("<|a|>",), eos="<|b|>"))


def test_duplicate_and_empty_surfaces_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        special_lib.surfaces(Cfg(tokens=("<|a|>", "<|a|>"), eos=""))
    with pytest.raises(ValueError, match="non-empty"):
        special_lib.surfaces(Cfg(tokens=("",), eos=""))
    # A YAML scalar instead of a list would otherwise iterate as characters.
    bare = Cfg(tokens=(), eos="")
    bare.int_special_tokens = "<|a|>"
    with pytest.raises(TypeError, match="sequence of strings"):
        special_lib.surfaces(bare)


def test_score_bias_applies_only_to_the_reserved_ids():
    cfg = Cfg(bias=50.0)
    scores = np.zeros(6, np.float32)
    out = special_lib.score_bias(scores, cfg)
    np.testing.assert_array_equal(out[:2], [50.0, 50.0])
    np.testing.assert_array_equal(out[2:], np.zeros(4))
    # Must not mutate the caller's array (scores are reused across lanes).
    np.testing.assert_array_equal(scores, np.zeros(6))
    # Zero bias is a pure no-op.
    np.testing.assert_array_equal(
        special_lib.score_bias(scores, Cfg(bias=0.0)), scores
    )


def test_token_lengths_from_offsets_matches_the_old_derivation():
    """The one surviving use of the length-sorted invariant."""
    offsets = np.array([2, 4, 5] + [5] * 5, np.int32)
    lengths = token_lengths_from_offsets(offsets, 5)
    np.testing.assert_array_equal(lengths, [1, 1, 2, 2, 3])


def test_prepend_carries_the_readout_with_its_token():
    """The score-head readout rides the same drop/shift as the bytes.

    It comes off the BFS indexed by pre-prepend id, so if it did not follow the
    permutation every reconstructed token would be scored as its neighbour.
    """
    cfg = Cfg()
    tokens = [b"a", b"bc", b"<|endoftext|>", b"xyz"]     # one duplicate special
    buf, lengths, total = _recon(tokens)
    readout = np.arange(total * 3, dtype=np.float32).reshape(total, 3)
    special_readout = -np.arange(2 * 3, dtype=np.float32).reshape(2, 3)

    out_b, out_l, out_n, n_dup, out_r, out_rows = special_lib.prepend(
        buf, lengths, total, cfg, capacity=1024,
        token_readout=readout, special_readout=special_readout,
    )
    assert n_dup == 1 and out_n == total - 1 + 2
    np.testing.assert_array_equal(out_r[:2], special_readout)
    # Surviving tokens keep their own rows, in order.
    kept = [i for i in range(total)
            if bytes(buf[i, : lengths[i]]) != b"<|endoftext|>"]
    np.testing.assert_array_equal(out_r[2:], readout[kept])
    assert out_r.shape == (out_n, 3)
    # source_rows is that same permutation, explicit: -1 for the specials.
    np.testing.assert_array_equal(out_rows[:2], [-1, -1])
    np.testing.assert_array_equal(out_rows[2:], kept)


def test_prepend_refuses_a_readout_without_the_specials_rows():
    cfg = Cfg()
    buf, lengths, total = _recon([b"a", b"bc"])
    with pytest.raises(AssertionError):
        special_lib.prepend(buf, lengths, total, cfg, capacity=1024,
                            token_readout=np.zeros((total, 3), np.float32))


def test_surface_buffer_is_id_ordered():
    cfg = Cfg()
    sb, sl, n = special_lib.surface_buffer(cfg, 16)
    assert n == 2 and sb.shape == (2, 16)
    for slot, surface in enumerate(special_lib.surfaces(cfg)):
        assert sl[slot] == len(surface)
        assert bytes(sb[slot, : len(surface)]) == surface
        assert not sb[slot, len(surface):].any()
    with pytest.raises(ValueError):
        special_lib.surface_buffer(cfg, 4)     # narrower than a surface
