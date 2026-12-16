"""Unit tests for the UnigramLM candidate scoring plumbing.

Covers the model-free mechanical pieces of the unigram path:

  * the per-slot + per-edge gathers that ``scripts/train.py`` runs to turn
    ``token_score`` into ``psi`` (mirrored here in NumPy): a slotted edge reads
    its candidate score, a valid-but-unslotted edge (overflow, ``match == -1``)
    scores a neutral ``psi = 0``, and only a non-edge (``~in_edge_valid``) is
    masked to ``LARGE_NEGATIVE``. Also checks the band ``packbits`` round-trip
    through the device-side ``unpack_band_bits`` (plain ``np.unpackbits``).
"""

from __future__ import annotations

import numpy as np

from int.utils import LARGE_NEGATIVE


# ---- train.py gather math (NumPy mirror) ----

def _cand_score_from_locator(token_score, loc):
    """Mirror of train.py: gather token_score[b, chunk, pos] -> cand_score[b, slot]."""
    B, Cc, Sc = token_score.shape
    chunk = np.clip(loc[..., 0], 0, None)
    p = np.clip(loc[..., 1], 0, None)
    lin = chunk * Sc + p
    return np.take_along_axis(token_score.reshape(B, Cc * Sc), lin, axis=1)


def _psi_from_match(cand_score, match, in_edge_valid):
    """Mirror of train.py: slotted edge -> cand_score[b, match]; valid-but-unslotted
    edge (match=-1) -> neutral 0; non-edge (~in_edge_valid) -> LARGE_NEGATIVE."""
    B, C, N, L = match.shape
    flat = np.take_along_axis(
        cand_score, np.clip(match, 0, None).reshape(B, C * N * L), axis=1
    ).reshape(B, C, N, L)
    flat = np.where(match >= 0, flat, np.float32(0.0))
    return np.where(in_edge_valid, flat, np.float32(LARGE_NEGATIVE))


def test_locator_gather_matches_reps():
    token_score = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    loc = np.array([[[0, 1], [2, 3], [-1, -1]],
                    [[1, 0], [0, 0], [2, 2]]], dtype=np.int32)
    cand = _cand_score_from_locator(token_score, loc)
    assert cand[0, 0] == token_score[0, 0, 1]
    assert cand[0, 1] == token_score[0, 2, 3]
    assert cand[1, 0] == token_score[1, 1, 0]
    assert cand[1, 2] == token_score[1, 2, 2]


def test_psi_gather_and_mask():
    # B=1, C=1, N=3, L=2. Slot 0->score 10, slot 1->score 20.
    cand_score = np.array([[10.0, 20.0]], dtype=np.float32)
    match = np.array([[[[0, -1], [1, 0], [-1, -1]]]], dtype=np.int64)  # [1,1,3,2]
    # in_edge_valid is the full DAG, decoupled from slotting: edge (eb=0, dm=1) is
    # a valid but UNSLOTTED edge (overflow) -> psi 0; the (eb=2, *) band holds no
    # edges -> LARGE_NEGATIVE.
    in_edge_valid = np.array(
        [[[[True, True], [True, True], [False, False]]]], dtype=bool
    )
    psi = _psi_from_match(cand_score, match, in_edge_valid)
    assert psi[0, 0, 0, 0] == 10.0          # slot 0
    assert psi[0, 0, 1, 0] == 20.0          # slot 1
    assert psi[0, 0, 1, 1] == 10.0          # slot 0 again (shared token type)
    assert psi[0, 0, 0, 1] == 0.0           # valid but unslotted edge -> neutral 0
    assert psi[0, 0, 2, 0] == np.float32(LARGE_NEGATIVE)  # non-edge masked
    assert psi[0, 0, 2, 1] == np.float32(LARGE_NEGATIVE)


def test_band_packbits_roundtrip():
    # in_edge_valid and the (match >= 0) mask are both stored bit-packed over the
    # band axis; the device unpacks with np.unpackbits semantics. Round-trip must
    # be exact over [.., L] (L not a multiple of 8).
    L = 5
    valid = np.array([[True, False, True, False, True]], dtype=bool)  # [1, L]
    packed = np.packbits(valid, axis=-1)                  # [1, ceil(L/8)]
    unpacked = np.unpackbits(packed, axis=-1)[..., :L].astype(bool)
    assert unpacked.tolist() == valid.tolist()
