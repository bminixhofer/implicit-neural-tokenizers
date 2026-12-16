"""Host (rust-backed) CRF decode: MAP or sampled tokenization of texts under a
discovered vocabulary and its per-token UnigramLM scores (optionally with the
aggregate context u/v_tok). Indexing follows int/crf.py. No JAX/torch imports:
this runs on hosts that must stay off the accelerator.
"""

from __future__ import annotations

import numpy as np


def _validate_real_vocab_size(
    total_tokens: int,
    vocab_size: int,
) -> None:
    total_tokens = int(total_tokens)
    vocab_size = int(vocab_size)
    if total_tokens > vocab_size:
        raise ValueError(
            "host decode cannot map reconstructed vocab ids into the "
            f"output vocab: total_tokens={total_tokens} > vocab_size={vocab_size}. "
            "Increase config.vocab_size or lower the reconstructed INT vocab size."
        )


def token_lengths_from_offsets(token_offsets, total_tokens: int) -> np.ndarray:
    """Byte length per reconstructed id; ``token_offsets[d]`` counts the BFS
    tokens of length ``<= d+1`` (BFS emits them depth by depth)."""
    total_tokens = int(total_tokens)
    if total_tokens <= 0:
        return np.zeros(0, dtype=np.int32)
    ids = np.arange(total_tokens, dtype=np.int64)
    depth = np.searchsorted(np.asarray(token_offsets), ids, side="right")
    return (depth + 1).astype(np.int32)


def membership_edges(text_bytes, text_len, token_bytes, token_lengths,
                     total_tokens, N, L):
    """Every vocabulary-token occurrence in every text, as ``(m_idx, eb, dm, tid)``
    int32 arrays. Tokens longer than ``L`` are dropped; duplicate surfaces resolve
    to the smallest token id, so there is at most one edge per (text, eb, dm)."""
    import rust_utils

    return rust_utils.membership_edges_batch(
        np.ascontiguousarray(text_bytes, dtype=np.uint8),
        np.ascontiguousarray(text_len, dtype=np.int32),
        np.ascontiguousarray(token_bytes[:int(total_tokens)], dtype=np.uint8),
        np.ascontiguousarray(token_lengths[:int(total_tokens)], dtype=np.int32),
        int(total_tokens), int(N), int(L),
    )


def membership_band(text_bytes, text_len, token_bytes, token_lengths,
                    total_tokens, N, L):
    """Dense ``membership_edges``: ``(real_valid[M,N,L] bool, match[M,N,L] int32)``
    with ``match`` = token id (-1 where no edge)."""
    M = np.asarray(text_bytes).shape[0]
    real_valid = np.zeros((M, N, L), dtype=bool)
    match = np.full((M, N, L), -1, dtype=np.int32)
    m_idx, eb, dm, tid = membership_edges(
        text_bytes, text_len, token_bytes, token_lengths, total_tokens, N, L)
    if m_idx.size:
        real_valid[m_idx, eb, dm] = True
        match[m_idx, eb, dm] = tid
    return real_valid, match


def build_C_longest(m_idx, eb, dm, tid, batch, N, token_vtok):
    """Aggregate context ``C[batch, N+1, d]``: ``v_tok`` of the longest edge ending
    at each boundary (0 if none)."""
    d = int(token_vtok.shape[1])
    C = np.zeros((batch, N + 1, d), np.float32)
    if m_idx.size == 0:
        return C
    end = eb.astype(np.int64) + 1                      # end boundary in [1, N]
    flat = m_idx.astype(np.int64) * (N + 1) + end
    order = np.lexsort((dm, flat))                     # per boundary: dm ascending
    fs = flat[order]
    last = np.ones(order.size, bool)
    last[:-1] = fs[1:] != fs[:-1]
    win = order[last]                                  # longest edge per boundary
    C.reshape(-1, d)[flat[win]] = token_vtok[tid[win].astype(np.int64)]
    return C


def host_tokenize_decode_unigram(
    text_bytes: np.ndarray,      # [B, maxlen] int32/uint8
    text_len: np.ndarray,        # [B] int32
    token_scores: np.ndarray,    # [total_tokens] float32 (per-type psi)
    token_bytes: np.ndarray,     # [n_tok, num_past_bytes] uint8
    token_lengths: np.ndarray,   # [n_tok] int32 byte length per token
    total_tokens: int,
    max_block_size: int,
    vocab_size: int,
    band_size: int,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
    truncation_side: str = "right",
    token_u: np.ndarray | None = None,     # [total_tokens, d] f32 (aggregate ctx)
    token_vtok: np.ndarray | None = None,  # [total_tokens, d] f32 (aggregate ctx)
):
    """MAP (or, at ``temperature > 0``, sampled) segmentation with
    psi(edge) = token_scores[tid] + token_u[tid] . C[row, start] (context off when
    ``token_vtok`` is None).

    Returns ``(input_ids[B, max_block_size] int32, attn_mask[B, max_block_size] bool)``.
    """
    import rust_utils

    text_bytes = np.asarray(text_bytes)
    text_len = np.ascontiguousarray(text_len, dtype=np.int32)
    token_scores = np.ascontiguousarray(token_scores, dtype=np.float32)
    token_lengths = np.asarray(token_lengths)
    token_bytes = np.ascontiguousarray(token_bytes)
    if truncation_side not in ("right", "left"):
        raise ValueError(
            "truncation_side must be 'right' or 'left', got "
            f"{truncation_side!r}"
        )
    B = text_bytes.shape[0]
    N = int(text_bytes.shape[1])
    L = int(band_size)
    total_tokens = int(total_tokens)
    _validate_real_vocab_size(total_tokens, vocab_size)

    agg = token_vtok is not None
    if agg:
        if token_u is None:
            raise ValueError("aggregate context needs token_u and token_vtok")
        token_u = np.ascontiguousarray(token_u, dtype=np.float32)
        token_vtok = np.ascontiguousarray(token_vtok, dtype=np.float32)
        if token_u.shape != (total_tokens, token_vtok.shape[-1]) or \
                token_vtok.shape[0] != total_tokens:
            raise ValueError(
                f"aggregate context shapes mismatch: token_u {token_u.shape}, "
                f"token_vtok {token_vtok.shape}, total_tokens {total_tokens}"
            )
    elif token_u is not None:
        raise ValueError("token_u requires token_vtok (aggregate context)")

    m_idx, eb, dm, tid = membership_edges(
        text_bytes, text_len, token_bytes, token_lengths, total_tokens, N, L)

    if agg:
        u_arr = token_u
        v_arr = build_C_longest(m_idx, eb, dm, tid, B, N, token_vtok)
    else:
        u_arr = np.zeros((total_tokens, 0), dtype=np.float32)
        v_arr = np.zeros((B, 0, 0), dtype=np.float32)

    if temperature > 0.0 and rng is None:
        rng = np.random.default_rng()
    seed = (
        int(rng.integers(np.iinfo(np.int64).max)) if temperature > 0.0 else 0
    )
    ids, mask = rust_utils.crf_decode_batch_unigram(
        token_scores, u_arr, v_arr,
        text_len,
        np.ascontiguousarray(m_idx, dtype=np.int32),
        np.ascontiguousarray(eb, dtype=np.int32),
        np.ascontiguousarray(dm, dtype=np.int32),
        np.ascontiguousarray(tid, dtype=np.int32),
        N, int(max_block_size), int(vocab_size),
        float(temperature), seed, truncation_side == "left",
    )
    return np.asarray(ids), np.asarray(mask)


def vocab_blob(token_bytes, token_lengths, total_tokens: int):
    """Dense ``[n_tok, W]`` rows -> ``segment_bits``' blob layout:
    ``(blob uint8, offsets uint32 [total + 1])``."""
    total_tokens = int(total_tokens)
    lengths = np.asarray(token_lengths[:total_tokens], dtype=np.int64)
    offsets = np.zeros(total_tokens + 1, dtype=np.uint32)
    offsets[1:] = np.cumsum(lengths)
    rows = np.asarray(token_bytes[:total_tokens])
    keep = np.arange(rows.shape[1])[None, :] < lengths[:, None]
    return np.ascontiguousarray(rows[keep], dtype=np.uint8), offsets


def segment_bits(text_bytes, text_len, blobs, offsets, readouts, band_size: int):
    """Token-END boundary bits ``[K, B, N/8]`` (packbits layout) and token
    counts ``[K, B]`` of the MAP segmentation of B texts under K tokenizers
    ``(blobs[k], offsets[k], readouts[k] [V, 1+2d] fp16)``. Same result as
    ``host_tokenize_decode_unigram`` at temperature 0, fused in rust."""
    import rust_utils

    bits, counts = rust_utils.segment_bits_batch(
        np.ascontiguousarray(text_bytes, dtype=np.uint8),
        np.ascontiguousarray(text_len, dtype=np.int32),
        [np.ascontiguousarray(x, dtype=np.uint8) for x in blobs],
        [np.ascontiguousarray(x, dtype=np.uint32) for x in offsets],
        [np.ascontiguousarray(x, dtype=np.float16).view(np.uint16) for x in readouts],
        int(band_size),
    )
    return np.asarray(bits), np.asarray(counts)


def boundary_bits_from_ids(input_ids, attention_mask, token_lengths, width: int):
    """``[B, N/8]`` END bits from a decode's ids: bit p set iff a token ends at
    node p < width."""
    B = input_ids.shape[0]
    rows = np.zeros((B, width), dtype=bool)
    lengths = np.asarray(token_lengths, dtype=np.int64)
    for b in range(B):
        n = int(attention_mask[b].sum())
        ends = np.cumsum(lengths[input_ids[b, :n]])
        rows[b, ends[ends < width]] = True
    return np.packbits(rows, axis=1)
