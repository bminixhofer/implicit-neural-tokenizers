"""Reserved special tokens at ids 0..S-1 of every sampled vocabulary.

Sampled vocabularies are reconstructed from text, so they have no terminator or
other markers; the configured `int_special_tokens` are spliced in at the front,
the only position that stays fixed while the reconstructed count varies. Token
byte lengths are therefore carried explicitly (`token_lengths`) rather than
derived from a length-sorted id order. `prepend` is the one place that builds
the layout.
"""

from __future__ import annotations

import numpy as np


def surfaces(config) -> list[bytes]:
    """UTF-8 bytes of each configured special token, in id order (id = index)."""
    configured = getattr(config, "int_special_tokens", ()) or ()
    if isinstance(configured, str):
        raise TypeError(
            "int_special_tokens must be a sequence of strings, not a single "
            f"string ({configured!r}); did you mean [{configured!r}]?"
        )
    out = [s.encode("utf-8") for s in configured]
    for surface, raw in zip(out, configured):
        if not surface:
            raise ValueError("special token surfaces must be non-empty")
        if out.count(surface) > 1:
            raise ValueError(f"duplicate special token surface {raw!r}")
    return out


def zero_readout(config, width: int) -> np.ndarray:
    """The [S, width] readout of the specials: zeros (score_bias decides whether a special wins)."""
    return np.zeros((num_special(config), int(width)), np.float32)


def surface_buffer(config, width: int) -> tuple[np.ndarray, np.ndarray, int]:
    """The reserved surfaces as a ``(token_bytes [S, width], lengths [S], S)``
    vocabulary buffer, in id order."""
    special = surfaces(config)
    out_bytes = np.zeros((len(special), width), np.uint8)
    out_lengths = np.zeros(len(special), np.int32)
    for slot, surface in enumerate(special):
        if len(surface) > width:
            raise ValueError(
                f"special token {surface!r} is {len(surface)} bytes, wider than "
                f"the vocabulary buffer ({width})"
            )
        out_bytes[slot, : len(surface)] = np.frombuffer(surface, dtype=np.uint8)
        out_lengths[slot] = len(surface)
    return out_bytes, out_lengths, len(special)


def num_special(config) -> int:
    """Number of reserved leading ids (0 when none are configured)."""
    return len(surfaces(config))


def eos_token_id(config) -> int | None:
    """Index of int_eos_token in int_special_tokens, or None when unset."""
    eos = getattr(config, "int_eos_token", "") or ""
    if not eos:
        return None
    configured = list(getattr(config, "int_special_tokens", ()) or ())
    if eos not in configured:
        raise ValueError(
            f"int_eos_token {eos!r} is not in int_special_tokens {configured!r}; "
            "the terminator must itself be a reserved token"
        )
    return configured.index(eos)


def validate(config, *, max_token_bytes: int, band: int) -> None:
    """Reject surfaces longer than the vocabulary buffer width or the CRF band (never emittable)."""
    limit = min(int(max_token_bytes), int(band))
    for surface in surfaces(config):
        if len(surface) > limit:
            raise ValueError(
                f"special token {surface!r} is {len(surface)} bytes, over the "
                f"{limit}-byte limit (min of the vocab buffer width "
                f"{max_token_bytes} and the CRF band {band}); it could never be "
                "produced by segmenting text"
            )
    eos_token_id(config)  # surfaces the int_eos_token/int_special_tokens mismatch


def prepend(
    token_bytes: np.ndarray,      # [n_rows, W] uint8, reconstructed buffer
    token_lengths: np.ndarray,    # [>=total_tokens] int32 byte length per token
    total_tokens: int,
    config,
    *,
    capacity: int | None = None,
    token_readout: np.ndarray | None = None,   # [n_rows, R] f32, per-token scores
    special_readout: np.ndarray | None = None,  # [S, R] f32, the specials' own
) -> tuple[np.ndarray, np.ndarray, int, int, np.ndarray | None, np.ndarray]:
    """Build (token_bytes, token_lengths, total_tokens, n_duplicates, readout, source_rows).

    Ids 0..S-1 are the configured surfaces, followed by the reconstructed
    tokens. A reconstructed duplicate of a special surface is dropped (counted
    in n_duplicates: relocated, not lost). `capacity` caps the total id count,
    specials included. `token_readout` rides the same drop/shift, with
    `special_readout` at ids 0..S-1. `source_rows` is the pre-prepend row of
    each id (-1 for the specials).
    """
    assert not (token_readout is not None and special_readout is None
                and num_special(config) > 0), (
        "token_readout requires special_readout for the reserved ids"
    )
    token_bytes = np.asarray(token_bytes)
    total_tokens = int(total_tokens)
    width = token_bytes.shape[1]
    special = surfaces(config)
    n_special = len(special)

    lengths = np.asarray(token_lengths, dtype=np.int32)[:total_tokens]
    readout = (None if token_readout is None
               else np.asarray(token_readout, dtype=np.float32)[:total_tokens])
    if n_special == 0:
        if capacity is not None and total_tokens > capacity:
            total_tokens = max(int(capacity), 0)
            lengths = lengths[:total_tokens]
            if readout is not None:
                readout = readout[:total_tokens]
        return (token_bytes, lengths, total_tokens, 0, readout,
                np.arange(total_tokens, dtype=np.int32))

    for surface in special:
        if len(surface) > width:
            raise ValueError(
                f"special token {surface!r} is {len(surface)} bytes, wider than "
                f"the vocabulary buffer ({width})"
            )

    # Drop reconstructed duplicates of a special surface.
    keep = np.ones(total_tokens, dtype=bool)
    special_by_len: dict[int, list[bytes]] = {}
    for surface in special:
        special_by_len.setdefault(len(surface), []).append(surface)
    for length, group in special_by_len.items():
        candidates = np.nonzero(lengths[:total_tokens] == length)[0]
        if candidates.size == 0:
            continue
        rows = token_bytes[candidates, :length]
        for surface in group:
            target = np.frombuffer(surface, dtype=np.uint8)
            keep[candidates[(rows == target).all(axis=1)]] = False

    n_duplicates = int(total_tokens - keep.sum())
    kept = np.nonzero(keep)[0]
    if capacity is not None:
        kept = kept[: max(int(capacity) - n_special, 0)]

    out_rows = n_special + kept.size
    out_bytes = np.zeros((out_rows, width), np.uint8)
    out_lengths = np.zeros(out_rows, np.int32)
    source_rows = np.full(out_rows, -1, np.int32)
    source_rows[n_special:] = kept
    out_readout = None
    if readout is not None:
        out_readout = np.zeros((out_rows, readout.shape[1]), np.float32)
        out_readout[:n_special] = np.asarray(special_readout, np.float32)[:n_special]
    for slot, surface in enumerate(special):
        out_bytes[slot, : len(surface)] = np.frombuffer(surface, dtype=np.uint8)
        out_lengths[slot] = len(surface)
    if kept.size:
        out_bytes[n_special:] = token_bytes[kept]
        out_lengths[n_special:] = lengths[kept]
        if out_readout is not None:
            out_readout[n_special:] = readout[kept]
    return out_bytes, out_lengths, out_rows, n_duplicates, out_readout, source_rows


def score_bias(token_scores: np.ndarray, config) -> np.ndarray:
    """Add int_special_token_bias to the reserved ids' unigram scores.

    Without it a special competes with every ordinary segmentation of its bytes
    and is usually shredded. ~1e3 dominates; much larger values eat f32 precision
    of every later score difference in the DP.
    """
    bias = float(getattr(config, "int_special_token_bias", 0.0) or 0.0)
    n_special = num_special(config)
    if bias == 0.0 or n_special == 0:
        return token_scores
    token_scores = np.array(token_scores, copy=True)
    token_scores[:n_special] += bias
    return token_scores
