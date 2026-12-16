"""MaxMatch (greedy longest-prefix) tokenization of sampled-vocabulary surfaces
into LLM tokens, via the Rust ``rust_utils.MaxMatcher``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class MaxMatchLookup:
    """Picklable description of the LLM vocab; the Rust matcher is built from it per process."""

    llm_name: str
    max_token_bytes: int
    kept: list[tuple[bytes, int]] | None = None  # (token_bytes, llm_id); None = extract on build


def surface_to_bytes(tok) -> Callable[[str], bytes | None]:
    """``surface -> bytes`` (None = not representable) for a byte-level BPE tokenizer."""
    from int.utils import CHARS_TO_BYTES

    def convert(s: str) -> bytes | None:
        try:
            return bytes(CHARS_TO_BYTES[c] for c in s)
        except KeyError:
            return None
    return convert


def _extract_vocab_bytes(llm_name: str, max_token_bytes: int) -> list[tuple[bytes, int]]:
    """[(token_bytes, llm_token_id), ...] sorted by id: tokens of 1..max_token_bytes
    bytes without NUL (the surface pad byte). Every byte 1..255 must be a token,
    or MaxMatch could stall."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(llm_name)
    convert = surface_to_bytes(tok)
    by_bytes: dict[bytes, list[tuple[str, int]]] = {}
    for s, tid in tok.get_vocab().items():
        b = convert(s)
        if b is None or not (1 <= len(b) <= max_token_bytes) or 0 in b:
            continue
        by_bytes.setdefault(b, []).append((s, int(tid)))
    collisions = {b: v for b, v in by_bytes.items() if len(v) > 1}
    if collisions:
        raise ValueError(
            f"{llm_name}: {len(collisions)} byte surfaces have more than one token, "
            f"e.g. {list(collisions.items())[:3]}; MaxMatch needs one id per surface"
        )
    kept = sorted([(b, v[0][1]) for b, v in by_bytes.items()], key=lambda x: x[1])

    single = {b for b, _ in kept if len(b) == 1}
    missing = [v for v in range(1, 256) if bytes([v]) not in single]
    if missing:
        raise AssertionError(
            f"LLM tokenizer is missing {len(missing)} single-byte tokens (e.g. {missing[:8]})"
        )
    return kept


def build_orig_vocab_lookup(llm_name: str, max_token_bytes: int) -> MaxMatchLookup:
    return MaxMatchLookup(llm_name, max_token_bytes, _extract_vocab_bytes(llm_name, max_token_bytes))


def build_rust_matcher(lookup: MaxMatchLookup):
    """The Rust ``MaxMatcher`` for ``lookup`` (heavy: build once per process)."""
    import rust_utils

    kept = lookup.kept if lookup.kept is not None else _extract_vocab_bytes(
        lookup.llm_name, lookup.max_token_bytes
    )
    return rust_utils.MaxMatcher(kept)


def maxmatch_to_orig_tokens_cpu(
    matcher,
    surface_form_matrix: np.ndarray,     # [V, S_bytes] uint8, left-aligned
    surface_attention_mask: np.ndarray,  # [V, S_bytes] bool
    out_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Left-aligned ([V, out_len] int32 ids, [V, out_len] bool mask)."""
    bytes_left = np.ascontiguousarray(surface_form_matrix, dtype=np.uint8)
    lens_u32 = np.ascontiguousarray(np.asarray(surface_attention_mask).sum(axis=1), dtype=np.uint32)
    out_ids, out_lens = matcher.match_batch(bytes_left, lens_u32, out_len)
    out_mask = np.arange(out_len, dtype=np.int32)[None, :] < np.asarray(out_lens).astype(np.int32)[:, None]
    return np.asarray(out_ids), out_mask


DENSE_FIELDS = ("hn_ids", "hn_mask", "valid_slot", "token_byte_len")


def match_dense(
    matcher,
    dicts: list[dict],
    *,
    out_len: int,
    vocab_slots: int,
) -> tuple[list[dict], dict]:
    """MaxMatch each of K decoded vocabularies into dense [vocab_slots, out_len] hypernet inputs.

    Returns ``(per_tokenizer_dicts, stats)``; ``truncated`` counts slots with more
    than ``out_len`` pieces.
    """
    K = len(dicts)
    if K == 0:
        return [], {"offered": 0, "dropped": 0, "truncated": 0, "slots": 0}

    per_tokenizer = []
    offered = truncated = slots = 0
    for d in dicts:
        surfaces = np.ascontiguousarray(d["surface_form_matrix"], dtype=np.uint8)
        lengths = np.ascontiguousarray(d["surface_lengths"], dtype=np.uint32)
        out = matcher.match_dense_batch(surfaces, lengths, out_len, vocab_slots)
        fields = {
            name: np.ascontiguousarray(np.asarray(out[name])) for name in DENSE_FIELDS
        }
        per_tokenizer.append(fields)
        offered += int((lengths > 0).sum())
        truncated += int(np.asarray(out["pack_n_truncated"]))
        slots += int(np.asarray(out["pack_n_considered"]))

    return per_tokenizer, {"offered": offered, "dropped": 0, "truncated": truncated, "slots": slots}
