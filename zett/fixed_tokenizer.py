"""The fixed-tokenizer arm of train_rl.py: one tokenizer from disk emitting the same
per-segment rows as the INT decode, with the same normalizer and byte windows so
tokens/byte and bits/byte are comparable between the arms.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from zett.sampler import _build_surface_form_matrix


def load_tokenizer(path: str) -> Tokenizer:
    """Load a serialized tokenizer from a directory or a ``tokenizer.json``."""
    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer.json"
    if not p.is_file():
        raise FileNotFoundError(f"no tokenizer.json at {path!r} (looked at {p})")
    return Tokenizer.from_file(str(p))


def vocab_byte_surfaces(tokenizer: Tokenizer, vocab_slots: int) -> list[bytes]:
    """Per-id byte surfaces, b"" for empty slots and for the loser of a duplicate surface.

    SentencePiece vocabs hold ASCII bytes twice (token and <0xNN> fallback); two
    identical rows would split every such target's probability, so only the id
    the tokenizer itself emits keeps the surface.
    """
    vocab_bytes = tokenizer.get_vocab_bytes()
    by_surface: dict[bytes, list[int]] = {}
    for tid, surface in vocab_bytes.items():
        if surface and int(tid) < vocab_slots:
            by_surface.setdefault(surface, []).append(int(tid))
    out = [b""] * vocab_slots
    for surface, ids in by_surface.items():
        keep = min(ids)
        if len(ids) > 1:
            try:
                enc = tokenizer.encode(surface.decode("utf-8"), add_special_tokens=False).ids
            except UnicodeDecodeError:
                enc = []
            if len(enc) == 1 and enc[0] in ids:
                keep = enc[0]
        out[keep] = surface
    return out


def _trim_to_codepoint_boundary(window: bytes) -> bytes:
    """Drop a trailing partial UTF-8 sequence so the window decodes cleanly."""
    end = len(window)
    while end > 0 and (window[end - 1] & 0xC0) == 0x80:
        end -= 1
    if end == 0:
        return b""
    lead = window[end - 1]
    if lead < 0x80:
        need = 1
    elif lead >= 0xF0:
        need = 4
    elif lead >= 0xE0:
        need = 3
    elif lead >= 0xC0:
        need = 2
    else:  # stray continuation byte with no lead: drop it
        return window[: end - 1]
    return window if len(window) - (end - 1) >= need else window[: end - 1]


class FixedTokenizerSource:
    """One tokenizer tokenizing text into INT-arm-shaped rows. Its vocabulary occupies
    ids 0..V-1 of the hypernet's vocab axis (`vocab_slots`); the rest stay empty."""

    def __init__(
        self,
        path: str,
        *,
        vocab_slots: int,
        surface_maxlen_bytes: int,
        normalizer,
        block_size: int,
    ):
        self.path = path
        self.tokenizer = load_tokenizer(path)
        self.vocab_size = int(self.tokenizer.get_vocab_size())
        self.vocab_slots = int(vocab_slots)
        self.block_size = int(block_size)
        self.normalizer = normalizer
        if self.vocab_size > self.vocab_slots:
            raise ValueError(
                f"fixed tokenizer at {path!r} has {self.vocab_size} tokens but "
                f"the hypernet vocab axis is {self.vocab_slots}; raise "
                "--vocab-size (and --int-max-completions, which caps the LM's "
                "vocab axis) to at least the tokenizer's size"
            )

        token_bytes_list = vocab_byte_surfaces(self.tokenizer, self.vocab_size)
        surface, mask = _build_surface_form_matrix(
            token_bytes_list, self.vocab_slots, surface_maxlen_bytes
        )
        self.surface_form_matrix = surface
        self.surface_lengths = mask.sum(axis=1).astype(np.uint32)
        # Longer surfaces would under-count bytes.
        overlong = [
            tid for tid, b in enumerate(token_bytes_list)
            if len(b) > surface_maxlen_bytes
        ]
        if overlong:
            raise ValueError(
                f"{len(overlong)} tokens exceed surface_maxlen_bytes="
                f"{surface_maxlen_bytes} (first id {overlong[0]}); their byte "
                "lengths would be truncated and tokens-per-byte would be wrong"
            )

    def encode_rows(
        self,
        per_lane_segments: list[list[list[str]]],
        segments,
        *,
        int_embed: np.ndarray,
    ) -> tuple[list[list[dict]], dict]:
        """[K][B][R] segment texts -> [R][K] row dicts (for assemble_segments) + window metrics."""
        K = len(per_lane_segments)
        B = len(per_lane_segments[0])
        rows: list[list[dict]] = []
        raw_bytes = window_bytes = 0
        for seg in segments:
            side = "tail" if seg.keep == "tail" else "head"
            per_seg: list[dict] = []
            for k in range(K):
                windows = []
                starts = np.zeros(B, dtype=np.int64)
                for b in range(B):
                    text = per_lane_segments[k][b][seg.index]
                    raw = self.normalizer(text)
                    raw_bytes += len(raw)
                    start = 0
                    if side == "tail" and len(raw) > seg.byte_cap:
                        start = len(raw) - seg.byte_cap
                        while start < len(raw) and (raw[start] & 0xC0) == 0x80:
                            start += 1
                    window = _trim_to_codepoint_boundary(
                        raw[start:start + seg.byte_cap]
                    )
                    window_bytes += len(window)
                    starts[b] = start
                    windows.append(window.decode("utf-8"))
                per_seg.append(
                    self._encode_window(windows, starts, side, int_embed[k])
                )
            rows.append(per_seg)
        metrics = {
            "capacity/byte_window/dropped_fraction": float(
                max(raw_bytes - window_bytes, 0) / max(raw_bytes, 1)
            ),
        }
        return rows, metrics

    def _encode_window(
        self,
        windows: list[str],
        starts: np.ndarray,
        side: str,
        int_embed: np.ndarray,
    ) -> dict:
        """One lane's windowed segment texts -> a decode-shaped row dict."""
        B = len(windows)
        L = self.block_size
        input_ids = np.zeros((B, L), dtype=np.int32)
        attention_mask = np.zeros((B, L), dtype=np.bool_)
        byte_start = starts.astype(np.int64).copy()
        lengths = self.surface_lengths
        encodings = self.tokenizer.encode_batch(windows, add_special_tokens=False)
        for b, enc in enumerate(encodings):
            ids = np.asarray(enc.ids, dtype=np.int32)
            if ids.size > L:
                # Drop from the end the window was anchored to.
                if side == "tail":
                    byte_start[b] += int(lengths[ids[: ids.size - L]].sum())
                    ids = ids[ids.size - L:]
                else:
                    ids = ids[:L]
            input_ids[b, : ids.size] = ids
            attention_mask[b, : ids.size] = True
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "byte_start": byte_start,
            "surface_form_matrix": self.surface_form_matrix,
            "surface_lengths": lengths,
            "int_embed": np.asarray(int_embed, dtype=np.float32),
            "vocab_raw_tokens": np.asarray(self.vocab_size, dtype=np.int32),
            "vocab_kept_tokens": np.asarray(self.vocab_size, dtype=np.int32),
            "vocab_truncated_tokens": np.asarray(0, dtype=np.int32),
        }
