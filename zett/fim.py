"""Fill-in-the-middle (FIM) training transform (Bavarian et al. 2022).

A row is cut into prefix / middle / suffix and rearranged around the model's
marker surfaces (reserved specials):

- ``psm``:       <PRE> prefix <SUF> suffix <MID> middle
- ``spm``:       <SUF> suffix <PRE> prefix <MID> middle
- ``spm_nomid``: <SUF> suffix <PRE> prefix middle

Under ``split_middle`` the prefix | middle cut of spm_nomid is marked with
``FIM_CUT``, which train_rl.py turns into a segment boundary so the two sides
are tokenized separately, as at inference.
"""

from __future__ import annotations

import json
from typing import NamedTuple

import numpy as np
import regex

FIM_FORMATS = ("psm", "spm", "spm_nomid")
# Private-use code points marking the prefix | middle cut (removed before tokenization);
# the second one marks rows whose cuts sit on word boundaries.
FIM_CUT = "\ue000"
FIM_CUT_ALIGNED = "\ue001"


class FimMarkers(NamedTuple):
    prefix: str
    suffix: str
    middle: str


def pretokenizer_regex(tokenizer) -> regex.Pattern:
    """The Split regex of a ``tokenizers.Tokenizer``'s pre-tokenizer; its split
    points are the word boundaries aligned cuts snap to."""
    pre = json.loads(tokenizer.to_str())["pre_tokenizer"]
    for step in pre.get("pretokenizers", [pre]):
        if step["type"] == "Split" and "Regex" in step["pattern"]:
            return regex.compile(step["pattern"]["Regex"])
    raise ValueError(f"no Split regex in pre-tokenizer {pre}")


def fim_arrange(
    prefix: str, middle: str, suffix: str, fmt: str, markers: FimMarkers, cut: str = ""
) -> str:
    """The FIM layout of one (prefix, middle, suffix) split; the middle comes last.
    ``cut`` is placed between prefix and middle (spm_nomid only)."""
    p, s, m = markers
    if fmt == "psm":
        return f"{p}{prefix}{s}{suffix}{m}{middle}"
    if fmt == "spm":
        return f"{s}{suffix}{p}{prefix}{m}{middle}"
    if fmt == "spm_nomid":
        return f"{s}{suffix}{p}{prefix}{cut}{middle}"
    raise ValueError(f"unknown FIM format {fmt!r}; expected one of {FIM_FORMATS}")


def fim_transform(
    text: str,
    rng: np.random.RandomState,
    rate: float,
    formats: tuple[str, ...],
    markers: FimMarkers,
    split_middle: bool = False,
    window_bytes: int = 0,
    middle_chars: tuple[int, ...] = (),
    aligned_rate: float = 0.0,
    word_split: regex.Pattern | None = None,
) -> str:
    """With probability ``rate``, one FIM rearrangement of ``text`` in a format
    drawn uniformly from ``formats``; otherwise ``text`` unchanged.

    Marker surfaces already in the raw text are removed first. Cuts are over
    code points. ``window_bytes`` > 0
    crops every row (FIM or not) to a uniform window of at most that many bytes.
    ``middle_chars`` = (lo, hi) draws the middle length log-uniformly in
    [lo, hi] instead of from two uniform cuts. With probability ``aligned_rate``
    a FIM row instead gets both cuts on ``word_split`` boundaries and is
    marked with ``FIM_CUT_ALIGNED`` (split_middle only).
    """
    for surface in (*markers, FIM_CUT, FIM_CUT_ALIGNED):
        text = text.replace(surface, "")
    if window_bytes > 0:
        text = crop_window(text, window_bytes, rng)
    if rng.random_sample() >= rate:
        return text
    aligned = aligned_rate > 0 and rng.random_sample() < aligned_rate
    if aligned:
        i, j = aligned_cuts(text, rng, middle_chars, word_split)
    elif middle_chars:
        lo, hi = middle_chars
        n = min(len(text), int(np.exp(rng.uniform(np.log(lo), np.log(hi + 1)))))
        i = rng.randint(0, len(text) - n + 1)
        j = i + n
    else:
        i, j = np.sort(rng.randint(0, len(text) + 1, size=2))
    fmt = formats[rng.randint(len(formats))]
    cut = (FIM_CUT_ALIGNED if aligned else FIM_CUT) if split_middle else ""
    return fim_arrange(text[:i], text[i:j], text[j:], fmt, markers, cut=cut)


def aligned_cuts(
    text: str, rng: np.random.RandomState, middle_chars: tuple[int, ...], word_split: regex.Pattern
) -> tuple[int, int]:
    """Start uniform over word boundaries; the end is the first boundary at least
    the drawn middle length later (two uniform boundaries without ``middle_chars``)."""
    bounds = sorted({m.start() for m in word_split.finditer(text)} | {0, len(text)})
    if not middle_chars:
        i, j = np.sort(rng.choice(bounds, size=2))
        return int(i), int(j)
    lo, hi = middle_chars
    n = int(np.exp(rng.uniform(np.log(lo), np.log(hi + 1))))
    i = bounds[rng.randint(len(bounds) - 1)] if len(bounds) > 1 else 0
    j = next((b for b in bounds if b >= i + n), len(text))
    return i, j


def crop_window(text: str, window_bytes: int, rng: np.random.RandomState) -> str:
    """A uniform window of at most ``window_bytes`` UTF-8 bytes; a code point cut
    at either edge is dropped."""
    raw = text.encode()
    if len(raw) <= window_bytes:
        return text
    start = rng.randint(0, len(raw) - window_bytes + 1)
    return raw[start:start + window_bytes].decode(errors="ignore")


def split_at_fim_cut(text: str) -> list[str]:
    """``[before, after]`` the cut (either kind), or ``[text, ""]`` for a row without one."""
    cut = FIM_CUT_ALIGNED if FIM_CUT_ALIGNED in text else FIM_CUT
    head, _, tail = text.partition(cut)
    return [head, tail]


def is_aligned_cut(text: str) -> bool:
    return FIM_CUT_ALIGNED in text
