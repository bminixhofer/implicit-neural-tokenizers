"""LLM vocab surfaces -> bytes (byte-level BPE), the input to the MaxMatch anchor."""

import pytest

from zett.maxmatch import _extract_vocab_bytes, surface_to_bytes


def _tok(name):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as e:  # not cached / offline
        pytest.skip(f"{name} unavailable: {e}")


def test_qwen_byte_level_surfaces():
    from int.utils import CHARS_TO_BYTES

    tok = _tok("Qwen/Qwen3-0.6B-Base")
    convert = surface_to_bytes(tok)
    assert convert("Ġthe") == b" the"
    assert convert("▁") is None  # not a GPT-2 byte alias
    kept = _extract_vocab_bytes("Qwen/Qwen3-0.6B-Base", 16)
    ref = []
    for s, tid in tok.get_vocab().items():
        try:
            b = bytes(CHARS_TO_BYTES[c] for c in s)
        except KeyError:
            continue
        if 1 <= len(b) <= 16 and 0 not in b:
            ref.append((b, int(tid)))
    assert sorted(kept) == sorted(ref)
