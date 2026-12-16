"""rust_utils.alm_align_batch matches the NumPy reference (alm_align_reference.py) bit for bit."""

import random

import numpy as np
import pytest

from alm_align_reference import compute_alm_alignment

rust_utils = pytest.importorskip("rust_utils")
if not hasattr(rust_utils, "alm_align_batch"):
    pytest.skip("rust_utils lacks alm_align_batch (stale build)", allow_module_level=True)


def _rust_one(s_bytes, s_ids, vocab, teacher, sw, tw, mc):
    av, at, ok = rust_utils.alm_align_batch(
        [s_bytes], [list(s_ids)], [list(teacher)],
        {int(k): v for k, v in vocab.items()},
        sw, tw, mc,
    )
    return av[0], at[0], bool(ok[0])


def _assert_match(case):
    p_s, p_t, p_ok = compute_alm_alignment(*case)
    r_s, r_t, r_ok = _rust_one(*case)
    assert p_ok == r_ok
    assert np.array_equal(p_s, r_s)
    assert np.array_equal(p_t, r_t)


FIXED_CASES = [
    (b"hello world", [0, 1], {0: b"hello", 1: b" world"},
     [b"hel", b"lo wor", b"ld"], 4, 4, 4),
    (b"ab cd", [0, 1, 2], {0: b"ab", 1: b" ", 2: b"cd"},
     [b"ab ", b"cd"], 8, 8, 8),
    (b"hello there", [0, 1, 2], {0: b"hello", 1: b" ", 2: b"there"},
     [b"Hello", b" there"], 8, 8, 8),  # H/h normalization diff
    (b"ab cd", [0, 1], {0: b"ab ", 1: b"cd"},
     [b"ab ", b"cd", b" ef"], 8, 8, 8),  # teacher tail dropped
    (b"hello", [0], {0: b"xyz"}, [b"hello"], 4, 4, 4),  # unalignable
]


@pytest.mark.parametrize("case", FIXED_CASES)
def test_fixed_cases_match(case):
    _assert_match(case)


def test_batch_independent_examples():
    # A single batched call must produce the same rows as per-example calls, with
    # a shared (union) byte vocab keyed by globally-unique ids.
    sb, si, tb, uni = [], [], [], {}
    refs = []
    nid = 0
    rng = random.Random(7)
    for _ in range(16):
        L = rng.randint(1, 12)
        text = bytes(rng.choice(b"abcd ") for _ in range(L))
        ids, vocab, pos = [], {}, 0
        while pos < len(text):
            step = rng.randint(1, 3)
            vocab[nid] = text[pos:pos + step]
            ids.append(nid)
            nid += 1
            pos += step
        teacher, pos = [], 0
        tt = bytearray(text)
        if tt and rng.random() < 0.4:
            tt[rng.randrange(len(tt))] = rng.choice(b"abcd ")
        while pos < len(tt):
            step = rng.randint(1, 3)
            teacher.append(bytes(tt[pos:pos + step]))
            pos += step
        sb.append(text); si.append(ids); tb.append(teacher)
        uni.update(vocab)
        refs.append(compute_alm_alignment(text, ids, vocab, teacher, 20, 20, 20))

    av, at, ok = rust_utils.alm_align_batch(sb, si, tb, uni, 20, 20, 20)
    for i, (p_s, p_t, p_ok) in enumerate(refs):
        assert bool(ok[i]) == p_ok
        assert np.array_equal(av[i], p_s)
        assert np.array_equal(at[i], p_t)


def test_fuzz_parity():
    rng = random.Random(0)
    alphabet = b"abcde "
    for _ in range(3000):
        L = rng.randint(1, 14)
        text = bytes(rng.choice(alphabet) for _ in range(L))
        ids, vocab, pos, nid = [], {}, 0, 0
        while pos < len(text):
            step = rng.randint(1, min(3, len(text) - pos))
            seg = text[pos:pos + step]
            vocab[nid] = seg
            ids.append(nid)
            nid += 1
            pos += step
        tt = bytearray(text)
        if tt and rng.random() < 0.4:
            tt[rng.randrange(len(tt))] = rng.choice(alphabet)
        if tt and rng.random() < 0.2:
            tt += bytes(rng.choice(alphabet) for _ in range(rng.randint(1, 3)))
        teacher, pos = [], 0
        while pos < len(tt):
            step = rng.randint(1, min(3, len(tt) - pos))
            teacher.append(bytes(tt[pos:pos + step]))
            pos += step
        _assert_match((text, ids, vocab, teacher, 20, 20, 20))
