"""FIM training: the rearrangement keeps every character, puts the middle last,
and the markers are kept out of CE and reward in both arms."""

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from train_rl import assemble_segments, exclude_unscored, unscored_special_ids  # noqa: E402
from zett.fim import FIM_CUT, FimMarkers, fim_arrange, fim_transform, split_at_fim_cut  # noqa: E402
from zett.rl_config import RLConfig, resolve_segments, validate_fim  # noqa: E402

M = FimMarkers("<P>", "<S>", "<M>")


def test_layouts():
    assert fim_arrange("ab", "cd", "ef", "psm", M) == "<P>ab<S>ef<M>cd"
    assert fim_arrange("ab", "cd", "ef", "spm", M) == "<S>ef<P>ab<M>cd"
    assert fim_arrange("ab", "cd", "ef", "spm_nomid", M) == "<S>ef<P>abcd"


@pytest.mark.parametrize("fmt", ["psm", "spm", "spm_nomid"])
def test_transform_is_a_rearrangement(fmt):
    rng = np.random.RandomState(0)
    text = "def f(x):\n    return x  # é ü\n" * 3
    for _ in range(50):
        out = fim_transform(text, rng, 1.0, (fmt,), M)
        stripped = out
        for m in M:
            assert out.count(m) == (0 if fmt == "spm_nomid" and m == M.middle else 1)
            stripped = stripped.replace(m, "")
        assert sorted(stripped) == sorted(text)


def test_rate_and_stray_markers():
    rng = np.random.RandomState(0)
    assert fim_transform("a<P>b", rng, 0.0, ("psm",), M) == "ab"
    n = sum(fim_transform("abc", rng, 0.5, ("psm",), M) != "abc" for _ in range(2000))
    assert 900 < n < 1100


def test_validation():
    ok = dict(fim_rate=0.5, fim_formats=("psm",), fim_tokens=M, int_special_tokens=("<eos>", *M))
    validate_fim(RLConfig(**ok))
    with pytest.raises(ValueError, match="not int_special_tokens"):
        validate_fim(RLConfig(**{**ok, "int_special_tokens": ("<eos>",)}))
    for formats in (("pms",), ()):
        with pytest.raises(ValueError, match="subset"):
            validate_fim(RLConfig(**{**ok, "fim_formats": formats}))
    # the fixed arm resolves the markers from its own tokenizer instead
    validate_fim(RLConfig(**{**ok, "int_special_tokens": (), "rl_fixed_tokenizer": "x"}))


def test_split_middle():
    text = "def f(x):\n    return x" + FIM_CUT + "\n"
    a, b = np.random.RandomState(0), np.random.RandomState(0)
    for _ in range(50):
        joint = fim_transform(text, a, 0.5, ("spm_nomid",), M)
        split = fim_transform(text, b, 0.5, ("spm_nomid",), M, split_middle=True)
        head, tail = split_at_fim_cut(split)
        # same draws as the joint run; the cut sits right after the prefix
        assert head + tail == joint and FIM_CUT not in head + tail
        assert (M.prefix in head) == (FIM_CUT in split)
        if FIM_CUT not in split:
            assert tail == ""
    ok = dict(fim_rate=0.5, fim_formats=("spm_nomid",), fim_tokens=M,
              int_special_tokens=("<eos>", *M), fim_split_middle=True,
              int_tokenizer_maxlen=4096, rl_segment_keep=("whole", "whole"),
              rl_segment_byte_cap=(-1, -1), rl_segment_priority=(0, 1),
              rl_segment_head_frac=(0.5, 0.5), rl_reward_segments=(0, 1),
              rl_ce_segments=(0, 1))
    validate_fim(RLConfig(**ok))
    assert len(resolve_segments(RLConfig(**ok))) == 2
    with pytest.raises(ValueError, match="spm_nomid"):
        validate_fim(RLConfig(**{**ok, "fim_formats": ("psm",)}))
    with pytest.raises(ValueError, match="2 segments"):
        resolve_segments(RLConfig(**{**ok, "rl_segment_keep": ("whole",)}))


def test_markers_are_unscored():
    cfg = RLConfig(fim_rate=0.5, fim_tokens=M, int_special_tokens=("<eos>", *M))
    ids = unscored_special_ids(cfg)
    assert ids.tolist() == [1, 2, 3]
    assert unscored_special_ids(RLConfig()) is None

    class Tok:
        def token_to_id(self, s):
            return {"<P>": 14, "<S>": 16, "<M>": 15}[s]

    assert unscored_special_ids(cfg, Tok()).tolist() == [14, 16, 15]

    segs = resolve_segments(RLConfig(int_tokenizer_maxlen=4096))
    row = [2, 10, 11, 1, 12, 3, 13, 0]  # <S> suf <P> pre <M> mid <eos>
    lengths = np.full(20, 1, np.uint32)
    merged, _ = assemble_segments(
        [{
            "input_ids": np.asarray([row], np.int32),
            "attention_mask": np.ones((1, len(row)), bool),
            "byte_start": np.zeros(1, np.int64),
            "surface_lengths": lengths,
            "surface_form_matrix": np.zeros((20, 4), np.uint8),
            "int_embed": np.zeros(3, np.float32),
        }],
        segs, block_size=10, unscored_ids=ids,
    )
    keep = [t not in (1, 2, 3) for t in row] + [False, False]
    assert merged["ce_keep_mask"][0].tolist() == keep
    # the reward keeps them until after the coverage intersection (contiguous runs)
    assert merged["reward_keep_mask"][0].tolist() == [True] * len(row) + [False, False]
    exclude_unscored([merged])
    assert merged["reward_keep_mask"][0].tolist() == keep
    assert "unscored_mask" not in merged

