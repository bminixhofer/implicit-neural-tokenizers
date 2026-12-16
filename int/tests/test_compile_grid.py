"""n_compile_grid: the assembled batch is cut to the smallest grid length that
holds its longest row; only trailing padding goes."""

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from train_rl import trim_to_compile_grid  # noqa: E402
from zett.rl_config import RLConfig, validate_compile_grid  # noqa: E402


def test_compile_grid_trims_only_padding():
    def lane(used):
        attn = np.zeros((2, 512), bool)
        attn[0, :used] = True
        return {"attention_mask": attn, "input_ids": np.arange(1024).reshape(2, 512),
                "int_embed": np.zeros(512, np.float32)}

    decoded, auxes = [lane(100), lane(300)], [{"end_byte": np.ones((2, 512))}] * 2
    assert trim_to_compile_grid(decoded, auxes, 512, 1) == 512
    assert trim_to_compile_grid(decoded, auxes, 512, 4) == 384
    assert decoded[1]["input_ids"].shape == (2, 384) and auxes[0]["end_byte"].shape == (2, 384)
    assert decoded[1]["input_ids"][1, 0] == 512  # rows keep their contents
    assert decoded[0]["int_embed"].shape == (512,)  # not per-position: untouched
    validate_compile_grid(RLConfig(block_size=4096, n_compile_grid=8))
    with pytest.raises(ValueError, match="multiple of 128"):
        validate_compile_grid(RLConfig(block_size=4096, n_compile_grid=3))
