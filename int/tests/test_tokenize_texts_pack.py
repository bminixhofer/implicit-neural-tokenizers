"""Test for num_texts_per_example concatenation (int.dataset._concat_examples)."""

from __future__ import annotations

import numpy as np

from int.dataset import _concat_examples


def test_concat_examples_newline_join_first_embedding():
    B, n, D = 2, 3, 5
    texts = [f"t{i}" for i in range(B * n)]
    emb = np.arange(B * n * D, dtype=np.float32).reshape(B * n, D)
    lang = np.arange(B * n, dtype=np.int16)[:, None]
    src = np.arange(B * n, dtype=np.int16)
    batch = {"text": texts, "embedding": emb, "lang_code": lang, "source_id": src}

    out = _concat_examples(batch, n)
    assert out["text"] == ["t0\nt1\nt2", "t3\nt4\nt5"]
    # first example of each group of n
    np.testing.assert_array_equal(out["embedding"], emb[[0, 3]])
    np.testing.assert_array_equal(out["lang_code"], lang[[0, 3]])
    np.testing.assert_array_equal(out["source_id"], src[[0, 3]])
    # n=1 is a no-op passthrough
    assert _concat_examples(batch, 1) is batch
