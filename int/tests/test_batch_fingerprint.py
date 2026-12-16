"""Contract tests for the cross-process batch digest.

`batch_fingerprint` is what stops a pod run from silently training each host on
different data, so its two properties have to hold exactly: identical batches
must agree ACROSS PROCESSES (hence: no per-process salt), and any difference at
all must be visible (hence: no sampling).
"""
import subprocess
import sys

import numpy as np
import pytest

from int.sharding import batch_fingerprint


def make_batch(seed=0):
    rng = np.random.RandomState(seed)
    return {
        "pool_bytes": rng.randint(0, 255, (64, 1, 128)).astype(np.int32),
        "pool_segment_ids": rng.randint(0, 8, (64, 1, 128)).astype(np.int32),
        "pool_position_ids": rng.randint(0, 8, (64, 1, 128)).astype(np.int32),
        "pool_tokenizer_ids": np.arange(64, dtype=np.int32),
        "gold_slot": rng.randint(0, 999, (32, 64)).astype(np.int32),
        "gold_valid": rng.rand(32, 64) > 0.3,
        "text_len": rng.randint(1, 500, 32).astype(np.int32),
        # Derived field: present in a real batch, deliberately NOT hashed.
        "edge_slot": rng.randint(0, 999, 10000).astype(np.int32),
    }


def test_identical_batches_agree():
    assert batch_fingerprint(make_batch()) == batch_fingerprint(make_batch())


def test_different_batches_differ():
    assert batch_fingerprint(make_batch(0)) != batch_fingerprint(make_batch(1))


@pytest.mark.parametrize("field", [
    "pool_bytes", "pool_segment_ids", "pool_position_ids", "pool_tokenizer_ids",
    "gold_slot", "gold_valid", "text_len",
])
def test_single_element_change_is_detected(field):
    """A strided sample would miss this; the digest must not."""
    a = make_batch()
    b = make_batch()
    flat = b[field].reshape(-1)
    idx = len(flat) // 3 + 1          # not a round number: no stride would hit it
    flat[idx] = ~flat[idx] if flat.dtype == bool else flat[idx] + 1
    assert batch_fingerprint(a) != batch_fingerprint(b)


def test_dtype_change_is_detected():
    a = make_batch()
    b = make_batch()
    b["text_len"] = b["text_len"].astype(np.int64)
    assert batch_fingerprint(a) != batch_fingerprint(b)


def test_shape_change_is_detected():
    a = make_batch()
    b = make_batch()
    b["gold_slot"] = b["gold_slot"].reshape(64, 32)
    assert batch_fingerprint(a) != batch_fingerprint(b)


def test_stable_across_pythonhashseed():
    """The digest is compared BETWEEN processes, so it must not depend on
    PYTHONHASHSEED — str hashing does, which would make every host disagree."""
    script = (
        "import numpy as np;"
        "from int.tests.test_batch_fingerprint import make_batch;"
        "from int.sharding import batch_fingerprint;"
        "print(int(batch_fingerprint(make_batch())))"
    )
    seen = set()
    for seed in ("0", "1", "12345"):
        out = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, check=True,
            env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin",
                 "JAX_PLATFORMS": "cpu", "HOME": "/tmp"},
        )
        seen.add(out.stdout.strip().splitlines()[-1])
    assert len(seen) == 1, f"digest varies with PYTHONHASHSEED: {seen}"
