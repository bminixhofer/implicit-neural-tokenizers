"""Physically row-shuffle a zarr store in place (used by the text/words prep scripts).

All arrays are permuted together along axis 0, so readers can take contiguous blocks
as a random language mix. The store is loaded into RAM and rewritten at the same path.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np


def shuffle_store(path: str | Path, *, seed: int = 0, block_rows: int = 8192) -> int:
    """Row-shuffle every array of the zarr group at `path` in place; returns the row count."""
    import zarr

    path = Path(path)
    root = zarr.open_group(str(path), mode="r")
    names = list(root.array_keys())
    if not names:
        raise ValueError(f"{path} has no arrays to shuffle")

    n = int(root[names[0]].shape[0])
    specs: dict[str, dict] = {}
    data: dict[str, np.ndarray] = {}
    for nm in names:
        arr = root[nm]
        if int(arr.shape[0]) != n:
            raise ValueError(f"array '{nm}' has {arr.shape[0]} rows, expected {n}")
        specs[nm] = {
            "shape": arr.shape,
            "dtype": arr.dtype,
            "chunks": arr.chunks,
            "compressors": arr.compressors,
        }
        data[nm] = arr[:]
    attrs = dict(root.attrs)
    del root

    perm = np.random.default_rng(seed).permutation(n)

    shutil.rmtree(path)
    new_root = zarr.open_group(str(path), mode="w")
    for nm in names:
        s = specs[nm]
        out = new_root.create_array(
            nm, shape=s["shape"], dtype=s["dtype"],
            chunks=s["chunks"], compressors=s["compressors"],
        )
        src = data[nm]
        cr = int(s["chunks"][0])
        step = max(cr, (block_rows // cr) * cr)  # chunk-aligned writes
        for start in range(0, n, step):
            end = min(start + step, n)
            out[start:end] = src[perm[start:end]]
        del data[nm]
    attrs["physical_order"] = "shuffled"
    attrs["shuffle_seed"] = int(seed)
    new_root.attrs.update(attrs)
    return n
