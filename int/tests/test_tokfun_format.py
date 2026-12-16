"""Contract for the tokfun.zarr v3 layout (chain-packed pool + seg_bits/end_bits).

Prep packs each tokenizer's candidates into nested-prefix chains ("tes" rides inside
"test") and marks chain starts and candidate ends with one bit each; the loader has to
recover the slot ids, the candidate spans and each text's bytes from that alone, and
hand the pool to the trunk unchanged. These check the round trip on hand-built
examples, including the invariant the CRF depends on: gold ⊆ rebuilt edges.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from int.tokfun_loader import UNFILLED, block_plan, reconstruct_example
from prepare_tokfun_zarr import _pack_region

C, L = 16, 8


def _example(regions, texts):
    """Lay `regions` (list of list-of-paths, one per tokenizer) into a chain-packed
    pool and place `texts` = [(tokenizer_index, [path indices...])]. Gold is given as
    indices into the region's paths; they become slot ids in PACKING order, which is
    what prep stores. Returns the per-example arrays."""
    packs = [_pack_region(paths, C) for paths in regions]
    n_rows = sum(pk["bytes"].shape[0] for pk in packs)
    N, M, D = n_rows, len(texts), max(len(g) for _, g in texts)
    ex = {
        "packed_bytes": np.zeros((N, C), np.uint8),
        "seg_bits": np.zeros((N, C // 8), np.uint8),
        "end_bits": np.zeros((N, C // 8), np.uint8),
        "row_used": np.zeros(N, np.uint16),
        "tok_offsets": np.full((M, 2), -1, np.int64),
        "tok_real_ids": np.full(M, -1, np.int32),
        "gold_paths": np.zeros((M, D), np.uint16),
        "gold_tok_index": np.full(M, UNFILLED, np.uint16),
        "n_texts": np.int32(len(texts)),
        "n_tokenizers": np.int32(len(regions)),
    }
    row = 0
    for br, pk in enumerate(packs):
        rows = pk["bytes"].shape[0]
        ex["packed_bytes"][row : row + rows] = pk["bytes"]
        ex["seg_bits"][row : row + rows] = pk["seg_bits"]
        ex["end_bits"][row : row + rows] = pk["end_bits"]
        ex["row_used"][row : row + rows] = pk["used"]
        ex["tok_offsets"][br] = (row * C, row * C + pk["flat_end"])
        ex["tok_real_ids"][br] = 100 + br
        row += rows
    slot_of = [{j: slot for slot, j in enumerate(pk["order"], 1)} for pk in packs]
    for i, (br, gold) in enumerate(texts):
        ex["gold_paths"][i, : len(gold)] = [slot_of[br][j] for j in gold]
        ex["gold_tok_index"][i] = br
    return ex


def _slot_of_bytes(out, path):
    """The flat pool slot a candidate is scored at: the position holding its last
    byte, with the preceding `len(path) - 1` bytes matching."""
    b = out["pool_bytes"][:, 0, :]
    pos = out["pool_position_ids"][:, 0, :]
    hits = []
    for r in range(b.shape[0]):
        for c in range(b.shape[1]):
            if int(pos[r, c]) + 1 != len(path):
                continue
            if list(b[r, c - len(path) + 1 : c + 1]) == list(path):
                hits.append(r * b.shape[1] + c)
    return hits


def test_slot_ids_and_positions_round_trip():
    # Second region deliberately spills to a second row (4x5 bytes > 16).
    regions = [
        [[97], [98, 99], [97, 98, 99]],
        [[65, 66, 67, 68, 69], [70, 71, 72, 73, 74], [75, 76, 77, 78, 79], [80, 81, 82, 83, 84]],
    ]
    ex = _example(regions, [(0, [2, 0]), (1, [1, 3])])
    out = reconstruct_example(ex, L)

    seg = out["pool_segment_ids"][:, 0, :]
    pos = out["pool_position_ids"][:, 0, :]
    for br, paths in enumerate(regions):
        for p in paths:
            # every candidate is readable at exactly one slot, on a row owned by
            # its tokenizer, and position id + 1 there IS its token length
            (slot,) = _slot_of_bytes(out, p)
            r, c = divmod(slot, C)
            assert int(out["pool_tokenizer_ids"][r]) == int(ex["tok_real_ids"][br])
            assert int(pos[r, c]) + 1 == len(p)
    # segments are numbered 1..k within each row, and pad is 0 in both maps
    for r in range(seg.shape[0]):
        ids = [v for v in dict.fromkeys(seg[r].tolist()) if v]
        assert ids == list(range(1, len(ids) + 1)), seg[r]
    assert (pos[seg == 0] == 0).all()


def test_gold_is_a_subset_of_the_rebuilt_edges():
    pytest.importorskip("rust_utils")
    regions = [[[97], [98], [97, 98], [98, 97], [97, 98, 97]]]
    ex = _example(regions, [(0, [2, 1]), (0, [0, 3]), (0, [4])])
    out = reconstruct_example(ex, L)

    edges = set(zip(out["row_of_edge"].tolist(), out["edge_eb"].tolist(),
                    out["edge_slot"].tolist()))
    for i in range(out["gold_slot"].shape[0]):
        for k in np.flatnonzero(out["gold_valid"][i]):
            end = int(out["gold_ends"][i, k])
            assert (i, end - 1, int(out["gold_slot"][i, k])) in edges, (i, k)


@pytest.mark.parametrize("num_workers", [1, 3, 16])
def test_worker_blocks_partition_the_dataset(num_workers):
    """The loader reads whole zarr chunks; the worker pool must still cover every
    example exactly once per pass, or workers silently duplicate/drop data."""
    sizes = [10000, 10000, 9997]
    block = 64
    mine = [block_plan(sizes, block, w, num_workers) for w in range(num_workers)]
    seen = [b for m in mine for b in m]
    expected = [(s, lo, min(lo + block, n))
                for s, n in enumerate(sizes) for lo in range(0, n, block)]
    assert sorted(seen) == sorted(expected)
    assert len(set(seen)) == len(seen)
    assert sum(hi - lo for _, lo, hi in seen) == sum(sizes)
