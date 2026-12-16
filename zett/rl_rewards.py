"""Paired-coverage masking and segmentation distances between two tokenizations of the same texts."""

from __future__ import annotations

import numpy as np


def intersect_scored_coverage(
    reward_masks: tuple[np.ndarray, np.ndarray],
    segment_ids: tuple[np.ndarray, np.ndarray],
    run_ids: tuple[np.ndarray, np.ndarray],
    end_bytes: tuple[np.ndarray, np.ndarray],
    token_byte_lengths: tuple[np.ndarray, np.ndarray],
    reward_segment_ids: list[int],
) -> tuple[list[np.ndarray], dict]:
    """Cut each reward run at the outermost token boundaries both branches share.

    A run (the prefix- or suffix-anchored token block of one segment) covers a
    branch-dependent byte range; keeping only tokens between the first and last
    shared boundary makes the scored bytes of both branches identical. A run
    with fewer than two shared boundaries is dropped from both.
    All arrays are [K, B, S], paired as (policy, base). Returns (new masks, drop stats).
    """
    masks = [np.array(m, dtype=bool) for m in reward_masks]
    ends = [np.asarray(e, np.int64) for e in end_bytes]
    starts = [
        e - np.asarray(l, np.int64) for e, l in zip(ends, token_byte_lengths)
    ]
    offered = kept = 0
    K, B, _ = masks[0].shape
    for k in range(K):
        for b in range(B):
            for seg in reward_segment_ids:
                for run in (0, 1):
                    pos = [
                        masks[i][k, b]
                        & (np.asarray(segment_ids[i][k, b]) == seg)
                        & (np.asarray(run_ids[i][k, b]) == run)
                        for i in range(2)
                    ]
                    n = [int(p.sum()) for p in pos]
                    offered += sum(n)
                    bounds = []
                    for i in range(2):
                        s, e = starts[i][k, b][pos[i]], ends[i][k, b][pos[i]]
                        if not np.array_equal(s[1:], e[:-1]):
                            raise ValueError(
                                f"reward run (segment {seg}, run {run}) is not "
                                "byte-contiguous; coverage intersection needs "
                                "contiguous runs"
                            )
                        bounds.append(np.concatenate([s[:1], e]))
                    shared = np.intersect1d(bounds[0], bounds[1])
                    if shared.size < 2:
                        for i in range(2):
                            masks[i][k, b][pos[i]] = False
                        continue
                    lo, hi = int(shared[0]), int(shared[-1])
                    for i in range(2):
                        inside = (starts[i][k, b] >= lo) & (ends[i][k, b] <= hi)
                        masks[i][k, b][pos[i] & ~inside] = False
                        kept += int((pos[i] & inside).sum())
    stats = {
        "offered": offered,
        "kept": kept,
        "dropped_fraction": (offered - kept) / max(offered, 1),
    }
    return masks, stats


def segmentation_diff(
    reward_masks: tuple[np.ndarray, np.ndarray],
    segment_ids: tuple[np.ndarray, np.ndarray],
    run_ids: tuple[np.ndarray, np.ndarray],
    end_bytes: tuple[np.ndarray, np.ndarray],
    token_byte_lengths: tuple[np.ndarray, np.ndarray],
    reward_segment_ids: list[int],
) -> dict[str, np.ndarray]:
    """Per-lane boundary counts of the policy vs the base segmentation, each [K].

    Run after ``intersect_scored_coverage``, so each kept run tiles the same
    bytes in both branches. Returns ``added`` (interior token ends only the
    policy has), ``removed`` (only the base has) and ``bytes`` (bytes compared).
    """
    masks = [np.asarray(m, dtype=bool) for m in reward_masks]
    ends = [np.asarray(e, np.int64) for e in end_bytes]
    starts = [e - np.asarray(l, np.int64) for e, l in zip(ends, token_byte_lengths)]
    K, B, _ = masks[0].shape
    out = {key: np.zeros(K, np.int64) for key in ("added", "removed", "bytes")}
    for k in range(K):
        for b in range(B):
            for seg in reward_segment_ids:
                for run in (0, 1):
                    pos = [
                        masks[i][k, b]
                        & (np.asarray(segment_ids[i][k, b]) == seg)
                        & (np.asarray(run_ids[i][k, b]) == run)
                        for i in range(2)
                    ]
                    if not (pos[0].any() and pos[1].any()):
                        continue
                    lo = int(starts[0][k, b][pos[0]].min())
                    hi = int(ends[0][k, b][pos[0]].max())
                    if (int(starts[1][k, b][pos[1]].min()), int(ends[1][k, b][pos[1]].max())) != (lo, hi):
                        raise ValueError(
                            "segmentation_diff needs runs covering identical "
                            "bytes; run intersect_scored_coverage first"
                        )
                    policy, base = (set(ends[i][k, b][pos[i]].tolist()) - {hi} for i in range(2))
                    out["added"][k] += len(policy - base)
                    out["removed"][k] += len(base - policy)
                    out["bytes"][k] += hi - lo
    return out


def hamming_distance(diff: dict[str, np.ndarray]) -> np.ndarray:
    """Per-lane fraction of bytes whose boundary status differs from the base, [K] (0 if nothing scored)."""
    added, removed = diff["added"].astype(np.float64), diff["removed"].astype(np.float64)
    return np.divide(added + removed, diff["bytes"], out=np.zeros(len(added)), where=diff["bytes"] > 0)
