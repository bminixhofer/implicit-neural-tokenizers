import numpy as np

from zett.rl_rewards import hamming_distance, segmentation_diff


def test_hamming_distance_on_nested_segmentations():
    # base 2+2+2+2; lane 0 fragments to bytes (2x tokens), lane 1 merges to 4+4 (0.5x).
    def lane(lengths):
        lengths = np.array(lengths + [0] * (8 - len(lengths)))
        return np.cumsum(lengths), lengths, lengths > 0
    policy = [lane([1] * 8), lane([4, 4])]
    base = [lane([2, 2, 2, 2])] * 2
    pair = lambda field: tuple(np.stack([l[field] for l in br])[:, None] for br in (policy, base))
    masks = pair(2)
    zeros = tuple(np.zeros_like(m, dtype=np.int64) for m in masks)
    diff = segmentation_diff(masks, zeros, zeros, pair(0), pair(1), [0])
    np.testing.assert_array_equal(diff["added"], [4, 0])
    np.testing.assert_array_equal(diff["removed"], [0, 2])
    np.testing.assert_allclose(hamming_distance(diff), [0.5, 0.25])
