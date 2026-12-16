"""The tok-function region build must round-trip to the tokenizer's own segmentation.

`prepare_tokfun_zarr.build_region` discovers candidates and chain-packs them in Rust;
`int/tokfun_loader.reconstruct_example` reads them back. The contract that matters is
end to end: a stored text IS the concatenation of its gold candidates' bytes, and that
segmentation must be exactly what the tokenizer produces (truncated by the documented
D / band-L rule). Checking it this way tests correctness against the tokenizer rather
than sameness against a second implementation, and it still catches a permuted packing
order -- gold slot ids index the pool positionally, so any reordering changes the bytes
that come back.

Needs the tokenizers dataset (HF cache), so it skips when that is unavailable.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from int import utils
from int.tokfun_loader import reconstruct_example, row_permutation

import prepare_tokfun_zarr as P

DATASET = "benjamin/tokenizers_top1000_dedup_v2"
C, L = 128, 128

TEXTS = [
    "Hello world, this is a test of the tokenizer trie.",
    "Die Vögel fliegen über den Fluss — mit Ümlauten und einem Bindestrich.",
    "日本語のテキストもトークナイズされます。",
    "मैं हिन्दी में लिख रहा हूँ और यह एक लंबा वाक्य है।",
    "a",
    "   leading and trailing whitespace   ",
    "digits 0123456789 and symbols !@#$%^&*()_+{}|:<>?",
    "Ελληνικά κείμενα με τόνους και διαλυτικά.",
]


@pytest.fixture(scope="module")
def resources():
    try:
        return P.TokenizerResources(DATASET, 8, "train")
    except Exception as exc:  # dataset not cached on this machine
        pytest.skip(f"tokenizers dataset unavailable: {exc}")


def expected_spans(res, text, gold_d):
    """The tokenizer's own spans, cut by the prep's documented gold rule: stop at the
    first token with band < 1 or > L, and cap at D tokens."""
    encoded = res["tokenizer"].encode(text, add_special_tokens=False).ids
    normalized = res["normalizer"].apply(text)
    encoded = utils.expand_unk_to_single_bytes(
        encoded, normalized, res["byte_vocab"], res["single_byte_to_id"]
    )
    if encoded is None:
        return None, normalized
    spans = utils.compute_token_spans(normalized, encoded, res["byte_vocab"])
    if spans is None:
        return None, normalized
    kept = []
    for s, e in spans:
        if len(kept) >= gold_d or not 1 <= e - s <= L:
            break
        kept.append((s, e))
    return (kept or None), normalized


@pytest.mark.parametrize("row", [0, 1, 4])
@pytest.mark.parametrize("gold_d", [16, 128])
def test_region_round_trips_to_tokenizer_segmentation(resources, row, gold_d):
    res = resources.get(resources.dataset_ids[row])
    members = list(enumerate(TEXTS))
    cfg = P.Config(cand_row_bytes=C, gold_len=gold_d, band_size=L,
                   cand_rows=512, texts_per_example=len(TEXTS))

    payload = P.build_region(res, members, cfg)
    arrays, _ = P.assemble_example([(resources.dataset_ids[row], payload)], cfg)
    ex = {**arrays, "n_texts": arrays["n_texts"], "n_tokenizers": arrays["n_tokenizers"]}
    got = reconstruct_example(ex, L)
    # reconstruct_example scatters the rows (language-block -> shard balance), so
    # text i comes back at row inv[i], not row i. (`row` here is the TOKENIZER.)
    _, inv = row_permutation(arrays["gold_paths"].shape[0])

    checked = 0
    for text_idx, text in members:
        kept, normalized = expected_spans(res, text, gold_d)
        if kept is None:
            continue
        dst = inv[text_idx]
        valid = got["gold_valid"][dst]
        ends = got["gold_ends"][dst][valid]
        # Same number of gold tokens, same byte boundaries, same total length.
        np.testing.assert_array_equal(ends, np.array([e for _, e in kept], dtype=ends.dtype))
        assert int(got["text_len"][dst]) == kept[-1][1]
        # Every gold slot resolves into the pool (gold ⊆ candidates, the CRF invariant).
        slots = got["gold_slot"][dst][valid]
        assert (slots >= 0).all()
        # ...and the BYTES behind those slots spell the normalized text. Lengths alone
        # would pass on a pool whose bytes were scrambled, so read them out the way
        # the loader does: gold_slot is the flat index of each candidate's LAST byte.
        pool = got["pool_bytes"][:, 0, :].reshape(-1).astype(np.uint8)
        lengths = np.diff(np.concatenate(([0], ends)))
        rebuilt = b"".join(
            pool[s - n + 1 : s + 1].tobytes() for s, n in zip(slots, lengths)
        )
        assert rebuilt == normalized[: kept[-1][1]], f"text {text_idx} bytes differ"
        checked += 1
    assert checked >= len(TEXTS) - 1, f"only {checked} texts exercised"


def test_flat_trie_is_far_smaller_than_python(resources):
    """The point of the Rust trie: the dict-of-dicts one was the RAM ceiling."""
    res = resources.get(resources.dataset_ids[0])
    flat = res["trie"].nbytes()
    n_nodes, stack = 1, [utils.Trie.from_tokenizer(res["tokenizer"])[0].root]
    while stack:
        node = stack.pop()
        n_nodes += len(node.children)
        stack.extend(node.children.values())
    # ~20 B/node: 13 for the CSR trie plus the id->bytes blob compute_token_spans tiles
    # against. The dict-of-dicts equivalent measured 76-182 MB per tokenizer (>250 B/node).
    assert flat < n_nodes * 25, f"{flat} bytes for {n_nodes} nodes"
