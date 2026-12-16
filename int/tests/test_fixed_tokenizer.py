"""The fixed-tokenizer arm's batch source (zett/fixed_tokenizer.py).

This arm exists to be compared against the INT arm, so what matters is not that
it tokenizes -- it is that its byte accounting is the same accounting. Every
check here is a parity contract: covered bytes equal the normalized text's
bytes, the byte window and the token budget cut where the INT arm's cut, and
byte_start keeps positions addressed in the original text after a tail cut. If
these drift, tokens-per-byte and bits-per-byte stop being comparable across the
two arms and the whole comparison is silently wrong.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from train_rl import assemble_segments, split_texts_at_markers  # noqa: E402
from zett.fixed_tokenizer import FixedTokenizerSource  # noqa: E402
from zett.rl_config import RLConfig, resolve_segments  # noqa: E402


def identity_normalizer(text: str) -> bytes:
    return text.encode("utf-8")


TEXTS = [
    "Der Hund ist im Garten und es regnet den ganzen Tag.",
    "Ein zweiter Satz mit Umlauten: Käse, Füße, Größe, schön.",
    "Kurz.",
]


@pytest.fixture(scope="module")
def tokenizer_path(tmp_path_factory):
    """A small byte-level BPE, so the test needs no prepared data on disk."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(TEXTS * 20, trainer=trainer)
    out = tmp_path_factory.mktemp("fixed_tok") / "tokenizer.json"
    tok.save(str(out))
    return out.parent


def make_source(tokenizer_path, *, vocab_slots=512, block_size=64):
    return FixedTokenizerSource(
        str(tokenizer_path),
        vocab_slots=vocab_slots,
        surface_maxlen_bytes=32,
        normalizer=identity_normalizer,
        block_size=block_size,
    )


def make_segments(**kwargs):
    base = dict(
        block_size=64,
        int_tokenizer_maxlen=4096,
        rl_segment_markers=(),
        rl_segment_keep=("whole",),
        rl_segment_byte_cap=(4096,),
        rl_segment_priority=(0,),
        rl_segment_head_frac=(0.5,),
        rl_reward_segments=(0,),
        rl_ce_segments=(0,),
    )
    base.update(kwargs)
    return resolve_segments(RLConfig(**base))


def encode(source, segments, texts, K=2):
    per_lane = [split_texts_at_markers(texts, ()) for _ in range(K)]
    embed = np.zeros((K, 4), dtype=np.float32)
    rows, metrics = source.encode_rows(per_lane, segments, int_embed=embed)
    return rows, metrics


def test_covered_bytes_equal_text_bytes(tokenizer_path):
    """Nothing truncated: every byte of every text is covered exactly once."""
    source = make_source(tokenizer_path)
    segments = make_segments()
    rows, metrics = encode(source, segments, TEXTS)
    merged, aux = assemble_segments(
        [rows[0][0]], segments, block_size=64
    )
    covered = aux["token_byte_lengths"].sum(axis=1)
    expected = np.array([len(t.encode("utf-8")) for t in TEXTS], dtype=np.float32)
    np.testing.assert_array_equal(covered, expected)
    assert metrics["capacity/byte_window/dropped_fraction"] == 0.0
    # Positions are addressed in the original text: the last token of each row
    # ends at the text's final byte.
    attended = merged["attention_mask"]
    last = attended.sum(axis=1) - 1
    ends = aux["end_byte"][np.arange(len(TEXTS)), last]
    np.testing.assert_array_equal(ends, expected.astype(np.int64))


def test_ids_stay_inside_the_vocab_axis(tokenizer_path):
    """Ids index the tokenizer's own block of the padded hypernet vocab axis."""
    source = make_source(tokenizer_path, vocab_slots=512)
    segments = make_segments()
    rows, _ = encode(source, segments, TEXTS)
    row = rows[0][0]
    used = row["input_ids"][row["attention_mask"]]
    assert used.size > 0
    assert used.max() < source.vocab_size
    # Slots past the tokenizer's vocabulary are empty, exactly as an
    # under-filled INT reconstruction leaves them.
    assert source.surface_lengths[source.vocab_size:].sum() == 0
    assert (source.surface_lengths[: source.vocab_size] > 0).all()


def test_head_window_drops_the_tail_bytes(tokenizer_path):
    """A byte cap below the text length cuts from the end and is reported."""
    source = make_source(tokenizer_path)
    cap = 20
    segments = make_segments(rl_segment_byte_cap=(cap,))
    rows, metrics = encode(source, segments, TEXTS)
    _, aux = assemble_segments([rows[0][0]], segments, block_size=64)
    covered = aux["token_byte_lengths"].sum(axis=1)
    raw = np.array([len(t.encode("utf-8")) for t in TEXTS])
    assert (covered <= np.minimum(raw, cap)).all()
    # Only the short text survives whole.
    assert covered[2] == raw[2]
    assert metrics["capacity/byte_window/dropped_fraction"] > 0.0


def test_tail_window_is_anchored_at_the_end(tokenizer_path):
    """keep='tail' keeps the LAST bytes, and end_byte still counts from 0."""
    source = make_source(tokenizer_path)
    cap = 20
    segments = make_segments(
        rl_segment_keep=("tail",), rl_segment_byte_cap=(cap,)
    )
    rows, _ = encode(source, segments, TEXTS)
    merged, aux = assemble_segments([rows[0][0]], segments, block_size=64)
    raw = np.array([len(t.encode("utf-8")) for t in TEXTS])
    attended = merged["attention_mask"]
    last = attended.sum(axis=1) - 1
    ends = aux["end_byte"][np.arange(len(TEXTS)), last]
    # The window ends where the text ends, whatever it had to skip to fit.
    np.testing.assert_array_equal(ends, raw)


def test_token_budget_truncates_from_the_window_side(tokenizer_path):
    """More tokens than block_size: the kept ones stay contiguous and in bounds."""
    source = make_source(tokenizer_path, block_size=4)
    segments = make_segments(block_size=4)
    rows, _ = encode(source, segments, TEXTS)
    merged, aux = assemble_segments([rows[0][0]], segments, block_size=4)
    assert merged["attention_mask"].sum(axis=1).max() == 4
    # Byte lengths still describe the tokens that were actually kept.
    covered = aux["token_byte_lengths"].sum(axis=1)
    assert (covered > 0).all()
    raw = np.array([len(t.encode("utf-8")) for t in TEXTS])
    assert (covered <= raw).all()


def test_tail_truncation_advances_byte_start(tokenizer_path):
    """Dropping tokens off the left moves the anchor, not the end position."""
    source = make_source(tokenizer_path, block_size=4)
    segments = make_segments(block_size=4, rl_segment_keep=("tail",))
    rows, _ = encode(source, segments, TEXTS)
    merged, aux = assemble_segments([rows[0][0]], segments, block_size=4)
    raw = np.array([len(t.encode("utf-8")) for t in TEXTS])
    attended = merged["attention_mask"]
    last = attended.sum(axis=1) - 1
    ends = aux["end_byte"][np.arange(len(TEXTS)), last]
    np.testing.assert_array_equal(ends, raw)


def test_all_lanes_are_the_same_tokenizer(tokenizer_path):
    """K lanes differ only in their conditioning latent, never in the vocab."""
    source = make_source(tokenizer_path)
    segments = make_segments()
    per_lane = [split_texts_at_markers(TEXTS, ()) for _ in range(2)]
    embed = np.stack([np.zeros(4, np.float32), np.ones(4, np.float32)])
    rows, _ = source.encode_rows(per_lane, segments, int_embed=embed)
    a, b = rows[0]
    np.testing.assert_array_equal(a["input_ids"], b["input_ids"])
    np.testing.assert_array_equal(a["surface_lengths"], b["surface_lengths"])
    np.testing.assert_array_equal(a["int_embed"], np.zeros(4, np.float32))
    np.testing.assert_array_equal(b["int_embed"], np.ones(4, np.float32))


def test_vocab_larger_than_the_axis_raises(tokenizer_path):
    with pytest.raises(ValueError, match="hypernet vocab axis"):
        make_source(tokenizer_path, vocab_slots=16)


def test_overlong_surface_raises(tokenizer_path):
    """Surfaces past the cap would silently under-count bytes."""
    with pytest.raises(ValueError, match="surface_maxlen_bytes"):
        FixedTokenizerSource(
            str(tokenizer_path),
            vocab_slots=512,
            surface_maxlen_bytes=2,
            normalizer=identity_normalizer,
            block_size=64,
        )


def test_duplicate_byte_surfaces_keep_only_the_emitted_id():
    """Gemma holds '2' and '<0x32>' (same bytes). Two live slots with one
    surface = two identical classifier rows = ln 2 lost on every such target;
    the loser must be blanked (-> invalid slot) and the winner is the id the
    tokenizer emits."""
    from zett.fixed_tokenizer import vocab_byte_surfaces

    try:
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")
    except Exception as e:  # not cached / offline
        pytest.skip(f"gemma tokenizer unavailable: {e}")
    tok = hf.backend_tokenizer
    surfaces = vocab_byte_surfaces(tok, tok.get_vocab_size())
    live = [b for b in surfaces if b]
    assert len(live) == len(set(live))
    for text in ("2", "\n", ":", " ", "A"):
        (tid,) = tok.encode(text, add_special_tokens=False).ids
        assert surfaces[tid] == text.encode()
    assert surfaces[tok.token_to_id("<0x32>")] == b""
    assert surfaces[tok.token_to_id("<0x90>")] == b"\x90"  # no regular twin: kept
