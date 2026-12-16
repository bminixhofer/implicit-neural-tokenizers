"""A normalizer registry entry must reproduce the tokenizer it came from.

The entry carries only (normalizer, pre_tokenizer, decoder, added_tokens) inside a
stub envelope. Added tokens are matched and extracted BEFORE normalization, so the
full list is part of the byte path — dropping the `normalized: true` ones silently
changes the normalized bytes.
"""

import json

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers

from int.normalization import TokenizerNormalizer, _tokenizer_from_entry


TEXT = "Hello <sep> 中文 café <pad> world"


@pytest.fixture
def tokenizer():
    tok = Tokenizer(models.WordPiece(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(
        lowercase=True, handle_chinese_chars=True, strip_accents=True, clean_text=True
    )
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    # `normalized=True` is the case the old filter dropped.
    tok.add_tokens([AddedToken("<sep>", normalized=True, special=False)])
    tok.add_tokens([AddedToken("<pad>", normalized=False, special=False)])
    return tok


def _entry(tokenizer, added_tokens_json):
    full = json.loads(tokenizer.to_str())
    return {
        "normalizer_json": json.dumps(full["normalizer"]),
        "pre_tokenizer_json": json.dumps(full["pre_tokenizer"]),
        "decoder_json": json.dumps(full["decoder"]),
        "added_tokens_json": added_tokens_json,
    }


def test_full_added_tokens_reproduce_the_tokenizer(tokenizer):
    full = json.loads(tokenizer.to_str())
    entry = _entry(tokenizer, json.dumps(full["added_tokens"]))

    assert (
        TokenizerNormalizer.from_entry(entry).apply(TEXT)
        == TokenizerNormalizer.from_tokenizer(tokenizer).apply(TEXT)
    )


def test_dropping_normalized_true_added_tokens_changes_the_bytes(tokenizer):
    """Pins the bug: the old `normalized: false`-only subset is not equivalent."""
    full = json.loads(tokenizer.to_str())
    kept = [t for t in full["added_tokens"] if not t.get("normalized", True)]
    assert kept, "fixture must retain at least one normalized=False token"

    filtered = TokenizerNormalizer.from_entry(_entry(tokenizer, json.dumps(kept)))
    assert filtered.apply(TEXT) != TokenizerNormalizer.from_tokenizer(tokenizer).apply(TEXT)


def test_entry_defaults_missing_id_and_special():
    """Entries written without ids/special must still deserialize."""
    entry = {
        "normalizer_json": json.dumps({"type": "Lowercase"}),
        "pre_tokenizer_json": None,
        "decoder_json": None,
        "added_tokens_json": json.dumps([{"content": "<x>", "normalized": False}]),
    }
    assert _tokenizer_from_entry(entry) is not None
    assert TokenizerNormalizer.from_entry(entry).apply("AB") == b"ab"
