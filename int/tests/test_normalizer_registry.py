"""The global normalizer registry lives in the dataset's `normalizers` config.

Ids are fixed at upload time by `assign_normalizer_ids` and must be append-only:
a checkpoint's normalizer head is indexed by them, so growing the tokenizer set
may only append ids, never renumber existing ones.
"""

import json

import pytest

from int import normalization, utils


class _FakeSplit:
    """Minimal stand-in for a datasets.Dataset (iterable of row dicts)."""

    def __init__(self, rows):
        self._rows = rows

    def select_columns(self, columns):
        return _FakeSplit([{c: r.get(c) for c in columns} for r in self._rows])

    def __iter__(self):
        return iter(self._rows)


def _tok_row(tokenizer_id, fingerprint, normalizer=None, added_tokens="[]"):
    """`normalizer` is a component JSON string (None = the tokenizer has none)."""
    return {
        "tokenizer_id": tokenizer_id,
        "tokenizer_name": f"tok{tokenizer_id}",
        "normalizer_fingerprint": fingerprint,
        "normalizer": normalizer,
        "pre_tokenizer": None,
        "decoder": None,
        "added_tokens": added_tokens,
    }


@pytest.fixture
def fake_dataset(monkeypatch):
    """Keyed by config name (`None` is the default config); the value is either
    a row list (the train split) or a {split: rows} mapping."""
    configs: dict[str | None, list | dict] = {}

    def fake_get_dataset(name, split="train", config=None):
        if config not in configs:
            raise ValueError(f"BuilderConfig {config!r} not found")
        rows = configs[config]
        if isinstance(rows, dict):
            if split not in rows:
                raise ValueError(f"Unknown split {split!r}")
            rows = rows[split]
        elif split != "train":
            raise ValueError(f"Unknown split {split!r}")
        return _FakeSplit(rows)

    monkeypatch.setattr(utils, "get_dataset", fake_get_dataset)
    monkeypatch.setattr(normalization, "get_dataset", fake_get_dataset)
    return configs


# --- id assignment (upload time) -------------------------------------------


def test_ids_follow_first_appearance():
    rows = utils.assign_normalizer_ids([
        _tok_row(0, "fp_a"), _tok_row(1, "fp_c"), _tok_row(2, "fp_a"), _tok_row(3, "fp_b"),
    ])
    assert [r["normalizer_id"] for r in rows] == [0, 1, 2]
    assert [r["normalizer_fingerprint"] for r in rows] == ["fp_a", "fp_c", "fp_b"]
    # The representative is the first tokenizer carrying that fingerprint.
    assert [r["representative_tokenizer_id"] for r in rows] == [0, 1, 3]


def test_growing_the_tokenizer_set_only_appends():
    base = [_tok_row(0, "fp_a"), _tok_row(1, "fp_b")]
    before = utils.assign_normalizer_ids(base)
    after = utils.assign_normalizer_ids(base + [_tok_row(2, "fp_new"), _tok_row(3, "fp_a")])

    assert after[: len(before)] == before
    assert after[-1]["normalizer_fingerprint"] == "fp_new"
    assert after[-1]["normalizer_id"] == len(before)


def test_added_tokens_are_kept_verbatim():
    # Dropping any added token changes the normalized bytes, so the list must
    # survive assignment untouched (see test_normalization_roundtrip.py).
    added = json.dumps([{"id": 7, "content": "<x>", "normalized": True}])
    rows = utils.assign_normalizer_ids([_tok_row(0, "fp_a", added_tokens=added)])
    assert rows[0]["added_tokens"] == added


def test_null_fingerprint_is_rejected():
    with pytest.raises(ValueError, match="normalizer_fingerprint"):
        utils.assign_normalizer_ids([_tok_row(0, None)])


# --- registry loading (build time) -----------------------------------------


def test_load_registry_from_config(fake_dataset):
    fake_dataset[utils.NORMALIZER_CONFIG] = utils.assign_normalizer_ids([
        _tok_row(0, "fp_a", normalizer="first"), _tok_row(1, "fp_b", normalizer="second"),
    ])
    reg = utils.load_normalizer_registry("fake")

    assert reg.num_normalizers == 2
    assert reg.fingerprint_to_id == {"fp_a": 0, "fp_b": 1}
    assert reg.entries[0]["normalizer_json"] == "first"
    assert reg.entries[1]["normalizer_json"] == "second"


def test_load_registry_is_order_independent(fake_dataset):
    rows = utils.assign_normalizer_ids([_tok_row(0, "fp_a"), _tok_row(1, "fp_b")])
    fake_dataset[utils.NORMALIZER_CONFIG] = list(reversed(rows))
    reg = utils.load_normalizer_registry("fake")
    assert reg.fingerprint_to_id == {"fp_a": 0, "fp_b": 1}


def test_missing_config_names_the_fix(fake_dataset):
    fake_dataset[None] = [_tok_row(0, "fp_a")]  # default config only
    with pytest.raises(ValueError, match="upload_top_tokenizers"):
        utils.load_normalizer_registry("fake")


def test_non_dense_ids_are_rejected(fake_dataset):
    rows = utils.assign_normalizer_ids([_tok_row(0, "fp_a"), _tok_row(1, "fp_b")])
    rows[1]["normalizer_id"] = 5
    fake_dataset[utils.NORMALIZER_CONFIG] = rows
    with pytest.raises(ValueError, match="dense"):
        utils.load_normalizer_registry("fake")


def test_duplicate_fingerprints_are_rejected(fake_dataset):
    rows = utils.assign_normalizer_ids([_tok_row(0, "fp_a"), _tok_row(1, "fp_b")])
    rows[1]["normalizer_fingerprint"] = "fp_a"
    fake_dataset[utils.NORMALIZER_CONFIG] = rows
    with pytest.raises(ValueError, match="duplicate"):
        utils.load_normalizer_registry("fake")


# --- the loaded id space (train + eval time) --------------------------------


def _registry_of(fake_dataset, rows, splits=None):
    """Point a fake dataset at `rows` (default config) plus its own registry."""
    fake_dataset[None] = splits if splits is not None else rows
    fake_dataset[utils.NORMALIZER_CONFIG] = utils.assign_normalizer_ids(rows)


def test_loaded_ids_come_from_the_registry(fake_dataset):
    _registry_of(fake_dataset, [
        _tok_row(0, "fp_a"), _tok_row(1, "fp_b"), _tok_row(2, "fp_a"),
    ])
    loaded = normalization.load_normalizers("fake")

    assert len(loaded.by_normalizer_id) == 2
    # Grouping is by fingerprint, so the two fp_a tokenizers share an id.
    assert loaded.per_tokenizer_normalizer_id == {0: 0, 1: 1, 2: 0}


def test_loaded_ids_span_both_splits(fake_dataset):
    """Eval-split ids continue above the train split and index the SAME space."""
    train = [_tok_row(0, "fp_a"), _tok_row(1, "fp_b")]
    test = [_tok_row(1000, "fp_b")]
    _registry_of(fake_dataset, train + test, splits={"train": train, "test": test})
    loaded = normalization.load_normalizers("fake")

    assert loaded.per_tokenizer_normalizer_id == {0: 0, 1: 1, 1000: 1}


def test_a_split_the_dataset_lacks_is_skipped(fake_dataset):
    _registry_of(fake_dataset, [_tok_row(0, "fp_a")], splits={"train": [_tok_row(0, "fp_a")]})
    assert normalization.load_normalizers("fake").per_tokenizer_normalizer_id == {0: 0}


def test_a_tokenizer_outside_the_registry_is_rejected(fake_dataset):
    # A registry from a different upload: fingerprints only compare within one.
    fake_dataset[None] = [_tok_row(0, "fp_a"), _tok_row(1, "fp_elsewhere")]
    fake_dataset[utils.NORMALIZER_CONFIG] = utils.assign_normalizer_ids([_tok_row(0, "fp_a")])
    with pytest.raises(ValueError, match="absent from"):
        normalization.load_normalizers("fake")
