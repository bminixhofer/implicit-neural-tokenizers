"""Tokenizer normalization via the patched tokenizers `normalized_bytes`, so it
follows the tokenizer's own added-token / normalizer / pre-tokenizer / decoder path."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from int.checkpoint import is_hf_int_checkpoint, is_hf_int_dir, load_hf_int_config_dict, resolve_hf_int_file
from int.utils import (
    NORMALIZER_REGISTRY_SPLITS,
    get_dataset,
    load_normalizer_registry,
)


_ENVELOPE_FIELDS = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": None,
    "post_processor": None,
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": {}, "unk_token": "<unk>"},
}


def _tokenizer_from_entry(entry: dict) -> Tokenizer:
    fields = dict(_ENVELOPE_FIELDS)
    # Accept both dataset-registry keys (*_json) and HF normalizers.json.gz keys.
    norm_raw = entry.get("normalizer_json") if "normalizer_json" in entry else entry.get("normalizer")
    pre_raw = entry.get("pre_tokenizer_json") if "pre_tokenizer_json" in entry else entry.get("pre_tokenizer")
    dec_raw = entry.get("decoder_json") if "decoder_json" in entry else entry.get("decoder")
    added_raw = entry.get("added_tokens_json") if "added_tokens_json" in entry else entry.get("added_tokens")

    fields["normalizer"] = json.loads(norm_raw) if isinstance(norm_raw, str) and norm_raw else norm_raw
    fields["pre_tokenizer"] = json.loads(pre_raw) if isinstance(pre_raw, str) and pre_raw else pre_raw
    fields["decoder"] = json.loads(dec_raw) if isinstance(dec_raw, str) and dec_raw else dec_raw
    # All added tokens matter: they are extracted before normalization.
    if isinstance(added_raw, str):
        added_tokens = json.loads(added_raw) if added_raw else []
    else:
        added_tokens = list(added_raw or [])
    for i, token in enumerate(added_tokens):
        # The rust deserializer requires every field.
        token.setdefault("id", i)
        for name in ("special", "single_word", "lstrip", "rstrip"):
            token.setdefault(name, False)
        token.setdefault("normalized", True)
    fields["added_tokens"] = added_tokens
    return Tokenizer.from_str(json.dumps(fields))


class TokenizerNormalizer:
    """Returns normalized bytes matching the training-time tokenizer path."""

    def __init__(self, tokenizer: Tokenizer):
        if not hasattr(tokenizer, "normalized_bytes"):
            raise RuntimeError(
                "tokenizers.Tokenizer.normalized_bytes is required; "
                "install the patched bminixhofer/tokenizers fork (see README.md)."
            )
        self.tokenizer = tokenizer

    @classmethod
    def from_entry(cls, entry: dict) -> "TokenizerNormalizer":
        return cls(_tokenizer_from_entry(entry))

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "TokenizerNormalizer":
        return cls(tokenizer)

    def __call__(self, text: str) -> bytes:
        return self.apply(text)

    def apply(self, text: str) -> bytes:
        return self.tokenizer.normalized_bytes(text)


@dataclass
class LoadedNormalizers:
    """A tokenizers dataset's normalizer id space: `by_normalizer_id` is the
    normalizer head's output space, `per_tokenizer_normalizer_id` maps tokenizer
    ids into it (via the fingerprint)."""

    by_normalizer_id: list[TokenizerNormalizer]
    per_tokenizer_normalizer_id: dict[int, int]
    tokenizers_dataset: str


def load_normalizers_from_file(path: str | Path, *, source: str | None = None) -> LoadedNormalizers:
    """Load a normalizer table from a ``normalizers.json(.gz)`` file exported by ``export_hf_int.py``."""
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            entries = json.load(f)
    else:
        entries = json.loads(p.read_text(encoding="utf-8"))
    by_normalizer_id = [TokenizerNormalizer.from_entry(e) for e in entries]
    return LoadedNormalizers(
        by_normalizer_id=by_normalizer_id,
        per_tokenizer_normalizer_id={},
        tokenizers_dataset=source or str(p),
    )


def load_normalizers_from_hf_int(checkpoint: str | Path) -> LoadedNormalizers | None:
    """Load the bundled ``normalizers.json.gz`` from a local or Hub HF INT checkpoint."""
    raw_cfg = load_hf_int_config_dict(checkpoint)
    norm_file = raw_cfg.get("normalizers_file")
    if not norm_file:
        return None
    resolved = resolve_hf_int_file(checkpoint, norm_file, required=False)
    if resolved is None:
        return None
    return load_normalizers_from_file(resolved, source=str(checkpoint))


def load_normalizers_for_checkpoint(
    checkpoint: str | Path,
    *,
    tokenizers_dataset: str = "",
    fallback_dataset: str = "",
) -> LoadedNormalizers:
    """Resolve normalizers for an INT checkpoint: explicit ``tokenizers_dataset`` override,
    else the HF INT's bundled ``normalizers.json.gz`` if present, else ``fallback_dataset``."""
    if tokenizers_dataset:
        return load_normalizers(tokenizers_dataset)
    if is_hf_int_checkpoint(checkpoint):
        bundled = load_normalizers_from_hf_int(checkpoint)
        if bundled is not None:
            return bundled
    return load_normalizers(fallback_dataset)


def load_normalizers(tokenizers_dataset: str) -> LoadedNormalizers:
    """Read the normalizer id space (from a local ``normalizers.json(.gz)`` file,
    a local HF INT directory, or a Hugging Face tokenizers dataset's ``normalizers`` config)."""
    if "://" not in tokenizers_dataset:
        p = Path(tokenizers_dataset)
        if p.is_file():
            return load_normalizers_from_file(p)
        if is_hf_int_dir(p):
            bundled = load_normalizers_from_hf_int(p)
            if bundled is not None:
                return bundled

    registry = load_normalizer_registry(tokenizers_dataset)
    by_normalizer_id = [TokenizerNormalizer.from_entry(e) for e in registry.entries]

    per_tokenizer_normalizer_id: dict[int, int] = {}
    for split in NORMALIZER_REGISTRY_SPLITS:
        try:
            ds = get_dataset(tokenizers_dataset, split)
        except ValueError:
            continue  # a dataset need not carry every split
        for row in ds.select_columns(["tokenizer_id", "normalizer_fingerprint"]):
            tid, fingerprint = row["tokenizer_id"], row["normalizer_fingerprint"]
            normalizer_id = registry.fingerprint_to_id.get(fingerprint)
            if normalizer_id is None:
                raise ValueError(
                    f"{tokenizers_dataset}[{split}] tokenizer_id={tid} has a "
                    "normalizer_fingerprint absent from the dataset's own "
                    "`normalizers` config; re-run upload_top_tokenizers.py."
                )
            per_tokenizer_normalizer_id[int(tid)] = normalizer_id

    return LoadedNormalizers(
        by_normalizer_id=by_normalizer_id,
        per_tokenizer_normalizer_id=per_tokenizer_normalizer_id,
        tokenizers_dataset=tokenizers_dataset,
    )
