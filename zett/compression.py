"""Tokens-per-byte of a tokenizer and its per-text log ratio to the LLM's own (native) tokenizer."""

from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


def load_tokenizer_json(name_or_path):
    """The ``tokenizer.json`` pipeline itself, from a dir or the hub. Not via
    AutoTokenizer: under transformers 5 a ``tokenizer_class`` of
    LlamaTokenizerFast rebuilds the backend as Metaspace."""
    path = Path(name_or_path)
    if path.is_dir():
        return Tokenizer.from_file(str(path / "tokenizer.json"))
    return Tokenizer.from_file(hf_hub_download(str(name_or_path), "tokenizer.json"))


def tokens_per_byte(tokenizer, texts):
    """Per-text tokens/byte ``[N]`` of a ``tokenizers.Tokenizer``, no specials
    added (a special already in the text still encodes as one token)."""
    encodings = tokenizer.encode_batch(list(texts), add_special_tokens=False)
    n_tokens = np.array([len(e.ids) for e in encodings], dtype=np.float64)
    n_bytes = np.array([len(t.encode("utf-8")) for t in texts], dtype=np.float64)
    return np.divide(n_tokens, n_bytes, out=np.zeros_like(n_tokens), where=n_bytes > 0)


def log_ratios(tpb, native_tpb, valid):
    """Per-text ``log(tpb / native_tpb)`` and its mask; 0 where masked."""
    valid = np.asarray(valid, dtype=bool) & (tpb > 0) & (native_tpb > 0)
    ratio = np.where(valid, tpb, 1.0) / np.where(valid, native_tpb, 1.0)
    return np.log(ratio), valid


def mean_log_ratio(tpb, native_tpb, valid):
    """Mean of the per-text log ratio over the last axis (valid texts only)."""
    log_r, valid = log_ratios(tpb, native_tpb, valid)
    return log_r.sum(axis=-1) / np.maximum(valid.sum(axis=-1), 1)
