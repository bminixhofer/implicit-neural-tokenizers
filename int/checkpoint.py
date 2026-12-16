"""Restoring a trained INT checkpoint.

Supports both Orbax training checkpoints written by ``scripts/train.py`` (local
directories or ``gs://`` URIs) and standalone Hugging Face INT exports written by
``scripts/export_hf_int.py`` (local directories with ``config.json`` +
``model.safetensors`` or Hugging Face Hub repo IDs such as ``benjamin/int-1000``).
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import orbax.checkpoint as ocp

from int.config import Config, TokFunctionConfig, VocabConfig, checkpoint_path, config_from_metadata

VOCAB_TOK_KEY = "vocab_int.tokenizer_embedding.weight"
DEFAULT_HF_TOKENIZERS_DATASET = "benjamin/tokenizers_top1000_dedup_v2"


def is_hf_int_dir(checkpoint) -> bool:
    """True when ``checkpoint`` is a local directory holding an exported HF INT."""
    raw = str(checkpoint)
    if "://" in raw:
        return False
    path = Path(raw)
    return path.is_dir() and (path / "config.json").is_file() and (path / "model.safetensors").is_file()


def _looks_like_hf_repo_id(raw: str) -> bool:
    if not raw or "://" in raw or raw.startswith(("/", ".", "~")):
        return False
    parts = raw.split("/")
    return len(parts) == 2 and all(parts) and not any(c.isspace() for c in raw)


def is_hf_int_checkpoint(checkpoint) -> bool:
    """True when ``checkpoint`` refers to a local HF INT export or a Hub repo ID."""
    if is_hf_int_dir(checkpoint):
        return True
    raw = str(checkpoint)
    return _looks_like_hf_repo_id(raw) and not Path(raw).exists()


def resolve_hf_int_file(checkpoint, filename: str, *, required: bool = True) -> Path | None:
    """Resolve ``filename`` inside a local HF INT directory or download it from the Hub."""
    raw = str(checkpoint)
    path = Path(raw)
    if path.is_dir():
        target = path / filename
        if target.is_file():
            return target
        if required:
            raise FileNotFoundError(f"{filename} not found in HF INT directory {path}")
        return None

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    try:
        return Path(hf_hub_download(repo_id=raw, filename=filename))
    except (EntryNotFoundError, LocalEntryNotFoundError):
        if required:
            raise
        return None


def config_from_hf_dict(raw: dict) -> Config:
    """Rebuild an internal ``int.config.Config`` from an HF INT ``config.json``."""
    model_type = raw.get("model_type")
    if model_type is not None and model_type != "implicit_neural_tokenizer":
        raise ValueError(
            f"Expected HF model_type='implicit_neural_tokenizer', got {model_type!r}"
        )
    shared = dict(
        hidden_size=int(raw["hidden_size"]),
        num_tokenizers=int(raw["num_tokenizers"]),
        num_normalizers=int(raw["num_normalizers"]),
        num_layers=int(raw["num_layers"]),
        ffn_dim=int(raw["ffn_dim"]),
        logit_bias=float(raw.get("logit_bias", 0.0)),
        mixer_state_size=int(raw.get("mixer_state_size", -1)),
        tok_emb_size=int(raw.get("tok_emb_size", -1)),
    )
    vocab = VocabConfig(maxlen=int(raw.get("maxlen", 128)), **shared)
    tok_function = TokFunctionConfig(
        maxlen=int(raw.get("tok_maxlen", 2048)),
        boundary_conv_kernel=int(raw.get("boundary_conv_kernel", 128)),
        ctx_dim=int(raw.get("ctx_dim", 0)),
        **shared,
    )
    return Config(
        vocab=vocab,
        tok_function=tok_function,
        tokenizers_dataset=str(raw.get("tokenizers_dataset") or DEFAULT_HF_TOKENIZERS_DATASET),
    )


def load_hf_int_config_dict(checkpoint) -> dict:
    """Load the raw ``config.json`` mapping of an HF INT checkpoint."""
    cfg_path = resolve_hf_int_file(checkpoint, "config.json", required=True)
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def _extract_custom_metadata(metadata) -> dict | None:
    """Return Orbax custom metadata across single- and multi-item layouts."""
    candidates = [getattr(metadata, "custom_metadata", None)]
    item_metadata = getattr(metadata, "item_metadata", None)
    if item_metadata is not None:
        candidates.append(getattr(item_metadata, "custom_metadata", None))
        if isinstance(item_metadata, dict):
            for item in item_metadata.values():
                candidates.append(getattr(item, "custom_metadata", None))
                if isinstance(item, dict):
                    candidates.append(item.get("custom_metadata"))
    for candidate in candidates:
        if candidate:
            return dict(candidate)
    return None


def load_checkpoint_custom_metadata(ckpt_dir, step: int, metadata) -> dict:
    """Orbax custom metadata of a step, falling back to the JSON files (some
    Orbax versions do not expose the item-level metadata)."""
    custom_metadata = _extract_custom_metadata(metadata)
    if custom_metadata is not None:
        return custom_metadata

    metadata_paths = [
        ckpt_dir / str(step) / "default" / "_METADATA",
        ckpt_dir / str(step) / "_METADATA",
        ckpt_dir / str(step) / "_CHECKPOINT_METADATA",
    ]
    for path in metadata_paths:
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        custom_metadata = payload.get("custom_metadata")
        if custom_metadata:
            return dict(custom_metadata)
    paths = ", ".join(str(path) for path in metadata_paths)
    raise ValueError(
        f"No custom metadata found for checkpoint step {step} in {ckpt_dir}. "
        f"Checked: {paths}"
    )


def merge_int_weights(restored: dict) -> dict:
    """The flat state dict keyed by full parameter name."""
    return {**restored["vocab_weights"], **restored["tok_weights"]}


def apply_table_sizes(config: Config, weights: dict) -> Config:
    """Fill in the table sizes train.py took from the data store."""
    config.vocab.num_tokenizers = len(weights[VOCAB_TOK_KEY])
    config.tok_function.num_tokenizers = config.vocab.num_tokenizers
    config.vocab.num_normalizers = len(weights["vocab_int.normalizer_head.weight"])
    return config


def load_int_config(checkpoint, step: int = -1) -> Config:
    """The run config of an INT checkpoint (Orbax or Hugging Face format)."""
    if is_hf_int_checkpoint(checkpoint):
        return config_from_hf_dict(load_hf_int_config_dict(checkpoint))
    ckpt_dir = checkpoint_path(checkpoint)
    mgr = ocp.CheckpointManager(ckpt_dir)
    try:
        use_step = mgr.latest_step() if step < 0 else int(step)
        if use_step is None:
            raise ValueError(f"No INT checkpoint found in {ckpt_dir}")
        metadata = load_checkpoint_custom_metadata(
            ckpt_dir, use_step, mgr.metadata(use_step))
    finally:
        mgr.close()
    return config_from_metadata(metadata)


def load_int_checkpoint(checkpoint, step: int = -1) -> tuple[Config, dict, int]:
    """Restore an INT checkpoint (Orbax or Hugging Face format):
    ``(config, raw_weights (host numpy), step)``."""
    if is_hf_int_checkpoint(checkpoint):
        from safetensors.numpy import load_file

        raw_cfg = load_hf_int_config_dict(checkpoint)
        weights_path = resolve_hf_int_file(checkpoint, "model.safetensors", required=True)
        raw_weights = {k: np.asarray(v) for k, v in load_file(str(weights_path)).items()}
        config = apply_table_sizes(config_from_hf_dict(raw_cfg), raw_weights)
        return config, raw_weights, int(raw_cfg.get("training_step", 0))

    ckpt_dir = checkpoint_path(checkpoint)
    mgr = ocp.CheckpointManager(ckpt_dir)
    try:
        use_step = mgr.latest_step() if step < 0 else int(step)
        if use_step is None:
            raise ValueError(f"No INT checkpoint found in {ckpt_dir}")
        restored = mgr.restore(use_step)
        metadata = load_checkpoint_custom_metadata(
            ckpt_dir, use_step, mgr.metadata(use_step))
    finally:
        mgr.close()

    raw_weights = merge_int_weights(restored)
    config = apply_table_sizes(config_from_metadata(metadata), raw_weights)
    return config, raw_weights, use_step


def tok_embed_sizes(config: Config) -> tuple[int, int]:
    """Widths of the (vocab-side, tok-side) tokenizer embeddings. The tok side
    shares the vocab table, so its width is 0."""
    cfg = config.vocab
    return (cfg.hidden_size if cfg.tok_emb_size == -1 else cfg.tok_emb_size), 0


def split_int_embedding(config: Config, embedding):
    """Split a latent ``[..., D]`` into the (vocab, tok) conditioning vectors."""
    vocab_size, tok_size = tok_embed_sizes(config)
    assert embedding.shape[-1] == vocab_size + tok_size, (
        f"INT embedding has width {embedding.shape[-1]}, expected "
        f"{vocab_size} + {tok_size}"
    )
    tev = embedding[..., :vocab_size]
    return tev, (tev if tok_size == 0 else embedding[..., vocab_size:])


def int_embedding_table(config: Config, weights: dict) -> np.ndarray:
    """The joint latent ``[K, D]`` of every trained tokenizer id, on host."""
    del config
    return np.asarray(jax.device_get(weights[VOCAB_TOK_KEY])).astype(np.float32)


def int_embedding_row(config: Config, weights: dict, tokenizer_id: int) -> np.ndarray:
    """The joint latent ``[D]`` of one trained tokenizer id, on host."""
    del config
    return np.asarray(
        jax.device_get(weights[VOCAB_TOK_KEY][tokenizer_id])).astype(np.float32)
