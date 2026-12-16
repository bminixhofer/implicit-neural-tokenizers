#!/usr/bin/env python3
"""Export a trained Orbax INT checkpoint to a standalone HuggingFace Hub model repo.

The exported directory contains:
  - ``config.json`` (with ``auto_map`` for ``AutoConfig`` / ``AutoModel``)
  - ``model.safetensors`` (fp32 weights matching ``ImplicitNeuralTokenizerModel``)
  - ``configuration_int.py`` and ``modeling_int.py`` (pure PyTorch + stock ``tokenizers``)
  - ``normalizers.json.gz`` (normalizer registry from the training tokenizer dataset)
  - ``README.md`` (HuggingFace model card)

Example:
    python scripts/export_hf_int.py \\
        --checkpoint ./checkpoints/int_1000 \\
        --output-dir /tmp/hf_export/int-1000 \\
        --repo-id benjamin/int-1000 \\
        --verify-jax
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from int.checkpoint import load_int_checkpoint
from int.hf.configuration_int import ImplicitNeuralTokenizerConfig
from int.hf.modeling_int import ImplicitNeuralTokenizerModel
from int.utils import get_dataset, load_normalizer_registry

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_SRC_DIR = REPO_ROOT / "int" / "hf"
ASSETS_DIR = REPO_ROOT / "assets"


def copy_card_figures(assets_dir: Path) -> list[str]:
    """Copy PNG figures from repo assets/ into the exported model card directory if present."""
    copied: list[str] = []
    for stem in ("tokenizer_space", "int_architecture"):
        src_png = ASSETS_DIR / f"{stem}.png"
        if not src_png.is_file():
            continue
        assets_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_png, assets_dir / f"{stem}.png")
        copied.append(stem)
    return copied


def build_model_card(
    *,
    repo_id: str,
    config: ImplicitNeuralTokenizerConfig,
    step: int,
    collection_url: str | None = None,
    tokenizers_collection_url: str | None = None,
    vocab_f1: str | None = None,
    figures: list[str] | None = None,
) -> str:
    n_ref = config.num_tokenizers
    short_name = repo_id.split("/")[-1]
    example_tok = (
        "openai-community/gpt2"
        if config.tokenizer_names and "openai-community/gpt2" in config.tokenizer_names
        else (config.tokenizer_names[0] if config.tokenizer_names else "0")
    )
    interp_b = (
        "BAAI/bge-m3"
        if config.tokenizer_names and "BAAI/bge-m3" in config.tokenizer_names
        else (config.tokenizer_names[1] if config.tokenizer_names and len(config.tokenizer_names) > 1 else "1")
    )
    figs = set(figures or [])
    fig_main = "\n![Main INT results and tokenizer space](assets/tokenizer_space.png)\n" if "tokenizer_space" in figs else ""
    fig_arch = "\n![INT architecture and trie reconstruction](assets/int_architecture.png)\n" if "int_architecture" in figs else ""

    if n_ref == 1000:
        suite_desc = (
            "This checkpoint is the main 1,000-tokenizer model from the paper: "
            "the 772 most-liked distinct tokenizers on the Hugging Face Hub plus "
            "228 monolingual tokenizers from [Goldfish](https://arxiv.org/abs/2408.10441)."
        )
        other_variants = "10 and 100"
    elif n_ref == 100:
        suite_desc = (
            "This checkpoint is trained on the top 100 distinct tokenizers by likes "
            "on the Hugging Face Hub."
        )
        other_variants = "10 and 1,000"
    else:
        suite_desc = (
            f"This checkpoint is trained on the top {n_ref:,} distinct tokenizers by likes "
            "on the Hugging Face Hub."
        )
        other_variants = "100 and 1,000"

    link_parts = []
    if collection_url:
        link_parts.append(
            f"Other checkpoints ({other_variants} tokenizers) live in the "
            f"[Implicit Neural Tokenizers collection]({collection_url})"
        )
    if tokenizers_collection_url:
        if link_parts:
            link_parts[-1] += f", alongside the [{n_ref:,} training tokenizers]({tokenizers_collection_url})."
        else:
            link_parts.append(f"The [{n_ref:,} training tokenizers]({tokenizers_collection_url}) are collected separately.")
    elif link_parts:
        link_parts[-1] += "."
    suite_para = " ".join([suite_desc] + link_parts)

    f1_row = f"| Mean reference vocab F1 | {vocab_f1} |\n" if vocab_f1 else ""

    return f"""---
library_name: transformers
license: apache-2.0
language:
  - multilingual
datasets:
  - HuggingFaceFW/fineweb-2
  - epfml/FineWeb-HQ
  - bigcode/the-stack-dedup
tags:
  - implicit-neural-tokenizer
  - tokenizer
  - tokenization
  - custom_code
  - pytorch
---

# {short_name}

An Implicit Neural Tokenizer (INT) trained on {n_ref:,} existing subword tokenizers. Each tokenizer corresponds to a {config.tok_emb_size}-dimensional embedding vector `e`. Pick any point in this space (one of the {n_ref:,} reference tokenizers, a blend between two of them, or a vector moved by RL during LLM training) and the network decodes it back into a standalone vocabulary and tokenization function.
{fig_main}
{suite_para}

## How it works

Starting from the 256 single bytes, a single breadth-first search (BFS) over the byte prefix trie reconstructs both the vocabulary `F(e)` and the tokenization function `G(e)`. At every reached prefix, the shared GRU+SwiGLU trunk predicts which next bytes continue the trie, whether an interior node is a token (leaves and single bytes are always tokens), and the per-token Uni-context-gram parameters `(s, k1, k2)`. Under Uni-context-gram, the score of placing token `t` at byte offset `j` is `s(t) + dot(k1(t, e), k2(x_<j, e))`, where `k2` comes from the longest vocabulary suffix ending at `j`. A separate linear head on `e` picks one of {config.num_normalizers} text normalizers. Once BFS finishes, tokenizing text only runs Viterbi decoding over the cached scores, with no neural network calls.
{fig_arch}
## Architecture

| Parameter | Value |
|---|---|
| Reference tokenizers | {n_ref:,} |
| Embedding dim | {config.tok_emb_size} |
| Layers | {config.num_layers} (gated GRU state {config.mixer_state_size}, SwiGLU MLP, PLE) |
| Hidden / FFN size | {config.hidden_size} / {config.ffn_dim} |
| Uni-context-gram context dim | {config.ctx_dim} |
| Normalizer classes | {config.num_normalizers} |
| Training steps | {step:,} |
{f1_row}
## Usage

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained("{repo_id}", trust_remote_code=True)
if torch.cuda.is_available():
    model = model.cuda()

e_a = model.to_embedding("{example_tok}")
tok = model.from_embedding(e_a)

text = "Implicit Neural Tokenizers make subword tokenizers trainable end-to-end."
ids = tok.encode(text)
print(tok.tokenize(text))
print(tok.decode(ids))

# Interpolate directly in PyTorch or NumPy
e_b = model.to_embedding("{interp_b}")
tok_mid = model.from_embedding(0.5 * e_a + 0.5 * e_b)
print(tok_mid.tokenize(text))

# Materialize to disk and reload later without the INT model
tok.save_pretrained("./reconstructed_tokenizer")
```

`model.tokenizer_names` lists all {n_ref:,} reference tokenizers in row order, and `model.embeddings` exposes the full `({n_ref}, {config.tok_emb_size})` embedding table.
"""


def export_checkpoint(
    *,
    checkpoint: str,
    output_dir: Path,
    repo_id: str,
    step: int = -1,
    collection_url: str | None = None,
    tokenizers_collection_url: str | None = None,
    vocab_f1: str | None = None,
) -> tuple[ImplicitNeuralTokenizerConfig, dict[str, np.ndarray], int]:
    print(f"Loading Orbax checkpoint: {checkpoint} (step={step})")
    int_cfg, raw_weights, resolved_step = load_int_checkpoint(checkpoint, step=step)
    n_tok = int_cfg.vocab.num_tokenizers
    print(
        f"Loaded step {resolved_step}: n_tok={n_tok}, H={int_cfg.vocab.hidden_size}, "
        f"L={int_cfg.vocab.num_layers}, FFN={int_cfg.vocab.ffn_dim}, "
        f"state={int_cfg.vocab.mixer_state_size}, k={int_cfg.vocab.tok_emb_size}, "
        f"ctx_dim={int_cfg.tok_function.ctx_dim}, n_norm={int_cfg.vocab.num_normalizers}"
    )

    ds = get_dataset(int_cfg.tokenizers_dataset, "train")
    tokenizer_names = [str(ds[i]["tokenizer_name"]) for i in range(n_tok)]

    norm_registry = load_normalizer_registry(int_cfg.tokenizers_dataset)
    normalizer_entries = [
        {
            "normalizer_id": idx,
            "normalizer_fingerprint": e.get("fingerprint") or e.get("normalizer_fingerprint"),
            "representative_tokenizer_name": e.get("representative_tokenizer_name"),
            "normalizer": e.get("normalizer_json"),
            "pre_tokenizer": e.get("pre_tokenizer_json"),
            "decoder": e.get("decoder_json"),
            "added_tokens": e.get("added_tokens_json"),
        }
        for idx, e in enumerate(norm_registry.entries)
    ]
    assert len(normalizer_entries) == int_cfg.vocab.num_normalizers, (
        f"Normalizer registry has {len(normalizer_entries)} entries vs "
        f"checkpoint num_normalizers={int_cfg.vocab.num_normalizers}"
    )

    hf_cfg = ImplicitNeuralTokenizerConfig(
        hidden_size=int_cfg.vocab.hidden_size,
        num_layers=int_cfg.vocab.num_layers,
        ffn_dim=int_cfg.vocab.ffn_dim,
        mixer_state_size=int_cfg.vocab.mixer_state_size,
        tok_emb_size=(
            int_cfg.vocab.tok_emb_size
            if int_cfg.vocab.tok_emb_size != -1
            else int_cfg.vocab.hidden_size
        ),
        maxlen=int_cfg.vocab.maxlen,
        boundary_conv_kernel=int_cfg.tok_function.boundary_conv_kernel,
        ctx_dim=int_cfg.tok_function.ctx_dim,
        logit_bias=int_cfg.vocab.logit_bias,
        rms_norm_eps=1e-8,
        num_tokenizers=n_tok,
        num_normalizers=int_cfg.vocab.num_normalizers,
        tokenizer_names=tokenizer_names,
        normalizers_file="normalizers.json.gz",
        auto_map={
            "AutoConfig": "configuration_int.ImplicitNeuralTokenizerConfig",
            "AutoModel": "modeling_int.ImplicitNeuralTokenizerModel",
        },
        architectures=["ImplicitNeuralTokenizerModel"],
    )

    # Validate exact 1:1 parameter name & shape match with PyTorch model.
    model = ImplicitNeuralTokenizerModel(hf_cfg)
    expected_keys = set(model.state_dict().keys())
    raw_keys = set(raw_weights.keys())
    if expected_keys != raw_keys:
        missing = sorted(expected_keys - raw_keys)
        unexpected = sorted(raw_keys - expected_keys)
        raise ValueError(f"State dict key mismatch! missing={missing}, unexpected={unexpected}")

    tensors: dict[str, torch.Tensor] = {}
    for k, expected_t in model.state_dict().items():
        arr = np.asarray(raw_weights[k], dtype=np.float32)
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if t.shape != expected_t.shape:
            raise ValueError(f"Shape mismatch for {k}: checkpoint {t.shape} vs model {expected_t.shape}")
        tensors[k] = t

    output_dir.mkdir(parents=True, exist_ok=True)
    hf_cfg.save_pretrained(output_dir)
    save_file(tensors, str(output_dir / "model.safetensors"))

    shutil.copy2(HF_SRC_DIR / "configuration_int.py", output_dir / "configuration_int.py")
    shutil.copy2(HF_SRC_DIR / "modeling_int.py", output_dir / "modeling_int.py")

    with gzip.open(output_dir / "normalizers.json.gz", "wt", encoding="utf-8") as f:
        json.dump(normalizer_entries, f)

    figures = copy_card_figures(output_dir / "assets")
    card = build_model_card(
        repo_id=repo_id,
        config=hf_cfg,
        step=resolved_step,
        collection_url=collection_url,
        tokenizers_collection_url=tokenizers_collection_url,
        vocab_f1=vocab_f1,
        figures=figures,
    )
    (output_dir / "README.md").write_text(card, encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in output_dir.iterdir() if p.is_file()) / 1e6
    print(f"Exported HF model to {output_dir} ({total_mb:.1f} MB total)")
    return hf_cfg, raw_weights, resolved_step


def verify_against_jax(checkpoint: str, output_dir: Path, step: int, tokenizer_id: int = 0) -> None:
    """Verify AutoModel.from_pretrained(output_dir, trust_remote_code=True) matches JAX INT."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jnp
    import torchax
    from transformers import AutoModel

    from int.host_decode import host_tokenize_decode_unigram, token_lengths_from_offsets
    from int.infer import reconstruct_vocab, split_readout
    from int.model import VocabINT
    from int.normalization import load_normalizers

    print(f"Verifying {output_dir} against JAX checkpoint (tokenizer_id={tokenizer_id})...")
    int_cfg, raw_weights, _ = load_int_checkpoint(checkpoint, step=step)
    jax_weights = {k: jnp.asarray(v) for k, v in raw_weights.items()}
    vocab_weights = {
        k[len("vocab_int."):]: v for k, v in jax_weights.items() if k.startswith("vocab_int.")
    }

    hf_model = AutoModel.from_pretrained(str(output_dir), trust_remote_code=True)
    hf_model.eval()

    # 1. Normalizer prediction parity.
    emb = jax_weights["vocab_int.tokenizer_embedding.weight"][tokenizer_id]
    hidden = emb @ jax_weights["vocab_int.tokenizer_in_proj.weight"].T
    jax_norm_id = int(jnp.argmax(hidden @ jax_weights["vocab_int.normalizer_head.weight"].T))
    hf_emb = hf_model.to_embedding(tokenizer_id)
    hf_norm_id = hf_model.predict_normalizer(hf_emb)
    assert jax_norm_id == hf_norm_id, f"normalizer_id mismatch: JAX={jax_norm_id} vs HF={hf_norm_id}"

    # 2. Forward logit parity on a small batch of byte sequences.
    rng = np.random.default_rng(0)
    byte_ids_np = rng.integers(0, 256, size=(2, 1, 16), dtype=np.int32)
    with torchax.default_env() as env:
        jax_model = VocabINT(int_cfg.vocab)
        jax_out = torch.func.functional_call(
            jax_model,
            {k: env.j2t_iso(v) for k, v in vocab_weights.items()},
            args=(env.j2t_iso(jnp.asarray(byte_ids_np)),),
            kwargs={
                "tokenizer_ids": env.j2t_iso(jnp.array([tokenizer_id, tokenizer_id], dtype=jnp.int32)),
                "remat": False,
            },
        )
        jax_edge = np.asarray(jax_out["edge_logits"].jax())
        jax_istok = np.asarray(jax_out["is_token_logits"].jax())
        jax_h = np.asarray(jax_out["last_hidden_state"].jax())

    with torch.inference_mode():
        hf_out = hf_model(
            torch.from_numpy(byte_ids_np).long(),
            tokenizer_ids=torch.tensor([tokenizer_id, tokenizer_id], dtype=torch.long),
        )
    max_edge_diff = float(np.abs(jax_edge - hf_out["edge_logits"].numpy()).max())
    max_istok_diff = float(np.abs(jax_istok - hf_out["is_token_logits"].numpy()).max())
    max_h_diff = float(np.abs(jax_h - hf_out["last_hidden_state"].numpy()).max())
    print(f"  Forward max abs diff: edge={max_edge_diff:.2e}, is_token={max_istok_diff:.2e}, hidden={max_h_diff:.2e}")
    assert max_edge_diff < 1e-3, f"edge_logits diff too large: {max_edge_diff}"
    assert max_istok_diff < 1e-3, f"is_token_logits diff too large: {max_istok_diff}"

    # 3. Shallow BFS + Viterbi tokenization parity (max_depth=4 keeps CPU verification fast).
    test_depth = 4
    with torchax.default_env() as env:
        t_bytes, _, t_readout, t_offsets, total_toks, _ = reconstruct_vocab(
            env=env,
            vocab_model=VocabINT(int_cfg.vocab),
            vocab_weights=vocab_weights,
            score_head_weight=jax_weights["score_head.weight"],
            tokenizer_id=jnp.array(tokenizer_id, dtype=jnp.int32),
            config=int_cfg.vocab,
            max_depth=test_depth,
            score_threshold=0.5,
            batch_size=256,
            max_completions=65536,
            max_width=32768,
        )
    total = int(jax.device_get(total_toks))
    tb_np = np.asarray(jax.device_get(t_bytes[:total]), dtype=np.uint8)
    tl_np = token_lengths_from_offsets(np.asarray(jax.device_get(t_offsets)), total)
    jax_vocab = {bytes(tb_np[i, : tl_np[i]].tolist()) for i in range(total)}

    hf_tok = hf_model.from_embedding(hf_emb, max_depth=test_depth, score_threshold=0.5, batch_size=512)
    hf_vocab = set(hf_tok.vocab)
    inter = len(jax_vocab & hf_vocab)
    f1 = 2 * inter / max(len(jax_vocab) + len(hf_vocab), 1)
    print(f"  BFS (depth={test_depth}) vocab: JAX={len(jax_vocab)}, HF={len(hf_vocab)}, F1={f1:.6f}")
    assert f1 > 0.999, f"BFS vocab F1 too low vs JAX: {f1}"

    # Compare tokenization on sample texts using the exact JAX-reconstructed vocab/readout vs HF Viterbi.
    normalizer = load_normalizers(int_cfg.tokenizers_dataset).by_normalizer_id[jax_norm_id]
    texts = [
        "Hello, world! Implicit Neural Tokenizers are trainable subword tokenizers.",
        "def fib(n): return n if n < 2 else fib(n - 1) + fib(n - 2)",
    ]
    scores_j, u_j, vtok_j = split_readout(jax.device_get(t_readout)[:total], int_cfg.tok_function.ctx_dim)
    from int.hf.modeling_int import ReconstructedTokenizer

    jax_vocab_list = [bytes(tb_np[i, : tl_np[i]].tolist()) for i in range(total)]
    pt_viterbi = ReconstructedTokenizer(
        vocab=jax_vocab_list,
        scores=scores_j,
        k1=u_j,
        k2=vtok_j,
        normalizer=normalizer,
        max_token_length=int_cfg.tok_function.boundary_conv_kernel,
    )
    for text in texts:
        raw = normalizer(text)
        arr = np.asarray([list(raw)], dtype=np.int32)
        lens = np.asarray([len(raw)], dtype=np.int32)
        ids_rust, mask_rust = host_tokenize_decode_unigram(
            text_bytes=arr,
            text_len=lens,
            token_scores=scores_j,
            token_bytes=tb_np,
            token_lengths=tl_np,
            total_tokens=total,
            max_block_size=max(len(raw), 1),
            vocab_size=65536,
            band_size=int_cfg.tok_function.boundary_conv_kernel,
            token_u=u_j,
            token_vtok=vtok_j,
        )
        rust_toks = [jax_vocab_list[i] for i in ids_rust[0, : int(mask_rust[0].sum())].tolist()]
        pt_toks = pt_viterbi.tokenize(text)
        assert rust_toks == pt_toks, f"Viterbi mismatch:\n  rust={rust_toks}\n  pt={pt_toks}"
    print("  Viterbi decode parity: EXACT MATCH")
    print("  Sample HF tokenize output:", hf_tok.tokenize(texts[0], as_str=True)[:12])


def push_to_hub(output_dir: Path, repo_id: str, private: bool = True) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(output_dir),
        commit_message="Upload Implicit Neural Tokenizer (PyTorch + safetensors + HF modeling files)",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Pushed {output_dir} -> {url} (private={private})")
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, required=True, help="Orbax checkpoint path (local or gs://)")
    parser.add_argument("--step", type=int, default=-1, help="Checkpoint step (-1 = latest)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local directory to write HF repo files")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF repo ID, e.g. benjamin/int-1000")
    parser.add_argument("--collection-url", type=str, default=None)
    parser.add_argument("--tokenizers-collection-url", type=str, default=None)
    parser.add_argument("--vocab-f1", type=str, default=None)
    parser.add_argument("--verify-jax", action="store_true", help="Verify exported HF model against JAX")
    parser.add_argument("--verify-tokenizer-id", type=int, default=0)
    parser.add_argument("--push-to-hub", action="store_true", help="Upload exported directory to HF Hub")
    parser.add_argument("--public", action="store_true", help="Create public repo (default: private)")
    args = parser.parse_args()

    _, _, resolved_step = export_checkpoint(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        step=args.step,
        collection_url=args.collection_url,
        tokenizers_collection_url=args.tokenizers_collection_url,
        vocab_f1=args.vocab_f1,
    )
    if args.verify_jax:
        verify_against_jax(args.checkpoint, args.output_dir, resolved_step, args.verify_tokenizer_id)
    if args.push_to_hub:
        push_to_hub(args.output_dir, args.repo_id, private=not args.public)


if __name__ == "__main__":
    main()
