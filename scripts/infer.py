"""Reconstruct one tokenizer from an INT checkpoint and tokenize text with it,
next to the original tokenizer."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import torchax

from int.checkpoint import is_hf_int_checkpoint, load_hf_int_config_dict, load_int_checkpoint
from int.infer import tokenize_texts
from int.model import VocabINT
from int.normalization import load_normalizers_for_checkpoint
from int.utils import tokenizer_from_dataset

COLORS = ["\033[42m", "\033[43m", "\033[44m", "\033[45m", "\033[46m"]
RESET = "\033[0m"


def print_colored_tokens(token_bytes_list: list[bytes], label: str) -> None:
    print(f"\n{label}:")
    print("".join(f"{COLORS[i % len(COLORS)]}{tok.decode('utf-8', errors='replace')}{RESET}"
                  for i, tok in enumerate(token_bytes_list)))
    print(f"({len(token_bytes_list)} tokens)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--step", type=int, default=-1, help="-1 = latest")
    parser.add_argument("--tokenizer-id", type=int, required=True, help="row in the tokenizers dataset")
    parser.add_argument("--tokenizers-split", type=str, default="train")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--text-file", type=str, default=None)
    parser.add_argument("--max-depth", type=int, default=64)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if (args.text is None) == (args.text_file is None):
        parser.error("Provide exactly one of --text or --text-file")
    text = args.text if args.text is not None else Path(args.text_file).read_text()

    if os.environ.get("JAX_PLATFORMS") == "cpu":
        jax.config.update("jax_platform_name", "cpu")

    config, raw_weights, step = load_int_checkpoint(args.checkpoint, args.step)
    print(f"Loaded {args.checkpoint} @ step {step}")
    weights = {k: jnp.asarray(v) for k, v in raw_weights.items()}

    # The normalizer is predicted from the tokenizer embedding.
    emb = weights["vocab_int.tokenizer_embedding.weight"][args.tokenizer_id]
    hidden = emb @ weights["vocab_int.tokenizer_in_proj.weight"].T
    normalizer_id = int(jnp.argmax(hidden @ weights["vocab_int.normalizer_head.weight"].T))
    normalizer = load_normalizers_for_checkpoint(
        args.checkpoint, fallback_dataset=config.tokenizers_dataset
    ).by_normalizer_id[normalizer_id]

    with torchax.default_env() as env:
        int_tokens = tokenize_texts(
            env=env, vocab_model=VocabINT(config.vocab), weights=weights,
            tokenizer_id=args.tokenizer_id, texts=[text], config=config,
            max_depth=args.max_depth, score_threshold=args.score_threshold,
            batch_size=args.batch_size, normalizer=normalizer,
        )[0]

    hf_tokenizer = None
    if is_hf_int_checkpoint(args.checkpoint):
        names = load_hf_int_config_dict(args.checkpoint).get("tokenizer_names")
        if names and 0 <= args.tokenizer_id < len(names):
            from transformers import AutoTokenizer
            hf_tokenizer = AutoTokenizer.from_pretrained(names[args.tokenizer_id]).backend_tokenizer
    if hf_tokenizer is None:
        hf_tokenizer = tokenizer_from_dataset(
            config.tokenizers_dataset, args.tokenizer_id, args.tokenizers_split)
    id_to_bytes = hf_tokenizer.get_vocab_bytes()
    hf_ids = hf_tokenizer.encode(text, add_special_tokens=False).ids
    print_colored_tokens([id_to_bytes.get(t, b"<unk>") for t in hf_ids], "Original tokenizer")
    print_colored_tokens(int_tokens, "INT tokenizer")


if __name__ == "__main__":
    main()
