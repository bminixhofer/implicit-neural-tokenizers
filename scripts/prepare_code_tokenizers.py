"""Build the fixed-tokenizer dirs of the code (and GSM-arith, CUTE) baselines.

Writes ``<out_dir>/<name>/tokenizer.json`` for ``--rl-fixed-tokenizer``: ``llama3``
(verbatim), ``llama3_fim`` (plus Qwen's three FIM markers as added tokens) and
``qwen3`` (plus ``<|end_of_text|>`` as a special token, since the Llama arm's
training rows end with it).

Example:
    python scripts/prepare_code_tokenizers.py --overwrite
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import tyro
from huggingface_hub import hf_hub_download
from tokenizers import AddedToken, Tokenizer

DEFAULT_OUT_DIR = Path("/mnt/disks/persist/code_tokenizers")
LLAMA_EOS = "<|end_of_text|>"
FIM_TOKENS = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")
PROBE = "print(x);\n    foo();\n"


@dataclass
class Config:
    out_dir: Path = DEFAULT_OUT_DIR
    llama_repo: str = "meta-llama/Llama-3.2-3B"
    qwen_repo: str = "Qwen/Qwen3-0.6B-Base"
    names: tuple[str, ...] = ()
    """Subset of tokenizers to write; empty writes all."""
    overwrite: bool = False


def load_hub_tokenizer_json(repo: str) -> dict:
    with open(hf_hub_download(repo, "tokenizer.json"), encoding="utf-8") as f:
        return json.load(f)


def with_eos(tokenizer: Tokenizer) -> Tokenizer:
    if tokenizer.token_to_id(LLAMA_EOS) is None:
        tokenizer.add_special_tokens([AddedToken(LLAMA_EOS, special=True, normalized=False)])
    return tokenizer


def build(cfg: Config) -> dict[str, Tokenizer]:
    llama = lambda: Tokenizer.from_str(json.dumps(load_hub_tokenizer_json(cfg.llama_repo)))  # noqa: E731
    llama_fim = llama()
    llama_fim.add_tokens([AddedToken(t, special=False, normalized=False) for t in FIM_TOKENS])
    return {
        "llama3": llama(),
        "llama3_fim": llama_fim,
        "qwen3": with_eos(Tokenizer.from_str(json.dumps(load_hub_tokenizer_json(cfg.qwen_repo)))),
    }


def describe(name: str, tokenizer: Tokenizer) -> None:
    eos_id = tokenizer.token_to_id(LLAMA_EOS)
    ids = tokenizer.get_vocab(with_added_tokens=True).values()
    if max(ids) + 1 != tokenizer.get_vocab_size() or len(set(ids)) != len(ids):
        raise ValueError(f"{name}: ids are not contiguous and unique "
                         f"(max {max(ids)}, count {tokenizer.get_vocab_size()})")
    eos_ids = tokenizer.encode(PROBE + LLAMA_EOS, add_special_tokens=False).ids
    if eos_ids[-1] != eos_id:
        raise ValueError(f"{name}: {LLAMA_EOS!r} does not encode to one token")
    pieces = [tokenizer.decode([i]) for i in tokenizer.encode(PROBE, add_special_tokens=False).ids]
    fused = sum(1 for p in pieces if "\n" in p and p.strip("\r\n") and not p.strip("\r\n").isspace())
    print(f"  {name}: vocab {tokenizer.get_vocab_size():,}, {LLAMA_EOS} -> id {eos_id}, "
          f"probe {pieces!r}, pieces joining text to a line break: {fused}")


def main(cfg: Config) -> None:
    tokenizers = build(cfg)
    if cfg.names:
        unknown = set(cfg.names) - set(tokenizers)
        if unknown:
            raise ValueError(f"unknown tokenizer names {sorted(unknown)}")
        tokenizers = {name: tokenizers[name] for name in cfg.names}
    for name, tokenizer in tokenizers.items():
        out = cfg.out_dir / name
        if out.exists():
            if not cfg.overwrite:
                raise FileExistsError(f"{out} exists; pass --overwrite")
            shutil.rmtree(out)
        out.mkdir(parents=True)
        tokenizer.save(str(out / "tokenizer.json"))
        describe(name, Tokenizer.from_file(str(out / "tokenizer.json")))
    print(f"Wrote {len(tokenizers)} tokenizers to {cfg.out_dir}")


if __name__ == "__main__":
    main(tyro.cli(Config))
