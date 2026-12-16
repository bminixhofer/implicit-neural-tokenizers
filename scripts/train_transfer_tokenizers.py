#!/usr/bin/env python3
"""Train per-language byte-level BPE tokenizers on a text.zarr.

One tokenizer per language (or domain) and vocab size, with the normalizer,
pre-tokenizer, decoder and BPE flags copied from a reference tokenizer. The
reference's added tokens are reserved at ids 0..S-1 and count toward the vocab
size; the initial alphabet is all 256 ByteLevel chars. Rows of
``indomain_eval/<lang>.parquet`` are excluded from training (matched by digest).
Each output dir also gets ``compression_ratio.json``: tokens per byte relative
to the native tokenizer on held-out texts, ``exp(mean log(tpb / native_tpb))``.

Example:
    python scripts/train_transfer_tokenizers.py \
        --data-dir /mnt/disks/persist/transfer_data_v2 \
        --vocab-sizes 16384 32768 65536
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import zarr
from tokenizers import AddedToken, Tokenizer, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from zett.compression import load_tokenizer_json, mean_log_ratio, tokens_per_byte

DEFAULT_DATA_DIR = Path("/mnt/disks/persist/transfer_data")
DEFAULT_SPEC = "Qwen/Qwen3-0.6B-Base"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                   help="Directory containing text.zarr (and indomain_eval/).")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Output root (default <data-dir>/tokenizers).")
    p.add_argument("--languages", nargs="+", default=None,
                   help="Languages to train (default: all in the zarr).")
    p.add_argument("--vocab-sizes", nargs="+", type=int, default=[32768, 65536],
                   help="Vocab sizes, INCLUDING specials and the 256-byte alphabet.")
    p.add_argument("--spec-tokenizer", default=DEFAULT_SPEC,
                   help="Tokenizer whose normalizer/pre-tokenizer/BPE flags to copy.")
    p.add_argument("--min-frequency", type=int, default=2,
                   help="BpeTrainer min pair frequency.")
    p.add_argument("--eval-parquet-dir", type=Path, default=None,
                   help="Held-out eval parquet dir (default <data-dir>/indomain_eval).")
    p.add_argument("--no-exclude-eval", action="store_true",
                   help="Train on the in-domain eval rows too (leaks the eval set).")
    p.add_argument("--read-rows", type=int, default=8192,
                   help="Zarr rows per read block.")
    p.add_argument("--batch-size", type=int, default=1000,
                   help="Texts per batch handed to the trainer.")
    p.add_argument("--overwrite", action="store_true",
                   help="Replace existing tokenizer output dirs.")
    p.add_argument("--native-tokenizer", default=None,
                   help="Reference of the compression ratio (default: --spec-tokenizer).")
    p.add_argument("--heldout-zarr", type=Path, default=None,
                   help="Held-out text.zarr for the ratio (default: the eval parquet).")
    p.add_argument("--heldout-rows", type=int, default=1000,
                   help="Held-out texts the ratio averages over.")
    p.add_argument("--measure-only", action="store_true",
                   help="Only (re)write compression_ratio.json for existing tokenizers.")
    return p.parse_args()


def log(msg: str) -> None:
    print(msg, flush=True)


PROBE = "def f(x):\n    return x  + 1\n\n\tprint('héllo wörld', 3.14)  # 日本語\r\n"


def load_spec(name_or_path: str) -> dict:
    """The reference tokenizer as a dict, via AutoTokenizer so added tokens from
    tokenizer_config.json are included; checked to segment like its tokenizer.json."""
    ref = AutoTokenizer.from_pretrained(name_or_path).backend_tokenizer
    raw = load_tokenizer_json(name_or_path)
    if ref.encode(PROBE).ids != raw.encode(PROBE).ids:
        raise RuntimeError(
            f"AutoTokenizer({name_or_path}) segments differently from its tokenizer.json; "
            "fix tokenizer_config.json (tokenizer_class: TokenizersBackend)")
    return json.loads(ref.to_str())


def empty_tokenizer_from_spec(spec: dict) -> Tokenizer:
    spec_model = spec["model"]
    if spec_model["type"] != "BPE":
        raise ValueError(f"spec tokenizer is {spec_model['type']}, expected BPE")
    model = {k: v for k, v in spec_model.items() if k not in ("vocab", "merges")}
    model["vocab"] = {}
    model["merges"] = []
    template = {
        "version": spec.get("version", "1.0"),
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": spec.get("normalizer"),
        "pre_tokenizer": spec.get("pre_tokenizer"),
        "post_processor": spec.get("post_processor"),
        "decoder": spec.get("decoder"),
        "model": model,
    }
    return Tokenizer.from_str(json.dumps(template))


def eval_digests(parquet_path: Path) -> set[bytes]:
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"{parquet_path} not found; pass --no-exclude-eval to train on all rows")
    texts = pq.read_table(parquet_path, columns=["text"])["text"].to_pylist()
    return {hashlib.blake2b(t.encode("utf-8"), digest_size=16).digest() for t in texts}


def read_language_texts(root, lang_id: int, excluded: set[bytes],
                        read_rows: int) -> tuple[list[str], dict]:
    language_id = np.asarray(root["language_id"][:])
    text_bytes = root["text_bytes"]
    text_len = np.asarray(root["text_len"][:])
    n_rows = language_id.shape[0]

    texts: list[str] = []
    stats = {"n_rows": 0, "n_bytes": 0, "n_excluded": 0, "n_invalid_utf8": 0}
    for start in range(0, n_rows, read_rows):
        stop = min(start + read_rows, n_rows)
        hits = np.flatnonzero(language_id[start:stop] == lang_id)
        if hits.size == 0:
            continue
        block = np.asarray(text_bytes[start:stop])
        for i in hits:
            raw = block[i, : int(text_len[start + i])].tobytes()
            if excluded and hashlib.blake2b(raw, digest_size=16).digest() in excluded:
                stats["n_excluded"] += 1
                continue
            try:
                texts.append(raw.decode("utf-8"))
            except UnicodeDecodeError:
                stats["n_invalid_utf8"] += 1
                continue
            stats["n_rows"] += 1
            stats["n_bytes"] += len(raw)
    return texts, stats


def heldout_texts(args, eval_dir: Path, lang: str) -> list[str]:
    if args.heldout_zarr is None:
        texts = pq.read_table(eval_dir / f"{lang}.parquet", columns=["text"])["text"].to_pylist()
        return texts[: args.heldout_rows]
    root = zarr.open_group(str(args.heldout_zarr), mode="r")
    lang_id = list(root.attrs["languages"]).index(lang)
    rows = np.flatnonzero(np.asarray(root["language_id"][:]) == lang_id)[: args.heldout_rows]
    text_len = np.asarray(root["text_len"][:])
    return [
        np.asarray(root["text_bytes"][int(i)])[: int(text_len[i])].tobytes().decode("utf-8")
        for i in rows
    ]


def write_compression_ratio(tokenizer: Tokenizer, native: Tokenizer, native_name: str,
                            texts: list[str], out_dir: Path) -> float:
    tpb = tokens_per_byte(tokenizer, texts)
    native_tpb = tokens_per_byte(native, texts)
    log_ratio = float(mean_log_ratio(tpb, native_tpb, np.ones(len(texts), dtype=bool)))
    (out_dir / "compression_ratio.json").write_text(json.dumps({
        "target_ratio": math.exp(log_ratio),
        "mean_log_ratio": log_ratio,
        "native_tokenizer": native_name,
        "n_texts": len(texts),
        "tpb_mean": float(tpb.mean()),
        "native_tpb_mean": float(native_tpb.mean()),
    }, indent=2))
    return math.exp(log_ratio)


def batched(texts: list[str], batch_size: int):
    for i in range(0, len(texts), batch_size):
        yield texts[i : i + batch_size]


def train_one(texts: list[str], spec: dict, vocab_size: int,
              min_frequency: int, batch_size: int) -> Tokenizer:
    tokenizer = empty_tokenizer_from_spec(spec)
    specials = [
        AddedToken(a["content"], single_word=a["single_word"], lstrip=a["lstrip"],
                   rstrip=a["rstrip"], normalized=a["normalized"], special=True)
        for a in spec["added_tokens"]
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(
        batched(texts, batch_size), trainer=trainer, length=len(texts))
    return tokenizer


def finalize(tokenizer: Tokenizer, spec: dict) -> Tokenizer:
    """Check the front block and byte alphabet; restore the reference's
    ``special`` flags, which BpeTrainer sets to true for every added token."""
    contents = [a["content"] for a in spec["added_tokens"]]
    for want_id, content in enumerate(contents):
        got_id = tokenizer.token_to_id(content)
        if got_id != want_id:
            raise RuntimeError(
                f"special token {content!r} landed at id {got_id}, expected the "
                f"front block position {want_id}")

    vocab = tokenizer.get_vocab()
    missing = [c for c in pre_tokenizers.ByteLevel.alphabet() if c not in vocab]
    if missing:
        raise RuntimeError(f"{len(missing)} byte-alphabet chars missing from vocab")

    state = json.loads(tokenizer.to_str())
    flags = {a["content"]: a for a in spec["added_tokens"]}
    for entry in state["added_tokens"]:
        ref = flags.get(entry["content"])
        if ref is not None:
            entry["special"] = ref["special"]
    return Tokenizer.from_str(json.dumps(state))


# added_tokens_decoder is not forwarded: the front block has different ids.
CONFIG_KEYS = (
    "model_max_length", "bos_token", "eos_token", "pad_token", "unk_token",
    "clean_up_tokenization_spaces", "split_special_tokens", "errors",
    "add_prefix_space", "chat_template",
)


def save(tokenizer: Tokenizer, spec_name: str, out_dir: Path) -> None:
    ref = AutoTokenizer.from_pretrained(spec_name)
    kwargs = {k: v for k, v in ref.init_kwargs.items() if k in CONFIG_KEYS}
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, **kwargs).save_pretrained(
        str(out_dir))


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    zpath = data_dir if data_dir.name.endswith(".zarr") else data_dir / "text.zarr"
    if not zpath.exists():
        raise FileNotFoundError(f"text.zarr not found at {zpath}")
    out_root = args.out_dir or (data_dir / "tokenizers")
    eval_dir = args.eval_parquet_dir or (data_dir / "indomain_eval")

    root = zarr.open_group(str(zpath), mode="r")
    all_langs = list(root.attrs["languages"])
    languages = args.languages or all_langs
    unknown = [l for l in languages if l not in all_langs]
    if unknown:
        raise ValueError(f"Unknown languages {unknown}; zarr has {all_langs}")

    log(f"Loading spec from {args.spec_tokenizer} ...")
    spec = load_spec(args.spec_tokenizer)
    n_special = len(spec["added_tokens"])
    log(f"  BPE, {n_special} added tokens reserved at ids 0..{n_special - 1}, "
        f"256-byte initial alphabet")
    for size in args.vocab_sizes:
        if size <= n_special + 256:
            raise ValueError(f"vocab size {size} leaves no room for merges")

    native_name = args.native_tokenizer or args.spec_tokenizer
    native = load_tokenizer_json(native_name)
    planned = [(lang, size) for lang in languages for size in args.vocab_sizes]

    if args.measure_only:
        for lang in languages:
            texts = heldout_texts(args, eval_dir, lang)
            for size in args.vocab_sizes:
                out_dir = out_root / f"{lang}_{size}"
                tokenizer = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
                ratio = write_compression_ratio(tokenizer, native, native_name, texts, out_dir)
                log(f"{lang}_{size}: ratio to {native_name} {ratio:.4f} ({len(texts)} texts)")
        return

    for lang, size in planned:
        out_dir = out_root / f"{lang}_{size}"
        if out_dir.exists() and not args.overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite")

    for lang in languages:
        lang_id = all_langs.index(lang)
        excluded: set[bytes] = set()
        if not args.no_exclude_eval:
            excluded = eval_digests(eval_dir / f"{lang}.parquet")
            log(f"\n{lang}: excluding {len(excluded)} held-out eval docs")

        t0 = time.time()
        texts, stats = read_language_texts(root, lang_id, excluded, args.read_rows)
        log(f"{lang}: read {stats['n_rows']} rows / "
            f"{stats['n_bytes'] / 1e9:.2f} GB in {time.time() - t0:.0f}s "
            f"(excluded {stats['n_excluded']}, "
            f"invalid utf-8 {stats['n_invalid_utf8']})")
        if not texts:
            raise RuntimeError(f"{lang}: no training rows")
        held = heldout_texts(args, eval_dir, lang)

        for size in args.vocab_sizes:
            out_dir = out_root / f"{lang}_{size}"
            out_dir.mkdir(parents=True, exist_ok=True)
            log(f"{lang}: training vocab_size={size} ...")
            t1 = time.time()
            tokenizer = finalize(
                train_one(texts, spec, size, args.min_frequency, args.batch_size),
                spec)
            elapsed = time.time() - t1
            save(tokenizer, args.spec_tokenizer, out_dir)
            (out_dir / "training_metadata.json").write_text(json.dumps({
                "language": lang,
                "vocab_size": size,
                "actual_vocab_size": tokenizer.get_vocab_size(),
                "n_special_tokens": n_special,
                "min_frequency": args.min_frequency,
                "spec_tokenizer": args.spec_tokenizer,
                "source_zarr": str(zpath),
                "excluded_eval_docs": len(excluded),
                "train_seconds": round(elapsed, 1),
                **stats,
            }, indent=2))
            ratio = write_compression_ratio(tokenizer, native, native_name, held, out_dir)
            log(f"{lang}: vocab_size={size} done in {elapsed / 60:.1f} min, "
                f"ratio to {native_name} {ratio:.4f} -> {out_dir}")

        del texts

    log(f"\nDone. {len(planned)} tokenizers -> {out_root}")


if __name__ == "__main__":
    main()
