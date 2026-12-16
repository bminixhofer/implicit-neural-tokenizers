#!/usr/bin/env python3
"""Token-boundary agreement between an LLM's tokenizer and the INT replacing it.

    python scripts/dropin_boundaries.py --llm-name meta-llama/Llama-3.2-1B \\
        --tokenizer-int-id 1 --int-checkpoint <ckpt> --out outputs/dropin/llama_boundaries.parquet

Tokenizes every unit of the dropin_ppl tasks (scripts/export_dropin_eval.py) with
both and writes, per unit, the number of internal token boundaries of each and
the number they share; boundary F1 of a set of units is 2 * common / (ref + int).
scripts/dropin_report.py --boundaries folds it into the per-group table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torchax
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zett.evaluation import build_int_encoder, load_int_artifacts  # noqa: E402
from zett.fixed_tokenizer import vocab_byte_surfaces  # noqa: E402

POOLS = ["paloma", "english", "fineweb2", "code"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm-name", required=True, help="its tokenizer is the reference")
    parser.add_argument("--tokenizer-int-id", type=int, required=True)
    parser.add_argument("--int-checkpoint", required=True)
    parser.add_argument("--int-tokenizers-dataset", default="")
    parser.add_argument("--data-dir", type=Path,
                        default=Path("/mnt/disks/persist/multilingual_data/dropin_eval"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    # outside the torchax env: loading a tokenizer inside it trips an unlowered torchvision op
    reference = AutoTokenizer.from_pretrained(args.llm_name)
    reference_bytes = vocab_byte_surfaces(reference.backend_tokenizer, len(reference))
    reference_lens = np.asarray([len(b) for b in reference_bytes])
    artifacts = load_int_artifacts(
        int_checkpoint=args.int_checkpoint, int_step=-1,
        tokenizers_dataset=args.int_tokenizers_dataset, mesh=None)

    rows = []
    with torchax.default_env() as env:
        encode, int_bytes, int_lens, *_ = build_int_encoder(
            env=env, int_artifacts=artifacts, tokenizer_id=args.tokenizer_int_id,
            tokenizer_embed_full=None, score_threshold=0.5, max_depth=128,
            bfs_batch_size=2048, max_completions=512_000, max_width=256_000,
            tokenize_batch_size=64)
        int_lens = np.asarray(int_lens)
        for pool in POOLS:
            units = pd.read_parquet(args.data_dir / f"{pool}.parquet")
            texts = units.text.tolist()
            int_ids = encode(texts)
            reference_ids = reference(texts, add_special_tokens=False)["input_ids"]
            for doc_id, (group, ref, pred) in enumerate(zip(units.group, reference_ids, int_ids)):
                # both must tile the same normalized bytes for offsets to be comparable
                aligned = (
                    b"".join(reference_bytes[t] for t in ref)
                    == b"".join(bytes(int_bytes[t, : int_lens[t]].astype(np.uint8)) for t in pred)
                )
                ref_cuts = np.cumsum(reference_lens[ref])[:-1]
                int_cuts = np.cumsum(int_lens[pred])[:-1]
                rows.append({
                    "pool": pool, "group": group, "doc_id": doc_id, "aligned": aligned,
                    "n_ref_boundaries": len(ref_cuts) if aligned else 0,
                    "n_int_boundaries": len(int_cuts) if aligned else 0,
                    "n_common_boundaries": (
                        len(np.intersect1d(ref_cuts, int_cuts)) if aligned else 0),
                })

    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out)
    f1 = 2 * table.n_common_boundaries.sum() / (
        table.n_ref_boundaries.sum() + table.n_int_boundaries.sum())
    print(f"{len(table)} units, {int((~table.aligned).sum())} not aligned, "
          f"boundary F1 {100 * f1:.3f}% -> {args.out}")


if __name__ == "__main__":
    main()
