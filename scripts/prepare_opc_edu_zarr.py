"""Prepare OpenCoder's educational_instruct set as a Python text Zarr for train_rl.py.

Source: ``OpenCoder-LLM/opc-sft-stage2``, config ``educational_instruct``. Each item
becomes one plain code document per row (instruction as comments, code, asserts);
items longer than ``chunk_bytes`` are dropped.

Example:
    python scripts/prepare_opc_edu_zarr.py --overwrite
"""

import json
import random
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tyro
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR))

from prepare_text_zarr import _create_text_store, _write_text_rows


REPO_ID = "OpenCoder-LLM/opc-sft-stage2"
SUBSET = "educational_instruct"


@dataclass
class Config:
    output_dir: Path = Path("/mnt/disks/persist/code_python/opc_edu")
    language: str = "python"
    """Language key stored in Zarr attrs. Must match train_rl.py --rl-language."""
    chunk_bytes: int = 4096
    """Row width; longer items are dropped."""
    embedding_dim: int = 768
    zarr_chunk_rows: int = 1024
    num_eval_per_split: int = 1000
    """Held-out items for eval/text.zarr."""
    shuffle_seed: int = 42
    overwrite: bool = False


def to_document(item: dict) -> str:
    comment = "\n".join(f"# {line}".rstrip() for line in item["instruction"].strip().splitlines())
    tests = "\n".join(t.strip() for t in item["testcase"])
    return f"{comment}\n{item['code'].strip()}\n\n{tests}\n"


def write_split(cfg: Config, name: str, rows: list[str], attrs: dict[str, Any]) -> Path:
    split_dir = cfg.output_dir / name
    text_path = split_dir / "text.zarr"
    tmp_path = split_dir / "text.zarr.tmp"
    if text_path.exists() and not cfg.overwrite:
        raise ValueError(f"{text_path} already exists. Use --overwrite to replace it.")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    split_dir.mkdir(parents=True, exist_ok=True)

    chunk_rows = min(cfg.zarr_chunk_rows, len(rows))
    root = _create_text_store(
        tmp_path,
        n_rows=len(rows),
        chunk_bytes=cfg.chunk_bytes,
        embedding_dim=cfg.embedding_dim,
        chunk_rows=chunk_rows,
    )
    for start in tqdm(range(0, len(rows), chunk_rows), desc=f"Writing {name}"):
        batch = rows[start : start + chunk_rows]
        embeddings = np.zeros((len(batch), cfg.embedding_dim), dtype=np.float32)
        _write_text_rows(root, start, batch, embeddings, 0, cfg.chunk_bytes)
    root.attrs.update({
        "format_version": 1,
        "kind": "text",
        "chunk_bytes": cfg.chunk_bytes,
        "embedding_dim": cfg.embedding_dim,
        "languages": [cfg.language],
        "physical_order": "shuffled",
        "segment_markers": [],
        "language_stats": {cfg.language: {"n_docs": len(rows), "n_chunks": len(rows)}},
        "language_rows": {cfg.language: len(rows)},
        "language_proportions": {cfg.language: 1.0},
        "source_manifest": attrs,
    })
    del root

    if text_path.exists():
        shutil.rmtree(text_path)
    tmp_path.rename(text_path)
    with open(split_dir / f"{cfg.language}_manifest.json", "w", encoding="utf-8") as f:
        json.dump(attrs, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return text_path


def main(cfg: Config) -> None:
    from datasets import load_dataset

    items = load_dataset(REPO_ID, SUBSET, split="train")
    docs = [to_document(item) for item in items]
    kept = [d for d in docs if len(d.encode("utf-8")) <= cfg.chunk_bytes]
    random.Random(cfg.shuffle_seed).shuffle(kept)
    eval_rows = kept[: cfg.num_eval_per_split]
    train_rows = kept[cfg.num_eval_per_split :]
    lengths = np.array([len(t.encode("utf-8")) for t in train_rows])
    print(f"{len(docs):,} items, {len(docs) - len(kept)} dropped over {cfg.chunk_bytes} B; "
          f"train {len(train_rows):,} rows, bytes p50={int(np.median(lengths))} "
          f"p99={int(np.percentile(lengths, 99))} max={lengths.max()}, "
          f"total {lengths.sum() / 1e6:.1f} MB")
    print(train_rows[0])

    config = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}
    per_split = {SUBSET: {"items": len(docs), "dropped_over_chunk_bytes": len(docs) - len(kept)}}
    for name, rows in (("train", train_rows), ("eval", eval_rows)):
        attrs = {"config": config, "repo_id": REPO_ID, "subset": SUBSET, "split": name, "per_split": per_split}
        path = write_split(cfg, name, rows, attrs)
        print(f"Saved {len(rows):,} {name} rows to {path}")


if __name__ == "__main__":
    main(tyro.cli(Config))
