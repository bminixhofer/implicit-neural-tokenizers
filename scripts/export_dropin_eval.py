#!/usr/bin/env python3
"""Export the drop-in replacement perplexity eval (lm-evaluation-harness tasks).

Four ``loglikelihood_rolling`` tasks (tag ``dropin_ppl``): ``dropin_paloma``
(Paloma test, raw text) and ``dropin_english`` / ``dropin_fineweb2`` /
``dropin_code`` (held-out documents of text.zarr's languages, cleaned like the
training text). Held-out text is the test split where one exists, else the last
source file, else whatever follows the documents prepare_text_zarr.py consumed.
Units are at most --unit-bytes long, so with --max-seq-len > unit-bytes every
unit is a single scoring window under any tokenizer.
"""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ftfy
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tqdm.auto import tqdm

from prepare_text_zarr import FTFY_CONFIG, split_utf8_chunks

DEFAULT_DATA_DIR = Path("/mnt/disks/persist/multilingual_data")
DEFAULT_TASKS_DIR = Path(__file__).resolve().parent.parent / "eval_tasks"
TAG = "dropin_ppl"
PALOMA_REPO = "allenai/paloma"
PALOMA_SOURCES = [
    "4chan_meta_sep", "c4_100_domains", "c4_en", "dolma-v1_5",
    "dolma_100_programing_languages", "dolma_100_subreddits", "falcon-refinedweb",
    "gab", "m2d2_s2orc_unsplit", "m2d2_wikipedia_unsplit", "manosphere_meta_sep",
    "mc4", "ptb", "redpajama", "twitterAAE_HELM_fixed", "wikitext_103",
]
# The last file is held out only if the prep's byte budget is below this share
# of the compressed bytes ahead of it.
HELDOUT_MARGIN = 0.1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text-manifest", type=Path,
                   default=DEFAULT_DATA_DIR / "text_manifest.json",
                   help="text.zarr's manifest: the languages and their source files.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_DIR / "dropin_eval")
    p.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR,
                   help="Task-yaml root (registered with lm-eval via include_path).")
    p.add_argument("--paloma-bytes", type=int, default=1 << 20)
    p.add_argument("--lang-bytes", type=int, default=1 << 17)
    p.add_argument("--unit-bytes", type=int, default=4096)
    p.add_argument("--block-units", type=int, default=4,
                   help="Consecutive units taken from a document per round-robin visit.")
    p.add_argument("--pools", nargs="+",
                   default=["paloma", "english", "fineweb2", "code"])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def cut_units(text: str, limit: int) -> list[str]:
    """Split into chunks of <= limit UTF-8 bytes, at line boundaries where possible."""
    units, cur = [], b""
    for line in text.encode("utf-8").splitlines(keepends=True):
        while len(line) > limit:
            cut = limit
            while (line[cut] & 0xC0) == 0x80:
                cut -= 1
            if cur:
                units.append(cur)
                cur = b""
            units.append(line[:cut])
            line = line[cut:]
        if len(cur) + len(line) > limit:
            units.append(cur)
            cur = b""
        cur += line
    if cur:
        units.append(cur)
    return [u.decode("utf-8") for u in units]


def fill(docs: list[tuple[str, str]], group: str, budget: int, unit_bytes: int,
         block_units: int) -> list[dict]:
    """Round-robin over docs, `block_units` units per visit, up to the budget."""
    units: list[list[str] | None] = [None] * len(docs)
    pos = [0] * len(docs)
    rows, total, seen = [], 0, set()
    while True:
        progressed = False
        for i, (subdomain, text) in enumerate(docs):
            if units[i] is None:
                # NUL is the INT byte path's padding value
                units[i] = [u for u in cut_units(text, unit_bytes)
                            if u.strip() and "\x00" not in u]
            block = units[i][pos[i]: pos[i] + block_units]
            pos[i] += len(block)
            progressed |= bool(block)
            for unit in block:
                n_bytes = len(unit.encode("utf-8"))
                if total + n_bytes > budget:
                    return rows
                if unit in seen:
                    continue
                seen.add(unit)
                rows.append({"text": unit, "group": group, "subdomain": subdomain,
                             "doc": i, "n_bytes": n_bytes})
                total += n_bytes
        if not progressed:
            return rows


def paloma_docs(fs: HfFileSystem, source: str, seed: int) -> list[tuple[str, str]]:
    """The source's test docs, shuffled, one per subdomain per round."""
    texts, subdomains = [], []
    # datasets' builder fails on some sources
    for path in sorted(fs.glob(f"datasets/{PALOMA_REPO}/{source}/test/*.jsonl.gz")):
        with fs.open(path, "rb") as fh, gzip.open(fh, "rt", encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                try:
                    row["text"].encode("utf-8")
                except UnicodeEncodeError:  # lone surrogate from a JSON escape
                    continue
                texts.append(row["text"])
                subdomains.append(row.get("subdomain") or "")
    by_subdomain: dict[str, list[int]] = {}
    for i in np.random.default_rng(seed).permutation(len(texts)):
        by_subdomain.setdefault(subdomains[i], []).append(int(i))
    order = sorted(
        (rank, subdomain, i)
        for subdomain, indices in by_subdomain.items()
        for rank, i in enumerate(indices)
    )
    return [(subdomain, texts[i]) for _, subdomain, i in order]


def stream_docs(fs: HfFileSystem, paths: list[str], text_col: str, budget: int,
                per_doc_bytes: int, skip_rows: int = 0,
                chunk_bytes: int = 4096) -> list[tuple[str, str]]:
    """Cleaned docs in file order, starting after the prep's first `skip_rows` rows."""
    docs, available, replayed = [], 0, 0
    for path in paths:
        with fs.open(path, "rb") as fh:
            for batch in pq.ParquetFile(fh).iter_batches(batch_size=64, columns=[text_col]):
                for text in batch.column(text_col).to_pylist():
                    if not text:
                        continue
                    text = ftfy.fix_text(text, config=FTFY_CONFIG)
                    if replayed < skip_rows:
                        replayed += len(split_utf8_chunks(text, chunk_bytes)[0])
                        continue
                    docs.append(("", text))
                    available += min(len(text.encode("utf-8")), per_doc_bytes)
                    # 2x: cutting and dropped units lose some of it
                    if available >= 2 * budget:
                        return docs
    return docs


def heldout_source(fs: HfFileSystem, source: dict) -> tuple[list[str], int]:
    """(parquet paths, text.zarr rows to replay past) of a language's held-out docs."""
    root = f"datasets/{source['repo_id']}"
    if source["pool"] == "fineweb2":
        test = sorted(fs.glob(f"{root}/data/{source['lang']}/test/*.parquet"))
        if test:
            return test, 0
        return [f"{root}/{f['path']}" for f in source["files"]], source["target_rows"]
    last = source["files"][-1]
    ahead = source["compressed_bytes"] - last["size"]
    if source["target_bytes"] >= HELDOUT_MARGIN * ahead:
        raise ValueError(
            f"{source['lang']}: the prep's {source['target_bytes']} byte budget is not "
            f"safely below the {ahead} compressed bytes ahead of the last file"
        )
    return [f"{root}/{last['path']}"], 0


YAML_TEMPLATE = """\
# Auto-generated by scripts/export_dropin_eval.py. Do not edit by hand.
tag:
  - {tag}
task: {task}
dataset_path: parquet
dataset_kwargs:
  data_files:
    test: {parquet}
test_split: test
output_type: loglikelihood_rolling
doc_to_text: ""
doc_to_target: !function utils.doc_to_target
process_results: !function utils.process_results
metric_list:
  - metric: bits_per_byte
    aggregation: bits_per_byte
    higher_is_better: false
  - metric: byte_perplexity
    aggregation: weighted_perplexity
    higher_is_better: false
  - metric: scored_byte_frac
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
"""

UTILS_PY = '''\
"""Auto-generated by scripts/export_dropin_eval.py. Do not edit by hand."""


def doc_to_target(doc):
    # not a "{{text}}" template: lm-eval literal_evals targets that look like lists
    return doc["text"]


def process_results(doc, results):
    (loglikelihood,) = results
    text = doc["text"]
    # scored_byte_frac != 1 flags truncation or a byte-changing normalizer.
    n_bytes = len(text.encode("utf-8"))
    from zett.evaluation import rolling_scored_bytes
    scored = rolling_scored_bytes(text)
    return {
        "bits_per_byte": (loglikelihood, n_bytes),
        "byte_perplexity": (loglikelihood, n_bytes),
        "scored_byte_frac": (n_bytes if scored is None else scored) / n_bytes,
    }
'''


def main() -> None:
    args = parse_args()
    task_dir = args.tasks_dir / TAG
    args.out_dir.mkdir(parents=True, exist_ok=True)
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "utils.py").write_text(UTILS_PY)

    fs = HfFileSystem()
    manifest = json.loads(args.text_manifest.read_text())
    per_doc_bytes = args.block_units * args.unit_bytes
    summary = []

    def language_rows(source: dict) -> list[dict]:
        paths, skip_rows = heldout_source(fs, source)
        docs = stream_docs(fs, paths, source["text_col"], args.lang_bytes,
                           per_doc_bytes, skip_rows, manifest["chunk_bytes"])
        return fill(docs, source["lang"], args.lang_bytes, args.unit_bytes,
                    args.block_units)

    for pool in args.pools:
        if pool == "paloma":
            budget = args.paloma_bytes
            groups = [
                fill(paloma_docs(fs, source, args.seed), source, budget, args.unit_bytes,
                     args.block_units)
                for source in tqdm(PALOMA_SOURCES, desc=pool)
            ]
        else:
            budget = args.lang_bytes
            sources = [s for s in manifest["sources"] if s["pool"] == pool]
            with ThreadPoolExecutor(args.workers) as executor:
                groups = list(tqdm(executor.map(language_rows, sources),
                                   total=len(sources), desc=pool))

        rows = [row for group in groups for row in group]
        parquet_path = (args.out_dir / f"{pool}.parquet").resolve()
        pq.write_table(pa.Table.from_pylist(rows), parquet_path)
        (task_dir / f"dropin_{pool}.yaml").write_text(YAML_TEMPLATE.format(
            tag=TAG, task=f"dropin_{pool}", parquet=parquet_path))
        for group in groups:
            if not group:
                continue
            n_bytes = sum(row["n_bytes"] for row in group)
            summary.append({
                "pool": pool, "group": group[0]["group"], "budget": budget,
                "n_bytes": n_bytes, "n_units": len(group),
                "n_docs": len({row["doc"] for row in group}),
            })
        short = [s["group"] for s in summary
                 if s["pool"] == pool and s["n_bytes"] < 0.9 * budget]
        print(f"{pool}: {len(rows)} units, {sum(r['n_bytes'] for r in rows)} bytes, "
              f"{sum(bool(g) for g in groups)}/{len(groups)} groups -> {parquet_path}")
        if short:
            print(f"  below 90% of the budget: {short}")

    summary_path = args.out_dir / "summary.json"
    kept = []
    if summary_path.exists():
        kept = [s for s in json.loads(summary_path.read_text())
                if s["pool"] not in args.pools]
    summary_path.write_text(json.dumps(kept + summary, indent=1))
    print(f"\nTask yamls -> {task_dir}\nRun with:  --tasks {TAG}   or   --tasks dropin_<pool>")


if __name__ == "__main__":
    main()
