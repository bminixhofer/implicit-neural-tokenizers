#!/usr/bin/env python3
"""Export the eval split of ``prepare_oolong_v2_zarr.py`` as lm-evaluation-harness
``loglikelihood`` tasks, one per source dataset plus a group named by variant and
size. ``greedy_acc`` means the gold answer is the argmax at every position; OOLONG's
partial credit for numeric answers is not reproduced.

Example:
  python scripts/export_oolong_v2_eval.py --context-bytes 65536 --distractor-bytes 2048 \
      --distractor-chunks 8 --eval-tag s2k --overwrite
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import prepare_oolong_v2_zarr as prep

DEFAULT_OUT_DIR = Path("/mnt/disks/persist/oolong_v2_eval")
DEFAULT_TASKS_DIR = REPO_DIR / "eval_tasks"
TAG = "oolong_v2"


def parse_distractor_lang(value: str) -> str | None:
    return None if value.lower() in ("none", "") else value


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--context-bytes", type=int, default=prep.Config.context_bytes,
                   help="Row byte limit of the prepare run.")
    p.add_argument("--distractor-lang", type=parse_distractor_lang, default=prep.Config.distractor_lang,
                   help="Distractor language of the prepare run ('None' for plain rows).")
    p.add_argument("--distractor-bytes", type=int, default=prep.Config.distractor_bytes,
                   help="Distractor bytes per instance of the prepare run.")
    p.add_argument("--distractor-chunks", type=int, default=prep.Config.distractor_chunks,
                   help="Distractor/example interleaving chunks of the prepare run.")
    p.add_argument("--datasets", nargs="+", default=list(prep.DATASET_NAMES),
                   help="Source datasets of the prepare run; one task each.")
    p.add_argument("--eval-distractors", choices=("train", "eval"), default=prep.Config.eval_distractors,
                   help="Distractor-pool half of the prepare run's eval rows.")
    p.add_argument("--eval-tag", default=prep.Config.eval_tag,
                   help="Name tag of the prepare run (its --eval-tag).")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="prepare_oolong_v2_zarr output dir (holds eval/).")
    p.add_argument("--limit", type=int, default=None,
                   help="Export only the first N eval rows (default: all).")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                   help="Parquet root; rows go into <out-dir>/<variant_size>/.")
    p.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR,
                   help="Task-yaml root (registered with lm-eval via include_path).")
    p.add_argument("--overwrite", action="store_true",
                   help="Replace existing parquet/yaml outputs.")
    return p.parse_args()


def check_manifest(split_dir: Path, args: argparse.Namespace) -> None:
    manifest = json.loads((split_dir / prep.MANIFEST_NAME).read_text(encoding="utf-8"))
    cfg = manifest["config"]
    want = {
        "context_bytes": args.context_bytes,
        "distractor_lang": args.distractor_lang,
        "distractor_bytes": args.distractor_bytes,
        "distractor_chunks": args.distractor_chunks,
        "datasets": args.datasets,
        "eval_distractors": args.eval_distractors,
    }
    if args.eval_tag:  # not in every manifest
        want["eval_tag"] = args.eval_tag
    got = {key: cfg[key] for key in want}
    if got != want:
        raise ValueError(f"{split_dir} was prepared with {got}; asked for {want}")


# The query keeps "Answer:", the target starts with the space, as a tokenizer splits it.
SPLIT_MARKER = prep.ANSWER_START.rstrip()


def split_query_target(text: str) -> tuple[str, str]:
    prefix, sep, answer = text.rpartition(prep.ANSWER_START)
    if not sep:
        raise ValueError(f"row has no answer marker {prep.ANSWER_START!r}: {text[:200]!r}")
    return prefix + SPLIT_MARKER, prep.ANSWER_START[len(SPLIT_MARKER):] + answer


def read_rows(split_dir: Path, limit: int | None) -> list[tuple[str, dict]]:
    import zarr

    metas = [json.loads(line) for line in open(split_dir / "rows.jsonl", encoding="utf-8")]
    root = zarr.open_group(str(split_dir / "text.zarr"), mode="r")
    n_rows = int(root["text_len"].shape[0])
    if len(metas) != n_rows:
        raise ValueError(f"rows.jsonl has {len(metas)} rows, text.zarr {n_rows}")
    if limit is not None:
        metas = metas[:limit]
    text_bytes = root["text_bytes"]
    text_len = root["text_len"][:]
    rows = []
    for meta in metas:
        index = int(meta["row"])
        text = bytes(text_bytes[index, : int(text_len[index])]).decode("utf-8")
        rows.append((text, meta))
    return rows


def build_docs(rows: list[tuple[str, dict]], datasets: list[str]) -> dict[str, list[dict]]:
    docs: dict[str, list[dict]] = {name: [] for name in datasets}
    for text, meta in rows:
        query, target = split_query_target(text)
        if target.strip() != meta["answer"]:
            raise RuntimeError(
                f"row {meta['row']}: answer segment {target.strip()!r} != meta {meta['answer']!r}"
            )
        docs[meta["dataset"]].append({
            "id": f"{meta['dataset']}_{meta['row']}",
            "query": query,
            "target": target,
            "answer": meta["answer"],
            "answer_type": meta["answer_type"],
            "template": meta["template"],
            "context": int(meta["context"]),
            "num_examples": int(meta["num_examples"]),
            "bytes": int(meta["bytes"]),
            "distractor_bytes": int(meta["distractor_bytes"]),
        })
    return docs


def write_parquet(docs: list[dict], out_path: Path) -> None:
    def column(key: str, dtype):
        return pa.array([d[key] for d in docs], type=dtype)

    pq.write_table(pa.table({
        "id": column("id", pa.string()),
        "query": column("query", pa.string()),
        "target": column("target", pa.string()),
        "answer": column("answer", pa.string()),
        "answer_type": column("answer_type", pa.string()),
        "template": column("template", pa.string()),
        "context": column("context", pa.int32()),
        "num_examples": column("num_examples", pa.int32()),
        "bytes": column("bytes", pa.int32()),
        "distractor_bytes": column("distractor_bytes", pa.int32()),
    }), out_path)


GENERATED_MARKER = "Auto-generated by scripts/export_oolong_v2_eval.py"

# Bare column names, so lm-eval passes query/target through without jinja.
YAML_TEMPLATE = f"""\
# {GENERATED_MARKER}. Do not edit by hand.
task: {{task}}
dataset_path: parquet
dataset_kwargs:
  data_files:
    test: {{parquet}}
test_split: test
output_type: loglikelihood
doc_to_text: query
doc_to_target: target
process_results: !function utils.process_results
metric_list:
  - metric: greedy_acc
    aggregation: mean
    higher_is_better: true
  - metric: bits_per_byte_corr
    aggregation: mean
    higher_is_better: false
metadata:
  version: 1.0
"""

GROUP_TEMPLATE = f"""\
# {GENERATED_MARKER}. Do not edit by hand.
group: {{group}}
task:
{{task_lines}}
aggregate_metric_list:
  - metric: greedy_acc
    aggregation: mean
    weight_by_size: true
  - metric: bits_per_byte_corr
    aggregation: mean
    weight_by_size: true
metadata:
  version: 1.0
"""

UTILS_PY = f'''\
"""{GENERATED_MARKER}. Do not edit by hand."""

# log2(e); matches oe-eval-internal oe_eval/metrics/metric.py.
LOG_2_OF_E = 1.44269504089


def process_results(doc, results):
    # One loglikelihood request per doc: (summed logprob, is_greedy).
    (loglikelihood, is_greedy), = results
    num_bytes = max(len(doc["target"].encode("utf-8")), 1)
    return {{
        "greedy_acc": 1 if is_greedy else 0,
        "bits_per_byte_corr": -LOG_2_OF_E * (loglikelihood / num_bytes),
    }}
'''


def remove_generated(path: Path) -> None:
    """Delete a file only if this script wrote it."""
    if not path.is_file():
        return
    if GENERATED_MARKER in path.read_text(errors="ignore")[:200]:
        path.unlink()
        print(f"removed stale {path}")


def main() -> None:
    args = parse_args()
    size_tag = prep.bytes_tag(args.context_bytes)
    pool_tag = prep.pool_tag(args.distractor_lang, args.distractor_bytes,
                             args.distractor_chunks, datasets=tuple(args.datasets),
                             eval_distractors=args.eval_distractors, eval_tag=args.eval_tag)
    variant = f"{pool_tag[len(TAG) + 1:]}_{size_tag}"
    group = f"{TAG}_{variant}"
    data_dir = args.data_dir or (prep.DEFAULT_OUTPUT_ROOT / f"{group}_sft")
    split_dir = data_dir / "eval"
    if not (split_dir / "rows.jsonl").is_file():
        raise FileNotFoundError(f"{split_dir}/rows.jsonl not found; run the prepare script")
    check_manifest(split_dir, args)

    out_dir = args.out_dir / variant
    task_dir = args.tasks_dir / TAG / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    task_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        parquet_path = (out_dir / f"{name}.parquet").resolve()
        if parquet_path.exists() and not args.overwrite:
            raise FileExistsError(f"{parquet_path} exists; pass --overwrite")

    docs = build_docs(read_rows(split_dir, args.limit), args.datasets)

    (task_dir / "utils.py").write_text(UTILS_PY)
    task_names = []
    for name in args.datasets:
        task_name = f"{group}_{name}"
        parquet_path = (out_dir / f"{name}.parquet").resolve()
        write_parquet(docs[name], parquet_path)
        (task_dir / f"{task_name}.yaml").write_text(
            YAML_TEMPLATE.format(task=task_name, parquet=parquet_path))
        task_names.append(task_name)
        note = "  WARNING: empty, raise --limit/--num-eval" if not docs[name] else ""
        print(f"{name}: wrote {len(docs[name])} docs -> {parquet_path} + task {task_name}{note}")

    task_lines = "\n".join(f"  - {t}" for t in task_names)
    (task_dir / f"_{group}.yaml").write_text(
        GROUP_TEMPLATE.format(group=group, task_lines=task_lines))

    for path in sorted(task_dir.glob(f"{TAG}_*.yaml")):
        if path.stem not in task_names:
            remove_generated(path)

    print(f"\nDone. Parquet -> {out_dir}\nTask yamls -> {task_dir}")
    print(f"Run with:  --tasks {group}   (all)   or   --tasks {group}_<{'|'.join(args.datasets)}>   (one)")


if __name__ == "__main__":
    main()
