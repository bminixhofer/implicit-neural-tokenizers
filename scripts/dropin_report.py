#!/usr/bin/env python3
"""Compare two scripts/eval.py runs of the dropin_ppl tasks unit by unit.

    python scripts/dropin_report.py --ref <output-dir> --int <output-dir>

Both runs scored the same units (scripts/export_dropin_eval.py), so bits-per-byte
is paired: per group (Paloma source / language) and per pool, bpb under the
reference tokenizer and under the INT, their difference, and tokens per byte.
--boundaries (from scripts/dropin_boundaries.py) adds token-boundary F1 in percent.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def load_run(output_dir: Path) -> pd.DataFrame:
    """One row per unit from the run's lm-eval sample logs (latest file per task)."""
    latest: dict[str, Path] = {}
    for path in sorted(output_dir.rglob("samples_dropin_*.jsonl")):
        task = path.name[len("samples_"):].rsplit("_", 1)[0]
        latest[task] = path
    if not latest:
        raise FileNotFoundError(f"no samples_dropin_*.jsonl under {output_dir}")
    rows = []
    for task, path in latest.items():
        for line in path.open():
            sample = json.loads(line)
            doc = sample["doc"]
            loglikelihood, n_bytes = sample["bits_per_byte"]
            rows.append({
                "pool": task[len("dropin_"):],
                "group": doc["group"],
                "doc_id": sample["doc_id"],
                "doc_hash": sample["doc_hash"],
                "n_bytes": n_bytes,
                "nll": -loglikelihood,
                "n_tokens": sample["token_counts"]["total_tokens"],
                "scored_byte_frac": sample["scored_byte_frac"],
            })
    return pd.DataFrame(rows)


def summarize(units: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    grouped = units.groupby(by, sort=False)
    out = grouped[["n_bytes", "nll_ref", "nll_int", "n_tokens_ref", "n_tokens_int"]].sum()
    out.insert(0, "n_units", grouped.size())
    for arm in ("ref", "int"):
        out[f"bpb_{arm}"] = out[f"nll_{arm}"] / (out["n_bytes"] * math.log(2))
        out[f"tokens_per_byte_{arm}"] = out[f"n_tokens_{arm}"] / out["n_bytes"]
    out["bpb_diff"] = out["bpb_int"] - out["bpb_ref"]
    out["bpb_diff_pct"] = 100 * out["bpb_diff"] / out["bpb_ref"]
    out["same_token_count"] = grouped["same_token_count"].mean()
    out["min_scored_byte_frac"] = grouped[
        ["scored_byte_frac_ref", "scored_byte_frac_int"]].min().min(axis=1)
    if "n_common_boundaries" in units:
        cuts = grouped[["n_ref_boundaries", "n_int_boundaries", "n_common_boundaries"]].sum()
        out["boundary_f1"] = 200 * cuts.n_common_boundaries / (
            cuts.n_ref_boundaries + cuts.n_int_boundaries)
    return out.drop(columns=["nll_ref", "nll_int", "n_tokens_ref", "n_tokens_int"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", type=Path, required=True,
                        help="output dir of the reference-tokenizer run")
    parser.add_argument("--int", type=Path, required=True, dest="int_dir",
                        help="output dir of the INT run")
    parser.add_argument("--boundaries", type=Path, default=None,
                        help="per-unit boundary counts from scripts/dropin_boundaries.py")
    parser.add_argument("--out", type=Path, default=None,
                        help="write the per-group table here as CSV")
    args = parser.parse_args()

    keys = ["pool", "group", "doc_id"]
    units = load_run(args.ref).merge(
        load_run(args.int_dir), on=keys, suffixes=("_ref", "_int"), validate="1:1")
    if not (units["doc_hash_ref"] == units["doc_hash_int"]).all():
        raise ValueError("the two runs scored different units")
    units = units.rename(columns={"n_bytes_ref": "n_bytes"})
    units["same_token_count"] = units["n_tokens_ref"] == units["n_tokens_int"]
    if args.boundaries is not None:
        units = units.merge(pd.read_parquet(args.boundaries), on=keys, validate="1:1")
    for arm, run_dir in (("ref", args.ref), ("int", args.int_dir)):
        window = json.loads((run_dir / "args.json").read_text())["max_seq_len"] - 1
        n_split = int((units[f"n_tokens_{arm}"] > window).sum())
        if n_split:
            print(f"WARNING: {n_split} units of the {arm} run span more than one "
                  f"{window}-token window; their bpb is not comparable")

    groups = summarize(units, ["pool", "group"])
    pools = summarize(units, ["pool"])
    # macro: every group counts once, whatever its byte count
    macro = groups.groupby("pool", sort=False)[["bpb_ref", "bpb_int", "bpb_diff_pct"]].mean()
    pools = pools.join(macro.add_suffix("_macro"))
    pools.insert(0, "n_groups", groups.groupby("pool", sort=False).size())
    if args.out is not None:
        pools.to_csv(args.out.with_name(args.out.stem + "_pools.csv"))

    pd.set_option("display.width", 250, "display.max_columns", 30,
                  "display.float_format", "{:.4f}".format)
    print(pools)
    print("\nlargest per-group bpb increases:")
    print(groups.sort_values("bpb_diff_pct", ascending=False).head(15)[
        ["n_bytes", "bpb_ref", "bpb_int", "bpb_diff_pct", "tokens_per_byte_ref",
         "tokens_per_byte_int", "same_token_count"]])
    if args.out is not None:
        groups.to_csv(args.out)
        print(f"\nper-group table -> {args.out}")


if __name__ == "__main__":
    main()
