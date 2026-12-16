#!/usr/bin/env python3
"""Export fill-in-the-middle code evals on HumanEval-infilling (HF
``loubnabnl/humaneval_infilling``): canonical solutions cut into prefix / middle /
suffix, ``single`` (one whole line) or ``random`` (span ends uniform over characters,
so the prefix usually ends inside a token).

Tasks:
- ``code_fim_qwen_spm_nomid_<split>``: ``<|fim_suffix|> suffix <|fim_prefix|> prefix``
  (the format zett/fim.py trains), the model generates the middle; scored as
  prefix + middle + suffix + the HumanEval test (``pass_at_1``, and
  ``pass_at_1_trunc`` after cutting the generation where it starts rewriting the suffix).
- ``..._bpb`` / ``..._bpb_llama``: bits per byte of the gold middle plus the
  terminator of Qwen / Llama (teacher-forced).
- ``code_fim_ltr_<split>``: the prefix alone, continued left to right.

Scoring executes generated code like ``code_*`` (see export_code_eval.py).

Example:
    ALLOW_CODE_EVAL=1 python scripts/export_code_fim_eval.py --overwrite --self-test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from export_code_eval import EOS_STOPS, FSIZE_MIB, MEM_MIB, STOPS, UTILS_PY, YAML_TEMPLATE, load_utils

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = Path("/mnt/disks/persist/code_eval")
DEFAULT_TASKS_DIR = REPO_DIR / "eval_tasks"
TAG = "code_fim"
HE_DATASET = "loubnabnl/humaneval_infilling"
SPLITS = {"single": "SingleLine", "random": "RandomSpan"}
FIM_PREFIX, FIM_SUFFIX = "<|fim_prefix|>", "<|fim_suffix|>"
FIM_STOPS = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>", "<|file_sep|>", "<|repo_name|>")
# What training puts after the middle (train_rl's text_suffix), per LLM.
TERMINATORS = {"": "<|endoftext|>", "_llama": "<|end_of_text|>"}
COLUMNS = ("id", "query", "target", "prefix", "after", "test")
MAX_GEN_TOKS = 512
# These tests run in milliseconds; hung candidates would dominate scoring time.
TIMEOUT = 10.0
FIM_METRICS = ("pass_at_1", "pass_at_1_trunc", "middle_exact", "exact")

UTILS_FIM = UTILS_PY.replace("export_code_eval.py", "export_code_fim_eval.py") + r'''

import ast
import re
import warnings


def humaneval_program(doc, generation):
    return doc["prefix"] + generation + doc["after"] + "\n\n" + doc["test"]


def score_fim(doc, generation):
    return run_program(humaneval_program(doc, generation))


score_all_fim = make_score_all(score_fim)


def process_results_fim(doc, results):
    check_allowed()
    key = (doc["query"], results[0])
    if key not in VERDICTS:
        VERDICTS[key] = score_fim(doc, results[0])
    return {{"pass_at_1": float(VERDICTS[key])}}


# A generation tail at least this long that the suffix starts with marks the suffix
# being rewritten; a shorter one (a lone ")") is cut only if that makes the program parse.
SUFFIX_TAIL_MIN_CHARS = 8


def parses(code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ast.parse(code)
        except (SyntaxError, ValueError):
            return False
    return True


def truncate_fim(doc, generation):
    """The generation cut where it should have stopped, from the prompt alone: at
    its first column-0 line (every hole is inside a function body), then before the
    earliest point from which the rest is the start of the suffix."""
    col0 = re.search(r"\n(?=\S)", generation)
    body = generation if col0 is None else generation[:col0.start() + 1]
    prefix, after = doc["prefix"], doc["after"]
    short = len(after.rstrip()) < SUFFIX_TAIL_MIN_CHARS
    if not after.strip() or short and parses(prefix + body + after):
        return body
    for at in range(len(body)):
        if body[at] != after[0]:
            continue
        rest = body[at:].rstrip()
        if not after.startswith(rest):
            continue
        if short and rest and parses(prefix + body[:at] + after):
            return body[:at]
        if not short and len(rest) >= SUFFIX_TAIL_MIN_CHARS:
            return body[:at]
    return body


def score_fim_humaneval(doc, generation):
    """pass@1 as generated and after `truncate_fim`, and whether the generation
    starts with (`middle_exact`) or equals (`exact`) the gold middle."""
    passed = run_program(humaneval_program(doc, generation))
    cut = truncate_fim(doc, generation)
    return {{
        "pass_at_1": float(passed),
        "pass_at_1_trunc": float(passed if cut == generation
                                 else run_program(humaneval_program(doc, cut))),
        "middle_exact": float(generation.startswith(doc["target"])),
        "exact": float(generation == doc["target"]),
    }}


score_all_fim_humaneval = make_score_all(score_fim_humaneval)


def process_results_fim_humaneval(doc, results):
    check_allowed()
    key = (doc["query"], results[0])
    if key not in VERDICTS:
        VERDICTS[key] = score_fim_humaneval(doc, results[0])
    return VERDICTS[key]


def process_results_fim_bpb(doc, results):
    """Bits per byte of the gold middle plus its terminator (no bytes, but its logprob counts)."""
    loglikelihood, _ = results[0]
    return {{"bits_per_byte": (loglikelihood, len(doc["target"].encode("utf-8")))}}
'''

# ZettLM encodes code_fim_* contexts and continuations separately, as generation does.
BPB_YAML_TEMPLATE = """\
# Auto-generated by scripts/export_code_fim_eval.py. Do not edit by hand.
task: {task}
dataset_path: parquet
dataset_kwargs:
  data_files:
    test: {parquet}
test_split: test
output_type: loglikelihood
doc_to_text: query
doc_to_target: "{{{{target}}}}{terminator}"
target_delimiter: ""
process_results: !function utils.process_results_fim_bpb
repeats: 1
num_fewshot: 0
metric_list:
  - metric: bits_per_byte
    aggregation: bits_per_byte
    higher_is_better: false
metadata:
  version: 1.0
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true", help="Grade the gold middles; needs ALLOW_CODE_EVAL=1.")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_humaneval(split: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HE_DATASET, f"data/HumanEval-{SPLITS[split]}Infilling.jsonl", repo_type="dataset")
    return [dict(
        id=r["task_id"], prefix=r["prompt"], middle=r["canonical_solution"], suffix=r["suffix"],
        test=f"{r['test']}\n\ncheck({r['entry_point']})\n",
    ) for r in map(json.loads, open(path))]


def format_doc(doc: dict, fim: bool) -> dict:
    """Model-facing `query`, gold generation `target`, and `after`, the text placed
    after the generation when scoring."""
    if not fim:
        return dict(id=doc["id"], query=doc["prefix"], target=doc["middle"] + doc["suffix"], prefix=doc["prefix"],
                    after="", test=doc["test"])
    return dict(id=doc["id"], query=f"{FIM_SUFFIX}{doc['suffix']}{FIM_PREFIX}{doc['prefix']}", target=doc["middle"],
                prefix=doc["prefix"], after=doc["suffix"], test=doc["test"])


def metric_lines(metrics) -> str:
    return "".join(f"  - metric: {m}\n    aggregation: mean\n    higher_is_better: true\n" for m in metrics)


def write_task(args, task_dir, task, docs, fim: bool) -> None:
    parquet = (args.out_dir / f"{task}.parquet").resolve()
    if parquet.exists() and not args.overwrite:
        raise FileExistsError(f"{parquet} exists; pass --overwrite")
    pq.write_table(pa.table({c: pa.array([d[c] for d in docs], type=pa.string()) for c in COLUMNS}), parquet)
    suffix = "_fim_humaneval" if fim else "_fim"
    stops = EOS_STOPS + FIM_STOPS if fim else STOPS["humaneval"] + EOS_STOPS
    yaml = YAML_TEMPLATE.replace("export_code_eval.py", "export_code_fim_eval.py").replace(
        "utils.process_results", f"utils.process_results{suffix}").replace(
        "utils.score_all", f"utils.score_all{suffix}").format(
        task=task, parquet=parquet, until_lines="\n".join(f"    - {json.dumps(s)}" for s in stops),
        max_gen_toks=MAX_GEN_TOKS)
    if fim:
        yaml = yaml.replace(metric_lines(["pass_at_1"]), metric_lines(FIM_METRICS))
        for llm, terminator in TERMINATORS.items():
            (task_dir / f"{task}_bpb{llm}.yaml").write_text(BPB_YAML_TEMPLATE.format(
                task=f"{task}_bpb{llm}", parquet=parquet, terminator=terminator))
    (task_dir / f"{task}.yaml").write_text(yaml)
    print(f"{task}: {len(docs)} docs -> {parquet}")


def run_self_test(task_dir: Path, docs_by_task: dict[str, list[dict]]) -> None:
    utils = load_utils(task_dir)
    if not utils.execution_allowed():
        print("\nself-test SKIPPED: set ALLOW_CODE_EVAL=1 to run it.")
        return
    for task, docs in docs_by_task.items():
        fim = not task.startswith(f"{TAG}_ltr_")
        process = utils.process_results_fim_humaneval if fim else utils.process_results_fim
        scores = [process(d, [d["target"]])["pass_at_1"] for d in docs]
        print(f"  {task}: gold pass@1 = {sum(scores) / len(scores):.4f} ({len(docs)} docs)")
        if fim:
            # The cut must keep the gold middle, and recover it from middle + rewritten suffix.
            for what, extra in (("gold middle", lambda d: ""), ("gold middle + suffix", lambda d: d["after"])):
                bad = [d["id"] for d in docs
                       if utils.truncate_fim(d, d["target"] + extra(d)).rstrip() != d["target"].rstrip()]
                print(f"    truncate_fim recovers {what}: {len(docs) - len(bad)}/{len(docs)}")


def main() -> None:
    args = parse_args()
    task_dir = args.tasks_dir / TAG
    args.out_dir.mkdir(parents=True, exist_ok=True)
    task_dir.mkdir(parents=True, exist_ok=True)
    for old in task_dir.glob("*.yaml"):
        old.unlink()
    (task_dir / "utils.py").write_text(UTILS_FIM.format(timeout=TIMEOUT, mem_mib=MEM_MIB, fsize_mib=FSIZE_MIB))
    docs_by_task = {}
    for split in SPLITS:
        raw = load_humaneval(split)[: args.limit]
        for fim, name in ((False, "ltr"), (True, "qwen_spm_nomid")):
            task = f"{TAG}_{name}_{split}"
            docs = docs_by_task[task] = [format_doc(d, fim) for d in raw]
            write_task(args, task_dir, task, docs, fim)
    if args.self_test:
        run_self_test(task_dir, docs_by_task)


if __name__ == "__main__":
    main()
