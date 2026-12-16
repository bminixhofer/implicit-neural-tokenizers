"""Prepare a GSM-Hard-style arithmetic Zarr for train_rl.py.

Rows are GSM8K train problems with one integer question number replaced by a
random d-digit integer, followed by the equation chain from GSM8K's calculator
annotations re-evaluated exactly (only all-integer chains are kept):

    Q: <question>
    A: 3+4933828=4933831
    16-4933831=-4933815
    -4933815*2=-9867630
    #### -9867630

Eval rows are held out by source problem.

Example:
    python scripts/prepare_gsm_arith_zarr.py --overwrite
"""

from __future__ import annotations

import json
import random
import re
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import tyro
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR))

from prepare_text_zarr import _create_text_store, _write_text_rows


DEFAULT_OUTPUT_DIR = Path("/mnt/disks/persist/gsm_arith")
QUESTION_PREFIX = "Q: "
ANSWER_START = "\nA: "
# Eval prompts end at "A:", so the space belongs to the trained answer segment.
SEGMENT_MARKER = ANSWER_START.rstrip(" ")
FINAL_ANSWER_START = "\n#### "

ANNOTATION = re.compile(r"<<([^<>=]*)=([^<>]*)>>")
PLAIN_ARITHMETIC = re.compile(r"^[\d.+\-*/() ]+$")
LITERAL = re.compile(r"\d*\.?\d+")
QUESTION_NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?!\d|\.\d)")
THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
LEADING_NEGATIVE = re.compile(r"^\((-\d+(?:\.\d+)?)\)")
# Values implied by words ("twice" -> 2, "per week" -> 7) are never renumbered.
WORD_VALUES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
    "twenty": 20, "thirty": 30, "fifty": 50, "hundred": 100, "thousand": 1000,
    "twice": 2, "double": 2, "doubled": 2, "doubles": 2, "half": 2, "halves": 2,
    "triple": 3, "tripled": 3, "thrice": 3, "third": 3, "thirds": 3,
    "quarter": 4, "quarters": 4, "dozen": 12, "dozens": 12, "percent": 100,
    "%": 100, "cents": 100, "week": 7, "weeks": 7, "day": 24, "days": 24,
    "hour": 60, "hours": 60, "minute": 60, "minutes": 60, "month": 30,
    "months": 30, "year": 12, "years": 12,
}
WORD = re.compile(r"[a-z]+|%")


@dataclass
class Config:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    """Root; train/text.zarr and eval/text.zarr go inside."""
    language: str = "gsm_arith"
    """Language key stored in Zarr attrs. Must match train_rl.py --rl-language."""
    variants_per_problem: int = 16
    """Renumbered rows drawn per source problem."""
    min_digits: int = 1
    max_digits: int = 8
    """The replacement's digit count is uniform in [min_digits, max_digits]."""
    max_tries: int = 64
    """Draws per variant before giving up."""
    num_eval_problems: int = 200
    """Source problems held out; all their variants go to eval/text.zarr."""
    chunk_bytes: int = 1024
    """Row width; longer rows are dropped."""
    embedding_dim: int = 768
    """Stored dummy embedding width; must match train_rl.py --embedding-dim."""
    zarr_chunk_rows: int = 1024
    seed: int = 0
    overwrite: bool = False


def strip_thousands_commas(text: str) -> str:
    return THOUSANDS_COMMA.sub("", text)


def build_query(question: str) -> str:
    return f"{QUESTION_PREFIX}{strip_thousands_commas(question.strip())}{ANSWER_START}"


def format_row(question: str, lines: list[str], answer: int) -> str:
    return build_query(question) + "\n".join(lines) + FINAL_ANSWER_START + str(answer)


def format_number(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return repr(float(value))


@dataclass
class Step:
    parts: list[Any]
    """Expression pieces: operator/paren text, ("q", value), ("s", index) or ("c", text)."""


@dataclass
class Problem:
    question: str
    steps: list[Step]
    final_step: int
    candidates: list[int]
    """Integer question numbers the chain uses."""


def parse_problem(question: str, answer: str) -> Problem | str:
    """Problem, or the reason it was dropped."""
    question = strip_thousands_commas(question.strip())
    if ANSWER_START in question or FINAL_ANSWER_START in question:
        return "marker_in_question"
    annotations = ANNOTATION.findall(answer)
    if not annotations:
        return "no_annotation"
    question_values = {Fraction(x) for x in QUESTION_NUMBER.findall(question)}
    results: list[Fraction] = []
    steps = []
    candidates = set()
    for expr, stated in annotations:
        expr = expr.replace(" ", "")
        if not PLAIN_ARITHMETIC.match(expr):
            return "not_plain_arithmetic"
        try:
            value = evaluate(expr)
            stated_value = Fraction(stated.strip().rstrip("."))
        except (SyntaxError, ValueError, ZeroDivisionError):
            return "unparseable"
        if value != stated_value:
            return "wrong_annotation"
        parts: list[Any] = []
        pos = 0
        for m in LITERAL.finditer(expr):
            parts.append(expr[pos:m.start()])
            literal = Fraction(m.group())
            in_question = literal in question_values
            in_results = literal in results
            if in_question and in_results:
                return "ambiguous_literal"
            if in_results:
                parts.append(("s", max(i for i, r in enumerate(results) if r == literal)))
            elif in_question:
                parts.append(("q", literal))
                if literal.denominator == 1:
                    candidates.add(int(literal))
            else:
                parts.append(("c", m.group()))
            pos = m.end()
        parts.append(expr[pos:])
        steps.append(Step(parts=[p for p in parts if p != ""]))
        results.append(value)
    final = Fraction(strip_thousands_commas(answer.split("####")[-1].strip()))
    if final not in results:
        return "final_not_a_step"
    word_values = {WORD_VALUES[w] for w in WORD.findall(question.lower()) if w in WORD_VALUES}
    candidates -= word_values
    if not candidates:
        return "no_replaceable_number"
    final_step = max(i for i, r in enumerate(results) if r == final)
    return Problem(question=question, steps=steps, final_step=final_step,
                   candidates=sorted(candidates))


def evaluate(expr: str) -> Fraction:
    """Exact value of a plain-arithmetic expression."""
    wrapped = LITERAL.sub(lambda m: f"Fraction('{m.group()}')", expr)
    return Fraction(eval(wrapped, {"__builtins__": {}, "Fraction": Fraction}))


def render_operand(value: Fraction) -> str:
    text = format_number(value)
    return f"({text})" if value < 0 else text


def renumber(problem: Problem, old: int, new: int) -> tuple[str, list[str], int] | None:
    """(question, chain lines, answer), or None if a step is non-integer or divides by 0."""
    results: list[Fraction] = []
    lines = []
    for step in problem.steps:
        text = []
        for part in step.parts:
            if isinstance(part, str):
                text.append(part)
            elif part[0] == "q":
                text.append(render_operand(Fraction(new) if part[1] == old else part[1]))
            elif part[0] == "s":
                text.append(render_operand(results[part[1]]))
            else:
                text.append("0" + part[1] if part[1].startswith(".") else part[1])
        expr = "".join(text)
        try:
            value = evaluate(expr)
        except ZeroDivisionError:
            return None
        if value.denominator != 1:
            return None
        # A leading negative operand needs no parentheses: "-4933815*2".
        expr = LEADING_NEGATIVE.sub(r"\1", expr)
        lines.append(f"{expr}={value.numerator}")
        results.append(value)
    question = QUESTION_NUMBER.sub(
        lambda m: str(new) if Fraction(m.group()) == old else m.group(), problem.question
    )
    return question, lines, int(results[problem.final_step])


def draw_variants(problem: Problem, cfg: Config, rng: random.Random,
                  stats: Counter) -> list[str]:
    rows = []
    for _ in range(cfg.variants_per_problem):
        for _ in range(cfg.max_tries):
            old = rng.choice(problem.candidates)
            digits = rng.randint(cfg.min_digits, cfg.max_digits)
            new = rng.randint(10 ** (digits - 1) if digits > 1 else 1, 10 ** digits - 1)
            if new == old:
                continue
            out = renumber(problem, old, new)
            if out is None:
                stats["draw_rejected"] += 1
                continue
            row = format_row(*out)
            if len(row.encode("utf-8")) > cfg.chunk_bytes:
                stats["row_too_long"] += 1
                continue
            rows.append(row)
            stats[f"digits_{digits}"] += 1
            break
        else:
            stats["variant_gave_up"] += 1
    return rows


def serializable_config(cfg: Config) -> dict[str, Any]:
    return {key: (str(value) if isinstance(value, Path) else value)
            for key, value in asdict(cfg).items()}


def build_attrs(cfg: Config, n_rows: int, split: str, stats: Counter) -> dict[str, Any]:
    source = {
        "pool": "gsm_arith",
        "lang": cfg.language,
        "repo_id": "openai/gsm8k",
        "split": split,
        "target_rows": int(n_rows),
        "stats": {k: int(v) for k, v in sorted(stats.items())},
    }
    return {
        "format_version": 1,
        "kind": "text",
        "chunk_bytes": int(cfg.chunk_bytes),
        "embedding_dim": int(cfg.embedding_dim),
        "languages": [cfg.language],
        "physical_order": "shuffled",
        "segment_markers": [SEGMENT_MARKER],
        "language_stats": {cfg.language: {"n_docs": int(n_rows), "n_chunks": int(n_rows)}},
        "language_rows": {cfg.language: int(n_rows)},
        "language_proportions": {cfg.language: 1.0 if n_rows else 0.0},
        "source_manifest": {
            "config": serializable_config(cfg),
            "pools": {},
            "sources": [source],
        },
    }


def write_split(cfg: Config, split: str, rows: list[str], stats: Counter) -> Path:
    split_dir = cfg.output_dir / split
    text_path = split_dir / "text.zarr"
    tmp_path = split_dir / "text.zarr.tmp"
    if text_path.exists() and not cfg.overwrite:
        raise ValueError(f"{text_path} already exists. Use --overwrite to replace it.")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    split_dir.mkdir(parents=True, exist_ok=True)

    chunk_rows = min(cfg.zarr_chunk_rows, max(1, len(rows)))
    root = _create_text_store(tmp_path, n_rows=len(rows), chunk_bytes=cfg.chunk_bytes,
                              embedding_dim=cfg.embedding_dim, chunk_rows=chunk_rows)
    for start in tqdm(range(0, len(rows), chunk_rows), desc=f"Writing {split}"):
        batch = rows[start : start + chunk_rows]
        embeddings = np.zeros((len(batch), cfg.embedding_dim), dtype=np.float32)
        _write_text_rows(root, start, batch, embeddings, 0, cfg.chunk_bytes)
    attrs = build_attrs(cfg, len(rows), split, stats)
    root.attrs.update(attrs)
    del root

    if text_path.exists():
        shutil.rmtree(text_path)
    tmp_path.rename(text_path)
    with open(split_dir / "gsm_arith_manifest.json", "w", encoding="utf-8") as f:
        json.dump(attrs["source_manifest"], f, ensure_ascii=False, indent=2)
        f.write("\n")
    return text_path


def main(cfg: Config) -> None:
    from datasets import load_dataset

    if not 1 <= cfg.min_digits <= cfg.max_digits:
        raise ValueError("need 1 <= min_digits <= max_digits")
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    problems = []
    parse_stats: Counter = Counter()
    for row in dataset:
        parsed = parse_problem(row["question"], row["answer"])
        parse_stats["ok" if isinstance(parsed, Problem) else parsed] += 1
        if isinstance(parsed, Problem):
            problems.append(parsed)
    print("parse:", dict(parse_stats.most_common()))

    rng = random.Random(cfg.seed)
    rng.shuffle(problems)
    splits = {"eval": problems[: cfg.num_eval_problems],
              "train": problems[cfg.num_eval_problems :]}
    for split, split_problems in splits.items():
        stats: Counter = Counter(parse_stats)
        rows = []
        for problem in tqdm(split_problems, desc=f"Renumbering {split}"):
            rows.extend(draw_variants(problem, cfg, rng, stats))
        rng.shuffle(rows)
        lengths = np.array([len(r.encode("utf-8")) for r in rows])
        print(f"{split}: {len(rows):,} rows from {len(split_problems):,} problems; "
              f"bytes p50 {int(np.median(lengths))} / max {lengths.max()}; "
              f"{ {k: v for k, v in stats.items() if k not in parse_stats} }")
        path = write_split(cfg, split, rows, stats)
        print(f"  -> {path}")
    print(f"\nSample row:\n{rows[0]}")


if __name__ == "__main__":
    main(tyro.cli(Config))
