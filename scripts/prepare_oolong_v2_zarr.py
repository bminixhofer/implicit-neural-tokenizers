"""Prepare an OOLONG-synth *counting* SFT dataset from the official validated
example pools (github.com/abertsch72/oolong), with foreign-language distractor
text (FineWeb-2, default Thai) mixed into every instance line. Each pool is split
per label into disjoint train and eval pools.

Differences from the official generator:
* rows are limited in UTF-8 bytes (``context_bytes``), distractors included;
* one template is drawn per context, ``compare`` draws one label pair;
* the 2% share margin also applies to ``least_common`` (answers must be unique);
* answers are bare payloads after ``Answer: ``; the format clauses are dropped;
* with distractors, the description gets one sentence about the filler text.

Example:
  python scripts/prepare_oolong_v2_zarr.py --context-bytes 65536 --distractor-bytes 2048 \\
      --distractor-chunks 8 --questions-per-row 10 --datasets spam trec_coarse imdb agnews \\
      negation yahoo formality multinli metaphors app_reviews
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import random
import shutil
import sys
import unicodedata
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import ftfy
import numpy as np
import tyro
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from prepare_text_zarr import FTFY_CONFIG, _create_text_store, _write_text_rows


PROMPT_START = "Prompt: "
PROMPT_END = "\n\n"
QUESTION_START = "Question: "
QUESTION_END = "\n\n"
ANSWER_START = "Answer: "
EMBEDDING_DIM = 768
EVAL_SEED_OFFSET = 1_000_000
MAX_ZARR_CHUNK_BYTES = 32 * 1024 * 1024
WORKER_CHUNKSIZE = 8

# Official utils.sample_random_dates / generate_skewed_user_ids.
DATE_START = dt.date(2022, 2, 16)
DATE_END = dt.date(2025, 6, 21)
HEAVY_USER_FRACTION = 0.1
HEAVY_USER_MASS = 0.8
USER_ID_MIN, USER_ID_MAX = 10_000, 99_999
SHARE_MARGIN = 0.02  # official minimum label-share gap for a comparison
LINE_OVERHEAD = len("Date: Feb 16, 2022 || User: 12345 || Instance: \n")
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]


def format_sft_row(*, prompt: str, question: str, answer: str) -> str:
    text = (
        f"{PROMPT_START}{prompt.strip()}{PROMPT_END}"
        f"{QUESTION_START}{question.strip()}{QUESTION_END}"
        f"{ANSWER_START}{answer.strip()}"
    )
    return ftfy.fix_text(text, config=FTFY_CONFIG)


def resolved_num_workers(cfg) -> int:
    if cfg.num_workers:
        return cfg.num_workers
    return min(8, max(1, (os.cpu_count() or 2) - 1))


def bytes_tag(n_bytes: int) -> str:
    return f"{n_bytes // 1024}kb" if n_bytes % 1024 == 0 else f"{n_bytes}b"


def byte_len(text: str) -> int:
    return len(text.encode("utf-8"))


def format_date(date: dt.date) -> str:
    return f"{MONTH_NAMES[date.month - 1][:3]} {date.day:02d}, {date.year}"


def clean_text(text: str, max_bytes: int) -> str | None:
    """One-line text (newlines delimit instances), or None if empty or too long."""
    text = ftfy.fix_text(str(text), config=FTFY_CONFIG)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or len(text.encode("utf-8")) > max_bytes:
        return None
    return text


class IllPosed(Exception):
    """The drawn parameters have no unique answer; redraw."""


def unique_top(counts: Counter, rank: int = 0) -> Any:
    """Key at ``rank`` of counts desc, or IllPosed if that rank is tied."""
    ranked = counts.most_common()
    if len(ranked) <= rank:
        raise IllPosed
    if rank > 0 and ranked[rank - 1][1] == ranked[rank][1]:
        raise IllPosed
    if rank + 1 < len(ranked) and ranked[rank][1] == ranked[rank + 1][1]:
        raise IllPosed
    return ranked[rank][0]


def fit_count(
    probe: Callable[[int], int],
    *,
    low: int,
    max_count: int,
    target: int,
    minimum: int,
) -> int:
    """Largest count in [low, max_count] with probe(count) <= target, for a
    monotone, near-affine probe (doubling bracket, then regula falsi)."""
    cache: dict[int, int] = {}

    def value(count: int) -> int:
        if count not in cache:
            cache[count] = probe(count)
        return cache[count]

    if value(low) > target:
        raise RuntimeError(f"{low} instances already need {cache[low]} bytes > {target}")
    high = min(max(32, low), max_count)
    while value(high) <= target and high < max_count:
        if cache[high] >= minimum:
            return high
        low = high
        high = min(high * 2, max_count)
    if value(high) <= target:
        if cache[high] < minimum:
            raise RuntimeError(
                f"the whole {max_count}-instance stream only reaches {cache[high]} "
                f"bytes, under the {minimum}-byte floor"
            )
        return high

    step = 0
    while high - low > 1:
        span = cache[high] - cache[low]
        if step % 3 == 2 or span <= 0:
            mid = (low + high) // 2
        else:
            mid = low + int((high - low) * (target - cache[low]) / span)
        mid = min(max(mid, low + 1), high - 1)
        if value(mid) <= target:
            if cache[mid] >= minimum:
                return mid
            low = mid
        else:
            high = mid
        step += 1
    return low


@dataclass
class SplitStats:
    regenerated: int = 0
    rejected_questions: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, meta: dict[str, Any]) -> None:
        self.rows.append({
            **{key: meta[key] for key in ("dataset", "bytes", "num_examples", "template", "answer_type")},
            "num_questions": meta.get("num_questions", 1),
        })

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    def counts(self, key: str) -> dict[str, int]:
        return dict(sorted(Counter(str(row[key]) for row in self.rows).items()))

    def as_dict(self) -> dict[str, Any]:
        def summary(values: list[int]) -> dict[str, float]:
            values = values or [0]
            return {"min": min(values), "max": max(values), "mean": sum(values) / len(values)}

        return {
            "n_rows": self.n_rows,
            "dataset_rows": self.counts("dataset"),
            "template_rows": self.counts("template"),
            "answer_type_rows": self.counts("answer_type"),
            "regenerated": int(self.regenerated),
            "rejected_questions": int(self.rejected_questions),
            "bytes": summary([row["bytes"] for row in self.rows]),
            "num_questions": summary([row["num_questions"] for row in self.rows]),
            "num_examples": summary([row["num_examples"] for row in self.rows]),
            "num_examples_by_dataset": {
                name: summary([row["num_examples"] for row in self.rows if row["dataset"] == name])
                for name in sorted(set(row["dataset"] for row in self.rows))
            },
        }


DEFAULT_OUTPUT_ROOT = Path("/mnt/disks/persist")
DEFAULT_ASSETS_DIR = DEFAULT_OUTPUT_ROOT / "oolong_v2_assets"
ZARR_LANGUAGE = "eng_Latn"  # rl_language in the training config must match

OOLONG_COMMIT = "0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c"
VALIDATED_URL = (
    "https://raw.githubusercontent.com/abertsch72/oolong/"
    f"{OOLONG_COMMIT}/src/data_gen/oolong-synth/validated_data/{{name}}_validated.jsonl"
)
FW2_REPO = "HuggingFaceFW/fineweb-2"
LANGUAGE_NAMES = {"tha_Thai": "Thai"}

Split = Literal["train", "eval"]


def language_name(lang: str) -> str:
    return LANGUAGE_NAMES.get(lang, lang)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    labels: tuple[str, ...]  # official label_map order
    description: str  # official specific_text of get_desc


def quoted(labels: tuple[str, ...]) -> str:
    return ", ".join(f"'{label}'" for label in labels)


TREC_LABELS = (
    "abbreviation", "entity", "description and abstract concept",
    "human being", "location", "numeric value",
)
AGNEWS_LABELS = ("World", "Sports", "Business", "Sci/Tech")
YAHOO_LABELS = (
    "Society & Culture", "Science & Mathematics", "Health", "Education & Reference",
    "Computers & Internet", "Sports", "Business & Finance", "Entertainment & Music",
    "Family & Relationships", "Politics & Government",
)
MULTINLI_LABELS = ("entailment", "neutral", "contradiction")

DATASETS: dict[str, DatasetSpec] = {
    "spam": DatasetSpec(
        name="spam",
        labels=("ham", "spam"),
        description=(
            "text messages, one per line. Each text message can be classified "
            "as spam or ham (i.e., not spam)."
        ),
    ),
    "trec_coarse": DatasetSpec(
        name="trec_coarse",
        labels=TREC_LABELS,
        description=(
            "general-knowledge questions, one per line. Each question has an "
            f"answer that can be described as one of {len(TREC_LABELS)} "
            f"categories: {quoted(TREC_LABELS)}."
        ),
    ),
    # The eight official training datasets (datasets_loader.py).
    "imdb": DatasetSpec(
        name="imdb",
        labels=("negative", "positive"),
        description=(
            "movie reviews, one per line. Each review has a sentiment that can be "
            "classified as either 'positive' or 'negative.' There are no neutral reviews."
        ),
    ),
    "agnews": DatasetSpec(
        name="agnews",
        labels=AGNEWS_LABELS,
        description=(
            "short news articles, one per line. Each article consists of a headline "
            "and a lead sentence. The topic of each article can be classified into "
            f"one of {len(AGNEWS_LABELS)} categories: {quoted(AGNEWS_LABELS)}."
        ),
    ),
    "negation": DatasetSpec(
        name="negation",
        labels=("True", "False"),
        description=(
            "sentences, one per line. Each sentence makes a single claim; the claim "
            "can be classified as true or false."
        ),
    ),
    "yahoo": DatasetSpec(
        name="yahoo",
        labels=YAHOO_LABELS,
        description=(
            "Yahoo Answers questions, one per line. Each line consists of the title "
            "and body text of the question. The topic of each question can be "
            f"classified into one of {len(YAHOO_LABELS)} categories: {quoted(YAHOO_LABELS)}."
        ),
    ),
    "formality": DatasetSpec(
        name="formality",
        labels=("formal", "informal"),
        description=(
            "sentences, one per line. Each sentence can be classified as informal or "
            "formal; there are no neutral-style sentences, so each sentence must be "
            "given one of these two descriptions."
        ),
    ),
    "multinli": DatasetSpec(
        name="multinli",
        labels=MULTINLI_LABELS,
        description=(
            'pairs of sentences, one pair per line. On each line, the two sentences are '
            'separated by the marker " -> ". The relationship of the claims in the second '
            'sentence to the claims in the first sentence can be classified as one of the '
            f'following {len(MULTINLI_LABELS)} types of relationships: {quoted(MULTINLI_LABELS)}.'
        ),
    ),
    "metaphors": DatasetSpec(
        name="metaphors",
        labels=("correct", "incorrect"),
        description=(
            'pairs of sentences, one per line. On each line, the first sentence contains '
            'a metaphorical statement and the second sentence (separated by " <--> ") '
            'contains a candidate literal interpretation of the statement. The literal '
            'interpretation can be classified as either correct or incorrect.'
        ),
    ),
    "app_reviews": DatasetSpec(
        name="app_reviews",
        labels=("negative", "positive"),
        description=(
            "reviews of software applications, one per line. Each review can be "
            "classified as positive or negative; there are no neutral reviews."
        ),
    ),
}
DATASET_NAMES: tuple[str, ...] = ("spam", "trec_coarse")  # OOLONG's validation datasets
MIX_DATASET_NAMES: tuple[str, ...] = tuple(DATASETS)

TEMPLATES: tuple[str, ...] = ("most_common", "least_common", "compare", "count")


@dataclass
class Config:
    context_bytes: int = 32768
    """Row size limit in UTF-8 bytes (= the padded zarr row width)."""
    output_dir: Path | None = None
    """Output dir for train/ and eval/. None -> DEFAULT_OUTPUT_ROOT/<name>_sft."""
    datasets: tuple[str, ...] = DATASET_NAMES
    num_train: int = 20_000
    num_eval: int = 2_000
    questions_per_context: int = 1
    questions_per_row: int = 1
    """Max distinct question/answer blocks per row (fewer if the context admits fewer)."""
    templates: tuple[str, ...] = TEMPLATES
    distractor_lang: str | None = "tha_Thai"
    """FineWeb-2 config of the distractor text. None -> plain rows."""
    distractor_bytes: int = 256
    """Distractor UTF-8 bytes per instance."""
    distractor_chunks: int = 1
    """Interleave snippet and example text in this many chunks each; 1 = prefix."""
    distractor_pool_docs: int = 10_000
    """FineWeb-2 docs in the distractor pool (even docs train, odd docs eval)."""
    eval_distractors: Split = "eval"
    """Distractor pool half of the eval rows."""
    eval_tag: str = ""
    """Suffix of the name, for a separate eval resample."""
    assets_dir: Path = DEFAULT_ASSETS_DIR
    validated_dir: Path | None = None
    """``validated_data`` dir of a local OOLONG checkout. None -> fetch from GitHub."""
    validated_only: bool = True
    """Keep only rows with best_guess_score == 1 (the official loader keeps all)."""
    eval_pool_fraction: float = 0.2
    max_text_bytes: int = 2000
    length_slack: int = 1024
    """How far below context_bytes a row may land."""
    question_reserve: int = 512
    """Bytes kept free per question/answer block."""
    zarr_chunk_rows: int | None = None
    seed: int = 42
    max_attempts: int = 100
    max_question_attempts: int = 500
    num_workers: int = 0
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.zarr_chunk_rows is None:
            self.zarr_chunk_rows = max(
                1, min(1024, MAX_ZARR_CHUNK_BYTES // self.chunk_bytes)
            )
        if self.output_dir is None:
            self.output_dir = DEFAULT_OUTPUT_ROOT / f"{self.name}_sft"

    @property
    def chunk_bytes(self) -> int:
        return self.context_bytes

    @property
    def min_bytes(self) -> int:
        # Extra question blocks may be absent, so their reserve lowers the floor.
        return self.context_bytes - self.length_slack - self.extra_question_reserve

    @property
    def extra_question_reserve(self) -> int:
        return self.question_reserve * (self.questions_per_row - 1)

    @property
    def context_target(self) -> int:
        return self.context_bytes - self.question_reserve - self.extra_question_reserve

    @property
    def tag(self) -> str:
        return bytes_tag(self.context_bytes)

    @property
    def pool_tag(self) -> str:
        return pool_tag(self.distractor_lang, self.distractor_bytes,
                        self.distractor_chunks, self.questions_per_row, self.datasets,
                        self.eval_distractors, self.eval_tag)

    @property
    def name(self) -> str:
        return f"{self.pool_tag}_{self.tag}"


DEFAULT_DISTRACTOR_BYTES = 256


def pool_tag(distractor_lang: str | None, distractor_bytes: int = DEFAULT_DISTRACTOR_BYTES,
             chunks: int = 1, questions_per_row: int = 1,
             datasets: tuple[str, ...] = DATASET_NAMES,
             eval_distractors: Split = "eval", eval_tag: str = "") -> str:
    """Variant name, e.g. ``oolong_v2_tha2048_n8_q10_mix10``; names the data dir,
    the eval parquet dir and the lm-eval group."""
    if distractor_lang is None:
        suffix = "plain"
    else:
        suffix = distractor_lang.split("_")[0]
        if distractor_bytes != DEFAULT_DISTRACTOR_BYTES:
            suffix += str(distractor_bytes)
        if chunks > 1:
            suffix += f"_n{chunks}"
    if questions_per_row > 1:
        suffix += f"_q{questions_per_row}"
    if tuple(datasets) == MIX_DATASET_NAMES:
        suffix += f"_mix{len(datasets)}"
    elif tuple(datasets) != DATASET_NAMES:
        suffix += "_" + "-".join(datasets)
    if eval_distractors == "train":
        suffix += "_trainnoise"
    if eval_tag:
        suffix += f"_{eval_tag}"
    return f"oolong_v2_{suffix}"


def validate_config(cfg: Config) -> None:
    if cfg.num_train == 0 and cfg.num_eval == 0:
        raise ValueError("at least one split must contain rows")
    unknown = [name for name in cfg.datasets if name not in DATASETS]
    if unknown or not cfg.datasets:
        raise ValueError(f"unknown datasets {unknown}; known: {list(DATASETS)}")
    unknown = [t for t in cfg.templates if t not in TEMPLATES]
    if unknown or not cfg.templates:
        raise ValueError(f"unknown templates {unknown}; known: {list(TEMPLATES)}")
    if cfg.min_bytes <= 0 or cfg.context_target <= 0:
        raise ValueError(
            f"empty byte range: context_bytes {cfg.context_bytes}, slack "
            f"{cfg.length_slack}, question_reserve {cfg.question_reserve}"
        )
    if cfg.questions_per_context < 1:
        raise ValueError("questions_per_context must be >= 1")
    if cfg.questions_per_row < 1:
        raise ValueError("questions_per_row must be >= 1")
    if cfg.distractor_lang is not None and cfg.distractor_bytes <= 0:
        raise ValueError("distractor_bytes must be > 0 when distractor_lang is set")
    if cfg.distractor_chunks < 1:
        raise ValueError("distractor_chunks must be >= 1")
    if cfg.distractor_chunks > 1 and cfg.distractor_lang is None:
        raise ValueError("distractor_chunks > 1 needs a distractor_lang")
    if not 0.0 < cfg.eval_pool_fraction < 1.0:
        raise ValueError("eval_pool_fraction must be in (0, 1)")
    if cfg.chunk_bytes > np.iinfo(np.uint32).max:
        raise ValueError("context_bytes must fit in uint32 text_len")


def validated_path(cfg: Config, name: str) -> Path:
    filename = f"{name}_validated.jsonl"
    if cfg.validated_dir is not None:
        path = cfg.validated_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    path = cfg.assets_dir / "validated_data" / filename
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = VALIDATED_URL.format(name=name)
        print(f"fetching {url}")
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def load_validated(cfg: Config, name: str) -> list[tuple[str, str]]:
    spec = DATASETS[name]
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    with open(validated_path(cfg, name), encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if cfg.validated_only and int(row["best_guess_score"]) != 1:
                continue
            label = str(row["label"])
            if label not in spec.labels:
                raise ValueError(f"{name}: unexpected label {label!r}")
            text = clean_text(row["input"], cfg.max_text_bytes)
            if text is None or text in seen:
                continue
            seen.add(text)
            rows.append((text, label))
    return rows


def split_pool(
    rows: list[tuple[str, str]], labels: tuple[str, ...], fraction: float, seed: int
) -> dict[Split, dict[str, list[str]]]:
    by_label: dict[str, list[str]] = {label: [] for label in labels}
    for text, label in rows:
        by_label[label].append(text)
    pools: dict[Split, dict[str, list[str]]] = {"train": {}, "eval": {}}
    for label, texts in by_label.items():
        rng = random.Random(f"{seed}:{label}")
        rng.shuffle(texts)
        n_eval = max(1, round(fraction * len(texts)))
        if len(texts) - n_eval < 1:
            raise ValueError(f"label {label!r} has {len(texts)} examples; too few to split")
        pools["eval"][label] = texts[:n_eval]
        pools["train"][label] = texts[n_eval:]
    return pools


def load_pools(cfg: Config) -> dict[str, dict[Split, dict[str, list[str]]]]:
    """dataset -> split -> label -> texts."""
    return {
        name: split_pool(load_validated(cfg, name), DATASETS[name].labels,
                         cfg.eval_pool_fraction, cfg.seed)
        for name in cfg.datasets
    }


def distractor_pool_path(cfg: Config) -> Path:
    return cfg.assets_dir / f"distractors_{cfg.distractor_lang}_{cfg.distractor_pool_docs}.jsonl"


DISTRACTOR_DOC_MIN_BYTES = 1024
DISTRACTOR_DOC_MAX_BYTES = 4096


def cut_to_bytes(text: str, max_bytes: int) -> str:
    if byte_len(text) <= max_bytes:
        return text
    total = 0
    for i, char in enumerate(text):
        total += len(char.encode("utf-8"))
        if total > max_bytes:
            return text[:i]
    return text


def ensure_distractor_pool(cfg: Config) -> Path | None:
    if cfg.distractor_lang is None:
        return None
    path = distractor_pool_path(cfg)
    if path.is_file():
        return path
    from datasets import load_dataset

    print(f"building distractor pool {path} from {FW2_REPO}/{cfg.distractor_lang}")
    stream = load_dataset(FW2_REPO, name=cfg.distractor_lang, split="train", streaming=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    n_docs = 0
    with open(tmp, "w", encoding="utf-8") as f, tqdm(total=cfg.distractor_pool_docs, desc="distractor docs") as bar:
        for row in stream:
            text = clean_text(row["text"], DISTRACTOR_DOC_MAX_BYTES * 8)
            if text is None or byte_len(text) < DISTRACTOR_DOC_MIN_BYTES:
                continue
            f.write(json.dumps(cut_to_bytes(text, DISTRACTOR_DOC_MAX_BYTES), ensure_ascii=False) + "\n")
            n_docs += 1
            bar.update(1)
            if n_docs >= cfg.distractor_pool_docs:
                break
    if n_docs < cfg.distractor_pool_docs:
        tmp.unlink()
        raise RuntimeError(f"only {n_docs} usable documents in {FW2_REPO}/{cfg.distractor_lang}")
    tmp.rename(path)
    return path


def load_distractors(cfg: Config, split: Split) -> list[str]:
    if cfg.distractor_lang is None:
        return []
    path = distractor_pool_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run ensure_distractor_pool first")
    keep = 0 if split == "train" else 1
    with open(path, encoding="utf-8") as f:
        docs = [json.loads(line) for i, line in enumerate(f) if i % 2 == keep]
    if not docs:
        raise ValueError(f"{path} holds no documents for {split}")
    return docs


def draw_snippet(rng: random.Random, docs: list[str], n_bytes: int) -> str:
    doc = docs[rng.randrange(len(docs))]
    # Thai is 3 bytes/char, so this start range keeps most snippets full length.
    max_start = max(0, len(doc) - n_bytes // 3)
    snippet = cut_to_bytes(doc[rng.randint(0, max_start):], n_bytes).strip()
    return snippet or cut_to_bytes(doc, n_bytes).strip()


@dataclass
class Assets:
    split: Split
    pools: dict[str, dict[str, list[str]]]
    distractors: list[str]
    expected_instances: dict[str, int]
    """Sizes the heavy-user set, which must be fixed before the length search."""

    def spec(self, dataset: str) -> DatasetSpec:
        return DATASETS[dataset]


def load_assets(cfg: Config, split: Split) -> Assets:
    pools = {name: split_pools[split] for name, split_pools in load_pools(cfg).items()}
    distractor_overhead = cfg.distractor_bytes + cfg.distractor_chunks if cfg.distractor_lang else 0
    expected = {}
    for name, pool in pools.items():
        texts = [text for label_texts in pool.values() for text in label_texts]
        mean_bytes = sum(byte_len(text) for text in texts) / len(texts)
        expected[name] = max(
            1, int(cfg.context_target / (mean_bytes + LINE_OVERHEAD + distractor_overhead))
        )
    return Assets(
        split=split,
        pools=pools,
        distractors=load_distractors(cfg, cfg.eval_distractors if split == "eval" else split),
        expected_instances=expected,
    )


@dataclass(frozen=True)
class Instance:
    text: str
    label: str
    user: str
    date: dt.date
    distractor: str


@dataclass
class ContextDraw:
    """A context minus its length: ``instances(n)`` is a prefix of ``instances(n + 1)``."""

    dataset: str
    label_probs: dict[str, float]
    heavy_users: list[str]
    stream_seed: int


def draw_context(dataset: str, assets: Assets, rng: random.Random) -> ContextDraw:
    spec = assets.spec(dataset)
    # Official example_constructor.construct_context.
    temperature = rng.randint(2, 6)
    scores = [rng.randint(1, 30) ** (1 / temperature) for _ in spec.labels]
    peak = max(scores)
    weights = [np.exp(score - peak) for score in scores]
    total = sum(weights)
    n_heavy = max(1, int(HEAVY_USER_FRACTION * assets.expected_instances[dataset]))
    heavy = rng.sample(range(USER_ID_MIN, USER_ID_MAX + 1), n_heavy)
    return ContextDraw(
        dataset=dataset,
        label_probs={label: w / total for label, w in zip(spec.labels, weights)},
        heavy_users=[str(user) for user in heavy],
        stream_seed=rng.randrange(2**63),
    )


def build_instances(draw: ContextDraw, assets: Assets, cfg: Config, n: int) -> list[Instance]:
    rng = random.Random(draw.stream_seed)
    pool = assets.pools[draw.dataset]
    labels = list(draw.label_probs)
    probs = [draw.label_probs[label] for label in labels]
    order = {label: rng.sample(range(len(pool[label])), len(pool[label])) for label in labels}
    cursor = {label: 0 for label in labels}
    n_days = (DATE_END - DATE_START).days
    heavy = set(draw.heavy_users)
    instances: list[Instance] = []
    for _ in range(n):
        label = rng.choices(labels, probs)[0]
        texts = pool[label]
        text = texts[order[label][cursor[label] % len(texts)]]
        cursor[label] += 1
        if rng.random() < HEAVY_USER_MASS:
            user = rng.choice(draw.heavy_users)
        else:
            user = str(rng.randint(USER_ID_MIN, USER_ID_MAX))
            while user in heavy:
                user = str(rng.randint(USER_ID_MIN, USER_ID_MAX))
        date = DATE_START + dt.timedelta(days=rng.randint(0, n_days))
        distractor = (
            draw_snippet(rng, assets.distractors, cfg.distractor_bytes)
            if assets.distractors else ""
        )
        instances.append(Instance(text=text, label=label, user=user, date=date, distractor=distractor))
    return instances


THAI_LEADING_VOWELS = "เแโใไ"


def grapheme_safe_cut(text: str, i: int) -> int:
    """Move cut ``i`` off a combining mark and before a Thai leading vowel."""
    while 0 < i < len(text) and unicodedata.category(text[i]).startswith("M"):
        i += 1
    if 0 < i < len(text) and text[i - 1] in THAI_LEADING_VOWELS:
        i -= 1
    return i


def split_distractor(snippet: str, n: int) -> list[str]:
    """Up to ``n`` byte-balanced chunks, cut at a nearby space, else grapheme-safe."""
    if n <= 1:
        return [snippet] if snippet else []
    lengths = np.cumsum([len(c.encode("utf-8")) for c in snippet])
    spaces = [i for i, c in enumerate(snippet) if c == " "]
    tolerance = len(snippet) / n / 2
    cuts = set()
    for k in range(1, n):
        i = int(np.searchsorted(lengths, lengths[-1] * k / n))
        near = [s for s in spaces if abs(s - i) <= tolerance]
        cuts.add(min(near, key=lambda s: abs(s - i)) if near else grapheme_safe_cut(snippet, i))
    bounds = [0, *sorted(cuts), len(snippet)]
    return [c for c in (snippet[a:b].strip() for a, b in zip(bounds, bounds[1:])) if c]


def split_words(text: str, n: int) -> list[str]:
    words = text.split(" ")
    bounds = np.linspace(0, len(words), max(1, min(n, len(words))) + 1).round().astype(int)
    return [" ".join(words[a:b]) for a, b in zip(bounds, bounds[1:]) if b > a]


def interleave_distractor(distractor: str, text: str, chunks: int) -> str:
    """``thai_1 eng_1 ... thai_N eng_N`` with N = min(chunks, words of text)."""
    text_parts = split_words(text, chunks)
    parts = zip_longest(split_distractor(distractor, len(text_parts)), text_parts, fillvalue="")
    return " ".join(p for pair in parts for p in pair if p)


def format_instance(instance: Instance, chunks: int = 1) -> str:
    body = instance.text
    if instance.distractor:
        body = interleave_distractor(instance.distractor, body, chunks)
    return f"Date: {format_date(instance.date)} || User: {instance.user} || Instance: {body}"


def filler_note(cfg: Config) -> str:
    placement = "is interleaved with" if cfg.distractor_chunks > 1 else "begins with"
    return (
        f" Each line's instance {placement} unrelated filler text in "
        f"{language_name(cfg.distractor_lang)} that carries no information about the label."
    )


def description(spec: DatasetSpec, cfg: Config) -> str:
    if cfg.distractor_lang is None:
        return spec.description
    return spec.description + filler_note(cfg)


def general_desc(spec: DatasetSpec, cfg: Config, num_examples: int, intro: bool) -> str:
    """Official ``EvalDataset.get_general_desc``, verbatim."""
    start = "The following" if intro else "Recall: the preceding"
    return (
        f"{start} lines contain {num_examples} {description(spec, cfg)}\n\n"
        f"You will be asked to answer questions about the aggregate label "
        f"statistics across all {num_examples} examples in this dataset. Do not "
        f"try to guess, estimate, or approximate the result. Calculate the exact "
        f"answer given these datapoints.\n\n"
    )


def format_prompt(spec: DatasetSpec, cfg: Config, instances: list[Instance]) -> str:
    """Official ``EvalContextWindow.get_prompt``."""
    n = len(instances)
    body = "".join(format_instance(inst, cfg.distractor_chunks) + "\n" for inst in instances)
    return (general_desc(spec, cfg, n, intro=True) + body
            + general_desc(spec, cfg, n, intro=False))


@dataclass(frozen=True)
class Question:
    template: str
    text: str
    answer: str
    answer_type: str  # label | comparison | number


def label_counts(instances: list[Instance], labels: tuple[str, ...]) -> Counter:
    counts = Counter({label: 0 for label in labels})
    counts.update(inst.label for inst in instances)
    return counts


def make_question(
    rng: random.Random, instances: list[Instance], labels: tuple[str, ...], templates: tuple[str, ...]
) -> Question:
    """One question of the official CountingTasks group."""
    counts = label_counts(instances, labels)
    total = sum(counts.values())
    if total == 0:
        raise IllPosed
    share = {label: counts[label] / total for label in labels}
    label_list = ", ".join(labels)
    scope = "In the above data"
    template = rng.choice(templates)
    if template == "most_common":
        answer = unique_top(counts)
        runner_up = max(share[label] for label in labels if label != answer)
        if share[answer] - runner_up <= SHARE_MARGIN:
            raise IllPosed
        text = f"{scope}, which of the labels is the most common? The labels are: {label_list}."
        return Question(template, text, answer, "label")
    if template == "least_common":
        least = Counter({label: -count for label, count in counts.items()})
        answer = unique_top(least)
        runner_up = min(share[label] for label in labels if label != answer)
        if runner_up - share[answer] <= SHARE_MARGIN:
            raise IllPosed
        text = f"{scope}, which of the labels is the least common? The labels are: {label_list}."
        return Question(template, text, answer, "label")
    if template == "compare":
        a, b = rng.sample(list(labels), 2)
        if counts[a] != counts[b] and abs(share[a] - share[b]) <= SHARE_MARGIN:
            raise IllPosed
        text = (
            f"{scope}, is label '{a}' more common, less common, or the same "
            f"frequency as label '{b}'? Answer with 'more', 'less', or 'same'."
        )
        answer = "more" if counts[a] > counts[b] else "less" if counts[a] < counts[b] else "same"
        return Question(template, text, answer, "comparison")
    label = rng.choice(labels)
    text = f"{scope}, how many data points should be classified as label '{label}'?"
    return Question(template, text, str(counts[label]), "number")


def draw_question(
    rng: random.Random,
    instances: list[Instance],
    labels: tuple[str, ...],
    cfg: Config,
    seen: set[str],
) -> tuple[Question | None, int]:
    rejected = 0
    for _ in range(cfg.max_question_attempts):
        try:
            question = make_question(rng, instances, labels, cfg.templates)
        except IllPosed:
            rejected += 1
            continue
        if question.text in seen:
            rejected += 1
            continue
        seen.add(question.text)
        return question, rejected
    return None, rejected


def draw_questions(
    rng: random.Random,
    instances: list[Instance],
    labels: tuple[str, ...],
    cfg: Config,
    seen: set[str],
    n: int,
) -> tuple[list[Question], int]:
    """Up to ``n`` distinct questions (a 2-label dataset admits at most 6), at least one."""
    questions: list[Question] = []
    rejected = 0
    for _ in range(n):
        question, n_rejected = draw_question(rng, instances, labels, cfg, seen)
        rejected += n_rejected
        if question is None:
            break
        questions.append(question)
    if not questions:
        raise RuntimeError(
            f"no well-posed question after {cfg.max_question_attempts} draws over "
            f"{len(instances)} instances -- raise context_bytes"
        )
    return questions, rejected


def format_sft_rows(prompt: str, questions: list[Question]) -> str:
    blocks = "".join(
        f"{QUESTION_END}{QUESTION_START}{q.text.strip()}{QUESTION_END}{ANSWER_START}{q.answer.strip()}"
        for q in questions
    )
    return ftfy.fix_text(f"{PROMPT_START}{prompt.strip()}{blocks}", config=FTFY_CONFIG)


def expected_row_tail(questions: list[Question]) -> str:
    """Must survive ftfy verbatim so the RL markers cut where the generator put them."""
    return "".join(
        f"{QUESTION_END}{QUESTION_START}{q.text}{QUESTION_END}{ANSWER_START}{q.answer}"
        for q in questions
    )


MAX_INSTANCES = 200_000


def fit_context(draw: ContextDraw, assets: Assets, cfg: Config) -> tuple[list[Instance], str]:
    spec = assets.spec(draw.dataset)
    cache: dict[int, tuple[list[Instance], str]] = {}

    def probe(count: int) -> int:
        instances = build_instances(draw, assets, cfg, count)
        prompt = format_prompt(spec, cfg, instances)
        cache[count] = (instances, prompt)
        return byte_len(format_sft_row(prompt=prompt, question="", answer=""))

    count = fit_count(
        probe, low=2, max_count=MAX_INSTANCES, target=cfg.context_target, minimum=cfg.min_bytes
    )
    return cache[count]


@dataclass
class RowResult:
    text: str
    meta: dict[str, Any]


@dataclass
class ItemResult:
    rows: list[RowResult]
    regenerated: int
    rejected_questions: int


def generate_item(
    dataset: str, item_seed: int, n_questions: int, cfg: Config, assets: Assets
) -> ItemResult:
    spec = assets.spec(dataset)
    regenerated = 0
    for attempt in range(cfg.max_attempts):
        rng = random.Random(item_seed + attempt)
        draw = draw_context(dataset, assets, rng)
        instances, prompt = fit_context(draw, assets, cfg)
        rows: list[RowResult] = []
        rejected = 0
        seen: set[str] = set()
        for _ in range(n_questions):
            questions, n_rejected = draw_questions(
                rng, instances, spec.labels, cfg, seen, cfg.questions_per_row
            )
            rejected += n_rejected
            text = format_sft_rows(prompt, questions)
            expected = expected_row_tail(questions)
            if not text.endswith(expected):
                raise RuntimeError(
                    f"question/answer blocks changed under normalization: "
                    f"{text[-len(expected):]!r}"
                )
            # The RL segmenter cuts at these markers, so none may occur in the prompt.
            if (text.count(QUESTION_END + QUESTION_START) != len(questions)
                    or text.count(QUESTION_END + ANSWER_START) != len(questions)):
                raise RuntimeError("question/answer marker occurs inside the prompt")
            n_bytes = byte_len(text)
            if not cfg.min_bytes <= n_bytes <= cfg.context_bytes:
                rows = []
                break
            first = questions[0]
            rows.append(RowResult(text=text, meta={
                "dataset": dataset,
                "bytes": n_bytes,
                "prompt_bytes": byte_len(prompt),
                "distractor_bytes": sum(byte_len(inst.distractor) for inst in instances),
                "num_examples": len(instances),
                "label_counts": dict(label_counts(instances, spec.labels)),
                "template": first.template,
                "question": first.text,
                "answer": first.answer,
                "answer_type": first.answer_type,
                "num_questions": len(questions),
                "questions": [asdict(q) for q in questions],
            }))
        if rows:
            return ItemResult(rows=rows, regenerated=regenerated, rejected_questions=rejected)
        regenerated += 1
    raise RuntimeError(
        f"could not generate a valid {dataset} context after {cfg.max_attempts} "
        f"attempts (want {cfg.min_bytes}..{cfg.context_bytes} bytes); raise "
        "question_reserve if rows overshoot"
    )


Item = tuple[str, int, int]  # (dataset, item_seed, n_questions)

WORKER_CFG: Config | None = None
WORKER_ASSETS: Assets | None = None


def init_generation_worker(cfg: Config, split: Split) -> None:
    global WORKER_CFG, WORKER_ASSETS
    WORKER_CFG = cfg
    WORKER_ASSETS = load_assets(cfg, split)


def generate_item_worker(item: Item) -> ItemResult:
    if WORKER_CFG is None or WORKER_ASSETS is None:
        raise RuntimeError("generation worker was not initialized")
    dataset, item_seed, n_questions = item
    return generate_item(dataset, item_seed, n_questions, WORKER_CFG, WORKER_ASSETS)


def generate_items(
    cfg: Config, split: Split, items: list[Item], assets: Assets | None = None
) -> Iterator[ItemResult]:
    if resolved_num_workers(cfg) <= 1:
        assets = assets or load_assets(cfg, split)
        for dataset, item_seed, n_questions in items:
            yield generate_item(dataset, item_seed, n_questions, cfg, assets)
        return

    executor = ProcessPoolExecutor(
        max_workers=resolved_num_workers(cfg),
        initializer=init_generation_worker,
        initargs=(cfg, split),
    )
    try:
        yield from executor.map(generate_item_worker, items, chunksize=WORKER_CHUNKSIZE)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def item_schedule(cfg: Config, n_rows: int, rng: random.Random) -> list[Item]:
    """Contexts round-robin over the datasets, trimmed to exactly n_rows rows."""
    items: list[Item] = []
    remaining = n_rows
    while remaining > 0:
        dataset = cfg.datasets[len(items) % len(cfg.datasets)]
        n_questions = min(cfg.questions_per_context, remaining)
        items.append((dataset, rng.randrange(2**63), n_questions))
        remaining -= n_questions
    rng.shuffle(items)
    return items


def serializable_config(cfg: Config) -> dict[str, Any]:
    return {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in asdict(cfg).items()
    }


def build_attrs(cfg: Config, split: Split, stats: SplitStats) -> dict[str, Any]:
    stats_dict = stats.as_dict()
    pools = load_pools(cfg)
    source = {
        "pool": f"{cfg.pool_tag}_sft",
        "lang": ZARR_LANGUAGE,
        "split": split,
        "oolong_commit": OOLONG_COMMIT,
        "validated_only": cfg.validated_only,
        "datasets": {
            name: {
                "validated_file": str(validated_path(cfg, name)),
                "labels": list(DATASETS[name].labels),
                "pool_sizes": {label: len(texts) for label, texts in pools[name][split].items()},
            }
            for name in cfg.datasets
        },
        "templates": list(cfg.templates),
        "distractor": {
            "lang": cfg.distractor_lang,
            "bytes_per_instance": int(cfg.distractor_bytes) if cfg.distractor_lang else 0,
            "chunks": int(cfg.distractor_chunks),
            "pool": str(distractor_pool_path(cfg)) if cfg.distractor_lang else None,
        },
        "questions_per_context": int(cfg.questions_per_context),
        "questions_per_row": int(cfg.questions_per_row),
        "date_range": [DATE_START.isoformat(), DATE_END.isoformat()],
        "heavy_user_fraction": HEAVY_USER_FRACTION,
        "share_margin": SHARE_MARGIN,
        "target_rows": int(stats.n_rows),
        "context_bytes": int(cfg.context_bytes),
        "context_tag": cfg.tag,
        "min_bytes": int(cfg.min_bytes),
        "dataset_rows": stats_dict["dataset_rows"],
    }
    return {
        "format_version": 1,
        "kind": "text",
        "chunk_bytes": int(cfg.chunk_bytes),
        "embedding_dim": EMBEDDING_DIM,
        "languages": [ZARR_LANGUAGE],
        "physical_order": "generated_task_mixed",
        "language_stats": {
            ZARR_LANGUAGE: {
                "n_docs": int(stats.n_rows),
                "n_chunks": int(stats.n_rows),
                "dataset_rows": stats_dict["dataset_rows"],
                "regenerated": int(stats.regenerated),
            }
        },
        "language_rows": {ZARR_LANGUAGE: int(stats.n_rows)},
        "language_proportions": {ZARR_LANGUAGE: 1.0 if stats.n_rows else 0.0},
        "source_manifest": {
            "config": serializable_config(cfg),
            "pools": {},
            "sources": [source],
            "stats": stats_dict,
        },
    }


MANIFEST_NAME = "oolong_v2_manifest.json"


def write_manifest(split_dir: Path, manifest: dict[str, Any]) -> None:
    with open(split_dir / MANIFEST_NAME, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_split(
    cfg: Config, split: Split, n_rows: int, split_seed: int, assets: Assets | None = None
) -> Path | None:
    if n_rows == 0:
        return None

    split_dir = cfg.output_dir / split
    text_path = split_dir / "text.zarr"
    tmp_path = split_dir / "text.zarr.tmp"
    if text_path.exists() and not cfg.overwrite:
        raise ValueError(f"{text_path} already exists. Use --overwrite to replace it.")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    split_dir.mkdir(parents=True, exist_ok=True)

    batch_rows = min(cfg.zarr_chunk_rows, n_rows)
    root = _create_text_store(
        tmp_path,
        n_rows=n_rows,
        chunk_bytes=cfg.chunk_bytes,
        embedding_dim=EMBEDDING_DIM,
        chunk_rows=batch_rows,
    )

    rng = random.Random(split_seed)
    items = item_schedule(cfg, n_rows, rng)
    stats = SplitStats()
    write_cursor = 0
    batch_texts: list[str] = []
    meta_file = open(split_dir / "rows.jsonl", "w", encoding="utf-8")

    def flush() -> None:
        nonlocal write_cursor
        if not batch_texts:
            return
        embeddings = np.zeros((len(batch_texts), EMBEDDING_DIM), dtype=np.float32)
        _write_text_rows(
            root, write_cursor, batch_texts, embeddings, [0] * len(batch_texts), cfg.chunk_bytes
        )
        write_cursor += len(batch_texts)
        batch_texts.clear()

    progress = tqdm(
        desc=f"Generating {split} ({resolved_num_workers(cfg)} workers)", total=n_rows
    )
    for item_index, result in enumerate(generate_items(cfg, split, items, assets)):
        stats.regenerated += int(result.regenerated)
        stats.rejected_questions += int(result.rejected_questions)
        for row in result.rows:
            stats.add(row.meta)
            meta_file.write(json.dumps(
                {"row": stats.n_rows - 1, "context": item_index, **row.meta}, ensure_ascii=False
            ) + "\n")
            batch_texts.append(row.text)
            if len(batch_texts) >= batch_rows:
                flush()
            progress.update(1)
    flush()
    progress.close()
    meta_file.close()
    if stats.n_rows != n_rows:
        raise RuntimeError(f"wrote {stats.n_rows} rows, expected {n_rows}")

    attrs = build_attrs(cfg, split, stats)
    root.attrs.update(attrs)
    del root

    if text_path.exists():
        shutil.rmtree(text_path)
    tmp_path.rename(text_path)
    write_manifest(split_dir, attrs["source_manifest"])
    print(f"Saved {stats.n_rows:,} {split} rows to {text_path}")
    print(json.dumps(stats.as_dict(), ensure_ascii=False, indent=2))
    return text_path


def main(cfg: Config) -> None:
    validate_config(cfg)
    distractor = (
        f"{cfg.distractor_bytes} B of {cfg.distractor_lang} per instance"
        if cfg.distractor_lang else "none"
    )
    print(
        f"{cfg.name}: {cfg.min_bytes}..{cfg.context_bytes} byte rows "
        f"(context target {cfg.context_target}), datasets {list(cfg.datasets)}, "
        f"templates {list(cfg.templates)}, distractors {distractor} -> {cfg.output_dir}"
    )
    # Fetch / build the shared assets once, before any worker starts.
    for name in cfg.datasets:
        validated_path(cfg, name)
    ensure_distractor_pool(cfg)
    write_split(cfg, "train", cfg.num_train, cfg.seed)
    write_split(cfg, "eval", cfg.num_eval, cfg.seed + EVAL_SEED_OFFSET)


if __name__ == "__main__":
    main(tyro.cli(Config))
