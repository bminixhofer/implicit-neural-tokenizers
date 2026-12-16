#!/usr/bin/env python3
"""Build a deduplicated train/eval set of HuggingFace tokenizers, sorted by likes.

Pipeline (all stages cache to --cache-dir for resumability):
  1. Build a per-language fingerprint corpus by sampling the prepared text.zarr,
     so its language keys are exactly the ones the training sampler sees.
  2. Build an index of all HF Hub models sorted by likes desc.
  3. Force-include one Goldfish tokenizer per training language (monolingual
     anchors; they never surface in a top-N-by-likes scan on their own).
  4. Walk the index, download each tokenizer.json directly, dedup by
     (a) sha256 of the canonical tokenizer JSON and
     (b) sha256 of the per-token bytes produced on the fingerprint corpus,
     until the train and eval budgets are both filled.
  5. Save the rows as a HF DatasetDict (train/test) and optionally push.

Every kept tokenizer carries per-language `tokens_per_byte` and `unk_rate`
measured on the fingerprint corpus (used by the tokfun prep's tokenizer/language coupling).
"""

from __future__ import annotations

import os

# Workers parallelize; tokenizers' own threads would oversubscribe. Set before import.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import hashlib
import json
import random
import time
import traceback
import multiprocessing as mp
import resource
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import tyro
from datasets import Dataset, DatasetDict
from huggingface_hub import hf_hub_url, list_models
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)
from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status
from tokenizers import Tokenizer
from tqdm.auto import tqdm

# download_log.jsonl statuses that are not retried on resume.
TERMINAL_STATUSES = {"ok", "skipped", "duplicate_hash", "duplicate_fingerprint"}

GOLDFISH_AUTHOR = "goldfish-models"
# Goldfish repos are <iso639-3>_<script>_<size>; prefer the most training data.
GOLDFISH_SIZE_ORDER = ("full", "1000mb", "100mb", "10mb", "5mb")
# fineweb-2 language codes whose Goldfish name differs.
GOLDFISH_LANG_ALIASES = {"cmn_Hani": "zho_hans", "yue_Hani": "yue_hant"}


@dataclass
class Config:
    top_n: int = 5000
    """Size of the train split (Goldfish anchors included)."""
    eval_n: int = 500
    """Size of the held-out eval split (the next tokenizers after the train split)."""
    cache_dir: Path = Path("data/upload_top_tokenizers")
    """Directory for all intermediate state (resumable)."""
    text_data_dir: Path = Path("/mnt/disks/persist/multilingual_data")
    """Prepared text.zarr (or its parent) that the fingerprint corpus is sampled from."""
    bytes_per_lang: int = 2000
    """UTF-8 bytes to sample from each training language."""
    seed: int = 0
    """Seed for the fingerprint corpus sample."""
    workers: int = 16
    """Parallelism for the tokenizer downloads."""
    push: bool = False
    """If set, push the resulting dataset to the Hub."""
    repo_name: Optional[str] = None
    """Hub repo to push to. Default: benjamin/tokenizers_top<N>_dedup."""
    scan_all: bool = False
    """Walk the whole index instead of stopping at the budget (counts the dedup total);
    no dataset is assembled."""
    worker_mem_gb: float = 10.0
    """Per-worker address-space cap against runaway encode() allocations. 0 disables."""



def text_zarr_path(data_dir: Path) -> str:
    """Like int.utils._text_zarr_path (inlined to keep worker imports light)."""
    path = str(data_dir)
    return path if path.endswith(".zarr") else os.path.join(path, "text.zarr")


def _trim_to_bytes(text: str, n_bytes: int) -> str:
    """Truncate to at most n_bytes UTF-8 bytes, back off to a char boundary."""
    chunk = text.encode("utf-8")[:n_bytes]
    while chunk:
        try:
            return chunk.decode("utf-8")
        except UnicodeDecodeError:
            chunk = chunk[:-1]
    return ""


def build_fingerprint_corpus(
    cache_dir: Path,
    text_data_dir: Path,
    bytes_per_lang: int,
    seed: int,
) -> list[tuple[str, str]]:
    """Sample `bytes_per_lang` per training language from the (shuffled) text.zarr.

    Returns [(language, text), ...] in the store's language order."""
    fp_path = cache_dir / "fingerprint.jsonl"
    done_path = cache_dir / "fingerprint.done"
    meta_path = cache_dir / "fingerprint_meta.json"
    meta = {
        "text_data_dir": text_zarr_path(text_data_dir),
        "bytes_per_lang": bytes_per_lang,
        "seed": seed,
    }
    if done_path.exists() and fp_path.exists():
        # Every cached hash derives from this corpus: refuse a mismatched one.
        cached_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if cached_meta != meta:
            raise ValueError(
                f"{cache_dir} holds a fingerprint corpus built with {cached_meta or 'unknown settings'}, "
                f"but this run wants {meta}. Use a fresh --cache-dir."
            )
        segments = [(e["lang"], e["text"]) for e in _read_jsonl(fp_path)]
        print(
            f"Fingerprint corpus: {sum(len(t.encode('utf-8')) for _, t in segments)} bytes "
            f"from {len(segments)} languages (cached).",
            flush=True,
        )
        return segments

    import zarr

    root = zarr.open_group(text_zarr_path(text_data_dir), mode="r")
    attrs = dict(root.attrs)
    langs = list(attrs["languages"])
    print(f"Sampling {bytes_per_lang} bytes/language from {len(langs)} languages …", flush=True)

    language_id = np.asarray(root["language_id"][:])
    text_len = np.asarray(root["text_len"][:])
    text_bytes = root["text_bytes"]
    rng = np.random.default_rng(seed)

    segments: list[tuple[str, str]] = []
    for lang_index, lang in enumerate(tqdm(langs, desc="Fingerprint corpus", unit=" lang")):
        rows = np.flatnonzero(language_id == lang_index)
        if len(rows) == 0:
            print(f"  [{lang}] no rows in the store; skipping", flush=True)
            continue
        # Grow the window until it holds enough bytes (or we run out of rows).
        k = 1
        while True:
            k = min(k, len(rows))
            start = int(rng.integers(0, len(rows) - k + 1))
            window = rows[start : start + k]
            total = int(text_len[window].sum())
            if total >= bytes_per_lang or k == len(rows):
                break
            k = min(len(rows), max(k * 2, k + 1 + bytes_per_lang // 1024))
        raw = np.asarray(text_bytes.oindex[window])
        parts = [
            row[: int(length)].tobytes().decode("utf-8")
            for row, length in zip(raw, text_len[window])
        ]
        text = _trim_to_bytes("\n".join(parts), bytes_per_lang)
        if not text:
            print(f"  [{lang}] empty sample; skipping", flush=True)
            continue
        segments.append((lang, text))

    tmp = fp_path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for lang, text in segments:
            f.write(json.dumps({"lang": lang, "text": text}) + "\n")
    os.replace(tmp, fp_path)
    meta_path.write_text(json.dumps(meta))
    done_path.touch()
    total_bytes = sum(len(t.encode("utf-8")) for _, t in segments)
    print(
        f"Fingerprint corpus: {total_bytes} bytes from {len(segments)} languages.",
        flush=True,
    )
    return segments


def build_model_index(cache_dir: Path) -> pd.DataFrame:
    index_path = cache_dir / "model_index.parquet"
    done_path = cache_dir / "model_index.done"
    if done_path.exists() and index_path.exists():
        return pd.read_parquet(index_path)

    print("Listing all HF models sorted by likes …", flush=True)
    rows = []
    for i, m in tqdm(enumerate(list_models(sort="likes", limit=None)), total=None):
        rows.append({
            "id": m.id,
            "likes": int(getattr(m, "likes", 0) or 0),
            "downloads": int(getattr(m, "downloads", 0) or 0),
        })
        if i % 10000 == 0 and i > 0:
            print(f"  …{i} models listed", flush=True)
            pd.DataFrame(rows).to_parquet(cache_dir / "model_index.partial.parquet")
    df = pd.DataFrame(rows)
    tmp = index_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp)
    os.replace(tmp, index_path)
    done_path.touch()
    print(f"Model index: {len(df)} models.", flush=True)
    return df


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _append_jsonl(path: Path, obj: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(obj) + "\n")


def _count_lines(path: Path) -> int:
    """Row count without parsing — these files run to gigabytes."""
    if not path.exists():
        return 0
    with path.open("rb") as f:
        return sum(1 for _ in f)


def _iter_jsonl(path: Path):
    """Stream rows one at a time so only one multi-MB row is ever live."""
    if not path.exists():
        return
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def keep_tokenizer(tok: Tokenizer) -> bool:
    """False drops the tokenizer (BPE with an end-of-word suffix)."""
    model = tok.model
    if type(model).__name__ == "BPE" and getattr(model, "end_of_word_suffix", None):
        return False
    return True


def _fetch_tokenizer_json(
    model_id: str, max_5xx_retries: int = 6, max_transport_retries: int = 5,
) -> str:
    """Fetch tokenizer.json over HTTP; returns the raw JSON string.

    429s retry indefinitely with backoff (honoring Retry-After), 5xx and transport
    errors a bounded number of times.
    """
    url = hf_hub_url(repo_id=model_id, filename="tokenizer.json")
    backoff_attempt = 0
    five_xx_attempts = 0
    transport_attempts = 0
    while True:
        try:
            r = get_session().get(url, headers=build_hf_headers(), timeout=30)
        except Exception:
            transport_attempts += 1
            if transport_attempts > max_transport_retries:
                raise
            time.sleep(random.uniform(0, min(2.0 ** transport_attempts, 30.0)))
            continue
        code = r.status_code
        is_429 = code == 429
        is_5xx = 500 <= code < 600
        if not (is_429 or is_5xx):
            hf_raise_for_status(r)
            return r.text
        if is_5xx:
            five_xx_attempts += 1
            if five_xx_attempts > max_5xx_retries:
                hf_raise_for_status(r)
        retry_after = r.headers.get("Retry-After")
        if retry_after is not None:
            try:
                delay = float(retry_after)
            except ValueError:
                delay = 2.0 ** backoff_attempt
        else:
            delay = 2.0 ** backoff_attempt
        delay = random.uniform(0, max(delay, 1.0))
        delay = min(delay, 60.0)
        time.sleep(delay)
        backoff_attempt = min(backoff_attempt + 1, 6)


def _row_from_tokenizer_json(
    data: dict,
    name: str,
    tok_hash: str,
    source: str,
    stats: "FingerprintStats",
) -> dict:
    # JSON-encode every tokenizer.json field so the dataset round-trip is exact. The
    # metadata columns below must match int.utils.TOKENIZER_META_COLUMNS.
    row = {k: (None if v is None else json.dumps(v)) for k, v in data.items()}
    row["tokenizer_id"] = -1  # assigned at assembly time, once the order is final
    row["tokenizer_name"] = name
    row["hash"] = tok_hash
    row["source"] = source
    row["likes"] = 0  # filled in at assembly time from the model index
    row["normalizer_fingerprint"] = stats.normalizer_hash
    row["lang_tokens_per_byte"] = json.dumps(stats.lang_tokens_per_byte)
    row["lang_unk_rate"] = json.dumps(stats.lang_unk_rate)
    return row


def _canonical_tokenizer_json(data: dict) -> str:
    """JSON dump with inference-only fields (padding/truncation) stripped, so two
    tokenizers that differ only in max_length / pad strategy hash identically."""
    stripped = {k: v for k, v in data.items() if k not in ("padding", "truncation")}
    return json.dumps(stripped, sort_keys=True, ensure_ascii=False)


@dataclass
class FingerprintStats:
    fp_hash: str
    normalizer_hash: str
    byte_ratio: float   # len(normalized bytes) / len(original UTF-8 bytes)
    unk_rate: float     # fraction of normalized bytes covered by aligned UNK spans
    aligned: bool       # True iff every segment aligned
    n_unaligned: int    # number of segments that failed to align
    lang_tokens_per_byte: dict[str, float] = field(default_factory=dict)
    lang_unk_rate: dict[str, float] = field(default_factory=dict)


def _fingerprint_stats(tok: Tokenizer, segments: list[tuple[str, str]]) -> FingerprintStats:
    """Encode the fingerprint corpus one language at a time.

    `fp_hash` hashes the per-token bytes of every segment (same segmentation => same
    hash); `normalizer_hash` hashes the normalized bytes. Per-language tokens/byte
    counts UNK spans at one token per byte (the single-byte fallback of every trie).
    """
    from int.normalization import TokenizerNormalizer
    from int.utils import align_with_unk, tokenizer_unk_id

    tok.no_truncation()
    tok.no_padding()
    normalizer = TokenizerNormalizer.from_tokenizer(tok)
    vocab = tok.get_vocab_bytes()
    # Drop the literal "<unk>" entry so OOV ids read as wildcards during alignment.
    align_vocab = dict(vocab)
    unk_id = tokenizer_unk_id(tok)
    if unk_id is not None:
        align_vocab.pop(unk_id, None)

    token_parts: list[bytes] = []
    normalized_parts: list[bytes] = []
    n_bytes = 0
    n_normalized = 0
    n_unk_bytes = 0
    n_unaligned = 0
    lang_tokens_per_byte: dict[str, float] = {}
    lang_unk_rate: dict[str, float] = {}

    for seg_index, (lang, text) in enumerate(segments):
        ids = tok.encode(text, add_special_tokens=False).ids
        token_parts.append(seg_index.to_bytes(4, "big"))
        for i in ids:
            b = vocab[i]
            token_parts.append(len(b).to_bytes(4, "big"))
            token_parts.append(b)

        normalized = normalizer.apply(text)
        normalized_parts.append(normalized)
        seg_bytes = len(text.encode("utf-8"))
        n_bytes += seg_bytes
        n_normalized += len(normalized)

        alignment = align_with_unk(normalized, ids, align_vocab)
        if alignment is None:
            n_unaligned += 1
            continue
        token_spans, is_unk_list = alignment
        unk_bytes = sum(
            end - start
            for (start, end), is_unk in zip(token_spans, is_unk_list)
            if is_unk
        )
        n_unk_bytes += unk_bytes
        n_tokens = sum(1 for is_unk in is_unk_list if not is_unk) + unk_bytes
        lang_tokens_per_byte[lang] = (n_tokens / seg_bytes) if seg_bytes else 0.0
        lang_unk_rate[lang] = (unk_bytes / len(normalized)) if normalized else 0.0

    return FingerprintStats(
        fp_hash=hashlib.sha256(b"".join(token_parts)).hexdigest(),
        normalizer_hash=hashlib.sha256(b"".join(normalized_parts)).hexdigest(),
        byte_ratio=(n_normalized / n_bytes) if n_bytes else 0.0,
        unk_rate=(n_unk_bytes / n_normalized) if n_normalized else 0.0,
        aligned=n_unaligned == 0,
        n_unaligned=n_unaligned,
        lang_tokens_per_byte=lang_tokens_per_byte,
        lang_unk_rate=lang_unk_rate,
    )


# The fingerprint corpus, set once per worker by _init_worker.
_SEGMENTS: Optional[list[tuple[str, str]]] = None


def _init_worker(segments: list[tuple[str, str]], mem_limit_gb: float) -> None:
    global _SEGMENTS
    _SEGMENTS = segments
    if mem_limit_gb > 0:
        limit = int(mem_limit_gb * 1024 ** 3)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _fetch_one_pooled(task: tuple[str, str]) -> dict:
    model_id, source = task
    return _fetch_one(model_id, _SEGMENTS, source)


def _fetch_one(model_id: str, segments: list[tuple[str, str]], source: str) -> dict:
    """Worker: download + hash. Returns a log entry, with a `_row` payload if kept.

    Goldfish tokenizers (monolingual by construction) skip the byte_ratio / unk_rate
    filters."""
    forced = source == "goldfish"
    try:
        raw = _fetch_tokenizer_json(model_id)
    except (RepositoryNotFoundError, EntryNotFoundError, GatedRepoError) as e:
        return {"id": model_id, "status": "skipped", "reason": type(e).__name__}
    except HfHubHTTPError as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        status = "skipped" if code in (401, 403, 404) else "error"
        return {"id": model_id, "status": status, "reason": f"{type(e).__name__}:{code}"}
    except Exception as e:
        msg = f"{type(e).__name__}: {e}".splitlines()[0][:200]
        return {"id": model_id, "status": "error", "reason": msg}

    # BaseException also catches pyo3 PanicException from malformed JSON.
    try:
        tok = Tokenizer.from_str(raw)
    except BaseException as e:
        msg = f"{type(e).__name__}: {e}".splitlines()[0][:200]
        return {"id": model_id, "status": "skipped", "reason": f"load_failed:{msg}"}

    if tok.get_vocab_size(with_added_tokens=False) <= 0:
        return {"id": model_id, "status": "skipped", "reason": "degenerate_vocab"}

    if not keep_tokenizer(tok):
        return {"id": model_id, "status": "skipped", "reason": "filtered"}

    try:
        data = json.loads(raw)
        del raw
        tok_hash = hashlib.sha256(
            _canonical_tokenizer_json(data).encode("utf-8")
        ).hexdigest()
    except Exception as e:
        return {"id": model_id, "status": "skipped", "reason": f"dump_failed:{type(e).__name__}"}

    try:
        stats = _fingerprint_stats(tok, segments)
    except BaseException as e:
        msg = f"{type(e).__name__}: {e}".splitlines()[0][:200]
        return {
            "id": model_id, "status": "skipped",
            "reason": f"fp_failed:{msg}", "tokenizer_hash": tok_hash,
        }

    common = {
        "tokenizer_hash": tok_hash,
        "fingerprint_hash": stats.fp_hash,
        "byte_ratio": stats.byte_ratio,
        "unk_rate": stats.unk_rate,
    }
    if not stats.aligned:
        return {
            "id": model_id, "status": "skipped",
            "reason": f"not_aligned:{stats.n_unaligned}", **common,
        }
    if not forced and stats.byte_ratio < 0.9:
        return {
            "id": model_id, "status": "skipped",
            "reason": f"low_byte_ratio:{stats.byte_ratio:.3f}", **common,
        }
    if not forced and stats.unk_rate > 0.25:
        return {
            "id": model_id, "status": "skipped",
            "reason": f"high_unk_rate:{stats.unk_rate:.4f}", **common,
        }

    return {
        "id": model_id,
        "_pending": True,  # main thread decides ok / duplicate_*
        **common,
        "_row": _row_from_tokenizer_json(
            data, name=model_id, tok_hash=tok_hash, source=source, stats=stats,
        ),
    }


class DedupState:
    """Tokenizer / fingerprint hash sets shared by the Goldfish and Hub stages."""

    def __init__(self) -> None:
        self.tokenizer_hashes: set[str] = set()
        self.fingerprint_hashes: set[str] = set()

    def seed_from_log(self, log: list[dict]) -> None:
        for entry in log:
            if entry.get("tokenizer_hash"):
                self.tokenizer_hashes.add(entry["tokenizer_hash"])
            if entry.get("fingerprint_hash") and entry["status"] == "ok":
                self.fingerprint_hashes.add(entry["fingerprint_hash"])

    def classify(self, res: dict) -> Optional[str]:
        """Return a duplicate status, or None if the tokenizer is new (and
        register its hashes)."""
        tok_hash = res["tokenizer_hash"]
        fp_hash = res["fingerprint_hash"]
        if tok_hash in self.tokenizer_hashes:
            return "duplicate_hash"
        if fp_hash in self.fingerprint_hashes:
            return "duplicate_fingerprint"
        self.tokenizer_hashes.add(tok_hash)
        self.fingerprint_hashes.add(fp_hash)
        return None


# Recycle workers to bound memory fragmentation from parsing large tokenizer.json files.
WORKER_MAX_TASKS = 25


def _worker_pool(
    workers: int, segments: list[tuple[str, str]], mem_limit_gb: float = 0.0,
) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=max(1, workers),
        mp_context=mp.get_context("forkserver"),
        initializer=_init_worker,
        initargs=(segments, mem_limit_gb),
        max_tasks_per_child=WORKER_MAX_TASKS,
    )


def goldfish_targets(train_langs: list[str]) -> dict[str, str]:
    """Map training language -> Goldfish model id, for every overlapping
    language, taking the variant trained on the most data."""
    tiers: dict[str, dict[str, str]] = {}
    for model in list_models(author=GOLDFISH_AUTHOR, limit=None):
        name = model.id.split("/")[-1]
        lang, _, size = name.rpartition("_")
        if not lang:
            continue
        tiers.setdefault(lang, {})[size] = model.id

    targets: dict[str, str] = {}
    for lang in train_langs:
        key = GOLDFISH_LANG_ALIASES.get(lang, lang.lower())
        sizes = tiers.get(key)
        if not sizes:
            continue
        for size in GOLDFISH_SIZE_ORDER:
            if size in sizes:
                targets[lang] = sizes[size]
                break
    return targets


def fetch_goldfish(
    cache_dir: Path,
    segments: list[tuple[str, str]],
    targets: dict[str, str],
    dedup: DedupState,
    workers: int,
    worker_mem_gb: float,
) -> Path:
    """Download the Goldfish anchors (raises if any fails). Returns the rows' path."""
    log_path = cache_dir / "goldfish_log.jsonl"
    rows_path = cache_dir / "goldfish.jsonl"
    done_path = cache_dir / "goldfish.done"

    if done_path.exists() and rows_path.exists():
        dedup.seed_from_log(_read_jsonl(log_path))
        print(f"Goldfish anchors: {_count_lines(rows_path)} tokenizers (cached).", flush=True)
        return rows_path

    # Not resumable mid-flight: partial state is refetched.
    log_path.unlink(missing_ok=True)
    rows_path.unlink(missing_ok=True)

    print(f"Fetching {len(targets)} Goldfish anchors …", flush=True)
    n_kept = 0
    failures: list[str] = []
    tasks = [(model_id, "goldfish") for model_id in targets.values()]
    langs = list(targets)
    with _worker_pool(workers, segments, worker_mem_gb) as ex:
        for lang, res in tqdm(
            zip(langs, ex.map(_fetch_one_pooled, tasks)),
            total=len(tasks), desc="Goldfish", unit=" tok",
        ):
            if "_pending" not in res:
                failures.append(f"{lang} ({res['id']}): {res['status']}/{res.get('reason')}")
                _append_jsonl(log_path, res)
                continue
            duplicate = dedup.classify(res)
            if duplicate is not None:
                print(f"  [{lang}] {res['id']}: {duplicate}; the Hub scan backfills the slot", flush=True)
                _append_jsonl(log_path, {"id": res["id"], "status": duplicate,
                                         "tokenizer_hash": res["tokenizer_hash"]})
                continue
            _append_jsonl(rows_path, res["_row"])
            _append_jsonl(log_path, {
                "id": res["id"], "status": "ok", "lang": lang,
                "tokenizer_hash": res["tokenizer_hash"],
                "fingerprint_hash": res["fingerprint_hash"],
                "byte_ratio": res.get("byte_ratio"),
                "unk_rate": res.get("unk_rate"),
            })
            n_kept += 1
            del res

    if failures:
        raise RuntimeError(
            f"{len(failures)} Goldfish anchors failed:\n  " + "\n  ".join(failures)
        )

    done_path.touch()
    print(f"Goldfish anchors: {n_kept} tokenizers kept.", flush=True)
    return rows_path


def download_and_dedup(
    cache_dir: Path,
    model_index: pd.DataFrame,
    segments: list[tuple[str, str]],
    n_needed: float,
    dedup: DedupState,
    workers: int,
    worker_mem_gb: float,
) -> Path:
    """Walk the likes-sorted index until `n_needed` unique tokenizers are kept.
    Returns the path to the kept rows (streamed to disk), in scan (= likes) order."""
    log_path = cache_dir / "download_log.jsonl"
    toks_path = cache_dir / "tokenizers.jsonl"

    log = _read_jsonl(log_path)
    seen_status = {e["id"]: e["status"] for e in log}
    dedup.seed_from_log(log)
    n_kept = _count_lines(toks_path)
    print(f"Resume: {len(log)} log entries, {n_kept} kept so far.", flush=True)

    # Fetch a sliding window in parallel but commit in submission order, so the
    # highest-liked of two duplicates wins.
    model_iter = iter(model_index["id"].tolist())
    scanned = 0
    progress = tqdm(total=len(model_index), unit="model", desc="scan", smoothing=0)
    batch_size = max(1, workers) * 4

    def commit(res: dict) -> None:
        nonlocal n_kept
        model_id = res["id"]
        if "_pending" in res:
            duplicate = dedup.classify(res)
            if duplicate is not None:
                entry = {
                    "id": model_id, "status": duplicate,
                    "tokenizer_hash": res["tokenizer_hash"],
                    "fingerprint_hash": res["fingerprint_hash"],
                }
            else:
                _append_jsonl(toks_path, res["_row"])
                entry = {
                    "id": model_id, "status": "ok",
                    "tokenizer_hash": res["tokenizer_hash"],
                    "fingerprint_hash": res["fingerprint_hash"],
                    "byte_ratio": res.get("byte_ratio"),
                    "unk_rate": res.get("unk_rate"),
                }
                n_kept += 1
                progress.set_postfix(kept=n_kept, refresh=False)
                if n_kept % 10 == 0 or n_kept <= 20:
                    progress.write(f"  [{n_kept}/{n_needed}] kept {model_id}")
        else:
            entry = res
        _append_jsonl(log_path, entry)
        seen_status[model_id] = entry["status"]

    in_flight: deque = deque()  # (model_id, future), oldest first
    requeue: deque = deque()    # ids to re-submit after a pool restart
    exhausted = False
    # After a worker dies, retry the in-flight tasks one at a time to find the culprit.
    serial = False

    while n_kept < n_needed and not (exhausted and not in_flight and not requeue):
        ex = _worker_pool(workers, segments, worker_mem_gb)
        awaiting: Optional[str] = None  # the id whose result we are blocked on
        try:
            def submit_next() -> bool:
                """Re-submit a requeued id, else pull from model_iter until we
                either submit a real fetch or exhaust the index."""
                nonlocal scanned, exhausted
                if requeue:
                    model_id = requeue.popleft()
                    in_flight.append((model_id, ex.submit(_fetch_one_pooled, (model_id, "hub"))))
                    return True
                for model_id in model_iter:
                    scanned += 1
                    progress.update(1)
                    if model_id.startswith(f"{GOLDFISH_AUTHOR}/"):
                        continue  # force-included by language, never by likes
                    if seen_status.get(model_id) in TERMINAL_STATUSES:
                        continue
                    in_flight.append((model_id, ex.submit(_fetch_one_pooled, (model_id, "hub"))))
                    return True
                exhausted = True
                return False

            while len(in_flight) < (1 if serial else batch_size):
                if n_kept >= n_needed or not submit_next():
                    break

            while in_flight and n_kept < n_needed:
                awaiting, fut = in_flight.popleft()
                try:
                    res = fut.result()
                except BrokenProcessPool:
                    raise
                except Exception as e:
                    res = {"id": awaiting, "status": "error",
                           "reason": f"{type(e).__name__}: {e}"[:200]}
                commit(res)
                awaiting = None
                del res, fut
                if serial and not requeue:
                    serial = False  # queue drained cleanly, go back to batching
                while len(in_flight) < (1 if serial else batch_size):
                    if n_kept >= n_needed or not submit_next():
                        break
        except BrokenProcessPool:
            # A worker died mid-task (the memory cap: Rust aborts on allocation failure).
            lost = ([awaiting] if awaiting else []) + [mid for mid, _ in in_flight]
            if serial and awaiting:
                commit({"id": awaiting, "status": "skipped", "reason": "worker_died"})
                print(f"  dropped {awaiting}: killed a worker (hit --worker-mem-gb)", flush=True)
                lost = lost[1:]
            else:
                print(f"  worker died; re-running {len(lost)} in-flight fetches "
                      f"one at a time to identify the culprit", flush=True)
                serial = True
            in_flight.clear()
            requeue.extendleft(reversed(lost))
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    progress.close()
    print(f"Done scanning. Kept {n_kept} tokenizers after scanning {scanned} models.", flush=True)
    return toks_path


def _align_columns(*splits: list[dict]) -> None:
    """Fill missing keys with None so both splits share one schema."""
    columns: list[str] = []
    for rows in splits:
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
    for rows in splits:
        for row in rows:
            for key in columns:
                row.setdefault(key, None)


def assemble_and_push(
    goldfish_path: Path,
    hub_path: Path,
    model_index: pd.DataFrame,
    repo_name: str,
    top_n: int,
    eval_n: int,
    push: bool,
) -> DatasetDict:
    """Train = the Goldfish anchors plus the top hub tokenizers, sorted by likes;
    eval = the next hub tokenizers, numbered on from top_n."""
    from int.utils import NORMALIZER_CONFIG, assign_normalizer_ids

    n_goldfish = _count_lines(goldfish_path)
    n_hub = _count_lines(hub_path)
    n_train_hub = top_n - n_goldfish
    if n_hub < n_train_hub + eval_n:
        raise RuntimeError(
            f"only {n_hub} hub tokenizers available, need "
            f"{n_train_hub} (train) + {eval_n} (eval); lower --top-n/--eval-n"
        )

    goldfish_rows = list(_iter_jsonl(goldfish_path))
    hub_rows = []
    for i, row in enumerate(_iter_jsonl(hub_path)):
        if i >= n_train_hub + eval_n:
            break
        hub_rows.append(row)

    # Sort by likes desc, ties by index position (the Hub's own order).
    wanted = {row["tokenizer_name"] for row in goldfish_rows + hub_rows}
    n_models = len(model_index)
    position: dict[str, int] = {}
    likes: dict[str, int] = {}
    for i, (model_id, n_likes) in enumerate(zip(model_index["id"], model_index["likes"])):
        if model_id in wanted:
            position[model_id] = i
            likes[model_id] = int(n_likes)

    def rank(row: dict) -> tuple[int, int]:
        name = row["tokenizer_name"]
        return (-likes.get(name, 0), position.get(name, n_models))

    train_rows = goldfish_rows + hub_rows[:n_train_hub]
    train_rows.sort(key=rank)
    eval_rows = hub_rows[n_train_hub : n_train_hub + eval_n]

    for i, row in enumerate(train_rows):
        row["tokenizer_id"] = i
    for i, row in enumerate(eval_rows):
        row["tokenizer_id"] = top_n + i
    for row in train_rows + eval_rows:
        row["likes"] = likes.get(row["tokenizer_name"], 0)

    _align_columns(train_rows, eval_rows)
    n_goldfish = sum(1 for r in train_rows if r["source"] == "goldfish")
    eval_ids = f"ids {top_n}..{top_n + len(eval_rows) - 1}" if eval_rows else "disabled"
    print(
        f"Assembling: train={len(train_rows)} ({n_goldfish} Goldfish), "
        f"eval={len(eval_rows)} ({eval_ids}).",
        flush=True,
    )
    splits = {"train": Dataset.from_list(train_rows)}
    if eval_rows:
        splits["test"] = Dataset.from_list(eval_rows)

    # The global normalizer id space, pushed as its own dataset config.
    normalizer_rows = assign_normalizer_ids(train_rows + eval_rows)
    normalizer_ds = Dataset.from_list(normalizer_rows)
    print(
        f"Normalizer registry: {len(normalizer_rows)} unique normalizers over "
        f"{len(train_rows) + len(eval_rows)} tokenizers.",
        flush=True,
    )

    ds = DatasetDict(splits)
    if push:
        print(f"Pushing to {repo_name} …", flush=True)
        ds.push_to_hub(repo_name, private=True)
        normalizer_ds.push_to_hub(repo_name, config_name=NORMALIZER_CONFIG, private=True)
    else:
        print(f"--push not set; skipping upload. Would push to {repo_name}.", flush=True)
    return ds


def main(cfg: Config) -> None:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    repo_name = cfg.repo_name or f"benjamin/tokenizers_top{cfg.top_n}_dedup"

    segments = build_fingerprint_corpus(
        cfg.cache_dir, cfg.text_data_dir, cfg.bytes_per_lang, cfg.seed,
    )
    model_index = build_model_index(cfg.cache_dir)
    active = (model_index["likes"] > 0) | (model_index["downloads"] > 0)
    print(f"Index: {int(active.sum())}/{len(model_index)} models with likes>0 or downloads>0.", flush=True)
    model_index = model_index[active].reset_index(drop=True)

    dedup = DedupState()
    targets = goldfish_targets([lang for lang, _ in segments])
    print(
        f"Goldfish: {len(targets)}/{len(segments)} training languages covered.",
        flush=True,
    )
    if len(targets) > cfg.top_n:
        raise ValueError(
            f"--top-n={cfg.top_n} is smaller than the {len(targets)} Goldfish "
            f"anchors required to cover the training languages"
        )
    goldfish_path = fetch_goldfish(
        cfg.cache_dir, segments, targets, dedup, cfg.workers, cfg.worker_mem_gb,
    )
    n_goldfish = _count_lines(goldfish_path)

    hub_path = download_and_dedup(
        cfg.cache_dir,
        model_index,
        segments,
        float("inf") if cfg.scan_all else cfg.top_n - n_goldfish + cfg.eval_n,
        dedup,
        cfg.workers,
        cfg.worker_mem_gb,
    )
    if cfg.scan_all:
        return
    assemble_and_push(
        goldfish_path, hub_path, model_index, repo_name, cfg.top_n, cfg.eval_n, cfg.push,
    )


if __name__ == "__main__":
    try:
        main(tyro.cli(Config))
    except KeyboardInterrupt:
        print("Interrupted.", flush=True)
    except Exception:
        traceback.print_exc()
        raise
