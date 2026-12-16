"""Build `words.zarr`: synthetic word streams per language of the text corpus.

Word candidates come from Kaikki/Wiktextract (falling back to words seen in the text),
weighted by smoothed substring frequency in the text corpus; spaces are inserted at
each language's observed whitespace rate.
"""
from __future__ import annotations

import gzip
import json
import shutil
import sys
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import ftfy
import numpy as np
import orjson
import pycountry
import regex
import tyro
import zarr
from daachorse import CharwiseDoubleArrayAhoCorasick
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_text_zarr import (  # noqa: E402
    FTFY_CONFIG,
    _create_text_store,
    _write_text_rows,
    bytes_to_chunks,
)

KAIKKI_URL = "https://kaikki.org/dictionary/raw-wiktextract-data.jsonl.gz"
BAD_KAIKKI_TAGS = frozenset({
    "archaic",
    "obsolete",
    "reconstructed",
    "romanization",
})
WORD_RE = regex.compile(r"[\p{L}\p{M}\p{N}_][\p{L}\p{M}\p{N}_'’-]*")


@dataclass
class Config:
    text_data_dir: Path = Path("/mnt/disks/persist/multilingual_data")
    output_dir: Path = Path("/mnt/disks/persist/multilingual_words")
    total_bytes: int = 5_000_000_000
    """Raw synthetic word-stream bytes to generate."""
    kaikki_path: str = ""
    """Path to raw-wiktextract-data.jsonl(.gz). Empty downloads/caches it."""
    kaikki_cache_dir: Path = Path("/mnt/disks/persist/kaikki")
    kaikki_decompressed_path: Path = Path("/dev/shm/raw-wiktextract-data.jsonl")
    """Decompressed Kaikki JSONL cache used for parallel parsing."""
    kaikki_num_workers: int = 0
    """Parallel workers for Kaikki parsing. 0 uses min(scan_num_workers, 16)."""
    kaikki_task_bytes: int = 32 * 1024 * 1024
    """Approximate bytes per Kaikki parsing task."""
    substring_num_workers: int = 0
    """Parallel workers for substring counting. 0 uses min(scan_num_workers, 8)."""
    substring_task_rows: int = 131072
    """Rows per substring-counting task (large, to amortize per-language automaton builds)."""
    substring_block_rows: int = 131072
    """Rows read from Zarr per substring block."""
    table_num_workers: int = 0
    """Parallel workers for word-table construction. 0 uses min(scan_num_workers, 8)."""
    batch_size: int = 1024
    zarr_chunk_rows: int = 1024
    word_alpha: float = 0.3
    laplace: float = 1.0
    seed: int = 42
    max_word_bytes: int = 128
    scan_num_workers: int = 0
    """Parallel workers for text scans. 0 uses 64."""
    scan_block_rows: int = 1024
    """Rows read from Zarr per worker block."""
    scan_task_rows: int = 1024
    """Rows per multiprocessing task."""
    overwrite: bool = False
    shuffle: bool = True
    """Row-shuffle the store before finalizing (physical_order=shuffled)."""
    shuffle_seed: int = 0


def validate_config(cfg: Config) -> None:
    if cfg.total_bytes < 0:
        raise ValueError("total_bytes must be non-negative")
    if cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if cfg.zarr_chunk_rows <= 0:
        raise ValueError("zarr_chunk_rows must be positive")
    if cfg.batch_size % cfg.zarr_chunk_rows != 0:
        raise ValueError("batch_size must be a multiple of zarr_chunk_rows")
    if cfg.word_alpha < 0:
        raise ValueError("word_alpha must be non-negative")
    if cfg.laplace < 0:
        raise ValueError("laplace must be non-negative")
    if cfg.max_word_bytes <= 0:
        raise ValueError("max_word_bytes must be positive")
    if cfg.scan_num_workers < 0:
        raise ValueError("scan_num_workers must be non-negative")
    if cfg.scan_block_rows <= 0:
        raise ValueError("scan_block_rows must be positive")
    if cfg.scan_task_rows <= 0:
        raise ValueError("scan_task_rows must be positive")
    if cfg.kaikki_num_workers < 0:
        raise ValueError("kaikki_num_workers must be non-negative")
    if cfg.substring_num_workers < 0:
        raise ValueError("substring_num_workers must be non-negative")
    if cfg.substring_task_rows <= 0:
        raise ValueError("substring_task_rows must be positive")
    if cfg.substring_block_rows <= 0:
        raise ValueError("substring_block_rows must be positive")
    if cfg.table_num_workers < 0:
        raise ValueError("table_num_workers must be non-negative")
    if cfg.kaikki_task_bytes <= 0:
        raise ValueError("kaikki_task_bytes must be positive")


def resolve_scan_workers(n_workers: int) -> int:
    if n_workers == 0:
        return 64
    return n_workers


def resolve_kaikki_workers(n_workers: int, scan_workers: int) -> int:
    if n_workers == 0:
        return max(1, min(scan_workers, 16))
    return n_workers


def resolve_substring_workers(n_workers: int, scan_workers: int) -> int:
    if n_workers == 0:
        return max(1, min(scan_workers, 8))
    return n_workers


def resolve_table_workers(n_workers: int, scan_workers: int) -> int:
    if n_workers == 0:
        return max(1, min(scan_workers, 8))
    return n_workers


def _text_zarr_path(data_dir: Path) -> Path:
    if str(data_dir).endswith(".zarr"):
        return data_dir
    return data_dir / "text.zarr"


def _language_rows_from_attrs(attrs: dict, languages: list[str], n_rows: int) -> dict[str, int]:
    if "language_rows" in attrs:
        return {lang: int(attrs["language_rows"].get(lang, 0)) for lang in languages}
    if "language_stats" in attrs:
        rows = {
            lang: int(attrs["language_stats"].get(lang, {}).get("n_chunks", 0))
            for lang in languages
        }
        if sum(rows.values()) > 0:
            return rows
    raise ValueError("Text Zarr is missing language split metadata.")


def load_text_language_manifest(text_data_dir: Path) -> tuple[Path, dict, list[str], dict[str, int]]:
    zarr_path = _text_zarr_path(text_data_dir)
    root = zarr.open_group(str(zarr_path), mode="r")
    attrs = dict(root.attrs)
    if attrs.get("format_version") != 1:
        raise ValueError(f"Unsupported text Zarr format_version={attrs.get('format_version')!r}")
    languages = list(attrs["languages"])
    rows = _language_rows_from_attrs(attrs, languages, int(root["text_len"].shape[0]))
    return zarr_path, attrs, languages, rows


def iso639_3_to_1(code3: str) -> str | None:
    try:
        lang = pycountry.languages.get(alpha_3=code3)
    except KeyError:
        lang = None
    return getattr(lang, "alpha_2", None) if lang is not None else None


def kaikki_codes_for_language(lang: str) -> set[str]:
    base = lang.split("_", 1)[0]
    codes = {base}
    if len(base) == 3:
        alpha2 = iso639_3_to_1(base)
        if alpha2:
            codes.add(alpha2)
    return codes


def code_languages_from_attrs(attrs: dict) -> set[str]:
    """Languages drawn from the code pool (some Stack names, e.g. `lua`, are also ISO 639-3 codes)."""
    return {src["lang"] for src in attrs["source_manifest"]["sources"] if src["pool"] == "code"}


def clean_word(word: str, max_word_bytes: int) -> str | None:
    if regex.search(r"\s|\p{C}", str(word)):
        return None
    word = ftfy.fix_text(str(word), config=FTFY_CONFIG).strip()
    if not word or regex.search(r"\s|\p{C}", word):
        return None
    if len(word.encode("utf-8")) > max_word_bytes:
        return None
    return word


def extract_words(text: str, max_word_bytes: int) -> list[str]:
    out = []
    for match in WORD_RE.finditer(text):
        word = clean_word(match.group(0), max_word_bytes)
        if word is not None:
            out.append(word)
    return out


def row_ranges(n_rows: int, task_rows: int) -> list[tuple[int, int]]:
    return [
        (start, min(start + task_rows, n_rows))
        for start in range(0, n_rows, task_rows)
    ]


def bounded_parallel_map(pool, submit_args, fn, max_pending: int, progress_desc: str):
    """Yield process-pool results while keeping only a bounded pending set."""
    total = len(submit_args)
    submit_args = iter(submit_args)
    pending = set()
    for _ in range(max_pending):
        try:
            args = next(submit_args)
        except StopIteration:
            break
        pending.add(pool.submit(fn, *args))
    with tqdm(total=total, desc=progress_desc, unit="task") as bar:
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                yield fut.result()
                bar.update(1)
                try:
                    args = next(submit_args)
                except StopIteration:
                    continue
                pending.add(pool.submit(fn, *args))


def _scan_candidate_range(
    text_zarr_path: str,
    languages: list[str],
    max_word_bytes: int,
    fallback_languages: set[str] | None,
    start: int,
    end: int,
    block_rows: int,
) -> tuple[dict[int, Counter], list[int], list[int]]:
    root = zarr.open_group(text_zarr_path, mode="r")
    local_counts: dict[int, Counter] = defaultdict(Counter)
    byte_totals = [0 for _ in languages]
    whitespace_totals = [0 for _ in languages]
    language_ids = root["language_id"]
    text_bytes = root["text_bytes"]
    text_len = root["text_len"]

    for block_start in range(start, end, block_rows):
        block_end = min(block_start + block_rows, end)
        lang_block = np.asarray(language_ids[block_start:block_end])
        len_block = np.asarray(text_len[block_start:block_end])
        bytes_block = np.asarray(text_bytes[block_start:block_end])
        for row_idx, (lang_id_raw, n_raw) in enumerate(zip(lang_block, len_block)):
            lang_id = int(lang_id_raw)
            if lang_id < 0 or lang_id >= len(languages):
                continue
            n = int(n_raw)
            raw = bytes_block[row_idx, :n].tobytes()
            text = raw.decode("utf-8")
            byte_totals[lang_id] += len(raw)
            whitespace_totals[lang_id] += sum(
                len(ch.encode("utf-8")) for ch in text if ch.isspace()
            )
            if fallback_languages is None or languages[lang_id] in fallback_languages:
                local_counts[lang_id].update(extract_words(text, max_word_bytes))
    return dict(local_counts), byte_totals, whitespace_totals


def _merge_candidate_scan_result(
    languages: list[str],
    counts: dict[str, Counter],
    byte_totals: dict[str, int],
    whitespace_totals: dict[str, int],
    result: tuple[dict[int, Counter], list[int], list[int]],
) -> None:
    local_counts, local_bytes, local_whitespace = result
    for lang_id, counter in local_counts.items():
        counts[languages[lang_id]].update(counter)
    for lang_id, lang in enumerate(languages):
        byte_totals[lang] += int(local_bytes[lang_id])
        whitespace_totals[lang] += int(local_whitespace[lang_id])


def scan_text_fallback_candidates_and_stats(
    text_zarr_path: Path,
    languages: list[str],
    max_word_bytes: int,
    fallback_languages: set[str] | None = None,
    num_workers: int = 1,
    block_rows: int = 1024,
    task_rows: int = 65536,
) -> tuple[dict[str, Counter], dict[str, float], dict[str, int]]:
    root = zarr.open_group(str(text_zarr_path), mode="r")
    counts = {lang: Counter() for lang in languages}
    byte_totals = {lang: 0 for lang in languages}
    whitespace_totals = {lang: 0 for lang in languages}
    text_len = root["text_len"]
    tasks = row_ranges(int(text_len.shape[0]), task_rows)
    path = str(text_zarr_path)
    num_workers = max(1, int(num_workers))

    if num_workers == 1:
        iterator = (
            _scan_candidate_range(
                path, languages, max_word_bytes, fallback_languages,
                start, end, block_rows,
            )
            for start, end in tasks
        )
        for result in tqdm(iterator, total=len(tasks), desc="Scanning text candidates/stats", unit="task"):
            _merge_candidate_scan_result(
                languages, counts, byte_totals, whitespace_totals, result,
            )
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            submit_args = [
                (
                    path, languages, max_word_bytes, fallback_languages,
                    start, end, block_rows,
                )
                for start, end in tasks
            ]
            for result in bounded_parallel_map(
                pool,
                submit_args,
                    _scan_candidate_range,
                max_pending=max(num_workers * 2, 1),
                progress_desc="Scanning text candidates/stats",
            ):
                _merge_candidate_scan_result(
                    languages, counts, byte_totals, whitespace_totals, result,
                )

    whitespace_ratio = {
        lang: (whitespace_totals[lang] / byte_totals[lang] if byte_totals[lang] else 0.0)
        for lang in languages
    }
    return counts, whitespace_ratio, byte_totals


def build_candidate_sets(
    languages: list[str],
    fallback_counts: dict[str, Counter],
    kaikki_words: dict[str, set[str]],
) -> tuple[dict[str, set[str]], dict[str, str]]:
    candidates_by_lang = {}
    source_by_lang = {}
    for lang in languages:
        candidates = set(kaikki_words.get(lang) or ())
        source = "kaikki"
        if not candidates:
            candidates = set(fallback_counts[lang])
            source = "text"
        if not candidates:
            raise ValueError(f"No word candidates for language {lang}")
        candidates_by_lang[lang] = candidates
        source_by_lang[lang] = source
    return candidates_by_lang, source_by_lang


_SUBSTRING_WORKER_STATE = {}
_PARENT_SUBSTRING_CANDIDATES = None


def _init_substring_worker(
    text_zarr_path: str,
    languages: list[str],
    candidates_by_lang: dict[str, set[str]] | None,
) -> None:
    if candidates_by_lang is None:
        candidates_by_lang = _PARENT_SUBSTRING_CANDIDATES
    if candidates_by_lang is None:
        raise ValueError("substring worker candidates were not initialized")
    _SUBSTRING_WORKER_STATE.clear()
    _SUBSTRING_WORKER_STATE.update({
        "text_zarr_path": text_zarr_path,
        "languages": languages,
        "candidates_by_lang": candidates_by_lang,
        "current_lang": None,
        "current_words": [],
        "automaton": None,
    })


def _substring_worker_range(start: int, end: int, block_rows: int) -> dict[int, Counter]:
    state = _SUBSTRING_WORKER_STATE
    root = zarr.open_group(state["text_zarr_path"], mode="r")
    languages: list[str] = state["languages"]
    candidates_by_lang: dict[str, set[str]] = state["candidates_by_lang"]
    counts: dict[int, Counter] = defaultdict(Counter)
    language_ids = root["language_id"]
    text_bytes = root["text_bytes"]
    text_len = root["text_len"]

    for block_start in range(start, end, block_rows):
        block_end = min(block_start + block_rows, end)
        lang_block = np.asarray(language_ids[block_start:block_end])
        len_block = np.asarray(text_len[block_start:block_end])
        bytes_block = np.asarray(text_bytes[block_start:block_end])
        # Group rows by language so the automaton is not rebuilt for every row of the
        # shuffled store.
        for row_idx in np.argsort(lang_block, kind="stable"):
            lang_id = int(lang_block[row_idx])
            n_raw = len_block[row_idx]
            if lang_id < 0 or lang_id >= len(languages):
                continue
            lang = languages[lang_id]
            if lang != state["current_lang"]:
                state["current_lang"] = lang
                state["current_words"] = sorted(candidates_by_lang[lang])
                state["automaton"] = (
                    CharwiseDoubleArrayAhoCorasick(state["current_words"])
                    if state["current_words"] else None
                )
            automaton = state["automaton"]
            if automaton is None:
                continue
            n = int(n_raw)
            raw = bytes_block[row_idx, :n].tobytes()
            text = raw.decode("utf-8")
            words = state["current_words"]
            for _, _, word_idx in automaton.find_overlapping(text):
                counts[lang_id][words[word_idx]] += 1
    return dict(counts)


def _substring_worker_range_single(
    text_zarr_path: str,
    languages: list[str],
    candidates_by_lang: dict[str, set[str]],
    start: int,
    end: int,
    block_rows: int,
) -> dict[int, Counter]:
    _init_substring_worker(text_zarr_path, languages, candidates_by_lang)
    return _substring_worker_range(start, end, block_rows)


def _merge_substring_counts(
    languages: list[str],
    counts: dict[str, Counter],
    result: dict[int, Counter],
) -> None:
    for lang_id, counter in result.items():
        counts[languages[lang_id]].update(counter)


def count_substring_frequencies(
    text_zarr_path: Path,
    languages: list[str],
    candidates_by_lang: dict[str, set[str]],
    num_workers: int = 1,
    block_rows: int = 1024,
    task_rows: int = 65536,
) -> dict[str, Counter]:
    """Count candidate words by overlapping raw substring matches (works without word separators)."""
    counts = {lang: Counter() for lang in languages}
    root = zarr.open_group(str(text_zarr_path), mode="r")
    n_rows = int(root["text_len"].shape[0])
    tasks = row_ranges(n_rows, task_rows)
    path = str(text_zarr_path)
    num_workers = max(1, int(num_workers))

    if num_workers == 1:
        iterator = (
            _substring_worker_range_single(
                path, languages, candidates_by_lang, start, end, block_rows,
            )
            for start, end in tasks
        )
        for result in tqdm(iterator, total=len(tasks), desc="Counting substring frequencies", unit="task"):
            _merge_substring_counts(languages, counts, result)
    else:
        global _PARENT_SUBSTRING_CANDIDATES
        _PARENT_SUBSTRING_CANDIDATES = candidates_by_lang
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_substring_worker,
            initargs=(path, languages, None),
        ) as pool:
            submit_args = [
                (start, end, block_rows)
                for start, end in tasks
            ]
            for result in bounded_parallel_map(
                pool,
                submit_args,
                _substring_worker_range,
                max_pending=max(num_workers * 2, 1),
                progress_desc="Counting substring frequencies",
            ):
                _merge_substring_counts(languages, counts, result)
    return counts


def ensure_kaikki_path(cfg: Config) -> Path:
    if cfg.kaikki_path:
        return Path(cfg.kaikki_path)
    cfg.kaikki_cache_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.kaikki_cache_dir / "raw-wiktextract-data.jsonl.gz"
    if path.exists():
        return path
    print(f"Downloading Kaikki raw data to {path}")
    # Download to a .part file so an interrupted download is never taken as cached.
    part = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(KAIKKI_URL) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out)
        part.rename(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return path


def ensure_decompressed_kaikki_path(path: Path, decompressed_path: Path) -> Path:
    if not str(path).endswith(".gz"):
        return path
    if decompressed_path.exists():
        return decompressed_path
    decompressed_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = decompressed_path.with_suffix(decompressed_path.suffix + ".tmp")
    print(f"Decompressing Kaikki to {decompressed_path}")
    with gzip.open(path, "rb") as src, open(tmp_path, "wb") as dst:
        shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
    tmp_path.rename(decompressed_path)
    return decompressed_path


def entry_has_bad_tags(entry: dict) -> bool:
    tags = set(entry.get("tags") or ())
    return bool(tags & BAD_KAIKKI_TAGS)


def byte_ranges_for_jsonl(path: Path, task_bytes: int) -> list[tuple[int, int]]:
    size = path.stat().st_size
    return [
        (start, min(start + task_bytes, size))
        for start in range(0, size, task_bytes)
    ]


def _line_iterator_for_range(path: str, start: int, end: int):
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1)
            f.readline()
        else:
            f.seek(0)
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            yield line


def _parse_kaikki_range(
    path: str,
    start: int,
    end: int,
    code_to_langs: dict[str, list[str]],
    wanted_lang_markers: list[bytes],
    max_word_bytes: int,
) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for line in _line_iterator_for_range(path, start, end):
        if not any(marker in line for marker in wanted_lang_markers):
            continue
        entry = orjson.loads(line)
        lang_code = entry.get("lang_code")
        if lang_code not in code_to_langs or entry_has_bad_tags(entry):
            continue
        words = []
        word = clean_word(entry.get("word", ""), max_word_bytes)
        if word is not None:
            words.append(word)
        for form in entry.get("forms") or ():
            if set(form.get("tags") or ()) & BAD_KAIKKI_TAGS:
                continue
            form_word = clean_word(form.get("form", ""), max_word_bytes)
            if form_word is not None:
                words.append(form_word)
        for lang in code_to_langs[lang_code]:
            out[lang].update(words)
    return dict(out)


def _merge_kaikki_words(out: dict[str, set[str]], result: dict[str, set[str]]) -> None:
    for lang, words in result.items():
        out[lang].update(words)


def collect_kaikki_words(
    path: Path,
    languages: list[str],
    code_languages: set[str],
    max_word_bytes: int,
    num_workers: int = 1,
    task_bytes: int = 256 * 1024 * 1024,
) -> dict[str, set[str]]:
    code_to_langs: dict[str, list[str]] = defaultdict(list)
    for lang in languages:
        if lang in code_languages:
            continue
        for code in kaikki_codes_for_language(lang):
            code_to_langs[code].append(lang)
    out = {lang: set() for lang in languages}
    if not code_to_langs:
        return out
    wanted_lang_markers = [
        marker
        for code in sorted(code_to_langs)
        for marker in (
            f'"lang_code":"{code}"'.encode("utf-8"),
            f'"lang_code": "{code}"'.encode("utf-8"),
        )
    ]

    tasks = byte_ranges_for_jsonl(path, task_bytes)
    num_workers = max(1, int(num_workers))
    path_str = str(path)
    if num_workers == 1:
        iterator = (
            _parse_kaikki_range(
                path_str, start, end, code_to_langs,
                wanted_lang_markers, max_word_bytes,
            )
            for start, end in tasks
        )
        for result in tqdm(iterator, total=len(tasks), desc="Reading Kaikki", unit="task"):
            _merge_kaikki_words(out, result)
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            submit_args = [
                (
                    path_str, start, end, code_to_langs,
                    wanted_lang_markers, max_word_bytes,
                )
                for start, end in tasks
            ]
            for result in bounded_parallel_map(
                pool,
                submit_args,
                _parse_kaikki_range,
                max_pending=max(num_workers * 2, 1),
                progress_desc="Reading Kaikki",
            ):
                _merge_kaikki_words(out, result)
    return out


def _build_one_language_word_table(
    lang: str,
    text_count: Counter,
    candidates: set[str],
    source: str,
    laplace: float,
    alpha: float,
) -> tuple[str, list[str], np.ndarray, str]:
    words = sorted(candidates)
    print(
        f"Building word table for {lang}: {len(words):,} candidates "
        f"from {source}",
        flush=True,
    )
    weights = np.asarray(
        [(float(text_count.get(word, 0)) + laplace) ** alpha for word in words],
        dtype=np.float64,
    )
    total = weights.sum()
    if total <= 0:
        weights = np.full(len(words), 1.0 / len(words), dtype=np.float64)
    else:
        weights /= total
    return lang, words, weights, source


def build_language_word_tables(
    languages: list[str],
    text_counts: dict[str, Counter],
    candidates_by_lang: dict[str, set[str]],
    source_by_lang: dict[str, str],
    laplace: float,
    alpha: float,
    num_workers: int = 1,
) -> dict[str, tuple[list[str], np.ndarray, str]]:
    tables = {}
    num_workers = max(1, int(num_workers))
    args = [
        (
            lang,
            text_counts[lang],
            candidates_by_lang[lang],
            source_by_lang[lang],
            laplace,
            alpha,
        )
        for lang in languages
    ]
    if num_workers == 1:
        iterator = (_build_one_language_word_table(*arg) for arg in args)
        for lang, words, weights, source in tqdm(
            iterator, total=len(args), desc="Building word tables", unit="lang",
        ):
            tables[lang] = (words, weights, source)
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for lang, words, weights, source in bounded_parallel_map(
                pool,
                args,
                _build_one_language_word_table,
                max_pending=max(num_workers * 2, 1),
                progress_desc="Building word tables",
            ):
                tables[lang] = (words, weights, source)
    return tables


def whitespace_probability(words: list[str], weights: np.ndarray, whitespace_ratio: float) -> float:
    mean_word_bytes = float(
        sum(len(word.encode("utf-8")) * weight for word, weight in zip(words, weights))
    )
    if mean_word_bytes <= 0 or whitespace_ratio <= 0:
        return 0.0
    if whitespace_ratio >= 1:
        return 1.0
    return float(np.clip(whitespace_ratio * mean_word_bytes / (1.0 - whitespace_ratio), 0.0, 1.0))


def iter_word_chunks(
    rng: np.random.Generator,
    words: list[str],
    weights: np.ndarray,
    n_rows: int,
    chunk_bytes: int,
    space_probability: float,
):
    cdf = np.cumsum(weights, dtype=np.float64)
    cdf[-1] = 1.0
    sample_buffer = np.empty((0,), dtype=np.int64)
    sample_cursor = 0

    def next_word() -> str:
        nonlocal sample_buffer, sample_cursor
        if sample_cursor >= len(sample_buffer):
            u = rng.random(65536)
            sample_buffer = np.searchsorted(cdf, u, side="right")
            sample_cursor = 0
        idx = int(sample_buffer[sample_cursor])
        sample_cursor += 1
        return words[idx]

    for _ in range(n_rows):
        parts = []
        byte_len = 0
        while True:
            word = next_word()
            piece = word
            if parts and rng.random() < space_probability:
                piece = " " + piece
            piece_bytes = len(piece.encode("utf-8"))
            if byte_len + piece_bytes > chunk_bytes:
                if parts:
                    break
                # A filtered word should fit, but keep this defensive.
                piece = piece.encode("utf-8")[:chunk_bytes].decode("utf-8", errors="ignore")
                piece_bytes = len(piece.encode("utf-8"))
            parts.append(piece)
            byte_len += piece_bytes
        yield "".join(parts)


def write_manifest(output_dir: Path, manifest: dict) -> None:
    with open(output_dir / "words_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")


def main(cfg: Config) -> None:
    validate_config(cfg)
    scan_workers = resolve_scan_workers(cfg.scan_num_workers)
    kaikki_workers = resolve_kaikki_workers(cfg.kaikki_num_workers, scan_workers)
    substring_workers = resolve_substring_workers(cfg.substring_num_workers, scan_workers)
    table_workers = resolve_table_workers(cfg.table_num_workers, scan_workers)
    text_zarr_path, text_attrs, languages, language_rows = load_text_language_manifest(cfg.text_data_dir)
    chunk_bytes = int(text_attrs["chunk_bytes"])
    total_text_rows = sum(language_rows.values())
    if total_text_rows <= 0:
        raise ValueError("text language metadata contains no rows")

    target_rows = {
        lang: bytes_to_chunks(
            int(cfg.total_bytes * language_rows[lang] / total_text_rows),
            chunk_bytes,
        )
        for lang in languages
    }
    target_rows = {lang: rows for lang, rows in target_rows.items() if rows > 0}
    if not target_rows:
        raise ValueError("total_bytes is too small to produce any word rows")

    output_zarr = cfg.output_dir / "words.zarr"
    tmp_zarr = cfg.output_dir / "words.zarr.tmp"
    if output_zarr.exists() and not cfg.overwrite:
        raise ValueError(f"{output_zarr} already exists; use --overwrite to replace it")

    kaikki_path = ensure_kaikki_path(cfg)
    kaikki_jsonl_path = ensure_decompressed_kaikki_path(
        kaikki_path, cfg.kaikki_decompressed_path,
    )
    print(f"Reading Kaikki candidates from {kaikki_jsonl_path}")
    kaikki_words = collect_kaikki_words(
        kaikki_jsonl_path,
        languages,
        code_languages_from_attrs(text_attrs),
        cfg.max_word_bytes,
        num_workers=kaikki_workers,
        task_bytes=cfg.kaikki_task_bytes,
    )
    fallback_languages = {
        lang for lang in languages
        if not kaikki_words.get(lang)
    }
    print(
        "Scanning existing text data for whitespace ratios and "
        f"{len(fallback_languages)} fallback languages..."
    )
    fallback_counts, whitespace_ratio, byte_totals = scan_text_fallback_candidates_and_stats(
        text_zarr_path, languages, cfg.max_word_bytes,
        fallback_languages=fallback_languages,
        num_workers=scan_workers,
        block_rows=cfg.scan_block_rows,
        task_rows=cfg.scan_task_rows,
    )
    candidates_by_lang, source_by_lang = build_candidate_sets(
        languages, fallback_counts, kaikki_words,
    )
    print("Estimating final candidate frequencies by raw substring matches...")
    text_counts = count_substring_frequencies(
        text_zarr_path, languages, candidates_by_lang,
        num_workers=substring_workers,
        block_rows=cfg.substring_block_rows,
        task_rows=cfg.substring_task_rows,
    )
    tables = build_language_word_tables(
        languages, text_counts, candidates_by_lang, source_by_lang,
        cfg.laplace, cfg.word_alpha, num_workers=table_workers,
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if tmp_zarr.exists():
        shutil.rmtree(tmp_zarr)
    total_rows = sum(target_rows.values())
    root = _create_text_store(tmp_zarr, total_rows, chunk_bytes, 0, cfg.zarr_chunk_rows)
    rng = np.random.default_rng(cfg.seed)
    write_cursor = 0
    chunk_buffer: list[str] = []
    lang_id_buffer: list[int] = []
    language_stats = {}

    def flush() -> None:
        nonlocal write_cursor
        if not chunk_buffer:
            return
        _write_text_rows(root, write_cursor, chunk_buffer, None, lang_id_buffer, chunk_bytes)
        write_cursor += len(chunk_buffer)
        chunk_buffer.clear()
        lang_id_buffer.clear()

    for language_id, lang in enumerate(languages):
        rows = target_rows.get(lang, 0)
        if rows <= 0:
            continue
        words, weights, source = tables[lang]
        p_space = whitespace_probability(words, weights, whitespace_ratio.get(lang, 0.0))
        chunks = iter_word_chunks(rng, words, weights, rows, chunk_bytes, p_space)
        for chunk in tqdm(chunks, total=rows, desc=f"Writing {lang}", unit="row"):
            chunk_buffer.append(chunk)
            lang_id_buffer.append(language_id)
            if len(chunk_buffer) >= cfg.batch_size:
                flush()
        language_stats[lang] = {
            "n_chunks": int(rows),
            "candidate_source": source,
            "n_candidates": len(words),
            "fallback_observed_words": len(fallback_counts[lang]),
            "substring_observed_words": len(text_counts[lang]),
            "text_bytes": int(byte_totals.get(lang, 0)),
            "source_whitespace_ratio": float(whitespace_ratio.get(lang, 0.0)),
            "space_probability": float(p_space),
        }
    flush()

    if cfg.shuffle:
        from shuffle_zarr import shuffle_store

        del root
        print("Row-shuffling the store before finalizing ...")
        shuffle_store(tmp_zarr, seed=cfg.shuffle_seed)
        root = zarr.open_group(str(tmp_zarr), mode="a")

    attrs = {
        "format_version": 1,
        "kind": "words",
        "chunk_bytes": chunk_bytes,
        "embedding_dim": 0,
        "languages": languages,
        "physical_order": "shuffled" if cfg.shuffle else "language_stream",
        "language_stats": language_stats,
        "language_rows": {lang: int(language_stats.get(lang, {}).get("n_chunks", 0)) for lang in languages},
        "language_proportions": {
            lang: (language_stats.get(lang, {}).get("n_chunks", 0) / write_cursor if write_cursor else 0.0)
            for lang in languages
        },
        "word_generation": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in asdict(cfg).items()
        },
    }
    root.attrs.update(attrs)
    manifest = {"attrs": attrs, "target_rows": target_rows}
    write_manifest(cfg.output_dir, manifest)
    del root
    if output_zarr.exists():
        shutil.rmtree(output_zarr)
    tmp_zarr.rename(output_zarr)
    print(f"Saved Zarr word dataset to {output_zarr}")


if __name__ == "__main__":
    main(tyro.cli(Config))
