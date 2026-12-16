"""Build the multilingual text corpus `text.zarr` (FineWeb-HQ English, FineWeb-2, the-stack-dedup).

Documents are ftfy-cleaned and split into fixed `chunk_bytes` rows (document tails are
dropped); per-language byte budgets use XLM-R-style smoothing.
"""
from __future__ import annotations

import contextlib
import functools
import multiprocessing as mp
import os
import shutil
import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import ftfy
import pyarrow.parquet as pq
import tyro
from huggingface_hub import HfApi, HfFileSystem
from tqdm.auto import tqdm

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Conservative cleanup: fixes encoding, line breaks and control chars, but keeps
# fullwidth forms, curly quotes and ligatures, which tokenizers treat differently.
FTFY_CONFIG = ftfy.TextFixerConfig(
    fix_encoding=True,
    fix_line_breaks=True,
    remove_control_chars=True,
    fix_latin_ligatures=False,
    fix_character_width=False,
    uncurl_quotes=False,
    normalization="NFC",
)

FW2_REPO = "HuggingFaceFW/fineweb-2"
ENGLISH_REPO = "epfml/FineWeb-HQ"
STACK_REPO = "bigcode/the-stack-dedup"
ENGLISH_LANG = "eng_Latn"

# the-stack-dedup "languages" that are data/markup/prose, not actual code.
CODE_BLACKLIST = frozenset({
    "csv",
    "text",
    "jupyter-notebook",
    "json",
    "svg",
    "markdown",
    "xml",
})


@dataclass
class Config:
    total_bytes: int = 20_000_000_000
    """Total raw text bytes to collect across all languages."""
    english_proportion: float = 0.2
    """Fraction of total_bytes drawn from epfml/FineWeb-HQ."""
    code_proportion: float = 0.1
    """Fraction of total_bytes drawn from the-stack-dedup."""
    lang_alpha: float = 0.3
    """XLM-R-style smoothing exponent for fineweb-2 language weights."""
    code_alpha: float = 0.8
    """XLM-R-style smoothing exponent for code language weights."""
    n_fw2_langs: int = 300
    """Top-N fineweb-2 language configs by compressed parquet size."""
    fw2_langs: tuple[str, ...] = ()
    """Explicit fineweb-2 language configs (e.g. deu_Latn). Empty means top-N by size."""
    n_code_langs: int = 50
    """Top-N the-stack programming languages by compressed parquet size."""
    output_dir: Path = Path("/mnt/disks/persist/multilingual_data")
    batch_size: int = 1024
    """Rows per store write; a multiple of zarr_chunk_rows."""
    chunk_bytes: int = 4096
    """Maximum UTF-8 bytes per stored text chunk. Document tails are dropped."""
    zarr_chunk_rows: int = 1024
    """Rows per compressed Zarr chunk."""
    parquet_batch_size: int = 1024
    """Rows read from each remote parquet shard at a time (one pool.map call)."""
    num_workers: int = 64
    """Processes running ftfy cleanup; 1 runs inline. Output does not depend on it."""
    overwrite: bool = False
    """Allow replacing an existing text.zarr."""
    shuffle: bool = True
    """Row-shuffle the store before finalizing (physical_order=shuffled)."""
    shuffle_seed: int = 0
    yes: bool = False
    """Skip the interactive download confirmation."""


def validate_config(cfg: Config) -> None:
    if cfg.total_bytes < 0:
        raise ValueError("total_bytes must be non-negative")
    if cfg.english_proportion < 0 or cfg.code_proportion < 0:
        raise ValueError("english_proportion and code_proportion must be non-negative")
    if cfg.english_proportion + cfg.code_proportion > 1:
        raise ValueError("english_proportion + code_proportion must be <= 1")
    if cfg.lang_alpha < 0 or cfg.code_alpha < 0:
        raise ValueError("lang_alpha and code_alpha must be non-negative")
    if cfg.chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    if cfg.chunk_bytes > 4_294_967_295:
        raise ValueError("chunk_bytes must fit in uint32 text_len")
    if cfg.zarr_chunk_rows <= 0:
        raise ValueError("zarr_chunk_rows must be positive")
    if cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if cfg.batch_size % cfg.zarr_chunk_rows != 0:
        # Otherwise consecutive flushes rewrite the same compressed chunk.
        raise ValueError("batch_size must be a multiple of zarr_chunk_rows")
    if cfg.parquet_batch_size <= 0:
        raise ValueError("parquet_batch_size must be positive")
    if len(set(cfg.fw2_langs)) != len(cfg.fw2_langs):
        raise ValueError("fw2_langs contains duplicates")
    if cfg.num_workers < 1:
        raise ValueError("num_workers must be positive")


def compute_pool_budgets(cfg: Config) -> tuple[int, int, int]:
    """Return exact (English, fineweb-2, code) byte budgets."""
    validate_config(cfg)
    english_budget = int(cfg.total_bytes * cfg.english_proportion)
    code_budget = int(cfg.total_bytes * cfg.code_proportion)
    fw2_budget = cfg.total_bytes - english_budget - code_budget
    return english_budget, fw2_budget, code_budget


def list_english_files(api: HfApi) -> list[tuple[str, int]]:
    """Return all parquet shards in FineWeb-HQ."""
    files = []
    for entry in api.list_repo_tree(
        ENGLISH_REPO, repo_type="dataset", recursive=True
    ):
        path = entry.path
        if path.endswith(".parquet"):
            files.append((path, int(getattr(entry, "size", 0) or 0)))
    files.sort(key=lambda x: x[0])
    return files


def list_fw2_files(api: HfApi) -> dict[str, list[tuple[str, int]]]:
    """Return {lang_config: [(path, size), ...]} for FW2 train parquets only.

    Skips `_removed` variants and the test split.
    """
    out: dict[str, list[tuple[str, int]]] = {}
    for entry in api.list_repo_tree(
        FW2_REPO, repo_type="dataset", recursive=True
    ):
        path = entry.path
        if not path.endswith(".parquet"):
            continue
        parts = path.split("/")
        if len(parts) < 4 or parts[0] != "data" or parts[2] != "train":
            continue
        lang = parts[1]
        if lang.endswith("_removed"):
            continue
        size = int(getattr(entry, "size", 0) or 0)
        out.setdefault(lang, []).append((path, size))
    for lang in out:
        out[lang].sort(key=lambda x: x[0])
    return out


def list_stack_files(api: HfApi) -> dict[str, list[tuple[str, int]]]:
    """Return {prog_lang: [(path, size), ...]} for the-stack-dedup parquets.

    Skips entries in `CODE_BLACKLIST` (data/markup/prose, not actual code).
    """
    out: dict[str, list[tuple[str, int]]] = {}
    for entry in api.list_repo_tree(
        STACK_REPO, repo_type="dataset", recursive=True
    ):
        path = entry.path
        if not path.endswith(".parquet"):
            continue
        parts = path.split("/")
        if len(parts) < 3 or parts[0] != "data":
            continue
        lang = parts[1]
        if lang in CODE_BLACKLIST:
            continue
        size = int(getattr(entry, "size", 0) or 0)
        out.setdefault(lang, []).append((path, size))
    for lang in out:
        out[lang].sort(key=lambda x: x[0])
    return out


def select_top_n(
    pool_files: dict[str, list[tuple[str, int]]],
    top_n: int,
) -> list[tuple[str, int, list[tuple[str, int]]]]:
    """Pick top-N langs by total compressed bytes. Returns [(lang, total, files), ...]."""
    summarized = [
        (lang, sum(sz for _, sz in files), files)
        for lang, files in pool_files.items()
    ]
    summarized.sort(key=lambda x: x[1], reverse=True)
    return summarized[:top_n]


def compute_targets(
    top: list[tuple[str, int, list[tuple[str, int]]]],
    pool_raw_budget: int,
    alpha: float,
) -> list[tuple[str, int, list[tuple[str, int]]]]:
    """Distribute bytes using compressed-size weights with XLM-R-style smoothing."""
    if pool_raw_budget < 0:
        raise ValueError("pool_raw_budget must be non-negative")
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if not top:
        if pool_raw_budget:
            raise ValueError("cannot allocate a non-zero budget to an empty pool")
        return []

    weights = [comp ** alpha for _, comp, _ in top]
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("cannot allocate a non-zero budget from zero-sized inputs")

    exact_targets = [pool_raw_budget * weight / total_weight for weight in weights]
    targets = [int(target) for target in exact_targets]
    remainder = pool_raw_budget - sum(targets)
    order = sorted(
        range(len(top)),
        key=lambda i: (-(exact_targets[i] - targets[i]), top[i][0]),
    )
    for i in order[:remainder]:
        targets[i] += 1

    return [
        (lang, target, files)
        for (lang, _, files), target in zip(top, targets)
    ]


def build_source_manifest(cfg: Config, api: HfApi | None = None) -> dict:
    """Discover source pools and return the deterministic language allocation."""
    validate_config(cfg)
    api = api or HfApi()

    print(f"Listing files in {ENGLISH_REPO}...")
    english_files = list_english_files(api)
    print(f"  {len(english_files)} FineWeb-HQ parquet shards found")

    print(f"Listing files in {FW2_REPO}...")
    fw2_files = list_fw2_files(api)
    fw2_files.pop(ENGLISH_LANG, None)
    print(f"  {len(fw2_files)} fineweb-2 language configs found")
    if cfg.fw2_langs:
        missing = [lang for lang in cfg.fw2_langs if lang not in fw2_files]
        if missing:
            raise ValueError(f"fw2_langs not present in {FW2_REPO}: {missing}")
        fw2_files = {lang: fw2_files[lang] for lang in cfg.fw2_langs}
        print(f"  restricted to {len(fw2_files)} requested configs")

    print(f"Listing files in {STACK_REPO}...")
    stack_files = list_stack_files(api)
    print(f"  {len(stack_files)} the-stack programming languages found")

    english_budget, fw2_budget, code_budget = compute_pool_budgets(cfg)
    if english_budget and not english_files:
        raise ValueError(f"no parquet shards found in {ENGLISH_REPO}")

    fw2_top = select_top_n(fw2_files, cfg.n_fw2_langs)
    stack_top = select_top_n(stack_files, cfg.n_code_langs)
    fw2_alloc = compute_targets(fw2_top, fw2_budget, cfg.lang_alpha)
    stack_alloc = compute_targets(stack_top, code_budget, cfg.code_alpha)

    byte_sources = []
    if english_budget:
        byte_sources.append(("english", ENGLISH_LANG, ENGLISH_REPO, english_files, "text", english_budget))
    byte_sources.extend(
        ("fineweb2", lang, FW2_REPO, files, "text", target)
        for lang, target, files in fw2_alloc
        if target
    )
    byte_sources.extend(
        ("code", lang, STACK_REPO, files, "content", target)
        for lang, target, files in stack_alloc
        if target
    )

    sources = []
    for pool, lang, repo_id, files, text_col, target_bytes in byte_sources:
        target_rows = bytes_to_chunks(target_bytes, cfg.chunk_bytes)
        if target_rows <= 0:
            continue
        compressed_bytes = sum(size for _, size in files)
        sources.append({
            "pool": pool,
            "lang": lang,
            "repo_id": repo_id,
            "text_col": text_col,
            "target_bytes": int(target_bytes),
            "target_rows": int(target_rows),
            "compressed_bytes": int(compressed_bytes),
            "n_files": len(files),
            "files": [{"path": path, "size": int(size)} for path, size in files],
        })

    total_rows = sum(src["target_rows"] for src in sources)
    for src in sources:
        src["target_proportion"] = (
            src["target_rows"] / total_rows if total_rows else 0.0
        )

    return {
        "format_version": 1,
        "kind": "text",
        "config": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in asdict(cfg).items()
            if k != "overwrite"
        },
        "pools": {
            "english_budget": int(english_budget),
            "fineweb2_budget": int(fw2_budget),
            "code_budget": int(code_budget),
        },
        "sources": sources,
        "languages": [src["lang"] for src in sources],
        "total_rows": int(total_rows),
        "chunk_bytes": int(cfg.chunk_bytes),
        "physical_order": "language_stream",
    }


def attrs_from_manifest(
    manifest: dict,
    *,
    embedding_dim: int,
    language_stats: dict[str, dict[str, object]] | None = None,
) -> dict:
    """Build compact Zarr attrs from the full sidecar manifest."""
    language_stats = language_stats or {}
    language_rows = {
        src["lang"]: int(language_stats.get(src["lang"], {}).get("n_chunks", src["target_rows"]))
        for src in manifest["sources"]
    }
    total_rows = sum(language_rows.values())
    return {
        "format_version": 1,
        "kind": manifest.get("kind", "text"),
        "chunk_bytes": int(manifest["chunk_bytes"]),
        "embedding_dim": int(embedding_dim),
        "languages": list(manifest["languages"]),
        "physical_order": manifest["physical_order"],
        "language_stats": language_stats,
        "language_rows": language_rows,
        "language_proportions": {
            lang: (rows / total_rows if total_rows else 0.0)
            for lang, rows in language_rows.items()
        },
        "source_manifest": {
            "config": manifest["config"],
            "pools": manifest["pools"],
            "sources": [
                {
                    k: src[k]
                    for k in (
                        "pool", "lang", "repo_id", "text_col", "target_bytes",
                        "target_rows", "compressed_bytes", "n_files",
                        "target_proportion",
                    )
                }
                for src in manifest["sources"]
            ],
        },
    }


def write_manifest_sidecar(output_dir: Path, manifest: dict, attrs: dict | None = None) -> None:
    payload = dict(manifest)
    if attrs is not None:
        payload["attrs"] = attrs
    path = output_dir / "text_manifest.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def print_allocation_table(
    name: str,
    allocation: list[tuple[str, int, list[tuple[str, int]]]],
    total_bytes: int,
    chunk_bytes: int,
) -> None:
    total_rows = total_bytes // chunk_bytes
    print(f"\n=== {name}: {len(allocation)} languages ===")
    print(f"{'lang':<20} {'compressed_GB':>14} {'target_rows':>16} {'total_%':>9} {'n_files':>8}")
    print("-" * 74)
    for lang, target, files in allocation:
        comp = sum(sz for _, sz in files)
        rows = bytes_to_chunks(target, chunk_bytes)
        percentage = 100 * rows / total_rows if total_rows else 0
        print(f"{lang:<20} {comp / 1e9:>14.3f} {rows:>16,} {percentage:>8.3f}% {len(files):>8}")
    pool_rows = sum(bytes_to_chunks(target, chunk_bytes) for _, target, _ in allocation)
    pool_percentage = 100 * pool_rows / total_rows if total_rows else 0
    print("-" * 74)
    print(f"{'subtotal':<20} {'':>14} {pool_rows:>16,} {pool_percentage:>8.3f}%")


def confirm_download(input_fn=input) -> bool:
    response = input_fn("\nProceed with download? Type 'yes' to continue: ")
    return response.strip().lower() == "yes"


def split_utf8_chunks(text: str, chunk_bytes: int) -> tuple[list[str], int]:
    """Split into UTF-8-safe full chunks and return (chunks, dropped_tail_bytes)."""
    raw = text.encode("utf-8")
    chunks = []
    start = 0
    while len(raw) - start >= chunk_bytes:
        end = start + chunk_bytes
        while end > start:
            try:
                chunk = raw[start:end].decode("utf-8")
                break
            except UnicodeDecodeError:
                end -= 1
        if end == start:
            raise ValueError("could not find a UTF-8 boundary within chunk")
        chunks.append(chunk)
        start = end
    return chunks, len(raw) - start


def _clean_and_split(text: str, chunk_bytes: int) -> tuple[int, list[str], int]:
    """Returns (downloaded_bytes, chunks, dropped_tail_bytes) for one document."""
    raw_len = len(text.encode("utf-8"))
    chunks, dropped = split_utf8_chunks(
        ftfy.fix_text(text, config=FTFY_CONFIG), chunk_bytes
    )
    return raw_len, chunks, dropped


def bytes_to_chunks(target_bytes: int, chunk_bytes: int) -> int:
    """Round a byte budget to the nearest whole number of chunk_bytes-sized rows."""
    return round(target_bytes / chunk_bytes)


def _create_text_store(path: Path, n_rows: int, chunk_bytes: int, embedding_dim: int, chunk_rows: int):
    import zarr
    from zarr.codecs import BloscCodec

    root = zarr.open_group(str(path), mode="w")
    compressor = BloscCodec(cname="zstd", clevel=3)
    # Blosc defaults to bitshuffle at typesize=1, which roughly doubles text size.
    text_compressor = BloscCodec(cname="zstd", clevel=3, shuffle="noshuffle")
    root.create_array(
        "text_bytes", shape=(n_rows, chunk_bytes), dtype="u1",
        chunks=(chunk_rows, chunk_bytes), compressors=text_compressor,
    )
    root.create_array(
        "text_len", shape=(n_rows,), dtype="u2" if chunk_bytes <= 65535 else "u4",
        chunks=(chunk_rows,), compressors=compressor,
    )
    if embedding_dim:
        root.create_array(
            "embedding", shape=(n_rows, embedding_dim), dtype="f4",
            chunks=(chunk_rows, embedding_dim), compressors=compressor,
        )
    root.create_array(
        "language_id", shape=(n_rows,), dtype="u2",
        chunks=(chunk_rows,), compressors=compressor,
    )
    return root


def _write_text_rows(root, start: int, texts: list[str], embeddings, language_ids, chunk_bytes: int) -> None:
    """Write rows into the pre-allocated store at [start:start+len(texts)]."""
    import numpy as np

    end = start + len(texts)
    text_bytes = np.zeros((len(texts), chunk_bytes), dtype=np.uint8)
    text_len = np.zeros((len(texts),), dtype=root["text_len"].dtype)
    for i, text in enumerate(texts):
        raw = text.encode("utf-8")
        if len(raw) > chunk_bytes:
            raise ValueError(f"chunk has {len(raw)} bytes, expected <= {chunk_bytes}")
        text_bytes[i, :len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        text_len[i] = len(raw)

    root["text_bytes"][start:end] = text_bytes
    root["text_len"][start:end] = text_len
    if embeddings is not None:
        root["embedding"][start:end] = np.asarray(embeddings, dtype=np.float32)
    if isinstance(language_ids, int):
        language_ids = np.full(len(texts), language_ids, dtype=np.uint16)
    root["language_id"][start:end] = np.asarray(language_ids, dtype=np.uint16)


def iter_language_chunks(
    fs: HfFileSystem,
    repo_id: str,
    lang_key: str,
    files: list[tuple[str, int]],
    text_col: str,
    target_chunks: int,
    chunk_bytes: int,
    parquet_batch_size: int,
    stats: dict[str, int],
    mapper=map,
):
    """Stream one language and yield exactly target_chunks cleaned full chunks.

    `mapper` must preserve order (builtin `map` or a pool's `map`); all counting
    stays here, so the output does not depend on it.
    """
    clean = functools.partial(_clean_and_split, chunk_bytes=chunk_bytes)
    bar = tqdm(total=target_chunks, desc=lang_key, leave=False, unit="chunk")
    done = False
    try:
        for path, _ in files:
            if done:
                break
            hf_path = f"datasets/{repo_id}/{path}"
            with fs.open(hf_path, "rb") as fh:
                pf = pq.ParquetFile(fh)
                for batch in pf.iter_batches(batch_size=parquet_batch_size, columns=[text_col]):
                    texts = [
                        text for text in batch.column(text_col).to_pylist()
                        if text is not None
                    ]
                    for raw_len, chunks, dropped in mapper(clean, texts):
                        stats["downloaded_bytes"] += raw_len
                        stats["n_docs"] += 1
                        stats["dropped_tail_bytes"] += dropped
                        for chunk in chunks:
                            if stats["n_chunks"] >= target_chunks:
                                done = True
                                break
                            stats["retained_bytes"] += len(chunk.encode("utf-8"))
                            stats["n_chunks"] += 1
                            bar.update(1)
                            yield chunk
                        if done:
                            break
                    if done:
                        break
    finally:
        bar.close()


def main(cfg: Config) -> None:
    validate_config(cfg)

    manifest = build_source_manifest(cfg)
    english_alloc = [
        (src["lang"], src["target_bytes"], [(f["path"], f["size"]) for f in src["files"]])
        for src in manifest["sources"]
        if src["pool"] == "english"
    ]
    fw2_alloc = [
        (src["lang"], src["target_bytes"], [(f["path"], f["size"]) for f in src["files"]])
        for src in manifest["sources"]
        if src["pool"] == "fineweb2"
    ]
    stack_alloc = [
        (src["lang"], src["target_bytes"], [(f["path"], f["size"]) for f in src["files"]])
        for src in manifest["sources"]
        if src["pool"] == "code"
    ]
    print_allocation_table("FineWeb-HQ English", english_alloc, cfg.total_bytes, cfg.chunk_bytes)
    print_allocation_table("fineweb-2", fw2_alloc, cfg.total_bytes, cfg.chunk_bytes)
    print_allocation_table("the-stack-dedup", stack_alloc, cfg.total_bytes, cfg.chunk_bytes)
    grand_rows = int(manifest["total_rows"])
    print(f"\nGrand total: {grand_rows:,} rows ({grand_rows * cfg.chunk_bytes / 1e9:.3f} GB)")

    tmp_dataset_path = cfg.output_dir / "text.zarr.tmp"
    text_dataset_path = cfg.output_dir / "text.zarr"
    if text_dataset_path.exists() and not cfg.overwrite:
        raise ValueError(
            f"{text_dataset_path} already exists; pass --overwrite to replace it."
        )

    if not cfg.yes and not confirm_download():
        print("Download declined; exiting without writing output files.")
        return

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    import numpy as np

    language_stats: dict[str, dict[str, object]] = {}
    if tmp_dataset_path.exists():
        shutil.rmtree(tmp_dataset_path)
    with contextlib.ExitStack() as stack:
        if cfg.num_workers > 1:
            pool = stack.enter_context(
                mp.get_context("forkserver").Pool(cfg.num_workers)
            )
            mapper = pool.map
            print(f"Cleaning documents on {cfg.num_workers} worker processes")
        else:
            mapper = map

        sources = [
            (
                src["lang"],
                src["repo_id"],
                [(f["path"], int(f["size"])) for f in src["files"]],
                src["text_col"],
                int(src["target_rows"]),
            )
            for src in manifest["sources"]
        ]
        language_names = [lang for lang, _, _, _, _ in sources]
        if len(language_names) > np.iinfo(np.uint16).max:
            raise ValueError("too many languages for uint16 language_id")

        total_rows = sum(target_chunks for *_, target_chunks in sources)
        print(f"\nPre-allocating Zarr store for {total_rows:,} rows")
        text_root = _create_text_store(
            tmp_dataset_path, total_rows, cfg.chunk_bytes,
            0, cfg.zarr_chunk_rows,
        )
        write_cursor = 0

        chunk_buffer: list[str] = []
        language_id_buffer: list[int] = []

        def flush_chunks() -> None:
            nonlocal write_cursor
            if not chunk_buffer:
                return
            _write_text_rows(
                text_root, write_cursor, chunk_buffer, None,
                language_id_buffer, cfg.chunk_bytes,
            )
            write_cursor += len(chunk_buffer)
            chunk_buffer.clear()
            language_id_buffer.clear()

        for language_id, (lang_key, repo_id, files, text_col, target_chunks) in enumerate(sources):
            print(f"\n=== Streaming {lang_key} ===")
            stats = {
                "n_docs": 0,
                "n_chunks": 0,
                "downloaded_bytes": 0,
                "retained_bytes": 0,
                "dropped_tail_bytes": 0,
            }
            for chunk in iter_language_chunks(
                fs, repo_id, lang_key, files, text_col, target_chunks,
                cfg.chunk_bytes, cfg.parquet_batch_size, stats, mapper=mapper,
            ):
                chunk_buffer.append(chunk)
                language_id_buffer.append(language_id)
                if len(chunk_buffer) >= cfg.batch_size:
                    flush_chunks()
            language_stats[lang_key] = stats
        flush_chunks()

        # Trim pre-allocated rows a language could not fill.
        if write_cursor < total_rows:
            for key in text_root.array_keys():
                shape = list(text_root[key].shape)
                shape[0] = write_cursor
                text_root[key].resize(tuple(shape))

        if write_cursor > 0:
            if cfg.shuffle:
                import zarr

                from shuffle_zarr import shuffle_store

                del text_root
                print("Row-shuffling the store before finalizing ...")
                shuffle_store(tmp_dataset_path, seed=cfg.shuffle_seed)
                manifest["physical_order"] = "shuffled"
                text_root = zarr.open_group(str(tmp_dataset_path), mode="a")
            attrs = attrs_from_manifest(
                manifest,
                embedding_dim=0,
                language_stats=language_stats,
            )
            text_root.attrs.update(attrs)
            write_manifest_sidecar(cfg.output_dir, manifest, attrs)
            del text_root
            if text_dataset_path.exists():
                shutil.rmtree(text_dataset_path)
            tmp_dataset_path.rename(text_dataset_path)
            print(f"Saved Zarr text dataset to {text_dataset_path}")
        else:
            del text_root
            shutil.rmtree(tmp_dataset_path, ignore_errors=True)
            print("No full text chunks processed; skipping Zarr dataset save")

    print(f"\n{'Lang':<20} {'Docs':>10} {'Chunks':>10} {'Retained bytes':>15} {'Dropped tails':>15}")
    print("-" * 76)
    for lang_key, stats in language_stats.items():
        print(
            f"{lang_key:<20} {stats['n_docs']:>10,} {stats['n_chunks']:>10,} "
            f"{stats['retained_bytes']:>15,} {stats['dropped_tail_bytes']:>15,}"
        )


if __name__ == "__main__":
    main(tyro.cli(Config))
