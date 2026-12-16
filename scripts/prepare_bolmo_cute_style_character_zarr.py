"""Write a bolmo_mix shard (default: the CUTE-style character data) as a text.zarr.

Example:
    python scripts/prepare_bolmo_cute_style_character_zarr.py --overwrite
"""

from __future__ import annotations

import json
import io
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import ftfy
import numpy as np
import tyro
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR))

from prepare_text_zarr import FTFY_CONFIG, _create_text_store, _write_text_rows


DEFAULT_REPO_ID = "allenai/bolmo_mix"
DEFAULT_DATA_FILE = "data/cute_style_character/shard_00000000.jsonl.zst"
DEFAULT_OUTPUT_DIR = Path("/mnt/disks/persist/bolmo_cute_style_character")


@dataclass
class Config:
    repo_id: str = DEFAULT_REPO_ID
    data_file: str = DEFAULT_DATA_FILE
    """Shard path inside the Hugging Face dataset repository."""
    split: str = "train"
    output_dir: Path = DEFAULT_OUTPUT_DIR
    """Directory where text.zarr and a manifest sidecar are written."""
    language: str = "eng_Latn"
    """Language key stored in Zarr attrs."""
    chunk_bytes: int = 4096
    """Maximum UTF-8 bytes per formatted example."""
    embedding_dim: int = 768
    """Stored dummy embedding width; must match train_rl.py --embedding-dim."""
    zarr_chunk_rows: int = 1024
    max_rows: int | None = None
    """Optional cap on source rows scanned from the shard."""
    long_example_policy: Literal["skip", "error"] = "skip"
    """What to do when a formatted example exceeds chunk_bytes."""
    loader: Literal["json", "repo"] = "json"
    """Stream the JSONL(.zst) shard directly, or load the repo with datasets."""
    streaming: bool = False
    """Stream rows for --loader repo."""
    text_field: str | None = None
    """Dot-separated field path to use as text; inferred if unset."""
    template: str = "{text}"
    """Format string applied to each row after extracting text."""
    shuffle: bool = True
    """Shuffle retained rows before writing."""
    shuffle_seed: int = 0
    overwrite: bool = False


def validate_config(cfg: Config) -> None:
    if cfg.chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    if cfg.chunk_bytes > np.iinfo(np.uint16).max:
        raise ValueError("chunk_bytes must fit in uint16 text_len")
    if cfg.embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive")
    if cfg.zarr_chunk_rows <= 0:
        raise ValueError("zarr_chunk_rows must be positive")
    if cfg.max_rows is not None and cfg.max_rows < 0:
        raise ValueError("max_rows must be non-negative")
    if not cfg.repo_id:
        raise ValueError("repo_id must be non-empty")
    if not cfg.data_file:
        raise ValueError("data_file must be non-empty")
    if not cfg.split:
        raise ValueError("split must be non-empty")
    if not cfg.language:
        raise ValueError("language must be non-empty")
    if "{text}" not in cfg.template:
        raise ValueError("template must include {text}")


def _text_zarr_path(output_dir: Path) -> Path:
    if output_dir.suffix == ".zarr":
        return output_dir
    return output_dir / "text.zarr"


def _field_value(row: dict[str, Any], path: str) -> Any:
    value: Any = row
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise KeyError(path)
    return value


def _string_value(value: Any, *, field: str) -> str:
    if isinstance(value, str):
        return value
    raise ValueError(f"field {field!r} has non-string value {type(value).__name__}")


def _format_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role", "message")
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(f"{role}: {content}")
    return "\n".join(parts)


def _infer_text(row: dict[str, Any]) -> tuple[str, str]:
    for field in ("text", "caption", "prompt", "instruction", "description"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value, field

    if "messages" in row:
        text = _format_messages(row["messages"])
        if text.strip():
            return text, "messages"

    if "prompt" in row and "completion" in row:
        prompt = row["prompt"]
        completion = row["completion"]
        if isinstance(prompt, list):
            prompt_text = _format_messages(prompt)
        else:
            prompt_text = _string_value(prompt, field="prompt")
        if isinstance(completion, list):
            completion_text = _format_messages(completion)
        else:
            completion_text = _string_value(completion, field="completion")
        text = f"Prompt: {prompt_text}\nCompletion: {completion_text}"
        if text.strip():
            return text, "prompt/completion"

    available = ", ".join(sorted(row.keys()))
    raise ValueError(f"could not infer text field from row keys: {available}")


class _SafeFormatDict(dict[str, Any]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def format_bolmo_example(
    row: dict[str, Any],
    *,
    text_field: str | None = None,
    template: str = "{text}",
) -> tuple[str, str]:
    if text_field:
        text = _string_value(_field_value(row, text_field), field=text_field)
        source_field = text_field
    else:
        text, source_field = _infer_text(row)

    values = _SafeFormatDict(row)
    values["text"] = text
    formatted = template.format_map(values)
    return ftfy.fix_text(formatted, config=FTFY_CONFIG), source_field


def _iter_dataset_rows(dataset: Iterable[dict[str, Any]], max_rows: int | None):
    for i, row in enumerate(dataset):
        if max_rows is not None and i >= max_rows:
            break
        yield row


def _iter_hf_jsonl_rows(cfg: Config):
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    hf_path = f"datasets/{cfg.repo_id}/{cfg.data_file}"
    with fs.open(hf_path, "rb") as raw_fh:
        if cfg.data_file.endswith(".zst"):
            import zstandard as zstd

            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(raw_fh) as reader:
                text_fh = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_fh:
                    if line.strip():
                        yield json.loads(line)
        else:
            text_fh = io.TextIOWrapper(raw_fh, encoding="utf-8")
            for line in text_fh:
                if line.strip():
                    yield json.loads(line)


def _load_dataset(cfg: Config):
    if cfg.loader == "json":
        return _iter_hf_jsonl_rows(cfg)

    from datasets import load_dataset

    return load_dataset(
        cfg.repo_id,
        data_files={cfg.split: cfg.data_file},
        split=cfg.split,
        streaming=cfg.streaming,
    )


def _serializable_config(cfg: Config) -> dict[str, Any]:
    return {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in asdict(cfg).items()
    }


def _write_manifest(output_dir: Path, manifest: dict[str, Any]) -> None:
    path = output_dir / "bolmo_cute_style_character_manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _build_attrs(
    cfg: Config,
    *,
    n_rows: int,
    scanned_rows: int,
    skipped_empty: int,
    skipped_long: int,
    source_fields: dict[str, int],
) -> dict[str, Any]:
    source = {
        "pool": "bolmo_mix",
        "lang": cfg.language,
        "repo_id": cfg.repo_id,
        "data_file": cfg.data_file,
        "split": cfg.split,
        "text_col": cfg.text_field or "auto",
        "shuffle": bool(cfg.shuffle),
        "shuffle_seed": int(cfg.shuffle_seed),
        "target_rows": int(n_rows),
        "scanned_rows": int(scanned_rows),
        "skipped_empty": int(skipped_empty),
        "skipped_long": int(skipped_long),
        "source_fields": {key: int(value) for key, value in sorted(source_fields.items())},
    }
    return {
        "format_version": 1,
        "kind": "text",
        "chunk_bytes": int(cfg.chunk_bytes),
        "embedding_dim": int(cfg.embedding_dim),
        "languages": [cfg.language],
        "physical_order": "shuffled" if cfg.shuffle else "dataset_order",
        "language_stats": {
            cfg.language: {
                "n_docs": int(scanned_rows),
                "n_chunks": int(n_rows),
                "skipped_empty": int(skipped_empty),
                "skipped_long": int(skipped_long),
            }
        },
        "language_rows": {cfg.language: int(n_rows)},
        "language_proportions": {cfg.language: 1.0 if n_rows else 0.0},
        "source_manifest": {
            "config": _serializable_config(cfg),
            "pools": {},
            "sources": [source],
        },
    }


def collect_examples(cfg: Config) -> tuple[list[str], dict[str, Any]]:
    dataset = _load_dataset(cfg)
    texts: list[str] = []
    source_fields: dict[str, int] = {}
    skipped_empty = 0
    skipped_long = 0
    scanned_rows = 0

    for row in tqdm(
        _iter_dataset_rows(dataset, cfg.max_rows),
        desc="Formatting examples",
        total=cfg.max_rows,
    ):
        scanned_rows += 1
        text, source_field = format_bolmo_example(
            row,
            text_field=cfg.text_field,
            template=cfg.template,
        )
        source_fields[source_field] = source_fields.get(source_field, 0) + 1
        if not text.strip():
            skipped_empty += 1
            continue
        n_bytes = len(text.encode("utf-8"))
        if n_bytes > cfg.chunk_bytes:
            if cfg.long_example_policy == "error":
                raise ValueError(
                    f"formatted example has {n_bytes} bytes, exceeding "
                    f"chunk_bytes={cfg.chunk_bytes}"
                )
            skipped_long += 1
            continue
        texts.append(text)

    stats = {
        "scanned_rows": scanned_rows,
        "skipped_empty": skipped_empty,
        "skipped_long": skipped_long,
        "source_fields": source_fields,
    }
    return texts, stats


def shuffle_examples(cfg: Config, texts: list[str]) -> list[str]:
    if not cfg.shuffle or len(texts) <= 1:
        return texts
    rng = np.random.default_rng(cfg.shuffle_seed)
    order = rng.permutation(len(texts))
    return [texts[int(i)] for i in order]


def write_text_zarr(cfg: Config, texts: list[str], stats: dict[str, Any]) -> Path:
    text_path = _text_zarr_path(cfg.output_dir)
    output_dir = text_path.parent
    tmp_path = text_path.with_name(f"{text_path.name}.tmp")
    if text_path.exists() and not cfg.overwrite:
        raise ValueError(f"{text_path} already exists. Use --overwrite to replace it.")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_rows = min(cfg.zarr_chunk_rows, max(1, len(texts)))
    root = _create_text_store(
        tmp_path,
        n_rows=len(texts),
        chunk_bytes=cfg.chunk_bytes,
        embedding_dim=cfg.embedding_dim,
        chunk_rows=chunk_rows,
    )
    for start in tqdm(range(0, len(texts), chunk_rows), desc="Writing Zarr"):
        batch = texts[start : start + chunk_rows]
        embeddings = np.zeros((len(batch), cfg.embedding_dim), dtype=np.float32)
        _write_text_rows(root, start, batch, embeddings, 0, cfg.chunk_bytes)

    attrs = _build_attrs(
        cfg,
        n_rows=len(texts),
        scanned_rows=stats["scanned_rows"],
        skipped_empty=stats["skipped_empty"],
        skipped_long=stats["skipped_long"],
        source_fields=stats["source_fields"],
    )
    root.attrs.update(attrs)
    del root

    if text_path.exists():
        shutil.rmtree(text_path)
    tmp_path.rename(text_path)
    _write_manifest(output_dir, attrs["source_manifest"])
    return text_path


def main(cfg: Config) -> None:
    validate_config(cfg)
    texts, stats = collect_examples(cfg)
    texts = shuffle_examples(cfg, texts)
    if not texts:
        raise ValueError("no examples were retained")
    text_path = write_text_zarr(cfg, texts, stats)
    print(
        f"Saved {len(texts):,} rows to {text_path} "
        f"({stats['skipped_empty']:,} empty rows, "
        f"{stats['skipped_long']:,} over-length rows skipped)"
    )


if __name__ == "__main__":
    main(tyro.cli(Config))
