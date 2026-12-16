from __future__ import annotations

import logging
import os
import queue
import threading
from dataclasses import dataclass

import numpy as np
import torch
import multiprocessing as mp
import yaml
import zarr
from multiprocessing.synchronize import Event as SyncEvent

from int.utils import (  # noqa: F401  (re-exported for zett/sampler.py, train_zett.py)
    _text_zarr_path,
    normalize_text_data_mix,
    resolve_text_data_dirs,
)

logger = logging.getLogger(__name__)


def load_text_metadata(data_dir: str) -> dict:
    root = zarr.open_group(_text_zarr_path(data_dir), mode="r")
    attrs = dict(root.attrs)
    if attrs.get("format_version") != 1:
        raise ValueError(
            f"Unsupported text Zarr format_version={attrs.get('format_version')!r}"
        )
    return attrs


def load_mixed_text_metadata(
    data_dir: str,
    data_dirs: tuple[str, ...] | list[str] | None = None,
) -> dict:
    paths = resolve_text_data_dirs(data_dir, data_dirs)
    metadatas = [load_text_metadata(path) for path in paths]
    base = dict(metadatas[0])
    for path, attrs in zip(paths[1:], metadatas[1:]):
        for key in ("format_version", "chunk_bytes", "embedding_dim"):
            if attrs.get(key) != base.get(key):
                raise ValueError(
                    f"Text Zarr {path} has {key}={attrs.get(key)!r}, "
                    f"expected {base.get(key)!r}"
                )
        if list(attrs.get("languages", [])) != list(base.get("languages", [])):
            raise ValueError(f"Text Zarr {path} has incompatible languages")
    base["sources"] = paths
    return base


class MultilingualTextDataset(torch.utils.data.Dataset):
    """Zarr-backed dataset over shuffled fixed-width multilingual text chunks."""

    def __init__(self, data_dir: str, embedding_dim: int = 768, verbose: bool = True):
        self.data_dir = data_dir
        self.embedding_dim = embedding_dim
        self.root = zarr.open_group(_text_zarr_path(data_dir), mode="r")
        attrs = dict(self.root.attrs)
        if attrs.get("format_version") != 1:
            raise ValueError(
                f"Unsupported text Zarr format_version={attrs.get('format_version')!r}"
            )
        self.chunk_bytes = int(attrs["chunk_bytes"])
        self.langs = list(attrs["languages"])
        self.total = int(self.root["text_len"].shape[0])
        # Stores without embeddings yield a [B, 0] placeholder.
        self.has_embedding = "embedding" in self.root
        if self.has_embedding:
            stored_embedding_dim = int(self.root["embedding"].shape[1])
            if stored_embedding_dim != embedding_dim:
                raise ValueError(
                    f"Text embedding dim mismatch: store has {stored_embedding_dim}, "
                    f"expected {embedding_dim}"
                )
        else:
            self.embedding_dim = 0
        if "language_rows" in attrs:
            self.lang_sizes = np.asarray(
                [int(attrs["language_rows"].get(lang, 0)) for lang in self.langs],
                dtype=np.int64,
            )
        else:
            language_ids = np.asarray(self.root["language_id"][:])
            self.lang_sizes = np.bincount(language_ids, minlength=len(self.langs))

        if verbose:
            print(
                f"MultilingualTextDataset: {len(self.langs)} languages, {self.total:,} chunks"
            )
            for lang, size in zip(self.langs, self.lang_sizes):
                print(f"  {lang}: {size:,}")

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int) -> dict:
        batch = self.get_batch(np.asarray([idx]))
        return {key: value[0] for key, value in batch.items()}

    def get_batch(self, indices: np.ndarray) -> dict:
        indices = np.asarray(indices, dtype=np.int64)
        order = np.argsort(indices)
        restore_order = np.argsort(order)
        sorted_indices = indices[order]
        text_bytes = np.asarray(self.root["text_bytes"].oindex[sorted_indices])[restore_order]
        text_lens = np.asarray(self.root["text_len"].oindex[sorted_indices])[restore_order]
        if self.has_embedding:
            embeddings = np.asarray(self.root["embedding"].oindex[sorted_indices])[restore_order]
        else:
            embeddings = np.zeros((len(indices), 0), dtype=np.float32)
        language_ids = np.asarray(self.root["language_id"].oindex[sorted_indices])[restore_order]
        texts = [
            raw[:int(length)].tobytes().decode("utf-8")
            for raw, length in zip(text_bytes, text_lens)
        ]
        lang_codes = np.zeros((len(indices), len(self.langs)), dtype=bool)
        lang_codes[np.arange(len(indices)), language_ids] = True
        return {"text": texts, "embedding": embeddings, "lang_code": lang_codes}


@dataclass
class _IndexStream:
    indices: np.ndarray
    cursor: int = 0

    def draw(self, n: int, rng: np.random.RandomState) -> np.ndarray:
        if n == 0:
            return np.empty((0,), dtype=np.int64)
        out = np.empty((n,), dtype=np.int64)
        filled = 0
        while filled < n:
            if self.cursor >= len(self.indices):
                rng.shuffle(self.indices)
                self.cursor = 0
            take = min(n - filled, len(self.indices) - self.cursor)
            out[filled : filled + take] = self.indices[self.cursor : self.cursor + take]
            self.cursor += take
            filled += take
        return out


class MixedMultilingualTextDataset(torch.utils.data.Dataset):
    """Mixture over multiple compatible text Zarr stores."""

    def __init__(
        self,
        data_dirs: tuple[str, ...] | list[str],
        embedding_dim: int = 768,
        mix: tuple[float, ...] | list[float] | None = None,
        seed: int = 0,
        verbose: bool = True,
    ):
        self.datasets = [
            MultilingualTextDataset(path, embedding_dim, verbose=False)
            for path in data_dirs
        ]
        if not self.datasets:
            raise ValueError("at least one dataset is required")
        self.data_dirs = tuple(str(path) for path in data_dirs)
        self.embedding_dim = self.datasets[0].embedding_dim
        self.mix = normalize_text_data_mix(len(self.datasets), mix)
        for path, ds, weight in zip(self.data_dirs, self.datasets, self.mix):
            if len(ds) == 0 and weight > 0:
                raise ValueError(f"Text Zarr {path} has zero rows but positive mix weight")
        self.rng = np.random.RandomState(seed)
        self.streams = [
            _IndexStream(np.arange(len(ds), dtype=np.int64))
            for ds in self.datasets
        ]
        for stream in self.streams:
            self.rng.shuffle(stream.indices)

        base = self.datasets[0]
        self.chunk_bytes = base.chunk_bytes
        self.langs = list(base.langs)
        for path, ds in zip(self.data_dirs[1:], self.datasets[1:]):
            if ds.chunk_bytes != self.chunk_bytes:
                raise ValueError(
                    f"Text Zarr {path} has chunk_bytes={ds.chunk_bytes}, "
                    f"expected {self.chunk_bytes}"
                )
            if list(ds.langs) != self.langs:
                raise ValueError(f"Text Zarr {path} has incompatible languages")
            if ds.embedding_dim != self.embedding_dim:
                raise ValueError(
                    f"Text Zarr {path} has embedding_dim={ds.embedding_dim}, "
                    f"expected {self.embedding_dim}"
                )
        self.total = sum(len(ds) for ds in self.datasets)
        self.lang_sizes = sum((ds.lang_sizes for ds in self.datasets))

        if verbose:
            pieces = ", ".join(
                f"{path}={weight:.3f}" for path, weight in zip(self.data_dirs, self.mix)
            )
            print(
                f"MixedMultilingualTextDataset: {len(self.datasets)} stores, "
                f"{self.total:,} rows, mix [{pieces}]"
            )

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int) -> dict:
        idx = int(idx)
        for ds in self.datasets:
            if idx < len(ds):
                return ds[idx]
            idx -= len(ds)
        raise IndexError(idx)

    def sample_batch(self, batch_size: int) -> dict:
        source_ids = self.rng.choice(
            len(self.datasets), size=batch_size, replace=True, p=self.mix
        )
        texts: list[str | None] = [None] * batch_size
        embeddings = None
        lang_code = None
        for source_id, ds in enumerate(self.datasets):
            positions = np.flatnonzero(source_ids == source_id)
            if len(positions) == 0:
                continue
            indices = self.streams[source_id].draw(len(positions), self.rng)
            part = ds.get_batch(indices)
            if embeddings is None:
                embeddings = np.empty(
                    (batch_size, part["embedding"].shape[1]),
                    dtype=part["embedding"].dtype,
                )
                lang_code = np.empty(
                    (batch_size, part["lang_code"].shape[1]),
                    dtype=part["lang_code"].dtype,
                )
            for dst, text in zip(positions, part["text"]):
                texts[int(dst)] = text
            embeddings[positions] = part["embedding"]
            lang_code[positions] = part["lang_code"]

        assert embeddings is not None and lang_code is not None
        return {
            "text": [str(text) for text in texts],
            "embedding": embeddings,
            "lang_code": lang_code,
            "source_id": source_ids.astype(np.int16),
        }


def _concat_examples(batch: dict, n: int) -> dict:
    """Join each group of `n` consecutive examples (B*n -> B) with newlines; the
    group's first example supplies embedding / lang_code / source_id."""
    if n <= 1:
        return batch
    texts = batch["text"]
    B = len(texts) // n
    out = {"text": ["\n".join(texts[i * n : (i + 1) * n]) for i in range(B)]}
    for key in ("embedding", "lang_code", "source_id"):
        if key in batch:
            out[key] = np.ascontiguousarray(batch[key][:: n][:B])  # first of each group
    if "epoch" in batch:
        out["epoch"] = batch["epoch"]
    return out


def text_worker_fn(
    input_queue: mp.Queue | None,
    output_queue: mp.Queue,
    shutdown_event: SyncEvent,
    worker_id: int,
    num_workers: int,
    data_dir: str,
    embedding_dim: int,
    batch_size: int,
    seed: int,
    data_dirs: tuple[str, ...] | list[str] | None = None,
    data_mix: tuple[float, ...] | list[float] | None = None,
    num_texts_per_example: int = 1,
):
    rng = np.random.RandomState(seed + worker_id)
    resolved_dirs = resolve_text_data_dirs(data_dir, data_dirs)
    if len(resolved_dirs) == 1:
        dataset = MultilingualTextDataset(resolved_dirs[0], embedding_dim, verbose=(worker_id == 0))
    else:
        dataset = MixedMultilingualTextDataset(
            resolved_dirs,
            embedding_dim,
            mix=data_mix,
            seed=seed + worker_id,
            verbose=(worker_id == 0),
        )

    if isinstance(dataset, MixedMultilingualTextDataset):
        epoch = 0.0
        while not shutdown_event.is_set():
            batch = dataset.sample_batch(batch_size * num_texts_per_example)
            batch = _concat_examples(batch, num_texts_per_example)
            epoch += batch_size * num_texts_per_example / len(dataset)
            batch["epoch"] = epoch
            while not shutdown_event.is_set():
                try:
                    output_queue.put(batch, timeout=1)
                    break
                except queue.Full:
                    continue
        return

    all_indices = np.arange(worker_id, len(dataset), num_workers)

    epoch = 0.0
    pending_indices = np.empty((0,), dtype=np.int64)

    draw = batch_size * num_texts_per_example  # rows drawn per output batch
    while not shutdown_event.is_set():
        rng.shuffle(all_indices)
        pending_indices = np.concatenate([pending_indices, all_indices])
        n_complete = len(pending_indices) // draw * draw
        for start in range(0, n_complete, draw):
            if shutdown_event.is_set():
                return

            batch_indices = pending_indices[start : start + draw]
            batch = dataset.get_batch(batch_indices)
            batch = _concat_examples(batch, num_texts_per_example)
            epoch += len(batch_indices) / len(dataset)
            batch["epoch"] = epoch

            while not shutdown_event.is_set():
                try:
                    output_queue.put(batch, timeout=1)
                    break
                except queue.Full:
                    continue
        pending_indices = pending_indices[n_complete:]


def load_vocab_prep_args(path: str) -> dict:
    """The prep args prepare_vocab_zarr.py writes next to vocab.zarr (incl. the
    tokenizer dataset/split that `tokenizer_id` refers to)."""
    args_path = os.path.join(path, "args.yaml")
    if not os.path.exists(args_path):
        raise FileNotFoundError(
            f"{args_path} missing; rebuild the store with scripts/prepare_vocab_zarr.py"
        )
    with open(args_path) as f:
        return yaml.safe_load(f)


class VocabDataset:
    """Batches from vocab.zarr: sequential reads into a shuffle buffer, refilled
    by a background thread. The stream is deterministic given the seed (pod hosts
    must agree on it)."""

    def __init__(
        self,
        path: str,
        batch_size: int,
        shuffle_buffer_size: int = 65536,
        seed: int = 0,
    ):
        zarr_path = os.path.join(path, "vocab.zarr")

        prep_args = load_vocab_prep_args(path)
        self.tokenizers_dataset = prep_args["tokenizers_dataset"]
        self.tokenizers_split = prep_args["tokenizers_split"]

        self.root = zarr.open_group(zarr_path, mode="r")
        self.keys = list(self.root.array_keys())
        self.n = self.root["input_bytes"].shape[0]
        self.batch_size = batch_size
        self.shuffle_buffer_size = min(shuffle_buffer_size, self.n)
        assert self.shuffle_buffer_size % batch_size == 0, (
            f"shuffle_buffer_size ({self.shuffle_buffer_size}) must be a multiple of batch_size ({batch_size})"
        )
        self.rng = np.random.default_rng(seed)
        self._disk_cursor = 0
        self._buffer = None
        self._buf_cursor = 0

        stats = load_vocab_stats(os.path.join(path, "vocab_stats.npz"))
        # num_tokenizers sizes the embedding table (max id + 1); tokenizer_ids are
        # the ids actually built (a sparse subset for e.g. the test split).
        self.num_tokenizers = stats["num_tokenizers"]
        self.tokenizer_ids = stats["tokenizer_ids"]
        self.num_special = int(stats["num_special_per_tokenizer"].max())

        (
            self.tokenizer_id_to_normalizer_id,
            self.num_normalizers,
        ) = load_vocab_normalizer_ids(
            self.tokenizers_dataset,
            num_tokenizers=self.num_tokenizers,
            tokenizer_ids=self.tokenizer_ids,
        )

        self._buf_q = queue.Queue(maxsize=1)
        # Started by the first get_batch, so set_start_step can still move the stream.
        self._reader = None

    def set_start_step(self, start_step: int) -> None:
        """Replay the stream (cursor and shuffle rng, without reading skipped
        buffers) to where a run resuming at `start_step` left it. Must precede
        the first get_batch."""
        if self._reader is not None:
            raise RuntimeError(
                "set_start_step after the reader thread started: the buffers it "
                "already produced are off the pre-seek stream.")
        if not start_step:
            return
        rows = start_step * self.batch_size
        n_buffers, rem = divmod(rows, self.shuffle_buffer_size)
        for _ in range(n_buffers):
            # _fill_buffer's effect on the stream, without the read.
            self._disk_cursor = (self._disk_cursor + self.shuffle_buffer_size) % self.n
            self.rng.permutation(self.shuffle_buffer_size)
        if rem:
            self._buffer = self._fill_buffer()
            self._buf_cursor = rem

    def _ensure_reader(self):
        if self._reader is None:
            self._reader = threading.Thread(target=self._prefetch_loop, daemon=True)
            self._reader.start()

    def _fill_buffer(self):
        """Read and shuffle the next buffer (wrapping at the end of the store).
        Only this touches `_disk_cursor` and `rng`, so the stream does not depend
        on thread timing."""
        start = self._disk_cursor
        end = start + self.shuffle_buffer_size
        if end <= self.n:
            indices = np.arange(start, end)
        else:
            indices = np.concatenate([np.arange(start, self.n), np.arange(0, end - self.n)])
        self._disk_cursor = end % self.n
        buffer = {key: self.root[key][indices] for key in self.keys}
        perm = self.rng.permutation(self.shuffle_buffer_size)
        return {key: buffer[key][perm] for key in self.keys}

    def _prefetch_loop(self):
        while True:
            self._buf_q.put(self._fill_buffer())

    def get_batch(self) -> dict[str, np.ndarray]:
        self._ensure_reader()
        if self._buffer is None or self._buf_cursor + self.batch_size > len(self._buffer[self.keys[0]]):
            self._buffer = self._buf_q.get()
            self._buf_cursor = 0
        batch = {key: self._buffer[key][self._buf_cursor : self._buf_cursor + self.batch_size] for key in self.keys}
        self._buf_cursor += self.batch_size
        batch["normalizer_ids"] = self.tokenizer_id_to_normalizer_id[batch["tokenizer_id"]]
        return batch


def load_vocab_stats(stats_path: str) -> dict:
    data = np.load(stats_path, allow_pickle=True)
    return {
        "num_tokenizers": int(data["num_tokenizers"]),
        "tokenizer_ids": np.asarray(data["tokenizer_ids"], dtype=np.int64),
        "num_special_per_tokenizer": data["num_special_per_tokenizer"],
    }


def load_vocab_normalizer_ids(
    tokenizers_dataset: str,
    num_tokenizers: int,
    tokenizer_ids: np.ndarray,
) -> tuple[np.ndarray, int]:
    """The normalizer-head labels: tokenizer id -> global normalizer id."""
    from int.normalization import load_normalizers

    loaded = load_normalizers(tokenizers_dataset)
    num_normalizers = len(loaded.by_normalizer_id)
    tokenizer_id_to_normalizer_id = np.full(num_tokenizers, -1, dtype=np.int32)
    for tokenizer_id, normalizer_id in loaded.per_tokenizer_normalizer_id.items():
        if 0 <= tokenizer_id < num_tokenizers:
            tokenizer_id_to_normalizer_id[tokenizer_id] = normalizer_id

    # Only the built ids need a normalizer.
    missing_tokenizer_ids = np.asarray(tokenizer_ids)[
        tokenizer_id_to_normalizer_id[tokenizer_ids] == -1]
    if len(missing_tokenizer_ids):
        raise ValueError(
            f"{tokenizers_dataset} has no normalizer for tokenizer_ids "
            f"{missing_tokenizer_ids.tolist()}"
        )
    return tokenizer_id_to_normalizer_id, num_normalizers
