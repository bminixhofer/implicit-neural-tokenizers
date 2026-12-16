"""Build `vocab.zarr`: packed trie paths of every tokenizer, globally shuffled.

Usage:
    python scripts/prepare_vocab_zarr.py --tokenizers-dataset <ds> --num-tokenizers 1000 --output-dir <dir>
"""

import argparse
import itertools
import multiprocessing as mp
import os
import shutil
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml
import zarr
from tqdm.auto import tqdm
from zarr.codecs import BloscCodec

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from int.utils import (
    Trie,
    _prepare_vocab_tensors_single,
    get_dataset,
    load_normalizer_registry,
    tokenizer_from_dataset,
)


_STREAM_KEYS = ("input_bytes", "position_ids", "edge_labels",
                "is_token_labels", "attention_mask", "segment_ids")
_PACKED_KEYS = ("is_token_labels", "attention_mask", "special_mask")


def _prepare_rows(tensors, tokenizer_id: int):
    """One tokenizer's rows in final on-disk form (bitpacked + tokenizer_id column)."""
    input_bytes = tensors["input_bytes"]
    special_mask = input_bytes == -1
    rows = {k: tensors[k] for k in _STREAM_KEYS}
    rows["special_mask"] = special_mask
    for key in _PACKED_KEYS:
        rows[key] = np.packbits(rows[key], axis=-1)
    rows["tokenizer_id"] = np.full(input_bytes.shape[0], tokenizer_id, dtype=np.int32)
    return rows


def _accumulate_ngram_counts(tensors, unigram, bigram):
    """Fold one tokenizer's byte statistics into the running global counts."""
    input_bytes = tensors["input_bytes"]
    valid = tensors["attention_mask"] & ~(input_bytes == -1)
    unigram += np.bincount(input_bytes[valid], minlength=256).astype(np.float64)
    segment_ids = tensors["segment_ids"]
    valid_pair = (valid[:, 1:] & valid[:, :-1]
                  & (segment_ids[:, 1:] == segment_ids[:, :-1]))
    np.add.at(bigram, (input_bytes[:, :-1][valid_pair], input_bytes[:, 1:][valid_pair]), 1)


class ShuffledVocabWriter:
    """External shuffle: `add()` scatters rows uniformly over temporary zarr buckets,
    `finish()` appends the buckets in random order, each shuffled in RAM.

    The shuffle must be global: VocabDataset reads contiguous slices of the store.
    """

    def __init__(self, zarr_path: str, chunk_rows: int, num_buckets: int, seed: int):
        self.zarr_path = zarr_path
        self.chunk_rows = chunk_rows
        self.num_buckets = num_buckets
        self.rng = np.random.default_rng(seed)
        self.compressor = BloscCodec(cname="zstd", clevel=3)
        self.tmp_path = zarr_path + ".buckets"
        if os.path.exists(self.tmp_path):
            shutil.rmtree(self.tmp_path)
        self.buckets = zarr.open_group(self.tmp_path, mode="w")
        self.unigram = np.ones(256, dtype=np.float64)
        self.bigram = np.ones((256, 256), dtype=np.float64)
        self.keys: list[str] | None = None
        self.staged: list[dict[str, list]] = [{} for _ in range(num_buckets)]
        self.staged_rows = np.zeros(num_buckets, dtype=np.int64)
        self.total = 0

    def _create(self, rows) -> None:
        self.keys = list(rows)
        for key, arr in rows.items():
            for b in range(self.num_buckets):
                self.buckets.create_array(
                    f"{b}/{key}", shape=(0,) + arr.shape[1:], dtype=arr.dtype,
                    chunks=(min(self.chunk_rows, 4096),) + arr.shape[1:],
                    compressors=self.compressor)

    def _flush(self, b: int) -> None:
        parts = self.staged[b]
        if not parts:
            return
        for key in self.keys:
            self.buckets[f"{b}/{key}"].append(np.concatenate(parts[key], axis=0))
        self.staged[b] = {}
        self.staged_rows[b] = 0

    def add(self, tensors, tokenizer_id: int) -> None:
        _accumulate_ngram_counts(tensors, self.unigram, self.bigram)
        rows = _prepare_rows(tensors, tokenizer_id)
        if self.keys is None:
            self._create(rows)
        n = rows["input_bytes"].shape[0]
        assignment = self.rng.integers(0, self.num_buckets, size=n)
        for b in range(self.num_buckets):
            take = np.flatnonzero(assignment == b)
            if not take.size:
                continue
            staged = self.staged[b]
            for key in self.keys:
                staged.setdefault(key, []).append(rows[key][take])
            self.staged_rows[b] += take.size
            if self.staged_rows[b] >= self.chunk_rows:
                self._flush(b)
        self.total += n

    def finish(self):
        for b in range(self.num_buckets):
            self._flush(b)
        print(f"Bucketed {self.total} chunks into {self.num_buckets} buckets; "
              "writing final store...")
        root = zarr.open_group(self.zarr_path, mode="w")
        for key in self.keys:
            src = self.buckets[f"0/{key}"]
            root.create_array(
                key, shape=(0,) + src.shape[1:], dtype=src.dtype,
                chunks=(min(self.chunk_rows, max(1, self.total)),) + src.shape[1:],
                compressors=self.compressor)
        for b in tqdm(self.rng.permutation(self.num_buckets),
                      desc="Concatenating buckets", unit=" bkt"):
            loaded = {key: np.asarray(self.buckets[f"{b}/{key}"][:]) for key in self.keys}
            perm = self.rng.permutation(loaded["input_bytes"].shape[0])
            for key in self.keys:
                root[key].append(loaded[key][perm])
        shutil.rmtree(self.tmp_path)
        for key in self.keys:
            print(f"  {key}: {root[key].shape} {root[key].dtype}")
        unigram_logprobs = np.log(self.unigram / self.unigram.sum()).astype(np.float32)
        bigram_logprobs = np.log(
            self.bigram / self.bigram.sum(axis=1, keepdims=True)).astype(np.float32)
        return self.total, unigram_logprobs, bigram_logprobs


def _worker(args):
    """Worker: load tokenizer + build trie + run single-tokenizer prep."""
    (tokenizers_dataset, tokenizer_id, tokenizer_name,
     maxlen, seed, repeat_factor, split) = args
    tokenizer = tokenizer_from_dataset(tokenizers_dataset, tokenizer_id, split)
    trie, _ = Trie.from_tokenizer(tokenizer)
    tensors, metadata = _prepare_vocab_tensors_single(
        tokenizer,
        trie,
        tokenizer_name=tokenizer_name,
        maxlen=maxlen,
        seed=seed,
        repeat_factor=repeat_factor,
    )
    return tokenizer_id, tensors, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizers-dataset", type=str, default="benjamin/tokenizers_top1000_dedup_v2")
    parser.add_argument("--tokenizers-split", type=str, default="train",
                        help="Dataset split; ids are global across splits.")
    parser.add_argument("--num-tokenizers", type=int, default=0,
                        help="Use the first n rows of the split (0 = all); must match the tokfun store.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--maxlen", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--repeat-below-median-frac", type=float, default=0.2,
                        help="Repeat tokenizers with fewer sequences than this fraction of the median (<= 0 disables).")
    parser.add_argument("--shuffle-buckets", type=int, default=64,
                        help="Buckets for the external shuffle; peak RAM is one bucket.")
    parser.add_argument("--chunk-rows", type=int, default=1024,
                        help="Rows per zarr chunk")
    parser.add_argument("--workers", type=int, default=16,
                        help="Worker processes (0 = run in main process)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    args_path = os.path.join(args.output_dir, "args.yaml")
    with open(args_path, "w") as f:
        yaml.safe_dump(vars(args), f, sort_keys=True)
    print(f"Saved args to {args_path}")

    ds = get_dataset(args.tokenizers_dataset, args.tokenizers_split)
    # Everything downstream keys off the dataset's own (split-global) tokenizer ids.
    dataset_ids = [int(row) for row in ds["tokenizer_id"]]
    if args.num_tokenizers:
        if not 0 < args.num_tokenizers <= len(dataset_ids):
            raise SystemExit(
                f"--num-tokenizers={args.num_tokenizers} outside 1..{len(dataset_ids)}")
        keep = dataset_ids[: args.num_tokenizers]
    else:
        keep = dataset_ids
    row_of_id = {tid: i for i, tid in enumerate(dataset_ids)}
    all_names = {tid: ds[row_of_id[tid]]["tokenizer_name"] for tid in keep}
    print(f"Processing {len(keep)} tokenizers (ids {keep[0]}..{keep[-1]}) from "
          f"{args.tokenizers_dataset}[{args.tokenizers_split}] with {args.workers} workers...")

    def iter_jobs(job_args, desc):
        """Yield (tid, tensors, metadata) with at most `window` results in flight."""
        if args.workers <= 0:
            for ja in tqdm(job_args, desc=desc, unit=" tok"):
                yield _worker(ja)
            return
        window = max(4, args.workers)
        ctx = mp.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            pending = deque()
            it = iter(job_args)
            for ja in itertools.islice(it, window):
                pending.append(ex.submit(_worker, ja))
            with tqdm(total=len(job_args), desc=desc, unit=" tok") as bar:
                while pending:
                    result = pending.popleft().result()
                    nxt = next(it, None)
                    if nxt is not None:
                        pending.append(ex.submit(_worker, nxt))
                    bar.update(1)
                    yield result

    zarr_path = os.path.join(args.output_dir, "vocab.zarr")
    writer = ShuffledVocabWriter(
        zarr_path, chunk_rows=args.chunk_rows,
        num_buckets=args.shuffle_buckets, seed=args.seed,
    )
    vocab_metadata = []
    tokenizer_ids = []
    num_seqs_by_id: dict[int, int] = {}

    # Pass 1: every tokenizer once (repeat_factor=1).
    job_args = [
        (args.tokenizers_dataset, tid, all_names[tid],
         args.maxlen, args.seed, 1, args.tokenizers_split)
        for tid in keep
    ]
    for tid, tensors, metadata in iter_jobs(job_args, "Per-tokenizer prep"):
        if tensors is None:
            print(f"  [{tid}] {all_names[tid]} SKIPPED")
            continue
        writer.add(tensors, tid)
        vocab_metadata.append(metadata)
        tokenizer_ids.append(tid)
        if metadata.num_seqs > 0:
            num_seqs_by_id[tid] = metadata.num_seqs
    if len(tokenizer_ids) != len(keep):
        print(f"WARNING: {len(keep) - len(tokenizer_ids)} tokenizer(s) skipped; the "
              "vocab and tokfun stores disagree about which tokenizers exist.")

    # Pass 2: extra packings (copies 1..r-1, seeds from seed + 1) for small tokenizers.
    if args.repeat_below_median_frac > 0 and num_seqs_by_id:
        median = float(np.median(list(num_seqs_by_id.values())))
        target = args.repeat_below_median_frac * median
        repeat_jobs = []
        for tid, num_seqs in num_seqs_by_id.items():
            extra = int(np.ceil(target / num_seqs)) - 1
            if num_seqs < target and extra > 0:
                repeat_jobs.append(
                    (args.tokenizers_dataset, tid, all_names[tid],
                     args.maxlen, args.seed + 1, extra, args.tokenizers_split))
        print(f"Median packed-sequence count: {median:.0f}, target: {target:.0f}")
        print(f"Repeating {len(repeat_jobs)} / {len(num_seqs_by_id)} tokenizers "
              f"below {args.repeat_below_median_frac:.0%} of the median.")
        if repeat_jobs:
            factors = sorted(j[-2] + 1 for j in repeat_jobs)
            print(f"  repeat factors: min={factors[0]}, max={factors[-1]}, "
                  f"median={int(np.median(factors))}")
            for tid, tensors, _ in iter_jobs(repeat_jobs, "Repeating small tokenizers"):
                if tensors is not None:
                    writer.add(tensors, tid)

    print("Finalizing (external shuffle + global stats)...")
    num_chunks_total, unigram_logprobs, bigram_logprobs = writer.finish()
    num_special_per_tokenizer = np.array([m.num_special for m in vocab_metadata])
    stats_path = os.path.join(args.output_dir, "vocab_stats.npz")
    np.savez(
        stats_path,
        unigram_logprobs=unigram_logprobs,
        bigram_logprobs=bigram_logprobs,
        # The tokenizer embedding is indexed by dataset id.
        num_tokenizers=max(tokenizer_ids) + 1,
        tokenizer_ids=np.asarray(tokenizer_ids, dtype=np.int64),
        num_special_per_tokenizer=num_special_per_tokenizer,
    )
    print(f"Saved stats to {stats_path}")

    # Normalizer ids are global (the dataset's `normalizers` config); check that the
    # registry covers every tokenizer of this build, via normalizer_fingerprint.
    registry_dataset = args.tokenizers_dataset
    registry = load_normalizer_registry(registry_dataset)
    fp_ds = ds.select_columns(["tokenizer_id", "normalizer_fingerprint"])
    fingerprint_of = {int(r["tokenizer_id"]): r["normalizer_fingerprint"] for r in fp_ds}
    missing = sorted({
        tid for tid in tokenizer_ids
        if fingerprint_of.get(tid) not in registry.fingerprint_to_id
    })
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(tokenizer_ids)} tokenizer(s) have a normalizer "
            f"absent from {registry_dataset}'s registry (first few: {missing[:5]})."
        )
    n_used = len({registry.fingerprint_to_id[fingerprint_of[t]] for t in tokenizer_ids})
    print(
        f"{registry_dataset} covers this build: {n_used} of its "
        f"{registry.num_normalizers} normalizers are used by the "
        f"{len(tokenizer_ids)} tokenizers here"
    )

    total_size = 0
    for dirpath, _, filenames in os.walk(zarr_path):
        for fname in filenames:
            total_size += os.path.getsize(os.path.join(dirpath, fname))
    print(f"\nTotal zarr size: {total_size / 1024 / 1024:.1f} MB")
    print(f"Chunks: {num_chunks_total}, Tokenizers: {len(vocab_metadata)}")


if __name__ == "__main__":
    main()
