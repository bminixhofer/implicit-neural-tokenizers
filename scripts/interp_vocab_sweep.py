"""Store the vocabularies decoded along straight lines between tokenizer embeddings.

For every pair (a, b) of --rows and every lambda on a uniform grid, BFS-decode
(1 - lambda) * table[a] + lambda * table[b] with the greedy BFS of cma_vocab_probe.py.

Output, under --output (local or gs://):

  meta.json          checkpoint, step, rows, tokenizer names, lambdas, the BFS settings, the table
                     rows, and the Jaccard of the decoded rows against cma_vocab_probe.py's cache
  pair_AAA_BBB.npz   the --num-lambdas vocabularies of one pair in lambda order, in
                     load_vocab_cache's layout (token_bytes, token_lens, row_splits) plus
                     lambdas, frontier_overflow and capped

A rerun resumes after the last finished pair.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torchax

jax.config.update("jax_compilation_cache_dir", "/dev/shm/jax_cache")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cma_vocab_probe import load_vocab_cache, make_queued_bfs  # noqa: E402

from int.checkpoint import VOCAB_TOK_KEY, is_hf_int_checkpoint, load_int_checkpoint  # noqa: E402
from int.config import checkpoint_path  # noqa: E402
from int.infer import MAX_COMPLETIONS  # noqa: E402
from int.model import VocabINT  # noqa: E402
from int.utils import dataset_row_for_tokenizer  # noqa: E402


def lane_arrays(token_bytes_buffer: np.ndarray, token_offsets: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """One lane's BFS output as (concatenated token bytes, token lengths), in BFS order. The tokens of
    depth d (length d + 1) are rows offsets[d - 1]:offsets[d]."""
    offsets = token_offsets.astype(np.int64)
    total = int(offsets[-1]) if len(offsets) else 0
    rows = token_bytes_buffer[:total]
    lens = np.repeat(np.arange(1, len(offsets) + 1), np.diff(offsets, prepend=0))
    keep = np.arange(rows.shape[1])[None, :] < lens[:, None]
    return rows[keep], lens


def as_set(token_bytes: np.ndarray, token_lens: np.ndarray) -> set[bytes]:
    data = token_bytes.tobytes()
    ends = np.cumsum(token_lens)
    return {data[s:e] for s, e in zip((ends - token_lens).tolist(), ends.tolist())}


def jaccard(a: set[bytes], b: set[bytes]) -> float:
    return len(a & b) / max(len(a | b), 1)


def save_pair(path, lambdas: np.ndarray, vocabs: list[tuple]) -> None:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        token_bytes=np.concatenate([v[0] for v in vocabs]),
        token_lens=np.concatenate([v[1] for v in vocabs]).astype(np.int64),
        row_splits=np.cumsum([0] + [len(v[1]) for v in vocabs]).astype(np.int64),
        lambdas=lambdas,
        frontier_overflow=np.array([v[2] for v in vocabs]),
        capped=np.array([len(v[1]) >= MAX_COMPLETIONS for v in vocabs]),
    )
    path.write_bytes(buf.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--step", type=int, default=-1)
    parser.add_argument("--rows", default="0,1,2,3,4,5,6,7,8,9",
                        help="comma list of table rows; every pair of them is swept")
    parser.add_argument("--num-lambdas", type=int, default=33)
    parser.add_argument("--max-depth", type=int, default=64)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    # cma_vocab_probe.py's: the decode is not exactly batch-size invariant.
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", required=True, help="output directory, local or gs://")
    args = parser.parse_args()

    config, raw_weights, step = load_int_checkpoint(args.checkpoint, args.step)
    dataset = config.tokenizers_dataset
    table = np.asarray(raw_weights[VOCAB_TOK_KEY], dtype=np.float32)
    rows = [int(r) for r in args.rows.split(",")]
    assert max(rows) < len(table), f"rows {rows} exceed the table ({len(table)} rows)"
    names = {r: dataset_row_for_tokenizer(dataset, r)["tokenizer_name"] for r in rows}
    lambdas = np.linspace(0.0, 1.0, args.num_lambdas)
    print(f"Loaded {args.checkpoint} @ step {step}, table {table.shape}")
    for r in rows:
        print(f"  row {r}: {names[r]} (norm {np.linalg.norm(table[r]):.3f})")

    settings = {"step": step, "num_lambdas": args.num_lambdas, "max_depth": args.max_depth,
                "score_threshold": args.score_threshold, "batch_size": args.batch_size}
    out_dir = checkpoint_path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text())["settings"]
        if previous != settings:
            raise SystemExit(f"{meta_path} was written with {previous}, not {settings}; "
                             "use another --output")

    pairs = list(itertools.combinations(rows, 2))
    pair_path = {pair: out_dir / f"pair_{pair[0]:03d}_{pair[1]:03d}.npz" for pair in pairs}
    todo = [pair for pair in pairs if not pair_path[pair].exists()]
    print(f"{len(pairs)} pairs, {len(pairs) - len(todo)} already done -> {out_dir}")

    devices = jax.devices()
    lanes = 4 * len(devices)
    weights = {k: jnp.asarray(v) for k, v in raw_weights.items()}
    vocab_weights = {k[len("vocab_int."):]: v for k, v in weights.items()
                     if k.startswith("vocab_int.")}

    with torchax.default_env() as env:
        bfs = make_queued_bfs(
            env=env, vocab_model=VocabINT(config.vocab), vocab_weights=vocab_weights,
            score_head_weight=weights["score_head.weight"], config=config.vocab,
            max_depth=args.max_depth, score_threshold=args.score_threshold,
            batch_size=args.batch_size, devices=devices, embed_dim=table.shape[1])

        t0 = time.time()
        row_vocabs = dict(zip(rows, (as_set(*v) for v in bfs(table[rows], decode=lane_arrays))))
        print(f"decoded {len(rows)} rows in {time.time() - t0:.0f}s incl. compile")
        cache_root = (
            out_dir
            if is_hf_int_checkpoint(args.checkpoint) and not Path(args.checkpoint).is_dir()
            else checkpoint_path(args.checkpoint)
        )
        cache_path = cache_root / (
            f"bfs_train_vocabs_step{step}_depth{args.max_depth}_thr{args.score_threshold}.npz")
        cached = load_vocab_cache(cache_path)
        row_check = {
            r: {"n": len(row_vocabs[r]),
                "jaccard_cached": jaccard(row_vocabs[r], cached[r]) if r < len(cached) else None}
            for r in rows}
        for r in rows:
            print(f"  row {r}: n={row_check[r]['n']} "
                  f"jaccard vs cached reconstruction={row_check[r]['jaccard_cached']}")
        del row_vocabs, cached

        meta = {
            "checkpoint": args.checkpoint, "tokenizers_dataset": dataset, "settings": settings,
            "rows": rows, "names": {str(r): names[r] for r in rows},
            "lambdas": lambdas.tolist(),
            "table_shape": list(table.shape),
            "table_rows": {str(r): table[r].tolist() for r in rows},
            "row_check": {str(r): row_check[r] for r in rows},
            "complete": False,
        }
        meta_path.write_text(json.dumps(meta, indent=1))

        points = [(pair, i) for pair in todo for i in range(len(lambdas))]
        pending: dict[tuple[int, int], list] = {}
        t0 = time.time()
        finished = 0
        # Saving runs beside the BFS; each save is joined when the next pair completes.
        previous_save = None
        with ThreadPoolExecutor(max_workers=1) as saver:
            for start in range(0, len(points), lanes):
                chunk = points[start:start + lanes]
                embeds = np.stack([
                    (1 - lambdas[i]) * table[a] + lambdas[i] * table[b] for (a, b), i in chunk
                ]).astype(np.float32)
                overflowed: set[int] = set()
                vocabs = bfs(embeds, overflowed, decode=lane_arrays)
                for lane, (pair, i) in enumerate(chunk):
                    slot = pending.setdefault(pair, [None] * len(lambdas))
                    slot[i] = (*vocabs[lane], lane in overflowed)
                    if all(v is not None for v in slot):
                        if previous_save is not None:
                            previous_save.result()
                        previous_save = saver.submit(save_pair, pair_path[pair], lambdas, slot)
                        del pending[pair]
                        finished += 1
                        sizes = [len(v[1]) for v in slot]
                        decoded = min(start + lanes, len(points))
                        print(f"  pair {pair[0]}-{pair[1]} decoded ({finished}/{len(todo)}): "
                              f"n {sizes[0]} -> {sizes[-1]}, min {min(sizes)}, max {max(sizes)}, "
                              f"overflow {sum(v[2] for v in slot)}; "
                              f"{(time.time() - t0) / decoded:.2f}s/decode", flush=True)
            if previous_save is not None:
                previous_save.result()

        meta["complete"] = True
        meta["sweep_seconds"] = time.time() - t0
        meta_path.write_text(json.dumps(meta, indent=1))
    print(f"done: {len(pairs)} pairs in {out_dir}")


if __name__ == "__main__":
    main()
