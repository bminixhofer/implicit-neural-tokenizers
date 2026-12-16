"""Score the vocabularies on every line between two reference embeddings against held-out tokenizers.

For every pair (a, b) of --rows and every interior lambda of a uniform grid,
BFS-decode (1 - lambda) * table[a] + lambda * table[b] with the greedy BFS of
cma_vocab_probe.py and score the vocabulary against the gold vocabulary of every
--tokenizer-ids tokenizer. The table rows are scored the same way; together they
give the best F1 reachable without search: the best reference tokenizer, or the
best point on a line between two of them. The vocabularies are not kept.

Output (--output, one npz, local or gs://), metrics = (precision, recall, F1):

  row_scores    [rows, tids, 3]
  row_sizes     [rows]                    vocabulary size
  row_overflow  [rows]                    the BFS frontier was truncated
  scores        [pairs, lambdas - 2, tids, 3]
  sizes         [pairs, lambdas - 2]
  overflow      [pairs, lambdas - 2]
  done          [pairs, lambdas - 2]
  rows, pairs, lambdas, tokenizer_ids, settings (json)

The file is rewritten every --save-every points and a rerun continues from it.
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
import wandb

jax.config.update("jax_compilation_cache_dir", "/dev/shm/jax_cache")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cma_vocab_probe import f1_metrics, make_queued_bfs  # noqa: E402

from int.checkpoint import VOCAB_TOK_KEY, load_int_checkpoint  # noqa: E402
from int.config import checkpoint_path  # noqa: E402
from int.infer import MAX_COMPLETIONS  # noqa: E402
from int.model import VocabINT  # noqa: E402
from int.utils import Trie, tokenizer_from_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--step", type=int, default=-1)
    parser.add_argument("--rows", default=None,
                        help="comma list of table rows whose pairs are scored; default all")
    parser.add_argument("--tokenizer-ids",
                        default="1011,1012,1016,1017,1041,1065,1078,1082,1085,1088",
                        help="held-out tokenizers to score against; default = cma_vocab_probe.py's")
    parser.add_argument("--tokenizers-split", default="test")
    parser.add_argument("--num-lambdas", type=int, default=9,
                        help="grid size including both ends; the ends are the rows themselves")
    parser.add_argument("--max-depth", type=int, default=64)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    # cma_vocab_probe.py's: the decode is not exactly batch-size invariant.
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--chunk", type=int, default=64,
                        help="points decoded per dispatch; one chunk of vocabularies is "
                             "scored on the host while the next is decoded")
    parser.add_argument("--save-every", type=int, default=1024)
    parser.add_argument("--name", default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config, raw_weights, step = load_int_checkpoint(args.checkpoint, args.step)
    table = np.asarray(raw_weights[VOCAB_TOK_KEY], dtype=np.float64)
    rows = (list(range(len(table))) if args.rows is None
            else [int(r) for r in args.rows.split(",")])
    assert max(rows) < len(table), f"rows {rows} exceed the table ({len(table)} rows)"
    tids = [int(t) for t in args.tokenizer_ids.split(",")]
    lambdas = np.linspace(0.0, 1.0, args.num_lambdas)
    interior = lambdas[1:-1]
    pairs = np.array(list(itertools.combinations(rows, 2)))
    print(f"Loaded {args.checkpoint} @ step {step}, table {table.shape}: {len(rows)} rows, "
          f"{len(pairs)} pairs x {len(interior)} lambdas = {len(pairs) * len(interior)} points")

    settings = {"checkpoint": args.checkpoint, "step": step, "rows": rows,
                "tokenizer_ids": tids, "tokenizers_split": args.tokenizers_split,
                "num_lambdas": args.num_lambdas, "max_depth": args.max_depth,
                "score_threshold": args.score_threshold, "batch_size": args.batch_size}
    out = {
        "scores": np.zeros((len(pairs), len(interior), len(tids), 3), dtype=np.float32),
        "sizes": np.zeros((len(pairs), len(interior)), dtype=np.int32),
        "overflow": np.zeros((len(pairs), len(interior)), dtype=bool),
        "done": np.zeros((len(pairs), len(interior)), dtype=bool),
    }
    out_path = checkpoint_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        with np.load(io.BytesIO(out_path.read_bytes())) as saved:
            previous = json.loads(str(saved["settings"]))
            if previous != settings:
                raise SystemExit(f"{out_path} was written with {previous}, not {settings}; "
                                 "use another --output")
            out = {key: saved[key] for key in out}
        print(f"Resuming {out_path}: {int(out['done'].sum())} points done")

    gold = []
    for tid in tids:
        trie, _ = Trie.from_tokenizer(
            tokenizer_from_dataset(config.tokenizers_dataset, tid, args.tokenizers_split))
        gold.append(set(trie.get_all_tokens()))
    print(f"gold vocabulary sizes: {dict(zip(tids, map(len, gold)))}")

    def score(vocab: set[bytes]) -> np.ndarray:
        return np.array([f1_metrics(vocab, g) for g in gold], dtype=np.float32)

    run = None
    if not args.no_wandb:
        run = wandb.init(project="int-eval", name=args.name or out_path.stem,
                         config={**vars(args), "step": step})

    weights = {k: jnp.asarray(v) for k, v in raw_weights.items()}
    vocab_weights = {k[len("vocab_int."):]: v for k, v in weights.items()
                     if k.startswith("vocab_int.")}
    with torchax.default_env() as env:
        bfs = make_queued_bfs(
            env=env, vocab_model=VocabINT(config.vocab), vocab_weights=vocab_weights,
            score_head_weight=weights["score_head.weight"], config=config.vocab,
            max_depth=args.max_depth, score_threshold=args.score_threshold,
            batch_size=args.batch_size, devices=jax.devices(), embed_dim=table.shape[1])

        t0 = time.time()
        row_overflowed: set[int] = set()
        row_vocabs = bfs(table[rows], row_overflowed)
        out["row_scores"] = np.stack([score(v) for v in row_vocabs])
        out["row_sizes"] = np.array([len(v) for v in row_vocabs], dtype=np.int32)
        out["row_overflow"] = np.isin(np.arange(len(rows)), sorted(row_overflowed))
        del row_vocabs
        best_row = out["row_scores"][:, :, 2].max(0)
        print(f"scored {len(rows)} rows in {time.time() - t0:.0f}s incl. compile; "
              f"best row F1 per tokenizer {np.round(best_row.astype(float), 4).tolist()} "
              f"(mean {best_row.mean():.4f})", flush=True)

        def save() -> None:
            buf = io.BytesIO()
            np.savez_compressed(
                buf, **out, rows=np.array(rows), pairs=pairs, lambdas=lambdas,
                tokenizer_ids=np.array(tids), settings=json.dumps(settings))
            out_path.write_bytes(buf.getvalue())

        def record(index: np.ndarray, vocabs: list[set[bytes]], overflowed: set[int]) -> None:
            for j, (pair, i) in enumerate(index.tolist()):
                out["scores"][pair, i] = score(vocabs[j])
                out["sizes"][pair, i] = len(vocabs[j])
                out["overflow"][pair, i] = j in overflowed
                out["done"][pair, i] = True

        def report(decoded: int) -> None:
            done = out["done"]
            best_line = np.where(done[..., None], out["scores"][..., 2], 0).max((0, 1))
            rate = (time.time() - t0) / decoded
            print(f"  {int(done.sum())}/{done.size} points, {rate:.3f}s/decode; best line F1 "
                  f"mean {best_line.mean():.4f} vs best row {best_row.mean():.4f}; "
                  f"overflow {int(out['overflow'].sum())}, "
                  f"capped {int((out['sizes'] >= MAX_COMPLETIONS).sum())}", flush=True)
            if run is not None:
                wandb.log({
                    "points_done": int(done.sum()), "seconds_per_decode": rate,
                    "best_row_f1": float(best_row.mean()),
                    "best_line_f1": float(best_line.mean()),
                    "best_f1": float(np.maximum(best_row, best_line).mean()),
                    **{f"tid{tid}/best_line_f1": float(best_line[t])
                       for t, tid in enumerate(tids)},
                    **{f"tid{tid}/best_row_f1": float(best_row[t])
                       for t, tid in enumerate(tids)},
                })

        todo = np.argwhere(~out["done"])
        t0 = time.time()
        last_saved = 0
        pending = None
        with ThreadPoolExecutor(max_workers=1) as scorer:
            for start in range(0, len(todo), args.chunk):
                index = todo[start:start + args.chunk]
                a, b = pairs[index[:, 0]].T
                lam = interior[index[:, 1]][:, None]
                overflowed: set[int] = set()
                vocabs = bfs((1 - lam) * table[a] + lam * table[b], overflowed)
                if pending is not None:
                    pending.result()
                    if start - last_saved >= args.save_every:
                        save()
                        last_saved = start
                        report(start + len(index))
                pending = scorer.submit(record, index, vocabs, overflowed)
                del vocabs
            if pending is not None:
                pending.result()
        save()
        if len(todo):
            report(len(todo))

    best_line = out["scores"][..., 2].max((0, 1))
    print(f"done: best row F1 mean {best_row.mean():.4f}, best line F1 mean "
          f"{best_line.mean():.4f}, either {np.maximum(best_row, best_line).mean():.4f} "
          f"-> {out_path}")
    if run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
