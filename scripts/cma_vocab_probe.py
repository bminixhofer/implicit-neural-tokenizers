"""CMA-ES held-out tokenizer probe.

For each held-out tokenizer, CMA-ES searches the INT's tokenizer embedding for the point whose greedy BFS
reconstruction has the highest vocabulary F1 against that tokenizer, starting from the mean row of the
trained table. The baseline is the best F1 of any single table row's reconstruction (cached beside the
checkpoint, resumable).
"""

from __future__ import annotations

import argparse
import io
import json
import queue
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import torchax
import wandb

from int.checkpoint import VOCAB_TOK_KEY, is_hf_int_checkpoint, load_int_checkpoint
from int.config import checkpoint_path
from int.infer import (
    MAX_COMPLETIONS,
    token_buffer_rows,
    MAX_WIDTH,
    _cache_layout_for_vocab,
    _make_vocab_loop,
    _packed_dim,
)
from int.model import VocabINT
from int.utils import Trie, tokenizer_from_dataset
from zett.cma import CMAState

SIGMA0 = 0.1  # per coordinate, so the initial search radius is ~0.1 * sqrt(dim)


def decode_discovered(token_bytes_buffer: np.ndarray, token_offsets: np.ndarray) -> set[bytes]:
    """Host arrays in; a void view per depth keeps trailing zero bytes."""
    discovered = set()
    prev = 0
    for depth, offset in enumerate(np.asarray(token_offsets).tolist()):
        if offset > prev:
            block = np.ascontiguousarray(token_bytes_buffer[prev:offset, :depth + 1])
            discovered.update(block.view(np.dtype((np.void, depth + 1))).ravel().tolist())
        prev = offset
    return discovered


def f1_metrics(discovered: set[bytes], gold: set[bytes]) -> tuple[float, float, float]:
    tp = len(discovered & gold)
    precision = tp / max(len(discovered), 1)
    recall = tp / max(len(gold), 1)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-9)


def make_queued_bfs(env, vocab_model, vocab_weights, score_head_weight, config,
                    max_depth: int, score_threshold: float, batch_size: int,
                    devices, embed_dim: int):
    """Greedy BFS over many embeddings from one work queue shared by all chips, since BFS cost varies
    ~100x between embeddings. Returns `run(embeds, overflowed=None, decode=decode_discovered)`."""
    cache_layout = _cache_layout_for_vocab(config, max_depth)
    packed_dim = _packed_dim(cache_layout)
    num_past_bytes = cache_layout.num_past_bytes
    vocab_loop = _make_vocab_loop(env, vocab_model, score_threshold, max_depth, cache_layout)

    # Depth-0 roots: bytes 0..255, parent -1, score 1.
    init_meta_fp32 = jnp.zeros((2 * MAX_WIDTH, 3), dtype=jnp.float32)
    init_meta_fp32 = init_meta_fp32.at[:256, 0].set(jnp.arange(256, dtype=jnp.float32))
    init_meta_fp32 = init_meta_fp32.at[:, 1].set(-1.0)
    init_meta_fp32 = init_meta_fp32.at[:256, 2].set(1.0)
    current_packed_init = jnp.zeros((2 * MAX_WIDTH, packed_dim), dtype=jnp.uint32).at[
        :, :3
    ].set(init_meta_fp32.view(jnp.uint32))

    def one_lane(weights, head_weight, embed, packed_init):
        rows = token_buffer_rows(MAX_COMPLETIONS, batch_size)
        token_bytes_buffer = jnp.zeros((rows, num_past_bytes), dtype=jnp.uint8)
        token_hidden_buffer = jnp.zeros(
            (rows, head_weight.shape[1]), dtype=jnp.float32)
        (token_bytes_buffer, _, _, _, _, _, _, token_offsets,
         frontier_offered) = vocab_loop(
            batch_size=batch_size,
            vocab_weights=weights,
            score_head_weight=head_weight,
            tokenizer_id=None,
            token_bytes_buffer=token_bytes_buffer,
            token_hidden_buffer=token_hidden_buffer,
            current_packed=packed_init,
            next_packed=jnp.zeros((2 * MAX_WIDTH, packed_dim), dtype=jnp.uint32),
            n_active_candidates=jnp.array(256, dtype=jnp.int32),
            token_offset=jnp.array(0, dtype=jnp.int32),
            tokenizer_embed=embed,
        )
        return token_bytes_buffer[:MAX_COMPLETIONS], token_offsets, frontier_offered

    # Traced under the caller's torchax env; the worker threads only call the per-device executables.
    lane_fn = jax.jit(one_lane)
    placed = [
        (jax.device_put(vocab_weights, d), jax.device_put(score_head_weight, d),
         jax.device_put(current_packed_init, d))
        for d in devices
    ]
    lowered = [
        lane_fn.lower(w, h, jax.device_put(jnp.zeros(embed_dim, jnp.float32), d), p)
        for d, (w, h, p) in zip(devices, placed)
    ]
    pool = ThreadPoolExecutor(len(devices))
    compiled = list(pool.map(lambda lowering: lowering.compile(), lowered))

    def run(embeds: np.ndarray, overflowed: set[int] | None = None, decode=decode_discovered) -> list:
        """embeds [N, D] -> N decoded vocabularies, in order. A frontier beyond MAX_WIDTH silently drops
        the deepest candidates; `overflowed` collects those indices."""
        embeds = np.asarray(embeds, dtype=np.float32)
        jobs = queue.SimpleQueue()
        for j in range(len(embeds)):
            jobs.put(j)
        discovered = [None] * len(embeds)
        over = []

        def worker(i: int) -> None:
            weights, head_weight, packed_init = placed[i]
            while True:
                try:
                    j = jobs.get_nowait()
                except queue.Empty:
                    return
                embed = jax.device_put(embeds[j], devices[i])
                token_bytes, token_offsets, frontier = jax.device_get(
                    compiled[i](weights, head_weight, embed, packed_init))
                if frontier.max() > MAX_WIDTH:
                    over.append(f"{j}(peak {int(frontier.max())})")
                    if overflowed is not None:
                        overflowed.add(j)
                discovered[j] = decode(token_bytes, token_offsets)

        list(pool.map(worker, range(len(devices))))
        if over:
            print(f"  WARNING: BFS frontier hit MAX_WIDTH={MAX_WIDTH} on embeddings {', '.join(over)}")
        return discovered

    return run


def load_vocab_cache(cache_path) -> list[set[bytes]]:
    """Cached per-row BFS vocabs; may hold fewer rows than the table (resume)."""
    if not cache_path.exists():
        return []
    data = np.load(io.BytesIO(cache_path.read_bytes()))
    token_bytes = data["token_bytes"].tobytes()
    byte_starts = np.concatenate([[0], np.cumsum(data["token_lens"])])
    row_splits = data["row_splits"]
    return [
        {
            token_bytes[byte_starts[t]:byte_starts[t + 1]]
            for t in range(row_splits[row], row_splits[row + 1])
        }
        for row in range(len(row_splits) - 1)
    ]


def save_vocab_cache(cache_path, vocabs: list[set[bytes]]) -> None:
    tokens = [token for vocab in vocabs for token in sorted(vocab)]
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        token_bytes=np.frombuffer(b"".join(tokens), dtype=np.uint8),
        token_lens=np.array([len(t) for t in tokens], dtype=np.int64),
        row_splits=np.cumsum([0] + [len(v) for v in vocabs]).astype(np.int64),
    )
    cache_path.write_bytes(buf.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--step", type=int, default=-1)
    parser.add_argument("--tokenizer-ids", type=str,
                        default="1011,1012,1016,1017,1041,1065,1078,1082,1085,1088",
                        help="held-out tokenizers (select_diverse_eval_tokenizers.py)")
    parser.add_argument("--tokenizers-dataset", type=str, default=None)
    parser.add_argument("--tokenizers-split", type=str, default="test")
    parser.add_argument("--popsize", type=int, default=24)
    parser.add_argument("--sigma-min", type=float, default=0.1)
    parser.add_argument("--num-generations", type=int, default=500)
    parser.add_argument("--patience", type=int, default=100,
                        help="stop a tokenizer after this many generations without a better F1")
    parser.add_argument("--max-depth", type=int, default=64)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--name", type=str, default=None, help="wandb run name; default = output stem")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="skip tokenizers --output already holds and continue the wandb run of the same name")
    args = parser.parse_args()

    config, raw_weights, step = load_int_checkpoint(args.checkpoint, args.step)
    lam = args.popsize
    tokenizer_ids = [int(t) for t in args.tokenizer_ids.split(",")]
    search_config = {
        "checkpoint": args.checkpoint, "step": step,
        "sigma0": SIGMA0, "popsize": lam,
        "num_generations": args.num_generations,
        "sigma_min": args.sigma_min, "patience": args.patience,
        "score_threshold": args.score_threshold, "max_depth": args.max_depth,
        "seed": args.seed,
    }

    # The output is flushed after every tokenizer, so it is the resume state.
    results = {}
    if args.resume and checkpoint_path(args.output).exists():
        saved = json.loads(checkpoint_path(args.output).read_text())
        mismatch = {k: (saved.get(k), v) for k, v in search_config.items()
                    if saved.get(k) != v}
        if mismatch:
            raise ValueError(f"--resume against a different search: {mismatch}")
        results = {tid: r for tid, r in saved["results"].items()
                   if int(tid) in tokenizer_ids}
        print(f"Resuming {args.output}: {len(results)} tokenizers done "
              f"({', '.join(results)})")
    if args.tokenizers_dataset is not None:
        config.tokenizers_dataset = args.tokenizers_dataset
    print(f"Loaded {args.checkpoint} @ step {step} "
          f"(tokenizers_dataset={config.tokenizers_dataset})")

    devices = jax.devices()
    weights = {k: jnp.asarray(v) for k, v in raw_weights.items()}
    vocab_weights = {
        k[len("vocab_int."):]: v for k, v in weights.items() if k.startswith("vocab_int.")
    }
    score_head_weight = weights["score_head.weight"]
    vocab_model = VocabINT(config.vocab)

    table = np.asarray(raw_weights[VOCAB_TOK_KEY], dtype=np.float64)
    mean_row = table.mean(axis=0)
    dim = mean_row.size
    print(f"dim={dim} lambda={lam} sigma0={SIGMA0} generations={args.num_generations} "
          f"tokenizers={tokenizer_ids}")

    run = None
    if not args.no_wandb:
        name = args.name or checkpoint_path(args.output).stem
        resume_id = None
        if args.resume:
            # the latest run of this name, in case an earlier attempt crashed before writing anything
            candidates = sorted(
                wandb.Api().runs("int-eval", filters={"display_name": name}),
                key=lambda r: r.created_at)
            if candidates:
                resume_id = candidates[-1].id
                print(f"Resuming wandb run {name} ({resume_id})")
        run = wandb.init(
            project="int-eval",
            name=name,
            id=resume_id,
            resume="must" if resume_id else None,
            config={**vars(args), "step": step, "sigma0": SIGMA0, "search_dim": dim},
            allow_val_change=True,
        )
        wandb.run.log_code()
        # the tids run sequentially, so per-tid curves use the generation as x-axis
        wandb.define_metric("generation")
        wandb.define_metric("tid*", step_metric="generation")

    def wandb_log(data: dict) -> None:
        if run is not None:
            wandb.log(data)

    with torchax.default_env() as env:
        bfs_discover_many = make_queued_bfs(
            env=env, vocab_model=vocab_model, vocab_weights=vocab_weights,
            score_head_weight=score_head_weight, config=config.vocab,
            max_depth=args.max_depth, score_threshold=args.score_threshold,
            batch_size=args.batch_size, devices=devices, embed_dim=dim,
        )

        def bfs_f1(embed: np.ndarray, gold: set[bytes]) -> tuple[float, float, float]:
            return f1_metrics(bfs_discover_many(np.asarray(embed)[None])[0], gold)

        cache_root = (
            checkpoint_path(args.output).parent
            if is_hf_int_checkpoint(args.checkpoint) and not Path(args.checkpoint).is_dir()
            else checkpoint_path(args.checkpoint)
        )
        cache_path = cache_root / (
            f"bfs_train_vocabs_step{step}_depth{args.max_depth}"
            f"_thr{args.score_threshold}.npz")
        train_vocabs = load_vocab_cache(cache_path)
        done_before = len(train_vocabs)
        if done_before < len(table):
            print(f"Reconstructing train-row vocabs {done_before}..{len(table) - 1} "
                  f"-> {cache_path}")
            t_cache = time.time()
            last_saved = done_before
            while len(train_vocabs) < len(table):
                row = len(train_vocabs)
                train_vocabs.extend(
                    bfs_discover_many(table[row:row + 4 * len(devices)]))
                if (len(train_vocabs) - last_saved >= 10
                        or len(train_vocabs) == len(table)):
                    save_vocab_cache(cache_path, train_vocabs)
                    last_saved = len(train_vocabs)
                    rate = ((time.time() - t_cache)
                            / (len(train_vocabs) - done_before))
                    print(f"  cached {len(train_vocabs)}/{len(table)} rows "
                          f"({rate:.1f}s/row)")
        else:
            print(f"Loaded {done_before} cached train-row vocabs from {cache_path}")

        for tid in tokenizer_ids:
            if str(tid) in results:
                print(f"=== tid={tid} already done (best F1="
                      f"{results[str(tid)]['best_f1']:.4f}), skipping")
                continue
            tokenizer = tokenizer_from_dataset(
                config.tokenizers_dataset, tid, args.tokenizers_split)
            trie, _ = Trie.from_tokenizer(tokenizer)
            gold = set(trie.get_all_tokens())

            per_row = [f1_metrics(vocab, gold) for vocab in train_vocabs]
            nearest_row = int(np.argmax([m[2] for m in per_row]))
            near_p, near_r, near_f1 = per_row[nearest_row]
            nearest_train = {
                "row": nearest_row, "f1": near_f1,
                "precision": near_p, "recall": near_r,
                "per_row_f1": [m[2] for m in per_row],
            }
            if run is not None:
                run.summary.update({
                    f"tid{tid}/final/nearest_train_f1": near_f1,
                    f"tid{tid}/final/nearest_train_row": nearest_row,
                })

            x0 = mean_row
            rng = np.random.default_rng(args.seed + tid)
            state = CMAState(x0, SIGMA0, lam, sigma_min=args.sigma_min)
            init_p, init_r, init_f1 = bfs_f1(x0, gold)
            best_f1, best_x, best_pr = init_f1, x0.copy(), (init_p, init_r)
            best_gen = 0
            print(f"=== tid={tid} |gold|={len(gold)} init F1={init_f1:.4f} "
                  f"(P={init_p:.4f} R={init_r:.4f})")
            print(f"  nearest-train row={nearest_row} F1={near_f1:.4f} "
                  f"(P={near_p:.4f} R={near_r:.4f})")

            # logged every generation so it draws as a reference line in the tid's panel
            baseline_log = {f"tid{tid}/nearest_train_f1": near_f1}
            history = [{"generation": 0, "best_f1": best_f1, "gen_best": init_f1,
                        "gen_mean": init_f1, "sigma": state.sigma, "ties_fraction": 0.0}]
            wandb_log({f"tid{tid}/best_f1": best_f1, f"tid{tid}/gen_best": init_f1,
                       f"tid{tid}/gen_mean": init_f1, f"tid{tid}/sigma": state.sigma,
                       f"tid{tid}/ties_fraction": 0.0, "generation": 0} | baseline_log)
            t_start = time.time()
            for gen in range(1, args.num_generations + 1):
                y, z = state.sample(lam, rng)
                candidates = bfs_discover_many(z)
                fitness = np.empty(lam)
                for j, discovered in enumerate(candidates):
                    p, r, f1 = f1_metrics(discovered, gold)
                    fitness[j] = f1
                    if f1 > best_f1:
                        best_f1, best_x, best_pr = f1, z[j].copy(), (p, r)
                        best_gen = gen
                state.tell(y, fitness)
                history.append({
                    "generation": gen, "best_f1": best_f1,
                    "gen_best": float(fitness.max()), "gen_mean": float(fitness.mean()),
                    "sigma": state.sigma, "ties_fraction": state.ties_fraction,
                })
                wandb_log({f"tid{tid}/{k}": v for k, v in history[-1].items()
                           if k != "generation"} | {"generation": gen} | baseline_log)
                stalled = gen - best_gen >= args.patience
                if gen % args.log_every == 0 or gen == args.num_generations or stalled:
                    rate = (time.time() - t_start) / gen
                    print(f"  gen {gen}/{args.num_generations} best={best_f1:.4f} "
                          f"gen_best={fitness.max():.4f} gen_mean={fitness.mean():.4f} "
                          f"sigma={state.sigma:.3f} ties={state.ties_fraction:.2f} "
                          f"({rate:.1f}s/gen)")
                if stalled:
                    print(f"  early stop: no best-F1 improvement since gen {best_gen}")
                    break

            mu_p, mu_r, mu_f1 = bfs_f1(state.mean, gold)
            print(f"  tid={tid} done: best F1={best_f1:.4f} "
                  f"(P={best_pr[0]:.4f} R={best_pr[1]:.4f}), final-mu F1={mu_f1:.4f}, "
                  f"init F1={init_f1:.4f}, {(time.time() - t_start) / 60:.1f} min")
            results[str(tid)] = {
                "n_gold": len(gold),
                "init_f1": init_f1, "init_precision": init_p, "init_recall": init_r,
                "best_f1": best_f1, "best_precision": best_pr[0], "best_recall": best_pr[1],
                "final_mu_f1": mu_f1, "final_mu_precision": mu_p, "final_mu_recall": mu_r,
                "final_sigma": state.sigma,
                "generations_run": gen, "best_gen": best_gen,
                "nearest_train": nearest_train,
                "best_embedding": best_x.tolist(),
                "final_mu_embedding": state.mean.tolist(),
                "history": history,
            }
            if run is not None:
                run.summary.update({f"tid{tid}/final/{k}": v
                                    for k, v in results[str(tid)].items()
                                    if isinstance(v, (int, float))})
            out_path = checkpoint_path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(
                {**search_config, "results": results}, indent=2))

    print(f"Saved to {args.output}")
    for tid, r in results.items():
        print(f"tid={tid}: init {r['init_f1']:.4f} -> best {r['best_f1']:.4f} "
              f"(mu {r['final_mu_f1']:.4f}) nearest-train {r['nearest_train']['f1']:.4f}")
    if run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
