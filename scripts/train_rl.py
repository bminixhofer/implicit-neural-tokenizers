"""RL over the INT tokenizer embedding.

Every step draws G groups of K lanes. In the learned arm each lane's embedding z
is drawn from an NES search distribution, realized as a tokenizer by the INT
(BFS vocabulary reconstruction + CRF segmentation), and scored by the LLM with
hypernet-predicted embeddings. The reward is

    r = -w_compression * log(tokens/byte) - w_lm * log(bits/byte),

paired against the reference tokenizer on the same texts, and drives the NES
update. The hypernet and LLM co-train on next-token CE of the sampled
tokenizations. The fixed arm (rl_fixed_tokenizer) replaces the INT with one
tokenizer from disk and only co-trains. rl_mode="policy_grad" also samples each
lane's tokenizer and trains the INT weights on the policy gradient (zett/pg.py).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import multiprocessing as mp
import os
import random
import time
import zlib
from collections import Counter
from pathlib import Path
from pprint import pprint

import jax
import jax.numpy as jnp

jax.config.update("jax_compilation_cache_dir", "/dev/shm/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import numpy as np
import optax
import orbax.checkpoint as ocp
import torch
import torchax
from orbax.checkpoint.checkpoint_managers import save_decision_policy as save_decision_policy_lib
from torchax.interop import jax_view
from tqdm import tqdm

import rust_utils
import wandb
from int.attention import override_torchax_scaled_dot_product_attention
from int.checkpoint import int_embedding_table
from int.config import checkpoint_path, dump_config
from int.dataset import MultilingualTextDataset
from int.metrics import capacity_report
from int.pipeline import AcceleratorStage, Pipeline, ThreadStage
from int.sharding import (
    assert_same_across_processes,
    hard_exit,
    is_main_process,
    make_mesh,
    sync,
    to_global,
    tpu_slice_host_count,
)
from zett import special_tokens as special_lib
from zett.bpb_eval import build_bpb_scorer, hn_hash_metrics
from zett.cma import NESState, radius_to_sigma
from zett.compression import load_tokenizer_json, mean_log_ratio, tokens_per_byte
from zett.evaluation import (
    HFTokenizerSpec,
    IntEmbedTokenizerSpec,
    int_artifacts_from_sampler,
    prepare_evaluation_lm,
    run_lm_eval,
)
from zett.fim import FimMarkers, fim_transform, is_aligned_cut, pretokenizer_regex, split_at_fim_cut
from zett.fixed_tokenizer import FixedTokenizerSource, load_tokenizer
from zett.llm import load_llm
from zett.pg import IntPolicyGradient
from zett.precision import cast_floating, resolve_compute_dtype
from zett.rl_config import (
    RLConfig,
    Segment,
    es_schedule_coeff,
    load_rl_config,
    resolve_schedule,
    resolve_segments,
    validate,
)
from zett.rl_rewards import hamming_distance, intersect_scored_coverage, segmentation_diff
from zett.rl_snr import paired_deltas, snr_metrics
from zett.sampler import IntTPUSampler

# NES radius floor (es_spread_min_distance): log-space rate and maximum multiplier.
SPREAD_RATE = 0.025
SPREAD_MAX = 10.0
# Steps between greedy decodes of the current mu (mu/* metrics).
MONITOR_INTERVAL = 10


class SingleLanguageTextSampler:
    """Draws fixed-size text batches restricted to one language from a text Zarr."""

    def __init__(self, data_dir: str, embedding_dim: int, language: str, seed: int,
                 suffix: str = "", transform=None):
        self.dataset = MultilingualTextDataset(data_dir, embedding_dim, verbose=is_main_process())
        if language not in self.dataset.langs:
            raise ValueError(f"language {language!r} not in text Zarr languages {self.dataset.langs}")
        lang_id = self.dataset.langs.index(language)
        language_ids = np.asarray(self.dataset.root["language_id"][:])
        self.pool = np.nonzero(language_ids == lang_id)[0].astype(np.int64)
        if self.pool.size == 0:
            raise ValueError(f"no rows for language {language!r}")
        if is_main_process():
            print(f"SingleLanguageTextSampler: {self.pool.size:,} rows for {language!r}")
        self.rng = np.random.RandomState(seed)
        self.rng.shuffle(self.pool)
        self.cursor = 0
        self.epoch = 0.0
        self.suffix = suffix
        # Applied to the raw row (FIM); its own rng so the row order is unchanged.
        self.transform = transform
        self.transform_rng = np.random.RandomState(seed + 1)

    def next_texts(self, n: int) -> list[str]:
        idx = np.empty(n, dtype=np.int64)
        filled = 0
        while filled < n:
            if self.cursor >= self.pool.size:
                self.rng.shuffle(self.pool)
                self.cursor = 0
            take = min(n - filled, self.pool.size - self.cursor)
            idx[filled:filled + take] = self.pool[self.cursor:self.cursor + take]
            self.cursor += take
            filled += take
        self.epoch += n / len(self.pool)
        texts = self.dataset.get_batch(idx)["text"]
        if self.transform is not None:
            texts = [self.transform(t, self.transform_rng) for t in texts]
        return [t + self.suffix for t in texts]


def segment_window_side(segment: Segment) -> str:
    """Which end of the text a segment's byte window is anchored to."""
    return "tail" if segment.keep == "tail" else "head"


def top_level_groups(group_subtasks: dict[str, list[str]]) -> dict[str, str]:
    """leaf task -> the outermost lm-eval group it rolls up to (itself if none)."""
    parent = {child: group for group, children in group_subtasks.items() for child in children}
    root: dict[str, str] = {}
    for name in set(parent) | set(group_subtasks):
        top = name
        while top in parent:
            top = parent[top]
        root[name] = top
    return root


def sample_request(sample: dict) -> tuple[str, str | None]:
    """(context, continuation) of a loglikelihood sample; continuation None for generate_until."""
    args = [a for a in sample.get("arguments", []) if len(a) >= 2]
    if not args:
        return "", None
    ctx, second = args[0][0], args[0][1]
    return str(ctx), (second if isinstance(second, str) else None)


def generated_text(sample: dict) -> str:
    resps = sample.get("filtered_resps") or sample.get("resps") or [""]
    first = resps[0]
    while isinstance(first, (list, tuple)):
        first = first[0] if first else ""
    return str(first)


def eval_samples_table(samples_by_task: dict, lm, group_subtasks: dict, *,
                       max_rows: int = 1000, seed: int = 0) -> "wandb.Table":
    """One row per scored doc, capped at max_rows split evenly across top-level groups."""
    root = top_level_groups(group_subtasks)
    by_group: dict[str, list[tuple[str, dict]]] = {}
    for task, samples in samples_by_task.items():
        by_group.setdefault(root.get(task, task), []).extend((task, s) for s in samples)
    rng = random.Random(seed)
    per_group = max(1, max_rows // max(len(by_group), 1))
    table = wandb.Table(columns=[
        "group", "task", "template", "answer_type", "context_tail", "target",
        "prediction", "greedy", "bits_per_byte",
    ])
    for group, rows in sorted(by_group.items()):
        if len(rows) > per_group:
            rows = rng.sample(rows, per_group)
        for task, sample in rows:
            doc = sample.get("doc", {})
            ctx, cont = sample_request(sample)
            if cont is None:
                target, greedy = str(sample.get("target", "")), generated_text(sample)
            else:
                target, greedy = cont, lm.greedy_continuations.get((ctx, cont), "")
            table.add_data(
                group, task, str(doc.get("template", "")), str(doc.get("answer_type", "")),
                ctx[-300:], target, greedy, bool(sample.get("greedy_acc", False)),
                float(sample.get("bits_per_byte_corr", float("nan"))),
            )
    return table


def split_texts_at_markers(texts: list[str], markers: tuple[str, ...],
                           allow_missing_tail: bool = False) -> list[list[str]]:
    """Cut each text into len(markers) + 1 segments; marker i ends segment i.

    Markers are matched in order, and every occurrence of a marker in the text
    must be consumed by the list.
    """
    out = []
    for t in texts:
        tb = t.encode("utf-8")
        cuts, pos, consumed = [], 0, Counter()
        for i, m in enumerate(markers):
            j = tb.find(m.encode("utf-8"), pos)
            if j < 0:
                if allow_missing_tail:
                    break
                raise ValueError(
                    f"rl_segment_markers[{i}]={m!r} not found after byte {pos} (markers must occur in the "
                    f"configured order): {t[:80]!r}..."
                )
            pos = j + len(m.encode("utf-8"))
            cuts.append(pos)
            consumed[m] += 1
        for m in set(markers):
            count = tb.count(m.encode("utf-8"))
            if count != consumed[m]:
                raise ValueError(f"marker {m!r} occurs {count}x but the list consumes {consumed[m]}: {t[:80]!r}...")
        bounds = [0, *cuts] + [len(tb)] * (len(markers) + 1 - len(cuts))
        out.append([tb[a:b].decode("utf-8") for a, b in zip(bounds, bounds[1:])])
    return out


def allocate_segment_tokens(counts: list[int], segments: list[Segment], block_size: int) -> list[int]:
    """Spend block_size on one text's segments in priority order."""
    order = sorted(range(len(segments)), key=lambda i: (segments[i].priority, i))
    keep = [0] * len(segments)
    remaining = block_size
    for i in order:
        keep[i] = min(counts[i], remaining)
        remaining -= keep[i]
    return keep


def select_segment_tokens(n: int, keep: int, segment: Segment) -> np.ndarray:
    """Indices of the `keep` of `n` decoded tokens a segment keeps."""
    keep = max(min(keep, n), 0)
    if keep == n:
        return np.arange(n)
    if segment.keep == "tail":
        return np.arange(n - keep, n)
    if segment.keep != "head_tail":
        return np.arange(keep)
    head = min(keep, int(keep * segment.head_frac))
    return np.concatenate([np.arange(head), np.arange(n - (keep - head), n)])


def prefix_run_length(keep: int, n: int, segment: Segment) -> int:
    """How many of select_segment_tokens' picks are prefix-anchored (the rest are a suffix run)."""
    keep = max(min(keep, n), 0)
    if segment.keep == "tail":
        return 0
    if segment.keep != "head_tail":
        return keep
    return min(keep, int(keep * segment.head_frac))


def unscored_special_ids(config, fixed_tokenizer=None) -> np.ndarray | None:
    """Ids kept out of CE and reward: the FIM markers."""
    if config.fim_rate == 0.0:
        return None
    ids = []
    for surface in config.fim_tokens:
        if fixed_tokenizer is not None:
            tid = fixed_tokenizer.token_to_id(surface)
            if tid is None:
                raise ValueError(f"the fixed tokenizer has no FIM marker token {surface!r}")
        else:
            tid = list(config.int_special_tokens).index(surface)
        ids.append(int(tid))
    return np.asarray(ids, np.int32)


def trim_to_compile_grid(decoded: list[dict], auxes: list[dict], block_size: int, n_grid: int) -> int:
    """Cut every [B, block_size] array to the smallest grid length holding the longest row."""
    if n_grid == 1:
        return block_size
    used = max(int(d["attention_mask"].sum(axis=1).max()) for d in decoded)
    step = block_size // n_grid
    length = max(step, -(-used // step) * step)
    shape = (decoded[0]["attention_mask"].shape[0], block_size)
    for d in (*decoded, *auxes):
        for key, value in d.items():
            if isinstance(value, np.ndarray) and value.shape == shape:
                d[key] = value[:, :length]
    return length


def exclude_unscored(decoded: list[dict]) -> None:
    """Drop the FIM markers from the reward mask (after the coverage intersection)."""
    for d in decoded:
        unscored = d.pop("unscored_mask", None)
        if unscored is not None:
            d["reward_keep_mask"] = d["reward_keep_mask"] & ~unscored


def assemble_segments(decoded_rows: list[dict], segments: list[Segment], *, block_size: int,
                      unscored_ids: np.ndarray | None = None) -> tuple[dict, dict]:
    """Merge one lane's per-segment decodes into one sequence.

    Segments are concatenated in text order while the token budget is spent in
    priority order. Returns (merged, aux): merged carries the reward/CE masks,
    aux the per-position byte lengths, segment/run ids, end bytes and drop counts.
    """
    ids_r = [np.asarray(d["input_ids"]) for d in decoded_rows]
    attn_r = [np.asarray(d["attention_mask"], dtype=bool) for d in decoded_rows]
    start_r = [np.asarray(d.get("byte_start", np.zeros(ids_r[0].shape[0])), dtype=np.int64)
               for d in decoded_rows]
    lengths = np.asarray(decoded_rows[0]["surface_lengths"])
    B, S = ids_r[0].shape[0], len(segments)

    out_ids = np.zeros((B, block_size), np.int32)
    out_attn = np.zeros((B, block_size), bool)
    out_reward = np.zeros((B, block_size), bool)
    out_ce = np.zeros((B, block_size), bool)
    out_byte_len = np.zeros((B, block_size), np.float32)
    out_seg = np.full((B, block_size), -1, np.int32)
    out_run = np.full((B, block_size), -1, np.int8)
    end_byte = np.zeros((B, block_size), np.int64)
    dropped, offered = np.zeros(S, np.int64), np.zeros(S, np.int64)
    whole_truncated, elided = np.zeros(S, np.int64), np.zeros(S, np.int64)

    for b in range(B):
        per_seg = [ids_r[i][b][attn_r[i][b]] for i in range(S)]
        counts = [int(x.shape[0]) for x in per_seg]
        keep = allocate_segment_tokens(counts, segments, block_size)
        pos = 0
        for i, seg in enumerate(segments):
            n, k = counts[i], keep[i]
            offered[i] += n
            dropped[i] += n - k
            if seg.keep == "whole" and k < n:
                whole_truncated[i] += 1
            if seg.keep == "head_tail" and k < n:
                elided[i] += 1
            if k == 0:
                continue
            idx = select_segment_tokens(n, k, seg)
            sel = per_seg[i][idx]
            all_ends = int(start_r[i][b]) + np.cumsum(lengths[per_seg[i]])
            out_ids[b, pos:pos + k] = sel
            out_attn[b, pos:pos + k] = True
            out_byte_len[b, pos:pos + k] = lengths[sel]
            out_seg[b, pos:pos + k] = seg.index
            out_run[b, pos:pos + k] = np.where(np.arange(k) < prefix_run_length(k, n, seg), 0, 1)
            end_byte[b, pos:pos + k] = all_ends[idx]
            out_reward[b, pos:pos + k] = seg.in_reward
            out_ce[b, pos:pos + k] = seg.in_ce
            pos += k

    merged = {
        "surface_form_matrix": decoded_rows[0]["surface_form_matrix"],
        "surface_lengths": lengths,
        "input_ids": out_ids,
        "attention_mask": out_attn,
        "labels": out_ids.copy(),
        "reward_keep_mask": out_reward,
        "ce_keep_mask": out_ce,
        "int_embed": decoded_rows[0]["int_embed"],
    }
    if unscored_ids is not None:
        # Out of CE now; out of the reward only after the coverage intersection.
        unscored = out_attn & np.isin(out_ids, unscored_ids)
        out_ce &= ~unscored
        merged["unscored_mask"] = unscored
    for key in ("vocab_raw_tokens", "vocab_kept_tokens", "vocab_truncated_tokens"):
        if key in decoded_rows[0]:
            merged[key] = decoded_rows[0][key]
    aux = {
        "token_byte_lengths": out_byte_len,
        "segment_id": out_seg,
        "run_id": out_run,
        "end_byte": end_byte,
        "dropped": dropped,
        "offered": offered,
        "whole_truncated": whole_truncated,
        "elided": elided,
    }
    return merged, aux


def path_name(path) -> str:
    parts = []
    for key in path:
        for attr in ("key", "name", "idx"):
            if hasattr(key, attr):
                parts.append(str(getattr(key, attr)))
                break
        else:
            parts.append(str(key))
    return ".".join(parts)


def build_scorer_ce_optimizer(trainable, config: RLConfig):
    """Muon (Adam for the LLM, embeddings, norms, biases and heads) or AdamW, with per-group peak LRs.

    The optimizer runs on a unit-peak warmup + linear decay schedule (one apply
    per RL step) and updates are scaled per parameter: LLM at lr_lm, HN at
    lr_hn, HN embedding tables at lr_hn_embed, and the pretrained source anchor
    table at lr_hn_source_embed.
    Returns (optimizer, lm_schedule, hn_schedule).
    """
    lr_hn = config.lr_hn or config.lr_lm
    lr_hn_embed = config.lr_hn_embed or lr_hn
    lr_hn_source = config.lr_hn_source_embed or lr_hn
    warmup, total = config.warmup_steps, config.num_steps
    unit_schedule = optax.join_schedules(
        [optax.linear_schedule(0.0, 1.0, warmup), optax.linear_schedule(1.0, 0.0, max(total - warmup, 1))],
        boundaries=[warmup],
    )

    def non_embedding_mask(params):
        # No weight decay on embeddings or LoRA adapters.
        return jax.tree_util.tree_map_with_path(
            lambda path, _: "embed" not in path_name(path).lower() and "lora" not in path_name(path).lower(),
            params,
        )

    def muon_dim_nums(path, value):
        name = path_name(path)
        lower = name.lower()
        # The pretrained LLM stays on Adam; Muon only for HN weight matrices.
        if name.split(".", 1)[0] == "llm" or "embed" in lower or "lora" in lower or "head" in lower:
            return None
        if any(p in lower for p in ("norm", "bias")):
            return None
        if not lower.endswith("weight") and "___weight" not in lower:
            return None
        if value.ndim == 2:
            return optax.contrib.MuonDimensionNumbers(1, 0)
        if value.ndim == 3:
            return optax.contrib.MuonDimensionNumbers(2, 1)
        return None

    if config.optimizer == "adamw":
        base_opt = optax.adamw(learning_rate=unit_schedule, weight_decay=config.weight_decay, mask=non_embedding_mask)
    else:
        base_opt = optax.contrib.muon(
            learning_rate=unit_schedule,
            weight_decay=config.weight_decay,
            weight_decay_mask=non_embedding_mask,
            muon_weight_dimension_numbers=jax.tree_util.tree_map_with_path(muon_dim_nums, trainable),
            consistent_rms=0.2,
            eps=config.muon_eps,
        )

    def peak(path) -> float:
        name = path_name(path)
        if name.split(".", 1)[0] != "hn":
            return config.lr_lm
        # Exact name: hash_embedding.weight also ends in embedding.weight.
        if name.split(".", 1)[-1] == "embedding.weight":
            return lr_hn_source
        return lr_hn_embed if "embed" in name.lower() else lr_hn

    scale_peaks = optax.GradientTransformation(
        lambda params: optax.EmptyState(),
        lambda updates, state, params=None: (
            jax.tree_util.tree_map_with_path(lambda path, u: u * peak(path), updates), state,
        ),
    )
    parts = [base_opt, scale_peaks]
    if config.max_grad_norm > 0:
        parts.insert(0, optax.clip_by_global_norm(config.max_grad_norm))
    return (
        optax.chain(*parts),
        lambda step: config.lr_lm * unit_schedule(step),
        lambda step: lr_hn * unit_schedule(step),
    )


def hbm_gib() -> tuple[float, float]:
    """(bytes_in_use, peak_bytes_in_use) of local device 0, in GiB."""
    stats = jax.local_devices()[0].memory_stats() or {}
    return stats.get("bytes_in_use", 0) / 2**30, stats.get("peak_bytes_in_use", 0) / 2**30


def jax_leaves(tree):
    """Torch leaves -> their jax arrays (sharding kept)."""
    return jax.tree.map(
        lambda x: jax_view(x) if isinstance(x, torch.Tensor) else x, tree,
        is_leaf=lambda x: isinstance(x, torch.Tensor),
    )


def train(config: RLConfig):
    es_sampling = validate(config)
    fixed_mode = bool(config.rl_fixed_tokenizer)
    segments = resolve_segments(config)
    segment_markers = tuple(config.rl_segment_markers)
    nes_lr_schedule = resolve_schedule(config, config.nes_lr_schedule)
    spread_schedule = resolve_schedule(config, config.es_spread_schedule)
    if os.environ.get("JAX_PLATFORMS") == "cpu":
        jax.config.update("jax_default_device", jax.devices("cpu")[0])
    main_process = is_main_process()
    if jax.process_count() > 1:
        print(f"[process {jax.process_index()}/{jax.process_count()}] "
              f"{jax.local_device_count()} local / {jax.device_count()} global devices")
    if main_process:
        pprint(config)
    compute_dtype = resolve_compute_dtype(config.compute_dtype)

    mp.set_start_method("forkserver", force=True)
    torch.manual_seed(config.seed)
    config_dict = dataclasses.asdict(config)

    if config.use_wandb and main_process:
        wandb.init(project=config.wandb_project, name=config.name, config=config_dict)
        wandb.run.log_code()

    def wandb_log(*args, **kwargs):
        if config.use_wandb and main_process:
            wandb.log(*args, **kwargs)

    mesh = make_mesh(tp_size=config.tp_size, data_size=config.data_size)
    K = config.num_tokenizers_per_step
    B = config.text_batch_size
    G = config.rl_groups_per_step
    # The LLM's own tokenizer: compression/log_ratio_to_native and aligned FIM cuts.
    native_tokenizer = load_tokenizer_json(config.llm_name)
    data_sampler = SingleLanguageTextSampler(
        config.text_data_dir, config.embedding_dim, config.rl_language, config.seed,
        suffix=config.text_suffix,
        transform=(
            functools.partial(
                fim_transform, rate=config.fim_rate, formats=tuple(config.fim_formats),
                markers=FimMarkers(*config.fim_tokens),
                split_middle=config.fim_split_middle,
                window_bytes=config.fim_window_bytes,
                middle_chars=tuple(config.fim_middle_chars),
                aligned_rate=config.fim_aligned_rate,
                word_split=pretokenizer_regex(native_tokenizer),
            )
            if config.fim_rate > 0 else None
        ),
    )

    fsdp_size = jax.device_count() // (config.tp_size * config.data_size)
    if K not in (config.data_size, config.data_size * fsdp_size):
        raise ValueError(
            f"num_tokenizers_per_step ({K}) must be data_size ({config.data_size}) or "
            f"data_size * fsdp_size ({config.data_size * fsdp_size}): the scorer pins one lane per shard"
        )
    print(f"Loading LLM {config.llm_name}...")
    llm = load_llm(
        config.llm_name,
        lora_rank=config.llm_lora_rank,
        lora_targets=config.llm_lora_targets,
        lora_alpha=config.llm_lora_alpha,
        lora_seed=config.seed,
    )

    with torchax.default_env() as env, jax.set_mesh(mesh):
        override_torchax_scaled_dot_product_attention(env, config.attention_implementation, mesh)
        sampler = IntTPUSampler(config, env, mesh)
        pg = (IntPolicyGradient(config, sampler, env, mesh, compute_dtype, num_lanes=G * K)
              if config.rl_mode == "policy_grad" else None)
        data_spec = sampler.k_sharding

        bpb_scorer = build_bpb_scorer(config, env, mesh, llm=llm, int_sampler=sampler)
        trainable = bpb_scorer.partition_trainable()
        ce_optimizer, ce_lr_schedule, ce_hn_lr_schedule = build_scorer_ce_optimizer(trainable, config)
        bpb_scorer.set_ce_optimizer(ce_optimizer)
        trainable_count = sum(int(np.prod(v.shape)) for sub in trainable.values() for v in sub.values())
        print(f"CE training scorer: {trainable_count:,} trainable params, lora_rank={config.llm_lora_rank}")

        D = sampler.vocab_emb_size + sampler.tok_emb_size
        z_table = int_embedding_table(sampler.int_cfg, sampler.int_weights)
        ref = config.rl_reference_int_id
        if not 0 <= ref < z_table.shape[0]:
            raise ValueError(f"rl_reference_int_id={ref} out of range [0, {z_table.shape[0]})")
        mu_init = z_ref = z_table[ref].astype(np.float32)
        mu = jnp.asarray(mu_init)
        ref_norm_id = int((z_table[ref][:sampler.vocab_emb_size] @ sampler._normalizer_proj).argmax())
        print(f"Policy dim D={D}; reference normalizer id={ref_norm_id}")

        def broadcast(z):
            return to_global(np.broadcast_to(np.asarray(z, np.float32)[None, :], (K, D)).copy(), data_spec)

        # The reference tokenizer never moves, so its vocabulary is reconstructed once.
        initial_vocab_cache: list[dict] = []

        def initial_vocab() -> dict:
            if not initial_vocab_cache:
                initial_vocab_cache.append(sampler.sample_vocab(broadcast(z_ref)))
            return initial_vocab_cache[0]

        # Every host builds the NES state identically and feeds it identical rewards.
        nes = None
        if es_sampling.kind == "nes":
            lam = G * K
            cov0 = np.load(config.es_init_cov)["cov"].astype(np.float64) if config.es_init_cov else None
            nes = NESState(
                mu_init, radius_to_sigma(es_sampling.sigma, D), lam,
                lr_mean=config.nes_lr_mean,
                lr_sigma=config.nes_lr_sigma,
                lr_b=config.nes_lr_b,
                sigma_min=radius_to_sigma(config.cma_radius_min, D),
                sigma_max=radius_to_sigma(config.cma_radius_max, D),
                cov0=cov0,
            )
            print(nes.describe())

        checkpoint_dir = checkpoint_path(config.checkpoint_dir)
        if jax.process_count() > 1 and "://" not in str(config.checkpoint_dir):
            raise ValueError("multi-process runs need a shared (gs://) checkpoint_dir")
        if main_process:
            checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
            ocp.test_utils.erase_and_create_empty(checkpoint_dir)
            # Lets eval rebuild this exact run from the checkpoint dir alone.
            dump_config(config, checkpoint_dir / "args.yaml")
        sync("checkpoint dir ready")
        checkpoint_manager = ocp.CheckpointManager(
            checkpoint_dir,
            options=ocp.CheckpointManagerOptions(
                save_decision_policy=save_decision_policy_lib.FixedIntervalPolicy(config.checkpoint_interval),
                max_to_keep=1,
            ),
        )

        rng = np.random.RandomState(config.seed + 1)
        vocab_rng = np.random.RandomState(config.seed + 2)

        eval_enabled = len(config.eval_tasks) > 0 and (config.eval_interval > 0 or config.eval_at_step_zero)
        vocab_cap_full = min(config.int_max_completions, config.vocab_size)
        if fixed_mode and config.int_eos_token:
            eos_id = load_tokenizer(config.rl_fixed_tokenizer).token_to_id(config.int_eos_token)
            if eos_id is None:
                raise ValueError(f"the fixed tokenizer has no token {config.int_eos_token!r}")
        else:
            eos_id = special_lib.eos_token_id(config)

        eval_fvt_lookup = None
        if eval_enabled:
            from zett.maxmatch import build_orig_vocab_lookup

            eval_fvt_lookup = build_orig_vocab_lookup(config.llm_name, config.hypernet.orig_vocab_max_token_bytes)

        # Generation engine (zett/vllm_engine.py), booted per eval and torn down after it.
        # Its vocab axis is the eval LM's padded vocab (fixed at int_max_completions);
        # ids past the realized vocab are masked and their embeddings zeroed.
        gen_backend_holder: list = [None, None]

        def padded_embedding(lm):
            """The eval LM's predicted embedding table with the rows past the realized vocab zeroed."""
            emb = lm.pred_embedding_numpy()
            if not emb.flags.writeable:
                emb = emb.copy()
            emb[lm.actual_vocab_size:] = 0.0
            return emb

        def attach_generation_backend(lm):
            from zett.rl_eval import engine_named_weights
            from zett.vllm_engine import VllmGenerationBackend

            _, _, _, embed_key, lm_head_key, _ = llm
            engine_vocab = lm.padded_vocab_size
            backend = VllmGenerationBackend.boot_and_sync(
                model_name=config.llm_name,
                # The live LLM masters with the LoRA adapters folded in.
                named_weights=engine_named_weights(bpb_scorer, embed_key=embed_key, lm_head_key=lm_head_key),
                vocab_size=engine_vocab,
                pred_embedding=padded_embedding(lm),
                max_model_len=config.gen_max_model_len or (config.eval_max_seq_len + 512),
                kv_cache_memory_bytes=int(config.gen_kv_cache_gib * (1 << 30)),
                max_num_seqs=config.gen_max_num_seqs,
                eos_token_id=eos_id,
                max_gen_toks_default=config.gen_max_toks_default,
                valid_vocab_size=lm.actual_vocab_size,
            )
            gen_backend_holder[:] = [backend, engine_vocab]
            lm.set_generation_backend(backend)

        eval_int_maxlen = (
            config.eval_int_tokenizer_maxlen if config.eval_int_tokenizer_maxlen >= 0
            else config.int_tokenizer_maxlen
        )

        def run_eval(mu_value, log_step):
            mu_h = np.asarray(mu_value)
            # The eval normalizer is pinned to the reference's, as in training.
            tokenizer_spec = (
                HFTokenizerSpec(name=config.rl_fixed_tokenizer) if fixed_mode
                else IntEmbedTokenizerSpec(embedding=mu_h, normalizer_ref_int_id=config.rl_reference_int_id)
            )
            _, _, hf_model, _, _, llm_forward_hidden = llm
            lm = prepare_evaluation_lm(
                env=env,
                mesh=mesh,
                llm_weights=cast_floating(bpb_scorer.llm_weights, compute_dtype),
                hf_model=hf_model,
                tokenizer_spec=tokenizer_spec,
                embedding_method="hypernet",
                hypernet=bpb_scorer.hn,
                hn_weights=bpb_scorer.hn_weights,
                # The sampler's current INT weights (they move under policy_grad).
                int_artifacts=int_artifacts_from_sampler(sampler),
                fvt_lookup=eval_fvt_lookup,
                int_score_threshold=config.int_score_threshold,
                int_max_depth=config.int_max_depth,
                int_bfs_batch_size=config.int_bfs_batch_size,
                int_max_completions=config.int_max_completions,
                int_max_width=config.int_max_width,
                int_tokenize_batch_size=config.eval_tokenize_batch_size,
                int_tokenizer_total_maxlen=eval_int_maxlen,
                fvt_max_token_bytes=config.hypernet.orig_vocab_max_token_bytes,
                hf_vocab_size=fixed_source.vocab_size if fixed_mode else None,
                # Pins every eval's vocab axis while the realized vocab drifts with mu.
                fixed_vocab_size=config.int_max_completions,
                hf_int_embed=mu_h if fixed_mode else None,
                special_tokens=config.int_special_tokens,
                special_token_bias=config.int_special_token_bias,
                max_seq_len=config.eval_max_seq_len,
                batch_size=config.eval_batch_size,
                llm_forward_hidden=llm_forward_hidden,
                int_conditioning=sampler.conditioning,
            )
            if config.generation_backend == "vllm":
                attach_generation_backend(lm)
            results = run_lm_eval(
                lm=lm, tasks=list(config.eval_tasks), num_fewshot=config.eval_num_fewshot,
                batch_size=config.eval_batch_size, limit=config.eval_limit, seed=config.seed,
            )
            if "samples" in results and main_process:
                if config.eval_samples_dir:
                    out_dir = Path(config.eval_samples_dir) / (config.name or "rl") / f"step{log_step}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    for task, samples in results["samples"].items():
                        for sample in samples:
                            ctx, cont = sample_request(sample)
                            if cont is not None:
                                sample["greedy_continuation"] = lm.greedy_continuations.get((ctx, cont))
                        with open(out_dir / f"{task}.json", "w", encoding="utf-8") as f:
                            json.dump(samples, f, ensure_ascii=False, default=str)
                wandb_log({"eval_samples": eval_samples_table(
                    results["samples"], lm, results.get("group_subtasks", {}), seed=config.seed,
                )}, step=log_step)
            log_dict = {}
            for key in ("token_counts", "gen_diagnostics", "results"):
                section = results.get(key, {})
                if main_process and section:
                    print(f"eval @ step {log_step} {key}:")
                    pprint(section)
                log_dict.update({
                    f"eval/{task}/{metric}": v
                    for task, metrics in section.items()
                    for metric, v in metrics.items()
                    if isinstance(v, (int, float)) and not (key == "results" and isinstance(v, bool))
                })
            if log_dict:
                wandb_log(log_dict, step=log_step)
            if gen_backend_holder[0] is not None:
                gen_backend_holder[0].shutdown()
                gen_backend_holder[:] = [None, None]

        fixed_source = None
        if fixed_mode:
            # Same reference normalizer as the INT arm, so tpb/bpb share byte denominators.
            fixed_source = FixedTokenizerSource(
                config.rl_fixed_tokenizer,
                vocab_slots=config.vocab_size,
                surface_maxlen_bytes=config.hypernet.surface_maxlen_bytes,
                normalizer=sampler.normalizers_by_id[ref_norm_id],
                block_size=config.block_size,
            )
            print(f"Fixed-tokenizer arm: {config.rl_fixed_tokenizer} ({fixed_source.vocab_size} tokens)")
        unscored_ids = unscored_special_ids(config, fixed_source.tokenizer if fixed_mode else None)

        if main_process:
            print("HBM after setup: in_use=%.2fG peak=%.2fG" % hbm_gib())
        if eval_enabled and config.eval_at_step_zero:
            run_eval(mu, 0)

        norm_seg_checked = [len(segments) == 1]
        # Pod only: values whose cross-host equality shows the replicated drivers agree.
        lockstep_state: dict[str, object] = {}

        def note_text_crc(texts_per_lane):
            if jax.process_count() == 1:
                return
            crc = 0
            for texts in texts_per_lane:
                for t in texts:
                    crc = zlib.crc32(t.encode("utf-8"), crc)
            lockstep_state["text_crc"] = crc

        def native_tpb_of(texts_per_lane):
            """[K, B] tokens/byte of the LLM's own tokenizer."""
            return np.stack([tokens_per_byte(native_tokenizer, t) for t in texts_per_lane])

        def segment_lanes(texts_per_lane):
            """[K][B] texts -> (the texts without FIM cut sentinels, [K][B][N] segment texts)."""
            if config.fim_split_middle:
                def row_segments(text):
                    head, tail = split_at_fim_cut(text)
                    segs = split_texts_at_markers([head], segment_markers, config.rl_segment_allow_missing_tail)[0]
                    if config.fim_aligned_rate > 0:
                        aligned = is_aligned_cut(text)
                        return [*segs, tail if aligned else "", "" if aligned else tail]
                    return [*segs, tail]

                per_lane_segments = [[row_segments(t) for t in texts] for texts in texts_per_lane]
                return [["".join(s) for s in lane] for lane in per_lane_segments], per_lane_segments
            return texts_per_lane, [
                split_texts_at_markers(t, segment_markers, config.rl_segment_allow_missing_tail)
                for t in texts_per_lane
            ]

        def check_normalizer_segments(texts, per_row_segments):
            # Segments are normalized independently; that must equal normalize-then-split.
            normalizer = sampler.normalizers_by_id[ref_norm_id]
            for t, segs in zip(texts, per_row_segments):
                if list(normalizer(t)) != [b for seg in segs for b in normalizer(seg)]:
                    raise ValueError("normalizer is not segment-stable at the rl_segment_markers")

        def draw_texts():
            texts_per_lane, per_lane_segments = segment_lanes([data_sampler.next_texts(B) for _ in range(K)])
            note_text_crc(texts_per_lane)
            if not norm_seg_checked[0]:
                check_normalizer_segments(texts_per_lane[0], per_lane_segments[0])
                norm_seg_checked[0] = True
            return texts_per_lane, per_lane_segments

        def int_sample_stage(item, *, mu_np, tag, snapshot):
            texts_per_lane, per_lane_segments = draw_texts()
            if snapshot is not None:
                y, z = snapshot.sample(K, rng)
                y, z = y.astype(np.float32), z.astype(np.float32)
                sample_scale, generation = snapshot.sigma, snapshot.generation
            else:
                # policy_grad with the embedding held at the reference.
                y, z = None, np.broadcast_to(np.asarray(mu_np, np.float32)[None, :], (K, D)).copy()
                sample_scale, generation = 0.0, -1
            # One vocabulary per lane, scored against every segment.
            sampled = {}
            if pg is not None and config.int_temperature > 0:
                sampled = dict(temperature=config.int_temperature,
                               rng=jax.random.PRNGKey(vocab_rng.randint(0, np.iinfo(np.int32).max)))
            vocab = sampler.sample_vocab(to_global(z, data_spec), **sampled)

            def score_all_segments(v):
                return [
                    sampler.score_texts(
                        v,
                        [[segs[seg.index] for segs in per_lane_segments[k]] for k in range(K)],
                        normalizer_id=ref_norm_id,
                        maxlen=seg.byte_cap,
                        window_side=segment_window_side(seg),
                    )
                    for seg in segments
                ]

            fwd_rows = score_all_segments(vocab)
            fwd_rows_base = score_all_segments(initial_vocab())
            fwd_rows_mu = None
            if tag is not None and tag[1] == 0 and tag[0] % MONITOR_INTERVAL == 0:
                fwd_rows_mu = score_all_segments(sampler.sample_vocab(broadcast(mu_np)))
            return {
                "tag": tag,
                "sample_scale": sample_scale,
                "y": y,
                "cma_gen": generation,
                "z": z,
                "fwd_rows": fwd_rows,
                "fwd_rows_base": fwd_rows_base,
                "fwd_rows_mu": fwd_rows_mu,
                "text_epoch": data_sampler.epoch,
                "native_tpb": native_tpb_of(texts_per_lane),
                "lane_texts": texts_per_lane,
            }, {}

        def merge_fwd_rows(rows):
            """Stack several segment rows of one vocabulary along the text axis."""
            base = rows[0]
            n_text = base["B"]
            width = max(1, max(int(np.asarray(f["text_len_np"]).max(initial=0)) for f in rows))
            merged = {
                k: v for k, v in base.items()
                if k not in ("B", "text_bytes_np", "text_len_np", "text_raw_len_np", "window_start_np")
            }
            merged["B"] = len(rows) * n_text
            merged["text_bytes_np"] = np.zeros((K, merged["B"], width), dtype=base["text_bytes_np"].dtype)
            for key in ("text_len_np", "text_raw_len_np", "window_start_np"):
                merged[key] = np.concatenate([np.asarray(f[key]) for f in rows], axis=1)
            for j, f in enumerate(rows):
                w = min(width, f["text_bytes_np"].shape[2])
                merged["text_bytes_np"][:, j * n_text:(j + 1) * n_text, :w] = f["text_bytes_np"][:, :, :w]
            return merged

        decode_row_keys = frozenset(("input_ids", "attention_mask", "labels", "byte_start",
                                     "gold_end", "gold_band", "gold_valid"))

        def split_decoded(decoded, n_rows):
            """Undo merge_fwd_rows on decode's per-lane dicts: [n_rows][K] dicts."""
            n_text = decoded[0]["input_ids"].shape[0] // n_rows
            return [
                [{k: (v[j * n_text:(j + 1) * n_text] if k in decode_row_keys else v) for k, v in d.items()}
                 for d in decoded]
                for j in range(n_rows)
            ]

        def decode_branch(fwd_rows, lane_texts, *, temperature=0.0, seed=None, want_pg=False):
            """CRF-decode (sampled at temperature > 0), assemble and pack one branch."""
            decode_start = time.perf_counter()
            # Segment rows are decoded together per window side (one decode call
            # costs ~1 s of per-vocabulary setup whatever the text length).
            decoded_rows = [None] * len(segments)
            groups = [[0]] if len(segments) == 1 else [
                [r for r, seg in enumerate(segments) if segment_window_side(seg) == side]
                for side in ("tail", "head")
            ]
            for rows in groups:
                if not rows:
                    continue
                side = segment_window_side(segments[rows[0]])
                fwd_in = fwd_rows[rows[0]] if len(rows) == 1 else merge_fwd_rows([fwd_rows[r] for r in rows])
                decoded = sampler.decode(
                    fwd_in, capacity=vocab_cap_full,
                    truncation_side="left" if side == "tail" else "right",
                    temperature=temperature,
                    # Offset by row so each row group draws its own stream.
                    seed=None if seed is None else seed * len(segments) + rows[0],
                    emit_vocab_pg=want_pg and pg.train_vocab,
                )
                if len(rows) == 1:
                    decoded_rows[rows[0]] = decoded
                else:
                    for r, part in zip(rows, split_decoded(decoded, len(rows))):
                        decoded_rows[r] = part
            branch, metrics = assemble_branch(
                decoded_rows,
                sample_metrics=sampler.last_sample_metrics,
                decode_seconds=time.perf_counter() - decode_start,
                fwd_rows=fwd_rows,
                lane_texts=lane_texts,
            )
            if want_pg:
                branch["pg"] = pg.host_batch(decoded_rows, fwd_rows)
            return branch, metrics

        def alm_fields(d, texts):
            """Teacher ids + student/teacher chunk alignment for one assembled lane."""
            ids = np.asarray(d["input_ids"])
            attn = np.asarray(d["attention_mask"], dtype=bool)
            Bl, S = ids.shape
            Lt = C = config.block_size
            surf = np.asarray(d["surface_form_matrix"], dtype=np.uint8)
            lens = np.asarray(d["surface_lengths"])
            byte_vocab = {int(u): surf[u, :lens[u]].tobytes() for u in np.unique(ids[attn])}
            t_ids = np.zeros((Bl, Lt), np.int32)
            t_mask = np.zeros((Bl, Lt), bool)
            s_bytes, s_ids, t_bytes = [], [], []
            for b in range(Bl):
                sid = ids[b][attn[b]].tolist()
                enc = sampler.teacher_backend.encode(texts[b], add_special_tokens=False).ids[:Lt]
                tb = [sampler.teacher_byte_vocab.get(t) for t in enc]
                if not sid or any(x is None for x in tb):
                    s_bytes.append(b"")
                    s_ids.append([])
                    t_bytes.append([])
                    continue
                s_bytes.append(b"".join(byte_vocab[i] for i in sid))
                s_ids.append(sid)
                t_bytes.append(tb)
                t_ids[b, :len(enc)] = enc
                t_mask[b, :len(enc)] = True
            align_s, align_t, ok = rust_utils.alm_align_batch(s_bytes, s_ids, t_bytes, byte_vocab, S, Lt, C)
            return {
                "teacher_input_ids": t_ids,
                "teacher_attention_mask": t_mask,
                "teacher_labels": t_ids,
                "alm_align_student": align_s,
                "alm_align_teacher": align_t,
                "alm_align_ok": ok,
            }

        def assemble_branch(decoded_rows, *, sample_metrics, decode_seconds, fwd_rows, lane_texts):
            """Per-segment rows -> one scored, packed batch + its metrics (shared by both arms)."""
            job = {}
            merged_aux = [
                assemble_segments(
                    [decoded_rows[r][k] for r in range(len(segments))], segments,
                    block_size=config.block_size, unscored_ids=unscored_ids,
                )
                for k in range(K)
            ]
            decoded = [m for m, _ in merged_aux]
            auxes = [a for _, a in merged_aux]
            job["llm_seq_len"] = trim_to_compile_grid(decoded, auxes, config.block_size, config.n_compile_grid)
            sm = dict(sample_metrics)
            sm["timing/host_decode_seconds"] = decode_seconds
            llm_total = float(sum(d["attention_mask"].size for d in decoded))
            llm_used = float(sum(d["attention_mask"].sum() for d in decoded))
            sm.update(capacity_report(
                "lm_forward",
                fill=llm_used / llm_total if llm_total > 0 else 0.0,
                extras={"padded_per_sequence": max(llm_total - llm_used, 0.0) / max(
                    sum(d["attention_mask"].shape[0] for d in decoded), 1)},
            ))
            token_byte_lengths = np.stack([a["token_byte_lengths"] for a in auxes])  # [K, B, L]
            job["token_byte_lengths"] = token_byte_lengths
            covered_bytes = token_byte_lengths.sum(axis=2).astype(np.int64)
            for key in ("segment_id", "run_id", "end_byte"):
                job[key] = np.stack([a[key] for a in auxes])
            for seg in segments:
                on_seg = job["segment_id"] == seg.index
                seg_bytes = float(token_byte_lengths[on_seg].sum())
                sm[f"tpb/segment_{seg.index}"] = float(on_seg.sum()) / seg_bytes if seg_bytes > 0 else 0.0
                sm[f"bytes/segment_{seg.index}"] = seg_bytes / max(K * B, 1)
            dropped = np.stack([a["dropped"] for a in auxes]).sum(axis=0)
            offered = np.stack([a["offered"] for a in auxes]).sum(axis=0)
            whole_trunc = np.stack([a["whole_truncated"] for a in auxes]).sum(axis=0)
            elided = np.stack([a["elided"] for a in auxes]).sum(axis=0)
            for i, seg in enumerate(segments):
                name = f"segment_{seg.index}"
                sm.update(capacity_report(name, dropped=float(dropped[i]), offered=float(max(offered[i], 1))))
                if seg.keep == "whole":
                    sm[f"capacity/{name}/whole_truncated_fraction"] = float(whole_trunc[i] / max(K * B, 1))
                if seg.keep == "head_tail":
                    sm[f"capacity/{name}/elided_fraction"] = float(elided[i] / max(K * B, 1))
            if fwd_rows is not None:
                raw_b = sum(int(np.asarray(f["text_raw_len_np"], np.int64).sum()) for f in fwd_rows)
                win_b = sum(int(np.asarray(f["text_len_np"], np.int64).sum()) for f in fwd_rows)
                sm["capacity/byte_window/dropped_fraction"] = float(max(raw_b - win_b, 0) / max(raw_b, 1))
            attended = np.stack([np.asarray(d["attention_mask"], dtype=bool) for d in decoded])
            text_token_counts = attended.astype(np.float32).sum(axis=2)
            text_tpb = np.divide(
                text_token_counts, covered_bytes.astype(np.float32),
                out=np.zeros_like(text_token_counts), where=covered_bytes > 0,
            )
            # Lane tpb averages ALL texts; the [K, B] terms feed the SNR decomposition.
            job["tpb"] = text_tpb.mean(axis=1).astype(np.float32)
            job["text_tpb"] = text_tpb.astype(np.float32)
            job["text_tpb_valid"] = covered_bytes > 0
            sm["vocab/raw_tokens_mean"] = float(np.mean([float(d["vocab_raw_tokens"]) for d in decoded]))
            sm["vocab/kept_tokens_mean"] = float(np.mean([float(d["vocab_kept_tokens"]) for d in decoded]))
            if config.alm_enabled:
                # After the compile-grid trim and before pack (which drops the surfaces).
                for d, texts in zip(decoded, lane_texts):
                    d["alm_fields"] = alm_fields(d, texts)
                ok = np.stack([d["alm_fields"]["alm_align_ok"] for d in decoded])
                sm["alm/align_failed_fraction"] = float(1.0 - ok.mean())
            bpb_scorer.pack(decoded)
            sm.update(bpb_scorer.last_pack_metrics)
            reward_keep = np.stack([d["reward_keep_mask"] for d in decoded])
            ce_keep = np.stack([d["ce_keep_mask"] for d in decoded])
            n_attended = max(attended.sum(), 1.0)
            sm["loss_mask/reward_scored_token_fraction"] = float((reward_keep & attended).sum() / n_attended)
            sm["loss_mask/ce_scored_token_fraction"] = float((ce_keep & attended).sum() / n_attended)
            sm["loss_mask/reward_empty_row_fraction"] = float(((reward_keep & attended).sum(axis=2) == 0).mean())
            if unscored_ids is not None:
                ids = np.stack([d["input_ids"] for d in decoded])
                sm["fim/marker_tokens_per_row"] = float((np.isin(ids, unscored_ids) & attended).sum(axis=2).mean())
            job["decoded"] = decoded
            return job, sm

        def int_decode_stage(job):
            # A trailing prefetch sentinel (tag None) is never scored: decoded greedily.
            want_pg = pg is not None and job["tag"] is not None
            temperature = config.tok_temperature if want_pg else 0.0
            seed = job["tag"][0] * G + job["tag"][1] if temperature > 0 else None
            branch, metrics = decode_branch(job["fwd_rows"], job["lane_texts"], temperature=temperature,
                                            seed=seed, want_pg=want_pg)
            job.update(branch)
            job["sample_metrics"] = metrics
            base, base_metrics = decode_branch(job["fwd_rows_base"], job["lane_texts"])
            job["base"] = base
            job["sample_metrics"].update({f"base/{k}": v for k, v in base_metrics.items()})
            apply_reward_intersection(job, base)
            if config.es_spread_min_distance > 0:
                job["spread_distance"] = hamming_distance(whole_sequence_diff((job, base)))
            job["mu"] = None
            if job["fwd_rows_mu"] is not None:
                job["mu"], mu_metrics = decode_branch(job["fwd_rows_mu"], job["lane_texts"])
                job["sample_metrics"]["mu/vocab/kept_tokens_mean"] = mu_metrics["vocab/kept_tokens_mean"]
            for br in (job, base, job["mu"]):
                if br is not None:
                    exclude_unscored(br["decoded"])
            # The device BFS outputs are consumed; free them before the score stage.
            for key in ("fwd_rows", "fwd_rows_base", "fwd_rows_mu"):
                job.pop(key)
            return job

        def whole_sequence_diff(branches):
            """Boundary diff over every token of every segment, on the bytes both branches kept."""
            aux = tuple(
                tuple(br[key] for br in branches)
                for key in ("segment_id", "run_id", "end_byte", "token_byte_lengths")
            )
            all_segments = [seg.index for seg in segments]
            present, _ = intersect_scored_coverage(
                tuple(np.stack([d["attention_mask"] for d in br["decoded"]]) for br in branches),
                *aux, all_segments,
            )
            return segmentation_diff(tuple(present), *aux, all_segments)

        def apply_reward_intersection(job, base):
            # The bpb reward only counts bytes BOTH branches scored (truncation is per tokenization).
            branches = (job, base)
            masks, stats = intersect_scored_coverage(
                tuple(np.stack([d["reward_keep_mask"] for d in br["decoded"]]) for br in branches),
                tuple(br["segment_id"] for br in branches),
                tuple(br["run_id"] for br in branches),
                tuple(br["end_byte"] for br in branches),
                tuple(br["token_byte_lengths"] for br in branches),
                [seg.index for seg in segments if seg.in_reward],
            )
            for br, new in zip(branches, masks):
                for k, d in enumerate(br["decoded"]):
                    d["reward_keep_mask"] = new[k]
            job["sample_metrics"]["loss_mask/reward_intersect_dropped_fraction"] = stats["dropped_fraction"]

        def fixed_sample_stage(item, *, mu_np, tag, snapshot):
            texts_per_lane, per_lane_segments = draw_texts()
            return {
                "tag": tag,
                "sample_scale": 0.0,
                "z": np.broadcast_to(np.asarray(mu_np, np.float32)[None, :], (K, D)).copy(),
                "per_lane_segments": per_lane_segments,
                "lane_texts": texts_per_lane,
                "text_epoch": data_sampler.epoch,
                "native_tpb": native_tpb_of(texts_per_lane),
            }, {}

        def fixed_decode_stage(job):
            encode_start = time.perf_counter()
            rows, window_metrics = fixed_source.encode_rows(job["per_lane_segments"], segments, int_embed=job["z"])
            branch, metrics = assemble_branch(
                rows, sample_metrics=window_metrics, decode_seconds=time.perf_counter() - encode_start,
                fwd_rows=None, lane_texts=job["lane_texts"],
            )
            job.update(branch)
            job["sample_metrics"] = metrics
            job["base"] = job["mu"] = None
            exclude_unscored(job["decoded"])
            return job

        def record_ce(job, ce_loss, ce_gradnorm, bpb_k, ce_terms):
            sm = job["sample_metrics"]
            ce_bpb, ce_tpb = ce_terms
            sm["ce/loss"] = ce_loss
            sm["ce/gradnorm"] = ce_gradnorm
            sm["ce/bits_per_byte"] = float(np.mean(ce_bpb))
            sm["ce/tokens_per_byte"] = float(np.mean(ce_tpb))
            if job["tag"] is not None:
                sm["ce/lr"] = float(ce_lr_schedule(job["tag"][0]))
                sm["ce/lr_hn"] = float(ce_hn_lr_schedule(job["tag"][0]))
            sm["scorer/bits_per_byte"] = float(np.mean(bpb_k))

        def local_reward(branch, bpb):
            # A group with no scored text reports bpb 0; its LM term is 0, not -log(0).
            bpb = np.where(bpb > 0, bpb, 1.0)
            return -config.rl_w_compression * np.log(branch["tpb"]) - config.rl_w_lm * np.log(bpb)

        def ce_region_terms(outputs):
            """(bits/byte, tokens/byte) over the CE mask, each [K]."""
            scored_bytes = np.maximum(outputs[2], 1.0)
            return outputs[1] / scored_bytes / float(np.log(2)), outputs[3] / scored_bytes

        def fwd_bpb(dicts):
            """(mean_bpb[K], (text_bpb[K, B], valid[K, B])) from a forward-only pass."""
            out = bpb_scorer.score_forward_mean_bpb(dicts)
            return out[4], (out[5], out[6])

        def snr_branch(payload, bpb_pair):
            return {
                "text_tpb": payload["text_tpb"], "text_tpb_valid": payload["text_tpb_valid"],
                "text_bpb": bpb_pair[0], "text_bpb_valid": bpb_pair[1],
            }

        def score_stage(job):
            base = job["base"]
            if jax.process_count() > 1:
                # A cross-host length mismatch would compile different programs and deadlock.
                lockstep_state["llm_seq_len"] = repr((job["llm_seq_len"], base and base["llm_seq_len"]))
                if job.get("pg") is not None:
                    lockstep_state["pg_shapes"] = repr(jax.tree.map(np.shape, job["pg"]))
            # Both halves of a pair are read at the same weights: the reference
            # forward runs first, then the CE step returns its pre-update bpb.
            bpb_base = None
            if base is not None:
                bpb_base, bpb_pair_base = fwd_bpb(base["decoded"])
            outputs, ce_stats = bpb_scorer.score_and_train_per_token(job["decoded"])
            bpb, bpb_pair = outputs[6], (outputs[7], outputs[8])
            record_ce(job, *ce_stats, bpb if bpb_base is None else bpb_base, ce_region_terms(outputs))
            r = local_reward(job, bpb)
            sm = job["sample_metrics"]
            for prefix, br in (("", job), ("base/", base), ("mu/", job["mu"])):
                if br is not None:
                    lane = mean_log_ratio(br["text_tpb"], job["native_tpb"], br["text_tpb_valid"])
                    sm[f"{prefix}compression/log_ratio_to_native"] = float(lane.mean())
            adv_raw = snr = None
            if base is not None:
                r_base = local_reward(base, bpb_base)
                adv_raw = r - r_base
                snr = paired_deltas(
                    snr_branch(job, bpb_pair), snr_branch(base, bpb_pair_base),
                    w_compression=config.rl_w_compression, w_lm=config.rl_w_lm,
                )
                sm["reward/baseline_mean"] = float(r_base.mean())
                sm["reward/paired_delta_mean"] = float(adv_raw.mean())
                sm["reward/paired_delta_std"] = float(adv_raw.std())
                sm["reward/paired_win_fraction"] = float((adv_raw > 0).mean())
                sm["reward/paired_tie_fraction"] = float((adv_raw == 0).mean())
                sm["tokens_per_byte_baseline"] = float(base["tpb"].mean())
                sm["bits_per_byte_baseline"] = float(np.mean(bpb_base))
            if job["mu"] is not None:
                sm["mu/tokens_per_byte"] = float(job["mu"]["tpb"].mean())
                sm["mu/bits_per_byte"] = float(np.mean(fwd_bpb(job["mu"]["decoded"])[0]))
            return None, {
                "tag": job["tag"], "adv_raw": adv_raw, "y": job.get("y"), "cma_gen": job.get("cma_gen"),
                "r": r, "tpb": job["tpb"], "spread_distance": job.get("spread_distance"),
                "bpb": bpb, "z": job["z"], "sample_scale": job["sample_scale"],
                "metrics": sm, "text_epoch": job["text_epoch"], "snr": snr, "pg": job.get("pg"),
            }

        # Generation-aligned prefetch: all G groups of a generation are drawn from one NES state.
        prefetch_depth = G if nes is not None else 1
        pipeline = Pipeline(
            [
                AcceleratorStage("int_sample", fn=fixed_sample_stage if fixed_mode else int_sample_stage),
                ThreadStage("int_decode", fn=fixed_decode_stage if fixed_mode else int_decode_stage),
                AcceleratorStage("score", fn=score_stage),
            ],
            queue_size=max(4, prefetch_depth + 2),
        )
        pipeline.setup()
        num_steps = config.num_steps

        def tag_stream():
            for step in range(num_steps):
                for g in range(G):
                    yield (step, g)
            # Trailing prefetch sentinels: drawn, never scored.
            for _ in range(prefetch_depth):
                yield None

        def stage_inputs(tag):
            return dict(mu_np=np.asarray(mu), tag=tag, snapshot=nes.snapshot() if nes is not None else None)

        sample_stage_fn = fixed_sample_stage if fixed_mode else int_sample_stage
        tag_iter = tag_stream()
        decode_q = pipeline.input_queue("int_decode")
        for _ in range(prefetch_depth):
            job, _ = sample_stage_fn(None, **stage_inputs(next(tag_iter)))
            decode_q.put(job)

        def save_checkpoint(step: int) -> None:
            """mu, the NES state and the trained scorer weights (no optimizer moments)."""
            save_dict = {"mu": np.asarray(mu), "ce_trainable": jax_leaves(bpb_scorer.ce_trainable)}
            if nes is not None:
                save_dict["cma_state"] = nes.state_dict()
            if pg is not None:
                save_dict["int_trainable"] = dict(pg.masters)
            checkpoint_manager.save(
                step, args=ocp.args.StandardSave(save_dict, custom_metadata={**config_dict, "step": step}),
            )

        def mean_numeric_metrics(metrics_list):
            out = {}
            for key in set().union(*(m.keys() for m in metrics_list)):
                vals = [float(m[key]) for m in metrics_list
                        if key in m and isinstance(m[key], (int, float, np.number))]
                if vals:
                    out[key] = float(np.mean(vals))
            return out

        pbar = tqdm(total=num_steps, disable=not main_process)
        for _ in range(num_steps * G):
            tag = next(tag_iter)
            out = pipeline.step({"int_sample": stage_inputs(tag)})["score"]
            cur_step, cur_g = out["tag"]
            if cur_g == 0:
                outs = []
            outs.append(out)
            if cur_g < G - 1:
                continue

            policy_extra = {}
            paired = outs[0]["adv_raw"] is not None
            if paired:
                fitness = np.concatenate([o["adv_raw"] for o in outs])
            if nes is not None:
                y_all = np.concatenate([o["y"] for o in outs])
                gens = np.asarray([o["cma_gen"] for o in outs])
                assert gens.max() == gens.min(), f"generation spans several NES states: {sorted(set(gens))}"
                nes.lr_scale = es_schedule_coeff(nes_lr_schedule, cur_step, num_steps)
                nes.tell(y_all, fitness)
                spread = [o["spread_distance"] for o in outs if o["spread_distance"] is not None]
                if spread:
                    spread_dist = float(np.median(np.concatenate(spread)))
                    spread_target = config.es_spread_min_distance * es_schedule_coeff(
                        spread_schedule, cur_step, num_steps)
                    nes.floor_spread(spread_dist, spread_target, SPREAD_RATE, SPREAD_MAX)
                    policy_extra["policy/spread_ref_distance_median"] = spread_dist
                    policy_extra["policy/spread_target"] = spread_target
                mu = jnp.asarray(nes.mean.astype(np.float32))
            if pg is not None:
                # One advantage per lane: the paired reward standardized over the step's G*K lanes.
                adv = ((fitness - fitness.mean()) / (fitness.std() + 1e-6)).astype(np.float32)
                for g, o in enumerate(outs):
                    pg.backward(o["pg"], o["z"], adv[g * K:(g + 1) * K], o["metrics"])
                pg.apply()
            # One CE step on the gradient accumulated over all groups.
            ce_gradnorm = bpb_scorer.ce_apply_accumulated()
            pbar.update(1)

            rewards_c = np.concatenate([o["r"] for o in outs])
            tpb_c = np.concatenate([o["tpb"] for o in outs])
            bpb_c = np.concatenate([o["bpb"] for o in outs])
            sample_scale = outs[-1]["sample_scale"]
            log_dict = {
                "reward/mean": float(rewards_c.mean()),
                "reward/std": float(rewards_c.std()),
                "reward/compression_mean": float((-tpb_c).mean()),
                "reward/bpb_mean": float((-bpb_c).mean()),
                "tokens_per_byte": float(tpb_c.mean()),
                "tokens_per_byte_min": float(tpb_c.min()),
                "tokens_per_byte_max": float(tpb_c.max()),
                "bits_per_byte": float(bpb_c.mean()),
                "policy/mu_drift": float(np.linalg.norm(np.asarray(mu) - mu_init)),
                "policy/es_sample_scale": float(sample_scale),
                "data/text_epoch": float(np.mean([o["text_epoch"] for o in outs])),
                "step": cur_step,
            }
            log_dict.update(policy_extra)
            log_dict.update(mean_numeric_metrics([o["metrics"] for o in outs]))
            # The per-group records carry nan; this is the applied (mean) gradient's norm.
            log_dict["ce/gradnorm"] = ce_gradnorm
            # Lane by lane: what each draw scored and how far it sat from the reference.
            z_c = np.concatenate([o["z"] for o in outs]).astype(np.float64)
            drift = np.linalg.norm(z_c - np.asarray(mu_init, np.float64)[None, :], axis=1)
            for j in range(len(z_c)):
                lane = f"debug/lane_{j:02d}"
                log_dict[f"{lane}/reward"] = float(rewards_c[j])
                log_dict[f"{lane}/tpb"] = float(tpb_c[j])
                log_dict[f"{lane}/drift"] = float(drift[j])
                if paired:
                    log_dict[f"{lane}/paired_reward"] = float(fitness[j])
            if nes is not None:
                log_dict.update({f"policy/cma_{k}": v for k, v in nes.metrics().items()})
                log_dict["policy/cma_staleness"] = float(nes.generation - 1 - gens.mean())
            if pg is not None:
                log_dict.update(pg.metrics(cur_step))
            if paired:
                snr = [o["snr"] for o in outs]
                log_dict.update(snr_metrics(
                    {n: np.concatenate([s[0][n] for s in snr]) for n in snr[0][0]},
                    np.concatenate([s[1] for s in snr]),
                    raw_total=np.concatenate([s[2] for s in snr]),
                ))
            log_dict.update(hn_hash_metrics(bpb_scorer.hn_weights, env))
            log_dict["hbm/in_use_gib"], log_dict["hbm/peak_gib"] = hbm_gib()
            if jax.process_count() > 1:
                crc = zlib.crc32(np.ascontiguousarray(np.asarray(mu, dtype=np.float32)).view(np.uint8))
                if nes is not None:
                    for v in nes.state_dict().values():
                        crc = zlib.crc32(np.ascontiguousarray(np.asarray(v, np.float64)).reshape(-1).view(np.uint8), crc)
                for key in ("reward/mean", "tokens_per_byte", "vocab/kept_tokens_mean", "vocab/raw_tokens_mean"):
                    if key in log_dict:
                        crc = zlib.crc32(np.float64(log_dict[key]).tobytes(), crc)
                for name in sorted(lockstep_state):
                    crc = zlib.crc32(f"{name}:{lockstep_state[name]}".encode(), crc)
                assert_same_across_processes(np.uint32(crc), f"RL lockstep digest at step {cur_step}")
            if main_process:
                delta_str = (
                    f"delta={log_dict['reward/paired_delta_mean']:+.4f} "
                    if "reward/paired_delta_mean" in log_dict else ""
                )
                print(
                    f"step {cur_step} tpb={log_dict['tokens_per_byte']:.4f} "
                    f"bpb={log_dict['bits_per_byte']:.4f} ce={log_dict['ce/loss']:.4f} {delta_str}"
                    f"r={log_dict['reward/mean']:.4f} es_scale={sample_scale:.4f} "
                    f"mu_drift={log_dict['policy/mu_drift']:.4f} hbm={log_dict['hbm/in_use_gib']:.2f}G"
                    + "".join(f" {k}={log_dict[k]:.4f}" for k in ("pg/vocab_nll", "pg/tok_nll_per_text")
                              if k in log_dict)
                )
            wandb_log(log_dict, step=cur_step)

            if eval_enabled and config.eval_interval > 0 and (cur_step + 1) % config.eval_interval == 0:
                run_eval(mu, cur_step + 1)
            save_checkpoint(cur_step + 1)

        pbar.close()
        checkpoint_manager.wait_until_finished()
        checkpoint_manager.close()
        # A fast host must not exit while another is still flushing shards.
        sync("training complete")
        pipeline.shutdown()
        if config.use_wandb and main_process:
            wandb.finish()

    jax.distributed.shutdown()
    # Skip interpreter atexit joins (JAX/orbax/engine threads) that can hang.
    hard_exit()


if __name__ == "__main__":
    # On a one-host slice jax.distributed.initialize breaks the run, so gate it.
    if os.environ.get("JAX_PLATFORMS") != "cpu" and tpu_slice_host_count() > 1:
        jax.distributed.initialize()
    train(load_rl_config())
