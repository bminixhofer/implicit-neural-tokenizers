"""Evaluate an LLM with a given tokenizer and embeddings on lm-eval tasks.

    # the LLM's own tokenizer and embeddings
    python scripts/eval.py --llm-name meta-llama/Llama-3.2-1B --tokenizer-kind hf \\
        --tokenizer-hf-name meta-llama/Llama-3.2-1B --embedding-method original --tasks dropin_ppl
    # an INT tokenizer by id, embeddings by FVT
    python scripts/eval.py --llm-name meta-llama/Llama-3.2-1B --tokenizer-kind int_id --tokenizer-int-id 1 \\
        --int-checkpoint <ckpt> --embedding-method fvt --tasks dropin_ppl
    # a finished train_rl run (optionally with --tokenizer-hf-name swapped in)
    python scripts/eval.py --rl-checkpoint <run checkpoint dir> --rl-step 2000 --tasks ...
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path
from pprint import pprint

import jax
import numpy as np
import torchax
import tyro

jax.config.update("jax_compilation_cache_dir", "/dev/shm/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

from int.attention import override_torchax_scaled_dot_product_attention
from int.sharding import make_mesh
from zett import special_tokens as special_lib
from zett.evaluation import (
    EvalConfig,
    HFTokenizerSpec,
    IntIdTokenizerSpec,
    load_int_artifacts,
    prepare_evaluation_lm,
    run_lm_eval,
)
from zett.llm import load_llm
from zett.maxmatch import build_orig_vocab_lookup
from zett.sharding import make_fsdp_sharded_weights


def build_lm(cfg, llm, env, mesh):
    """LM for an HF or INT-id tokenizer with the LLM's own or FVT embeddings."""
    _, _, hf_model, _, _, llm_forward_hidden = llm
    if cfg.tokenizer_kind == "hf":
        tokenizer_spec = HFTokenizerSpec(name=cfg.tokenizer_hf_name)
        int_artifacts = None
    else:
        tokenizer_spec = IntIdTokenizerSpec(tokenizer_id=cfg.tokenizer_int_id)
        int_artifacts = load_int_artifacts(
            int_checkpoint=cfg.int_checkpoint, tokenizers_dataset=cfg.int_tokenizers_dataset, mesh=mesh
        )
    return prepare_evaluation_lm(
        env=env,
        mesh=mesh,
        llm_weights=make_fsdp_sharded_weights(hf_model, mesh),
        llm_forward_hidden=llm_forward_hidden,
        hf_model=hf_model,
        tokenizer_spec=tokenizer_spec,
        embedding_method=cfg.embedding_method,
        int_artifacts=int_artifacts,
        fvt_lookup=(build_orig_vocab_lookup(cfg.llm_name, cfg.fvt_max_token_bytes)
                    if cfg.embedding_method == "fvt" else None),
        fvt_max_token_bytes=cfg.fvt_max_token_bytes,
        special_tokens=cfg.int_special_tokens,
        prefix_token=cfg.prefix_token,
        max_seq_len=cfg.max_seq_len,
        length_buckets=cfg.score_length_buckets,
        batch_size=cfg.batch_size,
    )


def build_rl_lm(cfg, rl_cfg, mu, ce_trainable, int_trainable, env, mesh):
    """``(lm, scorer, llm)`` of a finished train_rl run, built as its ``run_eval`` builds it."""
    from zett.bpb_eval import build_bpb_scorer
    from zett.precision import cast_floating, resolve_compute_dtype
    from zett.rl_eval import apply_int_trainable, restore_into_scorer, rl_eval_int_maxlen, rl_tokenizer_spec
    from zett.sampler import IntTPUSampler

    # Eval decodes at mu only, so K follows the eval mesh, not the run's.
    rl_cfg = dataclasses.replace(rl_cfg, num_tokenizers_per_step=mesh.shape["data"] * mesh.shape["fsdp"])
    llm = load_llm(
        rl_cfg.llm_name,
        lora_rank=rl_cfg.llm_lora_rank,
        lora_targets=rl_cfg.llm_lora_targets,
        lora_alpha=rl_cfg.llm_lora_alpha,
        lora_seed=rl_cfg.seed,
    )
    override_torchax_scaled_dot_product_attention(env, rl_cfg.attention_implementation, mesh)
    if rl_cfg.int_checkpoint:
        int_artifacts = load_int_artifacts(
            int_checkpoint=rl_cfg.int_checkpoint, tokenizers_dataset=rl_cfg.int_tokenizers_dataset, mesh=mesh,
        )
        sampler = IntTPUSampler(rl_cfg, env=env, mesh=mesh)
        if int_trainable:
            int_artifacts = apply_int_trainable(int_artifacts, int_trainable)
            sampler.int_weights = int_artifacts.weights
            sampler.vocab_weights = int_artifacts.vocab_weights
            sampler.set_tok_vocab_weights(int_artifacts.tok_vocab_weights)
            print("restored trained INT weights: " + ", ".join(f"{h} {len(v)}" for h, v in sorted(int_trainable.items())))
    else:
        int_artifacts = None
        sampler = None
    scorer = build_bpb_scorer(
        rl_cfg, env, mesh, llm=llm, int_sampler=sampler,
        k_axes=None if sampler is not None else ("data", "fsdp"),
    )
    loaded = restore_into_scorer(scorer, ce_trainable, env=env)
    print(f"restored {loaded['hn']} HN + {loaded['llm']} LLM tensors")
    scorer.partition_trainable()

    _, _, hf_model, _, _, llm_forward_hidden = llm
    tokenizer_spec, hf_vocab_size = rl_tokenizer_spec(rl_cfg, mu, cfg.tokenizer_hf_name)
    lm = prepare_evaluation_lm(
        env=env,
        mesh=mesh,
        llm_weights=cast_floating(scorer.llm_weights, resolve_compute_dtype(rl_cfg.compute_dtype)),
        llm_forward_hidden=llm_forward_hidden,
        hf_model=hf_model,
        tokenizer_spec=tokenizer_spec,
        hf_vocab_size=hf_vocab_size,
        embedding_method="hypernet",
        hypernet=scorer.hn,
        hn_weights=scorer.hn_weights,
        int_conditioning=sampler.conditioning if sampler is not None else None,
        hf_int_embed=np.asarray(mu),
        int_artifacts=int_artifacts,
        fvt_lookup=build_orig_vocab_lookup(rl_cfg.llm_name, rl_cfg.hypernet.orig_vocab_max_token_bytes),
        int_score_threshold=rl_cfg.int_score_threshold,
        int_max_depth=rl_cfg.int_max_depth,
        int_bfs_batch_size=rl_cfg.int_bfs_batch_size,
        int_max_completions=rl_cfg.int_max_completions,
        int_max_width=rl_cfg.int_max_width,
        int_tokenize_batch_size=rl_cfg.eval_tokenize_batch_size,
        # Truncates on the right; must cover the longest task's bytes.
        int_tokenizer_total_maxlen=rl_eval_int_maxlen(rl_cfg),
        fvt_max_token_bytes=rl_cfg.hypernet.orig_vocab_max_token_bytes,
        fixed_vocab_size=rl_cfg.int_max_completions,
        special_tokens=rl_cfg.int_special_tokens,
        special_token_bias=rl_cfg.int_special_token_bias,
        max_seq_len=cfg.max_seq_len,
        batch_size=cfg.batch_size,
        length_buckets=cfg.score_length_buckets,
    )
    return lm, scorer, llm


def attach_vllm(cfg, rl_cfg, lm, scorer, llm) -> None:
    from zett.fixed_tokenizer import load_tokenizer
    from zett.rl_eval import engine_named_weights
    from zett.vllm_engine import VllmGenerationBackend

    _, _, _, embed_key, lm_head_key, _ = llm
    # As train_rl: an HF tokenizer stops on its own id of int_eos_token, an INT vocab on the reserved one.
    hf_name = cfg.tokenizer_hf_name or rl_cfg.rl_fixed_tokenizer
    eos_id = (load_tokenizer(hf_name).token_to_id(rl_cfg.int_eos_token) if hf_name and rl_cfg.int_eos_token
              else special_lib.eos_token_id(rl_cfg))
    print(f"Booting tpu-inference generation engine (vocab={lm.padded_vocab_size})...")
    backend = VllmGenerationBackend.boot_and_sync(
        model_name=rl_cfg.llm_name,
        named_weights=engine_named_weights(scorer, embed_key=embed_key, lm_head_key=lm_head_key),
        vocab_size=lm.padded_vocab_size,
        pred_embedding=lm.pred_embedding_numpy(),
        max_model_len=rl_cfg.gen_max_model_len or (cfg.max_seq_len + 512),
        kv_cache_memory_bytes=int(rl_cfg.gen_kv_cache_gib * (1 << 30)),
        max_num_seqs=rl_cfg.gen_max_num_seqs,
        eos_token_id=eos_id,
        max_gen_toks_default=rl_cfg.gen_max_toks_default,
        valid_vocab_size=lm.actual_vocab_size,
    )
    lm.set_generation_backend(backend)


def main() -> None:
    cfg = tyro.cli(EvalConfig)
    print("JAX backend/devices:", jax.default_backend(), jax.devices())
    pprint(dataclasses.asdict(cfg))
    if os.environ.get("JAX_PLATFORMS") == "cpu":
        jax.config.update("jax_default_device", jax.devices("cpu")[0])

    rl_cfg = None
    if cfg.rl_checkpoint:
        from zett.rl_eval import (apply_rl_config_to_eval_config, explicit_cli_fields, load_rl_config,
                                  restore_rl_checkpoint)

        rl_cfg = load_rl_config(cfg.rl_checkpoint)
        adopted = apply_rl_config_to_eval_config(cfg, rl_cfg, explicit=explicit_cli_fields(sys.argv[1:]))
        mu, ce_trainable, rl_step, int_trainable = restore_rl_checkpoint(cfg.rl_checkpoint, cfg.rl_step)
        print(f"RL checkpoint {cfg.rl_checkpoint} step {rl_step}: mu {mu.shape}, ce_trainable {sorted(ce_trainable)}")
        print("adopted from the run's args.yaml: " + (", ".join(adopted) or "(nothing differed)"))

    mesh = make_mesh(tp_size=1)
    # Loaded on CPU outside the torchax env.
    llm = load_llm(cfg.llm_name) if rl_cfg is None else None
    with torchax.default_env() as env, jax.set_mesh(mesh):
        override_torchax_scaled_dot_product_attention(env)
        if rl_cfg is None:
            lm = build_lm(cfg, llm, env, mesh)
        else:
            lm, scorer, llm = build_rl_lm(cfg, rl_cfg, mu, ce_trainable, int_trainable, env, mesh)
            if rl_cfg.generation_backend == "vllm":
                attach_vllm(cfg, rl_cfg, lm, scorer, llm)

        from lm_eval.loggers import EvaluationTracker

        evaluation_tracker = None
        if cfg.output_dir:
            output_dir = Path(cfg.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "args.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2, default=str))
            evaluation_tracker = EvaluationTracker(output_path=str(output_dir))
        results = run_lm_eval(
            lm=lm,
            tasks=cfg.tasks,
            batch_size=cfg.batch_size,
            limit=cfg.limit,
            seed=cfg.seed,
            record_token_counts=cfg.record_token_counts,
            evaluation_tracker=evaluation_tracker,
        )
        pprint(results["results"])
        for key in ("token_counts", "gen_diagnostics"):
            if key in results:
                print(f"{key}:")
                pprint(results[key])

        if evaluation_tracker is not None:
            # The tracker would otherwise store the repr of `lm`.
            evaluation_tracker.general_config_tracker.model_source = "zettlm"
            samples = results.pop("samples", {})
            evaluation_tracker.save_results_aggregated(results=results, samples=samples)
            for task_name in results.get("configs", {}):
                evaluation_tracker.save_results_samples(task_name=task_name, samples=samples[task_name])
            print(f"Wrote results + samples to {cfg.output_dir}")


if __name__ == "__main__":
    main()
