"""Rebuild the eval LM of a finished ``scripts/train_rl.py`` run.

An RL checkpoint stores ``mu`` (the policy mean, a tokenizer embedding ``[D]``),
``ce_trainable`` (``{"hn": ..., "llm": ...}``: the co-trained hypernet and the LLM
body or its LoRA adapters) and, after a policy-gradient run, ``int_trainable``
(``{"vocab": ..., "tok": ...}``: each sampled half's INT weights). Everything else is
rebuilt from the run's ``args.yaml``, the way ``run_eval`` in train_rl.py builds it.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import get_type_hints

import numpy as np


def known_fields(cls, raw: dict) -> dict:
    """``raw`` without the keys ``cls`` (recursively) no longer has."""
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    out = {}
    for key, value in raw.items():
        if key not in names:
            continue
        if dataclasses.is_dataclass(hints[key]) and isinstance(value, dict):
            value = known_fields(hints[key], value)
        out[key] = value
    return out


def load_rl_config(checkpoint_dir: str | Path):
    """The ``RLConfig`` a run was launched with. Options that have since been removed
    from the code are dropped (the code now does what the paper runs did)."""
    import yaml

    from int.config import _from_dict, checkpoint_path
    from zett.rl_config import RLConfig

    raw = yaml.safe_load((checkpoint_path(checkpoint_dir) / "args.yaml").read_text()) or {}
    return _from_dict(RLConfig, known_fields(RLConfig, raw))


def restore_rl_checkpoint(checkpoint_dir: str | Path, step: int = -1):
    """``(mu, ce_trainable, step, int_trainable)`` of an RL checkpoint."""
    import jax
    import orbax.checkpoint as ocp

    from int.config import checkpoint_path

    root = checkpoint_path(checkpoint_dir)
    mgr = ocp.CheckpointManager(root)
    resolved = mgr.latest_step() if step < 0 else step
    if resolved is None:
        raise ValueError(f"no checkpoint step found in {checkpoint_dir}")
    # Every leaf as numpy: pod saves are sharded over a mesh this host may not have.
    meta = ocp.PyTreeCheckpointHandler().metadata(root / str(resolved) / "default")
    restore_args = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), getattr(meta, "tree", meta))
    tree = mgr.restore(resolved, args=ocp.args.PyTreeRestore(restore_args=restore_args))
    return (np.asarray(tree["mu"], dtype=np.float32), tree.get("ce_trainable", {}), resolved,
            tree.get("int_trainable") or {})


def swap_int_leaves(weights: dict, trained: dict) -> dict:
    """``weights`` with the ``trained`` leaves in, each on the live leaf's dtype and sharding."""
    import jax

    from int.sharding import to_global

    out = dict(weights)
    for key in sorted(trained):
        if key not in out:
            raise KeyError(f"checkpoint INT key {key!r} not in live weights")
        live, host = out[key], np.asarray(trained[key])
        if tuple(host.shape) != tuple(live.shape):
            raise ValueError(f"{key}: checkpoint {host.shape} != live {live.shape}")
        out[key] = to_global(host.astype(jax.dtypes.canonicalize_dtype(live.dtype)), live.sharding)
    return out


def apply_int_trainable(artifacts, int_trainable: dict):
    """``IntArtifacts`` with a policy-gradient run's INT weights: ``"vocab"`` on the
    vocabulary's weights, ``"tok"`` on the tok function's trunk copy and the score head.
    An untrained half keeps the checkpoint's weights."""
    from zett.pg import vocab_sub

    weights = swap_int_leaves(artifacts.weights, int_trainable.get("vocab", {}))
    tok = swap_int_leaves(artifacts.weights, int_trainable.get("tok", {}))
    weights["score_head.weight"] = tok["score_head.weight"]
    return dataclasses.replace(artifacts, weights=weights, vocab_weights=vocab_sub(weights),
                               tok_vocab_weights=vocab_sub(tok))


def restore_into_scorer(scorer, ce_trainable: dict, *, env) -> dict[str, int]:
    """Load ``ce_trainable`` into a freshly built scorer, in place.

    Must run before ``scorer.partition_trainable``, which snapshots references the
    generation engine later reads. Each tensor takes the live tensor's sharding and
    dtype; sorted keys so every host of a pod issues the same puts in the same order.
    """
    import jax

    from int.sharding import to_global

    loaded = {"hn": 0, "llm": 0}
    for group, dest in (("hn", scorer.hn_weights), ("llm", scorer.llm_weights)):
        for key, value in sorted((ce_trainable.get(group) or {}).items()):
            if key not in dest:
                raise KeyError(f"checkpoint {group} key {key!r} not in live weights")
            if tuple(dest[key].shape) != tuple(np.asarray(value).shape):
                raise ValueError(f"{group}/{key}: checkpoint {np.asarray(value).shape} != live {tuple(dest[key].shape)}")
            live = env.t2j_iso(dest[key])
            host = np.asarray(value).astype(jax.dtypes.canonicalize_dtype(live.dtype))
            dest[key] = env.j2t_iso(to_global(host, live.sharding))
            loaded[group] += 1
    return loaded


def rl_tokenizer_spec(rl_cfg, mu: np.ndarray, hf_tokenizer: str = ""):
    """``(tokenizer_spec, hf_vocab_size)``: the HF tokenizer ``hf_tokenizer`` (else the
    run's fixed tokenizer), or the INT tokenizer at ``mu``."""
    from zett.evaluation import HFTokenizerSpec, IntEmbedTokenizerSpec

    hf_tokenizer = hf_tokenizer or rl_cfg.rl_fixed_tokenizer
    if hf_tokenizer:
        from zett.fixed_tokenizer import load_tokenizer

        return HFTokenizerSpec(name=hf_tokenizer), int(load_tokenizer(hf_tokenizer).get_vocab_size())
    return IntEmbedTokenizerSpec(embedding=mu, normalizer_ref_int_id=rl_cfg.rl_reference_int_id), None


def rl_eval_int_maxlen(rl_cfg) -> int:
    return rl_cfg.eval_int_tokenizer_maxlen if rl_cfg.eval_int_tokenizer_maxlen >= 0 else rl_cfg.int_tokenizer_maxlen


def engine_named_weights(scorer, *, embed_key, lm_head_key):
    """HF-named weights of the co-trained LLM body with LoRA folded in, for the
    generation engine; the embedding comes separately (``swap_embedding``)."""
    from zett.lora import merge_lora_state
    from zett.vllm_engine import iter_hf_named_weights_from_state

    skip = {embed_key, lm_head_key}
    items = iter_hf_named_weights_from_state(merge_lora_state(
        {**scorer.ce_trainable.get("llm", {}), **scorer.ce_llm_const}, scorer.llm_lora_scale or 1.0,
    ))
    return [(k, v) for k, v in items if k not in skip]


def apply_rl_config_to_eval_config(cfg, rl_cfg, *, explicit: set[str]) -> list[str]:
    """Set the eval knobs the run used on ``cfg``, except those passed on the CLI
    (``explicit``). Returns the adopted ones."""
    adopted = []
    mapping = {
        "llm_name": rl_cfg.llm_name,
        "int_checkpoint": rl_cfg.int_checkpoint,
        "int_tokenizers_dataset": rl_cfg.int_tokenizers_dataset,
        "int_special_tokens": tuple(rl_cfg.int_special_tokens),
        "tasks": list(rl_cfg.eval_tasks),
        "limit": rl_cfg.eval_limit,
        "batch_size": rl_cfg.eval_batch_size,
        "max_seq_len": rl_cfg.eval_max_seq_len,
        "seed": rl_cfg.seed,
    }
    for name, value in mapping.items():
        if name in explicit:
            continue
        if getattr(cfg, name) != value:
            adopted.append(f"{name}={value!r}")
        setattr(cfg, name, value)
    return adopted


def explicit_cli_fields(argv: list[str]) -> set[str]:
    """Field names set on the command line (tyro ``--kebab-case``)."""
    return {arg[2:].split("=", 1)[0].replace("-", "_") for arg in argv if arg.startswith("--")}
