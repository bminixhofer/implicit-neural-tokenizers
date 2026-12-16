from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class HypernetConfig:
    """The hash hypernetwork (zett.model.Hypernet) that embeds a sampled vocabulary."""

    # MaxMatch pieces per surface (longer surfaces are truncated to their prefix).
    surface_maxlen: int = 8
    # Prefix-ladder rungs cover lengths 2..hash_max_order; keep equal to surface_maxlen.
    # (hash_max_order - 1) * hash_num_subtables must divide the LLM hidden size.
    hash_max_order: int = 9
    hash_num_subtables: int = 2
    # Rows per ladder rung.
    hash_vocab_size: int = 262144
    # Per-tokenizer conditioning: "none" or "embed_diff:<id>" (z - z[<id>]), which
    # gates the hypernet's residual (exactly 0 at the reference tokenizer).
    int_embedding_kind: str = "none"
    # Surface byte width of sampled vocabularies.
    surface_maxlen_bytes: int = 128
    # LLM tokens longer than this many bytes are left out of the MaxMatch lookup.
    orig_vocab_max_token_bytes: int = 32

    @property
    def use_int_embedding(self) -> bool:
        return self.int_embedding_kind != "none"


@dataclass
class ZettConfig:
    llm_name: str = "Qwen/Qwen3-0.6B"

    # Mesh is (data, fsdp, tp); fsdp_size = num_devices // (data_size * tp_size).
    tp_size: int = 1
    data_size: int = 1

    # LLM attention backend: dense fp32-softmax ("naive") or Pallas splash (S % 128 == 0).
    attention_implementation: Literal["naive", "splash"] = "naive"

    vocab_size: int = 262144  # padded size of every sampled vocabulary
    num_tokenizers_per_step: int = 4

    # -- INT sampler ---------------------------------------------------------
    int_checkpoint: str = ""
    int_step: int = -1
    # Tokenizers dataset supplying the normalizer id space; empty = the checkpoint's own.
    int_tokenizers_dataset: str = ""
    int_score_threshold: float = 0.5
    int_max_depth: int = 128
    int_bfs_batch_size: int = 2048
    int_max_completions: int = 262_144
    int_max_width: int = 131_072
    # Byte cap on the text fed to the INT tokenizer; -1 = its trained width.
    int_tokenizer_maxlen: int = -1
    # Surfaces reserved at ids 0..n-1 of every sampled vocabulary (zett/special_tokens.py).
    int_special_tokens: tuple[str, ...] = ()
    # Which of int_special_tokens ends generation; empty = none.
    int_eos_token: str = ""
    # Added to the reserved ids' unigram scores so they win the CRF decode.
    int_special_token_bias: float = 0.0

    hypernet: HypernetConfig = field(default_factory=HypernetConfig)

    # -- Data ----------------------------------------------------------------
    text_data_dir: str = "/mnt/disks/persist/multilingual_data"
    embedding_dim: int = 768
    text_batch_size: int = 32  # per tokenizer
    block_size: int = 128  # LLM sequence length
    text_num_workers: int = 2
    queue_size: int = 2

    # -- Training ------------------------------------------------------------
    lr: float = 1e-4
    num_steps: int = 10000
    warmup_steps: int = 500
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    optimizer: Literal["adamw", "muon"] = "adamw"
    muon_eps: float = 1e-7
    seed: int = 42
    # Hypernet/LLM forward dtype; masters and optimizer state stay float32.
    compute_dtype: str = "float32"
    # Token chunks of the chunked CE (the [M, V] logits are never materialized).
    ce_num_chunks: int = 8

    # "lm": next-token CE on the sampled tokenizer; "alm": ALM self-distillation
    # against the frozen LLM on its own tokenizer.
    losses: tuple[str, ...] = ("lm",)

    # -- Logging / checkpoint ------------------------------------------------
    name: str = "unnamed"
    wandb_project: str = "int-zett"
    use_wandb: bool = True
    log_interval: int = 10
    sync_interval: int = 500
    checkpoint_dir: str = "checkpoints/zett"
    checkpoint_interval: int = 1000
    resume_from: str = ""

    # -- In-training eval ----------------------------------------------------
    eval_interval: int = 0  # 0 = disabled
    eval_at_step_zero: bool = False
    eval_tasks: tuple[str, ...] = ()
    eval_limit: int | None = None
    eval_batch_size: int = 8
    eval_max_seq_len: int = 1024
    eval_tokenize_batch_size: int = 64

    @property
    def alm_enabled(self) -> bool:
        return "alm" in self.losses


def validate_losses(cfg: ZettConfig) -> None:
    if not cfg.losses or set(cfg.losses) - {"lm", "alm"} or len(set(cfg.losses)) != len(cfg.losses):
        raise ValueError(f"losses must be distinct names from ('lm', 'alm'), got {cfg.losses}")
