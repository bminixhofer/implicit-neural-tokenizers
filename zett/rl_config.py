"""Config for RL over the INT tokenizer embedding (scripts/train_rl.py).

`RLConfig` extends `ZettConfig`, so it is also a valid config for `IntTPUSampler`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from int.config import parse_config
from zett.config import ZettConfig, validate_losses
from zett.fim import FIM_FORMATS


@dataclass(frozen=True)
class ESSamplingMode:
    kind: Literal["nes", "none"]
    # Initial draw radius (expected distance of a draw from the mean).
    sigma: float | None = None


@dataclass(frozen=True)
class ESSchedule:
    kind: Literal["constant", "lr"]
    warmup_steps: int = 0


@dataclass(frozen=True)
class Segment:
    index: int
    # Marker that ends this segment; "" for the last one.
    end_marker: str
    keep: Literal["whole", "head", "tail", "head_tail"]
    byte_cap: int
    priority: int
    head_frac: float
    in_reward: bool
    in_ce: bool


@dataclass
class RLConfig(ZettConfig):
    # INT id whose embedding initializes mu and defines the reward reference and normalizer.
    rl_reference_int_id: int = 0
    rl_language: str = "eng_Latn"

    # "nes:<radius0>" (NES search over the embedding) or "none" (fixed tokenizer).
    es_sampling_mode: str = "none"
    # Bounds on the NES draw radius; 0 = unbounded. min == max pins it.
    cma_radius_min: float = 0.0
    cma_radius_max: float = 0.0
    nes_lr_mean: float = 0.1
    nes_lr_sigma: float = 0.01
    nes_lr_b: float = 0.01
    # Multiplier on the NES rates: "constant" or "lr" (warmup, then linear decay to 0).
    nes_lr_schedule: str = "constant"
    # .npz with the initial NES covariance `cov` [D, D] (scripts/make_init_cov.py).
    es_init_cov: str = ""
    # Behavioural radius floor: widen draws until the median hamming distance of the
    # lanes' segmentations to the reference's reaches this (0 = off).
    es_spread_min_distance: float = 0.0
    es_spread_schedule: str = "constant"

    # reward = -w_compression * log(tpb) - w_lm * log(bpb), paired against the reference.
    rl_w_compression: float = 1.0
    rl_w_lm: float = 0.0

    # Segments: each text is cut after each marker; every tuple below has one entry
    # per segment (+1 under fim_split_middle, +1 under fim_aligned_rate).
    rl_segment_markers: tuple[str, ...] = ()
    # Texts may end before the later markers (those segments are then empty).
    rl_segment_allow_missing_tail: bool = False
    # Which part survives the token budget: whole | head | tail | head_tail.
    rl_segment_keep: tuple[str, ...] = ("whole",)
    # Bytes fed to the CRF per segment (-1 = int_tokenizer_maxlen).
    rl_segment_byte_cap: tuple[int, ...] = (-1,)
    # Token budget allocation order (a permutation of range(N), 0 first).
    rl_segment_priority: tuple[int, ...] = (0,)
    # head_tail only: share of the segment's tokens that goes to its head.
    rl_segment_head_frac: tuple[float, ...] = (0.5,)
    rl_reward_segments: tuple[int, ...] = (0,)
    rl_ce_segments: tuple[int, ...] = (0,)

    # Appended to every training text (e.g. the EOS surface).
    text_suffix: str = ""
    # Pad LLM rows to the smallest of n evenly spaced lengths that fits the batch.
    n_compile_grid: int = 1

    # Fill-in-the-middle (zett/fim.py).
    fim_rate: float = 0.0
    fim_formats: tuple[str, ...] = ()
    # (prefix, suffix, middle) marker surfaces; must be int_special_tokens.
    fim_tokens: tuple[str, ...] = ()
    # spm_nomid only: tokenize prefix and middle as separate segments.
    fim_split_middle: bool = False
    fim_window_bytes: int = 0
    # (lo, hi): middle length log-uniform in [lo, hi] chars.
    fim_middle_chars: tuple[int, ...] = ()
    # Fraction of FIM rows cut on word boundaries (their middle gets its own segment).
    fim_aligned_rate: float = 0.0

    # Fixed-tokenizer arm: path to a tokenizer that replaces the INT sampler.
    rl_fixed_tokenizer: str = ""

    # "policy_grad" also samples the tokenizer of each lane (vocabulary at int_temperature,
    # segmentation at tok_temperature; 0 = greedy) and trains the INT weights of each
    # sampled half on the policy gradient (zett/pg.py) at peak lr pg_int_lr.
    rl_mode: Literal["embedding_es", "policy_grad"] = "embedding_es"
    int_temperature: float = 0.0
    tok_temperature: float = 0.0
    pg_int_lr: float = 1e-4

    # CE co-training of the hypernet and LLM; HN rates default to lr_lm / lr_hn when 0.
    lr_lm: float = 1e-5
    lr_hn: float = 0.0
    lr_hn_embed: float = 0.0
    lr_hn_source_embed: float = 0.0
    # 0 = full fine-tuning; > 0 = LoRA adapters of this rank.
    llm_lora_rank: int = 0
    # 0 -> alpha = rank.
    llm_lora_alpha: float = 0.0
    llm_lora_targets: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )

    # Groups of K lanes per NES generation / optimizer step.
    rl_groups_per_step: int = 1

    eval_tasks: tuple[str, ...] = ()
    eval_num_fewshot: int = 0
    eval_batch_size: int = 8
    eval_limit: int | None = None
    eval_max_seq_len: int = 1024
    eval_tokenize_batch_size: int = 64
    # Byte cap of the eval INT encoder; -1 = int_tokenizer_maxlen.
    eval_int_tokenizer_maxlen: int = -1
    # Per-sample lm-eval dumps go to <dir>/<name>/step<N>/ (empty = off).
    eval_samples_dir: str = ""

    # "vllm" attaches a generation engine to the eval LM for generate_until tasks.
    generation_backend: Literal["none", "vllm"] = "none"
    gen_kv_cache_gib: float = 4.0
    # 0 -> eval_max_seq_len + 512.
    gen_max_model_len: int = 0
    gen_max_toks_default: int = 256
    gen_max_num_seqs: int = 64
    # 0 = every local chip.
    gen_tp_size: int = 0

    wandb_project: str = "int-rl"
    checkpoint_dir: str = "checkpoints/rl"


def load_rl_config() -> RLConfig:
    return parse_config(RLConfig)


def parse_es_sampling_mode(raw: str) -> ESSamplingMode:
    parts = raw.strip().split(":")
    if parts == ["none"]:
        return ESSamplingMode(kind="none")
    if parts[0] == "nes" and len(parts) == 2 and float(parts[1]) > 0:
        return ESSamplingMode(kind="nes", sigma=float(parts[1]))
    raise ValueError(f"es_sampling_mode must be 'nes:<radius0>' or 'none', got {raw!r}")


def parse_es_schedule(raw: str) -> ESSchedule:
    if raw not in ("constant", "lr"):
        raise ValueError(f"schedule must be 'constant' or 'lr', got {raw!r}")
    return ESSchedule(kind=raw)


def resolve_schedule(config: RLConfig, raw: str) -> ESSchedule:
    return ESSchedule(kind=parse_es_schedule(raw).kind, warmup_steps=config.warmup_steps)


def es_schedule_coeff(schedule: ESSchedule, step: int, num_steps: int) -> float:
    """"lr": 0 -> 1 over warmup_steps, then 1 -> 0 at num_steps."""
    if schedule.kind == "constant" or num_steps <= 1:
        return 1.0
    w = schedule.warmup_steps
    if step < w:
        return step / w
    return max(1.0 - (step - w) / max(num_steps - w, 1), 0.0)


def resolve_segments(config: RLConfig) -> list[Segment]:
    markers = tuple(config.rl_segment_markers)
    n = len(markers) + 1 + int(config.fim_split_middle) + int(config.fim_aligned_rate > 0)
    tuples = {
        "rl_segment_keep": tuple(config.rl_segment_keep),
        "rl_segment_byte_cap": tuple(config.rl_segment_byte_cap),
        "rl_segment_priority": tuple(config.rl_segment_priority),
        "rl_segment_head_frac": tuple(config.rl_segment_head_frac),
    }
    for name, value in tuples.items():
        if len(value) != n:
            raise ValueError(f"{name} has {len(value)} entries but there are {n} segments; it needs one entry per segment")
    if any(not m for m in markers):
        raise ValueError("rl_segment_markers entries must be non-empty")
    for keep in tuples["rl_segment_keep"]:
        if keep not in ("whole", "head", "tail", "head_tail"):
            raise ValueError(f"rl_segment_keep entries must be whole|head|tail|head_tail, got {keep!r}")
    if sorted(tuples["rl_segment_priority"]) != list(range(n)):
        raise ValueError(f"rl_segment_priority must be a permutation of range({n})")
    for i, (keep, frac) in enumerate(zip(tuples["rl_segment_keep"], tuples["rl_segment_head_frac"])):
        if keep == "head_tail" and not 0.0 < frac < 1.0:
            raise ValueError(f"rl_segment_head_frac[{i}]={frac} must be in (0, 1)")
    reward, ce = set(config.rl_reward_segments), set(config.rl_ce_segments)
    for name, ids in (("rl_reward_segments", reward), ("rl_ce_segments", ce)):
        if not ids or not ids <= set(range(n)):
            raise ValueError(f"{name}={sorted(ids)} empty or out of range for {n} segments")
    caps = [config.int_tokenizer_maxlen if cap < 0 else cap for cap in tuples["rl_segment_byte_cap"]]
    if any(cap <= 0 for cap in caps):
        raise ValueError("rl_segment_byte_cap entries must be > 0 (or -1 with int_tokenizer_maxlen set)")
    return [
        Segment(
            index=i,
            end_marker=markers[i] if i < len(markers) else "",
            keep=tuples["rl_segment_keep"][i],
            byte_cap=caps[i],
            priority=tuples["rl_segment_priority"][i],
            head_frac=tuples["rl_segment_head_frac"][i],
            in_reward=i in reward,
            in_ce=i in ce,
        )
        for i in range(n)
    ]


def validate_fim(config: RLConfig) -> None:
    if not 0.0 <= config.fim_rate <= 1.0:
        raise ValueError("fim_rate must be in [0, 1]")
    if config.fim_rate == 0.0:
        if config.fim_split_middle or config.fim_window_bytes or config.fim_middle_chars or config.fim_aligned_rate:
            raise ValueError("fim_split_middle / fim_window_bytes / fim_middle_chars / fim_aligned_rate need fim_rate > 0")
        return
    if config.fim_window_bytes < 0 or not 0.0 <= config.fim_aligned_rate <= 1.0:
        raise ValueError("fim_window_bytes must be >= 0 and fim_aligned_rate in [0, 1]")
    if config.fim_aligned_rate > 0 and not config.fim_split_middle:
        raise ValueError("fim_aligned_rate needs fim_split_middle")
    if config.fim_middle_chars and not (
        len(config.fim_middle_chars) == 2 and 1 <= config.fim_middle_chars[0] <= config.fim_middle_chars[1]
    ):
        raise ValueError(f"fim_middle_chars {config.fim_middle_chars} must be (lo, hi) with 1 <= lo <= hi")
    if config.fim_split_middle and tuple(config.fim_formats) != ("spm_nomid",):
        raise ValueError("fim_split_middle needs fim_formats=('spm_nomid',)")
    if len(config.fim_tokens) != 3:
        raise ValueError("fim_tokens must be the (prefix, suffix, middle) marker surfaces")
    if not config.fim_formats or set(config.fim_formats) - set(FIM_FORMATS):
        raise ValueError(f"fim_formats {config.fim_formats} must be a non-empty subset of {FIM_FORMATS}")
    missing = set(config.fim_tokens) - set(config.int_special_tokens)
    if not config.rl_fixed_tokenizer and missing:
        raise ValueError(f"fim_tokens {sorted(missing)} are not int_special_tokens")


def validate_compile_grid(config: RLConfig) -> None:
    n = config.n_compile_grid
    if n < 1 or config.block_size % (128 * n) != 0:
        raise ValueError(f"block_size ({config.block_size}) must be a multiple of 128 * n_compile_grid ({n})")


def validate(config: RLConfig) -> ESSamplingMode:
    """Check the whole config; returns the parsed sampling mode."""
    mode = parse_es_sampling_mode(config.es_sampling_mode)
    if config.rl_mode == "policy_grad":
        if config.rl_fixed_tokenizer:
            raise ValueError("rl_mode='policy_grad' samples the INT's tokenizers; it excludes rl_fixed_tokenizer")
        if not (config.int_temperature > 0 or config.tok_temperature > 0):
            raise ValueError("rl_mode='policy_grad' needs a sampled half: int_temperature and/or tok_temperature > 0")
        if mode.kind == "none" and config.lr != 0:
            raise ValueError("under es_sampling_mode='none' the embedding stays at the reference: set lr=0")
    else:
        if config.int_temperature or config.tok_temperature:
            raise ValueError("int_temperature / tok_temperature need rl_mode='policy_grad'")
        if (mode.kind == "none") != bool(config.rl_fixed_tokenizer):
            raise ValueError("es_sampling_mode='none' goes with rl_fixed_tokenizer, 'nes:<r>' without it")
    if config.rl_fixed_tokenizer and config.hypernet.int_embedding_kind != "none":
        raise ValueError("rl_fixed_tokenizer requires hypernet.int_embedding_kind='none'")
    for raw in (config.nes_lr_schedule, config.es_spread_schedule):
        parse_es_schedule(raw)
    if not 0.0 <= config.es_spread_min_distance <= 1.0:
        raise ValueError("es_spread_min_distance must be in [0, 1]")
    validate_losses(config)
    if set(config.losses) - {"lm", "alm"}:
        raise ValueError(f"train_rl supports the 'lm' and 'alm' losses, got {config.losses}")
    if config.alm_enabled:
        # The teacher is the LLM with its LoRA deltas zeroed.
        if config.llm_lora_rank == 0:
            raise ValueError("ALM in train_rl needs LoRA (the teacher is the frozen body)")
    if config.llm_lora_rank < 0:
        raise ValueError(f"llm_lora_rank must be >= 0, got {config.llm_lora_rank}")
    validate_fim(config)
    validate_compile_grid(config)
    return mode
