import dataclasses
import sys
from dataclasses import dataclass, field
from typing import Literal, get_args, get_origin, get_type_hints

import tyro
import yaml
from etils import epath


@dataclass
class ModelConfig:
    """Trunk architecture: a GRU in projected space + SwiGLU MLP + per-layer
    embeddings (tokenizer, position, byte) per layer, learned positions."""

    hidden_size: int = 256
    num_tokenizers: int = -1  # filled in from the data
    num_normalizers: int = -1  # filled in from the data
    num_layers: int = 1
    maxlen: int = 128
    ffn_dim: int = 1024
    logit_bias: float = -10.0
    mixer_state_size: int = -1  # GRU state width (-1 = hidden_size)
    tok_emb_size: int = -1  # -1 = hidden_size


@dataclass
class VocabConfig(ModelConfig):
    maxlen: int = 128  # trie depth / position table size


# The trunk is shared: these are owned by `vocab` and copied onto `tok_function`.
SHARED_ARCH_FIELDS = (
    "hidden_size", "num_layers", "ffn_dim", "logit_bias", "mixer_state_size",
    "tok_emb_size",
)

# Architecture switches older checkpoints record; the code hard-wires these values.
HARDWIRED_ARCH = {
    "mixer_type": "gru", "position_embeddings": "learned",
    "ple_kind": "tokenizer,position,byte", "ple_position": "after_mlp",
    "mixer_add_gate": True, "parallel_layers": False, "mixer_layernorm": False,
    "head_dim": -1,
}


def config_from_metadata(metadata: dict) -> "Config":
    """Rebuild a Config from checkpoint custom_metadata, dropping removed keys."""
    def known(cls, d):
        names = {f.name for f in dataclasses.fields(cls)}
        return {k: v for k, v in d.items() if k in names}

    for sub in ("vocab", "tok_function"):
        for k, v in HARDWIRED_ARCH.items():
            if metadata[sub].get(k, v) != v:
                raise ValueError(f"checkpoint has {sub}.{k}={metadata[sub][k]!r}; "
                                 f"only {v!r} is supported")
    cfg = known(Config, metadata)
    cfg["vocab"] = VocabConfig(**known(VocabConfig, metadata["vocab"]))
    cfg["tok_function"] = TokFunctionConfig(**known(TokFunctionConfig, metadata["tok_function"]))
    return Config(**cfg)


@dataclass
class TokFunctionConfig(ModelConfig):
    """Tok function: the vocab trunk plus a score readout and the CRF sizes."""

    maxlen: int = 512  # CRF chain length / text byte cap
    boundary_conv_kernel: int = 128  # max token length in bytes (CRF band width)
    ctx_dim: int = 0  # aggregate-context width: psi = s + u . C(start)
    # Device-CRF edge capacity per text byte; overflow truncates (capacity/crf_edges/dropped).
    max_edges_per_byte: float = 3.0


@dataclass
class Config:
    vocab: VocabConfig = field(default_factory=VocabConfig)
    tok_function: TokFunctionConfig = field(default_factory=TokFunctionConfig)

    num_vocab_chunks: int = 8192  # vocab batch size (trie-path rows)
    queue_size: int = 2
    vocab_num_workers: int = 1
    vocab_data_dir: str = ""  # vocab store from scripts/prepare_vocab_zarr.py
    tokfun_data_dir: str = ""  # comma-separated tokfun stores from scripts/prepare_tokfun_zarr.py
    tokenizers_dataset: str = "benjamin/tokenizers_top1000_dedup_v2"

    lr: float = 1e-3  # peak LR (linear warmup, linear decay to 0)
    num_steps: int = 10000
    warmup_steps: int = 1000
    weight_decay: float = 0.0  # trunk matrices only
    max_grad_norm: float = 0.0  # 0 = no clipping
    seed: int = 42
    compute_dtype: str = "float32"  # "float32", "bfloat16" or "float16"; master weights stay fp32
    data_size: int = 1  # data-parallel degree; fsdp = num_devices // data_size

    vocab_loss_weight: float = 1.0
    psi_l2_weight: float = 1e-3  # L2 on the CRF potentials (pins the flat c*len gauge)

    log_interval: int = 10
    sync_interval: int = 500
    name: str = "unnamed"

    checkpoint_dir: str = "checkpoints"
    checkpoint_interval: int = 1000
    eval_interval: int = 10000  # vocab reconstruction eval every N steps (0 = off)
    resume_from: str = ""

    def __post_init__(self):
        for f in SHARED_ARCH_FIELDS:
            setattr(self.tok_function, f, getattr(self.vocab, f))


def _merge_dicts(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _from_dict(cls, raw: dict):
    # get_type_hints resolves string annotations (`from __future__ import annotations`)
    hints = get_type_hints(cls)
    field_names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - field_names
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in raw.items():
        ftype = hints[name]
        if dataclasses.is_dataclass(ftype) and isinstance(value, dict):
            value = _from_dict(ftype, value)
        elif get_origin(ftype) is tuple and isinstance(value, list):
            value = tuple(value)
        elif ftype is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if ftype in (int, float, str, bool) and not isinstance(value, ftype):
            # PyYAML parses dotless scientific notation ("1e-3") as a string
            raise ValueError(f"{cls.__name__}.{name} expects {ftype.__name__}, got {value!r}")
        if get_origin(ftype) is Literal and value not in get_args(ftype):
            # e.g. PyYAML parses bare `on`/`off` as booleans, not the strings
            raise ValueError(
                f"{cls.__name__}.{name} expects one of {get_args(ftype)}, got {value!r}"
            )
        kwargs[name] = value
    return cls(**kwargs)


def parse_config(cls):
    """Layer repeatable `--config path.yaml` files (later wins) as the tyro
    default, then apply the remaining CLI flags."""
    args = sys.argv[1:]
    rest, config_paths = [], []
    i = 0
    while i < len(args):
        if args[i] == "--config":
            if i + 1 >= len(args):
                raise ValueError("--config requires a path argument")
            config_paths.append(args[i + 1])
            i += 2
        elif args[i].startswith("--config="):
            config_paths.append(args[i].split("=", 1)[1])
            i += 1
        else:
            rest.append(args[i])
            i += 1

    merged = {}
    for path in config_paths:
        with open(path) as f:
            raw = yaml.safe_load(f)
        if raw is None:
            continue
        if not isinstance(raw, dict):
            raise ValueError(f"Config file must be a mapping at top level: {path}")
        merged = _merge_dicts(merged, raw)

    return tyro.cli(cls, args=rest, default=_from_dict(cls, merged))


def load_config() -> Config:
    return parse_config(Config)


def _yamlable(value):
    if isinstance(value, dict):
        return {k: _yamlable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yamlable(v) for v in value]
    return value


def dump_config(config, path) -> None:
    """Write the resolved config as YAML, loadable again via --config."""
    text = yaml.safe_dump(_yamlable(dataclasses.asdict(config)), sort_keys=False)
    epath.Path(path).write_text(text)


def checkpoint_path(path) -> epath.Path:
    """Checkpoint location, local or remote (`gs://...`; never resolve()d)."""
    path = str(path)
    return epath.Path(path) if "://" in path else epath.Path(path).resolve()
