"""FSDP sharding of the hypernet and the HF LLM (Llama / Qwen3), by parameter name."""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torchax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from torchax.interop import call_jax

from int.sharding import to_global


_TORCH_TO_JAX_DTYPE = {
    torch.float32: jnp.float32,
    torch.float16: jnp.float16,
    torch.bfloat16: jnp.bfloat16,
    torch.int32: jnp.int32,
    torch.int64: jnp.int64,
    torch.bool: jnp.bool_,
}

_LLM = r"model\.layers_host\.scanned\.params\."

# fullmatch regex -> axes; stacked LLM layer weights are [L, out, in].
_SHARDING_MAP: list[tuple[str, tuple]] = [
    # Hypernet tables [rows, dim]: shard the feature axis so gathers stay local.
    (r"embedding\.weight",                     (None, "fsdp")),
    (r"hash_embedding\.weight",                (None, "fsdp")),
    (r"piece_embedding\.weight",               (None, "fsdp")),
    (r"hash_mlp\.0\.(gate|up|down)\.weight",   ()),
    (r"int_gate_proj\.weight",                 ()),
    # LLM: column-parallel q/k/v/gate/up, row-parallel o/down.
    (_LLM + r"self_attn___[qkv]_proj___weight",           (None, "tp", "fsdp")),
    (_LLM + r"self_attn___o_proj___weight",               (None, "fsdp", "tp")),
    (_LLM + r"mlp___(gate|up)_proj___weight",             (None, "tp", "fsdp")),
    (_LLM + r"mlp___down_proj___weight",                  (None, "fsdp", "tp")),
    # LoRA A [L, r, in], B [L, out, r]: in/out follow the base weight.
    (_LLM + r"(self_attn___[qkv]_proj|mlp___(gate|up)_proj)___lora_A", (None, None, "fsdp")),
    (_LLM + r"(self_attn___[qkv]_proj|mlp___(gate|up)_proj)___lora_B", (None, "tp", None)),
    (_LLM + r"(self_attn___o_proj|mlp___down_proj)___lora_A",          (None, None, "tp")),
    (_LLM + r"(self_attn___o_proj|mlp___down_proj)___lora_B",          (None, "fsdp", None)),
    (_LLM + r"(input_layernorm|post_attention_layernorm)___weight",    (None, None)),
    (_LLM + r"self_attn___(q_norm|k_norm)___weight",                   (None, None)),
    (r"model\.norm\.weight",                   ()),
    (r"model\.embed_tokens\.weight",           ("tp", "fsdp")),
    (r"lm_head\.weight",                       ("tp", "fsdp")),
    (_LLM + r".*___bias",                      (None, None)),
    (r".*\.bias",                              ()),
]


def get_partition_spec(name: str) -> P:
    for pattern, axes in _SHARDING_MAP:
        if re.fullmatch(pattern, name):
            return P(*axes)
    raise ValueError(f"No sharding rule found for parameter {name!r}.")


def _to_host_numpy(param: torch.Tensor) -> np.ndarray:
    jax_dtype = _TORCH_TO_JAX_DTYPE.get(param.dtype, jnp.float32)

    if param.dtype == torch.bfloat16:
        param = param.float()

    return np.asarray(param.detach().cpu().numpy(), dtype=jax_dtype)


def make_fsdp_sharded_weights(
    model: torch.nn.Module, mesh: Mesh
) -> dict[str, torch.Tensor]:
    """Convert ``model.state_dict()`` to JAX-backed tensors with FSDP sharding."""
    env = torchax.default_env()
    out: dict[str, torch.Tensor] = {}
    for name, param in model.state_dict().items():
        sharding = NamedSharding(mesh, get_partition_spec(name))
        jax_param = to_global(_to_host_numpy(param), sharding)
        out[name] = env.j2t_iso(jax_param)
    return out


_BATCH_AXIS = ("data", "fsdp")


def shard_fsdp_first_axis(
    arr: np.ndarray | jnp.ndarray, mesh: Mesh
) -> torch.Tensor:
    """Place ``arr`` on device with the first axis sharded across ``(data, fsdp)``."""
    env = torchax.default_env()
    shape = tuple(arr.shape)
    if not shape:
        pspec = P()
    else:
        pspec = P(_BATCH_AXIS, *([None] * (len(shape) - 1)))
    sharding = NamedSharding(mesh, pspec)
    return env.j2t_iso(to_global(np.asarray(arr), sharding))


def put_replicated(arr: np.ndarray | jnp.ndarray, mesh: Mesh) -> torch.Tensor:
    """Place ``arr`` on device fully replicated (no divisibility requirement)."""
    env = torchax.default_env()
    sharding = NamedSharding(mesh, P())
    return env.j2t_iso(to_global(np.asarray(arr), sharding))


def constrain_fsdp_first_axis(x: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """Pin ``x``'s first axis to ``(data, fsdp)``."""
    if x.ndim == 0:
        return x
    sharding = NamedSharding(mesh, P(_BATCH_AXIS, *([None] * (x.ndim - 1))))
    return call_jax(jax.lax.with_sharding_constraint, x, sharding)


def constrain_replicated(x: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """Pin ``x`` replicated on ``mesh`` (an all-gather of a sharded operand)."""
    return call_jax(jax.lax.with_sharding_constraint, x, NamedSharding(mesh, P()))


def constrain_data_fsdp(
    x: torch.Tensor,
    mesh: Mesh,
    fsdp_axis: int | None = 1,
    k_axes: tuple[str, ...] = ("data",),
) -> torch.Tensor:
    """Pin axis 0 (the per-tokenizer K axis) to ``k_axes`` (IntTPUSampler.k_axes)
    and, when ``k_axes`` leaves ``fsdp`` free, ``fsdp_axis`` to ``fsdp``."""
    if x.ndim == 0:
        return x
    specs = [None] * x.ndim
    specs[0] = k_axes if len(k_axes) > 1 else k_axes[0]
    if "fsdp" not in k_axes and fsdp_axis is not None and x.ndim > fsdp_axis:
        specs[fsdp_axis] = "fsdp"
    sharding = NamedSharding(mesh, P(*specs))
    return call_jax(jax.lax.with_sharding_constraint, x, sharding)
