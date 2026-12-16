"""Torch SDPA backends for the HF LLMs under torchax (dense or TPU splash),
plus the island attention layout."""
from __future__ import annotations

import contextlib
import functools
import math

from int.utils import LARGE_NEGATIVE

_TRANSFORMERS_SDPA_MASK_MARKER = "_pzett_force_no_causal_skip"


def force_transformers_sdpa_mask_materialization() -> None:
    """Make HF always materialize the SDPA mask: its all-valid shortcut calls
    ``padding_mask.all()`` in Python control flow, which does not trace under jit."""
    try:
        import transformers.masking_utils as masking_utils
    except ImportError:
        return

    mask_interface = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS
    current = mask_interface["sdpa"]
    if getattr(current, _TRANSFORMERS_SDPA_MASK_MARKER, False):
        return

    def sdpa_mask_no_causal_skip(*args, **kwargs):
        kwargs["allow_is_causal_skip"] = False
        return current(*args, **kwargs)

    sdpa_mask_no_causal_skip.__name__ = f"{current.__name__}_no_causal_skip"
    sdpa_mask_no_causal_skip.__doc__ = current.__doc__
    setattr(sdpa_mask_no_causal_skip, _TRANSFORMERS_SDPA_MASK_MARKER, True)

    mask_interface["sdpa"] = sdpa_mask_no_causal_skip


# (start, tokens) of the island layout the SDPA backends currently mask for.
_ISLANDS = [None]


@contextlib.contextmanager
def island_attention(start: int, tokens: int):
    """Mask every SDPA call inside the block for an island layout: positions
    ``>= start`` are islands of ``tokens`` positions that attend to everything
    before ``start`` and to their own island only. Read at trace time, so it
    must wrap the LLM forward call. ``start`` must be a multiple of ``tokens``."""
    if start % tokens:
        raise ValueError(f"island start {start} is not a multiple of {tokens}")
    prev = _ISLANDS[0]
    _ISLANDS[0] = (start, tokens)
    try:
        yield
    finally:
        _ISLANDS[0] = prev


def island_mask_function(start: int, tokens: int):
    """``(q_ids, kv_ids) -> allowed`` for an island layout, causal included.
    Works on numpy, jax and torch index arrays (the splash kernel calls it)."""

    def allowed(q_ids, kv_ids):
        return (q_ids >= kv_ids) & (
            (kv_ids < start) | (q_ids // tokens == kv_ids // tokens)
        )

    return allowed


def _island_mask(L, S, device):
    """Dense [L, S] bool island mask for the active layout, or None."""
    import torch

    if _ISLANDS[0] is None:
        return None
    q = torch.arange(L, device=device)[:, None]
    kv = torch.arange(S, device=device)[None, :]
    return island_mask_function(*_ISLANDS[0])(q, kv)


def torchax_scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    """Dense torch SDPA with finite masking (dtype-min masks are NaN-prone under torchax)."""
    import torch

    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)

    if is_causal:
        if attn_mask is not None:
            raise AssertionError("attn_mask must be None when is_causal=True")
        causal_mask = torch.ones(L, S, dtype=torch.bool, device=query.device).tril()
        attn_bias = attn_bias.masked_fill(causal_mask.logical_not(), LARGE_NEGATIVE)

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_bias = attn_bias.masked_fill(attn_mask.logical_not(), LARGE_NEGATIVE)
        else:
            attn_bias = attn_bias + attn_mask.to(query.dtype).clamp(min=LARGE_NEGATIVE)

    islands = _island_mask(L, S, query.device)
    if islands is not None:
        attn_bias = attn_bias.masked_fill(islands.logical_not(), LARGE_NEGATIVE)

    if enable_gqa:
        key = key.repeat_interleave(query.size(-3) // key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3) // value.size(-3), -3)

    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight = attn_weight + attn_bias
    attn_weight = torch.softmax(attn_weight.float(), dim=-1)
    if dropout_p > 0:
        attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return (attn_weight @ value.float()).to(query.dtype)


def torchax_splash_scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
    mesh=None,
):
    """Torch SDPA backed by the TPU Pallas splash kernel (causal; sequence
    length a multiple of 128). Padding is recovered from the dense mask
    diagonal and applied as segment ids. With ``mesh`` the kernel runs in a
    shard_map (Pallas kernels cannot be auto-partitioned): batch on (data,
    fsdp), heads on tp. Inside ``island_attention`` the static mask is the
    island mask."""
    import torch
    from torchax.interop import call_jax

    del is_causal  # splash always applies a causal mask (see docstring)
    if dropout_p != 0.0:
        raise NotImplementedError("dropout is not supported by the splash SDPA backend")

    if enable_gqa:
        key = key.repeat_interleave(query.size(-3) // key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3) // value.size(-3), -3)

    # A valid token attends its own key, a padded one does not. [B, T] bool.
    valid = None
    if attn_mask is not None:
        mask = attn_mask[:, 0]  # [B, T, S]
        if mask.dtype != torch.bool:
            mask = mask > (LARGE_NEGATIVE / 2)
        valid = mask.diagonal(dim1=-2, dim2=-1)

    scale_factor = query.size(-1) ** -0.5 if scale is None else scale
    # Non-tensor args are bound here; call_jax would mangle the Mesh.
    splash_fn = functools.partial(
        _splash_attention,
        scale_factor=float(scale_factor),
        mesh=mesh,
        islands=_ISLANDS[0],
    )
    out = call_jax(splash_fn, query, key, value, valid)
    return out.to(query.dtype)


def _splash_block_sizes(seq_len, head_dim=128, cap=1024):
    """Largest power-of-two block <= cap dividing seq_len, with the fused
    backward. Large blocks are much faster than the default; non-power-of-two
    multiples of 128 can halt the TPU core. head_dim > 128 halves the cap (VMEM)."""
    from jax.experimental.pallas.ops.tpu import splash_attention as sa

    if head_dim > 128:
        cap = min(cap, 512)
    blk = cap
    while blk > 128 and (blk > seq_len or seq_len % blk != 0):
        blk //= 2
    return sa.BlockSizes(
        block_q=blk,
        block_kv=blk,
        block_kv_compute=blk,
        block_q_dkv=blk,
        block_kv_dkv=blk,
        block_kv_dkv_compute=blk,
        use_fused_bwd_kernel=True,
    )


@functools.cache
def _island_mask_class():
    """Splash mask for an island layout, computed in-kernel like ``CausalMask``.
    Built once: splash caches its mask preprocessing on mask equality."""
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask

    class IslandMask(splash_attention_mask._ComputableMask):
        def __init__(self, shape, start, tokens):
            self.start, self.tokens = start, tokens
            super().__init__(
                shape=shape, mask_function=island_mask_function(start, tokens)
            )

        def _key(self):
            return (self.shape, self.start, self.tokens)

        def __eq__(self, other):
            if not isinstance(other, type(self)):
                return NotImplemented
            return self._key() == other._key()

        def __hash__(self):
            return hash((type(self), self._key()))

    return IslandMask


def _splash_kernel(seq_len, num_heads, head_dim=128, islands=None):
    """Causal splash kernel; ``islands`` = (start, tokens) swaps in the island mask."""
    from jax.experimental.pallas.ops.tpu import splash_attention as sa

    shape = (seq_len, seq_len)
    if islands is not None:
        head_mask = _island_mask_class()(shape, *islands)
    else:
        head_mask = sa.CausalMask(shape)
    mask = sa.MultiHeadMask([head_mask for _ in range(num_heads)])
    return sa.make_splash_mha_single_device(
        mask, block_sizes=_splash_block_sizes(seq_len, head_dim)
    )


def _splash_kernel_core(query, key, value, seg, scale_factor, islands):
    """The splash kernel on one (local) shard of q/k/v: [B, N, S, H]."""
    import jax
    from jax.experimental.pallas.ops.tpu import splash_attention as sa

    num_heads, seq_len, head_dim = query.shape[1], query.shape[2], query.shape[3]
    q = query * scale_factor  # splash takes no scale
    kernel = _splash_kernel(seq_len, num_heads, head_dim, islands)
    if seg is None:
        return jax.vmap(kernel)(q, key, value)

    def per_example(qb, kb, vb, segb):
        return kernel(qb, kb, vb, sa.SegmentIds(q=segb, kv=segb))

    return jax.vmap(per_example)(q, key, value, seg)


def _splash_attention(query, key, value, valid, scale_factor, mesh, islands):
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    seg = None if valid is None else jnp.where(valid, 0, 1).astype(jnp.int32)
    core = functools.partial(_splash_kernel_core, scale_factor=scale_factor, islands=islands)
    if mesh is None:
        return core(query, key, value, seg)

    # Only present operands enter the shard_map (None cannot take an in_spec).
    qkv_spec = P(("data", "fsdp"), "tp", None, None)
    operands = [query, key, value]
    in_specs = [qkv_spec] * 3
    if seg is not None:
        operands.append(seg)
        in_specs.append(P(("data", "fsdp"), None))

    def sharded_core(q, k, v, *rest):
        return core(q, k, v, rest[0] if rest else None)

    sharded = jax.shard_map(
        sharded_core,
        mesh=mesh,
        in_specs=tuple(in_specs),
        out_specs=qkv_spec,
        check_vma=False,
    )
    return sharded(*operands)


_ATTENTION_IMPLEMENTATIONS = {
    "naive": torchax_scaled_dot_product_attention,
    "splash": torchax_splash_scaled_dot_product_attention,
}


def override_torchax_scaled_dot_product_attention(
    env, attention_implementation: str = "naive", mesh=None
) -> None:
    """Route torch SDPA (the HF LLM's attention) to the given backend."""
    import torch

    try:
        sdpa_fn = _ATTENTION_IMPLEMENTATIONS[attention_implementation]
    except KeyError:
        raise ValueError(
            f"unknown attention_implementation {attention_implementation!r}; "
            f"known: {sorted(_ATTENTION_IMPLEMENTATIONS)}"
        )

    if attention_implementation == "splash":
        sdpa_fn = functools.partial(sdpa_fn, mesh=mesh)

    force_transformers_sdpa_mask_materialization()
    env.override_op_definition(
        torch.nn.functional.scaled_dot_product_attention,
        sdpa_fn,
    )
