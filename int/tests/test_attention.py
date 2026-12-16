import numpy as np
import pytest
import torch

from int.attention import (
    _TRANSFORMERS_SDPA_MASK_MARKER,
    force_transformers_sdpa_mask_materialization,
    torchax_scaled_dot_product_attention,
    torchax_splash_scaled_dot_product_attention,
)
from int.utils import LARGE_NEGATIVE


def _has_tpu() -> bool:
    try:
        import jax

        return any(d.platform == "tpu" for d in jax.devices())
    except Exception:
        return False


requires_tpu = pytest.mark.skipif(not _has_tpu(), reason="requires a TPU backend")


def test_attention_override_matches_sdpa_without_mask():
    gen = torch.Generator().manual_seed(0)
    query = torch.randn(2, 3, 4, 5, generator=gen)
    key = torch.randn(2, 3, 4, 5, generator=gen)
    value = torch.randn(2, 3, 4, 6, generator=gen)

    actual = torchax_scaled_dot_product_attention(query, key, value)
    expected = torch.nn.functional.scaled_dot_product_attention(query, key, value)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_attention_override_clamps_extreme_additive_masks():
    gen = torch.Generator().manual_seed(1)
    query = torch.randn(1, 2, 3, 4, generator=gen)
    key = torch.randn(1, 2, 3, 4, generator=gen)
    value = torch.randn(1, 2, 3, 4, generator=gen)
    mask = torch.zeros(1, 1, 3, 3)
    mask[:, :, 1, :] = torch.finfo(torch.float32).min

    actual = torchax_scaled_dot_product_attention(query, key, value, attn_mask=mask)
    expected = torchax_scaled_dot_product_attention(
        query, key, value, attn_mask=mask.clamp(min=LARGE_NEGATIVE)
    )

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_attention_override_handles_fully_false_bool_rows():
    gen = torch.Generator().manual_seed(2)
    query = torch.randn(1, 1, 2, 4, generator=gen)
    key = torch.randn(1, 1, 2, 4, generator=gen)
    value = torch.randn(1, 1, 2, 4, generator=gen)
    mask = torch.tensor([[[[True, False], [False, False]]]])

    actual = torchax_scaled_dot_product_attention(query, key, value, attn_mask=mask)

    assert torch.isfinite(actual).all()


def _causal_padding_inputs(env, B=2, N=16, S=256, H=128, pad=30):
    """Random q/k/v + a causal additive mask with `pad` right-padded keys on the
    last batch element. Returns torchax (XLA) tensors and a [B, S] valid mask."""
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(B, N, S, H, generator=gen)
    k = torch.randn(B, N, S, H, generator=gen)
    v = torch.randn(B, N, S, H, generator=gen)
    causal = torch.triu(torch.ones(S, S), diagonal=1).bool()
    mask = torch.zeros(B, 1, S, S).masked_fill(causal[None, None], LARGE_NEGATIVE)
    valid = torch.ones(B, S, dtype=torch.bool)
    if pad:
        mask[B - 1, :, :, S - pad :] = LARGE_NEGATIVE
        valid[B - 1, S - pad :] = False
    q, k, v, mask = (env.to_xla(t) for t in (q, k, v, mask))
    return q, k, v, mask, valid


@requires_tpu
def test_splash_backend_matches_naive_on_valid_positions():
    import torchax

    with torchax.default_env() as env:
        q, k, v, mask, valid = _causal_padding_inputs(env)
        ref = torchax_scaled_dot_product_attention(q, k, v, attn_mask=mask).cpu().float()
        out = (
            torchax_splash_scaled_dot_product_attention(q, k, v, attn_mask=mask)
            .cpu()
            .float()
        )
        # Splash matches naive at every valid query; padded query rows are
        # don't-care (loss-masked downstream), so compare only valid positions.
        keep = valid[:, None, :, None]  # [B, 1, S, 1]
        diff = ((out - ref).abs() * keep).max().item()
        assert diff < 0.1, f"splash diverged on valid positions: {diff}"


@pytest.mark.skipif(
    not _has_tpu() or len(__import__("jax").devices()) < 2,
    reason="requires >=2 TPU devices",
)
def test_splash_backend_runs_under_sharded_mesh():
    """Splash is a Mosaic kernel and must run inside a shard_map when the LLM
    activations are sharded (else: 'Mosaic kernels cannot be automatically
    partitioned'). Passing the mesh wraps it; batch on (data, fsdp)."""
    import jax
    import jax.numpy as jnp
    import torchax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from torchax.interop import jax_jit, jax_view

    from int.sharding import make_mesh

    mesh = make_mesh(tp_size=1, data_size=len(jax.devices()))
    with torchax.default_env() as env, jax.set_mesh(mesh):
        q, k, v, mask, valid = _causal_padding_inputs(env, B=len(jax.devices()) * 2)
        shard = NamedSharding(mesh, P(("data", "fsdp"), None, None, None))
        q, k, v = (jax_view(t) for t in (q, k, v))
        q, k, v = (env.j2t_iso(jax.device_put(t, shard)) for t in (q, k, v))
        mask = env.j2t_iso(jax.device_put(jax_view(mask), shard))

        ref = jax_jit(
            lambda q, k, v, m: torchax_scaled_dot_product_attention(q, k, v, attn_mask=m)
        )(q, k, v, mask)
        out = jax_jit(
            lambda q, k, v, m: torchax_splash_scaled_dot_product_attention(
                q, k, v, attn_mask=m, mesh=mesh
            )
        )(q, k, v, mask)

        ref_t = torch.as_tensor(np.asarray(jax_view(ref).astype(jnp.float32)))
        out_t = torch.as_tensor(np.asarray(jax_view(out).astype(jnp.float32)))
        keep = valid[:, None, :, None]
        diff = ((out_t - ref_t).abs() * keep).max().item()
        assert diff < 0.1, f"sharded splash diverged on valid positions: {diff}"


def test_transformers_sdpa_mask_wrapper_disables_causal_skip(monkeypatch):
    import transformers.masking_utils as masking_utils

    seen = []

    def fake_sdpa_mask(*args, **kwargs):
        seen.append(kwargs.get("allow_is_causal_skip"))
        return "mask"

    monkeypatch.setitem(
        masking_utils.ALL_MASK_ATTENTION_FUNCTIONS, "sdpa", fake_sdpa_mask
    )

    force_transformers_sdpa_mask_materialization()
    wrapped = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]

    assert getattr(wrapped, _TRANSFORMERS_SDPA_MASK_MARKER)
    assert wrapped(allow_is_causal_skip=True) == "mask"
    assert seen == [False]
