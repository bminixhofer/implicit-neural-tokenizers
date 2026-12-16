"""Small-state GRU: full-sequence vs cached step-by-step parity, and the
Cache/CacheLayout packing at the reduced width."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torchax

from int.config import ModelConfig
from int.layers import Cache, CacheLayout
from int.model import GRUMixer


def make_mixer(state_size, hidden_size=32, seed=0):
    cfg = ModelConfig()
    cfg.hidden_size = hidden_size
    cfg.mixer_state_size = state_size
    torch.manual_seed(seed)
    mixer = GRUMixer(cfg)
    return cfg, mixer


@pytest.mark.parametrize("state_size", [-1, 8])
def test_cached_steps_match_full_sequence(state_size):
    cfg, mixer = make_mixer(state_size)
    B, C, S, H = 2, 3, 5, cfg.hidden_size
    D = mixer.state_size
    x_host = torch.randn(B, C, S, H)
    weights_host = {k: v.detach().numpy() for k, v in mixer.state_dict().items()}

    with torchax.default_env() as env:
        weights = {k: env.j2t_iso(jnp.asarray(v)) for k, v in weights_host.items()}
        x = env.j2t_iso(jnp.asarray(x_host.numpy()))

        full_out, full_h = torch.func.functional_call(mixer, weights, args=(x,))
        assert full_h is None

        h = env.j2t_iso(jnp.zeros((B, C, D), dtype=jnp.float32))
        step_outs = []
        for t in range(S):
            step_out, h = torch.func.functional_call(
                mixer, weights, args=(x[:, :, t : t + 1],), kwargs={"past_state": h}
            )
            assert h.shape == (B, C, D)
            step_outs.append(step_out.jax())
        stepped = jnp.concatenate(step_outs, axis=2)

        np.testing.assert_allclose(
            np.asarray(full_out.jax()), np.asarray(stepped), rtol=1e-5, atol=1e-5
        )


def test_state_size_shapes():
    cfg, mixer = make_mixer(8, hidden_size=32)
    assert mixer.i_proj.weight.shape == (24, 32)
    assert mixer.h_proj.weight.shape == (24, 8)
    assert mixer.o_proj.weight.shape == (32, 8)


def test_cache_layout_widths():
    layout = CacheLayout(num_past_bytes=0, num_layers=1, state_width=32)
    assert layout.mixer_state_size == 16
    layout = CacheLayout(num_past_bytes=0, num_layers=1, state_width=8)
    assert layout.mixer_state_size == 4
    assert layout.packed_dim % 128 == 0


def test_cache_roundtrip_small_state():
    layout = CacheLayout(num_past_bytes=6, num_layers=2, state_width=8)
    N = 4
    rng = np.random.default_rng(0)
    states = [rng.normal(size=(N, 8)).astype(np.float32) for _ in range(2)]

    with torchax.default_env() as env:
        cache = Cache(env.j2t_iso(jnp.zeros((N, layout.packed_dim), dtype=jnp.uint32)), layout)
        for i in range(2):
            cache.set_mixer_state(i, env.j2t_iso(jnp.asarray(states[i])))
        for i in range(2):
            got = np.asarray(cache.get_mixer_state(i).jax())
            expected = np.asarray(jnp.asarray(states[i]).astype(jnp.bfloat16), dtype=np.float32)
            np.testing.assert_allclose(got, expected)
