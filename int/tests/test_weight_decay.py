"""Muon's weight decay reaches the trunk matrices and nothing else (heads, norm
gains and embeddings fall to its undecayed Adam branch)."""
import jax
import numpy as np
import optax

LR = 1e-2
WD = 0.1

# (name, shape): trunk matrices, a head, a norm gain, an embedding table.
PARAMS = {
    "layers.0.mlp.w_up.weight": (8, 4),
    "layers.0.linear_out.weight": (4, 4),
    "edge_head.weight": (3, 4),
    "layers.0.norm.weight": (4,),
    "byte_embedding.weight": (16, 4),
}
TRUNK = {"layers.0.mlp.w_up.weight", "layers.0.linear_out.weight"}


def make_params():
    return {k: np.ones(s, np.float32) for k, s in PARAMS.items()}


def trunk_mask(params):
    """Mirror of scripts/train.py's mask: 2-D, non-embedding, non-head."""
    return {k: v.ndim == 2 and "embed" not in k.lower() and "head" not in k.lower()
            for k, v in params.items()}


def build(params, wd):
    mask = trunk_mask(params)
    dim_nums = jax.tree.map(
        lambda v, t: optax.contrib.MuonDimensionNumbers(1, 0) if t else None,
        params, mask)
    return optax.contrib.muon(
        learning_rate=LR, weight_decay=wd, weight_decay_mask=mask,
        muon_weight_dimension_numbers=dim_nums, consistent_rms=0.2, eps=1e-7)


def step_with_zero_grads(wd, n=1):
    """Zero gradients isolate decay: any movement left is weight decay."""
    params = make_params()
    opt = build(params, wd)
    state = opt.init(params)
    for _ in range(n):
        grads = jax.tree.map(np.zeros_like, params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
    return params


def test_decay_reaches_the_trunk_and_only_the_trunk():
    out = step_with_zero_grads(WD)
    for k, v in out.items():
        moved = not np.allclose(v, 1.0, atol=1e-7)
        assert moved == (k in TRUNK), (
            f"{k} {'moved' if moved else 'did not move'}; "
            f"expected {'decay' if k in TRUNK else 'no decay'}")


def test_decay_is_lr_scaled():
    out = step_with_zero_grads(WD)
    for k in TRUNK:
        np.testing.assert_allclose(out[k], 1.0 - LR * WD, rtol=1e-5)


def test_wd_zero_is_inert():
    out = step_with_zero_grads(0.0, n=3)
    for k, v in out.items():
        np.testing.assert_allclose(v, 1.0, atol=1e-7)


def test_muon_head_and_embedding_land_in_the_undecayed_adam_branch():
    params = make_params()
    mask = trunk_mask(params)
    assert not any(mask[k] for k in params if k not in TRUNK)
    out = step_with_zero_grads(WD, n=5)
    for k in params:
        if k not in TRUNK:
            np.testing.assert_allclose(out[k], 1.0, atol=1e-7)
