"""standardize_tokenizer_table: standard marginals, non-drifting re-application
(train.py fuses it into every saved table, so resume re-standardizes), and
invariance to the affine gauge of the raw table."""

from __future__ import annotations

import numpy as np
import torch

from int.model import standardize_tokenizer_table


def _table(k=100, d=64, seed=0):
    """A raw table with a deliberately off-centre, anisotropic row cloud."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(k, d)) * rng.uniform(0.1, 5.0, size=(1, d))
    return torch.from_numpy(w + rng.uniform(-3.0, 3.0, size=(1, d))).float()


def test_marginals_are_standard():
    z = standardize_tokenizer_table(_table())
    assert torch.allclose(z.mean(0), torch.zeros(z.shape[1]), atol=1e-5)
    # Population std (the function divides by the biased variance).
    std = z.pow(2).mean(0).sqrt()
    assert torch.allclose(std, torch.ones(z.shape[1]), atol=1e-5)


def test_reapplying_does_not_drift():
    """Many save/resume cycles must not walk the table away from the fused form."""
    once = standardize_tokenizer_table(_table())
    scale = once.abs().max()

    step = (standardize_tokenizer_table(once) - once).abs().max() / scale
    assert step < 1e-6, step

    cur = once
    for _ in range(500):
        cur = standardize_tokenizer_table(cur)
    # Bounded round-off, NOT 500x the single-step error -- that is the whole
    # reason for clamp_min over `var + eps`.
    assert (cur - once).abs().max() / scale < 1e-6
    assert torch.allclose(cur.pow(2).mean(0).sqrt(), torch.ones(cur.shape[1]), atol=1e-6)


def test_invariant_to_affine_rescaling_of_the_raw_table():
    w = _table()
    scale = torch.rand(1, w.shape[1]) * 4.0 + 0.25
    shift = torch.randn(1, w.shape[1]) * 10.0
    assert torch.allclose(
        standardize_tokenizer_table(w * scale + shift),
        standardize_tokenizer_table(w),
        atol=1e-4,
    )


def test_gauge_carries_no_gradient():
    """The raw table's scale/shift receives exactly zero gradient.

    This is the claim that replaces the wristband: because the standardization
    is invariant along that gauge, nothing pushes the raw table along it, so no
    loss term is needed to hold it and the optimizer has nothing to integrate.
    Analytically zero; what is left is fp32 round-off.
    """
    w = _table().requires_grad_(True)
    proj = torch.from_numpy(np.random.default_rng(1).normal(size=(64, 32))).float()
    (standardize_tokenizer_table(w) @ proj).pow(2).mean().backward()

    g, scale = w.grad, w.grad.abs().max()
    # d/dc of a per-dimension shift w[:, d] + c
    assert g.sum(0).abs().max() / scale < 1e-4
    # d/da of a per-dimension rescale a * (w[:, d] - mean_d)
    centered = w.detach() - w.detach().mean(0, keepdim=True)
    assert (g * centered).sum(0).abs().max() / scale < 1e-4


def test_constant_dimension_does_not_nan():
    w = _table()
    w[:, 3] = 1.5  # zero variance: nothing to standardize, must not divide by 0
    z = standardize_tokenizer_table(w)
    assert torch.isfinite(z).all()
    assert torch.equal(z[:, 3], torch.zeros(w.shape[0]))
