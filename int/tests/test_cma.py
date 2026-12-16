"""Contract tests for zett/cma.py."""

import numpy as np
import pytest

from zett.cma import CMAState, NESState, expm_sym, radius_to_sigma


def sphere(x):
    """Maximization: the optimum is 0."""
    return -np.sum(x**2, axis=-1)


def ellipsoid(x, steep=1.0, flat=1e-4):
    """Ill-conditioned: coord 0 steep, the rest flat."""
    coeff = np.concatenate([[steep], np.full(x.shape[-1] - 1, flat)])
    return -np.sum(coeff * x**2, axis=-1)


def run(f, dim, lam, gens, *, sigma0=0.5, seed=0, **kw):
    rng = np.random.RandomState(seed)
    state = CMAState(np.ones(dim), sigma0, lam, **kw)
    for _ in range(gens):
        y, z = state.sample(lam, rng)
        state.tell(y, f(z) - f(state.mean))
    return state


def test_converges_on_the_sphere():
    state = run(sphere, 10, 12, 400)
    assert np.linalg.norm(state.mean) < 1e-8
    assert state.sigma < 1e-8


def test_learns_the_inverse_hessian_on_an_ellipsoid():
    state = run(ellipsoid, 10, 16, 800)
    var = np.diag(state.C)
    assert ellipsoid(state.mean) > -1e-30
    assert var[0] < var[1:].min() / 100


def test_sigma_floor_holds_under_pure_noise():
    rng = np.random.RandomState(0)
    state = CMAState(np.ones(8), 0.5, 12, sigma_min=0.1)
    for _ in range(500):
        y, _ = state.sample(12, rng)
        state.tell(y, rng.standard_normal(12))
    assert state.sigma >= 0.1


def test_ties_fraction_flags_a_signal_free_generation():
    rng = np.random.RandomState(0)
    state = CMAState(np.zeros(6), 0.5, 12)
    y, _ = state.sample(12, rng)
    state.tell(y, np.arange(12, dtype=float))
    assert state.ties_fraction == pytest.approx(0.0)
    state.tell(y, np.zeros(12))
    assert state.ties_fraction == pytest.approx(11 / 12)
    state.tell(y, np.repeat(np.arange(6, dtype=float), 2))
    assert state.ties_fraction == pytest.approx(0.5)


def test_degenerate_covariance_resets_to_identity():
    state = CMAState(np.zeros(6), 0.5, 10)
    state.C = np.full((6, 6), np.nan)
    state.refresh_eigen()
    np.testing.assert_allclose(state.C, np.eye(6))
    np.testing.assert_allclose(state.d, np.ones(6))


def test_active_weight_normalization():
    # Positives sum to 1; the negative mass is capped by Hansen's alpha^- guards.
    state = CMAState(np.zeros(6), 0.5, 12)
    pos, neg = state.weights[: state.mu_parents], state.weights[state.mu_parents:]
    assert pos.sum() == pytest.approx(1.0)
    assert (neg < 0).any()
    alpha = min(
        1 + state.c_1 / state.c_mu,
        (1 - state.c_1 - state.c_mu) / (state.dim * state.c_mu),
    )
    assert -neg.sum() <= alpha + 1e-9
    decay = 1 - state.c_1 - state.c_mu * state.weights.sum()
    assert 0.9 < decay < 1.1


@pytest.mark.parametrize("bad", [{"lam": 3}, {"sigma0": 0.0}])
def test_invalid_construction_raises(bad):
    kwargs = {"lam": 8, "sigma0": 0.5, **bad}
    with pytest.raises(ValueError):
        CMAState(np.zeros(4), kwargs["sigma0"], kwargs["lam"])


@pytest.mark.parametrize("dim", [1, 8, 64])
def test_radius_units_mean_the_same_distance_in_every_dimension(dim):
    state = NESState(np.zeros(dim), radius_to_sigma(3.0, dim), 16)
    s, z = state.sample(20000, np.random.RandomState(0))
    assert np.linalg.norm(z, axis=1).mean() == pytest.approx(3.0, rel=0.02)


def run_nes(f, dim, lam, gens, *, sigma0=0.5, seed=0, **kw):
    rng = np.random.RandomState(seed)
    state = NESState(np.ones(dim), sigma0, lam, **kw)
    for _ in range(gens):
        s, z = state.sample(lam, rng)
        state.tell(s, f(z) - f(state.mean))
    return state


def test_nes_converges_on_the_sphere():
    state = run_nes(sphere, 10, 16, 1500, lr_mean=0.5, lr_sigma=0.1, lr_b=0.1)
    assert np.linalg.norm(state.mean) < 1e-3
    assert state.sigma < 1e-3


def test_nes_learns_the_inverse_hessian_on_an_ellipsoid():
    state = run_nes(ellipsoid, 10, 16, 3000, lr_mean=0.5, lr_sigma=0.05, lr_b=0.05)
    var = np.diag(state.B @ state.B.T)
    assert ellipsoid(state.mean) > ellipsoid(np.ones(10))
    assert var[0] < var[1:].min() / 10
    assert state.metrics()["axis_ratio"] > 3


def test_nes_shape_factor_keeps_unit_determinant():
    state = run_nes(ellipsoid, 6, 16, 200, lr_mean=0.3, lr_sigma=0.1, lr_b=0.3)
    assert np.linalg.det(state.B) == pytest.approx(1.0, rel=1e-8)


def test_nes_advantage_weights_are_zero_on_a_signal_free_generation():
    rng = np.random.RandomState(0)
    nes = NESState(np.ones(5), 0.4, 16)
    s, _ = nes.sample(16, rng)
    before_mean, before_B, before_sigma = nes.mean.copy(), nes.B.copy(), nes.sigma
    nes.tell(s, np.full(16, 2.5))
    assert nes.ties_fraction == pytest.approx(1.0 - 1 / 16)
    assert np.allclose(nes.mean, before_mean)
    assert np.allclose(nes.B, before_B)
    assert nes.sigma == pytest.approx(before_sigma)


def test_nes_sigma_bounds_pin_the_step_but_not_the_shape():
    state = run_nes(ellipsoid, 8, 16, 300, sigma0=0.3, sigma_min=0.3,
                    sigma_max=0.3, lr_mean=0.2, lr_sigma=0.2, lr_b=0.2)
    assert state.sigma == pytest.approx(0.3)
    assert state.metrics()["axis_ratio"] > 1.5


def test_nes_init_cov_is_trace_normalised():
    cov0 = np.diag([4.0, 1.0, 1.0, 2.0])
    state = NESState(np.zeros(4), 0.5, 16, cov0=cov0)
    np.testing.assert_allclose(state.B @ state.B.T, cov0 * 4 / np.trace(cov0), atol=1e-12)


def test_nes_floor_spread_moves_toward_the_target_within_bounds():
    state = NESState(np.zeros(4), 0.5, 16)
    state.floor_spread(0.01, 0.1, 0.025, 10.0)
    assert state.spread == pytest.approx(np.exp(0.025))
    for _ in range(1000):
        state.floor_spread(0.01, 0.1, 0.025, 10.0)
    assert state.spread == 10.0
    for _ in range(1000):
        state.floor_spread(1.0, 0.1, 0.025, 10.0)
    assert state.spread == 1.0
    assert state.snapshot().sigma == pytest.approx(state.sigma)


def test_nes_state_round_trip_reproduces_the_next_generation():
    a = run_nes(ellipsoid, 6, 16, 50, lr_mean=0.3, lr_sigma=0.1, lr_b=0.1)
    a.spread = 1.5
    b = NESState(np.zeros(6), 0.5, 16, lr_mean=0.3, lr_sigma=0.1, lr_b=0.1)
    b.load_state_dict(a.state_dict())
    s = np.random.RandomState(7).standard_normal((16, 6))
    fit = np.random.RandomState(8).standard_normal(16)
    a.tell(s, fit)
    b.tell(s, fit)
    assert np.allclose(a.mean, b.mean, atol=1e-6)
    assert np.allclose(a.B, b.B, atol=1e-6)
    assert a.sigma == pytest.approx(b.sigma, rel=1e-6)
    assert a.spread == pytest.approx(b.spread)
    assert a.generation == b.generation


def test_nes_snapshot_is_frozen_against_later_updates():
    state = NESState(np.zeros(5), 0.4, 16, lr_mean=0.5, lr_sigma=0.2, lr_b=0.2)
    snap = state.snapshot()
    s0, z0 = snap.sample(16, np.random.RandomState(1))
    state.tell(*(lambda a: (a[0], sphere(a[1])))(snap.sample(16, np.random.RandomState(2))))
    s1, z1 = snap.sample(16, np.random.RandomState(1))
    assert np.allclose(z0, z1)
    assert snap.generation == 0 and state.generation == 1


def test_nes_snapshot_anti_mirrors_through_the_centre():
    state = NESState(np.arange(5.0), 0.4, 16)
    snap = state.snapshot()
    s, z = snap.sample(8, np.random.RandomState(0))
    assert np.allclose(0.5 * (z + snap.anti(s)), state.mean[None, :])


@pytest.mark.parametrize("bad", [
    dict(lam=3), dict(sigma0=0.0), dict(sigma0=-1.0), dict(sigma_min=1.0, sigma_max=0.5),
])
def test_nes_invalid_construction_raises(bad):
    kw = dict(mean=np.zeros(4), sigma0=0.5, lam=16)
    kw.update(bad)
    with pytest.raises(ValueError):
        NESState(kw.pop("mean"), kw.pop("sigma0"), kw.pop("lam"), **kw)


def test_nes_tell_rejects_the_wrong_population_or_width():
    state = NESState(np.zeros(4), 0.5, 16)
    with pytest.raises(ValueError, match="population"):
        state.tell(np.zeros((17, 4)), np.zeros(17))
    with pytest.raises(ValueError, match=r"s must be"):
        state.tell(np.zeros((16, 3)), np.zeros(16))


def test_expm_sym_matches_the_power_series():
    rng = np.random.RandomState(0)
    m = rng.standard_normal((4, 4)) * 0.3
    m = m + m.T
    series, term = np.eye(4), np.eye(4)
    for k in range(1, 30):
        term = term @ m / k
        series = series + term
    np.testing.assert_allclose(expm_sym(m), series, atol=1e-12)
