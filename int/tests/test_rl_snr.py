"""Contract tests for the reward SNR decomposition (zett/rl_snr.py).

The estimator's whole job is to be unbiased under the null: fed data with no
real between-lane differences it must NOT report signal. Everything here is
either that property, the balanced/unbalanced parity, or recovery of a planted
effect.
"""

import math

import numpy as np
import pytest

from zett.rl_snr import paired_deltas, snr_metrics, variance_components

W = {"w_compression": 1.0, "w_lm": 2.0}


def branch(rng, K, B):
    return {
        "text_tpb": rng.uniform(0.2, 0.5, size=(K, B)),
        "text_tpb_valid": np.ones((K, B), dtype=bool),
        "text_bpb": rng.uniform(0.5, 2.0, size=(K, B)),
        "text_bpb_valid": np.ones((K, B), dtype=bool),
    }


def draw(rng, K, B, sigma_sig, sigma_txt):
    """[K, B] deltas with a planted between-lane effect."""
    lane = rng.normal(0.0, sigma_sig, size=(K, 1)) if sigma_sig > 0 else 0.0
    return lane + rng.normal(0.0, sigma_txt, size=(K, B))


def test_delta_components_sum_to_total():
    rng = np.random.default_rng(21)
    K, B = 10, 5
    sampled, reference = branch(rng, K, B), branch(rng, K, B)
    deltas, _, _ = paired_deltas(sampled, reference, **W)
    np.testing.assert_allclose(
        deltas["compression"] + deltas["bpb"], deltas["total"], rtol=1e-12
    )


def test_delta_sign_favours_the_better_tokenizer():
    """Lower tpb/bpb is better, so a sampled branch that beats the reference
    on both must produce a positive delta."""
    one = np.ones((2, 3))
    sampled = {
        "text_tpb": 0.3 * one, "text_tpb_valid": one.astype(bool),
        "text_bpb": 1.0 * one, "text_bpb_valid": one.astype(bool),
    }
    reference = dict(sampled, text_tpb=0.4 * one, text_bpb=1.5 * one)
    deltas, _, _ = paired_deltas(sampled, reference, **W)
    assert (deltas["compression"] > 0).all()
    assert (deltas["bpb"] > 0).all()
    assert (deltas["total"] > 0).all()


def test_valid_mask_is_the_intersection_of_both_branches():
    rng = np.random.default_rng(23)
    K, B = 6, 4
    sampled, reference = branch(rng, K, B), branch(rng, K, B)
    sampled["text_tpb_valid"][0, 0] = False
    reference["text_bpb_valid"][1, 1] = False
    _, valid, _ = paired_deltas(sampled, reference, **W)
    assert not valid[0, 0] and not valid[1, 1]
    assert valid.sum() == K * B - 2


def test_balanced_matches_textbook_formulas():
    rng = np.random.default_rng(0)
    K, B = 6, 5
    d = draw(rng, K, B, 0.0, 1.0)
    got = variance_components(d)

    means = d.mean(axis=1)
    ms_between = B * ((means - means.mean()) ** 2).sum() / (K - 1)
    ms_within = ((d - means[:, None]) ** 2).sum() / (K * (B - 1))

    assert got["ms_between"] == pytest.approx(ms_between)
    assert got["ms_within"] == pytest.approx(ms_within)
    assert got["texts_per_lane"] == pytest.approx(B)  # n0 == B when balanced
    assert got["df_within"] == K * (B - 1)
    assert got["f"] == pytest.approx(ms_between / ms_within)


def test_unbiased_under_the_null():
    """No planted signal -> E[F] is the F-distribution mean, not something larger.

    E[F] = df_within / (df_within - 2). The naive divisors (K and B instead of
    K-1 and B-1) would instead give (K-1)B / (K(B-1)) times that -- at K=32,
    B=8 a phantom SNR of about +0.11, the same size as real effects.
    """
    rng = np.random.default_rng(1)
    K, B, trials = 32, 8, 3000
    fs = [variance_components(draw(rng, K, B, 0.0, 0.02))["f"]
          for _ in range(trials)]
    df_within = K * (B - 1)
    expected = df_within / (df_within - 2)

    assert np.mean(fs) == pytest.approx(expected, abs=0.02)
    # The bias the correct denominators buy back, spelled out.
    naive = (K - 1) * B / (K * (B - 1))
    assert naive == pytest.approx(1.107, abs=1e-3)


def test_null_floor_is_reported():
    rng = np.random.default_rng(2)
    K, B = 32, 8
    got = variance_components(draw(rng, K, B, 0.0, 0.02))
    df_within = K * (B - 1)
    assert got["null_snr_floor"] == pytest.approx(2.0 / (df_within - 2))


def test_recovers_planted_variance_components():
    rng = np.random.default_rng(3)
    K, B, trials = 32, 8, 800
    sigma_sig, sigma_txt = 0.005, 0.020
    sig, txt = [], []
    for _ in range(trials):
        got = variance_components(draw(rng, K, B, sigma_sig, sigma_txt))
        sig.append(got["sigma_signal"] ** 2)
        txt.append(got["sigma_text"] ** 2)
    # Average the VARIANCES (the unbiased quantities), not the square roots.
    assert math.sqrt(np.mean(sig)) == pytest.approx(sigma_sig, rel=0.12)
    assert math.sqrt(np.mean(txt)) == pytest.approx(sigma_txt, rel=0.02)


def test_snr_and_b_noise_are_consistent():
    rng = np.random.default_rng(4)
    got = variance_components(draw(rng, 64, 8, 0.01, 0.02))
    assert got["snr"] > 0
    assert got["reliability"] == pytest.approx(got["snr"] / (1 + got["snr"]))
    assert got["b_noise"] == pytest.approx(got["texts_per_lane"] / got["snr"])
    # b_noise is the batch size at which reliability would hit 0.5.
    assert got["sigma_text"] ** 2 / got["sigma_signal"] ** 2 == pytest.approx(
        got["b_noise"], rel=1e-6
    )


def test_unbalanced_stays_unbiased():
    """Dropping texts at random must not manufacture signal."""
    rng = np.random.default_rng(5)
    K, B, trials = 32, 8, 3000
    fs = []
    dfs = []
    for _ in range(trials):
        d = draw(rng, K, B, 0.0, 0.02)
        valid = rng.random((K, B)) > 0.25
        valid[:, 0] = True  # keep every lane alive
        got = variance_components(d, valid)
        fs.append(got["f"])
        dfs.append(got["df_within"])
    expected = np.mean(dfs) / (np.mean(dfs) - 2)
    assert np.mean(fs) == pytest.approx(expected, abs=0.03)


def test_all_valid_mask_matches_no_mask():
    rng = np.random.default_rng(6)
    d = draw(rng, 8, 6, 0.01, 0.02)
    bare = variance_components(d)
    masked = variance_components(d, np.ones_like(d, dtype=bool))
    assert bare == masked


def test_masked_entries_are_ignored():
    rng = np.random.default_rng(7)
    d = draw(rng, 8, 6, 0.01, 0.02)
    valid = np.ones(d.shape, dtype=bool)
    valid[3, 2] = False
    got = variance_components(d, valid)
    # A masked cell must not matter whatever garbage sits in it.
    poisoned = d.copy()
    poisoned[3, 2] = 1e6
    assert variance_components(poisoned, valid) == got


def test_undefined_cases_return_none():
    rng = np.random.default_rng(8)
    # text_batch_size == 1: nothing to compare within a lane.
    assert variance_components(draw(rng, 32, 1, 0.0, 1.0)) is None
    # A single lane: nothing to compare between lanes.
    assert variance_components(draw(rng, 1, 8, 0.0, 1.0)) is None
    # Every lane masked down to one text.
    d = draw(rng, 8, 4, 0.0, 1.0)
    valid = np.zeros(d.shape, dtype=bool)
    valid[:, 0] = True
    assert variance_components(d, valid) is None


def test_lanes_with_no_valid_text_are_dropped():
    rng = np.random.default_rng(9)
    d = draw(rng, 9, 5, 0.01, 0.02)
    valid = np.ones(d.shape, dtype=bool)
    valid[4] = False
    got = variance_components(d, valid)
    assert got["lanes"] == 8
    assert got["df_within"] == 8 * (5 - 1)


def test_metrics_are_named_and_finite():
    rng = np.random.default_rng(10)
    deltas = {
        "total": draw(rng, 32, 8, 0.01, 0.02),
        "compression": draw(rng, 32, 8, 0.01, 0.01),
        "bpb": draw(rng, 32, 8, 0.002, 0.02),
    }
    valid = np.ones((32, 8), dtype=bool)
    out = snr_metrics(deltas, valid, raw_total=deltas["total"] + 3.0)

    for name in ("total", "compression", "bpb"):
        for key in ("f", "snr", "reliability", "b_noise",
                    "sigma_signal", "sigma_text"):
            assert f"snr/{name}/{key}" in out
    assert out["snr/lanes"] == 32.0
    assert out["snr/texts_per_lane"] == pytest.approx(8.0)
    assert out["snr/valid_fraction"] == 1.0
    assert all(math.isfinite(v) for v in out.values())


def test_metrics_empty_when_undefined():
    valid = np.ones((32, 1), dtype=bool)
    assert snr_metrics({"total": np.zeros((32, 1))}, valid) == {}


def test_pairing_efficiency_reads_the_variance_ratio():
    rng = np.random.default_rng(11)
    K, B = 32, 8
    # A large per-text difficulty term shared by both branches: the pairing
    # removes it, so delta's variance is a small fraction of the raw reward's.
    difficulty = rng.normal(0.0, 1.0, size=(1, B))
    delta = draw(rng, K, B, 0.005, 0.02)
    raw = delta + difficulty
    out = snr_metrics({"total": delta}, np.ones((K, B), dtype=bool), raw_total=raw)
    assert out["snr/pairing_efficiency"] < 0.05


def test_component_without_within_lane_variance_is_dropped():
    """A per-lane-constant term has MSW == 0; log nothing rather than inf."""
    rng = np.random.default_rng(12)
    K, B = 16, 4
    flat = np.repeat(rng.normal(size=(K, 1)), B, axis=1)
    out = snr_metrics(
        {"total": draw(rng, K, B, 0.01, 0.02), "vocab": flat},
        np.ones((K, B), dtype=bool),
    )
    assert "snr/total/f" in out
    assert not any(k.startswith("snr/vocab/") for k in out)


def test_log_form_deltas_are_per_text_log_ratios():
    """rl_reward_form=log: every delta is w * log(reference / sampled), so a
    2x worse draw scores the same whether the reference sits at 0.07 or 4 bpb."""
    rng = np.random.default_rng(24)
    sampled, reference = branch(rng, 5, 3), branch(rng, 5, 3)
    deltas, valid, raw = paired_deltas(sampled, reference, **W)
    np.testing.assert_allclose(
        deltas["bpb"], W["w_lm"] * np.log(reference["text_bpb"] / sampled["text_bpb"]), rtol=1e-12
    )
    np.testing.assert_allclose(
        deltas["compression"],
        W["w_compression"] * np.log(reference["text_tpb"] / sampled["text_tpb"]), rtol=1e-12,
    )
    np.testing.assert_allclose(deltas["compression"] + deltas["bpb"], deltas["total"], rtol=1e-12)
    np.testing.assert_allclose(
        raw, -W["w_compression"] * np.log(sampled["text_tpb"]) - W["w_lm"] * np.log(sampled["text_bpb"])
    )
    assert valid.all()
