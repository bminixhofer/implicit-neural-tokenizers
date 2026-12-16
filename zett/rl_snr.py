"""Signal-to-noise decomposition of the per-text paired reward.

The paired delta d[k, j] of lane k on text j is free of text difficulty; a
one-way ANOVA over the [K, B] matrix splits what is left into real differences
between the sampled tokenizers and the luck of the drawn texts.
"""

import math

import numpy as np

def paired_deltas(sampled, reference, *, w_compression, w_lm):
    """Per-text paired deltas [K, B] of each reward term (log form).

    `sampled`/`reference` carry text_tpb, text_tpb_valid, text_bpb and
    text_bpb_valid. Returns (deltas, valid, raw), raw being the sampled
    branch's unpaired per-text reward.
    """
    valid = (
        np.asarray(sampled["text_tpb_valid"], dtype=bool)
        & np.asarray(reference["text_tpb_valid"], dtype=bool)
        & np.asarray(sampled["text_bpb_valid"], dtype=bool)
        & np.asarray(reference["text_bpb_valid"], dtype=bool)
    )
    comp, comp_ref = np.log(sampled["text_tpb"]), np.log(reference["text_tpb"])
    d_comp = w_compression * (comp_ref - comp)
    d_bpb = w_lm * (np.log(reference["text_bpb"]) - np.log(sampled["text_bpb"]))
    raw = -w_compression * comp - w_lm * np.log(sampled["text_bpb"])
    return {"compression": d_comp, "bpb": d_bpb, "total": d_comp + d_bpb}, valid, raw


def variance_components(delta, valid=None):
    """One-way variance decomposition of a ``[K, B]`` paired-delta matrix.

    ``valid`` masks texts that scored no bytes. Lanes keep their own valid
    count, so MSB's coefficient is ``n0``, which reduces to ``B`` when every
    lane has the same count.

    Returns a dict of variance components, or ``None`` when the estimator is
    undefined -- fewer than two lanes survive, or no lane has two texts to
    compare (notably ``text_batch_size == 1``).
    """
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 2:
        raise ValueError(f"delta must be [K, B], got shape {delta.shape}")
    valid = (
        np.ones(delta.shape, dtype=bool) if valid is None
        else np.asarray(valid, dtype=bool)
    )
    if valid.shape != delta.shape:
        raise ValueError(f"valid {valid.shape} does not match delta {delta.shape}")

    counts = valid.sum(axis=1).astype(np.float64)          # B_k
    lanes = counts > 0
    delta, valid, counts = delta[lanes], valid[lanes], counts[lanes]
    K = int(counts.size)
    N = float(counts.sum())
    df_within = int(round(N)) - K
    if K < 2 or df_within < 1:
        return None

    masked = np.where(valid, delta, 0.0)
    means = masked.sum(axis=1) / counts                    # m_k
    grand = masked.sum() / N                               # weighted grand mean
    ss_between = float((counts * (means - grand) ** 2).sum())
    ss_within = float((np.where(valid, delta - means[:, None], 0.0) ** 2).sum())

    ms_between = ss_between / (K - 1)
    ms_within = ss_within / df_within
    # E[MSB] = sigma_txt^2 + n0 * sigma_sig^2. n0 == B for a balanced matrix.
    n0 = (N - float((counts ** 2).sum()) / N) / (K - 1)

    f_stat = ms_between / ms_within if ms_within > 0 else math.inf
    snr = max(f_stat - 1.0, 0.0)
    return {
        "ms_between": ms_between,
        "ms_within": ms_within,
        "f": f_stat,
        "snr": snr,
        "reliability": snr / (1.0 + snr) if math.isfinite(snr) else 1.0,
        # Texts at which signal and noise contribute equally (reliability 0.5).
        "b_noise": n0 / snr if snr > 0 else math.inf,
        "sigma_signal": math.sqrt(max(ms_between - ms_within, 0.0) / n0),
        "sigma_text": math.sqrt(ms_within),
        "lanes": K,
        "texts_per_lane": n0,
        "df_within": df_within,
        # E[F] > 1 even without signal; a smaller SNR is noise.
        "null_snr_floor": (
            2.0 / (df_within - 2) if df_within > 2 else math.inf
        ),
    }


def snr_metrics(deltas, valid, raw_total=None, prefix="snr"):
    """wandb metrics for the SNR decomposition of each named delta matrix.

    ``deltas`` maps a reward-term name to its ``[K, B]`` paired delta, ``valid``
    is the shared text mask, and ``raw_total`` (optional) is the sampled
    branch's unpaired per-text reward -- its variance ratio against the total
    delta says how much the self-critical pairing is actually buying.

    Returns ``{}`` when the decomposition is undefined; non-finite values are
    dropped rather than logged.
    """
    total = deltas.get("total")
    if total is None:
        raise ValueError("deltas must include a 'total' entry")
    shared = variance_components(total, valid)
    if shared is None:
        return {}

    out = {
        f"{prefix}/lanes": float(shared["lanes"]),
        f"{prefix}/texts_per_lane": shared["texts_per_lane"],
        f"{prefix}/valid_fraction": float(np.asarray(valid, dtype=bool).mean()),
        f"{prefix}/null_snr_floor": shared["null_snr_floor"],
    }
    for name, delta in deltas.items():
        stats = variance_components(delta, valid)
        # A term constant within lanes has an infinite F: skip it.
        if stats is None or not math.isfinite(stats["f"]):
            continue
        for key in (
            "f", "snr", "reliability", "b_noise", "sigma_signal", "sigma_text",
        ):
            out[f"{prefix}/{name}/{key}"] = float(stats[key])

    if raw_total is not None:
        # Pairing efficiency: delta variance over raw reward variance.
        mask = np.asarray(valid, dtype=bool)
        if mask.sum() >= 2:
            raw_var = float(np.var(np.asarray(raw_total, dtype=np.float64)[mask]))
            if raw_var > 0:
                delta_var = float(np.var(np.asarray(total, dtype=np.float64)[mask]))
                out[f"{prefix}/pairing_efficiency"] = delta_var / raw_var

    return {k: v for k, v in out.items() if math.isfinite(v)}
