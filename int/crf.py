"""Dense semi-Markov CRF over a byte DAG (pure JAX); the building blocks of
int/crf_device.py and the sampled-span NLL of the RL policy gradient.

Nodes are byte positions ``0..N``; a segment covering ``bytes[s:e]`` is the edge
``s -> e`` with band ``d = e - s in [1, L]``, stored in ``psi[m, eb, dm]`` at the
last byte ``eb = e - 1`` and ``dm = d - 1``. ``logZ = alpha[text_len]`` with
``alpha[n] = (+)_dm psi[n-1, dm] (x) alpha[n-1-dm]``, run as one ``lax.scan``
whose carry is the length-``L`` window of alphas.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from int.utils import LARGE_NEGATIVE


def _effective_psi(psi, valid, text_len):
    """Set `psi` to NEG outside the usable edges: valid, start `eb - dm >= 0`,
    end `eb + 1 <= text_len`. `psi`, `valid`: [M, N, L]; `text_len`: [M]."""
    M, N, L = psi.shape
    eb = jnp.arange(N, dtype=jnp.int32)[None, :, None]      # [1, N, 1]
    dm = jnp.arange(L, dtype=jnp.int32)[None, None, :]      # [1, 1, L]
    in_bounds = (dm <= eb) & (eb < text_len[:, None, None])
    usable = valid & in_bounds
    return jnp.where(usable, psi.astype(jnp.float32), LARGE_NEGATIVE)


def _forward(psi_eff, reduce_fn):
    """Forward DP -> `alpha` [M, N+1]; `reduce_fn(x, axis)` is the semiring sum."""
    M, N, L = psi_eff.shape

    # Carry s = (alpha[n], ..., alpha[n-L+1]); alpha[0] = 0, alpha[<0] = NEG.
    s0 = jnp.full((M, L), LARGE_NEGATIVE, dtype=jnp.float32).at[:, 0].set(0.0)

    psi_t = jnp.swapaxes(psi_eff, 0, 1)  # [N, M, L]

    def step(s, psi_row):
        alpha_n = reduce_fn(psi_row + s, axis=-1)               # [M]
        s_new = jnp.concatenate([alpha_n[:, None], s[:, : L - 1]], axis=1)
        return s_new, alpha_n

    _, alphas = jax.lax.scan(step, s0, psi_t)                  # alphas [N, M]
    alphas = jnp.swapaxes(alphas, 0, 1)                        # [M, N] = alpha[1..N]
    alpha0 = jnp.zeros((M, 1), dtype=jnp.float32)
    return jnp.concatenate([alpha0, alphas], axis=1)           # [M, N+1] = alpha[0..N]


def _gather_at(alpha, idx):
    """Gather `alpha[m, idx[m]]` -> [M]."""
    return jnp.take_along_axis(alpha, idx[:, None].astype(jnp.int32), axis=1)[:, 0]


def crf_log_partition(psi, valid, text_len):
    """`logZ[m]` over all valid paths `0 -> text_len[m]`. `psi`, `valid`: [M, N, L]."""
    alpha = _forward(_effective_psi(psi, valid, text_len), jax.nn.logsumexp)
    return _gather_at(alpha, text_len)


def gold_path_score(psi, gold_end, gold_band, gold_valid):
    """Sum of `psi` over the gold path; token t has exclusive end `gold_end[m, t]`
    and band `gold_band[m, t]` (both >= 1)."""
    M, N, L = psi.shape
    eb = jnp.clip(gold_end.astype(jnp.int32) - 1, 0, N - 1)    # [M, T]
    dm = jnp.clip(gold_band.astype(jnp.int32) - 1, 0, L - 1)   # [M, T]
    flat = psi.reshape(M, N * L)
    lin = eb * L + dm                                          # [M, T]
    vals = jnp.take_along_axis(flat, lin, axis=1)              # [M, T]
    vals = jnp.where(gold_valid, vals.astype(jnp.float32), 0.0)
    return vals.sum(axis=1)


def suffix_log_weights(psi_eff, text_len):
    """`beta[m, s]`: log total weight of the valid paths `s -> text_len[m]` (0 at
    the terminal, NEG past it) -> [M, N+1]."""
    M, N, L = psi_eff.shape
    rows = jnp.arange(M, dtype=jnp.int32)
    bands = jnp.arange(L, dtype=jnp.int32)
    beta = jnp.full((M, N + 1), LARGE_NEGATIVE, dtype=jnp.float32)
    terminal = jnp.clip(text_len.astype(jnp.int32), 0, N)
    beta = beta.at[rows, terminal].set(0.0)

    def body(i, beta):
        start = N - 1 - i
        end = start + bands + 1
        # Edge start -> start + d lives at psi[start + d - 1, d - 1].
        edge = psi_eff[:, jnp.clip(start + bands, 0, N - 1), bands]
        candidates = jnp.where(end[None, :] <= terminal[:, None], edge + beta[:, jnp.clip(end, 0, N)],
                               LARGE_NEGATIVE)
        value = jnp.where(start < terminal, jax.nn.logsumexp(candidates, axis=-1), beta[:, start])
        return beta.at[:, start].set(value)

    return jax.lax.fori_loop(0, N, body, beta)


def crf_span_nll(psi, valid, text_len, gold_end, gold_band, gold_valid):
    """NLL [M] of the kept span of a sampled path, marginal over what was cut off.

    The valid gold tokens of a row are one contiguous run from boundary `a` to `b`,
    so `-log p(span) = logZ - alpha[a] - score(span) - beta[b]`. An uncut row is the
    full path's NLL; a row without valid tokens gives 0.
    """
    psi_eff = _effective_psi(psi, valid, text_len)
    M, N, L = psi_eff.shape
    alpha = _forward(psi_eff, jax.nn.logsumexp)
    beta = suffix_log_weights(psi_eff, text_len)
    end = jnp.clip(gold_end.astype(jnp.int32), 0, N)
    band = jnp.clip(gold_band.astype(jnp.int32), 1, L)
    any_valid = gold_valid.any(axis=1)
    span_start = jnp.where(gold_valid, end - band, N).min(axis=1)
    span_start = jnp.where(any_valid, span_start, 0)
    span_end = jnp.where(gold_valid, end, 0).max(axis=1)
    span = gold_path_score(psi, gold_end, gold_band, gold_valid)
    return beta[:, 0] - _gather_at(alpha, span_start) - span - _gather_at(beta, span_end)
