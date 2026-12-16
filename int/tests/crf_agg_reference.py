"""NumPy reference for the aggregate-context CRF (single row).

    C[b]      = v_tok[slot of the longest edge ending at b] (ties -> smallest slot; 0 if none)
    psi(edge) = s[slot] + u[slot] . C[start]
    NLL       = logZ - sum of psi over the gold path

An edge is (start, end, slot) with boundaries in [0, N]; several edges may share a slot.
"""
from __future__ import annotations
import numpy as np


def _logsumexp(xs):
    xs = np.asarray(xs, np.float64)
    if xs.size == 0:
        return -np.inf
    m = xs.max()
    if not np.isfinite(m):
        return -np.inf
    return m + np.log(np.exp(xs - m).sum())


def build_C(edges, v_tok, N):
    """Context per boundary and the winning edge index (-1 if none)."""
    d = v_tok.shape[1]
    C = np.zeros((N + 1, d), np.float64)
    win = np.full(N + 1, -1, np.int64)
    best_len = np.full(N + 1, -1, np.int64)
    best_slot = np.full(N + 1, np.iinfo(np.int64).max, np.int64)
    for e, (st, en, sl) in enumerate(edges):
        ln = en - st
        if ln > best_len[en] or (ln == best_len[en] and sl < best_slot[en]):
            best_len[en] = ln
            best_slot[en] = sl
            win[en] = e
    for b in range(N + 1):
        if win[b] >= 0:
            C[b] = v_tok[edges[win[b]][2]]
    return C, win


def forward_backward(edges, s, u, v_tok, N):
    """Returns logZ, per-edge marginals mu, C, win and psi."""
    C, win = build_C(edges, v_tok, N)
    E = len(edges)
    psi = np.zeros(E, np.float64)
    by_end = [[] for _ in range(N + 1)]
    by_start = [[] for _ in range(N + 1)]
    for e, (st, en, sl) in enumerate(edges):
        psi[e] = s[sl] + u[sl] @ C[st]
        by_end[en].append(e)
        by_start[st].append(e)
    alpha = np.full(N + 1, -np.inf)
    alpha[0] = 0.0
    for b in range(1, N + 1):
        alpha[b] = _logsumexp([alpha[edges[e][0]] + psi[e] for e in by_end[b]])
    logZ = alpha[N]
    beta = np.full(N + 1, -np.inf)
    beta[N] = 0.0
    for b in range(N - 1, -1, -1):
        beta[b] = _logsumexp([psi[e] + beta[edges[e][1]] for e in by_start[b]])
    mu = np.zeros(E, np.float64)
    for e, (st, en, sl) in enumerate(edges):
        mu[e] = np.exp(alpha[st] + psi[e] + beta[en] - logZ)
    return logZ, mu, C, win, psi


def nll_and_grads(edges, gold, s, u, v_tok, N):
    """NLL and its gradients (gs[S], gu[S, d], gvt[S, d]); `gold` = edge indices."""
    S, d = u.shape
    logZ, mu, C, win, psi = forward_backward(edges, s, u, v_tok, N)
    gold_score = float(sum(psi[e] for e in gold))
    nll = logZ - gold_score

    coef = mu.copy()
    for e in gold:
        coef[e] -= 1.0

    gs = np.zeros(S, np.float64)
    gu = np.zeros((S, d), np.float64)
    gradC = np.zeros((N + 1, d), np.float64)
    for e, (st, en, sl) in enumerate(edges):
        gs[sl] += coef[e]
        gu[sl] += coef[e] * C[st]
        gradC[st] += coef[e] * u[sl]
    gvt = np.zeros((S, d), np.float64)
    for b in range(N + 1):
        if win[b] >= 0:
            gvt[edges[win[b]][2]] += gradC[b]
    return nll, gs, gu, gvt, dict(logZ=logZ, gold_score=gold_score, mu=mu, C=C)
