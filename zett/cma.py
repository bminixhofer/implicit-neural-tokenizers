"""Search distributions over the INT tokenizer embedding, host numpy only (maximization).

`NESState` is the exponential NES that train_rl runs over the embedding; `CMAState` is the full-covariance
CMA-ES (Hansen's 2016 tutorial, with active weights) of the held-out tokenizer probe. Both clamp sigma
into [sigma_min, sigma_max] (0 = unbounded); sigma_min == sigma_max pins the step size.

Every host runs this identically from identical seeds and rewards, which is how train_rl keeps mu in sync
across a pod without a collective, so nothing here may become process-dependent.
"""

from __future__ import annotations

import math

import numpy as np

# Refresh CMA's eigendecomposition every 1 / (EIGEN_REFRESH_SLACK * D * (c_1 + c_mu)) generations.
EIGEN_REFRESH_SLACK = 10.0


def expected_norm(dim: int) -> float:
    """E||N(0, I_dim)||."""
    return math.sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim**2))


def radius_to_sigma(radius: float, dim: int) -> float:
    """Per-coordinate sigma whose draws have expected norm `radius`; 0 (an unset bound) passes through."""
    return radius / expected_norm(dim) if radius > 0.0 else 0.0


def clamp_sigma(sigma: float, sigma_min: float, sigma_max: float) -> float:
    if sigma_min > 0.0:
        sigma = max(sigma, sigma_min)
    if sigma_max > 0.0:
        sigma = min(sigma, sigma_max)
    return sigma


def log_rank(lam: int) -> tuple[np.ndarray, int, float, float]:
    """Raw log-rank weights for `lam` ranked members: (raw [lam], parents, mu_eff, mu_eff_neg)."""
    n_parents = lam // 2
    raw = np.log((lam + 1) / 2.0) - np.log(np.arange(1, lam + 1))
    pos, neg = raw[:n_parents], raw[n_parents:]
    mu_eff = pos.sum() ** 2 / np.sum(pos**2)
    sum_neg = -neg.sum()
    mu_eff_neg = sum_neg**2 / np.sum(neg**2) if sum_neg > 0 else 0.0
    return raw, n_parents, float(mu_eff), float(mu_eff_neg)


class CMAState:
    """CMA-ES over a `dim`-dimensional mean, driven by `sample`/`tell`."""

    def __init__(self, mean, sigma0: float, lam: int, *, sigma_min: float = 0.0):
        mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        dim = mean.size
        if lam < 4:
            raise ValueError(f"CMA-ES needs lambda >= 4, got {lam}")
        if sigma0 <= 0.0:
            raise ValueError(f"CMA-ES sigma0 must be > 0, got {sigma0}")
        self.dim = dim
        self.lam = lam
        self.sigma_min = float(sigma_min)

        raw, n_parents, mu_eff, mu_eff_neg = log_rank(lam)
        self.mu_parents = n_parents
        self.mu_eff = mu_eff
        self.c_c = (4 + mu_eff / dim) / (dim + 4 + 2 * mu_eff / dim)
        self.c_sigma = (mu_eff + 2) / (dim + mu_eff + 5)
        self.c_1 = 2 / ((dim + 1.3) ** 2 + mu_eff)
        self.c_mu = min(1 - self.c_1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((dim + 2) ** 2 + mu_eff))
        self.d_sigma = 1 + 2 * max(0.0, math.sqrt((mu_eff - 1) / (dim + 1)) - 1) + self.c_sigma
        self.chi_n = expected_norm(dim)

        # Positive weights sum to 1; the negative mass is capped as in tutorial eqs. 50-53.
        sum_pos = raw[:n_parents].sum()
        sum_neg = -raw[n_parents:].sum()
        weights = raw / sum_pos
        alpha_mu = 1 + self.c_1 / self.c_mu
        alpha_mu_eff = 1 + 2 * mu_eff_neg / (mu_eff + 2)
        alpha_posdef = (1 - self.c_1 - self.c_mu) / (dim * self.c_mu)
        scale = min(alpha_mu, alpha_mu_eff, alpha_posdef) / (sum_neg / sum_pos)
        weights[n_parents:] = raw[n_parents:] / sum_pos * scale
        self.weights = weights

        self.mean = mean
        self.sigma = clamp_sigma(float(sigma0), self.sigma_min, 0.0)
        self.C = np.eye(dim)
        self.B = np.eye(dim)
        self.d = np.ones(dim)
        self.p_sigma = np.zeros(dim)
        self.p_c = np.zeros(dim)
        self.generation = 0
        self.eigen_gen = 0
        self.ties_fraction = 0.0
        self.eigen_period = max(1, int(1.0 / (EIGEN_REFRESH_SLACK * dim * (self.c_1 + self.c_mu))))

    def sample(self, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
        """(y, z): y = B diag(d) noise is the step in sigma units, z = mean + sigma y."""
        A = self.B * self.d[None, :]
        y = rng.standard_normal((n, A.shape[1])) @ A.T
        return y, self.mean[None, :] + self.sigma * y

    def tell(self, y, fitness) -> None:
        """One generation: `y` [lam, dim] steps in sigma units, `fitness` [lam] rewards."""
        y = np.asarray(y, dtype=np.float64)
        fitness = np.asarray(fitness, dtype=np.float64).reshape(-1)
        if y.shape != (self.lam, self.dim) or fitness.size != self.lam:
            raise ValueError(f"expected y [{self.lam}, {self.dim}] and {self.lam} rewards, "
                             f"got {y.shape} and {fitness.size}")
        weights, n_parents, mu_eff, dim = self.weights, self.mu_parents, self.mu_eff, self.dim
        # Lanes with identical rewards are ranked by draw order alone.
        self.ties_fraction = 1.0 - len(np.unique(fitness)) / self.lam
        order = np.argsort(-fitness, kind="stable")
        y_sorted = y[order]
        y_w = weights[:n_parents] @ y_sorted[:n_parents]

        self.mean = self.mean + self.sigma * y_w

        inv_sqrt_y_w = self.B @ ((self.B.T @ y_w) / self.d)
        self.p_sigma = (1 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2 - self.c_sigma) * mu_eff
        ) * inv_sqrt_y_w
        ps_norm = float(np.linalg.norm(self.p_sigma))

        self.generation += 1
        expected = self.chi_n * math.sqrt(1 - (1 - self.c_sigma) ** (2 * self.generation))
        h_sigma = float(ps_norm < (1.4 + 2 / (dim + 1)) * expected)
        self.p_c = (1 - self.c_c) * self.p_c + h_sigma * math.sqrt(
            self.c_c * (2 - self.c_c) * mu_eff
        ) * y_w

        # Negative-weight vectors are rescaled by dim / ||C^-1/2 y||^2.
        w_o = weights.copy()
        neg = np.nonzero(w_o < 0)[0]
        if neg.size:
            inv_sqrt_neg = (self.B @ ((self.B.T @ y_sorted[neg].T) / self.d[:, None])).T
            norms_sq = np.sum(inv_sqrt_neg**2, axis=1)
            w_o[neg] = w_o[neg] * dim / np.maximum(norms_sq, 1e-30)
        delta_h = (1 - h_sigma) * self.c_c * (2 - self.c_c)
        decay = 1 + self.c_1 * delta_h - self.c_1 - self.c_mu * weights.sum()
        self.C = (
            decay * self.C
            + self.c_1 * np.outer(self.p_c, self.p_c)
            + self.c_mu * (y_sorted.T * w_o) @ y_sorted
        )

        self.sigma = clamp_sigma(
            self.sigma * math.exp((self.c_sigma / self.d_sigma) * (ps_norm / self.chi_n - 1)),
            self.sigma_min, 0.0,
        )
        if self.generation - self.eigen_gen >= self.eigen_period:
            self.refresh_eigen()

    def refresh_eigen(self) -> None:
        self.eigen_gen = self.generation
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        if np.all(np.isfinite(self.C)):
            eigvals, B = np.linalg.eigh(self.C)
            if eigvals.min() > 0 and np.all(np.isfinite(eigvals)):
                self.B, self.d = B, np.sqrt(eigvals)
                return
        print(f"CMA-ES: degenerate C at generation {self.generation}; resetting to I")
        self.C, self.B, self.d = np.eye(self.dim), np.eye(self.dim), np.ones(self.dim)
        self.p_c, self.p_sigma = np.zeros(self.dim), np.zeros(self.dim)


def expm_sym(M: np.ndarray) -> np.ndarray:
    """exp(M) for symmetric M."""
    w, V = np.linalg.eigh(M)
    return (V * np.exp(w)) @ V.T


class NESState:
    """Exponential NES (xNES) on p(z) = N(mean, sigma^2 B B^T), det B = 1.

    With z = mean + sigma * B s, s ~ N(0, I), and zero-sum advantage weights w_k (rewards centred and
    divided by n * std):

        G_delta = sum_k w_k s_k,  G_M = sum_k w_k s_k s_k^T,  G_sigma = tr(G_M) / dim,  G_B = G_M - G_sigma I
        mean  += lr_mean * sigma * B G_delta
        sigma *= exp(lr_sigma / 2 * G_sigma)
        B      = B expm(lr_b / 2 * G_B)

    `lr_scale` multiplies all three rates (the caller's schedule). `spread` multiplies sigma for the draws
    only (`floor_spread`). `cov0` seeds B B^T, normalised to trace dim so sigma keeps its radius meaning.
    """

    def __init__(
        self,
        mean,
        sigma0: float,
        lam: int,
        *,
        lr_mean: float = 0.1,
        lr_sigma: float = 0.01,
        lr_b: float = 0.01,
        sigma_min: float = 0.0,
        sigma_max: float = 0.0,
        cov0=None,
    ):
        mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        dim = mean.size
        if lam < 4:
            raise ValueError(f"NES needs lambda >= 4, got {lam}")
        if sigma0 <= 0.0:
            raise ValueError(f"NES sigma0 must be > 0, got {sigma0}")
        if sigma_min > 0.0 and sigma_max > 0.0 and sigma_min > sigma_max:
            raise ValueError(f"sigma_min={sigma_min} exceeds sigma_max={sigma_max}")
        self.dim = dim
        self.lam = lam
        self.lr_mean = float(lr_mean)
        self.lr_sigma = float(lr_sigma)
        self.lr_b = float(lr_b)
        self.lr_scale = 1.0
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.chi_n = expected_norm(dim)
        self.mean = mean
        self.sigma = clamp_sigma(float(sigma0), self.sigma_min, self.sigma_max)
        self.spread = 1.0
        if cov0 is None:
            self.B = np.eye(dim)
        else:
            cov0 = np.asarray(cov0, dtype=np.float64)
            if cov0.shape != (dim, dim):
                raise ValueError(f"cov0 must be [{dim}, {dim}], got {cov0.shape}")
            cov0 = cov0 * (dim / np.trace(cov0))
            evals, evecs = np.linalg.eigh(cov0)
            self.B = (evecs * np.sqrt(np.maximum(evals, 1e-30))) @ evecs.T
        self.generation = 0
        self.mean_step_norm = 0.0
        self.ties_fraction = 0.0

    def floor_spread(self, distance: float, target: float, rate: float, max_spread: float) -> None:
        """Move log(spread) by `rate` times the clipped log gap between `target` and `distance` (the lanes'
        median segmentation distance to the reference), keeping spread in [1, max_spread]."""
        gap = math.log(max(target, 1e-4) / max(distance, 1e-4))
        spread = self.spread * math.exp(rate * max(-1.0, min(1.0, gap)))
        self.spread = min(max_spread, max(1.0, spread))

    def snapshot(self) -> "NESSnapshot":
        return NESSnapshot(self.mean.copy(), self.sigma * self.spread, self.B.copy(), self.generation)

    def sample(self, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
        return self.snapshot().sample(n, rng)

    def tell(self, s, fitness) -> None:
        """One generation: `s` [n, dim] the pre-shaping normal draws `NESSnapshot.sample` returned (so a
        draw scored one update late needs no correction for B), `fitness` [n] the rewards."""
        s = np.asarray(s, dtype=np.float64)
        fitness = np.asarray(fitness, dtype=np.float64).reshape(-1)
        if s.ndim != 2 or s.shape[1] != self.dim:
            raise ValueError(f"s must be [N, {self.dim}], got {s.shape}")
        n = s.shape[0]
        if not 2 <= n <= self.lam:
            raise ValueError(f"population {n} outside [2, lambda={self.lam}]")
        if fitness.size != n:
            raise ValueError(f"fitness {fitness.size} != population {n}")

        self.ties_fraction = 1.0 - len(np.unique(fitness)) / n
        f = fitness - fitness.mean()
        w = f / (n * max(f.std(), 1e-12))

        step = self.lr_scale * self.lr_mean * self.sigma * (self.B @ (w @ s))
        self.mean = self.mean + step
        self.mean_step_norm = float(np.linalg.norm(step))

        # sum_k w_k == 0, so the -I of the natural gradient sum_k w_k (s_k s_k^T - I) drops out.
        g_m = (s.T * w) @ s
        g_sigma = float(np.trace(g_m)) / self.dim
        g_b = g_m - g_sigma * np.eye(self.dim)
        self.sigma = clamp_sigma(
            self.sigma * math.exp(0.5 * self.lr_scale * self.lr_sigma * g_sigma), self.sigma_min, self.sigma_max
        )
        # g_b is traceless, so det(expm) == 1 and every scale change goes through sigma.
        self.B = self.B @ expm_sym(0.5 * self.lr_scale * self.lr_b * g_b)
        self.generation += 1

    def metrics(self) -> dict[str, float]:
        sv = np.linalg.svd(self.B, compute_uv=False)
        return {
            "sigma": float(self.sigma),
            "radius": float(self.sigma * self.chi_n),
            # the actual draw distance: radius scaled by sqrt(tr C / dim)
            "radius_eff": float(self.sigma * self.chi_n * math.sqrt(float(np.sum(sv**2)) / self.dim)),
            "axis_ratio": float(sv.max() / max(sv.min(), 1e-300)),
            "mean_step": float(self.mean_step_norm),
            "ties_fraction": float(self.ties_fraction),
            "lr_scale": float(self.lr_scale),
            "spread": float(self.spread),
        }

    def describe(self) -> str:
        return (
            f"xNES: dim={self.dim} lambda={self.lam} sigma0={self.sigma:.4f} "
            f"(radius {self.sigma * self.chi_n:.3f}) "
            f"lr_mean={self.lr_mean} lr_sigma={self.lr_sigma} lr_b={self.lr_b} "
            f"sigma_bounds=[{self.sigma_min:.4f}, {self.sigma_max:.4f}]"
        )

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "mean": self.mean.astype(np.float32),
            "B": self.B.astype(np.float32),
            "sigma": np.asarray(self.sigma, dtype=np.float32),
            "spread": np.asarray(self.spread, dtype=np.float32),
            "generation": np.asarray(self.generation, dtype=np.int32),
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64).reshape(-1)
        self.B = np.asarray(state["B"], dtype=np.float64)
        self.sigma = float(state["sigma"])
        self.spread = float(state["spread"])
        self.generation = int(state["generation"])


class NESSnapshot:
    """The generating distribution of one draw. `generation` tags which update produced it."""

    __slots__ = ("mean", "sigma", "B", "generation")

    def __init__(self, mean, sigma, B, generation: int = 0):
        self.mean = mean
        self.sigma = sigma
        self.B = B
        self.generation = generation

    def sample(self, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
        """(s, z): s ~ N(0, I_dim) and z = mean + sigma * B s."""
        s = rng.standard_normal((n, self.B.shape[1]))
        return s, self.mean[None, :] + self.sigma * (s @ self.B.T)

    def anti(self, s: np.ndarray) -> np.ndarray:
        return self.mean[None, :] - self.sigma * (s @ self.B.T)
