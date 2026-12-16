"""Initial NES covariance from how the INT's segmentations move (RLConfig.es_init_cov; step 3 of 3).

Fits a ridge-regularised linear map J from latent offsets to boundary-bitmap offsets (0/1 bits, so the
squared distance counts differing boundaries) on the table rows within `radius` of the reference, then
writes C0 = (J^T J + lam * max_eig * I)^power, trace-normalised to the latent dim so the draw radius
keeps its meaning.

    python scripts/make_init_cov.py --bitmaps=<dir>/rows_sampler.npz \\
        --out=configs/es_init_cov/cute_qwen_32k_r8_l001_hamming.npz --lam=0.01
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro


@dataclass
class Args:
    bitmaps: Path
    """Bitmap cache from scripts/cache_pool_bitmaps.py."""
    out: Path
    radius: float = 8.0
    """Latent distance from the reference within which rows enter the fit."""
    ridge: float = 30.0
    lam: float = 0.1
    """Floor added to every eigenvalue of J^T J, as a fraction of the largest."""
    power: float = 1.0
    reference: int = -1
    """Row to fit around; -1 = the cache's reference_int_id."""


def fit_jacobian(dz: np.ndarray, db: np.ndarray, ridge: float) -> np.ndarray:
    """Ridge fit of db ~ J dz through the reference; J is [bitmap, latent]."""
    return np.linalg.solve(dz.T @ dz + ridge * np.eye(dz.shape[1]), dz.T @ db).T


def main(args: Args) -> None:
    cache = np.load(args.bitmaps, allow_pickle=False)
    n_rows = int(cache["n_rows"])
    ref = args.reference if args.reference >= 0 else int(cache["reference_int_id"])
    latents = cache["latents"][:n_rows].astype(np.float64)
    bits = np.unpackbits(cache["bits"][:n_rows], axis=1)[:, :int(cache["n_positions"])].astype(np.float64)
    bits = bits[:, bits.std(axis=0) > 0]
    dz = latents - latents[ref]
    dist = np.linalg.norm(dz, axis=1)
    fit = np.where((dist < args.radius) & (np.arange(n_rows) != ref))[0]
    jac = fit_jacobian(dz[fit], bits[fit] - bits[ref], args.ridge)
    gram = jac.T @ jac
    evals, evecs = np.linalg.eigh(gram)
    evals = np.maximum(evals, 0.0) + args.lam * evals.max()
    cov = (evecs * evals ** args.power) @ evecs.T
    dim = cov.shape[0]
    cov *= dim / np.trace(cov)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, cov=cov.astype(np.float32), reference_int_id=ref, fit_rows=fit,
             radius=args.radius, ridge=args.ridge, lam=args.lam, power=args.power, metric="hamming",
             bitmaps=str(args.bitmaps))
    gain = np.sqrt(np.trace(cov @ gram) / np.trace(gram))
    top = np.sort(np.linalg.eigvalsh(cov))[::-1]
    print(f"{args.out}: C0 [{dim}, {dim}] from {len(fit)} rows within {args.radius} of row {ref}")
    print(f"  predicted segmentation change per draw vs isotropic: {gain:.2f}x; "
          f"top-8 directions hold {top[:8].sum() / dim:.0%} of the radius")


if __name__ == "__main__":
    main(tyro.cli(Args))
