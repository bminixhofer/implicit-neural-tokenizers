"""Per-tokenizer conditioning vector of the hypernet (``hypernet.int_embedding_kind``).

``embed_diff:<id>`` maps a tokenizer's INT latent z to (z - z[<id>]) / sigma,
with sigma the mean norm of that difference over the tokenizer table (reference
excluded). It is exactly 0 at the reference tokenizer, so the hypernet's
zero-bias gate leaves the reference's embeddings at the anchor.
"""

from __future__ import annotations

import numpy as np


def parse_kind(kind: str) -> tuple[str, int | None]:
    """``"embed_diff:16"`` -> ``("embed_diff", 16)``; ``"none"`` -> ``("none", None)``."""
    base, _, ref = kind.partition(":")
    if base == "none" and not ref:
        return base, None
    if base == "embed_diff" and ref:
        return base, int(ref)
    raise ValueError(f"int_embedding_kind must be 'none' or 'embed_diff:<id>', got {kind!r}")


class TokenizerConditioning:
    """Maps lane latents z [K, D] to conditioning vectors [K, D]."""

    def __init__(self, kind: str, z_table: np.ndarray):
        self.kind = kind
        self.base, self.reference_id = parse_kind(kind)
        z_table = np.asarray(z_table, dtype=np.float32)
        self.dim = int(z_table.shape[1])
        self.scale = 1.0
        if self.base == "embed_diff":
            self.z_ref = z_table[self.reference_id]
            rows = np.delete(z_table - self.z_ref, self.reference_id, axis=0)
            self.scale = float(np.linalg.norm(rows, axis=1).mean())

    def __call__(self, z):
        """z [K, D] (numpy or jax, stays on its device) -> [K, D]."""
        if self.base == "none":
            raise ValueError("int_embedding_kind='none' has no conditioning vector")
        return (z - self.z_ref) / self.scale
