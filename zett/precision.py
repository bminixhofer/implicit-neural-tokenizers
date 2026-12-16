from __future__ import annotations

import torch


_COMPUTE_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

_FLOAT_DTYPES = (torch.float32, torch.float64, torch.float16, torch.bfloat16)


def resolve_compute_dtype(name: str) -> torch.dtype:
    if name not in _COMPUTE_DTYPES:
        raise ValueError(f"Unknown compute_dtype {name!r}; choose from {sorted(_COMPUTE_DTYPES)}")
    return _COMPUTE_DTYPES[name]


def cast_floating(weights: dict, dtype: torch.dtype) -> dict:
    """Cast the floating-point entries of a weight dict to ``dtype`` (float32: unchanged)."""
    if dtype == torch.float32:
        return weights
    # Sorted: on a pod every host must issue the casts in the same order.
    return {k: (v.to(dtype) if v.dtype in _FLOAT_DTYPES else v) for k, v in sorted(weights.items())}
