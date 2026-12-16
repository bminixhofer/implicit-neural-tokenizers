"""`capacity/<resource>/*` metrics for fixed-capacity buffers: `fill` (used /
capacity), `dropped`, `dropped_fraction` (dropped / offered), plus extras. Extras
named `*_max` are reduced by max over a log window."""

from __future__ import annotations


def capacity_report(name, *, fill=None, used=None, capacity=None,
                    dropped=None, offered=None, extras=None) -> dict:
    """`fill` is given directly or as used / capacity; values may be traced."""
    base = f"capacity/{name}"
    out = {}
    if fill is None and used is not None and capacity is not None:
        fill = used / capacity
    if fill is not None:
        out[f"{base}/fill"] = fill
    if dropped is not None:
        out[f"{base}/dropped"] = dropped
        if offered is not None:
            out[f"{base}/dropped_fraction"] = dropped / offered
    for key, value in (extras or {}).items():
        out[f"{base}/{key}"] = value
    return out
