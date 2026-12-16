"""Runs a list of structurally identical layers as one ``jax.lax.scan``.

The weights are stacked along a new leading axis, so XLA compiles one layer
body instead of N. A layer's first positional argument is the hidden state and
it returns the new hidden state (or a tuple starting with it); the remaining
arguments are passed unchanged to every layer.
"""
from __future__ import annotations

import collections

import jax
import torch
import torch.nn as nn
from torchax import interop


class _Holder:
    """Keeps the prototype layer out of the registered submodules."""


class ScannedLayerStack(nn.Module):
    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.n = len(layers)
        if self.n > 0:
            self._holder = _Holder()
            self._holder.proto = layers[0]
            self._param_keys = list(layers[0].state_dict().keys())
            stacked: dict[str, list[torch.Tensor]] = collections.defaultdict(list)
            for m in layers:
                for k, v in m.state_dict().items():
                    stacked[k].append(v)
            self.params = nn.ParameterDict(
                {self._enc(k): nn.Parameter(torch.stack(v)) for k, v in stacked.items()}
            )

    @staticmethod
    def _enc(name: str) -> str:
        return name.replace(".", "___")

    def forward(self, h: torch.Tensor, *rest, _scan_xs: dict[str, torch.Tensor] | None = None, **kwargs) -> torch.Tensor:
        """``_scan_xs``: per-layer inputs stacked along a leading L axis."""
        if self.n == 0:
            return h
        weights = {k: self.params[self._enc(k)] for k in self._param_keys}
        proto = self._holder.proto

        def body(carry_h, scan_input):
            weight, xs = scan_input
            out = torch.func.functional_call(proto, weight, args=(carry_h, *rest), kwargs={**kwargs, **xs})
            return (out[0] if isinstance(out, tuple) else out), None

        body = interop.gradient_checkpoint(body, kwargs={"policy": None})
        h_out, _ = interop.torch_view(jax.lax.scan)(body, h, (weights, dict(_scan_xs or {})))
        return h_out
