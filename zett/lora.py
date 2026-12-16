"""LoRA adapters for the scanned HF LLM body.

Targeted ``nn.Linear`` modules are swapped for :class:`LoRALinear` before the
decoder layers are stacked, so ``ScannedLayerStack`` stacks the adapters into
``...scanned.params.<name>___lora_A`` [L, r, in] / ``___lora_B`` [L, out, r]
and they are sharded and substituted by name like any other weight.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_A_SUFFIX = "lora_A"
LORA_B_SUFFIX = "lora_B"
LORA_SUFFIXES = (LORA_A_SUFFIX, LORA_B_SUFFIX)


def lora_scale(rank: int, alpha: float) -> float:
    """alpha / r; alpha <= 0 means alpha = rank."""
    return (alpha if alpha > 0 else float(rank)) / float(rank)


class LoRALinear(nn.Linear):
    """y = x @ W^T + b + scale * (x @ A^T) @ B^T.

    A [r, in] is U(+-1/sqrt(in)), B [out, r] is zero, both fp32 trainable
    masters; W and b are shared with the wrapped linear.
    """

    def __init__(self, base: nn.Linear, rank: int, scale: float, generator: torch.Generator | None = None):
        nn.Module.__init__(self)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.bias = base.bias
        a = torch.empty(rank, base.in_features, dtype=torch.float32)
        bound = 1.0 / math.sqrt(base.in_features)
        a.uniform_(-bound, bound, generator=generator)
        self.lora_A = nn.Parameter(a, requires_grad=False)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32), requires_grad=False)
        self.lora_scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        return y + self.lora_scale * F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))


def swap_lora_linears(
    layers: list[nn.Module],
    targets: tuple[str, ...],
    rank: int,
    scale: float,
    generator: torch.Generator | None = None,
) -> int:
    """Replace the ``nn.Linear`` children named in ``targets`` with LoRALinear; returns the count."""
    target_set = set(targets)
    num_swapped = 0
    for layer in layers:
        for _, parent in layer.named_modules():
            for child_name, child in list(parent.named_children()):
                if child_name not in target_set or isinstance(child, LoRALinear):
                    continue
                if type(child) is not nn.Linear:
                    raise NotImplementedError(f"LoRA target {child_name!r} is a {type(child).__name__}, not nn.Linear")
                setattr(parent, child_name, LoRALinear(child, rank, scale, generator))
                num_swapped += 1
    return num_swapped


def merge_lora_state(state: dict, scale: float) -> dict:
    """Fold W' = W + scale * B @ A (in fp32, cast back) and drop the lora keys.

    Handles stacked ([L, r, in]) and per-module ([r, in]) adapters.
    """
    out = {k: v for k, v in state.items() if not k.endswith(LORA_SUFFIXES)}
    for k, a in state.items():
        if not k.endswith(LORA_A_SUFFIX):
            continue
        stem = k[: -len(LORA_A_SUFFIX)]
        b = state[stem + LORA_B_SUFFIX]
        w = out[stem + "weight"]
        out[stem + "weight"] = (w.float() + (b.float() @ a.float()) * scale).to(w.dtype)
    return out
