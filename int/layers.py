from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, hidden_size: int, eps: float = 1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Variance in fp32 under low-precision compute.
        in_dtype = x.dtype
        xf = x.float()
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x_normed = (xf / rms).to(in_dtype)
        return x_normed * (1 + self.weight)


class Cache:
    """Bit-packed BFS decode state: one uint32 tensor [N, packed_dim] laid out as
    [past_byte_ids | layer_0 GRU h | layer_1 GRU h | ... | padding], so it moves
    with a single gather/scatter. Bytes are 4 per cell, h is bf16 pairs."""

    def __init__(self, packed: Any, layout: CacheLayout):
        self.packed = packed  # [N, packed_dim] uint32
        self.layout = layout

    def needs_past_byte_ids(self) -> bool:
        return self.layout.num_past_bytes > 0

    def get_past_byte_ids(self) -> torch.Tensor:
        """[N, num_past_bytes] int32."""
        lo = self.layout
        if lo.num_past_bytes == 0:
            return None
        raw = self.packed[:, lo.byte_ids_start : lo.byte_ids_end].to(torch.int32)
        bytes_list = [((raw >> (i * 8)) & 0xFF).to(torch.int32) for i in range(4)]
        all_bytes = torch.stack(bytes_list, dim=-1).reshape(raw.shape[0], -1)
        return all_bytes[:, :lo.num_past_bytes]

    def update_past_byte_ids(self, new_byte_id: torch.Tensor, position: torch.Tensor) -> None:
        """Write new_byte_id [N] at scalar `position` (the byte at depth d lives at slot d)."""
        lo = self.layout
        if lo.num_past_bytes == 0:
            return
        u32_idx = position // 4
        lane = position % 4
        shift = (lane * 8).to(torch.int32)
        col = lo.byte_ids_start + u32_idx
        cell = self.packed[:, col].to(torch.int32)
        mask = ~(torch.tensor(0xFF, dtype=torch.int32, device=cell.device) << shift)
        new_lane = (new_byte_id.to(torch.int32) & 0xFF) << shift
        updated = (cell & mask) | new_lane
        self.packed[:, col] = updated.view(dtype=torch.uint32)

    def get_mixer_state(self, layer_idx: int) -> torch.Tensor:
        """GRU h [N, state_width] fp32."""
        lo = self.layout
        start = lo.layer_start(layer_idx)
        raw = self.packed[:, start:start + lo.mixer_state_size]
        bf16_flat = raw.reshape(raw.shape[0], -1).view(dtype=torch.bfloat16)
        return bf16_flat.reshape(raw.shape[0], lo.state_width).to(torch.float32)

    def set_mixer_state(self, layer_idx: int, h: torch.Tensor) -> None:
        lo = self.layout
        start = lo.layer_start(layer_idx)
        bf16_flat = h.to(torch.bfloat16).reshape(h.shape[0], -1)
        self.packed[:, start:start + lo.mixer_state_size] = bf16_flat.view(dtype=torch.uint32)


class CacheLayout:
    def __init__(self, num_past_bytes: int, num_layers: int, state_width: int):
        self.num_past_bytes = num_past_bytes
        self.num_layers = num_layers
        self.state_width = state_width
        self.byte_ids_start = 0
        self.byte_ids_end = (num_past_bytes + 3) // 4 if num_past_bytes > 0 else 0
        assert state_width % 2 == 0, "GRU state width must be even for bf16-pair packing"
        self.mixer_state_size = state_width // 2
        useful_dim = self.byte_ids_end + num_layers * self.mixer_state_size
        self.packed_dim = ((useful_dim + 127) // 128) * 128  # TPU tile alignment

    def layer_start(self, layer_idx: int) -> int:
        return self.byte_ids_end + layer_idx * self.mixer_state_size
