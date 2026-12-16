from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from zett.config import HypernetConfig


# Hash constants as SIGNED int32: torchax narrows int64 to int32, so all hash
# arithmetic wraps in int32 and logical right shifts are written (h >> s) & mask.
_MIX_C1 = -2048144789   # 0x85ebca6b, murmur3 fmix32
_MIX_C2 = -1028477387   # 0xc2b2ae35, murmur3 fmix32
_COMBINE_C = 656451733  # 0x27220a95, odd multiplier for the rolling combine
# One salt per rung; a shared salt would make two rungs bit-identical.
_HASH_SALTS = (-1640531535, 1013904223, -1550250521, 1720557113,
               -755603367, 1181783497, -1234567891, 987654323,
               -1028477387, 1655121853, -1911520717, 1442695041,
               -668265263, 2024631509, -1553913507, 1103515245)


def _mix32(h: torch.Tensor) -> torch.Tensor:
    """murmur3 fmix32 avalanche in wrapping signed int32."""
    h = h ^ ((h >> 16) & 0xFFFF)
    h = h * _MIX_C1
    h = h ^ ((h >> 13) & 0x7FFFF)
    h = h * _MIX_C2
    return h ^ ((h >> 16) & 0xFFFF)


class Hypernet(nn.Module):
    """Predicts an LLM embedding for every slot of a sampled vocabulary.

    Each slot's surface is MaxMatch-tokenized into LLM pieces t_1..t_len
    (left-aligned, at most surface_maxlen). With s the std of the LLM's
    embedding table and base the mean of the pieces' LLM embeddings:

        u   = [ladder ; pieces ; base / s]
        out = base + s * gate_z * down(silu(gate(u)) * up(u))

    ladder: hash embeddings of the prefixes t_1..t_n, n = 2..hash_max_order (in
    hash_num_subtables sub-tables each), concatenated to H dims; rungs past the
    piece count reuse prefix(len). pieces: a per-piece table gathered at every
    surface position. gate_z = int_gate_proj(z) for the per-tokenizer
    conditioning z (1 without conditioning). `down` and both tables are
    zero-init, so the prediction starts at the anchor `base`.

    Tied-embedding LLMs only: the prediction is both the input embedding and
    the classifier row.
    """

    def __init__(self, hn_cfg: HypernetConfig, init_embedding: torch.Tensor, int_emb_size: int = 0):
        super().__init__()
        self.hn_cfg = hn_cfg
        vocab_size, hidden_size = init_embedding.shape
        self.hidden_size = hidden_size
        self.surface_maxlen = hn_cfg.surface_maxlen
        self.hash_vocab_size = hn_cfg.hash_vocab_size
        self.max_order = hn_cfg.hash_max_order
        self.num_subtables = hn_cfg.hash_num_subtables
        if not 2 <= self.max_order <= self.surface_maxlen:
            raise ValueError(
                f"hash_max_order ({self.max_order}) must be in [2, surface_maxlen ({self.surface_maxlen})]"
            )
        self.num_rungs = (self.max_order - 1) * self.num_subtables
        if hidden_size % self.num_rungs != 0:
            raise ValueError(
                f"(hash_max_order - 1) * hash_num_subtables ({self.num_rungs}) must divide hidden_size ({hidden_size})"
            )
        if self.num_rungs > len(_HASH_SALTS):
            raise ValueError(f"{self.num_rungs} rungs exceed the {len(_HASH_SALTS)} hash salts")
        self.hash_dim = hidden_size // self.num_rungs

        # Construction order fixes the global-RNG draws of the init; keep it.
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            self.embedding.weight.copy_(init_embedding.to(self.embedding.weight.dtype))
        # All rungs share one table, offset by rung index: a single fused gather.
        self.hash_embedding = nn.Embedding(self.num_rungs * self.hash_vocab_size, self.hash_dim)
        nn.init.zeros_(self.hash_embedding.weight)
        self.piece_embedding = nn.Embedding(vocab_size, self.hash_dim)
        nn.init.zeros_(self.piece_embedding.weight)

        # Optional callables set by the RL scorer to pin the sharding of the gather
        # outputs ([K, V, ...] lane layout) and of the hash table (replicated).
        self.activation_constraint = None
        self.table_constraint = None

        self.use_int_embedding = hn_cfg.use_int_embedding
        if self.use_int_embedding:
            assert int_emb_size > 0, "int_embedding_kind != 'none' requires int_emb_size > 0"
            self.int_gate_proj = nn.Linear(int_emb_size, hidden_size, bias=False)
            nn.init.normal_(self.int_gate_proj.weight)

        in_dim = hidden_size + self.surface_maxlen * self.hash_dim + hidden_size
        block = nn.Module()
        block.gate = nn.Linear(in_dim, hidden_size, bias=False)
        block.up = nn.Linear(in_dim, hidden_size, bias=False)
        block.down = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.zeros_(block.down.weight)
        # A one-element list so the parameter names (hash_mlp.0.*) match the checkpoints.
        self.hash_mlp = nn.ModuleList([block])
        self.anchor_scale = float(self.embedding.weight.detach().float().std())

    def _rung_indices(self, hn_ids, hn_mask) -> torch.Tensor:
        """[K, V, L] piece ids -> [K, V, R] rows of the fused table; rung(n, s) = (n-2)*S + s."""
        ids = hn_ids.to(torch.int32)
        V = self.hash_vocab_size
        power_of_two = V & (V - 1) == 0

        acc = _mix32(ids[..., 0])
        out = []
        for n in range(2, self.max_order + 1):
            # Past the piece count the accumulator freezes at prefix(len).
            extended = _mix32(acc * _COMBINE_C + ids[..., n - 1])
            acc = torch.where(hn_mask[..., n - 1], extended, acc)
            for s in range(self.num_subtables):
                rung = (n - 2) * self.num_subtables + s
                h = _mix32(acc ^ _HASH_SALTS[rung])
                bucket = (h & (V - 1)) if power_of_two else (h & 0x7FFFFFFF) % V
                out.append(bucket + rung * V)
        return torch.stack(out, dim=-1)

    def _gather(self, table, ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(ids, table) if isinstance(table, torch.Tensor) else table(ids)
        if self.activation_constraint is not None:
            out = self.activation_constraint(out)
        return out

    def forward(
        self,
        input_ids: torch.Tensor,       # [K, V, L] (or [V, L]) left-aligned MaxMatch piece ids
        attention_mask: torch.Tensor,  # same shape, bool
        int_embedding: torch.Tensor | None = None,  # [K, D] (or [D])
    ) -> torch.Tensor:                 # [K, V, H] (or [V, H])
        squeeze = input_ids.dim() == 2
        hn_ids, hn_mask = input_ids, attention_mask
        if squeeze:
            hn_ids, hn_mask = hn_ids.unsqueeze(0), hn_mask.unsqueeze(0)
            if int_embedding is not None:
                int_embedding = int_embedding.unsqueeze(0)
        valid_slot = hn_mask.any(dim=-1)  # [K, V]
        K, V, L = hn_ids.shape
        assert L == self.surface_maxlen, f"Expected L={self.surface_maxlen}, got {L}"
        H = self.hidden_size
        mask_f = hn_mask.to(self.embedding.weight.dtype)

        # Anchor: mean of the pieces' rows, one [K, V, H] gather per position (a
        # single [K, V*L, H] gather would materialize L x the output).
        summed = None
        for l in range(L):
            term = self._gather(self.embedding, hn_ids[:, :, l].long()) * mask_f[:, :, l].unsqueeze(-1)
            summed = term if summed is None else summed + term
        base = summed / mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)  # [K, V, H]

        table = self.hash_embedding.weight
        if self.table_constraint is not None:
            table = self.table_constraint(table)
        rungs = self._gather(table, self._rung_indices(hn_ids, hn_mask).reshape(K, V * self.num_rungs))
        # A single-piece surface is an LLM token: no ladder.
        rungs = rungs.reshape(K, V, self.num_rungs * self.hash_dim) * mask_f[..., 1:2]

        pieces = torch.cat(
            [self._gather(self.piece_embedding, hn_ids[:, :, l].long()) * mask_f[:, :, l:l + 1] for l in range(L)],
            dim=-1,
        )  # [K, V, L*d]

        s = self.anchor_scale
        block = self.hash_mlp[0]
        u = torch.cat([rungs, pieces, base / s], dim=-1)
        delta = block.down(F.silu(block.gate(u)) * block.up(u))  # [K, V, H]
        if self.use_int_embedding and int_embedding is not None:
            delta = delta * self.int_gate_proj(int_embedding.to(base.dtype)).view(K, 1, H)
        predicted = base + delta * s

        # Padding slots get the (detached) mean source embedding: in-distribution, untrained.
        fallback = self.embedding.weight.mean(dim=0).detach().to(predicted.dtype)
        predicted = torch.where(valid_slot.unsqueeze(-1), predicted, fallback)
        return predicted.squeeze(0) if squeeze else predicted
