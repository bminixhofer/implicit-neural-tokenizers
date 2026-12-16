from __future__ import annotations

import jax
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchax import interop

from int.config import Config, ModelConfig
from int.layers import RMSNorm, Cache


# Recurrent-body copies per lax.scan iteration (fewer, larger iterations).
GRU_SCAN_UNROLL = 8


class GRUMixer(nn.Module):
    """Causal GRU with fused r/z/n gates in a projected state space of width
    `mixer_state_size`. Segment boundaries reset h."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        H = config.hidden_size
        D = config.mixer_state_size if config.mixer_state_size != -1 else H
        self.hidden_size = H
        self.state_size = D
        self.i_proj = nn.Linear(H, 3 * D, bias=False)
        self.h_proj = nn.Linear(D, 3 * D, bias=False)
        with torch.no_grad():
            for j in range(3):
                nn.init.orthogonal_(self.h_proj.weight[j * D : (j + 1) * D])
        self.o_proj = nn.Linear(D, H, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
        past_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """x: [B, C, S, H]. Returns (out, new_state); new_state only when past_state is given."""
        B, C, S, H = x.shape
        D = self.state_size
        N = B * C
        i_all = self.i_proj(x.reshape(N, S, H)).permute(1, 0, 2)  # [S, N, 3D]

        reset = x.new_zeros(N, S)
        if segment_ids is not None:
            seg_flat = segment_ids.reshape(N, S)
            reset[:, 1:] = (seg_flat[:, 1:] != seg_flat[:, :-1]).to(x.dtype)
        h = past_state.reshape(N, D) if past_state is not None else x.new_zeros(N, D)

        def step(h, xs):
            i_gates, reset_t = xs
            h = h * (1.0 - reset_t.unsqueeze(-1))
            ir, iz, in_ = i_gates.chunk(3, dim=-1)
            hr, hz, hn = self.h_proj(h).chunk(3, dim=-1)
            r_gate = torch.sigmoid(ir + hr)
            z_gate = torch.sigmoid(iz + hz)
            n_new = torch.tanh(in_ + r_gate * hn)
            h = (1.0 - z_gate) * n_new + z_gate * h
            return h, h

        scan = interop.torch_view(jax.lax.scan)
        h, outs = scan(step, h, (i_all, reset.transpose(0, 1)),
                       unroll=GRU_SCAN_UNROLL)
        out = self.o_proj(outs.permute(1, 0, 2).reshape(B, C, S, D))
        return out, (h.reshape(B, C, D) if past_state is not None else None)


class MLP(nn.Module):
    """SwiGLU MLP followed by the per-layer-embedding (PLE) block, which gates
    the shared embeddings on the residual stream after the MLP's write."""

    def __init__(self, hidden_size: int, ffn_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.w_up = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, hidden_size, bias=False)
        self.ple_emb_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.ple_gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.ple_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.ple_in_norm = RMSNorm(hidden_size)
        self.ple_emb_norm = RMSNorm(hidden_size)

    def forward(self, normed, per_layer_embeds, residual):
        """`normed` = mlp_norm(residual)."""
        mlp_out = self.w_down(F.silu(self.w_gate(normed)) * self.w_up(normed))
        ple_gate = self.ple_gate_proj(self.ple_in_norm(residual + mlp_out))
        ple_up = self.ple_emb_proj(self.ple_emb_norm(per_layer_embeds))
        return mlp_out + self.ple_proj(ple_up * F.silu(ple_gate))


class TransformerLayer(nn.Module):
    """Pre-norm layer: gated GRU mixer `linear_out(gru(n) * silu(linear_y(n)))`, then MLP + PLE."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        H = config.hidden_size
        self.mixer_norm = RMSNorm(H)
        self.mixer = GRUMixer(config)
        self.linear_y = nn.Linear(H, H, bias=False)
        self.linear_out = nn.Linear(H, H, bias=False)
        self.mlp_norm = RMSNorm(H)
        self.mlp = MLP(H, config.ffn_dim)

    def forward(self, x, per_layer_embeds, segment_ids=None, mixer_state=None):
        """Returns (x, new_mixer_state)."""
        normed = self.mixer_norm(x)
        y_branch = F.silu(self.linear_y(normed))
        mixer_out, new_state = self.mixer(normed, segment_ids=segment_ids, past_state=mixer_state)
        x = x + self.linear_out(mixer_out * y_branch)
        x = x + self.mlp(self.mlp_norm(x), per_layer_embeds, residual=x)
        return x, new_state


def standardize_tokenizer_table(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-dimension standardization of a tokenizer table [K, D] across tokenizers.

    The trunk consumes this; train.py fuses it into the saved table. clamp_min
    (not `var + eps`) keeps re-standardizing an already standardized table exact.
    """
    w = w.float()
    centered = w - w.mean(0, keepdim=True)
    var = centered.pow(2).mean(0, keepdim=True)
    return centered * torch.rsqrt(var.clamp_min(eps))


class VocabINT(nn.Module):
    """The trunk. Causal over trie paths; predicts next-byte edges and is-token."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(256, config.hidden_size)
        tok_emb_size = config.tok_emb_size if config.tok_emb_size != -1 else config.hidden_size
        self.tokenizer_embedding = nn.Embedding(config.num_tokenizers, tok_emb_size)
        self.tokenizer_in_proj = nn.Linear(tok_emb_size, config.hidden_size, bias=False)
        self.position_embedding = nn.Embedding(config.maxlen, config.hidden_size)
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.num_layers)])
        self.final_norm = RMSNorm(config.hidden_size)
        self.edge_head = nn.Linear(config.hidden_size, 256, bias=False)
        self.is_token_head = nn.Linear(config.hidden_size, 1, bias=False)
        if config.num_normalizers != -1:
            self.normalizer_head = nn.Linear(config.hidden_size, config.num_normalizers, bias=False)

    def forward(
        self,
        byte_ids: torch.Tensor,
        tokenizer_ids: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        tokenizer_embed: torch.Tensor | None = None,
        remat: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        byte_ids: [B, C, S]; exactly one of tokenizer_ids [B] or tokenizer_embed
        [B, tok_emb_size] (pre-projection). position_ids: [B, C, S] (default 0..S-1).
        With `cache` (BFS decode) the returned dict also holds the new cache.
        Each layer is rematerialized in training (`remat`, ignored with a cache).
        """
        assert (tokenizer_ids is None) != (tokenizer_embed is None), (
            "Exactly one of tokenizer_ids or tokenizer_embed must be provided"
        )
        B, C = byte_ids.shape[:2]
        N = B * C
        byte_embeds = self.embedding(byte_ids)  # [B, C, S, H]
        if position_ids is None:
            position_ids = torch.arange(byte_ids.shape[-1], device=byte_ids.device)
        pos_embeds = self.position_embedding(position_ids)
        if tokenizer_embed is not None:
            raw_tok = tokenizer_embed[:, None, None, :]
        else:
            raw_tok = self.tokenizer_embedding(tokenizer_ids)[:, None, None, :]
        tokenizer_embeds = self.tokenizer_in_proj(raw_tok)  # [B, 1, 1, H]

        x = byte_embeds + pos_embeds + tokenizer_embeds
        per_layer_embeds = pos_embeds + tokenizer_embeds + byte_embeds

        new_cache = Cache(torch.zeros_like(cache.packed), cache.layout) if cache is not None else None

        # No attention mask: the trunk is causal and padding is trailing, and
        # segment_ids isolates packed rows.
        for i, layer in enumerate(self.layers):
            if cache is None and remat:
                def run_layer(x, layer=layer):
                    return layer(x, per_layer_embeds, segment_ids=segment_ids)[0]
                x = interop.gradient_checkpoint(run_layer)(x)
            elif cache is None:
                x, _ = layer(x, per_layer_embeds, segment_ids=segment_ids)
            else:
                x, state = layer(x, per_layer_embeds, segment_ids=segment_ids,
                                 mixer_state=cache.get_mixer_state(i))
                new_cache.set_mixer_state(i, state.reshape(N, -1))

        if new_cache is not None and new_cache.needs_past_byte_ids():
            lo = cache.layout
            new_cache.packed[:, lo.byte_ids_start:lo.byte_ids_end] = \
                cache.packed[:, lo.byte_ids_start:lo.byte_ids_end]
            last_byte = byte_ids[:, :, -1].reshape(N)
            # In BFS all rows share the same trie depth.
            position = position_ids.reshape(-1)[0].to(torch.int32)
            new_cache.update_past_byte_ids(last_byte, position=position)

        trunk_hidden = x
        x = self.final_norm(x)
        result = {
            "edge_logits": self.config.logit_bias + self.edge_head(x),  # [B, C, S, 256]
            "is_token_logits": self.config.logit_bias + self.is_token_head(x).squeeze(-1),  # [B, C, S]
            "trunk_hidden_state": trunk_hidden,
            "last_hidden_state": x,
        }
        if cache is not None:
            result["cache"] = new_cache
        return result


class TokenizerINT(nn.Module):
    """The tok function: `score_head` on the shared trunk `vocab_int`.

    score_head outputs 1 + 2*ctx_dim channels per candidate token: s, u and
    v_tok, with psi = s + u . C(start) and C(start) = v_tok of the longest
    token ending at `start`. The v_tok block is zero-init (C = 0 at init).
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        tok_cfg = config.tok_function
        self.vocab_int = VocabINT(config.vocab)
        # Token-internal positions (< boundary_conv_kernel) index the shared position table.
        assert config.vocab.maxlen >= tok_cfg.boundary_conv_kernel
        head_out = 1 + max(0, tok_cfg.ctx_dim) * 2
        self.score_head = nn.Linear(config.vocab.hidden_size, head_out, bias=False)
        if tok_cfg.ctx_dim > 0:
            with torch.no_grad():
                self.score_head.weight[1 + tok_cfg.ctx_dim:].zero_()

    def forward(
        self,
        byte_ids: torch.Tensor,
        tokenizer_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        tokenizer_embed: torch.Tensor | None = None,
        remat: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Trunk forward over the packed candidate pool. Returns the fp32
        final_norm of the pre-norm features; the caller applies score_head in
        fp32 (CRF margins sit below bf16 resolution)."""
        out = self.vocab_int(
            byte_ids,
            tokenizer_ids=tokenizer_ids,
            segment_ids=segment_ids,
            position_ids=position_ids,
            tokenizer_embed=tokenizer_embed,
            remat=remat,
        )
        return {"last_hidden_state": self.vocab_int.final_norm(out["trunk_hidden_state"].float())}
