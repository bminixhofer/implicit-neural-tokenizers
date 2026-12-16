from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from zett.lora import lora_scale, swap_lora_linears
from zett.scan import ScannedLayerStack


# Per-layer attributes the HF parent loop reads off each decoder layer (e.g.
# ``causal_mask_mapping[layer.attention_type]``); the proxies mirror them.
_PROXY_ATTRS = ("attention_type",)


class _ScannedLayerStackHost(nn.Module):
    """Owns the ``ScannedLayerStack``: collects the parent loop's per-layer calls
    and runs one scan on the last. A kwarg passed as the same object to every
    layer is a constant; one that varies is stacked into the scan inputs."""

    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.scanned = ScannedLayerStack(layers)
        self._n = len(layers)
        self._buf: dict | None = None

    def _step(self, idx: int, h: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if idx == 0:
            self._buf = {"h0": h, "args": [], "kwargs": []}
        self._buf["args"].append(args)
        self._buf["kwargs"].append(kwargs)
        if idx < self._n - 1:
            return h
        buf, self._buf = self._buf, None
        first_args = buf["args"][0]
        if any(v is not first_args[i] for a in buf["args"][1:] for i, v in enumerate(a)):
            raise NotImplementedError("positional args varying across the layer loop are not supported")
        const, per_iter = {}, {}
        for k in buf["kwargs"][0]:
            vals = [kw[k] for kw in buf["kwargs"]]
            if all(v is vals[0] for v in vals):
                const[k] = vals[0]
            elif isinstance(vals[0], tuple):
                per_iter[k] = tuple(torch.stack([v[i] for v in vals]) for i in range(len(vals[0])))
            else:
                per_iter[k] = torch.stack(vals)
        return self.scanned(buf["h0"], *first_args, _scan_xs=per_iter, **const)


class _LayerProxy(nn.Module):
    """Stands in for decoder layer ``idx`` in the parent's loop and forwards to the host."""

    def __init__(self, host: _ScannedLayerStackHost, idx: int, attrs: dict):
        super().__init__()
        object.__setattr__(self, "_host", host)  # not a submodule: params live under layers_host
        self._idx = idx
        for k, v in attrs.items():
            setattr(self, k, v)

    def forward(self, h, *args, **kwargs):
        return self._host._step(self._idx, h, *args, **kwargs)


def _module_weight_key(hf_model, module) -> str | None:
    for name, mod in hf_model.named_modules():
        if mod is module:
            return f"{name}.weight" if name else "weight"
    return None


def load_llm(
    name: str,
    lora_rank: int = 0,
    lora_targets: tuple[str, ...] = (),
    lora_alpha: float = 0.0,
    lora_seed: int = 0,
) -> tuple[Callable, int, AutoModelForCausalLM, str, str | None, Callable]:
    """Load a tied-embedding HF CausalLM (bf16, CPU) with its decoder layers scanned.

    Returns ``(llm_forward, hidden_size, hf_model, embed_key, lm_head_key,
    llm_forward_hidden)``. ``hf_model`` is a structural reference only; the
    forwards take their weights as an argument.

    * ``llm_forward(weights, pred_input_emb [V, H], input_ids [B, S],
      attention_mask [B, S]) -> logits [B, S, V]``, with ``pred_input_emb`` as
      both the embedding table and the classifier.
    * ``llm_forward_hidden(...)`` returns the post-norm hidden state [B, S, H]
      instead (the caller applies the classifier, chunked).
    * ``lora_rank > 0`` swaps the ``lora_targets`` linears of every decoder layer
      for ``LoRALinear`` (init seeded by ``lora_seed``) before stacking.
    """
    hf_model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cpu"
    )
    hf_model.config._attn_implementation = "sdpa"
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)
    if not getattr(hf_model.config, "tie_word_embeddings", False):
        raise NotImplementedError(f"{name} does not tie its embeddings; only tied LLMs are supported")

    # The parent's layer loop calls N proxies, which funnel into one scanned stack.
    base = hf_model.model
    base_prefix = "model."
    original_layers = list(base.layers)
    if lora_rank > 0:
        generator = torch.Generator().manual_seed(lora_seed)
        num_swapped = swap_lora_linears(
            original_layers, lora_targets, lora_rank, lora_scale(lora_rank, lora_alpha), generator
        )
        if num_swapped == 0:
            raise ValueError(f"lora_rank={lora_rank} but no module in {name} matched lora_targets={lora_targets!r}")
    host = _ScannedLayerStackHost(original_layers)
    proxies = [
        _LayerProxy(host, i, {a: getattr(layer, a) for a in _PROXY_ATTRS if hasattr(layer, a)})
        for i, layer in enumerate(original_layers)
    ]
    base.layers = nn.ModuleList(proxies)
    # Sibling submodule so the stacked params live at model.layers_host.scanned.params.*
    base.layers_host = host

    hidden_size = hf_model.config.hidden_size
    embed_key = _module_weight_key(hf_model, hf_model.get_input_embeddings())
    lm_head_key = _module_weight_key(hf_model, hf_model.get_output_embeddings())
    # The inputs_embeds path skips embed_tokens, which must therefore be a plain lookup.
    if type(hf_model.get_submodule(embed_key[: -len(".weight")])) is not nn.Embedding:
        raise NotImplementedError(f"{name}'s embedding module is not a plain nn.Embedding")

    def llm_forward(
        weights: dict[str, torch.Tensor],
        pred_input_emb: torch.Tensor,  # [V, H]
        input_ids: torch.Tensor,       # [B, S]
        attention_mask: torch.Tensor,  # [B, S]
    ) -> torch.Tensor:
        merged = dict(weights)
        pred_input_emb = pred_input_emb.to(torch.bfloat16)
        merged[embed_key] = pred_input_emb
        if lm_head_key is not None:
            merged[lm_head_key] = pred_input_emb
        out = torch.func.functional_call(
            hf_model, merged, args=(input_ids,), kwargs={"attention_mask": attention_mask, "use_cache": False},
        )
        return out.logits

    def llm_forward_hidden(
        weights: dict[str, torch.Tensor],
        pred_input_emb: torch.Tensor | None,  # [V, H]; ignored if inputs_embeds given
        input_ids: torch.Tensor | None,       # [B, S]; ignored if inputs_embeds given
        attention_mask: torch.Tensor,         # [B, S]
        inputs_embeds: torch.Tensor | None = None,  # [B, S, H]
        position_ids: torch.Tensor | None = None,   # [B, S]; None = 0..S-1
    ) -> torch.Tensor:
        """Post-norm last hidden state [B, S, H] of the base model (no lm_head).

        Either ``pred_input_emb`` replaces the embedding table and the model
        looks up ``input_ids``, or ``inputs_embeds`` is passed straight in (to
        batch K tokenizers with different tables through one forward).
        """
        merged = dict(weights)
        extra = {"attention_mask": attention_mask, "use_cache": False}
        if position_ids is not None:
            extra["position_ids"] = position_ids
        if inputs_embeds is None:
            merged[embed_key] = pred_input_emb.to(torch.bfloat16)
        base_weights = {k[len(base_prefix):]: v for k, v in merged.items() if k.startswith(base_prefix)}
        if inputs_embeds is not None:
            out = torch.func.functional_call(
                base, base_weights, kwargs={"inputs_embeds": inputs_embeds.to(torch.bfloat16), **extra}
            )
        else:
            out = torch.func.functional_call(base, base_weights, args=(input_ids,), kwargs=extra)
        return out.last_hidden_state

    return llm_forward, hidden_size, hf_model, embed_key, lm_head_key, llm_forward_hidden
