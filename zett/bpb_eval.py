"""The RL scorer: hypernet + LLM over K realized tokenizations at once.

``BpbScorer`` MaxMatch-packs the decoded tokenizer dicts, predicts their embeddings
with the hypernet, runs one batched LLM forward over ``[K*B, S, H]`` and returns
per-tokenizer losses, bits per byte and per-token NLLs; ``score_and_train_per_token``
also accumulates the next-token-CE (and ALM) gradient of the hypernet and LLM.
"""

from __future__ import annotations

import dataclasses

import jax
import numpy as np
import optax
import torch
from jax.sharding import NamedSharding, PartitionSpec as P
from torchax.interop import call_jax, jax_jit, jax_value_and_grad

from int.metrics import capacity_report
from int.sharding import to_host
from zett.lora import LORA_B_SUFFIX, LORA_SUFFIXES, lora_scale
from zett.losses import alm_main_path_loss, chunked_lm_logp, chunked_lm_loss, lm_target_mask, masked_mean
from zett.maxmatch import build_orig_vocab_lookup, build_rust_matcher, match_dense
from zett.model import Hypernet
from zett.precision import cast_floating, resolve_compute_dtype
from zett.sampler import ALM_FIELD_NAMES, HN_FIELD_NAMES, TokenizerBatch
from zett.sharding import (
    constrain_data_fsdp,
    constrain_fsdp_first_axis,
    constrain_replicated,
    make_fsdp_sharded_weights,
    put_replicated,
    shard_fsdp_first_axis,
)

# Length of the tuple _per_tok_eval returns.
NUM_OUTPUTS = 9


def marker_byte_offset(text: str, marker: str) -> int:
    """Byte offset just past the single occurrence of ``marker`` in ``text``."""
    text_b, marker_b = text.encode("utf-8"), marker.encode("utf-8")
    count = text_b.count(marker_b)
    if count != 1:
        raise ValueError(f"loss-mask marker {marker!r} must occur exactly once per text; "
                         f"found {count} in {text[:80]!r}...")
    return text_b.find(marker_b) + len(marker_b)


def materialize_batches(item, env, mesh) -> list[TokenizerBatch]:
    """Decoded (and packed) numpy dicts -> device ``TokenizerBatch``es.

    Small text-batch-axis fields go replicated; the vocab-axis hypernet inputs are
    sharded on their first axis."""
    out = []
    for d in item:
        kwargs = {
            "input_ids": put_replicated(d["input_ids"], mesh),
            "attention_mask": put_replicated(d["attention_mask"], mesh),
            "labels": put_replicated(d["labels"] if "labels" in d else d["input_ids"].astype(np.int64), mesh),
        }
        kwargs.update({name: shard_fsdp_first_axis(d[name], mesh) for name in HN_FIELD_NAMES})
        for name in ("int_embed", "reward_keep_mask", "ce_keep_mask", *ALM_FIELD_NAMES):
            if name in d:
                kwargs[name] = put_replicated(d[name], mesh)
        out.append(TokenizerBatch(**kwargs))
    return out


@dataclasses.dataclass
class BpbScorer:
    config: object
    env: object
    mesh: object
    hn: Hypernet
    hn_weights: dict
    llm_weights: dict
    llm_forward_hidden: object
    embed_key: str
    lm_head_key: str
    hidden_size: int
    compute_dtype: object
    use_int_embedding: bool
    # Mesh axes of the per-tokenizer K axis (IntTPUSampler.k_axes).
    k_axes: tuple = ("data",)

    def __post_init__(self):
        # Pin the hash gathers to the lane layout (else they inherit the tables'
        # sharding and replicate K) and gather from a replicated table.
        self.hn.activation_constraint = lambda t: constrain_data_fsdp(t, self.mesh, 1, k_axes=self.k_axes)
        self.hn.table_constraint = lambda w: constrain_replicated(w, self.mesh)
        self.matcher = None
        self.last_pack_metrics: dict = {}
        self.jeval_forward = None
        self.ce_optimizer = None
        self.ce_opt_state = None
        self.ce_trainable = {}  # fp32 masters {"hn": ..., "llm": ...}
        self.ce_llm_const = {}  # LLM weights held fixed (embeddings, buffers, LoRA base)
        self.llm_lora_scale = None  # None = full fine-tuning
        self.ce_grad_accum = None
        self.ce_accum_count = 0
        self.jce_grad = None
        self.jce_accum = None
        self.jce_apply = None

    def constrain(self, x, fsdp_axis=1):
        return constrain_data_fsdp(x, self.mesh, fsdp_axis, k_axes=self.k_axes)

    def forward_hidden(self, weights, llm_weights, batch):
        """``(hidden [K, B, S, H], classifier [K, V, H])``."""
        hn_kwargs = {
            "input_ids": self.constrain(batch["hn_ids"]),
            "attention_mask": self.constrain(batch["hn_mask"]),
        }
        if self.use_int_embedding:
            hn_kwargs["int_embedding"] = self.constrain(batch["int_embed"], None)
        with jax.named_scope("hypernet_forward"):
            pred = torch.func.functional_call(self.hn, weights, kwargs=hn_kwargs)
        input_emb = self.constrain(pred)  # [K, V, H]; tied, so also the classifier
        input_ids = self.constrain(batch["input_ids"]).long()  # [K, B, S]
        K, B, S = input_ids.shape
        with jax.named_scope("embedding_lookup"):
            V = input_emb.shape[1]
            row_off = (torch.arange(K, device=input_ids.device) * V).view(K, 1)
            flat_idx = (input_ids.reshape(K, B * S) + row_off).reshape(K * B * S)
            inputs_embeds = input_emb.reshape(K * V, self.hidden_size).index_select(0, flat_idx)
        inputs_embeds = constrain_fsdp_first_axis(inputs_embeds.reshape(K * B, S, self.hidden_size), self.mesh)
        attn_flat = constrain_fsdp_first_axis(self.constrain(batch["attention_mask"]).reshape(K * B, S), self.mesh)
        with jax.named_scope("llm_forward"):
            hidden = self.llm_forward_hidden(llm_weights, None, None, attn_flat, inputs_embeds=inputs_embeds)
        return hidden.reshape(K, B, S, self.hidden_size), input_emb

    def per_tok_eval(self, weights, llm_weights, **batch):
        """``(loss, nats_sum, num_bytes, num_tokens, per_token_nats, scored_mask, mean_bpb,
        text_bpb, valid_text)``.

        The loss covers the CE region (``ce_keep_mask``), bpb the reward region
        (``reward_keep_mask``), both from one forward."""
        labels = batch["labels"]  # [K, B, S]
        attention_mask = batch["attention_mask"]
        ce_keep_mask = batch.get("ce_keep_mask")
        reward_keep_mask = batch.get("reward_keep_mask")
        hidden, classifier = self.forward_hidden(weights, llm_weights, batch)
        target_token_mask = batch["valid_slot"].to(torch.bool)  # [K, V]
        score_keep = ce_keep_mask
        if ce_keep_mask is not None and reward_keep_mask is not None:
            score_keep = ce_keep_mask.to(torch.bool) | reward_keep_mask.to(torch.bool)
        scored_mask = lm_target_mask(labels, attention_mask, target_token_mask, score_keep)
        with jax.named_scope("lm_loss"):
            per_token_nats = chunked_lm_loss(
                hidden, classifier, labels, self.config.ce_num_chunks, scored_mask, target_token_mask,
            )
        shift_mask_bool = lm_target_mask(labels, attention_mask, target_token_mask, ce_keep_mask)
        loss = masked_mean(per_token_nats, shift_mask_bool)
        shift_mask = shift_mask_bool.to(loss.dtype)
        byte_len = batch["token_byte_len"].to(loss.dtype)  # [K, V]
        K, V = labels.shape[0], int(byte_len.shape[-1])
        safe_labels = labels[:, :, 1:].long().clamp(0, V - 1)
        tok_bytes = torch.gather(byte_len, 1, safe_labels.reshape(K, -1)).reshape(safe_labels.shape)
        num_bytes = (tok_bytes * shift_mask).sum(dim=(1, 2))
        num_tokens = shift_mask.sum(dim=(1, 2))
        per_token_nats = torch.where(scored_mask, per_token_nats, torch.zeros_like(per_token_nats))
        nats_sum = (per_token_nats * shift_mask).sum(dim=(1, 2))
        if reward_keep_mask is None:
            reward_shift = shift_mask
        else:
            reward_shift = (scored_mask & reward_keep_mask[..., 1:].to(torch.bool)).to(loss.dtype)
        text_bytes = (tok_bytes * reward_shift).sum(dim=2)  # [K, B]
        text_nats = (per_token_nats * reward_shift).sum(dim=2)
        valid_text = text_bytes > 0
        text_bpb = torch.where(valid_text, text_nats / (text_bytes * float(np.log(2))), torch.zeros_like(text_nats))
        # Mean over texts with scored bytes (a reward region can fall out of the token budget).
        mean_bpb = text_bpb.sum(dim=1) / valid_text.to(text_bpb.dtype).sum(dim=1).clamp_min(1.0)
        return (loss, nats_sum, num_bytes, num_tokens, per_token_nats, shift_mask_bool, mean_bpb,
                text_bpb, valid_text)

    def stack_batches(self, tokenizer_batches):
        names = [*HN_FIELD_NAMES, "input_ids", "attention_mask", "labels"]
        if self.use_int_embedding:
            names.append("int_embed")
        for name in ("reward_keep_mask", "ce_keep_mask"):
            if getattr(tokenizer_batches[0], name, None) is not None:
                names.append(name)
        if tokenizer_batches[0].alm_align_ok is not None:
            names += list(ALM_FIELD_NAMES)
        return {name: torch.stack([getattr(tb, name) for tb in tokenizer_batches]) for name in names}

    def eval_forward(self, weights, llm_weights, tokenizer_batches):
        return self.per_tok_eval(
            cast_floating(weights, self.compute_dtype),
            cast_floating(llm_weights, self.compute_dtype),
            **self.stack_batches(tokenizer_batches),
        )

    def run_eval_forward(self, tokenizer_batches):
        if self.jeval_forward is None:
            # Host-read outputs: replicated on a pod, XLA's choice on one host.
            self.jeval_forward = jax_jit(self.eval_forward, kwargs_for_jax_jit={
                "in_shardings": tuple(self.shardings(t) for t in (
                    self.hn_weights, self.llm_weights, tokenizer_batches)),
                "out_shardings": self.host_read_shardings(NUM_OUTPUTS),
            })
        return self.jeval_forward(self.hn_weights, self.llm_weights, tokenizer_batches)

    def shardings(self, tree):
        return jax.tree.map(
            lambda x: self.env.t2j_iso(x).sharding if isinstance(x, torch.Tensor) else None,
            tree, is_leaf=lambda x: isinstance(x, torch.Tensor),
        )

    def host_read_shardings(self, n):
        if jax.process_count() == 1:
            return None
        rep = NamedSharding(self.mesh, P())
        return rep if n is None else tuple(rep for _ in range(n))

    def to_numpy(self, outputs):
        return tuple(np.asarray(jax.device_get(self.env.t2j_iso(t))) for t in outputs)

    def pack(self, decoded_dicts):
        """MaxMatch each decoded dict's surfaces in place (host only, thread-safe).

        ``last_pack_metrics`` reports the fraction of slots whose surface needed
        more than ``surface_maxlen`` pieces: the hypernet only sees their prefix."""
        if self.matcher is None:
            self.matcher = build_rust_matcher(build_orig_vocab_lookup(
                self.config.llm_name, self.config.hypernet.orig_vocab_max_token_bytes))
        per_tokenizer, stats = match_dense(
            self.matcher, decoded_dicts, out_len=self.config.hypernet.surface_maxlen,
            vocab_slots=int(self.config.vocab_size),
        )
        for d, fields in zip(decoded_dicts, per_tokenizer):
            d.update(fields)
            d.pop("surface_form_matrix", None)
            d.pop("surface_lengths", None)
        offered = max(stats["offered"], 1)
        self.last_pack_metrics = capacity_report(
            "hn_pack", dropped=float(stats["dropped"]), offered=float(offered),
            extras={"truncated_slot_fraction": stats["truncated"] / offered},
        )

    def score_forward_per_token(self, decoded_dicts):
        """The numpy ``per_tok_eval`` tuple of packed dicts; per-token arrays are
        ``[K, B, S-1]``, aligned with target positions ``1..S-1``."""
        return self.to_numpy(self.run_eval_forward(materialize_batches(decoded_dicts, self.env, self.mesh)))

    def score_forward_mean_bpb(self, decoded_dicts):
        """``(loss, nats_sum, num_bytes, num_tokens, mean_bpb, text_bpb, valid_text)``."""
        out = self.run_eval_forward(materialize_batches(decoded_dicts, self.env, self.mesh))
        return self.to_numpy(out[:4] + out[6:9])

    # Next-token-CE training of the hypernet and the LLM body. The LLM runs on
    # inputs_embeds and scores against the hypernet's classifier, so its own
    # embedding table gets no gradient and stays fixed.

    def partition_trainable(self):
        """Split the weights into fp32 trainable masters and fixed constants;
        returns ``ce_trainable``."""
        lora_rank = int(self.config.llm_lora_rank)
        if lora_rank > 0:
            # Sorted: this order becomes llm_weights' insertion order, which eager
            # per-leaf ops launch programs in, and must be the same on every pod host.
            lora_keys = sorted(k for k in self.llm_weights if k.endswith(LORA_SUFFIXES))
            llm_trainable = {k: self.llm_weights[k] for k in lora_keys}
            self.ce_llm_const = {k: v for k, v in self.llm_weights.items() if k not in llm_trainable}
            self.llm_lora_scale = lora_scale(lora_rank, float(self.config.llm_lora_alpha))
        else:
            llm_trainable, self.ce_llm_const = {}, {}
            for k, v in self.llm_weights.items():
                if k not in (self.embed_key, self.lm_head_key) and v.dtype in (torch.float32, torch.bfloat16,
                                                                                 torch.float16):
                    llm_trainable[k] = v.to(torch.float32)
                else:
                    self.ce_llm_const[k] = v
        self.ce_trainable = {"hn": self.hn_weights, "llm": llm_trainable}
        self.llm_weights = {**llm_trainable, **self.ce_llm_const}
        return self.ce_trainable

    def set_ce_optimizer(self, optimizer):
        """``score_and_train_per_token`` accumulates gradients; ``ce_apply_accumulated``
        steps ``optimizer`` on their mean."""
        self.ce_optimizer = optimizer
        self.ce_opt_state = call_jax(optimizer.init, self.ce_trainable)

    def writeback_trainable(self, trainable):
        self.hn_weights = trainable["hn"]
        self.llm_weights = {**trainable["llm"], **self.ce_llm_const}

    def teacher_logp(self, llm_weights, stacked):
        """``[K, B, Lt-1]`` logprobs of the pretrained LLM (LoRA deltas zeroed) on its own tokenization."""
        teacher = cast_floating({
            k: torch.zeros_like(v) if k.endswith(LORA_B_SUFFIX) else v for k, v in llm_weights.items()
        }, self.compute_dtype)
        embed = teacher[self.embed_key]
        ids = self.constrain(stacked["teacher_input_ids"])
        mask = self.constrain(stacked["teacher_attention_mask"])
        K, B, Lt = ids.shape
        flat_ids = constrain_fsdp_first_axis(ids.long().reshape(K * B, Lt), self.mesh)
        flat_mask = constrain_fsdp_first_axis(mask.reshape(K * B, Lt), self.mesh)
        with jax.named_scope("teacher_llm_forward"):
            hidden = self.llm_forward_hidden(teacher, embed, flat_ids, flat_mask)
        hidden = hidden.reshape(K, B, Lt, self.hidden_size)
        classifier = teacher.get(self.lm_head_key, embed)
        classifier = classifier.unsqueeze(0).expand(K, *classifier.shape)
        with jax.named_scope("teacher_logp"):
            return chunked_lm_logp(
                hidden, classifier, stacked["teacher_labels"].long(),
                self.config.ce_num_chunks, mask[:, :, 1:].to(torch.bool),
            )

    def ce_grad(self, trainable, llm_const, tbs):
        stacked = self.stack_batches(tbs)
        config = self.config
        teacher_lp = None
        if config.alm_enabled:
            teacher_lp = self.teacher_logp({**trainable["llm"], **llm_const}, stacked)

        def loss_fn(trainable):
            out = self.per_tok_eval(
                cast_floating(trainable["hn"], self.compute_dtype),
                cast_floating({**trainable["llm"], **llm_const}, self.compute_dtype),
                **stacked,
            )
            objective = 0.0
            if "lm" in config.losses:
                objective = objective + out[0].mean()
            if config.alm_enabled:
                # The student's main-path logp is -(per-token CE) of this same forward.
                alm_k = alm_main_path_loss(
                    -out[4], teacher_lp, stacked["alm_align_student"], stacked["alm_align_teacher"], out[5],
                )
                objective = objective + alm_k.mean()
            return objective, out

        (loss, aux), grads = jax_value_and_grad(loss_fn, kwargs_for_value_and_grad={"has_aux": True})(trainable)
        return aux, grads, loss

    def ce_apply(self, trainable, opt_state, grads, inv_count):
        if inv_count != 1.0:
            grads = jax.tree.map(lambda g: g * inv_count, grads)
        grad_sq = 0.0
        for sub in grads.values():
            for g in sub.values():
                grad_sq = grad_sq + (g.float() ** 2).sum()
        updates, new_opt_state = call_jax(self.ce_optimizer.update, grads, opt_state, trainable)
        return call_jax(optax.apply_updates, trainable, updates), new_opt_state, torch.sqrt(grad_sq)

    def score_and_train_per_token(self, decoded_dicts):
        """The ``score_forward_per_token`` tuple (at the pre-update weights) and
        ``(ce_loss, nan)``; the CE gradient is accumulated for ``ce_apply_accumulated``.
        ALM teacher fields ride under ``alm_fields`` and join the batch only here."""
        tbs = materialize_batches([{**d, **d.get("alm_fields", {})} for d in decoded_dicts], self.env, self.mesh)
        if self.jce_grad is None:
            trainable = self.shardings(self.ce_trainable)
            self.jce_grad = jax_jit(self.ce_grad, kwargs_for_jax_jit={
                "in_shardings": (trainable, self.shardings(self.ce_llm_const), self.shardings(tbs)),
                "out_shardings": (self.host_read_shardings(NUM_OUTPUTS), trainable, self.host_read_shardings(None)),
            })
            self.jce_accum = jax_jit(
                lambda acc, g: jax.tree.map(lambda a, b: a + b, acc, g),
                kwargs_for_jax_jit={
                    "donate_argnums": (0, 1),
                    "in_shardings": (trainable, trainable),
                    "out_shardings": trainable,
                },
            )
            opt = self.shardings(self.ce_opt_state)
            self.jce_apply = jax_jit(self.ce_apply, kwargs_for_jax_jit={
                "static_argnums": (3,),
                "donate_argnums": (0, 1),
                "in_shardings": (trainable, opt, trainable),
                "out_shardings": (trainable, opt, self.host_read_shardings(None)),
            })
        aux, grads, loss = self.jce_grad(self.ce_trainable, self.ce_llm_const, tbs)
        self.ce_grad_accum = grads if self.ce_grad_accum is None else self.jce_accum(self.ce_grad_accum, grads)
        self.ce_accum_count += 1
        return self.to_numpy(aux), (float(jax.device_get(self.env.t2j_iso(loss))), float("nan"))

    def ce_apply_accumulated(self) -> float:
        """One optimizer step on the mean accumulated gradient; returns its global norm."""
        if self.ce_grad_accum is None:
            raise RuntimeError("ce_apply_accumulated called with nothing accumulated")
        new_trainable, self.ce_opt_state, gradnorm = self.jce_apply(
            self.ce_trainable, self.ce_opt_state, self.ce_grad_accum, 1.0 / self.ce_accum_count,
        )
        self.ce_grad_accum = None
        self.ce_accum_count = 0
        self.ce_trainable = new_trainable
        self.writeback_trainable(new_trainable)
        return float(jax.device_get(self.env.t2j_iso(gradnorm)))


def hn_hash_metrics(hn_weights: dict, env) -> dict:
    """RMS of the hypernet's tables (and the fraction of their rows training has
    touched) and of its zero-init output map. The source table is a trainable copy
    of the LLM's embeddings, so its RMS is a drift gauge."""

    def scalar(t) -> float:
        return float(np.asarray(to_host(env.t2j_iso(t))))

    def rms(w) -> float:
        return scalar(w.float().pow(2).mean().sqrt())

    metrics = {"hn/source_table_rms": rms(hn_weights["embedding.weight"])}
    for key, prefix in (("hash_embedding.weight", "hn/table"), ("piece_embedding.weight", "hn/piece_table")):
        w = hn_weights[key].float()
        metrics[f"{prefix}_rms"] = rms(w)
        metrics[f"{prefix}_touched_frac"] = scalar((w != 0).any(dim=-1).float().mean())
    metrics["hn/mlp_down_rms"] = rms(hn_weights["hash_mlp.0.down.weight"])
    return metrics


def build_bpb_scorer(config, env, mesh, *, llm, int_sampler, k_axes=None) -> BpbScorer:
    """``llm`` is the tuple of ``zett.llm.load_llm`` (loaded on CPU); the hypernet is
    built fresh, anchored on the LLM's embeddings."""
    _, hidden_size, hf_model, embed_key, lm_head_key, llm_forward_hidden = llm
    use_int_embedding = config.hypernet.use_int_embedding
    hn = Hypernet(
        config.hypernet,
        hf_model.get_input_embeddings().weight.detach().clone(),
        int_emb_size=int_sampler.conditioning.dim if use_int_embedding else 0,
    )
    return BpbScorer(
        config=config,
        env=env,
        mesh=mesh,
        hn=hn,
        hn_weights=make_fsdp_sharded_weights(hn, mesh),
        llm_weights=make_fsdp_sharded_weights(hf_model, mesh),
        llm_forward_hidden=llm_forward_hidden,
        embed_key=embed_key,
        lm_head_key=lm_head_key,
        hidden_size=hidden_size,
        compute_dtype=resolve_compute_dtype(config.compute_dtype),
        use_int_embedding=use_int_embedding,
        k_axes=tuple(k_axes if k_axes is not None else int_sampler.k_axes),
    )
