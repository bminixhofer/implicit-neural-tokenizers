"""Policy gradient on the INT weights (train_rl.py, rl_mode="policy_grad").

The vocabulary is sampled by the BFS at int_temperature, the segmentation by the
CRF at tok_temperature (0 = greedy, nothing to differentiate). Each sampled half
trains its own fp32 copy of the INT weights (vocabulary: trunk + edge/is-token
heads; tok function: trunk + score head) under its own Adam at pg_int_lr, on the
REINFORCE gradient adv * grad log p(action | z) with one advantage per lane.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
import torch.nn.functional as F
from jax.sharding import NamedSharding, PartitionSpec as P
from torchax.interop import call_jax, jax_view

import rust_utils
from int.crf import crf_span_nll
from int.host_decode import membership_band
from int.infer import _pack_vocab_rows
from int.sharding import to_global
from int.utils import LARGE_NEGATIVE
from zett.losses import log1mexp
from zett import special_tokens as special_lib
from zett.precision import cast_floating

# Never trained: the tokenizer table (the lane latent bypasses it) and the
# normalizer head (the normalizer is pinned to the reference's).
INT_FROZEN = ("vocab_int.tokenizer_embedding.weight", "vocab_int.normalizer_head.weight")
# Packed trie rows per forward of the vocabulary backward.
VOCAB_BATCH_SIZE = 2048


def vocab_sub(weights: dict) -> dict:
    return {k[len("vocab_int."):]: v for k, v in weights.items() if k.startswith("vocab_int.")}


def reach_log_norm(log_score: torch.Tensor, temperature: float) -> torch.Tensor:
    """log(q^(1/T) + (1-q)^(1/T)) for q = exp(log_score); 0 at T = 1."""
    if temperature == 1.0:
        return torch.zeros_like(log_score)
    safe = torch.minimum(log_score, torch.full_like(log_score, -1e-7))
    return torch.logaddexp(safe / float(temperature), log1mexp(safe) / float(temperature))


def tempered_decision_loglik(log_parent, log_prob, temperature: float):
    """(log p, log(1 - p)) of the BFS keeping a decision of probability exp(log_prob)
    below a node with path score exp(log_parent): p = reach(parent * prob) / reach(parent)
    (int.infer's keep_prob)."""
    log_keep = (
        log_prob / float(temperature)
        + reach_log_norm(log_parent, temperature)
        - reach_log_norm(log_parent + log_prob, temperature)
    )
    log_keep = torch.minimum(log_keep, torch.full_like(log_keep, -1e-7))
    return log_keep, log1mexp(log_keep)


def sampled_trie_nll(edge_logits, is_token_logits, batch: dict, temperature: float) -> torch.Tensor:
    """Summed NLL of the sampled BFS decisions in packed trie rows (rust build_vocab_pg_group):
    every edge and is-token decision of an owned node, each counted once."""
    token_targets = batch["is_token_labels"].bool()
    attention_mask = batch["attention_mask"].bool()
    segment_ids = batch["segment_ids"].to(torch.int32)
    position_ids = batch["position_ids"].to(torch.int32)
    log_p_edge = F.logsigmoid(edge_logits)
    log_p_token = F.logsigmoid(is_token_logits)

    # log path score: the selected incoming edges, summed within each segment.
    next_byte = batch["input_bytes"][:, 1:].to(torch.int64).clamp(min=0, max=255)
    incoming_selected = torch.gather(log_p_edge[:, :-1, :], -1, next_byte[..., None]).squeeze(-1)
    same_segment = attention_mask[:, 1:] & attention_mask[:, :-1] & (segment_ids[:, 1:] == segment_ids[:, :-1])
    incoming = F.pad(torch.where(same_segment, incoming_selected, torch.zeros_like(incoming_selected)), (1, 0))
    prefix = incoming.cumsum(dim=1)
    columns = torch.arange(edge_logits.shape[1], device=position_ids.device, dtype=torch.int32)[None, :]
    segment_start = columns - position_ids
    baseline = torch.gather(F.pad(prefix, (1, 0)), 1, segment_start.to(torch.int64))
    log_s = prefix - baseline

    # Every edge of an owned node scored as rejected, then the kept one swapped in.
    positive_edge, negative_edge = tempered_decision_loglik(log_s[..., None], log_p_edge, temperature)
    edge_mask = batch["edge_loss_mask"].bool()[..., None]
    edge_nll = -torch.where(edge_mask, negative_edge, torch.zeros_like(negative_edge)).sum(dim=-1)
    selected_positive = torch.gather(positive_edge[:, :-1, :], -1, next_byte[..., None]).squeeze(-1)
    selected_negative = torch.gather(negative_edge[:, :-1, :], -1, next_byte[..., None]).squeeze(-1)
    positive_mask = batch["positive_edge_mask"].bool()[:, :-1]
    replacement = torch.where(positive_mask, selected_positive - selected_negative,
                              torch.zeros_like(selected_positive))
    edge_nll = edge_nll - F.pad(replacement, (0, 1))

    positive_token, negative_token = tempered_decision_loglik(log_s, log_p_token, temperature)
    token_loglik = torch.where(token_targets, positive_token, negative_token)
    token_nll = -torch.where(batch["token_loss_mask"].bool(), token_loglik, torch.zeros_like(token_loglik))
    return (edge_nll + token_nll).sum()


def sampled_segmentation_nll(psi, valid, text_len, gold_end, gold_band, gold_valid, temperature: float):
    """NLL [M] of each sampled segmentation's kept span under the psi / T CRF."""
    return call_jax(
        crf_span_nll, psi.float() / float(temperature), valid, text_len.to(torch.int32),
        gold_end.to(torch.int32), gold_band.to(torch.int32), gold_valid,
    )


def gold_path(input_ids, attention_mask, token_lengths, byte_offset):
    """(end, band, valid) [B, T] of a decoded path; ends are offset by byte_offset [B]."""
    valid = np.asarray(attention_mask, dtype=bool)
    token_lengths = np.asarray(token_lengths, dtype=np.int32)
    lengths = token_lengths[np.clip(np.asarray(input_ids), 0, token_lengths.shape[0] - 1)]
    lengths = np.where(valid, lengths, 0)
    end = np.cumsum(lengths, axis=1, dtype=np.int32) + np.asarray(byte_offset, dtype=np.int32)[:, None]
    return np.where(valid, end, 0).astype(np.int32, copy=False), lengths, valid


def compact_membership_rows(text_bytes, text_len, token_bytes, token_lengths, N: int, L: int):
    """The decode's membership band, compacted to the tokens occurring in the batch.

    Returns (match_c [B, N, L] compact ids (-1 = no edge), comp_bytes, comp_lengths,
    n_tokens, ids) with ids the kept tokens' ids in the given vocabulary.
    """
    token_bytes = np.asarray(token_bytes)
    token_lengths = np.asarray(token_lengths, dtype=np.int32)
    _, match = membership_band(text_bytes, text_len, token_bytes, token_lengths, int(token_bytes.shape[0]), N, L)
    uniq = np.unique(match[match >= 0]).astype(np.int64)
    if uniq.size == 0:
        uniq = np.zeros((1,), np.int64)
    match_c = np.where(match >= 0, np.searchsorted(uniq, match.clip(min=0)).astype(np.int32), np.int32(-1))
    return (match_c, np.ascontiguousarray(token_bytes[uniq]), np.ascontiguousarray(token_lengths[uniq]),
            int(uniq.size), uniq)


def pow2(n) -> int:
    return 1 << (max(int(n), 1) - 1).bit_length()


def tok_pg_batch(decoded_rows, fwd_rows, *, band: int, num_special: int) -> dict:
    """Host batch of the segmentation backward: one lane's segment rows stacked along the
    text axis, the membership band compacted to the batch's tokens, and those tokens
    packed into scoring rows. Sizes are padded to powers of two (each shape compiles)."""
    K = len(decoded_rows[0])
    text_len = np.concatenate([np.asarray(f["text_len_np"]) for f in fwd_rows], axis=1)   # [K, T]
    width = max(f["text_bytes_np"].shape[2] for f in fwd_rows)
    N = min(width, max(band, pow2(text_len.max(initial=1))))
    text_bytes = np.zeros((K, text_len.shape[1], N), dtype=fwd_rows[0]["text_bytes_np"].dtype)
    col = 0
    for f in fwd_rows:
        tb = np.asarray(f["text_bytes_np"])
        w = min(N, tb.shape[2])
        text_bytes[:, col:col + tb.shape[1], :w] = tb[:, :, :w]
        col += tb.shape[1]
    gold_end, gold_band, gold_valid = (
        np.concatenate([np.stack([np.asarray(d[key]) for d in rows]) for rows in decoded_rows], axis=1)
        for key in ("gold_end", "gold_band", "gold_valid")
    )                                                                                    # [K, T, block]
    # A decode keeps a prefix or a suffix of the sampled path.
    span_start = np.where(gold_valid, gold_end - gold_band, N).min(axis=2)
    span_end = np.where(gold_valid, gold_end, 0).max(axis=2)
    if (gold_valid.any(axis=2) & (span_start != 0) & (span_end != text_len)).any():
        raise ValueError("sampled CRF path endpoints disagree with the decoded byte window")
    per = [
        compact_membership_rows(text_bytes[k], text_len[k], decoded_rows[0][k]["decode_token_bytes"],
                                decoded_rows[0][k]["decode_token_lengths"], N, band)
        for k in range(K)
    ]
    S_pad = pow2(max(p[3] for p in per))
    rows = [_pack_vocab_rows(p[1], p[2], p[3], p[1].shape[1]) for p in per]
    R_pad = pow2(max(r[0].shape[0] for r in rows))

    def pad_rows(a):
        return np.pad(a, ((0, R_pad - a.shape[0]), (0, 0)))

    def pad_tokens(a):
        return np.pad(a, (0, S_pad - a.shape[0]))

    return {
        "text_len": text_len,
        "match": np.stack([p[0] for p in per]),                 # [K, T, N, L]
        "row_bytes": np.stack([pad_rows(r[0]) for r in rows]),  # [K, R, C]
        "row_seg": np.stack([pad_rows(r[1]) for r in rows]),
        "row_pos": np.stack([pad_rows(r[2]) for r in rows]),
        "gather": np.stack([pad_tokens(r[3]) for r in rows]),   # [K, S]
        # Reserved specials (ids 0..S-1) are scored as the decode scores them.
        "special": np.stack([pad_tokens(p[4] < num_special) for p in per]),
        "gold_end": gold_end,
        "gold_band": gold_band,
        "gold_valid": gold_valid,
    }


def vocab_pg_batch(raw_rows, *, maxlen: int, max_depth: int) -> dict:
    """Host batch of the vocabulary backward: each lane's raw BFS emission as packed trie rows."""
    return rust_utils.build_vocab_pg_group(
        [d["bfs_token_bytes"] for d in raw_rows],
        [d["bfs_token_lengths"] for d in raw_rows],
        [int(d["bfs_token_lengths"].shape[0]) for d in raw_rows],
        maxlen, max_depth, VOCAB_BATCH_SIZE,
    )


class IntPolicyGradient:
    """The per-half INT weight copies, their optimizers and the REINFORCE backward."""

    def __init__(self, config, sampler, env, mesh, compute_dtype, num_lanes: int):
        self.config = config
        self.sampler = sampler
        self.mesh = mesh
        self.k_axes = sampler.k_axes
        self.num_lanes = num_lanes
        self.train_vocab = config.int_temperature > 0
        self.train_tok = config.tok_temperature > 0
        int_cfg = sampler.int_cfg
        assert config.int_max_depth <= int_cfg.vocab.maxlen, "the trie backward needs int_max_depth <= vocab.maxlen"
        assert all(k.startswith("vocab_int.") or k == "score_head.weight" for k in sampler.int_weights)
        # The tok function reads its own copy of the trunk from the first reconstruction on.
        sampler.set_tok_vocab_weights(dict(sampler.vocab_weights))
        self.orig_dtype = {k: jnp.asarray(v).dtype for k, v in sampler.int_weights.items()}

        warmup, total = config.warmup_steps, config.num_steps
        self.lr_schedule = optax.join_schedules(
            [optax.linear_schedule(0.0, config.pg_int_lr, warmup),
             optax.linear_schedule(config.pg_int_lr, 0.0, max(total - warmup, 1))],
            boundaries=[warmup],
        )
        optimizer = optax.adam(learning_rate=self.lr_schedule)
        if config.max_grad_norm > 0:
            optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), optimizer)

        def opt_step(grad_sum, opt_state, master):
            grad = jax.tree_util.tree_map(lambda g: g / num_lanes, grad_sum)
            updates, opt_state = optimizer.update(grad, opt_state, master)
            gsq = jnp.zeros((), jnp.float32)
            for g in grad.values():
                gsq = gsq + (g.astype(jnp.float32) ** 2).sum()
            return optax.apply_updates(master, updates), opt_state, jnp.sqrt(gsq)

        self.opt_step = jax.jit(opt_step, donate_argnums=(1,))
        self.masters, self.opt_states = {}, {}
        for half, trained in (("vocab", self.train_vocab), ("tok", self.train_tok)):
            if not trained:
                continue
            # The score head belongs to the tok half: nothing else reads it.
            self.masters[half] = {
                k: jnp.asarray(v, dtype=jnp.float32) for k, v in sampler.int_weights.items()
                if k not in INT_FROZEN and (k.startswith("vocab_int.") or half == "tok")
            }
            self.opt_states[half] = optimizer.init(self.masters[half])
            count = sum(int(np.prod(v.shape)) for v in self.masters[half].values())
            print(f"policy gradient: the {half} half trains its own {count:,} INT weights (lr={config.pg_int_lr})")
        self.grad_sum: dict = {}
        self.grad_norm: dict = {}

        frozen = cast_floating({k: env.j2t_iso(sampler.int_weights[k]) for k in INT_FROZEN}, compute_dtype)
        int_model = sampler.int_model
        special_bias = float(config.int_special_token_bias or 0.0)
        ctx_dim = max(0, int(int_cfg.tok_function.ctx_dim))
        replicated = NamedSharding(mesh, P())

        def lanes_sharded(tree):
            return jax.tree_util.tree_map(
                lambda x: jax.lax.with_sharding_constraint(x, self.k_sharding(x.ndim)), tree)

        def tok_lane_nll(params, tet, tok):
            """Summed CRF NLL of one lane's sampled segmentations; recomputes the BFS readout
            (which comes out of a while_loop and carries no gradient)."""
            tw = {**frozen, **{k: v.to(compute_dtype) for k, v in params.items()}}
            B, N, L = tok["match"].shape
            R, C = tok["row_bytes"].shape
            out = torch.func.functional_call(int_model, tw, args=(), kwargs={
                "byte_ids": tok["row_bytes"].to(torch.int32)[:, None, :],
                "segment_ids": tok["row_seg"].to(torch.int32)[:, None, :],
                "position_ids": tok["row_pos"].to(torch.int32)[:, None, :],
                "tokenizer_embed": tet.to(compute_dtype)[None, :].expand(R, tet.shape[0]),
                "remat": True,
            })
            readout = (out["last_hidden_state"].float() @ params["score_head.weight"].T)[:, 0, :, :]
            sel = readout.reshape(R * C, readout.shape[-1])[tok["gather"].to(torch.int64)]
            # Specials: zero readout plus the score bias, as in decode.
            special = tok["special"].to(sel.dtype)
            sel = sel * (1.0 - special)[:, None]
            s = sel[:, 0] + special_bias * special
            match = tok["match"].to(torch.int64)
            valid = match >= 0
            mid = match.clamp(min=0)

            def gather_rows(t, idx):
                # index_select: advanced indexing of a torchax View crashes.
                return torch.index_select(t, 0, idx.reshape(-1)).reshape(*idx.shape, *t.shape[1:])

            if ctx_dim > 0:
                u, v = sel[:, 1:1 + ctx_dim], sel[:, 1 + ctx_dim:1 + 2 * ctx_dim]
                # C at boundary b = v_tok of the longest edge ending at b (0 if none).
                span = torch.where(valid, torch.arange(1, L + 1, device=match.device)[None, None, :],
                                   torch.zeros_like(match))
                longest = torch.gather(mid, -1, span.argmax(dim=-1)[..., None])[..., 0]
                ctx = gather_rows(v, longest) * valid.any(dim=-1)[..., None].to(v.dtype)
                ctx = torch.cat([ctx.new_zeros(B, 1, ctx_dim), ctx], dim=1)        # [B, N+1, d]
                start = (torch.arange(N, device=match.device)[:, None]
                         - torch.arange(L, device=match.device)[None, :]).clamp(min=0)
                psi = gather_rows(s, mid) + (gather_rows(u, mid) * ctx[:, start, :]).sum(-1)
            else:
                psi = gather_rows(s, mid)
            psi = torch.where(valid, psi, torch.full_like(psi, LARGE_NEGATIVE)).float()
            return sampled_segmentation_nll(psi, valid, tok["text_len"], tok["gold_end"], tok["gold_band"],
                                            tok["gold_valid"], config.tok_temperature).sum()

        def vocab_batch_nll(params, tev_rows, batch):
            vw = {**vocab_sub(frozen), **{k: v.to(compute_dtype) for k, v in vocab_sub(params).items()}}
            out = torch.func.functional_call(int_model.vocab_int, vw, args=(
                batch["input_bytes"].to(torch.int32)[:, None, :],), kwargs={
                "tokenizer_embed": tev_rows.to(compute_dtype),
                "segment_ids": batch["segment_ids"].to(torch.int32)[:, None, :],
                "position_ids": batch["position_ids"].to(torch.int32)[:, None, :],
            })
            return sampled_trie_nll(out["edge_logits"].float()[:, 0, :, :],
                                    out["is_token_logits"].float()[:, 0, :], batch, config.int_temperature)

        tok_lane_nll_jv = jax_view(tok_lane_nll)

        def tok_grad(params, z, tok, adv):
            z, tok, adv = lanes_sharded((z, tok, adv))

            def loss(params):
                nll = jax.vmap(lambda tet, tok_k: tok_lane_nll_jv(params, tet, tok_k))(z, tok)   # [K]
                return (adv * nll).sum(), nll

            (_, nll), grad = jax.value_and_grad(loss, has_aux=True)(params)
            return nll, grad

        vocab_batch_vg = jax.value_and_grad(jax_view(vocab_batch_nll))

        def vocab_lane_grad(params, tev, chunks, n_real, adv):
            rows = chunks["input_bytes"].shape[1]

            def body(i, state):
                nll_sum, grad = state
                nll, g = vocab_batch_vg(params, jnp.broadcast_to(tev[None, :], (rows, tev.shape[0])),
                                        jax.tree_util.tree_map(lambda x: x[i], chunks))
                return nll_sum + nll, jax.tree_util.tree_map(jnp.add, grad, g)

            nll, grad = jax.lax.fori_loop(
                0, n_real, body, (jnp.zeros((), jnp.float32), jax.tree_util.tree_map(jnp.zeros_like, params)))
            # The advantage goes in per lane: the lanes are summed below.
            return nll, jax.tree_util.tree_map(lambda g: adv * g, grad)

        def vocab_grad(params, z, chunks, n_real, adv):
            z, chunks, n_real, adv = lanes_sharded((z, chunks, n_real, adv))
            nll, grad = jax.vmap(vocab_lane_grad, in_axes=(None, 0, 0, 0, 0))(params, z, chunks, n_real, adv)
            return nll, jax.tree_util.tree_map(lambda g: g.sum(0), grad)

        def replicated_like(tree):
            return jax.tree_util.tree_map(lambda _: replicated, tree)

        if self.train_tok:
            self.tok_grad = jax.jit(tok_grad, out_shardings=(replicated, replicated_like(self.masters["tok"])))
        if self.train_vocab:
            self.vocab_grad = jax.jit(vocab_grad, out_shardings=(replicated, replicated_like(self.masters["vocab"])))

    def k_sharding(self, ndim: int) -> NamedSharding:
        if ndim == 0:
            return NamedSharding(self.mesh, P())
        k = self.k_axes if len(self.k_axes) > 1 else self.k_axes[0]
        return NamedSharding(self.mesh, P(k, *([None] * (ndim - 1))))

    def put_lanes(self, x):
        x = np.asarray(x)
        return to_global(x, self.k_sharding(x.ndim))

    def host_batch(self, decoded_rows, fwd_rows) -> dict:
        """The sampled actions of one group, from its per-segment decode rows."""
        out = {"vocab": None, "tok": None}
        if self.train_vocab:
            out["vocab"] = vocab_pg_batch(decoded_rows[0], maxlen=self.sampler.int_cfg.vocab.maxlen,
                                          max_depth=self.config.int_max_depth)
        if self.train_tok:
            out["tok"] = tok_pg_batch(decoded_rows, fwd_rows,
                                      band=int(self.sampler.int_cfg.tok_function.boundary_conv_kernel),
                                      num_special=special_lib.num_special(self.config))
        return out

    def backward(self, batch: dict, z: np.ndarray, adv: np.ndarray, metrics: dict) -> None:
        """Accumulate one group's adv-weighted gradient; writes pg/* into `metrics`."""
        z_dev, adv_dev = self.put_lanes(z), self.put_lanes(adv)
        grads = {}
        if self.train_vocab:
            vb = batch["vocab"]
            chunks = {f: self.put_lanes(v) for f, v in vb["chunks"].items()}
            nll, grads["vocab"] = self.vocab_grad(self.masters["vocab"], z_dev, chunks,
                                                  self.put_lanes(vb["n_real_batches"]), adv_dev)
            nll = np.asarray(nll, dtype=np.float32)
            decisions = (vb["chunks"]["edge_loss_mask"].sum(axis=(1, 2, 3), dtype=np.int64) * 256.0
                         + vb["chunks"]["token_loss_mask"].sum(axis=(1, 2, 3), dtype=np.int64))
            metrics["pg/vocab_nll"] = float(nll.mean())
            metrics["pg/vocab_nll_per_decision"] = float((nll / np.maximum(decisions, 1.0)).mean())
        if self.train_tok:
            tb = batch["tok"]
            nll, grads["tok"] = self.tok_grad(self.masters["tok"], z_dev,
                                              {f: self.put_lanes(v) for f, v in tb.items()}, adv_dev)
            nll = np.asarray(nll, dtype=np.float32)
            metrics["pg/tok_nll_per_text"] = float(nll.mean() / tb["text_len"].shape[1])
            metrics["pg/tok_nll_per_token"] = float(nll.sum() / max(int(tb["gold_valid"].sum()), 1))
        for half, g in grads.items():
            self.grad_sum[half] = g if half not in self.grad_sum else jax.tree_util.tree_map(
                jnp.add, self.grad_sum[half], g)

    def apply(self) -> None:
        """One Adam step per half on the step's summed gradient (mean over its lanes), then
        the new weights go to the sampler so the next rollouts are on-policy."""
        for half, grad_sum in self.grad_sum.items():
            self.masters[half], self.opt_states[half], norm = self.opt_step(
                grad_sum, self.opt_states[half], self.masters[half])
            self.grad_norm[half] = float(norm)
            cast = {k: jnp.asarray(v, dtype=self.orig_dtype[k]) for k, v in self.masters[half].items()}
            s = self.sampler
            if half == "vocab":
                s.int_weights = {**s.int_weights, **cast}
                s.vocab_weights = vocab_sub(s.int_weights)
            else:
                s.int_weights = {**s.int_weights, "score_head.weight": cast["score_head.weight"]}
                s.set_tok_vocab_weights({**s.tok_vocab_weights, **vocab_sub(cast)})
        self.grad_sum = {}

    def metrics(self, step: int) -> dict:
        out = {f"policy/int_{half}_grad_norm": v for half, v in self.grad_norm.items()}
        out["int_lr"] = float(self.lr_schedule(step))
        return out
