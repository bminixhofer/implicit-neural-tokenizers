"""BFS vocabulary reconstruction on the cached GRU trunk, and its eval.

Every BFS node at depth d is a byte path read by the same trunk the tok function
uses, so the fp32 final_norm hidden of each emitted token is collected alongside
its bytes and `score_head` is applied once after the loop: the UnigramLM readout
(s, u, v_tok) needs no second pass.
"""
from __future__ import annotations

import functools
import time

import jax
import jax.numpy as jnp
import numpy as np
import torch

from int.layers import Cache, CacheLayout
from int.model import TokenizerINT, VocabINT
from int.host_decode import host_tokenize_decode_unigram, token_lengths_from_offsets
from int.sharding import is_main_process, to_host
from int.utils import (
    LARGE_NEGATIVE,
    Trie,
    dataset_row_for_tokenizer,
    tokenizer_from_dataset,
)

# Logical caps on the BFS frontier width per depth and on the number of emitted
# tokens. The frontier buffers are allocated at 2 * MAX_WIDTH and the token
# buffers with one batch of slack (`token_buffer_rows`), because
# dynamic_update_slice clamps out-of-bounds starts; the slack is discarded.
MAX_WIDTH = 131_072
MAX_COMPLETIONS = 262_144
META_COLS = 3  # [last_byte_id, parent_idx, score] as fp32 viewed as uint32


def token_buffer_rows(max_completions: int, batch_size: int) -> int:
    return max_completions + batch_size


def _cache_layout_for_vocab(config, max_depth: int) -> CacheLayout:
    """Cache layout with enough byte history to recover each token's bytes."""
    return CacheLayout(
        num_past_bytes=max_depth,
        num_layers=config.num_layers,
        state_width=config.mixer_state_size if config.mixer_state_size != -1 else config.hidden_size,
    )


def _make_vocab_step(env, vocab_model, score_threshold, max_depth: int,
                     cache_layout: CacheLayout, temperature: float = 0.0):
    """One BFS depth over the current frontier, in batches of `batch_size`.

    Candidates live in a packed uint32 buffer `[META_COLS | Cache.packed]`. A
    path's score is the product of its edge probabilities; children with score
    >= score_threshold are expanded. A node is emitted as a token if it is a
    single byte, has no expanded child, or its is-token path score clears the
    threshold. With temperature > 0 both decisions are sampled instead.

    `tok_vocab_weights` gives the tok function its own copy of the trunk: each
    node is forwarded a second time on that copy's cache (stored after the first
    in the candidate record), and its hidden is the one collected for the readout.
    """
    assert temperature == 0.0 or score_threshold == 0.5, "sampled decode tempers around 0.5"
    cache_state_dim = cache_layout.packed_dim
    norm_eps = vocab_model.final_norm.eps

    def reach_log_norm(score):
        # reach(q) = sigmoid(logit(q) / T) = q^(1/T) / exp(reach_log_norm(q)).
        return jnp.logaddexp(jnp.log(score) / temperature, jnp.log1p(-score) / temperature)

    def keep_prob(path_score, prob):
        """reach(path_score * prob) / reach(path_score): the ratios telescope, so a node is
        visited with probability reach(its path score). Independent Bernoulli(prob) draws
        at T = 1; the greedy path score >= 0.5 set as T -> 0."""
        if temperature == 1.0:
            return prob
        return jnp.exp(jnp.log(prob) / temperature + reach_log_norm(path_score)
                       - reach_log_norm(path_score * prob))

    def step(
        batch_size: int,
        vocab_weights: dict[str, jax.Array],
        score_head_weight: jax.Array,
        tokenizer_id: jax.Array | None,
        token_bytes_buffer: jax.Array,
        token_hidden_buffer: jax.Array,
        current_packed: jax.Array,
        next_packed: jax.Array,
        n_active_candidates: jax.Array,
        token_offset: jax.Array,
        depth: jax.Array,
        rng_key: jax.Array | None = None,
        tokenizer_embed: jax.Array | None = None,
        tok_vocab_weights: dict[str, jax.Array] | None = None,
    ):
        position_ids = jnp.full((1, batch_size, 1), depth, dtype=jnp.int32)
        token_cap = token_bytes_buffer.shape[0] - batch_size

        def batch_cond(state):
            # Stop once the token buffer is full (later writes land in the slack).
            return (state[0] < n_active_candidates) & (state[1] < token_cap)

        def batch_body(state):
            (batch_offset, token_offset, candidate_offset, token_bytes_buffer,
             token_hidden_buffer, next_packed, rng_key_inner) = state

            with jax.named_scope("collect_inputs"):
                batch_packed = jax.lax.dynamic_slice_in_dim(
                    current_packed, start_index=batch_offset, slice_size=batch_size, axis=0,
                )  # [batch_size, packed_dim] uint32
                batch_meta = batch_packed[:, :META_COLS].view(jnp.float32)
                batch_last_ids = batch_meta[:, 0].astype(jnp.int32)
                batch_scores = batch_meta[:, 2]
                batch_cache_packed = batch_packed[:, META_COLS:META_COLS + cache_state_dim]

            with jax.named_scope("forward"):
                byte_ids = batch_last_ids[None, :, None]  # [1, batch_size, 1]

                tok_kwargs = {}
                if tokenizer_embed is not None:
                    tok_kwargs["tokenizer_embed"] = env.j2t_iso(tokenizer_embed[None])
                else:
                    tok_kwargs["tokenizer_ids"] = env.j2t_iso(tokenizer_id[None])

                def forward(weights, cache_packed):
                    return torch.func.functional_call(
                        vocab_model,
                        {k: env.j2t_iso(v) for k, v in weights.items()},
                        args=(env.j2t_iso(byte_ids),),
                        kwargs={
                            **tok_kwargs,
                            "position_ids": env.j2t_iso(position_ids),
                            "cache": Cache(env.j2t_iso(cache_packed), cache_layout),
                        },
                    )

                out = forward(vocab_weights, batch_cache_packed)
                hidden_out, hidden_weights = out, vocab_weights
                if tok_vocab_weights is not None:
                    hidden_out, hidden_weights = forward(
                        tok_vocab_weights,
                        batch_packed[:, META_COLS + cache_state_dim:META_COLS + 2 * cache_state_dim],
                    ), tok_vocab_weights

                edge_logits = out["edge_logits"].jax().squeeze(0).squeeze(1)       # [batch_size, 256]
                is_token_logits = out["is_token_logits"].jax().squeeze(0).squeeze(1)  # [batch_size]
                new_cache_packed = out["cache"].packed.jax()                        # [batch_size, cache_state_dim]

                # Mirrors TokenizerINT.forward: final_norm of the pre-norm features in fp32.
                trunk = hidden_out["trunk_hidden_state"].jax().squeeze(0).squeeze(1)  # [batch_size, H]
                trunk = trunk.astype(jnp.float32)
                rms = jnp.sqrt(jnp.mean(trunk ** 2, axis=-1, keepdims=True) + norm_eps)
                normed = (trunk / rms) * (1.0 + hidden_weights["final_norm.weight"].astype(jnp.float32))
                child_cache_packed = new_cache_packed
                if tok_vocab_weights is not None:
                    child_cache_packed = jnp.concatenate([new_cache_packed, hidden_out["cache"].packed.jax()], axis=1)

                active_mask = batch_offset + jnp.arange(batch_size) < n_active_candidates
                edge_logits = jnp.where(active_mask[:, None], edge_logits, LARGE_NEGATIVE)
                is_token_logits = jnp.where(active_mask, is_token_logits, LARGE_NEGATIVE)

                if temperature > 0.0:
                    # bf16 rounds every probability above ~0.998 to 1, which a sample could never reject.
                    edge_logits = edge_logits.astype(jnp.float32)
                    is_token_logits = is_token_logits.astype(jnp.float32)
                    rng_key_inner, edge_key, token_key = jax.random.split(rng_key_inner, 3)
                edge_probs = jax.nn.sigmoid(edge_logits)
                token_probs = jax.nn.sigmoid(is_token_logits)

            with jax.named_scope("candidates_update_gather"):
                scores_2d = batch_scores[:, None] * edge_probs  # [batch_size, 256]
                allow_children = depth < jnp.int32(max_depth - 1)
                if temperature > 0.0:
                    edge_selected = (
                        jax.random.uniform(edge_key, scores_2d.shape)
                        < keep_prob(batch_scores[:, None], edge_probs)
                    )
                else:
                    edge_selected = scores_2d >= score_threshold
                edge_selected = (
                    edge_selected
                    & active_mask[:, None]
                    & allow_children
                )
                # Rank only selected edges; unselected ones sit at -1.
                flat_selected = jnp.where(
                    edge_selected, scores_2d, jnp.full_like(scores_2d, -1.0)
                ).ravel()
                # top_k capped at half the (2x-allocated) buffer keeps writes in
                # bounds. recall_target=0.9 is lossless here (positives sit above -1).
                k = min(next_packed.shape[0] // 2, flat_selected.shape[0])
                top_vals, top_flat = jax.lax.approx_max_k(
                    flat_selected.astype(jnp.bfloat16), k, recall_target=0.9
                )
                next_local = top_flat // 256
                next_edge = top_flat % 256
                next_mask = top_vals >= 0

            with jax.named_scope("tokens_update"):
                # Single bytes and leaves are always tokens, so the emitted
                # vocabulary's prefix closure is exactly the visited node set.
                has_child = edge_selected.any(axis=-1)
                force_token = active_mask & ((depth == jnp.int32(0)) | ~has_child)
                token_scores = batch_scores * token_probs
                if temperature > 0.0:
                    token_selected = (
                        jax.random.uniform(token_key, token_scores.shape)
                        < keep_prob(batch_scores, token_probs)
                    )
                else:
                    token_selected = token_scores >= score_threshold
                token_selected = active_mask & (force_token | token_selected)
                hit_locals = jnp.nonzero(
                    token_selected, fill_value=-1, size=batch_size
                )[0]
                hit_mask = hit_locals != -1
                hit_locals = jnp.where(hit_mask, hit_locals, 0)

                new_cache = Cache(env.j2t_iso(new_cache_packed), cache_layout)
                token_bytes = env.t2j_iso(new_cache.get_past_byte_ids()).astype(jnp.uint8)
                hit_token_bytes = token_bytes[hit_locals]

                # Writes past the cap land in the batch_size rows of slack.
                max_completions = token_bytes_buffer.shape[0] - batch_size
                tok_write_pos = jnp.minimum(token_offset, jnp.int32(max_completions))
                token_bytes_buffer = jax.lax.dynamic_update_slice_in_dim(
                    token_bytes_buffer, hit_token_bytes, start_index=tok_write_pos, axis=0,
                )
                token_hidden_buffer = jax.lax.dynamic_update_slice_in_dim(
                    token_hidden_buffer, normed[hit_locals],
                    start_index=tok_write_pos, axis=0,
                )
                token_offset = token_offset + jnp.sum(hit_mask)

            with jax.named_scope("candidates_update_scatter"):
                # Write the children as a static-size block, switching over
                # power-of-two bucket sizes so only a block of about the real
                # child count is built.
                max_bucket = k
                buckets = []
                b = 2
                while b < max_bucket:
                    buckets.append(b)
                    b *= 2
                buckets.append(max_bucket)
                buckets_arr = jnp.array(buckets, dtype=jnp.int32)

                n_this_step = jnp.sum(next_mask).astype(jnp.int32)
                bucket_idx = jnp.minimum(
                    jnp.searchsorted(buckets_arr, n_this_step),
                    len(buckets) - 1,
                )

                def _make_branch(bucket):
                    def branch(next_packed, next_local, next_edge, batch_offset,
                               scores_2d, child_cache_packed, candidate_offset):
                        child_meta_fp32 = jnp.concatenate(
                            [
                                next_edge[:bucket].astype(jnp.float32)[:, None],
                                (batch_offset + next_local[:bucket]).astype(jnp.float32)[:, None],
                                scores_2d[next_local[:bucket], next_edge[:bucket]][:, None],
                            ],
                            axis=1,
                        )
                        child_meta_u32 = child_meta_fp32.view(jnp.uint32)
                        child_cache_u32 = child_cache_packed[next_local[:bucket]]
                        child_packed = jnp.concatenate([child_meta_u32, child_cache_u32], axis=1)
                        # Excess beyond max_width piles into the slack and is
                        # dropped by the n_active_candidates cap below.
                        max_width = next_packed.shape[0] // 2
                        write_pos = jnp.minimum(candidate_offset, jnp.int32(max_width))
                        return jax.lax.dynamic_update_slice(
                            next_packed, child_packed,
                            (write_pos, jnp.array(0, dtype=jnp.int32)),
                        )
                    return branch

                next_packed = jax.lax.switch(
                    bucket_idx,
                    [_make_branch(b) for b in buckets],
                    next_packed, next_local, next_edge, batch_offset,
                    scores_2d, child_cache_packed, candidate_offset,
                )
                candidate_offset = candidate_offset + n_this_step

            return (batch_offset + batch_size, token_offset, candidate_offset,
                    token_bytes_buffer, token_hidden_buffer, next_packed,
                    rng_key_inner)

        init_rng = rng_key if rng_key is not None else jnp.zeros(2, dtype=jnp.uint32)
        (_, token_offset, n_active_candidates, token_bytes_buffer,
         token_hidden_buffer, next_packed, rng_key) = jax.lax.while_loop(
            batch_cond, batch_body,
            (jnp.array(0, dtype=jnp.int32), token_offset, jnp.array(0, dtype=jnp.int32),
             token_bytes_buffer, token_hidden_buffer, next_packed, init_rng),
        )
        # Only the first max_width rows of next_packed are valid children. The
        # pre-cap count is returned so callers can detect a truncated frontier.
        max_width = next_packed.shape[0] // 2
        n_offered_candidates = n_active_candidates
        n_active_candidates = jnp.minimum(n_active_candidates, jnp.int32(max_width))

        current_packed, next_packed = next_packed, current_packed
        return (token_bytes_buffer, token_hidden_buffer, current_packed,
                next_packed, n_active_candidates, n_offered_candidates,
                token_offset, rng_key)

    return step


def _make_vocab_loop(env, vocab_model, score_threshold, max_depth, cache_layout: CacheLayout,
                     temperature: float = 0.0):
    single_step = _make_vocab_step(
        env, vocab_model, score_threshold, max_depth, cache_layout, temperature)

    def run_loop(
        batch_size: int,
        vocab_weights: dict[str, jax.Array],
        score_head_weight: jax.Array,
        tokenizer_id: jax.Array | None,
        token_bytes_buffer: jax.Array,
        token_hidden_buffer: jax.Array,
        current_packed: jax.Array,
        next_packed: jax.Array,
        n_active_candidates: jax.Array,
        token_offset: jax.Array,
        rng_key: jax.Array | None = None,
        tokenizer_embed: jax.Array | None = None,
        tok_vocab_weights: dict[str, jax.Array] | None = None,
    ):
        """Full-depth BFS. Returns ``(token_bytes_buffer, token_hidden_buffer,
        token_readout, current_packed, next_packed, n_active_candidates,
        token_offset, token_offsets, frontier_offered)``; the buffers still carry
        their ``batch_size`` rows of slack. token_offsets[d] = number of tokens
        of length <= d+1; frontier_offered[d] = frontier size before the cap."""
        token_offsets = jnp.zeros((max_depth,), dtype=jnp.int32)
        frontier_offered = jnp.zeros((max_depth,), dtype=jnp.int32)
        key = rng_key if rng_key is not None else jnp.zeros(2, dtype=jnp.uint32)

        def do_step(depth, carry):
            tbb, trb, cp, np_, nac, to, tos, fro, k = carry
            tbb, trb, cp, np_, nac, noc, to, k = single_step(
                batch_size=batch_size,
                vocab_weights=vocab_weights,
                score_head_weight=score_head_weight,
                tokenizer_id=tokenizer_id,
                tokenizer_embed=tokenizer_embed,
                token_bytes_buffer=tbb,
                token_hidden_buffer=trb,
                current_packed=cp,
                next_packed=np_,
                n_active_candidates=nac,
                token_offset=to,
                depth=depth,
                rng_key=k,
                tok_vocab_weights=tok_vocab_weights,
            )
            tos = tos.at[depth].set(to)
            fro = fro.at[depth].set(noc)
            return (tbb, trb, cp, np_, nac, to, tos, fro, k)

        # Two steps per iteration so the swapped current/next buffers return to
        # their carry slots. Stops early once the frontier is empty.
        num_pairs = jnp.int32(max_depth // 2)
        token_cap = token_bytes_buffer.shape[0] - batch_size

        def pair_cond(carry):
            i, _tbb, _trb, _cp, _np, nac, to, _tos, _fro, _k = carry
            return (i < num_pairs) & (nac > 0) & (to < token_cap)

        def pair_body(carry):
            i, tbb, trb, cp, np_, nac, to, tos, fro, k = carry
            inner = (tbb, trb, cp, np_, nac, to, tos, fro, k)
            inner = do_step((2 * i).astype(jnp.int32), inner)
            inner = do_step((2 * i + 1).astype(jnp.int32), inner)
            return (i + 1,) + inner

        carry = (jnp.int32(0), token_bytes_buffer, token_hidden_buffer,
                 current_packed, next_packed,
                 n_active_candidates, token_offset, token_offsets,
                 frontier_offered, key)
        carry = jax.lax.while_loop(pair_cond, pair_body, carry)
        (_, token_bytes_buffer, token_hidden_buffer, current_packed, next_packed,
         n_active_candidates, token_offset, token_offsets, frontier_offered,
         key) = carry

        if max_depth % 2 == 1:
            def _run_last(inner):
                return do_step(jnp.array(max_depth - 1, dtype=jnp.int32), inner)
            inner = (token_bytes_buffer, token_hidden_buffer, current_packed,
                     next_packed, n_active_candidates, token_offset, token_offsets,
                     frontier_offered, key)
            inner = jax.lax.cond((n_active_candidates > 0) & (token_offset < token_cap),
                                 _run_last, lambda x: x, inner)
            (token_bytes_buffer, token_hidden_buffer, current_packed, next_packed,
             n_active_candidates, token_offset, token_offsets, frontier_offered,
             key) = inner

        # Fill depths after an early stop, and clamp to the logical buffer.
        token_offsets = jax.lax.cummax(token_offsets, axis=0)
        max_completions = token_bytes_buffer.shape[0] - batch_size
        token_offsets = jnp.minimum(token_offsets, jnp.int32(max_completions))

        token_readout = token_hidden_buffer @ score_head_weight.astype(jnp.float32).T

        return (token_bytes_buffer, token_hidden_buffer, token_readout, current_packed,
                next_packed, n_active_candidates, token_offset, token_offsets,
                frontier_offered)

    return run_loop




def _packed_dim(cache_layout: CacheLayout, num_trunks: int = 1) -> int:
    """Candidate record width: the meta columns and one cache per trunk."""
    return ((META_COLS + num_trunks * cache_layout.packed_dim + 127) // 128) * 128


def precompile_vocab_step(
    env,
    vocab_model: VocabINT,
    vocab_weights: dict[str, jax.Array],
    score_head_weight: jax.Array,
    tokenizer_id: jax.Array | None,
    config,
    max_depth: int,
    score_threshold: float,
    batch_size: int,
    max_completions: int = MAX_COMPLETIONS,
    max_width: int = MAX_WIDTH,
    tokenizer_embed: jax.Array | None = None,
    temperature: float = 0.0,
    tok_vocab_weights: dict[str, jax.Array] | None = None,
):
    assert (tokenizer_id is None) != (tokenizer_embed is None), (
        "Exactly one of tokenizer_id or tokenizer_embed must be provided"
    )
    cache_layout = _cache_layout_for_vocab(config, max_depth)
    packed_dim = _packed_dim(cache_layout, 1 + (tok_vocab_weights is not None))
    rows = token_buffer_rows(max_completions, batch_size)
    token_bytes_buffer = jnp.zeros((rows, cache_layout.num_past_bytes), dtype=jnp.uint8)
    token_hidden_buffer = jnp.zeros((rows, score_head_weight.shape[1]), dtype=jnp.float32)
    current_packed = jnp.zeros((2 * max_width, packed_dim), dtype=jnp.uint32)
    next_packed = jnp.zeros((2 * max_width, packed_dim), dtype=jnp.uint32)
    n_active_candidates = jnp.array(256, dtype=jnp.int32)
    token_offset = jnp.array(0, dtype=jnp.int32)

    loop_fn = _make_vocab_loop(env, vocab_model, score_threshold, max_depth, cache_layout,
                               temperature)
    if jax.config.jax_disable_jit:
        return functools.partial(loop_fn, batch_size=batch_size)

    # Replicated shardings on the scratch buffers, matching what callers pass in.
    mesh = getattr(next(iter(vocab_weights.values())).sharding, 'mesh', None)
    repl = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()) if mesh is not None else None

    def _sds(x):
        return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=repl)

    jloop = jax.jit(
        loop_fn,
        static_argnames=("batch_size",),
        donate_argnames=("token_bytes_buffer", "token_hidden_buffer",
                         "current_packed", "next_packed"),
    )
    trace_kwargs = dict(
        batch_size=batch_size,
        vocab_weights=vocab_weights,
        score_head_weight=score_head_weight,
        token_bytes_buffer=_sds(token_bytes_buffer),
        token_hidden_buffer=_sds(token_hidden_buffer),
        current_packed=_sds(current_packed),
        next_packed=_sds(next_packed),
        n_active_candidates=_sds(n_active_candidates),
        token_offset=_sds(token_offset),
    )
    if temperature > 0.0:
        trace_kwargs["rng_key"] = jax.ShapeDtypeStruct((2,), jnp.uint32, sharding=repl)
    if tok_vocab_weights is not None:
        trace_kwargs["tok_vocab_weights"] = tok_vocab_weights
    if tokenizer_embed is not None:
        trace_kwargs["tokenizer_id"] = None
        trace_kwargs["tokenizer_embed"] = tokenizer_embed
    else:
        trace_kwargs["tokenizer_id"] = tokenizer_id
    return jloop.trace(**trace_kwargs).lower().compile()


def reconstruct_vocab(
    env,
    vocab_model: VocabINT,
    vocab_weights: dict[str, jax.Array],
    score_head_weight: jax.Array,
    tokenizer_id: jax.Array | None,
    config,
    max_depth: int,
    score_threshold: float,
    batch_size: int,
    max_completions: int = MAX_COMPLETIONS,
    max_width: int = MAX_WIDTH,
    compiled_step=None,
    tokenizer_embed: jax.Array | None = None,
    temperature: float = 0.0,
    rng_key: jax.Array | None = None,
    tok_vocab_weights: dict[str, jax.Array] | None = None,
):
    """BFS-reconstruct one vocabulary. Returns ``(token_bytes [max_completions, W],
    token_hidden [rows, H] (with slack), token_readout [max_completions, 1+2d],
    token_offsets [max_depth], total_tokens, frontier_offered)``; tokens are
    ordered by length."""
    assert (tokenizer_id is None) != (tokenizer_embed is None), (
        "Exactly one of tokenizer_id or tokenizer_embed must be provided"
    )
    cache_layout = _cache_layout_for_vocab(config, max_depth)
    packed_dim = _packed_dim(cache_layout, 1 + (tok_vocab_weights is not None))
    rows = token_buffer_rows(max_completions, batch_size)
    token_bytes_buffer = jnp.zeros((rows, cache_layout.num_past_bytes), dtype=jnp.uint8)
    token_hidden_buffer = jnp.zeros((rows, score_head_weight.shape[1]), dtype=jnp.float32)
    token_offset = jnp.array(0, dtype=jnp.int32)

    # Depth-0 roots: bytes 0..255, zero cache, parent -1, score 1.
    init_meta_fp32 = jnp.zeros((2 * max_width, 3), dtype=jnp.float32)
    init_meta_fp32 = init_meta_fp32.at[:256, 0].set(jnp.arange(256, dtype=jnp.float32))
    init_meta_fp32 = init_meta_fp32.at[:, 1].set(-1.0)
    init_meta_fp32 = init_meta_fp32.at[:256, 2].set(1.0)
    init_meta_u32 = init_meta_fp32.view(jnp.uint32)
    current_packed = jnp.zeros((2 * max_width, packed_dim), dtype=jnp.uint32).at[:, :3].set(init_meta_u32)
    next_packed = jnp.zeros((2 * max_width, packed_dim), dtype=jnp.uint32)
    n_active_candidates = jnp.array(256, dtype=jnp.int32)

    if compiled_step is None:
        compiled_step = precompile_vocab_step(
            env=env, vocab_model=vocab_model, vocab_weights=vocab_weights,
            score_head_weight=score_head_weight,
            tokenizer_id=tokenizer_id, config=config, max_depth=max_depth,
            score_threshold=score_threshold, batch_size=batch_size,
            max_completions=max_completions, max_width=max_width,
            tokenizer_embed=tokenizer_embed, temperature=temperature,
            tok_vocab_weights=tok_vocab_weights,
        )

    call_kwargs = dict(
        vocab_weights=vocab_weights,
        score_head_weight=score_head_weight,
        token_bytes_buffer=token_bytes_buffer,
        token_hidden_buffer=token_hidden_buffer,
        current_packed=current_packed,
        next_packed=next_packed,
        n_active_candidates=n_active_candidates,
        token_offset=token_offset,
    )
    if temperature > 0.0:
        call_kwargs["rng_key"] = rng_key if rng_key is not None else jax.random.PRNGKey(0)
    if tok_vocab_weights is not None:
        call_kwargs["tok_vocab_weights"] = tok_vocab_weights
    if tokenizer_embed is not None:
        call_kwargs["tokenizer_id"] = None
        call_kwargs["tokenizer_embed"] = tokenizer_embed
    else:
        call_kwargs["tokenizer_id"] = tokenizer_id

    start_time = time.time()
    (token_bytes_buffer, token_hidden_buffer, token_readout, current_packed,
     next_packed, n_active_candidates, token_offset, token_offsets,
     frontier_offered) = compiled_step(**call_kwargs)
    token_offsets.block_until_ready()
    print(f"  BFS decoding time: {time.time() - start_time:.2f}s")

    # A capped frontier drops the deepest (longest) candidates.
    frontier_h = np.asarray(jax.device_get(frontier_offered), dtype=np.int64)
    if frontier_h.max(initial=0) > max_width:
        print(f"  WARNING: BFS frontier hit max_width={max_width} "
              f"(peak {int(frontier_h.max())}, "
              f"{int(np.maximum(frontier_h - max_width, 0).sum())} candidates "
              "dropped); the reconstruction is missing its deepest tokens -- "
              "raise --int-max-width")

    total_tokens = token_offsets[-1] if token_offsets.shape[0] > 0 else jnp.int32(0)
    # The hidden buffer keeps its slack rows: chopping it would copy ~0.8 GB.
    token_bytes_buffer = token_bytes_buffer[:max_completions]
    token_readout = token_readout[:max_completions]
    return (token_bytes_buffer, token_hidden_buffer, token_readout,
            token_offsets, total_tokens, frontier_offered)


def split_readout(readout, ctx_dim: int):
    """Split a ``[S, 1+2d]`` score-head readout into ``(s, u, v_tok)``
    (u, v_tok are None when ctx_dim == 0)."""
    readout = np.asarray(readout, dtype=np.float32)
    scores = np.ascontiguousarray(readout[:, 0])
    if ctx_dim <= 0:
        return scores, None, None
    return (
        scores,
        np.ascontiguousarray(readout[:, 1:1 + ctx_dim]),
        np.ascontiguousarray(readout[:, 1 + ctx_dim:1 + 2 * ctx_dim]),
    )


def evaluate_reconstruction(discovered: set[bytes], ground_truth: set[bytes]) -> dict[str, float]:
    tp = len(discovered & ground_truth)
    fp = len(discovered - ground_truth)
    fn = len(ground_truth - discovered)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "n_ground_truth": len(ground_truth),
        "n_discovered": len(discovered),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def run_vocab_eval(
    env,
    vocab_model: VocabINT,
    weights: dict[str, jax.Array],
    tokenizers_dataset: str,
    tokenizer_ids: list[int],
    config,
    tokenizers_split: str = "train",
    max_depth: int = 64,
    score_threshold: float = 0.5,
    batch_size: int = 256,
) -> dict[str, float]:
    """Vocabulary F1 of the greedy BFS reconstruction against each tokenizer.
    Collective on a pod (every process runs it); only process 0 prints."""
    vocab_weights = {
        k[len("vocab_int."):]: v for k, v in weights.items() if k.startswith("vocab_int.")
    }
    score_head_weight = weights["score_head.weight"]
    compiled_step = precompile_vocab_step(
        env=env, vocab_model=vocab_model, vocab_weights=vocab_weights,
        score_head_weight=score_head_weight,
        tokenizer_id=jnp.array(tokenizer_ids[0]), config=config.vocab,
        max_depth=max_depth, score_threshold=score_threshold, batch_size=batch_size,
    )

    n_tok = len(tokenizer_ids)
    all_metrics = {}
    log = print if is_main_process() else (lambda *a, **k: None)
    for i, tid in enumerate(tokenizer_ids):
        tok_name = dataset_row_for_tokenizer(
            tokenizers_dataset, tid, tokenizers_split)["tokenizer_name"]
        log(f"Evaluating tokenizer {i + 1}/{n_tok}: {tok_name} (hn_id={tid})")
        tokenizer = tokenizer_from_dataset(tokenizers_dataset, tid, tokenizers_split)
        ground_truth = set(Trie.from_tokenizer(tokenizer)[0].get_all_tokens())

        token_bytes_buffer, _, _, token_offsets, _, _ = reconstruct_vocab(
            env=env, vocab_model=vocab_model, vocab_weights=vocab_weights,
            score_head_weight=score_head_weight,
            tokenizer_id=jnp.array(tid), config=config.vocab,
            max_depth=max_depth, score_threshold=score_threshold, batch_size=batch_size,
            compiled_step=compiled_step,
        )
        # to_host: on a pod the outputs may not be fully addressable here.
        token_offsets_host = to_host(token_offsets)
        total_tokens = int(token_offsets_host[-1]) if len(token_offsets_host) else 0
        token_bytes_host = to_host(token_bytes_buffer[:total_tokens])

        discovered = []
        prev = 0
        for depth, offset in enumerate(token_offsets_host):
            offset = int(offset)
            for tok_bytes in token_bytes_host[prev:offset]:
                discovered.append(bytes(tok_bytes[:depth + 1].tolist()))
            prev = offset
        assert len(discovered) == len(set(discovered)), "Must not have duplicate tokens by construction"
        discovered = set(discovered)

        metrics = evaluate_reconstruction(discovered, ground_truth)
        for k, v in metrics.items():
            all_metrics[f"vocab_eval/{tok_name}/{k}"] = v
        log(f"  F1={metrics['f1']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f}")

    for k in ("precision", "recall", "f1"):
        vals = [v for key, v in all_metrics.items() if key.endswith(f"/{k}")]
        all_metrics[f"vocab_eval/mean_{k}"] = sum(vals) / len(vals)
    return all_metrics


def _pack_vocab_rows(token_bytes_host, token_lengths_host, total_tokens, C):
    """Bin-pack a token set into rows of width C, one attention-isolated segment
    per token (positions restart at 0), grouped by length. Returns
    (row_bytes, row_seg, row_pos [R, C], gather [S] flat last-byte index)."""
    token_bytes_host = np.ascontiguousarray(token_bytes_host)
    lengths_i = np.asarray(token_lengths_host, dtype=np.int64)[:total_tokens].copy()
    max_len = int(lengths_i.max()) if total_tokens else 0
    assert C >= max_len, f"row width {C} < max token length {max_len}"

    row_of_token = np.empty(total_tokens, dtype=np.int64)
    byte_off = np.empty(total_tokens, dtype=np.int64)
    seg_of_token = np.empty(total_tokens, dtype=np.int32)
    order = np.argsort(lengths_i, kind="stable")
    group_lens, group_starts, group_counts = np.unique(
        lengths_i[order], return_index=True, return_counts=True)
    r0 = 0
    for d, g0, cnt in zip(group_lens.tolist(), group_starts.tolist(),
                          group_counts.tolist()):
        per_row = C // d
        j = np.arange(cnt, dtype=np.int64)
        slot = j % per_row
        members = order[g0:g0 + cnt]
        row_of_token[members] = r0 + j // per_row
        byte_off[members] = slot * d
        seg_of_token[members] = (slot + 1).astype(np.int32)
        r0 += -(-cnt // per_row)
    R = r0
    idx = np.arange(total_tokens, dtype=np.int64)
    lastpos_of_token = byte_off + lengths_i - 1

    # Unused positions stay zero (segment id 0).
    cumlen = np.zeros(total_tokens + 1, dtype=np.int64)
    np.cumsum(lengths_i, out=cumlen[1:])
    tok_rep = np.repeat(idx, lengths_i)
    within = (np.arange(int(cumlen[total_tokens]), dtype=np.int64)
              - np.repeat(cumlen[:total_tokens], lengths_i))
    flat = (row_of_token[tok_rep] * C + byte_off[tok_rep] + within).astype(np.int64)
    row_bytes = np.zeros((R, C), dtype=np.int32)
    row_seg = np.zeros((R, C), dtype=np.int32)
    row_pos = np.zeros((R, C), dtype=np.int32)
    row_bytes.reshape(-1)[flat] = token_bytes_host[tok_rep, within]
    row_seg.reshape(-1)[flat] = seg_of_token[tok_rep]
    row_pos.reshape(-1)[flat] = within.astype(np.int32)
    gather = (row_of_token * C + lastpos_of_token).astype(np.int64)
    return row_bytes, row_seg, row_pos, gather


def score_vocab_unigram(
    env,
    model: TokenizerINT,
    weights: dict[str, jax.Array],
    config,
    tokenizer_id: int | None,
    token_bytes_host: np.ndarray,     # [total_tokens, W] uint8
    token_lengths_host: np.ndarray,   # [total_tokens] int32
    total_tokens: int,
    tokenizer_embed: jax.Array | None = None,
    row_batch: int = 2048,
) -> np.ndarray:
    """Score-head readout ``[total_tokens, 1+2d]`` of a token set from the packed
    trunk forward (as in training), for token sets no BFS emitted. Equals the
    BFS-fused readout up to the bf16 GRU cache."""
    assert (tokenizer_id is None) != (tokenizer_embed is None)
    width = 1 + 2 * max(0, config.tok_function.ctx_dim)
    if total_tokens == 0:
        return np.zeros((0, width), np.float32)
    C = int(np.asarray(token_lengths_host)[:total_tokens].max())
    row_bytes, row_seg, row_pos, gather = _pack_vocab_rows(
        token_bytes_host, token_lengths_host, total_tokens, C)
    R = row_bytes.shape[0]
    R_pad = -(-R // row_batch) * row_batch
    pad = lambda a: np.pad(a, ((0, R_pad - R), (0, 0)))
    row_bytes, row_seg, row_pos = pad(row_bytes), pad(row_seg), pad(row_pos)
    compute_dtype = jnp.dtype(config.compute_dtype)

    @jax.jit
    def chunk_fwd(weights_j, bb, ss, pp):
        fwd_w = {k: v.astype(compute_dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v
                 for k, v in weights_j.items()}
        n = bb.shape[0]
        if tokenizer_embed is not None:
            tok = {"tokenizer_embed": env.j2t_iso(jnp.broadcast_to(
                jnp.asarray(tokenizer_embed, compute_dtype), (n, tokenizer_embed.shape[-1])))}
        else:
            tok = {"tokenizer_ids": env.j2t_iso(jnp.full((n,), tokenizer_id, jnp.int32))}
        out = torch.func.functional_call(
            model, {k: env.j2t_iso(v) for k, v in fwd_w.items()},
            args=(env.j2t_iso(bb[:, None]),),
            kwargs={"segment_ids": env.j2t_iso(ss[:, None]),
                    "position_ids": env.j2t_iso(pp[:, None]), "remat": False, **tok})
        last_h = out["last_hidden_state"].jax().astype(jnp.float32)     # [n, 1, C, H]
        return (last_h @ weights_j["score_head.weight"].T)[:, 0]        # [n, C, 1+2d]

    outs = [chunk_fwd(weights, row_bytes[i:i + row_batch], row_seg[i:i + row_batch],
                      row_pos[i:i + row_batch]) for i in range(0, R_pad, row_batch)]
    flat = np.asarray(jax.device_get(jnp.concatenate(outs))).reshape(-1, width)
    return np.ascontiguousarray(flat[gather], dtype=np.float32)


def tokenize_texts(
    env,
    vocab_model: VocabINT,
    weights: dict[str, jax.Array],
    tokenizer_id: int,
    texts: list[str],
    config,
    max_depth: int = 64,
    score_threshold: float = 0.5,
    batch_size: int = 256,
    max_completions: int = MAX_COMPLETIONS,
    normalizer=None,
) -> list[list[bytes]]:
    """Tokenize texts with one INT tokenizer: BFS vocabulary reconstruction on
    device, then the CRF Viterbi decode on host."""
    vocab_weights = {
        k[len("vocab_int."):]: v for k, v in weights.items() if k.startswith("vocab_int.")
    }
    token_bytes_buffer, _, token_readout, token_offsets, total_tokens, _ = reconstruct_vocab(
        env=env, vocab_model=vocab_model, vocab_weights=vocab_weights,
        score_head_weight=weights["score_head.weight"],
        tokenizer_id=jnp.array(tokenizer_id, dtype=jnp.int32), config=config.vocab,
        max_depth=max_depth, score_threshold=score_threshold, batch_size=batch_size,
        max_completions=max_completions,
    )
    total = int(jax.device_get(total_tokens))
    print(f"Discovered {total} tokens")

    encoded = [list(normalizer(t) if normalizer is not None else t.encode("utf-8")) for t in texts]
    N = max(max((len(e) for e in encoded), default=1), 1)
    padded = np.zeros((len(texts), N), dtype=np.int32)
    text_lens = np.zeros((len(texts),), dtype=np.int32)
    for i, e in enumerate(encoded):
        padded[i, :len(e)] = e
        text_lens[i] = len(e)

    token_bytes = np.asarray(jax.device_get(token_bytes_buffer), dtype=np.uint8)
    token_lengths = token_lengths_from_offsets(np.asarray(jax.device_get(token_offsets)), total)
    token_scores, token_u, token_vtok = split_readout(
        jax.device_get(token_readout)[:total], config.tok_function.ctx_dim)
    input_ids, attn_mask = host_tokenize_decode_unigram(
        text_bytes=padded, text_len=text_lens, token_scores=token_scores,
        token_bytes=token_bytes, token_lengths=token_lengths, total_tokens=total,
        max_block_size=N, vocab_size=max_completions,
        band_size=config.tok_function.boundary_conv_kernel,
        token_u=token_u, token_vtok=token_vtok,
    )
    return [[bytes(token_bytes[t, :token_lengths[t]].tolist())
             for t in input_ids[b, :int(attn_mask[b].sum())].tolist()]
            for b in range(len(texts))]
