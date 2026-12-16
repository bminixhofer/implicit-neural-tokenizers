"""The BFS's fused UnigramLM readout equals the packed (training-style)
scorer's, its rows stay aligned with the emitted tokens, and the sampled BFS
visits a node with its tempered path score."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torchax

from int.config import Config, TokFunctionConfig, VocabConfig
from int.host_decode import token_lengths_from_offsets
from int.infer import precompile_vocab_step, reconstruct_vocab, score_vocab_unigram, split_readout
from int.model import TokenizerINT

MAX_DEPTH = 6
MAX_COMPLETIONS = 512
MAX_WIDTH = 512


def _config(ctx_dim: int) -> Config:
    return Config(
        vocab=VocabConfig(
            hidden_size=32, num_layers=2, ffn_dim=64, maxlen=16,
            num_tokenizers=3, num_normalizers=2, tok_emb_size=8, logit_bias=0.0,
        ),
        tok_function=TokFunctionConfig(maxlen=64, boundary_conv_kernel=8,
                                       ctx_dim=ctx_dim),
        compute_dtype="float32",
    )


def _weights(config: Config, seed: int = 0) -> dict[str, jnp.ndarray]:
    torch.manual_seed(seed)
    model = TokenizerINT(config)
    with torch.no_grad():
        for p in model.parameters():
            # Small random values everywhere: the zero-init v_tok block would
            # otherwise make half the readout trivially equal.
            p.copy_(torch.randn_like(p) * 0.05)
    return ({k: jnp.asarray(v.detach().numpy())
             for k, v in model.state_dict().items()}, model)


def _vocab_sub(weights):
    return {k[len("vocab_int."):]: v for k, v in weights.items() if k.startswith("vocab_int.")}


def _reconstruct(env, model, config, weights, tokenizer_id=0, tok_weights=None):
    """`tok_weights`: the tok function's own copy of the weights (None = the vocabulary's)."""
    token_bytes, _, token_readout, token_offsets, total, _ = reconstruct_vocab(
        env=env, vocab_model=model.vocab_int, vocab_weights=_vocab_sub(weights),
        score_head_weight=(tok_weights or weights)["score_head.weight"],
        tokenizer_id=jnp.array(tokenizer_id, dtype=jnp.int32),
        config=config.vocab, max_depth=MAX_DEPTH, score_threshold=0.5,
        batch_size=64, max_completions=MAX_COMPLETIONS, max_width=MAX_WIDTH,
        tok_vocab_weights=None if tok_weights is None else _vocab_sub(tok_weights),
    )
    total = int(jax.device_get(total))
    assert total > 0, "no tokens discovered; the test model scores nothing"
    lengths = token_lengths_from_offsets(
        np.asarray(jax.device_get(token_offsets)), total)
    return (np.asarray(jax.device_get(token_bytes), dtype=np.uint8),
            np.asarray(jax.device_get(token_readout), dtype=np.float32),
            lengths, total)


@pytest.mark.parametrize("ctx_dim", [0, 4])
def test_fused_readout_matches_packed_scorer(ctx_dim):
    config = _config(ctx_dim)
    weights, model = _weights(config)
    with torchax.default_env() as env:
        token_bytes, fused, lengths, total = _reconstruct(env, model, config, weights)
        packed = score_vocab_unigram(
            env=env, model=model, weights=weights, config=config,
            tokenizer_id=0, token_bytes_host=token_bytes,
            token_lengths_host=lengths, total_tokens=total, row_batch=32,
        )

    assert packed.shape == (total, 1 + 2 * ctx_dim)
    fused = fused[:total]

    # Depth 0 reads no cache: equal up to matmul accumulation order.
    depth0 = lengths[:total] == 1
    assert depth0.sum() == 256
    np.testing.assert_allclose(fused[depth0], packed[depth0], atol=1e-6, rtol=1e-5)

    # Deeper tokens: the BFS carries the GRU state as bf16 in its cache.
    np.testing.assert_allclose(fused[~depth0], packed[~depth0], atol=2e-3, rtol=0)

    s_f, u_f, v_f = split_readout(fused, ctx_dim)
    s_p, u_p, v_p = split_readout(packed, ctx_dim)
    np.testing.assert_allclose(s_f, s_p, atol=2e-3, rtol=0)
    if ctx_dim == 0:
        assert u_f is None and v_f is None
    else:
        np.testing.assert_allclose(u_f, u_p, atol=2e-3, rtol=0)
        np.testing.assert_allclose(v_f, v_p, atol=2e-3, rtol=0)


def test_tok_function_trunk_copy_leaves_the_vocabulary_alone():
    """With its own trunk the tok function is scored by that copy, on the
    vocabulary the other copy reconstructs."""
    config = _config(ctx_dim=4)
    weights, model = _weights(config)
    tok_weights, _ = _weights(config, seed=1)
    with torchax.default_env() as env:
        token_bytes, _, lengths, total = _reconstruct(env, model, config, weights)
        dual_bytes, dual_readout, dual_lengths, dual_total = _reconstruct(
            env, model, config, weights, tok_weights=tok_weights)
        packed = score_vocab_unigram(
            env=env, model=model, weights=tok_weights, config=config,
            tokenizer_id=0, token_bytes_host=token_bytes,
            token_lengths_host=lengths, total_tokens=total, row_batch=32,
        )
    assert dual_total == total
    np.testing.assert_array_equal(dual_bytes[:total], token_bytes[:total])
    np.testing.assert_array_equal(dual_lengths[:total], lengths[:total])
    np.testing.assert_allclose(dual_readout[:total], packed, atol=2e-3, rtol=0)


def test_readout_rows_track_the_tokens_they_belong_to():
    """Row i of the readout is token i's, not some neighbour's."""
    config = _config(ctx_dim=0)
    weights, model = _weights(config, seed=1)
    with torchax.default_env() as env:
        token_bytes, fused, lengths, total = _reconstruct(env, model, config, weights)
        perm = np.random.default_rng(0).permutation(total)
        shuffled = score_vocab_unigram(
            env=env, model=model, weights=weights, config=config,
            tokenizer_id=0, token_bytes_host=token_bytes[perm],
            token_lengths_host=lengths[perm], total_tokens=total, row_batch=32,
        )
    np.testing.assert_allclose(shuffled[:, 0], fused[perm, 0], atol=2e-3, rtol=0)


def test_score_head_width_follows_ctx_dim():
    for ctx_dim in (0, 3):
        config = _config(ctx_dim)
        weights, _ = _weights(config)
        assert weights["score_head.weight"].shape == (
            1 + 2 * ctx_dim, config.vocab.hidden_size)


@pytest.mark.parametrize("temperature,logit_bias", [(1.0, -6.0), (0.5, -4.0)])
def test_sampled_bfs_reaches_a_node_with_its_tempered_path_score(temperature, logit_bias):
    """A node with path score q is visited with probability
    reach(q) = sigmoid(logit(q) / T): the mean number of depth-1 and depth-2
    nodes over many samples matches the sum of reach over every such path."""
    config = _config(ctx_dim=0)
    config.vocab.logit_bias = logit_bias
    torch.manual_seed(0)
    model = TokenizerINT(config)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    weights = {k: jnp.asarray(v.detach().numpy()) for k, v in model.state_dict().items()}

    def reach(q):
        q = np.clip(q, 1e-300, 1 - 1e-16)
        return 1.0 / (1.0 + np.exp(-(np.log(q) - np.log1p(-q)) / temperature))

    num_samples = 100
    with torchax.default_env() as env:
        vocab_w = {k: env.j2t_iso(v) for k, v in _vocab_sub(weights).items()}

        def edge_probs(byte_ids):
            n, s = byte_ids.shape
            out = torch.func.functional_call(
                model.vocab_int, vocab_w,
                args=(env.j2t_iso(jnp.asarray(byte_ids, jnp.int32)[:, None, :]),),
                kwargs={
                    "tokenizer_ids": env.j2t_iso(jnp.zeros((n,), jnp.int32)),
                    "segment_ids": env.j2t_iso(jnp.zeros((n, 1, s), jnp.int32)),
                    "position_ids": env.j2t_iso(
                        jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32), (n, 1, s))),
                },
            )
            logits = np.asarray(out["edge_logits"].jax(), np.float64)[:, 0, -1]
            return 1.0 / (1.0 + np.exp(-logits))

        first = np.arange(256)
        p1 = edge_probs(first[:, None])                                   # [a, b]
        pairs = np.stack(np.meshgrid(first, first, indexing="ij"), -1).reshape(-1, 2)
        p2 = np.concatenate([
            edge_probs(pairs[i:i + 8192]) for i in range(0, len(pairs), 8192)
        ]).reshape(256, 256, 256)                                         # [a, b, c]
        want = np.array([reach(p1).sum(), reach(p1[:, :, None] * p2).sum()])

        kwargs = dict(
            env=env, vocab_model=model.vocab_int, vocab_weights=_vocab_sub(weights),
            score_head_weight=weights["score_head.weight"],
            tokenizer_id=jnp.array(0, dtype=jnp.int32), config=config.vocab,
            max_depth=3, score_threshold=0.5, batch_size=256,
            max_completions=8192, max_width=8192, temperature=temperature,
        )
        compiled = precompile_vocab_step(**kwargs)
        counts = np.zeros((num_samples, 2))
        for i in range(num_samples):
            token_bytes, _, _, token_offsets, total, _ = reconstruct_vocab(
                compiled_step=compiled, rng_key=jax.random.PRNGKey(i), **kwargs)
            total = int(jax.device_get(total))
            assert total < 8192
            lengths = token_lengths_from_offsets(
                np.asarray(jax.device_get(token_offsets)), total)
            rows = np.asarray(jax.device_get(token_bytes), dtype=np.uint8)[:total]
            tokens = {bytes(r[:n].tolist()) for r, n in zip(rows, lengths)}
            # Depth 2 is the depth limit, so every node there is a token; a
            # depth-1 node is a token or the prefix of one.
            deepest = {t for t in tokens if len(t) == 3}
            counts[i] = (
                len({t for t in tokens if len(t) == 2} | {t[:2] for t in deepest}),
                len(deepest),
            )
    stderr = counts.std(0, ddof=1) / np.sqrt(num_samples)
    assert (np.abs(counts.mean(0) - want) < 5 * stderr).all(), (counts.mean(0), want)
