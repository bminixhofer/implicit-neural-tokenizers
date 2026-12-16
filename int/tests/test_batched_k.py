"""Batched-over-K (one lane per tokenizer) losses and hypernet equal K
independent single-tokenizer calls: lanes do not leak into each other."""
import jax.numpy as jnp
import numpy as np
import torch
import torchax

from zett.config import HypernetConfig
from zett.losses import alm_main_path_loss, chunked_lm_loss, lm_target_mask, masked_mean
from zett.model import Hypernet

K, B, S, H, V = 3, 2, 7, 16, 32


def _j2t(env, a):
    return env.j2t_iso(jnp.asarray(a))


def _assert_stack_parity(env, batched, singles, atol=1e-4, label=""):
    """``batched`` is [K, ...]; ``singles`` is a list of K per-tokenizer tensors."""
    for k, single in enumerate(singles):
        diff = float((batched[k] - single).abs().max())
        assert diff <= atol, f"{label} lane {k}: max abs diff {diff:.3e} > {atol:.1e}"


def test_chunked_lm_loss_batched_matches_per_tokenizer():
    env = torchax.default_env()
    rng = np.random.default_rng(0)
    hidden_np = rng.standard_normal((K, B, S, H)).astype(np.float32)
    cls_np = rng.standard_normal((K, V, H)).astype(np.float32)
    labels_np = rng.integers(0, V, size=(K, B, S)).astype(np.int64)
    attn_np = (rng.random((K, B, S)) > 0.2).astype(np.float32)
    ttm_np = rng.random((K, V)) > 0.3
    ttm_np[:, V - 1] = False

    with env:
        hidden = _j2t(env, hidden_np)
        cls = _j2t(env, cls_np)
        labels = _j2t(env, labels_np)
        attn = _j2t(env, attn_np)
        ttm = _j2t(env, ttm_np)

        for n_chunks in (1, 2, 4):
            mask = lm_target_mask(labels, attn, ttm)            # [K, B, S-1]
            got = chunked_lm_loss(hidden, cls, labels, n_chunks, mask, ttm)
            singles = []
            for k in range(K):
                mk = lm_target_mask(labels[k], attn[k], ttm[k])
                singles.append(
                    chunked_lm_loss(hidden[k], cls[k], labels[k], n_chunks, mk, ttm[k])
                )
            _assert_stack_parity(env, got, singles, atol=2e-3,
                                 label=f"chunked_lm_loss n_chunks={n_chunks}")

            # masked_mean keeps K and equals each single masked_mean.
            mm = masked_mean(got, mask)                          # [K]
            for k in range(K):
                mk = lm_target_mask(labels[k], attn[k], ttm[k])
                diff = float((mm[k] - masked_mean(got[k], mk)).abs())
                assert diff <= 2e-3, f"masked_mean lane {k}: {diff:.3e}"


def _alm_inputs(rng, Ls, Lt, C):
    """Random per-token logp + token->chunk one-hot alignments for K tokenizers."""
    student_logp = -rng.random((K, B, Ls - 1)).astype(np.float32)  # <= 0
    teacher_logp = -rng.random((K, B, Lt - 1)).astype(np.float32)
    # np.eye(C)[idx] is the correct way to build one-hot rows; fancy indexing with
    # a leading-batch index array (shape [K,B,L]) does not assign per-element.
    a_s = np.eye(C, dtype=np.float32)[rng.integers(0, C, size=(K, B, Ls))]
    a_t = np.eye(C, dtype=np.float32)[rng.integers(0, C, size=(K, B, Lt))]
    scored = (rng.random((K, B, Ls - 1)) > 0.2).astype(np.float32)
    return student_logp, teacher_logp, a_s, a_t, scored


def test_alm_main_path_loss_batched_matches_per_tokenizer():
    env = torchax.default_env()
    rng = np.random.default_rng(2)
    sl, tl, a_s, a_t, scored = _alm_inputs(rng, S, S + 1, 4)
    with env:
        sl_t, tl_t = _j2t(env, sl), _j2t(env, tl)
        a_s_t, a_t_t = _j2t(env, a_s), _j2t(env, a_t)
        scored_t = _j2t(env, scored)
        loss = alm_main_path_loss(sl_t, tl_t, a_s_t, a_t_t, scored_t)
        singles = [
            alm_main_path_loss(sl_t[k], tl_t[k], a_s_t[k], a_t_t[k], scored_t[k])
            for k in range(K)
        ]
        _assert_stack_parity(env, loss, singles, label="alm_main loss")


def test_hypernet_batched_matches_per_tokenizer():
    env = torchax.default_env()
    rng = np.random.default_rng(4)
    torch.manual_seed(0)
    cfg = HypernetConfig(surface_maxlen=5, hash_max_order=5, hash_vocab_size=64,
                         int_embedding_kind="embed_diff:0")
    hn = Hypernet(cfg, torch.randn(V, H) * 0.02, int_emb_size=4)
    with torch.no_grad():
        hn.hash_embedding.weight.normal_(std=0.5)
        hn.piece_embedding.weight.normal_(std=0.5)
        hn.hash_mlp[0].down.weight.normal_(std=0.5)
    ids = rng.integers(0, V, size=(K, 6, 5))
    mask = np.arange(5)[None, None] < rng.integers(0, 6, size=(K, 6))[..., None]
    z = rng.standard_normal((K, 4)).astype(np.float32)
    with env:
        weights = {k: env.to_xla(v) for k, v in hn.state_dict().items()}
        ids_t, mask_t, z_t = _j2t(env, ids * mask), _j2t(env, mask), _j2t(env, z)
        batched = torch.func.functional_call(
            hn, weights, kwargs=dict(input_ids=ids_t, attention_mask=mask_t, int_embedding=z_t))
        singles = [
            torch.func.functional_call(
                hn, weights, kwargs=dict(input_ids=ids_t[k], attention_mask=mask_t[k], int_embedding=z_t[k]))
            for k in range(K)
        ]
        _assert_stack_parity(env, batched, singles, atol=1e-5, label="hypernet")
