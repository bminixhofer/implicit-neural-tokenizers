"""The hash hypernetwork: dense MaxMatch input, the prefix ladder, the per-piece
table, the zero-init start at the anchor and the INT gate."""

import numpy as np
import pytest
import torch

from zett.config import HypernetConfig
from zett.maxmatch import MaxMatchLookup, build_rust_matcher, match_dense
from zett.model import Hypernet, _mix32


def _matcher(tokens: list[bytes]):
    """MaxMatcher over a tiny source vocabulary (all 256 bytes + `tokens`)."""
    kept = [(bytes([b]), b) for b in range(1, 256)]
    kept += [(t, 256 + i) for i, t in enumerate(tokens)]
    return build_rust_matcher(MaxMatchLookup(llm_name="", max_token_bytes=16, kept=kept))


def _dicts(vocabs: list[list[bytes]], vocab_slots: int, width: int = 16):
    out = []
    for toks in vocabs:
        surface = np.zeros((vocab_slots, width), np.uint8)
        lengths = np.zeros(vocab_slots, np.uint32)
        for i, t in enumerate(toks):
            surface[i, : len(t)] = np.frombuffer(t, np.uint8)
            lengths[i] = len(t)
        out.append({"surface_form_matrix": surface, "surface_lengths": lengths})
    return out


def _cfg(**kw):
    # N = L = 5 with S = 2 gives R = 8 rungs; hidden 16 => hash_dim 2.
    base = dict(surface_maxlen=5, hash_max_order=5, hash_num_subtables=2, hash_vocab_size=64)
    base.update(kw)
    return HypernetConfig(**base)


def _hn(int_embedding_kind="none", **cfg_kw):
    torch.manual_seed(0)
    table = torch.randn(32, 16) * 0.02
    cfg = _cfg(int_embedding_kind=int_embedding_kind, **cfg_kw)
    return Hypernet(cfg, table, int_emb_size=3 if cfg.use_int_embedding else 0), table


def _inputs(V=6, L=5, vocab_size=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab_size, (1, V, L), generator=g)
    lens = torch.randint(1, L + 1, (1, V), generator=g)
    mask = torch.arange(L).view(1, 1, L) < lens.unsqueeze(-1)
    return ids * mask, mask


def _train(hn):
    """Move the zero-init parts so every feature group reaches the output."""
    with torch.no_grad():
        hn.hash_embedding.weight.normal_(std=0.5)
        hn.piece_embedding.weight.normal_(std=0.5)
        hn.hash_mlp[0].down.weight.normal_(std=0.5)


# ---------------------------------------------------------------------------
# match_dense
# ---------------------------------------------------------------------------


def test_dense_reports_truncation():
    """A surface needing more than out_len pieces is capped, not dropped."""
    m = _matcher([])
    dense, stats = match_dense(m, _dicts([[b"abcde", b"ab"]], 4), out_len=2, vocab_slots=4)
    assert stats["truncated"] == 1 and stats["dropped"] == 0
    assert bool(dense[0]["valid_slot"][0])
    assert int(dense[0]["hn_mask"][0].sum()) == 2


def test_dense_matches_the_longest_prefix():
    m = _matcher([b"ab", b"abc"])
    dense, _ = match_dense(m, _dicts([[b"abcab", b"x"]], 4), out_len=4, vocab_slots=4)
    ids, mask = dense[0]["hn_ids"], dense[0]["hn_mask"]
    assert list(ids[0][mask[0]]) == [257, 256]  # "abc", "ab"
    assert list(ids[1][mask[1]]) == [ord("x")]
    assert list(dense[0]["token_byte_len"][:2]) == [5, 1]
    assert list(dense[0]["valid_slot"]) == [True, True, False, False]


# ---------------------------------------------------------------------------
# Hypernet
# ---------------------------------------------------------------------------


def test_zero_init_predicts_the_mean_anchor_exactly():
    hn, table = _hn()
    with torch.no_grad():
        hn.hash_embedding.weight.normal_(std=0.5)
        hn.piece_embedding.weight.normal_(std=0.5)
    ids, mask = _inputs()
    m = mask.unsqueeze(-1).float()
    expected = (table[ids] * m).sum(-2) / m.sum(-2).clamp_min(1.0)
    torch.testing.assert_close(hn(ids, mask), expected)


def test_trained_hypernet_moves_every_valid_slot_and_no_padding_slot():
    hn, table = _hn()
    ids, mask = _inputs()
    mask[0, 2] = False
    before = hn(ids, mask)
    _train(hn)
    after = hn(ids, mask)
    moved = (after[0] != before[0]).any(-1)
    valid = mask.any(-1)[0]
    assert moved[valid].all() and not moved[~valid].any()
    torch.testing.assert_close(after[0, 2], table.mean(0))


def test_parameters_and_sharding_rules():
    """Parameter names are what the RL checkpoints hold; keep them stable."""
    from zett.sharding import get_partition_spec

    hn, _ = _hn("embed_diff:0")
    assert set(hn.state_dict()) == {
        "embedding.weight", "hash_embedding.weight", "piece_embedding.weight",
        "hash_mlp.0.gate.weight", "hash_mlp.0.up.weight", "hash_mlp.0.down.weight",
        "int_gate_proj.weight",
    }
    for name in hn.state_dict():
        get_partition_spec(name)
    assert hn.hash_mlp[0].gate.in_features == 16 + 5 * hn.hash_dim + 16
    assert hn.anchor_scale == pytest.approx(float(hn.embedding.weight.std()), rel=1e-5)


def test_padding_ids_never_reach_the_hash():
    hn, _ = _hn()
    _train(hn)
    L = hn.surface_maxlen
    ids = torch.zeros(1, 1, L, dtype=torch.long)
    ids[0, 0, :2] = torch.tensor([5, 9])
    mask = torch.zeros(1, 1, L, dtype=torch.bool)
    mask[0, 0, :2] = True
    other = ids.clone()
    other[0, 0, 2:] = torch.tensor([17, 23, 29])[: L - 2]
    torch.testing.assert_close(hn(ids, mask), hn(other, mask))


def test_surfaces_differing_only_at_the_last_piece_are_distinguished():
    """hash_max_order == surface_maxlen: the deepest rung keys the whole surface."""
    hn, _ = _hn()
    L = hn.surface_maxlen
    a = torch.arange(1, L + 1).view(1, 1, L)
    b = a.clone()
    b[0, 0, L - 1] += 1
    mask = torch.ones(1, 1, L, dtype=torch.bool)
    assert not torch.equal(hn._rung_indices(a, mask)[..., -1], hn._rung_indices(b, mask)[..., -1])


def test_two_dimensional_input_drops_the_k_axis():
    hn, _ = _hn()
    _train(hn)
    ids, mask = _inputs()
    torch.testing.assert_close(hn(ids[0], mask[0]), hn(ids, mask)[0])


def test_invalid_ladder_shapes_are_rejected():
    with pytest.raises(ValueError, match="divide hidden_size"):
        Hypernet(_cfg(hash_num_subtables=3), torch.randn(32, 16))
    with pytest.raises(ValueError, match="surface_maxlen"):
        Hypernet(_cfg(hash_max_order=11), torch.randn(32, 16))


def test_rung_indices_stay_inside_their_own_block_and_differ():
    hn, _ = _hn()
    ids, mask = _inputs(L=hn.surface_maxlen)
    idx = hn._rung_indices(ids, mask)
    V = hn.hash_vocab_size
    assert idx.shape[-1] == hn.num_rungs
    buckets = []
    for r in range(hn.num_rungs):
        assert (idx[..., r] >= r * V).all() and (idx[..., r] < (r + 1) * V).all()
        buckets.append(idx[..., r] - r * V)
    for a in range(hn.num_rungs):
        for b in range(a + 1, hn.num_rungs):
            assert not torch.equal(buckets[a], buckets[b]), f"rungs {a},{b} alias"


def test_hash_arithmetic_is_int32_safe():
    """torchax narrows int64 to int32, so the hash must be correct in int32."""
    hn, _ = _hn()
    ids, mask = _inputs(L=hn.surface_maxlen)
    idx = hn._rung_indices(ids, mask)
    assert idx.dtype == torch.int32 and (idx >= 0).all()
    torch.testing.assert_close(hn._rung_indices(ids.long(), mask), idx)


def test_mix32_matches_the_murmur3_reference():
    def reference(h: int) -> int:
        h &= 0xFFFFFFFF
        h ^= h >> 16
        h = (h * 0x85EBCA6B) & 0xFFFFFFFF
        h ^= h >> 13
        h = (h * 0xC2B2AE35) & 0xFFFFFFFF
        h ^= h >> 16
        return h

    values = [0, 1, 2, 12345, 151935, 2**30, 2**31 - 1, -1, -(2**31)]
    got = _mix32(torch.tensor(values, dtype=torch.int32))
    want = torch.tensor(
        [reference(v) - (1 << 32) if reference(v) >= (1 << 31) else reference(v) for v in values],
        dtype=torch.int32,
    )
    torch.testing.assert_close(got, want)


def test_piece_table_is_keyed_by_piece_identity():
    """One row moves every slot containing that piece, at any position, and no other."""
    hn, _ = _hn()
    L = hn.surface_maxlen
    ids = torch.zeros(1, 4, L, dtype=torch.long)
    mask = torch.zeros(1, 4, L, dtype=torch.bool)
    for s, pieces in enumerate([[7, 7], [7], [3, 7], [3]]):
        ids[0, s, : len(pieces)] = torch.tensor(pieces)
        mask[0, s, : len(pieces)] = True
    with torch.no_grad():
        hn.hash_mlp[0].down.weight.normal_(std=0.5)
        before = hn(ids, mask)
        hn.piece_embedding.weight[7] += 1.0
        after = hn(ids, mask)
    assert (after[0] != before[0]).any(-1).tolist() == [True, True, True, False]


def test_padding_positions_contribute_no_piece_features():
    hn, _ = _hn()
    L = hn.surface_maxlen
    ids = torch.zeros(1, 1, L, dtype=torch.long)
    mask = torch.zeros(1, 1, L, dtype=torch.bool)
    ids[0, 0, 0], mask[0, 0, 0] = 5, True
    with torch.no_grad():
        hn.hash_mlp[0].down.weight.normal_(std=0.5)
        before = hn(ids, mask)
        hn.piece_embedding.weight[0] += 1.0
        assert torch.equal(before, hn(ids, mask))


def test_int_gate_pins_the_reference_to_the_anchor():
    """z = 0 (the embed_diff reference) predicts the anchor however far the MLP
    has trained; otherwise the residual scales linearly with z."""
    hn, _ = _hn("embed_diff:0")
    _train(hn)
    ids, mask = _inputs()
    valid = mask.any(-1)[0]
    m = mask.unsqueeze(-1).float()
    anchor = ((hn.embedding.weight[ids] * m).sum(-2) / m.sum(-2).clamp_min(1.0))[0]
    with torch.no_grad():
        a0 = hn(ids, mask, int_embedding=torch.zeros(1, 3))[0]
        a = hn(ids, mask, int_embedding=torch.ones(1, 3))[0]
        b = hn(ids, mask, int_embedding=2 * torch.ones(1, 3))[0]
    torch.testing.assert_close(a0[valid], anchor[valid])
    torch.testing.assert_close((b - a0)[valid], 2 * (a - a0)[valid], atol=1e-5, rtol=1e-4)
    assert (a[valid] != a0[valid]).any(-1).all()


def test_optimizer_puts_each_lr_tier_on_its_own_subtree():
    """The source table also contains "embed" but must not ride the zero-init
    tables' peak; each tier is checked through train_rl's real builder."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import jax
    import jax.numpy as jnp
    from train_rl import build_scorer_ce_optimizer
    from zett.rl_config import RLConfig

    peaks = dict(lr_lm=1e-4, lr_hn=1e-3, lr_hn_embed=1e-2, lr_hn_source_embed=1e-5)
    cfg = RLConfig(optimizer="adamw", weight_decay=0.0, max_grad_norm=0.0,
                   warmup_steps=0, num_steps=1000, **peaks)
    trainable = {
        "llm": {"layers": {"weight": jnp.ones((2, 3))}},
        "hn": {
            "hash_embedding": {"weight": jnp.ones((2, 3))},
            "embedding": {"weight": jnp.ones((2, 3))},
            "hash_mlp": {"0": {"down": {"weight": jnp.ones((2, 3))}}},
        },
    }
    opt, _, _ = build_scorer_ce_optimizer(trainable, cfg)
    upd, _ = opt.update(jax.tree.map(jnp.ones_like, trainable), opt.init(trainable), trainable)
    # adamw's first step is lr * g/|g|, so |update| is the peak.
    got = {
        "lr_lm": upd["llm"]["layers"]["weight"],
        "lr_hn": upd["hn"]["hash_mlp"]["0"]["down"]["weight"],
        "lr_hn_embed": upd["hn"]["hash_embedding"]["weight"],
        "lr_hn_source_embed": upd["hn"]["embedding"]["weight"],
    }
    for key, want in peaks.items():
        assert float(jnp.abs(got[key]).max()) == pytest.approx(want, rel=1e-3), key
