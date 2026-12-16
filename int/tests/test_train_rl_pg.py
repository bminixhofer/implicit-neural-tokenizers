"""The sampled-trie and sampled-span likelihoods of the policy gradient (zett/pg.py)."""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from int.crf import crf_log_partition, crf_span_nll, gold_path_score
from zett.pg import sampled_trie_nll


def _logit(p):
    return math.log(p / (1.0 - p))


@pytest.mark.parametrize("temperature", [1.0, 0.25])
def test_sampled_trie_nll_is_the_path_score_ratio_rule(temperature):
    # One path abc. The path score of ab is 0.4, from the selected a->b edge.
    # A node with path score q is reached with probability
    # reach(q) = sigmoid(logit(q) / temperature), so a decision with
    # probability p below it is kept with probability reach(q * p) / reach(q):
    # p itself at temperature 1.
    def reach(q):
        return 1.0 / (1.0 + math.exp(-_logit(q) / temperature))

    def keep(q, p):
        return reach(q * p) / reach(q) if q < 1.0 else reach(p)

    edge_logits = torch.full((1, 3, 256), _logit(0.1), requires_grad=True)
    edge_logits.data[0, 0, ord("b")] = _logit(0.4)
    edge_logits.data[0, 1, ord("c")] = _logit(0.2)
    token_logits = torch.full((1, 3), _logit(0.5), requires_grad=True)

    batch = {
        "input_bytes": torch.tensor([[ord("a"), ord("b"), ord("c")]]),
        "is_token_labels": torch.tensor([[0, 1, 1]], dtype=torch.uint8),
        "attention_mask": torch.ones((1, 3), dtype=torch.uint8),
        "segment_ids": torch.zeros((1, 3), dtype=torch.uint8),
        "position_ids": torch.tensor([[0, 1, 2]]),
        "edge_loss_mask": torch.tensor([[1, 1, 0]], dtype=torch.uint8),
        "positive_edge_mask": torch.tensor([[1, 1, 0]], dtype=torch.uint8),
        "token_loss_mask": torch.tensor([[0, 1, 0]], dtype=torch.uint8),
    }

    nll = sampled_trie_nll(
        edge_logits, token_logits, batch, temperature=temperature
    )

    expected = (
        -math.log(keep(1.0, 0.4))
        - 255 * math.log(1.0 - keep(1.0, 0.1))
        - math.log(keep(0.4, 0.2))
        - 255 * math.log(1.0 - keep(0.4, 0.1))
        - math.log(keep(0.4, 0.5))
    )
    assert torch.allclose(nll, torch.tensor(expected), rtol=1e-5, atol=1e-5)
    if temperature == 1.0:
        independent = (
            -math.log(0.4) - 255 * math.log(0.9)
            - math.log(0.2) - 255 * math.log(0.9)
            - math.log(0.5)
        )
        assert torch.allclose(nll, torch.tensor(independent), rtol=1e-5, atol=1e-5)

    nll.backward()
    assert torch.isfinite(edge_logits.grad).all()
    assert torch.isfinite(token_logits.grad).all()
    # Only at temperature 1 does a decision depend on its own logit alone;
    # otherwise the descendants backpropagate into the selected ancestor edge.
    own = torch.tensor(-(1.0 - 0.4))
    grad = edge_logits.grad[0, 0, ord("b")]
    assert torch.allclose(grad, own, atol=1e-5) == (temperature == 1.0)


def test_sampled_trie_nll_is_finite_at_extreme_logits():
    edge_logits = torch.full((1, 1, 256), -80.0, requires_grad=True)
    token_logits = torch.full((1, 1), 80.0, requires_grad=True)
    batch = {
        "input_bytes": torch.tensor([[ord("a")]]),
        "is_token_labels": torch.ones((1, 1), dtype=torch.uint8),
        "attention_mask": torch.ones((1, 1), dtype=torch.uint8),
        "segment_ids": torch.zeros((1, 1), dtype=torch.uint8),
        "position_ids": torch.zeros((1, 1), dtype=torch.int32),
        "edge_loss_mask": torch.ones((1, 1), dtype=torch.uint8),
        "positive_edge_mask": torch.zeros((1, 1), dtype=torch.uint8),
        "token_loss_mask": torch.zeros((1, 1), dtype=torch.uint8),
    }

    nll = sampled_trie_nll(
        edge_logits, token_logits, batch, temperature=1.0
    )
    assert torch.isfinite(nll)
    nll.backward()
    assert torch.isfinite(edge_logits.grad).all()
    assert torch.isfinite(token_logits.grad).all()


def brute_force_span_nll(psi, valid, text_len, edges):
    """-log of the total probability of every full path containing `edges`
    ([(start, end)], contiguous), by enumerating all segmentations."""
    N, L = psi.shape

    def weight(path):
        total = 0.0
        for start, end in path:
            if not valid[end - 1, end - start - 1]:
                return None
            total += float(psi[end - 1, end - start - 1])
        return total

    logs, hit = [], []
    for cuts in itertools.product([0, 1], repeat=max(text_len - 1, 0)):
        bounds = [0] + [i + 1 for i, c in enumerate(cuts) if c] + [text_len]
        path = list(zip(bounds[:-1], bounds[1:]))
        if any(end - start > L for start, end in path):
            continue
        w = weight(path)
        if w is None:
            continue
        logs.append(w)
        hit.append(all(e in path for e in edges))
    logs = np.array(logs)
    log_z = np.logaddexp.reduce(logs)
    return float(log_z - np.logaddexp.reduce(logs[np.array(hit)]))


def test_span_nll_is_the_marginal_of_the_kept_tokens():
    rng = np.random.default_rng(0)
    N, L = 7, 3
    psi = rng.normal(size=(4, N, L)).astype(np.float32)
    valid = rng.random((4, N, L)) > 0.2
    valid[:, :, 0] = True                       # byte fallback: always a path
    text_len = np.array([7, 7, 5, 0])
    # Row 0: the whole path. Row 1: cut on the LEFT (suffix kept). Row 2: cut
    # on the RIGHT (prefix kept). Row 3: empty text, no tokens.
    paths = [
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)],
        [(4, 5), (5, 6), (6, 7)],
        [(0, 1), (1, 2)],
        [],
    ]
    T = 7
    gold_end = np.zeros((4, T), np.int32)
    gold_band = np.zeros((4, T), np.int32)
    gold_valid = np.zeros((4, T), bool)
    for m, path in enumerate(paths):
        for t, (start, end) in enumerate(path):
            gold_end[m, t], gold_band[m, t], gold_valid[m, t] = end, end - start, True

    got = np.asarray(crf_span_nll(
        jnp.asarray(psi), jnp.asarray(valid), jnp.asarray(text_len),
        jnp.asarray(gold_end), jnp.asarray(gold_band), jnp.asarray(gold_valid),
    ))
    want = [
        brute_force_span_nll(psi[m], valid[m], int(text_len[m]), paths[m])
        for m in range(3)
    ]
    assert np.allclose(got[:3], want, atol=1e-4, rtol=1e-4)
    assert got[3] == 0
    # An uncut row is the ordinary CRF NLL.
    full = np.asarray(
        crf_log_partition(jnp.asarray(psi[:1]), jnp.asarray(valid[:1]), jnp.asarray(text_len[:1]))
        - gold_path_score(jnp.asarray(psi[:1]), jnp.asarray(gold_end[:1]), jnp.asarray(gold_band[:1]),
                          jnp.asarray(gold_valid[:1]))
    )
    assert np.allclose(got[0], full[0], atol=1e-4, rtol=1e-4)


def test_span_nll_gradient_is_finite_with_a_dominant_special_score():
    # A +1000 special-token bias at temperature 0.1 puts 1e4 into the DP.
    psi = jnp.zeros((1, 6, 3), jnp.float32).at[0, 5, 2].set(1.0e4)
    valid = jnp.ones((1, 6, 3), bool)
    text_len = jnp.array([6])
    gold_end = jnp.array([[1, 2, 3, 6]])
    gold_band = jnp.array([[1, 1, 1, 3]])
    gold_valid = jnp.ones((1, 4), bool)

    def loss(p):
        return crf_span_nll(p, valid, text_len, gold_end, gold_band, gold_valid).sum()

    value, grad = jax.value_and_grad(loss)(psi)
    assert jnp.isfinite(value) and jnp.isfinite(grad).all()
