"""Contract for the (tokenizer, language) coupling and the language-blocked draw.

The coupling exists to fix two failure modes of a uniform draw at 1000 tokenizers:
a monolingual anchor spending 350/351 of its texts on byte fallback, and (as a
consequence of concentration) too many distinct tokenizers per example for the
candidate pool to dedup. What has to hold is that neither marginal drifts while that
happens — every tokenizer keeps its share of the data, and the language mix stays the
one the corpus was built with.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from prepare_tokfun_zarr import Config, TextStream, _draw_languages, build_coupling


def _tpb(T=40, Lang=12, seed=0):
    """Plausible tokens/byte: 1.0 is byte fallback, good coverage ~0.25."""
    rng = np.random.default_rng(seed)
    tpb = np.clip(rng.uniform(0.22, 1.0, size=(T, Lang)), 0.15, 1.0)
    tpb[0] = 1.0          # a monolingual anchor: byte fallback everywhere ...
    tpb[0, 3] = 0.20      # ... except its own language
    return tpb


def test_sinkhorn_hits_both_marginals():
    tpb = _tpb()
    T, Lang = tpb.shape
    rng = np.random.default_rng(1)
    q = rng.dirichlet(np.ones(Lang) * 0.5)
    joint, cond = build_coupling(tpb, q, temperature=0.25)

    assert np.allclose(joint.sum(axis=1), 1.0 / T, atol=1e-9)   # equal per tokenizer
    assert np.allclose(joint.sum(axis=0), q, atol=1e-9)         # corpus language mix
    assert np.allclose(cond.sum(axis=0), 1.0, atol=1e-9)        # P(t|l) normalised
    assert np.isclose(joint.sum(), 1.0)


def test_monolingual_anchor_is_neither_starved_nor_wasted():
    tpb = _tpb()
    T = tpb.shape[0]
    q = np.full(tpb.shape[1], 1.0 / tpb.shape[1])
    joint, _ = build_coupling(tpb, q, temperature=0.25)

    anchor = joint[0] / joint[0].sum()          # P(language | anchor)
    assert np.isclose(joint[0].sum(), 1.0 / T)  # same share of the data as anyone else
    assert anchor[3] > 0.9                      # ...spent on the language it can encode
    # and that is a real change from drawing its languages uniformly
    assert anchor[3] > 10 * (1.0 / tpb.shape[1])


def test_temperature_controls_concentration():
    tpb = _tpb()
    q = np.full(tpb.shape[1], 1.0 / tpb.shape[1])

    def effective_tokenizers(temperature):
        _, cond = build_coupling(tpb, q, temperature)
        return float(np.exp(-(cond * np.log(cond)).sum(axis=0)).mean())

    hot, warm, cold = (effective_tokenizers(t) for t in (4.0, 0.5, 0.1))
    assert hot > warm > cold
    assert hot > 0.8 * tpb.shape[0]   # T -> inf recovers the uniform draw
    assert cold < 0.25 * tpb.shape[0]  # low T concentrates, which is what dedups


def test_zero_tokens_per_byte_is_treated_as_byte_fallback():
    # Languages a tokenizer was never measured on must not read as infinitely good.
    tpb = _tpb()
    tpb[1, 5] = 0.0
    q = np.full(tpb.shape[1], 1.0 / tpb.shape[1])
    joint, cond = build_coupling(tpb, q, temperature=0.25)
    assert np.isfinite(joint).all()
    assert cond[1, 5] < cond[:, 5].max()


def _stream(counts):
    stream = TextStream([{"total": 1}], np.array([1.0]), len(counts), Config(), seed=0)
    for lang, n in enumerate(counts):
        stream.buffers[lang].extend(["x"] * int(n))
        stream.counts[lang] = int(n)
    stream.total = int(sum(counts))
    return stream


def test_language_allocation_fills_the_example():
    stream = _stream([500, 300, 200, 100, 50])
    alloc = _draw_languages(stream, J=3, M=128, rng=np.random.default_rng(0))
    assert len(alloc) <= 3                       # J slots -> at most J distinct languages
    assert sum(n for _, n in alloc) == 128
    assert all(n > 0 for _, n in alloc)


def test_allocation_never_exceeds_what_is_buffered():
    """A language that wins slots it cannot fill hands the slack to the other languages
    IN THE DRAW, not to unpicked ones — reaching outside the draw to top the example up
    would bend the proportional sampling. With a real buffer (50k against M=512) the
    shortfall never binds; only a near-empty buffer under-fills."""
    stream = _stream([10, 5, 0, 0])
    alloc = _draw_languages(stream, J=4, M=128, rng=np.random.default_rng(0))
    assert dict(alloc).keys() <= {0, 1}          # empty languages are never picked
    assert all(n <= [10, 5][l] for l, n in alloc)
    assert 0 < sum(n for _, n in alloc) <= 15
    assert _draw_languages(_stream([0, 0]), J=2, M=8, rng=np.random.default_rng(0)) == []


def test_consumption_is_proportional_to_occupancy():
    """The sampler's fixed point has to be the corpus's own language mix.

    Consumption proportional to buffer occupancy puts that fixed point at
    occupancy == arrival rate, so the buffer never has to drift away from the mix it is
    fed — which is what removes the warm-up transient. (Picking J DISTINCT languages
    ∝ occupancy and then also splitting ∝ occupancy gives consumption ∝ occupancy²,
    whose fixed point is occupancy ∝ sqrt(q): a composition the buffer must equilibrate
    into, costing the rarest languages ~14% of their texts on the way.)
    """
    counts = np.array([5000.0, 3000.0, 1500.0, 500.0])
    stream = _stream(counts)
    rng = np.random.default_rng(0)
    taken = np.zeros(4)
    # _draw_languages only proposes; `take` is what consumes. Not consuming holds
    # occupancy fixed, so this measures the draw alone.
    for _ in range(2000):
        for lang, n in _draw_languages(stream, J=4, M=256, rng=rng):
            taken[lang] += n
    assert np.abs(taken / taken.sum() - counts / counts.sum()).sum() < 0.02


def test_realised_marginal_matches_supply_in_a_closed_loop():
    """Arrivals in, draws out: the realised language mix must equal the supply mix."""
    supply = np.array([0.5, 0.3, 0.15, 0.05])
    rng = np.random.default_rng(0)
    stream = _stream(np.zeros(4))
    taken = np.zeros(4)
    for _ in range(400):
        for lang, n in enumerate(rng.multinomial(256, supply)):  # arrivals
            stream.buffers[lang].extend(["x"] * n)
            stream.counts[lang] += n
            stream.total += n
        for lang, n in _draw_languages(stream, J=2, M=256, rng=rng):
            taken[lang] += len(stream.take(lang, n))
    assert np.abs(taken / taken.sum() - supply).sum() < 0.05


def test_region_reuse_preserves_the_per_text_marginal():
    """Reusing each drawn tokenizer for ~R texts is what makes the pool dedup at 1000
    tokenizers; it must not bend the distribution a text's tokenizer is drawn from."""
    import prepare_tokfun_zarr as prep

    T, Lang, M = 60, 4, 512
    rng = np.random.default_rng(0)
    cond = rng.dirichlet(np.ones(T) * 0.3, size=Lang).T   # [T, Lang], columns sum to 1
    ids = np.arange(T)

    counts = np.zeros(T)
    distinct = []
    for e in range(150):
        cfg = Config(texts_per_example=M, languages_per_example=2, texts_per_region=6)
        r = np.random.default_rng(e)
        langs = np.repeat([0, 1], M // 2)
        toks = np.empty(M, dtype=np.int64)
        for lang in (0, 1):
            pos = np.flatnonzero(langs == lang)
            k = max(1, int(np.ceil(pos.size / cfg.texts_per_region)))
            cdf = np.cumsum(cond[:, lang])
            picks = np.minimum(np.searchsorted(cdf, r.random(k) * cdf[-1]), T - 1)
            toks[pos] = ids[picks[r.integers(0, k, size=pos.size)]]
        counts += np.bincount(toks, minlength=T)
        distinct.append(len(set(toks.tolist())))

    want = 0.5 * cond[:, 0] + 0.5 * cond[:, 1]
    assert np.abs(counts / counts.sum() - want).sum() < 0.1
    assert np.mean(distinct) < M / 4          # far fewer regions than texts
    assert prep.Config().texts_per_region > 0  # default keeps the dedup on
