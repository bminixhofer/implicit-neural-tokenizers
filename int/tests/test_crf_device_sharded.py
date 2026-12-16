"""Parity: row-sharded (shard_map) device CRF vs the replicated kernel.

Runs as a subprocess: the fake 4-device CPU platform must be configured before
JAX initializes.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_sharded_parity_subprocess():
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "")
                        + " --xla_force_host_platform_device_count=4").strip()
    r = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=env, capture_output=True, text=True, timeout=900,
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    assert r.returncode == 0, f"STDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    assert "SHARDED PARITY OK" in r.stdout


def _main():
    import numpy as np
    import jax
    import jax.numpy as jnp

    assert jax.device_count() == 4, jax.device_count()

    from int.crf_device import make_crf_device_fn, partition_edges
    from int.sharding import make_mesh
    from int.tokfun_loader import longest_slot_from_edges
    from int.tests.test_crf_device import L, _pad_csr, _random_rows

    mesh = make_mesh(tp_size=1, data_size=4)
    n_shards = 4

    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        M, N, S, d = 8, 12, 40, 3
        (csr, ref_edges, ref_gold, text_len, gold_slot, gold_ends,
         gold_valid) = _random_rows(rng, M, N, S, d, n_rows_filled=M - 1)
        s = rng.normal(size=S).astype(np.float32)
        u = rng.normal(size=(S, d)).astype(np.float32)
        v = rng.normal(size=(S, d)).astype(np.float32)

        # replicated (flat CSR)
        E_pad = csr["row"].size + 13
        flat = _pad_csr(csr, E_pad)
        # sharded (per-shard CSR, capacity chosen with headroom)
        e_local = int(max((csr["row"] // (M // n_shards) == k).sum()
                          for k in range(n_shards))) + 3
        er, eeb, edm, esl, offered = partition_edges(
            csr["row"], csr["eb"], csr["dm"], csr["slot"], M, n_shards,
            e_local)
        assert offered.max() <= e_local

        gold_args = (jnp.asarray(text_len), jnp.asarray(gold_slot),
                     jnp.asarray(gold_ends), jnp.asarray(gold_valid))
        fn_rep = make_crf_device_fn(M, N, L, d)
        fn_shd = make_crf_device_fn(M, N, L, d, mesh=mesh)

        longest = jnp.asarray(longest_slot_from_edges(
            csr["row"], csr["eb"], csr["dm"], csr["slot"], M, N))

        def loss_rep(s_, u_, v_):
            lz, g, psq = fn_rep(s_, u_, v_, jnp.asarray(flat["row"]),
                                jnp.asarray(flat["eb"]), jnp.asarray(flat["dm"]),
                                jnp.asarray(flat["slot"]), longest, *gold_args)
            return (lz - g).sum() + 0.29 * psq.sum(), (lz, g, psq)

        def loss_shd(s_, u_, v_):
            lz, g, psq = fn_shd(s_, u_, v_, jnp.asarray(er), jnp.asarray(eeb),
                                jnp.asarray(edm), jnp.asarray(esl), longest,
                                *gold_args)
            return (lz - g).sum() + 0.29 * psq.sum(), (lz, g, psq)

        args = (jnp.asarray(s), jnp.asarray(u), jnp.asarray(v))
        (nr, (lzr, gr, pqr)), grads_r = jax.jit(jax.value_and_grad(
            loss_rep, argnums=(0, 1, 2), has_aux=True))(*args)
        (ns, (lzs, gs_, pqs)), grads_s = jax.jit(jax.value_and_grad(
            loss_shd, argnums=(0, 1, 2), has_aux=True))(*args)

        np.testing.assert_allclose(np.asarray(lzs), np.asarray(lzr),
                                   rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(gs_), np.asarray(gr),
                                   rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(pqs), np.asarray(pqr),
                                   rtol=1e-6, atol=1e-6)
        for a, b in zip(grads_s, grads_r):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b),
                                       rtol=1e-5, atol=1e-6)
        print(f"seed={seed}: ok")
    print("SHARDED PARITY OK")


if __name__ == "__main__":
    _main()
