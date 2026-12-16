"""Per-byte token-boundary bitmaps of every INT table row on the archive corpus (step 2 of 3).

Each row's vocabulary comes from the sampler's own BFS (the vocabulary a training step would use) and
segments the archive texts of prepare_chord_archive.py. Shards make interrupted runs resumable.
Next: make_init_cov.py.

    python scripts/cache_pool_bitmaps.py --config configs/rl_base.yaml ... \\
        --int-checkpoint=<ckpt> --archive=<dir>/archive.npz --out=<dir>/rows_sampler.npz
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from int.config import parse_config  # noqa: E402
from zett.rl_config import RLConfig  # noqa: E402


@dataclass
class CachePoolConfig(RLConfig):
    archive: str = "artifacts/archive.npz"
    out: str = "artifacts/rows_sampler.npz"
    bitmap_shard_rows: int = 128


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def sampler_vocab_fn(sampler):
    """`vocab_fn(z)` -> one (blob, offsets, readout) per latent, from `IntTPUSampler.sample_vocab` with the
    reserved specials laid out as `IntTPUSampler.decode` does. `z` must have `num_tokenizers_per_step`
    rows. `.stats` collects (frontier_peak, raw_tokens, kept_tokens) per latent in call order."""
    import jax
    import jax.numpy as jnp

    from int.host_decode import token_lengths_from_offsets, vocab_blob
    from zett import special_tokens as special_lib

    cfg = sampler.cfg
    special_readout = special_lib.zero_readout(cfg, sampler.readout_width)
    stats: list[tuple[int, int, int]] = []

    def fn(z):
        vocab = sampler.sample_vocab(jnp.asarray(np.asarray(z, dtype=np.float32)))
        token_bytes = np.asarray(jax.device_get(vocab["token_bytes_buffer"]), np.uint8)
        token_readout = np.asarray(jax.device_get(vocab["token_readout"]), np.float32)
        token_offsets = np.asarray(jax.device_get(vocab["token_offsets"]))
        total = np.asarray(jax.device_get(vocab["total_tokens"])).astype(np.int64)
        raw_total = np.asarray(
            jax.device_get(vocab.get("raw_total_tokens", vocab["total_tokens"]))
        ).astype(np.int64)
        frontier = vocab.get("frontier_offered")
        peak = (np.asarray(jax.device_get(frontier)).max(axis=1)
                if frontier is not None else np.zeros(len(z), np.int64))
        out = []
        for k in range(len(z)):
            raw = int(total[k])
            b, lengths, n, _dupes, readout, _rows = special_lib.prepend(
                token_bytes[k],
                token_lengths_from_offsets(token_offsets[k], raw),
                raw, cfg, capacity=int(cfg.vocab_size),
                token_readout=token_readout[k], special_readout=special_readout,
            )
            blob, off = vocab_blob(b, lengths, n)
            out.append((blob, off, readout[:n].astype(np.float16)))
            stats.append((int(peak[k]), int(raw_total[k]), int(n)))
        return out

    fn.stats = stats
    return fn


def bitmaps_for_latents(vocab_fn, chunk_bytes, chunk_len, band, latents, lanes):
    """(bitmaps [M, n_texts * width], token_counts [M]) of `latents`, segmenting with `segment_bits`
    (the rust twin of the temperature-0 host decode). The last chunk is padded to `lanes`."""
    from int.host_decode import segment_bits

    latents = np.asarray(latents, dtype=np.float32)
    bits_out, count_out = [], []
    for i in range(0, len(latents), lanes):
        z = latents[i:i + lanes]
        n_real = len(z)
        if n_real < lanes:
            z = np.concatenate([z, np.repeat(z[-1:], lanes - n_real, axis=0)])
        triples = vocab_fn(z)
        bits, counts = segment_bits(
            chunk_bytes, chunk_len,
            [t[0] for t in triples], [t[1] for t in triples], [t[2] for t in triples],
            band,
        )
        rows = np.unpackbits(np.asarray(bits), axis=2)[:n_real, :, :chunk_bytes.shape[1]]
        bits_out.append(rows.reshape(n_real, -1))
        count_out.append(np.asarray(counts)[:n_real].sum(axis=1))
    return (np.concatenate(bits_out).astype(np.float32),
            np.concatenate(count_out).astype(np.float64))


def main(cfg):
    import jax
    import torchax
    from int.attention import override_torchax_scaled_dot_product_attention
    from int.checkpoint import int_embedding_table
    from int.sharding import make_mesh
    from zett.sampler import IntTPUSampler

    archive = np.load(cfg.archive, allow_pickle=False)
    latents = archive["latents"].astype(np.float32)
    n_rows = len(latents)
    if cfg.bitmap_shard_rows < 1:
        raise ValueError("bitmap_shard_rows must be positive")
    out = Path(cfg.out)
    shards = out.with_suffix(".shards")
    shards.mkdir(parents=True, exist_ok=True)
    corpus = np.ascontiguousarray(archive["corpus_bytes"], dtype=np.uint8)
    lengths = np.ascontiguousarray(archive["corpus_len"], dtype=np.int32)
    width = corpus.shape[1]
    config = asdict(cfg)
    # everything that can change a decode
    decode_cfg = {k: v for k, v in config.items() if k.startswith("int_")}
    decode_cfg.update(vocab_size=cfg.vocab_size, compute_dtype=cfg.compute_dtype,
                      attention_implementation=cfg.attention_implementation)
    manifest = dict(latents_digest=digest(latents), corpus_digest=digest(corpus, lengths),
                    count=n_rows, width=width, shard_rows=cfg.bitmap_shard_rows, decode=decode_cfg)
    manifest = json.loads(json.dumps(manifest, default=str))
    manifest_path = shards / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"Cache provenance changed; choose a new --out: {shards}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    mesh = make_mesh(tp_size=cfg.tp_size, data_size=cfg.data_size)
    start = time.monotonic()
    with torchax.default_env() as env, jax.set_mesh(mesh):
        override_torchax_scaled_dot_product_attention(env, cfg.attention_implementation, mesh)
        sampler = IntTPUSampler(cfg, env, mesh)
        table = int_embedding_table(sampler.int_cfg, sampler.int_weights)
        if not np.allclose(table, latents, atol=1e-5, rtol=0):
            raise ValueError("Checkpoint tokenizer table differs from the archive's")
        band = int(sampler.int_cfg.tok_function.boundary_conv_kernel)
        vocab_fn = sampler_vocab_fn(sampler)
        paths = []
        for lo in range(0, n_rows, cfg.bitmap_shard_rows):
            hi = min(lo + cfg.bitmap_shard_rows, n_rows)
            path = shards / f"{lo:06d}_{hi:06d}.npz"
            paths.append(path)
            if not path.exists():
                stat_start = len(vocab_fn.stats)
                bits, counts = bitmaps_for_latents(
                    vocab_fn, corpus, lengths, band, latents[lo:hi], cfg.num_tokenizers_per_step)
                stats = np.asarray(vocab_fn.stats[stat_start:stat_start + hi - lo], dtype=np.int64)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, bits=np.packbits(bits.astype(np.uint8), axis=1),
                                        counts=counts, stats=stats)
                os.replace(tmp, path)
            print(f"{hi}/{n_rows} tokenizers cached; {time.monotonic() - start:.1f}s elapsed", flush=True)

    packed, counts, stats = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            packed.append(d["bits"])
            counts.append(d["counts"])
            stats.append(d["stats"])
    counts = np.concatenate(counts)
    tmp = out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, bits=np.concatenate(packed), counts=counts,
            stats=np.concatenate(stats), n_positions=len(lengths) * width,
            text_width=width, corpus_bytes=corpus, corpus_len=lengths,
            latents=latents, n_rows=n_rows, reference_int_id=int(archive["reference_int_id"]),
            normalizer_id=int(archive["normalizer_id"]), band_size=band,
            tpb=counts / lengths.sum(), metadata_json=json.dumps(manifest, sort_keys=True))
    os.replace(tmp, out)
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main(parse_config(CachePoolConfig))
