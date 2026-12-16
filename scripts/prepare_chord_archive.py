"""Fingerprint corpus for the initial NES covariance (step 1 of 3).

Samples `num_texts` training texts of the run's corpus, normalizes them with the reference row's
normalizer, and writes them with the INT table to an archive npz. Next: cache_pool_bitmaps.py decodes
the table rows on it, make_init_cov.py fits the covariance.

    python scripts/prepare_chord_archive.py --config configs/rl_base.yaml ... \\
        --int-checkpoint=<ckpt> --text_data_dir=<corpus>/train --rl-reference-int-id=16 \\
        --num-texts=96 --text-bytes=4096 --out=<dir>/archive.npz
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax  # noqa: E402
import numpy as np  # noqa: E402
import torchax  # noqa: E402

from int.attention import override_torchax_scaled_dot_product_attention  # noqa: E402
from int.checkpoint import int_embedding_table  # noqa: E402
from int.config import parse_config  # noqa: E402
from int.sharding import make_mesh  # noqa: E402
from train_rl import SingleLanguageTextSampler  # noqa: E402
from zett.rl_config import RLConfig  # noqa: E402
from zett.sampler import IntTPUSampler  # noqa: E402


@dataclass
class ArchiveConfig(RLConfig):
    out: str = "artifacts/archive.npz"
    num_texts: int = 4
    text_bytes: int = -1  # <= 0: int_tokenizer_maxlen


def build(config: ArchiveConfig, sampler) -> None:
    ts = SingleLanguageTextSampler(config.text_data_dir, config.embedding_dim, config.rl_language, config.seed)
    text_bytes = config.int_tokenizer_maxlen if config.text_bytes <= 0 else config.text_bytes
    # cut at a UTF-8 boundary before normalizing
    texts = [t.encode("utf-8")[:text_bytes].decode("utf-8", errors="ignore")
             for t in ts.next_texts(config.num_texts)]
    table = int_embedding_table(sampler.int_cfg, sampler.int_weights)
    ref = config.rl_reference_int_id
    ref_norm = int(np.argmax(table[ref][: sampler.vocab_emb_size] @ sampler._normalizer_proj))
    normalizer = sampler.normalizers_by_id[ref_norm]
    # segment_bits needs a row width that is a multiple of 8
    width = ((text_bytes + 7) // 8) * 8
    chunks = [bytes(normalizer(t))[:width] for t in texts]
    corpus_bytes = np.zeros((len(chunks), width), dtype=np.uint8)
    corpus_len = np.zeros(len(chunks), dtype=np.int32)
    for i, b in enumerate(chunks):
        corpus_bytes[i, : len(b)] = np.frombuffer(b, dtype=np.uint8)
        corpus_len[i] = len(b)
    print(f"corpus: {len(chunks)} texts x {width} B = {corpus_len.sum()} bytes, "
          f"normalizer {ref_norm} (from reference row {ref})")

    out = Path(config.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, latents=table.astype(np.float32), corpus_bytes=corpus_bytes, corpus_len=corpus_len,
        normalizer_id=ref_norm, reference_int_id=ref,
        meta_int_checkpoint=str(config.int_checkpoint), meta_text_data_dir=str(config.text_data_dir),
        meta_num_texts=config.num_texts, meta_text_bytes=text_bytes)
    print(f"wrote {out}")


def main(config: ArchiveConfig) -> None:
    mesh = make_mesh(tp_size=config.tp_size, data_size=config.data_size)
    with torchax.default_env() as env, jax.set_mesh(mesh):
        override_torchax_scaled_dot_product_attention(env, config.attention_implementation, mesh)
        build(config, IntTPUSampler(config, env, mesh))


if __name__ == "__main__":
    main(parse_config(ArchiveConfig))
