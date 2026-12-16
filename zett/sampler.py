"""Realize INT tokenizer embeddings as tokenizers on TPU.

`IntTPUSampler.sample_vocab` reconstructs one vocabulary per lane (BFS over the
INT trie, sharded one lane per device along `k_axes`), `score_texts` byte-encodes
texts against it, and `decode` CRF-segments them on the host.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import NamedSharding, PartitionSpec as P

from int.checkpoint import int_embedding_table, load_int_checkpoint, split_int_embedding, tok_embed_sizes
from int.host_decode import host_tokenize_decode_unigram, token_lengths_from_offsets
from int.infer import _cache_layout_for_vocab, _make_vocab_loop, _packed_dim, split_readout, token_buffer_rows
from int.metrics import capacity_report
from int.model import TokenizerINT, VocabINT
from int.normalization import load_normalizers_for_checkpoint
from int.sharding import to_global
from zett import special_tokens as special_lib
from zett.conditioning import TokenizerConditioning
from zett.config import ZettConfig
from zett.pg import gold_path

HN_FIELD_NAMES = ("hn_ids", "hn_mask", "valid_slot", "token_byte_len")
VOCAB_STAT_FIELD_NAMES = (
    "vocab_raw_tokens",
    "vocab_kept_tokens",
    "vocab_truncated_tokens",
)
ALM_FIELD_NAMES = (
    "teacher_input_ids",
    "teacher_attention_mask",
    "teacher_labels",
    "alm_align_student",
    "alm_align_teacher",
    "alm_align_ok",
)

@jax.tree_util.register_dataclass
@dataclass
class TokenizerBatch:
    """Everything a scorer step needs for one tokenizer (torch tensors on the JAX device)."""
    input_ids: torch.Tensor                 # [B, L] int32, indices into V
    attention_mask: torch.Tensor            # [B, L] bool
    labels: torch.Tensor                    # [B, L] int64
    int_embed: Optional[torch.Tensor] = None  # [D] per-tokenizer INT latent
    # Positions scored by the bpb reward / by the co-training CE (None = all attended).
    reward_keep_mask: Optional[torch.Tensor] = None  # [B, L] bool
    ce_keep_mask: Optional[torch.Tensor] = None      # [B, L] bool

    hn_ids: Optional[torch.Tensor] = None                # [V, surface_maxlen] int32
    hn_mask: Optional[torch.Tensor] = None               # [V, surface_maxlen] bool
    valid_slot: Optional[torch.Tensor] = None            # [V] bool
    token_byte_len: Optional[torch.Tensor] = None        # [V] int32
    vocab_raw_tokens: Optional[torch.Tensor] = None      # scalar int32
    vocab_kept_tokens: Optional[torch.Tensor] = None     # scalar int32
    vocab_truncated_tokens: Optional[torch.Tensor] = None  # scalar int32

    # ALM: teacher = the LLM on its own tokenizer; alignments map tokens to shared chunks.
    teacher_input_ids: Optional[torch.Tensor] = None      # [B, Lt] int32
    teacher_attention_mask: Optional[torch.Tensor] = None  # [B, Lt] bool
    teacher_labels: Optional[torch.Tensor] = None         # [B, Lt] int64
    alm_align_student: Optional[torch.Tensor] = None      # [B, L, C] bool
    alm_align_teacher: Optional[torch.Tensor] = None      # [B, Lt, C] bool
    alm_align_ok: Optional[torch.Tensor] = None           # [B] bool


def _build_surface_form_matrix(
    token_bytes_list: list[bytes],
    vocab_size: int,
    surface_maxlen: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Left-aligned [vocab_size, surface_maxlen] byte matrix and mask (longer tokens keep their head)."""
    surface = np.zeros((vocab_size, surface_maxlen), dtype=np.uint8)
    mask = np.zeros((vocab_size, surface_maxlen), dtype=np.bool_)
    for i in range(min(len(token_bytes_list), vocab_size)):
        b = token_bytes_list[i][:surface_maxlen]
        if not b:
            continue
        surface[i, :len(b)] = np.frombuffer(b, dtype=np.uint8)
        mask[i, :len(b)] = True
    return surface, mask


def _validate_token_ids(input_ids: np.ndarray, attention_mask: np.ndarray, vocab_size: int, context: str) -> None:
    valid_ids = np.asarray(input_ids)[np.asarray(attention_mask, dtype=np.bool_)]
    if valid_ids.size and (valid_ids.min() < 0 or valid_ids.max() >= vocab_size):
        raise ValueError(
            f"{context} produced token ids outside [0, {vocab_size}): "
            f"min={int(valid_ids.min())}, max={int(valid_ids.max())}"
        )


class IntTPUSampler:
    """Realize K tokenizer embeddings at once, one per shard along the `k_axes` mesh axes
    (("data",) when K == data_size, ("data", "fsdp") when K == data_size * fsdp_size)."""

    def __init__(self, cfg: ZettConfig, env, mesh):
        self.cfg = cfg
        self.env = env
        self.mesh = mesh
        assert cfg.int_checkpoint, "int_checkpoint must be set"
        self._load_int(cfg.int_checkpoint, cfg.int_step)
        self._load_normalizers()

        K = cfg.num_tokenizers_per_step
        data_size, fsdp_size = mesh.shape["data"], mesh.shape["fsdp"]
        if K == data_size:
            self.k_axes: tuple[str, ...] = ("data",)
        elif K == data_size * fsdp_size:
            self.k_axes = ("data", "fsdp")
        else:
            raise AssertionError(
                f"num_tokenizers_per_step must be data_size or data_size * fsdp_size "
                f"(got K={K}, data_size={data_size}, fsdp_size={fsdp_size})"
            )
        self.k_spec = P(self.k_axes)
        self.k_sharding = NamedSharding(mesh, self.k_spec)

        # Identity with a replicated output: makes k-sharded arrays host-readable on a pod.
        self._replicate_fn = jax.jit(lambda x: x, out_shardings=NamedSharding(mesh, P()))
        self.sample_fns = {}
        self.packed_init = None
        self._decode_pool: ThreadPoolExecutor | None = None
        # Lane latent -> conditioning vector for the hypernet.
        self.conditioning = TokenizerConditioning(
            cfg.hypernet.int_embedding_kind, int_embedding_table(self.int_cfg, self.int_weights)
        )
        # Metrics of the latest decode; the train loop logs them.
        self.last_sample_metrics: dict[str, float] = {}
        self.teacher_byte_vocab = None
        self.teacher_backend = None
        if cfg.alm_enabled:
            from transformers import AutoTokenizer

            self.teacher_backend = AutoTokenizer.from_pretrained(cfg.llm_name).backend_tokenizer
            self.teacher_byte_vocab = self.teacher_backend.get_vocab_bytes()

    def _load_int(self, checkpoint: str, step: int) -> None:
        int_cfg, raw_weights, _step = load_int_checkpoint(checkpoint, step)
        self.int_cfg = int_cfg
        replicated = NamedSharding(self.mesh, P())
        self.int_weights = {k: to_global(np.asarray(v), replicated) for k, v in raw_weights.items()}
        self.vocab_weights = {
            k[len("vocab_int."):]: v for k, v in self.int_weights.items() if k.startswith("vocab_int.")
        }
        # The tok function's own copy of the trunk (set_tok_vocab_weights); None = the vocabulary's.
        self.tok_vocab_weights = None
        self.int_model = TokenizerINT(int_cfg)
        self.int_vocab_model = VocabINT(int_cfg.vocab)
        self.vocab_emb_size, self.tok_emb_size = tok_embed_sizes(int_cfg)

    def _load_normalizers(self) -> None:
        cfg = self.cfg
        if cfg.int_tokenizers_dataset:
            self.int_cfg.tokenizers_dataset = cfg.int_tokenizers_dataset
        loaded = load_normalizers_for_checkpoint(
            cfg.int_checkpoint,
            tokenizers_dataset=cfg.int_tokenizers_dataset,
            fallback_dataset=self.int_cfg.tokenizers_dataset,
        )
        self.normalizers = loaded
        self.normalizers_by_id = loaded.by_normalizer_id
        # normalizer logits = tev @ in_proj.T @ head.T, premultiplied: [vocab_emb_size, num_norm].
        in_proj = np.asarray(jax.device_get(self.int_weights["vocab_int.tokenizer_in_proj.weight"]))
        head = np.asarray(jax.device_get(self.int_weights["vocab_int.normalizer_head.weight"]))
        self._normalizer_proj = (in_proj.T @ head.T).astype(np.float32)

    def set_tok_vocab_weights(self, tok_vocab_weights: dict) -> None:
        """Give the tok function its own copy of the trunk (``vocab_int.*``, prefix stripped)."""
        if self.tok_vocab_weights is None:
            self.sample_fns = {}
        self.tok_vocab_weights = tok_vocab_weights

    def _build_sample_fn(self, temperature: float):
        cfg = self.cfg
        env = self.env
        int_cfg = self.int_cfg
        max_completions = cfg.int_max_completions
        max_width = cfg.int_max_width
        bfs_batch_size = cfg.int_bfs_batch_size
        dual = self.tok_vocab_weights is not None
        cache_layout = _cache_layout_for_vocab(int_cfg.vocab, cfg.int_max_depth)
        packed_dim = _packed_dim(cache_layout, 2 if dual else 1)
        num_past_bytes = cache_layout.num_past_bytes
        # The reserved specials are spliced in after the decode, so the
        # reconstruction may fill at most vocab_size - S slots.
        special_lib.validate(cfg, max_token_bytes=num_past_bytes, band=int_cfg.tok_function.boundary_conv_kernel)
        real_vocab_capacity = max(cfg.vocab_size - special_lib.num_special(cfg), 0)
        # Score-head width: s plus u and v_tok of the aggregate context.
        self.readout_width = 1 + 2 * max(0, int_cfg.tok_function.ctx_dim)
        vocab_loop = _make_vocab_loop(
            env, self.int_vocab_model, cfg.int_score_threshold, cfg.int_max_depth, cache_layout,
            temperature=temperature,
        )
        token_rows = token_buffer_rows(max_completions, bfs_batch_size)
        int_hidden = int_cfg.vocab.hidden_size

        # BFS init: 256 root candidates (byte ids 0..255, parent -1, score 1). The
        # buffer is 2 * max_width rows: the BFS reads its logical width as half of it.
        # One template for all sample fns (GBs at two trunks).
        if self.packed_init is None or self.packed_init.shape[1] != packed_dim:
            init_meta_fp32 = jnp.zeros((2 * max_width, 3), dtype=jnp.float32)
            init_meta_fp32 = init_meta_fp32.at[:256, 0].set(jnp.arange(256, dtype=jnp.float32))
            init_meta_fp32 = init_meta_fp32.at[:, 1].set(-1.0)
            init_meta_fp32 = init_meta_fp32.at[:256, 2].set(1.0)
            self.packed_init = jnp.zeros((2 * max_width, packed_dim), dtype=jnp.uint32).at[:, :3].set(
                init_meta_fp32.view(jnp.uint32)
            )
        current_packed_init = self.packed_init

        def sample_one(int_weights, vocab_weights, tok_vocab_weights, tok_embed_vocab, rng_key,
                       current_packed_init):
            """Single tokenizer: BFS reconstruction (token bytes + score readout)."""
            (token_bytes_buffer, _hidden, token_readout, _cp, _np, _nac, raw_total_tokens, token_offsets,
             frontier_offered) = vocab_loop(
                batch_size=bfs_batch_size,
                vocab_weights=vocab_weights,
                score_head_weight=int_weights["score_head.weight"],
                tokenizer_id=None,
                token_bytes_buffer=jnp.zeros((token_rows, num_past_bytes), dtype=jnp.uint8),
                token_hidden_buffer=jnp.zeros((token_rows, int_hidden), dtype=jnp.float32),
                current_packed=current_packed_init,
                next_packed=jnp.zeros((2 * max_width, packed_dim), dtype=jnp.uint32),
                n_active_candidates=jnp.array(256, dtype=jnp.int32),
                token_offset=jnp.array(0, dtype=jnp.int32),
                rng_key=rng_key if temperature > 0.0 else None,
                tokenizer_embed=tok_embed_vocab,
                tok_vocab_weights=tok_vocab_weights,
            )
            token_offsets = jnp.minimum(token_offsets, jnp.int32(min(max_completions, real_vocab_capacity)))
            total_tokens = token_offsets[-1] if token_offsets.shape[0] > 0 else jnp.int32(0)
            return (token_bytes_buffer[:max_completions], token_readout[:max_completions], token_offsets,
                    total_tokens, raw_total_tokens, frontier_offered)

        def shard_body(int_weights, vocab_weights, tok_vocab_weights, tev, keys, current_packed_init):
            out = sample_one(int_weights, vocab_weights, tok_vocab_weights, tev[0], keys[0], current_packed_init)
            return tuple(x[None] for x in out)

        sharded = jax.shard_map(
            shard_body,
            mesh=self.mesh,
            in_specs=(P(), P(), P(), self.k_spec, self.k_spec, P()),
            out_specs=tuple(self.k_spec for _ in range(6)),
            check_vma=False,
        )

        def sample_fn(int_weights, vocab_weights, tok_vocab_weights, tev, keys):
            return sharded(int_weights, vocab_weights, tok_vocab_weights, tev, keys, current_packed_init)

        if jax.process_count() == 1:
            return jax.jit(sample_fn)
        # Pod: replicate the host-read outputs so the decode thread never triggers a collective.
        replicated = NamedSharding(self.mesh, P())
        return jax.jit(sample_fn, out_shardings=tuple(replicated for _ in range(6)))

    def sample_vocab(self, z: jax.Array, temperature: float = 0.0, rng: jax.Array | None = None) -> dict:
        """Reconstruct one vocabulary per shard from the latents z [K, D]: the greedy BFS,
        or at temperature > 0 the BFS sampled with key `rng`."""
        cfg = self.cfg
        K = cfg.num_tokenizers_per_step
        if jax.process_count() > 1:
            z = self._replicate_fn(z)
        tev, _ = split_int_embedding(self.int_cfg, z)
        if temperature not in self.sample_fns:
            self.sample_fns[temperature] = self._build_sample_fn(temperature)
        keys = to_global(np.asarray(jax.random.split(rng if rng is not None else jax.random.PRNGKey(0), K)),
                         self.k_sharding)
        (token_bytes_buffer, token_readout, token_offsets, total_tokens, raw_total_tokens,
         frontier_offered) = self.sample_fns[temperature](
            self.int_weights, self.vocab_weights, self.tok_vocab_weights, tev, keys)
        int_embed = z
        if cfg.hypernet.int_embedding_kind != "none":
            int_embed = self.conditioning(z)
        return dict(
            token_bytes_buffer=token_bytes_buffer,
            token_readout=token_readout,              # [K, max_completions, readout_width] f32
            token_offsets=token_offsets,
            total_tokens=total_tokens,
            raw_total_tokens=raw_total_tokens,
            frontier_offered=frontier_offered,        # [K, max_depth] pre-cap frontier sizes
            int_embed=int_embed,
            tev=tev,
            K=K,
        )

    def score_texts(
        self,
        vocab: dict,
        per_core_texts: list[list[str]],
        *,
        normalizer_id: int | None = None,
        maxlen: int | None = None,
        window_side: str = "head",
    ) -> dict:
        """Byte-encode per_core_texts [K][B] against a sampled vocab.

        `maxlen` is the byte window fed to the CRF (None = int_tokenizer_maxlen),
        anchored at the head or (snapped to a UTF-8 boundary) the tail of each
        text; `window_start_np` [K, B] records the anchor. `normalizer_id` pins
        the normalizer instead of predicting it from each lane's embedding.
        """
        cfg = self.cfg
        K = vocab["K"]
        assert len(per_core_texts) == K
        if window_side not in ("head", "tail"):
            raise ValueError(f"window_side must be head|tail, got {window_side!r}")
        if maxlen is None:
            maxlen = self.int_cfg.tok_function.maxlen if cfg.int_tokenizer_maxlen < 0 else cfg.int_tokenizer_maxlen
        maxlen = int(maxlen)
        if normalizer_id is None:
            tev_host = np.asarray(jax.device_get(vocab["tev"]))
            normalizer_id_per_k = (tev_host @ self._normalizer_proj).argmax(axis=-1)
        else:
            normalizer_id_per_k = np.full((K,), int(normalizer_id), dtype=np.int64)

        B = len(per_core_texts[0])
        text_bytes_np = np.zeros((K, B, maxlen), dtype=np.int32)
        text_len_np = np.zeros((K, B), dtype=np.int32)
        text_raw_len_np = np.zeros((K, B), dtype=np.int32)
        window_start_np = np.zeros((K, B), dtype=np.int32)
        for k, texts in enumerate(per_core_texts):
            normalizer = self.normalizers_by_id[int(normalizer_id_per_k[k])]
            for i, text in enumerate(texts):
                raw_full = normalizer(text)
                text_raw_len_np[k, i] = len(raw_full)
                start = 0
                if window_side == "tail" and len(raw_full) > maxlen:
                    start = len(raw_full) - maxlen
                    while start < len(raw_full) and (raw_full[start] & 0xC0) == 0x80:
                        start += 1
                raw = list(raw_full[start:start + maxlen])
                text_bytes_np[k, i, :len(raw)] = raw
                text_len_np[k, i] = len(raw)
                window_start_np[k, i] = start

        out = {k: v for k, v in vocab.items() if k != "tev"}
        out.update(
            text_bytes_np=text_bytes_np,
            text_raw_len_np=text_raw_len_np,
            text_len_np=text_len_np,
            window_start_np=window_start_np,
            B=B,
        )
        return out

    def decode(
        self, fwd: dict, truncation_side: str = "right", capacity: int | None = None,
        temperature: float = 0.0, seed: int | None = None, emit_vocab_pg: bool = False,
    ) -> list[dict]:
        """Host stage: Viterbi-segment the texts of `fwd` (or sample at temperature > 0,
        seeded per lane from `seed`) and emit one numpy dict per lane.

        `truncation_side` is which end of a text is dropped when it exceeds
        block_size tokens; `capacity` caps the final vocabulary (specials included).
        A sampled decode adds the path and its vocabulary for the policy gradient,
        `emit_vocab_pg` the raw BFS emission.
        """
        cfg = self.cfg
        K, B = fwd["K"], fwd["B"]
        tok_cfg = self.int_cfg.tok_function
        block_size = cfg.block_size
        vocab_size = cfg.vocab_size
        surface_bytes = cfg.hypernet.surface_maxlen_bytes
        if truncation_side not in ("right", "left"):
            raise ValueError(f"truncation_side must be 'right' or 'left', got {truncation_side!r}")

        total_tokens_h = bfs_total_tokens_h = np.asarray(jax.device_get(fwd["total_tokens"])).astype(np.int64)
        raw_total_tokens_h = np.asarray(jax.device_get(fwd["raw_total_tokens"])).astype(np.int64)
        text_bytes_np, text_len_np = fwd["text_bytes_np"], fwd["text_len_np"]
        text_raw_len_np = fwd["text_raw_len_np"]
        window_start_np = fwd["window_start_np"]
        int_embed_h = np.asarray(jax.device_get(fwd["int_embed"]))
        input_ids_np = np.zeros((K, B, block_size), dtype=np.int32)
        attn_mask_np = np.zeros((K, B, block_size), dtype=bool)
        if self._decode_pool is None:
            self._decode_pool = ThreadPoolExecutor(max_workers=K)
        if temperature > 0.0 and seed is None:
            raise ValueError("a sampled decode needs a seed (every host must draw the same paths)")

        t_xfer = time.perf_counter()
        token_bytes_all = np.asarray(jax.device_get(fwd["token_bytes_buffer"]), dtype=np.uint8)
        token_readout_all = np.asarray(jax.device_get(fwd["token_readout"]), dtype=np.float32)
        token_offsets_all = np.asarray(jax.device_get(fwd["token_offsets"]))
        transfer_seconds = time.perf_counter() - t_xfer

        # Splice the reserved specials in at ids 0..S-1 (reconstructed tokens shift
        # up by S). Lengths are explicit per token from here on: the buffer is no
        # longer length-sorted.
        special_readout = special_lib.zero_readout(cfg, self.readout_width)
        prepped = [
            special_lib.prepend(
                token_bytes_all[k],
                token_lengths_from_offsets(token_offsets_all[k], int(total_tokens_h[k])),
                int(total_tokens_h[k]), cfg, capacity=vocab_size,
                token_readout=token_readout_all[k],
                special_readout=special_readout,
            )
            for k in range(K)
        ]
        # The capped vocabulary is a prefix of the uncapped layout.
        cap = vocab_size if capacity is None else min(int(capacity), vocab_size)
        vocabs = [(b, lengths[:min(total, cap)], min(total, cap)) for (b, lengths, total, _, _, _) in prepped]
        readouts = [None if r is None else r[:vocabs[k][2]] for k, (_, _, _, _, r, _) in enumerate(prepped)]
        duplicates_h = np.array([d for (_, _, _, d, _, _) in prepped], dtype=np.int64)
        total_tokens_h = np.array([v[2] for v in vocabs], dtype=np.int64)
        # A reserved surface the reconstruction already contained was relocated, not added.
        offered_tokens_h = raw_total_tokens_h + special_lib.num_special(cfg) - duplicates_h
        truncated_tokens_h = np.maximum(offered_tokens_h - total_tokens_h, 0)

        def decode_one(k: int):
            token_bytes_k, token_lengths_k, total_tokens_k = vocabs[k]
            s_k, u_k, vtok_k = split_readout(readouts[k], tok_cfg.ctx_dim)
            s_k = special_lib.score_bias(s_k, cfg)
            t_crf = time.perf_counter()
            iid_k, am_k = host_tokenize_decode_unigram(
                text_bytes=text_bytes_np[k], text_len=text_len_np[k],
                token_scores=s_k, token_u=u_k, token_vtok=vtok_k,
                token_bytes=token_bytes_k,
                token_lengths=token_lengths_k, total_tokens=total_tokens_k,
                max_block_size=block_size, vocab_size=vocab_size,
                band_size=tok_cfg.boundary_conv_kernel,
                temperature=temperature,
                rng=np.random.default_rng([seed, k]) if temperature > 0.0 else None,
                truncation_side=truncation_side,
            )
            crf_seconds = time.perf_counter() - t_crf
            surface_k = np.array(token_bytes_k[:vocab_size, :surface_bytes], dtype=np.uint8)
            if surface_k.shape[0] < vocab_size:
                surface_k = np.pad(surface_k, ((0, vocab_size - surface_k.shape[0]), (0, 0)))
            surface_lengths_k = np.zeros(vocab_size, dtype=np.uint32)
            surface_lengths_k[:total_tokens_k] = token_lengths_k[:total_tokens_k]
            lengths_k = surface_lengths_k[np.clip(iid_k, 0, vocab_size - 1)]
            covered_k = np.where(am_k, lengths_k, 0).sum(axis=1).astype(np.int32)
            # Absolute byte offset of the first kept token in the normalized text.
            if truncation_side == "left":
                byte_start_k = (window_start_np[k] + np.maximum(text_len_np[k] - covered_k, 0)).astype(np.int32)
            else:
                byte_start_k = window_start_np[k].astype(np.int32)
            pg_k = {}
            if temperature > 0.0:
                # Path ends relative to the decoded byte window, which the PG band indexes.
                pg_k["decode_token_bytes"] = np.ascontiguousarray(token_bytes_k[:total_tokens_k], dtype=np.uint8)
                pg_k["decode_token_lengths"] = np.asarray(token_lengths_k[:total_tokens_k], dtype=np.int32)
                pg_k["gold_end"], pg_k["gold_band"], pg_k["gold_valid"] = gold_path(
                    iid_k, am_k, token_lengths_k, byte_start_k - window_start_np[k].astype(np.int32),
                )
            if emit_vocab_pg:
                # The raw BFS emission: no specials, no capacity cut.
                bfs_total_k = int(bfs_total_tokens_h[k])
                pg_k["bfs_token_bytes"] = np.ascontiguousarray(token_bytes_all[k][:bfs_total_k], dtype=np.uint8)
                pg_k["bfs_token_lengths"] = token_lengths_from_offsets(
                    token_offsets_all[k], bfs_total_k).astype(np.int32)
            return iid_k, am_k, surface_k, surface_lengths_k, byte_start_k, crf_seconds, pg_k

        decoded = list(self._decode_pool.map(decode_one, range(K)))
        for k, (iid_k, am_k, *_rest) in enumerate(decoded):
            input_ids_np[k] = iid_k
            attn_mask_np[k] = am_k
        _validate_token_ids(input_ids_np, attn_mask_np, vocab_size, "INT decode")

        raw_total = float(offered_tokens_h.sum())
        window_dropped = np.maximum(
            np.asarray(text_raw_len_np, dtype=np.int64) - np.asarray(text_len_np, dtype=np.int64), 0
        )
        # BFS frontier fill (pre-cap, can exceed 1): a full frontier silently drops the deep end.
        frontier_h = np.asarray(jax.device_get(fwd["frontier_offered"]), dtype=np.int64)
        width = cfg.int_max_width
        self.last_sample_metrics.update({
            **capacity_report(
                "vocab_bfs_frontier",
                fill=float(frontier_h.max(initial=0)) / max(width, 1),
                dropped=float(np.maximum(frontier_h - width, 0).sum()),
                offered=float(max(frontier_h.sum(), 1)),
                extras={"peak": float(frontier_h.max(initial=0))},
            ),
            **capacity_report(
                "vocab_recon",
                dropped=float(truncated_tokens_h.sum()),
                offered=max(raw_total, 1.0),
                extras={
                    "offered_total": raw_total,
                    "kept_total": float(total_tokens_h.sum()),
                    "offered_per_tokenizer": float(offered_tokens_h.mean()),
                    "kept_per_tokenizer": float(total_tokens_h.mean()),
                    "dropped_per_tokenizer": float(truncated_tokens_h.mean()),
                    "special_duplicates_per_tokenizer": float(duplicates_h.mean()),
                },
            ),
            **capacity_report(
                "text_window",
                dropped=float(window_dropped.sum()),
                offered=max(float(np.asarray(text_raw_len_np, dtype=np.int64).sum()), 1.0),
                extras={
                    "truncated_row_fraction": float((window_dropped > 0).mean()),
                    "dropped_bytes_per_text": float(window_dropped.mean()),
                },
            ),
            "timing/decode_transfer_seconds_per_shard": transfer_seconds / K,
            "timing/decode_crf_seconds_per_shard": float(np.mean([d[5] for d in decoded])),
        })

        return [
            {
                "surface_form_matrix": decoded[k][2],
                "surface_lengths": decoded[k][3],
                "input_ids": input_ids_np[k],
                "attention_mask": attn_mask_np[k],
                "labels": input_ids_np[k].astype(np.int32),
                "int_embed": int_embed_h[k],
                "byte_start": decoded[k][4],
                "vocab_raw_tokens": np.asarray(raw_total_tokens_h[k], dtype=np.int32),
                "vocab_kept_tokens": np.asarray(total_tokens_h[k], dtype=np.int32),
                "vocab_truncated_tokens": np.asarray(truncated_tokens_h[k], dtype=np.int32),
                **decoded[k][6],
            }
            for k in range(K)
        ]
