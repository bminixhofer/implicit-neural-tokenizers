"""lm-eval harness integration: a ``TemplateLM`` (``ZettLM``) that tokenizes with an HF
or INT tokenizer, embeds the vocabulary with the LLM's own table, FVT or the hypernet,
and scores through the torchax LLM forward. ``prepare_evaluation_lm`` builds it;
``run_lm_eval`` runs the tasks (repo-local ones live in ``eval_tasks/``).
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from lm_eval.api.model import TemplateLM
from tqdm import tqdm

from int.checkpoint import VOCAB_TOK_KEY, int_embedding_row, load_int_checkpoint, split_int_embedding, tok_embed_sizes
from int.config import Config as IntConfig
from int.host_decode import host_tokenize_decode_unigram, token_lengths_from_offsets
from int.infer import reconstruct_vocab, split_readout
from int.model import VocabINT
from int.normalization import LoadedNormalizers, load_normalizers_for_checkpoint
from int.sharding import is_main_process, to_global, to_host
from zett import special_tokens as special_lib
from zett.losses import chunked_target_scores
from zett.maxmatch import MaxMatchLookup, build_rust_matcher, maxmatch_to_orig_tokens_cpu
from zett.model import Hypernet

EVAL_TASKS_DIR = Path(__file__).resolve().parent.parent / "eval_tasks"
# Loglikelihood tasks whose context and continuation are encoded separately (as
# generation sees the prompt and as --fim-split-middle trains).
SEPARATE_ENCODING_TASK_PREFIX = "code_fim_"
HN_EVAL_CHUNKS = 32


@dataclass
class EvalConfig:
    """CLI config of ``scripts/eval.py``."""

    llm_name: str = "Qwen/Qwen3-0.6B"
    tokenizer_kind: Literal["hf", "int_id"] = "hf"
    tokenizer_hf_name: str = ""
    tokenizer_int_id: int = -1
    embedding_method: Literal["original", "fvt"] = "original"
    fvt_max_token_bytes: int = 32

    # A train_rl run to evaluate: tokenizer from its mu (or --tokenizer-hf-name),
    # embeddings from its hypernet, LLM + LoRA from its checkpoint. Settings that
    # must match the run are read from its args.yaml; explicit CLI flags win.
    rl_checkpoint: str = ""
    rl_step: int = -1

    int_checkpoint: str = ""
    # Empty = the INT checkpoint's own tokenizers_dataset.
    int_tokenizers_dataset: str = ""
    # Reserved special tokens at ids 0..S-1.
    int_special_tokens: tuple[str, ...] = ()

    tasks: list[str] = field(default_factory=lambda: ["hellaswag"])
    batch_size: int = 8
    limit: Optional[int] = None
    max_seq_len: int = 1024
    # Pad each scoring batch to the smallest of these lengths that fits it
    # (multiples of 128). Empty = always max_seq_len.
    score_length_buckets: tuple[int, ...] = ()
    # Surface of the token an empty context is conditioned on. Empty = the HF
    # tokenizer's EOS / reserved id 0 of an INT vocabulary.
    prefix_token: str = ""
    # lm-eval results + samples + args.json go here; empty = not written.
    output_dir: str = ""
    record_token_counts: bool = False
    seed: int = 0


@dataclass
class HFTokenizerSpec:
    name: str


@dataclass
class IntIdTokenizerSpec:
    tokenizer_id: int


@dataclass
class IntEmbedTokenizerSpec:
    embedding: np.ndarray  # [D]
    # Tokenize under this INT id's predicted normalizer instead of the one
    # predicted from `embedding` (train_rl pins it to the reference's).
    normalizer_ref_int_id: Optional[int] = None


TokenizerSpec = Union[HFTokenizerSpec, IntIdTokenizerSpec, IntEmbedTokenizerSpec]


@dataclass
class IntArtifacts:
    config: IntConfig
    weights: dict[str, jax.Array]
    vocab_weights: dict[str, jax.Array]  # "vocab_int." prefix stripped
    vocab_model: VocabINT
    vocab_emb_size: int
    normalizer_proj: np.ndarray  # [vocab_emb_size, num_normalizers]
    normalizers: LoadedNormalizers
    # The tok function's own copy of the trunk after a policy-gradient run (zett/pg.py).
    tok_vocab_weights: Optional[dict[str, jax.Array]] = None


def load_int_artifacts(*, int_checkpoint: str, int_step: int = -1, tokenizers_dataset: str = "",
                       mesh: Optional[Mesh] = None) -> IntArtifacts:
    """Restore an INT checkpoint (replicated over ``mesh`` if given).

    ``tokenizers_dataset`` overrides the recorded one; it sets the normalizer id space."""
    int_cfg, raw_weights, _ = load_int_checkpoint(int_checkpoint, int_step)
    if tokenizers_dataset:
        int_cfg.tokenizers_dataset = tokenizers_dataset
    if mesh is not None:
        replicated = NamedSharding(mesh, P())
        weights = {k: to_global(np.asarray(v), replicated) for k, v in raw_weights.items()}
    else:
        weights = {k: jnp.asarray(v) for k, v in raw_weights.items()}
    in_proj = np.asarray(jax.device_get(weights["vocab_int.tokenizer_in_proj.weight"]))
    head = np.asarray(jax.device_get(weights["vocab_int.normalizer_head.weight"]))
    return IntArtifacts(
        config=int_cfg,
        weights=weights,
        vocab_weights={k[len("vocab_int."):]: v for k, v in weights.items() if k.startswith("vocab_int.")},
        vocab_model=VocabINT(int_cfg.vocab),
        vocab_emb_size=tok_embed_sizes(int_cfg)[0],
        normalizer_proj=(in_proj.T @ head.T).astype(np.float32),
        normalizers=load_normalizers_for_checkpoint(
            int_checkpoint,
            tokenizers_dataset=tokenizers_dataset,
            fallback_dataset=int_cfg.tokenizers_dataset,
        ),
    )


def int_artifacts_from_sampler(sampler) -> IntArtifacts:
    """The INT state an ``IntTPUSampler`` already holds on device."""
    return IntArtifacts(
        config=sampler.int_cfg,
        weights=sampler.int_weights,
        vocab_weights=sampler.vocab_weights,
        vocab_model=sampler.int_vocab_model,
        vocab_emb_size=sampler.vocab_emb_size,
        normalizer_proj=sampler._normalizer_proj,
        normalizers=sampler.normalizers,
        tok_vocab_weights=sampler.tok_vocab_weights,
    )


def predict_normalizer(int_artifacts: IntArtifacts, vocab_embed: np.ndarray) -> int:
    return int(np.argmax(vocab_embed.astype(np.float32) @ int_artifacts.normalizer_proj))


def surface_matrix(token_bytes: list[bytes], vocab_size: int, surface_maxlen: int) -> tuple[np.ndarray, np.ndarray]:
    """Left-aligned ``[V, S]`` byte ids + mask."""
    surface = np.zeros((vocab_size, surface_maxlen), dtype=np.int32)
    mask = np.zeros((vocab_size, surface_maxlen), dtype=np.bool_)
    for i, b in enumerate(token_bytes[:vocab_size]):
        b = b[:surface_maxlen]
        surface[i, : len(b)] = np.frombuffer(b, dtype=np.uint8)
        mask[i, : len(b)] = True
    return surface, mask


class SpecialSpec:
    """The fields of a run config ``zett.special_tokens`` reads."""

    def __init__(self, special_tokens, bias):
        self.int_special_tokens = tuple(special_tokens or ())
        self.int_special_token_bias = float(bias or 0.0)
        self.int_eos_token = ""


def fvt_embeddings(*, surface, surface_mask, llm_input_emb: torch.Tensor, fvt_lookup: MaxMatchLookup,
                   out_len: int = 16) -> torch.Tensor:
    """Mean of the LLM embeddings of each surface's MaxMatch pieces; ``[V, H]``
    (zeros where nothing matched)."""
    matcher = build_rust_matcher(fvt_lookup)
    out_ids, out_mask = maxmatch_to_orig_tokens_cpu(matcher, surface, surface_mask, out_len=out_len)
    ids = torch.from_numpy(np.asarray(out_ids, dtype=np.int64))
    mask = torch.from_numpy(np.asarray(out_mask, dtype=np.bool_))
    counts = mask.sum(dim=1)
    print(f"FVT init: {int((counts != 1).sum())}/{ids.shape[0]} tokens have != 1 matched orig token "
          f"(of which {int((counts == 0).sum())} matched none -> zero-init).")
    gathered = llm_input_emb[torch.where(mask, ids, torch.zeros_like(ids))]  # [V, out_len, H]
    mask_f = mask.to(gathered.dtype).unsqueeze(-1)
    out = (gathered * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
    return out.to(llm_input_emb.dtype)


def hypernet_embeddings(*, hypernet: Hypernet, hn_weights: dict, surface, surface_mask, fvt_lookup: MaxMatchLookup,
                        int_embedding: Optional[np.ndarray], env, mesh: Mesh) -> torch.Tensor:
    """``[V, H]`` input embeddings predicted by the hypernet, V sharded over (data, fsdp).

    The vocab runs in HN_EVAL_CHUNKS same-shape pieces: a forward over the whole
    vocab at once does not fit in HBM."""
    from torchax.interop import jax_jit

    from zett.sharding import constrain_fsdp_first_axis, shard_fsdp_first_axis

    cfg = hypernet.hn_cfg
    hn_ids, hn_mask = maxmatch_to_orig_tokens_cpu(
        build_rust_matcher(fvt_lookup), surface, surface_mask, out_len=cfg.surface_maxlen
    )
    V = int(hn_ids.shape[0])
    n_chunks = HN_EVAL_CHUNKS
    block = int(mesh.shape["data"]) * int(mesh.shape["fsdp"]) * n_chunks
    pad_n = (block - V % block) % block
    hn_ids = np.pad(hn_ids, ((0, pad_n), (0, 0)))
    hn_mask = np.pad(hn_mask, ((0, pad_n), (0, 0)))
    chunk_rows = (V + pad_n) // n_chunks
    int_emb = None
    if cfg.use_int_embedding:
        assert int_embedding is not None, f"the hypernet needs an INT embedding ({cfg.int_embedding_kind})"
        int_emb = env.j2t_iso(jnp.asarray(np.asarray(int_embedding, dtype=np.float32)))

    def forward(weights, ids, mask, int_emb):
        kwargs = {"input_ids": ids, "attention_mask": mask}
        if int_emb is not None:
            kwargs["int_embedding"] = int_emb
        return constrain_fsdp_first_axis(torch.func.functional_call(hypernet, weights, kwargs=kwargs), mesh)

    jitted = jax_jit(forward)
    chunks = []
    with torch.no_grad():
        for start in range(0, V + pad_n, chunk_rows):
            ids = shard_fsdp_first_axis(np.asarray(hn_ids[start:start + chunk_rows], dtype=np.int32), mesh)
            mask = shard_fsdp_first_axis(np.asarray(hn_mask[start:start + chunk_rows], dtype=np.bool_), mesh)
            chunks.append(jitted(hn_weights, ids, mask, int_emb))
    pred = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    return pred[:V]


def to_float32_numpy(tensor: torch.Tensor, env) -> np.ndarray:
    from torchax import tensor as torchax_tensor

    tensor = tensor.float()
    if isinstance(tensor, (torchax_tensor.Tensor, torchax_tensor.View)):
        return np.asarray(to_host(env.t2j_iso(tensor)))
    return np.asarray(tensor.detach().cpu().numpy())


def build_int_encoder(*, env, int_artifacts: IntArtifacts, tokenizer_id: Optional[int],
                      tokenizer_embed_full: Optional[np.ndarray], score_threshold: float, max_depth: int,
                      bfs_batch_size: int, max_completions: int, max_width: int, tokenize_batch_size: int,
                      total_maxlen: Optional[int] = None, special_tokens: tuple[str, ...] = (),
                      special_token_bias: float = 0.0, normalizer_ref_int_id: Optional[int] = None):
    """``(encode_fn, token_bytes, token_lengths, total_tokens, normalizer_id)`` of one INT
    tokenizer, given by table id or by embedding.

    The vocabulary is reconstructed once; ``encode_fn`` tokenizes any number of
    strings in fixed batches of ``tokenize_batch_size``."""
    art = int_artifacts
    if tokenizer_embed_full is not None:
        assert tokenizer_id is None
        tev_np, _ = split_int_embedding(art.config, tokenizer_embed_full.astype(np.float32))
        tev = jnp.asarray(tev_np)
        norm_id = predict_normalizer(art, np.asarray(tev_np))
    else:
        tev = None
        # The normalizer head is trained on the VocabINT table.
        emb = np.asarray(jax.device_get(art.weights[VOCAB_TOK_KEY][tokenizer_id]))
        norm_id = predict_normalizer(art, emb[: art.vocab_emb_size])
        true_norm_id = art.normalizers.per_tokenizer_normalizer_id.get(tokenizer_id)
        if true_norm_id is not None and true_norm_id != norm_id:
            warnings.warn(f"INT normalizer head predicts {norm_id} for tokenizer {tokenizer_id}, its true "
                          f"normalizer is {true_norm_id}; tokenizing with the predicted one.", stacklevel=2)
    if normalizer_ref_int_id is not None:
        ref_row = int_embedding_row(art.config, art.weights, int(normalizer_ref_int_id))
        norm_id = predict_normalizer(art, ref_row[: art.vocab_emb_size])
    normalizer = art.normalizers.by_normalizer_id[norm_id]

    (token_bytes_buffer, _, token_readout_dev, token_offsets, total_tokens, _) = reconstruct_vocab(
        env=env,
        vocab_model=art.vocab_model,
        vocab_weights=art.vocab_weights,
        score_head_weight=art.weights["score_head.weight"],
        tokenizer_id=None if tev is not None else jnp.array(tokenizer_id, dtype=jnp.int32),
        config=art.config.vocab,
        max_depth=max_depth,
        score_threshold=score_threshold,
        batch_size=bfs_batch_size,
        max_completions=max_completions,
        max_width=max_width,
        tokenizer_embed=tev,
        tok_vocab_weights=art.tok_vocab_weights,
    )
    total_tokens = int(to_host(total_tokens))
    token_bytes = np.asarray(to_host(token_bytes_buffer))
    token_lengths = token_lengths_from_offsets(np.asarray(to_host(token_offsets)), total_tokens)
    token_readout = np.asarray(to_host(token_readout_dev))[:total_tokens]
    if is_main_process():
        print(f"INT encoder: discovered {total_tokens} tokens; compiling forward step at B={tokenize_batch_size}...")

    # Reserved special tokens take ids 0..S-1, as in training.
    special_cfg = SpecialSpec(special_tokens, special_token_bias)
    if special_lib.num_special(special_cfg) or total_tokens > max_completions:
        special_readout = (special_lib.zero_readout(special_cfg, token_readout.shape[1])
                           if special_lib.num_special(special_cfg) else None)
        token_bytes, token_lengths, total_tokens, _, token_readout, _ = special_lib.prepend(
            token_bytes, token_lengths, total_tokens, special_cfg, capacity=max_completions,
            token_readout=token_readout, special_readout=special_readout,
        )
    token_bytes_u8 = np.asarray(token_bytes, dtype=np.uint8)
    token_scores, token_u, token_vtok = split_readout(token_readout, art.config.tok_function.ctx_dim)
    token_scores = special_lib.score_bias(token_scores, special_cfg)
    B = int(tokenize_batch_size)

    def run_chunk(texts: list[str], real_n: int) -> list[list[int]]:
        encoded = [list(normalizer(text)) for text in texts]
        N = max((len(e) for e in encoded), default=1)
        if total_maxlen is not None:
            N = min(N, int(total_maxlen))
        N = max(N, 1)
        padded = np.zeros((B, N), dtype=np.int32)
        text_lens = np.zeros((B,), dtype=np.int32)
        for i, raw in enumerate(encoded):
            raw = raw[:N]
            padded[i, : len(raw)] = raw
            text_lens[i] = len(raw)
        ids_np, mask_np = host_tokenize_decode_unigram(
            text_bytes=padded, text_len=text_lens, token_scores=token_scores, token_bytes=token_bytes_u8,
            token_lengths=token_lengths, total_tokens=total_tokens, max_block_size=N,
            vocab_size=max_completions, band_size=art.config.tok_function.boundary_conv_kernel,
            token_u=token_u, token_vtok=token_vtok,
        )
        return [ids_np[i, : int(mask_np[i].sum())].tolist() for i in range(real_n)]

    def encode(texts: list[str]) -> list[list[int]]:
        out: list[list[int]] = []
        for start in tqdm(range(0, len(texts), B), desc="INT encode", disable=len(texts) <= B):
            chunk = texts[start : start + B]
            out.extend(run_chunk(chunk + [""] * (B - len(chunk)), len(chunk)))
        return out

    return encode, token_bytes, token_lengths, total_tokens, norm_id


def prepare_evaluation_lm(
    *,
    env,
    mesh: Mesh,
    llm_weights: dict[str, torch.Tensor],
    llm_forward_hidden: Callable,
    hf_model,
    tokenizer_spec: TokenizerSpec,
    embedding_method: Literal["original", "fvt", "hypernet"],
    hypernet: Optional[Hypernet] = None,
    hn_weights: Optional[dict[str, torch.Tensor]] = None,
    int_conditioning: Optional[Callable] = None,
    int_artifacts: Optional[IntArtifacts] = None,
    fvt_lookup: Optional[MaxMatchLookup] = None,
    int_score_threshold: float = 0.5,
    int_max_depth: int = 128,
    int_bfs_batch_size: int = 2048,
    int_max_completions: int = 512_000,
    int_max_width: int = 256_000,
    int_tokenize_batch_size: int = 64,
    int_tokenizer_total_maxlen: int = -1,
    fvt_max_token_bytes: int = 32,
    prefix_token: str = "",
    hf_vocab_size: Optional[int] = None,
    fixed_vocab_size: Optional[int] = None,
    hf_int_embed: Optional[np.ndarray] = None,
    special_tokens: tuple[str, ...] = (),
    special_token_bias: float = 0.0,
    max_seq_len: int = 1024,
    length_buckets: tuple[int, ...] = (),
    batch_size: int = 8,
    score_num_chunks: int = 32,
) -> "ZettLM":
    """Assemble a ``ZettLM``.

    ``int_conditioning`` (the sampler's ``conditioning``) maps an INT latent ``[K, D]``
    to the hypernet's conditioning vector. ``hf_vocab_size``: the vocab size of an HF
    tokenizer that is not the LLM's own (default: the LLM's embedding rows).
    ``fixed_vocab_size`` pads the vocab axis to a fixed size so shapes (and the
    generation engine's vocab axis) do not change across evals. Logits are computed
    per position chunk (``score_num_chunks``), never as a full ``[B, S, V]`` tensor.
    """
    from torchax.interop import jax_jit

    from zett.sharding import shard_fsdp_first_axis

    if not hf_model.config.tie_word_embeddings:
        raise NotImplementedError("only LLMs with tied embeddings are supported")
    if embedding_method == "original":
        assert isinstance(tokenizer_spec, HFTokenizerSpec), "embedding_method='original' needs an HF tokenizer"

    def conditioning(z):
        if hypernet is None or not hypernet.hn_cfg.use_int_embedding or z is None:
            return None
        return np.asarray(int_conditioning(np.asarray(z, dtype=np.float32)[None]), dtype=np.float32)[0]

    if isinstance(tokenizer_spec, HFTokenizerSpec):
        from transformers import AutoTokenizer

        from zett.fixed_tokenizer import vocab_byte_surfaces

        hn_int_embed = conditioning(hf_int_embed)
        hf_tok = AutoTokenizer.from_pretrained(tokenizer_spec.name)
        V = int(hf_vocab_size) if hf_vocab_size is not None else int(hf_model.get_input_embeddings().weight.shape[0])
        # Duplicate byte surfaces are blanked so only the id the tokenizer emits stays valid.
        token_bytes = vocab_byte_surfaces(hf_tok.backend_tokenizer, V)
        if hf_tok.eos_token_id is not None:
            eot_token_id = int(hf_tok.eos_token_id)
        else:
            eot_token_id = int(hf_tok.bos_token_id) if hf_tok.bos_token_id is not None else 0
        unk_id = None if hf_tok.unk_token_id is None else int(hf_tok.unk_token_id)

        def encode_fn(texts: list[str]) -> list[list[int]]:
            if not texts:
                return []
            return [list(x) for x in hf_tok(texts, add_special_tokens=False)["input_ids"]]
    else:
        if isinstance(tokenizer_spec, IntIdTokenizerSpec):
            tok_id, tok_embed = int(tokenizer_spec.tokenizer_id), None
            latent = int_embedding_row(int_artifacts.config, int_artifacts.weights, tok_id)
            normalizer_ref = None
        else:
            tok_id, tok_embed = None, np.asarray(tokenizer_spec.embedding, dtype=np.float32)
            latent = tok_embed
            normalizer_ref = tokenizer_spec.normalizer_ref_int_id
        hn_int_embed = conditioning(latent)
        encode_fn, int_bytes, int_lengths, V, _ = build_int_encoder(
            env=env,
            int_artifacts=int_artifacts,
            tokenizer_id=tok_id,
            tokenizer_embed_full=tok_embed,
            score_threshold=int_score_threshold,
            max_depth=int_max_depth,
            bfs_batch_size=int_bfs_batch_size,
            max_completions=int_max_completions,
            max_width=int_max_width,
            tokenize_batch_size=int_tokenize_batch_size,
            total_maxlen=None if int_tokenizer_total_maxlen < 0 else int_tokenizer_total_maxlen,
            special_tokens=special_tokens,
            special_token_bias=special_token_bias,
            normalizer_ref_int_id=normalizer_ref,
        )
        # INT vocabs have no BOS/EOS; lm-eval uses prefix_token_id only for empty contexts.
        eot_token_id = 0
        unk_id = None
        token_bytes = [bytes(int_bytes[t, : int(int_lengths[t])].astype(np.uint8)) for t in range(V)]

    actual_vocab_size = int(V)
    eval_vocab_size = actual_vocab_size
    if fixed_vocab_size is not None:
        if fixed_vocab_size < actual_vocab_size:
            raise ValueError(f"fixed_vocab_size={fixed_vocab_size} < tokenizer vocab size {actual_vocab_size}")
        eval_vocab_size = int(fixed_vocab_size)
    token_byte_len = np.asarray([len(b) for b in token_bytes], dtype=np.int64)

    S_bytes = hypernet.hn_cfg.surface_maxlen_bytes if embedding_method == "hypernet" else max(fvt_max_token_bytes, 8)
    surface, surface_mask = surface_matrix(token_bytes, eval_vocab_size, S_bytes)
    llm_input_emb = hf_model.get_input_embeddings().weight.detach()

    if embedding_method == "original":
        if llm_input_emb.shape[0] != actual_vocab_size:
            raise ValueError(f"tokenizer vocab size {actual_vocab_size} != LLM embedding rows "
                             f"{llm_input_emb.shape[0]}; 'original' needs the LLM's own tokenizer")
        pred_emb = llm_input_emb.to(torch.bfloat16)
    elif embedding_method == "fvt":
        pred_emb = fvt_embeddings(
            surface=surface, surface_mask=surface_mask, llm_input_emb=llm_input_emb.float(),
            fvt_lookup=fvt_lookup, out_len=max(fvt_max_token_bytes // 2, 8),
        ).to(torch.bfloat16)
    else:
        pred_emb = hypernet_embeddings(
            hypernet=hypernet, hn_weights=hn_weights, surface=surface, surface_mask=surface_mask,
            fvt_lookup=fvt_lookup, int_embedding=hn_int_embed, env=env, mesh=mesh,
        ).to(torch.bfloat16)

    # Pad the vocab axis to a multiple of the (data, fsdp) device count; padding rows are masked out of the softmax.
    fsdp_mult = mesh.shape["data"] * mesh.shape["fsdp"]
    V_padded = eval_vocab_size + (fsdp_mult - eval_vocab_size % fsdp_mult) % fsdp_mult
    pred_emb_np = to_float32_numpy(pred_emb, env)
    pred_emb_np = np.pad(pred_emb_np, ((0, V_padded - pred_emb_np.shape[0]), (0, 0)))
    pred_emb = shard_fsdp_first_axis(pred_emb_np, mesh).to(torch.bfloat16)
    logit_mask_np = np.zeros((V_padded,), dtype=np.float32)
    logit_mask_np[:actual_vocab_size] = 1.0
    logit_mask = shard_fsdp_first_axis(logit_mask_np, mesh)

    def score(weights, pred_emb, vocab_mask, input_ids, attention_mask, target_ids, target_mask):
        hidden = llm_forward_hidden(weights, pred_emb, input_ids, attention_mask)
        token_logprob, match, argmax = chunked_target_scores(
            hidden, pred_emb, target_ids, target_mask, vocab_mask, score_num_chunks,
        )
        logprob = (token_logprob * target_mask.to(torch.float32)).sum(dim=-1)
        mismatch = ((~match).to(torch.int32) * target_mask.to(torch.int32)).sum(dim=-1)
        return logprob, mismatch == 0, argmax

    jitted: list[Optional[Callable]] = [None]

    def score_request(input_ids, attention_mask, target_ids, target_mask):
        """``(logprob [B], all-greedy [B], argmax [B, S])``."""
        if jitted[0] is None:
            def sharding(x):
                return env.t2j_iso(x).sharding

            jitted[0] = jax_jit(score, kwargs_for_jax_jit={"in_shardings": (
                jax.tree.map(sharding, llm_weights), sharding(pred_emb), sharding(logit_mask),
                sharding(input_ids), sharding(attention_mask), sharding(target_ids), sharding(target_mask),
            )})
        return jitted[0](llm_weights, pred_emb, logit_mask, input_ids, attention_mask, target_ids, target_mask)

    def special_id(surface: str) -> int:
        if isinstance(tokenizer_spec, HFTokenizerSpec):
            token_id = hf_tok.backend_tokenizer.token_to_id(surface)
            if token_id is None:
                raise ValueError(f"{tokenizer_spec.name} has no token {surface!r}")
            return token_id
        if surface not in tuple(special_tokens):
            raise ValueError(f"prefix_token {surface!r} is not a reserved special token {tuple(special_tokens)!r}")
        return tuple(special_tokens).index(surface)

    lm = ZettLM(
        encode_fn=encode_fn,
        prefix_token_id=special_id(prefix_token) if prefix_token else None,
        score_request=score_request,
        eot_token_id=eot_token_id,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        env=env,
        mesh=mesh,
        token_byte_len=token_byte_len,
        unk_id=unk_id,
        # Padded to the full vocab axis so a sampled padding id decodes to nothing.
        token_bytes=list(token_bytes) + [b""] * (V_padded - len(token_bytes)),
        length_buckets=length_buckets,
    )
    # For the generation engine: its vocab axis is V_padded, ids >= actual_vocab_size are padding.
    lm.padded_vocab_size = V_padded
    lm.actual_vocab_size = actual_vocab_size
    lm.pred_embedding_numpy = lambda: to_float32_numpy(pred_emb, env)
    return lm


# Per-doc byte count over the tokens loglikelihood_rolling actually scored (UNK and the
# unscored first token excluded): the bits_per_byte denominator of the ppl tasks, so it
# matches training's accounting rather than len(text.encode()).
ROLLING_SCORED_BYTES: dict[str, int] = {}


def rolling_scored_bytes(text: str) -> Optional[int]:
    """None if the doc was not scored by a ``ZettLM``."""
    return ROLLING_SCORED_BYTES.get(text)


class ZettLM(TemplateLM):
    def __init__(
        self,
        *,
        encode_fn: Callable[[list[str]], list[list[int]]],
        score_request: Callable,
        eot_token_id: int,
        max_seq_len: int,
        batch_size: int,
        env,
        mesh: Mesh,
        token_byte_len: np.ndarray,
        token_bytes: list[bytes],
        unk_id: Optional[int] = None,
        length_buckets: tuple[int, ...] = (),
        prefix_token_id: Optional[int] = None,
    ):
        super().__init__()
        self._prefix_token_id = int(eot_token_id) if prefix_token_id is None else int(prefix_token_id)
        self._length_buckets = sorted(int(b) for b in length_buckets if int(b) < int(max_seq_len)) + [int(max_seq_len)]
        self._encode_fn = encode_fn
        self._score_request = score_request
        self._eot_token_id = int(eot_token_id)
        self._max_seq_len = int(max_seq_len)
        self._env = env
        self._mesh = mesh
        self._token_byte_len = np.asarray(token_byte_len, dtype=np.int64)
        self._unk_id = None if unk_id is None else int(unk_id)
        # Round the batch up to a multiple of the (data, fsdp) device count so it shards
        # evenly; padded rows have zero target masks.
        mult = int(mesh.shape["data"]) * int(mesh.shape["fsdp"])
        self._batch_size = ((int(batch_size) + mult - 1) // mult) * mult
        self._encode_cache: dict[str, list[int]] = {}
        self._token_bytes = token_bytes
        # (context, continuation) -> the decoded argmax continuation, for per-doc dumps.
        self.greedy_continuations: dict[tuple[str, str], str] = {}
        self._generation_backend = None
        self._gen_diag_sums: dict[str, dict[str, float]] = {}

    def _batch_encode(self, strings: list[str]) -> list[list[int]]:
        unseen = list(dict.fromkeys(s for s in strings if s not in self._encode_cache))
        if unseen:
            encoded = self._encode_fn(unseen)
            assert len(encoded) == len(unseen)
            for s, ids in zip(unseen, encoded):
                self._encode_cache[s] = list(ids)
        return [self._encode_cache[s] for s in strings]

    @property
    def eot_token_id(self) -> int:
        return self._eot_token_id

    @property
    def prefix_token_id(self) -> int:
        return self._prefix_token_id

    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs) -> list[int]:
        return self._batch_encode([string])[0]

    def loglikelihood(self, requests, disable_tqdm: bool = False) -> list[tuple[float, bool]]:
        """Pre-encodes every string in batches, then defers to ``TemplateLM``.

        ``code_fim_*`` tasks encode context and continuation separately instead of
        TemplateLM's encode-whole-then-split, which would cut prefix | middle where
        inference never does."""
        separate = [i for i, r in enumerate(requests) if (r.task_name or "").startswith(SEPARATE_ENCODING_TASK_PREFIX)]
        if separate:
            results: list[Optional[tuple[float, bool]]] = [None] * len(requests)
            taken = set(separate)
            rest = [i for i in range(len(requests)) if i not in taken]
            if rest:
                for i, res in zip(rest, self.loglikelihood([requests[i] for i in rest], disable_tqdm=disable_tqdm)):
                    results[i] = res
            pairs = [requests[i].args for i in separate]
            ctx_encs = self._batch_encode([ctx for ctx, _ in pairs])
            cont_encs = self._encode_fn([cont for _, cont in pairs])
            scored = self._loglikelihood_tokens(list(zip(pairs, ctx_encs, cont_encs)), disable_tqdm=disable_tqdm)
            for i, res in zip(separate, scored):
                results[i] = res
            return results
        strings: list[str] = []
        for req in requests:
            ctx, cont = req.args
            strings.extend([cont] if ctx == "" else [ctx, ctx + cont])
        self._batch_encode(strings)
        return super().loglikelihood(requests, disable_tqdm=disable_tqdm)

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False) -> list[float]:
        """Disjoint max-length windows as in ``HFLM``; windows of all docs are batched together."""
        from lm_eval import utils as lm_utils

        self._batch_encode([req.args[0] for req in requests])
        sub_reqs: list[tuple[tuple[str, str], list[int], list[int]]] = []
        owner: list[int] = []
        scored_bytes = [0] * len(requests)
        for ridx, req in enumerate(requests):
            windows = map(lm_utils.make_disjoint_window, lm_utils.get_rolling_token_windows(
                token_list=self.tok_encode(req.args[0]), prefix_token=self._prefix_token_id,
                max_seq_len=self._max_seq_len - 1, context_len=1,
            ))
            for ctx, cont in windows:
                sub_reqs.append((("", ""), list(ctx), list(cont)))
                owner.append(ridx)
                scored_bytes[ridx] += sum(
                    int(self._token_byte_len[t]) for t in cont
                    if t != self._unk_id and 0 <= t < len(self._token_byte_len)
                )
        out = [0.0] * len(requests)
        if sub_reqs:
            for (lp, _), ridx in zip(self._loglikelihood_tokens(sub_reqs, disable_tqdm=disable_tqdm,
                                                                 skip_target_id=self._unk_id), owner):
                out[ridx] += lp
        for ridx, req in enumerate(requests):
            ROLLING_SCORED_BYTES[req.args[0]] = scored_bytes[ridx]
        return out

    def _loglikelihood_tokens(self, requests, disable_tqdm: bool = False,
                              skip_target_id: Optional[int] = None, **kwargs) -> list[tuple[float, bool]]:
        """Scores ``continuation`` given ``context``, left-truncating to ``max_seq_len``."""
        from zett.sharding import shard_fsdp_first_axis

        order = sorted(range(len(requests)), key=lambda i: -(len(requests[i][1]) + len(requests[i][2])))
        results: list[Optional[tuple[float, bool]]] = [None] * len(requests)
        B = self._batch_size
        for chunk_start in tqdm(range(0, len(order), B), desc="loglikelihood batches", disable=disable_tqdm):
            batch_inputs, batch_meta = [], []
            for ridx in order[chunk_start : chunk_start + B]:
                _, ctx_enc, cont_enc = requests[ridx]
                full = list(ctx_enc) + list(cont_enc)
                inp = full[:-1] if len(full) > 1 else full
                dropped = max(len(inp) - self._max_seq_len, 0)
                batch_inputs.append(inp[dropped:])
                batch_meta.append((ridx, max(0, len(ctx_enc) - 1 - dropped), list(cont_enc)))

            S = next(b for b in self._length_buckets if b >= max(len(x) for x in batch_inputs))
            input_ids_np = np.zeros((B, S), dtype=np.int64)
            attn_np = np.zeros((B, S), dtype=np.int32)
            target_ids_np = np.zeros((B, S), dtype=np.int64)
            target_mask_np = np.zeros((B, S), dtype=np.int32)
            for b, (inp, (_, cont_start, cont_ids)) in enumerate(zip(batch_inputs, batch_meta)):
                n = min(len(inp), S)
                input_ids_np[b, :n] = inp[-n:]
                attn_np[b, :n] = 1
                end = min(cont_start + len(cont_ids), S)
                if end > cont_start:
                    target_ids_np[b, cont_start:end] = cont_ids[: end - cont_start]
                    target_mask_np[b, cont_start:end] = 1
            if skip_target_id is not None:
                target_mask_np[target_ids_np == int(skip_target_id)] = 0

            logprob_t, greedy_t, argmax_t = self._score_request(*(
                shard_fsdp_first_axis(x, self._mesh) for x in (input_ids_np, attn_np, target_ids_np, target_mask_np)
            ))
            logprob_np, greedy_np, argmax_np = (
                np.asarray(to_host(self._env.t2j_iso(t))) for t in (logprob_t, greedy_t, argmax_t)
            )
            for b, (ridx, cont_start, cont_ids) in enumerate(batch_meta):
                results[ridx] = (float(logprob_np[b]), bool(greedy_np[b]))
                end = min(cont_start + len(cont_ids), S)
                self.greedy_continuations[requests[ridx][0]] = b"".join(
                    self._token_bytes[int(i)] for i in argmax_np[b, cont_start:end]
                ).decode("utf-8", errors="replace")
        return results

    def set_generation_backend(self, backend) -> None:
        """A ``zett.vllm_engine.VllmGenerationBackend``."""
        self._generation_backend = backend

    def _decode_ids(self, ids: list[int]) -> str:
        eos = self._generation_backend.eos_token_id
        buf = bytearray()
        for t in ids:
            if eos is not None and t == eos:
                break
            if 0 <= t < len(self._token_bytes):
                buf.extend(self._token_bytes[t])
        return buf.decode("utf-8", errors="replace")

    @staticmethod
    def _cut_at_stops(text: str, stops: list[str]) -> str:
        """The engine has no tokenizer, so stop strings are applied host-side."""
        cuts = [text.find(stop) for stop in stops if stop]
        return text[: min([len(text)] + [c for c in cuts if c != -1])]

    def reset_gen_diagnostics(self) -> None:
        self._gen_diag_sums = {}

    @property
    def gen_diagnostics(self) -> dict[str, dict[str, float]]:
        """Per-task prompt truncation of the last generate_until calls."""
        out = {}
        for task, sums in self._gen_diag_sums.items():
            n = sums["n"]
            out[task] = {
                "num_requests": n,
                "prompt_truncated_fraction": sums["prompt_truncated"] / n,
                "prompt_bytes_dropped_fraction": (
                    sums["prompt_bytes_dropped"] / sums["prompt_bytes"] if sums["prompt_bytes"] else 0.0
                ),
            }
        return out

    def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
        backend = self._generation_backend
        if backend is None:
            raise NotImplementedError("generate_until needs --generation-backend vllm")
        self._batch_encode([req.args[0] for req in requests])

        groups: dict[tuple, list[int]] = {}
        for ridx, req in enumerate(requests):
            key = tuple(sorted((k, str(v)) for k, v in (req.args[1] or {}).items()))
            groups.setdefault(key, []).append(ridx)

        results: list[Optional[str]] = [None] * len(requests)
        tb = self._token_bytes
        for indices in groups.values():
            gen_kwargs = dict(requests[indices[0]].args[1] or {})
            until = gen_kwargs.pop("until", None) or []
            if isinstance(until, str):
                until = [until]
            max_gen_toks = int(gen_kwargs.pop("max_gen_toks", backend.max_gen_toks_default))
            temperature = float(gen_kwargs.pop("temperature", 0.0) or 0.0)
            top_p = float(gen_kwargs.pop("top_p", 1.0) or 1.0)
            if not gen_kwargs.pop("do_sample", False):
                temperature, top_p = 0.0, 1.0

            # Keep the last (max_model_len - max_gen_toks) prompt tokens, as HFLM does.
            budget = backend.max_model_len - max_gen_toks
            if budget < 1:
                raise ValueError(f"max_gen_toks {max_gen_toks} leaves no room for the prompt in the engine's "
                                 f"{backend.max_model_len}-token window; raise gen_max_model_len")
            prompts: list[list[int]] = []
            for ridx in indices:
                ids = self.tok_encode(requests[ridx].args[0])
                drop = max(len(ids) - budget, 0)
                sums = self._gen_diag_sums.setdefault(requests[ridx].task_name or "unknown", {
                    "n": 0, "prompt_truncated": 0, "prompt_bytes": 0, "prompt_bytes_dropped": 0,
                })
                sums["n"] += 1
                sums["prompt_truncated"] += int(drop > 0)
                sums["prompt_bytes"] += sum(len(tb[t]) for t in ids if 0 <= t < len(tb))
                sums["prompt_bytes_dropped"] += sum(len(tb[t]) for t in ids[:drop] if 0 <= t < len(tb))
                prompts.append(ids[drop:] or [self._eot_token_id])

            generated = backend.generate(prompts, max_tokens=max_gen_toks, temperature=temperature, top_p=top_p)
            for ridx, out_ids in zip(indices, generated):
                results[ridx] = self._cut_at_stops(self._decode_ids(out_ids), until)
        return results


def count_request_tokens(lm, args: tuple[Any, ...], cache: dict[str, int]) -> dict[str, int]:
    """Token counts of one lm-eval request; a continuation is counted as
    ``len(ctx + cont) - len(ctx)``, as lm-eval splits it."""

    def n_tokens(text: str) -> int:
        if text not in cache:
            cache[text] = len(lm.tok_encode(text))
        return cache[text]

    if not args or not isinstance(args[0], str):
        return {}
    if len(args) == 1 or not isinstance(args[1], str):
        n = n_tokens(args[0])
        return {"prompt_tokens": n, "total_tokens": n}
    context, continuation = args[0], args[1]
    context_tokens = n_tokens(context)
    if context:
        total = n_tokens(context + continuation)
        continuation_tokens = max(0, total - context_tokens)
    else:
        continuation_tokens = total = n_tokens(continuation)
    return {"context_tokens": context_tokens, "continuation_tokens": continuation_tokens, "total_tokens": total}


def annotate_token_counts(*, samples_by_task: dict[str, list[dict[str, Any]]], lm) -> dict[str, dict[str, float]]:
    """Attach per-sample token counts and return per-task averages."""
    cache: dict[str, int] = {}
    summaries = {}
    keys = ("prompt_tokens", "context_tokens", "continuation_tokens", "total_tokens")
    for task_name, samples in samples_by_task.items():
        totals = dict.fromkeys(keys, 0)
        n_requests, max_total = 0, 0
        for sample in samples:
            counts = [count_request_tokens(lm, tuple(args), cache) for args in sample.get("arguments", [])]
            per_sample = {k: sum(c.get(k, 0) for c in counts) for k in keys}
            sample["token_counts"] = {"requests": counts, "num_requests": len(counts), **per_sample}
            for k in keys:
                totals[k] += per_sample[k]
            n_requests += len(counts)
            max_total = max(max_total, per_sample["total_tokens"])
        n = len(samples)
        if n == 0:
            summaries[task_name] = {"num_examples": 0, "num_requests": 0}
            continue
        summaries[task_name] = {
            "num_examples": n,
            "num_requests": n_requests,
            "mean_requests_per_example": n_requests / n,
            **{f"mean_{k}": totals[k] / n for k in keys},
            "mean_total_tokens_per_request": totals["total_tokens"] / n_requests if n_requests else 0.0,
            "max_total_tokens": max_total,
        }
    return summaries


def run_lm_eval(*, lm, tasks, num_fewshot: int = 0, batch_size: int = 8, limit=None, seed: int = 0,
                record_token_counts: bool = True, evaluation_tracker=None) -> dict:
    """``lm_eval.simple_evaluate`` plus ``token_counts`` (when samples are logged) and
    ``gen_diagnostics`` (when the LM generated)."""
    import lm_eval
    from lm_eval.tasks import TaskManager

    # code_* tasks execute the generation; requesting one is the opt-in.
    if any(str(task).startswith("code_") for task in tasks):
        os.environ["ALLOW_CODE_EVAL"] = "1"
    lm.reset_gen_diagnostics()
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        task_manager=TaskManager(include_path=str(EVAL_TASKS_DIR)),
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        limit=limit,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        evaluation_tracker=evaluation_tracker,
        log_samples=evaluation_tracker is not None or record_token_counts,
    )
    if results is not None and "samples" in results:
        results["token_counts"] = annotate_token_counts(samples_by_task=results["samples"], lm=lm)
    if results is not None and lm.gen_diagnostics:
        results["gen_diagnostics"] = lm.gen_diagnostics
    return results
