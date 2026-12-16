"""Generation through an in-process tpu-inference (vLLM on TPU) engine.

The engine boots with dummy weights (flax path, no tokenizer); the LLM body is then
synced from host memory (``sync_hf_weights``) and the embedding table replaced by
the predicted one (``swap_embedding``). It runs in-process so these calls pass
arrays by reference, and shares the chips with the training job:
``kv_cache_memory_bytes`` reserves exactly that much HBM, which is only returned
by ``shutdown_engine``.
"""
from __future__ import annotations

import contextlib
import os
import re
from typing import Iterable, Optional, Sequence

import numpy as np
import torch

from int.utils import LARGE_NEGATIVE


@contextlib.contextmanager
def torchax_disabled():
    """Engine calls must not see the caller's torchax env or mesh."""
    import jax
    import torchax

    with torchax.disable_temporarily(), jax.set_mesh(None):
        yield


SCAN_KEY_RE = re.compile(r"^(?P<prefix>.*\.)?(?P<attr>\w+)_host\.scanned\.params\.(?P<enc>.+)$")


def unstack_scan_items(items: Iterable[tuple[str, torch.Tensor]]) -> Iterable[tuple[str, torch.Tensor]]:
    """Invert ``ScannedLayerStack`` naming: ``<base>.<attr>_host.scanned.params.<name with . -> ___>``
    with a leading layer axis becomes per-layer ``<base>.<attr>.<i>.<name>``."""
    for key, value in items:
        m = SCAN_KEY_RE.match(key)
        if m is None:
            yield key, value
            continue
        prefix, attr, name = m.group("prefix") or "", m.group("attr"), m.group("enc").replace("___", ".")
        for i in range(value.shape[0]):
            yield f"{prefix}{attr}.{i}.{name}", value[i]


def iter_hf_named_weights_from_state(state: dict[str, torch.Tensor],
                                     cast_dtype: torch.dtype = torch.bfloat16) -> Iterable[tuple[str, torch.Tensor]]:
    """``(hf_name, cpu_tensor)`` pairs of a live (torchax, possibly sharded) weight dict.
    Gathers across hosts, so every host must call it."""
    from torchax.interop import jax_view
    from tqdm import tqdm

    from int.sharding import is_main_process, to_host

    def to_cpu(t: torch.Tensor) -> torch.Tensor:
        np32 = np.asarray(to_host(jax_view(t.detach()).astype("float32")))
        return torch.from_numpy(np32).to(cast_dtype)

    items = tqdm(state.items(), desc="gathering weights to host", disable=not is_main_process())
    yield from unstack_scan_items((k, to_cpu(v)) for k, v in items)


# RPA v3 block sizes (bq_sz, bkv_sz, bq_csz, bkv_csz) for TPU v4, which upstream has no
# defaults for. Valid for Qwen3-0.6B's heads; fit_v4_blocks shrinks them per model.
V4_RPA_BLOCK_SIZES = {
    "RPA_V3_DECODE_BLOCK_SIZES": (1, 1024, 1, 1024),
    "RPA_V3_PREFILL_BLOCK_SIZES": (256, 512, 128, 256),
    "RPA_V3_MIXED_BLOCK_SIZES": (256, 512, 128, 256),
}
V4_VMEM_BUDGET = 16 * (1 << 20) - (1 << 20)
RPA_PAGE_SIZE = 16


def fit_v4_blocks(blocks, *, num_kv_heads, q_per_kv, head_dim):
    """Halve the larger of the kv / q blocks until the kernel's own VMEM estimate fits."""
    import jax.numpy as jnp
    from tpu_inference.kernels.ragged_paged_attention.v3.kernel import get_vmem_estimate_bytes

    bq_sz, bkv_sz, bq_csz, bkv_csz = blocks

    def fits():
        return get_vmem_estimate_bytes(
            num_kv_heads, q_per_kv, head_dim, bq_sz, bkv_sz, jnp.bfloat16, jnp.bfloat16,
        ) <= V4_VMEM_BUDGET

    while not fits() and (bkv_sz > RPA_PAGE_SIZE or bq_sz > 1):
        if bkv_sz >= bq_sz and bkv_sz > RPA_PAGE_SIZE:
            bkv_sz //= 2
        elif bq_sz > 1:
            bq_sz //= 2
        else:
            bkv_sz //= 2
    if not fits():
        raise RuntimeError(f"no TPU v4 RPA block size fits VMEM (kv_heads={num_kv_heads}, q_per_kv={q_per_kv}, "
                           f"head_dim={head_dim})")
    return bq_sz, bkv_sz, min(bq_csz, bq_sz), min(bkv_csz, bkv_sz)


def set_v4_rpa_block_sizes(model_name: str, tp: int) -> None:
    """Default the RPA block-size env overrides on TPU v4 (``setdefault``: the environment wins)."""
    import jax
    from tpu_inference import utils as tpu_utils
    from transformers import AutoConfig

    kind = jax.devices()[0].device_kind
    if "TPU" not in kind or "v4" not in kind:
        return
    hf_config = AutoConfig.from_pretrained(model_name)
    num_heads = int(hf_config.num_attention_heads)
    num_kv_heads = int(getattr(hf_config, "num_key_value_heads", None) or num_heads)
    head_dim = int(getattr(hf_config, "head_dim", None) or hf_config.hidden_size // num_heads)
    # The kernel sees the per-chip head count.
    kv_per_chip = max(1, tpu_utils.get_padded_num_heads(num_kv_heads, tp) // tp)
    for key, blocks in V4_RPA_BLOCK_SIZES.items():
        fitted = fit_v4_blocks(blocks, num_kv_heads=kv_per_chip, q_per_kv=max(1, num_heads // num_kv_heads),
                               head_dim=head_dim)
        os.environ.setdefault(key, ",".join(str(b) for b in fitted))


def boot_engine(*, model_name: str, max_model_len: int, kv_cache_memory_bytes: int, vocab_size: int,
                max_num_seqs: Optional[int] = None):
    """An in-process tpu-inference ``LLM`` with dummy weights over every local chip.

    ``vocab_size`` (the padded eval vocab) must be a multiple of the chip count, or the
    engine pads it with rows that could win argmax."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("MODEL_IMPL_TYPE", "flax_nnx")
    os.environ.setdefault("SKIP_JAX_PRECOMPILE", "1")

    import jax
    from vllm import LLM

    tp = len(jax.local_devices())
    set_v4_rpa_block_sizes(model_name, tp)
    if vocab_size % tp:
        raise ValueError(f"vocab_size {vocab_size} is not a multiple of the engine's tensor-parallel size {tp}")
    kwargs = dict(
        model=model_name,
        max_model_len=int(max_model_len),
        # The scoring model runs in bf16 too.
        dtype="bfloat16",
        skip_tokenizer_init=True,
        config_format="hf",
        tokenizer_mode="hf",
        tensor_parallel_size=tp,
        kv_cache_memory_bytes=int(kv_cache_memory_bytes),
        # The KV of finished requests must not be reused across weight swaps.
        enable_prefix_caching=False,
        hf_overrides={"vocab_size": int(vocab_size)},
        load_format="dummy",
    )
    if max_num_seqs is not None:
        kwargs["max_num_seqs"] = int(max_num_seqs)
    if jax.process_count() > 1:
        # One engine per host over its local chips (the default picks host 0's).
        kwargs["additional_config"] = {"sharding": {"sharding_strategy": {
            "device_indexes": [d.id for d in jax.local_devices()][:tp]}}}
    llm = LLM(**kwargs)
    if not getattr(llm.llm_engine.vllm_config.model_config.hf_config, "tie_word_embeddings", False):
        raise NotImplementedError(f"{model_name} does not tie its embeddings")
    return llm


# Worker-side callables (run inside the engine worker via collective_rpc).


def refresh_state_leaves(runner) -> None:
    """Rebuild the runner's flattened param view after mutating params."""
    import jax
    from flax import nnx

    runner.state_leaves = (tuple(jax.tree_util.tree_leaves(runner.state))
                           if isinstance(runner.state, nnx.State) else runner.state)


def load_weights_on_worker(worker, named_weights) -> None:
    """Push HF-named CPU tensors through the flax model's own loader: the iterator
    API (Qwen3) or the checkpoint loader's in-memory hook (Llama 3)."""
    import jax
    from tpu_inference.models.jax.utils.weight_utils import LoadableWithIterator
    from tpu_inference.utils import to_jax_dtype

    runner = worker.model_runner
    model = runner.model
    with jax.set_mesh(runner.mesh):
        if isinstance(model, LoadableWithIterator):
            model.load_weights(iter(named_weights))
        else:
            # The loader casts to the config dtype, which is the torch one after boot.
            model_config = model.vllm_config.model_config
            original_dtype = model_config.dtype
            model_config.dtype = to_jax_dtype(original_dtype)
            model_config.runai_model_weights_iterator = iter(named_weights)
            try:
                model.load_weights(jax.random.PRNGKey(0))
            finally:
                model_config.runai_model_weights_iterator = None
                model_config.dtype = original_dtype
    refresh_state_leaves(runner)


def release_memory_on_worker(worker) -> None:
    """Delete the worker's params and KV cache now; it is unusable afterwards."""
    import jax

    runner = getattr(worker, "model_runner", None)
    if runner is None:
        return
    leaves = list(getattr(runner, "kv_caches", None) or ())
    for attr in ("state", "state_leaves"):
        obj = getattr(runner, attr, None)
        if obj is not None:
            leaves.extend(jax.tree_util.tree_leaves(obj))
    for leaf in leaves:
        if isinstance(leaf, jax.Array) and not leaf.is_deleted():
            leaf.delete()
    runner.kv_caches = []


def embedding_params(model):
    """``[(nnx.Param, hf_name)]`` holding the ``[V, H]`` embedding table: the embedding
    itself (Qwen3's JaxEmbed or Llama 3's nnx.Embed) and, when it is a distinct object,
    the tied lm_head (Llama 3 assigns it at construction but the live graph does not
    keep the aliasing)."""
    from flax import nnx

    out = []
    for module_attr, param_attr in (("embed_tokens", "weight"), ("embed", "embedding")):
        module = getattr(model.model, module_attr, None)
        param = getattr(module, param_attr, None) if module is not None else None
        if isinstance(param, nnx.Param):
            out.append((param, f"model.{module_attr}.{param_attr}"))
            break
    if not out:
        raise RuntimeError(f"no embedding param found on {type(model).__name__}")
    for owner, name in ((model.model, "model.lm_head"), (model, "lm_head")):
        obj = getattr(owner, "lm_head", None)
        if not isinstance(obj, nnx.Param):
            obj, name = getattr(obj, "weight", None), f"{name}.weight"
        if isinstance(obj, nnx.Param):
            if obj is not out[0][0]:
                out.append((obj, name))
            break
    return out


def swap_embedding_on_worker(worker, embedding) -> None:
    import jax
    import jax.numpy as jnp
    from tpu_inference.models.jax.utils.weight_utils import assign_and_shard_param

    runner = worker.model_runner
    embedding = np.asarray(embedding)
    with jax.set_mesh(runner.mesh):
        for param, name in embedding_params(runner.model):
            current = param.get_value()
            if tuple(current.shape) != embedding.shape:
                raise ValueError(f"engine {name} is {tuple(current.shape)}, got {embedding.shape}; boot the engine "
                                 "with vocab_size == the padded eval vocab size")
            assign_and_shard_param(param, jnp.asarray(embedding, dtype=current.dtype), name, mesh=runner.mesh)
    refresh_state_leaves(runner)


def set_logits_mask_on_worker(worker, mask) -> None:
    """Install the runner's additive ``[V]`` sampling mask (a pzett tpu-inference
    patch; ``SamplingParams.logit_bias`` is never applied by tpu-inference)."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec

    runner = worker.model_runner
    if not hasattr(runner, "vocab_logits_mask"):
        raise RuntimeError("tpu-inference checkout lacks the vocab_logits_mask patch")
    runner.vocab_logits_mask = None if mask is None else jax.device_put(
        np.ascontiguousarray(np.asarray(mask, dtype=np.float32)), NamedSharding(runner.mesh, PartitionSpec()))


def shutdown_engine(llm) -> None:
    """Free the engine's HBM (params + KV cache) and stop its core."""
    import gc

    with torchax_disabled():
        try:
            llm.collective_rpc(release_memory_on_worker)
        finally:
            core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
            if core is not None:
                core.shutdown()
    gc.collect()


class VllmGenerationBackend:
    """A booted, weight-synced engine for ``ZettLM.generate_until``."""

    def __init__(self, llm, *, vocab_size: int, max_model_len: int, eos_token_id: Optional[int],
                 max_gen_toks_default: int):
        self.llm = llm
        self.vocab_size = int(vocab_size)
        self.max_model_len = int(max_model_len)
        self.eos_token_id = eos_token_id
        self.max_gen_toks_default = int(max_gen_toks_default)

    @classmethod
    def boot_and_sync(cls, *, model_name: str, named_weights: Iterable[tuple[str, torch.Tensor]], vocab_size: int,
                      max_model_len: int, kv_cache_memory_bytes: int, pred_embedding, valid_vocab_size: int,
                      max_num_seqs: Optional[int] = None, eos_token_id: Optional[int] = None,
                      max_gen_toks_default: int = 256) -> "VllmGenerationBackend":
        """Boot, sync ``named_weights`` (the body, without the embedding) and swap in the
        padded ``[vocab_size, H]`` ``pred_embedding``. Ids >= ``valid_vocab_size`` are
        padding rows, masked out of sampling."""
        with torchax_disabled():
            llm = boot_engine(model_name=model_name, max_model_len=max_model_len,
                              kv_cache_memory_bytes=kv_cache_memory_bytes, vocab_size=vocab_size,
                              max_num_seqs=max_num_seqs)
            llm.collective_rpc(load_weights_on_worker, args=(list(named_weights),))
            llm.collective_rpc(swap_embedding_on_worker, args=(pred_embedding,))
        backend = cls(llm, vocab_size=vocab_size, max_model_len=max_model_len, eos_token_id=eos_token_id,
                      max_gen_toks_default=max_gen_toks_default)
        backend.set_valid_vocab_size(valid_vocab_size)
        return backend

    def shutdown(self) -> None:
        llm, self.llm = self.llm, None
        if llm is not None:
            shutdown_engine(llm)

    def set_valid_vocab_size(self, valid_vocab_size: int) -> None:
        """Fence off ids >= ``valid_vocab_size``. Reserved specials sit at the bottom of
        the vocabulary, so the EOS id must be below it."""
        valid = int(valid_vocab_size)
        if not 0 < valid <= self.vocab_size:
            raise ValueError(f"valid_vocab_size {valid} outside (0, {self.vocab_size}]")
        if self.eos_token_id is not None and int(self.eos_token_id) >= valid:
            raise ValueError(f"EOS id {self.eos_token_id} is not inside the realized vocab (< {valid})")
        mask = None
        if valid < self.vocab_size:
            mask = np.zeros((self.vocab_size,), dtype=np.float32)
            mask[valid:] = float(LARGE_NEGATIVE)
        with torchax_disabled():
            self.llm.collective_rpc(set_logits_mask_on_worker, args=(mask,))

    def generate(self, prompts_ids: Sequence[Sequence[int]], *, max_tokens: int, temperature: float = 0.0,
                 top_p: float = 1.0) -> list[list[int]]:
        """Generated ids only (the engine has no tokenizer)."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        sampling = SamplingParams(
            temperature=float(temperature),
            top_p=float(top_p),
            max_tokens=int(max_tokens),
            stop_token_ids=[self.eos_token_id] if self.eos_token_id is not None else None,
            detokenize=False,
        )
        with torchax_disabled():
            outputs = self.llm.generate([TokensPrompt(prompt_token_ids=list(ids)) for ids in prompts_ids], sampling)
        return [list(out.outputs[0].token_ids) for out in outputs]
