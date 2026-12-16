"""Train an INT: vocabulary reconstruction (edge / is-token / normalizer losses on
trie paths) and the tokenization function (semi-Markov CRF NLL over a candidate
token pool) on one shared trunk, in a single fused step per iteration."""
from __future__ import annotations

import dataclasses
import os
import queue
import re
import time
from pprint import pprint

import jax
import jax.numpy as jnp

# Persistent XLA compilation cache across runs.
jax.config.update("jax_compilation_cache_dir", "/dev/shm/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import multiprocessing as mp

import numpy as np
import optax
import orbax.checkpoint as ocp
import torch
import torch.nn.functional as F
import torchax
from orbax.checkpoint.checkpoint_managers import \
    preservation_policy as preservation_policy_lib
from orbax.checkpoint.checkpoint_managers import \
    save_decision_policy as save_decision_policy_lib
from torchax.interop import call_jax, jax_jit, jax_value_and_grad
from tqdm import tqdm

import wandb
from int.checkpoint import VOCAB_TOK_KEY
from int.config import Config, checkpoint_path, dump_config, load_config
from int.crf_device import (
    boundary_metrics_from_map,
    make_crf_device_fn,
    make_crf_viterbi_fn,
    partition_edges,
    viterbi_backtrace,
)
from int.dataset import VocabDataset
from int.infer import run_vocab_eval
from int.metrics import capacity_report
from int.model import TokenizerINT, standardize_tokenizer_table
from int.sharding import (
    all_processes_on_one_host,
    assert_same_across_processes,
    batch_fingerprint,
    hard_exit,
    is_main_process,
    make_mesh,
    make_sharded_weights,
    replicate_batch,
    shard_batch,
    slurm_task_count,
    sync,
    to_host,
    tpu_slice_host_count,
)
from int.tokfun_loader import open_tokfun_stores, tokfun_worker_fn

COMPUTE_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
FLOAT_DTYPES = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
MUON_EPS = 1e-7


def cast_floating(weights: dict, dtype: torch.dtype) -> dict:
    """Compute-dtype copy of the fp32 master weights (mixed precision)."""
    if dtype == torch.float32:
        return weights
    return {k: (v.to(dtype) if v.dtype in FLOAT_DTYPES else v) for k, v in weights.items()}


def make_lr_schedule(config: Config):
    """Linear warmup to config.lr, then linear decay to 0 at num_steps."""
    peak, warmup = config.lr, config.warmup_steps
    span = config.num_steps - warmup
    assert span > 0, f"warmup_steps={warmup} >= num_steps={config.num_steps}"

    def schedule(count):
        t = jnp.asarray(count, jnp.float32)
        frac = jnp.clip((t - warmup) / span, 0.0, 1.0)
        scale = jnp.where(t < warmup, t / max(warmup, 1), 1.0 - frac)
        return peak * jnp.clip(scale, 0.0, 1.0)

    return schedule


def compute_metrics(logits, labels, mask=None, eps: float = 1e-8) -> dict[str, float]:
    """Binary classification metrics from logits, optionally masked."""
    with torch.no_grad():
        mask = torch.ones_like(labels) if mask is None else mask.to(labels.dtype)
        preds = (logits > 0).float()
        tp = (preds * labels * mask).mean() / mask.mean()
        tn = ((1 - preds) * (1 - labels) * mask).mean() / mask.mean()
        fp = (preds * (1 - labels) * mask).mean() / mask.mean()
        fn = ((1 - preds) * labels * mask).mean() / mask.mean()
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = (2 * precision * recall) / (precision + recall + eps)
        accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "p": tp + fn, "n": tn + fp,
            "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def path_mask(params, pattern):
    return jax.tree_util.tree_map_with_path(
        lambda path, _: any(re.search(pattern, str(p), re.IGNORECASE) for p in path), params)


def trunk_mask(params):
    """2-D, non-embedding, non-head weights: Muon's branch, and the only ones decayed."""
    emb, head = path_mask(params, r"embed"), path_mask(params, r"head")
    return {k: v.ndim == 2 and not emb[k] and not head[k] for k, v in params.items()}


def train(config: Config):
    if os.environ.get("JAX_PLATFORMS") == "cpu":
        jax.config.update("jax_default_device", jax.devices("cpu")[0])

    # On a pod every host runs this script; only process 0 prints and logs.
    main_process = is_main_process()
    log = print if main_process else (lambda *a, **k: None)
    plog = pprint if main_process else (lambda *a, **k: None)
    if jax.process_count() > 1:
        print(f"[process {jax.process_index()}/{jax.process_count()}] "
              f"{jax.local_device_count()} local / {jax.device_count()} global devices")
    plog(config)

    assert config.tokfun_data_dir, "tokfun_data_dir must be set (scripts/prepare_tokfun_zarr.py)"
    assert config.vocab_data_dir, "vocab_data_dir must be set (scripts/prepare_vocab_zarr.py)"
    ctx_dim = config.tok_function.ctx_dim
    assert ctx_dim > 0, "tok_function.ctx_dim must be > 0"
    # Tokfun batch geometry: N pool rows, M texts, CRF chain length NDP, band L.
    tf_attrs = open_tokfun_stores(config.tokfun_data_dir)[1]
    TF_M = int(tf_attrs["M"])
    TF_N = int(tf_attrs["N"])
    TF_NDP = int(config.tok_function.maxlen)
    TF_L = int(config.tok_function.boundary_conv_kernel)
    TF_EMAX = int(round(config.tok_function.max_edges_per_byte * TF_M * TF_NDP))

    mp.set_start_method("forkserver")
    torch.manual_seed(config.seed)
    config_dict = dataclasses.asdict(config)
    if main_process:
        wandb.init(project="implicit-neural-tokenizers", name=config.name, config=config_dict)
        wandb.run.log_code()

    def wandb_log(*args, **kwargs):
        if main_process:
            wandb.log(*args, **kwargs)

    vocab_dataset = VocabDataset(
        path=config.vocab_data_dir, batch_size=config.num_vocab_chunks, seed=config.seed)
    # Tokenizer ids in both stores must index config.tokenizers_dataset.
    for source, name in ((vocab_dataset.tokenizers_dataset, config.vocab_data_dir),
                         (tf_attrs["tokenizers_dataset"], config.tokfun_data_dir)):
        assert source == config.tokenizers_dataset, (
            f"{name} was built from tokenizers_dataset={source!r} but "
            f"--tokenizers_dataset={config.tokenizers_dataset!r}")
    assert vocab_dataset.tokenizers_split == tf_attrs["tokenizers_split"]

    num_tokenizers = vocab_dataset.num_tokenizers
    num_special = vocab_dataset.num_special
    config.vocab.num_tokenizers = num_tokenizers
    config.tok_function.num_tokenizers = num_tokenizers
    config.vocab.num_normalizers = vocab_dataset.num_normalizers

    mesh = make_mesh(tp_size=1, data_size=config.data_size)
    num_devices = jax.device_count()
    fsdp_size = num_devices // config.data_size
    assert TF_N % (config.data_size * fsdp_size) == 0, (
        f"tokfun pool rows N={TF_N} must be divisible by data*fsdp="
        f"{config.data_size * fsdp_size} (prepare_tokfun_zarr.py --cand-rows)")
    # The CRF is row-sharded over the batch axes when the shard count divides M.
    TF_ROW_SHARDS = config.data_size * fsdp_size
    if TF_M % TF_ROW_SHARDS != 0:
        log(f"CRF row-sharding off: M={TF_M} % shards={TF_ROW_SHARDS} != 0")
        TF_ROW_SHARDS = 1
    crf_device_fn = make_crf_device_fn(
        TF_M, TF_NDP, TF_L, ctx_dim, mesh=mesh if TF_ROW_SHARDS > 1 else None)
    crf_viterbi_fn = make_crf_viterbi_fn(TF_M, TF_NDP, TF_L, ctx_dim, n_row_shards=TF_ROW_SHARDS)

    def build_tok_device_batch(tok_np):
        """Pad the flat CRF edge list to capacity (per shard) and split off the trunk inputs."""
        dev_row, dev_eb = tok_np["row_of_edge"], tok_np["edge_eb"]
        dev_dm, dev_slot = tok_np["edge_dm"], tok_np["edge_slot"]
        E = int(dev_row.size)
        e_local = TF_EMAX // TF_ROW_SHARDS
        if TF_ROW_SHARDS > 1:
            er, eeb, edm, esl, shard_offered = partition_edges(
                dev_row, dev_eb, dev_dm, dev_slot, TF_M, TF_ROW_SHARDS, e_local)
        else:
            shard_offered = np.array([E], np.int64)
            keep = min(E, e_local)

            def pad_edges(a, fill):
                out = np.full(TF_EMAX, fill, np.int32)
                out[:keep] = a[:keep]
                return out
            er, eeb = pad_edges(dev_row, -1), pad_edges(dev_eb, 0)
            edm, esl = pad_edges(dev_dm, 0), pad_edges(dev_slot, -1)
        edges_dropped = int(np.maximum(shard_offered - e_local, 0).sum())
        crf = {
            "edge_row": er, "edge_eb": eeb, "edge_dm": edm, "edge_slot": esl,
            "longest_slot": tok_np["longest_slot"],
            # Real edges after truncation: the divisor of the psi^2 mean.
            "n_real_edges": np.int32(((er >= 0) & (esl >= 0)).sum()),
            "text_len": tok_np["text_len"].astype(np.int32),
            "gold_slot": tok_np["gold_slot"].astype(np.int32),
            "gold_ends": tok_np["gold_ends"].astype(np.int32),
            "gold_valid": tok_np["gold_valid"],
        }
        pool_keys = ("pool_bytes", "pool_segment_ids", "pool_position_ids", "pool_tokenizer_ids")
        return {
            "pool": {k: tok_np[k] for k in pool_keys},
            "crf": crf,
            "capacity": capacity_report(
                "crf_edges", used=E - edges_dropped, capacity=TF_EMAX,
                dropped=edges_dropped, offered=E,
                extras={"shard_fill_max": float(shard_offered.max()) / e_local}),
        }

    with torchax.default_env() as env, jax.set_mesh(mesh):
        log(f"Mesh: {num_devices} devices (data={config.data_size}, fsdp={fsdp_size})")
        model = TokenizerINT(config)
        log(f"Num. tokenizers: {num_tokenizers}; "
            f"parameters: {sum(p.numel() for p in model.parameters()):,}")
        weights = make_sharded_weights(model, mesh)
        compute_dtype = COMPUTE_DTYPES[config.compute_dtype]
        schedule = make_lr_schedule(config)

        def make_optimizer(w):
            # Muon on the trunk matrices (PyTorch stores linear weights (out, in),
            # hence dimension numbers (1, 0)); Adam on everything else.
            mask = trunk_mask(w)
            opt = optax.contrib.muon(
                learning_rate=schedule, weight_decay=config.weight_decay,
                weight_decay_mask=mask,
                muon_weight_dimension_numbers=jax.tree.map(
                    lambda v, t: optax.contrib.MuonDimensionNumbers(1, 0) if t else None, w, mask),
                consistent_rms=0.2,
                eps=MUON_EPS,
            )
            if config.max_grad_norm > 0:
                opt = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), opt)
            return opt

        # Two optimizers over disjoint subsets: the trunk (`vocab_int.*`) and the score head.
        vocab_weights = {k: v for k, v in weights.items() if k.startswith("vocab_int.")}
        tok_weights = {k: v for k, v in weights.items() if not k.startswith("vocab_int.")}
        vocab_optimizer = make_optimizer(vocab_weights)
        tok_optimizer = make_optimizer(tok_weights)
        vocab_opt_state = call_jax(vocab_optimizer.init, vocab_weights)
        tok_opt_state = call_jax(tok_optimizer.init, tok_weights)

        noise_logprobs = jnp.log(jnp.ones((256,)) / 256)
        # Normalizer head targets: the tokenizer ids the store actually contains.
        active_ids_np = np.asarray(vocab_dataset.tokenizer_ids, dtype=np.int64)
        active_tokenizer_ids = torch.from_numpy(active_ids_np.astype(np.int32)).to(device="jax")
        all_normalizer_ids = torch.from_numpy(
            vocab_dataset.tokenizer_id_to_normalizer_id[active_ids_np]).to(device="jax")

        # Per-task gradient norms on the shared (non-head) weights.
        head, emb = path_mask(vocab_weights, r"head"), path_mask(vocab_weights, r"embed")
        grad_groups = {
            "trunk": [k for k in vocab_weights if not head[k] and not emb[k]],
            "embed": [k for k in vocab_weights if not head[k] and emb[k]],
        }

        def per_task_grad_report(tok_grad, vocab_grad, eps=1e-12):
            report = {}
            for group, keys in grad_groups.items():
                tn = torch.sqrt(sum((tok_grad[k].float() ** 2).sum() for k in keys))
                vn = torch.sqrt(sum((vocab_grad[k].float() ** 2).sum() for k in keys))
                dot = sum((tok_grad[k].float() * vocab_grad[k].float()).sum() for k in keys)
                report[f"grad/{group}/cosine"] = dot / (tn * vn).clamp_min(eps)
                report[f"grad/{group}/tok_norm"] = tn
                report[f"grad/{group}/vocab_norm"] = vn
                report[f"grad/{group}/vocab_over_tok"] = vn / tn.clamp_min(eps)
            return report

        def with_std_table(fwd, vw):
            """The trunk consumes the per-dimension standardized tokenizer table."""
            out = dict(fwd)
            out[VOCAB_TOK_KEY] = standardize_tokenizer_table(vw[VOCAB_TOK_KEY]).to(out[VOCAB_TOK_KEY].dtype)
            return out

        def score_pool(fwd_weights, tw, b):
            """Trunk forward over the candidate pool + fp32 score readout -> (s, u, v_tok)."""
            cand_out = torch.func.functional_call(
                model, fwd_weights, args=(b["pool_bytes"].long(),),
                kwargs={"tokenizer_ids": b["pool_tokenizer_ids"],
                        "segment_ids": b["pool_segment_ids"].long(),
                        "position_ids": b["pool_position_ids"].long()})
            readout = F.linear(cand_out["last_hidden_state"].float(),
                               tw["score_head.weight"].float())   # [N, 1, C, 1+2d]
            s = readout[..., 0].reshape(-1)
            u = readout[..., 1:1 + ctx_dim].reshape(-1, ctx_dim)
            v_tok = readout[..., 1 + ctx_dim:1 + 2 * ctx_dim].reshape(-1, ctx_dim)
            return s, u, v_tok

        def tok_loss_fn(vw, tw, tb):
            """Tok-function stream: pool forward -> device CRF NLL + psi L2."""
            fwd = with_std_table(cast_floating({**vw, **tw}, compute_dtype), vw)
            gold_valid = tb["gold_valid"]                      # [M, D] bool
            total_tokens = gold_valid.float().sum().clamp_min(1.0)
            s, u, v_tok = score_pool(fwd, tw, tb)
            logZ, gold, psi_sq = call_jax(
                crf_device_fn, s, u, v_tok,
                tb["edge_row"], tb["edge_eb"], tb["edge_dm"],
                tb["edge_slot"], tb["longest_slot"], tb["text_len"],
                tb["gold_slot"], tb["gold_ends"], gold_valid)
            nll = (logZ.sum() - gold.sum()) / total_tokens
            # The CRF has a flat c*len(token) gauge; the L2 on psi pins it.
            psi_l2 = psi_sq.sum() / tb["n_real_edges"].float().clamp_min(1.0)
            loss = nll + config.psi_l2_weight * psi_l2
            report = {
                "tok_function_loss/crf": nll,
                "tok_function/logZ_mean": logZ.sum() / total_tokens,
                "tok_function/gold_score_mean": gold.sum() / total_tokens,
                "tok_function/psi_rms": psi_l2.sqrt(),
                "tok_function/u_norm": u.detach().float().norm(),
                "tok_function/v_tok_norm": v_tok.detach().float().norm(),
            }
            return loss, (report, (s.detach(), u.detach(), v_tok.detach()))

        def vocab_loss_fn(vw, bv):
            """Vocab stream: trie-path edge / is-token BCE + normalizer CE."""
            fwd = with_std_table(cast_floating(vw, compute_dtype), vw)
            vocab_output = torch.func.functional_call(
                model.vocab_int, {k[len("vocab_int."):]: v for k, v in fwd.items()},
                args=(bv["input_bytes"],),
                kwargs={"tokenizer_ids": bv["tokenizer_ids"],
                        "segment_ids": bv["segment_ids"].long(),
                        "position_ids": bv["position_ids"].long()})
            edge_logits = vocab_output["edge_logits"].float()
            is_token_logits = vocab_output["is_token_logits"].float()
            edge_valid_mask = bv["attention_mask"][..., None].expand_as(bv["edge_labels"])
            # BFS reads is-token only at interior non-root nodes.
            is_token_valid_mask = (bv["attention_mask"] & bv["edge_labels"].any(-1)
                                   & (bv["position_ids"] > 0))
            edge_loss = F.binary_cross_entropy_with_logits(
                edge_logits, bv["edge_labels"].float(), reduction="none")
            is_token_loss = F.binary_cross_entropy_with_logits(
                is_token_logits, bv["is_token_labels"].float(), reduction="none")
            edge_loss = (edge_loss * edge_valid_mask).sum() / edge_valid_mask.sum().clamp_min(1e-8)
            is_token_loss = (is_token_loss * is_token_valid_mask).sum() / is_token_valid_mask.sum().clamp_min(1e-8)
            # Normalizer head reads the standardized table through tokenizer_in_proj.
            normalizer_embeds = F.embedding(
                active_tokenizer_ids, standardize_tokenizer_table(vw[VOCAB_TOK_KEY]))
            normalizer_hidden = F.linear(normalizer_embeds, vw["vocab_int.tokenizer_in_proj.weight"])
            normalizer_logits = F.linear(normalizer_hidden, vw["vocab_int.normalizer_head.weight"])
            normalizer_loss = F.cross_entropy(normalizer_logits, all_normalizer_ids, reduction="mean")
            # Mean BCE over all 257 labels per position (256 edges + is-token).
            n_edge = edge_logits.shape[-1]
            vocab_loss = (n_edge * edge_loss + is_token_loss) / (n_edge + 1)
            loss = config.vocab_loss_weight * vocab_loss + normalizer_loss
            report = {
                "vocab_loss/total": vocab_loss,
                "vocab_loss/edge": edge_loss, "vocab_loss/is_token": is_token_loss,
                "loss/normalizer": normalizer_loss,
                **capacity_report("vocab_batch", fill=bv["attention_mask"].float().mean()),
                **{f"edge_metric/{k}": v for k, v in compute_metrics(
                    edge_logits, bv["edge_labels"], edge_valid_mask).items()},
                **{f"is_token_metric/{k}": v for k, v in compute_metrics(
                    is_token_logits, bv["is_token_labels"], is_token_valid_mask).items()},
            }
            return loss, report

        tok_grad_fn = jax_value_and_grad(
            tok_loss_fn, kwargs_for_value_and_grad={"has_aux": True, "argnums": (0, 1)})
        vocab_grad_fn = jax_value_and_grad(
            vocab_loss_fn, kwargs_for_value_and_grad={"has_aux": True, "argnums": 0})

        def train_step(rng, vocab_weights, tok_weights, vocab_opt_state, tok_opt_state,
                       tok_b, vocab, eps=1e-8):
            env.manual_seed(rng)
            gumbel_key = jax.random.split(jax.random.PRNGKey(env.t2j_iso(rng)))[0]
            vocab = jax.tree.map(lambda x: env.t2j_iso(x), vocab)
            for key in ("edge_labels", "is_token_labels", "attention_mask", "special_mask"):
                vocab[key] = jnp.unpackbits(vocab[key], axis=-1).astype(jnp.bool_)
            # Each special (end-of-path) position gets a uniformly sampled byte
            # that is NOT an edge of the previous node.
            special_mask = vocab["special_mask"]
            edge_labels = vocab["edge_labels"]
            input_bytes = vocab["input_bytes"]
            b_idx, c_idx, s_idx = jnp.where(special_mask, size=num_special)
            valid_special = jnp.arange(num_special) < special_mask.sum()
            invalid_mask = (1 - edge_labels[b_idx, c_idx, s_idx - 1]).astype(jnp.bool_)
            log_probs_masked = jnp.where(invalid_mask, noise_logprobs[None, :], float("-inf"))
            gumbel_u = jax.random.uniform(gumbel_key, invalid_mask.shape)
            gumbel_noise = -jnp.log(-jnp.log(gumbel_u + eps))
            sampled = (log_probs_masked + gumbel_noise).argmax(axis=-1)
            sampled = jnp.where(valid_special, sampled, input_bytes[b_idx, c_idx, s_idx])
            vocab["input_bytes"] = input_bytes.at[b_idx, c_idx, s_idx].set(sampled)
            vocab = {k: env.j2t_iso(v) for k, v in vocab.items()}

            (_, (report, cand)), (tok_grad_v, tok_grad_t) = tok_grad_fn(
                vocab_weights, tok_weights, tok_b)
            (_, vocab_report), vocab_grad_v = vocab_grad_fn(vocab_weights, vocab)
            report.update(vocab_report)
            report.update(per_task_grad_report(tok_grad_v, vocab_grad_v))

            grad_v = {k: tok_grad_v[k] + vocab_grad_v[k] for k in vocab_weights}
            grad_t = tok_grad_t
            upd_v, new_ov = call_jax(vocab_optimizer.update, grad_v, vocab_opt_state, vocab_weights)
            new_vw = call_jax(optax.apply_updates, vocab_weights, upd_v)
            upd_t, new_ot = call_jax(tok_optimizer.update, grad_t, tok_opt_state, tok_weights)
            new_tw = call_jax(optax.apply_updates, tok_weights, upd_t)
            report["loss/vocab_gradnorm"] = torch.sqrt(sum((g ** 2).sum() for g in grad_v.values()))
            report["loss/tok_gradnorm"] = torch.sqrt(sum((g ** 2).sum() for g in grad_t.values()))
            return new_vw, new_tw, new_ov, new_ot, report, cand

        start_step = 0
        checkpoint_dir = checkpoint_path(config.checkpoint_dir)
        # Every process writes its shards to the same path, so a multi-host run
        # needs a shared location (one-host multi-process runs share the local fs).
        if (jax.process_count() > 1 and "://" not in str(config.checkpoint_dir)
                and not all_processes_on_one_host()):
            raise ValueError(
                f"checkpoint_dir={config.checkpoint_dir!r} is a local path in a "
                "multi-host run; pass a gs:// URI or a shared mount.")
        if config.resume_from:
            resume_dir = checkpoint_path(config.resume_from)
            resume_manager = ocp.CheckpointManager(resume_dir)
            latest_step = resume_manager.latest_step()
            if latest_step is None:
                raise ValueError(f"No checkpoint found in {resume_dir}")
            log(f"Restoring from checkpoint at step {latest_step}...")

            def abstract(x):
                jx = env.t2j_iso(x)
                return jax.ShapeDtypeStruct(jx.shape, jx.dtype, sharding=jx.sharding)
            abstract_state = {
                "vocab_weights": jax.tree.map(abstract, vocab_weights),
                "tok_weights": jax.tree.map(abstract, tok_weights),
                "vocab_opt_state": jax.tree.map(abstract, vocab_opt_state),
                "tok_opt_state": jax.tree.map(abstract, tok_opt_state),
            }
            restored = resume_manager.restore(latest_step, args=ocp.args.StandardRestore(abstract_state))
            vocab_weights = jax.tree.map(env.j2t_iso, restored["vocab_weights"])
            tok_weights = jax.tree.map(env.j2t_iso, restored["tok_weights"])
            vocab_opt_state = jax.tree.map(env.j2t_iso, restored["vocab_opt_state"])
            tok_opt_state = jax.tree.map(env.j2t_iso, restored["tok_opt_state"])
            start_step = latest_step
            resume_manager.close()

        # Single writer creates the run directory; the others wait at the barrier.
        if main_process:
            if config.resume_from:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
            else:
                ocp.test_utils.erase_and_create_empty(checkpoint_dir)
            dump_config(config, checkpoint_dir / "args.yaml")
        sync("checkpoint dir ready")
        # Rolling latest checkpoint for resume, plus the final step kept for good.
        final_step = [config.num_steps]
        checkpoint_manager = ocp.CheckpointManager(
            checkpoint_dir,
            options=ocp.CheckpointManagerOptions(
                save_decision_policy=save_decision_policy_lib.AnySavePolicy([
                    save_decision_policy_lib.FixedIntervalPolicy(config.checkpoint_interval),
                    save_decision_policy_lib.SpecificStepsPolicy(final_step),
                ]),
                preservation_policy=preservation_policy_lib.AnyPreservationPolicy([
                    preservation_policy_lib.LatestN(1),
                    preservation_policy_lib.CustomSteps(final_step),
                ]),
            ),
        )

        # Tokfun loader: one queue per worker, drained round-robin, so the batch
        # order is deterministic (every pod host must see the same batch).
        n_load_workers = max(1, config.vocab_num_workers)
        tok_ctx = mp.get_context("forkserver")
        tok_shutdown = tok_ctx.Event()
        per_worker_depth = max(2, config.queue_size // n_load_workers)
        tok_qs = [tok_ctx.Queue(maxsize=per_worker_depth) for _ in range(n_load_workers)]
        tok_workers = [
            tok_ctx.Process(
                target=tokfun_worker_fn,
                args=(None, tok_qs[wid], tok_shutdown, wid, n_load_workers,
                      config.tokfun_data_dir, config, start_step),
                daemon=True,
            )
            for wid in range(n_load_workers)
        ]
        for w in tok_workers:
            w.start()
        # Both loaders replay to start_step, so a resumed run sees the same stream.
        vocab_dataset.set_start_step(start_step)

        def shutdown_tok_workers():
            """Reap the loader pool before os._exit. Queues are drained first so
            workers blocked in put() can reach their shutdown check."""
            tok_shutdown.set()
            deadline = time.time() + 10
            while time.time() < deadline and any(w.is_alive() for w in tok_workers):
                for q in tok_qs:
                    try:
                        q.get_nowait()
                    except (queue.Empty, OSError, ValueError):
                        pass
                time.sleep(0.05)
            for w in tok_workers:
                w.join(timeout=5)
                if w.is_alive():
                    w.terminate()
                    w.join(timeout=5)
                if w.is_alive():
                    w.kill()
                    w.join(timeout=5)
            for q in tok_qs:
                q.close()

        tok_draw = [start_step]  # round-robin cursor, keyed to the global step

        def get_from_worker(wid):
            q = tok_qs[wid]
            while True:
                try:
                    return q.get(timeout=30)
                except queue.Empty:
                    if not tok_workers[wid].is_alive():
                        raise RuntimeError(
                            f"tokfun loader worker {wid} died (exit {tok_workers[wid].exitcode})")

        def next_tok_batch(step):
            tok_np = get_from_worker(tok_draw[0] % n_load_workers)
            tok_draw[0] += 1
            if jax.process_count() > 1 and step % config.log_interval == 0:
                assert_same_across_processes(
                    batch_fingerprint(tok_np), f"tokfun batch at step {step}")
            dev = build_tok_device_batch(tok_np)
            pool, crf = dev["pool"], dev["crf"]
            shard_batch(pool, mesh)
            # 0-d entries cannot be sharded along dim 0.
            scalars = {"n_real_edges": crf.pop("n_real_edges")}
            if TF_ROW_SHARDS > 1:
                shard_batch(crf, mesh)
            else:
                replicate_batch(crf, mesh)
            replicate_batch(scalars, mesh)
            host = {"text_len": tok_np["text_len"], "gold_ends": tok_np["gold_ends"]}
            return {"batch": {**pool, **crf, **scalars}, "host": host,
                    "capacity": dev["capacity"]}

        def prep_vocab_batch(vocab_np):
            vocab = {k: np.expand_dims(a, axis=1) for k, a in vocab_np.items()
                     if k not in ("tokenizer_id", "normalizer_ids")}  # [B,S] -> [B,1,S]
            vocab["tokenizer_ids"] = vocab_np["tokenizer_id"].astype(np.int32)
            vocab["normalizer_ids"] = vocab_np["normalizer_ids"]
            shard_batch(vocab, mesh)
            return vocab

        jstep = [None]
        jvit = [None]

        def run_step(rng_int, vocab_weights, tok_weights, vocab_opt_state, tok_opt_state,
                     tok_batch, vocab):
            if jstep[0] is None:
                sh = lambda t: jax.tree.map(lambda x: env.t2j_iso(x).sharding, t)
                jstep[0] = jax_jit(train_step, kwargs_for_jax_jit={
                    "donate_argnums": (1, 2, 3, 4),
                    "in_shardings": (None, sh(vocab_weights), sh(tok_weights),
                                     sh(vocab_opt_state), sh(tok_opt_state),
                                     sh(tok_batch), sh(vocab)),
                    "out_shardings": (sh(vocab_weights), sh(tok_weights),
                                      sh(vocab_opt_state), sh(tok_opt_state), None, None)})
            return jstep[0](rng_int, vocab_weights, tok_weights, vocab_opt_state,
                            tok_opt_state, tok_batch, vocab)

        def launch_crf_log_metrics(cand, tok):
            """Viterbi backpointers and E[segments] (= sum of d logZ / d s) on
            device, launched async; consumed one log interval later."""
            if jvit[0] is None:
                def metrics_jax(s, u, v_tok, *tb):
                    args = (s, u, v_tok, *tb)
                    e_seg = jax.grad(lambda s_: crf_device_fn(s_, *args[1:])[0].sum())(s).sum()
                    return crf_viterbi_fn(*args), e_seg
                jvit[0] = jax.jit(metrics_jax)
            b = tok["batch"]
            order = ("edge_row", "edge_eb", "edge_dm", "edge_slot", "longest_slot",
                     "text_len", "gold_slot", "gold_ends", "gold_valid")
            tb = tuple(env.t2j_iso(b[k]) for k in order)
            s, u, v_tok = (env.t2j_iso(c) for c in cand)
            argband, e_seg = jvit[0](s, u, v_tok, *tb)
            return argband, e_seg, tok["host"]

        def consume_crf_log_metrics(pending):
            argband, e_seg, host = pending
            map_ends, map_ntok = viterbi_backtrace(np.asarray(to_host(argband)), host["text_len"])
            vit = boundary_metrics_from_map(map_ends, map_ntok, host["gold_ends"])
            gold_segments = float((host["gold_ends"] > 0).sum())
            e_seg = float(to_host(e_seg))
            return {
                **{f"viterbi_{k}": v for k, v in vit.items()},
                "expected_segments_per_gold": e_seg / max(1.0, gold_segments),
            }

        def std_tables(w):
            """Fuse the standardization into the saved / evaluated table."""
            if VOCAB_TOK_KEY not in w:
                return w
            return {**w, VOCAB_TOK_KEY: standardize_tokenizer_table(w[VOCAB_TOK_KEY])}

        def run_eval(log_step):
            log(f"Running vocab reconstruction eval at step {log_step}...")
            eval_weights = {k: env.t2j_iso(v)
                            for k, v in std_tables({**vocab_weights, **tok_weights}).items()}
            eval_metrics = run_vocab_eval(
                env=env, vocab_model=model.vocab_int, weights=eval_weights,
                tokenizers_dataset=config.tokenizers_dataset,
                tokenizer_ids=[int(t) for t in vocab_dataset.tokenizer_ids],
                tokenizers_split=vocab_dataset.tokenizers_split, config=config,
            )
            plog(eval_metrics)
            wandb_log(eval_metrics, step=log_step)

        start_time = time.time()
        log("Starting training...")
        train_metrics = []
        rng = jax.random.PRNGKey(config.seed)
        for _ in range(start_step):
            _, rng = jax.random.split(rng)
        vit_metrics = {}
        vit_pending = None

        for step in tqdm(range(start_step, config.num_steps), disable=not main_process):
            _, rng = jax.random.split(rng)
            tok = next_tok_batch(step)
            vocab = prep_vocab_batch(vocab_dataset.get_batch())
            (vocab_weights, tok_weights, vocab_opt_state, tok_opt_state,
             report, cand) = run_step(rng[0], vocab_weights, tok_weights, vocab_opt_state,
                                      tok_opt_state, tok["batch"], vocab)
            if step % config.log_interval == 0:
                if vit_pending is not None:
                    vit_metrics = consume_crf_log_metrics(vit_pending)
                vit_pending = launch_crf_log_metrics(cand, tok)
                if not vit_metrics:  # first log step: block once to fix the key set
                    vit_metrics = consume_crf_log_metrics(vit_pending)
                    vit_pending = None

            train_metrics.append({
                **report,
                **{k: float(v) for k, v in tok["capacity"].items()},
                **{f"tok_function/{k}": v for k, v in vit_metrics.items()},
            })

            if (step + 1) % config.sync_interval == 0:
                # Fetch each leaf before stacking (global arrays on a pod).
                stacked = jax.tree.map(lambda *xs: np.stack(to_host(list(xs))), *train_metrics)
                end_step = step + 1
                s0 = end_step - config.sync_interval
                for i in range(s0, end_step, config.log_interval):
                    log_dict = {"step": i + config.log_interval}
                    for key, values in stacked.items():
                        window = values[i - s0: i - s0 + config.log_interval]
                        reduce_fn = np.max if key.endswith("_max") else np.mean
                        log_dict[key] = float(reduce_fn(window))
                    log_dict["lr"] = float(schedule(i + config.log_interval))
                    if i == end_step - config.log_interval:
                        elapsed = time.time() - start_time
                        log_dict["time/elapsed"] = elapsed
                        log_dict["time/step"] = elapsed / (end_step - start_step)
                        plog(f"Step {i + config.log_interval}:")
                        plog(log_dict)
                    wandb_log(log_dict, step=i + config.log_interval)
                train_metrics = []

            if config.eval_interval > 0 and (step + 1) % config.eval_interval == 0:
                run_eval(log_step=step + 1)

            fuse = checkpoint_manager.should_save(step + 1)
            checkpoint_manager.save(
                step + 1,
                args=ocp.args.StandardSave(
                    {
                        "vocab_weights": std_tables(vocab_weights) if fuse else vocab_weights,
                        "tok_weights": tok_weights,
                        "vocab_opt_state": vocab_opt_state,
                        "tok_opt_state": tok_opt_state,
                    },
                    custom_metadata={**config_dict, "step": step + 1},
                ),
            )

        # Every process must close (it finalizes the multi-process save).
        checkpoint_manager.close()
        sync("training complete")
        shutdown_tok_workers()
        if main_process:
            wandb.finish()
        jax.distributed.shutdown()
        # Skip interpreter teardown, which can hang on JAX/orbax threads.
        hard_exit()


if __name__ == "__main__":
    # Multi-process runs (TPU pod: one process per host; GPU: one per device via
    # srun) need the distributed client; a one-host TPU slice must not call it.
    if os.environ.get("JAX_PLATFORMS") != "cpu" and (
            slurm_task_count() > 1 or tpu_slice_host_count() > 1):
        jax.distributed.initialize()
    train(load_config())
