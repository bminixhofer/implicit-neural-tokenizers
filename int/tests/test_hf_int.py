"""Tests for the HuggingFace PyTorch INT modeling files (int/hf/)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torchax
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers import AutoModel

from int.config import Config, TokFunctionConfig, VocabConfig
from int.hf import INTNormalizer, ImplicitNeuralTokenizerConfig, ImplicitNeuralTokenizerModel, ReconstructedTokenizer
from int.host_decode import host_tokenize_decode_unigram, token_lengths_from_offsets
from int.infer import reconstruct_vocab, split_readout
from int.model import TokenizerINT, VocabINT


def _tiny_configs():
    int_cfg = Config(
        vocab=VocabConfig(
            hidden_size=32,
            num_tokenizers=5,
            num_normalizers=3,
            num_layers=2,
            maxlen=16,
            ffn_dim=64,
            logit_bias=-2.0,
            mixer_state_size=16,
            tok_emb_size=8,
        ),
        tok_function=TokFunctionConfig(
            hidden_size=32,
            num_tokenizers=5,
            num_normalizers=-1,
            num_layers=2,
            maxlen=32,
            ffn_dim=64,
            logit_bias=-2.0,
            mixer_state_size=16,
            tok_emb_size=8,
            boundary_conv_kernel=16,
            ctx_dim=4,
        ),
    )
    hf_cfg = ImplicitNeuralTokenizerConfig(
        hidden_size=32,
        num_layers=2,
        ffn_dim=64,
        mixer_state_size=16,
        tok_emb_size=8,
        maxlen=16,
        boundary_conv_kernel=16,
        ctx_dim=4,
        logit_bias=-2.0,
        rms_norm_eps=1e-8,
        num_tokenizers=5,
        num_normalizers=3,
        tokenizer_names=[f"org/tok-{i}" for i in range(5)],
        normalizers_file=None,
    )
    return int_cfg, hf_cfg


def test_forward_and_bfs_parity_with_jax():
    torch.manual_seed(7)
    int_cfg, hf_cfg = _tiny_configs()

    jax_tok_model = TokenizerINT(int_cfg)
    with torch.no_grad():
        for name, p in jax_tok_model.named_parameters():
            scale = 0.05 if "edge_head" not in name else 0.15
            p.copy_(torch.randn_like(p) * scale)
        # Boost a small handful of edge weights so BFS branches cleanly without overflowing max_width.
        jax_tok_model.vocab_int.edge_head.weight[:6] *= 4.0
    raw_weights = {k: v.detach().float().numpy() for k, v in jax_tok_model.state_dict().items()}
    rng = np.random.default_rng(11)
    int_cfg.vocab.logit_bias = -3.0
    int_cfg.tok_function.logit_bias = -3.0
    hf_cfg.logit_bias = -3.0

    hf_model = ImplicitNeuralTokenizerModel(hf_cfg)
    hf_model.load_state_dict({k: torch.from_numpy(v) for k, v in raw_weights.items()})
    hf_model.eval()

    # 1. Sequence forward parity.
    byte_ids = rng.integers(0, 256, size=(2, 1, 10), dtype=np.int32)
    tok_ids = np.array([1, 3], dtype=np.int32)
    jax_weights = {k: jnp.asarray(v) for k, v in raw_weights.items()}
    vocab_weights = {k[len("vocab_int."):]: v for k, v in jax_weights.items() if k.startswith("vocab_int.")}

    with torchax.default_env() as env:
        jax_out = torch.func.functional_call(
            VocabINT(int_cfg.vocab),
            {k: env.j2t_iso(v) for k, v in vocab_weights.items()},
            args=(env.j2t_iso(jnp.asarray(byte_ids)),),
            kwargs={"tokenizer_ids": env.j2t_iso(jnp.asarray(tok_ids)), "remat": False},
        )
        jax_edge = np.asarray(jax_out["edge_logits"].jax())
        jax_istok = np.asarray(jax_out["is_token_logits"].jax())
        jax_trunk = np.asarray(jax_out["trunk_hidden_state"].jax())

    with torch.inference_mode():
        hf_out = hf_model(
            torch.from_numpy(byte_ids).long(),
            tokenizer_ids=torch.from_numpy(tok_ids).long(),
        )

    np.testing.assert_allclose(hf_out["edge_logits"].numpy(), jax_edge, atol=5e-4, rtol=1e-4)
    np.testing.assert_allclose(hf_out["is_token_logits"].numpy(), jax_istok, atol=5e-4, rtol=1e-4)
    np.testing.assert_allclose(hf_out["trunk_hidden_state"].numpy(), jax_trunk, atol=5e-4, rtol=1e-4)

    # 2. Normalizer head parity.
    emb = raw_weights["vocab_int.tokenizer_embedding.weight"][2]
    jax_norm_logits = (emb @ raw_weights["vocab_int.tokenizer_in_proj.weight"].T) @ raw_weights["vocab_int.normalizer_head.weight"].T
    e2 = hf_model.to_embedding("org/tok-2")
    hf_norm_logits = hf_model.predict_normalizer_logits(e2).detach().numpy()
    np.testing.assert_allclose(hf_norm_logits, jax_norm_logits, atol=1e-5, rtol=1e-5)
    assert hf_model.predict_normalizer(e2) == int(np.argmax(jax_norm_logits))

    # 3. BFS vocabulary + score readout parity.
    with torchax.default_env() as env:
        tb, _, tr, toff, ntok, _ = reconstruct_vocab(
            env=env,
            vocab_model=VocabINT(int_cfg.vocab),
            vocab_weights=vocab_weights,
            score_head_weight=jax_weights["score_head.weight"],
            tokenizer_id=jnp.array(2, dtype=jnp.int32),
            config=int_cfg.vocab,
            max_depth=4,
            score_threshold=0.5,
            batch_size=64,
            max_completions=2048,
            max_width=2048,
        )
    total = int(jax.device_get(ntok))
    assert total > 256, "Expected multi-byte tokens to be discovered"
    tb_np = np.asarray(jax.device_get(tb[:total]), dtype=np.uint8)
    tl_np = token_lengths_from_offsets(np.asarray(jax.device_get(toff)), total)
    jax_vocab = [bytes(tb_np[i, : tl_np[i]].tolist()) for i in range(total)]
    jax_readout = np.asarray(jax.device_get(tr[:total]), dtype=np.float32)

    hf_out_bfs = hf_model.reconstruct_vocab(
        e2, max_depth=4, score_threshold=0.5, batch_size=64, max_vocab_size=2048, max_width=2048
    )
    assert set(hf_out_bfs.vocab) == set(jax_vocab)
    assert hf_out_bfs.k1 is not None and hf_out_bfs.k2 is not None
    # Scores on matching surfaces should agree closely (JAX BFS packs GRU state in bf16).
    jax_map = {tok: jax_readout[i, 0] for i, tok in enumerate(jax_vocab)}
    for i, tok in enumerate(hf_out_bfs.vocab):
        assert abs(float(hf_out_bfs.scores[i]) - float(jax_map[tok])) < 5e-2


@pytest.mark.parametrize("ctx_dim", [0, 8])
def test_viterbi_matches_rust_host_decode(ctx_dim):
    rng = np.random.default_rng(42 + ctx_dim)
    # Build a vocabulary containing all 256 single bytes + multi-byte tokens.
    vocab = [bytes([b]) for b in range(256)] + [
        b"He", b"ll", b"lo", b"Hel", b"ello", b"Hello", b" world", b"world", b"or", b"ld",
        b"!", b"  ", b"the", b"th", b"he", b"in", b"ing", b"token", b"izer", b"tokenizer",
    ]
    total = len(vocab)
    max_len = max(len(t) for t in vocab)
    tb = np.zeros((total, max_len), dtype=np.uint8)
    tl = np.zeros(total, dtype=np.int32)
    for i, tok in enumerate(vocab):
        tb[i, : len(tok)] = list(tok)
        tl[i] = len(tok)

    scores = rng.normal(0.0, 2.0, size=(total,)).astype(np.float32)
    k1 = rng.normal(0.0, 0.5, size=(total, ctx_dim)).astype(np.float32) if ctx_dim > 0 else None
    k2 = rng.normal(0.0, 0.5, size=(total, ctx_dim)).astype(np.float32) if ctx_dim > 0 else None

    pt_tok = ReconstructedTokenizer(vocab=vocab, scores=scores, k1=k1, k2=k2, max_token_length=16)

    texts = [
        "Hello world!",
        "the tokenizer is tokenizing Hello world in the world!",
        "a",
        "Café 日本語 123",
    ]
    for text in texts:
        raw = text.encode("utf-8")
        arr = np.asarray([list(raw)], dtype=np.int32)
        lens = np.asarray([len(raw)], dtype=np.int32)
        ids_rust, mask_rust = host_tokenize_decode_unigram(
            text_bytes=arr,
            text_len=lens,
            token_scores=scores,
            token_bytes=tb,
            token_lengths=tl,
            total_tokens=total,
            max_block_size=max(len(raw), 1),
            vocab_size=total + 16,
            band_size=16,
            token_u=k1,
            token_vtok=k2,
        )
        expected = ids_rust[0, : int(mask_rust[0].sum())].tolist()
        got = pt_tok.encode(text)
        assert got == expected
        assert pt_tok.decode(got) == text

    # Sampled decode returns valid round-tripping segmentation.
    sampled_ids = pt_tok.encode("Hello world!", temperature=1.0, seed=123)
    assert pt_tok.decode(sampled_ids) == "Hello world!"


def test_reconstructed_tokenizer_save_load_roundtrip(tmp_path: Path):
    vocab = [bytes([b]) for b in range(256)] + [b"Hello", b" world", b"Hel", b"lo"]
    scores = np.linspace(-1.0, 2.0, len(vocab), dtype=np.float32)
    k1 = np.ones((len(vocab), 4), dtype=np.float32) * 0.25
    k2 = np.ones((len(vocab), 4), dtype=np.float32) * 0.5
    emb = np.arange(8, dtype=np.float32)
    tok = ReconstructedTokenizer(
        vocab=vocab, scores=scores, k1=k1, k2=k2, embedding=emb, normalizer_id=0, name="demo"
    )
    save_dir = tmp_path / "saved_tok"
    tok.save_pretrained(save_dir)
    loaded = ReconstructedTokenizer.from_pretrained(save_dir)
    assert loaded.vocab == tok.vocab
    assert loaded.name == "demo"
    np.testing.assert_allclose(loaded.k1, k1)
    np.testing.assert_allclose(loaded.k2, k2)
    assert loaded.encode("Hello world!") == tok.encode("Hello world!")
    assert loaded.decode(loaded.encode("Hello world!")) == "Hello world!"


def test_stock_normalizer_matches_normalized_bytes():
    tok = Tokenizer(models.WordPiece(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(
        lowercase=True, handle_chinese_chars=True, strip_accents=True, clean_text=True
    )
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    tok.add_tokens([
        AddedToken("<sep>", normalized=True, special=False),
        AddedToken("<pad>", normalized=False, special=True),
    ])
    full = json.loads(tok.to_str())
    entry = {
        "normalizer": json.dumps(full["normalizer"]),
        "pre_tokenizer": json.dumps(full["pre_tokenizer"]),
        "decoder": json.dumps(full["decoder"]),
        "added_tokens": json.dumps(full["added_tokens"]),
    }
    norm = INTNormalizer(entry)
    for text in ["Hello <sep> 中文 café <pad> world", "ABC 123!", ""]:
        assert norm._apply_stock(text) == norm.apply(text)


def test_automodel_from_pretrained_trust_remote_code(tmp_path: Path):
    _, hf_cfg = _tiny_configs()
    hf_cfg.auto_map = {
        "AutoConfig": "configuration_int.ImplicitNeuralTokenizerConfig",
        "AutoModel": "modeling_int.ImplicitNeuralTokenizerModel",
    }
    hf_cfg.architectures = ["ImplicitNeuralTokenizerModel"]
    model = ImplicitNeuralTokenizerModel(hf_cfg)

    export_dir = tmp_path / "tiny_int_hf"
    export_dir.mkdir()
    hf_cfg.save_pretrained(export_dir)
    save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, str(export_dir / "model.safetensors"))
    src = Path(__file__).resolve().parents[1] / "hf"
    shutil.copy2(src / "configuration_int.py", export_dir / "configuration_int.py")
    shutil.copy2(src / "modeling_int.py", export_dir / "modeling_int.py")

    loaded = AutoModel.from_pretrained(str(export_dir), trust_remote_code=True)
    assert loaded.tokenizer_names == [f"org/tok-{i}" for i in range(5)]
    assert loaded.embeddings.shape == (5, 8)

    e0 = loaded.to_embedding("org/tok-0")
    e1 = loaded.to_embedding(1)
    assert e0.shape == (8,)
    assert loaded.to_embedding(["org/tok-0", "org/tok-1"]).shape == (2, 8)

    # Strict separation: from_embedding rejects str/int and points to to_embedding.
    with pytest.raises(TypeError, match="to_embedding"):
        loaded.from_embedding("org/tok-0")
    with pytest.raises(TypeError, match="to_embedding"):
        loaded.from_embedding(0)

    e_mid = 0.5 * e0 + 0.5 * e1
    reconstructed = loaded.from_embedding(e_mid, max_depth=3, score_threshold=0.5, use_normalizer=False)
    ids = reconstructed.encode("Hello!")
    assert reconstructed.decode(ids) == "Hello!"
    assert reconstructed("Hello!") == {"input_ids": ids}
    assert reconstructed.k1 is not None and reconstructed.k2 is not None


def test_load_int_checkpoint_from_hf_dir(tmp_path: Path):
    import gzip

    from int.checkpoint import is_hf_int_checkpoint, load_int_checkpoint, load_int_config
    from int.normalization import load_normalizers_for_checkpoint

    _, hf_cfg = _tiny_configs()
    hf_cfg.normalizers_file = "normalizers.json.gz"
    model = ImplicitNeuralTokenizerModel(hf_cfg)

    export_dir = tmp_path / "tiny_int_hf_loader"
    export_dir.mkdir()
    hf_cfg.save_pretrained(export_dir)
    expected_state = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    save_file(
        {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in expected_state.items()},
        str(export_dir / "model.safetensors"),
    )

    entries = [
        {"normalizer_id": i, "normalizer": None, "pre_tokenizer": None, "decoder": None, "added_tokens": "[]"}
        for i in range(hf_cfg.num_normalizers)
    ]
    with gzip.open(export_dir / "normalizers.json.gz", "wt", encoding="utf-8") as f:
        json.dump(entries, f)

    assert is_hf_int_checkpoint(export_dir)
    assert is_hf_int_checkpoint("benjamin/int-1000")
    assert not is_hf_int_checkpoint("gs://some-bucket/ckpt")

    cfg_only = load_int_config(export_dir)
    assert cfg_only.vocab.hidden_size == hf_cfg.hidden_size
    assert cfg_only.vocab.num_layers == hf_cfg.num_layers
    assert cfg_only.tok_function.ctx_dim == hf_cfg.ctx_dim

    cfg, weights, step = load_int_checkpoint(export_dir)
    assert step == 0
    assert cfg.vocab.num_tokenizers == hf_cfg.num_tokenizers
    assert cfg.vocab.num_normalizers == hf_cfg.num_normalizers
    assert set(weights.keys()) == set(expected_state.keys())
    for k, expected in expected_state.items():
        np.testing.assert_allclose(weights[k], expected)

    loaded_norms = load_normalizers_for_checkpoint(export_dir)
    assert len(loaded_norms.by_normalizer_id) == hf_cfg.num_normalizers
    assert loaded_norms.by_normalizer_id[0]("Hello!") == b"Hello!"
