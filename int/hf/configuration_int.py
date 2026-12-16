"""Configuration for Implicit Neural Tokenizers (INTs)."""

from __future__ import annotations

from transformers import PretrainedConfig


class ImplicitNeuralTokenizerConfig(PretrainedConfig):
    """Configuration for an Implicit Neural Tokenizer (INT).

    An INT represents a continuous space of subword tokenizers parameterized by
    a ``tok_emb_size``-dimensional embedding vector ``e``. A shared causal GRU +
    SwiGLU + per-layer-embedding (PLE) trunk reconstructs both the vocabulary
    (via BFS over the byte prefix trie) and the Uni-context-gram tokenization
    function scores ``(s, k1, k2)``, while a linear head on ``e`` classifies
    the text normalizer.
    """

    model_type = "implicit_neural_tokenizer"

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 12,
        ffn_dim: int = 2048,
        mixer_state_size: int = 64,
        tok_emb_size: int = 64,
        maxlen: int = 128,
        boundary_conv_kernel: int = 128,
        ctx_dim: int = 8,
        logit_bias: float = 0.0,
        rms_norm_eps: float = 1e-8,
        num_tokenizers: int = 1000,
        num_normalizers: int = 105,
        tokenizer_names: list[str] | None = None,
        normalizers_file: str | None = "normalizers.json.gz",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.ffn_dim = int(ffn_dim)
        self.mixer_state_size = int(mixer_state_size)
        self.tok_emb_size = int(tok_emb_size)
        self.maxlen = int(maxlen)
        self.boundary_conv_kernel = int(boundary_conv_kernel)
        self.ctx_dim = int(ctx_dim)
        self.logit_bias = float(logit_bias)
        self.rms_norm_eps = float(rms_norm_eps)
        self.num_tokenizers = int(num_tokenizers)
        self.num_normalizers = int(num_normalizers)
        self.tokenizer_names = list(tokenizer_names) if tokenizer_names is not None else None
        self.normalizers_file = normalizers_file
