"""PyTorch HuggingFace implementation of Implicit Neural Tokenizers (INTs).

Self-contained modeling file compatible with ``AutoModel.from_pretrained(..., trust_remote_code=True)``.
Only requires standard ``torch``, ``numpy``, ``transformers``, and ``tokenizers``.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel

from .configuration_int import ImplicitNeuralTokenizerConfig

LARGE_NEGATIVE = -1e9
DEFAULT_MAX_WIDTH = 131_072
DEFAULT_MAX_VOCAB_SIZE = 262_144


# ---------------------------------------------------------------------------
# Normalizer support (matches bminixhofer/tokenizers normalized_bytes on stock tokenizers)
# ---------------------------------------------------------------------------

def _gpt2_char_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_CHAR_TO_BYTE = _gpt2_char_to_byte()

_ENVELOPE_FIELDS = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": None,
    "post_processor": None,
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": {}, "unk_token": "<unk>"},
}


def _apply_replace_spec(token: str, spec: dict[str, Any]) -> str:
    pattern = spec.get("pattern") or {}
    content = spec.get("content", "")
    if "String" in pattern:
        return token.replace(pattern["String"], content)
    if "Regex" in pattern:
        return re.sub(pattern["Regex"], content, token)
    return token


def _decode_single_token_to_bytes(token: str, decoder_spec: dict[str, Any] | None, decoder_obj=None) -> bytes:
    """Pure-Python equivalent of ``Decoder::decode_single_token_to_bytes``."""
    if decoder_spec is None:
        return token.encode("utf-8")

    dtype = decoder_spec.get("type")
    if dtype == "ByteLevel":
        out = bytearray()
        for ch in token:
            b = _CHAR_TO_BYTE.get(ch)
            if b is None:
                return token.encode("utf-8")
            out.append(b)
        return bytes(out)

    if dtype == "ByteFallback":
        if len(token) == 6 and token.startswith("<0x") and token.endswith(">"):
            try:
                return bytes([int(token[3:5], 16)])
            except ValueError:
                pass
        return token.encode("utf-8")

    if dtype == "WordPiece":
        prefix = decoder_spec.get("prefix", "##")
        if token.startswith(prefix):
            return token[len(prefix):].encode("utf-8")
        return b" " + token.encode("utf-8")

    if dtype == "Metaspace":
        repl = decoder_spec.get("replacement", "\u2581")
        return token.replace(repl, " ").encode("utf-8")

    if dtype == "Sequence":
        decoders = decoder_spec.get("decoders") or []
        has_bf = any(d.get("type") == "ByteFallback" for d in decoders)
        if has_bf:
            cur = token
            bf_idx = -1
            for idx, d in enumerate(decoders):
                t = d.get("type")
                if t == "Replace":
                    cur = _apply_replace_spec(cur, d)
                elif t == "ByteFallback":
                    bf_idx = idx
                    break
            if len(cur) == 6 and cur.startswith("<0x") and cur.endswith(">"):
                try:
                    return bytes([int(cur[3:5], 16)])
                except ValueError:
                    pass
            for d in decoders[bf_idx + 1:]:
                t = d.get("type")
                if t == "Metaspace":
                    repl = d.get("replacement", "\u2581")
                    cur = cur.replace(repl, " ")
                elif t == "Replace":
                    cur = _apply_replace_spec(cur, d)
            return cur.encode("utf-8")

    if decoder_obj is not None:
        return decoder_obj.decode([token]).encode("utf-8")
    return token.encode("utf-8")


class _CharTrieMatcher:
    """Leftmost-longest matcher for HuggingFace added tokens."""

    def __init__(self, tokens: list[dict[str, Any]]):
        self.children: list[dict[str, int]] = [{}]
        self.payload: list[dict[str, Any] | None] = [None]
        for tok in tokens:
            content = tok.get("content", "")
            if not content:
                continue
            node = 0
            for ch in content:
                nxt = self.children[node].get(ch)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][ch] = nxt
                    self.children.append({})
                    self.payload.append(None)
                node = nxt
            if self.payload[node] is None:
                self.payload[node] = tok

    @staticmethod
    def _is_word_char(ch: str) -> bool:
        return ch.isalnum() or ch == "_"

    def split(self, text: str) -> list[tuple[str, dict[str, Any] | None]]:
        if len(self.children) == 1 or not text:
            return [(text, None)] if text else []
        n = len(text)
        out: list[tuple[str, dict[str, Any] | None]] = []
        plain_start = 0
        i = 0
        children = self.children
        payload = self.payload
        while i < n:
            node = 0
            best_end = -1
            best_tok = None
            j = i
            while j < n:
                nxt = children[node].get(text[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                tok = payload[node]
                if tok is not None:
                    if tok.get("single_word"):
                        if i > 0 and self._is_word_char(text[i - 1]):
                            continue
                        if j < n and self._is_word_char(text[j]):
                            continue
                    best_end = j
                    best_tok = tok
            if best_tok is not None:
                start = i
                end = best_end
                if best_tok.get("lstrip"):
                    while start > plain_start and text[start - 1].isspace():
                        start -= 1
                if best_tok.get("rstrip"):
                    while end < n and text[end].isspace():
                        end += 1
                if start > plain_start:
                    out.append((text[plain_start:start], None))
                out.append((text[start:end], best_tok))
                plain_start = end
                i = end
            else:
                i += 1
        if plain_start < n:
            out.append((text[plain_start:], None))
        return out


class INTNormalizer:
    """Text-to-bytes normalizer corresponding to one normalizer head class.

    Uses ``tokenizers.Tokenizer.normalized_bytes`` if the patched fork is
    installed, otherwise runs an exact pure-Python + stock ``tokenizers``
    implementation so no custom build is needed.
    """

    def __init__(self, entry: dict[str, Any]):
        from tokenizers import Tokenizer

        self.entry = entry
        norm_json = entry.get("normalizer") or entry.get("normalizer_json")
        pre_json = entry.get("pre_tokenizer") or entry.get("pre_tokenizer_json")
        dec_json = entry.get("decoder") or entry.get("decoder_json")
        added_json = entry.get("added_tokens") or entry.get("added_tokens_json")

        self._norm_spec = json.loads(norm_json) if isinstance(norm_json, str) else norm_json
        self._pre_spec = json.loads(pre_json) if isinstance(pre_json, str) else pre_json
        self._dec_spec = json.loads(dec_json) if isinstance(dec_json, str) else dec_json
        added_raw = json.loads(added_json) if isinstance(added_json, str) else (added_json or [])

        added_tokens = []
        for idx, tok in enumerate(added_raw):
            t = dict(tok)
            t.setdefault("id", idx)
            for flag in ("special", "single_word", "lstrip", "rstrip"):
                t.setdefault(flag, False)
            t.setdefault("normalized", True)
            added_tokens.append(t)

        fields = dict(_ENVELOPE_FIELDS)
        fields["normalizer"] = self._norm_spec
        fields["pre_tokenizer"] = self._pre_spec
        fields["decoder"] = self._dec_spec
        fields["added_tokens"] = added_tokens

        self._tokenizer = Tokenizer.from_str(json.dumps(fields))
        self._has_fast_normalized_bytes = hasattr(self._tokenizer, "normalized_bytes")

        self._unnorm_matcher: _CharTrieMatcher | None = None
        self._norm_matcher: _CharTrieMatcher | None = None
        self._stock_matchers_ready = False

    def _ensure_stock_matchers(self) -> None:
        if self._stock_matchers_ready:
            return
        self._stock_matchers_ready = True
        added_json = self.entry.get("added_tokens") or self.entry.get("added_tokens_json")
        added_raw = json.loads(added_json) if isinstance(added_json, str) else (added_json or [])
        if not added_raw:
            return
        normalizer = self._tokenizer.normalizer
        unnorm = []
        normed = []
        for tok in added_raw:
            t = dict(tok)
            if not t.get("normalized", True):
                unnorm.append(t)
            else:
                content = t.get("content", "")
                if normalizer is not None and content:
                    content = normalizer.normalize_str(content)
                if content:
                    t["content"] = content
                    normed.append(t)
        if unnorm:
            self._unnorm_matcher = _CharTrieMatcher(unnorm)
        if normed:
            self._norm_matcher = _CharTrieMatcher(normed)

    def apply(self, text: str) -> bytes:
        if self._has_fast_normalized_bytes:
            return self._tokenizer.normalized_bytes(text)
        return self._apply_stock(text)

    def _apply_stock(self, text: str) -> bytes:
        if not text:
            return b""
        self._ensure_stock_matchers()
        normalizer = self._tokenizer.normalizer
        pre_tokenizer = self._tokenizer.pre_tokenizer
        decoder = self._tokenizer.decoder

        # 1. Split on normalized=False added tokens before normalization.
        if self._unnorm_matcher is not None:
            stage1 = self._unnorm_matcher.split(text)
        else:
            stage1 = [(text, None)]

        # 2. Normalize remaining spans and split on normalized=True added tokens.
        stage2: list[tuple[str, dict[str, Any] | None]] = []
        for seg, tok in stage1:
            if tok is not None:
                stage2.append((seg, tok))
                continue
            normed_seg = normalizer.normalize_str(seg) if normalizer is not None else seg
            if not normed_seg:
                continue
            if self._norm_matcher is not None:
                stage2.extend(self._norm_matcher.split(normed_seg))
            else:
                stage2.append((normed_seg, None))

        # Check if pre_tokenizer is Metaspace with prepend_scheme="first" (only prepends on split 0).
        ms_first_repl: str | None = None
        if isinstance(self._pre_spec, dict) and self._pre_spec.get("type") == "Metaspace":
            if self._pre_spec.get("prepend_scheme") == "first":
                ms_first_repl = self._pre_spec.get("replacement", "\u2581")

        # 3. Pre-tokenize non-added spans and decode every piece to bytes.
        out = bytearray()
        for seg_idx, (seg, tok) in enumerate(stage2):
            if tok is not None:
                out.extend(_decode_single_token_to_bytes(tok["content"], self._dec_spec, decoder))
                continue
            if pre_tokenizer is not None:
                pieces = [p for p, _ in pre_tokenizer.pre_tokenize_str(seg)]
                if (
                    ms_first_repl is not None
                    and seg_idx > 0
                    and pieces
                    and not seg.startswith(" ")
                    and not seg.startswith(ms_first_repl)
                    and pieces[0].startswith(ms_first_repl)
                ):
                    pieces[0] = pieces[0][len(ms_first_repl):]
            else:
                pieces = [seg]
            for piece in pieces:
                out.extend(_decode_single_token_to_bytes(piece, self._dec_spec, decoder))
        return bytes(out)

    def __call__(self, text: str) -> bytes:
        return self.apply(text)


# ---------------------------------------------------------------------------
# Reconstructed static subword tokenizer (pure CPU Uni-context-gram Viterbi)
# ---------------------------------------------------------------------------

class ReconstructedTokenizer:
    """A static subword tokenizer ``(V, T)`` materialized from an INT embedding.

    Once reconstructed from an INT via ``model.from_embedding(e)``, tokenizing
    text requires no neural network calls, only trie lookup and Viterbi decoding
    over the cached Uni-context-gram parameters ``(scores, k1, k2)``.
    """

    def __init__(
        self,
        vocab: list[bytes],
        scores: np.ndarray,
        k1: np.ndarray | None = None,
        k2: np.ndarray | None = None,
        normalizer: Callable[[str], bytes] | None = None,
        normalizer_id: int | None = None,
        embedding: np.ndarray | None = None,
        max_token_length: int = 128,
        name: str | None = None,
    ):
        self.vocab: list[bytes] = list(vocab)
        self.scores: np.ndarray = np.ascontiguousarray(scores, dtype=np.float32)
        self.k1: np.ndarray | None = np.ascontiguousarray(k1, dtype=np.float32) if k1 is not None else None
        self.k2: np.ndarray | None = np.ascontiguousarray(k2, dtype=np.float32) if k2 is not None else None
        self.normalizer = normalizer
        self.normalizer_id = normalizer_id
        self.embedding: np.ndarray | None = (
            np.ascontiguousarray(embedding, dtype=np.float32) if embedding is not None else None
        )
        self.max_token_length = int(max_token_length)
        self.name = name

        if len(self.vocab) != len(self.scores):
            raise ValueError(f"vocab length {len(self.vocab)} != scores length {len(self.scores)}")
        if (self.k1 is None) != (self.k2 is None):
            raise ValueError("k1 and k2 must either both be provided or both be None")
        if self.k1 is not None and (self.k1.shape[0] != len(self.vocab) or self.k2.shape != self.k1.shape):
            raise ValueError(f"k1/k2 shape mismatch: k1={self.k1.shape}, k2={self.k2.shape}")

        self._bytes_to_id: dict[bytes, int] = {}
        self._trie_children: list[dict[int, int]] = [{}]
        self._trie_tid: list[int] = [-1]
        self._build_trie()

    def _build_trie(self) -> None:
        children = self._trie_children
        tids = self._trie_tid
        b2i = self._bytes_to_id
        max_len = self.max_token_length
        for tid, tok in enumerate(self.vocab):
            if tok not in b2i:
                b2i[tok] = tid
            if len(tok) > max_len or len(tok) == 0:
                continue
            node = 0
            for b in tok:
                nxt = children[node].get(b)
                if nxt is None:
                    nxt = len(children)
                    children[node][b] = nxt
                    children.append({})
                    tids.append(-1)
                node = nxt
            # Keep smallest token id on duplicate surfaces.
            if tids[node] == -1:
                tids[node] = tid

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def ctx_dim(self) -> int:
        return int(self.k1.shape[1]) if self.k1 is not None else 0

    def __len__(self) -> int:
        return len(self.vocab)

    def __repr__(self) -> str:
        name_part = f"name={self.name!r}, " if self.name else ""
        return (
            f"ReconstructedTokenizer({name_part}vocab_size={self.vocab_size}, "
            f"ctx_dim={self.ctx_dim}, normalizer_id={self.normalizer_id})"
        )

    def get_vocab(self) -> dict[bytes, int]:
        return dict(self._bytes_to_id)

    def id_to_bytes(self, token_id: int) -> bytes:
        return self.vocab[token_id]

    def bytes_to_id(self, token: bytes) -> int:
        return self._bytes_to_id[token]

    def normalize(self, text: str) -> bytes:
        if self.normalizer is not None:
            return self.normalizer(text)
        return text.encode("utf-8")

    def _decode_bytes_to_ids(
        self,
        data: bytes,
        *,
        temperature: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        n = len(data)
        if n == 0:
            return []

        children = self._trie_children
        tids = self._trie_tid
        max_len = self.max_token_length
        scores = self.scores
        k1 = self.k1
        k2 = self.k2
        has_ctx = k1 is not None and k2 is not None and k1.shape[1] > 0

        # Collect all matching edges grouped by end boundary `end in [1..n]`.
        # Iterating `start` from `n-1` down to `0` ensures edges at each `end`
        # are stored in ascending token length (`end - start`), matching
        # int/host_decode.py tie-breaking and making the last entry the longest.
        edges_by_end: list[list[tuple[int, int]]] = [[] for _ in range(n + 1)]
        for start in range(n - 1, -1, -1):
            node = 0
            limit = start + max_len
            if limit > n:
                limit = n
            for pos in range(start, limit):
                nxt = children[node].get(data[pos])
                if nxt is None:
                    break
                node = nxt
                tid = tids[node]
                if tid != -1:
                    edges_by_end[pos + 1].append((start, tid))

        # Aggregate context C[end] = k2 of the longest token ending at `end` (C[0] = 0).
        if has_ctx:
            ctx_dim = k2.shape[1]
            ctx = np.zeros((n + 1, ctx_dim), dtype=np.float32)
            for end in range(1, n + 1):
                edges = edges_by_end[end]
                if edges:
                    # Last entry has largest length because `start` descended.
                    longest_tid = edges[-1][1]
                    ctx[end] = k2[longest_tid]

        if temperature > 0.0:
            if rng is None:
                rng = np.random.default_rng()
            inv_temp = np.float32(1.0 / temperature)
            log_alpha = np.full(n + 1, LARGE_NEGATIVE, dtype=np.float32)
            log_alpha[0] = 0.0
            edge_psi: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * (n + 1)
            for end in range(1, n + 1):
                edges = edges_by_end[end]
                if not edges:
                    continue
                starts = np.fromiter((s for s, _ in edges), dtype=np.int64, count=len(edges))
                etids = np.fromiter((t for _, t in edges), dtype=np.int64, count=len(edges))
                psi = scores[etids].copy()
                if has_ctx:
                    psi += np.einsum("ed,ed->e", k1[etids], ctx[starts], dtype=np.float32)
                psi = psi * inv_temp
                edge_psi[end] = psi
                cand = psi + log_alpha[starts]
                m = float(cand.max())
                log_alpha[end] = np.float32(m + math.log(float(np.exp(cand - m).sum())))

            ids_rev: list[int] = []
            cur = n
            while cur > 0:
                edges = edges_by_end[cur]
                if not edges:
                    raise RuntimeError(f"No vocabulary token covers byte offset {cur - 1}")
                starts = np.fromiter((s for s, _ in edges), dtype=np.int64, count=len(edges))
                log_w = edge_psi[cur] + log_alpha[starts] - log_alpha[cur]
                gumbel = rng.gumbel(size=len(edges)).astype(np.float32)
                choice = int(np.argmax(log_w + gumbel))
                prev, tid = edges[choice]
                ids_rev.append(tid)
                cur = prev
            ids_rev.reverse()
            return ids_rev

        # Exact Viterbi MAP decoding.
        dp = np.full(n + 1, LARGE_NEGATIVE, dtype=np.float32)
        dp[0] = 0.0
        back_prev = np.zeros(n + 1, dtype=np.int32)
        back_tid = np.full(n + 1, -1, dtype=np.int32)

        if has_ctx:
            for end in range(1, n + 1):
                edges = edges_by_end[end]
                if not edges:
                    continue
                if len(edges) == 1:
                    s, tid = edges[0]
                    psi = float(scores[tid]) + float(np.dot(k1[tid], ctx[s]))
                    dp[end] = np.float32(float(dp[s]) + psi)
                    back_prev[end] = s
                    back_tid[end] = tid
                else:
                    starts = np.fromiter((s for s, _ in edges), dtype=np.int64, count=len(edges))
                    etids = np.fromiter((t for _, t in edges), dtype=np.int64, count=len(edges))
                    psi = scores[etids] + np.einsum("ed,ed->e", k1[etids], ctx[starts], dtype=np.float32)
                    cand = dp[starts] + psi
                    best_idx = int(np.argmax(cand))
                    dp[end] = cand[best_idx]
                    back_prev[end] = starts[best_idx]
                    back_tid[end] = etids[best_idx]
        else:
            for end in range(1, n + 1):
                edges = edges_by_end[end]
                if not edges:
                    continue
                best_val = LARGE_NEGATIVE
                best_s = 0
                best_t = -1
                for s, tid in edges:
                    val = float(dp[s]) + float(scores[tid])
                    if val > best_val:
                        best_val = val
                        best_s = s
                        best_t = tid
                dp[end] = np.float32(best_val)
                back_prev[end] = best_s
                back_tid[end] = best_t

        ids_rev = []
        cur = n
        while cur > 0:
            tid = int(back_tid[cur])
            if tid < 0:
                raise RuntimeError(f"No vocabulary token covers byte offset {cur - 1}")
            ids_rev.append(tid)
            cur = int(back_prev[cur])
        ids_rev.reverse()
        return ids_rev

    def encode(
        self,
        text: str | bytes,
        *,
        normalize: bool = True,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[int]:
        """Encode a string (or pre-normalized bytes) into token IDs."""
        if isinstance(text, bytes):
            data = text
        else:
            data = self.normalize(text) if normalize else text.encode("utf-8")
        rng = np.random.default_rng(seed) if temperature > 0.0 else None
        return self._decode_bytes_to_ids(data, temperature=temperature, rng=rng)

    def encode_batch(
        self,
        texts: Sequence[str | bytes],
        *,
        normalize: bool = True,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[list[int]]:
        rng = np.random.default_rng(seed) if temperature > 0.0 else None
        out = []
        for text in texts:
            data = text if isinstance(text, bytes) else (self.normalize(text) if normalize else text.encode("utf-8"))
            out.append(self._decode_bytes_to_ids(data, temperature=temperature, rng=rng))
        return out

    def tokenize(
        self,
        text: str | bytes,
        *,
        normalize: bool = True,
        as_str: bool = False,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[bytes] | list[str]:
        """Split text into token byte strings (or UTF-8 decoded strings if ``as_str=True``)."""
        ids = self.encode(text, normalize=normalize, temperature=temperature, seed=seed)
        toks = [self.vocab[i] for i in ids]
        if as_str:
            return [t.decode("utf-8", errors="replace") for t in toks]
        return toks

    def tokenize_batch(
        self,
        texts: Sequence[str | bytes],
        *,
        normalize: bool = True,
        as_str: bool = False,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[list[bytes]] | list[list[str]]:
        batch_ids = self.encode_batch(texts, normalize=normalize, temperature=temperature, seed=seed)
        if as_str:
            return [[self.vocab[i].decode("utf-8", errors="replace") for i in ids] for ids in batch_ids]
        return [[self.vocab[i] for i in ids] for ids in batch_ids]

    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        return b"".join(self.vocab[int(i)] for i in ids)

    def decode(self, ids: Sequence[int], errors: str = "replace") -> str:
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    def __call__(
        self,
        text: str | Sequence[str],
        *,
        normalize: bool = True,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if isinstance(text, (str, bytes)):
            return {"input_ids": self.encode(text, normalize=normalize, temperature=temperature, seed=seed)}
        return {"input_ids": self.encode_batch(text, normalize=normalize, temperature=temperature, seed=seed)}

    def save_pretrained(self, save_directory: str | os.PathLike) -> None:
        """Save this materialized tokenizer to disk for neural-network-free reuse."""
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        blob = np.frombuffer(b"".join(self.vocab), dtype=np.uint8)
        lengths = np.asarray([len(t) for t in self.vocab], dtype=np.int32)
        arrays: dict[str, np.ndarray] = {
            "vocab_blob": blob,
            "vocab_lengths": lengths,
            "scores": self.scores,
        }
        if self.k1 is not None and self.k2 is not None:
            arrays["k1"] = self.k1
            arrays["k2"] = self.k2
        if self.embedding is not None:
            arrays["embedding"] = self.embedding
        np.savez_compressed(path / "tokenizer_arrays.npz", **arrays)

        meta: dict[str, Any] = {
            "name": self.name,
            "vocab_size": self.vocab_size,
            "ctx_dim": self.ctx_dim,
            "max_token_length": self.max_token_length,
            "normalizer_id": self.normalizer_id,
            "normalizer_entry": self.normalizer.entry if isinstance(self.normalizer, INTNormalizer) else None,
        }
        (path / "tokenizer_metadata.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def from_pretrained(cls, save_directory: str | os.PathLike) -> "ReconstructedTokenizer":
        path = Path(save_directory)
        meta = json.loads((path / "tokenizer_metadata.json").read_text())
        with np.load(path / "tokenizer_arrays.npz") as z:
            blob = z["vocab_blob"].tobytes()
            lengths = z["vocab_lengths"].tolist()
            vocab: list[bytes] = []
            pos = 0
            for ln in lengths:
                vocab.append(blob[pos:pos + ln])
                pos += ln
            scores = z["scores"].copy()
            k1 = z["k1"].copy() if "k1" in z else None
            k2 = z["k2"].copy() if "k2" in z else None
            embedding = z["embedding"].copy() if "embedding" in z else None
        norm_entry = meta.get("normalizer_entry")
        normalizer = INTNormalizer(norm_entry) if norm_entry is not None else None
        return cls(
            vocab=vocab,
            scores=scores,
            k1=k1,
            k2=k2,
            normalizer=normalizer,
            normalizer_id=meta.get("normalizer_id"),
            embedding=embedding,
            max_token_length=meta.get("max_token_length", 128),
            name=meta.get("name"),
        )


# ---------------------------------------------------------------------------
# Neural architecture (1:1 parameter match with int/model.py)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with zero-initialized (1 + w) scale."""

    def __init__(self, hidden_size: int, eps: float = 1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.float()
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf / rms).to(in_dtype) * (1.0 + self.weight)


class GRUMixer(nn.Module):
    """Causal GRU with fused r/z/n gates in projected state space of width ``mixer_state_size``."""

    def __init__(self, config: ImplicitNeuralTokenizerConfig):
        super().__init__()
        H = config.hidden_size
        D = config.mixer_state_size if config.mixer_state_size != -1 else H
        self.hidden_size = H
        self.state_size = D
        self.i_proj = nn.Linear(H, 3 * D, bias=False)
        self.h_proj = nn.Linear(D, 3 * D, bias=False)
        self.o_proj = nn.Linear(D, H, bias=False)

    def step(self, x_step: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step GRU update for BFS decoding. ``x_step: [N, H]``, ``h: [N, D]``."""
        ir, iz, in_ = self.i_proj(x_step).chunk(3, dim=-1)
        hr, hz, hn = self.h_proj(h).chunk(3, dim=-1)
        r_gate = torch.sigmoid(ir + hr)
        z_gate = torch.sigmoid(iz + hz)
        n_new = torch.tanh(in_ + r_gate * hn)
        h_new = (1.0 - z_gate) * n_new + z_gate * h
        return self.o_proj(h_new), h_new

    def forward(
        self,
        x: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
        past_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``x: [B, C, S, H]``. Returns ``(out, new_state)``."""
        B, C, S, H = x.shape
        D = self.state_size
        N = B * C
        h = past_state.reshape(N, D) if past_state is not None else x.new_zeros(N, D)

        if S == 1 and segment_ids is None:
            out_step, h_new = self.step(x.reshape(N, H), h)
            return out_step.reshape(B, C, 1, H), (h_new.reshape(B, C, D) if past_state is not None else None)

        i_all = self.i_proj(x.reshape(N, S, H))  # [N, S, 3D]
        reset = None
        if segment_ids is not None:
            seg_flat = segment_ids.reshape(N, S)
            reset = torch.zeros((N, S), dtype=x.dtype, device=x.device)
            reset[:, 1:] = (seg_flat[:, 1:] != seg_flat[:, :-1]).to(x.dtype)

        outs = []
        for t in range(S):
            if reset is not None:
                h = h * (1.0 - reset[:, t : t + 1])
            ir, iz, in_ = i_all[:, t, :].chunk(3, dim=-1)
            hr, hz, hn = self.h_proj(h).chunk(3, dim=-1)
            r_gate = torch.sigmoid(ir + hr)
            z_gate = torch.sigmoid(iz + hz)
            n_new = torch.tanh(in_ + r_gate * hn)
            h = (1.0 - z_gate) * n_new + z_gate * h
            outs.append(h)

        out = self.o_proj(torch.stack(outs, dim=1).reshape(B, C, S, D))
        return out, (h.reshape(B, C, D) if past_state is not None else None)


class MLP(nn.Module):
    """SwiGLU MLP followed by the per-layer-embedding (PLE) gating block."""

    def __init__(self, hidden_size: int, ffn_dim: int, eps: float = 1e-8):
        super().__init__()
        self.w_gate = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.w_up = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, hidden_size, bias=False)
        self.ple_emb_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.ple_gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.ple_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.ple_in_norm = RMSNorm(hidden_size, eps=eps)
        self.ple_emb_norm = RMSNorm(hidden_size, eps=eps)

    def forward(self, normed: torch.Tensor, per_layer_embeds: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        mlp_out = self.w_down(F.silu(self.w_gate(normed)) * self.w_up(normed))
        ple_gate = self.ple_gate_proj(self.ple_in_norm(residual + mlp_out))
        ple_up = self.ple_emb_proj(self.ple_emb_norm(per_layer_embeds))
        return mlp_out + self.ple_proj(ple_up * F.silu(ple_gate))


class INTLayer(nn.Module):
    """Pre-norm gated GRU mixer layer followed by SwiGLU MLP + PLE."""

    def __init__(self, config: ImplicitNeuralTokenizerConfig):
        super().__init__()
        H = config.hidden_size
        self.mixer_norm = RMSNorm(H, eps=config.rms_norm_eps)
        self.mixer = GRUMixer(config)
        self.linear_y = nn.Linear(H, H, bias=False)
        self.linear_out = nn.Linear(H, H, bias=False)
        self.mlp_norm = RMSNorm(H, eps=config.rms_norm_eps)
        self.mlp = MLP(H, config.ffn_dim, eps=config.rms_norm_eps)

    def step(
        self,
        x: torch.Tensor,
        per_layer_embeds: torch.Tensor,
        mixer_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step forward for BFS decoding. ``x: [N, H]``, ``mixer_state: [N, D]``."""
        normed = self.mixer_norm(x)
        y_branch = F.silu(self.linear_y(normed))
        mixer_out, new_state = self.mixer.step(normed, mixer_state)
        x = x + self.linear_out(mixer_out * y_branch)
        x = x + self.mlp(self.mlp_norm(x), per_layer_embeds, residual=x)
        return x, new_state

    def forward(
        self,
        x: torch.Tensor,
        per_layer_embeds: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
        mixer_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normed = self.mixer_norm(x)
        y_branch = F.silu(self.linear_y(normed))
        mixer_out, new_state = self.mixer(normed, segment_ids=segment_ids, past_state=mixer_state)
        x = x + self.linear_out(mixer_out * y_branch)
        x = x + self.mlp(self.mlp_norm(x), per_layer_embeds, residual=x)
        return x, new_state


class VocabINT(nn.Module):
    """Shared byte-level causal trunk predicting trie edges, is-token flags, and normalizers."""

    def __init__(self, config: ImplicitNeuralTokenizerConfig):
        super().__init__()
        self.config = config
        tok_emb_size = config.tok_emb_size if config.tok_emb_size != -1 else config.hidden_size
        self.embedding = nn.Embedding(256, config.hidden_size)
        self.tokenizer_embedding = nn.Embedding(config.num_tokenizers, tok_emb_size)
        self.tokenizer_in_proj = nn.Linear(tok_emb_size, config.hidden_size, bias=False)
        self.position_embedding = nn.Embedding(config.maxlen, config.hidden_size)
        self.layers = nn.ModuleList([INTLayer(config) for _ in range(config.num_layers)])
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.edge_head = nn.Linear(config.hidden_size, 256, bias=False)
        self.is_token_head = nn.Linear(config.hidden_size, 1, bias=False)
        if config.num_normalizers > 0:
            self.normalizer_head = nn.Linear(config.hidden_size, config.num_normalizers, bias=False)
        else:
            self.normalizer_head = None

    def step_bfs(
        self,
        byte_ids: torch.Tensor,
        pos_tok_embed: torch.Tensor,
        states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single BFS depth step for a mini-batch of ``N`` frontier nodes.

        Args:
            byte_ids: ``[N]`` int64 byte values in ``0..255``.
            pos_tok_embed: ``[1, H]`` precomputed ``position_embedding(depth) + tokenizer_in_proj(e)``.
            states: ``[N, num_layers, state_size]`` GRU hidden states.

        Returns:
            ``(edge_logits [N, 256], is_token_logits [N], trunk_hidden [N, H], new_states [N, L, D])``.
        """
        x = self.embedding(byte_ids) + pos_tok_embed
        per_layer_embeds = x
        new_states = []
        for i, layer in enumerate(self.layers):
            x, s = layer.step(x, per_layer_embeds, states[:, i, :])
            new_states.append(s)
        trunk_hidden = x
        normed = self.final_norm(x)
        edge_logits = self.config.logit_bias + self.edge_head(normed)
        is_token_logits = self.config.logit_bias + self.is_token_head(normed).squeeze(-1)
        return edge_logits, is_token_logits, trunk_hidden, torch.stack(new_states, dim=1)

    def forward(
        self,
        byte_ids: torch.Tensor,
        tokenizer_ids: torch.Tensor | None = None,
        tokenizer_embed: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_states: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if (tokenizer_ids is None) == (tokenizer_embed is None):
            raise ValueError("Provide exactly one of `tokenizer_ids` or `tokenizer_embed`.")
        squeeze_c = False
        if byte_ids.ndim == 2:
            byte_ids = byte_ids.unsqueeze(1)
            if segment_ids is not None and segment_ids.ndim == 2:
                segment_ids = segment_ids.unsqueeze(1)
            if position_ids is not None and position_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(1)
            squeeze_c = True

        byte_embeds = self.embedding(byte_ids)
        if position_ids is None:
            position_ids = torch.arange(byte_ids.shape[-1], device=byte_ids.device)
        pos_embeds = self.position_embedding(position_ids)
        if tokenizer_embed is not None:
            raw_tok = tokenizer_embed
            if raw_tok.ndim == 1:
                raw_tok = raw_tok.unsqueeze(0)
            raw_tok = raw_tok[:, None, None, :]
        else:
            raw_tok = self.tokenizer_embedding(tokenizer_ids)[:, None, None, :]
        tokenizer_embeds = self.tokenizer_in_proj(raw_tok)

        x = byte_embeds + pos_embeds + tokenizer_embeds
        per_layer_embeds = x

        new_states = [] if past_states is not None else None
        for i, layer in enumerate(self.layers):
            layer_state = past_states[:, :, i, :] if past_states is not None else None
            x, state = layer(x, per_layer_embeds, segment_ids=segment_ids, mixer_state=layer_state)
            if new_states is not None:
                new_states.append(state)

        trunk_hidden = x
        normed = self.final_norm(x)
        edge_logits = self.config.logit_bias + self.edge_head(normed)
        is_token_logits = self.config.logit_bias + self.is_token_head(normed).squeeze(-1)

        if squeeze_c:
            edge_logits = edge_logits.squeeze(1)
            is_token_logits = is_token_logits.squeeze(1)
            trunk_hidden = trunk_hidden.squeeze(1)
            normed = normed.squeeze(1)

        out: dict[str, torch.Tensor] = {
            "edge_logits": edge_logits,
            "is_token_logits": is_token_logits,
            "trunk_hidden_state": trunk_hidden,
            "last_hidden_state": normed,
        }
        if new_states is not None:
            out["past_states"] = torch.stack(new_states, dim=2)
        return out


@dataclass
class VocabReconstructionOutput:
    """Output of ``model.reconstruct_vocab(embedding)``: reconstructed vocabulary and Uni-context-gram scores."""

    vocab: list[bytes]
    scores: np.ndarray
    k1: np.ndarray | None
    k2: np.ndarray | None
    normalizer_id: int | None
    embedding: np.ndarray


class ImplicitNeuralTokenizerModel(PreTrainedModel):
    """Implicit Neural Tokenizer (INT) HuggingFace model.

    Example::

        from transformers import AutoModel

        model = AutoModel.from_pretrained("benjamin/int-1000", trust_remote_code=True)
        e_gpt2 = model.to_embedding("openai-community/gpt2")
        tok = model.from_embedding(e_gpt2)
        ids = tok.encode("Hello, world!")
        tokens = tok.tokenize("Hello, world!")
        text = tok.decode(ids)

        # Interpolate directly in PyTorch or NumPy:
        e_xlmr = model.to_embedding("BAAI/bge-m3")
        tok_mid = model.from_embedding(0.5 * e_gpt2 + 0.5 * e_xlmr)
    """

    config_class = ImplicitNeuralTokenizerConfig
    base_model_prefix = "vocab_int"
    supports_gradient_checkpointing = False

    def __init__(self, config: ImplicitNeuralTokenizerConfig):
        super().__init__(config)
        self.vocab_int = VocabINT(config)
        head_out = 1 + 2 * max(0, config.ctx_dim)
        self.score_head = nn.Linear(config.hidden_size, head_out, bias=False)

        self._name_to_id: dict[str, int] = (
            {name: idx for idx, name in enumerate(config.tokenizer_names)}
            if config.tokenizer_names
            else {}
        )
        self._normalizer_entries: list[dict[str, Any]] | None = None
        self._normalizer_cache: dict[int, INTNormalizer] = {}

        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.zeros_(module.weight)

    @property
    def tokenizer_names(self) -> list[str]:
        """Ordered list of reference tokenizer names (indices ``0..num_tokenizers-1``)."""
        return list(self.config.tokenizer_names or [])

    @property
    def embeddings(self) -> torch.Tensor:
        """Full reference tokenizer embedding matrix of shape ``[num_tokenizers, tok_emb_size]``."""
        return self.vocab_int.tokenizer_embedding.weight.detach()

    def _resolve_tokenizer_id(self, tokenizer: str | int) -> int:
        if isinstance(tokenizer, str):
            if tokenizer not in self._name_to_id:
                matches = [n for n in self._name_to_id if tokenizer.lower() in n.lower()][:5]
                hint = f" Did you mean one of: {matches}?" if matches else ""
                raise KeyError(
                    f"Unknown reference tokenizer {tokenizer!r} (this model has "
                    f"{self.config.num_tokenizers} reference tokenizers; inspect `model.tokenizer_names`).{hint}"
                )
            return self._name_to_id[tokenizer]
        if isinstance(tokenizer, (int, np.integer)) and not isinstance(tokenizer, bool):
            tid = int(tokenizer)
            if not (0 <= tid < self.config.num_tokenizers):
                raise IndexError(f"tokenizer_id {tid} out of range [0, {self.config.num_tokenizers})")
            return tid
        raise TypeError(f"to_embedding expects a tokenizer name (str), row index (int), or sequence thereof; got {type(tokenizer).__name__}")

    def to_embedding(self, tokenizer: str | int | Sequence[str | int]) -> torch.Tensor:
        """Look up the learned embedding vector(s) for one or more reference tokenizers.

        Returns a ``[tok_emb_size]`` tensor for a single ``str`` or ``int``, or
        ``[N, tok_emb_size]`` for a sequence of names/indices.
        """
        if isinstance(tokenizer, (str, int, np.integer)):
            tid = self._resolve_tokenizer_id(tokenizer)
            return self.vocab_int.tokenizer_embedding.weight[tid].detach()
        if isinstance(tokenizer, Sequence):
            tids = [self._resolve_tokenizer_id(t) for t in tokenizer]
            idx = torch.tensor(tids, dtype=torch.long, device=self.vocab_int.tokenizer_embedding.weight.device)
            return self.vocab_int.tokenizer_embedding.weight[idx].detach()
        raise TypeError(f"to_embedding expects a tokenizer name (str), row index (int), or sequence thereof; got {type(tokenizer).__name__}")

    def _as_embedding(self, embedding: torch.Tensor | np.ndarray) -> torch.Tensor:
        if isinstance(embedding, (str, int, np.integer, bool)):
            raise TypeError(
                f"Expected a 1D embedding vector (torch.Tensor or np.ndarray), got {type(embedding).__name__!r}. "
                "Call `model.to_embedding(...)` first to look up a reference tokenizer."
            )
        device = self.vocab_int.tokenizer_embedding.weight.device
        dtype = self.vocab_int.tokenizer_embedding.weight.dtype
        expected_dim = self.vocab_int.tokenizer_embedding.embedding_dim
        emb = torch.as_tensor(embedding, dtype=dtype, device=device)
        if emb.ndim != 1 or emb.shape[0] != expected_dim:
            raise ValueError(f"Expected 1D embedding of shape ({expected_dim},), got {tuple(emb.shape)}")
        return emb

    def predict_normalizer_logits(self, embedding: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Predict logits over the ``num_normalizers`` normalizer classes from a 1D embedding vector."""
        if self.vocab_int.normalizer_head is None:
            raise RuntimeError("This INT model does not have a normalizer head.")
        emb = self._as_embedding(embedding)
        hidden = self.vocab_int.tokenizer_in_proj(emb)
        return self.vocab_int.normalizer_head(hidden)

    def predict_normalizer(self, embedding: torch.Tensor | np.ndarray) -> int:
        """Predict the most likely normalizer class index for a 1D embedding vector."""
        with torch.inference_mode():
            return int(self.predict_normalizer_logits(embedding).argmax().item())

    def _load_normalizer_entries(self) -> list[dict[str, Any]]:
        if self._normalizer_entries is not None:
            return self._normalizer_entries
        filename = self.config.normalizers_file
        if not filename:
            return []

        local_path: Path | None = None
        name_or_path = getattr(self, "name_or_path", None) or getattr(self.config, "_name_or_path", None)
        if name_or_path:
            candidate = Path(name_or_path) / filename
            if candidate.is_file():
                local_path = candidate
            else:
                from huggingface_hub import hf_hub_download

                local_path = Path(hf_hub_download(repo_id=str(name_or_path), filename=filename))

        if local_path is None or not local_path.is_file():
            return []

        if local_path.suffix == ".gz":
            with gzip.open(local_path, "rt", encoding="utf-8") as f:
                self._normalizer_entries = json.load(f)
        else:
            self._normalizer_entries = json.loads(local_path.read_text(encoding="utf-8"))
        return self._normalizer_entries

    def get_normalizer(self, normalizer_id: int) -> INTNormalizer | None:
        """Return the ``INTNormalizer`` for class ``normalizer_id`` (lazily loaded & cached)."""
        if normalizer_id in self._normalizer_cache:
            return self._normalizer_cache[normalizer_id]
        entries = self._load_normalizer_entries()
        if not entries or not (0 <= normalizer_id < len(entries)):
            return None
        norm = INTNormalizer(entries[normalizer_id])
        self._normalizer_cache[normalizer_id] = norm
        return norm

    def forward(
        self,
        byte_ids: torch.Tensor,
        tokenizer_ids: torch.Tensor | None = None,
        tokenizer_embed: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_states: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass of the shared INT trunk + fp32 Uni-context-gram score readout."""
        out = self.vocab_int(
            byte_ids=byte_ids,
            tokenizer_ids=tokenizer_ids,
            tokenizer_embed=tokenizer_embed,
            segment_ids=segment_ids,
            position_ids=position_ids,
            past_states=past_states,
        )
        trunk_fp32 = out["trunk_hidden_state"].float()
        rms = torch.sqrt(trunk_fp32.pow(2).mean(dim=-1, keepdim=True) + self.vocab_int.final_norm.eps)
        normed_fp32 = (trunk_fp32 / rms) * (1.0 + self.vocab_int.final_norm.weight.float())
        out["score_readout"] = F.linear(normed_fp32, self.score_head.weight.float())
        return out

    @torch.inference_mode()
    def reconstruct_vocab(
        self,
        embedding: torch.Tensor | np.ndarray,
        *,
        max_depth: int = 64,
        score_threshold: float = 0.5,
        max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE,
        max_width: int = DEFAULT_MAX_WIDTH,
        batch_size: int = 1024,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> VocabReconstructionOutput:
        """Reconstruct vocabulary ``F_theta(e)`` and Uni-context-gram readout ``G_theta(e)`` via BFS."""
        emb = self._as_embedding(embedding)
        if max_depth > self.config.maxlen:
            raise ValueError(f"max_depth={max_depth} exceeds config.maxlen={self.config.maxlen}")
        if temperature > 0.0 and score_threshold != 0.5:
            raise ValueError("Sampled BFS (temperature > 0) requires score_threshold == 0.5")
        device = emb.device
        dtype = self.vocab_int.embedding.weight.dtype
        emb = emb.to(device=device, dtype=dtype)
        tok_proj = self.vocab_int.tokenizer_in_proj(emb)  # [H]

        normalizer_id = None
        if self.vocab_int.normalizer_head is not None:
            normalizer_id = int(self.vocab_int.normalizer_head(tok_proj).argmax().item())

        state_width = (
            self.config.mixer_state_size if self.config.mixer_state_size != -1 else self.config.hidden_size
        )
        final_norm_w = self.vocab_int.final_norm.weight.float()
        final_norm_eps = self.vocab_int.final_norm.eps
        score_head_w = self.score_head.weight.float()

        gen = None
        if temperature > 0.0:
            gen = torch.Generator(device=device)
            gen.manual_seed(0 if seed is None else int(seed))

        def _keep_prob(path_score: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
            if temperature == 1.0:
                return prob
            p_clamped = prob.clamp(1e-30, 1.0 - 1e-7)
            q_clamped = path_score.clamp(1e-30, 1.0 - 1e-7)
            qp_clamped = (q_clamped * p_clamped).clamp(1e-30, 1.0 - 1e-7)

            def _log_norm(q: torch.Tensor) -> torch.Tensor:
                return torch.logaddexp(torch.log(q) / temperature, torch.log1p(-q) / temperature)

            return torch.exp(torch.log(p_clamped) / temperature + _log_norm(q_clamped) - _log_norm(qp_clamped))

        # Depth-0 frontier: all 256 single bytes.
        frontier_bytes = torch.arange(256, dtype=torch.long, device=device)
        frontier_scores = torch.ones(256, dtype=torch.float32, device=device)
        frontier_states = torch.zeros((256, self.config.num_layers, state_width), dtype=dtype, device=device)
        frontier_prefixes: list[bytes] = [bytes([b]) for b in range(256)]

        emitted_vocab: list[bytes] = []
        emitted_readouts: list[np.ndarray] = []

        for depth in range(max_depth):
            n_cur = frontier_bytes.shape[0]
            if n_cur == 0 or len(emitted_vocab) >= max_vocab_size:
                break

            pos_tok = (self.vocab_int.position_embedding.weight[depth] + tok_proj).unsqueeze(0)  # [1, H]

            next_parent_chunks: list[torch.Tensor] = []
            next_byte_chunks: list[torch.Tensor] = []
            next_score_chunks: list[torch.Tensor] = []
            all_new_states: list[torch.Tensor] = []

            for start in range(0, n_cur, batch_size):
                end = min(start + batch_size, n_cur)
                b_ids = frontier_bytes[start:end]
                b_scores = frontier_scores[start:end]
                b_states = frontier_states[start:end]

                edge_logits, is_token_logits, trunk_hidden, new_states = self.vocab_int.step_bfs(
                    b_ids, pos_tok, b_states
                )

                edge_probs = torch.sigmoid(edge_logits.float())
                token_probs = torch.sigmoid(is_token_logits.float())
                scores_2d = b_scores[:, None] * edge_probs

                if depth < max_depth - 1:
                    if temperature > 0.0:
                        u_rand = torch.rand(scores_2d.shape, generator=gen, device=device, dtype=torch.float32)
                        edge_selected = u_rand < _keep_prob(b_scores[:, None], edge_probs)
                    else:
                        edge_selected = scores_2d >= score_threshold
                else:
                    edge_selected = torch.zeros_like(scores_2d, dtype=torch.bool)

                has_child = edge_selected.any(dim=-1)
                force_token = has_child.logical_not() if depth > 0 else torch.ones_like(has_child)

                if temperature > 0.0:
                    t_rand = torch.rand(token_probs.shape, generator=gen, device=device, dtype=torch.float32)
                    tok_sel = force_token | (t_rand < _keep_prob(b_scores, token_probs))
                else:
                    tok_sel = force_token | ((b_scores * token_probs) >= score_threshold)

                hit_local = torch.nonzero(tok_sel, as_tuple=False).squeeze(-1)
                if hit_local.numel() > 0:
                    remaining = max_vocab_size - len(emitted_vocab)
                    if hit_local.numel() > remaining:
                        hit_local = hit_local[:remaining]
                    hit_hidden = trunk_hidden[hit_local].float()
                    rms = torch.sqrt(hit_hidden.pow(2).mean(dim=-1, keepdim=True) + final_norm_eps)
                    hit_normed = (hit_hidden / rms) * (1.0 + final_norm_w)
                    hit_readout = F.linear(hit_normed, score_head_w).cpu().numpy()
                    emitted_readouts.append(hit_readout)
                    for idx_local in hit_local.cpu().tolist():
                        emitted_vocab.append(frontier_prefixes[start + idx_local])

                if depth < max_depth - 1 and len(emitted_vocab) < max_vocab_size:
                    all_new_states.append(new_states)
                    nz = torch.nonzero(edge_selected, as_tuple=False)
                    if nz.numel() > 0:
                        p_local = nz[:, 0]
                        c_byte = nz[:, 1]
                        next_parent_chunks.append(p_local + start)
                        next_byte_chunks.append(c_byte)
                        next_score_chunks.append(scores_2d[p_local, c_byte])

                if len(emitted_vocab) >= max_vocab_size:
                    break

            if not next_parent_chunks or depth == max_depth - 1 or len(emitted_vocab) >= max_vocab_size:
                break

            next_parents = torch.cat(next_parent_chunks, dim=0)
            next_bytes = torch.cat(next_byte_chunks, dim=0)
            next_scores = torch.cat(next_score_chunks, dim=0)

            if next_parents.shape[0] > max_width:
                top_vals, top_idx = torch.topk(next_scores, k=max_width, sorted=False)
                next_parents = next_parents[top_idx]
                next_bytes = next_bytes[top_idx]
                next_scores = top_vals

            cat_states = torch.cat(all_new_states, dim=0)
            frontier_states = cat_states[next_parents]
            frontier_bytes = next_bytes
            frontier_scores = next_scores

            p_list = next_parents.cpu().tolist()
            b_list = next_bytes.cpu().tolist()
            frontier_prefixes = [frontier_prefixes[p] + bytes([b]) for p, b in zip(p_list, b_list)]

        readout_width = 1 + 2 * max(0, self.config.ctx_dim)
        if emitted_readouts:
            readout = np.concatenate(emitted_readouts, axis=0).astype(np.float32, copy=False)
        else:
            readout = np.zeros((0, readout_width), dtype=np.float32)

        scores = np.ascontiguousarray(readout[:, 0], dtype=np.float32)
        ctx_dim = self.config.ctx_dim
        if ctx_dim > 0:
            k1 = np.ascontiguousarray(readout[:, 1 : 1 + ctx_dim], dtype=np.float32)
            k2 = np.ascontiguousarray(readout[:, 1 + ctx_dim : 1 + 2 * ctx_dim], dtype=np.float32)
        else:
            k1, k2 = None, None

        return VocabReconstructionOutput(
            vocab=emitted_vocab,
            scores=scores,
            k1=k1,
            k2=k2,
            normalizer_id=normalizer_id,
            embedding=emb.float().cpu().numpy(),
        )

    def from_embedding(
        self,
        embedding: torch.Tensor | np.ndarray,
        *,
        max_depth: int = 64,
        score_threshold: float = 0.5,
        max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE,
        max_width: int = DEFAULT_MAX_WIDTH,
        batch_size: int = 1024,
        use_normalizer: bool = True,
        normalizer_id: int | None = None,
        normalizer: Callable[[str], bytes] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        name: str | None = None,
    ) -> ReconstructedTokenizer:
        """Decode a 1D tokenizer embedding vector into a standalone ``ReconstructedTokenizer``."""
        out = self.reconstruct_vocab(
            embedding,
            max_depth=max_depth,
            score_threshold=score_threshold,
            max_vocab_size=max_vocab_size,
            max_width=max_width,
            batch_size=batch_size,
            temperature=temperature,
            seed=seed,
        )
        chosen_norm_id = normalizer_id if normalizer_id is not None else out.normalizer_id
        chosen_norm = normalizer
        if chosen_norm is None and use_normalizer and chosen_norm_id is not None:
            chosen_norm = self.get_normalizer(chosen_norm_id)

        return ReconstructedTokenizer(
            vocab=out.vocab,
            scores=out.scores,
            k1=out.k1,
            k2=out.k2,
            normalizer=chosen_norm,
            normalizer_id=chosen_norm_id,
            embedding=out.embedding,
            max_token_length=self.config.boundary_conv_kernel,
            name=name,
        )
