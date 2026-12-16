from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

_DATASET_CACHE: dict[tuple[str, str], object] = {}

# Tokenizer dataset columns that are not part of tokenizer.json.
TOKENIZER_META_COLUMNS = frozenset({
    "tokenizer_id",
    "tokenizer_name",
    "hash",
    "normalizer_fingerprint",
    "likes",
    "source",
    "lang_tokens_per_byte",
    "lang_unk_rate",
})


def get_dataset(name: str, split: str = "train", config: str | None = None):
    key = (name, split, config)
    if key not in _DATASET_CACHE:
        if config is not None:
            ds = load_dataset(name, config, split=split)
        else:
            try:
                ds = load_dataset(name, split=split)
            except ValueError as e:
                # Offline, the cache cannot choose between the dataset's configs.
                if "multiple" not in str(e) or "configurations" not in str(e):
                    raise
                ds = load_dataset(name, "default", split=split)
        _DATASET_CACHE[key] = ds
    return _DATASET_CACHE[key]


LARGE_NEGATIVE = -10_000_000


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable unicode character mapping."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


CHARS_TO_BYTES = {c: b for b, c in bytes_to_unicode().items()}


def decode_char_escaped(x: str) -> bytes:
    return bytes([CHARS_TO_BYTES[c] for c in x])

class TrieNode:
    __slots__ = ("is_token", "children", "token_id")

    def __init__(self):
        self.is_token: bool = False
        self.children: dict[int, TrieNode] = {}
        self.token_id: int | None = None


class Trie:
    def __init__(self):
        self.root = TrieNode()

    @classmethod
    def from_tokenizer(cls, tokenizer) -> tuple[Trie, dict[int, bytes]]:
        """Build the trie, skipping UNK and adding a fresh id for every byte 1..255
        without a single-byte token (`extra_byte_ids`: id -> byte)."""
        trie = cls()
        vocab = tokenizer.get_vocab_bytes()
        escaped_vocab = tokenizer.get_vocab()
        unk_id = tokenizer_unk_id(tokenizer)

        if len(vocab) != len(escaped_vocab):
            length_diff = len(escaped_vocab) - len(vocab)
            print("WARNING: vocab size mismatch between backend and pre-tokenizer:", length_diff, "(maybe unreachable?)")

        present_single: set[int] = set()
        max_id = -1
        for token_id, token_bytes in vocab.items():
            if token_id > max_id:
                max_id = token_id
            if unk_id is not None and token_id == unk_id:
                continue
            node = trie.root
            for b in token_bytes:
                if b not in node.children:
                    node.children[b] = TrieNode()
                node = node.children[b]
            node.is_token = True
            node.token_id = token_id
            if len(token_bytes) == 1:
                present_single.add(token_bytes[0])

        extra_byte_ids: dict[int, bytes] = {}
        next_id = max_id + 1
        for v in range(1, 256):
            if v in present_single:
                continue
            node = trie.root.children.get(v)
            if node is None:
                node = TrieNode()
                trie.root.children[v] = node
            node.is_token = True
            node.token_id = next_id
            extra_byte_ids[next_id] = bytes([v])
            next_id += 1
        return trie, extra_byte_ids

    def lookup(self, prefix_bytes: bytes | list[int]) -> TrieNode | None:
        node = self.root
        for b in prefix_bytes:
            if b not in node.children:
                return None
            node = node.children[b]
        return node

    def get_all_tokens(self) -> list[bytes]:
        """Return all token byte sequences via DFS."""
        return self.get_all_paths(tokens_only=True)

    def get_all_paths(self, tokens_only: bool = False) -> list[bytes]:
        """Byte sequences of all trie nodes (or only tokens), via DFS."""
        paths = []
        stack: list[tuple[TrieNode, list[int]]] = [(self.root, [])]
        while stack:
            node, prefix = stack.pop()
            if prefix and (not tokens_only or node.is_token):
                paths.append(bytes(prefix))
            for byte_val, child in sorted(node.children.items()):
                stack.append((child, prefix + [byte_val]))
        return paths


def tokenizer_unk_id(tokenizer) -> int | None:
    """Resolve the tokenizer's UNK token id, or None if it has no UNK."""
    unk_id = getattr(tokenizer.model, "unk_id", None)
    if unk_id is not None:
        return int(unk_id)

    unk_token = getattr(tokenizer.model, "unk_token", None)
    if not unk_token:
        return None
    return tokenizer.token_to_id(unk_token)


# The normalizer registry is a separate dataset config; ids are assigned over
# the splits in this order, so adding test tokenizers never renumbers them.
NORMALIZER_CONFIG = "normalizers"
NORMALIZER_REGISTRY_SPLITS = ("train", "test")

_NORMALIZER_REGISTRY_COLUMNS = [
    "tokenizer_id",
    "normalizer_fingerprint",
    "normalizer",
    "pre_tokenizer",
    "decoder",
    "added_tokens",
]


def assign_normalizer_ids(rows: list[dict]) -> list[dict]:
    """The `normalizers` config rows: one per fingerprint, numbered by first
    appearance in `rows` (train before test, ascending tokenizer_id)."""
    seen: dict[str, int] = {}
    out: list[dict] = []
    for row in rows:
        fingerprint = row["normalizer_fingerprint"]
        if fingerprint is None:
            raise ValueError(
                f"tokenizer_id={row.get('tokenizer_id')} has a null "
                "'normalizer_fingerprint'; compute fingerprints before assembling."
            )
        if fingerprint in seen:
            continue
        seen[fingerprint] = len(out)
        out.append(
            {
                "normalizer_id": len(out),
                "normalizer_fingerprint": fingerprint,
                "normalizer": row["normalizer"],
                "pre_tokenizer": row["pre_tokenizer"],
                "decoder": row["decoder"],
                "added_tokens": row["added_tokens"] or "[]",
                "representative_tokenizer_id": row["tokenizer_id"],
                "representative_tokenizer_name": row.get("tokenizer_name"),
            }
        )
    return out


@dataclass
class NormalizerRegistry:
    """The normalizer id space of a dataset's `normalizers` config (keyed by
    fingerprint)."""

    fingerprint_to_id: dict[str, int]
    entries: list[dict]  # component JSONs of each id's representative

    @property
    def num_normalizers(self) -> int:
        return len(self.entries)


def load_normalizer_registry(dataset_name: str) -> NormalizerRegistry:
    """Read the `normalizers` config written by scripts/upload_top_tokenizers.py."""
    try:
        ds = get_dataset(dataset_name, split="train", config=NORMALIZER_CONFIG)
    except ValueError as e:
        raise ValueError(
            f"{dataset_name} has no '{NORMALIZER_CONFIG}' config. Re-run "
            "scripts/upload_top_tokenizers.py to write it (the assembly stage "
            "reads local caches, so nothing is re-downloaded)."
        ) from e

    rows = sorted(ds, key=lambda r: int(r["normalizer_id"]))
    ids = [int(r["normalizer_id"]) for r in rows]
    if ids != list(range(len(rows))):
        raise ValueError(
            f"{dataset_name}[{NORMALIZER_CONFIG}] normalizer_ids are not a dense "
            f"0..{len(rows) - 1} range; the split is corrupt."
        )

    fingerprint_to_id = {r["normalizer_fingerprint"]: i for i, r in zip(ids, rows)}
    if len(fingerprint_to_id) != len(rows):
        raise ValueError(
            f"{dataset_name}[{NORMALIZER_CONFIG}] has duplicate fingerprints."
        )
    entries = [
        {
            "normalizer_json": r["normalizer"],
            "pre_tokenizer_json": r["pre_tokenizer"],
            "decoder_json": r["decoder"],
            "added_tokens_json": r["added_tokens"] or "[]",
        }
        for r in rows
    ]
    return NormalizerRegistry(fingerprint_to_id, entries)


def compute_token_spans(
    normalized_bytes: bytes,
    token_ids: list[int],
    byte_vocab: dict[int, bytes],
) -> list[tuple[int, int]] | None:
    """Per-token byte spans tiling `normalized_bytes` exactly, or None if the
    (UNK-free) tokens do not reproduce it."""
    spans: list[tuple[int, int]] = []
    cur = 0
    nb_len = len(normalized_bytes)
    for tid in token_ids:
        b = byte_vocab.get(tid)
        if b is None:
            return None
        end = cur + len(b)
        if normalized_bytes[cur:end] != b:
            return None
        spans.append((cur, end))
        cur = end
    if cur != nb_len:
        return None
    return spans


def expand_unk_to_single_bytes(
    token_ids: list[int],
    normalized_bytes: bytes,
    byte_vocab: dict[int, bytes],
    single_byte_to_id: dict[int, int],
) -> list[int] | None:
    """Replace each UNK (id not in `byte_vocab`) by the single-byte ids of the
    bytes it covers; None if no alignment exists."""
    if all(tid in byte_vocab for tid in token_ids):
        return token_ids
    aligned = align_with_unk(normalized_bytes, token_ids, byte_vocab)
    if aligned is None:
        return None
    spans, is_unk = aligned
    out: list[int] = []
    for (s, e), tid, unk in zip(spans, token_ids, is_unk):
        if not unk:
            out.append(tid)
            continue
        for k in range(s, e):
            out.append(single_byte_to_id[normalized_bytes[k]])
    return out


def align_with_unk(
    normalized_bytes: bytes,
    token_ids: list[int],
    byte_vocab: dict[int, bytes],
) -> tuple[list[tuple[int, int]], list[bool]] | None:
    """Per-token byte spans with UNKs (ids absent from `byte_vocab`) as wildcards
    of >= 1 byte; returns (spans, is_unk) or None if no exact alignment exists.

    Runs of real tokens are fixed strings; a DP over their occurrence positions
    finds a placement covering the text whenever one exists. Within an UNK run
    the first UNKs take one byte each and the last absorbs the rest.
    """
    n = len(token_ids)
    nb_len = len(normalized_bytes)
    if n == 0:
        return ([], []) if nb_len == 0 else None

    is_unk = [tid not in byte_vocab for tid in token_ids]
    spans: list[tuple[int, int]] = [(0, 0)] * n

    def fill_unk_run(tok_idx: int, run_len: int, a: int, b: int) -> None:
        # First run_len-1 UNKs take 1 byte each; the last absorbs [.., b).
        for u in range(run_len - 1):
            spans[tok_idx + u] = (a + u, a + u + 1)
        spans[tok_idx + run_len - 1] = (a + run_len - 1, b)

    # Segment into fixed (maximal non-UNK) runs and the UNK run length preceding
    # each. `lead`/`trail` are the leading/trailing UNK run lengths (0 if none).
    fixed: list[tuple[bytes, list[int], int]] = []  # (byte_str, per-token lens, first token idx)
    gap_before: list[int] = []                      # UNK run length immediately before each fixed run
    pending = 0
    i = 0
    while i < n:
        if is_unk[i]:
            run_start = i
            while i < n and is_unk[i]:
                i += 1
            pending = i - run_start
        else:
            run_start = i
            parts: list[bytes] = []
            lens: list[int] = []
            while i < n and not is_unk[i]:
                b = byte_vocab.get(token_ids[i])
                if b is None:                       # non-UNK token absent from vocab
                    return None
                parts.append(b)
                lens.append(len(b))
                i += 1
            fixed.append((b"".join(parts), lens, run_start))
            gap_before.append(pending)
            pending = 0
    trail = pending
    S = len(fixed)

    if S == 0:                                      # all UNK: one run covering [0, nb_len)
        if nb_len < n:
            return None
        fill_unk_run(0, n, 0, nb_len)
        return spans, is_unk

    # Candidate occurrence positions for each fixed string (ascending, overlapping).
    candidates: list[list[int]] = []
    fixed_lens: list[int] = []
    for byte_str, _, _ in fixed:
        positions = []
        start = 0
        while True:
            p = normalized_bytes.find(byte_str, start)
            if p < 0:
                break
            positions.append(p)
            start = p + 1
        if not positions:
            return None
        candidates.append(positions)
        fixed_lens.append(len(byte_str))

    # DP over (fixed-string index, candidate). reach[x][c]: a valid placement of
    # fixed strings 0..x ending fixed[x] at candidates[x][c] exists. back: chosen
    # leftmost predecessor candidate for reconstruction.
    reach: list[list[bool]] = []
    back: list[list[int]] = []
    first = []
    for p in candidates[0]:
        first.append(p == 0 if gap_before[0] == 0 else p >= gap_before[0])
    reach.append(first)
    back.append([-1] * len(candidates[0]))

    for x in range(1, S):
        cx = candidates[x]
        rx = [False] * len(cx)
        bx = [-1] * len(cx)
        prev_pos = candidates[x - 1]
        prev_reach = reach[x - 1]
        prev_len = fixed_lens[x - 1]
        gx = gap_before[x]
        ptr = 0
        best_pred = -1
        for ci, p in enumerate(cx):
            threshold = p - gx - prev_len            # need prev_pos[pred] <= threshold
            while ptr < len(prev_pos) and prev_pos[ptr] <= threshold:
                if best_pred == -1 and prev_reach[ptr]:
                    best_pred = ptr                  # leftmost reachable predecessor
                ptr += 1
            if best_pred != -1:
                rx[ci] = True
                bx[ci] = best_pred
        reach.append(rx)
        back.append(bx)

    # Accept the leftmost final candidate that also satisfies the trailing gap.
    last_len = fixed_lens[S - 1]
    accept = -1
    for ci, p in enumerate(candidates[S - 1]):
        if not reach[S - 1][ci]:
            continue
        ok = p + last_len == nb_len if trail == 0 else p + last_len + trail <= nb_len
        if ok:
            accept = ci
            break
    if accept == -1:
        return None

    chosen = [0] * S
    ci = accept
    for x in range(S - 1, -1, -1):
        chosen[x] = candidates[x][ci]
        ci = back[x][ci]

    # Reconstruct spans: UNK run before each fixed string, then the fixed tokens.
    cur = 0
    for x in range(S):
        byte_str, lens, tok_start = fixed[x]
        p = chosen[x]
        if gap_before[x] > 0:
            fill_unk_run(tok_start - gap_before[x], gap_before[x], cur, p)
        off = p
        for t, ln in enumerate(lens):
            spans[tok_start + t] = (off, off + ln)
            off += ln
        cur = p + fixed_lens[x]
    if trail > 0:
        fill_unk_run(n - trail, trail, cur, nb_len)
    return spans, is_unk



def dataset_row_for_tokenizer(
    tokenizers_dataset: str, tokenizer_id: int, split: str = "train"
) -> dict:
    """The dataset row holding `tokenizer_id` (ids are global across splits)."""
    dataset = get_dataset(tokenizers_dataset, split)
    offset = int(dataset[0]["tokenizer_id"])
    row = dataset[tokenizer_id - offset]
    if int(row["tokenizer_id"]) != tokenizer_id:
        raise ValueError(
            f"{tokenizers_dataset}[{split}] has no tokenizer_id={tokenizer_id} "
            f"(row {tokenizer_id - offset} holds {row['tokenizer_id']})"
        )
    return row


def tokenizer_from_dataset(
    tokenizers_dataset: str, tokenizer_id: int, split: str = "train"
) -> Tokenizer:
    """Reconstruct a tokenizers.Tokenizer from a dataset row."""
    row = dataset_row_for_tokenizer(tokenizers_dataset, tokenizer_id, split)
    t = {k: json.loads(v) if v is not None else None
         for k, v in row.items()
         if k not in TOKENIZER_META_COLUMNS}
    # BPE dropout would make encode() stochastic; inference is dropout-free.
    model = t.get("model")
    if isinstance(model, dict) and model.get("dropout"):
        model["dropout"] = None
    tokenizer = Tokenizer.from_str(json.dumps(t))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


@dataclass(frozen=True)
class VocabMetadata:
    tokenizer_name: str
    chunk_offset: int
    num_chunks: int
    num_special: int
    num_seqs: int = 0


def _prepare_vocab_tensors_single(
    tokenizer,
    trie: Trie,
    tokenizer_name: str,
    maxlen: int = 128,
    seed: int = 1234,
    repeat_factor: int = 1,
) -> tuple[dict, VocabMetadata]:
    """One tokenizer's trie paths greedily packed into chunks of `maxlen` bytes
    (no path straddles a chunk), with per-position edge / is-token labels.

    Returns arrays [num_chunks, maxlen, ...] (input_bytes, position_ids,
    edge_labels, is_token_labels, attention_mask, segment_ids) and metadata.
    """
    assert maxlen <= 255, "maxlen must be <= 255 to fit position ids & segment ids in uint8"
    max_seq_len = maxlen - 1  # room for the special byte

    all_seqs = trie.get_all_paths()

    all_bytes: list[list[int]] = []
    too_long_seqs: list[tuple[bytes, int]] = []
    for seq in all_seqs:
        if len(seq) == 0:
            continue
        if len(seq) > max_seq_len:
            too_long_seqs.append((seq, len(seq)))
            continue
        all_bytes.append(list(seq))

    if too_long_seqs:
        longest = max(length for _, length in too_long_seqs)
        print(
            f"Warning: {len(too_long_seqs)} sequences exceed max_seq_len={max_seq_len} and will be skipped. "
            f"Longest has length {longest}. Consider increasing maxlen to accommodate them."
        )
        for seq, seq_len in too_long_seqs[:10]:
            print(f"  Sequence {seq!r} with length {seq_len}")

    num_seqs = len(all_bytes)

    # `repeat_factor` copies, each shuffled differently, so repeats are not
    # identical chunks.
    chunks: list[list[list[int]]] = []
    for copy_idx in range(repeat_factor):
        copy_bytes = [list(seq) for seq in all_bytes]
        rng = np.random.default_rng(seed + copy_idx)
        rng.shuffle(copy_bytes)

        current_chunk: list[list[int]] = []
        current_len = 0
        for token_bytes in copy_bytes:
            # The special byte -1 marks a path that has an invalid continuation.
            node = trie.lookup(token_bytes)
            if node is None or len(node.children) < 256:
                token_bytes += [-1]

            if current_len + len(token_bytes) > maxlen:
                chunks.append(current_chunk)
                current_chunk = []
                current_len = 0
            current_chunk.append(token_bytes)
            current_len += len(token_bytes)
        if current_chunk:
            chunks.append(current_chunk)

    num_chunks = len(chunks)
    input_bytes = np.zeros((num_chunks, maxlen), dtype=np.int16)
    position_ids = np.zeros((num_chunks, maxlen), dtype=np.uint8)
    edge_labels = np.zeros((num_chunks, maxlen, 32), dtype=np.uint8)  # bitpacked: 256 bits = 32 bytes
    is_token_labels = np.zeros((num_chunks, maxlen), dtype=np.bool_)
    attention_mask = np.zeros((num_chunks, maxlen), dtype=np.bool_)
    segment_ids = np.zeros((num_chunks, maxlen), dtype=np.uint8)

    root = trie.root
    for chunk_idx, chunk_tokens in enumerate(chunks):
        seg_id = 0
        pos = 0
        for token_bytes in chunk_tokens:
            node = root
            for j, b in enumerate(token_bytes):
                input_bytes[chunk_idx, pos] = b
                position_ids[chunk_idx, pos] = j
                segment_ids[chunk_idx, pos] = seg_id
                attention_mask[chunk_idx, pos] = 1
                # Descend one step. -1 (special byte) is never in children.
                node = node.children.get(b) if node is not None else None
                if node is not None:
                    for child_byte in node.children:
                        # Bit layout matches np.packbits big-endian (MSB-first).
                        edge_labels[chunk_idx, pos, child_byte >> 3] |= np.uint8(1 << (7 - (child_byte & 7)))
                    if node.is_token:
                        is_token_labels[chunk_idx, pos] = 1
                pos += 1
            seg_id += 1
        # Padding gets its own segment id.
        pad_seg_id = seg_id + 1
        for p in range(pos, maxlen):
            segment_ids[chunk_idx, p] = pad_seg_id

    metadata = VocabMetadata(
        tokenizer_name=tokenizer_name,
        chunk_offset=0,  # patched by caller after concatenation
        num_chunks=num_chunks,
        num_special=int((input_bytes == -1).sum()),
        num_seqs=num_seqs,
    )

    per_tokenizer_tensors = {
        "input_bytes": input_bytes,
        "position_ids": position_ids,
        "edge_labels": edge_labels,
        "is_token_labels": is_token_labels,
        "attention_mask": attention_mask,
        "segment_ids": segment_ids,
    }
    return per_tokenizer_tensors, metadata


# Text corpus paths (here rather than in int/dataset.py to keep prep workers torch-free).


def _text_zarr_path(data_dir: str) -> str:
    if data_dir.endswith(".zarr"):
        return data_dir
    return os.path.join(data_dir, "text.zarr")


def resolve_text_data_dirs(
    data_dir: str,
    data_dirs: tuple[str, ...] | list[str] | None = None,
) -> tuple[str, ...]:
    if data_dirs:
        return tuple(str(path) for path in data_dirs)
    return (str(data_dir),)


def normalize_text_data_mix(
    n_sources: int,
    mix: tuple[float, ...] | list[float] | None = None,
) -> np.ndarray:
    if n_sources <= 0:
        raise ValueError("at least one text data source is required")
    if not mix:
        return np.full(n_sources, 1.0 / n_sources, dtype=np.float64)
    weights = np.asarray(mix, dtype=np.float64)
    if weights.shape != (n_sources,):
        raise ValueError(
            f"text_data_mix has {len(weights)} entries but {n_sources} sources were provided"
        )
    if np.any(weights < 0):
        raise ValueError("text_data_mix weights must be non-negative")
    total = weights.sum()
    if total <= 0:
        raise ValueError("text_data_mix must contain positive mass")
    return weights / total
