"""Build the offline tok-function (semi-Markov CRF) training store `tokfun.zarr`.

Each example bundles M texts from the text corpus, each assigned a tokenizer drawn from
a (tokenizer, language) coupling. The distinct candidate tokens of each tokenizer's texts
are chain-packed into an [N, C] byte buffer (a candidate that is a prefix of another rides
inside it), and each text's gold tokenization is stored as candidate slot ids. The loader
(`int/tokfun_loader.py`) rebuilds the CRF from these alone.

Layout (leading dim E = num examples):
  packed_bytes    [E, N, C]   u1  candidate byte paths; a new tokenizer starts a new row
  seg_bits        [E, N, C/8] u1  bit at each chain's first byte (np.packbits order)
  end_bits        [E, N, C/8] u1  bit at each candidate's last byte; slot id = cumsum
  row_used        [E, N]      u2  valid bytes per row
  tok_offsets     [E, M, 2]   i8  per batch-tokenizer (lo, hi) flat indices; unused = -1
  tok_real_ids    [E, M]      i4  dataset tokenizer_id per batch-tokenizer; unused = -1
  gold_paths      [E, M, D]   u4  per text, gold candidate slot ids (0 = pad)
  gold_tok_index  [E, M]      u2  per text, its batch-tokenizer row; unfilled = 0xFFFF
  n_texts         [E]         i4  texts placed in the example (<= M)
  n_tokenizers    [E]         i4  distinct tokenizers placed (T)
"""

from __future__ import annotations

import os
import queue
import sys
import time
import multiprocessing as mp
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import tyro
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rust_utils

from int import utils
# Not int.dataset: it imports torch, which every group worker would then load.
from int.utils import _text_zarr_path, normalize_text_data_mix
from int.normalization import TokenizerNormalizer

UNFILLED = 0xFFFF  # gold_tok_index of texts that were skipped / did not fit
SLOT_ID_LIMIT = 0xFFFFFFFF  # gold_paths slot ids are uint32

ARRAY_NAMES = (
    "packed_bytes", "seg_bits", "end_bits", "row_used", "tok_offsets", "tok_real_ids",
    "gold_paths", "gold_tok_index", "n_texts", "n_tokenizers",
)


@dataclass
class Config:
    output_dir: Path = Path("/mnt/disks/persist/tokfun_data")
    """Where to write tokfun.zarr (+ tokfun_stats.npz)."""
    text_data_dirs: tuple[str, ...] = ()
    """Physically shuffled text.zarr sources to mix."""
    text_data_mix: tuple[float, ...] = ()
    """Sampling weights for text_data_dirs. Empty means equal weights."""
    tokenizers_dataset: str = "benjamin/tokenizers_top1000_dedup_v2"
    tokenizers_split: str = "train"
    """Dataset split; ids are global across splits."""
    num_tokenizers: int = 0
    """Use the first n rows of the split (0 = all); must match the vocab store."""

    coupling_temperature: float = 0.25
    """T in the (tokenizer, language) coupling kernel K = tokens_per_byte^(-1/T)."""
    languages_per_example: int = 16
    """J: language slots drawn per example (each worth ~M/J texts)."""
    texts_per_region: int = 6
    """R: target texts per tokenizer region; each language block draws ceil(n/R) tokenizers."""
    stream_buffer_texts: int = 50000
    """Per-language shuffle-buffer capacity (texts, summed over languages)."""
    stream_block_rows: int = 4096
    """Rows per sequential source read when refilling the buffers."""

    num_examples: int = 1000
    """E: number of examples to write (the TOTAL across shards)."""
    num_shards: int = 1
    """Split the build into independent runs; training takes the shard dirs comma-separated."""
    shard_index: int = 0
    """Which shard this run builds, in [0, num_shards)."""
    texts_per_example: int = 64
    """M: max texts drawn per example."""
    cand_rows: int = 1024
    """N: candidate buffer rows."""
    cand_row_bytes: int = 128
    """C: bytes per candidate row. Must be >= band_size (L)."""
    gold_len: int = 256
    """D: max gold tokens stored per text (longer gold paths are truncated)."""
    band_size: int = 128
    """L: max token byte length = CRF band width (tok_function.boundary_conv_kernel)."""

    max_cached_tokenizers: int = 512
    """Cap on cached tokenizer resources per worker."""
    num_groups: int = 32
    """Tokenizers are split into this many contiguous groups; a group's workers load only its tries."""
    workers_per_group: int = 1
    """Worker processes per tokenizer group."""
    prefetch_examples: int = 384
    """Examples dispatched ahead of the in-order write cursor."""
    result_batch: int = 256
    """Max regions a worker returns in one message."""
    write_block: int = 64
    """Examples per zarr chunk."""
    write_workers: int = 4
    """Background threads that compress + write finished blocks."""
    log_interval: int = 50
    seed: int = 0
    overwrite: bool = False


def trie_vocab_items(tokenizer) -> tuple[list[tuple[bytes, int]], dict[int, bytes]]:
    """(byte string, token id) pairs in `Trie.from_tokenizer` order, plus the forced
    single-byte extras it appends. The order matters: duplicate byte strings resolve to
    the last id."""
    vocab = tokenizer.get_vocab_bytes()
    unk_id = utils.tokenizer_unk_id(tokenizer)
    items: list[tuple[bytes, int]] = []
    present_single: set[int] = set()
    max_id = -1
    for token_id, token_bytes in vocab.items():
        if token_id > max_id:
            max_id = token_id
        if unk_id is not None and token_id == unk_id:
            continue
        items.append((token_bytes, token_id))
        if len(token_bytes) == 1:
            present_single.add(token_bytes[0])
    extra_byte_ids: dict[int, bytes] = {}
    next_id = max_id + 1
    for v in range(1, 256):
        if v in present_single:
            continue
        items.append((bytes([v]), next_id))
        extra_byte_ids[next_id] = bytes([v])
        next_id += 1
    return items, extra_byte_ids


class TokenizerResources:
    """Per-tokenizer trie, byte vocab and normalizer, cached across examples."""

    def __init__(self, tokenizers_dataset: str, max_cached: int, split: str = "train"):
        self.tokenizers_dataset = tokenizers_dataset
        self.max_cached = max_cached
        self.split = split
        self.ds = utils.get_dataset(tokenizers_dataset, split)
        # Dataset ids (global across splits), the same column prepare_vocab_zarr uses.
        self.dataset_ids = [int(t) for t in self.ds["tokenizer_id"]]
        self.id_offset = self.dataset_ids[0]
        self.num_tokenizers = len(self.ds)
        self.cache: dict[int, dict] = {}

    def get(self, tid: int) -> dict:
        res = self.cache.get(tid)
        if res is not None:
            return res
        if len(self.cache) >= self.max_cached:
            self.cache.clear()
        t = utils.tokenizer_from_dataset(self.tokenizers_dataset, tid, self.split)
        unk_id = utils.tokenizer_unk_id(t)
        vocab_items, extra_byte_ids = trie_vocab_items(t)
        byte_vocab = t.get_vocab_bytes()
        if unk_id is not None:
            byte_vocab.pop(unk_id, None)
        byte_vocab.update(extra_byte_ids)
        single_byte_to_id = {b[0]: i for i, b in byte_vocab.items() if len(b) == 1}
        trie = rust_utils.TokfunTrie(vocab_items)
        res = {
            "tokenizer": t,
            "trie": trie,
            "byte_vocab": byte_vocab,
            "normalizer": TokenizerNormalizer.from_tokenizer(t),
            "single_byte_to_id": single_byte_to_id,
        }
        self.cache[tid] = res
        return res


# An example's [N, C] buffer is a concatenation of per-tokenizer regions: workers build
# regions (`build_region`), the dispatcher stitches them (`assemble_example`).
def _pack_region(paths, C: int):
    """Chain-pack candidate byte paths into a tight [rows, C] region.

    Sorting lexicographically turns each prefix-nested family into one chain read out
    at every member's last byte; chains are greedily bin-packed into rows. Python
    reference of the Rust packer (rust_utils.TokfunTrie.build_region).
    """
    blobs = [bytes(p) for p in paths]
    chains: list[tuple[bytes, list[int]]] = []  # (chain bytes, member path indices)
    for j in sorted(range(len(paths)), key=blobs.__getitem__):
        bs = blobs[j]
        if chains and bs.startswith(chains[-1][0]):
            chains[-1] = (bs, chains[-1][1] + [j])   # members stay length-ordered
        else:
            chains.append((bs, [j]))

    rows, col = 1, 0
    for bs, _ in chains:
        if col + len(bs) > C:
            rows += 1
            col = 0
        col += len(bs)

    b = np.zeros((rows, C), dtype=np.uint8)
    seg = np.zeros((rows, C), dtype=np.uint8)
    end = np.zeros((rows, C), dtype=np.uint8)
    row_used = np.zeros(rows, dtype=np.uint16)
    order: list[int] = []
    row = col = used = 0
    for bs, members in chains:
        if col + len(bs) > C:
            row += 1
            col = 0
        b[row, col : col + len(bs)] = np.frombuffer(bs, dtype=np.uint8)
        seg[row, col] = 1
        for j in members:
            end[row, col + len(blobs[j]) - 1] = 1
        order.extend(members)  # increasing length, so increasing end position
        col += len(bs)
        used += len(bs)
        row_used[row] = col
    return {
        "bytes": b,
        "seg_bits": np.packbits(seg, axis=1),
        "end_bits": np.packbits(end, axis=1),
        "used": row_used,
        "flat_end": row * C + col,
        "cand_bytes": used,
        "order": order,
    }


def build_region(res: dict, members_texts, cfg: Config) -> dict:
    """Discover + pack ONE tokenizer's candidates for its texts `[(text_idx, text)]`.

    Returns a payload dict (with `texts=[]` if every text was skipped).
    """
    C, D, L = cfg.cand_row_bytes, cfg.gold_len, cfg.band_size
    t0 = time.perf_counter()
    tokenizer, normalizer = res["tokenizer"], res["normalizer"]
    byte_vocab, single_byte_to_id = res["byte_vocab"], res["single_byte_to_id"]

    # Encode/normalize in Python; gold lookup, discovery and packing in one Rust call.
    triples: list = []
    n_skipped = 0
    for text_idx, text in members_texts:
        encoded = tokenizer.encode(text, add_special_tokens=False).ids
        normalized = normalizer.apply(text)
        encoded = utils.expand_unk_to_single_bytes(
            encoded, normalized, byte_vocab, single_byte_to_id
        )
        if encoded is None:
            n_skipped += 1
            continue
        triples.append((text_idx, normalized, encoded))

    out = res["trie"].build_region(triples, L, D, C, -1)
    payload = {
        "texts": [],
        "n_skipped": n_skipped + out["n_skipped"],
        "n_gold_over_D": out["n_gold_over_D"],
        "n_gold_over_L": out["n_gold_over_L"],
        "n_gold_over_C": out["n_gold_over_C"],
    }
    if not out["empty"]:
        if out["n_slots"] >= SLOT_ID_LIMIT:
            raise RuntimeError(
                f"per-tokenizer candidate count {out['n_slots']} exceeds the uint32 slot "
                "id range; reduce texts_per_example or split tokenizers across examples."
            )
        lens = out["gold_lens"]
        bounds = np.concatenate(([0], np.cumsum(lens)))
        flat = out["gold_flat"]
        payload.update(
            texts=[(int(idx), flat[bounds[k] : bounds[k + 1]])
                   for k, idx in enumerate(out["gold_idx"])],
            region_bytes=out["bytes"],
            region_seg_bits=out["seg_bits"],
            region_end_bits=out["end_bits"],
            region_used=out["used"],
            flat_end=out["flat_end"],
            rows_used=out["rows_used"],
            n_slots=out["n_slots"],
            cand_used=out["cand_bytes"],
            gold_lengths=[int(x) for x in lens],
        )
    payload["t_build"] = time.perf_counter() - t0
    return payload


def assemble_example(regions, cfg: Config):
    """Stitch per-tokenizer region payloads `[(tid, payload)]` into one example.

    Regions take consecutive row ranges; once the next one would overflow N rows, it and
    all following tokenizers are dropped.
    """
    N, C, M, D = cfg.cand_rows, cfg.cand_row_bytes, cfg.texts_per_example, cfg.gold_len
    packed_bytes = np.zeros((N, C), dtype=np.uint8)
    seg_bits = np.zeros((N, C // 8), dtype=np.uint8)
    end_bits = np.zeros((N, C // 8), dtype=np.uint8)
    row_used = np.zeros((N,), dtype=np.uint16)
    tok_offsets = np.full((M, 2), -1, dtype=np.int64)
    tok_real_ids = np.full((M,), -1, dtype=np.int32)
    gold_paths = np.zeros((M, D), dtype=np.uint32)
    gold_tok_index = np.full((M,), UNFILLED, dtype=np.uint16)

    cur_row = batch_row = placed = 0
    cand_used = n_skipped = n_gold_over_D = n_gold_over_L = n_gold_over_C = 0
    max_slot = 0
    t_build = 0.0
    per_tok_cand_counts: list[int] = []
    gold_lengths: list[int] = []
    placed_per_tok: list[tuple[int, int]] = []
    for tid, payload in regions:
        t_build += payload["t_build"]
        n_skipped += payload["n_skipped"]
        n_gold_over_L += payload["n_gold_over_L"]
        n_gold_over_C += payload["n_gold_over_C"]
        if not payload["texts"]:
            continue
        rows = payload["rows_used"]
        if cur_row + rows > N:
            break
        packed_bytes[cur_row : cur_row + rows] = payload["region_bytes"]
        seg_bits[cur_row : cur_row + rows] = payload["region_seg_bits"]
        end_bits[cur_row : cur_row + rows] = payload["region_end_bits"]
        row_used[cur_row : cur_row + rows] = payload["region_used"]
        lo = cur_row * C
        tok_offsets[batch_row] = (lo, lo + payload["flat_end"])
        tok_real_ids[batch_row] = tid
        for text_idx, gold_slots in payload["texts"]:
            gold_paths[text_idx, : len(gold_slots)] = gold_slots
            gold_tok_index[text_idx] = batch_row
            placed += 1
        cand_used += payload["cand_used"]
        n_gold_over_D += payload["n_gold_over_D"]
        gold_lengths.extend(payload["gold_lengths"])
        placed_per_tok.append((int(tid), len(payload["texts"])))
        per_tok_cand_counts.append(payload["n_slots"])
        max_slot = max(max_slot, payload["n_slots"])
        batch_row += 1
        cur_row += rows

    arrays = {
        "packed_bytes": packed_bytes,
        "seg_bits": seg_bits,
        "end_bits": end_bits,
        "row_used": row_used,
        "tok_offsets": tok_offsets,
        "tok_real_ids": tok_real_ids,
        "gold_paths": gold_paths,
        "gold_tok_index": gold_tok_index,
        "n_texts": np.int32(placed),
        "n_tokenizers": np.int32(batch_row),
    }
    stats = {
        "cand_used_bytes": cand_used,
        "cand_capacity": N * C,
        "gold_total": int(sum(gold_lengths)),
        "gold_capacity": M * D,
        "placed": placed,
        "M": M,
        "n_skipped": n_skipped,
        "n_gold_over_D": n_gold_over_D,
        "n_gold_over_L": n_gold_over_L,
        "n_gold_over_C": n_gold_over_C,
        "n_tokenizers": batch_row,
        "per_tok_cand_counts": per_tok_cand_counts,
        "placed_per_tok": placed_per_tok,
        "gold_lengths": gold_lengths,
        "max_slot": max_slot,
        "t_build": t_build,
    }
    return arrays, stats


def build_coupling(tpb, q, temperature: float, n_iter: int = 300):
    """Entropic (tokenizer, language) coupling by Sinkhorn scaling of K = tpb^(-1/T).

    `tpb[t, l]` = tokens per byte (1.0 = byte fallback). Rows are scaled to a uniform
    tokenizer marginal, columns to the corpus language mix `q`.
    Returns (P [T, L] joint, cond [T, L] = P(t|l), columns summing to 1).
    """
    T = tpb.shape[0]
    log_k = -np.log(np.where(tpb > 0, tpb, 1.0)) / temperature
    log_r = np.full(T, -np.log(T))
    log_q = np.log(np.where(q > 0, q, 1e-12))
    u = np.zeros(T)
    v = np.zeros(tpb.shape[1])
    for _ in range(n_iter):
        u = log_r - _logsumexp(log_k + v[None, :], axis=1)
        v = log_q - _logsumexp(log_k + u[:, None], axis=0)
    log_p = log_k + u[:, None] + v[None, :]
    p = np.exp(log_p)
    col = p.sum(axis=0, keepdims=True)
    return p, p / np.where(col > 0, col, 1.0)


def _logsumexp(x, axis):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def load_tokenizer_language_tpb(tokenizers_dataset: str, tokenizer_ids, languages,
                                split: str = "train"):
    """[len(tokenizer_ids), len(languages)] tokens-per-byte matrix from the dataset's
    `lang_tokens_per_byte` column; missing languages count as byte level (1.0)."""
    import json

    ds = utils.get_dataset(tokenizers_dataset, split)
    if "lang_tokens_per_byte" not in ds.column_names:
        raise SystemExit(f"{tokenizers_dataset} has no 'lang_tokens_per_byte' column")
    col = {int(tid): json.loads(s) if s else {}
           for tid, s in zip(ds["tokenizer_id"], ds["lang_tokens_per_byte"])}
    tpb = np.ones((len(tokenizer_ids), len(languages)), dtype=np.float64)
    lang_index = {lang: j for j, lang in enumerate(languages)}
    missing = 0
    for i, tid in enumerate(tokenizer_ids):
        per_lang = col.get(int(tid)) or {}
        if not per_lang:
            missing += 1
        for lang, value in per_lang.items():
            j = lang_index.get(lang)
            if j is not None and value and value > 0:
                tpb[i, j] = float(value)
    if missing:
        print(f"WARNING: {missing} tokenizers have no per-language tokens/byte "
              "(they will be coupled as pure byte fallback).")
    return tpb


class TextStream:
    """Sequential reader over the mixed (row-shuffled) sources, fanning rows into
    per-language FIFO buffers so examples can take same-language blocks."""

    def __init__(self, sources, mix, n_languages: int, cfg: Config, seed: int):
        self.sources = sources
        self.mix = mix
        self.cfg = cfg
        self.rng = np.random.default_rng(
            np.random.SeedSequence([seed, 0xB0FFE, cfg.shard_index])
        )
        self.buffers: list[deque] = [deque() for _ in range(n_languages)]
        self.counts = np.zeros(n_languages, dtype=np.int64)
        self.total = 0
        self.cursors = [int(self.rng.integers(0, max(1, s["total"]))) for s in sources]
        self.read_seconds = 0.0
        self.exhausted = False

    def _refill_once(self) -> int:
        """Read one block from every source (sized by the mix) and interleave them, so
        each language buffer mixes sources."""
        texts: list[str] = []
        lang_ids: list = []
        t0 = time.perf_counter()
        for sid, source in enumerate(self.sources):
            k = int(round(self.cfg.stream_block_rows * self.mix[sid]))
            k = min(max(k, 1), source["total"])
            start = self.cursors[sid]
            if start + k > source["total"]:
                # Random offset on wrap, so epochs do not replay the same groupings.
                start = int(self.rng.integers(0, max(1, source["total"] - k)))
            self.cursors[sid] = start + k
            block_texts, block_langs = _read_block(source, start, k)
            texts.extend(block_texts)
            lang_ids.extend(block_langs)
        self.read_seconds += time.perf_counter() - t0
        if not texts:
            return 0
        for i in self.rng.permutation(len(texts)):
            lang = int(lang_ids[i])
            self.buffers[lang].append(texts[i])
            self.counts[lang] += 1
        self.total += len(texts)
        return len(texts)

    def fill(self) -> None:
        while self.total < self.cfg.stream_buffer_texts:
            if self._refill_once() == 0:
                return

    def take(self, lang: int, n: int) -> list[str]:
        """Pop up to n buffered texts of `lang` (the buffer is a random sample of it)."""
        buf = self.buffers[lang]
        n = min(n, len(buf))
        out = [buf.popleft() for _ in range(n)]
        self.counts[lang] -= n
        self.total -= n
        return out


def _read_block(source: dict, start: int, k: int):
    """(texts, language_ids) of k contiguous rows from `start` (the source is shuffled)."""
    raw = np.asarray(source["text_bytes"][start : start + k])
    lens = np.asarray(source["text_len"][start : start + k])
    langs = np.asarray(source["language_id"][start : start + k])
    texts = [r[: int(l)].tobytes().decode("utf-8", errors="strict") for r, l in zip(raw, lens)]
    return texts, source["lang_remap"][langs]


def _open_sources(cfg: Config):
    """Open the text sources with one shared language index (union, first-source order)."""
    import zarr

    data_dirs = cfg.text_data_dirs
    mix = normalize_text_data_mix(len(data_dirs), cfg.text_data_mix)
    languages: list[str] = []
    lang_index: dict[str, int] = {}
    sources = []
    props = np.zeros(0)
    for path, weight in zip(data_dirs, mix):
        root = zarr.open_group(_text_zarr_path(path), mode="r")
        attrs = dict(root.attrs)
        own = list(attrs["languages"])
        for lang in own:
            if lang not in lang_index:
                lang_index[lang] = len(languages)
                languages.append(lang)
        sources.append({
            "text_bytes": root["text_bytes"],
            "text_len": root["text_len"],
            "language_id": root["language_id"],
            "lang_remap": np.array([lang_index[lang] for lang in own], dtype=np.int64),
            "total": int(root["text_len"].shape[0]),
            "proportions": attrs.get("language_proportions", {}),
            "weight": float(weight),
        })
    # Language marginal q: the stores' own proportions, mix-weighted.
    props = np.zeros(len(languages))
    for source in sources:
        for lang, frac in source["proportions"].items():
            props[lang_index[lang]] += source["weight"] * float(frac)
    if props.sum() <= 0:
        raise SystemExit("no language_proportions in any source; re-run the text prep")
    return sources, mix, languages, props / props.sum()


def _draw_languages(stream: TextStream, J: int, M: int, rng):
    """Split M text slots over at most J languages. Returns [(lang, n_texts), ...].

    J slots (each worth M/J texts) are drawn WITH replacement proportional to buffer
    occupancy, so consumption matches arrival and the realised mix is the corpus's own.
    """
    counts = stream.counts.astype(np.float64)
    live = np.flatnonzero(counts > 0)
    if live.size == 0:
        return []
    p = counts[live] / counts[live].sum()
    slots = rng.choice(live, size=J, replace=True, p=p)
    langs, slot_counts = np.unique(slots, return_counts=True)
    avail = counts[langs].astype(np.int64)

    exact = slot_counts * (M / J)
    alloc = np.minimum(np.floor(exact).astype(np.int64), avail)
    # Leftover slots: largest fractional remainder first, then round-robin.
    frac = exact - np.floor(exact)
    short = M - int(alloc.sum())
    while short > 0:
        eligible = np.flatnonzero(avail - alloc > 0)
        if eligible.size == 0:
            break
        for idx in eligible[np.argsort(-frac[eligible])]:
            if short <= 0:
                break
            alloc[idx] += 1
            short -= 1
        frac = np.full(len(langs), 0.5)
    return [(int(l), int(n)) for l, n in zip(langs, alloc) if n > 0]


def _draw_example(cfg: Config, stream: TextStream, cond, tokenizer_ids, e: int):
    """Draw example e's texts (language-blocked) and a tokenizer per text from
    P(t | language), each drawn tokenizer reused for ~R texts of its block so candidates
    dedup. Returns (units, texts, t_read, text_langs, tok_ids) with one unit
    (tid, tid, [text_idx, ...]) per distinct tokenizer."""
    M = cfg.texts_per_example
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, e]))
    t0 = time.perf_counter()
    stream.fill()
    texts: list = []
    text_langs: list[int] = []
    for lang, n in _draw_languages(stream, cfg.languages_per_example, M, rng):
        block = stream.take(lang, n)
        texts.extend(block)
        text_langs.extend([lang] * len(block))
    texts = texts[:M]
    text_langs = text_langs[:M]
    tok_ids = np.empty(len(texts), dtype=np.int64)
    langs_arr = np.asarray(text_langs, dtype=np.int64)
    R = cfg.texts_per_region
    for lang in np.unique(langs_arr):
        pos = np.flatnonzero(langs_arr == lang)
        # k tokenizers i.i.d. from P(t | lang), texts spread uniformly over them: the
        # per-text marginal stays exactly P(t | lang).
        k = max(1, int(np.ceil(pos.size / R)))
        cdf = np.cumsum(cond[:, lang])
        picks = np.minimum(
            np.searchsorted(cdf, rng.random(k) * cdf[-1]), len(tokenizer_ids) - 1
        )
        tok_ids[pos] = tokenizer_ids[picks[rng.integers(0, k, size=pos.size)]]
    groups: dict[int, list[int]] = {}
    for i in range(len(texts)):
        groups.setdefault(int(tok_ids[i]), []).append(i)
    units = [(tid, tid, members) for tid, members in groups.items()]
    return units, texts, time.perf_counter() - t0, text_langs, tok_ids


def _shard_range(cfg: Config) -> tuple[int, int]:
    """[lo, hi) of the global example range this shard builds (remainder to the front)."""
    if not 0 <= cfg.shard_index < cfg.num_shards:
        raise SystemExit(f"shard_index {cfg.shard_index} outside [0,{cfg.num_shards})")
    base, extra = divmod(cfg.num_examples, cfg.num_shards)
    lo = cfg.shard_index * base + min(cfg.shard_index, extra)
    return lo, lo + base + (1 if cfg.shard_index < extra else 0)


def _draw_counts(t_read: float, text_langs, tok_ids) -> dict:
    """Read time plus the drawn (not placed) language / tokenizer counts of one example."""
    langs, lang_n = np.unique(np.asarray(text_langs, dtype=np.int64), return_counts=True)
    tids, tid_n = np.unique(np.asarray(tok_ids, dtype=np.int64), return_counts=True)
    return {"t_read": t_read, "drawn_langs": (langs, lang_n), "drawn_tids": (tids, tid_n)}


def _group_worker(cfg: Config, in_q, out_q) -> None:
    """Pull (e, unit_key, tid, members_texts) work units for this group's tokenizers,
    build each region, push them back in batches. Only ever loads this group's tries."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    resources = TokenizerResources(
        cfg.tokenizers_dataset, cfg.max_cached_tokenizers, cfg.tokenizers_split
    )
    # Results go back batched (whatever is already queued rides along): the queue round
    # trip, not bandwidth, is the bottleneck.
    batch: list = []
    stop = False
    while not stop:
        item = in_q.get()
        if item is None:
            break
        while True:
            e, unit_key, tid, members_texts = item
            batch.append((e, unit_key, build_region(resources.get(tid), members_texts, cfg)))
            if len(batch) >= cfg.result_batch:
                break
            try:
                item = in_q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                stop = True
                break
        out_q.put(batch)
        batch = []


def _next_batch(out_q, workers, poll: float = 30.0):
    """Next result batch; raises if a group worker died instead of waiting forever."""
    while True:
        try:
            return out_q.get(timeout=poll)
        except queue.Empty:
            dead = [p for p in workers if not p.is_alive()]
            if dead:
                raise RuntimeError(
                    f"{len(dead)} of {len(workers)} group workers died (first exitcode "
                    f"{dead[0].exitcode}); their traceback is above this line."
                )


def _sharded_results(cfg: Config, stream: TextStream, cond, tokenizer_ids, e_lo, E):
    """Yield (e, arrays, stats) in order. Spawns num_groups * workers_per_group group
    workers, dispatches per-tokenizer region work, and assembles completed examples."""
    ctx = mp.get_context("forkserver")
    num_tok = len(tokenizer_ids)
    G = max(1, min(cfg.num_groups, num_tok))
    n = max(1, cfg.workers_per_group)
    window = max(2, cfg.prefetch_examples)
    group_queues = [ctx.Queue() for _ in range(G)]
    out_q = ctx.Queue()
    workers = []
    for g in range(G):
        for _ in range(n):
            p = ctx.Process(target=_group_worker, args=(cfg, group_queues[g], out_q),
                            daemon=True)
            p.start()
            workers.append(p)

    # Route by position in the subset (ids of the test split start at top_n).
    position_of = {int(tid): i for i, tid in enumerate(tokenizer_ids)}

    def group_of(tid: int) -> int:
        return position_of[int(tid)] * G // num_tok  # contiguous shard

    order: dict[int, list[int]] = {}   # e -> unit keys in dispatch order
    unit_tid: dict[int, dict] = {}     # e -> {unit_key: tid}
    pending: dict[int, dict] = {}      # e -> {unit_key: payload}
    remaining: dict[int, int] = {}     # e -> outstanding regions
    draw_meta: dict[int, dict] = {}    # e -> t_read + drawn language/tokenizer counts
    ready: dict[int, tuple] = {}       # e -> (arrays, stats), awaiting in-order yield
    dispatched = next_yield = 0

    def dispatch(e: int) -> None:
        units, texts, t_read, text_langs, tok_ids = _draw_example(
            cfg, stream, cond, tokenizer_ids, e_lo + e
        )
        meta = _draw_counts(t_read, text_langs, tok_ids)
        if not units:  # stream ran dry
            arrays, stats = assemble_example([], cfg)
            stats.update(meta)
            ready[e] = (arrays, stats)
            return
        order[e] = [uk for uk, _, _ in units]
        unit_tid[e] = {uk: tid for uk, tid, _ in units}
        remaining[e] = len(units)
        pending[e] = {}
        draw_meta[e] = meta
        for uk, tid, members in units:
            group_queues[group_of(tid)].put(
                (e, uk, tid, [(idx, texts[idx]) for idx in members])
            )

    try:
        while next_yield < E:
            while dispatched < E and dispatched < next_yield + window:
                dispatch(dispatched)
                dispatched += 1
            for e, uk, payload in _next_batch(out_q, workers):
                pending[e][uk] = payload
                remaining[e] -= 1
                if remaining[e] == 0:
                    regions = [(unit_tid[e][uk], pending[e][uk]) for uk in order[e]]
                    arrays, stats = assemble_example(regions, cfg)
                    stats.update(draw_meta[e])
                    ready[e] = (arrays, stats)
                    del pending[e], order[e], remaining[e], draw_meta[e], unit_tid[e]
            while next_yield in ready:
                yield (next_yield, *ready.pop(next_yield))
                next_yield += 1
    finally:
        for q in group_queues:
            for _ in range(n):
                try:
                    q.put(None)
                except Exception:
                    pass
        for p in workers:
            p.join(timeout=5)
        for p in workers:
            if p.is_alive():
                p.kill()


def _create_store(path: Path, cfg: Config, E: int):
    import zarr
    from zarr.codecs import BloscCodec

    E, N, C, M, D = E, cfg.cand_rows, cfg.cand_row_bytes, cfg.texts_per_example, cfg.gold_len
    comp = BloscCodec(cname="zstd", clevel=3)
    be = max(1, min(E, cfg.write_block))
    root = zarr.open_group(str(path), mode="w")
    root.create_array("packed_bytes", shape=(E, N, C), dtype="u1", chunks=(be, N, C), compressors=comp)
    root.create_array("seg_bits", shape=(E, N, C // 8), dtype="u1", chunks=(be, N, C // 8), compressors=comp)
    root.create_array("end_bits", shape=(E, N, C // 8), dtype="u1", chunks=(be, N, C // 8), compressors=comp)
    root.create_array("row_used", shape=(E, N), dtype="u2", chunks=(be, N), compressors=comp)
    root.create_array("tok_offsets", shape=(E, M, 2), dtype="i8", chunks=(be, M, 2), compressors=comp)
    root.create_array("tok_real_ids", shape=(E, M), dtype="i4", chunks=(be, M), compressors=comp)
    root.create_array("gold_paths", shape=(E, M, D), dtype="u4", chunks=(be, M, D), compressors=comp)
    root.create_array("gold_tok_index", shape=(E, M), dtype="u2", chunks=(be, M), compressors=comp)
    root.create_array("n_texts", shape=(E,), dtype="i4", chunks=(be,), compressors=comp)
    root.create_array("n_tokenizers", shape=(E,), dtype="i4", chunks=(be,), compressors=comp)
    mix = normalize_text_data_mix(len(cfg.text_data_dirs), cfg.text_data_mix)
    root.attrs.update(
        {
            "format_version": 3,
            "kind": "tokfun",
            "tokenizers_dataset": cfg.tokenizers_dataset,
            "text_data_dirs": list(cfg.text_data_dirs),
            "text_data_mix": mix.tolist(),
            "M": M, "N": N, "C": C, "D": D, "L": cfg.band_size,
            "tokenizers_split": cfg.tokenizers_split,
        }
    )
    return root, be


def _report_coupling(joint, cond, tpb, languages, q, temperature: float) -> None:
    """Print the effective tokenizers per language and the mean tokens/byte of the coupling."""
    T = joint.shape[0]
    eff = np.exp(-(cond * np.log(np.where(cond > 0, cond, 1.0))).sum(axis=0))
    row = joint.sum(axis=1)
    col = joint.sum(axis=0)
    coupled_tpb = float((joint * tpb).sum())
    uniform_tpb = float((q[None, :] * tpb).sum() / T)
    print(f"Coupling (T={temperature}): {T} tokenizers x {len(languages)} languages")
    print(f"  effective tokenizers/language: median {np.median(eff):.1f}  "
          f"p10 {np.percentile(eff, 10):.1f}  p90 {np.percentile(eff, 90):.1f}  "
          f"min {eff.min():.1f}  max {eff.max():.1f}")
    print(f"  sinkhorn residual: rows {np.abs(row * T - 1).max():.2e}  "
          f"cols {np.abs(col - q).max():.2e}")
    print(f"  mean tokens/byte under the coupling: {coupled_tpb:.4f} "
          f"(uniform draw would be {uniform_tpb:.4f}; 1.0 = byte fallback)")


def main(cfg: Config) -> None:
    assert cfg.cand_row_bytes >= cfg.band_size, (
        f"cand_row_bytes ({cfg.cand_row_bytes}) must be >= band_size ({cfg.band_size}) "
        "so every token (<= L bytes) fits one candidate row."
    )
    assert cfg.cand_row_bytes % 8 == 0, "cand_row_bytes must be a multiple of 8"
    assert cfg.text_data_dirs, "pass --text_data_dirs"
    assert cfg.coupling_temperature > 0 and cfg.texts_per_region > 0
    assert cfg.num_groups > 0
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import zarr

    mix = normalize_text_data_mix(len(cfg.text_data_dirs), cfg.text_data_mix)
    for path, weight in zip(cfg.text_data_dirs, mix):
        root = zarr.open_group(_text_zarr_path(path), mode="r")
        phys = dict(root.attrs).get("physical_order")
        if phys != "shuffled":
            raise SystemExit(
                f"text source {path} has physical_order={phys!r}; sampling reads "
                "contiguous blocks, so it must be row-shuffled (shuffle_zarr.shuffle_store)."
            )
        n = int(root["text_len"].shape[0])
        print(f"Source text.zarr: {path}  {n:,} rows  (mix {weight:.3f})")

    resources = TokenizerResources(
        cfg.tokenizers_dataset, cfg.max_cached_tokenizers, cfg.tokenizers_split
    )
    lo_id = resources.id_offset
    hi_id = lo_id + resources.num_tokenizers
    print(f"Tokenizers dataset: {cfg.tokenizers_dataset}[{cfg.tokenizers_split}] "
          f"{resources.num_tokenizers} tokenizers (ids {lo_id}..{hi_id - 1})")
    # Same subset as prepare_vocab_zarr.py: the first n rows of the split.
    if cfg.num_tokenizers:
        if not 0 < cfg.num_tokenizers <= resources.num_tokenizers:
            raise SystemExit(
                f"--num-tokenizers={cfg.num_tokenizers} outside 1..{resources.num_tokenizers}")
        tokenizer_ids = np.asarray(resources.dataset_ids[: cfg.num_tokenizers], dtype=np.int64)
        print(f"Top-{cfg.num_tokenizers} subset: ids {tokenizer_ids[0]}..{tokenizer_ids[-1]}")
    else:
        tokenizer_ids = np.asarray(resources.dataset_ids, dtype=np.int64)

    sources, mix, languages, q = _open_sources(cfg)
    tpb = load_tokenizer_language_tpb(
        cfg.tokenizers_dataset, tokenizer_ids, languages, cfg.tokenizers_split
    )
    joint, cond = build_coupling(tpb, q, cfg.coupling_temperature)
    _report_coupling(joint, cond, tpb, languages, q, cfg.coupling_temperature)
    stream = TextStream(sources, mix, len(languages), cfg, cfg.seed)

    e_lo, e_hi = _shard_range(cfg)
    E = e_hi - e_lo
    if cfg.num_shards > 1:
        print(f"Shard {cfg.shard_index}/{cfg.num_shards}: examples {e_lo}..{e_hi - 1} "
              f"({E} of {cfg.num_examples}); point training at every shard dir.")

    out_path = cfg.output_dir / "tokfun.zarr"
    if out_path.exists() and not cfg.overwrite:
        raise SystemExit(f"{out_path} exists; pass --overwrite to replace.")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg.output_dir / "tokfun.zarr.tmp"
    if tmp_path.exists():
        import shutil

        shutil.rmtree(tmp_path)
    root, be = _create_store(tmp_path, cfg, E)

    acc = {
        "cand_used": 0, "cand_cap": 0, "gold_total": 0, "gold_cap": 0,
        "placed": 0, "M_total": 0, "n_skipped": 0, "n_gold_over_D": 0,
        "n_gold_over_L": 0, "n_gold_over_C": 0, "T_total": 0, "max_slot": 0,
    }
    cand_counts_all: list[int] = []
    gold_lengths_all: list[int] = []
    drawn_per_tok = np.zeros(int(tokenizer_ids.max()) + 1, dtype=np.int64)  # by dataset id
    placed_per_tok = np.zeros(int(tokenizer_ids.max()) + 1, dtype=np.int64)  # realised
    drawn_per_lang = np.zeros(len(languages), dtype=np.int64)

    def _new_buf():
        return {
            name: np.zeros((be,) + root[name].shape[1:], dtype=root[name].dtype)
            for name in ARRAY_NAMES
        }

    # Filled blocks are written by a thread pool (disjoint chunk ranges, no locking)
    # while the main loop assembles the next one into a fresh buffer.
    n_writers = max(1, cfg.write_workers)
    writer_pool = ThreadPoolExecutor(max_workers=n_writers)
    inflight: deque[Future] = deque()
    max_inflight = 2 * n_writers

    buf = _new_buf()
    block_start = 0
    block_count = 0

    def _write_block(b, count, start, end):
        for name in b:
            root[name][start:end] = b[name][:count]

    def flush(end: int):
        nonlocal buf, block_start, block_count
        if block_count == 0:
            return
        while len(inflight) >= max_inflight:
            inflight.popleft().result()
        inflight.append(
            writer_pool.submit(_write_block, buf, block_count, block_start, end)
        )
        buf = _new_buf()
        block_start = end
        block_count = 0
        while inflight and inflight[0].done():
            inflight.popleft().result()

    num_tok = len(tokenizer_ids)
    G = min(cfg.num_groups, num_tok)
    print(f"Sharded build: {G} groups x {cfg.workers_per_group} workers "
          f"= {G * cfg.workers_per_group} processes ({num_tok / G:.1f} tokenizers/group)")
    results = _sharded_results(cfg, stream, cond, tokenizer_ids, e_lo, E)

    t_read = t_build = 0.0
    pbar = tqdm(total=E, desc="examples", unit="ex")
    try:
        for e, arrays, stats in results:
            assert e == block_start + block_count, (e, block_start + block_count)
            t_read += stats["t_read"]
            t_build += stats["t_build"]
            for name in buf:
                buf[name][block_count] = arrays[name]
            block_count += 1
            if block_count == be:
                flush(block_start + block_count)

            langs, lang_n = stats["drawn_langs"]
            tids, tid_n = stats["drawn_tids"]
            drawn_per_lang[langs] += lang_n
            drawn_per_tok[tids] += tid_n
            for tid, n_placed in stats["placed_per_tok"]:
                placed_per_tok[tid] += n_placed

            acc["cand_used"] += stats["cand_used_bytes"]
            acc["cand_cap"] += stats["cand_capacity"]
            acc["gold_total"] += stats["gold_total"]
            acc["gold_cap"] += stats["gold_capacity"]
            acc["placed"] += stats["placed"]
            acc["M_total"] += stats["M"]
            acc["n_skipped"] += stats["n_skipped"]
            acc["n_gold_over_D"] += stats["n_gold_over_D"]
            acc["n_gold_over_L"] += stats["n_gold_over_L"]
            acc["n_gold_over_C"] += stats["n_gold_over_C"]
            acc["T_total"] += stats["n_tokenizers"]
            acc["max_slot"] = max(acc["max_slot"], stats["max_slot"])
            cand_counts_all.extend(stats["per_tok_cand_counts"])
            gold_lengths_all.extend(stats["gold_lengths"])

            cand_pad = 1.0 - acc["cand_used"] / max(1, acc["cand_cap"])
            gold_len = acc["gold_total"] / max(1, acc["placed"])  # mean gold tokens/text
            fill = acc["placed"] / max(1, acc["M_total"])
            pbar.update(1)
            pbar.set_postfix(
                read=f"{t_read:.0f}s", build=f"{t_build:.0f}s",
                cand_pad=f"{cand_pad:.2f}", gold_len=f"{gold_len:.1f}",
                fill=f"{fill:.2f}", max_slot=acc["max_slot"],
                refresh=False,
            )
            if pbar.n % cfg.log_interval == 0 or pbar.n == E:
                pbar.write(
                    f"[{pbar.n}/{E}] read={t_read:.1f}s build={t_build:.1f}s "
                    f"cand_pad={cand_pad:.3f} gold_len={gold_len:.1f} "
                    f"fill(m/M)={fill:.3f} max_slot={acc['max_slot']} "
                    f"skipped={acc['n_skipped']} goldD_trunc={acc['n_gold_over_D']}"
                )
    except BaseException:
        writer_pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        pbar.close()
        results.close()  # shuts the workers down

    flush(block_start + block_count)
    while inflight:
        inflight.popleft().result()
    writer_pool.shutdown(wait=True)

    cand_counts = np.asarray(cand_counts_all) if cand_counts_all else np.zeros(1)
    gold_lengths = np.asarray(gold_lengths_all) if gold_lengths_all else np.zeros(1)
    cand_pad = 1.0 - acc["cand_used"] / max(1, acc["cand_cap"])
    gold_pad = 1.0 - acc["gold_total"] / max(1, acc["gold_cap"])
    fill = acc["placed"] / max(1, acc["M_total"])
    gold_row_underfill = 1.0 - fill
    print("\n=== summary ===")
    print(f"examples: {E}  texts placed: {acc['placed']:,} / {acc['M_total']:,} (fill {fill:.3f})")
    print(f"candidate (vocab) pad frac : {cand_pad:.4f}  (N*C={cfg.cand_rows * cfg.cand_row_bytes})")
    print(f"  distinct candidates / tokenizer: mean {cand_counts.mean():.1f}  max {int(cand_counts.max())}")
    print(f"  max slot id observed: {acc['max_slot']} (uint32 cap {SLOT_ID_LIMIT})")
    print(f"gold pad frac              : {gold_pad:.4f}  (M*D={cfg.texts_per_example * cfg.gold_len})")
    print(f"  gold length: mean {gold_lengths.mean():.1f}  max {int(gold_lengths.max())}  (D={cfg.gold_len})")
    print(f"  row-underfill frac (unplaced texts): {gold_row_underfill:.4f}")
    print(f"tokenizers / example: mean {acc['T_total'] / E:.1f}  (M={cfg.texts_per_example})")
    print(f"skipped (spans None): {acc['n_skipped']:,}  gold>D trunc: {acc['n_gold_over_D']:,}  gold>L stops: {acc['n_gold_over_L']:,}")

    drawn = drawn_per_tok[tokenizer_ids]
    share = drawn / max(1, drawn.sum())
    lang_share = drawn_per_lang / max(1, drawn_per_lang.sum())
    print(f"exposure: texts/tokenizer min {drawn.min():,} median {int(np.median(drawn)):,} "
          f"max {drawn.max():,}  (uniform would be {drawn.sum() // max(1, len(drawn)):,})")
    print(f"  tokenizer share max/mean ratio: {share.max() * len(share):.2f}  "
          f"zero-exposure tokenizers: {int((drawn == 0).sum())}")
    print(f"  language mix L1 drift from corpus q: {np.abs(lang_share - q).sum():.4f}")

    placed_t = placed_per_tok[tokenizer_ids]
    kept = placed_t.sum() / max(1, drawn.sum())
    p_share = placed_t / max(1, placed_t.sum())
    uniform = placed_t.sum() // max(1, len(placed_t))
    print(f"realised coverage: {placed_t.sum():,} / {drawn.sum():,} drawn texts kept "
          f"({kept:.3f}); {int((placed_t == 0).sum())} tokenizers got ZERO texts")
    print(f"  texts/tokenizer p1 {int(np.percentile(placed_t, 1)):,} "
          f"p50 {int(np.median(placed_t)):,} p99 {int(np.percentile(placed_t, 99)):,} "
          f"max {placed_t.max():,}  (uniform would be {uniform:,})")
    print(f"  disparity: max/mean {p_share.max() * len(p_share):.2f}, "
          f"p99/p1 {np.percentile(placed_t, 99) / max(1, np.percentile(placed_t, 1)):.2f}, "
          f"top-10% hold {np.sort(p_share)[::-1][: max(1, len(p_share) // 10)].sum():.3f} of texts")
    never_placed = int(((drawn > 0) & (placed_t == 0)).sum())
    if never_placed:
        print(f"  WARNING: {never_placed} tokenizers were drawn but never placed")

    np.savez(
        cfg.output_dir / "tokfun_stats.npz",
        config=np.array(str(asdict(cfg))),
        cand_pad_frac=cand_pad,
        gold_pad_frac=gold_pad,
        fill=fill,
        max_slot=acc["max_slot"],
        cand_counts=cand_counts,
        gold_lengths=gold_lengths,
        drawn_per_tokenizer=drawn_per_tok,
        placed_per_tokenizer=placed_per_tok,
        drawn_per_language=drawn_per_lang,
        languages=np.array(languages),
        language_q=q,
    )
    root.attrs.update({
        "tokenizer_ids": [int(t) for t in tokenizer_ids],
        "languages": list(languages),
        "language_q": [float(x) for x in q],
        "coupling_temperature": cfg.coupling_temperature,
        "languages_per_example": cfg.languages_per_example,
        "drawn_per_tokenizer": [int(x) for x in drawn_per_tok],
        "placed_per_tokenizer": [int(x) for x in placed_per_tok],
    })

    if out_path.exists():
        import shutil

        shutil.rmtree(out_path)
    os.replace(tmp_path, out_path)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main(tyro.cli(Config))
