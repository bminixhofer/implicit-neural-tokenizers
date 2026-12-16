"""Loader for the tok-function store `tokfun.zarr` (layout: scripts/prepare_tokfun_zarr.py).

Each example is a chain-packed candidate pool plus per-text gold paths. A candidate
is identified by the flat position of its last byte, `slot = row*C + pos`, so the
trunk's per-position readout needs no gather. Edges are rebuilt by rust membership
of each tokenizer's candidates against its texts.

`reconstruct_example` returns numpy arrays with static shapes:
  pool_bytes/pool_segment_ids/pool_position_ids [N, 1, C] int32 (positions restart
    per chain, so `pool_position_ids + 1` at a slot is that token's byte length)
  pool_tokenizer_ids [N]
  row_of_edge, edge_eb, edge_dm, edge_slot  flat edge CSR
  text_len [M]; gold_slot [M, D] (-1 pad); gold_valid [M, D]; gold_ends [M, D]
  (exclusive, 0 pad); longest_slot [M, maxlen+1]; n_texts
"""

from __future__ import annotations

import numpy as np

UNFILLED = 0xFFFF
FORMAT_VERSION = 3
ROW_PERM_SEED = 20260810


def row_permutation(M):
    """`(perm, inv)`: new row p holds old row perm[p]; old row r lands at inv[r]."""
    perm = np.random.default_rng(ROW_PERM_SEED).permutation(M)
    inv = np.empty(M, np.int64)
    inv[perm] = np.arange(M)
    return perm, inv


def _region_rows(lo, hi, C):
    """Row range [r0, r1] (inclusive) covered by flat span [lo, hi)."""
    r0 = lo // C
    r1 = (hi - 1) // C
    return r0, r1


def _ragged_gather(flat_src, starts, lengths):
    """Concatenate flat_src[s : s + l] over the (start, length) pairs, in order."""
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, dtype=flat_src.dtype)
    out_off = np.cumsum(lengths) - lengths
    return flat_src[np.repeat(starts - out_off, lengths) + np.arange(total)]


def _unpack_pool(seg_bits, end_bits, row_used, tok_offsets, T, C):
    """Rebuild the pool layout from its bit packing.

    `seg_bits` marks chain starts, `end_bits` candidate ends, `row_used` the valid
    prefix of each row. Returns seg_ids [N, C] (1-based chain id, 0 = pad),
    pos_ids [N, C] (offset within the chain), row_owner [N] (batch tokenizer, -1
    = none) and the candidates (flat last-byte index, length, owner) in row-major,
    i.e. slot, order.
    """
    N = row_used.shape[0]
    cols = np.arange(C, dtype=np.int64)
    valid = cols[None, :] < row_used[:, None].astype(np.int64)
    segs = np.unpackbits(seg_bits, axis=1, count=C).astype(bool) & valid
    ends = np.unpackbits(end_bits, axis=1, count=C).astype(bool) & valid

    seg_ids = np.cumsum(segs, axis=1, dtype=np.int64) * valid
    start_of = np.maximum.accumulate(np.where(segs, cols[None, :], 0), axis=1)
    pos_ids = (cols[None, :] - start_of) * valid

    row_owner = np.full(N, -1, dtype=np.int64)
    for br in range(T):
        lo, hi = int(tok_offsets[br, 0]), int(tok_offsets[br, 1])
        if lo < 0 or hi <= lo:
            continue
        r0, r1 = _region_rows(lo, hi, C)
        row_owner[r0 : r1 + 1] = br

    cand_row, cand_col = np.nonzero(ends)  # row-major == slot order
    cand_flat = cand_row * C + cand_col
    cand_len = pos_ids[cand_row, cand_col] + 1
    return seg_ids, pos_ids, row_owner, cand_flat, cand_len, row_owner[cand_row]


def _token_arrays_flat(flat_bytes, src_starts, lengths):
    """Length-sorted (token_bytes [K, maxdepth] u8, lengths, order, lengths) for rust
    membership; `order[k]` is the candidate index of the k-th token. Sorting only
    makes membership's per-length hash tables cache-friendly."""
    order = np.argsort(lengths, kind="stable")
    lens_sorted = lengths[order]
    maxdepth = int(lens_sorted.max())
    K = lengths.shape[0]
    tb = np.zeros((K, maxdepth), dtype=np.uint8)
    rows = np.repeat(np.arange(K), lens_sorted)
    cols = np.arange(int(lens_sorted.sum())) - np.repeat(
        np.cumsum(lens_sorted) - lens_sorted, lens_sorted
    )
    tb[rows, cols] = _ragged_gather(flat_bytes, src_starts[order], lens_sorted)
    return tb, lens_sorted, order, lens_sorted


def longest_slot_from_edges(row, eb, dm, slot, M, N):
    """`[M, N + 1] int32`: per boundary, the slot of the longest edge ending there
    (ties -> smallest slot; -1 = none)."""
    longest = np.full((M, N + 1), -1, dtype=np.int32)
    if row.size:
        bnd = eb + 1
        order = np.lexsort((slot, -dm, bnd, row))
        r_s, b_s, s_s = row[order], bnd[order], slot[order]
        first = np.ones(r_s.size, dtype=bool)
        first[1:] = (r_s[1:] != r_s[:-1]) | (b_s[1:] != b_s[:-1])
        longest[r_s[first], b_s[first]] = s_s[first]
    return longest


def reconstruct_example(ex, L, max_text_bytes=0, want_longest=False):
    """Reconstruct one example's CRF batch from its stored arrays `ex`.

    `max_text_bytes` > 0 drops each row's tail gold tokens so its text fits (the
    device CRF chain length). `want_longest` (needs max_text_bytes) also returns
    `longest_slot [M, max_text_bytes + 1]`.
    """
    import rust_utils

    packed_bytes = np.ascontiguousarray(ex["packed_bytes"])   # [N, C] u1
    row_used = np.asarray(ex["row_used"])                     # [N] u2
    tok_offsets = ex["tok_offsets"]                           # [M, 2] i8
    tok_real_ids = ex["tok_real_ids"]                         # [M] i4
    gold_paths = ex["gold_paths"]                             # [M, D] u4
    gold_tok_index = ex["gold_tok_index"]                     # [M] u2
    T = int(ex["n_tokenizers"])
    N, C = packed_bytes.shape
    M = gold_paths.shape[0]
    flat_bytes = packed_bytes.reshape(-1)

    seg_ids, pos_ids, row_owner, cand_flat, cand_len, cand_br = _unpack_pool(
        ex["seg_bits"], ex["end_bits"], row_used, tok_offsets, T, C
    )
    pool_tok = np.where(row_owner >= 0, tok_real_ids[row_owner], 0).astype(np.int32)
    cand_src = cand_flat - cand_len + 1  # candidate bytes live in the pool itself
    # A tokenizer's candidates are one contiguous slice; gold_paths holds 1-based
    # indices into it.
    assert cand_br.size == 0 or (np.diff(cand_br) >= 0).all(), "regions not row-ordered"
    region_lo = np.searchsorted(cand_br, np.arange(T + 1))
    if cand_flat.size == 0:
        # No texts: a sentinel keeps the gathers below well defined.
        cand_flat = cand_src = cand_len = np.zeros(1, dtype=np.int64)
        gold_paths = np.zeros_like(gold_paths)

    br_of_text = gold_tok_index.astype(np.int64)
    has_tok = br_of_text != UNFILLED
    gold_valid = (gold_paths > 0) & has_tok[:, None]
    # local slot v -> index into the flat candidate table
    k_index = np.where(
        gold_valid, region_lo[np.where(has_tok, br_of_text, 0)][:, None] + gold_paths - 1, 0
    )
    gold_len = np.where(gold_valid, cand_len[k_index], 0)
    # The text is the concatenation of its gold tokens.
    gold_ends = np.cumsum(gold_len, axis=1)
    if max_text_bytes > 0:
        gold_valid &= gold_ends <= max_text_bytes
        gold_len = np.where(gold_valid, gold_len, 0)
        gold_ends = np.cumsum(gold_len, axis=1)
    gold_slot = np.where(gold_valid, cand_flat[k_index], -1).astype(np.int32)
    gold_ends = (gold_ends * gold_valid).astype(np.int32)
    text_len = gold_len.sum(axis=1).astype(np.int32)

    sel = gold_valid.ravel()
    text_bytes = _ragged_gather(flat_bytes, cand_src[k_index].ravel()[sel], gold_len.ravel()[sel])
    text_off = np.cumsum(text_len, dtype=np.int64) - text_len

    # Edges: rust membership of each tokenizer's rows against its candidate set.
    row_e, eb_e, dm_e, slot_e = [], [], [], []
    rows_by_tok: dict[int, list] = {}
    for i in np.flatnonzero(text_len > 0):
        rows_by_tok.setdefault(int(br_of_text[i]), []).append(int(i))
    for br, rows in rows_by_tok.items():
        lo_k, hi_k = int(region_lo[br]), int(region_lo[br + 1])
        tb, tlens, order, _ = _token_arrays_flat(
            flat_bytes, cand_src[lo_k:hi_k], cand_len[lo_k:hi_k]
        )
        tlens = tlens.astype(np.int32)
        flats_sorted = cand_flat[lo_k:hi_k][order]      # tid -> flat slot
        maxlen = int(text_len[rows].max())
        tbat = np.zeros((len(rows), maxlen), dtype=np.uint8)
        tlen = text_len[rows].astype(np.int32)
        for j, i in enumerate(rows):
            o, n = int(text_off[i]), int(text_len[i])
            tbat[j, :n] = text_bytes[o : o + n]
        m_idx, eb, dm, tid = rust_utils.membership_edges_batch(
            tbat, tlen, tb, tlens, hi_k - lo_k, maxlen, L
        )
        if m_idx.size:
            rows_arr = np.asarray(rows, dtype=np.int64)
            row_e.append(rows_arr[m_idx])
            eb_e.append(eb)
            dm_e.append(dm)
            slot_e.append(flats_sorted[tid])

    def _cat(parts, dtype=np.int32):
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)

    out = {
        "pool_bytes": packed_bytes.astype(np.int32)[:, None, :],       # [N,1,C]
        "pool_segment_ids": seg_ids.astype(np.int32)[:, None, :],      # [N,1,C]
        "pool_position_ids": pos_ids.astype(np.int32)[:, None, :],     # [N,1,C]
        "pool_tokenizer_ids": pool_tok,                                # [N]
        "row_of_edge": _cat(row_e),
        "edge_eb": _cat(eb_e),
        "edge_dm": _cat(dm_e),
        "edge_slot": _cat(slot_e),
        "text_len": text_len,                                          # [M]
        "gold_slot": gold_slot,                                        # [M,D]
        "gold_valid": gold_valid,                                      # [M,D]
        "gold_ends": gold_ends,                                        # [M,D] host-only (metric)
        "n_texts": int(ex["n_texts"]),
    }
    if want_longest:
        assert max_text_bytes > 0, "want_longest requires max_text_bytes"
        out["longest_slot"] = longest_slot_from_edges(
            _cat(row_e, np.int64), _cat(eb_e, np.int64), _cat(dm_e, np.int64),
            _cat(slot_e, np.int64), M, max_text_bytes,
        )

    # Rows arrive blocked by language and the device CRF shards contiguous row
    # blocks, so scatter them to balance edge counts across shards. Fixed seed:
    # every host of a pod must produce the same batch.
    perm, inv = row_permutation(M)
    out["row_of_edge"] = inv[out["row_of_edge"]].astype(np.int32)
    for key in ("text_len", "gold_slot", "gold_valid", "gold_ends", "longest_slot"):
        if key in out:
            out[key] = out[key][perm]
    return out


_EX_KEYS = ("packed_bytes", "seg_bits", "end_bits", "row_used", "tok_offsets",
            "tok_real_ids", "gold_paths", "gold_tok_index", "n_texts", "n_tokenizers")


def open_tokfun_stores(data_dir):
    """Open a store, a directory holding tokfun.zarr, or a comma-separated list
    of either (shards of one build, which must agree on batch shapes)."""
    import os
    import zarr

    roots = []
    for part in str(data_dir).split(","):
        part = part.strip()
        if not part:
            continue
        path = part if part.endswith(".zarr") else os.path.join(part, "tokfun.zarr")
        root = zarr.open_group(path, mode="r")
        version = int(root.attrs.get("format_version", 0))
        if version != FORMAT_VERSION:
            raise ValueError(
                f"{path} is tokfun format v{version}, this loader reads v{FORMAT_VERSION} "
                "(chain-packed pool); rebuild it with scripts/prepare_tokfun_zarr.py."
            )
        roots.append(root)
    if not roots:
        raise ValueError(f"no tokfun store in {data_dir!r}")
    shared_keys = ("M", "N", "C", "D", "L", "tokenizers_dataset", "tokenizers_split")
    first = {k: roots[0].attrs[k] for k in shared_keys}
    for root in roots[1:]:
        other = {k: root.attrs[k] for k in shared_keys}
        if other != first:
            raise ValueError(f"tokfun shards disagree: {first} vs {other}")
    return roots, first


def block_plan(sizes, block, worker_id, num_workers):
    """Chunk-aligned `(shard, lo, hi)` blocks of this worker, striped across
    workers. `worker_id` is within-host: every pod process walks the same plan."""
    blocks = [(s, lo, min(lo + block, n))
              for s, n in enumerate(sizes) for lo in range(0, n, block)]
    mine = blocks[worker_id::num_workers]
    return mine if mine else blocks


def tokfun_worker_fn(input_queue, output_queue, shutdown_event, worker_id,
                     num_workers, data_dir, config, start_step=0):
    """Push reconstructed CRF batches from this worker's blocks of the store.

    Reads a whole zarr chunk at a time (a readahead thread fetches the next) and
    shuffles within it. The output stream is a pure function of (config.seed,
    worker_id, num_workers, start_step, store), which the replicated pod batch
    relies on; `start_step` replays the block walk (indices only) to where an
    uninterrupted run would be.
    """
    import queue as _queue
    import threading

    roots, shapes = open_tokfun_stores(data_dir)
    L = int(shapes["L"])
    arrs = [{k: root[k] for k in _EX_KEYS} for root in roots]
    sizes = [int(root["n_texts"].shape[0]) for root in roots]
    block = max(int(a.chunks[0]) for a in arrs[0].values())
    plan = block_plan(sizes, block, worker_id, num_workers)

    # train.py drains the workers round-robin, so this worker has emitted the
    # draws in range(worker_id, start_step, num_workers); replay both rngs past them.
    fetch_rng = np.random.default_rng(config.seed + worker_id)
    shuf = np.random.default_rng(config.seed + 9973 * (worker_id + 1))
    order = fetch_rng.permutation(len(plan))
    order_pos = 0
    skip = len(range(worker_id, start_step, num_workers))
    while True:
        if order_pos == len(order):
            order = fetch_rng.permutation(len(plan))
            order_pos = 0
        _s, _lo, _hi = plan[int(order[order_pos])]
        block_perm = shuf.permutation(_hi - _lo)
        if skip < _hi - _lo:
            block_offset = skip
            break
        skip -= _hi - _lo
        order_pos += 1

    max_text_bytes = int(config.tok_function.maxlen)
    blocks: _queue.Queue = _queue.Queue(maxsize=1)

    def fetch():
        rng, this_order, pos = fetch_rng, order, order_pos
        while not shutdown_event.is_set():
            for i in this_order[pos:]:
                s, lo, hi = plan[int(i)]
                blk = {k: arrs[s][k][lo:hi] for k in _EX_KEYS}
                while not shutdown_event.is_set():
                    try:
                        blocks.put(blk, timeout=1)
                        break
                    except _queue.Full:
                        continue
                blk = None  # don't pin a ~300MB block
                if shutdown_event.is_set():
                    return
            this_order, pos = rng.permutation(len(plan)), 0

    threading.Thread(target=fetch, daemon=True).start()

    while not shutdown_event.is_set():
        try:
            blk = blocks.get(timeout=1)
        except _queue.Empty:
            continue
        if block_perm is not None:
            perm, block_perm = block_perm[block_offset:], None  # resume block
        else:
            perm = shuf.permutation(blk["n_texts"].shape[0])
        for i in perm:
            if shutdown_event.is_set():
                break
            ex = {k: blk[k][int(i)] for k in _EX_KEYS}
            out = reconstruct_example(ex, L, max_text_bytes=max_text_bytes,
                                      want_longest=True)
            while not shutdown_event.is_set():
                try:
                    output_queue.put(out, timeout=1)
                    break
                except _queue.Full:
                    continue
        del blk
