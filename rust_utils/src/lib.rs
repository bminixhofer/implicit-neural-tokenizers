#![warn(clippy::all)]
#![allow(clippy::upper_case_acronyms)]
// Many false positives with pyo3 it seems &str, and &PyAny get flagged
#![allow(clippy::borrow_deref_ref)]

use rand::rngs::StdRng;
use rand::SeedableRng;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// Mirror of `int.utils.LARGE_NEGATIVE` (used as the max-plus "-inf").
const LARGE_NEGATIVE: f32 = -10_000_000.0;

#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut value = 0u64;
        for (shift, &byte) in bytes.iter().take(8).enumerate() {
            value |= (byte as u64) << (shift * 8);
        }
        self.0 = value;
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

type U64HashMap<V> = HashMap<u64, V, BuildHasherDefault<IdentityHasher>>;

#[inline(always)]
fn fnv1a_extend(hash: u64, byte: u8) -> u64 {
    (hash ^ byte as u64).wrapping_mul(0x100000001b3)
}

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

struct TrieNode {
    children: HashMap<u8, u32>,
    token_id: i32, // -1 = not a terminal
}

pub struct MaxMatcher {
    nodes: Vec<TrieNode>,
}

impl MaxMatcher {
    fn new(vocab: Vec<(Vec<u8>, u32)>) -> Self {
        let mut nodes: Vec<TrieNode> = vec![TrieNode {
            children: HashMap::new(),
            token_id: -1,
        }];
        for (bytes, id) in vocab {
            let mut idx: u32 = 0;
            for &b in &bytes {
                let next = nodes[idx as usize].children.get(&b).copied();
                idx = match next {
                    Some(n) => n,
                    None => {
                        let new_idx = nodes.len() as u32;
                        nodes.push(TrieNode {
                            children: HashMap::new(),
                            token_id: -1,
                        });
                        nodes[idx as usize].children.insert(b, new_idx);
                        new_idx
                    }
                };
            }
            nodes[idx as usize].token_id = id as i32;
        }
        MaxMatcher { nodes }
    }

    /// Greedy longest-prefix match over `bytes[..len]`. Writes up to
    /// `out.len()` token ids; trailing slots remain as written by the caller
    /// (caller pre-zeros). Returns the number of emitted tokens.
    /// Returns `(emitted_pieces, consumed_bytes)`. `consumed < len` means the
    /// token did not fit in `out.len()` pieces, so the hypernet only ever sees
    /// the covered prefix -- silent truncation the caller should surface.
    fn match_row(&self, bytes: &[u8], len: usize, out: &mut [i32]) -> (u32, usize) {
        let out_len = out.len();
        let mut pos = 0usize;
        let mut emitted = 0usize;
        while pos < len && emitted < out_len {
            let mut node: u32 = 0;
            let mut best_id: i32 = -1;
            let mut best_len: usize = 0;
            let mut k: usize = 0;
            while pos + k < len {
                let b = bytes[pos + k];
                match self.nodes[node as usize].children.get(&b).copied() {
                    Some(next) => {
                        node = next;
                        k += 1;
                        let tid = self.nodes[node as usize].token_id;
                        if tid >= 0 {
                            best_id = tid;
                            best_len = k;
                        }
                    }
                    None => break,
                }
            }
            if best_len == 0 {
                // No match — byte-fallback should prevent this. Skip 1 to
                // avoid an infinite loop in pathological inputs.
                pos += 1;
                continue;
            }
            out[emitted] = best_id;
            emitted += 1;
            pos += best_len;
        }
        (emitted as u32, pos)
    }
}

#[pyclass(name = "MaxMatcher")]
pub struct PyMaxMatcher {
    inner: Arc<MaxMatcher>,
}

#[pymethods]
impl PyMaxMatcher {
    #[new]
    fn new(vocab: Vec<(Vec<u8>, u32)>) -> Self {
        PyMaxMatcher {
            inner: Arc::new(MaxMatcher::new(vocab)),
        }
    }

    /// Batched MaxMatch.
    ///
    /// Args:
    ///   byte_ids: [V, S_bytes] uint8
    ///   lens:     [V] uint32 (number of valid bytes per row)
    ///   out_len:  output slots per row
    ///
    /// Returns:
    ///   out_ids:  [V, out_len] int32 (zero-padded)
    ///   out_lens: [V] uint32 (number of emitted tokens per row)
    fn match_batch<'py>(
        &self,
        py: Python<'py>,
        byte_ids: PyReadonlyArray2<'py, u8>,
        lens: PyReadonlyArray1<'py, u32>,
        out_len: usize,
    ) -> PyResult<(&'py PyArray2<i32>, &'py PyArray1<u32>)> {
        if out_len == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "out_len must be > 0",
            ));
        }

        let bytes_view = byte_ids.as_array();
        let lens_view = lens.as_array();
        let v = bytes_view.shape()[0];
        let s = bytes_view.shape()[1];
        if lens_view.shape()[0] != v {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "lens length must equal byte_ids.shape[0]",
            ));
        }

        let bytes_slice = byte_ids.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("byte_ids must be C-contiguous")
        })?;
        let lens_slice = lens.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("lens must be C-contiguous")
        })?;
        let matcher = Arc::clone(&self.inner);

        let (out_ids_flat, out_lens_flat) = py.allow_threads(|| {
            let mut out_ids: Vec<i32> = vec![0; v * out_len];
            let mut out_lens: Vec<u32> = vec![0; v];
            out_ids
                .par_chunks_mut(out_len)
                .zip(out_lens.par_iter_mut())
                .enumerate()
                .for_each(|(row, (out_row, out_len_ref))| {
                    let row_bytes = &bytes_slice[row * s..(row + 1) * s];
                    let len = lens_slice[row].min(s as u32) as usize;
                    *out_len_ref = matcher.match_row(row_bytes, len, out_row).0;
                });
            (out_ids, out_lens)
        });

        let out_ids_arr =
            numpy::ndarray::Array2::from_shape_vec((v, out_len), out_ids_flat)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok((
            out_ids_arr.into_pyarray(py),
            out_lens_flat.into_pyarray(py),
        ))

    }

    /// Batched MaxMatch into a DENSE `[vocab_size, out_len]` layout.
    ///
    /// The input for `zett.model.HashHypernet`, which has no attention and so
    /// needs no packing. Per-slot semantics (`valid_slot`, `token_byte_len`,
    /// truncation) are those of `match_batch`.
    fn match_dense_batch<'py>(
        &self,
        py: Python<'py>,
        byte_ids: PyReadonlyArray2<'py, u8>,
        lens: PyReadonlyArray1<'py, u32>,
        out_len: usize,
        vocab_size: usize,
    ) -> PyResult<&'py PyDict> {
        if out_len == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "out_len must be > 0",
            ));
        }

        let bytes_view = byte_ids.as_array();
        let lens_view = lens.as_array();
        let rows = bytes_view.shape()[0];
        let s = bytes_view.shape()[1];
        if lens_view.shape()[0] < rows.min(vocab_size) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "lens length must cover min(byte_ids.shape[0], vocab_size)",
            ));
        }

        let bytes_slice = byte_ids.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("byte_ids must be C-contiguous")
        })?;
        let lens_slice = lens.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("lens must be C-contiguous")
        })?;
        let matcher = Arc::clone(&self.inner);

        let (hn_ids, hn_mask, valid_slot, token_byte_len, n_considered, n_truncated) =
            py.allow_threads(|| {
                let n_rows = rows.min(vocab_size).min(lens_slice.len());
                let mut hn_ids = vec![0i32; vocab_size * out_len];
                let mut hn_mask = vec![false; vocab_size * out_len];
                let mut valid_slot = vec![false; vocab_size];
                let mut token_byte_len = vec![0i32; vocab_size];
                let mut truncated = vec![false; vocab_size];

                hn_ids[..n_rows * out_len]
                    .par_chunks_mut(out_len)
                    .zip(hn_mask[..n_rows * out_len].par_chunks_mut(out_len))
                    .zip(valid_slot[..n_rows].par_iter_mut())
                    .zip(token_byte_len[..n_rows].par_iter_mut())
                    .zip(truncated[..n_rows].par_iter_mut())
                    .enumerate()
                    .for_each(
                        |(vocab_id, ((((id_row, mask_row), valid_ref), byte_len_ref), trunc_ref))| {
                            let byte_len = (lens_slice[vocab_id] as usize).min(s);
                            if byte_len == 0 {
                                return;
                            }
                            let row_start = vocab_id * s;
                            let row_bytes = &bytes_slice[row_start..row_start + s];
                            let (emitted, consumed) =
                                matcher.match_row(row_bytes, byte_len, id_row);
                            let emitted = (emitted as usize).min(out_len);
                            if emitted == 0 {
                                return;
                            }
                            for slot in mask_row[..emitted].iter_mut() {
                                *slot = true;
                            }
                            *valid_ref = true;
                            *byte_len_ref = byte_len as i32;
                            *trunc_ref = consumed < byte_len;
                        },
                    );

                let n_considered = valid_slot.iter().filter(|&&v| v).count() as i32;
                let n_truncated = truncated.iter().filter(|&&t| t).count() as i32;
                (hn_ids, hn_mask, valid_slot, token_byte_len, n_considered, n_truncated)
            });

        let hn_ids_arr = numpy::ndarray::Array2::from_shape_vec((vocab_size, out_len), hn_ids)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let hn_mask_arr = numpy::ndarray::Array2::from_shape_vec((vocab_size, out_len), hn_mask)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

        let dict = PyDict::new(py);
        dict.set_item("hn_ids", hn_ids_arr.into_pyarray(py))?;
        dict.set_item("hn_mask", hn_mask_arr.into_pyarray(py))?;
        dict.set_item("valid_slot", valid_slot.into_pyarray(py))?;
        dict.set_item("token_byte_len", token_byte_len.into_pyarray(py))?;
        dict.set_item(
            "pack_n_considered",
            numpy::ndarray::arr0(n_considered).into_pyarray(py),
        )?;
        dict.set_item(
            "pack_n_truncated",
            numpy::ndarray::arr0(n_truncated).into_pyarray(py),
        )?;
        Ok(dict)
    }
}

/// Numerically stable log-sum-exp of two values.
#[inline(always)]
fn logsumexp2(a: f32, b: f32) -> f32 {
    if a == LARGE_NEGATIVE { return b; }
    if b == LARGE_NEGATIVE { return a; }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// Find discovered-vocabulary occurrences directly in Rust.
///
/// A hash table is built once per token length, then text rows are scanned in
/// parallel. Hash hits are always verified byte-for-byte, so collisions cannot
/// change the result. Returned arrays use the same `(m_idx, eb, dm, tid)`
/// contract as `int.host_decode._membership_edges_searchsorted`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn membership_edges_batch<'py>(
    py: Python<'py>,
    text_bytes: PyReadonlyArray2<'py, u8>,
    text_len: PyReadonlyArray1<'py, i32>,
    token_bytes: PyReadonlyArray2<'py, u8>,
    token_lengths: PyReadonlyArray1<'py, i32>,
    total_tokens: usize,
    n: usize,
    l: usize,
) -> PyResult<(
    &'py PyArray1<i32>,
    &'py PyArray1<i32>,
    &'py PyArray1<i32>,
    &'py PyArray1<i32>,
)> {
    let text = text_bytes.as_array();
    let tokens = token_bytes.as_array();
    let b = text.shape()[0];
    let maxlen = text.shape()[1];
    let token_width = tokens.shape()[1];
    if text_len.as_array().len() != b {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "text_len must have one entry per text row",
        ));
    }
    if total_tokens > tokens.shape()[0] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "total_tokens exceeds token_bytes rows",
        ));
    }
    if token_lengths.as_array().len() < total_tokens {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "token_lengths must have one entry per token",
        ));
    }

    let text_f: Vec<u8> = text.iter().copied().collect();
    let text_len_f: Vec<i32> = text_len.as_array().iter().copied().collect();
    let token_f: Vec<u8> = tokens.iter().copied().collect();
    let lengths_f: Vec<i32> = token_lengths.as_array().iter().copied().collect();

    let result = py.allow_threads(move || {
        let max_ell = token_width.min(l).min(maxlen).min(n);
        let mut tables: Vec<U64HashMap<Vec<i32>>> =
            (0..=max_ell).map(|_| U64HashMap::default()).collect();
        // Bucket by each token's own length (ids are not length-sorted: specials
        // come first); tokens longer than the band are unmatchable.
        for tid in 0..total_tokens {
            let ell = lengths_f[tid].max(0) as usize;
            if ell == 0 || ell > max_ell {
                continue;
            }
            let row = &token_f[tid * token_width..(tid + 1) * token_width];
            let mut hash = 0xcbf29ce484222325u64;
            for &byte in &row[..ell] {
                hash = fnv1a_extend(hash, byte);
            }
            tables[ell].entry(hash).or_default().push(tid as i32);
        }

        let rows: Vec<Vec<(i32, i32, i32, i32)>> = (0..b)
            .into_par_iter()
            .map(|bi| {
                let row = &text_f[bi * maxlen..(bi + 1) * maxlen];
                let tl = (text_len_f[bi].max(0) as usize).min(maxlen).min(n);
                let mut edges = Vec::with_capacity(tl * 2);
                for start in 0..tl {
                    let stop_ell = max_ell.min(tl - start).min(n - start);
                    let mut hash = 0xcbf29ce484222325u64;
                    for ell in 1..=stop_ell {
                        hash = fnv1a_extend(hash, row[start + ell - 1]);
                        if let Some(candidates) = tables[ell].get(&hash) {
                            for &tid in candidates {
                                let tok_start = tid as usize * token_width;
                                if token_f[tok_start..tok_start + ell]
                                    == row[start..start + ell]
                                {
                                    edges.push((
                                        bi as i32,
                                        (start + ell - 1) as i32,
                                        (ell - 1) as i32,
                                        tid,
                                    ));
                                    break;
                                }
                            }
                        }
                    }
                }
                edges
            })
            .collect();

        let edge_count: usize = rows.iter().map(Vec::len).sum();
        let mut m_idx = Vec::with_capacity(edge_count);
        let mut eb = Vec::with_capacity(edge_count);
        let mut dm = Vec::with_capacity(edge_count);
        let mut tid = Vec::with_capacity(edge_count);
        for row in rows {
            for (m, e, d, t) in row {
                m_idx.push(m);
                eb.push(e);
                dm.push(d);
                tid.push(t);
            }
        }
        (m_idx, eb, dm, tid)
    });

    Ok((
        result.0.into_pyarray(py),
        result.1.into_pyarray(py),
        result.2.into_pyarray(py),
        result.3.into_pyarray(py),
    ))
}

/// Unigram(+context) id-emitting semi-Markov CRF decode (psi-on-the-fly +
/// max-plus Viterbi / FFBS + id emit). The edge potential is per token TYPE,
/// optionally locally conditioned:
/// `psi(edge) = token_scores[tid] + dot(u[tid], v[row, eb-dm])` (context term
/// only when d > 0; pass `u [S,0]` / `v [B,0,0]` for context-free). `v`'s P dim
/// must cover every text_len. Membership is passed in as the compact real-edge
/// list `(m_idx, eb, dm, tid)`; the dense `[B,N,L]` band is never materialized.
/// Bands are evaluated in ascending `dm` order with a strict `>` so ties
/// resolve to the smallest `dm`, matching numpy `argmax`. Texts decode in
/// parallel with rayon and the GIL released; `seed` seeds a per-text RNG
/// (xor'd with batch index). Bit-exact vs the numpy reference
/// (int/tests/host_decode_reference.py).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn crf_decode_batch_unigram<'py>(
    py: Python<'py>,
    token_scores: PyReadonlyArray1<'py, f32>, // [S]
    u: PyReadonlyArray2<'py, f32>,            // [S, d] (d = 0 -> context off)
    v: PyReadonlyArray3<'py, f32>,            // [B, P, d]
    text_len: PyReadonlyArray1<'py, i32>,     // [B]
    m_idx: PyReadonlyArray1<'py, i32>,        // [E]
    eb: PyReadonlyArray1<'py, i32>,           // [E]
    dm: PyReadonlyArray1<'py, i32>,           // [E]
    tid: PyReadonlyArray1<'py, i32>,          // [E] token type id (indexes scores/u)
    n: usize,
    max_block_size: usize,
    vocab_size: i32,
    temperature: f32,
    seed: u64,
    truncate_left: bool,
) -> PyResult<(&'py PyArray2<i32>, &'py PyArray2<bool>)> {
    let b = text_len.as_array().len();
    let s_n = token_scores.as_array().len();
    let (su, cd) = u.as_array().dim();
    let (bv, pv, dv) = v.as_array().dim();
    if su != s_n || (cd > 0 && (bv != b || dv != cd)) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "u must be [S,d]; v must be [B,P,d] with matching d when d > 0",
        ));
    }
    let scores_f: Vec<f32> = token_scores.as_array().iter().copied().collect();
    let u_f: Vec<f32> = match u.as_slice() {
        Ok(sl) => sl.to_vec(),
        Err(_) => u.as_array().iter().copied().collect(),
    };
    let v_f: Vec<f32> = match v.as_slice() {
        Ok(sl) => sl.to_vec(),
        Err(_) => v.as_array().iter().copied().collect(),
    };
    let text_len_f: Vec<i32> = text_len.as_array().iter().copied().collect();
    if cd > 0 && text_len_f.iter().any(|&t| (t.max(0) as usize).min(n) > pv) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "text_len exceeds v's P dimension",
        ));
    }
    if tid.as_array().iter().any(|&t| t < 0 || t as usize >= s_n) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tid out of range of token_scores",
        ));
    }

    let mut edges: Vec<(i32, i32, i32, i32)> = m_idx
        .as_array()
        .iter()
        .zip(eb.as_array().iter())
        .zip(dm.as_array().iter())
        .zip(tid.as_array().iter())
        .map(|(((&m, &e), &d), &t)| (m, e, d, t))
        .collect();

    let result: Result<(Vec<i32>, Vec<bool>), String> = py.allow_threads(move || {
        // Sort edges by (text, eb, dm) so bands are ascending per end node (ties
        // resolve to the smallest dm via strict `>`, matching numpy argmax).
        edges.sort_unstable_by(|x, y| (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2)));
        let mut start = vec![0usize; b + 1];
        for &(m, ..) in &edges {
            start[m as usize + 1] += 1;
        }
        for i in 0..b {
            start[i + 1] += start[i];
        }

        let mut out_ids = vec![0i32; b * max_block_size];
        let mut out_mask = vec![false; b * max_block_size];

        let res: Result<(), String> = out_ids
            .par_chunks_mut(max_block_size)
            .zip(out_mask.par_chunks_mut(max_block_size))
            .enumerate()
            .try_for_each(|(bi, (ids_row, mask_row))| {
                let tl = (text_len_f[bi].max(0) as usize).min(n);
                let edges_b = &edges[start[bi]..start[bi + 1]];
                let vr = if cd > 0 {
                    &v_f[bi * pv * cd..(bi + 1) * pv * cd]
                } else {
                    &[][..]
                };

                // psi for the edge (eb_, dm_, tid_): per-type score + context term
                // read at the token's START byte s = eb_ - dm_.
                let psi = |eb_: usize, dm_: usize, tid_: i32| -> f32 {
                    let t = tid_ as usize;
                    let mut p = scores_f[t];
                    if cd > 0 {
                        let s = (eb_ - dm_) * cd;
                        p += dot(&u_f[t * cd..t * cd + cd], &vr[s..s + cd]);
                    }
                    p
                };

                // Per-eb edge lists (used by both Viterbi and FFBS), dm ascending.
                let mut edges_by_eb: Vec<Vec<(usize, i32)>> = vec![vec![]; n];
                for &(_, eb_i, dm_i, tid_i) in edges_b {
                    let eb_ = eb_i as usize;
                    if eb_ < n {
                        edges_by_eb[eb_].push((dm_i as usize, tid_i));
                    }
                }

                let (boundary, chosen_tid_full) = if temperature > 0.0 {
                    // FFBS: logsumexp forward + Gumbel-max backward sampling.
                    use rand::Rng;
                    let mut rng_local = StdRng::seed_from_u64(seed ^ bi as u64);

                    let mut log_alpha = vec![LARGE_NEGATIVE; n + 1];
                    log_alpha[0] = 0.0;
                    for node in 1..=tl {
                        let eb_ = node - 1;
                        let mut la = LARGE_NEGATIVE;
                        for &(dm_, tid_i) in &edges_by_eb[eb_] {
                            let cand = psi(eb_, dm_, tid_i) / temperature + log_alpha[eb_ - dm_];
                            la = logsumexp2(la, cand);
                        }
                        log_alpha[node] = la;
                    }

                    let mut boundary = vec![false; n + 1];
                    boundary[tl] = true;
                    let mut chosen_tid_full = vec![-1i32; n];
                    let mut node = tl;
                    while node > 0 {
                        let eb_ = node - 1;
                        let la_node = log_alpha[node];
                        let mut best_perturbed = f32::NEG_INFINITY;
                        let mut best_dm = 0usize;
                        let mut best_tid = -1i32;
                        for &(dm_, tid_i) in &edges_by_eb[eb_] {
                            let log_w =
                                psi(eb_, dm_, tid_i) / temperature + log_alpha[eb_ - dm_] - la_node;
                            // Gumbel(0,1) sample via inverse CDF: -log(-log(U)).
                            let uu: f64 = rng_local.gen::<f64>().clamp(1e-38, 1.0 - 1e-7);
                            let gumbel = -((-uu.ln()).ln()) as f32;
                            let perturbed = log_w + gumbel;
                            if perturbed > best_perturbed {
                                best_perturbed = perturbed;
                                best_dm = dm_;
                                best_tid = tid_i;
                            }
                        }
                        chosen_tid_full[eb_] = best_tid;
                        let prev = node - (best_dm + 1);
                        boundary[prev] = true;
                        node = prev;
                    }
                    (boundary, chosen_tid_full)
                } else {
                    // Viterbi: max-plus forward + deterministic backtrace.
                    let mut score = vec![LARGE_NEGATIVE; n + 1];
                    score[0] = 0.0;
                    let mut arg_band = vec![0usize; n];
                    let mut chosen_tid_full = vec![-1i32; n];
                    for node in 1..=tl {
                        let eb_ = node - 1;
                        let mut best = LARGE_NEGATIVE;
                        let mut b_dm = 0usize;
                        let mut b_tid = -1i32;
                        for &(dm_, tid_i) in &edges_by_eb[eb_] {
                            let cand = psi(eb_, dm_, tid_i) + score[eb_ - dm_];
                            if cand > best {
                                best = cand;
                                b_dm = dm_;
                                b_tid = tid_i;
                            }
                        }
                        score[node] = best;
                        arg_band[eb_] = b_dm;
                        chosen_tid_full[eb_] = b_tid;
                    }
                    let mut boundary = vec![false; n + 1];
                    boundary[tl] = true;
                    let mut node = tl;
                    while node > 0 {
                        let eb_ = node - 1;
                        let band = arg_band[eb_] + 1;
                        let prev = node - band;
                        boundary[prev] = true;
                        node = prev;
                    }
                    (boundary, chosen_tid_full)
                };

                // Emit token ids left-to-right at boundary nodes in [1, text_len].
                let mut chosen_ids: Vec<i32> = Vec::new();
                for nd in 1..=tl {
                    if !boundary[nd] {
                        continue;
                    }
                    let eb_ = nd - 1;
                    let chosen = chosen_tid_full[eb_];
                    if chosen < 0 || chosen >= vocab_size {
                        return Err(format!(
                            "crf_decode_batch_unigram selected an id outside the output \
                             vocab: row={bi}, node={nd}, chosen={chosen}, \
                             vocab_size={vocab_size}."
                        ));
                    }
                    chosen_ids.push(chosen);
                }
                let start = if truncate_left && chosen_ids.len() > max_block_size {
                    chosen_ids.len() - max_block_size
                } else {
                    0
                };
                for (slot, chosen) in chosen_ids[start..].iter().take(max_block_size).enumerate() {
                    ids_row[slot] = *chosen;
                    mask_row[slot] = true;
                }
                Ok(())
            });
        res.map(|()| (out_ids, out_mask))
    });

    let (out_ids, out_mask) = result.map_err(pyo3::exceptions::PyValueError::new_err)?;
    let ids_arr = numpy::ndarray::Array2::from_shape_vec((b, max_block_size), out_ids)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let mask_arr = numpy::ndarray::Array2::from_shape_vec((b, max_block_size), out_mask)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((ids_arr.into_pyarray(py), mask_arr.into_pyarray(py)))
}

/// Segment B texts under K tokenizers' vocabularies and per-type CRF scores
/// and return token-END boundary bits [K, B, N/8]: the `membership_edges_batch`
/// + `build_C_longest` + `crf_decode_batch_unigram` (temperature 0) path
/// fused into a single pass per (tokenizer, text), with no edge list, parallel
/// over tokenizers. Tokenizer k arrives as a concatenated blob with offsets
/// (`offs[k][t]..offs[k][t+1]`) and an fp16 readout [V, 1 + 2d] = (s, u,
/// v_tok) per token, read straight from the store's memmaps. The vocabulary is
/// hashed once by (length, fnv) with byte verification; duplicate surfaces
/// resolve to the smallest id as in `membership_edges_batch`. At each start
/// the scan probes lengths up to the longest token beginning with that byte
/// pair (exact: no other token can match), and the max-plus relaxation is
/// PUSHED forward: `score[s]` and `C[s]` (v_tok of the longest edge ending at
/// s) are final once the scan reaches s, since every edge ending at s starts
/// before it. Edges ending at one node arrive longest-first, so `>=` keeps the
/// shortest on ties -- the pull-form decode's rule (dm ascending, strict `>`).
/// Bit p (1 <= p < N) is set iff a token ends at node p; the final node is set
/// iff text_len < N (`count_distinct_int_tokenizers.boundary_rows`). Also
/// returns the token count per (tokenizer, text).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn segment_bits_batch<'py>(
    py: Python<'py>,
    text_bytes: PyReadonlyArray2<'py, u8>,       // [B, N]
    text_len: PyReadonlyArray1<'py, i32>,        // [B]
    blobs: Vec<PyReadonlyArray1<'py, u8>>,       // K x [bytes]
    offs: Vec<PyReadonlyArray1<'py, u32>>,       // K x [V_k + 1]
    readouts: Vec<PyReadonlyArray2<'py, u16>>,   // K x [V_k, 1 + 2d] fp16 bits
    band: usize,
) -> PyResult<(&'py PyArray3<u8>, &'py PyArray2<i32>)> {
    let text = text_bytes.as_array();
    let b = text.shape()[0];
    let n = text.shape()[1];
    let k_tok = blobs.len();
    if n % 8 != 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("text width must be a multiple of 8"));
    }
    if offs.len() != k_tok || readouts.len() != k_tok {
        return Err(pyo3::exceptions::PyValueError::new_err("blobs, offs and readouts must have one entry per tokenizer"));
    }
    if text_len.as_array().len() != b {
        return Err(pyo3::exceptions::PyValueError::new_err("text_len must have one entry per text row"));
    }
    let text_s = text_bytes.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("text_bytes must be contiguous"))?;
    let text_len_s = text_len.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("text_len must be contiguous"))?;
    let mut toks: Vec<(&[u8], &[u32], &[u16], usize)> = Vec::with_capacity(k_tok);
    for k in 0..k_tok {
        let blob = blobs[k].as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("blob must be contiguous"))?;
        let off = offs[k].as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("offs must be contiguous"))?;
        let (v, w) = readouts[k].as_array().dim();
        let ro = readouts[k].as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("readout must be contiguous"))?;
        if off.len() != v + 1 || w % 2 != 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                format!("tokenizer {k}: offs must be [V+1] and readout [V, 1+2d]"),
            ));
        }
        if off.iter().zip(off.iter().skip(1)).any(|(a, c)| a > c) || *off.last().unwrap_or(&0) as usize > blob.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("tokenizer {k}: offs is not monotone within the blob")));
        }
        toks.push((blob, off, ro, w));
    }

    let result: Result<(Vec<u8>, Vec<i32>), String> = py.allow_threads(move || {
        let max_ell = band.min(n).min(255);
        let key_of = |ell: usize, hash: u64| -> u64 { ((ell as u64) << 56) ^ (hash & ((1u64 << 56) - 1)) };
        let row_bytes = n / 8;
        let mut bits = vec![0u8; k_tok * b * row_bytes];
        let mut counts = vec![0i32; k_tok * b];
        bits.par_chunks_mut(b * row_bytes)
            .zip(counts.par_chunks_mut(b))
            .enumerate()
            .try_for_each(|(k, (bits_k, counts_k))| -> Result<(), String> {
                let (blob, off, ro, w) = toks[k];
                let v = off.len() - 1;
                let d = (w - 1) / 2;
                let tok = |t: usize| -> &[u8] { &blob[off[t] as usize..off[t + 1] as usize] };
                // Per-token f32 (s, u, v_tok) decoded from the fp16 readout once.
                let mut sc = vec![0f32; v];
                let mut uu = vec![0f32; v * d];
                let mut vv = vec![0f32; v * d];
                for t in 0..v {
                    let r = &ro[t * w..(t + 1) * w];
                    sc[t] = f16_to_f32(r[0]);
                    for j in 0..d {
                        uu[t * d + j] = f16_to_f32(r[1 + j]);
                        vv[t * d + j] = f16_to_f32(r[1 + d + j]);
                    }
                }
                // (length, fnv) -> first token id; `next` chains ids sharing a key.
                let mut table: U64HashMap<u32> =
                    HashMap::with_capacity_and_hasher(v.saturating_mul(2), Default::default());
                let mut next = vec![u32::MAX; v];
                let mut maxlen2 = vec![0u8; 1 << 16];
                for t in 0..v {
                    let bytes = tok(t);
                    let ell = bytes.len();
                    if ell == 0 || ell > max_ell {
                        continue;
                    }
                    let mut hash = 0xcbf29ce484222325u64;
                    for &byte in bytes {
                        hash = fnv1a_extend(hash, byte);
                    }
                    let key = key_of(ell, hash);
                    match table.get(&key) {
                        None => {
                            table.insert(key, t as u32);
                        }
                        Some(&head) => {
                            let mut cur = head as usize;
                            loop {
                                if tok(cur) == bytes {
                                    break; // duplicate surface: the smallest id keeps it
                                }
                                if next[cur] == u32::MAX {
                                    next[cur] = t as u32;
                                    break;
                                }
                                cur = next[cur] as usize;
                            }
                        }
                    }
                    if ell >= 2 {
                        let key2 = ((bytes[0] as usize) << 8) | bytes[1] as usize;
                        maxlen2[key2] = maxlen2[key2].max(ell as u8);
                    }
                }
                for bi in 0..b {
                    let row = &text_s[bi * n..(bi + 1) * n];
                    let tl = (text_len_s[bi].max(0) as usize).min(n);
                    let mut score = vec![LARGE_NEGATIVE; tl + 1];
                    score[0] = 0.0;
                    let mut ctx = vec![0f32; (tl + 1) * d];
                    let mut longest = vec![0u8; tl + 1];
                    let mut back = vec![0u8; tl + 1];
                    for s in 0..tl {
                        let base = score[s];
                        let mut stop = max_ell.min(tl - s);
                        if stop >= 2 {
                            let key2 = ((row[s] as usize) << 8) | row[s + 1] as usize;
                            stop = stop.min(maxlen2[key2] as usize).max(1);
                        }
                        let mut hash = 0xcbf29ce484222325u64;
                        for ell in 1..=stop {
                            hash = fnv1a_extend(hash, row[s + ell - 1]);
                            let Some(&head) = table.get(&key_of(ell, hash)) else { continue };
                            let surface = &row[s..s + ell];
                            let mut cur = head as usize;
                            let found = loop {
                                if tok(cur) == surface {
                                    break Some(cur);
                                }
                                if next[cur] == u32::MAX {
                                    break None;
                                }
                                cur = next[cur] as usize;
                            };
                            let Some(t) = found else { continue };
                            let mut p = sc[t];
                            if d > 0 {
                                p += dot(&uu[t * d..t * d + d], &ctx[s * d..s * d + d]);
                            }
                            let e = s + ell;
                            let cand = p + base;
                            if cand >= score[e] {
                                score[e] = cand;
                                back[e] = ell as u8;
                            }
                            if ell as u8 > longest[e] {
                                longest[e] = ell as u8;
                                if d > 0 {
                                    ctx[e * d..e * d + d].copy_from_slice(&vv[t * d..t * d + d]);
                                }
                            }
                        }
                    }
                    let row_bits = &mut bits_k[bi * row_bytes..(bi + 1) * row_bytes];
                    let mut node = tl;
                    let mut c = 0i32;
                    while node > 0 {
                        if node < n {
                            row_bits[node >> 3] |= 0x80u8 >> (node & 7);
                        }
                        c += 1;
                        let step = back[node] as usize;
                        if step == 0 {
                            return Err(format!(
                                "segment_bits_batch: tokenizer {k}, text {bi}: no edge ends at node {node}"
                            ));
                        }
                        node -= step;
                    }
                    counts_k[bi] = c;
                }
                Ok(())
            })?;
        Ok((bits, counts))
    });
    let (bits, counts) = result.map_err(pyo3::exceptions::PyValueError::new_err)?;
    let bits_arr = numpy::ndarray::Array3::from_shape_vec((k_tok, b, n / 8), bits)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let counts_arr = numpy::ndarray::Array2::from_shape_vec((k_tok, b), counts)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((bits_arr.into_pyarray(py), counts_arr.into_pyarray(py)))
}

/// IEEE half -> f32 (the store keeps the CRF readout in fp16).
#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal: normalise the fraction.
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Context-dim dot product (plain scalar loop; the compiler autovectorizes).
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Standard `bisect.bisect_right`: count of `arr` elements `<= x` (arr ascending).
fn bisect_right(arr: &[usize], x: usize) -> usize {
    let mut lo = 0usize;
    let mut hi = arr.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if x < arr[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Per-token byte spans tiling `normalized_bytes` left-to-right with the
/// (UNK-free) `token_ids`. Each id must resolve via `byte_vocab` and equal the
/// next slice exactly, and the spans must cover the whole stream. Returns None
/// otherwise (the filter signal). Mirrors `int.utils.compute_token_spans`.
fn compute_token_spans(
    normalized_bytes: &[u8],
    token_ids: &[i64],
    byte_vocab: &HashMap<i64, Vec<u8>>,
) -> Option<Vec<(usize, usize)>> {
    let nb_len = normalized_bytes.len();
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(token_ids.len());
    let mut cur = 0usize;
    for &tid in token_ids {
        let b = byte_vocab.get(&tid)?;
        let end = cur + b.len();
        if end > nb_len || &normalized_bytes[cur..end] != b.as_slice() {
            return None;
        }
        spans.push((cur, end));
        cur = end;
    }
    if cur != nb_len {
        return None;
    }
    Some(spans)
}

/// Full unit-cost edit-distance table H[(n+1)*(m+1)] (row-major, stride m+1).
/// Plain triple DP — same values as the numpy prefix-min version (edit distance
/// is unique).
/// Token boundary byte-offsets from spans (set form; order irrelevant downstream).
fn boundaries_from_spans(spans: &[(usize, usize)], total: usize) -> HashSet<usize> {
    let mut bounds: HashSet<usize> = HashSet::new();
    bounds.insert(0);
    let mut last = 0usize;
    for &(_, end) in spans {
        if end != last {
            bounds.insert(end);
            last = end;
        }
    }
    bounds.insert(total);
    bounds
}

/// Port of `compute_alm_alignment` for one example. Writes one-hot
/// token->chunk rows into `align_student` [student_width*max_chunks] and
/// `align_teacher` [teacher_width*max_chunks] (both pre-zeroed); returns `ok`.
#[allow(clippy::too_many_arguments)]
fn alm_align_one(
    student_norm_bytes: &[u8],
    student_ids: &[i64],
    byte_vocab: &HashMap<i64, Vec<u8>>,
    teacher_byte_strings: &[Vec<u8>],
    student_width: usize,
    teacher_width: usize,
    max_chunks: usize,
    align_student: &mut [bool],
    align_teacher: &mut [bool],
) -> bool {
    let n_student = student_ids.len();
    let n_teacher = teacher_byte_strings.len();
    if n_student == 0 || n_teacher == 0 {
        return false;
    }
    if n_student > student_width || n_teacher > teacher_width {
        return false;
    }

    let student_spans = match compute_token_spans(
        student_norm_bytes,
        student_ids,
        byte_vocab,
    ) {
        Some(spans) => spans,
        None => return false,
    };

    // Teacher tokenization tiles its own normalized stream by construction.
    let mut teacher_bounds = vec![0usize; n_teacher + 1];
    for (t, s) in teacher_byte_strings.iter().enumerate() {
        teacher_bounds[t + 1] = teacher_bounds[t] + s.len();
    }
    let teacher_norm_len = teacher_bounds[n_teacher];

    let a = student_norm_bytes;
    if a.is_empty() || teacher_norm_len == 0 {
        return false;
    }
    let mut b: Vec<u8> = Vec::with_capacity(teacher_norm_len);
    for s in teacher_byte_strings {
        b.extend_from_slice(s);
    }

    // Exact pointer alignment. The student is byte-encoded with the reference
    // (teacher) normalizer, so the two byte streams are the SAME sequence (up to
    // differing truncation). The aligned chunks are then the spans between SHARED
    // byte boundaries — offsets that are token boundaries on BOTH sides — with the
    // identity correspondence i == j; no DP needed. If the streams diverge in their
    // common prefix (normalizers didn't actually match), skip this example.
    let common = a.len().min(b.len());
    if common == 0 || a[..common] != b[..common] {
        return false;
    }
    let student_bound_set = boundaries_from_spans(&student_spans, a.len());
    let teacher_bound_set: HashSet<usize> = teacher_bounds.iter().copied().collect();
    // Shared cuts within the common region (offset is a boundary on both sides).
    let mut cut: Vec<usize> = student_bound_set
        .intersection(&teacher_bound_set)
        .copied()
        .filter(|&o| o <= common)
        .collect();
    cut.sort_unstable();
    if cut.len() < 2 {
        return false;
    }

    let n_chunks = (cut.len() - 1).min(max_chunks);
    let last = cut[n_chunks];

    for (t, &(start, _end)) in student_spans.iter().enumerate() {
        if start >= last {
            continue; // tail beyond the last accepted cut -> dropped
        }
        let chunk = bisect_right(&cut, start) as i64 - 1;
        if chunk >= 0 && (chunk as usize) < n_chunks {
            align_student[t * max_chunks + chunk as usize] = true;
        }
    }
    for t in 0..n_teacher {
        let start = teacher_bounds[t];
        if start >= last {
            continue;
        }
        let chunk = bisect_right(&cut, start) as i64 - 1;
        if chunk >= 0 && (chunk as usize) < n_chunks {
            align_teacher[t * max_chunks + chunk as usize] = true;
        }
    }
    true
}

/// Batched ALM alignment for one decode shard. `student_norm_bytes`,
/// `student_ids` and `teacher_byte_strings` are length-B (one entry per
/// example; empty entries -> ok=False). `byte_vocab` maps student token id ->
/// its byte string (every emitted id resolves; OOV is pre-expanded to single
/// bytes upstream). Returns `(align_student [B, student_width, max_chunks],
/// align_teacher [B, teacher_width, max_chunks], ok [B])`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn alm_align_batch<'py>(
    py: Python<'py>,
    student_norm_bytes: Vec<Vec<u8>>,
    student_ids: Vec<Vec<i64>>,
    teacher_byte_strings: Vec<Vec<Vec<u8>>>,
    byte_vocab: HashMap<i64, Vec<u8>>,
    student_width: usize,
    teacher_width: usize,
    max_chunks: usize,
) -> PyResult<(&'py PyArray3<bool>, &'py PyArray3<bool>, &'py PyArray1<bool>)> {
    let bsz = student_norm_bytes.len();
    if student_ids.len() != bsz || teacher_byte_strings.len() != bsz {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "student_norm_bytes, student_ids, teacher_byte_strings must share length B",
        ));
    }
    let stu_stride = student_width * max_chunks;
    let tea_stride = teacher_width * max_chunks;

    let (align_s, align_t, ok) = py.allow_threads(move || {
        let mut align_s = vec![false; bsz * stu_stride];
        let mut align_t = vec![false; bsz * tea_stride];
        let mut ok = vec![false; bsz];
        align_s
            .par_chunks_mut(stu_stride)
            .zip(align_t.par_chunks_mut(tea_stride))
            .zip(ok.par_iter_mut())
            .enumerate()
            .for_each(|(idx, ((as_row, at_row), ok_row))| {
                *ok_row = alm_align_one(
                    &student_norm_bytes[idx],
                    &student_ids[idx],
                    &byte_vocab,
                    &teacher_byte_strings[idx],
                    student_width,
                    teacher_width,
                    max_chunks,
                    as_row,
                    at_row,
                );
            });
        (align_s, align_t, ok)
    });

    let as_arr = numpy::ndarray::Array3::from_shape_vec((bsz, student_width, max_chunks), align_s)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let at_arr = numpy::ndarray::Array3::from_shape_vec((bsz, teacher_width, max_chunks), align_t)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((
        as_arr.into_pyarray(py),
        at_arr.into_pyarray(py),
        ok.into_pyarray(py),
    ))
}

// ---------------------------------------------------------------------------
// Tok-function region build (scripts/prepare_tokfun_zarr.py) over a flat CSR
// trie: span tiling, gold lookup, candidate discovery and chain packing in one
// call per work unit. Slot ids are assigned in packing order, which the loader
// relies on.
// ---------------------------------------------------------------------------

const TOKFUN_NO_SPAN: u32 = u32::MAX;

pub struct TokfunTrieInner {
    child_start: Vec<u32>,
    child_byte: Vec<u8>,
    child_node: Vec<u32>,
    token_id: Vec<i32>,
    root: Vec<i32>, // 256-wide fast path; the root is the only fat node
    id_start: Vec<u32>,
    id_len: Vec<u32>, // TOKFUN_NO_SPAN = this id has no byte string
    blob: Vec<u8>,
}

impl TokfunTrieInner {
    fn new(vocab: &[(Vec<u8>, i64)]) -> Self {
        let mut children: Vec<BTreeMap<u8, u32>> = vec![BTreeMap::new()];
        let mut token_id: Vec<i32> = vec![-1];
        let max_id = vocab.iter().map(|(_, i)| *i).max().unwrap_or(-1);
        let n_ids = (max_id + 1).max(0) as usize;
        let mut id_start = vec![0u32; n_ids];
        let mut id_len = vec![TOKFUN_NO_SPAN; n_ids];
        let mut blob: Vec<u8> = Vec::new();

        for (bytes, id) in vocab.iter() {
            let mut idx: u32 = 0;
            for &b in bytes.iter() {
                let next = children[idx as usize].get(&b).copied();
                idx = match next {
                    Some(n) => n,
                    None => {
                        let ni = children.len() as u32;
                        children.push(BTreeMap::new());
                        token_id.push(-1);
                        children[idx as usize].insert(b, ni);
                        ni
                    }
                };
            }
            // Later ids overwrite: Python's Trie.from_tokenizer assigns
            // node.token_id in vocab iteration order, so duplicate byte strings
            // canonicalise to the LAST id. Gold is matched through this same
            // table, so the choice only has to be identical, not principled.
            token_id[idx as usize] = *id as i32;
            if *id >= 0 {
                let i = *id as usize;
                id_start[i] = blob.len() as u32;
                id_len[i] = bytes.len() as u32;
                blob.extend_from_slice(bytes);
            }
        }

        let n = children.len();
        let mut child_start = Vec::with_capacity(n + 1);
        let mut child_byte = Vec::new();
        let mut child_node = Vec::new();
        child_start.push(0u32);
        for m in children.iter() {
            for (&b, &c) in m.iter() {
                child_byte.push(b);
                child_node.push(c);
            }
            child_start.push(child_byte.len() as u32);
        }
        let mut root = vec![-1i32; 256];
        for (&b, &c) in children[0].iter() {
            root[b as usize] = c as i32;
        }
        TokfunTrieInner {
            child_start,
            child_byte,
            child_node,
            token_id,
            root,
            id_start,
            id_len,
            blob,
        }
    }

    #[inline]
    fn child(&self, node: u32, b: u8) -> i32 {
        if node == 0 {
            return self.root[b as usize];
        }
        let s = self.child_start[node as usize] as usize;
        let e = self.child_start[node as usize + 1] as usize;
        for i in s..e {
            if self.child_byte[i] == b {
                return self.child_node[i] as i32;
            }
        }
        -1
    }

    #[inline]
    fn has_children(&self, node: u32) -> bool {
        self.child_start[node as usize + 1] > self.child_start[node as usize]
    }

    fn lookup_token(&self, path: &[u8]) -> i32 {
        let mut node: u32 = 0;
        for &b in path {
            let c = self.child(node, b);
            if c < 0 {
                return -1;
            }
            node = c as u32;
        }
        self.token_id[node as usize]
    }

    /// Mirror of int.utils.compute_token_spans: tile `norm` with `ids` exactly.
    fn spans(&self, norm: &[u8], ids: &[i64]) -> Option<Vec<(usize, usize)>> {
        let mut out = Vec::with_capacity(ids.len());
        let mut cur = 0usize;
        for &id in ids {
            if id < 0 || id as usize >= self.id_len.len() {
                return None;
            }
            let l = self.id_len[id as usize];
            if l == TOKFUN_NO_SPAN {
                return None;
            }
            let (s, l) = (self.id_start[id as usize] as usize, l as usize);
            let end = cur + l;
            if end > norm.len() || norm[cur..end] != self.blob[s..s + l] {
                return None;
            }
            out.push((cur, end));
            cur = end;
        }
        if cur != norm.len() {
            return None;
        }
        Some(out)
    }
}

/// Per-text discovery output, in the exact order the Python walk emitted it.
struct TokfunTextOut {
    text_idx: i64,
    /// Position in the caller's `texts` (outs skips texts that could not be tiled),
    /// so candidate spans can be resolved back to the right byte buffer.
    src: usize,
    gold: Vec<i32>,
    /// (token id, start, end) of this text's distinct candidates, in walk order.
    cands: Vec<(i32, u32, u32)>,
}

#[allow(clippy::too_many_arguments)]
fn tokfun_discover(
    trie: &TokfunTrieInner,
    norm: &[u8],
    ids: &[i64],
    band_l: usize,
    gold_d: usize,
    budget: Option<usize>,
    seen: &mut [u32],
    stamp: u32,
    counters: &mut [usize; 3], // over_L, over_D, over_C
) -> Option<(Vec<i32>, Vec<(i32, u32, u32)>)> {
    let spans = trie.spans(norm, ids)?;

    let mut kept: Vec<(usize, usize)> = Vec::new();
    for &(s, e) in spans.iter() {
        if kept.len() >= gold_d {
            counters[1] = 1;
            break;
        }
        let band = e - s;
        if band < 1 || band > band_l {
            counters[0] = 1;
            break;
        }
        kept.push((s, e));
    }
    if kept.is_empty() {
        return None;
    }
    let mut covered_len = kept[kept.len() - 1].1;

    let mut gold: Vec<i32> = Vec::with_capacity(kept.len());
    for &(s, e) in kept.iter() {
        gold.push(trie.lookup_token(&norm[s..e]));
    }

    let mut cands: Vec<(i32, u32, u32)> = Vec::new();
    let mut active: Vec<(usize, u32)> = Vec::new();
    let mut next: Vec<(usize, u32)> = Vec::new();
    for pos in 0..covered_len {
        let b = norm[pos];
        next.clear();
        for &(st, node) in active.iter() {
            let c = trie.child(node, b);
            if c < 0 {
                continue;
            }
            let c = c as u32;
            let band = pos - st + 1;
            let t = trie.token_id[c as usize];
            if t >= 0 && seen[t as usize] != stamp {
                seen[t as usize] = stamp;
                cands.push((t, st as u32, (pos + 1) as u32));
            }
            if band < band_l && trie.has_children(c) {
                next.push((st, c));
            }
        }
        let c0 = trie.root[b as usize];
        if c0 >= 0 {
            let c0 = c0 as u32;
            let t = trie.token_id[c0 as usize];
            if t >= 0 && seen[t as usize] != stamp {
                seen[t as usize] = stamp;
                cands.push((t, pos as u32, (pos + 1) as u32));
            }
            if band_l > 1 && trie.has_children(c0) {
                next.push((pos, c0));
            }
        }
        std::mem::swap(&mut active, &mut next);
    }

    if let Some(cap) = budget {
        // Grow the gold prefix token by token, accumulating each newly reachable
        // candidate's byte cost (ends are non-decreasing, so one pointer suffices).
        let (mut ptr, mut used, mut keep_g, mut keep_c) = (0usize, 0usize, 0usize, 0usize);
        for (g, &(_, e)) in kept.iter().enumerate() {
            let (mut p, mut u) = (ptr, used);
            while p < cands.len() && cands[p].2 as usize <= e {
                u += (cands[p].2 - cands[p].1) as usize;
                p += 1;
            }
            if u > cap {
                counters[2] = 1;
                break;
            }
            ptr = p;
            used = u;
            keep_g = g + 1;
            keep_c = p;
        }
        if keep_g == 0 {
            return None;
        }
        if keep_g < kept.len() {
            covered_len = kept[keep_g - 1].1;
            let _ = covered_len;
            gold.truncate(keep_g);
            cands.truncate(keep_c);
        }
    }
    Some((gold, cands))
}

/// Chain-pack `paths` into a [rows, C] region. Mirror of `_pack_region`.
/// Returns (bytes, seg_bits, end_bits, used, flat_end, cand_bytes, order).
#[allow(clippy::type_complexity)]
fn tokfun_pack(
    paths: &[&[u8]],
    c: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u16>, usize, usize, Vec<usize>) {
    let mut idx: Vec<usize> = (0..paths.len()).collect();
    idx.sort_by(|&a, &b| paths[a].cmp(paths[b])); // stable, like Python's sorted

    // (chain bytes = the longest member so far, member indices in length order)
    let mut chains: Vec<(usize, Vec<usize>)> = Vec::new();
    for &j in idx.iter() {
        let bs = paths[j];
        match chains.last_mut() {
            Some((last, members)) if bs.starts_with(paths[*last]) => {
                *last = j;
                members.push(j);
            }
            _ => chains.push((j, vec![j])),
        }
    }

    let mut rows = 1usize;
    let mut col = 0usize;
    for (last, _) in chains.iter() {
        let n = paths[*last].len();
        if col + n > c {
            rows += 1;
            col = 0;
        }
        col += n;
    }

    let mut bytes = vec![0u8; rows * c];
    let bits = c / 8;
    let mut seg = vec![0u8; rows * bits];
    let mut end = vec![0u8; rows * bits];
    let mut used_row = vec![0u16; rows];
    let mut order: Vec<usize> = Vec::with_capacity(paths.len());
    let (mut row, mut col, mut used) = (0usize, 0usize, 0usize);
    for (last, members) in chains.iter() {
        let bs = paths[*last];
        if col + bs.len() > c {
            row += 1;
            col = 0;
        }
        bytes[row * c + col..row * c + col + bs.len()].copy_from_slice(bs);
        seg[row * bits + col / 8] |= 0x80 >> (col % 8); // np.packbits order
        for &j in members.iter() {
            let p = col + paths[j].len() - 1;
            end[row * bits + p / 8] |= 0x80 >> (p % 8);
        }
        order.extend_from_slice(members);
        col += bs.len();
        used += bs.len();
        used_row[row] = col as u16;
    }
    (bytes, seg, end, used_row, row * c + col, used, order)
}

#[pyclass(name = "TokfunTrie")]
pub struct PyTokfunTrie {
    inner: Arc<TokfunTrieInner>,
    seen: RefCell<Vec<u32>>,
    generation: RefCell<u32>,
}

#[pymethods]
impl PyTokfunTrie {
    /// `vocab` must be (byte string, token id) in the SAME order the Python
    /// `Trie.from_tokenizer` consumed, so duplicate byte strings canonicalise
    /// to the same id.
    #[new]
    fn new(vocab: Vec<(Vec<u8>, i64)>) -> Self {
        let inner = TokfunTrieInner::new(&vocab);
        let n = inner.token_id.iter().copied().max().unwrap_or(0).max(0) as usize + 1;
        PyTokfunTrie {
            inner: Arc::new(inner),
            seen: RefCell::new(vec![0u32; n]),
            generation: RefCell::new(0),
        }
    }

    /// Bytes the flat trie occupies (diagnostic; the Python trie was ~30x this).
    fn nbytes(&self) -> usize {
        let t = &self.inner;
        t.child_start.len() * 4
            + t.child_byte.len()
            + t.child_node.len() * 4
            + t.token_id.len() * 4
            + t.root.len() * 4
            + t.id_start.len() * 4
            + t.id_len.len() * 4
            + t.blob.len()
    }

    /// Discover + chain-pack ONE tokenizer's region for `texts`.
    ///
    /// `texts` is [(text index, normalized bytes, UNK-expanded token ids)].
    /// `budget` < 0 means unbounded (non-isolated mode).
    #[allow(clippy::too_many_arguments)]
    fn build_region<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<(i64, Vec<u8>, Vec<i64>)>,
        band_l: usize,
        gold_d: usize,
        row_c: usize,
        budget: i64,
    ) -> PyResult<&'py PyDict> {
        let trie = &self.inner;
        let cap = if budget < 0 {
            None
        } else {
            Some(budget as usize)
        };
        let mut seen = self.seen.borrow_mut();
        let mut gen = self.generation.borrow_mut();

        let mut outs: Vec<TokfunTextOut> = Vec::with_capacity(texts.len());
        let (mut n_skipped, mut over_l, mut over_d, mut over_c) = (0usize, 0usize, 0usize, 0usize);
        for (src, (text_idx, norm, ids)) in texts.iter().enumerate() {
            *gen += 1;
            if *gen == 0 {
                seen.iter_mut().for_each(|v| *v = 0);
                *gen = 1;
            }
            let mut counters = [0usize; 3];
            match tokfun_discover(
                trie, norm, ids, band_l, gold_d, cap, &mut seen, *gen, &mut counters,
            ) {
                None => {
                    // Counters are DROPPED on the skip path, matching the Python spec:
                    // discover_gold_and_candidates returns None before its caller can
                    // read gold_over_L / over_C, so a text that is dropped contributes
                    // only to n_skipped.
                    n_skipped += 1;
                }
                Some((gold, cands)) => {
                    over_l += counters[0];
                    over_d += counters[1];
                    over_c += counters[2];
                    outs.push(TokfunTextOut {
                        text_idx: *text_idx,
                        src,
                        gold,
                        cands,
                    });
                }
            }
        }

        let out = PyDict::new(py);
        out.set_item("n_skipped", n_skipped)?;
        out.set_item("n_gold_over_L", over_l)?;
        out.set_item("n_gold_over_D", over_d)?;
        out.set_item("n_gold_over_C", over_c)?;
        if outs.is_empty() {
            out.set_item("empty", true)?;
            return Ok(out);
        }
        out.set_item("empty", false)?;

        // Dedup candidate TYPES across the region's texts, first occurrence wins
        // and insertion order is kept -- that order is what packing (and hence the
        // slot ids) is derived from.
        let mut slot_of: HashMap<i32, usize> = HashMap::new();
        let mut paths: Vec<&[u8]> = Vec::new();
        let mut tids: Vec<i32> = Vec::new();
        for o in outs.iter() {
            let src = &texts[o.src].1;
            for &(t, s, e) in o.cands.iter() {
                if let std::collections::hash_map::Entry::Vacant(v) = slot_of.entry(t) {
                    v.insert(paths.len());
                    paths.push(&src[s as usize..e as usize]);
                    tids.push(t);
                }
            }
        }

        let (bytes, seg, end, used_row, flat_end, cand_bytes, order) = tokfun_pack(&paths, row_c);
        let rows = used_row.len();

        // slot id = 1-based position in packing order
        let mut slot_id: HashMap<i32, u32> = HashMap::with_capacity(tids.len());
        for (slot, &j) in order.iter().enumerate() {
            slot_id.insert(tids[j], (slot + 1) as u32);
        }

        let mut gold_idx: Vec<i64> = Vec::with_capacity(outs.len());
        let mut gold_lens: Vec<i32> = Vec::with_capacity(outs.len());
        let mut gold_flat: Vec<u32> = Vec::new();
        for o in outs.iter() {
            gold_idx.push(o.text_idx);
            gold_lens.push(o.gold.len() as i32);
            for t in o.gold.iter() {
                // gold ⊆ candidates is the invariant the CRF depends on (discovery walks
                // the whole covered prefix, and the budget path truncates both together).
                // Python raised KeyError here; a silent pad slot would corrupt the store.
                match slot_id.get(t) {
                    Some(s) => gold_flat.push(*s),
                    None => {
                        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                            "gold token {t} is not among the region's candidates"
                        )))
                    }
                }
            }
        }

        out.set_item(
            "bytes",
            numpy::ndarray::Array2::from_shape_vec((rows, row_c), bytes)
                .unwrap()
                .into_pyarray(py),
        )?;
        out.set_item(
            "seg_bits",
            numpy::ndarray::Array2::from_shape_vec((rows, row_c / 8), seg)
                .unwrap()
                .into_pyarray(py),
        )?;
        out.set_item(
            "end_bits",
            numpy::ndarray::Array2::from_shape_vec((rows, row_c / 8), end)
                .unwrap()
                .into_pyarray(py),
        )?;
        out.set_item("used", used_row.into_pyarray(py))?;
        out.set_item("flat_end", flat_end)?;
        out.set_item("cand_bytes", cand_bytes)?;
        out.set_item("rows_used", rows)?;
        out.set_item("n_slots", tids.len())?;
        out.set_item("gold_idx", gold_idx.into_pyarray(py))?;
        out.set_item("gold_lens", gold_lens.into_pyarray(py))?;
        out.set_item("gold_flat", gold_flat.into_pyarray(py))?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Policy gradient over the sampled BFS vocabulary (scripts/train_rl.py, zett/pg.py).
//
// The emitted tokens are rebuilt into a trie, which is exactly the visited BFS
// trie (every visited node is a token or has a token below it), and emitted as
// one root-to-leaf path per structural leaf, bin-packed into VocabINT rows.
// Shared prefixes are repeated to rebuild their causal state, but each trie node
// is owned by exactly one path, so each decision enters the likelihood once.
// ---------------------------------------------------------------------------
struct VocabPgRows {
    num_rows: usize,
    input_bytes: Vec<i16>,
    is_token: Vec<u8>,
    attention_mask: Vec<u8>,
    position_ids: Vec<i32>,
    segment_ids: Vec<u8>,
    edge_loss_mask: Vec<u8>,
    positive_edge_mask: Vec<u8>,
    token_loss_mask: Vec<u8>,
}

#[derive(Default)]
struct PgTrieNode {
    children: BTreeMap<u8, usize>,
    is_token: bool,
}

struct VocabPgSegment {
    input_bytes: Vec<u8>,
    is_token: Vec<u8>,
    edge_loss_mask: Vec<u8>,
    positive_edge_mask: Vec<u8>,
    token_loss_mask: Vec<u8>,
}

fn build_vocab_pg_root_segments(
    token_bytes: numpy::ndarray::ArrayView2<'_, u8>,
    records: &[(usize, usize)],
    root_byte: u8,
    max_depth: usize,
) -> Vec<VocabPgSegment> {
    let mut nodes = vec![PgTrieNode::default()];
    for &(tid, length) in records {
        let mut node_idx = 0usize;
        if length == 1 {
            nodes[0].is_token = true;
            continue;
        }
        for j in 1..length {
            let byte = token_bytes[[tid, j]];
            let child_idx = match nodes[node_idx].children.get(&byte) {
                Some(&idx) => idx,
                None => {
                    let idx = nodes.len();
                    nodes.push(PgTrieNode::default());
                    nodes[node_idx].children.insert(byte, idx);
                    idx
                }
            };
            node_idx = child_idx;
        }
        nodes[node_idx].is_token = true;
    }

    fn collect_leaf_paths(
        nodes: &[PgTrieNode],
        node_idx: usize,
        path: &mut Vec<(u8, usize)>,
        out: &mut Vec<Vec<(u8, usize)>>,
    ) {
        if nodes[node_idx].children.is_empty() {
            out.push(path.clone());
            return;
        }
        for (&byte, &child_idx) in &nodes[node_idx].children {
            path.push((byte, child_idx));
            collect_leaf_paths(nodes, child_idx, path, out);
            path.pop();
        }
    }

    let mut leaf_paths = Vec::new();
    collect_leaf_paths(
        &nodes,
        0,
        &mut vec![(root_byte, 0)],
        &mut leaf_paths,
    );

    // A shared prefix belongs to the first lexical leaf path through it.
    let mut owned_nodes = HashSet::<usize>::new();
    leaf_paths
        .into_iter()
        .map(|path| {
            let mut segment = VocabPgSegment {
                input_bytes: Vec::with_capacity(path.len()),
                is_token: Vec::with_capacity(path.len()),
                edge_loss_mask: Vec::with_capacity(path.len()),
                positive_edge_mask: Vec::with_capacity(path.len()),
                token_loss_mask: Vec::with_capacity(path.len()),
            };
            for (position, (byte, node_idx)) in path.into_iter().enumerate() {
                let node = &nodes[node_idx];
                let owns = owned_nodes.insert(node_idx);
                segment.input_bytes.push(byte);
                segment.is_token.push(node.is_token as u8);
                segment
                    .edge_loss_mask
                    .push((owns && position + 1 < max_depth) as u8);
                // A non-root node's incoming edge is stored at its parent's position.
                segment.positive_edge_mask.push(0);
                if owns && position > 0 {
                    segment.positive_edge_mask[position - 1] = 1;
                }
                segment.token_loss_mask.push(
                    (owns && position > 0 && !node.children.is_empty()) as u8,
                );
            }
            segment
        })
        .collect()
}

fn build_vocab_pg_rows_impl(
    token_bytes: numpy::ndarray::ArrayView2<'_, u8>,
    token_lengths: &[i32],
    total_tokens: usize,
    maxlen: usize,
    max_depth: usize,
) -> PyResult<VocabPgRows> {
    let d = token_bytes.shape()[1];
    let mut root_records = vec![Vec::<(usize, usize)>::new(); 256];
    for tid in 0..total_tokens {
        let length = token_lengths[tid].max(0) as usize;
        if length == 0 || length > d || length > max_depth {
            continue;
        }
        root_records[token_bytes[[tid, 0]] as usize].push((tid, length));
    }

    // The 256 first-byte subtries are independent; indexed collection keeps byte order.
    let root_segments: Vec<Vec<VocabPgSegment>> = root_records
        .par_iter()
        .enumerate()
        .map(|(root_byte, records)| {
            if records.is_empty() {
                Vec::new()
            } else {
                build_vocab_pg_root_segments(
                    token_bytes,
                    records,
                    root_byte as u8,
                    max_depth,
                )
            }
        })
        .collect();
    let segments: Vec<VocabPgSegment> = root_segments.into_iter().flatten().collect();

    // Greedily bin-pack structural leaf paths into rows.
    let mut rows: Vec<Vec<VocabPgSegment>> = Vec::new();
    let mut cur_row: Vec<VocabPgSegment> = Vec::new();
    let mut cur_pos: usize = 0;
    if maxlen > 0 {
        for segment in segments {
            let length = segment.input_bytes.len();
            if length > maxlen {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "sampled trie leaf depth {length} exceeds VocabINT maxlen {maxlen}"
                )));
            }
            if !cur_row.is_empty() && cur_pos + length > maxlen {
                rows.push(std::mem::take(&mut cur_row));
                cur_pos = 0;
            }
            cur_row.push(segment);
            cur_pos += length;
        }
        if !cur_row.is_empty() {
            rows.push(cur_row);
        }
    }

    let num_rows = rows.len();
    let mut input_bytes = vec![-1i16; num_rows * maxlen];
    let mut is_token = vec![0u8; num_rows * maxlen];
    let mut attention_mask = vec![0u8; num_rows * maxlen];
    let mut position_ids = vec![0i32; num_rows * maxlen];
    let mut segment_ids = vec![0u8; num_rows * maxlen];
    let mut edge_loss_mask = vec![0u8; num_rows * maxlen];
    let mut positive_edge_mask = vec![0u8; num_rows * maxlen];
    let mut token_loss_mask = vec![0u8; num_rows * maxlen];

    for (row_idx, row) in rows.iter().enumerate() {
        let base = row_idx * maxlen;
        let mut pos: usize = 0;
        let mut seg: u8 = 0;
        for segment in row {
            for j in 0..segment.input_bytes.len() {
                let fp = base + pos;
                input_bytes[fp] = segment.input_bytes[j] as i16;
                position_ids[fp] = j as i32;
                segment_ids[fp] = seg;
                attention_mask[fp] = 1;
                is_token[fp] = segment.is_token[j];
                edge_loss_mask[fp] = segment.edge_loss_mask[j];
                positive_edge_mask[fp] = segment.positive_edge_mask[j];
                token_loss_mask[fp] = segment.token_loss_mask[j];
                pos += 1;
            }
            seg = seg.wrapping_add(1);
        }
        // Padding gets its own (empty) segment id.
        for p in pos..maxlen {
            segment_ids[base + p] = seg;
        }
    }

    Ok(VocabPgRows {
        num_rows,
        input_bytes,
        is_token,
        attention_mask,
        position_ids,
        segment_ids,
        edge_loss_mask,
        positive_edge_mask,
        token_loss_mask,
    })
}


/// The K lanes' packed rows as `{"chunks": {field: [K, n_batches, batch_size, maxlen]},
/// "n_real_batches": [K] i32}`; n_batches is a power of two.
#[pyfunction]
fn build_vocab_pg_group<'py>(
    py: Python<'py>,
    token_bytes: Vec<PyReadonlyArray2<'py, u8>>,
    token_lengths: Vec<PyReadonlyArray1<'py, i32>>,
    total_tokens: Vec<usize>,
    maxlen: usize,
    max_depth: usize,
    batch_size: usize,
) -> PyResult<Py<PyDict>> {
    let k = token_bytes.len();
    if token_lengths.len() != k || total_tokens.len() != k {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "token_bytes, token_lengths, and total_tokens must have equal lengths",
        ));
    }
    if batch_size == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "batch_size must be positive",
        ));
    }

    // Copy the inputs once so the GIL can be released for the rest.
    let mut owned_inputs = Vec::with_capacity(k);
    for idx in 0..k {
        let lengths = token_lengths[idx].as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "token_lengths[{idx}] must be C-contiguous"
            ))
        })?;
        if lengths.len() < total_tokens[idx] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "token_lengths[{idx}] must have one entry per token"
            )));
        }
        owned_inputs.push((
            token_bytes[idx].as_array().to_owned(),
            lengths.to_vec(),
            total_tokens[idx],
        ));
    }

    let packed = py.allow_threads(move || {
        let per_k_rows: Result<Vec<VocabPgRows>, String> = owned_inputs
            .into_par_iter()
            .map(|(bytes, lengths, total)| {
                build_vocab_pg_rows_impl(
                    bytes.view(),
                    &lengths,
                    total,
                    maxlen,
                    max_depth,
                )
                .map_err(|e| e.to_string())
            })
            .collect();
        let per_k_rows = per_k_rows?;
        let real_batches: Vec<i32> = per_k_rows
            .iter()
            .map(|rows| rows.num_rows.div_ceil(batch_size) as i32)
            .collect();
        let max_real_batches =
            real_batches.iter().copied().max().unwrap_or(1).max(1) as usize;
        let n_batches = max_real_batches.next_power_of_two();
        let bucket_rows = n_batches * batch_size;
        let scalar_per_k = bucket_rows * maxlen;

        let mut input_bytes = vec![-1i16; k * scalar_per_k];
        let mut is_token = vec![0u8; k * scalar_per_k];
        let mut attention_mask = vec![0u8; k * scalar_per_k];
        let mut position_ids = vec![0i32; k * scalar_per_k];
        let mut segment_ids = vec![0u8; k * scalar_per_k];
        let mut edge_loss_mask = vec![0u8; k * scalar_per_k];
        let mut positive_edge_mask = vec![0u8; k * scalar_per_k];
        let mut token_loss_mask = vec![0u8; k * scalar_per_k];

        input_bytes
            .par_chunks_mut(scalar_per_k)
            .zip(per_k_rows.par_iter())
            .for_each(|(dst, rows)| {
                dst[..rows.input_bytes.len()].copy_from_slice(&rows.input_bytes)
            });
        is_token
            .par_chunks_mut(scalar_per_k)
            .zip(per_k_rows.par_iter())
            .for_each(|(dst, rows)| {
                dst[..rows.is_token.len()].copy_from_slice(&rows.is_token)
            });
        attention_mask
            .par_chunks_mut(scalar_per_k)
            .zip(per_k_rows.par_iter())
            .for_each(|(dst, rows)| {
                dst[..rows.attention_mask.len()].copy_from_slice(&rows.attention_mask)
            });
        position_ids
            .par_chunks_mut(scalar_per_k)
            .zip(per_k_rows.par_iter())
            .for_each(|(dst, rows)| {
                dst[..rows.position_ids.len()].copy_from_slice(&rows.position_ids)
            });
        segment_ids
            .par_chunks_mut(scalar_per_k)
            .zip(per_k_rows.par_iter())
            .for_each(|(dst, rows)| {
                dst[..rows.segment_ids.len()].copy_from_slice(&rows.segment_ids)
            });
        edge_loss_mask
            .par_chunks_mut(scalar_per_k)
            .zip(per_k_rows.par_iter())
            .for_each(|(dst, rows)| {
                dst[..rows.edge_loss_mask.len()].copy_from_slice(&rows.edge_loss_mask)
            });
        positive_edge_mask
            .par_chunks_mut(scalar_per_k)
            .zip(per_k_rows.par_iter())
            .for_each(|(dst, rows)| {
                dst[..rows.positive_edge_mask.len()]
                    .copy_from_slice(&rows.positive_edge_mask)
            });
        token_loss_mask
            .par_chunks_mut(scalar_per_k)
            .zip(per_k_rows.par_iter())
            .for_each(|(dst, rows)| {
                dst[..rows.token_loss_mask.len()].copy_from_slice(&rows.token_loss_mask)
            });

        Ok::<_, String>((
            n_batches,
            real_batches,
            input_bytes,
            is_token,
            attention_mask,
            position_ids,
            segment_ids,
            edge_loss_mask,
            positive_edge_mask,
            token_loss_mask,
        ))
    });
    let (
        n_batches,
        real_batches,
        input_bytes,
        is_token,
        attention_mask,
        position_ids,
        segment_ids,
        edge_loss_mask,
        positive_edge_mask,
        token_loss_mask,
    ) = packed.map_err(pyo3::exceptions::PyValueError::new_err)?;

    let mkerr =
        |e: numpy::ndarray::ShapeError| pyo3::exceptions::PyValueError::new_err(e.to_string());
    let scalar_shape = (k, n_batches, batch_size, maxlen);
    let chunks = PyDict::new(py);
    chunks.set_item(
        "input_bytes",
        numpy::ndarray::Array4::from_shape_vec(scalar_shape, input_bytes)
            .map_err(mkerr)?
            .into_pyarray(py),
    )?;
    chunks.set_item(
        "is_token_labels",
        numpy::ndarray::Array4::from_shape_vec(scalar_shape, is_token)
            .map_err(mkerr)?
            .into_pyarray(py),
    )?;
    chunks.set_item(
        "attention_mask",
        numpy::ndarray::Array4::from_shape_vec(scalar_shape, attention_mask)
            .map_err(mkerr)?
            .into_pyarray(py),
    )?;
    chunks.set_item(
        "position_ids",
        numpy::ndarray::Array4::from_shape_vec(scalar_shape, position_ids)
            .map_err(mkerr)?
            .into_pyarray(py),
    )?;
    chunks.set_item(
        "segment_ids",
        numpy::ndarray::Array4::from_shape_vec(scalar_shape, segment_ids)
            .map_err(mkerr)?
            .into_pyarray(py),
    )?;
    chunks.set_item(
        "edge_loss_mask",
        numpy::ndarray::Array4::from_shape_vec(scalar_shape, edge_loss_mask)
            .map_err(mkerr)?
            .into_pyarray(py),
    )?;
    chunks.set_item(
        "positive_edge_mask",
        numpy::ndarray::Array4::from_shape_vec(scalar_shape, positive_edge_mask)
            .map_err(mkerr)?
            .into_pyarray(py),
    )?;
    chunks.set_item(
        "token_loss_mask",
        numpy::ndarray::Array4::from_shape_vec(scalar_shape, token_loss_mask)
            .map_err(mkerr)?
            .into_pyarray(py),
    )?;

    let out = PyDict::new(py);
    out.set_item("chunks", chunks)?;
    out.set_item("n_real_batches", real_batches.into_pyarray(py))?;
    Ok(out.into())
}

#[pymodule]
pub fn rust_utils(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PyMaxMatcher>()?;
    m.add_class::<PyTokfunTrie>()?;
    m.add_function(wrap_pyfunction!(crf_decode_batch_unigram, m)?)?;
    m.add_function(wrap_pyfunction!(membership_edges_batch, m)?)?;
    m.add_function(wrap_pyfunction!(segment_bits_batch, m)?)?;
    m.add_function(wrap_pyfunction!(alm_align_batch, m)?)?;
    m.add_function(wrap_pyfunction!(build_vocab_pg_group, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
