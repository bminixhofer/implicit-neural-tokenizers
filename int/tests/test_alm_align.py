"""Tests for the ALM exact two-pointer byte aligner (the NumPy reference oracle,
int/tests/alm_align_reference.py; production uses rust_utils.alm_align_batch)."""

from alm_align_reference import compute_alm_alignment


def _chunks_of(matrix, n_tokens):
    """List, per chunk column, of token rows assigned to it (real tokens only)."""
    out = []
    for c in range(matrix.shape[1]):
        rows = [t for t in range(n_tokens) if matrix[t, c]]
        if rows:
            out.append(rows)
    return out


def test_identical_normalization_shared_boundaries():
    # Same normalized bytes; cut only where BOTH have a token boundary.
    student_norm = b"hello world"
    student_ids = [0, 1]
    student_vocab = {0: b"hello", 1: b" world"}
    teacher = [b"hel", b"lo wor", b"ld"]

    a_s, a_t, ok = compute_alm_alignment(
        student_norm, student_ids, student_vocab,
        teacher, student_width=4, teacher_width=4, max_chunks=4,
    )
    assert ok
    # No interior shared boundary -> a single chunk covering everything.
    assert _chunks_of(a_s, 2) == [[0, 1]]
    assert _chunks_of(a_t, 3) == [[0, 1, 2]]


def test_shared_interior_boundary_splits():
    student_norm = b"ab cd"
    student_ids = [0, 1, 2]
    student_vocab = {0: b"ab", 1: b" ", 2: b"cd"}
    # teacher shares the boundary after "ab " (byte 3) and end.
    teacher = [b"ab ", b"cd"]
    a_s, a_t, ok = compute_alm_alignment(
        student_norm, student_ids, student_vocab,
        teacher, student_width=8, teacher_width=8, max_chunks=8,
    )
    assert ok
    # boundary at byte 3 is shared (student: after tokens 0,1; teacher after tok 0)
    assert _chunks_of(a_s, 3) == [[0, 1], [2]]
    assert _chunks_of(a_t, 2) == [[0], [1]]


def test_differing_normalization_returns_false():
    # Student lowercases; teacher keeps case. The two byte streams differ in their
    # common prefix ('h' vs 'H'), so the exact pointer aligner refuses to align
    # (ok=False) rather than bridging the diff. The normalizer fix makes both sides
    # share one normalizer, so this case does not arise in production.
    student_norm = b"hello there"
    student_ids = [0, 1, 2]
    student_vocab = {0: b"hello", 1: b" ", 2: b"there"}
    teacher = [b"Hello", b" there"]  # 'H' vs 'h' mismatch
    a_s, a_t, ok = compute_alm_alignment(
        student_norm, student_ids, student_vocab,
        teacher, student_width=8, teacher_width=8, max_chunks=8,
    )
    assert not ok
    assert not a_s.any() and not a_t.any()


def test_truncation_drops_tail():
    # Student covers a prefix only; teacher has an extra trailing token with no
    # shared closing boundary -> tail dropped, not forced into a junk chunk.
    student_norm = b"ab cd"
    student_ids = [0, 1]
    student_vocab = {0: b"ab ", 1: b"cd"}
    teacher = [b"ab ", b"cd", b" ef"]  # " ef" beyond the student's text
    a_s, a_t, ok = compute_alm_alignment(
        student_norm, student_ids, student_vocab,
        teacher, student_width=8, teacher_width=8, max_chunks=8,
    )
    assert ok
    # teacher token 2 (" ef") is unassigned.
    assert not a_t[2].any()
    assert _chunks_of(a_t, 3) == [[0], [1]]
    assert _chunks_of(a_s, 2) == [[0], [1]]


def test_unalignable_returns_false():
    student_norm = b"hello"
    # token bytes that cannot tile the normalized stream -> compute_token_spans None
    a_s, a_t, ok = compute_alm_alignment(
        student_norm, [0], {0: b"xyz"},
        [b"hello"], student_width=4, teacher_width=4, max_chunks=4,
    )
    assert not ok
    assert not a_s.any() and not a_t.any()
