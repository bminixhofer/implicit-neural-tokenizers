"""NumPy reference for ALM chunk alignment (the spec rust_utils.alm_align_batch is tested against).

A chunk is a maximal byte span whose ends are token boundaries on both the
teacher and the student side. If the two byte streams diverge in their common
prefix, no alignment is returned (``ok=False``).
"""

from __future__ import annotations

import bisect

import numpy as np

from int.utils import compute_token_spans


def _boundaries_from_spans(spans: list[tuple[int, int]], total: int) -> list[int]:
    """Token boundary byte-offsets (sorted, includes 0 and total)."""
    bounds = [0]
    for _, end in spans:
        if end != bounds[-1]:
            bounds.append(end)
    if bounds[-1] != total:
        bounds.append(total)
    return bounds


def compute_alm_alignment(
    student_norm_bytes: bytes,
    student_ids: list[int],
    student_byte_vocab: dict[int, bytes],
    teacher_byte_strings: list[bytes],
    student_width: int,
    teacher_width: int,
    max_chunks: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Per-example token->chunk one-hot matrices for ALM.

    Returns ``(align_student [student_width, max_chunks], align_teacher
    [teacher_width, max_chunks], ok)``. ``ok`` is False (and matrices all-False)
    when no valid alignment exists, so the example contributes nothing.

    Row ``p`` flags the chunk of the student/teacher token at sequence position
    ``p``; the loss shifts by one (position ``t`` predicts token ``t+1``).
    """
    align_student = np.zeros((student_width, max_chunks), dtype=bool)
    align_teacher = np.zeros((teacher_width, max_chunks), dtype=bool)

    n_student = len(student_ids)
    n_teacher = len(teacher_byte_strings)
    if n_student == 0 or n_teacher == 0:
        return align_student, align_teacher, False
    if n_student > student_width or n_teacher > teacher_width:
        # Caller should cap sequences to the matrix widths; bail out otherwise.
        return align_student, align_teacher, False

    student_spans = compute_token_spans(
        student_norm_bytes, student_ids, student_byte_vocab
    )
    if student_spans is None:
        return align_student, align_teacher, False

    # Teacher tokenization tiles its own normalized stream by construction.
    teacher_lens = [len(s) for s in teacher_byte_strings]
    teacher_bounds = [0]
    for ln in teacher_lens:
        teacher_bounds.append(teacher_bounds[-1] + ln)
    teacher_norm_bytes = b"".join(teacher_byte_strings)

    s_bytes = student_norm_bytes
    if len(s_bytes) == 0 or len(teacher_norm_bytes) == 0:
        return align_student, align_teacher, False

    a = np.frombuffer(s_bytes, dtype=np.uint8)
    b = np.frombuffer(teacher_norm_bytes, dtype=np.uint8)

    # Chunks are the spans between byte offsets that are token boundaries on both sides.
    common = min(len(a), len(b))
    if common == 0 or not np.array_equal(a[:common], b[:common]):
        return align_student, align_teacher, False

    student_bound_set = set(_boundaries_from_spans(student_spans, len(a)))
    teacher_bound_set = set(teacher_bounds)
    cut = sorted(
        o for o in (student_bound_set & teacher_bound_set) if o <= common
    )
    if len(cut) < 2:  # no chunk
        return align_student, align_teacher, False

    n_chunks = min(len(cut) - 1, max_chunks)
    last = cut[n_chunks]

    for t, (start, _end) in enumerate(student_spans):
        if start >= last:
            continue  # tail beyond the last accepted cut -> dropped
        chunk = bisect.bisect_right(cut, start) - 1
        if 0 <= chunk < n_chunks:
            align_student[t, chunk] = True

    for t in range(n_teacher):
        start = teacher_bounds[t]
        if start >= last:
            continue
        chunk = bisect.bisect_right(cut, start) - 1
        if 0 <= chunk < n_chunks:
            align_teacher[t, chunk] = True

    return align_student, align_teacher, True
