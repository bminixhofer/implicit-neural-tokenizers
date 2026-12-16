"""Host-side pieces of the RL segment layer (scripts/train_rl.py + rl_config).

Covers what the training loop cannot check for itself: that markers cut where
the config says, that a head_tail segment drops its middle at the budget
boundary, that the priority allocator keeps the segment that must survive
intact, and that per-position end bytes stay addressed in the original text
across the elision.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from train_rl import (  # noqa: E402
    allocate_segment_tokens,
    assemble_segments,
    prefix_run_length,
    segment_window_side,
    select_segment_tokens,
    split_texts_at_markers,
)
from zett.rl_config import RLConfig, resolve_segments  # noqa: E402
from zett.rl_rewards import intersect_scored_coverage  # noqa: E402


MARKERS = ("\n\nAnswer: ", "\n\nFinal answer: ")


def math_config(**kwargs):
    """The 3-segment math layout: prompt | cot (head_tail) | summary."""
    base = dict(
        block_size=64,
        int_tokenizer_maxlen=4096,
        rl_segment_markers=MARKERS,
        rl_segment_keep=("whole", "head_tail", "whole"),
        rl_segment_byte_cap=(512, 4096, 512),
        rl_segment_priority=(1, 2, 0),
        rl_segment_head_frac=(0.5, 0.5, 0.5),
        rl_reward_segments=(2,),
        rl_ce_segments=(1, 2),
    )
    base.update(kwargs)
    return RLConfig(**base)


def test_resolve_segments_math_layout():
    segs = resolve_segments(math_config())
    assert [s.index for s in segs] == [0, 1, 2]
    assert [s.end_marker for s in segs] == [MARKERS[0], MARKERS[1], ""]
    assert [s.in_reward for s in segs] == [False, False, True]
    assert [s.in_ce for s in segs] == [False, True, True]


def test_byte_cap_minus_one_inherits_int_tokenizer_maxlen():
    segs = resolve_segments(math_config(rl_segment_byte_cap=(-1, 4096, 512)))
    assert segs[0].byte_cap == 4096


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(rl_segment_keep=("whole", "head_tail")), "one entry per segment"),
        (dict(rl_segment_keep=("whole", "nope", "whole")), "whole|head|tail"),
        (dict(rl_segment_priority=(0, 0, 1)), "permutation"),
        (dict(rl_reward_segments=(7,)), "out of range"),
        (dict(rl_segment_head_frac=(0.5, 1.5, 0.5)), "head_frac"),
    ],
)
def test_resolve_segments_rejects(kwargs, match):
    with pytest.raises(ValueError, match=match):
        resolve_segments(math_config(**kwargs))


def test_single_segment_default_is_valid():
    segs = resolve_segments(RLConfig(block_size=64, int_tokenizer_maxlen=512))
    assert len(segs) == 1 and segs[0].keep == "whole"


def test_split_at_markers_keeps_the_marker_with_the_preceding_segment():
    text = "Problem: p\n\nAnswer: reasoning\n\nFinal answer: \\boxed{3}"
    (segs,) = split_texts_at_markers([text], MARKERS)
    assert segs == [
        "Problem: p\n\nAnswer: ",
        "reasoning\n\nFinal answer: ",
        "\\boxed{3}",
    ]
    assert "".join(segs) == text        # a split is a partition, never a rewrite


def test_split_at_markers_is_utf8_safe_on_multibyte_text():
    text = "प्रश्न\n\nAnswer: उत्तर\n\nFinal answer: ३"
    (segs,) = split_texts_at_markers([text], MARKERS)
    assert "".join(segs) == text


def test_split_at_markers_requires_configured_order():
    text = "p\n\nFinal answer: x\n\nAnswer: y"
    with pytest.raises(ValueError, match="configured order"):
        split_texts_at_markers([text], MARKERS)


def test_split_at_markers_requires_every_marker():
    with pytest.raises(ValueError, match="not found"):
        split_texts_at_markers(["no marker here"], MARKERS)


def test_split_at_markers_rejects_a_stray_occurrence():
    # The CoT quotes the marker: under exactly-once semantics that was an error,
    # and it still is -- the list consumes one, the text holds two.
    text = "p\n\nAnswer: see\n\nAnswer: again\n\nFinal answer: 3"
    with pytest.raises(ValueError, match="occurs 2x"):
        split_texts_at_markers([text], MARKERS)


QA_MARKERS = ("\n\nQuestion:", "\nAnswer:") * 3


def test_split_at_repeated_markers_walks_the_blocks_in_sequence():
    text = "Prompt: ctx\n\nQuestion: q1\n\nAnswer: a1\n\nQuestion: q2\n\nAnswer: a2\n\nQuestion: q3\n\nAnswer: a3"
    (segs,) = split_texts_at_markers([text], QA_MARKERS)
    assert segs == [
        "Prompt: ctx\n\nQuestion:", " q1\n\nAnswer:", " a1\n\nQuestion:",
        " q2\n\nAnswer:", " a2\n\nQuestion:", " q3\n\nAnswer:", " a3",
    ]
    assert "".join(segs) == text


def test_split_missing_tail_leaves_empty_trailing_segments():
    text = "Prompt: ctx\n\nQuestion: q1\n\nAnswer: a1\n\nQuestion: q2\n\nAnswer: a2"
    with pytest.raises(ValueError, match="not found"):
        split_texts_at_markers([text], QA_MARKERS)
    (segs,) = split_texts_at_markers([text], QA_MARKERS, allow_missing_tail=True)
    assert len(segs) == len(QA_MARKERS) + 1
    assert segs[4] == " a2" and segs[5:] == ["", ""]
    assert "".join(segs) == text
    # The found prefix must still consume every occurrence: an answer block
    # without its question marker is a malformed row, not a short one.
    with pytest.raises(ValueError, match="occurs"):
        split_texts_at_markers([text + "\nAnswer: stray"], QA_MARKERS, allow_missing_tail=True)


def test_resolve_segments_accepts_repeated_markers():
    segs = resolve_segments(RLConfig(
        int_tokenizer_maxlen=4096,
        rl_segment_markers=QA_MARKERS,
        rl_segment_keep=("tail",) + ("whole",) * 6,
        rl_segment_byte_cap=(-1,) * 7,
        rl_segment_priority=(6, 0, 1, 2, 3, 4, 5),
        rl_segment_head_frac=(0.5,) * 7,
        rl_reward_segments=(2, 4, 6),
        rl_ce_segments=(2, 4, 6),
        rl_segment_allow_missing_tail=True,
    ))
    assert [s.end_marker for s in segs] == [*QA_MARKERS, ""]
    assert [s.in_reward for s in segs] == [False, False, True, False, True, False, True]


def test_only_tail_segments_anchor_their_window_to_the_end():
    """head_tail reads from the start: its split is a token-space decision made
    after decoding, so it needs the whole segment in one window."""
    segs = resolve_segments(math_config())
    assert [segment_window_side(s) for s in segs] == ["head", "head", "head"]
    (tail_seg,) = resolve_segments(math_config(
        rl_segment_markers=(), rl_segment_keep=("tail",),
        rl_segment_byte_cap=(512,), rl_segment_priority=(0,), rl_segment_head_frac=(0.5,),
        rl_reward_segments=(0,), rl_ce_segments=(0,),
    ))
    assert segment_window_side(tail_seg) == "tail"


def segs_for(**kwargs):
    return resolve_segments(math_config(**kwargs))


def test_select_keeps_everything_when_the_budget_allows():
    for seg in segs_for():
        assert list(select_segment_tokens(5, 5, seg)) == [0, 1, 2, 3, 4]


def test_select_head_and_tail_are_contiguous_runs():
    prompt, cot, summary = segs_for()
    assert list(select_segment_tokens(10, 3, prompt)) == [0, 1, 2]   # whole -> head
    (tail_seg,) = segs_for(
        rl_segment_markers=(), rl_segment_keep=("tail",),
        rl_segment_byte_cap=(512,), rl_segment_priority=(0,), rl_segment_head_frac=(0.5,),
        rl_reward_segments=(0,), rl_ce_segments=(0,),
    )
    assert list(select_segment_tokens(10, 3, tail_seg)) == [7, 8, 9]


def test_select_head_tail_drops_the_middle_at_the_budget_boundary():
    _, cot, _ = segs_for()
    # 20 decoded, budget 8, head_frac 0.5 -> first 4 and last 4; the gap is the
    # elision and lands exactly where the budget ran out.
    assert list(select_segment_tokens(20, 8, cot)) == [0, 1, 2, 3, 16, 17, 18, 19]


def test_select_head_tail_respects_head_frac():
    _, cot, _ = segs_for(rl_segment_head_frac=(0.5, 0.25, 0.5))
    # 8 kept, a quarter to the head: first 2 and last 6, still 8 tokens total.
    assert list(select_segment_tokens(20, 8, cot)) == [0, 1, 14, 15, 16, 17, 18, 19]


def test_allocator_serves_strict_priority_order():
    segs = segs_for()                      # priorities: prompt 1, cot 2, summary 0
    # Everything wants far more than the 64-token budget.
    keep = allocate_segment_tokens([100, 100, 100], segs, block_size=64)
    prompt, cot, summary = keep
    assert sum(keep) == 64
    # Priority is the ONLY thing that decides: the summary takes the whole budget
    # and nothing downstream can claw it back.
    assert (summary, prompt, cot) == (64, 0, 0)


def test_allocator_gives_the_cot_the_slack_when_the_ends_are_short():
    segs = segs_for()
    keep = allocate_segment_tokens([10, 100, 6], segs, block_size=64)
    prompt, cot, summary = keep
    assert (summary, prompt) == (6, 10)    # both fit entirely
    assert cot == 64 - 16                  # CoT absorbs the rest


def test_a_large_reward_segment_is_never_starved_by_a_later_one():
    """The regression this replaces: a token floor on the CoT let it truncate the
    summary, which is exactly the segment that must survive intact."""
    segs = segs_for()
    keep = allocate_segment_tokens([50, 5000, 60], segs, block_size=64)
    prompt, cot, summary = keep
    assert summary == 60                   # served in full, floors or not
    assert prompt == 4 and cot == 0


def test_allocator_never_exceeds_the_budget_or_a_segment_count():
    segs = segs_for()
    for counts in ([0, 0, 0], [1, 2, 3], [70, 70, 70], [64, 0, 64]):
        keep = allocate_segment_tokens(counts, segs, block_size=64)
        assert sum(keep) <= 64
        assert all(0 <= k <= c for k, c in zip(keep, counts))


def fake_decode(ids_per_text, *, byte_start, surface_lengths, n_slots):
    """A minimal decoded-dict stand-in: [B, S] ids + attention mask."""
    B = len(ids_per_text)
    S = max((len(x) for x in ids_per_text), default=1)
    ids = np.zeros((B, S), np.int32)
    attn = np.zeros((B, S), bool)
    for b, row in enumerate(ids_per_text):
        ids[b, :len(row)] = row
        attn[b, :len(row)] = True
    return {
        "input_ids": ids,
        "attention_mask": attn,
        "byte_start": np.asarray(byte_start, np.int64),
        "surface_lengths": surface_lengths,
        "surface_form_matrix": np.zeros((n_slots, 4), np.uint8),
        "int_embed": np.zeros(3, np.float32),
    }


LENGTHS = np.full(50, 2, np.uint32)     # every token covers 2 bytes


def test_assemble_concatenates_in_text_order_with_per_segment_masks():
    segs = segs_for()
    decoded = [
        fake_decode([[1, 2]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
        fake_decode([[3, 4, 5]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
        fake_decode([[6, 7]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
    ]
    merged, aux = assemble_segments(decoded, segs, block_size=64)
    n = int(merged["attention_mask"][0].sum())
    assert n == 7
    assert list(merged["input_ids"][0, :n]) == [1, 2, 3, 4, 5, 6, 7]
    # Masks follow segment membership: reward = {2}, ce = {1, 2}.
    assert list(aux["segment_id"][0, :n]) == [0, 0, 1, 1, 1, 2, 2]
    assert list(merged["reward_keep_mask"][0, :n]) == [False] * 5 + [True] * 2
    assert list(merged["ce_keep_mask"][0, :n]) == [False, False] + [True] * 5


def test_end_byte_tracks_the_original_text_per_segment():
    segs = segs_for()
    decoded = [
        fake_decode([[1]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
        fake_decode([[3, 4]], byte_start=[20], surface_lengths=LENGTHS, n_slots=50),
        fake_decode([[6]], byte_start=[90], surface_lengths=LENGTHS, n_slots=50),
    ]
    _, aux = assemble_segments(decoded, segs, block_size=64)
    # prompt: 0+2 | cot: 20+2, 20+4 | summary: 90+2
    assert list(aux["end_byte"][0, :4]) == [2, 22, 24, 92]


def test_head_tail_end_bytes_jump_across_the_elision():
    """The kept tail tokens must carry the end bytes they had in the FULL decode,
    not a cumsum over the kept subset -- otherwise the gap silently closes."""
    segs = segs_for()
    decoded = [
        fake_decode([[]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
        # 10 CoT tokens from byte 100 -> ends 102,104,...,120. Budget keeps 4:
        # head [0,1] (ends 102,104) and tail [8,9] (ends 118,120).
        fake_decode([list(range(1, 11))], byte_start=[100],
                    surface_lengths=LENGTHS, n_slots=50),
        fake_decode([[]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
    ]
    merged, aux = assemble_segments(decoded, segs, block_size=4)
    n = int(merged["attention_mask"][0].sum())
    assert n == 4
    assert list(merged["input_ids"][0, :n]) == [1, 2, 9, 10]
    assert list(aux["end_byte"][0, :n]) == [102, 104, 118, 120]
    assert aux["elided"][1] == 1


def test_whole_segment_truncation_is_reported():
    segs = segs_for()
    decoded = [
        fake_decode([list(range(1, 41))], byte_start=[0], surface_lengths=LENGTHS,
                    n_slots=50),
        fake_decode([[]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
        fake_decode([list(range(1, 41))], byte_start=[0], surface_lengths=LENGTHS,
                    n_slots=50),
    ]
    _, aux = assemble_segments(decoded, segs, block_size=16)
    assert aux["whole_truncated"][0] == 1      # prompt was cut
    assert aux["whole_truncated"][2] == 1      # summary too
    assert aux["dropped"].sum() > 0


def test_prefix_run_length_follows_segment_semantics():
    prompt, cot, _ = segs_for()
    assert prefix_run_length(5, 5, prompt) == 5      # whole -> one prefix run
    assert prefix_run_length(8, 20, cot) == 4        # head_frac 0.5
    # A fully covered head_tail still splits: the tail half stays
    # suffix-anchored so both branches agree on run membership even when only
    # one of them was truncated.
    assert prefix_run_length(20, 20, cot) == 10
    (tail_seg,) = segs_for(
        rl_segment_markers=(), rl_segment_keep=("tail",),
        rl_segment_byte_cap=(512,), rl_segment_priority=(0,),
        rl_segment_head_frac=(0.5,),
        rl_reward_segments=(0,), rl_ce_segments=(0,),
    )
    assert prefix_run_length(3, 10, tail_seg) == 0
    assert prefix_run_length(10, 10, tail_seg) == 0  # fully kept, still suffix


def test_assemble_emits_prefix_and_suffix_run_ids():
    segs = segs_for()
    decoded = [
        fake_decode([[]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
        fake_decode([list(range(1, 11))], byte_start=[100],
                    surface_lengths=LENGTHS, n_slots=50),
        fake_decode([[6]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
    ]
    merged, aux = assemble_segments(decoded, segs, block_size=5)
    n = int(merged["attention_mask"][0].sum())
    # cot keeps head [0, 1] and tail [8, 9], then the summary token.
    assert list(aux["segment_id"][0, :n]) == [1, 1, 1, 1, 2]
    assert list(aux["run_id"][0, :n]) == [0, 0, 1, 1, 0]
    assert (aux["run_id"][0, n:] == -1).all()


def stacked_branch(merged, aux):
    """[B, S] assembly outputs -> the [K=1, B, S] arrays the intersection takes."""
    return (
        np.stack([merged["reward_keep_mask"]]),
        np.stack([aux["segment_id"]]),
        np.stack([aux["run_id"]]),
        np.stack([aux["end_byte"]]),
        np.stack([aux["token_byte_lengths"]]),
    )


def scored_bytes(mask, seg_id, end_byte, byte_len):
    """The set of (segment, absolute byte) pairs a branch's reward covers."""
    out = set()
    for k, b, s in np.argwhere(mask):
        e, l = int(end_byte[k, b, s]), int(byte_len[k, b, s])
        out.update((int(seg_id[k, b, s]), byte) for byte in range(e - l, e))
    return out


def test_intersection_equalizes_the_paired_byte_sets_exactly():
    """Two tokenizations of the same text, both budget-cut: after the
    intersection, the reward covers the SAME (segment, byte) set in both."""
    segs = segs_for(rl_reward_segments=(1, 2))
    lengths_b = np.full(50, 4, np.uint32)
    lengths_b[20] = 2                       # so both summaries cover [0, 2)
    # Branch A: 10 x 2-byte CoT tokens; branch B: 5 x 4-byte ones. Budget 4 ->
    # summary + 3 CoT tokens each, elided at branch-specific byte offsets.
    branch = {}
    for name, cot_ids, table, summary_id in (
        ("a", list(range(1, 11)), LENGTHS, 6),
        ("b", list(range(1, 6)), lengths_b, 20),
    ):
        decoded = [
            fake_decode([[]], byte_start=[0], surface_lengths=table, n_slots=50),
            fake_decode([cot_ids], byte_start=[100], surface_lengths=table,
                        n_slots=50),
            fake_decode([[summary_id]], byte_start=[0], surface_lengths=table,
                        n_slots=50),
        ]
        branch[name] = stacked_branch(*assemble_segments(decoded, segs,
                                                         block_size=4))
    masks, stats = intersect_scored_coverage(
        *(tuple(branch[n][i] for n in "ab") for i in range(5)),
        reward_segment_ids=[1, 2],
    )
    covered = [
        scored_bytes(m, br[1], br[3], br[4])
        for m, br in zip(masks, (branch["a"], branch["b"]))
    ]
    assert covered[0] == covered[1]
    # CoT heads share no boundary past their common start (102 vs 104) and are
    # dropped; the tails agree on byte 116, so both keep exactly [116, 120);
    # the summaries were never cut. 100 is addressed in the ORIGINAL text.
    assert covered[0] == (
        {(1, byte) for byte in range(116, 120)} | {(2, 0), (2, 1)}
    )
    # A offered 3 CoT + 1 summary and kept 2 + 1; B kept 1 + 1.
    assert (stats["offered"], stats["kept"]) == (8, 5)
    assert stats["dropped_fraction"] == pytest.approx(3 / 8)


def test_intersection_drops_a_run_the_other_branch_never_scored():
    segs = segs_for(rl_reward_segments=(1, 2))
    kwargs = dict(byte_start=[0], surface_lengths=LENGTHS, n_slots=50)
    branch = {}
    for name, cot_ids in (("a", [1, 2, 3]), ("b", [])):
        decoded = [
            fake_decode([[]], **kwargs),
            fake_decode([cot_ids], **kwargs),
            fake_decode([[6]], **kwargs),
        ]
        branch[name] = stacked_branch(*assemble_segments(decoded, segs,
                                                         block_size=8))
    masks, _ = intersect_scored_coverage(
        *(tuple(branch[n][i] for n in "ab") for i in range(5)),
        reward_segment_ids=[1, 2],
    )
    # B decoded no CoT at all -> no common bytes there: A's CoT reward is
    # cleared too, while both summaries survive.
    seg_id = branch["a"][1]
    assert not masks[0][seg_id == 1].any()
    assert masks[0][seg_id == 2].all() and masks[1][branch["b"][1] == 2].all()


def test_intersection_is_a_noop_when_coverage_matches():
    segs = segs_for(rl_reward_segments=(1, 2))
    decoded = [
        fake_decode([[]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
        fake_decode([list(range(1, 11))], byte_start=[100],
                    surface_lengths=LENGTHS, n_slots=50),
        fake_decode([[6]], byte_start=[0], surface_lengths=LENGTHS, n_slots=50),
    ]
    branch = stacked_branch(*assemble_segments(decoded, segs, block_size=64))
    masks, stats = intersect_scored_coverage(
        *((arr, arr.copy()) for arr in branch),
        reward_segment_ids=[1, 2],
    )
    assert (masks[0] == branch[0]).all() and (masks[1] == branch[0]).all()
    assert stats["dropped_fraction"] == 0.0
