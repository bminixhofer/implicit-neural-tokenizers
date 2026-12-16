"""Contracts of the OOLONG-synth v2 generator and exporter (synthetic assets, no network)."""

import importlib.util
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).parents[2] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prep = load_script("prepare_oolong_v2_zarr")
export = load_script("export_oolong_v2_eval")

THAI = "ทดสอบข้อความภาษาไทยสำหรับการทดสอบ"


def make_config(tmp_path, **kwargs):
    kwargs.setdefault("context_bytes", 8192)
    kwargs.setdefault("length_slack", 1024)
    kwargs.setdefault("assets_dir", tmp_path / "assets")
    kwargs.setdefault("output_dir", tmp_path / "out")
    kwargs.setdefault("num_workers", 1)
    cfg = prep.Config(**kwargs)
    prep.validate_config(cfg)
    return cfg


def make_assets(cfg, split="train"):
    rng = random.Random(0)
    pools = {}
    for name in cfg.datasets:
        spec = prep.DATASETS[name]
        pools[name] = {
            label: [f"{name} {label} example {i} " + " ".join(rng.choices("abcdefgh", k=rng.randint(3, 12)))
                    for i in range(40)]
            for label in spec.labels
        }
    distractors = [THAI * 40 + f" {i} " + THAI * 40 for i in range(20)] if cfg.distractor_lang else []
    distractor_overhead = cfg.distractor_bytes + 1 if cfg.distractor_lang else 0
    expected = {
        name: max(1, int(cfg.context_target / (40 + prep.LINE_OVERHEAD + distractor_overhead)))
        for name in cfg.datasets
    }
    return prep.Assets(split=split, pools=pools, distractors=distractors, expected_instances=expected)


def instances_from_counts(counts):
    return [
        prep.Instance(text="t", label=label, user="10000", date=prep.DATE_START, distractor="")
        for label, n in counts.items() for _ in range(n)
    ]


@pytest.mark.parametrize("template", prep.TEMPLATES)
def test_questions_follow_official_counting_semantics(template):
    labels = prep.DATASETS["trec_coarse"].labels
    rng = random.Random(1)
    asked = 0
    for _ in range(300):
        counts = {label: rng.randint(0, 30) for label in labels}
        instances = instances_from_counts(counts)
        total = sum(counts.values())
        try:
            q = prep.make_question(rng, instances, labels, (template,))
        except prep.IllPosed:
            continue
        asked += 1
        assert q.template == template
        share = {label: counts[label] / total for label in labels}
        if template == "most_common":
            assert q.answer_type == "label"
            assert counts[q.answer] == max(counts.values())
            assert share[q.answer] - max(share[l] for l in labels if l != q.answer) > prep.SHARE_MARGIN
        elif template == "least_common":
            assert q.answer_type == "label"
            assert counts[q.answer] == min(counts.values())
            assert min(share[l] for l in labels if l != q.answer) - share[q.answer] > prep.SHARE_MARGIN
        elif template == "compare":
            assert q.answer_type == "comparison"
            a = q.text.split("is label '")[1].split("'")[0]
            b = q.text.split("as label '")[1].split("'")[0]
            expected = "more" if counts[a] > counts[b] else "less" if counts[a] < counts[b] else "same"
            assert q.answer == expected
            if q.answer != "same":
                assert abs(share[a] - share[b]) > prep.SHARE_MARGIN
        else:
            assert q.answer_type == "number"
            label = q.text.split("label '")[1].split("'")[0]
            assert q.answer == str(counts[label])
    assert asked > 50


@pytest.mark.parametrize("distractor_lang", ["tha_Thai", None])
def test_rows_respect_budget_and_distractor_contract(tmp_path, distractor_lang):
    cfg = make_config(tmp_path, distractor_lang=distractor_lang, datasets=("spam",))
    assets = make_assets(cfg)
    result = prep.generate_item("spam", item_seed=7, n_questions=1, cfg=cfg, assets=assets)
    (row,) = result.rows
    assert cfg.min_bytes <= prep.byte_len(row.text) <= cfg.context_bytes
    assert row.meta["bytes"] == prep.byte_len(row.text)

    lines = [l for l in row.text.split("\n") if l.startswith("Date: ")]
    assert len(lines) == row.meta["num_examples"]
    n = row.meta["num_examples"]
    assert f"The following lines contain {n} text messages" in row.text
    assert f"Recall: the preceding lines contain {n} text messages" in row.text
    note = "unrelated filler text in Thai"
    assert (note in row.text) == bool(distractor_lang)
    total_distractor = 0
    seen_labels = Counter()
    for line in lines:
        body = line.split(" || Instance: ", 1)[1]
        # Synthetic example texts read "spam <label> example <i> ...".
        start = body.index("spam ")
        snippet, text = body[:start], body[start:]
        seen_labels[text.split(" ")[1]] += 1
        if distractor_lang:
            assert snippet.endswith(" ") and THAI[0] in snippet
            assert 0 < prep.byte_len(snippet.rstrip()) <= cfg.distractor_bytes
            total_distractor += prep.byte_len(snippet.rstrip())
        else:
            assert snippet == ""
    assert row.meta["distractor_bytes"] == total_distractor
    assert Counter(row.meta["label_counts"]) == seen_labels

    # Exporter contract: the row splits at the answer marker into a query ending
    # in "Answer:" and a gold continuation that is the bare answer.
    query, target = export.split_query_target(row.text)
    assert query.endswith("Answer:") and target.strip() == row.meta["answer"]


@pytest.mark.parametrize("dataset, max_distinct", [("trec_coarse", 10), ("spam", 6)])
def test_multi_question_rows_render_distinct_sequential_blocks(tmp_path, dataset, max_distinct):
    cfg = make_config(tmp_path, distractor_lang=None, datasets=(dataset,),
                      questions_per_row=10, question_reserve=256)
    assets = make_assets(cfg)
    result = prep.generate_item(dataset, item_seed=3, n_questions=1, cfg=cfg, assets=assets)
    (row,) = result.rows
    n = row.meta["num_questions"]
    # 2-label spam admits 6 distinct questions at most (most/least, 2 compares, 2 counts).
    assert 1 <= n <= max_distinct and len(row.meta["questions"]) == n
    assert len({q["text"] for q in row.meta["questions"]}) == n
    assert cfg.min_bytes <= prep.byte_len(row.text) <= cfg.context_bytes
    # Sequential blocks, each cut exactly where the RL markers expect.
    assert row.text.count("\n\nQuestion: ") == n and row.text.count("\n\nAnswer: ") == n
    tail = row.text.split("\n\nQuestion: ", 1)[1]
    blocks = tail.split("\n\nQuestion: ")
    for block, q in zip(blocks, row.meta["questions"]):
        assert block == f"{q['text']}\n\nAnswer: {q['answer']}"
    # Flat keys describe the first block (stats + exporter contract).
    assert row.meta["question"] == row.meta["questions"][0]["text"]
    # The 1-block layout is byte-identical to format_sft_row.
    single = prep.format_sft_rows("p", [prep.Question("count", "q?", "3", "number")])
    assert single == prep.format_sft_row(prompt="p", question="q?", answer="3")


def test_instance_stream_is_prefix_consistent(tmp_path):
    cfg = make_config(tmp_path)
    assets = make_assets(cfg)
    draw = prep.draw_context("trec_coarse", assets, random.Random(3))
    short = prep.build_instances(draw, assets, cfg, 10)
    long = prep.build_instances(draw, assets, cfg, 25)
    assert long[:10] == short


def test_pool_split_is_disjoint_per_label():
    rows = [(f"text {i}", "ham" if i % 4 else "spam") for i in range(200)]
    pools = prep.split_pool(rows, ("ham", "spam"), fraction=0.2, seed=1)
    for label in ("ham", "spam"):
        train, eval_ = set(pools["train"][label]), set(pools["eval"][label])
        assert train and eval_ and not (train & eval_)
        assert len(train) + len(eval_) == sum(1 for _, l in rows if l == label)
    assert pools == prep.split_pool(rows, ("ham", "spam"), fraction=0.2, seed=1)


def test_pool_tag_and_names(tmp_path):
    assert prep.pool_tag("tha_Thai") == "oolong_v2_tha"
    assert prep.pool_tag("tha_Thai", 512) == "oolong_v2_tha512"
    assert prep.pool_tag("tha_Thai", 512, chunks=4) == "oolong_v2_tha512_n4"
    assert prep.pool_tag(None) == "oolong_v2_plain"
    with pytest.raises(ValueError):
        make_config(tmp_path, distractor_lang=None, distractor_chunks=4)
    assert prep.pool_tag("tha_Thai", 2048, chunks=8, questions_per_row=10) == "oolong_v2_tha2048_n8_q10"
    assert prep.pool_tag(None, questions_per_row=10) == "oolong_v2_plain_q10"
    cfg = make_config(tmp_path, context_bytes=32768, output_dir=None)
    assert cfg.name == "oolong_v2_tha_32kb"
    assert cfg.output_dir == prep.DEFAULT_OUTPUT_ROOT / "oolong_v2_tha_32kb_sft"


def test_cut_to_bytes_keeps_character_boundaries():
    text = THAI
    for n in range(0, prep.byte_len(text) + 4):
        cut = prep.cut_to_bytes(text, n)
        assert prep.byte_len(cut) <= n and text.startswith(cut)
        if n >= prep.byte_len(text):
            assert cut == text


def is_mark(char):
    import unicodedata
    return unicodedata.category(char).startswith("M")


@pytest.mark.parametrize("chunks", [1, 4, 8])
def test_interleaving_alternates_and_preserves_both_texts(chunks):
    rng = random.Random(1)
    # Real-shaped Thai: spaces every ~40 chars, marks and leading vowels inside.
    snippet = " ".join(THAI * rng.randint(1, 3) for _ in range(6))
    for n_words in (1, 3, 7, 22):
        text = " ".join(f"w{i}" for i in range(n_words))
        body = prep.interleave_distractor(snippet, text, chunks)
        parts = body.split(" ")
        thai = [p for p in parts if p and THAI[0] in p]
        eng = [p for p in parts if p and THAI[0] not in p]
        assert " ".join(eng) == text
        assert "".join(thai) == snippet.replace(" ", "")
        # Alternation: every English run is preceded by a Thai run, and the
        # number of runs is min(chunks, words) (a snippet cut may collapse).
        runs = [k for k, _ in __import__("itertools").groupby(parts, key=lambda p: THAI[0] in p)]
        assert runs[0] is True and runs[-1] is False
        assert len(runs) // 2 <= min(chunks, n_words) and len(runs) % 2 == 0
        if chunks == 1:
            assert body == f"{snippet} {text}"
    for piece in prep.split_distractor(snippet, chunks):
        assert not is_mark(piece[0]) and piece[-1] not in prep.THAI_LEADING_VOWELS


def test_interleaved_rows_keep_the_budget_and_the_note(tmp_path):
    cfg = make_config(tmp_path, distractor_chunks=4, datasets=("trec_coarse",))
    assets = make_assets(cfg)
    result = prep.generate_item("trec_coarse", item_seed=3, n_questions=1, cfg=cfg, assets=assets)
    (row,) = result.rows
    assert cfg.min_bytes <= prep.byte_len(row.text) <= cfg.context_bytes
    assert "is interleaved with unrelated filler text in Thai" in row.text
    lines = [l for l in row.text.split("\n") if l.startswith("Date: ")]
    total_distractor = 0
    for line in lines:
        body = line.split(" || Instance: ", 1)[1]
        parts = body.split(" ")
        thai = [p for p in parts if THAI[0] in p]
        eng = " ".join(p for p in parts if p and THAI[0] not in p)
        assert eng.startswith("trec_coarse ") and THAI[0] in parts[0] and THAI[0] not in parts[-1]
        total_distractor += prep.byte_len(" ".join(thai))
    # Snippet bytes are counted without the spaces the cuts dropped/added.
    assert abs(row.meta["distractor_bytes"] - total_distractor) <= 2 * 8 * len(lines)
    query, target = export.split_query_target(row.text)
    assert query.endswith("Answer:") and target.strip() == row.meta["answer"]
