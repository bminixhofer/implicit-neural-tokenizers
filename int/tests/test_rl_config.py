from pathlib import Path

import pytest
import yaml

from int.config import Config, _from_dict, _merge_dicts
from zett.rl_config import RLConfig, es_schedule_coeff, parse_es_sampling_mode, resolve_schedule, validate


def test_resolve_none_es_sampling_mode():
    mode = parse_es_sampling_mode("none")
    assert mode.kind == "none"
    assert mode.sigma is None


@pytest.mark.parametrize("value", ["nes", "nes:0.0", "nes:-0.5", "nes:0.4:0.1", "none:0.0", "unknown:0.5", "cma:0.4"])
def test_invalid_es_sampling_modes_raise(value):
    with pytest.raises(ValueError):
        parse_es_sampling_mode(value)


def test_lr_schedule_mirrors_warmup_then_linear_decay_to_zero():
    config = RLConfig(warmup_steps=50, num_steps=500)
    schedule = resolve_schedule(config, "lr")
    assert schedule.kind == "lr" and schedule.warmup_steps == 50
    assert es_schedule_coeff(schedule, 0, 500) == 0.0
    assert es_schedule_coeff(schedule, 25, 500) == pytest.approx(0.5)
    assert es_schedule_coeff(schedule, 50, 500) == 1.0
    assert es_schedule_coeff(schedule, 275, 500) == pytest.approx(0.5)
    assert es_schedule_coeff(schedule, 500, 500) == 0.0
    assert es_schedule_coeff(resolve_schedule(config, "constant"), 0, 500) == 1.0


def pg_config(**overrides):
    return RLConfig(**{"rl_mode": "policy_grad", "es_sampling_mode": "nes:5.12", **overrides})


@pytest.mark.parametrize("overrides", [
    dict(int_temperature=1.0, tok_temperature=1.0),
    dict(int_temperature=1.0),
    dict(tok_temperature=1.0),
    dict(tok_temperature=1.0, es_sampling_mode="none", lr=0.0),
])
def test_policy_grad_configs_validate(overrides):
    validate(pg_config(**overrides))


@pytest.mark.parametrize(("overrides", "match"), [
    (dict(), "sampled half"),
    # The embedding has no level-2 gradient: under "none" it stays at the reference.
    (dict(tok_temperature=1.0, es_sampling_mode="none"), "lr=0"),
    (dict(tok_temperature=1.0, es_sampling_mode="none", lr=0.0, rl_fixed_tokenizer="t.json"), "rl_fixed_tokenizer"),
    (dict(rl_mode="embedding_es", tok_temperature=1.0), "policy_grad"),
])
def test_policy_grad_rejections(overrides, match):
    with pytest.raises(ValueError, match=match):
        validate(pg_config(**overrides))


def test_paper_yaml_configs_validate():
    root = Path(__file__).resolve().parents[2] / "configs"

    def load_merged(cls, names, overrides=None):
        merged = {}
        for name in names:
            merged = _merge_dicts(merged, yaml.safe_load((root / name).read_text()) or {})
        if overrides:
            merged = _merge_dicts(merged, overrides)
        return _from_dict(cls, merged)

    int_cfg = load_merged(Config, ["int_1000.yaml"])
    assert int_cfg.vocab.hidden_size == 768 and int_cfg.tok_function.ctx_dim == 8

    for task in ("cute", "gsm_arith", "oolong", "code_fim"):
        for model in ("qwen3", "llama"):
            files = ["rl_base.yaml", f"rl_{task}.yaml"]
            ov = {}
            if model == "llama":
                files.append("rl_llama.yaml")
                if task == "code_fim":
                    ov["int_special_tokens"] = [
                        "<|end_of_text|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"
                    ]
            validate(load_merged(RLConfig, files, ov))
            validate(load_merged(
                RLConfig, files,
                {**ov, "es_sampling_mode": "none", "rl_fixed_tokenizer": "/tmp/tok",
                 "hypernet": {"int_embedding_kind": "none"}},
            ))

    for lang in ("ell_Grek", "kor_Hang", "tur_Latn", "heb_Hebr"):
        validate(load_merged(RLConfig, ["rl_base.yaml", "rl_transfer.yaml"], {"rl_language": lang}))
        validate(load_merged(
            RLConfig, ["rl_base.yaml", "rl_transfer.yaml"],
            {"rl_language": lang, "es_sampling_mode": "none", "rl_fixed_tokenizer": "/tmp/tok",
             "hypernet": {"int_embedding_kind": "none"}},
        ))
