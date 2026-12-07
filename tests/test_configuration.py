import hashlib
import json
from unittest.mock import Mock, call

import pytest

from scripts.make_sweep import expand
from src.config import auto_run_name, compose_config, load_config, to_dict


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


# Captured from bff062c. Include order, names, overrides and output paths used by resume.
@pytest.mark.parametrize(("stage", "count", "digest"), [
    ("main", 96, "bb0101a2d4bd8165"),
    ("alpha", 126, "89a5c47ab7ef75be"),
    ("temporal", 15, "8bf3fcb8291045ed"),
    ("negatives", 72, "44df99726ac64570"),
    ("smoke", 5, "87c9905bd3797d57"),
])
def test_archived_sweep(stage, count, digest, tmp_path):
    _, jobs, _ = expand(f"configs/sweeps/{stage}.yaml", tuned_dir=tmp_path)
    assert len(jobs) == count
    assert fingerprint(jobs) == digest


def test_default_config_and_legacy_overrides():
    assert fingerprint(to_dict(load_config())) == "0fcbcad3ccfb24ec"
    cfg = load_config(overrides=["train.weight_decay=1e-06", "eval.val_users=null",
                                 "eval.posthoc_betas=[-1.0, 0.1]", 'tag="test=1,2"'])
    assert cfg.train.weight_decay == 1e-6
    assert cfg.eval.val_users is None
    assert list(cfg.eval.posthoc_betas) == [-1, 0.1]
    assert cfg.tag == "test=1,2"
    assert auto_run_name(cfg) == "ml-1m_loo_ssm_mixed_k256_ib256_none_s42"
    with pytest.raises(KeyError):
        load_config(overrides=["train.unknown_key=42"])


def test_hydra_groups_and_precedence():
    cfg = compose_config(overrides=["dataset=steam", "loss=gbce", "train.batch_size=64"])
    assert (cfg.data.name, cfg.data.max_len, cfg.eval.val_users) == ("steam", 50, 10000)
    assert cfg.train.batch_size == 64
    assert cfg.loss.name == "gbce" and cfg.loss.sampler == "uniform"
    assert set(to_dict(cfg)) == set(to_dict(load_config()))
    smoke = compose_config(overrides=["experiment=smoke", "loss=ce"])
    assert smoke.data.name == "synth" and smoke.device == "cpu" and smoke.train.max_epochs == 1


def test_tuned_parameters_are_overridden_by_the_grid(tmp_path):
    (tmp_path / "best.json").write_text(json.dumps({
        "dataset": "steam", "variant": "L2_bce",
        "params": {"model.dropout": 0.3, "train.batch_size": 32, "loss.num_neg": 16, "seed": 99},
    }))
    _, jobs, _ = expand("configs/sweeps/main.yaml", tuned_dir=tmp_path,
                        only=[("data.name", "steam"), ("seed", 1)])
    job = next(job for job in jobs if job["tag"] == "L2_bce")
    cfg = load_config(overrides=job["overrides"])
    assert (cfg.model.dropout, cfg.train.batch_size, cfg.loss.num_neg, cfg.seed) == (0.3, 32, 256, 1)


def test_archived_yml_file_accepts_overrides(tmp_path):
    path = tmp_path / "old-config.yml"
    path.write_text("train:\n  lr: 0.01\n")
    assert load_config(path, ["train.lr=1e-06"]).train.lr == 1e-6


def test_study_preserves_original_protocol():
    from scripts.tune import sample_parameters

    study = compose_config("configs/study.yaml")
    assert list(study.stages) == ["main", "alpha", "temporal", "negatives"]
    assert list(study.tune_datasets) == ["ml-1m", "beauty5"]
    assert dict(study.transfer) == {"beauty": "beauty5", "steam": "beauty5", "ml-1m-ts": "ml-1m"}
    trial = Mock()
    sample_parameters(trial, study.search_space)
    assert trial.mock_calls == [
        call.suggest_float("train.lr", 1e-4, 3e-3, log=True),
        call.suggest_categorical("model.dropout", [0.1, 0.2, 0.3, 0.5]),
        call.suggest_categorical("train.weight_decay", [0.0, 1e-6, 1e-5, 1e-4]),
    ]
