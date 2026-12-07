import hashlib
import json
from unittest.mock import Mock, call

import pytest
from omegaconf import OmegaConf

from recsys.config import run_name_for
from recsys.experiments.grid import expand
from recsys.experiments.tuning import sample_parameters, tuning_jobs


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


# Effective configs and names from bff062c, including the per-run order and tuning precedence.
@pytest.mark.parametrize(("stage", "count", "plain", "tuned"), [
    ("main", 96, "19886c9a807b5859", "9e40d21b37495e47"),
    ("alpha", 126, "c9df965d88c674c9", "5e8c77bb92c360f4"),
    ("temporal", 15, "e457d1d1abf32368", "954cde070f9d09a4"),
    ("negatives", 72, "06f6c363505708f0", "264d582fcb542642"),
    ("smoke", 5, "4203d0ebd497c17a", "d3ab376013509738"),
])
def test_research_protocol(configure, stage, count, plain, tuned):
    base = configure(config_name="base")
    task = configure("task=study").task
    params = {(ds, variant): {"train.lr": 1e-4, "model.dropout": 0.3, "train.weight_decay": 1e-6}
              for ds in ["ml-1m", "beauty5", "beauty", "steam", "ml-1m-ts", "synth"]
              for variant in ["L2_bce", "L4_ce", "L6_ssm_mix", "L7_ssm_logq"]}
    for best, expected in [({}, plain), (params, tuned)]:
        jobs = expand(base, task.sweeps[stage], task.datasets, best)
        assert len(jobs) == count
        assert fingerprint([[j.name, OmegaConf.to_container(j.training, resolve=True)] for j in jobs]) == expected


def test_native_config(configure):
    cfg = configure(config_name="base")
    assert fingerprint(OmegaConf.to_container(cfg)) == "0fcbcad3ccfb24ec"
    assert run_name_for(cfg) == "ml-1m_loo_ssm_mixed_k256_ib256_none_s42"
    cfg = configure("dataset=steam", "loss=gbce", "train.batch_size=64")
    assert (cfg.data.name, cfg.data.max_len, cfg.eval.val_users) == ("steam", 50, 10000)
    assert cfg.train.batch_size == 64 and cfg.loss.name == "gbce"


def test_original_tuning_protocol(configure):
    cfg = configure("task=study")
    task = cfg.task
    jobs = tuning_jobs(configure(config_name="base"), task.sweeps.main, task.datasets, task.tuning, {})
    assert len(jobs) == 14
    assert {j.training.data.name for j in jobs} == {"ml-1m", "beauty5"}
    assert {j.training.train.patience for j in jobs if j.training.loss.name == "bce"} == {30}
    assert list(task.stages) == ["main", "alpha", "temporal", "negatives"]
    assert dict(task.tuning.transfer) == {"beauty": "beauty5", "steam": "beauty5", "ml-1m-ts": "ml-1m"}
    trial = Mock()
    sample_parameters(trial, task.tuning.search_space)
    assert trial.mock_calls == [
        call.suggest_float("train.lr", 1e-4, 3e-3, log=True),
        call.suggest_categorical("model.dropout", [0.1, 0.2, 0.3, 0.5]),
        call.suggest_categorical("train.weight_decay", [0.0, 1e-6, 1e-5, 1e-4]),
    ]
