"""End-to-end: every loss/sampler/correction trains for one epoch on tiny synthetic data and writes a result."""
import json
import os
import subprocess
import sys

import pytest

from src.config import load_config
from src.train import train

pytestmark = pytest.mark.smoke

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CASES = [
    ["loss.name=bce", "loss.sampler=uniform", "loss.num_neg=1"],
    ["loss.name=bce", "loss.sampler=pop", "loss.num_neg=8"],
    ["loss.name=gbce", "loss.sampler=uniform", "loss.num_neg=8"],
    ["loss.name=ce"],
    ["loss.name=ssm", "loss.sampler=uniform", "loss.correction=none"],
    ["loss.name=ssm", "loss.sampler=inbatch", "loss.correction=none"],
    ["loss.name=ssm", "loss.sampler=mixed", "loss.correction=logq", "loss.alpha=0.5"],
    ["loss.name=ssm", "loss.sampler=mixed", "loss.correction=corrected", "loss.alpha=1.0"],
    ["loss.name=ce", "data.split=temporal"],
]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts/make_synthetic.py"), "--users", "300",
                    "--items", "150", "--max_len", "20", "--out_dir", str(d)], check=True, cwd=ROOT)
    return str(d)


@pytest.mark.parametrize("case", CASES, ids=["_".join(c) for c in CASES])
def test_train_one_epoch(case, data_dir, tmp_path):
    cfg = load_config(os.path.join(ROOT, "configs/base.yaml"), case + [
        f"data.dir={data_dir}", "data.name=synth", "data.max_len=20", "train.max_epochs=1",
        "loss.num_inbatch=16", f"output_dir={tmp_path}", "device=cpu", "eval.topk_save=20"])
    if "loss.num_neg" not in " ".join(case):
        cfg.loss.num_neg = 16
    res = train(cfg, verbose=False)
    assert res["test"]["ndcg@10"] >= 0
    path = os.path.join(str(tmp_path), res["run_name"], "result.json")
    assert json.load(open(path))["stop_reason"] in ("max_epochs", "early_stop")
