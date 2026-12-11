from threading import Barrier, Lock
from types import SimpleNamespace

import pytest

from recsys.experiments.queue import resolve_devices, run_jobs


def test_devices_run_concurrently_and_each_job_retries_in_its_slot(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    barrier = Barrier(2, timeout=5)
    lock = Lock()
    active, calls = set(), []

    def execute(job, device, attempt, deadline, logs):
        with lock:
            assert device not in active
            active.add(device)
            calls.append((job.name, device, attempt))
        if attempt == 0:
            barrier.wait()
        with lock:
            active.remove(device)
        return int(attempt == 0)

    jobs = [SimpleNamespace(name=name) for name in ("first", "second")]
    run_jobs(jobs, ["0", "1"], float("inf"), 1, None, execute)
    for job in jobs:
        attempts = [(device, attempt) for name, device, attempt in calls if name == job.name]
        assert attempts == [(attempts[0][0], 0), (attempts[0][0], 1)]


def test_worker_failure_is_reported():
    with pytest.raises(RuntimeError, match="bad"):
        run_jobs([SimpleNamespace(name="bad")], ["cpu"], float("inf"), 0, "logs", lambda *args: 1)


def test_duplicate_devices_and_expired_budget():
    with pytest.raises(ValueError):
        run_jobs([], [0, "0"], 0, 1, None)
    run_jobs([SimpleNamespace(name="pending")], ["cpu"], 0, 1, None, lambda *args: pytest.fail("launched"))

def test_inherited_gpu_allocation():
    assert resolve_devices([1, 0], "3,GPU-abc") == ["GPU-abc", "3"]
    assert resolve_devices(["cpu"], "") == ["cpu"]
    with pytest.raises(ValueError):
        resolve_devices([2], "3,4")
    with pytest.raises(ValueError):
        resolve_devices([0], "")
