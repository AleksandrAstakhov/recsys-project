import pytest

from scripts import gpu_queue


class FakeProcess:
    def __init__(self, clock, duration, status):
        self.clock = clock
        self.end = clock[0] + duration
        self.status = status

    def poll(self):
        return self.status if self.clock[0] >= self.end else None


def test_failed_job_retries_alone_even_with_parallel_slots(monkeypatch):
    clock = [0]
    def advance(seconds):
        clock[0] += seconds

    monkeypatch.setattr(gpu_queue.time, "sleep", advance)
    monkeypatch.setattr(gpu_queue.time, "time", lambda: clock[0])
    active, starts = [], []

    def launch(name, device, attempt):
        neighbours = [n for n, p in active if p.poll() is None]
        starts.append((name, attempt, neighbours))
        duration = 6 if name == "other" else 2
        status = 1 if name == "oom" and attempt == 0 else 0
        process = FakeProcess(clock, duration, status)
        active.append((name, process))
        return process

    names = ["oom", "other", "next"]
    assert gpu_queue.run_jobs([(n, n) for n in names], "0", 2, 60, 1, launch) == []
    assert starts == [("oom", 0, []), ("other", 0, ["oom"]), ("oom", 1, []), ("next", 0, [])]


def test_retry_limit_returns_the_failed_job(monkeypatch):
    monkeypatch.setattr(gpu_queue.time, "sleep", lambda _: None)
    attempts = []

    def launch(name, device, attempt):
        attempts.append(attempt)
        return FakeProcess([0], 0, 1)

    assert gpu_queue.run_jobs([("a", "a")], "0", 1, float("inf"), 1, launch) == ["a"]
    assert attempts == [0, 1]


def test_duplicate_devices_do_not_bypass_the_slot_limit():
    with pytest.raises(ValueError):
        gpu_queue.run_jobs([], "0,0", 1, 0, 0, None)
