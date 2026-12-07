"""Run a jobs file on several GPUs in parallel, resumable.

- Skips jobs whose result.json already exists, so a Kaggle session can be restarted and continue where it stopped.
- Each GPU runs one job by default. Retries always get an exclusive slot.
- Stops launching new jobs after --hours so that the session finishes before Kaggle's 12h limit.

    python scripts/run_queue.py jobs/main.jsonl --gpus 0,1 --per_gpu 2 --hours 11
    python scripts/run_queue.py jobs/smoke.jsonl --gpus cpu
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.gpu_queue import run_jobs, start_worker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids, or 'cpu'")
    ap.add_argument("--per_gpu", type=int, default=1)
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--log_dir", default="results/logs")
    ap.add_argument("--filter", default=None, help="substring that run_name must contain")
    ap.add_argument("--retries", type=int, default=2, help="re-queue a failed run this many times")
    a = ap.parse_args()

    with open(a.jobs) as f:
        jobs = [json.loads(l) for l in f if l.strip()]
    if a.filter:
        jobs = [j for j in jobs if a.filter in j["run_name"]]
    todo = [j for j in jobs if not os.path.exists(os.path.join(j["output_dir"], j["run_name"], "result.json"))]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    os.makedirs(a.log_dir, exist_ok=True)

    deadline = time.time() + a.hours * 3600

    def launch(job, device, attempt):
        remaining_h = max(0.05, (deadline + 1800 - time.time()) / 3600)
        overrides = [*job["overrides"], f"train.max_hours={remaining_h:.3f}"]
        if device == "cpu":
            overrides.append("device=cpu")
        command = [sys.executable, "-m", "src.train"]
        if "config" in job:
            command.extend(["--config", job["config"]])
        log_path = os.path.join(a.log_dir, job["run_name"] + ".log")
        return start_worker([*command, "--set", *overrides], device, log_path, attempt)

    failed = run_jobs([(job["run_name"], job) for job in todo], a.gpus, a.per_gpu,
                      deadline, a.retries, launch)
    if failed:
        raise SystemExit("Failed runs: " + ", ".join(failed))


if __name__ == "__main__":
    main()
