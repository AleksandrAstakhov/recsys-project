"""Run a jobs file on several GPUs in parallel, resumable.

- Skips jobs whose result.json already exists, so a Kaggle session can be restarted and continue where it stopped.
- Runs `per_gpu` jobs per GPU at once (small SASRec models leave a T4 mostly idle, 2 per GPU is a good default).
- Stops launching new jobs after --hours so that the session finishes before Kaggle's 12h limit.

    python scripts/run_queue.py jobs/main.jsonl --gpus 0,1 --per_gpu 2 --hours 11
    python scripts/run_queue.py jobs/smoke.jsonl --gpus cpu
"""
import argparse
import json
import os
import subprocess
import sys
import time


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

    slots = []
    for g in a.gpus.split(","):
        slots += [g] * a.per_gpu
    running = {}  # slot index -> (Popen, job, start)
    deadline = time.time() + a.hours * 3600
    failed, finished = [], 0
    while todo or running:
        for s, (p, j, st) in list(running.items()):
            if p.poll() is not None:
                ok = p.returncode == 0
                finished += ok
                if not ok:
                    j["tries"] = j.get("tries", 0) + 1
                    if j["tries"] <= a.retries:
                        todo.append(j)          # retried at the end of the queue, when the GPU is less crowded
                    else:
                        failed.append(j["run_name"])
                tag = "ok" if ok else ("FAIL, will retry" if j["run_name"] not in failed else "FAIL")
                print(f"[{tag}] {j['run_name']} ({(time.time() - st) / 60:.1f} min, "
                      f"{finished} done, {len(todo)} left)", flush=True)
                del running[s]
        for s, dev in enumerate(slots):
            if s in running or not todo or time.time() > deadline:
                continue
            j = todo.pop(0)
            env = dict(os.environ)
            # many processes share the machine: keep each one from grabbing every CPU core
            env.setdefault("OMP_NUM_THREADS", "2")
            # less fragmentation of the shared GPU memory between many processes
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            env.setdefault("MKL_NUM_THREADS", "2")
            ov = list(j["overrides"])
            # a job may train until 30 min after the launch deadline, then it evaluates the best checkpoint
            remaining_h = max(0.05, (deadline + 1800 - time.time()) / 3600)
            ov.append(f"train.max_hours={remaining_h:.3f}")
            if dev == "cpu":
                ov.append("device=cpu")
            else:
                env["CUDA_VISIBLE_DEVICES"] = dev
            log = open(os.path.join(a.log_dir, j["run_name"] + ".log"), "w")
            p = subprocess.Popen([sys.executable, "-m", "src.train", "--set", *ov], stdout=log,
                                 stderr=subprocess.STDOUT, env=env)
            running[s] = (p, j, time.time())
        if time.time() > deadline and not running:
            print(f"time budget reached, {len(todo)} jobs left for the next session")
            break
        time.sleep(2)
    if failed:
        print("failed runs (see results/logs):", *failed, sep="\n  ")


if __name__ == "__main__":
    main()
