"""Schedule subprocesses on GPU slots. A retry gets the whole device to itself."""
import os
import subprocess
import time
from collections import deque


def start_worker(command, device, log_path, attempt):
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["CUDA_VISIBLE_DEVICES"] = "" if device == "cpu" else device
    with open(log_path, "a" if attempt else "w") as log:
        print(f"[attempt {attempt + 1}, device {device}]", file=log, flush=True)
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)


def run_jobs(jobs, devices, per_gpu, deadline, retries, launch):
    """jobs is a sequence of (name, payload); launch(payload, device, attempt) returns a process."""
    devices = [d.strip() for d in devices.split(",")]
    if not all(devices) or len(set(devices)) != len(devices) or per_gpu < 1 or retries < 0:
        raise ValueError("use distinct devices, per_gpu >= 1 and retries >= 0")
    pending = deque((name, payload, 0) for name, payload in jobs)
    retry_queue = deque()
    running = {device: [] for device in devices}
    failed = []
    while pending or retry_queue or any(running.values()):
        for workers in running.values():
            for worker in workers.copy():
                process, name, payload, attempt = worker
                status = process.poll()
                if status is None:
                    continue
                workers.remove(worker)
                if status == 0:
                    print(f"[ok] {name}", flush=True)
                elif attempt < retries:
                    retry_queue.append((name, payload, attempt + 1))
                    print(f"[exit {status}] {name}: queued for an exclusive retry", flush=True)
                else:
                    failed.append(name)
                    print(f"[failed {status}] {name}", flush=True)

        if time.time() < deadline:
            for device, workers in running.items():
                if retry_queue:
                    if not workers:
                        name, payload, attempt = retry_queue.popleft()
                        workers.append((launch(payload, device, attempt), name, payload, attempt))
                    continue
                if any(attempt for _, _, _, attempt in workers):
                    continue
                while pending and len(workers) < per_gpu:
                    name, payload, attempt = pending.popleft()
                    workers.append((launch(payload, device, attempt), name, payload, attempt))
        if not any(running.values()):
            if pending or retry_queue:
                print(f"time budget reached: {len(pending) + len(retry_queue)} jobs left", flush=True)
            break
        time.sleep(2)
    return failed
