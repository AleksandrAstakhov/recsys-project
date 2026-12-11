"""One sequential consumer per device. Each attempt starts in a fresh Python process."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

from omegaconf import OmegaConf


def run_worker(job, device, attempt, deadline, logs):
    cfg = job.training.copy()
    cfg.device = "cpu" if device == "cpu" else "cuda"
    if job.tuning is None:
        cfg.train.max_hours = round(max(0.05, (deadline - time.monotonic() + 1800) / 3600), 3)
    payload = OmegaConf.to_yaml({"training": cfg, "tuning": job.tuning}, resolve=True)
    env = os.environ.copy()
    env.pop("RECSYS_S3_JSON", None)
    env["CUDA_VISIBLE_DEVICES"] = "" if device == "cpu" else device
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    path = Path(logs) / f"{job.name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if attempt else "w") as log:
        print(f"[attempt {attempt + 1}, device {device}]", file=log, flush=True)
        return subprocess.run([sys.executable, "-m", "recsys.experiments.worker"], input=payload, text=True,
                              env=env, stdout=log, stderr=subprocess.STDOUT).returncode


def resolve_devices(requested, visible):
    """Translate local CUDA ordinals to the IDs exposed by the shell or cluster."""
    allowed = None if visible is None else [x.strip() for x in visible.split(",") if x.strip() and x.strip() != "-1"]
    devices = []
    for value in requested:
        index = str(value).strip()
        if index == "cpu":
            devices.append(index)
            continue
        if not index.isdecimal() or (allowed is not None and int(index) >= len(allowed)):
            raise ValueError(f"GPU ordinal {index!r} is outside CUDA_VISIBLE_DEVICES={visible!r}")
        devices.append(str(int(index)) if allowed is None else allowed[int(index)])
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("devices must be a non-empty list of distinct device IDs")
    return devices


def run_jobs(jobs, devices, deadline, retries, logs, execute=run_worker):
    devices = resolve_devices(devices, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if retries < 0:
        raise ValueError("retries must be non-negative")
    pending = Queue()
    for job in jobs:
        pending.put(job)

    def consume(device):
        failed = []
        while time.monotonic() < deadline:
            try:
                job = pending.get_nowait()
            except Empty:
                break
            for attempt in range(retries + 1):
                status = execute(job, device, attempt, deadline, logs)
                print(f"[exit {status}] {job.name} on {device}, attempt {attempt + 1}", flush=True)
                if status == 0:
                    break
                if attempt == retries or time.monotonic() >= deadline:
                    failed.append(job.name)
                    break
        return failed

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        failed = [name for failures in pool.map(consume, devices) for name in failures]
    if failed:
        raise RuntimeError(f"Failed jobs: {', '.join(failed)}. See {logs}")
    if not pending.empty():
        print(f"Time budget reached, {pending.qsize()} jobs pending")
