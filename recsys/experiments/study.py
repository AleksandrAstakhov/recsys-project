"""Run tuning, the configured experiment stages and the final report."""
import time

from recsys.config import result_path

from .grid import expand
from .queue import run_jobs
from .tuning import read_best, transfer_best, tuning_jobs


def run_study(base, task):
    if task.prepare_data and not task.dry_run:
        from recsys.data.download import download
        download(task.download)
    deadline = time.monotonic() + task.hours * 3600
    tuning = task.tuning
    best = read_best(tuning.dir)
    if tuning.enabled:
        def pending_studies(finished):
            return tuning_jobs(base, task.sweeps[tuning.sweep], task.datasets, tuning, finished)

        studies = pending_studies(best)
        print(f"tuning: {len(studies)} studies left", flush=True)
        if not task.dry_run:
            run_jobs(studies, task.devices, deadline, tuning.retries, task.logs)
            if pending_studies(read_best(tuning.dir)):
                print("Tuning has pending studies. Rerun to continue.")
                return
            transfer_best(tuning)
            best = read_best(tuning.dir)

    for stage in task.stages:
        jobs = expand(base, task.sweeps[stage], task.datasets, best)
        pending = [job for job in jobs if not result_path(job.training).is_file()]
        print(f"{stage}: {len(pending)} runs left", flush=True)
        if not task.dry_run:
            run_jobs(pending, task.devices, deadline, task.retries, task.logs)

    if task.report_enabled and not task.dry_run:
        from recsys.analysis.report import report
        report(task.report)
