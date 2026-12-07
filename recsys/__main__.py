"""Public Hydra CLI for the recommendation experiments."""
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from .config import result_path


@hydra.main(version_base="1.3", config_path="../configs", config_name="app")
def main(cfg: DictConfig):
    task = cfg.task
    training = OmegaConf.masked_copy(cfg, [key for key in cfg if key not in {"task", "upload"}])
    match task.action:
        case "train":
            result = result_path(training)
            if task.force or not result.is_file():
                from .training.fit import train
                train(training)
            else:
                print(f"Already completed: {result}")
            sources = [result.parent]
        case "study":
            from .experiments.study import run_study
            run_study(training, task)
            if task.dry_run:
                return
            sources = [Path("results")]
        case "report":
            from .analysis.report import report
            if not report(task):
                return
            sources = [Path(task.tables), Path(task.figures)]
        case "upload":
            sources = [Path("results")]
        case "synthetic":
            from .data.synthetic import generate
            generate(task)
            return
        case "prepare":
            from .data.prepare import prepare
            prepare(**{k: v for k, v in task.items() if k != "action"})
            return
        case "download":
            from .data.download import download
            download(task)
            return
        case _:
            raise ValueError(f"Unknown task: {task.action}")
    if cfg.upload.enabled or task.action == "upload":
        from .s3 import upload_results
        for source in [cfg.upload.source] if cfg.upload.source else sources:
            upload_results(cfg.upload, source)


if __name__ == "__main__":
    main()
