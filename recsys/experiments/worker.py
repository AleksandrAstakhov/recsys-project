"""Private subprocess entry point. The scheduler supplies a resolved configuration on stdin."""
import sys

from omegaconf import OmegaConf

from recsys.training.fit import train

from .tuning import optimize

if __name__ == "__main__":
    job = OmegaConf.load(sys.stdin)
    if job.tuning is None:
        train(job.training)
    else:
        optimize(job.training, job.tuning)
