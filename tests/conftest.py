from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


@pytest.fixture(scope="session")
def configure():
    directory = Path(__file__).resolve().parents[1] / "configs"

    def load(*overrides, config_name="app"):
        with initialize_config_dir(version_base="1.3", config_dir=str(directory)):
            return compose(config_name=config_name, overrides=list(overrides))
    return load
