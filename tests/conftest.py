"""Shared fixtures: the method configuration and a few synthetic subjects."""

import copy

import pytest

from rimmes.config import load_config
from rimmes.data import read_samples, window_grid
from rimmes.features import build_features
from rimmes.models import SubjectData
from rimmes.synthetic import make_subject

SUBJECTS = tuple(f"S{number:03d}" for number in range(101, 109))


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def cpu_config(config):
    """Configuration with a tiny XGBoost grid on the CPU."""
    small = copy.deepcopy(config)
    small["xgboost"]["fixed"].update(device="cpu", nthread=1)
    small["xgboost"]["grid"] = {"max_depth": [2], "n_estimators": [3, 6], "learning_rate": [0.3]}
    return small


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory, config):
    directory = tmp_path_factory.mktemp("synthetic")
    for number, sid in enumerate(SUBJECTS):
        make_subject(directory / f"{sid}.csv", number, config)
    return directory


@pytest.fixture(scope="session")
def loaded(data_dir, config):
    """(samples, SubjectData) pairs: sampling points and output grid with all feature views."""
    result = {}
    for sid in SUBJECTS:
        samples = read_samples(data_dir, sid, SUBJECTS, config)
        windows = window_grid(samples, config)
        features = build_features(samples, windows, config)
        result[sid] = (samples, SubjectData(windows, features))
    return result
