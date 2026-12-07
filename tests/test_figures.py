import importlib.util
from pathlib import Path

import numpy as np
import pytest

from conftest import SUBJECTS
from rimmes.metrics import spurious_transition_rate


def _script(name):
    path = Path(__file__).resolve().parents[1] / "figures" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_timeline_marks_every_counted_spurious_transition(loaded, config):
    timeline = _script("figure3_timeline")
    rng = np.random.default_rng(0)
    for sid in SUBJECTS[:3]:
        windows = loaded[sid][1].windows
        truth = np.where(windows.labels >= 0, windows.labels, 0).astype(np.int64)
        for rate in (0.0, 0.05, 0.3):
            noise = rng.integers(0, 6, len(truth))
            labels = np.where(rng.random(len(truth)) < rate, noise, truth)
            later = timeline.spurious_windows(windows, labels, config)
            counted = spurious_transition_rate(windows, labels, config)["spurious_transitions"]
            assert len(later) == counted
            assert np.all(labels[later] != labels[later - 1])


def test_timeline_breaks_at_windows_without_class(loaded):
    timeline = _script("figure3_timeline")
    windows = loaded[SUBJECTS[0]][1].windows
    codes = np.zeros(len(windows.labels), dtype=np.int64)
    codes[5] = -1
    x, y, _ = timeline.step_line(windows, codes)
    assert np.isnan(x).sum() >= 1 and np.isnan(y).sum() == np.isnan(x).sum()
    assert len(x) - np.isnan(x).sum() == 2 * (len(codes) - 1)


def test_confusion_is_pooled_over_subjects():
    confusion = _script("figure4_confusion")
    one = np.arange(36).reshape(6, 6)
    report = {
        "schemes": {
            "xgboost": {
                "by_subject": {"a": {"confusion": one.tolist()}, "b": {"confusion": one.tolist()}}
            }
        }
    }
    assert np.array_equal(confusion.pooled_confusion(report, "xgboost"), 2.0 * one)


def test_figures_are_written(loaded, tmp_path):
    pytest.importorskip("matplotlib")
    timeline = _script("figure3_timeline")
    confusion = _script("figure4_confusion")
    windows = loaded[SUBJECTS[0]][1].windows
    truth = np.where(windows.labels >= 0, windows.labels, 0).astype(np.int64)
    timeline.draw(windows, {"xgboost": truth, "combination": truth}, tmp_path / "Figure3")
    rows = {"a": {"confusion": (np.eye(6, dtype=np.int64) * 5 + 1).tolist()}}
    report = {"schemes": {s: {"by_subject": rows} for s in ("xgboost", "combination")}}
    confusion.draw({"test": report, "har": report}, tmp_path / "Figure4")
    for name in ("Figure3", "Figure4"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
