import math

import numpy as np
import pytest

from conftest import SUBJECTS
from rimmes.data import CLASS_NAMES
from rimmes.metrics import (
    classification_scores,
    evaluate_subject,
    median_delay_seconds,
    spurious_transition_rate,
)


def test_classification_scores_known_matrix():
    matrix = np.zeros((6, 6), dtype=np.int64)
    matrix[0, 0], matrix[0, 1], matrix[1, 1], matrix[2, 2] = 8, 2, 5, 5
    scores = classification_scores(matrix)
    assert set(scores) == {f"class.{name}.f1" for name in CLASS_NAMES} | {"macro_f1"}
    assert scores["class.walking.f1"] == pytest.approx(16 / 18)
    assert scores["class.running.f1"] == pytest.approx(10 / 12)
    assert scores["class.sitting.f1"] is None
    assert scores["macro_f1"] == pytest.approx((16 / 18 + 10 / 12 + 1) / 3)


def test_perfect_predictions(loaded, config):
    _, subject = loaded[SUBJECTS[0]]
    windows = subject.windows
    labels = np.where(windows.labels >= 0, windows.labels, 0).astype(np.int64)
    result = evaluate_subject(windows, labels, config=config)
    assert result["scores"]["macro_f1"] == 1
    assert result["spurious"]["pairs"] > 0
    assert result["spurious"]["spurious_transitions"] == 0
    delays = [event["delay_ns"] for event in result["events"] if event["observable"]]
    assert delays and all(math.isfinite(delay) for delay in delays)


def test_spurious_transitions_count_flips_inside_stable_segments(loaded, config):
    _, subject = loaded[SUBJECTS[0]]
    windows = subject.windows
    labels = np.where(windows.labels >= 0, windows.labels, 0).astype(np.int64)
    perfect = spurious_transition_rate(windows, labels, config)
    stable_rows = np.flatnonzero(windows.eligible)
    flipped = labels.copy()
    middle = stable_rows[len(stable_rows) // 2]
    flipped[middle] = (flipped[middle] + 1) % 6
    noisy = spurious_transition_rate(windows, flipped, config)
    assert noisy["spurious_transitions"] >= perfect["spurious_transitions"]


def test_median_with_missed_changes():
    assert median_delay_seconds([]) is None
    assert median_delay_seconds([1e9, math.inf]) == math.inf
    assert median_delay_seconds([2e9, 4e9, 1e9]) == 2


def test_invalid_predictions_are_refused(loaded, config):
    _, subject = loaded[SUBJECTS[0]]
    n = len(subject.windows.labels)
    with pytest.raises(ValueError):
        evaluate_subject(subject.windows, np.full(n, 6), config=config)
    with pytest.raises(ValueError):
        evaluate_subject(subject.windows, np.zeros(n - 1, dtype=int), config=config)
