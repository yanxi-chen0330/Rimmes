"""Per-subject evaluation metrics.

All metrics are computed from the outputs of one subject in time order. Only
eligible windows (no excluded label) are scored. Class codes follow
:data:`rimmes.data.CLASS_NAMES`.

The metrics are

* the F1 of each class and the macro-F1 of the subject;
* spurious transitions per hour inside stable segments;
* the detection delay after each true activity change, and whether the change
  was missed.

Undefined ratios (zero denominator) are reported as None.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .config import Config
from .data import CLASS_NAMES, SECOND, Windows


def safe_ratio(numerator: float, denominator: float) -> float | None:
    """Return ``numerator / denominator`` as a float, or None if the denominator is 0.

    Parameters
    ----------
    numerator, denominator : float
        Operands.

    Returns
    -------
    float or None
        The ratio, or None for a zero denominator.
    """
    return float(numerator / denominator) if denominator else None


def confusion_matrix(truth: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Count true-label / predicted-label pairs.

    Parameters
    ----------
    truth, labels : numpy.ndarray of int, shape (n,)
        True and predicted labels (class codes).

    Returns
    -------
    numpy.ndarray of int64, shape (6, 6)
        ``matrix[i, j]`` is the number of windows with true label ``i``
        and predicted label ``j``.
    """
    classes = len(CLASS_NAMES)
    return np.bincount(classes * truth.astype(np.int64) + labels, minlength=classes**2).reshape(
        classes, classes
    )


def classification_scores(matrix: np.ndarray) -> dict[str, float | None]:
    """Compute the F1 of each class and the macro-F1 of a confusion matrix.

    With ``TP_k``, ``FP_k`` and ``FN_k`` the one-vs-rest counts of class ``k``,
    the F1 of class ``k`` is ``2 TP_k / (2 TP_k + FP_k + FN_k)``; it is None for
    a class without true windows. The macro-F1 is the mean F1 over the classes
    that have true windows.

    Parameters
    ----------
    matrix : numpy.ndarray of int, shape (6, 6)
        Confusion matrix (rows: true labels, columns: predicted labels).

    Returns
    -------
    dict
        Keys ``class.<name>.f1`` and ``macro_f1``.
    """
    true_count = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    correct = matrix.diagonal()
    result: dict[str, float | None] = {}
    f1 = []
    for i, name in enumerate(CLASS_NAMES):
        value = None
        if true_count[i]:
            value = safe_ratio(2 * correct[i], true_count[i] + predicted_count[i])
            f1.append(value)
        result[f"class.{name}.f1"] = value
    result["macro_f1"] = float(np.mean(f1)) if f1 else None
    return result


def spurious_transition_rate(
    windows: Windows, labels: np.ndarray, config: Config
) -> dict[str, Any]:
    """Count spurious transitions inside stable segments.

    An eligible window is *stable* if its output time lies at least
    ``stable_seconds`` after the start and more than ``stable_seconds`` before
    the end of a sampling-point-level activity run of the same scoring segment, i.e.
    in ``[start + m, end - m)``. A *stable pair* is two consecutive stable
    windows of the same scoring segment and the same true label. A spurious
    transition is a stable pair whose two outputs differ.

    Parameters
    ----------
    windows : Windows
        Output grid of the subject (built with ``include_runs=True``).
    labels : numpy.ndarray of int, shape (w,)
        Predicted label (class code) per window.
    config : dict
        Method configuration (``metrics.stable_seconds``,
        ``metrics.seconds_per_hour``).

    Returns
    -------
    dict
        ``windows`` (stable windows), ``pairs`` (stable pairs), ``seconds``
        (total time spanned by the stable pairs), ``spurious_transitions`` and
        ``spurious_transitions_per_hour`` (None if ``seconds`` is 0).
    """
    margin = round(config["metrics"]["stable_seconds"] * SECOND)
    stable = np.zeros(len(labels), dtype=bool)
    anchors = windows.end_ns
    for segment, start, end, _ in windows.activity_runs:
        lo, hi = np.searchsorted(anchors, [start + margin, end - margin], side="left")
        if hi > lo:
            stable[lo:hi] = (windows.scoring_segments[lo:hi] == segment) & windows.eligible[lo:hi]
    pairs = (
        stable[:-1]
        & stable[1:]
        & (windows.scoring_segments[:-1] == windows.scoring_segments[1:])
        & (windows.labels[:-1] == windows.labels[1:])
    )
    seconds = float(np.diff(anchors)[pairs].sum() / SECOND)
    transitions = int(np.count_nonzero(pairs & (labels[:-1] != labels[1:])))
    return {
        "windows": int(stable.sum()),
        "pairs": int(pairs.sum()),
        "seconds": seconds,
        "spurious_transitions": transitions,
        "spurious_transitions_per_hour": safe_ratio(
            transitions, seconds / config["metrics"]["seconds_per_hour"]
        ),
    }


def detection_events(windows: Windows, labels: np.ndarray, config: Config) -> list[dict[str, Any]]:
    """Measure the detection delay after each true activity change.

    A true activity change is a pair of adjacent sampling-point-level activity
    runs of the same scoring segment with different classes, where both runs
    last at least ``event_min_seconds``. Let ``s`` be the time of the first
    sampling point of the new run. The expected output times are the times of
    the regular output grid of the scoring segment in ``[s, end of new run)``.
    The change is *observable* (scored) if every expected output exists and is
    an eligible window of that segment.

    The detection delay of an observable change is ``t - s``, where ``t`` is
    the first expected output time from which ``detection_hold_seconds / step
    + 1`` consecutive outputs (two outputs for a 2 s hold and 2 s step) equal
    the new class. If this never happens before the new run ends, the change
    is missed and the delay is infinite.

    Parameters
    ----------
    windows : Windows
        Output grid of the subject (built with ``include_runs=True``).
    labels : numpy.ndarray of int, shape (w,)
        Predicted label (class code) per window.
    config : dict
        Method configuration (``data.window_seconds``,
        ``metrics.event_min_seconds``, ``metrics.detection_hold_seconds``).

    Returns
    -------
    list of dict
        One entry per change with ``scoring_segment``, ``start_ns``,
        ``end_ns`` (bounds of the new run), ``from_class``, ``to_class``,
        ``observable`` and ``delay_ns`` (int nanoseconds, ``math.inf`` if
        missed, None if not observable).

    Raises
    ------
    ValueError
        If the hold time is not a multiple of the output step.
    """
    settings = config["metrics"]
    step = round(config["data"]["window_seconds"] * SECOND)
    min_duration = round(settings["event_min_seconds"] * SECOND)
    hold_ns = round(settings["detection_hold_seconds"] * SECOND)
    if hold_ns % step:
        raise ValueError("the detection hold time must be a multiple of the output step")
    hold_outputs = hold_ns // step + 1
    anchors = windows.end_ns
    scoring_segments = windows.scoring_segments
    first_anchors: dict[int, int] = {}
    for segment, anchor in zip(scoring_segments, anchors, strict=True):
        if segment >= 0:
            first_anchors.setdefault(int(segment), int(anchor))
    events = []
    for previous, current in zip(
        windows.activity_runs[:-1], windows.activity_runs[1:], strict=True
    ):
        segment, start, end, activity = map(int, current)
        old_segment, old_start, old_end, old_activity = map(int, previous)
        if (
            old_segment != segment
            or old_end != start
            or old_activity == activity
            or start - old_start < min_duration
            or end - start < min_duration
        ):
            continue
        anchor = first_anchors[segment]
        first = anchor + max(0, (start - anchor + step - 1) // step) * step
        expected = np.arange(first, end, step, dtype=np.int64)
        indices = np.searchsorted(anchors, expected)
        within = indices < len(anchors)
        found = within.copy()
        found[within] = (
            (anchors[indices[within]] == expected[within])
            & (scoring_segments[indices[within]] == segment)
            & windows.eligible[indices[within]]
        )
        observable = bool(len(found) and found.all())
        delay: float | None = None
        if observable:
            matches = labels[indices] == activity
            delay = math.inf
            for i in range(len(matches) - hold_outputs + 1):
                if matches[i : i + hold_outputs].all():
                    delay = int(expected[i] - start)
                    break
        events.append(
            {
                "scoring_segment": segment,
                "start_ns": start,
                "end_ns": end,
                "from_class": old_activity,
                "to_class": activity,
                "observable": observable,
                "delay_ns": delay,
            }
        )
    return events


def median_delay_seconds(delays: Sequence[float]) -> float | None:
    """Return the median detection delay in seconds.

    Parameters
    ----------
    delays : sequence of float
        Delays in nanoseconds; ``math.inf`` (missed change) counts as the
        largest value.

    Returns
    -------
    float or None
        Median in seconds (possibly infinite), or None if there are no delays.
    """
    return float(np.median(delays) / SECOND) if len(delays) else None


def evaluate_subject(windows: Windows, labels: np.ndarray, *, config: Config) -> dict[str, Any]:
    """Evaluate the outputs of one subject.

    Parameters
    ----------
    windows : Windows
        Output grid of the subject (built with ``include_runs=True``).
    labels : array_like of int, shape (w,)
        Predicted label (class code) per window (including ineligible windows).
    config : dict
        Method configuration.

    Returns
    -------
    dict
        ``scored_windows``, ``confusion`` (nested list), ``scores``,
        ``spurious`` (see :func:`spurious_transition_rate`) and ``events``
        (see :func:`detection_events`). ``scores`` contains ``macro_f1``, the
        F1 of each class (``class.<name>.f1``) and
        ``spurious_transitions_per_hour``.

    Raises
    ------
    ValueError
        If an output does not match the grid or is outside its valid range.
    """
    labels = np.asarray(labels)
    if (
        labels.shape != windows.labels.shape
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any((labels < 0) | (labels >= len(CLASS_NAMES)))
    ):
        raise ValueError(f"{windows.subject}: predicted classes do not match the output grid")
    eligible = windows.eligible
    matrix = confusion_matrix(windows.labels[eligible], labels[eligible])
    scores = classification_scores(matrix)
    spurious = spurious_transition_rate(windows, labels, config)
    scores["spurious_transitions_per_hour"] = spurious["spurious_transitions_per_hour"]
    return {
        "scored_windows": int(eligible.sum()),
        "confusion": matrix.tolist(),
        "scores": scores,
        "spurious": spurious,
        "events": detection_events(windows, labels, config),
    }
