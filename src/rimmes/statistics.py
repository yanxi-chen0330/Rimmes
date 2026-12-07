"""Pooling over subjects, subject-level bootstrap and paired differences.

The unit of resampling is the subject: every bootstrap draw samples subjects
with replacement, and all windows and true activity changes of a drawn subject
enter the draw. The draws are generated once and shared by all schemes, so that
paired differences between two schemes use the same resampled subjects.

Interval bounds are percentiles of the bootstrap distribution with linear
interpolation; a bound may be infinite (for example a median delay when most
changes are missed), and the interpolation between two opposite infinities is
undefined (None).

Throughout, ``rows`` is a mapping from subject to the result of
:func:`rimmes.metrics.evaluate_subject`, ordered as the columns of the
bootstrap multiplicity matrix.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .data import SECOND
from .metrics import median_delay_seconds, safe_ratio

Rows = Mapping[str, Mapping[str, Any]]
"""Per-subject evaluation results keyed by subject."""

DETECTION_METRICS = ("delay_median_seconds", "missed_detection_rate")
"""Metrics computed from the pooled true activity changes of all subjects."""


def percentile_interval(values: np.ndarray, confidence_level: float) -> list[float | None] | None:
    """Return the two-sided percentile interval of bootstrap values.

    NaN values (draws in which the statistic is undefined) are dropped. With
    ``a = (1 - confidence_level) / 2`` and the sorted values ``v``, the bound
    for quantile ``q`` in ``(a, 1 - a)`` is the linear interpolation at
    position ``(len(v) - 1) * q``. If the two neighbouring values are equal,
    that value is returned; if exactly one is infinite, the infinite value is
    returned; if they are opposite infinities, the bound is None.

    Parameters
    ----------
    values : array_like of float
        Bootstrap values.
    confidence_level : float
        Coverage of the interval, e.g. 0.95.

    Returns
    -------
    list of two (float or None), or None
        Lower and upper bound, or None if no value is defined.
    """
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    ordered = ordered[~np.isnan(ordered)]
    if not len(ordered):
        return None
    alpha = (1 - confidence_level) / 2
    bounds: list[float | None] = []
    for q in (alpha, 1 - alpha):
        index = (len(ordered) - 1) * q
        low, high = ordered[math.floor(index)], ordered[math.ceil(index)]
        if low == high:
            bound = float(low)
        elif np.isneginf(low) and np.isposinf(high):
            bound = None
        elif not np.isfinite(low):
            bound = float(low)
        elif not np.isfinite(high):
            bound = float(high)
        else:
            bound = float(low + (index - math.floor(index)) * (high - low))
        bounds.append(bound)
    return bounds


def safe_difference(candidate: float | None, baseline: float | None) -> float | None:
    """Return ``candidate - baseline``, or None if it is undefined.

    The difference is undefined if either value is None or both are the same
    infinity.

    Parameters
    ----------
    candidate, baseline : float or None
        Values to compare.

    Returns
    -------
    float or None
        The difference.
    """
    if candidate is None or baseline is None or (candidate == baseline and math.isinf(candidate)):
        return None
    return float(candidate - baseline)


def subject_means(rows: Rows) -> dict[str, dict[str, Any]]:
    """Average each per-subject score over the subjects where it is defined.

    Parameters
    ----------
    rows : mapping
        Per-subject evaluation results.

    Returns
    -------
    dict
        For each score, ``{"value": mean or None, "n_subjects": count}``.
    """
    names = dict.fromkeys(key for row in rows.values() for key in row["scores"])
    result = {}
    for name in names:
        observed = [
            row["scores"][name] for row in rows.values() if row["scores"].get(name) is not None
        ]
        value = float(np.mean(observed)) if observed else None
        result[name] = {"value": value, "n_subjects": len(observed)}
    return result


def pooled_detection(rows: Rows) -> dict[str, Any]:
    """Pool the scored true activity changes of all subjects.

    Parameters
    ----------
    rows : mapping
        Per-subject evaluation results.

    Returns
    -------
    dict
        ``delay_median_seconds`` (median detection delay, missed changes
        counting as infinite delays), ``missed_detection_rate``,
        ``candidate_changes`` (changes between two runs of at least
        ``metrics.event_min_seconds``), ``scored_changes`` (the observable
        ones), ``missed_changes`` and ``n_subjects`` (subjects with at least
        one scored change).
    """
    delays = [
        event["delay_ns"] for row in rows.values() for event in row["events"] if event["observable"]
    ]
    missed = sum(math.isinf(value) for value in delays)
    return {
        "delay_median_seconds": median_delay_seconds(delays),
        "missed_detection_rate": safe_ratio(missed, len(delays)),
        "candidate_changes": sum(len(row["events"]) for row in rows.values()),
        "scored_changes": len(delays),
        "missed_changes": missed,
        "n_subjects": sum(
            any(event["observable"] for event in row["events"]) for row in rows.values()
        ),
    }


def bootstrap_draws(n_subjects: int, n_draws: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw subjects with replacement.

    Parameters
    ----------
    n_subjects : int
        Number of subjects.
    n_draws : int
        Number of bootstrap draws.
    seed : int
        Seed of :func:`numpy.random.default_rng`.

    Returns
    -------
    draws : numpy.ndarray of int64, shape (n_draws, n_subjects)
        Subject indices of each draw.
    multiplicity : numpy.ndarray of int64, shape (n_draws, n_subjects)
        How often each subject occurs in each draw.
    """
    rng = np.random.default_rng(seed)
    draws = rng.integers(n_subjects, size=(n_draws, n_subjects))
    multiplicity = np.column_stack([(draws == i).sum(axis=1) for i in range(n_subjects)])
    return draws, multiplicity


def bootstrap_detection(rows: Rows, multiplicity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap the pooled median detection delay and missed detection rate.

    In each draw, the observable events of a subject are repeated as often as
    the subject is drawn. The median of an even number of delays is the mean
    of the two middle values; missed changes count as infinite delays.

    Parameters
    ----------
    rows : mapping
        Per-subject evaluation results, in the column order of
        ``multiplicity``.
    multiplicity : numpy.ndarray of int, shape (d, s)
        Subject multiplicities of the draws (see :func:`bootstrap_draws`).

    Returns
    -------
    medians : numpy.ndarray of float64, shape (d,)
        Median detection delay in seconds per draw (NaN if a draw has no scored
        change).
    fractions : numpy.ndarray of float64, shape (d,)
        Missed detection rate per draw (NaN if a draw has no scored change).
    """
    by_subject = [
        [event["delay_ns"] for event in row["events"] if event["observable"]]
        for row in rows.values()
    ]
    counts = np.asarray([len(subject) for subject in by_subject])
    delays = np.asarray([delay for subject in by_subject for delay in subject], dtype=np.float64)
    medians = np.full(len(multiplicity), np.nan)
    fractions = np.full(len(multiplicity), np.nan)
    if len(delays):
        order = np.argsort(delays)
        owners = np.repeat(np.arange(len(rows)), counts)[order]
        delays = delays[order]
        missed = np.asarray([sum(math.isinf(delay) for delay in subject) for subject in by_subject])
        totals = multiplicity @ counts
        np.divide(multiplicity @ missed, totals, where=totals > 0, out=fractions)
        # Process the draws in blocks of 256 to bound the memory of the cumulative counts.
        for start in range(0, len(multiplicity), 256):
            stop = min(start + 256, len(multiplicity))
            cumulative = np.cumsum(multiplicity[start:stop, owners], axis=1)
            total = totals[start:stop]
            left = (cumulative >= ((total + 1) // 2)[:, None]).argmax(axis=1)
            right = (cumulative >= (total // 2 + 1)[:, None]).argmax(axis=1)
            medians[start:stop] = np.where(
                total > 0, (delays[left] + delays[right]) / (2 * SECOND), np.nan
            )
    return medians, fractions


def paired_difference(
    rows: Rows,
    baseline: Rows,
    name: str,
    draws: np.ndarray,
    confidence_level: float,
) -> dict[str, Any]:
    """Compare a per-subject score of a scheme with the baseline.

    The per-subject difference is ``score - baseline score`` (None where
    undefined). The estimate is the mean difference over the subjects where
    it is defined; the interval is the percentile interval of the mean over
    the defined differences of each bootstrap draw.

    Parameters
    ----------
    rows, baseline : mapping
        Per-subject evaluation results of the scheme and of the baseline,
        with the same subjects in the order used by ``draws``.
    name : str
        Score name (a key of ``scores``).
    draws : numpy.ndarray of int, shape (d, s)
        Subject indices of the bootstrap draws.
    confidence_level : float
        Coverage of the interval.

    Returns
    -------
    dict
        ``delta``, ``n_subjects``, ``ci95`` and ``difference_by_subject``; for
        ``macro_f1`` also the numbers of subjects that ``improved``,
        ``declined`` and stayed ``unchanged``.
    """
    differences = {
        subject: safe_difference(row["scores"].get(name), baseline[subject]["scores"].get(name))
        for subject, row in rows.items()
    }
    values = np.asarray(list(differences.values()), dtype=np.float64)
    valid = values[~np.isnan(values)]
    sampled = values[draws]
    counts = np.count_nonzero(~np.isnan(sampled), axis=1)
    means = np.divide(
        np.nansum(sampled, axis=1), counts, where=counts > 0, out=np.full(len(counts), np.nan)
    )
    result: dict[str, Any] = {
        "delta": float(valid.mean()) if len(valid) else None,
        "n_subjects": len(valid),
        "ci95": percentile_interval(means, confidence_level),
        "difference_by_subject": differences,
    }
    if name == "macro_f1":
        result.update(
            {
                "improved": int(np.count_nonzero(valid > 0)),
                "declined": int(np.count_nonzero(valid < 0)),
                "unchanged": int(np.count_nonzero(valid == 0)),
            }
        )
    return result


def detection_differences(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    candidate_draws: Sequence[np.ndarray],
    baseline_draws: Sequence[np.ndarray],
    confidence_level: float,
) -> dict[str, dict[str, Any]]:
    """Compare the pooled detection metrics of a scheme with the baseline.

    Parameters
    ----------
    candidate, baseline : mapping
        Pooled detection results (see :func:`pooled_detection`).
    candidate_draws, baseline_draws : sequence of numpy.ndarray
        Bootstrap values of the metrics in :data:`DETECTION_METRICS`, computed
        on the same draws (see :func:`bootstrap_detection`).
    confidence_level : float
        Coverage of the interval.

    Returns
    -------
    dict
        Keys ``detection_delay_median_seconds`` and ``missed_detection_rate``,
        each with ``delta``, ``n_subjects``, ``ci95`` and
        ``defined_bootstrap_draws``.
    """
    names = {
        "delay_median_seconds": "detection_delay_median_seconds",
        "missed_detection_rate": "missed_detection_rate",
    }
    outputs = {}
    pairs = zip(DETECTION_METRICS, candidate_draws, baseline_draws, strict=True)
    for key, draw, reference in pairs:
        with np.errstate(invalid="ignore"):
            delta_draws = draw - reference
        outputs[names[key]] = {
            "delta": safe_difference(candidate[key], baseline[key]),
            "n_subjects": candidate["n_subjects"],
            "ci95": percentile_interval(delta_draws, confidence_level),
            "defined_bootstrap_draws": int(np.count_nonzero(~np.isnan(delta_draws))),
        }
    return outputs
