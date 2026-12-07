"""Aggregation of per-subject results into reports.

:func:`aggregate_schemes` builds the development report: it evaluates every
scheme on every held-out subject, compares every scheme with the base model
``xgboost`` (XGBoost) subject by subject and on the pooled true activity changes,
and applies the combination and final-choice rules of :mod:`rimmes.selection`.
:func:`summarize_test` builds the report of the final test and of the
external validation, which compare the same four schemes.

Every comparison reports the mean of the per-subject differences (macro-F1,
the F1 of each class, spurious transitions per hour) or the difference of the
pooled detection metrics (median detection delay, missed detection rate),
with a subject-level bootstrap interval.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .config import Config
from .data import CLASS_NAMES, Windows
from .metrics import evaluate_subject
from .models import Prediction
from .selection import choose_combination, choose_final
from .statistics import (
    bootstrap_detection,
    bootstrap_draws,
    detection_differences,
    paired_difference,
    pooled_detection,
    subject_means,
)

BASELINE = "xgboost"
"""Scheme every other scheme is compared with."""

FINAL_SCHEMES = ("xgboost", "multiscale", "hmm", "combination")
"""Schemes evaluated on the testing subjects; ``combination`` is ``multiscale`` followed by HMM
forward filtering."""

TEST_COMPARISONS = (
    ("combination", "xgboost"),
    ("multiscale", "xgboost"),
    ("hmm", "xgboost"),
    ("combination", "multiscale"),
    ("combination", "hmm"),
)
"""Comparisons ``(candidate, baseline)`` of the final test and the external validation."""

DETECTION_KEYS = {
    "detection_delay_median_seconds": "delay_median_seconds",
    "missed_detection_rate": "missed_detection_rate",
}
"""Comparison key of each pooled detection metric and its key in the pooled results."""


def _prediction(value: Prediction | tuple[Prediction, Any]) -> Prediction:
    return value[0] if isinstance(value, tuple) else value


def evaluate_scheme(
    by_subject: Mapping[str, Prediction | tuple[Prediction, Any]],
    windows: Mapping[str, Windows],
    subjects: list[str],
    multiplicity: np.ndarray,
    config: Config,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    """Evaluate one scheme on all subjects and bootstrap its detection metrics.

    Parameters
    ----------
    by_subject : mapping
        Prediction of the scheme for every subject (a prediction or a
        ``(prediction, model)`` pair).
    windows : mapping of str to Windows
        Output grids.
    subjects : list of str
        Subjects in bootstrap column order.
    multiplicity : numpy.ndarray, shape (d, s)
        Subject multiplicities of the bootstrap draws.
    config : dict
        Method configuration.

    Returns
    -------
    result : dict
        ``by_subject``, ``subject_mean`` and ``detection`` (see
        :func:`rimmes.statistics.pooled_detection`).
    draws : tuple of numpy.ndarray
        Bootstrap values of the median detection delay and the missed
        detection rate.
    """
    rows = {
        sid: evaluate_subject(windows[sid], _prediction(by_subject[sid]).labels, config=config)
        for sid in subjects
    }
    result = {
        "by_subject": rows,
        "subject_mean": subject_means(rows),
        "detection": pooled_detection(rows),
    }
    return result, bootstrap_detection(rows, multiplicity)


def compare(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    metrics: list[str],
    draws: np.ndarray,
    detection_draws: tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]] | None,
    config: Config,
) -> dict[str, Any]:
    """Compare two evaluated schemes.

    Parameters
    ----------
    candidate, baseline : mapping
        Evaluated schemes (see :func:`evaluate_scheme`).
    metrics : list of str
        Per-subject scores to compare (see
        :func:`rimmes.statistics.paired_difference`).
    draws : numpy.ndarray of int, shape (d, s)
        Subject indices of the bootstrap draws.
    detection_draws : tuple, optional
        Bootstrap values of the detection metrics of the candidate and of the
        baseline; if given, the pooled detection metrics are compared too.
    config : dict
        Method configuration.

    Returns
    -------
    dict
        One entry per metric.
    """
    level = config["metrics"]["confidence_level"]
    result = {
        name: paired_difference(candidate["by_subject"], baseline["by_subject"], name, draws, level)
        for name in metrics
    }
    if detection_draws is not None:
        result.update(
            detection_differences(
                candidate["detection"], baseline["detection"], *detection_draws, level
            )
        )
    return result


def aggregate_schemes(
    predictions: Mapping[str, Mapping[str, Any]],
    windows: Mapping[str, Windows],
    config: Config,
    *,
    combination_modules: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Build the development report of all schemes.

    The bootstrap draws (``metrics.bootstrap_draws`` draws with
    ``metrics.bootstrap_seed``) are shared by all schemes. Every scheme other
    than XGBoost is compared with XGBoost on each per-subject score and on the pooled
    detection metrics.

    Parameters
    ----------
    predictions : mapping
        ``predictions[scheme][subject]`` is a prediction or a
        ``(prediction, model)`` pair; every scheme must cover every subject.
    windows : mapping of str to Windows
        Output grids of the held-out subjects.
    config : dict
        Method configuration.
    combination_modules : list of str, optional
        Methods of the combination, required if ``predictions`` contains
        the combination scheme ``combination``.

    Returns
    -------
    dict
        ``schemes``, ``comparisons``, ``subjects``, ``main_schemes``,
        ``recommended_combination_modules``, ``combination_modules`` and
        ``final_selection``.

    Raises
    ------
    ValueError
        If there are no subjects, a main scheme is missing, a scheme does
        not cover every subject, or ``combination_modules`` is missing.
    """
    subjects = sorted(windows)
    if not subjects:
        raise ValueError("there are no subjects to aggregate")
    main = config["selection"]["main_schemes"]
    missing = {BASELINE, *main} - predictions.keys()
    if missing:
        raise ValueError(f"main schemes without predictions: {sorted(missing)}")
    if "combination" in predictions and combination_modules is None:
        raise ValueError("the methods of the combination are required")
    settings = config["metrics"]
    draws, multiplicity = bootstrap_draws(
        len(subjects), settings["bootstrap_draws"], settings["bootstrap_seed"]
    )
    schemes, detection_draws = {}, {}
    for scheme, by_subject in predictions.items():
        if set(by_subject) != set(subjects):
            raise ValueError(f"{scheme}: predicted subjects differ from the output grids")
        schemes[scheme], detection_draws[scheme] = evaluate_scheme(
            by_subject, windows, subjects, multiplicity, config
        )
    baseline = schemes[BASELINE]
    comparisons = {}
    for scheme, result in schemes.items():
        if scheme == BASELINE:
            continue
        keys = sorted(result["subject_mean"].keys() | baseline["subject_mean"].keys())
        comparisons[scheme] = compare(
            result,
            baseline,
            keys,
            draws,
            (detection_draws[scheme], detection_draws[BASELINE]),
            config,
        )
    report: dict[str, Any] = {
        "schemes": schemes,
        "comparisons": comparisons,
        "subjects": subjects,
        "main_schemes": main,
    }
    recommended = choose_combination(report, config)
    report["recommended_combination_modules"] = recommended
    report["combination_modules"] = (
        recommended if combination_modules is None else list(combination_modules)
    )
    report["final_selection"] = choose_final(report, config)
    return report


def event_identity(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the true activity changes without their delays (the scored set).

    Parameters
    ----------
    events : list of dict
        True activity changes (see :func:`rimmes.metrics.detection_events`).

    Returns
    -------
    list of dict
        The changes without ``delay_ns``.
    """
    return [{key: value for key, value in event.items() if key != "delay_ns"} for event in events]


def summarize_test(
    predictions: Mapping[str, Mapping[str, Any]],
    windows: Mapping[str, Windows],
    config: Config,
    *,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Score the four test schemes on the same subjects and compare them.

    ``combination`` against ``xgboost`` covers every per-subject score and the pooled
    detection metrics; ``combination`` against one of its components covers
    macro-F1, spurious transitions per hour and the detection metrics; ``multiscale``
    and ``hmm`` against ``xgboost`` cover macro-F1. The true activity changes depend
    only on the true labels, so every scheme must score the same changes.

    Parameters
    ----------
    predictions : mapping
        ``predictions[scheme][subject]`` for every scheme of
        :data:`FINAL_SCHEMES`.
    windows : mapping of str to Windows
        Output grids.
    config : dict
        Method configuration.
    metadata : mapping
        Run information stored in the report.

    Returns
    -------
    dict
        ``metadata``, ``subjects``, ``schemes``, ``comparisons`` (keyed
        ``<candidate>_vs_<baseline>``), ``shared_detection_events`` and
        ``bootstrap``.

    Raises
    ------
    ValueError
        If predictions are missing or the scored changes differ between
        schemes.
    """
    subjects = sorted(windows)
    if not subjects or set(predictions) != set(FINAL_SCHEMES):
        raise ValueError("the report needs the output grids and the four schemes")
    settings = config["metrics"]
    draws, multiplicity = bootstrap_draws(
        len(subjects), settings["bootstrap_draws"], settings["bootstrap_seed"]
    )
    schemes, detection_draws, shared = {}, {}, {}
    for scheme in FINAL_SCHEMES:
        if set(predictions[scheme]) != set(subjects):
            raise ValueError(f"{scheme}: predicted subjects differ from the output grids")
        for sid in subjects:
            if windows[sid].subject != sid:
                raise ValueError(f"{sid} {scheme}: output grid missing")
        schemes[scheme], detection_draws[scheme] = evaluate_scheme(
            predictions[scheme], windows, subjects, multiplicity, config
        )
        for sid, row in schemes[scheme]["by_subject"].items():
            events = event_identity(row["events"])
            if shared.setdefault(sid, events) != events:
                raise ValueError(f"{sid} {scheme}: the scored true activity changes differ")
    comparisons = {}
    for candidate, baseline in TEST_COMPARISONS:
        if (candidate, baseline) == ("combination", "xgboost"):
            keys = list(schemes[candidate]["subject_mean"])
        elif candidate == "combination":
            keys = ["macro_f1", "spurious_transitions_per_hour"]
        else:
            keys = ["macro_f1"]
        detection = (
            (detection_draws[candidate], detection_draws[baseline])
            if candidate == "combination"
            else None
        )
        comparisons[f"{candidate}_vs_{baseline}"] = compare(
            schemes[candidate], schemes[baseline], keys, draws, detection, config
        )
    return {
        "metadata": dict(metadata),
        "subjects": subjects,
        "schemes": schemes,
        "comparisons": comparisons,
        "shared_detection_events": shared,
        "bootstrap": {
            "seed": settings["bootstrap_seed"],
            "draws": settings["bootstrap_draws"],
            "confidence_level": settings["confidence_level"],
        },
    }


# --------------------------------------------------------------------------- Markdown


SCHEME_NAMES = {
    "xgboost": "XGBoost",
    "multiscale": "XGBoost + multi-scale features",
    "hmm": "XGBoost + HMM",
    "combination": "XGBoost + multi-scale features + HMM",
}
"""Names of the test schemes in the reports."""


def display(value: float | None, metric: str, *, delta: bool = False) -> str:
    """Format a metric value for a Markdown table.

    F1 values and rates are shown in percent (differences in percentage
    points), detection delays in seconds and spurious transitions per hour
    unscaled, with two decimals; differences carry a sign.

    Parameters
    ----------
    value : float or None
        Value to format.
    metric : str
        Metric key (selects the unit).
    delta : bool, optional
        Format as a difference. Default False.

    Returns
    -------
    str
        Formatted value.
    """
    if value is None:
        return "n/a"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    if metric not in {"detection_delay_median_seconds", "spurious_transitions_per_hour"}:
        value *= 100
    return f"{value:+.2f}" if delta else f"{value:.2f}"


def confidence(bounds: list[float | None] | None, metric: str) -> str:
    """Format the confidence interval of a difference.

    Parameters
    ----------
    bounds : list of two (float or None), or None
        Interval bounds.
    metric : str
        Metric key.

    Returns
    -------
    str
        ``"<lower> to <upper>"`` or ``"n/a"``.
    """
    if bounds is None:
        return "n/a"
    return " to ".join(display(value, metric, delta=True) for value in bounds)


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    """Return the lines of a Markdown table.

    Parameters
    ----------
    headers : list of str
        Column headers.
    rows : list of list
        Cell values.

    Returns
    -------
    list of str
        Table lines.
    """
    divider = ["---"] * len(headers)
    return [
        "| " + " | ".join(str(cell) for cell in row) + " |" for row in (headers, divider, *rows)
    ]


def _with_interval(row: Mapping[str, Any], metric: str) -> str:
    return f"{display(row['delta'], metric, delta=True)} ({confidence(row['ci95'], metric)})"


def test_markdown(report: Mapping[str, Any], title: str) -> str:
    """Render the report of the final test or the external validation.

    Parameters
    ----------
    report : mapping
        Report from :func:`summarize_test`.
    title : str
        First heading.

    Returns
    -------
    str
        Markdown document.
    """
    schemes, comparisons = report["schemes"], report["comparisons"]
    final_vs_base = comparisons["combination_vs_xgboost"]
    scheme_rows = []
    for name in FINAL_SCHEMES:
        scheme = schemes[name]
        detection = scheme["detection"]
        row = [
            SCHEME_NAMES[name],
            display(scheme["subject_mean"]["macro_f1"]["value"], "macro_f1"),
        ]
        if name == "xgboost":
            row += ["—", "—"]
        else:
            versus = comparisons[f"{name}_vs_xgboost"]["macro_f1"]
            row += [
                _with_interval(versus, "macro_f1"),
                f"{versus['improved']} / {versus['declined']}",
            ]
        row += [
            display(
                scheme["subject_mean"]["spurious_transitions_per_hour"]["value"],
                "spurious_transitions_per_hour",
            ),
            display(detection["delay_median_seconds"], "detection_delay_median_seconds"),
            display(detection["missed_detection_rate"], "missed_detection_rate"),
        ]
        scheme_rows.append(row)
    pair_rows = []
    for candidate, baseline in TEST_COMPARISONS[1:]:
        row = comparisons[f"{candidate}_vs_{baseline}"]["macro_f1"]
        pair_rows.append(
            [
                f"{SCHEME_NAMES[candidate]} - {SCHEME_NAMES[baseline]}",
                _with_interval(row, "macro_f1"),
                f"{row['improved']} / {row['declined']}",
            ]
        )
    other_rows = [
        [label, _with_interval(final_vs_base[metric], metric)]
        for metric, label in (
            ("spurious_transitions_per_hour", "Spurious transitions per hour"),
            ("detection_delay_median_seconds", "Median detection delay (s)"),
            ("missed_detection_rate", "Missed detection rate (percentage points)"),
        )
    ]
    class_rows = []
    for name in CLASS_NAMES:
        metric = f"class.{name}.f1"
        base, final = (schemes[s]["subject_mean"][metric] for s in ("xgboost", "combination"))
        if not base["n_subjects"]:
            continue  # the class does not occur in this data set
        class_rows.append(
            [
                f"{name} ({base['n_subjects']})",
                display(base["value"], metric),
                display(final["value"], metric),
                _with_interval(final_vs_base[metric], metric),
            ]
        )
    lines = [
        f"# {title}",
        "",
        "Differences are scheme minus XGBoost unless stated otherwise, with the 95% confidence "
        "interval of the subject-level bootstrap in parentheses.",
        "",
        "## Schemes",
        "",
        *table(
            [
                "Scheme",
                "Per-subject macro-F1 (%)",
                "Difference (percentage points)",
                "Improved / declined",
                "Spurious transitions per hour",
                "Median detection delay (s)",
                "Missed detection rate (%)",
            ],
            scheme_rows,
        ),
        "",
        "## Per-subject macro-F1 of other pairs",
        "",
        *table(["Comparison", "Difference (percentage points)", "Improved / declined"], pair_rows),
        "",
        f"## {SCHEME_NAMES['combination']} - XGBoost",
        "",
        *table(["Metric", "Difference"], other_rows),
        "",
        "## F1 of each class (%)",
        "",
        *table(
            [
                "Class (subjects)",
                "XGBoost",
                SCHEME_NAMES["combination"],
                "Difference (percentage points)",
            ],
            class_rows,
        ),
        "",
    ]
    return "\n".join(lines)
