"""Rules that combine methods and choose the final scheme.

Both rules use only the results of the development subjects and are applied
mechanically.

**Combination rule.** A post-processor qualifies if its mean per-subject
macro-F1 is above that of the base model ``xgboost`` (XGBoost), it has fewer
spurious transitions per hour than XGBoost, and its median detection delay is at
most ``max_detection_delay_increase_seconds`` longer than that of XGBoost. A feature or
training-strategy method qualifies if its mean macro-F1 is above that of XGBoost and it improves
macro-F1 for at least ``min_improved_subjects`` subjects. The combination is
the best qualifying post-processor (by macro-F1), all qualifying feature
methods, and the best qualifying training-strategy method.

**Final choice.** Among XGBoost, the single methods and the combination, the
schemes that satisfy the detection-delay constraint and whose mean
macro-F1 is within ``f1_tie_margin`` of the best are tied. Ties are broken
by, in order, the missed detection rate, the number of methods, whether a method needs
output history, whether it needs a second model layer, and the configured
complexity order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .config import Config
from .data import SECOND

NEEDS_HISTORY = frozenset(
    {"multiscale", "hmm", "hmm_no_prior", "majority_voting", "learned_correction", "inclination"}
)
"""Methods whose output depends on earlier outputs or on sampling points before the 2 s window."""

NEEDS_SECOND_LAYER = frozenset({"learned_correction", "hierarchical"})
"""Methods that add a second trained model on top of the base model."""


def speed_qualified(candidate: float | None, baseline: float | None, config: Config) -> bool:
    """Check the detection-delay constraint.

    The median detection delays are compared on a grid of 0.5 ns (rounded
    half to even after multiplying by ``2 * 1e9``), so that equal times in
    seconds compare equal regardless of floating-point representation.

    Parameters
    ----------
    candidate, baseline : float or None
        Median detection delays in seconds.
    config : dict
        Method configuration (``selection.max_detection_delay_increase_seconds``).

    Returns
    -------
    bool
        True if both delays are finite and the candidate is at most
        ``max_detection_delay_increase_seconds`` longer than the baseline.
    """
    if (
        candidate is None
        or baseline is None
        or not (math.isfinite(candidate) and math.isfinite(baseline))
    ):
        return False
    units = 2 * SECOND
    delta = round(candidate * units) - round(baseline * units)
    return delta <= round(config["selection"]["max_detection_delay_increase_seconds"] * units)


def _score(report: Mapping[str, Any], scheme: str, metric: str) -> float | None:
    return report["schemes"][scheme]["subject_mean"][metric]["value"]


def _delay(report: Mapping[str, Any], scheme: str) -> float | None:
    return report["schemes"][scheme]["detection"]["delay_median_seconds"]


def choose_combination(report: Mapping[str, Any], config: Config) -> list[str]:
    """Apply the combination rule.

    Parameters
    ----------
    report : mapping
        Development report (see :func:`rimmes.reports.aggregate_schemes`)
        with XGBoost and the single methods.
    config : dict
        Method configuration (``selection`` section).

    Returns
    -------
    list of str
        Methods of the combination: the post-processor (if any), the feature
        methods in configuration order, then the training-strategy method (if any).
        Empty if XGBoost has no defined macro-F1.
    """
    settings = config["selection"]
    baseline = _score(report, "xgboost", "macro_f1")
    baseline_transitions = _score(report, "xgboost", "spurious_transitions_per_hour")
    baseline_delay = _delay(report, "xgboost")
    f1 = {scheme: _score(report, scheme, "macro_f1") for scheme in settings["main_schemes"]}
    if baseline is None:
        return []
    postprocessors = []
    for scheme in settings["postprocessors"]:
        transitions = _score(report, scheme, "spurious_transitions_per_hour")
        if (
            f1[scheme] is not None
            and f1[scheme] > baseline
            and transitions is not None
            and baseline_transitions is not None
            and transitions < baseline_transitions
            and speed_qualified(_delay(report, scheme), baseline_delay, config)
        ):
            postprocessors.append(scheme)
    quality = {
        scheme
        for scheme, value in f1.items()
        if value is not None
        and value > baseline
        and report["comparisons"][scheme]["macro_f1"]["improved"]
        >= settings["min_improved_subjects"]
    }
    trainers = [scheme for scheme in settings["trainers"] if scheme in quality]
    features = [scheme for scheme in settings["features"] if scheme in quality]
    return (
        ([max(postprocessors, key=f1.__getitem__)] if postprocessors else [])
        + features
        + ([max(trainers, key=f1.__getitem__)] if trainers else [])
    )


def choose_final(report: Mapping[str, Any], config: Config) -> dict[str, Any]:
    """Apply the final-choice rule.

    Parameters
    ----------
    report : mapping
        Development report including the combination (``combination``) if it was
        run, and ``combination_modules``.
    config : dict
        Method configuration (``selection`` section).

    Returns
    -------
    dict
        ``scheme`` (the chosen scheme), ``eligible`` (schemes satisfying the
        detection-delay constraint) and ``tied``; with ``reason`` if XGBoost is chosen
        because the rule cannot be applied.
    """
    settings = config["selection"]
    baseline_delay = _delay(report, "xgboost")
    if baseline_delay is None or not math.isfinite(baseline_delay):
        return {
            "scheme": "xgboost",
            "reason": "the detection-delay constraint cannot be evaluated",
            "eligible": [],
            "tied": [],
        }
    order = settings["complexity_order"]
    candidates = ["xgboost", *settings["main_schemes"]]
    if "combination" in report["schemes"]:
        candidates.append("combination")
    f1 = {scheme: _score(report, scheme, "macro_f1") for scheme in candidates}
    eligible = [
        scheme
        for scheme in candidates
        if f1[scheme] is not None
        and speed_qualified(_delay(report, scheme), baseline_delay, config)
    ]
    if not eligible:
        return {
            "scheme": "xgboost",
            "reason": "no scheme with a defined macro-F1 satisfies the detection-delay constraint",
            "eligible": [],
            "tied": [],
        }
    threshold = max(f1[scheme] for scheme in eligible) - settings["f1_tie_margin"]
    tied = [scheme for scheme in eligible if f1[scheme] >= threshold]

    def tie_break(scheme: str) -> tuple[float, int, bool, bool, int]:
        modules = (
            set(report["combination_modules"])
            if scheme == "combination"
            else {scheme} - {"xgboost"}
        )
        missed = report["schemes"][scheme]["detection"]["missed_detection_rate"]
        return (
            math.inf if missed is None else missed,
            len(modules),
            bool(modules & NEEDS_HISTORY),
            bool(modules & NEEDS_SECOND_LAYER),
            order.index(scheme),
        )

    return {"scheme": min(tied, key=tie_break), "eligible": eligible, "tied": tied}
