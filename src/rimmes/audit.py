"""Zero look-ahead audit by truncated replay.

For a selected set of output times ``t``, the recording is cut at ``t`` (only
sampling points recorded before ``t`` of the current physical segment are kept), the
output grid, the features and the scheme outputs are recomputed from the cut
recording, and every value at or before ``t`` must be bit-identical to the
value computed from the full recording. Any dependence on later sampling
points would change at least one value.

The audited output times are chosen at random, plus every position where
history handling could go wrong: the start of each state chain and physical
segment, outputs with a short history (fewer than
``audit.short_history_outputs`` earlier outputs in the state chain, or an
incomplete 4 s or 8 s window of the multi-scale features), and the neighbours
of ineligible windows.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np

from .config import Config
from .data import Samples, truncate_samples, window_grid
from .features import build_features, inclination_filter_states
from .models import Prediction, SchemeModel, SubjectData, apply_postprocessor

WINDOW_FIELDS = ("start_ns", "end_ns", "labels", "raw_labels", "eligible")
"""Window fields that must agree between the full and the truncated grid."""


def assert_bitwise_equal(expected: Any, found: Any, context: str) -> None:
    """Assert that two values are bit-identical.

    Arrays must have the same dtype, shape and bytes; dicts, tuples and lists
    are compared recursively; other values with ``==``.

    Parameters
    ----------
    expected, found : object
        Values to compare.
    context : str
        Prefix of the error message.

    Raises
    ------
    AssertionError
        At the first difference.
    """
    if expected is None or found is None:
        if expected is not found:
            raise AssertionError(f"{context}: one value is missing")
        return
    if isinstance(expected, np.ndarray):
        if (
            expected.dtype != found.dtype
            or expected.shape != found.shape
            or expected.tobytes() != found.tobytes()
        ):
            raise AssertionError(f"{context}: arrays differ")
        return
    if isinstance(expected, dict):
        if expected.keys() != found.keys():
            raise AssertionError(f"{context}: keys differ")
        for key in expected:
            assert_bitwise_equal(expected[key], found[key], f"{context}.{key}")
        return
    if isinstance(expected, (tuple, list)):
        if len(expected) != len(found):
            raise AssertionError(f"{context}: lengths differ")
        for i, (first, second) in enumerate(zip(expected, found, strict=True)):
            assert_bitwise_equal(first, second, f"{context}[{i}]")
        return
    if expected != found:
        raise AssertionError(f"{context}: values differ")


def audit_rows(subject: SubjectData, config: Config) -> tuple[np.ndarray, dict[str, int]]:
    """Choose the output times to audit.

    The random choice is drawn with :func:`numpy.random.default_rng` seeded
    from the SHA-256 of ``"<audit.seed>:<subject>"``, so it is fixed per
    subject.

    Parameters
    ----------
    subject : SubjectData
        Subject with its full-recording features.
    config : dict
        Method configuration (``audit`` and ``features`` sections).

    Returns
    -------
    rows : numpy.ndarray of int64
        Sorted, unique window indices to audit.
    reasons : dict of str to int
        Number of windows selected by each criterion (``random``,
        ``chain_start``, ``physical_start``, ``short_history``,
        ``excluded_neighbors``).
    """
    windows = subject.windows
    audit = config["audit"]
    seed_bytes = f"{audit['seed']}:{windows.subject}".encode("ascii")
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_bytes).digest(), "big"))
    length = len(windows.end_ns)
    random_rows = rng.choice(length, min(length, audit["random_outputs"]), replace=False)
    reset = np.flatnonzero(np.r_[True, windows.chains[1:] != windows.chains[:-1]])
    gap = np.flatnonzero(
        np.r_[True, windows.physical_segments[1:] != windows.physical_segments[:-1]]
    )
    history = audit["short_history_outputs"]
    short = (
        np.arange(length)
        - np.maximum.accumulate(np.where(np.isin(np.arange(length), reset), np.arange(length), -1))
        < history
    )
    if "multiscale" in subject.features:
        tail_flags = subject.features["multiscale"][
            :, -len(config["features"]["multiscale_seconds"]) :
        ]
        short |= np.any(tail_flags == 0, axis=1)
    excluded = np.flatnonzero(~windows.eligible)
    boundary = np.concatenate([excluded - 1, excluded, excluded + 1])
    boundary = boundary[(boundary >= 0) & (boundary < length)]
    rows = np.unique(np.r_[random_rows, reset, gap, np.flatnonzero(short), boundary])
    return rows, {
        "random": len(random_rows),
        "chain_start": len(reset),
        "physical_start": len(gap),
        "short_history": int(short.sum()),
        "excluded_neighbors": len(np.unique(boundary)),
    }


def select_rows(value: Any, rows: np.ndarray, total: int) -> Any:
    """Select the given windows from every per-window array in a nested value.

    Arrays (and tuples or lists) whose length equals ``total`` are indexed
    with ``rows``; dataclasses, dicts and shorter sequences are processed
    recursively; other values are returned unchanged.

    Parameters
    ----------
    value : object
        Prediction or nested structure.
    rows : numpy.ndarray of int
        Window indices.
    total : int
        Number of windows of the subject.

    Returns
    -------
    object
        The value restricted to ``rows``.
    """
    if is_dataclass(value):
        return {
            field.name: select_rows(getattr(value, field.name), rows, total)
            for field in fields(value)
        }
    if isinstance(value, dict):
        return {key: select_rows(item, rows, total) for key, item in value.items()}
    if isinstance(value, np.ndarray) and value.ndim and len(value) == total:
        return value[rows]
    if isinstance(value, (tuple, list)):
        if len(value) == total:
            return type(value)(value[i] for i in rows)
        return type(value)(select_rows(item, rows, total) for item in value)
    return value


def audit_subject(
    samples: Samples,
    subject: SubjectData,
    results: Mapping[str, tuple[Prediction, SchemeModel]],
    config: Config,
) -> dict[str, Any]:
    """Run the truncated-replay audit for one subject.

    For each audited output time ``t``, the windows of the same physical
    segment ending at or before ``t`` are compared: the grid fields, the
    state-chain restarts, every feature view, the filter state of the
    inclination-angle features (``inclination``, if present), and the outputs and
    internal state of every scheme.

    Parameters
    ----------
    samples : Samples
        Full recording of the subject.
    subject : SubjectData
        Output grid and features computed from the full recording.
    results : mapping of str to (Prediction, SchemeModel)
        Full-recording outputs of each scheme with its model.
    config : dict
        Method configuration.

    Returns
    -------
    dict
        ``checked`` (number of audited outputs), ``required_positions`` (see
        :func:`audit_rows`) and ``schemes``.

    Raises
    ------
    AssertionError
        If any value depends on sampling points recorded after its output time.
    """
    full = subject.windows
    count = len(full.end_ns)
    rows, reasons = audit_rows(subject, config)
    inclination_state = (
        inclination_filter_states(samples, full, config, rows)
        if "inclination" in subject.features
        else None
    )
    for check_index, row in enumerate(rows):
        cutoff = full.end_ns[row]
        physical = full.physical_segments[row]
        source_rows = np.flatnonzero((full.physical_segments == physical) & (full.end_ns <= cutoff))
        partial_samples = truncate_samples(samples, cutoff, physical_segment=int(physical))
        partial_windows = window_grid(partial_samples, config)
        message = f"{full.subject} t={cutoff}"
        for key in WINDOW_FIELDS:
            assert_bitwise_equal(
                getattr(full, key)[source_rows],
                getattr(partial_windows, key),
                f"{message} grid {key}",
            )
        full_chains = full.chains[source_rows]
        partial_chains = partial_windows.chains
        assert_bitwise_equal(
            full_chains[1:] != full_chains[:-1],
            partial_chains[1:] != partial_chains[:-1],
            f"{message} chain restarts",
        )
        features = build_features(partial_samples, partial_windows, config, tuple(subject.features))
        for view, values in features.items():
            assert_bitwise_equal(
                subject.features[view][source_rows], values, f"{message} {view} features"
            )
        if inclination_state is not None:
            cutoff_state = inclination_filter_states(
                partial_samples,
                partial_windows,
                config,
                [len(source_rows) - 1],
            )[0]
            assert_bitwise_equal(
                inclination_state[check_index], cutoff_state, f"{message} inclination filter state"
            )
        partial = SubjectData(partial_windows, features)
        base_probabilities: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
        for scheme, (expected, model) in results.items():
            key = id(model.base_model)
            if key not in base_probabilities:
                base_probabilities[key] = model.base_model.predict(partial)
            predicted = apply_postprocessor(model, partial, *base_probabilities[key])
            assert_bitwise_equal(
                select_rows(expected, source_rows, count),
                select_rows(predicted, np.arange(len(source_rows)), len(source_rows)),
                f"{message} {scheme} outputs and state",
            )
    return {"checked": len(rows), "required_positions": reasons, "schemes": sorted(results)}
