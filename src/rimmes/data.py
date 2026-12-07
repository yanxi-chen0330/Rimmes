"""Raw data access, the causal output grid and the scoring segments.

A subject's CSV file (HARTH or HAR70+) is read by column name and checked,
raw labels are mapped to six classes, and the sampling points are cut
into 2 s windows. Window ``i`` covers the half-open interval ``[t - 2 s, t)`` and its
output is produced at ``t``; no window spans a physical break.

Two notions of continuity are built here:

* the **state chain** (``Windows.chains``): all history (the 4 s and 8 s
  windows of the multi-scale features, vote queues, filter states, the HMM
  forward filter) is carried along a chain and restarts at a physical break or
  after a missing window;
* the **scoring segment** (``Windows.scoring_segments``): two eligible windows
  are *adjacent* if they follow each other directly in the same state chain,
  with no skipped or excluded window between them; a scoring segment is a
  maximal run of adjacent eligible windows. The spurious transitions and the
  detection events only compare adjacent windows.

A window that contains an excluded label continues its state chain but
interrupts the scoring segment.

Time is stored as int64 nanoseconds relative to the subject's first sampling point;
accelerations are in g.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Container, Iterable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .io import sha256_file

logger = logging.getLogger(__name__)

SECOND = 1_000_000_000
"""Nanoseconds per second."""

CLASS_NAMES = ("walking", "running", "standing", "sitting", "lying", "cycling")
"""Merged classes; the position in this tuple is the class code 0-5."""

SIGNALS = ("back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z")
"""Acceleration columns (g), in the column order of ``Samples.values``."""

LABEL_COLUMNS = ("timestamp", "label")
"""Columns needed when sensor values are not required."""

EXCLUDED = -1
"""Class code of sampling points whose raw label is excluded."""

_SUBJECT_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
_MANIFEST_LINE = re.compile(r"([0-9a-fA-F]{64})  ([A-Za-z0-9_-]+)\.csv")


@dataclass(frozen=True)
class Samples:
    """Arrays of one subject with one entry per sampling point.

    Attributes
    ----------
    subject : str
        Subject identifier (file-name stem, e.g. ``"S006"`` or ``"501"``).
    time_ns : numpy.ndarray of int64, shape (n,)
        Times of the sampling points in nanoseconds relative to the first
        sampling point, strictly increasing.
    physical_bounds : numpy.ndarray of int64, shape (m + 1,)
        Physical segment ``k`` covers the sampling points
        ``physical_bounds[k]:physical_bounds[k + 1]``.
    labels : numpy.ndarray of int8, shape (n,)
        Class code per sampling point (0 walking, 1 running, 2 standing,
        3 sitting, 4 lying, 5 cycling), or ``EXCLUDED`` (-1).
    raw_labels : numpy.ndarray of int16, shape (n,)
        Raw label per sampling point.
    values : numpy.ndarray of float64, shape (n, 6), or None
        Accelerations in g in ``SIGNALS`` order; None if only timestamps and
        labels were read.
    """

    subject: str
    time_ns: np.ndarray
    physical_bounds: np.ndarray
    labels: np.ndarray
    raw_labels: np.ndarray
    values: np.ndarray | None


@dataclass(frozen=True)
class Windows:
    """The output grid of one subject: one row per output time.

    Attributes
    ----------
    subject : str
        Subject identifier.
    sample_start, sample_stop : numpy.ndarray of int64, shape (w,)
        Index range ``[sample_start, sample_stop)`` of the sampling points in
        each window.
    start_ns, end_ns : numpy.ndarray of int64, shape (w,)
        Window bounds in nanoseconds; the output time is ``end_ns``.
    chains : numpy.ndarray of int64, shape (w,)
        State-chain identifier.
    physical_segments : numpy.ndarray of int64, shape (w,)
        Physical segment of each window.
    labels : numpy.ndarray of int8, shape (w,)
        Class code of the last sampling point in the window (``EXCLUDED`` if
        that sampling point has an excluded label).
    raw_labels : numpy.ndarray of int16, shape (w,)
        Raw label of the last sampling point in the window.
    eligible : numpy.ndarray of bool, shape (w,)
        True if no sampling point of the window has an excluded label. Only eligible
        windows are used for training, tuning, scoring and HMM estimation.
    scoring_segments : numpy.ndarray of int64, shape (w,)
        Scoring segment of each eligible window, -1 otherwise (empty if the
        grid was built with ``include_runs=False``).
    activity_runs : numpy.ndarray of int64, shape (r, 4)
        Sampling-point-level activity runs inside scoring segments, with columns
        ``(scoring_segment, start_ns, end_ns, class)``.
    """

    subject: str
    sample_start: np.ndarray
    sample_stop: np.ndarray
    start_ns: np.ndarray
    end_ns: np.ndarray
    chains: np.ndarray
    physical_segments: np.ndarray
    labels: np.ndarray
    raw_labels: np.ndarray
    eligible: np.ndarray
    scoring_segments: np.ndarray
    activity_runs: np.ndarray


def subject_file(data_dir: Path, subject: str, allowed: Container[str]) -> Path:
    """Return the CSV file of an allowed subject, refusing anything else.

    Parameters
    ----------
    data_dir : pathlib.Path
        Directory with the CSV files.
    subject : str
        Subject identifier.
    allowed : container of str
        Subjects that the calling step may open.

    Returns
    -------
    pathlib.Path
        ``data_dir / f"{subject}.csv"``.

    Raises
    ------
    ValueError
        If the subject is not allowed, the identifier is malformed, or the file
        is missing, not a regular file or reached through a symbolic link.

    Notes
    -----
    Every raw file is opened through this function, so that a step can only
    ever read the subjects it is allowed to see (for example, development code
    can never read held-out testing subjects).
    """
    if subject not in allowed or not _SUBJECT_PATTERN.fullmatch(subject):
        raise ValueError(f"access to subject {subject!r} is not allowed in this step")
    directory = data_dir.resolve(strict=True)
    path = directory / f"{subject}.csv"
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"missing or invalid CSV file: {path}")
    return path


def verify_manifest(
    data_dir: Path, manifest_file: Path, expected_subjects: Iterable[str], *, subset: bool = False
) -> tuple[str, ...]:
    """Check the subjects listed in a manifest, then the SHA256 of their files.

    Parameters
    ----------
    data_dir : pathlib.Path
        Directory with the CSV files.
    manifest_file : pathlib.Path
        Manifest in ``sha256sum`` format: ``<64 hex digits>  <subject>.csv``.
    expected_subjects : iterable of str
        The exact set of subjects the manifest must list, or with ``subset``
        the subjects it must include.
    subset : bool, optional
        If True, the manifest may list further subjects; only the files of
        ``expected_subjects`` are checked. Default False.

    Returns
    -------
    tuple of str
        The expected subjects, sorted.

    Raises
    ------
    ValueError
        On a malformed or duplicated line, a different subject list, or a
        digest that does not match.
    """
    entries: dict[str, str] = {}
    for line in manifest_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = _MANIFEST_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"malformed manifest line {line!r}")
        expected_hash, subject = match.groups()
        if subject in entries:
            raise ValueError(f"subject {subject} is listed twice in {manifest_file}")
        entries[subject] = expected_hash.lower()
    expected = tuple(sorted(expected_subjects))
    # The complete list is checked before any data file is touched.
    if subset:
        if not expected or not set(expected) <= set(entries):
            raise ValueError(f"{manifest_file} must list {expected}")
    elif not expected or tuple(sorted(entries)) != expected:
        raise ValueError(f"{manifest_file} must list exactly {expected}")
    for subject in expected:
        path = subject_file(data_dir, subject, entries)
        logger.debug("hashing %s", path)
        if sha256_file(path) != entries[subject]:
            raise ValueError(f"SHA256 mismatch for {path.name}: the file differs from the dataset")
    return expected


def manifest_text(data_dir: Path, subjects: Collection[str]) -> str:
    """Build a manifest (``sha256sum`` format) for a set of subjects.

    Parameters
    ----------
    data_dir : pathlib.Path
        Directory with the CSV files.
    subjects : collection of str
        Subjects to include; also used as the allow-list.

    Returns
    -------
    str
        One line ``<sha256>  <subject>.csv`` per subject, sorted by subject.
    """
    lines = []
    for subject in sorted(subjects):
        path = subject_file(data_dir, subject, subjects)
        lines.append(f"{sha256_file(path)}  {path.name}\n")
    return "".join(lines)


def read_samples(
    data_dir: Path,
    subject: str,
    allowed: Container[str],
    config: Config,
    *,
    signals: bool = True,
) -> Samples:
    """Read and validate one subject's CSV file by column name.

    Parameters
    ----------
    data_dir : pathlib.Path
        Directory with the CSV files.
    subject : str
        Subject identifier.
    allowed : container of str
        Subjects the calling step may open.
    config : dict
        Method configuration (``data`` section).
    signals : bool, optional
        If False, read only ``timestamp`` and ``label``. Default True.

    Returns
    -------
    Samples
        Times in ns relative to the first sampling point, accelerations in g.

    Raises
    ------
    ValueError
        On missing timestamps, an empty file, non-increasing timestamps, a
        sampling interval incompatible with the nominal rate, an undefined raw
        label or a non-finite sensor value.

    Notes
    -----
    A physical break is an interval strictly longer than
    ``physical_gap_seconds``. The median of the other intervals must be
    within ``nominal_sample_interval_tolerance_ns`` of ``1 s / sample_rate``.
    Excluded raw labels map to ``EXCLUDED``; any other unmapped label is an
    error. No outlier removal, interpolation, resampling or filtering is done.
    """
    rules = config["data"]
    path = subject_file(data_dir, subject, allowed)
    columns = ("timestamp", *SIGNALS, "label") if signals else LABEL_COLUMNS
    logger.debug("reading %s columns %s", path, columns)
    types = (
        {"label": "int16", **dict.fromkeys(SIGNALS, "float64")} if signals else {"label": "int16"}
    )
    # Columns are selected by name: some files carry an additional index column.
    frame = pd.read_csv(path, usecols=columns, dtype=types)
    stamps = pd.to_datetime(frame["timestamp"], format="ISO8601", errors="raise")
    if stamps.isna().any() or not len(stamps):
        raise ValueError(f"{subject}: missing timestamps or no samples")
    time_ns = stamps.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    time_ns -= time_ns[0]
    delta = np.diff(time_ns)
    gap = delta > round(rules["physical_gap_seconds"] * SECOND)
    nominal = SECOND // rules["sample_rate"]
    if (
        np.any(delta <= 0)
        or not (~gap).any()
        or abs(np.median(delta[~gap]) - nominal) > rules["nominal_sample_interval_tolerance_ns"]
    ):
        raise ValueError(f"{subject}: timestamps not increasing or sampling rate not as expected")
    raw_labels = frame["label"].to_numpy()
    class_codes = {
        code: index for index, name in enumerate(CLASS_NAMES) for code in rules["classes"][name]
    }
    excluded = set(rules["excluded_raw_labels"])
    undefined = set(np.unique(raw_labels)) - class_codes.keys() - excluded
    if undefined:
        raise ValueError(f"{subject}: undefined raw labels {sorted(undefined)}")
    lookup = np.full(max((*class_codes, *excluded)) + 1, EXCLUDED, dtype=np.int8)
    for code, index in class_codes.items():
        lookup[code] = index
    values = frame[list(SIGNALS)].to_numpy() if signals else None
    if values is not None and not np.isfinite(values).all():
        raise ValueError(f"{subject}: non-finite sensor values")
    physical_bounds = np.r_[0, np.flatnonzero(gap) + 1, len(time_ns)]
    return Samples(subject, time_ns, physical_bounds, lookup[raw_labels], raw_labels, values)


def truncate_samples(samples: Samples, end_ns: int, physical_segment: int | None = None) -> Samples:
    """Keep only the sampling points strictly before ``end_ns``.

    Parameters
    ----------
    samples : Samples
        Sampling points of one subject.
    end_ns : int
        Output time in nanoseconds; sampling points at or after it are dropped.
    physical_segment : int or None, optional
        If given, keep only this physical segment (a replay then starts at its
        first sampling point).

    Returns
    -------
    Samples
        Truncated recording. Times keep their original values, so the window
        grid of the retained sampling points is aligned with the original grid.

    Notes
    -----
    Used by the causality audit: everything recomputed from the truncated
    recording must equal the full computation.
    """
    bounds = samples.physical_bounds
    start = 0 if physical_segment is None else bounds[physical_segment]
    limit = len(samples.time_ns) if physical_segment is None else bounds[physical_segment + 1]
    # searchsorted (left) keeps sampling points with time < end_ns only.
    stop = min(limit, np.searchsorted(samples.time_ns, end_ns))
    inner = bounds[(bounds > start) & (bounds < stop)]
    physical_bounds = np.r_[0, inner - start, stop - start] if stop > start else np.array([0])
    return Samples(
        samples.subject,
        samples.time_ns[start:stop],
        physical_bounds,
        samples.labels[start:stop],
        samples.raw_labels[start:stop],
        samples.values[start:stop] if samples.values is not None else None,
    )


def _scoring_axis(
    samples: Samples,
    sample_start: np.ndarray,
    sample_stop: np.ndarray,
    end_ns: np.ndarray,
    chains: np.ndarray,
    eligible: np.ndarray,
    nominal_interval: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build scoring segments and sampling-point-level activity runs.

    Parameters
    ----------
    samples : Samples
        Sampling points of the subject.
    sample_start, sample_stop : numpy.ndarray of int64
        Index range of the sampling points of each window.
    end_ns : numpy.ndarray of int64
        Output times.
    chains : numpy.ndarray of int64
        State chain of each window.
    eligible : numpy.ndarray of bool
        Windows without excluded labels.
    nominal_interval : int
        Nominal sampling interval in ns.

    Returns
    -------
    scoring_segments : numpy.ndarray of int64, shape (w,)
        Scoring segment per window, -1 for ineligible windows.
    activity_runs : numpy.ndarray of int64, shape (r, 4)
        Rows ``(scoring_segment, start_ns, end_ns, class)``.

    Notes
    -----
    Two eligible windows are adjacent if they follow each other directly in
    the same state chain, with no skipped or excluded window between them. A
    scoring segment is a maximal run of adjacent eligible windows. Inside it,
    an activity run
    starts at the first sampling point of a class and ends at the first
    sampling point of the next class; the last run ends at
    ``min(t_last + one interval, end of the last window)``, where ``t_last`` is
    the time of the last sampling point.
    """
    scoring_segments = np.full(len(sample_start), -1, dtype=np.int64)
    positions = np.flatnonzero(eligible)
    runs = []
    if len(positions):
        # A segment ends at an excluded output (a gap in the positions) or at a new state chain.
        breaks = (np.diff(positions) != 1) | (np.diff(chains[positions]) != 0)
        bounds = np.r_[0, np.flatnonzero(breaks) + 1, len(positions)]
        for segment, (a, b) in enumerate(pairwise(bounds)):
            rows = positions[a:b]
            scoring_segments[rows] = segment
            lo, hi = sample_start[rows[0]], sample_stop[rows[-1]]
            changes = lo + np.flatnonzero(np.diff(samples.labels[lo:hi])) + 1
            run_starts = np.r_[lo, changes]
            end = min(samples.time_ns[hi - 1] + nominal_interval, end_ns[rows[-1]])
            runs.extend(
                zip(
                    np.full(len(run_starts), segment),
                    samples.time_ns[run_starts],
                    np.r_[samples.time_ns[changes], end],
                    samples.labels[run_starts],
                    strict=True,
                )
            )
    return scoring_segments, np.asarray(runs, dtype=np.int64).reshape(-1, 4)


def window_grid(samples: Samples, config: Config, *, include_runs: bool = True) -> Windows:
    """Build the causal output grid of one subject.

    Parameters
    ----------
    samples : Samples
        Sampling points of the subject (full or truncated).
    config : dict
        Method configuration (``window_seconds``, ``min_window_samples``,
        ``sample_rate``).
    include_runs : bool, optional
        Also build the scoring segments and activity runs. Default True.

    Returns
    -------
    Windows
        One row per output time.

    Notes
    -----
    Within a physical segment whose first sampling point is at time s, window
    k is ``[s + 2k, s + 2(k + 1))`` seconds; a sampling point exactly on an edge
    belongs to the later window. A window is output only if it holds at least
    ``min_window_samples`` sampling points. Its label is that of its last
    sampling point.
    A window with an excluded label is output and continues the state chain,
    but is not eligible.
    """
    rules = config["data"]
    width = round(rules["window_seconds"] * SECOND)
    minimum = rules["min_window_samples"]
    parts: list[list[np.ndarray]] = [[] for _ in range(6)]
    bounds = samples.physical_bounds
    for segment, (lo, hi) in enumerate(pairwise(bounds)):
        # Window index relative to the first sampling point of the physical segment.
        bin_ids = (samples.time_ns[lo:hi] - samples.time_ns[lo]) // width
        edges = np.r_[lo, lo + np.flatnonzero(np.diff(bin_ids)) + 1, hi]
        first, last = edges[:-1], edges[1:]
        eligible = np.add.reduceat(samples.labels[lo:hi] < 0, first - lo) == 0
        valid = last - first >= minimum
        ids = bin_ids[first[valid] - lo]
        if len(ids):
            starts = samples.time_ns[lo] + ids * width
            # A new state chain starts at the segment start and after any missing window.
            breaks = np.r_[True, np.diff(ids) != 1]
            columns = (
                first[valid],
                last[valid],
                starts,
                breaks,
                np.full(len(ids), segment),
                eligible[valid],
            )
            for target, value in zip(parts, columns, strict=True):
                target.append(value)
    dtypes = (np.int64, np.int64, np.int64, bool, np.int64, bool)
    first, last, starts, breaks, physical, eligible = (
        np.concatenate(part) if part else np.empty(0, dtype=dtype)
        for part, dtype in zip(parts, dtypes, strict=True)
    )
    chains = np.cumsum(breaks) - 1
    ends = starts + width
    if include_runs:
        scoring_segments, activity_runs = _scoring_axis(
            samples, first, last, ends, chains, eligible, SECOND // rules["sample_rate"]
        )
    else:
        scoring_segments = np.empty(0, dtype=np.int64)
        activity_runs = np.empty((0, 4), dtype=np.int64)
    return Windows(
        samples.subject,
        first,
        last,
        starts,
        ends,
        chains,
        physical,
        samples.labels[last - 1],
        samples.raw_labels[last - 1],
        eligible,
        scoring_segments,
        activity_runs,
    )
