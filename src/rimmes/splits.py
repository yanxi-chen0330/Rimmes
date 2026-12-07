"""Subject draws, the development/testing split and subject-wise folds.

The 31 HARTH subjects, sorted by identifier, are drawn in two steps with
NumPy's ``PCG64`` generator (equal probabilities, without replacement):

1. ``split.eight_seed`` draws ``split.eight_count`` subjects, the subjects of
   the base classifier selection and of stage 1;
2. ``split.development_seed`` draws the other development subjects from the
   remaining ones. The eight subjects and these subjects form the development
   set; the rest form the testing set.

Folds are deterministic functions of the subject set: a set of subjects is
permuted with ``PCG64`` seeded from the SHA-256 digest of the sorted,
newline-joined identifiers, and the permutation is split into ``fold_count``
contiguous chunks (:func:`numpy.array_split`). The fold file lists the folds
of every training set reached by leaving out one development subject and then
descending three levels of validation folds, so that each experiment looks up
its folds instead of drawing them.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .data import CLASS_NAMES, manifest_text, read_samples, window_grid
from .io import write_json, write_text

logger = logging.getLogger(__name__)

HARTH_FILE = re.compile(r"S\d{3}\.csv")
"""File-name pattern of a HARTH subject."""

SPLIT_FILES = (
    "eight_subjects.json",
    "split.json",
    "folds.json",
    "final_folds.json",
    "development.sha256",
    "test.sha256",
)
"""Files written by :func:`write_split`."""


def set_key(subjects: Iterable[str]) -> str:
    """Return the canonical key of a set of subjects (sorted, comma-separated).

    Parameters
    ----------
    subjects : iterable of str
        Subject identifiers.

    Returns
    -------
    str
        Identifiers sorted and joined with commas.

    Raises
    ------
    ValueError
        If an identifier is repeated or contains a comma or newline.
    """
    ordered = tuple(sorted(subjects))
    if len(set(ordered)) != len(ordered) or any("," in sid or "\n" in sid for sid in ordered):
        raise ValueError("a subject set contains a repeated or invalid identifier")
    return ",".join(ordered)


def partition(subjects: Sequence[str], fold_count: int) -> list[list[str]]:
    """Split a set of subjects into deterministic folds.

    Parameters
    ----------
    subjects : sequence of str
        Sorted subject identifiers.
    fold_count : int
        Number of folds.

    Returns
    -------
    list of list of str
        ``fold_count`` folds, each sorted; the sizes differ by at most one.
    """
    # The digest is turned into an explicit big-endian seed for a fixed PCG64 permutation.
    digest = hashlib.sha256("\n".join(subjects).encode("utf-8")).digest()
    seed = int.from_bytes(digest[:16], "big")
    permutation = np.random.Generator(np.random.PCG64(seed)).permutation(subjects)
    return [sorted(chunk.tolist()) for chunk in np.array_split(permutation, fold_count)]


def make_folds(subjects: Iterable[str], fold_count: int = 5) -> dict[str, Any]:
    """List the folds of every nested training set of the development subjects.

    For each development subject left out, the remaining subjects form a
    training set; each training set is partitioned into folds, and the
    training sets obtained by leaving out one of its folds are visited in
    turn, down to three levels.

    Parameters
    ----------
    subjects : iterable of str
        Development subjects.
    fold_count : int, optional
        Number of folds. Default 5.

    Returns
    -------
    dict
        ``{"schema": 1, "fold_count": fold_count, "sets": {key: folds}}`` with
        the keys of :func:`set_key` in sorted order.

    Raises
    ------
    ValueError
        If a training set that must be partitioned has fewer than
        ``fold_count`` subjects.
    """
    subjects = tuple(sorted(subjects))
    sets: dict[str, list[list[str]]] = {}
    depth_seen: dict[str, int] = {}

    def visit(train: tuple[str, ...], remaining_depth: int) -> None:
        key = set_key(train)
        if depth_seen.get(key, -1) >= remaining_depth:
            return
        depth_seen[key] = remaining_depth
        if len(train) < fold_count and remaining_depth:
            raise ValueError(f"too few subjects for {fold_count} folds: {key}")
        parts = partition(train, fold_count) if len(train) >= fold_count else []
        sets[key] = parts
        if remaining_depth:
            for validation in parts:
                visit(tuple(sid for sid in train if sid not in validation), remaining_depth - 1)

    for held in subjects:
        visit(tuple(sid for sid in subjects if sid != held), 3)
    return {"schema": 1, "fold_count": fold_count, "sets": dict(sorted(sets.items()))}


def final_folds(subjects: Iterable[str], fold_count: int = 5) -> dict[str, Any]:
    """Return the folds of the full development set (used to tune the final models).

    Parameters
    ----------
    subjects : iterable of str
        Development subjects.
    fold_count : int, optional
        Number of folds. Default 5.

    Returns
    -------
    dict
        Same format as :func:`make_folds`, with the single development set.
    """
    subjects = tuple(sorted(subjects))
    return {
        "schema": 1,
        "fold_count": fold_count,
        "sets": {set_key(subjects): partition(subjects, fold_count)},
    }


def leave_one_out_folds(subjects: Sequence[str]) -> dict[str, Any]:
    """Return a fold registry for leave-one-subject-out cross-validation.

    For every training set reached by leaving out one subject, each of its
    subjects forms one validation fold.

    Parameters
    ----------
    subjects : sequence of str
        All subjects (for example the eight subjects of stage 1).

    Returns
    -------
    dict
        ``fold_count`` (the size of a training set) and ``sets`` in the format
        of :func:`make_folds`.
    """
    subjects = sorted(subjects)
    sets = {}
    for held_out in subjects:
        training = [sid for sid in subjects if sid != held_out]
        sets[set_key(training)] = [[sid] for sid in training]
    return {"schema": 1, "fold_count": len(subjects) - 1, "sets": sets}


def validation_folds(
    folds: Mapping[str, Any], subjects: Iterable[str]
) -> tuple[tuple[str, ...], ...]:
    """Look up and check the folds of a training set.

    Parameters
    ----------
    folds : mapping
        Content of a fold file (see :func:`make_folds`).
    subjects : iterable of str
        The training set.

    Returns
    -------
    tuple of tuple of str
        The folds of the training set.

    Raises
    ------
    KeyError
        If the training set is not in the fold file.
    ValueError
        If the folds do not partition the training set into ``fold_count``
        non-empty folds.
    """
    subjects = tuple(subjects)
    key = set_key(subjects)
    partitions = tuple(tuple(ids) for ids in folds["sets"][key])
    flat = [sid for ids in partitions for sid in ids]
    if (
        len(partitions) != folds["fold_count"]
        or not all(partitions)
        or sorted(flat) != sorted(subjects)
    ):
        raise ValueError(f"the folds do not partition the training set {key}")
    return partitions


def class_coverage(
    group: Iterable[str], counts: Mapping[str, np.ndarray]
) -> dict[str, dict[str, int]]:
    """Count eligible windows and subjects per class in a group of subjects.

    Parameters
    ----------
    group : iterable of str
        Subjects.
    counts : mapping of str to numpy.ndarray
        Eligible windows per class for each subject.

    Returns
    -------
    dict
        For each class, ``{"windows": total, "people": subjects with the class}``.
    """
    rows = np.stack([counts[sid] for sid in group])
    return {
        key: {"windows": int(rows[:, col].sum()), "people": int((rows[:, col] > 0).sum())}
        for col, key in enumerate(CLASS_NAMES)
    }


def draw_subjects(subjects: Sequence[str], config: Config) -> tuple[list[str], list[str]]:
    """Draw the eight subjects and the development set.

    Parameters
    ----------
    subjects : sequence of str
        All HARTH subjects.
    config : dict
        Method configuration (``split`` section).

    Returns
    -------
    eight : list of str
        The subjects of the first draw, sorted.
    development : list of str
        The development subjects (the eight subjects and the second draw),
        sorted.

    Raises
    ------
    ValueError
        If the number of subjects does not match the configuration.
    """
    rules = config["split"]
    universe = sorted(subjects)
    if len(universe) != rules["dev_count"] + rules["test_count"]:
        raise ValueError(
            f"expected {rules['dev_count'] + rules['test_count']} subjects, found {len(universe)}"
        )
    first = np.random.Generator(np.random.PCG64(rules["eight_seed"]))
    eight = first.choice(universe, size=rules["eight_count"], replace=False).tolist()
    remainder = sorted(set(universe) - set(eight))
    second = np.random.Generator(np.random.PCG64(rules["development_seed"]))
    extra = second.choice(remainder, size=rules["dev_count"] - len(eight), replace=False)
    return sorted(eight), sorted(set(eight).union(extra.tolist()))


def draw_split(data_dir: Path, config: Config) -> tuple[dict[str, Any], dict[str, Any]]:
    """Draw the subjects from the HARTH files in a directory.

    Only timestamps and labels are read, to count the eligible windows of each
    class per subject (recorded as the class coverage of both sets).

    Parameters
    ----------
    data_dir : pathlib.Path
        Directory with the HARTH CSV files (``S###.csv``).
    config : dict
        Method configuration (``split`` and ``data`` sections).

    Returns
    -------
    eight : dict
        ``schema``, ``seed`` and ``subjects`` of the first draw.
    record : dict
        The split: ``schema``, ``seed`` (of the second draw), ``development``,
        ``test`` and per-class ``coverage``.
    """
    subjects = tuple(
        sorted(path.stem for path in data_dir.iterdir() if HARTH_FILE.fullmatch(path.name))
    )
    eight, development = draw_subjects(subjects, config)
    test = sorted(set(subjects) - set(development))
    counts = {}
    for sid in subjects:
        samples = read_samples(data_dir, sid, subjects, config, signals=False)
        windows = window_grid(samples, config, include_runs=False)
        counts[sid] = np.bincount(windows.labels[windows.eligible], minlength=len(CLASS_NAMES))
    rules = config["split"]
    record = {
        "schema": 1,
        "seed": rules["development_seed"],
        "development": development,
        "test": test,
        "coverage": {
            "development": class_coverage(development, counts),
            "test": class_coverage(test, counts),
        },
    }
    return {"schema": 1, "seed": rules["eight_seed"], "subjects": eight}, record


def write_split(data_dir: Path, output_dir: Path, config: Config) -> dict[str, Any]:
    """Draw the subjects and write the split with its folds and data manifests.

    Writes the files of :data:`SPLIT_FILES` into ``output_dir``; existing files
    are never overwritten. ``development.sha256`` and ``test.sha256`` list the
    SHA-256 of every CSV file in ``sha256sum`` format, so that the data can
    later be checked with ``sha256sum -c``.

    Parameters
    ----------
    data_dir : pathlib.Path
        Directory with the HARTH CSV files.
    output_dir : pathlib.Path
        Output directory.
    config : dict
        Method configuration.

    Returns
    -------
    dict
        The split record.

    Raises
    ------
    FileExistsError
        If an output file already exists.
    """
    output_dir = Path(output_dir)
    existing = [name for name in SPLIT_FILES if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"split files already exist in {output_dir}: {existing}")
    eight, record = draw_split(Path(data_dir), config)
    fold_count = config["split"]["fold_count"]
    write_json(output_dir / "eight_subjects.json", eight, exclusive=True)
    write_json(output_dir / "split.json", record, exclusive=True)
    write_json(
        output_dir / "folds.json", make_folds(record["development"], fold_count), exclusive=True
    )
    write_json(
        output_dir / "final_folds.json",
        final_folds(record["development"], fold_count),
        exclusive=True,
    )
    for name, group in (
        ("development.sha256", record["development"]),
        ("test.sha256", record["test"]),
    ):
        write_text(output_dir / name, manifest_text(Path(data_dir), group), exclusive=True)
    logger.info(
        "eight subjects (seed %d): %s; development set (seed %d): %d subjects, testing set: %d",
        eight["seed"],
        ", ".join(eight["subjects"]),
        record["seed"],
        len(record["development"]),
        len(record["test"]),
    )
    return record
