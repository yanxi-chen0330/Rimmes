"""Synthetic data and an end-to-end run of the development experiment.

The synthetic subjects are short HARTH-like recordings generated from a fixed
seed. Each contains all six classes, two consecutive standing blocks (a
stable segment), a physical break, the excluded raw labels, and dropped
sampling points that make one window too short (a restart of the state chain). The
end-to-end run executes every development task on CPU, checks that reruns
reuse the stored artifacts unchanged, that a ``postprocessing`` task refuses
to start before its ``probabilities`` task, and that no held-out
probabilities used the subject's own labels, and then aggregates the
results.
"""

from __future__ import annotations

import csv
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .config import Config
from .data import CLASS_NAMES, SIGNALS, Samples, manifest_text
from .io import environment_versions, read_json, sha256_file, write_json, write_text
from .metrics import detection_events, spurious_transition_rate
from .models import SubjectData, TuningCache
from .splits import make_folds
from .stage2 import (
    MODULE_TASKS,
    Experiment,
    assert_isolation,
    execute_task,
    gather_results,
)

logger = logging.getLogger(__name__)

VIEWS = ("base", "multiscale", "gait_periodicity", "inclination")
"""Feature views computed for the synthetic subjects."""


def make_subject(path: Path, number: int, config: Config) -> None:
    """Write one synthetic subject as a HARTH-style CSV file.

    The recording consists of 12 s activity blocks (``synthetic.activity_seconds``):
    walking, running, standing, standing, sitting, lying, cycling, then a
    physical break of ``synthetic.gap_seconds`` and one block of each class.
    After the break, one sampling point with each excluded raw label is
    inserted, and in the last block every second sampling point is dropped
    from a short stretch so that one window has fewer than
    ``min_window_samples`` sampling points. The
    signals are class-dependent sinusoids plus Gaussian noise
    (``SeedSequence([synthetic.seed, number])``).

    Parameters
    ----------
    path : pathlib.Path
        Output CSV file.
    number : int
        Subject number (selects the random stream and the start date).
    config : dict
        Method configuration (``synthetic`` and ``data`` sections).
    """
    rules = config["synthetic"]
    rng = np.random.default_rng(np.random.SeedSequence([rules["seed"], number]))
    rate = config["data"]["sample_rate"]
    width = config["data"]["window_seconds"]
    seconds = rules["activity_seconds"]
    block = seconds * rate
    first_activities = (0, 1, 2, 2, 3, 4, 5)
    second_activities = tuple(range(len(CLASS_NAMES)))
    cut = len(first_activities) * block
    total = cut + len(second_activities) * block
    ticks = np.arange(total)
    clock = ticks + (ticks >= cut) * (rules["gap_seconds"] * rate)
    labels = np.array([config["data"]["classes"][key][0] for key in CLASS_NAMES], dtype=np.int16)
    # Two consecutive standing blocks give the stable segment a scorable pair of outputs.
    activity = np.repeat(first_activities + second_activities, block)
    raw = labels[activity].copy()
    for position, label in enumerate(config["data"]["excluded_raw_labels"]):
        raw[cut + position * block + rate] = label
    keep = np.ones(total, dtype=bool)
    minimum = config["data"]["min_window_samples"]
    dropped = rate * width - minimum + 1
    keep[cut + block * (len(labels) - 1) + np.arange(1, 2 * dropped, 2)] = False
    phase = 2 * np.pi * (0.8 + activity / 3) * ((ticks % block) / rate)
    direction = np.array([[1, -1, 0.5, -1, 1, -0.5]])
    magnitude = (0.02 + activity[:, None] * 0.045) * np.sin(phase[:, None]) * direction
    orientation = np.column_stack(
        (
            activity * 0.16,
            np.ones(total),
            activity * -0.11,
            activity * -0.12,
            np.ones(total),
            activity * 0.15,
        )
    )
    values = magnitude + orientation + rng.normal(0, 0.003, (total, len(SIGNALS)))
    start = datetime(2026, 1, 1) + timedelta(days=number)
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(("timestamp", *SIGNALS, "label"))
        for tick, row, label in zip(clock[keep], values[keep], raw[keep], strict=True):
            timestamp = start + timedelta(seconds=float(tick) / rate)
            out.writerow(
                (
                    timestamp.isoformat(sep=" ", timespec="microseconds"),
                    *(f"{value:.8f}" for value in row),
                    int(label),
                )
            )


HAR70PLUS_RELABEL = {"2": "4", "13": "5", "10": "6", "11": "6", "17": "6"}
"""Raw-label changes that turn a synthetic HARTH file into a HAR70+-style file."""


def make_external_subject(path: Path, number: int, config: Config) -> None:
    """Write one synthetic subject in the style of a HAR70+ file.

    The recording of :func:`make_subject` is rewritten with millisecond
    timestamps and HAR70+ labels: running becomes stairs (ascending),
    cycling becomes stairs (descending), and the excluded labels become
    standing.

    Parameters
    ----------
    path : pathlib.Path
        Output CSV file.
    number : int
        Subject number.
    config : dict
        Method configuration.
    """
    make_subject(path, number, config)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = list(reader)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for timestamp, *fields, label in rows:
            writer.writerow([timestamp[:-3], *fields, HAR70PLUS_RELABEL.get(label, label)])


def make_fixture(directory: Path, config: Config) -> tuple[Path, Path]:
    """Create (or check) the synthetic data, split, folds and manifest.

    Parameters
    ----------
    directory : pathlib.Path
        Run directory; inputs go to ``inputs/``.
    config : dict
        Method configuration.

    Returns
    -------
    data_dir : pathlib.Path
        Directory with the synthetic CSV files.
    splits_dir : pathlib.Path
        Directory with ``split.json``, ``folds.json`` and ``development.sha256``.

    Raises
    ------
    ValueError
        If existing inputs differ from those recorded when they were created.
    """
    inputs = Path(directory).resolve() / "inputs"
    data_dir, splits_dir = inputs / "csv", inputs / "splits"
    marker = inputs / "fixture.json"
    names = ("split.json", "folds.json", "development.sha256")
    if marker.exists():
        recorded = read_json(marker)
        if recorded != {name: sha256_file(splits_dir / name) for name in names}:
            raise ValueError(f"the synthetic inputs in {inputs} were changed after creation")
        return data_dir, splits_dir
    count = config["synthetic"]["subjects"]
    subjects = tuple(f"S{number:03d}" for number in range(101, 101 + count))
    data_dir.mkdir(parents=True, exist_ok=True)
    for number, sid in enumerate(subjects):
        make_subject(data_dir / f"{sid}.csv", number, config)
    split = {
        "schema": 1,
        "seed": config["synthetic"]["seed"],
        "development": list(subjects),
        "test": [],
    }
    write_json(splits_dir / "split.json", split)
    write_json(splits_dir / "folds.json", make_folds(subjects, config["split"]["fold_count"]))
    write_text(splits_dir / "development.sha256", manifest_text(data_dir, subjects))
    write_json(marker, {name: sha256_file(splits_dir / name) for name in names})
    return data_dir, splits_dir


def check_fixture(
    loaded: dict[str, tuple[Samples, SubjectData]], config: Config
) -> dict[str, dict[str, Any]]:
    """Check that every synthetic subject exercises the timing edge cases.

    Parameters
    ----------
    loaded : dict
        ``(samples, subject)`` pairs (sampling points and output grid) of every
        synthetic subject.
    config : dict
        Method configuration.

    Returns
    -------
    dict
        Per subject: ``classes``, ``stable_pairs``, ``observable_events``,
        ``missing_window_restarts`` and ``excluded_windows``.

    Raises
    ------
    AssertionError
        If a subject lacks a class, a physical break, a stable pair, an
        observable transition, a chain restart without a physical break, or
        an excluded window.
    """
    coverage = {}
    for sid, (samples, subject) in loaded.items():
        windows = subject.windows
        classes = np.unique(windows.labels[windows.eligible]).tolist()
        stable_pairs = spurious_transition_rate(windows, windows.labels, config)["pairs"]
        events = sum(
            event["observable"] for event in detection_events(windows, windows.labels, config)
        )
        restarts = int(
            np.count_nonzero(
                (np.diff(windows.physical_segments) == 0) & (np.diff(windows.chains) != 0)
            )
        )
        excluded = int(np.count_nonzero(~windows.eligible))
        if (
            classes != list(range(len(CLASS_NAMES)))
            or len(samples.physical_bounds) <= 2
            or not all((stable_pairs, events, restarts, excluded))
        ):
            raise AssertionError(f"{sid}: the synthetic data lacks a required edge case")
        coverage[sid] = {
            "classes": classes,
            "stable_pairs": stable_pairs,
            "observable_events": events,
            "missing_window_restarts": restarts,
            "excluded_windows": excluded,
        }
    return coverage


def quick_config(config: Config) -> Config:
    """Return the configuration with the reduced ``synthetic.quick_grid``.

    Parameters
    ----------
    config : dict
        Method configuration.

    Returns
    -------
    dict
        A copy with ``xgboost.grid`` replaced.
    """
    config = deepcopy(config)
    config["xgboost"]["grid"] = deepcopy(config["synthetic"]["quick_grid"])
    return config


def _one_fold(
    experiment: Experiment,
    loaded: dict[str, tuple[Samples, SubjectData]],
    cache: TuningCache,
    modules: tuple[str, ...],
    sid: str,
) -> tuple[str, dict[str, float], dict[str, Any], int]:
    times, audits = {}, {}
    isolated = 0
    for task in ("probabilities", "postprocessing", *MODULE_TASKS, "combination"):
        task_modules = modules if task == "combination" else None
        artifact, _ = execute_task(
            experiment, task, sid, cache=cache, loaded=loaded, modules=task_modules
        )
        times[task] = artifact["seconds"]
        audits[task] = artifact["audit"]
        if task == "probabilities":
            result = artifact["result"]
            records = (
                result.outer,
                *result.inner.values(),
                *(item for group in result.nested.values() for item in group.values()),
            )
            for record in records:
                assert_isolation(record.subject, record.training_subjects, record.tuning_subjects)
                isolated += 1
        before = sha256_file(experiment.task_path(task, sid))
        _, reused = execute_task(
            experiment, task, sid, cache=cache, loaded=loaded, modules=task_modules
        )
        if not reused or sha256_file(experiment.task_path(task, sid)) != before:
            raise AssertionError(f"{task} {sid}: a rerun did not reuse the stored artifact")
    return sid, times, audits, isolated


_worker_args: tuple[Any, ...] = ()


def _init_worker(
    experiment: Experiment,
    loaded: dict[str, tuple[Samples, SubjectData]],
    modules: tuple[str, ...],
) -> None:
    global _worker_args
    _worker_args = experiment, loaded, TuningCache(), modules


def _worker(sid: str) -> tuple[str, dict[str, float], dict[str, Any], int]:
    return _one_fold(*_worker_args, sid)


def run_synthetic(
    directory: Path, config: Config, *, workers: int = 1, quick: bool = False
) -> dict[str, Any]:
    """Run the whole development experiment on synthetic data (CPU).

    Parameters
    ----------
    directory : pathlib.Path
        Run directory (inputs and outputs).
    config : dict
        Method configuration; XGBoost runs on ``synthetic.device`` with
        ``synthetic.threads`` threads.
    workers : int, optional
        Number of parallel processes (outer folds). Default 1.
    quick : bool, optional
        Use the reduced hyperparameter grid ``synthetic.quick_grid``.
        Default False.

    Returns
    -------
    dict
        Summary of the checks, also written to ``synthetic_checks.json``.

    Raises
    ------
    ValueError
        If ``workers`` is not between 1 and the number of subjects.
    AssertionError
        If a check fails.
    """
    start = perf_counter()
    directory = Path(directory).resolve()
    config = quick_config(config) if quick else deepcopy(config)
    config["xgboost"]["fixed"]["device"] = config["synthetic"]["device"]
    config["xgboost"]["fixed"]["nthread"] = config["synthetic"]["threads"]
    data_dir, splits_dir = make_fixture(directory, config)
    output_dir = directory / "outputs"
    experiment = Experiment.open(config, data_dir, splits_dir, output_dir, synthetic=True)
    if not 1 <= workers <= len(experiment.subjects):
        raise ValueError("workers must be between 1 and the number of subjects")
    loaded = {sid: experiment.read(sid, VIEWS) for sid in experiment.subjects}
    coverage = check_fixture(loaded, config)
    write_json(output_dir / "fixture_coverage.json", {"subjects": coverage})
    modules = tuple(config["synthetic"]["combination"])
    first = experiment.subjects[0]
    if not experiment.task_path("probabilities", first).exists():
        try:
            execute_task(experiment, "postprocessing", first, loaded=loaded)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a postprocessing task started without its probabilities task")
    times, audits, isolated = {}, {}, 0
    if workers == 1:
        cache = TuningCache()
        results = [
            _one_fold(experiment, loaded, cache, modules, sid) for sid in experiment.subjects
        ]
    else:
        # Keep each single-threaded worker from starting extra BLAS/OpenMP threads.
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = str(config["synthetic"]["threads"])
        # Fresh interpreters: forking a process that already runs XGBoost or PyTorch threads
        # (for example after other tests in the same session) can deadlock the workers.
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(experiment, loaded, modules),
        ) as pool:
            results = list(pool.map(_worker, experiment.subjects))
    for sid, task_times, task_audits, records in results:
        times[sid], audits[sid] = task_times, task_audits
        isolated += records
    report = gather_results(experiment, modules=modules, synthetic=True)
    checks = {
        "inputs": experiment.inputs,
        "seconds": perf_counter() - start,
        "task_seconds": times,
        "audits": audits,
        "versions": environment_versions(),
        "resume_verified": True,
        "dependency_verified": True,
        "isolated_probability_records": isolated,
        "fixture_coverage": coverage,
        "evaluated_schemes": sorted(report["schemes"]),
        "combination_modules": list(modules),
        "final_selection": report["final_selection"],
    }
    write_json(output_dir / "synthetic_checks.json", checks)
    logger.info("synthetic run finished in %.1f s", checks["seconds"])
    return checks
