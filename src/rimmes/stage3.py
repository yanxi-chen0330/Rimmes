"""Final test on the held-out HARTH subjects.

The scheme chosen on the development subjects is ``combination`` (XGBoost +
multi-scale features + HMM): the multi-scale features (``multiscale``) with HMM
forward filtering (``hmm``). It is evaluated together with its components on
the testing subjects, which were not used for any development decision:

* ``xgboost`` (XGBoost): the base model on the 80 features of the 2 s window;
* ``multiscale`` (XGBoost + multi-scale features): the base model on the
  multi-scale features;
* ``hmm`` (XGBoost + HMM): XGBoost followed by HMM forward filtering;
* ``combination`` (XGBoost + multi-scale features + HMM): ``multiscale``
  followed by HMM forward filtering.

The outcome of stage 2 is recorded in ``records/stage2_selection.json``.
Every step first checks that it is the choice implemented here and, if stage 2
was run, that ``<output_dir>/stage2/development_report.json`` agrees with it.

All models are trained once on the development subjects (hyperparameters
tuned by the registered five folds of the development set) and not changed afterwards.
The same final models are used for the external validation
(:mod:`rimmes.stage4`).

The test runs in three steps, each writing to its own directory under the
output directory (``stage3/``) together with a ``SHA256SUMS`` file:

1. ``train``: fit and store the final models (development data only);
2. ``predict``: predict every testing subject and audit the outputs with the
   truncated replay;
3. ``report``: score the predictions and write the report.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from . import __version__
from .audit import audit_subject
from .config import STAGE2_SELECTION, Config, Paths
from .data import Samples, Windows, read_samples, verify_manifest, window_grid
from .features import BASE_FEATURE_NAMES, build_features
from .io import (
    environment_versions,
    load_artifact,
    normalize_json,
    read_json,
    save_artifact,
    sha256_file,
    write_json,
    write_text,
)
from .metrics import detection_events
from .models import (
    BaseModel,
    Design,
    Prediction,
    SchemeModel,
    SubjectData,
    TuningCache,
    apply_postprocessor,
    fit_base_model,
    parameter_grid,
)
from .postprocessing import HMM, fit_hmm
from .reports import FINAL_SCHEMES, summarize_test, test_markdown
from .splits import validation_folds
from .stage2 import assert_isolation, config_digest

logger = logging.getLogger(__name__)

XGBOOST_DESIGN = Design()
MULTISCALE_DESIGN = Design(("multiscale",))
AUDIT_REASONS = ("random", "chain_start", "physical_start", "short_history", "excluded_neighbors")
REPORT_FILES = ("final_report.json", "final_report.md")


@dataclass(frozen=True)
class FinalModels:
    """The final models of the final test.

    Attributes
    ----------
    training_subjects : tuple of str
        Development subjects used for training and tuning.
    validation_folds : tuple of tuple of str
        Folds used to tune the hyperparameters.
    xgboost : BaseModel
        XGBoost on the 80 base features.
    multiscale : BaseModel
        XGBoost on the multi-scale features.
    hmm : HMM
        HMM parameters shared by XGBoost + HMM and the combination
        (estimated from the development labels).
    """

    training_subjects: tuple[str, ...]
    validation_folds: tuple[tuple[str, ...], ...]
    xgboost: BaseModel
    multiscale: BaseModel
    hmm: HMM


def read_subject(
    data_dir: Path, sid: str, allowed: Iterable[str], config: Config
) -> tuple[Samples, SubjectData]:
    """Read a subject and compute the base and multi-scale features.

    Parameters
    ----------
    data_dir : pathlib.Path
        Directory with the CSV files.
    sid : str
        Subject.
    allowed : iterable of str
        Subjects the calling step may open.
    config : dict
        Method configuration.

    Returns
    -------
    samples : Samples
        Sampling points of the subject.
    subject : SubjectData
        Output grid with the ``base`` and ``multiscale`` feature views.
    """
    samples = read_samples(data_dir, sid, tuple(allowed), config)
    windows = window_grid(samples, config)
    return samples, SubjectData(
        windows, build_features(samples, windows, config, ("base", "multiscale"))
    )


def train_final(
    data: Mapping[str, SubjectData], folds: Mapping[str, Any], config: Config
) -> FinalModels:
    """Train the final models on all development subjects.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects with the ``base`` and ``multiscale`` feature views.
    folds : mapping
        Folds of the full development set (``final_folds.json``).
    config : dict
        Method configuration.

    Returns
    -------
    FinalModels
        Validated models.
    """
    subjects = tuple(sorted(data))
    partitions = validation_folds(folds, subjects)
    if any(data[sid].windows.subject != sid for sid in subjects):
        raise ValueError("a training record belongs to another subject")
    # Each design gets its own cache, so that each checks the tree-prefix shortcut itself.
    xgboost = fit_base_model(data, folds, subjects, config, XGBOOST_DESIGN, TuningCache())
    multiscale = fit_base_model(data, folds, subjects, config, MULTISCALE_DESIGN, TuningCache())
    windows = {sid: subject.windows for sid, subject in data.items()}
    hmm = fit_hmm(windows, subjects, xgboost.classes, config["hmm"]["pseudocount"])
    models = FinalModels(subjects, partitions, xgboost, multiscale, hmm)
    validate_models(models, subjects, folds, config)
    return models


def validate_models(
    models: FinalModels, subjects: Iterable[str], folds: Mapping[str, Any], config: Config
) -> None:
    """Check the final models against their training record and the configuration.

    Parameters
    ----------
    models : FinalModels
        Final models.
    subjects : iterable of str
        Development subjects.
    folds : mapping
        Folds of the full development set.
    config : dict
        Method configuration.

    Raises
    ------
    ValueError
        If the training subjects, folds, model structure, selected
        hyperparameters, feature widths or HMM parameters are inconsistent.
    """
    subjects = tuple(sorted(subjects))
    if (
        not isinstance(models, FinalModels)
        or models.training_subjects != subjects
        or models.validation_folds != validation_folds(folds, subjects)
    ):
        raise ValueError("the models do not match the training subjects or folds")
    classes = len(config["data"]["classes"])
    points = parameter_grid(config)
    threads = config["xgboost"]["fixed"]["nthread"]
    tails = len(config["features"]["multiscale_seconds"])
    base_features = len(BASE_FEATURE_NAMES)
    for name, model, design, width in (
        ("xgboost", models.xgboost, XGBOOST_DESIGN, base_features),
        ("multiscale", models.multiscale, MULTISCALE_DESIGN, tails * (base_features + 1)),
    ):
        if (
            not isinstance(model, BaseModel)
            or model.design != design
            or model.classes != classes
            or model.groups
            or model.alpha is not None
            or model.threads != threads
            or len(model.boosters) != 1
            or len(model.selections) != 1
        ):
            raise ValueError(f"the {name} model has an unexpected structure")
        selection = model.selections[0]
        booster = model.boosters[0]
        if (
            selection.parameters not in points
            or len(selection.grid_scores) != len(points)
            or selection.score != selection.grid_scores[points.index(selection.parameters)]
            or booster.num_boosted_rounds() != selection.parameters["n_estimators"]
            or booster.num_features() != width
        ):
            raise ValueError(f"the {name} model does not match its hyperparameter selection")
    if not isinstance(models.hmm, HMM):
        raise ValueError("the HMM parameters are missing")
    prior, transition = models.hmm.prior, models.hmm.transition
    if (
        prior.shape != (classes,)
        or transition.shape != (classes, classes)
        or not np.isfinite(prior).all()
        or not np.isfinite(transition).all()
        or np.any(prior <= 0)
        or np.any(transition <= 0)
        or not np.isclose(prior.sum(), 1, rtol=1e-12, atol=1e-12)
        or not np.allclose(transition.sum(axis=1), 1, rtol=1e-12, atol=1e-12)
    ):
        raise ValueError("the HMM prior or transition matrix is invalid")


def detection_geometry(windows: Windows, config: Config) -> list[dict[str, Any]]:
    """Return the true activity changes of a subject without delays (label-only).

    Parameters
    ----------
    windows : Windows
        Output grid.
    config : dict
        Method configuration.

    Returns
    -------
    list of dict
        The changes of :func:`rimmes.metrics.detection_events` without
        ``delay_ns``.
    """
    events = detection_events(windows, windows.labels, config)
    for event in events:
        del event["delay_ns"]
    return events


def scheme_models(models: FinalModels) -> dict[str, SchemeModel]:
    """Return the four test schemes built from the final models.

    Parameters
    ----------
    models : FinalModels
        Final models.

    Returns
    -------
    dict of str to SchemeModel
        ``xgboost``, ``multiscale``, ``hmm`` and ``combination``.
    """
    return {
        "xgboost": SchemeModel(models.xgboost),
        "multiscale": SchemeModel(models.multiscale),
        "hmm": SchemeModel(models.xgboost, "hmm", hmm=models.hmm),
        "combination": SchemeModel(models.multiscale, "hmm", hmm=models.hmm),
    }


def predict_subject(
    models: FinalModels,
    samples: Samples,
    subject: SubjectData,
    config: Config,
    *,
    audit: bool = True,
) -> dict[str, Any]:
    """Predict one testing subject with the four schemes and audit the outputs.

    Parameters
    ----------
    models : FinalModels
        Final models.
    samples : Samples
        Recording of the subject.
    subject : SubjectData
        Output grid and the ``base`` and ``multiscale`` features.
    config : dict
        Method configuration.
    audit : bool, optional
        Run the truncated-replay audit. Default True.

    Returns
    -------
    dict
        ``windows``, ``predictions`` (by scheme), ``events`` (detection events
        without delays) and ``audit``.

    Raises
    ------
    ValueError
        If the grid belongs to another subject or the subject was used for
        training.
    """
    windows = subject.windows
    if windows.subject != samples.subject:
        raise ValueError("the output grid belongs to another subject")
    assert_isolation(windows.subject, models.training_subjects, models.training_subjects)
    probabilities = {
        "xgboost": models.xgboost.predict(subject),
        "multiscale": models.multiscale.predict(subject),
    }
    # The two HMM schemes filter the probabilities of their base model.
    sources = {
        "xgboost": "xgboost",
        "multiscale": "multiscale",
        "hmm": "xgboost",
        "combination": "multiscale",
    }
    results = {
        name: (apply_postprocessor(model, subject, *probabilities[sources[name]]), model)
        for name, model in scheme_models(models).items()
    }
    value: dict[str, Any] = {
        "windows": windows,
        "predictions": {name: result[0] for name, result in results.items()},
        "events": detection_geometry(windows, config),
    }
    if audit:
        if len(windows.end_ns):
            value["audit"] = audit_subject(samples, subject, results, config)
        else:
            # Without outputs there is no output time to replay.
            value["audit"] = {
                "checked": 0,
                "required_positions": dict.fromkeys(AUDIT_REASONS, 0),
                "schemes": sorted(FINAL_SCHEMES),
            }
    return value


def validate_prediction(sid: str, value: Mapping[str, Any], config: Config) -> None:
    """Check a stored test prediction.

    Parameters
    ----------
    sid : str
        Subject.
    value : mapping
        Stored prediction.
    config : dict
        Method configuration.

    Raises
    ------
    ValueError
        If the grid, the schemes, the audit or the detection events are
        inconsistent.
    """
    windows, audit = value["windows"], value["audit"]
    if (
        windows.subject != sid
        or set(value["predictions"]) != set(FINAL_SCHEMES)
        or set(audit["schemes"]) != set(FINAL_SCHEMES)
        or (len(windows.labels) > 0 and audit["checked"] <= 0)
        or value["events"] != detection_geometry(windows, config)
    ):
        raise ValueError(f"{sid}: incomplete prediction, audit or event record")


# --------------------------------------------------------------------------- report


IMPLEMENTED_SELECTION = ("combination", ("hmm", "multiscale"))
"""Final scheme and combination methods that :func:`train_final` implements."""


def _names(value: Any) -> bool:
    """Return whether a value is a non-empty list of distinct strings."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) for item in value)
        and len(set(value)) == len(value)
    )


def check_stage2_selection(
    record: bytes, source: str, stage2_dir: Path, config: Config
) -> dict[str, Any]:
    """Check the record of the stage-2 outcome and that stage 3 implements it.

    Parameters
    ----------
    record : bytes
        Content of the record (``records/stage2_selection.json``); the same
        bytes are digested into the headers of the stage-3 outputs.
    source : str
        Name of the record in error messages.
    stage2_dir : pathlib.Path
        Output directory of stage 2; its ``development_report.json`` is
        compared with the record if it exists.
    config : dict
        Method configuration; the stage-2 candidates are ``xgboost``, the
        schemes of ``selection.main_schemes`` and ``combination``.

    Returns
    -------
    dict
        The record.

    Raises
    ------
    ValueError
        If the record is malformed (``schema`` other than the integer 1; the
        combination methods, eligible or tied schemes not each a non-empty
        list of distinct names; a scheme that is not a stage-2 candidate or a
        combination method outside ``selection.main_schemes``; tied schemes
        outside the eligible ones; the chosen scheme not tied; combination
        not eligible), chose another scheme or other methods, or the
        development report disagrees with it.
    """
    main = list(config["selection"]["main_schemes"])
    candidates = {"xgboost", *main, "combination"}
    content = json.loads(record.decode("utf-8"))
    selection = content.get("final_selection") if isinstance(content, dict) else None
    if not isinstance(selection, dict):
        raise ValueError(f"{source} is not a valid record of the stage-2 outcome")
    methods = content.get("combination_methods")
    eligible, tied = selection.get("eligible"), selection.get("tied")
    schema = content.get("schema")
    if (
        type(schema) is not int  # JSON true and 1.0 also equal 1
        or schema != 1
        or not all(_names(value) for value in (methods, eligible, tied))
        or not set(eligible) <= candidates
        or not set(methods) <= set(main)
        or not set(tied) <= set(eligible)
        or selection.get("scheme") not in tied
        or "combination" not in eligible
    ):
        raise ValueError(f"{source} is not a valid record of the stage-2 outcome")
    chosen = (selection["scheme"], tuple(sorted(methods)))
    if chosen != IMPLEMENTED_SELECTION:
        raise ValueError(f"{source} records {chosen}; stage 3 implements {IMPLEMENTED_SELECTION}")
    report_path = Path(stage2_dir) / "development_report.json"
    if report_path.exists():
        report = read_json(report_path)
        keys = ("scheme", "eligible", "tied")
        found = {key: (report.get("final_selection") or {}).get(key) for key in keys}
        expected = {key: selection[key] for key in keys}
        if found != expected or report.get("combination_modules") != methods:
            raise ValueError(f"{report_path} disagrees with {source}")
        logger.info("stage 2 outcome: %s agrees with %s", report_path, source)
    return content


def write_report(report: Mapping[str, Any], output_dir: Path, title: str, stem: str) -> None:
    """Write a test report as JSON and Markdown.

    Parameters
    ----------
    report : mapping
        Report from :func:`rimmes.reports.summarize_test`.
    output_dir : pathlib.Path
        Output directory.
    title : str
        First heading of the Markdown document.
    stem : str
        File name stem (``<stem>.json`` and ``<stem>.md``).
    """
    write_json(Path(output_dir) / f"{stem}.json", normalize_json(report))
    write_text(Path(output_dir) / f"{stem}.md", test_markdown(report, title))


# --------------------------------------------------------------------------- steps


def write_checksums(directory: Path) -> None:
    """Write ``SHA256SUMS`` for every other file of a directory tree.

    Parameters
    ----------
    directory : pathlib.Path
        Directory to describe.
    """
    directory = Path(directory)
    files = sorted(
        path for path in directory.rglob("*") if path.is_file() and path.name != "SHA256SUMS"
    )
    lines = [f"{sha256_file(path)}  {path.relative_to(directory).as_posix()}\n" for path in files]
    write_text(directory / "SHA256SUMS", "".join(lines))


@dataclass(frozen=True)
class FinalTest:
    """Inputs and output location of the final test."""

    config: Config
    paths: Paths
    split: dict[str, Any]
    final_folds: dict[str, Any]
    stage2_selection: bytes

    @classmethod
    def open(cls, config: Config, paths: Paths) -> FinalTest:
        """Load the split, the folds of the full development set and the stage-2 outcome.

        The record of the stage-2 outcome is read once and checked with
        :func:`check_stage2_selection` (also against
        ``<output_dir>/stage2/development_report.json`` if it exists) before any
        step, so stored models are never reused under another outcome.

        Parameters
        ----------
        config : dict
            Method configuration.
        paths : Paths
            Machine-specific locations.

        Returns
        -------
        FinalTest
            The final test.

        Raises
        ------
        ValueError
            If the split or the folds do not match the configuration, or the
            stage-2 outcome does not match stage 3.
        """
        selection = STAGE2_SELECTION.read_bytes()
        check_stage2_selection(
            selection, str(STAGE2_SELECTION), paths.output_dir / "stage2", config
        )
        split = read_json(paths.splits_dir / "split.json")
        final_folds = read_json(paths.splits_dir / "final_folds.json")
        development, test = split["development"], split["test"]
        rules = config["split"]
        if (len(development), len(test), len(set(development + test))) != (
            rules["dev_count"],
            rules["test_count"],
            rules["dev_count"] + rules["test_count"],
        ):
            raise ValueError("the split does not match the configured group sizes")
        if final_folds["fold_count"] != rules["fold_count"]:
            raise ValueError("the final folds have another number of folds than configured")
        validation_folds(final_folds, development)
        return cls(config, paths, split, final_folds, selection)

    @property
    def root(self) -> Path:
        """Output directory of the final test."""
        return self.paths.output_dir / "stage3"

    @property
    def test_subjects(self) -> tuple[str, ...]:
        """Held-out testing subjects."""
        return tuple(sorted(self.split["test"]))

    def inputs(self) -> dict[str, str]:
        """Digests of the configuration, the split files and the stage-2 record."""
        splits = self.paths.splits_dir
        return {
            "config_sha256": config_digest(self.config),
            "split_sha256": sha256_file(splits / "split.json"),
            "final_folds_sha256": sha256_file(splits / "final_folds.json"),
            "development_manifest_sha256": sha256_file(splits / "development.sha256"),
            "test_manifest_sha256": sha256_file(splits / "test.sha256"),
            "stage2_selection_sha256": hashlib.sha256(self.stage2_selection).hexdigest(),
        }

    def header(self, task: str, dependencies: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Return the artifact header of a step.

        Parameters
        ----------
        task : str
            Step name.
        dependencies : mapping, optional
            Digests of the files the step depends on.

        Returns
        -------
        dict
            Header with the schema, package version, input digests, step and
            dependencies.
        """
        return {
            "schema": 1,
            "rimmes_version": __version__,
            "inputs": self.inputs(),
            "task": task,
            "dependencies": dict(dependencies or {}),
        }

    def models_path(self) -> Path:
        """Return the file of the final models."""
        return self.root / "models" / "models.pkl"

    def load_models(self) -> FinalModels:
        """Load and validate the final models."""
        stored = load_artifact(self.models_path(), self.header("train"))
        models = stored["models"]
        validate_models(models, self.split["development"], self.final_folds, self.config)
        return models

    def train(self) -> FinalModels:
        """Step 1: train and store the final models (development data only)."""
        development = tuple(sorted(self.split["development"]))
        if self.models_path().exists():
            logger.info("reusing the stored final models")
            return self.load_models()
        data_dir = self.paths.harth_dir
        verify_manifest(data_dir, self.paths.splits_dir / "development.sha256", development)
        start = perf_counter()
        data = {
            sid: read_subject(data_dir, sid, development, self.config)[1] for sid in development
        }
        models = train_final(data, self.final_folds, self.config)
        save_artifact(
            self.models_path(),
            self.header("train"),
            {
                "models": models,
                "versions": environment_versions(),
                "seconds": perf_counter() - start,
            },
        )
        write_checksums(self.models_path().parent)
        return models

    def prediction_path(self, sid: str) -> Path:
        """Return the prediction file of a testing subject.

        Parameters
        ----------
        sid : str
            Testing subject.

        Returns
        -------
        pathlib.Path
            ``<output_dir>/stage3/predictions/<sid>.pkl``.
        """
        return self.root / "predictions" / f"{sid}.pkl"

    def prediction_header(self) -> dict[str, Any]:
        """Header of the stored predictions (depends on the stored models)."""
        return self.header("predict", {"models_sha256": sha256_file(self.models_path())})

    def predict(self) -> None:
        """Step 2: predict and audit every testing subject."""
        models = self.load_models()
        header = self.prediction_header()
        missing = [sid for sid in self.test_subjects if not self.prediction_path(sid).exists()]
        if not missing:
            logger.info("all test predictions exist")
            return
        data_dir = self.paths.harth_dir
        verify_manifest(data_dir, self.paths.splits_dir / "test.sha256", self.test_subjects)
        for sid in missing:
            samples, subject = read_subject(data_dir, sid, self.test_subjects, self.config)
            value = predict_subject(models, samples, subject, self.config)
            validate_prediction(sid, value, self.config)
            save_artifact(self.prediction_path(sid), header, value)
            logger.info("predicted %s", sid)
        write_checksums(self.root / "predictions")

    def load_predictions(self) -> tuple[dict[str, dict[str, Prediction]], dict[str, Windows]]:
        """Load and validate the stored predictions of all testing subjects."""
        header = self.prediction_header()
        windows: dict[str, Windows] = {}
        predictions: dict[str, dict[str, Prediction]] = {name: {} for name in FINAL_SCHEMES}
        for sid in self.test_subjects:
            value = load_artifact(self.prediction_path(sid), header)
            validate_prediction(sid, value, self.config)
            windows[sid] = value["windows"]
            for scheme, prediction in value["predictions"].items():
                predictions[scheme][sid] = prediction
        return predictions, windows

    def report(self) -> dict[str, Any]:
        """Step 3: score the predictions and write the report."""
        predictions, windows = self.load_predictions()
        metadata = {
            "inputs": self.inputs(),
            "rimmes_version": __version__,
            "models_sha256": sha256_file(self.models_path()),
            "predictions_sha256": {
                sid: sha256_file(self.prediction_path(sid)) for sid in self.test_subjects
            },
        }
        report = summarize_test(predictions, windows, self.config, metadata=metadata)
        directory = self.root / "report"
        title = f"HARTH final test ({len(report['subjects'])} testing subjects)"
        write_report(report, directory, title, "final_report")
        write_checksums(directory)
        return report
