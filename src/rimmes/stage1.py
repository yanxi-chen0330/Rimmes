"""Stage 1: XGBoost, XGBoost + multi-scale features and XGBoost + HMM on eight subjects.

The eight subjects are those of the base classifier selection
(``splits/eight_subjects.json``). Each subject is held out once (outer
leave-one-subject-out). The hyperparameters of XGBoost are chosen inside the
seven training subjects by leave-one-subject-out cross-validation (each
training subject is the validation subject once and the other six train),
with the grid, scores and tie-breaks of :func:`rimmes.models.select_parameters`.
The HMM of XGBoost + HMM is estimated from the labels of the seven training
subjects and filters the probabilities of the same XGBoost model.

``fold --scheme xgboost`` writes the outputs of XGBoost and XGBoost + HMM,
``fold --scheme multiscale`` those of XGBoost + multi-scale features; both end
with the truncated-replay audit of the held-out subject. ``aggregate`` scores
all folds and compares each scheme with XGBoost.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from . import __version__
from .audit import audit_subject
from .config import Config, Paths
from .data import Samples, read_samples, verify_manifest, window_grid
from .features import build_features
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
from .models import (
    BaseModel,
    Design,
    Prediction,
    SchemeModel,
    SubjectData,
    TuningCache,
    apply_postprocessor,
    fit_base_model,
)
from .postprocessing import fit_hmm, normalize
from .reports import SCHEME_NAMES, compare, display, evaluate_scheme, table
from .splits import leave_one_out_folds
from .stage2 import assert_isolation, config_digest
from .statistics import bootstrap_draws

logger = logging.getLogger(__name__)

SCHEMES = ("xgboost", "multiscale")
"""Base models trained by ``fold``; the ``xgboost`` fold also yields ``hmm``."""

OUTPUTS = {"xgboost": ("xgboost", "hmm"), "multiscale": ("multiscale",)}
"""Schemes written by each fold."""

DESIGNS = {"xgboost": Design(), "multiscale": Design(("multiscale",))}
"""Feature design of each base model."""

VIEWS = ("base", "multiscale")
"""Feature views computed for every subject."""


@dataclass(frozen=True)
class NormalizedXGBoost:
    """XGBoost whose class probabilities are rescaled to sum to 1 (float64).

    In stage 1 every scheme works on these rescaled probabilities.

    Attributes
    ----------
    model : BaseModel
        The trained XGBoost model.
    """

    model: BaseModel

    @property
    def classes(self) -> int:
        """Number of classes."""
        return self.model.classes

    def predict(self, subject: SubjectData, *, rows: Any = None) -> tuple[Any, None]:
        """Return the rescaled class probabilities (all windows, or ``rows``); no group outputs."""
        probability, _ = self.model.predict(subject, rows=rows)
        return normalize(probability), None


@dataclass(frozen=True)
class Stage1:
    """Inputs and output location of stage 1.

    Attributes
    ----------
    config : dict
        Method configuration.
    paths : Paths
        Data and output locations.
    subjects : tuple of str
        The eight subjects (verified against the data manifest).
    inputs : dict of str to str
        SHA-256 of the configuration, the subject list and the data manifest.
    """

    config: Config
    paths: Paths
    subjects: tuple[str, ...]
    inputs: dict[str, str]

    @classmethod
    def open(cls, config: Config, paths: Paths) -> Stage1:
        """Load and check the inputs.

        Parameters
        ----------
        config : dict
            Method configuration.
        paths : Paths
            Data and output locations.

        Returns
        -------
        Stage1
            The stage.

        Raises
        ------
        ValueError
            If the subject list does not match the configuration.
        """
        listing = paths.splits_dir / "eight_subjects.json"
        subjects = tuple(sorted(read_json(listing)["subjects"]))
        if len(subjects) != config["split"]["eight_count"]:
            raise ValueError(f"{listing} does not list {config['split']['eight_count']} subjects")
        manifest = paths.splits_dir / "development.sha256"
        verify_manifest(paths.harth_dir, manifest, subjects, subset=True)
        inputs = {
            "config_sha256": config_digest(config),
            "subjects_sha256": sha256_file(listing),
            "manifest_sha256": sha256_file(manifest),
        }
        return cls(config, paths, subjects, inputs)

    @property
    def root(self) -> Path:
        """Output directory (``<output_dir>/stage1``)."""
        return self.paths.output_dir / "stage1"

    def header(self, scheme: str, holdout: str) -> dict[str, Any]:
        """Return the artifact header of a fold.

        Parameters
        ----------
        scheme : str
            One of :data:`SCHEMES`.
        holdout : str
            Held-out subject.

        Returns
        -------
        dict
            Header with the schema, package version, input digests, scheme and
            held-out subject.
        """
        return {
            "schema": 1,
            "rimmes_version": __version__,
            "inputs": dict(self.inputs),
            "task": f"stage1_{scheme}",
            "holdout": holdout,
        }

    def fold_path(self, scheme: str, holdout: str) -> Path:
        """Return the artifact file of a fold."""
        return self.root / "folds" / scheme / f"{holdout}.pkl"

    def read(self, sid: str, *, signals: bool = True) -> tuple[Samples, SubjectData]:
        """Read a subject and compute its output grid and feature views.

        Parameters
        ----------
        sid : str
            Subject.
        signals : bool, optional
            Read the sensor columns and compute the features. Default True.

        Returns
        -------
        samples : Samples
            Sampling points.
        subject : SubjectData
            Output grid and features.
        """
        samples = read_samples(
            self.paths.harth_dir, sid, self.subjects, self.config, signals=signals
        )
        windows = window_grid(samples, self.config)
        features = build_features(samples, windows, self.config, VIEWS) if signals else {}
        return samples, SubjectData(windows, features)

    def fold(self, scheme: str, holdout: str) -> dict[str, Any]:
        """Train one base model for one outer fold and predict the held-out subject.

        Parameters
        ----------
        scheme : str
            One of :data:`SCHEMES`.
        holdout : str
            Held-out subject.

        Returns
        -------
        dict
            The stored artifact: ``result`` (prediction and model of each
            scheme of :data:`OUTPUTS`), ``audit``, ``seconds`` and ``versions``.

        Raises
        ------
        ValueError
            If the scheme or the held-out subject is unknown.
        """
        if scheme not in SCHEMES or holdout not in self.subjects:
            raise ValueError(f"unknown scheme {scheme} or subject {holdout}")
        path, header = self.fold_path(scheme, holdout), self.header(scheme, holdout)
        if path.exists():
            logger.info("stage 1 %s %s: reusing the stored fold", scheme, holdout)
            return load_artifact(path, header)
        start = perf_counter()
        loaded = {sid: self.read(sid) for sid in self.subjects}
        data = {sid: subject for sid, (_, subject) in loaded.items()}
        training = tuple(sid for sid in self.subjects if sid != holdout)
        folds = leave_one_out_folds(self.subjects)
        model = NormalizedXGBoost(
            fit_base_model(data, folds, training, self.config, DESIGNS[scheme], TuningCache())
        )
        assert_isolation(holdout, training, training)
        probability, _ = model.predict(data[holdout])
        models = {scheme: SchemeModel(model)}
        if scheme == "xgboost":
            windows = {sid: data[sid].windows for sid in training}
            hmm = fit_hmm(windows, training, model.classes, self.config["hmm"]["pseudocount"])
            models["hmm"] = SchemeModel(model, "hmm", hmm=hmm)
        result = {
            name: (
                apply_postprocessor(scheme_model, data[holdout], probability, None),
                scheme_model,
            )
            for name, scheme_model in models.items()
        }
        audit = audit_subject(loaded[holdout][0], data[holdout], result, self.config)
        artifact = {
            "result": result,
            "audit": audit,
            "seconds": perf_counter() - start,
            "versions": environment_versions(),
        }
        save_artifact(path, header, artifact)
        logger.info("stage 1 %s %s: finished in %.0f s", scheme, holdout, artifact["seconds"])
        return artifact

    def load(self) -> dict[str, dict[str, Prediction]]:
        """Load the held-out predictions of every scheme and subject."""
        predictions: dict[str, dict[str, Prediction]] = {}
        for scheme in SCHEMES:
            for sid in self.subjects:
                artifact = load_artifact(self.fold_path(scheme, sid), self.header(scheme, sid))
                if (
                    set(artifact["result"]) != set(OUTPUTS[scheme])
                    or artifact["audit"]["checked"] <= 0
                ):
                    raise ValueError(f"stage 1 {scheme} {sid}: incomplete fold")
                for name, (prediction, _) in artifact["result"].items():
                    predictions.setdefault(name, {})[sid] = prediction
        return predictions

    def aggregate(self) -> dict[str, Any]:
        """Score all folds and compare each scheme with XGBoost.

        Returns
        -------
        dict
            ``subjects``, ``schemes`` (see :func:`rimmes.reports.evaluate_scheme`),
            ``comparisons`` (``<scheme>_vs_xgboost``), ``bootstrap`` and ``inputs``.
        """
        predictions = self.load()
        windows = {sid: self.read(sid, signals=False)[1].windows for sid in self.subjects}
        subjects = list(self.subjects)
        settings = self.config["metrics"]
        draws, multiplicity = bootstrap_draws(
            len(subjects), settings["bootstrap_draws"], settings["bootstrap_seed"]
        )
        schemes, detection = {}, {}
        for name in ("xgboost", "multiscale", "hmm"):
            schemes[name], detection[name] = evaluate_scheme(
                predictions[name], windows, subjects, multiplicity, self.config
            )
        comparisons = {
            f"{name}_vs_xgboost": compare(
                schemes[name],
                schemes["xgboost"],
                list(schemes[name]["subject_mean"]),
                draws,
                (detection[name], detection["xgboost"]),
                self.config,
            )
            for name in ("multiscale", "hmm")
        }
        report = {
            "subjects": subjects,
            "schemes": schemes,
            "comparisons": comparisons,
            "bootstrap": {
                "seed": settings["bootstrap_seed"],
                "draws": settings["bootstrap_draws"],
                "confidence_level": settings["confidence_level"],
            },
            "inputs": dict(self.inputs),
            "rimmes_version": __version__,
        }
        directory = self.root / "report"
        write_json(directory / "stage1_report.json", normalize_json(report))
        write_text(directory / "stage1_report.md", stage1_markdown(report))
        return report


def stage1_markdown(report: dict[str, Any]) -> str:
    """Render the stage 1 report as Markdown.

    Parameters
    ----------
    report : dict
        Report from :meth:`Stage1.aggregate`.

    Returns
    -------
    str
        Markdown document.
    """
    rows = []
    for name in ("xgboost", "multiscale", "hmm"):
        scheme = report["schemes"][name]
        mean, detection = scheme["subject_mean"], scheme["detection"]
        cells = [SCHEME_NAMES[name], display(mean["macro_f1"]["value"], "macro_f1")]
        if name == "xgboost":
            cells += ["—", "—"]
        else:
            row = report["comparisons"][f"{name}_vs_xgboost"]["macro_f1"]
            interval = " to ".join(display(v, "macro_f1", delta=True) for v in row["ci95"])
            cells += [
                f"{display(row['delta'], 'macro_f1', delta=True)} ({interval})",
                f"{row['improved']} / {row['declined']}",
            ]
        cells += [
            display(
                mean["spurious_transitions_per_hour"]["value"], "spurious_transitions_per_hour"
            ),
            display(detection["delay_median_seconds"], "detection_delay_median_seconds"),
            display(detection["missed_detection_rate"], "missed_detection_rate"),
        ]
        rows.append(cells)
    lines = [
        f"# Stage 1 ({len(report['subjects'])} subjects)",
        "",
        "Differences are scheme minus XGBoost, with the 95% confidence interval of the "
        "subject-level bootstrap in parentheses.",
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
            rows,
        ),
        "",
    ]
    return "\n".join(lines)
