"""Classifier comparisons: the base classifier selection and the sensitivity analysis.

Both compare seven classifiers with the same code; a comparison file (see
``configs/classifier_selection.yaml`` and ``configs/sensitivity_analysis.yaml``)
chooses the subjects, the inner cross-validation and the prediction mode:

* base classifier selection: the eight subjects of ``splits/eight_subjects.json``;
  hyperparameters are chosen inside the seven training subjects of each outer
  fold by leave-one-subject-out cross-validation;
* sensitivity analysis: the 22 development subjects; hyperparameters are chosen
  inside the 21 training subjects with the registered five folds
  (``splits/folds.json``), as in stage 2.

Each subject is held out once (outer leave-one-subject-out). For every grid
point, the macro-F1 of each validation subject is computed exactly (over the
classes the subject has) from the direct outputs; deep classifiers average
over their seeds within a subject. The grid point with the highest mean over
validation subjects is chosen; ties go to the simpler point
(:func:`rimmes.classifiers.complexity`, the number of trainable parameters of a
deep classifier, then grid order). The chosen point is refitted on all
training subjects (a deep classifier trains each seed for the median of its
best epochs over the inner folds) and predicts the held-out subject.

``aggregate`` scores every held-out subject (per-subject macro-F1 and F1 of
each class; deep classifiers average over seeds within a subject), ranks the
classifiers by the mean per-subject macro-F1 and compares each classifier with
XGBoost subject by subject. The comparison file also sets how the mean over
subjects is summed (``report.subject_mean``, see :func:`subject_mean`).
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from . import __version__
from .audit import audit_rows
from .classifiers import (
    CLASSICAL,
    FOREST,
    Classical,
    complexity,
    fit_classical,
    forest_prefixes,
    grid,
)
from .config import Config, Paths
from .data import CLASS_NAMES, Samples, read_samples, truncate_samples, verify_manifest, window_grid
from .deep import DEEP_CLASSIFIERS, Deep, fit_deep, interpolate, normalize, parameter_count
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
from .metrics import evaluate_subject
from .models import Design, SubjectData, TuningCache, exact_macro_f1, fit_base_model, mean_score
from .reports import display, table
from .splits import leave_one_out_folds, validation_folds
from .stage2 import assert_isolation, config_digest
from .statistics import bootstrap_draws, percentile_interval

logger = logging.getLogger(__name__)

XGBOOST = "xgboost"
CLASSIFIERS = ("logistic_regression", "rbf_svm", "random_forest", XGBOOST, "cnn", "lstm", "gru")
"""Names of the seven classifiers."""

NAMES = dict(
    zip(
        CLASSIFIERS,
        ("Logistic regression", "RBF-SVM", "Random forest", "XGBoost", "1D-CNN", "LSTM", "GRU"),
        strict=True,
    )
)
"""Names of the classifiers in the reports."""


def exact_confusion_macro_f1(matrix: np.ndarray) -> Fraction:
    """Return the macro-F1 of a confusion matrix as an exact fraction.

    Parameters
    ----------
    matrix : numpy.ndarray of int, shape (c, c)
        Counts indexed by true then predicted label.

    Returns
    -------
    fractions.Fraction
        Mean F1 over the classes that occur in the true labels.
    """
    support = matrix.sum(axis=1)
    if not support.any():
        raise ValueError("no scored window")
    denominator = support + matrix.sum(axis=0)
    scores = [Fraction(2 * int(matrix[c, c]), int(denominator[c])) for c in np.flatnonzero(support)]
    return sum(scores, Fraction()) / len(scores)


def resampled_means(values: np.ndarray, multiplicity: np.ndarray) -> np.ndarray:
    """Mean of the defined per-subject values in the sample and in every bootstrap draw.

    Parameters
    ----------
    values : numpy.ndarray of float, shape (s,)
        One value per subject; NaN where undefined.
    multiplicity : numpy.ndarray of int, shape (d, s)
        Occurrences of each subject in each bootstrap draw.

    Returns
    -------
    numpy.ndarray of float, shape (d + 1,)
        The sample mean (first element) and the mean of each draw, each a sum
        weighted by the occurrences divided by the number of defined values
        (NaN if there is none).
    """
    weights = np.vstack([np.ones((1, len(values)), dtype=np.int64), multiplicity])
    valid = ~np.isnan(values)
    totals = weights @ np.where(np.isfinite(values), values, 0)
    counts = weights @ valid
    return np.divide(totals, counts, out=np.full(len(counts), np.nan), where=counts != 0)


SUBJECT_MEANS = ("plain", "weighted")
"""Summations of the mean over subjects (``report.subject_mean`` of a comparison file)."""

SETTINGS = (
    "name",
    "title",
    "subjects",
    "inner",
    "inference_batch",
    "audit",
    "xgboost_probability",
    "threads",
    "report",
)
"""Required keys of a comparison file."""

REPORT_SETTINGS = ("subject_mean", "comparisons", "tie_margin", "xgboost_details")
"""Required keys of the ``report`` section of a comparison file."""


def subject_mean(values: np.ndarray, multiplicity: np.ndarray, summation: str) -> float | None:
    """Mean of the defined per-subject values.

    The two summations give the same mean up to rounding in the last bit:
    ``plain`` is :func:`numpy.mean` of the defined values (base classifier
    selection); ``weighted`` is the first element of :func:`resampled_means`,
    the sum weighted by occurrences that is also used for the bootstrap draws
    (sensitivity analysis).

    Parameters
    ----------
    values : numpy.ndarray of float, shape (s,)
        One value per subject; NaN where undefined.
    multiplicity : numpy.ndarray of int, shape (d, s)
        Occurrences of each subject in each bootstrap draw.
    summation : str
        One of :data:`SUBJECT_MEANS`.

    Returns
    -------
    float or None
        The mean, or None if no value is defined.

    Raises
    ------
    ValueError
        If the summation is unknown.
    """
    if summation == "plain":
        defined = values[~np.isnan(values)]
        return float(np.mean(defined)) if len(defined) else None
    if summation == "weighted":
        mean = resampled_means(values, multiplicity)[0]
        return None if np.isnan(mean) else float(mean)
    raise ValueError(f"unknown summation of the subject mean {summation}")


def exact_difference(
    candidate: dict[str, Fraction],
    baseline: dict[str, Fraction],
    subjects: tuple[str, ...],
    multiplicity: np.ndarray,
    confidence_level: float,
) -> dict[str, Any]:
    """Compare exact per-subject macro-F1 with the baseline over bootstrap resamples.

    The difference of each subject is computed exactly and then rounded to
    float. The estimate is the mean difference; each bootstrap mean weights
    the subjects by how often they occur in the draw.

    Parameters
    ----------
    candidate, baseline : dict of str to fractions.Fraction
        Per-subject macro-F1.
    subjects : tuple of str
        Subjects in the order used by ``multiplicity``.
    multiplicity : numpy.ndarray of int, shape (d, s)
        Occurrences of each subject in each bootstrap draw.
    confidence_level : float
        Coverage of the percentile interval.

    Returns
    -------
    dict
        ``delta``, ``n_subjects``, ``ci95``, ``difference_by_subject``,
        ``improved``, ``declined`` and ``unchanged``.
    """
    values = np.array([float(candidate[s] - baseline[s]) for s in subjects])
    means = resampled_means(values, multiplicity)
    return {
        "delta": float(means[0]),
        "n_subjects": int((~np.isnan(values)).sum()),
        "ci95": percentile_interval(means[1:], confidence_level),
        "difference_by_subject": dict(zip(subjects, values.tolist(), strict=True)),
        "improved": int(np.count_nonzero(values > 0)),
        "declined": int(np.count_nonzero(values < 0)),
        "unchanged": int(np.count_nonzero(values == 0)),
    }


@dataclass
class Subject:
    """Everything a classifier needs from one subject.

    Attributes
    ----------
    samples : Samples
        Sampling points with signals.
    data : SubjectData
        Output grid and the 80 base features (view ``base``).
    raw : numpy.ndarray of float32, shape (w, 6, points)
        Interpolated signals of the deep classifiers.
    """

    samples: Samples
    data: SubjectData
    raw: np.ndarray

    @property
    def eligible(self) -> np.ndarray:
        """Eligible windows (the only ones used for training and scoring)."""
        return self.data.windows.eligible

    @property
    def labels(self) -> np.ndarray:
        """True labels of the eligible windows."""
        return self.data.windows.labels[self.eligible].astype(np.int64)


def build_subject(samples: Samples, config: Config) -> Subject:
    """Compute the output grid, base features and deep inputs of a subject.

    Parameters
    ----------
    samples : Samples
        Sampling points with signals (possibly cut at an output time).
    config : dict
        Method configuration.

    Returns
    -------
    Subject
        The subject.
    """
    windows = window_grid(samples, config)
    features = build_features(samples, windows, config, ("base",))
    raw = interpolate(samples, windows, config["classifiers"]["points"])
    return Subject(samples, SubjectData(windows, features), raw)


@dataclass(frozen=True)
class Comparison:
    """Inputs and output location of one classifier comparison.

    Attributes
    ----------
    config : dict
        Method configuration.
    settings : dict
        Content of the comparison file.
    paths : Paths
        Data and output locations.
    subjects : tuple of str
        Subjects (verified against the data manifest).
    folds : dict
        Fold registry of the inner cross-validation.
    inputs : dict of str to str
        SHA-256 of the configurations, subject list, folds and data manifest.
    """

    config: Config
    settings: dict[str, Any]
    paths: Paths
    subjects: tuple[str, ...]
    folds: dict[str, Any]
    inputs: dict[str, str]

    @classmethod
    def open(cls, config: Config, comparison: Path, paths: Paths) -> Comparison:
        """Load and check the inputs of a comparison.

        Parameters
        ----------
        config : dict
            Method configuration.
        comparison : pathlib.Path
            Comparison file.
        paths : Paths
            Data and output locations.

        Returns
        -------
        Comparison
            The comparison.

        Raises
        ------
        ValueError
            If the comparison file lacks a setting of :data:`SETTINGS` or
            :data:`REPORT_SETTINGS`, or has an unknown subject set, inner
            scheme, XGBoost output or subject mean.
        """
        settings = yaml.safe_load(Path(comparison).read_text(encoding="utf-8"))
        report = settings.get("report") if isinstance(settings.get("report"), dict) else {}
        missing = [key for key in SETTINGS if key not in settings]
        missing += [f"report.{key}" for key in REPORT_SETTINGS if key not in report]
        if missing:
            raise ValueError(
                f"{comparison} lacks {', '.join(missing)}; see configs/classifier_selection.yaml "
                "(report.subject_mean: plain) and configs/sensitivity_analysis.yaml "
                "(report.subject_mean: weighted)"
            )
        if settings["subjects"] == "eight":
            listing = paths.splits_dir / "eight_subjects.json"
            subjects = tuple(sorted(read_json(listing)["subjects"]))
        elif settings["subjects"] == "development":
            listing = paths.splits_dir / "split.json"
            subjects = tuple(sorted(read_json(listing)["development"]))
        else:
            raise ValueError(f"unknown subject set {settings['subjects']}")
        if settings["xgboost_probability"] not in ("normalized", "native"):
            raise ValueError(f"unknown XGBoost output {settings['xgboost_probability']}")
        if report["subject_mean"] not in SUBJECT_MEANS:
            raise ValueError(
                f"unknown subject mean {report['subject_mean']} (plain: numpy.mean of the "
                "per-subject values; weighted: summed like the bootstrap draws)"
            )
        inputs = {
            "config_sha256": config_digest(config),
            "comparison_sha256": config_digest(settings),
            "subjects_sha256": sha256_file(listing),
        }
        if settings["inner"] == "leave_one_subject_out":
            folds = leave_one_out_folds(subjects)
        elif settings["inner"] == "registered_folds":
            folds = read_json(paths.splits_dir / "folds.json")
            inputs["folds_sha256"] = sha256_file(paths.splits_dir / "folds.json")
        else:
            raise ValueError(f"unknown inner cross-validation {settings['inner']}")
        manifest = paths.splits_dir / "development.sha256"
        verify_manifest(paths.harth_dir, manifest, subjects, subset=settings["subjects"] == "eight")
        inputs["manifest_sha256"] = sha256_file(manifest)
        return cls(config, settings, paths, subjects, folds, inputs)

    @property
    def root(self) -> Path:
        """Output directory (``<output_dir>/<name>``)."""
        return self.paths.output_dir / self.settings["name"]

    def header(self, classifier: str, holdout: str) -> dict[str, Any]:
        """Return the artifact header of a fold."""
        return {
            "schema": 1,
            "rimmes_version": __version__,
            "inputs": dict(self.inputs),
            "task": classifier,
            "holdout": holdout,
        }

    def fold_path(self, classifier: str, holdout: str) -> Path:
        """Return the artifact file of a fold."""
        return self.root / "folds" / classifier / f"{holdout}.pkl"

    def read(self, sid: str) -> Subject:
        """Read a subject and compute its inputs."""
        samples = read_samples(self.paths.harth_dir, sid, self.subjects, self.config)
        return build_subject(samples, self.config)

    def deep_settings(self) -> dict[str, Any]:
        """Training settings of the deep classifiers with this comparison's thread count."""
        return {**self.config["classifiers"]["deep"], "threads": self.settings["threads"]}

    def seeds(self, classifier: str) -> list[int]:
        """Seeds of a classifier (three for a deep classifier, else the fixed seed)."""
        if classifier in DEEP_CLASSIFIERS:
            return list(self.deep_settings()["seeds"])
        return [self.config["classifiers"]["seed"]]

    def fold(self, classifier: str, holdout: str) -> dict[str, Any]:
        """Tune, train and predict one classifier for one outer fold.

        Parameters
        ----------
        classifier : str
            One of :data:`CLASSIFIERS`.
        holdout : str
            Held-out subject.

        Returns
        -------
        dict
            The stored artifact: ``probability`` (seed -> probabilities of the
            held-out subject), ``selected``, ``inner_scores`` (exact mean
            validation macro-F1 per grid point), ``epochs`` (deep), ``audit``,
            ``seconds`` and ``versions``.

        Raises
        ------
        ValueError
            If the classifier or the held-out subject is unknown.
        """
        if classifier not in CLASSIFIERS or holdout not in self.subjects:
            raise ValueError(f"unknown classifier {classifier} or subject {holdout}")
        path, header = self.fold_path(classifier, holdout), self.header(classifier, holdout)
        if path.exists():
            logger.info("%s %s: reusing the stored fold", classifier, holdout)
            return load_artifact(path, header)
        start = perf_counter()
        subjects = {sid: self.read(sid) for sid in self.subjects}
        training = tuple(sid for sid in self.subjects if sid != holdout)
        held = subjects.pop(holdout)
        assert_isolation(holdout, training, training)
        if classifier == XGBOOST:
            models, selected, scores, epochs = self._xgboost(subjects, training)
        else:
            models, selected, scores, epochs = self._tuned(classifier, subjects, training)
        probability = {seed: self._predict(model, held) for seed, model in models.items()}
        audit = self._audit(models, held, probability) if self.settings["audit"] else None
        artifact = {
            "probability": probability,
            "selected": selected,
            "inner_scores": [str(value) for value in scores],
            "epochs": epochs,
            "audit": audit,
            "seconds": perf_counter() - start,
            "versions": environment_versions(),
        }
        save_artifact(path, header, artifact)
        logger.info("%s %s: finished in %.0f s", classifier, holdout, artifact["seconds"])
        return artifact

    def _predict(self, model: Any, subject: Subject) -> np.ndarray:
        chains = subject.data.windows.chains
        if isinstance(model, Deep):
            return model.predict(subject.raw, chains)
        if isinstance(model, Classical):
            return model.predict(subject.data.features["base"], chains)
        probability = model.predict(subject.data)[0]
        if self.settings["xgboost_probability"] == "normalized":
            return normalize(probability)
        return probability

    def _xgboost(
        self, subjects: dict[str, Subject], training: tuple[str, ...]
    ) -> tuple[dict[int, Any], dict[str, Any], list[Fraction], dict]:
        data = {sid: subject.data for sid, subject in subjects.items()}
        model = fit_base_model(data, self.folds, training, self.config, Design(), TuningCache())
        selection = model.selections[0]
        return (
            {self.seeds(XGBOOST)[0]: model},
            dict(selection.parameters),
            list(selection.grid_scores),
            {},
        )

    def _tuned(
        self, classifier: str, subjects: dict[str, Subject], training: tuple[str, ...]
    ) -> tuple[dict[int, Any], dict[str, Any], list[Fraction], dict]:
        axes = self.config["classifiers"]["grids"][classifier]
        points = grid(axes)
        deep = classifier in DEEP_CLASSIFIERS
        seeds = self.seeds(classifier)
        # scores[point][subject][seed] and best epochs[point][seed] over the inner folds
        scores: list[dict[str, dict[int, Fraction]]] = [{} for _ in points]
        epochs: list[dict[int, list[int]]] = [{seed: [] for seed in seeds} for _ in points]
        for validation in validation_folds(self.folds, training):
            fit_ids = tuple(sid for sid in training if sid not in validation)
            assert_isolation(validation[0], fit_ids, fit_ids)
            for index, seed, model, epoch in self._fits(
                classifier, points, subjects, fit_ids, validation
            ):
                if deep:
                    epochs[index][seed].append(epoch)
                for sid in validation:
                    subject = subjects[sid]
                    predicted = self._predict(model, subject)[subject.eligible].argmax(axis=1)
                    score = exact_macro_f1(subject.labels, predicted, 6)
                    scores[index].setdefault(sid, {})[seed] = score
        means = [
            mean_score([mean_score(list(by_seed.values())) for by_seed in row.values()])
            for row in scores
        ]
        settings = self.deep_settings()

        def key(i: int) -> tuple:
            if deep:
                return (-means[i], parameter_count(classifier, points[i], settings), i)
            return (-means[i], complexity(classifier, points[i], axes), i)

        best = min(range(len(points)), key=key)
        selected = points[best]
        final_epochs = (
            {seed: int(statistics.median(epochs[best][seed])) for seed in seeds} if deep else {}
        )
        models = {}
        for seed in seeds:
            models[seed] = self._final(classifier, selected, subjects, training, seed, final_epochs)
        return models, dict(selected), means, {str(k): v for k, v in final_epochs.items()}

    def _arrays(
        self, subjects: dict[str, Subject], ids: tuple[str, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.concatenate(
            [subjects[sid].data.features["base"][subjects[sid].eligible] for sid in ids]
        )
        y = np.concatenate([subjects[sid].labels for sid in ids])
        groups = np.repeat(np.array(ids), [len(subjects[sid].labels) for sid in ids])
        return x, y, groups

    def _fits(
        self,
        classifier: str,
        points: list[dict[str, Any]],
        subjects: dict[str, Subject],
        fit_ids: tuple[str, ...],
        validation: tuple[str, ...],
    ) -> Any:
        threads, batch = self.settings["threads"], self.settings["inference_batch"]
        seed = self.config["classifiers"]["seed"]
        if classifier == FOREST:
            x, y, _ = self._arrays(subjects, fit_ids)
            for index, model in forest_prefixes(points, x, y, self.config, threads, batch):
                yield index, seed, model, None
            return
        if classifier in CLASSICAL:
            x, y, groups = self._arrays(subjects, fit_ids)
            for index, point in enumerate(points):
                model = fit_classical(classifier, point, x, y, groups, self.config, threads, batch)
                yield index, seed, model, None
            return
        settings = self.deep_settings()
        train = [
            (subjects[sid].raw[subjects[sid].eligible], subjects[sid].labels) for sid in fit_ids
        ]
        stopping = {
            sid: (subjects[sid].raw[subjects[sid].eligible], subjects[sid].labels)
            for sid in validation
        }
        for index, point in enumerate(points):
            for deep_seed in settings["seeds"]:
                model, epoch = fit_deep(
                    classifier, point, train, stopping, deep_seed, settings, batch
                )
                yield index, deep_seed, model, epoch

    def _final(
        self,
        classifier: str,
        point: dict[str, Any],
        subjects: dict[str, Subject],
        training: tuple[str, ...],
        seed: int,
        epochs: dict[int, int],
    ) -> Any:
        threads, batch = self.settings["threads"], self.settings["inference_batch"]
        if classifier in CLASSICAL:
            x, y, groups = self._arrays(subjects, training)
            return fit_classical(classifier, point, x, y, groups, self.config, threads, batch)
        train = [
            (subjects[sid].raw[subjects[sid].eligible], subjects[sid].labels) for sid in training
        ]
        settings = self.deep_settings()
        model, _ = fit_deep(classifier, point, train, {}, seed, settings, batch, epochs[seed])
        return model

    def _audit(
        self, models: dict[int, Any], held: Subject, probability: dict[int, np.ndarray]
    ) -> dict[str, Any]:
        """Truncated-replay audit of the held-out subject (zero look-ahead).

        For each audited output time ``t`` (:func:`rimmes.audit.audit_rows`),
        the recording is cut at ``t``, the inputs are recomputed and every
        output of the same physical segment up to ``t`` must equal the output
        from the full recording bit for bit.
        """
        windows = held.data.windows
        rows, reasons = audit_rows(held.data, self.config)
        for row in rows:
            physical = int(windows.physical_segments[row])
            cut = build_subject(
                truncate_samples(held.samples, int(windows.end_ns[row]), physical), self.config
            )
            mask = (windows.physical_segments == physical) & (windows.end_ns <= windows.end_ns[row])
            full_rows = np.flatnonzero(mask)
            if not np.array_equal(cut.data.windows.end_ns, windows.end_ns[full_rows]):
                raise AssertionError(f"{windows.subject} row {row}: the output grid changed")
            for seed, model in models.items():
                partial = self._predict(model, cut)
                if partial.tobytes() != probability[seed][full_rows].tobytes():
                    raise AssertionError(f"{windows.subject} row {row}: an output used later data")
        return {"checked": len(rows), "required_positions": reasons}

    def aggregate(self) -> dict[str, Any]:
        """Score all folds, rank the classifiers and compare them with XGBoost.

        Returns
        -------
        dict
            ``subjects``, ``classifiers`` (per-subject and mean scores),
            ``ranking``, ``comparisons`` (each classifier minus XGBoost),
            ``tied_with_best`` (the other classifiers within ``tie_margin`` of the
            first, if set), ``xgboost_details``
            (if requested), ``bootstrap`` and ``inputs``.
        """
        windows = {}
        for sid in self.subjects:
            samples = read_samples(
                self.paths.harth_dir, sid, self.subjects, self.config, signals=False
            )
            windows[sid] = window_grid(samples, self.config)
        report: dict[str, Any] = {"subjects": list(self.subjects), "classifiers": {}}
        settings = self.config["metrics"]
        _, multiplicity = bootstrap_draws(
            len(self.subjects), settings["bootstrap_draws"], settings["bootstrap_seed"]
        )
        confusion = np.zeros((6, 6), dtype=np.int64)
        spurious = []
        exact: dict[str, dict[str, Fraction]] = {c: {} for c in CLASSIFIERS}
        for classifier in CLASSIFIERS:
            rows = {}
            for sid in self.subjects:
                artifact = load_artifact(
                    self.fold_path(classifier, sid), self.header(classifier, sid)
                )
                results = [
                    evaluate_subject(windows[sid], probability.argmax(axis=1), config=self.config)
                    for probability in artifact["probability"].values()
                ]
                first = results[0]["scores"]
                if not all(np.asarray(r["confusion"]).any() for r in results):
                    raise ValueError(
                        f"{classifier} {sid}: the held-out subject has no scored window"
                    )
                exact[classifier][sid] = mean_score(
                    [exact_confusion_macro_f1(np.asarray(r["confusion"])) for r in results]
                )
                rows[sid] = {
                    "scores": {
                        key: None
                        if first[key] is None
                        else float(np.mean([r["scores"][key] for r in results]))
                        for key in first
                    }
                }
                if classifier == XGBOOST:
                    confusion += np.asarray(results[0]["confusion"])
                    spurious.append(first["spurious_transitions_per_hour"])
            means = {}
            for key in rows[self.subjects[0]]["scores"]:
                values = np.array(
                    [
                        np.nan if rows[sid]["scores"][key] is None else rows[sid]["scores"][key]
                        for sid in self.subjects
                    ],
                    dtype=np.float64,
                )
                means[key] = {
                    "value": subject_mean(
                        values, multiplicity, self.settings["report"]["subject_mean"]
                    ),
                    "n_subjects": int((~np.isnan(values)).sum()),
                }
            report["classifiers"][classifier] = {"by_subject": rows, "subject_mean": means}
        # Ranking, ties and differences use the exact per-subject macro-F1 (seed means of
        # exact fractions); only the difference of each subject is rounded to float.
        exact_means = {c: mean_score(list(exact[c].values())) for c in CLASSIFIERS}
        order = sorted(CLASSIFIERS, key=lambda c: (-exact_means[c], CLASSIFIERS.index(c)))
        report["ranking"] = order
        if self.settings["report"]["comparisons"]:
            report["comparisons"] = {
                classifier: exact_difference(
                    exact[classifier],
                    exact[XGBOOST],
                    self.subjects,
                    multiplicity,
                    settings["confidence_level"],
                )
                for classifier in CLASSIFIERS
                if classifier != XGBOOST
            }
        margin = self.settings["report"]["tie_margin"]
        if margin is not None:
            best = exact_means[order[0]]
            report["tied_with_best"] = [
                c for c in order[1:] if best - exact_means[c] < Fraction(str(margin))
            ]
        if self.settings["report"]["xgboost_details"]:
            report["xgboost_details"] = {
                "pooled_confusion": confusion.tolist(),
                "spurious_transitions_per_hour": float(np.mean(spurious)),
            }
        report["bootstrap"] = {
            "seed": settings["bootstrap_seed"],
            "draws": settings["bootstrap_draws"],
            "confidence_level": settings["confidence_level"],
        }
        report["inputs"] = dict(self.inputs)
        report["rimmes_version"] = __version__
        directory = self.root / "report"
        name = self.settings["name"]
        write_json(directory / f"{name}_report.json", normalize_json(report))
        write_text(directory / f"{name}_report.md", comparison_markdown(report, self.settings))
        return report


def comparison_markdown(report: dict[str, Any], settings: dict[str, Any]) -> str:
    """Render a classifier comparison as Markdown.

    Parameters
    ----------
    report : dict
        Report from :meth:`Comparison.aggregate`.
    settings : dict
        Comparison file content.

    Returns
    -------
    str
        Markdown document.
    """
    first = report["classifiers"][XGBOOST]["subject_mean"]
    differences = "comparisons" in report
    heads = ["Classifier", "Per-subject macro-F1 (%)"]
    if differences:
        heads += ["Minus XGBoost (percentage points)", "Improved / declined"]
    heads += [f"{name} ({first[f'class.{name}.f1']['n_subjects']})" for name in CLASS_NAMES]
    rows = []
    for classifier in CLASSIFIERS:
        mean = report["classifiers"][classifier]["subject_mean"]
        cells = [NAMES[classifier], display(mean["macro_f1"]["value"], "macro_f1")]
        if not differences:
            pass
        elif classifier == XGBOOST:
            cells += ["—", "—"]
        else:
            row = report["comparisons"][classifier]
            interval = " to ".join(display(v, "macro_f1", delta=True) for v in row["ci95"])
            cells += [
                f"{display(row['delta'], 'macro_f1', delta=True)} ({interval})",
                f"{row['improved']} / {row['declined']}",
            ]
        cells += [display(mean[f"class.{name}.f1"]["value"], "macro_f1") for name in CLASS_NAMES]
        rows.append(cells)
    lines = [
        f"# {settings['title']} ({len(report['subjects'])} subjects)",
        "",
        "F1 of each class: mean over the subjects with that class (number in parentheses). "
        "Deep classifiers: mean over their seeds within each subject.",
        "",
        *table(heads, rows),
        "",
        "Ranking by per-subject macro-F1: " + ", ".join(NAMES[c] for c in report["ranking"]) + ".",
    ]
    if "tied_with_best" in report:
        tied = ", ".join(NAMES[c] for c in report["tied_with_best"]) or "none"
        lines.append(
            f"Within {100 * settings['report']['tie_margin']:g} percentage point of the first "
            f"({NAMES[report['ranking'][0]]}): {tied}."
        )
    if "xgboost_details" in report:
        details = report["xgboost_details"]
        matrix = details["pooled_confusion"]
        lines += [
            "",
            "## XGBoost",
            "",
            "Spurious transitions per hour: "
            + display(details["spurious_transitions_per_hour"], "spurious_transitions_per_hour")
            + ".",
            "",
            "Confusion matrix of all subjects (rows: true labels, columns: predicted labels):",
            "",
            *table(
                ["True \\ predicted", *CLASS_NAMES],
                [[CLASS_NAMES[i], *matrix[i]] for i in range(6)],
            ),
        ]
    return "\n".join(lines) + "\n"
