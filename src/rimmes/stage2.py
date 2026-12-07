"""Development experiment: leave-one-subject-out evaluation of every scheme.

Each development subject is held out once (the *outer* fold). Everything that
is fitted for that fold (base models, hyperparameters, post-processors) uses
only the other development subjects, and the held-out subject is scored on
outputs that never saw its labels.

The work of one outer fold is split into tasks that can run in parallel:

``probabilities``
    The base model (XGBoost, ``xgboost``) for the outer training set, its probabilities for the
    held-out subject, and *held-out* probabilities for every training
    subject (inner cross-validation) and for the training subjects of every
    inner training set (nested cross-validation). These are needed to fit
    majority voting (``majority_voting``) and learned output correction
    (``learned_correction``)
    without using probabilities that a base model predicted for its own
    training windows.
``postprocessing``
    The post-processing schemes on top of XGBoost: HMM forward filtering (``hmm``),
    HMM without prior division (``hmm_no_prior``), ``majority_voting`` and
    ``learned_correction`` (requires
    ``probabilities`` of the same fold).
``multiscale``, ``gait_periodicity``, ``inclination``, ``class_weighting``, ``hierarchical``
    Base models with a feature or training-strategy method: multi-scale features,
    gait-periodicity features, inclination-angle features, class weighting
    and two-stage hierarchical classification.
``combination``
    The combination of methods chosen by
    :func:`rimmes.selection.choose_combination` (scheme ``combination``).

Every task except ``probabilities`` ends with the truncated-replay audit of
the held-out subject (:mod:`rimmes.audit`). Task results are stored as
artifacts whose header records the inputs (configuration, split, folds and
data manifest), so that a rerun reuses them and a change of inputs is
detected.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from . import __version__
from .audit import audit_subject
from .config import Config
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
)
from .models import (
    BaseModel,
    Design,
    Prediction,
    SchemeModel,
    SubjectData,
    TuningCache,
    apply_postprocessor,
    exact_macro_f1,
    fit_base_model,
    mean_score,
    predict_scheme,
)
from .postprocessing import fit_hmm, fit_stack, majority_vote, stack_features
from .reports import aggregate_schemes
from .splits import validation_folds

logger = logging.getLogger(__name__)

MODULE_TASKS = ("multiscale", "gait_periodicity", "inclination", "class_weighting", "hierarchical")
"""Tasks that train a base model with one feature or training-strategy method."""

TASKS = ("probabilities", "postprocessing", *MODULE_TASKS, "combination")
"""All task names."""

POSTPROCESSING_SCHEMES = frozenset(
    {"xgboost", "hmm", "hmm_no_prior", "majority_voting", "learned_correction"}
)
"""Schemes produced by the ``postprocessing`` task."""

Results = dict[str, tuple[Prediction, SchemeModel]]
"""Held-out outputs and model of each scheme of a task."""


# --------------------------------------------------------------------------- held-out probabilities


@dataclass(frozen=True)
class ProbabilityRecord:
    """Base-model probabilities of a subject that was not used to fit the model.

    Attributes
    ----------
    subject : str
        Subject whose windows were predicted.
    probability : numpy.ndarray of float32, shape (w, 6)
        Class probabilities.
    training_subjects : tuple of str
        Subjects whose labels trained the base model.
    tuning_subjects : tuple of str
        Subjects whose labels tuned its hyperparameters (the same set).
    selections : tuple of dict
        Selected hyperparameters of each stage.
    alpha : float or None
        Class-weighting exponent.
    group_probability : numpy.ndarray, shape (w, 2), or None
        First-stage probabilities of a hierarchical classifier.
    """

    subject: str
    probability: np.ndarray
    training_subjects: tuple[str, ...]
    tuning_subjects: tuple[str, ...]
    selections: tuple[dict[str, Any], ...]
    alpha: float | None
    group_probability: np.ndarray | None


@dataclass(frozen=True)
class ProbabilitySource:
    """Held-out probabilities of one outer fold.

    Attributes
    ----------
    holdout : str
        Outer held-out subject.
    training : tuple of str
        Outer training subjects.
    base_model : BaseModel
        Base model trained on ``training``.
    outer : ProbabilityRecord
        Its probabilities for the held-out subject.
    inner : dict of str to ProbabilityRecord
        Probabilities of each training subject from a base model trained on
        the other inner folds.
    nested : dict
        For each inner training set, the held-out probabilities of its
        subjects from its own inner folds.
    """

    holdout: str
    training: tuple[str, ...]
    base_model: BaseModel
    outer: ProbabilityRecord
    inner: dict[str, ProbabilityRecord]
    nested: dict[tuple[str, ...], dict[str, ProbabilityRecord]]


def assert_isolation(subject: str, training: Iterable[str], tuning: Iterable[str]) -> None:
    """Check that a subject's probabilities did not use its own labels.

    Parameters
    ----------
    subject : str
        Predicted subject.
    training, tuning : iterable of str
        Subjects used to train and to tune the model.

    Raises
    ------
    ValueError
        If the subject is among them or a list contains duplicates.
    """
    training, tuning = tuple(training), tuple(tuning)
    if subject in training or subject in tuning:
        raise ValueError(f"{subject} was used to train or tune the model that predicts it")
    if len(training) != len(set(training)) or len(tuning) != len(set(tuning)):
        raise ValueError("a training or tuning list contains duplicates")


def training_subjects(data: Mapping[str, SubjectData], holdout: str) -> tuple[str, ...]:
    """Return the outer training set of a held-out subject.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects.
    holdout : str
        Held-out subject.

    Returns
    -------
    tuple of str
        All other subjects, sorted.

    Raises
    ------
    ValueError
        If ``holdout`` is not in ``data``.
    """
    if holdout not in data:
        raise ValueError(f"the held-out subject {holdout} is not in the data")
    return tuple(sorted(sid for sid in data if sid != holdout))


def _record(
    data: Mapping[str, SubjectData], sid: str, base_model: BaseModel, training: tuple[str, ...]
) -> ProbabilityRecord:
    tuning = training  # hyperparameters are tuned on the same training subjects only
    assert_isolation(sid, training, tuning)
    p, group = base_model.predict(data[sid])
    params = tuple(dict(selection.parameters) for selection in base_model.selections)
    return ProbabilityRecord(sid, p, training, tuning, params, base_model.alpha, group)


def _partitions(
    folds: Mapping[str, Any], subjects: tuple[str, ...]
) -> Iterator[tuple[tuple[str, ...], tuple[str, ...]]]:
    for held in validation_folds(folds, subjects):
        yield tuple(sid for sid in subjects if sid not in held), held


def _cross_generate(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    subjects: tuple[str, ...],
    config: Config,
    design: Design,
    cache: TuningCache,
) -> dict[str, ProbabilityRecord]:
    records = {}
    for training, held in _partitions(folds, subjects):
        base_model = fit_base_model(data, folds, training, config, design, cache)
        records.update((sid, _record(data, sid, base_model, training)) for sid in held)
    return records


def held_out_probabilities(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    holdout: str,
    config: Config,
    design: Design | None = None,
    *,
    cache: TuningCache | None = None,
) -> ProbabilitySource:
    """Run the ``probabilities`` task of one outer fold.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects.
    folds : mapping
        Fold file content.
    holdout : str
        Outer held-out subject.
    config : dict
        Method configuration.
    design : Design, optional
        Base-model design (default XGBoost).
    cache : TuningCache, optional
        Shared validation scores.

    Returns
    -------
    ProbabilitySource
        Outer, inner and nested held-out probabilities (validated).
    """
    design = Design() if design is None else design
    cache = TuningCache() if cache is None else cache
    training = training_subjects(data, holdout)
    outer_model = fit_base_model(data, folds, training, config, design, cache)
    outer = _record(data, holdout, outer_model, training)
    inner = _cross_generate(data, folds, training, config, design, cache)
    nested = {
        inner_training: _cross_generate(data, folds, inner_training, config, design, cache)
        for inner_training, _ in _partitions(folds, training)
    }
    source = ProbabilitySource(holdout, training, outer_model, outer, inner, nested)
    validate_probabilities(data, folds, holdout, source, design)
    return source


def _validate_record(
    record: ProbabilityRecord,
    sid: str,
    training: tuple[str, ...],
    data: Mapping[str, SubjectData],
    base_model: BaseModel,
) -> None:
    assert_isolation(sid, record.training_subjects, record.tuning_subjects)
    if (
        record.subject != sid
        or record.training_subjects != training
        or record.tuning_subjects != training
    ):
        raise ValueError(f"{sid}: the probabilities do not come from the registered fold")
    n = len(data[sid].windows.labels)
    if record.probability.shape != (n, base_model.classes):
        raise ValueError(f"{sid}: the probabilities do not match the output grid")
    if base_model.groups:
        if record.group_probability is None or record.group_probability.shape != (
            n,
            len(base_model.groups),
        ):
            raise ValueError(f"{sid}: the group probabilities do not match the output grid")
    elif record.group_probability is not None:
        raise ValueError(f"{sid}: group probabilities stored for a single-stage model")
    for probability in (record.probability, record.group_probability):
        if probability is None:
            continue
        if not np.isfinite(probability).all() or np.any(probability < 0):
            raise ValueError(f"{sid}: probabilities are not finite and non-negative")
        np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=1e-5, atol=1e-7)


def validate_probabilities(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    holdout: str,
    source: ProbabilitySource,
    design: Design | None = None,
) -> None:
    """Check that stored held-out probabilities match the registered folds.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects (only the output grids are needed).
    folds : mapping
        Fold file content.
    holdout : str
        Outer held-out subject.
    source : ProbabilitySource
        Stored probabilities.
    design : Design, optional
        Expected base-model design (default XGBoost).

    Raises
    ------
    ValueError
        If the fold, the design, the subject lists or any probability matrix
        is inconsistent.
    """
    design = Design() if design is None else design
    training = training_subjects(data, holdout)
    if (
        source.holdout != holdout
        or source.training != training
        or source.base_model.design != design
    ):
        raise ValueError("the stored probabilities belong to another fold or design")
    _validate_record(source.outer, holdout, training, data, source.base_model)
    if set(source.inner) != set(training):
        raise ValueError("inner held-out probabilities are incomplete")
    partitions = tuple(_partitions(folds, training))
    if set(source.nested) != {inner_training for inner_training, _ in partitions}:
        raise ValueError("nested held-out probabilities are incomplete")
    for inner_training, held in partitions:
        for sid in held:
            _validate_record(source.inner[sid], sid, inner_training, data, source.base_model)
        nested = source.nested[inner_training]
        if set(nested) != set(inner_training):
            raise ValueError("nested held-out probabilities are incomplete")
        for nested_training, nested_held in _partitions(folds, inner_training):
            for sid in nested_held:
                _validate_record(nested[sid], sid, nested_training, data, source.base_model)


# --------------------------------------------------------------------------- post-processors


def _score_labels(subject: SubjectData, labels: np.ndarray, classes: int) -> Any:
    eligible = subject.windows.eligible
    return exact_macro_f1(subject.windows.labels[eligible], labels[eligible], classes)


def fit_vote(
    data: Mapping[str, SubjectData], source: ProbabilitySource, config: Config
) -> SchemeModel:
    """Choose the queue length of majority voting.

    Every candidate ``k`` is applied to the inner held-out probabilities of
    the training subjects; the best mean per-subject macro-F1 wins (ties: the
    smaller ``k``).

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects.
    source : ProbabilitySource
        Held-out probabilities of the outer fold.
    config : dict
        Method configuration (``vote.k``).

    Returns
    -------
    SchemeModel
        The majority voting scheme with the selected ``k``.
    """
    candidates = config["majority_voting"]["k"]
    scores = []
    for k in candidates:
        individual = []
        for sid, record in source.inner.items():
            subject = data[sid]
            labels, _ = majority_vote(record.probability, subject.windows.chains, k)
            individual.append(_score_labels(subject, labels, source.base_model.classes))
        scores.append(mean_score(individual))
    best = min(range(len(candidates)), key=lambda i: (-scores[i], candidates[i], i))
    return SchemeModel(source.base_model, "majority_voting", k=candidates[best])


def stack_training_data(
    data: Mapping[str, SubjectData],
    subjects: Iterable[str],
    records: Mapping[str, ProbabilityRecord],
    history: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build training data for the learned output correction.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects.
    subjects : iterable of str
        Subjects whose held-out probabilities are used.
    records : mapping of str to ProbabilityRecord
        Held-out probabilities.
    history : int
        Number of earlier outputs in each input row.

    Returns
    -------
    x : numpy.ndarray of float64
        Inputs of the eligible windows (see
        :func:`rimmes.postprocessing.stack_features`).
    y : numpy.ndarray of int8
        True labels (class codes).
    """
    xs, ys = [], []
    for sid in subjects:
        record = records[sid]
        assert_isolation(sid, record.training_subjects, record.tuning_subjects)
        windows = data[sid].windows
        full = stack_features(record.probability, windows.chains, history)
        xs.append(full[windows.eligible])
        ys.append(windows.labels[windows.eligible])
    return np.concatenate(xs), np.concatenate(ys)


def fit_correction(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    source: ProbabilitySource,
    config: Config,
) -> SchemeModel:
    """Fit the learned output correction.

    The regularization ``C`` is chosen by the inner folds: for each inner
    training set the correction is fitted on its nested held-out
    probabilities and scored on the inner held-out probabilities of its
    validation subjects. The final correction is fitted on the inner held-out
    probabilities of all training subjects.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects.
    folds : mapping
        Fold file content.
    source : ProbabilitySource
        Held-out probabilities of the outer fold.
    config : dict
        Method configuration (``stack`` section).

    Returns
    -------
    SchemeModel
        The fitted correction scheme.
    """
    settings = config["learned_correction"]
    history = settings["history"]
    classes = source.base_model.classes
    candidates = settings["C"]
    scores: list[list[Any]] = [[] for _ in candidates]
    for inner_training, held in _partitions(folds, source.training):
        x, y = stack_training_data(data, inner_training, source.nested[inner_training], history)
        validation = {
            sid: stack_features(source.inner[sid].probability, data[sid].windows.chains, history)
            for sid in held
        }
        for index, c_value in enumerate(candidates):
            model = fit_stack(x, y, c_value, classes, settings)
            for sid in held:
                labels = model.predict(validation[sid]).argmax(axis=1)
                scores[index].append(_score_labels(data[sid], labels, classes))
    means = [mean_score(values) for values in scores]
    best = min(range(len(candidates)), key=lambda i: (-means[i], candidates[i], i))
    x, y = stack_training_data(data, source.training, source.inner, history)
    stack = fit_stack(x, y, candidates[best], classes, settings)
    return SchemeModel(
        source.base_model,
        "learned_correction",
        stack=stack,
        history=history,
        c_value=candidates[best],
    )


def hmm_scheme(
    base_model: BaseModel,
    data: Mapping[str, SubjectData],
    training: Iterable[str],
    config: Config,
    scheme: str,
) -> SchemeModel:
    """Fit HMM forward filtering on top of a base model.

    Parameters
    ----------
    base_model : BaseModel
        Base model.
    data : mapping of str to SubjectData
        Subjects (the training subjects' labels are used).
    training : iterable of str
        Training subjects.
    config : dict
        Method configuration (``hmm.pseudocount``).
    scheme : str
        ``hmm`` (divide by the class prior; with a class-weighted base model the
        prior is reweighted accordingly) or ``hmm_no_prior``.

    Returns
    -------
    SchemeModel
        The filtering scheme.
    """
    alpha = base_model.alpha if scheme == "hmm" else None
    windows = {sid: subject.windows for sid, subject in data.items()}
    model = fit_hmm(windows, training, base_model.classes, config["hmm"]["pseudocount"], alpha)
    return SchemeModel(base_model, scheme, hmm=model)


# --------------------------------------------------------------------------- tasks


def run_postprocessing(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    holdout: str,
    config: Config,
    source: ProbabilitySource,
    design: Design | None = None,
) -> Results:
    """Run the ``postprocessing`` task of one outer fold.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects.
    folds : mapping
        Fold file content.
    holdout : str
        Outer held-out subject.
    config : dict
        Method configuration.
    source : ProbabilitySource
        Result of the ``probabilities`` task of the same fold.
    design : Design, optional
        Base-model design (default XGBoost).

    Returns
    -------
    dict
        Outputs and model of ``xgboost``, ``hmm``, ``hmm_no_prior``,
        ``majority_voting`` and ``learned_correction``.
    """
    validate_probabilities(data, folds, holdout, source, design)
    base_model = source.base_model
    schemes = {
        "xgboost": SchemeModel(base_model),
        "hmm": hmm_scheme(base_model, data, source.training, config, "hmm"),
        "hmm_no_prior": hmm_scheme(base_model, data, source.training, config, "hmm_no_prior"),
        "majority_voting": fit_vote(data, source, config),
        "learned_correction": fit_correction(data, folds, source, config),
    }
    outer = source.outer
    return {
        scheme: (
            apply_postprocessor(model, data[holdout], outer.probability, outer.group_probability),
            model,
        )
        for scheme, model in schemes.items()
    }


def module_designs() -> dict[str, dict[str, Design]]:
    """Return the base-model designs of each method task.

    Returns
    -------
    dict
        ``designs[task][scheme]``.
    """
    return {
        "multiscale": {"multiscale": Design(("multiscale",))},
        "gait_periodicity": {"gait_periodicity": Design(("gait_periodicity",))},
        "inclination": {"inclination": Design(("inclination",))},
        "class_weighting": {"class_weighting": Design(method="weighted")},
        "hierarchical": {"hierarchical": Design(method="hierarchy")},
    }


def run_module(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    holdout: str,
    config: Config,
    scheme: str,
    design: Design | None = None,
    *,
    cache: TuningCache | None = None,
) -> Results:
    """Run a feature or training-strategy method task of one outer fold.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects with the required feature views.
    folds : mapping
        Fold file content.
    holdout : str
        Outer held-out subject.
    config : dict
        Method configuration.
    scheme : str
        Method task.
    design : Design, optional
        Override the design of the task (single scheme).
    cache : TuningCache, optional
        Shared validation scores.

    Returns
    -------
    dict
        Outputs and model of each scheme of the task.

    Raises
    ------
    ValueError
        If ``scheme`` is not a method task.
    """
    designs = module_designs()
    if scheme not in designs:
        raise ValueError(f"unknown method task: {scheme}")
    candidates = designs[scheme] if design is None else {scheme: design}
    cache = TuningCache() if cache is None else cache
    training = training_subjects(data, holdout)
    output = {}
    for name, candidate in candidates.items():
        model = SchemeModel(fit_base_model(data, folds, training, config, candidate, cache))
        output[name] = (predict_scheme(model, data[holdout]), model)
    return output


def combination_design(feature_modules: Iterable[str], training_module: str | None) -> Design:
    """Return the base-model design of a combination.

    Parameters
    ----------
    feature_modules : iterable of str
        Feature methods (``multiscale``, ``gait_periodicity``, ``inclination``).
    training_module : str or None
        ``class_weighting``, ``hierarchical`` or None.

    Returns
    -------
    Design
        Combined design.

    Raises
    ------
    ValueError
        If a feature method is unknown.
    """
    feature_modules = tuple(feature_modules)
    if any(
        view not in {"multiscale", "gait_periodicity", "inclination"} for view in feature_modules
    ):
        raise ValueError("the combination contains an unknown feature method")
    method = {None: "plain", "class_weighting": "weighted", "hierarchical": "hierarchy"}[
        training_module
    ]
    return Design(feature_modules or ("base",), method)


def validate_combination(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    holdout: str,
    result: Results,
    feature_modules: Iterable[str],
    training_module: str | None,
    postprocessing_module: str | None,
) -> None:
    """Check that a stored combination result matches the chosen methods.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects (only the output grids are needed).
    folds : mapping
        Fold file content.
    holdout : str
        Outer held-out subject.
    result : dict
        Stored result of the ``combination`` task.
    feature_modules : iterable of str
        Feature methods of the combination.
    training_module : str or None
        Training-strategy method of the combination.
    postprocessing_module : str or None
        Post-processor of the combination.

    Raises
    ------
    ValueError
        If the design, the post-processor or the probability source does
        not match.
    """
    design = combination_design(feature_modules, training_module)
    _, model = result["combination"]
    if model.base_model.design != design or model.postprocessor != postprocessing_module:
        raise ValueError("the stored combination does not match the chosen methods")
    source = model.probability_source
    if postprocessing_module in ("majority_voting", "learned_correction"):
        if source is None or model.base_model is not source.base_model:
            raise ValueError("the combination lacks held-out probabilities of its base model")
        validate_probabilities(data, folds, holdout, source, design)
    elif source is not None:
        raise ValueError("the combination stores unexpected held-out probabilities")


def run_combination(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    holdout: str,
    config: Config,
    feature_modules: Iterable[str],
    training_module: str | None,
    postprocessing_module: str | None,
    *,
    cache: TuningCache | None = None,
) -> Results:
    """Run the ``combination`` task of one outer fold.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Development subjects with the required feature views.
    folds : mapping
        Fold file content.
    holdout : str
        Outer held-out subject.
    config : dict
        Method configuration.
    feature_modules : iterable of str
        Feature methods of the combination.
    training_module : str or None
        Training-strategy method of the combination.
    postprocessing_module : str or None
        Post-processor of the combination.
    cache : TuningCache, optional
        Shared validation scores.

    Returns
    -------
    dict
        ``{"combination": (prediction, model)}``.
    """
    design = combination_design(feature_modules, training_module)
    cache = TuningCache() if cache is None else cache
    if postprocessing_module in ("majority_voting", "learned_correction"):
        source = held_out_probabilities(data, folds, holdout, config, design, cache=cache)
        model = (
            fit_vote(data, source, config)
            if postprocessing_module == "majority_voting"
            else fit_correction(data, folds, source, config)
        )
        model = replace(model, probability_source=source)
        outer = source.outer
        prediction = apply_postprocessor(
            model, data[holdout], outer.probability, outer.group_probability
        )
        return {"combination": (prediction, model)}
    training = training_subjects(data, holdout)
    base_model = fit_base_model(data, folds, training, config, design, cache)
    model = (
        SchemeModel(base_model)
        if postprocessing_module is None
        else hmm_scheme(base_model, data, training, config, postprocessing_module)
    )
    return {"combination": (predict_scheme(model, data[holdout]), model)}


# --------------------------------------------------------------------------- experiment runner


def config_digest(config: Config) -> str:
    """Return the SHA-256 of a configuration in canonical JSON form.

    Parameters
    ----------
    config : dict
        Configuration.

    Returns
    -------
    str
        Hex digest of ``json.dumps(config, sort_keys=True)``.
    """
    text = json.dumps(config, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Experiment:
    """Inputs and output location of a development experiment.

    Attributes
    ----------
    config : dict
        Method configuration.
    data_dir : pathlib.Path
        Directory with the subjects' CSV files.
    output_dir : pathlib.Path
        Output directory.
    split : dict
        Subject split.
    folds : dict
        Fold registry.
    subjects : tuple of str
        Development subjects (verified against the data manifest).
    inputs : dict of str to str
        SHA-256 of the configuration, split, folds and data manifest.
    """

    config: Config
    data_dir: Path
    output_dir: Path
    split: dict[str, Any]
    folds: dict[str, Any]
    subjects: tuple[str, ...]
    inputs: dict[str, str]

    @classmethod
    def open(
        cls,
        config: Config,
        data_dir: Path,
        splits_dir: Path,
        output_dir: Path,
        *,
        synthetic: bool = False,
    ) -> Experiment:
        """Load and check the inputs of an experiment.

        Parameters
        ----------
        config : dict
            Method configuration.
        data_dir : pathlib.Path
            Directory with the CSV files.
        splits_dir : pathlib.Path
            Directory with ``split.json``, ``folds.json`` and
            ``development.sha256``.
        output_dir : pathlib.Path
            Output directory.
        synthetic : bool, optional
            Synthetic data: the split has ``synthetic.subjects`` development
            subjects and no testing subjects. Default False.

        Returns
        -------
        Experiment
            The experiment.

        Raises
        ------
        ValueError
            If the split, the folds or the data do not match the
            configuration or the manifest.
        """
        splits_dir = Path(splits_dir)
        split = read_json(splits_dir / "split.json")
        folds = read_json(splits_dir / "folds.json")
        manifest = splits_dir / "development.sha256"
        development, test = tuple(split["development"]), tuple(split["test"])
        if len(set(development + test)) != len(development + test):
            raise ValueError("development and testing subjects must be unique and disjoint")
        if folds["fold_count"] != config["split"]["fold_count"]:
            raise ValueError("the fold registry has another number of folds than configured")
        rules = config["split"]
        if synthetic:
            if len(development) != config["synthetic"]["subjects"] or test:
                raise ValueError("the synthetic split does not match the configuration")
        elif len(development) != rules["dev_count"] or len(test) != rules["test_count"]:
            raise ValueError("the split does not match the configured group sizes")
        subjects = verify_manifest(Path(data_dir), manifest, development)
        inputs = {
            "config_sha256": config_digest(config),
            "split_sha256": sha256_file(splits_dir / "split.json"),
            "folds_sha256": sha256_file(splits_dir / "folds.json"),
            "manifest_sha256": sha256_file(manifest),
        }
        return cls(config, Path(data_dir), Path(output_dir), split, folds, subjects, inputs)

    def read(
        self, sid: str, views: Iterable[str] = (), *, signals: bool = True
    ) -> tuple[Samples, SubjectData]:
        """Read a subject and compute its output grid and feature views.

        Parameters
        ----------
        sid : str
            Development subject.
        views : iterable of str, optional
            Feature views to compute (none by default).
        signals : bool, optional
            Read the sensor columns. Default True.

        Returns
        -------
        samples : Samples
            Sampling points of the subject.
        subject : SubjectData
            Output grid and features.
        """
        views = tuple(views)
        samples = read_samples(self.data_dir, sid, self.subjects, self.config, signals=signals)
        windows = window_grid(samples, self.config)
        features = build_features(samples, windows, self.config, views) if views else {}
        return samples, SubjectData(windows, features)

    def task_path(self, task: str, holdout: str) -> Path:
        """Return the artifact file of a task.

        Parameters
        ----------
        task : str
            Task name.
        holdout : str
            Outer held-out subject.

        Returns
        -------
        pathlib.Path
            ``<output_dir>/tasks/<task>/<holdout>.pkl``.

        Raises
        ------
        ValueError
            If ``holdout`` is not a development subject.
        """
        if holdout not in self.subjects:
            raise ValueError(f"{holdout} is not a development subject")
        return self.output_dir / "tasks" / task / f"{holdout}.pkl"

    def header(
        self, task: str, holdout: str | None = None, dependencies: dict | None = None
    ) -> dict:
        """Return the artifact header of a task.

        Parameters
        ----------
        task : str
            Task name.
        holdout : str, optional
            Outer held-out subject.
        dependencies : dict, optional
            Digests of the artifacts the task depends on.

        Returns
        -------
        dict
            Header with the schema, package version, input digests, task, held-out
            subject and dependencies.
        """
        return {
            "schema": 1,
            "rimmes_version": __version__,
            "inputs": dict(self.inputs),
            "task": task,
            "holdout": holdout,
            "dependencies": dependencies or {},
        }


def _task_header(
    experiment: Experiment, task: str, holdout: str, modules: tuple[str, ...] | None = None
) -> dict[str, Any]:
    dependencies: dict[str, Any] = {}
    if task == "postprocessing":
        path = experiment.task_path("probabilities", holdout)
        if not path.is_file():
            raise FileNotFoundError(f"run the probabilities task of {holdout} first: {path}")
        dependencies["probabilities_sha256"] = sha256_file(path)
    if modules is not None:
        dependencies["combination_modules"] = list(modules)
    return experiment.header(task, holdout, dependencies)


def task_views(experiment: Experiment, task: str, modules: Iterable[str] | None) -> tuple[str, ...]:
    """Return the feature views a task needs.

    Parameters
    ----------
    experiment : Experiment
        The experiment.
    task : str
        Task name.
    modules : iterable of str or None
        Methods of the combination (``combination`` task only).

    Returns
    -------
    tuple of str
        ``base`` plus the feature views of the task's methods.
    """
    if task == "combination":
        features = experiment.config["selection"]["features"]
        return ("base", *(name for name in features if name in modules))
    return (
        ("base", task) if task in {"multiscale", "gait_periodicity", "inclination"} else ("base",)
    )


def combination_roles(
    experiment: Experiment, modules: Iterable[str]
) -> tuple[tuple[str, ...], str | None, str | None]:
    """Split the methods of a combination into feature, training-strategy and post-processing roles.

    Parameters
    ----------
    experiment : Experiment
        The experiment (its ``selection`` configuration defines the roles).
    modules : iterable of str
        Methods of the combination.

    Returns
    -------
    features : tuple of str
        Feature methods in configuration order.
    training : str or None
        Training-strategy method.
    postprocessor : str or None
        Post-processor.

    Raises
    ------
    ValueError
        If a method is unknown, repeated, or two methods take the same role.
    """
    modules = tuple(modules)
    selection = experiment.config["selection"]
    features = tuple(name for name in selection["features"] if name in modules)
    trainers = tuple(name for name in selection["trainers"] if name in modules)
    postprocessors = tuple(name for name in selection["postprocessors"] if name in modules)
    if (
        len(features) + len(trainers) + len(postprocessors) != len(modules)
        or len(trainers) > 1
        or len(postprocessors) > 1
    ):
        raise ValueError("a combination method is unknown, repeated or takes an occupied role")
    return features, next(iter(trainers), None), next(iter(postprocessors), None)


def _compute(
    experiment: Experiment,
    task: str,
    holdout: str,
    data: Mapping[str, SubjectData],
    cache: TuningCache,
    modules: tuple[str, ...] | None,
) -> Any:
    config, folds = experiment.config, experiment.folds
    if task == "probabilities":
        return held_out_probabilities(data, folds, holdout, config, cache=cache)
    if task == "postprocessing":
        stored = load_artifact(
            experiment.task_path("probabilities", holdout),
            _task_header(experiment, "probabilities", holdout),
        )
        return run_postprocessing(data, folds, holdout, config, stored["result"])
    if task == "combination":
        roles = combination_roles(experiment, modules)
        return run_combination(data, folds, holdout, config, *roles, cache=cache)
    if task in MODULE_TASKS:
        return run_module(data, folds, holdout, config, task, cache=cache)
    raise ValueError(f"unknown task: {task}")


def validate_output(task: str, artifact: Mapping[str, Any]) -> None:
    """Check that a task artifact contains its schemes and an audit.

    Parameters
    ----------
    task : str
        Task name.
    artifact : mapping
        Stored task artifact.

    Raises
    ------
    ValueError
        If schemes are missing or the audit did not run.
    """
    if task == "probabilities":
        if artifact["audit"] is not None:
            raise ValueError("unexpected audit in a probabilities artifact")
        return
    if task == "postprocessing":
        expected = set(POSTPROCESSING_SCHEMES)
    elif task == "combination":
        expected = {"combination"}
    else:
        expected = {task}
    if (
        set(artifact["result"]) != expected
        or artifact["audit"]["checked"] <= 0
        or set(artifact["audit"]["schemes"]) != expected
    ):
        raise ValueError(f"the {task} artifact lacks schemes or the look-ahead audit")


def execute_task(
    experiment: Experiment,
    task: str,
    holdout: str,
    *,
    cache: TuningCache | None = None,
    loaded: Mapping[str, tuple[Samples, SubjectData]] | None = None,
    modules: Iterable[str] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run one task of one outer fold, or reuse its stored artifact.

    Parameters
    ----------
    experiment : Experiment
        The experiment.
    task : str
        One of :data:`TASKS`.
    holdout : str
        Outer held-out subject.
    cache : TuningCache, optional
        Shared validation scores.
    loaded : mapping, optional
        Already loaded ``(samples, subject)`` pairs (sampling points and output
        grid with all feature views) of every development subject (avoids
        rereading the data).
    modules : iterable of str, optional
        Methods of the combination (``combination`` task only).

    Returns
    -------
    artifact : dict
        ``result``, ``audit``, ``seconds`` and ``versions``.
    reused : bool
        True if an existing artifact was reused.

    Raises
    ------
    ValueError
        If the combination methods are missing or a stored artifact does not
        validate.
    """
    if task == "combination" and modules is None:
        raise ValueError("the combination task needs the chosen methods")
    modules = None if modules is None else tuple(modules)
    header = _task_header(experiment, task, holdout, modules)
    path = experiment.task_path(task, holdout)
    views = task_views(experiment, task, modules)
    if path.exists():
        artifact = load_artifact(path, header)
        validate_output(task, artifact)
        if task in {"probabilities", "combination"}:
            grids = (
                {sid: pair[1] for sid, pair in loaded.items()}
                if loaded is not None
                else {sid: experiment.read(sid, signals=False)[1] for sid in experiment.subjects}
            )
            if task == "probabilities":
                validate_probabilities(grids, experiment.folds, holdout, artifact["result"])
            else:
                validate_combination(
                    grids,
                    experiment.folds,
                    holdout,
                    artifact["result"],
                    *combination_roles(experiment, modules),
                )
        logger.info("reusing the validated %s artifact of %s", task, holdout)
        return artifact, True
    start = perf_counter()
    logger.info("%s %s: started", task, holdout)
    if loaded is None:
        data = {}
        held_samples = None
        for sid in experiment.subjects:
            samples, data[sid] = experiment.read(sid, views)
            if sid == holdout:
                held_samples = samples
    else:
        data = {
            sid: SubjectData(subject.windows, {key: subject.features[key] for key in views})
            for sid, (_, subject) in loaded.items()
        }
        held_samples = loaded[holdout][0]
    result = _compute(
        experiment, task, holdout, data, cache if cache is not None else TuningCache(), modules
    )
    audit = (
        None
        if task == "probabilities"
        else audit_subject(held_samples, data[holdout], result, experiment.config)
    )
    artifact = {
        "result": result,
        "audit": audit,
        "seconds": perf_counter() - start,
        "versions": environment_versions(),
    }
    validate_output(task, artifact)
    if not save_artifact(path, header, artifact):
        published = load_artifact(path, header)
        validate_output(task, published)
        return published, True
    logger.info("%s %s: finished in %.2f s", task, holdout, artifact["seconds"])
    return artifact, False


def gather_results(
    experiment: Experiment, *, modules: Iterable[str] | None = None, synthetic: bool = False
) -> dict[str, Any]:
    """Aggregate the task artifacts of all outer folds into a report.

    Without ``modules``, XGBoost and the single methods are aggregated, the
    combination rule is applied and the chosen methods are written to
    ``combination_plan.json`` together with the digests of the artifacts
    they were chosen from (``single_method_report.json``). With ``modules``,
    the combination is included and the final-choice rule is applied
    (``development_report.json``); the single-method artifacts must still be
    the ones recorded in the plan.

    Parameters
    ----------
    experiment : Experiment
        The experiment.
    modules : iterable of str, optional
        Methods of the combination.
    synthetic : bool, optional
        Skip the combination plan (synthetic runs). Default False.

    Returns
    -------
    dict
        The report (see :func:`rimmes.reports.aggregate_schemes`) with
        ``inputs``, ``rimmes_version``, ``versions`` and ``source_sha256``.

    Raises
    ------
    ValueError
        If an artifact does not validate, the plan does not match, or an
        existing report was produced from other artifacts.
    """
    modules = None if modules is None else tuple(modules)
    predictions: dict[str, dict[str, Any]] = {}
    sources = {}
    tasks = ("postprocessing", *MODULE_TASKS) + (() if modules is None else ("combination",))
    windows = {sid: experiment.read(sid, signals=False)[1].windows for sid in experiment.subjects}
    for sid in experiment.subjects:
        for task in tasks:
            header = _task_header(experiment, task, sid, modules if task == "combination" else None)
            path = experiment.task_path(task, sid)
            artifact = load_artifact(path, header)
            validate_output(task, artifact)
            if task == "combination":
                grids = {name: SubjectData(window, {}) for name, window in windows.items()}
                validate_combination(
                    grids,
                    experiment.folds,
                    sid,
                    artifact["result"],
                    *combination_roles(experiment, modules),
                )
            sources[f"{task}/{sid}"] = sha256_file(path)
            for scheme, (prediction, _) in artifact["result"].items():
                predictions.setdefault(scheme, {})[sid] = prediction
    report = aggregate_schemes(predictions, windows, experiment.config, combination_modules=modules)
    plan_path = experiment.output_dir / "combination_plan.json"
    if modules is not None and not synthetic:
        plan = read_json(plan_path)
        single_sources = {
            key: value for key, value in sources.items() if not key.startswith("combination/")
        }
        if tuple(plan["modules"]) != modules or plan["sources"] != single_sources:
            raise ValueError(
                "the single-method artifacts differ from those of the combination plan"
            )
    if modules is None and not synthetic:
        report["final_selection"] = None
        plan = experiment.header("combination_plan")
        plan["modules"] = report["recommended_combination_modules"]
        plan["sources"] = sources
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError(f"{plan_path} was produced from other inputs")
        write_json(plan_path, plan)
    report["inputs"] = dict(experiment.inputs)
    report["rimmes_version"] = __version__
    report["versions"] = environment_versions()
    report["source_sha256"] = sources
    name = "development_report" if modules is not None else "single_method_report"
    path = experiment.output_dir / f"{name}.json"
    if path.exists():
        existing = read_json(path)
        if existing.get("inputs") != report["inputs"] or existing.get("source_sha256") != sources:
            raise ValueError(f"{path} was produced from other inputs")
        if existing.get("final_selection") != report["final_selection"]:
            raise ValueError(f"{path} records another final selection")
    else:
        write_json(path, normalize_json(report))
    return report


def read_plan(experiment: Experiment) -> tuple[str, ...]:
    """Read the chosen combination methods.

    Parameters
    ----------
    experiment : Experiment
        The experiment.

    Returns
    -------
    tuple of str
        Methods recorded in ``combination_plan.json``.

    Raises
    ------
    ValueError
        If the plan was produced from other inputs or names invalid methods.
    """
    plan = read_json(experiment.output_dir / "combination_plan.json")
    header = {key: value for key, value in plan.items() if key not in {"modules", "sources"}}
    if header != experiment.header("combination_plan"):
        raise ValueError("the combination plan was produced from other inputs")
    modules = tuple(plan["modules"])
    combination_roles(experiment, modules)
    return modules
