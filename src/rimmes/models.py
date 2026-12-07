"""The XGBoost base model, subject-wise tuning, and scheme models.

A *base model* maps the feature matrix of a subject to class probabilities.
It is trained with one of three training strategies:

* ``plain``: one multi-class XGBoost model (the base model ``xgboost`` and the
  feature methods);
* ``weighted``: the same model with class weights (``class_weighting``);
* ``hierarchy``: a two-stage hierarchical classifier (``hierarchical``) whose
  first stage predicts the static or dynamic group and whose second stage has one model per group.
  The class probability is the product of the group probability and the
  within-group class probability.

The hyperparameters of every stage are selected by subject-wise
cross-validation on the training subjects only: each grid point is scored by
the macro-F1 of every validation subject, computed exactly as a fraction, and
averaged over the subjects. The best mean wins; ties go to the simpler model
(smaller ``max_depth``, then fewer trees, then a lower learning rate) and
then to the earlier grid point.

A *scheme model* (:class:`SchemeModel`) combines a base model with an
optional post-processor (see :mod:`rimmes.postprocessing`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from typing import Any

import numpy as np
import xgboost as xgb

from .config import Config
from .data import Windows
from .postprocessing import (
    HMM,
    Stack,
    class_weights,
    hmm_forward_filter,
    majority_vote,
    stack_features,
)
from .splits import validation_folds

Parameters = dict[str, Any]
"""XGBoost hyperparameters: ``max_depth``, ``learning_rate``, ``n_estimators``."""

TRAINING_METHODS = ("plain", "weighted", "hierarchy")
"""Training strategies of a base model."""

POSTPROCESSORS = ("hmm", "hmm_no_prior", "majority_voting", "learned_correction")
"""Post-processors: HMM forward filtering with (``hmm``) and without (``hmm_no_prior``)
division by the class prior, majority voting and the learned output correction."""


@dataclass(frozen=True)
class SubjectData:
    """Output grid and feature matrices of one subject.

    Attributes
    ----------
    windows : Windows
        Output grid.
    features : dict of str to numpy.ndarray
        Feature matrix of each view (see :func:`rimmes.features.build_features`).
    """

    windows: Windows
    features: dict[str, np.ndarray]


@dataclass(frozen=True)
class Design:
    """Feature views and training strategy of a base model.

    Attributes
    ----------
    views : tuple of str
        Feature views; ``("base",)`` for the 80 base features. ``multiscale``
        (multi-scale features) already contains the base features; ``gait_periodicity``
        (gait-periodicity) and ``inclination`` (inclination-angle) add their own columns.
    method : str
        Training strategy, one of :data:`TRAINING_METHODS`.
    """

    views: tuple[str, ...] = ("base",)
    method: str = "plain"

    def matrix(self, subject: SubjectData) -> np.ndarray:
        """Return the feature matrix of a subject for this design.

        Parameters
        ----------
        subject : SubjectData
            Subject with the required feature views.

        Returns
        -------
        numpy.ndarray of float32, shape (w, d)
            The ``multiscale`` matrix (or the base matrix), followed by the columns
            that ``gait_periodicity`` and ``inclination`` add to the base features.
        """
        reference = "multiscale" if "multiscale" in self.views else "base"
        base = subject.features[reference]
        extra = [
            subject.features[view][:, subject.features["base"].shape[1] :]
            for view in self.views
            if view in ("gait_periodicity", "inclination")
        ]
        return np.concatenate([base, *extra], axis=1) if extra else base


@dataclass(frozen=True)
class Stage:
    """One classifier of a base model.

    Attributes
    ----------
    name : str
        ``classes`` for a single-stage model; ``group`` and ``group_<i>`` for
        the stages of the hierarchical classifier.
    mapping : tuple of int
        Target of each of the six classes in this stage (-1 if the class is
        not used by the stage).
    classes : int
        Number of targets of the stage.
    """

    name: str
    mapping: tuple[int, ...]
    classes: int


@dataclass(frozen=True)
class Selection:
    """Result of the hyperparameter search of one stage.

    Attributes
    ----------
    parameters : dict
        Selected grid point.
    score : fractions.Fraction
        Mean per-subject validation macro-F1 of the selected point.
    grid_scores : tuple of fractions.Fraction
        Mean score of every grid point, in grid order.
    """

    parameters: Parameters
    score: Fraction
    grid_scores: tuple[Fraction, ...]


@dataclass(frozen=True)
class BaseModel:
    """A trained base model.

    Attributes
    ----------
    design : Design
        Feature views and training strategy.
    boosters : tuple of xgboost.Booster
        One booster, or the group booster followed by one booster per group.
    selections : tuple of Selection
        Hyperparameter selection of each stage.
    groups : tuple of tuple of int
        Class codes of each group (hierarchical classifier only, else empty).
    classes : int
        Number of classes.
    alpha : float or None
        Class-weighting exponent (``weighted`` only).
    threads : int
        Number of threads for prediction.
    """

    design: Design
    boosters: tuple[xgb.Booster, ...]
    selections: tuple[Selection, ...]
    groups: tuple[tuple[int, ...], ...]
    classes: int
    alpha: float | None
    threads: int

    def predict(
        self, subject: SubjectData, *, rows: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Predict class probabilities.

        Parameters
        ----------
        subject : SubjectData
            Subject with the required feature views.
        rows : numpy.ndarray of int, optional
            Restrict the prediction to these windows.

        Returns
        -------
        probability : numpy.ndarray of float32, shape (n, classes)
            Class probabilities.
        group_probability : numpy.ndarray of float32, shape (n, groups), or None
            First-stage group probabilities of a hierarchical classifier.
        """
        values = self.design.matrix(subject)
        if rows is not None:
            values = values[rows]
        if len(values) == 0:
            group = np.empty((0, len(self.groups)), dtype=np.float32) if self.groups else None
            return np.empty((0, self.classes), dtype=np.float32), group
        matrix = xgb.DMatrix(values, nthread=self.threads)
        first = self.boosters[0].predict(matrix, strict_shape=True)
        if not self.groups:
            return first, None
        probability = np.empty((len(values), self.classes), dtype=np.float32)
        for group, (classes, model) in enumerate(zip(self.groups, self.boosters[1:], strict=True)):
            probability[:, list(classes)] = first[:, group : group + 1] * model.predict(
                matrix,
                strict_shape=True,
            )
        return probability, first


@dataclass
class TuningCache:
    """Validation scores shared by all base models of one experiment.

    The scores of a validation subject depend only on the training subjects,
    the design, the stage and the class-weighting exponent, so they are
    computed once and reused. The cache refuses data or XGBoost settings
    other than those it was first used with.

    Attributes
    ----------
    scores : dict
        Per-subject validation scores of every grid point, keyed by
        ``(training subjects, design, stage, alpha, validation subject)``.
    prefix_verified : dict
        Whether predicting with the first ``n`` trees of a larger model equals
        a model trained with ``n`` trees, per ``(stage, weighted, trajectory)``.
    identity : str or None
        The XGBoost configuration the cache was created with.
    """

    scores: dict[tuple[Any, ...], tuple[Fraction | None, ...]] = field(default_factory=dict)
    prefix_verified: dict[tuple[Any, ...], bool] = field(default_factory=dict)
    identity: str | None = None
    source_windows: dict[str, Windows] = field(default_factory=dict, repr=False)
    source_features: dict[tuple[str, str], np.ndarray] = field(default_factory=dict, repr=False)

    def check(self, data: Mapping[str, SubjectData], config: Config) -> None:
        """Refuse data or XGBoost settings that differ from the first use.

        Parameters
        ----------
        data : mapping of str to SubjectData
            Subjects of the experiment.
        config : dict
            Method configuration.

        Raises
        ------
        ValueError
            If the XGBoost settings, the subjects, or the identity of any
            output grid or feature matrix changed.
        """
        identity = json.dumps(config["xgboost"], sort_keys=True)
        if self.identity is None:
            self.identity = identity
            self.source_windows = {sid: subject.windows for sid, subject in data.items()}
        if self.identity != identity or self.source_windows.keys() != data.keys():
            raise ValueError("the tuning cache was built for other data or XGBoost settings")
        for sid, subject in data.items():
            if subject.windows is not self.source_windows[sid]:
                raise ValueError(f"the tuning cache was built for another output grid of {sid}")
            for view, values in subject.features.items():
                if self.source_features.setdefault((sid, view), values) is not values:
                    raise ValueError(f"the tuning cache was built for other features: {sid} {view}")


def parameter_grid(config: Config) -> tuple[Parameters, ...]:
    """Return the hyperparameter grid in its fixed order.

    The order is ``max_depth``, then ``learning_rate``, then
    ``n_estimators`` (innermost), each in configuration order.

    Parameters
    ----------
    config : dict
        Method configuration (``xgboost.grid``).

    Returns
    -------
    tuple of dict
        Grid points.
    """
    values = config["xgboost"]["grid"]
    return tuple(
        {"max_depth": depth, "learning_rate": rate, "n_estimators": rounds}
        for depth, rate, rounds in product(
            values["max_depth"],
            values["learning_rate"],
            values["n_estimators"],
        )
    )


def complexity(params: Parameters) -> tuple[int, int, float]:
    """Return the tie-breaking key of a grid point (simpler models first).

    Parameters
    ----------
    params : dict
        Grid point.

    Returns
    -------
    tuple
        ``(max_depth, n_estimators, learning_rate)``.
    """
    return params["max_depth"], params["n_estimators"], params["learning_rate"]


def exact_macro_f1(y: np.ndarray, predicted: np.ndarray, classes: int) -> Fraction | None:
    """Return the macro-F1 of one subject as an exact fraction.

    F1 of class ``k`` is ``2 TP_k / (t_k + p_k)`` (true and predicted counts);
    the mean is taken over the classes present in ``y``.

    Parameters
    ----------
    y, predicted : numpy.ndarray of int, shape (n,)
        True and predicted targets.
    classes : int
        Number of targets.

    Returns
    -------
    fractions.Fraction or None
        Macro-F1, or None if ``y`` is empty.
    """
    if len(y) == 0:
        return None
    cm = np.bincount(y.astype(np.int64) * classes + predicted, minlength=classes**2)
    cm = cm.reshape(classes, classes)
    support = cm.sum(axis=1)
    denominator = support + cm.sum(axis=0)
    scores = [Fraction(2 * int(cm[c, c]), int(denominator[c])) for c in np.flatnonzero(support)]
    return sum(scores, Fraction()) / len(scores)


def mean_score(scores: Iterable[Fraction | None]) -> Fraction:
    """Average the defined per-subject scores exactly.

    Parameters
    ----------
    scores : iterable of fractions.Fraction or None
        Per-subject scores; None (no scored window) is skipped.

    Returns
    -------
    fractions.Fraction
        Mean of the defined scores.

    Raises
    ------
    ValueError
        If no score is defined.
    """
    defined = [s for s in scores if s is not None]
    if not defined:
        raise ValueError("no validation subject has a defined macro-F1")
    return sum(defined, Fraction()) / len(defined)


def training_matrix(
    x: np.ndarray, y: np.ndarray, config: Config, weights: np.ndarray | None
) -> xgb.DMatrix:
    """Build the XGBoost training matrix.

    Parameters
    ----------
    x : numpy.ndarray of float32, shape (n, d)
        Features.
    y : numpy.ndarray of int, shape (n,)
        Targets.
    config : dict
        Method configuration (``xgboost`` section).
    weights : numpy.ndarray, optional
        Weight of each training window.

    Returns
    -------
    xgboost.DMatrix
        A ``QuantileDMatrix`` with ``max_bin`` bins if ``xgboost.quantile`` is
        true, else a ``DMatrix``.
    """
    settings = config["xgboost"]
    threads = settings["fixed"]["nthread"]
    if settings["quantile"]:
        return xgb.QuantileDMatrix(
            x, label=y, weight=weights, nthread=threads, max_bin=settings["max_bin"]
        )
    return xgb.DMatrix(x, label=y, weight=weights, nthread=threads)


def train_booster(
    matrix: xgb.DMatrix, params: Parameters, config: Config, classes: int
) -> xgb.Booster:
    """Train one multi-class XGBoost booster.

    Parameters
    ----------
    matrix : xgboost.DMatrix
        Training matrix.
    params : dict
        Grid point.
    config : dict
        Method configuration (``xgboost`` section).
    classes : int
        Number of targets.

    Returns
    -------
    xgboost.Booster
        Trained booster (``multi:softprob``).

    Raises
    ------
    RuntimeError
        If XGBoost ran on another device type than configured (for example
        on the CPU although ``device`` is ``cuda``).
    """
    settings = config["xgboost"]
    fixed = {
        **settings["fixed"],
        "max_bin": settings["max_bin"],
        "objective": "multi:softprob",
        "num_class": classes,
        "max_depth": params["max_depth"],
        "eta": params["learning_rate"],
    }
    booster = xgb.train(fixed, matrix, num_boost_round=params["n_estimators"])
    device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    if device.split(":")[0] != fixed["device"].split(":")[0]:
        raise RuntimeError(f"XGBoost used device {device}, configured {fixed['device']}")
    return booster


def fit_xgboost(
    x: np.ndarray,
    y: np.ndarray,
    params: Parameters,
    config: Config,
    n_classes: int = 6,
    weights: np.ndarray | None = None,
) -> xgb.Booster:
    """Train a booster on data that contains every target.

    Parameters
    ----------
    x : numpy.ndarray of float32, shape (n, d)
        Features.
    y : numpy.ndarray of int, shape (n,)
        Targets ``0 .. n_classes - 1``.
    params : dict
        Grid point.
    config : dict
        Method configuration.
    n_classes : int, optional
        Number of targets. Default 6.
    weights : numpy.ndarray, optional
        Weight of each training window.

    Returns
    -------
    xgboost.Booster
        Trained booster.

    Raises
    ------
    ValueError
        If a target does not occur in ``y``.
    """
    if not np.array_equal(np.unique(y), np.arange(n_classes)):
        raise ValueError("the XGBoost training data must contain every target")
    return train_booster(training_matrix(x, y, config, weights), params, config, n_classes)


def stage_data(subject: SubjectData, design: Design, stage: Stage) -> tuple[np.ndarray, np.ndarray]:
    """Return the eligible windows of a subject used by one stage.

    Parameters
    ----------
    subject : SubjectData
        Subject.
    design : Design
        Feature design.
    stage : Stage
        Stage whose mapping selects and relabels the windows.

    Returns
    -------
    x : numpy.ndarray of float32
        Features of the eligible windows with a target in this stage.
    y : numpy.ndarray of int64
        Their targets.
    """
    eligible = subject.windows.eligible
    y = np.asarray(stage.mapping, dtype=np.int64)[subject.windows.labels[eligible]]
    return design.matrix(subject)[eligible][y >= 0], y[y >= 0]


def pack_subjects(
    data: Mapping[str, SubjectData], subjects: Sequence[str], design: Design, stage: Stage
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate the stage data of several subjects.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Subjects.
    subjects : sequence of str
        Subjects to concatenate, in order.
    design : Design
        Feature design.
    stage : Stage
        Stage.

    Returns
    -------
    x, y : numpy.ndarray
        Concatenated features and targets.
    edges : numpy.ndarray of int
        Subject ``i`` occupies rows ``edges[i]:edges[i + 1]``.
    """
    xs, ys = zip(*(stage_data(data[sid], design, stage) for sid in subjects), strict=True)
    return np.concatenate(xs), np.concatenate(ys), np.cumsum([0, *(len(y) for y in ys)])


def _prefix_predictions(
    train: xgb.DMatrix,
    validation: xgb.DMatrix,
    trajectory: Sequence[Parameters],
    config: Config,
    classes: int,
    cache: TuningCache,
    prefix_key: tuple[Any, ...],
) -> Iterator[np.ndarray]:
    """Yield validation probabilities for grid points that differ only in tree count.

    The largest model is trained once and the smaller ones are read from its
    first ``n_estimators`` trees. This shortcut is used only after checking,
    once per ``prefix_key``, that the prefix of the large model equals a model
    trained with the smallest tree count bit for bit; otherwise every point
    is trained separately.
    """
    longest = max(trajectory, key=lambda p: p["n_estimators"])
    booster = train_booster(train, longest, config, classes)
    if len(trajectory) > 1 and prefix_key not in cache.prefix_verified:
        shortest = min(trajectory, key=lambda p: p["n_estimators"])
        count = shortest["n_estimators"]
        reference = train_booster(train, shortest, config, classes)
        prefix = booster.predict(validation, iteration_range=(0, count), strict_shape=True)
        standalone = reference.predict(validation, strict_shape=True)
        cache.prefix_verified[prefix_key] = bool(np.array_equal(prefix, standalone))
    for params in trajectory:
        if params is longest:
            yield booster.predict(validation, strict_shape=True)
        elif cache.prefix_verified.get(prefix_key, True):
            yield booster.predict(
                validation, iteration_range=(0, params["n_estimators"]), strict_shape=True
            )
        else:
            yield train_booster(train, params, config, classes).predict(
                validation, strict_shape=True
            )


def _score_fold(
    data: Mapping[str, SubjectData],
    train_ids: tuple[str, ...],
    validation_ids: Sequence[str],
    design: Design,
    stage: Stage,
    alpha: float | None,
    config: Config,
    cache: TuningCache,
) -> list[tuple[Fraction | None, ...]]:
    """Return the per-subject validation scores of every grid point for one fold."""
    points = parameter_grid(config)
    keys = [(train_ids, design, stage, alpha, sid) for sid in validation_ids]
    missing = tuple(
        sid for sid, key in zip(validation_ids, keys, strict=True) if key not in cache.scores
    )
    if missing:
        x, y, _ = pack_subjects(data, train_ids, design, stage)
        if not np.array_equal(np.unique(y), np.arange(stage.classes)):
            raise ValueError(f"{stage.name}: a target is missing in the training set {train_ids}")
        test_x, test_y, edges = pack_subjects(data, missing, design, stage)
        scores: dict[str, list[Fraction | None]] = {sid: [None] * len(points) for sid in missing}
        if len(test_y):
            weights = class_weights(y, alpha, stage.classes) if alpha is not None else None
            train = training_matrix(x, y, config, weights)
            test = xgb.DMatrix(test_x, nthread=config["xgboost"]["fixed"]["nthread"])
            trajectories: dict[tuple[int, float], list[int]] = {}
            for index, params in enumerate(points):
                trajectory = (params["max_depth"], params["learning_rate"])
                trajectories.setdefault(trajectory, []).append(index)
            for trajectory, indices in trajectories.items():
                sequence = [points[i] for i in indices]
                prefix_key = (stage, alpha is not None, trajectory)
                probabilities = _prefix_predictions(
                    train,
                    test,
                    sequence,
                    config,
                    stage.classes,
                    cache,
                    prefix_key,
                )
                for index, probability in zip(indices, probabilities, strict=True):
                    predicted = probability.argmax(axis=1)
                    for sid, start, end in zip(missing, edges[:-1], edges[1:], strict=True):
                        scores[sid][index] = exact_macro_f1(
                            test_y[start:end], predicted[start:end], stage.classes
                        )
        for sid in missing:
            cache.scores[(train_ids, design, stage, alpha, sid)] = tuple(scores[sid])
    return [cache.scores[key] for key in keys]


def select_parameters(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    subjects: tuple[str, ...],
    design: Design,
    stage: Stage,
    alpha: float | None,
    config: Config,
    cache: TuningCache,
) -> Selection:
    """Select the hyperparameters of one stage by subject-wise cross-validation.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Subjects.
    folds : mapping
        Fold file content (see :func:`rimmes.splits.make_folds`).
    subjects : tuple of str
        Sorted training subjects; their folds are looked up in ``folds``.
    design : Design
        Feature design.
    stage : Stage
        Stage to tune.
    alpha : float or None
        Class-weighting exponent.
    config : dict
        Method configuration.
    cache : TuningCache
        Shared validation scores.

    Returns
    -------
    Selection
        Best grid point by mean per-subject validation macro-F1, with ties
        broken by :func:`complexity` and grid order.
    """
    rows = []
    for validation in validation_folds(folds, subjects):
        training = tuple(sid for sid in subjects if sid not in validation)
        rows.extend(_score_fold(data, training, validation, design, stage, alpha, config, cache))
    points = parameter_grid(config)
    scores = tuple(mean_score(column) for column in zip(*rows, strict=True))
    best = min(range(len(points)), key=lambda i: (-scores[i], complexity(points[i]), i))
    return Selection(points[best], scores[best], scores)


def model_stages(
    design: Design, classes: int, config: Config
) -> tuple[tuple[tuple[int, ...], ...], tuple[Stage, ...]]:
    """Return the class groups and the stages of a design.

    Parameters
    ----------
    design : Design
        Feature design and training strategy.
    classes : int
        Number of classes.
    config : dict
        Method configuration (``hierarchy.groups``).

    Returns
    -------
    groups : tuple of tuple of int
        Class codes per group (empty unless ``method`` is ``hierarchy``).
    stages : tuple of Stage
        One stage, or the group stage followed by one stage per group.

    Raises
    ------
    ValueError
        If the groups do not cover every class exactly once.
    """
    if design.method != "hierarchy":
        return (), (Stage("classes", tuple(range(classes)), classes),)
    groups = tuple(tuple(group) for group in config["hierarchical"]["groups"])
    if sorted(c for group in groups for c in group) != list(range(classes)):
        raise ValueError("the hierarchy groups must cover every class exactly once")
    group_by_class = {c: number for number, group in enumerate(groups) for c in group}
    gate = Stage("group", tuple(group_by_class[c] for c in range(classes)), len(groups))
    specialists = tuple(
        Stage(
            f"group_{number}",
            tuple(group.index(c) if c in group else -1 for c in range(classes)),
            len(group),
        )
        for number, group in enumerate(groups)
    )
    return groups, (gate, *specialists)


def fit_base_model(
    data: Mapping[str, SubjectData],
    folds: Mapping[str, Any],
    subjects: Iterable[str],
    config: Config,
    design: Design,
    cache: TuningCache,
) -> BaseModel:
    """Tune and train a base model on a set of training subjects.

    For ``weighted`` the class-weighting exponent is tuned together with the
    hyperparameters (best score, then the smaller exponent, then
    :func:`complexity`). The final boosters are trained on all training
    subjects with the selected settings.

    Parameters
    ----------
    data : mapping of str to SubjectData
        Subjects (must contain the training subjects).
    folds : mapping
        Fold file content.
    subjects : iterable of str
        Training subjects.
    config : dict
        Method configuration.
    design : Design
        Feature design and training strategy.
    cache : TuningCache
        Shared validation scores.

    Returns
    -------
    BaseModel
        Trained base model.

    Raises
    ------
    ValueError
        If the training strategy is unknown.
    """
    subjects = tuple(sorted(subjects))
    cache.check(data, config)
    classes = len(config["data"]["classes"])
    groups, stages = model_stages(design, classes, config)
    if design.method not in TRAINING_METHODS:
        raise ValueError(f"unknown training strategy: {design.method}")
    alpha = None
    if design.method == "weighted":
        candidates = config["class_weighting"]["alpha"]
        choices = [
            select_parameters(data, folds, subjects, design, stages[0], a, config, cache)
            for a in candidates
        ]
        best = min(
            range(len(choices)),
            key=lambda i: (-choices[i].score, candidates[i], complexity(choices[i].parameters), i),
        )
        alpha, selections = candidates[best], (choices[best],)
    else:
        selections = tuple(
            select_parameters(data, folds, subjects, design, stage, None, config, cache)
            for stage in stages
        )
    boosters = []
    for stage, selection in zip(stages, selections, strict=True):
        x, y, _ = pack_subjects(data, subjects, design, stage)
        weights = class_weights(y, alpha, stage.classes) if alpha is not None else None
        boosters.append(fit_xgboost(x, y, selection.parameters, config, stage.classes, weights))
    return BaseModel(
        design,
        tuple(boosters),
        selections,
        groups,
        classes,
        alpha,
        config["xgboost"]["fixed"]["nthread"],
    )


@dataclass(frozen=True)
class Prediction:
    """Outputs of a scheme for one subject.

    Attributes
    ----------
    labels : numpy.ndarray of int64, shape (w,)
        Predicted label (class code) per window.
    probability : numpy.ndarray, shape (w, 6), or None
        Class probabilities (None for majority voting).
    state : dict of str to numpy.ndarray
        Internal state after each output: ``posterior`` and ``forecast``
        (HMM), ``queue`` (voting) or ``stack_inputs`` (learned correction).
    group_labels : numpy.ndarray of int64, shape (w,), or None
        First-stage group output of a hierarchical classifier.
    group_probability : numpy.ndarray, shape (w, 2), or None
        First-stage group probabilities.
    """

    labels: np.ndarray
    probability: np.ndarray | None
    state: dict[str, np.ndarray]
    group_labels: np.ndarray | None = None
    group_probability: np.ndarray | None = None

    def take(self, rows: np.ndarray) -> Prediction:
        """Return the outputs of the given windows.

        Parameters
        ----------
        rows : numpy.ndarray of int
            Window indices.

        Returns
        -------
        Prediction
            The selected rows of every array.
        """
        return Prediction(
            self.labels[rows],
            None if self.probability is None else self.probability[rows],
            {name: values[rows] for name, values in self.state.items()},
            None if self.group_labels is None else self.group_labels[rows],
            None if self.group_probability is None else self.group_probability[rows],
        )


@dataclass(frozen=True)
class SchemeModel:
    """A base model with an optional post-processor.

    Attributes
    ----------
    base_model : BaseModel
        Trained base model.
    postprocessor : str or None
        One of :data:`POSTPROCESSORS`, or None for the base model alone.
    hmm : HMM, optional
        Parameters for HMM forward filtering (``hmm``) and the HMM without
        prior division (``hmm_no_prior``).
    k : int, optional
        Queue length for majority voting (``majority_voting``).
    stack : Stack, optional
        Fitted learned output correction (``learned_correction``).
    history : int
        Number of earlier outputs used by ``learned_correction``.
    c_value : float, optional
        Selected regularization of ``learned_correction``.
    probability_source : object, optional
        Held-out probabilities used to fit ``majority_voting`` or
        ``learned_correction`` in a combination.
    """

    base_model: BaseModel
    postprocessor: str | None = None
    hmm: HMM | None = None
    k: int | None = None
    stack: Stack | None = None
    history: int = 0
    c_value: float | None = None
    probability_source: Any = None


def apply_postprocessor(
    model: SchemeModel,
    subject: SubjectData,
    probability: np.ndarray,
    group_probability: np.ndarray | None = None,
) -> Prediction:
    """Turn base-model probabilities into the outputs of a scheme.

    Parameters
    ----------
    model : SchemeModel
        Scheme model.
    subject : SubjectData
        Subject (its state chains are used).
    probability : numpy.ndarray, shape (w, c)
        Base-model probabilities of every window of the subject.
    group_probability : numpy.ndarray, shape (w, g), optional
        First-stage group probabilities of a hierarchical classifier.

    Returns
    -------
    Prediction
        Labels are the argmax of the (post-processed) probabilities, or the
        voted classes for ``majority_voting``.

    Raises
    ------
    ValueError
        If the post-processor is unknown.
    """
    chains = subject.windows.chains
    groups = None if group_probability is None else group_probability.argmax(axis=1)
    state: dict[str, np.ndarray] = {}
    if model.postprocessor in ("hmm", "hmm_no_prior"):
        probability, forecast = hmm_forward_filter(
            probability,
            model.hmm,
            chains,
            divide_prior=model.postprocessor == "hmm",
        )
        state = {"posterior": probability, "forecast": forecast}
    elif model.postprocessor == "majority_voting":
        labels, queue = majority_vote(probability, chains, model.k)
        return Prediction(labels, None, {"queue": queue}, groups, group_probability)
    elif model.postprocessor == "learned_correction":
        inputs = stack_features(probability, chains, model.history)
        probability = model.stack.predict(inputs)
        state = {"stack_inputs": inputs}
    elif model.postprocessor is not None:
        raise ValueError(f"unknown post-processor: {model.postprocessor}")
    return Prediction(probability.argmax(axis=1), probability, state, groups, group_probability)


def predict_scheme(
    model: SchemeModel, subject: SubjectData, *, rows: np.ndarray | None = None
) -> Prediction:
    """Predict the outputs of a scheme for a subject.

    Post-processing always runs over the whole recording, so that every
    output carries its full causal history; ``rows`` then selects outputs.

    Parameters
    ----------
    model : SchemeModel
        Scheme model.
    subject : SubjectData
        Subject.
    rows : numpy.ndarray of int, optional
        Restrict the returned outputs to these windows.

    Returns
    -------
    Prediction
        Outputs of the scheme.
    """
    if model.postprocessor is None and rows is not None:
        p, group = model.base_model.predict(subject, rows=rows)
        return apply_postprocessor(model, subject, p, group)
    p, group = model.base_model.predict(subject)
    output = apply_postprocessor(model, subject, p, group)
    return output if rows is None else output.take(rows)
