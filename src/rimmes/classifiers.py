"""Classical classifiers of the classifier comparisons.

All classical classifiers use the 80 base features of the current window and
only the eligible windows of the training subjects:

* multinomial logistic regression with L2 regularization (``C``) on
  standardized features (lbfgs);
* RBF support vector machine (``C``, ``gamma``) on standardized features; its
  one-vs-rest decision values are turned into probabilities by one sigmoid per
  class (Platt scaling), fitted on decision values of the training windows
  predicted by models trained without their subject (grouped
  ``calibration_folds``-fold cross-validation over the training subjects); the
  six sigmoid outputs are normalized to sum to 1;
* random forest (number of trees, maximum depth, minimum number of windows per
  leaf, candidate features per split) with a fixed seed.

XGBoost uses :func:`rimmes.models.fit_base_model` (see
:mod:`rimmes.compare_classifiers`).
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from scipy.special import log_expit, logsumexp
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .deep import normalize, padded, prediction_blocks

LOGISTIC, SVM, FOREST = "logistic_regression", "rbf_svm", "random_forest"
CLASSICAL = (LOGISTIC, SVM, FOREST)
"""Names of the classical classifiers."""


def grid(axes: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand grid axes into points (the last axis varies fastest).

    Parameters
    ----------
    axes : dict of str to list
        Values of each hyperparameter, in configuration order.

    Returns
    -------
    list of dict
        Grid points.
    """
    return [dict(zip(axes, values, strict=True)) for values in product(*axes.values())]


def complexity(classifier: str, point: dict[str, Any], axes: dict[str, list[Any]]) -> tuple:
    """Return the tie-breaking key of a classical grid point (simpler first).

    Logistic regression: smaller ``C``; SVM: smaller ``C``, then ``gamma`` in
    grid order; random forest: shallower trees (no limit counts as the
    deepest), fewer trees, more windows per leaf, then fewer candidate
    features (grid order).

    Parameters
    ----------
    classifier : str
        One of :data:`CLASSICAL`.
    point : dict
        Grid point.
    axes : dict
        Grid axes.

    Returns
    -------
    tuple
        Sort key.
    """
    if classifier == LOGISTIC:
        return (point["C"],)
    if classifier == SVM:
        return point["C"], axes["gamma"].index(point["gamma"])
    depth = point["max_depth"] if point["max_depth"] is not None else float("inf")
    return (
        depth,
        point["n_estimators"],
        -point["min_samples_leaf"],
        axes["max_features"].index(point["max_features"]),
    )


@dataclass
class Classical:
    """A fitted classical classifier.

    Attributes
    ----------
    estimator : object
        Fitted scikit-learn estimator.
    scaler : StandardScaler or None
        Standardization fitted on the training windows.
    sigmoid : tuple of numpy.ndarray or None
        SVM sigmoid slopes and intercepts, one per class.
    threads : int
        Number of threads for linear algebra.
    inference_batch : int or None
        Prediction in zero-padded blocks of this many windows of one state
        chain, or None for all windows at once.
    """

    estimator: Any
    scaler: StandardScaler | None
    sigmoid: tuple[np.ndarray, np.ndarray] | None
    threads: int
    inference_batch: int | None

    def _probability(self, x: np.ndarray) -> np.ndarray:
        if self.scaler is not None:
            x = self.scaler.transform(x)
        if self.sigmoid is None:
            return self.estimator.predict_proba(x)
        slope, intercept = self.sigmoid
        logits = log_expit(self.estimator.decision_function(x) * slope + intercept)
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))

    def predict(self, x: np.ndarray, chains: np.ndarray) -> np.ndarray:
        """Predict the class probabilities of every window.

        Parameters
        ----------
        x : numpy.ndarray of float32, shape (w, 80)
            Base features.
        chains : numpy.ndarray of int, shape (w,)
            State chains (used for the blocks of ``inference_batch``).

        Returns
        -------
        numpy.ndarray of float64, shape (w, 6)
            Probabilities normalized in float64.
        """
        with threadpool_limits(limits=self.threads):
            if self.inference_batch is None:
                return normalize(self._probability(x))
            size = self.inference_batch
            result = np.empty((len(x), 6), dtype=np.float64)
            for lo, hi in prediction_blocks(chains, size):
                result[lo:hi] = normalize(self._probability(padded(x[lo:hi], size))[: hi - lo])
            return result


def _scaled_svc(
    x: np.ndarray, y: np.ndarray, params: dict[str, Any], settings: dict[str, Any]
) -> tuple[StandardScaler, SVC]:
    scaler = StandardScaler().fit(x)
    svc = SVC(
        **params, kernel="rbf", decision_function_shape="ovr", cache_size=settings["cache_mb"]
    )
    svc.fit(scaler.transform(x), y)
    return scaler, svc


def fit_classical(
    classifier: str,
    params: dict[str, Any],
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    config: dict[str, Any],
    threads: int,
    inference_batch: int | None,
) -> Classical:
    """Fit one classical classifier.

    Parameters
    ----------
    classifier : str
        One of :data:`CLASSICAL`.
    params : dict
        Grid point.
    x : numpy.ndarray, shape (n, 80)
        Base features of the eligible training windows.
    y : numpy.ndarray of int, shape (n,)
        Labels.
    groups : numpy.ndarray of str, shape (n,)
        Subject of each window (SVM calibration folds).
    config : dict
        Method configuration (``classifiers`` section).
    threads : int
        Number of threads.
    inference_batch : int or None
        Prediction mode of the returned model (see :class:`Classical`).

    Returns
    -------
    Classical
        The fitted classifier.

    Raises
    ------
    ValueError
        If a calibration training split of the SVM lacks a class.
    """
    settings = config["classifiers"]
    classes = len(config["data"]["classes"])
    with threadpool_limits(limits=threads):
        if classifier == LOGISTIC:
            rules = settings["logistic_regression"]
            scaler = StandardScaler().fit(x)
            model = LogisticRegression(
                **params, solver=rules["solver"], max_iter=rules["max_iter"], tol=rules["tol"]
            ).fit(scaler.transform(x), y)
            return Classical(model, scaler, None, threads, inference_batch)
        if classifier == FOREST:
            model = RandomForestClassifier(**params, n_jobs=threads, random_state=settings["seed"])
            model.fit(x, y)
            # A single job keeps the order in which tree probabilities are summed fixed.
            model.n_jobs = 1
            return Classical(model, None, None, threads, inference_batch)
        rules = settings["rbf_svm"]
        decisions = np.empty((len(y), classes), dtype=np.float64)
        for fit, held in GroupKFold(n_splits=rules["calibration_folds"]).split(x, y, groups):
            if len(np.unique(y[fit])) != classes:
                raise ValueError("an SVM calibration training split lacks a class")
            # The decision values of a subject come from a model trained without it.
            scaler, svc = _scaled_svc(x[fit], y[fit], params, rules)
            decisions[held] = svc.decision_function(scaler.transform(x[held]))
        sigmoids = [
            LogisticRegression(
                C=np.inf,
                solver="lbfgs",
                max_iter=rules["sigmoid_max_iter"],
                tol=rules["sigmoid_tol"],
            ).fit(decisions[:, c : c + 1], y == c)
            for c in range(classes)
        ]
        slope = np.array([fitted.coef_[0, 0] for fitted in sigmoids])
        intercept = np.array([fitted.intercept_[0] for fitted in sigmoids])
        scaler, svc = _scaled_svc(x, y, params, rules)
        return Classical(svc, scaler, (slope, intercept), threads, inference_batch)


def forest_prefixes(
    points: list[dict[str, Any]],
    x: np.ndarray,
    y: np.ndarray,
    config: dict[str, Any],
    threads: int,
    inference_batch: int | None,
) -> Iterator[tuple[int, Classical]]:
    """Fit the random forests of a grid, sharing trees between tree counts.

    The forests that differ only in the number of trees are grown once with
    the largest number; a smaller forest is the prefix of its trees, which is
    identical to a forest fitted with that number (the trees are drawn in
    order from the same seed). The identity is checked for the smallest
    number of each group; if it fails, every forest of the group is fitted on
    its own.

    Parameters
    ----------
    points : list of dict
        Random-forest grid points.
    x, y : numpy.ndarray
        Training features and labels.
    config : dict
        Method configuration.
    threads : int
        Number of threads.
    inference_batch : int or None
        Prediction mode of the returned models.

    Yields
    ------
    tuple of (int, Classical)
        Grid index and forest.
    """
    groups: dict[tuple, list[int]] = {}
    for index, point in enumerate(points):
        key = tuple((k, v) for k, v in point.items() if k != "n_estimators")
        groups.setdefault(key, []).append(index)
    for indices in groups.values():
        indices.sort(key=lambda i: points[i]["n_estimators"])
        largest = fit_classical(
            FOREST, points[indices[-1]], x, y, np.empty(0), config, threads, inference_batch
        )
        smallest = fit_classical(
            FOREST, points[indices[0]], x, y, np.empty(0), config, threads, inference_batch
        )
        prefix = copy(largest.estimator)
        prefix.estimators_ = largest.estimator.estimators_[: points[indices[0]]["n_estimators"]]
        prefix.n_estimators = points[indices[0]]["n_estimators"]
        with threadpool_limits(limits=threads):
            shared = (
                prefix.predict_proba(x[:2000]).tobytes()
                == smallest.estimator.predict_proba(x[:2000]).tobytes()
            )
        for index in indices:
            trees = points[index]["n_estimators"]
            if index == indices[-1]:
                yield index, largest
            elif index == indices[0]:
                yield index, smallest
            elif shared:
                forest = copy(largest.estimator)
                forest.estimators_ = largest.estimator.estimators_[:trees]
                forest.n_estimators = trees
                yield index, Classical(forest, None, None, threads, inference_batch)
            else:
                yield (
                    index,
                    fit_classical(
                        FOREST, points[index], x, y, np.empty(0), config, threads, inference_batch
                    ),
                )
