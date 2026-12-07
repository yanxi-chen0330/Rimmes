"""Causal post-processing of the base model's class probabilities.

Every function processes the outputs of one subject in time order and uses only
the current and earlier outputs of the same state chain. A state chain restarts
at a physical break or after a missing window (see :mod:`rimmes.data`); at a
restart all history is discarded.

Three post-processors are provided:

* **HMM forward filtering** (:func:`hmm_forward_filter`): the forward
  recursion of a hidden Markov model whose transition matrix and class prior
  are estimated from training labels. With ``divide_prior=True`` the emission
  is the scaled likelihood ``p / prior`` (``hmm``); with ``divide_prior=False``
  the posterior ``p`` is used directly as the emission (``hmm_no_prior``).
* **Past-only majority voting** (:func:`majority_vote`).
* **Learned output correction** (:func:`stack_features` and
  :func:`fit_stack`): multinomial logistic regression on the current and
  recent probability vectors.

:func:`class_weights` gives the per-window weights of the class-weighting
training strategy (class weighting).
"""

from __future__ import annotations

import warnings
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .config import Config
from .data import Windows


@dataclass(frozen=True)
class HMM:
    """Parameters of the hidden Markov model used for forward filtering.

    Attributes
    ----------
    prior : numpy.ndarray of float64, shape (c,)
        Class prior; sums to 1.
    transition : numpy.ndarray of float64, shape (c, c)
        Row-stochastic transition matrix; ``transition[i, j]`` is the
        probability of class ``j`` at the next output given class ``i`` now.
    """

    prior: np.ndarray
    transition: np.ndarray


def reset_points(chains: np.ndarray) -> np.ndarray:
    """Mark the rows at which a state chain starts.

    Parameters
    ----------
    chains : array_like of int, shape (n,)
        State-chain identifier of each output, in time order.

    Returns
    -------
    numpy.ndarray of bool, shape (n,)
        True at the first row and wherever the chain identifier changes.
    """
    chains = np.asarray(chains)
    if len(chains) == 0:
        return np.empty(0, dtype=bool)
    return np.r_[True, chains[1:] != chains[:-1]]


def class_weights(labels: np.ndarray, alpha: float, classes: int) -> np.ndarray:
    """Return per-window weights that up-weight rare classes (class weighting).

    With class frequencies ``f_k`` in ``labels``, training window ``i`` of class
    ``y_i`` gets the weight ``f_{y_i} ** (-alpha)``; the weights are then divided by
    their mean, so they average to 1.

    Parameters
    ----------
    labels : numpy.ndarray of int, shape (n,)
        Class codes of the training windows.
    alpha : float
        Weighting exponent; 0 gives equal weights, 1 gives inverse frequency.
    classes : int
        Number of classes.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
        Window weights with mean 1.

    Raises
    ------
    ValueError
        If a class does not occur in ``labels``.
    """
    counts = np.bincount(labels, minlength=classes)
    if np.any(counts == 0):
        raise ValueError("class weighting requires every class in the training labels")
    weights = (counts / counts.sum())[labels] ** (-alpha)
    return weights / weights.mean()


def fit_hmm(
    windows: Mapping[str, Windows],
    training: Iterable[str],
    classes: int,
    pseudocount: float,
    alpha: float | None = None,
) -> HMM:
    """Estimate the HMM prior and transition matrix from training labels.

    Only eligible windows are used. The prior is the class frequency of the
    eligible training windows. Transitions are counted over pairs of
    consecutive windows that are both eligible and belong to the same state
    chain; ``pseudocount`` is added to every cell (a Laplace pseudocount
    when it is 1) and each row is normalized to sum to 1.

    With ``alpha`` given (class weighting combined with filtering), the prior
    counts ``n_k`` are reweighted to ``n_k * prior_k ** (-alpha)`` and
    renormalized, matching the class weights of the base model.

    Parameters
    ----------
    windows : mapping of str to Windows
        Output grids by subject; must contain every training subject.
    training : iterable of str
        Training subjects.
    classes : int
        Number of classes.
    pseudocount : float
        Value added to every transition count.
    alpha : float, optional
        Class-weighting exponent of the base model, if any.

    Returns
    -------
    HMM
        Estimated prior and transition matrix (float64).

    Raises
    ------
    ValueError
        If a class has no eligible training window.
    """
    counts = np.zeros(classes, dtype=np.float64)
    transition = np.full((classes, classes), pseudocount, dtype=np.float64)
    for subject in training:
        grid = windows[subject]
        labels = grid.labels[grid.eligible]
        counts += np.bincount(labels, minlength=classes)
        eligible_pair = grid.eligible[:-1] & grid.eligible[1:]
        adjacent = eligible_pair & (grid.chains[:-1] == grid.chains[1:])
        np.add.at(transition, (grid.labels[:-1][adjacent], grid.labels[1:][adjacent]), 1)
    if np.any(counts == 0):
        raise ValueError("every class must occur in the eligible training windows")
    prior = counts / counts.sum()
    if alpha is not None:
        weighted_counts = counts * prior ** (-alpha)
        prior = weighted_counts / weighted_counts.sum()
    return HMM(prior, transition / transition.sum(axis=1, keepdims=True))


def normalize(probability: np.ndarray) -> np.ndarray:
    """Check a probability matrix and rescale each row to sum exactly to 1.

    Parameters
    ----------
    probability : array_like, shape (n, c)
        Class probabilities, one row per output.

    Returns
    -------
    numpy.ndarray of float64, shape (n, c)
        Rows divided by their sums.

    Raises
    ------
    ValueError
        If the matrix is not two-dimensional, contains negative or non-finite
        values.
    AssertionError
        If a row sum differs from 1 by more than ``rtol=1e-5, atol=1e-7``.
    """
    probability = np.asarray(probability, dtype=np.float64)
    if probability.ndim != 2 or not np.isfinite(probability).all() or np.any(probability < 0):
        raise ValueError("probabilities must be a finite, non-negative two-dimensional array")
    totals = probability.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(totals, 1, rtol=1e-5, atol=1e-7)
    return probability / totals


def hmm_forward_filter(
    probability: np.ndarray,
    model: HMM,
    chains: np.ndarray,
    *,
    divide_prior: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the HMM forward recursion along each state chain.

    Let ``p_t`` be the base model's probability vector at output ``t`` and
    ``A`` the transition matrix. The emission is ``e_t = p_t / prior`` if
    ``divide_prior`` is true (scaled likelihood) and ``e_t = p_t`` otherwise.
    At the first output of a chain the filtered posterior is ``p_t`` itself.
    At every later output of the chain

    ``forecast_t = posterior_{t-1} @ A``,
    ``posterior_t = forecast_t * e_t / sum(forecast_t * e_t)``.

    Only past and current outputs are used, so the result at ``t`` does not
    change when later outputs are appended.

    Parameters
    ----------
    probability : array_like, shape (n, c)
        Base-model probabilities in time order.
    model : HMM
        Prior and transition matrix.
    chains : array_like of int, shape (n,)
        State-chain identifier of each output.
    divide_prior : bool
        Divide the probabilities by the class prior before using them as
        emissions.

    Returns
    -------
    posterior : numpy.ndarray of float64, shape (n, c)
        Filtered posterior at each output.
    forecast : numpy.ndarray of float64, shape (n, c)
        One-step prediction before the current emission; at a chain start it
        is the prior (``divide_prior=True``) or ``p_t`` (``divide_prior=False``).

    Raises
    ------
    ValueError
        If ``probability`` is not a valid probability matrix or the lengths of
        ``probability`` and ``chains`` differ.
    """
    p = normalize(probability)
    reset = reset_points(chains)
    if len(reset) != len(p):
        raise ValueError("probabilities and state chains must have the same length")
    posterior = np.empty_like(p)
    forecast = np.empty_like(p)
    emission = p / model.prior if divide_prior else p
    for row, likelihood in enumerate(emission):
        if reset[row]:
            forecast[row] = model.prior if divide_prior else p[row]
            # prior * (p / prior), renormalized, equals p algebraically; store p
            # itself so that ties between classes are kept exactly.
            posterior[row] = p[row]
        else:
            forecast[row] = posterior[row - 1] @ model.transition
            weighted = forecast[row] * likelihood
            posterior[row] = weighted / weighted.sum()
    return posterior, forecast


def majority_vote(
    probability: np.ndarray, chains: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Vote over the most recent ``k`` predicted labels of the same chain.

    The queue holds the argmax classes of the current output and up to
    ``k - 1`` earlier outputs of the same state chain; it is emptied at a chain
    start. The output is the most frequent class in the queue. Ties are broken
    in favour of the previous output if it is among the tied classes, and
    otherwise in favour of the tied class with the highest current
    probability (the first such class if several are equal).

    Parameters
    ----------
    probability : numpy.ndarray, shape (n, c)
        Class probabilities in time order.
    chains : array_like of int, shape (n,)
        State-chain identifier of each output.
    k : int
        Queue length, at least 1.

    Returns
    -------
    labels : numpy.ndarray of int64, shape (n,)
        Voted class at each output.
    queue : numpy.ndarray of int64, shape (n, k)
        Queue content after each output (oldest first), padded with -1.

    Raises
    ------
    ValueError
        If ``k < 1`` or the lengths of ``probability`` and ``chains`` differ.
    """
    if k < 1 or len(probability) != len(chains):
        raise ValueError("invalid queue length or mismatched probabilities and state chains")
    source = probability.argmax(axis=1)
    output = np.empty(len(probability), dtype=np.int64)
    state = np.full((len(probability), k), -1, dtype=np.int64)
    queue: deque[int] = deque(maxlen=k)
    previous = -1
    for row, reset in enumerate(reset_points(chains)):
        if reset:
            queue.clear()
            previous = -1
        queue.append(int(source[row]))
        counts = np.bincount(queue, minlength=probability.shape[1])
        tied = np.flatnonzero(counts == counts.max())
        previous = previous if previous in tied else int(tied[probability[row, tied].argmax()])
        output[row] = previous
        state[row, : len(queue)] = queue
    return output, state


def stack_features(probability: np.ndarray, chains: np.ndarray, history: int) -> np.ndarray:
    """Build the inputs of the learned output correction.

    Row ``t`` contains the probability vectors ``p_t, p_{t-1}, ...,
    p_{t-history}`` followed by the number of available earlier outputs
    ``min(history, t - chain_start)``. Lags that reach before the start of the
    state chain are filled with the uniform value ``1 / c``.

    Parameters
    ----------
    probability : array_like, shape (n, c)
        Base-model probabilities in time order.
    chains : array_like of int, shape (n,)
        State-chain identifier of each output.
    history : int
        Number of earlier outputs to include (0 returns ``probability``).

    Returns
    -------
    numpy.ndarray of float64, shape (n, (history + 1) * c + 1)
        Stacked inputs, or the probabilities themselves if ``history`` is 0.

    Raises
    ------
    ValueError
        If ``history`` is negative, ``probability`` is not two-dimensional, or
        the lengths of ``probability`` and ``chains`` differ.
    """
    probability = np.asarray(probability, dtype=np.float64)
    if history < 0 or probability.ndim != 2 or len(probability) != len(chains):
        raise ValueError("invalid history length or mismatched probabilities and state chains")
    n, classes = probability.shape
    if history == 0:
        return probability
    out = np.full((n, (history + 1) * classes + 1), 1 / classes, dtype=np.float64)
    rows = np.arange(n)
    first = np.maximum.accumulate(np.where(reset_points(chains), rows, 0))
    available = np.minimum(rows - first, history)
    out[:, :classes] = probability
    for lag in range(1, history + 1):
        valid = available >= lag
        out[valid, lag * classes : (lag + 1) * classes] = probability[rows[valid] - lag]
    out[:, -1] = available
    return out


@dataclass(frozen=True)
class Stack:
    """Fitted multinomial logistic regression of the learned output correction.

    Attributes
    ----------
    coefficients : numpy.ndarray of float64, shape (c, d)
        One coefficient row per class.
    intercept : numpy.ndarray of float64, shape (c,)
        One intercept per class.
    """

    coefficients: np.ndarray
    intercept: np.ndarray

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return the corrected class probabilities.

        The score of class ``k`` is ``features @ coefficients[k] + intercept[k]``
        (each row summed in a fixed order, independent of the number of rows),
        and the probabilities are the softmax of the scores.

        Parameters
        ----------
        features : numpy.ndarray, shape (n, d)
            Output of :func:`stack_features`.

        Returns
        -------
        numpy.ndarray of float64, shape (n, c)
            Class probabilities.
        """
        # A fixed per-row summation order makes a truncated replay bit-identical
        # to the batch computation over the whole recording.
        score = np.column_stack(
            [
                np.sum(features * row, axis=1) + bias
                for row, bias in zip(self.coefficients, self.intercept, strict=True)
            ]
        )
        shifted = np.exp(score - score.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)


def fit_stack(
    features: np.ndarray,
    labels: np.ndarray,
    c_value: float,
    classes: int,
    config: Config,
) -> Stack:
    """Fit the learned output correction by L2-regularized logistic regression.

    Parameters
    ----------
    features : numpy.ndarray, shape (n, d)
        Output of :func:`stack_features` on held-out base-model probabilities.
    labels : numpy.ndarray of int, shape (n,)
        True labels (class codes); every class must occur.
    c_value : float
        Inverse regularization strength ``C``.
    classes : int
        Number of classes.
    config : dict
        The ``stack`` section of the method configuration (``max_iter``,
        ``tol``, ``seed``).

    Returns
    -------
    Stack
        Fitted coefficients and intercepts.

    Raises
    ------
    sklearn.exceptions.ConvergenceWarning
        Raised as an error if the solver does not converge.
    AssertionError
        If not every class occurs in ``labels``.
    """
    model = LogisticRegression(
        C=c_value,
        solver="lbfgs",
        max_iter=config["max_iter"],
        tol=config["tol"],
        random_state=config["seed"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features, labels)
    np.testing.assert_array_equal(model.classes_, np.arange(classes))
    return Stack(model.coef_, model.intercept_)
