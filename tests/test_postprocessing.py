import numpy as np
import pytest

from rimmes.postprocessing import (
    HMM,
    class_weights,
    hmm_forward_filter,
    majority_vote,
    reset_points,
    stack_features,
)


def random_probabilities(n, classes=3, seed=0):
    return np.random.default_rng(seed).dirichlet(np.ones(classes), size=n)


def test_reset_points():
    np.testing.assert_array_equal(reset_points([4, 4, 5, 5, 4]), [True, False, True, False, True])
    assert reset_points([]).shape == (0,)


def test_forward_filter_is_causal_and_restarts():
    p = random_probabilities(40)
    chains = np.repeat([0, 1], 20)
    model = HMM(
        np.array([0.5, 0.3, 0.2]), np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.1, 0.8]])
    )
    for divide in (True, False):
        posterior, forecast = hmm_forward_filter(p, model, chains, divide_prior=divide)
        np.testing.assert_allclose(posterior.sum(axis=1), 1)
        exact = p / p.sum(axis=1, keepdims=True)
        assert posterior[0].tobytes() == exact[0].tobytes()
        assert posterior[20].tobytes() == exact[20].tobytes()  # chain restart
        for n in (1, 7, 25):
            prefix, _ = hmm_forward_filter(p[:n], model, chains[:n], divide_prior=divide)
            assert prefix.tobytes() == posterior[:n].tobytes()
        expected = forecast[1] * (exact[1] / model.prior if divide else exact[1])
        np.testing.assert_allclose(posterior[1], expected / expected.sum())


def test_forward_filter_rejects_invalid_probabilities():
    model = HMM(np.full(3, 1 / 3), np.full((3, 3), 1 / 3))
    with pytest.raises(ValueError):
        hmm_forward_filter(-np.ones((2, 3)), model, [0, 0], divide_prior=True)
    with pytest.raises(ValueError):
        hmm_forward_filter(random_probabilities(3), model, [0, 0], divide_prior=True)


def test_majority_vote_tie_rules():
    # argmax sequence 0, 1, 1, 0, 2 with k = 2
    p = np.array(
        [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1], [0.5, 0.4, 0.1], [0.1, 0.1, 0.8]]
    )
    labels, queue = majority_vote(p, np.zeros(5), 2)
    # row 1: tie {0, 1}, previous output 0 is kept; row 3: tie {0, 1}, previous 1 kept;
    # row 4: tie {0, 2}, previous 1 not tied -> highest current probability (2)
    assert labels.tolist() == [0, 0, 1, 1, 2]
    assert queue[0].tolist() == [0, -1]
    labels, _ = majority_vote(p, np.array([0, 0, 1, 1, 1]), 3)
    assert labels[2] == 1  # the queue is emptied at the chain start


def test_stack_features_padding():
    p = random_probabilities(5)
    x = stack_features(p, np.array([0, 0, 0, 1, 1]), 2)
    assert x.shape == (5, 3 * 3 + 1)
    np.testing.assert_array_equal(x[:, -1], [0, 1, 2, 0, 1])
    np.testing.assert_array_equal(x[3, 3:9], np.full(6, 1 / 3))
    np.testing.assert_array_equal(x[4, 3:6], p[3])
    assert stack_features(p, np.zeros(5), 0) is not None


def test_class_weights_mean_one():
    labels = np.array([0, 0, 0, 1, 2, 2])
    weights = class_weights(labels, 1, 3)
    assert weights.mean() == pytest.approx(1)
    assert weights[3] > weights[4] > weights[0]
    with pytest.raises(ValueError):
        class_weights(labels, 1, 4)
