import math

import numpy as np
import pytest

from rimmes.statistics import (
    bootstrap_detection,
    bootstrap_draws,
    percentile_interval,
    pooled_detection,
    safe_difference,
)


def test_percentile_interval():
    values = np.arange(101, dtype=float)
    assert percentile_interval(values, 0.9) == pytest.approx([5.0, 95.0])
    assert percentile_interval([np.nan, np.nan], 0.95) is None
    infinite = np.r_[np.zeros(50), np.full(50, np.inf)]
    assert percentile_interval(infinite, 0.95) == [0.0, math.inf]
    opposite = np.r_[np.full(50, -np.inf), np.full(50, np.inf)]
    assert percentile_interval(opposite, 0.0) == [None, None]


def test_safe_difference():
    assert safe_difference(None, 1.0) is None
    assert safe_difference(math.inf, math.inf) is None
    assert safe_difference(math.inf, 1.0) == math.inf
    assert safe_difference(3.0, 1.0) == 2.0


def test_bootstrap_draws_are_reproducible():
    draws, multiplicity = bootstrap_draws(5, 100, 2026)
    again, _ = bootstrap_draws(5, 100, 2026)
    np.testing.assert_array_equal(draws, again)
    np.testing.assert_array_equal(multiplicity.sum(axis=1), np.full(100, 5))


def _rows(delays):
    return {
        sid: {"events": [{"observable": True, "delay_ns": value} for value in values]}
        for sid, values in delays.items()
    }


def test_pooled_detection_and_its_bootstrap():
    rows = _rows({"a": [1e9, math.inf], "b": [3e9], "c": []})
    pooled = pooled_detection(rows)
    assert pooled["delay_median_seconds"] == 3
    assert pooled["missed_detection_rate"] == pytest.approx(1 / 3)
    assert (pooled["scored_changes"], pooled["missed_changes"], pooled["n_subjects"]) == (3, 1, 2)
    multiplicity = np.array([[1, 1, 1], [0, 3, 0], [0, 0, 3], [2, 0, 1]])
    medians, missed = bootstrap_detection(rows, multiplicity)
    assert medians[0] == 3 and missed[0] == pytest.approx(1 / 3)
    assert medians[1] == 3 and missed[1] == 0
    assert np.isnan(medians[2]) and np.isnan(missed[2])
    assert medians[3] == math.inf and missed[3] == pytest.approx(0.5)


def test_exact_difference_matches_float_formulas():
    from fractions import Fraction

    from rimmes.compare_classifiers import exact_confusion_macro_f1, exact_difference
    from rimmes.metrics import classification_scores
    from rimmes.statistics import bootstrap_draws

    matrix = np.array([[5, 1, 0], [2, 3, 0], [0, 0, 0]])
    assert float(exact_confusion_macro_f1(matrix)) == pytest.approx(
        classification_scores(np.pad(matrix, ((0, 3), (0, 3))))["macro_f1"]
    )
    subjects = ("A", "B", "C", "D")
    candidate = {s: Fraction(i + 3, 10) for i, s in enumerate(subjects)}
    baseline = {s: Fraction(4, 10) for s in subjects}
    draws, multiplicity = bootstrap_draws(len(subjects), 200, 7)
    result = exact_difference(candidate, baseline, subjects, multiplicity, 0.95)
    values = np.array([-0.1, 0.0, 0.1, 0.2])
    assert result["delta"] == pytest.approx(values.mean())
    assert (result["improved"], result["declined"], result["unchanged"]) == (2, 1, 1)
    low, high = result["ci95"]
    means = values[draws].mean(axis=1)
    assert low == pytest.approx(np.percentile(means, 2.5))
    assert high == pytest.approx(np.percentile(means, 97.5))


def test_subject_mean_summations():
    from rimmes.compare_classifiers import resampled_means, subject_mean
    from rimmes.statistics import bootstrap_draws

    _, multiplicity = bootstrap_draws(9, 20, 2026)
    values = np.random.default_rng(0).random(9)
    values[4] = np.nan
    plain = subject_mean(values, multiplicity, "plain")
    weighted = subject_mean(values, multiplicity, "weighted")
    # same mean up to the last bit; each summation is reproduced exactly
    assert plain == float(np.mean(values[~np.isnan(values)]))
    assert weighted == float(resampled_means(values, multiplicity)[0])
    assert plain == pytest.approx(weighted, rel=1e-15, abs=0)
    differ = np.random.default_rng(0).random((200, 8))
    _, eight = bootstrap_draws(8, 20, 2026)
    assert any(
        subject_mean(v, eight, "plain") != subject_mean(v, eight, "weighted") for v in differ
    )
    empty = np.full(9, np.nan)
    assert subject_mean(empty, multiplicity, "plain") is None
    assert subject_mean(empty, multiplicity, "weighted") is None
    with pytest.raises(ValueError, match="unknown summation"):
        subject_mean(values, multiplicity, "sum")


def test_comparison_file_lists_missing_settings(tmp_path):
    import yaml

    from rimmes.compare_classifiers import Comparison
    from rimmes.config import DEFAULT_CONFIG, Paths

    settings = yaml.safe_load((DEFAULT_CONFIG.parent / "classifier_selection.yaml").read_text())
    del settings["report"]["subject_mean"]
    path = tmp_path / "comparison.yaml"
    path.write_text(yaml.safe_dump(settings))
    paths = Paths(tmp_path, tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError, match=r"lacks report\.subject_mean.*plain"):
        Comparison.open({}, path, paths)
