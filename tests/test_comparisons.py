"""Classifier comparison and stage 1 on synthetic subjects (slow; run with ``pytest -m slow``)."""

import copy
import json

import numpy as np
import pytest
import yaml

from rimmes.compare_classifiers import CLASSIFIERS, Comparison
from rimmes.config import DEFAULT_CONFIG, Paths
from rimmes.data import manifest_text
from rimmes.io import write_json, write_text
from rimmes.models import predict_scheme
from rimmes.stage1 import Stage1
from rimmes.synthetic import make_subject

pytestmark = pytest.mark.slow
IDS = tuple(f"S{n:03d}" for n in range(101, 109))
EXTRA = "S109"
TINY = {
    "logistic_regression": {"C": [0.1, 10]},
    "rbf_svm": {"C": [1], "gamma": ["scale"]},
    "random_forest": {
        "max_depth": [5],
        "min_samples_leaf": [1],
        "max_features": ["sqrt"],
        "n_estimators": [3, 6],
    },
    "cnn": {"channels": [4], "kernel": [3]},
    "lstm": {"hidden": [4], "layers": [1]},
    "gru": {"hidden": [4], "layers": [1]},
}


@pytest.fixture(scope="module")
def setting(tmp_path_factory, cpu_config):
    config = copy.deepcopy(cpu_config)
    config["classifiers"]["grids"].update(TINY)
    config["classifiers"]["deep"].update(device="cpu", max_epochs=3, patience=1)
    root = tmp_path_factory.mktemp("comparison")
    data, splits = root / "harth", root / "splits"
    data.mkdir()
    for number, sid in enumerate((*IDS, EXTRA)):
        make_subject(data / f"{sid}.csv", number, config)
    write_json(splits / "eight_subjects.json", {"schema": 1, "seed": 2026, "subjects": list(IDS)})
    # The manifest lists the whole development set; the eight subjects are a part of it.
    write_text(splits / "development.sha256", manifest_text(data, (*IDS, EXTRA)))
    return config, Paths(data, root / "har70plus", root / "results", splits)


@pytest.mark.parametrize("batch", [None, 16])
def test_comparison_runs_and_audits(setting, tmp_path, batch):
    config, paths = setting
    settings = yaml.safe_load((DEFAULT_CONFIG.parent / "classifier_selection.yaml").read_text())
    settings.update(name=f"selection_{batch}", inference_batch=batch, audit=batch is not None)
    settings["threads"] = 1
    settings["report"]["tie_margin"] = 0.01
    # the second run also checks the native XGBoost output and the differences from XGBoost
    settings["report"]["comparisons"] = batch is not None
    settings["xgboost_probability"] = "normalized" if batch is None else "native"
    path = tmp_path / "comparison.yaml"
    path.write_text(yaml.safe_dump(settings))
    comparison = Comparison.open(config, path, paths)
    for classifier in CLASSIFIERS:
        for sid in IDS:
            artifact = comparison.fold(classifier, sid)
            if batch is not None:
                assert artifact["audit"]["checked"] > 0
    report = comparison.aggregate()
    assert sorted(report["ranking"]) == sorted(CLASSIFIERS)
    if batch is None:
        assert "comparisons" not in report
        assert comparison.fold("xgboost", IDS[0])["probability"][2026].dtype == np.float64
    else:
        assert set(report["comparisons"]) == set(CLASSIFIERS) - {"xgboost"}
        assert comparison.fold("xgboost", IDS[0])["probability"][2026].dtype == np.float32
    assert report["ranking"][0] not in report["tied_with_best"]
    assert set(report["tied_with_best"]) <= set(report["ranking"][1:])
    assert sum(map(sum, report["xgboost_details"]["pooled_confusion"])) > 0
    text = (comparison.root / "report" / f"selection_{batch}_report.md").read_text("utf-8")
    assert text.startswith("# Base classifier selection")


def test_stage1_runs(setting):
    config, paths = setting
    stage = Stage1.open(config, paths)
    for scheme in ("xgboost", "multiscale"):
        for sid in IDS:
            assert stage.fold(scheme, sid)["audit"]["checked"] > 0
    report = stage.aggregate()
    assert set(report["comparisons"]) == {"multiscale_vs_xgboost", "hmm_vs_xgboost"}
    saved = json.loads((stage.root / "report" / "stage1_report.json").read_text("utf-8"))
    assert saved["subjects"] == list(IDS)
    # the stage-1 models predict selected windows like the whole recording
    _, model = stage.fold("multiscale", IDS[0])["result"]["multiscale"]
    _, subject = stage.read(IDS[0])
    rows = np.arange(0, len(subject.windows.end_ns), 7)
    full = predict_scheme(model, subject)
    part = predict_scheme(model, subject, rows=rows)
    assert part.probability.dtype == np.float64
    np.testing.assert_array_equal(part.labels, full.labels[rows])
    np.testing.assert_allclose(part.probability, full.probability[rows], rtol=0, atol=1e-12)
