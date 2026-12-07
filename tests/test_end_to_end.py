"""End-to-end runs on synthetic data (slow; run with ``pytest -m slow``)."""

import copy
import json
import os

import pytest

from rimmes.config import Paths
from rimmes.data import manifest_text
from rimmes.io import write_json, write_text
from rimmes.splits import final_folds
from rimmes.stage3 import FinalTest
from rimmes.stage4 import SUBJECTS as HAR70PLUS
from rimmes.stage4 import ExternalValidation
from rimmes.synthetic import make_external_subject, make_subject, run_synthetic

pytestmark = pytest.mark.slow
WORKERS = int(os.environ.get("RIMMES_TEST_WORKERS", "2"))


def test_synthetic_development_experiment(tmp_path, config):
    checks = run_synthetic(tmp_path, config, workers=WORKERS, quick=True)
    assert checks["resume_verified"] and checks["dependency_verified"]
    assert checks["isolated_probability_records"] > 0
    assert "combination" in checks["evaluated_schemes"]
    for tasks in checks["audits"].values():
        assert all(audit is None or audit["checked"] > 0 for audit in tasks.values())
    report = json.loads((tmp_path / "outputs" / "development_report.json").read_text("utf-8"))
    assert report["final_selection"]["scheme"] in report["schemes"]


def test_synthetic_final_and_external(tmp_path, cpu_config):
    config = copy.deepcopy(cpu_config)
    harth, external = tmp_path / "harth", tmp_path / "har70plus"
    harth.mkdir()
    external.mkdir()
    development = [f"S{n:03d}" for n in range(201, 223)]
    test = [f"S{n:03d}" for n in range(301, 310)]
    for index, sid in enumerate(development + test):
        make_subject(harth / f"{sid}.csv", index, config)
    short = copy.deepcopy(config)
    short["synthetic"]["activity_seconds"] = 6
    for sid in HAR70PLUS:
        make_external_subject(external / f"{sid}.csv", int(sid), short)
    splits = tmp_path / "splits"
    write_json(
        splits / "split.json", {"schema": 1, "seed": 0, "development": development, "test": test}
    )
    write_json(splits / "final_folds.json", final_folds(development, 5))
    write_text(splits / "development.sha256", manifest_text(harth, development))
    write_text(splits / "test.sha256", manifest_text(harth, test))
    write_text(splits / "har70plus.sha256", manifest_text(external, HAR70PLUS))
    paths = Paths(harth, external, tmp_path / "results", splits)
    final = FinalTest.open(config, paths)
    final.train()
    final.predict()
    report = final.report()
    assert set(report["schemes"]) == {"xgboost", "multiscale", "hmm", "combination"}
    assert (final.root / "report" / "final_report.md").read_text("utf-8").startswith("# HARTH")
    validation = ExternalValidation.open(config, paths)
    validation.predict()
    external_report = validation.report()
    assert external_report["subjects"] == list(HAR70PLUS)
    primary = external_report["comparisons"]["combination_vs_xgboost"]["macro_f1"]
    assert primary["n_subjects"] == len(HAR70PLUS) and len(primary["ci95"]) == 2
    markdown = (validation.root / "report" / "external_report.md").read_text("utf-8")
    assert markdown.startswith("# HAR70+")
