import json
import math

import pytest

from rimmes.config import STAGE2_SELECTION
from rimmes.selection import choose_combination, choose_final, speed_qualified
from rimmes.stage3 import check_stage2_selection


def report(f1, transitions, delay, missed, improved, config):
    names = ["xgboost", *config["selection"]["main_schemes"], "combination"]
    schemes = {
        name: {
            "subject_mean": {
                "macro_f1": {"value": f1.get(name, 0.70)},
                "spurious_transitions_per_hour": {"value": transitions.get(name, 10.0)},
            },
            "detection": {
                "delay_median_seconds": delay.get(name, 4.0),
                "missed_detection_rate": missed.get(name, 0.1),
            },
        }
        for name in names
    }
    comparisons = {name: {"macro_f1": {"improved": improved.get(name, 10)}} for name in names[1:]}
    return {
        "schemes": schemes,
        "comparisons": comparisons,
        "combination_modules": ["hmm", "multiscale"],
    }


def test_speed_constraint(config):
    assert speed_qualified(6.0, 4.0, config)
    assert not speed_qualified(6.5, 4.0, config)
    assert not speed_qualified(math.inf, 4.0, config)


def test_combination_rule(config):
    value = report(
        {
            "hmm": 0.72,
            "hmm_no_prior": 0.71,
            "multiscale": 0.73,
            "gait_periodicity": 0.71,
            "class_weighting": 0.72,
        },
        {"hmm": 5.0, "hmm_no_prior": 6.0},
        {"hmm_no_prior": 7.0},
        {},
        {"multiscale": 15, "gait_periodicity": 11, "class_weighting": 13},
        config,
    )
    # HMM without prior division is too slow, gait-periodicity improves too few subjects
    assert choose_combination(value, config) == ["hmm", "multiscale", "class_weighting"]


def test_final_rule_prefers_fewer_methods_among_ties(config):
    value = report({"combination": 0.75, "multiscale": 0.748, "hmm": 0.70}, {}, {}, {}, {}, config)
    chosen = choose_final(value, config)
    assert chosen["tied"] == ["multiscale", "combination"] and chosen["scheme"] == "multiscale"
    value["schemes"]["xgboost"]["detection"]["delay_median_seconds"] = math.inf
    assert choose_final(value, config)["scheme"] == "xgboost"


def test_stage3_checks_the_stage2_record(tmp_path, config):
    content = STAGE2_SELECTION.read_bytes()
    record = json.loads(content)
    stage2 = tmp_path / "stage2"
    # no stage-2 output yet
    assert check_stage2_selection(content, "record", stage2, config) == record
    stage2.mkdir()
    report = {
        "final_selection": dict(record["final_selection"]),
        "combination_modules": list(record["combination_methods"]),
    }
    (stage2 / "development_report.json").write_text(json.dumps(report), "utf-8")
    check_stage2_selection(content, "record", stage2, config)
    for key, value in (("scheme", "hmm"), ("eligible", ["hmm"]), ("tied", ["combination"])):
        changed = dict(report, final_selection={**report["final_selection"], key: value})
        (stage2 / "development_report.json").write_text(json.dumps(changed), "utf-8")
        with pytest.raises(ValueError, match="disagrees"):
            check_stage2_selection(content, "record", stage2, config)
    changed = dict(report, combination_modules=["multiscale", "hmm"])
    (stage2 / "development_report.json").write_text(json.dumps(changed), "utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        check_stage2_selection(content, "record", stage2, config)
    other = json.dumps(dict(record, combination_methods=["hmm"])).encode()
    with pytest.raises(ValueError, match="implements"):
        check_stage2_selection(other, "record", tmp_path / "none", config)
    selection = record["final_selection"]
    for broken in (
        dict(record, schema=2),
        dict(record, schema=True),
        dict(record, schema=1.0),
        dict(record, final_selection={**selection, "eligible": []}),
        dict(record, final_selection={**selection, "tied": ["unknown"]}),
        dict(record, final_selection={**selection, "tied": ["hmm", "hmm", "combination"]}),
        dict(record, final_selection={**selection, "eligible": "combination"}),
        dict(record, combination_methods=["hmm", "multiscale", "hmm"]),
        dict(record, combination_methods="hmm"),
        dict(record, final_selection=None),
        [record],
        *(
            dict(
                record,
                final_selection={
                    **selection,
                    "eligible": [*selection["eligible"], name],
                    "tied": [*selection["tied"], name],
                },
            )
            for name in ("unknown", "", " ")
        ),
        dict(record, combination_methods=["hmm", "combination"]),
    ):
        with pytest.raises(ValueError, match="not a valid record"):
            check_stage2_selection(json.dumps(broken).encode(), "record", tmp_path / "none", config)


def final_test_setting(tmp_path):
    from rimmes.config import Paths
    from rimmes.io import write_json, write_text
    from rimmes.splits import final_folds

    development = [f"S{n:03d}" for n in range(201, 223)]
    test = [f"S{n:03d}" for n in range(301, 310)]
    splits = tmp_path / "splits"
    write_json(splits / "split.json", {"schema": 1, "development": development, "test": test})
    write_json(splits / "final_folds.json", final_folds(development, 5))
    write_text(splits / "development.sha256", "")
    write_text(splits / "test.sha256", "")
    return Paths(tmp_path / "harth", tmp_path / "har70plus", tmp_path / "results", splits)


def test_stored_models_are_not_reused_under_another_stage2_outcome(tmp_path, config):
    from rimmes.io import load_artifact, save_artifact, write_json
    from rimmes.stage3 import FinalTest
    from rimmes.stage4 import ExternalValidation

    paths = final_test_setting(tmp_path)
    final = FinalTest.open(config, paths)  # no stage-2 output
    # stored models (a stand-in object behind the real header) exist before the conflict
    save_artifact(final.models_path(), final.header("train"), {"models": "stored"})
    record = json.loads(STAGE2_SELECTION.read_text("utf-8"))
    report = {
        "final_selection": dict(record["final_selection"]),
        "combination_modules": list(record["combination_methods"]),
    }
    stage2 = tmp_path / "results" / "stage2"
    conflicts = [
        {**report, "final_selection": {**report["final_selection"], key: value}}
        for key, value in (("scheme", "hmm"), ("eligible", ["hmm"]), ("tied", ["combination"]))
    ]
    conflicts.append({**report, "combination_modules": ["multiscale", "hmm"]})
    for conflict in conflicts:
        write_json(stage2 / "development_report.json", conflict)
        # every step of stages 3 and 4 opens the final test first
        with pytest.raises(ValueError, match="disagrees"):
            FinalTest.open(config, paths)
        with pytest.raises(ValueError, match="disagrees"):
            ExternalValidation.open(config, paths)
    write_json(stage2 / "development_report.json", report)
    reopened = FinalTest.open(config, paths)
    assert load_artifact(reopened.models_path(), reopened.header("train")) == {"models": "stored"}


def test_record_is_read_once(tmp_path, config, monkeypatch):
    import hashlib

    import rimmes.stage3
    from rimmes.io import read_json
    from rimmes.stage3 import FinalTest

    paths = final_test_setting(tmp_path)
    copy = tmp_path / "stage2_selection.json"
    original = STAGE2_SELECTION.read_bytes()
    copy.write_bytes(original)
    monkeypatch.setattr(rimmes.stage3, "STAGE2_SELECTION", copy)
    changed = json.loads(original)
    changed["final_selection"]["scheme"] = "hmm"

    def train_final(data, folds, config):
        copy.write_text(json.dumps(changed), "utf-8")  # the record is replaced during training
        return {"trained": sorted(data)}

    # train() runs without data: the manifest check, the reader and the training are stand-ins
    monkeypatch.setattr(rimmes.stage3, "verify_manifest", lambda *args, **kwargs: None)
    monkeypatch.setattr(rimmes.stage3, "read_subject", lambda *args: (None, None))
    monkeypatch.setattr(rimmes.stage3, "train_final", train_final)
    final = FinalTest.open(config, paths)
    assert final.train() == {"trained": sorted(final.split["development"])}
    digest = hashlib.sha256(original).hexdigest()
    with final.models_path().open("rb") as stream:
        header = json.loads(stream.readline())
    assert header["inputs"]["stage2_selection_sha256"] == digest
    assert read_json(copy)["final_selection"]["scheme"] == "hmm"
    with pytest.raises(ValueError, match="implements"):
        FinalTest.open(config, paths)  # the replaced record is refused at the next step
