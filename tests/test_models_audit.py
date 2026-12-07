import dataclasses

import numpy as np
import pytest

from conftest import SUBJECTS
from rimmes.audit import audit_subject
from rimmes.models import Design, SchemeModel, TuningCache, fit_base_model, predict_scheme
from rimmes.postprocessing import fit_hmm
from rimmes.splits import final_folds


@pytest.fixture(scope="module")
def trained(loaded, cpu_config):
    data = {sid: subject for sid, (_, subject) in loaded.items()}
    training = SUBJECTS[1:]
    folds = final_folds(training, 5)
    cache = TuningCache()
    xgboost = fit_base_model(data, folds, training, cpu_config, Design(), cache)
    multiscale = fit_base_model(data, folds, training, cpu_config, Design(("multiscale",)), cache)
    windows = {sid: subject.windows for sid, subject in data.items()}
    hmm = fit_hmm(windows, training, 6, cpu_config["hmm"]["pseudocount"])
    return data, {
        "xgboost": SchemeModel(xgboost),
        "hmm": SchemeModel(xgboost, "hmm", hmm=hmm),
        "majority_voting": SchemeModel(xgboost, "majority_voting", k=3),
        "combination": SchemeModel(multiscale, "hmm", hmm=hmm),
    }


def test_base_model_outputs(trained):
    data, schemes = trained
    probability, groups = schemes["xgboost"].base_model.predict(data[SUBJECTS[0]])
    assert groups is None and probability.dtype == np.float32
    np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=1e-5)
    selection = schemes["xgboost"].base_model.selections[0]
    assert selection.score == max(selection.grid_scores)


def test_audit_passes_and_detects_look_ahead(loaded, trained, cpu_config):
    _, schemes = trained
    samples, subject = loaded[SUBJECTS[0]]
    results = {name: (predict_scheme(model, subject), model) for name, model in schemes.items()}
    summary = audit_subject(samples, subject, results, cpu_config)
    assert summary["checked"] > 0 and summary["schemes"] == sorted(schemes)
    expected, model = results["hmm"]
    # outputs that use the next window's label are caught
    shifted = dataclasses.replace(expected, labels=np.r_[expected.labels[1:], expected.labels[:1]])
    with pytest.raises(AssertionError):
        audit_subject(samples, subject, {"hmm": (shifted, model)}, cpu_config)


def test_hierarchical_model(loaded, cpu_config):
    data = {sid: subject for sid, (_, subject) in loaded.items()}
    training = SUBJECTS[1:]
    model = fit_base_model(
        data,
        final_folds(training, 5),
        training,
        cpu_config,
        Design(method="hierarchy"),
        TuningCache(),
    )
    probability, groups = model.predict(data[SUBJECTS[0]])
    assert groups.shape[1] == 2 and len(model.boosters) == 3
    np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=1e-5)
