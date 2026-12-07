"""External validation on HAR70+ with the final HARTH models.

The four schemes of the final test (:mod:`rimmes.stage3`) are applied
unchanged to the 18 HAR70+ subjects: the models and HMM parameters trained on
the HARTH development subjects are used unchanged, no parameter is refitted, and the
models keep their six outputs (an output of running or cycling counts as an
error, since HAR70+ contains only walking, standing, sitting and lying).

The validation runs in two steps under ``stage4/`` in the output directory:
``predict`` (with the truncated-replay audit) and ``report``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config, Paths
from .data import Windows, verify_manifest
from .io import load_artifact, save_artifact, sha256_file
from .models import Prediction
from .reports import FINAL_SCHEMES, summarize_test
from .stage2 import config_digest
from .stage3 import FinalTest, predict_subject, read_subject, write_checksums, write_report

logger = logging.getLogger(__name__)

SUBJECTS = tuple(str(number) for number in range(501, 519))
"""The 18 HAR70+ subjects."""


def validate_external_prediction(sid: str, value: Mapping[str, Any]) -> None:
    """Check a stored HAR70+ prediction.

    Parameters
    ----------
    sid : str
        Subject.
    value : mapping
        Stored prediction.

    Raises
    ------
    ValueError
        If the grid, the schemes, the audit coverage or an output shape is
        inconsistent.
    """
    windows, audit = value["windows"], value["audit"]
    if (
        windows.subject != sid
        or set(value["predictions"]) != set(FINAL_SCHEMES)
        or set(audit["schemes"]) != set(FINAL_SCHEMES)
        or audit["checked"] < min(300, len(windows.end_ns))
    ):
        raise ValueError(f"{sid}: incomplete prediction or audit")
    count = len(windows.end_ns)
    for prediction in value["predictions"].values():
        if prediction.labels.shape != (count,) or prediction.probability.shape != (count, 6):
            raise ValueError(f"{sid}: unexpected output shape")


@dataclass(frozen=True)
class ExternalValidation:
    """Inputs and output location of the external validation."""

    final: FinalTest

    @classmethod
    def open(cls, config: Config, paths: Paths) -> ExternalValidation:
        """Open the validation on top of the final test (final models).

        Parameters
        ----------
        config : dict
            Method configuration.
        paths : Paths
            Data and output locations.

        Returns
        -------
        ExternalValidation
            The validation.
        """
        return cls(FinalTest.open(config, paths))

    @property
    def config(self) -> Config:
        """Method configuration."""
        return self.final.config

    @property
    def root(self) -> Path:
        """Output directory of the external validation."""
        return self.final.paths.output_dir / "stage4"

    def manifest(self) -> Path:
        """Manifest of the HAR70+ files."""
        return self.final.paths.splits_dir / "har70plus.sha256"

    def header(self) -> dict[str, Any]:
        """Header of the stored predictions."""
        return {
            "schema": 1,
            "rimmes_version": __version__,
            "inputs": {
                "config_sha256": config_digest(self.config),
                "har70plus_manifest_sha256": sha256_file(self.manifest()),
                "stage2_selection_sha256": self.final.inputs()["stage2_selection_sha256"],
            },
            "task": "external_predict",
            "dependencies": {"models_sha256": sha256_file(self.final.models_path())},
        }

    def prediction_path(self, sid: str) -> Path:
        """Return the prediction file of a HAR70+ subject.

        Parameters
        ----------
        sid : str
            HAR70+ subject.

        Returns
        -------
        pathlib.Path
            ``<output_dir>/stage4/predictions/<sid>.pkl``.
        """
        return self.root / "predictions" / f"{sid}.pkl"

    def predict(self) -> None:
        """Step 1: predict and audit every HAR70+ subject with the final models."""
        models = self.final.load_models()
        header = self.header()
        missing = [sid for sid in SUBJECTS if not self.prediction_path(sid).exists()]
        if not missing:
            logger.info("all HAR70+ predictions exist")
            return
        data_dir = self.final.paths.har70plus_dir
        verify_manifest(data_dir, self.manifest(), SUBJECTS)
        for sid in missing:
            samples, subject = read_subject(data_dir, sid, SUBJECTS, self.config)
            value = predict_subject(models, samples, subject, self.config)
            del value["events"]
            validate_external_prediction(sid, value)
            save_artifact(self.prediction_path(sid), header, value)
            logger.info("predicted %s", sid)
        write_checksums(self.root / "predictions")

    def load_predictions(self) -> tuple[dict[str, dict[str, Prediction]], dict[str, Windows]]:
        """Load and validate the stored HAR70+ predictions."""
        header = self.header()
        windows: dict[str, Windows] = {}
        predictions: dict[str, dict[str, Prediction]] = {name: {} for name in FINAL_SCHEMES}
        for sid in SUBJECTS:
            value = load_artifact(self.prediction_path(sid), header)
            validate_external_prediction(sid, value)
            windows[sid] = value["windows"]
            for scheme, prediction in value["predictions"].items():
                predictions[scheme][sid] = prediction
        return predictions, windows

    def report(self) -> dict[str, Any]:
        """Step 2: score the predictions and write the report."""
        predictions, windows = self.load_predictions()
        metadata = {
            "inputs": self.header()["inputs"],
            "rimmes_version": __version__,
            "models_sha256": sha256_file(self.final.models_path()),
            "predictions_sha256": {sid: sha256_file(self.prediction_path(sid)) for sid in SUBJECTS},
        }
        report = summarize_test(predictions, windows, self.config, metadata=metadata)
        directory = self.root / "report"
        title = f"HAR70+ external validation ({len(report['subjects'])} subjects)"
        write_report(report, directory, title, "external_report")
        write_checksums(directory)
        return report
