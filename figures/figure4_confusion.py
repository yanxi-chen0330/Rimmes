"""Draw the confusion matrices of XGBoost and the final scheme.

Four panels: the testing subjects (stage 3) and HAR70+ (stage 4), each with
XGBoost and the final scheme, XGBoost + multi-scale features + HMM. The
eligible windows of all subjects are pooled: each matrix is the sum of the
per-subject confusion matrices of the report. Rows are true activities,
columns predicted labels; each cell is the percentage of the windows of its row
(one decimal; below 0.05 % written <0.1; no windows written 0). HAR70+ has no
running or cycling, so only its four true activities are drawn as rows; the
columns keep all six predicted labels.

Run ``rimmes stage3 report`` and ``rimmes stage4 report`` first. The figure is
written as ``<output_dir>/figures/Figure4.png`` (600 dpi) and ``.pdf``. It needs
matplotlib (``pip install matplotlib==3.11.2``) and the Liberation Serif font.

Usage::

    python figures/figure4_confusion.py [--paths PATHS] [--out STEM]
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rimmes.config import load_paths
from rimmes.io import read_json

TEXT = {
    "names": ["Walking", "Running", "Standing", "Sitting", "Lying", "Cycling"],
    "panels": [
        "(a) Testing set, XGBoost",
        "(b) Testing set, XGBoost + multi-scale features + HMM",
        "(c) HAR70+, XGBoost",
        "(d) HAR70+, XGBoost + multi-scale features + HMM",
    ],
    "xlabel": "Predicted label",
    "ylabel": "True activity",
    "fonts": ["Liberation Serif"],
}
"""Labels of the figure; the class names follow the class codes 0-5."""

STYLE = {
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.titlelocation": "left",
    "legend.fontsize": 8,
    "legend.frameon": False,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.linewidth": 0.6,
    "patch.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 400,
}
"""Matplotlib settings of the figure (boxed frame)."""


def pooled_confusion(report: Mapping[str, Any], scheme: str) -> np.ndarray:
    """Return the confusion matrix of a scheme pooled over all subjects of a report.

    Parameters
    ----------
    report : mapping
        ``final_report.json`` or ``external_report.json``.
    scheme : str
        ``xgboost`` or ``combination``.

    Returns
    -------
    numpy.ndarray of float, shape (6, 6)
        Window counts; rows are true classes, columns predicted classes.
    """
    rows = report["schemes"][scheme]["by_subject"].values()
    return np.sum([np.asarray(row["confusion"], dtype=np.int64) for row in rows], axis=0).astype(
        float
    )


def load(paths_file: str | None) -> dict[str, Any]:
    """Read the reports of the testing subjects and of HAR70+.

    Parameters
    ----------
    paths_file : str or None
        Paths file (``--paths``); None for the defaults.

    Returns
    -------
    dict
        ``test`` and ``har`` reports.

    Raises
    ------
    ValueError
        If the two reports were made with different models.
    """
    output_dir = load_paths(paths_file).output_dir
    reports = {
        "test": read_json(output_dir / "stage3" / "report" / "final_report.json"),
        "har": read_json(output_dir / "stage4" / "report" / "external_report.json"),
    }
    if len({report["metadata"]["models_sha256"] for report in reports.values()}) != 1:
        raise ValueError("the two reports were made with different models")
    return reports


def draw(reports: Mapping[str, Any], out: str | Path, text: Mapping[str, Any] = TEXT) -> None:
    """Draw the four matrices and write ``<out>.png`` (600 dpi) and ``<out>.pdf``.

    Parameters
    ----------
    reports : mapping
        ``test`` and ``har`` reports (see :func:`load`).
    out : str or pathlib.Path
        Output path without extension.
    text : mapping, optional
        Labels of the figure (default :data:`TEXT`).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("test", "xgboost", text["panels"][0]),
        ("test", "combination", text["panels"][1]),
        ("har", "xgboost", text["panels"][2]),
        ("har", "combination", text["panels"][3]),
    ]
    with matplotlib.rc_context({**STYLE, "font.family": text["fonts"]}):
        fig = plt.figure(figsize=(7.2, 5.6))
        grid = fig.add_gridspec(2, 2, height_ratios=[6, 4], hspace=0.42, wspace=0.12)
        for index, (data, scheme, label) in enumerate(panels):
            ax = fig.add_subplot(grid[index // 2, index % 2])
            matrix = pooled_confusion(reports[data], scheme)
            keep = matrix.sum(1) > 0  # drop true classes without windows (HAR70+)
            matrix = matrix[keep]
            rows = [name for name, kept in zip(text["names"], keep, strict=True) if kept]
            percent = 100 * matrix / matrix.sum(1, keepdims=True)
            ax.imshow(percent, cmap="Greys", vmin=0, vmax=100, aspect="auto")
            for i in range(percent.shape[0]):
                for j in range(percent.shape[1]):
                    value = percent[i, j]
                    cell = "0" if value == 0 else ("<0.1" if value < 0.05 else f"{value:.1f}")
                    color = "white" if value > 55 else ("#555555" if value == 0 else "black")
                    ax.text(j, i, cell, ha="center", va="center", fontsize=7, color=color)
            ax.set_xticks(range(6))
            ax.set_xticklabels(text["names"])
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(rows)
            ax.tick_params(length=0)
            ax.set_xlabel(text["xlabel"], labelpad=2)
            if index % 2 == 0:
                ax.set_ylabel(text["ylabel"])
            else:
                ax.set_yticklabels([])
            ax.text(
                0.5,
                -0.20 if data == "test" else -0.30,
                label,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=9,
            )
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{out}.png", dpi=600)
        fig.savefig(f"{out}.pdf")
        plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments (default: the command line).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", help="paths file (default: data/ and results/)")
    parser.add_argument("--out", help="output path without extension")
    args = parser.parse_args(argv)
    reports = load(args.paths)
    out = args.out or load_paths(args.paths).output_dir / "figures" / "Figure4"
    draw(reports, out)


if __name__ == "__main__":
    main()
