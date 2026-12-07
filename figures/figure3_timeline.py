"""Draw the activity timeline of one testing subject from the stage-3 outputs.

Three rows share the time axis of the whole recording: (a) the true activity
of every window (video annotation), (b) the predicted labels of XGBoost and
(c) the predicted labels of the final scheme, XGBoost + multi-scale features
+ HMM. Each window is one flat step of the line; a gap of more than 0.5 s
between two windows (skipped windows or a break in the recording) breaks it.
Red vertical lines mark the spurious transitions of each scheme, drawn at the
start time of the later window of each pair. A spurious transition is a stable
pair (two consecutive stable windows of the same scoring segment with the same
true label, see :func:`rimmes.metrics.spurious_transition_rate`) whose two
predicted labels differ; the drawn counts are checked against the count of
the package and against ``final_report.json``.

Run ``rimmes stage3 predict`` and ``rimmes stage3 report`` first. The figure is
written as ``<output_dir>/figures/Figure3.png`` (600 dpi) and ``.pdf``. It needs
matplotlib (``pip install matplotlib==3.11.2``) and the Liberation Serif font.

Usage::

    python figures/figure3_timeline.py [--paths PATHS] [--subject S008] [--out STEM]
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rimmes.config import Config, load_config, load_paths
from rimmes.data import SECOND, Windows
from rimmes.io import load_artifact, read_json, sha256_file
from rimmes.metrics import spurious_transition_rate
from rimmes.stage3 import FinalTest

SCHEMES = ("xgboost", "combination")
"""Schemes drawn in rows (b) and (c)."""

LEVEL = {4: 0, 3: 1, 2: 2, 0: 3, 1: 4, 5: 5}
"""Row of each class code on the y axis (lying at the bottom, cycling at the top)."""

RED = "#C00000"
"""Colour of the spurious transitions."""

TEXT = {
    "y": ["Lying", "Sitting", "Standing", "Walking", "Running", "Cycling"],
    "rows": [
        "(a) True activity (video annotation)",
        "(b) Predicted labels of XGBoost",
        "(c) Predicted labels of XGBoost + multi-scale features + HMM (final scheme)",
    ],
    "count": "{title}: {n} spurious transitions",
    "xlabel": "Time (min)",
    "legend": ["Activity class over time", "Spurious transition"],
    "fonts": ["Liberation Serif"],
    "left": 0.09,
}
"""Labels of the figure."""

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
    "axes.spines.right": False,
    "axes.spines.top": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 400,
}
"""Matplotlib settings of the figure (open frame)."""


def spurious_windows(windows: Windows, labels: np.ndarray, config: Config) -> np.ndarray:
    """Return the later window of every spurious transition.

    Same rule as :func:`rimmes.metrics.spurious_transition_rate`: an eligible
    window is stable if its output time lies in ``[start + m, end - m)`` of an
    activity run of its scoring segment (``m`` = ``metrics.stable_seconds``); a
    stable pair is two consecutive stable windows of the same scoring segment
    and the same true label; a spurious transition is a stable pair whose
    predicted labels differ.

    Parameters
    ----------
    windows : Windows
        Output grid of the subject.
    labels : numpy.ndarray of int, shape (w,)
        Predicted label (class code) per window.
    config : dict
        Method configuration.

    Returns
    -------
    numpy.ndarray of int
        Row of the later window of each spurious transition.
    """
    margin = round(config["metrics"]["stable_seconds"] * SECOND)
    stable = np.zeros(len(labels), dtype=bool)
    anchors = windows.end_ns
    for segment, start, end, _ in windows.activity_runs:
        lo, hi = np.searchsorted(anchors, [start + margin, end - margin], side="left")
        if hi > lo:
            stable[lo:hi] = (windows.scoring_segments[lo:hi] == segment) & windows.eligible[lo:hi]
    pairs = (
        stable[:-1]
        & stable[1:]
        & (windows.scoring_segments[:-1] == windows.scoring_segments[1:])
        & (windows.labels[:-1] == windows.labels[1:])
    )
    return np.flatnonzero(pairs & (labels[:-1] != labels[1:])) + 1


def step_line(windows: Windows, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the step line of a label sequence in minutes from the first window.

    Parameters
    ----------
    windows : Windows
        Output grid of the subject.
    codes : numpy.ndarray of int, shape (w,)
        Class code per window; a window without a class (excluded label)
        breaks the line.

    Returns
    -------
    x, y : numpy.ndarray
        Points of the line (NaN where it breaks).
    end : float
        End of the last window in minutes.
    """
    start = (windows.start_ns - windows.start_ns[0]) / 6e10
    end = (windows.end_ns - windows.start_ns[0]) / 6e10
    xs: list[float] = []
    ys: list[float] = []
    for k in range(len(codes)):
        if k and (start[k] - end[k - 1]) * 60 > 0.5:
            xs.append(np.nan)
            ys.append(np.nan)
        level = LEVEL.get(int(codes[k]))
        if level is None:
            xs.append(np.nan)
            ys.append(np.nan)
            continue
        xs += [start[k], end[k]]
        ys += [level, level]
    return np.array(xs), np.array(ys), end[-1]


def load(paths_file: str | None, subject: str) -> tuple[Windows, dict[str, np.ndarray]]:
    """Load the output grid and predictions of one testing subject.

    The prediction file must be the one scored in ``final_report.json`` (same
    SHA-256) and carry the header of the stage-3 predictions.

    Parameters
    ----------
    paths_file : str or None
        Paths file (``--paths``); None for the defaults.
    subject : str
        Testing subject.

    Returns
    -------
    windows : Windows
        Output grid.
    labels : dict of str to numpy.ndarray
        Predicted labels of :data:`SCHEMES`.

    Raises
    ------
    ValueError
        If the subject is not a testing subject, the prediction file is not the
        one scored in the report, or a drawn count differs from the report.
    """
    config = load_config()
    final = FinalTest.open(config, load_paths(paths_file))
    if subject not in final.test_subjects:
        raise ValueError(f"{subject} is not a testing subject")
    report = read_json(final.root / "report" / "final_report.json")
    path = final.prediction_path(subject)
    if sha256_file(path) != report["metadata"]["predictions_sha256"][subject]:
        raise ValueError(f"{path} is not the prediction file scored in final_report.json")
    header = final.header("predict", {"models_sha256": report["metadata"]["models_sha256"]})
    value = load_artifact(path, header)
    windows = value["windows"]
    labels = {scheme: value["predictions"][scheme].labels for scheme in SCHEMES}
    for scheme, predicted in labels.items():
        drawn = len(spurious_windows(windows, predicted, config))
        counted = spurious_transition_rate(windows, predicted, config)["spurious_transitions"]
        reported = report["schemes"][scheme]["by_subject"][subject]["spurious"]
        if not drawn == counted == reported["spurious_transitions"]:
            raise ValueError(
                f"{subject} {scheme}: drawn spurious transitions differ from the report"
            )
    return windows, labels


def draw(
    windows: Windows,
    labels: Mapping[str, np.ndarray],
    out: str | Path,
    text: Mapping[str, Any] = TEXT,
) -> None:
    """Draw the timeline and write ``<out>.png`` (600 dpi) and ``<out>.pdf``.

    Parameters
    ----------
    windows : Windows
        Output grid of the subject.
    labels : mapping of str to numpy.ndarray
        Predicted labels of :data:`SCHEMES`.
    out : str or pathlib.Path
        Output path without extension.
    text : mapping, optional
        Labels of the figure (default :data:`TEXT`).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    config = load_config()
    start = windows.start_ns[0]
    rows: Sequence[tuple[str, np.ndarray, str | None]] = [
        (text["rows"][0], windows.labels, None),
        (text["rows"][1], labels["xgboost"], "xgboost"),
        (text["rows"][2], labels["combination"], "combination"),
    ]
    with matplotlib.rc_context({**STYLE, "font.family": text["fonts"]}):
        fig = plt.figure(figsize=(7.2, 4.9))
        grid = fig.add_gridspec(
            3, 1, hspace=0.55, top=0.90, bottom=0.09, left=text["left"], right=0.99
        )
        for r, (title, codes, scheme) in enumerate(rows):
            ax = fig.add_subplot(grid[r])
            x, y, end = step_line(windows, codes)
            if scheme is not None:
                later = spurious_windows(windows, codes, config)
                ax.vlines(
                    (windows.start_ns[later] - start) / 6e10,
                    -0.7,
                    5.7,
                    colors=RED,
                    lw=0.8,
                    zorder=1,
                )
                title = text["count"].format(title=title, n=len(later))
            ax.plot(x, y, color="black", lw=0.7, zorder=2)
            ax.set_xlim(0, end)
            ax.set_ylim(-0.7, 5.7)
            ax.set_yticks(range(6))
            ax.set_yticklabels(text["y"], fontsize=7)
            ax.set_title(title, loc="left", fontsize=8, pad=3)
            if r < 2:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(text["xlabel"], labelpad=2)
        fig.legend(
            handles=[
                Line2D([], [], color="black", lw=0.7, label=text["legend"][0]),
                Line2D([], [], color=RED, lw=0.8, label=text["legend"][1]),
            ],
            loc="upper center",
            ncol=2,
            bbox_to_anchor=(0.5, 0.995),
            frameon=False,
            fontsize=8,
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
    parser.add_argument("--subject", default="S008", help="testing subject (default S008)")
    parser.add_argument("--out", help="output path without extension")
    args = parser.parse_args(argv)
    windows, labels = load(args.paths, args.subject)
    out = args.out or load_paths(args.paths).output_dir / "figures" / "Figure3"
    draw(windows, labels, out)


if __name__ == "__main__":
    main()
