"""Command-line interface: ``rimmes <command> ...``.

Every command reads the method configuration (``--config``, default
``configs/method.yaml``). Data are read from ``data/harth`` and
``data/har70plus`` and results are written below ``results/`` unless a paths
file (``--paths``, see ``configs/paths.example.yaml``) gives other locations.
Run ``rimmes <command> --help`` for the options of a command.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import DEFAULT_CONFIG, Config, Paths, load_config, load_paths

logger = logging.getLogger("rimmes")


def _download(args: argparse.Namespace, config: Config) -> None:
    from .download import download

    datasets = ("harth", "har70plus") if args.dataset == "all" else (args.dataset,)
    download(load_paths(args.paths), datasets)


def _split(args: argparse.Namespace, config: Config) -> None:
    from .splits import write_split

    paths = load_paths(args.paths)
    output = args.output_dir or paths.output_dir / "split"
    write_split(paths.harth_dir, output, config)
    logger.info("wrote the subject draws to %s; compare them with %s", output, paths.splits_dir)


def _compare(args: argparse.Namespace, config: Config) -> None:
    from .compare_classifiers import Comparison

    comparison = Comparison.open(config, args.comparison_config, load_paths(args.paths))
    if args.action == "subjects":
        sys.stdout.write("".join(f"{sid}\n" for sid in comparison.subjects))
    elif args.action == "fold":
        comparison.fold(args.classifier, args.holdout)
    else:
        report = comparison.aggregate()
        logger.info("ranking by per-subject macro-F1: %s", ", ".join(report["ranking"]))


def _stage1(args: argparse.Namespace, config: Config) -> None:
    from .stage1 import Stage1

    stage = Stage1.open(config, load_paths(args.paths))
    if args.action == "subjects":
        sys.stdout.write("".join(f"{sid}\n" for sid in stage.subjects))
    elif args.action == "fold":
        stage.fold(args.scheme, args.holdout)
    else:
        stage.aggregate()


def _stage2_experiment(config: Config, paths: Paths) -> object:
    from .stage2 import Experiment

    return Experiment.open(config, paths.harth_dir, paths.splits_dir, paths.output_dir / "stage2")


def _stage2(args: argparse.Namespace, config: Config) -> None:
    from .stage2 import execute_task, gather_results, read_plan

    experiment = _stage2_experiment(config, load_paths(args.paths))
    if args.action == "subjects":
        sys.stdout.write("".join(f"{sid}\n" for sid in experiment.subjects))
    elif args.action == "task":
        modules = read_plan(experiment) if args.task == "combination" else None
        execute_task(experiment, args.task, args.holdout, modules=modules)
    else:
        modules = read_plan(experiment) if args.final else None
        report = gather_results(experiment, modules=modules)
        if args.final:
            logger.info("final selection: %s", json.dumps(report["final_selection"]))
        else:
            logger.info("combination: %s", report["recommended_combination_modules"])


def _log_primary(report: dict) -> None:
    primary = report["comparisons"]["combination_vs_xgboost"]["macro_f1"]
    logger.info(
        "XGBoost + multi-scale features + HMM minus XGBoost, per-subject macro-F1: %s (%s)",
        primary["delta"],
        primary["ci95"],
    )


def _stage3(args: argparse.Namespace, config: Config) -> None:
    from .stage3 import FinalTest

    final = FinalTest.open(config, load_paths(args.paths))
    if args.action == "train":
        final.train()
    elif args.action == "predict":
        final.predict()
    else:
        _log_primary(final.report())


def _stage4(args: argparse.Namespace, config: Config) -> None:
    from .stage4 import ExternalValidation

    validation = ExternalValidation.open(config, load_paths(args.paths))
    if args.action == "predict":
        validation.predict()
    else:
        _log_primary(validation.report())


def _synthetic(args: argparse.Namespace, config: Config) -> None:
    from .synthetic import run_synthetic

    checks = run_synthetic(args.output_dir, config, workers=args.workers, quick=args.quick)
    logger.info(
        "synthetic run passed: %d audited outputs, final selection %s",
        sum(
            audit["checked"]
            for tasks in checks["audits"].values()
            for audit in tasks.values()
            if audit is not None
        ),
        checks["final_selection"]["scheme"],
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the ``rimmes`` command."""
    from .compare_classifiers import CLASSIFIERS
    from .stage1 import SCHEMES as STAGE1_SCHEMES
    from .stage2 import TASKS

    parser = argparse.ArgumentParser(
        prog="rimmes", description="Strict real-time wearable activity recognition."
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="method configuration (YAML)"
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR")
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def with_paths(sub: argparse.ArgumentParser) -> argparse.ArgumentParser:
        sub.add_argument(
            "--paths", type=Path, help="paths file (YAML); default: data/ and results/"
        )
        return sub

    def actions(command: argparse.ArgumentParser) -> argparse._SubParsersAction:
        return command.add_subparsers(dest="action", required=True)

    download = with_paths(
        commands.add_parser("download", help="download HARTH and HAR70+ and check the files")
    )
    download.add_argument("--dataset", choices=("all", "harth", "har70plus"), default="all")

    split = with_paths(
        commands.add_parser("split", help="draw the subjects, the split and the folds")
    )
    split.add_argument(
        "--output-dir", type=Path, help="output directory (default: <output_dir>/split)"
    )

    compare = commands.add_parser(
        "compare-classifiers",
        help="base classifier selection or sensitivity analysis (choose with --config)",
    )
    compare.add_argument(
        "--config",
        dest="comparison_config",
        type=Path,
        required=True,
        help="configs/classifier_selection.yaml or configs/sensitivity_analysis.yaml",
    )
    compare_actions = actions(compare)
    fold = with_paths(compare_actions.add_parser("fold", help="run one classifier on one fold"))
    fold.add_argument("--classifier", required=True, choices=CLASSIFIERS)
    fold.add_argument("--holdout", required=True, help="held-out subject, e.g. S006")
    with_paths(compare_actions.add_parser("aggregate", help="score all folds and rank"))
    with_paths(compare_actions.add_parser("subjects", help="print the subjects"))

    stage1 = actions(commands.add_parser("stage1", help="stage 1 (eight subjects)"))
    fold = with_paths(stage1.add_parser("fold", help="run one scheme on one fold"))
    fold.add_argument("--scheme", required=True, choices=STAGE1_SCHEMES)
    fold.add_argument("--holdout", required=True, help="held-out subject, e.g. S006")
    with_paths(stage1.add_parser("aggregate", help="score all folds and compare"))
    with_paths(stage1.add_parser("subjects", help="print the subjects"))

    stage2 = actions(commands.add_parser("stage2", help="stage 2 (22 development subjects)"))
    task = with_paths(stage2.add_parser("task", help="run one task of one outer fold"))
    task.add_argument("--task", required=True, choices=TASKS)
    task.add_argument("--holdout", required=True, help="held-out development subject, e.g. S006")
    aggregate = with_paths(stage2.add_parser("aggregate", help="aggregate all folds"))
    aggregate.add_argument(
        "--final",
        action="store_true",
        help="include the combination and apply the final-choice rule",
    )
    with_paths(stage2.add_parser("subjects", help="print the development subjects"))

    stage3 = actions(commands.add_parser("stage3", help="stage 3 (final test, 9 subjects)"))
    with_paths(stage3.add_parser("train", help="train the final models"))
    with_paths(stage3.add_parser("predict", help="predict the testing subjects"))
    with_paths(stage3.add_parser("report", help="score and write the report"))

    stage4 = actions(commands.add_parser("stage4", help="stage 4 (external validation, HAR70+)"))
    with_paths(stage4.add_parser("predict", help="predict the HAR70+ subjects"))
    with_paths(stage4.add_parser("report", help="score and write the report"))

    synthetic = commands.add_parser("synthetic", help="end-to-end run on synthetic data (CPU)")
    synthetic.add_argument("--output-dir", type=Path, required=True)
    synthetic.add_argument("--workers", type=int, default=1, help="parallel processes")
    synthetic.add_argument(
        "--quick", action="store_true", help="use the reduced grid synthetic.quick_grid"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ``rimmes`` command.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments (default: ``sys.argv[1:]``).
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    handlers = {
        "download": _download,
        "split": _split,
        "compare-classifiers": _compare,
        "stage1": _stage1,
        "stage2": _stage2,
        "stage3": _stage3,
        "stage4": _stage4,
        "synthetic": _synthetic,
    }
    try:
        handlers[args.command](args, load_config(args.config))
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        if args.log_level == "DEBUG":
            raise
        logger.error("%s", error)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
