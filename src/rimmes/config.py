"""Loading of the method configuration and of user-specific paths.

The method parameters live in ``configs/method.yaml`` and are shared by every
part of the study. By default the data are read from ``data/harth`` and
``data/har70plus`` and the results are written to ``results/`` in the
repository; a paths file (see ``configs/paths.example.yaml``) sets other
locations, with relative entries resolved against the directory of that file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

Config = dict[str, Any]

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPOSITORY_ROOT / "configs" / "method.yaml"
DEFAULT_SPLITS = REPOSITORY_ROOT / "splits"
STAGE2_SELECTION = REPOSITORY_ROOT / "records" / "stage2_selection.json"
"""Outcome of stage 2 that stage 3 implements."""
DEFAULT_PATHS = {
    "harth_dir": REPOSITORY_ROOT / "data" / "harth",
    "har70plus_dir": REPOSITORY_ROOT / "data" / "har70plus",
    "output_dir": REPOSITORY_ROOT / "results",
    "splits_dir": DEFAULT_SPLITS,
}
"""Default locations (inside the repository)."""


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """Read the method configuration.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        YAML file. Defaults to ``configs/method.yaml`` of this repository.

    Returns
    -------
    dict
        The parsed configuration.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"configuration file {path} not found; pass --config, or install the repository "
            "in editable mode (pip install -e .) so that configs/method.yaml is found"
        )
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@dataclass(frozen=True)
class Paths:
    """Machine-specific locations.

    Attributes
    ----------
    harth_dir : pathlib.Path
        Directory with the HARTH CSV files ``S006.csv`` ... ``S038.csv``.
    har70plus_dir : pathlib.Path
        Directory with the HAR70+ CSV files ``501.csv`` ... ``518.csv``.
    output_dir : pathlib.Path
        Directory that receives all results.
    splits_dir : pathlib.Path
        Directory with the subject split, the fold registry and the manifests.
    """

    harth_dir: Path
    har70plus_dir: Path
    output_dir: Path
    splits_dir: Path


def load_paths(path: str | Path | None = None) -> Paths:
    """Return the data and output locations.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        YAML file that may define ``harth_dir``, ``har70plus_dir``,
        ``output_dir`` and ``splits_dir``. Entries it does not define, and all
        entries if no file is given, take the defaults of
        :data:`DEFAULT_PATHS`.

    Returns
    -------
    Paths
        Absolute paths; relative entries are resolved against the directory of
        the paths file.

    Raises
    ------
    ValueError
        If the file contains an unknown entry.
    """
    entries: dict[str, str] = {}
    base = REPOSITORY_ROOT
    if path is not None:
        path = Path(path).resolve()
        with path.open(encoding="utf-8") as stream:
            entries = yaml.safe_load(stream) or {}
        base = path.parent
        unknown = entries.keys() - DEFAULT_PATHS.keys()
        if unknown:
            raise ValueError(f"{path}: unknown entries {sorted(unknown)}")
    values = {
        key: (base / entries[key]).resolve() if key in entries else default
        for key, default in DEFAULT_PATHS.items()
    }
    return Paths(**values)


def require_directory(path: Path | None, name: str) -> Path:
    """Return an existing directory or raise an error that names the paths entry.

    Parameters
    ----------
    path : pathlib.Path or None
        Directory from the paths file.
    name : str
        Name of the paths entry, used in the error message.

    Returns
    -------
    pathlib.Path
        The directory.

    Raises
    ------
    FileNotFoundError
        If ``path`` is None or not a directory.
    """
    if path is None or not path.is_dir():
        raise FileNotFoundError(
            f"{name} {path} is not a directory; run 'rimmes download' or check the paths file"
        )
    return path
