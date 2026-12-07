"""File helpers: digests, atomic writes, JSON output and stored results."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import pickle
import platform
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import numpy as np


def sha256_file(path: str | Path) -> str:
    """Return the hexadecimal SHA256 digest of a file.

    Parameters
    ----------
    path : str or pathlib.Path
        File to hash.

    Returns
    -------
    str
        64-character lower-case hexadecimal digest.
    """
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(
    path: str | Path, writer: Callable[[IO[bytes]], object], *, exclusive: bool = False
) -> None:
    """Write a file through a temporary file in the same directory.

    Parameters
    ----------
    path : str or pathlib.Path
        Target file; missing parent directories are created.
    writer : callable
        Called with the open binary temporary file.
    exclusive : bool, optional
        If True, fail instead of replacing an existing file. Default False.

    Raises
    ------
    FileExistsError
        With ``exclusive=True`` when the target already exists.

    Notes
    -----
    The temporary file is flushed and synced to disk before it is moved into
    place, so a reader never sees a partially written file. It is removed on
    any failure.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as stream:
        pending = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        if exclusive:
            # Both operations fail if the target exists: rename on Windows, a hard link on POSIX.
            if os.name == "nt":
                pending.rename(path)
            else:
                os.link(pending, path)
        else:
            pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def normalize_json(value: Any) -> Any:
    """Convert a result structure to standard JSON values.

    Parameters
    ----------
    value : object
        Nested dicts, lists, tuples, NumPy arrays and scalars.

    Returns
    -------
    object
        The same structure with NumPy scalars converted to Python scalars, NaN
        replaced by None ("not computable") and infinities replaced by the
        strings ``"Infinity"`` and ``"-Infinity"``.
    """
    if isinstance(value, dict):
        return {key: normalize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [normalize_json(item) for item in value]
    if isinstance(value, np.generic):
        return normalize_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return None
        return "Infinity" if value > 0 else "-Infinity"
    return value


def write_json(path: str | Path, value: object, *, exclusive: bool = False) -> None:
    """Write indented UTF-8 JSON atomically.

    Parameters
    ----------
    path : str or pathlib.Path
        Target file.
    value : object
        JSON-serializable value. NaN and infinities are rejected; pass the
        value through :func:`normalize_json` first.
    exclusive : bool, optional
        If True, fail instead of replacing an existing file. Default False.

    Raises
    ------
    FileExistsError
        With ``exclusive=True`` when the target already exists.
    """
    write_text(
        path,
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        exclusive=exclusive,
    )


def write_text(path: str | Path, text: str, *, exclusive: bool = False) -> None:
    """Write UTF-8 text atomically, without newline translation.

    Parameters
    ----------
    path : str or pathlib.Path
        Target file.
    text : str
        File content.
    exclusive : bool, optional
        If True, fail instead of replacing an existing file. Default False.

    Raises
    ------
    FileExistsError
        With ``exclusive=True`` when the target already exists.
    """
    encoded = text.encode("utf-8")
    atomic_write(path, lambda stream: stream.write(encoded), exclusive=exclusive)


def save_artifact(path: str | Path, header: dict[str, Any], artifact: object) -> bool:
    """Store a result object behind a JSON header line, never replacing a file.

    The file starts with the header as one line of JSON (sorted keys),
    followed by the pickled artifact.

    Parameters
    ----------
    path : str or pathlib.Path
        Target file.
    header : dict
        Description of the inputs that produced the artifact.
    artifact : object
        Picklable result.

    Returns
    -------
    bool
        True if the file was written; False if an identical-header file
        already existed (for example written by a concurrent job).

    Raises
    ------
    ValueError
        If a file with a different header already exists.
    """

    def write(stream: IO[bytes]) -> None:
        stream.write(json.dumps(header, sort_keys=True).encode("utf-8") + b"\n")
        pickle.dump(artifact, stream, protocol=pickle.HIGHEST_PROTOCOL)

    try:
        atomic_write(path, write, exclusive=True)
    except FileExistsError:
        load_artifact(path, header)
        return False
    return True


def load_artifact(path: str | Path, expected_header: dict[str, Any]) -> Any:
    """Load a result object written by :func:`save_artifact`.

    Only load files produced by this package: unpickling runs code.

    Parameters
    ----------
    path : str or pathlib.Path
        Artifact file.
    expected_header : dict
        Header the file must carry.

    Returns
    -------
    object
        The stored artifact.

    Raises
    ------
    ValueError
        If the header differs or the file has trailing data.
    """
    with Path(path).open("rb") as stream:
        header = json.loads(stream.readline(32768))
        if header != expected_header:
            differences = sorted(
                key for key in expected_header if header.get(key) != expected_header[key]
            )
            raise ValueError(f"{path} was produced from other inputs: {differences}")
        # Only files written by save_artifact are loaded (see the docstring).
        artifact = pickle.load(stream)
        if stream.read(1):
            raise ValueError(f"{path} has trailing data")
    return artifact


def read_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file.

    Parameters
    ----------
    path : str or pathlib.Path
        JSON file.

    Returns
    -------
    object
        Parsed content.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def environment_versions() -> dict[str, Any]:
    """Return the Python version and the versions of all installed packages.

    Returns
    -------
    dict
        ``{"python": version, "packages": {name: version}}``.
    """
    return {
        "python": platform.python_version(),
        "packages": {
            dist.metadata["Name"]: dist.version
            for dist in sorted(
                importlib.metadata.distributions(), key=lambda value: value.metadata["Name"].lower()
            )
        },
    }
