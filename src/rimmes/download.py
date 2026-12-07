"""Download of the HARTH and HAR70+ files and check against the SHA-256 manifests.

Both datasets are published by the Norwegian University of Science and
Technology in the repository ``ntnu-ai-lab/harth-ml-experiments`` on GitHub
(folders ``harth/`` and ``har70plus/``). The files used in this study are
listed, with their SHA-256 digests, in ``splits/development.sha256``,
``splits/test.sha256`` and ``splits/har70plus.sha256``. A file is downloaded to
a temporary name, checked against its manifest entry and only then renamed;
the download stops at the first file whose digest differs.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from pathlib import Path

from .config import Paths

logger = logging.getLogger(__name__)

SOURCE = "https://raw.githubusercontent.com/ntnu-ai-lab/harth-ml-experiments/main"
"""Base address of the published files."""

DATASETS = {
    "harth": (("development.sha256", "test.sha256"), "harth"),
    "har70plus": (("har70plus.sha256",), "har70plus"),
}
"""For each dataset: its manifests and its folder in the source repository."""


def read_manifest(path: Path) -> dict[str, str]:
    """Read a ``sha256sum`` manifest.

    Parameters
    ----------
    path : pathlib.Path
        Manifest with lines ``<digest>  <file name>``.

    Returns
    -------
    dict of str to str
        Digest of each file name.
    """
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            entries[name.lstrip("*")] = digest
    return entries


def file_digest(path: Path) -> str:
    """Return the SHA-256 digest of a file.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.

    Returns
    -------
    str
        Hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, target: Path, expected: str) -> None:
    """Download one file and keep it only if its digest is the expected one.

    Parameters
    ----------
    url : str
        Address of the file.
    target : pathlib.Path
        Final location.
    expected : str
        Expected SHA-256 digest.

    Raises
    ------
    ValueError
        If the downloaded file has another digest (the file is not kept).
    """
    temporary = target.with_name(f".{target.name}.part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
        for block in iter(lambda: response.read(1 << 20), b""):
            digest.update(block)
            stream.write(block)
    if digest.hexdigest() != expected:
        temporary.unlink()
        raise ValueError(
            f"{url}: SHA-256 {digest.hexdigest()} differs from the manifest ({expected}); "
            "the published file is not the one used in this study"
        )
    os.replace(temporary, target)


def download(paths: Paths, datasets: tuple[str, ...] = ("harth", "har70plus")) -> None:
    """Download the files of the manifests that are not yet present.

    Files that already exist must match their manifest entry; they are never
    replaced.

    Parameters
    ----------
    paths : Paths
        Data locations (``harth_dir``, ``har70plus_dir``) and ``splits_dir``.
    datasets : tuple of str, optional
        Datasets to download (``harth`` and/or ``har70plus``).

    Raises
    ------
    ValueError
        If an existing or downloaded file differs from its manifest entry.
    """
    for dataset in datasets:
        manifests, folder = DATASETS[dataset]
        directory = paths.harth_dir if dataset == "harth" else paths.har70plus_dir
        directory.mkdir(parents=True, exist_ok=True)
        expected: dict[str, str] = {}
        for name in manifests:
            expected.update(read_manifest(paths.splits_dir / name))
        for name, digest in sorted(expected.items()):
            target = directory / name
            if target.exists():
                if file_digest(target) != digest:
                    raise ValueError(f"{target} exists but differs from the manifest; remove it")
                continue
            logger.info("downloading %s/%s", folder, name)
            fetch(f"{SOURCE}/{folder}/{name}", target, digest)
        logger.info("%s: %d files in %s match the manifests", dataset, len(expected), directory)
