"""Download model files once into the user's cache, resumable and checked by SHA-256.

The cache lives in ``VOXPREP_HOME`` if set, else the platform cache folder
(``%LOCALAPPDATA%\\voxprep`` on Windows, ``~/Library/Caches/voxprep`` on macOS,
``$XDG_CACHE_HOME/voxprep`` or ``~/.cache/voxprep`` elsewhere).
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

CHUNK = 1 << 20


@dataclass(frozen=True)
class ModelFile:
    name: str
    sha256: str
    size: int
    urls: Sequence[str]


def cache_dir() -> Path:
    if home := os.environ.get("VOXPREP_HOME"):
        return Path(home).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "voxprep"


def is_cached(folder: str, files: Sequence[ModelFile]) -> bool:
    root = cache_dir() / folder
    return all(
        (root / f.name).is_file() and (root / f.name).stat().st_size == f.size for f in files
    )


def fetch(
    folder: str,
    files: Sequence[ModelFile],
    on_progress: Callable[[str, int, int], None] | None = None,
) -> Path:
    """Make sure every file is in ``cache_dir()/folder``; return that folder.

    A partial download is kept as ``<name>.part`` and resumed next time. Each URL is tried in
    turn; a file whose SHA-256 doesn't match is discarded.
    """
    root = cache_dir() / folder
    root.mkdir(parents=True, exist_ok=True)
    for f in files:
        target = root / f.name
        if target.is_file() and target.stat().st_size == f.size:
            continue
        errors = []
        for url in f.urls:
            try:
                _download(url, target, f, on_progress)
                break
            except Exception as e:  # try the next mirror
                errors.append(f"{url}: {e}")
        else:
            raise RuntimeError(
                f"could not download {f.name}. Tried:\n  " + "\n  ".join(errors) + "\n"
                f"You can download it by hand into {root}"
            )
    return root


def _download(url: str, target: Path, f: ModelFile, on_progress) -> None:
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > f.size:
        part.unlink()
        have = 0
    if have < f.size:
        req = urllib.request.Request(url, headers={"User-Agent": "voxprep"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        with urllib.request.urlopen(req, timeout=60) as resp:
            if have and resp.status != 206:  # server ignored the range: start over
                have = 0
            with open(part, "ab" if have else "wb") as out:
                while block := resp.read(CHUNK):
                    out.write(block)
                    have += len(block)
                    if on_progress:
                        on_progress(f.name, have, f.size)
    digest = hashlib.sha256()
    with open(part, "rb") as fh:
        while block := fh.read(CHUNK):
            digest.update(block)
    if digest.hexdigest() != f.sha256:
        part.unlink()
        raise ValueError("checksum mismatch, download discarded")
    os.replace(part, target)
