"""Companion NVIDIA CUDA native library locator for ``empqp``."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

__version__ = "1.0.3"


def lib_dir() -> Path:
    """Return the directory bundling the precompiled ``empqp_cuda`` shared library."""
    return Path(__file__).resolve().parent / "_libs"


def library_path() -> Optional[Path]:
    """Return the bundled ``empqp_cuda`` shared library path if present."""
    if sys.platform == "win32":
        names = ("empqp_cuda.dll",)
    elif sys.platform == "darwin":
        names = ("libempqp_cuda.dylib",)
    else:
        names = ("libempqp_cuda.so",)
    base = lib_dir()
    for name in names:
        cand = base / name
        if cand.is_file():
            return cand
    return None


__all__ = ["__version__", "lib_dir", "library_path"]
