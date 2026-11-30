"""Portable Windows/Linux runtime bootstrap for scientific pipeline scripts.

Initializes single-threaded BLAS variables and Windows conda DLL directories
relative to the active Python executable without hardcoded personal paths.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def bootstrap_runtime() -> Path:
    """Configure thread limits and Windows DLL directories; return project root."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    env_root = Path(sys.executable).resolve().parent
    candidate_dirs = [
        env_root / "Library" / "bin",
        env_root / "Library" / "mingw-w64" / "bin",
        env_root / "Library" / "usr" / "bin",
        env_root / "DLLs",
        env_root / "Scripts",
    ]
    current_path = os.environ.get("PATH", "")
    prepend = []
    for d in candidate_dirs:
        if d.is_dir():
            ds = str(d)
            if ds not in current_path:
                prepend.append(ds)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(ds)
                except OSError:
                    pass
    if prepend:
        os.environ["PATH"] = os.pathsep.join(prepend) + os.pathsep + current_path

    return Path(__file__).resolve().parent.parent


if __name__ == "__main__":
    root = bootstrap_runtime()
    print(f"Bootstrapped runtime OK; project root = {root}")
