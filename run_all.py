"""End-to-end reproduction runner for AMP homology, cross-kingdom, selectivity, and missingness analyses."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "code/01_fetch_amp_sources.py",
    "code/02_curate_amp_corpora.py",
    "code/02b_cluster_amp_homology.py",
    "code/03_analysis1_leakage_ml.py",
    "code/04_analysis2_cross_kingdom.py",
    "code/05_analysis3_pareto_toxicity.py",
    "code/06_analysis4_missingness_power.py",
    "code/07_generate_figures.py",
]


def main() -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for rel in STEPS:
        script = ROOT / rel
        print(f"=== Running {rel} ===", flush=True)
        res = subprocess.run([sys.executable, "-B", str(script)], cwd=str(ROOT), env=env)
        if res.returncode != 0:
            raise SystemExit(res.returncode)
    print("All pipeline steps completed cleanly.")


if __name__ == "__main__":
    main()
