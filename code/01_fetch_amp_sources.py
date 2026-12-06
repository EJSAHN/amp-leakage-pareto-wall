"""Step 01: Download canonical public AMP data sources with SHA-256 verification.

Sources (all lightweight, total < 15 MB):
  1. DRAMP 5.0 (Zenodo DOI 10.5281/zenodo.22885950, CC-BY-4.0):
     general_amps.xlsx, expanded_amps.xlsx, stability_amps.xlsx,
     clinical_amps.xlsx, specific_amps.xlsx.
  2. GRAMPA (Witten & Witten 2019, GitHub zswitten/Antimicrobial-Peptides):
     grampa.csv (51,345 uM-standardized MIC records across DBAASP, DRAMP,
     YADAMP, APD, and DADP).
  3. Hemolytik (Zenodo DOI 10.5281/zenodo.20079981, MIT License, Gautam et al. 2014):
     Hemolytik-v1.zip (independent curated hemolysis archive).

Records full URLs, DOIs, licenses, byte sizes, access timestamps, and SHA-256
checksums into data_raw/source_provenance.json and data_raw/expected_sha256.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime

ROOT = bootstrap_runtime()
DATA_RAW = ROOT / "data_raw"
DATA_RAW.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "AMP-Leakage-Toxicity-Audit/1.0 (mailto:ezekiel.ahn@usda.gov)"}

SOURCES: list[dict[str, str]] = [
    {
        "filename": "dramp5_general_amps.xlsx",
        "source_name": "DRAMP 5.0 General AMPs",
        "doi": "10.5281/zenodo.22885950",
        "license": "CC-BY-4.0",
        "url": "https://zenodo.org/api/records/22885950/files/general_amps.xlsx/content",
    },
    {
        "filename": "dramp5_expanded_amps.xlsx",
        "source_name": "DRAMP 5.0 Expanded AMPs",
        "doi": "10.5281/zenodo.22885950",
        "license": "CC-BY-4.0",
        "url": "https://zenodo.org/api/records/22885950/files/expanded_amps.xlsx/content",
    },
    {
        "filename": "dramp5_stability_amps.xlsx",
        "source_name": "DRAMP 5.0 Stability AMPs",
        "doi": "10.5281/zenodo.22885950",
        "license": "CC-BY-4.0",
        "url": "https://zenodo.org/api/records/22885950/files/stability_amps.xlsx/content",
    },
    {
        "filename": "dramp5_clinical_amps.xlsx",
        "source_name": "DRAMP 5.0 Clinical AMPs",
        "doi": "10.5281/zenodo.22885950",
        "license": "CC-BY-4.0",
        "url": "https://zenodo.org/api/records/22885950/files/clinical_amps.xlsx/content",
    },
    {
        "filename": "dramp5_specific_amps.xlsx",
        "source_name": "DRAMP 5.0 Specific AMPs",
        "doi": "10.5281/zenodo.22885950",
        "license": "CC-BY-4.0",
        "url": "https://zenodo.org/api/records/22885950/files/specific_amps.xlsx/content",
    },
    {
        "filename": "grampa.csv",
        "source_name": "GRAMPA Multi-Database Quantitative MIC Corpus",
        "doi": "10.1101/692681",
        "license": "Upstream GitHub public repository (not redistributed)",
        "url": "https://raw.githubusercontent.com/zswitten/Antimicrobial-Peptides/master/data/grampa.csv",
    },
    {
        "filename": "hemolytik_v1.zip",
        "source_name": "Hemolytik Hemolytic Peptide Database",
        "doi": "10.5281/zenodo.20079981",
        "license": "MIT",
        "url": "https://zenodo.org/api/records/20079981/files/Manish-IIITD-repository/Hemolytik-v1.zip/content",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_retry(url: str, dst: Path, retries: int = 4) -> None:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=90)
            r.raise_for_status()
            dst.write_bytes(r.content)
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(2.0 * (2 ** attempt))
    raise RuntimeError(f"Failed downloading {url}: {last_exc}")


def main() -> None:
    expected_candidates = [
        DATA_RAW / "expected_sha256.json",
        ROOT / "data" / "raw" / "expected_sha256.json",
    ]
    expected_map: dict[str, str] = {}
    for cand in expected_candidates:
        if cand.exists():
            expected_map = json.loads(cand.read_text(encoding="utf-8"))
            break

    provenance: list[dict[str, Any]] = []
    new_hashes: dict[str, str] = {}
    accessed_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for item in SOURCES:
        fn = item["filename"]
        dst = DATA_RAW / fn
        if not dst.exists() or dst.stat().st_size == 0:
            print(f"[01] Fetching {fn} from {item['url']} ...", flush=True)
            download_with_retry(item["url"], dst)
        digest = sha256_file(dst)
        if fn in expected_map and expected_map[fn] != digest:
            raise RuntimeError(
                f"SHA-256 mismatch for {fn}: got {digest}, expected {expected_map[fn]}"
            )
        new_hashes[fn] = digest
        provenance.append({
            "filename": fn,
            "source_name": item["source_name"],
            "doi": item["doi"],
            "license": item["license"],
            "url": item["url"],
            "bytes": int(dst.stat().st_size),
            "sha256": digest,
            "accessed_utc": accessed_utc,
        })
        print(
            f"[01] OK {fn:30s} | {dst.stat().st_size / 1e6:6.2f} MB | sha256={digest[:16]}...",
            flush=True,
        )

    total_mb = sum(p["bytes"] for p in provenance) / (1024 * 1024)
    prov_doc = {
        "schema_version": "1.0",
        "total_raw_mb": round(total_mb, 3),
        "sources": provenance,
    }
    (DATA_RAW / "source_provenance.json").write_bytes(
        (json.dumps(prov_doc, indent=2) + "\n").encode("utf-8")
    )
    (DATA_RAW / "expected_sha256.json").write_bytes(
        (json.dumps(new_hashes, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    print(f"[01] All {len(SOURCES)} raw sources verified ({total_mb:.2f} MB total).")


if __name__ == "__main__":
    main()
