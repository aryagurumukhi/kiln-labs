"""Reproducible reference datasets for model training and calibration.

``python -m kiln.ml.datasets`` downloads a snapshot of non-deprecated
Materials Project summary records (composition + scalar properties, no
structures) to ``data/reference/mp_summary.parquet`` and writes a manifest
with the retrieval date, record count and content hash so that any trained
model can be traced to the exact data it saw.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

from kiln.config import get_settings, log
from kiln.core.provenance import utcnow

FIELDS = [
    "material_id", "formula_pretty", "composition_reduced", "nsites", "symmetry",
    "band_gap", "energy_above_hull", "formation_energy_per_atom", "is_stable",
    "theoretical", "is_metal", "density",
]


def reference_path() -> Path:
    return get_settings().reference_dir / "mp_summary.parquet"


def manifest_path() -> Path:
    return get_settings().reference_dir / "mp_summary.manifest.json"


def fetch_mp_summary(limit: int | None = None) -> Path:
    from mp_api.client import MPRester

    settings = get_settings()
    if not settings.mp_api_key:
        raise SystemExit("MP_API_KEY is required to build the reference dataset.")
    settings.reference_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with MPRester(api_key=settings.mp_api_key) as mpr:
        kwargs = dict(deprecated=False, fields=FIELDS, all_fields=False)
        if limit:
            kwargs.update(num_chunks=max(1, limit // 1000), chunk_size=min(1000, limit))
        docs = mpr.materials.summary.search(**kwargs)
    rows = []
    for d in docs:
        comp = d.composition_reduced
        rows.append(
            {
                "material_id": str(d.material_id),
                "formula": d.formula_pretty,
                "composition": json.dumps({str(k): float(v) for k, v in comp.items()}) if comp else None,
                "nsites": d.nsites,
                "spacegroup_number": d.symmetry.number if d.symmetry else None,
                "band_gap": d.band_gap,
                "energy_above_hull": d.energy_above_hull,
                "formation_energy_per_atom": d.formation_energy_per_atom,
                "is_stable": d.is_stable,
                "theoretical": d.theoretical,
                "is_metal": d.is_metal,
                "density": d.density,
            }
        )
    frame = pd.DataFrame(rows).dropna(subset=["composition"])
    path = reference_path()
    frame.to_parquet(path, index=False)
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()
    manifest = {
        "source": "Materials Project summary endpoint (deprecated=False)",
        "retrieved_at": utcnow(),
        "records": len(frame),
        "sha256": digest,
        "fields": FIELDS,
        "seconds": round(time.time() - started, 1),
    }
    manifest_path().write_text(json.dumps(manifest, indent=2))
    log.info("Saved %d records to %s", len(frame), path)
    return path


def load_reference() -> tuple[pd.DataFrame, dict]:
    path = reference_path()
    if not path.exists():
        raise FileNotFoundError("Reference dataset not found. Run `python -m kiln.ml.datasets`.")
    return pd.read_parquet(path), json.loads(manifest_path().read_text())


if __name__ == "__main__":
    fetch_mp_summary(int(sys.argv[1]) if len(sys.argv) > 1 else None)
