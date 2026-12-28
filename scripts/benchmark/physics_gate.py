"""Measure how often the physics gate is right.

Runs the exact production path (relax → two hulls → phonons → elasticity) on

* **real** – compounds with an ICSD entry that exist as bulk crystals at room
  temperature.  A ``fail`` here is a false rejection.
* **broken** – prototypes known to be dynamically or energetically unstable at
  0 K (cubic ferroelectrics, bcc Ti/Zr, wrong structure types).  Anything other
  than ``fail`` / ``review`` here is a miss.

Database energies are hidden from the gate, so real compounds are judged the
same way as generated ones.

    python scripts/benchmark/physics_gate.py            # resumable; --shard 0/2, 1/2 to split
    python scripts/benchmark/physics_gate.py --merge
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pymatgen.core import Lattice, Structure  # noqa: E402

# formula, space group number of the room-temperature form
REAL = [("MgO", 225), ("NaCl", 225), ("CaF2", 225), ("Al2O3", 167), ("TiO2", 136), ("TiO2", 141), ("ZnO", 186), ("ZnS", 216), ("GaN", 186), ("SiC", 216),
        ("LiF", 225), ("BaO", 225), ("SnO2", 136), ("MgAl2O4", 227), ("ZnAl2O4", 227), ("Co3O4", 227), ("Mn3O4", 141), ("Cr2O3", 167), ("Fe2O3", 167), ("NiO", 225),
        ("CoO", 225), ("LiCoO2", 166), ("LiMn2O4", 227), ("CaTiO3", 62), ("BaTiO3", 160), ("MgTiO3", 148), ("ZrO2", 14), ("V2O5", 59), ("CuO", 15), ("Cu2O", 224),
        ("LiFePO4", 62), ("TiN", 225), ("PbTe", 225), ("GaAs", 216), ("CaCO3", 167), ("MgF2", 136)]


def perovskite(a, b, x, l):
    return Structure.from_spacegroup("Pm-3m", Lattice.cubic(l), [a, b, x], [[0, 0, 0], [0.5] * 3, [0.5, 0.5, 0]])


def broken() -> list[tuple[str, Structure]]:
    cub = Lattice.cubic
    return [
        ("cubic BaTiO3 (ferroelectric above 0 K)", perovskite("Ba", "Ti", "O", 4.03)),
        ("cubic PbTiO3 (ferroelectric)", perovskite("Pb", "Ti", "O", 3.97)),
        ("cubic CaTiO3 (tilts to Pnma)", perovskite("Ca", "Ti", "O", 3.89)),
        ("cubic KNbO3 (ferroelectric)", perovskite("K", "Nb", "O", 4.06)),
        ("cubic NaNbO3 (tilts)", perovskite("Na", "Nb", "O", 3.98)),
        ("cubic ZrO2 (only stable above 2300 °C)", Structure.from_spacegroup("Fm-3m", cub(5.12), ["Zr", "O"], [[0, 0, 0], [0.25] * 3])),
        ("bcc Ti (only stable above 880 °C)", Structure(cub(3.26), ["Ti", "Ti"], [[0, 0, 0], [0.5] * 3])),
        ("bcc Zr (only stable above 860 °C)", Structure(cub(3.57), ["Zr", "Zr"], [[0, 0, 0], [0.5] * 3])),
        ("MgO in the CsCl structure", Structure(cub(2.66), ["Mg", "O"], [[0, 0, 0], [0.5] * 3])),
        ("ZnO in the CsCl structure", Structure(cub(2.69), ["Zn", "O"], [[0, 0, 0], [0.5] * 3])),
        ("SiC in the rock-salt structure", Structure.from_spacegroup("Fm-3m", cub(4.06), ["Si", "C"], [[0, 0, 0], [0.5] * 3])),
        ("MgO with a crushed cell", Structure.from_spacegroup("Fm-3m", cub(2.5), ["Mg", "O"], [[0, 0, 0], [0.5] * 3])),
        ("Na2Cl (charges do not cancel)", Structure.from_spacegroup("Fm-3m", cub(6.2), ["Cl", "Na"], [[0, 0, 0], [0.25] * 3])),
    ]


def cases() -> list[tuple[str, str, Structure]]:
    from kiln.data.providers import MaterialQuery, get_provider

    mp = get_provider("mp")
    out = []
    for formula, sg in REAL:
        hits = [m for m in mp.search(MaterialQuery(formula=formula, limit=1000)) if m.spacegroup_number == sg and m.experimental_refs and m.structure is not None]
        if not hits:
            print("no ICSD-backed MP entry for", formula, sg, flush=True)
            continue
        best = min(hits, key=lambda m: m.numeric("energy_above_hull") or 0.0)
        out.append(("real", f"{formula} ({best.spacegroup_symbol}, {best.source_id})", best.structure.get_primitive_structure()))
    return out + [("broken", n, s.get_primitive_structure()) for n, s in broken()]


def run_case(structure: Structure):
    from kiln.core.material import make_material
    from kiln.data.providers import get_provider
    from kiln.science.validation import validate_material
    from kiln.screening import engine
    from kiln.screening.engine import ScreeningSpec, StageReport

    m = make_material(source="kiln", source_id="bench", composition=structure.composition, structure=structure)
    m = engine.ml_enrichment([m], ScreeningSpec(application="general", relax_uploads=1), StageReport("b", 1, 1, 0.0), lambda *_: None)[0]
    return validate_material(m, provider=get_provider("mp"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    from kiln.config import get_settings
    from kiln.science.validation import LIMITS, benchmark_path, verdict

    tmp = get_settings().data_dir / "benchmark"
    tmp.mkdir(parents=True, exist_ok=True)
    if args.merge:
        rows = [r for p in sorted(tmp.glob("shard-*.json")) for r in json.loads(p.read_text())]
        for r in rows:
            r["verdict"] = verdict(r["checks"])
        real, bad = [r for r in rows if r["kind"] == "real"], [r for r in rows if r["kind"] == "broken"]
        from kiln.ml import structure_model as sm

        summary = {
            "date": time.strftime("%Y-%m-%d"), "models": [sm.PES_MODEL, sm.EFORM_MODEL], "limits": LIMITS,
            "real": len(real), "real_not_rejected": sum(r["verdict"] != "failed" for r in real), "real_passed": sum(r["verdict"] == "passed" for r in real),
            "broken": len(bad), "broken_rejected": sum(r["verdict"] == "failed" for r in bad), "broken_passed": sum(r["verdict"] == "passed" for r in bad),
            "rows": rows,
        }
        benchmark_path().parent.mkdir(parents=True, exist_ok=True)
        benchmark_path().write_text(json.dumps(summary, indent=1))
        print({k: v for k, v in summary.items() if k != "rows"})
        return
    i, n = map(int, args.shard.split("/"))
    out = tmp / f"shard-{i}.json"
    rows = json.loads(out.read_text()) if out.exists() else []   # resume; delete data/benchmark to start over
    done = {r["name"] for p in tmp.glob("shard-*.json") for r in json.loads(p.read_text())}
    todo = [c for c in sorted((c for c in cases() if args.only in c[1]), key=lambda c: len(c[2]))[i::n] if c[1] not in done]
    for kind, name, s in todo:
        t = time.time()
        try:
            m = run_case(s)
            checks = list(m.checks)
        except Exception as error:
            print(name, "ERROR", type(error).__name__, error, flush=True)
            continue
        rows.append({"kind": kind, "name": name, "checks": checks, "seconds": round(time.time() - t, 1)})
        print(f"{kind:6s} {name:42s} {verdict(checks):10s} {rows[-1]['seconds']:5.0f}s  " + " ".join(f"{c['id'][:5]}={c['status']}:{c['value']}" for c in checks), flush=True)
        out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
