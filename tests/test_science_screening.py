from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from kiln.assistant.parser import rule_parse, parse_request
from kiln.assistant.report import explain_candidate, run_report
from kiln.core.provenance import EvidenceKind
from kiln.data.literature import formula_variants
from kiln.data.store import Store
from kiln.science.physics import band_edges, clarke_kappa_min, debye_temperature
from kiln.science.structure import display_atoms, unique_sites
from kiln.screening.criteria import Criterion, desirability, pareto_fronts
from kiln.screening.engine import ScreeningRun, ScreeningSpec, run_screening
from kiln.screening.feasibility import assess
from tests.conftest import db_material, rocksalt


def test_desirability_functions():
    c = Criterion("x", "x", "p", "minimize", lower=0.0, upper=0.2)
    assert desirability(c, np.array([0.0, 0.1, 0.3, np.nan])).tolist()[:3] == [1.0, 0.5, 0.0]
    assert math.isnan(desirability(c, np.array([np.nan]))[0])
    w = Criterion("g", "g", "band_gap", "window", window=(1.0, 2.0), softness=0.5)
    assert desirability(w, np.array([1.5, 0.75, 2.5])).tolist() == [1.0, 0.5, 0.0]
    lg = Criterion("c", "c", "cost", "minimize", lower=1, upper=1000, log_scale=True)
    assert desirability(lg, np.array([31.62]))[0] == pytest.approx(0.5, abs=1e-3)


def test_pareto_fronts():
    v = np.array([[1, 0], [0, 1], [0.5, 0.5], [0.2, 0.2]])
    assert pareto_fronts(v).tolist() == [0, 0, 0, 1]


def test_physics_against_reference_values():
    # MgO with literature-like DFT moduli: K≈160 GPa, G≈130 GPa, ρ=3.58 g/cm³.
    m = db_material("mp-1265", "MgO", rocksalt(4.21), bulk_modulus_vrh=160.0, shear_modulus_vrh=130.0, density=3.58, volume_per_atom=4.21 ** 3 / 8)
    theta = debye_temperature(m).value
    assert 850 < theta < 1050  # experimental Debye temperature of MgO ≈ 946 K
    kmin = clarke_kappa_min(m).value
    assert 1.5 < kmin < 3.5
    assert debye_temperature(db_material("x", "MgO", rocksalt())) is None  # no moduli → no value
    edges = {p.name: p.value for p in band_edges(db_material("x", "MgO", rocksalt(), band_gap=4.5))}
    assert edges["cbm_vs_vacuum"] > edges["vbm_vs_vacuum"]


def test_structure_analysis_rocksalt_is_octahedral():
    sites = unique_sites(rocksalt())
    assert {s.element: s.coordination for s in sites} == {"Mg": 6, "O": 6}
    atoms = display_atoms(rocksalt().get_primitive_structure(), (1, 1, 1))
    assert sum(not a.image for a in atoms) == 2


def test_feasibility_distinguishes_reported_from_stable():
    stable = db_material("mp-a", "MgO", rocksalt(), energy_above_hull=0.0)
    reported = replace(stable, experimental_refs=("icsd-1",))
    assert assess(reported).tier == "reported"
    assert assess(stable).tier != "reported"
    unstable = db_material("mp-b", "MgO", rocksalt(), energy_above_hull=0.4)
    assert any("Strongly metastable" in u for u in assess(unstable).unresolved)


def _upload_pool():
    a = db_material("u1", "MgO", rocksalt(), energy_above_hull=0.0, band_gap=4.5, formation_energy_per_atom=-3.0)
    b = db_material("u2", "NaCl", rocksalt(5.6, "Na", "Cl"), energy_above_hull=0.15, band_gap=5.0, formation_energy_per_atom=-2.0)
    c = db_material("u3", "PbS", rocksalt(5.9, "Pb", "S"), energy_above_hull=0.0, band_gap=0.4, formation_energy_per_atom=-0.5)
    return [replace(m, source="upload") for m in (a, b, c)]


def test_pipeline_ranks_transparently_offline():
    spec = ScreeningSpec(application="general", providers=(), use_ml=False, use_literature=False, run_pourbaix=False, mc_samples=100, top_k=2)
    run = run_screening(spec, uploads=_upload_pool())
    ranked = run.ranked()
    assert len(ranked) == 3
    # Stable, non-toxic MgO beats metastable NaCl and Pb-containing PbS.
    assert ranked[0].formula == "MgO"
    card = run.scorecards[ranked[0].uid]
    assert card.score_p05 <= card.adjusted_score <= card.score_p95 + 1e-9
    assert 0 <= card.p_top_k <= 1 and card.coverage > 0.5
    pbs = next(m for m in ranked if m.formula == "PbS")
    assert any("Hazardous" in w for w in run.scorecards[pbs.uid].weaknesses)
    text = explain_candidate(run, ranked[0].uid)
    assert "Database (computed)" in text
    report = run_report(run)
    assert "Properties that matter but were not evaluated" in report
    # Serialisation round trip.
    again = ScreeningRun.from_dict(run.to_dict())
    assert again.scorecards[ranked[0].uid].rank == 1


def test_hard_constraints_and_exclusions():
    spec = ScreeningSpec(application="general", providers=(), use_ml=False, use_literature=False, mc_samples=0, exclude_hazardous=True)
    run = run_screening(spec, uploads=_upload_pool())
    assert "PbS" not in {m.formula for m in run.candidates}
    assert any(r.formula == "PbS" and "hazard" in r.reason.lower() for r in run.rejections)


def test_rule_parser_maps_and_flags_unmapped():
    intent = rule_parse("Find stable, earth-abundant, cobalt-free catalysts for alkaline water electrolysis with high catalytic activity")
    assert intent.application == "oer_alkaline"
    assert "Co" in intent.exclude_elements and intent.ph == 14.0
    assert intent.emphasis["abundance"] == "high"
    assert any("activity" in u.lower() for u in intent.unmapped)
    spec, _ = parse_request("Lead-free perovskite solar absorbers containing tin", prefer_llm=False)
    assert spec.application == "pv_absorber" and "Sn" in spec.include_elements and spec.exclude_hazardous


def test_literature_formula_variants():
    v = formula_variants("Fe2NiO4")
    assert "NiFe2O4" in v and "Fe2NiO4" in v


def test_store_roundtrip(tmp_path):
    store = Store(tmp_path / "k.db")
    p = store.create_project("Electrolysis")
    spec = ScreeningSpec(application="general", providers=(), use_ml=False, use_literature=False, mc_samples=0)
    run = run_screening(spec, uploads=_upload_pool())
    store.save_run(run, "t", p.id)
    assert store.runs(p.id)[0].n_candidates == 3
    assert store.load_run(run.id).ranked()[0].formula == run.ranked()[0].formula
