from __future__ import annotations

from types import SimpleNamespace

import pytest
from pymatgen.core import Element, Lattice, Structure

from kiln.core.material import Material, ValidationIssue
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance
from kiln.data.elements import economic_properties
from kiln.data.normalize import deduplicate, normalize, validate
from kiln.data.providers.base import MaterialQuery, QueryValidationError
from kiln.data.providers.materials_project import document_to_material
from kiln.data.providers.optimade import ALEXANDRIA_PBE, build_filter, entry_to_material
from kiln.data.uploads import parse_formula_csv, parse_uploads
from tests.conftest import db_material, rocksalt

PRED = Provenance(EvidenceKind.PREDICTED, source="model", method="m")


def test_material_roundtrip_preserves_provenance_and_structure():
    m = db_material("mp-1", "MgO", rocksalt(), energy_above_hull=0.0, band_gap=4.5)
    back = Material.from_dict(m.to_dict())
    assert back.uid == "mp:mp-1"
    assert back.prop("band_gap").kind is EvidenceKind.DATABASE
    assert back.structure == m.structure


def test_prediction_never_overwrites_database_value():
    m = db_material("mp-1", "MgO", rocksalt(), band_gap=4.5)
    m2 = m.with_properties([PropertyValue("band_gap", 3.0, "eV", PRED)])
    assert m2.numeric("band_gap") == 4.5
    assert m2.alternate("band_gap", EvidenceKind.PREDICTED).numeric == 3.0


def test_missing_values_stay_missing():
    doc = SimpleNamespace(material_id="mp-9", formula_pretty="MgO", composition={"Mg": 1, "O": 1}, structure=rocksalt(), symmetry=None,
                          band_gap=None, formation_energy_per_atom=-3.0, energy_above_hull=0.0, is_stable=True, is_metal=None, density=3.6,
                          volume=None, nsites=None, total_magnetization=None, ordering=None, bulk_modulus=None, shear_modulus={"vrh": 130.0},
                          e_total=None, n=None, theoretical=False, database_IDs={"icsd": ["icsd-1"]}, deprecated=False, efermi=None, is_gap_direct=None)
    m = document_to_material(doc)
    assert m.prop("band_gap") is None
    assert m.prop("bulk_modulus_vrh") is None
    assert m.numeric("shear_modulus_vrh") == 130.0
    assert m.experimental_refs == ("icsd-1",)


def test_economics_reference_data():
    values, missing = economic_properties({"Fe": 2, "O": 3})
    by = {v.name: v for v in values}
    assert by["cost_per_kg"].kind is EvidenceKind.REFERENCE
    assert by["scarcest_element"].value == "Fe"
    assert by["critical_fraction"].value == 0.0
    assert not missing
    values, _ = economic_properties({"Pb": 1, "Te": 1})
    by = {v.name: v for v in values}
    assert "Pb" in by["hazard_flags"].value
    assert by["crustal_abundance_min"].value == 0.001  # Te


def test_validation_flags_overlapping_atoms_and_formula_mismatch():
    s = Structure(Lattice.cubic(4.0), ["Fe", "O"], [[0, 0, 0], [0.01, 0, 0]])
    m = validate(db_material("x", "FeO", s))
    assert any(i.code == "overlapping_atoms" and i.severity == "error" for i in m.issues)
    bad = Material(source="upload", source_id="y", formula="NaCl", composition={"Na": 1, "Cl": 1}, structure=rocksalt())
    assert any(i.code == "formula_mismatch" for i in validate(bad).issues)


def test_dedup_merges_equivalent_structures_across_sources():
    a = db_material("mp-1", "MgO", rocksalt(4.21), energy_above_hull=0.0)
    from dataclasses import replace

    b = replace(a, source="alex", source_id="agm1", structure=rocksalt(4.25))
    c = db_material("mp-2", "NaCl", rocksalt(5.6, "Na", "Cl"), energy_above_hull=0.0)
    normalized, _ = normalize([a, b, c], dedupe=False)
    kept, merged = deduplicate(normalized)
    assert len(kept) == 2
    assert merged == [("alex:agm1", "mp:mp-1")]


def test_query_validation():
    with pytest.raises(QueryValidationError):
        MaterialQuery().validate()
    with pytest.raises(QueryValidationError):
        MaterialQuery(elements=("Fe",), exclude_elements=("Fe",)).validate()
    with pytest.raises(QueryValidationError):
        MaterialQuery(elements=("Xx",)).validate()


def test_optimade_filter_and_entry_mapping():
    f = build_filter(MaterialQuery(chemsys="Fe-O", exclude_elements=("Co",), max_energy_above_hull=0.1, band_gap=(1.0, None)), ALEXANDRIA_PBE)
    assert 'elements HAS ALL "Fe","O"' in f and "nelements=2" in f and 'NOT elements HAS ANY "Co"' in f
    assert "_alexandria_hull_distance<=0.1" in f and "_alexandria_band_gap>=1.0" in f
    entry = {"id": "agm1", "attributes": {
        "lattice_vectors": [[4.21, 0, 0], [0, 4.21, 0], [0, 0, 4.21]],
        "cartesian_site_positions": [[0, 0, 0], [2.105, 2.105, 2.105]], "species_at_sites": ["Mg", "O"],
        "species": [{"name": "Mg", "chemical_symbols": ["Mg"], "concentration": [1.0]}, {"name": "O", "chemical_symbols": ["O"], "concentration": [1.0]}],
        "chemical_formula_reduced": "MgO", "_alexandria_hull_distance": 0.0, "_alexandria_band_gap": 4.4, "_alexandria_formation_energy_per_atom": -3.0,
    }}
    m = entry_to_material(entry, ALEXANDRIA_PBE)
    assert m.uid == "alex:agm1" and m.formula == "MgO" and len(m.structure) == 2
    assert m.value("is_stable") is True and m.prop("band_gap").provenance.source == "Alexandria (PBE)"


def test_upload_parsing_cif_and_csv():
    from pymatgen.io.cif import CifWriter

    cif = str(CifWriter(rocksalt()))
    report = parse_uploads([("mgo.cif", cif.encode()), ("cands.csv", b"id,formula\na,LiFePO4\nb,NotAFormula123\n")])
    assert {m.formula for m in report.materials} == {"MgO", "LiFePO4"}
    assert any("invalid formula" in e for e in report.errors)
    mats, _ = parse_formula_csv("formula\nNaCl\n")
    assert mats[0].structure is None and any(i.code == "no_structure" for i in mats[0].issues)
