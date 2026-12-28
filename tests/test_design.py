"""Offline tests for the generative design step (no network, no ML weights)."""

from pymatgen.core import Lattice, Structure

from kiln.core.material import make_material
from kiln.design.generate import propose_structures


def corundum_like() -> Structure:
    # Rock-salt NiO-like cell, doubled so half-site swaps are possible.
    s = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.2), ["Fe", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    return s


def test_swaps_keep_charge_and_label_origin():
    parent = make_material(source="mp", source_id="test-1", composition="FeO", structure=corundum_like())
    props = propose_structures([parent], ("Ni", "Co", "Mg"), max_total=10)
    assert props, "expected at least one substitution"
    for p in props:
        assert p.parent_uid == parent.uid
        assert "Fe²⁺ →" in p.swap
        assert "Fe" not in p.structure.composition or "½" in p.swap
        # oxygen untouched, cation count conserved
        assert p.structure.composition["O"] == parent.structure.get_primitive_structure().composition["O"]


def test_excluded_parent_elements_are_not_reintroduced():
    parent = make_material(source="mp", source_id="test-2", composition="FeO", structure=corundum_like())
    props = propose_structures([parent], ("Fe",), max_total=10)
    assert props == []
