"""Physics gate: numerics against analytic potentials, and the pass/fail rules."""

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.phonons import Phonons
from pymatgen.core import Lattice, Structure

from kiln.science import lattice
from kiln.science.validation import CHECK_ORDER, quick_checks, stability_check, validate_material, verdict


def by_id(checks):
    return {c.id: c for c in checks}


def rocksalt_mgo(a: float) -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), ["Mg", "O"], [[0, 0, 0], [0.5] * 3])


def test_phonons_match_ase_reference(tmp_path):
    a, *_ = lattice.refine(lattice.primitive(bulk("NiAl", "cesiumchloride", a=2.95)), EMT())
    ours = lattice.phonons(a, EMT(), (3, 3, 3), delta=0.01)
    ph = Phonons(a, EMT(), supercell=(3, 3, 3), delta=0.01, name=str(tmp_path / "ph"))
    ph.run()
    ph.read(acoustic=True, method="standard")
    q = np.array([(1 / 3, 0, 0), (1 / 3, 1 / 3, 0)])
    ref = ph.band_structure(q, verbose=False) * 241.79893
    assert np.abs(ours.frequencies[[9, 12]] - ref).max() < 1e-3


def test_fcc_copper_is_stable_and_bcc_copper_is_not():
    fcc, *_ = lattice.refine(lattice.primitive(bulk("Cu", "fcc", a=3.6)), EMT())
    bcc, *_ = lattice.refine(lattice.primitive(bulk("Cu", "bcc", a=2.86)), EMT())
    assert lattice.elastic_tensor(fcc, EMT()).min_eigenvalue > 10
    assert lattice.elastic_tensor(bcc, EMT()).min_eigenvalue < 0
    assert lattice.phonons(fcc, EMT(), (2, 2, 2)).min_frequency > 0
    soft = lattice.phonons(bcc, EMT(), (2, 2, 2))
    assert soft.min_frequency < -0.3
    gain, _ = lattice.follow_mode(bcc, EMT(), soft)
    assert gain > 0   # running down the unstable mode lowers the energy


def test_chemistry_rules():
    good = by_id(quick_checks(rocksalt_mgo(4.21)))
    assert {c.status for c in good.values()} == {"pass"}
    assert by_id(quick_checks(rocksalt_mgo(2.5)))["spacing"].status == "fail"
    na2cl = Structure.from_spacegroup("Fm-3m", Lattice.cubic(6.2), ["Cl", "Na"], [[0, 0, 0], [0.25] * 3])
    assert by_id(quick_checks(na2cl))["charge"].status == "fail"


def test_hull_needs_two_models_to_agree():
    assert stability_check(0.0, 0.01).status == "pass"
    assert stability_check(0.0, 0.3).status == "warn"
    assert stability_check(0.3, 0.3).status == "fail"
    assert stability_check(0.0, None).status == "not_run"


def test_untested_is_never_a_pass():
    done = [{"id": i, "status": "pass"} for i in CHECK_ORDER]
    assert verdict(done) == "passed"
    assert verdict(done[:-1]) == "incomplete"
    assert verdict([]) == "incomplete"
    assert verdict([*done[:-1], {"id": CHECK_ORDER[-1], "status": "warn"}]) == "review"
    assert verdict([*done[:-2], {"id": CHECK_ORDER[-1], "status": "fail"}]) == "failed"


def test_checks_survive_saving():
    from kiln.core.material import Material, make_material

    s = rocksalt_mgo(4.21)
    m = validate_material(make_material(source="kiln", source_id="t", composition=s.composition, structure=s), deep=False)
    assert verdict(m.checks) == "incomplete"
    assert Material.from_dict(m.to_dict()).checks == m.checks


def test_novelty_outage_is_reported():
    from kiln.design.generate import Proposal, check_novelty

    class Up:
        name = "Materials Project"
        def search(self, q): return []

    class Down:
        name = "Alexandria (PBE)"
        def search(self, q): raise RuntimeError("HTTP 500")

    p = Proposal(rocksalt_mgo(4.21), "mp:x", "X", "swap", 0.1)
    warnings = check_novelty([p], Up(), (Down(),))
    assert "Alexandria" in warnings[0] and p.searched == ("Materials Project",)
    with pytest.raises(RuntimeError):
        check_novelty([p], Down())


def test_known_formula_in_another_structure_is_disclosed():
    from kiln.design.generate import Proposal, _to_material, check_novelty
    from tests.conftest import db_material

    cscl = Structure(Lattice.cubic(2.6), ["Mg", "O"], [[0, 0, 0], [0.5] * 3])

    class MP:
        name = "Materials Project"
        def search(self, q): return [db_material("mp-1", "MgO", cscl)]

    p = Proposal(rocksalt_mgo(4.21), "mp:x", "X", "swap", 0.1)
    check_novelty([p], MP())
    m = _to_material(p)
    assert p.known_as is None and m.value("known_formula") is True
    assert "already known" in m.value("design_origin")
