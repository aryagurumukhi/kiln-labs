"""Physics validation gate: the tests every generated material must face.

Each check compares a computed quantity with a stated limit and returns
``pass``, ``warn``, ``fail`` or ``not_run``.  A check that could not be computed
is *never* counted as a pass.  ``fail`` on any check rejects the material.

==============  =============================================================
charge          oxidation states sum to zero
spacing         no atoms closer than their radii allow
bonding         bond-valence sums match the ionic charges (global instability)
equilibrium     forces and stress vanish after relaxation, without collapse
stability       distance to the convex hull, from two independent ML models
vibrations      no imaginary phonons at supercell-commensurate wave vectors
mechanics       elastic tensor is positive definite (Born criteria)
==============  =============================================================

Limits: energies, forces and stresses come from pretrained ML potentials, not
DFT.  Magnetism, defects, temperature and synthesis kinetics are not covered.
Passing means "no violation found", not "proven to exist".
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from kiln.config import get_settings, log
from kiln.core.material import Material
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance

PASS, WARN, FAIL, NOT_RUN = "pass", "warn", "fail", "not_run"

LIMITS = {
    "spacing": (0.80, 0.65),        # shortest distance / sum of radii
    "bonding": (0.35, 0.80),        # global instability index, valence units
    "force": (0.05, 0.20),          # eV/Å
    "stress": (0.5, 2.0),           # GPa
    "volume_change": (0.15, 0.35),
    "hull": (0.05, 0.10),           # eV/atom
    "phonon": (-0.3, -math.inf),    # THz; below this the mode is followed
    "collapse": (0.0, 0.005),       # eV/atom gained along an imaginary mode
    "elastic": (1.0, 0.0),          # GPa, lowest eigenvalue
}

TITLES = {
    "charge": "Charge balance", "spacing": "Atom spacing", "bonding": "Chemical bonding", "equilibrium": "Forces at rest",
    "stability": "Energy stability", "vibrations": "Vibrational stability", "mechanics": "Mechanical stability",
}
QUESTIONS = {
    "charge": "Do the ionic charges cancel out?",
    "spacing": "Is every atom a realistic distance from its neighbours?",
    "bonding": "Does each atom get the bonding its charge calls for?",
    "equilibrium": "Does the crystal sit still, with no leftover force or pressure?",
    "stability": "Would it rather fall apart into other compounds?",
    "vibrations": "Does it hold its shape when its atoms vibrate?",
    "mechanics": "Does it resist being squeezed, stretched and sheared?",
}
REFERENCES = {
    "charge": "Bond-valence analysis; O'Keeffe & Brese, JACS 113, 3226 (1991)",
    "spacing": "Shannon ionic radii, Acta Cryst. A32, 751 (1976); covalent radii otherwise",
    "bonding": "Global instability index; Salinas-Sanchez et al., J. Solid State Chem. 100, 201 (1992)",
    "equilibrium": "CHGNet (MatPES-PBE) relaxation; Deng et al., Nat. Mach. Intell. 5, 1031 (2023)",
    "stability": "Convex hull with M3GNet and, separately, CHGNet energies for candidate and competing phases; metastability scale from Sun et al., Sci. Adv. 2, e1600225 (2016)",
    "vibrations": "Finite-displacement phonons with CHGNet forces",
    "mechanics": "Born criteria; Mouhat & Coudert, Phys. Rev. B 90, 224104 (2014)",
}
CHECK_ORDER = tuple(TITLES)
QUICK = ("charge", "spacing", "bonding")
VERDICTS = {"passed": "Passes every check", "review": "Needs expert review", "failed": "Breaks a physical requirement", "incomplete": "Not fully tested"}

NOT_COVERED = (
    "Electronic structure beyond ML band-gap estimates, and magnetic ordering",
    "Behaviour at operating temperature (anharmonic motion, melting, phase changes)",
    "Defects, surfaces, grain boundaries and impurities",
    "Whether a synthesis route exists",
    "Papers and patents: novelty is checked against crystal databases only",
)


@dataclass(frozen=True)
class Check:
    id: str
    status: str
    result: str                     # one plain sentence with the number
    value: float | None = None
    unit: str = ""
    limit: str = ""

    @property
    def title(self) -> str:
        return TITLES[self.id]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PhysicsReport:
    checks: list[Check] = field(default_factory=list)
    structure: object | None = None
    properties: list[PropertyValue] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return verdict([c.to_dict() for c in self.checks])


def verdict(checks) -> str:
    """Overall outcome of a list of check dicts.  Unrun checks block a pass."""
    by = {c["id"]: c["status"] for c in checks}
    if FAIL in by.values():
        return "failed"
    if any(by.get(i, NOT_RUN) == NOT_RUN for i in CHECK_ORDER):
        return "incomplete"
    return "review" if WARN in by.values() else "passed"


def _grade(value: float, limits: tuple[float, float], higher_is_better: bool = False) -> str:
    if not math.isfinite(value):
        return NOT_RUN
    ok, bad = limits
    if higher_is_better:
        return PASS if value >= ok else WARN if value > bad else FAIL
    return PASS if value <= ok else WARN if value <= bad else FAIL


# ------------------------------------------------------------- quick checks
def _oxidation(structure):
    """Structure with an oxidation state on every site, or None."""
    from pymatgen.analysis.bond_valence import BVAnalyzer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return BVAnalyzer().get_oxi_state_decorated_structure(structure), "bond-valence analysis"
        except Exception:
            pass
        try:
            guesses = structure.composition.reduced_composition.oxi_state_guesses(max_sites=-20)
        except Exception:
            guesses = ()
        if guesses:
            s = structure.copy()
            s.add_oxidation_state_by_element({k: v for k, v in guesses[0].items()})
            return s, "common oxidation states"
    return None, ""


def _is_ionic(structure) -> bool:
    chi = [e.X for e in structure.composition.elements if e.X and math.isfinite(e.X)]
    return len(chi) > 1 and max(chi) >= 2.5 and max(chi) - min(chi) >= 0.7


def quick_checks(structure) -> list[Check]:
    """Chemistry rules that need no ML model (milliseconds)."""
    from pymatgen.core import Element

    out: list[Check] = []
    ionic = _is_ionic(structure)
    dec, how = _oxidation(structure) if ionic else (None, "")
    if not ionic:
        out.append(Check("charge", PASS, "Metallic or covalent compound, so ionic charge balance does not apply."))
    elif dec is None:
        out.append(Check("charge", FAIL, "No combination of known oxidation states cancels to zero.", limit="total charge = 0"))
    else:
        q = float(sum(s.specie.oxi_state for s in dec))
        states: dict[str, set] = {}
        for s in dec:
            states.setdefault(s.specie.symbol, set()).add(round(float(s.specie.oxi_state), 2))
        text = ", ".join(f"{el} {'/'.join(f'{v:+g}' for v in sorted(vs))}" for el, vs in states.items())
        out.append(Check("charge", PASS if abs(q) < 1e-3 else FAIL, f"Charges {'cancel out' if abs(q) < 1e-3 else f'sum to {q:+.2g}'}: {text} ({how}).", q, "e", "total charge = 0"))

    from ase.data import covalent_radii

    worst, pair = math.inf, ("", "", 0.0)
    source = dec if dec is not None else structure
    neighbours = source.get_all_neighbors(3.5)
    for site, near in zip(source, neighbours):
        a = site.specie
        for nb in near:
            b = nb.specie
            total = covalent_radii[Element(a.symbol).Z] + covalent_radii[Element(b.symbol).Z]
            oa, ob = getattr(a, "oxi_state", 0) or 0, getattr(b, "oxi_state", 0) or 0
            if oa * ob < 0:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ra, rb = getattr(a, "ionic_radius", None), getattr(b, "ionic_radius", None)
                if ra and rb:
                    total = min(total, float(ra) + float(rb))
            ratio = nb.nn_distance / total
            if ratio < worst:
                worst, pair = float(ratio), (a.symbol, b.symbol, float(nb.nn_distance))
    if math.isinf(worst):
        out.append(Check("spacing", WARN, "No neighbours within 3.5 Å: the structure is unusually open.", limit="≥ 80% of the radii sum"))
    else:
        out.append(Check("spacing", _grade(worst, LIMITS["spacing"], True), f"Closest pair is {pair[0]}–{pair[1]} at {pair[2]:.2f} Å, {worst:.0%} of what their radii predict.", round(worst, 3), "", "≥ 80% of the radii sum"))

    if not ionic:
        out.append(Check("bonding", PASS, "Metallic or covalent compound, so the ionic bond-valence rule does not apply."))
    elif dec is None:
        out.append(Check("bonding", NOT_RUN, "Needs oxidation states, which could not be assigned."))
    else:
        from pymatgen.analysis.bond_valence import calculate_bv_sum

        try:
            dev = [calculate_bv_sum(site, nn) - site.specie.oxi_state for site, nn in zip(dec, dec.get_all_neighbors(4.0))]
            gii = float(np.sqrt(np.mean(np.square(dev))))
            out.append(Check("bonding", _grade(gii, LIMITS["bonding"]), f"Atoms are over- or under-bonded by {gii:.2f} valence units on average.", round(gii, 3), "v.u.", "≤ 0.35 v.u."))
        except Exception as error:
            out.append(Check("bonding", NOT_RUN, f"No bond-valence parameters for this chemistry ({type(error).__name__})."))
    return out


# -------------------------------------------------------------- deep checks
def _calculator():
    from kiln.ml import structure_model as sm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from matgl.ext.ase import PESCalculator

        return PESCalculator(sm._load(sm.PES_MODEL), stress_unit="eV/A3")


def lattice_checks(structure, calc=None, volume_change: float | None = None, progress: Callable[[str], None] | None = None):
    """Relax tightly, then test vibrations and mechanics.  Returns
    ``(checks, relaxed primitive structure, properties)``."""
    from pymatgen.io.ase import AseAtomsAdaptor

    from kiln.ml import structure_model as sm
    from kiln.science import lattice

    say = progress or (lambda *_: None)
    calc = calc or _calculator()
    checks: list[Check] = []
    props: list[PropertyValue] = []
    ml = Provenance(EvidenceKind.PREDICTED, source=f"Kiln ({sm.PES_MODEL} forces)", method="Finite differences with a universal ML potential", version=sm.PES_MODEL,
                    reference="Deng et al., Nat. Mach. Intell. 5, 1031 (2023)", notes="This potential underestimates stiffness (shear by up to about half on known crystals), so read moduli as lower estimates. Confirm with DFT.")
    with sm._LOCK, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            say("settling the atoms")
            start = lattice.primitive(AseAtomsAdaptor.get_atoms(structure, msonable=False))
            v0 = structure.volume / len(structure)
            atoms, force, stress = lattice.refine(start, calc)
            dv = atoms.get_volume() / len(atoms) / v0 - 1.0
            total = (1 + dv) * (1 + (volume_change or 0.0)) - 1.0
            order = [PASS, WARN, FAIL]
            grades = [_grade(force, LIMITS["force"]), _grade(stress, LIMITS["stress"]), _grade(abs(total), LIMITS["volume_change"])]
            status = NOT_RUN if NOT_RUN in grades else max(grades, key=order.index)
            checks.append(Check("equilibrium", status, f"Largest leftover force {force:.3f} eV/Å and stress {stress:.2f} GPa; volume changed {total:+.1%} while settling.", round(force, 4), "eV/Å", "≤ 0.05 eV/Å, ≤ 0.5 GPa, ≤ 15% volume"))
        except Exception as error:
            log.warning("Relaxation failed for %s: %s", structure.composition.reduced_formula, error)
            why = f"Relaxation did not finish ({type(error).__name__})."
            return [Check(i, NOT_RUN, why) for i in ("equilibrium", "vibrations", "mechanics")], structure, props
        relaxed = AseAtomsAdaptor.get_structure(atoms)
        try:
            say("shaking the crystal")
            ph = lattice.phonons(atoms, calc)
            f, block = ph.min_frequency, f" Tested in a {ph.n_atoms}-atom block."
            limit = "no imaginary vibration that lowers the energy by over 5 meV/atom"
            if f >= LIMITS["phonon"][0]:
                checks.append(Check("vibrations", PASS, f"Every vibration is stable; the softest is {max(f, 0):.2f} THz." + block, round(f, 3), "THz", limit))
            else:
                say("following a soft vibration")
                gain, _ = lattice.follow_mode(atoms, calc, ph)
                collapses = gain > LIMITS["collapse"][1]
                text = f"One vibration is unstable ({abs(f):.1f}i THz). Letting it run lowers the energy by {max(gain, 0) * 1000:.1f} meV/atom: "
                text += "the crystal would distort into another shape." if collapses else "a shallow effect, comparable to the model's own noise. Check with DFT."
                checks.append(Check("vibrations", FAIL if collapses else WARN, text + block, round(f, 3), "THz", limit))
            props.append(PropertyValue("min_phonon_frequency", round(f, 3), "THz", ml))
        except Exception as error:
            log.warning("Phonons failed for %s: %s", relaxed.composition.reduced_formula, error)
            checks.append(Check("vibrations", NOT_RUN, f"Phonon calculation did not finish ({type(error).__name__})."))
        try:
            say("squeezing and shearing it")
            el = lattice.elastic_tensor(atoms, calc)
            lo = el.min_eigenvalue
            checks.append(Check("mechanics", _grade(lo, LIMITS["elastic"], True), f"Weakest elastic response is {lo:.0f} GPa; bulk modulus about {el.bulk_vrh:.0f} GPa, shear about {el.shear_vrh:.0f} GPa (this model reads low).", round(lo, 2), "GPa", "all elastic eigenvalues > 0"))
            if lo > 0:
                props += [PropertyValue("bulk_modulus_vrh", round(el.bulk_vrh, 1), "GPa", ml), PropertyValue("shear_modulus_vrh", round(el.shear_vrh, 1), "GPa", ml)]
        except Exception as error:
            log.warning("Elasticity failed for %s: %s", relaxed.composition.reduced_formula, error)
            checks.append(Check("mechanics", NOT_RUN, f"Elastic calculation did not finish ({type(error).__name__})."))
    return checks, relaxed, props


def second_hull(structure, provider, limit: int = 400) -> float | None:
    """Energy above hull from CHGNet for the candidate and MP competing phases,
    independent of the M3GNet hull.  Phases on the candidate's own decomposition
    facet are relaxed so both sides are compared at their energy minimum."""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    from kiln.ml import structure_model as sm
    from kiln.science import lattice

    chemsys = "-".join(sorted(e.symbol for e in structure.composition.elements))
    refs = [Structure.from_dict(r["structure"]) for r in provider.chemsys_structures(chemsys, max_energy_above_hull=0.03)]
    if len(refs) > limit:
        raise RuntimeError(f"{len(refs)} competing phases is over the {limit} limit")
    calc = _calculator()

    def energy(s, relax: bool) -> float:
        atoms = AseAtomsAdaptor.get_atoms(s, msonable=False)
        if relax:
            atoms, *_ = lattice.refine(atoms, calc, fmax=0.05, steps=80)
        atoms.calc = calc
        return float(atoms.get_potential_energy())

    with sm._LOCK, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cand = PDEntry(structure.composition, energy(structure, True), name="candidate")
        entries = [PDEntry(s.composition, energy(s, False), name=str(i)) for i, s in enumerate(refs)]
        value = None
        relaxed: set[str] = set()
        for _ in range(3):
            decomp, value = PhaseDiagram(entries).get_decomp_and_e_above_hull(cand, allow_negative=True)
            todo = [e.name for e in decomp if e.name.isdigit() and e.name not in relaxed]   # a candidate equal to a hull phase returns itself
            if not todo:
                break
            for name in todo:
                i = int(name)
                entries[i] = PDEntry(refs[i].composition, min(entries[i].energy, energy(refs[i], True)), name=name)
                relaxed.add(name)
        else:
            _, value = PhaseDiagram(entries).get_decomp_and_e_above_hull(cand, allow_negative=True)
    return None if value is None else float(value)


def stability_check(m3gnet: float | None, chgnet: float | None, database: float | None = None) -> Check:
    limit = "≤ 0.05 eV/atom from both models"
    if database is not None:
        return Check("stability", _grade(database, LIMITS["hull"]), f"{database:.3f} eV/atom above the most stable mixture (DFT database value).", round(database, 4), "eV/atom", "≤ 0.05 eV/atom")
    have = [x for x in (m3gnet, chgnet) if x is not None]
    if len(have) < 2:
        text = f"Only one model gave an answer ({have[0]:.3f} eV/atom above hull); two are required." if have else "No hull energy could be computed."
        return Check("stability", FAIL if have and have[0] > 2 * LIMITS["hull"][1] else NOT_RUN, text, round(have[0], 4) if have else None, "eV/atom", limit)
    grades = [_grade(x, LIMITS["hull"]) for x in have]
    text = f"Distance above the most stable mixture: {m3gnet:.3f} (M3GNet) and {chgnet:.3f} (CHGNet) eV/atom."
    if grades == [PASS, PASS]:
        status = PASS
    elif grades == [FAIL, FAIL]:
        status = FAIL
    else:
        status = WARN
        if set(grades) == {PASS, FAIL}:
            text += " The two models disagree."
    return Check("stability", status, text, round(max(have), 4), "eV/atom", limit)


def _signed_hull(m: Material) -> tuple[float | None, float | None]:
    """(ML value, database value) for energy above hull."""
    pv = m.prop("energy_above_hull")
    if pv is None or pv.numeric is None:
        return None, None
    if pv.kind == EvidenceKind.DATABASE:
        return None, pv.numeric
    # The coarse composition-only model does not count as a structure-based hull.
    return (pv.numeric, None) if "model-consistent hull" in pv.provenance.source else (None, None)


def validate_material(m: Material, deep: bool = True, provider=None, progress: Callable[[str], None] | None = None) -> Material:
    """Run the gate on one material and attach the results to it."""
    if m.structure is None:
        return replace(m, checks=tuple(Check(i, NOT_RUN, "No crystal structure to test.").to_dict() for i in CHECK_ORDER))
    if not m.structure.is_ordered:
        return replace(m, checks=tuple(Check(i, NOT_RUN, "Partly occupied sites: pick one ordered arrangement first.").to_dict() for i in CHECK_ORDER))
    checks = quick_checks(m.structure)
    if FAIL in {c.status for c in checks} or not deep:
        why = "Skipped: an earlier check already failed." if deep else "Not run yet."
        checks += [Check(i, NOT_RUN, why) for i in CHECK_ORDER if i not in QUICK]
        return replace(m, checks=tuple(c.to_dict() for c in checks))
    ml, db = _signed_hull(m)
    second = None
    if db is None:
        try:
            if provider is None:
                from kiln.data.providers import get_provider

                provider = get_provider("mp")
            if progress:
                progress("comparing with rival compounds")
            second = second_hull(m.structure, provider)
        except Exception as error:
            log.warning("Second hull failed for %s: %s", m.formula, error)
    stability = stability_check(ml, second, db)
    dv = m.numeric("relaxation_volume_change") if m.source != "mp" else None
    lattice_, relaxed, props = lattice_checks(m.structure, volume_change=dv, progress=progress)
    if m.source == "kiln":
        # Bonding and spacing are judged on the final geometry.
        checks = quick_checks(relaxed)
    merged = {c.id: c for c in [*checks, stability, *lattice_]}
    m = m.with_properties(props)
    return replace(m, structure=relaxed if m.source == "kiln" else m.structure, checks=tuple(merged[i].to_dict() for i in CHECK_ORDER))


def failures(m: Material) -> list[dict]:
    return [c for c in m.checks if c["status"] == FAIL]


# -------------------------------------------------------------- track record
def benchmark_path() -> Path:
    return get_settings().models_dir / "physics_gate" / "benchmark.json"


@lru_cache(maxsize=1)
def _load_benchmark(mtime: float) -> dict:
    return json.loads(benchmark_path().read_text())


def load_benchmark() -> dict | None:
    p = benchmark_path()
    return _load_benchmark(p.stat().st_mtime) if p.exists() else None
