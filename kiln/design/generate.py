"""Propose new materials from the best known ones, then test them in silico.

Method (all real computation, nothing sampled from a lookup of answers):

1. **Parents** – the top-ranked structures of a screening run.
2. **Substitution** – each cation is swapped, fully or on half its sites, for
   an element the brief allows.  Swaps are ranked by the data-mined ionic
   substitution probabilities of Hautier et al., *Inorg. Chem.* 50, 656 (2011)
   (bundled with pymatgen), keeping oxidation states, so charge balance holds.
   Partial swaps enumerate distinct site orderings and keep the one with the
   lowest CHGNet energy.
3. **Novelty** – each proposal is matched against every Materials Project and
   Alexandria structure of the same composition; matches are rediscoveries.
   If a database cannot be reached, the record says so.
4. **Chemistry rules** – charge, spacing and bond valence
   (:func:`kiln.science.validation.quick_checks`).
5. **Test** – the screening engine's own enrichment: CHGNet relaxation, M3GNet
   formation energy, and a model-consistent convex hull against MP competing
   phases, followed by the same descriptors, feasibility, gates and scoring as
   every retrieved material.
6. **Physics gate** – two-model hull, phonons and elasticity on the most stable
   survivors.  A failure rejects the material, and so does not being tested.

Everything produced here is hypothetical: properties are PREDICTED, the
records say which parent and swap they came from, and DFT and synthesis are
still required.
"""

from __future__ import annotations

import hashlib
import itertools
import warnings
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
from pymatgen.core import Species, Structure

from kiln.config import log
from kiln.core.material import Material, make_material
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance

ProgressFn = Callable[[str, float, str], None]

# Earth-abundant cations the generator may introduce (filtered by the brief).
DEFAULT_SUBSTITUENTS = ("Ni", "Co", "Mn", "Fe", "Cr", "Ti", "V", "Cu", "Zn", "Al", "Mg")
DESIGN_PROV = Provenance(
    EvidenceKind.HEURISTIC,
    source="Kiln generative design",
    method="Ionic substitution (Hautier et al., Inorg. Chem. 50, 656 (2011)) on a top-ranked parent structure",
    reference="10.1021/ic102031h",
    notes="Hypothetical structure proposed by Kiln. Not synthesised; not in the source database at generation time.",
)


@dataclass
class Proposal:
    structure: Structure
    parent_uid: str
    parent_formula: str
    swap: str               # e.g. "Fe³⁺ → Ni³⁺ (½ sites)"
    probability: float
    known_as: str | None = None   # database id if this turned out to be a known material
    same_formula: tuple[str, ...] = ()   # known materials with this formula but another structure
    searched: tuple[str, ...] = ("Materials Project",)   # databases that answered the novelty search


@dataclass
class DesignReport:
    parents: list[str] = field(default_factory=list)
    proposed: int = 0
    rediscovered: list[tuple[str, str]] = field(default_factory=list)  # (formula, mp id)
    tested: int = 0
    designed_uids: list[str] = field(default_factory=list)
    failed_chemistry: int = 0
    failed_brief: int = 0
    not_tested: int = 0       # met the brief but were beyond the physics-test budget
    failed_physics: int = 0
    warnings: list[str] = field(default_factory=list)


def _sup(n: int) -> str:
    return str(n).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


def _ion(sp: Species) -> str:
    q = int(sp.oxi_state)
    return f"{sp.symbol}{_sup(abs(q))}{'⁺' if q > 0 else '⁻'}"


def _decorate(structure: Structure) -> Structure | None:
    from pymatgen.analysis.bond_valence import BVAnalyzer

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return BVAnalyzer().get_oxi_state_decorated_structure(structure)
    except Exception:
        return None


def _matcher():
    from pymatgen.analysis.structure_matcher import StructureMatcher

    return StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True, attempt_supercell=True)


def _most_symmetric(structures: list[Structure], n: int = 1) -> list[Structure]:
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    def sg(s: Structure) -> int:
        try:
            return SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
        except Exception:
            return 0

    return sorted(structures, key=sg, reverse=True)[:n]


def lowest_energy(structures: list[Structure]) -> Structure:
    """Ordering with the lowest potential energy (single points, same composition)."""
    if len(structures) == 1:
        return structures[0]
    from pymatgen.io.ase import AseAtomsAdaptor

    from kiln.ml import structure_model as sm
    from kiln.science.validation import _calculator

    calc, energies = _calculator(), []
    with sm._LOCK:
        for s in structures:
            atoms = AseAtomsAdaptor.get_atoms(s, msonable=False)
            atoms.calc = calc
            energies.append(float(atoms.get_potential_energy()) / len(s))
    return structures[int(np.argmin(energies))]


def propose_structures(parents: list[Material], substituents: tuple[str, ...], max_total: int = 12, min_probability: float = 0.01, n_orderings: int = 1) -> list[Proposal]:
    """Charge-preserving cation swaps on each parent, best-supported first.

    With ``n_orderings`` > 1, that many half-site orderings are compared by
    energy (needs the ML potential); otherwise the most symmetric one is kept."""
    from pymatgen.analysis.structure_prediction.substitution_probability import SubstitutionProbability

    sp = SubstitutionProbability()
    known = set(sp.species)
    matcher = _matcher()
    out: list[Proposal] = []
    orderings: dict[int, list[Structure]] = {}
    for parent in parents:
        dec = _decorate(parent.structure.get_primitive_structure())
        if dec is None:
            continue
        cations = sorted({s.specie for s in dec if getattr(s.specie, "oxi_state", 0) > 0}, key=str)
        for host in cations:
            sites = [i for i, s in enumerate(dec) if s.specie == host]
            for el in substituents:
                if el == host.symbol or el in parent.composition:
                    continue
                guest = Species(el, host.oxi_state)
                if host not in known or guest not in known:
                    continue
                p = float(sp.cond_prob(host, guest))
                if p < min_probability:
                    continue
                fractions = [(len(sites), "all sites")]
                if len(sites) >= 2 and len(sites) % 2 == 0:
                    fractions.insert(0, (len(sites) // 2, "½ sites"))
                for k, label in fractions:
                    variants = []
                    for combo in itertools.islice(itertools.combinations(sites, k), 40):
                        s = dec.copy()
                        for i in combo:
                            s.replace(i, guest, properties=None)
                        if not any(matcher.fit(s, v) for v in variants):
                            variants.append(s)
                    for v in variants:
                        v.remove_oxidation_states()
                    variants = _most_symmetric(variants, n_orderings)
                    orderings[id(variants[0])] = variants
                    out.append(Proposal(variants[0], parent.uid, parent.formula, f"{_ion(host)} → {_ion(guest)} ({label})", p * (1.0 if k == len(sites) else 0.8)))
    # Best-supported first; one proposal per composition + parent structure.
    out.sort(key=lambda x: -x.probability)
    seen, unique = set(), []
    for prop in out:
        key = (prop.structure.composition.reduced_formula, prop.parent_uid)
        if key not in seen:
            seen.add(key)
            unique.append(prop)
    unique = unique[:max_total]
    for prop in unique:
        prop.structure = lowest_energy(orderings[id(prop.structure)])
    return unique


def check_novelty(proposals: list[Proposal], provider, others: tuple = ()) -> list[str]:
    """Mark proposals that match a known structure of the same composition.

    ``provider`` (Materials Project) must answer.  ``others`` are extra databases:
    an outage is returned as a warning and left off ``Proposal.searched``."""
    from kiln.data.providers import MaterialQuery

    matcher = _matcher()
    down: dict[str, list[str]] = {}
    for prop in proposals:
        formula = prop.structure.composition.reduced_formula
        for p in (provider, *others):
            name = "Materials Project" if p is provider else p.name
            if p is not provider and len(down.get(name, [])) >= 2:   # clearly offline: stop asking
                down[name].append(formula)
                continue
            try:
                known = p.search(MaterialQuery(formula=formula, limit=1000 if p is provider else 100))
            except Exception as error:
                log.warning("Novelty check failed for %s in %s: %s", formula, name, error)
                if p is provider:
                    raise
                down.setdefault(name, []).append(formula)
                continue
            if name not in prop.searched:
                prop.searched += (name,)
            hit = next((m for m in known if m.structure is not None and m.structure.is_ordered and matcher.fit(prop.structure, m.structure)), None)
            if hit is not None:
                prop.known_as = hit.source_id
                break
            prop.same_formula += tuple(m.source_id for m in known)
    return [f"{name} could not be searched for {len(f)} proposal(s) ({', '.join(f[:4])}{'…' if len(f) > 4 else ''}), so their novelty is only checked against the other databases." for name, f in down.items()]


def _to_material(prop: Proposal) -> Material:
    s = prop.structure
    digest = hashlib.sha1((s.composition.reduced_formula + prop.parent_uid + prop.swap).encode()).hexdigest()[:8]
    notes = f"Designed from {prop.parent_formula} ({prop.parent_uid}) by {prop.swap}; substitution probability {prop.probability:.3f}. No matching structure in {' or '.join(prop.searched)}."
    if prop.same_formula:
        ids = ", ".join(prop.same_formula[:3]) + ("…" if len(prop.same_formula) > 3 else "")
        notes += f" The formula itself is already known in {len(prop.same_formula)} other structure(s) ({ids}), so this is a new arrangement of a known compound, not a new composition."
    return make_material(
        source="kiln",
        source_id=f"kd-{digest}",
        composition=s.composition,
        structure=s,
        properties=[
            PropertyValue("design_origin", notes, "", DESIGN_PROV),
            PropertyValue("is_hypothetical", True, "", DESIGN_PROV),
            PropertyValue("known_formula", bool(prop.same_formula), "", DESIGN_PROV),
        ],
    )


def design_into_run(run, substituents: tuple[str, ...] | None = None, n_parents: int = 4, max_total: int = 12, progress: ProgressFn | None = None, max_tests: int = 6):
    """Design new candidates from ``run``'s leaders and rank them in a new run
    alongside every known candidate.  Only designs that complete the physics gate
    without a failure are ranked; at most ``max_tests`` of the most stable are
    tested.  Returns ``(new_run, DesignReport)``."""
    import time
    import uuid

    from kiln.data.normalize import has_errors, normalize
    from kiln.data.providers import get_provider
    from kiln.science.physics import calculated_properties
    from kiln.screening import engine
    from kiln.science.validation import FAIL, failures, quick_checks, validate_material, verdict
    from kiln.screening.engine import Rejection, StageReport
    from kiln.screening.feasibility import feasibility_properties

    progress = progress or (lambda *_: None)
    report = DesignReport()
    spec = run.spec
    banned = set(spec.exclude_elements or ())
    pool = tuple(e for e in (substituents or DEFAULT_SUBSTITUENTS) if e not in banned)

    parents, seen = [], set()
    for m in run.ranked():
        if m.structure is None or (m.nsites or 99) > 16 or m.formula in seen or m.source == "kiln":
            continue
        parents.append(m); seen.add(m.formula)
        if len(parents) >= n_parents:
            break
    report.parents = [p.uid for p in parents]

    progress("Design", 0.05, f"Proposing substitutions on {len(parents)} parent structures")
    t0 = time.time()
    proposals = propose_structures(parents, pool, max_total=max_total, n_orderings=4)
    report.proposed = len(proposals)
    provider = get_provider("mp")
    progress("Design", 0.15, f"Checking whether {len(proposals)} proposals already exist")
    report.warnings += check_novelty(proposals, provider, (get_provider("alex"),))
    report.rediscovered = [(p.structure.composition.reduced_formula, p.known_as) for p in proposals if p.known_as]
    fresh = [p for p in proposals if not p.known_as]
    if not fresh:
        report.warnings.append("Every proposal matched a known structure.")
        return run, report

    rejections: list[Rejection] = []
    designed = []
    for m in normalize([_to_material(p) for p in fresh], dedupe=False)[0]:
        broken = [c for c in quick_checks(m.structure) if c.status == FAIL]
        errors = [i.message for i in m.issues if i.severity == "error"] if has_errors(m) else []
        if broken or errors:
            report.failed_chemistry += 1
            rejections.append(Rejection(m.uid, m.formula, "Chemistry rules", "; ".join([c.result for c in broken] + errors)))
        else:
            designed.append(engine.application_descriptors(calculated_properties(m), spec))

    rep = StageReport("Design", len(designed), len(designed), 0.0)

    def sub(stage: str, frac: float, msg: str) -> None:
        progress("Design", 0.2 + 0.25 * frac, msg)

    if designed:
        designed = engine.ml_enrichment(designed, replace(spec, relax_uploads=len(designed)), rep, sub)
    report.warnings += rep.warnings
    report.tested = len(designed)
    designed = [engine.consistency_check(engine.application_descriptors(calculated_properties(m), spec)) for m in designed]
    met, rejected, _ = engine.gate(designed, spec)
    rejections += rejected
    report.failed_brief = len(rejected)

    def hull(m: Material) -> float:
        v = m.numeric("energy_above_hull")
        return v if v is not None else 9.0

    met.sort(key=hull)
    for m in met[max_tests:]:
        report.not_tested += 1
        rejections.append(Rejection(m.uid, m.formula, "Physics gate", f"Not tested: only the {max_tests} most stable designs go through the full physics tests."))
    kept, t1 = [], time.time()
    queue = met[:max_tests]
    for i, m in enumerate(queue):
        frac = 0.45 + 0.5 * i / max(len(queue), 1)
        progress("Physics", frac, f"Testing {m.formula} ({i + 1} of {len(queue)})")
        m = validate_material(m, provider=provider, progress=lambda what, f=m.formula, x=frac: progress("Physics", x, f"{f}: {what}"))
        outcome = verdict(m.checks)
        if outcome in ("failed", "incomplete"):
            report.failed_physics += 1
            why = failures(m) or [c for c in m.checks if c["status"] == "not_run"]
            rejections.append(Rejection(m.uid, m.formula, "Physics gate", "; ".join(c["result"] for c in why)))
        else:
            kept.append(m)
    feas = dict(run.feasibility)
    for i, m in enumerate(kept):
        kept[i], feas[m.uid] = feasibility_properties(m)
    report.designed_uids = [m.uid for m in kept]

    progress("Design", 0.96, "Ranking new and known candidates together")
    candidates = [m for m in run.candidates if m.source != "kiln"] + kept   # a re-run replaces earlier designs
    old = [r for r in run.rejections if not r.uid.startswith("kiln:")]
    stages = [s for s in run.stages if s.name not in ("Design", "Physics gate")]
    stages.append(StageReport("Design", len(proposals), len(met), t1 - t0, warnings=report.warnings, notes=[
        f"{len(proposals)} structures proposed from {len(parents)} parents; {len(report.rediscovered)} already known, {report.failed_chemistry} broke a chemistry rule, {report.failed_brief} missed the brief."]))
    stages.append(StageReport("Physics gate", len(met), len(kept), time.time() - t1, notes=[
        f"{len(queue)} tested with a two-model hull, phonons and elasticity; {report.failed_physics} rejected, {report.not_tested} beyond the test budget."]))
    new = replace(run, id=uuid.uuid4().hex[:10], candidates=candidates, feasibility={k: v for k, v in feas.items() if k in {m.uid for m in candidates}},
                  rejections=old + rejections, stages=stages)
    new = engine.rescore(new, spec)
    progress("Design", 1.0, "Complete")
    return new, report
