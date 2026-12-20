"""Propose new materials from the best known ones, then test them in silico.

Method (all real computation, nothing sampled from a lookup of answers):

1. **Parents** – the top-ranked structures of a screening run.
2. **Substitution** – each cation is swapped, fully or on half its sites, for
   an element the brief allows.  Swaps are ranked by the data-mined ionic
   substitution probabilities of Hautier et al., *Inorg. Chem.* 50, 656 (2011)
   (bundled with pymatgen), keeping oxidation states, so charge balance holds.
   Partial swaps enumerate site orderings and keep the most symmetric distinct
   one (pymatgen ``StructureMatcher``).
3. **Novelty** – each proposal is matched against every Materials Project
   structure of the same composition; matches are reported as rediscoveries.
4. **Test** – the screening engine's own enrichment: CHGNet relaxation, M3GNet
   formation energy, and a model-consistent convex hull against MP competing
   phases, followed by the same descriptors, feasibility, gates and scoring as
   every retrieved material.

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
    known_as: str | None = None   # MP id if this turned out to be a known material


@dataclass
class DesignReport:
    parents: list[str] = field(default_factory=list)
    proposed: int = 0
    rediscovered: list[tuple[str, str]] = field(default_factory=list)  # (formula, mp id)
    tested: int = 0
    designed_uids: list[str] = field(default_factory=list)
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


def _most_symmetric(structures: list[Structure]) -> Structure:
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    def sg(s: Structure) -> int:
        try:
            return SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
        except Exception:
            return 0

    return max(structures, key=sg)


def propose_structures(parents: list[Material], substituents: tuple[str, ...], max_total: int = 12, min_probability: float = 0.01) -> list[Proposal]:
    """Charge-preserving cation swaps on each parent, best-supported first."""
    from pymatgen.analysis.structure_prediction.substitution_probability import SubstitutionProbability

    sp = SubstitutionProbability()
    known = set(sp.species)
    matcher = _matcher()
    out: list[Proposal] = []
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
                    best = _most_symmetric(variants)
                    best.remove_oxidation_states()
                    out.append(Proposal(best, parent.uid, parent.formula, f"{_ion(host)} → {_ion(guest)} ({label})", p * (1.0 if k == len(sites) else 0.8)))
    # Best-supported first; one proposal per composition + parent structure.
    out.sort(key=lambda x: -x.probability)
    seen, unique = set(), []
    for prop in out:
        key = (prop.structure.composition.reduced_formula, prop.parent_uid)
        if key not in seen:
            seen.add(key)
            unique.append(prop)
    return unique[:max_total]


def check_novelty(proposals: list[Proposal], provider) -> None:
    """Mark proposals that match an existing MP structure of the same composition."""
    from kiln.data.providers import MaterialQuery

    matcher = _matcher()
    for prop in proposals:
        formula = prop.structure.composition.reduced_formula
        try:
            known = provider.search(MaterialQuery(formula=formula, limit=1000))
        except Exception as error:  # provider down: leave unknown, reported by caller
            log.warning("Novelty check failed for %s: %s", formula, error)
            raise
        for m in known:
            if m.structure is not None and matcher.fit(prop.structure, m.structure):
                prop.known_as = m.source_id
                break


def _to_material(prop: Proposal) -> Material:
    s = prop.structure
    digest = hashlib.sha1((s.composition.reduced_formula + prop.parent_uid + prop.swap).encode()).hexdigest()[:8]
    notes = f"Designed from {prop.parent_formula} ({prop.parent_uid}) by {prop.swap}; substitution probability {prop.probability:.3f}. No matching structure in Materials Project."
    return make_material(
        source="kiln",
        source_id=f"kd-{digest}",
        composition=s.composition,
        structure=s,
        properties=[
            PropertyValue("design_origin", notes, "", DESIGN_PROV),
            PropertyValue("is_hypothetical", True, "", DESIGN_PROV),
        ],
    )


def design_into_run(run, substituents: tuple[str, ...] | None = None, n_parents: int = 4, max_total: int = 12, progress: ProgressFn | None = None):
    """Design new candidates from ``run``'s leaders and rank them in a new run
    alongside every known candidate.  Returns ``(new_run, DesignReport)``."""
    from kiln.data.normalize import has_errors, normalize
    from kiln.data.providers import get_provider
    from kiln.science.physics import calculated_properties
    from kiln.screening import engine
    from kiln.screening.engine import StageReport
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
    proposals = propose_structures(parents, pool, max_total=max_total)
    report.proposed = len(proposals)
    provider = get_provider("mp")
    progress("Design", 0.15, f"Checking {len(proposals)} proposals against Materials Project")
    check_novelty(proposals, provider)
    report.rediscovered = [(p.structure.composition.reduced_formula, p.known_as) for p in proposals if p.known_as]
    fresh = [p for p in proposals if not p.known_as]
    if not fresh:
        report.warnings.append("Every proposal matched a known Materials Project structure.")
        return run, report

    designed, _ = normalize([_to_material(p) for p in fresh], dedupe=False)
    designed = [m for m in designed if not has_errors(m)]
    designed = [engine.application_descriptors(calculated_properties(m), spec) for m in designed]

    rep = StageReport("Design", len(designed), len(designed), 0.0)
    def sub(stage: str, frac: float, msg: str) -> None:
        progress("Design", 0.2 + 0.7 * frac, msg)
    designed = engine.ml_enrichment(designed, replace(spec, relax_uploads=len(designed)), rep, sub)
    designed = [engine.consistency_check(engine.application_descriptors(calculated_properties(m), spec)) for m in designed]
    feas = dict(run.feasibility)
    for i, m in enumerate(designed):
        designed[i], feas[m.uid] = feasibility_properties(m)
    report.warnings += rep.warnings
    report.tested = len(designed)

    gated, rejections, _ = engine.gate(designed, spec)
    report.designed_uids = [m.uid for m in gated]
    progress("Design", 0.95, "Ranking designed and known candidates together")
    candidates = [m for m in run.candidates if m.source != "kiln"] + gated  # a re-run replaces earlier designs
    new = replace(run, candidates=candidates, feasibility={k: v for k, v in feas.items() if k in {m.uid for m in candidates}},
                  rejections=list(run.rejections) + rejections,
                  stages=list(run.stages) + [StageReport("Design", len(fresh), len(gated), 0.0,
                                                          notes=[f"{len(fresh)} new structures from {len(parents)} parents; {len(report.rediscovered)} proposals were already known."], warnings=rep.warnings)])
    new = engine.rescore(new, spec)
    import uuid

    new = replace(new, id=uuid.uuid4().hex[:10])
    progress("Design", 1.0, "Complete")
    return new, report
