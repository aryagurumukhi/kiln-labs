"""Computational-to-experimental feasibility assessment.

Thermodynamic stability is *not* synthesisability.  This module assembles an
evidence ledger with three explicit buckets – **known evidence**, **indirect
evidence** and **unresolved questions** – and derives a categorical tier.  The
tier maps to a numeric value only so it can enter the weighted screen; that
number is labelled HEURISTIC and is never presented as a probability.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from kiln.core.material import Material
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance

TIERS = {
    "reported": (1.0, "Experimentally reported structure"),
    "plausible": (0.7, "Plausible — strong indirect evidence"),
    "uncertain": (0.4, "Uncertain — mixed or weak evidence"),
    "unlikely": (0.1, "Unlikely under equilibrium conditions"),
    "insufficient": (None, "Insufficient data"),
}

FEASIBILITY_PROV = Provenance(
    EvidenceKind.HEURISTIC,
    source="Kiln feasibility ledger",
    method="Rule-based tiering of ICSD matches, hull energy, ML ICSD-likelihood, charge balance and chemical-system precedent",
    notes="Tier values (1.0/0.7/0.4/0.1) are ordinal scores for ranking, not probabilities.",
)


@dataclass
class FeasibilityAssessment:
    tier: str
    label: str
    known: list[str] = field(default_factory=list)
    indirect: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)

    @property
    def score(self) -> float | None:
        return TIERS[self.tier][0]


@lru_cache(maxsize=1)
def chemsys_precedent() -> dict[str, tuple[int, int]]:
    """chemsys → (n MP entries, n with ICSD match) from the reference snapshot."""
    try:
        from kiln.ml.datasets import load_reference

        frame, _ = load_reference()
    except FileNotFoundError:
        return {}
    systems = frame["composition"].map(lambda c: "-".join(sorted(json.loads(c))))
    observed = frame["theoretical"] == False  # noqa: E712
    total = Counter(systems)
    obs = Counter(systems[observed])
    return {k: (v, obs.get(k, 0)) for k, v in total.items()}


def assess(material: Material) -> FeasibilityAssessment:
    known: list[str] = []
    indirect: list[str] = []
    unresolved: list[str] = []
    positives = 0
    negatives = 0

    if material.experimental_refs:
        known.append(f"Structure matched to {len(material.experimental_refs)} ICSD entr{'y' if len(material.experimental_refs) == 1 else 'ies'} ({', '.join(material.experimental_refs[:3])}{'…' if len(material.experimental_refs) > 3 else ''}).")
    theoretical = material.value("theoretical")
    if theoretical is False and not material.experimental_refs:
        known.append("Materials Project marks this structure as experimentally observed (theoretical = false).")

    hull_pv = material.prop("energy_above_hull")
    if hull_pv is not None and hull_pv.numeric is not None:
        h = hull_pv.numeric
        src = hull_pv.kind.label
        if h <= 0.001:
            indirect.append(f"On the convex hull ({src}).")
            positives += 2
        elif h <= 0.025:
            indirect.append(f"Within thermal energy of the hull: {h:.3f} eV/atom ({src}).")
            positives += 1
        elif h <= 0.1:
            indirect.append(f"Moderately metastable: {h:.3f} eV/atom ({src}); may need kinetic/low-temperature routes.")
        else:
            unresolved.append(f"Strongly metastable: {h:.3f} eV/atom above hull ({src}).")
            negatives += 2 if h > 0.2 else 1
        if hull_pv.kind == EvidenceKind.PREDICTED:
            unresolved.append("Hull energy is an ML prediction; confirm with DFT relaxation and hull construction.")
    else:
        unresolved.append("No hull energy available.")

    icsd = material.prop("icsd_likelihood")
    if icsd is not None and icsd.numeric is not None:
        p = icsd.numeric
        if known:
            indirect.append(f"Composition model ICSD-match likelihood {p:.2f} — superseded by the direct ICSD evidence above.")
        else:
            indirect.append(f"Composition model ICSD-match likelihood {p:.2f} (indirect; positive-unlabelled training data, unreliable in crowded chemical systems).")
            positives += p >= 0.7
            negatives += p <= 0.2

    lit = material.value("literature_synthesis_hits")
    if isinstance(lit, (int, float)):
        if lit > 0:
            indirect.append(f"{int(lit)} OpenAlex work(s) mention this formula with synthesis terms (keyword match; polymorph not verified).")
            positives += lit >= 5
        else:
            unresolved.append("No OpenAlex works mention this formula with synthesis terms.")

    cb = material.value("charge_balanced")
    if cb is True:
        indirect.append(f"Charge-balanced oxidation states exist ({material.value('oxidation_states') or 'n/a'}).")
    elif cb is False:
        unresolved.append("No charge-balanced oxidation-state assignment found (acceptable for intermetallics; suspicious for ionic compounds).")
        negatives += 1

    precedent = chemsys_precedent().get(material.chemsys)
    if precedent:
        n, obs = precedent
        if obs:
            indirect.append(f"{obs} experimentally reported compound(s) exist in the {material.chemsys} system (MP snapshot).")
            positives += obs >= 3
        else:
            unresolved.append(f"No experimentally reported compounds in the {material.chemsys} system in MP (n = {n} computed entries).")
    elif chemsys_precedent():
        unresolved.append(f"The {material.chemsys} chemical system has no Materials Project entries.")
        negatives += 1

    relax_e = material.numeric("relaxation_energy")
    if relax_e is not None:
        if relax_e > 0.1:
            unresolved.append(f"Input structure relaxed by {relax_e:.3f} eV/atom with a universal potential — far from a local minimum.")
            negatives += 1
        else:
            indirect.append(f"Input structure is near a local minimum (relaxation energy {relax_e:.3f} eV/atom).")

    n_el = len(material.elements)
    if n_el >= 5:
        unresolved.append(f"{n_el}-component compound: phase-pure synthesis is typically harder.")

    unresolved.append("Synthesis route and precursors not assessed (no recipe database integrated).")

    if known:
        tier = "reported"
    elif hull_pv is None and icsd is None:
        tier = "insufficient"
    elif positives >= 2 and negatives == 0:
        tier = "plausible"
    elif negatives >= 2:
        tier = "unlikely"
    else:
        tier = "uncertain"
    return FeasibilityAssessment(tier, TIERS[tier][1], known, indirect, unresolved)


def feasibility_properties(material: Material) -> tuple[Material, FeasibilityAssessment]:
    a = assess(material)
    values = [PropertyValue("synthesis_tier", a.label, "", FEASIBILITY_PROV)]
    if a.score is not None:
        values.append(PropertyValue("synthesis_evidence", a.score, "ordinal", FEASIBILITY_PROV))
    return material.with_properties(values, overwrite=True), a
