"""Data-quality layer: validation, symmetry completion, enrichment and
cross-source deduplication."""

from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import replace
from typing import Iterable

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from kiln.core.material import Material, ValidationIssue
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance
from kiln.data.elements import economic_properties

SOURCE_PRIORITY = {"mp": 0, "alex": 1, "oqmd": 2, "upload": 9}
ANIONS = {"O", "S", "Se", "Te", "N", "F", "Cl", "Br", "I", "P", "As", "Sb", "C", "H", "B"}

KILN_SYMMETRY = Provenance(EvidenceKind.CALCULATED, source="Kiln", method="spglib via pymatgen SpacegroupAnalyzer (symprec=0.1 Å)")
OXI_PROVENANCE = Provenance(EvidenceKind.HEURISTIC, source="Kiln", method="pymatgen oxidation-state guess (ICSD-derived priors)")


def validate(material: Material) -> Material:
    issues: list[ValidationIssue] = []
    comp = Composition(material.composition)
    if comp.num_atoms <= 0:
        issues.append(ValidationIssue("error", "empty_composition", "Composition is empty."))
        return material.with_issues(issues)
    for el in comp.elements:
        if isinstance(el, Element) and el.Z > 94:
            issues.append(ValidationIssue("warning", "superheavy", f"{el} is synthetic and short-lived."))
        if isinstance(el, Element) and el.is_noble_gas:
            issues.append(ValidationIssue("warning", "noble_gas", f"Contains noble gas {el}."))

    s = material.structure
    if s is None:
        issues.append(ValidationIssue("info", "no_structure", "No crystal structure available; structure-based analysis is skipped."))
    else:
        if not s.is_ordered:
            issues.append(ValidationIssue("warning", "disordered", "Structure has partial occupancies; graph models use the dominant species."))
        if Composition(s.composition).reduced_formula != comp.reduced_formula:
            issues.append(ValidationIssue("error", "formula_mismatch", f"Structure composition {s.composition.reduced_formula} does not match stated formula {comp.reduced_formula}."))
        if len(s) > 1:
            dists = s.distance_matrix
            np.fill_diagonal(dists, np.inf)
            dmin = float(dists.min())
            # Also consider periodic self-images for tiny cells.
            dmin = min(dmin, float(min(s.lattice.abc)))
            if dmin < 0.5:
                issues.append(ValidationIssue("error", "overlapping_atoms", f"Minimum interatomic distance {dmin:.2f} Å is unphysical (< 0.5 Å)."))
            elif dmin < 1.0 and "H" not in material.composition:
                issues.append(ValidationIssue("warning", "short_contact", f"Minimum interatomic distance {dmin:.2f} Å is unusually short."))
        vpa = s.volume / len(s)
        if not 3.0 <= vpa <= 120.0:
            issues.append(ValidationIssue("warning", "volume_per_atom", f"Volume per atom {vpa:.1f} Å³ is outside the typical 3–120 Å³ range."))

    ehull = material.numeric("energy_above_hull")
    if ehull is not None and ehull < -1e-6:
        issues.append(ValidationIssue("warning", "negative_hull", "Negative energy above hull reported; hull may be inconsistent."))
    if len(comp.elements) > 6:
        issues.append(ValidationIssue("info", "many_elements", f"{len(comp.elements)} elements: high-entropy region, sparse training data for ML models."))
    return material.with_issues(issues)


def complete_symmetry(material: Material) -> Material:
    if material.structure is None or (material.spacegroup_symbol and material.crystal_system):
        return material
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sga = SpacegroupAnalyzer(material.structure, symprec=0.1)
            return replace(
                material,
                spacegroup_symbol=material.spacegroup_symbol or sga.get_space_group_symbol(),
                spacegroup_number=material.spacegroup_number or sga.get_space_group_number(),
                crystal_system=material.crystal_system or sga.get_crystal_system().capitalize(),
            )
        except Exception:
            return material.with_issues([ValidationIssue("warning", "symmetry_failed", "Symmetry analysis failed for this structure.")])


def charge_balance(material: Material) -> Material:
    comp = Composition(material.composition)
    symbols = {str(e) for e in comp.elements}
    if not symbols & ANIONS or comp.num_atoms > 60 or material.prop("charge_balanced"):
        return material
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            guesses = comp.reduced_composition.oxi_state_guesses(max_sites=-20)
        except Exception:
            return material
    if guesses:
        states = ", ".join(f"{el}{v:+.0f}" if float(v).is_integer() else f"{el}{v:+.2f}" for el, v in guesses[0].items())
        pv = [PropertyValue("charge_balanced", True, "", OXI_PROVENANCE), PropertyValue("oxidation_states", states, "", OXI_PROVENANCE)]
    else:
        pv = [PropertyValue("charge_balanced", False, "", OXI_PROVENANCE)]
    return material.with_properties(pv)


def enrich_economics(material: Material) -> Material:
    values, missing = economic_properties(material.composition)
    m = material.with_properties(values, overwrite=True)
    return m.with_issues(ValidationIssue("info", "missing_reference", msg) for msg in missing) if missing else m


def deduplicate(materials: Iterable[Material], match_structures: bool = True) -> tuple[list[Material], list[tuple[str, str]]]:
    """Merge records describing the same compound/polymorph.

    Records are grouped by reduced formula and space group, then compared
    with pymatgen's ``StructureMatcher``.  The record from the highest-
    priority source is kept; others become ``aliases``.  Returns the unique
    list and ``(dropped_uid, kept_uid)`` pairs.
    """
    groups: dict[tuple[str, int | None], list[Material]] = defaultdict(list)
    for m in materials:
        groups[(m.formula, m.spacegroup_number)].append(m)
    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)
    kept: list[Material] = []
    merged: list[tuple[str, str]] = []
    for (_formula, spg), items in groups.items():
        items.sort(key=lambda m: (SOURCE_PRIORITY.get(m.source, 5), m.source_id))
        reps: list[Material] = []
        for m in items:
            match = None
            for i, rep in enumerate(reps):
                if rep.structure is not None and m.structure is not None and match_structures:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            same = matcher.fit(rep.structure, m.structure)
                        except Exception:
                            same = False
                    if same and rep.source == "upload" and m.source == "upload":
                        # Generated candidates: different lattice strain is a different candidate.
                        same = abs(rep.structure.volume / len(rep.structure) / (m.structure.volume / len(m.structure)) - 1) < 0.03
                    if same:
                        match = i
                        break
                elif spg is not None and rep.structure is None and m.structure is None:
                    match = i
                    break
            if match is None:
                reps.append(m)
            else:
                rep = reps[match]
                reps[match] = replace(rep, aliases=tuple(rep.aliases) + (m.uid,))
                merged.append((m.uid, rep.uid))
        kept.extend(reps)
    return kept, merged


def normalize(materials: Iterable[Material], dedupe: bool = True) -> tuple[list[Material], list[tuple[str, str]]]:
    processed = [enrich_economics(charge_balance(complete_symmetry(validate(m)))) for m in materials]
    if not dedupe:
        return processed, []
    return deduplicate(processed)


def has_errors(material: Material) -> bool:
    return any(issue.severity == "error" for issue in material.issues)
