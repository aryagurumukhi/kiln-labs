"""Thermodynamic and electrochemical stability calculations built on pymatgen.

* :func:`predicted_hull_energy` places a candidate whose formation energy was
  *predicted* (e.g. by M3GNet) on the Materials Project convex hull of its
  chemical system.
* :func:`pourbaix_decomposition` evaluates the electrochemical decomposition
  driving force at a given pH and potential (Persson et al., PRB 85, 235438
  (2012); Singh et al., Chem. Mater. 29, 10159 (2017)).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.analysis.pourbaix_diagram import PourbaixDiagram, PourbaixEntry
from pymatgen.core import Composition, Element

from kiln.config import log
from kiln.core.material import Material
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance


@dataclass(frozen=True)
class HullResult:
    e_above_hull: float
    decomposition: dict[str, float]
    n_reference_entries: int


def predicted_hull_energy(composition: dict[str, float], formation_energy_per_atom: float, reference_entries: list[dict]) -> HullResult | None:
    comp = Composition(composition)
    elements = {str(e) for e in comp.elements}
    entries = [PDEntry(Composition({el: 1}), 0.0, name=el) for el in elements]
    for row in reference_entries:
        rc = Composition(row["composition"])
        if not {str(e) for e in rc.elements} <= elements:
            continue
        entries.append(PDEntry(rc, float(row["formation_energy_per_atom"]) * rc.num_atoms, name=row["material_id"]))
    try:
        pd = PhaseDiagram(entries)
        candidate = PDEntry(comp, formation_energy_per_atom * comp.num_atoms, name="candidate")
        decomp, ehull = pd.get_decomp_and_e_above_hull(candidate, allow_negative=True)
    except Exception as error:  # degenerate hulls
        log.warning("Hull construction failed for %s: %s", comp.reduced_formula, error)
        return None
    return HullResult(
        e_above_hull=float(ehull),
        decomposition={e.name: round(float(f), 4) for e, f in decomp.items()},
        n_reference_entries=len(entries),
    )


def potential_vs_she(potential_rhe: float, ph: float) -> float:
    return potential_rhe - 0.0591 * ph


def pourbaix_decomposition(material: Material, entry_dicts: list[dict], ph: float, potential_she: float) -> PropertyValue | None:
    """Decomposition energy (eV/atom) of an MP material at (pH, V_SHE)."""
    if material.source != "mp":
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            entries = [PourbaixEntry.from_dict(d) for d in entry_dicts]
        except Exception as error:
            log.warning("Could not load Pourbaix entries: %s", error)
            return None
        target = next(
            (e for e in entries if e.phase_type == "Solid" and str(e.entry_id).split("-GGA")[0].split("_")[0] == material.source_id),
            None,
        )
        if target is None:
            return None
        non_oh = {el: amt for el, amt in Composition(material.composition).items() if str(el) not in ("O", "H")}
        if not non_oh:
            return None
        total = sum(non_oh.values())
        comp_dict = {str(el): amt / total for el, amt in non_oh.items()}
        try:
            pbx = PourbaixDiagram(entries, comp_dict=comp_dict, filter_solids=True)
            value = float(pbx.get_decomposition_energy(target, ph, potential_she))
        except Exception as error:
            log.warning("Pourbaix evaluation failed for %s: %s", material.source_id, error)
            return None
    return PropertyValue(
        "pourbaix_decomposition",
        round(value, 4),
        "eV/atom",
        Provenance(
            EvidenceKind.CALCULATED,
            source="Kiln (pymatgen PourbaixDiagram on Materials Project entries)",
            method=f"Decomposition energy at pH {ph:g}, {potential_she:+.2f} V vs SHE, 1e-6 M ions",
            reference="Persson et al., PRB 85, 235438 (2012); Singh et al., Chem. Mater. 29, 10159 (2017)",
            notes="Thermodynamic only: kinetically stabilised passivation layers are not captured. < ~0.5 eV/atom is often considered potentially stable in practice.",
        ),
    )


def only_elements(composition: dict[str, float]) -> list[str]:
    return sorted(str(Element(e)) for e in composition)
