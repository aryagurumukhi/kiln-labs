"""Element-level reference data and composition-level economic descriptors.

Sources (all tabulated reference data, never ML output):

* **Prices** – ``pymatgen/analysis/costdb_elements.csv`` (Wolfram Alpha /
  Wikipedia, mostly Sept. 2013).  Prices are for pure elements, are dated and
  are only meaningful at the order-of-magnitude level, so Kiln scores them on
  a log scale.
* **Supply concentration** – Herfindahl–Hirschman indices of production and
  reserves, ``pymatgen/analysis/hhi_data.csv`` from Gaultois et al.,
  *Chem. Mater.* 25, 2911 (2013), derived from USGS data.
* **Crustal abundance** – CRC Handbook of Chemistry and Physics, 97th ed.,
  "Abundance of Elements in the Earth's Crust and in the Sea" (mg/kg).
  Transcribed; verify against the handbook before publication-critical use.
* **Critical raw materials** – European Commission, Critical Raw Materials Act
  (2023), Annex II list, mapped to elements (e.g. "PGMs" → Ru, Rh, Pd, Os, Ir,
  Pt; "LREE/HREE" → lanthanides, Y, Sc).
* **Hazard flags** – elements restricted under EU RoHS (Pb, Hg, Cd, Cr as
  Cr(VI)) or with well-known acute toxicity (As, Tl, Be), plus radioactive
  elements.  This is a coarse *heuristic*: real toxicity depends on compound,
  oxidation state and exposure route.
"""

from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

import pymatgen.analysis
from pymatgen.core import Composition, Element

from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance

_PMG_ANALYSIS = next(Path(p) for p in pymatgen.analysis.__path__ if (Path(p) / "hhi_data.csv").exists())

# CRC Handbook (97th ed.) crustal abundance, mg/kg (= ppm by mass).
CRUSTAL_ABUNDANCE_PPM: dict[str, float] = {
    "O": 461000, "Si": 282000, "Al": 82300, "Fe": 56300, "Ca": 41500, "Na": 23600,
    "Mg": 23300, "K": 20900, "Ti": 5650, "H": 1400, "P": 1050, "Mn": 950, "F": 585,
    "Ba": 425, "Sr": 370, "S": 350, "C": 200, "Zr": 165, "Cl": 145, "V": 120,
    "Cr": 102, "Rb": 90, "Ni": 84, "Zn": 70, "Ce": 66.5, "Cu": 60, "Nd": 41.5,
    "La": 39, "Y": 33, "Co": 25, "Sc": 22, "Li": 20, "Nb": 20, "N": 19, "Ga": 19,
    "Pb": 14, "B": 10, "Th": 9.6, "Pr": 9.2, "Sm": 7.05, "Gd": 6.2, "Dy": 5.2,
    "Ar": 3.5, "Er": 3.5, "Yb": 3.2, "Cs": 3.0, "Hf": 3.0, "Be": 2.8, "U": 2.7,
    "Br": 2.4, "Sn": 2.3, "Ta": 2.0, "Eu": 2.0, "As": 1.8, "Ge": 1.5, "Ho": 1.3,
    "W": 1.25, "Mo": 1.2, "Tb": 1.2, "Tl": 0.85, "Lu": 0.8, "Tm": 0.52, "I": 0.45,
    "In": 0.25, "Sb": 0.2, "Cd": 0.15, "Hg": 0.085, "Ag": 0.075, "Se": 0.05,
    "Pd": 0.015, "Bi": 0.0085, "He": 0.008, "Pt": 0.005, "Ne": 0.005, "Au": 0.004,
    "Os": 0.0015, "Te": 0.001, "Rh": 0.001, "Ru": 0.001, "Ir": 0.001, "Re": 0.0007,
    "Kr": 0.0001, "Xe": 0.00003,
}

_LANTHANIDES = ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]
EU_CRM_2023: frozenset[str] = frozenset(
    ["Sb", "As", "Al", "Ba", "Be", "Bi", "B", "Co", "Cu", "F", "Ga", "Ge", "Hf", "He",
     "Li", "Mg", "Mn", "C", "Ni", "Nb", "P", "Sc", "Si", "Sr", "Ta", "Ti", "W", "V", "Y",
     "Ru", "Rh", "Pd", "Os", "Ir", "Pt", *_LANTHANIDES]
)
EU_CRM_NOTE = (
    "EU 2023 list mixes ores and refined products (e.g. bauxite→Al, natural graphite→C, "
    "silicon metal→Si, battery-grade Ni). Element mapping is therefore conservative."
)

HAZARD_ELEMENTS: dict[str, str] = {
    "Pb": "RoHS-restricted; neurotoxic",
    "Hg": "RoHS-restricted; highly toxic",
    "Cd": "RoHS-restricted; carcinogenic",
    "As": "Highly toxic; carcinogenic",
    "Tl": "Highly toxic",
    "Be": "Toxic; beryllium disease",
    "Cr": "Cr(VI) is RoHS-restricted; Cr(III) is far less hazardous",
    "Se": "Toxic at moderate doses",
    "Sb": "Suspected carcinogen (Sb2O3)",
}

PRICE_PROVENANCE = Provenance(
    EvidenceKind.REFERENCE,
    source="pymatgen costdb (Wolfram Alpha / Wikipedia, ~2013)",
    method="Mass-weighted sum of pure-element prices",
    notes="Dated, indicative pure-element prices; excludes refining, precursor and processing cost.",
)
HHI_PROVENANCE = Provenance(
    EvidenceKind.REFERENCE,
    source="Gaultois et al., Chem. Mater. 25, 2911 (2013) via pymatgen",
    method="Mass-weighted Herfindahl–Hirschman index",
    reference="10.1021/cm400893e",
    url="https://doi.org/10.1021/cm400893e",
    notes="HHI ranges 0–10,000; US DOJ considers >2,500 highly concentrated.",
)
ABUNDANCE_PROVENANCE = Provenance(
    EvidenceKind.REFERENCE,
    source="CRC Handbook of Chemistry and Physics, 97th ed.",
    method="Minimum crustal abundance over constituent elements",
)
CRM_PROVENANCE = Provenance(
    EvidenceKind.REFERENCE,
    source="European Commission, Critical Raw Materials Act (2023), Annex II",
    method="Atomic fraction of constituent elements on the list",
    notes=EU_CRM_NOTE,
)
HAZARD_PROVENANCE = Provenance(
    EvidenceKind.HEURISTIC,
    source="Kiln element hazard list (EU RoHS + well-known toxic elements)",
    method="Element presence check",
    notes="Toxicity depends on compound, oxidation state and exposure; this is a screening flag only.",
)


@lru_cache(maxsize=1)
def element_prices() -> dict[str, float]:
    prices: dict[str, float] = {}
    path = _PMG_ANALYSIS / "costdb_elements.csv"
    with path.open() as handle:
        for line in handle:
            head = line.split("|", 1)[0]
            parts = head.split(",")
            if len(parts) >= 2 and parts[0].strip():
                try:
                    prices[parts[0].strip()] = float(parts[1])
                except ValueError:
                    continue
    return prices


@lru_cache(maxsize=1)
def element_hhi() -> dict[str, tuple[float, float]]:
    table: dict[str, tuple[float, float]] = {}
    path = _PMG_ANALYSIS / "hhi_data.csv"
    with path.open() as handle:
        for row in csv.reader(line for line in handle if not line.startswith("#")):
            if len(row) >= 3:
                try:
                    table[row[0].strip()] = (float(row[1]), float(row[2]))
                except ValueError:
                    continue
    return table


def _mass_fractions(comp: Composition) -> dict[str, float]:
    total = comp.weight
    return {str(el): float(el.atomic_mass * amt / total) for el, amt in comp.element_composition.items()}


def economic_properties(composition: dict[str, float] | Composition) -> tuple[list[PropertyValue], list[str]]:
    """Composition-level cost, supply, abundance, criticality and hazard
    descriptors.  Returns ``(values, missing_notes)``; a descriptor is omitted
    (not zero-filled) when any constituent element lacks reference data."""
    comp = Composition(composition)
    elements = [str(el) for el in comp.elements]
    fractions = _mass_fractions(comp)
    values: list[PropertyValue] = []
    missing: list[str] = []

    prices = element_prices()
    if all(el in prices for el in elements):
        cost = sum(fractions[el] * prices[el] for el in elements)
        dominant = max(elements, key=lambda el: fractions[el] * prices[el])
        values.append(PropertyValue("cost_per_kg", round(cost, 4), "USD/kg", PRICE_PROVENANCE))
        values.append(PropertyValue("cost_driver", dominant, "", PRICE_PROVENANCE))
    else:
        missing.append(f"No price data for {', '.join(el for el in elements if el not in prices)}.")

    hhi = element_hhi()
    if all(el in hhi for el in elements):
        values.append(PropertyValue("hhi_production", round(sum(fractions[el] * hhi[el][0] for el in elements), 1), "", HHI_PROVENANCE))
        values.append(PropertyValue("hhi_reserve", round(sum(fractions[el] * hhi[el][1] for el in elements), 1), "", HHI_PROVENANCE))
    else:
        missing.append(f"No HHI data for {', '.join(el for el in elements if el not in hhi)}.")

    if all(el in CRUSTAL_ABUNDANCE_PPM for el in elements):
        scarcest = min(elements, key=lambda el: CRUSTAL_ABUNDANCE_PPM[el])
        values.append(PropertyValue("crustal_abundance_min", CRUSTAL_ABUNDANCE_PPM[scarcest], "ppm", ABUNDANCE_PROVENANCE))
        values.append(PropertyValue("scarcest_element", scarcest, "", ABUNDANCE_PROVENANCE))
    else:
        missing.append(f"No crustal abundance for {', '.join(el for el in elements if el not in CRUSTAL_ABUNDANCE_PPM)}.")

    atom_total = sum(comp.element_composition.values())
    critical = [el for el in elements if el in EU_CRM_2023]
    crit_frac = sum(float(comp.element_composition[el]) for el in critical) / atom_total
    values.append(PropertyValue("critical_fraction", round(crit_frac, 4), "atom frac.", CRM_PROVENANCE))
    values.append(PropertyValue("critical_elements", ", ".join(critical) or "none", "", CRM_PROVENANCE))

    flags = [el for el in elements if el in HAZARD_ELEMENTS or Element(el).is_radioactive]
    values.append(PropertyValue("hazard_flags", ", ".join(flags) or "none", "", HAZARD_PROVENANCE))
    values.append(PropertyValue("hazard_count", float(len(flags)), "", HAZARD_PROVENANCE))
    return values, missing


def log_cost(cost: float) -> float:
    return math.log10(max(cost, 1e-3))
