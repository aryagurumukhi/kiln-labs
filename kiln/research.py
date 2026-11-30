from __future__ import annotations

from dataclasses import dataclass
import re


APPLICATIONS = [
    "Hydrogen production",
    "CO₂ reduction",
    "Battery materials",
    "General catalysis",
    "Solar materials",
    "Other",
]


@dataclass(frozen=True, slots=True)
class ResearchInterpretation:
    detected_application: str | None = None
    max_energy_above_hull: float | None = None
    min_band_gap: float | None = None
    max_band_gap: float | None = None
    require_metal: bool | None = None
    notes: tuple[str, ...] = ()


def interpret_research_request(text: str) -> ResearchInterpretation:
    normalized = text.casefold()
    notes: list[str] = []
    application = None

    if re.search(r"\b(hydrogen|her|water splitting)\b", normalized):
        application = "Hydrogen production"
    elif re.search(r"\b(co2|carbon dioxide|carbon reduction)\b", normalized):
        application = "CO₂ reduction"
    elif re.search(r"\b(battery|batteries|electrode)\b", normalized):
        application = "Battery materials"
    elif re.search(r"\b(catalyst|catalysts|catalysis)\b", normalized):
        application = "General catalysis"
    elif re.search(r"\b(solar|photovoltaic|pv)\b", normalized):
        application = "Solar materials"

    max_hull = None
    if re.search(r"\b(stable|stability)\b", normalized):
        max_hull = 0.05
        notes.append(
            "“Stable” suggests a 0.05 eV/atom maximum energy-above-hull screen; "
            "this is a computed thermodynamic proxy, not operating stability."
        )

    min_gap = None
    max_gap = None
    require_metal = None
    if re.search(r"\b(conductive|conductivity|metallic|metal-like)\b", normalized):
        require_metal = True
        notes.append(
            "Conductive/metallic language is screened using the Materials Project "
            "metallicity classification, not measured electrical conductivity."
        )
    elif re.search(r"\bsemiconductor|semiconducting\b", normalized):
        require_metal = False
        min_gap, max_gap = 0.05, 3.0
        notes.append(
            "Semiconductor language suggests a non-metallic classification and a "
            "0.05–3.0 eV computed band-gap range."
        )
    elif re.search(r"\bwide band.?gap\b", normalized):
        min_gap = 3.0
        notes.append("Wide-band-gap language suggests a minimum computed gap of 3 eV.")
    elif re.search(r"\blow band.?gap\b", normalized):
        max_gap = 0.5
        notes.append("Low-band-gap language suggests a maximum computed gap of 0.5 eV.")

    if re.search(r"\b(earth.?abundant|abundance|low.?cost|cheap|inexpensive)\b", normalized):
        notes.append(
            "Abundance and cost are not Materials Project summary properties; "
            "specify elements explicitly for a composition screen."
        )
    if re.search(r"\b(activity|selectivity|durability|overpotential|toxicity|non.?toxic)\b", normalized):
        notes.append(
            "The requested performance/safety term is not inferred from these "
            "database fields and remains unverified."
        )

    return ResearchInterpretation(
        detected_application=application,
        max_energy_above_hull=max_hull,
        min_band_gap=min_gap,
        max_band_gap=max_gap,
        require_metal=require_metal,
        notes=tuple(notes),
    )
