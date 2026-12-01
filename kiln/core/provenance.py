"""Evidence and provenance primitives.

Kiln never stores a bare number for a scientific property.  Every value is a
:class:`PropertyValue` carrying *what kind of evidence it is* and *where it
came from*.  The evidence kinds are deliberately few and never conflated:

* ``DATABASE``     – a value reported by an established computational database
                     (e.g. Materials Project GGA/GGA+U energies).
* ``CALCULATED``   – computed by Kiln from other values using an established,
                     cited method (e.g. Clarke minimum thermal conductivity from
                     DFT elastic moduli, Pourbaix decomposition energy).
* ``PREDICTED``    – output of a trained ML model (model name + version recorded).
* ``HEURISTIC``    – a rule-of-thumb assessment (e.g. hazard flags).
* ``EXPERIMENTAL`` – a measurement reported in literature or an experimental
                     database, with a traceable reference.
* ``REFERENCE``    – tabulated reference data about elements (prices, crustal
                     abundance, supply concentration).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class EvidenceKind(StrEnum):
    DATABASE = "database"
    CALCULATED = "calculated"
    PREDICTED = "predicted"
    HEURISTIC = "heuristic"
    EXPERIMENTAL = "experimental"
    REFERENCE = "reference"

    @property
    def label(self) -> str:
        return {
            "database": "Database (computed)",
            "calculated": "Kiln-calculated",
            "predicted": "ML prediction",
            "heuristic": "Heuristic",
            "experimental": "Experimental",
            "reference": "Reference data",
        }[self.value]

    @property
    def short(self) -> str:
        return {
            "database": "DB",
            "calculated": "CALC",
            "predicted": "ML",
            "heuristic": "HEUR",
            "experimental": "EXP",
            "reference": "REF",
        }[self.value]


def utcnow() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


@dataclass(frozen=True, slots=True)
class Provenance:
    kind: EvidenceKind
    source: str
    method: str = ""
    version: str = ""
    url: str | None = None
    reference: str | None = None
    retrieved_at: str = field(default_factory=utcnow)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kind"] = self.kind.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Provenance":
        return cls(**{**data, "kind": EvidenceKind(data["kind"])})


@dataclass(frozen=True, slots=True)
class PropertyValue:
    """A single property value with units, uncertainty and provenance.

    ``uncertainty`` is a 1-sigma-equivalent spread when the producing method
    provides one.  ``interval`` is an explicit (low, high) interval with
    ``interval_level`` coverage (e.g. 0.9 for a 90 % conformal interval).
    ``None`` means *no uncertainty estimate exists* – never "zero error".
    """

    name: str
    value: float | bool | str
    unit: str
    provenance: Provenance
    uncertainty: float | None = None
    interval: tuple[float, float] | None = None
    interval_level: float | None = None

    @property
    def kind(self) -> EvidenceKind:
        return self.provenance.kind

    @property
    def numeric(self) -> float | None:
        if isinstance(self.value, bool):
            return float(self.value)
        if isinstance(self.value, (int, float)):
            return float(self.value)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "provenance": self.provenance.to_dict(),
            "uncertainty": self.uncertainty,
            "interval": list(self.interval) if self.interval else None,
            "interval_level": self.interval_level,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PropertyValue":
        return cls(
            name=data["name"],
            value=data["value"],
            unit=data["unit"],
            provenance=Provenance.from_dict(data["provenance"]),
            uncertainty=data.get("uncertainty"),
            interval=tuple(data["interval"]) if data.get("interval") else None,
            interval_level=data.get("interval_level"),
        )


# Canonical property registry: name -> (label, unit, description).
PROPERTY_REGISTRY: dict[str, tuple[str, str, str]] = {
    "formation_energy_per_atom": ("Formation energy", "eV/atom", "Energy to form the compound from elemental reference phases."),
    "energy_above_hull": ("Energy above hull", "eV/atom", "Decomposition energy to the most stable phase combination; 0 means on the convex hull."),
    "is_stable": ("On convex hull", "", "Whether the database places the entry on the convex hull."),
    "band_gap": ("Band gap", "eV", "Electronic band gap. Semi-local DFT (PBE/GGA) systematically underestimates gaps."),
    "is_gap_direct": ("Direct gap", "", "Whether the minimum gap is direct."),
    "is_metal": ("Metallic", "", "Database electronic classification (zero gap); not a conductivity measurement."),
    "density": ("Density", "g/cm³", "Crystallographic density of the unit cell."),
    "volume_per_atom": ("Volume per atom", "Å³/atom", ""),
    "total_magnetization": ("Total magnetization", "μB/f.u.", ""),
    "bulk_modulus_vrh": ("Bulk modulus (VRH)", "GPa", "Voigt–Reuss–Hill average bulk modulus from the DFT elastic tensor."),
    "shear_modulus_vrh": ("Shear modulus (VRH)", "GPa", "Voigt–Reuss–Hill average shear modulus."),
    "dielectric_total": ("Dielectric constant (total)", "", "Static dielectric constant (ionic + electronic), DFPT."),
    "refractive_index": ("Refractive index", "", ""),
    "debye_temperature": ("Debye temperature", "K", "Estimated from elastic moduli via the average sound velocity."),
    "kappa_min_clarke": ("Min. thermal conductivity (Clarke)", "W/m·K", "Clarke-model lower bound on lattice thermal conductivity."),
    "average_voltage": ("Average voltage", "V", "Average intercalation voltage vs. the working-ion metal."),
    "capacity_grav": ("Gravimetric capacity", "mAh/g", ""),
    "capacity_vol": ("Volumetric capacity", "mAh/cm³", ""),
    "energy_grav": ("Specific energy", "Wh/kg", ""),
    "max_delta_volume": ("Max volume change", "fraction", "Largest volume change across the intercalation path."),
    "stability_charge": ("Hull energy (charged)", "eV/atom", ""),
    "stability_discharge": ("Hull energy (discharged)", "eV/atom", ""),
    "pourbaix_decomposition": ("Pourbaix decomposition energy", "eV/atom", "Electrochemical decomposition driving force at the specified pH and potential."),
    "cbm_vs_vacuum": ("CBM vs. vacuum (est.)", "eV", "Conduction-band edge estimated by the Butler–Ginley electronegativity method."),
    "vbm_vs_vacuum": ("VBM vs. vacuum (est.)", "eV", "Valence-band edge estimated by the Butler–Ginley electronegativity method."),
    "cost_per_kg": ("Raw-element cost", "USD/kg", "Mass-weighted elemental price; excludes processing."),
    "hhi_production": ("Supply concentration (HHI)", "", "Mass-weighted Herfindahl–Hirschman index of element production."),
    "hhi_reserve": ("Reserve concentration (HHI)", "", ""),
    "crustal_abundance_min": ("Scarcest element abundance", "ppm", "Crustal abundance of the scarcest constituent element."),
    "critical_fraction": ("Critical-element fraction", "atom frac.", "Atomic fraction of elements on the EU 2023 critical raw materials list."),
    "hazard_flags": ("Hazard flags", "", "Constituent elements with notable toxicity / regulatory restrictions."),
    "relaxation_energy": ("Relaxation energy", "eV/atom", "Energy released relaxing the input structure with a universal potential."),
    "relaxation_volume_change": ("Relaxation volume change", "fraction", ""),
    "icsd_likelihood": ("ICSD-match likelihood", "", "Composition-model probability that a compound of this composition has an experimentally reported (ICSD) structure."),
}


def property_label(name: str) -> str:
    return PROPERTY_REGISTRY.get(name, (name.replace("_", " ").capitalize(), "", ""))[0]


def property_unit(name: str) -> str:
    return PROPERTY_REGISTRY.get(name, ("", "", ""))[1]
