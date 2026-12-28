"""Unified internal materials representation.

A :class:`Material` is provider-agnostic.  Records from Materials Project,
OPTIMADE databases (Alexandria, OQMD, …) and user-uploaded candidate files all
normalise into this shape so that they can be validated, deduplicated, scored
and compared by the same code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable

from pymatgen.core import Composition, Structure

from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"severity": self.severity, "code": self.code, "message": self.message}


@dataclass(frozen=True, slots=True)
class Material:
    source: str
    source_id: str
    formula: str
    composition: dict[str, float]
    structure: Structure | None = None
    spacegroup_symbol: str | None = None
    spacegroup_number: int | None = None
    crystal_system: str | None = None
    properties: dict[str, PropertyValue] = field(default_factory=dict)
    experimental_refs: tuple[str, ...] = ()
    source_url: str | None = None
    aliases: tuple[str, ...] = ()
    issues: tuple[ValidationIssue, ...] = ()
    tags: tuple[str, ...] = ()
    checks: tuple[dict, ...] = ()   # physics gate results (kiln.science.validation)

    # ---- identity -------------------------------------------------------
    @property
    def uid(self) -> str:
        return f"{self.source}:{self.source_id}"

    @property
    def elements(self) -> tuple[str, ...]:
        return tuple(sorted(self.composition))

    @property
    def chemsys(self) -> str:
        return "-".join(self.elements)

    @property
    def nsites(self) -> int | None:
        return len(self.structure) if self.structure is not None else None

    @property
    def label(self) -> str:
        return f"{self.formula} · {self.source_id}"

    # ---- property access ------------------------------------------------
    def prop(self, name: str) -> PropertyValue | None:
        return self.properties.get(name)

    def value(self, name: str) -> float | bool | str | None:
        pv = self.properties.get(name)
        return pv.value if pv is not None else None

    def numeric(self, name: str) -> float | None:
        pv = self.properties.get(name)
        return pv.numeric if pv is not None else None

    def with_properties(self, values: Iterable[PropertyValue], overwrite: bool = False) -> "Material":
        merged = dict(self.properties)
        for pv in values:
            existing = merged.get(pv.name)
            # Never let a prediction or heuristic silently replace database or
            # experimental evidence for the same property.
            if existing is not None and not overwrite:
                if _evidence_rank(existing.kind) >= _evidence_rank(pv.kind):
                    merged.setdefault(f"{pv.name}__{pv.kind.value}", pv)
                    continue
            merged[pv.name] = pv
        return replace(self, properties=merged)

    def with_issues(self, issues: Iterable[ValidationIssue]) -> "Material":
        return replace(self, issues=tuple(self.issues) + tuple(issues))

    def alternate(self, name: str, kind: EvidenceKind) -> PropertyValue | None:
        """A secondary value for ``name`` of a different evidence kind (e.g.
        the ML prediction kept alongside a database value)."""
        pv = self.properties.get(name)
        if pv is not None and pv.kind == kind:
            return pv
        return self.properties.get(f"{name}__{kind.value}")

    # ---- serialisation --------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_id": self.source_id,
            "formula": self.formula,
            "composition": self.composition,
            "structure": self.structure.as_dict() if self.structure is not None else None,
            "spacegroup_symbol": self.spacegroup_symbol,
            "spacegroup_number": self.spacegroup_number,
            "crystal_system": self.crystal_system,
            "properties": {k: v.to_dict() for k, v in self.properties.items()},
            "experimental_refs": list(self.experimental_refs),
            "source_url": self.source_url,
            "aliases": list(self.aliases),
            "issues": [i.to_dict() for i in self.issues],
            "tags": list(self.tags),
            "checks": list(self.checks),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Material":
        return cls(
            source=data["source"],
            source_id=data["source_id"],
            formula=data["formula"],
            composition=dict(data["composition"]),
            structure=Structure.from_dict(data["structure"]) if data.get("structure") else None,
            spacegroup_symbol=data.get("spacegroup_symbol"),
            spacegroup_number=data.get("spacegroup_number"),
            crystal_system=data.get("crystal_system"),
            properties={k: PropertyValue.from_dict(v) for k, v in data.get("properties", {}).items()},
            experimental_refs=tuple(data.get("experimental_refs", ())),
            source_url=data.get("source_url"),
            aliases=tuple(data.get("aliases", ())),
            issues=tuple(ValidationIssue(**i) for i in data.get("issues", ())),
            tags=tuple(data.get("tags", ())),
            checks=tuple(data.get("checks", ())),
        )


_RANK = {
    EvidenceKind.EXPERIMENTAL: 5,
    EvidenceKind.DATABASE: 4,
    EvidenceKind.CALCULATED: 3,
    EvidenceKind.PREDICTED: 2,
    EvidenceKind.REFERENCE: 2,
    EvidenceKind.HEURISTIC: 1,
}


def _evidence_rank(kind: EvidenceKind) -> int:
    return _RANK[kind]


def reduced_formula(composition: dict[str, float]) -> str:
    return Composition(composition).reduced_formula


def make_material(
    *,
    source: str,
    source_id: str,
    composition: Composition | dict[str, float] | str,
    structure: Structure | None = None,
    properties: Iterable[PropertyValue] = (),
    **kwargs: Any,
) -> Material:
    comp = Composition(composition)
    comp_dict = {str(el): float(amt) for el, amt in comp.element_composition.items()}
    return Material(
        source=source,
        source_id=source_id,
        formula=comp.reduced_formula,
        composition=comp_dict,
        structure=structure,
        properties={pv.name: pv for pv in properties},
        **kwargs,
    )


def db_value(name: str, value: Any, unit: str, provenance: Provenance, **kwargs: Any) -> PropertyValue | None:
    """Build a PropertyValue, returning ``None`` for missing/non-finite data so
    missing values stay missing instead of becoming zeros."""
    if value is None:
        return None
    if isinstance(value, bool):
        return PropertyValue(name, value, unit, provenance, **kwargs)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return PropertyValue(name, number, unit, provenance, **kwargs)
