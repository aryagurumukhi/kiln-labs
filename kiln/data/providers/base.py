"""Provider interface.

Every external data source implements :class:`MaterialsProvider` and returns
normalised :class:`~kiln.core.material.Material` objects.  The screening
engine never talks to a client library directly, so adding a database means
adding one provider class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from pymatgen.core import Element

from kiln.core.material import Material


class ProviderError(RuntimeError):
    """Raised when a provider cannot complete a request.  Messages are written
    for end users and never include secrets."""


class QueryValidationError(ValueError):
    """Raised for invalid user query parameters."""


@dataclass(frozen=True, slots=True)
class MaterialQuery:
    elements: tuple[str, ...] = ()          # must contain all
    exclude_elements: tuple[str, ...] = ()  # must contain none
    chemsys: str | None = None              # exact chemical system, e.g. "Fe-Ni-O"
    formula: str | None = None
    material_ids: tuple[str, ...] = ()
    max_energy_above_hull: float | None = None
    band_gap: tuple[float | None, float | None] = (None, None)
    is_metal: bool | None = None
    num_elements: tuple[int | None, int | None] = (None, None)
    theoretical: bool | None = None         # MP: False = has ICSD match
    limit: int = 100
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        for symbol in (*self.elements, *self.exclude_elements):
            try:
                Element(symbol)
            except ValueError as error:
                raise QueryValidationError(f"Unknown element symbol: {symbol!r}") from error
        if set(self.elements) & set(self.exclude_elements):
            raise QueryValidationError("An element cannot be both required and excluded.")
        if not (self.elements or self.chemsys or self.formula or self.material_ids):
            raise QueryValidationError("Specify at least one element, chemical system, formula or material ID.")
        if not 1 <= self.limit <= 2000:
            raise QueryValidationError("Result limit must be between 1 and 2000.")
        if self.max_energy_above_hull is not None and self.max_energy_above_hull < 0:
            raise QueryValidationError("Maximum energy above hull cannot be negative.")
        lo, hi = self.band_gap
        if lo is not None and hi is not None and lo > hi:
            raise QueryValidationError("Minimum band gap cannot exceed maximum band gap.")


@dataclass(frozen=True, slots=True)
class ProviderStatus:
    name: str
    available: bool
    detail: str


class MaterialsProvider(ABC):
    name: str = "provider"
    description: str = ""

    @abstractmethod
    def status(self) -> ProviderStatus: ...

    @abstractmethod
    def search(self, query: MaterialQuery) -> list[Material]: ...

    def get(self, source_id: str) -> Material | None:
        results = self.search(MaterialQuery(material_ids=(source_id,), limit=1))
        return results[0] if results else None
