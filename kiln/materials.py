from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence

from mp_api.client import MPRester
from mp_api.client.core.exceptions import MPRestError
from pymatgen.core import Element, Structure
from requests.exceptions import RequestException


SUMMARY_FIELDS = [
    "material_id",
    "formula_pretty",
    "elements",
    "band_gap",
    "formation_energy_per_atom",
    "energy_above_hull",
    "density",
    "is_stable",
    "is_metal",
    "structure",
    "symmetry",
    "cbm",
    "vbm",
    "efermi",
    "volume",
    "nsites",
]


class SearchValidationError(ValueError):
    """Raised when user-provided search criteria are invalid."""


class MaterialSearchError(RuntimeError):
    """Raised when a Materials Project query cannot be completed."""


@dataclass(frozen=True, slots=True)
class SearchCriteria:
    elements: tuple[str, ...] = ()
    formula: str | None = None
    max_energy_above_hull: float | None = None
    min_band_gap: float | None = None
    max_band_gap: float | None = None
    require_metal: bool | None = None
    limit: int = 50
    application: str = "General materials discovery"
    research_request: str = ""


@dataclass(frozen=True, slots=True)
class MaterialRecord:
    material_id: str
    formula: str
    elements: tuple[str, ...]
    band_gap: float | None
    formation_energy_per_atom: float | None
    energy_above_hull: float | None
    density: float | None
    is_stable: bool | None
    is_metal: bool | None
    structure: Structure | None
    crystal_system: str | None
    spacegroup: str | None
    cbm: float | None
    vbm: float | None
    efermi: float | None
    volume: float | None
    nsites: int | None
    score: float = 0.0
    explanations: tuple[str, ...] = ()


def parse_element_symbols(value: str) -> tuple[str, ...]:
    symbols: list[str] = []
    invalid: list[str] = []
    for item in value.split(","):
        token = item.strip()
        if not token:
            continue
        normalized = token[0].upper() + token[1:].lower()
        try:
            symbol = Element(normalized).symbol
        except ValueError:
            invalid.append(token)
            continue
        if symbol not in symbols:
            symbols.append(symbol)
    if invalid:
        raise SearchValidationError(
            f"Unrecognized element symbol(s): {', '.join(invalid)}."
        )
    return tuple(symbols)


def search_materials(
    criteria: SearchCriteria,
    api_key: str,
    rester_factory: Callable[..., Any] = MPRester,
) -> list[MaterialRecord]:
    _validate_criteria(criteria)
    if not api_key.strip():
        raise MaterialSearchError("Materials Project API key is empty.")

    band_gap = None
    if criteria.min_band_gap is not None or criteria.max_band_gap is not None:
        band_gap = (
            criteria.min_band_gap if criteria.min_band_gap is not None else 0.0,
            criteria.max_band_gap if criteria.max_band_gap is not None else 100.0,
        )
    energy_above_hull = (
        (0.0, criteria.max_energy_above_hull)
        if criteria.max_energy_above_hull is not None
        else None
    )

    try:
        with rester_factory(api_key=api_key) as mpr:
            documents = mpr.materials.summary.search(
                elements=list(criteria.elements) or None,
                formula=criteria.formula,
                band_gap=band_gap,
                energy_above_hull=energy_above_hull,
                is_metal=criteria.require_metal,
                fields=SUMMARY_FIELDS,
                num_chunks=1,
                chunk_size=criteria.limit,
                all_fields=False,
            )
    except RequestException as error:
        raise _request_error(error) from error
    except MPRestError as error:
        raise _mp_error(error) from error

    return [_record_from_document(document) for document in documents]


def rank_materials(
    records: Sequence[MaterialRecord], criteria: SearchCriteria
) -> list[MaterialRecord]:
    ranked: list[MaterialRecord] = []
    for record in records:
        parts: list[tuple[float, float]] = []
        explanations: list[str] = []

        if criteria.elements:
            matching_elements = set(criteria.elements).issubset(record.elements)
            parts.append((0.3, float(matching_elements)))
            if matching_elements:
                explanations.append(
                    "Contains every element specified in the composition search."
                )

        if record.energy_above_hull is not None:
            stability_score = 1.0 - min(max(record.energy_above_hull, 0.0) / 0.5, 1.0)
            parts.append((0.5, stability_score))
            explanations.append(
                f"Materials Project energy above hull is "
                f"{record.energy_above_hull:.3f} eV/atom (computed stability proxy)."
            )
            if (
                criteria.max_energy_above_hull is not None
                and record.energy_above_hull <= criteria.max_energy_above_hull
            ):
                explanations.append("Within the selected energy-above-hull limit.")

        if record.band_gap is not None and (
            criteria.min_band_gap is not None or criteria.max_band_gap is not None
        ):
            min_gap = criteria.min_band_gap or 0.0
            max_gap = criteria.max_band_gap if criteria.max_band_gap is not None else 100.0
            matches_gap = min_gap <= record.band_gap <= max_gap
            parts.append((0.2, float(matches_gap)))
            explanations.append(
                f"Computed band gap is {record.band_gap:.3f} eV "
                f"({'within' if matches_gap else 'outside'} the selected range)."
            )

        if criteria.require_metal is not None and record.is_metal is not None:
            matches_character = record.is_metal is criteria.require_metal
            parts.append((0.2, float(matches_character)))
            if matches_character:
                explanations.append(
                    "Matches the requested Materials Project metallicity "
                    "classification; this is not a conductivity measurement."
                )

        score = (
            sum(weight * value for weight, value in parts)
            / sum(weight for weight, _ in parts)
            if parts
            else 0.0
        )
        if not explanations:
            explanations.append("No matching computed properties were available to explain.")
        ranked.append(replace(record, score=score, explanations=tuple(explanations)))

    return sorted(
        ranked,
        key=lambda record: (
            -record.score,
            record.energy_above_hull is None,
            record.energy_above_hull if record.energy_above_hull is not None else 0.0,
            record.material_id,
        ),
    )


def _validate_criteria(criteria: SearchCriteria) -> None:
    if not criteria.elements and not (criteria.formula and criteria.formula.strip()):
        raise SearchValidationError("Enter at least one element or a formula.")
    if not 1 <= criteria.limit <= 100:
        raise SearchValidationError("Candidate limit must be between 1 and 100.")
    if (
        criteria.max_energy_above_hull is not None
        and criteria.max_energy_above_hull < 0
    ):
        raise SearchValidationError("Maximum energy above hull cannot be negative.")
    if (
        criteria.min_band_gap is not None
        and criteria.max_band_gap is not None
        and criteria.min_band_gap > criteria.max_band_gap
    ):
        raise SearchValidationError("Minimum band gap cannot exceed maximum band gap.")


def _record_from_document(document: Any) -> MaterialRecord:
    structure = _get(document, "structure")
    symmetry = _get(document, "symmetry")
    elements = tuple(
        sorted(
            element.symbol if hasattr(element, "symbol") else str(element)
            for element in (_get(document, "elements") or ())
        )
    )
    material_id = _get(document, "material_id")
    formula = _get(document, "formula_pretty")
    if material_id is None or formula is None:
        raise MaterialSearchError(
            "Materials Project returned a record missing its material ID or formula."
        )
    return MaterialRecord(
        material_id=str(material_id),
        formula=str(formula),
        elements=elements,
        band_gap=_as_float(_get(document, "band_gap")),
        formation_energy_per_atom=_as_float(
            _get(document, "formation_energy_per_atom")
        ),
        energy_above_hull=_as_float(_get(document, "energy_above_hull")),
        density=_as_float(_get(document, "density")),
        is_stable=_as_bool(_get(document, "is_stable")),
        is_metal=_as_bool(_get(document, "is_metal")),
        structure=structure if isinstance(structure, Structure) else None,
        crystal_system=_as_text(_get(symmetry, "crystal_system")),
        spacegroup=_as_text(_get(symmetry, "symbol")),
        cbm=_as_float(_get(document, "cbm")),
        vbm=_as_float(_get(document, "vbm")),
        efermi=_as_float(_get(document, "efermi")),
        volume=_as_float(
            structure.volume if isinstance(structure, Structure) else _get(document, "volume")
        ),
        nsites=(
            len(structure)
            if isinstance(structure, Structure)
            else _as_int(_get(document, "nsites"))
        ),
    )


def _get(value: Any, name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_text(value: Any) -> str | None:
    return str(value) if value is not None else None


def _request_error(error: RequestException) -> MaterialSearchError:
    response = error.response
    status_code = response.status_code if response is not None else None
    if status_code == 429:
        retry_after = response.headers.get("Retry-After")
        suffix = f" Retry after {retry_after} seconds." if retry_after else ""
        return MaterialSearchError(
            f"Materials Project rate limit reached.{suffix} Please wait before retrying."
        )
    if status_code in (401, 403):
        return MaterialSearchError(
            "Materials Project authentication failed. Check the MP_API_KEY secret."
        )
    if status_code is not None and status_code >= 500:
        return MaterialSearchError(
            f"Materials Project is temporarily unavailable (HTTP {status_code}). "
            "Please try again later."
        )
    if status_code is not None:
        return MaterialSearchError(
            f"Materials Project request failed (HTTP {status_code}): {error}"
        )
    return MaterialSearchError(f"Could not connect to Materials Project: {error}")


def _mp_error(error: MPRestError) -> MaterialSearchError:
    message = str(error)
    normalized = message.casefold()
    if "429" in normalized or "rate limit" in normalized:
        return MaterialSearchError(
            "Materials Project rate limit reached after automatic client retries. "
            "Please wait before retrying."
        )
    if "401" in normalized or "403" in normalized:
        return MaterialSearchError(
            "Materials Project authentication failed. Check the MP_API_KEY secret."
        )
    if any(f"status code {status}" in normalized for status in (500, 502, 503, 504)):
        return MaterialSearchError(
            "Materials Project is temporarily unavailable after automatic client "
            "retries. Please try again later."
        )
    if "timed out" in normalized or "timeout" in normalized:
        return MaterialSearchError(
            "Materials Project request timed out. Please try again with a smaller search."
        )
    return MaterialSearchError(
        f"Materials Project rejected the search request: {message}"
    )
