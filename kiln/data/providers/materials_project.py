"""Materials Project provider (mp-api).

Values are GGA/GGA+U(+r2SCAN mixing) DFT results with the MP2020 correction
scheme, as served by the Materials Project database at retrieval time.
"""

from __future__ import annotations

from typing import Any, Callable

from mp_api.client import MPRester
from mp_api.client.core.exceptions import MPRestError
from pymatgen.core import Structure
from requests.exceptions import RequestException

from kiln.config import get_settings, log
from kiln.core.material import Material, db_value, make_material
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance
from kiln.data.cache import DiskCache
from kiln.data.providers.base import MaterialQuery, MaterialsProvider, ProviderError, ProviderStatus

SOURCE = "mp"
SUMMARY_FIELDS = [
    "material_id", "formula_pretty", "composition", "structure", "symmetry",
    "band_gap", "is_gap_direct", "formation_energy_per_atom", "energy_above_hull",
    "is_stable", "is_metal", "density", "volume", "nsites", "total_magnetization",
    "ordering", "bulk_modulus", "shear_modulus", "e_total", "n", "theoretical",
    "database_IDs", "deprecated", "efermi",
]
ELECTRODE_FIELDS = [
    "battery_id", "working_ion", "framework_formula", "formula_charge", "formula_discharge",
    "id_charge", "id_discharge", "average_voltage", "capacity_grav", "capacity_vol",
    "energy_grav", "max_delta_volume", "stability_charge", "stability_discharge",
    "material_ids",
]


def _provenance(field: str = "") -> Provenance:
    method = {
        "band_gap": "DFT (GGA/GGA+U); semi-local functionals underestimate band gaps",
        "formation_energy_per_atom": "DFT (GGA/GGA+U/r2SCAN mixing) with MP2020 energy corrections",
        "energy_above_hull": "Convex hull of MP2020-corrected DFT energies",
        "bulk_modulus_vrh": "DFT elastic tensor, Voigt–Reuss–Hill average",
        "shear_modulus_vrh": "DFT elastic tensor, Voigt–Reuss–Hill average",
        "dielectric_total": "DFPT static dielectric tensor (trace/3)",
    }.get(field, "DFT (Materials Project workflow)")
    return Provenance(
        EvidenceKind.DATABASE,
        source="Materials Project",
        method=method,
        reference="Jain et al., APL Mater. 1, 011002 (2013)",
        url="https://next-gen.materialsproject.org",
    )


def _get(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def document_to_material(doc: Any) -> Material:
    material_id = str(_get(doc, "material_id") or "")
    if not material_id:
        raise ProviderError("Materials Project returned a record without a material ID.")
    structure = _get(doc, "structure")
    if isinstance(structure, dict):
        structure = Structure.from_dict(structure)
    if not isinstance(structure, Structure):
        structure = None
    composition = _get(doc, "composition") or (structure.composition if structure else _get(doc, "formula_pretty"))
    symmetry = _get(doc, "symmetry")

    props: list[PropertyValue | None] = [
        db_value("formation_energy_per_atom", _get(doc, "formation_energy_per_atom"), "eV/atom", _provenance("formation_energy_per_atom")),
        db_value("energy_above_hull", _get(doc, "energy_above_hull"), "eV/atom", _provenance("energy_above_hull")),
        db_value("band_gap", _get(doc, "band_gap"), "eV", _provenance("band_gap")),
        db_value("density", _get(doc, "density"), "g/cm³", _provenance()),
        db_value("total_magnetization", _get(doc, "total_magnetization"), "μB/f.u.", _provenance()),
        db_value("efermi", _get(doc, "efermi"), "eV", _provenance()),
        db_value("dielectric_total", _get(doc, "e_total"), "", _provenance("dielectric_total")),
        db_value("refractive_index", _get(doc, "n"), "", _provenance()),
    ]
    for flag in ("is_stable", "is_metal", "is_gap_direct", "theoretical"):
        value = _get(doc, flag)
        if isinstance(value, bool):
            props.append(PropertyValue(flag, value, "", _provenance()))
    nsites = len(structure) if structure else _get(doc, "nsites")
    volume = structure.volume if structure else _get(doc, "volume")
    if volume and nsites:
        props.append(db_value("volume_per_atom", float(volume) / int(nsites), "Å³/atom", _provenance()))
    for key, name in (("bulk_modulus", "bulk_modulus_vrh"), ("shear_modulus", "shear_modulus_vrh")):
        modulus = _get(doc, key)
        props.append(db_value(name, _get(modulus, "vrh"), "GPa", _provenance(name)))
    ordering = _get(doc, "ordering")
    if ordering is not None:
        props.append(PropertyValue("magnetic_ordering", str(getattr(ordering, "value", ordering)), "", _provenance()))

    db_ids = _get(doc, "database_IDs") or {}
    icsd = tuple(str(x) for x in (db_ids.get("icsd") or [])) if isinstance(db_ids, dict) else ()
    crystal_system = _get(symmetry, "crystal_system")
    return make_material(
        source=SOURCE,
        source_id=material_id,
        composition=composition,
        structure=structure,
        properties=[p for p in props if p is not None],
        spacegroup_symbol=_get(symmetry, "symbol"),
        spacegroup_number=_get(symmetry, "number"),
        crystal_system=str(getattr(crystal_system, "value", crystal_system)) if crystal_system else None,
        experimental_refs=icsd,
        source_url=f"https://next-gen.materialsproject.org/materials/{material_id}",
    )


class MaterialsProjectProvider(MaterialsProvider):
    name = "Materials Project"
    description = "~150k inorganic compounds with DFT thermodynamic, electronic, elastic and dielectric data."

    def __init__(
        self,
        api_key: str | None = None,
        rester_factory: Callable[..., Any] = MPRester,
        cache: DiskCache | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else get_settings().mp_api_key
        self.rester_factory = rester_factory
        self.cache = cache

    # ------------------------------------------------------------------
    def status(self) -> ProviderStatus:
        if not self.api_key:
            return ProviderStatus(self.name, False, "MP_API_KEY is not configured.")
        return ProviderStatus(self.name, True, "API key configured.")

    def _rester(self):
        if not self.api_key:
            raise ProviderError("Materials Project access is not configured. Set MP_API_KEY in the environment or .streamlit/secrets.toml.")
        return self.rester_factory(api_key=self.api_key)

    def _cached(self, namespace: str, query: Any, compute: Callable[[], Any]) -> Any:
        if self.cache is None:
            return compute()
        return self.cache.get_or_compute(namespace, query, compute)

    # ------------------------------------------------------------------
    def search(self, query: MaterialQuery) -> list[Material]:
        query.validate()
        kwargs: dict[str, Any] = {}
        if query.material_ids:
            kwargs["material_ids"] = list(query.material_ids)
        if query.chemsys:
            kwargs["chemsys"] = query.chemsys
        elif query.elements:
            kwargs["elements"] = list(query.elements)
        if query.exclude_elements:
            kwargs["exclude_elements"] = list(query.exclude_elements)
        if query.formula:
            kwargs["formula"] = query.formula
        if query.max_energy_above_hull is not None:
            kwargs["energy_above_hull"] = (0.0, float(query.max_energy_above_hull))
        lo, hi = query.band_gap
        if lo is not None or hi is not None:
            kwargs["band_gap"] = (float(lo or 0.0), float(hi if hi is not None else 100.0))
        if query.is_metal is not None:
            kwargs["is_metal"] = query.is_metal
        nlo, nhi = query.num_elements
        if nlo is not None or nhi is not None:
            kwargs["num_elements"] = (int(nlo or 1), int(nhi or 10))
        if query.theoretical is not None:
            kwargs["theoretical"] = query.theoretical
        kwargs["deprecated"] = False

        def compute() -> list[dict]:
            docs = self._call(
                lambda mpr: mpr.materials.summary.search(
                    **kwargs,
                    fields=SUMMARY_FIELDS,
                    num_chunks=max(1, -(-query.limit // 1000)),
                    chunk_size=min(query.limit, 1000),
                    all_fields=False,
                )
            )
            return [document_to_material(doc).to_dict() for doc in list(docs)[: query.limit]]

        rows = self._cached("mp.summary", {**kwargs, "limit": query.limit}, compute)
        return [Material.from_dict(row) for row in rows]

    # ------------------------------------------------------------------
    def insertion_electrodes(self, working_ion: str, elements: tuple[str, ...] = (), exclude_elements: tuple[str, ...] = (), limit: int = 300) -> list[dict]:
        """Raw insertion-electrode records (voltage, capacity, volume change)."""
        kwargs: dict[str, Any] = {"working_ion": working_ion}
        if elements:
            kwargs["elements"] = list(elements)
        if exclude_elements:
            kwargs["exclude_elements"] = list(exclude_elements)

        def compute() -> list[dict]:
            docs = self._call(
                lambda mpr: mpr.materials.insertion_electrodes.search(
                    **kwargs, fields=ELECTRODE_FIELDS, num_chunks=1, chunk_size=limit, all_fields=False
                )
            )
            out = []
            for doc in list(docs)[:limit]:
                row = {f: _get(doc, f) for f in ELECTRODE_FIELDS}
                row["working_ion"] = str(getattr(row["working_ion"], "symbol", row["working_ion"]))
                row["material_ids"] = [str(m) for m in (row.get("material_ids") or [])]
                for k in ("id_charge", "id_discharge", "battery_id"):
                    row[k] = str(row[k]) if row[k] is not None else None
                out.append(row)
            return out

        return self._cached("mp.electrodes", {**kwargs, "limit": limit}, compute)

    def pourbaix_entries(self, chemsys: str) -> list[dict]:
        def compute() -> list[dict]:
            entries = self._call(lambda mpr: mpr.get_pourbaix_entries(chemsys.split("-")))
            return [e.as_dict() for e in entries]

        return self._cached("mp.pourbaix", {"chemsys": chemsys}, compute)

    def chemsys_structures(self, chemsys: str, max_energy_above_hull: float = 0.1) -> list[dict]:
        """Near-hull MP structures in a chemical system and all its subsystems
        (used to build model-consistent convex hulls)."""
        elements = chemsys.split("-")
        from itertools import combinations

        systems = ["-".join(sorted(c)) for r in range(1, len(elements) + 1) for c in combinations(elements, r)]

        def compute() -> list[dict]:
            docs = self._call(
                lambda mpr: mpr.materials.summary.search(
                    chemsys=systems, energy_above_hull=(0.0, max_energy_above_hull), deprecated=False,
                    fields=["material_id", "structure", "formation_energy_per_atom"], all_fields=False,
                )
            )
            return [{"material_id": str(d.material_id), "structure": d.structure.as_dict(), "formation_energy_per_atom": d.formation_energy_per_atom} for d in docs if d.structure is not None]

        return self._cached("mp.chemsys_structures", {"systems": systems, "max_hull": max_energy_above_hull}, compute)

    def chemsys_entries(self, chemsys: str) -> list[dict]:
        """Formation energies of all MP entries in a chemical system (and its
        subsystems) for building convex hulls of user candidates."""
        elements = chemsys.split("-")
        from itertools import combinations

        systems = ["-".join(sorted(c)) for r in range(1, len(elements) + 1) for c in combinations(elements, r)]

        def compute() -> list[dict]:
            docs = self._call(
                lambda mpr: mpr.materials.summary.search(
                    chemsys=systems,
                    fields=["material_id", "composition", "formation_energy_per_atom", "energy_above_hull"],
                    deprecated=False,
                    all_fields=False,
                )
            )
            return [
                {
                    "material_id": str(d.material_id),
                    "composition": {str(k): float(v) for k, v in d.composition.items()},
                    "formation_energy_per_atom": d.formation_energy_per_atom,
                    "energy_above_hull": d.energy_above_hull,
                }
                for d in docs
                if d.formation_energy_per_atom is not None
            ]

        return self._cached("mp.chemsys", {"systems": systems}, compute)

    # ------------------------------------------------------------------
    def _call(self, fn: Callable[[Any], Any]) -> Any:
        try:
            with self._rester() as mpr:
                return fn(mpr)
        except ProviderError:
            raise
        except RequestException as error:
            raise _request_error(error) from error
        except MPRestError as error:
            raise _mp_error(error) from error
        except Exception as error:  # client-library failures must surface, not crash the pipeline
            log.warning("Materials Project client error: %s: %s", type(error).__name__, error)
            raise ProviderError(f"Materials Project client error ({type(error).__name__}): {str(error)[:200]}") from error


def _request_error(error: RequestException) -> ProviderError:
    response = error.response
    status_code = response.status_code if response is not None else None
    if status_code == 429:
        retry_after = response.headers.get("Retry-After")
        suffix = f" Retry after {retry_after} seconds." if retry_after else ""
        return ProviderError(f"Materials Project rate limit reached.{suffix} Please wait before retrying.")
    if status_code in (401, 403):
        return ProviderError("Materials Project authentication failed. Check the MP_API_KEY secret.")
    if status_code is not None and status_code >= 500:
        return ProviderError(f"Materials Project is temporarily unavailable (HTTP {status_code}). Please try again later.")
    if status_code is not None:
        return ProviderError(f"Materials Project request failed (HTTP {status_code}).")
    log.warning("MP connection error: %s", type(error).__name__)
    return ProviderError(f"Could not connect to Materials Project ({type(error).__name__}).")


def _mp_error(error: MPRestError) -> ProviderError:
    message = str(error)
    normalized = message.casefold()
    if "429" in normalized or "rate limit" in normalized:
        return ProviderError("Materials Project rate limit reached after automatic client retries. Please wait before retrying.")
    if "401" in normalized or "403" in normalized:
        return ProviderError("Materials Project authentication failed. Check the MP_API_KEY secret.")
    if any(f"status code {s}" in normalized for s in (500, 502, 503, 504)):
        return ProviderError("Materials Project is temporarily unavailable after automatic client retries. Please try again later.")
    if "timed out" in normalized or "timeout" in normalized:
        return ProviderError("Materials Project request timed out. Please try again with a smaller search.")
    return ProviderError(f"Materials Project rejected the request: {message[:300]}")
