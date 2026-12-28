"""Generic OPTIMADE provider.

OPTIMADE (https://www.optimade.org) is a common REST specification served by
many materials databases.  One client therefore gives Kiln access to
Alexandria, OQMD, and others.  Database-specific property fields (prefixed
``_alexandria_``, ``_oqmd_`` …) are mapped per endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import requests
from pymatgen.core import Composition, Lattice, Structure

from kiln.config import log
from kiln.core.material import Material, db_value, make_material
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance
from kiln.data.cache import DiskCache
from kiln.data.providers.base import MaterialQuery, MaterialsProvider, ProviderError, ProviderStatus


@dataclass(frozen=True, slots=True)
class OptimadeEndpoint:
    key: str
    name: str
    base_url: str
    reference: str
    method: str
    web_url: str
    # canonical property name -> (endpoint field, unit)
    field_map: dict[str, tuple[str, str]] = field(default_factory=dict)
    hull_field: str | None = None
    gap_field: str | None = None
    spacegroup_field: str | None = None
    timeout: float = 30.0


ALEXANDRIA_PBE = OptimadeEndpoint(
    key="alex",
    name="Alexandria (PBE)",
    base_url="https://alexandria.icams.rub.de/pbe/v1",
    reference="Schmidt et al., Sci. Data 9, 64 (2022); Adv. Mater. 35, 2210788 (2023)",
    method="DFT (PBE, VASP), Materials-Project-compatible corrections",
    web_url="https://alexandria.icams.rub.de",
    field_map={
        "formation_energy_per_atom": ("_alexandria_formation_energy_per_atom", "eV/atom"),
        "energy_above_hull": ("_alexandria_hull_distance", "eV/atom"),
        "band_gap": ("_alexandria_band_gap", "eV"),
        "total_magnetization": ("_alexandria_magnetization", "μB/f.u."),
    },
    hull_field="_alexandria_hull_distance",
    gap_field="_alexandria_band_gap",
    spacegroup_field="_alexandria_space_group",
)

OQMD = OptimadeEndpoint(
    key="oqmd",
    name="OQMD",
    base_url="https://oqmd.org/optimade/v1",
    reference="Saal et al., JOM 65, 1501 (2013); Kirklin et al., npj Comput. Mater. 1, 15010 (2015)",
    method="DFT (PBE/PBE+U, VASP), OQMD fitted chemical potentials",
    web_url="https://oqmd.org",
    field_map={
        "formation_energy_per_atom": ("_oqmd_delta_e", "eV/atom"),
        "energy_above_hull": ("_oqmd_stability", "eV/atom"),
        "band_gap": ("_oqmd_band_gap", "eV"),
    },
    hull_field="_oqmd_stability",
    gap_field="_oqmd_band_gap",
    spacegroup_field="_oqmd_spacegroup",
    timeout=45.0,
)

ENDPOINTS = {e.key: e for e in (ALEXANDRIA_PBE, OQMD)}


def build_filter(query: MaterialQuery, endpoint: OptimadeEndpoint) -> str:
    clauses: list[str] = []
    if query.chemsys:
        els = query.chemsys.split("-")
        clauses.append("elements HAS ALL " + ",".join(f'"{e}"' for e in els))
        clauses.append(f"nelements={len(els)}")
    elif query.elements:
        clauses.append("elements HAS ALL " + ",".join(f'"{e}"' for e in query.elements))
    if query.exclude_elements:
        clauses.append("NOT elements HAS ANY " + ",".join(f'"{e}"' for e in query.exclude_elements))
    if query.formula:
        reduced = Composition(query.formula).reduced_composition.alphabetical_formula.replace(" ", "")
        clauses.append(f'chemical_formula_reduced="{reduced}"')
    if query.material_ids:
        clauses.append("(" + " OR ".join(f'id="{i}"' for i in query.material_ids) + ")")
    nlo, nhi = query.num_elements
    if nlo is not None:
        clauses.append(f"nelements>={int(nlo)}")
    if nhi is not None:
        clauses.append(f"nelements<={int(nhi)}")
    if query.max_energy_above_hull is not None and endpoint.hull_field:
        clauses.append(f"{endpoint.hull_field}<={float(query.max_energy_above_hull)}")
    lo, hi = query.band_gap
    if endpoint.gap_field:
        if lo is not None:
            clauses.append(f"{endpoint.gap_field}>={float(lo)}")
        if hi is not None:
            clauses.append(f"{endpoint.gap_field}<={float(hi)}")
    return " AND ".join(clauses)


def entry_to_material(entry: dict[str, Any], endpoint: OptimadeEndpoint) -> Material:
    attrs = entry.get("attributes", {})
    source_id = str(entry.get("id"))
    structure = None
    lattice = attrs.get("lattice_vectors")
    positions = attrs.get("cartesian_site_positions")
    species_at_sites = attrs.get("species_at_sites")
    if lattice and positions and species_at_sites:
        species_map: dict[str, Any] = {}
        for sp in attrs.get("species") or []:
            symbols = sp.get("chemical_symbols", [])
            conc = sp.get("concentration", [1.0] * len(symbols))
            real = {s: c for s, c in zip(symbols, conc) if s not in ("X", "vacancy")}
            species_map[sp["name"]] = real if len(real) > 1 else (next(iter(real)) if real else None)
        site_species = [species_map.get(name, name) for name in species_at_sites]
        if all(site_species):
            try:
                structure = Structure(Lattice(np.array(lattice, dtype=float)), site_species, np.array(positions, dtype=float), coords_are_cartesian=True)
            except (ValueError, TypeError) as error:
                log.warning("Could not build structure for %s: %s", source_id, error)
    formula = attrs.get("chemical_formula_reduced") or attrs.get("chemical_formula_descriptive")
    composition = structure.composition if structure is not None else Composition(formula)
    prov = Provenance(EvidenceKind.DATABASE, source=endpoint.name, method=endpoint.method, reference=endpoint.reference, url=endpoint.web_url)
    props: list[PropertyValue | None] = [
        db_value(name, attrs.get(fld), unit, prov) for name, (fld, unit) in endpoint.field_map.items()
    ]
    hull = attrs.get(endpoint.hull_field) if endpoint.hull_field else None
    if hull is not None:
        props.append(PropertyValue("is_stable", float(hull) <= 1e-6, "", prov))
    gap = attrs.get(endpoint.gap_field) if endpoint.gap_field else None
    if gap is not None:
        props.append(PropertyValue("is_metal", float(gap) <= 0.0, "", prov))
    direct = attrs.get("_alexandria_band_gap_direct")
    if gap is not None and direct is not None:
        try:
            props.append(PropertyValue("is_gap_direct", abs(float(direct) - float(gap)) < 1e-3 and float(gap) > 0, "", prov))
        except (TypeError, ValueError):
            pass
    if structure is not None:
        props.append(db_value("density", float(structure.density), "g/cm³", prov))
        props.append(db_value("volume_per_atom", structure.volume / len(structure), "Å³/atom", prov))
    spg = attrs.get(endpoint.spacegroup_field) if endpoint.spacegroup_field else None
    spg_number = int(spg) if isinstance(spg, (int, float)) or (isinstance(spg, str) and spg.isdigit()) else None
    return make_material(
        source=endpoint.key,
        source_id=source_id,
        composition=composition,
        structure=structure,
        properties=[p for p in props if p is not None],
        spacegroup_number=spg_number,
        source_url=endpoint.web_url,
    )


class OptimadeProvider(MaterialsProvider):
    def __init__(self, endpoint: OptimadeEndpoint, cache: DiskCache | None = None, session: requests.Session | None = None) -> None:
        self.endpoint = endpoint
        self.name = endpoint.name
        self.description = f"OPTIMADE endpoint {endpoint.base_url}"
        self.cache = cache
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "KilnLabs-materials-client/0.2")

    def status(self) -> ProviderStatus:
        try:
            resp = self.session.get(f"{self.endpoint.base_url}/info", timeout=10)
            ok = resp.status_code == 200
            return ProviderStatus(self.name, ok, "Reachable." if ok else f"HTTP {resp.status_code}")
        except requests.RequestException as error:
            return ProviderStatus(self.name, False, f"Unreachable ({type(error).__name__}).")

    def search(self, query: MaterialQuery) -> list[Material]:
        query.validate()
        filt = build_filter(query, self.endpoint)

        def compute() -> list[dict]:
            materials: list[dict] = []
            url: str | None = f"{self.endpoint.base_url}/structures"
            params: dict[str, Any] | None = {"filter": filt, "page_limit": min(query.limit, 100)}
            while url and len(materials) < query.limit:
                try:
                    resp = self.session.get(url, params=params, timeout=self.endpoint.timeout)
                except requests.RequestException as error:
                    raise ProviderError(f"{self.name} is unreachable ({type(error).__name__}).") from error
                if resp.status_code != 200:
                    detail = ""
                    try:
                        detail = resp.json().get("errors", [{}])[0].get("detail", "")[:200]
                    except ValueError:
                        pass
                    raise ProviderError(f"{self.name} returned HTTP {resp.status_code}. {detail}".strip())
                payload = resp.json()
                for entry in payload.get("data", []):
                    try:
                        materials.append(entry_to_material(entry, self.endpoint).to_dict())
                    except (ValueError, KeyError) as error:
                        log.warning("Skipping malformed %s entry %s: %s", self.name, entry.get("id"), error)
                next_link = (payload.get("links") or {}).get("next")
                url = next_link.get("href") if isinstance(next_link, dict) else next_link
                params = None
            return materials[: query.limit]

        rows = compute() if self.cache is None else self.cache.get_or_compute(f"optimade.{self.endpoint.key}", {"filter": filt, "limit": query.limit}, compute)
        return [Material.from_dict(r) for r in rows]
