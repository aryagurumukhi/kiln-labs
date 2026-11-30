from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from kiln.core.material import make_material
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance

DB = Provenance(EvidenceKind.DATABASE, source="Test DB", method="fixture")


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """Point Kiln's data dir at a temp folder so tests never touch real caches/DBs."""
    from kiln import config

    monkeypatch.setenv("KILN_DATA_DIR", str(tmp_path / "data"))
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


def rocksalt(a: float = 4.21, cation: str = "Mg", anion: str = "O") -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), [cation, anion], [[0, 0, 0], [0.5, 0.5, 0.5]])


def db_material(source_id: str, formula: str, structure=None, **props):
    units = {"energy_above_hull": "eV/atom", "formation_energy_per_atom": "eV/atom", "band_gap": "eV", "density": "g/cm³"}
    values = [PropertyValue(k, v, units.get(k, ""), DB) for k, v in props.items()]
    return make_material(source="mp", source_id=source_id, composition=structure.composition if structure else formula, structure=structure, properties=values)
