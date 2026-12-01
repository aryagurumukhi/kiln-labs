"""Crystal-structure analysis used by the viewer and material profiles."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from ase.data import covalent_radii
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Element, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SiteInfo:
    index: int
    element: str
    wyckoff: str
    multiplicity: int
    frac_coords: tuple[float, float, float]
    coordination: int | None
    neighbors: tuple[tuple[str, float], ...]
    method: str


@dataclass(frozen=True)
class DisplayAtom:
    element: str
    xyz: tuple[float, float, float]
    frac: tuple[float, float, float]
    site_index: int
    image: bool


def dominant_species(site) -> str:
    return max(site.species.items(), key=lambda kv: kv[1])[0].symbol


def covalent_radius(symbol: str) -> float:
    return float(covalent_radii[Element(symbol).Z])


def unique_sites(structure: Structure, max_sites: int = 200) -> list[SiteInfo]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sym = SpacegroupAnalyzer(structure, symprec=0.1).get_symmetrized_structure()
            groups = list(zip(sym.equivalent_indices, sym.wyckoff_symbols))
        except Exception:
            sym = structure
            groups = [([i], "?") for i in range(len(structure))]
    use_cnn = len(structure) <= max_sites and structure.is_ordered
    cnn = CrystalNN() if use_cnn else None
    infos: list[SiteInfo] = []
    for indices, wyckoff in groups:
        i = indices[0]
        site = structure[i]
        neighbors: list[tuple[str, float]] = []
        method = "CrystalNN (Pan et al., Inorg. Chem. 2021)"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if cnn is None:
                    raise ValueError("skip")
                for nn in cnn.get_nn_info(structure, i):
                    neighbors.append((dominant_species(nn["site"]), float(site.distance(nn["site"]))))
            except Exception:
                method = "Covalent-radius cutoff (1.2×)"
                r_i = covalent_radius(dominant_species(site))
                for nb in structure.get_neighbors(site, 3.5):
                    el = dominant_species(nb)
                    if nb.nn_distance <= 1.2 * (r_i + covalent_radius(el)):
                        neighbors.append((el, float(nb.nn_distance)))
        neighbors.sort(key=lambda x: x[1])
        infos.append(
            SiteInfo(
                index=i,
                element=dominant_species(site),
                wyckoff=wyckoff,
                multiplicity=len(indices),
                frac_coords=tuple(float(x) for x in site.frac_coords),
                coordination=len(neighbors),
                neighbors=tuple(neighbors),
                method=method,
            )
        )
    return infos


def display_atoms(structure: Structure, supercell: tuple[int, int, int] = (1, 1, 1), boundary_images: bool = True, tol: float = 0.02) -> list[DisplayAtom]:
    """Atoms to draw for an ``a×b×c`` supercell.  Atoms sitting on a cell face
    are also drawn at the equivalent opposite face (flagged ``image=True``) so
    the cell looks complete; they are periodic images, not extra atoms."""
    na, nb, nc = supercell
    lattice = structure.lattice
    atoms: list[DisplayAtom] = []
    for idx, site in enumerate(structure):
        base = np.mod(site.frac_coords, 1.0)
        base[np.isclose(base, 1.0, atol=1e-6)] = 0.0
        el = dominant_species(site)
        for i in range(na):
            for j in range(nb):
                for k in range(nc):
                    f = base + np.array([i, j, k])
                    atoms.append(DisplayAtom(el, tuple(lattice.get_cartesian_coords(f)), tuple(f), idx, False))
                    if not boundary_images:
                        continue
                    shifts = [[0, 1] if (abs(base[d]) < tol and idx_ == n - 1) else [0] for d, (idx_, n) in enumerate(((i, na), (j, nb), (k, nc)))]
                    for sa in shifts[0]:
                        for sb in shifts[1]:
                            for sc in shifts[2]:
                                if sa == sb == sc == 0:
                                    continue
                                g = f + np.array([sa, sb, sc])
                                atoms.append(DisplayAtom(el, tuple(lattice.get_cartesian_coords(g)), tuple(g), idx, True))
    return atoms


def display_bonds(atoms: list[DisplayAtom], scale: float = 1.15, max_bonds: int = 20000) -> list[tuple[int, int, float]]:
    if len(atoms) < 2:
        return []
    xyz = np.array([a.xyz for a in atoms])
    radii = np.array([covalent_radius(a.element) for a in atoms])
    tree = cKDTree(xyz)
    cutoff = 2 * radii.max() * scale
    bonds: list[tuple[int, int, float]] = []
    for i, j in tree.query_pairs(cutoff):
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        if 0.4 < d <= scale * (radii[i] + radii[j]):
            bonds.append((i, j, d))
            if len(bonds) >= max_bonds:
                break
    return bonds


def lattice_corners(structure: Structure, supercell: tuple[int, int, int] = (1, 1, 1)) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    m = structure.lattice.matrix * np.array(supercell)[:, None]
    corners = {(i, j, k): tuple(i * m[0] + j * m[1] + k * m[2]) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    edges = []
    for a, pa in corners.items():
        for b, pb in corners.items():
            if a < b and sum(x != y for x, y in zip(a, b)) == 1:
                edges.append((pa, pb))
    return edges


def xrd_pattern(structure: Structure, wavelength: str = "CuKa", two_theta_range: tuple[float, float] = (10, 90)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return XRDCalculator(wavelength=wavelength).get_pattern(structure, two_theta_range=two_theta_range)


def symmetry_summary(structure: Structure) -> dict[str, str | int | float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        lat = structure.lattice
        return {
            "space_group": sga.get_space_group_symbol(),
            "number": sga.get_space_group_number(),
            "crystal_system": sga.get_crystal_system(),
            "point_group": sga.get_point_group_symbol(),
            "a": lat.a, "b": lat.b, "c": lat.c,
            "alpha": lat.alpha, "beta": lat.beta, "gamma": lat.gamma,
            "volume": lat.volume, "nsites": len(structure),
            "density": float(structure.density),
        }
