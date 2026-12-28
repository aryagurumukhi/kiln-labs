"""Lattice dynamics and elasticity by finite differences.

Works with any ASE calculator that returns forces (eV/Å) and stress (eV/Å³), so
the numerics are testable against analytic potentials without ML weights.

* :func:`phonons` – frozen-phonon force constants in a supercell.  Crystal
  symmetry (spglib) maps a few displacements onto all the others; frequencies
  are reported only at wave vectors commensurate with the supercell, where the
  finite-displacement result involves no interpolation.
* :func:`elastic_tensor` – relaxed-ion stiffness from ±strain stress differences.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

# sqrt(eV / Å² / amu) → THz (ordinary frequency)
THZ = 15.633302
EV_A3_TO_GPA = 160.21766


@dataclass(frozen=True)
class PhononResult:
    min_frequency: float            # THz; negative = imaginary
    q_min: tuple[float, float, float]
    frequencies: np.ndarray         # (n_q, 3n), acoustic Γ modes included
    supercell: tuple[int, int, int]
    n_atoms: int
    n_displacements: int
    mode: np.ndarray | None = None  # complex displacement pattern of the softest mode, (n, 3)


@dataclass(frozen=True)
class ElasticResult:
    tensor: np.ndarray              # 6×6 GPa, Voigt (xx, yy, zz, yz, xz, xy)
    min_eigenvalue: float
    bulk_vrh: float
    shear_vrh: float


def primitive(atoms, symprec: float = 0.01):
    """Symmetry-idealised primitive cell."""
    import spglib
    from ase import Atoms

    cell = spglib.standardize_cell((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers), to_primitive=True, no_idealize=False, symprec=symprec)
    if cell is None:
        raise ValueError("Symmetry analysis failed for this structure.")
    lat, pos, num = cell
    return Atoms(numbers=num, cell=lat, scaled_positions=pos, pbc=True)


def supercell_size(atoms, min_length: float = 8.0, max_atoms: int = 120) -> tuple[int, int, int]:
    """Repeats that make every cell height about ``min_length``, within ``max_atoms``."""
    heights = atoms.get_volume() / np.linalg.norm(np.cross(atoms.cell.array[[1, 2, 0]], atoms.cell.array[[2, 0, 1]]), axis=1)
    n = np.maximum(1, np.ceil(min_length / heights - 0.05)).astype(int)
    while len(atoms) * n.prod() > max_atoms and n.max() > 1:
        candidates = np.where(n > 1, n * heights, -1)
        n[int(np.argmax(candidates))] -= 1
    return tuple(int(x) for x in n)


def _operations(sc, symprec: float):
    """Cartesian rotations and site permutations of the supercell's space group."""
    import spglib

    frac = sc.get_scaled_positions(wrap=False)
    lat = sc.cell.array
    sym = spglib.get_symmetry((lat, frac, sc.numbers), symprec=symprec)
    rots, perms = [np.eye(3)], [np.arange(len(sc))]
    if sym is None:
        return rots, perms
    inv = np.linalg.inv(lat.T)
    for r, t in zip(sym["rotations"], sym["translations"]):
        d = (frac @ r.T + t)[:, None, :] - frac[None, :, :]
        d -= np.round(d)
        dist = np.linalg.norm(d @ lat, axis=2)
        perm = dist.argmin(axis=1)
        rc = lat.T @ r @ inv
        if dist[np.arange(len(sc)), perm].max() > 10 * symprec or len(set(perm)) != len(perm) or np.abs(rc @ rc.T - np.eye(3)).max() > 1e-3:
            continue
        rots.append(rc)
        perms.append(perm)
    return rots, perms


def phonons(atoms, calc, supercell: tuple[int, int, int] | None = None, delta: float = 0.06, symprec: float = 1e-3) -> PhononResult:
    """Harmonic frequencies of a (relaxed, primitive) cell at commensurate q."""
    size = supercell or supercell_size(atoms)
    n = len(atoms)
    shifts = np.array([(i, j, k) for i in range(size[0]) for j in range(size[1]) for k in range(size[2])])
    sc = atoms.repeat(size)   # ASE order: cell-major, primitive order inside each cell
    cells = np.repeat(shifts, n, axis=0)
    rots, perms = _operations(sc, symprec)
    perms_arr = np.array(perms)
    sc.calc = calc

    def forces(i: int, u: np.ndarray) -> np.ndarray:
        moved = sc.copy()
        moved.positions[i] += u
        moved.calc = calc
        return moved.get_forces()

    phi = np.zeros((n, len(sc), 3, 3))   # phi[p, i, a, b] = d²E / du_i,a du_p,b
    done: set[int] = set()
    n_disp = 0
    for p0 in range(n):
        if p0 in done:
            continue
        stab = [k for k in range(len(rots)) if perms[k][p0] == p0]
        used: list[tuple[np.ndarray, np.ndarray]] = []
        span = np.zeros((0, 3))
        for axis in np.eye(3):
            if np.linalg.matrix_rank(span, tol=1e-3) == 3:
                break
            if len(span) and np.linalg.matrix_rank(np.vstack([span, axis]), tol=1e-3) == np.linalg.matrix_rank(span, tol=1e-3):
                continue
            star = np.array([rots[k] @ axis for k in stab])
            span = np.vstack([span, star])
            used.append((axis * delta, forces(p0, axis * delta)))
            n_disp += 1
            if not (np.linalg.norm(star + axis, axis=1) < 1e-3).any():   # −u is not symmetry-equivalent
                used.append((-axis * delta, forces(p0, -axis * delta)))
                n_disp += 1
        for p in range(n):
            ops = np.flatnonzero(perms_arr[:, p0] == p)
            if p in done or not len(ops):
                continue
            us, fs = [], []
            for k in ops:
                for u, f in used:
                    g = np.empty_like(f)
                    g[perms[k]] = f @ rots[k].T
                    us.append(rots[k] @ u)
                    fs.append(g)
            sol, *_ = np.linalg.lstsq(np.array(us), -np.array(fs).reshape(len(fs), -1), rcond=None)
            phi[p] = sol.reshape(3, len(sc), 3).transpose(1, 2, 0)
            done.add(p)

    for p in range(n):   # acoustic sum rule: a rigid shift costs no energy
        phi[p, p] -= phi[p].sum(axis=0)

    masses = atoms.get_masses()
    weight = 1.0 / np.sqrt(np.outer(masses, masses))
    freqs, worst, q_min, mode = [], np.inf, (0.0, 0.0, 0.0), None
    for q in shifts / np.array(size):
        phase = np.exp(-2j * np.pi * (cells @ q))
        d = np.zeros((n, n, 3, 3), dtype=complex)
        for p in range(n):
            blocks = (phi[p] * phase[:, None, None]).reshape(len(shifts), n, 3, 3).sum(axis=0)
            d[:, p] = blocks * weight[:, p][:, None, None]
        dm = d.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        w2, vec = np.linalg.eigh((dm + dm.conj().T) / 2)
        f = np.sign(w2) * np.sqrt(np.abs(w2)) * THZ
        freqs.append(f)
        keep = np.sort(np.argsort(np.abs(f))[3:]) if not q.any() else np.arange(3 * n)   # drop rigid shifts at Γ
        if len(keep) and f[keep[0]] < worst:
            worst, q_min = float(f[keep[0]]), tuple(float(x) for x in q)
            mode = vec[:, keep[0]].reshape(n, 3) / np.sqrt(masses)[:, None]
    return PhononResult(worst, q_min, np.array(freqs), size, len(sc), n_disp, mode)


def follow_mode(atoms, calc, ph: PhononResult, amplitude: float = 0.15, fmax: float = 0.03, steps: int = 80):
    """Push the crystal along its softest mode and let it relax at fixed cell.

    Returns ``(energy gained, eV/atom, distorted atoms)``.  An imaginary frequency
    only says the curvature is negative; the energy gained says whether the
    distortion is real or a shallow ripple of the potential."""
    from ase.optimize import LBFGS

    # Smallest cell that contains the wave.
    reps = tuple(next(r for r in range(1, n + 1) if abs(q * r - round(q * r)) < 1e-6) for q, n in zip(ph.q_min, ph.supercell))
    shifts = np.array([(i, j, k) for i in range(reps[0]) for j in range(reps[1]) for k in range(reps[2])])
    cell = atoms.repeat(reps)
    cell.calc = calc
    e0 = cell.get_potential_energy()
    u = np.concatenate([np.real(ph.mode * np.exp(2j * np.pi * (r @ np.array(ph.q_min)))) for r in shifts])
    if np.abs(u).max() < 1e-6:
        u = np.concatenate([np.imag(ph.mode * np.exp(2j * np.pi * (r @ np.array(ph.q_min)))) for r in shifts])
    moved = cell.copy()
    moved.positions += u / np.linalg.norm(u, axis=1).max() * amplitude
    moved.calc = calc
    LBFGS(moved, logfile=None, maxstep=0.1).run(fmax=fmax, steps=steps)
    return float(e0 - moved.get_potential_energy()) / len(cell), moved


def elastic_tensor(atoms, calc, strain: float = 0.02, fmax: float = 0.02, steps: int = 60) -> ElasticResult:
    """Relaxed-ion elastic stiffness.  ``atoms`` must already be at zero stress."""
    from ase.optimize import LBFGS

    c = np.zeros((6, 6))
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    for j, (a, b) in enumerate(pairs):
        stresses = []
        for sign in (1, -1):
            eps = np.zeros((3, 3))
            if a == b:
                eps[a, a] = sign * strain
            else:   # engineering shear γ = 2 ε_ab
                eps[a, b] = eps[b, a] = sign * strain / 2
            s = atoms.copy()
            s.set_cell(atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True)
            s.calc = calc
            if len(s) > 1:
                LBFGS(s, logfile=None, maxstep=0.05).run(fmax=fmax, steps=steps)
            stresses.append(s.get_stress())
        c[:, j] = (stresses[0] - stresses[1]) / (2 * strain) * EV_A3_TO_GPA
    c = (c + c.T) / 2
    k_v = (c[0, 0] + c[1, 1] + c[2, 2] + 2 * (c[0, 1] + c[1, 2] + c[0, 2])) / 9
    g_v = (c[0, 0] + c[1, 1] + c[2, 2] - c[0, 1] - c[1, 2] - c[0, 2] + 3 * (c[3, 3] + c[4, 4] + c[5, 5])) / 15
    lowest = float(np.linalg.eigvalsh(c).min())
    k, g = float(k_v), float(g_v)
    if lowest > 0:   # Reuss bound only exists for a stable crystal
        s = np.linalg.inv(c)
        k_r = 1 / (s[0, 0] + s[1, 1] + s[2, 2] + 2 * (s[0, 1] + s[1, 2] + s[0, 2]))
        g_r = 15 / (4 * (s[0, 0] + s[1, 1] + s[2, 2]) - 4 * (s[0, 1] + s[1, 2] + s[0, 2]) + 3 * (s[3, 3] + s[4, 4] + s[5, 5]))
        k, g = float((k_v + k_r) / 2), float((g_v + g_r) / 2)
    return ElasticResult(c, lowest, k, g)


def refine(atoms, calc, fmax: float = 0.01, steps: int = 300):
    """Tight, symmetry-preserving relaxation of ions and cell.  Returns
    ``(atoms, max_force eV/Å, max_stress GPa)``."""
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.optimize import LBFGS

    a = atoms.copy()
    a.calc = calc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a.set_constraint(FixSymmetry(a, symprec=0.01))
        LBFGS(FrechetCellFilter(a), logfile=None, maxstep=0.1).run(fmax=fmax, steps=steps)
    a.set_constraint()
    return a, float(np.linalg.norm(a.get_forces(), axis=1).max()), float(np.abs(a.get_stress()).max() * EV_A3_TO_GPA)
