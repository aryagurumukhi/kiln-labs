"""Composition descriptors (Magpie-style).

For each of ~14 elemental properties, the fraction-weighted mean, weighted
standard deviation, minimum, maximum and range are computed, plus
stoichiometric norms, valence-shell electron fractions and ionic-character
terms.  This follows Ward et al., *npj Comput. Mater.* 2, 16028 (2016),
reimplemented on pymatgen element data so there is no extra dependency.
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache

import numpy as np
from pymatgen.core import Composition, Element

ELEMENT_PROPS = [
    "Z", "atomic_mass", "row", "group", "mendeleev_no", "X", "atomic_radius",
    "melting_point", "molar_volume", "ionization_energy", "electron_affinity",
    "nvalence_s", "nvalence_p", "nvalence_d", "nvalence_f",
]
STATS = ["mean", "std", "min", "max", "range"]
MAX_Z = 103


def _num(value) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).split()[0])
    except (ValueError, IndexError):
        return float("nan")


def _valence_counts(el: Element) -> tuple[float, float, float, float]:
    """Electrons in the outermost s/p and unfilled d/f subshells."""
    try:
        structure = el.full_electronic_structure
    except Exception:
        return (float("nan"),) * 4
    max_n = max(n for n, _, _ in structure)
    s = p = d = f = 0.0
    for n, orb, count in structure:
        if orb == "s" and n == max_n:
            s += count
        elif orb == "p" and n == max_n:
            p += count
        elif orb == "d" and n == max_n - 1 and count < 10:
            d += count
        elif orb == "f" and n == max_n - 2 and count < 14:
            f += count
    return s, p, d, f


@lru_cache(maxsize=1)
def element_table() -> np.ndarray:
    table = np.full((MAX_Z + 1, len(ELEMENT_PROPS)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for z in range(1, MAX_Z + 1):
            el = Element.from_Z(z)
            s, p, d, f = _valence_counts(el)
            row = [
                z, _num(el.atomic_mass), _num(el.row), _num(el.group), _num(el.mendeleev_no), _num(el.X),
                _num(el.atomic_radius), _num(el.melting_point), _num(el.molar_volume),
                _num(el.ionization_energy), _num(el.electron_affinity), s, p, d, f,
            ]
            table[z] = row
    # Impute missing element data with the column median (documented limitation).
    medians = np.nanmedian(table[1:], axis=0)
    idx = np.where(np.isnan(table))
    table[idx] = np.take(medians, idx[1])
    table[0] = 0.0
    return table


def feature_names() -> list[str]:
    names = [f"{stat}_{prop}" for prop in ELEMENT_PROPS for stat in STATS]
    names += ["n_elements", "norm_2", "norm_3", "norm_5", "norm_7", "norm_10",
              "frac_s", "frac_p", "frac_d", "frac_f", "max_dX", "mean_dX", "frac_tm", "ionic_char"]
    return names


def _composition_arrays(comp: dict[str, float] | Composition | str) -> tuple[np.ndarray, np.ndarray]:
    c = Composition(comp) if not isinstance(comp, Composition) else comp
    items = [(Element(str(el)).Z, float(amt)) for el, amt in c.element_composition.items() if amt > 0]
    z = np.array([i[0] for i in items], dtype=int)
    w = np.array([i[1] for i in items], dtype=float)
    return z, w / w.sum()


def featurize(comp: dict[str, float] | Composition | str) -> np.ndarray:
    z, w = _composition_arrays(comp)
    table = element_table()
    props = table[z]  # (n_el, n_props)
    mean = w @ props
    std = np.sqrt(np.maximum(w @ (props - mean) ** 2, 0.0))
    mn = props.min(axis=0)
    mx = props.max(axis=0)
    stats = np.stack([mean, std, mn, mx, mx - mn], axis=1).reshape(-1)  # prop-major

    norms = [float(np.sum(w ** p) ** (1.0 / p)) for p in (2, 3, 5, 7, 10)]
    val = props[:, 11:15]
    total_val = float(w @ val.sum(axis=1)) or 1.0
    frac_spdf = list((w @ val) / total_val)
    x = props[:, 5]
    dx = np.abs(x[:, None] - x[None, :])
    max_dx = float(dx.max())
    mean_dx = float(np.sum(np.outer(w, w) * dx))
    tm = np.array([Element.from_Z(int(zz)).is_transition_metal for zz in z], dtype=float)
    ionic = float(np.sum(np.outer(w, w) * (1 - np.exp(-0.25 * dx ** 2))))
    extra = [float(len(z)), *norms, *frac_spdf, max_dx, mean_dx, float(w @ tm), ionic]
    return np.concatenate([stats, np.array(extra)])


def featurize_many(comps) -> np.ndarray:
    return np.vstack([featurize(c) for c in comps])


def composition_signature(comp: dict[str, float]) -> str:
    c = Composition(comp)
    return c.reduced_formula


def is_finite_matrix(x: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(x)))


def safe_log10(x: float) -> float:
    return math.log10(max(x, 1e-12))
