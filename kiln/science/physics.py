"""Established closed-form physical models evaluated from database properties.

Each function returns ``None`` when its inputs are unavailable – it never
substitutes defaults.  Outputs are tagged ``EvidenceKind.CALCULATED`` with the
method citation, and their validity limits are stated in ``notes``.
"""

from __future__ import annotations

import math
import warnings

from pymatgen.core import Composition, Element

from kiln.core.material import Material
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance

K_B = 1.380649e-23
H = 6.62607015e-34
N_A = 6.02214076e23

DEBYE_PROV = Provenance(
    EvidenceKind.CALCULATED,
    source="Kiln",
    method="Anderson (1963) average-sound-velocity Debye temperature from VRH bulk/shear moduli",
    reference="O. L. Anderson, J. Phys. Chem. Solids 24, 909 (1963)",
    notes="Isotropic approximation; inherits DFT elastic-constant errors.",
)
CLARKE_PROV = Provenance(
    EvidenceKind.CALCULATED,
    source="Kiln",
    method="Clarke minimum lattice thermal conductivity, κ_min = 0.87 k_B V_a^(-2/3) (E/ρ)^(1/2)",
    reference="D. R. Clarke, Surf. Coat. Technol. 163–164, 67 (2003)",
    notes="High-temperature lower bound for lattice conductivity; not the actual κ at operating temperature.",
)
BUTLER_GINLEY_PROV = Provenance(
    EvidenceKind.CALCULATED,
    source="Kiln",
    method="Butler–Ginley geometric-mean Mulliken electronegativity band-edge estimate",
    reference="M. A. Butler & D. S. Ginley, J. Electrochem. Soc. 125, 228 (1978)",
    notes="Empirical; typical errors are several tenths of an eV and inherit band-gap errors (PBE gaps are underestimated).",
)


def _elastic_inputs(material: Material) -> tuple[float, float, float, float] | None:
    k = material.numeric("bulk_modulus_vrh")
    g = material.numeric("shear_modulus_vrh")
    rho = material.numeric("density")
    vpa = material.numeric("volume_per_atom")
    if None in (k, g, rho, vpa) or k <= 0 or g <= 0 or rho <= 0:
        return None
    return k * 1e9, g * 1e9, rho * 1000.0, vpa * 1e-30


def debye_temperature(material: Material) -> PropertyValue | None:
    inputs = _elastic_inputs(material)
    if inputs is None:
        return None
    k, g, rho, va = inputs
    v_l = math.sqrt((k + 4 * g / 3) / rho)
    v_t = math.sqrt(g / rho)
    v_m = ((2 / v_t**3 + 1 / v_l**3) / 3) ** (-1 / 3)
    theta = (H / K_B) * (3 / (4 * math.pi * va)) ** (1 / 3) * v_m
    return PropertyValue("debye_temperature", round(theta, 1), "K", DEBYE_PROV)


def clarke_kappa_min(material: Material) -> PropertyValue | None:
    inputs = _elastic_inputs(material)
    if inputs is None:
        return None
    k, g, rho, va = inputs
    young = 9 * k * g / (3 * k + g)
    kappa = 0.87 * K_B * va ** (-2 / 3) * math.sqrt(young / rho)
    return PropertyValue("kappa_min_clarke", round(kappa, 3), "W/m·K", CLARKE_PROV)


def mulliken_electronegativity(symbol: str) -> float | None:
    el = Element(symbol)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ie = el.ionization_energy
            ea = el.electron_affinity
        except Exception:
            return None
    if ie is None or ea is None or not math.isfinite(ie) or not math.isfinite(ea):
        return None
    return (ie + ea) / 2.0


def band_edges(material: Material) -> list[PropertyValue]:
    gap_pv = material.prop("band_gap")
    if gap_pv is None or gap_pv.numeric is None:
        return []
    gap = gap_pv.numeric
    if gap <= 0:
        return []
    comp = Composition(material.composition)
    log_sum = 0.0
    total = 0.0
    for el, amt in comp.element_composition.items():
        chi = mulliken_electronegativity(str(el))
        if chi is None or chi <= 0:
            return []
        log_sum += float(amt) * math.log(chi)
        total += float(amt)
    chi_c = math.exp(log_sum / total)
    prov = Provenance(
        BUTLER_GINLEY_PROV.kind, BUTLER_GINLEY_PROV.source, BUTLER_GINLEY_PROV.method,
        reference=BUTLER_GINLEY_PROV.reference,
        notes=BUTLER_GINLEY_PROV.notes + f" Gap input: {gap_pv.kind.label} ({gap_pv.provenance.source}).",
    )
    return [
        PropertyValue("cbm_vs_vacuum", round(-(chi_c - gap / 2), 3), "eV", prov),
        PropertyValue("vbm_vs_vacuum", round(-(chi_c + gap / 2), 3), "eV", prov),
    ]


# Water redox levels vs vacuum at pH 0 (H+/H2 at -4.44 eV; O2/H2O 1.23 eV lower).
H_REDOX_VAC = -4.44
O_REDOX_VAC = -5.67


def straddles_water_redox(material: Material, ph: float = 7.0) -> bool | None:
    cbm, vbm = material.numeric("cbm_vs_vacuum"), material.numeric("vbm_vs_vacuum")
    if cbm is None or vbm is None:
        return None
    shift = 0.059 * ph
    return cbm > H_REDOX_VAC + shift and vbm < O_REDOX_VAC + shift


def calculated_properties(material: Material) -> Material:
    values = [v for v in (debye_temperature(material), clarke_kappa_min(material)) if v is not None]
    values += band_edges(material)
    return material.with_properties(values) if values else material
