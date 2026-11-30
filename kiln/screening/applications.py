"""Application-specific screening profiles.

Each profile encodes (1) how to retrieve a relevant candidate space,
(2) hard constraints, (3) weighted criteria with explicit scientific
rationale, and (4) the properties that *matter but are not available*, with
what it would take to obtain them.  Thresholds are defaults chosen from common
practice in the computational-screening literature; every one is editable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kiln.screening.criteria import Constraint, Criterion, SeedSystem, UnavailableProperty

# ---------------------------------------------------------------- shared criteria

def ehull(weight: float = 3.0, upper: float = 0.2) -> Criterion:
    return Criterion(
        "stability_hull", "Thermodynamic stability", "energy_above_hull", "minimize", weight, "stability",
        lower=0.0, upper=upper,
        rationale="Energy above the convex hull. Compounds within ~0.025 eV/atom (≈kT at room temperature) are commonly synthesisable; metastable phases up to ~0.1–0.2 eV/atom are sometimes made by kinetic routes (Sun et al., Sci. Adv. 2, e1600225 (2016)).",
    )


def cost(weight: float = 2.0) -> Criterion:
    return Criterion(
        "cost", "Raw-element cost", "cost_per_kg", "minimize", weight, "economics", lower=1.0, upper=1000.0, log_scale=True,
        rationale="Mass-weighted pure-element price (log scale, dated ~2013 reference prices). Indicates raw-material cost order of magnitude only.",
    )


def supply(weight: float = 1.0) -> Criterion:
    return Criterion(
        "supply", "Supply concentration", "hhi_production", "minimize", weight, "economics", lower=1000.0, upper=6000.0,
        rationale="Herfindahl–Hirschman index of global production (Gaultois et al. 2013). >2500 is 'highly concentrated' supply.",
    )


def abundance(weight: float = 1.5) -> Criterion:
    return Criterion(
        "abundance", "Crustal abundance (scarcest element)", "crustal_abundance_min", "maximize", weight, "economics", lower=0.01, upper=100.0, log_scale=True,
        rationale="Crustal abundance of the scarcest constituent (CRC Handbook). Penalises dependence on rare elements (Pt-group ~0.001–0.015 ppm).",
    )


def critical(weight: float = 1.0) -> Criterion:
    return Criterion(
        "critical", "Critical-element dependence", "critical_fraction", "minimize", weight, "economics", lower=0.0, upper=0.6,
        rationale="Atomic fraction of elements on the EU 2023 critical raw materials list.",
    )


def hazard(weight: float = 1.0) -> Criterion:
    return Criterion(
        "hazard", "Hazardous elements", "hazard_count", "minimize", weight, "safety", lower=0.0, upper=1.25,
        rationale="Count of constituent elements with well-known toxicity or RoHS restriction (coarse heuristic; compound-specific toxicity is not assessed).",
        proxy=True,
    )


def synthesis(weight: float = 1.5) -> Criterion:
    return Criterion(
        "synthesis", "Synthesis evidence", "synthesis_evidence", "maximize", weight, "feasibility", lower=0.0, upper=1.0,
        rationale="Kiln feasibility tier: experimentally reported structure (ICSD) > strong indirect evidence > uncertain > thermodynamically unlikely. See the feasibility ledger for each candidate.",
        proxy=True,
    )


def conductivity_proxy(weight: float = 1.0) -> Criterion:
    return Criterion(
        "conductivity", "Electronic conduction (gap proxy)", "band_gap", "minimize", weight, "performance", lower=0.0, upper=2.5,
        rationale="Electrocatalysts need electron transport to active sites. A small/zero DFT gap is used as a coarse proxy; actual conductivity depends on doping, defects and morphology.",
        proxy=True,
    )


def pourbaix(weight: float, condition: str) -> Criterion:
    return Criterion(
        "pourbaix", f"Electrochemical stability ({condition})", "pourbaix_decomposition", "minimize", weight, "stability", lower=0.0, upper=1.0,
        rationale="Pourbaix decomposition energy at operating pH/potential from MP aqueous-stability data. Values below ~0.5 eV/atom can be kinetically stabilised by passivation (Singh et al., Chem. Mater. 2017).",
    )


ECONOMICS_UNAVAILABLE = [
    UnavailableProperty("Manufacturing cost", "Depends on synthesis route, yield, purification and scale.", "Techno-economic analysis once a synthesis route is identified."),
    UnavailableProperty("Precursor availability", "No structured precursor database is integrated yet.", "Text-mined synthesis recipes (e.g. Kononova et al., Sci. Data 2019) — planned integration."),
]


@dataclass(frozen=True)
class ApplicationProfile:
    id: str
    name: str
    domain: str
    description: str
    keywords: tuple[str, ...]
    criteria: tuple[Criterion, ...]
    constraints: tuple[Constraint, ...] = ()
    seeds: tuple[SeedSystem, ...] = ()
    seed_rationale: str = ""
    retrieval: dict = field(default_factory=dict)
    operating: dict = field(default_factory=dict)
    unavailable: tuple[UnavailableProperty, ...] = ()
    next_steps: tuple[str, ...] = ()
    literature_terms: tuple[str, ...] = ()


PROFILES: dict[str, ApplicationProfile] = {}


def precedent(weight: float = 1.0) -> Criterion:
    return Criterion(
        "precedent", "Research precedent", "literature_precedent", "maximize", weight, "feasibility", lower=1.0, upper=200.0, log_scale=True, proxy=True,
        rationale="Number of OpenAlex works mentioning the formula with application terms (log scale). Indicates prior experimental attention — biased toward well-known materials, so set the weight to 0 to hunt for unexplored candidates.",
    )


def _register(p: ApplicationProfile) -> ApplicationProfile:
    from dataclasses import replace

    if p.literature_terms and not any(c.id == "precedent" for c in p.criteria):
        p = replace(p, criteria=tuple(p.criteria) + (precedent(1.0),))
    PROFILES[p.id] = p
    return p


_register(ApplicationProfile(
    id="oer_alkaline",
    name="Oxygen evolution catalyst (alkaline water electrolysis)",
    domain="Hydrogen production",
    description="Anode catalysts for the oxygen evolution reaction in alkaline electrolysers / AEM electrolysis.",
    keywords=("oer", "oxygen evolution", "anode", "alkaline electroly", "water oxidation", "aem"),
    criteria=(
        ehull(3.0),
        pourbaix(3.0, "pH 14, 1.6 V_RHE"),
        conductivity_proxy(1.0),
        cost(2.0), abundance(1.5), supply(1.0), critical(0.5), hazard(1.0), synthesis(1.5),
    ),
    constraints=(Constraint("energy_above_hull", "<=", 0.2, "E_hull ≤ 0.2 eV/atom", rationale="Highly metastable phases are unlikely to survive OER conditions."),),
    seeds=tuple(SeedSystem(tuple(s.split("-")), exact=True) for s in (
        "Ni-O", "Co-O", "Fe-O", "Mn-O", "Ni-Fe-O", "Co-Fe-O", "Ni-Co-O", "Ni-Mn-O", "Co-Mn-O", "Fe-Mn-O",
        "Ni-H-O", "Co-H-O", "Fe-H-O", "Ni-Fe-H-O", "La-Ni-O", "La-Co-O", "Sr-Co-O", "Ba-Co-O", "Ca-Mn-O", "Ni-Fe-Co-O",
    )),
    seed_rationale="Transition-metal oxides, (oxy)hydroxides and perovskites: the established family of non-precious alkaline OER catalysts (e.g. NiFe (oxy)hydroxides; Suntivich et al., Science 334, 1383 (2011)).",
    retrieval={"max_energy_above_hull": 0.2, "per_seed_limit": 40},
    operating={"pH": 14.0, "potential_rhe": 1.6},
    unavailable=(
        UnavailableProperty("Theoretical OER overpotential", "Requires *OH, *O, *OOH adsorption free energies on specific surface facets.", "Surface-slab DFT or ML adsorption models (e.g. Open Catalyst Project OC22 models) on low-index facets."),
        UnavailableProperty("Surface reconstruction under bias", "Many oxides reconstruct to (oxy)hydroxides in operation; bulk data cannot capture this.", "Operando spectroscopy; surface Pourbaix analysis."),
        UnavailableProperty("Measured activity / Tafel slope", "No experimental electrocatalysis database is integrated.", "Literature extraction (see Literature tab) or experiment."),
        *ECONOMICS_UNAVAILABLE,
    ),
    next_steps=("Compute surface Pourbaix diagram and adsorption-energy descriptors on (100)/(110)/(111) facets.", "Synthesize top candidates via co-precipitation/hydrothermal routes and measure overpotential at 10 mA/cm² in 1 M KOH."),
    literature_terms=("oxygen evolution", "OER", "electrocatalyst"),
))

_register(ApplicationProfile(
    id="her",
    name="Hydrogen evolution catalyst",
    domain="Hydrogen production",
    description="Cathode catalysts for the hydrogen evolution reaction (alkaline or acidic).",
    keywords=("her", "hydrogen evolution", "cathode catalyst", "hydrogen production", "water splitting", "electrolysis", "electrolyzer", "electrolyser"),
    criteria=(
        ehull(3.0),
        pourbaix(2.0, "pH 14, −0.1 V_RHE"),
        conductivity_proxy(2.0),
        cost(2.0), abundance(1.5), supply(1.0), critical(0.5), hazard(1.0), synthesis(1.5),
    ),
    constraints=(Constraint("energy_above_hull", "<=", 0.2, "E_hull ≤ 0.2 eV/atom"),),
    seeds=tuple(SeedSystem(tuple(s.split("-")), exact=True) for s in (
        "Mo-S", "W-S", "Mo-Se", "Ni-Mo", "Co-Mo", "Ni-P", "Co-P", "Fe-P", "Mo-P", "Cu-P", "Mo-C", "W-C",
        "Ni-S", "Co-S", "Fe-S", "Mo-N", "Mo-B", "Co-Se", "Ni-Se", "Fe-Co-P", "Ni-Co-P", "Ni-Fe-P",
    )),
    seed_rationale="Transition-metal sulfides, selenides, phosphides, carbides, nitrides, borides and Ni–Mo alloys: the main non-precious HER catalyst families (Hinnemann et al., JACS 127, 5308 (2005); Popczun et al., JACS 135, 9267 (2013)).",
    retrieval={"max_energy_above_hull": 0.2, "per_seed_limit": 40},
    operating={"pH": 14.0, "potential_rhe": -0.1},
    unavailable=(
        UnavailableProperty("Hydrogen adsorption free energy ΔG_H*", "The standard HER activity descriptor (|ΔG_H*| ≈ 0 is optimal; Nørskov et al. 2005) requires surface-slab calculations. Catalysis-Hub integration is planned but its API was unreachable.", "DFT slab calculations or Catalysis-Hub / Open Catalyst data for matching surfaces."),
        UnavailableProperty("Alkaline water-dissociation kinetics", "Rate-limiting in alkaline HER; not a bulk property.", "Microkinetic modelling or experiment."),
        *ECONOMICS_UNAVAILABLE,
    ),
    next_steps=("Compute ΔG_H* on the most stable facets (or query Catalysis-Hub for matching surfaces).", "Measure overpotential at −10 mA/cm² and Tafel slope; run chronopotentiometry for stability."),
    literature_terms=("hydrogen evolution", "HER", "electrocatalyst"),
))

_register(ApplicationProfile(
    id="battery_cathode",
    name="Intercalation cathode",
    domain="Batteries",
    description="Insertion cathodes for Li-, Na-, K- or Mg-ion batteries, using Materials Project insertion-electrode calculations.",
    keywords=("cathode", "battery", "batteries", "intercalation", "li-ion", "lithium-ion", "sodium-ion", "na-ion", "electrode"),
    criteria=(
        Criterion("energy", "Specific energy", "energy_grav", "maximize", 2.5, "performance", lower=300.0, upper=900.0, rationale="Gravimetric energy (Wh/kg of active material) from computed average voltage × capacity."),
        Criterion("voltage", "Voltage window", "average_voltage", "window", 1.5, "performance", window=(3.2, 4.3), softness=0.8, rationale="High voltage raises energy, but most liquid electrolytes oxidise above ~4.3–4.5 V vs Li/Li⁺."),
        Criterion("capacity", "Gravimetric capacity", "capacity_grav", "maximize", 1.0, "performance", lower=80.0, upper=250.0),
        Criterion("volume_change", "Volume change on cycling", "max_delta_volume", "minimize", 2.0, "stability", lower=0.02, upper=0.15, rationale="Large lattice-volume changes cause particle cracking and capacity fade."),
        Criterion("stab_discharge", "Stability (discharged)", "stability_discharge", "minimize", 2.0, "stability", lower=0.0, upper=0.1),
        Criterion("stab_charge", "Stability (charged)", "stability_charge", "minimize", 1.0, "stability", lower=0.0, upper=0.2, rationale="Delithiated phases are often metastable; strongly unstable charged states risk O₂ release."),
        cost(1.5), critical(1.0), hazard(1.0), synthesis(1.0),
    ),
    retrieval={"mode": "electrodes", "working_ion": "Li", "limit": 300},
    operating={"working_ion": "Li"},
    unavailable=(
        UnavailableProperty("Ion diffusion barrier / rate capability", "Requires NEB or AIMD calculations per migration path.", "Nudged-elastic-band DFT or universal-potential NEB (CHGNet) on the host lattice."),
        UnavailableProperty("Electronic conductivity", "Not computed by MP; strongly affected by polaron formation.", "Experiment or hybrid-functional defect calculations."),
        UnavailableProperty("Cycle life", "Depends on interfaces, microstructure and electrolyte.", "Electrochemical testing."),
        *ECONOMICS_UNAVAILABLE,
    ),
    next_steps=("Compute Li migration barriers with NEB (universal potential first, then DFT).", "Assess oxygen-release onset from the grand-potential phase diagram vs μ_O."),
    literature_terms=("cathode", "battery"),
))

_register(ApplicationProfile(
    id="solid_electrolyte",
    name="Solid-state electrolyte",
    domain="Batteries",
    description="Inorganic ionic conductors for solid-state batteries.",
    keywords=("solid electrolyte", "solid-state electrolyte", "ionic conductor", "superionic", "solid state batter"),
    criteria=(
        Criterion("window", "Electrochemical window (gap proxy)", "band_gap", "maximize", 3.0, "performance", lower=2.0, upper=5.0, proxy=True, rationale="A wide band gap is necessary (not sufficient) for a wide electrochemical window; true windows come from grand-potential phase diagrams (Richards et al., Chem. Mater. 28, 266 (2016))."),
        ehull(3.0, upper=0.1),
        Criterion("carrier", "Mobile-ion fraction", "working_ion_fraction", "maximize", 1.0, "performance", lower=0.05, upper=0.4, proxy=True, rationale="Atomic fraction of the working ion — a crude carrier-concentration proxy."),
        Criterion("reducible", "Reducible transition metals", "reducible_tm_fraction", "minimize", 1.5, "stability", lower=0.0, upper=0.15, proxy=True, rationale="Reducible transition metals (Ti⁴⁺, Ge⁴⁺, …) tend to be reduced by Li metal at the anode interface."),
        cost(1.5), hazard(1.0), synthesis(1.0),
    ),
    seeds=tuple(SeedSystem(tuple(s.split("-")), exact=False) for s in ("Li-P-S", "Li-S", "Li-La-Zr-O", "Li-Cl", "Li-Br", "Li-B-O", "Li-Si-O", "Li-P-O", "Li-N", "Li-Al-O")),
    seed_rationale="Sulfide, halide, oxide (garnet, NASICON-like) and nitride Li conductors — the main solid-electrolyte families.",
    retrieval={"max_energy_above_hull": 0.1, "per_seed_limit": 40, "band_gap": (1.5, None)},
    operating={"working_ion": "Li"},
    unavailable=(
        UnavailableProperty("Ionic conductivity", "Requires AIMD or NEB; not in MP summary data.", "AIMD with a universal potential (CHGNet) at 600–1200 K and Arrhenius extrapolation; then DFT validation."),
        UnavailableProperty("Interfacial stability vs Li metal / cathode", "Requires interface reaction energies.", "Grand-potential phase diagram / interfacial reaction calculations (pymatgen InterfacialReactivity)."),
        *ECONOMICS_UNAVAILABLE,
    ),
    next_steps=("Run short universal-potential AIMD to estimate diffusivity ranking.", "Compute electrochemical window from the Li grand-potential phase diagram."),
    literature_terms=("solid electrolyte", "ionic conductivity"),
))

_register(ApplicationProfile(
    id="pv_absorber",
    name="Photovoltaic absorber",
    domain="Solar",
    description="Light-absorbing semiconductors for single-junction solar cells.",
    keywords=("solar", "photovoltaic", "pv", "absorber", "perovskite", "solar cell"),
    criteria=(
        Criterion("gap", "Band gap (PBE)", "band_gap", "window", 3.0, "performance", window=(0.9, 1.7), softness=0.6, rationale="Shockley–Queisser optimum is ~1.1–1.4 eV. PBE underestimates gaps (often by 30–50%), so the PBE window is shifted below the experimental optimum."),
        Criterion("direct", "Direct gap", "is_gap_direct", "boolean", 1.5, "performance", rationale="Direct gaps give strong band-edge absorption and thinner absorbers."),
        Criterion("screening", "Dielectric screening", "dielectric_total", "maximize", 1.0, "performance", lower=5.0, upper=30.0, proxy=True, rationale="High static dielectric constants screen charged defects — a proposed defect-tolerance indicator (Brandt et al., MRS Commun. 5, 265 (2015)). Only available for a subset of MP entries."),
        ehull(3.0, upper=0.15),
        hazard(2.0), abundance(1.5), cost(1.0), synthesis(1.0),
    ),
    seeds=tuple(SeedSystem(tuple(s.split("-")), exact=True) for s in (
        "Cu-Zn-Sn-S", "Cu-Zn-Sn-Se", "Cu-In-Se", "Cu-Ga-Se", "Cs-Pb-I", "Cs-Sn-I", "Cs-Pb-Br", "Cs-Ag-Bi-Br", "Sb-Se", "Sb-S",
        "Cd-Te", "Zn-P", "Ba-Zr-S", "Cu-Sb-S", "Cu-Bi-S", "Ga-As", "In-P", "Si", "Zn-Sn-N", "Cs-Bi-I", "Ag-Bi-S", "Sn-S", "Cu-O", "Fe-S",
    )),
    seed_rationale="Established and emerging absorber families: kesterites, chalcopyrites, halide (double) perovskites, chalcogenide perovskites, binary chalcogenides and III–V/II–VI semiconductors.",
    retrieval={"max_energy_above_hull": 0.15, "per_seed_limit": 30, "band_gap": (0.3, 2.6)},
    unavailable=(
        UnavailableProperty("Absorption spectrum / SLME", "Requires optical calculations (ideally hybrid functional or GW).", "DFT optical absorption → spectroscopic limited maximum efficiency (Yu & Zunger, PRL 108, 068701 (2012))."),
        UnavailableProperty("Carrier mobility / effective masses", "Not in MP summary data.", "Band-structure effective masses (BoltzTraP) or AMSET mobility calculations."),
        UnavailableProperty("Defect tolerance", "Requires defect formation energy calculations.", "Hybrid-functional supercell defect calculations."),
        *ECONOMICS_UNAVAILABLE,
    ),
    next_steps=("Recompute band gaps with HSE06 for top candidates.", "Compute SLME from optical absorption; assess intrinsic defect levels."),
    literature_terms=("solar cell", "photovoltaic absorber"),
))

_register(ApplicationProfile(
    id="photocatalyst",
    name="Photocatalytic water splitting",
    domain="Hydrogen production",
    description="Semiconductor photocatalysts / photoelectrodes for solar water splitting.",
    keywords=("photocatal", "photoelectrochem", "pec", "solar fuel", "photoanode", "photocathode", "solar water splitting"),
    criteria=(
        Criterion("gap", "Band gap (PBE)", "band_gap", "window", 2.5, "performance", window=(1.6, 3.0), softness=0.6, rationale="Water splitting needs >1.23 eV plus overpotentials (≈1.8–2.4 eV experimentally). PBE window shifted down for gap underestimation."),
        Criterion("edges", "Band edges straddle water redox", "water_redox_straddle", "boolean", 2.0, "performance", proxy=True, rationale="Butler–Ginley empirical band-edge estimate at pH 7 (CALCULATED; errors of several tenths of an eV)."),
        pourbaix(2.0, "pH 7, 1.23 V_RHE"),
        ehull(2.5, upper=0.15),
        cost(1.0), abundance(1.0), hazard(1.0), synthesis(1.0),
    ),
    seeds=tuple(SeedSystem(tuple(s.split("-")), exact=True) for s in (
        "Ti-O", "Sr-Ti-O", "Bi-V-O", "W-O", "Fe-O", "Ta-O-N", "Ga-Zn-O-N", "Cu-O", "Zn-O", "In-Ta-O", "Bi-W-O", "Ba-Ti-O", "Ta-N", "Cd-S", "Zn-In-S", "Ga-N", "Sr-Nb-O-N", "La-Ti-O-N",
    )),
    seed_rationale="Oxide, oxynitride, nitride and sulfide photocatalyst families (e.g. SrTiO₃:Al, BiVO₄, TaON; Chen et al., Nat. Rev. Mater. 2, 17050 (2017)).",
    retrieval={"max_energy_above_hull": 0.15, "per_seed_limit": 30, "band_gap": (1.0, 4.0)},
    operating={"pH": 7.0, "potential_rhe": 1.23},
    unavailable=(
        UnavailableProperty("Accurate band-edge positions", "Butler–Ginley is empirical; accurate edges need slab/GW calculations.", "Slab calculations with hybrid functionals; or measured flat-band potentials."),
        UnavailableProperty("Carrier lifetime / recombination", "Not computable from bulk databases.", "Transient absorption spectroscopy."),
        *ECONOMICS_UNAVAILABLE,
    ),
    next_steps=("Compute HSE06 gaps and slab band alignments.", "Measure photocurrent onset and IPCE."),
    literature_terms=("photocatalytic", "water splitting"),
))

_register(ApplicationProfile(
    id="thermoelectric",
    name="Thermoelectric",
    domain="Thermal & energy storage",
    description="Materials for thermoelectric power generation or cooling.",
    keywords=("thermoelectric", "seebeck", "zt", "peltier", "waste heat"),
    criteria=(
        Criterion("gap", "Band gap (PBE)", "band_gap", "window", 2.5, "performance", window=(0.1, 0.8), softness=0.4, proxy=True, rationale="Good thermoelectrics are typically narrow-gap semiconductors (≈6–10 k_BT at operating temperature) to suppress bipolar conduction."),
        Criterion("kappa", "Low lattice thermal conductivity (κ_min)", "kappa_min_clarke", "minimize", 2.0, "performance", lower=0.3, upper=1.5, proxy=True, rationale="Clarke minimum conductivity from DFT elastic moduli — a lower bound that correlates with soft, heavy lattices. Only available where MP has elastic data."),
        ehull(3.0, upper=0.1),
        abundance(1.5), cost(1.0), hazard(1.5), synthesis(1.0),
    ),
    seeds=tuple(SeedSystem(tuple(s.split("-")), exact=True) for s in (
        "Bi-Te", "Bi-Se", "Sb-Te", "Pb-Te", "Sn-Se", "Sn-Te", "Ge-Te", "Mg-Sb", "Mg-Si", "Mg-Sn", "Cu-Se", "Zn-Sb", "Co-Sb", "Ag-Sb-Te", "Fe-V-Al", "Zr-Ni-Sn", "Nb-Fe-Sb", "Ti-Ni-Sn", "Cu-Sn-Se", "Yb-Zn-Sb",
    )),
    seed_rationale="Chalcogenides, Zintl phases, skutterudites and half-Heuslers — established thermoelectric families.",
    retrieval={"max_energy_above_hull": 0.1, "per_seed_limit": 30},
    unavailable=(
        UnavailableProperty("Seebeck coefficient, power factor, zT", "Requires transport calculations (BoltzTraP/AMSET) or measurements.", "Band-structure transport calculations; experiment."),
        UnavailableProperty("Lattice thermal conductivity at temperature", "Requires phonon (anharmonic) calculations.", "Phonopy/phono3py with DFT or universal potentials."),
        *ECONOMICS_UNAVAILABLE,
    ),
    next_steps=("Compute transport with BoltzTraP2 under a constant relaxation time.", "Compute κ_L with phono3py using a universal potential for a fast ranking."),
    literature_terms=("thermoelectric",),
))

_register(ApplicationProfile(
    id="thermal_storage",
    name="Sensible-heat thermal storage",
    domain="Thermal & energy storage",
    description="Solid media for high-temperature sensible-heat storage (e.g. concentrated solar, industrial heat).",
    keywords=("thermal storage", "heat storage", "thermal energy storage", "phase change", "phase-change", "pcm", "sensible heat"),
    criteria=(
        Criterion("vol_heat", "Volumetric heat capacity (Dulong–Petit)", "volumetric_heat_capacity", "maximize", 2.5, "performance", lower=1.5, upper=4.0, rationale="High-temperature limit c_v ≈ 3R per mole of atoms × density (MJ/m³·K). Valid well above the Debye temperature."),
        Criterion("spec_heat", "Specific heat (Dulong–Petit)", "specific_heat_dp", "maximize", 1.0, "performance", lower=400.0, upper=1500.0),
        ehull(3.0, upper=0.05),
        cost(3.0), abundance(1.5), hazard(1.0), synthesis(1.0),
    ),
    seeds=tuple(SeedSystem(tuple(s.split("-")), exact=True) for s in ("Mg-O", "Al-O", "Si-O", "Fe-O", "Ca-O", "Mg-Si-O", "Ca-Si-O", "Mg-Al-O", "Ca-Al-Si-O", "Fe-Ti-O", "Na-Cl", "K-N-O", "Na-N-O", "Ca-C-O", "Mg-C-O", "Si-C")),
    seed_rationale="Oxide ceramics, silicates, carbonates and nitrate/chloride salts used or proposed as storage media.",
    retrieval={"max_energy_above_hull": 0.05, "per_seed_limit": 30},
    unavailable=(
        UnavailableProperty("Melting point / latent heat", "Not available in DFT databases; needed for phase-change storage.", "Experimental thermochemistry databases (e.g. NIST-JANAF) or free-energy calculations."),
        UnavailableProperty("Thermal conductivity", "Affects charge/discharge rate.", "Phonon calculations or measurement."),
        UnavailableProperty("Thermal-cycling durability", "Microstructural.", "Experiment."),
    ),
    next_steps=("Check melting/decomposition temperatures in experimental thermochemistry tables.", "Compute temperature-dependent heat capacity with phonopy (quasi-harmonic)."),
    literature_terms=("thermal energy storage",),
))

_register(ApplicationProfile(
    id="high_temperature",
    name="High-temperature ceramics / thermal barriers",
    domain="Thermal & energy storage",
    description="Refractory, thermally insulating ceramics (thermal-barrier coatings, high-temperature structural parts).",
    keywords=("thermal barrier", "refractory", "high temperature", "high-temperature", "turbine", "insulat", "ceramic"),
    criteria=(
        Criterion("kappa", "Low κ_min (insulation)", "kappa_min_clarke", "minimize", 2.5, "performance", lower=0.8, upper=2.5, rationale="Clarke minimum thermal conductivity — the standard screening metric for thermal-barrier coatings (Clarke 2003)."),
        Criterion("stiffness", "Bulk modulus", "bulk_modulus_vrh", "maximize", 1.0, "performance", lower=80.0, upper=250.0),
        Criterion("insulator", "Electronic insulator", "band_gap", "maximize", 1.0, "performance", lower=1.0, upper=4.0, proxy=True, rationale="Wide gaps suppress radiative/electronic heat transport and indicate strong bonding."),
        ehull(3.0, upper=0.05),
        cost(1.0), hazard(1.0), synthesis(1.0),
    ),
    seeds=tuple(SeedSystem(tuple(s.split("-")), exact=True) for s in ("Zr-O", "Y-Zr-O", "La-Zr-O", "Gd-Zr-O", "Hf-O", "Al-O", "Y-Al-O", "Mg-Al-O", "La-Ce-O", "Y-Ta-O", "Si-C", "Si-N", "Mo-Si", "Y-Si-O", "La-Mg-Al-O")),
    seed_rationale="Zirconates, hafnates, aluminates, rare-earth silicates and non-oxide ceramics used in thermal-barrier and refractory applications.",
    retrieval={"max_energy_above_hull": 0.05, "per_seed_limit": 30},
    unavailable=(
        UnavailableProperty("Thermal expansion mismatch", "Requires quasi-harmonic calculations.", "Phonopy QHA."),
        UnavailableProperty("Sintering / phase stability at >1200 °C", "Kinetic and microstructural.", "Experiment."),
    ),
    next_steps=("Compute thermal expansion with quasi-harmonic phonons.", "Assess CMAS corrosion resistance experimentally."),
    literature_terms=("thermal barrier coating",),
))

_register(ApplicationProfile(
    id="general",
    name="General stability-first screen",
    domain="General",
    description="Generic screen emphasising thermodynamic stability, synthesis evidence and resource considerations.",
    keywords=(),
    criteria=(ehull(3.0), synthesis(2.0), cost(1.0), abundance(1.0), supply(0.5), hazard(1.0)),
    retrieval={"max_energy_above_hull": 0.2, "per_seed_limit": 100},
    unavailable=(UnavailableProperty("Application performance", "No application was specified.", "Choose an application profile."),),
))


def get_profile(profile_id: str) -> ApplicationProfile:
    return PROFILES.get(profile_id, PROFILES["general"])
