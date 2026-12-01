"""Multi-stage screening pipeline.

Stages (each produces a :class:`StageReport` with counts, timings, warnings
and per-candidate rejection reasons):

1. **Retrieval** – provider queries built from the spec (seed chemical
   systems, element constraints, electrode endpoint) and/or uploaded candidates.
2. **Validation** – structural/compositional checks, symmetry completion,
   charge balance, cross-source deduplication; records with errors are dropped.
3. **Feasibility gating** – hard constraints and element rules.
4. **Enrichment** – Kiln-calculated physics, application descriptors, ML
   predictions (composition ensemble; M3GNet + MP hull for uploaded
   structures), feasibility ledger, Pourbaix stability for the shortlist.
5. **Scoring** – desirability functions, weighted aggregation, coverage.
6. **Uncertainty & robustness** – Monte Carlo propagation of property
   uncertainty, Dirichlet weight-sensitivity analysis, Pareto fronts.
7. **Ranking & recommendations** – confidence labels, strengths/weaknesses,
   missing evidence and next steps.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from typing import Callable

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

from kiln.config import log
from kiln.core.material import Material, db_value
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance, property_label, utcnow
from kiln.data.normalize import has_errors, normalize
from kiln.data.providers import MaterialQuery, ProviderError, get_provider
from kiln.science.physics import calculated_properties, straddles_water_redox
from kiln.screening.applications import ApplicationProfile, get_profile
from kiln.screening.criteria import Constraint, Criterion, CriterionScore, ScoreCard, SeedSystem, desirability, pareto_fronts
from kiln.screening.feasibility import FeasibilityAssessment, feasibility_properties

ProgressFn = Callable[[str, float, str], None]

DEFAULT_ASSUMED_SIGMA = {
    # User-adjustable assumptions for *database* values that carry no reported
    # uncertainty.  They represent typical DFT-vs-experiment scatter and are
    # shown in the UI wherever they are used.
    "energy_above_hull": 0.03,
    "formation_energy_per_atom": 0.05,
    "pourbaix_decomposition": 0.05,
}

R_GAS = 8.314462618
# Criteria evaluated only for the shortlist: missing values do not reduce coverage.
COVERAGE_EXEMPT = {"literature_precedent"}


@dataclass
class ScreeningSpec:
    objective: str = ""
    application: str = "general"
    providers: tuple[str, ...] = ("mp",)
    include_elements: tuple[str, ...] = ()
    exclude_elements: tuple[str, ...] = ()
    use_seeds: bool = True
    seeds: tuple[SeedSystem, ...] | None = None
    max_elements: int | None = None
    max_energy_above_hull: float | None = None
    band_gap: tuple[float | None, float | None] = (None, None)
    candidate_limit: int = 400
    per_seed_limit: int | None = None
    criteria: tuple[Criterion, ...] | None = None
    constraints: tuple[Constraint, ...] | None = None
    operating: dict = field(default_factory=dict)
    aggregation: str = "geometric"
    missing_penalty: float = 0.5
    use_ml: bool = True
    run_pourbaix: bool = True
    pourbaix_top_k: int = 12
    relax_uploads: int = 0
    mc_samples: int = 300
    top_k: int = 10
    assumed_sigma: dict = field(default_factory=lambda: dict(DEFAULT_ASSUMED_SIGMA))
    exclude_hazardous: bool = False
    use_literature: bool = True
    literature_limit: int = 25
    interpretation: list[str] = field(default_factory=list)
    unmapped: list[str] = field(default_factory=list)
    parser: str = "manual"

    # -- resolution against the profile ------------------------------------
    @property
    def profile(self) -> ApplicationProfile:
        return get_profile(self.application)

    def resolved_criteria(self) -> tuple[Criterion, ...]:
        return self.criteria if self.criteria is not None else self.profile.criteria

    def resolved_constraints(self) -> tuple[Constraint, ...]:
        return self.constraints if self.constraints is not None else self.profile.constraints

    def resolved_seeds(self) -> tuple[SeedSystem, ...]:
        return self.seeds if self.seeds is not None else self.profile.seeds

    def resolved_operating(self) -> dict:
        return {**self.profile.operating, **self.operating}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["criteria"] = [c.to_dict() for c in self.criteria] if self.criteria is not None else None
        d["constraints"] = [c.to_dict() for c in self.constraints] if self.constraints is not None else None
        d["seeds"] = [asdict(s) for s in self.seeds] if self.seeds is not None else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ScreeningSpec":
        d = dict(d)
        for key in ("providers", "include_elements", "exclude_elements", "band_gap"):
            if d.get(key) is not None:
                d[key] = tuple(d[key])
        if d.get("criteria") is not None:
            d["criteria"] = tuple(Criterion.from_dict(c) for c in d["criteria"])
        if d.get("constraints") is not None:
            d["constraints"] = tuple(Constraint.from_dict(c) for c in d["constraints"])
        if d.get("seeds") is not None:
            d["seeds"] = tuple(SeedSystem(tuple(s["elements"]), s.get("exact", False), s.get("note", "")) for s in d["seeds"])
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class StageReport:
    name: str
    n_in: int
    n_out: int
    seconds: float
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Rejection:
    uid: str
    formula: str
    stage: str
    reason: str


@dataclass
class ScreeningRun:
    id: str
    created: str
    spec: ScreeningSpec
    candidates: list[Material]
    scorecards: dict[str, ScoreCard]
    feasibility: dict[str, FeasibilityAssessment]
    stages: list[StageReport]
    rejections: list[Rejection]
    criteria: list[Criterion]
    mc_note: str = ""

    def ranked(self) -> list[Material]:
        return sorted(self.candidates, key=lambda m: self.scorecards[m.uid].rank or 10**9)

    def material(self, uid: str) -> Material | None:
        return next((m for m in self.candidates if m.uid == uid), None)

    def table(self) -> pd.DataFrame:
        rows = []
        for m in self.ranked():
            sc = self.scorecards[m.uid]
            row = {
                "rank": sc.rank, "uid": m.uid, "formula": m.formula, "source": m.source, "spacegroup": m.spacegroup_symbol,
                "score": round(sc.adjusted_score, 4), "score_raw": round(sc.score, 4), "coverage": round(sc.coverage, 3),
                "score_p05": sc.score_p05, "score_p95": sc.score_p95, "p_top_k": sc.p_top_k, "weight_robustness": sc.weight_robustness,
                "pareto_front": sc.pareto_front, "confidence": sc.confidence, "feasibility": self.feasibility[m.uid].label,
            }
            for cs in sc.criteria:
                row[f"d:{cs.criterion_id}"] = cs.desirability
                row[f"v:{cs.criterion_id}"] = cs.value
                row[f"e:{cs.criterion_id}"] = cs.evidence
            for cat, val in sc.category_scores.items():
                row[f"cat:{cat}"] = val
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "created": self.created,
            "spec": self.spec.to_dict(),
            "candidates": [m.to_dict() for m in self.candidates],
            "scorecards": {k: asdict(v) for k, v in self.scorecards.items()},
            "feasibility": {k: asdict(v) for k, v in self.feasibility.items()},
            "stages": [asdict(s) for s in self.stages],
            "rejections": [asdict(r) for r in self.rejections],
            "criteria": [c.to_dict() for c in self.criteria],
            "mc_note": self.mc_note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ScreeningRun":
        def card(v: dict) -> ScoreCard:
            v = dict(v)
            v["criteria"] = [CriterionScore(**c) for c in v.get("criteria", [])]
            return ScoreCard(**v)

        return cls(
            id=d["id"],
            created=d["created"],
            spec=ScreeningSpec.from_dict(d["spec"]),
            candidates=[Material.from_dict(m) for m in d["candidates"]],
            scorecards={k: card(v) for k, v in d["scorecards"].items()},
            feasibility={k: FeasibilityAssessment(**v) for k, v in d["feasibility"].items()},
            stages=[StageReport(**s) for s in d["stages"]],
            rejections=[Rejection(**r) for r in d["rejections"]],
            criteria=[Criterion.from_dict(c) for c in d["criteria"]],
            mc_note=d.get("mc_note", ""),
        )


# =========================================================================
# Stage 1 – retrieval
# =========================================================================

def _queries(spec: ScreeningSpec) -> list[MaterialQuery]:
    profile = spec.profile
    retrieval = profile.retrieval
    max_hull = spec.max_energy_above_hull if spec.max_energy_above_hull is not None else retrieval.get("max_energy_above_hull")
    gap = spec.band_gap if spec.band_gap != (None, None) else tuple(retrieval.get("band_gap", (None, None)))
    num_el = (None, spec.max_elements)
    common = dict(exclude_elements=tuple(spec.exclude_elements), max_energy_above_hull=max_hull, band_gap=gap, num_elements=num_el)
    if spec.include_elements:
        return [MaterialQuery(elements=tuple(spec.include_elements), limit=spec.candidate_limit, **common)]
    seeds = spec.resolved_seeds() if spec.use_seeds else ()
    if not seeds:
        raise ProviderError("No elements or seed chemical systems specified: add required elements or enable profile seed systems.")
    per_seed = spec.per_seed_limit or retrieval.get("per_seed_limit", 40)
    queries = []
    excluded = set(spec.exclude_elements)
    for seed in seeds:
        if excluded & set(seed.elements):
            continue
        if seed.exact:
            queries.append(MaterialQuery(chemsys="-".join(sorted(seed.elements)), limit=per_seed, **common))
        else:
            queries.append(MaterialQuery(elements=tuple(seed.elements), limit=per_seed, **common))
    return queries


ELECTRODE_PROV = Provenance(
    EvidenceKind.DATABASE,
    source="Materials Project insertion electrodes",
    method="DFT (GGA/GGA+U) intercalation voltage profiles (Aydinol/Ceder method)",
    reference="Shen et al., npj Comput. Mater. 6, 199 (2020)",
    url="https://next-gen.materialsproject.org/batteries",
)


def _retrieve_electrodes(spec: ScreeningSpec, report: StageReport) -> list[Material]:
    ion = spec.resolved_operating().get("working_ion", "Li")
    provider = get_provider("mp")
    rows = provider.insertion_electrodes(ion, tuple(e for e in spec.include_elements if e != ion), tuple(spec.exclude_elements), limit=min(spec.candidate_limit, 1000))
    report.notes.append(f"{len(rows)} {ion}-insertion electrode records retrieved.")
    best: dict[str, dict] = {}
    for row in rows:
        mid = row.get("id_discharge")
        if not mid:
            continue
        if mid not in best or (row.get("energy_grav") or 0) > (best[mid].get("energy_grav") or 0):
            best[mid] = row
    ids = list(best)
    materials: list[Material] = []
    for i in range(0, len(ids), 100):
        materials += provider.search(MaterialQuery(material_ids=tuple(ids[i:i + 100]), limit=100))
    out = []
    for m in materials:
        row = best.get(m.source_id)
        if row is None:
            continue
        values = [
            db_value("average_voltage", row.get("average_voltage"), "V", ELECTRODE_PROV),
            db_value("capacity_grav", row.get("capacity_grav"), "mAh/g", ELECTRODE_PROV),
            db_value("capacity_vol", row.get("capacity_vol"), "mAh/cm³", ELECTRODE_PROV),
            db_value("energy_grav", row.get("energy_grav"), "Wh/kg", ELECTRODE_PROV),
            db_value("max_delta_volume", row.get("max_delta_volume"), "fraction", ELECTRODE_PROV),
            db_value("stability_charge", row.get("stability_charge"), "eV/atom", ELECTRODE_PROV),
            db_value("stability_discharge", row.get("stability_discharge"), "eV/atom", ELECTRODE_PROV),
            PropertyValue("battery_id", str(row.get("battery_id")), "", ELECTRODE_PROV),
            PropertyValue("charged_formula", str(row.get("formula_charge")), "", ELECTRODE_PROV),
        ]
        out.append(m.with_properties([v for v in values if v is not None], overwrite=True))
    return out


def retrieve(spec: ScreeningSpec, uploads: list[Material] | None, progress: ProgressFn) -> tuple[list[Material], StageReport]:
    t0 = time.time()
    report = StageReport("Retrieval", 0, 0, 0.0)
    materials: list[Material] = list(uploads or [])
    if uploads:
        report.notes.append(f"{len(uploads)} uploaded candidates.")
    if spec.providers:
        if spec.profile.retrieval.get("mode") == "electrodes":
            try:
                materials += _retrieve_electrodes(spec, report)
            except ProviderError as error:
                report.warnings.append(str(error))
        else:
            try:
                queries = _queries(spec)
            except ProviderError as error:
                report.warnings.append(str(error))
                queries = []
            for p_i, key in enumerate(spec.providers):
                try:
                    provider = get_provider(key)
                except KeyError as error:
                    report.warnings.append(str(error))
                    continue
                n_before = len(materials)
                failures = 0
                for q_i, q in enumerate(queries):
                    progress("Retrieval", (p_i + q_i / max(len(queries), 1)) / len(spec.providers), f"{provider.name}: {q.chemsys or ','.join(q.elements)}")
                    try:
                        materials += provider.search(q)
                    except ProviderError as error:
                        failures += 1
                        if failures <= 3:
                            report.warnings.append(f"{provider.name}: {error}")
                        if failures >= 3 and len(materials) == n_before:
                            report.warnings.append(f"{provider.name}: stopped after repeated failures.")
                            break
                report.notes.append(f"{provider.name}: {len(materials) - n_before} records from {len(queries)} queries.")
    if len(materials) > spec.candidate_limit and not uploads:
        report.notes.append(f"Truncated to the candidate limit of {spec.candidate_limit} (lowest hull energy first).")
        materials.sort(key=lambda m: (m.numeric("energy_above_hull") if m.numeric("energy_above_hull") is not None else 9.0))
        materials = materials[: spec.candidate_limit]
    report.n_out = len(materials)
    report.n_in = len(materials)
    report.seconds = time.time() - t0
    return materials, report


# =========================================================================
# Stage 3 – gating
# =========================================================================

def gate(materials: list[Material], spec: ScreeningSpec) -> tuple[list[Material], list[Rejection], StageReport]:
    t0 = time.time()
    kept, rejected = [], []
    constraints = [c for c in spec.resolved_constraints() if c.enabled]
    excluded = set(spec.exclude_elements)
    for m in materials:
        reason = None
        if excluded & set(m.elements):
            reason = f"Contains excluded element(s): {', '.join(sorted(excluded & set(m.elements)))}."
        elif spec.include_elements and not set(spec.include_elements) <= set(m.elements):
            reason = "Missing required element(s)."
        elif spec.max_elements and len(m.elements) > spec.max_elements:
            reason = f"More than {spec.max_elements} elements."
        elif spec.exclude_hazardous and m.value("hazard_flags") not in (None, "none"):
            reason = f"Contains hazard-flagged element(s): {m.value('hazard_flags')}."
        else:
            for c in constraints:
                ok = c.check(m.value(c.property))
                if ok is None and c.on_missing == "fail":
                    reason = f"{c.label}: value unavailable."
                    break
                if ok is False:
                    reason = f"Fails {c.label} (value {m.value(c.property):.3g})." if isinstance(m.value(c.property), float) else f"Fails {c.label}."
                    break
        if reason:
            rejected.append(Rejection(m.uid, m.formula, "Feasibility gating", reason))
        else:
            kept.append(m)
    rep = StageReport("Feasibility gating", len(materials), len(kept), time.time() - t0, notes=[f"{len(constraints)} hard constraint(s) applied."])
    return kept, rejected, rep


# =========================================================================
# Stage 4 – enrichment
# =========================================================================

APP_PROV = Provenance(EvidenceKind.CALCULATED, source="Kiln", method="Derived from composition")
DP_PROV = Provenance(EvidenceKind.CALCULATED, source="Kiln", method="Dulong–Petit high-temperature limit, c = 3R per mole of atoms", notes="Valid well above the Debye temperature; excludes latent heat.")


def application_descriptors(m: Material, spec: ScreeningSpec) -> Material:
    comp = Composition(m.composition)
    n = comp.num_atoms
    values: list[PropertyValue] = []
    ion = spec.resolved_operating().get("working_ion")
    if ion:
        values.append(PropertyValue("working_ion_fraction", round(comp[ion] / n, 4) if ion in m.composition else 0.0, "atom frac.", APP_PROV))
        reducible = {"Ti", "Ge", "V", "Nb", "Ta", "Mo", "W", "Fe", "Co", "Ni", "Mn", "Cr", "Cu", "Sn", "Sb", "Bi"}
        values.append(PropertyValue("reducible_tm_fraction", round(sum(comp[e] for e in m.composition if e in reducible) / n, 4), "atom frac.", Provenance(EvidenceKind.HEURISTIC, "Kiln", "Fraction of elements commonly reduced by Li metal")))
    mean_mass = comp.weight / n  # g/mol per atom
    cp = 3 * R_GAS / (mean_mass / 1000.0)
    values.append(PropertyValue("specific_heat_dp", round(cp, 1), "J/kg·K", DP_PROV))
    rho = m.numeric("density")
    if rho is not None:
        values.append(PropertyValue("volumetric_heat_capacity", round(cp * rho * 1000 / 1e6, 3), "MJ/m³·K", DP_PROV))
    straddle = straddles_water_redox(m, spec.resolved_operating().get("pH", 7.0))
    if straddle is not None:
        values.append(PropertyValue("water_redox_straddle", straddle, "", Provenance(EvidenceKind.CALCULATED, "Kiln", "Butler–Ginley edges vs water redox levels", notes="Empirical band-edge estimate.")))
    return m.with_properties(values)


def ml_enrichment(materials: list[Material], spec: ScreeningSpec, report: StageReport, progress: ProgressFn) -> list[Material]:
    from kiln.ml.composition_model import available_models, predict_compositions

    if not available_models():
        report.warnings.append("Composition models are not trained (run `python -m kiln.ml.composition_model`); ML predictions skipped.")
    out = list(materials)

    # Structure-based predictions for candidates lacking database energies.
    need = [i for i, m in enumerate(out) if m.structure is not None and m.prop("formation_energy_per_atom") is None and not has_errors(m)]
    if need:
        try:
            from kiln.ml import structure_model as sm

            if spec.relax_uploads:
                for count, i in enumerate(need[: spec.relax_uploads]):
                    progress("Enrichment", count / max(len(need), 1), f"Relaxing {out[i].formula} (CHGNet)")
                    try:
                        diag = sm.relax(out[i].structure)
                        out[i] = replace(out[i], structure=diag["final_structure"]).with_properties(sm.relaxation_properties(diag))
                    except Exception as error:  # relaxation failure is reported, not fatal
                        report.warnings.append(f"Relaxation failed for {out[i].uid}: {type(error).__name__}.")
            progress("Enrichment", 0.3, f"M3GNet formation energies for {len(need)} structures")
            energies, _ = sm.predict_eform([out[i].structure for i in need])
            card = sm.load_card()
            provider = get_provider("mp")
            from kiln.science.thermo import predicted_hull_energy

            from pymatgen.core import Structure as _Struct

            ref_cache: dict[str, list[dict]] = {}
            for i, e in zip(need, energies):
                if not np.isfinite(e):
                    continue
                pv = sm.eform_property(float(e), card)
                vals = [pv]
                m = out[i]
                hull = None
                try:
                    if m.chemsys not in ref_cache:
                        refs = provider.chemsys_structures(m.chemsys)
                        # Model-consistent hull: competing phases are re-evaluated with the SAME model,
                        # so systematic offsets (e.g. MP2020 vs 2019 U corrections) cancel.
                        compounds = [r for r in refs if len(_Struct.from_dict(r["structure"]).composition.elements) > 1]
                        ref_e, _ = sm.predict_eform([_Struct.from_dict(r["structure"]) for r in compounds]) if compounds else (np.array([]), None)
                        ref_cache[m.chemsys] = [
                            {"material_id": r["material_id"], "composition": {str(k): float(v) for k, v in _Struct.from_dict(r["structure"]).composition.items()}, "formation_energy_per_atom": float(x)}
                            for r, x in zip(compounds, ref_e) if np.isfinite(x)
                        ]
                    hull = predicted_hull_energy(m.composition, float(e), ref_cache[m.chemsys])
                except ProviderError as error:
                    if len(report.warnings) < 8:
                        report.warnings.append(f"Hull reference structures unavailable for {m.chemsys}: {error}")
                if hull is not None:
                    vals.append(PropertyValue(
                        "energy_above_hull", round(max(hull.e_above_hull, 0.0), 4), "eV/atom",
                        Provenance(EvidenceKind.PREDICTED, source=f"Kiln model-consistent hull (M3GNet on candidate + {hull.n_reference_entries} MP reference phases)",
                                   method="pymatgen PhaseDiagram; candidate and near-hull MP competing phases all evaluated with M3GNet", version=sm.EFORM_MODEL,
                                   notes=f"Signed distance {hull.e_above_hull:+.3f} eV/atom; decomposition: {', '.join(f'{k} ({v:.2f})' for k, v in hull.decomposition.items())}. "
                                         "Relative energies from one model cancel systematic offsets but not structure-specific errors; uncertainty is the model's per-structure interval (conservative). Verify with DFT."),
                        uncertainty=pv.uncertainty,
                        interval=(round(max(hull.e_above_hull - (pv.interval[1] - pv.interval[0]) / 2, 0.0), 4), round(hull.e_above_hull + (pv.interval[1] - pv.interval[0]) / 2, 4)) if pv.interval else None,
                        interval_level=pv.interval_level,
                    ))
                    vals.append(PropertyValue("is_stable", hull.e_above_hull <= 0.0, "", vals[-1].provenance))
                out[i] = m.with_properties(vals)
            report.notes.append(f"M3GNet formation energies and predicted hull distances for {len(need)} structures.")
        except Exception as error:
            report.warnings.append(f"Structure-model predictions unavailable: {type(error).__name__}: {str(error)[:160]}")

    # Composition-model predictions for everyone (kept as alternates where DB values exist).
    progress("Enrichment", 0.6, "Composition-model predictions")
    preds = predict_compositions([m.composition for m in out])
    if preds:
        for i, values in enumerate(preds):
            out[i] = out[i].with_properties(values)
        report.notes.append(f"Composition-model predictions for {len(out)} candidates (stored alongside, never replacing, database values).")
    return out


def literature_enrichment(materials: list[Material], ranked_uids: list[str], spec: ScreeningSpec, report: StageReport, progress: ProgressFn) -> list[Material]:
    from kiln.data.literature import literature_available, precedent_properties

    ok, detail = literature_available()
    if not ok:
        report.warnings.append(detail)
        return materials
    by_uid = {m.uid: m for m in materials}
    formulas: list[str] = []
    for uid in ranked_uids:
        f = by_uid[uid].formula
        if f not in formulas:
            formulas.append(f)
        if len(formulas) >= spec.literature_limit:
            break
    progress("Enrichment", 0.8, f"Literature precedent for {len(formulas)} formulas (OpenAlex)")
    props, errors = precedent_properties(formulas, spec.profile.literature_terms)
    report.warnings.extend(f"Literature: {e}" for e in errors)
    report.notes.append(f"OpenAlex precedent counts for {len(props)} of the top {len(formulas)} shortlisted formulas. Precedent refines ordering within the shortlist; candidates outside it are not penalised for the missing value.")
    return [m.with_properties(props[m.formula], overwrite=True) if m.formula in props else m for m in materials]


def consistency_check(m: Material) -> Material:
    """Flag database values that fall far outside the ML prediction interval.
    Nothing is overwritten: disagreement is surfaced for expert review."""
    from kiln.core.material import ValidationIssue

    issues = []
    for name in ("band_gap", "formation_energy_per_atom"):
        db = m.prop(name)
        pred = m.alternate(name, EvidenceKind.PREDICTED)
        if db is None or pred is None or db.kind != EvidenceKind.DATABASE or pred.interval is None or db.numeric is None:
            continue
        lo, hi = pred.interval
        width = (hi - lo) / 2
        z95 = width * 1.96 / 1.645 if pred.interval_level == 0.9 else width
        if abs(db.numeric - pred.numeric) > z95:
            issues.append(ValidationIssue("warning", "db_model_disagreement",
                f"{property_label(name)}: {db.provenance.source} reports {db.numeric:.3g} {db.unit} but the composition model predicts {pred.numeric:.3g} "
                f"({lo:.3g}–{hi:.3g}, 90%). Possible database artifact or unusual compound — review before relying on it."))
    return m.with_issues(issues) if issues else m


def pourbaix_refinement(materials: list[Material], uids: list[str], spec: ScreeningSpec, report: StageReport, progress: ProgressFn) -> list[Material]:
    from kiln.science.thermo import potential_vs_she, pourbaix_decomposition

    op = spec.resolved_operating()
    ph, v_rhe = float(op.get("pH", 14.0)), float(op.get("potential_rhe", 1.6))
    v_she = potential_vs_she(v_rhe, ph)
    provider = get_provider("mp")
    index = {m.uid: i for i, m in enumerate(materials)}
    out = list(materials)
    done = 0
    eligible = [uid for uid in uids if out[index[uid]].source == "mp" and len([e for e in out[index[uid]].elements if e not in ("O", "H")]) <= 3]
    systems = sorted({out[index[uid]].chemsys for uid in eligible})
    entries_by_sys: dict[str, list[dict]] = {}
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(provider.pourbaix_entries, cs): cs for cs in systems}
        for n, fut in enumerate(as_completed(futures)):
            cs = futures[fut]
            progress("Electrochemical stability", n / max(len(systems), 1), f"Pourbaix data: {cs}")
            try:
                entries_by_sys[cs] = fut.result()
            except ProviderError as error:
                report.warnings.append(f"Pourbaix data unavailable for {cs}: {error}")
    for uid in eligible:
        m = out[index[uid]]
        if m.chemsys not in entries_by_sys:
            continue
        pv = pourbaix_decomposition(m, entries_by_sys[m.chemsys], ph, v_she)
        if pv is not None:
            out[index[uid]] = m.with_properties([pv], overwrite=True)
            done += 1
    report.notes.append(f"Pourbaix decomposition energies at pH {ph:g}, {v_rhe:+.2f} V_RHE for {done} of {len(uids)} shortlisted candidates (MP entries with ≤3 non-O/H elements).")
    return out


# =========================================================================
# Stage 5/6 – scoring, uncertainty, robustness
# =========================================================================

def _value_matrix(materials: list[Material], criteria: list[Criterion], assumed: dict) -> tuple[np.ndarray, np.ndarray, list[list[PropertyValue | None]]]:
    n, k = len(materials), len(criteria)
    v = np.full((n, k), np.nan)
    s = np.zeros((n, k))
    pvs: list[list[PropertyValue | None]] = []
    for i, m in enumerate(materials):
        row = []
        for j, c in enumerate(criteria):
            pv = m.prop(c.property)
            row.append(pv)
            if pv is None or pv.numeric is None:
                continue
            v[i, j] = pv.numeric
            if isinstance(pv.value, bool):
                continue
            if pv.uncertainty is not None:
                s[i, j] = pv.uncertainty
            elif pv.kind == EvidenceKind.DATABASE or pv.kind == EvidenceKind.CALCULATED:
                s[i, j] = assumed.get(c.property, 0.0)
        pvs.append(row)
    return v, s, pvs


def _aggregate(d: np.ndarray, w: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """d: (..., n, k) desirabilities with NaN for missing; w: (k,) or (..., k)."""
    avail = np.isfinite(d)
    wb = np.broadcast_to(w, d.shape) if w.ndim == 1 else w[..., None, :] * np.ones_like(d)
    wa = np.where(avail, wb, 0.0)
    wsum = wa.sum(axis=-1)
    total = wb.sum(axis=-1)
    dd = np.where(avail, d, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        if mode == "geometric":
            score = np.exp((wa * np.log(np.clip(dd, 0.02, 1.0))).sum(axis=-1) / wsum)
        else:
            score = (wa * dd).sum(axis=-1) / wsum
    score = np.where(wsum > 0, score, 0.0)
    coverage = np.where(total > 0, wsum / total, 0.0)
    return score, coverage


def score_candidates(materials: list[Material], spec: ScreeningSpec, rng: np.random.Generator) -> tuple[dict[str, ScoreCard], list[Criterion], str]:
    criteria = [c for c in spec.resolved_criteria() if c.enabled and c.weight > 0]
    n = len(materials)
    if n == 0 or not criteria:
        return {}, criteria, ""
    w = np.array([c.weight for c in criteria], dtype=float)
    v, s, pvs = _value_matrix(materials, criteria, spec.assumed_sigma)
    d = np.column_stack([desirability(c, v[:, j]) for j, c in enumerate(criteria)])
    score, coverage = _aggregate(d, w, spec.aggregation)
    exempt = [j for j, c in enumerate(criteria) if c.property in COVERAGE_EXEMPT]
    if exempt:
        keep = [j for j in range(len(criteria)) if j not in exempt]
        _, coverage = _aggregate(d[:, keep], w[keep], spec.aggregation) if keep else (None, coverage)
    lam = float(np.clip(spec.missing_penalty, 0, 1))
    adjusted = score * (1 - lam * (1 - coverage))

    # Category scores and Pareto fronts.
    cats = sorted({c.category for c in criteria})
    cat_scores = {}
    for cat in cats:
        idx = [j for j, c in enumerate(criteria) if c.category == cat]
        cs, cov = _aggregate(d[:, idx], w[idx], spec.aggregation)
        cat_scores[cat] = np.where(cov > 0, cs, np.nan)
    pareto_cols = [cat_scores[c] for c in ("performance", "stability", "economics") if c in cat_scores]
    fronts = pareto_fronts(np.column_stack(pareto_cols)) if pareto_cols else np.zeros(n, dtype=int)

    # Monte Carlo uncertainty propagation.
    samples = max(0, int(spec.mc_samples))
    top_k = min(spec.top_k, n)
    p_top = np.full(n, np.nan)
    p05 = p95 = np.full(n, np.nan)
    mc_note = ""
    if samples:
        noise = rng.standard_normal((samples, n, len(criteria))) * s[None]
        vs = v[None] + noise
        ds = np.stack([np.column_stack([desirability(c, vs[t, :, j]) for j, c in enumerate(criteria)]) for t in range(samples)])
        sc_s, cov_s = _aggregate(ds, w, spec.aggregation)
        adj_s = sc_s * (1 - lam * (1 - cov_s))
        ranks = np.argsort(np.argsort(-adj_s, axis=1), axis=1)
        p_top = (ranks < top_k).mean(axis=0)
        p05, p95 = np.percentile(adj_s, 5, axis=0), np.percentile(adj_s, 95, axis=0)
        used = sorted({criteria[j].property for j in range(len(criteria)) if np.any(s[:, j] > 0)})
        mc_note = (f"{samples} Monte Carlo samples. Uncertainty sources: model-reported intervals for ML predictions; assumed σ for database values "
                   f"({', '.join(f'{k} {v:g}' for k, v in spec.assumed_sigma.items())}). Properties with propagated uncertainty: {', '.join(used) or 'none'}.")

    # Weight sensitivity (Dirichlet perturbation around the chosen weights).
    wn = w / w.sum()
    wsamp = rng.dirichlet(wn * 30.0 + 1e-3, size=200)
    sc_w, cov_w = _aggregate(np.broadcast_to(d, (200, n, len(criteria))), wsamp, spec.aggregation)
    adj_w = sc_w * (1 - lam * (1 - cov_w))
    ranks_w = np.argsort(np.argsort(-adj_w, axis=1), axis=1)
    robust = (ranks_w < top_k).mean(axis=0)

    order = np.argsort(-adjusted, kind="stable")
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(1, n + 1)

    cards: dict[str, ScoreCard] = {}
    for i, m in enumerate(materials):
        crit_scores, strengths, weaknesses, missing = [], [], [], []
        pred_weight = 0.0
        for j, c in enumerate(criteria):
            pv = pvs[i][j]
            dij = None if not np.isfinite(d[i, j]) else float(d[i, j])
            crit_scores.append(CriterionScore(
                c.id, None if pv is None or pv.numeric is None else float(pv.numeric), dij,
                pv.kind.value if pv else None, pv.provenance.source if pv else None,
                (pv.uncertainty if pv and pv.uncertainty is not None else (float(s[i, j]) if s[i, j] > 0 else None)),
            ))
            if dij is None:
                missing.append(c.label)
            else:
                if pv.kind == EvidenceKind.PREDICTED:
                    pred_weight += c.weight
                fmt = _fmt(pv)
                if dij >= 0.8:
                    strengths.append(f"{c.label}: {fmt}")
                elif dij <= 0.3:
                    weaknesses.append(f"{c.label}: {fmt}")
        cov = float(coverage[i])
        pred_share = pred_weight / w.sum()
        reasons = []
        if cov < 0.6:
            reasons.append(f"Only {cov:.0%} of criterion weight has data.")
        if pred_share > 0.3:
            reasons.append(f"{pred_share:.0%} of criterion weight rests on ML predictions.")
        if np.isfinite(p_top[i]) and rank[i] <= top_k and p_top[i] < 0.5:
            reasons.append(f"Top-{top_k} membership is uncertain (P = {p_top[i]:.2f} under property uncertainty).")
        if robust[i] < 0.5 and rank[i] <= top_k:
            reasons.append(f"Rank is sensitive to criterion weights (top-{top_k} in {robust[i]:.0%} of weight perturbations).")
        if cov >= 0.85 and pred_share <= 0.25 and not reasons:
            confidence = "high"
            reasons.append("Most criteria are backed by database/calculated evidence and the rank is stable.")
        elif cov < 0.6 or pred_share > 0.6:
            confidence = "low"
        else:
            confidence = "medium"
        cards[m.uid] = ScoreCard(
            uid=m.uid, score=float(score[i]), adjusted_score=float(adjusted[i]), coverage=cov,
            category_scores={k: (None if not np.isfinite(v_[i]) else round(float(v_[i]), 4)) for k, v_ in cat_scores.items()},
            criteria=crit_scores, strengths=strengths[:4], weaknesses=weaknesses[:4], missing=missing,
            pareto_front=int(fronts[i]),
            score_p05=None if not np.isfinite(p05[i]) else round(float(p05[i]), 4),
            score_p95=None if not np.isfinite(p95[i]) else round(float(p95[i]), 4),
            p_top_k=None if not np.isfinite(p_top[i]) else round(float(p_top[i]), 3),
            weight_robustness=round(float(robust[i]), 3), rank=int(rank[i]),
            confidence=confidence, confidence_reasons=reasons,
        )
    return cards, criteria, mc_note


def _fmt(pv: PropertyValue) -> str:
    if isinstance(pv.value, bool):
        return "yes" if pv.value else "no"
    if isinstance(pv.value, (int, float)):
        unit = f" {pv.unit}" if pv.unit and pv.unit not in ("ordinal",) else ""
        tag = f" [{pv.kind.short}]"
        return f"{pv.value:.3g}{unit}{tag}"
    return str(pv.value)


def next_steps(m: Material, card: ScoreCard, profile: ApplicationProfile, criteria: list[Criterion]) -> list[str]:
    steps = []
    hull = m.prop("energy_above_hull")
    if m.structure is None:
        steps.append("Generate candidate structures (prototype substitution or a generative model) and relax them; structure-based stability is unavailable.")
    if hull is not None and hull.kind == EvidenceKind.PREDICTED:
        steps.append("Confirm stability with a DFT relaxation and convex-hull construction (prediction-only today).")
    if hull is not None and hull.numeric is not None and 0.025 < hull.numeric <= 0.2:
        steps.append("Metastable: consider low-temperature / kinetic synthesis routes and check competing phases in the decomposition products.")
    by_label = {c.label: c for c in criteria}
    for label in card.missing[:2]:
        c = by_label.get(label)
        if c is not None:
            steps.append(f"Obtain {property_label(c.property).lower()} (currently unavailable) — needed for '{c.label}'.")
    if not m.experimental_refs:
        steps.append("Search literature for synthesis reports of this composition (Literature panel).")
    steps.extend(profile.next_steps[:1])
    return steps[:5]


# =========================================================================
# Orchestration
# =========================================================================

def run_screening(spec: ScreeningSpec, uploads: list[Material] | None = None, progress: ProgressFn | None = None, seed: int = 0) -> ScreeningRun:
    progress = progress or (lambda *_: None)
    rng = np.random.default_rng(seed)
    stages: list[StageReport] = []
    rejections: list[Rejection] = []

    progress("Retrieval", 0.0, "Querying providers")
    raw, rep = retrieve(spec, uploads, progress)
    stages.append(rep)

    t0 = time.time()
    progress("Validation", 0.0, f"Validating {len(raw)} records")
    normalized, merged = normalize(raw)
    valid = []
    for m in normalized:
        if has_errors(m):
            errs = "; ".join(i.message for i in m.issues if i.severity == "error")
            rejections.append(Rejection(m.uid, m.formula, "Validation", errs))
        else:
            valid.append(m)
    rep = StageReport("Validation", len(raw), len(valid), time.time() - t0,
                      notes=[f"{len(merged)} duplicate record(s) merged across sources.", f"{len(normalized) - len(valid)} record(s) failed validation."])
    stages.append(rep)

    t0 = time.time()
    progress("Enrichment", 0.0, "Calculated properties")
    rep = StageReport("Enrichment", len(valid), len(valid), 0.0)
    enriched = [application_descriptors(calculated_properties(m), spec) for m in valid]
    if spec.use_ml:
        enriched = ml_enrichment(enriched, spec, rep, progress)
        # Descriptors depending on predicted gaps (band edges) for structure-free candidates.
        enriched = [application_descriptors(calculated_properties(m), spec) if m.prop("cbm_vs_vacuum") is None else m for m in enriched]
    enriched = [consistency_check(m) for m in enriched]
    flagged = sum(any(i.code == "db_model_disagreement" for i in m.issues) for m in enriched)
    if flagged:
        rep.notes.append(f"{flagged} candidate(s) have database values outside the ML model's 95% interval (flagged for review, not altered).")
    feas: dict[str, FeasibilityAssessment] = {}
    for i, m in enumerate(enriched):
        enriched[i], feas[m.uid] = feasibility_properties(m)
    rep.seconds = time.time() - t0
    stages.append(rep)

    gated, rej, rep = gate(enriched, spec)
    rejections += rej
    stages.append(rep)

    t0 = time.time()
    progress("Scoring", 0.0, f"Scoring {len(gated)} candidates")
    cards, criteria, mc_note = score_candidates(gated, spec, rng)
    has_pourbaix = any(c.property == "pourbaix_decomposition" for c in criteria)
    if has_pourbaix and spec.run_pourbaix and gated:
        prep = StageReport("Electrochemical stability", len(gated), len(gated), 0.0)
        top = [uid for uid, _ in sorted(cards.items(), key=lambda kv: kv[1].rank)][: spec.pourbaix_top_k]
        t1 = time.time()
        gated = pourbaix_refinement(gated, top, spec, prep, progress)
        prep.seconds = time.time() - t1
        stages.append(prep)
        t0 = time.time()
        cards, criteria, mc_note = score_candidates(gated, spec, rng)
    if spec.use_literature and gated and any(c.property == "literature_precedent" for c in criteria):
        lrep = StageReport("Literature precedent", len(gated), len(gated), 0.0)
        t1 = time.time()
        shortlist = [uid for uid, _ in sorted(cards.items(), key=lambda kv: kv[1].rank)]
        gated = literature_enrichment(gated, shortlist, spec, lrep, progress)
        lrep.seconds = time.time() - t1
        stages.append(lrep)
        t0 = time.time()
        cards, criteria, mc_note = score_candidates(gated, spec, rng)
    profile = spec.profile
    for m in gated:
        cards[m.uid].next_steps = next_steps(m, cards[m.uid], profile, criteria)
    stages.append(StageReport("Scoring & ranking", len(gated), len(gated), time.time() - t0, notes=[mc_note] if mc_note else []))
    progress("Done", 1.0, "Complete")
    return ScreeningRun(
        id=uuid.uuid4().hex[:10], created=utcnow(), spec=spec, candidates=gated, scorecards=cards,
        feasibility={k: v for k, v in feas.items() if k in cards}, stages=stages, rejections=rejections,
        criteria=criteria, mc_note=mc_note,
    )


def rescore(run: ScreeningRun, spec: ScreeningSpec, seed: int = 0) -> ScreeningRun:
    """Re-rank an existing run with new weights/criteria without re-querying."""
    rng = np.random.default_rng(seed)
    cards, criteria, mc_note = score_candidates(run.candidates, spec, rng)
    for m in run.candidates:
        cards[m.uid].next_steps = next_steps(m, cards[m.uid], spec.profile, criteria)
    return replace(run, spec=spec, scorecards=cards, criteria=criteria, mc_note=mc_note)


def element_symbols(values) -> tuple[str, ...]:
    out = []
    for v in values:
        sym = str(v).strip()
        if not sym:
            continue
        sym = sym[0].upper() + sym[1:].lower()
        Element(sym)
        if sym not in out:
            out.append(sym)
    return tuple(out)
