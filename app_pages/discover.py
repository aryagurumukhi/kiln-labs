from __future__ import annotations

from dataclasses import replace

import pandas as pd
import streamlit as st

from kiln.assistant.parser import parse_request
from kiln.data.providers import PROVIDER_KEYS
from kiln.data.uploads import parse_uploads
from kiln.screening.applications import PROFILES, get_profile
from kiln.screening.criteria import SeedSystem
from kiln.screening.engine import ScreeningSpec, element_symbols, run_screening
from kiln.ui.common import set_run, store

EXAMPLES = {
    "Alkaline OER": "Find promising, stable, earth-abundant materials for alkaline water electrolysis. Prioritize candidates with strong predicted catalytic activity, low material cost, and good stability under alkaline operating conditions.",
    "Co-free cathode": "Cobalt-free lithium-ion cathode materials with high specific energy and small volume change on cycling.",
    "Pb-free PV": "Non-toxic, lead-free photovoltaic absorbers made from earth-abundant elements.",
    "Solid electrolyte": "Stable lithium solid-state electrolytes with a wide electrochemical window, avoiding germanium.",
    "Thermoelectric": "Unexplored, tellurium-free thermoelectric materials for mid-temperature waste heat recovery.",
}

st.title("Discover", anchor=False)
st.caption("Describe a materials problem. Kiln turns it into an editable screening workflow over real databases and your own candidates.")

# ---------------------------------------------------------------- request
with st.container(border=True):
    picked = st.pills("Examples", list(EXAMPLES), selection_mode="single", key="example_pick")
    if picked and st.session_state.get("_last_example") != picked:
        st.session_state["objective"] = EXAMPLES[picked]
        st.session_state["_last_example"] = picked
    objective = st.text_area("Research objective", key="objective", height=96, placeholder="e.g. Find stable, earth-abundant OER catalysts for alkaline electrolysis…")
    row = st.container(horizontal=True, vertical_alignment="center")
    if row.button("Interpret request", type="primary", icon=":material/auto_awesome:"):
        if not (objective or "").strip():
            st.warning("Describe the materials problem first, or pick an example above.", icon=":material/edit:")
            st.stop()
        spec, warnings = parse_request(objective)
        st.session_state["spec"] = spec
        st.session_state["spec_warnings"] = warnings
        st.session_state.pop("criteria_editor", None)
    if row.button("Configure manually", icon=":material/tune:"):
        st.session_state["spec"] = ScreeningSpec(objective=objective or "", application="general")
        st.session_state["spec_warnings"] = []
    from kiln.config import get_settings

    row.caption("Interpreter: " + ("Claude (structured output, validated)" if get_settings().anthropic_api_key else "rule-based ontology · set `ANTHROPIC_API_KEY` for LLM interpretation"))

spec: ScreeningSpec | None = st.session_state.get("spec")
if spec is None:
    st.subheader("How Kiln screens", anchor=False)
    cols = st.columns(4)
    steps = [
        (":material/manage_search:", "Retrieve", "Materials Project, Alexandria (OPTIMADE) and uploaded CIF/CSV candidates, normalised and deduplicated."),
        (":material/fact_check:", "Validate", "Structure checks, symmetry, charge balance, DB-vs-model consistency, hard constraints."),
        (":material/science:", "Evaluate", "Application criteria, Pourbaix stability, physical models, ML predictions with calibrated intervals."),
        (":material/insights:", "Decide", "Uncertainty-aware ranking, Pareto trade-offs, feasibility ledger, next-experiment batches."),
    ]
    for col, (icon, title, text) in zip(cols, steps):
        with col.container(border=True, height="stretch"):
            st.markdown(f"#### {icon} {title}")
            st.caption(text)
    st.stop()

for w in st.session_state.get("spec_warnings", []):
    st.warning(w, icon=":material/warning:")

# ---------------------------------------------------------------- interpretation
profile = get_profile(spec.application)
left, right = st.columns([3, 2], gap="medium")
with left.container(border=True):
    st.markdown(f"##### :material/psychology: Interpretation · `{spec.parser}`")
    for n in spec.interpretation or ["Manual configuration."]:
        st.markdown(f"- {n}")
with right.container(border=True):
    st.markdown("##### :material/block: Not evaluable with available data")
    if spec.unmapped:
        for u in spec.unmapped:
            st.markdown(f"- :orange[{u}]")
    else:
        st.caption("All stated requirements map onto available criteria.")

# ---------------------------------------------------------------- spec editor
st.subheader("Screening workflow", anchor=False)
with st.container(border=True):
    c1, c2, c3 = st.columns([2, 2, 1])
    app_ids = list(PROFILES)
    new_app = c1.selectbox("Application profile", app_ids, index=app_ids.index(spec.application), format_func=lambda i: f"{PROFILES[i].domain} · {PROFILES[i].name}")
    if new_app != spec.application:
        spec = replace(spec, application=new_app, criteria=None, constraints=None, seeds=None)
        st.session_state["spec"] = spec
        st.session_state.pop("criteria_editor", None)
        profile = get_profile(new_app)
    providers = c2.multiselect("Data sources", list(PROVIDER_KEYS), default=list(spec.providers), format_func=lambda k: PROVIDER_KEYS[k],
                               help="OQMD's OPTIMADE endpoint is often slow; failures are reported, never silent.")
    limit = c3.number_input("Candidate limit", 10, 2000, int(spec.candidate_limit), step=50)
    st.caption(profile.description)

    e1, e2, e3, e4 = st.columns(4)
    inc = e1.text_input("Must contain (symbols)", ", ".join(spec.include_elements), help="Overrides seed systems when set.")
    exc = e2.text_input("Exclude (symbols)", ", ".join(spec.exclude_elements))
    default_hull = spec.max_energy_above_hull if spec.max_energy_above_hull is not None else profile.retrieval.get("max_energy_above_hull", 0.2)
    max_hull = e3.number_input("Retrieval E_hull ≤ (eV/atom)", 0.0, 1.0, float(default_hull), step=0.025, format="%.3f")
    max_el = e4.number_input("Max elements (0 = any)", 0, 10, int(spec.max_elements or 0))

    if profile.retrieval.get("mode") != "electrodes":
        seeds = spec.resolved_seeds()
        use_seeds = st.toggle(f"Use profile seed chemical systems ({len(seeds)})", value=spec.use_seeds and not inc.strip(), help=profile.seed_rationale)
        if use_seeds:
            seed_text = st.text_area("Seed chemical systems (one per line, exact systems)", "\n".join("-".join(s.elements) for s in seeds), height=90, help=profile.seed_rationale)
            seeds = tuple(SeedSystem(tuple(x.strip() for x in line.split("-") if x.strip()), exact=True) for line in seed_text.splitlines() if line.strip())
    else:
        use_seeds, seeds = False, ()
        st.caption(f"Retrieval: Materials Project insertion-electrode records for working ion **{spec.resolved_operating().get('working_ion', 'Li')}**.")

    op = spec.resolved_operating()
    o1, o2, o3 = st.columns(3)
    operating = dict(spec.operating)
    if "pH" in op or any(c.property == "pourbaix_decomposition" for c in profile.criteria):
        operating["pH"] = o1.number_input("Electrolyte pH", 0.0, 14.0, float(op.get("pH", 7.0)), step=1.0)
        operating["potential_rhe"] = o2.number_input("Potential (V vs RHE)", -1.0, 2.5, float(op.get("potential_rhe", 1.23)), step=0.05)
    if profile.id in ("battery_cathode", "solid_electrolyte"):
        ions = ["Li", "Na", "K", "Mg", "Ca", "Zn", "Al"]
        operating["working_ion"] = o3.selectbox("Working ion", ions, index=ions.index(op.get("working_ion", "Li")))

    st.markdown("###### Criteria and weights")
    crit_df = pd.DataFrame([{
        "enabled": c.enabled, "criterion": c.label, "weight": c.weight, "category": c.category, "property": c.property,
        "mapping": c.describe_mapping(), "proxy": c.proxy, "id": c.id,
    } for c in spec.resolved_criteria()])
    edited = st.data_editor(
        crit_df, key="criteria_editor", hide_index=True, disabled=["criterion", "category", "property", "mapping", "proxy", "id"],
        column_config={
            "enabled": st.column_config.CheckboxColumn("On", width="small"),
            "weight": st.column_config.NumberColumn("Weight", min_value=0.0, max_value=10.0, step=0.5, width="small"),
            "proxy": st.column_config.CheckboxColumn("Proxy", help="The property stands in for the real quantity of interest."),
            "id": None,
        },
        alt="Screening criteria with editable weights",
    )
    with st.expander("Criterion rationale"):
        for c in spec.resolved_criteria():
            st.markdown(f"**{c.label}** — {c.rationale or 'No additional rationale.'}")

    with st.expander("Advanced options"):
        a1, a2, a3, a4 = st.columns(4)
        use_ml = a1.toggle("ML predictions", spec.use_ml)
        run_pbx = a2.toggle("Pourbaix refinement", spec.run_pourbaix, help="Electrochemical stability for the shortlist (MP data, ≤ 3 non-O/H elements).")
        use_lit = a3.toggle("Literature precedent", spec.use_literature, help="OpenAlex counts for the shortlist. The anonymous daily budget is small; set OPENALEX_API_KEY.")
        hazardous = a4.toggle("Exclude hazardous elements", spec.exclude_hazardous)
        b1, b2, b3, b4 = st.columns(4)
        aggregation = b1.segmented_control("Aggregation", ["geometric", "arithmetic"], default=spec.aggregation, help="Geometric means penalise any very poor criterion (non-compensatory).")
        penalty = b2.slider("Missing-evidence penalty λ", 0.0, 1.0, float(spec.missing_penalty), 0.05, help="Score × (1 − λ·(1 − coverage)).")
        mc = b3.number_input("Monte Carlo samples", 0, 2000, int(spec.mc_samples), step=100)
        top_k = b4.number_input("Shortlist size k", 3, 50, int(spec.top_k))
        s1, s2 = st.columns(2)
        sig_h = s1.number_input("Assumed σ for DB hull energy (eV/atom)", 0.0, 0.2, float(spec.assumed_sigma.get("energy_above_hull", 0.03)), step=0.005, format="%.3f",
                                help="DFT values carry no reported error bars; this user-adjustable assumption drives the Monte Carlo spread.")
        relax_n = s2.number_input("Relax uploaded structures with CHGNet (max)", 0, 200, int(spec.relax_uploads), help="~1–5 s per structure on CPU.")

# ---------------------------------------------------------------- uploads
with st.container(border=True):
    st.markdown("##### :material/upload_file: Your candidates (optional)")
    st.caption("Upload generated candidates as CIF, POSCAR, extended XYZ, ZIP archives, or a CSV with a `formula` column. They get ML-predicted properties (labelled as predictions) and are screened alongside database records.")
    files = st.file_uploader("Candidate files", type=["cif", "vasp", "poscar", "xyz", "extxyz", "zip", "csv"], accept_multiple_files=True, label_visibility="collapsed")
    uploads = None
    if files:
        report = parse_uploads([(f.name, f.getvalue()) for f in files])
        uploads = report.materials
        st.success(f"Parsed {len(uploads)} candidate(s).", icon=":material/check_circle:")
        for e in report.errors[:10]:
            st.warning(e, icon=":material/error:")
    only_uploads = st.toggle("Screen uploaded candidates only (skip database retrieval)", value=False, disabled=not uploads)

# ---------------------------------------------------------------- run
def _build_spec() -> ScreeningSpec:
    by_id = {c.id: c for c in spec.resolved_criteria()}
    criteria = tuple(replace(by_id[r.id], weight=float(r.weight), enabled=bool(r.enabled)) for r in edited.itertuples())
    return replace(
        spec,
        objective=objective or spec.objective,
        providers=() if only_uploads else tuple(providers),
        include_elements=element_symbols(inc.split(",")),
        exclude_elements=element_symbols(exc.split(",")),
        max_energy_above_hull=float(max_hull),
        max_elements=int(max_el) or None,
        candidate_limit=int(limit),
        use_seeds=use_seeds,
        seeds=seeds if use_seeds else spec.seeds,
        criteria=criteria,
        operating=operating,
        use_ml=use_ml, run_pourbaix=run_pbx, use_literature=use_lit, exclude_hazardous=hazardous,
        aggregation=aggregation or "geometric", missing_penalty=float(penalty), mc_samples=int(mc), top_k=int(top_k),
        assumed_sigma={**spec.assumed_sigma, "energy_above_hull": float(sig_h)}, relax_uploads=int(relax_n),
    )


if st.button("Run screening", type="primary", icon=":material/play_arrow:", width="stretch"):
    try:
        final = _build_spec()
    except ValueError as error:
        st.error(f"Invalid element symbol: {error}", icon=":material/error:")
        st.stop()
    st.session_state["spec"] = final
    with st.status("Running screening pipeline…", expanded=True) as status:
        bar = st.progress(0.0)
        line = st.empty()

        def progress(stage: str, frac: float, msg: str) -> None:
            bar.progress(min(max(frac, 0.0), 1.0), text=stage)
            line.caption(msg)

        try:
            run = run_screening(final, uploads=uploads, progress=progress)
        except Exception as error:  # surface, never swallow
            status.update(label="Screening failed", state="error")
            st.exception(error)
            st.stop()
        status.update(label=f"Screened {len(run.candidates)} candidates", state="complete", expanded=False)
    set_run(run)
    store().save_run(run, title=(final.objective or final.profile.name)[:90], project_id=st.session_state.get("project_id"))
    st.session_state["just_ran"] = True

run = st.session_state.get("run")
if run is not None and st.session_state.get("just_ran"):
    st.subheader("Result", anchor=False)
    warns = [w for s in run.stages for w in s.warnings]
    for w in warns[:6]:
        st.warning(w, icon=":material/warning:")
    funnel = pd.DataFrame([{"stage": f"{i + 1}. {s.name}", "candidates": s.n_out} for i, s in enumerate(run.stages)])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Retrieved", run.stages[0].n_out)
    m2.metric("Scored", len(run.candidates))
    m3.metric("Rejected", len(run.rejections))
    m4.metric("High-confidence in top k", sum(1 for m in run.ranked()[: run.spec.top_k] if run.scorecards[m.uid].confidence == "high"))
    st.bar_chart(funnel, x="stage", y="candidates", horizontal=True, height=220, alt="Candidates remaining after each pipeline stage")
    top = run.ranked()[:5]
    cols = st.columns(len(top)) if top else []
    for col, m in zip(cols, top):
        sc = run.scorecards[m.uid]
        with col.container(border=True, height="stretch"):
            st.markdown(f"**#{sc.rank} {m.formula}**")
            st.caption(f"{m.source_id} · {m.spacegroup_symbol or '—'}")
            st.metric("Score", f"{sc.adjusted_score:.3f}", label_visibility="collapsed")
            st.caption(f"{sc.confidence} confidence · {run.feasibility[m.uid].label}")
    st.page_link("app_pages/analyze.py", label="Open full analysis", icon=":material/leaderboard:")
    st.caption("Run saved automatically (Projects).")
