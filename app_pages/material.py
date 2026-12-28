from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pymatgen.io.cif import CifWriter

from kiln.assistant.report import evidence_rows
from kiln.core.provenance import EvidenceKind
from kiln.data.providers import MaterialQuery, ProviderError, get_provider
from kiln.science.physics import calculated_properties
from kiln.science.structure import symmetry_summary, unique_sites, xrd_pattern
from kiln.screening.feasibility import assess
from kiln.ui.common import EVIDENCE_LEGEND, current_run, evidence_badge, fmt_value, lookup_material, remember
from kiln.ui.structure_viewer import build_scene, viewer_html

uid = st.query_params.get("uid") or st.session_state.get("selected_uid")

with st.container(horizontal=True, vertical_alignment="bottom"):
    ref = st.text_input("Open a material", uid or "", placeholder="mp:mp-19770, alex:agm…, or an MP id like mp-1143", label_visibility="collapsed")
    go_btn = st.button("Open", icon=":material/open_in_new:")
if go_btn and ref.strip():
    uid = ref.strip() if ":" in ref else f"mp:{ref.strip()}"
    st.query_params["uid"] = uid
    st.session_state["selected_uid"] = uid

if not uid:
    st.title("Material profile", anchor=False)
    st.info("Open a material from a screening run or the Materials search, or type an ID above.", icon=":material/info:")
    st.stop()

m = lookup_material(uid)
if m is None:
    source, _, sid = uid.partition(":")
    try:
        with st.spinner("Fetching record…"):
            m = get_provider(source).get(sid)
    except (ProviderError, KeyError) as error:
        st.error(f"Could not load {uid}: {error}", icon=":material/error:")
        st.stop()
    if m is None:
        st.error(f"No record found for {uid}.", icon=":material/error:")
        st.stop()
    from kiln.data.normalize import normalize

    m = normalize([m], dedupe=False)[0][0]
    remember([m])
m = calculated_properties(m)
run = current_run()
in_run = run is not None and run.material(m.uid) is not None

head = st.container(horizontal=True, vertical_alignment="bottom")
head.title(m.formula, anchor=False)
tags = [m.spacegroup_symbol, m.crystal_system, f"{len(m.experimental_refs)} ICSD matches" if m.experimental_refs else None]
head.caption(" · ".join(t for t in [m.source_id, *tags] if t))
if m.source == "kiln":
    head.badge("New · designed by Kiln · predicted", icon=":material/auto_awesome:", color="green")
    st.caption(str(m.value("design_origin") or ""))
if m.source_url:
    head.link_button("Source", m.source_url, icon=":material/open_in_new:", type="tertiary")
for issue in m.issues:
    if issue.severity == "error":
        st.error(issue.message, icon=":material/error:")

from kiln.core.provenance import property_label

stats = st.container(horizontal=True, gap="large")
if in_run:
    sc = run.scorecards[m.uid]
    stats.metric("Rank", f"{sc.rank} of {len(run.candidates)}", border=False)
    stats.metric("Score", f"{sc.adjusted_score:.2f}", border=False)
for name, unit in (("energy_above_hull", "eV/atom"), ("band_gap", "eV"), ("cost_per_kg", "USD/kg")):
    pv = m.prop(name)
    stats.metric(property_label(name), "—" if pv is None or pv.numeric is None else f"{pv.numeric:.3g} {unit}", border=False,
                 help=None if pv is None else f"{pv.kind.label} · {pv.provenance.source}")

tab = st.segmented_control("Section", ["Structure", "Physics", "Properties", "Feasibility", "Similar", "Literature", "Predict"], default="Structure", label_visibility="collapsed", key="mat_tab")

if tab == "Structure":
    s = m.structure
    if s is None:
        st.info("No crystal structure is available for this record, so structure-based analysis is unavailable.", icon=":material/info:")
    else:
        bar = st.container(horizontal=True, vertical_alignment="center")
        style = bar.segmented_control("Style", ["ball-stick", "spacefill", "stick"], default="ball-stick", label_visibility="collapsed")
        n = bar.segmented_control("Supercell", ["1×1×1", "2×2×1", "2×2×2"], default="1×1×1", label_visibility="collapsed") or "1×1×1"
        with bar.popover("View", icon=":material/tune:"):
            pal = st.segmented_control("Atom colours", ["Kiln greens", "Standard"], default="Kiln greens")
            show_bonds = st.toggle("Bonds", True)
            show_cell = st.toggle("Unit cell", True)
            images = st.toggle("Periodic images", True, help="Atoms on cell faces repeated on the opposite face (translucent).")
            labels = st.toggle("Labels", False)
            spin = st.toggle("Spin", False)
        sc_tuple = tuple(int(x) for x in n.split("×"))
        n_atoms = len(s) * sc_tuple[0] * sc_tuple[1] * sc_tuple[2]
        if n_atoms > 4000:
            st.warning(f"{n_atoms} atoms is too many to render interactively; choose a smaller supercell.", icon=":material/warning:")
        else:
            scene = build_scene(s, sc_tuple, show_bonds=show_bonds, show_cell=show_cell, boundary_images=images, palette="kiln" if pal == "Kiln greens" else "jmol")
            st.iframe(viewer_html(scene, style=style or "ball-stick", labels=labels, spin=spin, height=600), height=604)
            st.caption(" · ".join(sorted({a["elem"] for a in scene["atoms"]})) + "  —  drag to rotate, click an atom to inspect it")
        with st.expander("Crystallography and simulated XRD"):
            sym = symmetry_summary(s)
            st.dataframe(pd.DataFrame([{"a (Å)": sym["a"], "b (Å)": sym["b"], "c (Å)": sym["c"], "α": sym["alpha"], "β": sym["beta"], "γ": sym["gamma"], "V (Å³)": sym["volume"]}]).round(4), hide_index=True, alt="Lattice parameters")
            st.caption(f"Space group {sym['space_group']} (#{sym['number']}), point group {sym['point_group']}, {sym['crystal_system']}; {sym['nsites']} sites; ρ = {sym['density']:.3f} g/cm³.")
            sites = unique_sites(s)
            st.dataframe(pd.DataFrame([{
                "site": si.element, "Wyckoff": si.wyckoff, "mult.": si.multiplicity, "frac": ", ".join(f"{x:.4f}" for x in si.frac_coords),
                "CN": si.coordination, "neighbours": ", ".join(f"{e} {d:.3f}" for e, d in si.neighbors[:6]),
            } for si in sites]), hide_index=True, alt="Unique sites and coordination environments")
            pat = xrd_pattern(s)
            fig = go.Figure(go.Bar(x=pat.x, y=pat.y, width=0.25, marker_color="#2F7D55",
                                   hovertext=[", ".join(f"({''.join(str(i) for i in h['hkl'])})" for h in hk) for hk in pat.hkls], hovertemplate="2θ %{x:.2f}°<br>I %{y:.1f}<br>%{hovertext}<extra></extra>"))
            fig.update_layout(height=240, xaxis_title="2θ (°, Cu Kα)", yaxis_title="Intensity", margin={"l": 10, "r": 10, "t": 10, "b": 10})
            st.plotly_chart(fig, key="xrd", alt="Simulated XRD pattern")
            st.download_button("Download CIF", str(CifWriter(s, symprec=0.1)), f"{m.formula}_{m.source_id}.cif", icon=":material/download:")

elif tab == "Physics":
    from dataclasses import replace

    from kiln.ui.common import update_run
    from kiln.ui.physics import checklist, run_tests, verdict_badge

    if m.structure is None:
        st.info("No crystal structure is available, so the physics tests cannot run.", icon=":material/info:")
    else:
        verdict_badge(st, m)
        checklist(m)
        if st.button("Run physics tests" if not m.checks else "Run again", icon=":material/science:", disabled=len(m.structure) > 60, help="Up to 60 atoms per cell. Takes roughly half a minute to two minutes."):
            tested = run_tests(m)
            remember([tested])
            if in_run:
                update_run(replace(run, candidates=[tested if c.uid == m.uid else c for c in run.candidates]))
            st.rerun()

elif tab == "Properties":
    rows = evidence_rows(m)
    st.markdown(EVIDENCE_LEGEND)
    for kind in [EvidenceKind.EXPERIMENTAL, EvidenceKind.DATABASE, EvidenceKind.CALCULATED, EvidenceKind.PREDICTED, EvidenceKind.REFERENCE, EvidenceKind.HEURISTIC]:
        subset = [r for r in rows if r["kind"] == kind.value]
        if not subset:
            if kind == EvidenceKind.EXPERIMENTAL:
                st.caption("No experimental property measurements are integrated for this record. ICSD matches (if any) confirm the structure was reported, not its properties.")
            continue
        with st.container(border=True):
            st.markdown(f"###### {evidence_badge(kind)} {kind.label}")
            st.dataframe(pd.DataFrame(subset).drop(columns=["kind"]), hide_index=True, alt=f"{kind.label} properties",
                         column_config={"notes": st.column_config.TextColumn(width="large"), "method": st.column_config.TextColumn(width="medium")})
    if m.experimental_refs:
        st.caption("ICSD collection codes: " + ", ".join(m.experimental_refs))

elif tab == "Feasibility":
    fa = run.feasibility[m.uid] if in_run else assess(m)
    st.markdown(f"#### {fa.label}")
    st.caption("Thermodynamic stability is not synthesisability. Evidence is separated into what is known, what is indirect, and what remains open.")
    c1, c2, c3 = st.columns(3)
    for col, title, items, icon in ((c1, "Known evidence", fa.known, ":material/verified:"), (c2, "Indirect evidence", fa.indirect, ":material/insights:"), (c3, "Unresolved", fa.unresolved, ":material/help:")):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{icon} {title}**")
            for it in items or ["None."]:
                st.markdown(f"- {it}")
    if in_run and run.scorecards[m.uid].next_steps:
        st.markdown("###### Recommended next steps")
        for s_ in run.scorecards[m.uid].next_steps:
            st.markdown(f"1. {s_}")

elif tab == "Similar":
    from kiln.data.elements import economic_properties
    from kiln.ml.embeddings import similar_compositions

    def crit(formula: str) -> float:
        vals, _ = economic_properties(formula)
        return next(v.value for v in vals if v.name == "critical_fraction")

    q_crit = m.numeric("critical_fraction") or 0.0
    f1, f2, f3 = st.columns(3)
    mode = f1.segmented_control("Constraint", ["Any", "Less critical-element dependence", "More stable"], default="Any")
    delta = f2.number_input("Minimum reduction in critical fraction", 0.0, 1.0, 0.1, 0.05, disabled=mode != "Less critical-element dependence")
    max_h = f3.number_input("Max E_hull of analogue (eV/atom)", 0.0, 1.0, 0.1, 0.01)
    q_h = m.numeric("energy_above_hull")

    def keep(nb) -> bool:
        if nb.energy_above_hull is None or nb.energy_above_hull > max_h:
            return False
        if mode == "Less critical-element dependence":
            return crit(nb.formula) <= q_crit - delta
        if mode == "More stable" and q_h is not None:
            return nb.energy_above_hull < q_h
        return True

    nbs = similar_compositions(m.composition, k=20, exclude_formula=m.formula, filter_fn=keep)
    if not nbs:
        st.info("No analogues satisfy these constraints within the Materials Project composition space.", icon=":material/info:")
    else:
        df = pd.DataFrame([{"formula": n.formula, "mp id": n.material_id, "similarity": n.similarity, "E_hull (ground state)": n.energy_above_hull, "band gap": n.band_gap,
                            "ICSD polymorph": n.icsd, "critical frac.": crit(n.formula)} for n in nbs])
        ev = st.dataframe(df, hide_index=True, on_select="rerun", selection_mode="single-row", key="sim_table", alt="Similar compositions",
                          column_config={"similarity": st.column_config.ProgressColumn(min_value=0.8, max_value=1.0, format="%.3f")})
        st.caption(f"Cosine similarity of composition embeddings (Magpie descriptors → PCA-24) over 104,733 MP ground-state compositions. Query critical fraction: {q_crit:.2f}. Properties shown are for each composition's lowest-energy MP polymorph.")
        if ev and ev.selection.rows:
            mid = df.iloc[ev.selection.rows[0]]["mp id"]
            if st.button(f"Open mp:{mid}", icon=":material/open_in_new:"):
                st.query_params["uid"] = f"mp:{mid}"
                st.session_state["selected_uid"] = f"mp:{mid}"
                st.rerun()

elif tab == "Literature":
    from kiln.data.literature import search_literature

    terms = st.text_input("Topic terms (comma separated, optional)", ", ".join(run.spec.profile.literature_terms) if in_run else "")
    if st.button("Search literature", icon=":material/menu_book:"):
        with st.spinner("Searching…"):
            works, source, warns = search_literature(m.formula, tuple(t.strip() for t in terms.split(",") if t.strip()), 12)
        for w in warns:
            st.warning(w, icon=":material/warning:")
        st.caption(f"Source: {source}. Formula matched textually — results may concern other polymorphs or doped variants.")
        if not works:
            st.info("No records found.", icon=":material/info:")
        for w in works:
            with st.container(border=True):
                st.markdown(f"**{w.title}**")
                st.caption(f"{w.authors} · {w.venue or '—'} · {w.year or '—'} · cited {w.cited_by}×")
                if w.doi or w.url:
                    st.markdown(f"[{w.doi or w.url}]({w.doi or w.url})")
                if w.abstract:
                    with st.expander("Abstract"):
                        st.write(w.abstract)

elif tab == "Predict":
    st.caption("Run Kiln's models on this record. Predictions are stored next to (never over) database values.")
    from kiln.ml.composition_model import available_models, predict_compositions

    if available_models():
        preds = predict_compositions([m.composition])[0]
        st.markdown("###### Composition models (Kiln, trained on MP ground states; 90% conformal intervals)")
        st.dataframe(pd.DataFrame([{"target": p.name, "prediction": p.value, "unit": p.unit, "90% interval": f"{p.interval[0]:.3g} – {p.interval[1]:.3g}" if p.interval else "—",
                                    "database value": fmt_value(m.prop(p.name)) if m.prop(p.name) and m.prop(p.name).kind == EvidenceKind.DATABASE else "—"} for p in preds]),
                     hide_index=True, alt="Composition model predictions")
    else:
        st.warning("Composition models are not trained. Run `python -m kiln.ml.composition_model`.", icon=":material/warning:")
    if m.structure is not None:
        c1, c2 = st.columns(2)
        if c1.button("Predict formation energy (M3GNet)", icon=":material/hub:"):
            from kiln.ml import structure_model as sm

            try:
                with st.spinner("Running M3GNet…"):
                    e, _ = sm.predict_eform([m.structure])
                pv = sm.eform_property(float(e[0]), sm.load_card())
                st.metric("M3GNet E_f", f"{pv.value:.3f} eV/atom", help=pv.provenance.notes)
                if pv.interval:
                    st.caption(f"90% empirical interval {pv.interval[0]:.3f} – {pv.interval[1]:.3f} eV/atom. {pv.provenance.notes}")
                db = m.prop("formation_energy_per_atom")
                if db is not None and db.kind == EvidenceKind.DATABASE:
                    st.caption(f"Database value: {db.numeric:.3f} eV/atom ({db.provenance.source}).")
            except sm.ModelUnavailable as error:
                st.error(str(error), icon=":material/error:")
        if c2.button("Relax structure (CHGNet universal potential)", icon=":material/compress:", disabled=len(m.structure) > 120):
            from kiln.ml import structure_model as sm

            try:
                with st.spinner("Relaxing…"):
                    d = sm.relax(m.structure)
                st.metric("Relaxation energy", f"{d['relaxation_energy']:.4f} eV/atom")
                st.caption(f"Volume change {d['volume_change']:+.2%} · {d['steps']} steps · {'converged' if d['converged'] else 'not converged'} · {d['seconds']:.1f}s. Small values mean the input is already near a local minimum of the potential.")
            except sm.ModelUnavailable as error:
                st.error(str(error), icon=":material/error:")
