"""Design: invent new materials from the best known ones and test them in silico."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from pymatgen.io.cif import CifWriter

from kiln.design import design_into_run
from kiln.design.generate import DEFAULT_SUBSTITUENTS
from kiln.ui.common import open_material, require_run, set_run, store
from kiln.science.validation import VERDICTS, verdict
from kiln.ui.physics import checklist, verdict_badge
from kiln.ui.structure_viewer import build_scene, viewer_html

run = require_run()

st.title("Design", anchor=False)
st.caption("Kiln builds new crystal structures from the best known candidates, relaxes each one, and runs the physics tests on the most stable. "
           "Everything here is hypothetical until it is made in the lab.")

banned = set(run.spec.exclude_elements or ())
pool = [e for e in DEFAULT_SUBSTITUENTS if e not in banned]
bar = st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
with bar.popover("Elements", icon=":material/tune:"):
    chosen = st.pills("Elements Kiln may introduce", pool, selection_mode="multi", default=pool)
    n_parents = st.slider("Parent structures", 2, 10, 7)
    n_max = st.slider("Proposals", 6, 40, 26)
    n_tests = st.slider("Full physics tests", 1, 15, 6, help="Roughly half a minute to two minutes each.")
go = bar.button("Design new materials", type="primary", icon=":material/auto_awesome:")

if go:
    if not chosen:
        st.warning("Pick at least one element to introduce.", icon=":material/edit:")
        st.stop()
    with st.status("Designing…", expanded=True) as status:
        prog = st.progress(0.0)
        line = st.empty()

        def progress(stage: str, frac: float, msg: str) -> None:
            prog.progress(min(max(frac, 0.0), 1.0), text=msg)

        try:
            new_run, report = design_into_run(run, tuple(chosen), n_parents=n_parents, max_total=n_max, max_tests=n_tests, progress=progress)
        except Exception as error:  # surface, never swallow
            status.update(label="Design failed", state="error")
            st.exception(error)
            st.stop()
        status.update(label=f"{len(report.designed_uids)} new materials survived the physics tests", state="complete", expanded=False)
    set_run(new_run)
    store().save_run(new_run, title=f"{(run.spec.objective or run.spec.profile.name)[:70]} + designed", project_id=st.session_state.get("project_id"))
    st.session_state["design_report"] = report
    st.rerun()

designed = [m for m in run.candidates if m.source == "kiln"]
report = st.session_state.get("design_report")
if not designed:
    st.info("Kiln will start from this run's top structures and swap in earth-abundant elements the brief allows.", icon=":material/science:")
    st.stop()

if report is not None:
    stats = st.container(horizontal=True, gap="large")
    stats.metric("Structures proposed", report.proposed, border=False)
    stats.metric("Already known", len(report.rediscovered), border=False, help="Proposals that matched a known structure: a check that the generator lands on real chemistry.")
    stats.metric("New, tested", report.tested, border=False, help="Relaxed with CHGNet, energies from M3GNet, stability against MP competing phases.")
    stats.metric("Survived physics tests", len(report.designed_uids), border=False, help="Met the brief, then had no failed or missing physics check.")


def ehull(m) -> float:
    pv = m.prop("energy_above_hull")
    return pv.numeric if pv is not None and pv.numeric is not None else 9.0


designed.sort(key=ehull)
rows = []
for m in designed:
    pv = m.prop("energy_above_hull")
    origin = str(m.value("design_origin") or "")
    rows.append({
        "formula": m.formula,
        "structure": m.spacegroup_symbol,
        "from": origin.split(" by ")[0].replace("Designed from ", "").split(" (")[0],
        "swap": origin.split(" by ")[1].split(";")[0] if " by " in origin else "",
        "predicted E_hull": pv.numeric if pv else None,
        "physics": VERDICTS[verdict(m.checks)],
        "overall rank": run.scorecards[m.uid].rank,
    })
pick = st.session_state.get("design_pick", 0)

left, right = st.columns([1.45, 1], gap="large")
with right:
    st.markdown("###### New materials")
    ev = st.dataframe(pd.DataFrame(rows), hide_index=True, on_select="rerun", selection_mode="single-row", key="design_table",
                      column_config={"predicted E_hull": st.column_config.NumberColumn("Predicted E_hull", format="%.3f eV/atom",
                                                                                    help="Distance from the convex hull, M3GNet on the candidate and on MP competing phases. 0 = predicted stable."),
                                     "overall rank": st.column_config.NumberColumn("Rank", help="Rank among every candidate in the run. New materials have no literature precedent or Pourbaix data yet, which counts as missing.")})
    sel = ev.selection.rows if ev and ev.selection else []
    if sel:
        pick = sel[0]
    pick = min(pick, len(designed) - 1)
m = designed[pick]
pv = m.prop("energy_above_hull")
with left:
    head = st.container(horizontal=True, vertical_alignment="center")
    head.subheader(m.formula, anchor=False)
    verdict_badge(head, m)
    st.caption(str(m.value("design_origin") or ""))
    scene = build_scene(m.structure, supercell=(2, 2, 1) if len(m.structure) <= 16 else (1, 1, 1), palette="kiln")
    st.iframe(viewer_html(scene, style="ball-stick", labels=False, height=470, spin=True), height=474)
with right:
    st.markdown("###### Prediction")
    facts = st.container(horizontal=True, gap="large")
    facts.metric("E_hull", "—" if pv is None else f"{pv.numeric:.3f}", border=False, help=None if pv is None else pv.provenance.notes)
    vc = m.prop("relaxation_volume_change")
    facts.metric("Relaxed volume", "—" if vc is None else ("0.0%" if abs(vc.numeric) < 5e-4 else f"{vc.numeric:+.1%}"), border=False, help="Volume change during CHGNet relaxation from the substituted parent.")
    bg = m.prop("band_gap")
    facts.metric("Band gap", "—" if bg is None or bg.numeric is None else f"{bg.numeric:.2f} eV", border=False, help=None if bg is None else f"{bg.kind.label} · {bg.provenance.source}")
    if pv is not None and pv.interval:
        st.caption(f"90% interval {pv.interval[0]:.3f} – {pv.interval[1]:.3f} eV/atom. Confirm with DFT before synthesis.")
    act = st.container(horizontal=True)
    if act.button("Open profile", icon=":material/deployed_code:"):
        open_material(m.uid)
    act.download_button("CIF", str(CifWriter(m.structure)), file_name=f"{m.formula}_{m.source_id}.cif", icon=":material/download:")

with st.expander("Physics checks", icon=":material/verified:", expanded=True):
    checklist(m)

if report is not None and report.rediscovered:
    with st.expander(f"{len(report.rediscovered)} proposals already exist"):
        st.caption("These matched a known structure, so they stay in the known set.")
        st.dataframe(pd.DataFrame(report.rediscovered, columns=["formula", "database ID"]), hide_index=True)
