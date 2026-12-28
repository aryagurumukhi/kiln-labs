"""Results: new materials, their physics checks and the client report."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import replace

import streamlit as st
from pymatgen.io.cif import CifWriter

from kiln.assistant.client_report import client_report
from kiln.science.validation import NOT_COVERED, verdict
from kiln.ui.common import open_material, require_run, update_run
from kiln.ui.physics import checklist, run_tests, track_record, verdict_badge
from kiln.ui.structure_viewer import build_scene, viewer_html

run = require_run()
new = [m for m in run.ranked() if m.source == "kiln"]
new.sort(key=lambda m: ["passed", "review", "incomplete", "failed"].index(verdict(m.checks)))
known = [m for m in run.ranked() if m.source != "kiln"]
best_known = sorted({m.formula: m for m in reversed(known)}.values(), key=lambda m: run.scorecards[m.uid].rank)   # best structure per formula
untested = [r for r in run.rejections if r.uid.startswith("kiln:") and r.reason.startswith("Not tested")]
lost = [r for r in run.rejections if r.uid.startswith("kiln:") and r not in untested]


def cif_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for m in new:
            z.writestr(f"{m.formula}_{m.source_id}.cif", str(CifWriter(m.structure)))
    return buf.getvalue()


st.title("Results", anchor=False)
st.markdown(run.spec.objective or run.spec.profile.name)
saved = st.session_state.get("study_warnings")
notes = [w for s in run.stages for w in s.warnings] + (saved[1] if saved and saved[0] == run.id else [])
for w in dict.fromkeys(notes):
    st.warning(w, icon=":material/warning:")
if run.spec.unmapped:
    names = list(dict.fromkeys(u.split(":")[0] for u in run.spec.unmapped))
    st.info("Not judged, because no data covers it: " + "; ".join(names) + ". Details are under How Kiln read the goal.", icon=":material/info:")

facts = st.container(horizontal=True, gap="large")
facts.metric("Known materials compared", len(known), border=False)
facts.metric("New designs kept", len(new), border=False)
facts.metric("Pass every test", sum(verdict(m.checks) == "passed" for m in new), border=False)
facts.metric("Designs ruled out", len(lost), border=False)
if untested:
    facts.metric("Not tested yet", len(untested), border=False, help="Met the goal but were less stable than the designs that got the full physics tests. Raise Designs to test fully to include them.")

bar = st.container(horizontal=True, vertical_alignment="bottom")
st.session_state.setdefault("report_client", "")
client = bar.text_input("Report prepared for", key="report_client", placeholder="Client name (optional)", width=260)
slug = re.sub(r"[^A-Za-z0-9]+", "-", client).strip("-").lower() or "study"
bar.download_button("Client report", client_report(run, client), f"kiln-{slug}-{run.id}.html", "text/html", type="primary", icon=":material/description:", key="dl_report", on_click="ignore",
                    help="One file that opens in any browser. Print it to save a PDF.")
if new:
    bar.download_button("Structures (CIF)", cif_zip(), f"kiln-{slug}-{run.id}-cif.zip", "application/zip", icon=":material/download:", key="dl_cif", on_click="ignore")

if new:
    st.subheader("New materials", anchor=False)
    by_uid = {m.uid: m for m in new}
    if st.session_state.get("result_pick") not in by_uid:
        st.session_state["result_pick"] = new[0].uid
    mark = {"passed": ":material/verified:", "review": ":material/person_search:", "failed": ":material/cancel:", "incomplete": ":material/pending:"}
    uid = st.segmented_control("Material", list(by_uid), key="result_pick", required=True, label_visibility="collapsed", format_func=lambda u: f"{mark[verdict(by_uid[u].checks)]} {by_uid[u].formula}")
    m = by_uid[uid]
    left, right = st.columns(2, gap="large")
    with left:
        head = st.container(horizontal=True, vertical_alignment="center")
        head.subheader(m.formula, anchor=False)
        verdict_badge(head, m)
        if m.value("known_formula"):
            head.badge("Known formula, new structure", icon=":material/history:", color="gray")
        scene = build_scene(m.structure, supercell=(2, 2, 1) if len(m.structure) <= 16 else (1, 1, 1), palette="kiln")
        st.iframe(viewer_html(scene, style="ball-stick", labels=False, height=420, spin=True), height=424)
        st.caption(str(m.value("design_origin") or ""))
        if st.button("Full profile", icon=":material/deployed_code:", key="open_profile"):
            open_material(m.uid)
    with right:
        checklist(m)
        if verdict(m.checks) == "incomplete" and st.button("Run physics tests", type="primary", icon=":material/science:", key="test_now"):
            tested = run_tests(m)
            update_run(replace(run, candidates=[tested if c.uid == m.uid else c for c in run.candidates]))
            st.rerun()
    st.info("Every new material here is a prediction. Confirm with DFT, then in the lab, before anyone relies on it. Not covered: " + "; ".join(x[0].lower() + x[1:] for x in NOT_COVERED) + ".", icon=":material/science:")
elif lost or untested:
    st.info("Every design broke a rule, missed the goal or already exists. The best known materials are below. Loosening the goal or testing more designs may help.", title="No new material survived the tests", icon=":material/block:")
else:
    st.info("This run only compared known materials. Start a new study to design new ones.", icon=":material/auto_awesome:")

st.subheader("Best known alternatives", anchor=False)
st.dataframe([{"rank": run.scorecards[m.uid].rank, "material": m.formula, "score": run.scorecards[m.uid].adjusted_score, "made before": bool(m.experimental_refs), "source": m.source_url or m.source_id} for m in best_known[:8]],
             hide_index=True, alt="Best known materials for this goal",
             column_config={"rank": st.column_config.NumberColumn("Rank", width="small"), "material": st.column_config.TextColumn("Material"), "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f"),
                            "made before": st.column_config.CheckboxColumn("Made before", help="Has an ICSD entry"), "source": st.column_config.LinkColumn("Source", display_text=r"([^/]+)$")})
if lost:
    with st.expander(f"Why {len(lost)} designs were ruled out", icon=":material/block:"):
        st.dataframe([{"material": r.formula, "stage": r.stage, "reason": r.reason} for r in lost], hide_index=True, alt="Rejected designs", column_config={"reason": st.column_config.TextColumn(width="large")})
if untested:
    with st.expander(f"{len(untested)} designs not tested yet", icon=":material/pending:"):
        st.markdown(", ".join(r.formula for r in untested))
with st.expander("How Kiln read the goal", icon=":material/psychology:"):
    for line in run.spec.interpretation or ["Configured by hand."]:
        st.markdown(f"- {line}")
    if run.spec.unmapped:
        st.markdown("**Not judged**")
        for line in run.spec.unmapped:
            st.markdown(f"- {line}")
with st.expander("How far can you trust the physics tests?", icon=":material/verified:"):
    track_record()
