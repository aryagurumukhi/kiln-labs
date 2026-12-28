"""New study: one goal, one button."""

from __future__ import annotations

import streamlit as st

from kiln.study import run_study
from kiln.ui.common import set_run, store
from kiln.ui.physics import track_record

EXAMPLES = {
    "Water electrolysis": "Stable, earth-abundant catalysts for alkaline water electrolysis with low material cost.",
    "Cobalt-free battery": "Cobalt-free lithium-ion cathode materials with high specific energy and small volume change on cycling.",
    "Lead-free solar": "Non-toxic, lead-free photovoltaic absorbers made from earth-abundant elements.",
    "Solid electrolyte": "Stable lithium solid-state electrolytes with a wide electrochemical window, avoiding germanium.",
    "Waste heat": "Tellurium-free thermoelectric materials for mid-temperature waste heat recovery.",
}


def use_example() -> None:
    if st.session_state.get("study_example"):
        st.session_state["goal"] = EXAMPLES[st.session_state["study_example"]]


st.title("New study", anchor=False)
st.caption("Say what the material has to do. Kiln searches known materials, designs new ones and tests whether physics allows them.")

with st.container(border=True):
    st.pills("Start from an example", list(EXAMPLES), key="study_example", on_change=use_example)
    goal = st.text_area("What do you need the material to do?", key="goal", height=110, placeholder="Include the use, anything to avoid, and what matters most, such as cost or stability.")
    a, b = st.columns([2, 1], vertical_alignment="bottom")
    client = a.text_input("Client (optional)", key="client", placeholder="Printed on the report")
    n = b.select_slider("Designs to test fully", [3, 6, 10], value=6, key="study_tests", help="More designs take longer. Each full physics test takes roughly half a minute to two minutes.")
    go = st.button("Run study", type="primary", icon=":material/play_arrow:", key="run_study")

if go:
    if not (goal or "").strip():
        st.warning("Describe what the material has to do, or pick an example.", icon=":material/edit:")
        st.stop()
    with st.status("Starting…", expanded=True) as status:
        bar, line = st.progress(0.0), st.empty()
        shown = {"stage": ""}

        def progress(stage: str, frac: float, msg: str) -> None:
            if stage != shown["stage"]:   # each update re-collapses the box, so only send real changes
                shown["stage"] = stage
                status.update(label=stage, expanded=True)
            bar.progress(min(max(frac, 0.0), 1.0))
            line.caption(msg)

        try:
            run, report, warnings = run_study(goal, max_tests=n, progress=progress)
        except Exception as error:  # surface, never swallow
            status.update(label="The study stopped", state="error")
            st.error(str(error) or type(error).__name__, icon=":material/error:")
            with st.expander("Technical details"):
                st.exception(error)
            st.stop()
        status.update(label="Study complete", state="complete")
    set_run(run)
    title = f"{client.strip()}: {goal}" if (client or "").strip() else goal
    store().save_run(run, title=title[:90], project_id=st.session_state.get("project_id"))
    st.session_state["design_report"] = report
    st.session_state["report_client"] = (client or "").strip()
    st.session_state["study_warnings"] = [run.id, warnings + report.warnings]
    st.switch_page("app_pages/results.py")

with st.expander("How far can you trust the physics tests?", icon=":material/verified:"):
    track_record()
