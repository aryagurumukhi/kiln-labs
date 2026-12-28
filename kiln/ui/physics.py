"""Physics-check widgets shared by the Results, Design and profile pages."""

from __future__ import annotations

import streamlit as st

from kiln.core.material import Material
from kiln.science.validation import QUESTIONS, TITLES, VERDICTS, load_benchmark, verdict

ICON = {"pass": ":green[:material/check_circle:]", "warn": ":orange[:material/error:]", "fail": ":red[:material/cancel:]", "not_run": ":gray[:material/radio_button_unchecked:]"}
BADGE = {"passed": (":material/verified:", "green"), "review": (":material/person_search:", "orange"), "failed": (":material/cancel:", "red"), "incomplete": (":material/pending:", "gray")}


def verdict_badge(container, m: Material) -> None:
    v = verdict(m.checks)
    icon, color = BADGE[v]
    container.badge(VERDICTS[v], icon=icon, color=color)


def checklist(m: Material) -> None:
    if not m.checks:
        st.caption("This material has not been through the physics tests yet.")
        return
    for c in m.checks:
        st.markdown(f"{ICON[c['status']]} **{TITLES[c['id']]}**  \n:gray[{QUESTIONS[c['id']]}] {c['result']}")


def run_tests(m: Material) -> Material:
    """Run the full gate with visible progress; errors are shown, not hidden."""
    from kiln.science.validation import validate_material

    with st.status(f"Testing {m.formula}…", expanded=True) as status:
        line = st.empty()
        try:
            tested = validate_material(m, progress=lambda msg: line.caption(msg.capitalize()))
        except Exception as error:
            status.update(label="Testing failed", state="error")
            st.exception(error)
            st.stop()
        status.update(label=VERDICTS[verdict(tested.checks)], state="complete", expanded=False)
    return tested


def track_record() -> None:
    b = load_benchmark()
    if b is None:
        st.caption("The tests have not been benchmarked on this machine. Run `scripts/benchmark/physics_gate.py`.")
        return
    c = st.container(horizontal=True, gap="large")
    c.metric("Real materials not rejected", f"{b['real_not_rejected']} of {b['real']}", border=False, help="Compounds known to exist, tested as if Kiln had invented them.")
    c.metric("Passed with no flags", f"{b['real_passed']} of {b['real']}", border=False)
    c.metric("Known-unstable structures caught", f"{b['broken'] - b['broken_passed']} of {b['broken']}", border=False, help=f"{b['broken_rejected']} rejected outright, the rest sent to expert review.")
    rows = [{"material": r["name"], "truth": "exists" if r["kind"] == "real" else "unstable", "Kiln says": VERDICTS[r["verdict"]],
             "why": "; ".join(x["result"] for x in r["checks"] if x["status"] in ("fail", "warn", "not_run"))} for r in b["rows"]]
    st.dataframe(rows, hide_index=True, height=260, alt="Benchmark of the physics tests", column_config={"why": st.column_config.TextColumn(width="large")})
    st.caption(f"Measured {b['date']} on this software. A few of these compounds were also used to choose numerical step sizes, so treat the scores as slightly optimistic.")
