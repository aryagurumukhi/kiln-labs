from __future__ import annotations

import pandas as pd
import streamlit as st

from kiln.ui.common import set_run, store

st.title("Projects", anchor=False)
st.caption("Saved screening runs, candidate collections and research projects (local SQLite).")
db = store()

with st.form("new_project", border=True):
    c1, c2 = st.columns([1, 2])
    name = c1.text_input("New project name")
    desc = c2.text_input("Description")
    if st.form_submit_button("Create project", icon=":material/create_new_folder:"):
        try:
            p = db.create_project(name, desc)
            st.session_state["project_id"] = p.id
            st.toast(f"Created {p.name}")
        except ValueError as error:
            st.error(str(error))

projects = db.projects()
options = [None] + [p.id for p in projects]
current = st.session_state.get("project_id")
active = st.selectbox("Active project (new runs are saved here)", options, index=options.index(current) if current in options else 0,
                      format_func=lambda pid: "All runs (no project)" if pid is None else next(p.name for p in projects if p.id == pid))
st.session_state["project_id"] = active

runs = db.runs(active)
st.subheader(f"Runs ({len(runs)})", anchor=False)
if not runs:
    st.info("No saved runs yet. Runs from Discover are saved automatically.", icon=":material/info:")
else:
    df = pd.DataFrame([{"id": r.id, "title": r.title, "application": r.application, "candidates": r.n_candidates, "created": r.created} for r in runs])
    ev = st.dataframe(df, hide_index=True, on_select="rerun", selection_mode="single-row", key="runs_table", alt="Saved screening runs")
    if ev and ev.selection.rows:
        rid = df.iloc[ev.selection.rows[0]]["id"]
        c = st.container(horizontal=True)
        if c.button("Load run", type="primary", icon=":material/upload:"):
            run = db.load_run(rid)
            if run is None:
                st.error("Run not found.")
            else:
                set_run(run)
                st.switch_page("app_pages/analyze.py")
        if c.button("Delete run", icon=":material/delete:"):
            db.delete_run(rid)
            st.rerun()

cols = db.collections(active)
st.subheader(f"Collections ({len(cols)})", anchor=False)
for col in cols:
    with st.container(border=True):
        st.markdown(f"**{col['name']}** · {len(col['uids'])} candidates · {col['created']}")
        st.caption(", ".join(col["uids"]))
