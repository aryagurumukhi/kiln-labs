import streamlit as st

from kiln.ui.common import init_state

st.set_page_config(page_title="Kiln Labs · Materials intelligence", page_icon=":material/science:", layout="wide")
init_state()

pages = {
    "Studies": [
        st.Page("app_pages/study.py", title="New study", icon=":material/add_circle:", url_path="study", default=True),
        st.Page("app_pages/results.py", title="Results", icon=":material/verified:", url_path="results"),
        st.Page("app_pages/projects.py", title="Saved studies", icon=":material/folder_open:", url_path="projects"),
    ],
    "Advanced": [
        st.Page("app_pages/discover.py", title="Custom screen", icon=":material/travel_explore:", url_path="discover"),
        st.Page("app_pages/analyze.py", title="Analyze", icon=":material/leaderboard:", url_path="analyze"),
        st.Page("app_pages/design.py", title="Design", icon=":material/auto_awesome:", url_path="design"),
        st.Page("app_pages/assistant.py", title="Research assistant", icon=":material/forum:", url_path="assistant"),
        st.Page("app_pages/materials.py", title="Materials", icon=":material/database:", url_path="materials"),
        st.Page("app_pages/material.py", title="Material profile", icon=":material/deployed_code:", url_path="material"),
        st.Page("app_pages/intelligence.py", title="Intelligence", icon=":material/hub:", url_path="intelligence"),
    ],
}
nav = st.navigation(pages, position="sidebar")

st.logo("assets/kiln-wordmark.png", size="large")

with st.sidebar:
    st.caption("New materials, designed and physics-tested.")
    run = st.session_state.get("run")
    if run is not None:
        with st.container(border=True):
            st.caption("Open study")
            st.markdown(f"**{run.spec.profile.name}**")
            st.caption(f"{len(run.candidates)} candidates · `{run.id}`")

nav.run()
