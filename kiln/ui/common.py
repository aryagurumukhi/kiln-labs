"""Shared UI helpers for the Streamlit app (session state, caching, badges)."""

from __future__ import annotations

import streamlit as st

from kiln.core.material import Material
from kiln.core.provenance import EvidenceKind, PropertyValue, property_label
from kiln.data.store import Store
from kiln.screening.engine import ScreeningRun

EVIDENCE_COLOR = {
    EvidenceKind.DATABASE: "blue",
    EvidenceKind.CALCULATED: "green",
    EvidenceKind.PREDICTED: "violet",
    EvidenceKind.HEURISTIC: "orange",
    EvidenceKind.REFERENCE: "gray",
    EvidenceKind.EXPERIMENTAL: "primary",
}
CONFIDENCE_COLOR = {"high": "green", "medium": "orange", "low": "red"}


def init_state() -> None:
    defaults = {"run": None, "spec": None, "spec_warnings": [], "selected_uid": None, "material_cache": {}, "chat": [], "uploads": None, "project_id": None}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    if st.session_state["run"] is None and not st.session_state.get("_restore_attempted"):
        st.session_state["_restore_attempted"] = True
        runs = store().runs()
        if runs:
            run = store().load_run(runs[0].id)
            if run is not None:
                st.session_state["run"] = run
                remember(run.candidates)


@st.cache_resource
def store() -> Store:
    return Store()


def current_run() -> ScreeningRun | None:
    return st.session_state.get("run")


def set_run(run: ScreeningRun) -> None:
    st.session_state["run"] = run
    st.session_state["chat"] = []
    remember(run.candidates)


def update_run(run: ScreeningRun) -> None:
    """Replace the active run and its saved copy, keeping title and project."""
    row = next((r for r in store().runs() if r.id == run.id), None)
    store().save_run(run, title=row.title if row else "", project_id=row.project_id if row else st.session_state.get("project_id"))
    set_run(run)


def remember(materials: list[Material]) -> None:
    cache = st.session_state.setdefault("material_cache", {})
    for m in materials:
        cache[m.uid] = m


def lookup_material(uid: str) -> Material | None:
    run = current_run()
    if run is not None:
        m = run.material(uid)
        if m is not None:
            return m
    return st.session_state.get("material_cache", {}).get(uid)


def open_material(uid: str) -> None:
    st.session_state["selected_uid"] = uid
    st.query_params["uid"] = uid
    st.switch_page("app_pages/material.py")


def require_run() -> ScreeningRun:
    run = current_run()
    if run is None:
        st.info("Start a new study, or open a saved one.", icon=":material/info:", title="Nothing to show yet")
        c = st.container(horizontal=True)
        c.page_link("app_pages/study.py", label="New study", icon=":material/add_circle:")
        c.page_link("app_pages/projects.py", label="Saved studies", icon=":material/folder_open:")
        st.stop()
    return run


def evidence_badge(kind: EvidenceKind) -> str:
    return f":{EVIDENCE_COLOR[kind]}-badge[{kind.short}]"


def fmt_value(pv: PropertyValue | None, digits: int = 3) -> str:
    if pv is None:
        return "Not available"
    v = pv.value
    if isinstance(v, bool):
        s = "Yes" if v else "No"
    elif isinstance(v, float):
        s = f"{v:.{digits}g}"
    else:
        s = str(v)
    if pv.unit and pv.unit not in ("ordinal",) and not isinstance(v, (bool, str)):
        s += f" {pv.unit}"
    if pv.interval:
        s += f"  [{pv.interval[0]:.3g}, {pv.interval[1]:.3g}]"
    return s


def prop_line(m: Material, name: str) -> str:
    pv = m.prop(name)
    if pv is None:
        return f"**{property_label(name)}:** :gray[not available]"
    return f"**{property_label(name)}:** {fmt_value(pv)} {evidence_badge(pv.kind)}"


EVIDENCE_LEGEND = (
    ":blue-badge[DB] database-computed (DFT) · :green-badge[CALC] Kiln calculation, cited method · "
    ":violet-badge[ML] model prediction · :orange-badge[HEUR] heuristic · :gray-badge[REF] reference data · "
    ":primary-badge[EXP] experimental"
)
