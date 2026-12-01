from __future__ import annotations

import streamlit as st

from kiln.materials import MaterialRecord
from kiln.visualization import build_structure_figure


def _format_property(value: float | int | bool | None, unit: str = "") -> str:
    if value is None:
        return "Not available"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return f"{value:.3f} {unit}".strip()


st.header("Material details", icon=":material/description:")
st.caption(
    "Database properties and crystallographic data for the selected candidate."
)

records: list[MaterialRecord] = st.session_state.get("material_records", [])
if not records:
    st.info("Run a discovery search before opening a material record.")
    st.page_link(
        "app_pages/discovery.py",
        label="Go to discovery",
        icon=":material/search:",
    )
    st.stop()

material_ids = [record.material_id for record in records]
default_material_id = st.session_state.get(
    "selected_material_id", material_ids[0]
)
if default_material_id not in material_ids:
    default_material_id = material_ids[0]
selected_material_id = st.selectbox(
    "Select a database record",
    material_ids,
    index=material_ids.index(default_material_id),
    format_func=lambda material_id: next(
        record.formula for record in records if record.material_id == material_id
    )
    + f" · {material_id}",
    key="detail_material_selection",
)
record = next(
    item for item in records if item.material_id == selected_material_id
)

st.subheader(f"{record.formula} · {record.material_id}")
st.caption(
    f"Application context: {st.session_state.get('search_application', 'Not specified')}. "
    "This context does not establish application performance."
)

property_columns = st.columns(4)
property_columns[0].metric(
    "Band gap",
    _format_property(record.band_gap, "eV"),
)
property_columns[1].metric(
    "Formation energy",
    _format_property(record.formation_energy_per_atom, "eV/atom"),
)
property_columns[2].metric(
    "Energy above hull",
    _format_property(record.energy_above_hull, "eV/atom"),
)
property_columns[3].metric(
    "Density",
    _format_property(record.density, "g/cm³"),
)

info_columns = st.columns(4)
info_columns[0].metric("MP classifies as stable", _format_property(record.is_stable))
info_columns[1].metric("MP classifies as metallic", _format_property(record.is_metal))
info_columns[2].metric("Unit-cell sites", _format_property(record.nsites))
info_columns[3].metric("Unit-cell volume", _format_property(record.volume, "Å³"))

if record.crystal_system or record.spacegroup:
    st.write(
        f"**Crystal system:** {record.crystal_system or 'Not available'} · "
        f"**Space group:** {record.spacegroup or 'Not available'}"
    )

if record.explanations:
    st.subheader("Why it ranked here")
    for explanation in record.explanations:
        st.write(f"- {explanation}")

st.caption(
    "Band gap, energies, density, and electronic classifications are computed "
    "Materials Project data. They are not experimental conductivity or "
    "application-performance measurements."
)

st.subheader("Crystal structure")
if record.structure is None:
    st.info("Materials Project did not return a structure for this record.")
else:
    structure = record.structure
    figure = build_structure_figure(structure)
    st.plotly_chart(
        figure,
        key=f"structure_{record.material_id}",
        alt=f"Interactive crystal structure for {record.formula}",
    )
    lattice = structure.lattice
    st.write(
        "Lattice parameters: "
        f"a = {lattice.a:.3f} Å, b = {lattice.b:.3f} Å, "
        f"c = {lattice.c:.3f} Å; "
        f"α = {lattice.alpha:.2f}°, β = {lattice.beta:.2f}°, "
        f"γ = {lattice.gamma:.2f}°."
    )
    st.caption(
        "Atomic positions and unit-cell boundaries come from the returned "
        "Materials Project structure. Bonds are not inferred."
    )

st.page_link(
    "app_pages/discovery.py",
    label="Back to discovery",
    icon=":material/search:",
)
