from __future__ import annotations

import pandas as pd
import streamlit as st

from kiln.materials import (
    MaterialRecord,
    MaterialSearchError,
    SearchCriteria,
    SearchValidationError,
    parse_element_symbols,
    rank_materials,
    search_materials,
)
from kiln.research import APPLICATIONS, interpret_research_request


@st.cache_data(ttl="15m", show_spinner=False)
def cached_material_search(api_key: str, criteria: SearchCriteria) -> list[MaterialRecord]:
    return rank_materials(search_materials(criteria, api_key), criteria)


st.header("Materials discovery", icon=":material/search:")
st.caption("Materials intelligence for the energy transition")
st.markdown(
    "Explore **real Materials Project records**, apply transparent screening "
    "criteria, and inspect returned crystal structures."
)

with st.sidebar:
    st.subheader("Discovery workspace")
    st.caption("Search criteria are sent to the Materials Project only when submitted.")

research_request = st.text_area(
    "Describe the research goal",
    value="Find stable, earth-abundant catalysts for electrochemical hydrogen production.",
    height=100,
    help=(
        "Request interpretation is rule-based. It does not call an LLM or predict "
        "experimental performance."
    ),
)
interpretation = interpret_research_request(research_request)

if interpretation.detected_application:
    st.caption(f"Request interpretation: {interpretation.detected_application}")
if interpretation.notes:
    with st.expander("How the request was interpreted"):
        for note in interpretation.notes:
            st.write(f"- {note}")

with st.form("materials_discovery", border=True):
    app_options = ["Auto-detect from request", *APPLICATIONS]
    application_choice = st.selectbox("Intended application", app_options)
    element_input = st.text_input(
        "Required elements (comma separated)",
        value="Ni, Fe, O",
        help="Materials Project returns records containing all listed elements.",
    )
    formula_input = st.text_input(
        "Formula or composition (optional)",
        placeholder="For example, LiFePO4",
    )

    filter_col, electronic_col = st.columns(2)
    with filter_col:
        max_hull = st.slider(
            "Maximum energy above hull (eV/atom)",
            min_value=0.0,
            max_value=1.0,
            value=0.10,
            step=0.01,
            help="A thermodynamic stability screen; it is not evidence of operating stability.",
        )
        band_gap_filter = st.checkbox("Filter by band gap")
        if band_gap_filter:
            band_gap_range = st.slider(
                "Band gap range (eV)",
                min_value=0.0,
                max_value=6.0,
                value=(0.0, 3.0),
                step=0.1,
            )
        else:
            band_gap_range = None
    with electronic_col:
        electronic_character = st.selectbox(
            "Electronic character",
            ["Any", "Metal-like (MP classification)", "Non-metallic"],
            help=(
                "Metallicity is a qualitative electronic classification, not a "
                "conductivity measurement."
            ),
        )
        result_limit = st.selectbox("Maximum candidates", [25, 50, 100], index=1)

    use_interpreted_constraints = st.checkbox(
        "Apply recognized request constraints",
        value=True,
        help="Recognized constraints are shown above and remain visible in the results.",
    )
    submitted = st.form_submit_button(
        "Search Materials Project",
        type="primary",
        icon=":material/search:",
    )

if submitted:
    try:
        requested_elements = parse_element_symbols(element_input)
        if not requested_elements and not formula_input.strip():
            raise SearchValidationError("Enter at least one element or a formula.")

        chosen_application = (
            interpretation.detected_application or "General materials discovery"
            if application_choice == "Auto-detect from request"
            else application_choice
        )
        effective_max_hull = max_hull
        min_band_gap = band_gap_range[0] if band_gap_range else None
        max_band_gap = band_gap_range[1] if band_gap_range else None
        require_metal: bool | None = {
            "Metal-like (MP classification)": True,
            "Non-metallic": False,
        }.get(electronic_character)

        if use_interpreted_constraints:
            if interpretation.max_energy_above_hull is not None:
                effective_max_hull = min(
                    effective_max_hull, interpretation.max_energy_above_hull
                )
            if interpretation.min_band_gap is not None:
                min_band_gap = max(min_band_gap or 0.0, interpretation.min_band_gap)
            if interpretation.max_band_gap is not None:
                max_band_gap = min(
                    max_band_gap if max_band_gap is not None else 6.0,
                    interpretation.max_band_gap,
                )
            if interpretation.require_metal is not None:
                require_metal = interpretation.require_metal

        if min_band_gap is not None and max_band_gap is not None:
            if min_band_gap > max_band_gap:
                raise SearchValidationError(
                    "The interpreted and selected band-gap constraints do not overlap."
                )

        if "MP_API_KEY" not in st.secrets or not st.secrets["MP_API_KEY"]:
            st.error(
                "Materials Project access is not configured. Add MP_API_KEY to "
                "Streamlit secrets, then try again."
            )
            st.stop()

        criteria = SearchCriteria(
            elements=requested_elements,
            formula=formula_input.strip() or None,
            max_energy_above_hull=effective_max_hull,
            min_band_gap=min_band_gap,
            max_band_gap=max_band_gap,
            require_metal=require_metal,
            limit=result_limit,
            application=chosen_application,
            research_request=research_request,
        )
        with st.spinner("Querying Materials Project records..."):
            records = cached_material_search(st.secrets["MP_API_KEY"], criteria)
        st.session_state["material_records"] = records
        st.session_state["search_application"] = chosen_application
        st.session_state.pop("material_search_error", None)
    except (SearchValidationError, MaterialSearchError) as error:
        st.session_state["material_search_error"] = str(error)
        st.session_state.pop("material_records", None)
    except KeyError:
        st.error(
            "Materials Project access is not configured. Add MP_API_KEY to "
            "Streamlit secrets, then try again."
        )

if error_message := st.session_state.get("material_search_error"):
    st.error(error_message, title="Materials Project search failed")

records: list[MaterialRecord] = st.session_state.get("material_records", [])

if records:
    st.subheader("Candidate materials", divider="gray")
    st.caption(
        "Records and properties below come from Materials Project. Energies, band "
        "gaps, and metallic classifications are computed database properties; "
        "they are not experimental performance results."
    )

    table_rows = [
        {
            "Rank": rank,
            "Formula": record.formula,
            "Material ID": record.material_id,
            "Heuristic fit": f"{record.score:.0%}",
            "Band gap (eV)": record.band_gap,
            "Formation energy (eV/atom)": record.formation_energy_per_atom,
            "Energy above hull (eV/atom)": record.energy_above_hull,
            "Density (g/cm³)": record.density,
            "MP metallic": record.is_metal,
            "Structure": record.structure is not None,
        }
        for rank, record in enumerate(records, start=1)
    ]
    results_frame = pd.DataFrame(table_rows)
    st.dataframe(
        results_frame,
        hide_index=True,
        alt="Materials Project candidates ranked by a transparent property-fit heuristic",
    )

    metric_columns = st.columns(3)
    metric_columns[0].metric("Records returned", len(records))
    metric_columns[1].metric(
        "Stable in MP data",
        sum(record.is_stable is True for record in records),
    )
    valid_gaps = [record.band_gap for record in records if record.band_gap is not None]
    metric_columns[2].metric(
        "Mean computed band gap",
        f"{sum(valid_gaps) / len(valid_gaps):.2f} eV" if valid_gaps else "Not available",
    )

    chart_frame = results_frame.dropna(
        subset=["Energy above hull (eV/atom)", "Band gap (eV)"]
    )
    if not chart_frame.empty:
        st.subheader("Stability and electronic properties")
        st.scatter_chart(
            chart_frame,
            x="Energy above hull (eV/atom)",
            y="Band gap (eV)",
            color="MP metallic",
            alt="Computed band gap compared with energy above hull for candidate materials",
        )

    st.download_button(
        "Download results as CSV",
        results_frame.to_csv(index=False),
        file_name="kiln_materials.csv",
        mime="text/csv",
    )

    st.subheader("Evidence summary")
    st.caption("Rule-based summary of database properties; not an LLM prediction.")
    top_record = records[0]
    st.write(
        f"**{top_record.formula} ({top_record.material_id})** is the highest-ranked "
        f"record for the selected screening criteria in {st.session_state.get('search_application', 'this search')}. "
        "The heuristic compares composition and available computed properties; "
        "it does not estimate catalytic activity, selectivity, durability, or "
        "experimental success."
    )
    for reason in top_record.explanations:
        st.write(f"- {reason}")

    st.subheader("Open a candidate record")
    st.selectbox(
        "Candidate for details",
        [record.material_id for record in records],
        format_func=lambda material_id: next(
            record.formula
            for record in records
            if record.material_id == material_id
        )
        + f" · {material_id}",
        key="selected_material_id",
    )
    st.page_link(
        "app_pages/material_detail.py",
        label="Open material details",
        icon=":material/description:",
    )

elif "material_records" in st.session_state:
    st.info("No records matched these constraints. Try broadening the filters.")
else:
    st.info(
        "Set your composition and screening constraints, then search to retrieve "
        "real Materials Project records."
    )

st.divider()
st.caption(
    "Kiln Labs · Materials Project properties are computational database records, "
    "not experimental validation or application-performance guarantees."
)
