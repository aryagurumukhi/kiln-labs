from __future__ import annotations

import pandas as pd
import streamlit as st

from kiln.data.normalize import normalize
from kiln.data.providers import PROVIDER_KEYS, MaterialQuery, ProviderError, QueryValidationError, get_provider
from kiln.screening.engine import element_symbols
from kiln.ui.common import open_material, remember

st.title("Materials", anchor=False)
st.caption("Search open materials databases through one normalised interface. Records keep their source, method and a link back to the original entry.")


@st.cache_data(ttl="1h", show_spinner=False, max_entries=64)
def search(provider: str, query: MaterialQuery):
    mats = get_provider(provider).search(query)
    normalized, _ = normalize(mats, dedupe=False)
    return [m.to_dict() for m in normalized]


with st.form("material_search", border=True):
    c1, c2, c3 = st.columns([1, 2, 2])
    provider = c1.selectbox("Source", list(PROVIDER_KEYS), format_func=lambda k: PROVIDER_KEYS[k])
    elements = c2.text_input("Contains elements", "Ni, Fe, O")
    exclude = c3.text_input("Exclude elements", "")
    d1, d2, d3, d4 = st.columns(4)
    formula = d1.text_input("Formula (optional)")
    ids = d2.text_input("Material IDs (comma separated)")
    hull = d3.number_input("E_hull ≤ (eV/atom)", 0.0, 2.0, 0.1, 0.01)
    limit = d4.number_input("Limit", 1, 500, 50)
    g1, g2, g3 = st.columns(3)
    gap_on = g1.toggle("Band-gap filter")
    gap = g2.slider("Band gap (eV)", 0.0, 8.0, (0.0, 3.0), 0.1)
    nmax = g3.number_input("Max elements (0 = any)", 0, 10, 0)
    submitted = st.form_submit_button("Search", type="primary", icon=":material/search:")

if submitted:
    try:
        q = MaterialQuery(
            elements=element_symbols(elements.split(",")), exclude_elements=element_symbols(exclude.split(",")),
            formula=formula.strip() or None, material_ids=tuple(i.strip() for i in ids.split(",") if i.strip()),
            max_energy_above_hull=hull, band_gap=gap if gap_on else (None, None), num_elements=(None, nmax or None), limit=int(limit),
        )
        with st.spinner(f"Querying {PROVIDER_KEYS[provider]}…"):
            st.session_state["search_results"] = search(provider, q)
        st.session_state.pop("search_error", None)
    except (ProviderError, QueryValidationError, ValueError) as error:
        st.session_state["search_error"] = str(error)
        st.session_state["search_results"] = None

if err := st.session_state.get("search_error"):
    st.error(err, icon=":material/error:", title="Search failed")

rows = st.session_state.get("search_results")
if rows is not None:
    from kiln.core.material import Material

    mats = [Material.from_dict(r) for r in rows]
    remember(mats)
    if not mats:
        st.info("No records matched. Broaden the filters.", icon=":material/info:")
    else:
        df = pd.DataFrame([{
            "uid": m.uid, "formula": m.formula, "spacegroup": m.spacegroup_symbol or (str(m.spacegroup_number) if m.spacegroup_number else None),
            "E_hull (eV/atom)": m.numeric("energy_above_hull"), "E_form (eV/atom)": m.numeric("formation_energy_per_atom"),
            "band gap (eV)": m.numeric("band_gap"), "density": m.numeric("density"), "ICSD refs": len(m.experimental_refs),
            "cost (USD/kg)": m.numeric("cost_per_kg"), "structure": m.structure is not None,
            "flags": "; ".join(i.code for i in m.issues if i.severity != "info"),
        } for m in mats])
        st.caption(f"{len(mats)} records from {PROVIDER_KEYS[provider]}. Energies and gaps are database DFT values; cost is reference data.")
        ev = st.dataframe(df, hide_index=True, on_select="rerun", selection_mode="single-row", key="mat_table", alt="Material search results",
                          column_config={"E_hull (eV/atom)": st.column_config.NumberColumn(format="%.3f"), "E_form (eV/atom)": st.column_config.NumberColumn(format="%.3f"),
                                         "band gap (eV)": st.column_config.NumberColumn(format="%.2f"), "density": st.column_config.NumberColumn(format="%.2f"),
                                         "cost (USD/kg)": st.column_config.NumberColumn(format="%.2f")})
        if ev and ev.selection.rows:
            uid = df.iloc[ev.selection.rows[0]]["uid"]
            if st.button(f"Open profile · {uid}", type="primary", icon=":material/deployed_code:"):
                open_material(uid)
