from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from kiln.assistant.report import compare, explain_candidate, run_report
from kiln.screening.engine import rescore
from kiln.ui.common import CONFIDENCE_COLOR, EVIDENCE_LEGEND, open_material, require_run, set_run, store

run = require_run()
spec = run.spec
st.title("Analyze", anchor=False)
st.caption(f"{spec.profile.name} · run `{run.id}` · {len(run.candidates)} scored candidates · {spec.aggregation} aggregation")

view = st.segmented_control("View", ["Ranking", "Trade-offs", "Weights", "Uncertainty", "Compare", "Pipeline", "Export"], default="Ranking", label_visibility="collapsed", key="analyze_view")
table = run.table()
labels = {c.id: c.label for c in run.criteria}

if view == "Ranking":
    flt = st.container(horizontal=True, vertical_alignment="center")
    with flt.popover("Filter", icon=":material/filter_list:"):
        conf = st.pills("Confidence", ["high", "medium", "low"], selection_mode="multi", default=["high", "medium", "low"])
        feas = st.multiselect("Feasibility", sorted(table["feasibility"].unique()), default=sorted(table["feasibility"].unique()))
        pareto_only = st.toggle("Pareto-optimal only")
    detail = flt.toggle("Show every criterion", False)
    view_df = table[table["confidence"].isin(conf or []) & table["feasibility"].isin(feas)]
    if pareto_only:
        view_df = view_df[view_df["pareto_front"] == 0]
    show = ["rank", "formula", "uid", "score", "score_p05", "score_p95", "confidence", "feasibility"]
    if (view_df["source"] == "kiln").any():
        view_df = view_df.assign(origin=np.where(view_df["source"] == "kiln", "New · designed", "Known"))
        show.insert(2, "origin")
    if detail:
        show += ["spacegroup", "coverage", "p_top_k", "weight_robustness", "pareto_front"] + [c for c in view_df.columns if c.startswith("cat:")] + [f"d:{c.id}" for c in run.criteria]
    colcfg = {
        "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.3f"),
        "score_p05": st.column_config.NumberColumn("p05", format="%.2f"),
        "score_p95": st.column_config.NumberColumn("p95", format="%.2f"),
        "coverage": st.column_config.ProgressColumn("Coverage", min_value=0.0, max_value=1.0, format="percent"),
        "p_top_k": st.column_config.NumberColumn(f"P(top {spec.top_k})", format="%.2f"),
        "weight_robustness": st.column_config.NumberColumn("Weight robust.", format="%.2f"),
        "pareto_front": st.column_config.NumberColumn("Front"),
        "uid": st.column_config.TextColumn("ID"),
    }
    for c in run.criteria:
        colcfg[f"d:{c.id}"] = st.column_config.NumberColumn(c.label[:18], format="%.2f", help=f"Desirability of {c.label} ({c.describe_mapping()})")
    for col in view_df.columns:
        if col.startswith("cat:"):
            colcfg[col] = st.column_config.NumberColumn(col[4:].capitalize(), format="%.2f")
    event = st.dataframe(view_df[show], hide_index=True, column_config=colcfg, on_select="rerun", selection_mode="multi-row", key="rank_table", height=460,
                         alt="Ranked candidates with scores, uncertainty and criterion desirabilities")
    st.caption("Desirability columns map each property onto 0–1 using the criterion's stated thresholds. " + EVIDENCE_LEGEND)
    rows = event.selection.rows if event and event.selection else []
    selected = view_df.iloc[rows]["uid"].tolist() if rows else []
    if selected:
        act = st.container(horizontal=True)
        if act.button("Open profile", icon=":material/deployed_code:", disabled=len(selected) != 1):
            open_material(selected[0])
        if act.button(f"Compare {len(selected)}", icon=":material/compare:", disabled=len(selected) < 2):
            st.session_state["compare_uids"] = selected
            st.session_state["analyze_view"] = "Compare"
            st.rerun()
        if act.button("Save as collection", icon=":material/bookmark_add:"):
            store().save_collection(f"{spec.profile.name} picks", selected, st.session_state.get("project_id"))
            st.toast("Collection saved.")
        st.markdown(explain_candidate(run, selected[0]))

elif view == "Trade-offs":
    cats = [c for c in table.columns if c.startswith("cat:")]
    crit_cols = [f"v:{c.id}" for c in run.criteria]
    options = cats + crit_cols
    names = {**{c: c[4:].capitalize() + " (category score)" for c in cats}, **{f"v:{c.id}": f"{c.label} (raw value)" for c in run.criteria}}
    a, b = st.columns(2)
    x = a.selectbox("x-axis", options, index=0, format_func=names.get)
    y = b.selectbox("y-axis", options, index=min(1, len(options) - 1), format_func=names.get)
    df = table.dropna(subset=[x, y])
    fig = go.Figure()
    for front, group in df.groupby(df["pareto_front"].clip(upper=3)):
        fig.add_trace(go.Scatter(
            x=group[x], y=group[y], mode="markers", name="Pareto-optimal" if front == 0 else (f"Front {front}" if front < 3 else "Front ≥3"),
            marker={"size": 11 if front == 0 else 7, "color": ["#2F7D55", "#7FB896", "#B8CFC0", "#D3DDD6"][int(front)], "opacity": 0.95 if front == 0 else 0.75, "line": {"width": 1, "color": "#FFFFFF"}},
            text=group["formula"] + " · " + group["uid"], customdata=group["score"],
            hovertemplate="%{text}<br>x=%{x:.3g}<br>y=%{y:.3g}<br>score=%{customdata:.3f}<extra></extra>",
        ))
    fig.update_layout(height=520, xaxis_title=names[x], yaxis_title=names[y], margin={"l": 10, "r": 10, "t": 10, "b": 10}, legend={"orientation": "h"})
    st.plotly_chart(fig, key="pareto", alt="Trade-off scatter with Pareto fronts")
    st.caption("Pareto fronts are computed over the performance, stability and economics category scores (non-dominated sorting). A candidate on front 0 cannot be improved in one category without losing in another.")

elif view == "Weights":
    st.caption("Re-rank instantly without re-querying databases. Weight changes propagate through the same uncertainty and robustness analysis.")
    with st.form("weights"):
        new_w = {}
        cols = st.columns(3)
        for i, c in enumerate(run.criteria):
            new_w[c.id] = cols[i % 3].slider(c.label, 0.0, 10.0, float(c.weight), 0.5, help=c.rationale[:300])
        agg = st.segmented_control("Aggregation", ["geometric", "arithmetic"], default=spec.aggregation)
        lam = st.slider("Missing-evidence penalty λ", 0.0, 1.0, float(spec.missing_penalty), 0.05)
        go_btn = st.form_submit_button("Re-rank", type="primary", icon=":material/refresh:")
    if go_btn:
        full = {c.id: c for c in spec.resolved_criteria()}
        crits = tuple(replace(c, weight=new_w.get(c.id, c.weight)) for c in full.values())
        new_run = rescore(run, replace(spec, criteria=crits, aggregation=agg or spec.aggregation, missing_penalty=lam))
        old_rank = {u: s.rank for u, s in run.scorecards.items()}
        set_run(new_run)
        moved = sorted(((m.formula, m.uid, old_rank[m.uid], new_run.scorecards[m.uid].rank) for m in new_run.ranked()[:15]), key=lambda t: t[3])
        st.success("Re-ranked.", icon=":material/check:")
        st.dataframe(pd.DataFrame(moved, columns=["formula", "uid", "old rank", "new rank"]), hide_index=True, alt="Rank changes after re-weighting")
    rob = table.head(25)[["formula", "uid", "weight_robustness"]]
    st.markdown("###### Rank robustness to weight perturbation (top 25)")
    st.bar_chart(rob, x="uid", y="weight_robustness", height=260, alt="Fraction of Dirichlet weight perturbations keeping each candidate in the top k")
    st.caption(f"Fraction of 200 Dirichlet weight perturbations (concentration 30 around your weights) in which the candidate stays in the top {spec.top_k}.")

elif view == "Uncertainty":
    st.caption(run.mc_note)
    top = table.head(30)
    fig = go.Figure(go.Scatter(
        x=top["score"], y=top["formula"] + " · " + top["uid"], mode="markers",
        error_x={"type": "data", "symmetric": False, "array": (top["score_p95"] - top["score"]).fillna(0), "arrayminus": (top["score"] - top["score_p05"]).fillna(0), "color": "#7FB896"},
        marker={"color": top["coverage"], "colorscale": [[0, "#C9D8CE"], [1, "#2F7D55"]], "size": 9, "colorbar": {"title": "coverage"}},
    ))
    fig.update_layout(height=760, yaxis={"autorange": "reversed"}, xaxis_title="Score (point estimate, 5–95% interval)", margin={"l": 10, "r": 10, "t": 10, "b": 10})
    st.plotly_chart(fig, key="unc", alt="Score intervals for the top 30 candidates")
    st.dataframe(top[["rank", "formula", "uid", "score", "score_p05", "score_p95", "p_top_k", "confidence"]], hide_index=True, alt="Uncertainty summary")

elif view == "Compare":
    options = table["uid"].tolist()
    default = [u for u in st.session_state.get("compare_uids", options[:3]) if u in options]
    chosen = st.multiselect("Candidates", options, default=default, format_func=lambda u: f"{run.material(u).formula} · {u}", max_selections=6)
    if len(chosen) >= 2:
        fig = go.Figure()
        for u in chosen:
            sc = run.scorecards[u]
            vals = [next((cs.desirability for cs in sc.criteria if cs.criterion_id == c.id), None) for c in run.criteria]
            fig.add_trace(go.Scatterpolar(r=[v if v is not None else 0 for v in vals] + [vals[0] or 0], theta=[c.label for c in run.criteria] + [run.criteria[0].label], name=run.material(u).formula + " · " + u, fill="toself", opacity=0.5))
        fig.update_layout(height=480, polar={"radialaxis": {"range": [0, 1]}}, margin={"l": 40, "r": 40, "t": 20, "b": 20})
        st.plotly_chart(fig, key="radar", alt="Criterion desirabilities of selected candidates")
        st.caption("Missing values are drawn at 0 on the radar; the table shows them as —.")
        st.markdown(compare(run, chosen))
        from kiln.ui.structure_viewer import build_scene, viewer_html

        cols = st.columns(len(chosen))
        for col, u in zip(cols, chosen):
            m = run.material(u)
            with col:
                st.caption(f"{m.formula} · {m.spacegroup_symbol or ''}")
                if m.structure is not None and len(m.structure) <= 200:
                    st.iframe(viewer_html(build_scene(m.structure), height=240), height=250)
                else:
                    st.caption("No structure available.")
    else:
        st.info("Select two to six candidates.", icon=":material/info:")

elif view == "Pipeline":
    for s in run.stages:
        with st.container(border=True):
            st.markdown(f"**{s.name}** · {s.n_in} → {s.n_out} · {s.seconds:.1f}s")
            for n in s.notes:
                st.caption(n)
            for w in s.warnings:
                st.warning(w, icon=":material/warning:")
    if run.rejections:
        st.markdown(f"###### Rejected ({len(run.rejections)})")
        st.dataframe(pd.DataFrame([r.__dict__ for r in run.rejections]), hide_index=True, alt="Rejected candidates and reasons")
    flagged = [(m.formula, m.uid, i.severity, i.message) for m in run.candidates for i in m.issues if i.severity != "info"]
    if flagged:
        st.markdown(f"###### Data-quality flags ({len(flagged)})")
        st.dataframe(pd.DataFrame(flagged, columns=["formula", "uid", "severity", "message"]), hide_index=True, alt="Data quality flags")

elif view == "Export":
    report = run_report(run)
    c = st.container(horizontal=True)
    c.download_button("Ranked table (CSV)", table.to_csv(index=False), f"kiln_{run.id}.csv", "text/csv", icon=":material/table:")
    c.download_button("Report (Markdown)", report, f"kiln_{run.id}_report.md", "text/markdown", icon=":material/description:")
    c.download_button("Full run (JSON)", json.dumps(run.to_dict(), default=str), f"kiln_{run.id}.json", "application/json", icon=":material/data_object:")
    with st.form("save_run"):
        projects = store().projects()
        pid = st.selectbox("Project", [None] + [p.id for p in projects], format_func=lambda p: "No project" if p is None else next(x.name for x in projects if x.id == p))
        title = st.text_input("Title", spec.objective[:90] or spec.profile.name)
        if st.form_submit_button("Save run", icon=":material/save:"):
            store().save_run(run, title, pid)
            st.success("Saved.", icon=":material/check:")
    with st.container(border=True):
        st.markdown(report)
