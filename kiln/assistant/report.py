"""Deterministic research reports and explanations.

Everything here is generated from the run's recorded data – no language
model is involved – so every number in a report can be traced to a
provenance record.  The optional LLM assistant (``assistant.chat``) builds on
these grounded texts rather than replacing them.
"""

from __future__ import annotations

from kiln.core.material import Material
from kiln.core.provenance import EvidenceKind, property_label
from kiln.screening.engine import ScreeningRun


def _fmt(v, unit: str = "") -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3g}{(' ' + unit) if unit else ''}"
    return str(v)


def explain_candidate(run: ScreeningRun, uid: str) -> str:
    m = run.material(uid)
    if m is None:
        return f"{uid} is not in this run."
    sc = run.scorecards[uid]
    fa = run.feasibility[uid]
    lines = [f"### {m.formula} ({m.source_id}) — rank {sc.rank} of {len(run.candidates)}",
             f"Score {sc.adjusted_score:.3f} (raw {sc.score:.3f}, evidence coverage {sc.coverage:.0%}); confidence **{sc.confidence}**."]
    if sc.score_p05 is not None:
        lines.append(f"Under propagated property uncertainty the score spans {sc.score_p05:.3f}–{sc.score_p95:.3f} (5th–95th pct.); P(top-{run.spec.top_k}) = {sc.p_top_k:.2f}; top-{run.spec.top_k} in {sc.weight_robustness:.0%} of weight perturbations; Pareto front {sc.pareto_front}.")
    lines.append("")
    lines.append("| Criterion | Value | Evidence | Desirability | Weight |")
    lines.append("|---|---|---|---|---|")
    weights = {c.id: c for c in run.criteria}
    for cs in sc.criteria:
        c = weights[cs.criterion_id]
        pv = m.prop(c.property)
        lines.append(f"| {c.label} | {_fmt(cs.value, pv.unit if pv else '')} | {pv.kind.label + ' · ' + pv.provenance.source if pv else 'unavailable'} | {_fmt(cs.desirability)} | {c.weight:g} |")
    if sc.strengths:
        lines += ["", "**Strengths:** " + "; ".join(sc.strengths)]
    if sc.weaknesses:
        lines += ["**Weaknesses:** " + "; ".join(sc.weaknesses)]
    if sc.missing:
        lines += ["**Missing evidence:** " + ", ".join(sc.missing)]
    lines += ["", f"**Feasibility:** {fa.label}"]
    for k, title in (("known", "Known"), ("indirect", "Indirect"), ("unresolved", "Unresolved")):
        items = getattr(fa, k)
        if items:
            lines.append(f"- *{title}:* " + " ".join(items))
    if sc.confidence_reasons:
        lines += ["", "**Confidence notes:** " + " ".join(sc.confidence_reasons)]
    issues = [i for i in m.issues if i.severity != "info"]
    if issues:
        lines += ["", "**Data-quality flags:** " + " ".join(i.message for i in issues)]
    if sc.next_steps:
        lines += ["", "**Recommended next steps:**"] + [f"1. {s}" for s in sc.next_steps]
    return "\n".join(lines)


def compare(run: ScreeningRun, uids: list[str]) -> str:
    mats = [run.material(u) for u in uids if run.material(u)]
    if len(mats) < 2:
        return "Select at least two candidates to compare."
    head = "| | " + " | ".join(f"{m.formula} ({m.source_id})" for m in mats) + " |"
    lines = [head, "|---" * (len(mats) + 1) + "|"]
    lines.append("| Rank / score | " + " | ".join(f"{run.scorecards[m.uid].rank} / {run.scorecards[m.uid].adjusted_score:.3f}" for m in mats) + " |")
    for c in run.criteria:
        cells = []
        for m in mats:
            pv = m.prop(c.property)
            cells.append(f"{_fmt(pv.value if pv else None, pv.unit if pv else '')}{' [' + pv.kind.short + ']' if pv else ''}")
        lines.append(f"| {c.label} | " + " | ".join(cells) + " |")
    lines.append("| Feasibility | " + " | ".join(run.feasibility[m.uid].label for m in mats) + " |")
    best = max(mats, key=lambda m: run.scorecards[m.uid].adjusted_score)
    diffs = []
    for c in run.criteria:
        ds = {m.formula: next((cs.desirability for cs in run.scorecards[m.uid].criteria if cs.criterion_id == c.id), None) for m in mats}
        vals = [v for v in ds.values() if v is not None]
        if len(vals) >= 2 and max(vals) - min(vals) >= 0.3:
            leader = max((k for k, v in ds.items() if v is not None), key=lambda k: ds[k])
            diffs.append(f"{c.label} favours {leader}")
    summary = f"\n\n**{best.formula}** scores highest overall." + (" Largest differences: " + "; ".join(diffs) + "." if diffs else " Candidates are similar on all criteria.")
    return "\n".join(lines) + summary


def run_report(run: ScreeningRun, top_n: int = 10) -> str:
    spec = run.spec
    profile = spec.profile
    lines = [
        f"# Kiln screening report — {profile.name}",
        "",
        f"*Run `{run.id}` · {run.created} · parser: {spec.parser}*",
        "",
        "## Objective",
        spec.objective or "(no free-text objective)",
        "",
        "## Interpretation",
    ]
    lines += [f"- {n}" for n in spec.interpretation] or ["- Manual configuration."]
    if spec.unmapped:
        lines += ["", "**Requirements Kiln could not evaluate:**"] + [f"- {u}" for u in spec.unmapped]
    lines += ["", "## Pipeline", "| Stage | In | Out | Time (s) | Notes |", "|---|---|---|---|---|"]
    for st in run.stages:
        notes = " ".join(st.notes + [f"⚠ {w}" for w in st.warnings])
        lines.append(f"| {st.name} | {st.n_in} | {st.n_out} | {st.seconds:.1f} | {notes} |")
    lines += ["", "## Criteria", "| Criterion | Property | Mapping | Weight | Category | Rationale |", "|---|---|---|---|---|---|"]
    for c in run.criteria:
        lines.append(f"| {c.label}{' (proxy)' if c.proxy else ''} | {property_label(c.property)} | {c.describe_mapping()} | {c.weight:g} | {c.category} | {c.rationale} |")
    lines += ["", f"Aggregation: weighted {spec.aggregation} mean of desirabilities; missing-evidence penalty λ = {spec.missing_penalty:g}.", run.mc_note, ""]
    lines += ["## Shortlist", "| Rank | Formula | ID | Score (5–95%) | Coverage | P(top-k) | Confidence | Feasibility |", "|---|---|---|---|---|---|---|---|"]
    for m in run.ranked()[:top_n]:
        sc = run.scorecards[m.uid]
        rng = f"{sc.adjusted_score:.3f} ({sc.score_p05:.2f}–{sc.score_p95:.2f})" if sc.score_p05 is not None else f"{sc.adjusted_score:.3f}"
        link = f"[{m.source_id}]({m.source_url})" if m.source_url else m.source_id
        lines.append(f"| {sc.rank} | {m.formula} | {link} | {rng} | {sc.coverage:.0%} | {_fmt(sc.p_top_k)} | {sc.confidence} | {run.feasibility[m.uid].label} |")
    lines += ["", "## Candidate notes"]
    for m in run.ranked()[: min(top_n, 5)]:
        lines += ["", explain_candidate(run, m.uid)]
    lines += ["", "## Properties that matter but were not evaluated"]
    lines += [f"- **{u.name}** — {u.why} *How to obtain:* {u.how_to_obtain}" for u in profile.unavailable]
    lines += ["", "## Evidence legend",
              "- **DB** database-computed (e.g. Materials Project DFT) · **CALC** Kiln calculation with a cited method · **ML** model prediction (model + version recorded) · **HEUR** heuristic · **REF** tabulated reference data · **EXP** experimental measurement.",
              "- No value in this report is experimental unless tagged EXP. Rankings are decision support, not predictions of experimental success."]
    rej = run.rejections
    if rej:
        lines += ["", f"## Rejected candidates ({len(rej)})", "| Formula | ID | Stage | Reason |", "|---|---|---|---|"]
        lines += [f"| {r.formula} | {r.uid} | {r.stage} | {r.reason} |" for r in rej[:50]]
    return "\n".join(lines)


def evidence_rows(m: Material) -> list[dict]:
    rows = []
    for name, pv in sorted(m.properties.items()):
        base = name.split("__")[0]
        rows.append({
            "property": property_label(base) + (" (alternate)" if "__" in name else ""),
            "value": pv.value if not isinstance(pv.value, float) else round(pv.value, 5),
            "unit": pv.unit,
            "evidence": pv.kind.label,
            "source": pv.provenance.source,
            "method": pv.provenance.method,
            "uncertainty": pv.uncertainty,
            "interval": f"{pv.interval[0]:.3g} – {pv.interval[1]:.3g} ({pv.interval_level:.0%})" if pv.interval else None,
            "notes": pv.provenance.notes,
            "kind": pv.kind.value,
        })
    order = [EvidenceKind.EXPERIMENTAL, EvidenceKind.DATABASE, EvidenceKind.CALCULATED, EvidenceKind.PREDICTED, EvidenceKind.REFERENCE, EvidenceKind.HEURISTIC]
    rank = {k.value: i for i, k in enumerate(order)}
    return sorted(rows, key=lambda r: rank[r["kind"]])
