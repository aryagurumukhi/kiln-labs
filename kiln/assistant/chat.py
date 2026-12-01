"""Research assistant grounded in a screening run.

With ``ANTHROPIC_API_KEY``: a Claude tool-use loop.  The model can only see
data through tools that return Kiln records (candidate evidence tables,
comparisons, literature records from OpenAlex/Crossref, similarity search),
and is instructed to cite material IDs/DOIs from tool output and to state
when information is unavailable.

Without a key: a deterministic command router that answers the same core
questions (explain, compare, why-above, literature, similar, report) from the
same functions.  The UI labels which mode answered.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from kiln.assistant.report import compare, explain_candidate, run_report
from kiln.config import get_settings, log
from kiln.screening.engine import ScreeningRun


@dataclass
class Reply:
    text: str
    mode: str  # "claude" | "rules"
    tools_used: list[str]


# ------------------------------------------------------------- shared tools

def _resolve(run: ScreeningRun, ref: str):
    ref = ref.strip()
    for m in run.candidates:
        if ref in (m.uid, m.source_id):
            return m
    matches = [m for m in run.ranked() if m.formula.lower() == ref.lower()]
    return matches[0] if matches else None


def tool_get_candidate(run: ScreeningRun, ref: str) -> str:
    m = _resolve(run, ref)
    return explain_candidate(run, m.uid) if m else f"No candidate matching {ref!r} in this run."


def tool_compare(run: ScreeningRun, refs: list[str]) -> str:
    mats = [_resolve(run, r) for r in refs]
    return compare(run, [m.uid for m in mats if m])


def tool_literature(formula: str, terms: list[str] | None = None, limit: int = 8) -> str:
    from kiln.data.literature import search_literature

    works, source, warnings = search_literature(formula, tuple(terms or ()), limit)
    if not works:
        return f"No literature records retrieved for {formula} ({source}). " + " ".join(warnings)
    lines = [f"Source: {source}. Records (formula matched textually; polymorph not verified):"]
    for w in works:
        lines.append(f"- {w.title} ({w.year}, {w.venue or 'venue n/a'}; cited {w.cited_by}×) {w.doi or w.url}" + (f"\n  Abstract: {w.abstract[:600]}" if w.abstract else ""))
    return "\n".join(lines)


def tool_similar(formula: str, k: int = 10) -> str:
    from pymatgen.core import Composition

    from kiln.ml.embeddings import similar_compositions

    comp = {str(e): float(a) for e, a in Composition(formula).element_composition.items()}
    nbs = similar_compositions(comp, k=k, exclude_formula=Composition(formula).reduced_formula)
    if not nbs:
        return "Similarity index unavailable."
    return "Nearest Materials Project compositions (composition-embedding cosine similarity):\n" + "\n".join(
        f"- {n.formula} ({n.material_id}) sim {n.similarity:.3f}, E_hull {n.energy_above_hull if n.energy_above_hull is not None else 'n/a'} eV/atom, ICSD-matched polymorph: {n.icsd}" for n in nbs)


def run_summary(run: ScreeningRun, n: int = 15) -> str:
    spec = run.spec
    rows = [f"Application: {spec.profile.name}. Objective: {spec.objective or 'n/a'}.",
            "Criteria: " + "; ".join(f"{c.id}={c.label} (w {c.weight:g}, {c.describe_mapping()})" for c in run.criteria),
            "Not evaluable: " + "; ".join(u.name for u in spec.profile.unavailable),
            f"{len(run.candidates)} scored candidates. Top {n}:"]
    for m in run.ranked()[:n]:
        sc = run.scorecards[m.uid]
        rows.append(f"#{sc.rank} {m.formula} [{m.uid}] score {sc.adjusted_score:.3f} cov {sc.coverage:.0%} conf {sc.confidence}; feasibility: {run.feasibility[m.uid].label}")
    return "\n".join(rows)


# ------------------------------------------------------------- rules mode

def rules_answer(run: ScreeningRun, question: str) -> Reply:
    q = question.strip()
    ql = q.lower()
    refs = re.findall(r"\b(?:mp|agm|alex|upload)[-:][\w:.~-]+|\b[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)+\b|\b[A-Z][a-z]?\d+\b", q)
    if ql.startswith(("report", "summar")):
        return Reply(run_report(run), "rules", ["report"])
    if "compare" in ql or " vs " in ql or "versus" in ql:
        if len(refs) >= 2:
            return Reply(tool_compare(run, refs), "rules", ["compare"])
    if ("why" in ql and ("above" in ql or "higher" in ql or "better" in ql)) and len(refs) >= 2:
        a, b = _resolve(run, refs[0]), _resolve(run, refs[1])
        if a and b:
            return Reply(tool_compare(run, [a.uid, b.uid]), "rules", ["compare"])
    if any(w in ql for w in ("literature", "paper", "publication", "reference")) and refs:
        return Reply(tool_literature(refs[0], list(run.spec.profile.literature_terms)), "rules", ["literature"])
    if any(w in ql for w in ("similar", "analog", "analogue", "related")) and refs:
        return Reply(tool_similar(refs[0]), "rules", ["similar"])
    if refs:
        return Reply(tool_get_candidate(run, refs[0]), "rules", ["get_candidate"])
    if "missing" in ql or "unavailable" in ql or "can't" in ql or "cannot" in ql:
        prof = run.spec.profile
        return Reply("\n".join(f"- **{u.name}** — {u.why} *How to obtain:* {u.how_to_obtain}" for u in prof.unavailable), "rules", [])
    return Reply(
        "Rule-based assistant (no `ANTHROPIC_API_KEY` configured). I can answer:\n"
        "- `explain <formula or ID>` — full evidence breakdown\n- `compare <A> and <B>` / `why is <A> above <B>`\n"
        "- `literature <formula>` — publications from OpenAlex/Crossref\n- `similar to <formula>` — nearest MP compositions\n"
        "- `what is missing` — properties this profile cannot evaluate\n- `report` — full screening report",
        "rules", [])


# ------------------------------------------------------------- Claude mode

TOOLS = [
    {"name": "get_candidate", "description": "Full evidence breakdown (values, evidence kinds, sources, desirabilities, feasibility ledger, next steps) for one candidate in the current run. Accepts a Kiln uid (e.g. mp:mp-19770), source id, or formula.",
     "input_schema": {"type": "object", "properties": {"ref": {"type": "string"}}, "required": ["ref"], "additionalProperties": False}, "strict": True},
    {"name": "compare_candidates", "description": "Side-by-side criterion table for 2–6 candidates in the current run.",
     "input_schema": {"type": "object", "properties": {"refs": {"type": "array", "items": {"type": "string"}}}, "required": ["refs"], "additionalProperties": False}, "strict": True},
    {"name": "search_literature", "description": "Retrieve real publication records (title, year, venue, DOI, abstract) mentioning a formula, optionally with topic terms. Only cite records returned by this tool.",
     "input_schema": {"type": "object", "properties": {"formula": {"type": "string"}, "terms": {"type": "array", "items": {"type": "string"}}}, "required": ["formula", "terms"], "additionalProperties": False}, "strict": True},
    {"name": "find_similar", "description": "Nearest Materials Project compositions to a formula by composition embedding, with hull energy and ICSD status.",
     "input_schema": {"type": "object", "properties": {"formula": {"type": "string"}}, "required": ["formula"], "additionalProperties": False}, "strict": True},
]

SYSTEM = """You are the Kiln Labs research assistant, embedded in a materials-screening workspace.
Ground every statement in tool output or the run summary. Rules:
- Never invent property values, measurements, citations or DOIs. Cite candidates by their Kiln id (e.g. mp:mp-19770) and papers by the DOI returned by search_literature.
- Always say which evidence kind a value is (database DFT, Kiln-calculated, ML prediction, heuristic, reference data). Nothing in Kiln is experimental unless tagged so.
- If something cannot be determined from available data, say so plainly and suggest how it could be obtained.
- Distinguish established findings (from retrieved literature or databases) from hypotheses (your reasoning).
- Be concise; use short tables where they help."""


def _execute(run: ScreeningRun, name: str, args: dict) -> str:
    if name == "get_candidate":
        return tool_get_candidate(run, args["ref"])
    if name == "compare_candidates":
        return tool_compare(run, args["refs"])
    if name == "search_literature":
        return tool_literature(args["formula"], args.get("terms") or [])
    if name == "find_similar":
        return tool_similar(args["formula"])
    return f"Unknown tool {name}"


def claude_answer(run: ScreeningRun, question: str, history: list[dict]) -> Reply:
    import anthropic

    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    system = [
        {"type": "text", "text": SYSTEM},
        {"type": "text", "text": "Current run summary:\n" + run_summary(run), "cache_control": {"type": "ephemeral"}},
    ]
    messages = [*history, {"role": "user", "content": question}]
    used: list[str] = []
    for _ in range(8):
        response = client.beta.messages.create(
            model=settings.anthropic_model,
            max_tokens=16000,
            system=system,
            tools=TOOLS,
            messages=messages,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            return Reply("The language model declined this request.", "claude", used)
        if response.stop_reason != "tool_use":
            text = "\n".join(b.text for b in response.content if b.type == "text")
            if response.stop_reason == "max_tokens":
                text += "\n\n*(Response truncated.)*"
            return Reply(text or "(no answer)", "claude", used)
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            used.append(block.name)
            try:
                args = block.input if isinstance(block.input, dict) else json.loads(block.input)
                out = _execute(run, block.name, args)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": out[:20000]})
            except Exception as error:
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": f"Tool error: {type(error).__name__}: {error}", "is_error": True})
        messages.append({"role": "user", "content": results})
    return Reply("Stopped after 8 tool rounds without a final answer.", "claude", used)


def answer(run: ScreeningRun, question: str, history: list[dict] | None = None) -> Reply:
    if get_settings().anthropic_api_key:
        try:
            return claude_answer(run, question, history or [])
        except Exception as error:
            log.warning("Claude assistant failed: %s", type(error).__name__)
            reply = rules_answer(run, question)
            reply.text = f"*Language-model assistant unavailable ({type(error).__name__}); rule-based answer:*\n\n" + reply.text
            return reply
    return rules_answer(run, question)
