"""Client report: one self-contained, printable HTML file built from a run.

Every number comes from the run's records.  Nothing is written by a language
model, and nothing loads from the network when the file is opened.
"""

from __future__ import annotations

import base64
from datetime import date
from html import escape
from pathlib import Path

import numpy as np

from kiln.core.material import Material
from kiln.science.validation import NOT_COVERED, REFERENCES, TITLES, VERDICTS, load_benchmark, verdict
from kiln.screening.engine import ScreeningRun

MARK = {"pass": ("Pass", "ok"), "warn": ("Review", "warn"), "fail": ("Fail", "bad"), "not_run": ("Not run", "na")}
CSS = """
:root{--ink:#17241c;--mute:#5d6b62;--line:#dce6df;--green:#2f7d55;--soft:#f3f7f4}
*{box-sizing:border-box}body{font:15px/1.55 Inter,"Helvetica Neue",Arial,sans-serif;color:var(--ink);margin:0;background:#fff}
main{max-width:820px;margin:0 auto;padding:48px 28px}h1{font-size:30px;line-height:1.2;margin:28px 0 6px}h2{font-size:19px;margin:40px 0 10px}h3{font-size:18px;margin:0}
p{margin:8px 0}.mute{color:var(--mute)}img.logo{height:30px}.goal{border-left:3px solid var(--green);padding:4px 14px;margin:18px 0}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0}th{text-align:left;color:var(--mute);font-weight:500}th,td{padding:7px 10px 7px 0;border-bottom:1px solid var(--line);vertical-align:top}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}.mat{border:1px solid var(--line);border-radius:10px;padding:20px;margin:16px 0}
.top{display:flex;gap:22px;align-items:center}.top svg{flex:0 0 210px;background:var(--soft);border-radius:8px}.ok{color:var(--green)}.warn{color:#8a6114}.bad{color:#b03427}.na{color:var(--mute)}.s{font-weight:600;white-space:nowrap}
a{color:var(--green)}@media(max-width:600px){.top{flex-direction:column;align-items:flex-start}main{padding:28px 16px}}@media print{main{padding:0;max-width:none}.mat,tr{break-inside:avoid}}
"""


def structure_svg(structure, size: int = 210) -> str:
    """Static orthographic drawing of the unit cell from the real coordinates."""
    from kiln.ui.structure_viewer import build_scene

    scene = build_scene(structure, palette="kiln")
    ry, rx = np.radians(28), np.radians(-18)
    rot = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]]) @ np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    xyz = np.array([[a["x"], a["y"], a["z"]] for a in scene["atoms"]]) @ rot.T
    cell = [(np.array(p) @ rot.T, np.array(q) @ rot.T) for p, q in scene["cell"]]
    pts = np.vstack([xyz, *[np.vstack(e) for e in cell]]) if cell else xyz
    lo, hi = pts.min(0)[:2] - 0.9, pts.max(0)[:2] + 0.9
    k = size / max(hi - lo)
    off = (size - (hi - lo) * k) / 2

    def at(p):
        x, y = (p[:2] - lo) * k + off
        return round(float(x), 1), round(float(size - y), 1)

    out = [f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" aria-label="Unit cell">']
    for p, q in cell:
        (x1, y1), (x2, y2) = at(p), at(q)
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#9aa79f" stroke-width=".8"/>')
    items = [(xyz[i][2] + xyz[j][2] - 0.02, "b", (i, j)) for i, j, _ in scene["bonds"]] + [(2 * p[2], "a", i) for i, p in enumerate(xyz)]
    for _, kind, ref in sorted(items, key=lambda t: t[0]):
        if kind == "b":
            (x1, y1), (x2, y2) = at(xyz[ref[0]]), at(xyz[ref[1]])
            out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#b8c9be" stroke-width="{0.16 * k:.1f}"/>')
        else:
            a, (x, y) = scene["atoms"][ref], at(xyz[ref])
            out.append(f'<circle cx="{x}" cy="{y}" r="{0.38 * a["r"] * k:.1f}" fill="{a["color"]}" stroke="#17241c" stroke-opacity=".25" stroke-width=".6"/>')
    return "".join(out) + "</svg>"


def _num(m: Material, name: str, fmt: str, unit: str) -> str:
    v = m.numeric(name)
    return "not available" if v is None else f"{v:{fmt}} {unit}".strip()


def _material(m: Material, run: ScreeningRun) -> str:
    v = verdict(m.checks)
    tone = {"passed": "ok", "review": "warn", "failed": "bad", "incomplete": "na"}[v]
    rows = "".join(f'<tr><td>{TITLES[c["id"]]}</td><td class="s {MARK[c["status"]][1]}">{MARK[c["status"]][0]}</td><td>{escape(c["result"])}</td></tr>' for c in m.checks)
    known = m.value("known_formula")
    facts = [("Novelty", "Known formula, new structure" if known else "Not checked for a known formula" if known is None else "Formula not in the databases searched"), ("Structure", m.spacegroup_symbol or "not available"), ("Band gap (ML estimate)", _num(m, "band_gap", ".2f", "eV")), ("Density", f"{m.structure.density:.2f} g/cm³" if m.structure else "not available"),
             ("Raw-element cost", _num(m, "cost_per_kg", ",.2f", "USD/kg")), ("Overall rank", f"{run.scorecards[m.uid].rank} of {len(run.candidates)} known and new")]
    facts_html = "".join(f"<tr><th>{a}</th><td>{escape(str(b))}</td></tr>" for a, b in facts)
    table = f"<table><tr><th>Test</th><th>Outcome</th><th>What we found</th></tr>{rows}</table>" if m.checks else '<p class="mute">The physics tests have not been run on this material.</p>'
    return f'''<section class="mat"><div class="top">{structure_svg(m.structure) if m.structure else ""}<div><h3>{escape(m.formula)}</h3><p class="s {tone}">{VERDICTS[v]}</p><table>{facts_html}</table></div></div>
<p class="mute">{escape(str(m.value("design_origin") or ""))}</p>{table}</section>'''


def client_report(run: ScreeningRun, client: str = "", top_known: int = 5) -> str:
    new = [m for m in run.ranked() if m.source == "kiln"]
    best: dict[str, Material] = {}
    for m in run.ranked():
        if m.source != "kiln":
            best.setdefault(m.formula, m)   # best-ranked structure per formula
    known = list(best.values())[:top_known]
    passed, review = sum(verdict(m.checks) == "passed" for m in new), sum(verdict(m.checks) == "review" for m in new)
    untested = len(new) - passed - review
    logo = Path(__file__).resolve().parents[2] / "assets" / "kiln-wordmark.png"
    img = f'<img class="logo" alt="Kiln Labs" src="data:image/png;base64,{base64.b64encode(logo.read_bytes()).decode()}">' if logo.exists() else "<strong>Kiln Labs</strong>"
    parts = [img, "<h1>New materials study</h1>", f'<p class="mute">{"Prepared for " + escape(client.strip()) + " · " if client.strip() else ""}{date.today():%d %B %Y} · Study {run.id}</p>',
             f'<p class="goal">{escape(run.spec.objective or run.spec.profile.name)}</p>', "<h2>Result</h2>"]
    if new:
        bits = [f"{passed} pass every physics test" if passed else "", f"{review} need expert review" if review else "", f"{untested} not fully tested" if untested else ""]
        parts.append(f"<p>We compared {len(run.candidates) - len(new)} known materials with this goal and designed {len(new)} new candidate{'s' if len(new) != 1 else ''} worth a closer look: {', '.join(b for b in bits if b)}. These are computer predictions, not measurements. None of these exact structures appears in the databases we searched, but papers and patents were not searched.</p>")
    else:
        parts.append(f"<p>We compared {len(run.candidates)} known materials with this goal. No new design survived our tests, so the strongest options today are the known materials below.</p>")
    if run.spec.unmapped:
        parts.append("<p>We could not evaluate these parts of the goal with available data:</p><ul>" + "".join(f"<li>{escape(u)}</li>" for u in run.spec.unmapped) + "</ul>")
    if new:
        parts.append("<h2>New candidates</h2>" + "".join(_material(m, run) for m in new))
    rows = "".join(f'<tr><td class="n">{run.scorecards[m.uid].rank}</td><td>{escape(m.formula)}</td><td>{f"""<a href="{escape(m.source_url)}">{escape(m.source_id)}</a>""" if m.source_url else escape(m.source_id)}</td><td class="n">{run.scorecards[m.uid].adjusted_score:.2f}</td><td>{"Yes" if m.experimental_refs else "No record"}</td></tr>' for m in known)
    parts.append(f"<h2>Best known alternatives</h2><table><tr><th>Rank</th><th>Material</th><th>Source</th><th>Score (0–1)</th><th>Made before (ICSD)</th></tr>{rows}</table>")
    untested = [r for r in run.rejections if r.uid.startswith("kiln:") and r.reason.startswith("Not tested")]
    lost = [r for r in run.rejections if r.uid.startswith("kiln:") and r not in untested]
    if lost:
        parts.append("<h2>Designs we ruled out</h2><table><tr><th>Material</th><th>Stage</th><th>Reason</th></tr>" + "".join(f"<tr><td>{escape(r.formula)}</td><td>{escape(r.stage)}</td><td>{escape(r.reason)}</td></tr>" for r in lost) + "</table>")
    if untested:
        parts.append(f"<h2>Designs not tested yet</h2><p>{len(untested)} more met the goal but were predicted to be less stable, so they did not get the full tests: {escape(', '.join(r.formula for r in untested))}.</p>")
    parts.append("<h2>How the tests work</h2><table><tr><th>Test</th><th>Method</th></tr>" + "".join(f"<tr><td>{TITLES[i]}</td><td>{escape(t)}</td></tr>" for i, t in REFERENCES.items()) + "</table>")
    b = load_benchmark()
    if b:
        parts.append(f"<p>We checked these tests on materials with known answers. Of {b['real']} compounds that exist, {b['real_not_rejected']} were not rejected and {b['real_passed']} passed with no flags. Of {b['broken']} structures known to be unstable, {b['broken_rejected']} were rejected and {b['broken'] - b['broken_rejected'] - b['broken_passed']} were sent to review.</p>")
    parts.append("<h2>What this study does not tell you</h2><p>The tests use machine-learned models of atomic forces, which are fast but less accurate than quantum-mechanical (DFT) calculations. We recommend DFT on the chosen candidates before any laboratory work. The study does not cover:</p><ul>" + "".join(f"<li>{escape(x)}</li>" for x in NOT_COVERED) + "</ul>")
    uses_alex = any(m.source == "alex" for m in run.candidates) or any("Alexandria" in str(m.value("design_origin") or "") for m in new)
    parts.append('<h2>Data sources</h2><p>Materials Project, CC BY 4.0 (Jain et al., APL Materials 1, 011002, 2013).' + (" Alexandria, CC BY 4.0 (Schmidt et al., Scientific Data 9, 64, 2022)." if uses_alex else "") + " Models: M3GNet and CHGNet through MatGL.</p>")
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kiln Labs study {run.id}</title><style>{CSS}</style></head><body><main>{"".join(parts)}</main></body></html>'
