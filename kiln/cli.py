"""Headless entry point for pipelines (e.g. a generative model's output).

Examples
--------
    python -m kiln.cli screen --request "stable earth-abundant HER catalysts" --out her.csv
    python -m kiln.cli screen --application her --upload generated/*.cif --no-db --report her.md
    python -m kiln.cli profiles
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kiln.assistant.parser import parse_request
from kiln.assistant.report import run_report
from kiln.data.uploads import parse_uploads
from kiln.screening.applications import PROFILES
from kiln.screening.engine import ScreeningSpec, run_screening


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kiln", description="Kiln Labs materials screening")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profiles", help="List application profiles")
    sc = sub.add_parser("screen", help="Run a screening workflow")
    sc.add_argument("--request", help="Natural-language objective")
    sc.add_argument("--application", choices=list(PROFILES), help="Profile id (overrides the parsed one)")
    sc.add_argument("--upload", nargs="*", default=[], help="CIF/POSCAR/XYZ/ZIP/CSV candidate files")
    sc.add_argument("--no-db", action="store_true", help="Screen uploads only")
    sc.add_argument("--providers", default="mp", help="Comma-separated provider keys (mp, alex, oqmd)")
    sc.add_argument("--limit", type=int, default=400)
    sc.add_argument("--no-literature", action="store_true")
    sc.add_argument("--out", help="CSV path for the ranked table")
    sc.add_argument("--report", help="Markdown report path")
    sc.add_argument("--json", help="Full run JSON path")
    args = parser.parse_args(argv)

    if args.cmd == "profiles":
        for p in PROFILES.values():
            print(f"{p.id:20s} {p.domain:26s} {p.name}")
        return 0

    if args.request:
        spec, warnings = parse_request(args.request)
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
    else:
        spec = ScreeningSpec()
    from dataclasses import replace

    if args.application and args.application != spec.application:
        spec = replace(spec, application=args.application, criteria=None)
    spec = replace(spec, providers=() if args.no_db else tuple(args.providers.split(",")), candidate_limit=args.limit, use_literature=not args.no_literature)
    uploads = None
    if args.upload:
        report = parse_uploads([(Path(p).name, Path(p).read_bytes()) for p in args.upload])
        for e in report.errors:
            print(f"upload: {e}", file=sys.stderr)
        uploads = report.materials

    run = run_screening(spec, uploads=uploads, progress=lambda stage, frac, msg: print(f"[{stage}] {msg}", file=sys.stderr))
    for s in run.stages:
        for w in s.warnings:
            print(f"warning ({s.name}): {w}", file=sys.stderr)
    table = run.table()
    print(table[["rank", "formula", "uid", "score", "coverage", "confidence", "feasibility"]].head(20).to_string(index=False))
    if args.out:
        table.to_csv(args.out, index=False)
    if args.report:
        Path(args.report).write_text(run_report(run))
    if args.json:
        Path(args.json).write_text(json.dumps(run.to_dict(), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
