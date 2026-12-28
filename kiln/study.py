"""One-call study: a plain-language goal in, tested new materials out."""

from __future__ import annotations

from typing import Callable

ProgressFn = Callable[[str, float, str], None]


def run_study(goal: str, max_tests: int = 6, progress: ProgressFn | None = None):
    """Screen known materials, design new ones and run the physics gate.

    Returns ``(run, DesignReport, parser warnings)``."""
    from kiln.assistant.parser import parse_request
    from kiln.design import design_into_run
    from kiln.screening.engine import run_screening

    say = progress or (lambda *_: None)
    if not goal.strip():
        raise ValueError("Describe what the material has to do.")
    say("Understanding the goal", 0.0, "Turning your words into measurable criteria")
    spec, warnings = parse_request(goal)
    seen = {"n": 0}

    def screening(stage: str, frac: float, msg: str) -> None:
        seen["n"] += 1
        say("Searching known materials", min(0.05 + 0.02 * seen["n"], 0.4), msg or stage)

    run = run_screening(spec, progress=screening)
    if not run.candidates:
        raise RuntimeError("No known material meets these requirements, so there is nothing to build from. Loosen the goal, for example by allowing more elements.")
    titles = {"Design": "Designing new materials", "Physics": "Testing the physics"}
    run, report = design_into_run(run, n_parents=7, max_total=26, max_tests=max_tests, progress=lambda s, f, m: say(titles.get(s, s), 0.4 + 0.6 * f, m))
    return run, report, warnings
