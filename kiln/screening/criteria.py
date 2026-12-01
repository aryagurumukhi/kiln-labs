"""Criteria, constraints and desirability functions.

Scoring uses Derringer–Suich desirability functions (Derringer & Suich,
J. Qual. Technol. 12, 214 (1980)): each criterion maps a property value to
d ∈ [0, 1].  All functions are vectorised so the same code drives point
scores, Monte Carlo uncertainty propagation and weight-sensitivity analysis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Literal

import numpy as np

Direction = Literal["maximize", "minimize", "window", "target", "boolean"]
Category = Literal["stability", "performance", "economics", "feasibility", "safety"]


@dataclass(frozen=True)
class Criterion:
    id: str
    label: str
    property: str
    direction: Direction
    weight: float = 1.0
    category: Category = "performance"
    lower: float | None = None   # maximize: d=0 at/below; minimize: d=1 at/below
    upper: float | None = None   # maximize: d=1 at/above; minimize: d=0 at/above
    window: tuple[float, float] | None = None
    softness: float | None = None  # window edge width / target sigma
    log_scale: bool = False
    rationale: str = ""
    proxy: bool = False  # True when the property stands in for the real quantity
    enabled: bool = True

    def describe_mapping(self) -> str:
        unit_note = " (log scale)" if self.log_scale else ""
        if self.direction == "maximize":
            return f"0 at ≤ {self.lower:g}, 1 at ≥ {self.upper:g}{unit_note}"
        if self.direction == "minimize":
            return f"1 at ≤ {self.lower:g}, 0 at ≥ {self.upper:g}{unit_note}"
        if self.direction == "window":
            return f"1 within [{self.window[0]:g}, {self.window[1]:g}], falling to 0 over {self.softness:g} outside"
        if self.direction == "target":
            return f"Gaussian around {self.window[0]:g} (σ = {self.softness:g})"
        return "1 if true, 0 if false"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Criterion":
        d = dict(d)
        if d.get("window") is not None:
            d["window"] = tuple(d["window"])
        return cls(**d)

    def with_weight(self, weight: float) -> "Criterion":
        return replace(self, weight=weight)


def desirability(c: Criterion, x: np.ndarray) -> np.ndarray:
    """Vectorised desirability; NaN in → NaN out (missing stays missing)."""
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    ok = np.isfinite(x)
    v = x[ok]
    lo, hi = c.lower, c.upper
    if c.log_scale:
        v = np.log10(np.clip(v, 1e-9, None))
        lo = np.log10(lo) if lo is not None else None
        hi = np.log10(hi) if hi is not None else None
    if c.direction == "maximize":
        d = (v - lo) / (hi - lo)
    elif c.direction == "minimize":
        d = (hi - v) / (hi - lo)
    elif c.direction == "window":
        a, b = c.window
        s = c.softness or 1e-9
        d = np.where(v < a, 1 - (a - v) / s, np.where(v > b, 1 - (v - b) / s, 1.0))
    elif c.direction == "target":
        t = c.window[0]
        d = np.exp(-0.5 * ((v - t) / (c.softness or 1.0)) ** 2)
    elif c.direction == "boolean":
        d = (v > 0.5).astype(float)
    else:  # pragma: no cover
        raise ValueError(c.direction)
    out[ok] = np.clip(d, 0.0, 1.0)
    return out


@dataclass(frozen=True)
class Constraint:
    """A hard pass/fail screen applied before scoring."""

    property: str
    op: Literal["<=", ">=", "==", "!="]
    value: float | bool | str
    label: str
    on_missing: Literal["pass", "fail"] = "pass"
    rationale: str = ""
    enabled: bool = True

    def check(self, actual) -> bool | None:
        if actual is None:
            return None
        if self.op == "<=":
            return float(actual) <= float(self.value)
        if self.op == ">=":
            return float(actual) >= float(self.value)
        if self.op == "==":
            return actual == self.value
        return actual != self.value

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Constraint":
        return cls(**d)


@dataclass(frozen=True)
class UnavailableProperty:
    name: str
    why: str
    how_to_obtain: str


@dataclass(frozen=True)
class SeedSystem:
    elements: tuple[str, ...]
    exact: bool = False  # exact chemical system vs "contains all"
    note: str = ""


def pareto_fronts(values: np.ndarray) -> np.ndarray:
    """Non-dominated sorting (maximisation).  Returns front index per row
    (0 = Pareto-optimal).  Rows with NaN are treated as 0 in that column."""
    v = np.nan_to_num(values, nan=0.0)
    n = len(v)
    fronts = np.full(n, -1)
    remaining = np.arange(n)
    level = 0
    while remaining.size:
        sub = v[remaining]
        dominated = np.zeros(len(sub), dtype=bool)
        for i in range(len(sub)):
            ge = np.all(sub >= sub[i], axis=1)
            gt = np.any(sub > sub[i], axis=1)
            dominated[i] = np.any(ge & gt)
        front = remaining[~dominated]
        fronts[front] = level
        remaining = remaining[dominated]
        level += 1
    return fronts


@dataclass
class CriterionScore:
    criterion_id: str
    value: float | None
    desirability: float | None
    evidence: str | None
    source: str | None
    uncertainty: float | None
    note: str = ""


@dataclass
class ScoreCard:
    uid: str
    score: float
    adjusted_score: float
    coverage: float
    category_scores: dict[str, float]
    criteria: list[CriterionScore] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    pareto_front: int | None = None
    score_p05: float | None = None
    score_p95: float | None = None
    p_top_k: float | None = None
    weight_robustness: float | None = None
    rank: int | None = None
    confidence: str = "low"
    confidence_reasons: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
