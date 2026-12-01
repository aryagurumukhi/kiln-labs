"""Experimental prioritisation: choose a batch of candidates to test next.

Given a screening run, each candidate has a score distribution (Monte Carlo
mean μ and spread σ from property uncertainty), an embedding and a
feasibility tier.  Kiln selects a batch greedily, maximising

    a(x) = μ(x) + β·σ(x)                    (upper confidence bound)
         − λ·max_{s ∈ batch} sim(x, s)       (diversity / local penalisation)

subject to a feasibility floor.  β trades exploitation for exploration and λ
discourages near-duplicates (e.g. polymorphs) so the batch covers distinct
regions of materials space.  The per-candidate expected information gain is
reported as ½·ln(1 + σ²/σ_n²) (Gaussian channel), with σ_n the assumed
experimental noise on the score scale.  Each pick is explained by its
dominant term.

References: Srinivas et al., ICML 2010 (GP-UCB); González et al., AISTATS
2016 (local penalisation for batch BO); Lookman et al., npj Comput. Mater.
5, 21 (2019) (active learning in materials science).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kiln.screening.engine import ScreeningRun

STRATEGIES = {
    "exploit": {"beta": 0.0, "lam": 0.1, "label": "Exploit — best expected candidates, mild diversity"},
    "balanced": {"beta": 1.0, "lam": 0.3, "label": "Balanced — expected value + uncertainty + diversity"},
    "explore": {"beta": 2.5, "lam": 0.5, "label": "Explore — resolve uncertainty, maximise coverage"},
}


@dataclass
class Pick:
    uid: str
    formula: str
    order: int
    mu: float
    sigma: float
    acquisition: float
    max_similarity: float
    info_gain: float
    reason: str
    uncertain_criteria: list[str]


def select_batch(run: ScreeningRun, embeddings: np.ndarray, budget: int = 10, strategy: str = "balanced", noise: float = 0.05, min_feasibility: float = 0.3) -> list[Pick]:
    params = STRATEGIES[strategy]
    beta, lam = params["beta"], params["lam"]
    mats = run.candidates
    n = len(mats)
    mu = np.array([run.scorecards[m.uid].adjusted_score for m in mats])
    p05 = np.array([run.scorecards[m.uid].score_p05 if run.scorecards[m.uid].score_p05 is not None else run.scorecards[m.uid].adjusted_score for m in mats])
    p95 = np.array([run.scorecards[m.uid].score_p95 if run.scorecards[m.uid].score_p95 is not None else run.scorecards[m.uid].adjusted_score for m in mats])
    sigma = np.maximum((p95 - p05) / (2 * 1.645), 0.0)
    feas = np.array([m.numeric("synthesis_evidence") if m.numeric("synthesis_evidence") is not None else 0.4 for m in mats])
    eligible = feas >= min_feasibility
    emb = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    raw_sim = emb @ emb.T
    # Rescale similarity against this pool's own distribution: in a focused
    # candidate set (e.g. all oxides) raw cosine similarities cluster near 1,
    # which would make any fixed penalty meaningless.
    off = raw_sim[~np.eye(n, dtype=bool)] if n > 1 else np.array([0.0])
    lo, hi = np.percentile(off, 75), 1.0
    sim = np.clip((raw_sim - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    formulas = np.array([m.formula for m in mats])
    sim[formulas[:, None] == formulas[None, :]] = 1.0  # same composition = redundant experiment
    selected: list[int] = []
    picks: list[Pick] = []
    for order in range(min(budget, int(eligible.sum()))):
        penalty = sim[:, selected].max(axis=1) if selected else np.zeros(n)
        acq = mu + beta * sigma - lam * np.clip(penalty, 0, 1)
        acq[~eligible] = -np.inf
        acq[selected] = -np.inf
        if selected:
            acq[np.isin(formulas, formulas[selected])] = -np.inf
        i = int(np.argmax(acq))
        if not np.isfinite(acq[i]):
            break
        selected.append(i)
        card = run.scorecards[mats[i].uid]
        unc = sorted(
            [(cs.criterion_id, cs.uncertainty) for cs in card.criteria if cs.uncertainty],
            key=lambda t: -t[1],
        )
        labels = {c.id: c.label for c in run.criteria}
        unc_labels = [labels.get(cid, cid) for cid, _ in unc[:2]]
        rank = card.rank
        terms = {"value": mu[i], "uncertainty": beta * sigma[i], "novelty": lam * (1 - penalty[i]) if selected[:-1] else 0.0}
        if rank is not None and rank <= max(3, budget // 2) and terms["value"] >= terms["uncertainty"]:
            reason = f"High expected score (rank {rank}, score {mu[i]:.2f})."
        elif beta > 0 and sigma[i] >= np.percentile(sigma, 75) and sigma[i] > 0:
            reason = f"High uncertainty (σ ≈ {sigma[i]:.2f}); testing it resolves {', '.join(unc_labels) or 'uncertain criteria'}."
        else:
            reason = f"Adds diversity: least similar to the batch so far (max similarity {penalty[i]:.2f}) while scoring {mu[i]:.2f}."
        picks.append(Pick(
            uid=mats[i].uid, formula=mats[i].formula, order=order + 1, mu=float(mu[i]), sigma=float(sigma[i]),
            acquisition=float(acq[i]), max_similarity=float(penalty[i]),
            info_gain=float(0.5 * np.log1p((sigma[i] / noise) ** 2)), reason=reason, uncertain_criteria=unc_labels,
        ))
    return picks
