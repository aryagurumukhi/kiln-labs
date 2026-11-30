"""Composition-only property models with calibrated uncertainty.

Why composition-only?  Generative pipelines often emit formulas before (or
without) a relaxed structure, and many candidates in a screening run have no
reliable structure.  These models give a first-pass estimate for such
candidates; structure-based M3GNet predictions are used whenever a structure
exists.

Method
------
* Target definition: per reduced formula, the *lowest-energy polymorph* in
  Materials Project (ground state).  ``formation_energy`` and ``band_gap`` are
  the ground-state values; ``energy_above_hull`` is the ground-state hull
  distance; ``icsd`` is 1 if any polymorph has an ICSD match (MP
  ``theoretical == False``).
* Split: train / calibration / test = 70 / 15 / 15 **grouped by chemical
  system**, so test compositions come from element combinations never seen in
  training (a deliberately conservative estimate of generalisation).
* Model: subbagged ensemble of histogram gradient-boosting trees.
* Uncertainty: normalised split-conformal prediction on the calibration set
  using the ensemble spread as the difficulty estimate (Lei et al., JASA
  2018; Papadopoulos et al. 2008).  Empirical test coverage is recorded.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
from scipy.stats import norm
from sklearn.model_selection import GroupShuffleSplit

from kiln.config import get_settings, log
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance, utcnow
from kiln.ml.datasets import load_reference
from kiln.ml.features import feature_names, featurize

MODEL_VERSION = "kiln-comp-1.0"
TARGETS = {
    "formation_energy_per_atom": ("regression", "eV/atom"),
    "energy_above_hull": ("regression", "eV/atom"),
    "band_gap": ("regression", "eV"),
    "icsd_likelihood": ("classification", ""),
}
COVERAGE_LEVELS = [0.5, 0.68, 0.8, 0.9, 0.95]


def model_dir() -> Path:
    return get_settings().models_dir / "composition"


def build_training_table(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.dropna(subset=["formation_energy_per_atom", "energy_above_hull"]).copy()
    frame["comp"] = frame["composition"].map(json.loads)
    from pymatgen.core import Composition

    frame["reduced"] = frame["comp"].map(lambda c: Composition(c).reduced_formula)
    frame["chemsys"] = frame["comp"].map(lambda c: "-".join(sorted(c)))
    frame["observed"] = (frame["theoretical"] == False).astype(int)  # noqa: E712
    frame = frame.sort_values("energy_above_hull")
    ground = frame.groupby("reduced", as_index=False).first()
    observed = frame.groupby("reduced")["observed"].max()
    ground["icsd_likelihood"] = ground["reduced"].map(observed).astype(int)
    return ground


@dataclass
class TrainedModel:
    target: str
    task: str
    members: list
    conformal_q: dict[float, float] | None
    sigma_floor: float
    metrics: dict
    card: dict
    calibrator: object | None = None

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.task == "classification":
            preds = np.stack([m.predict_proba(x)[:, 1] for m in self.members])
            if self.calibrator is not None:
                preds = np.stack([self.calibrator.predict(p) for p in preds])
        else:
            preds = np.stack([m.predict(x) for m in self.members])
        mean = preds.mean(axis=0)
        std = preds.std(axis=0)
        if self.target in ("band_gap", "energy_above_hull"):
            mean = np.clip(mean, 0.0, None)
        return mean, std

    def interval(self, mean: np.ndarray, std: np.ndarray, level: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        q = self.conformal_q[level]
        half = q * (std + self.sigma_floor)
        lo, hi = mean - half, mean + half
        if self.target in ("band_gap", "energy_above_hull"):
            lo = np.clip(lo, 0.0, None)
        return lo, hi


def _train_members(task: str, x: np.ndarray, y: np.ndarray, n_members: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    members = []
    for i in range(n_members):
        idx = rng.choice(len(x), size=int(0.8 * len(x)), replace=False)
        if task == "classification":
            model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1e-3, random_state=seed + i)
        else:
            model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1e-3, random_state=seed + i)
        model.fit(x[idx], y[idx])
        members.append(model)
    return members


def train(n_members: int = 5, seed: int = 7, sample: int | None = None) -> dict:
    frame, manifest = load_reference()
    table = build_training_table(frame)
    if sample:
        table = table.sample(n=min(sample, len(table)), random_state=seed)
    log.info("Featurising %d ground-state compositions", len(table))
    t0 = time.time()
    x = np.vstack([featurize(c) for c in table["comp"]])
    groups = table["chemsys"].to_numpy()
    split1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, rest_idx = next(split1.split(x, groups=groups))
    split2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    cal_rel, test_rel = next(split2.split(x[rest_idx], groups=groups[rest_idx]))
    cal_idx, test_idx = rest_idx[cal_rel], rest_idx[test_rel]
    log.info("Features in %.1fs; train=%d cal=%d test=%d", time.time() - t0, len(train_idx), len(cal_idx), len(test_idx))

    out_dir = model_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for target, (task, unit) in TARGETS.items():
        y_all = table[target].to_numpy(dtype=float)
        mask = np.isfinite(y_all)
        tr, ca, te = (i[mask[i]] for i in (train_idx, cal_idx, test_idx))
        t1 = time.time()
        members = _train_members(task, x[tr], y_all[tr] if task == "regression" else y_all[tr].astype(int), n_members, seed)
        model = TrainedModel(target, task, members, None, 0.0, {}, {})
        mu_c, sd_c = model.predict(x[ca])
        mu_t, sd_t = model.predict(x[te])
        y_c, y_t = y_all[ca], y_all[te]
        metrics: dict = {"n_train": int(len(tr)), "n_calibration": int(len(ca)), "n_test": int(len(te)), "train_seconds": round(time.time() - t1, 1)}
        if task == "regression":
            floor = float(np.median(sd_c)) or 1e-3
            scores = np.abs(y_c - mu_c) / (sd_c + floor)
            n = len(scores)
            qs = {lvl: float(np.quantile(scores, min(1.0, np.ceil((n + 1) * lvl) / n))) for lvl in COVERAGE_LEVELS}
            model.conformal_q, model.sigma_floor = qs, floor
            coverage = {}
            widths = {}
            for lvl in COVERAGE_LEVELS:
                lo, hi = model.interval(mu_t, sd_t, lvl)
                coverage[str(lvl)] = round(float(np.mean((y_t >= lo) & (y_t <= hi))), 4)
                widths[str(lvl)] = round(float(np.median(hi - lo)), 4)
            metrics.update(
                mae=round(float(mean_absolute_error(y_t, mu_t)), 4),
                rmse=round(float(np.sqrt(np.mean((y_t - mu_t) ** 2))), 4),
                r2=round(float(r2_score(y_t, mu_t)), 4),
                baseline_mae=round(float(np.mean(np.abs(y_t - np.mean(y_all[tr])))), 4),
                conformal_coverage=coverage,
                median_interval_width=widths,
                spread_error_spearman=round(float(pd.Series(sd_t).corr(pd.Series(np.abs(y_t - mu_t)), method="spearman")), 4),
            )
        else:
            from sklearn.isotonic import IsotonicRegression

            model.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(mu_c, y_c)
            mu_t, sd_t = model.predict(x[te])
            metrics.update(
                roc_auc=round(float(roc_auc_score(y_t, mu_t)), 4),
                pr_auc=round(float(average_precision_score(y_t, mu_t)), 4),
                brier=round(float(brier_score_loss(y_t, mu_t)), 4),
                positive_rate_test=round(float(np.mean(y_t)), 4),
            )
            bins = np.linspace(0, 1, 11)
            which = np.clip(np.digitize(mu_t, bins) - 1, 0, 9)
            metrics["reliability"] = [
                {"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "mean_pred": round(float(mu_t[which == b].mean()), 3), "observed": round(float(y_t[which == b].mean()), 3), "n": int((which == b).sum())}
                for b in range(10) if (which == b).any()
            ]
        card = {
            "name": f"Kiln composition model · {target}",
            "version": MODEL_VERSION,
            "target": target,
            "unit": unit,
            "task": task,
            "trained_at": utcnow(),
            "dataset": manifest,
            "target_definition": _TARGET_DEFS[target],
            "split": "70/15/15 train/calibration/test, grouped by chemical system (GroupShuffleSplit)",
            "model": f"Subbagged ensemble of {n_members} HistGradientBoosting {'classifiers' if task == 'classification' else 'regressors'} (80% subsamples)",
            "features": f"{len(feature_names())} Magpie-style composition descriptors (Ward et al. 2016)",
            "uncertainty": "Normalised split-conformal intervals using ensemble spread" if task == "regression" else "Isotonic-calibrated ensemble probability (calibration split); ensemble spread reported",
            "metrics": metrics,
            "limitations": _LIMITATIONS[target],
            "seed": seed,
        }
        model.metrics, model.card = metrics, card
        joblib.dump(model, out_dir / f"{target}.joblib", compress=3)
        (out_dir / f"{target}.card.json").write_text(json.dumps(card, indent=2))
        summary[target] = metrics
        log.info("%s: %s", target, {k: v for k, v in metrics.items() if k in ("mae", "r2", "roc_auc", "conformal_coverage")})
    return summary


_TARGET_DEFS = {
    "formation_energy_per_atom": "MP2020-corrected formation energy of the lowest-energy MP polymorph of the composition.",
    "energy_above_hull": "Energy above the MP convex hull of the lowest-energy polymorph (0 = a stable polymorph exists).",
    "band_gap": "PBE/GGA(+U) band gap of the lowest-energy MP polymorph.",
    "icsd_likelihood": "Whether any MP polymorph of the composition is matched to an ICSD (experimentally reported) structure.",
}
_LIMITATIONS = {
    "formation_energy_per_atom": "Ignores structure: cannot distinguish polymorphs. Inherits DFT/MP2020 correction errors.",
    "energy_above_hull": "Ground-state hull distance only; a specific metastable polymorph can be far higher. Errors are large relative to typical 0–0.1 eV/atom thresholds; use as a coarse filter.",
    "band_gap": "Learns PBE gaps, which underestimate experimental gaps (often by 30–50%). Poor at separating small-gap semiconductors from metals.",
    "icsd_likelihood": "Positive-unlabelled problem: absence of an ICSD match does not mean a compound cannot be made, and MP's coverage of ICSD is biased toward well-studied chemistries. Treat as indirect evidence only. Known failure mode: well-characterised compounds in chemical systems crowded with hypothetical MP entries can receive low scores (e.g. LiCoO2 0.06, Fe2O3 0.21, Fe3O4 0.27 despite ICSD matches), because the model learns the theoretical-entry density of a region. Direct ICSD evidence always supersedes this score.",
}


@lru_cache(maxsize=8)
def load_model(target: str) -> TrainedModel | None:
    path = model_dir() / f"{target}.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def available_models() -> dict[str, dict]:
    cards = {}
    for target in TARGETS:
        path = model_dir() / f"{target}.card.json"
        if path.exists():
            cards[target] = json.loads(path.read_text())
    return cards


def predict_compositions(compositions: list[dict[str, float]], targets: tuple[str, ...] = tuple(TARGETS), level: float = 0.9) -> list[list[PropertyValue]]:
    """Predictions for each composition; empty lists if models are not trained."""
    if not compositions:
        return []
    x = np.vstack([featurize(c) for c in compositions])
    results: list[list[PropertyValue]] = [[] for _ in compositions]
    for target in targets:
        model = load_model(target)
        if model is None:
            continue
        mean, std = model.predict(x)
        prov = Provenance(
            EvidenceKind.PREDICTED,
            source=model.card["name"],
            method=model.card["model"],
            version=model.card["version"],
            notes=model.card["limitations"],
        )
        if model.task == "regression":
            lo, hi = model.interval(mean, std, level)
            z = float(norm.ppf(0.5 + level / 2))
            for i in range(len(compositions)):
                results[i].append(
                    PropertyValue(target, round(float(mean[i]), 4), TARGETS[target][1], prov,
                                  uncertainty=round(float((hi[i] - lo[i]) / (2 * z)), 4),
                                  interval=(round(float(lo[i]), 4), round(float(hi[i]), 4)), interval_level=level)
                )
        else:
            for i in range(len(compositions)):
                results[i].append(PropertyValue(target, round(float(mean[i]), 4), "probability", prov, uncertainty=round(float(std[i]), 4)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Kiln composition models")
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sample", type=int, default=None)
    args = parser.parse_args()
    from kiln.ml import composition_model as _cm  # pickle classes under their importable path

    print(json.dumps(_cm.train(args.members, args.seed, args.sample), indent=2))
