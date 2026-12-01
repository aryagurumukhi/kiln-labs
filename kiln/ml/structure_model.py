"""Structure-based models via MatGL (pretrained, not trained by Kiln).

* **M3GNet-Eform-MP-2019.4.1** – graph neural network formation-energy model
  (Chen & Ong, *Nat. Comput. Sci.* 2, 718 (2022)), trained on the 2019 MP
  snapshot.  Kiln also extracts its graph readout vector as a learned
  structure embedding.
* **CHGNet-PES-MatPES-PBE** – universal interatomic potential (Deng et al.,
  *Nat. Mach. Intell.* 5, 1031 (2023); MatPES 2025) used to relax candidate
  structures.  Large relaxation energies / volume changes flag inputs that are
  far from a local minimum (e.g. raw generative-model output).

Uncertainty for M3GNet is *empirical*: ``python -m kiln.ml.structure_model
calibrate`` compares predictions with current MP values on a random held-out
sample and stores MAE and split-conformal quantiles in a model card.  Note the
MP 2019 training set overlaps current MP, so this calibration is optimistic for
truly novel chemistries; the card says so.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

from kiln.config import get_settings, log
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance, utcnow

EFORM_MODEL = "M3GNet-Eform-MP-2019.4.1"
PES_MODEL = "CHGNet-PES-MatPES-PBE-2025.2.10"
_LOCK = threading.Lock()


class ModelUnavailable(RuntimeError):
    pass


def card_path() -> Path:
    return get_settings().models_dir / "m3gnet" / "eform.card.json"


def load_card() -> dict | None:
    path = card_path()
    return json.loads(path.read_text()) if path.exists() else None


@lru_cache(maxsize=2)
def _load(name: str):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import matgl

            return matgl.load_model(name)
    except Exception as error:  # network/weights/import errors
        raise ModelUnavailable(f"Could not load {name}: {type(error).__name__}: {str(error)[:200]}") from error


def models_status() -> dict[str, str]:
    status = {}
    for name in (EFORM_MODEL, PES_MODEL):
        try:
            _load(name)
            status[name] = "loaded"
        except ModelUnavailable as error:
            status[name] = str(error)
    return status


def predict_eform(structures) -> tuple[np.ndarray, np.ndarray]:
    """Formation energy per atom and readout embedding for each structure."""
    model = _load(EFORM_MODEL)
    import torch

    energies, embeddings = [], []
    with _LOCK, torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in structures:
            try:
                e = float(model.predict_structure(s))
                emb = model.feature_dict["readout"].detach().cpu().numpy().reshape(-1)
            except Exception as error:
                log.warning("M3GNet failed on %s: %s", s.composition.reduced_formula, error)
                e, emb = float("nan"), None
            energies.append(e)
            embeddings.append(emb)
    dim = next((len(v) for v in embeddings if v is not None), 0)
    emb_arr = np.array([v if v is not None else np.full(dim, np.nan) for v in embeddings]) if dim else np.zeros((len(structures), 0))
    return np.array(energies), emb_arr


def eform_property(value: float, card: dict | None, level: float = 0.9) -> PropertyValue:
    interval = None
    sigma = None
    notes = "Pretrained on MP 2019; does not know MP2020 correction changes. "
    if card:
        q = card["metrics"]["abs_residual_quantiles"].get(str(level))
        if q is not None:
            interval = (round(value - q, 4), round(value + q, 4))
            from scipy.stats import norm

            sigma = round(q / float(norm.ppf(0.5 + level / 2)), 4)
        notes += f"Empirical MAE vs current MP on held-out sample: {card['metrics']['mae']:.3f} eV/atom (n={card['metrics']['n']}; optimistic, see model card)."
    else:
        notes += "No calibration card found: uncertainty unavailable."
    return PropertyValue(
        "formation_energy_per_atom",
        round(value, 4),
        "eV/atom",
        Provenance(EvidenceKind.PREDICTED, source=f"MatGL {EFORM_MODEL}", method="M3GNet graph neural network (Chen & Ong 2022)", version=EFORM_MODEL, reference="10.1038/s43588-022-00349-3", notes=notes),
        uncertainty=sigma,
        interval=interval,
        interval_level=level if interval else None,
    )


def relax(structure, fmax: float = 0.1, steps: int = 200) -> dict:
    """Relax a structure with the universal potential.  Returns final
    structure and diagnostics; raises ModelUnavailable if the potential cannot load."""
    potential = _load(PES_MODEL)
    with _LOCK, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from matgl.ext.ase import Relaxer

        relaxer = Relaxer(potential=potential, relax_cell=True)
        t0 = time.time()
        result = relaxer.relax(structure, fmax=fmax, steps=steps)
    traj = result["trajectory"]
    n = len(structure)
    final = result["final_structure"]
    e0, e1 = float(traj.energies[0]) / n, float(traj.energies[-1]) / n
    return {
        "final_structure": final,
        "relaxation_energy": e0 - e1,
        "volume_change": final.volume / structure.volume - 1.0,
        "steps": len(traj.energies),
        "converged": len(traj.energies) < steps,
        "seconds": time.time() - t0,
        "energy_per_atom": e1,
    }


def relaxation_properties(diag: dict) -> list[PropertyValue]:
    prov = Provenance(
        EvidenceKind.PREDICTED,
        source=f"MatGL {PES_MODEL}",
        method="Cell + ionic relaxation (FIRE, fmax 0.1 eV/Å) with a universal ML potential",
        version=PES_MODEL,
        reference="Deng et al., Nat. Mach. Intell. 5, 1031 (2023)",
        notes="MatPES-PBE energies are not on the MP2020 corrected scale; only relaxation diagnostics are reported.",
    )
    return [
        PropertyValue("relaxation_energy", round(diag["relaxation_energy"], 4), "eV/atom", prov),
        PropertyValue("relaxation_volume_change", round(diag["volume_change"], 4), "fraction", prov),
        PropertyValue("relaxation_converged", bool(diag["converged"]), "", prov),
    ]


def calibrate(n: int = 600, seed: int = 11) -> dict:
    """Empirical residuals of M3GNet vs current MP formation energies."""
    from kiln.data.providers import MaterialQuery, get_provider
    from kiln.ml.datasets import load_reference

    frame, manifest = load_reference()
    frame = frame.dropna(subset=["formation_energy_per_atom"])
    frame = frame[frame["nsites"] <= 60]
    sample = frame.sample(n=min(n, len(frame)), random_state=seed)
    provider = get_provider("mp")
    ids = sample["material_id"].tolist()
    materials = []
    for i in range(0, len(ids), 100):
        materials += provider.search(MaterialQuery(material_ids=tuple(ids[i:i + 100]), limit=100))
    materials = [m for m in materials if m.structure is not None and m.numeric("formation_energy_per_atom") is not None]
    preds, _ = predict_eform([m.structure for m in materials])
    truth = np.array([m.numeric("formation_energy_per_atom") for m in materials])
    ok = np.isfinite(preds)
    res = np.abs(preds[ok] - truth[ok])
    half = len(res) // 2
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(res))
    cal, test = res[perm[:half]], res[perm[half:]]
    levels = [0.5, 0.68, 0.8, 0.9, 0.95]
    qs = {str(l): float(np.quantile(cal, min(1.0, np.ceil((len(cal) + 1) * l) / len(cal)))) for l in levels}
    coverage = {str(l): float(np.mean(test <= qs[str(l)])) for l in levels}
    card = {
        "name": f"MatGL {EFORM_MODEL}",
        "version": EFORM_MODEL,
        "target": "formation_energy_per_atom",
        "calibrated_at": utcnow(),
        "dataset": {"source": "Random sample of current MP (nsites ≤ 60)", "reference_manifest": manifest.get("sha256"), "seed": seed},
        "metrics": {
            "n": int(ok.sum()),
            "mae": round(float(res.mean()), 4),
            "median_abs_error": round(float(np.median(res)), 4),
            "rmse": round(float(np.sqrt(np.mean(res ** 2))), 4),
            "abs_residual_quantiles": {k: round(v, 4) for k, v in qs.items()},
            "test_coverage": {k: round(v, 4) for k, v in coverage.items()},
        },
        "limitations": "Many sampled materials were in M3GNet's 2019 training data, so errors on genuinely new chemistries are likely larger. Residuals include MP2020-vs-2019 correction-scheme differences. Intervals are constant-width (not input-adaptive).",
    }
    path = card_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(card, indent=2))
    return card


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["calibrate", "status"])
    parser.add_argument("--n", type=int, default=600)
    args = parser.parse_args()
    if args.command == "calibrate":
        print(json.dumps(calibrate(args.n), indent=2))
    else:
        print(json.dumps(models_status(), indent=2))
