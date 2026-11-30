"""Materials embeddings, similarity search and maps.

Two representations:

* **Composition embedding** – standardised Magpie-style descriptors projected
  onto the top principal components fitted on the full MP reference snapshot
  (~150k compositions).  Available for any formula, including structure-free
  candidates.
* **Structure embedding** – the graph readout vector of the pretrained
  M3GNet formation-energy GNN.  Captures local bonding/structure, so
  polymorphs of the same composition get different vectors.

The hybrid embedding concatenates both (each L2-normalised) when structures
are available.  Similarity is cosine similarity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from kiln.config import get_settings, log
from kiln.core.material import Material
from kiln.ml.features import featurize

N_COMPONENTS = 24


@dataclass
class CompositionSpace:
    scaler: StandardScaler
    pca: PCA
    formulas: np.ndarray
    material_ids: np.ndarray
    embeddings: np.ndarray  # (n, N_COMPONENTS), L2-normalised
    props: pd.DataFrame

    def embed(self, compositions: list[dict]) -> np.ndarray:
        x = np.vstack([featurize(c) for c in compositions])
        z = self.pca.transform(self.scaler.transform(x))
        return _l2(z)


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


def _space_path():
    return get_settings().models_dir / "embeddings" / "composition_space.joblib"


def build_composition_space() -> CompositionSpace:
    from kiln.ml.composition_model import build_training_table
    from kiln.ml.datasets import load_reference

    frame, _ = load_reference()
    table = build_training_table(frame)
    x = np.vstack([featurize(c) for c in table["comp"]])
    scaler = StandardScaler().fit(x)
    pca = PCA(n_components=N_COMPONENTS, random_state=0).fit(scaler.transform(x))
    emb = _l2(pca.transform(scaler.transform(x)))
    props = table[["reduced", "material_id", "energy_above_hull", "band_gap", "formation_energy_per_atom", "icsd_likelihood", "chemsys"]].reset_index(drop=True)
    space = CompositionSpace(scaler, pca, table["reduced"].to_numpy(), table["material_id"].to_numpy(), emb.astype(np.float32), props)
    path = _space_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(space, path, compress=3)
    log.info("Composition space: %d compositions, explained variance %.3f", len(emb), pca.explained_variance_ratio_.sum())
    return space


@lru_cache(maxsize=1)
def composition_space() -> CompositionSpace | None:
    path = _space_path()
    if path.exists():
        return joblib.load(path)
    try:
        return build_composition_space()
    except FileNotFoundError:
        return None


def material_embeddings(materials: list[Material], use_structure: bool = True) -> tuple[np.ndarray, str]:
    """Hybrid embedding matrix for a candidate set and a description of what was used."""
    space = composition_space()
    if space is None:
        raise RuntimeError("Composition space unavailable: build the reference dataset first.")
    comp = space.embed([m.composition for m in materials])
    if not use_structure or not all(m.structure is not None for m in materials):
        return comp, "composition embedding (Magpie descriptors → PCA-24)"
    try:
        from kiln.ml.structure_model import predict_eform

        _, struct = predict_eform([m.structure for m in materials])
        if struct.size == 0 or not np.all(np.isfinite(struct)):
            return comp, "composition embedding (structure embedding failed for some candidates)"
        struct = _l2(StandardScaler().fit_transform(struct)) if len(materials) > 2 else _l2(struct)
        return np.hstack([comp, struct]) / np.sqrt(2), "hybrid embedding (composition PCA-24 ⊕ M3GNet graph readout)"
    except Exception as error:
        log.warning("Structure embeddings unavailable: %s", error)
        return comp, "composition embedding (structure model unavailable)"


@dataclass
class Neighbor:
    formula: str
    material_id: str
    similarity: float
    energy_above_hull: float | None
    band_gap: float | None
    icsd: bool | None


def similar_compositions(composition: dict, k: int = 25, exclude_formula: str | None = None, filter_fn=None) -> list[Neighbor]:
    """Nearest neighbours of a composition across all MP ground-state compositions."""
    space = composition_space()
    if space is None:
        return []
    q = space.embed([composition])[0]
    sims = space.embeddings @ q
    order = np.argsort(-sims)
    out: list[Neighbor] = []
    for i in order:
        f = str(space.formulas[i])
        if exclude_formula and f == exclude_formula:
            continue
        row = space.props.iloc[i]
        nb = Neighbor(f, str(space.material_ids[i]), float(sims[i]),
                      None if pd.isna(row.energy_above_hull) else float(row.energy_above_hull),
                      None if pd.isna(row.band_gap) else float(row.band_gap), bool(row.icsd_likelihood))
        if filter_fn is not None and not filter_fn(nb):
            continue
        out.append(nb)
        if len(out) >= k:
            break
    return out


def project_2d(emb: np.ndarray, method: str = "pca", seed: int = 0) -> np.ndarray:
    if len(emb) < 3:
        return np.zeros((len(emb), 2))
    if method == "tsne" and len(emb) >= 10:
        from sklearn.manifold import TSNE

        return TSNE(n_components=2, perplexity=min(30, max(5, len(emb) // 4)), random_state=seed, init="pca").fit_transform(emb)
    return PCA(n_components=2, random_state=seed).fit_transform(emb)


def cluster(emb: np.ndarray, n_clusters: int | None = None, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans

    n = len(emb)
    if n < 4:
        return np.zeros(n, dtype=int)
    k = n_clusters or int(np.clip(round(np.sqrt(n / 2)), 2, 12))
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(emb)


def background_map(n: int = 6000, seed: int = 0) -> pd.DataFrame | None:
    """A PCA map of a random sample of MP compositions (context layer for the discovery map)."""
    space = composition_space()
    if space is None:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(space.embeddings), size=min(n, len(space.embeddings)), replace=False)
    xy = space.embeddings[idx][:, :2]
    df = space.props.iloc[idx].copy()
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    return df


def space_xy(compositions: list[dict]) -> np.ndarray:
    """Coordinates in the reference PCA plane (first two components)."""
    space = composition_space()
    return space.embed(compositions)[:, :2]


if __name__ == "__main__":
    from kiln.ml import embeddings as _emb  # pickle under the importable module path

    s = _emb.build_composition_space()
    print(json.dumps({"n": len(s.embeddings), "explained_variance": float(s.pca.explained_variance_ratio_.sum())}))
