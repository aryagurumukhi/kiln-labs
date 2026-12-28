# Kiln Labs

**A validation and intelligence layer for computational materials discovery.**
Kiln takes candidate materials, either retrieved from open databases or produced by your own generative pipeline, and evaluates them against application-specific scientific, economic and feasibility constraints. It then ranks them with explicit uncertainty and recommends which ones to test next.

Every number in Kiln carries its provenance. Database values, Kiln calculations, ML predictions, heuristics and reference data are labelled and kept separate. Nothing is ever shown as experimental unless it is.

---

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add MP_API_KEY (required)
```

One-time data and model setup (about 15 minutes, all reproducible):

```bash
python -m kiln.ml.datasets                    # ~150k MP summary records → data/reference (+ manifest with sha256)
python -m kiln.ml.composition_model           # train composition ensembles + conformal calibration → models/composition
python -m kiln.ml.embeddings                  # composition embedding space for similarity search and maps
python -m kiln.ml.structure_model calibrate   # empirical error card for pretrained M3GNet
```

Run the app: double-click `start.command` in Finder, or

```bash
streamlit run app.py
```

Type a goal under **New study**, press **Run study**, then download the client report from **Results**.

Headless (for generative pipelines):

```bash
python -m kiln.cli screen --request "stable earth-abundant HER catalysts" --out her.csv --report her.md
python -m kiln.cli screen --application oer_alkaline --upload generated/*.cif --no-db
```

Tests (offline, ~5 s):

```bash
python -m pytest -q
```

### Configuration

| Variable | Required | Purpose |
|---|---|---|
| `MP_API_KEY` | yes | Materials Project access |
| `ANTHROPIC_API_KEY` | no | LLM interpretation of requests and the tool-using research assistant (defaults to `claude-opus-5-5`, override with `KILN_ANTHROPIC_MODEL`). Without it, Kiln uses its deterministic rule-based parser and assistant. |
| `OPENALEX_API_KEY` | no | Dedicated literature budget. The anonymous OpenAlex budget is shared per IP and allows only about 100 filtered searches a day. |
| `KILN_DATA_DIR` | no | Cache, SQLite store and reference data location (default `./data`) |

Keys can go in `.env` or `.streamlit/secrets.toml`; both are git-ignored.

---

## Physics gate

`kiln/science/validation.py` tests every generated material. A failed or uncomputed check keeps it out of the ranking.

| Check | Test |
|---|---|
| Charge balance | Oxidation states sum to zero (ionic compounds) |
| Atom spacing | Shortest contact against ionic or covalent radii |
| Chemical bonding | Global instability index from bond-valence sums |
| Forces at rest | Residual force, stress and volume change after a tight relaxation |
| Energy stability | Distance above the convex hull from two models (M3GNet and CHGNet), candidate and rivals on the same model |
| Vibrational stability | Symmetry-reduced finite-displacement phonons at supercell-commensurate wave vectors; imaginary modes are followed to see whether the crystal gains energy by distorting |
| Mechanical stability | Relaxed-ion elastic tensor is positive definite |

Measure it with `python scripts/benchmark/physics_gate.py`, then `--merge`. Results are stored in `models/physics_gate/benchmark.json` and shown in the app. On 2026-12-28, 34 of 36 real compounds were not rejected (17 with no flags; CoO and CuO were wrongly rejected), and none of 13 unstable structures passed (11 rejected, 2 sent to review).

No software can guarantee a material obeys all of physics. The gate uses ML potentials, not DFT, and does not cover magnetism, finite temperature, defects or synthesis.

---

## What it does

| Workspace | Capabilities |
|---|---|
| **New study** | One goal, one button: screens known materials, designs new ones, runs the physics gate. |
| **Results** | New materials with their seven physics checks, 3D structure, CIF download, ruled-out designs with reasons, and a self-contained client report (HTML, prints to PDF). |
| **Custom screen** | Natural-language objective → editable screening spec (application profile, element rules, operating pH and potential, weighted criteria, seed chemical systems). Requirements that can't be evaluated are listed explicitly. Supports uploads of CIF, POSCAR, extended XYZ, ZIP or formula CSV. |
| **Analyze** | Ranked table with per-criterion desirabilities, 5–95% score intervals, P(top-k), weight robustness, Pareto fronts, live re-weighting, radar and table comparison, pipeline audit (stages, rejections, data-quality flags), CSV, JSON and Markdown export. |
| **Material profile** | Interactive 3Dmol.js crystal viewer built from the record's lattice and fractional coordinates (supercells, bonds, periodic images, atom inspection), lattice and Wyckoff tables, CrystalNN coordination, simulated XRD, CIF download, evidence tables grouped by evidence kind, feasibility ledger, constrained similar-material search, literature, on-demand M3GNet and CHGNet. |
| **Intelligence** | Model cards with held-out metrics and calibration plots, a global composition-space map with run overlay, an embedding map with clusters, next-experiment batch planning, and similarity search. |
| **Research assistant** | Claude tool-use agent restricted to Kiln data, literature and similarity tools; rule-based fallback otherwise. |
| **Saved studies** | SQLite persistence of runs, projects and candidate collections; the last run auto-restores. |

### Application profiles

Alkaline OER, HER, intercalation cathodes (Li, Na, K, Mg…), solid electrolytes, PV absorbers, photocatalytic water splitting, thermoelectrics, sensible-heat thermal storage, high-temperature ceramics, and a general profile. Each profile defines:
- its own retrieval strategy and seed chemical systems, with rationale;
- hard constraints;
- weighted criteria, each with a cited rationale;
- the properties that matter but **aren't available**, and how to obtain them.

---

## Architecture

```
kiln/
  config.py              env/.env/secrets → Settings (no secrets logged)
  core/                  Material (provider-agnostic), PropertyValue + Provenance + EvidenceKind
  data/
    providers/           MaterialsProject (mp-api), OPTIMADE (Alexandria, OQMD), common query model
    normalize.py         validation, symmetry completion, charge balance, cross-source dedup
    elements.py          prices, HHI, crustal abundance, EU CRM 2023, hazard flags (cited)
    uploads.py           CIF/POSCAR/XYZ/ZIP/CSV candidate ingestion
    literature.py        OpenAlex (+ budget circuit breaker) with Crossref fallback
    cache.py, store.py   SQLite request cache (TTL) and project/run persistence
  science/
    physics.py           Debye T, Clarke κ_min, Butler–Ginley band edges
    thermo.py            model-consistent convex hulls, Pourbaix decomposition energy
    structure.py         sites/coordination, display atoms/bonds, XRD
  screening/
    criteria.py          Derringer desirabilities, constraints, Pareto sorting
    applications.py      application profiles
    feasibility.py       known / indirect / unresolved synthesis evidence ledger
    engine.py            7-stage pipeline, Monte Carlo uncertainty, Dirichlet sensitivity
  ml/
    features.py          Magpie-style composition descriptors
    datasets.py          reproducible MP snapshot + manifest
    composition_model.py GBM ensembles + normalised split-conformal intervals
    structure_model.py   MatGL M3GNet (E_f + embeddings), CHGNet relaxation, calibration
    embeddings.py        composition space (104k), hybrid embeddings, maps, clustering
    active.py            batch experiment selection (UCB + diversity + feasibility)
  assistant/             NL parser (rules / Claude), grounded chat, deterministic reports
  ui/                    Streamlit helpers, 3Dmol viewer
app.py, app_pages/       Streamlit multipage UI
```

The scientific core has no Streamlit dependency. It is importable, tested, and drives both the UI and the CLI, so a FastAPI service can wrap it later without changes.

See [docs/DEVLOG.md](docs/DEVLOG.md) for decisions, measured results, limitations and the roadmap.
