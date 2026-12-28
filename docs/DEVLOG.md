# Kiln Labs: development log

## 2026-11-29 · Platform MVP (branch `feat/platform-mvp`)

### 1. Audit of the starting prototype

| Area | Finding |
|---|---|
| Structure | ~1.3k lines: a Streamlit app with two pages (`discovery`, `material_detail`) and `kiln/{materials,research,visualization}.py`. 13 passing tests. Nothing committed yet. |
| MP integration | `mp-api` summary search with good error mapping (429, 401/403, 5xx). Single provider; no caching beyond `st.cache_data`; no normalisation layer. |
| Secrets | `MP_API_KEY` in `.streamlit/secrets.toml` (git-ignored). `.venv/` was **not** ignored (fixed). |
| Scoring | A single weighted heuristic (composition match, hull, gap window). Not application-specific, no uncertainty, no missing-data handling. |
| NL parsing | Regex keywords mapped to five applications. Honest notes, but no element rules or emphasis. |
| Visualisation | Plotly scatter of sites plus cell edges. Accurate positions, but no bonds, supercells, symmetry or inspection. |
| Integrity | Good instincts, already present: labelled DFT proxies and no fabricated values. Kept and generalised into the provenance model. |

The original modules and their tests are kept (`kiln/materials.py` etc.). The two superseded pages moved to `legacy/app_pages/`.

### 2. Architecture decisions

- **Kept Streamlit for the UI** and put all science in a framework-free `kiln` package. The UI, CLI and tests share one core, and a FastAPI layer can be added later without moving any logic. A React/Next rewrite would have spent the build on plumbing rather than science.
- **Provenance-first data model.** Every value is a `PropertyValue(kind, source, method, version, uncertainty, interval)`. `Material.with_properties` refuses to let a prediction overwrite database or experimental evidence; predictions are stored as alternates.
- **Second provider via OPTIMADE** rather than bespoke clients. Alexandria (about 4.5M PBE entries, many hypothetical) works. OQMD's endpoint timed out during the build; it is configured, and its failures are reported rather than hidden.
- **SQLite** for the request cache and for persistence. No external services are needed. The schema is JSON-payload based so it can move to Postgres later.

### 3. Machine learning: what was evaluated and what was chosen

| Option | Outcome |
|---|---|
| MatGL M3GNet-Eform-MP-2019.4.1 | **Integrated.** Formation energy from structure, plus readout embeddings. Calibrated against current MP on 600 random held-out materials: MAE 0.075 eV/atom (median 0.037); 90% half-width ±0.168; held-out coverage 88%. Systematic offsets for some transition-metal oxides (NiO +0.29, Cr₂O₃ +0.13), caused by MP2020 correction changes. |
| CHGNet-PES-MatPES-PBE | **Integrated** for relaxing uploaded structures. Relaxation energy and volume change flag inputs far from a local minimum. |
| MEGNet band gap, legacy MatGL names | Not in the MatGL 4.x registry. |
| ALIGNN / DGL-based models | DGL has no wheel for Python 3.15. |
| **Kiln composition models (trained here)** | Ground-state targets per reduced formula from 154,377 MP records (104,733 compositions); 89 Magpie-style descriptors; 4-member subbagged HistGradientBoosting ensembles; split grouped by **chemical system** (conservative); normalised split-conformal intervals; isotonic calibration for the classifier. |

Held-out results (test set made of chemical systems never seen in training):

| Target | MAE | R² | Baseline MAE | 90% coverage |
|---|---|---|---|---|
| Formation energy (eV/atom) | 0.155 | 0.94 | 1.007 | 90.3% |
| Energy above hull (eV/atom) | 0.119 | 0.56 | 0.192 | 89.3% |
| Band gap, PBE (eV) | 0.440 | 0.77 | 1.244 | 90.1% |
| ICSD-match likelihood | ROC-AUC 0.91, PR-AUC 0.86, Brier 0.119 | | | |

The composition-only hull model is weak (R² 0.56), which matches Bartel et al. (2020). Its model card says to use it only as a coarse filter.

**Model-consistent hull (key fix).** The first version placed M3GNet candidate energies on the MP2020 hull, and that rejected experimentally stable rocksalt NiO at 0.29 eV/atom above the hull. Kiln now re-evaluates near-hull MP competing phases with the same model, so systematic offsets cancel. NiO now sits on the hull, and a 12%-strained NiO is correctly placed about 1 eV/atom above it.

### 4. Screening engine

- Derringer–Suich desirabilities, aggregated by a weighted geometric mean (non-compensatory: one very poor criterion pulls a candidate down). A missing-evidence penalty is applied as score × (1 − λ(1 − coverage)).
- **Uncertainty:** Monte Carlo propagation (default 300 samples) using model-reported σ for predictions and **explicit, user-editable** σ assumptions for database values. Outputs are 5–95% score intervals and P(top-k).
- **Robustness:** 200 Dirichlet weight perturbations per run; reports how often each candidate stays in the top k.
- **Pareto fronts** over performance, stability and economics category scores.
- **Consistency check:** database values outside the ML model's 95% interval are flagged, never altered. It catches database artifacts, but only where the model is confident. Hematite's 0 eV MP gap isn't flagged because the model's own interval includes 0.
- **Pourbaix refinement** for the shortlist at operating pH and potential. MP entries with ≤ 3 non-O/H elements are fetched in parallel and cached.
- **Feasibility ledger** (known / indirect / unresolved) → ordinal tier. Thermodynamic stability is never treated as synthesisability.
- **Next-experiment batches:** UCB plus a diversity penalty, using similarity rescaled to the pool, and the same formula is never picked twice. Each pick carries its reason. Tested on the OER run: the batch now spans Fe, Mn, Co, Ni and perovskite families instead of four MnO₂ polymorphs.

### 5. External services: status at build time

| Service | Status |
|---|---|
| Materials Project | ✅ summary, insertion electrodes, Pourbaix (needs `mp-api[contribs]`) |
| Alexandria OPTIMADE | ✅ |
| OQMD OPTIMADE | ⚠ timed out during the build; failures are reported in the stage warnings |
| OpenAlex | ⚠ now budgeted. The anonymous per-IP daily budget (about 100 filtered searches) ran out during testing. Kiln has a circuit breaker, supports an API key, limits queries to the shortlist, and falls back to Crossref for paper lists. |
| Crossref | ✅ fallback (title-matched) |
| Catalysis-Hub GraphQL | ❌ HTTP 405. Adsorption-energy descriptors stay explicitly unavailable. |
| Anthropic API | Not configured in this environment. The rule-based parser and assistant are the default; the Claude paths are written against the SDK and fall back on any error. **Not exercised end to end here.** |

### 6. Verified

- 32 offline tests: providers (mocked), normalisation, deduplication, validation, uploads, physics against MgO and Al₂O₃ references, coordination, desirabilities, Pareto sorting, the full pipeline, hard constraints, parser, store round trip, and Streamlit page smoke tests.
- Live: a 400-candidate alkaline OER run (MP + Pourbaix) takes about 25 s with warm caches (about 3 min cold). Discover → Analyze → material profile with the 3D viewer → next-experiment planning was clicked through in the browser.
- Physics sanity checks: Al₂O₃ Clarke κ_min 2.59 W/m·K (literature ≈ 2.7); Debye temperature 926 K (exp. ≈ 1047 K; the PBE softening is expected); corundum coordination Al CN 6 and O CN 4.

### 7. Known limitations and technical debt

- **No activity descriptors** for catalysis (ΔG_H*, OER overpotential), no ionic conductivity, no optical absorption or SLME, no Seebeck coefficient. Profiles list each one, with how to obtain it.
- Element prices are dated (~2013) pure-element prices and are scored on a log scale only. Crustal abundances were transcribed from the CRC Handbook and should be verified before publication use.
- The hull from the composition model is coarse. M3GNet hulls exclude polymorph-specific magnetism and U-value subtleties.
- The ICSD-likelihood classifier learns from positive-unlabelled data with MP's coverage bias. Despite a ROC-AUC of 0.91, it gives low scores to famous compounds in crowded chemical systems (LiCoO₂ 0.06, Fe₂O₃ 0.21). The feasibility ledger marks it as superseded whenever a direct ICSD match exists. Fix: per-system normalisation or structure-aware PU learning.
- Literature matching is textual and polymorph-agnostic.
- The Streamlit session holds the full run object. Runs of 10k+ candidates will need pagination and server-side caching.
- Model binaries (`models/**/*.joblib`) are git-ignored and regenerated by the scripts; model cards are committed.

### 8. Roadmap (ordered by value)

1. **Activity descriptors:** universal-potential adsorption energies on low-index slabs (OC22/MatGL-based) for HER/OER, validated against Catalysis-Hub once it is reachable.
2. **Ion transport:** CHGNet NEB/AIMD diffusivity ranking for cathodes and solid electrolytes.
3. **Synthesis-recipe evidence:** integrate text-mined synthesis datasets (Kononova et al. 2019) to give precursors and temperatures in the feasibility ledger.
4. **FastAPI service and job queue** for 10k–100k-candidate batch screening from generative models.
5. **Closed-loop active learning:** ingest experimental outcomes into project data, then update a GP/ensemble surrogate over Kiln scores.
6. **HSE/GW-corrected band gaps** via an experimental-gap model (Zhuo et al. 2018 data).

## 2026-12-19 · Light theme, demo video, explainer

- **Light white/green theme** for the app (`.streamlit/config.toml`, Inter + JetBrains Mono); hard-coded dark/orange colours in Analyze, Intelligence, Material profile and the 3D viewer replaced with greens.
- **3D viewer palette option**: "Kiln" greens (metals dark, anions light) by default, standard CPK colours one click away.
- **Bug fixes found while recording the demo**:
  - *Interpret request* was disabled until Streamlit committed the text box on blur, so the first click after typing was swallowed. The button is now always enabled and asks for a description if the box is empty.
  - The Discover page is the default page, so Streamlit serves it at `/`; `/discover` shows "Page not found". Links inside the app were unaffected; the demo recorder uses `/`.
- **Walkthrough video tooling** (`scripts/demo/`): `record.py` drives the live app with Playwright and the local Chrome to capture frames of each step; `compose.py` adds macOS `say` narration, code panels rendered from the real source files and chapter UI, and encodes a 1080p MP4 (imageio-ffmpeg). `docs/demo/index.html` is the player page. The rendered MP4 lives in `data/demo/` (git-ignored).
- **Explainer** (`docs/explainer/index.html`) reworked into a software data-flow board with a "Detail A" SrTiO₃ perovskite (mp-5229) close-up.
- **Walkthrough v2**: no narration. `record.py` now drives a tracked pointer (moves, clicks, typing, drags); `compose.py` draws a macOS-style cursor, click ripples and a cursor-following auto-zoom, with short title cards in the pitch-deck style (green→cream gradient, serif + tight grotesk, real wordmark in `assets/kiln-wordmark.png`, now also the app's sidebar logo via `st.logo`).

## 2026-12-19 · Walkthrough v3 and Schrödinger-style viewer
- Structure viewer rebuilt on three.js: PBR spheres, soft contact shadows, studio lighting, controls tucked into a View popover; crystallography moved to an expander.
- Material page header cut to one metrics row; Analyze shows 8 core ranking columns (rest behind "Show every criterion", filters in a popover); Discover workflow editor and uploads collapsed.
- Walkthrough: CAD-style client scene with the brief (`scripts/demo/client_scene.html`), original synthesised ambient score with click ticks (`scripts/demo/music.py`), one-family Helvetica Neue cards, 62 s total.

## 2026-12-19 · Generative design step
- `kiln/design/`: proposes new crystals from a run's leaders by charge-preserving cation substitution (Hautier et al. 2011 substitution probabilities), matches every proposal against Materials Project (matches are reported as rediscoveries), then tests the rest with the engine's own CHGNet relaxation, M3GNet energy, model-consistent hull, feasibility, gates and scoring.
- New **Design** page; designed records are `kiln:kd-…`, flagged "New · designed by Kiln · predicted" on the profile and as an origin column in Analyze.
- First run on the OER brief: 26 proposed, 14 already known, 12 tested, 7 pass; best is Mn5CoO8 (Co on half the Mn²⁺ sites of hausmannite), predicted on the hull. Hypothetical until DFT and synthesis.
- Walkthrough re-cut around invention (72 s).

## 2026-12-28 · Physics gate and guided studies
- `kiln/science/lattice.py`: phonon and elastic solvers (phonopy has no wheel for Python 3.15). Phonons agree with ASE's reference implementation to 1e-5 THz on EMT metals.
- `kiln/science/validation.py`: seven checks; failed or uncomputed checks reject a design. Generated materials are ranked only after the gate.
- CHGNet is not smooth at very small steps (its angle term has a cusp at 180°): MgO C44 went 33 → 58 → 72 GPa as strain rose from 0.25% to 1%. Steps are therefore 2% strain and 0.06 Å. Moduli still read low (MgO C44 about 80 against 156 GPa measured), so only the sign is judged.
- An imaginary mode rejects a design only if following it lowers the energy by more than 5 meV/atom; otherwise it goes to review.
- Generator: half-site orderings are chosen by energy, novelty also covers Alexandria, outages are reported.
- UI: New study → Results → client report; older pages moved under Advanced. `start.command` launches the app.
- Fixed `.gitignore`: `data/` also matched the `kiln/data` package, which was therefore never committed.
