"""Natural-language request → editable :class:`ScreeningSpec`.

Two interchangeable back-ends produce the *same* structured intent:

* **Rule-based ontology parser** (always available, deterministic, tested).
* **Claude parser** (when ``ANTHROPIC_API_KEY`` is configured): Claude maps the
  request onto a JSON schema restricted to Kiln's real application profiles,
  element symbols and adjustable knobs.  The model never supplies property
  values – only intent – and its output is validated before use.  Any
  requirement it cannot map is returned in ``unmapped`` and shown to the user.

Either way the user reviews and edits the resulting spec before it runs.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, Field, ValidationError
from pymatgen.core import Element

from kiln.config import get_settings, log
from kiln.screening.applications import PROFILES, get_profile
from kiln.screening.engine import ScreeningSpec

NOBLE = ("Pt", "Pd", "Ir", "Ru", "Rh", "Os", "Au", "Ag", "Re")
RARE_EARTHS = ("La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Sc", "Y")
NAME_TO_SYMBOL = {}
for _z in range(1, 95):
    _el = Element.from_Z(_z)
    NAME_TO_SYMBOL[_el.long_name.lower()] = _el.symbol
NAME_TO_SYMBOL.update({"aluminium": "Al", "sulphur": "S", "caesium": "Cs"})


class Intent(BaseModel):
    """Structured intent extracted from a request (both parsers fill this)."""

    application: str = Field(description="One of the Kiln application profile ids.")
    include_elements: list[str] = Field(default_factory=list, description="Element symbols every candidate must contain.")
    exclude_elements: list[str] = Field(default_factory=list, description="Element symbols no candidate may contain.")
    max_elements: int | None = None
    max_energy_above_hull: float | None = Field(default=None, description="Retrieval cutoff in eV/atom, only if the user implies a stability strictness.")
    exclude_hazardous: bool = False
    working_ion: str | None = None
    ph: float | None = None
    emphasis: dict[str, Literal["low", "normal", "high", "off"]] = Field(default_factory=dict, description="Criterion id → relative emphasis.")
    favour_unexplored: bool = False
    notes: list[str] = Field(default_factory=list, description="How each part of the request was interpreted.")
    unmapped: list[str] = Field(default_factory=list, description="Requirements that cannot be evaluated with available Kiln data.")


EMPHASIS_FACTOR = {"off": 0.0, "low": 0.5, "normal": 1.0, "high": 2.0}


# --------------------------------------------------------------------- rules

def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text) is not None


def detect_application(text: str) -> tuple[str, str]:
    t = text.lower()
    rules = [
        (r"solid[- ]state electrolyte|solid electrolyte|superionic|ionic conductor", "solid_electrolyte", "Solid-electrolyte language."),
        (r"photocatal|photoelectro|\bpec\b|photoanode|photocathode|solar[- ]driven water|solar water splitting|solar fuel", "photocatalyst", "Photo(electro)catalysis language."),
        (r"oxygen evolution|\boer\b|water oxidation|anode catalyst", "oer_alkaline", "Oxygen-evolution language."),
        (r"hydrogen evolution|\bher\b|cathode catalyst", "her", "Hydrogen-evolution language."),
        (r"electrolys|electrolyz|electrolyser|water splitting|hydrogen production|green hydrogen", "oer_alkaline",
         "Water-electrolysis catalyst request: mapped to the oxygen-evolution (anode) profile because OER is the kinetic and stability bottleneck in alkaline electrolysis; switch to the HER profile for cathodes."),
        (r"cathode|intercalation|li-ion|lithium[- ]ion|na-ion|sodium[- ]ion|batter", "battery_cathode", "Battery-electrode language."),
        (r"thermoelectric|seebeck|\bzt\b|peltier|waste heat", "thermoelectric", "Thermoelectric language."),
        (r"thermal barrier|refractory|turbine|high[- ]temperature ceramic", "high_temperature", "High-temperature ceramic language."),
        (r"thermal (energy )?storage|heat storage|phase[- ]change|\bpcm\b|sensible heat", "thermal_storage", "Thermal-storage language."),
        (r"solar|photovoltaic|\bpv\b|absorber|perovskite", "pv_absorber", "Photovoltaic language."),
    ]
    for pattern, app, note in rules:
        if _has(t, pattern):
            return app, note
    return "general", "No specific application recognised; using the general stability-first profile."


def _elements_from_phrase(phrase: str) -> list[str]:
    out = []
    for token in re.split(r"[\s,/;]+|\band\b|\bor\b", phrase):
        token = token.strip(" .()-").lower()
        if not token:
            continue
        sym = NAME_TO_SYMBOL.get(token)
        if sym is None and 1 <= len(token) <= 2:
            cand = token.capitalize()
            try:
                Element(cand)
                sym = cand
            except ValueError:
                sym = None
        if sym and sym not in out:
            out.append(sym)
    return out


def rule_parse(text: str) -> Intent:
    t = text.lower()
    app, app_note = detect_application(text)
    notes = [app_note]
    unmapped: list[str] = []
    include: list[str] = []
    exclude: list[str] = []
    emphasis: dict[str, str] = {}
    intent = Intent(application=app)

    # Element exclusions: "cobalt-free", "without Co", "no lead", "avoid Pt".
    for m in re.finditer(r"\b([a-z]+)[- ]free\b", t):
        word = m.group(1)
        if word in ("noble", "precious", "pgm"):
            exclude += NOBLE
            notes.append("Noble/precious-metal-free: excluding Pt-group metals, Au, Ag and Re.")
        elif word in ("rare", "earth"):
            exclude += RARE_EARTHS
            notes.append("Rare-earth-free: excluding lanthanides, Sc and Y.")
        elif word in NAME_TO_SYMBOL:
            exclude.append(NAME_TO_SYMBOL[word])
        elif word.capitalize() in {e.symbol for e in Element}:
            exclude.append(word.capitalize())
    if _has(t, r"rare[- ]earth[- ]free"):
        exclude += RARE_EARTHS
    for m in re.finditer(r"\b(?:without|avoid(?:ing)?|exclud(?:e|ing)|no)\s+([a-z ,]+?)(?:[.;]|$| for | that | which | with )", t):
        exclude += _elements_from_phrase(m.group(1))
    # Inclusions: "containing Ni and Fe", "Ni-based", "based on nickel".
    for m in re.finditer(r"\b(?:containing|contain|with|based on|including)\s+([a-z ,/-]+?)(?:[.;]|$| for | that | which | and good| and low| and high)", text, flags=re.IGNORECASE):
        found = [e for e in _elements_from_phrase(m.group(1)) if e not in exclude]
        if found and len(found) <= 4:
            include += found
    for m in re.finditer(r"\b([A-Z][a-z]?(?:-[A-Z][a-z]?)*)-based\b", text):
        include += [p for p in m.group(1).split("-") if p not in exclude]
    include = [e for e in dict.fromkeys(include) if e not in exclude]
    exclude = list(dict.fromkeys(exclude))
    if include:
        notes.append(f"Candidates must contain {', '.join(include)} (profile seed systems are then not used).")
    if exclude and len(exclude) <= 20:
        notes.append(f"Excluding {', '.join(exclude)}.")

    if _has(t, r"non[- ]?toxic|low[- ]toxicity|benign|lead[- ]free|safe"):
        intent.exclude_hazardous = True
        emphasis["hazard"] = "high"
        notes.append("Toxicity requirement: hazard-flagged elements (Pb, Cd, Hg, As, Tl, Be, Cr, Se, Sb) are excluded. Compound-specific toxicity is not assessed.")
    if _has(t, r"earth[- ]abundant|abundan|scarc|critical"):
        emphasis["abundance"] = "high"
        emphasis["critical"] = "high"
        emphasis["supply"] = "high"
        notes.append("Abundance emphasis: crustal-abundance, critical-element and supply-concentration criteria weighted ×2.")
    if _has(t, r"low[- ]cost|cheap|inexpensive|afford|cost[- ]effective|low material cost"):
        emphasis["cost"] = "high"
        notes.append("Cost emphasis: raw-element cost weighted ×2 (pure-element prices; processing excluded).")
    if _has(t, r"very stable|highly stable|robust|durab|long[- ]term"):
        emphasis["stability_hull"] = "high"
        emphasis["pourbaix"] = "high"
        intent.max_energy_above_hull = 0.05
        notes.append("Strong stability language: hull cutoff 0.05 eV/atom and stability criteria weighted ×2.")
    elif _has(t, r"\bstable\b|stability"):
        emphasis["stability_hull"] = "high"
        notes.append("Stability language: thermodynamic-stability criterion weighted ×2 (a computed proxy, not operating durability).")
    if _has(t, r"metastable|kinetic"):
        intent.max_energy_above_hull = 0.2
        notes.append("Metastable phases allowed up to 0.2 eV/atom.")
    if _has(t, r"conductiv|metallic"):
        emphasis["conductivity"] = "high"
        notes.append("Conductivity language: band-gap conduction proxy weighted ×2 (not a measured conductivity).")
    if _has(t, r"unexplored|under[- ]?investigated|novel|new materials|overlooked|not well studied"):
        intent.favour_unexplored = True
        emphasis["precedent"] = "off"
        notes.append("Novelty requested: research-precedent criterion switched off so well-studied materials are not favoured.")
    if _has(t, r"\bbinary\b"):
        intent.max_elements = 2
    elif _has(t, r"\bternary\b"):
        intent.max_elements = 3
    elif _has(t, r"\bquaternary\b"):
        intent.max_elements = 4
    if intent.max_elements:
        notes.append(f"Limited to ≤ {intent.max_elements} elements.")

    if _has(t, r"alkaline|basic|\bkoh\b|\bnaoh\b|\baem\b"):
        intent.ph = 14.0
        notes.append("Alkaline conditions: Pourbaix stability evaluated at pH 14.")
    elif _has(t, r"acidic|\bpem\b|h2so4|proton exchange"):
        intent.ph = 0.0
        notes.append("Acidic conditions: Pourbaix stability evaluated at pH 0.")
    elif _has(t, r"neutral|seawater|phosphate buffer"):
        intent.ph = 7.0
        notes.append("Near-neutral conditions: Pourbaix stability evaluated at pH 7.")

    if intent.ph is not None and emphasis.get("stability_hull") == "high":
        emphasis["pourbaix"] = "high"
        notes.append("Stability under operating conditions: electrochemical (Pourbaix) stability weighted ×2.")

    ions = {"sodium": "Na", "na-ion": "Na", "potassium": "K", "k-ion": "K", "magnesium": "Mg", "mg-ion": "Mg", "zinc": "Zn", "calcium": "Ca"}
    for word, ion in ions.items():
        if word in t and app in ("battery_cathode", "solid_electrolyte"):
            intent.working_ion = ion
            notes.append(f"Working ion: {ion}.")
            break

    if _has(t, r"catalytic activity|activity|overpotential|tafel|turnover"):
        unmapped.append("Catalytic activity / overpotential: no activity descriptor (e.g. adsorption free energies) is available from the integrated databases. Ranking uses stability, conduction, economics and synthesis evidence; activity must be assessed separately.")
    if _has(t, r"ionic conductivity|diffusion"):
        unmapped.append("Ionic conductivity / diffusion barriers require NEB or AIMD calculations; not available in screening data.")
    if _has(t, r"efficien|absorption|mobility"):
        if app in ("pv_absorber", "photocatalyst"):
            unmapped.append("Optical absorption / carrier mobility / device efficiency are not available; band gap, gap directness and dielectric screening are used as proxies.")
    if _has(t, r"cycle life|cycling|capacity retention"):
        unmapped.append("Cycle life cannot be computed; the volume-change criterion is the closest available proxy.")
    if _has(t, r"selectiv"):
        unmapped.append("Selectivity is not evaluable from bulk properties.")

    intent.include_elements = include
    intent.exclude_elements = exclude
    intent.emphasis = emphasis
    intent.notes = notes
    intent.unmapped = unmapped
    return intent


# ------------------------------------------------------------------- Claude

def _llm_system_prompt() -> str:
    profiles = "\n".join(f"- {p.id}: {p.name} — {p.description} Criteria ids: {', '.join(c.id for c in p.criteria)}." for p in PROFILES.values())
    return (
        "You translate materials-discovery requests into a screening intent for Kiln Labs. "
        "Map the request onto exactly one application profile id from this list:\n"
        f"{profiles}\n\n"
        "Rules: use element symbols only. Only use criterion ids that exist in the chosen profile for `emphasis`. "
        "Never invent property values, thresholds the user did not imply, or literature. "
        "Put every requirement that the listed criteria cannot evaluate (e.g. catalytic activity, ionic conductivity, cycle life) in `unmapped`, explaining why. "
        "Write one short note per interpreted requirement in `notes`."
    )


def llm_parse(text: str) -> Intent:
    import anthropic

    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    schema = Intent.model_json_schema()
    response = client.beta.messages.create(
        model=settings.anthropic_model,
        max_tokens=4000,
        system=_llm_system_prompt(),
        messages=[{"role": "user", "content": text}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _strict(schema)}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("The language model declined to interpret this request.")
    raw = next(b.text for b in response.content if b.type == "text")
    intent = Intent.model_validate(json.loads(raw))
    if intent.application not in PROFILES:
        raise ValueError(f"Unknown application {intent.application!r}")
    valid_symbols = {e.symbol for e in Element}
    intent.include_elements = [e for e in intent.include_elements if e in valid_symbols]
    intent.exclude_elements = [e for e in intent.exclude_elements if e in valid_symbols]
    ids = {c.id for c in get_profile(intent.application).criteria}
    intent.emphasis = {k: v for k, v in intent.emphasis.items() if k in ids}
    return intent


def _strict(schema: dict) -> dict:
    """Make a pydantic JSON schema acceptable to structured outputs (all
    properties required, no additional properties)."""
    def fix(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
    schema = json.loads(json.dumps(schema))
    # Represent emphasis as a fixed list of {criterion, level} pairs for strict mode.
    schema["properties"]["emphasis"] = {
        "type": "array",
        "items": {"type": "object", "properties": {"criterion": {"type": "string"}, "level": {"type": "string", "enum": ["low", "normal", "high", "off"]}}},
    }
    fix(schema)
    return schema


# --------------------------------------------------------------- assembly

def intent_to_spec(intent: Intent, objective: str, parser: str) -> ScreeningSpec:
    profile = get_profile(intent.application)
    emphasis = intent.emphasis
    if isinstance(emphasis, list):  # strict-schema shape from the LLM
        emphasis = {e["criterion"]: e["level"] for e in emphasis}
    criteria = tuple(replace(c, weight=round(c.weight * EMPHASIS_FACTOR[emphasis.get(c.id, "normal")], 3)) for c in profile.criteria)
    operating = {}
    if intent.ph is not None:
        operating["pH"] = intent.ph
    if intent.working_ion:
        operating["working_ion"] = intent.working_ion
    if profile.id == "oer_alkaline" and intent.ph == 0.0:
        intent.notes.append("Acidic OER: very few non-noble oxides survive; expect low Pourbaix stability across candidates.")
    return ScreeningSpec(
        objective=objective,
        application=profile.id,
        include_elements=tuple(intent.include_elements),
        exclude_elements=tuple(intent.exclude_elements),
        max_elements=intent.max_elements,
        max_energy_above_hull=intent.max_energy_above_hull,
        criteria=criteria,
        operating=operating,
        exclude_hazardous=intent.exclude_hazardous,
        interpretation=list(intent.notes),
        unmapped=list(intent.unmapped) + [f"{u.name}: {u.why}" for u in profile.unavailable if not any(u.name.split()[0].lower() in x.lower() for x in intent.unmapped)][:3],
        parser=parser,
    )


def parse_request(text: str, prefer_llm: bool = True) -> tuple[ScreeningSpec, list[str]]:
    """Returns (spec, warnings).  Falls back to the rule parser on any LLM error."""
    warnings: list[str] = []
    text = (text or "").strip()
    if not text:
        return ScreeningSpec(), ["Empty request."]
    if prefer_llm and get_settings().anthropic_api_key:
        try:
            return intent_to_spec(llm_parse(text), text, "claude"), warnings
        except (ValidationError, ValueError, RuntimeError) as error:
            warnings.append(f"Language-model interpretation failed ({error}); used the rule-based parser.")
        except Exception as error:  # network/auth errors from the SDK
            log.warning("LLM parse failed: %s", type(error).__name__)
            warnings.append(f"Language-model interpretation unavailable ({type(error).__name__}); used the rule-based parser.")
    return intent_to_spec(rule_parse(text), text, "rules"), warnings
