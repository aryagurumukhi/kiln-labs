"""Scientific-literature retrieval via OpenAlex (https://openalex.org).

OpenAlex is an open index of >250M scholarly works with no API key.  Kiln
uses it to (1) list publications mentioning a candidate's formula together
with application or synthesis terms, and (2) derive *research precedent*
counts.  Every result links to its DOI / OpenAlex record.  Kiln never
generates citations: only records returned by the API are shown.

Limitations (surfaced in the UI): formula matching is textual, so it cannot
distinguish polymorphs, and writes like "Ni-doped Fe2O3" also match "Fe2O3".
Counts measure research attention, which is biased toward well-known
materials — they are not performance evidence.
"""

from __future__ import annotations

import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import requests
from pymatgen.core import Composition

from kiln.config import get_settings, log
from kiln.core.provenance import EvidenceKind, PropertyValue, Provenance
from kiln.data.cache import DiskCache

API = "https://api.openalex.org/works"
SYNTHESIS_TERMS = ("synthesized", "synthesis", "prepared", "fabricated", "grown", "hydrothermal", "sol-gel", "solid-state reaction", "calcined", "annealed")
ANIONS = ["O", "S", "Se", "Te", "N", "P", "F", "Cl", "Br", "I", "C", "H", "B"]


@dataclass
class Work:
    openalex_id: str
    title: str
    year: int | None
    doi: str | None
    venue: str | None
    cited_by: int
    abstract: str | None
    url: str | None
    authors: str

    def to_dict(self) -> dict:
        return asdict(self)


class LiteratureError(RuntimeError):
    pass


class LiteratureBudgetExceeded(LiteratureError):
    pass


# Circuit breaker: once OpenAlex reports an exhausted budget, stop calling it
# until the reset time instead of hammering the API.
_BLOCKED_UNTIL = 0.0


def formula_variants(formula: str, max_variants: int = 6) -> list[str]:
    """Common written orders of a reduced formula (e.g. Fe2NiO4 ↔ NiFe2O4)."""
    comp = Composition(formula).reduced_composition
    amounts = {str(el): amt for el, amt in comp.items()}

    def fmt(order: list[str]) -> str:
        return "".join(f"{el}{'' if abs(amounts[el] - 1) < 1e-6 else (int(amounts[el]) if float(amounts[el]).is_integer() else amounts[el])}" for el in order)

    anions = [el for el in ANIONS if el in amounts]
    cations = [el for el in amounts if el not in anions]
    variants: list[str] = [comp.reduced_formula]
    if len(cations) <= 3:
        for perm in itertools.permutations(cations):
            v = fmt(list(perm) + anions)
            if v not in variants:
                variants.append(v)
    return variants[:max_variants]


def _abstract(inv: dict | None) -> str | None:
    if not inv:
        return None
    positions = [(pos, word) for word, poss in inv.items() for pos in poss]
    return " ".join(word for _, word in sorted(positions))


class _RateLimiter:
    """Simple shared limiter: OpenAlex allows ~10 requests/second."""

    def __init__(self, per_second: float = 6.0) -> None:
        self.interval = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = self.next_time - now
            self.next_time = max(now, self.next_time) + self.interval
        if delay > 0:
            time.sleep(delay)


_LIMITER = _RateLimiter()


class LiteratureClient:
    def __init__(self, cache: DiskCache | None = None, session: requests.Session | None = None) -> None:
        self.cache = cache
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "KilnLabs-literature-client/0.2")
        settings = get_settings()
        self.mailto = settings.openalex_mailto
        self.api_key = settings.openalex_api_key

    def _filter(self, formula: str, terms: tuple[str, ...] = ()) -> str:
        names = " OR ".join(f'"{v}"' for v in formula_variants(formula))
        clause = f"({names})"
        if terms:
            clause += " AND (" + " OR ".join(f'"{t}"' if " " in t or "-" in t else t for t in terms) + ")"
        return f"title_and_abstract.search:{clause}"

    def _get(self, params: dict) -> dict:
        global _BLOCKED_UNTIL
        if time.time() < _BLOCKED_UNTIL:
            raise LiteratureBudgetExceeded(_budget_message(_BLOCKED_UNTIL))
        if self.mailto:
            params = {**params, "mailto": self.mailto}
        if self.api_key:
            params = {**params, "api_key": self.api_key}
        for attempt in range(4):
            _LIMITER.wait()
            try:
                resp = self.session.get(API, params=params, timeout=20)
            except requests.RequestException as error:
                if attempt == 3:
                    raise LiteratureError(f"OpenAlex unreachable ({type(error).__name__}).") from error
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After") or 0)
                if retry_after > 60 or "budget" in resp.text.lower():
                    _BLOCKED_UNTIL = time.time() + max(retry_after, 600)
                    raise LiteratureBudgetExceeded(_budget_message(_BLOCKED_UNTIL))
                if attempt < 3:
                    time.sleep(max(retry_after, 2.0 * (attempt + 1)))
                    continue
            break
        if resp.status_code == 429:
            raise LiteratureError("OpenAlex rate limit reached; try again shortly.")
        if resp.status_code != 200:
            raise LiteratureError(f"OpenAlex returned HTTP {resp.status_code}.")
        return resp.json()

    def count(self, formula: str, terms: tuple[str, ...] = ()) -> int:
        params = {"filter": self._filter(formula, terms), "per-page": 1, "select": "id"}

        def compute():
            return int(self._get(params).get("meta", {}).get("count", 0))

        return compute() if self.cache is None else self.cache.get_or_compute("openalex.count", params, compute)

    def search(self, formula: str, terms: tuple[str, ...] = (), limit: int = 10, sort: str = "cited_by_count:desc") -> list[Work]:
        params = {
            "filter": self._filter(formula, terms),
            "per-page": min(limit, 50),
            "sort": sort,
            "select": "id,doi,title,publication_year,cited_by_count,primary_location,abstract_inverted_index,authorships",
        }

        def compute():
            data = self._get(params)
            works = []
            for w in data.get("results", []):
                loc = w.get("primary_location") or {}
                src = loc.get("source") or {}
                authors = [a.get("author", {}).get("display_name") for a in (w.get("authorships") or [])[:3]]
                authors = [a for a in authors if a]
                works.append(Work(
                    openalex_id=w.get("id", ""),
                    title=w.get("title") or "(untitled)",
                    year=w.get("publication_year"),
                    doi=w.get("doi"),
                    venue=src.get("display_name"),
                    cited_by=int(w.get("cited_by_count") or 0),
                    abstract=_abstract(w.get("abstract_inverted_index")),
                    url=w.get("doi") or loc.get("landing_page_url") or w.get("id"),
                    authors=", ".join(authors) + (" et al." if len(w.get("authorships") or []) > 3 else ""),
                ).to_dict())
            return works

        rows = compute() if self.cache is None else self.cache.get_or_compute("openalex.search", params, compute)
        return [Work(**r) for r in rows]


def _budget_message(until: float) -> str:
    hours = max(0.0, (until - time.time()) / 3600)
    return (f"OpenAlex daily request budget is exhausted for this network (resets in ~{hours:.1f} h). "
            "Set OPENALEX_API_KEY (free at openalex.org) for a dedicated budget. Literature evidence is marked unavailable meanwhile.")


def literature_available() -> tuple[bool, str]:
    if time.time() < _BLOCKED_UNTIL:
        return False, _budget_message(_BLOCKED_UNTIL)
    return True, "OpenAlex" + (" (API key configured)" if get_settings().openalex_api_key else " (shared anonymous budget)")


def crossref_search(formula: str, terms: tuple[str, ...] = (), limit: int = 10) -> list[Work]:
    """Keyless fallback: Crossref bibliographic search, keeping only works whose
    title actually contains a formula variant (Crossref relevance search is fuzzy)."""
    query = " ".join([formula, *terms[:2]])
    params = {"query.bibliographic": query, "rows": 40, "select": "DOI,title,issued,container-title,is-referenced-by-count,author,URL"}

    def compute():
        try:
            resp = requests.get("https://api.crossref.org/works", params=params, timeout=20, headers={"User-Agent": "KilnLabs-literature-client/0.2"})
        except requests.RequestException as error:
            raise LiteratureError(f"Crossref unreachable ({type(error).__name__}).") from error
        if resp.status_code != 200:
            raise LiteratureError(f"Crossref returned HTTP {resp.status_code}.")
        variants = [v.lower() for v in formula_variants(formula)]
        works = []
        for item in resp.json().get("message", {}).get("items", []):
            title = " ".join(item.get("title") or [])
            squashed = title.replace(" ", "").lower()
            if not any(v.lower() in squashed for v in variants):
                continue
            authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in (item.get("author") or [])[:3]]
            year = None
            parts = (item.get("issued") or {}).get("date-parts") or [[None]]
            year = parts[0][0] if parts and parts[0] else None
            works.append(Work(
                openalex_id="", title=title, year=year, doi=f"https://doi.org/{item['DOI']}" if item.get("DOI") else None,
                venue=" ".join(item.get("container-title") or []) or None, cited_by=int(item.get("is-referenced-by-count") or 0),
                abstract=None, url=item.get("URL"), authors=", ".join(a for a in authors if a),
            ).to_dict())
        works.sort(key=lambda w: -w["cited_by"])
        return works[:limit]

    rows = _cache().get_or_compute("crossref.search", params, compute)
    return [Work(**r) for r in rows]


def search_literature(formula: str, terms: tuple[str, ...] = (), limit: int = 10) -> tuple[list[Work], str, list[str]]:
    """OpenAlex first, Crossref fallback.  Returns (works, source, warnings)."""
    warnings_: list[str] = []
    try:
        return LiteratureClient(cache=_cache()).search(formula, terms, limit), "OpenAlex", warnings_
    except LiteratureError as error:
        warnings_.append(str(error))
    try:
        return crossref_search(formula, terms, limit), "Crossref (title match fallback)", warnings_
    except LiteratureError as error:
        warnings_.append(str(error))
    return [], "unavailable", warnings_


def precedent_properties(formulas: list[str], application_terms: tuple[str, ...], client: LiteratureClient | None = None, workers: int = 3) -> tuple[dict[str, list[PropertyValue]], list[str]]:
    """Application-precedent counts per formula (one OpenAlex request each)."""
    client = client or LiteratureClient(cache=_cache())
    unique = sorted(set(formulas))
    out: dict[str, list[PropertyValue]] = {}
    errors: list[str] = []
    prov_app = Provenance(EvidenceKind.HEURISTIC, source="OpenAlex", method=f"Count of works whose title/abstract mention the formula and any of: {', '.join(application_terms)}", url="https://openalex.org",
                          notes="Textual formula match (polymorph-agnostic); measures research attention, not performance.")
    prov_syn = Provenance(EvidenceKind.HEURISTIC, source="OpenAlex", method="Count of works mentioning the formula with synthesis terms", url="https://openalex.org", notes="Keyword match; does not confirm a successful synthesis of this exact phase.")

    def job(f: str):
        app = client.count(f, application_terms) if application_terms else None
        return f, app, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, f) for f in unique]
        for fut in futures:
            try:
                f, app, syn = fut.result()
            except LiteratureError as error:
                if str(error) not in errors:
                    errors.append(str(error))
                continue
            except Exception as error:
                log.warning("Literature lookup failed: %s", error)
                continue
            vals = [PropertyValue("literature_synthesis_hits", float(syn), "works", prov_syn)] if syn is not None else []
            if app is not None:
                vals.append(PropertyValue("literature_precedent", float(app), "works", prov_app))
            out[f] = vals
    return out, errors


_CACHE: DiskCache | None = None


def _cache() -> DiskCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = DiskCache()
    return _CACHE
