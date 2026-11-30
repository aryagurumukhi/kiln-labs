"""Runtime configuration.

Secrets are read from environment variables first, then from
``.streamlit/secrets.toml`` (which is git-ignored) so that CLI scripts, tests
and the Streamlit app share one configuration path.  Secret values are never
logged.
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

log = logging.getLogger("kiln")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(handler)
    log.setLevel(os.environ.get("KILN_LOG_LEVEL", "INFO"))


@dataclass(frozen=True, slots=True)
class Settings:
    mp_api_key: str | None
    anthropic_api_key: str | None
    anthropic_model: str
    data_dir: Path
    models_dir: Path
    cache_ttl_seconds: int
    openalex_mailto: str | None
    openalex_api_key: str | None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "kiln.db"

    @property
    def cache_path(self) -> Path:
        return self.data_dir / "cache.db"

    @property
    def reference_dir(self) -> Path:
        return self.data_dir / "reference"


def _secrets_file() -> dict:
    path = PROJECT_ROOT / ".streamlit" / "secrets.toml"
    if not path.exists():
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        log.warning("Could not read %s: %s", path.name, error)
        return {}


def _lookup(name: str, secrets: dict) -> str | None:
    value = os.environ.get(name) or secrets.get(name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass
    secrets = _secrets_file()
    data_dir = Path(os.environ.get("KILN_DATA_DIR", PROJECT_ROOT / "data"))
    models_dir = Path(os.environ.get("KILN_MODELS_DIR", PROJECT_ROOT / "models"))
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        mp_api_key=_lookup("MP_API_KEY", secrets),
        anthropic_api_key=_lookup("ANTHROPIC_API_KEY", secrets),
        anthropic_model=_lookup("KILN_ANTHROPIC_MODEL", secrets) or "claude-opus-5-5",
        data_dir=data_dir,
        models_dir=models_dir,
        cache_ttl_seconds=int(os.environ.get("KILN_CACHE_TTL", 7 * 24 * 3600)),
        openalex_mailto=_lookup("OPENALEX_MAILTO", secrets),
        openalex_api_key=_lookup("OPENALEX_API_KEY", secrets),
    )
