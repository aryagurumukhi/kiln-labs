from __future__ import annotations

from functools import lru_cache

from kiln.data.cache import DiskCache
from kiln.data.providers.base import MaterialQuery, MaterialsProvider, ProviderError, ProviderStatus, QueryValidationError
from kiln.data.providers.materials_project import MaterialsProjectProvider
from kiln.data.providers.optimade import ENDPOINTS, OptimadeProvider


@lru_cache(maxsize=1)
def default_cache() -> DiskCache:
    return DiskCache()


def get_provider(key: str) -> MaterialsProvider:
    if key == "mp":
        return MaterialsProjectProvider(cache=default_cache())
    if key in ENDPOINTS:
        return OptimadeProvider(ENDPOINTS[key], cache=default_cache())
    raise KeyError(f"Unknown provider {key!r}")


PROVIDER_KEYS = {"mp": "Materials Project", **{k: e.name for k, e in ENDPOINTS.items()}}

__all__ = [
    "MaterialQuery", "MaterialsProvider", "ProviderError", "ProviderStatus", "QueryValidationError",
    "MaterialsProjectProvider", "OptimadeProvider", "get_provider", "PROVIDER_KEYS", "default_cache",
]
