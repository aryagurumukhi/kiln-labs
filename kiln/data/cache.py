"""A small SQLite-backed request cache with TTL.

Provider responses are cached on disk keyed by a stable hash of
``(namespace, query)`` so repeated searches do not re-hit external APIs.
Values must be JSON-serialisable (providers cache their *normalised*
``Material.to_dict()`` output, not raw client objects).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

from kiln.config import get_settings, log


def stable_key(namespace: str, query: Any) -> str:
    payload = json.dumps(query, sort_keys=True, default=str)
    return f"{namespace}:{hashlib.sha256(payload.encode()).hexdigest()[:32]}"


class DiskCache:
    def __init__(self, path: Path | None = None, ttl_seconds: int | None = None) -> None:
        settings = get_settings()
        self.path = Path(path or settings.cache_path)
        self.ttl = ttl_seconds if ttl_seconds is not None else settings.cache_ttl_seconds
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, created REAL, value TEXT)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def get(self, key: str) -> Any | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT created, value FROM cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        created, value = row
        if self.ttl and time.time() - created > self.ttl:
            return None
        return json.loads(value)

    def set(self, key: str, value: Any) -> None:
        payload = json.dumps(value, default=str)
        with self._lock, self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (key, time.time(), payload))

    def get_or_compute(self, namespace: str, query: Any, compute: Callable[[], Any]) -> Any:
        key = stable_key(namespace, query)
        cached = self.get(key)
        if cached is not None:
            log.debug("cache hit %s", key)
            return cached
        value = compute()
        self.set(key, value)
        return value

    def clear(self, namespace: str | None = None) -> int:
        with self._lock, self._connect() as conn:
            if namespace:
                cur = conn.execute("DELETE FROM cache WHERE key LIKE ?", (f"{namespace}:%",))
            else:
                cur = conn.execute("DELETE FROM cache")
            return cur.rowcount
