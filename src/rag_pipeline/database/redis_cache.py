"""Redis query result cache.

Caches RAG responses keyed by a hash of the query text + retrieval config.
This avoids re-hitting the LLM and re-running vector search for repeated or
near-identical questions, which is common in production when multiple users
ask the same question.

TTL defaults to 1 hour.  Semantic deduplication (embedding-based key lookup)
is intentionally out of scope here – the marginal benefit rarely justifies the
added complexity for most deployments.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import redis

from rag_pipeline.utils.logger import get_logger

log = get_logger(__name__)


class RedisQueryCache:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        ttl: int = 3600,
        max_connections: int = 50,
    ) -> None:
        self.ttl = ttl
        pool = redis.ConnectionPool(
            host=host,
            port=port,
            db=db,
            password=password,
            max_connections=max_connections,
            decode_responses=True,
        )
        self._client = redis.Redis(connection_pool=pool)

    # ─── cache key ───────────────────────────────────────────────────────────

    @staticmethod
    def _make_key(query: str, config_fingerprint: str) -> str:
        raw = f"{query.strip().lower()}|{config_fingerprint}"
        digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
        return f"rag:query:{digest}"

    # ─── public API ──────────────────────────────────────────────────────────

    def get(self, query: str, config_fingerprint: str = "") -> dict | None:
        key = self._make_key(query, config_fingerprint)
        try:
            raw = self._client.get(key)
            if raw is None:
                return None
            log.debug("cache hit", key=key)
            return json.loads(raw)
        except redis.RedisError as exc:
            log.warning("redis get failed", error=str(exc))
            return None

    def set(
        self,
        query: str,
        value: dict[str, Any],
        config_fingerprint: str = "",
        ttl: int | None = None,
    ) -> bool:
        key = self._make_key(query, config_fingerprint)
        try:
            serialized = json.dumps(value, default=str)
            self._client.setex(key, ttl or self.ttl, serialized)
            log.debug("cache set", key=key, ttl=ttl or self.ttl)
            return True
        except redis.RedisError as exc:
            log.warning("redis set failed", error=str(exc))
            return False

    def invalidate(self, query: str, config_fingerprint: str = "") -> bool:
        key = self._make_key(query, config_fingerprint)
        try:
            return bool(self._client.delete(key))
        except redis.RedisError:
            return False

    def flush_all(self) -> bool:
        """Clear ALL cached queries.  Use with care in production."""
        try:
            keys = self._client.keys("rag:query:*")
            if keys:
                self._client.delete(*keys)
            return True
        except redis.RedisError as exc:
            log.error("flush failed", error=str(exc))
            return False

    def stats(self) -> dict:
        try:
            info = self._client.info("stats")
            keys = self._client.dbsize()
            return {
                "total_keys": keys,
                "hits": info.get("keyspace_hits", 0),
                "misses": info.get("keyspace_misses", 0),
                "hit_rate": self._hit_rate(
                    info.get("keyspace_hits", 0), info.get("keyspace_misses", 0)
                ),
            }
        except redis.RedisError:
            return {}

    @staticmethod
    def _hit_rate(hits: int, misses: int) -> float:
        total = hits + misses
        if total == 0:
            return 0.0
        return round(hits / total * 100, 2)

    def health_check(self) -> bool:
        try:
            return self._client.ping()
        except Exception:
            return False
