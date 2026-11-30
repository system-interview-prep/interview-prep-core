"""Database-backed cache of text embeddings, shared by matching and the question bank.

Keyed by the text's content hash and the embedding model: the same JD
requirement or CV evidence embedded once is reused by every later matching
run, on every instance, without another provider call. A new matching run
still recomputes every score; only the vectors are reused.

The matching facade and the embedding adapter are synchronous, so this store
uses a small synchronous engine of its own. A database error never fails the
caller: the adapter then falls back to its disk cache and the provider.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime

from sqlalchemy import Engine, create_engine, text

from src.core.config import get_settings

logger = logging.getLogger(__name__)

_engine: Engine | None = None


def content_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sync_database_url(url: str) -> str:
    for prefix in ("postgresql+asyncpg://", "postgresql://", "postgres://"):
        if url.startswith(prefix):
            rest = url[len(prefix):]
            # psycopg tries ::1 before 127.0.0.1 for "localhost" and, on Windows,
            # waits out a long IPv6 timeout first (measured: 130 s on the first
            # connection). asyncpg does not, so only this sync engine rewrites it.
            rest = rest.replace("@localhost:", "@127.0.0.1:", 1).replace("@localhost/", "@127.0.0.1/", 1)
            return "postgresql+psycopg://" + rest
    raise ValueError("DATABASE_URL must use the postgresql scheme")


def sync_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(
            _sync_database_url(get_settings().database_url),
            pool_pre_ping=True,
            pool_size=2,
            max_overflow=2,
            connect_args={"connect_timeout": 5},
        )
    return _engine


class TextEmbeddingStore:
    """Load and save vectors by (content hash, model)."""

    def __init__(self, *, model: str, dimension: int) -> None:
        self.model = model
        self.dimension = dimension
        # After one database failure the store stays out of the way for the
        # rest of the process: matching must not pay a connection timeout per call.
        self._disabled = False

    def load(self, texts: list[str]) -> dict[str, list[float]]:
        """Vectors for the given texts that the database already holds, keyed by text."""
        if not texts or self._disabled:
            return {}
        by_hash = {content_hash(value): value for value in texts}
        try:
            with sync_engine().connect() as connection:
                rows = connection.execute(
                    text(
                        "SELECT content_hash, embedding::text FROM text_embeddings "
                        "WHERE model = :model AND dimension = :dimension AND content_hash = ANY(:hashes)"
                    ),
                    {"model": self.model, "dimension": self.dimension, "hashes": list(by_hash)},
                ).all()
        except Exception as exc:  # noqa: BLE001 - the cache is an optimisation
            self._disabled = True
            logger.warning("text_embeddings read skipped (store disabled for this process): %s", exc)
            return {}
        found: dict[str, list[float]] = {}
        for row in rows:
            value = by_hash.get(row[0])
            vector = _parse_vector(row[1])
            if value is not None and vector is not None and len(vector) == self.dimension:
                found[value] = vector
        return found

    def save(self, items: dict[str, list[float]], *, purpose: str) -> int:
        if not items or self._disabled:
            return 0
        now = datetime.now(UTC)
        params = [
            {
                "hash": content_hash(value),
                "model": self.model,
                "dimension": self.dimension,
                "text": value,
                "embedding": _vector_literal(vector),
                "purpose": purpose[:80],
                "now": now,
            }
            for value, vector in items.items()
            if len(vector) == self.dimension
        ]
        if not params:
            return 0
        try:
            with sync_engine().begin() as connection:
                connection.execute(
                    text(
                        "INSERT INTO text_embeddings"
                        "(content_hash, model, dimension, text, embedding, purpose, created_at) "
                        "VALUES (:hash, :model, :dimension, :text, CAST(:embedding AS vector), "
                        "        :purpose, :now) "
                        "ON CONFLICT (content_hash, model) DO NOTHING"
                    ),
                    params,
                )
        except Exception as exc:  # noqa: BLE001
            self._disabled = True
            logger.warning("text_embeddings write skipped (store disabled for this process): %s", exc)
            return 0
        return len(params)


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(value)) for value in vector) + "]"


def _parse_vector(raw: object) -> list[float] | None:
    if isinstance(raw, list):
        return [float(value) for value in raw]
    if isinstance(raw, str) and raw.startswith("[") and raw.endswith("]"):
        body = raw[1:-1].strip()
        return [float(part) for part in body.split(",")] if body else []
    return None


def text_embedding_store_from_env() -> TextEmbeddingStore | None:
    settings = get_settings()
    if not settings.embedding_db_cache_enabled:
        return None
    return TextEmbeddingStore(model=settings.embedding_model.strip(), dimension=settings.embedding_dimension)
