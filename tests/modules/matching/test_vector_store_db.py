"""text_embeddings round-trip and reuse through the adapter path (PostgreSQL)."""
import os
import uuid

import pytest
from sqlalchemy import text

from src.modules.matching.rag.vector_store import TextEmbeddingStore, content_hash, sync_engine

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_DB_INTEGRATION_TESTS") != "1",
    reason="PostgreSQL integration database is not enabled",
)


def test_store_saves_once_and_loads_by_text() -> None:
    dim = 1024
    unit = lambda i: [1.0 if j == i else 0.0 for j in range(dim)]  # noqa: E731
    store = TextEmbeddingStore(model="test-model", dimension=dim)
    left = f"requirement {uuid.uuid4()}"
    right = f"evidence {uuid.uuid4()}"
    try:
        assert store.save({left: unit(0), right: unit(1)}, purpose="test") == 2
        # the same text again is a no-op, not a second row
        assert store.save({left: unit(2)}, purpose="test") == 1
        loaded = store.load([left, right, "unknown text"])
        assert loaded[left] == unit(0) and loaded[right] == unit(1)
        assert "unknown text" not in loaded
        # a wrong dimension is never stored
        assert store.save({"short": [1.0]}, purpose="test") == 0
    finally:
        with sync_engine().begin() as connection:
            connection.execute(
                text("DELETE FROM text_embeddings WHERE content_hash = ANY(:hashes)"),
                {"hashes": [content_hash(left), content_hash(right)]},
            )
