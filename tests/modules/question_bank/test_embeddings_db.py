"""Question embeddings against PostgreSQL with a stub embedder (rolled back)."""
import os

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.infrastructure.database import engine
from src.modules.question_bank.embeddings import (
    EMBEDDING_PURPOSE,
    embed_question_versions,
    embedding_status,
)

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_DB_INTEGRATION_TESTS") != "1",
    reason="PostgreSQL integration database is not enabled",
)


@pytest.fixture(autouse=True)
async def _fresh_pool():
    await engine.dispose()
    yield
    await engine.dispose()


class _StubEmbedder:
    def __init__(self, dimension: int) -> None:
        self.calls = 0
        self.dimension = dimension

    def embed_texts(self, texts: list[str], *, purpose: str = "") -> list[list[float]]:
        self.calls += 1
        return [[float(index + 1)] + [0.0] * (self.dimension - 1) for index, _ in enumerate(texts)]


@pytest.mark.asyncio
async def test_embeds_active_versions_once_and_skips_unchanged() -> None:
    from src.core.config import get_settings

    dimension = get_settings().embedding_dimension
    async with engine.connect() as connection:
        transaction = await connection.begin()
        try:
            db = AsyncSession(bind=connection, expire_on_commit=False)
            ids = [
                str(row["id"])
                for row in (
                    await db.execute(
                        text(
                            "SELECT qv.id FROM interview_questions q "
                            "JOIN interview_question_versions qv ON qv.id = q.current_approved_version_id "
                            "WHERE q.retired_at IS NULL ORDER BY qv.id LIMIT 3"
                        )
                    )
                ).mappings().all()
            ]
            if not ids:
                pytest.skip("no active question versions in the integration database")
            await db.execute(
                text("DELETE FROM question_embeddings WHERE question_version_id = ANY(CAST(:ids AS uuid[]))"),
                {"ids": ids},
            )
            embedder = _StubEmbedder(dimension)

            # commit() inside the service must not end the outer transaction
            db.commit = _noop  # type: ignore[method-assign]
            first = await embed_question_versions(db, ids, embedder=embedder)
            assert first["scanned"] == len(ids) and first["embedded"] == len(ids) and first["errors"] == []
            assert embedder.calls == 1

            second = await embed_question_versions(db, ids, embedder=embedder)
            assert second["embedded"] == 0 and second["skipped"] == len(ids)
            assert embedder.calls == 1

            forced = await embed_question_versions(db, ids, force=True, embedder=embedder)
            assert forced["embedded"] == len(ids) and embedder.calls == 2

            stored = await db.scalar(
                text(
                    "SELECT count(*) FROM question_embeddings "
                    "WHERE question_version_id = ANY(CAST(:ids AS uuid[])) AND embedding_purpose = :purpose"
                ),
                {"ids": ids, "purpose": EMBEDDING_PURPOSE},
            )
            assert stored == len(ids)

            status = await embedding_status(db)
            assert status["activeVersions"] >= len(ids)
            assert status["missing"] + status["stale"] + status["embedded"] == status["activeVersions"]
        finally:
            await transaction.rollback()


async def _noop() -> None:
    return None
