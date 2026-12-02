"""Shared text-embedding cache and a vector index on question embeddings.

* ``text_embeddings``: one vector per (content hash, model). Matching stores
  the vectors of JD requirements and CV evidence here, so the same text is
  embedded once and reused by every later run; a new run still rescores.
* ``question_embeddings``: HNSW index for cosine search by the planner. That
  table is owned by ``create_all`` at application start, which runs after
  ``alembic upgrade head``; on a fresh database it does not exist yet, so the
  index is created here only when the table exists and otherwise by the
  bootstrap in ``question_bank/schema.py`` (same name, ``IF NOT EXISTS``).

Revision ID: 20261130_0050
Revises: 20261130_0049
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "20261130_0050"
down_revision: str | Sequence[str] | None = "20261130_0049"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS text_embeddings (
            content_hash CHAR(64) NOT NULL,
            model VARCHAR(120) NOT NULL,
            dimension INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding vector(1024) NOT NULL,
            purpose VARCHAR(80) NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (content_hash, model)
        )
        """
    )
    op.execute(
        """
        DO $$
        BEGIN
            IF to_regclass('question_embeddings') IS NOT NULL THEN
                CREATE INDEX IF NOT EXISTS ix_question_embeddings_hnsw
                ON question_embeddings USING hnsw (embedding vector_cosine_ops);
            END IF;
        END
        $$
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_question_embeddings_hnsw")
    op.execute("DROP TABLE IF EXISTS text_embeddings")
