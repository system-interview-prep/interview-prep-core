"""Keep the sources a question was written from on its version.

The import sheet has always had a ``source_refs`` column, but the commit
dropped it, so a reviewer could not see where a question came from. The
references are a plain list of strings (normally links) per version: a
revision carries them forward and may change them like any other field.

Existing versions get an empty list. ``knowledge_sources`` is untouched: it
models licensed evidence per expected point and is still what a CRITICAL point
requires.

Revision ID: 20261129_0047
Revises: 20261127_0046
"""

from collections.abc import Sequence

from alembic import op

revision: str = "20261129_0047"
down_revision: str | None = "20261127_0046"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE IF EXISTS interview_question_versions "
        "ADD COLUMN IF NOT EXISTS source_refs JSONB NOT NULL DEFAULT '[]'::jsonb"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE IF EXISTS interview_question_versions DROP COLUMN IF EXISTS source_refs")
