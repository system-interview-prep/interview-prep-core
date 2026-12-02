"""Question-bank schema bootstrap for the intentional clean-slate build."""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from src.modules.question_bank.models import QuestionBankBase


async def create_question_bank_schema(engine: AsyncEngine) -> None:
    """Create the SQLAlchemy-owned question-bank schema and safe active-bank view.

    The project is intentionally rebuilding from an empty database, so this is
    bootstrap code rather than an Alembic compatibility migration.

    Consequence: `create_all` only creates missing tables; it never alters an
    existing one. Any column added to a question-bank model must ship with an
    explicit `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` here, or databases that
    already exist will not get it (the selector then fails with UndefinedColumn).
    `interview_turns` deliberately stores question/rubric version ids without
    foreign keys (see migration 0013); P2 validates them before freezing.
    """
    async with engine.begin() as connection:
        await connection.run_sync(QuestionBankBase.metadata.create_all)
        await connection.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_question_version_primary_competency "
                "ON question_version_taxonomy_concepts (question_version_id) "
                "WHERE purpose = 'PRIMARY_COMPETENCY'"
            )
        )
        # One OPEN suggestion per finding; re-running the analysis refreshes it.
        await connection.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_question_bank_suggestion_open "
                "ON question_bank_suggestions (dedupe_key) WHERE status = 'OPEN'"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_question_version_status_difficulty "
                "ON interview_question_versions (status, difficulty_band)"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_question_taxonomy_concept "
                "ON question_version_taxonomy_concepts (taxonomy_version, concept_id, question_version_id)"
            )
        )
        # Planner semantic retrieval (migration 0050 declares the same index for
        # databases that already had the table; a fresh database only gets it here).
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_question_embeddings_hnsw "
                "ON question_embeddings USING hnsw (embedding vector_cosine_ops)"
            )
        )
        await connection.execute(
            text(
                "CREATE OR REPLACE VIEW active_question_bank AS "
                "SELECT q.id AS question_id, q.stable_key, qv.id AS question_version_id, "
                "qv.version, qv.question_type, qv.difficulty_band, qv.canonical_locale, "
                "qv.canonical_text, qv.objective, qv.soft_answer_seconds, qv.hard_answer_seconds "
                "FROM interview_questions q "
                "JOIN interview_question_versions qv ON qv.id = q.current_approved_version_id "
                "WHERE qv.status IN ('APPROVED', 'CALIBRATED') AND q.retired_at IS NULL"
            )
        )
