"""Persist system feedback and optional prompt cadence."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "20261206_0052"
down_revision = "20261205_0051"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "system_feedback",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("context_type", sa.String(32), nullable=False),
        sa.Column("context_id", sa.String(128), nullable=True),
        sa.Column("idempotency_key", sa.String(64), nullable=True),
        sa.Column("rating", sa.String(24), nullable=True),
        sa.Column("category", sa.String(48), nullable=True),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("context_snapshot", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("status", sa.String(24), nullable=False, server_default="open"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "context_type IN ('matching', 'interview', 'practice_progress', 'general')",
            name="ck_system_feedback_context_type",
        ),
        sa.CheckConstraint(
            "rating IS NULL OR rating IN ('helpful', 'not_helpful')",
            name="ck_system_feedback_rating",
        ),
        sa.CheckConstraint(
            "status IN ('open', 'reviewing', 'resolved')",
            name="ck_system_feedback_status",
        ),
        sa.CheckConstraint(
            "context_type = 'general' OR context_id IS NOT NULL",
            name="ck_system_feedback_context_id",
        ),
    )
    op.create_index(
        "uq_system_feedback_user_context",
        "system_feedback",
        ["user_id", "context_type", "context_id"],
        unique=True,
        postgresql_where=sa.text("context_id IS NOT NULL"),
    )
    op.create_index(
        "ix_system_feedback_status_created",
        "system_feedback",
        ["status", "created_at"],
    )
    op.create_index(
        "uq_system_feedback_user_idempotency",
        "system_feedback",
        ["user_id", "idempotency_key"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )
    op.create_table(
        "system_feedback_prompt_state",
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("matching_exit_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_matching_run_id", sa.String(128), nullable=True),
        sa.Column("last_matching_prompted_run_id", sa.String(128), nullable=True),
        sa.Column("last_interview_session_id", sa.String(128), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("matching_exit_count BETWEEN 0 AND 6", name="ck_feedback_exit_count"),
    )


def downgrade() -> None:
    op.drop_table("system_feedback_prompt_state")
    op.drop_index("uq_system_feedback_user_idempotency", table_name="system_feedback")
    op.drop_index("ix_system_feedback_status_created", table_name="system_feedback")
    op.drop_index("uq_system_feedback_user_context", table_name="system_feedback")
    op.drop_table("system_feedback")
