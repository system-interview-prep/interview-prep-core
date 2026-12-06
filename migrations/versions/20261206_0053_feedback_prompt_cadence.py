"""Prompt after first matching/interview, then each six distinct completions."""

import sqlalchemy as sa
from alembic import op

revision = "20261206_0053"
down_revision = "20261206_0052"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_feedback_exit_count", "system_feedback_prompt_state", type_="check")
    op.execute(
        "UPDATE system_feedback_prompt_state SET matching_exit_count = LEAST(matching_exit_count, 5)"
    )
    op.create_check_constraint(
        "ck_feedback_exit_count",
        "system_feedback_prompt_state",
        "matching_exit_count BETWEEN 0 AND 5",
    )
    op.add_column(
        "system_feedback_prompt_state",
        sa.Column("interview_complete_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.create_check_constraint(
        "ck_feedback_interview_count",
        "system_feedback_prompt_state",
        "interview_complete_count BETWEEN 0 AND 5",
    )


def downgrade() -> None:
    op.drop_constraint("ck_feedback_interview_count", "system_feedback_prompt_state", type_="check")
    op.drop_column("system_feedback_prompt_state", "interview_complete_count")
    op.drop_constraint("ck_feedback_exit_count", "system_feedback_prompt_state", type_="check")
    op.create_check_constraint(
        "ck_feedback_exit_count",
        "system_feedback_prompt_state",
        "matching_exit_count BETWEEN 0 AND 6",
    )
