"""Question provenance and approval kind (expert-ownership plan, phase 1 and 6).

* ``interview_question_versions.provenance``: where a version came from.
  Backfilled from facts the bank already keeps, never from a person's name or
  email: the generator actor id -> AI_GENERATED; another ``system-`` actor ->
  SEED; a committed import row pointing at the version -> EXPERT_IMPORT; a
  version created by an account that exists in ``users`` -> EXPERT_AUTHORED;
  anything else stays LEGACY.
* ``question_approvals.approval_kind``: how a version entered the active bank.
  Existing rows: a ``system-`` approver -> SEED, a person -> LEGACY (the former
  admin final approval). No review row is fabricated and no draft is published.

Revision ID: 20261130_0049
Revises: 20261129_0048
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "20261130_0049"
down_revision: str | Sequence[str] | None = "20261129_0048"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE IF EXISTS interview_question_versions "
        "ADD COLUMN IF NOT EXISTS provenance VARCHAR(32) NOT NULL DEFAULT 'LEGACY'"
    )
    op.execute(
        "ALTER TABLE IF EXISTS question_approvals "
        "ADD COLUMN IF NOT EXISTS approval_kind VARCHAR(32) NOT NULL DEFAULT 'LEGACY'"
    )
    op.execute(
        "UPDATE interview_question_versions SET provenance = 'AI_GENERATED' "
        "WHERE provenance = 'LEGACY' AND created_by = 'system-question-generator'"
    )
    op.execute(
        "UPDATE interview_question_versions SET provenance = 'SEED' "
        "WHERE provenance = 'LEGACY' AND left(created_by, 7) = 'system-'"
    )
    op.execute(
        "UPDATE interview_question_versions v SET provenance = 'EXPERT_IMPORT' "
        "WHERE v.provenance = 'LEGACY' AND EXISTS (SELECT 1 FROM question_import_rows r "
        "WHERE r.draft_question_version_id = v.id AND r.status = 'COMMITTED')"
    )
    op.execute(
        "UPDATE interview_question_versions v SET provenance = 'EXPERT_AUTHORED' "
        "WHERE v.provenance = 'LEGACY' "
        "AND EXISTS (SELECT 1 FROM users u WHERE CAST(u.id AS TEXT) = v.created_by)"
    )
    op.execute(
        "UPDATE question_approvals SET approval_kind = 'SEED' "
        "WHERE approval_kind = 'LEGACY' AND left(approver_id, 7) = 'system-'"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE IF EXISTS question_approvals DROP COLUMN IF EXISTS approval_kind")
    op.execute("ALTER TABLE IF EXISTS interview_question_versions DROP COLUMN IF EXISTS provenance")
