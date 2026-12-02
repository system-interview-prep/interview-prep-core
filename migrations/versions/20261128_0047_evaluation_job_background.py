"""Background grading: queued jobs, terminal "not gradable", retry bookkeeping.

Grading used to run only inside the candidate's request to the report page.
It now runs on a Celery worker: the session close writes a ``QUEUED`` job and
dispatches it; the worker claims it (``PROCESSING``), and ends it ``DONE``,
``FAILED`` (``permanent`` says whether a retry can help, ``failure_reason``
why) or ``NOT_GRADABLE`` (nothing to grade, or no readable transcript: a
terminal state that is not an error). ``dispatch_count`` bounds how often the
reconciler re-sends a job, ``next_retry_at`` is when the worker's own retry is
due, ``notified_at`` records the candidate notification for operators.

``attempt_count`` may now be 0: a queued job has not been attempted yet; the
claim still increments it, so the first attempt is 1 as before.

Revision ID: 20261128_0047
Revises: 20261127_0046
"""

from collections.abc import Sequence

from alembic import op

revision: str = "20261128_0047"
down_revision: str | None = "20261127_0046"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE interview_evaluation_jobs
          DROP CONSTRAINT IF EXISTS interview_evaluation_jobs_status_check,
          DROP CONSTRAINT IF EXISTS interview_evaluation_jobs_attempt_count_check,
          ADD CONSTRAINT interview_evaluation_jobs_status_check
            CHECK (status IN ('QUEUED', 'PROCESSING', 'DONE', 'FAILED', 'NOT_GRADABLE')),
          ADD CONSTRAINT interview_evaluation_jobs_attempt_count_check CHECK (attempt_count >= 0),
          ADD COLUMN IF NOT EXISTS permanent BOOLEAN NOT NULL DEFAULT false,
          ADD COLUMN IF NOT EXISTS failure_reason VARCHAR(32),
          ADD COLUMN IF NOT EXISTS dispatch_count INTEGER NOT NULL DEFAULT 0,
          ADD COLUMN IF NOT EXISTS next_retry_at TIMESTAMPTZ,
          ADD COLUMN IF NOT EXISTS notified_at TIMESTAMPTZ;

        -- The reconciler's scan: unfinished jobs, oldest first.
        CREATE INDEX IF NOT EXISTS ix_interview_evaluation_jobs_status_updated
          ON interview_evaluation_jobs(status, updated_at);
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP INDEX IF EXISTS ix_interview_evaluation_jobs_status_updated;

        DELETE FROM interview_evaluation_jobs WHERE status IN ('QUEUED', 'NOT_GRADABLE') OR attempt_count = 0;

        ALTER TABLE interview_evaluation_jobs
          DROP COLUMN IF EXISTS notified_at,
          DROP COLUMN IF EXISTS next_retry_at,
          DROP COLUMN IF EXISTS dispatch_count,
          DROP COLUMN IF EXISTS failure_reason,
          DROP COLUMN IF EXISTS permanent,
          DROP CONSTRAINT IF EXISTS interview_evaluation_jobs_status_check,
          DROP CONSTRAINT IF EXISTS interview_evaluation_jobs_attempt_count_check,
          ADD CONSTRAINT interview_evaluation_jobs_status_check
            CHECK (status IN ('PROCESSING', 'DONE', 'FAILED')),
          ADD CONSTRAINT interview_evaluation_jobs_attempt_count_check CHECK (attempt_count > 0);
        """
    )
