"""Celery task: grade a closed interview in the background.

Runs on the ``worker-interview`` service (its own queue, so a minutes-long
grade never holds up CV parsing). The durability rules are in
``src/modules/interviews/jobs/evaluation_job.py``; this module maps the job's
outcome onto Celery's retry semantics:

* ``RETRY`` (another run holds the grading lease) -> ``self.retry`` after a
  fixed delay;
* :class:`TransientEvaluationError` -> ``self.retry`` with the job's bounded
  backoff; the job has already recorded ``FAILED`` and ``next_retry_at``;
* ``DONE``, ``NOT_GRADABLE`` and a permanent ``FAILED`` are returned; the task
  succeeds so Celery does not retry what cannot change.

``max_retries`` is ``settings.interview_evaluation_max_attempts - 1`` so the
total number of attempts equals the setting. The time limits match the
grader's 10-minute lease.
"""

from __future__ import annotations

import logging
from typing import Any

from celery.exceptions import MaxRetriesExceededError

from src.infrastructure.database import SessionFactory
from src.modules.interviews.jobs.evaluation_job import (
    EVALUATE_TASK_NAME,
    TransientEvaluationError,
    max_attempts,
    run_evaluation_job,
)
from src.workers.async_runner import worker_async_runner
from src.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


def max_retries() -> int:
    return max(0, max_attempts() - 1)


@celery_app.task(name=EVALUATE_TASK_NAME, bind=True, max_retries=max_retries(), soft_time_limit=540, time_limit=600)
def grade_session(self: Any, payload: dict | None = None) -> dict:
    session_id = str((payload or {}).get("session_id") or "").strip()
    if not session_id:
        return {"status": "SKIPPED", "reason": "missing_session_id"}
    attempt = int(self.request.retries or 0) + 1
    try:
        result = worker_async_runner.run(grade_session_async(session_id, attempt=attempt))
    except TransientEvaluationError as exc:
        try:
            raise self.retry(exc=exc, countdown=exc.retry_in)
        except MaxRetriesExceededError:
            # The job caps attempts itself; only reachable if the two counts
            # disagree. The durable state already says FAILED.
            logger.error("grading of %s: retries exceeded", session_id)
            return {"sessionId": session_id, "status": "FAILED", "permanent": True, "reason": "attempts_exhausted"}
    if result.get("status") == "RETRY":
        try:
            raise self.retry(countdown=int(result.get("retry_in") or 60))
        except MaxRetriesExceededError:
            return {"sessionId": session_id, "status": "FAILED", "permanent": False, "reason": "still_in_progress"}
    return result


async def grade_session_async(session_id: str, *, attempt: int) -> dict:
    async with SessionFactory() as db:
        return await run_evaluation_job(db, session_id, attempt=attempt, max_attempts=max_attempts())
