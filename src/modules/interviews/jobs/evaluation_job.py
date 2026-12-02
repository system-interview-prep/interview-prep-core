"""Grading a closed interview as a durable background job.

Grading used to run only inside the candidate's request to the report page:
a closed tab, a provider outage or a bug left the session without a report
and nobody was told. Now every session close (``schedule_evaluation``) writes
a ``QUEUED`` row in ``interview_evaluation_jobs`` **and commits before** the
Celery task is sent, so a crash in between is found by the reconciler. The
worker (``workers/tasks/interview_evaluation.py``) runs ``run_evaluation_job``:

* the grader itself is unchanged (``report.evaluate_closed_session``): it
  claims the lease (``PROCESSING``), grades, persists the report, writes
  ``DONE`` and the candidate's "report ready" notification in one transaction;
* ``after_report`` then does what the API's ``score`` command used to do after
  a fresh report: Question Bank suggestions and the memory-extraction job;
* a session with nothing to grade, or whose only answers were unreadable
  transcripts, ends ``NOT_GRADABLE``: a terminal outcome, not an error. The
  candidate is told why; no retry can change it;
* a failure is classified (``jobs/retry_policy.py``): a refused request
  (401/403/400/404) is permanent at once; an outage or a grader that could not
  score a turn is retried with bounded backoff, and permanent once the
  attempt cap is reached. A permanent failure notifies the candidate; admins
  get the existing ``grading_failed`` alert from the pipeline board.

Every state write is one guarded statement: nothing overwrites ``DONE``; a
permanent failure or ``NOT_GRADABLE`` is reopened only by an explicit manual
re-grade (``manual=True``); the reconciler's writes are compare-and-set on
``updated_at``. Duplicate deliveries are harmless: the lease claim inside the
grader refuses a second concurrent run (``EvaluationBusyError`` -> ``RETRY``),
and a finished report makes the grader return ``None``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings
from src.core.trace_logging import trace_event
from src.modules.interviews.agents.evaluator.grading import EvaluationGradingError, NoGradableTurnsError
from src.modules.interviews.agents.evaluator.report import (
    EvaluationBusyError,
    EvaluationServiceError,
    evaluate_closed_session,
    get_session_evaluation,
)
from src.modules.interviews.agents.evaluator.report_notifications import (
    notify_report_failed,
    notify_report_not_gradable,
)
from src.modules.interviews.jobs import retry_policy
from src.modules.interviews.jobs.retry_policy import TransientJobError, retry_delay_seconds, try_advisory_lock

logger = logging.getLogger(__name__)

__all__ = [
    "EVALUATE_TASK_NAME",
    "TransientEvaluationError",
    "after_report",
    "enqueue_evaluation",
    "evaluation_status",
    "has_gradable_answer",
    "job_state",
    "mark_queued",
    "max_attempts",
    "reconcile_evaluations",
    "reconcile_loop",
    "run_evaluation_job",
    "schedule_evaluation",
]

#: Celery task name; routed to its own queue (celery_app.py).
EVALUATE_TASK_NAME = "interview.evaluation.grade_session"
#: Wait this long when another run holds the lease.
RETRY_IN_SECONDS = 60
#: The grader's lease is 10 minutes; a QUEUED/PROCESSING job older than this is stale.
LEASE_SECONDS = 600
#: A worker's own retry that is this late never happened (lost broker message).
RETRY_SLACK_SECONDS = 180
#: The reconciler ignores sessions closed less than this ago (dispatch in flight).
RECONCILE_GRACE_SECONDS = 30
#: ... and longer ago than this. The crash window is seconds; a wide window
#: would grade every pre-feature session at provider cost.
RECONCILE_WINDOW_HOURS = 6
RECONCILE_LIMIT = 20
#: Dispatches per session before the reconciler gives up for good.
MAX_DISPATCHES = 5
RECONCILE_LOCK_KEY = "interview-evaluation:reconcile"

# Terminal reasons.
NOTHING_TO_GRADE = "nothing_to_grade"
UNREADABLE_TRANSCRIPT = "unreadable_transcript"
NOT_GRADABLE_REASONS = (NOTHING_TO_GRADE, UNREADABLE_TRANSCRIPT)


class TransientEvaluationError(TransientJobError):
    """Retry later; the failure has already been recorded on the job."""

    def __init__(self, message: str, *, retry_in: int) -> None:
        super().__init__(message)
        self.retry_in = retry_in


def max_attempts() -> int:
    return max(1, int(get_settings().interview_evaluation_max_attempts))


# ---------------------------------------------------------------- gradable?

# The same rule the grader applies when it builds its turn list: a main
# question (not the greeting, not the closing Q&A) that was put to the
# candidate and holds an answer, either on the turn or as a chat message.
# ``report._evaluate_closed_session`` defaults a missing stage to WARM_UP for
# turn 0 and DEEP_DIVE otherwise; mirrored here.
_GRADABLE_SQL = """
SELECT 1
FROM interview_turns t
WHERE t.session_id = :sid
  AND UPPER(COALESCE(t.status, '')) NOT IN ('PLANNED', 'SKIPPED')
  AND COALESCE(NULLIF(t.question_snapshot->>'stage', ''),
               CASE WHEN t.turn_index = 0 THEN 'WARM_UP' ELSE 'DEEP_DIVE' END) NOT IN ('WARM_UP', 'CLOSING')
  AND (COALESCE(t.answer_text, '') <> '' OR EXISTS (
        SELECT 1 FROM interview_chat_messages m
        WHERE m.turn_id = t.id AND m.role = 'user'
          AND COALESCE(m.message_type, 'CANDIDATE_ANSWER') = 'CANDIDATE_ANSWER'))
LIMIT 1
"""


_ANY_CANDIDATE_MESSAGE_SQL = (
    "SELECT 1 FROM interview_chat_messages m WHERE m.session_id = :sid AND m.role = 'user' LIMIT 1"
)
_SESSION_STATUS_SQL = "SELECT status FROM interview_sessions WHERE id = :sid"


async def has_gradable_answer(db: AsyncSession, session_id: str) -> bool:
    return bool(await db.scalar(text(_GRADABLE_SQL), {"sid": str(session_id)}))


# ---------------------------------------------------------------- job state

_STATE_SQL = """
SELECT status, permanent, failure_reason, attempt_count, dispatch_count, next_retry_at, lease_until,
       notified_at, updated_at
FROM interview_evaluation_jobs WHERE session_id = :sid
"""


def _iso(value: Any) -> str | None:
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=UTC)).isoformat()
    return str(value) if value else None


async def job_state(db: AsyncSession, session_id: str) -> dict[str, Any] | None:
    """The job row for ``session_id`` as a plain dict, or ``None`` if never queued."""
    row = (await db.execute(text(_STATE_SQL), {"sid": str(session_id)})).mappings().one_or_none()
    return dict(row) if row else None


# Queue (or re-queue) one session. The row is created on first use; on
# conflict the guards decide: never over DONE, never over a running lease,
# and a permanent failure or NOT_GRADABLE only when ``manual`` (a person asked
# for another attempt). ``seen`` makes the write compare-and-set on
# ``updated_at`` for the reconciler. ``dispatch_count`` restarts at 1 on a
# manual request, so a person's request is never refused as "exhausted".
_QUEUE_SQL = """
INSERT INTO interview_evaluation_jobs
    (session_id, status, lease_until, attempt_count, last_error, permanent, failure_reason,
     dispatch_count, next_retry_at, updated_at)
VALUES (:sid, 'QUEUED', now(), 0, NULL, false, NULL, 1, NULL, now())
ON CONFLICT (session_id) DO UPDATE
SET status = 'QUEUED',
    permanent = false,
    failure_reason = NULL,
    next_retry_at = NULL,
    lease_until = now(),
    dispatch_count = CASE WHEN :manual THEN 1 ELSE interview_evaluation_jobs.dispatch_count + 1 END,
    updated_at = now()
WHERE interview_evaluation_jobs.status <> 'DONE'
  AND NOT (interview_evaluation_jobs.status = 'PROCESSING' AND interview_evaluation_jobs.lease_until > now())
  AND (:manual OR (NOT interview_evaluation_jobs.permanent
                   AND interview_evaluation_jobs.status <> 'NOT_GRADABLE'))
  {seen_guard}
RETURNING status, dispatch_count, attempt_count
"""
_SEEN_GUARD = "AND interview_evaluation_jobs.updated_at = CAST(:seen AS timestamptz)"


async def mark_queued(
    db: AsyncSession, session_id: str, *, reason: str = "closed", manual: bool = False, seen: Any = None
) -> dict[str, Any] | None:
    """Record the dispatch durably and commit, before the task is sent.

    Returns the new state, or ``None`` when a guard refused (finished, running,
    or settled for good without a manual request): then nothing is dispatched.
    """
    params: dict[str, Any] = {"sid": str(session_id), "manual": bool(manual)}
    guard = ""
    if seen is not None:
        guard = _SEEN_GUARD
        params["seen"] = seen
    row = (await db.execute(text(_QUEUE_SQL.format(seen_guard=guard)), params)).mappings().one_or_none()
    await db.commit()
    if row is None:
        return None
    trace_event(
        "interviewer", "evaluation_job_queued", session_id=str(session_id), reason=reason, manual=bool(manual),
        dispatches=int(row["dispatch_count"] or 0),
    )
    return dict(row)


# A terminal write after the grader failed. ``report.py`` has already written
# FAILED with ``last_error``; this adds the classification. Never over DONE.
_SETTLE_SQL = """
UPDATE interview_evaluation_jobs
SET status = :status, permanent = :permanent, failure_reason = :reason, last_error = :error,
    next_retry_at = :next_retry_at, lease_until = now(), notified_at = CASE WHEN :notified THEN now() ELSE notified_at END,
    updated_at = now()
WHERE session_id = :sid AND status <> 'DONE'
RETURNING status
"""


async def _settle(
    db: AsyncSession,
    session_id: str,
    *,
    status: str,
    permanent: bool,
    reason: str,
    error: str,
    next_retry_at: datetime | None = None,
    notified: bool = False,
) -> bool:
    row = await db.scalar(
        text(_SETTLE_SQL),
        {
            "sid": str(session_id), "status": status, "permanent": permanent, "reason": reason,
            "error": error[:2000], "next_retry_at": next_retry_at, "notified": notified,
        },
    )
    return row is not None


# -------------------------------------------------------------------- run


def _is_not_gradable(exc: BaseException) -> str | None:
    """The terminal reason when ``exc`` says the session cannot be graded at all."""
    if isinstance(exc, NoGradableTurnsError):
        return UNREADABLE_TRANSCRIPT
    if isinstance(exc, EvaluationServiceError):
        message = str(exc)
        if "không đọc được" in message:
            return UNREADABLE_TRANSCRIPT
        if "chưa có lượt trả lời" in message or "không có câu hỏi nào" in message:
            return NOTHING_TO_GRADE
    return None


async def run_evaluation_job(
    db: AsyncSession,
    session_id: str,
    *,
    attempt: int = 1,
    max_attempts: int | None = None,
    engine: Any = None,
) -> dict[str, Any]:
    """Grade one closed session; safe to call repeatedly.

    Returns ``{"status": "DONE" | "NOT_GRADABLE" | "FAILED" | "RETRY", ...}``
    for the settled outcomes and raises :class:`TransientEvaluationError` when
    the caller should retry with backoff -- after recording the failure.
    """
    session_id = str(session_id)
    limit = max_attempts or globals()["max_attempts"]()
    session_status = await db.scalar(text(_SESSION_STATUS_SQL), {"sid": session_id})
    if session_status is None:
        # A task for a session that no longer exists (deleted, or a test
        # double's id that reached the broker): nothing to record anywhere.
        return {"sessionId": session_id, "status": "SKIPPED", "reason": "unknown_session"}
    state = await job_state(db, session_id)
    if state and state.get("status") == "DONE":
        return {"sessionId": session_id, "status": "DONE", "reason": "already_graded"}
    if state and state.get("status") == "NOT_GRADABLE":
        return {"sessionId": session_id, "status": "NOT_GRADABLE", "reason": state.get("failure_reason"), "skipped": True}
    if state and state.get("status") == "FAILED" and state.get("permanent"):
        return {"sessionId": session_id, "status": "FAILED", "permanent": True, "reason": state.get("failure_reason"),
                "skipped": True}

    if not await has_gradable_answer(db, session_id):
        # Nothing for the grader; said now, without a provider call.
        return await _not_gradable(db, session_id, reason=NOTHING_TO_GRADE, error="no gradable answer")

    try:
        result = await evaluate_closed_session(db, session_id, engine)
    except EvaluationBusyError as exc:
        # Another request or worker holds the lease: not a failure, come back.
        await db.rollback()
        trace_event("interviewer", "evaluation_job_busy", session_id=session_id, attempt=attempt)
        return {"sessionId": session_id, "status": "RETRY", "reason": "in_progress", "retry_in": RETRY_IN_SECONDS,
                "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - classified and recorded below
        await db.rollback()
        reason = _is_not_gradable(exc)
        if reason:
            return await _not_gradable(db, session_id, reason=reason, error=f"{type(exc).__name__}: {exc}")
        return await _record_failure(db, session_id, exc, attempt=attempt, limit=limit)

    if result is None:
        # Graded concurrently by someone else: their report stands.
        return {"sessionId": session_id, "status": "DONE", "reason": "already_graded"}
    report = await get_session_evaluation(db, session_id)
    await after_report(db, session_id, report, newly_graded=True)
    trace_event("interviewer", "evaluation_job_completed", session_id=session_id, attempt=attempt)
    return {"sessionId": session_id, "status": "DONE", "overallScore": (report or {}).get("overall_score")}


async def _not_gradable(db: AsyncSession, session_id: str, *, reason: str, error: str) -> dict[str, Any]:
    # The row may not exist yet (nothing-to-grade found before any claim).
    await db.execute(
        text(
            "INSERT INTO interview_evaluation_jobs (session_id, status, lease_until, attempt_count, updated_at) "
            "VALUES (:sid, 'NOT_GRADABLE', now(), 0, now()) ON CONFLICT (session_id) DO NOTHING"
        ),
        {"sid": session_id},
    )
    written = await _settle(
        db, session_id, status="NOT_GRADABLE", permanent=True, reason=reason, error=error, notified=True
    )
    if written:
        await notify_report_not_gradable(db, session_id, reason=reason)
    await db.commit()
    trace_event("interviewer", "evaluation_job_not_gradable", session_id=session_id, reason=reason)
    return {"sessionId": session_id, "status": "NOT_GRADABLE", "reason": reason}


async def _record_failure(
    db: AsyncSession, session_id: str, exc: BaseException, *, attempt: int, limit: int
) -> dict[str, Any]:
    """Write the classified failure; raise for a retry or return the permanent one."""
    kind = retry_policy.classify(exc)
    if isinstance(exc, EvaluationGradingError):
        # "Could not grade turn N": the provider may be down, or a grader bug
        # that every retry repeats. Indistinguishable here, so bounded retries.
        kind = "transient"
    elif isinstance(exc, EvaluationServiceError):
        # A validation refusal (session not closed, not found): no retry helps.
        kind = "permanent"
    permanent = kind == "permanent" or attempt >= limit
    reason = "rejected" if kind == "permanent" else ("attempts_exhausted" if permanent else "transient")
    error = f"{type(exc).__name__}: {exc}"[:500]
    delay = retry_delay_seconds(attempt)
    next_retry_at = None if permanent else datetime.now(UTC).replace(microsecond=0) + timedelta(seconds=delay)
    written = await _settle(
        db, session_id, status="FAILED", permanent=permanent, reason=reason, error=error,
        next_retry_at=next_retry_at, notified=permanent,
    )
    if permanent and written:
        await notify_report_failed(db, session_id, attempt=attempt, reason=reason)
    await db.commit()
    trace_event(
        "interviewer", "evaluation_job_failed", session_id=session_id, attempt=attempt, permanent=permanent,
        reason=reason, error_type=type(exc).__name__, error_message=str(exc)[:300],
    )
    if permanent:
        logger.error("grading of %s failed permanently (%s): %s", session_id, reason, error)
        return {"sessionId": session_id, "status": "FAILED", "permanent": True, "reason": reason, "error": error,
                "attempt": attempt}
    raise TransientEvaluationError(error, retry_in=delay) from exc


# -------------------------------------------------------------- after report


async def after_report(db: AsyncSession, session_id: str, report: dict[str, Any] | None, *, newly_graded: bool) -> None:
    """What follows a persisted report, on every path (API, admin, worker).

    Question Bank proposals are generated only after the session is closed and
    scored (the worker re-checks both and is idempotent). Memory extraction
    (V2 spec §9) is a durable job of its own: recorded in PostgreSQL before
    ``send_task``; if the broker refuses, it runs inline so the memory is not
    silently lost. Neither can undo a finished grade.
    """
    from src.modules.interviews.memory import candidate_memory, extraction_job
    from src.modules.interviews.question_bank.suggestions import enqueue_session_question_suggestions

    enqueue_session_question_suggestions(session_id)
    if not newly_graded or candidate_memory.enabled() != "readwrite":
        return
    if await extraction_job.mark_queued(db, session_id) is not None:
        if not extraction_job.enqueue_memory_extraction(session_id):
            await candidate_memory.extract_after_session(db, session_id, evaluation=report)


# ------------------------------------------------------------------ dispatch


def enqueue_evaluation(session_id: str) -> bool:
    """Send the task; a broker error is reported, never raised."""
    try:
        from src.workers.celery_app import celery_app

        celery_app.send_task(EVALUATE_TASK_NAME, args=[{"session_id": str(session_id)}])
        trace_event("interviewer", "evaluation_job_enqueued", session_id=str(session_id))
        return True
    except Exception:
        logger.exception("Could not enqueue grading for %s", session_id)
        trace_event("interviewer", "evaluation_job_enqueue_failed", session_id=str(session_id))
        return False


async def schedule_evaluation(
    db: AsyncSession,
    session_id: str,
    *,
    reason: str = "closed",
    manual: bool = False,
    enqueue: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Queue grading for a closed session; call after the close is committed.

    ``{"scheduled": bool, "dispatched": bool, "status": ...}``. A session with
    nothing to grade is settled ``NOT_GRADABLE`` at once (the candidate is
    told) and nothing is sent. When the broker refuses, the job stays
    ``QUEUED`` for the reconciler; the caller may fall back to grading inline.
    Never raises: a session close must not fail over its grading.
    """
    session_id = str(session_id)
    # Resolved at call time so a test can replace the module's dispatcher:
    # a default bound at definition would still reach the real broker.
    send = enqueue or enqueue_evaluation
    try:
        if not await has_gradable_answer(db, session_id):
            state = await job_state(db, session_id)
            if state and state.get("status") in ("DONE", "NOT_GRADABLE"):
                return {"scheduled": False, "dispatched": False, "status": state["status"]}
            if not await db.scalar(text(_ANY_CANDIDATE_MESSAGE_SQL), {"sid": session_id}):
                # Never got past the lobby (a failed start): nothing to tell
                # the candidate about; the report page already explains it.
                return {"scheduled": False, "dispatched": False, "status": "NONE", "reason": "never_started"}
            await _not_gradable(db, session_id, reason=NOTHING_TO_GRADE, error="no gradable answer")
            return {"scheduled": False, "dispatched": False, "status": "NOT_GRADABLE", "reason": NOTHING_TO_GRADE}
        state = await mark_queued(db, session_id, reason=reason, manual=manual)
        if state is None:
            current = await job_state(db, session_id)
            return {"scheduled": False, "dispatched": False, "status": (current or {}).get("status") or "NONE"}
        dispatched = send(session_id)
        return {"scheduled": True, "dispatched": dispatched, "status": "QUEUED"}
    except Exception:  # noqa: BLE001 - the reconciler picks up what this missed
        logger.exception("Could not schedule grading for %s", session_id)
        try:
            await db.rollback()
        except Exception:  # noqa: BLE001
            pass
        return {"scheduled": False, "dispatched": False, "status": "ERROR"}


# ------------------------------------------------------------- read status


async def evaluation_status(db: AsyncSession, session_id: str) -> dict[str, Any]:
    """What the report page (and the history list) shows about grading.

    ``status``: NONE | PENDING | GRADED | FAILED | NOT_GRADABLE. Nothing
    operational (``last_error``) leaves here: this is the candidate's view.
    """
    session_id = str(session_id)
    if await db.scalar(text("SELECT 1 FROM interview_evaluations WHERE session_id = :sid"), {"sid": session_id}):
        return {"status": "GRADED", "permanent": False, "reason": None, "attempt": None, "nextRetryAt": None}
    state = await job_state(db, session_id)
    if not state:
        return {"status": "NONE", "permanent": False, "reason": None, "attempt": 0, "nextRetryAt": None}
    raw = str(state.get("status") or "").upper()
    attempt = int(state.get("attempt_count") or 0)
    if raw in ("QUEUED", "PROCESSING"):
        return {"status": "PENDING", "permanent": False, "reason": None, "attempt": attempt, "nextRetryAt": None,
                "since": _iso(state.get("updated_at"))}
    if raw == "NOT_GRADABLE":
        return {"status": "NOT_GRADABLE", "permanent": True, "reason": state.get("failure_reason"), "attempt": attempt,
                "nextRetryAt": None}
    if raw == "FAILED":
        return {"status": "FAILED", "permanent": bool(state.get("permanent")), "reason": state.get("failure_reason"),
                "attempt": attempt, "nextRetryAt": _iso(state.get("next_retry_at"))}
    # DONE without a report row: the report was deleted (admin); treat as none.
    return {"status": "NONE", "permanent": False, "reason": None, "attempt": attempt, "nextRetryAt": None}


# ---------------------------------------------------------- reconciliation

# Closed inside the window, past the grace period, no report, something to
# grade, and a job that is missing, stale, or failed transiently with a retry
# that never came. Least recently touched first.
_RECONCILE_SQL = f"""
SELECT s.id AS session_id, j.status, j.permanent, j.dispatch_count, j.next_retry_at, j.updated_at
FROM interview_sessions s
LEFT JOIN interview_evaluation_jobs j ON j.session_id = s.id
WHERE UPPER(COALESCE(s.status, '')) = 'CLOSED'
  AND s.ended_at >= now() - make_interval(hours => :hours)
  AND s.ended_at <= now() - make_interval(secs => :grace)
  AND NOT EXISTS (SELECT 1 FROM interview_evaluations e WHERE e.session_id = s.id)
  AND (
        j.session_id IS NULL
     OR (j.status IN ('QUEUED', 'PROCESSING') AND j.updated_at < now() - make_interval(secs => :lease))
     OR (j.status = 'FAILED' AND NOT j.permanent
         AND COALESCE(j.next_retry_at, j.updated_at) < now() - make_interval(secs => :slack))
  )
  AND EXISTS ({_GRADABLE_SQL.replace(":sid", "s.id")})
ORDER BY COALESCE(j.updated_at, s.ended_at) ASC
LIMIT :limit
"""


async def reconcile_evaluations(
    db: AsyncSession,
    *,
    limit: int = RECONCILE_LIMIT,
    grace_seconds: int = RECONCILE_GRACE_SECONDS,
    lease_seconds: int = LEASE_SECONDS,
    slack_seconds: int = RETRY_SLACK_SECONDS,
    window_hours: int = RECONCILE_WINDOW_HOURS,
    max_dispatches: int = MAX_DISPATCHES,
    enqueue: Callable[[str], bool] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Re-dispatch closed sessions whose grading never started or never finished.

    Closes the crash window between the session close and ``send_task``, and
    recovers from a broker that was down, a worker that died mid-run and a
    retry that was lost. Bounded: the last ``window_hours`` only, ``limit``
    sessions per sweep, ``max_dispatches`` per session (then permanently
    failed and the candidate told). One sweep at a time across replicas; each
    write is compare-and-set on the ``updated_at`` the sweep read.
    """
    send = enqueue or enqueue_evaluation
    if not dry_run and not await try_advisory_lock(db, RECONCILE_LOCK_KEY):
        await db.rollback()
        return {"status": "SKIPPED", "reason": "sweep_in_progress"}
    rows = (
        await db.execute(
            text(_RECONCILE_SQL),
            {"hours": window_hours, "grace": grace_seconds, "lease": lease_seconds, "slack": slack_seconds,
             "limit": limit},
        )
    ).mappings().all()
    summary: dict[str, Any] = {
        "status": "DRY_RUN" if dry_run else "COMPLETE",
        "candidates": len(rows), "dispatched": 0, "exhausted": 0, "dispatch_failed": 0, "raced": 0,
    }
    planned: list[dict[str, Any]] = []
    for row in rows:
        session_id = str(row["session_id"])
        dispatches = int(row.get("dispatch_count") or 0)
        seen = row.get("updated_at")
        if dispatches >= max_dispatches:
            planned.append({"session_id": session_id, "action": "exhaust", "dispatches": dispatches})
            if dry_run:
                summary["exhausted"] += 1
                continue
            written = await _settle(
                db, session_id, status="FAILED", permanent=True, reason="dispatch_exhausted",
                error=f"re-dispatched {dispatches} times without a report", notified=True,
            )
            if written:
                await notify_report_failed(db, session_id, attempt=dispatches, reason="dispatch_exhausted")
                summary["exhausted"] += 1
                trace_event("interviewer", "evaluation_job_failed", session_id=session_id, permanent=True,
                            reason="dispatch_exhausted")
            else:
                summary["raced"] += 1
            continue
        planned.append({"session_id": session_id, "action": "dispatch", "dispatches": dispatches + 1})
        if dry_run:
            summary["dispatched"] += 1
            continue
        # The write first (compare-and-set), then the send: a refused write
        # means a worker moved first and nothing of ours is sent over it.
        state = await mark_queued(db, session_id, reason="reconciled", seen=seen)
        if state is None:
            summary["raced"] += 1
            continue
        if send(session_id):
            summary["dispatched"] += 1
        else:
            summary["dispatch_failed"] += 1
    if dry_run:
        summary["planned"] = planned
        await db.rollback()
        return summary
    await db.commit()  # releases the sweep lock
    if summary["dispatched"] or summary["exhausted"] or summary["raced"] or summary["dispatch_failed"]:
        trace_event("interviewer", "evaluation_jobs_reconciled", **{k: v for k, v in summary.items() if k != "status"})
    return summary


async def reconcile_loop(session_factory: Any, *, interval_seconds: float = 60.0) -> None:
    """Run the reconciler forever, every ``interval_seconds``; errors are logged, never fatal."""
    import asyncio

    while True:
        try:
            async with session_factory() as db:
                await reconcile_evaluations(db)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a sweep must not take the API down
            logger.exception("evaluation reconcile sweep failed")
        await asyncio.sleep(interval_seconds)
