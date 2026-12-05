"""Grading as a durable background job (jobs/evaluation_job.py).

The session close queues the job and commits before the task is sent; the
worker classifies every outcome; nothing to grade or unreadable transcripts
end NOT_GRADABLE (told to the candidate, never retried); a refused request is
permanent at once, an outage is retried with backoff until the cap; the
reconciler re-dispatches what was lost, a bounded number of times.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from src.modules.interviews.agents.evaluator.grading import EvaluationGradingError, NoGradableTurnsError
from src.modules.interviews.agents.evaluator.report import EvaluationBusyError, EvaluationServiceError
from src.modules.interviews.jobs import evaluation_job as job


class _Rows:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows

    def one_or_none(self):
        return self._rows[0] if self._rows else None


class _DB:
    """The job table as the job sees it: one row per session, the guards of the
    real statements, and every statement logged in order."""

    def __init__(
        self,
        *,
        jobs: dict[str, dict] | None = None,
        gradable: bool = True,
        any_message: bool = True,
        report: bool = False,
        user_id: str | None = "u1",
        sweep_rows: list[dict] | None = None,
        sweep_lock: bool = True,
        session_exists: bool = True,
    ) -> None:
        self.session_exists = session_exists
        self.jobs: dict[str, dict] = {sid: dict(row) for sid, row in (jobs or {}).items()}
        self.gradable = gradable
        self.any_message = any_message
        self.report = report
        self.user_id = user_id
        self.sweep_rows = sweep_rows or []
        self.sweep_lock = sweep_lock
        self.log: list[Any] = []
        self.notifications: list[dict] = []

    async def scalar(self, statement: Any, params: dict | None = None):
        sql = " ".join(str(statement).split())
        params = params or {}
        if "pg_try_advisory_xact_lock" in sql:
            self.log.append("sweep_lock")
            return self.sweep_lock
        if "FROM interview_turns t WHERE t.session_id = :sid" in sql:
            return 1 if self.gradable else None
        if "FROM interview_chat_messages m WHERE m.session_id = :sid" in sql:
            return 1 if self.any_message else None
        if "SELECT 1 FROM interview_evaluations" in sql:
            return 1 if self.report else None
        if "SELECT user_id FROM interview_sessions" in sql:
            return self.user_id
        if "SELECT status FROM interview_sessions" in sql:
            return "CLOSED" if self.session_exists else None
        if sql.startswith("UPDATE interview_evaluation_jobs SET status = :status"):
            return self._settle(params)
        raise AssertionError(sql)

    async def execute(self, statement: Any, params: dict | None = None):
        sql = " ".join(str(statement).split())
        params = params or {}
        if sql.startswith("SELECT status, permanent, failure_reason"):
            row = self.jobs.get(params["sid"])
            return _Rows([dict(row)] if row else [])
        if sql.startswith("INSERT INTO interview_evaluation_jobs (session_id, status, lease_until, attempt_count, last_error, permanent"):
            return _Rows(self._queue(sql, params))
        if "VALUES (:sid, 'NOT_GRADABLE'" in sql:
            self.jobs.setdefault(params["sid"], {"status": "NOT_GRADABLE", "attempt_count": 0, "dispatch_count": 0})
            return _Rows([])
        if "INSERT INTO notifications" in sql:
            self.notifications.append(params)
            self.log.append(("notify", params["dedupe_key"]))
            return _Rows([])
        if "FROM interview_sessions s LEFT JOIN interview_evaluation_jobs j" in sql:
            self.log.append("sweep_query")
            return _Rows(self.sweep_rows)
        raise AssertionError(sql)

    def _queue(self, sql: str, params: dict) -> list[dict]:
        sid, manual = params["sid"], params["manual"]
        current = self.jobs.get(sid)
        if current is None:
            self.jobs[sid] = {"status": "QUEUED", "permanent": False, "failure_reason": None, "attempt_count": 0,
                              "dispatch_count": 1, "next_retry_at": None, "updated_at": "t1"}
            self.log.append(("write", "QUEUED"))
            return [dict(self.jobs[sid])]
        if current["status"] == "DONE":
            self.log.append(("refused", "done"))
            return []
        if current["status"] == "PROCESSING" and current.get("lease_valid"):
            self.log.append(("refused", "running"))
            return []
        if not manual and (current.get("permanent") or current["status"] == "NOT_GRADABLE"):
            self.log.append(("refused", "settled"))
            return []
        if ":seen" in sql and str(current.get("updated_at")) != str(params["seen"]):
            self.log.append(("refused", "seen"))
            return []
        current.update(status="QUEUED", permanent=False, failure_reason=None, next_retry_at=None,
                       dispatch_count=1 if manual else current.get("dispatch_count", 0) + 1, updated_at="t2")
        self.log.append(("write", "QUEUED"))
        return [dict(current)]

    def _settle(self, params: dict):
        current = self.jobs.get(params["sid"])
        if current is None or current["status"] == "DONE":
            self.log.append(("refused", "done"))
            return None
        current.update(status=params["status"], permanent=params["permanent"], failure_reason=params["reason"],
                       last_error=params["error"], next_retry_at=params["next_retry_at"])
        if params["notified"]:
            current["notified_at"] = "now"
        self.log.append(("write", params["status"]))
        return params["status"]

    async def commit(self) -> None:
        self.log.append("commit")

    async def rollback(self) -> None:
        self.log.append("rollback")


@pytest.fixture
def events(monkeypatch):
    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(job, "trace_event", lambda area, name, **kw: seen.append((name, kw)))
    monkeypatch.setattr(job, "max_attempts", lambda: 4)
    return seen


def _grader(monkeypatch, outcome):
    """``evaluate_closed_session`` replaced: ``outcome`` is a result, an exception, or a callable."""
    calls: list[str] = []

    async def fake(db, session_id, engine=None):
        calls.append(session_id)
        if callable(outcome) and not isinstance(outcome, type):
            return outcome(db)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(job, "evaluate_closed_session", fake)
    return calls


def _after_report(monkeypatch):
    seen: list[tuple[str, bool]] = []

    async def fake(db, session_id, report, *, newly_graded):
        seen.append((session_id, newly_graded))

    monkeypatch.setattr(job, "after_report", fake)

    async def report(db, session_id):
        return {"overall_score": 7.5}

    monkeypatch.setattr(job, "get_session_evaluation", report)
    return seen


# ------------------------------------------------------------------ queueing


@pytest.mark.asyncio
async def test_a_closed_session_is_queued_and_committed_before_the_task_is_sent(events) -> None:
    db = _DB()
    order: list[str] = []
    db.commit = _recording(db, order, "commit")  # type: ignore[method-assign]

    result = await job.schedule_evaluation(db, "s1", reason="completed", enqueue=lambda sid: order.append("sent") or True)

    assert result == {"scheduled": True, "dispatched": True, "status": "QUEUED"}
    assert order == ["commit", "sent"], "the dispatch is durable before the broker hears of it"
    assert db.jobs["s1"]["status"] == "QUEUED" and db.jobs["s1"]["attempt_count"] == 0


def _recording(db, order, name):
    async def commit():
        order.append(name)
        db.log.append("commit")

    return commit


@pytest.mark.asyncio
async def test_a_refused_broker_leaves_the_job_queued_for_the_reconciler(events) -> None:
    db = _DB()
    result = await job.schedule_evaluation(db, "s1", enqueue=lambda sid: False)
    assert result == {"scheduled": True, "dispatched": False, "status": "QUEUED"}
    assert db.jobs["s1"]["status"] == "QUEUED"


@pytest.mark.asyncio
async def test_nothing_to_grade_is_settled_at_once_and_the_candidate_told(events) -> None:
    db = _DB(gradable=False)
    sent: list[str] = []
    result = await job.schedule_evaluation(db, "s1", enqueue=lambda sid: sent.append(sid) or True)
    assert result["status"] == "NOT_GRADABLE" and result["reason"] == "nothing_to_grade"
    assert sent == [], "no task, no provider call"
    assert db.jobs["s1"]["status"] == "NOT_GRADABLE" and db.jobs["s1"]["permanent"] is True
    assert [entry[1] for entry in db.log if isinstance(entry, tuple) and entry[0] == "notify"] == [
        "interview-report:s1:not-gradable:nothing_to_grade"
    ]


@pytest.mark.asyncio
async def test_a_session_that_never_started_gets_no_job_and_no_notification(events) -> None:
    db = _DB(gradable=False, any_message=False)
    result = await job.schedule_evaluation(db, "s1", enqueue=lambda sid: True)
    assert result["status"] == "NONE" and result["reason"] == "never_started"
    assert db.jobs == {} and db.notifications == []


@pytest.mark.asyncio
async def test_queued_never_overwrites_done_and_revives_a_settled_job_only_by_hand(events) -> None:
    done = _DB(jobs={"s1": {"status": "DONE"}})
    assert await job.mark_queued(done, "s1") is None and done.jobs["s1"]["status"] == "DONE"
    assert await job.mark_queued(done, "s1", manual=True) is None

    settled = _DB(jobs={"s1": {"status": "FAILED", "permanent": True, "dispatch_count": 5, "updated_at": "t0"}})
    assert await job.mark_queued(settled, "s1") is None
    revived = await job.mark_queued(settled, "s1", manual=True)
    assert revived["status"] == "QUEUED" and revived["dispatch_count"] == 1, "a person's request is never 'exhausted'"

    not_gradable = _DB(jobs={"s1": {"status": "NOT_GRADABLE", "permanent": True, "updated_at": "t0"}})
    assert await job.mark_queued(not_gradable, "s1") is None
    assert (await job.mark_queued(not_gradable, "s1", manual=True))["status"] == "QUEUED"


@pytest.mark.asyncio
async def test_a_job_whose_lease_is_running_is_not_requeued(events) -> None:
    db = _DB(jobs={"s1": {"status": "PROCESSING", "lease_valid": True, "updated_at": "t0"}})
    assert await job.mark_queued(db, "s1", manual=True) is None


@pytest.mark.asyncio
async def test_scheduling_never_raises(events, monkeypatch) -> None:
    class _Broken(_DB):
        async def scalar(self, *a, **k):
            raise RuntimeError("db down")

    db = _Broken()
    assert (await job.schedule_evaluation(db, "s1", enqueue=lambda sid: True))["status"] == "ERROR"
    assert "rollback" in db.log


# --------------------------------------------------------------- the worker


@pytest.mark.asyncio
async def test_a_graded_session_runs_the_aftermath_once(events, monkeypatch) -> None:
    db = _DB(jobs={"s1": {"status": "QUEUED"}})
    calls = _grader(monkeypatch, SimpleNamespace(overall_score=7.5))
    after = _after_report(monkeypatch)

    result = await job.run_evaluation_job(db, "s1", attempt=1)

    assert result["status"] == "DONE" and result["overallScore"] == 7.5
    assert calls == ["s1"] and after == [("s1", True)]


@pytest.mark.asyncio
async def test_a_report_graded_concurrently_by_someone_else_stands(events, monkeypatch) -> None:
    db = _DB(jobs={"s1": {"status": "PROCESSING"}})
    _grader(monkeypatch, None)
    after = _after_report(monkeypatch)
    assert (await job.run_evaluation_job(db, "s1"))["reason"] == "already_graded"
    assert after == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state, status",
    [({"status": "DONE"}, "DONE"), ({"status": "NOT_GRADABLE", "failure_reason": "nothing_to_grade"}, "NOT_GRADABLE"),
     ({"status": "FAILED", "permanent": True, "failure_reason": "rejected"}, "FAILED")],
)
async def test_a_settled_job_delivered_again_does_not_grade(events, monkeypatch, state, status) -> None:
    db = _DB(jobs={"s1": state})
    calls = _grader(monkeypatch, SimpleNamespace())
    result = await job.run_evaluation_job(db, "s1")
    assert result["status"] == status and calls == []


@pytest.mark.asyncio
async def test_a_busy_lease_asks_for_a_retry_without_recording_a_failure(events, monkeypatch) -> None:
    db = _DB(jobs={"s1": {"status": "PROCESSING"}})
    _grader(monkeypatch, EvaluationBusyError("Báo cáo đang được tổng hợp."))
    result = await job.run_evaluation_job(db, "s1", attempt=1)
    assert result["status"] == "RETRY" and result["retry_in"] == job.RETRY_IN_SECONDS
    assert db.jobs["s1"]["status"] == "PROCESSING" and db.notifications == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc, reason",
    [
        (NoGradableTurnsError("không có lượt chuyên môn nào chấm được vì bản chép giọng nói không đọc được"),
         "unreadable_transcript"),
        (EvaluationServiceError("Không tạo được báo cáo: ... bản chép giọng nói không đọc được ..."),
         "unreadable_transcript"),
        (EvaluationServiceError("Phiên phỏng vấn s1 chưa có lượt trả lời chuyên môn nào để đánh giá."),
         "nothing_to_grade"),
    ],
)
async def test_unreadable_or_empty_sessions_end_not_gradable_and_tell_the_candidate(events, monkeypatch, exc, reason):
    db = _DB(jobs={"s1": {"status": "PROCESSING"}})
    _grader(monkeypatch, exc)
    result = await job.run_evaluation_job(db, "s1", attempt=1)
    assert result == {"sessionId": "s1", "status": "NOT_GRADABLE", "reason": reason}
    row = db.jobs["s1"]
    assert row["status"] == "NOT_GRADABLE" and row["permanent"] is True and row["failure_reason"] == reason
    assert db.notifications[0]["dedupe_key"] == f"interview-report:s1:not-gradable:{reason}"
    assert db.notifications[0]["data"].count("report_not_gradable") == 1


@pytest.mark.asyncio
async def test_a_grader_that_could_not_score_a_turn_is_retried_then_given_up_on(events, monkeypatch) -> None:
    db = _DB(jobs={"s1": {"status": "PROCESSING"}})
    _grader(monkeypatch, EvaluationGradingError("Không chấm được lượt 4 (SQL). Vui lòng thử lại sau."))

    with pytest.raises(job.TransientEvaluationError) as first:
        await job.run_evaluation_job(db, "s1", attempt=1, max_attempts=4)
    row = db.jobs["s1"]
    assert row["status"] == "FAILED" and row["permanent"] is False and row["failure_reason"] == "transient"
    assert isinstance(row["next_retry_at"], datetime) and row["next_retry_at"] > datetime.now(UTC)
    assert first.value.retry_in >= 30
    assert db.notifications == [], "a retry in progress is not a failure to announce"

    db.jobs["s1"]["status"] = "PROCESSING"
    result = await job.run_evaluation_job(db, "s1", attempt=4, max_attempts=4)
    assert result["status"] == "FAILED" and result["permanent"] is True and result["reason"] == "attempts_exhausted"
    assert db.notifications[-1]["dedupe_key"] == "interview-report:s1:failed:4"
    assert any(name == "evaluation_job_failed" and kw["permanent"] for name, kw in events)


@pytest.mark.asyncio
async def test_a_refused_provider_request_is_permanent_at_once(events, monkeypatch) -> None:
    class AuthenticationError(Exception):
        pass

    db = _DB(jobs={"s1": {"status": "PROCESSING"}})
    _grader(monkeypatch, AuthenticationError("401"))
    result = await job.run_evaluation_job(db, "s1", attempt=1, max_attempts=4)
    assert result["status"] == "FAILED" and result["permanent"] is True and result["reason"] == "rejected"
    assert db.notifications[0]["dedupe_key"] == "interview-report:s1:failed:1"


@pytest.mark.asyncio
async def test_an_outage_is_transient(events, monkeypatch) -> None:
    db = _DB(jobs={"s1": {"status": "PROCESSING"}})
    _grader(monkeypatch, ConnectionError("provider down"))
    with pytest.raises(job.TransientEvaluationError):
        await job.run_evaluation_job(db, "s1", attempt=2, max_attempts=4)
    assert db.jobs["s1"]["failure_reason"] == "transient"


@pytest.mark.asyncio
async def test_nothing_to_grade_is_found_before_the_grader_is_called(events, monkeypatch) -> None:
    db = _DB(jobs={"s1": {"status": "QUEUED"}}, gradable=False)
    calls = _grader(monkeypatch, SimpleNamespace())
    result = await job.run_evaluation_job(db, "s1")
    assert result["status"] == "NOT_GRADABLE" and calls == []


@pytest.mark.asyncio
async def test_a_task_for_a_session_that_does_not_exist_is_skipped(events, monkeypatch) -> None:
    """Seen on the dev broker: a test double's id ("abandoned-1") reached the real queue and the
    worker crashed on the job table's foreign key. Nothing is recorded for an unknown session."""
    db = _DB(session_exists=False)
    calls = _grader(monkeypatch, SimpleNamespace())
    result = await job.run_evaluation_job(db, "abandoned-1")
    assert result == {"sessionId": "abandoned-1", "status": "SKIPPED", "reason": "unknown_session"}
    assert calls == [] and db.jobs == {} and db.notifications == []


@pytest.mark.asyncio
async def test_a_notification_is_never_written_without_a_user(events, monkeypatch) -> None:
    db = _DB(jobs={"s1": {"status": "PROCESSING"}}, user_id=None)
    _grader(monkeypatch, NoGradableTurnsError("x"))
    await job.run_evaluation_job(db, "s1")
    assert db.notifications == []


# --------------------------------------------------------------- the status


@pytest.mark.asyncio
async def test_the_candidate_view_of_the_job(events) -> None:
    assert (await job.evaluation_status(_DB(report=True), "s1"))["status"] == "GRADED"
    assert (await job.evaluation_status(_DB(), "s1"))["status"] == "NONE"
    pending = await job.evaluation_status(_DB(jobs={"s1": {"status": "QUEUED", "attempt_count": 0}}), "s1")
    assert pending["status"] == "PENDING"
    failed = await job.evaluation_status(
        _DB(jobs={"s1": {"status": "FAILED", "permanent": False, "failure_reason": "transient", "attempt_count": 2,
                         "next_retry_at": datetime(2026, 11, 28, 10, 0, tzinfo=UTC), "last_error": "secret"}}),
        "s1",
    )
    assert failed == {"status": "FAILED", "permanent": False, "reason": "transient", "attempt": 2,
                      "nextRetryAt": "2026-11-28T10:00:00+00:00"}
    assert "secret" not in str(failed)
    not_gradable = await job.evaluation_status(
        _DB(jobs={"s1": {"status": "NOT_GRADABLE", "failure_reason": "unreadable_transcript"}}), "s1"
    )
    assert not_gradable["status"] == "NOT_GRADABLE" and not_gradable["reason"] == "unreadable_transcript"


# ------------------------------------------------------------ reconciliation


def _candidate(sid: str, **state) -> dict:
    return {"session_id": sid, "status": None, "permanent": False, "dispatch_count": 0, "next_retry_at": None,
            "updated_at": None, **state}


@pytest.mark.asyncio
async def test_the_reconciler_requeues_lost_jobs_and_sends_them(events) -> None:
    db = _DB(
        jobs={"s2": {"status": "FAILED", "permanent": False, "dispatch_count": 2, "updated_at": "t0"}},
        sweep_rows=[_candidate("s1"), _candidate("s2", status="FAILED", dispatch_count=2, updated_at="t0")],
    )
    sent: list[str] = []
    summary = await job.reconcile_evaluations(db, enqueue=lambda sid: sent.append(sid) or True)
    assert summary["dispatched"] == 2 and sent == ["s1", "s2"]
    assert db.jobs["s1"]["status"] == "QUEUED" and db.jobs["s2"]["dispatch_count"] == 3
    assert db.log[0] == "sweep_lock" and db.log[-1] == "commit"


@pytest.mark.asyncio
async def test_the_reconciler_gives_up_after_max_dispatches_and_tells_the_candidate(events) -> None:
    db = _DB(
        jobs={"s1": {"status": "FAILED", "permanent": False, "dispatch_count": 5, "updated_at": "t0"}},
        sweep_rows=[_candidate("s1", status="FAILED", dispatch_count=5, updated_at="t0")],
    )
    sent: list[str] = []
    summary = await job.reconcile_evaluations(db, enqueue=lambda sid: sent.append(sid) or True)
    assert summary["exhausted"] == 1 and sent == []
    assert db.jobs["s1"]["permanent"] is True and db.jobs["s1"]["failure_reason"] == "dispatch_exhausted"
    assert db.notifications[0]["dedupe_key"] == "interview-report:s1:failed:5"


@pytest.mark.asyncio
async def test_the_reconciler_write_is_compare_and_set(events) -> None:
    """A worker moved the job between the read and the write: nothing of ours goes over it, nothing is sent."""
    db = _DB(
        jobs={"s1": {"status": "PROCESSING", "dispatch_count": 1, "updated_at": "moved"}},
        sweep_rows=[_candidate("s1", status="QUEUED", dispatch_count=1, updated_at="t0")],
    )
    sent: list[str] = []
    summary = await job.reconcile_evaluations(db, enqueue=lambda sid: sent.append(sid) or True)
    assert summary["raced"] == 1 and sent == [] and db.jobs["s1"]["status"] == "PROCESSING"


@pytest.mark.asyncio
async def test_one_sweep_at_a_time_and_a_dry_run_writes_nothing(events) -> None:
    busy = _DB(sweep_rows=[_candidate("s1")], sweep_lock=False)
    assert (await job.reconcile_evaluations(busy, enqueue=lambda sid: True))["status"] == "SKIPPED"
    dry = _DB(sweep_rows=[_candidate("s1"), _candidate("s2", dispatch_count=5, updated_at="t0")])
    summary = await job.reconcile_evaluations(dry, enqueue=lambda sid: True, dry_run=True)
    assert summary["status"] == "DRY_RUN" and summary["dispatched"] == 1 and summary["exhausted"] == 1
    assert dry.jobs == {} and [a["action"] for a in summary["planned"]] == ["dispatch", "exhaust"]


def test_the_reconciler_query_is_bounded_and_skips_what_the_worker_still_owns() -> None:
    sql = " ".join(job._RECONCILE_SQL.split())
    assert "s.ended_at >= now() - make_interval(hours => :hours)" in sql
    assert "s.ended_at <= now() - make_interval(secs => :grace)" in sql
    assert "NOT EXISTS (SELECT 1 FROM interview_evaluations e WHERE e.session_id = s.id)" in sql
    assert "j.status IN ('QUEUED', 'PROCESSING') AND j.updated_at < now() - make_interval(secs => :lease)" in sql
    assert "j.status = 'FAILED' AND NOT j.permanent" in sql
    assert "LIMIT :limit" in sql
