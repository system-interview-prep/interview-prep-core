from unittest.mock import AsyncMock, MagicMock

import pytest

from src.modules.interviews.session import session_reaper
from src.modules.interviews.session.session_reaper import reap_abandoned_sessions


class _SessionContext:
    def __init__(self, db: AsyncMock) -> None:
        self.db = db

    async def __aenter__(self) -> AsyncMock:
        return self.db

    async def __aexit__(self, *_args: object) -> None:
        return None


@pytest.mark.asyncio
async def test_reaper_closes_expired_and_abandoned_sessions(monkeypatch) -> None:
    db = AsyncMock()
    result = MagicMock()
    result.all.return_value = [("expired-1",), ("abandoned-1",)]
    db.execute.return_value = result
    scheduled: list[str] = []

    async def schedule(_db, session_id, *, reason):
        scheduled.append((session_id, reason))
        return {"scheduled": True}

    monkeypatch.setattr(session_reaper, "schedule_evaluation", schedule)

    count = await reap_abandoned_sessions(lambda: _SessionContext(db))  # type: ignore[arg-type]

    assert count == 2
    sql = str(db.execute.await_args.args[0])
    assert "started_at + make_interval" in sql
    assert "updated_at < now() - interval '2 hours'" in sql
    assert "created_at" not in sql
    db.commit.assert_awaited_once()
    # Nobody opens the report page for a reaped session: grading is queued here, after the close is committed.
    assert scheduled == [("expired-1", "reaped"), ("abandoned-1", "reaped")]


@pytest.mark.asyncio
async def test_reaper_closes_rooms_the_candidate_left_as_candidate_left() -> None:
    db = AsyncMock()
    result = MagicMock()
    result.all.return_value = []
    db.execute.return_value = result

    await reap_abandoned_sessions(lambda: _SessionContext(db))  # type: ignore[arg-type]

    sql = str(db.execute.await_args.args[0])
    params = db.execute.await_args.args[1]
    assert "THEN 'CANDIDATE_LEFT'" in sql
    assert "metadata->>'candidate_left_at'" in sql
    # Chat rooms: no heartbeat for the grace period also counts as having left.
    assert "mode = 'text' AND metadata->>'candidate_seen_at'" in sql
    # Ten minutes away, frozen and with the clock stopped, before the room is closed.
    assert params == {"left_grace": 10}


@pytest.mark.asyncio
async def test_regular_chat_expiry_does_not_inherit_the_media_ten_minute_cleanup_grace():
    db = AsyncMock()
    db.execute.return_value.all = MagicMock(return_value=[])
    await reap_abandoned_sessions(lambda: _SessionContext(db))
    sql = " ".join(str(db.execute.await_args.args[0]).split())
    assert "COALESCE(experience_type, 'interview_chat') = 'interview_chat'" in sql
    assert "THEN 180 ELSE 0 END" in sql
    assert "ELSE interval '10 minutes' END <= now()" in sql


@pytest.mark.asyncio
async def test_reaper_counts_the_budget_from_the_opening_question() -> None:
    db = AsyncMock()
    result = MagicMock()
    result.all.return_value = []
    db.execute.return_value = result

    await reap_abandoned_sessions(lambda: _SessionContext(db))  # type: ignore[arg-type]

    sql = " ".join(str(db.execute.await_args.args[0]).split())
    # A session still in its lobby (no message yet) is never "out of time".
    assert (
        "EXISTS ( SELECT 1 FROM interview_chat_messages m WHERE m.session_id = interview_sessions.id ) "
        "AND started_at + make_interval"
    ) in sql
