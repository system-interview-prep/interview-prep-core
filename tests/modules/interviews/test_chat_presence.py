import importlib
from unittest.mock import AsyncMock, MagicMock

import pytest

# The package re-exports the APIRouter as `router`; load the module itself.
interviews_router = importlib.import_module("src.modules.interviews.api.router")



def _session(status="OPEN"):
    return {"id": "s1", "mode": "text", "experience_type": "interview_chat", "status": status}


@pytest.fixture
def owned(monkeypatch):
    holder = {"session": _session()}

    async def fake_owned(_db, _uid, _sid):
        return holder["session"]

    monkeypatch.setattr(interviews_router, "_owned_session", fake_owned)
    monkeypatch.setattr(interviews_router, "_require_runtime_mode", lambda *a, **k: None)
    return holder


@pytest.mark.asyncio
async def test_heartbeat_clears_the_left_mark_and_says_since_when_they_were_away(owned) -> None:
    db = AsyncMock()
    result = MagicMock()
    result.mappings.return_value.one_or_none.return_value = {
        "left_at": "2026-10-20T02:00:00+00:00", "paused_seconds": 95,
    }
    db.execute.return_value = result

    response = await interviews_router.chat_presence(
        "s1", interviews_router.ChatPresence(state="here"), {"sub": "u1"}, db
    )

    assert response == {
        "open": True, "awaySince": "2026-10-20T02:00:00+00:00", "pausedSeconds": 95, "graceMinutes": 10,
    }
    sql = str(db.execute.await_args.args[0])
    assert "- 'candidate_left_at'" in sql and "candidate_seen_at" in sql
    # The clock stood still while they were away: started_at moves by the time away (capped at the grace).
    assert "started_at + make_interval(secs => away.secs)" in sql
    assert "'paused_seconds'" in sql and "'first_started_at'" in sql
    assert db.execute.await_args.args[1]["max_pause"] == 600
    db.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_missed_heartbeat_counts_as_absence_only_past_the_threshold(owned) -> None:
    """Network lost: no "left" was sent, so absence is read from a stale heartbeat, minus the normal gap."""
    db = AsyncMock()
    result = MagicMock()
    result.mappings.return_value.one_or_none.return_value = {"left_at": None, "paused_seconds": 0}
    db.execute.return_value = result

    await interviews_router.chat_presence("s1", interviews_router.ChatPresence(state="here"), {"sub": "u1"}, db)

    sql = " ".join(str(db.execute.await_args.args[0]).split())
    params = db.execute.await_args.args[1]
    assert "candidate_seen_at' AS timestamptz) < now() - make_interval(secs => :missed)" in sql
    assert params["missed"] == 150 and params["beat"] == 60


@pytest.mark.asyncio
async def test_left_marks_the_session_once(owned) -> None:
    db = AsyncMock()
    response = await interviews_router.chat_presence(
        "s1", interviews_router.ChatPresence(state="left"), {"sub": "u1"}, db
    )
    assert response["awaySince"] is None
    sql = str(db.execute.await_args.args[0])
    assert "'{candidate_left_at}'" in sql
    assert "metadata->>'candidate_left_at' IS NULL" in sql


@pytest.mark.asyncio
async def test_closed_session_is_left_alone(owned) -> None:
    owned["session"] = _session("CLOSED")
    db = AsyncMock()
    response = await interviews_router.chat_presence(
        "s1", interviews_router.ChatPresence(state="here"), {"sub": "u1"}, db
    )
    assert response["open"] is False
    db.execute.assert_not_awaited()
