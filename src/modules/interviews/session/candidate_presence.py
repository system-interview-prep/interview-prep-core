"""The candidate's presence in an open room, and the clock while they are away.

A candidate who leaves abruptly (tab closed, network lost, browser crash) has
not ended the interview: the room is kept for ``CANDIDATE_LEFT_GRACE_MINUTES``
(``session_reaper``) with every AI cost frozen (the voice agent leaves the
room, a chat room costs nothing while idle), and **the interview clock stops**.

Every consumer of the clock -- the chat deadline, the pacing context, the
reaper's budget check, the voice agent, the frontend timer -- derives it from
``interview_sessions.started_at``. So the pause is one write: when the
candidate comes back, ``started_at`` moves forward by the time they were away
(capped at the grace period, after which the reaper has closed the room).
``metadata.first_started_at`` keeps the real start and ``metadata.paused_seconds``
the total pause, for the report and for admins.

Away time is measured from ``candidate_left_at`` (set by the page's "left" or
by the voice agent after its own 20 s grace), or, when the page could not say
goodbye (network lost), from a ``candidate_seen_at`` heartbeat older than
``MISSED_HEARTBEATS_SECONDS`` -- minus the normal heartbeat interval, which is
not absence.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# Mirrors the page's heartbeat (useChatPresence.ts: every 60 s).
HEARTBEAT_SECONDS = 60
#: A heartbeat older than this means the page went away without saying so.
MISSED_HEARTBEATS_SECONDS = 150


def _grace_seconds() -> int:
    from src.modules.interviews.session.session_reaper import CANDIDATE_LEFT_GRACE_MINUTES

    return CANDIDATE_LEFT_GRACE_MINUTES * 60


# One statement: clear the "left" mark, stamp the heartbeat, and shift the
# clock by the time away (0 when they were not away). ``old`` is the row
# before the write, so the RETURNING clause can say since when they were gone.
_RETURN_SQL = """
UPDATE interview_sessions s
SET metadata = (COALESCE(s.metadata, '{{}}'::jsonb) - 'candidate_left_at')
               || jsonb_build_object('candidate_seen_at', now()::text)
               || CASE WHEN away.secs > 0 THEN jsonb_build_object(
                      'paused_seconds', COALESCE((s.metadata->>'paused_seconds')::int, 0) + away.secs,
                      'first_started_at', COALESCE(s.metadata->>'first_started_at', s.started_at::text))
                  ELSE '{{}}'::jsonb END,
    started_at = CASE WHEN away.secs > 0 AND s.started_at IS NOT NULL
                      THEN s.started_at + make_interval(secs => away.secs) ELSE s.started_at END,
    updated_at = now()
FROM interview_sessions old,
     LATERAL (
        SELECT LEAST(:max_pause, GREATEST(0, FLOOR(EXTRACT(EPOCH FROM (now() - COALESCE(
            CAST(old.metadata->>'candidate_left_at' AS timestamptz),
            {heartbeat_gap}
            now()
        )))))) AS secs
     ) away
WHERE s.id = :sid AND old.id = s.id AND s.status = 'OPEN'
RETURNING old.metadata->>'candidate_left_at' AS left_at, away.secs AS paused_seconds
"""
_HEARTBEAT_GAP = """
            CASE WHEN CAST(old.metadata->>'candidate_seen_at' AS timestamptz)
                      < now() - make_interval(secs => :missed)
                 THEN CAST(old.metadata->>'candidate_seen_at' AS timestamptz) + make_interval(secs => :beat) END,
"""


async def candidate_returned(
    db: AsyncSession, session_id: str, *, heartbeat: bool = True
) -> dict[str, Any] | None:
    """Record that the candidate is (back) in the room; the clock resumes.

    ``heartbeat`` (chat) also reads absence from a stale ``candidate_seen_at``;
    the voice room only knows the agent's "left" mark. Returns ``{"left_at",
    "paused_seconds"}`` for an open session, ``None`` otherwise. Does not commit.
    """
    sql = _RETURN_SQL.format(heartbeat_gap=_HEARTBEAT_GAP if heartbeat else "")
    params: dict[str, Any] = {"sid": str(session_id), "max_pause": _grace_seconds()}
    if heartbeat:
        params.update({"missed": MISSED_HEARTBEATS_SECONDS, "beat": HEARTBEAT_SECONDS})
    row = (await db.execute(text(sql), params)).mappings().one_or_none()
    return dict(row) if row else None


async def candidate_left(db: AsyncSession, session_id: str) -> bool:
    """Mark the candidate as gone (once); the reaper closes the room after the grace. Does not commit."""
    result = await db.execute(
        text(
            "UPDATE interview_sessions SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), "
            "'{candidate_left_at}', to_jsonb(now()::text)), updated_at = now() "
            "WHERE id = :sid AND status = 'OPEN' AND metadata->>'candidate_left_at' IS NULL"
        ),
        {"sid": str(session_id)},
    )
    return bool(getattr(result, "rowcount", 0))
