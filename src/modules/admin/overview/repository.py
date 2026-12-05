"""Database reads for admin overview and practice reports."""

from datetime import datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.modules.admin.shared.query_constants import EFFECTIVE_SESSION_MODE

DEMO_MAX_MINUTES = 3


async def load_overview_counts(
    db: AsyncSession,
    *,
    start_date: datetime,
    end_date: datetime,
    interview_mode: str | None = None,
    job_profile_id: str | None = None,
) -> dict[str, int]:
    mode_filter = ""
    if interview_mode == "chat":
        mode_filter = "AND LOWER(COALESCE(s.mode, s.type, 'text')) IN ('text', 'chat')"
    elif interview_mode == "video":
        mode_filter = "AND LOWER(COALESCE(s.mode, s.type, 'text')) IN ('call', 'video')"
    elif interview_mode == "voice":
        mode_filter = "AND LOWER(COALESCE(s.mode, s.type, 'text')) = 'voice'"
    job_filter = "AND s.job_id = :job_id" if job_profile_id else ""
    params: dict[str, Any] = {"start": start_date, "end": end_date}
    if job_profile_id:
        params["job_id"] = job_profile_id
    candidates = await db.execute(
        text(
            "SELECT COUNT(DISTINCT s.user_id) FROM interview_sessions s "
            "WHERE s.started_at >= :start AND s.started_at < :end "
            "AND EXISTS (SELECT 1 FROM user_role_assignments ura "
            "WHERE ura.user_id = s.user_id AND ura.role = 'CANDIDATE') "
            f"{mode_filter} {job_filter}"
        ),
        params,
    )
    summary = await db.execute(
        text(
            "SELECT COUNT(*) AS total, "
            "COUNT(*) FILTER (WHERE UPPER(COALESCE(s.status, '')) <> 'CLOSED') AS active, "
            "COUNT(*) FILTER (WHERE UPPER(COALESCE(s.status, '')) = 'CLOSED') AS closed, "
            "COUNT(*) FILTER (WHERE UPPER(COALESCE(s.status, '')) = 'CLOSED' "
            "AND EXISTS (SELECT 1 FROM interview_evaluations e WHERE e.session_id = s.id)) AS graded "
            "FROM interview_sessions s WHERE s.started_at >= :start AND s.started_at < :end "
            f"{mode_filter} {job_filter}"
        ),
        params,
    )
    result = dict(summary.mappings().first() or {})
    return {
        "totalCandidates": int(candidates.scalar() or 0),
        "totalSessions": int(result.get("total") or 0),
        "activeSessions": int(result.get("active") or 0),
        "completedSessions": int(result.get("closed") or 0),
        "gradedSessions": int(result.get("graded") or 0),
    }


async def load_overview_metrics(
    db: AsyncSession,
    *,
    start_date: datetime,
    end_date: datetime,
    interview_mode: str | None = None,
    job_profile_id: str | None = None,
    granularity: str = "day",
) -> dict[str, Any]:
    mode_filter = ""
    if interview_mode == "chat":
        mode_filter = "AND LOWER(COALESCE(s.mode, s.type, 'text')) IN ('text', 'chat')"
    elif interview_mode == "video":
        mode_filter = "AND LOWER(COALESCE(s.mode, s.type, 'text')) IN ('call', 'video')"
    elif interview_mode == "voice":
        mode_filter = "AND LOWER(COALESCE(s.mode, s.type, 'text')) = 'voice'"
    job_filter = "AND s.job_id = :job_id" if job_profile_id else ""
    params: dict[str, Any] = {"start": start_date, "end": end_date}
    if job_profile_id:
        params["job_id"] = job_profile_id
    # Granularity is selected from this fixed allowlist, never interpolated from user input.
    bucket = "hour" if granularity == "hour" else "week" if granularity == "week" else "day"
    candidates = await db.execute(
        text(
            "SELECT COUNT(DISTINCT s.user_id) FROM interview_sessions s "
            "WHERE s.started_at >= :start AND s.started_at < :end "
            "AND EXISTS (SELECT 1 FROM user_role_assignments ura "
            "WHERE ura.user_id = s.user_id AND ura.role = 'CANDIDATE') "
            f"{mode_filter} {job_filter}"
        ),
        params,
    )
    sessions = await db.execute(
        text(
            f"""
            SELECT COUNT(*) AS total,
                   COUNT(*) FILTER (WHERE UPPER(COALESCE(s.status, '')) <> 'CLOSED') AS active,
                   COUNT(*) FILTER (WHERE UPPER(COALESCE(s.status, '')) = 'CLOSED') AS closed,
                   COUNT(*) FILTER (
                       WHERE UPPER(COALESCE(s.status, '')) = 'CLOSED'
                         AND EXISTS (SELECT 1 FROM interview_evaluations e WHERE e.session_id = s.id)
                   ) AS graded,
                   COUNT(*) FILTER (WHERE {EFFECTIVE_SESSION_MODE} IN ('text', 'chat')) AS chat_count,
                   COUNT(*) FILTER (WHERE {EFFECTIVE_SESSION_MODE} = 'voice') AS voice_count,
                   COUNT(*) FILTER (WHERE {EFFECTIVE_SESSION_MODE} IN ('call', 'video')) AS video_count,
                   AVG(CASE WHEN s.ended_at IS NOT NULL AND s.started_at IS NOT NULL
                       THEN EXTRACT(EPOCH FROM (s.ended_at - s.started_at)) / 60.0 ELSE NULL END) AS avg_duration
            FROM interview_sessions s
            WHERE s.started_at >= :start AND s.started_at < :end {mode_filter} {job_filter}
            """
        ),
        params,
    )
    score = await db.execute(
        text(
            "SELECT AVG(ev.overall_score) FROM interview_sessions s "
            "LEFT JOIN LATERAL (SELECT e.overall_score FROM interview_evaluations e "
            "WHERE e.session_id = s.id ORDER BY e.evaluated_at DESC LIMIT 1) ev ON TRUE "
            "WHERE s.started_at >= :start AND s.started_at < :end AND ev.overall_score IS NOT NULL "
            f"{mode_filter} {job_filter}"
        ),
        params,
    )
    trend = await db.execute(
        text(
            f"SELECT date_trunc('{bucket}', s.started_at AT TIME ZONE 'Asia/Ho_Chi_Minh') AS bucket, COUNT(*) AS count "
            "FROM interview_sessions s "
            "WHERE s.started_at >= :start AND s.started_at < :end "
            f"{mode_filter} {job_filter} GROUP BY 1 ORDER BY 1 ASC"
        ),
        params,
    )
    return {
        "total_candidates": candidates.scalar() or 0,
        "sessions": dict(sessions.mappings().first() or {}),
        "average_score": score.scalar(),
        "monthly_trend": [dict(row) for row in trend.mappings().all()],
    }


async def fetch_rows(db: AsyncSession, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    """Read a collection of mappings; missing optional analytics tables return no rows."""
    try:
        return [dict(row) for row in (await db.execute(text(sql), params)).mappings().all()]
    except Exception:
        await db.rollback()
        return []


async def load_practice_data(
    db: AsyncSession, *, since: datetime, include_demo: bool, default_goal: int = 2
) -> tuple[list[dict[str, Any]], dict[str, int], list[dict[str, Any]]]:
    demo_filter = "" if include_demo else f"AND COALESCE(s.duration_minutes, 25) > {DEMO_MAX_MINUTES}"
    sessions_sql = f"""
WITH sess AS (
    SELECT s.id, s.user_id, s.status, s.started_at, s.duration_minutes,
           ev.id AS eval_id, ev.overall_score
    FROM interview_sessions s
    LEFT JOIN LATERAL (
        SELECT e.id, e.overall_score FROM interview_evaluations e
        WHERE e.session_id = s.id ORDER BY e.evaluated_at DESC LIMIT 1
    ) ev ON TRUE
    WHERE s.started_at >= :since {demo_filter}
),
answered AS (
    SELECT te.evaluation_id, COUNT(*) AS n
    FROM interview_turn_evaluations te
    JOIN interview_turns t ON t.id = te.turn_id
    WHERE te.evaluation_id IN (SELECT eval_id FROM sess WHERE eval_id IS NOT NULL)
      AND COALESCE(te.outcome, 'ANSWERED') = 'ANSWERED'
      AND COALESCE(t.question_snapshot->>'stage', '') NOT IN ('', 'WARM_UP', 'CLOSING')
      AND COALESCE(t.question_snapshot->'taxonomyTarget'->>'conceptId', '') <> 'warmup'
    GROUP BY te.evaluation_id
)
SELECT sess.id, sess.user_id, sess.status, sess.started_at, sess.eval_id, sess.overall_score,
       COALESCE(answered.n, 0) AS answered
FROM sess LEFT JOIN answered ON answered.evaluation_id = sess.eval_id
"""
    sessions = await fetch_rows(db, sessions_sql, {"since": since})
    user_ids = sorted({str(row["user_id"]) for row in sessions if row.get("user_id")})
    goals = (
        {
            str(row["id"]): int(row["goal"] or default_goal)
            for row in await fetch_rows(
                db,
                "SELECT id, practice_weekly_goal AS goal FROM users WHERE id = ANY(:ids)",
                {"ids": user_ids},
            )
        }
        if user_ids
        else {}
    )
    reports = await fetch_rows(
        db, "SELECT result FROM real_interview_reports WHERE created_at >= :since", {"since": since}
    )
    return sessions, goals, reports
