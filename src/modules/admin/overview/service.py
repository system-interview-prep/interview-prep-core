"""Build admin overview responses from repository data."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy.ext.asyncio import AsyncSession

from src.modules.admin.overview import practice_stats
from src.modules.admin.overview.repository import load_overview_counts, load_overview_metrics


def monthly_trend_items(rows: list[dict], granularity: str = "month") -> list[dict]:
    """Format trend buckets with an ISO timestamp for locale-aware frontend labels."""
    items = []
    for row in rows:
        bucket = row["bucket"]
        if bucket is None:
            continue
        if granularity == "month":
            month = f"{bucket.month:02d}/{bucket.year}"
            key = f"{bucket.year}-{bucket.month:02d}"
        else:
            timestamp = bucket.replace(tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")) if bucket.tzinfo is None else bucket
            month = timestamp.isoformat()
            key = timestamp.isoformat()
        items.append(
            {
                "month": month,
                "key": key,
                "count": int(row["count"] or 0),
            }
        )
    return sorted(items, key=lambda item: item["key"])


async def get_overview(
    db: AsyncSession,
    *,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    interview_mode: str | None = None,
    job_profile_id: str | None = None,
) -> dict:
    zone = ZoneInfo("Asia/Ho_Chi_Minh")
    now = datetime.now(zone)
    end = end_date or now + timedelta(microseconds=1)
    start = start_date or (end - timedelta(days=7))
    start = start.replace(tzinfo=zone) if start.tzinfo is None else start
    end = end.replace(tzinfo=zone) if end.tzinfo is None else end
    days = (end - start).total_seconds() / 86400
    granularity = "hour" if days <= 1 else "week" if days > 60 else "day"
    metrics = await load_overview_metrics(
        db,
        start_date=start.astimezone(UTC),
        end_date=end.astimezone(UTC),
        interview_mode=interview_mode,
        job_profile_id=job_profile_id,
        granularity=granularity,
    )
    previous_period = await load_overview_counts(
        db,
        start_date=(start - (end - start)).astimezone(UTC),
        end_date=start.astimezone(UTC),
        interview_mode=interview_mode,
        job_profile_id=job_profile_id,
    )
    sessions = metrics["sessions"]
    avg_duration = sessions.get("avg_duration")
    raw_score = metrics["average_score"]
    return {
        "success": True,
        "overview": {
            "totalCandidates": metrics["total_candidates"],
            "totalSessions": sessions.get("total") or 0,
            "activeSessions": sessions.get("active") or 0,
            "completedSessions": sessions.get("closed") or 0,
            "gradedSessions": sessions.get("graded") or 0,
            "averageScore": round(float(raw_score) * 10, 1) if raw_score is not None else None,
            "averageTurnaround": round(float(avg_duration), 1) if avg_duration else None,
            "sentimentScore": None,
            "monthlyTrend": monthly_trend_items(metrics["monthly_trend"], granularity),
            "modes": {
                "chat": sessions.get("chat_count") or 0,
                "voice": sessions.get("voice_count") or 0,
                "video": sessions.get("video_count") or 0,
            },
            "cohorts": [],
            "aiEngineStatus": None,
            "updatedAt": datetime.now(UTC).isoformat(),
            "range": {"startDate": start.isoformat(), "endDate": end.isoformat()},
            "granularity": granularity,
            "previousPeriod": previous_period,
        },
    }


async def get_practice(
    db: AsyncSession, *, weeks: int = 8, include_demo: bool = False
) -> dict:
    return {"success": True, **await practice_stats.practice_view(db, weeks=weeks, include_demo=include_demo)}
