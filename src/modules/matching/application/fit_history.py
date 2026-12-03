"""Persist and read the authenticated candidate's latest CV–JD fit per job."""

import json
import logging
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.modules.matching.domain.schemas import MatchResult

logger = logging.getLogger(__name__)


def fit_counts(result: MatchResult) -> tuple[int, int]:
    applicable = [item for item in result.requirement_results if item.status != "not_applicable"]
    return sum(item.status == "met" for item in applicable), len(applicable)


async def save_latest_fit(db: AsyncSession, *, user_id: str, result: MatchResult) -> str | None:
    """Append a reviewable result snapshot and upsert the latest fit summary."""
    met, total = fit_counts(result)
    if total == 0:
        return None
    attempt_id = uuid4()
    result.fit_attempt_id = str(attempt_id)

    await db.execute(
        text(
            "INSERT INTO candidate_job_fit_attempts "
            "(id, user_id, job_id, cv_id, met, total, analyzed_at, result_snapshot) "
            "VALUES (:id, :user_id, :job_id, :cv_id, :met, :total, now(), CAST(:result_snapshot AS jsonb))"
        ),
        {
            "id": attempt_id,
            "user_id": user_id,
            "job_id": result.job_id,
            "cv_id": result.resume_id,
            "met": met,
            "total": total,
            "result_snapshot": json.dumps(result.model_dump(mode="json", by_alias=True)),
        },
    )
    await db.execute(
        text(
            "INSERT INTO candidate_job_fit_history "
            "(user_id, job_id, cv_id, met, total, analyzed_at, updated_at) "
            "VALUES (:user_id, :job_id, :cv_id, :met, :total, now(), now()) "
            "ON CONFLICT (user_id, job_id) DO UPDATE SET "
            "cv_id = EXCLUDED.cv_id, met = EXCLUDED.met, total = EXCLUDED.total, "
            "analyzed_at = now(), updated_at = now()"
        ),
        {
            "user_id": user_id,
            "job_id": result.job_id,
            "cv_id": result.resume_id,
            "met": met,
            "total": total,
        },
    )
    await db.commit()
    return str(attempt_id)


async def persist_candidate_fit(
    db: AsyncSession,
    *,
    user: dict,
    result: MatchResult,
    fit_attempt_id: str | None = None,
    update_existing: bool = False,
    require_existing: bool = False,
) -> str | None:
    """Create a new assessment, or update its existing row after clarification."""
    if "ADMIN" in (user.get("roles") or []):
        return None
    if update_existing and not fit_attempt_id:
        # Clarifications without a recorded matching run must not manufacture
        # a history entry. A new entry is created only by a fresh match.
        return None
    try:
        if update_existing:
            updated_id = await update_candidate_fit_attempt(
                db,
                user_id=str(user["sub"]),
                result=result,
                attempt_id=fit_attempt_id or "",
            )
            if require_existing and updated_id is None:
                raise ValueError("The matching attempt could not be updated")
            return updated_id
        return await save_latest_fit(db, user_id=str(user["sub"]), result=result)
    except Exception:  # noqa: BLE001 - new-match history is best effort; rescore updates can be strict
        await db.rollback()
        logger.exception("Could not persist candidate CV–JD fit history")
        if require_existing:
            raise
        return None


async def update_candidate_fit_attempt(
    db: AsyncSession, *, user_id: str, result: MatchResult, attempt_id: str
) -> str | None:
    """Update the snapshot for an existing assessment after clarification."""
    met, total = fit_counts(result)
    if total == 0:
        return None

    # Keep the identity attached to the result, so any snapshot opened later
    # continues to resolve to this same assessment and its clarification data.
    result.fit_attempt_id = attempt_id
    updated = await db.execute(
        text(
            "UPDATE candidate_job_fit_attempts SET "
            "met = :met, total = :total, analyzed_at = now(), "
            "result_snapshot = CAST(:result_snapshot AS jsonb) "
            "WHERE id = :attempt_id AND user_id = :user_id "
            "AND job_id = :job_id AND cv_id = :cv_id"
        ),
        {
            "attempt_id": attempt_id,
            "user_id": user_id,
            "job_id": result.job_id,
            "cv_id": result.resume_id,
            "met": met,
            "total": total,
            "result_snapshot": json.dumps(result.model_dump(mode="json", by_alias=True)),
        },
    )
    if updated.rowcount != 1:
        return None

    await db.execute(
        text(
            "INSERT INTO candidate_job_fit_history "
            "(user_id, job_id, cv_id, met, total, analyzed_at, updated_at) "
            "VALUES (:user_id, :job_id, :cv_id, :met, :total, now(), now()) "
            "ON CONFLICT (user_id, job_id) DO UPDATE SET "
            "cv_id = EXCLUDED.cv_id, met = EXCLUDED.met, total = EXCLUDED.total, "
            "analyzed_at = now(), updated_at = now()"
        ),
        {
            "user_id": user_id,
            "job_id": result.job_id,
            "cv_id": result.resume_id,
            "met": met,
            "total": total,
        },
    )
    await db.commit()
    return attempt_id


async def list_latest_fits(db: AsyncSession, *, user_id: str) -> list[dict[str, object]]:
    result = await db.execute(
        text(
            "SELECT fit.job_id, fit.cv_id, cv.filename AS cv_name, fit.met, fit.total, fit.analyzed_at, "
            "latest_attempt.id AS attempt_id "
            "FROM candidate_job_fit_history AS fit "
            "JOIN user_cvs AS cv ON cv.id = fit.cv_id AND cv.user_id = fit.user_id "
            "LEFT JOIN LATERAL ("
            "SELECT attempt.id FROM candidate_job_fit_attempts AS attempt "
            "WHERE attempt.user_id = fit.user_id AND attempt.job_id = fit.job_id AND attempt.cv_id = fit.cv_id "
            "ORDER BY attempt.analyzed_at DESC, attempt.id DESC LIMIT 1"
            ") AS latest_attempt ON TRUE "
            "WHERE fit.user_id = :user_id "
            "ORDER BY fit.analyzed_at DESC"
        ),
        {"user_id": user_id},
    )
    return [
        {
            "jobId": str(row["job_id"]),
            "cvId": str(row["cv_id"]),
            "cvName": row["cv_name"],
            "met": int(row["met"]),
            "total": int(row["total"]),
            "analyzedAt": row["analyzed_at"].isoformat(),
            "attemptId": str(row["attempt_id"]) if row["attempt_id"] is not None else None,
        }
        for row in result.mappings().all()
    ]


async def list_fit_attempts(
    db: AsyncSession, *, user_id: str, job_id: str, limit: int = 50
) -> list[dict[str, object]]:
    result = await db.execute(
        text(
            "SELECT attempt.id, attempt.job_id, attempt.cv_id, cv.filename AS cv_name, "
            "attempt.met, attempt.total, attempt.analyzed_at, "
            "attempt.result_snapshot IS NOT NULL AS has_snapshot "
            "FROM candidate_job_fit_attempts AS attempt "
            "LEFT JOIN user_cvs AS cv ON cv.id = attempt.cv_id AND cv.user_id = attempt.user_id "
            "WHERE attempt.user_id = :user_id AND attempt.job_id = :job_id "
            "ORDER BY attempt.analyzed_at DESC LIMIT :limit"
        ),
        {"user_id": user_id, "job_id": job_id, "limit": limit},
    )
    return [
        {
            "id": str(row["id"]),
            "jobId": str(row["job_id"]),
            "cvId": str(row["cv_id"]),
            "cvName": row["cv_name"],
            "met": int(row["met"]),
            "total": int(row["total"]),
            "analyzedAt": row["analyzed_at"].isoformat(),
            "hasSnapshot": bool(row["has_snapshot"]),
        }
        for row in result.mappings().all()
    ]


async def list_candidate_fit_attempts(
    db: AsyncSession, *, user_id: str, limit: int = 100
) -> list[dict[str, object]]:
    """Return this candidate's recent CV–JD matching history across all jobs."""
    result = await db.execute(
        text(
            "SELECT attempt.id, attempt.job_id, job.title AS job_title, attempt.cv_id, "
            "cv.filename AS cv_name, attempt.met, attempt.total, attempt.analyzed_at, "
            "attempt.result_snapshot IS NOT NULL AS has_snapshot "
            "FROM candidate_job_fit_attempts AS attempt "
            "LEFT JOIN user_cvs AS cv ON cv.id = attempt.cv_id AND cv.user_id = attempt.user_id "
            "LEFT JOIN job_descriptions AS job ON job.id = attempt.job_id "
            "WHERE attempt.user_id = :user_id "
            "ORDER BY attempt.analyzed_at DESC LIMIT :limit"
        ),
        {"user_id": user_id, "limit": limit},
    )
    return [
        {
            "id": str(row["id"]),
            "jobId": str(row["job_id"]),
            "jobTitle": row["job_title"],
            "cvId": str(row["cv_id"]),
            "cvName": row["cv_name"],
            "met": int(row["met"]),
            "total": int(row["total"]),
            "analyzedAt": row["analyzed_at"].isoformat(),
            "hasSnapshot": bool(row["has_snapshot"]),
        }
        for row in result.mappings().all()
    ]


async def get_fit_attempt(
    db: AsyncSession, *, user_id: str, attempt_id: str
) -> dict[str, object] | None:
    result = await db.execute(
        text(
            "SELECT attempt.id, attempt.job_id, attempt.cv_id, cv.filename AS cv_name, "
            "attempt.met, attempt.total, attempt.analyzed_at, attempt.result_snapshot "
            "FROM candidate_job_fit_attempts AS attempt "
            "LEFT JOIN user_cvs AS cv ON cv.id = attempt.cv_id AND cv.user_id = attempt.user_id "
            "WHERE attempt.user_id = :user_id AND attempt.id = :attempt_id"
        ),
        {"user_id": user_id, "attempt_id": attempt_id},
    )
    row = result.mappings().first()
    if row is None:
        return None
    return {
        "id": str(row["id"]),
        "jobId": str(row["job_id"]),
        "cvId": str(row["cv_id"]),
        "cvName": row["cv_name"],
        "met": int(row["met"]),
        "total": int(row["total"]),
        "analyzedAt": row["analyzed_at"].isoformat(),
        "resultSnapshot": row["result_snapshot"],
    }
