"""Persistence of the camera feedback summary.

The summary lives in ``interview_sessions.metadata.vision_assessment`` (no new
table): it is the aggregate score, its components and a capped list of
observable events -- no frames, landmarks, images or transcript. It is read
when the report is served, so a summary that arrives after grading still
shows up, and re-grading the answers never touches it.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.modules.interviews.vision.contracts import (
    INSUFFICIENT_REASONS,
    STATUS_INSUFFICIENT,
    STATUS_SCORED,
)

METADATA_KEY = "vision_assessment"
MAX_SUMMARY_BYTES = 32_768


def validate_summary(summary: Any) -> dict | None:
    """The shape Core accepts from the worker; None when it must be refused."""
    if not isinstance(summary, dict):
        return None
    status = summary.get("status")
    score = summary.get("score")
    if status == STATUS_SCORED:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 100:
            return None
    elif status == STATUS_INSUFFICIENT:
        if score is not None or summary.get("reason") not in INSUFFICIENT_REASONS:
            return None
    else:
        return None
    if not isinstance(summary.get("rubric_version"), str) or not isinstance(summary.get("events", []), list):
        return None
    if len(json.dumps(summary, ensure_ascii=False, default=str)) > MAX_SUMMARY_BYTES:
        return None
    return summary


async def save_vision_assessment(db: AsyncSession, session_id: str, summary: dict) -> bool:
    stored = {**summary, "updated_at": datetime.now(UTC).isoformat()}
    result = await db.execute(
        text(
            "UPDATE interview_sessions SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), "
            "'{vision_assessment}', CAST(:payload AS jsonb)), updated_at = now() WHERE id = :sid"
        ),
        {"sid": session_id, "payload": json.dumps(stored, ensure_ascii=False, default=str)},
    )
    await db.commit()
    return bool(result.rowcount)


async def load_vision_assessment(db: AsyncSession, session_id: str) -> dict | None:
    value = (
        await db.execute(
            text("SELECT metadata -> 'vision_assessment' FROM interview_sessions WHERE id = :sid"),
            {"sid": session_id},
        )
    ).scalar_one_or_none()
    if isinstance(value, str):
        value = json.loads(value)
    return value if isinstance(value, dict) else None


async def attach_vision_assessment(db: AsyncSession, session_id: str, report: dict | None) -> dict | None:
    """The answer report with the camera summary beside it, never inside its scores."""
    if not report:
        return report
    vision = await load_vision_assessment(db, session_id)
    if vision is None:
        return report
    return {**report, METADATA_KEY: vision}
