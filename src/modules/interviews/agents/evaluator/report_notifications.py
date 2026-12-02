"""In-app notifications to the candidate about their interview report.

Three outcomes, one notification each, deduplicated by ``dedupe_key`` so a
job delivered twice (or a report graded by the API and the worker at once)
never rings the bell twice:

* ``report_ready`` -- written **inside the transaction that persists the
  report** (``report.evaluate_closed_session`` calls it before its commit),
  so there is never a notification without a report or a report without one;
* ``report_failed`` -- grading failed for good (provider refused, attempts
  exhausted); the candidate can ask for another attempt from the report page;
* ``report_not_gradable`` -- nothing to grade, or no readable transcript: a
  terminal outcome that retrying cannot change, said plainly instead of an
  error.

The bell (``CandidateNotificationBell``) opens ``data.link``.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.modules.notifications.service import notify_user

NOTIFICATION_TYPE = "interview_report"

_NOT_GRADABLE_MESSAGES = {
    "nothing_to_grade": (
        "Buổi phỏng vấn kết thúc trước khi có câu trả lời chuyên môn nào, nên chưa có gì để chấm. "
        "Bạn có thể bắt đầu một buổi mới."
    ),
    "unreadable_transcript": (
        "Bản ghi âm các câu trả lời không đọc được (lỗi âm thanh hoặc nhận dạng giọng nói), nên hệ thống "
        "không thể chấm buổi này. Bạn có thể thử chấm lại hoặc bắt đầu một buổi mới."
    ),
}


def report_link(session_id: str) -> str:
    return f"/interview/results/{session_id}"


async def session_user_id(db: AsyncSession, session_id: str) -> str | None:
    value = await db.scalar(text("SELECT user_id FROM interview_sessions WHERE id = :sid"), {"sid": session_id})
    return str(value) if value else None


async def _notify(
    db: AsyncSession, session_id: str, *, kind: str, title: str, message: str, dedupe_key: str, extra: dict | None = None
) -> bool:
    """Write the notification for the session's owner; False when the session has no user."""
    user_id = await session_user_id(db, session_id)
    if not user_id:
        return False
    data: dict[str, Any] = {"kind": kind, "sessionId": session_id, "link": report_link(session_id), **(extra or {})}
    await notify_user(
        db, user_id, type_=NOTIFICATION_TYPE, title=title, message=message, data=data, dedupe_key=dedupe_key
    )
    return True


async def notify_report_ready(db: AsyncSession, session_id: str) -> bool:
    """Call inside the transaction that writes the report."""
    return await _notify(
        db,
        session_id,
        kind="report_ready",
        title="Báo cáo buổi phỏng vấn đã sẵn sàng",
        message="Kết quả chấm điểm và nhận xét cho buổi phỏng vấn của bạn đã có. Mở để xem chi tiết.",
        dedupe_key=f"interview-report:{session_id}:ready",
    )


async def notify_report_failed(db: AsyncSession, session_id: str, *, attempt: int, reason: str) -> bool:
    """Grading failed for good; one notification per final attempt, not per retry."""
    return await _notify(
        db,
        session_id,
        kind="report_failed",
        title="Chưa chấm được buổi phỏng vấn",
        message=(
            "Hệ thống chưa chấm được buổi phỏng vấn của bạn sau nhiều lần thử. Đội ngũ kỹ thuật đã được báo. "
            "Bạn có thể mở trang kết quả để yêu cầu chấm lại."
        ),
        dedupe_key=f"interview-report:{session_id}:failed:{attempt}",
        extra={"reason": reason},
    )


async def notify_report_not_gradable(db: AsyncSession, session_id: str, *, reason: str) -> bool:
    return await _notify(
        db,
        session_id,
        kind="report_not_gradable",
        title="Buổi phỏng vấn không chấm được",
        message=_NOT_GRADABLE_MESSAGES.get(reason, _NOT_GRADABLE_MESSAGES["nothing_to_grade"]),
        dedupe_key=f"interview-report:{session_id}:not-gradable:{reason}",
        extra={"reason": reason},
    )
