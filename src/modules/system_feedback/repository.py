import json
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.modules.system_feedback.schemas import FeedbackCreate

ADMIN_FEEDBACK_SELECT = """SELECT feedback.id, feedback.user_id, users.name AS user_name,
    users.email AS user_email, feedback.context_type, feedback.context_id,
    COALESCE(matching_job.title, interview_job.title) AS context_title,
    CASE
        WHEN feedback.context_type = 'matching' AND matching_job.id IS NOT NULL
            THEN '/admin/job-descriptions/' || matching_job.id::text
        WHEN feedback.context_type = 'interview' AND interview.id IS NOT NULL
            THEN '/admin/interviews/' || interview.id::text
        ELSE NULL
    END AS context_url,
    feedback.rating, feedback.category, feedback.comment, feedback.context_snapshot,
    feedback.status, feedback.created_at, feedback.updated_at
    FROM system_feedback AS feedback
    LEFT JOIN users ON users.id = feedback.user_id
    LEFT JOIN candidate_job_fit_attempts AS attempt
        ON feedback.context_type = 'matching' AND attempt.id::text = feedback.context_id
    LEFT JOIN job_descriptions AS matching_job ON matching_job.id = attempt.job_id
    LEFT JOIN interview_sessions AS interview
        ON feedback.context_type = 'interview' AND interview.id = feedback.context_id
    LEFT JOIN job_descriptions AS interview_job ON interview_job.id = interview.job_id"""


def next_matching_exit_state(
    exit_count: int,
    last_run_id: str | None,
    run_id: str,
    last_prompted_run_id: str | None,
) -> tuple[int, bool, str | None]:
    """Prompt on the first distinct result, then after each six more exits."""
    if last_run_id == run_id:
        return exit_count, False, last_prompted_run_id
    if last_prompted_run_id is None or exit_count >= 5:
        return 0, True, run_id
    return exit_count + 1, False, last_prompted_run_id


def next_interview_prompt_state(
    prompt_count: int, last_session_id: str | None, session_id: str
) -> tuple[int, bool, str]:
    """Prompt on the first completed interview, then after each six more."""
    if last_session_id == session_id:
        return prompt_count, False, last_session_id
    if last_session_id is None or prompt_count >= 5:
        return 0, True, session_id
    return prompt_count + 1, False, session_id


class SystemFeedbackRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def owns_context(self, user_id: str, context_type: str, context_id: str) -> bool:
        if context_type == "matching":
            query = (
                "SELECT EXISTS (SELECT 1 FROM candidate_job_fit_attempts "
                "WHERE id::text = :id AND user_id = :user_id)"
            )
        elif context_type == "interview":
            query = (
                "SELECT EXISTS (SELECT 1 FROM interview_sessions "
                "WHERE id = :id AND user_id = :user_id AND ended_at IS NOT NULL)"
            )
        else:
            return context_type == "practice_progress" and context_id.startswith("progress-")
        result = await self.db.execute(text(query), {"id": context_id, "user_id": user_id})
        return bool(result.scalar_one())

    async def save(self, user_id: str, payload: FeedbackCreate) -> dict:
        conflict_target = (
            "ON CONFLICT (user_id, context_type, context_id) WHERE context_id IS NOT NULL"
            if payload.context_id
            else "ON CONFLICT (user_id, idempotency_key) WHERE idempotency_key IS NOT NULL"
        )
        result = await self.db.execute(
            text(
                f"""INSERT INTO system_feedback
                    (id, user_id, context_type, context_id, idempotency_key, rating, category, comment,
                     context_snapshot)
                   VALUES (:id, :user_id, :context_type, :context_id, :idempotency_key, :rating,
                           :category, :comment,
                           CAST(:context_snapshot AS jsonb))
                   {conflict_target}
                   DO UPDATE SET context_type = EXCLUDED.context_type,
                       context_id = EXCLUDED.context_id, rating = EXCLUDED.rating,
                       category = EXCLUDED.category,
                       comment = EXCLUDED.comment, context_snapshot = EXCLUDED.context_snapshot,
                       updated_at = now()
                   RETURNING id, context_type, context_id, rating, category, comment, status,
                             created_at, updated_at"""
            ),
            {
                "id": str(uuid4()),
                "user_id": user_id,
                "context_type": payload.context_type,
                "context_id": payload.context_id,
                "idempotency_key": payload.idempotency_key,
                "rating": payload.rating,
                "category": payload.category,
                "comment": payload.comment,
                "context_snapshot": json.dumps(payload.context_snapshot),
            },
        )
        await self.db.commit()
        return dict(result.mappings().one())

    async def matching_exit_prompt(self, user_id: str, matching_run_id: str) -> bool:
        await self.db.execute(
            text(
                """INSERT INTO system_feedback_prompt_state (user_id)
                   VALUES (:user_id) ON CONFLICT (user_id) DO NOTHING"""
            ),
            {"user_id": user_id},
        )
        state = await self.db.execute(
            text(
                """SELECT matching_exit_count, last_matching_run_id, last_matching_prompted_run_id
                   FROM system_feedback_prompt_state WHERE user_id = :user_id FOR UPDATE"""
            ),
            {"user_id": user_id},
        )
        row = state.mappings().one()
        exit_count, should_prompt, prompted_run_id = next_matching_exit_state(
            row["matching_exit_count"],
            row["last_matching_run_id"],
            matching_run_id,
            row["last_matching_prompted_run_id"],
        )
        await self.db.execute(
            text(
                """UPDATE system_feedback_prompt_state
                   SET matching_exit_count = :count, last_matching_run_id = :run_id,
                       last_matching_prompted_run_id = :prompted_run_id, updated_at = now()
                   WHERE user_id = :user_id"""
            ),
            {
                "user_id": user_id,
                "count": exit_count,
                "run_id": matching_run_id,
                "prompted_run_id": prompted_run_id,
            },
        )
        await self.db.commit()
        return should_prompt

    async def interview_complete_prompt(
        self, user_id: str, session_id: str, matching_run_id: str | None
    ) -> dict:
        await self.db.execute(
            text(
                """INSERT INTO system_feedback_prompt_state (user_id)
                   VALUES (:user_id) ON CONFLICT (user_id) DO NOTHING"""
            ),
            {"user_id": user_id},
        )
        state = await self.db.execute(
            text(
                """SELECT interview_complete_count, last_interview_session_id
                   FROM system_feedback_prompt_state WHERE user_id = :user_id FOR UPDATE"""
            ),
            {"user_id": user_id},
        )
        row = state.mappings().one()
        count, should_prompt, last_session_id = next_interview_prompt_state(
            row["interview_complete_count"], row["last_interview_session_id"], session_id
        )
        await self.db.execute(
            text(
                """UPDATE system_feedback_prompt_state
                   SET interview_complete_count = :count, last_interview_session_id = :session_id,
                       updated_at = now() WHERE user_id = :user_id"""
            ),
            {"user_id": user_id, "count": count, "session_id": last_session_id},
        )
        include_matching = False
        if should_prompt and matching_run_id:
            state = await self.db.execute(
                text(
                    """SELECT last_matching_prompted_run_id
                       FROM system_feedback_prompt_state WHERE user_id = :user_id"""
                ),
                {"user_id": user_id},
            )
            state_row = state.mappings().one_or_none()
            existing = await self.db.execute(
                text(
                    """SELECT EXISTS(SELECT 1 FROM system_feedback WHERE user_id = :user_id
                       AND context_type = 'matching' AND context_id = :run_id)"""
                ),
                {"user_id": user_id, "run_id": matching_run_id},
            )
            already_asked = bool(state_row and state_row["last_matching_prompted_run_id"] == matching_run_id)
            include_matching = not already_asked and not bool(existing.scalar_one())
        await self.db.commit()
        return {"should_prompt": should_prompt, "include_matching": include_matching}

    async def list_for_admin(self, limit: int, offset: int) -> list[dict]:
        result = await self.db.execute(
            text(
                f"""{ADMIN_FEEDBACK_SELECT}
                   ORDER BY feedback.created_at DESC LIMIT :limit OFFSET :offset"""
            ),
            {"limit": limit, "offset": offset},
        )
        return [dict(row) for row in result.mappings()]

    async def count_for_admin(self) -> int:
        result = await self.db.execute(text("SELECT count(*) FROM system_feedback"))
        return int(result.scalar_one())

    async def get_for_admin(self, feedback_id: str) -> dict | None:
        result = await self.db.execute(
            text(
                f"""{ADMIN_FEEDBACK_SELECT} WHERE feedback.id = :id"""
            ),
            {"id": feedback_id},
        )
        row = result.mappings().one_or_none()
        return dict(row) if row else None

    async def update_status(self, feedback_id: str, new_status: str) -> dict | None:
        result = await self.db.execute(
            text(
                """UPDATE system_feedback SET status = :status, updated_at = now() WHERE id = :id
                   RETURNING id"""
            ),
            {"id": feedback_id, "status": new_status},
        )
        await self.db.commit()
        feedback_id_row = result.scalar_one_or_none()
        return await self.get_for_admin(feedback_id) if feedback_id_row else None
