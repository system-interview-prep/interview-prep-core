from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import current_user, require_admin
from src.infrastructure.database import get_db
from src.modules.system_feedback.repository import SystemFeedbackRepository
from src.modules.system_feedback.schemas import (
    FeedbackCreate,
    FeedbackStatusUpdate,
    InterviewCompletePrompt,
    MatchingExitPrompt,
)

router = APIRouter(tags=["system-feedback"])


@router.post("/feedback", status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    payload: FeedbackCreate,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    repository = SystemFeedbackRepository(db)
    if (
        payload.context_type != "general"
        and payload.context_id
        and not await repository.owns_context(user["sub"], payload.context_type, payload.context_id)
    ):
        raise HTTPException(status_code=404, detail="Feedback context not found")
    saved = await repository.save(user["sub"], payload)
    return {"feedback": saved}


@router.post("/feedback/prompts/matching-exit")
async def matching_exit_prompt(
    payload: MatchingExitPrompt,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    repository = SystemFeedbackRepository(db)
    if not await repository.owns_context(user["sub"], "matching", payload.matching_run_id):
        raise HTTPException(status_code=404, detail="Matching result not found")
    should_prompt = await repository.matching_exit_prompt(user["sub"], payload.matching_run_id)
    return {"shouldPrompt": should_prompt}


@router.post("/feedback/prompts/interview-complete")
async def interview_complete_prompt(
    payload: InterviewCompletePrompt,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    repository = SystemFeedbackRepository(db)
    if not await repository.owns_context(user["sub"], "interview", payload.interview_session_id):
        raise HTTPException(status_code=404, detail="Completed interview not found")
    if payload.matching_run_id and not await repository.owns_context(
        user["sub"], "matching", payload.matching_run_id
    ):
        raise HTTPException(status_code=404, detail="Matching result not found")
    decision = await repository.interview_complete_prompt(
        user["sub"], payload.interview_session_id, payload.matching_run_id
    )
    return {"shouldPrompt": decision["should_prompt"], "includeMatching": decision["include_matching"]}


@router.get("/admin/feedback")
async def list_feedback(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    _: dict = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> dict:
    repository = SystemFeedbackRepository(db)
    items = await repository.list_for_admin(limit, offset)
    total = await repository.count_for_admin()
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.patch("/admin/feedback/{feedback_id}")
async def update_feedback_status(
    feedback_id: str,
    payload: FeedbackStatusUpdate,
    _: dict = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> dict:
    item = await SystemFeedbackRepository(db).update_status(feedback_id, payload.status)
    if item is None:
        raise HTTPException(status_code=404, detail="Feedback not found")
    return {"feedback": item}


@router.get("/admin/feedback/{feedback_id}")
async def get_feedback(
    feedback_id: str,
    _: dict = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> dict:
    item = await SystemFeedbackRepository(db).get_for_admin(feedback_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Feedback not found")
    return {"feedback": item}
