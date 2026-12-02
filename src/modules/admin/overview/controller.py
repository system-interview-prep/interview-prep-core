from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import require_admin
from src.infrastructure.database import get_db
from src.modules.admin.overview.service import get_overview, get_practice

router = APIRouter(tags=["admin"])


@router.get("/overview")
async def get_admin_overview(
    start_date: datetime | None = Query(None, alias="start_date"),
    end_date: datetime | None = Query(None, alias="end_date"),
    job_profile_id: str | None = Query(None, max_length=36),
    interview_mode: str | None = Query(None, pattern="^(chat|voice|video)$"),
    _: dict = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> dict:
    if start_date and end_date and start_date >= end_date:
        raise HTTPException(status_code=422, detail="end_date must be later than start_date")
    return await get_overview(
        db,
        start_date=start_date,
        end_date=end_date,
        job_profile_id=job_profile_id,
        interview_mode=interview_mode,
    )


@router.get("/practice")
async def get_admin_practice(
    weeks: int = Query(8, ge=2, le=26),
    include_demo: bool = Query(False, alias="includeDemo"),
    _: dict = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await get_practice(db, weeks=weeks, include_demo=include_demo)
