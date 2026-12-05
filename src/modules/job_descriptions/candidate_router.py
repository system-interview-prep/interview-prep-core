import logging
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from src.core.security import current_user
from src.infrastructure.database import get_db
from src.modules.documents.facade import (
    MAX_DOCUMENT_FILE_SIZE,
    DocumentFileTooLarge,
    DocumentFileValidator,
    InvalidDocumentFile,
)

router = APIRouter(prefix="/me/job-descriptions", tags=["candidate-job-descriptions"])
logger = logging.getLogger(__name__)
validator = DocumentFileValidator()
MAX_TEXT_LENGTH = 10_000
_FIELDS = "id, title, filename, processing_status AS status, created_at AS \"createdAt\""
_OWNED = "owner_user_id = :owner AND item_type = 'CANDIDATE_JD'"


async def _get_owned_jd(db: AsyncSession, job_id: str, owner: str) -> dict:
    result = await db.execute(
        text(f"SELECT {_FIELDS} FROM job_descriptions WHERE {_OWNED} AND id = :id"),
        {"id": job_id, "owner": owner},
    )
    row = result.mappings().one_or_none()
    if row is None:
        raise HTTPException(404, "JD not found")
    return dict(row)


async def _enqueue(db: AsyncSession, job_id: str, owner: str) -> dict:
    from src.workers.celery_app import celery_app

    try:
        await run_in_threadpool(celery_app.send_task, "job_description.parse", args=[{"upload_id": job_id}])
    except Exception:
        logger.exception("Could not enqueue candidate JD %s", job_id)
        await db.execute(
            text(
                "UPDATE job_descriptions SET status = 'FAILED', processing_status = 'FAILED', "
                "error = 'Queue unavailable', updated_at = now() "
                f"WHERE {_OWNED} AND id = :id AND status = 'PENDING'"
            ),
            {"id": job_id, "owner": owner},
        )
        await db.commit()
    return await _get_owned_jd(db, job_id, owner)


@router.post("", status_code=202)
async def create_candidate_jd(
    file: UploadFile | None = File(default=None),
    source_text: str | None = Form(default=None, alias="text"),
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    if (file is None) == (source_text is None):
        raise HTTPException(422, "Provide either a file or JD text")
    if file is not None:
        content = await file.read(MAX_DOCUMENT_FILE_SIZE + 1)
        try:
            filename = Path((file.filename or "").replace("\\", "/")).name
            if Path(filename).suffix.lower() == ".txt":
                if len(content) > MAX_DOCUMENT_FILE_SIZE:
                    raise DocumentFileTooLarge("File must not exceed 10 MB")
                decoded = content.decode("utf-8-sig")
                if not decoded.strip() or "\x00" in decoded:
                    raise InvalidDocumentFile("TXT must contain valid UTF-8 text")
                content, mime = decoded.encode("utf-8"), "text/plain"
            else:
                filename, mime = validator.validate(filename, file.content_type, content)
        except DocumentFileTooLarge as exc:
            raise HTTPException(413, str(exc)) from exc
        except UnicodeDecodeError as exc:
            raise HTTPException(422, "TXT must use UTF-8 encoding") from exc
        except InvalidDocumentFile as exc:
            raise HTTPException(422, str(exc)) from exc
    else:
        source = (source_text or "").strip()
        if not source or len(source) > MAX_TEXT_LENGTH or "\x00" in source:
            raise HTTPException(422, f"JD text must contain 1 to {MAX_TEXT_LENGTH:,} valid characters")
        content = source.encode("utf-8")
        filename, mime = "JD.txt", "text/plain"

    job_id = str(uuid4())
    owner = user["sub"]
    await db.execute(
        text(
            "INSERT INTO job_descriptions (id, owner_user_id, item_type, filename, content_type, "
            "size, checksum, candidate_source, status, processing_status) VALUES "
            "(:id, :owner, 'CANDIDATE_JD', :filename, :mime, :size, :checksum, :content, "
            "'PENDING', 'PENDING')"
        ),
        {
            "id": job_id,
            "owner": owner,
            "filename": filename,
            "mime": mime,
            "size": len(content),
            "checksum": sha256(content).hexdigest(),
            "content": content,
        },
    )
    await db.commit()
    return await _enqueue(db, job_id, owner)


@router.get("")
async def list_candidate_jds(
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    result = await db.execute(
        text(
            f"SELECT {_FIELDS} FROM job_descriptions WHERE {_OWNED} "
            "ORDER BY created_at DESC, id DESC LIMIT 25 OFFSET :offset"
        ),
        {"owner": user["sub"], "offset": offset},
    )
    items = [dict(row) for row in result.mappings()]
    return {"items": items, "nextOffset": offset + 24 if len(items) > 24 else None}


@router.get("/{job_id}")
async def get_candidate_jd(
    job_id: str, user: dict = Depends(current_user), db: AsyncSession = Depends(get_db)
) -> dict:
    return await _get_owned_jd(db, job_id, user["sub"])


@router.post("/{job_id}/retry", status_code=202)
async def retry_candidate_jd(
    job_id: str, user: dict = Depends(current_user), db: AsyncSession = Depends(get_db)
) -> dict:
    owner = user["sub"]
    result = await db.execute(
        text(
            "UPDATE job_descriptions SET status = 'PENDING', processing_status = 'PENDING', "
            f"error = NULL, updated_at = now() WHERE {_OWNED} AND id = :id AND status = 'FAILED' "
            "RETURNING id"
        ),
        {"id": job_id, "owner": owner},
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(404, "Failed JD not found")
    await db.commit()
    return await _enqueue(db, job_id, owner)
