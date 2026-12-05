from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.modules.job_descriptions.domain.schemas import CanonicalJobDescription
from src.modules.job_descriptions.parsing.application.pipeline import JobDescriptionDocument


class SqlAlchemyJobDescriptionParseRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def claim(self, upload_id: str) -> JobDescriptionDocument | None:
        result = await self._session.execute(
            text(
                "UPDATE job_descriptions "
                "SET status = 'PARSING', processing_status = 'PROCESSING', "
                "error = NULL, updated_at = now() "
                # Stale PARSING = a worker died mid-task; let the redelivered task take over.
                "WHERE id = :id AND item_type IN ('JD_UPLOAD', 'CANDIDATE_JD') "
                "AND (status IN ('PENDING', 'FAILED') "
                "OR (status = 'PARSING' AND updated_at < now() - interval '15 minutes')) "
                "RETURNING id, filename, storage_key, checksum, candidate_source, content_type"
            ),
            {"id": upload_id},
        )
        row = result.mappings().one_or_none()
        if row is None:
            await self._session.rollback()
            return None
        await self._session.commit()
        return JobDescriptionDocument(
            upload_id=row["id"],
            filename=row["filename"],
            storage_key=row["storage_key"],
            checksum=row["checksum"],
            candidate_source=row.get("candidate_source"),
            content_type=row.get("content_type"),
        )

    async def complete(
        self,
        document: JobDescriptionDocument,
        *,
        raw_text: str,
        parsed: CanonicalJobDescription,
        parse_source: str,
    ) -> None:
        await self._session.execute(
            text(
                "UPDATE job_descriptions "
                "SET status = 'DONE', processing_status = 'DONE', "
                "raw_text = :raw_text, "
                "description = :raw_text, structured_data = CAST(:structured_data AS jsonb), "
                "title = CASE WHEN item_type = 'CANDIDATE_JD' "
                "THEN COALESCE(NULLIF(:title, ''), filename) ELSE title END, "
                "candidate_source = NULL, "
                "parse_source = :parse_source, updated_at = now() "
                "WHERE id = :id AND item_type IN ('JD_UPLOAD', 'CANDIDATE_JD') AND status = 'PARSING'"
            ),
            {
                "id": document.upload_id,
                "raw_text": raw_text,
                "title": (parsed.job_title or "").strip()[:512],
                "structured_data": parsed.model_dump_json(by_alias=True),
                "parse_source": parse_source,
            },
        )
        await self._session.commit()

    async def release(self, upload_id: str) -> None:
        # A transient failure with a Celery retry still to come: back to PENDING
        # (not FAILED), so the UI keeps waiting instead of showing an error that
        # the retry is about to fix.
        await self._session.execute(
            text(
                "UPDATE job_descriptions "
                "SET status = 'PENDING', processing_status = 'PENDING', error = NULL, updated_at = now() "
                "WHERE id = :id AND item_type IN ('JD_UPLOAD', 'CANDIDATE_JD') AND status = 'PARSING'"
            ),
            {"id": upload_id},
        )
        await self._session.commit()

    async def fail(self, upload_id: str, error: str) -> None:
        await self._session.execute(
            text(
                "UPDATE job_descriptions "
                "SET status = 'FAILED', processing_status = 'FAILED', "
                "error = :error, updated_at = now() "
                "WHERE id = :id AND (item_type = 'JD_UPLOAD' OR "
                "(item_type = 'CANDIDATE_JD' AND status IN ('PENDING', 'PARSING')))"
            ),
            {"id": upload_id, "error": error},
        )
        await self._session.commit()
