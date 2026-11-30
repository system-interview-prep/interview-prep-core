"""Embeddings of the active question bank, for semantic retrieval by the planner.

What is embedded: the question text, its objective and its expected points of
the version that is in the active bank (``current_approved_version_id`` of a
question that is not retired). ``content_hash`` records what the vector was
computed from, so a version is re-embedded only when that content changes
and a model change re-embeds everything.

The planner does not read these vectors yet (expert-ownership plan, phase 9):
this module makes the pipeline observable first.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings

logger = logging.getLogger(__name__)

EMBED_TASK_NAME = "question_bank.embed_questions"
EMBEDDING_PURPOSE = "SELECTION"
AI_CALL_PURPOSE = "question_bank.embeddings"
BATCH_SIZE = 64

_ACTIVE_VERSIONS_SQL = """
    SELECT qv.id AS version_id, qv.canonical_text, qv.objective,
           COALESCE(
             (SELECT string_agg(ep.description, E'\\n' ORDER BY ep.display_order)
              FROM expected_points ep WHERE ep.question_version_id = qv.id),
             ''
           ) AS points,
           e.content_hash AS stored_hash
    FROM interview_questions q
    JOIN interview_question_versions qv ON qv.id = q.current_approved_version_id
    LEFT JOIN question_embeddings e
      ON e.question_version_id = qv.id
     AND e.embedding_purpose = :purpose
     AND e.embedding_model = :model
    WHERE q.retired_at IS NULL
      AND qv.status IN ('APPROVED', 'CALIBRATED')
"""


def question_embedding_text(canonical_text: str, objective: str, points: str) -> str:
    """The text a question is embedded from (stable: the hash depends on it)."""
    parts = [canonical_text.strip()]
    if objective.strip():
        parts.append(f"Mục tiêu: {objective.strip()}")
    if points.strip():
        lines = [line.strip() for line in points.splitlines() if line.strip()]
        parts.append("Ý chấm:\n" + "\n".join(f"- {line}" for line in lines))
    return "\n".join(parts)


def content_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _body(row: dict[str, Any]) -> str:
    return question_embedding_text(row["canonical_text"] or "", row["objective"] or "", row["points"] or "")


def _batch_error(batch: list[tuple[UUID, str, str]], detail: str) -> dict[str, Any]:
    return {"from": str(batch[0][0]), "count": len(batch), "detail": detail}


async def _active_versions(
    db: AsyncSession, version_ids: list[str] | None, *, model: str
) -> list[dict[str, Any]]:
    sql = _ACTIVE_VERSIONS_SQL
    params: dict[str, Any] = {"purpose": EMBEDDING_PURPOSE, "model": model}
    if version_ids:
        sql += " AND qv.id = ANY(CAST(:ids AS uuid[]))"
        params["ids"] = [str(item) for item in version_ids]
    sql += " ORDER BY qv.id"
    return [dict(row) for row in (await db.execute(text(sql), params)).mappings().all()]


async def embed_question_versions(
    db: AsyncSession,
    version_ids: list[str] | None = None,
    *,
    force: bool = False,
    embedder: Any | None = None,
) -> dict[str, Any]:
    """Embed active versions whose content changed (or all, with ``force``).

    Returns counts; never raises for a provider failure (reported in ``errors``).
    """
    settings = get_settings()
    model = settings.embedding_model.strip()
    dimension = settings.embedding_dimension
    rows = await _active_versions(db, version_ids, model=model)
    work: list[tuple[UUID, str, str]] = []
    skipped = 0
    for row in rows:
        body = _body(row)
        digest = content_hash(body)
        if not force and row["stored_hash"] == digest:
            skipped += 1
            continue
        work.append((row["version_id"], body, digest))
    summary: dict[str, Any] = {
        "model": model,
        "dimension": dimension,
        "scanned": len(rows),
        "skipped": skipped,
        "embedded": 0,
        "errors": [],
    }
    if not work:
        return summary
    if embedder is None:
        from src.modules.matching.rag.embedding import build_embedding_adapter_from_env

        embedder = build_embedding_adapter_from_env()
    from src.modules.matching.rag.embedding import embed_texts_for

    now = datetime.now(UTC)
    for start in range(0, len(work), BATCH_SIZE):
        batch = work[start : start + BATCH_SIZE]
        try:
            vectors = await asyncio.to_thread(
                embed_texts_for, embedder, [body for _, body, _ in batch], purpose=AI_CALL_PURPOSE
            )
        except Exception as exc:  # noqa: BLE001 - a failed batch is reported, the rest continues
            logger.warning("question embedding batch failed: %s", exc)
            summary["errors"].append(_batch_error(batch, str(exc)[:200]))
            continue
        if len(vectors) != len(batch):
            summary["errors"].append(_batch_error(batch, "vector count mismatch"))
            continue
        params = [
            {
                "version_id": str(version_id),
                "purpose": EMBEDDING_PURPOSE,
                "model": model,
                "dimension": dimension,
                "hash": digest,
                "embedding": "[" + ",".join(repr(float(value)) for value in vector) + "]",
                "now": now,
            }
            for (version_id, _, digest), vector in zip(batch, vectors, strict=True)
            if len(vector) == dimension
        ]
        await db.execute(
            text(
                "INSERT INTO question_embeddings"
                "(question_version_id, embedding_purpose, embedding_model, embedding_dimension, "
                " content_hash, embedding, created_at) "
                "VALUES (CAST(:version_id AS uuid), :purpose, :model, :dimension, :hash, "
                "        CAST(:embedding AS vector), :now) "
                "ON CONFLICT (question_version_id, embedding_purpose, embedding_model) DO UPDATE SET "
                "embedding = EXCLUDED.embedding, content_hash = EXCLUDED.content_hash, "
                "embedding_dimension = EXCLUDED.embedding_dimension, created_at = EXCLUDED.created_at"
            ),
            params,
        )
        summary["embedded"] += len(params)
    await db.commit()
    return summary


async def embedding_status(db: AsyncSession) -> dict[str, Any]:
    """What the Admin embedding screen shows: live numbers, not samples."""
    settings = get_settings()
    model = settings.embedding_model.strip()
    rows = await _active_versions(db, None, model=model)
    stale = 0
    missing = 0
    for row in rows:
        if row["stored_hash"] is None:
            missing += 1
        elif row["stored_hash"] != content_hash(_body(row)):
            stale += 1
    totals = (
        await db.execute(
            text(
                "SELECT embedding_model AS model, count(*) AS n, max(created_at) AS last_at "
                "FROM question_embeddings WHERE embedding_purpose = :purpose GROUP BY embedding_model"
            ),
            {"purpose": EMBEDDING_PURPOSE},
        )
    ).mappings().all()
    last_at = max((row["last_at"] for row in totals if row["last_at"]), default=None)
    return {
        "enabled": settings.question_embeddings_enabled,
        "model": model,
        "dimension": settings.embedding_dimension,
        "activeVersions": len(rows),
        "embedded": len(rows) - stale - missing,
        "stale": stale,
        "missing": missing,
        "lastEmbeddedAt": last_at.isoformat() if last_at else None,
        "byModel": [{"model": row["model"], "count": int(row["n"])} for row in totals],
        "plannerUsesEmbeddings": False,
    }


def enqueue_question_embeddings(version_ids: list[str] | None = None, *, force: bool = False) -> bool:
    """Ask the worker to embed; never fails the caller (publish, import, reindex)."""
    if not get_settings().question_embeddings_enabled:
        return False
    try:
        from src.workers.celery_app import celery_app

        ids = [str(item) for item in version_ids] if version_ids else None
        payload = {"version_ids": ids, "force": force}
        celery_app.send_task(EMBED_TASK_NAME, args=[payload])
        return True
    except Exception as exc:  # noqa: BLE001 - broker down: the next reindex catches up
        logger.warning("Could not enqueue question embeddings: %s", exc)
        return False
