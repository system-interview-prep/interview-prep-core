"""Question Bank API: expert content mutations, admin read-only views and operations.

Authorization (expert-ownership plan, 29/11):

* ``require_expert`` guards every content mutation: drafts, imports, rubrics,
  submit, review, approve, publish, verify, revise, retire, restore and
  suggestion decisions. It refuses an ADMIN account even when it also holds
  QUESTION_AUTHOR.
* ``require_roles(QUESTION_AUTHOR)`` guards reads: an admin passes through the
  global override and sees the bank, reports and audit.
* ``require_admin`` guards operations only: the emergency disable switch (with a
  mandatory reason and audit entry).
"""
# ruff: noqa: E501

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.admin_audit import record_admin_action
from src.core.roles import QUESTION_AUTHOR
from src.core.security import require_admin, require_expert, require_roles
from src.infrastructure.database import get_db
from src.modules.question_bank import insights
from src.modules.question_bank.difficulty import GUIDE_VERSION, difficulty_guide
from src.modules.question_bank.embeddings import (
    embedding_status,
    enqueue_question_embeddings,
)
from src.modules.question_bank.facade import GENERATED_QUESTION_AUTHOR
from src.modules.question_bank.import_parser import csv_template, xlsx_template
from src.modules.question_bank.import_service import QuestionImportService
from src.modules.question_bank.notifications import notify_question_author
from src.modules.question_bank.permissions import (
    REVIEW_TYPES,
    is_expert,
    version_actions,
    work_buckets_for,
    work_filter,
)
from src.modules.question_bank.schemas import (
    ApproveRequest,
    AttachRubricRequest,
    CreateQuestionDraftRequest,
    PublishRequest,
    ReviewRequest,
    UpdateQuestionDraftRequest,
)
from src.modules.question_bank.service import QuestionBankService
from src.modules.question_bank.trust import (
    CALIBRATION_MIN_SAMPLE,
    INITIAL,
    PROVENANCE_AI_GENERATED,
    REVIEW_CHECKLIST,
    TIER_BY_NAME,
    tier_name,
    trust_tier_sql,
)

router = APIRouter(prefix="/admin/question-bank", tags=["question-bank"])

_read = require_roles(QUESTION_AUTHOR)
_expert = require_expert()


class RetireQuestionsRequest(BaseModel):
    question_ids: list[UUID] = Field(alias="questionIds", min_length=1, max_length=100)
    reason: str | None = Field(default=None, max_length=500)


class EmergencyDisableRequest(BaseModel):
    question_ids: list[UUID] = Field(alias="questionIds", min_length=1, max_length=100)
    # The admin switch is an operational safety measure, never a content judgement:
    # the reason is mandatory and the expert decides what happens to the question.
    reason: str = Field(min_length=5, max_length=500)


class VerifyRequest(BaseModel):
    comment: str | None = Field(default=None, max_length=2000)
    checklist: dict = Field(default_factory=dict)


# The approved wording candidates hear in a Vietnamese session (question_localizations);
# NULL when the question is written in Vietnamese already or has no translation.
_LOCALIZED_TEXT_SQL = (
    "(SELECT loc.question_text FROM question_localizations loc WHERE loc.question_version_id = qv.id "
    "AND lower(loc.locale) = 'vi-vn' AND loc.status = 'APPROVED' "
    "AND lower(qv.canonical_locale) <> 'vi-vn' LIMIT 1)"
)
# The concept's display label; ids are stable across taxonomy versions, the active one wins.
_CONCEPT_LABEL_SQL = (
    "(SELECT tc.label FROM taxonomy_concepts tc WHERE tc.concept_id = m.concept_id "
    "ORDER BY tc.is_active DESC LIMIT 1)"
)

# How many turns asked this question (any version): the review queue puts
# the questions candidates meet most first.
_ASKED_COUNT_SQL = (
    "(SELECT count(*) FROM interview_turns t JOIN interview_question_versions av "
    "ON CAST(av.id AS TEXT) = t.question_snapshot ->> 'questionVersionId' "
    "WHERE av.question_id = q.id)"
)

_VERSION_COLUMNS = (
    "q.id AS question_id, q.stable_key, q.retired_at, qv.id AS question_version_id, qv.version, "
    "qv.status, qv.canonical_text, qv.canonical_locale, qv.question_type, "
    "qv.difficulty_band, qv.soft_answer_seconds, qv.created_at, qv.created_by, qv.provenance"
)


def _import_response(import_run: object) -> dict:
    return {
        "importId": str(import_run.id),
        "status": import_run.status,
        "totalRows": import_run.total_rows,
        "validRows": import_run.valid_rows,
        "warningRows": import_run.warning_rows,
        "errorRows": import_run.error_rows,
    }


@router.get("/imports/template")
async def import_template(
    _: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
    format: str = Query(default="xlsx"),
) -> Response:
    if format == "xlsx":
        return Response(
            content=xlsx_template(await QuestionImportService(db).template_catalog()),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment; filename=question-bank-import-v1.xlsx"},
        )
    if format != "csv":
        raise HTTPException(422, "format must be csv or xlsx.")
    return Response(
        content=csv_template(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=question-bank-import-v1.csv"},
    )


@router.post("/imports", status_code=status.HTTP_201_CREATED)
async def upload_import(
    file: UploadFile = File(...),
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    import_run = await QuestionImportService(db).create_csv_import(file, actor["sub"])
    await db.commit()
    return _import_response(import_run)


@router.get("/imports/{import_id}")
async def get_import(
    import_id: UUID,
    _: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    return _import_response(await QuestionImportService(db).summary(import_id))


@router.get("/imports/{import_id}/rows")
async def get_import_rows(
    import_id: UUID,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200, alias="pageSize"),
    row_status: str | None = Query(None, alias="status", pattern="^(VALID|ERROR|COMMITTED)$"),
    _: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """A page of light row items; the full payload is read per row."""
    items, total, counts = await QuestionImportService(db).rows_page(
        import_id, page=page, page_size=page_size, status=row_status
    )
    return {"items": items, "page": page, "pageSize": page_size, "total": total, "counts": counts}


def _import_row_view(row) -> dict:
    return {
        "rowId": str(row.id),
        "rowNumber": row.row_number,
        "status": row.status,
        "payload": row.normalized_payload,
        "errors": row.validation_errors,
        "warnings": row.validation_warnings,
        "questionId": str(row.draft_question_id) if row.draft_question_id else None,
    }


@router.get("/imports/{import_id}/rows/{row_id}")
async def get_import_row(
    import_id: UUID,
    row_id: UUID,
    _: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """One staged row, for the row editor page."""
    return _import_row_view(await QuestionImportService(db).row(import_id, row_id))


@router.patch("/imports/{import_id}/rows/{row_id}")
async def patch_import_row(
    import_id: UUID,
    row_id: UUID,
    payload: dict,
    _: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    row = await QuestionImportService(db).patch_row(import_id, row_id, payload)
    await db.commit()
    return _import_row_view(row)


@router.delete("/imports/{import_id}/rows/{row_id}")
async def delete_import_row(
    import_id: UUID,
    row_id: UUID,
    _: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Remove a staged row the expert does not want imported."""
    result = await QuestionImportService(db).delete_row(import_id, row_id)
    await db.commit()
    return result


@router.get("/imports/{import_id}/report")
async def import_report(
    import_id: UUID,
    _: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> Response:
    content = await QuestionImportService(db).report_csv(import_id)
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename=question-import-{import_id}-report.csv"},
    )


@router.post("/imports/{import_id}/commit")
async def commit_import(
    import_id: UUID,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    # The expert stages and commits their own import: rows that pass the
    # publishable contract go live at once, the rest are created as drafts.
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    if not idempotency_key:
        raise HTTPException(422, "Idempotency-Key header is required.")
    service = QuestionImportService(db)
    rows = await service.commit(import_id, actor["sub"], idempotency_key)
    await db.commit()
    statuses = await service.version_statuses(rows)
    created = [
        {
            "rowId": str(row.id),
            "rowNumber": row.row_number,
            "questionId": str(row.draft_question_id),
            "questionVersionId": str(row.draft_question_version_id),
            "status": statuses.get(str(row.draft_question_version_id), "DRAFT"),
            "warnings": row.validation_warnings or [],
        }
        for row in rows
    ]
    activated = sum(item["status"] in {"APPROVED", "CALIBRATED"} for item in created)
    live_ids = [item["questionVersionId"] for item in created if item["status"] in {"APPROVED", "CALIBRATED"}]
    if live_ids:
        enqueue_question_embeddings(live_ids)
    await record_admin_action(
        db, actor, "IMPORT_QUESTIONS", target_id=import_id,
        detail={"created": len(created), "activated": activated, "drafts": len(created) - activated},
    )
    return {
        "importId": str(import_id),
        "status": "COMMITTED",
        "created": created,
        "activated": activated,
        "drafts": len(created) - activated,
        "errors": 0,
    }


def _version_response(version: object) -> dict:
    return {
        "questionVersionId": str(version.id),
        "questionId": str(version.question_id),
        "version": version.version,
        "status": version.status,
    }


def _taxonomy_summary(mappings) -> dict:
    taxonomy = {"roles": [], "skills": [], "primaryCompetency": None}
    for mapping in mappings:
        item = {
            "conceptId": mapping["concept_id"],
            # The id is what the selector matches on; the label is what a person reads.
            "label": mapping.get("label") or mapping["concept_id"],
            "relevance": float(mapping["relevance"]),
        }
        if mapping["purpose"] == "TARGET_ROLE":
            taxonomy["roles"].append(item)
        elif mapping["purpose"] == "TARGET_SKILL":
            taxonomy["skills"].append(item)
        elif mapping["purpose"] == "PRIMARY_COMPETENCY":
            taxonomy["primaryCompetency"] = item
    return taxonomy


async def _question_summary(row: dict, taxonomy_mappings=()) -> dict:
    """Build the list read model without exposing runtime-only data."""
    created_by = row.get("created_by")
    provenance = row.get("provenance") or "LEGACY"
    retired_at = row.get("retired_at")
    return {
        "questionId": str(row["question_id"]),
        "stableKey": row["stable_key"],
        "retiredAt": retired_at.isoformat() if retired_at else None,
        "currentVersion": {
            "questionVersionId": str(row["question_version_id"]),
            "version": row["version"],
            "status": row["status"],
            "canonicalText": row["canonical_text"],
            # Approved Vietnamese wording of a question written in another language, else None.
            "localizedText": row.get("localized_text"),
            "canonicalLocale": row["canonical_locale"],
            "questionType": row["question_type"],
            "difficultyBand": row["difficulty_band"],
            "softAnswerSeconds": row["soft_answer_seconds"],
            # Drafts the selector generated for a skill the bank lacked (question_generation).
            "generated": created_by == GENERATED_QUESTION_AUTHOR or provenance == PROVENANCE_AI_GENERATED,
            # Where the version came from (trust.PROVENANCES).
            "provenance": provenance,
            # How far this version has been checked (trust.py):
            # generated | initial | reviewed | calibrated.
            "trust": tier_name(row.get("trust_tier")),
        },
        "askedCount": int(row.get("asked_count") or 0),
        "taxonomy": _taxonomy_summary(taxonomy_mappings),
        "updatedAt": row["created_at"].isoformat(),
    }


@router.post("/questions/drafts", status_code=status.HTTP_201_CREATED)
async def create_draft(
    payload: CreateQuestionDraftRequest,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    version = await QuestionBankService(db).create_draft(payload, actor["sub"])
    await db.commit()
    await record_admin_action(db, actor, "CREATE_QUESTION", target_id=version.id)
    return _version_response(version)


@router.post("/questions/retire")
async def retire_questions(
    payload: RetireQuestionsRequest,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """The expert soft-removes questions from the active bank; interview history is preserved."""
    retired_ids = await QuestionBankService(db).retire(payload.question_ids)
    await db.commit()
    await record_admin_action(
        db,
        actor,
        "RETIRE_QUESTIONS",
        target_id=retired_ids[0] if len(retired_ids) == 1 else None,
        detail={"questionIds": retired_ids, "retiredCount": len(retired_ids), "reason": payload.reason},
    )
    return {"retiredQuestionIds": retired_ids, "retiredCount": len(retired_ids)}


@router.post("/questions/restore")
async def restore_questions(
    payload: RetireQuestionsRequest,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """The expert puts retired (or emergency-disabled) questions back into the active bank."""
    restored_ids = await QuestionBankService(db).restore(payload.question_ids)
    await db.commit()
    await record_admin_action(
        db,
        actor,
        "RESTORE_QUESTIONS",
        target_id=restored_ids[0] if len(restored_ids) == 1 else None,
        detail={"questionIds": restored_ids, "restoredCount": len(restored_ids), "reason": payload.reason},
    )
    return {"restoredQuestionIds": restored_ids, "restoredCount": len(restored_ids)}


@router.post("/questions/emergency-disable")
async def emergency_disable_questions(
    payload: EmergencyDisableRequest,
    actor: dict = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Admin safety switch: take questions out of selection at once, with a reason and an audit entry.

    Not a content decision: the expert reviews the question and restores or
    revises it. The switch uses the same soft retirement, so sessions keep
    their snapshots.
    """
    disabled_ids = await QuestionBankService(db).retire(payload.question_ids)
    await db.commit()
    await record_admin_action(
        db,
        actor,
        "EMERGENCY_DISABLE_QUESTIONS",
        target_id=disabled_ids[0] if len(disabled_ids) == 1 else None,
        detail={"questionIds": disabled_ids, "disabledCount": len(disabled_ids), "reason": payload.reason},
    )
    return {"disabledQuestionIds": disabled_ids, "disabledCount": len(disabled_ids)}


@router.get("/questions")
async def list_questions(
    actor: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
    q: str | None = Query(default=None, max_length=200),
    status_filter: str | None = Query(default=None, alias="status"),
    difficulty_band: str | None = Query(default=None, alias="difficultyBand"),
    primary_competency: str | None = Query(default=None, alias="primaryCompetency", max_length=160),
    question_type: Literal["technical", "conceptual", "system_design", "coding"] | None = Query(default=None, alias="questionType"),
    mine: Literal["drafts", "changes", "review", "approve"] | None = Query(default=None),
    source: Literal["ai", "human"] | None = Query(default=None),
    provenance: Literal["EXPERT_AUTHORED", "EXPERT_IMPORT", "AI_GENERATED", "SEED", "LEGACY"] | None = Query(default=None),
    trust: Literal["generated", "initial", "reviewed", "calibrated"] | None = Query(default=None),
    retired: bool = Query(default=False),
    sort: Literal["recent", "asked"] = Query(default="recent"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, alias="pageSize", ge=1, le=100),
) -> dict:
    """Paginated read model (expert and admin). A question appears once with its newest version.

    ``mine`` narrows to the signed-in person's work (permissions.work_filter);
    ``source=ai`` to drafts the system generated; ``provenance`` to one origin;
    ``trust`` to one trust tier (``trust=initial`` is the approved-but-never-
    checked queue); ``retired=true`` lists retired questions instead of active
    ones. ``sort=asked`` puts the questions candidates were asked most first.
    """
    filters = ["q.retired_at IS NOT NULL" if retired else "q.retired_at IS NULL"]
    params: dict[str, object] = {"limit": page_size, "offset": (page - 1) * page_size}
    work = work_filter(mine)
    if work:
        filters.append(work)
        params["me"] = str(actor["sub"])
    if source:
        filters.append("qv.created_by " + ("=" if source == "ai" else "<>") + " :generator")
        params["generator"] = GENERATED_QUESTION_AUTHOR
    if provenance:
        filters.append("qv.provenance = :provenance")
        params["provenance"] = provenance
    if q:
        filters.append(
            "(q.stable_key ILIKE :q OR qv.canonical_text ILIKE :q "
            f"OR {_LOCALIZED_TEXT_SQL} ILIKE :q)"
        )
        params["q"] = f"%{q.strip()}%"
    if status_filter:
        if status_filter.upper() == "APPROVED":
            filters.append("qv.status IN ('APPROVED', 'CALIBRATED')")
        else:
            filters.append("qv.status = :status")
            params["status"] = status_filter
    if difficulty_band:
        filters.append("qv.difficulty_band = :difficulty_band")
        params["difficulty_band"] = difficulty_band
    if primary_competency:
        filters.append(
            "EXISTS (SELECT 1 FROM question_version_taxonomy_concepts m "
            "WHERE m.question_version_id = qv.id AND m.purpose = 'PRIMARY_COMPETENCY' "
            "AND m.concept_id = :primary_competency)"
        )
        params["primary_competency"] = primary_competency
    if question_type:
        filters.append("qv.question_type = :question_type")
        params["question_type"] = question_type
    if trust:
        filters.append(f"{trust_tier_sql('qv')} = :trust_tier")
        params["trust_tier"] = TIER_BY_NAME[trust]
    order = "asked_count DESC, qv.created_at DESC" if sort == "asked" else "qv.created_at DESC"
    where = " AND ".join(filters)
    base = (
        " FROM interview_questions q JOIN LATERAL ("
        "SELECT * FROM interview_question_versions v WHERE v.question_id = q.id "
        "ORDER BY v.created_at DESC LIMIT 1) qv ON true WHERE " + where
    )
    total = await db.scalar(text("SELECT count(*)" + base), params)
    rows = await db.execute(
        text(
            f"SELECT {_VERSION_COLUMNS}, "
            f"{trust_tier_sql('qv')} AS trust_tier, {_ASKED_COUNT_SQL} AS asked_count, "
            f"{_LOCALIZED_TEXT_SQL} AS localized_text"
            + base
            + f" ORDER BY {order} LIMIT :limit OFFSET :offset"
        ),
        params,
    )
    row_items = rows.mappings().all()
    version_ids = [row["question_version_id"] for row in row_items]
    taxonomy_by_version = {version_id: [] for version_id in version_ids}
    if version_ids:
        mappings = await db.execute(
            text(
                "SELECT m.question_version_id, m.concept_id, m.purpose, m.relevance, "
                f"{_CONCEPT_LABEL_SQL} AS label "
                "FROM question_version_taxonomy_concepts m "
                "WHERE question_version_id = ANY(:version_ids) ORDER BY question_version_id, purpose, concept_id"
            ),
            {"version_ids": version_ids},
        )
        for mapping in mappings.mappings():
            taxonomy_by_version[mapping["question_version_id"]].append(mapping)
    return {
        "items": [
            await _question_summary(dict(row), taxonomy_by_version[row["question_version_id"]])
            for row in row_items
        ],
        "page": page,
        "pageSize": page_size,
        "total": total or 0,
    }


@router.get("/questions/work-summary")
async def work_summary(
    actor: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """How many questions wait for the signed-in person, per "my work" bucket their roles have."""
    base = (
        "SELECT count(*) FROM interview_questions q JOIN LATERAL ("
        "SELECT * FROM interview_question_versions v WHERE v.question_id = q.id "
        "ORDER BY v.created_at DESC LIMIT 1) qv ON true WHERE q.retired_at IS NULL AND "
    )
    roles = actor.get("roles") or []
    counts: dict[str, int] = {}
    for bucket in work_buckets_for(roles):
        counts[bucket] = int(await db.scalar(text(base + work_filter(bucket)), {"me": str(actor["sub"])}) or 0)
    generated = await db.scalar(
        text(base + "(qv.created_by = :generator OR qv.provenance = 'AI_GENERATED') AND qv.status IN ('IN_REVIEW', 'PILOT_READY')"),
        {"generator": GENERATED_QUESTION_AUTHOR},
    )
    approved = await db.scalar(
        text(base + "qv.status IN ('APPROVED', 'CALIBRATED')"),
    )
    # Approved questions nobody checked (the seeded bank): the verification queue.
    unverified = await db.scalar(text(base + f"{trust_tier_sql('qv')} = {INITIAL}"))
    retired = await db.scalar(
        text(
            "SELECT count(*) FROM interview_questions q WHERE q.retired_at IS NOT NULL"
        )
    )
    return {
        "buckets": counts,
        "generatedInReview": int(generated or 0),
        "approved": int(approved or 0),
        "unverified": int(unverified or 0),
        "retired": int(retired or 0),
        "roles": roles,
        # Whether this account may change content (expert) or only read (admin).
        "canEditContent": is_expert(roles),
    }


async def _reviews(db: AsyncSession, version_id: object) -> list[dict]:
    rows = await db.execute(
        text(
            "SELECT r.id, r.reviewer_id, r.review_type, r.decision, r.comment, r.reviewed_at, r.checklist, "
            "u.name AS reviewer_name, u.email AS reviewer_email "
            "FROM question_reviews r LEFT JOIN users u ON CAST(u.id AS TEXT) = r.reviewer_id "
            "WHERE r.question_version_id = :version_id ORDER BY r.reviewed_at"
        ),
        {"version_id": version_id},
    )
    return [
        {
            "id": str(row["id"]),
            "reviewerId": row["reviewer_id"],
            "reviewer": row["reviewer_name"] or row["reviewer_email"],
            "reviewType": row["review_type"],
            "decision": row["decision"],
            "comment": row["comment"],
            # Items the reviewer left unticked: why a question was sent back or rejected.
            "unconfirmed": [
                key for key in REVIEW_CHECKLIST if (row["checklist"] or {}).get(key) is False
            ],
            "reviewedAt": row["reviewed_at"].isoformat() if row["reviewed_at"] else None,
        }
        for row in rows.mappings().all()
    ]


async def _attestation(db: AsyncSession, version_id: object) -> dict | None:
    """How the version entered the active bank: kind, who, when (question_approvals)."""
    row = (
        await db.execute(
            text(
                "SELECT a.approval_kind, a.approver_id, a.approved_at, a.approval_policy_version, "
                "u.name AS approver_name, u.email AS approver_email "
                "FROM question_approvals a LEFT JOIN users u ON CAST(u.id AS TEXT) = a.approver_id "
                "WHERE a.question_version_id = :version_id"
            ),
            {"version_id": version_id},
        )
    ).mappings().one_or_none()
    if row is None:
        return None
    return {
        "kind": row["approval_kind"],
        "byId": row["approver_id"],
        "by": row["approver_name"] or row["approver_email"],
        "at": row["approved_at"].isoformat() if row["approved_at"] else None,
        "policyVersion": row["approval_policy_version"],
    }


async def _person(db: AsyncSession, user_id: str | None) -> str | None:
    if not user_id or user_id == GENERATED_QUESTION_AUTHOR:
        return None
    row = (
        await db.execute(
            text("SELECT name, email FROM users WHERE CAST(id AS TEXT) = :id"), {"id": user_id}
        )
    ).mappings().one_or_none()
    return (row["name"] or row["email"]) if row else None


async def _latest_question_edit(db: AsyncSession, version_id: object) -> str | None:
    """Timestamp of the latest direct edit, if the audit table is available."""
    try:
        edited_at = await db.scalar(
            text(
                "SELECT max(created_at) FROM admin_access_logs "
                "WHERE target_id = :target_id AND action = 'EDIT_QUESTION'"
            ),
            {"target_id": str(version_id)},
        )
    except Exception:  # noqa: BLE001 - older installations may not have audit logs yet
        await db.rollback()
        return None
    return edited_at.isoformat() if edited_at else None


@router.get("/questions/{question_id}")
async def get_question(
    question_id: UUID,
    actor: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
) -> dict:
    row = await db.execute(
        text(
            f"SELECT {_VERSION_COLUMNS}, qv.objective, "
            "qv.thinking_seconds, qv.hard_answer_seconds, qv.source_refs, q.current_approved_version_id, "
            "q.created_at AS question_created_at, "
            f"{trust_tier_sql('qv')} AS trust_tier, {_ASKED_COUNT_SQL} AS asked_count, "
            f"{_LOCALIZED_TEXT_SQL} AS localized_text "
            "FROM interview_questions q JOIN LATERAL (SELECT * FROM interview_question_versions v "
            "WHERE v.question_id = q.id ORDER BY v.created_at DESC LIMIT 1) qv ON true WHERE q.id = :id"
        ),
        {"id": question_id},
    )
    item = row.mappings().one_or_none()
    if item is None:
        raise HTTPException(status_code=404, detail="Question not found.")
    mappings = await db.execute(
        text(
            f"SELECT m.concept_id, m.purpose, m.relevance, {_CONCEPT_LABEL_SQL} AS label "
            "FROM question_version_taxonomy_concepts m "
            "WHERE question_version_id = :version_id ORDER BY purpose, concept_id"
        ),
        {"version_id": item["question_version_id"]},
    )
    summary = await _question_summary(dict(item), mappings.mappings().all())
    summary["currentVersion"]["objective"] = item["objective"]
    created_at = item["question_created_at"].isoformat() if item["question_created_at"] else None
    summary["createdAt"] = created_at
    summary["updatedAt"] = await _latest_question_edit(db, item["question_version_id"]) or (
        item["created_at"].isoformat() if item["created_at"] else created_at
    )
    summary["currentVersion"]["createdBy"] = item["created_by"]
    summary["currentVersion"]["thinkingSeconds"] = item["thinking_seconds"]
    summary["currentVersion"]["hardAnswerSeconds"] = item["hard_answer_seconds"]
    summary["currentVersion"]["sourceRefs"] = list(item["source_refs"] or [])
    approved_id = item["current_approved_version_id"]
    summary["approvedVersionId"] = str(approved_id) if approved_id else None
    summary["rubric"] = await _version_rubric(db, item["question_version_id"])
    reviews = await _reviews(db, item["question_version_id"])
    summary["reviews"] = reviews
    summary["attestation"] = await _attestation(db, item["question_version_id"])
    summary["currentVersion"]["createdByName"] = await _person(db, item["created_by"])
    summary["actions"] = version_actions(
        status=item["status"],
        created_by=item["created_by"],
        actor_id=str(actor["sub"]),
        roles=actor.get("roles") or [],
        has_rubric=summary["rubric"] is not None,
        trust_tier=item["trust_tier"],
        retired=item["retired_at"] is not None,
    )
    summary["reviewTypes"] = list(REVIEW_TYPES)
    summary["reviewChecklist"] = list(REVIEW_CHECKLIST)
    return summary


async def _version_rubric(db: AsyncSession, version_id: object) -> dict | None:
    link = await db.execute(
        text(
            "SELECT rv.id, rv.version, rv.minimum_coverage, rv.approved_at, r.stable_key "
            "FROM question_version_rubrics qvr JOIN rubric_versions rv ON rv.id = qvr.rubric_version_id "
            "JOIN rubrics r ON r.id = rv.rubric_id WHERE qvr.question_version_id = :version_id"
        ),
        {"version_id": version_id},
    )
    rubric = link.mappings().one_or_none()
    if rubric is None:
        return None
    criteria = await db.execute(
        text(
            "SELECT rc.stable_key, rc.name, rc.description, rc.weight, rc.critical, "
            "COALESCE(json_agg(json_build_object('level', ra.level, 'description', ra.description) "
            "ORDER BY ra.level) FILTER (WHERE ra.level IS NOT NULL), '[]'::json) AS anchors "
            "FROM rubric_criteria rc LEFT JOIN rubric_anchors ra ON ra.criterion_id = rc.id "
            "WHERE rc.rubric_version_id = :rubric_version_id "
            "GROUP BY rc.id ORDER BY rc.display_order"
        ),
        {"rubric_version_id": rubric["id"]},
    )
    return {
        "rubricVersionId": str(rubric["id"]),
        "stableKey": rubric["stable_key"],
        "version": rubric["version"],
        "minimumCoverage": float(rubric["minimum_coverage"]),
        "approved": rubric["approved_at"] is not None,
        "criteria": [
            {
                "stableKey": row["stable_key"],
                "name": row["name"],
                "description": row["description"],
                "weight": float(row["weight"]),
                "critical": row["critical"],
                "anchors": row["anchors"],
            }
            for row in criteria.mappings().all()
        ],
    }


@router.get("/rubrics")
async def list_rubrics(
    _: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
    q: str | None = Query(default=None, max_length=200),
) -> dict:
    params: dict[str, object] = {}
    where = ""
    if q:
        where = " WHERE r.stable_key ILIKE :q"
        params["q"] = f"%{q.strip()}%"
    rows = await db.execute(
        text(
            "SELECT r.id, r.stable_key, rv.id AS version_id, rv.version, rv.approved_at, "
            "count(rc.id) AS criteria_count, coalesce(sum(rc.weight), 0) AS total_weight, "
            "owner.question_id, owner.question_stable_key, owner.question_version "
            "FROM rubrics r LEFT JOIN rubric_versions rv ON rv.id = r.current_version_id "
            "LEFT JOIN rubric_criteria rc ON rc.rubric_version_id = rv.id "
            # Rubrics are authored on a question version (key `<question>@<version>`)
            # and may be reused by imports; the owner is the question whose key
            # matches, else the earliest linked question version.
            "LEFT JOIN LATERAL (SELECT qv.question_id, q.stable_key AS question_stable_key, "
            "qv.version AS question_version FROM rubric_versions orv "
            "JOIN question_version_rubrics qvr ON qvr.rubric_version_id = orv.id "
            "JOIN interview_question_versions qv ON qv.id = qvr.question_version_id "
            "JOIN interview_questions q ON q.id = qv.question_id "
            "WHERE orv.rubric_id = r.id "
            "ORDER BY (q.stable_key || '@' || qv.version = r.stable_key) DESC, qv.created_at "
            "LIMIT 1) owner ON true"
            + where
            + " GROUP BY r.id, r.stable_key, rv.id, rv.version, rv.approved_at, "
            "owner.question_id, owner.question_stable_key, owner.question_version ORDER BY r.stable_key"
        ),
        params,
    )
    return {
        "items": [
            {
                "rubricId": str(row["id"]),
                "stableKey": row["stable_key"],
                "questionId": None if row["question_id"] is None else str(row["question_id"]),
                "questionStableKey": row["question_stable_key"],
                "questionVersion": row["question_version"],
                "currentVersion": None
                if row["version_id"] is None
                else {
                    "rubricVersionId": str(row["version_id"]),
                    "version": row["version"],
                    "status": "APPROVED" if row["approved_at"] else "DRAFT",
                    "criteriaCount": row["criteria_count"],
                    "totalWeight": float(row["total_weight"]),
                },
            }
            for row in rows.mappings().all()
        ]
    }


@router.post("/question-versions/{version_id}/revise", status_code=status.HTTP_201_CREATED)
async def revise_version(
    version_id: UUID,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    version = await QuestionBankService(db).revise(version_id, actor["sub"])
    await db.commit()
    await record_admin_action(
        db, actor, "REVISE_QUESTION", target_id=version.id, detail={"fromVersionId": str(version_id)}
    )
    return _version_response(version)


@router.patch("/question-versions/{version_id}")
async def update_draft(
    version_id: UUID,
    payload: UpdateQuestionDraftRequest,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    version = await QuestionBankService(db).update_draft(version_id, actor["sub"], payload)
    await db.commit()
    await record_admin_action(
        db, actor, "EDIT_QUESTION", target_id=version_id, detail={"fields": sorted(payload.model_fields_set)}
    )
    return _version_response(version)


@router.put("/question-versions/{version_id}/rubric")
async def attach_rubric(
    version_id: UUID,
    payload: AttachRubricRequest,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    rubric_version = await QuestionBankService(db).attach_rubric(version_id, actor["sub"], payload)
    await db.commit()
    await record_admin_action(
        db, actor, "EDIT_RUBRIC", target_id=version_id, detail={"rubricVersionId": str(rubric_version.id)}
    )
    return {"questionVersionId": str(version_id), "rubricVersionId": str(rubric_version.id)}


@router.post("/question-versions/{version_id}/submit")
async def submit(
    version_id: UUID,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Send a draft to another expert for a peer review (optional path; ``publish`` is the direct one)."""
    version = await QuestionBankService(db).submit(version_id, actor["sub"])
    await db.commit()
    await record_admin_action(db, actor, "SUBMIT_QUESTION", target_id=version_id)
    return _version_response(version)


@router.post("/question-versions/{version_id}/publish")
async def publish(
    version_id: UUID,
    payload: PublishRequest | None = None,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """The expert publishes their own draft into the active bank (plan phase 2)."""
    policy = payload.approval_policy_version if payload else PublishRequest().approval_policy_version
    version = await QuestionBankService(db).publish(version_id, actor["sub"], policy)
    enqueue_question_embeddings([str(version.id)])
    await db.commit()
    await record_admin_action(db, actor, "PUBLISH_QUESTION", target_id=version_id, detail={"policy": policy})
    return _version_response(version)


@router.post("/question-versions/{version_id}/reviews", status_code=status.HTTP_201_CREATED)
async def review(
    version_id: UUID,
    payload: ReviewRequest,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Record a review opinion; REQUEST_CHANGES and REJECT need a reason and move the version."""
    service = QuestionBankService(db)
    review_record = await service.record_review(version_id, actor["sub"], payload)
    await notify_question_author(
        db, await service._version_or_404(version_id), review_record.decision, comment=payload.comment
    )
    await db.commit()
    await record_admin_action(
        db, actor, "REVIEW_QUESTION", target_id=version_id, detail={"decision": review_record.decision}
    )
    return {"reviewId": str(review_record.id), "decision": review_record.decision}


@router.post("/question-versions/{version_id}/approve")
async def approve(
    version_id: UUID,
    payload: ApproveRequest,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """The expert approves an AI proposal (or a peer's submission) into the active bank (plan phase 3)."""
    version = await QuestionBankService(db).approve(
        version_id, actor["sub"], payload.approval_policy_version, payload.checklist, payload.comment
    )
    enqueue_question_embeddings([str(version.id)])
    await notify_question_author(db, version, "APPROVED")
    await db.commit()
    await record_admin_action(db, actor, "APPROVE_QUESTION", target_id=version_id, detail={"provenance": version.provenance})
    return _version_response(version)


@router.post("/question-versions/{version_id}/verify", status_code=status.HTTP_201_CREATED)
async def verify(
    version_id: UUID,
    payload: VerifyRequest | None = None,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """An expert vouches for an approved version nobody checked (the seeded or legacy bank)."""
    review_record = await QuestionBankService(db).verify(
        version_id, str(actor["sub"]), payload.comment if payload else None,
        payload.checklist if payload else None,
    )
    await db.commit()
    await record_admin_action(db, actor, "VERIFY_QUESTION", target_id=version_id)
    return {"reviewId": str(review_record.id), "trust": "reviewed"}


@router.get("/difficulty-guide")
async def get_difficulty_guide(
    _: dict = Depends(_read),
    locale: str = Query(default="vi-VN", max_length=35),
) -> dict:
    """What each difficulty band means, for the authoring and review screens."""
    return {
        "version": GUIDE_VERSION,
        "levels": difficulty_guide(locale),
        "calibrationMinSample": CALIBRATION_MIN_SAMPLE,
    }


@router.get("/active")
async def list_active_questions(
    # Returns canonical text and the scoring objective of every approved
    # question; a candidate must never be able to read the bank before an
    # interview.
    _: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
    limit: int = 50,
) -> dict:
    result = await db.execute(
        text("SELECT * FROM active_question_bank ORDER BY stable_key LIMIT :limit"),
        {"limit": min(max(limit, 1), 200)},
    )
    return {"items": [dict(row) for row in result.mappings().all()]}


@router.get("/coverage")
async def question_coverage(
    _: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """How well the bank covers locked sessions and the ACTIVE jobs' must-have skills (expert and admin)."""
    from src.modules.interviews.facade import question_coverage_report

    return await question_coverage_report(db)


# --------------------------------------------------------------------------- suggestions from real interviews


class InsightsRunRequest(BaseModel):
    withAi: bool = True


class SuggestionDecision(BaseModel):
    decision: Literal["ACCEPT", "DISMISS"]
    note: str | None = Field(default=None, max_length=500)


@router.get("/insights")
async def insights_state(
    _: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """The last analysis run and how many suggestions are open, per kind."""
    return {"run": insights.run_state(), "open": await insights.counts(db)}


@router.post("/insights/run", status_code=status.HTTP_202_ACCEPTED)
async def run_insights(
    payload: InsightsRunRequest | None = None,
    # Running the aggregate analysis is a technical job: admin or expert may start it.
    actor: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Analyse real answers to bank questions in the background (up to 5 LLM calls with ``withAi``)."""
    with_ai = payload.withAi if payload else True
    state = insights.start_run(with_ai=with_ai)
    await record_admin_action(db, actor, "RUN_BANK_INSIGHTS", detail={"withAi": with_ai})
    return {"run": state}


@router.get("/suggestions")
async def list_bank_suggestions(
    _: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
    status_filter: Literal["OPEN", "ACCEPTED", "DISMISSED"] = Query(default="OPEN", alias="status"),
    question_id: UUID | None = Query(default=None, alias="questionId"),
    kind: str | None = Query(default=None, max_length=24),
) -> dict:
    return {"items": await insights.list_suggestions(db, status=status_filter, question_id=question_id, kind=kind)}


@router.post("/suggestions/{suggestion_id}/decision")
async def decide_bank_suggestion(
    suggestion_id: UUID,
    payload: SuggestionDecision,
    actor: dict = Depends(_expert),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """The expert accepts (revision draft, AI variants, retirement) or dismisses one suggestion."""
    outcome = await insights.decide(db, suggestion_id, actor, payload.decision, payload.note)
    await record_admin_action(
        db,
        actor,
        "DECIDE_BANK_SUGGESTION",
        target_id=suggestion_id,
        detail={"decision": payload.decision, **outcome["result"], "note": payload.note},
    )
    return outcome


class ReindexEmbeddingsRequest(BaseModel):
    # Re-embed every active version even when its content hash is unchanged (model swap, repair).
    force: bool = False


@router.get("/embeddings/status")
async def get_embedding_status(
    _: dict = Depends(_read),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Live state of the question embeddings (plan phase 9): counts, model, last run."""
    return await embedding_status(db)


@router.post("/embeddings/reindex", status_code=status.HTTP_202_ACCEPTED)
async def reindex_question_embeddings(
    payload: ReindexEmbeddingsRequest | None = None,
    # Operating the index is the admin's (plan 2.2: model/index/job/reindex); content is untouched.
    actor: dict = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> dict:
    force = bool(payload and payload.force)
    queued = enqueue_question_embeddings(None, force=force)
    await record_admin_action(
        db, actor, "REINDEX_QUESTION_EMBEDDINGS", target_id=None, detail={"force": force, "queued": queued}
    )
    return {"queued": queued, "force": force}


@router.post("/coverage/prepare", status_code=status.HTTP_202_ACCEPTED)
async def prepare_question_coverage(
    # Queues AI question generation: the expert's call (plan phase 4), never the admin's.
    _: dict = Depends(_expert),
) -> dict:
    """Backfill: queue gated pre-generation for every ACTIVE job (idempotent)."""
    from src.modules.interviews.facade import enqueue_question_coverage

    return {"queued": enqueue_question_coverage()}
