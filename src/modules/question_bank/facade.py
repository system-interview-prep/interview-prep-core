"""Public Question Bank contract for other modules.

The interview selector uses it to file machine-generated questions for a skill
the bank does not cover yet. They enter the expert review queue (IN_REVIEW)
under a dedicated author id with provenance AI_GENERATED; only an interview
expert can approve them into the active bank.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from src.modules.question_bank.difficulty import difficulty_prompt_block
from src.modules.question_bank.schemas import (
    AttachRubricRequest,
    CreateQuestionDraftRequest,
    RubricCriterionInput,
)
from src.modules.question_bank.service import QuestionBankService
from src.modules.question_bank.trust import (
    GENERATED,
    INITIAL,
    PROVENANCE_AI_GENERATED,
    trust_summary,
    trust_tier_sql,
    trust_tiers,
)

TRUST_GENERATED, TRUST_INITIAL = GENERATED, INITIAL
GENERATED_QUESTION_AUTHOR = "system-question-generator"


class GeneratedQuestionRejected(ValueError):
    """The generated payload or its taxonomy mapping failed Question Bank validation."""


async def file_generated_question(
    db: AsyncSession,
    *,
    stable_key: str,
    taxonomy_version: str,
    skill_concept_id: str,
    competency_concept_id: str,
    locale: str,
    difficulty: str,
    text: str,
    objective: str,
    criteria: list[dict[str, Any]],
    timing: tuple[int, int, int],
    change_summary: str = "Generated because the bank had no question for this skill.",
) -> UUID:
    """Create a generated draft with its rubric and submit it for review.

    Flushes only; the caller owns the transaction. Raises
    GeneratedQuestionRejected when validation fails.
    """
    thinking, soft, hard = timing
    service = QuestionBankService(db)
    try:
        draft = CreateQuestionDraftRequest.model_validate(
            {
                "stableKey": stable_key,
                "taxonomyVersion": taxonomy_version,
                "questionType": "technical",
                "difficultyBand": difficulty,
                "canonicalLocale": locale,
                "canonicalText": text,
                "objective": objective,
                "thinkingSeconds": thinking,
                "softAnswerSeconds": soft,
                "hardAnswerSeconds": hard,
                "changeSummary": change_summary,
                "taxonomyMappings": [
                    {"conceptId": skill_concept_id, "purpose": "TARGET_SKILL", "relevance": 1},
                    {"conceptId": competency_concept_id, "purpose": "PRIMARY_COMPETENCY", "relevance": 0.6},
                ],
            }
        )
        rubric = AttachRubricRequest(
            criteria=[RubricCriterionInput.model_validate(item) for item in criteria]
        )
        version = await service.create_draft(
            draft, GENERATED_QUESTION_AUTHOR, provenance=PROVENANCE_AI_GENERATED
        )
        await service.attach_rubric(version.id, GENERATED_QUESTION_AUTHOR, rubric)
        await service.submit(version.id, GENERATED_QUESTION_AUTHOR)
    except (HTTPException, ValueError) as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        raise GeneratedQuestionRejected(str(detail)) from exc
    return version.id


__all__ = [
    "GENERATED_QUESTION_AUTHOR",
    "TRUST_GENERATED",
    "TRUST_INITIAL",
    "GeneratedQuestionRejected",
    "difficulty_prompt_block",
    "file_generated_question",
    "trust_summary",
    "trust_tier_sql",
    "trust_tiers",
]
