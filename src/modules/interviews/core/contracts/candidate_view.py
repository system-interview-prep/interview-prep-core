"""What the candidate may see of a frozen question.

``interview_turns.question_snapshot`` is the planner's full record of a turn:
the wording, but also the rubric, the expected points, the canonical bank
entry and, for coding questions, the solution. Grading, the agents and the
admin pages need all of it. The candidate's own endpoints (``/plan``,
``/turns``, ``/runtime``, ``/chat/runtime``) must hand over only what the
room shows -- otherwise every spoken-output guard against hinting the answer
is defeated by a JSON response.

This is an allow-list on purpose. A new snapshot key is hidden until someone
adds it here and says why the candidate may have it.
"""

from __future__ import annotations

from typing import Any, Final

#: Top-level keys the room needs: identity, wording, timing, code scaffolding.
#: Never: ``rubric``, ``expectedPoints``, ``canonicalSnapshot``, ``solutionCode``,
#: ``mappingPurpose``, ``relevance``, ``blueprint`` (planner internals).
CANDIDATE_QUESTION_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schemaVersion",
        "selectorPolicyVersion",
        "questionVersionId",
        "stableKey",
        "version",
        "questionType",
        "stage",
        "difficulty",
        "locale",
        "canonicalLocale",
        "localizedFrom",
        "questionText",
        "spokenText",
        "spokenPrompt",
        "objective",
        "thinkingSeconds",
        "softAnswerSeconds",
        "hardAnswerSeconds",
        "selectionRank",
        "questionSource",
        "practiceTier",
        "competency",
        "projectId",
        "projectName",
        "starterCode",
        "testCasesCode",
        "language",
    }
)

#: Nested objects are reduced to their display fields.
_TAXONOMY_TARGET_KEYS: Final[frozenset[str]] = frozenset({"taxonomyVersion", "conceptId", "label"})
_TARGET_KEYS: Final[frozenset[str]] = frozenset({"conceptId", "label"})


def candidate_question_view(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    """The candidate-facing projection of one ``question_snapshot``.

    Returns a new dict; the snapshot is not modified. Unknown keys are dropped,
    ``taxonomyTarget`` and ``target`` keep only their identifying/display
    fields.
    """
    if not snapshot:
        return {}
    out: dict[str, Any] = {key: value for key, value in snapshot.items() if key in CANDIDATE_QUESTION_KEYS}
    taxonomy = snapshot.get("taxonomyTarget")
    if isinstance(taxonomy, dict):
        out["taxonomyTarget"] = {k: v for k, v in taxonomy.items() if k in _TAXONOMY_TARGET_KEYS}
    target = snapshot.get("target")
    if isinstance(target, dict):
        out["target"] = {k: v for k, v in target.items() if k in _TARGET_KEYS}
    return out


#: Keys of ``interview_chat_messages.metadata`` the room may read: UI state the
#: candidate already lives through (turn position, stage, whether an answer is
#: being processed, their own telemetry). Never the engine's verdict on the
#: answer (``missingAspect``, ``probeKind``), nor where the wording came from
#: (``generatedBy``, ``speechPlan``) -- those stay in the row for the admin
#: pages and the progress view.
CANDIDATE_MESSAGE_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "opening",
        "turnIndex",
        "stage",
        "competency",
        "icebreaker",
        "awaitingIcebreaker",
        "icebreakerConsumed",
        "awaitingCandidateAck",
        "transitionTopic",
        "warmupContinuation",
        "repeatRequest",
        "candidateQuestionIntent",
        "is_qna_answer",
        "purpose",
        "project_name",
        "project_id",
        "telemetry",
        "previousAnswer",
        "processingStatus",
    }
)


def candidate_message_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """The candidate-facing projection of one chat message's metadata."""
    if not metadata:
        return {}
    return {key: value for key, value in metadata.items() if key in CANDIDATE_MESSAGE_METADATA_KEYS}
