"""Filtered semantic retrieval for the Planner's P2 ``search_question_bank`` tool.

Code filters the Question Bank first (``selection.py``: taxonomy, status,
rubric, type, locale, exposure, budget). This module only ranks what is left:
the cosine similarity between a target's JD requirement vectors and the stored
question vectors. Both sides come from caches written earlier:

* ``text_embeddings`` holds the requirement labels matching embedded
  (``matching/rag/vector_store.py``), keyed by content hash and model;
* ``question_embeddings`` holds the active question versions the worker
  embedded (``question_bank/embeddings.py``), with the hash of the embedded text.

No embedding provider is called here. A missing or stale vector leaves the
target on keyword ranking and is reported per target in
``TargetRetrieval.status``; a database error does the same for every target
and never fails the freeze. The similarity is computed by pgvector for the
pool's ids only; no vector is loaded into the application.

The ranking runs when the Agent's ``search_question_bank`` call names a
target (``SemanticRanker``), not ahead of the tool loop: what the plan records
is what the Agent actually searched.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings
from src.modules.matching.rag.vector_store import _parse_vector, content_hash
from src.modules.question_bank.embeddings import EMBEDDING_PURPOSE, question_embedding_text

logger = logging.getLogger(__name__)

RETRIEVAL_VERSION = "planner-semantic-retrieval-v1"

STATUS_READY = "ready"
STATUS_DISABLED = "disabled"
STATUS_NO_QUERY_TEXT = "no_query_text"
STATUS_NO_QUERY_VECTOR = "no_query_vector"
STATUS_NO_CANDIDATE_VECTORS = "no_candidate_vectors"
STATUS_ERROR = "error"


@dataclass(frozen=True)
class TargetRetrieval:
    """What semantic ranking could do for one target, and the scores it produced."""

    status: str
    # question_version_id -> cosine similarity to the target's query vector.
    # Candidates without a usable vector are absent and rank after scored ones.
    scores: dict[str, float] = field(default_factory=dict)
    query_texts: int = 0
    query_vectors: int = 0
    candidate_count: int = 0
    candidate_vectors: int = 0
    stale_vectors: int = 0

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "queryTexts": self.query_texts,
            "queryVectors": self.query_vectors,
            "candidateCount": self.candidate_count,
            "candidateVectors": self.candidate_vectors,
            "staleVectors": self.stale_vectors,
        }


def retrieval_enabled() -> bool:
    """Semantic ranking is opt-in and needs the question embedding pipeline."""
    settings = get_settings()
    return bool(
        settings.interview_planner_semantic_retrieval_enabled and settings.question_embeddings_enabled
    )


async def requirement_texts(db: AsyncSession, *, job_id: str | None) -> dict[str, str]:
    """requirement_id -> the wording matching embedded for that requirement.

    The text must be byte-identical to what matching embedded, so the content
    hash finds the cached vector: it is built by the same adapter and label
    function matching uses.
    """
    if not job_id:
        return {}
    result = await db.execute(
        text("SELECT structured_data FROM job_descriptions WHERE id = :id"),
        {"id": job_id},
    )
    row = result.mappings().one_or_none()
    data = row.get("structured_data") if row else None
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            data = None
    if not data:
        return {}
    from src.modules.job_descriptions.schemas import CanonicalJobDescription
    from src.modules.matching.application.facade import _requirement_label, canonical_job_from_description

    try:
        parsed = CanonicalJobDescription.model_validate(data)
        job = canonical_job_from_description(parsed, job_id=str(job_id))
    except (ValidationError, ValueError):
        return {}
    labels: dict[str, str] = {}
    for requirement in job.requirements:
        label = _requirement_label(requirement).strip()
        if label:
            labels[requirement.requirement_id] = label
    return labels


def _rationale(target: dict[str, Any]) -> dict[str, Any]:
    rationale = target.get("rationale") or {}
    if isinstance(rationale, str):
        try:
            rationale = json.loads(rationale)
        except ValueError:
            rationale = {}
    return rationale if isinstance(rationale, dict) else {}


def query_texts_for_target(target: dict[str, Any], labels: dict[str, str]) -> list[str]:
    """The JD requirement wordings behind a target, in rationale order, unique."""
    ids = _rationale(target).get("requirementIds") or []
    texts: list[str] = []
    for requirement_id in ids:
        label = labels.get(str(requirement_id))
        if label and label not in texts:
            texts.append(label)
    return texts


async def _text_vectors(
    db: AsyncSession, texts: list[str], *, model: str, dimension: int
) -> dict[str, list[float]]:
    if not texts:
        return {}
    by_hash = {content_hash(value): value for value in texts}
    result = await db.execute(
        text(
            "SELECT content_hash, CAST(embedding AS text) AS embedding FROM text_embeddings "
            "WHERE model = :model AND dimension = :dimension AND content_hash = ANY(:hashes)"
        ),
        {"model": model, "dimension": dimension, "hashes": list(by_hash)},
    )
    found: dict[str, list[float]] = {}
    for row in result.mappings().all():
        value = by_hash.get(row["content_hash"])
        vector = _parse_vector(row["embedding"])
        if value is not None and vector is not None and len(vector) == dimension:
            found[value] = vector
    return found


# Cosine similarity in the database (pgvector `<=>` is cosine distance), for
# the pool's ids only. The embedded text's parts come back so a stale vector
# (question edited after embedding) can be told apart by its content hash.
_QUESTION_SCORES_SQL = """
    SELECT CAST(e.question_version_id AS text) AS version_id,
           e.content_hash AS stored_hash,
           1 - (e.embedding <=> CAST(:query AS vector)) AS score,
           qv.canonical_text, qv.objective,
           COALESCE(
             (SELECT string_agg(ep.description, E'\\n' ORDER BY ep.display_order)
              FROM expected_points ep WHERE ep.question_version_id = qv.id),
             ''
           ) AS points
    FROM question_embeddings e
    JOIN interview_question_versions qv ON qv.id = e.question_version_id
    WHERE e.embedding_purpose = :purpose
      AND e.embedding_model = :model
      AND e.embedding_dimension = :dimension
      AND e.question_version_id = ANY(CAST(:ids AS uuid[]))
"""


def _uuid_strings(ids: list[str]) -> list[str]:
    valid: list[str] = []
    for item in ids:
        try:
            UUID(str(item))
        except (ValueError, AttributeError, TypeError):
            continue
        valid.append(str(item))
    return valid


async def _question_scores(
    db: AsyncSession, ids: list[str], query: list[float], *, model: str, dimension: int
) -> tuple[dict[str, float], set[str]]:
    """Cosine similarity of the given versions to ``query``, and the stale ids.

    A vector is stale when the question text changed after it was embedded
    (``content_hash`` no longer matches); such a vector is not used.
    """
    valid = _uuid_strings(ids)
    if not valid:
        return {}, set()
    result = await db.execute(
        text(_QUESTION_SCORES_SQL),
        {
            "purpose": EMBEDDING_PURPOSE,
            "model": model,
            "dimension": dimension,
            "ids": valid,
            "query": _vector_literal(query),
        },
    )
    scores: dict[str, float] = {}
    stale: set[str] = set()
    for row in result.mappings().all():
        version_id = str(row["version_id"])
        expected = content_hash(
            question_embedding_text(row["canonical_text"] or "", row["objective"] or "", row["points"] or "")
        )
        if row["stored_hash"] != expected:
            stale.add(version_id)
            continue
        if row["score"] is not None:
            scores[version_id] = round(float(row["score"]), 6)
    return scores, stale


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(value)) for value in vector) + "]"


def _mean_unit(vectors: list[list[float]]) -> list[float]:
    size = len(vectors[0])
    total = [0.0] * size
    for vector in vectors:
        for index in range(size):
            total[index] += vector[index]
    norm = math.sqrt(sum(value * value for value in total))
    return [value / norm for value in total] if norm > 0 else total


async def semantic_scores_for_targets(
    db: AsyncSession,
    *,
    job_id: str | None,
    targets: list[dict[str, Any]],
    candidate_ids_by_target: dict[str, list[str]],
    labels: dict[str, str] | None = None,
) -> dict[str, TargetRetrieval]:
    """Cosine scores of each target's code-filtered candidates, by target key.

    ``targets`` carry ``targetKey`` and the P1 ``rationale`` (its
    ``requirementIds`` name the JD wordings the query vector is built from).
    The query vector is the normalised mean of those requirement vectors;
    ``labels`` (requirement_id -> wording) is loaded when not given.
    Never raises: every failure is a per-target status.
    """
    keys = [str(target["targetKey"]) for target in targets]
    if not retrieval_enabled():
        return {key: TargetRetrieval(STATUS_DISABLED) for key in keys}
    settings = get_settings()
    model = settings.embedding_model.strip()
    dimension = settings.embedding_dimension
    results: dict[str, TargetRetrieval] = {}
    try:
        if labels is None:
            labels = await requirement_texts(db, job_id=job_id)
        query_texts = {str(target["targetKey"]): query_texts_for_target(target, labels) for target in targets}
        all_texts = sorted({value for values in query_texts.values() for value in values})
        text_vectors = await _text_vectors(db, all_texts, model=model, dimension=dimension)
        for key in keys:
            texts = query_texts.get(key) or []
            candidate_ids = [str(qid) for qid in candidate_ids_by_target.get(key) or []]
            if not texts:
                results[key] = TargetRetrieval(STATUS_NO_QUERY_TEXT, candidate_count=len(candidate_ids))
                continue
            vectors = [text_vectors[value] for value in texts if value in text_vectors]
            if not vectors:
                results[key] = TargetRetrieval(
                    STATUS_NO_QUERY_VECTOR, query_texts=len(texts), candidate_count=len(candidate_ids)
                )
                continue
            scores, stale_ids = await _question_scores(
                db, candidate_ids, _mean_unit(vectors), model=model, dimension=dimension
            )
            results[key] = TargetRetrieval(
                STATUS_READY if scores else STATUS_NO_CANDIDATE_VECTORS,
                scores=scores,
                query_texts=len(texts),
                query_vectors=len(vectors),
                candidate_count=len(candidate_ids),
                candidate_vectors=len(scores),
                stale_vectors=len(stale_ids),
            )
    except Exception as exc:  # noqa: BLE001 - ranking is an optimisation; the freeze goes on
        logger.warning("planner semantic retrieval skipped: %s", exc)
        for key in keys:
            results.setdefault(key, TargetRetrieval(STATUS_ERROR))
    return results


class SemanticRanker:
    """Scores a target's pool when the Agent's search call names it.

    Built by ``selection.py`` with the code-filtered pools; the P2 tool
    executor calls it with the target keys of each ``search_question_bank``
    call. Each target is scored once and cached; ``results`` holds the
    per-target outcome for the trace and the plan's ``plannerDecision``.
    """

    def __init__(
        self,
        db: AsyncSession,
        *,
        job_id: str | None,
        targets: list[dict[str, Any]],
        candidate_ids_by_target: dict[str, list[str]],
    ) -> None:
        self._db = db
        self._job_id = job_id
        self._targets = {str(target["targetKey"]): target for target in targets}
        self._pools = candidate_ids_by_target
        self._labels: dict[str, str] | None = None
        self.results: dict[str, TargetRetrieval] = {}

    async def __call__(self, target_keys: list[str]) -> dict[str, dict[str, float]]:
        pending = [key for key in target_keys if key in self._targets and key not in self.results]
        if pending:
            if self._labels is None:
                try:
                    self._labels = await requirement_texts(self._db, job_id=self._job_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("planner semantic retrieval has no requirement texts: %s", exc)
                    self._labels = {}
            self.results.update(
                await semantic_scores_for_targets(
                    self._db,
                    job_id=self._job_id,
                    targets=[self._targets[key] for key in pending],
                    candidate_ids_by_target={key: self._pools.get(key) or [] for key in pending},
                    labels=self._labels,
                )
            )
        return {key: dict(self.results[key].scores) for key in target_keys if key in self.results}
