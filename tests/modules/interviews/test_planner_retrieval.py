"""Filtered semantic retrieval for the P2 search tool (planner/retrieval.py, freeze.py)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from src.modules.interviews.agents.planner import retrieval
from src.modules.interviews.agents.planner.freeze import (
    _search_catalog,
    propose_question_bank_selection,
)
from src.modules.interviews.agents.planner.retrieval import (
    STATUS_DISABLED,
    STATUS_ERROR,
    STATUS_NO_CANDIDATE_VECTORS,
    STATUS_NO_QUERY_TEXT,
    STATUS_NO_QUERY_VECTOR,
    STATUS_READY,
    TargetRetrieval,
    semantic_scores_for_targets,
)
from src.modules.matching.rag.vector_store import content_hash
from src.modules.question_bank.embeddings import question_embedding_text

Q1, Q2, Q3 = str(uuid4()), str(uuid4()), str(uuid4())
DIM = 4


def _vec(*values: float) -> str:
    padded = list(values) + [0.0] * (DIM - len(values))
    return "[" + ",".join(repr(float(v)) for v in padded) + "]"


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norms = sum(a * a for a in left) ** 0.5 * sum(b * b for b in right) ** 0.5
    return dot / norms if norms else 0.0


def _rows(*rows: dict) -> MagicMock:
    result = MagicMock()
    result.mappings.return_value.all.return_value = list(rows)
    return result


def _one(row: dict | None) -> MagicMock:
    result = MagicMock()
    result.mappings.return_value.one_or_none.return_value = row
    return result


def _question_row(
    version_id: str, vector: str, *, text: str = "Explain Docker networking.", stale: bool = False
):
    body = question_embedding_text(text, "", "")
    return {
        "version_id": version_id,
        "stored_hash": "0" * 64 if stale else content_hash(body),
        "embedding": vector,
        "canonical_text": text,
        "objective": "",
        "points": "",
    }


def _db(*, text_rows=(), question_rows=(), job=None, fail: str | None = None) -> AsyncMock:
    async def execute(query, params=None):
        sql = str(query)
        if fail and fail in sql:
            raise RuntimeError("database unavailable")
        if "FROM job_descriptions" in sql:
            return _one({"structured_data": job} if job is not None else None)
        if "FROM text_embeddings" in sql:
            wanted = set(params["hashes"])
            return _rows(*[row for row in text_rows if row["content_hash"] in wanted])
        if "FROM question_embeddings" in sql:
            # pgvector computes `1 - (embedding <=> query)` in the database; the
            # mock does the same arithmetic on the literal the module sends.
            wanted = set(params["ids"])
            query = json.loads(params["query"])
            return _rows(
                *[
                    {**row, "score": _cosine(query, json.loads(row["embedding"]))}
                    for row in question_rows
                    if row["version_id"] in wanted
                ]
            )
        raise AssertionError(f"unexpected query: {sql[:60]}")

    db = AsyncMock()
    db.execute.side_effect = execute
    return db


def _enable(monkeypatch, *, enabled: bool = True) -> None:
    settings = MagicMock()
    settings.interview_planner_semantic_retrieval_enabled = enabled
    settings.question_embeddings_enabled = True
    settings.embedding_model = "text-embedding-3-small"
    settings.embedding_dimension = DIM
    monkeypatch.setattr(retrieval, "get_settings", lambda: settings)


def _labels(monkeypatch, labels: dict[str, str]) -> None:
    async def requirement_texts(db, *, job_id):
        return labels

    monkeypatch.setattr(retrieval, "requirement_texts", requirement_texts)


TARGET = {"targetKey": "internal-2026.1:docker", "rationale": {"requirementIds": ["req-1"]}}


@pytest.mark.asyncio
async def test_ranks_candidates_by_cosine_to_the_requirement_vector(monkeypatch):
    _enable(monkeypatch)
    _labels(monkeypatch, {"req-1": "Docker"})
    db = _db(
        text_rows=[{"content_hash": content_hash("Docker"), "embedding": _vec(1, 0)}],
        question_rows=[
            _question_row(Q1, _vec(0, 1)),  # orthogonal
            _question_row(Q2, _vec(1, 0.2)),  # close
            _question_row(Q3, _vec(0.5, 0.5)),
        ],
    )
    result = await semantic_scores_for_targets(
        db, job_id="job-1", targets=[TARGET], candidate_ids_by_target={TARGET["targetKey"]: [Q1, Q2, Q3]}
    )
    item = result[TARGET["targetKey"]]
    assert item.status == STATUS_READY
    assert item.query_vectors == 1 and item.candidate_vectors == 3
    assert sorted(item.scores, key=item.scores.get, reverse=True) == [Q2, Q3, Q1]
    assert item.scores[Q1] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_stale_question_vectors_are_not_used(monkeypatch):
    _enable(monkeypatch)
    _labels(monkeypatch, {"req-1": "Docker"})
    db = _db(
        text_rows=[{"content_hash": content_hash("Docker"), "embedding": _vec(1, 0)}],
        question_rows=[_question_row(Q1, _vec(1, 0), stale=True), _question_row(Q2, _vec(0, 1))],
    )
    result = await semantic_scores_for_targets(
        db, job_id="job-1", targets=[TARGET], candidate_ids_by_target={TARGET["targetKey"]: [Q1, Q2]}
    )
    item = result[TARGET["targetKey"]]
    assert item.status == STATUS_READY
    assert set(item.scores) == {Q2}
    assert item.stale_vectors == 1


@pytest.mark.asyncio
async def test_query_vector_is_the_mean_of_every_requirement_vector(monkeypatch):
    _enable(monkeypatch)
    _labels(monkeypatch, {"req-1": "Docker", "req-2": "Kubernetes"})
    target = {"targetKey": "t", "rationale": {"requirementIds": ["req-1", "req-2", "req-1"]}}
    db = _db(
        text_rows=[
            {"content_hash": content_hash("Docker"), "embedding": _vec(1, 0)},
            {"content_hash": content_hash("Kubernetes"), "embedding": _vec(0, 1)},
        ],
        question_rows=[_question_row(Q1, _vec(1, 1)), _question_row(Q2, _vec(1, 0))],
    )
    result = await semantic_scores_for_targets(
        db, job_id="job-1", targets=[target], candidate_ids_by_target={"t": [Q1, Q2]}
    )
    item = result["t"]
    assert item.query_texts == 2 and item.query_vectors == 2
    assert item.scores[Q1] == pytest.approx(1.0)
    assert item.scores[Q2] == pytest.approx(0.7071, abs=1e-3)


@pytest.mark.asyncio
async def test_each_missing_input_reports_its_own_status(monkeypatch):
    _enable(monkeypatch)
    _labels(monkeypatch, {"req-1": "Docker"})
    db = _db(text_rows=[], question_rows=[])
    no_text = {"targetKey": "a", "rationale": {"requirementIds": ["req-unknown"]}}
    no_vector = {"targetKey": "b", "rationale": {"requirementIds": ["req-1"]}}
    result = await semantic_scores_for_targets(
        db, job_id="job-1", targets=[no_text, no_vector], candidate_ids_by_target={"a": [Q1], "b": [Q1]}
    )
    assert result["a"].status == STATUS_NO_QUERY_TEXT
    assert result["b"].status == STATUS_NO_QUERY_VECTOR
    assert result["a"].scores == {} and result["b"].scores == {}

    db = _db(
        text_rows=[{"content_hash": content_hash("Docker"), "embedding": _vec(1, 0)}],
        question_rows=[],
    )
    result = await semantic_scores_for_targets(
        db, job_id="job-1", targets=[no_vector], candidate_ids_by_target={"b": [Q1]}
    )
    assert result["b"].status == STATUS_NO_CANDIDATE_VECTORS


@pytest.mark.asyncio
async def test_flag_off_and_database_errors_never_raise(monkeypatch):
    _enable(monkeypatch, enabled=False)
    db = AsyncMock()
    result = await semantic_scores_for_targets(
        db, job_id="job-1", targets=[TARGET], candidate_ids_by_target={}
    )
    assert result[TARGET["targetKey"]].status == STATUS_DISABLED
    db.execute.assert_not_called()

    _enable(monkeypatch)
    _labels(monkeypatch, {"req-1": "Docker"})
    db = _db(fail="FROM text_embeddings")
    result = await semantic_scores_for_targets(
        db, job_id="job-1", targets=[TARGET], candidate_ids_by_target={TARGET["targetKey"]: [Q1]}
    )
    assert result[TARGET["targetKey"]].status == STATUS_ERROR


@pytest.mark.asyncio
async def test_non_uuid_candidate_ids_skip_the_vector_query(monkeypatch):
    _enable(monkeypatch)
    _labels(monkeypatch, {"req-1": "Docker"})
    db = _db(text_rows=[{"content_hash": content_hash("Docker"), "embedding": _vec(1, 0)}])
    result = await semantic_scores_for_targets(
        db, job_id="job-1", targets=[TARGET], candidate_ids_by_target={TARGET["targetKey"]: ["legacy-q1"]}
    )
    assert result[TARGET["targetKey"]].status == STATUS_NO_CANDIDATE_VECTORS
    assert not any("FROM question_embeddings" in str(call.args[0]) for call in db.execute.call_args_list)


@pytest.mark.asyncio
async def test_requirement_texts_use_the_wording_matching_embedded():
    from tests.modules.matching.test_matching_pipeline import _evidence

    job = {
        "schemaVersion": "1.0",
        "jobTitle": "Backend Developer",
        "seniority": "senior",
        "employmentType": "full_time",
        "workMode": "hybrid",
        "location": "Hà Nội",
        "responsibilities": [{"text": "Build reliable APIs", "evidenceRefs": ["jd-ev"]}],
        "benefits": [],
        "requirements": [
            {
                "requirementId": "req-docker",
                "kind": "skill",
                "priority": "must_have",
                "concept": {
                    "conceptId": "skill-docker",
                    "scheme": "internal",
                    "taxonomyVersion": "2026.1",
                    "label": "Docker",
                },
                "rawLabel": "Docker + Linux",
                "evidenceRefs": ["jd-ev"],
            },
            {
                "requirementId": "req-degree",
                "kind": "education",
                "priority": "must_have",
                "rawLabel": "Bachelor degree in Computer Science",
                "evidenceRefs": ["jd-ev"],
            },
        ],
        "evidence": [_evidence("jd-ev", "jd-doc", "Build reliable APIs")],
        "parsing": {
            "parserVersion": "hybrid-jd-v1",
            "extractionVersion": "test",
            "parsedAt": "2026-09-12T00:00:00Z",
            "status": "ready",
        },
    }
    labels = await retrieval.requirement_texts(_db(job=job), job_id="job-1")
    # The posting's own wording (what matching embedded), not the concept label.
    assert labels["req-docker"] == "Docker + Linux"
    assert labels["req-degree"] == "Bachelor degree in Computer Science"
    # A JSON string column and an invalid payload degrade to "no texts".
    assert await retrieval.requirement_texts(_db(job=json.dumps(job)), job_id="job-1") == labels
    assert await retrieval.requirement_texts(_db(job={"schemaVersion": "1.0"}), job_id="job-1") == {}
    db = _db(job=None)
    assert await retrieval.requirement_texts(db, job_id="job-1") == {}
    assert await retrieval.requirement_texts(db, job_id=None) == {}


# --- freeze.py: the search tool uses the scores ---------------------------------


def _catalog() -> dict:
    return {
        "t": {
            "targetKey": "t",
            "label": "Docker",
            "requestedCount": 1,
            "candidates": [
                {"questionVersionId": "q1", "questionText": "docker docker docker"},
                {"questionVersionId": "q2", "questionText": "kubernetes"},
                {"questionVersionId": "q3", "questionText": "no vector docker"},
            ],
        }
    }


def test_search_ranks_by_semantic_score_then_keywords_and_marks_the_ranking():
    rows = _search_catalog(
        catalog=_catalog(),
        target_keys=["t"],
        query="docker",
        limit=3,
        semantic_scores={"t": {"q1": 0.2, "q2": 0.9}},
    )
    row = rows[0]
    assert row["rankedBy"] == "semantic"
    assert [item["questionVersionId"] for item in row["candidates"]] == ["q2", "q1", "q3"]
    assert row["candidates"][0]["semanticScore"] == 0.9
    assert "semanticScore" not in row["candidates"][2]


def test_search_without_scores_keeps_keyword_ranking():
    rows = _search_catalog(catalog=_catalog(), target_keys=["t"], query="docker", limit=3)
    assert rows[0]["rankedBy"] == "keyword"
    assert [item["questionVersionId"] for item in rows[0]["candidates"]] == ["q1", "q3", "q2"]
    same = _search_catalog(catalog=_catalog(), target_keys=["t"], query="docker", limit=3, semantic_scores={})
    assert same[0]["candidates"] == rows[0]["candidates"]


def test_semantic_scores_cannot_widen_the_pool():
    rows = _search_catalog(
        catalog=_catalog(),
        target_keys=["t"],
        query="",
        limit=5,
        semantic_scores={"t": {"q-outside": 1.0, "q2": 0.5}},
    )
    assert [item["questionVersionId"] for item in rows[0]["candidates"]] == ["q2", "q1", "q3"]


@pytest.mark.asyncio
async def test_search_call_runs_the_ranker_and_shows_scores_in_its_result():
    """Retrieval happens when the Agent searches: the ranker is called with the
    target keys of that call, the result carries each candidate's score, and
    the raw score map never enters the model's context."""
    ranked: list[list[str]] = []

    async def ranker(target_keys: list[str]) -> dict[str, dict[str, float]]:
        ranked.append(list(target_keys))
        return {"t": {"q2": 0.9, "q1": 0.1}}

    context = {
        "sessionId": "s-1",
        "locale": "en-US",
        "targets": list(_catalog().values()),
        "semanticRanker": ranker,
    }
    seen: list[dict] = []

    async def generate(*, input_items, tools, **kwargs):
        if isinstance(input_items, str):
            seen.append(json.loads(input_items))
            return [
                {
                    "name": "search_question_bank",
                    "call_id": "c1",
                    "arguments": {"targetKeys": ["t"], "query": "docker", "limitPerTarget": 2},
                }
            ]
        output = json.loads(input_items[-1]["output"])
        seen.append(output)
        first = output["targets"][0]["candidates"][0]["questionVersionId"]
        return [
            {
                "name": "submit_question_bank_selection",
                "call_id": "c2",
                "arguments": {"selections": [{"targetKey": "t", "questionVersionIds": [first]}]},
            }
        ]

    result = await propose_question_bank_selection(context, generate=generate)
    assert result == [{"targetKey": "t", "questionVersionIds": ["q2"]}]
    assert ranked == [["t"]], "the ranker runs once, for the searched target"
    assert "semanticRanker" not in seen[0] and "semanticScores" not in seen[0]
    search_result = seen[1]["targets"][0]
    assert search_result["rankedBy"] == "semantic"
    assert [item["semanticScore"] for item in search_result["candidates"]] == [0.9, 0.1]


@pytest.mark.asyncio
async def test_ranker_is_not_called_for_a_target_outside_the_plan():
    async def ranker(target_keys):
        raise AssertionError("ranker must not run for unknown targets")

    context = {"targets": list(_catalog().values()), "semanticRanker": ranker}
    calls = iter(
        [
            [
                {
                    "name": "search_question_bank",
                    "call_id": "c1",
                    "arguments": {"targetKeys": ["nope"], "query": "", "limitPerTarget": 1},
                }
            ],
            [
                {
                    "name": "search_question_bank",
                    "call_id": "c2",
                    "arguments": {"targetKeys": ["t"], "query": "", "limitPerTarget": 1},
                }
            ],
            [
                {
                    "name": "submit_question_bank_selection",
                    "call_id": "c3",
                    "arguments": {"selections": [{"targetKey": "t", "questionVersionIds": ["q1"]}]},
                }
            ],
        ]
    )
    outputs: list[dict] = []

    async def generate(*, input_items, **kwargs):
        if not isinstance(input_items, str):
            outputs.append(json.loads(input_items[-1]["output"]))
        return next(calls)

    with pytest.raises(AssertionError):
        await propose_question_bank_selection(context, generate=generate)
    assert outputs[0]["accepted"] is False


@pytest.mark.asyncio
async def test_scores_for_an_unknown_target_are_rejected():
    context = {"targets": list(_catalog().values()), "semanticScores": {"other": {"q1": 1.0}}}
    with pytest.raises(ValueError):
        await propose_question_bank_selection(context, generate=AsyncMock())


def test_target_retrieval_payload_is_trace_safe():
    item = TargetRetrieval(
        STATUS_READY,
        scores={"q": 0.5},
        query_texts=1,
        query_vectors=1,
        candidate_count=2,
        candidate_vectors=1,
    )
    payload = item.to_payload()
    assert payload == {
        "status": "ready",
        "queryTexts": 1,
        "queryVectors": 1,
        "candidateCount": 2,
        "candidateVectors": 1,
        "staleVectors": 0,
    }
    assert "scores" not in payload


# --- selection.py: the freeze wires retrieval into the proposer context ----------


def _legacy_targets() -> list[dict]:
    return [
        {
            "selection_rank": 0,
            "taxonomy_version": "internal-2026.1",
            "concept_id": "skill-a",
            "label": "Skill A",
            "importance": 1.0,
            "target_question_count": 1,
            "rationale": {"source": "job_requirement", "requirementIds": ["req-1"]},
        }
    ]


def _legacy_db_with_contract(targets, candidates):
    """``_legacy_db`` whose READY plan carries the frozen Admin contract the proposer path needs."""
    from tests.modules.interviews.test_question_selector import _legacy_db, frozen_contract

    db, inserted = _legacy_db(targets, candidates)
    original = db.execute.side_effect
    plan = MagicMock()
    plan.mappings.return_value.one_or_none.return_value = {
        "status": "READY",
        "plan_payload": {
            "policyVersion": "interview-planner-v1",
            "difficulty": {"level": "intermediate"},
            "blueprint": frozen_contract(),
        },
    }
    plan.mappings.return_value.first.return_value = {"plan_payload": {}}

    async def execute(query, params=None):
        if "interview_session_plans" in str(query):
            return plan
        return await original(query, params)

    db.execute.side_effect = execute
    return db, inserted


@pytest.mark.asyncio
async def test_freeze_passes_scores_to_the_proposer_and_records_retrieval(monkeypatch):
    from src.modules.interviews.agents.planner import selection
    from src.modules.interviews.agents.planner.selection import select_and_freeze_questions
    from tests.modules.interviews.test_question_selector import _question_row

    key = "internal-2026.1:skill-a"
    # More candidates than the old 12-item cap: the Agent's pool is the whole
    # code-filtered set, so retrieval can surface a question the rule ranking
    # put last.
    ids = [f"qv-a{index}" for index in range(1, 16)]
    candidates = {
        "skill-a": [
            _question_row(stable_key=f"a{i}", question_version_id=qid) for i, qid in enumerate(ids, 1)
        ]
    }
    db, _inserted = _legacy_db_with_contract(_legacy_targets(), candidates)
    monkeypatch.setattr(selection, "retrieval_enabled", lambda: True)
    _labels(monkeypatch, {"req-1": "Skill A"})
    asked: dict = {}

    async def scores(db, *, job_id, targets, candidate_ids_by_target, labels=None):
        asked["targets"] = targets
        asked["pool"] = candidate_ids_by_target
        asked["labels"] = labels
        return {
            key: TargetRetrieval(
                STATUS_READY, scores={ids[-1]: 0.9, ids[0]: 0.1}, query_texts=1, query_vectors=1
            )
        }

    monkeypatch.setattr(retrieval, "semantic_scores_for_targets", scores)
    seen: dict = {}

    async def proposer(context):
        seen.update(context)
        # What the tool executor does on search_question_bank.
        fetched = await context["semanticRanker"]([key])
        assert fetched == {key: {ids[-1]: 0.9, ids[0]: 0.1}}
        assert await context["semanticRanker"]([key]) == fetched, "scored once, then cached"
        return [{"targetKey": key, "questionVersionIds": [ids[-1]]}]

    result = await select_and_freeze_questions(
        db=db,
        session_row={"id": "sess-sem", "plan_id": "plan-sem", "locale": "en-US", "job_id": "job-1"},
        question_selection_proposer=proposer,
    )

    assert asked["targets"] == [
        {"targetKey": key, "rationale": {"source": "job_requirement", "requirementIds": ["req-1"]}}
    ]
    assert set(asked["pool"][key]) == set(ids)
    assert asked["labels"] == {"req-1": "Skill A"}
    assert "semanticScores" not in seen
    assert result["technicalQuestionCount"] == 1
    decision = result["plannerDecision"]
    assert decision["source"] == "llm_proposal"
    assert decision["retrieval"]["version"] == retrieval.RETRIEVAL_VERSION
    assert decision["retrieval"]["targets"][key]["status"] == "ready"
    assert "scores" not in decision["retrieval"]["targets"][key]


@pytest.mark.asyncio
async def test_freeze_with_the_flag_off_is_unchanged(monkeypatch):
    from src.modules.interviews.agents.planner import selection
    from src.modules.interviews.agents.planner.selection import select_and_freeze_questions
    from tests.modules.interviews.test_question_selector import _question_row

    db, _inserted = _legacy_db_with_contract(
        _legacy_targets(), {"skill-a": [_question_row(stable_key="a1", question_version_id="qv-a1")]}
    )
    monkeypatch.setattr(selection, "retrieval_enabled", lambda: False)
    monkeypatch.setattr(retrieval, "semantic_scores_for_targets", AsyncMock(side_effect=AssertionError))
    seen: dict = {}

    async def proposer(context):
        seen.update(context)
        return [{"targetKey": "internal-2026.1:skill-a", "questionVersionIds": ["qv-a1"]}]

    result = await select_and_freeze_questions(
        db=db,
        session_row={"id": "sess-off", "plan_id": "plan-off", "locale": "en-US", "job_id": "job-1"},
        question_selection_proposer=proposer,
    )
    assert "semanticRanker" not in seen and "semanticScores" not in seen
    assert "retrieval" not in result["plannerDecision"]


@pytest.mark.asyncio
async def test_semantic_ranker_scores_only_named_targets_and_survives_label_errors(monkeypatch):
    from src.modules.interviews.agents.planner.retrieval import SemanticRanker

    async def failing_labels(db, *, job_id):
        raise RuntimeError("job row gone")

    monkeypatch.setattr(retrieval, "requirement_texts", failing_labels)
    calls: list[list[str]] = []

    async def scores(db, *, job_id, targets, candidate_ids_by_target, labels=None):
        calls.append([t["targetKey"] for t in targets])
        assert labels == {}
        return {t["targetKey"]: TargetRetrieval(STATUS_NO_QUERY_TEXT) for t in targets}

    monkeypatch.setattr(retrieval, "semantic_scores_for_targets", scores)
    ranker = SemanticRanker(
        AsyncMock(),
        job_id="job-1",
        targets=[{"targetKey": "a", "rationale": {}}, {"targetKey": "b", "rationale": {}}],
        candidate_ids_by_target={"a": ["q1"], "b": ["q2"]},
    )
    assert await ranker(["a", "unknown"]) == {"a": {}}
    assert await ranker(["a", "b"]) == {"a": {}, "b": {}}
    assert calls == [["a"], ["b"]]
    assert set(ranker.results) == {"a", "b"}
