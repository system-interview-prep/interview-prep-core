import importlib

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from src.core.security import current_user
from src.infrastructure.database import get_db
from src.main import fastapi_app
from src.modules.system_feedback.repository import next_interview_prompt_state, next_matching_exit_state
from src.modules.system_feedback.schemas import FeedbackCreate

feedback_router = importlib.import_module("src.modules.system_feedback.router")


def test_feedback_schema_accepts_optional_text_with_context() -> None:
    payload = FeedbackCreate(
        contextType="matching",
        contextId="match-123",
        idempotencyKey="123e4567-e89b-12d3-a456-426614174000",
        rating="helpful",
        comment="  Kết quả hữu ích  ",
        contextSnapshot={"feature": "matching-result"},
    )

    assert payload.context_type == "matching"
    assert payload.comment == "Kết quả hữu ích"
    assert payload.context_snapshot == {"feature": "matching-result"}


@pytest.mark.parametrize(
    "payload",
    [
        {"contextType": "matching", "contextId": "match-1"},
        {"contextType": "matching", "rating": "helpful"},
        {
            "contextType": "general",
            "comment": "feedback",
            "contextSnapshot": {"resumeText": "private"},
        },
        {"contextType": "general", "comment": "feedback", "unexpected": True},
    ],
)
def test_feedback_schema_rejects_empty_or_untrusted_payload(payload: dict) -> None:
    with pytest.raises(ValidationError):
        FeedbackCreate.model_validate(payload)


def test_matching_prompt_is_offered_first_then_every_six_distinct_exits() -> None:
    count = 0
    last_run = None
    prompted_run = None
    decisions = []
    for index in range(1, 15):
        run_id = f"run-{index}"
        count, should_prompt, prompted_run = next_matching_exit_state(count, last_run, run_id, prompted_run)
        last_run = run_id
        decisions.append(should_prompt)

    assert decisions == [True] + [False] * 5 + [True] + [False] * 5 + [True, False]
    assert count == 1
    assert prompted_run == "run-13"


def test_interview_prompt_is_offered_first_then_every_six_distinct_sessions() -> None:
    count = 0
    last_session = None
    decisions = []
    for index in range(1, 14):
        count, should_prompt, last_session = next_interview_prompt_state(
            count, last_session, f"session-{index}"
        )
        decisions.append(should_prompt)

    assert decisions == [True] + [False] * 5 + [True] + [False] * 5 + [True]


def test_reopening_same_matching_result_does_not_count_or_prompt_again() -> None:
    assert next_matching_exit_state(0, "run-1", "run-1", "run-1") == (0, False, "run-1")


def test_reopening_same_interview_report_does_not_count_or_prompt_again() -> None:
    assert next_interview_prompt_state(0, "session-1", "session-1") == (0, False, "session-1")


async def _empty_db():
    yield None


async def _request_as_user(
    method: str, path: str, payload: dict, user: dict, monkeypatch, repository
) -> object:
    fastapi_app.dependency_overrides[get_db] = _empty_db
    fastapi_app.dependency_overrides[current_user] = lambda: user
    monkeypatch.setattr(feedback_router, "SystemFeedbackRepository", lambda _: repository)
    try:
        async with AsyncClient(transport=ASGITransport(app=fastapi_app), base_url="http://test") as client:
            return await client.request(method, path, json=payload)
    finally:
        fastapi_app.dependency_overrides.pop(get_db, None)
        fastapi_app.dependency_overrides.pop(current_user, None)


@pytest.mark.asyncio
async def test_feedback_routes_require_authentication() -> None:
    fastapi_app.dependency_overrides[get_db] = _empty_db
    try:
        async with AsyncClient(transport=ASGITransport(app=fastapi_app), base_url="http://test") as client:
            assert (
                await client.post("/feedback", json={
                    "contextType": "general", "idempotencyKey": "123e4567-e89b-12d3-a456-426614174000",
                    "comment": "idea",
                })
            ).status_code == 401
            assert (
                await client.post("/feedback/prompts/matching-exit", json={"matchingRunId": "run-1"})
            ).status_code == 401
            assert (
                await client.post(
                    "/feedback/prompts/interview-complete", json={"interviewSessionId": "session-1"}
                )
            ).status_code == 401
            assert (await client.get("/admin/feedback")).status_code == 401
            assert (
                await client.patch("/admin/feedback/feedback-1", json={"status": "resolved"})
            ).status_code == 401
    finally:
        fastapi_app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_authenticated_general_feedback_is_saved_without_private_context(monkeypatch) -> None:
    class Repository:
        saved = None

        async def save(self, user_id, payload):
            self.saved = (user_id, payload)
            return {"id": "feedback-1", "context_type": payload.context_type}

    repository = Repository()
    response = await _request_as_user(
        "POST",
        "/feedback",
        {
            "contextType": "general",
            "idempotencyKey": "123e4567-e89b-12d3-a456-426614174000",
            "comment": "Suggestion",
        },
        {"sub": "user-1", "roles": ["CANDIDATE"]},
        monkeypatch,
        repository,
    )

    assert response.status_code == 201
    assert repository.saved[0] == "user-1"
    assert repository.saved[1].context_snapshot == {}


@pytest.mark.asyncio
async def test_contextual_feedback_requires_ownership(monkeypatch) -> None:
    class Repository:
        async def owns_context(self, user_id, context_type, context_id):
            return False

    response = await _request_as_user(
        "POST",
        "/feedback",
        {
            "contextType": "matching",
            "contextId": "match-other-user",
            "idempotencyKey": "123e4567-e89b-12d3-a456-426614174000",
            "rating": "helpful",
        },
        {"sub": "user-1", "roles": ["CANDIDATE"]},
        monkeypatch,
        Repository(),
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_matching_prompt_endpoint_returns_every_seventh_decision(monkeypatch) -> None:
    class Repository:
        async def owns_context(self, user_id, context_type, context_id):
            return user_id == "user-1" and context_type == "matching"

        async def matching_exit_prompt(self, user_id, matching_run_id):
            return matching_run_id == "run-7"

    response = await _request_as_user(
        "POST",
        "/feedback/prompts/matching-exit",
        {"matchingRunId": "run-7"},
        {"sub": "user-1", "roles": ["CANDIDATE"]},
        monkeypatch,
        Repository(),
    )

    assert response.status_code == 200
    assert response.json() == {"shouldPrompt": True}


@pytest.mark.asyncio
async def test_admin_feedback_list_includes_total_for_pagination(monkeypatch) -> None:
    class Repository:
        async def list_for_admin(self, limit, offset):
            assert (limit, offset) == (25, 25)
            return [{"id": "feedback-26"}]

        async def count_for_admin(self):
            return 51

    response = await _request_as_user(
        "GET",
        "/admin/feedback?limit=25&offset=25",
        {},
        {"sub": "admin-1", "roles": ["ADMIN"]},
        monkeypatch,
        Repository(),
    )

    assert response.status_code == 200
    assert response.json() == {
        "items": [{"id": "feedback-26"}],
        "total": 51,
        "limit": 25,
        "offset": 25,
    }
