from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _no_live_question_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings read `.env`, which may hold a real OPENAI_API_KEY: never let the
    selector's question generator reach the provider from a test. Tests that
    exercise generation monkeypatch `generate_question_payloads` themselves."""
    from src.modules.interviews.question_bank import generation as question_generation

    async def _no_payloads(**_: object) -> list[dict]:
        return []

    monkeypatch.setattr(question_generation, "generate_question_payloads", _no_payloads)

    # The quality gate's judge is a second LLM call: approve everything by
    # default; tests of the gate patch `judge_question_payloads` themselves.
    async def _approve_all(*, questions: list[dict], difficulty: str = "", **_: object) -> list[dict]:
        checks = ("on_skill", "verbal", "sound", "concise")
        return [
            {"index": index, **dict.fromkeys(checks, True), "level": difficulty}
            for index in range(len(questions))
        ]

    monkeypatch.setattr(question_generation, "judge_question_payloads", _approve_all)

    # Same for matching's LLM evidence search: with a real key it made
    # test_targeted_reparse pass or fail depending on the model's answer.
    from src.modules.matching.application import targeted_reparse

    monkeypatch.setattr(targeted_reparse, "_default_evidence_searcher", lambda: None)

    # Same for the matching judges (src/modules/matching/judge), which are on
    # by default: a test that reached the facade or the adapter would read
    # every requirement with the real model. Tests of the judges pass a
    # Settings of their own and a scripted client.
    from src.core.config import get_settings
    from src.modules.matching.judge import gate_judge

    monkeypatch.setattr(get_settings(), "matching_judge_enabled", False)
    gate_judge.reset_gate_memo()
    # And the CV text repair (src/modules/user_cvs/parsing/domain/text_repair),
    # also on by default and also a model call per parsed document.
    monkeypatch.setattr(get_settings(), "cv_text_repair_enabled", False)
    # Cached model answers go to files in a temporary directory, never to the
    # llm_call_cache table of whatever database the developer is pointed at.
    monkeypatch.setattr(get_settings(), "llm_cache_backend", "file")
    # Unit tests never touch the shared text_embeddings cache; the store tests build one directly.
    monkeypatch.setattr(get_settings(), "embedding_db_cache_enabled", False)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """``live_llm`` tests run only when LIVE_LLM_TESTS=1: they call the provider."""
    import os

    if os.getenv("LIVE_LLM_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="live_llm: set LIVE_LLM_TESTS=1 to call the provider")
    for item in items:
        if item.get_closest_marker("live_llm") is not None:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _interview_agent_mode_from_code_not_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test must not inherit the developer's ``INTERVIEW_AGENT_MODE``.

    ``adapters/voice/runtime/livekit_agent.py`` calls ``load_dotenv`` at import
    time, so as soon as any test imports the LiveKit worker the project ``.env``
    lands in ``os.environ`` for the rest of the session. With
    ``INTERVIEW_AGENT_MODE=live`` there, ``agent_mode()`` stopped returning the
    ``rule`` default and ``test_t2_1_5_the_record_has_every_field_and_a_reason``
    failed only in a full run. Tests that exercise a mode set it themselves.
    """
    monkeypatch.delenv("INTERVIEW_AGENT_MODE", raising=False)


@pytest.fixture(autouse=True)
def _no_live_interview_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The interview facade (``src.modules.ai.facade``) must never reach the
    provider from a test either. On 2026-11-24 ``test_closing_reverse_qna_flow``
    flipped between runs because its farewell came from the real model through
    the key in ``.env`` (INTERVIEW_AGENT_TEST_PLAN_V1 §7). Tests that need a
    model pass ``llm_client``/``ai_generator`` or patch ``generate_text``.
    Set ``LIVE_LLM_TESTS=1`` to run against the provider on purpose."""
    import os

    if os.getenv("LIVE_LLM_TESTS") == "1":
        return
    from src.modules.ai import facade

    def _blocked():  # noqa: ANN202 - replaces the cached client factory
        raise RuntimeError("live model call blocked in tests (set LIVE_LLM_TESTS=1 to allow)")

    monkeypatch.setattr(facade, "_client", _blocked)
    monkeypatch.setattr(facade, "_async_client", _blocked)

    # The candidate-memory extractor (langmem) calls the provider through
    # LangChain, not the facade: block its chat model the same way. Tests pass
    # a scripted ``model=``.
    from src.modules.interviews.memory import candidate_memory

    monkeypatch.setattr(candidate_memory, "_chat_model", _blocked)


@pytest.fixture(autouse=True)
def _no_real_broker_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test must never send a Celery task to the developer's RabbitMQ.

    On 28/11 the session reaper's tests, run with a mocked database, queued
    grading for the doubles' ids ("abandoned-1"); the dev broker is reachable
    from the host, so the real ``worker-interview`` received them and crashed
    on the job table's foreign key. The dispatchers are replaced with
    recorders; tests of the dispatch itself patch these names again.
    """
    from src.modules.interviews.jobs import evaluation_job
    from src.workers.celery_app import celery_app

    monkeypatch.setattr(evaluation_job, "enqueue_evaluation", lambda session_id: True)
    # The memory dispatcher is tested through send_task itself: block the
    # broker one level down, where a test's own patch still takes precedence.
    monkeypatch.setattr(
        celery_app, "send_task", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("broker blocked in tests"))
    )


@pytest.fixture(autouse=True)
def _no_provider_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run every test as CI does: without an OpenAI key.

    With the developer's real key from `.env`, a code path that no test had
    stubbed called the provider for real: 36 tests did so on 24/11, paying for
    each run and passing or failing on the model's answer. Without a key the
    same path fails at once with "OPENAI_API_KEY is not configured", which
    names the call the test has to script. A test that needs a key sets one
    itself or passes its own Settings.
    """
    from src.core.config import get_settings
    from src.modules.ai import facade

    # Hold the real function: a test may replace facade._client with a stub.
    # _no_live_interview_model runs first and does exactly that, so the stub has
    # no cache to clear; clearing it unconditionally raised AttributeError at
    # the setup of every test in the suite.
    cached_client = facade._client
    clear_cache = getattr(cached_client, "cache_clear", lambda: None)
    monkeypatch.setattr(get_settings(), "openai_api_key", None)
    clear_cache()
    yield
    clear_cache()


@pytest.fixture(autouse=True)
def _trace_logs_in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Keep test traces out of the developer's trace-logs/.

    With TRACE_LOGS_ENABLED=true in `.env`, every test that ran an interview
    turn appended to trace-logs/naturalness/trace.jsonl: on 24/10, 320 of its
    340 lines came from tests (sessions "sess-123"…), which skewed the
    naturalness numbers read from real sessions.
    """
    from src.core.config import get_settings

    monkeypatch.setattr(get_settings(), "trace_logs_dir", str(tmp_path_factory.mktemp("trace-logs")))


@pytest.fixture(autouse=True)
def _evidence_search_cache_in_tmp(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Keep the fake searchers' answers out of models_cache/.

    The cache is keyed by content and shared with real runs, so a test that
    answered for a made-up CV left an entry a measured run could read back as
    if a model had produced it. It also made the suite depend on its own
    history: `test_targeted_reparse` passed on a cold cache and failed on the
    second run, because the entry it had just written answered for it and the
    fake searcher was never called.
    """
    from src.modules.matching.application import targeted_reparse

    monkeypatch.setattr(
        targeted_reparse,
        "_SEARCH_CACHE_DIR",
        tmp_path_factory.mktemp("evidence-search-cache"),
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    from src.main import create_app

    # Do not enter TestClient as a context manager: API contract tests do not need
    # RabbitMQ lifespan. Broker behavior is mocked at the router boundary.
    client = TestClient(create_app())
    try:
        yield client
    finally:
        client.close()
