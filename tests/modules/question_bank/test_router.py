def test_question_bank_authoring_requires_authentication(client) -> None:
    response = client.post("/admin/question-bank/questions/drafts", json={})

    assert response.status_code == 401


def test_question_bank_admin_read_models_require_authentication(client) -> None:
    assert client.get("/admin/question-bank/questions").status_code == 401
    assert client.get("/admin/question-bank/rubrics").status_code == 401


def test_question_import_template_requires_authentication(client) -> None:
    assert client.get("/admin/question-bank/imports/template").status_code == 401


def _guards_by_path() -> dict[tuple[str, str], list[str]]:
    from src.modules.question_bank.router import router

    return {
        (method, route.path): [dep.call.__qualname__ for dep in route.dependant.dependencies]
        for route in router.routes
        for method in route.methods
    }


def test_content_mutations_are_expert_only_and_reads_admit_the_admin() -> None:
    """Expert-ownership plan: an admin account reads the bank but cannot change its content."""
    guards = _guards_by_path()
    expert_only = [
        ("POST", "/admin/question-bank/questions/drafts"),
        ("POST", "/admin/question-bank/questions/retire"),
        ("POST", "/admin/question-bank/questions/restore"),
        ("POST", "/admin/question-bank/imports"),
        ("POST", "/admin/question-bank/imports/{import_id}/commit"),
        ("GET", "/admin/question-bank/imports/{import_id}/rows/{row_id}"),
        ("PATCH", "/admin/question-bank/imports/{import_id}/rows/{row_id}"),
        ("DELETE", "/admin/question-bank/imports/{import_id}/rows/{row_id}"),
        ("PATCH", "/admin/question-bank/question-versions/{version_id}"),
        ("PUT", "/admin/question-bank/question-versions/{version_id}/rubric"),
        ("POST", "/admin/question-bank/question-versions/{version_id}/submit"),
        ("POST", "/admin/question-bank/question-versions/{version_id}/publish"),
        ("POST", "/admin/question-bank/question-versions/{version_id}/reviews"),
        ("POST", "/admin/question-bank/question-versions/{version_id}/approve"),
        ("POST", "/admin/question-bank/question-versions/{version_id}/verify"),
        ("POST", "/admin/question-bank/question-versions/{version_id}/revise"),
        ("POST", "/admin/question-bank/suggestions/{suggestion_id}/decision"),
        ("POST", "/admin/question-bank/coverage/prepare"),
    ]
    for key in expert_only:
        assert any(name.startswith("require_expert") for name in guards[key]), key
    reads = [
        ("GET", "/admin/question-bank/questions"),
        ("GET", "/admin/question-bank/questions/{question_id}"),
        ("GET", "/admin/question-bank/coverage"),
        ("GET", "/admin/question-bank/suggestions"),
        ("POST", "/admin/question-bank/insights/run"),
        ("GET", "/admin/question-bank/embeddings/status"),
    ]
    for key in reads:
        assert any(name.startswith("require_roles") for name in guards[key]), key
    # Admin writes: the emergency switch (needs a reason) and the embedding reindex; both audited.
    assert any(name.startswith("require_admin") for name in guards[("POST", "/admin/question-bank/embeddings/reindex")])
    assert any(name == "require_admin" for name in guards[("POST", "/admin/question-bank/questions/emergency-disable")])


def test_emergency_disable_needs_a_reason(client) -> None:
    from src.modules.question_bank.router import EmergencyDisableRequest
    from pydantic import ValidationError
    import pytest

    with pytest.raises(ValidationError):
        EmergencyDisableRequest.model_validate({"questionIds": ["6f1c1b7e-8a7b-4b54-9a52-1c0e7b0d2a11"], "reason": ""})
    assert client.post("/admin/question-bank/questions/emergency-disable", json={}).status_code == 401


def test_active_bank_is_not_readable_by_candidates() -> None:
    """H10: the active bank exposes questions and scoring objectives."""
    from src.modules.question_bank.router import router

    route = next(r for r in router.routes if r.path.endswith("/active"))
    guards = [dep.call.__qualname__ for dep in route.dependant.dependencies]
    assert any(name.startswith("require_roles") for name in guards)
