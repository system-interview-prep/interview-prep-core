"""The aggregate question-quality report is readable by the interview expert."""


def _guards(path: str) -> list[str]:
    from src.modules.admin.sessions.controller import router

    for route in router.routes:
        if route.path == path and "GET" in route.methods:
            return [dep.call.__qualname__ for dep in route.dependant.dependencies]
    raise AssertionError(path)


def test_quality_report_admits_the_expert() -> None:
    guards = _guards("/question-quality")
    assert any(name.startswith("require_roles") for name in guards)
    assert not any(name.startswith("require_admin") for name in guards)
