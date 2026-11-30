"""The interview expert owns the taxonomy; an admin account only reads it."""


def _guards_by_path() -> dict[tuple[str, str], list[str]]:
    from src.modules.taxonomy.router import router

    return {
        (method, route.path): [dep.call.__qualname__ for dep in route.dependant.dependencies]
        for route in router.routes
        for method in route.methods
    }


def test_every_taxonomy_mutation_is_expert_only() -> None:
    guards = _guards_by_path()
    expert_only = [
        ("GET", "/admin/taxonomy/template"),
        ("POST", "/admin/taxonomy/versions/{version}/clone"),
        ("GET", "/admin/taxonomy/versions/{version}/export"),
        ("POST", "/admin/taxonomy/versions/{version}/import"),
        ("PUT", "/admin/taxonomy/versions"),
        ("DELETE", "/admin/taxonomy/versions/{version}"),
        ("POST", "/admin/taxonomy/versions/{version}/activate"),
        ("PUT", "/admin/taxonomy/versions/{version}/concepts/{concept_id}"),
        ("DELETE", "/admin/taxonomy/versions/{version}/concepts/{concept_id}"),
        ("PUT", "/admin/taxonomy/versions/{version}/relations"),
    ]
    for key in expert_only:
        assert any(name.startswith("require_expert") for name in guards[key]), key
        assert not any(name.startswith("require_admin") for name in guards[key]), key


def test_reads_admit_admin_and_expert() -> None:
    guards = _guards_by_path()
    for key in [("GET", "/admin/taxonomy/active"), ("GET", "/admin/taxonomy/versions")]:
        assert any(name.startswith("require_roles") for name in guards[key]), key


def test_sign_off_endpoint_is_gone() -> None:
    assert ("POST", "/admin/taxonomy/versions/{version}/sign-off") not in _guards_by_path()
