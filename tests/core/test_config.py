import pytest

from src.core.config import Settings


def test_staging_also_refuses_a_short_or_default_jwt_secret() -> None:
    with pytest.raises(RuntimeError):
        Settings(app_env="staging", jwt_secret="short", _env_file=None).validate_production()
    # The shipped default is 33 characters long: length alone must not pass it.
    # (Passed explicitly: the test process may carry a JWT_SECRET env var.)
    default_secret = Settings.model_fields["jwt_secret"].default
    with pytest.raises(RuntimeError):
        Settings(app_env="production", jwt_secret=default_secret, _env_file=None).validate_production()


def test_development_and_test_may_run_on_the_default_secret() -> None:
    default_secret = Settings.model_fields["jwt_secret"].default
    for env in ("development", "test", "local"):
        Settings(app_env=env, jwt_secret=default_secret, _env_file=None).validate_production()


def test_api_docs_are_off_in_production_only() -> None:
    assert Settings(app_env="production", jwt_secret="x" * 40, _env_file=None).api_docs_enabled is False
    assert Settings(app_env="staging", jwt_secret="x" * 40, _env_file=None).api_docs_enabled is True
    assert Settings(app_env="development", _env_file=None).api_docs_enabled is True


def test_production_requires_strong_jwt_secret() -> None:
    settings = Settings(app_env="production", jwt_secret="short", _env_file=None)
    with pytest.raises(RuntimeError):
        settings.validate_production()


def test_cors_origins_support_comma_separated_env_value() -> None:
    settings = Settings(cors_origins="https://a.test, https://b.test", _env_file=None)
    assert settings.cors_origins == ["https://a.test", "https://b.test"]
