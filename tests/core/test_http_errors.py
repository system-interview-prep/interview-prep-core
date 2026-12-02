from pydantic import BaseModel
from sqlalchemy.exc import DBAPIError

from src.core.http_errors import safe_detail


class _Model(BaseModel):
    email: str
    years: int


def _validation_error():
    try:
        _Model.model_validate({"email": "a@b.c", "years": "mười"})
    except ValueError as exc:  # pydantic.ValidationError is a ValueError
        return exc
    raise AssertionError("expected a validation error")


def test_application_messages_pass_through():
    assert safe_detail(ValueError("Phiên đã kết thúc.")) == "Phiên đã kết thúc."
    assert safe_detail(RuntimeError("IN_PROGRESS:msg-1")) == "IN_PROGRESS:msg-1"


def test_pydantic_errors_are_replaced_by_the_fallback():
    exc = _validation_error()
    detail = safe_detail(exc, "invalid_cv_analysis")
    assert detail == "invalid_cv_analysis"
    assert "years" not in detail and "mười" not in detail


def test_wrapped_pydantic_errors_are_replaced_too():
    wrapped = ValueError("Dữ liệu phân tích CV không hợp lệ")
    wrapped.__cause__ = _validation_error()
    assert safe_detail(wrapped) == "invalid_request"


def test_database_errors_are_replaced():
    exc = DBAPIError("SELECT secret FROM users", {}, Exception("connection refused host=db"))
    assert safe_detail(exc) == "invalid_request"


def test_long_or_multiline_messages_are_not_user_facing():
    assert safe_detail(ValueError("x" * 301)) == "invalid_request"
    assert safe_detail(ValueError("line 1\nTraceback")) == "invalid_request"
    assert safe_detail(ValueError("")) == "invalid_request"
