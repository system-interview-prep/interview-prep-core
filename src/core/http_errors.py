"""What an exception may say to the client.

Routers map domain errors to HTTP with ``detail=str(exc)`` because the
messages are written for the user ("Phiên đã kết thúc", "IN_PROGRESS:...").
That is fine for exceptions the application raises itself. It is not fine for
``pydantic.ValidationError`` (a ``ValueError`` subclass: it prints model
names, field paths and the offending input, i.e. CV text) or for database and
provider errors (SQL fragments, hostnames). ``safe_detail`` keeps the first
kind and replaces the second with a fixed code; the full exception still goes
to the server log and the trace.
"""

from __future__ import annotations

import logging

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)

#: Exceptions whose text must never reach a client.
_OPAQUE_TYPES: tuple[type[BaseException], ...] = (ValidationError, SQLAlchemyError)

#: Messages longer than this are not user-facing messages.
_MAX_DETAIL_CHARS = 300


def safe_detail(exc: BaseException, fallback: str = "invalid_request") -> str:
    """``str(exc)`` when it is the application's own message, else ``fallback``."""
    if isinstance(exc, _OPAQUE_TYPES) or isinstance(exc.__cause__, _OPAQUE_TYPES):
        logger.info("http error detail hidden (%s): %s", type(exc).__name__, exc)
        return fallback
    message = str(exc).strip()
    if not message or len(message) > _MAX_DETAIL_CHARS or "\n" in message:
        logger.info("http error detail hidden (%s): %.120s", type(exc).__name__, message)
        return fallback
    return message
