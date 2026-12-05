"""Failure classification, backoff and locking shared by the background jobs.

Extracted unchanged from ``memory/extraction_job.py`` so the evaluation job
(``agents/evaluator/evaluation_job.py``) retries the same way: a request the
provider refuses (401/403/400/404) is permanent, an outage is transient, an
unknown error is treated as transient until the attempt cap.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

__all__ = [
    "BACKOFF_BASE_SECONDS",
    "BACKOFF_MAX_SECONDS",
    "PermanentJobError",
    "TransientJobError",
    "classify",
    "retry_delay_seconds",
    "try_advisory_lock",
]

#: Exponential backoff for transient failures: 30 s, 60 s, 120 s ... capped.
BACKOFF_BASE_SECONDS = 30
BACKOFF_MAX_SECONDS = 600


class TransientJobError(RuntimeError):
    """Retry later: the store, the database or the provider was unavailable."""


class PermanentJobError(RuntimeError):
    """Do not retry: nothing will change (missing dependency, attempts exhausted)."""


#: Provider errors that a retry cannot fix: the request itself is refused.
#: Seen on the real broker: a 401 was retried as if the provider were down.
PERMANENT_MARKERS = (
    "AuthenticationError",
    "PermissionDeniedError",
    "BadRequestError",
    "NotFoundError",
    "UnprocessableEntityError",
)
TRANSIENT_MARKERS = (
    "OperationalError",
    "InterfaceError",
    "DisconnectionError",
    "ConnectionError",
    "ConnectionRefused",
    "ConnectionReset",
    "BrokenPipe",
    "Timeout",
    "RateLimit",
    "APIConnection",
    "APIStatusError",
    "ServiceUnavailable",
    "InternalServerError",
    "TemporaryFailure",
)


def classify(exc: BaseException) -> str:
    """``"transient"`` or ``"permanent"`` for one failure.

    A missing dependency (``ImportError``) is permanent: no retry installs it.
    A request the provider refuses (401/403/400/404) is permanent too.
    Connection, timeout and provider-availability errors are transient.
    Anything else is *treated* as transient so a bounded retry gets a chance;
    the caller's attempt cap turns it permanent. An exception may also carry a
    ``permanent`` attribute (``MemoryStoreUnavailable``), which is honoured.
    """
    if isinstance(exc, PermanentJobError):
        return "permanent"
    if isinstance(exc, TransientJobError):
        return "transient"
    flagged = getattr(exc, "permanent", None)
    if isinstance(flagged, bool):
        return "permanent" if flagged else "transient"
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "permanent"
    if isinstance(exc, (ConnectionError, TimeoutError, OSError, asyncio.TimeoutError)):
        return "transient"
    names = {klass.__name__ for klass in type(exc).__mro__}
    if any(marker in name for name in names for marker in PERMANENT_MARKERS):
        return "permanent"
    if any(marker in name for name in names for marker in TRANSIENT_MARKERS):
        return "transient"
    return "transient"


def retry_delay_seconds(attempt: int, *, jitter: Callable[[], float] = random.random) -> int:
    """Bounded exponential backoff with jitter for the ``attempt``-th failure (1-based)."""
    delay = min(BACKOFF_MAX_SECONDS, BACKOFF_BASE_SECONDS * (2 ** max(0, attempt - 1)))
    return int(delay + jitter() * min(delay, 30))


async def try_advisory_lock(db: AsyncSession, key: str) -> bool:
    """A transaction-scoped advisory lock; released at commit/rollback."""
    locked = await db.scalar(text("SELECT pg_try_advisory_xact_lock(hashtext(:key))"), {"key": key})
    return bool(locked)
