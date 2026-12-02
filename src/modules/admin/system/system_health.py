"""Admin "Trạng thái hệ thống": is each piece the product depends on up right now?

Each check runs with a short timeout and reports ``ok`` | ``warn`` | ``down`` |
``off`` (not configured) with one line of detail, so a slow or missing
dependency never blocks the page:

* database: ``SELECT 1`` round trip, and the applied migration against the
  newest one in ``migrations/versions``;
* RabbitMQ: a passive declare of each configured and Celery-routed work queue
  on a throwaway channel gives the messages waiting and the consumers listening.
  No consumer on a queue means no worker is taking that kind of job;
* LiveKit: the rooms open now and how many have people in them;
* voice agent: the newest interview event written by the voice room, since
  the agent registers with LiveKit and has no endpoint of its own;
* Langfuse: whether the project answers.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.infrastructure.langfuse import health as lf_health
from src.core.config import get_settings
from src.modules.admin.system.repository import database_snapshot, latest_voice_event

CHECK_TIMEOUT = 4.0
logger = logging.getLogger(__name__)
SLOW_DB_MS = 500
QUEUE_BACKLOG_WARN = 20
# An open room with people in it gets voice events every few seconds while the agent talks.
AGENT_IDLE_SECONDS = 300
# src/modules/admin/system/system_health.py -> repo root is five levels up:
# system (1) admin (2) modules (3) src (4) repo root (5).
MIGRATIONS_DIR = Path(__file__).resolve().parents[4] / "migrations" / "versions"
_REVISION_RE = re.compile(r'^revision(?:\s*:\s*str)?\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)
_DOWN_RE = re.compile(r'^down_revision(?:\s*:[^=]+)?\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)


def check(key: str, status: str, detail: str | None = None, **data: Any) -> dict[str, Any]:
    return {"key": key, "status": status, "detail": detail, "data": data}


def migration_head(directory: Path = MIGRATIONS_DIR) -> str | None:
    """The newest revision: the one no other migration builds on. None when the folder is absent."""
    if not directory.is_dir():
        return None
    revisions: set[str] = set()
    parents: set[str] = set()
    for path in directory.glob("*.py"):
        source = path.read_text(encoding="utf-8", errors="ignore")
        found = _REVISION_RE.search(source)
        if found:
            revisions.add(found.group(1))
        down = _DOWN_RE.search(source)
        if down:
            parents.add(down.group(1))
    heads = sorted(revisions - parents)
    return heads[-1] if heads else None


async def database_check(db: AsyncSession) -> dict[str, Any]:
    latency, applied = await database_snapshot(db)
    head = migration_head()
    behind = bool(head and applied and applied != head)
    status = "warn" if behind or latency > SLOW_DB_MS else "ok"
    detail = "migration_behind" if behind else ("slow" if latency > SLOW_DB_MS else None)
    return check("database", status, detail, latencyMs=latency, applied=applied, head=head)


def _queues() -> list[tuple[str, str]]:
    s = get_settings()
    # Seed the shared broker queues, including queues with a dedicated business
    # label. De-duplicate by actual broker name so aliases never make duplicate rows.
    queues: dict[str, str] = {}

    def add(key: str, value: Any) -> None:
        name = getattr(value, "name", value)
        if isinstance(name, str) and name.strip():
            queues.setdefault(name.strip(), key)

    queue_labels = {
        "rabbitmq_cv_queue": "cv",
        "rabbitmq_jd_queue": "jd",
        "rabbitmq_matching_queue": "matching",
        "rabbitmq_interview_evaluation_queue": "interview_evaluation",
    }
    for field_name in getattr(type(s), "model_fields", {}):
        if field_name.startswith("rabbitmq_") and field_name.endswith("_queue"):
            key = queue_labels.get(field_name, field_name.removeprefix("rabbitmq_").removesuffix("_queue"))
            add(key, getattr(s, field_name, None))

    # Celery is the source of truth for worker queues. Reading its resolved
    # routes, declared queues and default queue means new task queues are
    # monitored without adding another entry to this health check.
    try:
        from src.workers.celery_app import celery_app

        add("celery_default", celery_app.conf.task_default_queue or "celery")
        for queue in celery_app.conf.task_queues or ():
            add(getattr(queue, "name", "celery_queue"), queue)

        routes = celery_app.conf.task_routes or {}
        route_values = routes.values() if isinstance(routes, dict) else routes
        for route in route_values:
            if isinstance(route, dict) and route.get("queue"):
                value = route["queue"]
                add(getattr(value, "name", value), value)
            elif isinstance(route, str):
                add(route, route)
    except Exception:  # noqa: BLE001 - retain configured queues if Celery cannot load
        logger.warning("Could not inspect Celery queue routes for health checks", exc_info=True)

    return [(key, name) for name, key in queues.items()]


def queue_status(queues: list[dict[str, Any]]) -> tuple[str, str | None]:
    """``down`` when a queue has no consumer (no worker), ``warn`` on a backlog or a missing queue."""
    if any(q.get("consumers") == 0 for q in queues):
        return "down", "no_worker"
    if any(q.get("missing") for q in queues):
        return "warn", "queue_missing"
    if any((q.get("messages") or 0) >= QUEUE_BACKLOG_WARN for q in queues):
        return "warn", "backlog"
    return "ok", None


async def rabbitmq_check() -> dict[str, Any]:
    import aio_pika

    settings = get_settings()
    from src.infrastructure.rabbitmq import rabbitmq

    owned_connection = None
    if settings.celery_broker_url == settings.rabbitmq_url:
        connection = rabbitmq.connection
    else:
        # The RabbitMQ publisher and Celery may be configured against different
        # brokers; inspect Celery's broker because that's where task queues live.
        owned_connection = await aio_pika.connect_robust(settings.celery_broker_url, timeout=CHECK_TIMEOUT)
        connection = owned_connection
    if connection is None or connection.is_closed:
        if owned_connection and not owned_connection.is_closed:
            await owned_connection.close()
        return check("rabbitmq", "down", "not_connected", queues=[])
    queues: list[dict[str, Any]] = []
    try:
        for key, name in _queues():
            # A passive declare of a missing queue closes its channel: one channel per queue.
            channel = await connection.channel()
            try:
                queue = await channel.declare_queue(name, passive=True)
                result = queue.declaration_result
                queues.append(
                    {
                        "key": key,
                        "name": name,
                        "messages": int(result.message_count or 0),
                        "consumers": int(result.consumer_count or 0),
                    }
                )
            except Exception:  # noqa: BLE001 - queue not declared yet (no worker ever started)
                queues.append({"key": key, "name": name, "messages": None, "consumers": None, "missing": True})
            finally:
                if not channel.is_closed:
                    await channel.close()
    finally:
        if owned_connection and not owned_connection.is_closed:
            await owned_connection.close()
    status, detail = queue_status(queues)
    return check("rabbitmq", status, detail, queues=queues)


async def livekit_check() -> dict[str, Any]:
    s = get_settings()
    if not (s.livekit_url and s.livekit_api_key and s.livekit_api_secret):
        return check("livekit", "off", "not_configured")
    from livekit import api

    client = api.LiveKitAPI(s.livekit_url, s.livekit_api_key, s.livekit_api_secret)
    try:
        response = await client.room.list_rooms(api.ListRoomsRequest())
        rooms = list(getattr(response, "rooms", []) or [])
    finally:
        await client.aclose()
    active = sum(1 for room in rooms if int(getattr(room, "num_participants", 0) or 0) > 0)
    return check("livekit", "ok", None, rooms=len(rooms), activeRooms=active)


async def voice_agent_check(db: AsyncSession) -> dict[str, Any]:
    # Events the agent writes every turn; an IN list uses the (event, created_at) index.
    last = await latest_voice_event(db)
    if last is None:
        return check("voiceAgent", "warn", "never_seen", lastEventAt=None)
    if last.tzinfo is None:
        last = last.replace(tzinfo=UTC)
    return check("voiceAgent", "ok", None, lastEventAt=last.isoformat())


def agent_status(
    voice: dict[str, Any], livekit: dict[str, Any], now: datetime | None = None
) -> dict[str, Any]:
    """Rooms with people in them but no voice event for a while: the agent is likely not running."""
    active = (livekit.get("data") or {}).get("activeRooms") or 0
    last = (voice.get("data") or {}).get("lastEventAt")
    if not active or voice["status"] == "down":
        return voice
    idle = True
    if last:
        moment = datetime.fromisoformat(last)
        idle = ((now or datetime.now(UTC)) - moment).total_seconds() > AGENT_IDLE_SECONDS
    if idle:
        return {**voice, "status": "warn", "detail": "rooms_without_agent"}
    return voice


async def langfuse_check() -> dict[str, Any]:
    """Langfuse reachability; the probe itself lives in the langfuse package."""
    return await lf_health.langfuse_check(check)


async def guarded(key: str, probe: Callable[[], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
    """Run one check; a timeout or an exception becomes a ``down`` result instead of an error page."""
    started = time.monotonic()
    try:
        result = await asyncio.wait_for(probe(), timeout=CHECK_TIMEOUT)
    except TimeoutError:
        result = check(key, "down", "timeout")
    except ImportError:
        result = check(key, "off", "not_installed")
    except Exception as exc:  # noqa: BLE001
        result = check(key, "down", "error", error=f"{type(exc).__name__}: {exc}"[:200])
    result["checkedMs"] = round((time.monotonic() - started) * 1000)
    return result


async def health_view(db: AsyncSession) -> dict[str, Any]:
    # The two database checks share one session, so they run one after the other.
    database = await guarded("database", lambda: database_check(db))
    voice = await guarded("voiceAgent", lambda: voice_agent_check(db))
    others = await asyncio.gather(
        guarded("rabbitmq", rabbitmq_check),
        guarded("livekit", livekit_check),
        guarded("langfuse", langfuse_check),
    )
    rabbit, livekit, langfuse = others
    voice = agent_status(voice, livekit)
    checks = [database, rabbit, livekit, voice, langfuse]
    order = {"down": 0, "warn": 1, "ok": 2, "off": 3}
    worst = min((c["status"] for c in checks if c["status"] != "off"), key=order.__getitem__, default="ok")
    return {"overall": worst, "checks": checks, "checkedAt": datetime.now(UTC).isoformat()}
