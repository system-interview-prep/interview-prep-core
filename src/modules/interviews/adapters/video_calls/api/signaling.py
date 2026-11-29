"""WebRTC signaling for the legacy video-call room (socket.io default namespace).

A socket may only join, and relay offers/answers/ICE candidates into, a room
that belongs to an ACTIVE ``video_calls`` row of the connected user -- the
same ownership the REST side (``router.py``) enforces. Before 29/11 any
authenticated socket could enter any ``roomId`` it named and read the other
party's SDP and candidates.
"""

from typing import Any

import jwt
from sqlalchemy import text

from src.core.config import get_settings
from src.infrastructure.socketio import sio


def _room(data: Any) -> str:
    if not isinstance(data, dict):
        raise ValueError("Payload must be an object")
    room = str(data.get("roomId") or "").strip()
    if not room or len(room) > 128:
        raise ValueError("roomId is required")
    return room


async def _active_user(user_id: str) -> bool:
    """The JWT alone is not enough: a deactivated account must not connect."""
    from src.infrastructure.database import SessionFactory

    async with SessionFactory() as db:
        row = (await db.execute(text("SELECT is_active FROM users WHERE id = :uid"), {"uid": user_id})).scalar_one_or_none()
    return bool(row)


async def _owns_active_room(user_id: str, room: str) -> bool:
    """True when ``room`` is the roomId of one of the user's ACTIVE video calls."""
    from src.infrastructure.database import SessionFactory

    async with SessionFactory() as db:
        row = (
            await db.execute(
                text(
                    "SELECT 1 FROM video_calls WHERE user_id = :uid AND status = 'ACTIVE' "
                    "AND metadata->>'roomId' = :room LIMIT 1"
                ),
                {"uid": user_id, "room": room},
            )
        ).scalar_one_or_none()
    return row is not None


@sio.event
async def connect(sid: str, environ: dict, auth: dict | None) -> bool:
    del environ
    settings = get_settings()
    if not settings.legacy_interview_api_enabled:
        return False
    token = str((auth or {}).get("token") or "").removeprefix("Bearer ").strip()
    try:
        claims = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        user_id = str(claims["sub"])
    except (jwt.InvalidTokenError, KeyError):
        return False
    try:
        if not await _active_user(user_id):
            return False
    except Exception:  # noqa: BLE001 - a database hiccup refuses the socket; the client retries
        return False
    await sio.save_session(sid, {"user_id": user_id})
    return True


async def _user_id(sid: str) -> str:
    session = await sio.get_session(sid)
    return str((session or {}).get("user_id") or "")


@sio.on("join-room")
async def join_room(sid: str, data: dict) -> dict:
    room = _room(data)
    user_id = await _user_id(sid)
    if not user_id or not await _owns_active_room(user_id, room):
        return {"roomId": room, "joined": False, "error": "room_not_owned"}
    await sio.enter_room(sid, room)
    return {"roomId": room, "joined": True}


async def _relay(event: str, sid: str, data: dict) -> None:
    room = _room(data)
    # Only a socket that joined (and so was checked) may speak into the room.
    if room not in sio.rooms(sid):
        return
    await sio.emit(event, data, room=room, skip_sid=sid)


@sio.on("offer")
async def offer(sid: str, data: dict) -> None:
    await _relay("offer", sid, data)


@sio.on("answer")
async def answer(sid: str, data: dict) -> None:
    await _relay("answer", sid, data)


@sio.on("ice-candidate")
async def ice_candidate(sid: str, data: dict) -> None:
    await _relay("ice-candidate", sid, data)


@sio.on("leave-room")
async def leave_room(sid: str, data: dict) -> None:
    await sio.leave_room(sid, _room(data))
