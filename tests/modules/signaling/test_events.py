import jwt
import pytest

from src.core.config import get_settings
from src.modules.interviews.adapters.video_calls.api import signaling
from src.modules.interviews.adapters.video_calls.api.signaling import _room


def test_room_validation() -> None:
    assert _room({"roomId": " room-1 "}) == "room-1"
    with pytest.raises(ValueError):
        _room({})


class _FakeSio:
    """Enough of socketio.AsyncServer for the handlers: sessions, rooms, emits."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict] = {}
        self.joined: dict[str, set[str]] = {}
        self.emitted: list[tuple[str, dict, str]] = []

    async def save_session(self, sid, data):
        self.sessions[sid] = data

    async def get_session(self, sid):
        return self.sessions.get(sid, {})

    async def enter_room(self, sid, room):
        self.joined.setdefault(sid, set()).add(room)

    async def leave_room(self, sid, room):
        self.joined.get(sid, set()).discard(room)

    def rooms(self, sid):
        return [sid, *self.joined.get(sid, set())]

    async def emit(self, event, data, room=None, skip_sid=None):
        self.emitted.append((event, data, room))


@pytest.fixture
def fake_sio(monkeypatch: pytest.MonkeyPatch) -> _FakeSio:
    fake = _FakeSio()
    monkeypatch.setattr(signaling, "sio", fake)
    monkeypatch.setattr(
        signaling, "get_settings", lambda: get_settings().model_copy(update={"legacy_interview_api_enabled": True})
    )
    return fake


def _token(sub: str) -> str:
    settings = get_settings()
    return jwt.encode({"sub": sub, "email": f"{sub}@x.io"}, settings.jwt_secret, algorithm=settings.jwt_algorithm)


async def test_connect_refuses_a_deactivated_user(fake_sio: _FakeSio, monkeypatch: pytest.MonkeyPatch) -> None:
    async def inactive(_uid):
        return False

    monkeypatch.setattr(signaling, "_active_user", inactive)
    assert await signaling.connect("s1", {}, {"token": _token("user-a")}) is False
    assert "s1" not in fake_sio.sessions


async def test_connect_accepts_an_active_user(fake_sio: _FakeSio, monkeypatch: pytest.MonkeyPatch) -> None:
    async def active(_uid):
        return True

    monkeypatch.setattr(signaling, "_active_user", active)
    assert await signaling.connect("s1", {}, {"token": "Bearer " + _token("user-a")}) is True
    assert fake_sio.sessions["s1"] == {"user_id": "user-a"}


async def test_connect_refuses_when_legacy_api_is_off(fake_sio: _FakeSio, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        signaling, "get_settings", lambda: get_settings().model_copy(update={"legacy_interview_api_enabled": False})
    )
    assert await signaling.connect("s1", {}, {"token": _token("user-a")}) is False


async def test_join_room_requires_an_owned_active_call(fake_sio: _FakeSio, monkeypatch: pytest.MonkeyPatch) -> None:
    owners = {("user-a", "room-1")}

    async def owns(uid, room):
        return (uid, room) in owners

    monkeypatch.setattr(signaling, "_owns_active_room", owns)
    fake_sio.sessions["a"] = {"user_id": "user-a"}
    fake_sio.sessions["b"] = {"user_id": "user-b"}

    assert await signaling.join_room("a", {"roomId": "room-1"}) == {"roomId": "room-1", "joined": True}
    assert "room-1" in fake_sio.joined["a"]

    refused = await signaling.join_room("b", {"roomId": "room-1"})
    assert refused["joined"] is False and refused["error"] == "room_not_owned"
    assert "room-1" not in fake_sio.joined.get("b", set())


async def test_relay_only_from_a_joined_socket(fake_sio: _FakeSio) -> None:
    fake_sio.joined["a"] = {"room-1"}
    await signaling.offer("a", {"roomId": "room-1", "sdp": "..."})
    assert fake_sio.emitted == [("offer", {"roomId": "room-1", "sdp": "..."}, "room-1")]

    # Never joined (so never checked): the offer is dropped, not relayed.
    await signaling.offer("b", {"roomId": "room-1", "sdp": "injected"})
    assert len(fake_sio.emitted) == 1


async def test_join_room_without_a_session_is_refused(fake_sio: _FakeSio, monkeypatch: pytest.MonkeyPatch) -> None:
    async def owns(_uid, _room):
        raise AssertionError("ownership must not be checked for an anonymous socket")

    monkeypatch.setattr(signaling, "_owns_active_room", owns)
    assert (await signaling.join_room("ghost", {"roomId": "room-1"}))["joined"] is False
