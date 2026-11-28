"""Voice experiments and the authenticated LiveKit adapter for Interview Core."""

import asyncio
import contextlib
import json
import os
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from time import perf_counter
from typing import Any

import httpx
import jwt
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings
from src.core.security import bearer_scheme, current_user
from src.core.trace_logging import trace_event
from src.infrastructure.database import get_db
from src.core.pipeline_events import current_purpose_prefix, current_session_id
from src.modules.ai.budget import budget_scope
from src.modules.interviews.admin import interviewer_playbook
from src.modules.interviews.realtime.anticipation.validator import PreviewKey, validate_preview
from src.modules.interviews.session import preview_authority
from src.modules.interviews.realtime.events import VOICE_EVENTS, sanitize_fields
from src.modules.interviews.vision.repository import save_vision_assessment, validate_summary
from src.modules.interviews.api.rate_limit import interview_rate_limiter
from src.modules.interviews.session.chat_runtime import build_session_state_from_db
from src.modules.interviews.session.voice_facade import (
    ChatRuntimeError,
    start_voice_interview,
    submit_voice_answer,
)
from src.modules.interviews.agents.interviewer.engine import InterviewCoreEngine
from src.modules.interviews.agents.interviewer.menu import build_menu
from src.modules.interviews.agents.interviewer.pacing import pacing_block
from src.modules.interviews.agents.interviewer.talker import (
    BackchannelContext, backchannel_by_talker, backchannel_enabled,
)
from src.modules.interviews.agents.interviewer.thinker import decide_by_model, is_violation
from src.modules.interviews.session.chat_runtime import _recent_interviewer_lines as recent_interviewer_lines
from src.modules.interviews.agents.interviewer.tools import unified_enabled
from src.modules.interviews.core.contracts.interview import CandidateTurnInput
from src.modules.interviews.core.conversation.turn_context import build_turn_context
from src.modules.interviews.memory import candidate_memory
from src.modules.interviews.core.contracts.interview import InterviewStage
from src.modules.interviews.core.guardrails.common import canary_scope

router = APIRouter(prefix="/voice-lab", tags=["voice-lab"])
MAX_AUDIO_BYTES = 10 * 1024 * 1024
ALLOWED_AUDIO_TYPES = {"audio/webm", "audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp4"}


class LabSessionRequest(BaseModel):
    sessionId: str = Field(min_length=1)


class LiveKitTokenRequest(LabSessionRequest):
    roomName: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")


class VoiceRuntimeMessage(BaseModel):
    client_message_id: str = Field(alias="clientMessageId", min_length=1, max_length=64)
    content: str = Field(min_length=1, max_length=20000)
    duration_seconds: float = Field(default=0.0, alias="durationSeconds", ge=0, le=3600)
    telemetry: dict[str, Any] = Field(default_factory=dict)
    preview_token: str | None = Field(default=None, alias="previewToken", max_length=12000)

    model_config = {"populate_by_name": True}


class VoiceRuntimeEvent(BaseModel):
    event: str = Field(min_length=1, max_length=64)
    at: datetime | None = None
    fields: dict[str, Any] = Field(default_factory=dict)


class VoiceRuntimeEvents(BaseModel):
    events: list[VoiceRuntimeEvent] = Field(default_factory=list, max_length=50)


class LabSpeechRequest(LabSessionRequest):
    text: str = Field(min_length=1, max_length=4096)


class VoiceRuntimePreview(BaseModel):
    transcript: str = Field(min_length=1, max_length=20000)


class VoiceRuntimeBackchannel(BaseModel):
    transcript: str = Field(default="", max_length=20000)
    phase: str = Field(default="listening", pattern=r"^(listening|processing)$")
    speaking: bool = False
    signals: dict[str, Any] = Field(default_factory=dict)


class CandidateVoicePreview(BaseModel):
    voice: str = Field(min_length=1, max_length=64)


@router.get("/voices")
async def list_candidate_voices(_: dict = Depends(current_user)) -> dict:
    """Return the configured VieNeu voice list without exposing TTS credentials."""
    base_url = os.getenv("VIENEU_TTS_BASE_URL", "http://host.docker.internal:8000").rstrip("/")
    headers = {}
    api_key = os.getenv("VIENEU_TTS_API_KEY", "").strip() or os.getenv("VIENEU_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{base_url}/v1/voices", headers=headers)
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="VieNeu voice service is unavailable") from exc
    return {"success": True, **payload}


@router.post("/voices/preview")
async def preview_candidate_voice(
    payload: CandidateVoicePreview,
    _: dict = Depends(current_user),
) -> Response:
    """Synthesize a short candidate-facing sample with the selected VieNeu voice."""
    base_url = os.getenv("VIENEU_TTS_BASE_URL", "http://host.docker.internal:8000").rstrip("/")
    headers = {}
    api_key = os.getenv("VIENEU_TTS_API_KEY", "").strip() or os.getenv("VIENEU_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request_body = {
        "model": os.getenv("VIENEU_TTS_MODEL", "vieneu-v3-turbo").strip() or "vieneu-v3-turbo",
        "voice": payload.voice,
        "input": "Xin chào! Tôi sẽ đồng hành cùng bạn trong buổi luyện tập phỏng vấn hôm nay.",
        "response_format": "wav",
    }
    timeout = float(os.getenv("VIENEU_TTS_TIMEOUT_SECONDS", "30"))
    try:
        async with httpx.AsyncClient(timeout=min(max(timeout, 5.0), 60.0)) as client:
            voices_response = await client.get(f"{base_url}/v1/voices", headers=headers)
            voices_response.raise_for_status()
            available = voices_response.json().get("data", [])
            if not any(item.get("id") == payload.voice for item in available):
                raise HTTPException(status_code=422, detail="Unknown VieNeu voice")
            response = await client.post(f"{base_url}/v1/audio/speech", json=request_body, headers=headers)
            response.raise_for_status()
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=503, detail="VieNeu could not synthesize this voice sample") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="VieNeu voice service is unavailable") from exc
    return Response(content=response.content, media_type=response.headers.get("content-type", "audio/wav"))


async def _ready(session_id: str, user: dict, db: AsyncSession) -> str:
    settings = get_settings()
    if not settings.voice_lab_enabled:
        raise HTTPException(status_code=404, detail="Voice lab disabled")
    owned = await db.execute(
        text("SELECT 1 FROM interview_sessions WHERE id = :sid AND user_id = :uid"),
        {"sid": session_id, "uid": user["sub"]},
    )
    if owned.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OpenAI API key is not configured")
    return settings.openai_api_key


async def _load_voice_session(db: AsyncSession, session_id: str, user_id: str) -> dict:
    settings = get_settings()
    if not settings.voice_lab_enabled:
        raise HTTPException(status_code=404, detail="Voice lab disabled")
    result = await db.execute(
        text(
            "SELECT s.id, s.user_id, s.resume_id, s.job_id, s.mode, s.status, s.locale, "
            "jd.title AS job_title, "
            "s.duration_minutes, s.metadata, s.started_at, p.status AS plan_status "
            "FROM interview_sessions s LEFT JOIN interview_session_plans p ON p.session_id = s.id "
            "LEFT JOIN job_descriptions jd ON jd.id = s.job_id "
            "WHERE s.id = :sid AND s.user_id = :uid"
        ),
        {"sid": session_id, "uid": user_id},
    )
    row = result.mappings().one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Interview session not found")
    session = dict(row)
    if session["mode"] not in {"voice", "video"}:
        raise HTTPException(status_code=409, detail="Interview session is not configured for LiveKit media")
    if session["plan_status"] != "LOCKED":
        raise HTTPException(status_code=409, detail="Lock the interview plan before starting voice")
    if session["status"] != "OPEN":
        raise HTTPException(status_code=409, detail="Interview session is not open")
    return session


async def _voice_runtime_claims(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict[str, str]:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Voice runtime authorization is required")
    settings = get_settings()
    try:
        claims = jwt.decode(
            credentials.credentials,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            audience="interview-voice",
        )
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=401, detail="Invalid voice runtime authorization") from exc
    if claims.get("scope") != "interview:voice-runtime" or claims.get("tokenType") != "voice-runtime":
        raise HTTPException(status_code=401, detail="Invalid voice runtime authorization")
    if not claims.get("sub") or not claims.get("sid"):
        raise HTTPException(status_code=401, detail="Invalid voice runtime authorization")
    return {"user_id": str(claims["sub"]), "session_id": str(claims["sid"])}


async def _runtime_session(db: AsyncSession, claims: dict[str, str]) -> dict:
    return await _load_voice_session(db, claims["session_id"], claims["user_id"])


async def _post(url: str, api_key: str, **kwargs) -> httpx.Response:
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            result = await client.post(
                f"https://api.openai.com/v1/{url}",
                headers={"Authorization": f"Bearer {api_key}"},
                **kwargs,
            )
            result.raise_for_status()
            return result
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="OpenAI audio request failed") from exc


@router.post("/transcribe")
async def transcribe(
    sessionId: str = Form(...),
    audio: UploadFile = File(...),
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    api_key = await _ready(sessionId, user, db)
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported audio format")
    data = await audio.read(MAX_AUDIO_BYTES + 1)
    if not data or len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio must be between 1 byte and 10 MiB")
    started = perf_counter()
    result = await _post(
        "audio/transcriptions",
        api_key,
        data={"model": get_settings().voice_lab_transcription_model},
        files={"file": (audio.filename or "recording.webm", data, audio.content_type)},
    )
    return {"text": result.json()["text"], "elapsedMs": round((perf_counter() - started) * 1000)}


@router.post("/speak")
async def speak(
    payload: LabSpeechRequest,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    api_key = await _ready(payload.sessionId, user, db)
    settings = get_settings()
    started = perf_counter()
    result = await _post(
        "audio/speech",
        api_key,
        json={
            "model": settings.voice_lab_tts_model,
            "voice": settings.voice_lab_voice,
            "input": payload.text,
            "response_format": "mp3",
        },
    )
    return Response(
        result.content,
        media_type="audio/mpeg",
        headers={"X-Voice-Lab-Elapsed-Ms": str(round((perf_counter() - started) * 1000))},
    )


@router.post("/realtime-token")
async def realtime_token(
    payload: LabSessionRequest,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    api_key = await _ready(payload.sessionId, user, db)
    settings = get_settings()
    result = await _post(
        "realtime/client_secrets",
        api_key,
        json={
            "session": {
                "type": "realtime",
                "model": settings.voice_lab_realtime_model,
                "audio": {"output": {"voice": settings.voice_lab_voice}},
                "instructions": (
                    "You are testing a Vietnamese and English voice interview. "
                    "Do not select or invent approved question-bank questions. "
                    "Ask only questions explicitly supplied by the application."
                ),
            }
        },
    )
    return result.json()


@router.post("/livekit/runtime/start")
async def start_livekit_runtime(
    claims: dict[str, str] = Depends(_voice_runtime_claims),
    db: AsyncSession = Depends(get_db),
) -> dict:
    session = await _runtime_session(db, claims)
    try:
        runtime = await start_voice_interview(db=db, session_row=session)
    except ChatRuntimeError as exc:
        await db.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    opening = next(
        (message for message in reversed(runtime.get("messages", [])) if message.get("role") == "assistant"),
        None,
    )
    if not opening:
        raise HTTPException(status_code=409, detail="Interview runtime has no opening question")
    # The candidate is (back) in the room: the session reaper must not close it as abandoned.
    await _set_candidate_left(db, str(session["id"]), left=False)
    return {
        "sessionId": session["id"],
        "openingMessage": opening,
        "sessionStatus": runtime["sessionStatus"],
        "locale": session.get("locale") or "vi-VN",
        "jobTitle": session.get("job_title") or "",
        "candidateSettings": session.get("candidate_settings") or {},
    }


# The preview's authoritative identity is built by one shared module, used
# here at issuance and redemption and again by the runtime under the session
# row lock (session/preview_authority.py). These names stay for callers.
_TURNS_SQL = preview_authority.TURNS_SQL
_only_asked_turn = preview_authority.only_asked_turn
_stable_hash = preview_authority.stable_hash


async def _load_turns(db: AsyncSession, session_id: str) -> list[dict]:
    result = await db.execute(text(_TURNS_SQL), {"sid": session_id})
    return [dict(row) for row in result.mappings().all()]


def _authoritative_preview_key(
    *, session: dict, current_turn: dict, session_state: dict, transcript: str
) -> PreviewKey:
    """The seven fields of V2 spec §7 -- see ``session/preview_authority.py``."""
    return preview_authority.authoritative_preview_key(
        session=session, current_turn=current_turn, session_state=session_state, transcript=transcript
    )


@router.post("/livekit/runtime/prefetch")
async def prefetch_livekit_runtime_context(
    claims: dict[str, str] = Depends(_voice_runtime_claims),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Warm the deterministic context of the next turn while the candidate speaks.

    Brief §4: separate from the speculative preview above, which pays for
    model calls. This reads what the canonical turn will read anyway --
    the candidate's memory (cached 60 s per user in ``candidate_memory``)
    and the interviewer playbook (cached 60 s) -- and nothing that depends
    on the answer. It runs under a **zero call budget**: a provider call
    from here is a bug and raises instead of spending. It writes no
    interview state, and the turn still reads its authoritative context
    under the claim's row lock, so nothing prefetched here can be stale
    where it matters. The rubric, question and session row are not cached:
    the profile shows the whole non-provider part of a turn at ~80 ms, and
    the claim must re-read them anyway.
    """
    session = await _runtime_session(db, claims)
    session_id = str(session["id"])
    current_session_id.set(session_id)
    started = perf_counter()
    warmed: list[str] = []
    with budget_scope(f"prefetch:{session_id}", limit=0):
        turns = await _load_turns(db, session_id)
        current_turn = _only_asked_turn(turns)
        if candidate_memory.enabled() != "0":
            with contextlib.suppress(Exception):
                memory_user = await candidate_memory._user_id_of_session(db, session_id)
                if memory_user:
                    await candidate_memory.load(memory_user)
                    warmed.append("candidate_memory")
        with contextlib.suppress(Exception):
            await interviewer_playbook.refresh()
            warmed.append("playbook")
    return {
        "warmed": warmed,
        "activeTurn": current_turn is not None,
        "ms": round((perf_counter() - started) * 1000),
    }


@router.post("/livekit/runtime/backchannel")
async def backchannel_livekit_runtime(
    payload: VoiceRuntimeBackchannel,
    claims: dict[str, str] = Depends(_voice_runtime_claims),
    db: AsyncSession = Depends(get_db),
):
    """The Talker's streamed backchannel for the answer in progress (NDJSON).

    Brief 2026-11-26. One line per validated unit (``{"type": "unit", ...}``)
    as it is generated, then one ``{"type": "done", ...}``. The Talker sees
    the current question, the interviewer's last lines, the stable transcript
    the worker sends, the phase and the signals -- never the rubric, the CV
    or JD, the action menu or a probe target -- and writes nothing to the
    interview. One call per request, under the session's budget. When the
    feature is off or no Talker model is configured, one ``done`` line says
    so and nothing is called.
    """
    session = await _runtime_session(db, claims)
    session_id = str(session["id"])
    current_session_id.set(session_id)
    if not backchannel_enabled():
        return StreamingResponse(
            iter([json.dumps({"type": "done", "enabled": False, "reason": "disabled"}) + "\n"]),
            media_type="application/x-ndjson",
        )
    turns = await _load_turns(db, session_id)
    current_turn = _only_asked_turn(turns)
    question = ""
    if current_turn is not None:
        state = build_session_state_from_db(session, turns, current_turn, False)
        context = state.get("current_question_context") or {}
        question = str(context.get("follow_up_prompt") or context.get("spoken_prompt") or context.get("main_prompt") or "")
    recent = await recent_interviewer_lines(db, session_id)
    signals = payload.signals or {}
    ctx = BackchannelContext(
        session_id=session_id,
        question=question,
        transcript=payload.transcript.strip(),
        phase=payload.phase,
        speaking=bool(payload.speaking),
        is_vi=str(session.get("locale") or "vi").lower().startswith("vi"),
        recent_lines=recent,
        last_backchannels=[str(x) for x in (signals.get("last_backchannels") or []) if x][-3:],
        seconds_since_last=_float_or_none(signals.get("seconds_since_last_backchannel")),
        answer_seconds=_float_or_none(signals.get("answer_seconds")),
        fragments=int(signals.get("fragments") or 0),
    )
    settings = get_settings()

    async def lines():
        # One Talker call, charged like every other; the session cap holds.
        with budget_scope(f"backchannel:{session_id}", limit=1, session_id=session_id,
                          session_limit=settings.interview_session_call_budget):
            async for item in backchannel_by_talker(ctx):
                yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


@router.post("/livekit/runtime/preview")
async def preview_livekit_runtime_answer(
    payload: VoiceRuntimePreview,
    claims: dict[str, str] = Depends(_voice_runtime_claims),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Run the same answer evaluator speculatively without writing interview state."""
    session = await _runtime_session(db, claims)
    # Every model call below is this session's, and speculative: say so in
    # ai_call_logs, so the per-session budget and the §13 report can count it.
    # (The pilot found 24 previews × 2 calls per session logged with no
    # session id -- four times the attributed spend, invisible.)
    current_session_id.set(str(session["id"]))
    current_purpose_prefix.set("speculative.")
    transcript = payload.transcript.strip()
    if len(transcript.split()) < 4 or len(transcript) < 16:
        return {"previewToken": None, "reason": "transcript_too_short"}

    turns = await _load_turns(db, str(session["id"]))
    current_turn = _only_asked_turn(turns)
    if current_turn is None:
        return {"previewToken": None, "reason": "no_unique_active_turn"}
    session_state = build_session_state_from_db(session, turns, current_turn, False)
    key = _authoritative_preview_key(
        session=session, current_turn=current_turn, session_state=session_state, transcript=transcript
    )
    if key.missing():
        # A session without a frozen contract or a turn without a question
        # version cannot be bound tightly enough to speculate on.
        return {"previewToken": None, "reason": "incomplete_key:" + ",".join(key.missing())}
    question = session_state.get("current_question_context") or {}
    stage = InterviewStage(session_state.get("current_stage", InterviewStage.WARM_UP))
    if stage in {InterviewStage.CLOSING, InterviewStage.CLOSED} or not question.get("main_prompt"):
        return {"previewToken": None, "reason": "stage_not_previewable"}

    is_vi = str(session.get("locale") or "vi").lower().startswith("vi")

    # V2 brief §5: prefetch the candidate's memory while they are still
    # speaking, so the canonical turn does not pay for it afterwards. Read-only
    # and best-effort — speculation must never fail a turn, and §7 allows it to
    # read but never to write.
    memory_hits: list[dict] = []
    if candidate_memory.enabled() != "0":
        with contextlib.suppress(Exception):
            memory_user = await candidate_memory._user_id_of_session(db, str(session["id"]))
            if memory_user:
                memory_hits = list(await candidate_memory.load(memory_user))
                session_state["candidate_memory"] = memory_hits

    engine = InterviewCoreEngine()
    settings = get_settings()
    # Speculation runs under its own hard call budget (ai/budget.py): the
    # evaluation and, with Unified on, the decision -- and not a call more.
    # It also draws on the session's budget, so a speaker whose every interim
    # starts a preview cannot outspend the interview itself.
    preview_budget = budget_scope(
        f"preview:{session['id']}",
        limit=settings.interview_preview_call_budget,
        session_id=str(session["id"]),
        session_limit=settings.interview_session_call_budget,
    )
    decision_record = None
    with preview_budget:
        # The preview's prompt carries the same canary code as the turn it stands in for.
        with canary_scope(session["id"]):
            evaluation = await engine._evaluate_candidate_response(
                candidate_text=transcript,
                current_stage=stage,
                current_question=question,
                is_vi=is_vi,
                telemetry={},
                memory_hits=memory_hits,
            )
        # V2 brief §5: reuse the Unified Thinker for speculation. With the flag on,
        # the preview also carries the whole decision -- action, target and the
        # spoken line -- so the §6 Fast path can execute it with no new call. It
        # is computed on this transcript only, and the token binds it to that
        # transcript's hash and this turn: it is redeemed only if the candidate
        # finished saying exactly this, which is what makes it not "partial".
        if unified_enabled():
            with contextlib.suppress(Exception):
                ctx = build_turn_context(
                    CandidateTurnInput(session_id=session["id"], turn_index=int(current_turn["turn_index"]),
                                       text_content=transcript, modality="VOICE"),
                    session_state,
                )
                menu = build_menu(ctx, memory_enabled=False)
                with canary_scope(session["id"]):
                    decision = await decide_by_model(
                        ctx, allowed_actions=menu.allowed, pacing=pacing_block(ctx), unified=True
                    )
                if is_violation(decision) is None and decision.action in menu.allowed:
                    decision_record = decision.as_record()
    preview_token = jwt.encode(
        {
            "scope": "interview:voice-preview",
            "sid": str(session["id"]),
            "sub": str(claims["user_id"]),
            "turn_id": str(current_turn["id"]),
            "transcript_hash": sha256(transcript.encode("utf-8")).hexdigest(),
            # The seven-field identity this preview was computed against.
            "key": key.as_dict(),
            "evaluation": evaluation,
            "decision": decision_record,
            "iat": datetime.now(UTC),
            "exp": datetime.now(UTC) + timedelta(minutes=2),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    return {"previewToken": preview_token, "reason": "ready"}


async def _set_candidate_left(db: AsyncSession, session_id: str, *, left: bool) -> bool:
    """Mark (or clear) that the candidate left the room; the reaper closes it as CANDIDATE_LEFT later."""
    sql = (
        "UPDATE interview_sessions SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), "
        "'{candidate_left_at}', to_jsonb(now()::text)), updated_at = now() "
        "WHERE id = :sid AND status = 'OPEN' AND metadata->>'candidate_left_at' IS NULL"
        if left
        else "UPDATE interview_sessions SET metadata = metadata - 'candidate_left_at' "
        "WHERE id = :sid AND metadata->>'candidate_left_at' IS NOT NULL"
    )
    try:
        result = await db.execute(text(sql), {"sid": session_id})
        await db.commit()
        return bool(result.rowcount)
    except Exception:  # noqa: BLE001 - never fail the room over this marker
        await db.rollback()
        return False


@router.post("/livekit/runtime/left")
async def mark_livekit_candidate_left(
    claims: dict[str, str] = Depends(_voice_runtime_claims),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """The agent saw the candidate leave and not come back within its grace period.

    The session stays OPEN so the candidate can still rejoin (that clears the
    mark); the session reaper closes it with CANDIDATE_LEFT if they do not.
    """
    marked = await _set_candidate_left(db, claims["session_id"], left=True)
    return {"marked": marked}


@router.post("/livekit/runtime/message")
async def send_livekit_runtime_message(
    payload: VoiceRuntimeMessage,
    stream: bool = False,
    claims: dict[str, str] = Depends(_voice_runtime_claims),
    db: AsyncSession = Depends(get_db),
):
    session = await _runtime_session(db, claims)
    modality = "VIDEO" if session["mode"] == "video" else "VOICE"
    telemetry = {**payload.telemetry, "transport": "livekit", "modality": modality}
    precomputed_evaluation = None
    precomputed_decision = None
    # The sealed key travels with the preview so the runtime can validate it
    # once more under the session row lock (session/preview_authority.py).
    preview_key_claims: dict | None = None
    if payload.preview_token:
        settings = get_settings()
        try:
            preview = jwt.decode(
                payload.preview_token,
                settings.jwt_secret,
                algorithms=[settings.jwt_algorithm],
            )
            transcript_hash = sha256(payload.content.strip().encode("utf-8")).hexdigest()
            if (
                preview.get("scope") == "interview:voice-preview"
                and preview.get("sid") == str(session["id"])
                and preview.get("sub") == str(claims["user_id"])
                and preview.get("transcript_hash") == transcript_hash
                and isinstance(preview.get("evaluation"), dict)
            ):
                # V2 spec §7: validate the authoritative versions on the server
                # before anything from the preview is executed. The key is
                # rebuilt from the database as it is *now* and compared with the
                # one sealed at issuance, strictly: a token without a key (older
                # format), a session that lost its contract, or any moved field
                # rejects the whole preview -- evaluation and decision alike.
                turns = await _load_turns(db, str(session["id"]))
                current_turn = _only_asked_turn(turns)
                if current_turn is not None:
                    session_state = build_session_state_from_db(session, turns, current_turn, False)
                    final_key = _authoritative_preview_key(
                        session=session, current_turn=current_turn,
                        session_state=session_state, transcript=payload.content.strip(),
                    )
                    rejection = validate_preview(
                        preview=preview,
                        computed_for=PreviewKey.from_dict(preview.get("key")),
                        final=final_key,
                        strict=True,
                    )
                    if rejection is None:
                        precomputed_evaluation = preview["evaluation"]
                        preview_key_claims = dict(preview.get("key") or {})
                        if isinstance(preview.get("decision"), dict):
                            precomputed_decision = preview["decision"]
                    else:
                        trace_event(
                            "interviewer", "preview_rejected_at_redemption",
                            reason=rejection.reason, fields=",".join(rejection.fields),
                            session_id=str(session["id"]),
                        )
                else:
                    trace_event("interviewer", "preview_rejected_at_redemption",
                                reason="no_unique_active_turn", session_id=str(session["id"]))
        except jwt.InvalidTokenError:
            # Preview is an optimization only; canonical evaluation must still run.
            pass
    if not stream:
        try:
            return await submit_voice_answer(
                db=db,
                session_row=session,
                client_message_id=payload.client_message_id,
                content=payload.content,
                telemetry=telemetry,
                duration_seconds=payload.duration_seconds,
                modality=modality,
                precomputed_evaluation=precomputed_evaluation,
                precomputed_decision=precomputed_decision,
                preview_key=preview_key_claims,
            )
        except ValueError as exc:
            await db.rollback()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ChatRuntimeError as exc:
            await db.rollback()
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # V2 spec §6.4 / §12 and the correction brief §7: the Hybrid path's early
    # acknowledgment must reach the worker before the graph has finished. The
    # worker opts in with ``?stream=1`` and reads NDJSON: zero or one
    # ``response.early`` line as soon as the Talker's guarded line exists,
    # then exactly one ``response.final`` carrying the body the plain path
    # returns. Nothing about the turn itself changes -- same command, same
    # checkpoint, same persistence; only the delivery is incremental. The
    # trade-off: a failure after the headers are sent arrives as
    # ``response.error`` with the status the plain path would have raised.
    early: asyncio.Queue = asyncio.Queue()

    def on_early_speech(text_value: str) -> None:
        early.put_nowait({"type": "response.early", "text": text_value})

    async def run() -> dict:
        try:
            return await submit_voice_answer(
                db=db,
                session_row=session,
                client_message_id=payload.client_message_id,
                content=payload.content,
                telemetry=telemetry,
                duration_seconds=payload.duration_seconds,
                modality=modality,
                precomputed_evaluation=precomputed_evaluation,
                precomputed_decision=precomputed_decision,
                preview_key=preview_key_claims,
                on_early_speech=on_early_speech,
            )
        except ValueError as exc:
            await db.rollback()
            return {"type": "response.error", "status": 422, "detail": str(exc)}
        except ChatRuntimeError as exc:
            await db.rollback()
            return {"type": "response.error", "status": 409, "detail": str(exc)}

    async def lines():
        task = asyncio.create_task(run())
        try:
            while not task.done():
                getter = asyncio.create_task(early.get())
                done, _ = await asyncio.wait({task, getter}, return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    yield json.dumps(getter.result(), ensure_ascii=False) + "\n"
                else:
                    getter.cancel()
            # Drain anything the Talker queued in the same tick the turn ended.
            while not early.empty():
                yield json.dumps(early.get_nowait(), ensure_ascii=False) + "\n"
            result = task.result()
            if result.get("type") == "response.error":
                yield json.dumps(result, ensure_ascii=False) + "\n"
            else:
                yield json.dumps({"type": "response.final", **result}, ensure_ascii=False, default=str) + "\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@router.post("/livekit/runtime/events", status_code=202)
async def record_livekit_runtime_events(
    payload: VoiceRuntimeEvents,
    claims: dict[str, str] = Depends(_voice_runtime_claims),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Voice-room state and incidents from the LiveKit agent, for the admin view.

    The session comes from the runtime credential, never from the body. Events
    are attached to the question being asked and stored like any other
    interview event; unknown names and anything that is not a number, flag or
    short code are dropped (adapters/voice/conversation/voice_events.py).
    """
    session_id = claims["session_id"]
    accepted = [item for item in payload.events if item.event in VOICE_EVENTS]
    if not accepted:
        return {"accepted": 0}
    turn_index = (
        await db.execute(
            text(
                "SELECT turn_index FROM interview_turns WHERE session_id = :sid AND status = 'ASKED' "
                "ORDER BY turn_index LIMIT 1"
            ),
            {"sid": session_id},
        )
    ).scalar_one_or_none()
    for item in accepted:
        fields = sanitize_fields(item.fields)
        fields.pop("session_id", None)
        fields.pop("turn_index", None)
        trace_event(
            "voice",
            item.event,
            session_id=session_id,
            turn_index=turn_index,
            agent_at=item.at.isoformat() if item.at else None,
            **fields,
        )
    return {"accepted": len(accepted)}


class VoiceRuntimeVision(BaseModel):
    assessment: dict[str, Any]


@router.post("/livekit/runtime/vision", status_code=202)
async def record_livekit_runtime_vision(
    payload: VoiceRuntimeVision,
    claims: dict[str, str] = Depends(_voice_runtime_claims),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """The camera feedback summary computed by the agent (interviews/vision/).

    The session comes from the runtime credential, never from the body. Only
    the aggregate summary is stored; the browser never reaches this endpoint.
    """
    summary = validate_summary(payload.assessment)
    if summary is None:
        raise HTTPException(status_code=422, detail="Invalid vision assessment")
    stored = await save_vision_assessment(db, claims["session_id"], summary)
    return {"stored": stored}


@router.post("/livekit-token")
async def livekit_token(
    payload: LiveKitTokenRequest,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Issue a room token and a session-scoped credential for the voice worker."""
    await interview_rate_limiter.check(user["sub"], "voice-token")
    session = await _load_voice_session(db, payload.sessionId, user["sub"])
    expected_room_name = f"interview-{session['id']}"
    if payload.roomName != expected_room_name:
        raise HTTPException(status_code=409, detail="Room name does not match the interview session")
    settings = get_settings()
    if not settings.livekit_url or not settings.livekit_api_key or not settings.livekit_api_secret:
        raise HTTPException(status_code=503, detail="LiveKit is not configured")
    try:
        from livekit import api
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="LiveKit dependencies are not installed") from exc

    runtime_expires = datetime.now(UTC) + timedelta(
        minutes=max(15, min(130, int(session.get("duration_minutes") or 25) + 10))
    )
    runtime_token = jwt.encode(
        {
            "sub": str(user["sub"]),
            "sid": str(session["id"]),
            "scope": "interview:voice-runtime",
            "tokenType": "voice-runtime",
            "aud": "interview-voice",
            "iat": datetime.now(UTC),
            "exp": runtime_expires,
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    token = (
        api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
        .with_identity(f"candidate-{user['sub']}")
        .with_name("Interview candidate")
        .with_ttl(timedelta(minutes=10))
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=expected_room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .with_room_config(
            api.RoomConfiguration(
                agents=[
                    api.RoomAgentDispatch(
                        agent_name=settings.livekit_agent_name,
                        metadata=runtime_token,
                    )
                ]
            )
        )
        .to_jwt()
    )
    return {
        "serverUrl": settings.livekit_url,
        "participantToken": token,
        "agentName": settings.livekit_agent_name,
        "roomName": expected_room_name,
        "expiresInSeconds": 600,
    }
