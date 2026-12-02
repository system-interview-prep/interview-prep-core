"""Camera rubric v1 (VISION_CONFIDENCE_IMPLEMENTATION_PLAN.md §2) and its plumbing."""

import asyncio
import json

import pytest
from fastapi import HTTPException

from src.modules.interviews.adapters.voice.api import lab
from src.modules.interviews.vision import repository
from src.modules.interviews.vision.behavior_events import (
    derive_events,
    face_missing_events,
    smile_runs,
    smile_threshold,
)
from src.modules.interviews.vision.confidence_rubric import assess, gaze_level, smile_level
from src.modules.interviews.vision.contracts import (
    RUBRIC_VERSION,
    STATE_ASSISTANT,
    STATE_CANDIDATE,
    STATE_CLOSING,
    STATE_OPENING,
    Calibration,
    ClientStatus,
    FeatureFrame,
)
from src.modules.interviews.vision.ingest import MAX_FRAMES_PER_MESSAGE, parse_message
from src.modules.interviews.vision.sequence_buffer import VisionSequenceBuffer
from src.modules.interviews.vision.session_service import VisionSessionService


def frames(state, start_ms, count, *, step=333, gaze=0.9, smile=0.05, face=True, quality=0.9, turn_id=None):
    """``count`` frames of one state; ``gaze``/``smile`` may be callables of the index."""
    out = []
    for i in range(count):
        g = gaze(i) if callable(gaze) else gaze
        s = smile(i) if callable(smile) else smile
        out.append(
            FeatureFrame(
                timestamp_ms=start_ms + i * step,
                face_visible=face,
                detection_quality=quality if face else 0.0,
                interview_state=state,
                head_yaw=0.0 if face else None,
                head_pitch=0.0 if face else None,
                gaze_camera_score=g if face else None,
                smile_left=s if face else None,
                smile_right=s if face else None,
                turn_id=turn_id,
            )
        )
    return out


def smiling(i):
    """Frames 2-5 smile (> 1 s at 3 fps): one sustained event."""
    return 0.7 if 2 <= i <= 5 else 0.05


def full_session(*, gaze=0.9, opening=smiling, listening=smiling, closing=smiling):
    return (
        frames(STATE_OPENING, 0, 12, smile=opening)
        + frames(STATE_CANDIDATE, 10_000, 40, gaze=gaze, turn_id="q1")
        + frames(STATE_ASSISTANT, 30_000, 12, step=500, smile=listening)
        + frames(STATE_CLOSING, 50_000, 12, smile=closing)
    )


# --- rubric tables ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ratio", "level"),
    [(1.0, 4), (0.70, 4), (0.69, 3), (0.55, 3), (0.54, 2),
     (0.35, 2), (0.34, 1), (0.15, 1), (0.14, 0), (0.0, 0)],
)
def test_gaze_levels_follow_the_plan_table(ratio, level):
    assert gaze_level(ratio) == level


@pytest.mark.parametrize(
    ("valid", "clear", "transient", "level"),
    [(3, 3, False, 4), (3, 2, False, 3), (3, 1, False, 2), (3, 0, True, 1), (3, 0, False, 0),
     (2, 2, False, 4), (2, 1, False, 2), (2, 0, True, 1)],
)
def test_smile_levels_are_shares_of_the_valid_windows(valid, clear, transient, level):
    assert smile_level(valid, clear, transient) == level


def test_full_marks_give_100_and_record_the_versions():
    result = assess(full_session(), Calibration(smile_baseline=0.05))
    assert result["status"] == "scored"
    assert result["reason"] is None
    assert result["score"] == 100.0
    assert result["gaze"]["level"] == 4 and result["smile"]["level"] == 4
    assert result["rubric_version"] == RUBRIC_VERSION
    assert result["model_version"] == "rules-v1"


def test_score_is_60_40_of_the_two_levels():
    # 60% of answering frames toward the camera -> gaze 3; smile only at the opening -> 1/3 -> smile 2.
    session = full_session(gaze=lambda i: 0.9 if i < 24 else 0.1, listening=0.05, closing=0.05)
    result = assess(session)
    assert result["gaze"]["toward_ratio"] == 0.6
    assert result["gaze"]["level"] == 3
    assert result["smile"]["level"] == 2
    assert result["score"] == 60 * 3 / 4 + 40 * 2 / 4


def test_a_brief_smile_is_level_one_not_an_event():
    def flash(i):
        return 0.7 if i == 3 else 0.05

    result = assess(full_session(opening=flash, listening=0.05, closing=0.05))
    assert result["smile"]["level"] == 1
    assert result["smile"]["windows"]["opening"]["brief_signal"] is True
    assert not [e for e in result["events"] if e["type"] == "smile_detected"]


def test_continuous_or_strong_smiling_earns_no_bonus():
    result = assess(full_session(opening=1.0, listening=1.0, closing=1.0))
    assert result["smile"]["level"] == 4
    assert result["score"] == 100.0


# --- insufficient data is never a zero -------------------------------------------------------


def test_no_frames_is_camera_missing_not_zero():
    result = assess([], None, ClientStatus(camera_enabled=False))
    assert result["status"] == "insufficient_data"
    assert result["score"] is None
    assert result["reason"] == "camera_missing"
    assert result["presence_status"] == "unknown"


def test_no_frames_after_an_inference_error_is_inference_unavailable():
    result = assess([], None, ClientStatus(inference_error="wasm_load_failed"))
    assert result["reason"] == "inference_unavailable"
    assert result["score"] is None


def test_coverage_below_80_percent_is_low_quality():
    session = full_session()
    # Replace 30% of the answering frames with frames where no face was found.
    answering = [f for f in session if f.interview_state == STATE_CANDIDATE]
    lost = {f.timestamp_ms for f in answering[:12]}
    session = [
        FeatureFrame(f.timestamp_ms, False, 0.0, f.interview_state) if f.timestamp_ms in lost else f
        for f in session
    ]
    result = assess(session)
    assert result["gaze"]["coverage"] == 0.7
    assert result["status"] == "insufficient_data"
    assert result["reason"] == "low_quality"
    assert result["score"] is None


def test_low_detection_quality_frames_do_not_count_as_valid():
    session = frames(STATE_CANDIDATE, 0, 40, quality=0.3) + full_session()[12:]
    result = assess(session)
    assert result["gaze"]["status"] == "insufficient_data"
    assert result["camera_quality"] == "poor"


def test_too_few_answering_frames_is_insufficient():
    session = frames(STATE_CANDIDATE, 0, 10) + frames(STATE_OPENING, 20_000, 12, smile=smiling) \
        + frames(STATE_CLOSING, 40_000, 12, smile=smiling)
    assert assess(session)["gaze"]["status"] == "insufficient_data"


def test_a_window_without_frames_leaves_the_denominator():
    session = [f for f in full_session(listening=0.05) if f.interview_state != STATE_CLOSING]
    result = assess(session)
    assert result["smile"]["valid_windows"] == 2
    assert result["smile"]["windows"]["closing"]["valid"] is False
    assert result["smile"]["level"] == 2  # 1 of 2
    assert result["status"] == "scored"


def test_one_valid_smile_window_is_insufficient():
    session = [f for f in full_session() if f.interview_state not in {STATE_CLOSING, STATE_ASSISTANT}]
    result = assess(session)
    assert result["smile"]["status"] == "insufficient_data"
    assert result["score"] is None


# --- calibration and events ------------------------------------------------------------------


def test_smile_threshold_follows_the_candidates_neutral_face():
    assert smile_threshold(None) == 0.3  # default baseline + margin, at the floor
    assert smile_threshold(Calibration(smile_baseline=0.3, smile_spread=0.01)) == 0.5
    assert smile_threshold(Calibration(smile_baseline=0.3, smile_spread=0.1)) == 0.6
    assert smile_threshold(Calibration(smile_baseline=0.9)) == 0.85


def test_a_resting_smile_face_is_not_counted_as_smiling():
    # This candidate's neutral face already reads 0.5; 0.6 is not a smile for them.
    session = full_session(opening=0.6, listening=0.6, closing=0.6)
    assert assess(session, Calibration(smile_baseline=0.5, smile_spread=0.02))["smile"]["level"] == 0
    assert assess(session)["smile"]["level"] == 4


def test_smile_runs_break_on_gaps_and_invalid_frames():
    run = frames(STATE_OPENING, 0, 3, smile=0.8) + frames(STATE_OPENING, 5_000, 3, smile=0.8)
    assert [r.frames for r in smile_runs(run, 0.3)] == [3, 3]
    broken = frames(STATE_OPENING, 0, 2, smile=0.8) + frames(STATE_OPENING, 700, 1, face=False) \
        + frames(STATE_OPENING, 1000, 2, smile=0.8)
    assert [r.frames for r in smile_runs(broken, 0.3)] == [2, 2]


def test_face_missing_event_from_five_seconds_only():
    short = frames(STATE_CANDIDATE, 0, 3) + frames(STATE_CANDIDATE, 1000, 12, face=False) \
        + frames(STATE_CANDIDATE, 5000, 3)
    assert face_missing_events(short) == []
    long = frames(STATE_CANDIDATE, 0, 3) + frames(STATE_CANDIDATE, 1000, 20, face=False) \
        + frames(STATE_CANDIDATE, 8000, 3)
    events = face_missing_events(long)
    assert len(events) == 1
    assert events[0]["start_ms"] == 1000 and events[0]["end_ms"] == 8000
    assert events[0]["evidence_count"] == 20


def test_a_gap_in_the_stream_is_not_a_missing_face():
    session = frames(STATE_CANDIDATE, 0, 3, face=False) + frames(STATE_CANDIDATE, 60_000, 3, face=False)
    assert face_missing_events(session) == []


def test_events_carry_the_schema_and_no_inferred_labels():
    events = derive_events(full_session(), None)
    kinds = {e["type"] for e in events}
    assert kinds <= {"face_missing", "smile_detected", "gaze_toward_camera_ratio"}
    for event in events:
        assert {"start_ms", "end_ms", "confidence", "evidence_count", "model_version"} <= event.keys()
    gaze = [e for e in events if e["type"] == "gaze_toward_camera_ratio"]
    assert gaze[0]["turn_id"] == "q1" and gaze[0]["value"] == 1.0


def test_presence_is_reported_separately_from_quality():
    session = frames(STATE_CANDIDATE, 0, 10) + frames(STATE_CANDIDATE, 4000, 20, face=False)
    result = assess(session)
    assert result["presence_status"] == "intermittent"
    assert result["camera_quality"] == "good"


# --- ingest ----------------------------------------------------------------------------------


def _message(frames_payload, **extra):
    message = {"type": "vision.features", "schema_version": 1, "frames": frames_payload, **extra}
    return json.dumps(message).encode()


def test_ingest_clamps_values_and_drops_bad_frames():
    result = parse_message(
        _message(
            [
                {"timestamp_ms": 10, "face_visible": True, "detection_quality": 3,
                 "interview_state": "opening", "gaze_camera_score": -1, "smile_left": 0.5,
                 "smile_right": float("1e9"), "head_yaw": 999},
                {"timestamp_ms": 20, "face_visible": True, "interview_state": "dancing"},
                {"timestamp_ms": -5, "face_visible": True, "interview_state": "opening"},
                {"timestamp_ms": 30, "face_visible": "yes", "interview_state": "opening"},
                {"timestamp_ms": 40, "face_visible": False, "interview_state": "idle", "smile_left": 0.9,
                 "landmarks": [[0, 0, 0]]},
            ],
            status={"camera_enabled": True, "inference_backend": "gpu", "dropped_frames": 4},
        )
    )
    assert result is not None and result.rejected_frames == 3
    first, missing = result.frames
    assert first.detection_quality == 1.0 and first.gaze_camera_score == 0.0
    assert first.smile_right == 1.0 and first.head_yaw == 180.0
    assert missing.face_visible is False and missing.smile_left is None
    assert result.status.inference_backend == "gpu" and result.status.dropped_frames == 4


def test_ingest_refuses_wrong_schema_oversize_and_garbage():
    assert parse_message(b"not json") is None
    wrong_schema = {"type": "vision.features", "schema_version": 2, "frames": []}
    assert parse_message(json.dumps(wrong_schema).encode()) is None
    too_many = [{"timestamp_ms": i, "face_visible": False, "interview_state": "idle"}
                for i in range(MAX_FRAMES_PER_MESSAGE + 1)]
    assert parse_message(_message(too_many)) is None
    assert parse_message(b"{" + b" " * 40_000 + b"}") is None
    assert parse_message(json.dumps({"type": "video.frame", "schema_version": 1}).encode()) is None


def test_ingest_reads_calibration():
    result = parse_message(
        json.dumps({"type": "vision.calibration", "schema_version": 1, "smile_baseline": 0.12,
                    "smile_spread": 0.03}).encode()
    )
    assert result.calibration == Calibration(smile_baseline=0.12, smile_spread=0.03)


def test_buffer_drops_late_frames_and_refuses_overflow():
    buffer = VisionSequenceBuffer(max_frames=3)
    buffer.extend(frames(STATE_OPENING, 0, 2))
    buffer.extend(frames(STATE_OPENING, 0, 1))  # replayed timestamp
    buffer.extend(frames(STATE_OPENING, 5000, 3))
    assert len(buffer) == 3
    assert buffer.out_of_order == 1 and buffer.overflow == 2
    assert buffer.frames[0].timestamp_ms == 0


# --- worker session service ------------------------------------------------------------------


def _wire(frame: FeatureFrame) -> dict:
    return {
        "timestamp_ms": frame.timestamp_ms, "face_visible": frame.face_visible,
        "detection_quality": frame.detection_quality, "interview_state": frame.interview_state,
        "gaze_camera_score": frame.gaze_camera_score, "smile_left": frame.smile_left,
        "smile_right": frame.smile_right, "turn_id": frame.turn_id,
    }


def test_session_service_buffers_scores_and_posts_only_when_changed():
    posted: list[dict] = []

    async def poster(summary):
        posted.append(summary)

    async def run():
        service = VisionSessionService(poster=poster, flush_interval=60)
        session = full_session()
        for start in range(0, len(session), 20):
            assert service.handle_message(_message([_wire(f) for f in session[start:start + 20]]))
        assert service.handle_message(b"garbage") is False
        assert await service.flush() is True
        assert await service.flush() is False  # nothing new
        await service.aclose()
        assert service.handle_message(_message([])) is False  # closed
        return service

    service = asyncio.run(run())
    assert len(posted) == 1
    assert posted[0]["score"] == 100.0
    assert posted[0]["ingest"]["rejected_messages"] == 1
    assert service.rejected_messages == 1


def test_session_service_retries_after_a_failed_post_and_never_raises():
    calls = {"n": 0}

    async def poster(_summary):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("API down")

    async def run():
        service = VisionSessionService(poster=poster)
        service.handle_message(_message([_wire(frames(STATE_OPENING, 0, 1)[0])]))
        assert await service.flush() is False
        assert await service.flush() is True

    asyncio.run(run())
    assert calls["n"] == 2


def test_session_service_without_frames_posts_nothing_on_close():
    posted: list[dict] = []

    async def poster(summary):
        posted.append(summary)

    async def run():
        service = VisionSessionService(poster=poster)
        service.start()
        await service.aclose()

    asyncio.run(run())
    assert posted == []


# --- Core persistence ------------------------------------------------------------------------


class _Result:
    def __init__(self, rowcount=1, scalar=None):
        self.rowcount = rowcount
        self._scalar = scalar

    def scalar_one_or_none(self):
        return self._scalar


class _FakeDb:
    def __init__(self, stored=None):
        self.statements: list[tuple[str, dict]] = []
        self.stored = stored
        self.commits = 0

    async def execute(self, statement, params=None):
        self.statements.append((str(statement), params or {}))
        if "SELECT" in str(statement):
            return _Result(scalar=self.stored)
        return _Result()

    async def commit(self):
        self.commits += 1


def test_summary_validation_rejects_zero_for_missing_data_and_bad_scores():
    scored = assess(full_session())
    assert repository.validate_summary(scored) is scored
    missing = assess([])
    assert repository.validate_summary(missing) is missing
    assert repository.validate_summary({**missing, "score": 0}) is None
    assert repository.validate_summary({**scored, "score": 140}) is None
    assert repository.validate_summary({**scored, "status": "great"}) is None
    assert repository.validate_summary({**missing, "reason": "anxious"}) is None
    assert repository.validate_summary({**scored, "events": [{"x": "y" * 40_000}]}) is None


def test_runtime_endpoint_stores_the_summary_under_the_credential_session():
    db = _FakeDb()
    summary = assess(full_session())
    result = asyncio.run(
        lab.record_livekit_runtime_vision(
            lab.VoiceRuntimeVision(assessment=summary), claims={"session_id": "s-1", "user_id": "u"}, db=db
        )
    )
    assert result == {"stored": True}
    sql, params = db.statements[0]
    assert "vision_assessment" in sql and params["sid"] == "s-1"
    stored = json.loads(params["payload"])
    assert stored["score"] == 100.0 and "updated_at" in stored
    assert db.commits == 1


def test_runtime_endpoint_refuses_an_invalid_summary():
    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            lab.record_livekit_runtime_vision(
                lab.VoiceRuntimeVision(assessment={"status": "scored", "score": "high"}),
                claims={"session_id": "s-1", "user_id": "u"}, db=_FakeDb(),
            )
        )
    assert caught.value.status_code == 422


def test_report_gets_the_summary_beside_it_without_changing_its_scores():
    vision = {"status": "scored", "score": 80.0}
    report = {"overall_score": 61, "competency_scores": []}
    attached = asyncio.run(repository.attach_vision_assessment(_FakeDb(stored=vision), "s-1", report))
    assert attached["vision_assessment"] == vision
    assert attached["overall_score"] == 61
    assert "vision_assessment" not in report
    untouched = asyncio.run(repository.attach_vision_assessment(_FakeDb(stored=None), "s-1", report))
    assert untouched is report
