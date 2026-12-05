"""Validate vision messages from the room before anything is buffered.

Everything here is untrusted browser input: unknown keys are ignored, numbers
must be finite and are clamped to their range, a bad frame is dropped on its
own, and a message that is too large or of the wrong schema is refused whole.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from src.modules.interviews.vision.contracts import (
    INTERVIEW_STATES,
    SCHEMA_VERSION,
    Calibration,
    ClientStatus,
    FeatureFrame,
)

MAX_MESSAGE_BYTES = 32_768
MAX_FRAMES_PER_MESSAGE = 64
# Six hours of client clock; anything later is a broken clock, not a frame.
MAX_TIMESTAMP_MS = 6 * 60 * 60 * 1000
MAX_TURN_ID_CHARS = 64
MAX_BACKEND_CHARS = 16
MAX_ERROR_CHARS = 64


@dataclass(slots=True)
class IngestResult:
    frames: list[FeatureFrame] = field(default_factory=list)
    status: ClientStatus | None = None
    calibration: Calibration | None = None
    rejected_frames: int = 0


def _number(value: Any, low: float, high: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return min(high, max(low, number))


def _short_text(value: Any, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = "".join(ch for ch in value.strip() if ch.isprintable())
    return cleaned[:limit] or None


def parse_frame(raw: Any) -> FeatureFrame | None:
    if not isinstance(raw, dict):
        return None
    timestamp = raw.get("timestamp_ms")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
        return None
    timestamp_ms = int(timestamp)
    if timestamp_ms < 0 or timestamp_ms > MAX_TIMESTAMP_MS:
        return None
    state = raw.get("interview_state")
    if state not in INTERVIEW_STATES:
        return None
    face_visible = raw.get("face_visible")
    if not isinstance(face_visible, bool):
        return None
    quality = _number(raw.get("detection_quality"), 0.0, 1.0)
    if quality is None:
        quality = 0.0
    if not face_visible:
        # Values measured on no face are noise; keep only the presence fact.
        return FeatureFrame(
            timestamp_ms=timestamp_ms, face_visible=False, detection_quality=0.0,
            interview_state=state, turn_id=_short_text(raw.get("turn_id"), MAX_TURN_ID_CHARS),
        )
    return FeatureFrame(
        timestamp_ms=timestamp_ms,
        face_visible=True,
        detection_quality=quality,
        interview_state=state,
        head_yaw=_number(raw.get("head_yaw"), -180.0, 180.0),
        head_pitch=_number(raw.get("head_pitch"), -180.0, 180.0),
        gaze_camera_score=_number(raw.get("gaze_camera_score"), 0.0, 1.0),
        smile_left=_number(raw.get("smile_left"), 0.0, 1.0),
        smile_right=_number(raw.get("smile_right"), 0.0, 1.0),
        turn_id=_short_text(raw.get("turn_id"), MAX_TURN_ID_CHARS),
    )


def parse_status(raw: Any) -> ClientStatus | None:
    if not isinstance(raw, dict):
        return None
    camera = raw.get("camera_enabled")
    dropped = _number(raw.get("dropped_frames"), 0, 10_000_000)
    paused = _number(raw.get("scoring_paused_ms"), 0, MAX_TIMESTAMP_MS)
    return ClientStatus(
        camera_enabled=camera if isinstance(camera, bool) else None,
        inference_backend=_short_text(raw.get("inference_backend"), MAX_BACKEND_CHARS),
        inference_error=_short_text(raw.get("inference_error"), MAX_ERROR_CHARS),
        dropped_frames=int(dropped or 0),
        scoring_paused_ms=int(paused or 0),
    )


def parse_message(data: bytes) -> IngestResult | None:
    """None for a message that is refused whole; otherwise the usable parts."""
    if len(data) > MAX_MESSAGE_BYTES:
        return None
    try:
        message = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(message, dict) or message.get("schema_version") != SCHEMA_VERSION:
        return None
    kind = message.get("type")
    if kind == "vision.calibration":
        baseline = _number(message.get("smile_baseline"), 0.0, 1.0)
        if baseline is None:
            return None
        spread = _number(message.get("smile_spread"), 0.0, 1.0) or 0.0
        return IngestResult(calibration=Calibration(smile_baseline=baseline, smile_spread=spread))
    if kind != "vision.features":
        return None
    raw_frames = message.get("frames")
    if not isinstance(raw_frames, list) or len(raw_frames) > MAX_FRAMES_PER_MESSAGE:
        return None
    result = IngestResult(status=parse_status(message.get("status")))
    for raw in raw_frames:
        frame = parse_frame(raw)
        if frame is None:
            result.rejected_frames += 1
        else:
            result.frames.append(frame)
    return result
