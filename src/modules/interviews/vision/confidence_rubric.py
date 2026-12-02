"""Camera rubric v1: gaze toward the camera (60%) and smile signal (40%).

Implements plan §2 exactly and nothing more. Missing or poor video gives
``insufficient_data`` with ``score: None`` -- never a 0 -- and the reason says
whether the camera was missing, the frames were poor, or inference was down.
The result is reproducible from the frames, the calibration and
``RUBRIC_VERSION``.
"""

from __future__ import annotations

from src.modules.interviews.vision.behavior_events import derive_events, smile_runs, smile_threshold
from src.modules.interviews.vision.contracts import (
    DEFAULT_RUBRIC,
    MODEL_VERSION,
    REASON_CAMERA_MISSING,
    REASON_INFERENCE_UNAVAILABLE,
    REASON_LOW_QUALITY,
    RUBRIC_VERSION,
    SCHEMA_VERSION,
    SMILE_WINDOWS,
    STATE_CANDIDATE,
    STATUS_INSUFFICIENT,
    STATUS_SCORED,
    Calibration,
    ClientStatus,
    FeatureFrame,
    RubricConfig,
)

GAZE_WEIGHT = 60
SMILE_WEIGHT = 40


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def gaze_level(toward_ratio: float, config: RubricConfig = DEFAULT_RUBRIC) -> int:
    for minimum, level in config.gaze_levels:
        if toward_ratio >= minimum:
            return level
    return 0


def assess_gaze(frames: list[FeatureFrame], config: RubricConfig = DEFAULT_RUBRIC) -> dict:
    """§2.2 on the frames recorded while the candidate answers."""
    answering = [f for f in frames if f.interview_state == STATE_CANDIDATE]
    valid = [f for f in answering if f.is_valid(config) and f.gaze_camera_score is not None]
    coverage = _ratio(len(valid), len(answering))
    result = {
        "status": STATUS_INSUFFICIENT,
        "level": None,
        "toward_ratio": None,
        "valid_frames": len(valid),
        "total_frames": len(answering),
        "coverage": coverage,
    }
    if len(valid) < config.min_gaze_frames or coverage is None or coverage < config.min_coverage:
        return result
    toward = sum(1 for f in valid if f.gaze_camera_score >= config.gaze_toward_threshold)
    ratio = round(toward / len(valid), 4)
    result.update(status=STATUS_SCORED, level=gaze_level(ratio, config), toward_ratio=ratio)
    return result


def smile_level(valid_windows: int, clear_windows: int, transient: bool) -> int:
    """§2.3 table, read as a share of the valid windows (3/3, 2/3, 1/3).

    With one window dropped for missing frames, 2/2 is level 4 and 1/2 is
    level 2: a missing window leaves the denominator, as the plan says, and
    half is below the 2/3 needed for level 3.
    """
    if clear_windows >= valid_windows:
        return 4
    share = clear_windows / valid_windows
    if share >= 2 / 3:
        return 3
    if clear_windows > 0:
        return 2
    return 1 if transient else 0


def assess_smile(
    frames: list[FeatureFrame], calibration: Calibration | None, config: RubricConfig = DEFAULT_RUBRIC
) -> dict:
    threshold = smile_threshold(calibration, config)
    windows: dict[str, dict] = {}
    valid_windows = clear_windows = 0
    transient = False
    for name, state in SMILE_WINDOWS.items():
        window_frames = [f for f in frames if f.interview_state == state]
        valid = [f for f in window_frames if f.is_valid(config) and f.smile is not None]
        coverage = _ratio(len(valid), len(window_frames))
        enough = len(valid) >= config.min_window_frames
        is_valid = enough and coverage is not None and coverage >= config.min_coverage
        runs = smile_runs(window_frames, threshold, config) if is_valid else []
        clear = any(run.duration_ms >= config.smile_min_duration_ms for run in runs)
        brief = bool(runs) and not clear
        windows[name] = {
            "valid": is_valid,
            "smile": clear,
            "brief_signal": brief,
            "valid_frames": len(valid),
            "total_frames": len(window_frames),
        }
        if is_valid:
            valid_windows += 1
            clear_windows += int(clear)
            transient = transient or brief
    result = {
        "status": STATUS_INSUFFICIENT,
        "level": None,
        "threshold": threshold,
        "calibrated": calibration is not None,
        "valid_windows": valid_windows,
        "clear_windows": clear_windows,
        "windows": windows,
    }
    if valid_windows < config.min_smile_windows:
        return result
    result.update(status=STATUS_SCORED, level=smile_level(valid_windows, clear_windows, transient))
    return result


def _insufficient_reason(frames: list[FeatureFrame], status: ClientStatus | None) -> str:
    answering = [f for f in frames if f.interview_state == STATE_CANDIDATE]
    if not answering:
        if status is not None and status.inference_error:
            return REASON_INFERENCE_UNAVAILABLE
        return REASON_CAMERA_MISSING
    return REASON_LOW_QUALITY


def _camera_quality(frames: list[FeatureFrame], config: RubricConfig) -> str:
    seen = [f for f in frames if f.face_visible]
    if not seen:
        return "unknown"
    good = sum(1 for f in seen if f.detection_quality >= config.min_detection_quality)
    return "good" if good / len(seen) >= config.min_coverage else "poor"


def _presence_status(frames: list[FeatureFrame], config: RubricConfig) -> str:
    """Whether a face was detected; not a claim that the candidate was away.

    Light, device and permission problems also hide the face (plan §2.1), so
    the low end is "not_detected", never "absent".
    """
    if not frames:
        return "unknown"
    share = sum(1 for f in frames if f.face_visible) / len(frames)
    if share >= config.min_coverage:
        return "present"
    return "intermittent" if share >= 0.3 else "not_detected"


def assess(
    frames: list[FeatureFrame],
    calibration: Calibration | None = None,
    status: ClientStatus | None = None,
    config: RubricConfig = DEFAULT_RUBRIC,
) -> dict:
    gaze = assess_gaze(frames, config)
    smile = assess_smile(frames, calibration, config)
    scored = gaze["status"] == STATUS_SCORED and smile["status"] == STATUS_SCORED
    score = (
        round(GAZE_WEIGHT * gaze["level"] / 4 + SMILE_WEIGHT * smile["level"] / 4, 1) if scored else None
    )
    valid_total = sum(1 for f in frames if f.is_valid(config))
    return {
        "schema_version": SCHEMA_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "model_version": MODEL_VERSION,
        "status": STATUS_SCORED if scored else STATUS_INSUFFICIENT,
        "reason": None if scored else _insufficient_reason(frames, status),
        "score": score,
        "gaze": gaze,
        "smile": smile,
        "frame_count": len(frames),
        "valid_frame_ratio": _ratio(valid_total, len(frames)),
        "camera_quality": _camera_quality(frames, config),
        "presence_status": _presence_status(frames, config),
        "events": derive_events(frames, calibration, config),
        "client": {
            "camera_enabled": status.camera_enabled if status else None,
            "inference_backend": status.inference_backend if status else None,
            "inference_error": status.inference_error if status else None,
            "dropped_frames": status.dropped_frames if status else 0,
            "scoring_paused_ms": status.scoring_paused_ms if status else 0,
        },
    }
