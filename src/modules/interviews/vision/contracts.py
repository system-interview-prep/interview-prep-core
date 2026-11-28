"""Payloads, enums and rubric constants for camera presentation feedback.

The wire format (browser -> voice worker, topic ``intervia.vision.features``)::

    {"type": "vision.features", "schema_version": 1,
     "frames": [{"timestamp_ms": 0, "face_visible": true, "detection_quality": 0.9,
                 "head_yaw": 3.1, "head_pitch": -2.0, "gaze_camera_score": 0.8,
                 "smile_left": 0.1, "smile_right": 0.12,
                 "interview_state": "candidate_speaking", "turn_id": "..."}],
     "status": {"camera_enabled": true, "inference_backend": "gpu",
                "inference_error": null, "dropped_frames": 0, "scoring_paused_ms": 0}}

    {"type": "vision.calibration", "schema_version": 1,
     "smile_baseline": 0.04, "smile_spread": 0.02}

``timestamp_ms`` is a monotonic client clock (ms since the vision runtime
started); only ordering and durations are read from it. No landmark list,
face embedding, image, video or transcript is accepted.
"""

from __future__ import annotations

from dataclasses import dataclass

SCHEMA_VERSION = 1
RUBRIC_VERSION = "camera-confidence-v1"
# No temporal model is trained yet (plan phase C); events come from fixed rules.
MODEL_VERSION = "rules-v1"
FEATURE_TOPIC = "intervia.vision.features"

STATE_CANDIDATE = "candidate_speaking"
STATE_ASSISTANT = "assistant_speaking"
STATE_OPENING = "opening"
STATE_CLOSING = "closing"
STATE_IDLE = "idle"
INTERVIEW_STATES = frozenset({STATE_CANDIDATE, STATE_ASSISTANT, STATE_OPENING, STATE_CLOSING, STATE_IDLE})

# The three smile windows of rubric 2.3, keyed by the frame state that feeds them.
SMILE_WINDOWS: dict[str, str] = {
    "opening": STATE_OPENING,
    "listening": STATE_ASSISTANT,
    "closing": STATE_CLOSING,
}

STATUS_SCORED = "scored"
STATUS_INSUFFICIENT = "insufficient_data"
REASON_CAMERA_MISSING = "camera_missing"
REASON_LOW_QUALITY = "low_quality"
REASON_INFERENCE_UNAVAILABLE = "inference_unavailable"
INSUFFICIENT_REASONS = frozenset({REASON_CAMERA_MISSING, REASON_LOW_QUALITY, REASON_INFERENCE_UNAVAILABLE})


@dataclass(frozen=True, slots=True)
class RubricConfig:
    """Starting values from the plan; to be tuned after the consented pilot (phase A)."""

    # A frame counts as a valid face frame from this detection quality up.
    min_detection_quality: float = 0.5
    # §2.1: score only when >= 80% of frames in the scored windows are valid.
    min_coverage: float = 0.8
    # Valid answering frames needed before gaze is scored (~7-10 s at 2-3 fps).
    min_gaze_frames: int = 20
    # §2.2: a frame "faces the camera" from this calibrated gaze score up.
    gaze_toward_threshold: float = 0.5
    # §2.2 table: (minimum ratio, level), checked in order.
    gaze_levels: tuple[tuple[float, int], ...] = ((0.70, 4), (0.55, 3), (0.35, 2), (0.15, 1))
    # §2.3: a smile event lasts at least 0.5 s above the calibrated threshold.
    smile_min_duration_ms: int = 500
    # Consecutive frames further apart than this do not form one continuous run.
    max_frame_gap_ms: int = 1500
    # Threshold = neutral baseline + max(margin, 3 * spread), clamped.
    smile_margin: float = 0.2
    smile_threshold_floor: float = 0.3
    smile_threshold_ceiling: float = 0.85
    default_smile_baseline: float = 0.05
    # A smile window needs this many valid frames (and min_coverage) to count.
    min_window_frames: int = 3
    # §2.3: with fewer valid windows the smile component is insufficient.
    min_smile_windows: int = 2
    # §2.1: continuous face loss that is reported as an event.
    face_missing_event_ms: int = 5000
    # A per-answer gaze ratio needs this many valid frames.
    min_turn_gaze_frames: int = 5
    max_events: int = 60


DEFAULT_RUBRIC = RubricConfig()


@dataclass(frozen=True, slots=True)
class FeatureFrame:
    timestamp_ms: int
    face_visible: bool
    detection_quality: float
    interview_state: str
    head_yaw: float | None = None
    head_pitch: float | None = None
    gaze_camera_score: float | None = None
    smile_left: float | None = None
    smile_right: float | None = None
    turn_id: str | None = None

    def is_valid(self, config: RubricConfig = DEFAULT_RUBRIC) -> bool:
        return self.face_visible and self.detection_quality >= config.min_detection_quality

    @property
    def smile(self) -> float | None:
        if self.smile_left is None or self.smile_right is None:
            return None
        return (self.smile_left + self.smile_right) / 2


@dataclass(frozen=True, slots=True)
class Calibration:
    """Neutral-expression smile level measured on the candidate during preflight."""

    smile_baseline: float
    smile_spread: float = 0.0


@dataclass(slots=True)
class ClientStatus:
    camera_enabled: bool | None = None
    inference_backend: str | None = None
    inference_error: str | None = None
    dropped_frames: int = 0
    scoring_paused_ms: int = 0
