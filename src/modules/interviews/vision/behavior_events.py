"""Observable events derived from the frame sequence.

Only what a viewer could see is named: a face that is not detected, a smile
signal, the share of answering time the gaze was near the camera. No event
infers a mental state (no "anxious", "dishonest"), and looking away while
thinking is not an event at all (plan §2.2).
"""

from __future__ import annotations

from dataclasses import dataclass

from src.modules.interviews.vision.contracts import (
    DEFAULT_RUBRIC,
    MODEL_VERSION,
    SMILE_WINDOWS,
    STATE_CANDIDATE,
    Calibration,
    FeatureFrame,
    RubricConfig,
)


@dataclass(frozen=True, slots=True)
class SmileRun:
    start_ms: int
    end_ms: int
    frames: int
    peak: float

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


def smile_threshold(calibration: Calibration | None, config: RubricConfig = DEFAULT_RUBRIC) -> float:
    """The candidate's own neutral level plus a margin (plan §2.3)."""
    baseline = calibration.smile_baseline if calibration else config.default_smile_baseline
    spread = calibration.smile_spread if calibration else 0.0
    raw = baseline + max(config.smile_margin, 3 * spread)
    return round(min(config.smile_threshold_ceiling, max(config.smile_threshold_floor, raw)), 4)


def smile_runs(
    frames: list[FeatureFrame], threshold: float, config: RubricConfig = DEFAULT_RUBRIC
) -> list[SmileRun]:
    """Runs of consecutive valid frames above ``threshold``.

    An invalid frame, a frame below the threshold or a gap longer than
    ``max_frame_gap_ms`` ends a run. A single frame is a run of duration 0:
    a signal, but not an event.
    """
    runs: list[SmileRun] = []
    start: FeatureFrame | None = None
    last: FeatureFrame | None = None
    count = 0
    peak = 0.0

    def close() -> None:
        if start is not None and last is not None:
            runs.append(SmileRun(start.timestamp_ms, last.timestamp_ms, count, round(peak, 4)))

    for frame in frames:
        smile = frame.smile
        above = frame.is_valid(config) and smile is not None and smile >= threshold
        continuous = last is not None and frame.timestamp_ms - last.timestamp_ms <= config.max_frame_gap_ms
        if above and start is not None and continuous:
            last = frame
            count += 1
            peak = max(peak, smile)
            continue
        close()
        start = last = None
        count = 0
        peak = 0.0
        if above:
            start = last = frame
            count = 1
            peak = smile
    close()
    return runs


def _event(kind: str, start_ms: int, end_ms: int, confidence: float, evidence: int, **extra) -> dict:
    return {
        "type": kind,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "confidence": round(confidence, 3),
        "evidence_count": evidence,
        "model_version": MODEL_VERSION,
        **extra,
    }


def face_missing_events(frames: list[FeatureFrame], config: RubricConfig = DEFAULT_RUBRIC) -> list[dict]:
    """Continuous stretches without a detected face, from ``face_missing_event_ms`` on.

    The stretch ends at the next frame that sees a face (or the last frame).
    A gap in the frame stream itself (camera off, paused scoring) is not
    counted as a missing face: nothing was measured.
    """
    events: list[dict] = []
    start: FeatureFrame | None = None
    last: FeatureFrame | None = None
    count = 0

    def close(end_ms: int) -> None:
        if start is not None and end_ms - start.timestamp_ms >= config.face_missing_event_ms:
            events.append(_event("face_missing", start.timestamp_ms, end_ms, 1.0, count))

    for frame in frames:
        gap = last is not None and frame.timestamp_ms - last.timestamp_ms > config.max_frame_gap_ms
        if gap and start is not None:
            close(last.timestamp_ms)
            start = None
            count = 0
        if not frame.face_visible:
            if start is None:
                start = frame
                count = 0
            count += 1
        elif start is not None:
            close(frame.timestamp_ms)
            start = None
            count = 0
        last = frame
    if start is not None and last is not None:
        close(last.timestamp_ms)
    return events


def smile_events(
    frames: list[FeatureFrame], calibration: Calibration | None, config: RubricConfig = DEFAULT_RUBRIC
) -> list[dict]:
    threshold = smile_threshold(calibration, config)
    events: list[dict] = []
    for window, state in SMILE_WINDOWS.items():
        window_frames = [f for f in frames if f.interview_state == state]
        for run in smile_runs(window_frames, threshold, config):
            if run.duration_ms >= config.smile_min_duration_ms:
                events.append(
                    _event("smile_detected", run.start_ms, run.end_ms, run.peak, run.frames, window=window)
                )
    return sorted(events, key=lambda e: e["start_ms"])


def gaze_turn_events(frames: list[FeatureFrame], config: RubricConfig = DEFAULT_RUBRIC) -> list[dict]:
    """One gaze ratio per answer (frames that carry the same ``turn_id``)."""
    by_turn: dict[str, list[FeatureFrame]] = {}
    for frame in frames:
        if frame.interview_state == STATE_CANDIDATE and frame.turn_id:
            by_turn.setdefault(frame.turn_id, []).append(frame)
    events: list[dict] = []
    for turn_id, turn_frames in by_turn.items():
        valid = [f for f in turn_frames if f.is_valid(config) and f.gaze_camera_score is not None]
        if len(valid) < config.min_turn_gaze_frames:
            continue
        toward = sum(1 for f in valid if f.gaze_camera_score >= config.gaze_toward_threshold)
        events.append(
            _event(
                "gaze_toward_camera_ratio",
                turn_frames[0].timestamp_ms,
                turn_frames[-1].timestamp_ms,
                len(valid) / len(turn_frames),
                len(valid),
                turn_id=turn_id,
                value=round(toward / len(valid), 4),
            )
        )
    return sorted(events, key=lambda e: e["start_ms"])


def derive_events(
    frames: list[FeatureFrame], calibration: Calibration | None, config: RubricConfig = DEFAULT_RUBRIC
) -> list[dict]:
    """All events in time order, capped so the stored summary stays small.

    Gaze ratios (one per answer) are kept first; the remaining room is shared
    by the earliest face-missing and smile events.
    """
    gaze = gaze_turn_events(frames, config)[: config.max_events]
    room = config.max_events - len(gaze)
    others = sorted(face_missing_events(frames, config) + smile_events(frames, calibration, config),
                    key=lambda e: e["start_ms"])[: max(0, room)]
    return sorted(gaze + others, key=lambda e: (e["start_ms"], e["type"]))
