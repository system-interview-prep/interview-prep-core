"""Ordered, bounded frame buffer for one interview session."""

from __future__ import annotations

from src.modules.interviews.vision.contracts import FeatureFrame

# A 60-minute interview at the highest sampling rate (4 fps) is 14 400 frames.
DEFAULT_MAX_FRAMES = 20_000


class VisionSequenceBuffer:
    """Keeps frames in client-clock order; duplicates and late frames are dropped.

    LiveKit's reliable channel keeps order per sender, so an older timestamp
    only appears after a client clock reset or a replay; scoring it would
    corrupt run durations, so it is counted and dropped. When full, new frames
    are refused rather than evicting old ones: the opening window must survive.
    """

    def __init__(self, max_frames: int = DEFAULT_MAX_FRAMES) -> None:
        self._max_frames = max_frames
        self._frames: list[FeatureFrame] = []
        self.out_of_order = 0
        self.overflow = 0

    def extend(self, frames: list[FeatureFrame]) -> int:
        added = 0
        for frame in frames:
            if self._frames and frame.timestamp_ms <= self._frames[-1].timestamp_ms:
                self.out_of_order += 1
                continue
            if len(self._frames) >= self._max_frames:
                self.overflow += 1
                continue
            self._frames.append(frame)
            added += 1
        return added

    @property
    def frames(self) -> list[FeatureFrame]:
        return list(self._frames)

    def __len__(self) -> int:
        return len(self._frames)
