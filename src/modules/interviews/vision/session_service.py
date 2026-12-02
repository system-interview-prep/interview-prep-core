"""Per-session lifecycle of camera feedback inside the voice worker.

The worker's ``data_received`` handler calls :meth:`handle_message`, which
only parses and buffers (no scoring, no I/O), so the audio path never waits on
vision. A background task posts the current summary to Core when new frames
arrived, and :meth:`aclose` posts the final one when the room shuts down. A
failing post is logged and retried on the next tick; it never raises into the
voice session.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable

from src.modules.interviews.vision import causal_tcn
from src.modules.interviews.vision.confidence_rubric import assess
from src.modules.interviews.vision.contracts import DEFAULT_RUBRIC, Calibration, ClientStatus, RubricConfig
from src.modules.interviews.vision.ingest import parse_message
from src.modules.interviews.vision.sequence_buffer import VisionSequenceBuffer

logger = logging.getLogger(__name__)

Poster = Callable[[dict], Awaitable[None]]


class VisionSessionService:
    def __init__(
        self,
        *,
        poster: Poster | None = None,
        flush_interval: float = 15.0,
        config: RubricConfig = DEFAULT_RUBRIC,
        buffer: VisionSequenceBuffer | None = None,
    ) -> None:
        self._poster = poster
        self._flush_interval = max(1.0, flush_interval)
        self._config = config
        self._buffer = buffer or VisionSequenceBuffer()
        self._calibration: Calibration | None = None
        self._status: ClientStatus | None = None
        self._dirty = False
        self._closed = False
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self.rejected_messages = 0
        self.rejected_frames = 0

    def handle_message(self, data: bytes) -> bool:
        if self._closed:
            return False
        parsed = parse_message(data)
        if parsed is None:
            self.rejected_messages += 1
            return False
        self.rejected_frames += parsed.rejected_frames
        if parsed.calibration is not None:
            self._calibration = parsed.calibration
            self._dirty = True
        if parsed.status is not None:
            self._status = parsed.status
            self._dirty = True
        if parsed.frames and self._buffer.extend(parsed.frames):
            self._dirty = True
        return True

    def assessment(self) -> dict:
        frames = causal_tcn.smooth(self._buffer.frames)
        result = assess(frames, self._calibration, self._status, self._config)
        result["ingest"] = {
            "rejected_messages": self.rejected_messages,
            "rejected_frames": self.rejected_frames,
            "out_of_order_frames": self._buffer.out_of_order,
            "overflow_frames": self._buffer.overflow,
        }
        return result

    async def flush(self, *, force: bool = False) -> bool:
        """Post the summary if anything changed (or ``force``). True when posted."""
        if self._poster is None:
            return False
        async with self._lock:
            if not (self._dirty or force):
                return False
            if not self._dirty and len(self._buffer) == 0 and self._status is None:
                return False
            self._dirty = False
            try:
                # Off the event loop: a long session's scoring pass must not
                # delay the audio that shares this loop.
                summary = await asyncio.to_thread(self.assessment)
                await self._poster(summary)
            except Exception as exc:  # noqa: BLE001 - never fail the voice session over feedback
                self._dirty = True
                logger.warning("Vision summary post failed", extra={"error_type": type(exc).__name__})
                return False
            return True

    def start(self) -> None:
        if self._task is None and self._poster is not None:
            self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while not self._closed:
            await asyncio.sleep(self._flush_interval)
            await self.flush()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        await self.flush()
