"""Camera presentation feedback for practice interviews (VISION_CONFIDENCE_IMPLEMENTATION_PLAN.md).

The browser runs MediaPipe on the local camera track and sends normalized
per-frame features (never images, landmarks or embeddings) on the LiveKit
topic ``intervia.vision.features``. The voice worker buffers them per session
(``session_service``), derives observable events (``behavior_events``) and
scores the camera rubric v1 (``confidence_rubric``); Core stores the compact
summary next to the session (``repository``) and returns it beside the answer
report. The camera score never changes the content score.
"""
