"""Placeholder for the causal TCN of plan phase C.

No model is trained yet: there is no consented, labelled practice data. Events
and the rubric therefore run on fixed, documented rules (``MODEL_VERSION =
"rules-v1"``). When a model exists, its weights come from a versioned model
registry (never the source tree) and this module only loads and runs it on CPU
with a bounded thread count; nothing outside this file should change.
"""

from __future__ import annotations

from src.modules.interviews.vision.contracts import MODEL_VERSION, FeatureFrame


def model_version() -> str:
    return MODEL_VERSION


def smooth(frames: list[FeatureFrame]) -> list[FeatureFrame]:
    """Identity until a trained model replaces the rules-based path."""
    return frames
