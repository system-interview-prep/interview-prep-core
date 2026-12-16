"""Environment parsing for LiveKit speech-to-text provider selection."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class STTProviderSettings:
    provider: str
    model: str
    base_url: str | None = None
    chunk_size_seconds: float = 1.0
    endpoint_silence_seconds: float = 0.8
    silence_rms_threshold: float = 0.008
    #: Provider used when the primary one fails mid-session. Empty disables the
    #: fallback, which means an outage of the primary ends the interview.
    fallback_provider: str = ""
    fallback_model: str = ""
    #: How long one provider may stall before the adapter moves to the next.
    fallback_attempt_timeout: float = 10.0
    #: How long to wait before probing a provider that was marked unavailable.
    fallback_retry_interval: float = 30.0


_DISABLED_FALLBACK = {"", "off", "none", "disabled", "0", "false"}


def _fallback_settings(values: Mapping[str, str], primary: str) -> dict:
    """Parse the secondary provider used when ``primary`` fails mid-session."""
    default = "assemblyai" if primary == "qwen" else ""
    provider = values.get("LIVEKIT_STT_FALLBACK_PROVIDER", default).strip().lower()
    if provider in _DISABLED_FALLBACK:
        return {}
    if provider == primary:
        raise ValueError("LIVEKIT_STT_FALLBACK_PROVIDER must differ from LIVEKIT_STT_PROVIDER")
    if provider != "assemblyai":
        # Qwen is self-hosted: a second Qwen would share the outage, and no
        # other adapter exists. Only AssemblyAI can stand in.
        raise ValueError("LIVEKIT_STT_FALLBACK_PROVIDER must be 'assemblyai' or empty")

    model = values.get("LIVEKIT_STT_FALLBACK_MODEL", "assemblyai/universal-3-5-pro").strip()
    if not model.startswith("assemblyai/"):
        raise ValueError("LIVEKIT_STT_FALLBACK_MODEL must be an AssemblyAI model")

    try:
        attempt_timeout = float(values.get("LIVEKIT_STT_FALLBACK_ATTEMPT_TIMEOUT", "10.0"))
    except ValueError as error:
        raise ValueError(
            "LIVEKIT_STT_FALLBACK_ATTEMPT_TIMEOUT must be between 2 and 60 seconds"
        ) from error
    if not 2 <= attempt_timeout <= 60:
        raise ValueError("LIVEKIT_STT_FALLBACK_ATTEMPT_TIMEOUT must be between 2 and 60 seconds")

    try:
        retry_interval = float(values.get("LIVEKIT_STT_FALLBACK_RETRY_INTERVAL", "30.0"))
    except ValueError as error:
        raise ValueError(
            "LIVEKIT_STT_FALLBACK_RETRY_INTERVAL must be between 5 and 600 seconds"
        ) from error
    if not 5 <= retry_interval <= 600:
        raise ValueError("LIVEKIT_STT_FALLBACK_RETRY_INTERVAL must be between 5 and 600 seconds")

    return {
        "fallback_provider": provider,
        "fallback_model": model,
        "fallback_attempt_timeout": attempt_timeout,
        "fallback_retry_interval": retry_interval,
    }


def stt_provider_settings(env: Mapping[str, str] | None = None) -> STTProviderSettings:
    """Return validated STT settings without exposing credentials in errors."""
    values = os.environ if env is None else env
    provider = values.get("LIVEKIT_STT_PROVIDER", "assemblyai").strip().lower()

    if provider == "assemblyai":
        model = values.get("LIVEKIT_STT_MODEL", "assemblyai/universal-3-5-pro").strip()
        if not model.startswith("assemblyai/"):
            raise ValueError(
                "LIVEKIT_STT_MODEL must be an AssemblyAI model when LIVEKIT_STT_PROVIDER=assemblyai"
            )
        # AssemblyAI is already the stand-in; there is nothing further to fall
        # back to, so an explicit fallback here is still parsed and rejected.
        return STTProviderSettings(provider=provider, model=model, **_fallback_settings(values, provider))

    if provider == "qwen":
        base_url = values.get("QWEN_STT_BASE_URL", "").strip().rstrip("/")
        if not base_url:
            raise ValueError("QWEN_STT_BASE_URL is required when LIVEKIT_STT_PROVIDER=qwen")
        if base_url.endswith("/v1"):
            raise ValueError("QWEN_STT_BASE_URL must be the streaming server root, without /v1")
        model = values.get("QWEN_STT_MODEL", "Qwen/Qwen3-ASR-1.7B").strip()
        if not model:
            raise ValueError("QWEN_STT_MODEL cannot be empty")
        try:
            chunk_size_seconds = float(values.get("QWEN_STT_CHUNK_SIZE_SECONDS", "1.0"))
        except ValueError as error:
            raise ValueError("QWEN_STT_CHUNK_SIZE_SECONDS must be between 0.2 and 5 seconds") from error
        if not 0.2 <= chunk_size_seconds <= 5:
            raise ValueError("QWEN_STT_CHUNK_SIZE_SECONDS must be between 0.2 and 5 seconds")
        try:
            endpoint_silence_seconds = float(values.get("QWEN_STT_ENDPOINT_SILENCE_SECONDS", "0.8"))
        except ValueError as error:
            raise ValueError("QWEN_STT_ENDPOINT_SILENCE_SECONDS must be between 0.3 and 3 seconds") from error
        if not 0.3 <= endpoint_silence_seconds <= 3:
            raise ValueError("QWEN_STT_ENDPOINT_SILENCE_SECONDS must be between 0.3 and 3 seconds")
        try:
            silence_rms_threshold = float(values.get("QWEN_STT_SILENCE_RMS_THRESHOLD", "0.008"))
        except ValueError as error:
            raise ValueError("QWEN_STT_SILENCE_RMS_THRESHOLD must be between 0.001 and 0.05") from error
        if not 0.001 <= silence_rms_threshold <= 0.05:
            raise ValueError("QWEN_STT_SILENCE_RMS_THRESHOLD must be between 0.001 and 0.05")
        return STTProviderSettings(
            provider=provider,
            model=model,
            base_url=base_url,
            chunk_size_seconds=chunk_size_seconds,
            endpoint_silence_seconds=endpoint_silence_seconds,
            silence_rms_threshold=silence_rms_threshold,
            **_fallback_settings(values, provider),
        )

    raise ValueError("LIVEKIT_STT_PROVIDER must be 'assemblyai' or 'qwen'")
