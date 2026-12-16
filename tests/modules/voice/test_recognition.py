from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.modules.interviews.realtime.stt import recognition
from src.modules.interviews.realtime.stt.provider import stt_provider_settings
from src.modules.interviews.realtime.config.tuning import voice_tuning


def test_assemblyai_factory_uses_shared_language_and_context(monkeypatch):
    constructor, options = Mock(), Mock(return_value={"prompt": "context-prompt"})
    monkeypatch.setattr(recognition.inference, "STT", constructor)
    monkeypatch.setattr(recognition, "assemblyai_stream_options", options)
    recognition.create_stt(stt_provider_settings({}), "vi", "Backend Developer")
    options.assert_called_once_with("vi", agent_context="Backend Developer")
    assert constructor.call_args.kwargs["extra_kwargs"] == {"prompt": "context-prompt"}


def test_qwen_factory_passes_all_settings_and_does_not_claim_context_support(monkeypatch):
    constructor, sink = Mock(), Mock()
    monkeypatch.setattr(recognition, "QwenStreamingSTT", constructor)
    settings = stt_provider_settings(
        {
            "LIVEKIT_STT_PROVIDER": "qwen",
            "QWEN_STT_BASE_URL": "http://qwen",
            "QWEN_STT_CHUNK_SIZE_SECONDS": "0.4",
            "LIVEKIT_STT_FALLBACK_PROVIDER": "off",
        }
    )
    recognition.create_stt(settings, "en", "Context is not supported by the demo", telemetry=sink)
    kwargs = constructor.call_args.kwargs
    assert kwargs["language"] == "en"
    assert kwargs["chunk_size_seconds"] == 0.4
    assert kwargs["endpoint_silence_seconds"] == settings.endpoint_silence_seconds
    assert kwargs["telemetry"] is sink
    assert "context" not in kwargs


def _qwen_with_fallback(**overrides):
    env = {"LIVEKIT_STT_PROVIDER": "qwen", "QWEN_STT_BASE_URL": "http://qwen"}
    env.update(overrides)
    return stt_provider_settings(env)


def test_qwen_is_wrapped_with_the_assemblyai_fallback(monkeypatch):
    qwen, assemblyai = Mock(), Mock()
    monkeypatch.setattr(recognition, "QwenStreamingSTT", Mock(return_value=qwen))
    monkeypatch.setattr(recognition.inference, "STT", Mock(return_value=assemblyai))
    adapter = Mock()
    fallback = Mock(return_value=adapter)
    monkeypatch.setattr(recognition.agent_stt, "FallbackAdapter", fallback)

    result = recognition.create_stt(
        _qwen_with_fallback(LIVEKIT_STT_FALLBACK_RETRY_INTERVAL="45"), "vi", "Backend Developer"
    )

    assert result is adapter
    # Qwen stays primary; AssemblyAI only takes over once Qwen fails.
    assert fallback.call_args.args[0] == [qwen, assemblyai]
    assert fallback.call_args.kwargs["retry_interval"] == 45
    assert fallback.call_args.kwargs["attempt_timeout"] == 10.0
    assert recognition.inference.STT.call_args.kwargs["model"] == "assemblyai/universal-3-5-pro"


def test_fallback_switch_is_reported_to_the_telemetry_sink(monkeypatch):
    monkeypatch.setattr(recognition, "QwenStreamingSTT", Mock())
    monkeypatch.setattr(recognition.inference, "STT", Mock())
    handlers = {}
    adapter = Mock()
    adapter.on = lambda event, callback: handlers.__setitem__(event, callback)
    monkeypatch.setattr(recognition.agent_stt, "FallbackAdapter", Mock(return_value=adapter))
    sink = Mock()

    recognition.create_stt(_qwen_with_fallback(), "vi", telemetry=sink)
    handlers["stt_availability_changed"](
        SimpleNamespace(stt=SimpleNamespace(provider="qwen"), available=False)
    )

    assert sink.call_args.args[0] == {
        "phase": "fallback",
        "stt_provider": "qwen",
        "available": False,
    }


def test_disabled_fallback_returns_the_bare_primary(monkeypatch):
    qwen = Mock()
    monkeypatch.setattr(recognition, "QwenStreamingSTT", Mock(return_value=qwen))
    fallback = Mock()
    monkeypatch.setattr(recognition.agent_stt, "FallbackAdapter", fallback)

    result = recognition.create_stt(_qwen_with_fallback(LIVEKIT_STT_FALLBACK_PROVIDER="off"), "vi")

    assert result is qwen
    fallback.assert_not_called()


@pytest.mark.parametrize("provider, detection, delay", [("qwen", "vad", 0), ("assemblyai", "stt", 0)])
def test_shared_vad_and_endpointing_do_not_depend_on_test_mode(monkeypatch, provider, detection, delay):
    vad = Mock()
    monkeypatch.setattr(recognition.inference, "VAD", vad)
    tuning = voice_tuning({})
    options = recognition.recognition_options(SimpleNamespace(provider=provider), tuning)
    assert options["turn_handling"]["turn_detection"] == detection
    # The 0.8 s Qwen used to get here was a second silence wait after its final
    # transcript, on top of the answer window's (critical-path profile, 2026-11-26).
    assert options["turn_handling"]["endpointing"]["min_delay"] == delay
    if provider == "qwen":
        # LiveKit waits this long for a Qwen final that arrives 1.25-1.7 s after speech end.
        assert options["turn_handling"]["endpointing"]["max_delay"] >= recognition.QWEN_ENDPOINT_MAX_DELAY_SECONDS
    else:
        assert options["turn_handling"]["endpointing"]["max_delay"] == tuning.endpoint_max_delay
    assert vad.call_args.kwargs["activation_threshold"] == tuning.vad_activation_threshold
    assert options["llm"] is None


def test_test_room_binds_the_expected_admin_and_allows_explicit_final_drain():
    options = recognition.recognition_room_options(
        voice_tuning({"VOICE_LAB_NOISE_CANCELLATION": "off"}), participant_identity="admin-1"
    )
    assert options.participant_identity == "admin-1"
    assert options.close_on_disconnect is False
    assert options.audio_input.auto_gain_control is True
