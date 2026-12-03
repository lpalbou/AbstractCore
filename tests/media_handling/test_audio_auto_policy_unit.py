"""`audio_policy='auto'` for a model the registry says hears, on a provider with no audio route
(re-check N6, 2026-12-01).

34 registry entries hear (Gemma 4, gemma3n, LFM3-Audio/Omni...), but no AbstractCore provider carries
an audio attachment to a model (Ollama, LM Studio and the GGUF lane have no audio transport; the MLX
native lane takes image frames). Under `auto` the native path was chosen anyway because the model
hears, and the request was refused ("needs a route that carries audio") although speech-to-text was
configured. Now `auto` takes the native path only when the provider carries audio
(`BaseProvider._carries_native_audio`), otherwise the configured speech-to-text; without one, the
error names the settings that serve the request. No model, no network.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from abstractcore.core.types import GenerateResponse
from abstractcore.exceptions import UnsupportedFeatureError
from tests.provider_stubs import StaticProvider

MODEL = "gemma-4-e4b-it"  # the registry says it hears


class _Hearing(StaticProvider):
    seen = []

    def _generate_internal(self, prompt, messages=None, system_prompt=None, tools=None, media=None, stream=False,
                           response_model=None, execute_tools=None, media_metadata=None, **kwargs):
        type(self).seen.append({"prompt": prompt, "kinds": [getattr(m.media_type, "value", None) for m in (media or [])]})
        return GenerateResponse(content="ok", model=self.model, finish_reason="stop")


class _HearingWithSTT(_Hearing):
    @property
    def audio(self):
        return _FakeSTT()


class _FakeSTT:
    backend_id = "fake-stt"

    def transcribe(self, audio, language=None, **kw):
        return "turn the lights off"


def _voice(tmp_path: Path) -> str:
    f = tmp_path / "voice.wav"
    f.write_bytes(b"RIFF$\x00\x00\x00WAVEfmt " + b"\x00" * 32)
    return str(f)


def test_the_model_hears_and_speech_to_text_serves_the_request(tmp_path):
    p = _HearingWithSTT(MODEL)
    assert p.model_capabilities.get("audio_support") is True
    p._abstractcore_capability_defaults = {"input.voice": {"provider": "fake", "model": "stt"}}
    _Hearing.seen.clear()
    r = p.generate("What is said?", media=[_voice(tmp_path)], audio_policy="auto")
    assert r.content == "ok"
    assert _Hearing.seen[-1]["kinds"] == [] and "turn the lights off" in _Hearing.seen[-1]["prompt"]


def test_without_speech_to_text_the_error_names_the_settings(tmp_path):
    p = _Hearing(MODEL)
    p._abstractcore_capability_defaults = {"input.voice": {"source": "not_configured"}}
    with pytest.raises(UnsupportedFeatureError) as e:
        p.generate("What is said?", media=[_voice(tmp_path)], audio_policy="auto")
    message = str(e.value)
    assert "has no route that carries audio" in message
    assert "input.voice" in message and "audio_policy='speech_to_text'" in message
