"""An attachment is never dropped in silence (2026-11-30).

Before: the OpenAI-compatible lane caught any error while encoding media, logged a
warning and sent the text alone (finding: an audio file for LM Studio raised
"Unsupported media type for OpenAI: AUDIO" and the IMAGE beside it vanished too); the
Anthropic and Ollama lanes did the same; the GGUF lane built image markers with no pixels
behind them (no projector is loaded) and also sent the text alone on any error; the
transformers text lane kept only the text of an image-bearing message; the shared media
reader skipped files it could not read; the local text embedder wrote an audio file's path
into the prompt. Each now raises an error that names the model, the route and the kind of
attachment. No model, no network: every provider's client is a stub that fails the test if
it is called.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from abstractcore.exceptions import UnsupportedFeatureError
from abstractcore.media.types import ContentFormat, MediaContent, MediaType


def _audio(tmp_path: Path) -> MediaContent:
    f = tmp_path / "question.wav"
    f.write_bytes(b"RIFF....WAVEfmt ")
    return MediaContent(media_type=MediaType.AUDIO, content=str(f), content_format=ContentFormat.FILE_PATH,
                        mime_type="audio/wav", file_path=str(f), metadata={"file_name": "question.wav"})


def _image(tmp_path: Path) -> MediaContent:
    from PIL import Image

    f = tmp_path / "sign.png"
    Image.new("RGB", (8, 8), "white").save(f)
    return MediaContent(media_type=MediaType.IMAGE, content=str(f), content_format=ContentFormat.FILE_PATH,
                        mime_type="image/png", file_path=str(f), metadata={"file_name": "sign.png"})


class _Boom:
    """A media handler whose encoding fails, as OpenAIMediaHandler does for audio."""

    def __init__(self, *a, **k):
        pass

    def create_multimodal_message(self, *a, **k):
        raise RuntimeError("Unsupported media type for this API: MediaType.AUDIO")


def _no_network(*a, **k):
    raise AssertionError("the request was sent although its attachment could not be delivered")


def _assert_named(err: Exception, model: str, *, route: str, kind: str):
    msg = str(err)
    assert model in msg and route in msg and kind in msg and "not sent without it" in msg, msg


def test_openai_compatible_refuses_instead_of_sending_text_alone(tmp_path, monkeypatch):
    from abstractcore.providers.openai_compatible_provider import OpenAICompatibleProvider

    p = OpenAICompatibleProvider(model="lfm3-omni-2b", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(p, "_get_media_handler_for_model", lambda model: _Boom())
    monkeypatch.setattr(p, "_process_media_content", lambda media, **k: list(media))
    monkeypatch.setattr(p.client, "post", _no_network)
    with pytest.raises(UnsupportedFeatureError) as e:
        p._generate_internal("What is said here?", media=[_audio(tmp_path), _image(tmp_path)])
    _assert_named(e.value, "lfm3-omni-2b", route="OpenAI-compatible chat API", kind="audio 'question.wav'")
    assert "image 'sign.png'" in str(e.value)


def test_openai_compatible_async_refuses_too(tmp_path, monkeypatch):
    from abstractcore.providers.openai_compatible_provider import OpenAICompatibleProvider

    p = OpenAICompatibleProvider(model="lfm3-omni-2b", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(p, "_get_media_handler_for_model", lambda model: _Boom())
    monkeypatch.setattr(p, "_process_media_content", lambda media, **k: list(media))

    async def run():
        out = await p._agenerate_internal("What is said here?", None, None, None, [_audio(tmp_path)], False, None)
        if hasattr(out, "__aiter__"):
            async for _ in out:
                pass

    with pytest.raises(UnsupportedFeatureError) as e:
        asyncio.run(run())
    _assert_named(e.value, "lfm3-omni-2b", route="OpenAI-compatible chat API", kind="audio")


def test_ollama_refuses_instead_of_sending_text_alone(tmp_path, monkeypatch):
    from abstractcore.media import handlers
    from abstractcore.providers.ollama_provider import OllamaProvider

    p = OllamaProvider(model="qwen3-vl:4b", base_url="http://127.0.0.1:9")
    monkeypatch.setattr(handlers, "LocalMediaHandler", _Boom)
    monkeypatch.setattr(p, "_process_media_content", lambda media, **k: list(media))
    monkeypatch.setattr(p.client, "post", _no_network)
    with pytest.raises(UnsupportedFeatureError) as e:
        p._generate_internal("Describe it.", media=[_image(tmp_path)])
    _assert_named(e.value, "qwen3-vl:4b", route="Ollama chat API", kind="image 'sign.png'")


def test_anthropic_refuses_instead_of_sending_text_alone(tmp_path, monkeypatch):
    pytest.importorskip("anthropic")
    from abstractcore.media import handlers
    from abstractcore.providers.anthropic_provider import AnthropicProvider

    p = AnthropicProvider(model="claude-haiku-4-5", api_key="test-key-not-used")
    monkeypatch.setattr(handlers, "AnthropicMediaHandler", _Boom)
    monkeypatch.setattr(p, "_process_media_content", lambda media, **k: list(media))
    monkeypatch.setattr(p.client.messages, "create", _no_network)
    with pytest.raises(UnsupportedFeatureError) as e:
        p._generate_internal("Describe it.", media=[_image(tmp_path)])
    _assert_named(e.value, "claude-haiku-4-5", route="Anthropic messages API", kind="image")


class _FakeLlama:
    chat_format = "chat_template.default"
    metadata = {}

    def __bool__(self):
        return True

    def create_chat_completion(self, **k):
        _no_network()


def _gguf(model: str):
    from abstractcore.architectures import detect_architecture, get_architecture_format, get_model_capabilities
    from abstractcore.providers.huggingface_provider import HuggingFaceProvider
    from abstractcore.tools import UniversalToolHandler
    import logging

    p = HuggingFaceProvider.__new__(HuggingFaceProvider)
    p.model = model
    p.model_type = "gguf"
    p.logger = logging.getLogger("test")
    p.__dict__["_llm_own"] = _FakeLlama()
    p.tool_handler = UniversalToolHandler(model)
    p.architecture = detect_architecture(model)
    p.architecture_config = get_architecture_format(p.architecture)
    p.model_capabilities = get_model_capabilities(model)
    return p


def test_gguf_refuses_an_image_it_has_no_projector_for(tmp_path):
    """A sighted GGUF got `{"type": "image"}` parts the template rendered as markers with
    nothing behind them: the model was told a picture was there and never saw it."""
    p = _gguf("LiquidAI/LFM3-VL-2B-GGUF")
    with pytest.raises(UnsupportedFeatureError) as e:
        p._generate_gguf("What does the sign say?", media=[_image(tmp_path)])
    _assert_named(e.value, "LiquidAI/LFM3-VL-2B-GGUF", route="GGUF through llama-cpp-python", kind="image 'sign.png'")


def test_gguf_refuses_audio_for_any_model(tmp_path):
    p = _gguf("LiquidAI/LFM3-1.7B-GGUF")
    with pytest.raises(UnsupportedFeatureError) as e:
        p._generate_gguf("What is said?", media=[_audio(tmp_path)])
    _assert_named(e.value, "LiquidAI/LFM3-1.7B-GGUF", route="GGUF through llama-cpp-python", kind="audio")


def test_local_text_embedding_never_writes_an_audio_path_as_content(tmp_path):
    from abstractcore.media.base import UnsupportedMediaTypeError
    from abstractcore.media.handlers import LocalMediaHandler

    h = LocalMediaHandler("huggingface", None, model_name="LiquidAI/LFM3-1.7B")
    with pytest.raises(UnsupportedMediaTypeError, match="audio attachment 'question.wav'") as e:
        h.create_multimodal_message("What is said?", [_audio(tmp_path)])
    assert "audio_policy='speech_to_text'" in str(e.value)  # what to do next (re-check N12)


def test_an_unreadable_attachment_is_an_error_not_a_skip(tmp_path):
    from abstractcore.providers.openai_compatible_provider import OpenAICompatibleProvider

    p = OpenAICompatibleProvider(model="some-model", base_url="http://127.0.0.1:9/v1")
    with pytest.raises(UnsupportedFeatureError) as e:
        p._process_media_content([str(tmp_path / "missing.png")])
    assert "missing.png" in str(e.value) and "some-model" in str(e.value)


def test_ollama_plain_prompt_with_media_uses_the_route_that_carries_it(tmp_path, monkeypatch):
    """Without tools, messages or thinking, Ollama used `/api/generate`, which never sends
    attachments: the picture was ignored without a word."""
    from abstractcore.providers.ollama_provider import OllamaProvider

    p = OllamaProvider(model="qwen3-vl:4b", base_url="http://127.0.0.1:9")
    seen = {}

    def fake_single(endpoint, payload, *a, **k):
        seen["endpoint"], seen["payload"] = endpoint, payload
        from abstractcore.core.types import GenerateResponse

        return GenerateResponse(content="ok", model="qwen3-vl:4b")

    monkeypatch.setattr(p, "_single_generate", fake_single)
    media = p._process_media_content([str(_image(tmp_path).file_path)])
    p._generate_internal("Describe it.", media=media)
    assert seen["endpoint"] == "/api/chat"
    assert any(m.get("images") for m in seen["payload"]["messages"]), seen["payload"]


def test_a_vision_message_that_cannot_carry_an_attachment_raises(tmp_path):
    """Ollama's message format carries base64 images only: a file-path image (or a
    document beside a picture) used to be left out with a warning in the log."""
    from abstractcore.architectures import get_model_capabilities
    from abstractcore.media.base import MediaProcessingError
    from abstractcore.media.handlers import LocalMediaHandler
    h = LocalMediaHandler("ollama", get_model_capabilities("qwen3-vl:4b"), model_name="qwen3-vl:4b")
    with pytest.raises(MediaProcessingError, match="image 'sign.png' \\(file_path\\)"):
        h.create_multimodal_message("Describe it.", [_image(tmp_path)])


# --- Streamed requests refuse at the call, before any iteration (review 2nd pass, 2026-12-01) ---
# Core's server prepares a streamed request by calling the provider before the response starts, so a
# refusal must be raised by the `generate(..., stream=True)` call itself, never at the first `next()`.


def test_openai_compatible_stream_refuses_at_the_call(tmp_path, monkeypatch):
    from abstractcore.providers.openai_compatible_provider import OpenAICompatibleProvider

    p = OpenAICompatibleProvider(model="lfm3-omni-2b", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(p, "_get_media_handler_for_model", lambda model: _Boom())
    monkeypatch.setattr(p, "_process_media_content", lambda media, *a, **k: list(media))
    monkeypatch.setattr(p.client, "post", _no_network)
    monkeypatch.setattr(p.client, "stream", _no_network, raising=False)
    with pytest.raises(UnsupportedFeatureError):
        p.generate("What is in it?", media=[_image(tmp_path)], stream=True)  # no iteration


def test_ollama_stream_refuses_at_the_call(tmp_path, monkeypatch):
    from abstractcore.media import handlers
    from abstractcore.providers.ollama_provider import OllamaProvider

    p = OllamaProvider(model="qwen3-vl:4b", base_url="http://127.0.0.1:9")
    monkeypatch.setattr(handlers, "LocalMediaHandler", _Boom)
    monkeypatch.setattr(p, "_process_media_content", lambda media, *a, **k: list(media))
    monkeypatch.setattr(p.client, "post", _no_network)
    monkeypatch.setattr(p.client, "stream", _no_network, raising=False)
    with pytest.raises(UnsupportedFeatureError):
        p.generate("Describe it.", media=[_image(tmp_path)], stream=True)


def test_anthropic_stream_refuses_at_the_call(tmp_path, monkeypatch):
    pytest.importorskip("anthropic")
    from abstractcore.media import handlers
    from abstractcore.providers.anthropic_provider import AnthropicProvider

    p = AnthropicProvider(model="claude-haiku-4-5", api_key="test-key-not-used")
    monkeypatch.setattr(handlers, "AnthropicMediaHandler", _Boom)
    monkeypatch.setattr(p, "_process_media_content", lambda media, *a, **k: list(media))
    monkeypatch.setattr(p.client.messages, "create", _no_network)
    monkeypatch.setattr(p.client.messages, "stream", _no_network, raising=False)
    with pytest.raises(UnsupportedFeatureError):
        p.generate("Describe it.", media=[_image(tmp_path)], stream=True)


def test_gguf_stream_refuses_at_the_call(tmp_path):
    p = _gguf("LiquidAI/LFM3-1.7B-GGUF")
    with pytest.raises(UnsupportedFeatureError):
        p._generate_gguf("What is said?", media=[_audio(tmp_path)], stream=True)


def test_a_missing_file_refuses_at_the_call_for_a_streamed_request(tmp_path):
    from abstractcore.providers.openai_compatible_provider import OpenAICompatibleProvider

    p = OpenAICompatibleProvider(model="some-model", base_url="http://127.0.0.1:9/v1")
    with pytest.raises(UnsupportedFeatureError):
        p.generate("hi", media=[str(tmp_path / "missing.png")], stream=True)
