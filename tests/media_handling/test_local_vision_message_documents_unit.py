"""Ollama / LM Studio vision model + a picture AND a document (LFM3 fix round, 2026-12-01).

The first LFM3 change refused the whole request ("could not encode the image(s)...") when a
document came beside a picture for an Ollama vision model, blaming the image. The document's
text is servable: it now goes into the message text in the `--- Content from <name> ---`
form the text-only path uses (as `OpenAIMediaHandler` already does for LM Studio vision
models). What still cannot go (an audio file on these formats) raises, naming THAT file.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from abstractcore.architectures import get_model_capabilities
from abstractcore.media.base import MediaProcessingError
from abstractcore.media.handlers import LocalMediaHandler
from abstractcore.media.types import ContentFormat, MediaContent, MediaType

VISION = "qwen2.5vl:7b"


def _image() -> MediaContent:
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    return MediaContent(media_type=MediaType.IMAGE, content=png, content_format=ContentFormat.BASE64,
                        mime_type="image/png", metadata={"file_name": "red.png"})


def _document() -> MediaContent:
    return MediaContent(media_type=MediaType.DOCUMENT, content="Quarterly revenue: 42.", content_format=ContentFormat.TEXT,
                        mime_type="application/pdf", metadata={"file_name": "report.pdf"})


def _audio(tmp_path: Path) -> MediaContent:
    f = tmp_path / "voice.wav"
    f.write_bytes(b"RIFF....WAVEfmt ")
    return MediaContent(media_type=MediaType.AUDIO, content=str(f), content_format=ContentFormat.FILE_PATH,
                        mime_type="audio/wav", file_path=str(f), metadata={"file_name": "voice.wav"})


def _handler(provider: str) -> LocalMediaHandler:
    return LocalMediaHandler(provider, get_model_capabilities(VISION), model_name=VISION)


def test_ollama_vision_message_carries_the_picture_and_the_document():
    message = _handler("ollama").create_multimodal_message("Compare them.", [_image(), _document()])
    assert message["images"] == [_image().content]
    assert message["content"].startswith("Compare them.")
    assert "--- Content from report.pdf ---\nQuarterly revenue: 42.\n--- End of report.pdf ---" in message["content"]


def test_lmstudio_vision_message_carries_the_picture_and_the_document():
    message = _handler("lmstudio").create_multimodal_message("Compare them.", [_image(), _document()])
    kinds = [part["type"] for part in message["content"]]
    assert kinds.count("image_url") == 1
    assert any("Quarterly revenue: 42." in part.get("text", "") for part in message["content"])


@pytest.mark.parametrize("provider", ["ollama", "lmstudio"])
def test_what_still_cannot_go_is_named_not_the_picture(provider, tmp_path):
    with pytest.raises(MediaProcessingError) as e:
        _handler(provider).create_multimodal_message("What is said?", [_image(), _audio(tmp_path)])
    message = str(e.value)
    assert "voice.wav" in message
    assert "red.png" not in message and "encode the image" not in message
