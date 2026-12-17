"""A file that cannot be read is an error, never a placeholder (LFM3 fix round, 2026-12-01).

Before: `AutoMediaHandler` caught every processor failure and returned `[Document: name]`
(or `[Image: name]`) with success, so every provider sent that placeholder to the model as
the file's content: a corrupt PDF or DOCX, a PDF without its reader, a DOCX without its
reader (then read as text: the zip archive's bytes). A binary file of a type AbstractCore
has no reader for (.zip, .bin, .tgs) was read as text too: its raw bytes went in.
Now the reader's own error comes back, naming the file, its kind and the cause, and the
provider refuses the request (`UnsupportedFeatureError`) before anything is sent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from abstractcore.exceptions import UnsupportedFeatureError
from abstractcore.media.auto_handler import AutoMediaHandler


def _provider():
    from abstractcore.providers.openai_compatible_provider import OpenAICompatibleProvider

    return OpenAICompatibleProvider(model="some-model", base_url="http://127.0.0.1:9/v1")


def _refused(path: Path) -> str:
    result = AutoMediaHandler(enable_glyph_compression=False).process_file(path)
    assert not result.success, f"{path.name} was 'read' as {result.media_content.content!r}"
    with pytest.raises(UnsupportedFeatureError) as e:
        _provider()._process_media_content([str(path)])
    message = str(e.value)
    assert path.name in message and "some-model" in message and "not sent without it" in message
    return message


def test_a_corrupt_pdf_is_refused(tmp_path):
    f = tmp_path / "report.pdf"
    f.write_bytes(b"%PDF-1.7\nthis is not a pdf body")
    message = _refused(f)
    assert "Cannot read document file 'report.pdf': Failed to process PDF" in message
    assert "Attach a valid copy (or a text or PDF version), or remove it" in message  # what to do next
    assert "the attached file 'report.pdf'" in message  # not "the attached attachment"


def _office_reader_without_importing_unstructured(monkeypatch, *, available: bool):
    """The OfficeProcessor imports `unstructured`'s partitioners when it is built, and unstructured 0.18
    (what Python 3.9/3.10 resolve) downloads NLTK data from raw.githubusercontent.com at that import:
    a unit test must not. The reader's availability is set here instead; its parse is the stub below."""
    from abstractcore.media.processors.office_processor import OfficeProcessor

    monkeypatch.setattr(OfficeProcessor, "_check_dependencies",
                        lambda self: setattr(self, "_unstructured_available", available))

    def _parse_fails(self, file_path, **kwargs):
        # What unstructured's partition_docx raises for a file that is not a ZIP container.
        raise ValueError(f"not a ZIP archive (so not a DOCX file): {str(file_path)!r}")

    monkeypatch.setattr(OfficeProcessor, "_process_docx", _parse_fails)


def test_a_corrupt_docx_is_refused(tmp_path, monkeypatch):
    _office_reader_without_importing_unstructured(monkeypatch, available=True)
    f = tmp_path / "notes.docx"
    f.write_bytes(b"PK\x03\x04 not really a docx")
    message = _refused(f)
    assert "Cannot read document file 'notes.docx'" in message and "not a ZIP archive" in message


def test_a_pdf_without_its_reader_says_what_to_install(tmp_path, monkeypatch):
    import abstractcore.media.processors.pdf_processor as pdf

    def _missing():
        raise pdf.MediaProcessingError(f"pypdf is required for default PDF processing. {pdf.PYPDF_INSTALL_HINT}")

    monkeypatch.setattr(pdf, "_load_pypdf_reader", _missing)
    f = tmp_path / "report.pdf"
    f.write_bytes(b"%PDF-1.7\n")
    message = _refused(f)
    assert "pypdf is required" in message and "pip install" in message


def test_a_docx_without_its_reader_says_what_to_install(tmp_path, monkeypatch):
    _office_reader_without_importing_unstructured(monkeypatch, available=False)
    f = tmp_path / "notes.docx"
    f.write_bytes(b"PK\x03\x04 a zip archive")
    message = _refused(f)
    assert "Unstructured library not available" in message and "pip install" in message
    assert "PK" not in message


@pytest.mark.parametrize("name,data", [("a.zip", b"PK\x03\x04\x00\x00\x00binary"), ("blob.bin", b"\x00\x01\x02\xff" * 8)])
def test_an_unknown_binary_type_is_refused(tmp_path, name, data):
    f = tmp_path / name
    f.write_bytes(data)
    suffix = Path(name).suffix
    message = _refused(f)
    assert f"AbstractCore has no reader for binary {suffix} files. Remove it, or attach a text or PDF version" in message


def test_a_broken_image_is_refused(tmp_path):
    f = tmp_path / "broken.png"
    f.write_bytes(b"\x89PNG\r\n\x1a\n not an image")
    assert "Cannot read image file 'broken.png'" in _refused(f)


def test_readable_files_still_read(tmp_path):
    """The text reader still serves text documents, known or not by extension."""
    for name, text in (("note.txt", "hello"), ("letter.rtf", "{\\rtf1 hello}"), ("data.unknownext", "plain hello")):
        f = tmp_path / name
        f.write_text(text)
        result = AutoMediaHandler(enable_glyph_compression=False).process_file(f)
        assert result.success, (name, result.error_message)
        assert "hello" in str(result.media_content.content), name
