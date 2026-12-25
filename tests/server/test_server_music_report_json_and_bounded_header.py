"""The music route's report after the 2026-12-25 review: the metadata header is bounded, never
dropped whole, and `Accept: application/json` gets the audio as base64 with the whole report."""

from __future__ import annotations

import base64
import importlib.metadata
import json

import pytest
from fastapi.testclient import TestClient

from abstractcore.server import audio_endpoints as ae
from abstractcore.server.app import app


class _FakeEntryPoint:
    def __init__(self, *, name: str, value: str, obj):
        self.name, self.value, self._obj = name, value, obj

    def load(self):
        return self._obj


class _EntryPoints:
    def __init__(self, eps):
        self._eps = list(eps)

    def select(self, *, group: str):
        return list(self._eps) if group == "abstractcore.capabilities_plugins" else []


class _Audio(bytes):
    """Bytes carrying the backend's report, as AbstractMusic's results do."""


def _plugin(metadata):
    def register(registry):
        class _Music:
            backend_id = "fake-music"

            def t2m(self, prompt, **kwargs):
                out = _Audio(b"RIFF....WAVE")
                out.metadata = dict(metadata)
                out.mime_type = "audio/wav"
                return out

        registry.register_music_backend(backend_id="fake-music", factory=lambda _owner: _Music(), priority=0)

    return _FakeEntryPoint(name="fake", value="tests.fake_music:register", obj=register)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("ABSTRACTCORE_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED", "1")
    for name in ("ELEVENLABS_API_KEY", "ACEMUSIC_API_KEY", "ACEMUSIC_BASE_URL", "ELEVENLABS_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ae, "_CORE", None)
    monkeypatch.setattr(ae, "_capability_config", lambda: {})

    def make(metadata):
        monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_plugin(metadata)]))
        monkeypatch.setattr(ae, "_CORE", None)
        return TestClient(app)

    return make


SMALL = {"model_id": "org/song", "model_id_source": "request", "backend": "fake-music", "runtime": "stub", "seed": 7}
BIG = dict(SMALL, generated_lyrics="la " * 3000, settings_sources={"duration_s": "request"}, task="text_to_music")


@pytest.mark.basic
def test_a_small_report_travels_whole_in_the_header(client):
    resp = client(SMALL).post("/v1/audio/music", json={"prompt": "x"})
    assert resp.status_code == 200 and resp.content == b"RIFF....WAVE"
    report = json.loads(resp.headers["X-AbstractCore-Music-Metadata"])
    assert SMALL.items() <= report.items() and "truncated" not in report  # plus the facade's backend_id, mime_type, requested_model


@pytest.mark.basic
def test_a_report_over_the_cap_is_bounded_not_dropped(client):
    resp = client(BIG).post("/v1/audio/music", json={"prompt": "x"})
    assert resp.status_code == 200
    header = resp.headers["X-AbstractCore-Music-Metadata"]
    assert len(header) <= ae._METADATA_HEADER_MAX
    report = json.loads(header)
    assert report["truncated"] is True and report["omitted"] == ["generated_lyrics"]
    assert {k: report[k] for k in SMALL} == SMALL  # what ran comes first
    assert report["task"] == "text_to_music" and report["settings_sources"] == {"duration_s": "request"}


@pytest.mark.basic
def test_bounded_metadata_keeps_the_marker_when_almost_nothing_fits():
    huge = {"a" * 5000: "x", "model_id": "org/song"}
    header = ae._bounded_metadata(huge)
    assert header and len(header) <= ae._METADATA_HEADER_MAX
    report = json.loads(header)
    assert report["model_id"] == "org/song" and report["truncated"] is True and report["omitted"] == ["a" * 77 + "..."]


@pytest.mark.basic
def test_accept_json_answers_the_audio_as_base64_with_the_whole_report(client):
    resp = client(BIG).post("/v1/audio/music", json={"prompt": "x", "format": "wav"}, headers={"Accept": "application/json"})
    assert resp.status_code == 200, resp.text[:200]
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()
    assert base64.b64decode(body["audio_base64"]) == b"RIFF....WAVE"
    assert body["content_type"] == "audio/wav" and body["format"] == "wav"
    assert body["backend_id"] == "fake-music" and body["model"] == "org/song"
    assert BIG.items() <= body["metadata"].items()  # whole, uncapped
    assert "X-AbstractCore-Music-Metadata" not in resp.headers


@pytest.mark.basic
@pytest.mark.parametrize("accept", ["*/*", "audio/wav", "application/json, audio/*", "audio/mpeg, application/json"])
def test_an_accept_that_admits_audio_gets_the_bytes(client, accept):
    resp = client(SMALL).post("/v1/audio/music", json={"prompt": "x"}, headers={"Accept": accept})
    assert resp.status_code == 200 and resp.content == b"RIFF....WAVE"
    assert resp.headers["content-type"].startswith("audio/wav")


@pytest.mark.basic
def test_a_refusal_is_the_error_envelope_whatever_the_accept(client):
    resp = client(SMALL).post("/v1/audio/music", json={"prompt": "x", "task": "foo"}, headers={"Accept": "application/json"})
    assert resp.status_code == 400 and resp.json()["error"]["named_by_source"] == "task"
