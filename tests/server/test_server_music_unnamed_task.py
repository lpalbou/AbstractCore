"""`POST /v1/audio/music` names a task only when the request does: none named, none is sent, and
the selected model's own task runs (a sound-effect model makes a sound effect, answered from the
`sound` output)."""

from __future__ import annotations

import importlib.metadata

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
    pass


class _Refused(ValueError):
    """A plugin's request refusal (AbstractMusic's `MusicRequestError` contract)."""

    request_refused = True
    named_by = "request"
    named_by_source = "task"


SFX_MODEL = "org/sfx-model"


def _plugin(calls):
    def register(registry):
        class _Music:
            backend_id = "fake-sfx"

            def list_operations(self, *, task=None):
                return [{"operation_id": "text_to_audio", "task": "text_to_audio"}] if task in (None, "text_to_audio") else []

            def available_providers(self, *, task=None):
                calls.append(("providers", task))
                return [{"provider_id": "fake-sfx", "backend_id": "fake-sfx"}] if task in (None, "text_to_audio") else []

            def generate(self, prompt, *, task=None, **kwargs):
                calls.append(task)
                if task not in (None, "text_to_audio"):
                    raise _Refused(f"{SFX_MODEL} does not do the task {task!r}; its tasks: text_to_audio.")
                out = _Audio(b"RIFF....WAVE")
                out.metadata = {"model_id": SFX_MODEL, "backend": "fake-sfx", "task": "text_to_audio", "task_source": "model_default" if task is None else "request", "served_model_id": "served-by-the-service"}
                out.mime_type = "audio/wav"
                return out

            def t2m(self, prompt, **kwargs):
                return self.generate(prompt, **kwargs)

        registry.register_music_backend(backend_id="fake-sfx", factory=lambda _owner: _Music(), priority=0)
        registry.declare_models("music", "fake-sfx", [SFX_MODEL])

    return _FakeEntryPoint(name="fake", value="tests.fake_music:register", obj=register)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("ABSTRACTCORE_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED", "1")
    for name in ("ELEVENLABS_API_KEY", "ACEMUSIC_API_KEY", "ACEMUSIC_BASE_URL", "ELEVENLABS_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ae, "_capability_config", lambda: {})
    calls = []
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_plugin(calls)]))
    monkeypatch.setattr(ae, "_CORE", None)
    return TestClient(app), calls


@pytest.mark.basic
def test_a_request_that_names_a_model_and_no_task_runs_the_models_own_task(client):
    http, calls = client
    r = http.post("/v1/audio/music", json={"prompt": "a door slams", "model": SFX_MODEL}, headers={"Accept": "application/json"})
    assert r.status_code == 200, r.text
    assert calls == [None]
    body = r.json()
    assert body["backend_id"] == "fake-sfx" and body["metadata"]["task"] == "text_to_audio"
    assert body["metadata"]["task_source"] == "model_default"
    assert body["metadata"]["served_model_id"] == "served-by-the-service"  # the backend's report, whole


@pytest.mark.basic
def test_a_named_task_is_sent_as_named_and_refused_by_the_backend_when_it_cannot(client):
    http, calls = client
    r = http.post("/v1/audio/music", json={"prompt": "rain", "task": "sfx"}, headers={"Accept": "application/json"})
    assert r.status_code == 200, r.text
    assert calls == ["text_to_audio"] and r.json()["metadata"]["task_source"] == "request"
    r = http.post("/v1/audio/music", json={"prompt": "a song", "task": "text_to_music", "provider": "fake-sfx"})
    assert r.status_code == 400 and "does not do the task 'text_to_music'" in r.text
    r = http.post("/v1/audio/music", json={"prompt": "a song", "task": "bogus"})
    assert r.status_code == 400 and "Unsupported music task" in r.text


@pytest.mark.basic
def test_the_providers_route_resolves_the_task_as_a_generation_does(client):
    http, calls = client
    r = http.get("/v1/audio/music/providers", params={"task": "sfx"})
    assert r.status_code == 200 and [p["backend_id"] for p in r.json()["providers"]] == ["fake-sfx"]
    assert calls == [("providers", "text_to_audio")]
    r = http.get("/v1/audio/music/providers", params={"task": "song"})
    assert r.status_code == 200 and r.json()["providers"] == [] and calls[-1] == ("providers", "text_to_music")
    r = http.get("/v1/audio/music/providers", params={"task": "bogus"})
    assert r.status_code == 400 and "Unsupported music task 'bogus'" in r.text
