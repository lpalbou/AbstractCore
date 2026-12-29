"""`/acore/models/load`, `/acore/models/loaded` and `/acore/models/unload` with a music or
sound-effect residency task reach the music capability of the shared capability core (the one
`/v1/audio/music` generates from): a load names a MODEL and hands the plugin no task (the plugin
records the model's own task), `sound` / `sfx` / `text_to_audio` and `music` / `song` /
`text_to_music` are one capability, a refusal is the refusal contract, a failed load is data."""

from __future__ import annotations

import importlib.metadata
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from abstractcore.server import audio_endpoints as ae
from abstractcore.server import app as server_app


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


class _Refused(ValueError):
    """A plugin's request refusal (AbstractMusic's `MusicRequestError` contract)."""

    request_refused = True
    named_by = "request"
    named_by_source = "model"


SONG_MODEL = "org/song-model"
SFX_MODEL = "org/sfx-model"
#: backend id -> (priority, the model it declares, the task that model does)
_BACKENDS = {"fake-song": (20, SONG_MODEL, "text_to_music"), "fake-sfx": (10, SFX_MODEL, "text_to_audio")}


def _plugin(calls: List[Any], *, weights_missing: bool = False, refusing: bool = False, broken_backend: bool = False):
    def register(registry):
        class _Music:
            """A music backend holding its own loaded models, as AbstractMusic's plugin does."""

            def __init__(self, backend_id: str) -> None:
                self.backend_id = backend_id
                self.resident: List[Dict[str, Any]] = []

            def _record(self, model: str, state: str, **extra: Any) -> Dict[str, Any]:
                return {
                    "task": _BACKENDS[self.backend_id][2],  # the model's own task, never the request's
                    "provider": self.backend_id,
                    "model": model,
                    "load_id": f"{self.backend_id}:{model}",
                    "state": state,
                    "resident": state == "resident",
                    "loaded": state == "resident",
                    **extra,
                }

            def load_resident_model(self, request):
                calls.append((self.backend_id, "load", dict(request)))
                model = str(request.get("model") or _BACKENDS[self.backend_id][1])
                if refusing:
                    raise _Refused(f"{model!r} is not a model of {self.backend_id}")
                if weights_missing:
                    return self._record(model, "failed", loaded_new=False, error={"code": "weights_missing", "message": "the weights are not on this machine"})
                already = any(r["model"] == model for r in self.resident)
                if not already:
                    self.resident.append(self._record(model, "resident"))
                return {**self.resident[-1], "loaded_new": not already}

            def list_loaded_models(self, filters=None):
                calls.append((self.backend_id, "list", dict(filters or {})))
                wanted = str((filters or {}).get("load_id") or "")
                return [dict(r) for r in self.resident if not wanted or r["load_id"] == wanted]

            def unload_resident_model(self, request):
                calls.append((self.backend_id, "unload", dict(request)))
                load_id = request.get("load_id") or (f"{self.backend_id}:{request['model']}" if request.get("model") else None)
                held = next((r for r in self.resident if r["load_id"] == load_id), None)
                if held is None:
                    return self._record(str(request.get("model") or ""), "not_loaded")
                self.resident.remove(held)
                return {**held, "state": "unloaded", "resident": False, "loaded": False}

            def t2m(self, prompt, **kwargs):
                return b"RIFF....WAVE"

        for bid, (priority, model, _task) in _BACKENDS.items():
            registry.register_music_backend(backend_id=bid, factory=lambda _owner, b=bid: _Music(b), priority=priority)
            registry.declare_models("music", bid, [model])
        if broken_backend:

            def broken(_owner):
                raise RuntimeError("its runtime is not installed")

            registry.register_music_backend(backend_id="fake-broken", factory=broken, priority=1)

    return _FakeEntryPoint(name="fake", value="tests.fake_music:register", obj=register)


@pytest.fixture()
def make_client(monkeypatch):
    monkeypatch.delenv("ABSTRACTCORE_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED", "1")
    for name in ("ELEVENLABS_API_KEY", "ACEMUSIC_API_KEY", "ACEMUSIC_BASE_URL", "ELEVENLABS_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ae, "_capability_config", lambda: {})
    server_app._GATEWAY_LOADED_RUNTIMES.clear()
    server_app._GATEWAY_RUNTIME_IDS.clear()

    def make(**plugin_options):
        calls: List[Any] = []
        monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_plugin(calls, **plugin_options)]))
        monkeypatch.setattr(ae, "_CORE", None)  # the shared core is built from the fake plugin
        return TestClient(server_app.app), calls

    return make


@pytest.mark.basic
def test_a_sound_load_hands_the_music_capability_the_model_and_no_task(make_client):
    http, calls = make_client()
    r = http.post("/acore/models/load", json={"task": "sound", "model": SFX_MODEL})
    assert r.status_code == 200, r.text
    backend, method, request = calls[0]
    assert (backend, method, request["model"]) == ("fake-sfx", "load", SFX_MODEL)  # the model selects its backend
    assert "task" not in request and "provider" not in request
    body = r.json()
    assert body["loaded_new"] is True
    assert body["runtime"]["task"] == "text_to_audio"  # the plugin's record: the model's own task
    assert body["runtime"]["state"] == "loaded" and body["runtime"]["loaded"] is True
    assert body["runtime"]["load_id"] == f"fake-sfx:{SFX_MODEL}"
    assert body["runtime"]["runtime_id"] == body["runtime"]["load_id"]  # the identifier every row is unloaded by


@pytest.mark.basic
def test_music_and_sound_names_are_one_residency_capability(make_client):
    http, calls = make_client()
    for task in ("music", "song", "text_to_music", "lyrics_to_music", "sfx", "text_to_audio", "sound_generation"):
        r = http.post("/acore/models/load", json={"task": task, "provider": "fake-song", "model": SONG_MODEL})
        assert r.status_code == 200, (task, r.text)
        assert r.json()["runtime"]["task"] == "text_to_music"
    assert all(call[0] == "fake-song" and "task" not in call[2] for call in calls)
    assert [call[2]["model"] for call in calls] == [SONG_MODEL] * 7


@pytest.mark.basic
def test_loaded_lists_the_music_models_with_and_without_a_task(make_client):
    http, calls = make_client()
    assert http.post("/acore/models/load", json={"task": "sound", "model": SFX_MODEL}).status_code == 200
    del calls[:]

    r = http.get("/acore/models/loaded", params={"task": "sfx"})
    assert r.status_code == 200, r.text
    assert [row["load_id"] for row in r.json()["data"]] == [f"fake-sfx:{SFX_MODEL}"]
    assert r.json()["data"][0]["runtime_id"] == f"fake-sfx:{SFX_MODEL}"
    assert r.json()["data"][0]["state"] == "loaded" and "resident" not in r.json()["data"][0]
    assert calls == [("fake-sfx", "list", {"provider": "", "model": ""})]  # the plugin's loaded state, no task

    r = http.get("/acore/models/loaded")
    assert r.status_code == 200, r.text
    assert f"fake-sfx:{SFX_MODEL}" in [row.get("load_id") for row in r.json()["data"]]

    # The "all" listing's provider filter may name another capability's provider: music has
    # no such records, and the listing is not a music refusal.
    r = http.get("/acore/models/loaded", params={"provider": "ollama"})
    assert r.status_code == 200, r.text
    assert not any(row.get("load_id") for row in r.json()["data"])
    # A listing that names a music task answers the refusal.
    r = http.get("/acore/models/loaded", params={"task": "music", "provider": "ollama"})
    assert r.status_code == 400 and r.json()["error"]["request_refused"] is True, r.text


@pytest.mark.basic
def test_unload_by_runtime_id_reaches_the_backend_that_holds_the_load(make_client):
    http, calls = make_client()
    load_id = http.post("/acore/models/load", json={"task": "sound", "model": SFX_MODEL}).json()["runtime"]["load_id"]
    del calls[:]

    # `runtime_id` is the record's `load_id`; the holder is the lower-priority backend.
    r = http.post("/acore/models/unload", json={"task": "sound", "runtime_id": load_id})
    assert r.status_code == 200, r.text
    assert r.json()["unloaded"] is True and r.json()["runtime"]["state"] == "unloaded"
    unload = next(call for call in calls if call[1] == "unload")
    assert unload[0] == "fake-sfx" and unload[2]["load_id"] == load_id
    assert "task" not in unload[2] and "runtime_id" not in unload[2]
    assert r.json()["runtime"]["runtime_id"] == load_id
    assert http.get("/acore/models/loaded", params={"task": "sfx"}).json()["data"] == []

    # Nothing resident under that model, or under an id no built backend holds: the text
    # lane's answer for the same situation (404), and no backend is asked about the id.
    r = http.post("/acore/models/unload", json={"task": "sound", "model": SFX_MODEL})
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found", r.text
    del calls[:]
    r = http.post("/acore/models/unload", json={"task": "sound", "runtime_id": "fake-song:never-loaded"})
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found", r.text
    assert not any(call[1] == "unload" for call in calls)

    # A music unload names its target: `runtime_id` or `model` (a model selects its backend).
    r = http.post("/acore/models/unload", json={"task": "sound"})
    assert r.status_code == 400 and "Provide runtime_id or model" in r.text
    r = http.post("/acore/models/unload", json={"task": "sound", "provider": "fake-sfx"})
    assert r.status_code == 400 and "Provide runtime_id or model" in r.text


@pytest.mark.basic
def test_a_listing_rows_runtime_id_unloads_without_a_task(make_client):
    http, _calls = make_client()
    assert http.post("/acore/models/load", json={"task": "music", "model": SONG_MODEL}).status_code == 200
    row = next(row for row in http.get("/acore/models/loaded").json()["data"] if row.get("load_id"))
    r = http.post("/acore/models/unload", json={"runtime_id": row["runtime_id"]})
    assert r.status_code == 200 and r.json()["runtime"]["state"] == "unloaded", r.text
    r = http.post("/acore/models/unload", json={"runtime_id": row["runtime_id"]})
    assert r.status_code == 404, r.text


@pytest.mark.basic
def test_a_music_residency_request_refuses_every_field_it_does_not_take_by_name(make_client):
    http, calls = make_client()
    for field, value in (
        ("pin", False),
        ("lock", True),
        ("ttl_s", 60),
        ("base_url", "http://127.0.0.1:1234"),
        ("timeout_s", 30),
        ("options", {"voice": "x"}),
    ):
        r = http.post("/acore/models/load", json={"task": "sound", "model": SFX_MODEL, field: value})
        assert r.status_code == 400, (field, r.text)
        error = r.json()["error"]
        assert error["request_refused"] is True and (error["named_by"], error["named_by_source"]) == ("request", field)
        assert f"`{field}` is not a music residency field" in error["message"]
    r = http.post("/acore/models/unload", json={"task": "sound", "model": SFX_MODEL, "force": True})
    assert r.status_code == 400 and r.json()["error"]["named_by_source"] == "force", r.text
    assert calls == []  # refused before the plugin is asked
    # An explicit empty `options` names nothing; the fields a music request takes are not refused.
    assert http.post("/acore/models/load", json={"task": "sound", "provider": "fake-sfx", "model": SFX_MODEL, "options": {}}).status_code == 200


@pytest.mark.basic
def test_a_registered_backend_that_fails_to_build_is_a_warning_not_an_empty_list(make_client):
    http, _calls = make_client(broken_backend=True)
    r = http.get("/acore/models/loaded", params={"provider": "fake-broken"})
    assert r.status_code == 200, r.text
    assert r.json()["data"] == [] and any("music residency could not be read" in w for w in r.json()["warnings"])
    # A provider that is not a music backend at all: refused by the music capability, no records, no warning.
    r = http.get("/acore/models/loaded", params={"provider": "ollama"})
    assert r.status_code == 200 and "warnings" not in r.json(), r.text
    # Named as a music task, the failure is the answer.
    r = http.get("/acore/models/loaded", params={"task": "music", "provider": "fake-broken"})
    assert r.status_code == 501, r.text


@pytest.mark.basic
def test_an_unknown_residency_task_is_still_refused(make_client):
    http, _calls = make_client()
    r = http.post("/acore/models/load", json={"task": "bogus", "model": SFX_MODEL})
    assert r.status_code == 400 and "Unknown model residency task" in r.text


@pytest.mark.basic
def test_a_refusal_answers_the_refusal_contract(make_client):
    http, _calls = make_client(refusing=True)
    # The plugin refuses the load.
    r = http.post("/acore/models/load", json={"task": "sound", "model": SFX_MODEL})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["type"] == "request_refused" and error["request_refused"] is True
    assert (error["named_by"], error["named_by_source"]) == ("request", "model")
    # The facade refuses a provider that selects no registered music backend.
    r = http.post("/acore/models/load", json={"task": "music", "provider": "nope"})
    assert r.status_code == 400 and r.json()["error"]["request_refused"] is True, r.text


@pytest.mark.basic
def test_a_failed_load_is_data_in_the_answer(make_client):
    http, _calls = make_client(weights_missing=True)
    r = http.post("/acore/models/load", json={"task": "sfx", "model": SFX_MODEL})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["loaded_new"] is False
    assert body["runtime"]["state"] == "failed" and body["runtime"]["loaded"] is False
    assert body["runtime"]["error"]["code"] == "weights_missing"


@pytest.mark.basic
def test_a_music_failure_is_a_warning_in_the_unfiltered_listing_and_the_answer_for_a_named_task(make_client, monkeypatch):
    http, _calls = make_client()

    def broken(task, http_request):
        raise RuntimeError("the music core cannot be built")

    monkeypatch.setattr(server_app, "_capability_residency_core_for_request", broken)
    r = http.get("/acore/models/loaded")
    assert r.status_code == 200, r.text
    assert any("music residency could not be read" in w for w in r.json()["warnings"])  # never read as "nothing resident"
    r = http.get("/acore/models/loaded", params={"task": "sound"})
    assert r.status_code == 500 and r.json()["error"]["type"] == "residency_error", r.text
