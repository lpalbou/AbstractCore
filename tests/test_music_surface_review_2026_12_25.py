"""The music surface after the adversarial review of 2026-12-25 (AbstractMusic 0.6.x):

- a task the host does not know is a request refusal (400), not "install abstractcore" (501);
- `lyrics_to_music` reaches the plugin as its own operation on every path;
- the host's `music_*` configuration keys are refused as request fields (400) and as
  `output.music` route options (409), never forwarded as unread request fields;
- `model` and `model_id` that disagree, and `format` and `response_format` that disagree, are
  refused; `music_model_id` is not a request selector;
- a plugin error that says its runtime is missing (`dependency_missing`) is answered 501;
- the music discovery routes have no default task filter (sound-effect models are listed);
- the load-time body keys (`device`, ...) configure the core and are not forwarded.
"""

from __future__ import annotations

import importlib.metadata

import pytest
from fastapi.testclient import TestClient

from abstractcore.capabilities.backend_selectors import refusal_attributes
from abstractcore.capabilities.errors import CapabilityUnavailableError
from abstractcore.capabilities.registry import CapabilityRegistry
from abstractcore.server.app import app


class _FakeEntryPoint:
    def __init__(self, *, name: str, value: str, obj):
        self.name = name
        self.value = value
        self._obj = obj

    def load(self):
        return self._obj


class _EntryPoints:
    def __init__(self, eps):
        self._eps = list(eps)

    def select(self, *, group: str):
        return list(self._eps) if group == "abstractcore.capabilities_plugins" else []


class _RuntimeMissing(RuntimeError):
    dependency_missing = True


def _plugin(calls, *, raises=None):
    """One music backend `fake-music` declaring one model; records every call."""

    def register(registry):
        class _Music:
            backend_id = "fake-music"

            def generate(self, prompt, *, task=None, **kwargs):
                if raises is not None:
                    raise raises
                calls.append({"op": "generate", "prompt": prompt, "task": task, **kwargs})
                return b"wav-bytes"

            def t2m(self, prompt, **kwargs):
                calls.append({"op": "t2m", "prompt": prompt, **kwargs})
                return b"wav-bytes"

            def list_models(self, task=None, provider=None, provider_id=None):
                calls.append({"op": "list_models", "task": task})
                return [{"model_id": "org/song", "backend_id": "fake-music"}, {"model_id": "org/sfx", "backend_id": "fake-music"}]

            def available_providers(self, task=None):
                calls.append({"op": "available_providers", "task": task})
                return [{"provider_id": "fake-music", "backend_id": "fake-music"}]

        registry.register_music_backend(backend_id="fake-music", factory=lambda _owner: _Music(), priority=0)
        registry.declare_models("music", "fake-music", ["org/song", "org/sfx"])

    return _FakeEntryPoint(name="fake", value="tests.fake_music:register", obj=register)


def _install(monkeypatch, calls, **plugin_kwargs):
    from abstractcore.config import model_materializer as mm
    import abstractcore.server.audio_endpoints as audio_endpoints_module

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_plugin(calls, **plugin_kwargs)]))
    monkeypatch.setattr(mm, "_CAPABILITY_VIEW", None)
    monkeypatch.setattr(audio_endpoints_module, "_CORE", None)
    monkeypatch.delenv("ABSTRACTCORE_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED", "1")
    for name in ("ELEVENLABS_API_KEY", "ACEMUSIC_API_KEY", "ACEMUSIC_BASE_URL", "ELEVENLABS_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def _refusal(exc_info):
    return refusal_attributes(exc_info.value)


# --- the facade ------------------------------------------------------------------------------


@pytest.mark.basic
def test_an_unknown_task_is_a_request_refusal_not_a_missing_install(monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    reg = CapabilityRegistry(object())
    for task in ("foo", "l2m", "text2music"):
        with pytest.raises(CapabilityUnavailableError) as e:
            reg.music.generate("x", task=task)
        assert _refusal(e) == {"request_refused": True, "named_by": "request", "named_by_source": "task"}
        assert "pip install" not in str(e.value) and "lyrics_to_music" in str(e.value)
    assert calls == []


@pytest.mark.basic
@pytest.mark.parametrize(
    ("task", "handed"),
    [
        (None, None), ("song", "text_to_music"), ("music_generation", "text_to_music"),
        ("lyrics_to_music", "lyrics_to_music"), ("sfx", "text_to_audio"), ("sound_generation", "text_to_audio"),
    ],
)
def test_the_hosts_task_vocabulary_reaches_the_plugin_as_its_operation(monkeypatch, task, handed):
    calls = []
    _install(monkeypatch, calls)
    CapabilityRegistry(object()).music.generate("x", task=task)
    assert [c["task"] for c in calls] == [handed]


@pytest.mark.basic
@pytest.mark.parametrize("key", ["music_model_id", "music_duration_s", "music_acestep15_shift"])
def test_a_host_configuration_key_is_refused_as_a_request_field(monkeypatch, key):
    calls = []
    _install(monkeypatch, calls)
    reg = CapabilityRegistry(object())
    for call in (reg.music.generate, reg.music.t2m):
        with pytest.raises(CapabilityUnavailableError) as e:
            call("x", **{key: "org/song" if key == "music_model_id" else 20})
        assert _refusal(e) == {"request_refused": True, "named_by": "request", "named_by_source": key}
        assert "configuration key" in str(e.value)
    assert calls == []


@pytest.mark.basic
def test_two_model_fields_that_disagree_are_refused_and_agreeing_ones_pass(monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    reg = CapabilityRegistry(object())
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("x", model="org/song", model_id="org/sfx")
    assert _refusal(e)["named_by_source"] == "model/model_id" and "two music models" in str(e.value)
    reg.music.generate("x", model="org/song", model_id="org/song")
    assert [c["model"] for c in calls] == ["org/song"]


# --- generate(output=...) with a stored route ------------------------------------------------


def _host(monkeypatch, routes, **config):
    from abstractcore.providers.capability_host import create_capability_host
    import abstractcore.config.manager as config_manager_module
    from types import SimpleNamespace

    monkeypatch.setattr(
        config_manager_module,
        "get_config_manager",
        lambda: SimpleNamespace(config=SimpleNamespace(audio=SimpleNamespace(stt_backend_id=None))),
    )
    scoped = {"output.music": {"source": "not_configured"}, "output.sound": {"source": "not_configured"}}
    scoped.update(routes)
    return create_capability_host(_abstractcore_capability_defaults=scoped, **config)


@pytest.mark.basic
def test_a_host_key_among_the_route_options_is_refused_naming_the_route(monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    host = _host(monkeypatch, {"output.music": {"provider": "fake-music", "options": {"music_duration_s": 20}}})
    with pytest.raises(CapabilityUnavailableError) as e:
        host.generate(text="p", output={"modality": "music"})
    assert _refusal(e) == {"request_refused": True, "named_by": "stored_route", "named_by_source": "music_duration_s"}
    assert calls == []
    # A request field as a route option is forwarded as that field.
    host = _host(monkeypatch, {"output.music": {"provider": "fake-music", "options": {"duration_s": 20}}})
    host.generate(text="p", output={"modality": "music"})
    assert calls[-1]["duration_s"] == 20 and calls[-1]["task"] is None  # no task named: none is sent


@pytest.mark.basic
def test_lyrics_to_music_stays_distinct_on_the_output_path(monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    host = _host(monkeypatch, {})
    out = host.generate(text="p", output={"modality": "music", "task": "lyrics_to_music", "lyrics": "la la"})
    assert calls[-1]["task"] == "lyrics_to_music" and calls[-1]["lyrics"] == "la la"
    assert out.outputs["music"][0].task == "music_generation"


# --- the server ------------------------------------------------------------------------------


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.mark.basic
def test_the_route_refuses_an_unknown_task_with_400(client, monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    resp = client.post("/v1/audio/music", json={"prompt": "x", "task": "foo"})
    assert resp.status_code == 400, resp.text
    error = resp.json()["error"]
    assert error["request_refused"] is True and error["named_by_source"] == "task"
    assert "pip install" not in error["message"]


@pytest.mark.basic
def test_the_route_hands_lyrics_to_music_to_the_plugin_as_such(client, monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    resp = client.post("/v1/audio/music", json={"prompt": "x", "task": "lyrics_to_music", "lyrics": "la"})
    assert resp.status_code == 200, resp.text
    assert calls[-1]["task"] == "lyrics_to_music" and calls[-1]["lyrics"] == "la"


@pytest.mark.basic
@pytest.mark.parametrize(
    ("body", "source", "status"),
    [
        ({"music_model_id": "org/song"}, "music_model_id", 400),
        ({"music_duration_s": 20}, "music_duration_s", 400),
        ({"model": "org/song", "model_id": "org/sfx"}, "model/model_id", 400),
    ],
)
def test_the_route_refuses_host_keys_and_disagreeing_models(client, monkeypatch, body, source, status):
    calls = []
    _install(monkeypatch, calls)
    resp = client.post("/v1/audio/music", json={"prompt": "x", **body})
    assert resp.status_code == status, resp.text
    assert resp.json()["error"]["named_by_source"] == source
    assert calls == []


@pytest.mark.basic
def test_format_and_response_format_that_disagree_are_refused(client, monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    resp = client.post("/v1/audio/music", json={"prompt": "x", "format": "wav", "response_format": "mp3"})
    assert resp.status_code == 400 and "disagree" in resp.text
    resp = client.post("/v1/audio/music", json={"prompt": "x", "format": "wav", "response_format": "wav"})
    assert resp.status_code == 200 and calls[-1]["format"] == "wav"


@pytest.mark.basic
def test_a_missing_runtime_is_501(client, monkeypatch):
    calls = []
    _install(monkeypatch, calls, raises=_RuntimeMissing("Optional dependency missing (or failed to import): torch."))
    resp = client.post("/v1/audio/music", json={"prompt": "x"})
    assert resp.status_code == 501, resp.text
    assert "torch" in resp.json()["error"]["message"]


@pytest.mark.basic
@pytest.mark.parametrize("path", ["/v1/audio/music/models", "/v1/audio/music/providers", "/v1/capabilities/music/models"])
def test_the_discovery_routes_list_every_task_unless_one_is_asked(client, monkeypatch, path):
    calls = []
    _install(monkeypatch, calls)
    assert client.get(path).status_code == 200
    assert calls[-1]["task"] is None
    assert client.get(path, params={"task": "text_to_audio"}).status_code == 200
    assert calls[-1]["task"] == "text_to_audio"


@pytest.mark.basic
def test_load_time_keys_configure_the_core_and_are_not_forwarded(client, monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    resp = client.post("/v1/audio/music", json={"prompt": "x", "device": "cpu", "torch_dtype": "float32", "seed": 3})
    assert resp.status_code == 200, resp.text
    assert "device" not in calls[-1] and "torch_dtype" not in calls[-1] and calls[-1]["seed"] == 3
