"""A named capability backend is the backend that runs, or the call fails (no silent fallback).

Owner rule (2026-12-02): "if i ask to generate a music with minimax, i want it to be
generate by it or fail if there is an issue." Measured on 2.41.0:

- `CapabilityRegistry(owner, preferred_backends={"music": "minimax-music3"}).music.backend_id`
  was `abstractmusic:acemusic` (the highest-priority backend, a REMOTE service), no error:
  a preference that named no registered backend id was ignored;
- `registry.music.generate(..., provider="minimax-music3")` raised "Unknown music backend
  selector" although AbstractMusic registered `abstractmusic:minimax-music3`: selectors were
  checked against a static table that did not list it.

Every backend here is a stub registered through a fake entry point: nothing loads a model,
and the stubs record whether they were built or called.
"""

from __future__ import annotations

import importlib.metadata
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from abstractcore.capabilities.errors import CapabilityUnavailableError
from abstractcore.capabilities.music_selectors import (
    MUSIC_BACKEND_IDS,
    MUSIC_BACKEND_NAMES,
    resolve_music_backend_id,
)
from abstractcore.capabilities.registry import CapabilityRegistry
from abstractcore.capabilities.scene3d_selectors import SCENE3D_BACKEND_ALIASES, SCENE3D_BACKEND_IDS
from abstractcore.core.interface import AbstractCoreInterface
from abstractcore.core.types import GenerateResponse

# A music backend a plugin registers but no static table in core lists: the shape of
# `abstractmusic:minimax-music3` against 2.41.0, kept unlisted whatever the tables become.
UNLISTED_MUSIC = "abstractmusic:stub-unlisted-music"
UNLISTED_SCENE3D = "abstract3d:stub-unlisted-3d"
REMOTE_MUSIC = "abstractmusic:acemusic"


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
        if group == "abstractcore.capabilities_plugins":
            return list(self._eps)
        return []


class _DummyProvider(AbstractCoreInterface):
    def generate(self, prompt: str, **kwargs):
        _ = kwargs
        return GenerateResponse(content=str(prompt))

    def get_capabilities(self):
        return []

    def unload_model(self, model_name: str) -> None:
        _ = model_name
        return None


class _Stub:
    """A backend for any capability: records its builds and calls."""

    def __init__(self, backend_id: str, log: Dict[str, List[Any]]):
        self.backend_id = backend_id
        self._log = log
        log.setdefault("built", []).append(backend_id)

    def _called(self, op: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self._log.setdefault("called", []).append((self.backend_id, op))
        return {"data": self.backend_id.encode(), "op": op}

    def t2m(self, prompt, **kwargs):
        return self._called("t2m", prompt, **kwargs)

    def generate(self, prompt, **kwargs):
        return self._called("generate", prompt, **kwargs)

    def tts(self, text, **kwargs):
        return self._called("tts", text, **kwargs)

    def transcribe(self, audio, **kwargs):
        return self._called("transcribe", audio, **kwargs)

    def t2i(self, prompt, **kwargs):
        return self._called("t2i", prompt, **kwargs)

    def list_cameras(self):
        return [self._called("list_cameras")]


def _plugin(log: Dict[str, List[Any]], backends: Dict[str, List[tuple]]):
    """`backends`: {capability: [(backend_id, priority), ...]}."""

    def register(registry):
        for capability, entries in backends.items():
            for backend_id, priority in entries:
                registry.register_backend(
                    capability=capability,
                    backend_id=backend_id,
                    factory=lambda _owner, b=backend_id: _Stub(b, log),
                    priority=priority,
                )

    return _FakeEntryPoint(name="stub", value="tests.stub_backends:register", obj=register)


def _install(monkeypatch, backends: Dict[str, List[tuple]]) -> Dict[str, List[Any]]:
    log: Dict[str, List[Any]] = {}
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_plugin(log, backends)]))
    return log


def _no_global_stt_preference(monkeypatch, stt_backend_id=None):
    import abstractcore.config.manager as config_manager_module

    monkeypatch.setattr(
        config_manager_module,
        "get_config_manager",
        lambda: SimpleNamespace(config=SimpleNamespace(audio=SimpleNamespace(stt_backend_id=stt_backend_id))),
    )


_MUSIC = {"music": [(UNLISTED_MUSIC, 0), ("abstractmusic:minimax-music3", 20), (REMOTE_MUSIC, 50)]}

# One call that makes each capability select its backend.
_USE = {
    "voice": lambda reg: reg.get_voice(),
    "audio": lambda reg: reg.get_audio(),
    "vision": lambda reg: reg.get_vision(),
    "music": lambda reg: reg.get_music(),
    "scene3d": lambda reg: reg.get_scene3d(),
    "camera": lambda reg: reg.get_camera(),
}


def test_the_stub_backends_are_absent_from_every_static_table():
    """Guard for the tests below: they prove registry-driven selection only while
    these ids are in no static list core keeps."""
    assert UNLISTED_MUSIC not in MUSIC_BACKEND_IDS and "stub-unlisted-music" not in MUSIC_BACKEND_NAMES
    assert UNLISTED_SCENE3D not in SCENE3D_BACKEND_IDS and "stub-unlisted-3d" not in SCENE3D_BACKEND_ALIASES


# --- A. a stated preference never falls back ----------------------------------------------


@pytest.mark.basic
@pytest.mark.parametrize("capability", ["voice", "audio", "vision", "music", "scene3d", "camera"])
def test_an_unknown_preference_raises_and_names_the_registered_backends(monkeypatch, capability):
    log = _install(monkeypatch, {capability: [("pkg:low", 0), ("pkg:high", 50)]})
    reg = CapabilityRegistry(object(), preferred_backends={capability: "no-such-backend"})

    with pytest.raises(CapabilityUnavailableError) as e:
        _USE[capability](reg)
    message = str(e.value)
    assert "no-such-backend" in message and "is not a registered" in message
    assert "pkg:low" in message and "pkg:high" in message
    assert e.value.details["registered_backends"] == ["pkg:high", "pkg:low"]
    # Neither the highest-priority backend nor any other was built in its place.
    assert log.get("built") is None


@pytest.mark.basic
def test_an_unknown_preference_is_reported_by_status_and_backend_id(monkeypatch):
    _install(monkeypatch, _MUSIC)
    reg = CapabilityRegistry(object(), preferred_backends={"music": "no-such-backend"})

    assert reg.music.backend_id is None  # was "abstractmusic:acemusic" on 2.41.0
    music = reg.status()["capabilities"]["music"]
    assert music["selected_backend"] is None
    assert "no-such-backend" in music["selection_error"] and UNLISTED_MUSIC in music["selection_error"]


@pytest.mark.basic
def test_set_preferred_backend_to_an_unknown_backend_raises_and_names_its_source(monkeypatch):
    log = _install(monkeypatch, _MUSIC)
    reg = CapabilityRegistry(object())
    reg.set_preferred_backend("music", "minimax", source="the test")

    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.t2m("x")
    assert "'minimax'" in str(e.value) and "set by the test" in str(e.value)
    assert log.get("called") is None


@pytest.mark.basic
def test_an_ambiguous_short_preference_raises_and_names_both_candidates(monkeypatch):
    log = _install(monkeypatch, {"music": [("pkga:dup", 0), ("pkgb:dup", 0), (REMOTE_MUSIC, 50)]})
    reg = CapabilityRegistry(object(), preferred_backends={"music": "dup"})

    with pytest.raises(CapabilityUnavailableError) as e:
        reg.get_music()
    assert "more than one" in str(e.value) and "pkga:dup" in str(e.value) and "pkgb:dup" in str(e.value)
    assert e.value.details["candidates"] == ["pkga:dup", "pkgb:dup"]
    assert log.get("built") is None


@pytest.mark.basic
def test_create_llm_music_backend_that_names_no_backend_raises_and_names_it(monkeypatch):
    log = _install(monkeypatch, _MUSIC)
    _no_global_stt_preference(monkeypatch)
    llm = _DummyProvider(model="dummy", music_backend="minimax-music-3")  # misspelled

    with pytest.raises(CapabilityUnavailableError) as e:
        llm.music.t2m("a song")
    message = str(e.value)
    assert "'minimax-music-3'" in message and "set by music_backend" in message
    assert "abstractmusic:minimax-music3" in message and "minimax-music3" in message
    assert log.get("called") is None


@pytest.mark.basic
def test_a_config_stt_backend_id_that_names_no_backend_raises_and_names_the_config_key(monkeypatch):
    log = _install(monkeypatch, {"audio": [("a", 0), ("b", 10)]})
    _no_global_stt_preference(monkeypatch, stt_backend_id="c")
    llm = _DummyProvider(model="dummy")

    with pytest.raises(CapabilityUnavailableError) as e:
        llm.audio.transcribe(b"123")
    assert "'c'" in str(e.value) and "audio.stt_backend_id" in str(e.value)
    assert log.get("called") is None


@pytest.mark.basic
def test_with_no_preference_the_highest_priority_backend_still_serves(monkeypatch):
    _install(monkeypatch, _MUSIC)
    reg = CapabilityRegistry(object())
    assert reg.music.backend_id == REMOTE_MUSIC


# --- B. selectors resolve against the REGISTERED backends ---------------------------------


@pytest.mark.basic
@pytest.mark.parametrize("selector", ["stub-unlisted-music", "Stub_Unlisted_Music", UNLISTED_MUSIC])
def test_a_preference_selects_a_registered_backend_no_static_table_lists(monkeypatch, selector):
    log = _install(monkeypatch, _MUSIC)
    reg = CapabilityRegistry(object(), preferred_backends={"music": selector})

    assert reg.music.backend_id == UNLISTED_MUSIC
    assert reg.music.t2m("x")["data"] == UNLISTED_MUSIC.encode()
    assert log["built"] == [UNLISTED_MUSIC]


@pytest.mark.basic
@pytest.mark.parametrize("selector", ["minimax-music3", "abstractmusic:minimax-music3", "stub-unlisted-music"])
def test_create_llm_music_backend_short_name_selects_that_backend(monkeypatch, selector):
    """`create_llm(..., music_backend="minimax-music3")` selected `abstractmusic:acemusic` on 2.41.0."""
    log = _install(monkeypatch, _MUSIC)
    _no_global_stt_preference(monkeypatch)
    llm = _DummyProvider(model="dummy", music_backend=selector)

    expected = selector if ":" in selector else f"abstractmusic:{selector}"
    assert llm.capabilities.status()["capabilities"]["music"]["selected_backend"] == expected
    assert llm.music.t2m("x")["data"] == expected.encode()
    assert log["built"] == [expected]


@pytest.mark.basic
@pytest.mark.parametrize(
    "selector, expected",
    [
        ("stub-unlisted-music", UNLISTED_MUSIC),
        (UNLISTED_MUSIC, UNLISTED_MUSIC),
        ("minimax-music3", "abstractmusic:minimax-music3"),
        ("abstractmusic:minimax-music3", "abstractmusic:minimax-music3"),
    ],
)
def test_per_request_provider_routes_to_a_registered_backend(monkeypatch, selector, expected):
    log = _install(monkeypatch, _MUSIC)
    reg = CapabilityRegistry(object())

    out = reg.music.generate("x", provider=selector)
    assert out["data"] == expected.encode()
    assert out["backend_id"] == expected
    assert log["called"] == [(expected, "generate")]


@pytest.mark.basic
@pytest.mark.parametrize("selector", ["no-such-backend", "abstractmusic:no-such-backend", "minimax"])
def test_an_unknown_per_request_provider_still_raises_and_lists_the_registered_backends(monkeypatch, selector):
    log = _install(monkeypatch, _MUSIC)
    reg = CapabilityRegistry(object())

    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("x", provider=selector)
    message = str(e.value)
    assert "Unknown music backend selector" in message and repr(selector) in message
    for backend_id in (UNLISTED_MUSIC, "abstractmusic:minimax-music3", REMOTE_MUSIC):
        assert backend_id in message
    assert log.get("built") is None


@pytest.mark.basic
def test_a_known_backend_this_install_does_not_register_is_refused_with_the_install_hint(monkeypatch):
    log = _install(monkeypatch, {"music": [(REMOTE_MUSIC, 50)]})
    reg = CapabilityRegistry(object())

    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("x", provider="minimax-music3")
    assert "pip install -U abstractcore" in str(e.value)
    assert log.get("built") is None


@pytest.mark.basic
@pytest.mark.parametrize("selector", ["stub-unlisted-3d", UNLISTED_SCENE3D])
def test_scene3d_provider_routes_to_a_registered_backend_no_alias_lists(monkeypatch, selector):
    """2.41.0 refused `provider="stub-unlisted-3d"` although `abstract3d:stub-unlisted-3d` was registered."""
    log = _install(monkeypatch, {"scene3d": [(UNLISTED_SCENE3D, 0), ("abstract3d:triposr", 10)]})
    reg = CapabilityRegistry(object())

    out = reg.scene3d.generate("a lamp", provider=selector)
    assert out["backend_id"] == UNLISTED_SCENE3D
    assert log["called"] == [(UNLISTED_SCENE3D, "generate")]


@pytest.mark.basic
def test_scene3d_alias_selects_only_a_registered_target(monkeypatch):
    log = _install(monkeypatch, {"scene3d": [("abstract3d:triposr", 10)]})
    reg = CapabilityRegistry(object())

    with pytest.raises(CapabilityUnavailableError) as e:
        reg.scene3d.generate("a lamp", provider="trellis2")  # alias of abstract3d:trellis2-local, not registered
    assert "abstract3d:triposr" in str(e.value)
    assert log.get("built") is None


@pytest.mark.basic
def test_scene3d_short_name_preference_selects_that_backend(monkeypatch):
    _install(monkeypatch, {"scene3d": [(UNLISTED_SCENE3D, 0), ("abstract3d:triposr", 10)]})
    reg = CapabilityRegistry(object(), preferred_backends={"scene3d": "stub-unlisted-3d"})
    assert reg.scene3d.backend_id == UNLISTED_SCENE3D


def test_the_registry_free_music_helper_never_skips_an_unknown_selector_for_a_later_one():
    # 2.41.0 returned "abstractmusic:acestep" here: the unknown first selector was skipped.
    assert resolve_music_backend_id("no-such-backend", "acestep") is None
    assert resolve_music_backend_id("acestep") == "abstractmusic:acestep"
    assert resolve_music_backend_id("stub-unlisted-music", registered_ids=[UNLISTED_MUSIC]) == UNLISTED_MUSIC


# --- the server's /v1/audio/music selector ---------------------------------------------------


@pytest.fixture()
def music_server(monkeypatch):
    from fastapi.testclient import TestClient

    import abstractcore.server.audio_endpoints as ae
    from abstractcore.server.app import app

    for name in ("ABSTRACTCORE_AUTH_TOKEN", "ACEMUSIC_API_KEY", "ELEVENLABS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ae, "_CORE", None)
    log = _install(monkeypatch, _MUSIC)
    return TestClient(app), ae, log


@pytest.mark.basic
@pytest.mark.parametrize("selector", ["stub-unlisted-music", UNLISTED_MUSIC])
def test_server_selector_resolves_a_registered_backend(music_server, selector):
    _client, ae, _log = music_server
    assert ae._requested_music_backend({"provider": selector}) == UNLISTED_MUSIC
    assert ae._requested_music_backend({}, path_provider="minimax-music3") == "abstractmusic:minimax-music3"


@pytest.mark.basic
def test_server_selector_refusal_lists_the_registered_backends(music_server):
    from fastapi import HTTPException

    _client, ae, _log = music_server
    with pytest.raises(HTTPException) as e:
        ae._requested_music_backend({"provider": "no-such-backend"})
    assert e.value.status_code == 400
    detail = str(e.value.detail)
    assert "no-such-backend" in detail
    for name in (UNLISTED_MUSIC, "stub-unlisted-music", "minimax-music3", "acemusic"):
        assert name in detail
    # Never the static list of 2.41.0 ("Known selectors: acemusic, acestep, ...").
    assert "acestep" not in detail


@pytest.mark.basic
@pytest.mark.parametrize(
    "path, body",
    [
        ("/v1/audio/music", {"prompt": "x", "provider": "stub-unlisted-music"}),
        ("/stub-unlisted-music/v1/audio/music", {"prompt": "x"}),
    ],
)
def test_server_music_request_runs_the_registered_backend_it_names(music_server, path, body):
    client, _ae, log = music_server
    resp = client.post(path, json=body)
    assert resp.status_code == 200, resp.text[:300]
    assert resp.content == UNLISTED_MUSIC.encode()
    assert log["called"] == [(UNLISTED_MUSIC, "generate")]


@pytest.mark.basic
def test_server_refuses_a_body_provider_that_contradicts_the_route_prefix(music_server):
    """2.41.0 ran the body's backend and ignored the route prefix the caller also named."""
    client, ae, log = music_server
    resp = client.post("/acemusic/v1/audio/music", json={"prompt": "x", "provider": "stub-unlisted-music"})
    assert resp.status_code == 400, resp.text[:300]
    assert "two music backends" in resp.text and REMOTE_MUSIC in resp.text and UNLISTED_MUSIC in resp.text
    assert log.get("called") is None
    # The same backend named twice is not a contradiction.
    assert ae._requested_music_backend({"provider": UNLISTED_MUSIC}, path_provider="stub-unlisted-music") == UNLISTED_MUSIC


# --- the config materializer (weights probe of a music route) ------------------------------


@pytest.mark.basic
def test_materializer_probes_a_registered_music_backend_no_static_table_lists(monkeypatch):
    from abstractcore.config import model_materializer as mm

    _install(monkeypatch, _MUSIC)
    assert mm._music_backend("stub-unlisted-music") == "stub-unlisted-music"
    assert mm._hf_repo_for("stub-unlisted-music", "org/some-music-model") == ("org/some-music-model", "repo id")
    assert mm._hf_repo_for("minimax-music3", "MiniMaxAI/MiniMax-Music3") == ("MiniMaxAI/MiniMax-Music3", "repo id")
    assert mm._engine_is_relay("acemusic") is True


@pytest.mark.basic
def test_materializer_does_not_treat_an_unregistered_name_as_a_music_backend(monkeypatch):
    from abstractcore.config import model_materializer as mm

    _install(monkeypatch, {"music": [(REMOTE_MUSIC, 50)]})
    # acestep is in core's static table but this install registers no such backend.
    assert mm._music_backend("acestep") is None
    assert mm._hf_repo_for("acestep", "ACE-Step/acestep-v15-xl-turbo-diffusers") is None
