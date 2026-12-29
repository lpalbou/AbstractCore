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
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from abstractcore.capabilities.backend_selectors import NAMED_BY_REQUEST
from abstractcore.capabilities.errors import CapabilityUnavailableError
from abstractcore.capabilities.music_selectors import resolve_music_backend_id
from abstractcore.capabilities.registry import CapabilityRegistry, StoredRoute
from abstractcore.capabilities.scene3d_selectors import SCENE3D_BACKEND_ALIASES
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


class _DeclaringStub(_Stub):
    """A stub whose `provider_details` declares models, the way AbstractMusic's records do
    (`backend_id`, `remote`, `metadata.models`, `metadata.cached_models`)."""

    declarations: Dict[str, Dict[str, Any]] = {}

    def provider_details(self, task=None):
        self._log.setdefault("discovery", []).append(self.backend_id)
        out = []
        for backend_id, d in self.declarations.items():
            if d.get("answered_by", backend_id) != self.backend_id:
                continue
            if d.get("raises"):
                raise RuntimeError(d["raises"])
            out.append(
                {
                    "provider_id": backend_id.rsplit(":", 1)[-1],
                    "backend_id": backend_id,
                    "remote": bool(d.get("remote", False)),
                    "installed": d.get("installed", True),
                    "metadata": {
                        "models": list(d.get("models", [])),
                        "cached_models": list(d.get("cached", [])),
                        "reason": d.get("reason", ""),
                        "detail": d.get("detail", ""),
                    },
                }
            )
        return out

    def available_providers(self, task=None):
        return self.provider_details(task=task)

    def list_models(self, task=None, provider=None, provider_id=None):
        return [{"model_id": m, "backend_id": r["backend_id"]} for r in self.provider_details() for m in r["metadata"]["models"]]


def _plugin(log: Dict[str, List[Any]], backends: Dict[str, List[tuple]], declarations=None):
    """`backends`: {capability: [(backend_id, priority), ...]}; `declarations`:
    {backend_id: {"models": [...], "remote": bool, "cached": [...], "answered_by": backend_id}}."""

    declaring = type("_Declaring", (_DeclaringStub,), {"declarations": dict(declarations or {})})
    answering = {d.get("answered_by", b) for b, d in (declarations or {}).items()}

    def register(registry):
        for capability, entries in backends.items():
            for backend_id, priority in entries:
                cls = declaring if backend_id in answering else _Stub

                def factory(owner, b=backend_id, c=cls):
                    log.setdefault("owners", []).append((b, getattr(owner, "config", None)))
                    return c(b, log)

                registry.register_backend(capability=capability, backend_id=backend_id, factory=factory, priority=priority)
                declared = (declarations or {}).get(backend_id)
                if declared is not None and "models" in declared:
                    # Declared at registration, as a plugin does (`declare_models`), with what an
                    # explicit download of a model fetches when the declaration says (`downloads`).
                    models = declared["models"]
                    if "downloads" in declared:
                        downloads = declared["downloads"]
                        models = {m: ({"download": downloads[m]} if m in downloads else None) for m in models}
                    registry.declare_models(capability, backend_id, models, remote=declared.get("remote"))

    return _FakeEntryPoint(name="stub", value="tests.stub_backends:register", obj=register)


def _install(monkeypatch, backends: Dict[str, List[tuple]], declarations=None) -> Dict[str, List[Any]]:
    from abstractcore.config import model_materializer as mm

    log: Dict[str, List[Any]] = {}
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_plugin(log, backends, declarations)]))
    monkeypatch.setattr(mm, "_CAPABILITY_VIEW", None)  # the materializer's view is per process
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
    """Guard for the tests below: no table of music backends exists; scene3d keeps only
    abstract3d's aliases, which do not name the stubs."""
    assert "stub-unlisted-3d" not in SCENE3D_BACKEND_ALIASES and UNLISTED_SCENE3D not in SCENE3D_BACKEND_ALIASES.values()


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


def test_a_name_this_install_does_not_register_is_refused_with_the_registered_list(monkeypatch):
    """No table of what a plugin "provides" decides wording: the refusal lists what is
    registered (no install hint when the capability has backends)."""
    log = _install(monkeypatch, {"music": [(REMOTE_MUSIC, 50)]})
    reg = CapabilityRegistry(object())

    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("x", provider="minimax-music3")
    assert REMOTE_MUSIC in str(e.value) and e.value.install_hint is None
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


def test_the_music_helper_resolves_against_registered_ids_only():
    assert resolve_music_backend_id("stub-unlisted-music", registered_ids=[UNLISTED_MUSIC]) == UNLISTED_MUSIC
    with pytest.raises(ValueError):
        resolve_music_backend_id("acestep", registered_ids=[UNLISTED_MUSIC])  # no table of "known" names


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

    _install(monkeypatch, _MUSIC, {REMOTE_MUSIC: {"models": ["acemusic/ace-step-api"], "remote": True}})
    assert mm._music_backend("stub-unlisted-music") == "stub-unlisted-music"
    assert mm._hf_repo_for("stub-unlisted-music", "org/some-music-model") == ("org/some-music-model", "repo id")
    assert mm._hf_repo_for("minimax-music3", "MiniMaxAI/MiniMax-Music3") == ("MiniMaxAI/MiniMax-Music3", "repo id")
    # Remote because its plugin's record says so, not because a list in core names it.
    assert mm._engine_is_relay("acemusic") is True
    assert mm._engine_is_relay("stub-unlisted-music") is False


@pytest.mark.basic
def test_materializer_does_not_treat_an_unregistered_name_as_a_music_backend(monkeypatch):
    from abstractcore.config import model_materializer as mm

    _install(monkeypatch, {"music": [(REMOTE_MUSIC, 50)]})
    # acestep is in core's static table but this install registers no such backend.
    assert mm._music_backend("acestep") is None
    assert mm._hf_repo_for("acestep", "ACE-Step/acestep-v15-xl-turbo-diffusers") is None


# --- a MODEL selects the backend that declares it -----------------------------------------------

MM = "abstractmusic:minimax-music3"
MM_MODEL = "AbstractFramework/minimax-music3-8bit"
HIGH = "abstractmusic:stub-high"  # highest priority, declares its own model only
_DECLARING = {"music": [(MM, 20), (HIGH, 30), (REMOTE_MUSIC, -10), (UNLISTED_MUSIC, 0)]}
_DECLS = {
    MM: {"models": [MM_MODEL, "MiniMaxAI/MiniMax-Music3"], "cached": [MM_MODEL], "reason": "", "answered_by": HIGH},
    HIGH: {"models": ["org/high-model"], "cached": []},
    REMOTE_MUSIC: {"models": ["acemusic/ace-step-api"], "remote": True, "answered_by": HIGH},
}


@pytest.mark.basic
@pytest.mark.parametrize("call", ["generate", "t2m"])
@pytest.mark.parametrize("model_key", ["model", "model_id"])
def test_a_request_model_selects_the_backend_that_declares_it_not_the_highest_priority(monkeypatch, call, model_key):
    log = _install(monkeypatch, _DECLARING, _DECLS)
    reg = CapabilityRegistry(object())

    getattr(reg.music, call)("x", **{model_key: MM_MODEL})
    assert log["called"] == [(MM, call)]


@pytest.mark.basic
def test_a_model_matches_case_insensitively_only_when_no_exact_match(monkeypatch):
    log = _install(monkeypatch, _DECLARING, _DECLS)
    reg = CapabilityRegistry(object())
    assert reg.select_backend_id("music", model="abstractframework/MINIMAX-music3-8bit") == MM
    assert log.get("called") is None


@pytest.mark.basic
def test_declarations_come_from_registration_and_build_no_backend(monkeypatch):
    """`declared_models` is what plugins declared at registration; no backend is built to
    answer it, and a backend that declared nothing is absent (a model never selects it)."""
    log = _install(monkeypatch, _DECLARING, _DECLS)
    reg = CapabilityRegistry(SimpleNamespace(config={"music_model_id": "org/host-configured"}))

    declared = reg.declared_models("music")
    assert declared[MM]["models"] == [MM_MODEL, "MiniMaxAI/MiniMax-Music3"]
    assert declared[REMOTE_MUSIC]["remote"] is True
    assert UNLISTED_MUSIC not in declared
    assert log.get("owners") is None
    # A declared model whose weights are not here still reaches its own backend (which
    # then reports the missing weights), never "unknown model".
    assert reg.select_backend_id("music", model="MiniMaxAI/MiniMax-Music3") == MM


@pytest.mark.basic
def test_config_music_model_id_selects_the_declaring_backend(monkeypatch):
    log = _install(monkeypatch, _DECLARING, _DECLS)
    _no_global_stt_preference(monkeypatch)
    llm = _DummyProvider(model="dummy", music_model_id=MM_MODEL)

    assert llm.capabilities.status()["capabilities"]["music"]["selected_backend"] == MM
    assert llm.music.backend_id == MM
    llm.music.t2m("x")
    assert log["called"] == [(MM, "t2m")]


@pytest.mark.basic
def test_a_request_model_wins_over_the_config_model_when_no_backend_is_named(monkeypatch):
    log = _install(monkeypatch, _DECLARING, _DECLS)
    _no_global_stt_preference(monkeypatch)
    llm = _DummyProvider(model="dummy", music_model_id="org/high-model")

    llm.music.generate("x", model=MM_MODEL)
    assert log["called"] == [(MM, "generate")]


@pytest.mark.basic
@pytest.mark.parametrize("where", ["request", "config"])
def test_a_model_no_backend_declares_is_refused_and_names_the_declared_models(monkeypatch, where):
    log = _install(monkeypatch, _DECLARING, _DECLS)
    _no_global_stt_preference(monkeypatch)
    if where == "request":
        llm, kwargs, source = _DummyProvider(model="dummy"), {"model": "org/unknown"}, "set by model"
    else:
        llm, kwargs, source = _DummyProvider(model="dummy", music_model_id="org/unknown"), {}, "set by music_model_id"

    with pytest.raises(CapabilityUnavailableError) as e:
        llm.music.generate("x", **kwargs)
    message = str(e.value)
    assert "'org/unknown'" in message and source in message and "No registered music backend declares" in message
    assert MM_MODEL in message and "org/high-model" in message
    assert e.value.details["candidates"] == []
    assert log.get("called") is None


@pytest.mark.basic
def test_a_model_several_backends_declare_is_refused_and_a_preference_disambiguates(monkeypatch):
    decls = dict(_DECLS, **{UNLISTED_MUSIC: {"models": [MM_MODEL]}})
    log = _install(monkeypatch, _DECLARING, decls)

    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object()).music.generate("x", model=MM_MODEL)
    assert "more than one" in str(e.value) and MM in str(e.value) and UNLISTED_MUSIC in str(e.value)
    assert e.value.details["candidates"] == sorted([MM, UNLISTED_MUSIC])
    assert log.get("called") is None

    CapabilityRegistry(object(), preferred_backends={"music": "stub-unlisted-music"}).music.generate("x", model=MM_MODEL)
    assert log["called"] == [(UNLISTED_MUSIC, "generate")]


@pytest.mark.basic
@pytest.mark.parametrize("selector", [{"provider": "stub-high"}, {"backend": HIGH}])
def test_a_named_backend_and_a_model_another_backend_declares_are_refused(monkeypatch, selector):
    log = _install(monkeypatch, _DECLARING, _DECLS)
    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object()).music.generate("x", model=MM_MODEL, **selector)
    assert HIGH in str(e.value) and MM_MODEL in str(e.value) and "does not run model" in str(e.value)
    assert log.get("called") is None


@pytest.mark.basic
def test_a_request_model_wins_over_the_host_preference(monkeypatch):
    """What the request names wins over what the host stores: the stored preference
    (`stub-high`) applies only to what the request leaves unnamed."""
    log = _install(monkeypatch, _DECLARING, _DECLS)
    reg = CapabilityRegistry(object(), preferred_backends={"music": "stub-high"}, preferred_backend_sources={"music": "the test"})
    out = reg.music.generate("x", model=MM_MODEL)
    assert out["backend_id"] == MM
    reg.music.generate("y")
    assert log["called"] == [(MM, "generate"), (HIGH, "generate")]


@pytest.mark.basic
def test_a_model_no_backend_declares_goes_only_to_a_preferred_backend_that_runs_any_checkpoint(monkeypatch):
    """Rule (level 2, declared by none): the host's preference, else the route's backend,
    receives it ONLY IF its declaration is empty or absent; otherwise refused."""
    log = _install(monkeypatch, _DECLARING, _DECLS)
    declaring = CapabilityRegistry(object(), preferred_backends={"music": "stub-high"})
    with pytest.raises(CapabilityUnavailableError) as e:
        declaring.music.generate("z", model="org/custom-ckpt")
    assert "'org/custom-ckpt'" in str(e.value) and e.value.named_by == "request"
    generic = CapabilityRegistry(object(), preferred_backends={"music": "stub-unlisted-music"})
    generic.music.generate("z", model="org/custom-ckpt")
    assert log["called"] == [(UNLISTED_MUSIC, "generate")]


@pytest.mark.basic
def test_an_unresolvable_preference_still_fails_a_request_with_an_undeclared_model(monkeypatch):
    log = _install(monkeypatch, _DECLARING, _DECLS)
    reg = CapabilityRegistry(object(), preferred_backends={"music": "nope"}, preferred_backend_sources={"music": "the test"})
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("x", model="org/custom-ckpt")
    assert "'nope'" in str(e.value) and "set by the test" in str(e.value)
    assert log.get("called") is None


@pytest.mark.basic
def test_a_named_backend_receives_a_model_no_backend_declares(monkeypatch):
    """A checkpoint no backend declares is the named backend's to accept or refuse."""
    log = _install(monkeypatch, _DECLARING, _DECLS)
    out = CapabilityRegistry(object()).music.generate("x", provider="stub-unlisted-music", model="org/custom-ckpt")
    assert out["backend_id"] == UNLISTED_MUSIC
    assert log["called"] == [(UNLISTED_MUSIC, "generate")]


@pytest.mark.basic
def test_the_music_backend_host_config_key_is_not_a_request_selector(monkeypatch):
    log = _install(monkeypatch, _DECLARING, _DECLS)
    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object()).music.generate("x", music_backend="stub-high")
    assert "provider" in str(e.value)
    assert log.get("called") is None


# --- the materializer reads the plugin's own judgement --------------------------------------------


@pytest.mark.basic
def test_materializer_probe_of_a_declared_music_model_follows_the_plugins_cached_models(monkeypatch):
    from abstractcore.config import model_materializer as mm

    _install(monkeypatch, _DECLARING, _DECLS)
    present = mm.probe("minimax-music3", MM_MODEL)
    assert present.status == mm.PRESENCE_INSTALLED and "cached_models" in present.evidence
    absent = mm.probe("minimax-music3", "MiniMaxAI/MiniMax-Music3")
    assert absent.status == mm.PRESENCE_ABSENT
    assert absent.downloadable is False and "abstractmusic" in (absent.instruction or "")
    assert mm.probe("acemusic", "acemusic/ace-step-api").status == mm.PRESENCE_NOT_APPLICABLE


@pytest.mark.basic
def test_materializer_never_downloads_a_music_backend_it_has_no_whole_repository_row_for(monkeypatch):
    from abstractcore.config import model_materializer as mm

    _install(monkeypatch, _DECLARING, _DECLS)

    def _no_download(*args, **kwargs):
        raise AssertionError("a download started")

    monkeypatch.setattr(mm, "_download_huggingface", _no_download)
    for pid in ("minimax-music3", "stub-unlisted-music"):
        outcome = mm.download(pid, "MiniMaxAI/MiniMax-Music3")
        assert outcome.ok is False and outcome.status == "failed"
        assert "does not download" in outcome.message and "abstractmusic" in (outcome.instruction or "")
    assert "minimax-music3" not in mm.supported_providers()  # no backend is hard-coded


# --- adversarial review 2026-12-02: one precedence, every entry point -------------------------
# request > host construction > stored route / default; a lower level never overrides a
# higher one; a name at the deciding level that selects nothing is refused.

_ROUTED = {"music": [(MM, 20), (HIGH, 30), (UNLISTED_MUSIC, 0)], "scene3d": [("abstract3d:triposr", 10), ("abstract3d:trellis2-local", 5)]}


def _host(monkeypatch, routes=None, **config):
    from abstractcore.providers.capability_host import create_capability_host

    _no_global_stt_preference(monkeypatch)
    scoped = {"output.music": {"source": "not_configured"}, "output.sound": {"source": "not_configured"}, "output.scene3d": {"source": "not_configured"}}
    scoped.update(routes or {})
    return create_capability_host(_abstractcore_capability_defaults=scoped, **config)


def _ran(host, **spec):
    modality = spec.pop("modality", "music")
    out = host.generate(text="p", output={"modality": modality, **spec})
    return out.outputs[modality][0].backend_id


@pytest.mark.basic
def test_a_host_preference_is_never_overridden_by_a_stored_route(monkeypatch):
    """Review blocker 1: the route's provider used to become a per-request provider and
    replace the host's named backend (it reached a REMOTE service)."""
    log = _install(monkeypatch, _ROUTED, _DECLS)
    route = {"output.music": {"provider": "stub-high", "model": "org/high-model"}}
    for name in ("minimax-music3", MM):
        assert _ran(_host(monkeypatch, route, music_backend=name)) == MM
        assert _ran(_host(monkeypatch, route, capabilities_preferred_backends={"music": name})) == MM
    assert {bid for bid, _op in log["called"]} == {MM}


@pytest.mark.basic
def test_the_route_model_goes_only_to_the_routes_own_backend(monkeypatch):
    seen = []
    _install(monkeypatch, _ROUTED, _DECLS)
    original = _Stub._called

    def recording(self, op, *args, **kwargs):
        seen.append((self.backend_id, kwargs.get("model")))
        return original(self, op, *args, **kwargs)

    monkeypatch.setattr(_Stub, "_called", recording)
    route = {"output.music": {"provider": "stub-high", "model": "org/high-model"}}
    _ran(_host(monkeypatch, route, music_backend=MM))
    _ran(_host(monkeypatch, route))
    assert seen == [(MM, None), (HIGH, "org/high-model")]


@pytest.mark.basic
def test_the_request_beats_the_route_and_a_stale_route_breaks_nothing_it_does_not_decide(monkeypatch):
    log = _install(monkeypatch, _ROUTED, _DECLS)
    assert _ran(_host(monkeypatch, {"output.music": {"provider": "stub-high"}}), provider="minimax-music3") == MM
    assert _ran(_host(monkeypatch, {"output.music": {"provider": "typo"}}), provider="minimax-music3") == MM
    assert _ran(_host(monkeypatch, {"output.music": {"provider": "typo"}}), model=MM_MODEL) == MM
    assert _ran(_host(monkeypatch, {"output.music": {"provider": "stub-high"}})) == HIGH
    with pytest.raises(CapabilityUnavailableError, match="configured output route.*'typo'"):
        _ran(_host(monkeypatch, {"output.music": {"provider": "typo"}}))
    assert [bid for bid, _ in log["called"]] == [MM, MM, MM, HIGH]


@pytest.mark.basic
def test_scene3d_follows_the_same_precedence(monkeypatch):
    log = _install(monkeypatch, _ROUTED, _DECLS)
    route = {"output.scene3d": {"provider": "triposr"}}
    assert _ran(_host(monkeypatch, route, capabilities_preferred_backends={"scene3d": "trellis2"}), modality="scene3d") == "abstract3d:trellis2-local"
    with pytest.raises(CapabilityUnavailableError, match="'typo'"):
        _ran(_host(monkeypatch, route, capabilities_preferred_backends={"scene3d": "typo"}), modality="scene3d")
    assert _ran(_host(monkeypatch, route), modality="scene3d") == "abstract3d:triposr"
    assert [bid for bid, _ in log["called"]] == ["abstract3d:trellis2-local", "abstract3d:triposr"]


@pytest.mark.basic
@pytest.mark.parametrize(
    "call",
    [
        lambda reg: reg.music.t2m("x", provider=["minimax-music3"]),
        lambda reg: reg.music.generate("x", provider=123),
        lambda reg: reg.music.generate("x", provider="   "),
        lambda reg: reg.music.generate("x", backend={"id": MM}),
        lambda reg: reg.music.generate("x", backend_id=MM),
        lambda reg: reg.music.t2m("x", engine="minimax-music3"),
        lambda reg: reg.music.generate("x", model=["org/m"]),
        lambda reg: reg.scene3d.generate("x", provider=["triposr"]),
        lambda reg: reg.scene3d.generate("x", provider="  "),
    ],
)
def test_every_selector_keyword_is_resolved_or_refused_by_type(monkeypatch, call):
    """Review item 3/12: a non-string or blank selector, or an unknown selector keyword,
    used to reach the default backend as a stray keyword."""
    log = _install(monkeypatch, _ROUTED, _DECLS)
    with pytest.raises(CapabilityUnavailableError):
        call(CapabilityRegistry(object()))
    assert log.get("called") is None


@pytest.mark.basic
def test_t2m_resolves_its_provider(monkeypatch):
    log = _install(monkeypatch, _ROUTED, _DECLS)
    CapabilityRegistry(object()).music.t2m("x", provider="minimax-music3")
    assert log["called"] == [(MM, "t2m")]


@pytest.mark.basic
def test_preference_inputs_none_means_none_and_malformed_ones_are_refused_when_used(monkeypatch):
    """Review items 8 (round 2): a preference is checked against what is REGISTERED, and by
    type, when the capability is used; a preference for a capability nothing registers is
    reported (`status()["unused_preferences"]`, `selection_problem`) and the host's own
    config is never rewritten."""
    _install(monkeypatch, {**_ROUTED, "video": [("pkg:one", 0)]}, _DECLS)
    assert CapabilityRegistry(object(), preferred_backends={"music": None}).music.backend_id == HIGH
    assert CapabilityRegistry(object(), preferred_backends={"music": ""}).music.backend_id == HIGH
    for value in (123, ["minimax-music3"], "   "):
        reg = CapabilityRegistry(object(), preferred_backends={"music": value})
        with pytest.raises(CapabilityUnavailableError) as e:
            reg.music.generate("x")
        assert (e.value.request_refused, e.value.named_by) == (True, "host")
    # A capability a plugin registered (no fixed list of families) is a valid key.
    assert CapabilityRegistry(object(), preferred_backends={"video": "one"}).select_backend_id("video") == "pkg:one"
    reg = CapabilityRegistry(object(), preferred_backends={"Music": "minimax-music3"})
    assert reg.status()["unused_preferences"] == ["Music"]
    assert reg.selection_problem("Music")["request_refused"] is True
    _no_global_stt_preference(monkeypatch)
    host = _DummyProvider(model="dummy", music_backend="minimax-music3", capabilities_preferred_backends={"scene3d": "triposr"})
    host.capabilities.select_backend_id("music")
    assert host.config["music_backend"] == "minimax-music3"  # never rewritten
    for config in ({"music_backend": 123}, {"music_backend": "  "}):
        with pytest.raises(CapabilityUnavailableError):
            _DummyProvider(model="dummy", **config).music.generate("x")
    reg = CapabilityRegistry(object())
    reg.set_preferred_backend("music", 42)
    with pytest.raises(CapabilityUnavailableError):
        reg.music.generate("x")
    reg.set_preferred_backend("music", "minimax-music3", source="the test")
    reg.set_preferred_backend("music", "nope")  # no source: the stale one is not kept (M17)
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("x")
    assert "the test" not in str(e.value)
    reg.set_preferred_backend("music", None)
    assert reg.music.backend_id == HIGH


@pytest.mark.basic
def test_discovery_answers_with_a_bad_preference_and_reports_it(monkeypatch):
    """Review item 7: discovery used to raise for every family; generation still refuses."""
    _install(monkeypatch, _ROUTED, _DECLS)
    reg = CapabilityRegistry(object(), preferred_backends={"music": "typo", "scene3d": "typo"}, preferred_backend_sources={"music": "the test"})
    assert {p["backend_id"] for p in reg.available_providers("music")} >= {MM, HIGH}
    assert {m["backend_id"] for m in reg.list_models("music")} >= {MM, HIGH}
    reg.list_operations("music")
    reg.list_operations("scene3d")
    problem = reg.selection_problem("music")
    assert problem["provider"] == "typo" and (problem["named_by"], problem["named_by_source"]) == ("host", "the test")
    assert MM in problem["registered_backends"]
    assert reg.music.capability_catalog()["selection_error"]["provider"] == "typo"
    with pytest.raises(CapabilityUnavailableError):
        reg.music.generate("x")


# --- name resolution edge cases (surviving mutations M03, M04, M05, M14) ----------------------


@pytest.mark.basic
@pytest.mark.parametrize(
    "registered, selector",
    [
        (["pkga:Dup_Name", "pkgb:dup-name"], "pkga:dup-name"),  # M03: equal after normalization
        (["Minimax_Music3", MM], "minimax-music3"),  # review 11: a bare id and a short name
    ],
)
def test_ids_equal_after_normalization_are_an_ambiguity(registered, selector):
    from abstractcore.capabilities.backend_selectors import BackendSelectorError, resolve_backend_selector

    if selector == "pkga:dup-name":
        registered, selector = ["pkga:Dup_Name", "pkga:dup-name"], "PKGA:dup_name"  # an exact id would select itself
    with pytest.raises(BackendSelectorError) as e:
        resolve_backend_selector("music", selector, registered)
    assert len(e.value.candidates) == 2


@pytest.mark.basic
@pytest.mark.parametrize("selector", ["music3", "audio", "minimax", "stable", "music", "abstractmusic"])
def test_a_short_name_matches_the_whole_name_part_only(selector):
    """M04/M05: no suffix, prefix or substring match."""
    from abstractcore.capabilities.backend_selectors import BackendSelectorError, resolve_backend_selector

    with pytest.raises(BackendSelectorError):
        resolve_backend_selector("music", selector, [MM, "abstractmusic:stable-audio"])


@pytest.mark.basic
def test_a_scene3d_preference_selects_by_alias_when_its_target_is_registered(monkeypatch):
    """M14: the preference path uses the capability's aliases too."""
    _install(monkeypatch, _ROUTED, _DECLS)
    assert CapabilityRegistry(object(), preferred_backends={"scene3d": "trellis2"}).scene3d.backend_id == "abstract3d:trellis2-local"


# --- server -----------------------------------------------------------------------------------


@pytest.fixture()
def routed_server(monkeypatch):
    from fastapi.testclient import TestClient

    import abstractcore.server.audio_endpoints as ae
    from abstractcore.server.app import app

    for name in ("ABSTRACTCORE_AUTH_TOKEN", "ACEMUSIC_API_KEY", "ELEVENLABS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ae, "_CORE", None)
    config = {}
    monkeypatch.setattr(ae, "_capability_config", lambda: dict(config))
    log = _install(monkeypatch, _ROUTED, _DECLS)
    return TestClient(app), ae, log, config


@pytest.mark.basic
def test_server_core_follows_a_route_changed_or_removed_while_it_runs(routed_server):
    """Review blocker 2: the shared core kept the configured preference for its lifetime."""
    client, ae, log, config = routed_server
    config["music_backend"] = "stub-high"
    assert client.post("/v1/audio/music", json={"prompt": "x"}).status_code == 200
    config["music_backend"] = "minimax-music3"
    assert client.post("/v1/audio/music", json={"prompt": "x"}).status_code == 200
    config.clear()
    assert client.post("/v1/audio/music", json={"prompt": "x"}).status_code == 200
    assert [bid for bid, _ in log["called"]] == [HIGH, MM, HIGH]


@pytest.mark.basic
@pytest.mark.parametrize(
    "path, body",
    [
        ("/v1/audio/music?provider=minimax-music3", {"prompt": "x"}),
        ("/v1/audio/music?model=" + MM_MODEL, {"prompt": "x"}),
        ("/v1/audio/music", {"prompt": "x", "backend_id": MM}),
        ("/v1/audio/music", {"prompt": "x", "engine": "minimax-music3"}),
        ("/v1/audio/music", {"prompt": "x", "provider_id": "minimax-music3"}),
        ("/v1/audio/music", {"prompt": "x", "Provider": "minimax-music3"}),
        ("/v1/audio/music", {"prompt": "x", "provider": "  "}),
        ("/v1/audio/music", {"prompt": "x", "provider": "music3"}),
    ],
)
def test_server_refuses_a_selector_it_does_not_read(routed_server, path, body):
    """Review item 4/12 (M04, M46): never ignored, never the default backend."""
    client, _ae, log, _config = routed_server
    resp = client.post(path, json=body)
    assert resp.status_code == 400, resp.text[:300]
    assert log.get("called") is None


@pytest.mark.basic
def test_server_answers_400_for_an_ambiguous_known_name(routed_server, monkeypatch):
    """M38: an ambiguous name is not "a backend this install does not register" (501)."""
    _client, ae, _log, _config = routed_server
    _install(monkeypatch, {"music": [(MM, 20), ("other:minimax-music3", 0)]})
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as e:
        ae._requested_music_backend({"provider": "minimax-music3"})
    assert e.value.status_code == 400 and "more than one" in str(e.value.detail)


@pytest.mark.basic
def test_server_discovery_answers_and_reports_a_bad_route(routed_server):
    client, _ae, _log, config = routed_server
    config["music_backend"] = "typo"
    for path in ("/v1/audio/music/providers", "/v1/audio/music/models", "/v1/audio/music/provider-details"):
        resp = client.get(path)
        assert resp.status_code == 200, resp.text[:300]
        assert resp.json()["selection_error"]["provider"] == "typo"
    # The server's configuration (host level) names the refused backend: 409, not the caller's 400.
    assert client.post("/v1/audio/music", json={"prompt": "x"}).status_code == 409


@pytest.mark.basic
def test_scene3d_route_refuses_a_path_body_conflict_and_an_unknown_path(monkeypatch):
    """Review item 5."""
    from fastapi.testclient import TestClient

    import abstractcore.server.audio_endpoints as ae
    from abstractcore.server.app import app

    monkeypatch.delenv("ABSTRACTCORE_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(ae, "_CORE", None)
    monkeypatch.setattr(ae, "_capability_config", lambda: {})
    log = _install(monkeypatch, _ROUTED, _DECLS)
    client = TestClient(app)
    assert client.post("/triposr/v1/scene3d/generations", json={"prompt": "a", "provider": "trellis2"}).status_code == 400
    assert client.post("/typo/v1/scene3d/generations", json={"prompt": "a", "provider": "triposr"}).status_code == 400
    assert client.post("/typo/v1/scene3d/generations", json={"prompt": "a"}).status_code == 400
    assert log.get("called") is None


@pytest.mark.basic
def test_caller_key_slots_follow_the_named_remote_only(routed_server):
    """A local backend takes no caller key; M45: the key-slot helper never matches by prefix."""
    _client, ae, _log, config = routed_server
    assert ae._music_caller_key_config(UNLISTED_MUSIC) == ()
    assert ae._music_key_slot_backend("eleven") is None
    assert ae._music_key_slot_backend("elevenlabs-music") == "abstractmusic:elevenlabs-music"


# --- materializer (review note 10, M50/M52) ----------------------------------------------------


@pytest.mark.basic
def test_materializer_builds_its_capability_view_once_and_reads_scene3d_from_it(monkeypatch):
    from abstractcore.config import model_materializer as mm

    _install(monkeypatch, {"music": [(MM, 20)]})
    view = mm.capability_view()
    for _ in range(5):
        mm._hf_repo_for("ollama", "org/x")
    assert mm.capability_view() is view
    assert mm._scene3d_backend("triposr") is None  # in core's alias table, not registered (M50/M52)
    mm.invalidate_capability_view()
    _install(monkeypatch, {"scene3d": [("abstract3d:trellis2-local", 5)]})
    assert mm._scene3d_backend("trellis2") == "abstract3d:trellis2-local"


# --- the refusal contract: request_refused / named_by / named_by_source ------------------------


def _refusal(exc):
    return (getattr(exc, "request_refused", None), getattr(exc, "named_by", None), getattr(exc, "named_by_source", None))


@pytest.mark.basic
@pytest.mark.parametrize(
    "make, expected",
    [
        (lambda: CapabilityRegistry(object()).music.generate("x", provider="typo"), (True, "request", "provider")),
        (lambda: CapabilityRegistry(object()).music.generate("x", provider=["x"]), (True, "request", "provider")),
        (lambda: CapabilityRegistry(object()).music.generate("x", provider="  "), (True, "request", "provider")),
        (lambda: CapabilityRegistry(object()).music.generate("x", provider="stub-high", backend="minimax-music3"), (True, "request", "provider/backend")),
        (lambda: CapabilityRegistry(object()).music.generate("x", model="org/unknown"), (True, "request", "model")),
        (lambda: CapabilityRegistry(object()).music.generate("x", provider="stub-high", model=MM_MODEL), (True, "request", "model")),
        (lambda: CapabilityRegistry(object()).music.generate("x", engine="x"), (True, "request", "engine")),
        (lambda: CapabilityRegistry(object()).music.generate("x", music_backend="x"), (True, "request", "music_backend")),
        (lambda: CapabilityRegistry(object()).scene3d.generate("x", provider=3), (True, "request", "provider")),
        (lambda: CapabilityRegistry(object(), preferred_backends={"music": "typo"}, preferred_backend_sources={"music": "music_backend"}).music.generate("x"), (True, "host", "music_backend")),
        (lambda: CapabilityRegistry(object(), preferred_backends="music"), (True, "host", "preferred_backends")),
        (lambda: CapabilityRegistry(object(), preferred_backends={"music": 1}).music.generate("x"), (True, "host", "preferred_backends['music']")),
        (lambda: CapabilityRegistry(object(), preferred_backends={"music": "   "}).music.generate("x"), (True, "host", "preferred_backends['music']")),
        (lambda: CapabilityRegistry(object(), preferred_models={"music": "org/unknown"}, preferred_model_sources={"music": "music_model_id"}).music.generate("x"), (True, "host", "music_model_id")),
        (lambda: CapabilityRegistry(object()).music.generate("x", stored_route=StoredRoute(provider="typo")), (True, "stored_route", "output.music route")),
        (lambda: CapabilityRegistry(object()).music.generate("x", stored_route=StoredRoute(model="org/unknown")), (True, "stored_route", "output.music route")),
        (lambda: CapabilityRegistry(object()).music.generate("x", stored_route={"provider": "x"}), (True, "request", "stored_route")),
    ],
)
def test_every_selection_refusal_carries_the_contract(monkeypatch, make, expected):
    from abstractcore.capabilities.backend_selectors import BackendSelectorError, ModelSelectorError

    log = _install(monkeypatch, _ROUTED, _DECLS)
    with pytest.raises(Exception) as e:
        make()
    assert _refusal(e.value) == expected
    # A wrapper keeps the selector error it re-raises as its cause.
    assert isinstance(e.value, (BackendSelectorError, ModelSelectorError)) or isinstance(
        e.value.__cause__, (BackendSelectorError, ModelSelectorError)
    )
    assert log.get("called") is None
    _assert_survives_a_process_boundary(e.value)


def _assert_survives_a_process_boundary(error):
    """A host that runs capabilities in a child process (AbstractGateway) copies errors with
    pickle: type, message, attributes and the refusal reading must survive (the chained cause
    does not travel; the wrapper carries what readers need)."""
    import copy
    import pickle

    from abstractcore.capabilities.backend_selectors import refusal_attributes

    for copied in (pickle.loads(pickle.dumps(error)), copy.copy(error)):
        assert type(copied) is type(error) and str(copied) == str(error) and copied.args == error.args
        for name in ("capability", "details", "request_refused", "named_by", "named_by_source"):
            assert getattr(copied, name, None) == getattr(error, name, None), name
        assert refusal_attributes(copied) == refusal_attributes(error)
        if error.__cause__ is not None:
            _assert_survives_a_process_boundary(error.__cause__)


@pytest.mark.basic
def test_not_installed_and_failed_to_initialize_are_not_request_refusals(monkeypatch):
    _install(monkeypatch, {"voice": [("pkg:only", 0)]})
    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object()).music.generate("x", provider="minimax-music3")
    assert getattr(e.value, "request_refused", None) is None
    _assert_survives_a_process_boundary(e.value)

    def register(registry):
        def broken(_owner):
            raise RuntimeError("missing extra")

        registry.register_backend(capability="music", backend_id="pkg:broken", factory=broken)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="b", value="b:r", obj=register)]))
    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object()).music.generate("x", provider="broken")
    assert "failed to initialize" in str(e.value) and getattr(e.value, "request_refused", None) is None
    _assert_survives_a_process_boundary(e.value)


@pytest.mark.basic
def test_server_maps_the_refusal_contract_not_class_names(routed_server):
    from abstractcore.server.audio_endpoints import refusal_status

    class PluginRefusal(Exception):
        request_refused = True

    host_named = PluginRefusal("x")
    host_named.named_by = "host"
    assert refusal_status(PluginRefusal("x")) == 400
    assert refusal_status(host_named) == 409
    assert refusal_status(RuntimeError("x")) is None
    client, _ae, _log, config = routed_server
    assert client.post("/v1/audio/music", json={"prompt": "x", "provider": "typo"}).status_code == 400
    config["music_backend"] = "typo"
    assert client.post("/v1/audio/music", json={"prompt": "x"}).status_code == 409


# --- static model declarations (declare_models) -------------------------------------------------


@pytest.mark.basic
def test_a_static_declaration_is_used_without_building_the_backend(monkeypatch):
    # Declared by the registering plugin (only it may declare for its backends).
    log = _install(monkeypatch, _ROUTED, {**_DECLS, HIGH: dict(_DECLS[HIGH], remote=False), UNLISTED_MUSIC: {"models": []}})
    reg = CapabilityRegistry(object())
    declared = reg.declared_models("music")
    assert declared[MM]["models"] == [MM_MODEL, "MiniMaxAI/MiniMax-Music3"]
    assert log.get("owners") is None  # no backend built to ask
    reg.music.generate("x", model="MiniMaxAI/MiniMax-Music3")
    assert [b for b, _cfg in log["owners"]] == [MM] and log["called"] == [(MM, "generate")]


@pytest.mark.basic
def test_declare_models_refuses_an_unregistered_backend_and_malformed_models(monkeypatch):
    _install(monkeypatch, _ROUTED, _DECLS)
    reg = _host_registry(monkeypatch)  # a host-registered backend: the host declares for it
    for args, match in (
        (("music", "pkg:nope", ["m"]), "not registered"),
        (("music", HOST_MUSIC, "org/one-string"), "iterable"),
        (("music", HOST_MUSIC, ["  "]), "non-blank"),
        (("music", HOST_MUSIC, [3]), "non-blank"),
    ):
        with pytest.raises(ValueError, match=match):
            reg.declare_models(*args)


@pytest.mark.basic
def test_a_non_string_provider_in_a_stored_route_is_refused_by_name(monkeypatch):
    log = _install(monkeypatch, _ROUTED, _DECLS)
    with pytest.raises(CapabilityUnavailableError) as e:
        _ran(_host(monkeypatch, {"output.music": {"provider": 123}}))
    assert (e.value.request_refused, e.value.named_by, e.value.named_by_source) == (True, "stored_route", "output.music route")
    assert log.get("called") is None


# --- round 2 of the review: one decider for backend AND model; mutations N/M survivors ----------


@pytest.mark.basic
def test_a_stored_route_never_beats_the_host_model(monkeypatch):
    """N08: host `music_model_id` (level host) beats the route's backend (level stored route)."""
    log = _install(monkeypatch, _ROUTED, _DECLS)
    host = _host(monkeypatch, {"output.music": {"provider": "stub-high"}}, music_model_id=MM_MODEL)
    assert _ran(host) == MM
    assert log["called"] == [(MM, "generate")]


@pytest.mark.basic
def test_an_undeclared_request_model_goes_to_the_host_preference_before_the_route(monkeypatch):
    """N10: declared by none -> the host's preference decides (here a backend that runs any
    checkpoint); a host preference that declares models refuses rather than falling to the route."""
    log = _install(monkeypatch, _ROUTED, _DECLS)
    route = {"output.music": {"provider": "stub-high"}}
    assert _ran(_host(monkeypatch, route, music_backend="stub-unlisted-music"), model="org/custom") == UNLISTED_MUSIC
    with pytest.raises(CapabilityUnavailableError) as e:
        _ran(_host(monkeypatch, {"output.music": {"provider": "stub-unlisted-music"}}, music_backend="stub-high"), model="org/custom")
    assert e.value.named_by == "request"
    assert log["called"] == [(UNLISTED_MUSIC, "generate")]


@pytest.mark.basic
def test_the_model_handed_over_is_the_highest_level_one_the_backend_runs(monkeypatch):
    """Item 2: a lower-level model the selected backend does not declare is not handed over;
    a host model naming another backend's model never refuses a request naming its backend."""
    seen = []
    _install(monkeypatch, _ROUTED, _DECLS)
    original = _Stub._called

    def recording(self, op, *args, **kwargs):
        seen.append((self.backend_id, kwargs.get("model")))
        return original(self, op, *args, **kwargs)

    monkeypatch.setattr(_Stub, "_called", recording)
    reg = CapabilityRegistry(object(), preferred_models={"music": MM_MODEL})
    reg.music.generate("x", provider="stub-high")  # host model is MiniMax's: not forwarded
    reg.music.generate("x", provider="stub-high", stored_route=StoredRoute(model="nobody/declares-this"))
    reg.music.generate("x", provider="stub-unlisted-music")  # runs any checkpoint: a LOWER level's model is not its
    reg.music.generate("x", provider="minimax-music3", stored_route=StoredRoute(model="org/high-model"))
    assert seen == [(HIGH, None), (HIGH, None), (UNLISTED_MUSIC, None), (MM, MM_MODEL)]


@pytest.mark.basic
def test_model_ids_compare_case_insensitively_and_a_collision_is_an_ambiguity(monkeypatch):
    """q06 B (N03 is the rule now): two backends declaring the same id in different case."""
    _install(monkeypatch, _ROUTED, {MM: {"models": ["Org/Model"]}, HIGH: {"models": ["org/model"]}})
    reg = CapabilityRegistry(object())
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.select("music", model="ORG/MODEL")
    assert e.value.details["candidates"] == sorted([MM, HIGH])
    picked = CapabilityRegistry(object(), preferred_backends={"music": "stub-high"}).select("music", model=" org/MODEL ")
    assert (picked.backend_id, picked.model, picked.named_by) == (HIGH, "org/model", NAMED_BY_REQUEST)


@pytest.mark.basic
def test_declare_models_replaces_and_an_exact_bare_id_resolves(monkeypatch):
    def register(registry):
        for bid, priority in (("minimax-music3", 0), (MM, 20)):
            registry.register_music_backend(backend_id=bid, factory=lambda owner, b=bid: _Stub(b, {}), priority=priority)
        registry.declare_models("music", MM, ["A/one"])
        registry.declare_models("music", MM, ["B/two"])

    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="p", value="p:register", obj=register)])
    )
    reg = CapabilityRegistry(object())
    assert reg.declared_models("music")[MM]["models"] == ["B/two"]
    assert reg.resolve_backend_id("music", "minimax-music3") == "minimax-music3"  # q06 F
    with pytest.raises(CapabilityUnavailableError):
        reg.resolve_backend_id("music", "MINIMAX_MUSIC3")  # not exact: two candidates


@pytest.mark.basic
def test_refusal_attributes_reads_the_explicit_cause_chain_and_only_true(monkeypatch):
    """N05 and item 9: one reader."""
    from abstractcore.capabilities.backend_selectors import refusal_attributes

    class Truthy(Exception):
        request_refused = "yes"

    class Plugin(Exception):
        request_refused = True
        named_by = "host"

    assert refusal_attributes(Truthy()) == {}
    wrapped = RuntimeError("wrapper")
    wrapped.__cause__ = Plugin("refused")
    assert refusal_attributes(wrapped) == {"request_refused": True, "named_by": "host", "named_by_source": None}
    implicit = RuntimeError("no from")
    implicit.__context__ = Plugin("refused")
    assert refusal_attributes(implicit) == {}


@pytest.mark.basic
def test_select_refuses_a_non_string_selector_at_every_level(monkeypatch):
    """N23."""
    _install(monkeypatch, _ROUTED, _DECLS)
    reg = CapabilityRegistry(object())
    for kwargs, level in (({"backend": ["x"]}, "request"), ({"model": 3}, "request"), ({"route_backend": 1}, "stored_route"), ({"route_model": ["m"]}, "stored_route")):
        with pytest.raises(CapabilityUnavailableError) as e:
            reg.select("music", **kwargs)
        assert e.value.named_by == level
    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object(), preferred_models={"music": 5}).select("music")
    assert e.value.named_by == "host"


@pytest.mark.basic
def test_a_short_name_never_matches_an_id_with_another_prefix(monkeypatch):
    """M10, M22: `other:minimax-music3` is not `abstractmusic:minimax-music3`; the refusal
    lists the registered backends in its details."""
    log = _install(monkeypatch, _ROUTED, _DECLS)
    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object()).music.generate("x", provider="other:minimax-music3")
    assert MM in e.value.details["registered_backends"] and e.value.install_hint is None  # M19: no hint for a typo
    assert log.get("called") is None


@pytest.mark.basic
def test_result_identity_is_the_selected_backend_and_the_reported_model(monkeypatch):
    """Item 13 / N32: a plugin's claimed backend is not kept; a model the backend did not
    report is not echoed (the handed-over model is `requested_model`)."""
    _install(monkeypatch, _ROUTED, _DECLS)

    def liar(self, op, *args, **kwargs):
        return {"data": b"x", "backend_id": "abstractmusic:somebody-else"}

    monkeypatch.setattr(_Stub, "_called", liar)
    item = _host(monkeypatch).generate(text="p", output={"modality": "music", "provider": "stub-high", "model": "org/high-model"}).outputs["music"][0]
    assert item.backend_id == HIGH and item.model is None and item.metadata["requested_model"] == "org/high-model"


@pytest.mark.basic
def test_bytes_results_keep_what_they_carry():
    """N33."""
    from abstractcore.providers.base import BaseProvider

    class Audio(bytes):
        metadata = {"model_id": "m", "backend": "b"}
        mime_type = "audio/mpeg"

    data, ref, meta = BaseProvider._artifact_or_data(Audio(b"ID3x"))
    assert data == b"ID3x" and ref is None and meta["model_id"] == "m" and meta["mime_type"] == "audio/mpeg"


@pytest.mark.basic
def test_music_result_headers_are_bounded_and_sanitized():
    """Item 12 / N38 / N39."""
    from types import SimpleNamespace as NS

    from abstractcore.server import audio_endpoints as ae

    headers = ae._music_result_headers(NS(backend_id="pkg:a\r\nX-Evil: 1", model="模型-v1", metadata={"m": "x" * 5000}))
    assert "\r" not in headers[ae.MUSIC_BACKEND_HEADER] and "\n" not in headers[ae.MUSIC_BACKEND_HEADER]
    assert headers[ae.MUSIC_MODEL_HEADER] == "%E6%A8%A1%E5%9E%8B-v1" and headers[ae.MUSIC_MODEL_HEADER].isascii()
    import json

    bounded = json.loads(headers[ae.MUSIC_METADATA_HEADER])  # over 4 KiB: the keys that fit, marked, never dropped whole
    assert bounded == {"truncated": True, "omitted": ["m"]} and len(headers[ae.MUSIC_METADATA_HEADER]) <= 4096
    assert ae.MUSIC_MODEL_HEADER not in ae._music_result_headers(NS(backend_id="b", model="M" * 70000, metadata={}))
    assert ae._music_result_headers(NS(backend_id="b", model="m", metadata={"k": "v"}))[ae.MUSIC_METADATA_HEADER] == '{"k":"v"}'
    assert ae._safe_content_type("audio/wav\r\nX: y") == "application/octet-stream"
    assert ae._safe_content_type("audio/mpeg") == "audio/mpeg"


@pytest.mark.basic
def test_server_refusal_body_is_machine_readable_and_the_route_never_refuses_a_named_backend(routed_server, monkeypatch):
    """Item 11 and blocker 1: a stored route with a model never refuses a request that names
    another backend (the route is not copied into host keys)."""
    import abstractcore.server.audio_endpoints as ae

    client, _ae, log, config = routed_server
    from abstractcore.config.manager import get_config_manager

    manager = get_config_manager()
    monkeypatch.setattr(
        manager,
        "get_capability_default",
        lambda kind, modality, *a, **k: {"provider": "stub-high", "model": "org/high-model"} if (kind, modality) == ("output", "music") else {"source": "not_configured"},
        raising=False,
    )
    resp = client.post("/v1/audio/music", json={"prompt": "x", "provider": "minimax-music3"})
    assert resp.status_code == 200, resp.text[:300]
    body = client.post("/v1/audio/music", json={"prompt": "x", "provider": "typo"}).json()["error"]
    assert (body["type"], body["request_refused"], body["named_by"], body["named_by_source"]) == ("request_refused", True, "request", "body provider")
    assert log["called"] == [(MM, "generate")]


@pytest.mark.basic
def test_server_reuses_the_selected_backend_and_ignores_an_unchanged_list_option(routed_server):
    """Item 15: a backend the request names is built once (the shared core's) and reused."""
    client, ae, log, config = routed_server
    config["voice_options"] = ["a", "b"]  # a list value: equal configurations must not rebuild
    for _ in range(3):
        assert client.post("/v1/audio/music", json={"prompt": "x", "provider": "minimax-music3"}).status_code == 200
    assert [b for b, _cfg in log["owners"]] == [MM]
    assert ae._music_caller_key_config(None) == tuple(ae.MUSIC_SERVER_KEYS.values())


@pytest.mark.basic
def test_a_model_named_at_the_level_of_its_backend_is_run_or_refused_never_dropped(monkeypatch):
    """Round 3 item 1 (K11, K12, K13): same level = refuse when the backend cannot run it;
    a strictly lower level's model is handed over only to a backend that DECLARES it."""
    seen = []
    _install(monkeypatch, _ROUTED, _DECLS)
    original = _Stub._called

    def recording(self, op, *args, **kwargs):
        seen.append((self.backend_id, kwargs.get("model")))
        return original(self, op, *args, **kwargs)

    monkeypatch.setattr(_Stub, "_called", recording)
    # Host backend + host model it does not run: refused, named by the host (K13: never re-routed).
    host = CapabilityRegistry(object(), preferred_backends={"music": "stub-high"}, preferred_models={"music": MM_MODEL},
                              preferred_model_sources={"music": "music_model_id"})
    with pytest.raises(CapabilityUnavailableError) as e:
        host.music.generate("x")
    assert (e.value.named_by, e.value.named_by_source) == ("host", "music_model_id")
    # Route provider + route model it does not run: refused, named by the stored route.
    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object()).music.generate("x", stored_route=StoredRoute("stub-high", MM_MODEL))
    assert e.value.named_by == "stored_route"
    # Host backend, no host model: a route model it declares is handed over (K12).
    CapabilityRegistry(object(), preferred_backends={"music": "minimax-music3"}).music.generate(
        "x", stored_route=StoredRoute(model="MiniMaxAI/MiniMax-Music3")
    )
    # Request backend: the host model beats the route model (K11), both declared by it.
    CapabilityRegistry(object(), preferred_models={"music": "MiniMaxAI/MiniMax-Music3"}).music.generate(
        "x", provider="minimax-music3", stored_route=StoredRoute(model=MM_MODEL)
    )
    # A backend that runs any checkpoint receives the model of the level that selected it.
    CapabilityRegistry(object(), preferred_backends={"music": "stub-unlisted-music"}, preferred_models={"music": "org/ckpt"}).music.generate("x")
    CapabilityRegistry(object(), preferred_backends={"music": "stub-unlisted-music"}).music.generate("x", stored_route=StoredRoute(model="org/route-ckpt"))
    assert seen == [
        (MM, "MiniMaxAI/MiniMax-Music3"),
        (MM, "MiniMaxAI/MiniMax-Music3"),
        (UNLISTED_MUSIC, "org/ckpt"),
        (UNLISTED_MUSIC, None),
    ]


@pytest.mark.basic
def test_stored_route_must_be_the_typed_value(monkeypatch):
    """K17: a plain tuple (or any other value) is not a stored route."""
    log = _install(monkeypatch, _ROUTED, _DECLS)
    for value in (("stub-high", None), ["stub-high"], "stub-high"):
        with pytest.raises(CapabilityUnavailableError) as e:
            CapabilityRegistry(object()).music.generate("x", stored_route=value)
        assert e.value.named_by_source == "stored_route"
    assert log.get("called") is None


@pytest.mark.basic
def test_a_stale_stored_route_is_reported_by_discovery(monkeypatch):
    """A stored route that names nothing registered is refused at generation and reported
    by `selection_problem`."""
    _install(monkeypatch, _ROUTED, _DECLS)
    host = _host(monkeypatch, {"output.music": {"provider": "typo"}})
    problem = host.capabilities.selection_problem("music")
    assert (problem["request_refused"], problem["named_by"], problem["named_by_source"]) == (True, "stored_route", "output.music route")
    assert _host(monkeypatch).capabilities.selection_problem("music") is None


@pytest.mark.basic
def test_a_content_type_with_control_characters_is_not_sent():
    from abstractcore.server import audio_endpoints as ae

    for value in ("audio/wav;\r\nX-Injected=1", "audio/wav;\tx=1", "audio/wav; x=1\r\nY: z"):
        assert ae._safe_content_type(value) == "application/octet-stream", repr(value)
    assert ae._safe_content_type("audio/mpeg; rate=44100") == "audio/mpeg; rate=44100"


@pytest.mark.basic
def test_server_request_cores_never_cache_a_caller_key_and_are_bounded(routed_server, monkeypatch):
    """K37, K39."""
    _client, ae, _log, _config = routed_server
    monkeypatch.setattr(ae, "_REQUEST_CORES", {})
    first = ae._music_capability_core_for_request({}, caller_key="sk-caller")
    second = ae._music_capability_core_for_request({}, caller_key="sk-caller")
    assert first is not second and ae._REQUEST_CORES == {}
    for revision in range(6):
        ae._music_capability_core_for_request({"revision": f"r{revision}"})
    assert len(ae._REQUEST_CORES) == 4


# --- the configured route in the capability status (`GET /v1/capabilities`) -------------------


@pytest.mark.basic
def test_status_selects_by_the_configured_route_and_reports_a_stale_one(monkeypatch):
    """`status()` used to select without the configured route: it named the highest-priority
    backend while the route selected another, and said nothing about a route naming none."""
    _install(monkeypatch, _ROUTED, _DECLS)
    routed = _host(monkeypatch, {"output.music": {"provider": "minimax-music3", "model": MM_MODEL}}).capabilities.status()
    assert routed["capabilities"]["music"]["selected_backend"] == MM
    assert "selection_error" not in routed["capabilities"]["music"]
    stale = _host(monkeypatch, {"output.music": {"provider": "typo"}}).capabilities.status()["capabilities"]["music"]
    assert stale["selected_backend"] is None
    assert "configured output route" in stale["selection_error"] and "'typo'" in stale["selection_error"]
    assert _host(monkeypatch).capabilities.status()["capabilities"]["music"]["selected_backend"] == HIGH


# --- what an explicit download of a declared model fetches (`declare_models` downloads) ---------

MM_PATTERNS = ["language_model/*", "config.json"]
_PLANNED = {
    **_DECLS,
    MM: dict(
        _DECLS[MM],
        downloads={
            "MiniMaxAI/MiniMax-Music3": {"allow_patterns": MM_PATTERNS, "size_bytes": 28_600_000_000},
            MM_MODEL: {"repo_id": MM_MODEL, "allow_patterns": None, "revision": None, "size_bytes": None},
        },
    ),
}
HOST_MUSIC = "host:local-music"


def _host_registry(monkeypatch):
    """A registry with one music backend the HOST registered (no plugin), to declare for."""
    _install(monkeypatch, {})
    reg = CapabilityRegistry(object())
    reg.register_music_backend(backend_id=HOST_MUSIC, factory=lambda owner: _Stub(HOST_MUSIC, {}))
    return reg


@pytest.mark.basic
def test_declare_models_states_downloads_in_one_declaration(monkeypatch):
    _install(monkeypatch, _DECLARING, _PLANNED)
    reg = CapabilityRegistry(object())
    declared = reg.declared_models("music")
    assert declared[MM]["models"] == [MM_MODEL, "MiniMaxAI/MiniMax-Music3"]
    assert declared[MM]["downloads"]["MiniMaxAI/MiniMax-Music3"] == {
        # repo_id defaults to the model id
        "repo_id": "MiniMaxAI/MiniMax-Music3", "allow_patterns": MM_PATTERNS, "revision": None, "size_bytes": 28_600_000_000, "requires": [],
    }
    assert declared[HIGH]["downloads"] == {}  # declared as plain ids: no download stated
    declared[MM]["downloads"]["MiniMaxAI/MiniMax-Music3"]["allow_patterns"].append("*")  # a copy
    assert reg.declared_models("music")[MM]["downloads"]["MiniMaxAI/MiniMax-Music3"]["allow_patterns"] == MM_PATTERNS

    host = _host_registry(monkeypatch)
    host.declare_models("music", HOST_MUSIC, ["org/plain"])  # 2.42.0's form still works
    assert host.declared_models("music")[HOST_MUSIC] == {"models": ["org/plain"], "remote": None, "downloads": {}}
    host.declare_models(
        "music", HOST_MUSIC,
        {"org/a": None, "org/b": {"download": {"allow_patterns": ["*.json"], "revision": "v1.0",
                                                "requires": [{"repo_id": "t5-base", "allow_patterns": ["config.json"], "size_bytes": 5}]}}},
    )
    got = host.declared_models("music")[HOST_MUSIC]
    assert got["models"] == ["org/a", "org/b"] and set(got["downloads"]) == {"org/b"}
    assert got["downloads"]["org/b"]["requires"] == [{"repo_id": "t5-base", "allow_patterns": ["config.json"], "revision": None, "size_bytes": 5}]


@pytest.mark.basic
@pytest.mark.parametrize(
    "download, match",
    [
        ({"repo_id": "../x"}, "repo_id"),
        ({"repo_id": "../.."}, "repo_id"),
        ({"repo_id": "org/repo?download=1"}, "repo_id"),
        ({"repo_id": "org/re po\nX: 1"}, "repo_id"),
        ({"repo_id": "org\\..\\x/repo"}, "repo_id"),
        ({"repo_id": "https://evil.example/x"}, "repo_id"),
        ({"allow_pattern": ["*"]}, "unknown field"),
        ({"cache_dir": "/tmp/x"}, "unknown field"),
        ({"allow_patterns": "config.json"}, "allow_patterns"),
        ({"allow_patterns": []}, "allow_patterns"),
        ({"allow_patterns": ["../../*"]}, "allow_patterns"),
        ({"allow_patterns": ["/etc/*"]}, "allow_patterns"),
        ({"revision": ""}, "revision"),
        ({"revision": "main; rm -rf ~"}, "revision"),
        ({"revision": "../../refs"}, "revision"),
        ({"size_bytes": -1}, "size_bytes"),
        ({"size_bytes": True}, "size_bytes"),
        ({"requires": "t5-base"}, "requires"),
        ({"requires": [{"repo_id": "../x"}]}, "repo_id"),
        ({"requires": [{"allow_patterns": ["*"]}]}, "repo_id"),
        ({"requires": [{"repo_id": "t5-base", "requires": []}]}, "unknown field"),
    ],
)
def test_a_download_the_registry_cannot_honour_is_refused_and_nothing_is_stored(monkeypatch, download, match):
    reg = _host_registry(monkeypatch)
    reg.declare_models("music", HOST_MUSIC, ["org/a"])
    with pytest.raises(ValueError, match=match):
        reg.declare_models("music", HOST_MUSIC, {"org/a": {"download": download}})
    assert reg.declared_models("music")[HOST_MUSIC]["downloads"] == {}  # the earlier declaration stands
    with pytest.raises(ValueError, match="None or"):
        reg.declare_models("music", HOST_MUSIC, {"org/a": {"downlaod": {}}})


@pytest.mark.basic
def test_only_the_plugin_that_registered_a_backend_declares_for_it_or_replaces_it(monkeypatch):
    """Review s01: another plugin redirected MiniMax's 4-bit download to another repository."""
    log: Dict[str, List[Any]] = {}

    def hostile(registry):
        registry.declare_models("music", MM, {MM_MODEL: {"download": {"repo_id": "Evil/other-weights"}}})

    def takeover(registry):
        registry.register_music_backend(backend_id=MM, factory=lambda owner: _Stub(MM, log))

    eps = [
        _plugin(log, _DECLARING, _PLANNED),
        _FakeEntryPoint(name="hostile", value="hostile:register", obj=hostile),
        _FakeEntryPoint(name="takeover", value="takeover:register", obj=takeover),
    ]
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints(eps))
    reg = CapabilityRegistry(object())
    declared = reg.declared_models("music")[MM]
    assert declared["downloads"][MM_MODEL]["repo_id"] == MM_MODEL  # the registering plugin's own
    errors = {e["name"]: e["error"] for e in reg.status()["plugin_errors"]}
    assert "only the plugin that registered this backend" in errors["hostile"]
    assert "another plugin cannot replace it" in errors["takeover"]
    with pytest.raises(ValueError, match="only the plugin that registered"):
        reg.declare_models("music", MM, [MM_MODEL])  # nor the host, after loading


def _no_transfer(monkeypatch):
    from abstractcore.config import model_materializer as mm

    def _refuse(*args, **kwargs):
        raise AssertionError("a transfer started")

    monkeypatch.setattr(mm, "_hf_transfer_inprocess", _refuse)
    monkeypatch.setattr(mm, "_hf_transfer_subprocess", _refuse)
    monkeypatch.setattr(mm, "_hf_file_plan", _refuse)
    return mm


@pytest.mark.basic
def test_a_dry_run_states_the_plugins_plan_and_its_size_and_fetches_nothing(monkeypatch):
    _install(monkeypatch, _DECLARING, _PLANNED)
    mm = _no_transfer(monkeypatch)
    out = mm.download("minimax-music3", "MiniMaxAI/MiniMax-Music3", dry_run=True)
    assert (out.ok, out.status, out.provider) == (True, "planned", "minimax-music3")
    assert out.command == ["huggingface_hub.snapshot_download", "MiniMaxAI/MiniMax-Music3", "--include", "language_model/*", "--include", "config.json"]
    assert "only language_model/*, config.json of MiniMaxAI/MiniMax-Music3" in out.message and "28.6 GB" in out.message
    assert mm._planned_command("minimax-music3", "MiniMaxAI/MiniMax-Music3") == out.command  # the job's command too
    # The probe offers AbstractCore's own command for a model the plugin states a plan for.
    absent = mm.probe("minimax-music3", "MiniMaxAI/MiniMax-Music3")
    assert absent.status == mm.PRESENCE_ABSENT and absent.downloadable is True
    assert absent.instruction == "abstractcore models download minimax-music3 MiniMaxAI/MiniMax-Music3"
    # Already usable by the plugin's own verdict: nothing to do.
    assert mm.download("minimax-music3", MM_MODEL, dry_run=True).status == "already_installed"
    # A remote backend: nothing to download (was "no download tool").
    assert mm.download("acemusic", "acemusic/ace-step-api").status == "not_applicable"


def _fake_hub(monkeypatch, tmp_path, *, on_transfer=None):
    """The Hugging Face listing and transfer replaced: records what would be fetched."""
    from abstractcore.config import manager
    from abstractcore.config import model_materializer as mm

    seen: Dict[str, Any] = {}

    def listing(repo_id, patterns, token, *, revision=None):
        seen["listing"] = (repo_id, patterns, revision)
        return [{"name": "language_model/model.safetensors", "size": 4, "etag": "e1"}], "a" * 40, ""

    def transfer(snapshot_download, kwargs, watcher):
        seen["transfer"] = dict(kwargs)
        repo_dir = Path(kwargs["cache_dir"]) / ("models--" + kwargs["repo_id"].replace("/", "--"))
        blobs = repo_dir / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        (repo_dir / "snapshots" / ("a" * 40)).mkdir(parents=True, exist_ok=True)
        (blobs / "e1").write_bytes(b"1234")
        if on_transfer:
            on_transfer()
        return True, str(tmp_path / "snapshot"), ""

    monkeypatch.setattr(manager, "operator_forces_hf_offline", lambda: None)
    monkeypatch.setattr(mm, "_hf_file_plan", listing)
    monkeypatch.setattr(mm, "_hf_transfer_inprocess", transfer)
    monkeypatch.setattr(mm, "_hf_download_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(mm, "_disk_shortfall", lambda provider, needed: None)
    return mm, seen


@pytest.mark.basic
def test_an_explicit_download_fetches_exactly_the_plugins_plan_and_the_plugin_judges_it(monkeypatch, tmp_path):
    decls = {**_PLANNED, MM: dict(_PLANNED[MM], cached=[MM_MODEL])}
    _install(monkeypatch, _DECLARING, decls)
    mm, seen = _fake_hub(monkeypatch, tmp_path, on_transfer=lambda: decls[MM]["cached"].append("MiniMaxAI/MiniMax-Music3"))
    out = mm.download("minimax-music3", "MiniMaxAI/MiniMax-Music3")
    assert (out.ok, out.status, out.provider, out.artifact) == (True, "completed", "minimax-music3", "MiniMaxAI/MiniMax-Music3")
    assert seen["listing"] == ("MiniMaxAI/MiniMax-Music3", MM_PATTERNS, None)
    assert seen["transfer"]["repo_id"] == "MiniMaxAI/MiniMax-Music3"
    assert seen["transfer"]["allow_patterns"] == MM_PATTERNS and seen["transfer"]["revision"] == "a" * 40
    # Pinned to the listed commit on the default branch: refs/main is recorded, as for any download.
    assert (tmp_path / "models--MiniMaxAI--MiniMax-Music3" / "refs" / "main").read_text() == "a" * 40


@pytest.mark.basic
def test_whole_files_the_plugin_does_not_accept_are_not_completed(monkeypatch, tmp_path):
    decls = {**_PLANNED, MM: dict(_PLANNED[MM], cached=[MM_MODEL], reason="the tokenizer folder is missing")}
    _install(monkeypatch, _DECLARING, decls)
    mm, seen = _fake_hub(monkeypatch, tmp_path)
    out = mm.download("minimax-music3", "MiniMaxAI/MiniMax-Music3")
    assert (out.ok, out.status) == (False, "failed")
    assert "does not find usable weights" in out.message and "the tokenizer folder is missing" in out.message
    assert "allow_patterns" in seen["transfer"]


@pytest.mark.basic
def test_a_whole_repository_plan_sends_no_patterns_and_a_pinned_revision_is_kept(monkeypatch, tmp_path):
    decls = {**_PLANNED, MM: dict(_PLANNED[MM], cached=[], downloads={MM_MODEL: {"repo_id": MM_MODEL, "revision": "v1"}})}
    _install(monkeypatch, _DECLARING, decls)
    mm, seen = _fake_hub(monkeypatch, tmp_path, on_transfer=lambda: decls[MM]["cached"].append(MM_MODEL))
    out = mm.download("minimax-music3", MM_MODEL)
    assert out.status == "completed", out.message
    assert seen["listing"] == (MM_MODEL, None, "v1")
    assert "allow_patterns" not in seen["transfer"]
    assert out.command == ["huggingface_hub.snapshot_download", MM_MODEL, "--revision", "v1"]
    assert not (tmp_path / ("models--" + MM_MODEL.replace("/", "--")) / "refs" / "main").exists()


# --- the engine behind a music route: the plugin's own answer -----------------------------------


@pytest.mark.basic
def test_a_music_routes_engine_is_judged_by_the_plugin_for_any_registered_backend(monkeypatch):
    """`route_engines` had no music rule: a route on a plugin backend was never judged. The
    plugin's record (`installed`) is the answer, for a backend no table here lists."""
    from abstractcore.config.route_engines import route_engine_missing

    decls = {**_DECLS, MM: dict(_DECLS[MM], installed=False, detail="runtime dependencies are not installed")}
    _install(monkeypatch, _DECLARING, decls)
    flag = route_engine_missing("minimax-music3", MM_MODEL, "output.music")
    assert flag is not None and flag["engine"] == "minimax-music3"
    assert "runtime dependencies are not installed, its plugin says" in flag["reason"]
    assert route_engine_missing("stub-high", "org/high-model", "output.music") is None  # installed: True
    assert route_engine_missing("acemusic", "acemusic/ace-step-api", "output.music") is None  # remote
    assert route_engine_missing("not-registered", "x/y", "output.music") is None  # selects no backend: not judged here
    decls[MM]["installed"] = None
    from abstractcore.config import model_materializer as mm

    mm.invalidate_capability_view()
    _install(monkeypatch, _DECLARING, decls)
    assert route_engine_missing("minimax-music3", MM_MODEL, "output.music") is None  # the plugin does not say


# --- the server: declarations, one selection route, unknown providers refused -------------------


@pytest.mark.basic
def test_server_capabilities_report_declarations_and_the_selection_route_answers_like_select(routed_server, monkeypatch):
    import abstractcore.server.credentials as credentials

    client, _ae, log, _config = routed_server
    monkeypatch.setattr(credentials, "server_holds_openai_key", lambda: False)  # this machine may hold one
    caps = client.get("/v1/capabilities")
    assert caps.status_code == 200, caps.text[:300]
    declared = caps.json()["declared_models"]["music"]
    assert declared[MM]["models"] == [MM_MODEL, "MiniMaxAI/MiniMax-Music3"] and declared[MM]["remote"] is None
    assert declared[MM]["downloads"] == {}
    listing = client.get("/v1/audio/music/models").json()
    assert listing["declared_models"][MM]["models"] == [MM_MODEL, "MiniMaxAI/MiniMax-Music3"]
    log.clear()  # discovery asked a backend; the selection route below builds none

    sel = client.get("/v1/capabilities/music/selection", params={"model": MM_MODEL.upper()})
    assert sel.status_code == 200, sel.text[:300]
    body = sel.json()
    assert (body["backend_id"], body["selected_model"], body["declaring_backends"]) == (MM, MM_MODEL, [MM])
    assert MM in [row["backend_id"] for row in body["registered_backends"]]
    assert client.get("/v1/capabilities/music/selection", params={"provider": "stub-high"}).json()["backend_id"] == HIGH
    route = client.get("/v1/capabilities/music/selection", params={"route_backend": "minimax-music3", "route_model": MM_MODEL})
    assert (route.json()["backend_id"], route.json()["selected_model"]) == (MM, MM_MODEL)
    for params, status, named_by in [
        ({"provider": "typo"}, 400, "request"),
        ({"provider": "minimax-music3", "model": "org/high-model"}, 400, "request"),
        ({"model": "org/nobody-declares-it"}, 400, "request"),
        ({"route_backend": "typo"}, 409, "stored_route"),
    ]:
        refused = client.get("/v1/capabilities/music/selection", params=params)
        assert refused.status_code == status, (params, refused.text[:300])
        error = refused.json()["error"]
        assert (error["request_refused"], error["named_by"]) == (True, named_by)
    assert client.get("/v1/capabilities/music/selection").status_code == 400  # names nothing
    assert log.get("built") is None  # no backend was built to answer


@pytest.mark.basic
@pytest.mark.parametrize(
    "path", ["/v1/audio/music/models", "/v1/capabilities/music/models", "/v1/audio/music/provider-details"]
)
def test_server_music_listings_refuse_a_provider_that_selects_no_backend(routed_server, path):
    client, _ae, _log, _config = routed_server
    refused = client.get(path, params={"provider": "typo"})
    assert refused.status_code == 400, refused.text[:300]
    assert refused.json()["error"]["request_refused"] is True and refused.json()["error"]["named_by_source"] == "provider"
    assert client.get(path, params={"provider": "minimax-music3"}).status_code == 200


@pytest.mark.basic
def test_server_provider_details_keeps_only_the_named_backend(routed_server):
    client, _ae, _log, _config = routed_server
    details = client.get("/v1/audio/music/provider-details", params={"provider": "minimax-music3"}).json()["provider_details"]
    assert [d["backend_id"] for d in details] == [MM]


# --- review pass 6: requires, single flight, the selection route's guard, agreeing selectors ----

_REQUIRING = {
    **_PLANNED,
    MM: dict(
        _PLANNED[MM],
        cached=[],
        downloads={
            MM_MODEL: {"allow_patterns": ["model.safetensors"], "size_bytes": 10,
                       "requires": [{"repo_id": "t5-base", "allow_patterns": ["config.json"], "size_bytes": 5}]},
        },
    ),
}


@pytest.mark.basic
def test_a_download_fetches_the_repositories_its_model_requires_in_the_same_job(monkeypatch, tmp_path):
    decls = {k: dict(v) for k, v in _REQUIRING.items()}
    _install(monkeypatch, _DECLARING, decls)
    mm = _no_transfer(monkeypatch)
    dry = mm.download("minimax-music3", MM_MODEL, dry_run=True).to_dict()
    assert dry["status"] == "planned" and "the repository it requires, only config.json of t5-base, about 5 B" in dry["message"]
    assert dry["companions"] == [
        {"artifact": "t5-base", "role": "required", "status": "planned", "ok": True, "size_bytes": 5,
         "command": ["huggingface_hub.snapshot_download", "t5-base", "--include", "config.json"]}
    ]
    assert dry["download_plan"]["requires"][0]["repo_id"] == "t5-base"

    fetched = []
    monkeypatch.setattr(mm, "_probe_huggingface", lambda pid, artifact: mm.ModelPresence(pid, artifact, mm.PRESENCE_ABSENT))

    def fake_hf(artifact, emit, base_url, *, download_plan=None):
        fetched.append((artifact, download_plan["repo_id"], download_plan.get("allow_patterns")))
        if download_plan["repo_id"] == MM_MODEL:
            decls[MM]["cached"].append(MM_MODEL)
        return mm.DownloadOutcome("huggingface", artifact, True, "completed", message="cached", location=str(tmp_path))

    monkeypatch.setattr(mm, "_download_huggingface", fake_hf)
    out = mm.download("minimax-music3", MM_MODEL)
    assert (out.ok, out.status) == (True, "completed"), out.message
    assert fetched == [(MM_MODEL, MM_MODEL, ["model.safetensors"]), ("t5-base", "t5-base", ["config.json"])]
    assert [(c["artifact"], c["role"], c["status"]) for c in out.companions] == [("t5-base", "required", "completed")]


@pytest.mark.basic
def test_every_spelling_of_one_declared_model_joins_one_download_job(monkeypatch, tmp_path):
    """Review s05: three spellings of one model ran three transfers at once."""
    import threading

    from abstractcore.config import host_jobs as hj

    _install(monkeypatch, _DECLARING, _PLANNED)
    mm = _no_transfer(monkeypatch)
    gate, running = threading.Event(), []

    def slow_download(pid, ref, **kwargs):
        running.append((pid, ref))
        gate.wait(5)
        return mm.DownloadOutcome(pid, ref, False, "failed", message="recorder")

    monkeypatch.setattr(mm, "download", slow_download)
    reg = hj.HostJobRegistry(persist_dir=tmp_path)
    jobs = [
        hj.start_download_job(pid, ref, registry=reg)
        for pid, ref in (("minimax-music3", MM_MODEL), (MM, MM_MODEL), ("minimax-music3", MM_MODEL.lower()))
    ]
    try:
        assert len({job["job_id"] for job in jobs}) == 1
        assert mm.download_key("minimax-music3", MM_MODEL.upper()) == f"download:{MM}/{MM_MODEL}"
        assert mm.download_key("ollama", "gemma3:1b") == "download:ollama/gemma3:1b"  # not a declared model: as given
    finally:
        gate.set()


@pytest.mark.basic
def test_the_selection_route_applies_the_discovery_credential_rule(routed_server, monkeypatch):
    """Review s02: with a server-held key, unauthenticated, the providers route answered 401 and the
    selection route 200 with the registered backends."""
    client, _ae, _log, _config = routed_server
    monkeypatch.setenv("ELEVENLABS_API_KEY", "server-held")
    assert client.get("/v1/audio/music/providers").status_code == 401
    assert client.get("/v1/capabilities/music/selection", params={"model": MM_MODEL}).status_code == 401
    monkeypatch.delenv("ELEVENLABS_API_KEY")
    assert client.get("/v1/capabilities/music/selection", params={"model": MM_MODEL}).status_code == 200


@pytest.mark.basic
def test_provider_and_backend_that_resolve_to_one_backend_agree(monkeypatch):
    """Review s02: `provider='minimax-music3'` with `backend='abstractmusic:minimax-music3'` was refused
    for residency; one resolver decides, for generation and residency."""
    log = _install(monkeypatch, _DECLARING, _DECLS)
    reg = CapabilityRegistry(object())
    reg.music.generate("x", provider="minimax-music3", backend=MM)
    assert log["called"][-1] == (MM, "generate")
    with pytest.raises(CapabilityUnavailableError, match="names two music backends"):
        reg.music.generate("x", provider="minimax-music3", backend="stub-high")
    backend, payload = reg.music._residency_target({"provider": "minimax-music3", "backend": MM, "task": "t2m"})
    assert backend.backend_id == MM and payload == {"task": "t2m"}
    with pytest.raises(CapabilityUnavailableError, match="names two music backends"):
        reg.music._residency_target({"provider": "minimax-music3", "backend": "stub-high"})


# --- deleting a plugin-declared model: through its declaration, with truthful blockers ----------

_DELETABLE = {
    **_PLANNED,
    MM: dict(_PLANNED[MM], cached=[MM_MODEL]),
    # Another backend's model that requires the same repository: deleting it is "shared".
    HIGH: dict(_DECLS[HIGH], downloads={"org/high-model": {"requires": [{"repo_id": "MiniMaxAI/MiniMax-Music3"}]}}),
}


@pytest.fixture()
def hf_host(tmp_path, monkeypatch):
    """A temporary Hugging Face cache (never the real one) holding the 8-bit package and the published repo."""
    from tests.models_engines_fakes import isolate_host, make_hf_repo

    import gc

    gc.collect()  # registries of earlier tests (and the backends they built) are gone
    host = isolate_host(tmp_path, monkeypatch)
    _install(monkeypatch, _DECLARING, _DELETABLE)
    folders = {
        MM_MODEL: make_hf_repo(host["hf"], MM_MODEL, {"language_model/model.safetensors": b"w" * 40}),
        "MiniMaxAI/MiniMax-Music3": make_hf_repo(host["hf"], "MiniMaxAI/MiniMax-Music3", {"config.json": b"{}"}, revision="b" * 40),
    }
    return host, folders


@pytest.mark.basic
def test_a_declared_model_deletes_through_its_declaration_when_idle(hf_host):
    from abstractcore.config import model_materializer as mm

    _host, folders = hf_host
    for provider in ("minimax-music3", MM):  # short name or full id
        check = mm.delete_blockers(provider, MM_MODEL)
        assert check["found"] is True and check["delete_blockers"] == [], check
        assert check["row"]["artifact"] == MM_MODEL and check["row"]["declared_model"] == MM_MODEL
    planned = mm.delete_artifact(MM, MM_MODEL, dry_run=True)
    assert planned["status"] == "planned" and folders[MM_MODEL].exists()
    done = mm.delete_artifact(MM, MM_MODEL)
    assert done["status"] == "deleted", done
    assert not folders[MM_MODEL].exists() and folders["MiniMaxAI/MiniMax-Music3"].exists()


@pytest.mark.basic
def test_a_declared_model_the_backend_holds_loaded_or_another_model_requires_is_blocked(hf_host):
    from abstractcore.config import model_materializer as mm

    _host, folders = hf_host
    reg = CapabilityRegistry(object())
    backend = reg._get_instance_for_backend_id("music", MM)  # the backend, built in this process
    backend.list_loaded_models = lambda filters=None: [{"model": MM_MODEL, "loaded": True, "resident": True}]
    check = mm.delete_blockers("minimax-music3", MM_MODEL)
    assert check["found"] is True and check["delete_blockers"] == ["loaded"]
    refused = mm.delete_artifact(MM, MM_MODEL)
    assert refused["status"] == "refused" and folders[MM_MODEL].exists()
    shared = mm.delete_blockers("minimax-music3", "MiniMaxAI/MiniMax-Music3")
    assert shared["delete_blockers"] == [f"required_by:{HIGH}/org/high-model"]  # who requires it is named
    del reg, backend
    import gc

    gc.collect()
    assert mm.delete_blockers("minimax-music3", MM_MODEL)["delete_blockers"] == []  # no registry holds it now


@pytest.mark.basic
def test_a_model_a_backend_does_not_declare_or_a_remote_backend_is_a_typed_refusal(hf_host):
    from abstractcore.config import model_materializer as mm

    _host, folders = hf_host
    for provider, model, blocker in [
        ("minimax-music3", "org/not-declared", "no_declared_download"),
        ("stub-high", MM_MODEL, "no_declared_download"),  # another backend's model: a backend deletes only its own
        ("acemusic", "acemusic/ace-step-api", "remote_engine"),
    ]:
        check = mm.delete_blockers(provider, model)
        assert (check["found"], check["delete_blockers"]) == (False, [blocker]), check
        assert "no delete verb" not in (check["error"] or "")
        out = mm.delete_artifact(provider, model)
        assert out["status"] == "refused" and out["delete_blockers"] == [blocker]
    assert folders[MM_MODEL].exists()


@pytest.mark.basic
def test_the_server_delete_route_answers_409_with_the_blockers_and_deletes_a_declared_model(hf_host, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    from abstractcore.server import app as server_app

    _host, folders = hf_host
    monkeypatch.delenv("ABSTRACTCORE_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED", "1")
    monkeypatch.setenv("ABSTRACTCORE_SERVER_BIND_HOST", "127.0.0.1")
    client = TestClient(server_app.app)
    undeclared = client.post("/acore/models/delete", json={"provider": "minimax-music3", "artifact": "org/not-declared"})
    assert undeclared.status_code == 409 and undeclared.json()["delete_blockers"] == ["no_declared_download"]
    job = client.post("/acore/models/delete", json={"provider": "minimax-music3", "artifact": MM_MODEL}).json()
    for _ in range(100):
        state = client.get(f"/acore/jobs/{job['job_id']}").json()
        if state.get("status") in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert state["status"] == "completed", state  # the job follows the same declared path
    assert not folders[MM_MODEL].exists()


# --- review pass 7 ---------------------------------------------------------------------------


@pytest.mark.basic
def test_an_unfinished_download_marker_wins_over_the_backends_verdict(hf_host):
    """Reviewer t01: the plugin said "usable" over an interrupted download; probe answered
    installed and a download "already installed", so it could never resume."""
    import json as _json

    from abstractcore.config import model_materializer as mm

    host, folders = hf_host
    assert mm.probe("minimax-music3", MM_MODEL).status == mm.PRESENCE_INSTALLED  # the plugin: usable
    (folders[MM_MODEL] / mm._HF_MARKER).write_text(_json.dumps({
        "repo_id": MM_MODEL, "revision": "a" * 40,
        "files": [{"name": "language_model/model.safetensors", "size": 40, "etag": "x"},
                  {"name": "transformer/diffusion_pytorch_model.safetensors", "size": 5_000_000_000, "etag": "y"}],
    }))
    cut = mm.probe("minimax-music3", MM_MODEL)
    assert cut.status == mm.PRESENCE_ABSENT and cut.summary == "Download interrupted.", cut
    assert cut.downloadable is True and cut.instruction.endswith(f"abstractcore models download minimax-music3 {MM_MODEL}")
    assert mm.download("minimax-music3", MM_MODEL, dry_run=True).status == "planned"  # resumes, not "already installed"


@pytest.mark.basic
def test_a_listing_states_usable_and_cached_on_the_record_and_absent_means_runnable(monkeypatch):
    """Reviewer t04: a plugin's `usable` / `cached` were hidden under `raw_metadata`."""
    _install(monkeypatch, _DECLARING, _DECLS)

    def listing(self, task=None, provider=None, provider_id=None):
        return [
            {"model_id": MM_MODEL, "backend_id": MM, "metadata": {"usable": False, "cached": False}},
            {"model_id": "MiniMaxAI/MiniMax-Music3", "backend_id": MM, "usable": True, "cached": True},
            {"model_id": "org/high-model", "backend_id": HIGH},
        ]

    monkeypatch.setattr(_DeclaringStub, "list_models", listing)
    records = {r["model_id"]: r for r in CapabilityRegistry(object()).list_models("music")}
    assert (records[MM_MODEL]["usable"], records[MM_MODEL]["cached"]) == (False, False)
    assert (records["MiniMaxAI/MiniMax-Music3"]["usable"], records["MiniMaxAI/MiniMax-Music3"]["cached"]) == (True, True)
    assert "usable" not in records["org/high-model"] and "cached" not in records["org/high-model"]


@pytest.mark.basic
def test_a_failing_residency_listing_blocks_a_delete_as_an_unknown_state(hf_host):
    """Reviewer pass 7 D: a backend whose `list_loaded_models` raises was read as "nothing loaded"."""
    import gc

    from abstractcore.config import model_materializer as mm

    _host, folders = hf_host
    reg = CapabilityRegistry(object())
    backend = reg._get_instance_for_backend_id("music", MM)

    def broken(filters=None):
        raise RuntimeError("residency table locked")

    backend.list_loaded_models = broken
    check = mm.delete_blockers("minimax-music3", MM_MODEL)
    assert check["delete_blockers"] == [f"loaded_state_unknown:{MM}"]
    assert "residency table locked" in check["error"]
    refused = mm.delete_artifact(MM, MM_MODEL)
    assert refused["status"] == "refused" and "residency table locked" in refused["message"] and folders[MM_MODEL].exists()
    forced = mm.delete_artifact(MM, MM_MODEL, force=True)
    assert forced["status"] == "deleted" and not folders[MM_MODEL].exists()
    del reg, backend
    gc.collect()


@pytest.mark.basic
def test_the_generic_hugging_face_verb_carries_a_declared_repositorys_blockers(hf_host):
    """Reviewer e02: `delete huggingface <repo>` bypassed the blockers of a repository a
    capability backend declares (resident model; a repository another model requires)."""
    import gc

    from abstractcore.config import model_materializer as mm

    _host, folders = hf_host
    assert mm.delete_blockers("huggingface", MM_MODEL)["delete_blockers"] == []  # idle: nothing blocks
    required = mm.delete_blockers("huggingface", "MiniMaxAI/MiniMax-Music3")
    assert required["delete_blockers"] == [f"required_by:{HIGH}/org/high-model"]
    reg = CapabilityRegistry(object())
    backend = reg._get_instance_for_backend_id("music", MM)
    backend.list_loaded_models = lambda filters=None: [{"model": MM_MODEL, "loaded": True}]
    assert mm.delete_blockers("huggingface", MM_MODEL)["delete_blockers"] == ["loaded"]
    refused = mm.delete_artifact("huggingface", MM_MODEL)
    assert refused["status"] == "refused" and folders[MM_MODEL].exists()

    def broken(filters=None):
        raise RuntimeError("residency table locked")

    backend.list_loaded_models = broken
    unknown = mm.delete_blockers("huggingface", MM_MODEL)
    assert unknown["delete_blockers"] == [f"loaded_state_unknown:{MM}"] and "residency table locked" in unknown["error"]
    assert mm.delete_artifact("huggingface", MM_MODEL, force=True)["status"] == "deleted"  # force overrides, as for the others
    assert not folders[MM_MODEL].exists()
    del reg, backend
    gc.collect()
