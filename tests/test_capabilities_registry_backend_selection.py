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
                    "metadata": {"models": list(d.get("models", [])), "cached_models": list(d.get("cached", [])), "reason": d.get("reason", "")},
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
@pytest.mark.parametrize("model_key", ["model", "model_id", "music_model_id"])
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
def test_declarations_are_read_from_a_configuration_free_owner_once_per_covering_answer(monkeypatch):
    """HIGH answers for MM and the remote backend: they are not asked again; the backend
    no answer covered is asked itself. The host's own config never reaches discovery (a
    configured checkpoint is not a declaration)."""
    log = _install(monkeypatch, _DECLARING, _DECLS)
    reg = CapabilityRegistry(SimpleNamespace(config={"music_model_id": "org/host-configured"}))

    declared = reg.declared_models("music")
    assert declared[MM]["models"] == [MM_MODEL, "MiniMaxAI/MiniMax-Music3"]
    assert declared[MM]["cached_models"] == [MM_MODEL]
    assert declared[REMOTE_MUSIC]["remote"] is True
    assert declared[UNLISTED_MUSIC]["models"] == []
    assert [b for b, _cfg in log["owners"]] == [HIGH, UNLISTED_MUSIC]
    assert all(cfg == {} for _b, cfg in log["owners"])
    reg.declared_models("music")  # cached: nothing is built again
    assert len(log["owners"]) == 2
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
        llm, kwargs, source = _DummyProvider(model="dummy"), {"model": "org/unknown"}, "set by the request"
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
    assert HIGH in str(e.value) and MM_MODEL in str(e.value) and f"declared by {MM}" in str(e.value)
    assert log.get("called") is None


@pytest.mark.basic
def test_a_request_model_wins_over_the_host_preference(monkeypatch):
    """What the request names wins over what the host stores: the stored preference
    (`stub-high`) applies only to what the request leaves unnamed."""
    log = _install(monkeypatch, _DECLARING, _DECLS)
    reg = CapabilityRegistry(object(), preferred_backends={"music": "stub-high"}, preferred_backend_sources={"music": "the test"})
    out = reg.music.generate("x", model=MM_MODEL)
    assert out["backend_id"] == MM
    assert log["called"] == [(MM, "generate")]
    # The preference still serves a request that names no model, and receives a
    # checkpoint no backend declares (it accepts or refuses it itself).
    reg.music.generate("y")
    reg.music.generate("z", model="org/custom-ckpt")
    assert log["called"][1:] == [(HIGH, "generate"), (HIGH, "generate")]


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
def test_a_backend_whose_discovery_fails_is_named_in_the_refusal(monkeypatch):
    decls = dict(_DECLS, **{UNLISTED_MUSIC: {"raises": "catalog unreadable"}})
    log = _install(monkeypatch, _DECLARING, decls)
    reg = CapabilityRegistry(object())
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("x", model="org/unknown")
    assert "Discovery failed for" in str(e.value) and UNLISTED_MUSIC in str(e.value) and "catalog unreadable" in str(e.value)
    # The rest still routes; the failed read is not cached.
    assert reg.select_backend_id("music", model=MM_MODEL) == MM
    assert log.get("called") is None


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
def test_preference_inputs_none_means_none_and_malformed_ones_are_refused(monkeypatch):
    """Review item 8."""
    _install(monkeypatch, _ROUTED, _DECLS)
    assert CapabilityRegistry(object(), preferred_backends={"music": None}).music.backend_id == HIGH
    assert CapabilityRegistry(object(), preferred_backends={"music": ""}).music.backend_id == HIGH
    for prefs in ({"music": 123}, {"music": ["minimax-music3"]}, {"music": "   "}, {"Music": "minimax-music3"}, {"musik": "x"}):
        with pytest.raises(ValueError):
            CapabilityRegistry(object(), preferred_backends=prefs)
    _no_global_stt_preference(monkeypatch)
    for config in ({"music_backend": 123}, {"music_backend": "  "}, {"capabilities_preferred_backends": {"Music": "minimax-music3"}}):
        with pytest.raises(ValueError):
            _DummyProvider(model="dummy", **config).capabilities
    reg = CapabilityRegistry(object())
    with pytest.raises(ValueError):
        reg.set_preferred_backend("music", 42)
    reg.set_preferred_backend("music", "minimax-music3")
    assert reg._preferred_backends["music"] == MM  # kept as the registered id it selects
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
    assert problem["preferred_backend"] == "typo" and problem["preference_source"] == "the test" and MM in problem["registered_backends"]
    assert reg.music.capability_catalog()["selection_error"]["preferred_backend"] == "typo"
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
        registered = ["pkga:Dup_Name", "pkga:dup-name"]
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
        assert resp.json()["selection_error"]["preferred_backend"] == "typo"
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
    """M43: a configured preference that selects nothing hands the caller's key to no slot;
    M45: the key-slot helper never matches by prefix."""
    _client, ae, _log, config = routed_server
    config["music_backend"] = "typo"
    assert ae._music_caller_key_config(None) == ()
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
        (lambda: CapabilityRegistry(object()).music.generate("x", model="org/unknown"), (True, "request", "the request")),
        (lambda: CapabilityRegistry(object()).music.generate("x", provider="stub-high", model=MM_MODEL), (True, "request", "model")),
        (lambda: CapabilityRegistry(object()).music.generate("x", engine="x"), (True, "request", "engine")),
        (lambda: CapabilityRegistry(object()).music.generate("x", music_backend="x"), (True, "request", "music_backend")),
        (lambda: CapabilityRegistry(object()).scene3d.generate("x", provider=3), (True, "request", "provider")),
        (lambda: CapabilityRegistry(object(), preferred_backends={"music": "typo"}, preferred_backend_sources={"music": "music_backend"}).music.generate("x"), (True, "host", "music_backend")),
        (lambda: CapabilityRegistry(object(), preferred_backends={"Music": "x"}), (True, "host", "preferred_backends")),
        (lambda: CapabilityRegistry(object(), preferred_backends={"music": 1}), (True, "host", "preferred_backends['music']")),
        (lambda: CapabilityRegistry(object(), preferred_backends={"music": "   "}), (True, "host", "preferred_backends['music']")),
        (lambda: CapabilityRegistry(object(), preferred_models={"music": "org/unknown"}, preferred_model_sources={"music": "music_model_id"}).music.generate("x"), (True, "host", "music_model_id")),
        (lambda: CapabilityRegistry(object()).music.generate("x", _route_provider="typo"), (True, "stored_route", "output.music route")),
        (lambda: CapabilityRegistry(object()).music.generate("x", _route_model="org/unknown"), (True, "stored_route", "output.music route")),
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


@pytest.mark.basic
def test_not_installed_and_failed_to_initialize_are_not_request_refusals(monkeypatch):
    _install(monkeypatch, {"voice": [("pkg:only", 0)]})
    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object()).music.generate("x", provider="minimax-music3")
    assert getattr(e.value, "request_refused", None) is None

    def register(registry):
        def broken(_owner):
            raise RuntimeError("missing extra")

        registry.register_backend(capability="music", backend_id="pkg:broken", factory=broken)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="b", value="b:r", obj=register)]))
    with pytest.raises(CapabilityUnavailableError) as e:
        CapabilityRegistry(object()).music.generate("x", provider="broken")
    assert "failed to initialize" in str(e.value) and getattr(e.value, "request_refused", None) is None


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
    log = _install(monkeypatch, _ROUTED, _DECLS)
    reg = CapabilityRegistry(object())
    reg._ensure_plugins_loaded()
    reg.declare_models("music", MM, [MM_MODEL, "MiniMaxAI/MiniMax-Music3"])
    reg.declare_models("music", HIGH, ["org/high-model"], remote=False)
    reg.declare_models("music", UNLISTED_MUSIC, [])
    declared = reg.declared_models("music")
    assert declared[MM]["models"] == [MM_MODEL, "MiniMaxAI/MiniMax-Music3"]
    assert log.get("owners") is None  # no backend built to ask
    reg.music.generate("x", model="MiniMaxAI/MiniMax-Music3")
    assert [b for b, _cfg in log["owners"]] == [MM] and log["called"] == [(MM, "generate")]


@pytest.mark.basic
def test_declare_models_refuses_an_unregistered_backend_and_malformed_models(monkeypatch):
    _install(monkeypatch, _ROUTED, _DECLS)
    reg = CapabilityRegistry(object())
    reg._ensure_plugins_loaded()
    for args in (("music", "pkg:nope", ["m"]), ("music", MM, "org/one-string"), ("music", MM, ["  "]), ("music", MM, [3])):
        with pytest.raises(ValueError):
            reg.declare_models(*args)


@pytest.mark.basic
def test_a_non_string_provider_in_a_stored_route_is_refused_by_name(monkeypatch):
    from abstractcore.capabilities.backend_selectors import BackendSelectorError

    log = _install(monkeypatch, _ROUTED, _DECLS)
    with pytest.raises(BackendSelectorError) as e:
        _ran(_host(monkeypatch, {"output.music": {"provider": 123}}))
    assert (e.value.request_refused, e.value.named_by, e.value.named_by_source) == (True, "stored_route", "output.music route")
    assert log.get("called") is None
