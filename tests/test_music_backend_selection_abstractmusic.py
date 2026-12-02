"""Backend and model selection against the REAL AbstractMusic plugin (skipped without it).

Every row of the selection matrix runs the published plugin's own registration and its own
capability code; only each backend's `generate_audio` (the call that would load weights or
reach a service) is replaced by a recorder, and every network path raises. Nothing loads a
model, nothing touches the GPU or the network.

Rows (owner rules 2026-12-02: a named provider, backend or model is used, or the call fails
naming it; never another backend):
- host preference by full id / short name -> that backend; an unknown name -> refused, named;
- per request `provider=` / `backend=` (full id or short name) -> that backend;
- a model only (request `model=`, host `music_model_id`) -> the backend that declares it;
- a model no backend declares -> refused, naming it and the declared models;
- a backend and a model that disagree -> refused (by the plugin; AbstractCore does not mask it);
- nothing named -> the highest-priority registered backend, as before.
"""

from __future__ import annotations

import importlib.metadata
import socket
import urllib.request
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

plugin = pytest.importorskip("abstractmusic.integrations.abstractcore_plugin")

from abstractcore.capabilities.errors import CapabilityUnavailableError  # noqa: E402
from abstractcore.capabilities.registry import CapabilityRegistry  # noqa: E402
from abstractcore.core.interface import AbstractCoreInterface  # noqa: E402
from abstractcore.core.types import GenerateResponse  # noqa: E402

MINIMAX = "abstractmusic:minimax-music3"
ACESTEP = "abstractmusic:acestep"
MINIMAX_8BIT = "AbstractFramework/minimax-music3-8bit"
ACESTEP_MODEL = "ACE-Step/acestep-v15-xl-turbo-diffusers"

# backend class -> the backend id its capability registers (the recorder reports the id).
_BACKEND_CLASSES = {
    ("abstractmusic.backends.acestep", "AceStepBackend"): ACESTEP,
    ("abstractmusic.backends.minimax_music3", "MiniMaxMusic3Backend"): MINIMAX,
    ("abstractmusic.backends.stable_audio_3", "StableAudio3Backend"): "abstractmusic:stable-audio-3",
    ("abstractmusic.backends.stable_audio", "StableAudioBackend"): "abstractmusic:stable-audio",
    ("abstractmusic.backends.diffusers_audio", "DiffusersAudioBackend"): "abstractmusic:diffusers",
    ("abstractmusic.backends.elevenlabs_music", "ElevenLabsMusicBackend"): "abstractmusic:elevenlabs-music",
    ("abstractmusic.backends.acemusic", "AceMusicBackend"): "abstractmusic:acemusic",
}


# What AbstractMusic declares at registration (`CapabilityRegistry.declare_models`), as its next
# release will: the generic Diffusers backend declares no model (it runs any checkpoint).
STATIC_DECLARATIONS = {
    ACESTEP: (
        ["ACE-Step/acestep-v15-xl-turbo-diffusers", "ACE-Step/acestep-v15-xl-base-diffusers", "ACE-Step/acestep-v15-xl-sft-diffusers"],
        None,
    ),
    MINIMAX: (["AbstractFramework/minimax-music3-8bit", "AbstractFramework/minimax-music3-4bit", "MiniMaxAI/MiniMax-Music3"], None),
    "abstractmusic:stable-audio-3": (
        ["stabilityai/stable-audio-3-small-music", "stabilityai/stable-audio-3-small-sfx", "stabilityai/stable-audio-3-medium"],
        None,
    ),
    "abstractmusic:stable-audio": (["stabilityai/stable-audio-open-small"], None),
    "abstractmusic:elevenlabs-music": (["elevenlabs/music_v1"], True),
    "abstractmusic:acemusic": (["acemusic/ace-step-api"], True),
    # Declared EMPTY, not left undeclared: an undeclared backend is asked through discovery.
    "abstractmusic:diffusers": ([], None),
}


def _register_and_declare(registry):
    plugin.register(registry)
    if callable(getattr(registry, "declare_models", None)):
        for backend_id, (models, remote) in STATIC_DECLARATIONS.items():
            registry.declare_models("music", backend_id, models, remote=remote)


class _EntryPoint:
    name = "abstractmusic"
    value = "abstractmusic.integrations.abstractcore_plugin:register"

    def load(self):
        return _register_and_declare


class _EntryPoints:
    def select(self, *, group: str):
        return [_EntryPoint()] if group == "abstractcore.capabilities_plugins" else []


class _Owner:
    def __init__(self, **config: Any) -> None:
        self.config = dict(config)


class _Host(AbstractCoreInterface):
    def generate(self, prompt: str, **kwargs):
        return GenerateResponse(content=str(prompt))

    def get_capabilities(self):
        return []

    def unload_model(self, model_name: str) -> None:
        return None


@pytest.fixture()
def ran(monkeypatch) -> Dict[str, List[Any]]:
    """Only AbstractMusic is loaded; each backend's `generate_audio` records instead of running;
    every network attempt is recorded and raises."""

    import importlib

    from abstractmusic.types import GeneratedAsset

    log: Dict[str, List[Any]] = {"calls": [], "network": []}
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints())
    for name in ("ELEVENLABS_API_KEY", "ACEMUSIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def _no_network(*args, **kwargs):
        log["network"].append(repr(args[:1]))
        raise AssertionError(f"network attempt: {args[:1]!r}")

    monkeypatch.setattr(urllib.request, "urlopen", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket.socket, "connect", lambda self, *a, **k: _no_network(*a))

    for (module_name, class_name), backend_id in _BACKEND_CLASSES.items():
        cls = getattr(importlib.import_module(module_name), class_name)

        def _record(self, request, _bid=backend_id):
            # The model the backend runs: its configured id, else its own default (MiniMax-Music3
            # resolves None to its platform default), as the backend reports it.
            model = getattr(getattr(self, "config", None), "model_id", None)
            if not model and callable(getattr(self, "get_capabilities", None)):
                model = getattr(self.get_capabilities(), "model_id", None)
            log["calls"].append((_bid, model))
            return GeneratedAsset(data=b"RIFF", mime_type="audio/wav", metadata={"backend": _bid})

        monkeypatch.setattr(cls, "generate_audio", _record)

    import abstractcore.config.manager as config_manager_module

    monkeypatch.setattr(
        config_manager_module,
        "get_config_manager",
        lambda: SimpleNamespace(config=SimpleNamespace(audio=SimpleNamespace(stt_backend_id=None))),
    )
    return log


def _ran_on(log, backend_id):
    assert log["network"] == []
    assert [bid for bid, _model in log["calls"]] == [backend_id], log["calls"]


def _refused(log):
    assert log["network"] == []
    assert log["calls"] == []


def test_the_plugin_registers_the_seven_backends(ran):
    reg = CapabilityRegistry(_Owner())
    ids = {info.backend_id: info.priority for info in reg.list_backend_infos("music")}
    assert ids[ACESTEP] == 30 and ids[MINIMAX] == 20
    assert len(ids) == 7
    declared = reg.declared_models("music")
    assert MINIMAX_8BIT in declared[MINIMAX]["models"]
    assert ACESTEP_MODEL in declared[ACESTEP]["models"]
    # The generic Diffusers backend declares nothing of its own (it loads what it is given).
    assert declared["abstractmusic:diffusers"]["models"] == []
    assert ran["network"] == []


# --- host preference ---------------------------------------------------------------------


@pytest.mark.parametrize("preference", [MINIMAX, "minimax-music3", "Minimax_Music3"])
def test_host_preference_by_full_id_or_short_name(ran, preference):
    host = _Host(model="dummy", music_backend=preference)
    assert host.music.backend_id == MINIMAX
    host.music.generate("a calm song", lyrics="[verse]\nla la", duration_s=10)
    _ran_on(ran, MINIMAX)


@pytest.mark.parametrize("preference", ["minimax", "minimax-music-3", "abstractmusic:nope"])
def test_host_preference_unknown_name_is_refused_and_named(ran, preference):
    host = _Host(model="dummy", music_backend=preference)
    with pytest.raises(CapabilityUnavailableError) as e:
        host.music.generate("a calm song")
    message = str(e.value)
    assert repr(preference) in message and "set by music_backend" in message
    assert MINIMAX in message and ACESTEP in message
    _refused(ran)


# --- per request -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "selector",
    [{"provider": "minimax-music3"}, {"provider": MINIMAX}, {"backend": "minimax-music3"}, {"backend": MINIMAX}],
)
def test_per_request_provider_or_backend(ran, selector):
    reg = CapabilityRegistry(_Owner())
    out = reg.music.generate("a calm song", lyrics="[verse]\nla la", duration_s=10, **selector)
    assert out["backend_id"] == MINIMAX
    _ran_on(ran, MINIMAX)


def test_per_request_unknown_provider_is_refused_and_named(ran):
    reg = CapabilityRegistry(_Owner())
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("a calm song", provider="minimax")
    assert "'minimax'" in str(e.value) and MINIMAX in str(e.value)
    _refused(ran)


def test_per_request_provider_and_backend_that_disagree_are_refused(ran):
    reg = CapabilityRegistry(_Owner())
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("a calm song", provider="minimax-music3", backend="acestep")
    assert "two music backends" in str(e.value)
    _refused(ran)


# --- a model alone selects its backend -----------------------------------------------------


@pytest.mark.parametrize("model, backend_id", [(MINIMAX_8BIT, MINIMAX), (ACESTEP_MODEL, ACESTEP)])
@pytest.mark.parametrize("call", ["generate", "t2m"])
def test_request_model_selects_the_backend_that_declares_it(ran, model, backend_id, call):
    reg = CapabilityRegistry(_Owner())
    getattr(reg.music, call)("a calm song", model=model, duration_s=10)
    _ran_on(ran, backend_id)
    assert ran["calls"][0][1] == model


@pytest.mark.parametrize("model, backend_id", [(MINIMAX_8BIT, MINIMAX), (ACESTEP_MODEL, ACESTEP)])
def test_config_music_model_id_selects_the_backend_that_declares_it(ran, model, backend_id):
    host = _Host(model="dummy", music_model_id=model)
    assert host.music.backend_id == backend_id
    host.music.generate("a calm song", duration_s=10)
    _ran_on(ran, backend_id)
    assert ran["calls"][0][1] == model


def test_a_model_no_backend_declares_is_refused_and_named(ran):
    reg = CapabilityRegistry(_Owner())
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("a calm song", model="org/not-a-music-model")
    message = str(e.value)
    assert "'org/not-a-music-model'" in message and "No registered music backend declares" in message
    assert MINIMAX_8BIT in message and ACESTEP_MODEL in message
    _refused(ran)


def test_a_config_model_no_backend_declares_is_refused_and_names_the_config_key(ran):
    host = _Host(model="dummy", music_model_id="org/not-a-music-model")
    with pytest.raises(CapabilityUnavailableError) as e:
        host.music.generate("a calm song")
    assert "set by music_model_id" in str(e.value)
    _refused(ran)


# --- backend and model in disagreement -----------------------------------------------------


@pytest.mark.parametrize(
    "selector, model",
    [({"provider": "acestep"}, MINIMAX_8BIT), ({"backend": MINIMAX}, ACESTEP_MODEL)],
)
def test_a_named_backend_and_a_model_it_does_not_run_are_refused(ran, selector, model):
    reg = CapabilityRegistry(_Owner())
    with pytest.raises(Exception) as e:
        reg.music.generate("a calm song", model=model, **selector)
    # The plugin's refusal reaches the caller unmasked: it names the model.
    assert model in str(e.value)
    _refused(ran)


def test_the_plugins_own_refusal_of_a_model_reaches_the_caller_unmasked(ran):
    """A checkpoint no backend declares goes to the named backend, which decides: Stable
    Audio Open runs its one model and refuses another with its own error."""
    reg = CapabilityRegistry(_Owner())
    with pytest.raises(Exception) as e:
        reg.music.generate("a door slam", provider="stable-audio", model="org/custom-checkpoint")
    assert type(e.value).__module__.startswith("abstractmusic"), type(e.value)
    assert "org/custom-checkpoint" in str(e.value)
    _refused(ran)


def test_a_request_model_wins_over_a_host_preference_given_by_full_id(ran):
    host = _Host(model="dummy", music_backend=ACESTEP)
    out = host.music.generate("a calm song", model=MINIMAX_8BIT, duration_s=10)
    assert out["backend_id"] == MINIMAX
    _ran_on(ran, MINIMAX)


def test_a_request_model_wins_over_a_host_preference_given_by_short_name(ran):
    """AbstractMusic 0.2.1 reads the host's raw `music_backend` and refuses a call routed
    elsewhere unless it is a full id; AbstractCore hands it the id it resolved."""
    host = _Host(model="dummy", music_backend="acestep")
    host.music.generate("a calm song", model=MINIMAX_8BIT, duration_s=10)
    _ran_on(ran, MINIMAX)
    assert host.config["music_backend"] == ACESTEP


def test_a_request_provider_wins_over_a_short_name_host_preference_with_a_true_outcome(ran):
    """Adversary item 6: a short-name preference plus another per-request provider used to
    be refused with a false "fell back" message from the plugin."""
    host = _Host(model="dummy", music_backend="acestep")
    host.music.generate("a calm song", provider="minimax-music3", duration_s=10)
    _ran_on(ran, MINIMAX)


# --- nothing named ---------------------------------------------------------------------------


def test_with_nothing_named_the_highest_priority_backend_serves(ran):
    host = _Host(model="dummy")
    assert host.music.backend_id == ACESTEP
    host.music.generate("a calm song", duration_s=10)
    _ran_on(ran, ACESTEP)


# --- the server route --------------------------------------------------------------------------


@pytest.fixture()
def server(ran, monkeypatch):
    from fastapi.testclient import TestClient

    import abstractcore.server.audio_endpoints as ae
    from abstractcore.server.app import app

    monkeypatch.delenv("ABSTRACTCORE_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(ae, "_CORE", None)
    monkeypatch.setattr(ae, "_capability_config", lambda: {})  # no host music route on this machine
    return TestClient(app), ran


@pytest.mark.parametrize(
    "path, body, backend_id",
    [
        ("/v1/audio/music", {"provider": "minimax-music3"}, MINIMAX),
        ("/minimax-music3/v1/audio/music", {}, MINIMAX),
        ("/v1/audio/music", {"model": MINIMAX_8BIT}, MINIMAX),
        ("/v1/audio/music", {"model": ACESTEP_MODEL}, ACESTEP),
    ],
)
def test_server_route_selects_by_provider_or_model(server, path, body, backend_id):
    client, log = server
    resp = client.post(path, json={"prompt": "a calm song", "duration_s": 10, **body})
    assert resp.status_code == 200, resp.text[:400]
    _ran_on(log, backend_id)


def test_server_request_model_wins_over_the_stored_route(server, monkeypatch):
    """A stored `output.music` route (backend + model) applies to what the request leaves
    unnamed: a request naming only a MiniMax model runs on MiniMax-Music3."""
    import abstractcore.server.audio_endpoints as ae

    client, log = server
    stored = {"music_backend": "stable-audio-3", "music_model_id": "stabilityai/stable-audio-3-small-music"}
    monkeypatch.setattr(ae, "_capability_config", lambda: dict(stored))
    resp = client.post("/v1/audio/music", json={"prompt": "a calm song", "duration_s": 10, "model": MINIMAX_8BIT})
    assert resp.status_code == 200, resp.text[:400]
    _ran_on(log, MINIMAX)
    assert resp.headers["X-AbstractCore-Music-Backend"] == MINIMAX


def test_server_reports_the_backend_and_model_that_ran_in_headers(server):
    import json

    client, log = server
    resp = client.post("/v1/audio/music", json={"prompt": "a calm song", "duration_s": 10, "provider": "minimax-music3"})
    assert resp.status_code == 200, resp.text[:400]
    assert resp.content.startswith(b"RIFF")  # the body is still the audio
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.headers["X-AbstractCore-Music-Backend"] == MINIMAX
    metadata = json.loads(resp.headers["X-AbstractCore-Music-Metadata"])
    assert metadata["backend"] == MINIMAX  # what the backend itself reported


@pytest.mark.parametrize(
    "body, status",
    [({"provider": "minimax"}, 400), ({"model": "org/not-a-music-model"}, 400), ({"provider": "acestep", "model": MINIMAX_8BIT}, 400)],
)
def test_server_route_refuses_what_selects_nothing(server, body, status):
    client, log = server
    resp = client.post("/v1/audio/music", json={"prompt": "a calm song", **body})
    assert resp.status_code >= 400, resp.text[:400]
    if status is not None:
        assert resp.status_code == status
    _refused(log)


# --- the media-only capability host (AbstractRuntime's path) -----------------------------------


def test_the_media_only_host_runs_music_with_the_planner_on_and_reports_what_ran(ran, monkeypatch):
    """AbstractMusic plans by default with the host's text service when one is offered; the
    media-only host has no text model, so it offers none and the plugin plans on its own
    (before: every request failed unless it sent planning=False)."""
    from abstractcore.config import manager as capability_config_manager
    from abstractcore.providers.capability_host import create_capability_host

    class _NoDefaults:
        def get_capability_default(self, *args, **kwargs):
            return {"source": "not_configured"}

    monkeypatch.setattr(capability_config_manager, "get_config_manager", lambda: _NoDefaults())
    resp = create_capability_host().generate(
        "an upbeat pop song", output={"modality": "music", "model": MINIMAX_8BIT, "lyrics": "[verse]\nla", "duration_s": 10}
    )
    _ran_on(ran, MINIMAX)
    item = resp.outputs["music"][0]
    assert item.backend_id == MINIMAX
    assert item.metadata["backend"] == MINIMAX  # the backend's own report reached the caller
    assert "settings_sources" in item.metadata


# --- static declarations: routing by model builds nothing else and touches no network -----------


def test_routing_by_model_builds_only_the_selected_backend_even_with_remote_credentials(ran, monkeypatch):
    """With remote credentials in the environment, AbstractMusic's discovery would probe the
    remote services; a statically declared backend is never asked, so nothing is probed."""
    monkeypatch.setenv("ELEVENLABS_API_KEY", "fake-key")
    monkeypatch.setenv("ACEMUSIC_API_KEY", "fake-key")
    built = []
    original = plugin._AbstractMusicCapabilityBase.__init__

    def recording_init(self, owner, *, registry=None):
        built.append(self.backend_id)
        original(self, owner, registry=registry)

    monkeypatch.setattr(plugin._AbstractMusicCapabilityBase, "__init__", recording_init)
    reg = CapabilityRegistry(_Owner())
    assert reg.select_backend_id("music", model=MINIMAX_8BIT) == MINIMAX
    assert built == []  # no backend built to answer declarations
    reg.music.generate("a calm song", model=MINIMAX_8BIT, duration_s=10)
    assert built == [MINIMAX]
    _ran_on(ran, MINIMAX)
