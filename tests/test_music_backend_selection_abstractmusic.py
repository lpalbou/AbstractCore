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


class _EntryPoint:
    name = "abstractmusic"
    value = "abstractmusic.integrations.abstractcore_plugin:register"

    def load(self):
        return plugin.register  # AbstractMusic >= 0.2.2 declares its models itself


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


def test_the_plugin_registers_every_engine_it_exposes(ran):
    """The registered music backends are exactly the engines the plugin exposes (its own
    engine table, `abstractmusic.engines`, since AbstractMusic 0.6.0): a new engine in
    AbstractMusic is registered here without an AbstractCore change."""
    engines = pytest.importorskip("abstractmusic.engines")
    reg = CapabilityRegistry(_Owner())
    ids = {info.backend_id: info.priority for info in reg.list_backend_infos("music")}
    assert ids[ACESTEP] == 30 and ids[MINIMAX] == 20
    assert set(ids) == {spec.backend_id for spec in engines.ENGINES if spec.in_plugin}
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


def test_a_named_backend_and_a_checkpoint_it_does_not_declare_are_refused_by_core(ran):
    """Stable Audio Open declares the models it runs: a request naming it and another
    checkpoint is refused as asked, before the backend runs."""
    reg = CapabilityRegistry(_Owner())
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.generate("a door slam", provider="stable-audio", model="org/custom-checkpoint")
    assert (e.value.request_refused, e.value.named_by, e.value.named_by_source) == (True, "request", "model")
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
    assert host.config["music_backend"] == "acestep"  # the host's config is never rewritten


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


# --- explicit downloads: what the plugin states it fetches (`declare_models` downloads) ---------

_plans = pytest.mark.skipif(
    not hasattr(plugin, "declared_model_downloads"), reason="this AbstractMusic states no downloads (0.2.2): the refusal stays"
)


@_plans
def test_the_plugin_states_what_a_download_of_each_local_model_fetches(ran):
    from abstractmusic.runtimes.minimax_music3.contract import SNAPSHOT_ALLOW_PATTERNS

    engines = pytest.importorskip("abstractmusic.engines")
    declared = CapabilityRegistry(_Owner()).declared_models("music")
    plans = {bid: entry["downloads"] for bid, entry in declared.items() if entry["downloads"]}
    # Every local engine the plugin exposes states what its downloads fetch; the generic
    # Diffusers backend declares no model of its own; remote services declare no download.
    local = {spec.backend_id for spec in engines.ENGINES if spec.in_plugin and spec.local and not spec.generic}
    assert set(plans) == local and {MINIMAX, ACESTEP, "abstractmusic:stable-audio-3", "abstractmusic:stable-audio"} <= local
    sao = plans["abstractmusic:stable-audio"]["stabilityai/stable-audio-open-small"]
    assert [r["repo_id"] for r in sao["requires"]] == ["t5-base"]  # its text encoder, fetched by the same download
    minimax = plans[MINIMAX]
    assert minimax["MiniMaxAI/MiniMax-Music3"]["allow_patterns"] == list(SNAPSHOT_ALLOW_PATTERNS)
    for package in (MINIMAX_8BIT, "AbstractFramework/minimax-music3-4bit"):
        assert minimax[package]["allow_patterns"] is None and minimax[package]["repo_id"] == package
    assert minimax[MINIMAX_8BIT]["size_bytes"] == 12_600_000_000
    assert plans[ACESTEP][ACESTEP_MODEL]["allow_patterns"] is None


@_plans
def test_a_dry_run_of_the_published_minimax_weights_fetches_only_the_component_folders(ran, monkeypatch):
    from abstractcore.config import model_materializer as mm

    monkeypatch.setattr(mm, "_CAPABILITY_VIEW", None)
    for name in ("_hf_transfer_inprocess", "_hf_transfer_subprocess", "_hf_file_plan"):
        monkeypatch.setattr(mm, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("a transfer started")))
    monkeypatch.setattr(mm, "_probe_huggingface", lambda pid, artifact: mm.ModelPresence(pid, artifact, mm.PRESENCE_ABSENT))
    monkeypatch.setattr(mm, "_music_declaration", lambda pid, fresh=False: {"models": [], "remote": False, "cached_models": []})
    out = mm.download("minimax-music3", "MiniMaxAI/MiniMax-Music3", dry_run=True)
    assert out.status == "planned", out.message
    assert "--include" in out.command and "language_model/*" in out.command and "28.6 GB" in out.message
    package = mm.download("minimax-music3", "AbstractFramework/minimax-music3-4bit", dry_run=True)
    assert package.command == ["huggingface_hub.snapshot_download", "AbstractFramework/minimax-music3-4bit"]


@_plans
@pytest.mark.parametrize("complete", [True, False])
def test_after_an_explicit_download_the_plugin_says_whether_the_model_is_usable(ran, monkeypatch, tmp_path, complete):
    """The real path with only the Hugging Face listing and transfer replaced (they write a
    small snapshot into a scratch cache): AbstractMusic's own check of the files decides."""
    from pathlib import Path

    from abstractcore.config import manager
    from abstractcore.config import model_materializer as mm

    package = "AbstractFramework/minimax-music3-4bit"
    sha = "b" * 40
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))  # where both AbstractMusic and this test look
    monkeypatch.setattr(mm, "_CAPABILITY_VIEW", None)
    monkeypatch.setattr(manager, "operator_forces_hf_offline", lambda: None)
    monkeypatch.setattr(mm, "_hf_download_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(mm, "_disk_shortfall", lambda provider, needed: None)
    monkeypatch.setattr(mm, "_hf_file_plan", lambda repo_id, patterns, token, revision=None: ([], sha, ""))
    seen = {}

    def transfer(snapshot_download, kwargs, watcher):
        seen.update(kwargs)
        snap = Path(kwargs["cache_dir"]) / "models--AbstractFramework--minimax-music3-4bit" / "snapshots" / sha
        for component, weights in (
            ("language_model", "model.safetensors"),
            ("rvq_depth_decoder", "diffusion_pytorch_model.safetensors"),
            ("condition_encoder", "diffusion_pytorch_model.safetensors"),
            ("transformer", "diffusion_pytorch_model.safetensors"),
            ("vocoder", "diffusion_pytorch_model.safetensors"),
        ):
            (snap / component).mkdir(parents=True, exist_ok=True)
            (snap / component / "config.json").write_text("{}")
            if complete or component != "vocoder":
                (snap / component / weights).write_bytes(b"x")
        (snap / "tokenizer").mkdir(parents=True, exist_ok=True)
        (snap / "tokenizer" / "tokenizer.json").write_text("{}")
        return True, str(snap), ""

    monkeypatch.setattr(mm, "_hf_transfer_inprocess", transfer)
    assert mm.probe("minimax-music3", package).status == mm.PRESENCE_ABSENT
    out = mm.download("minimax-music3", package)
    assert seen["repo_id"] == package and "allow_patterns" not in seen  # a package: its whole repository
    if complete:
        assert (out.ok, out.status) == (True, "completed"), out.message
        assert mm.probe("minimax-music3", package).status == mm.PRESENCE_INSTALLED
    else:
        assert (out.ok, out.status) == (False, "failed")
        assert "does not find usable weights" in out.message


@pytest.mark.skipif(
    not hasattr(importlib.import_module("abstractmusic.errors"), "ModelWeightsMissingError"),
    reason="this AbstractMusic reports missing weights as a failed generation (0.2.2)",
)
def test_a_generation_without_the_weights_is_a_refusal_the_server_answers_409(monkeypatch, tmp_path):
    """No recorder here: MiniMax-Music3 runs until it looks for its weights in an empty cache.
    The plugin's refusal (`request_refused`, `named_by = "host"`) is answered 409, not retried as a 500."""
    import socket

    from fastapi.testclient import TestClient

    import abstractcore.config.manager as config_manager_module
    import abstractcore.server.audio_endpoints as ae
    from abstractcore.server.app import app

    def _no_network(*args, **kwargs):
        raise AssertionError(f"network attempt: {args[:1]!r}")

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints())
    monkeypatch.setattr(urllib.request, "urlopen", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    for name in ("ELEVENLABS_API_KEY", "ACEMUSIC_API_KEY", "ABSTRACTCORE_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        config_manager_module,
        "get_config_manager",
        lambda: SimpleNamespace(config=SimpleNamespace(audio=SimpleNamespace(stt_backend_id=None))),
    )
    monkeypatch.setattr(ae, "_CORE", None)
    monkeypatch.setattr(ae, "_capability_config", lambda: {})
    # The case is missing WEIGHTS with the engine installed: whether torch or mlx is installed
    # varies by machine (CI installs neither), so only the backend's engine check is replaced.
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend

    monkeypatch.setattr(MiniMaxMusic3Backend, "_check_runtime_installed", lambda self: None)
    resp = TestClient(app).post(
        "/v1/audio/music",
        json={"prompt": "a calm song", "duration_s": 10, "provider": "minimax-music3", "model": MINIMAX_8BIT, "planning": False},
    )
    assert resp.status_code == 409, resp.text[:400]
    error = resp.json()["error"]
    assert (error["request_refused"], error["named_by"]) == (True, "host")
    assert "not complete on this machine" in error["message"] and "abstractcore models download minimax-music3" in error["message"]


# --- residency: load / list / unload through the music facade, routed like a generation ---------


@pytest.fixture()
def residency(ran, monkeypatch):
    """Preload/unload of the real backend classes replaced by recorders (no weights load)."""
    import importlib

    log: List[Any] = []
    held: set = set()  # the backends a recorder "loaded": what their loaded_state() reports
    for module_name, class_name in (("abstractmusic.backends.minimax_music3", "MiniMaxMusic3Backend"), ("abstractmusic.backends.acestep", "AceStepBackend")):
        cls = getattr(importlib.import_module(module_name), class_name)

        def _model(self):
            return getattr(getattr(self, "config", None), "model_id", None) or getattr(getattr(self, "_config", None), "model_id", None)

        def _preload(self, _n=class_name, _m=_model):
            log.append(("preload", _n, _m(self)))
            held.add(id(self))

        def _unload(self, _n=class_name, _m=_model):
            log.append(("unload", _n, _m(self)))
            held.discard(id(self))

        monkeypatch.setattr(cls, "preload", _preload, raising=False)
        monkeypatch.setattr(cls, "unload", _unload, raising=False)
        monkeypatch.setattr(cls, "loaded_state", lambda self, _m=_model: {"model": _m(self)} if id(self) in held else None, raising=False)
    return CapabilityRegistry(_Owner()), log


_loads_the_named_model = pytest.mark.skipif(
    not hasattr(plugin._AbstractMusicCapabilityBase, "_preload_own"),
    reason="this AbstractMusic (0.2.2) loads its own model whatever a residency request names",
)


@_loads_the_named_model
def test_music_residency_loads_lists_and_unloads_the_backend_and_model_a_request_names(residency):
    reg, log = residency
    package = "AbstractFramework/minimax-music3-4bit"
    loaded = reg.music.load_resident_model({"provider": "minimax-music3", "model": package.lower()})
    assert (loaded["model"], loaded["resident"], loaded["error"]) == (package, True, None)  # the model named, not the default
    # The named package is loaded; the previous backend is released once nothing can refuse the
    # load (these recorders take no before-load callback, so after their preload).
    assert log[-2] == ("preload", "MiniMaxMusic3Backend", package)
    assert log[-1][:2] == ("unload", "MiniMaxMusic3Backend") and log[-1][2] != package  # the default model's backend
    assert not any(entry[0] == "preload" and entry[2] != package for entry in log)
    by_model = reg.music.load_resident_model({"model": ACESTEP_MODEL})  # a model alone selects its backend
    assert by_model["provider"] == "acestep" and by_model["model"] == ACESTEP_MODEL
    listed = reg.music.list_loaded_models()
    assert {(r["provider"], r["model"]) for r in listed} == {("minimax-music3", package), ("acestep", ACESTEP_MODEL)}
    assert [r["model"] for r in reg.music.list_resident_models({"provider": "abstractmusic:minimax-music3"})] == [package]
    unloaded = reg.music.unload_resident_model({"provider": "abstractmusic:minimax-music3"})
    assert (unloaded["state"], unloaded["model"]) == ("unloaded", package)
    assert [r["provider"] for r in reg.music.list_loaded_models()] == ["acestep"]
    with pytest.raises(CapabilityUnavailableError) as e:
        reg.music.load_resident_model({"provider": "minimax"})
    assert e.value.request_refused is True and e.value.named_by == "request"
    with pytest.raises(CapabilityUnavailableError):
        reg.music.load_resident_model({"provider": "acestep", "model": MINIMAX_8BIT})  # not a model acestep runs
    assert ("preload", "AceStepBackend", MINIMAX_8BIT) not in log


@_loads_the_named_model
def test_music_residency_answers_in_use_while_a_generation_holds_the_backend(residency):
    import threading

    reg, _log = residency
    reg.music.load_resident_model({"provider": "minimax-music3"})
    capability = reg._get_instance_for_backend_id("music", MINIMAX)
    held, release = threading.Event(), threading.Event()

    def generation():
        with capability._model_use_lock:
            held.set()
            release.wait(5)

    worker = threading.Thread(target=generation)
    worker.start()
    held.wait(5)
    try:
        out = reg.music.unload_resident_model({"provider": "minimax-music3"})
        assert out["error"]["code"] == "in_use" and out["loaded"] is True  # the plugin's answer, unchanged
        switch = reg.music.load_resident_model({"provider": "minimax-music3", "model": "AbstractFramework/minimax-music3-4bit"})
        assert switch["error"]["code"] == "in_use"
    finally:
        release.set()
        worker.join(5)
    assert reg.music.unload_resident_model({"provider": "minimax-music3"})["state"] == "unloaded"


def test_a_backend_that_loads_another_model_than_the_one_named_is_not_reported_as_loaded(residency, monkeypatch):
    """An older plugin loaded its own model whatever the request named: core says so."""
    reg, _log = residency
    capability = reg._get_instance_for_backend_id("music", MINIMAX)
    monkeypatch.setattr(type(capability), "load_resident_model", lambda self, request: {"model": MINIMAX_8BIT, "resident": True})
    with pytest.raises(CapabilityUnavailableError, match="loaded 'AbstractFramework/minimax-music3-8bit'"):
        reg.music.load_resident_model({"provider": "minimax-music3", "model": "AbstractFramework/minimax-music3-4bit"})
    assert reg.music.load_resident_model({"provider": "minimax-music3", "model": MINIMAX_8BIT})["model"] == MINIMAX_8BIT


def test_server_selection_route_and_listings_with_the_real_plugin(server, monkeypatch):
    from abstractcore.config import model_materializer as mm

    monkeypatch.setattr(mm, "_CAPABILITY_VIEW", None)
    client, log = server
    sel = client.get("/v1/capabilities/music/selection", params={"model": MINIMAX_8BIT})
    assert sel.status_code == 200, sel.text[:300]
    assert (sel.json()["backend_id"], sel.json()["selected_model"], sel.json()["declaring_backends"]) == (MINIMAX, MINIMAX_8BIT, [MINIMAX])
    refused = client.get("/v1/capabilities/music/selection", params={"provider": "acestep", "model": MINIMAX_8BIT})
    assert refused.status_code == 400 and refused.json()["error"]["named_by_source"] == "model"
    assert client.get("/v1/audio/music/models", params={"provider": "minimax"}).status_code == 400  # not a registered name
    details = client.get("/v1/audio/music/provider-details", params={"provider": "minimax-music3"}).json()
    assert [d["backend_id"] for d in details["provider_details"]] == [MINIMAX]
    assert MINIMAX_8BIT in details["declared_models"][MINIMAX]["models"]
    assert log["calls"] == [] and log["network"] == []
