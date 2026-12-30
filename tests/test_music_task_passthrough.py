"""The music task reaches the backend as the request names it, or not at all.

AbstractCore names no music task of its own: a request that names none hands none to the backend,
which runs the selected model's own task (AbstractMusic: text_to_music for a music model, its only
task for a sound-effect model) and reports it; the result lands under `sound` when the task that
ran is text_to_audio, under `music` otherwise. With nothing named at any level and a task named,
the priority default is the highest-priority backend that lists that task, never a backend that
cannot do it; none that does is a refusal naming the task."""

from __future__ import annotations

import importlib.metadata
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from abstractcore.capabilities.errors import CapabilityUnavailableError
from abstractcore.capabilities.registry import CapabilityRegistry
from abstractcore.providers.capability_host import create_capability_host
from abstractcore.config import manager as capability_config_manager

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 24

SONG_MODEL = "org/song-model"  # text_to_music only
SFX_MODEL = "org/sfx-model"  # text_to_audio only
BOTH_MODEL = "org/both-model"  # both tasks


class _EntryPoint:
    def __init__(self, name: str, obj):
        self.name, self.value, self._obj = name, f"tests.{name}:register", obj

    def load(self):
        return self._obj


class _EntryPoints:
    def __init__(self, eps):
        self._eps = list(eps)

    def select(self, *, group: str):
        return list(self._eps) if group == "abstractcore.capabilities_plugins" else []


class _Audio(bytes):
    pass


#: backend id -> (priority, model, tasks the model does)
_BACKENDS = {
    "pkg:song": (30, SONG_MODEL, ("text_to_music",)),
    "pkg:both": (20, BOTH_MODEL, ("text_to_music", "text_to_audio")),
    "pkg:sfx": (10, SFX_MODEL, ("text_to_audio",)),
}


def _plugin(log: Dict[str, List[Any]], backends: Dict[str, tuple]):
    def register(registry):
        class _Music:
            def __init__(self, backend_id: str):
                self.backend_id = backend_id

            def list_operations(self, *, task=None):
                log.setdefault("discovery", []).append((self.backend_id, "list_operations", task))
                tasks = backends[self.backend_id][2]
                return [{"operation_id": t, "task": t} for t in tasks if task in (None, t)]

            def available_providers(self, *, task=None):
                log.setdefault("discovery", []).append((self.backend_id, "available_providers", task))
                return [{"provider_id": bid.split(":")[1], "backend_id": bid} for bid, spec in backends.items() if task in (None, *spec[2])]

            def list_models(self, *, task=None, provider=None, provider_id=None):
                log.setdefault("discovery", []).append((self.backend_id, "list_models", task))
                return [{"model_id": spec[1], "backend_id": bid} for bid, spec in backends.items() if task in (None, *spec[2])]

            def generate(self, prompt, *, task=None, **kwargs):
                log.setdefault("calls", []).append((self.backend_id, task, dict(kwargs)))
                tasks = backends[self.backend_id][2]
                # AbstractMusic's rule: the named task, else text_to_music when the model does
                # it, else its only task; a task the model does not do is refused, never replaced.
                ran = task or ("text_to_music" if "text_to_music" in tasks else tasks[0])
                if ran not in tasks:
                    raise ValueError(f"{backends[self.backend_id][1]} does not do the task {ran!r}; its tasks: {', '.join(tasks)}.")
                out = _Audio(WAV)
                out.metadata = {"backend": self.backend_id, "model_id": backends[self.backend_id][1], "task": ran, "served_model_id": "the-checkpoint-the-service-named"}
                out.mime_type = "audio/wav"
                return out

            def t2m(self, prompt, **kwargs):
                return self.generate(prompt, **kwargs)

        for bid, (priority, model, _tasks) in backends.items():
            registry.register_music_backend(backend_id=bid, factory=lambda _owner, b=bid: _Music(b), priority=priority)
            registry.declare_models("music", bid, [model])

    return _EntryPoint("pkg", register)


def _install(monkeypatch, log, backends=_BACKENDS):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_plugin(log, backends)]))

    class _NoDefaults:
        config = SimpleNamespace(audio=SimpleNamespace(stt_backend_id=None))

        def get_capability_default(self, *args, **kwargs):
            return {"source": "not_configured"}

    monkeypatch.setattr(capability_config_manager, "get_config_manager", lambda: _NoDefaults())


def _host(routes: Dict[str, Any], **config):
    """A host whose stored routes are `routes` (anything else not configured)."""
    scoped = {"output.music": {"source": "not_configured"}, "output.sound": {"source": "not_configured"}}
    scoped.update(routes)
    return create_capability_host(_abstractcore_capability_defaults=scoped, **config)


@pytest.fixture()
def log(monkeypatch) -> Dict[str, List[Any]]:
    recorded: Dict[str, List[Any]] = {}
    _install(monkeypatch, recorded)
    return recorded


# --- the task as named, or not at all --------------------------------------------------------


@pytest.mark.basic
def test_a_request_that_names_no_task_sends_none_and_the_result_follows_what_ran(log):
    host = create_capability_host()
    resp = host.generate("a door slams", output={"modality": "music", "model": SFX_MODEL})
    assert log["calls"][-1][:2] == ("pkg:sfx", None)
    assert "music" not in resp.outputs
    item = resp.outputs["sound"][0]
    assert item.metadata["served_model_id"] == "the-checkpoint-the-service-named"  # the report, whole
    assert item.task == "sound_generation" and item.modality == "sound" and item.metadata["task"] == "text_to_audio"

    resp = host.generate("a calm piece", output={"modality": "music", "model": SONG_MODEL})
    assert log["calls"][-1][:2] == ("pkg:song", None)
    item = resp.outputs["music"][0]
    assert item.task == "music_generation" and item.metadata["task"] == "text_to_music"


@pytest.mark.basic
def test_a_named_task_reaches_the_backend_normalized_and_an_unknown_one_is_refused(log):
    host = create_capability_host()
    host.generate("rain", output={"modality": "sound", "provider": "pkg:both"})
    assert log["calls"][-1][:2] == ("pkg:both", "text_to_audio")
    host.generate("rain", output={"modality": "music", "task": "sfx", "provider": "pkg:both"})
    assert log["calls"][-1][:2] == ("pkg:both", "text_to_audio")
    host.generate("rain", output={"modality": "music", "task": "song", "provider": "pkg:both"})
    assert log["calls"][-1][:2] == ("pkg:both", "text_to_music")
    with pytest.raises(CapabilityUnavailableError, match="Unsupported music task 'bogus'"):
        host.generate("rain", output={"modality": "music", "task": "bogus", "provider": "pkg:both"})


@pytest.mark.basic
def test_a_named_backend_that_cannot_do_the_named_task_refuses_and_is_not_replaced(log):
    with pytest.raises(Exception, match="does not do the task 'text_to_audio'"):
        create_capability_host().generate("rain", output={"modality": "sound", "provider": "pkg:song"})
    assert [c[0] for c in log["calls"]] == ["pkg:song"]


# --- the priority default does the task -------------------------------------------------------


@pytest.mark.basic
def test_with_nothing_named_a_sound_request_goes_to_the_highest_priority_backend_that_does_it(log):
    resp = create_capability_host().generate("rain", output={"modality": "sound"})
    assert log["calls"][-1][:2] == ("pkg:both", "text_to_audio")
    assert resp.outputs["sound"][0].backend_id == "pkg:both"
    # No task named: the highest priority, as before (it runs its model's own task).
    resp = create_capability_host().generate("a calm piece", output={"modality": "music"})
    assert log["calls"][-1][:2] == ("pkg:song", None)
    assert resp.outputs["music"][0].backend_id == "pkg:song"


@pytest.mark.basic
def test_no_backend_doing_the_named_task_is_a_refusal_naming_the_task(monkeypatch):
    recorded: Dict[str, List[Any]] = {}
    _install(monkeypatch, recorded, {"pkg:song": _BACKENDS["pkg:song"]})
    with pytest.raises(CapabilityUnavailableError, match="No registered music backend does the task 'text_to_audio'"):
        create_capability_host().generate("rain", output={"modality": "sound"})
    assert "calls" not in recorded


@pytest.mark.basic
def test_the_selection_reports_the_level_that_decided(log):
    reg = CapabilityRegistry(object())
    assert reg.select("music").named_by is None
    assert reg.select("music", backend="pkg:sfx").named_by == "request"
    assert reg.select("music", model=SFX_MODEL).named_by == "request"
    assert reg.select("music", route_backend="pkg:sfx").named_by == "stored_route"
    assert CapabilityRegistry(object(), preferred_backends={"music": "pkg:sfx"}).select("music").named_by == "host"
    assert reg.backend_ids_by_priority("music") == ["pkg:song", "pkg:both", "pkg:sfx"]


@pytest.mark.basic
def test_the_music_facade_passes_no_task_when_none_is_named(log):
    llm = create_capability_host()
    llm.music.generate("rain")
    assert log["calls"][-1][:2] == ("pkg:song", None)
    llm.music.generate("rain", task="text-to-audio")
    assert log["calls"][-1][:2] == ("pkg:both", "text_to_audio")


# --- a named backend is never replaced, whatever named it --------------------------------------


@pytest.mark.basic
def test_a_backend_named_by_the_host_or_the_stored_route_that_cannot_do_the_task_refuses(log):
    with pytest.raises(Exception, match="does not do the task 'text_to_audio'"):
        create_capability_host(music_backend="pkg:song").generate("rain", output={"modality": "sound"})
    with pytest.raises(Exception, match="does not do the task 'text_to_audio'"):
        _host({"output.sound": {"provider": "pkg:song"}}).generate("rain", output={"modality": "sound"})
    assert [c[0] for c in log["calls"]] == ["pkg:song", "pkg:song"]


# --- every alias is canonical before the stored route is looked up ---------------------------


@pytest.mark.basic
def test_the_task_aliases_music_and_audio_generation_inherit_their_stored_route(log):
    host = _host({"output.music": {"provider": "pkg:both"}, "output.sound": {"provider": "pkg:sfx"}})
    host.generate("a calm piece", output={"modality": "music", "task": "music"})
    assert log["calls"][-1][:2] == ("pkg:both", "text_to_music")
    host.generate("rain", output={"modality": "music", "task": "audio_generation"})
    assert log["calls"][-1][:2] == ("pkg:sfx", "text_to_audio")
    host.generate("rain", output={"modality": "music", "task": "sound-generation"})
    assert log["calls"][-1][:2] == ("pkg:sfx", "text_to_audio")


# --- discovery and generation share one task vocabulary ---------------------------------------


@pytest.mark.basic
def test_discovery_resolves_the_task_as_generation_does(log):
    reg = CapabilityRegistry(object())
    assert reg.available_providers("music", task="song")
    assert reg.list_models("music", task="SFX")
    reg.list_operations("music", task="sound_generation")
    # Providers and models: the plugin is asked once (its one answer covers its backends);
    # operations: EVERY registered backend lists its own, each asked with the resolved task.
    assert [d[2] for d in log["discovery"]] == ["text_to_music", "text_to_audio"] + ["text_to_audio"] * len(_BACKENDS)
    for method in (reg.available_providers, reg.list_models, reg.list_operations):
        with pytest.raises(CapabilityUnavailableError, match="Unsupported music task 'bogus'"):
            method("music", task="bogus")
    assert reg.music.available_providers(task="t2m") and reg.music.list_models(task="sound")


@pytest.mark.basic
def test_the_t2m_facade_resolves_the_task_like_generate(log):
    llm = create_capability_host()
    llm.music.t2m("rain", task="sfx")  # nothing named: the highest-priority backend that does it
    assert log["calls"][-1][:2] == ("pkg:both", "text_to_audio")
    llm.music.t2m("rain")
    assert log["calls"][-1][:2] == ("pkg:song", None)
    with pytest.raises(CapabilityUnavailableError, match="Unsupported music task 'bogus'"):
        llm.music.t2m("rain", task="bogus")
