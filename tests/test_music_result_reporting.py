"""What ran reaches the caller, on every music path (AbstractRuntime's gaps, 2026-12-02).

- the backend's own report of a run (`.metadata` of the bytes it returns, or of the artifact it
  stored) reaches `GeneratedItem.metadata`, with the backend and model that RAN (not the
  default backend), through the library, the facade and the server (response headers);
- no format named = none sent: the backend's own default applies and its MIME type is reported;
- a media-only capability host offers plugins no text service it cannot run;
- discovery lists every registered music backend, a second plugin's included, asking each
  plugin once.

Stub plugins only: nothing loads a model, nothing touches the network.
"""

from __future__ import annotations

import importlib.metadata
import json
from typing import Any, Dict, List

import pytest

from abstractcore.capabilities.host import DefaultCapabilityHostContext
from abstractcore.config import manager as capability_config_manager
from abstractcore.providers.capability_host import create_capability_host

MP3 = b"ID3\x04\x00fake-mp3"


class _Audio(bytes):
    """Like AbstractMusic's GeneratedAudioBytes: bytes carrying what ran."""

    def __new__(cls, data: bytes, *, metadata: Dict[str, Any], mime_type: str):
        obj = super().__new__(cls, data)
        obj.metadata = dict(metadata)
        obj.mime_type = mime_type
        return obj


class _EntryPoint:
    def __init__(self, name: str, register):
        self.name = name
        self.value = f"tests.{name}:register"
        self._register = register

    def load(self):
        return self._register


class _EntryPoints:
    def __init__(self, eps):
        self._eps = list(eps)

    def select(self, *, group: str):
        return list(self._eps) if group == "abstractcore.capabilities_plugins" else []


# backend id -> (priority, the model it declares, the plugin group answering for it)
_BACKENDS = {
    "pkga:one": (10, "a/one-model", "pkga"),
    "pkga:two": (5, "a/two-model", "pkga"),
    "pkgb:three": (0, "b/three-model", "pkgb"),
}


def _plugin(group: str, log: Dict[str, List[Any]]):
    members = {bid: spec for bid, spec in _BACKENDS.items() if spec[2] == group}

    def register(registry):
        class _Music:
            def __init__(self, backend_id: str):
                self.backend_id = backend_id

            def generate(self, prompt, *, task=None, **kwargs):
                log.setdefault("calls", []).append((self.backend_id, dict(kwargs)))
                model = kwargs.get("model") or _BACKENDS[self.backend_id][1]
                meta = {"backend": self.backend_id, "model_id": model, "model_id_source": "request", "runtime": "stub"}
                store = kwargs.get("artifact_store")
                if store is not None:  # the plugin stores the bytes itself (AbstractMusic does)
                    stored = store.store(MP3, content_type="audio/mpeg")
                    return {"$artifact": stored["artifact_id"], "content_type": "audio/mpeg", "metadata": meta}
                return _Audio(MP3, metadata=meta, mime_type="audio/mpeg")

            def t2m(self, prompt, **kwargs):
                return self.generate(prompt, **kwargs)

            def _discovery(self, what):
                log.setdefault("discovery", []).append((self.backend_id, what))

            def provider_details(self, task=None):
                self._discovery("provider_details")
                return [
                    {"provider_id": bid.split(":")[1], "backend_id": bid, "usable": True, "metadata": {"models": [spec[1]]}}
                    for bid, spec in members.items()
                ]

            def available_providers(self, task=None):
                self._discovery("available_providers")
                return [{"provider_id": bid.split(":")[1], "backend_id": bid} for bid in members]

            def list_models(self, task=None, provider=None, provider_id=None):
                self._discovery("list_models")
                return [{"model_id": spec[1], "backend_id": bid} for bid, spec in members.items()]

        for bid, (priority, model, _group) in members.items():
            registry.register_music_backend(backend_id=bid, factory=lambda _owner, b=bid: _Music(b), priority=priority)
            registry.declare_models("music", bid, [model])

    return _EntryPoint(group, register)


class _Store:
    def __init__(self):
        self.stored: List[bytes] = []

    def store(self, content, *, content_type=None, run_id=None, tags=None, artifact_id=None, **_kw):
        self.stored.append(bytes(content))
        return {"artifact_id": f"art-{len(self.stored)}"}


@pytest.fixture()
def log(monkeypatch) -> Dict[str, List[Any]]:
    recorded: Dict[str, List[Any]] = {}
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda: _EntryPoints([_plugin("pkga", recorded), _plugin("pkgb", recorded)])
    )

    class _NoDefaults:
        def get_capability_default(self, *args, **kwargs):
            return {"source": "not_configured"}

    monkeypatch.setattr(capability_config_manager, "get_config_manager", lambda: _NoDefaults())
    return recorded


# --- gap 1: the backend's report reaches the caller ------------------------------------------


@pytest.mark.basic
def test_library_music_output_reports_what_ran_with_the_backends_metadata(log):
    item = create_capability_host().generate("a song", output={"modality": "music", "provider": "three"}).outputs["music"][0]
    assert item.backend_id == "pkgb:three" and item.model == "b/three-model"
    assert item.metadata["runtime"] == "stub" and item.metadata["model_id_source"] == "request"
    assert item.data == MP3


@pytest.mark.basic
def test_a_plugin_stored_artifact_reports_the_backend_that_ran_not_the_default(log):
    store = _Store()
    host = create_capability_host()
    resp = host.generate("a song", output={"modality": "music", "model": "a/two-model"}, artifact_store=store)
    item = resp.outputs["music"][0]
    assert item.artifact_ref and item.artifact_ref["$artifact"] == "art-1"
    assert item.backend_id == "pkga:two"  # the default backend is pkga:one
    assert item.model == "a/two-model" and item.metadata["runtime"] == "stub"


@pytest.mark.basic
def test_the_facade_keeps_the_backends_metadata(log):
    reg = create_capability_host().capabilities
    raw = reg.music.t2m("a song", provider="three")
    assert raw.metadata["backend"] == "pkgb:three"  # t2m: the backend's own result, unchanged
    out = reg.music.generate("a song", provider="three")
    assert out["backend_id"] == "pkgb:three" and out["metadata"]["runtime"] == "stub" and out["mime_type"] == "audio/mpeg"


# --- gap 4: no format named, none sent ----------------------------------------------------------


@pytest.mark.basic
def test_no_format_named_sends_none_and_reports_the_backends_type(log):
    item = create_capability_host().generate("a song", output={"modality": "music", "provider": "three"}).outputs["music"][0]
    assert "format" not in log["calls"][-1][1]
    assert item.content_type == "audio/mpeg" and item.format == "mp3"

    create_capability_host().generate("a song", output={"modality": "music", "provider": "three", "format": "wav"})
    assert log["calls"][-1][1]["format"] == "wav"  # a named format is sent (the backend accepts or refuses it)


# --- gap 2: the server says what ran -------------------------------------------------------------


@pytest.mark.basic
def test_server_music_reports_backend_model_and_metadata_in_headers(log, monkeypatch):
    from fastapi.testclient import TestClient

    import abstractcore.server.audio_endpoints as ae
    from abstractcore.server.app import app

    for name in ("ABSTRACTCORE_AUTH_TOKEN", "ACEMUSIC_API_KEY", "ELEVENLABS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ae, "_CORE", None)
    monkeypatch.setattr(ae, "_capability_config", lambda: {})
    resp = TestClient(app).post("/v1/audio/music", json={"prompt": "a song", "model": "b/three-model"})
    assert resp.status_code == 200, resp.text[:300]
    assert resp.content == MP3
    assert resp.headers["content-type"].startswith("audio/mpeg")  # no format named: the backend's own
    assert resp.headers["X-AbstractCore-Music-Backend"] == "pkgb:three"
    assert resp.headers["X-AbstractCore-Music-Model"] == "b/three-model"
    assert json.loads(resp.headers["X-AbstractCore-Music-Metadata"])["runtime"] == "stub"
    assert "format" not in log["calls"][-1][1]


# --- gap 3: no text service a host cannot run ----------------------------------------------------


@pytest.mark.basic
def test_a_media_only_host_offers_plugins_no_text_service(log):
    host = create_capability_host()
    context = host.capability_host_context
    assert context.text is None
    with pytest.raises(KeyError, match="no text model"):
        context.service("text")


@pytest.mark.basic
def test_a_host_with_a_text_model_still_offers_its_text_service():
    class _Owner:
        pass

    context = DefaultCapabilityHostContext(_Owner())
    assert context.text is not None and context.service("text") is not None


# --- gap 5: discovery covers every registered backend --------------------------------------------


@pytest.mark.basic
def test_discovery_lists_every_registered_music_backend_asking_each_plugin_once(log):
    reg = create_capability_host().capabilities
    providers = {p["backend_id"] for p in reg.available_providers("music")}
    models = {(m["backend_id"], m["model_id"]) for m in reg.list_models("music")}
    details = {d["backend_id"] for d in reg.music.provider_details()}
    assert providers == details == {"pkga:one", "pkga:two", "pkgb:three"}
    assert models == {("pkga:one", "a/one-model"), ("pkga:two", "a/two-model"), ("pkgb:three", "b/three-model")}
    asked = {bid for bid, what in log["discovery"] if what != "provider_details"}
    assert asked == {"pkga:one", "pkgb:three"}  # pkga:two is answered for by pkga:one


@pytest.mark.basic
def test_the_servers_capability_core_offers_plugins_no_text_service(log):
    """Item 14 (round 2): its text "generation" only echoes the prompt."""
    from abstractcore.server.capability_generation import create_capability_generation_core

    assert create_capability_generation_core().capability_host_context.text is None
