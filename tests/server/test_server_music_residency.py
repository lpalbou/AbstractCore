"""Music residency through the runtime control plane.

The models the music backends hold (ACE-Step, Stable Audio, ...) live in the capability cores
`audio_endpoints` builds for generation: the shared core and the cores built for requests with
load-time options. `/acore/models/loaded` lists them and `/acore/models/unload` releases them
over every one of those cores, building none; a freshly built core would hold nothing.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List

from fastapi.testclient import TestClient


class _FakeMusicResidency:
    """A music facade over one or more resident models: `unload_resident_model` answers the
    plugin's record states (`unloaded`, `not_loaded`, `failed` with `in_use`)."""

    def __init__(self, resident: List[Dict[str, Any]], in_use: str = "") -> None:
        self.resident = [dict(record) for record in resident]
        self.in_use = in_use
        self.calls: List[tuple] = []

    def _record(self, provider: str, model: str, state: str, **more: Any) -> Dict[str, Any]:
        return {
            "task": "text_to_music",
            "provider": provider,
            "model": model,
            "load_id": f"{provider}:{model}",
            "backend_kind": provider,
            "scope": "local_process",
            "state": state,
            "resident": state == "resident",
            "loaded": state == "resident",
            "unloadable": True,
            "error": None,
            **more,
        }

    def list_loaded_models(self, filters: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
        self.calls.append(("list", dict(filters or {})))
        wanted = dict(filters or {})
        provider = str(wanted.get("provider") or "").strip()
        model = str(wanted.get("model") or "").strip()
        return [
            self._record(record["provider"], record["model"], "resident")
            for record in self.resident
            if (not provider or record["provider"] == provider) and (not model or record["model"] == model)
        ]

    def load_resident_model(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append(("load", dict(payload)))
        record = {"provider": payload.get("provider"), "model": payload.get("model")}
        already = record in self.resident
        if not already:
            self.resident.append(record)
        return {**self._record(record["provider"], record["model"], "resident"), "loaded_new": not already}

    def unload_resident_model(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append(("unload", dict(payload)))
        provider = str(payload.get("provider") or "").strip()
        model = str(payload.get("model") or "").strip()
        load_id = str(payload.get("load_id") or "").strip()
        found = next(
            (
                record
                for record in self.resident
                if (load_id and f"{record['provider']}:{record['model']}" == load_id)
                or (not load_id and record["provider"] == provider and (not model or record["model"] == model))
            ),
            None,
        )
        if found is None:
            return self._record(provider, model, "not_loaded")
        if found["model"] == self.in_use:
            return self._record(
                found["provider"], found["model"], "failed",
                resident=True, loaded=True,
                error={"code": "in_use", "message": "A generation is running on this model; unload it when it ends."},
            )
        self.resident.remove(found)
        return self._record(found["provider"], found["model"], "unloaded")


def _core(music: _FakeMusicResidency) -> Any:
    return type("_FakeCore", (), {"music": music})()


def _client(monkeypatch, shared: _FakeMusicResidency, request_cores: Dict[str, Any] | None = None) -> TestClient:
    server_app = importlib.import_module("abstractcore.server.app")
    audio_endpoints = importlib.import_module("abstractcore.server.audio_endpoints")
    server_app._GATEWAY_LOADED_RUNTIMES.clear()
    server_app._GATEWAY_RUNTIME_IDS.clear()
    shared_core = _core(shared)
    monkeypatch.setattr(audio_endpoints, "_CORE", shared_core)
    monkeypatch.setattr(audio_endpoints, "_get_capability_core", lambda: shared_core)
    monkeypatch.setattr(audio_endpoints, "_REQUEST_CORES", dict(request_cores or {}))
    return TestClient(server_app.app)


def test_loaded_lists_the_music_models_of_every_core_built_so_far(monkeypatch) -> None:
    shared = _FakeMusicResidency([{"provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"}])
    other = _FakeMusicResidency([{"provider": "stable-audio-3", "model": "stabilityai/stable-audio-3-small-sfx"}])
    client = _client(monkeypatch, shared, {"fp-1": _core(other)})

    everything = client.get("/acore/models/loaded")
    assert everything.status_code == 200
    models = {(row["provider"], row["model"]) for row in everything.json()["data"] if row.get("task") == "text_to_music"}
    assert models == {("acestep15", "ACE-Step/Ace-Step1.5"), ("stable-audio-3", "stabilityai/stable-audio-3-small-sfx")}
    row = next(row for row in everything.json()["data"] if row.get("provider") == "acestep15")
    assert row["loaded"] is True and row["state"] == "loaded" and "resident" not in row

    for task in ("music_generation", "music", "text_to_music", "sound"):
        listed = client.get("/acore/models/loaded", params={"task": task})
        assert listed.status_code == 200, task
        assert len(listed.json()["data"]) == 2, task

    one = client.get("/acore/models/loaded", params={"task": "music", "provider": "stable-audio-3"})
    assert [row["model"] for row in one.json()["data"]] == ["stabilityai/stable-audio-3-small-sfx"]


def test_unload_names_one_model_and_finds_it_in_the_core_that_holds_it(monkeypatch) -> None:
    shared = _FakeMusicResidency([{"provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"}])
    other = _FakeMusicResidency([{"provider": "stable-audio-3", "model": "stabilityai/stable-audio-3-small-sfx"}])
    client = _client(monkeypatch, shared, {"fp-1": _core(other)})

    unload = client.post(
        "/acore/models/unload",
        json={"task": "music_generation", "provider": "stable-audio-3", "model": "stabilityai/stable-audio-3-small-sfx"},
    )
    assert unload.status_code == 200
    body = unload.json()
    assert body["ok"] is True and body["unloaded"] is True
    assert body["runtime"]["state"] == "unloaded" and body["runtime"]["loaded"] is False
    assert [row["model"] for row in body["affected_models"]] == ["stabilityai/stable-audio-3-small-sfx"]
    # The shared core answered not_loaded (it does not hold that model), the request core released it.
    assert shared.calls[-1][0] == "unload" and other.calls[-1][0] == "unload"
    assert shared.resident == [{"provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"}] and other.resident == []

    after = client.get("/acore/models/loaded", params={"task": "music"})
    assert [row["model"] for row in after.json()["data"]] == ["ACE-Step/Ace-Step1.5"]

    missing = client.post("/acore/models/unload", json={"task": "music", "provider": "heartmula", "model": "org/nothing"})
    assert missing.status_code == 200
    assert missing.json()["unloaded"] is False and missing.json()["runtime"]["state"] == "not_loaded"


def test_unload_by_the_listing_id_reaches_the_backend_as_its_load_id(monkeypatch) -> None:
    shared = _FakeMusicResidency([{"provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"}])
    client = _client(monkeypatch, shared)

    unload = client.post("/acore/models/unload", json={"task": "music", "runtime_id": "acestep15:ACE-Step/Ace-Step1.5"})
    assert unload.status_code == 200
    assert unload.json()["unloaded"] is True
    assert shared.calls[-1][1]["load_id"] == "acestep15:ACE-Step/Ace-Step1.5"
    assert "runtime_id" not in shared.calls[-1][1]
    assert shared.resident == []


def test_unload_naming_nothing_releases_every_resident_music_model(monkeypatch) -> None:
    shared = _FakeMusicResidency(
        [{"provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"}, {"provider": "heartmula", "model": "org/heart"}]
    )
    other = _FakeMusicResidency([{"provider": "stable-audio-3", "model": "stabilityai/stable-audio-3-small-sfx"}])
    client = _client(monkeypatch, shared, {"fp-1": _core(other)})

    unload = client.post("/acore/models/unload", json={"task": "music"})
    assert unload.status_code == 200
    body = unload.json()
    assert body["ok"] is True and body["unloaded"] is True
    assert sorted(row["model"] for row in body["affected_models"]) == sorted(
        ["ACE-Step/Ace-Step1.5", "org/heart", "stabilityai/stable-audio-3-small-sfx"]
    )
    assert all(row["state"] == "unloaded" and row["loaded"] is False for row in body["affected_models"])
    assert body["runtime"] == body["affected_models"][0]
    assert shared.resident == [] and other.resident == []
    # Each model was released by its own name, as the listing gave it.
    asked = [(call[1].get("provider"), call[1].get("model")) for call in shared.calls if call[0] == "unload"]
    assert asked == [("acestep15", "ACE-Step/Ace-Step1.5"), ("heartmula", "org/heart")]

    again = client.post("/acore/models/unload", json={"task": "music"})
    assert again.status_code == 200
    assert again.json() == {"ok": True, "success": True, "runtime": None, "unloaded": True, "affected_models": []}


def test_a_model_a_generation_runs_on_stays_and_the_answer_says_so(monkeypatch) -> None:
    shared = _FakeMusicResidency(
        [{"provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"}, {"provider": "stable-audio-3", "model": "org/sfx"}],
        in_use="ACE-Step/Ace-Step1.5",
    )
    client = _client(monkeypatch, shared)

    unload = client.post("/acore/models/unload", json={"task": "music"})
    assert unload.status_code == 200
    body = unload.json()
    assert body["ok"] is True and body["unloaded"] is False
    by_model = {row["model"]: row for row in body["affected_models"]}
    assert by_model["org/sfx"]["state"] == "unloaded"
    assert by_model["ACE-Step/Ace-Step1.5"]["state"] == "failed"
    assert by_model["ACE-Step/Ace-Step1.5"]["error"]["code"] == "in_use"
    assert by_model["ACE-Step/Ace-Step1.5"]["loaded"] is True
    assert shared.resident == [{"provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"}]

    named = client.post("/acore/models/unload", json={"task": "music", "provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"})
    assert named.status_code == 200
    assert named.json()["unloaded"] is False and named.json()["runtime"]["error"]["code"] == "in_use"


def test_load_warms_the_shared_core_the_generation_lane_uses(monkeypatch) -> None:
    shared = _FakeMusicResidency([])
    other = _FakeMusicResidency([])
    client = _client(monkeypatch, shared, {"fp-1": _core(other)})

    load = client.post("/acore/models/load", json={"task": "music", "provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"})
    assert load.status_code == 200
    assert load.json()["ok"] is True and load.json()["loaded_new"] is True
    assert load.json()["runtime"]["state"] == "loaded" and load.json()["runtime"]["loaded"] is True
    assert shared.resident == [{"provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"}]
    assert other.calls == []

    again = client.post("/acore/models/load", json={"task": "music", "provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"})
    assert again.status_code == 200 and again.json()["loaded_new"] is False


def test_no_core_built_means_nothing_resident_and_nothing_to_release(monkeypatch) -> None:
    server_app = importlib.import_module("abstractcore.server.app")
    audio_endpoints = importlib.import_module("abstractcore.server.audio_endpoints")
    server_app._GATEWAY_LOADED_RUNTIMES.clear()
    server_app._GATEWAY_RUNTIME_IDS.clear()
    monkeypatch.setattr(audio_endpoints, "_CORE", None)
    monkeypatch.setattr(audio_endpoints, "_REQUEST_CORES", {})
    built: List[str] = []
    monkeypatch.setattr(audio_endpoints, "_get_capability_core", lambda: built.append("built") or _core(_FakeMusicResidency([])))
    client = TestClient(server_app.app)

    listed = client.get("/acore/models/loaded", params={"task": "music"})
    assert listed.status_code == 200 and listed.json()["data"] == []

    unload = client.post("/acore/models/unload", json={"task": "music"})
    assert unload.status_code == 200
    assert unload.json() == {"ok": True, "success": True, "runtime": None, "unloaded": True, "affected_models": []}

    named = client.post("/acore/models/unload", json={"task": "music", "provider": "acestep15", "model": "ACE-Step/Ace-Step1.5"})
    assert named.status_code == 200
    assert named.json()["unloaded"] is False and named.json()["runtime"]["state"] == "not_loaded"
    assert built == []  # listing and unloading built no core
