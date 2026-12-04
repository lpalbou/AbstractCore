"""A capability-default ROW read back as a route carries exactly its stored options.

Review pass 9 (blocker): a grid row (`list_capability_defaults()`) handed to a host as its scoped
routes carried `"configured": true`; `clean_capability_route_default` turned every unknown key into
a route option, the merge wrote it into the request, and a backend that refuses unknown fields
(AbstractMusic) answered 400 to every music request. The keys core's own row builders add are one
statement (`CAPABILITY_ROW_ANNOTATIONS`); this test reads every row state and fails on a key that is
neither a route field nor in that statement.
"""

from __future__ import annotations

import importlib.metadata
from typing import Any, Dict, List

import pytest

from abstractcore.config import capability_defaults as cd
from abstractcore.config.manager import ConfigurationManager

MUSIC = "abstractmusic:stub-strict-music"
STORED = {
    "output.music": {"provider": "stub-strict-music", "model": "org/song", "options": {"duration_s": 12}},
    "input.text": {"provider": "mlx", "model": "mlx-community/some-vl-4bit"},  # derives output.text, covers input.image
    "output.image": {"provider": "mlx-gen", "model": "org/image", "options": {"steps": 4}},  # its task rows inherit it
    "input.voice": {"provider": "faster-whisper", "model": "large-v3"},
}


@pytest.fixture()
def manager(tmp_path, monkeypatch):
    """A store in tmp_path holding a route in every state the grid describes."""
    from abstractcore.config import capability_defaults, recommendations, route_engines

    monkeypatch.setenv("ABSTRACTCORE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))  # weights probes read an empty cache
    m = ConfigurationManager(config_file=str(tmp_path / "abstractcore.json"))
    for key, route in STORED.items():
        kind, modality, task = cd.split_capability_default_route(key)
        m.set_capability_default(kind, modality, task=task, provider=route["provider"], model=route["model"], options=route.get("options"))
    m._model_supports_input = lambda model, modality: True  # the text model covers image input (an instance attribute: no staticmethod, which 3.9 cannot call)
    # Every annotation state, forced: a route this host cannot run, an engine not installed, an
    # unset row whose recommendation cannot run here, the speech-input hint.
    monkeypatch.setattr(capability_defaults, "configured_routes_unavailable",
                        lambda routes, host=None: {"output.image": {"provider": "mlx-gen", "model": "org/image", "reason": "x"}})
    monkeypatch.setattr(route_engines, "routes_engine_missing",
                        lambda routes: {"output.music": {"engine": "stub", "name": "stub", "reason": "y", "install": None}})
    monkeypatch.setattr(capability_defaults, "recommended_unavailable_routes",
                        lambda host=None: {"output.scene3d": {"provider": "trellis2", "model": "v", "reason": "z"}})
    monkeypatch.setattr(recommendations, "voice_input_hint", lambda route, host=None: {"code": "hint", "text": "t"})
    return m


def _expected_options(row: Dict[str, Any], stored: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    source = row.get("covered_by") or row.get("derived_from")
    if source and row.get("configured"):
        return dict((stored.get(source) or {}).get("options") or {})
    key = str(row.get("key"))
    if key in stored:
        return dict(stored[key].get("options") or {})
    return {}  # unset (or inheriting its parent: the parent's row carries the options)


def _rows(manager) -> List[Dict[str, Any]]:
    from abstractcore.config.model_materializer import annotate_route_availability

    grid = manager.list_capability_defaults()
    return grid + annotate_route_availability([dict(r) for r in grid])


def test_every_row_core_builds_carries_only_route_fields_and_declared_annotations(manager):
    allowed = set(cd.CAPABILITY_ROUTE_FIELDS) | set(cd.CAPABILITY_ROW_ANNOTATIONS)
    rows = _rows(manager)
    states = {k for row in rows for k in row}
    for needed in ("configured", "derived_from", "covered_by", "route_unavailable", "engine_missing",
                   "recommendation_unavailable", "route_hint", "inherits_broad", "task_keys", "availability"):
        assert needed in states, f"the fixture does not reach the {needed!r} state"
    for row in rows:
        assert set(row) <= allowed, f"{row['key']}: annotation(s) not in CAPABILITY_ROW_ANNOTATIONS: {sorted(set(row) - allowed)}"


def test_a_row_read_back_as_a_route_has_exactly_its_stored_options(manager):
    for row in _rows(manager):
        assert cd.clean_capability_route_default(row).options == _expected_options(row, STORED), row["key"]


def test_stored_data_keeps_the_top_level_option_convenience():
    """A stored route written with a plugin field at the top level (`voice`) keeps it as an option."""
    route = cd.clean_capability_route_default({"provider": "piper", "model": "en", "voice": "amy", "options": {"speed": 1.1}})
    assert route.options == {"voice": "amy", "speed": 1.1}
    loaded = cd.capability_defaults_from_dict({"routes": {"output.voice": {"provider": "piper", "voice": "amy"}}})
    assert loaded.routes["output.voice"].options == {"voice": "amy"}


# --- end to end: a stored output.music default plus a request -------------------------------------


class _StrictMusic:
    """A music backend that refuses any field it does not use (as AbstractMusic's request checks do)."""

    backend_id = MUSIC
    USES = {"duration_s", "model", "format", "task", "lyrics", "stored_route", "artifact_store", "run_id", "tags", "metadata"}
    received: List[Dict[str, Any]] = []

    def __init__(self, owner: Any = None) -> None:
        pass

    def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        unknown = sorted(set(kwargs) - self.USES)
        if unknown:
            raise ValueError(f"stub-strict-music does not use the request field(s) {unknown}: they would be ignored")
        type(self).received.append(dict(kwargs))
        return {"data": b"RIFF", "mime_type": "audio/wav"}

    t2m = generate


class _EP:
    name, value = "strict", "tests.strict:register"

    def load(self):
        def register(registry):
            registry.register_music_backend(backend_id=MUSIC, factory=_StrictMusic, priority=10)

        return register


class _EPS:
    def select(self, *, group: str):
        return [_EP()] if group == "abstractcore.capabilities_plugins" else []


def test_a_stored_music_default_given_as_grid_rows_reaches_the_backend_with_its_options_only(manager, monkeypatch):
    from abstractcore.config import model_materializer as mm
    from abstractcore.providers.capability_host import create_capability_host

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EPS())
    monkeypatch.setattr(mm, "_CAPABILITY_VIEW", None)
    _StrictMusic.received = []
    # The scoped routes a host hands core: its grid rows, annotations included (the gateway's path).
    scoped = {row["key"]: row for row in _rows(manager)}
    assert scoped["output.music"]["configured"] is True
    host = create_capability_host(_abstractcore_capability_defaults=scoped)
    out = host.generate(text="a calm song", output={"modality": "music"})
    assert out.outputs["music"][0].backend_id == MUSIC
    (kwargs,) = _StrictMusic.received
    assert kwargs.get("duration_s") == 12  # the stored option arrived
    # No row annotation reached it (`task` is the request's own task, a field the backend uses).
    assert not set(kwargs) & (set(cd.CAPABILITY_ROW_ANNOTATIONS) - {"task"}), kwargs
