"""`CapabilityRegistry.list_operations` lists a capability's operations across EVERY registered
backend: each backend lists only what its own models do (AbstractMusic: MOSS-SoundEffect lists
`text_to_audio`, ACE-Step does not), so a listing that asked the selected backend alone answered
`[]` for a task another registered backend does."""

from __future__ import annotations

import importlib.metadata
from typing import Any, Dict, List

import pytest

from abstractcore.capabilities.errors import CapabilityUnavailableError
from abstractcore.capabilities.registry import CapabilityRegistry
from abstractcore.capabilities.types import CapabilityOperationInfo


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


#: backend id -> (priority, the tasks its models do)
_BACKENDS = {"pkg:song": (20, ("text_to_music", "lyrics_to_music")), "pkg:sfx": (10, ("text_to_audio",))}


def _plugin(asked: List[Any]):
    def register(registry):
        class _Listing:
            def __init__(self, backend_id: str):
                self.backend_id = backend_id

            def list_operations(self, *, task=None):
                asked.append((self.backend_id, task))
                records = []
                for current in _BACKENDS[self.backend_id][1]:
                    if task not in (None, current):
                        continue
                    record: Dict[str, Any] = {"operation_id": current, "task": current}
                    if self.backend_id == "pkg:sfx":
                        record["metadata"] = {"backend_id": self.backend_id}  # as AbstractMusic names it
                    records.append(record)
                return records

            def available_providers(self, *, task=None):
                return [{"provider_id": self.backend_id, "backend_id": self.backend_id}]

            def list_models(self, *, task=None, provider=None):
                return []

            def t2m(self, prompt, **kwargs):
                return b"wav"

        class _Mute:
            """A backend with no listing method: it has no operations to list."""

            backend_id = "pkg:mute"

            def t2m(self, prompt, **kwargs):
                return b"wav"

        for bid, (priority, _tasks) in _BACKENDS.items():
            registry.register_music_backend(backend_id=bid, factory=lambda _owner, b=bid: _Listing(b), priority=priority)
        registry.register_music_backend(backend_id="pkg:mute", factory=lambda _owner: _Mute(), priority=5)

    return _EntryPoint("pkg", register)


@pytest.fixture()
def asked(monkeypatch) -> List[Any]:
    recorded: List[Any] = []
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_plugin(recorded)]))
    return recorded


@pytest.mark.basic
def test_the_listing_is_the_union_over_every_backend_in_priority_order(asked):
    reg = CapabilityRegistry(object())
    ops = reg.list_operations("music")
    assert [(o["backend_id"], o["operation_id"]) for o in ops] == [
        ("pkg:song", "text_to_music"),
        ("pkg:song", "lyrics_to_music"),
        ("pkg:sfx", "text_to_audio"),
    ]
    assert all(o["capability"] == "music" and o["task"] == o["operation_id"] for o in ops)
    # Every backend that lists is asked once, with the task as given (none here).
    assert asked == [("pkg:song", None), ("pkg:sfx", None)]


@pytest.mark.basic
def test_the_task_filter_keeps_the_backends_that_do_it(asked):
    reg = CapabilityRegistry(object())
    # The selected (highest-priority) backend does not do sound effects; the listing still says who does.
    assert [(o["backend_id"], o["operation_id"]) for o in reg.list_operations("music", task="sfx")] == [("pkg:sfx", "text_to_audio")]
    assert asked == [("pkg:song", "text_to_audio"), ("pkg:sfx", "text_to_audio")]  # resolved as a generation resolves it
    assert [o["backend_id"] for o in reg.list_operations("music", task="text_to_music")] == ["pkg:song"]
    with pytest.raises(CapabilityUnavailableError, match="Unsupported music task 'bogus'"):
        reg.list_operations("music", task="bogus")


@pytest.mark.basic
def test_the_music_facade_and_its_catalog_list_the_union(asked):
    reg = CapabilityRegistry(object())
    assert [o["backend_id"] for o in reg.music.list_operations(task="text_to_audio")] == ["pkg:sfx"]
    catalog = reg.music.capability_catalog(task="text_to_audio")
    assert catalog["backend_id"] == "pkg:song"  # the selected backend
    assert [(o["backend_id"], o["operation_id"]) for o in catalog["operations"]] == [("pkg:sfx", "text_to_audio")]


@pytest.mark.basic
def test_a_record_names_the_backend_that_listed_it_unless_it_names_its_own(monkeypatch):
    def register(registry):
        class _Typed:
            backend_id = "pkg:typed"

            def list_operations(self, *, task=None):
                return [
                    CapabilityOperationInfo(operation_id="text_to_music", capability="music", task="text_to_music"),
                    {"operation_id": "text_to_audio", "backend_id": "pkg:claimed"},
                    "lyrics_to_music",
                ]

            def t2m(self, prompt, **kwargs):
                return b"wav"

        registry.register_music_backend(backend_id="pkg:typed", factory=lambda _owner: _Typed(), priority=1)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_EntryPoint("typed", register)]))
    ops = CapabilityRegistry(object()).list_operations("music")
    assert [(o["backend_id"], o["operation_id"]) for o in ops] == [
        ("pkg:typed", "text_to_music"),
        ("pkg:claimed", "text_to_audio"),
        ("pkg:typed", "lyrics_to_music"),
    ]


@pytest.mark.basic
def test_nothing_registered_is_not_installed_not_an_empty_listing(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([]))
    with pytest.raises(CapabilityUnavailableError, match="No backends registered"):
        CapabilityRegistry(object()).list_operations("music")
