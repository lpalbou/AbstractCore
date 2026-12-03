"""Music backend selector helper.

What a music selector selects is decided by the backends that are REGISTERED
(`backend_selectors.resolve_backend_selector`): `minimax-music3` selects
`abstractmusic:minimax-music3` when AbstractMusic registers it, and is an error that
lists the registered backends otherwise. There is no table of known backends.
"""

from __future__ import annotations

from typing import Any, Iterable

from .backend_selectors import BackendSelectorError, resolve_backend_selector


def resolve_music_backend_id(selector: Any, *, registered_ids: Iterable[str]) -> str:
    """The registered music backend id `selector` names, or `BackendSelectorError`."""

    return resolve_backend_selector("music", selector, list(registered_ids))


__all__ = ["BackendSelectorError", "resolve_music_backend_id"]
