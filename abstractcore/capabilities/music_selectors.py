"""Music backend selector helpers.

Music exposes one selector space only: the backend name (via `provider`) or the
full registered plugin backend id. What a selector selects is decided by the
backends that are REGISTERED (`backend_selectors.resolve_backend_selector`):
`minimax-music3` selects `abstractmusic:minimax-music3` when AbstractMusic
registers it, and is an error that lists the registered backends otherwise.
Nothing here ever substitutes another backend for the one named.

These helpers are intentionally dependency-light so they can be reused by:
- local library-mode generation (`llm.generate(..., output={"modality": "music", ...})`)
- AbstractCore Server audio routes (`/v1/audio/music`)
- the config materializer (weights probe of a music route)
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from .backend_selectors import (
    BackendSelectorError,
    normalize_backend_selector,
    resolve_backend_selector,
)

# The backends AbstractMusic registers as of this release (abstractmusic >= 0.1.18).
# NOT a whitelist: no caller accepts or refuses a selector because of this
# table (the registry decides). It only words an error ("a backend AbstractMusic
# provides, which this install does not register": upgrade, rather than a typo)
# and serves as an inventory for tests.
MUSIC_BACKEND_IDS = {
    "abstractmusic:acemusic",
    "abstractmusic:elevenlabs-music",
    "abstractmusic:acestep",
    "abstractmusic:stable-audio",
    "abstractmusic:stable-audio-3",
    "abstractmusic:minimax-music3",
    "abstractmusic:diffusers",
}

MUSIC_BACKEND_NAMES = {item.split(":", 1)[-1] for item in MUSIC_BACKEND_IDS}


def _selector_text(value: Any) -> Optional[str]:
    return normalize_backend_selector(value)


def is_known_music_backend(value: Any) -> bool:
    """True when `value` spells a backend AbstractMusic provides (see `MUSIC_BACKEND_IDS`)."""

    text = _selector_text(value)
    return bool(text) and (text in MUSIC_BACKEND_IDS or text in MUSIC_BACKEND_NAMES)


def resolve_music_backend_id(
    *values: Any,
    registered_ids: Optional[Iterable[str]] = None,
    allow_unknown: bool = False,
) -> Optional[str]:
    """The music backend id the first non-empty selector in `values` names.

    With `registered_ids` (the ids the capability registry holds): that id, or
    `BackendSelectorError` naming the registered backends. This is the only
    form that decides anything.

    Without it (a caller with no registry at hand), this is a SPELLING only and
    never a decision: a name of `MUSIC_BACKEND_IDS` is returned as its full id,
    any other selector as its normalized text when `allow_unknown` is set (else
    None). Whatever it returns must still be resolved by the registry
    (`CapabilityRegistry.resolve_backend_id`, or a preference, which the
    registry resolves strictly), so an unregistered name fails there instead of
    selecting another backend.
    """

    if registered_ids is not None:
        for value in values:
            if _selector_text(value):
                return resolve_backend_selector("music", value, list(registered_ids))
        return None

    # Only the FIRST non-empty selector counts: an unknown first selector is
    # never skipped in favour of a later one.
    for value in values:
        text = _selector_text(value)
        if not text:
            continue
        if text in MUSIC_BACKEND_IDS:
            return text
        if text in MUSIC_BACKEND_NAMES:
            return f"abstractmusic:{text}"
        return text if allow_unknown else None
    return None


__all__ = [
    "BackendSelectorError",
    "MUSIC_BACKEND_IDS",
    "MUSIC_BACKEND_NAMES",
    "is_known_music_backend",
    "resolve_music_backend_id",
]
