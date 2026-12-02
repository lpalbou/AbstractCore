"""Scene3D backend selector helpers.

What a selector selects is decided by the backends that are REGISTERED
(`backend_selectors.resolve_backend_selector`); the tables below are the ids
abstract3d registers as of this release and the aliases it accepts. An alias
selects its target only when that target is registered.

These helpers are intentionally dependency-light so they can be reused by:
- local library-mode generation (`llm.generate(..., output={"modality": "scene3d", ...})`)
- direct Python capability calls (`llm.scene3d.generate(...)`)
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from .backend_selectors import normalize_backend_selector, resolve_backend_selector

SCENE3D_BACKEND_IDS = {
    "abstract3d:triposr",
    "abstract3d:step1x-local",
    "abstract3d:hunyuan3d21-local",
    "abstract3d:trellis2-local",
}

SCENE3D_BACKEND_ALIASES = {
    "triposr": "abstract3d:triposr",
    "step1x": "abstract3d:step1x-local",
    "step1x-local": "abstract3d:step1x-local",
    # License-gated backend: selectable by alias, but abstract3d refuses to
    # download or run it without the explicit Tencent license acknowledgment
    # (ABSTRACT3D_HUNYUAN_ACCEPT_LICENSE=1 / scene3d_hunyuan_license_accepted).
    "hunyuan3d21": "abstract3d:hunyuan3d21-local",
    "hunyuan3d": "abstract3d:hunyuan3d21-local",
    "hunyuan3d21-local": "abstract3d:hunyuan3d21-local",
    "trellis2": "abstract3d:trellis2-local",
    "trellis2-local": "abstract3d:trellis2-local",
}


def _selector_text(value: Any) -> Optional[str]:
    return normalize_backend_selector(value)


def resolve_scene3d_backend_id(
    *values: Any,
    registered_ids: Optional[Iterable[str]] = None,
    allow_unknown: bool = False,
) -> Optional[str]:
    """The scene3d backend id the first non-empty selector in `values` names.

    With `registered_ids` (the ids the capability registry holds): the
    registered id it names (full id, short name, or an alias of
    `SCENE3D_BACKEND_ALIASES` whose target is registered), or
    `BackendSelectorError` naming the registered backends.

    Without it this is a SPELLING only (an id or alias of the tables above, or
    the normalized text when `allow_unknown` is set); the registry still
    decides, so an unregistered name fails there instead of selecting another
    backend.
    """

    if registered_ids is not None:
        for value in values:
            if _selector_text(value):
                return resolve_backend_selector("scene3d", value, list(registered_ids), aliases=SCENE3D_BACKEND_ALIASES)
        return None

    # Only the FIRST non-empty selector counts (never skipped for a later one).
    for value in values:
        text = _selector_text(value)
        if not text:
            continue
        if text in SCENE3D_BACKEND_IDS:
            return text
        alias = SCENE3D_BACKEND_ALIASES.get(text)
        if alias:
            return alias
        return text if allow_unknown else None
    return None


__all__ = [
    "SCENE3D_BACKEND_ALIASES",
    "SCENE3D_BACKEND_IDS",
    "resolve_scene3d_backend_id",
]
