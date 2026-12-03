"""Scene3D backend selector helpers.

What a selector selects is decided by the backends that are REGISTERED
(`backend_selectors.resolve_backend_selector`); the table below is the aliases
abstract3d accepts. An alias selects its target only when that target is registered.
"""

from __future__ import annotations

from typing import Any, Iterable

from .backend_selectors import resolve_backend_selector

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


def resolve_scene3d_backend_id(selector: Any, *, registered_ids: Iterable[str]) -> str:
    """The registered scene3d backend id `selector` names (full id, short name, or an alias
    of `SCENE3D_BACKEND_ALIASES` whose target is registered), or `BackendSelectorError`."""

    return resolve_backend_selector("scene3d", selector, list(registered_ids), aliases=SCENE3D_BACKEND_ALIASES)


__all__ = [
    "SCENE3D_BACKEND_ALIASES",
    "resolve_scene3d_backend_id",
]
