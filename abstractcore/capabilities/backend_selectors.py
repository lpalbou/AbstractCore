"""Resolve a backend selector against the backends that are actually registered.

One rule for every capability (voice, audio, vision, music, scene3d, camera)
and every place a backend can be named (a registry preference, a per-request
`provider=`, the server's `/v1/audio/music` selectors):

- a registered backend id selects itself (case and `_`/`-` spelling ignored);
- a short name (no `:`) selects the ONE registered backend whose id ends with
  `:<name>` (`minimax-music3` -> `abstractmusic:minimax-music3`); two or more
  such backends is an error that names them;
- a capability-specific alias (scene3d's `trellis2` -> `abstract3d:trellis2-local`)
  selects its target only when that target is registered;
- anything else is an error that lists the registered backend ids.

Nothing here ever answers with a backend other than the one named, and no
static list decides what is accepted: a backend a plugin registers is
selectable by its id and its short name the moment it is registered.

Dependency-light on purpose (no registry import), so the server and the
config materializer can use it with whatever list of registered ids they hold.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional, Sequence


class BackendSelectorError(ValueError):
    """A selector names no registered backend, or more than one.

    `registered` is every registered backend id for the capability (sorted);
    `candidates` is non-empty only for an ambiguous short name.
    """

    def __init__(
        self,
        *,
        capability: str,
        selector: str,
        registered: Sequence[str],
        candidates: Sequence[str] = (),
    ) -> None:
        self.capability = str(capability or "").strip() or "unknown"
        self.selector = str(selector)
        self.registered = sorted(str(b) for b in registered)
        self.candidates = sorted(str(b) for b in candidates)
        if self.candidates:
            message = (
                f"{self.selector!r} matches more than one registered {self.capability} backend "
                f"({', '.join(self.candidates)}); use the full backend id."
            )
        else:
            message = f"{self.selector!r} is not a registered {self.capability} backend."
        super().__init__(f"{message} {registered_backends_sentence(self.capability, self.registered)}")


def registered_backends_sentence(capability: str, registered: Iterable[str]) -> str:
    """`Registered music backends: a, b (short names: x, y).` or the no-backend sentence."""

    ids = sorted(str(b) for b in registered)
    if not ids:
        return f"No {capability} backend is registered."
    names = sorted({bid.rsplit(":", 1)[-1] for bid in ids if ":" in bid})
    short = f" (short names: {', '.join(names)})" if names else ""
    return f"Registered {capability} backends: {', '.join(ids)}{short}."


def normalize_backend_selector(value: Any) -> Optional[str]:
    """`" ABstractMusic:Stable_Audio "` -> `"abstractmusic:stable-audio"`; None when empty or not a string."""

    if isinstance(value, str) and value.strip():
        return value.strip().lower().replace("_", "-")
    return None


def resolve_backend_selector(
    capability: str,
    selector: Any,
    registered_ids: Iterable[str],
    *,
    aliases: Optional[Mapping[str, str]] = None,
) -> str:
    """The registered backend id `selector` names, or `BackendSelectorError`.

    See the module docstring for the rule. `aliases` maps a normalized alias to
    a full backend id; it is consulted only after the exact and short-name
    matches, and its target must itself be registered.
    """

    registered: List[str] = [str(b) for b in registered_ids if isinstance(b, str) and b.strip()]
    raw = selector.strip() if isinstance(selector, str) else ""
    if not raw:
        raise BackendSelectorError(capability=capability, selector=str(selector), registered=registered)
    if raw in registered:
        return raw

    text = normalize_backend_selector(raw) or ""
    exact = [bid for bid in registered if normalize_backend_selector(bid) == text]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise BackendSelectorError(capability=capability, selector=raw, registered=registered, candidates=exact)

    if ":" not in text:
        named = [
            bid for bid in registered if ":" in bid and (normalize_backend_selector(bid) or "").rsplit(":", 1)[-1] == text
        ]
        if len(named) == 1:
            return named[0]
        if len(named) > 1:
            raise BackendSelectorError(capability=capability, selector=raw, registered=registered, candidates=named)

    if aliases:
        target = aliases.get(text)
        if isinstance(target, str) and target in registered:
            return target

    raise BackendSelectorError(capability=capability, selector=raw, registered=registered)


__all__ = [
    "BackendSelectorError",
    "normalize_backend_selector",
    "registered_backends_sentence",
    "resolve_backend_selector",
]
