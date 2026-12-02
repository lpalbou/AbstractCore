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

A MODEL selects a backend by the same rule, against what the registered
backends DECLARE (`resolve_model_backend`): the one backend that declares the
model runs it; none, or more than one, is an error that names the model and
the candidates.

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

    # Every registered id the selector can name: the ids equal to it after
    # normalization, and (for a name without ':') the ids whose name part equals
    # it. More than one is an ambiguity, never "the first" (a bare registered id
    # `Minimax_Music3` and `abstractmusic:minimax-music3` are both "minimax-music3").
    text = normalize_backend_selector(raw) or ""
    candidates = [bid for bid in registered if normalize_backend_selector(bid) == text]
    if ":" not in text:
        candidates += [
            bid
            for bid in registered
            if ":" in bid
            and (normalize_backend_selector(bid) or "").rsplit(":", 1)[-1] == text
            and bid not in candidates
        ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise BackendSelectorError(capability=capability, selector=raw, registered=registered, candidates=candidates)

    if aliases:
        target = aliases.get(text)
        if isinstance(target, str) and target in registered:
            return target

    raise BackendSelectorError(capability=capability, selector=raw, registered=registered)


class ModelSelectorError(ValueError):
    """A model is declared by no registered backend, or by more than one.

    `declared` maps every backend that declared models to those models;
    `candidates` is non-empty only when several backends declare the model.
    """

    def __init__(
        self,
        *,
        capability: str,
        model: str,
        declared: Mapping[str, Sequence[str]],
        candidates: Sequence[str] = (),
        problems: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.capability = str(capability or "").strip() or "unknown"
        self.model = str(model)
        self.declared = {str(b): sorted(str(m) for m in models) for b, models in sorted(declared.items())}
        self.candidates = sorted(str(b) for b in candidates)
        self.problems = {str(b): str(p) for b, p in sorted((problems or {}).items())}
        if self.candidates:
            message = (
                f"Model {self.model!r} is declared by more than one registered {self.capability} backend "
                f"({', '.join(self.candidates)}); name the backend (provider=..., or the host's preferred "
                f"{self.capability} backend)."
            )
        else:
            message = f"No registered {self.capability} backend declares model {self.model!r}, and no other backend is used in its place."
            listed = "; ".join(f"{b}: {', '.join(m) or '(none)'}" for b, m in self.declared.items())
            message += f" Declared models: {listed}." if listed else f" No registered {self.capability} backend declares any model."
            message += " To run a model no backend declares, name the backend that should load it (provider=...)."
        if self.problems:
            message += " Discovery failed for: " + "; ".join(f"{b} ({p})" for b, p in self.problems.items()) + "."
        super().__init__(message)


def backends_declaring_model(model: Any, declared: Mapping[str, Iterable[str]]) -> List[str]:
    """The backend ids in `declared` ({backend_id: [model ids]}) that declare `model`, sorted.

    Exact id matches; only when there is none, case-insensitive ones (Hugging
    Face repo ids are case-insensitive). Empty for an empty `model`.
    """

    text = model.strip() if isinstance(model, str) else ""
    if not text:
        return []
    table = {str(b): [str(m) for m in (models or ()) if isinstance(m, str)] for b, models in declared.items()}
    exact = sorted(b for b, models in table.items() if text in models)
    if exact:
        return exact
    folded = text.lower()
    return sorted(b for b, models in table.items() if any(m.lower() == folded for m in models))


def resolve_model_backend(
    capability: str,
    model: Any,
    declared: Mapping[str, Iterable[str]],
    *,
    problems: Optional[Mapping[str, str]] = None,
) -> str:
    """The ONE backend id in `declared` ({backend_id: [model ids]}) that declares `model`.

    An exact id match first; only when there is none, a case-insensitive one
    (Hugging Face repo ids are case-insensitive). None or several:
    `ModelSelectorError`, naming the model and the declared models or the
    candidates. `problems` ({backend_id: reason}) names backends whose
    declarations could not be read, so a refusal says so.
    """

    text = model.strip() if isinstance(model, str) else ""
    table = {str(b): [str(m) for m in (models or ()) if isinstance(m, str) and m.strip()] for b, models in declared.items()}
    if text:
        exact = backends_declaring_model(text, table)
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise ModelSelectorError(capability=capability, model=text, declared=table, candidates=exact, problems=problems)
    raise ModelSelectorError(capability=capability, model=str(model), declared=table, problems=problems)


__all__ = [
    "BackendSelectorError",
    "ModelSelectorError",
    "backends_declaring_model",
    "normalize_backend_selector",
    "registered_backends_sentence",
    "resolve_backend_selector",
    "resolve_model_backend",
]
