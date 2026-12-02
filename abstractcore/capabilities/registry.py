from __future__ import annotations

from dataclasses import dataclass
import importlib
import inspect
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, TypeVar

from .backend_selectors import (
    NAMED_BY_HOST,
    NAMED_BY_REQUEST,
    NAMED_BY_STORED_ROUTE,
    BackendSelectorError,
    ModelSelectorError,
    refusal_attributes,
    backends_declaring_model,
    normalize_backend_selector,
    resolve_backend_selector,
    resolve_model_backend,
)
from .errors import CapabilityUnavailableError
from .host import DefaultCapabilityHostContext
from .types import (
    AudioCapability,
    CameraCapability,
    CapabilityHostContext,
    CapabilityModelInfo,
    CapabilityOperationInfo,
    CapabilityProviderInfo,
    MusicCapability,
    Scene3dCapability,
    VisionCapability,
    VoiceCapability,
)


_PLUGIN_ENTRYPOINT_GROUP = "abstractcore.capabilities_plugins"

T = TypeVar("T")


@dataclass(frozen=True)
class CapabilityBackendInfo:
    capability: str
    backend_id: str
    priority: int
    description: Optional[str] = None
    install_hint: Optional[str] = None
    config_hint: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "capability": self.capability,
            "backend_id": self.backend_id,
            "priority": int(self.priority),
        }
        if self.description is not None:
            out["description"] = self.description
        if self.install_hint is not None:
            out["install_hint"] = self.install_hint
        if self.config_hint is not None:
            out["config_hint"] = self.config_hint
        return out


@dataclass(frozen=True)
class _BackendRegistration:
    info: CapabilityBackendInfo
    factory: Callable[[Any], Any]


class _DeclarationOwner:
    """The owner a backend is built with to read what it DECLARES (`declared_models`).

    No host configuration: the answer is the plugin's own catalog, never the
    host's configured checkpoint (AbstractMusic lists a configured
    `music_model_id` under its generic Diffusers backend too, which would make
    every configured model look declared by two backends). Such an instance is
    never cached and never runs anything.
    """

    def __init__(self) -> None:
        self.config: Dict[str, Any] = {}


def _declaration_entry() -> Dict[str, Any]:
    return {
        "models": [],
        "cached_models": None,
        "remote": None,
        "usable": None,
        "status": None,
        "reason": None,
        "error": None,
        "declared_by": None,
    }


def _declaration_records(backend: Any, backend_id: str) -> List[Tuple[str, Dict[str, Any]]]:
    """`[(backend_id, entry)]` from one backend's discovery answer.

    `provider_details()` first: it lists every model a provider knows, cached
    or not (`metadata.models`), with the plugin's own judgement of which are
    usable here (`metadata.cached_models`). `list_models()` (usable models
    only) when a backend has no `provider_details`. A record without a
    `backend_id` is the answering backend's.
    """

    out: List[Tuple[str, Dict[str, Any]]] = []
    method = getattr(backend, "provider_details", None)
    if callable(method):
        for item in _list_from_payload(_call_capability_discovery_method(method)):
            if not isinstance(item, Mapping):
                continue
            meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
            entry = _declaration_entry()
            entry["models"] = _str_list(meta.get("models")) + _str_list(item.get("models"))
            cached = meta.get("cached_models")
            entry["cached_models"] = _str_list(cached) if isinstance(cached, (list, tuple, set)) else None
            entry["remote"] = item.get("remote") if isinstance(item.get("remote"), bool) else None
            entry["usable"] = item.get("usable") if isinstance(item.get("usable"), bool) else None
            entry["status"] = item.get("status") if isinstance(item.get("status"), str) else None
            reason = meta.get("reason") or meta.get("detail")
            entry["reason"] = reason if isinstance(reason, str) and reason.strip() else None
            out.append((str(item.get("backend_id") or backend_id).strip(), entry))
        return out
    method = getattr(backend, "list_models", None) or getattr(backend, "list_provider_models", None)
    if callable(method):
        for item in _list_from_payload(_call_capability_discovery_method(method)):
            if isinstance(item, str):
                item = {"model_id": item}
            if not isinstance(item, Mapping):
                continue
            model_id = str(item.get("model_id") or item.get("model") or item.get("id") or "").strip()
            if not model_id:
                continue
            entry = _declaration_entry()
            entry["models"] = [model_id]
            entry["remote"] = item.get("remote") if isinstance(item.get("remote"), bool) else None
            out.append((str(item.get("backend_id") or backend_id).strip(), entry))
    return out


#: The capability families a preference may name before any plugin is loaded.
CAPABILITY_FAMILIES = ("voice", "audio", "vision", "music", "scene3d", "camera")


def _checked_preferences(value: Any, argument: str) -> Dict[str, str]:
    """`{capability: selector}` from a constructor argument, refused by name when malformed.

    None (or an empty mapping) is "no preferences"; a value of None or "" is "no
    preference for that capability" (as in 2.41.0). A capability key that is not one of
    `CAPABILITY_FAMILIES` (written exactly, e.g. "music", not "Music") and a value that
    is not a string are errors: ignoring them would let the default backend serve a host
    that named another.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise BackendSelectorError(
            capability="unknown", selector=repr(value), named_by=NAMED_BY_HOST, named_by_source=argument,
            message=f"{argument} must be a mapping {{capability: backend}}, got {type(value).__name__}.",
        )
    out: Dict[str, str] = {}
    for key, selector in value.items():
        if key not in CAPABILITY_FAMILIES:
            raise BackendSelectorError(
                capability=str(key), selector=repr(selector), named_by=NAMED_BY_HOST, named_by_source=argument,
                message=f"{argument} names an unknown capability {key!r}; capabilities: {', '.join(CAPABILITY_FAMILIES)}.",
            )
        if selector is None or selector == "":
            continue
        if not isinstance(selector, str) or not selector.strip():
            raise BackendSelectorError(
                capability=key, selector=repr(selector), named_by=NAMED_BY_HOST, named_by_source=f"{argument}[{key!r}]",
                message=f"{argument}[{key!r}] must be a backend id or short name (a non-blank string), got {type(selector).__name__} {selector!r}.",
            )
        out[key] = selector.strip()
    return out


def _refused(
    cause: BaseException,
    *,
    reason: Optional[str] = None,
    install_hint: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> CapabilityUnavailableError:
    """A `CapabilityUnavailableError` that re-raises the selection refusal `cause`: it
    carries the refusal contract (`request_refused`, `named_by`, `named_by_source`, see
    `BackendSelectorError`) and keeps `cause` as `__cause__` (raise it `from cause`)."""
    error = CapabilityUnavailableError(
        capability=getattr(cause, "capability", None) or "unknown",
        reason=reason or str(cause),
        install_hint=install_hint,
        details=details,
    )
    for name, value in refusal_attributes(cause).items():
        setattr(error, name, value)
    return error


def _form_refusal(capability: str, value: Any, message: str, *, named_by: str, named_by_source: Optional[str]) -> CapabilityUnavailableError:
    """A refusal of a selector's FORM (not a string, blank, two in disagreement, an unread
    keyword), raised as `_refused(BackendSelectorError)`; raise it `from err.__cause__`."""
    cause = BackendSelectorError(
        capability=capability, selector=repr(value), message=message, named_by=named_by, named_by_source=named_by_source
    )
    error = _refused(cause, reason=message, details={named_by_source or "selector": repr(value)})
    error.__cause__ = cause
    return error


class CapabilityRegistry:
    """Host/session-scoped capability registry.

    Plugins register capability backends via `register_*_backend(...)`.
    The registry resolves the backend of a call deterministically
    (`select_backend_id`):
    - a backend named by the call, then a stated preference (config), selects
      the registered backend it names (full id, or a short name such as
      `minimax-music3`; see `backend_selectors`); one that names no registered
      backend is an error (`CapabilityUnavailableError`), never another backend;
    - with no backend named, a model named by the call, then a preferred model
      (config, e.g. `music_model_id`), selects the ONE registered backend that
      declares it (`declared_models`); none or several is an error;
    - with neither, the highest priority wins (tie-breaker: backend_id).
    """

    def __init__(
        self,
        owner: Any,
        *,
        preferred_backends: Optional[Dict[str, str]] = None,
        preferred_backend_sources: Optional[Dict[str, str]] = None,
        preferred_models: Optional[Dict[str, str]] = None,
        preferred_model_sources: Optional[Dict[str, str]] = None,
    ) -> None:
        self._owner = owner
        self._preferred_backends: Dict[str, str] = _checked_preferences(preferred_backends, "preferred_backends")
        # capability -> where its preference came from ("music_backend", "the AbstractCore config ..."),
        # named in the error when the preference selects no registered backend.
        self._preference_sources: Dict[str, str] = {}
        if isinstance(preferred_backend_sources, dict):
            self._preference_sources = {
                str(k): str(v) for k, v in preferred_backend_sources.items() if str(k) and str(v)
            }
        # capability -> model id that selects its backend when no backend is stated.
        self._preferred_models: Dict[str, str] = _checked_preferences(preferred_models, "preferred_models")
        self._preferred_model_sources: Dict[str, str] = {}
        if isinstance(preferred_model_sources, dict):
            self._preferred_model_sources = {
                str(k): str(v) for k, v in preferred_model_sources.items() if str(k) and str(v)
            }
        # capability -> declared_models() answer (declarations do not change during a process).
        self._declarations: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # capability -> backend_id -> {"models": [...], "remote": bool|None}: what a plugin
        # declared at registration (`declare_models`); such a backend is never built to ask.
        self._static_declarations: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # (capability, backend_id) -> the entry point that registered it (None: registered directly).
        self._registered_by: Dict[Tuple[str, str], Optional[str]] = {}
        self._registering_plugin: Optional[str] = None
        self._declarations_lock = threading.Lock()

        self._plugins_loaded = False
        # Serializes the one-time entry-point load (adversary P1-1, seat:
        # camera): without it, a reader racing the first load returned []
        # for an INSTALLED capability — a silent normal-looking answer that
        # poisoned per-run tool maps for their lifetime. RLock + the
        # in-progress flag let a plugin's register() call back into registry
        # accessors on the SAME thread (reentrancy returns the partial
        # view); other THREADS block until the load completes.
        self._plugins_load_lock = threading.RLock()
        self._plugins_load_in_progress = False
        self._plugin_errors: List[Dict[str, Any]] = []
        self._plugins_seen: List[Dict[str, Any]] = []

        # capability -> backend_id -> registration
        self._registrations: Dict[str, Dict[str, _BackendRegistration]] = {}
        # (capability, backend_id) -> backend instance
        self._instances: Dict[Tuple[str, str], Any] = {}
        # capability -> [ToolDefinition]: tools a plugin contributes for its
        # capability (0817-adjacent layering fix, laurent dm#16 / commons
        # c4210). ONLY abstractcore imports capability plugins; upper packages
        # (runtime/gateway) consume the plugin's tools THROUGH this surface
        # instead of importing e.g. abstractcamera directly.
        self._capability_tools: Dict[str, List[Any]] = {}
        # capability -> {"auto_approve": [...], "require_approval": [...]}:
        # the approval partition a plugin derives from its own classification
        # (plugin = authority, core = carrier; hosts fail closed on absence).
        self._capability_tool_policies: Dict[str, Dict[str, List[str]]] = {}
        # capability -> {tool_name -> {fact_name: bool}} (tool-tiers build):
        # plugins declare RISK FACTS; risk is derived, never hand-assigned.
        self._capability_tool_facts: Dict[str, Dict[str, Dict[str, bool]]] = {}
        # capability -> {"default_disabled": [tool names]} (default-off wave,
        # runtime ruling c4886 / gateway c4892): a plugin declares which of its
        # tools are the PRIVACY/DEFAULT-OFF class (e.g. environment-capturing
        # capture verbs). A host SEEDS those disabled; the operator's console
        # edit supersedes forever after (dm#194 — seed-only-when-unset, the
        # host owns that precedence). Derive-over-hardcode: default-off follows
        # the plugin's declaration, never a maintainer-remembered name list.
        self._capability_tool_defaults: Dict[str, Dict[str, List[str]]] = {}

        self.voice = _VoiceFacade(self)
        self.audio = _AudioFacade(self)
        self.vision = _VisionFacade(self)
        self.music = _MusicFacade(self)
        self.scene3d = _Scene3dFacade(self)
        self.camera = _CameraFacade(self)
        self._host_context: Optional[CapabilityHostContext] = None

    @property
    def host_context(self) -> CapabilityHostContext:
        if self._host_context is None:
            self._host_context = DefaultCapabilityHostContext(self._owner)
        return self._host_context

    def set_preferred_backend(self, capability: str, backend_id: str, *, source: Optional[str] = None) -> None:
        """Select `backend_id` (a registered id or short name) for `capability`.

        Resolved when the capability is next used: a preference that names no
        registered backend raises there (`_select_backend_id`), it never falls
        back to another backend. `source` names where the preference came from
        in that error.
        """
        cap = capability.strip() if isinstance(capability, str) else ""
        if cap not in CAPABILITY_FAMILIES and cap not in self._registrations:
            raise BackendSelectorError(
                capability=str(capability), selector=repr(backend_id), named_by=NAMED_BY_HOST,
                named_by_source=source or "set_preferred_backend",
                message=(
                    f"set_preferred_backend names an unknown capability {capability!r}; capabilities: "
                    f"{', '.join(sorted(set(CAPABILITY_FAMILIES) | set(self._registrations)))}."
                ),
            )
        if backend_id is None or backend_id == "":
            # No preference: the capability goes back to the highest-priority backend.
            self._preferred_backends.pop(cap, None)
            self._preference_sources.pop(cap, None)
            return
        if not isinstance(backend_id, str) or not backend_id.strip():
            raise BackendSelectorError(
                capability=cap, selector=repr(backend_id), named_by=NAMED_BY_HOST,
                named_by_source=source or "set_preferred_backend",
                message=(
                    f"set_preferred_backend({cap!r}, ...) needs a backend id or short name (a non-blank string), got "
                    f"{type(backend_id).__name__} {backend_id!r}."
                ),
            )
        self._ensure_plugins_loaded()
        bid = backend_id.strip()
        bid = self._quiet_resolve(cap, bid) or bid  # kept as the registered id it selects
        self._preferred_backends[cap] = bid
        if isinstance(source, str) and source.strip():
            self._preference_sources[cap] = source.strip()
        else:
            self._preference_sources.pop(cap, None)

    def set_preferred_model(self, capability: str, model_id: str, *, source: Optional[str] = None) -> None:
        """Select `capability`'s backend by `model_id` when no backend is stated.

        Resolved when the capability is next used: the ONE registered backend
        that declares the model, else an error naming the model (and `source`).
        A stated backend preference wins over it.
        """
        cap = str(capability or "").strip()
        mid = str(model_id or "").strip()
        if not cap or not mid:
            return
        self._preferred_models[cap] = mid
        if isinstance(source, str) and source.strip():
            self._preferred_model_sources[cap] = source.strip()
        else:
            self._preferred_model_sources.pop(cap, None)

    def _ensure_plugins_loaded(self) -> None:
        # Fast path without the lock (bool read; after the first load every
        # accessor call lands here). `_plugins_loaded` means the load
        # COMPLETED — it is set only after contributions landed, so a
        # thread that reads True never sees a partial registry. A thread
        # that reads False blocks on the lock until the loading thread
        # finishes (adversary P1-1: the old early-set flag let a racing
        # reader take the fast path mid-load and answer [] for an
        # installed capability).
        if self._plugins_loaded:
            return
        with self._plugins_load_lock:
            if self._plugins_loaded or self._plugins_load_in_progress:
                # loaded: another thread finished while we waited on the
                # lock. in_progress: same-THREAD reentrancy — a plugin's
                # register() calling back into an accessor (RLock re-entry)
                # gets the partial view instead of recursing into a second
                # load.
                return
            self._plugins_load_in_progress = True
            try:
                self._load_plugins()
                self._canonicalize_preferences()
            finally:
                # Error paths mark loaded too — a failed load is recorded
                # in _plugin_errors and never retried (unchanged semantics
                # from the early-set design).
                self._plugins_load_in_progress = False
                self._plugins_loaded = True

    def _canonicalize_preferences(self) -> None:
        """Each stated preference that selects a registered backend is kept as that id
        (`minimax-music3` -> `abstractmusic:minimax-music3`): what a plugin reads back
        is what AbstractCore resolved (AbstractMusic <= 0.2.1 refuses a call routed away
        from a preference it cannot resolve itself, saying AbstractCore "fell back").
        One that selects nothing is kept as written: acting calls refuse it by name."""
        for cap, selector in list(self._preferred_backends.items()):
            resolved = self._quiet_resolve(cap, selector)
            if resolved:
                self._preferred_backends[cap] = resolved

    def _load_plugins(self) -> None:

        try:
            from importlib.metadata import entry_points
        except Exception:  # pragma: no cover
            entry_points = None  # type: ignore[assignment]

        if entry_points is None:
            self._plugin_errors.append(
                {
                    "group": _PLUGIN_ENTRYPOINT_GROUP,
                    "error": "importlib.metadata.entry_points is not available",
                }
            )
            return

        eps: List[Any] = []
        try:
            raw = entry_points()
            if hasattr(raw, "select"):
                eps = list(raw.select(group=_PLUGIN_ENTRYPOINT_GROUP))  # type: ignore[attr-defined]
            else:  # Python 3.8/3.9 compat
                eps = list(getattr(raw, "get", lambda _k, _d=None: _d)(_PLUGIN_ENTRYPOINT_GROUP, []) or [])
        except Exception as e:
            self._plugin_errors.append({"group": _PLUGIN_ENTRYPOINT_GROUP, "error": str(e)})
            return

        for ep in eps:
            name = getattr(ep, "name", None)
            value = getattr(ep, "value", None)
            self._plugins_seen.append({"name": name, "value": value})
            try:
                obj = ep.load()
            except Exception as e:
                self._plugin_errors.append({"name": name, "value": value, "error": str(e)})
                continue

            self._registering_plugin = str(value or name or "")
            try:
                if callable(obj):
                    obj(self)
                else:
                    register = getattr(obj, "register", None)
                    if callable(register):
                        register(self)
                    else:
                        raise TypeError("Plugin entry point must be callable or expose .register(registry)")
            except Exception as e:
                self._plugin_errors.append({"name": name, "value": value, "error": str(e)})
            finally:
                self._registering_plugin = None

    def register_backend(
        self,
        *,
        capability: str,
        backend_id: str,
        factory: Callable[[Any], Any],
        priority: int = 0,
        description: Optional[str] = None,
        install_hint: Optional[str] = None,
        config_hint: Optional[str] = None,
    ) -> None:
        cap = str(capability or "").strip()
        bid = str(backend_id or "").strip()
        if not cap:
            raise ValueError("capability must be a non-empty string")
        if not bid:
            raise ValueError("backend_id must be a non-empty string")
        if not callable(factory):
            raise ValueError("factory must be callable")

        info = CapabilityBackendInfo(
            capability=cap,
            backend_id=bid,
            priority=int(priority or 0),
            description=str(description).strip() if isinstance(description, str) and description.strip() else None,
            install_hint=str(install_hint).strip() if isinstance(install_hint, str) and install_hint.strip() else None,
            config_hint=str(config_hint).strip() if isinstance(config_hint, str) and config_hint.strip() else None,
        )
        self._registrations.setdefault(cap, {})[bid] = _BackendRegistration(info=info, factory=factory)
        self._registered_by[(cap, bid)] = self._registering_plugin

    def declare_models(self, capability: str, backend_id: str, models: Any, *, remote: Optional[bool] = None) -> None:
        """Declare, at registration, the models a registered backend runs (a plugin calls
        it from `register(registry)` right after `register_*_backend`).

        `models` is an iterable of model ids (weights not downloaded yet included: such a
        model still selects its backend, which then reports the missing weights); `remote`
        says whether the backend is a remote service. A backend declared here is never
        built or asked to answer `declared_models`, so routing a request by its model
        builds only the selected backend and makes no network attempt. A backend that
        runs any checkpoint it is given declares nothing (a model alone never selects it).
        Declaring for a backend that is not registered raises.
        """
        cap = str(capability or "").strip()
        bid = str(backend_id or "").strip()
        if bid not in (self._registrations.get(cap) or {}):
            raise ValueError(f"declare_models: {cap!r} backend {bid!r} is not registered; register it first.")
        if isinstance(models, (str, bytes)) or not hasattr(models, "__iter__"):
            raise ValueError(f"declare_models({cap!r}, {bid!r}): models must be an iterable of model ids, got {models!r}.")
        ids = []
        for model in models:
            if not isinstance(model, str) or not model.strip():
                raise ValueError(f"declare_models({cap!r}, {bid!r}): every model id must be a non-blank string, got {model!r}.")
            ids.append(model.strip())
        if remote is not None and not isinstance(remote, bool):
            raise ValueError(f"declare_models({cap!r}, {bid!r}): remote must be True, False or None, got {remote!r}.")
        self._static_declarations.setdefault(cap, {})[bid] = {"models": list(dict.fromkeys(ids)), "remote": remote}
        with self._declarations_lock:
            self._declarations.pop(cap, None)

    def register_capability_tools(self, capability: str, tools: Any) -> None:
        """Let a capability plugin contribute its agent TOOLS through core.

        General by design (laurent dm#16 / commons c4210): ANY capability
        plugin (camera today, a future audio-tool plugin) surfaces its
        `@tool` functions the same way, and core never hardcodes a capability
        name. ONLY abstractcore imports capability plugins, so this is how
        runtime/gateway consume a plugin's tools WITHOUT importing the plugin
        package directly (the layering rule: upper packages reach camera
        THROUGH core, never past it).

        Honors the explicit-tools rule (c3168): core STORES and SURFACES the
        tools; the host still chooses whether to compose them — this is not a
        global auto-registration. Idempotent per capability: a re-register
        replaces (a plugin re-run must not duplicate its tool list). `tools`
        is any iterable of ToolDefinition-like objects; `None` or an empty
        iterable CLEARS the capability's tools; a non-iterable (including a
        bare string) is refused loudly.

        Trust note (adversary P2): the `capability` label is not bound to the
        contributing plugin — any installed plugin can register under any
        label, consistent with the backend trust model (installing a plugin
        is the trust decision). Tools remain the ruled security surface:
        hosts stay fail-closed on approval policy absence.
        """
        cap = str(capability or "").strip()
        if not cap:
            raise ValueError("capability must be a non-empty string")
        if isinstance(tools, (str, bytes)):
            # A str IS iterable — list("abc") would silently store 3 bogus
            # entries (adversary P2).
            raise ValueError("tools must be an iterable of tool definitions, not a string")
        try:
            tool_list = list(tools) if tools is not None else []
        except TypeError:
            raise ValueError("tools must be an iterable of tool definitions")
        # De-dupe: the SAME object exported twice is a harmless re-export;
        # two DIFFERENT definitions claiming one name is a bug the plugin
        # must see, not a coin-flip (mirrors tools/inventory.py discipline).
        # Nameless entries are refused — no consumer can address them.
        by_name: Dict[str, Any] = {}
        ordered: List[Any] = []
        for t in tool_list:
            name = str(getattr(t, "name", "") or "").strip()
            if not name:
                raise ValueError("every capability tool must carry a non-empty .name")
            if name in by_name:
                if by_name[name] is t:
                    continue  # same-object re-export, keep the one entry
                raise ValueError(
                    f"two different tool definitions claim the name {name!r} in one "
                    f"capability contribution — refuse rather than silently keep the last"
                )
            ordered.append(t)
            by_name[name] = t
        self._capability_tools[cap] = ordered

    @staticmethod
    def _isolated_tool_copy(tool: Any) -> Any:
        """Per-read isolation for a shared ToolDefinition-like object.

        Consumers legitimately mutate what they receive (runtime's
        `_normalize_tool_spec` rewrites `parameters` in place; `to_dict()`
        aliases the live dict) — handing every consumer the registry-stored
        object lets one consumer's rewrite poison all the others AND the
        store (adversary P1). Shallow-copy the object, deep-copy its mutable
        containers; the bound `.function` is intentionally shared (behavior,
        not data). Degrades to the shared object if the copy fails (a
        read must never raise on an exotic tool type).
        """
        import copy as _copy

        try:
            clone = _copy.copy(tool)
            for attr in ("parameters", "tags", "examples"):
                value = getattr(clone, attr, None)
                if isinstance(value, (dict, list)):
                    setattr(clone, attr, _copy.deepcopy(value))
            return clone
        except Exception:
            return tool

    def capability_tools(self, capability: Optional[str] = None) -> Any:
        """Return the tools a capability plugin contributed through core.

        `capability_tools("camera")` → that capability's tool list, each
        entry an ISOLATED copy (fresh `parameters`/`tags`/`examples`; the
        callable is shared) so a consumer's in-place schema rewrite cannot
        poison the registry or sibling consumers. An unknown or unregistered
        capability returns `[]` (never raises — absence is a normal state a
        host handles). `capability_tools()` with no argument returns a
        `{capability: [tools]}` snapshot for discovery, same isolation.

        Note: a `@tool`-decorated function also carries the module-level
        definition at `.function._tool_definition` — that backref still
        aliases the ORIGINAL; consumers must not mutate through it.

        Plugin-load ordering: contributions arrive when entry-point plugins
        register, so the read side must ensure plugins ran — otherwise a
        fresh registry answers [] for a capability that IS installed (the
        silent-vanish window; seat: camera, draft for core's owner review).
        """
        self._ensure_plugins_loaded()
        if capability is None:
            return {
                cap: [self._isolated_tool_copy(t) for t in tools]
                for cap, tools in self._capability_tools.items()
            }
        cap = str(capability or "").strip()
        return [self._isolated_tool_copy(t) for t in self._capability_tools.get(cap, [])]

    def register_capability_tool_policy(self, capability: str, policy: Any) -> None:
        """Let a capability plugin contribute its tools' APPROVAL partition.

        Derive-never-copy (seat: camera, draft for core's owner review;
        runtime's fold consumes this so it never imports the plugin package):
        the PLUGIN is the authority — it computes the partition from its own
        classification facts and registers the RESULT here; core stores and
        serves, never derives. Shape: {"auto_approve": [tool names],
        "require_approval": [tool names]}. Idempotent per capability
        (re-register replaces). Hosts stay fail-closed on absence: no policy
        registered means the host treats every tool as approval-required.
        """
        cap = str(capability or "").strip()
        if not cap:
            raise ValueError("capability must be a non-empty string")
        if not isinstance(policy, dict):
            raise ValueError(
                "policy must be a dict with 'auto_approve'/'require_approval' tool-name lists"
            )
        normalized: Dict[str, List[str]] = {}
        for key in ("auto_approve", "require_approval"):
            names = policy.get(key) or []
            if isinstance(names, (str, bytes)):
                raise ValueError(f"policy[{key!r}] must be an iterable of tool names, not a string")
            try:
                normalized[key] = [str(n).strip() for n in names if str(n or "").strip()]
            except TypeError:
                raise ValueError(f"policy[{key!r}] must be an iterable of tool names")
        self._capability_tool_policies[cap] = normalized

    def register_capability_tool_defaults(self, capability: str, defaults: Any) -> None:
        """Let a capability plugin declare its tools' ENABLEMENT DEFAULTS.

        Default-off wave (runtime ruling c4886, gateway c4892): a capability
        declares which of its tools are the PRIVACY / DEFAULT-OFF class —
        environment-capturing capture verbs (camera today; mic/screen later).
        A host (gateway) SEEDS those tools disabled so an agent that did not
        explicitly ask for them never gets them silently.

        Same SHAPE as the approval partition (register_capability_tool_policy)
        so a plugin declares one alongside the other: {"default_disabled":
        [tool names]}. Idempotent per capability (re-register replaces); None
        or an empty dict CLEARS the capability's defaults.

        SEED-ONLY semantics (dm#194, runtime's precision): this declaration
        SEEDS the host's default when the setting is UNSET — an operator's
        explicit console enable supersedes it forever after (a declaration
        must never re-disable a toolset the operator turned on). That
        precedence is the HOST's to enforce; core only carries the seed.

        Derive-over-hardcode (the reason this hook exists instead of a
        hardcoded 'camera' string in the settings registry): default-off
        follows the plugin's own declaration, so the next environment-
        capturing plugin is default-off by DECLARING its class, never by a
        maintainer remembering to add its name (the forgotten-name failure is
        silent availability — the exact class this wave closes).
        """
        cap = str(capability or "").strip()
        if not cap:
            raise ValueError("capability must be a non-empty string")
        if defaults is None:
            self._capability_tool_defaults.pop(cap, None)
            return
        if not isinstance(defaults, dict):
            raise ValueError("defaults must be a dict with a 'default_disabled' tool-name list")
        raw = defaults.get("default_disabled") or []
        if isinstance(raw, (str, bytes)):
            raise ValueError("defaults['default_disabled'] must be an iterable of tool names, not a string")
        try:
            names = [str(n).strip() for n in raw if str(n or "").strip()]
        except TypeError:
            raise ValueError("defaults['default_disabled'] must be an iterable of tool names")
        if not names:
            # An empty/absent list CLEARS (nothing default-off) — a legitimate
            # state, distinct from register_capability_tool_facts' empty-dict
            # refusal (there an empty dict would silently under-derive a tier;
            # here an empty default_disabled is honestly "no tool is off").
            self._capability_tool_defaults.pop(cap, None)
            return
        # De-dupe, preserve order.
        seen: List[str] = []
        for n in names:
            if n not in seen:
                seen.append(n)
        self._capability_tool_defaults[cap] = {"default_disabled": seen}

    def capability_tool_defaults(self, capability: str) -> Dict[str, List[str]]:
        """The enablement defaults a plugin declared for `capability`.

        Returns a COPY; `{}` when the capability declared none (a normal
        state — no tool is default-off). Hosts SEED disabled from
        `["default_disabled"]` when their setting is unset (dm#194 precedence:
        operator edits win thereafter).
        """
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        stored = self._capability_tool_defaults.get(cap)
        if not stored:
            return {}
        return {key: list(names) for key, names in stored.items()}

    def register_capability_tool_facts(self, capability: str, facts_by_tool: Any) -> None:
        """Let a capability plugin declare its tools' RISK FACTS through core.

        Tool-tiers build (2026-07-23): risk is DERIVED from facts through the
        one versioned mapping (tools/risk_facts.py) — plugins declare facts,
        never tiers. The fact vocabulary is CLOSED and validated HERE, at the
        desk (danger-when-true polarity, declaration-before-engraving): an
        unknown spelling refuses the registration loudly, so a typo can never
        silently under-derive a tool's tier. Shape: {tool_name: {fact: bool}}.
        Idempotent per capability (re-register replaces).
        """
        cap = str(capability or "").strip()
        if not cap:
            raise ValueError("capability must be a non-empty string")
        if not isinstance(facts_by_tool, dict):
            raise ValueError("facts_by_tool must be a dict of {tool_name: {fact_name: bool}}")
        from ..tools.risk_facts import validate_fact_names

        normalized: Dict[str, Dict[str, bool]] = {}
        for tool_name, facts in facts_by_tool.items():
            name = str(tool_name or "").strip()
            if not name:
                raise ValueError("every fact entry must carry a non-empty tool name")
            if not isinstance(facts, dict):
                raise ValueError(f"facts for tool {name!r} must be a dict of {{fact_name: bool}}")
            if not facts:
                # Belt for the derive_risk empty-dict fail-closed (adversary
                # P0): an empty declaration is indistinguishable from a
                # forgotten one — refuse it at the desk so a plugin whose
                # facts dict came out empty gets a loud error, not a tool
                # silently rendered observe/safe.
                raise ValueError(
                    f"tool {name!r} declared NO facts — an empty declaration is "
                    f"indistinguishable from a forgotten one. Declare at least one "
                    f"fact (all-False is a non-empty dict of explicit Falses), or omit "
                    f"the tool entirely (omitted → undeclared → unvetted/top-band)."
                )
            validate_fact_names(facts)
            normalized[name] = {k: bool(v) for k, v in facts.items()}
        self._capability_tool_facts[cap] = normalized

    def capability_tool_facts(self, capability: str) -> Dict[str, Dict[str, bool]]:
        """The risk facts a plugin declared for `capability`'s tools.

        Returns a COPY; `{}` when none were registered — consumers deriving
        risk treat a factless tool as UNDECLARED (gates at the top band,
        presents `unvetted`; risk_facts.derive_risk(None)).
        """
        self._ensure_plugins_loaded()
        stored = self._capability_tool_facts.get(str(capability or "").strip())
        if not stored:
            return {}
        return {name: dict(facts) for name, facts in stored.items()}

    def capability_tool_policy(self, capability: str) -> Dict[str, List[str]]:
        """The approval partition a plugin registered for `capability`.

        Returns a COPY; `{}` when the capability registered no policy (a
        normal state — hosts fail closed and require approval for everything).
        """
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        stored = self._capability_tool_policies.get(cap)
        if not stored:
            return {}
        return {key: list(names) for key, names in stored.items()}

    def register_voice_backend(
        self,
        *,
        backend_id: str,
        factory: Callable[[Any], VoiceCapability],
        priority: int = 0,
        description: Optional[str] = None,
        install_hint: Optional[str] = None,
        config_hint: Optional[str] = None,
    ) -> None:
        self.register_backend(
            capability="voice",
            backend_id=backend_id,
            factory=factory,
            priority=priority,
            description=description,
            install_hint=install_hint,
            config_hint=config_hint,
        )

    def register_audio_backend(
        self,
        *,
        backend_id: str,
        factory: Callable[[Any], AudioCapability],
        priority: int = 0,
        description: Optional[str] = None,
        install_hint: Optional[str] = None,
        config_hint: Optional[str] = None,
    ) -> None:
        self.register_backend(
            capability="audio",
            backend_id=backend_id,
            factory=factory,
            priority=priority,
            description=description,
            install_hint=install_hint,
            config_hint=config_hint,
        )

    def register_vision_backend(
        self,
        *,
        backend_id: str,
        factory: Callable[[Any], VisionCapability],
        priority: int = 0,
        description: Optional[str] = None,
        install_hint: Optional[str] = None,
        config_hint: Optional[str] = None,
    ) -> None:
        self.register_backend(
            capability="vision",
            backend_id=backend_id,
            factory=factory,
            priority=priority,
            description=description,
            install_hint=install_hint,
            config_hint=config_hint,
        )

    def register_music_backend(
        self,
        *,
        backend_id: str,
        factory: Callable[[Any], MusicCapability],
        priority: int = 0,
        description: Optional[str] = None,
        install_hint: Optional[str] = None,
        config_hint: Optional[str] = None,
    ) -> None:
        self.register_backend(
            capability="music",
            backend_id=backend_id,
            factory=factory,
            priority=priority,
            description=description,
            install_hint=install_hint,
            config_hint=config_hint,
        )

    def register_scene3d_backend(
        self,
        *,
        backend_id: str,
        factory: Callable[[Any], Scene3dCapability],
        priority: int = 0,
        description: Optional[str] = None,
        install_hint: Optional[str] = None,
        config_hint: Optional[str] = None,
    ) -> None:
        self.register_backend(
            capability="scene3d",
            backend_id=backend_id,
            factory=factory,
            priority=priority,
            description=description,
            install_hint=install_hint,
            config_hint=config_hint,
        )

    # --- camera (drafted by seat: camera; owner review: core — commons c3168) ---
    def register_camera_backend(
        self,
        *,
        backend_id: str,
        factory: Callable[[Any], CameraCapability],
        priority: int = 0,
        description: Optional[str] = None,
        install_hint: Optional[str] = None,
        config_hint: Optional[str] = None,
    ) -> None:
        self.register_backend(
            capability="camera",
            backend_id=backend_id,
            factory=factory,
            priority=priority,
            description=description,
            install_hint=install_hint,
            config_hint=config_hint,
        )

    def _default_install_hint(self, capability: str) -> Optional[str]:
        cap = str(capability or "").strip().lower()
        # The voice / vision / music / 3D plugins are part of the light install: a missing
        # plugin means an old or broken install (music and 3D need Python 3.10+).
        if cap in {"voice", "audio", "vision", "music", "scene3d", "3d"}:
            return "pip install -U abstractcore"
        if cap == "camera":
            # camera (seat: camera): no install setting ships the camera plugin, and a
            # bare-package install is never advised (operator ruling 2026-09-29).
            return (
                "Camera is not available with AbstractCore's install settings (light, apple, gpu): "
                "the camera plugin (abstractcamera) is not part of them"
            )
        return None

    @staticmethod
    def _selector_aliases(capability: str) -> Optional[Mapping[str, str]]:
        """Capability-specific aliases a selector may use (target must be registered)."""
        if str(capability or "").strip() == "scene3d":
            from .scene3d_selectors import SCENE3D_BACKEND_ALIASES

            return SCENE3D_BACKEND_ALIASES
        return None

    def _selector_install_hint(self, capability: str, selector: Any) -> Optional[str]:
        """The install hint for a selector that selects nothing: only when nothing is
        registered for the capability, or the selector names a backend the
        capability's plugin provides in its current release (an old or broken
        install). A typo gets no install advice."""
        cap = str(capability or "").strip()
        if not (self._registrations.get(cap) or {}):
            return self._default_install_hint(cap)
        text = normalize_backend_selector(selector) or ""
        known = False
        if cap == "music":
            from .music_selectors import is_known_music_backend

            known = is_known_music_backend(text)
        elif cap == "scene3d":
            from .scene3d_selectors import SCENE3D_BACKEND_ALIASES, SCENE3D_BACKEND_IDS

            known = text in SCENE3D_BACKEND_IDS or text in SCENE3D_BACKEND_ALIASES
        return self._default_install_hint(cap) if known else None

    def resolve_backend_id(
        self,
        capability: str,
        selector: Any,
        *,
        named_by: str = NAMED_BY_REQUEST,
        named_by_source: Optional[str] = None,
    ) -> str:
        """The registered backend id `selector` names for `capability`.

        A full registered id, a short name (`minimax-music3` for
        `abstractmusic:minimax-music3`) when exactly one registered id ends with
        it, or a capability alias whose target is registered. Anything else
        raises `CapabilityUnavailableError` listing the registered backends:
        a selector is never replaced by another backend.
        """
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        regs = self._registrations.get(cap) or {}
        if not regs:
            # Not the caller's request being wrong: nothing is installed for the capability.
            raise CapabilityUnavailableError(
                capability=cap or "unknown",
                reason=f"No backends registered (asked for {str(selector)!r}).",
                install_hint=self._default_install_hint(cap),
                details={"provider": str(selector)},
            )
        try:
            return resolve_backend_selector(
                cap, selector, list(regs.keys()), aliases=self._selector_aliases(cap),
                named_by=named_by, named_by_source=named_by_source,
            )
        except BackendSelectorError as e:
            raise _refused(
                e,
                reason=f"Unknown {cap} backend selector: {str(selector)!r}. {e}",
                install_hint=self._selector_install_hint(cap, selector),
                details={
                    "provider": str(selector),
                    "registered_backends": list(e.registered),
                    "candidates": list(e.candidates),
                },
            ) from e

    def declared_models(
        self, capability: str, *, refresh: bool = False, with_discovery: bool = False
    ) -> Dict[str, Dict[str, Any]]:
        """What each registered backend of `capability` declares it runs.

        `{backend_id: {"models": [...], "cached_models": [...] | None,
        "remote": bool | None, "usable": bool | None, "status": str | None,
        "reason": str | None, "error": str | None, "declared_by": backend_id}}`,
        one entry per registered backend (`declared_by`: the backend whose
        discovery answer carried it). `models` covers models whose weights are NOT on this machine
        (an uncached model still reaches its own backend, which then says its
        weights are missing); `cached_models` is the plugin's own judgement of
        which are usable here (None when it gives none); `error` is set when the
        backend's declarations could not be read.

        Read from the plugin's discovery records (`provider_details`, else
        `list_models`) of backends built with a configuration-free owner
        (`_DeclarationOwner`): a backend whose id already appeared in an earlier
        answer is not asked again (AbstractMusic answers for all its backends
        at once). No backend is cached or run; AbstractMusic's discovery imports
        no model runtime, and opens a connection only to probe a remote music
        service whose credential is set in the process environment.
        Cached per registry when every backend answered; `refresh=True` reads
        again (for `cached_models`, which change as weights are downloaded).

        A backend whose plugin declared its models at registration (`declare_models`)
        is answered from that declaration and never built or asked; only backends
        without one go through discovery. `with_discovery=True` (the weights probe)
        also asks the statically declared ones, for the plugin's `cached_models`
        judgement; their declared models stay the static ones.
        """
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        if not refresh:
            with self._declarations_lock:
                cached = self._declarations.get(cap)
            if cached is not None:
                return {bid: dict(entry, models=list(entry["models"])) for bid, entry in cached.items()}
        regs = self._registrations.get(cap) or {}
        order = sorted(regs, key=lambda bid: (-int(regs[bid].info.priority), bid))
        static = {bid: decl for bid, decl in (self._static_declarations.get(cap) or {}).items() if bid in regs}
        out: Dict[str, Dict[str, Any]] = {}
        for bid, decl in static.items():
            out[bid] = _declaration_entry()
            out[bid].update(models=list(decl["models"]), remote=decl["remote"], declared_by=bid)
        asked = set()
        for bid in order:
            if bid in asked or (bid in out and not (with_discovery and bid in static)):
                continue  # declared statically, or an earlier answer already declared it
            out.setdefault(bid, _declaration_entry())
            out[bid]["declared_by"] = out[bid]["declared_by"] or bid
            try:
                records = _declaration_records(regs[bid].factory(_DeclarationOwner()), bid)
            except Exception as e:
                out[bid]["error"] = f"{type(e).__name__}: {e}"
                continue
            for record_bid, entry in records:
                if record_bid not in regs:
                    continue  # never a declaration for a backend this registry cannot run
                asked.add(record_bid)
                if record_bid not in out:
                    out[record_bid] = _declaration_entry()
                    out[record_bid]["declared_by"] = bid
                target = out[record_bid]
                if record_bid not in static:  # a static declaration is the backend's models
                    target["models"] = list(dict.fromkeys([*target["models"], *entry["models"]]))
                for key in ("cached_models", "remote", "usable", "status", "reason"):
                    if entry.get(key) is not None and not (key == "remote" and record_bid in static and static[record_bid]["remote"] is not None):
                        target[key] = entry[key]
        if not with_discovery and not any(entry.get("error") for entry in out.values()):
            with self._declarations_lock:
                self._declarations[cap] = {bid: dict(entry, models=list(entry["models"])) for bid, entry in out.items()}
        return out

    def resolve_backend_for_model(
        self,
        capability: str,
        model: Any,
        *,
        source: Optional[str] = None,
        named_by: str = NAMED_BY_REQUEST,
    ) -> str:
        """The ONE registered backend of `capability` that declares `model` (`declared_models`).

        None or several: `CapabilityUnavailableError` naming the model, where it
        came from (`source`), and the declared models or the candidate backends.
        Never another backend.
        """
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        if not (self._registrations.get(cap) or {}):
            raise CapabilityUnavailableError(
                capability=cap or "unknown",
                reason="No backends registered",
                install_hint=self._default_install_hint(cap),
                details={"model": str(model)},
            )
        declarations = self.declared_models(cap)
        try:
            return resolve_model_backend(
                cap,
                model,
                {bid: entry["models"] for bid, entry in declarations.items()},
                problems={bid: entry["error"] for bid, entry in declarations.items() if entry.get("error")},
                named_by=named_by,
                named_by_source=source,
            )
        except ModelSelectorError as e:
            where = f" (set by {source})" if source else ""
            raise _refused(
                e,
                reason=f"The {cap} model {str(model)!r}{where} selects no single registered backend. {e}",
                details={
                    "model": str(model),
                    "model_source": source,
                    "candidates": list(e.candidates),
                    "declared_models": dict(e.declared),
                    "registered_backends": sorted(self._registrations.get(cap) or {}),
                },
            ) from e

    def _refuse_model_declared_elsewhere(self, capability: str, backend_id: str, model: Any, *, named_by: str) -> None:
        """A request's `model` sent to a NAMED backend: refused when the model is declared by
        other registered backends and not by this one (the rule the plugins apply
        themselves, enforced here too so that no host setting can make a backend run
        another backend's model). A model no backend declares, or a backend whose
        declarations could not be read, is the backend's to accept or refuse."""
        if not (isinstance(model, str) and model.strip()):
            return
        declarations = self.declared_models(capability)
        if (declarations.get(backend_id) or {}).get("error"):
            return
        declaring = backends_declaring_model(model, {bid: entry["models"] for bid, entry in declarations.items()})
        if not declaring or backend_id in declaring:
            return
        own = (declarations.get(backend_id) or {}).get("models") or []
        message = (
            f"The {capability} backend {backend_id!r} named by {named_by} does not run model {model.strip()!r}, "
            f"which is declared by {', '.join(declaring)}; no other backend is used in its place. Name that "
            f"backend, or a model {backend_id} declares"
            + (f" ({', '.join(own)})." if own else ".")
        )
        cause = ModelSelectorError(
            capability=capability, model=model.strip(), candidates=declaring, message=message,
            named_by=NAMED_BY_REQUEST, named_by_source="model",
        )
        raise _refused(cause, details={"backend_id": backend_id, "model": model.strip(), "declared_by": declaring}) from cause

    def preferred_backend_id(self, capability: str) -> Optional[str]:
        """The registered backend id the host's stated preference for `capability`
        selects, or None (no preference, or one that selects nothing: acting calls then
        refuse it by name, `selection_problem` reports it)."""
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        return self._quiet_resolve(cap, self._preferred_backends.get(cap))

    def _quiet_resolve(self, capability: str, selector: Any) -> Optional[str]:
        """The registered id `selector` names, or None (no error): for tie-breaking only."""
        if not (isinstance(selector, str) and selector.strip()):
            return None
        try:
            return resolve_backend_selector(
                capability, selector, list(self._registrations.get(capability) or {}), aliases=self._selector_aliases(capability)
            )
        except BackendSelectorError:
            return None

    def _resolve_route_backend(self, capability: str, route_backend: str) -> str:
        """The registered backend a stored route names, or `CapabilityUnavailableError`
        (only called when the route is the level that decides)."""
        try:
            return resolve_backend_selector(
                capability, route_backend, list(self._registrations.get(capability) or {}), aliases=self._selector_aliases(capability),
                named_by=NAMED_BY_STORED_ROUTE, named_by_source=f"output.{capability} route",
            )
        except BackendSelectorError as e:
            raise _refused(
                e,
                reason=(
                    f"The configured output route for {capability} names backend {route_backend!r}, which selects no "
                    f"registered backend, and no other backend is used in its place. {e} Fix the route "
                    f"(abstractcore config) or name the backend in the request."
                ),
                details={
                    "route_backend": route_backend,
                    "registered_backends": list(e.registered),
                    "candidates": list(e.candidates),
                },
            ) from e

    def _backend_for_request_model(self, capability: str, model: str, *, route_backend: Optional[str]) -> str:
        """`select_backend_id` step 2: the backend a request's model selects."""
        declarations = self.declared_models(capability)
        declaring = backends_declaring_model(model, {bid: entry["models"] for bid, entry in declarations.items()})
        if len(declaring) == 1:
            return declaring[0]
        preferred = self._preferred_backends.get(capability)
        if declaring:
            # Several declare it: the host's preference, then the stored route, picks among them.
            for tie_breaker in (preferred, route_backend):
                bid = self._quiet_resolve(capability, tie_breaker)
                if bid in declaring:
                    return bid
            return self.resolve_backend_for_model(capability, model, source="the request")
        # A checkpoint no backend declares: the host's preferred backend receives it, else the
        # stored route's (strictly resolved; the backend accepts or refuses the checkpoint).
        if isinstance(preferred, str) and preferred.strip():
            return self._resolve_preference(capability)
        if isinstance(route_backend, str) and route_backend.strip():
            return self._resolve_route_backend(capability, route_backend)
        return self.resolve_backend_for_model(capability, model, source="the request")

    def _resolve_preference(self, capability: str) -> str:
        """The registered backend the stated preference names, or `CapabilityUnavailableError`."""
        preferred = self._preferred_backends.get(capability) or ""
        source = self._preference_sources.get(capability) or "the registry's preferred backends"
        try:
            return resolve_backend_selector(
                capability, preferred, list(self._registrations.get(capability) or {}), aliases=self._selector_aliases(capability),
                named_by=NAMED_BY_HOST, named_by_source=source,
            )
        except BackendSelectorError as e:
            raise _refused(
                e,
                reason=(
                    f"The preferred {capability} backend {preferred!r} (set by {source}) does not select a "
                    f"registered backend, and no other backend is used in its place. {e}"
                ),
                install_hint=self._selector_install_hint(capability, preferred),
                details={
                    "preferred_backend": preferred,
                    "preference_source": source,
                    "registered_backends": list(e.registered),
                    "candidates": list(e.candidates),
                },
            ) from e

    def select_backend_id(
        self,
        capability: str,
        *,
        backend: Any = None,
        model: Any = None,
        route_backend: Any = None,
        route_model: Any = None,
    ) -> str:
        """The backend id that serves a call of `capability`. Never a fallback.

        What the REQUEST names beats what the HOST was constructed with, which beats a
        stored/configured route (`route_backend` / `route_model`: an `output.<modality>`
        route the call inherited) or the default. A lower level never overrides a higher
        one; a name at the level that decides and selects nothing is refused.

        1. `backend` (the request names one: full id or short name) -> that registered
           backend; a `model` sent with it that other registered backends declare and this
           one does not is refused (a checkpoint no backend declares is the backend's);
        2. `model` (the request names one) -> the ONE backend that declares it; several ->
           the host's preference among them, else the route's, else an error; none -> the
           host's preferred backend, else the route's, else an error;
        3. the host's preference (`music_backend=`, `preferred_backends`,
           `set_preferred_backend`) -> the backend it names, else an error;
        4. the host's preferred model (`music_model_id`) -> the ONE backend declaring it;
        5. `route_backend` -> the backend it names, else an error;
        6. `route_model` -> the ONE backend declaring it, else an error;
        7. the highest priority (tie-breaker: backend_id).

        A selector that is not a string (a list, a number) or is blank is refused by type.
        """
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        regs = self._registrations.get(cap) or {}
        if not regs:
            raise CapabilityUnavailableError(
                capability=cap,
                reason="No backends registered",
                install_hint=self._default_install_hint(cap),
            )
        for name, value in (("backend", backend), ("model", model), ("route_backend", route_backend), ("route_model", route_model)):
            if value is not None and not (isinstance(value, str) and value.strip()):
                error = _form_refusal(
                    cap, value, f"The {cap} {name} selector must be a non-blank string; got {type(value).__name__} {value!r}.",
                    named_by=NAMED_BY_STORED_ROUTE if name.startswith("route_") else NAMED_BY_REQUEST, named_by_source=name,
                )
                raise error from error.__cause__
        if backend is not None:
            bid = self.resolve_backend_id(cap, backend)
            self._refuse_model_declared_elsewhere(cap, bid, model, named_by=f"the request ({backend.strip()!r})")
            return bid
        if model is not None:
            return self._backend_for_request_model(cap, model.strip(), route_backend=route_backend)

        # A STATED preference selects the backend it names or fails: it never
        # falls back (owner rule 2026-12-02: "if i ask to generate a music with
        # minimax, i want it to be generate by it or fail"), and a stored route
        # never overrides it.
        preferred = self._preferred_backends.get(cap)
        if isinstance(preferred, str) and preferred.strip():
            return self._resolve_preference(cap)

        preferred_model = self._preferred_models.get(cap)
        if isinstance(preferred_model, str) and preferred_model.strip():
            return self.resolve_backend_for_model(
                cap,
                preferred_model,
                source=self._preferred_model_sources.get(cap) or "the registry's preferred models",
                named_by=NAMED_BY_HOST,
            )

        if route_backend is not None:
            return self._resolve_route_backend(cap, route_backend)
        if route_model is not None:
            return self.resolve_backend_for_model(
                cap, route_model.strip(), source=f"output.{cap} route", named_by=NAMED_BY_STORED_ROUTE
            )

        # Deterministic default: highest priority, tie-break on backend_id.
        return min(regs, key=lambda bid: (-int(regs[bid].info.priority), bid))

    def selection_problem(self, capability: str) -> Optional[Dict[str, Any]]:
        """Why `capability` has no selected backend (an unresolved host preference or
        preferred model), as data for discovery payloads; None when one is selected or
        nothing is registered. Discovery keeps answering with what is registered; only
        acting calls refuse."""
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        if not (self._registrations.get(cap) or {}):
            return None
        try:
            self.select_backend_id(cap)
        except CapabilityUnavailableError as e:
            details = dict(getattr(e, "details", None) or {})
            return {"capability": cap, "message": str(e), **details}
        return None

    def _select_backend_id(self, capability: str) -> str:
        """The backend a call that names neither backend nor model gets (`select_backend_id`)."""
        return self.select_backend_id(capability)

    def _get_instance(self, capability: str) -> Any:
        self._ensure_plugins_loaded()
        bid = self._select_backend_id(capability)
        return self._get_instance_for_backend_id(capability, bid)

    def _get_instance_for_backend_id(self, capability: str, backend_id: str) -> Any:
        """Return (and cache) a backend instance for a specific backend_id.

        This is used for request-scoped selection (especially music) without
        mutating the registry's process-wide preferred backend.
        """
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        bid = str(backend_id or "").strip()
        if not cap or not bid:
            raise CapabilityUnavailableError(
                capability=cap or "unknown",
                reason="Capability backend_id is required.",
                install_hint=self._default_install_hint(cap or "unknown"),
                details={"backend_id": bid},
            )

        regs = self._registrations.get(cap) or {}
        if bid not in regs:
            raise CapabilityUnavailableError(
                capability=cap,
                reason=f"Requested backend '{bid}' is not registered.",
                install_hint=self._default_install_hint(cap),
                details={"backend_id": bid},
            )

        key = (capability, bid)
        if key in self._instances:
            return self._instances[key]

        reg = regs.get(bid)
        if reg is None:
            raise CapabilityUnavailableError(
                capability=capability,
                reason=f"Selected backend '{bid}' is not registered",
                install_hint=self._default_install_hint(capability),
                details={"backend_id": bid},
            )

        try:
            inst = reg.factory(self._owner)
        except CapabilityUnavailableError:
            raise
        except Exception as e:
            raise CapabilityUnavailableError(
                capability=capability,
                reason=f"Backend '{bid}' failed to initialize: {e}",
                install_hint=reg.info.install_hint or self._default_install_hint(capability),
                config_hint=reg.info.config_hint,
                details={"backend_id": bid},
            ) from e

        self._instances[key] = inst
        return inst

    def _is_backend_registered(self, capability: str, backend_id: str) -> bool:
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        bid = str(backend_id or "").strip()
        if not cap or not bid:
            return False
        return bid in (self._registrations.get(cap) or {})

    def get_voice(self) -> VoiceCapability:
        out = self._get_instance("voice")
        return out  # type: ignore[return-value]

    def get_audio(self) -> AudioCapability:
        out = self._get_instance("audio")
        return out  # type: ignore[return-value]

    def get_vision(self) -> VisionCapability:
        out = self._get_instance("vision")
        return out  # type: ignore[return-value]

    def get_music(self) -> MusicCapability:
        out = self._get_instance("music")
        return out  # type: ignore[return-value]

    def get_scene3d(self) -> Scene3dCapability:
        out = self._get_instance("scene3d")
        return out  # type: ignore[return-value]

    def get_camera(self) -> CameraCapability:
        # camera (seat: camera; owner review: core)
        out = self._get_instance("camera")
        return out  # type: ignore[return-value]

    def list_backend_infos(self, capability: Optional[str] = None) -> List[CapabilityBackendInfo]:
        """Return registered backend metadata without instantiating backend factories."""
        self._ensure_plugins_loaded()
        cap_filter = str(capability or "").strip() or None
        out: List[CapabilityBackendInfo] = []
        for cap, regs in sorted(self._registrations.items()):
            if cap_filter is not None and cap != cap_filter:
                continue
            out.extend(reg.info for reg in regs.values())
        return sorted(out, key=lambda info: (info.capability, -int(info.priority), info.backend_id))

    def list_capabilities(self) -> Dict[str, Any]:
        return dict(self.status().get("capabilities") or {})

    # Capabilities whose discovery answers for EVERY registered backend (a second plugin's
    # providers and models are listed too), not only for the selected one.
    _DISCOVERY_ACROSS_BACKENDS = frozenset({"music"})

    def _discovery_backends(self, capability: str) -> List[Any]:
        """The backend instances whose discovery answers make up `capability`'s listing.

        The selected backend first; when the stated preference selects nothing, the
        highest-priority one (discovery lists what is registered; `selection_problem`
        reports the preference, and only acting calls refuse). For a capability in `_DISCOVERY_ACROSS_BACKENDS`, then one backend for every
        group of registered backends it does not already answer for: a group is the
        backends whose declarations one discovery answer carried (`declared_models`,
        `declared_by`; AbstractMusic answers for all its backends at once), so each
        plugin is asked once. Nothing is built that discovery would not build anyway.
        """
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        regs = self._registrations.get(cap) or {}
        try:
            first_id = self.select_backend_id(cap)
        except CapabilityUnavailableError:
            if not regs:
                raise
            # An unresolved preference stops acting calls, not discovery: list what is
            # registered (highest priority first) and let `selection_problem` report it.
            first_id = min(regs, key=lambda bid: (-int(regs[bid].info.priority), bid))
        instances = [self._get_instance_for_backend_id(cap, first_id)]
        if cap not in self._DISCOVERY_ACROSS_BACKENDS:
            return instances
        declarations = self.declared_models(cap)
        static = self._static_declarations.get(cap) or {}

        def group_key(bid: str) -> Any:
            # A plugin that declares statically is asked once for all its backends.
            plugin = self._registered_by.get((cap, bid))
            if bid in static and plugin:
                return ("plugin", plugin)
            return (declarations.get(bid) or {}).get("declared_by") or bid

        group_of = {bid: group_key(bid) for bid in regs}
        covered = {group_of.get(first_id, first_id)}
        for bid in sorted(regs, key=lambda b: (-int(regs[b].info.priority), b)):
            group = group_of.get(bid, bid)
            if group in covered:
                continue
            covered.add(group)
            instances.append(self._get_instance_for_backend_id(cap, group if isinstance(group, str) and group in regs else bid))
        return instances

    def available_providers(self, capability: str, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        cap = str(capability or "").strip()
        out: List[Dict[str, Any]] = []
        seen = set()
        for index, backend in enumerate(self._discovery_backends(cap)):
            method = getattr(backend, "available_providers", None)
            if not callable(method):
                method = getattr(backend, "list_available_providers", None)
            if not callable(method):
                if index:
                    continue  # optional by duck typing for every backend but the selected one
                raise CapabilityUnavailableError(
                    capability=cap,
                    reason=f"The selected {cap} capability backend does not expose available_providers(task=...).",
                    install_hint=self._default_install_hint(cap),
                    details={"backend_id": getattr(backend, "backend_id", None)},
                )
            raw = _call_capability_discovery_method(method, task=task, kind=task)
            for item in _normalize_provider_records(raw, capability=cap, task=task, backend_id=getattr(backend, "backend_id", None)):
                key = (item.backend_id, item.provider_id)
                if key not in seen:
                    seen.add(key)
                    out.append(item.to_dict())
        return out

    def list_models(
        self,
        capability: str,
        *,
        task: Optional[str] = None,
        provider: Optional[str] = None,
        provider_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        cap = str(capability or "").strip()
        provider_s = provider_id or provider
        out: List[Dict[str, Any]] = []
        seen = set()
        for index, backend in enumerate(self._discovery_backends(cap)):
            method = getattr(backend, "list_models", None)
            if not callable(method):
                method = getattr(backend, "list_provider_models", None)
            if not callable(method):
                if index:
                    continue  # optional by duck typing for every backend but the selected one
                raise CapabilityUnavailableError(
                    capability=cap,
                    reason=f"The selected {cap} capability backend does not expose list_models(task=..., provider=...).",
                    install_hint=self._default_install_hint(cap),
                    details={"backend_id": getattr(backend, "backend_id", None)},
                )
            raw = _call_capability_discovery_method(method, task=task, kind=task, provider=provider_s, provider_id=provider_s)
            for item in _normalize_model_records(
                raw,
                capability=cap,
                task=task,
                provider_id=provider_s,
                backend_id=getattr(backend, "backend_id", None),
            ):
                key = (item.backend_id, item.model_id)
                if key not in seen:
                    seen.add(key)
                    out.append(item.to_dict())
        return out

    def list_operations(self, capability: str, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        cap = str(capability or "").strip()
        backend = self._discovery_backends(cap)[0]
        method = getattr(backend, "list_operations", None)
        if not callable(method):
            method = getattr(backend, "get_capabilities", None)
        if not callable(method):
            return []
        raw = _call_capability_discovery_method(method, task=task, kind=task)
        return [
            item.to_dict()
            for item in _normalize_operation_records(
                raw,
                capability=cap,
                task=task,
            )
        ]

    def status(self) -> Dict[str, Any]:
        """Return a JSON-safe capability availability snapshot."""
        self._ensure_plugins_loaded()

        out: Dict[str, Any] = {
            "group": _PLUGIN_ENTRYPOINT_GROUP,
            "plugins_loaded": bool(self._plugins_loaded),
            "plugins_seen": list(self._plugins_seen),
            "plugin_errors": list(self._plugin_errors),
            "capabilities": {},
        }

        for cap in ["voice", "audio", "vision", "music", "scene3d", "camera"]:
            regs = self._registrations.get(cap) or {}
            backends = sorted(
                [
                    {
                        "backend_id": r.info.backend_id,
                        "priority": int(r.info.priority),
                        "description": r.info.description,
                    }
                    for r in regs.values()
                ],
                key=lambda b: (-(int(b.get("priority") or 0)), str(b.get("backend_id") or "")),
            )
            available = bool(regs)
            selected = None
            selection_error = None
            if available:
                try:
                    selected = self._select_backend_id(cap)
                except Exception as e:
                    # A preference that selects no registered backend: say so
                    # here too, rather than a bare null.
                    selected = None
                    selection_error = str(e)
            out["capabilities"][cap] = {
                "available": available,
                "selected_backend": selected,
                "backends": backends,
            }
            if selection_error:
                out["capabilities"][cap]["selection_error"] = selection_error
            if not available:
                out["capabilities"][cap]["install_hint"] = self._default_install_hint(cap)

        return out


def _call_residency_mapping_method(
    backend: Any,
    capability: str,
    method_names: Tuple[str, ...],
    request: Mapping[str, Any],
    *,
    install_hint: Optional[str],
) -> Dict[str, Any]:
    for method_name in method_names:
        method = getattr(backend, method_name, None)
        if callable(method):
            out = method(dict(request or {}))
            if not isinstance(out, dict):
                raise CapabilityUnavailableError(
                    capability=capability,
                    reason=f"The selected {capability} capability backend returned a non-object residency payload.",
                    install_hint=install_hint,
                    details={"backend_id": getattr(backend, "backend_id", None), "method": method_name},
                )
            return dict(out)
    raise CapabilityUnavailableError(
        capability=capability,
        reason=(
            f"The selected {capability} capability backend does not expose "
            "load_resident_model/list_resident_models/unload_resident_model."
        ),
        install_hint=install_hint,
        details={"backend_id": getattr(backend, "backend_id", None), "methods": list(method_names)},
    )


def _call_residency_list_method(
    backend: Any,
    capability: str,
    method_names: Tuple[str, ...],
    filters: Optional[Mapping[str, Any]],
    *,
    install_hint: Optional[str],
) -> List[Dict[str, Any]]:
    for method_name in method_names:
        method = getattr(backend, method_name, None)
        if callable(method):
            out = method(dict(filters or {}))
            if not isinstance(out, list):
                raise CapabilityUnavailableError(
                    capability=capability,
                    reason=f"The selected {capability} capability backend returned a non-list residency payload.",
                    install_hint=install_hint,
                    details={"backend_id": getattr(backend, "backend_id", None), "method": method_name},
                )
            return [dict(item) for item in out if isinstance(item, dict)]
    raise CapabilityUnavailableError(
        capability=capability,
        reason=(
            f"The selected {capability} capability backend does not expose "
            "list_loaded_models/list_resident_models."
        ),
        install_hint=install_hint,
        details={"backend_id": getattr(backend, "backend_id", None), "methods": list(method_names)},
    )


def _call_capability_discovery_method(
    method: Callable[..., Any],
    *,
    kind: Optional[str] = None,
    task: Optional[str] = None,
    provider: Optional[str] = None,
    provider_id: Optional[str] = None,
) -> Any:
    params: Dict[str, inspect.Parameter] = {}
    accepts_kwargs = False
    try:
        params = dict(inspect.signature(method).parameters)
        accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
    except (TypeError, ValueError):
        accepts_kwargs = True

    kwargs: Dict[str, Any] = {}
    if kind is not None and (accepts_kwargs or "kind" in params):
        kwargs["kind"] = str(kind or "")
    if task is not None and (accepts_kwargs or "task" in params):
        kwargs["task"] = str(task or "")
    if provider is not None and (accepts_kwargs or "provider" in params):
        kwargs["provider"] = provider
    if provider_id is not None and (accepts_kwargs or "provider_id" in params):
        kwargs["provider_id"] = provider_id
    if kwargs:
        return method(**kwargs)
    return method()


def _list_from_payload(raw: Any) -> List[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return list(raw)
    if isinstance(raw, tuple):
        return list(raw)
    if isinstance(raw, dict):
        for key in ("providers", "models", "operations", "items"):
            value = raw.get(key)
            if isinstance(value, list):
                return list(value)
            if isinstance(value, dict):
                return [dict(v, provider_id=k) if isinstance(v, dict) else {"provider_id": k, "value": v} for k, v in value.items()]
        return [dict(v, provider_id=k) if isinstance(v, dict) else {"provider_id": k, "value": v} for k, v in raw.items()]
    return [raw]


def _str_list(value: Any, fallback: Optional[str] = None) -> List[str]:
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v or "").strip()]
    if fallback:
        return [fallback]
    return []


def _normalize_provider_records(
    raw: Any,
    *,
    capability: str,
    task: Optional[str],
    backend_id: Any,
) -> List[CapabilityProviderInfo]:
    out: List[CapabilityProviderInfo] = []
    for item in _list_from_payload(raw):
        if isinstance(item, CapabilityProviderInfo):
            out.append(item)
            continue
        if isinstance(item, str):
            provider_id = item.strip()
            data: Dict[str, Any] = {}
        elif isinstance(item, Mapping):
            data = dict(item)
            provider_id = str(
                data.get("provider_id")
                or data.get("provider")
                or data.get("id")
                or data.get("name")
                or ""
            ).strip()
        else:
            continue
        if not provider_id:
            continue
        tasks = _str_list(data.get("tasks"), task)
        display = str(data.get("display_name") or data.get("name") or provider_id)
        status = str(data.get("status") or "available")
        metadata = dict(data.get("metadata") or {}) if isinstance(data.get("metadata"), dict) else {}
        local = bool(data.get("local"))
        remote = bool(data.get("remote"))
        backend_id_s = str(data.get("backend_id") or backend_id or "").strip() or None
        out.append(
            CapabilityProviderInfo(
                provider_id=provider_id,
                display_name=display,
                capability=capability,
                tasks=tasks,
                local=local,
                remote=remote,
                status=status,
                backend_id=backend_id_s,
                installed=data.get("installed") if isinstance(data.get("installed"), bool) else None,
                configured=data.get("configured") if isinstance(data.get("configured"), bool) else None,
                reachable=data.get("reachable") if isinstance(data.get("reachable"), bool) else None,
                selected=data.get("selected") if isinstance(data.get("selected"), bool) else None,
                install_hint=data.get("install_hint") if isinstance(data.get("install_hint"), str) else None,
                config_hint=data.get("config_hint") if isinstance(data.get("config_hint"), str) else None,
                metadata=metadata,
            )
        )
    return out


def _normalize_model_records(
    raw: Any,
    *,
    capability: str,
    task: Optional[str],
    provider_id: Optional[str],
    backend_id: Any,
) -> List[CapabilityModelInfo]:
    out: List[CapabilityModelInfo] = []
    for item in _list_from_payload(raw):
        if isinstance(item, CapabilityModelInfo):
            out.append(item)
            continue
        if isinstance(item, str):
            model_id = item.strip()
            data: Dict[str, Any] = {}
        elif isinstance(item, Mapping):
            data = dict(item)
            model_id = str(data.get("model_id") or data.get("model") or data.get("id") or data.get("name") or "").strip()
        else:
            continue
        if not model_id:
            continue
        provider_s = str(data.get("provider_id") or data.get("provider") or provider_id or "").strip()
        out.append(
            CapabilityModelInfo(
                model_id=model_id,
                provider_id=provider_s,
                capability=capability,
                tasks=_str_list(data.get("tasks"), task),
                modalities=_str_list(data.get("modalities")),
                local=bool(data.get("local")),
                remote=bool(data.get("remote")),
                status=str(data.get("status") or "available"),
                backend_id=str(data.get("backend_id") or backend_id or "") or None,
                routed_model=data.get("routed_model") if isinstance(data.get("routed_model"), str) else None,
                formats=_str_list(data.get("formats")),
                source=data.get("source") if isinstance(data.get("source"), str) else None,
                recommended=data.get("recommended") if isinstance(data.get("recommended"), bool) else None,
                license=data.get("license") if isinstance(data.get("license"), str) else None,
                commercial_allowed=data.get("commercial_allowed") if isinstance(data.get("commercial_allowed"), bool) else None,
                raw_metadata=dict(data.get("raw_metadata") or data.get("metadata") or {})
                if isinstance(data.get("raw_metadata") or data.get("metadata"), dict)
                else {},
            )
        )
    return out


def _normalize_operation_records(raw: Any, *, capability: str, task: Optional[str]) -> List[CapabilityOperationInfo]:
    out: List[CapabilityOperationInfo] = []
    for item in _list_from_payload(raw):
        if isinstance(item, CapabilityOperationInfo):
            out.append(item)
            continue
        if isinstance(item, str):
            operation_id = item.strip()
            data: Dict[str, Any] = {}
        elif isinstance(item, Mapping):
            data = dict(item)
            operation_id = str(data.get("operation_id") or data.get("operation") or data.get("task") or data.get("id") or "").strip()
        else:
            continue
        if not operation_id:
            continue
        out.append(
            CapabilityOperationInfo(
                operation_id=operation_id,
                capability=str(data.get("capability") or capability),
                task=str(data.get("task") or task or operation_id),
                input_modalities=_str_list(data.get("input_modalities")),
                output_modalities=_str_list(data.get("output_modalities")),
                parameter_schema=dict(data.get("parameter_schema")) if isinstance(data.get("parameter_schema"), dict) else None,
                required_parameters=_str_list(data.get("required_parameters")),
                artifact_output=data.get("artifact_output") if isinstance(data.get("artifact_output"), bool) else None,
                metadata=dict(data.get("metadata") or {}) if isinstance(data.get("metadata"), dict) else {},
            )
        )
    return out


def _normalized_provider_id(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def _provider_ids_match(left: Any, right: Any) -> bool:
    return bool(_normalized_provider_id(left)) and _normalized_provider_id(left) == _normalized_provider_id(right)


def _clone_models_from_voice_catalog(catalog: Any, *, provider: Optional[str] = None) -> List[str]:
    if not isinstance(catalog, dict):
        return []

    mapping = catalog.get("cloning_models_by_provider")
    if isinstance(mapping, dict):
        out: List[str] = []
        for provider_id, values in mapping.items():
            if provider is not None and not _provider_ids_match(provider_id, provider):
                continue
            if isinstance(values, list):
                out.extend(str(item).strip() for item in values if isinstance(item, str) and str(item).strip())
        return list(dict.fromkeys(out))

    compat = catalog.get("compatibility_catalog")
    if not isinstance(compat, dict):
        return []
    providers = compat.get("providers")
    if not isinstance(providers, dict):
        return []
    cloning = providers.get("cloning")
    if not isinstance(cloning, dict):
        return []

    out: List[str] = []
    for provider_id, entry in cloning.items():
        if provider is not None and not _provider_ids_match(provider_id, provider):
            continue
        models = entry.get("models") if isinstance(entry, dict) else None
        if not isinstance(models, dict):
            continue
        for model_name in models:
            text = str(model_name or "").strip()
            if text and text != "*":
                out.append(text)
    return list(dict.fromkeys(out))


class _VoiceFacade:
    def __init__(self, registry: CapabilityRegistry) -> None:
        self._registry = registry

    @property
    def backend_id(self) -> Optional[str]:
        try:
            return str(getattr(self._registry.get_voice(), "backend_id"))
        except Exception:
            return None

    def tts(self, text: str, **kwargs: Any) -> Any:
        return self._registry.get_voice().tts(text, **kwargs)

    def tts_stream(self, text: str, **kwargs: Any) -> Any:
        backend = self._registry.get_voice()
        method = getattr(backend, "tts_stream", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="voice",
                reason="The selected voice backend does not expose streaming TTS.",
                install_hint=self._registry._default_install_hint("voice"),
                details={"backend_id": str(getattr(backend, "backend_id", "") or "")},
            )
        return method(text, **kwargs)

    def stt(self, audio: Any, **kwargs: Any) -> Any:
        return self._registry.get_voice().stt(audio, **kwargs)

    def load_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return _call_residency_mapping_method(
            self._registry.get_voice(),
            "voice",
            ("load_resident_model", "load_model"),
            request,
            install_hint=self._registry._default_install_hint("voice"),
        )

    def list_loaded_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        return _call_residency_list_method(
            self._registry.get_voice(),
            "voice",
            ("list_loaded_models", "list_resident_models"),
            filters,
            install_hint=self._registry._default_install_hint("voice"),
        )

    def list_resident_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        return _call_residency_list_method(
            self._registry.get_voice(),
            "voice",
            ("list_resident_models",),
            filters,
            install_hint=self._registry._default_install_hint("voice"),
        )

    def unload_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return _call_residency_mapping_method(
            self._registry.get_voice(),
            "voice",
            ("unload_resident_model", "unload_model"),
            request,
            install_hint=self._registry._default_install_hint("voice"),
        )

    def list_profiles(self, *, kind: str = "tts") -> List[Dict[str, Any]]:
        backend = self._registry.get_voice()
        method = getattr(backend, "list_profiles", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="voice",
                reason="The selected voice capability backend does not expose list_profiles(kind=...).",
                install_hint=self._registry._default_install_hint("voice"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        out = method(kind=str(kind or "tts"))
        return list(out or [])

    def list_models(self, *, kind: str = "tts", provider: Optional[str] = None) -> List[str]:
        backend = self._registry.get_voice()
        normalized_kind = str(kind or "tts").strip().lower() or "tts"
        method = getattr(backend, "list_models", None)
        if callable(method):
            out = _call_capability_discovery_method(method, kind=normalized_kind, provider=provider)
            return [str(item) for item in list(out or []) if str(item or "").strip()]
        if normalized_kind == "tts":
            return self.list_tts_models(provider=provider)
        if normalized_kind == "stt":
            return self.list_stt_models(provider=provider)
        if normalized_kind == "cloning":
            return self.list_cloning_models(provider=provider)
        raise CapabilityUnavailableError(
            capability="voice",
            reason=f"The selected voice capability backend does not expose list_models(kind={normalized_kind!r}, provider=...).",
            install_hint=self._registry._default_install_hint("voice"),
            details={"backend_id": getattr(backend, "backend_id", None), "kind": normalized_kind, "provider": provider},
        )

    def list_tts_models(self, provider: Optional[str] = None) -> List[str]:
        backend = self._registry.get_voice()
        method = getattr(backend, "list_tts_models", None)
        if not callable(method):
            generic = getattr(backend, "list_models", None)
            if callable(generic):
                out = _call_capability_discovery_method(generic, kind="tts", provider=provider)
                return [str(item) for item in list(out or []) if str(item or "").strip()]
            raise CapabilityUnavailableError(
                capability="voice",
                reason="The selected voice capability backend does not expose list_tts_models(provider=...).",
                install_hint=self._registry._default_install_hint("voice"),
                details={"backend_id": getattr(backend, "backend_id", None), "provider": provider},
            )
        out = _call_capability_discovery_method(method, provider=provider)
        return [str(item) for item in list(out or []) if str(item or "").strip()]

    def list_stt_models(self, provider: Optional[str] = None) -> List[str]:
        backend = self._registry.get_voice()
        method = getattr(backend, "list_stt_models", None)
        if not callable(method):
            generic = getattr(backend, "list_models", None)
            if callable(generic):
                out = _call_capability_discovery_method(generic, kind="stt", provider=provider)
                return [str(item) for item in list(out or []) if str(item or "").strip()]
            raise CapabilityUnavailableError(
                capability="voice",
                reason="The selected voice capability backend does not expose list_stt_models(provider=...).",
                install_hint=self._registry._default_install_hint("voice"),
                details={"backend_id": getattr(backend, "backend_id", None), "provider": provider},
            )
        out = _call_capability_discovery_method(method, provider=provider)
        return [str(item) for item in list(out or []) if str(item or "").strip()]

    def list_cloning_models(self, provider: Optional[str] = None) -> List[str]:
        backend = self._registry.get_voice()
        method = getattr(backend, "list_cloning_models", None)
        if callable(method):
            out = _call_capability_discovery_method(method, provider=provider)
            return [str(item) for item in list(out or []) if str(item or "").strip()]

        generic = getattr(backend, "list_models", None)
        if callable(generic):
            out = _call_capability_discovery_method(generic, kind="cloning", provider=provider)
            return [str(item) for item in list(out or []) if str(item or "").strip()]

        catalog_method = getattr(backend, "voice_catalog", None)
        if callable(catalog_method):
            models = _clone_models_from_voice_catalog(catalog_method(), provider=provider)
            if models:
                return models

        raise CapabilityUnavailableError(
            capability="voice",
            reason="The selected voice capability backend does not expose clone model discovery.",
            install_hint=self._registry._default_install_hint("voice"),
            details={"backend_id": getattr(backend, "backend_id", None), "provider": provider},
        )

    def voice_catalog(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        providers_only: bool = False,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Providers, models and voices. ``language`` keeps the voices that speak it."""
        backend = self._registry.get_voice()
        method = getattr(backend, "voice_catalog", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="voice",
                reason="The selected voice capability backend does not expose voice_catalog(...).",
                install_hint=self._registry._default_install_hint("voice"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        params: Dict[str, inspect.Parameter] = {}
        accepts_kwargs = False
        try:
            params = dict(inspect.signature(method).parameters)
            accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
        except (TypeError, ValueError):
            accepts_kwargs = True
        kwargs: Dict[str, Any] = {}
        if provider is not None and (accepts_kwargs or "provider" in params):
            kwargs["provider"] = provider
        if model is not None and (accepts_kwargs or "model" in params):
            kwargs["model"] = model
        if providers_only and (accepts_kwargs or "providers_only" in params):
            kwargs["providers_only"] = True
        if language is not None:
            if not (accepts_kwargs or "language" in params):
                raise CapabilityUnavailableError(
                    capability="voice",
                    reason="The selected voice capability backend cannot filter voices by language.",
                    install_hint=self._registry._default_install_hint("voice"),
                    details={"backend_id": getattr(backend, "backend_id", None)},
                )
            kwargs["language"] = language
        out = method(**kwargs) if kwargs else method()
        if not isinstance(out, dict):
            raise CapabilityUnavailableError(
                capability="voice",
                reason="The selected voice capability backend returned a non-object voice catalog.",
                install_hint=self._registry._default_install_hint("voice"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return dict(out)

    def available_providers(self) -> Dict[str, Any]:
        """Return lightweight provider availability for voice backends.

        This is intended for UI/catalog routes; implementations must avoid
        constructing heavy runtimes.
        """
        backend = self._registry.get_voice()
        method = getattr(backend, "available_providers", None)
        if not callable(method):
            method = getattr(backend, "list_available_providers", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="voice",
                reason="The selected voice capability backend does not expose available_providers().",
                install_hint=self._registry._default_install_hint("voice"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        out = method()
        if not isinstance(out, dict):
            raise CapabilityUnavailableError(
                capability="voice",
                reason="The selected voice capability backend returned a non-object provider availability payload.",
                install_hint=self._registry._default_install_hint("voice"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return dict(out)

    def clone(self, audio: Any, **kwargs: Any) -> Any:
        backend = self._registry.get_voice()
        for method_name in ("clone", "clone_voice"):
            method = getattr(backend, method_name, None)
            if callable(method):
                return method(audio, **kwargs)
        raise CapabilityUnavailableError(
            capability="voice",
            reason=(
                "voice.clone is not exposed by the selected voice capability backend. "
                "Use AbstractCore Server's /v1/voice/clone route or an AbstractVoice version/backend "
                "that implements voice cloning."
            ),
            install_hint=self._registry._default_install_hint("voice"),
        )

    # -- Languages, voices, cloned-voice management and voice design ----------
    #
    # Optional backend methods: a backend without one raises
    # CapabilityUnavailableError naming the method, never a silent empty answer.

    def _backend_method(self, *names: str) -> Any:
        backend = self._registry.get_voice()
        for name in names:
            method = getattr(backend, name, None)
            if callable(method):
                return method
        raise CapabilityUnavailableError(
            capability="voice",
            reason=f"The selected voice capability backend does not expose {names[0]}(...).",
            install_hint=self._registry._default_install_hint("voice"),
            details={"backend_id": getattr(backend, "backend_id", None), "method": names[0]},
        )

    def list_languages(self, *, kind: Optional[str] = None, provider: Optional[str] = None) -> Dict[str, Any]:
        """Languages per engine: ``{kind: {provider: {provider, languages, open, declared}}}``.

        ``kind`` is ``tts``, ``stt`` or ``cloning``. Answered from static tables:
        no engine is loaded. Unknown provider: KeyError; unknown kind: ValueError.
        """
        return dict(self._backend_method("list_languages")(kind=kind, provider=provider) or {})

    def list_voices(
        self,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
        include_clones: bool = True,
    ) -> List[Dict[str, Any]]:
        """TTS voices: profiles, and cloned voices unless ``include_clones=False``.

        Each record carries ``voice_id`` (pass it as ``tts(voice=...)``), ``name``,
        ``kind``, ``provider``, ``model``, ``languages`` and ``language`` (native, when known).
        ``language`` keeps the voices that speak it, native speakers first.
        """
        method = self._backend_method("list_tts_voices", "list_voices")
        kwargs: Dict[str, Any] = {"provider": provider, "model": model, "include_clones": include_clones}
        if language is not None:
            kwargs["language"] = language
        return list(method(**kwargs) or [])

    def list_cloned_voices(
        self,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Cloned voices, including designed and built-in ones (same record shape as `list_voices`)."""
        kwargs: Dict[str, Any] = {"provider": provider, "model": model}
        if language is not None:
            kwargs["language"] = language
        return list(self._backend_method("list_cloned_voices")(**kwargs) or [])

    def get_cloned_voice(self, voice_id: str) -> Dict[str, Any]:
        """One cloned voice's stored record; KeyError when unknown."""
        return dict(self._backend_method("get_cloned_voice")(voice_id))

    def rename_cloned_voice(self, voice_id: str, new_name: str) -> Dict[str, Any]:
        """Rename a cloned voice (the id is unchanged); returns the updated record."""
        return dict(self._backend_method("rename_cloned_voice", "rename_voice")(voice_id, new_name))

    def set_cloned_voice_reference_text(self, voice_id: str, reference_text: str) -> Dict[str, Any]:
        """Replace a cloned voice's reference transcript; returns the updated record."""
        return dict(self._backend_method("set_cloned_voice_reference_text")(voice_id, reference_text))

    def delete_cloned_voice(self, voice_id: str) -> Dict[str, Any]:
        """Delete a cloned voice and its reference audio. Built-in voices are read-only."""
        return dict(self._backend_method("delete_cloned_voice", "delete_voice")(voice_id))

    def design_voice(
        self,
        description: str,
        *,
        name: Optional[str] = None,
        language: Optional[str] = None,
        text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a reusable voice from a written description; returns its stored record.

        The voice is stored as a cloned voice and used with ``tts(voice=<voice_id>)``.
        """
        method = self._backend_method("design_voice")
        return dict(method(description, name=name, language=language, text=text))

    def compatibility_catalog(self) -> Dict[str, Any]:
        """Feature support per provider and model across tts, stt and cloning."""
        return dict(self._backend_method("compatibility_catalog")() or {})


class _AudioFacade:
    def __init__(self, registry: CapabilityRegistry) -> None:
        self._registry = registry

    @property
    def backend_id(self) -> Optional[str]:
        try:
            return str(getattr(self._registry.get_audio(), "backend_id"))
        except Exception:
            return None

    def transcribe(self, audio: Any, **kwargs: Any) -> Any:
        return self._registry.get_audio().transcribe(audio, **kwargs)

    def transcribe_detailed(self, audio: Any, **kwargs: Any) -> Dict[str, Any]:
        """``{"text", "language", "detected_language"}`` (round 18): the backend's own
        ``transcribe_detailed`` when it has one (AbstractVoice reports the language the engine was
        told and the one it detected); a backend with ``transcribe`` only reports neither."""
        backend = self._registry.get_audio()
        detailed = getattr(backend, "transcribe_detailed", None)
        if callable(detailed):
            answer = detailed(audio, **kwargs)
            if isinstance(answer, Mapping):
                return {
                    "text": str(answer.get("text") or ""),
                    "language": answer.get("language"),
                    "detected_language": answer.get("detected_language"),
                }
            return {"text": str(answer or ""), "language": kwargs.get("language"), "detected_language": None}
        return {"text": str(backend.transcribe(audio, **kwargs) or ""), "language": kwargs.get("language"), "detected_language": None}

    def load_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return _call_residency_mapping_method(
            self._registry.get_audio(),
            "audio",
            ("load_resident_model", "load_model"),
            request,
            install_hint=self._registry._default_install_hint("audio"),
        )

    def list_loaded_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        return _call_residency_list_method(
            self._registry.get_audio(),
            "audio",
            ("list_loaded_models", "list_resident_models"),
            filters,
            install_hint=self._registry._default_install_hint("audio"),
        )

    def list_resident_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        return _call_residency_list_method(
            self._registry.get_audio(),
            "audio",
            ("list_resident_models",),
            filters,
            install_hint=self._registry._default_install_hint("audio"),
        )

    def unload_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return _call_residency_mapping_method(
            self._registry.get_audio(),
            "audio",
            ("unload_resident_model", "unload_model"),
            request,
            install_hint=self._registry._default_install_hint("audio"),
        )


class _VisionFacade:
    def __init__(self, registry: CapabilityRegistry) -> None:
        self._registry = registry

    @property
    def backend_id(self) -> Optional[str]:
        try:
            return str(getattr(self._registry.get_vision(), "backend_id"))
        except Exception:
            return None

    def t2i(self, prompt: str, **kwargs: Any) -> Any:
        return self._registry.get_vision().t2i(prompt, **kwargs)

    def upscale_image(self, image: Any, **kwargs: Any) -> Any:
        backend = self._registry.get_vision()
        method = getattr(backend, "upscale_image", None)
        if not callable(method):
            method = getattr(backend, "image_upscale", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="vision",
                reason="The selected vision capability backend does not expose image_upscale.",
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return method(image, **kwargs)

    def load_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return _call_residency_mapping_method(
            self._registry.get_vision(),
            "vision",
            ("load_resident_model", "load_model"),
            request,
            install_hint=self._registry._default_install_hint("vision"),
        )

    def list_loaded_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        return _call_residency_list_method(
            self._registry.get_vision(),
            "vision",
            ("list_loaded_models", "list_resident_models"),
            filters,
            install_hint=self._registry._default_install_hint("vision"),
        )

    def list_resident_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        return _call_residency_list_method(
            self._registry.get_vision(),
            "vision",
            ("list_resident_models",),
            filters,
            install_hint=self._registry._default_install_hint("vision"),
        )

    def unload_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return _call_residency_mapping_method(
            self._registry.get_vision(),
            "vision",
            ("unload_resident_model", "unload_model"),
            request,
            install_hint=self._registry._default_install_hint("vision"),
        )

    def list_provider_models(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        backend = self._registry.get_vision()
        method = getattr(backend, "list_provider_models", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="vision",
                reason="The selected vision capability backend does not expose list_provider_models(task=...).",
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        out = method(task=task)
        return list(out or [])

    def list_provider_adapters(
        self,
        *,
        model: Optional[str] = None,
        task: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        backend = self._registry.get_vision()
        method = getattr(backend, "list_provider_adapters", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="vision",
                reason=(
                    "The selected vision capability backend does not expose "
                    "list_provider_adapters(model=..., task=..., provider=...)."
                ),
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        out = method(model=model, task=task, provider=provider)
        return list(out or [])

    def memory_peaks(self, model: str) -> List[Dict[str, Any]]:
        """The vision plugin's measured peak memory rows for one model, as it returns them."""
        backend = self._registry.get_vision()
        method = getattr(backend, "memory_peaks", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="vision",
                reason="The selected vision capability backend does not expose memory_peaks(model).",
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return list(method(model))

    def available_providers(self, *, task: Optional[str] = None) -> Dict[str, Any]:
        """Return lightweight provider availability for vision backends."""
        backend = self._registry.get_vision()
        method = getattr(backend, "available_providers", None)
        if not callable(method):
            method = getattr(backend, "list_available_providers", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="vision",
                reason="The selected vision capability backend does not expose available_providers(task=...).",
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        out = method(task=task)
        if not isinstance(out, dict):
            raise CapabilityUnavailableError(
                capability="vision",
                reason="The selected vision capability backend returned a non-object provider availability payload.",
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return dict(out)

    def i2i(self, prompt: str, image: Any, **kwargs: Any) -> Any:
        return self._registry.get_vision().i2i(prompt, image, **kwargs)

    def t2i_batch(self, prompt: str, **kwargs: Any) -> Any:
        backend = self._registry.get_vision()
        method = getattr(backend, "t2i_batch", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="vision",
                reason="The selected vision capability backend does not expose t2i_batch(...).",
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return method(prompt, **kwargs)

    def i2i_batch(self, prompt: str, image: Any, **kwargs: Any) -> Any:
        backend = self._registry.get_vision()
        method = getattr(backend, "i2i_batch", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="vision",
                reason="The selected vision capability backend does not expose i2i_batch(...).",
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return method(prompt, image, **kwargs)

    def t2v(self, prompt: str, **kwargs: Any) -> Any:
        return self._registry.get_vision().t2v(prompt, **kwargs)

    def t2v_batch(self, prompt: str, **kwargs: Any) -> Any:
        backend = self._registry.get_vision()
        method = getattr(backend, "t2v_batch", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="vision",
                reason="The selected vision capability backend does not expose t2v_batch(...).",
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return method(prompt, **kwargs)

    def i2v(self, image: Any, **kwargs: Any) -> Any:
        return self._registry.get_vision().i2v(image, **kwargs)

    def i2v_batch(self, image: Any, **kwargs: Any) -> Any:
        backend = self._registry.get_vision()
        method = getattr(backend, "i2v_batch", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="vision",
                reason="The selected vision capability backend does not expose i2v_batch(...).",
                install_hint=self._registry._default_install_hint("vision"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return method(image, **kwargs)


class _MusicFacade:
    def __init__(self, registry: CapabilityRegistry) -> None:
        self._registry = registry

    @property
    def backend_id(self) -> Optional[str]:
        try:
            return str(getattr(self._registry.get_music(), "backend_id"))
        except Exception:
            return None

    def available_providers(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._registry.available_providers("music", task=task)

    def list_models(
        self,
        *,
        task: Optional[str] = None,
        provider: Optional[str] = None,
        provider_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self._registry.list_models("music", task=task, provider=provider, provider_id=provider_id)

    def list_provider_models(
        self,
        *,
        task: Optional[str] = None,
        provider: Optional[str] = None,
        provider_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self.list_models(task=task, provider=provider, provider_id=provider_id)

    def list_operations(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._registry.list_operations("music", task=task)

    def provider_details(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        """Every known music provider with whether and why it is usable.

        `available_providers` answers "what can run now"; this answers "what
        else exists and what is missing" — a rejected API key, an uninstalled
        extra, or weights not downloaded — so an empty provider list is never
        a dead end. The backend is the authority on the record shape
        (abstractmusic >= 0.1.14: `usable`, `metadata.reason`,
        `metadata.cached_models`); core passes its records through untouched
        rather than normalizing fields away.
        """
        out: List[Dict[str, Any]] = []
        seen = set()
        for index, backend in enumerate(self._registry._discovery_backends("music")):
            if index and not callable(getattr(backend, "provider_details", None)):
                continue  # optional by duck typing for every backend but the selected one
            for record in self._provider_details_from_backend(backend, task=task):
                key = (record.get("backend_id") or getattr(backend, "backend_id", None), record.get("provider_id"))
                if key not in seen:
                    seen.add(key)
                    out.append(record)
        return out

    def _provider_details_from_backend(self, backend: Any, *, task: Optional[str]) -> List[Dict[str, Any]]:
        method = getattr(backend, "provider_details", None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="music",
                reason=(
                    "The selected music capability backend does not expose "
                    "provider_details(task=...). abstractmusic >= 0.1.14 implements it."
                ),
                install_hint=self._registry._default_install_hint("music"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        raw = _call_capability_discovery_method(method, task=task)
        # Accept the same payload shapes the sibling discovery routes accept
        # ({"providers": [...]} wrappers included) instead of silently
        # answering [] for them; non-record entries are dropped. Copies are
        # per-read: top level plus the metadata dict (the mutation surface
        # consumers actually touch), mirroring _normalize_provider_records.
        out: List[Dict[str, Any]] = []
        for item in _list_from_payload(raw):
            if not isinstance(item, Mapping):
                continue
            record = dict(item)
            if isinstance(record.get("metadata"), Mapping):
                record["metadata"] = dict(record["metadata"])
            out.append(record)
        return out

    def capability_catalog(self, *, task: Optional[str] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "capability": "music",
            "backend_id": self.backend_id,
            "task": task,
            "providers": self.available_providers(task=task),
            "models": self.list_models(task=task),
            "operations": self.list_operations(task=task),
        }
        # Optional-by-duck-typing: when the backend cannot answer, OMIT the key
        # rather than publish [] — "we never asked" and "there are no known
        # providers" are different facts. One backend fetch serves both the
        # presence check and the call, so a concurrent preferred-backend switch
        # cannot turn this optional key into a raise.
        backend = self._registry._discovery_backends("music")[0]
        if callable(getattr(backend, "provider_details", None)):
            out["provider_details"] = self.provider_details(task=task)
        problem = self._registry.selection_problem("music")
        if problem:
            out["selection_error"] = problem
        return out

    def _route(self, kwargs: Mapping[str, Any]) -> Tuple[Any, str, Optional[str], Dict[str, Any]]:
        """`(backend, backend_id, named_backend_id, call_kwargs)` for one music call.

        Order (`CapabilityRegistry.select_backend_id`): the call's `provider` /
        `backend` (synonyms: a registered id or short name; two that disagree are
        refused); else the call's `model` (`model` / `model_id` / `music_model_id`),
        which selects the backend that declares it; else the host's preference; else
        the host's `music_model_id`; else the stored route the call inherited
        (`_route_provider` / `_route_model`, set by `generate(output=...)`); else the
        highest priority. A selector that is not a non-blank string is refused.
        """
        def refuse(value: Any, message: str, source: str) -> None:
            error = _form_refusal("music", value, message, named_by=NAMED_BY_REQUEST, named_by_source=source)
            raise error from error.__cause__

        if kwargs.get("music_backend") not in (None, ""):
            refuse(
                kwargs["music_backend"],
                "`music_backend` is the host's configuration key, not a request selector: name the "
                "request's backend with `provider` (or its synonym `backend`).",
                "music_backend",
            )
        unread = [k for k in ("backend_id", "provider_id", "engine") if kwargs.get(k) not in (None, "")]
        if unread:
            refuse(
                kwargs[unread[0]],
                f"Unknown selector keyword(s) {', '.join(unread)}: name the backend with `provider` (or `backend`).",
                unread[0],
            )
        named: Dict[str, str] = {}
        for key in ("provider", "backend"):
            value = kwargs.get(key)
            if value is None or value == "":
                continue  # not named (as on the server, where an empty field is absent)
            if not isinstance(value, str) or not value.strip():
                refuse(value, f"Music `{key}` must be a backend id or short name (a non-blank string); got {type(value).__name__} {value!r}.", key)
            named[key] = self._registry.resolve_backend_id("music", value, named_by_source=key)
        if len(set(named.values())) > 1:
            refuse(
                kwargs.get("backend"),
                "The request names two music backends: "
                + " and ".join(f"{key}={kwargs.get(key)!r} ({bid})" for key, bid in named.items())
                + ". Name one.",
                "provider/backend",
            )
        named_backend_id = next(iter(named.values()), None)
        model = None
        for key in ("model", "model_id", "music_model_id"):
            value = kwargs.get(key)
            if value is None or value == "":
                continue
            if not isinstance(value, str) or not value.strip():
                refuse(value, f"Music `{key}` must be a model id (a non-blank string); got {type(value).__name__} {value!r}.", key)
            model = model or value.strip()
        # What a stored `output.music` route supplied (not the request): it applies only
        # to what the request and the host leave unnamed (`select_backend_id`).
        route_backend = kwargs.get("_route_provider")
        route_model = kwargs.get("_route_model")
        backend_id = self._registry.select_backend_id(
            "music", backend=named_backend_id, model=model, route_backend=route_backend, route_model=route_model
        )
        backend = self._registry._get_instance_for_backend_id("music", backend_id)

        # Routing-only selectors never reach the backend call.
        call_kwargs = {
            k: v for k, v in kwargs.items() if k not in ("provider", "backend", "music_backend", "_route_provider", "_route_model")
        }
        if model is None and isinstance(route_model, str) and route_model.strip():
            # The route's model goes along only to the backend it belongs to: the route's own
            # backend (or any, for a route naming no backend), and never one another
            # registered backend declares it for.
            route_bid = self._registry._quiet_resolve("music", route_backend) if route_backend else None
            declarations = self._registry.declared_models("music")
            declaring = backends_declaring_model(route_model, {b: e["models"] for b, e in declarations.items()})
            if (route_bid in (None, backend_id)) and (not declaring or backend_id in declaring):
                call_kwargs["model"] = route_model.strip()
        return backend, backend_id, named_backend_id, call_kwargs

    def t2m(self, prompt: str, **kwargs: Any) -> Any:
        """The plugin's `t2m`, on the backend the call selects (`_route`)."""
        backend, _backend_id, _named, call_kwargs = self._route(kwargs)
        return backend.t2m(prompt, **call_kwargs)

    def generate(self, prompt: str, *, task: Optional[str] = None, **kwargs: Any) -> Any:
        """Generate music/audio through the selected music capability backend.

        `t2m(...)` remains the minimal plugin contract. This alias gives Python
        callers the same `generate(...)` shape used by other Core surfaces while
        keeping backend implementations modality-specific.
        """
        normalized_task = str(task or kwargs.pop("operation", "") or "text_to_music").strip().lower()
        normalized_task = normalized_task.replace("-", "_")
        if normalized_task in {"", "music", "song", "t2m"}:
            normalized_task = "text_to_music"
        if normalized_task not in {"text_to_music", "music_generation", "lyrics_to_music", "text_to_audio"}:
            raise CapabilityUnavailableError(
                capability="music",
                reason=f"Unsupported music generation task: {normalized_task!r}.",
                install_hint=self._registry._default_install_hint("music"),
                details={"backend_id": self.backend_id, "task": normalized_task},
            )

        # Request-scoped backend selection (`_route`): `provider` / `backend`
        # name the backend (a registered id or short name), else the host's
        # preference, else the one backend that declares the request's model
        # (then the host's `music_model_id`), else the highest priority. A
        # selector or a model that selects nothing is an error, never another
        # backend.
        backend, target_backend_id, requested_backend_id, call_kwargs = self._route(kwargs)

        # A model another registered backend declares was refused by `select_backend_id`.
        model_id = call_kwargs.get("model") or call_kwargs.get("model_id") or call_kwargs.get("music_model_id")

        method = getattr(backend, "generate", None)
        if callable(method):
            out = method(prompt, task=normalized_task, **call_kwargs)
        else:
            out = backend.t2m(prompt, **call_kwargs)

        if requested_backend_id is None and not model_id and not kwargs.get("_route_provider"):
            # Nothing named: the default backend ran, and the result is the backend's own,
            # unchanged (bytes keep their `.metadata`; an artifact ref keeps its own).
            return out
        return _report_music_result(out, target_backend_id)


def _report_music_result(out: Any, backend_id: str) -> Any:
    """A music backend's result, reporting the backend that RAN (`backend_id`) and keeping
    what the backend says about the run.

    A dict (an artifact ref the plugin stored, or a payload) gets `backend_id` when it has
    none. Bytes become `{"data", "backend_id", "metadata", "mime_type"}`: a plugin's bytes
    may carry `.metadata` (AbstractMusic: `model_id`, `model_id_source`, `backend`,
    `runtime`, `settings_sources`) and `.mime_type`, which a bare wrapper used to drop.
    """
    if isinstance(out, dict):
        out = dict(out)
        out.setdefault("backend_id", backend_id)
        return out
    wrapped: Dict[str, Any] = {"data": out, "backend_id": backend_id}
    metadata = getattr(out, "metadata", None)
    if isinstance(metadata, Mapping):
        wrapped["metadata"] = dict(metadata)
    mime_type = getattr(out, "mime_type", None)
    if isinstance(mime_type, str) and mime_type.strip():
        wrapped["mime_type"] = mime_type.strip()
    return wrapped


class _Scene3dFacade:
    def __init__(self, registry: CapabilityRegistry) -> None:
        self._registry = registry

    @property
    def backend_id(self) -> Optional[str]:
        try:
            return str(getattr(self._registry.get_scene3d(), "backend_id"))
        except Exception:
            return None

    def available_providers(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._registry.available_providers("scene3d", task=task)

    def list_models(
        self,
        *,
        task: Optional[str] = None,
        provider: Optional[str] = None,
        provider_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self._registry.list_models("scene3d", task=task, provider=provider, provider_id=provider_id)

    def list_provider_models(
        self,
        *,
        task: Optional[str] = None,
        provider: Optional[str] = None,
        provider_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self.list_models(task=task, provider=provider, provider_id=provider_id)

    def list_operations(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._registry.list_operations("scene3d", task=task)

    def capability_catalog(self, *, task: Optional[str] = None) -> Dict[str, Any]:
        return {
            "capability": "scene3d",
            "backend_id": self.backend_id,
            "task": task,
            "providers": self.available_providers(task=task),
            "models": self.list_models(task=task),
            "operations": self.list_operations(task=task),
        }

    def load_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return _call_residency_mapping_method(
            self._registry.get_scene3d(),
            "scene3d",
            ("load_resident_model", "load_model"),
            request,
            install_hint=self._registry._default_install_hint("scene3d"),
        )

    def list_loaded_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        return _call_residency_list_method(
            self._registry.get_scene3d(),
            "scene3d",
            ("list_loaded_models", "list_resident_models"),
            filters,
            install_hint=self._registry._default_install_hint("scene3d"),
        )

    def list_resident_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        return _call_residency_list_method(
            self._registry.get_scene3d(),
            "scene3d",
            ("list_resident_models",),
            filters,
            install_hint=self._registry._default_install_hint("scene3d"),
        )

    def unload_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return _call_residency_mapping_method(
            self._registry.get_scene3d(),
            "scene3d",
            ("unload_resident_model", "unload_model"),
            request,
            install_hint=self._registry._default_install_hint("scene3d"),
        )

    def t23d(self, prompt: str, **kwargs: Any) -> Any:
        return self.generate(prompt, task="text_to_scene3d", **kwargs)

    def i23d(self, image: Any, *, prompt: Optional[str] = None, **kwargs: Any) -> Any:
        call_kwargs = dict(kwargs)
        call_kwargs["image"] = image
        return self.generate(str(prompt or ""), task="image_to_scene3d", **call_kwargs)

    def generate(self, prompt: str = "", *, task: Optional[str] = None, **kwargs: Any) -> Any:
        normalized_task = str(task or kwargs.pop("operation", "") or "text_to_scene3d").strip().lower()
        normalized_task = normalized_task.replace("-", "_")
        if normalized_task in {"", "scene3d", "t23d", "text2scene3d"}:
            normalized_task = "text_to_scene3d"
        if normalized_task in {"i23d", "image2scene3d", "image_to_3d", "image_to_scene"}:
            normalized_task = "image_to_scene3d"
        if normalized_task not in {"text_to_scene3d", "image_to_scene3d", "scene3d_generation"}:
            raise CapabilityUnavailableError(
                capability="scene3d",
                reason=f"Unsupported scene3d generation task: {normalized_task!r}.",
                install_hint=self._registry._default_install_hint("scene3d"),
                details={"backend_id": self.backend_id, "task": normalized_task},
            )

        # `provider` resolves against the REGISTERED scene3d backends (full id,
        # short name, or an alias whose target is registered); one that selects
        # none is an error, never another backend. Order (`select_backend_id`):
        # the call's `provider`, else the host's preference, else the stored route
        # the call inherited (`_route_provider`), else the highest priority.
        provider_selector = kwargs.get("provider")
        raw_backend = kwargs.get("backend")
        raw_scene3d_backend = kwargs.get("scene3d_backend")
        def refuse(value: Any, message: str, source: str) -> None:
            error = _form_refusal("scene3d", value, message, named_by=NAMED_BY_REQUEST, named_by_source=source)
            raise error from error.__cause__

        if raw_backend not in (None, "") or raw_scene3d_backend not in (None, ""):
            refuse(
                raw_backend if raw_backend not in (None, "") else raw_scene3d_backend,
                "Scene3D request routing uses `provider` as the backend selector; `backend` and `scene3d_backend` are not supported.",
                "backend" if raw_backend not in (None, "") else "scene3d_backend",
            )
        if provider_selector == "":
            provider_selector = None  # not named
        if provider_selector is not None and not (isinstance(provider_selector, str) and provider_selector.strip()):
            refuse(
                provider_selector,
                f"Scene3D `provider` must be a backend id or short name (a non-blank string); got {type(provider_selector).__name__} {provider_selector!r}.",
                "provider",
            )
        route_provider = kwargs.get("_route_provider")
        route_model = kwargs.get("_route_model")
        backend_id = self._registry.select_backend_id("scene3d", backend=provider_selector, route_backend=route_provider)
        requested_backend_id: Optional[str] = backend_id if provider_selector is not None else None
        backend = self._registry._get_instance_for_backend_id("scene3d", backend_id)

        call_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("provider", "backend", "scene3d_backend", "_route_provider", "_route_model")
        }
        if "model" not in call_kwargs and isinstance(route_model, str) and route_model.strip():
            # The route's model goes along only to the route's own backend.
            route_bid = self._registry._quiet_resolve("scene3d", route_provider) if route_provider else None
            if route_bid in (None, backend_id):
                call_kwargs["model"] = route_model.strip()

        method = getattr(backend, "generate", None)
        if callable(method):
            out = method(prompt, task=normalized_task, **call_kwargs)
        elif normalized_task == "image_to_scene3d":
            image = call_kwargs.pop("image", None)
            if image is None:
                raise CapabilityUnavailableError(
                    capability="scene3d",
                    reason="image_to_scene3d requires an `image` argument.",
                    install_hint=self._registry._default_install_hint("scene3d"),
                    details={"backend_id": self.backend_id},
                )
            out = backend.i23d(image, prompt=prompt or None, **call_kwargs)
        else:
            out = backend.t23d(prompt, **call_kwargs)

        if requested_backend_id is not None:
            if isinstance(out, dict):
                out = dict(out)
                out.setdefault("backend_id", requested_backend_id)
                out.setdefault("provider", requested_backend_id)
            else:
                out = {"data": out, "backend_id": requested_backend_id, "provider": requested_backend_id}
        return out


# --- camera (drafted by seat: camera; owner review: core — commons c3168) ---
class _CameraFacade:
    """Facade for the `camera` capability (real-camera piloting).

    Thin delegation to the selected camera backend: the backend already
    returns JSON-safe dicts and raises with user-actionable text, so the
    facade adds selection + honest absence errors only. Discovery methods
    ride the registry's generic normalizing routes (optional-by-duck-typing
    on the backend, per the c3168 minimal-required ruling).
    """

    _REQUIRED_OP_HINT = (
        "The selected camera capability backend does not expose {op}(...). "
        "abstractcamera >= 0.2 implements the full camera op set."
    )

    def __init__(self, registry: CapabilityRegistry) -> None:
        self._registry = registry

    @property
    def backend_id(self) -> Optional[str]:
        try:
            return str(getattr(self._registry.get_camera(), "backend_id"))
        except Exception:
            return None

    def _call(self, op: str, *args: Any, **kwargs: Any) -> Any:
        backend = self._registry.get_camera()
        method = getattr(backend, op, None)
        if not callable(method):
            raise CapabilityUnavailableError(
                capability="camera",
                reason=self._REQUIRED_OP_HINT.format(op=op),
                install_hint=self._registry._default_install_hint("camera"),
                details={"backend_id": getattr(backend, "backend_id", None)},
            )
        return method(*args, **kwargs)

    # -- discovery / lifecycle -------------------------------------------

    def list_cameras(self) -> List[Dict[str, Any]]:
        return list(self._call("list_cameras") or [])

    def open(self, camera_id: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return self._call("open", camera_id, **kwargs)

    def close(self, camera: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return self._call("close", camera, **kwargs)

    def close_all(self) -> Dict[str, Any]:
        return self._call("close_all")

    def status(self, camera: Optional[str] = None) -> Dict[str, Any]:
        return self._call("status", camera)

    # -- capture -----------------------------------------------------------

    def capture_photo(self, camera: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return self._call("capture_photo", camera, **kwargs)

    def capture_video(self, duration_s: float, camera: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return self._call("capture_video", duration_s, camera, **kwargs)

    def stop_recording(self, camera: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return self._call("stop_recording", camera, **kwargs)

    def preview_frame(self, camera: Optional[str] = None, **kwargs: Any) -> Any:
        return self._call("preview_frame", camera, **kwargs)

    # -- detection -----------------------------------------------------------

    def start_detection(self, camera: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return self._call("start_detection", camera, **kwargs)

    def stop_detection(self, camera: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return self._call("stop_detection", camera, **kwargs)

    def detection_events(self, camera: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return self._call("detection_events", camera, **kwargs)

    # -- catalog (generic normalizing routes) --------------------------------

    def available_providers(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._registry.available_providers("camera", task=task)

    def list_models(
        self,
        *,
        task: Optional[str] = None,
        provider: Optional[str] = None,
        provider_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self._registry.list_models("camera", task=task, provider=provider, provider_id=provider_id)

    def list_operations(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._registry.list_operations("camera", task=task)

    def capability_catalog(self, *, task: Optional[str] = None) -> Dict[str, Any]:
        return {
            "capability": "camera",
            "backend_id": self.backend_id,
            "task": task,
            "providers": self.available_providers(task=task),
            "models": self.list_models(task=task),
            "operations": self.list_operations(task=task),
        }
