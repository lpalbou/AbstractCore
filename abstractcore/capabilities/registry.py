from __future__ import annotations

from dataclasses import dataclass, replace as _dataclass_replace
import importlib
import inspect
import re
import threading
import weakref
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple, TypeVar

from .backend_selectors import (
    NAMED_BY_HOST,
    NAMED_BY_REQUEST,
    NAMED_BY_STORED_ROUTE,
    BackendSelectorError,
    ModelSelectorError,
    backends_declaring_model,
    normalize_model_id,
    refusal_attributes,
    resolve_backend_selector,
    selection_refusal,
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

# Every registry alive in this process: what a backend holds loaded is asked of the backend
# instances they built (`loaded_models_in_process`), never tracked a second way.
_LIVE_REGISTRIES: "weakref.WeakSet[CapabilityRegistry]" = weakref.WeakSet()


def loaded_models_in_process(capability: str, backend_id: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """`(records, errors)`: the residency records (`list_loaded_models`) of backend `backend_id`
    in every registry alive in this process that built it (a registry that never built it holds
    nothing), and the errors of the listings that failed: a failed listing is an UNKNOWN state,
    never "nothing loaded"."""
    out: List[Dict[str, Any]] = []
    errors: List[str] = []
    for registry in list(_LIVE_REGISTRIES):
        backend = registry._instances.get((str(capability), str(backend_id)))
        lister = getattr(backend, "list_loaded_models", None) if backend is not None else None
        if not callable(lister):
            continue
        try:
            out.extend(dict(r) for r in lister({}) or [] if isinstance(r, dict))
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    return out, errors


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


class BackendSelection(NamedTuple):
    """What `CapabilityRegistry.select` decided for one call: the backend that serves it,
    the model to hand it (None: the backend's own default) and the level whose name decided
    the backend (`NAMED_BY_REQUEST`, `NAMED_BY_HOST`, `NAMED_BY_STORED_ROUTE`; None: nothing
    named one, the highest priority was taken)."""

    backend_id: str
    model: Optional[str]
    named_by: Optional[str] = None


def _preferences(value: Any, argument: str) -> Dict[str, Any]:
    """`{capability: selector}` as given (None and "" mean "no preference"); checked against
    what is registered, and by type, when a capability is used (`select`)."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise selection_refusal(
            "unknown",
            f"{argument} must be a mapping {{capability: backend}}, got {type(value).__name__}.",
            named_by=NAMED_BY_HOST,
            named_by_source=argument,
        )
    return {k: v for k, v in value.items() if v is not None and v != ""}


def _blank_to_none(value: Any) -> Any:
    """None for a value that names nothing (None or a blank string); anything else as given
    (a non-string is refused by `select`, by name)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return value.strip() if isinstance(value, str) else value


_DOWNLOAD_FIELDS = ("repo_id", "allow_patterns", "revision", "size_bytes", "requires")
_REQUIRED_REPO_FIELDS = ("repo_id", "allow_patterns", "revision", "size_bytes")
_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,254}$")


def _download_part(where: str, part: Any, fields: Tuple[str, ...], default_repo: Optional[str]) -> Dict[str, Any]:
    """One validated repository of a download: every field checked, an unknown one refused."""
    if not isinstance(part, Mapping):
        raise ValueError(f"{where}: a download is a mapping with {', '.join(fields)}; got {part!r}.")
    unknown = sorted(str(k) for k in part if k not in fields)
    if unknown:
        raise ValueError(f"{where}: unknown field(s) {', '.join(unknown)} (fields: {', '.join(fields)}).")
    repo = part.get("repo_id", default_repo)
    try:
        from huggingface_hub.utils import validate_repo_id

        if not isinstance(repo, str):
            raise ValueError(f"not a string: {repo!r}")
        validate_repo_id(repo)  # Hugging Face's own rule: no "..", no "?", no whitespace, at most one "/"
    except Exception as e:
        raise ValueError(f"{where}: repo_id {repo!r} is not a Hugging Face repository id ({e}).") from None
    patterns = part.get("allow_patterns")
    if patterns is not None:
        if isinstance(patterns, (str, bytes)) or not hasattr(patterns, "__iter__"):
            raise ValueError(f"{where}: allow_patterns must be a list of file patterns or None, got {patterns!r}.")
        patterns = list(patterns)
        if not patterns or not all(isinstance(p, str) and p.strip() for p in patterns):
            raise ValueError(f"{where}: allow_patterns must be non-blank strings (None: the whole repository), got {patterns!r}.")
        patterns = [p.strip() for p in patterns]
        bad = [p for p in patterns if p.startswith("/") or "\\" in p or ".." in p.split("/") or any(ord(c) < 32 for c in p)]
        if bad:
            raise ValueError(f"{where}: allow_patterns are file patterns inside the repository; refused: {bad!r}.")
    revision = part.get("revision")
    if revision is not None and not (isinstance(revision, str) and _REVISION_RE.match(revision) and ".." not in revision):
        raise ValueError(f"{where}: revision must be a branch, tag or commit name (letters, digits, . _ - /) or None, got {revision!r}.")
    size = part.get("size_bytes")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size <= 0):
        raise ValueError(f"{where}: size_bytes must be a positive integer or None, got {size!r}.")
    return {"repo_id": repo, "allow_patterns": patterns, "revision": revision, "size_bytes": size}


def _download_plan(where: str, model: str, download: Any) -> Dict[str, Any]:
    """A model's validated download (`declare_models`): its repository (`repo_id` defaults to
    the model id) and the other repositories it requires (`requires`), each validated."""
    plan = _download_part(where, download, _DOWNLOAD_FIELDS, model)
    requires = download.get("requires") if isinstance(download, Mapping) else None
    if requires is not None and (isinstance(requires, (str, bytes, Mapping)) or not hasattr(requires, "__iter__")):
        raise ValueError(f"{where}: requires must be a list of repositories, got {requires!r}.")
    plan["requires"] = [
        _download_part(f"{where}.requires[{i}]", item, _REQUIRED_REPO_FIELDS, None) for i, item in enumerate(requires or [])
    ]
    return plan


def _copy_plan(plan: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(plan)
    if out.get("allow_patterns") is not None:
        out["allow_patterns"] = list(out["allow_patterns"])
    if "requires" in out:
        out["requires"] = [_copy_plan(r) for r in out.get("requires") or []]
    return out


class CapabilityRegistry:
    """Host/session-scoped capability registry.

    Plugins register capability backends via `register_*_backend(...)` and declare the
    models each runs (`declare_models`). ONE method decides the backend and the model of
    every call (`select`): what the request names, then what the host was constructed
    with, then a stored route, then the highest priority; a name that selects nothing at
    the level that decides is refused (`backend_selectors.selection_refusal`), never
    replaced by another backend.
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
        self._preferred_backends: Dict[str, Any] = _preferences(preferred_backends, "preferred_backends")
        # capability -> where its preference came from ("music_backend", "the AbstractCore config ..."),
        # named in the error when the preference selects no registered backend.
        self._preference_sources: Dict[str, str] = {}
        if isinstance(preferred_backend_sources, dict):
            self._preference_sources = {
                str(k): str(v) for k, v in preferred_backend_sources.items() if str(k) and str(v)
            }
        # capability -> model id that selects its backend when no backend is stated.
        self._preferred_models: Dict[str, Any] = _preferences(preferred_models, "preferred_models")
        self._preferred_model_sources: Dict[str, str] = {}
        if isinstance(preferred_model_sources, dict):
            self._preferred_model_sources = {
                str(k): str(v) for k, v in preferred_model_sources.items() if str(k) and str(v)
            }
        # capability -> backend_id -> {"models": [...], "remote": bool|None}: what a plugin
        # declared at registration (`declare_models`). No declaration: never selected by a model.
        self._declarations: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # (capability, backend_id) -> the entry point that registered it (None: registered
        # directly): discovery asks one backend per registering plugin.
        self._registered_by: Dict[Tuple[str, str], Optional[str]] = {}
        self._registering_plugin: Optional[str] = None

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
        _LIVE_REGISTRIES.add(self)

    @property
    def host_context(self) -> CapabilityHostContext:
        if self._host_context is None:
            self._host_context = DefaultCapabilityHostContext(self._owner)
        return self._host_context

    def set_preferred_backend(self, capability: str, backend_id: Any, *, source: Optional[str] = None) -> None:
        """State the host's backend for `capability` (a registered id or short name); None or
        "" removes it. Checked when the capability is next used (`select`): one that names
        no registered backend, or is not a string, is refused there with `source`."""
        self._set_preference(self._preferred_backends, self._preference_sources, capability, backend_id, source)

    def set_preferred_model(self, capability: str, model_id: Any, *, source: Optional[str] = None) -> None:
        """State the host's model for `capability` (`music_model_id`); None or "" removes it."""
        self._set_preference(self._preferred_models, self._preferred_model_sources, capability, model_id, source)

    @staticmethod
    def _set_preference(values: Dict[str, Any], sources: Dict[str, str], capability: Any, value: Any, source: Any) -> None:
        cap = str(capability)
        if value is None or value == "":
            values.pop(cap, None)
            sources.pop(cap, None)
            return
        values[cap] = value
        if isinstance(source, str) and source.strip():
            sources[cap] = source.strip()
        else:
            sources.pop(cap, None)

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
            finally:
                # Error paths mark loaded too — a failed load is recorded
                # in _plugin_errors and never retried (unchanged semantics
                # from the early-set design).
                self._plugins_load_in_progress = False
                self._plugins_loaded = True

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
        if bid in (self._registrations.get(cap) or {}) and self._registered_by.get((cap, bid)) != self._registering_plugin:
            raise ValueError(
                f"register_backend: {cap!r} backend {bid!r} is registered by "
                f"{self._registered_by.get((cap, bid)) or 'the host'}; another plugin cannot replace it."
            )
        self._registrations.setdefault(cap, {})[bid] = _BackendRegistration(info=info, factory=factory)
        self._registered_by[(cap, bid)] = self._registering_plugin

    def declare_models(self, capability: str, backend_id: str, models: Any, *, remote: Optional[bool] = None) -> None:
        """Declare, at registration, the models a registered backend runs (a plugin calls
        it from `register(registry)` right after `register_*_backend`).

        `models` is an iterable of model ids, or a mapping `{model_id: None | {"download":
        {...}}}` that also states what an EXPLICIT download of a model fetches: `repo_id`
        (default: the model id; Hugging Face's repo-id rule), `allow_patterns` (None: the whole
        repository), `revision` (None: the default branch), `size_bytes` (approximate), and
        `requires`: other repositories the model needs at load (`[{repo_id, allow_patterns,
        revision, size_bytes}]`), fetched by the same download. Weights not downloaded yet
        are declared too: such a model still selects its backend, which then reports the
        missing weights. `remote` says whether the backend is a remote service. Routing by
        model reads only declarations: it builds no backend but the selected one and opens no
        connection. A backend that runs any checkpoint it is given declares an empty list (a
        model alone never selects it, and it receives any model it is sent); a backend that
        declares nothing is never selected by a model. Declaring again replaces. Refused
        (`ValueError`, nothing stored): a backend that is not registered, or that another
        plugin registered; a malformed id, download or field.
        """
        cap = str(capability or "").strip()
        bid = str(backend_id or "").strip()
        if bid not in (self._registrations.get(cap) or {}):
            raise ValueError(f"declare_models: {cap!r} backend {bid!r} is not registered; register it first.")
        owner = self._registered_by.get((cap, bid))
        if owner != self._registering_plugin:
            raise ValueError(
                f"declare_models({cap!r}, {bid!r}): only the plugin that registered this backend "
                f"({owner or 'the host'}) declares its models; refused from {self._registering_plugin or 'the host'}."
            )
        if isinstance(models, (str, bytes)) or not hasattr(models, "__iter__"):
            raise ValueError(f"declare_models({cap!r}, {bid!r}): models must be an iterable of model ids, got {models!r}.")
        entries = list(models.items()) if isinstance(models, Mapping) else [(m, None) for m in models]
        ids: List[str] = []
        downloads: Dict[str, Dict[str, Any]] = {}
        for model, spec in entries:
            if not isinstance(model, str) or not model.strip():
                raise ValueError(f"declare_models({cap!r}, {bid!r}): every model id must be a non-blank string, got {model!r}.")
            model = model.strip()
            ids.append(model)
            if spec is None:
                continue
            where = f"declare_models({cap!r}, {bid!r})[{model!r}]"
            if not isinstance(spec, Mapping) or set(spec) - {"download"}:
                raise ValueError(f"{where}: a model's entry is None or {{'download': {{...}}}}; got {spec!r}.")
            if spec.get("download") is not None:
                downloads[model] = _download_plan(f"{where}['download']", model, spec["download"])
        if remote is not None and not isinstance(remote, bool):
            raise ValueError(f"declare_models({cap!r}, {bid!r}): remote must be True, False or None, got {remote!r}.")
        self._declarations.setdefault(cap, {})[bid] = {"models": list(dict.fromkeys(ids)), "remote": remote, "downloads": downloads}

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

    def resolve_backend_id(
        self,
        capability: str,
        selector: Any,
        *,
        named_by: str = NAMED_BY_REQUEST,
        named_by_source: Optional[str] = None,
    ) -> str:
        """The registered backend id `selector` names for `capability`: an exact registered
        id, a full id or short name (`minimax-music3` for `abstractmusic:minimax-music3`) in
        any case and `_`/`-` spelling, or a capability alias whose target is registered.
        Anything else is a refusal listing the registered backends; nothing registered at all
        is "not installed" (no refusal attributes)."""
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        regs = self._registrations.get(cap) or {}
        if not regs:
            raise CapabilityUnavailableError(
                capability=cap or "unknown",
                reason=f"No backends registered (asked for {str(selector)!r}).",
                install_hint=self._default_install_hint(cap),
                details={"provider": str(selector)},
            )
        if not isinstance(selector, str) or not selector.strip():
            raise selection_refusal(
                cap,
                f"The {cap} backend named by {named_by_source or named_by} must be a backend id or short name "
                f"(a non-blank string); got {type(selector).__name__} {selector!r}.",
                named_by=named_by,
                named_by_source=named_by_source,
            )
        try:
            return resolve_backend_selector(
                cap, selector, list(regs), aliases=self._selector_aliases(cap), named_by=named_by, named_by_source=named_by_source
            )
        except BackendSelectorError as e:
            if named_by == NAMED_BY_HOST:
                lead = (
                    f"The preferred {cap} backend {selector!r} (set by {named_by_source or 'the host'}) does not select "
                    "a registered backend, and no other backend is used in its place."
                )
            elif named_by == NAMED_BY_STORED_ROUTE:
                lead = (
                    f"The configured output route for {cap} names backend {selector!r}, which selects no registered "
                    "backend, and no other backend is used in its place. Fix the route, or name the backend in the request."
                )
            else:
                lead = f"Unknown {cap} backend selector: {selector!r} (named by {named_by_source or 'the request'})."
            raise selection_refusal(
                cap,
                f"{lead} {e}",
                named_by=named_by,
                named_by_source=named_by_source,
                cause=e,
                details={"provider": selector, "registered_backends": list(e.registered), "candidates": list(e.candidates)},
            ) from e

    def declared_models(self, capability: str) -> Dict[str, Dict[str, Any]]:
        """`{backend_id: {"models": [...], "remote": bool | None, "downloads": {model_id:
        {"repo_id", "allow_patterns", "revision", "size_bytes", "requires": [...]}}}}`: what
        each registered backend of `capability` declared at registration (`declare_models`);
        `downloads` holds the models whose explicit download it stated. A backend that
        declared nothing is absent: a model never selects it."""
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        regs = self._registrations.get(cap) or {}
        return {
            bid: {
                "models": list(decl["models"]),
                "remote": decl["remote"],
                "downloads": {m: _copy_plan(p) for m, p in (decl.get("downloads") or {}).items()},
            }
            for bid, decl in (self._declarations.get(cap) or {}).items()
            if bid in regs
        }

    def _model_for(self, capability: str, backend_id: str, model: Any) -> Optional[str]:
        """The model id to hand `backend_id` for `model`, or None when it cannot run it: the
        backend's own spelling of a model it declares, or `model` itself when the backend's
        declaration is empty or absent (it runs any checkpoint it is given)."""
        if not (isinstance(model, str) and model.strip()):
            return None
        declared = (self._declarations.get(capability) or {}).get(backend_id)
        if not declared or not declared["models"]:
            return model.strip()
        wanted = normalize_model_id(model)
        return next((m for m in declared["models"] if normalize_model_id(m) == wanted), None)

    def _backend_for_model(
        self,
        cap: str,
        model: str,
        *,
        named_by: str,
        source: str,
        preferred: Any,
        route_backend: Any,
    ) -> str:
        """The backend a model selects: the ONE that declares it (case-insensitively); several
        -> the host's preference if it is one of them, else refused naming them; none -> the
        host's preference, else the route's backend, ONLY IF that backend's declaration is
        empty or absent (it runs any checkpoint), else refused naming the model."""
        declarations = self.declared_models(cap)
        declaring = backends_declaring_model(model, {b: d["models"] for b, d in declarations.items()})
        if len(declaring) == 1:
            return declaring[0]
        if declaring:
            if preferred is not None and self._resolve_stored(cap, preferred, NAMED_BY_HOST) in declaring:
                return self._resolve_stored(cap, preferred, NAMED_BY_HOST)
            cause = ModelSelectorError(
                capability=cap, model=model, candidates=declaring, named_by=named_by, named_by_source=source
            )
        else:
            for selector, level in ((preferred, NAMED_BY_HOST), (route_backend, NAMED_BY_STORED_ROUTE)):
                if selector is None:
                    continue
                bid = self._resolve_stored(cap, selector, level)
                if self._model_for(cap, bid, model) is not None:
                    return bid
                break  # the backend that decides does not run it
            cause = ModelSelectorError(
                capability=cap,
                model=model,
                declared={b: d["models"] for b, d in declarations.items()},
                named_by=named_by,
                named_by_source=source,
            )
        raise selection_refusal(
            cap,
            f"The {cap} model {model!r} (set by {source}) selects no single registered backend. {cause}",
            named_by=named_by,
            named_by_source=source,
            cause=cause,
            details={"model": model, "candidates": list(cause.candidates), "declared_models": dict(cause.declared)},
        ) from cause

    def _resolve_stored(self, cap: str, selector: Any, level: str) -> str:
        """A host preference or a stored route's backend, resolved (refused by name, with its
        level and source, when it selects nothing)."""
        if level == NAMED_BY_HOST:
            source = self._preference_sources.get(cap) or f"preferred_backends[{cap!r}]"
        else:
            source = f"output.{cap} route"
        return self.resolve_backend_id(cap, selector, named_by=level, named_by_source=source)

    def select(
        self,
        capability: str,
        *,
        backend: Any = None,
        model: Any = None,
        route_backend: Any = None,
        route_model: Any = None,
    ) -> BackendSelection:
        """THE decider: the backend that serves a call of `capability`, and the model to hand it.

        Levels, highest first: the REQUEST (`backend`, `model`), the HOST it was constructed
        with (`preferred_backends` / `music_backend` / `set_preferred_backend`, then
        `preferred_models` / `music_model_id`), a STORED route (`route_backend`,
        `route_model`: the `output.<modality>` route the call inherits), the highest
        priority. A lower level never overrides a higher one.

        Backend: the request's backend; else the request's model selects it
        (`_backend_for_model`); else the host's preference; else the host's model selects
        it; else the route's backend; else the route's model selects it; else the highest
        priority. A name at the deciding level that selects nothing is refused.

        Model: the model named at the level that selected the backend, which the backend must
        run (one it declares, or any when its declaration is empty or absent), else refused
        with that level; with none there, a model from a strictly lower level only when the
        backend DECLARES it (a backend that runs any checkpoint receives a model only from
        the level that selected it or from the request). A non-string or blank value at any
        level is refused.
        """
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        regs = self._registrations.get(cap) or {}
        if not regs:
            raise CapabilityUnavailableError(capability=cap, reason="No backends registered", install_hint=self._default_install_hint(cap))
        host_backend = self._preferred_backends.get(cap)
        host_model = self._preferred_models.get(cap)
        host_model_source = self._preferred_model_sources.get(cap) or f"preferred_models[{cap!r}]"
        for name, value, level, source in (
            ("backend", backend, NAMED_BY_REQUEST, "provider"),
            ("model", model, NAMED_BY_REQUEST, "model"),
            ("model", host_model, NAMED_BY_HOST, host_model_source),
            ("backend", route_backend, NAMED_BY_STORED_ROUTE, f"output.{cap} route"),
            ("model", route_model, NAMED_BY_STORED_ROUTE, f"output.{cap} route"),
        ):
            if value is not None and not (isinstance(value, str) and value.strip()):
                raise selection_refusal(
                    cap,
                    f"The {cap} {name} named by {source} must be a non-blank string; got {type(value).__name__} {value!r}.",
                    named_by=level,
                    named_by_source=source,
                )

        def same_level(bid: str, chosen_model: Any, level: str, source: str) -> Optional[str]:
            """The model named at the level that named the backend: the backend must run it."""
            if chosen_model is None:
                return None
            runs = self._model_for(cap, bid, chosen_model)
            if runs is None:
                declared = self.declared_models(cap)
                elsewhere = backends_declaring_model(chosen_model, {b: d["models"] for b, d in declared.items()})
                message = (
                    f"The {cap} backend {bid!r} named by {source} does not run model {chosen_model.strip()!r} "
                    f"(it declares: {', '.join(declared[bid]['models'])}"
                    + (f"; the model is declared by {', '.join(elsewhere)}" if elsewhere else "")
                    + "); no other backend is used in its place. Name a model it runs, or the backend that runs this one."
                )
                cause = ModelSelectorError(capability=cap, model=chosen_model.strip(), message=message, named_by=level, named_by_source=source)
                raise selection_refusal(cap, message, named_by=level, named_by_source=source, cause=cause) from cause
            return runs

        def declared_lower(bid: str, *lower_models: Any) -> Optional[str]:
            """A model from a strictly lower level: handed over only to a backend that DECLARES it."""
            declared = (self._declarations.get(cap) or {}).get(bid) or {}
            for candidate in lower_models:
                wanted = normalize_model_id(candidate)
                match = next((m for m in declared.get("models") or () if normalize_model_id(m) == wanted), None)
                if wanted and match:
                    return match
            return None

        if backend is not None:
            bid = self.resolve_backend_id(cap, backend, named_by_source="provider")
            if model is not None:
                return BackendSelection(bid, same_level(bid, model, NAMED_BY_REQUEST, "model"), NAMED_BY_REQUEST)
            return BackendSelection(bid, declared_lower(bid, host_model, route_model), NAMED_BY_REQUEST)
        if model is not None:
            bid = self._backend_for_model(
                cap, model.strip(), named_by=NAMED_BY_REQUEST, source="model", preferred=host_backend, route_backend=route_backend
            )
            return BackendSelection(bid, self._model_for(cap, bid, model), NAMED_BY_REQUEST)
        if host_backend is not None:
            bid = self._resolve_stored(cap, host_backend, NAMED_BY_HOST)
            if host_model is not None:
                return BackendSelection(bid, same_level(bid, host_model, NAMED_BY_HOST, host_model_source), NAMED_BY_HOST)
            return BackendSelection(bid, declared_lower(bid, route_model), NAMED_BY_HOST)
        if host_model is not None:
            bid = self._backend_for_model(
                cap, host_model.strip(), named_by=NAMED_BY_HOST, source=host_model_source, preferred=None, route_backend=route_backend
            )
            return BackendSelection(bid, self._model_for(cap, bid, host_model), NAMED_BY_HOST)
        if route_backend is not None:
            bid = self._resolve_stored(cap, route_backend, NAMED_BY_STORED_ROUTE)
            return BackendSelection(bid, same_level(bid, route_model, NAMED_BY_STORED_ROUTE, f"output.{cap} route"), NAMED_BY_STORED_ROUTE)
        if route_model is not None:
            bid = self._backend_for_model(
                cap, route_model.strip(), named_by=NAMED_BY_STORED_ROUTE, source=f"output.{cap} route", preferred=None, route_backend=None
            )
            return BackendSelection(bid, self._model_for(cap, bid, route_model), NAMED_BY_STORED_ROUTE)
        return BackendSelection(self.backend_ids_by_priority(cap)[0], None, None)

    def backend_ids_by_priority(self, capability: str) -> List[str]:
        """The registered backends of `capability`, highest priority first (ties by id): the
        order the priority default and discovery use."""
        self._ensure_plugins_loaded()
        regs = self._registrations.get(str(capability or "").strip()) or {}
        return sorted(regs, key=lambda b: (-int(regs[b].info.priority), b))

    def select_backend_id(self, capability: str, **selectors: Any) -> str:
        """`select(capability, **selectors).backend_id`."""
        return self.select(capability, **selectors).backend_id

    def selection_problem(self, capability: str) -> Optional[Dict[str, Any]]:
        """Why `capability` has no selected backend (a host preference or model, or the
        configured output route, that selects nothing; or a preference for a capability
        nothing registers), as data for discovery
        payloads: `{"capability", "message", "request_refused", "named_by",
        "named_by_source", ...details}`; None when one is selected. Discovery keeps answering
        with what is registered; only acting calls refuse."""
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        if not (self._registrations.get(cap) or {}):
            if cap in self._preferred_backends or cap in self._preferred_models:
                return {
                    "capability": cap,
                    "message": f"A preference is set for {cap!r}, which no plugin registers.",
                    "request_refused": True,
                    "named_by": NAMED_BY_HOST,
                    "named_by_source": self._preference_sources.get(cap),
                }
            return None
        try:
            # The configured output route too (music, scene3d): a stale route is reported here,
            # not only refused at generation.
            self._select_as_configured(cap)
        except CapabilityUnavailableError as e:
            return {"capability": cap, "message": str(e), **refusal_attributes(e), **dict(getattr(e, "details", None) or {})}
        return None

    def _select_as_configured(self, cap: str, *, backend: Any = None, model: Any = None) -> BackendSelection:
        """What a call naming `backend` / `model` (or nothing) gets on this host: the names
        given, then the host's preferences and the configured `output.<modality>` route its
        owner reads (music, scene3d), as `select`."""
        route = StoredRoute()
        reader = getattr(self._owner, "_stored_output_route", None)
        if callable(reader):
            from ..core.generate_contract import REGISTRY_ROUTED_MODALITIES

            if cap in REGISTRY_ROUTED_MODALITIES:
                route = reader({"modality": cap})
        return self.select(cap, backend=backend, model=model, route_backend=route.provider, route_model=route.model)

    def _select_backend_id(self, capability: str) -> str:
        """The backend a call that names nothing gets (`select`)."""
        return self.select(capability).backend_id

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

    def _discovery_backends(self, capability: str) -> List[Any]:
        """The backend instances whose discovery answers make up `capability`'s listing: the
        selected backend (the highest-priority one when the stated preference selects nothing:
        discovery lists what is registered and `selection_problem` reports the preference),
        then the highest-priority backend of every OTHER plugin that registered backends for
        the capability, so a second plugin's backends are listed and each plugin is asked
        once (a plugin's discovery answers for all its backends)."""
        self._ensure_plugins_loaded()
        cap = str(capability or "").strip()
        regs = self._registrations.get(cap) or {}
        ordered = self.backend_ids_by_priority(cap)
        try:
            first_id = self._select_as_configured(cap).backend_id
        except CapabilityUnavailableError:
            if not regs:
                raise
            first_id = ordered[0]

        def plugin(bid: str) -> Any:
            return self._registered_by.get((cap, bid)) or bid

        chosen = [first_id]
        covered = {plugin(first_id)}
        for bid in ordered:
            if plugin(bid) not in covered:
                covered.add(plugin(bid))
                chosen.append(bid)
        return [self._get_instance_for_backend_id(cap, bid) for bid in chosen]

    def discovery_task(self, capability: str, task: Any) -> Optional[str]:
        """The task a discovery call of `capability` filters by, in the backends' vocabulary.
        For music it is the request's name resolved exactly as a generation resolves it
        (`music_task_name`: the host's aliases, another name refused), so what discovery lists
        for a task is what a generation naming that task runs on."""
        if str(capability or "").strip() == "music":
            return music_task_name(task)
        return task

    def available_providers(self, capability: str, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        cap = str(capability or "").strip()
        task = self.discovery_task(cap, task)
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
        task = self.discovery_task(cap, task)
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
        """The operations of `capability`: the union, over EVERY registered backend in priority
        order (`backend_ids_by_priority`), of what each lists for `task` (`list_operations` or
        `get_capabilities`), one record per (backend, operation) with `backend_id` the backend
        that does it. A backend lists only what its own models do (AbstractMusic: a sound-effect
        backend lists `text_to_audio`, a song backend does not), so asking the selected backend
        alone answered `[]` for a task another registered backend does. A backend without a
        listing method lists nothing. Nothing registered is the capability's "not installed"."""
        cap = str(capability or "").strip()
        task = self.discovery_task(cap, task)
        ordered = self.backend_ids_by_priority(cap)
        if not ordered:
            raise CapabilityUnavailableError(capability=cap, reason="No backends registered", install_hint=self._default_install_hint(cap))
        out: List[Dict[str, Any]] = []
        seen = set()
        for bid in ordered:
            backend = self._get_instance_for_backend_id(cap, bid)
            method = getattr(backend, "list_operations", None)
            if not callable(method):
                method = getattr(backend, "get_capabilities", None)
            if not callable(method):
                continue
            raw = _call_capability_discovery_method(method, task=task, kind=task)
            for item in _normalize_operation_records(raw, capability=cap, task=task, backend_id=bid):
                key = (item.backend_id, item.operation_id)
                if key not in seen:
                    seen.add(key)
                    out.append(item.to_dict())
        return out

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
                    # As configured: the host's preferences AND the configured output route,
                    # so a stale route is reported here as by the other discovery payloads.
                    selected = self._select_as_configured(cap).backend_id
                except Exception as e:
                    # A preference or route that selects no registered backend: say so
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

        # A preference for a capability no plugin registers selects nothing (a typo such as
        # "Music", or a plugin that is not installed): reported, and refused when used.
        unused = sorted(
            str(cap) for cap in {*self._preferred_backends, *self._preferred_models} if not self._registrations.get(cap)
        )
        if unused:
            out["unused_preferences"] = unused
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
        meta = data.get("metadata") if isinstance(data.get("metadata"), Mapping) else {}

        def stated(name: str) -> Optional[bool]:
            """A listing flag the plugin states, on the record or in its metadata (bool only)."""
            value = data.get(name, meta.get(name))
            return value if isinstance(value, bool) else None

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
                usable=stated("usable"),
                cached=stated("cached"),
            )
        )
    return out


def _normalize_operation_records(
    raw: Any, *, capability: str, task: Optional[str], backend_id: Any = None
) -> List[CapabilityOperationInfo]:
    """`raw` (a backend's `list_operations` answer) as operation records; `backend_id` is the
    backend that answered, kept on each record that does not name its own (AbstractMusic
    names it in `metadata.backend_id`)."""
    out: List[CapabilityOperationInfo] = []
    for item in _list_from_payload(raw):
        if isinstance(item, CapabilityOperationInfo):
            out.append(item if item.backend_id is not None else _dataclass_replace(item, backend_id=str(backend_id or "") or None))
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
        meta = data.get("metadata") if isinstance(data.get("metadata"), Mapping) else {}
        out.append(
            CapabilityOperationInfo(
                operation_id=operation_id,
                capability=str(data.get("capability") or capability),
                task=str(data.get("task") or task or operation_id),
                backend_id=str(data.get("backend_id") or meta.get("backend_id") or backend_id or "") or None,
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

    # --- residency: the backend a request names (provider / model) or the configured one ---

    def _residency_target(self, request: Optional[Mapping[str, Any]]) -> Tuple[Any, Dict[str, Any]]:
        """The music backend instance a residency call is for, and the request to hand it.

        Selected by `select` like a generation (`provider` or `backend`, `model`, then the
        host and the configured route; a name that selects nothing is refused). The backend
        receives the request without the backend name (it is that backend) and with the model
        it declares under its own spelling."""
        payload = dict(request or {})
        # The one resolver of a request's backend names (as for a generation): `provider` and
        # `backend` that resolve to the same backend agree; two different ones are refused.
        backend = request_selectors(self._registry, "music", payload, synonyms=("provider", "backend"))
        payload.pop("provider", None)
        payload.pop("backend", None)
        model = _blank_to_none(payload.get("model"))
        selection = self._registry._select_as_configured("music", backend=backend, model=model)
        if selection.model is not None:
            payload["model"] = selection.model
        elif "model" in payload and model is None:
            payload.pop("model")
        return self._registry._get_instance_for_backend_id("music", selection.backend_id), payload

    def load_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        """Load (and keep resident) the model of the backend the request selects; the backend's
        record is returned as given (`error.code` `in_use` while a generation runs)."""
        backend, payload = self._residency_target(request)
        out = _call_residency_mapping_method(
            backend, "music", ("load_resident_model", "load_model"), payload,
            install_hint=self._registry._default_install_hint("music"),
        )
        wanted, got = payload.get("model"), out.get("model")
        if isinstance(wanted, str) and isinstance(got, str) and normalize_model_id(wanted) != normalize_model_id(got):
            # A backend that loaded another model than the one named: never reported as the load asked.
            raise CapabilityUnavailableError(
                capability="music",
                reason=(
                    f"The music backend {getattr(backend, 'backend_id', None)!r} was asked to load {wanted!r} and "
                    f"loaded {got!r}: it does not load the model a residency request names (upgrade its plugin)."
                ),
                details={"backend_id": getattr(backend, "backend_id", None), "model": wanted, "loaded_model": got},
            )
        return out

    def unload_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        """Unload the model of the backend the request selects; the backend's record is
        returned as given (`error.code` `in_use` while a generation runs on it). A request
        that names only a record's `load_id` (no `provider` / `backend` / `model`) is for the
        built backend that lists that load (each backend holds its own models); when none
        does, no backend is asked: the id is answered as not loaded (a backend's own record
        would name ITS model under the requested id)."""
        payload = dict(request or {})
        load_id = _blank_to_none(payload.get("load_id"))
        if load_id is not None and not _names_residency_target(payload):
            holder = self._backend_holding(str(load_id))
            if holder is None:
                return {
                    "load_id": str(load_id),
                    "task": None,
                    "provider": None,
                    "model": None,
                    "state": "not_loaded",
                    "resident": False,
                    "loaded": False,
                    "unloadable": False,
                    "error": None,
                }
            return _call_residency_mapping_method(
                holder, "music", ("unload_resident_model", "unload_model"), payload,
                install_hint=self._registry._default_install_hint("music"),
            )
        backend, payload = self._residency_target(request)
        return _call_residency_mapping_method(
            backend, "music", ("unload_resident_model", "unload_model"), payload,
            install_hint=self._registry._default_install_hint("music"),
        )

    def _backend_holding(self, load_id: str) -> Optional[Any]:
        """The built music backend whose loaded models include `load_id`, or None."""
        for backend in self._built_backends():
            if not callable(getattr(backend, "list_loaded_models", None)):
                continue
            records = _call_residency_list_method(
                backend, "music", ("list_loaded_models",), {"load_id": load_id},
                install_hint=self._registry._default_install_hint("music"),
            )
            if any(str(record.get("load_id") or "") == load_id for record in records):
                return backend
        return None

    def _built_backends(self) -> List[Any]:
        """The music backends built so far, by id (a backend never built holds nothing)."""
        reg = self._registry
        reg._ensure_plugins_loaded()
        return [inst for (cap, _bid), inst in sorted(reg._instances.items(), key=lambda kv: kv[0][1]) if cap == "music"]

    def list_loaded_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        """The models loaded by the music backends built so far (a backend never built has
        none; listing builds nothing). `provider` / `backend` / `model` in `filters` keep one
        backend (selected as above, an unknown name is refused) and its model."""
        return self._list_residency(filters, ("list_loaded_models", "list_resident_models"))

    def list_resident_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        return self._list_residency(filters, ("list_resident_models",))

    def _list_residency(self, filters: Optional[Mapping[str, Any]], methods: Tuple[str, ...]) -> List[Dict[str, Any]]:
        reg = self._registry
        wanted = dict(filters or {})
        if _names_residency_target(wanted):
            backend, payload = self._residency_target(wanted)
            built = [backend]
        else:
            payload = wanted
            built = self._built_backends()
        out: List[Dict[str, Any]] = []
        for backend in built:
            if not any(callable(getattr(backend, m, None)) for m in methods):
                continue  # a backend without residency has nothing resident
            out.extend(
                _call_residency_list_method(
                    backend, "music", methods, payload, install_hint=reg._default_install_hint("music")
                )
            )
        return out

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
        task = music_task_name(task)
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

    def _route(self, kwargs: Mapping[str, Any], stored_route: Any, task: Optional[str] = None) -> Tuple[Any, BackendSelection, Dict[str, Any]]:
        """`(backend, selection, call_kwargs)` for one music call (`CapabilityRegistry.select`),
        `task` the task the call names in the backends' vocabulary (None: none named).

        The request names its backend with `provider` or its synonym `backend` (two naming
        different backends are refused) and its model with `model` or its synonym `model_id`
        (two naming different models are refused); `stored_route` is the `output.music` route
        the call inherited (`StoredRoute`, passed by `generate(output=...)`). The host's own
        configuration keys (`music_model_id`, `music_duration_s`, any `music_*`) are refused
        as request fields, never forwarded. The backend is called with the selected model only
        (or none): no other selector or model reaches it.
        """
        selectors = request_selectors(self._registry, "music", kwargs, synonyms=("provider", "backend"))
        for key, value in kwargs.items():
            if isinstance(key, str) and key.startswith("music_") and key not in _ROUTING_KEYS and value not in (None, ""):
                field = "model" if key == "music_model_id" else key[len("music_"):]
                raise selection_refusal(
                    "music",
                    f"`{key}` is the host's configuration key, not a music request field: set it on the host "
                    f"(create_llm(..., {key}=...) or the server's capability config), or send the request field `{field}`.",
                    named_by=NAMED_BY_REQUEST,
                    named_by_source=key,
                )
        named_models = {key: kwargs[key] for key in _MODEL_KEYS if kwargs.get(key) not in (None, "")}
        if len({str(v) for v in named_models.values()}) > 1:
            raise selection_refusal(
                "music",
                "The request names two music models: "
                + " and ".join(f"{key}={value!r}" for key, value in named_models.items())
                + ". Name one.",
                named_by=NAMED_BY_REQUEST,
                named_by_source="/".join(named_models),
            )
        model = next(iter(named_models.values()), None)
        route = _stored_route(stored_route, "music")
        selection = self._registry.select("music", backend=selectors, model=model, route_backend=route.provider, route_model=route.model)
        backend = self._registry._get_instance_for_backend_id("music", selection.backend_id)
        if selection.named_by is None and task is not None:
            backend, selection = self._priority_default_for_task(task, backend, selection)
        call_kwargs = {k: v for k, v in kwargs.items() if k not in _ROUTING_KEYS and k not in _MODEL_KEYS}
        if selection.model:
            call_kwargs["model"] = selection.model
        return backend, selection, call_kwargs

    def t2m(self, prompt: str, *, stored_route: Any = None, **kwargs: Any) -> Any:
        """The plugin's `t2m` (its own result, unchanged), on the backend the call selects; a
        `task` is resolved as `generate` resolves it (`music_task_name`)."""
        task = music_task_name(kwargs.pop("task", None))
        backend, _selection, call_kwargs = self._route(kwargs, stored_route, task)
        if task is not None:
            call_kwargs["task"] = task
        return backend.t2m(prompt, **call_kwargs)

    def generate(self, prompt: str, *, task: Optional[str] = None, stored_route: Any = None, **kwargs: Any) -> Any:
        """Generate music/audio on the backend the call selects (`_route`).

        Returns `{"data" or the plugin's artifact ref, "backend_id", "metadata", "mime_type",
        "requested_model"}`: `backend_id` is the backend the registry selected (never what a
        plugin's result claims), `metadata` what the backend reported about the run, and
        `requested_model` the model it was handed (None: its own default).
        """
        # The task as named (`music_task_name`: the host's aliases resolved, another name refused);
        # none named: none is sent, and the backend runs its model's own task and reports it.
        operation = kwargs.pop("operation", None)
        normalized_task = music_task_name(task or operation)
        backend, selection, call_kwargs = self._route(kwargs, stored_route, normalized_task)
        method = getattr(backend, "generate", None)
        if callable(method):
            out = method(prompt, task=normalized_task, **call_kwargs)
        else:
            out = backend.t2m(prompt, **call_kwargs)
        return _report_music_result(out, selection)

    def _priority_default_for_task(self, task: str, backend: Any, selection: BackendSelection) -> Tuple[Any, BackendSelection]:
        """The priority default when the request names a task: the highest-priority backend
        that lists an operation for it (`list_operations(task=...)`), not the highest priority
        regardless (a sound effect with nothing named goes to a sound-effect backend, not to
        a song model that refuses it); none lists it -> refused naming the task. A backend
        that does not list its operations is taken at its word and used. A backend NAMED at
        any level is never set aside here: it runs the task or refuses it itself."""
        if _lists_task(backend, task) is not False:
            return backend, selection
        for bid in self._registry.backend_ids_by_priority("music"):
            if bid == selection.backend_id:
                continue
            candidate = self._registry._get_instance_for_backend_id("music", bid)
            if _lists_task(candidate, task) is not False:
                return candidate, BackendSelection(bid, None, None)
        raise selection_refusal(
            "music",
            f"No registered music backend does the task {task!r} (registered: "
            f"{', '.join(self._registry.backend_ids_by_priority('music'))}); name one that does with `provider`, "
            f"a model that does it with `model`, or configure the output route for this task.",
            named_by=NAMED_BY_REQUEST,
            named_by_source="task",
        )


def _names_residency_target(request: Mapping[str, Any]) -> bool:
    """Whether a residency request names its backend or model (`provider` / `backend` /
    `model`, non-blank): selected as a generation selects; otherwise the call is for the
    backends built so far (listing) or the one the configured selection gives."""
    return any(_blank_to_none(request.get(key)) is not None for key in ("provider", "backend", "model"))


class StoredRoute(NamedTuple):
    """The stored `output.<modality>` route a call inherited (`generate(output=...)` passes
    it beside the request, never inside it): the lowest selection level."""

    provider: Optional[str] = None
    model: Optional[str] = None


def _stored_route(value: Any, capability: str) -> StoredRoute:
    if value is None:
        return StoredRoute()
    if not isinstance(value, StoredRoute):
        raise selection_refusal(
            capability,
            f"`stored_route` is set by AbstractCore from the configured output route, not by a request; got {value!r}.",
            named_by=NAMED_BY_REQUEST,
            named_by_source="stored_route",
        )
    return value


_MODEL_KEYS = ("model", "model_id")
#: The music tasks a request may name (the host's vocabulary and its aliases) -> the task
#: handed to the backend. Anything else is refused by name; a request that names none sends
#: none (the backend runs its model's own task).
MUSIC_TASKS = {
    "music": "text_to_music",
    "song": "text_to_music",
    "t2m": "text_to_music",
    "music_generation": "text_to_music",
    "text_to_music": "text_to_music",
    "lyrics_to_music": "lyrics_to_music",
    "sound": "text_to_audio",
    "sfx": "text_to_audio",
    "sound_generation": "text_to_audio",
    "audio_generation": "text_to_audio",
    "text_to_audio": "text_to_audio",
}


def music_task_name(task: Any) -> Optional[str]:
    """The task handed to a music backend for the name a request gives (`MUSIC_TASKS`: the
    host's vocabulary and its aliases, case and `-`/`_` insensitive); None when none is named.
    Another name is refused (`selection_refusal`, named by the request's `task`). Generation
    and discovery both resolve through here, so they agree on what a task is called."""
    named = str(task or "").strip().lower().replace("-", "_")
    if not named:
        return None
    normalized = MUSIC_TASKS.get(named)
    if normalized is None:
        raise selection_refusal(
            "music",
            f"Unsupported music task {task!r}: use text_to_music, lyrics_to_music or text_to_audio.",
            named_by=NAMED_BY_REQUEST,
            named_by_source="task",
        )
    return normalized


#: Request keywords that name a backend or the host's own setting: resolved or refused,
#: never handed to a backend.
_ROUTING_KEYS = ("provider", "backend", "music_backend", "scene3d_backend", "backend_id", "provider_id", "engine")


def request_selectors(registry: "CapabilityRegistry", capability: str, kwargs: Mapping[str, Any], *, synonyms: Tuple[str, ...]) -> Optional[str]:
    """The backend a request's keywords name (the facades' one check), or None: `synonyms`
    (e.g. `provider` and `backend`) name it, two naming different backends are refused;
    the host's configuration keys (`music_backend`, `scene3d_backend`), the unread
    `backend_id` / `provider_id` / `engine`, and a miscased `Provider` are refused by name,
    never ignored. An empty string is "not named"."""

    def refuse(key: str, message: str) -> None:
        raise selection_refusal(capability, message, named_by=NAMED_BY_REQUEST, named_by_source=key)

    for key, value in kwargs.items():
        if not isinstance(key, str) or value in (None, ""):
            continue
        if key in _ROUTING_KEYS and key not in synonyms:
            refuse(key, f"`{key}` is not a {capability} request selector: name the backend with `{synonyms[0]}`.")
        if key not in synonyms and key.lower() in ("provider", "backend", "model") and key != key.lower():
            refuse(key, f"Unknown selector field {key!r}: name the backend with `{synonyms[0]}`.")
    named = {key: kwargs[key] for key in synonyms if kwargs.get(key) not in (None, "")}
    if len(named) > 1:
        resolved = {key: registry.resolve_backend_id(capability, value, named_by_source=key) for key, value in named.items()}
        if len(set(resolved.values())) > 1:
            refuse(
                "/".join(named),
                f"The request names two {capability} backends: "
                + " and ".join(f"{key}={named[key]!r} ({bid})" for key, bid in resolved.items())
                + ". Name one.",
            )
    return next(iter(named.values()), None)


def _lists_task(backend: Any, task: str) -> Optional[bool]:
    """Whether `backend` lists an operation for `task` (`list_operations(task=...)` non-empty);
    None when it does not list its operations at all."""
    method = getattr(backend, "list_operations", None)
    if not callable(method):
        return None
    return bool(method(task=task))


def _report_music_result(out: Any, selection: BackendSelection) -> Dict[str, Any]:
    """A music backend's result as `{data or the artifact ref's keys, "backend_id",
    "metadata", "mime_type", "requested_model"}`: `backend_id` is the backend the registry
    selected (a plugin's own claim is not kept), `metadata` what the backend reported about
    the run (AbstractMusic: `model_id`, `model_id_source`, `backend`, `runtime`,
    `settings_sources`, carried by its bytes' `.metadata` or its artifact ref)."""
    if isinstance(out, dict):
        wrapped = dict(out)
    else:
        wrapped = {"data": out}
        metadata = getattr(out, "metadata", None)
        if isinstance(metadata, Mapping):
            wrapped["metadata"] = dict(metadata)
        mime_type = getattr(out, "mime_type", None)
        if isinstance(mime_type, str) and mime_type.strip():
            wrapped["mime_type"] = mime_type.strip()
    wrapped["backend_id"] = selection.backend_id
    wrapped["requested_model"] = selection.model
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

    def generate(self, prompt: str = "", *, task: Optional[str] = None, stored_route: Any = None, **kwargs: Any) -> Any:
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

        # The backend (`CapabilityRegistry.select`): the request's `provider`, else the host's
        # preference, else the stored route the call inherited, else the highest priority.
        # Scene3D backends declare no models: a request's `model` goes to the selected
        # backend as before, the route's model only to the route's own backend.
        provider = request_selectors(self._registry, "scene3d", kwargs, synonyms=("provider",))
        route = _stored_route(stored_route, "scene3d")
        backend_id = self._registry.select("scene3d", backend=provider, route_backend=route.provider).backend_id
        backend = self._registry._get_instance_for_backend_id("scene3d", backend_id)
        call_kwargs = {k: v for k, v in kwargs.items() if k not in _ROUTING_KEYS}
        if call_kwargs.get("model") in (None, "") and route.model and provider is None:
            if route.provider is None or self._registry._resolve_stored("scene3d", route.provider, NAMED_BY_STORED_ROUTE) == backend_id:
                call_kwargs["model"] = route.model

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

        # The backend the registry selected, never what a plugin's result claims.
        out = dict(out) if isinstance(out, dict) else {"data": out}
        out["backend_id"] = backend_id
        out["provider"] = backend_id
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
