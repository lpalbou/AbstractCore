"""
Base provider with integrated telemetry, events, and exception handling.
"""

import time
import copy
import uuid
import asyncio
import errno as errno_module
import warnings
import base64
import contextlib
import json
import re
import socket
import hashlib
import inspect
import threading
from collections import deque, OrderedDict
from dataclasses import dataclass, field
from dataclasses import replace as dataclasses_replace
from typing import (
    List,
    Dict,
    Any,
    Optional,
    Union,
    Iterator,
    AsyncIterator,
    Type,
    TYPE_CHECKING,
    Tuple,
    Sequence,
)
from abc import ABC, abstractmethod

try:
    from pydantic import BaseModel

    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    BaseModel = None

from ..core.interface import AbstractCoreInterface
from ..core.types import GenerateResponse
from ..core.multimodal_generation import (
    GeneratedItem,
    GeneratedResource,
    MultimodalGenerateResponse,
)
from ..core.output_specs import (
    is_output_request,
    normalize_output_spec,
    normalize_output_specs,
    output_plugin_kwargs,
)
from ..core.generate_contract import (
    GenerateRequest,
    normalize_generate_request,
    resolve_generate_route,
)
from ..capabilities.backend_selectors import NAMED_BY_REQUEST, NAMED_BY_STORED_ROUTE, selection_refusal
from ..capabilities.types import is_artifact_ref
from ..events import EventType, Event
from datetime import datetime
from ..utils.structured_logging import get_logger
from ..utils.jsonish import loads_dict_like
from .native_tool_calls import incomplete_tool_call_metadata, split_incomplete_tool_calls
from ..utils.truncation import preview_text
from ..exceptions import (
    ProviderAPIError,
    EmptyCompletionError,
    AuthenticationError,
    RateLimitError,
    InvalidRequestError,
    UnsupportedFeatureError,
    ModelNotFoundError,
    EndpointUnreachableError,
    ProviderError,
)
from ..architectures import detect_architecture, get_architecture_format, get_model_capabilities
from ..architectures.response_postprocessing import (
    normalize_assistant_text,
    maybe_create_incremental_thinking_tag_stripper,
    THINKING_OPENED_BY_PROMPT,
    strip_output_wrappers,
)
from ..architectures.thinking_controls import (
    ThinkingControlSurfaces,
    resolve_thinking_control_surfaces,
)
from ..tools import execute_tools
from ..core.retry import RetryManager, RetryConfig

if TYPE_CHECKING:  # pragma: no cover
    # Imported for type checking only to avoid hard dependencies in minimal installs.
    from ..media.types import MediaContent


# Module-level logger. Three `#FALLBACK` sites in this file already referenced a
# bare `logger` (the retry-budget parse guard in `__init__`, the module-chain
# prefix-clone rebuild, and bloc planning) — with no module-level binding they
# raised NameError instead of warning, turning a labelled degradation into a
# crash on exactly the paths meant to survive one.
logger = get_logger("abstractcore.providers.base")


@dataclass
class _PromptCacheEntry:
    value: Any
    created_at_s: float
    last_accessed_at_s: float
    ttl_s: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)


class PromptCacheStore:
    """Best-effort in-process prompt cache store (LRU + optional TTL).

    Providers can store arbitrary backend-specific cache objects keyed by a caller-provided string
    (`prompt_cache_key`). This is primarily useful for local inference backends (MLX, llama.cpp).

    Notes:
    - This store is intentionally simple and in-process only.
    - Callers should treat prompt caches as potentially sensitive (they contain user prompt state).
    """

    def __init__(
        self,
        *,
        max_entries: int = 32,
        default_ttl_s: Optional[float] = None,
        on_evict: Optional[Any] = None,
        on_set: Optional[Any] = None,
    ):
        self._max_entries = int(max_entries) if max_entries and int(max_entries) > 0 else 32
        self._default_ttl_s = default_ttl_s if default_ttl_s is None else float(default_ttl_s)
        self._entries: "OrderedDict[str, _PromptCacheEntry]" = OrderedDict()
        self._lock = threading.RLock()
        # Called as on_evict(key, value) whenever an entry leaves the store
        # WITHOUT the caller asking for that key (LRU capacity eviction, TTL
        # expiry). Explicit delete()/clear() do NOT fire it — callers of those
        # already know and handle their own teardown. This hook exists because
        # silent eviction leaks any provider-side state keyed to the entry
        # (2026-08-03 leak audit: MLX `_hybrid_snapshots` kept a full KV-cache
        # deepcopy per key for the provider's lifetime once the key was
        # LRU-evicted, since nothing told the provider the key was gone).
        self._on_evict = on_evict
        # Called as on_set(key, value) after every set(), outside the lock: a provider that bounds
        # its entries by a measure the store cannot compute (GGUF snapshot BYTES) enforces it here,
        # on every insert path at once.
        self._on_set = on_set

    def set_on_evict(self, callback: Optional[Any]) -> None:
        """Register the eviction callback (see __init__). One callback, last wins."""
        self._on_evict = callback

    def set_on_set(self, callback: Optional[Any]) -> None:
        """Register the after-set callback (see __init__). One callback, last wins."""
        self._on_set = callback

    def _fire_evictions(self, evicted: List[tuple]) -> None:
        """Invoke the eviction callback OUTSIDE self._lock (callbacks may take
        provider-side locks; never nest them under the store lock)."""
        cb = self._on_evict
        if cb is None:
            return
        for key, value in evicted:
            try:
                cb(key, value)
            except Exception as exc:
                # Best-effort — never break the caller — but a broken release
                # hook must not be INVISIBLE (it silently reintroduces the
                # leak this callback exists to close).
                try:
                    logger.debug(f"prompt cache on_evict callback failed for key '{key}': {exc}")
                except Exception:
                    pass

    def _is_expired(self, entry: _PromptCacheEntry) -> bool:
        ttl_s = entry.ttl_s if entry.ttl_s is not None else self._default_ttl_s
        if ttl_s is None:
            return False
        return (time.time() - entry.last_accessed_at_s) > float(ttl_s)

    def get(self, key: str) -> Optional[Any]:
        if not isinstance(key, str) or not key.strip():
            return None
        key = key.strip()
        expired_entry = None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if self._is_expired(entry):
                self._entries.pop(key, None)
                expired_entry = entry
            else:
                entry.last_accessed_at_s = time.time()
                self._entries.move_to_end(key)
                return entry.value
        if expired_entry is not None:
            self._fire_evictions([(key, expired_entry.value)])
        return None

    def set(
        self,
        key: str,
        value: Any,
        *,
        ttl_s: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("prompt cache key must be a non-empty string")
        key = key.strip()
        now = time.time()
        evicted: List[tuple] = []
        with self._lock:
            self._entries[key] = _PromptCacheEntry(
                value=value,
                created_at_s=now,
                last_accessed_at_s=now,
                ttl_s=ttl_s,
                meta=dict(meta or {}),
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                evicted_key, evicted_entry = self._entries.popitem(last=False)
                evicted.append((evicted_key, evicted_entry.value))
        self._fire_evictions(evicted)
        cb = self._on_set
        if cb is not None:
            try:
                cb(key, value)
            except Exception as exc:
                logger.warning(f"prompt cache on_set callback failed for key '{key}': {type(exc).__name__}: {exc}")

    def delete(self, key: str) -> bool:
        if not isinstance(key, str) or not key.strip():
            return False
        key = key.strip()
        with self._lock:
            return self._entries.pop(key, None) is not None

    def evict(self, key: str) -> bool:
        """Drop `key` as a capacity eviction: unlike delete(), the on_evict callback fires (the
        provider frees what it keyed to the entry). For budgets the store cannot measure itself."""
        if not isinstance(key, str) or not key.strip():
            return False
        key = key.strip()
        with self._lock:
            entry = self._entries.pop(key, None)
        if entry is None:
            return False
        self._fire_evictions([(key, entry.value)])
        return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> Dict[str, Any]:
        # Opportunistically purge expired entries.
        expired_pairs: List[tuple] = []
        with self._lock:
            expired = []
            for k, v in self._entries.items():
                if self._is_expired(v):
                    expired.append(k)
            for k in expired:
                entry = self._entries.pop(k, None)
                if entry is not None:
                    expired_pairs.append((k, entry.value))

            result = {
                "entries": len(self._entries),
                "max_entries": self._max_entries,
                "default_ttl_s": self._default_ttl_s,
            }
        self._fire_evictions(expired_pairs)
        return result

    def keys(self) -> List[str]:
        with self._lock:
            return list(self._entries.keys())

    def peek(self, key: str) -> Optional[Any]:
        """Return the entry value WITHOUT LRU/TTL side effects (introspection/stats)."""
        if not isinstance(key, str) or not key.strip():
            return None
        with self._lock:
            entry = self._entries.get(key.strip())
            return entry.value if entry is not None else None

    def created_at_s(self, key: str) -> Optional[float]:
        """Unix timestamp the entry was created at (None for unknown keys)."""
        if not isinstance(key, str) or not key.strip():
            return None
        with self._lock:
            entry = self._entries.get(key.strip())
            return float(entry.created_at_s) if entry is not None else None

    def meta(self, key: str) -> Optional[Dict[str, Any]]:
        if not isinstance(key, str) or not key.strip():
            return None
        with self._lock:
            entry = self._entries.get(key.strip())
            if entry is None:
                return None
            return dict(entry.meta or {})

    def ttl_s(self, key: str) -> Optional[float]:
        """The entry's OWN ttl override (None = store default applies)."""
        if not isinstance(key, str) or not key.strip():
            return None
        with self._lock:
            entry = self._entries.get(key.strip())
            return entry.ttl_s if entry is not None else None


# Internal request kwarg a provider hook may set to report the reasoning effort it really
# sent when its transport is not the public `reasoning_effort` kwarg (read by
# `_apply_thinking_request` for metadata only; payload builders never forward it).
THINKING_EFFECTIVE_EFFORT_KWARG = "_acore_thinking_effective_effort"

# Per-call provider-native reasoning fields: OpenAI-style `reasoning_effort`, the
# `reasoning` field/object (LM Studio native REST, OpenRouter) and Ollama's `think`. A
# caller who sets one has chosen the reasoning for that call, so a CONFIGURED reasoning
# default is never layered on top of it (see `BaseProvider._scope_configured_reasoning`).
EXPLICIT_REASONING_KWARGS = ("reasoning_effort", "reasoning", "think")

# `response.metadata["thinking_source"]`: where the call's reasoning request came from.
THINKING_SOURCE_EXPLICIT = "thinking"  # the caller's `thinking=`
THINKING_SOURCE_CONFIGURED = "configured_default"  # the text route's configured effort
THINKING_SOURCE_REASONING_EFFORT = "reasoning_effort"  # the caller's raw `reasoning_effort=`


@dataclass(frozen=True)
class ThinkingControlHandling:
    """Provider/model prompt thinking control handling details.

    This makes "partial handling" explicit (e.g., provider can enable/disable thinking
    but cannot enforce effort levels).
    """

    handled_enable_disable: bool = False
    handled_level: bool = False

    @property
    def handled(self) -> bool:
        return bool(self.handled_enable_disable or self.handled_level)


@dataclass(frozen=True)
class PromptCacheModule:
    """A single cacheable module of prompt context.

    This is intentionally generic and JSON-serializable so higher-level layers (runtime/agent/memory)
    can express cache intent without hard-coding provider-specific prompt formats.
    """

    module_id: str
    system_prompt: Optional[str] = None
    prompt: Optional[str] = None
    messages: Optional[List[Dict[str, Any]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    add_generation_prompt: bool = False
    scope: str = "private"  # "private" | "shared" (advisory; enforcement is host-dependent)
    meta: Dict[str, Any] = field(default_factory=dict)

    def normalized(self) -> "PromptCacheModule":
        module_id = str(self.module_id or "").strip()
        system_prompt = (
            str(self.system_prompt).strip()
            if isinstance(self.system_prompt, str) and self.system_prompt
            else None
        )
        prompt = str(self.prompt).strip() if isinstance(self.prompt, str) and self.prompt else None
        messages = None
        if isinstance(self.messages, list) and self.messages:
            out: List[Dict[str, Any]] = []
            for m in self.messages:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "").strip().lower()
                if not role:
                    continue
                msg: Dict[str, Any] = {"role": role, "content": m.get("content")}
                for k in ("name", "tool_call_id", "tool_calls", "function_call"):
                    if k in m:
                        msg[k] = m.get(k)
                out.append(msg)
            messages = out or None
        tools = None
        if isinstance(self.tools, list) and self.tools:
            out_tools: List[Dict[str, Any]] = []
            for t in self.tools:
                if isinstance(t, dict):
                    out_tools.append(dict(t))
                    continue
                if hasattr(t, "to_dict") and callable(getattr(t, "to_dict")):
                    try:
                        td = t.to_dict()
                        if isinstance(td, dict):
                            out_tools.append(dict(td))
                            continue
                    except Exception:
                        pass
                if hasattr(t, "model_dump") and callable(getattr(t, "model_dump")):
                    try:
                        td = t.model_dump()
                        if isinstance(td, dict):
                            out_tools.append(dict(td))
                            continue
                    except Exception:
                        pass
            tools = out_tools or None
            # Deliberately NOT sorted: the normalized module is BOTH the
            # fingerprint input and the content actually rendered into the
            # cache. Sorting here made the module lane render tools in a
            # different order than `generate` renders the same list, so the
            # byte-prefix equality that in-process delta feeds rely on broke
            # at the second tool — every warm call re-prefilled the whole
            # tools section and everything after it. Sorting also created a
            # FALSE cache identity: two callers passing different orders
            # shared one key while `generate` produced different bytes for
            # each. Caller order is the identity; unstable callers get
            # distinct keys, which is what distinct bytes deserve.
        add_generation_prompt = bool(self.add_generation_prompt)
        scope = str(self.scope or "private").strip().lower() or "private"
        if scope not in {"private", "shared"}:
            scope = "private"
        meta = dict(self.meta or {})
        return PromptCacheModule(
            module_id=module_id,
            system_prompt=system_prompt,
            prompt=prompt,
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            scope=scope,
            meta=meta,
        )

    def fingerprint(self, *, version: int = 1) -> str:
        """Stable module fingerprint for hierarchical cache keys (hex sha256)."""
        mod = self.normalized()
        payload = {
            "v": int(version),
            "module_id": mod.module_id,
            "system_prompt": mod.system_prompt,
            "prompt": mod.prompt,
            "messages": mod.messages,
            "tools": mod.tools,
            "add_generation_prompt": bool(mod.add_generation_prompt),
            "scope": mod.scope,
        }
        try:
            raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        except TypeError as e:

            def _first_issue(
                obj: Any, path: str = "$", seen: Optional[set[int]] = None
            ) -> Optional[str]:
                if seen is None:
                    seen = set()
                try:
                    oid = id(obj)
                    if oid in seen:
                        return None
                    seen.add(oid)
                except Exception:
                    pass
                if obj is None or isinstance(obj, (str, int, float, bool)):
                    return None
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if not isinstance(k, str):
                            return f"{path} (non-string key type {type(k).__name__})"
                        issue = _first_issue(v, f"{path}.{k}", seen)
                        if issue:
                            return issue
                    return None
                if isinstance(obj, (list, tuple)):
                    for i, v in enumerate(obj):
                        issue = _first_issue(v, f"{path}[{i}]", seen)
                        if issue:
                            return issue
                    return None
                return f"{path} (type {type(obj).__name__})"

            issue = _first_issue(payload) or str(e)
            raise ValueError(
                "PromptCacheModule.fingerprint requires JSON-serializable values; "
                f"first non-serializable value at {issue}."
            ) from e
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PromptCacheRenderedFragment:
    """Provider-rendered prompt fragment used for durable exact-prefix artifacts."""

    serialized_prompt: str
    serializer_version: str
    cache_backend: str = "provider"
    artifact_format: str = "prompt-cache"
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PromptCacheBlocPlan:
    """Token-exact cut plan for an ordered bloc (module) chain.

    `fragments[k]` are the token ids bloc k contributes; `boundaries[k]` is the
    cumulative token count after bloc k. The plan's contract:

        concat(fragments[0..k]) == tokenize(generate_prompt(union of blocs 0..k))[:boundaries[k]]

    for EVERY k — i.e. every bloc boundary is a true token prefix of the prompt
    the provider's own `generate()` would build for the same logical content.
    See `BaseProvider.prompt_cache_plan_bloc_chain` for the invariant.
    """

    fragments: List[List[int]]
    boundaries: List[int]
    stable_texts: List[str]
    # Bloc index whose boundary had to be pulled back below its predecessor's
    # (composition unsound there); None when the whole chain composes.
    unsound_at: Optional[int] = None
    # True when the plan-time seam check FAILED and the whole chain was
    # collapsed into ONE fragment. `fragments` then has length 1 and the caller
    # must store only the chain's final key. This is the honest degradation:
    # the blocs stop being independently reusable, but the prefill is still
    # whole and still correct — never a silently wrong cache.
    collapsed: bool = False
    reason: str = ""

    @property
    def total_tokens(self) -> int:
        return int(self.boundaries[-1]) if self.boundaries else 0


# Canonical continuation probes. These are NOT content: they exist only to
# discover which trailing bytes of a rendered prefix are still undetermined,
# i.e. could be rewritten by whatever bloc comes next. They must stay fixed —
# changing them changes every bloc boundary and therefore every cache key's
# content.
_BLOC_PROBE_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "__acore_bloc_probe__",
        "description": "boundary probe",
        "parameters": {"type": "object", "properties": {}},
    }
]
_BLOC_PROBE_MESSAGES: List[Dict[str, Any]] = [{"role": "user", "content": "__acore_bloc_probe__"}]
_BLOC_PROBE_PROMPT = "__acore_bloc_probe__"


_PROMPT_CACHE_OPERATION_ALIASES: Dict[str, str] = {
    "set": "set",
    "clear": "clear",
    "update": "update",
    "fork": "fork",
    "save": "save",
    "load": "load",
    "prepare": "prepare_modules",
    "prepare_modules": "prepare_modules",
    "modules": "prepare_modules",
    "stats": "stats",
    "get_stats": "stats",
}


@dataclass(frozen=True)
class PromptCacheCapabilities:
    """Provider prompt-cache capability profile.

    `mode` is an intentionally small abstraction:
    - `none`: provider does not support prompt caching
    - `keyed`: provider accepts cache keys and local default-key control, but does not expose
      local module/update/fork control-plane semantics
    - `local_control_plane`: provider supports the full local prompt-cache control plane
    """

    supported: bool = False
    mode: str = "none"
    supports_set: bool = False
    supports_clear: bool = False
    supports_update: bool = False
    supports_fork: bool = False
    supports_prepare_modules: bool = False
    supports_stats: bool = False
    supports_save: bool = False
    supports_load: bool = False
    supports_ttl: bool = False
    notes: Tuple[str, ...] = ()

    def supports_operation(self, operation: str) -> bool:
        op = _PROMPT_CACHE_OPERATION_ALIASES.get(str(operation or "").strip().lower(), "")
        if op == "set":
            return bool(self.supports_set)
        if op == "clear":
            return bool(self.supports_clear)
        if op == "update":
            return bool(self.supports_update)
        if op == "fork":
            return bool(self.supports_fork)
        if op == "prepare_modules":
            return bool(self.supports_prepare_modules)
        if op == "stats":
            return bool(self.supports_stats)
        if op == "save":
            return bool(self.supports_save)
        if op == "load":
            return bool(self.supports_load)
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "supported": bool(self.supported),
            "mode": str(self.mode or "none"),
            "supports_set": bool(self.supports_set),
            "supports_clear": bool(self.supports_clear),
            "supports_update": bool(self.supports_update),
            "supports_fork": bool(self.supports_fork),
            "supports_prepare_modules": bool(self.supports_prepare_modules),
            "supports_stats": bool(self.supports_stats),
            "supports_save": bool(self.supports_save),
            "supports_load": bool(self.supports_load),
            "supports_ttl": bool(self.supports_ttl),
            "notes": list(self.notes or ()),
        }


class PromptCacheError(RuntimeError):
    """Structured prompt-cache error that higher layers can catch and inspect."""

    def __init__(
        self,
        message: str,
        *,
        operation: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        code: str = "prompt_cache_error",
        capabilities: Optional[PromptCacheCapabilities] = None,
    ) -> None:
        super().__init__(message)
        self.operation = _PROMPT_CACHE_OPERATION_ALIASES.get(
            str(operation or "").strip().lower(), str(operation or "")
        )
        self.provider = str(provider or "").strip() or None
        self.model = str(model or "").strip() or None
        self.code = str(code or "prompt_cache_error").strip() or "prompt_cache_error"
        self.capabilities = capabilities

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "code": self.code,
            "operation": self.operation,
            "message": str(self),
        }
        if self.provider:
            payload["provider"] = self.provider
        if self.model:
            payload["model"] = self.model
        if isinstance(self.capabilities, PromptCacheCapabilities):
            payload["capabilities"] = self.capabilities.to_dict()
        return payload


class PromptCacheUnsupportedError(PromptCacheError):
    def __init__(
        self,
        *,
        operation: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        capabilities: Optional[PromptCacheCapabilities] = None,
        detail: Optional[str] = None,
    ) -> None:
        op = _PROMPT_CACHE_OPERATION_ALIASES.get(
            str(operation or "").strip().lower(), str(operation or "prompt_cache")
        )
        msg = detail or f"Prompt cache operation '{op}' is not supported by this provider."
        super().__init__(
            msg,
            operation=op,
            provider=provider,
            model=model,
            code="prompt_cache_unsupported",
            capabilities=capabilities,
        )


class PromptCacheOperationError(PromptCacheError):
    def __init__(
        self,
        message: str,
        *,
        operation: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        code: str = "prompt_cache_operation_failed",
        capabilities: Optional[PromptCacheCapabilities] = None,
    ) -> None:
        super().__init__(
            message,
            operation=operation,
            provider=provider,
            model=model,
            code=code,
            capabilities=capabilities,
        )



def _release_cancelled_frames(error: BaseException) -> None:
    """For a host-cancelled call only: clear the locals of the FINISHED frames
    the exception's traceback pins (`traceback.clear_frames` skips frames that
    are still executing). Diagnostics lose nothing that matters: a cancel is a
    host decision, not a fault to debug."""
    if type(error).__name__ != "GenerationCancelledError":
        return
    import traceback as _tb

    seen = set()
    err: Optional[BaseException] = error
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        try:
            _tb.clear_frames(err.__traceback__)
        except Exception:  # noqa: BLE001
            pass
        err = err.__cause__ or err.__context__

#: The music tasks that are a sound effect (the `sound` output), in the request's vocabulary and
#: the backend's (`text_to_audio`).
_SOUND_TASK_NAMES = frozenset({"sound", "sfx", "sound_generation", "audio_generation", "text_to_audio"})
_AUDIO_FORMAT_BY_CONTENT_TYPE = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/ogg": "ogg",
}


def _sniff_audio_content_type(data: Optional[bytes]) -> Optional[str]:
    """The audio type bytes announce themselves (RIFF/WAVE, ID3 or an MPEG frame, fLaC,
    OggS), for a backend that reports none; None when they announce nothing known."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 4:
        return None
    head = bytes(data[:12])
    if head[:4] == b"RIFF":
        return "audio/wav"
    if head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return "audio/mpeg"
    if head[:4] == b"fLaC":
        return "audio/flac"
    if head[:4] == b"OggS":
        return "audio/ogg"
    return None


class BaseProvider(AbstractCoreInterface, ABC):
    """
    Base provider class with integrated telemetry and events.
    All providers should inherit from this class.
    """

    def __init__(self, model: str, **kwargs):
        AbstractCoreInterface.__init__(self, model, **kwargs)
        self.provider = None
        self._decision_options = {k[len("decision_"):]: v for k, v in kwargs.items() if k.startswith("decision_") and k != "decision_model"}
        from .speculation import normalize_speculation_value
        self._speculation_constructor_default = normalize_speculation_value(kwargs.get("speculation"))
        self._abstractcore_config_file = kwargs.get("_abstractcore_config_file")
        self._abstractcore_capability_defaults = copy.deepcopy(kwargs.get("_abstractcore_capability_defaults"))
        self._explicit_generation_params = frozenset(
            key
            for key, value in kwargs.items()
            if key in {"temperature", "top_p", "top_k"} and value is not None
        )
        for key in ("top_p", "top_k"):
            if key in kwargs and kwargs.get(key) is not None:
                setattr(self, key, kwargs[key])

        # Setup structured logging
        self.logger = get_logger(self.__class__.__name__)

        # Detect architecture and get model capabilities
        self.architecture = detect_architecture(model)
        self.architecture_config = get_architecture_format(self.architecture)
        self.model_capabilities = get_model_capabilities(model)
        self._apply_metadata_generation_defaults()

        # #[WARNING:TIMEOUT]
        # Setup timeout configuration (centralized defaults).
        #
        # Semantics:
        # - If the caller passes `timeout=...`, we respect it (including `None` for unlimited).
        # - If the caller omits `timeout`, we use AbstractCore's global config default.
        # - Same logic for `tool_timeout`.
        timeout_provided = "timeout" in kwargs
        tool_timeout_provided = "tool_timeout" in kwargs

        timeout_value = kwargs.get("timeout", None) if timeout_provided else None
        tool_timeout_value = kwargs.get("tool_timeout", None) if tool_timeout_provided else None

        if not timeout_provided or not tool_timeout_provided:
            try:
                from ..config.manager import get_config_manager

                cfg = get_config_manager()
            except Exception:
                cfg = None

            if not timeout_provided:
                try:
                    timeout_value = float(cfg.get_default_timeout()) if cfg is not None else None
                except Exception:
                    timeout_value = None

            if not tool_timeout_provided:
                try:
                    tool_timeout_value = float(cfg.get_tool_timeout()) if cfg is not None else None
                except Exception:
                    tool_timeout_value = None

        # Validate timeouts: non-positive numbers become "unlimited" (None).
        try:
            if isinstance(timeout_value, (int, float)) and float(timeout_value) <= 0:
                timeout_value = None
        except Exception:
            pass
        try:
            if isinstance(tool_timeout_value, (int, float)) and float(tool_timeout_value) <= 0:
                tool_timeout_value = None
        except Exception:
            pass

        self._timeout = timeout_value  # None = unlimited HTTP requests
        self._tool_timeout = tool_timeout_value  # None = unlimited tool execution

        # Read-idle (no-progress) timeout — the max seconds to wait for the
        # NEXT chunk of a response body, distinct from the total budget above
        # (runtime c5041 / face 2). A stalled STREAM aborts at the socket here
        # instead of pinning a worker up to the full `timeout` (the 40-minute
        # wedge class: DEFAULT_LLM_TIMEOUT_S=7200 as the httpx read timeout is
        # present-but-useless). None = no read-idle bound (current behavior),
        # so every consumer that does not opt in is byte-unchanged; the runtime
        # factory sets it per-lane. Non-positive → None.
        read_idle_value = (
            kwargs.get("read_idle_timeout_s", None) if "read_idle_timeout_s" in kwargs else None
        )
        try:
            if isinstance(read_idle_value, (int, float)) and float(read_idle_value) <= 0:
                read_idle_value = None
        except Exception:
            read_idle_value = None
        self._read_idle_timeout = read_idle_value  # None = no read-idle bound

        # Setup tool execution mode
        # execute_tools: True = AbstractCore executes tools (legacy mode)
        #                False = Pass-through mode (default - for API server / agentic CLI)
        self.execute_tools = kwargs.get("execute_tools", False)
        if self.execute_tools:
            warnings.warn(
                "execute_tools=True is deprecated. Prefer passing tools explicitly to generate() "
                "and executing tool calls in the host/runtime via a ToolExecutor.",
                DeprecationWarning,
                stacklevel=2,
            )

        # Setup retry manager with optional configuration
        retry_config = kwargs.get("retry_config", None)
        if retry_config is None:
            # Use default retry configuration
            retry_config = RetryConfig()
        # Wall-clock budget knob without requiring a full RetryConfig object
        # (2026-07-21 wedge incident: per-attempt timeouts stack across
        # retries — 3 × a 600s client timeout wedged an entity visit for 30
        # minutes). Interactive lanes pass e.g.
        # create_llm(..., retry_wall_clock_budget_s=180).
        budget_kwarg = kwargs.get("retry_wall_clock_budget_s", None)
        if budget_kwarg is not None:
            try:
                budget_value = float(budget_kwarg)
                if budget_value > 0:
                    retry_config.max_total_wall_clock_s = budget_value
            except (TypeError, ValueError):
                logger.warning(
                    f"#FALLBACK invalid retry_wall_clock_budget_s={budget_kwarg!r} ignored "
                    f"(expected a positive number of seconds)."
                )
        self.retry_manager = RetryManager(retry_config)

        # Per-endpoint retry damping (C3, opt-in): resolved LAZILY at first generate
        # because base_url is set by subclass __init__ AFTER this runs. Default off —
        # single-instance behavior is unchanged unless the host opts the fleet in.
        self._endpoint_damping_requested = bool(kwargs.get("endpoint_damping", False))

        # Create provider key for circuit breaker tracking
        self.provider_key = f"{self.__class__.__name__}:{self.model}"

        # Setup Glyph compression configuration
        self.glyph_config = kwargs.get("glyph_config", None)

        # Setup interaction tracing
        self.enable_tracing = kwargs.get("enable_tracing", False)
        self._traces = deque(
            maxlen=kwargs.get("max_traces", 100)
        )  # Ring buffer for memory efficiency

        # Prompt caching (best-effort; provider-specific behavior).
        #
        # - Remote providers (OpenAI): supports `prompt_cache_key` pass-through (server-managed caching).
        # - Local runtimes (MLX / llama.cpp): can store KV/prefix caches in-process keyed by `prompt_cache_key`.
        self._default_prompt_cache_key: Optional[str] = None
        prompt_cache_max_entries = kwargs.get(
            "prompt_cache_max_entries", kwargs.get("prompt_cache_max_items", 32)
        )
        prompt_cache_ttl_s = kwargs.get("prompt_cache_ttl_s", None)
        self._prompt_cache_store = PromptCacheStore(
            max_entries=(
                int(prompt_cache_max_entries) if prompt_cache_max_entries is not None else 32
            ),
            default_ttl_s=prompt_cache_ttl_s,
            # Implicit evictions (LRU capacity / TTL expiry) must reach the
            # provider so per-key side state (snapshots, device pools) can be
            # released — silent eviction is a leak (2026-08-03 audit).
            on_evict=self._prompt_cache_store_evicted,
            on_set=self._prompt_cache_store_after_set,
        )

        # Provider created successfully - no event emission needed
        # (The simplified event system focuses on generation and tool events only)

        # Set default token limits if not provided
        self._initialize_token_limits()

    def _metadata_inference_parameters(self) -> Dict[str, Any]:
        """Return generation defaults declared by architecture/model metadata.

        Model-specific capabilities override architecture defaults.
        """
        merged: Dict[str, Any] = {}
        for source in (
            getattr(self, "architecture_config", None),
            getattr(self, "model_capabilities", None),
        ):
            if not isinstance(source, dict):
                continue
            params = source.get("inference_parameters")
            if isinstance(params, dict):
                merged.update({k: v for k, v in params.items() if v is not None})
        return merged

    def _metadata_generation_default(self, name: str, fallback: Any = None) -> Any:
        params = self._metadata_inference_parameters()
        return params.get(name, fallback)

    def _apply_generation_parameter_defaults(self, params: Dict[str, Any]) -> None:
        """Apply generated/model defaults unless the caller set the value explicitly."""
        if not isinstance(params, dict) or not params:
            return
        explicit = set(getattr(self, "_explicit_generation_params", frozenset()))
        if "temperature" not in explicit and params.get("temperature") is not None:
            self.temperature = params["temperature"]
        for key in ("top_p", "top_k"):
            if key not in explicit and params.get(key) is not None:
                setattr(self, key, params[key])

    def _apply_metadata_generation_defaults(self) -> None:
        """Promote model/architecture generation defaults onto the provider instance."""
        self._apply_generation_parameter_defaults(self._metadata_inference_parameters())

    def __init_subclass__(cls, **kwargs):  # pragma: no cover
        super().__init_subclass__(**kwargs)
        # Enforce a single unload path: providers must implement `unload_model()` and must not define `unload()`.
        if "unload" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} defines unload(). "
                "Providers must implement unload_model(model_name) and must not provide any other unload entrypoint."
            )

    def _track_generation(
        self,
        prompt: str,
        response: Optional[GenerateResponse],
        start_time: float,
        success: bool = True,
        error: Optional[Exception] = None,
        stream: bool = False,
    ):
        """
        Track generation with telemetry and events.

        Args:
            prompt: Input prompt
            response: Generated response
            start_time: Generation start time
            success: Whether generation succeeded
            error: Error if failed
            stream: Whether this was a streaming generation
        """
        latency_ms = (time.time() - start_time) * 1000

        # Extract token and cost information from response
        tokens_input = None
        tokens_output = None
        cost_usd = None

        if response and response.usage:
            tokens_input = response.usage.get("prompt_tokens") or response.usage.get("input_tokens")
            tokens_output = response.usage.get("completion_tokens") or response.usage.get(
                "output_tokens"
            )
            # Calculate cost if possible (simplified - could be enhanced)
            total_tokens = response.usage.get("total_tokens", 0)
            if total_tokens > 0:
                # Very rough cost estimation - should be provider-specific
                cost_usd = total_tokens * 0.00002  # ~$0.02 per 1K tokens average

        # Emit comprehensive event with all data in one dict
        event_data = {
            "prompt": preview_text(prompt, max_chars=100),
            "success": success,
            "error": str(error) if error else None,
            "response_length": len(response.content) if response and response.content else 0,
            "stream": stream,
            "model": self.model,
            "provider": self.__class__.__name__,
            "duration_ms": latency_ms,
            "tokens_input": tokens_input,
            "tokens_output": tokens_output,
            "cost_usd": cost_usd,
        }

        from ..events import emit_global

        emit_global(EventType.GENERATION_COMPLETED, event_data, source=self.__class__.__name__)

        # Track with structured logging (using formatted strings)
        if error:
            # Only log debug info for model not found errors to avoid duplication
            if isinstance(error, ModelNotFoundError):
                self.logger.debug(f"Model not found: {self.model}")
            elif getattr(error, "request_local", False) is True and error.__class__.__name__ == "GenerationCancelledError":
                # A host Stop is not a generation failure (generation_cancel.py).
                self.logger.info(f"Generation cancelled by the host for {self.model}: {error} (latency: {latency_ms:.2f}ms)")
            else:
                self.logger.error(
                    f"Generation failed for {self.model}: {error} "
                    f"[{type(error).__module__}.{type(error).__name__}] "
                    f"(elapsed: {latency_ms:.0f}ms including retries)"
                )
        else:
            tokens_info = ""
            if response and response.usage:
                tokens_info = f" (tokens: {response.usage.get('total_tokens', 0)})"

            self.logger.info(
                f"Generation completed for {self.model}: {latency_ms:.2f}ms{tokens_info}"
            )

    def _track_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Optional[Any] = None,
        success: bool = True,
        error: Optional[Exception] = None,
    ):
        """
        Track tool call with telemetry and events.

        Args:
            tool_name: Name of the tool
            arguments: Tool arguments
            result: Tool result
            success: Whether call succeeded
            error: Error if failed
        """
        # Emit comprehensive tool event
        event_type = EventType.TOOL_COMPLETED if success else EventType.ERROR
        event_data = {
            "tool_name": tool_name,
            "arguments": arguments,
            "result": preview_text(result, max_chars=100) if result else None,
            "error": str(error) if error else None,
            "success": success,
        }

        # Add model and provider to event data
        event_data["model"] = self.model
        event_data["provider"] = self.__class__.__name__

        from ..events import emit_global

        emit_global(event_type, event_data, source=self.__class__.__name__)

        # Track with structured logging (using formatted strings)
        if error:
            self.logger.warning(f"Tool call failed: {tool_name} - {error}")
        else:
            result_info = f" (result length: {len(str(result))})" if result else ""
            self.logger.info(f"Tool call completed: {tool_name}{result_info}")

    def _capture_trace(
        self,
        prompt: str,
        messages: Optional[List[Dict[str, str]]],
        system_prompt: Optional[str],
        tools: Optional[List[Dict[str, Any]]],
        response: GenerateResponse,
        kwargs: Dict[str, Any],
    ) -> str:
        """
        Capture interaction trace for observability.

        Args:
            prompt: Input prompt
            messages: Conversation history
            system_prompt: System prompt
            tools: Available tools
            response: Generated response
            kwargs: Additional generation parameters

        Returns:
            Trace ID (UUID string)
        """
        trace_id = str(uuid.uuid4())

        # If trace retention is disabled, still return a trace_id for correlation
        # without constructing/storing a full trace payload.
        maxlen = getattr(getattr(self, "_traces", None), "maxlen", None)
        if maxlen == 0:
            return trace_id

        # Extract generation parameters
        temperature = kwargs.get("temperature", self.temperature)
        if temperature is None:
            temperature = self.temperature
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        max_output_tokens = kwargs.get("max_output_tokens", self.max_output_tokens)
        seed = self._normalize_seed(kwargs.get("seed", self.seed))
        top_p = kwargs.get("top_p", getattr(self, "top_p", None))
        top_k = kwargs.get("top_k", getattr(self, "top_k", None))

        # Build parameters dict
        parameters = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_output_tokens": max_output_tokens,
        }
        if seed is not None:
            parameters["seed"] = seed
        if top_p is not None:
            parameters["top_p"] = top_p
        if top_k is not None:
            parameters["top_k"] = top_k

        # Create trace record
        trace = {
            "trace_id": trace_id,
            "timestamp": datetime.now().isoformat(),
            "provider": self.__class__.__name__,
            "model": self.model,
            "system_prompt": system_prompt,
            "prompt": prompt,
            "messages": messages,
            "tools": tools,
            "parameters": parameters,
            "response": {
                "content": response.content,
                "raw_response": None,  # Omit raw_response to save memory and avoid logging sensitive data
                "tool_calls": response.tool_calls,
                "finish_reason": response.finish_reason,
                "usage": response.usage,
                "generation_time_ms": response.gen_time,
            },
            "metadata": kwargs.get("trace_metadata", {}),
        }

        # Store trace in ring buffer
        self._traces.append(trace)

        return trace_id

    def get_traces(
        self, trace_id: Optional[str] = None, last_n: Optional[int] = None
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Retrieve interaction traces.

        Args:
            trace_id: Optional specific trace ID to retrieve
            last_n: Optional number of most recent traces to retrieve

        Returns:
            Single trace dict if trace_id provided, list of traces otherwise
        """
        if trace_id:
            # Find specific trace by ID
            for trace in self._traces:
                if trace["trace_id"] == trace_id:
                    return trace
            return None

        if last_n:
            # Return last N traces
            return (
                list(self._traces)[-last_n:] if len(self._traces) >= last_n else list(self._traces)
            )

        # Return all traces
        return list(self._traces)

    def _handle_api_error(self, error: Exception) -> Exception:
        """
        Convert API errors to custom exceptions.

        Args:
            error: Original exception

        Returns:
            Custom exception
        """

        def _provider_label() -> str:
            raw = getattr(self, "provider", None)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
            name = self.__class__.__name__
            return name[:-8] if name.endswith("Provider") else name

        def _configured_timeout_s() -> Optional[float]:
            v = getattr(self, "_timeout", None)
            if v is None:
                return None
            try:
                f = float(v)
            except Exception:
                return None
            return f if f > 0 else None

        # #[WARNING:TIMEOUT] — ADR-0027 §1 requires the SURFACED duration and the
        # responsible knob to be accurate. A read-idle abort used to be reported as
        # "timed out after 7200.0s (… set timeout=None …)" because only `_timeout`
        # was consulted: the operator was told the wrong number AND pointed at a
        # knob that could not fix it. That misattribution is a large part of why the
        # 2026-08-02 LM Studio 300s abort survived so long. When the transport
        # raises a READ timeout and a read-idle bound is configured, that bound is
        # what fired — name it, and name `read_idle_timeout_s`.
        def _read_idle_timeout_s() -> Optional[float]:
            v = getattr(self, "_read_idle_timeout", None)
            if v is None:
                return None
            try:
                f = float(v)
            except Exception:
                return None
            return f if f > 0 else None

        def _is_read_timeout(exc: Exception) -> bool:
            # httpx.ReadTimeout / httpcore.ReadTimeout / requests.exceptions.ReadTimeout
            name = (getattr(exc.__class__, "__name__", "") or "").lower()
            return "readtimeout" in name

        def _timeout_message() -> str:
            """The accurate '(duration, responsible knob)' pair for this abort."""
            read_idle = _read_idle_timeout_s()
            if read_idle is not None and _is_read_timeout(error):
                # #[WARNING:TIMEOUT] — ADR-0027 §1: NEVER assert a single
                # duration here. Since the stream-only gate landed
                # (providers/_http.py), an httpx ReadTimeout has TWO possible
                # authors and this frame cannot tell them apart: a STREAMING
                # request carries `read = read_idle`, a NON-STREAMING request
                # carries `read = total`. Naming only `read_idle` was correct
                # before the gate and became a *new* misattribution after it —
                # a 7200s total abort would have been reported as
                # "timed out after 1800.0s" pointing at read_idle_timeout_s,
                # a knob that cannot fix it. That is exactly the §1 failure
                # that hid the 2026-08-02 LM Studio incident for so long, so
                # state both bounds and which request shape each governs.
                total = _configured_timeout_s()
                total_txt = f"{total}s" if total is not None else "unlimited"
                return (
                    f"{_provider_label()} API error: read timed out — the applied "
                    f"bound is {read_idle}s on a STREAMING request (read-idle, no "
                    f"chunk arrived in this window; knob: read_idle_timeout_s) or "
                    f"{total_txt} on a NON-STREAMING request (the total budget; "
                    f"knobs: timeout / default_timeout, 0 = unlimited). "
                    "read_idle_timeout_s is stream-only and cannot cap a "
                    "non-streaming generation"
                )
            t = _configured_timeout_s()
            if t is not None:
                return (
                    f"{_provider_label()} API error: timed out after {t}s "
                    "(configured timeout; set timeout=None or default_timeout=0 for unlimited)"
                )
            return f"{_provider_label()} API error: timed out"

        def _class_path(exc: BaseException) -> str:
            cls = exc.__class__
            return f"{getattr(cls, '__module__', '') or ''}.{getattr(cls, '__name__', '') or ''}".strip(".")

        def _cause_chain(exc: BaseException) -> List[BaseException]:
            out: List[BaseException] = []
            cur: Optional[BaseException] = exc
            while cur is not None and len(out) < 6 and cur not in out:
                out.append(cur)
                cur = cur.__cause__ or cur.__context__
            return out

        _CONNECT_ERRNOS = {
            getattr(errno_module, n, None)
            for n in ("ECONNREFUSED", "ETIMEDOUT", "EHOSTUNREACH", "EHOSTDOWN", "ENETUNREACH", "ENETDOWN")
        } - {None}

        def _connect_failure(exc: Exception) -> Optional[Tuple[BaseException, bool]]:
            """(transport exception, retryable) when no TCP connection could be made, else None.

            Type-first over the cause chain (SDKs wrap httpx errors): httpx/httpcore
            ConnectError/ConnectTimeout, requests ConnectionError, ConnectionRefusedError,
            socket.gaierror (DNS), or an OSError whose errno is a connect-class errno. A
            connect that TIMED OUT (ConnectTimeout, ETIMEDOUT) is not retryable here: a
            second attempt blocks for the same budget; refusals and DNS failures are.
            """
            for item in _cause_chain(exc):
                cls = item.__class__
                name = getattr(cls, "__name__", "") or ""
                mod = (getattr(cls, "__module__", "") or "").lower()
                if name == "ConnectTimeout" and mod.startswith(("httpx", "httpcore")):
                    return item, False
                if name == "ConnectError" and mod.startswith(("httpx", "httpcore")):
                    inner = getattr(item, "__cause__", None) or getattr(item, "__context__", None)
                    code = getattr(inner, "errno", None)
                    return item, code != getattr(errno_module, "ETIMEDOUT", -1)
                if name == "ConnectionError" and mod.startswith("requests"):
                    return item, True
                if isinstance(item, ConnectionRefusedError) or isinstance(item, socket.gaierror):
                    return item, True
                if isinstance(item, OSError) and getattr(item, "errno", None) in _CONNECT_ERRNOS:
                    return item, item.errno != getattr(errno_module, "ETIMEDOUT", -1)
            return None

        def _looks_like_timeout(exc: Exception) -> bool:
            # Type-first: the exception class (or a wrapped cause) names a timeout.
            for item in _cause_chain(exc):
                if isinstance(item, (TimeoutError, asyncio.TimeoutError, socket.timeout)):
                    return True
                if "timeout" in (getattr(item.__class__, "__name__", "") or "").lower():
                    return True

            # The message is consulted ONLY when the type carries no information at all
            # (a bare Exception/RuntimeError or our own generic ProviderAPIError wrapper).
            # A typed exception whose text merely contains "timed out" (an OSError errno 60
            # from a refused TCP connect, a server's JSON body) is NOT a timeout of ours,
            # and reporting the configured budget as spent for it is the ADR-0027 §1
            # failure this guard exists to prevent (2026-11-08: "timed out after 7200.0s"
            # for a machine that was switched off).
            if exc.__class__ not in (Exception, RuntimeError, ProviderAPIError, ProviderError):
                return False
            msg = str(exc or "").lower()
            return ("timed out" in msg) or ("timeout" in msg) or ("time out" in msg)

        def _has_explicit_duration(msg: str) -> bool:
            # e.g. "... after 300s" or "... after 300.0s"
            return bool(re.search(r"\bafter\s+\d+(?:\.\d+)?\s*s\b", msg))

        # Preserve typed custom exceptions, but allow ProviderAPIError timeout messages
        # to be normalized centrally (avoid per-provider inconsistencies).
        if isinstance(error, ProviderAPIError):
            msg = str(error)
            if _looks_like_timeout(error) and not _has_explicit_duration(msg):
                return ProviderAPIError(_timeout_message())
            return error

        if isinstance(
            error, (ModelNotFoundError, AuthenticationError, RateLimitError, InvalidRequestError)
        ):
            return error

        # `require_acceleration=True` is a caller assertion about the LANE, not a
        # transient API fault. Wrapping it into ProviderAPIError would destroy
        # both the type callers catch and the machine-readable `.reason` that is
        # the entire point of the strict mode -- and it would be retried three
        # times for a condition that cannot change between attempts.
        from .speculation import SpeculationUnavailableError

        if isinstance(error, SpeculationUnavailableError):
            return error

        # Keep native admission/cancellation identity through the public API.
        # This module imports no MLX tensors or optional Apple dependencies.
        # The runtime distinguishes request-local rejection from backend faults;
        # string-based timeout wrapping would erase that distinction and retry
        # an already-cancelled or overloaded request against a healthy model.
        from .mlx_runtime import NativeRuntimeError

        if isinstance(error, NativeRuntimeError):
            return error

        # A host cancel is a host decision (generation_cancel.py): keep its type so
        # the retry layer sees `request_local` and the host sees a cancel, not a
        # provider failure to be retried or reported as an outage.
        from ..exceptions import GenerationCancelledError

        if isinstance(error, GenerationCancelledError):
            return error

        # The endpoint never accepted a connection: typed, with the endpoint and the
        # transport class, so a host can park the step and probe instead of failing
        # the run (and the breaker never counts it: an absent machine is not a sick
        # model). Checked BEFORE the timeout classes: an OS connect timeout is an
        # unreachable endpoint, not a generation that exceeded its budget.
        connect = _connect_failure(error)
        if connect is not None:
            transport, retryable = connect
            inner = getattr(transport, "__cause__", None) or getattr(transport, "__context__", None)
            code = getattr(transport, "errno", None)
            if code is None:
                code = getattr(inner, "errno", None)
            detail = str(transport).strip() or (str(inner).strip() if inner is not None else "")
            self.logger.warning(
                f"{_provider_label()} endpoint unreachable at {getattr(self, 'base_url', None)}: "
                f"{_class_path(error)}: {preview_text(str(error), max_chars=200)}"
            )
            return EndpointUnreachableError(
                provider=_provider_label(),
                base_url=getattr(self, "base_url", None),
                cause=_class_path(transport),
                detail=preview_text(detail, max_chars=200),
                errno=code if isinstance(code, int) else None,
                retryable=retryable,
            )

        # Central timeout normalization for all providers (httpx/requests/SDKs).
        # #[WARNING:TIMEOUT] — ADR-0027 §1: duration + responsible knob, accurately.
        if _looks_like_timeout(error):
            self.logger.warning(
                f"{_provider_label()} timeout normalised from {_class_path(error)}: "
                f"{preview_text(str(error), max_chars=200)}"
            )
            return ProviderAPIError(_timeout_message())

        error_str = str(error).lower()

        # C3 piece 2b: preserve the HTTP status (and any server-named wait) when the
        # wrapped SDK/transport exception carries it — with inner retries collapsed,
        # the OUTER classifier's status-code-first rule is the only 4xx gate, and a
        # wrap site that stringifies the status away starves it.
        wrapped_status = self._status_code_from_exception(error)
        wrapped_retry_after = self._retry_after_from_exception(error)

        if "rate" in error_str and "limit" in error_str:
            return RateLimitError(
                f"Rate limit exceeded: {error}",
                status_code=wrapped_status,
                retry_after_s=wrapped_retry_after,
            )
        elif "auth" in error_str or "api key" in error_str or "unauthorized" in error_str:
            return AuthenticationError(
                f"Authentication failed: {error}", status_code=wrapped_status
            )
        elif "invalid" in error_str or "bad request" in error_str:
            return InvalidRequestError(f"Invalid request: {error}", status_code=wrapped_status)
        else:
            return ProviderAPIError(
                f"API error: {error}", status_code=wrapped_status, retry_after_s=wrapped_retry_after
            )

    @staticmethod
    def _status_code_from_exception(error: Exception) -> Optional[int]:
        """Best-effort HTTP status from wrapped SDK/transport exceptions.

        Covers the shapes production actually throws: OpenAI/Anthropic SDK
        `APIStatusError.status_code`, httpx `HTTPStatusError.response.status_code`,
        and generic `.status`/`.code` ints on remote-client errors.
        """
        for attr_chain in (("status_code",), ("response", "status_code"), ("status",), ("code",)):
            obj: Any = error
            for attr in attr_chain:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if isinstance(obj, int) and 100 <= obj <= 599:
                return obj
        return None

    @staticmethod
    def _retry_after_from_exception(error: Exception) -> Optional[float]:
        """Best-effort Retry-After seconds from a wrapped exception's response headers."""
        try:
            headers = getattr(getattr(error, "response", None), "headers", None)
            if headers is None:
                return None
            raw = headers.get("retry-after") or headers.get("Retry-After")
            if raw is None:
                return None
            seconds = float(str(raw).strip())
            return seconds if seconds >= 0 else None
        except Exception:
            return None

    def _raise_if_empty_completion(self, response: Any) -> None:
        """Refuse a non-streaming completion that carries NOTHING usable.

        operator 2026-08-01: the entity relay (openai-compatible) answered
        HTTP 200 with choices[0].message = {"content": null}, no tool_calls,
        finish_reason "stop", usage null — a transient upstream failure
        dressed as a valid completion. Every consumer downstream (entity
        visit turns, the runtime's llm_call effect, the own-time tick loop)
        accepted it as final after ONE attempt and surfaced a silent empty
        reply. There is no legitimate all-empty completion, so raise the
        typed transient (core/retry.py grants it full retries) instead of
        returning it.

        Deliberately NOT classified empty (each is a real answer shape):
        - tool-call elections: native tool calls legitimately carry no prose;
        - reasoning-bearing responses: the model DID speak, on the reasoning
          channel — usually an output-budget truncation, a different root
          cause already surfaced by _annotate_output_truncation, and
          resampling the most expensive completions 3x would be the cure
          costing more than the disease;
        - TRUNCATED responses of any shape (finish_reason=length, operator
          2026-08-02): a tool call cut by the output cap comes back as
          content="" + tool_calls=[] + finish_reason="length", which read as
          the all-empty transient and bought THREE full resamples — each one
          hitting the identical cap, since resampling cannot widen a budget.
          Same argument as the reasoning case, now keyed on the cause instead
          of on a side effect of it. The truncation lane owns this shape:
          _annotate_output_truncation marks it, the runtime's LLM_CALL handler
          bumps max_output_tokens and retries, the agent loops retry the step
          asking for a smaller unit of work;
        - anything that is not a GenerateResponse (streams, structured
          BaseModel results) — those verdicts belong to their own layers.
        """
        if not isinstance(response, GenerateResponse):
            return
        fr = str(getattr(response, "finish_reason", "") or "").strip().lower()
        if fr in ("length", "max_tokens", "max_output_tokens"):
            return
        content = response.content
        if isinstance(content, str) and content.strip():
            return
        if content is not None and not isinstance(content, str) and content:
            return  # defensive: never classify a typed non-str payload as empty
        if response.tool_calls:
            return
        reasoning = response.reasoning
        if isinstance(reasoning, str) and reasoning.strip():
            return
        raise EmptyCompletionError(
            f"{getattr(self, 'provider', None) or self.__class__.__name__} returned an empty "
            f"completion (no content, no tool calls; finish_reason={response.finish_reason!r}, "
            f"model={self.model!r}) — a transient upstream failure dressed as success"
        )

    # Channel glue (role headers, think tags, stop markers) is counted as
    # output but never delivered as reasoning OR content; a gap smaller
    # than this is template framing, not a dropped answer.
    _UNDELIVERED_OUTPUT_MIN_GAP = 16

    def _annotate_undelivered_output(self, response: Any) -> None:
        """Flag a reasoning-only completion whose usage proves the server
        generated MORE than it delivered.

        oMLX + Muse Glimmer 1.5, 2026-12-30: the model wrote its answer as a
        tool-channel message whose body was a bare JSON object; the server's
        parser accepted only structured blocks, dropped the body silently and
        reported a plain stop. The host received reasoning and nothing else.
        Twelve first turns failed this way, all reading as "the model stopped
        after thinking".

        The usage arithmetic tells the two cases apart when nothing else can:

        - output_tokens == reasoning_tokens: the model stopped after
          thinking — a model or effort problem (the existing let-through in
          `_raise_if_empty_completion`, deliberately not a transient);
        - output_tokens exceeds reasoning_tokens with no content, no tool
          calls and a plain stop: the server generated an answer and
          delivered none of it — a server parser problem.

        The second case gets the `tool_call_error` treatment: a
        machine-readable `metadata["undelivered_output"]` with the counts
        plus a human warning — never a transient error, because resampling
        cannot fix a parser and the empty-completion rationale about retry
        cost applies. Hosts decide policy (retry once with a note, surface
        the error, point at the server log).

        Truncated shapes (finish_reason=length) stay with the truncation
        lane; token counts come through the normalized `reasoning_tokens` /
        `output_tokens` properties, so every provider that fills
        completion_tokens_details participates.
        """
        if not isinstance(response, GenerateResponse):
            return
        fr = str(getattr(response, "finish_reason", "") or "").strip().lower()
        if fr in ("length", "max_tokens", "max_output_tokens"):
            return
        content = response.content
        if isinstance(content, str) and content.strip():
            return
        if content is not None and not isinstance(content, str) and content:
            return
        if response.tool_calls:
            return
        output_tokens = response.output_tokens
        reasoning_tokens = response.reasoning_tokens
        if not isinstance(output_tokens, int) or not isinstance(reasoning_tokens, int):
            return
        undelivered = output_tokens - reasoning_tokens
        if undelivered <= self._UNDELIVERED_OUTPUT_MIN_GAP:
            return
        msg = (
            f"The provider generated {output_tokens} output tokens but delivered only "
            f"reasoning ({reasoning_tokens} tokens): ~{undelivered} generated tokens never "
            f"arrived (finish_reason={response.finish_reason!r}). The answer or tool call "
            f"was likely dropped by the serving layer's parser — check the server log."
        )
        try:
            self.logger.warning(f"{msg} model={self.model}")
        except Exception:
            pass
        meta = response.metadata if isinstance(response.metadata, dict) else {}
        warnings_list = meta.get("warnings")
        if not isinstance(warnings_list, list):
            warnings_list = []
        warnings_list.append(msg)
        meta["warnings"] = warnings_list
        # Machine-readable: agent hosts must not infer this from the warning
        # string (same contract as tool_call_error).
        meta["undelivered_output"] = {
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "undelivered_tokens": undelivered,
        }
        response.metadata = meta

    @staticmethod
    def _normalize_thinking_request(
        thinking: Optional[Union[bool, str]],
    ) -> Tuple[Optional[bool], Optional[str]]:
        """Normalize `thinking=` into (enabled, level).

        - enabled: True/False/None (None == "auto")
        - level: Optional[str] in {"minimal","low","medium","high","xhigh"} when requested

        Notes:
        - thinking="none" is accepted as an alias for thinking="off".
        - "extra high" / "extra_high" / "extra-high" are accepted as aliases for "xhigh".
        """
        if thinking is None:
            return None, None

        if isinstance(thinking, bool):
            return thinking, None

        if isinstance(thinking, str):
            s = thinking.strip().lower()
            if not s or s == "auto":
                return None, None
            if s in {"on", "true", "yes"}:
                return True, None
            if s in {"off", "false", "no", "none"}:
                return False, None
            # Normalize common separator variants for user ergonomics.
            s_norm = re.sub(r"[\s\-]+", "_", s).strip("_")
            if s_norm in {"extra_high", "x_high"}:
                return True, "xhigh"
            if s_norm in {"minimal", "low", "medium", "high", "xhigh"}:
                return True, s_norm

        raise ValueError(
            'thinking must be one of: None, bool, "auto", "on", "off", "none", '
            '"minimal", "low", "medium", "high", "xhigh" (aliases: "extra high" -> "xhigh")'
        )

    def _model_reasoning_levels(self) -> List[str]:
        levels = None
        for src in (self.model_capabilities, self.architecture_config):
            if not isinstance(src, dict):
                continue
            value = src.get("reasoning_levels")
            if isinstance(value, list) and value:
                levels = value
                break
        if not isinstance(levels, list):
            return []
        out: List[str] = []
        for x in levels:
            if isinstance(x, str) and x.strip():
                out.append(x.strip().lower())
        # Deduplicate while preserving order.
        seen: set[str] = set()
        uniq: List[str] = []
        for x in out:
            if x in seen:
                continue
            seen.add(x)
            uniq.append(x)
        return uniq

    def _is_reasoning_model(self) -> bool:
        """Check if this model has reasoning/thinking capabilities.

        Uses thinking_support from model_capabilities.json as the source of truth.
        Falls back to architecture-level indicators when model capabilities are absent.
        """
        caps = self.model_capabilities if isinstance(self.model_capabilities, dict) else {}
        if caps.get("thinking_support") is True:
            return True
        arch = self.architecture_config if isinstance(self.architecture_config, dict) else {}
        if arch.get("reasoning_support") is True:
            return True
        return False

    @staticmethod
    def _thinking_level_rank(level: Optional[str]) -> Optional[int]:
        order = ("minimal", "low", "medium", "high", "xhigh")
        if not isinstance(level, str):
            return None
        lvl = level.strip().lower()
        try:
            return order.index(lvl)
        except ValueError:
            return None

    @classmethod
    def _nearest_supported_thinking_level(
        cls, requested_level: str, supported_levels: List[str]
    ) -> Optional[str]:
        """Map a requested thinking level to the nearest supported level (best-effort)."""
        if not isinstance(requested_level, str) or not requested_level.strip():
            return None
        req = requested_level.strip().lower()
        req_rank = cls._thinking_level_rank(req)
        if req_rank is None:
            return None

        ranked: List[Tuple[int, str]] = []
        for lvl in supported_levels or []:
            if not isinstance(lvl, str):
                continue
            s = lvl.strip().lower()
            if s == "none":
                # "none" is a disable signal for some providers, not an effort level.
                continue
            r = cls._thinking_level_rank(s)
            if r is None:
                continue
            ranked.append((r, s))
        if not ranked:
            return None

        # Nearest in ordinal space; ties prefer the lower effort (less surprising escalation).
        ranked.sort(key=lambda x: x[0])
        best: Optional[str] = None
        best_dist: Optional[int] = None
        best_rank: Optional[int] = None
        for r, s in ranked:
            dist = abs(r - req_rank)
            if (
                best_dist is None
                or dist < best_dist
                or (dist == best_dist and best_rank is not None and r < best_rank)
            ):
                best = s
                best_dist = dist
                best_rank = r
        return best

    def _model_supports_reasoning_output(self) -> bool:
        """Return True if the model is expected to emit a separate reasoning/thinking channel."""
        caps = self.model_capabilities if isinstance(self.model_capabilities, dict) else {}
        arch = self.architecture_config if isinstance(self.architecture_config, dict) else {}

        resp_fmt = (
            str((caps.get("response_format") or arch.get("response_format") or "")).strip().lower()
        )
        if resp_fmt == "harmony":
            return True
        msg_fmt = str((arch.get("message_format") or "")).strip().lower()
        if msg_fmt == "harmony":
            return True

        if caps.get("thinking_support") is True:
            return True
        if (
            isinstance(caps.get("thinking_tags"), (list, tuple))
            and len(caps.get("thinking_tags")) == 2
        ):
            return True
        if (
            isinstance(caps.get("thinking_output_field"), str)
            and caps.get("thinking_output_field").strip()
        ):
            return True
        if self._model_reasoning_levels():
            return True

        if arch.get("reasoning_support") is True:
            return True
        if (
            isinstance(arch.get("thinking_tags"), (list, tuple))
            and len(arch.get("thinking_tags")) == 2
        ):
            return True
        if (
            isinstance(arch.get("thinking_output_field"), str)
            and arch.get("thinking_output_field").strip()
        ):
            return True
        if isinstance(arch.get("reasoning_levels"), list) and arch.get("reasoning_levels"):
            return True

        return False

    def _model_supports_reasoning_control(self) -> bool:
        """Return True if the model advertises a request-side reasoning/thinking control surface."""
        caps = self.model_capabilities if isinstance(self.model_capabilities, dict) else {}
        arch = self.architecture_config if isinstance(self.architecture_config, dict) else {}

        # Harmony response format implies a request-side Reasoning control via system prompt injection.
        resp_fmt = (
            str((caps.get("response_format") or arch.get("response_format") or "")).strip().lower()
        )
        if resp_fmt == "harmony":
            return True
        msg_fmt = str((arch.get("message_format") or "")).strip().lower()
        if msg_fmt == "harmony":
            return True

        # Explicit effort enums (OpenAI reasoning_effort, Harmony Reasoning: ..., etc.).
        if self._model_reasoning_levels():
            return True

        # Explicit budget knobs (e.g., Claude extended thinking budget).
        if caps.get("thinking_budget") is True:
            return True

        # Declared typed thinking-control surfaces (prompt tokens, template kwargs, API params, ...).
        if self._thinking_control_surfaces().any_declared():
            return True

        return False

    def _thinking_control_surfaces(self) -> ThinkingControlSurfaces:
        """Resolve the typed thinking-control surfaces declared in assets for this model.

        Sources are merged per key, later overriding earlier:
        1. the registry entry for the live ``self.architecture`` attribute (matching how
           provider hooks historically consumed the architecture),
        2. the instance ``self.architecture_config`` (which callers/tests may override),
        3. model capabilities.
        """
        arch_sources: List[Dict[str, Any]] = []
        arch_name = getattr(self, "architecture", None)
        if isinstance(arch_name, str) and arch_name.strip():
            try:
                resolved = get_architecture_format(arch_name)
                if isinstance(resolved, dict) and resolved:
                    arch_sources.append(resolved)
            except Exception:
                pass
        if (
            isinstance(self.architecture_config, dict)
            and self.architecture_config not in arch_sources
        ):
            arch_sources.append(self.architecture_config)
        return resolve_thinking_control_surfaces(
            model_capabilities=(
                self.model_capabilities if isinstance(self.model_capabilities, dict) else None
            ),
            architecture_format=arch_sources,
        )

    def _is_parameter_supported(self, param: str) -> bool:
        """Check if a generation parameter is supported by this model.

        Uses unsupported_parameters from model_capabilities.json.
        Absent field means all standard parameters are supported (backward-compatible default).
        A malformed field (e.g. a comma-joined string instead of a list) is treated as
        absent rather than membership-tested — `param in "temperature, top_p"` would be
        SUBSTRING matching and silently block partial names.
        """
        caps = self.model_capabilities if isinstance(self.model_capabilities, dict) else {}
        blocked = caps.get("unsupported_parameters")
        if not isinstance(blocked, (list, tuple, set)):
            return True
        return param not in blocked

    def _get_token_param_name(self) -> str:
        """Return the API parameter name for output token limit.

        Uses token_param_name from model_capabilities.json.
        Default when absent: 'max_tokens'. A null/empty/non-string registry value
        normalizes to the default — returning it verbatim would let a payload
        rename write `payload[None]`, silently losing the output cap.
        """
        caps = self.model_capabilities if isinstance(self.model_capabilities, dict) else {}
        raw = caps.get("token_param_name", "max_tokens")
        name = str(raw).strip() if isinstance(raw, str) else ""
        return name or "max_tokens"

    def _model_supports_thinking_control(self) -> bool:
        # Backward-compatible alias. Prefer `_model_supports_reasoning_control()` / `_model_supports_reasoning_output()`.
        return self._model_supports_reasoning_control()

    @staticmethod
    def _coerce_thinking_handling(value: Any) -> ThinkingControlHandling:
        if isinstance(value, ThinkingControlHandling):
            return value
        if value is True:
            return ThinkingControlHandling(handled_enable_disable=True, handled_level=True)
        return ThinkingControlHandling()

    # True on providers whose payload builder sends a caller's `reasoning_effort=` kwarg to
    # the server verbatim as the top-level `reasoning_effort` field (OpenAI, and the
    # OpenAI-compatible family except where a subclass says otherwise). Only then may
    # metadata report that value as the effective reasoning.
    FORWARDS_RAW_REASONING_EFFORT: bool = False

    def _raw_reasoning_effort_meta(self, kwargs: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Metadata for a call that set `reasoning_effort=` directly and no `thinking=`.

        The field is sent as given (no level mapping, no configured default), so
        `thinking_requested` is the caller's value ("none" reads as "off"), and
        `thinking_effective` is reported only where the provider forwards the field
        verbatim and the server has not rejected it earlier in this session.
        """
        effort = (kwargs or {}).get("reasoning_effort")
        if not isinstance(effort, str) or not effort.strip():
            return None
        value = effort.strip().lower()
        shown = "off" if value == "none" else value
        meta: Dict[str, Any] = {
            "thinking_requested": shown,
            "thinking_source": THINKING_SOURCE_REASONING_EFFORT,
        }
        if self.FORWARDS_RAW_REASONING_EFFORT and not getattr(self, "_reasoning_effort_unsupported", False):
            meta["thinking_effective"] = shown
        return meta

    @staticmethod
    def _with_thinking_source(
        thinking_meta: Optional[Dict[str, Any]], source: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        """Stamp where the call's reasoning request came from, without overwriting."""
        if isinstance(thinking_meta, dict) and source and "thinking_source" not in thinking_meta:
            thinking_meta["thinking_source"] = source
        return thinking_meta

    def _apply_thinking_request(
        self,
        *,
        thinking: Optional[Union[bool, str]],
        prompt: str,
        messages: Optional[List[Dict[str, str]]],
        system_prompt: Optional[str],
        kwargs: Dict[str, Any],
        request_shape: Optional[Dict[str, Any]] = None,
    ) -> Tuple[
        str, Optional[List[Dict[str, str]]], Optional[str], Dict[str, Any], Optional[Dict[str, Any]]
    ]:
        """Apply unified thinking controls to the request.

        `request_shape` carries facts about the request that decide which internal
        lane will serve it (`has_response_model`, `has_media`) — provider hooks that
        declare the parameter use it to DECLINE a claim when the serving lane cannot
        carry the control artifact, so the metadata honesty contract holds per shape
        (adversarial find 2026-08-19: metadata was computed before lane selection).
        """
        enabled, requested_level = self._normalize_thinking_request(thinking)
        requested_enabled = enabled
        if enabled is None and requested_level is None:
            return prompt, messages, system_prompt, kwargs, self._raw_reasoning_effort_meta(kwargs)

        reasoning_levels = self._model_reasoning_levels()
        effective_level = requested_level

        if (
            requested_level is not None
            and reasoning_levels
            and requested_level not in reasoning_levels
        ):
            mapped = self._nearest_supported_thinking_level(requested_level, reasoning_levels)
            if mapped:
                warnings.warn(
                    f"thinking level '{requested_level}' requested but not supported for model '{self.model}' "
                    f"(supported: {reasoning_levels}); using '{mapped}'.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                effective_level = mapped
            else:
                warnings.warn(
                    f"thinking level '{requested_level}' requested but not supported for model '{self.model}' "
                    f"(supported: {reasoning_levels}); treating as thinking='on'.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                effective_level = None
            enabled = True

        # When a specific thinking level is requested but the model does not advertise supported
        # reasoning levels, treat the level as a *best-effort hint* for provider-side token budgets.
        # We still enable thinking, but do not warn: many open-weight stacks expose the knob via
        # template kwargs (enable_thinking) and/or server-side budgets without a stable upstream
        # "effort enum" to record in assets.
        if effective_level is not None and not reasoning_levels:
            enabled = True

        supports_reasoning_output = self._model_supports_reasoning_output()
        supports_reasoning_control = self._model_supports_reasoning_control()

        handled_model_enable_disable = False
        handled_model_level = False
        harmony_effective_level: Optional[str] = None

        # Harmony (GPT-OSS): control via system message `Reasoning: low|medium|high`.
        msg_fmt = str((self.architecture_config or {}).get("message_format") or "").strip().lower()
        resp_fmt = str((self.model_capabilities or {}).get("response_format") or "").strip().lower()
        is_harmony = msg_fmt == "harmony" or resp_fmt == "harmony"
        if is_harmony:
            target_level: Optional[str] = None
            if effective_level is not None:
                target_level = effective_level
            elif enabled is False:
                warnings.warn(
                    f"thinking='off' requested for Harmony model '{self.model}', but GPT-OSS reasoning traces "
                    "cannot be fully disabled; using Reasoning: low.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                target_level = "low"
            elif enabled is True:
                # Make the default explicit when the caller opts-in.
                target_level = "medium"

            if target_level:
                harmony_effective_level = target_level
                line = f"Reasoning: {target_level}"
                if isinstance(system_prompt, str) and system_prompt.strip():
                    # Replace any existing Reasoning line; otherwise prepend.
                    if re.search(r"(?mi)^\s*Reasoning\s*:\s*(low|medium|high)\s*$", system_prompt):
                        system_prompt = re.sub(
                            r"(?mi)^\s*Reasoning\s*:\s*(low|medium|high)\s*$",
                            line,
                            system_prompt,
                            count=1,
                        )
                    else:
                        system_prompt = f"{line}\n{system_prompt}"
                else:
                    system_prompt = line
                handled_model_enable_disable = True
                handled_model_level = True

        # Provider-specific hook: allow providers to see both requested and effective levels.
        hook = getattr(self, "_apply_provider_thinking_kwargs", None)
        raw_provider_handling: Any = False
        if callable(hook):
            call_kwargs: Dict[str, Any] = {
                "enabled": enabled,
                "level": effective_level,
                "kwargs": kwargs,
                "requested_level": requested_level,
                "supported_levels": reasoning_levels,
                "request_shape": dict(request_shape) if isinstance(request_shape, dict) else {},
            }
            filtered_kwargs: Dict[str, Any] = {
                "enabled": enabled,
                "level": effective_level,
                "kwargs": kwargs,
            }
            try:
                sig = inspect.signature(hook)
                params = sig.parameters
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
                if accepts_var_kw:
                    filtered_kwargs = call_kwargs
                else:
                    filtered_kwargs = {k: v for k, v in call_kwargs.items() if k in params}
            except Exception:
                filtered_kwargs = {"enabled": enabled, "level": effective_level, "kwargs": kwargs}

            kwargs, raw_provider_handling = hook(**filtered_kwargs)

        provider_handling = self._coerce_thinking_handling(raw_provider_handling)
        # IMPORTANT: Avoid prompt-injection based "reasoning effort" toggles here.
        #
        # Thinking controls should be mapped to backend-native request fields whenever possible
        # (e.g., vLLM `extra_body.chat_template_kwargs.enable_thinking`, LM Studio
        # `chat_template_kwargs.enable_thinking`, Ollama `think`). This keeps requests clean and
        # avoids polluting system prompts (and provider logs) with framework-specific directives.

        # Assistant-prefill hard-switch (LM Studio + llama.cpp/GGUF): disable thinking without system-prompt hacks.
        #
        # Some chat templates (notably Qwen3-family) support a strict, stateless "no-thinking"
        # mode by inserting an empty think block in the *assistant generation prompt* (i.e. right
        # after the assistant start token) before generation:
        #   <think>\n\n</think>\n\n
        #
        # The marker is declared in assets as `thinking_control.assistant_prefill_disable`.
        # Some LM Studio runtimes do not reliably honor `chat_template_kwargs.enable_thinking`
        # for all model formats. As a robust fallback for `thinking="off"/"none"`, we append a
        # final assistant message containing only the empty think block and clear `prompt` so
        # OpenAI-compatible providers don't append an extra user turn after it.
        thinking_surfaces = self._thinking_control_surfaces()
        # LM Studio history: its OpenAI-compatible endpoint IGNORES
        # `chat_template_kwargs.enable_thinking` (live-verified: qwen3-0.6b GGUF kept
        # reasoning while the kwarg-only path reported thinking_effective=off), so the
        # prefill used to be applied even when the hook claimed the disable.
        #
        # HF-GGUF is deliberately NOT in this branch (removed 2026-08-20): its
        # control-plane renderer places the marker itself at the true generation
        # boundary, and for the shapes its hook DECLINES (response_model /
        # multimodal → create_chat_completion), a message-form marker renders as a
        # CLOSED assistant turn and does not disable thinking (live-verified on
        # three Qwen GGUFs). Re-adding it here would convert an honest decline
        # back into a false "off" claim.
        #
        # 2026-10-25: LM Studio's provider hook now handles "off" through the top-level
        # `reasoning_effort: "none"`, which the server maps into the chat template (the
        # template then renders its OWN empty think block). Adding the prefill on top
        # rendered the block twice, so the prefill is applied only where the provider
        # says it wants it (`_wants_assistant_prefill_disable`): on LM Studio, when its
        # hook did NOT handle the disable (e.g. reasoning_effort was 400-rejected).
        if (
            enabled is False
            and thinking_surfaces.assistant_prefill_disable
            and self._wants_assistant_prefill_disable(provider_handling)
        ):
            marker = thinking_surfaces.assistant_prefill_disable
            new_messages: List[Dict[str, Any]] = []
            if isinstance(messages, list) and messages:
                for m in messages:
                    if not isinstance(m, dict):
                        logger.warning(
                            "thinking-prefill: dropping a non-dict message (%s) while rebuilding "
                            "the conversation; the model will not see it",
                            type(m).__name__,
                        )
                        continue
                    r = m.get("role")
                    if not (isinstance(r, str) and r.strip()):
                        logger.warning(
                            "thinking-prefill: dropping a message with no usable role (%r) while "
                            "rebuilding the conversation; the model will not see it",
                            r,
                        )
                        continue
                    # PRESERVE THE WHOLE MESSAGE. This rebuild exists only to APPEND the
                    # prefill marker — it must never alter the conversation, or the same
                    # history is sent differently depending on whether thinking is off.
                    #
                    # It used to emit `{"role", "content"}` only, "for compatibility with
                    # OpenAI chat". That silently destroyed `tool_calls` on assistant turns
                    # and `tool_call_id` on tool turns, so an agent's whole tool history
                    # reached the model as unlinked prose: the assistant appeared to announce
                    # an intention and an orphan tool message appeared from nowhere, with no
                    # record that the call had already been made. Models then re-issue the
                    # same call. Measured on poolside/laguna-s-2.1 via LM Studio, replaying
                    # the exact wire payload of gateway run a27f4786 at cycle 2: 11/24
                    # duplicate `list_files` calls as shipped, 0/24 with the linkage restored
                    # and this same prefill still applied.
                    #
                    # The `isinstance(content, str)` filter was a second silent drop: an
                    # assistant turn carrying tool_calls has `content: None` in the OpenAI
                    # shape, so pure tool-calling turns vanished from the history entirely.
                    kept = dict(m)
                    kept["role"] = r.strip()
                    new_messages.append(kept)

            if isinstance(prompt, str) and prompt.strip():
                new_messages.append({"role": "user", "content": prompt.strip()})
                prompt = ""

            if new_messages:
                last = new_messages[-1]
                if not (
                    isinstance(last, dict)
                    and last.get("role") == "assistant"
                    and isinstance(last.get("content"), str)
                    and last.get("content") == marker
                ):
                    new_messages.append({"role": "assistant", "content": marker})
                messages = new_messages
                handled_model_enable_disable = True

        # Model-level *prompt token* for disabling thinking (e.g., GLM `/nothink`, Qwen `/no_think`).
        #
        # Apply prompt-level control *only* when (a) assets declare an explicit
        # `thinking_control.prompt_disable_token` surface and (b) no other control already handled
        # the request. Template-variable / API-param surface names (e.g. `enable_thinking`,
        # `reasoning_effort`) must NEVER be appended as prompt text — that was a silent no-op that
        # polluted prompts while reporting the disable as handled.
        prompt_disable_token = thinking_surfaces.prompt_disable_token
        if (
            enabled is False
            and prompt_disable_token
            and not provider_handling.handled_enable_disable
            and not handled_model_enable_disable
        ):
            handled_model_enable_disable = True

            def _append_control(text: str) -> str:
                if prompt_disable_token in text:
                    return text
                return f"{text.rstrip()}\n{prompt_disable_token}".strip()

            if isinstance(prompt, str) and prompt.strip():
                prompt = _append_control(prompt)
            elif isinstance(messages, list) and messages:
                # Append to the most recent user turn, if possible.
                new_messages: List[Dict[str, str]] = []
                appended = False
                for m in messages:
                    if not isinstance(m, dict):
                        continue
                    new_messages.append(dict(m))
                for m in reversed(new_messages):
                    if (
                        m.get("role") == "user"
                        and isinstance(m.get("content"), str)
                        and m["content"].strip()
                    ):
                        m["content"] = _append_control(m["content"])
                        appended = True
                        break
                messages = new_messages
                if not appended:
                    warnings.warn(
                        f"thinking='off' requested for model '{self.model}', but no user prompt was available "
                        f"to append prompt_disable_token='{prompt_disable_token}'.",
                        RuntimeWarning,
                        stacklevel=3,
                    )

        requesting_enable = enabled is True or effective_level is not None
        requesting_disable = enabled is False
        requesting_level = requested_level is not None

        # Warn about unsupported thinking capability only when the caller is *enabling* thinking.
        # When thinking="off"/"none", a non-thinking model is already in the desired mode.
        if requesting_enable and not supports_reasoning_output:
            warnings.warn(
                f"thinking={thinking!r} requested but model '{self.model}' is not marked as thinking-capable "
                "in model_capabilities.json; the request may be ignored.",
                RuntimeWarning,
                stacklevel=3,
            )

        handled_enable_disable = (
            handled_model_enable_disable or provider_handling.handled_enable_disable
        )
        handled_level = handled_model_level or provider_handling.handled_level

        if requesting_level and not handled_level and effective_level is not None:
            warnings.warn(
                f"thinking level '{requested_level}' requested for model '{self.model}', but provider "
                f"'{self.provider or self.__class__.__name__}' cannot enforce effort scaling; treating as thinking='on'.",
                RuntimeWarning,
                stacklevel=3,
            )

        # Warn about missing mapping only when the request is expected to take effect.
        # Per ADR-0001 (no silent degradation): state what the effective behavior will be.
        if requesting_enable and not handled_enable_disable and not handled_level:
            warnings.warn(
                f"thinking={thinking!r} requested but provider '{self.provider or self.__class__.__name__}' "
                f"does not implement a thinking control mapping for model '{self.model}'; no control was applied "
                "and the model/server default thinking behavior remains in effect.",
                RuntimeWarning,
                stacklevel=3,
            )
        if requesting_disable and supports_reasoning_output and not handled_enable_disable:
            if supports_reasoning_control:
                warnings.warn(
                    f"thinking={thinking!r} requested but provider '{self.provider or self.__class__.__name__}' "
                    f"does not implement a thinking disable mapping for model '{self.model}'; no control was applied "
                    "and the model/server default thinking behavior remains in effect (reasoning may still be generated and billed).",
                    RuntimeWarning,
                    stacklevel=3,
                )
            else:
                warnings.warn(
                    f"thinking={thinking!r} requested but model '{self.model}' does not advertise a thinking control "
                    "surface in assets; no control was applied and the model default thinking behavior remains in "
                    "effect (reasoning may still be generated and billed).",
                    RuntimeWarning,
                    stacklevel=3,
                )

        def _request_repr(enabled_val: Optional[bool], level_val: Optional[str]) -> Optional[str]:
            if isinstance(level_val, str) and level_val:
                return level_val
            if enabled_val is True:
                return "on"
            if enabled_val is False:
                return "off"
            return None

        effective_enabled: Optional[bool] = None
        effective_level_meta: Optional[str] = None

        if isinstance(harmony_effective_level, str) and harmony_effective_level:
            effective_enabled = True
            effective_level_meta = harmony_effective_level

        # Best-effort infer the effective control after provider hooks.
        # Prefer explicit provider-native knobs over our internal request vars.
        effort = kwargs.get("reasoning_effort")
        # A provider whose transport is not the public `reasoning_effort` kwarg (OpenRouter's
        # `reasoning` object) reports the effort it actually sent under this internal key.
        reported_effort = kwargs.get(THINKING_EFFECTIVE_EFFORT_KWARG)
        if isinstance(reported_effort, str) and reported_effort.strip():
            effort = reported_effort
        if isinstance(effort, str) and effort.strip():
            effort_norm = effort.strip().lower()
            # A declared effort OFF value (`thinking_control.effort_disable_value`,
            # HY V3 `no_think`) is "off", not a level named "no_think".
            effort_off = str(thinking_surfaces.effort_disable_value or "").strip().lower()
            if effort_norm == "none" or (effort_off and effort_norm == effort_off):
                effective_enabled = False
                effective_level_meta = None
            else:
                effective_enabled = True
                effective_level_meta = effort_norm

        think = kwargs.get("think")
        if isinstance(think, bool):
            effective_enabled = bool(think)
            if not think:
                effective_level_meta = None
        elif isinstance(think, str) and think.strip():
            effective_enabled = True
            effective_level_meta = think.strip().lower()

        anthropic_thinking = kwargs.get("thinking")
        if isinstance(anthropic_thinking, dict):
            typ = str(anthropic_thinking.get("type") or "").strip().lower()
            if typ == "disabled":
                effective_enabled = False
                effective_level_meta = None
            elif typ:
                effective_enabled = True
                output_config = kwargs.get("output_config")
                if isinstance(output_config, dict):
                    eff = output_config.get("effort")
                    if isinstance(eff, str) and eff.strip():
                        effective_level_meta = eff.strip().lower()

        # Honesty contract (ADR-0001): only report the requested state as *effective* when a real
        # control artifact was actually applied. Unhandled requests leave `thinking_effective`
        # unset — the model/server default remains in effect, and a RuntimeWarning was emitted above.
        if effective_enabled is None:
            if enabled is False and handled_enable_disable:
                effective_enabled = False
            elif (enabled is True or effective_level is not None) and (
                handled_enable_disable or handled_level
            ):
                effective_enabled = True

        if effective_level_meta is None and effective_level is not None and handled_level:
            effective_level_meta = effective_level

        thinking_requested = _request_repr(requested_enabled, requested_level)
        thinking_effective: Optional[str]
        if effective_enabled is False:
            thinking_effective = "off"
        elif isinstance(effective_level_meta, str) and effective_level_meta:
            thinking_effective = effective_level_meta
        elif effective_enabled is True:
            thinking_effective = "on"
        else:
            thinking_effective = None

        thinking_meta: Dict[str, Any] = {
            "thinking_requested": thinking_requested,
            "thinking_effective": thinking_effective,
            "thinking_level_requested": requested_level,
            "thinking_level_effective": effective_level_meta,
            "thinking_supported_levels": list(reasoning_levels) if reasoning_levels else None,
            "thinking_handled_enable_disable": bool(handled_enable_disable),
            "thinking_handled_level": bool(handled_level),
            "thinking_supports_output": bool(supports_reasoning_output),
            "thinking_supports_control": bool(supports_reasoning_control),
        }
        # Keep metadata clean (omit nulls).
        thinking_meta = {k: v for k, v in thinking_meta.items() if v is not None}

        return prompt, messages, system_prompt, kwargs, thinking_meta

    def _apply_provider_thinking_kwargs(
        self,
        *,
        enabled: Optional[bool],
        level: Optional[str],
        kwargs: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], bool]:
        """Provider-specific thinking knob hook (default: unsupported)."""
        _ = (enabled, level)
        return kwargs, False

    def _wants_assistant_prefill_disable(self, provider_handling: ThinkingControlHandling) -> bool:
        """Whether BaseProvider should append the asset-declared assistant-prefill "off"
        marker as a trailing assistant MESSAGE for thinking="off".

        Default False: providers that serialize prompts themselves (MLX, HF) place the
        marker at the true generation boundary in their own renderers, and servers that
        render a trailing assistant message as a CLOSED turn would not be disabled by it.
        LM Studio overrides this (it continues a trailing assistant message as a prefill).
        """
        _ = provider_handling
        return False

    def _supports_developer_messages(self) -> bool:
        """Return True when the provider API can accept OpenAI `developer` messages directly."""
        return False

    @staticmethod
    def _message_content_to_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    typ = str(item.get("type") or "").strip()
                    if typ == "text" and item.get("text") is not None:
                        parts.append(str(item.get("text") or ""))
                    elif item.get("text") is not None:
                        parts.append(str(item.get("text") or ""))
                    else:
                        try:
                            parts.append(json.dumps(item, ensure_ascii=False))
                        except Exception:
                            parts.append(str(item))
                elif hasattr(item, "type") and getattr(item, "text", None) is not None:
                    parts.append(str(getattr(item, "text") or ""))
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part)
        try:
            return json.dumps(content, ensure_ascii=False)
        except Exception:
            return str(content)

    def _normalize_developer_messages(
        self,
        messages: Optional[List[Dict[str, Any]]],
        system_prompt: Optional[str],
    ) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
        """Normalize OpenAI `developer` messages for providers that only support system/user roles."""
        if not isinstance(messages, list) or not messages:
            return messages, system_prompt
        if self._supports_developer_messages():
            return messages, system_prompt

        developer_parts: List[str] = []
        normalized_messages: List[Dict[str, Any]] = []
        changed = False

        for msg in messages:
            if not isinstance(msg, dict):
                normalized_messages.append(msg)
                continue
            role = msg.get("role")
            role_norm = str(role or "").strip().lower()
            if role_norm != "developer":
                normalized_messages.append(dict(msg))
                continue

            changed = True
            text = self._message_content_to_text(msg.get("content")).strip()
            if text:
                developer_parts.append(text)

        if not changed:
            return messages, system_prompt

        prompt_parts: List[str] = []
        if isinstance(system_prompt, str) and system_prompt.strip():
            prompt_parts.append(system_prompt.strip())
        prompt_parts.extend(developer_parts)
        merged_system_prompt = "\n\n".join(prompt_parts) if prompt_parts else system_prompt

        return normalized_messages, merged_system_prompt

    @staticmethod
    def _normalize_system_prompt_alias(
        system_prompt: Optional[str],
        kwargs: Dict[str, Any],
        *,
        stacklevel: int,
    ) -> Optional[str]:
        """Accept `system=` as a warned alias for `system_prompt=` at the provider boundary."""
        if "system" not in kwargs:
            return system_prompt

        system_alias = kwargs.pop("system")
        if system_prompt is None:
            warnings.warn(
                "`system=` is accepted as an alias for `system_prompt=`, but `system_prompt=` is the "
                "preferred AbstractCore parameter.",
                UserWarning,
                stacklevel=stacklevel,
            )
            return system_alias

        warnings.warn(
            "Both `system_prompt=` and `system=` were provided; using `system_prompt=` and ignoring `system=`.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return system_prompt

    @staticmethod
    def _is_acore_output_request(output: Any) -> bool:
        """Return True when ``output`` is an AbstractCore multimodal selector."""
        return is_output_request(output)

    @staticmethod
    def _normalize_output_specs(output: Any) -> List[Dict[str, Any]]:
        return normalize_output_specs(output)

    @staticmethod
    def _normalize_output_spec(output: Any) -> Dict[str, Any]:
        return normalize_output_spec(output)

    @classmethod
    def _output_request_with_progress_callbacks(
        cls,
        output: Any,
        callbacks: Dict[str, Any],
    ) -> Tuple[Any, bool]:
        """Attach top-level generated-media progress callbacks to output specs."""
        effective_callbacks = {
            str(key): value for key, value in callbacks.items() if value is not None
        }
        if not effective_callbacks or not cls._is_acore_output_request(output):
            return output, False

        specs = cls._normalize_output_specs(output)
        changed = False
        patched_specs: List[Dict[str, Any]] = []
        for spec in specs:
            patched = dict(spec)
            modality = str(patched.get("modality") or "").strip().lower()
            if modality in {"image", "video"}:
                nested_extra = patched.get("extra")
                nested_keys = set(nested_extra) if isinstance(nested_extra, dict) else set()
                for key, value in effective_callbacks.items():
                    if key in patched or key in nested_keys:
                        continue
                    patched[key] = value
                    changed = True
            patched_specs.append(patched)

        if not changed:
            return output, False
        if isinstance(output, (list, tuple)):
            return patched_specs, True
        return patched_specs[0], True

    @staticmethod
    def _coerce_media_items(media: Any) -> List[Any]:
        if media is None:
            return []
        if isinstance(media, (str, bytes, bytearray, dict)) or hasattr(media, "media_type"):
            return [media]
        if isinstance(media, Sequence):
            return list(media)
        return [media]

    def _route_defaults_scope(self) -> Dict[str, Any]:
        scoped = getattr(self, "_abstractcore_capability_defaults", None)
        return dict(scoped) if isinstance(scoped, dict) else {}

    def _build_generate_request(
        self,
        *,
        prompt: Any,
        request: Any,
        text: Any,
        messages: Any,
        media: Any,
    ) -> GenerateRequest:
        return normalize_generate_request(
            prompt=prompt,
            request=request,
            text=text,
            messages=messages,
            media=media,
        )

    def _resolve_generate_route(
        self,
        *,
        request: GenerateRequest,
        output: Any,
        thinking: Any,
        kwargs: Dict[str, Any],
    ):
        explicit_text_route = {
            "provider": kwargs.get("_provider"),
            "model": kwargs.get("_model"),
            "base_url": kwargs.get("base_url"),
        }
        explicit_input_routes: Dict[str, Dict[str, Any]] = {}
        voice_override = {
            "provider": kwargs.get("stt_provider", kwargs.get("audio_provider")),
            "model": kwargs.get("stt_model", kwargs.get("audio_model")),
        }
        if any(value is not None for value in voice_override.values()):
            explicit_input_routes["input.voice"] = voice_override

        route = resolve_generate_route(
            request=request,
            output=output,
            scoped_routes=self._route_defaults_scope(),
            resolver=getattr(self, "resolve_capability_default", None),
            config_file=getattr(self, "_abstractcore_config_file", None),
            explicit_text_route=explicit_text_route,
            explicit_input_routes=explicit_input_routes,
            explicit_reasoning=thinking,
        )
        return self._scope_configured_reasoning(route, kwargs)

    def _scope_configured_reasoning(self, route: Any, kwargs: Dict[str, Any]) -> Any:
        """Keep a CONFIGURED reasoning default on the route only when this call adopts it.

        The precedence for one call's reasoning, highest first:

        1. `thinking=` passed by the caller (including "auto", which means "no control").
        2. A provider-native reasoning field passed by the caller
           (`EXPLICIT_REASONING_KWARGS`, e.g. `reasoning_effort="high"`), sent as given.
        3. The reasoning effort configured on the text route (capability defaults),
           only when that route row describes THIS instance: a row naming another
           provider or another model was configured for that backend, and its level is
           not a fact about this one. A reasoning-only row (no provider, no model)
           applies to every instance.
        4. Nothing: the model/server default.

        Defect fixed 2026-10-25: a machine configured `reasoning: minimal` on the
        `endpoint:airelay / gpt-5.6-luna` text route turned every call that named no
        `thinking=` into thinking="minimal" — including `generate(reasoning_effort="high")`
        (the unified mapping then overwrote the caller's field and sent "low") and calls
        on instances for entirely different providers and models.

        A route whose default is not adopted keeps `reasoning=None` and records why in
        `reasoning_source` (`not_applied:<reason>`), so the route summary carried in
        response metadata stays truthful.
        """
        reasoning = getattr(route, "reasoning", None)
        source = getattr(route, "reasoning_source", None)
        if reasoning is None or source == "explicit":
            return route
        kw = kwargs if isinstance(kwargs, dict) else {}
        native = next((k for k in EXPLICIT_REASONING_KWARGS if kw.get(k) is not None), None)
        if native is not None:
            return dataclasses_replace(route, reasoning=None, reasoning_source=f"not_applied:explicit_{native}")
        mismatch = self._route_identity_mismatch(getattr(route, "text_route", None))
        if mismatch is not None:
            return dataclasses_replace(route, reasoning=None, reasoning_source=f"not_applied:route_{mismatch}_differs")
        return route

    def _route_identity_mismatch(self, text_route: Any) -> Optional[str]:
        """"provider" / "model" when the resolved text route names another backend, else None.

        Provider names compare case-insensitively against every name this instance
        answers to: its provider id, and for an endpoint profile its virtual provider id
        (`endpoint:<id>`) and provider family. An instance that does not know its own
        provider or model cannot contradict the row on that field.
        """
        if text_route is None:
            return None
        route_provider = str(getattr(text_route, "provider", None) or "").strip().lower()
        if route_provider:
            names = {
                str(v).strip().lower()
                for v in (
                    getattr(self, "provider", None),
                    getattr(self, "_abstractcore_virtual_provider", None),
                    getattr(self, "_abstractcore_provider_family", None),
                )
                if isinstance(v, str) and v.strip()
            }
            if names and route_provider not in names:
                return "provider"
        route_model = str(getattr(text_route, "model", None) or "").strip().lower()
        own_model = str(getattr(self, "model", None) or "").strip().lower()
        if route_model and own_model and route_model != own_model:
            return "model"
        return None

    @staticmethod
    def _media_role(item: Any) -> Optional[str]:
        role = None
        if isinstance(item, dict):
            role = item.get("role")
            if role is None and isinstance(item.get("metadata"), dict):
                role = item["metadata"].get("role")
        elif hasattr(item, "metadata"):
            metadata = getattr(item, "metadata", None)
            if isinstance(metadata, dict):
                role = metadata.get("role")
        if isinstance(role, str) and role.strip():
            return role.strip().lower()
        return None

    @staticmethod
    def _media_type(item: Any, *, fallback: Optional[str] = None) -> Optional[str]:
        if isinstance(item, dict):
            raw = item.get("media_type", item.get("mediaType"))
            if raw is None:
                raw = item.get("type")
            if isinstance(raw, str) and raw.strip().lower() in {
                "image",
                "audio",
                "video",
                "document",
                "text",
            }:
                return raw.strip().lower()
            mime = item.get("mime_type", item.get("mimeType", item.get("mime")))
            if mime is None:
                mime = item.get("content_type", item.get("contentType"))
            path = item.get("file_path", item.get("filePath", item.get("path")))
        elif hasattr(item, "media_type"):
            raw = getattr(item, "media_type", None)
            value = getattr(raw, "value", raw)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
            mime = getattr(item, "mime_type", None)
            path = getattr(item, "file_path", None)
        elif isinstance(item, (bytes, bytearray)):
            return fallback
        else:
            mime = None
            path = item if isinstance(item, str) else None

        if isinstance(mime, str):
            ml = mime.lower()
            if ml.startswith("image/"):
                return "image"
            if ml.startswith("audio/"):
                return "audio"
            if ml.startswith("video/"):
                return "video"
            if ml.startswith("text/"):
                return "text"

        if isinstance(path, str) and path.strip():
            import mimetypes

            guessed, _ = mimetypes.guess_type(path)
            if isinstance(guessed, str):
                gl = guessed.lower()
                if gl.startswith("image/"):
                    return "image"
                if gl.startswith("audio/"):
                    return "audio"
                if gl.startswith("video/"):
                    return "video"
                if gl.startswith("text/"):
                    return "text"
        return fallback

    @staticmethod
    def _media_payload(item: Any) -> Any:
        def _maybe_decode_base64(content: Any, content_format: Any) -> Any:
            raw_format = getattr(content_format, "value", content_format)
            if not (isinstance(raw_format, str) and raw_format.strip().lower() == "base64"):
                return content
            if isinstance(content, (bytes, bytearray)):
                return bytes(content)
            if isinstance(content, str):
                raw = content.strip()
                if "," in raw and raw.lower().startswith("data:"):
                    raw = raw.split(",", 1)[1]
                return base64.b64decode("".join(raw.split()), validate=False)
            return content

        if isinstance(item, dict):
            for key in ("file_path", "filePath", "path"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    return value
            if "content" in item:
                return _maybe_decode_base64(
                    item.get("content"),
                    item.get("content_format", item.get("contentFormat")),
                )
            return item
        if hasattr(item, "file_path") and getattr(item, "file_path", None):
            return getattr(item, "file_path")
        if hasattr(item, "content"):
            return _maybe_decode_base64(
                getattr(item, "content"), getattr(item, "content_format", None)
            )
        return item

    def _context_media_for_text_generation(self, media: Any) -> Any:
        """Return only media explicitly marked as text-model context."""
        items = self._coerce_media_items(media)
        if not items:
            return None
        context_items = [item for item in items if self._media_role(item) == "context"]
        return context_items or None

    @staticmethod
    def _output_plugin_kwargs(
        spec: Dict[str, Any], *, exclude: Optional[set[str]] = None
    ) -> Dict[str, Any]:
        return output_plugin_kwargs(spec, exclude=exclude)

    @staticmethod
    def _output_generation_count(spec: Dict[str, Any]) -> int:
        raw = spec.get("count", spec.get("n"))
        if raw is None:
            return 1
        try:
            count = int(raw)
        except Exception as exc:
            raise ValueError("Vision output count must be an integer >= 1.") from exc
        if count < 1:
            raise ValueError("Vision output count must be >= 1.")
        return count

    @staticmethod
    def _output_generation_seeds(spec: Dict[str, Any]) -> Optional[List[int]]:
        raw = spec.get("seeds")
        if raw is None:
            return None
        if isinstance(raw, str):
            parts = [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
            if not parts:
                raise ValueError("Vision output seeds cannot be empty.")
            try:
                return [int(part) for part in parts]
            except Exception as exc:
                raise ValueError("Vision output seeds must be integers.") from exc
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Vision output seeds must be a list of integers.")
        try:
            seeds = [int(value) for value in raw]
        except Exception as exc:
            raise ValueError("Vision output seeds must be integers.") from exc
        if not seeds:
            raise ValueError("Vision output seeds cannot be empty.")
        return seeds

    @staticmethod
    def _artifact_or_data(
        value: Any,
    ) -> tuple[Optional[bytes], Optional[Dict[str, Any]], Dict[str, Any]]:
        def _carried(obj: Any) -> Dict[str, Any]:
            # What a result object says about itself: bytes subclasses such as
            # AbstractMusic's GeneratedAudioBytes carry `.metadata` and `.mime_type`.
            carried = getattr(obj, "metadata", None)
            out = dict(carried) if isinstance(carried, dict) else {}
            for attr in ("mime_type", "content_type"):
                raw = getattr(obj, attr, None)
                if isinstance(raw, str) and raw.strip() and attr not in out:
                    out[attr] = raw.strip()
            return out

        if isinstance(value, (bytes, bytearray)):
            return bytes(value), None, _carried(value)
        if is_artifact_ref(value):
            # A ref a plugin stored itself: its `metadata` (what the backend reported)
            # and the reporting keys set next to it (`backend_id`, ...).
            ref = dict(value)
            meta = dict(ref["metadata"]) if isinstance(ref.get("metadata"), dict) else {}
            for key in ("backend_id", "provider", "model", "model_id", "content_type", "mime_type"):
                if ref.get(key) is not None:
                    meta[key] = ref[key]
            return None, ref, meta
        if isinstance(value, dict):
            for key in ("data", "bytes", "content"):
                content = value.get(key)
                if isinstance(content, (bytes, bytearray)):
                    meta = _carried(content)
                    outer = {k: v for k, v in value.items() if k != key}
                    nested = outer.pop("metadata", None)
                    if isinstance(nested, dict):
                        meta.update(nested)
                    meta.update(outer)
                    return bytes(content), None, meta
            return None, dict(value) if is_artifact_ref(value) else None, dict(value)
        content = getattr(value, "data", None)
        if isinstance(content, (bytes, bytearray)):
            metadata = getattr(value, "metadata", None)
            meta = dict(metadata) if isinstance(metadata, dict) else {}
            for attr, key in (("mime_type", "mime_type"), ("content_type", "content_type")):
                raw = getattr(value, attr, None)
                if raw is not None and key not in meta:
                    meta[key] = raw
            return bytes(content), None, meta
        return None, None, {"value": value}

    def _add_generated_media_items(
        self,
        *,
        result: MultimodalGenerateResponse,
        output_key: str,
        modality: str,
        task_name: str,
        raws: List[Any],
        spec: Dict[str, Any],
        artifact_store: Optional[Any],
        default_format: str,
    ) -> None:
        capability_backend = self.vision if modality in {"image", "video"} else None
        for raw in raws:
            data, artifact_ref, metadata = self._artifact_or_data(raw)
            fmt = str(spec.get("format") or default_format).strip().lower() or default_format
            content_type = str(
                metadata.get("content_type") or metadata.get("mime_type") or f"{modality}/{fmt}"
            )
            if artifact_ref is None:
                data, stored_ref = self._store_generated_data(
                    data,
                    artifact_store=artifact_store,
                    content_type=content_type,
                    spec=spec,
                )
                artifact_ref = stored_ref
            item = GeneratedItem(
                modality=modality,
                task=task_name,
                data=data,
                artifact_ref=artifact_ref,
                content_type=content_type,
                format=fmt,
                backend_id=getattr(capability_backend, "backend_id", None),
                provider=str(
                    spec.get("provider")
                    or getattr(capability_backend, "backend_id", None)
                    or self.__class__.__name__
                ),
                model=str(spec.get("model") or self.model),
                metadata=metadata,
            )
            result.add_output(output_key, item)

    @staticmethod
    def _artifact_ref_from_store_result(value: Any) -> Optional[Dict[str, Any]]:
        if is_artifact_ref(value):
            return dict(value)
        if isinstance(value, str) and value.strip():
            return {"$artifact": value.strip()}
        raw = getattr(value, "artifact_id", None)
        if isinstance(raw, str) and raw.strip():
            return {"$artifact": raw.strip()}
        return None

    @staticmethod
    def _store_generated_data(
        data: Optional[bytes],
        *,
        artifact_store: Optional[Any],
        content_type: str,
        spec: Dict[str, Any],
    ) -> tuple[Optional[bytes], Optional[Dict[str, Any]]]:
        if data is None or artifact_store is None:
            return data, None
        store = getattr(artifact_store, "store", None)
        if not callable(store):
            return data, None
        stored = store(
            bytes(data),
            content_type=content_type,
            run_id=spec.get("run_id"),
            tags=spec.get("tags") if isinstance(spec.get("tags"), dict) else None,
            artifact_id=(
                spec.get("artifact_id") if isinstance(spec.get("artifact_id"), str) else None
            ),
        )
        ref = BaseProvider._artifact_ref_from_store_result(stored)
        if ref is not None:
            return None, ref
        return data, None

    @staticmethod
    def _resource_id_from_clone_result(value: Any) -> tuple[str, Dict[str, Any]]:
        if isinstance(value, str) and value.strip():
            return value.strip(), {"raw": value}
        if isinstance(value, dict):
            for key in ("resource_id", "voice_id", "id", "name"):
                raw = value.get(key)
                if isinstance(raw, str) and raw.strip():
                    return raw.strip(), dict(value)
            voice = value.get("voice")
            if isinstance(voice, dict):
                for key in ("resource_id", "voice_id", "id", "name"):
                    raw = voice.get(key)
                    if isinstance(raw, str) and raw.strip():
                        return raw.strip(), dict(value)
        for key in ("resource_id", "voice_id", "id", "name"):
            raw = getattr(value, key, None)
            if isinstance(raw, str) and raw.strip():
                return raw.strip(), {"raw": value}
        raise ValueError("Voice clone backend did not return a usable voice id.")

    def _generate_multimodal_response(
        self,
        *,
        prompt: str,
        output: Any,
        media: Any,
        stream: bool,
        response_model: Optional[Type[BaseModel]],
        artifact_store: Optional[Any],
        partial: bool,
        text_generation_kwargs: Dict[str, Any],
    ) -> MultimodalGenerateResponse:
        specs = self._normalize_output_specs(output)
        if (
            any(s.get("modality") == "text" and not s.get("task") for s in specs)
            and not str(prompt or "").strip()
        ):
            audio_items = [
                item
                for item in self._coerce_media_items(media)
                if self._media_type(
                    item, fallback="audio" if isinstance(item, (bytes, bytearray)) else None
                )
                == "audio"
            ]
            if audio_items:
                for spec in specs:
                    if spec.get("modality") == "text" and not spec.get("task"):
                        spec["task"] = "transcription"
        if stream:
            raise ValueError(
                "generate(..., output=...) does not support stream=True for non-text outputs yet."
            )
        if response_model is not None and any(s.get("modality") != "text" for s in specs):
            raise ValueError("response_model cannot be combined with non-text multimodal outputs.")

        text_specs = [
            s for s in specs if s.get("modality") == "text" and s.get("task") != "transcription"
        ]
        non_text_specs = [
            s
            for s in specs
            if not (s.get("modality") == "text" and s.get("task") != "transcription")
        ]
        if len(text_specs) > 1 and any("source" not in s for s in non_text_specs):
            raise ValueError(
                "Multiple text outputs require explicit source binding for non-text outputs."
            )

        result = MultimodalGenerateResponse(
            metadata={"model": self.model, "provider": self.__class__.__name__}
        )

        generated_text: Optional[GenerateResponse] = None
        if text_specs and len(specs) > 1:
            text_kwargs = dict(text_generation_kwargs)
            text_kwargs["media"] = self._context_media_for_text_generation(media)
            generated_text = self.generate_with_telemetry(
                prompt=prompt,
                stream=False,
                **text_kwargs,
            )
            if not isinstance(generated_text, GenerateResponse):
                raise ValueError("Text output generation did not return GenerateResponse.")
            result.text = generated_text

        if (
            len(specs) == 1
            and specs[0].get("modality") == "text"
            and specs[0].get("task") != "transcription"
        ):
            generated_text = self.generate_with_telemetry(
                prompt=prompt,
                stream=False,
                **dict(text_generation_kwargs),
            )
            if not isinstance(generated_text, GenerateResponse):
                raise ValueError("Text output generation did not return GenerateResponse.")
            result.text = generated_text
            return result

        for spec in non_text_specs:
            try:
                source_text = str(spec.get("text") or spec.get("prompt") or "")
                if not source_text:
                    source = spec.get("source")
                    if source and generated_text is None:
                        raise ValueError(
                            f"Unknown text source {source!r}; no generated text output is available."
                        )
                    if generated_text is not None:
                        source_text = str(generated_text.content or "")
                    else:
                        source_text = str(prompt or "")
                self._run_multimodal_spec(
                    result=result,
                    spec=spec,
                    prompt=source_text,
                    media=media,
                    artifact_store=artifact_store,
                )
            except Exception as e:
                if partial:
                    from ..core.multimodal_generation import GenerationIssue

                    result.errors.append(
                        GenerationIssue(
                            modality=str(spec.get("modality") or "unknown"),
                            task=str(spec.get("task") or "unknown"),
                            message=f"{type(e).__name__}: {e}",
                        )
                    )
                    continue
                raise

        return result

    def _run_multimodal_spec(
        self,
        *,
        result: MultimodalGenerateResponse,
        spec: Dict[str, Any],
        prompt: str,
        media: Any,
        artifact_store: Optional[Any],
    ) -> None:
        modality = str(spec.get("modality") or "").lower()
        if modality == "image":
            self._run_image_output(
                result=result, spec=spec, prompt=prompt, media=media, artifact_store=artifact_store
            )
            return
        if modality == "video":
            self._run_video_output(
                result=result, spec=spec, prompt=prompt, media=media, artifact_store=artifact_store
            )
            return
        if modality == "voice":
            self._run_voice_output(
                result=result, spec=spec, prompt=prompt, media=media, artifact_store=artifact_store
            )
            return
        if modality == "music":
            self._run_music_output(
                result=result, spec=spec, prompt=prompt, media=media, artifact_store=artifact_store
            )
            return
        if modality == "scene3d":
            self._run_scene3d_output(
                result=result, spec=spec, prompt=prompt, media=media, artifact_store=artifact_store
            )
            return
        if modality == "text" and spec.get("task") == "transcription":
            self._run_transcription_output(
                result=result, spec=spec, media=media, artifact_store=artifact_store
            )
            return
        if modality == "decision":
            self._run_decision_output(result=result, spec=spec, prompt=prompt)
            return
        raise ValueError(f"Unsupported multimodal output modality: {modality!r}")

    # ------------------------------------------------------------------
    # Decision output (text in -> calibrated typed decisions out)
    # ------------------------------------------------------------------

    @staticmethod
    def _bind_decision_questions(specs: List[Dict[str, Any]], kwargs: Dict[str, Any]) -> None:
        """``generate(state, output="decision", questions={...})``: move the top-level
        ``questions`` (and an optional ``state``) into the decision spec so the call
        reads naturally and the text lane never sees them."""
        decision_specs = [s for s in specs if str(s.get("modality") or "").lower() == "decision"]
        if not decision_specs:
            return
        questions = kwargs.pop("questions", None)
        state = kwargs.pop("state", None)
        for spec in decision_specs:
            if questions is not None and "questions" not in spec:
                spec["questions"] = questions
            if state is not None and "state" not in spec:
                spec["state"] = state

    def _answers_decisions_itself(self) -> bool:
        """True when this instance's own model is a decision model (a local Kev / Lev / Laya
        checkpoint on huggingface or mlx, or a decisions-only provider such as `typesafe`)."""
        if getattr(self, "_decision_model", None) is not None or callable(getattr(self, "_build_decision_model", None)):
            return True
        from ..decision import is_decision_model
        from ..decision.pool import serves_decisions_only

        provider = str(getattr(self, "provider", "") or "").strip().lower()
        if serves_decisions_only(provider):
            return True
        model = str(getattr(self, "model", "") or "").strip()
        return provider in {"huggingface", "mlx"} and bool(model) and is_decision_model(model, provider)

    def _decisions_stay_on_this_model(self, specs: List[Dict[str, Any]], output_routes: List[Any]) -> None:
        """A decision model answers its own decisions: the `output.decision` default is for
        instances that cannot decide (a text model). When the request names no decision
        provider or model and this instance's model is a decision model, the default's
        provider, model, endpoint and options are taken back off the spec, so
        `_decision_route` picks this model (a `typesafe` default no longer sends a local Kev
        instance's document to the hosted service). A route the request names still wins."""
        decision_specs = [s for s in specs if str(s.get("modality") or "").lower() == "decision"]
        decision_routes = [r for r in output_routes if getattr(r, "route_key", None) == "output.decision"]
        if not decision_specs or len(decision_specs) != len(decision_routes):
            return
        if not self._answers_decisions_itself():
            return
        for spec, route in zip(decision_specs, decision_routes):
            sources = dict(getattr(route, "field_sources", {}) or {})
            if sources.get("provider") == "explicit" or sources.get("model") == "explicit":
                continue
            for key in ("provider", "model", "base_url"):
                if sources.get(key) not in (None, "explicit"):
                    spec.pop(key, None)
            if sources.get("options") not in (None, "explicit"):
                for key, value in dict(getattr(route, "options", {}) or {}).items():
                    if spec.get(key) == value:  # the default's option, applied to the spec
                        spec.pop(key, None)

    def _decision_load_kwargs(self) -> Dict[str, Any]:
        """Provider-specific options for ``load_decision_model`` (device, precision...)."""
        return {}

    def decision_model(self) -> Any:
        """The loaded decision model behind this provider (``abstractcore.decision.DecisionModel``).

        Built on first use from the provider's own model handle; only the local
        providers (huggingface: transformers or GGUF; mlx) can run one."""
        existing = getattr(self, "_decision_model", None)
        if existing is not None:
            return existing
        from ..decision import is_decision_model, load_decision_model

        builder = getattr(self, "_build_decision_model", None)
        if callable(builder):
            self._decision_model = builder()
            return self._decision_model
        provider = str(getattr(self, "provider", "") or "").lower()
        if provider not in {"huggingface", "mlx"}:
            raise ValueError(
                "output='decision' needs a decision model and none is configured: set the default once with "
                "`abstractcore config set-default output.decision --provider mlx --model jaredpalmer/kev-4b` "
                "(or huggingface + ggml-org/Kev-4B-GGUF:Q4_K_M, or typesafe + jev-latest), or pass "
                f"model='provider/model' on the request; the {provider or self.__class__.__name__!r} text provider cannot run one itself."
            )
        if not is_decision_model(self.model):
            raise ValueError(
                f"{self.model!r} is not a decision model. Decision output needs a Kev-family checkpoint "
                "(a LoRA adapter with head.pt, an AbstractCore decision conversion, or a decision GGUF), "
                "for example jaredpalmer/kev-4b or ggml-org/Kev-4B-GGUF:Q4_K_M."
            )
        options = dict(self._decision_load_kwargs())
        # `decision_<option>=` constructor kwargs reach the decision loader (prefix_cache_size, n_ctx,
        # temperature, adapter_scale, truncate_states, ...): create_llm("mlx", model=..., decision_prefix_cache_size=0).
        options.update(getattr(self, "_decision_options", {}) or {})
        self._decision_model = load_decision_model(provider, self.model, **options)
        return self._decision_model

    def _decision_route(self, spec: Dict[str, Any]) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        """`(provider, model, load options)` of the resident decision model a spec asks for,
        or None when this provider's own decision model is meant.

        A `model` written as `provider/model` names its own provider (it wins over the
        provider the route resolver copied from the `output.decision` default); a bare
        model picks the local engine (`decision.pool.parse_handle`); `kev-latest` /
        `jev-latest` reuse the most recently used resident model, unless the route names a
        provider that serves decisions only (`typesafe`, `systemone`): there they are the
        hosted model's own name (`typesafe` + `jev-latest` is TypeSafe's Jev).
        """
        from ..decision.pool import ALIASES, latest, parse_handle, serves_decisions_only, split_handle

        route_provider = str(spec.get("provider") or "").strip().lower()
        route_model = str(spec.get("model") or "").strip()
        own_provider = str(getattr(self, "provider", "") or "").strip().lower()
        own_model = str(getattr(self, "model", "") or "").strip()
        if route_model.lower() in ALIASES and not serves_decisions_only(route_provider):
            resident = latest()
            if resident is None:
                raise ValueError(
                    f"model={route_model!r} names no resident decision model yet; pass provider/model "
                    "(for example mlx/jaredpalmer/kev-4b) or configure the output.decision default."
                )
            route_provider, route_model = resident
        elif route_model:
            handle_provider, handle_model = split_handle(route_model)
            if handle_provider:
                route_provider, route_model = handle_provider, handle_model
            elif not route_provider:
                route_provider, route_model = parse_handle(route_model)
        if not route_model:
            if route_provider and route_provider != own_provider:
                raise ValueError(
                    f"output.decision names provider {route_provider!r} without a model; set the default with "
                    "`abstractcore config set-default output.decision --provider <provider> --model <model>` "
                    "or pass model= on the request."
                )
            return None
        if route_provider == own_provider and route_model == own_model:
            return None
        # Route options land flat on the spec (`decision_prefix_cache_size`, `decision_n_ctx`, ...).
        options = {key: value for key, value in spec.items() if isinstance(key, str) and key.startswith("decision_")}
        return route_provider, route_model, options

    @contextlib.contextmanager
    def _decision_model_in_use(self, spec: Dict[str, Any]) -> Iterator[Any]:
        """The decision model a spec asks for (`_decision_route`), held in use for the request
        so the pool defers evictions and unloads until the block ends."""
        from ..decision.pool import use

        route = self._decision_route(spec)
        if route is None:
            yield self.decision_model()
            return
        provider, model, options = route
        with use(provider, model, **options) as llm:
            yield llm.decision_model()

    def _run_decision_output(
        self,
        *,
        result: MultimodalGenerateResponse,
        spec: Dict[str, Any],
        prompt: str,
    ) -> None:
        questions = spec.get("questions")
        if not questions:
            raise ValueError(
                "output='decision' needs questions=: a mapping of question name to a question "
                "({'type': 'choice'|'noul'|'score', 'instructions': ..., 'criteria': ...}, or the "
                "shorthand: a string for a yes/no question, a list of option names for a choice)."
            )
        state = spec.get("state")
        if state is None:
            state = prompt
        if state is None or (isinstance(state, str) and not state.strip()):
            raise ValueError("output='decision' needs a state: the document the questions are about (the prompt).")
        with self._decision_model_in_use(spec) as model:
            response = model.decide(state, questions, truncate=spec.get("truncate"))
        result.decision = response
        wire = response.to_systemone()
        result.metadata["decision"] = wire
        result.metadata["content"] = json.dumps(wire["answers"], ensure_ascii=False)
        result.metadata["model"] = response.model
        result.metadata["decision_provider"] = response.provider
        result.metadata["decision_backend"] = response.backend
        result.metadata["decision_precision"] = response.precision

    def _run_image_output(
        self,
        *,
        result: MultimodalGenerateResponse,
        spec: Dict[str, Any],
        prompt: str,
        media: Any,
        artifact_store: Optional[Any],
    ) -> None:
        items = self._coerce_media_items(media)
        images = [
            item
            for item in items
            if self._media_type(
                item, fallback="image" if isinstance(item, (bytes, bytearray)) else None
            )
            == "image"
        ]
        roles = [(item, self._media_role(item)) for item in images]
        source_items = [item for item, role in roles if role == "source"]
        mask_items = [item for item, role in roles if role == "mask"]
        reference_like = [item for item, role in roles if role in {"reference", "style", "context"}]
        unroled = [item for item, role in roles if role is None]
        task = str(spec.get("task") or "").lower()

        if mask_items and not (source_items or unroled):
            raise ValueError("Image edit mask media requires one source image.")
        if len(mask_items) > 1:
            raise ValueError("Image edit supports at most one mask in v1.")
        if len(source_items) > 1:
            raise ValueError("Image edit supports at most one source image in v1.")

        should_upscale = task == "image_upscale"
        should_edit = task == "image_edit"
        if not task:
            if source_items or mask_items:
                should_edit = True
            elif len(unroled) == 1 and not reference_like and not mask_items:
                should_edit = True
            elif len(unroled) > 1:
                raise ValueError("Multiple image media items require explicit roles.")
        if mask_items and len(unroled) > 1:
            raise ValueError("Image edit with a mask requires exactly one source image.")
        if should_upscale:
            source = source_items[0] if source_items else (unroled[0] if unroled else None)
            if source is None:
                raise ValueError("Image upscale requires one source image.")
            if mask_items or reference_like:
                raise ValueError(
                    "Image upscale accepts one source image and no mask/reference images."
                )
            if len(source_items) + len(unroled) != 1:
                raise ValueError("Image upscale requires exactly one source image.")

        kwargs = self._output_plugin_kwargs(
            spec,
            exclude={
                "format",
                "content_type",
                "mime_type",
                "provider",
                "response_format",
                "count",
                "n",
                "seeds",
            },
        )
        if spec.get("provider") is not None:
            kwargs["provider"] = spec.get("provider")
        if artifact_store is not None:
            kwargs["artifact_store"] = artifact_store
        count = self._output_generation_count(spec)
        seeds = self._output_generation_seeds(spec)
        batch_requested = not should_upscale and (count > 1 or seeds is not None)

        if should_upscale:
            raw = self.vision.upscale_image(self._media_payload(source), **kwargs)
            task_name = "image_upscale"
        elif should_edit:
            kwargs = {k: v for k, v in kwargs.items() if k not in {"width", "height"}}
            source = source_items[0] if source_items else (unroled[0] if unroled else None)
            if source is None:
                raise ValueError("Image edit requires one source image.")
            mask = mask_items[0] if mask_items else None
            reference_payloads = [self._media_payload(item) for item in reference_like]
            if reference_payloads:
                nested_extra = kwargs.get("extra")
                if isinstance(nested_extra, dict):
                    merged_extra = dict(nested_extra)
                    existing = merged_extra.get("reference_images")
                    if existing is None:
                        merged_extra["reference_images"] = reference_payloads
                    elif isinstance(existing, (list, tuple)):
                        merged_extra["reference_images"] = list(existing) + reference_payloads
                    else:
                        merged_extra["reference_images"] = [existing] + reference_payloads
                    kwargs["extra"] = merged_extra
                else:
                    existing = kwargs.get("reference_images")
                    if existing is None:
                        kwargs["reference_images"] = reference_payloads
                    elif isinstance(existing, (list, tuple)):
                        kwargs["reference_images"] = list(existing) + reference_payloads
                    else:
                        kwargs["reference_images"] = [existing] + reference_payloads
            if batch_requested:
                raw = self.vision.i2i_batch(
                    prompt,
                    self._media_payload(source),
                    mask=self._media_payload(mask) if mask is not None else None,
                    count=count,
                    seeds=seeds,
                    **kwargs,
                )
            else:
                raw = self.vision.i2i(
                    prompt,
                    self._media_payload(source),
                    mask=self._media_payload(mask) if mask is not None else None,
                    **kwargs,
                )
            task_name = "image_edit"
        else:
            if batch_requested:
                raw = self.vision.t2i_batch(prompt, count=count, seeds=seeds, **kwargs)
            else:
                raw = self.vision.t2i(prompt, **kwargs)
            task_name = "image_generation"
        raws = list(raw) if isinstance(raw, list) else [raw]
        self._add_generated_media_items(
            result=result,
            output_key="image",
            modality="image",
            task_name=task_name,
            raws=raws,
            spec=spec,
            artifact_store=artifact_store,
            default_format="png",
        )

    def _run_video_output(
        self,
        *,
        result: MultimodalGenerateResponse,
        spec: Dict[str, Any],
        prompt: str,
        media: Any,
        artifact_store: Optional[Any],
    ) -> None:
        items = self._coerce_media_items(media)
        images = [
            item
            for item in items
            if self._media_type(
                item, fallback="image" if isinstance(item, (bytes, bytearray)) else None
            )
            == "image"
        ]
        roles = [(item, self._media_role(item)) for item in images]
        source_items = [item for item, role in roles if role == "source"]
        mask_items = [item for item, role in roles if role == "mask"]
        reference_like = [item for item, role in roles if role in {"reference", "style", "context"}]
        unroled = [item for item, role in roles if role is None]
        task = str(spec.get("task") or "").lower()

        if mask_items:
            raise ValueError("Video generation does not support mask media in v1.")
        if len(source_items) > 1:
            raise ValueError("Image-to-video supports at most one source image in v1.")

        should_i2v = task == "image_to_video"
        if task == "text_to_video":
            should_i2v = False
        elif not should_i2v:
            if source_items:
                should_i2v = True
            elif len(unroled) == 1 and not reference_like:
                should_i2v = True
            elif len(unroled) > 1:
                raise ValueError(
                    "Multiple image media items require explicit roles for image-to-video."
                )

        kwargs = self._output_plugin_kwargs(
            spec,
            exclude={
                "format",
                "content_type",
                "mime_type",
                "provider",
                "response_format",
                "count",
                "n",
                "seeds",
            },
        )
        if spec.get("provider") is not None:
            kwargs["provider"] = spec.get("provider")
        if artifact_store is not None:
            kwargs["artifact_store"] = artifact_store
        count = self._output_generation_count(spec)
        seeds = self._output_generation_seeds(spec)
        batch_requested = count > 1 or seeds is not None

        if should_i2v:
            source = source_items[0] if source_items else (unroled[0] if unroled else None)
            if source is None:
                raise ValueError("Image-to-video requires one source image.")
            if batch_requested:
                raw = self.vision.i2v_batch(
                    self._media_payload(source),
                    prompt=prompt,
                    count=count,
                    seeds=seeds,
                    **kwargs,
                )
            else:
                raw = self.vision.i2v(self._media_payload(source), prompt=prompt, **kwargs)
            task_name = "image_to_video"
        else:
            if batch_requested:
                raw = self.vision.t2v_batch(prompt, count=count, seeds=seeds, **kwargs)
            else:
                raw = self.vision.t2v(prompt, **kwargs)
            task_name = "text_to_video"
        raws = list(raw) if isinstance(raw, list) else [raw]
        self._add_generated_media_items(
            result=result,
            output_key="video",
            modality="video",
            task_name=task_name,
            raws=raws,
            spec=spec,
            artifact_store=artifact_store,
            default_format="mp4",
        )

    def _run_voice_output(
        self,
        *,
        result: MultimodalGenerateResponse,
        spec: Dict[str, Any],
        prompt: str,
        media: Any,
        artifact_store: Optional[Any],
    ) -> None:
        items = self._coerce_media_items(media)
        audio_items = [
            item
            for item in items
            if self._media_type(
                item, fallback="audio" if isinstance(item, (bytes, bytearray)) else None
            )
            == "audio"
        ]
        task = str(spec.get("task") or "").lower()
        voice_id = spec.get("voice_id", spec.get("voice"))
        if task in {"voice_clone", "clone"} or (audio_items and not task):
            if voice_id:
                raise ValueError(
                    "Voice output with audio media and voice/voice_id is ambiguous; set task='tts' or omit voice/voice_id."
                )
            if len(audio_items) != 1:
                raise ValueError("Voice cloning requires exactly one audio media item in v1.")
            kwargs = self._output_plugin_kwargs(
                spec, exclude={"voice", "voice_id", "format", "provider"}
            )
            if spec.get("provider") is not None:
                kwargs["provider"] = spec.get("provider")
            reference_text = kwargs.pop("reference_text", None)
            if reference_text is None and prompt:
                reference_text = prompt
            if artifact_store is not None:
                kwargs["artifact_store"] = artifact_store
            raw = self.voice.clone(
                self._media_payload(audio_items[0]),
                reference_text=reference_text,
                **kwargs,
            )
            resource_id, metadata = self._resource_id_from_clone_result(raw)
            voice_provider = str(
                spec.get("provider")
                or spec.get("tts_provider")
                or getattr(self.voice, "backend_id", None)
                or self.__class__.__name__
            )
            voice_model = spec.get("model") or spec.get("tts_model")
            result.add_resource(
                "voice",
                GeneratedResource(
                    modality="voice",
                    task="voice_clone",
                    resource_type="voice",
                    resource_id=resource_id,
                    name=str(spec.get("name")) if spec.get("name") is not None else None,
                    backend_id=getattr(self.voice, "backend_id", None),
                    provider=voice_provider,
                    model=str(voice_model) if voice_model is not None else None,
                    metadata=metadata,
                ),
            )
            return

        fmt = str(spec.get("format") or "wav")
        kwargs = self._output_plugin_kwargs(
            spec, exclude={"voice", "voice_id", "format", "provider"}
        )
        if spec.get("provider") is not None:
            kwargs["provider"] = spec.get("provider")
        kwargs["voice"] = str(voice_id) if voice_id is not None else None
        kwargs["format"] = fmt
        if audio_items:
            if len(audio_items) > 1:
                raise ValueError("Reference-guided TTS supports at most one audio reference in v1.")
            kwargs["reference_audio"] = self._media_payload(audio_items[0])
        if artifact_store is not None:
            kwargs["artifact_store"] = artifact_store
        raw = self.voice.tts(prompt, **kwargs)
        data, artifact_ref, metadata = self._artifact_or_data(raw)
        content_type = str(
            metadata.get("content_type") or metadata.get("mime_type") or f"audio/{fmt}"
        )
        voice_provider = str(
            spec.get("provider")
            or spec.get("tts_provider")
            or getattr(self.voice, "backend_id", None)
            or self.__class__.__name__
        )
        voice_model = (
            spec.get("model")
            or spec.get("tts_model")
            or metadata.get("model")
            or metadata.get("model_id")
        )
        tts_meta = metadata.get("abstractvoice_tts")
        if voice_model is None and isinstance(tts_meta, dict):
            voice_model = (
                tts_meta.get("model") or tts_meta.get("model_id") or tts_meta.get("tts_model")
            )
        if voice_model is None and voice_id is not None:
            voice_model = voice_id
        if artifact_ref is None:
            data, stored_ref = self._store_generated_data(
                data,
                artifact_store=artifact_store,
                content_type=content_type,
                spec=spec,
            )
            artifact_ref = stored_ref
        result.add_output(
            "voice",
            GeneratedItem(
                modality="voice",
                task="tts",
                data=data,
                artifact_ref=artifact_ref,
                content_type=content_type,
                format=fmt,
                backend_id=getattr(self.voice, "backend_id", None),
                provider=voice_provider,
                model=str(voice_model) if voice_model is not None else None,
                metadata=metadata,
            ),
        )

    def _stored_output_route_row(self, spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The stored `output.<modality>` route row this spec inherits (provider, model,
        options, source), or None when the spec names no routable generation or the route
        is explicitly not configured."""
        from ..config.capability_defaults import capability_route_key_for_output
        from ..core.generate_contract import resolve_capability_default_route

        key = capability_route_key_for_output(spec.get("modality"), spec.get("task"))
        row = (
            resolve_capability_default_route(
                key,
                scoped_routes=self._route_defaults_scope(),
                resolver=getattr(self, "resolve_capability_default", None),
                config_file=getattr(self, "_abstractcore_config_file", None),
            )
            if key
            else None
        )
        if not isinstance(row, dict) or row.get("source") == "not_configured":
            return None
        return row

    def _stored_output_route(self, spec: Dict[str, Any]) -> Any:
        """The stored `output.<modality>` route this spec inherits, as the capability
        registry's lowest selection level (`StoredRoute`); read here, once, and never
        written into the request's spec (`generate_contract.REGISTRY_ROUTED_MODALITIES`)."""
        from ..capabilities.registry import StoredRoute

        row = self._stored_output_route_row(spec)
        if row is None:
            return StoredRoute()
        return StoredRoute(provider=row.get("provider") or None, model=row.get("model") or None)

    def _stored_output_route_options(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """The `options` of the stored route this spec inherits ({} when none)."""
        row = self._stored_output_route_row(spec)
        options = row.get("options") if row is not None else None
        return dict(options) if isinstance(options, dict) else {}

    def _run_music_output(
        self,
        *,
        result: MultimodalGenerateResponse,
        spec: Dict[str, Any],
        prompt: str,
        media: Any,
        artifact_store: Optional[Any],
    ) -> None:
        items = self._coerce_media_items(media)
        audio_items = [
            item
            for item in items
            if self._media_type(
                item, fallback="audio" if isinstance(item, (bytes, bytearray)) else None
            )
            == "audio"
        ]
        if audio_items:
            raise ValueError(
                "Music generation does not accept audio media in v1; pass lyrics/text fields instead."
            )

        # No format named: none is sent, and the backend's own default applies (ElevenLabs
        # Music writes MP3 only); the result's MIME type is what is reported.
        fmt = str(spec.get("format") or spec.get("response_format") or "").strip().lower() or None
        response_format = str(spec.get("response_format") or "").strip().lower() or None
        if fmt and response_format and fmt != response_format:
            raise selection_refusal(
                "music",
                f"format={fmt!r} and response_format={response_format!r} disagree; send one.",
                named_by=NAMED_BY_REQUEST,
                named_by_source="format/response_format",
            )
        # A host configuration key (`music_duration_s`, any `music_*`) is not an `output.music`
        # route option: it would reach the backend as an unread request field. Refused naming
        # the route (409 on the server); the music facade refuses the same keys sent by the
        # request itself.
        route_options = self._stored_output_route_options(spec)
        for key in spec:
            if isinstance(key, str) and key.startswith("music_") and key in route_options and spec[key] == route_options[key]:
                raise selection_refusal(
                    "music",
                    f"`{key}` is the host's configuration key, not an output.music route option: set it on the host "
                    f"(create_llm(..., {key}=...) or the server's capability config) and remove the route option.",
                    named_by=NAMED_BY_STORED_ROUTE,
                    named_by_source=key,
                )
        # The request's own fields (selectors included) go to the music facade, which
        # resolves or refuses them; the stored `output.music` route goes BESIDE them
        # (`stored_route`), applied only to what the request and the host leave unnamed
        # (`CapabilityRegistry.select`).
        kwargs = self._output_plugin_kwargs(spec, exclude={"lyrics", "format", "response_format"})
        kwargs["stored_route"] = self._stored_output_route(spec)
        if artifact_store is not None:
            kwargs["artifact_store"] = artifact_store
        if fmt is not None:
            kwargs["format"] = fmt

        # The task as the request names it (the music facade resolves its aliases, `MUSIC_TASKS`,
        # or refuses the name); none named: none is sent, and the backend runs the selected
        # model's own task (text_to_music for a music model, text_to_audio for a sound-effect
        # model such as MOSS-SoundEffect) and reports it (`metadata["task"]`).
        named_task = str(spec.get("task") or "").strip().lower().replace("-", "_") or None
        raw = self.music.generate(
            prompt,
            task=named_task,
            lyrics=spec.get("lyrics"),
            **kwargs,
        )
        data, artifact_ref, metadata = self._artifact_or_data(raw)
        # A sound effect comes back as the `sound` output; music (text_to_music, lyrics_to_music)
        # as `music`: decided by the task that RAN, else the one named.
        ran_task = str(metadata.get("task") or "").strip().lower().replace("-", "_") or named_task or ""
        result_task = "sound_generation" if ran_task in _SOUND_TASK_NAMES else "music_generation"
        result_modality = "sound" if result_task == "sound_generation" else "music"
        content_type = str(
            metadata.get("content_type")
            or metadata.get("mime_type")
            or (f"audio/{'mpeg' if fmt == 'mp3' else fmt}" if fmt else None)
            or _sniff_audio_content_type(data)
            or "application/octet-stream"
        )
        fmt = fmt or _AUDIO_FORMAT_BY_CONTENT_TYPE.get(content_type.split(";", 1)[0].strip().lower())
        # The backend the registry SELECTED (the music facade reports it as `backend_id`),
        # never a plugin's claim; the model the backend REPORTS it ran (`model_id`), else
        # none: the model it was handed is `metadata["requested_model"]`, not an echo.
        backend_id = metadata.get("backend_id") if isinstance(metadata.get("backend_id"), str) else None
        music_provider = backend_id or self.__class__.__name__
        music_model = metadata.get("model_id") or metadata.get("model")
        if artifact_ref is None:
            data, stored_ref = self._store_generated_data(
                data,
                artifact_store=artifact_store,
                content_type=content_type,
                spec=spec,
            )
            artifact_ref = stored_ref
        result.add_output(
            result_modality,
            GeneratedItem(
                modality=result_modality,
                task=result_task,
                data=data,
                artifact_ref=artifact_ref,
                content_type=content_type,
                format=fmt,
                backend_id=backend_id,
                provider=music_provider,
                model=str(music_model) if music_model is not None else None,
                metadata=metadata,
            ),
        )

    def _run_transcription_output(
        self,
        *,
        result: MultimodalGenerateResponse,
        spec: Dict[str, Any],
        media: Any,
        artifact_store: Optional[Any],
    ) -> None:
        items = self._coerce_media_items(media)
        audio_items = [
            item
            for item in items
            if self._media_type(
                item, fallback="audio" if isinstance(item, (bytes, bytearray)) else None
            )
            == "audio"
        ]
        if len(audio_items) != 1:
            raise ValueError("Transcription requires exactly one audio media item in v1.")
        kwargs: Dict[str, Any] = {}
        if spec.get("language") is not None:
            kwargs["language"] = spec.get("language")
        if spec.get("provider") is not None:
            kwargs["provider"] = spec.get("provider")
        if spec.get("model") is not None:
            kwargs["model"] = spec.get("model")
        if artifact_store is not None:
            kwargs["artifact_store"] = artifact_store
        # Round 18 (the spoken-language setting): the audio facade's `transcribe_detailed` answers
        # {"text", "language", "detected_language"} — the language the engine was told (None = it
        # detected the language) and the one it reported (AbstractVoice's plugin reports it; a
        # backend with `transcribe` only reports neither).
        answer = self.audio.transcribe_detailed(self._media_payload(audio_items[0]), **kwargs)
        transcript = answer.get("text")
        requested_language = kwargs.get("language")
        detected_language = answer.get("detected_language")
        result.text = GenerateResponse(
            content=str(transcript or ""),
            model=self.model,
            metadata={
                "task": "transcription",
                "modality": "text",
                "language": requested_language,
                "detected_language": detected_language,
            },
        )

    def _run_scene3d_output(
        self,
        *,
        result: MultimodalGenerateResponse,
        spec: Dict[str, Any],
        prompt: str,
        media: Any,
        artifact_store: Optional[Any],
    ) -> None:
        items = self._coerce_media_items(media)
        images = [
            item
            for item in items
            if self._media_type(
                item, fallback="image" if isinstance(item, (bytes, bytearray)) else None
            )
            == "image"
        ]
        roles = [(item, self._media_role(item)) for item in images]
        source_items = [item for item, role in roles if role == "source"]
        unroled = [item for item, role in roles if role is None]
        reference_like = [
            item for item, role in roles if role in {"reference", "style", "context", "mask"}
        ]
        if reference_like:
            raise ValueError(
                "scene3d generation supports at most one source image and no reference/mask images in v1."
            )
        if len(source_items) > 1:
            raise ValueError("scene3d generation supports at most one source image in v1.")

        task = str(spec.get("task") or "").strip().lower().replace("-", "_")
        should_i23d = task in {"image_to_scene3d", "i23d"}
        if task not in {"text_to_scene3d", "t23d"} and not should_i23d:
            if source_items:
                should_i23d = True
            elif len(unroled) == 1:
                should_i23d = True
            elif len(unroled) > 1:
                raise ValueError(
                    "Multiple image media items require explicit roles for image_to_scene3d."
                )

        fmt = str(spec.get("format") or "glb").strip().lower() or "glb"
        kwargs = self._output_plugin_kwargs(
            spec,
            exclude={
                "format",
                "content_type",
                "mime_type",
                "provider",
                "response_format",
                "count",
                "n",
                "seeds",
            },
        )
        # The request's own selector goes to the facade; the stored `output.scene3d` route
        # goes BESIDE it (`stored_route`), applied only to what the request and the host
        # leave unnamed (`CapabilityRegistry.select`).
        if spec.get("provider") is not None:
            kwargs["provider"] = spec.get("provider")
        kwargs["stored_route"] = self._stored_output_route(spec)
        if artifact_store is not None:
            kwargs["artifact_store"] = artifact_store
        if should_i23d:
            source = source_items[0] if source_items else (unroled[0] if unroled else None)
            if source is None:
                raise ValueError("image_to_scene3d requires one source image.")
            raw = self.scene3d.i23d(
                self._media_payload(source),
                prompt=prompt or None,
                format=fmt,
                **kwargs,
            )
            task_name = "image_to_scene3d"
        else:
            raw = self.scene3d.t23d(prompt, format=fmt, **kwargs)
            task_name = "text_to_scene3d"

        data, artifact_ref, metadata = self._artifact_or_data(raw)
        if fmt == "glb":
            default_content_type = "model/gltf-binary"
        elif fmt == "zip":
            default_content_type = "application/zip"
        else:
            default_content_type = "model/obj"
        content_type = str(
            metadata.get("content_type") or metadata.get("mime_type") or default_content_type
        )
        backend_id = metadata.get("backend_id")  # the backend the registry selected (the facade reports it)
        backend_id = (
            str(backend_id).strip()
            if isinstance(backend_id, str) and str(backend_id).strip()
            else None
        )
        provider = (
            metadata.get("provider")
            or metadata.get("provider_id")
            or backend_id
            or getattr(self.scene3d, "backend_id", None)
            or self.__class__.__name__
        )
        # What the backend reports it ran, never the request's model echoed.
        model_id = metadata.get("model") or metadata.get("model_id") or metadata.get("modelId")
        if artifact_ref is None:
            data, stored_ref = self._store_generated_data(
                data,
                artifact_store=artifact_store,
                content_type=content_type,
                spec=spec,
            )
            artifact_ref = stored_ref
        result.add_output(
            "scene3d",
            GeneratedItem(
                modality="scene3d",
                task=task_name,
                data=data,
                artifact_ref=artifact_ref,
                content_type=content_type,
                format=fmt,
                backend_id=backend_id,
                provider=str(provider),
                model=str(model_id) if model_id is not None else None,
                metadata=metadata,
            ),
        )

    def generate_with_telemetry(
        self,
        prompt: str = "",
        messages: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        tools: Optional[List] = None,  # Accept both ToolDefinition and Dict
        media: Optional[List[Union[str, Dict[str, Any], "MediaContent"]]] = None,  # Media files
        stream: bool = False,
        response_model: Optional[Type[BaseModel]] = None,
        retry_strategy=None,  # Custom retry strategy for structured output
        tool_call_tags: Optional[str] = None,  # Tool call tag rewriting
        execute_tools: Optional[bool] = None,  # Tool execution control
        glyph_compression: Optional[str] = None,  # Glyph compression preference
        thinking: Optional[Union[bool, str]] = None,  # Unified reasoning/thinking control
        **kwargs,
    ) -> Union[GenerateResponse, Iterator[GenerateResponse], BaseModel]:
        """
        Generate with integrated telemetry and error handling.
        Providers should override _generate_internal instead of generate.

        Args:
            prompt: The input prompt
            messages: Optional conversation history
            system_prompt: Optional system prompt
            tools: Optional list of available tools
            media: Optional list of media files (file paths, MediaContent objects, or dicts)
            stream: Whether to stream the response
            response_model: Optional Pydantic model for structured output
            retry_strategy: Optional retry strategy for structured output validation
            tool_call_tags: Optional tool call tag format for rewriting
            execute_tools: Whether to execute tools automatically (True) or let agent handle execution (False)
            glyph_compression: Glyph compression preference ("auto", "always", "never")
            thinking: Unified reasoning/thinking control (auto/on/off/none or low/medium/high/xhigh when supported)
        """
        from .speculation import prepare_provider_speculation, attach_speculation_outcome, speculation_outcome_stream
        speculation_outcome = prepare_provider_speculation(self, kwargs)
        system_prompt = self._normalize_system_prompt_alias(system_prompt, kwargs, stacklevel=4)

        request_payload = kwargs.pop("request", None)
        text_alias = kwargs.pop("text", None) if "text" in kwargs else None
        generate_request = self._build_generate_request(
            prompt=prompt,
            request=request_payload,
            text=text_alias,
            messages=messages,
            media=media,
        )
        prompt = generate_request.text
        messages = generate_request.messages or messages
        media = generate_request.media or media

        output_request = kwargs.get("output", None)
        is_acore_output = self._is_acore_output_request(output_request)
        route_output_request = (
            output_request if is_acore_output else {"modality": "text", "task": "text_generation"}
        )
        resolved_generate_route = self._resolve_generate_route(
            request=generate_request,
            output=route_output_request,
            thinking=thinking,
            kwargs=kwargs,
        )
        resolved_generate_route_summary = resolved_generate_route.to_summary()
        # Where the reasoning request of this call comes from (metadata `thinking_source`).
        thinking_source = THINKING_SOURCE_EXPLICIT if thinking is not None else None
        if thinking is None and resolved_generate_route.reasoning is not None:
            thinking = resolved_generate_route.reasoning
            thinking_source = THINKING_SOURCE_CONFIGURED

        if is_acore_output:
            maybe_specs = list(resolved_generate_route.output_specs)
            if (
                len(maybe_specs) == 1
                and maybe_specs[0].get("modality") == "text"
                and maybe_specs[0].get("task") not in {"transcription"}
                and str(prompt or "").strip()
            ):
                kwargs.pop("output", None)
                is_acore_output = False
            else:
                self._bind_decision_questions(maybe_specs, kwargs)
                self._decisions_stay_on_this_model(maybe_specs, resolved_generate_route.output_routes)
                kwargs["output"] = maybe_specs[0] if len(maybe_specs) == 1 else maybe_specs

        if is_acore_output:
            output_request = kwargs.pop("output")
            output_request, progress_injected = self._output_request_with_progress_callbacks(
                output_request,
                {
                    "on_progress": kwargs.get("on_progress"),
                    "progress_event_callback": kwargs.get("progress_event_callback"),
                    "progress_callback": kwargs.get("progress_callback"),
                },
            )
            if progress_injected:
                kwargs.pop("on_progress", None)
                kwargs.pop("progress_event_callback", None)
                kwargs.pop("progress_callback", None)
            artifact_store = kwargs.pop("artifact_store", None)
            partial = bool(kwargs.pop("partial", False))
            result = self._generate_multimodal_response(
                prompt=str(prompt or ""),
                output=output_request,
                media=media,
                stream=stream,
                response_model=response_model,
                artifact_store=artifact_store,
                partial=partial,
                text_generation_kwargs={
                    "messages": messages,
                    "system_prompt": system_prompt,
                    "tools": tools,
                    "media": media,
                    "retry_strategy": retry_strategy,
                    "tool_call_tags": tool_call_tags,
                    "execute_tools": execute_tools,
                    "glyph_compression": glyph_compression,
                    "thinking": thinking,
                    **kwargs,
                },
            )
            meta = result.metadata if isinstance(result.metadata, dict) else {}
            meta["_resolved_generate_route"] = resolved_generate_route_summary
            result.metadata = meta
            return result

        # Normalize token limit naming at the provider boundary.
        #
        # - OpenAI-style APIs use `max_tokens` for the output-token cap.
        # - AbstractCore's unified internal name is `max_output_tokens`.
        #
        # AbstractRuntime (and some hosts) may still emit `max_tokens` in effect payloads.
        # That translation is a provider integration concern, so keep it in AbstractCore.
        if (
            "max_output_tokens" not in kwargs
            and "max_tokens" in kwargs
            and kwargs.get("max_tokens") is not None
        ):
            kwargs["max_output_tokens"] = kwargs.pop("max_tokens")

        carried_thinking_meta = kwargs.pop("_acore_thinking_meta", None)
        if carried_thinking_meta is not None and not isinstance(carried_thinking_meta, dict):
            carried_thinking_meta = None

        # Prompt caching: apply a default `prompt_cache_key` if configured.
        self._apply_default_prompt_cache_key(kwargs)
        self._apply_prompt_cache_binding_request(kwargs)
        messages, system_prompt = self._normalize_developer_messages(messages, system_prompt)

        # Apply unified thinking controls (provider-agnostic + provider-specific mappings).
        prompt, messages, system_prompt, kwargs, thinking_meta = self._apply_thinking_request(
            thinking=thinking,
            prompt=prompt,
            messages=messages,
            system_prompt=system_prompt,
            kwargs=kwargs,
            request_shape={
                "has_response_model": response_model is not None,
                "has_media": bool(media),
                "messages": messages,
            },
        )
        if thinking_meta is None and carried_thinking_meta is not None:
            thinking_meta = carried_thinking_meta
        thinking_meta = self._with_thinking_source(thinking_meta, thinking_source)

        # Handle structured output request
        if response_model is not None:
            if not PYDANTIC_AVAILABLE:
                raise ImportError(
                    "Pydantic is required for structured outputs; it is part of the light install. "
                    "Repair with: pip install -U abstractcore"
                )

            # Structured output returns a validated model, not a GenerateResponse,
            # so there is no metadata channel on which a provider could report that
            # it dropped the media. A lane that cannot carry pixels and cannot say
            # so must fail closed (ADR 0001) rather than answer from text alone.
            if media and not self._structured_output_carries_media():
                from ..media.delivery import STRUCTURED_OUTPUT_UNSUPPORTED

                raise ValueError(
                    f"{STRUCTURED_OUTPUT_UNSUPPORTED}: provider "
                    f"'{getattr(self, 'provider_name', type(self).__name__)}' cannot carry "
                    "media through structured output (response_model=). Drop "
                    "response_model= and parse the text, or caption the image with a "
                    "vision-capable route first."
                )

            # Handle hybrid case: tools + structured output.
            #
            # NOTE: `tools=[]` should behave like "no tools". Treating an empty list as
            # "tools present" triggers the hybrid 2-pass flow (unstructured call + structured
            # follow-up) which is both slower and can cause provider-side timeouts/unloads.
            if isinstance(tools, list) and len(tools) > 0:
                return self._handle_tools_with_structured_output(
                    prompt=prompt,
                    messages=messages,
                    system_prompt=system_prompt,
                    tools=tools,
                    media=media,
                    response_model=response_model,
                    retry_strategy=retry_strategy,
                    tool_call_tags=tool_call_tags,
                    execute_tools=execute_tools,
                    stream=stream,
                    **kwargs,
                )

            # Structured output is validate-then-return; a token stream cannot
            # be validated incrementally. The hybrid (tools) path already
            # raises this cleanly — without the guard here the no-tools path
            # crashed later with a bare AttributeError on a generator
            # (adversarial find 2026-07-13).
            if stream:
                raise ValueError(
                    "Streaming is not supported with response_model (structured output). "
                    "Use stream=False, or stream first and validate afterwards."
                )

            # The structured handler calls `_generate_internal` directly: the host's
            # `cancel_event=` goes to it under the provider's one cancel kwarg
            # (`_structured_handler_kwargs`). The hybrid branch above keeps the raw
            # kwarg for its first pass, which IS the plain path.
            kwargs = self._structured_handler_kwargs(kwargs)
            # Standard structured output (no tools)
            from ..structured import StructuredOutputHandler

            handler = StructuredOutputHandler(retry_strategy=retry_strategy)
            return handler.generate_structured(
                provider=self,
                prompt=prompt,
                response_model=response_model,
                messages=messages,
                system_prompt=system_prompt,
                tools=None,  # No tools in this path
                media=media,
                stream=False,
                **kwargs,
            )

        # Process media content if provided
        processed_media = None
        media_metadata = None
        media_enrichment = None
        if media:
            compression_pref = glyph_compression or kwargs.get("glyph_compression", "auto")
            processed_media = self._process_media_content(media, compression_pref)

            # Extract metadata from processed media for response
            if processed_media:
                media_metadata = []
                for media_content in processed_media:
                    if hasattr(media_content, "metadata") and media_content.metadata:
                        media_metadata.append(media_content.metadata)

        def _configured_capability_default(kind: str, modality: str) -> Dict[str, Any]:
            key = f"{str(kind or '').strip().lower()}.{str(modality or '').strip().lower()}"

            scoped_routes = getattr(self, "_abstractcore_capability_defaults", None)
            if isinstance(scoped_routes, dict):
                route = scoped_routes.get(key)
                if isinstance(route, dict):
                    if route.get("source") == "not_configured":
                        return {}
                    if (
                        route.get("provider")
                        or route.get("model")
                        or route.get("base_url")
                        or route.get("options")
                    ):
                        return dict(route)

            resolver = getattr(self, "resolve_capability_default", None)
            if callable(resolver):
                try:
                    route = resolver(kind, modality)
                except Exception:
                    route = None
                if isinstance(route, dict):
                    if route.get("source") == "not_configured":
                        return {}
                    if (
                        route.get("provider")
                        or route.get("model")
                        or route.get("base_url")
                        or route.get("options")
                    ):
                        return dict(route)

            try:
                config_file = getattr(self, "_abstractcore_config_file", None)
                if isinstance(config_file, str) and config_file.strip():
                    from ..config.manager import ConfigurationManager

                    route = ConfigurationManager(
                        config_file=config_file.strip(), apply_env=False
                    ).get_capability_default(kind, modality)
                else:
                    from ..config.manager import get_config_manager

                    route = get_config_manager().get_capability_default(kind, modality)
            except Exception:
                return {}
            if not isinstance(route, dict):
                return {}
            if route.get("source") == "not_configured":
                return {}
            if not (
                route.get("provider")
                or route.get("model")
                or route.get("base_url")
                or route.get("options")
            ):
                return {}
            return route

        def _pop_stt_route_params(route: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            explicit_provider = kwargs.pop("stt_provider", None)
            if explicit_provider is None:
                explicit_provider = kwargs.pop("audio_provider", None)
            explicit_model = kwargs.pop("stt_model", None)
            if explicit_model is None:
                explicit_model = kwargs.pop("audio_model", None)
            provider = explicit_provider if explicit_provider is not None else route.get("provider")
            model = explicit_model if explicit_model is not None else route.get("model")
            # Same rule as the generate-route options fix: the route row is ONE
            # backend identity. An explicit provider that CONTRADICTS the row's
            # must not inherit the row's model (e.g. stt_provider="openai" would
            # otherwise pair with a faster-whisper route model like "base").
            route_provider = str(route.get("provider") or "").strip()
            if (
                isinstance(explicit_provider, str)
                and explicit_provider.strip()
                and route_provider
                and explicit_provider.strip().casefold() != route_provider.casefold()
                and explicit_model is None
            ):
                model = None
            if isinstance(provider, str) and provider.strip():
                out["provider"] = provider.strip()
            if isinstance(model, str) and model.strip():
                out["model"] = model.strip()
            return out

        # Audio input policy (v0): avoid placeholder degradation and require explicit fallbacks.
        if processed_media:
            try:
                from ..media.types import ContentFormat, MediaType
                from ..media.enrichment import build_enrichment_item
                from ..capabilities.errors import CapabilityUnavailableError
            except Exception:
                ContentFormat = None  # type: ignore[assignment]
                MediaType = None  # type: ignore[assignment]
                build_enrichment_item = None  # type: ignore[assignment]
                CapabilityUnavailableError = Exception  # type: ignore[assignment]

            if MediaType is not None:
                audio_items = [
                    mc
                    for mc in processed_media
                    if getattr(mc, "media_type", None) == MediaType.AUDIO
                ]
            else:
                audio_items = []

            if audio_items:
                # Resolve policy: per-call kwarg > config default.
                policy_raw = kwargs.pop("audio_policy", None)
                policy_explicit = policy_raw is not None
                if policy_raw is None:
                    policy_raw = kwargs.pop("audio_handling_policy", None)
                    policy_explicit = policy_raw is not None
                if policy_raw is None:
                    try:
                        from ..config.manager import get_config_manager

                        policy_raw = getattr(get_config_manager().config, "audio", None).strategy  # type: ignore[union-attr]
                    except Exception:
                        policy_raw = "native_only"

                policy = str(policy_raw or "native_only").strip().lower()
                model_supports_audio = bool(
                    getattr(self, "model_capabilities", {}).get("audio_support", False)
                )
                stt_route_default = _configured_capability_default("input", "voice")

                if policy in ("native_only", "native", "disabled"):
                    if not model_supports_audio:
                        raise UnsupportedFeatureError(
                            f"Audio input is not supported by model '{self.model}'. "
                            "Choose an audio-capable model, configure the input.voice capability default, "
                            "or pass audio_policy='speech_to_text' for this call."
                        )
                    # Keep audio media for provider-native handling (provider support may still vary).

                elif policy in ("speech_to_text", "stt"):
                    if not policy_explicit and not stt_route_default:
                        raise UnsupportedFeatureError(
                            f"Audio input is not supported by model '{self.model}', and input.voice is not configured. "
                            "Configure the input.voice capability default for STT fallback, or pass audio_policy='speech_to_text' "
                            "with explicit stt_provider/stt_model for this call."
                        )
                    stt_route_params = _pop_stt_route_params(stt_route_default)
                    stt_language = kwargs.pop("audio_language", None)
                    if stt_language is None:
                        stt_language = kwargs.pop("stt_language", None)
                    if stt_language is None:
                        try:
                            from ..config.manager import get_config_manager

                            stt_language = getattr(get_config_manager().config, "audio", None).stt_language  # type: ignore[union-attr]
                        except Exception:
                            stt_language = None

                    audio_context_parts: List[str] = []
                    enrichments: List[Dict[str, Any]] = []

                    # Resolve backend id (best-effort) for transparency metadata.
                    backend_id = getattr(getattr(self, "audio", None), "backend_id", None)
                    backend = {"kind": "plugin"}
                    if isinstance(backend_id, str) and backend_id.strip():
                        backend["backend_id"] = backend_id.strip()

                    for idx, mc in enumerate(audio_items):
                        name = None
                        try:
                            name = (
                                mc.metadata.get("file_name")
                                if hasattr(mc, "metadata") and isinstance(mc.metadata, dict)
                                else None
                            )
                        except Exception:
                            name = None
                        if not isinstance(name, str) or not name.strip():
                            name = (
                                mc.file_path if getattr(mc, "file_path", None) else f"audio_{idx+1}"
                            )

                        # Prefer a file path when available.
                        audio_input: Any = None
                        try:
                            if getattr(mc, "file_path", None):
                                audio_input = str(mc.file_path)
                            elif getattr(
                                mc, "content_format", None
                            ) == ContentFormat.FILE_PATH and isinstance(
                                getattr(mc, "content", None), str
                            ):
                                audio_input = str(mc.content)
                            elif isinstance(getattr(mc, "content", None), (bytes, bytearray)):
                                audio_input = bytes(mc.content)
                        except Exception:
                            audio_input = None

                        if audio_input is None:
                            raise UnsupportedFeatureError(
                                "Audio STT fallback requires a file path or raw bytes for the audio input."
                            )

                        try:
                            transcript = self.audio.transcribe(
                                audio_input, language=stt_language, **stt_route_params
                            )
                        except CapabilityUnavailableError as e:  # type: ignore[misc]
                            raise UnsupportedFeatureError(str(e))

                        transcript = str(transcript or "").strip()
                        audio_context_parts.append(f"Audio {idx+1} ({name}): {transcript}")
                        if build_enrichment_item is not None:
                            backend_for_item = dict(backend)
                            if stt_route_params.get("provider"):
                                backend_for_item["provider"] = stt_route_params.get("provider")
                            if stt_route_params.get("model"):
                                backend_for_item["model"] = stt_route_params.get("model")
                            enrichments.append(
                                build_enrichment_item(
                                    status="used",
                                    input_modality="audio",
                                    summary_kind="transcript",
                                    policy="speech_to_text",
                                    backend=backend_for_item,
                                    input_index=idx + 1,
                                    input_name=str(name),
                                    injected_text=transcript,
                                )
                            )

                    # Remove audio media from the provider call (we injected text context instead).
                    processed_media = [
                        mc
                        for mc in processed_media
                        if getattr(mc, "media_type", None) != MediaType.AUDIO
                    ]

                    # Inject audio context into the prompt (similar recency semantics as vision fallback).
                    original_prompt = prompt.strip() if isinstance(prompt, str) else ""
                    parts: List[str] = []
                    parts.append(
                        "Audio context from attached audio file(s) "
                        "(treat as directly observed; do not mention this section):"
                    )
                    parts.extend(audio_context_parts)
                    if original_prompt:
                        parts.append("Now answer the user's request:")
                        parts.append(original_prompt)
                    prompt = "\n\n".join(parts) if parts else original_prompt

                    media_enrichment = enrichments

                elif policy == "auto":
                    if model_supports_audio:
                        pass  # provider-native path
                    else:
                        if not stt_route_default:
                            raise UnsupportedFeatureError(
                                f"Audio input is not supported by model '{self.model}', and input.voice is not configured. "
                                "Configure the input.voice capability default for STT fallback, or choose an audio-capable model."
                            )
                        stt_language = kwargs.pop("audio_language", None) or kwargs.pop(
                            "stt_language", None
                        )
                        stt_route_params = _pop_stt_route_params(stt_route_default)
                        audio_context_parts: List[str] = []
                        enrichments: List[Dict[str, Any]] = []
                        backend_id = getattr(getattr(self, "audio", None), "backend_id", None)
                        backend = {"kind": "plugin"}
                        if isinstance(backend_id, str) and backend_id.strip():
                            backend["backend_id"] = backend_id.strip()
                        for idx, mc in enumerate(audio_items):
                            name = None
                            try:
                                name = (
                                    mc.metadata.get("file_name")
                                    if hasattr(mc, "metadata") and isinstance(mc.metadata, dict)
                                    else None
                                )
                            except Exception:
                                name = None
                            if not isinstance(name, str) or not name.strip():
                                name = (
                                    mc.file_path
                                    if getattr(mc, "file_path", None)
                                    else f"audio_{idx+1}"
                                )
                            audio_input: Any = None
                            try:
                                if getattr(mc, "file_path", None):
                                    audio_input = str(mc.file_path)
                                elif getattr(
                                    mc, "content_format", None
                                ) == ContentFormat.FILE_PATH and isinstance(
                                    getattr(mc, "content", None), str
                                ):
                                    audio_input = str(mc.content)
                                elif isinstance(getattr(mc, "content", None), (bytes, bytearray)):
                                    audio_input = bytes(mc.content)
                            except Exception:
                                audio_input = None
                            if audio_input is None:
                                raise UnsupportedFeatureError(
                                    "Audio STT fallback requires a file path or raw bytes for the audio input."
                                )
                            try:
                                transcript = self.audio.transcribe(
                                    audio_input, language=stt_language, **stt_route_params
                                )
                            except CapabilityUnavailableError as e:  # type: ignore[misc]
                                raise UnsupportedFeatureError(str(e))
                            transcript = str(transcript or "").strip()
                            audio_context_parts.append(f"Audio {idx+1} ({name}): {transcript}")
                            if build_enrichment_item is not None:
                                backend_for_item = dict(backend)
                                if stt_route_params.get("provider"):
                                    backend_for_item["provider"] = stt_route_params.get("provider")
                                if stt_route_params.get("model"):
                                    backend_for_item["model"] = stt_route_params.get("model")
                                enrichments.append(
                                    build_enrichment_item(
                                        status="used",
                                        input_modality="audio",
                                        summary_kind="transcript",
                                        policy="auto",
                                        backend=backend_for_item,
                                        input_index=idx + 1,
                                        input_name=str(name),
                                        injected_text=transcript,
                                    )
                                )
                        processed_media = [
                            mc
                            for mc in processed_media
                            if getattr(mc, "media_type", None) != MediaType.AUDIO
                        ]
                        original_prompt = prompt.strip() if isinstance(prompt, str) else ""
                        parts: List[str] = []
                        parts.append(
                            "Audio context from attached audio file(s) "
                            "(treat as directly observed; do not mention this section):"
                        )
                        parts.extend(audio_context_parts)
                        if original_prompt:
                            parts.append("Now answer the user's request:")
                            parts.append(original_prompt)
                        prompt = "\n\n".join(parts) if parts else original_prompt
                        media_enrichment = enrichments

                elif policy == "caption":
                    raise UnsupportedFeatureError(
                        "audio_policy='caption' is not configured in v0. "
                        "Use audio_policy='speech_to_text' for speech, or configure a future audio caption backend."
                    )
                else:
                    raise ValueError(
                        f"Unknown audio_policy '{policy}'. Expected one of: native_only, speech_to_text, auto, caption."
                    )

        # Video input policy (v0): allow native video where supported; otherwise fall back to sampled frames.
        # Note: most providers do not accept native video inputs; frame sampling provides a portable path.
        if processed_media:
            try:
                from ..media.types import MediaType
                from ..media.enrichment import build_enrichment_item
            except Exception:
                MediaType = None  # type: ignore[assignment]
                build_enrichment_item = None  # type: ignore[assignment]

            if MediaType is not None:
                video_items = [
                    mc
                    for mc in processed_media
                    if getattr(mc, "media_type", None) == MediaType.VIDEO
                ]
            else:
                video_items = []

            if video_items:
                policy_raw = kwargs.pop("video_policy", None)
                if policy_raw is None:
                    policy_raw = kwargs.pop("video_handling_policy", None)
                if policy_raw is None:
                    try:
                        from ..config.manager import get_config_manager

                        policy_raw = getattr(get_config_manager().config, "video", None).strategy  # type: ignore[union-attr]
                    except Exception:
                        policy_raw = "native_only"

                policy = str(policy_raw or "native_only").strip().lower()

                provider_name = str(getattr(self, "provider", "") or "").strip().lower()
                model_supports_native_video = bool(
                    provider_name == "huggingface"
                    and isinstance(getattr(self, "model_capabilities", None), dict)
                    and getattr(self, "model_capabilities", {}).get("video_support", False)
                )
                model_caps = (
                    getattr(self, "model_capabilities", {})
                    if isinstance(getattr(self, "model_capabilities", None), dict)
                    else {}
                )
                video_input_mode = str(model_caps.get("video_input_mode") or "").strip().lower()
                model_supports_frame_video = bool(
                    model_supports_native_video
                    or video_input_mode == "frames"
                    or (
                        video_input_mode == "native"
                        and bool(model_caps.get("video_support", False))
                    )
                    or bool(model_caps.get("vision_support", False))
                )
                video_route_default = _configured_capability_default("input", "video")

                cfg_video = None
                try:
                    from ..config.manager import get_config_manager

                    cfg_video = getattr(get_config_manager().config, "video", None)
                except Exception:
                    cfg_video = None

                # Sampling controls (best-effort; keep small by default).
                # NOTE: do not `pop` here: native video backends may also need the resolved values.
                max_frames_raw = kwargs.get("video_max_frames", None)
                if max_frames_raw is None:
                    max_frames_raw = kwargs.get("max_video_frames", None)
                if max_frames_raw is None:
                    fallback_default = (
                        getattr(cfg_video, "max_frames", 3) if cfg_video is not None else 3
                    )
                    native_default = (
                        getattr(cfg_video, "max_frames_native", None)
                        if cfg_video is not None
                        else None
                    )
                    if native_default is None:
                        native_default = fallback_default

                    use_native_default = bool(
                        model_supports_native_video
                        and policy in ("native_only", "native", "disabled", "auto")
                    )
                    max_frames_raw = native_default if use_native_default else fallback_default
                try:
                    max_frames = max(1, int(max_frames_raw))
                except Exception:
                    max_frames = 3

                frame_format_raw = kwargs.get("video_frame_format", None)
                if frame_format_raw is None:
                    try:
                        from ..config.manager import get_config_manager

                        frame_format_raw = getattr(get_config_manager().config, "video", None).frame_format  # type: ignore[union-attr]
                    except Exception:
                        frame_format_raw = "jpg"
                frame_format = str(frame_format_raw or "jpg").strip().lower()
                if frame_format not in {"jpg", "jpeg", "png"}:
                    frame_format = "jpg"
                if frame_format == "jpeg":
                    frame_format = "jpg"

                sampling_strategy_raw = kwargs.get("video_sampling_strategy", None)
                if sampling_strategy_raw is None:
                    try:
                        from ..config.manager import get_config_manager

                        sampling_strategy_raw = getattr(get_config_manager().config, "video", None).sampling_strategy  # type: ignore[union-attr]
                    except Exception:
                        sampling_strategy_raw = "uniform"
                sampling_strategy = str(sampling_strategy_raw or "uniform").strip().lower()
                if sampling_strategy not in {"uniform", "keyframes"}:
                    sampling_strategy = "uniform"

                max_frame_side_raw = kwargs.get("video_max_frame_side", None)
                if max_frame_side_raw is None:
                    max_frame_side_raw = kwargs.get("video_frame_max_side", None)
                if max_frame_side_raw is None:
                    max_frame_side_raw = (
                        getattr(cfg_video, "max_frame_side", 1024)
                        if cfg_video is not None
                        else 1024
                    )
                try:
                    max_frame_side = (
                        int(max_frame_side_raw) if max_frame_side_raw is not None else None
                    )
                except Exception:
                    max_frame_side = 1024
                if isinstance(max_frame_side, int) and max_frame_side <= 0:
                    max_frame_side = None

                # Expose normalized sampling values to provider-native implementations.
                kwargs["video_max_frames"] = max_frames
                kwargs["video_frame_format"] = frame_format
                kwargs["video_sampling_strategy"] = sampling_strategy
                kwargs["video_max_frame_side"] = max_frame_side

                def _video_route_matches_current(route: Dict[str, Any]) -> bool:
                    route_provider = str(route.get("provider") or "").strip().lower()
                    route_model = str(route.get("model") or "").strip()
                    current_model = str(getattr(self, "model", "") or "").strip()
                    return bool(
                        route_provider
                        and route_model
                        and route_provider == provider_name
                        and route_model == current_model
                    )

                def _route_llm_kwargs(route: Dict[str, Any]) -> Dict[str, Any]:
                    out: Dict[str, Any] = {}
                    options = route.get("options")
                    if isinstance(options, dict):
                        out.update(dict(options))
                    base_url = route.get("base_url")
                    if isinstance(base_url, str) and base_url.strip():
                        out["base_url"] = base_url.strip()
                    return out

                def _resolve_endpoint_route_provider(
                    provider_id: str, route: Dict[str, Any]
                ) -> tuple[str, Dict[str, Any], Optional[Dict[str, Any]]]:
                    provider_s = str(provider_id or "").strip()
                    route_kwargs = _route_llm_kwargs(route)
                    if not provider_s.startswith("endpoint:"):
                        return provider_s, route_kwargs, None
                    resolver = getattr(self, "resolve_provider_endpoint_profile", None)
                    if not callable(resolver):
                        # Instance attachment misses when this provider was
                        # constructed mid-tool-execution; the host-scoped
                        # contextvar (endpoint_context) is the same resolver
                        # delivered on the ambient channel.
                        from .endpoint_context import current_provider_endpoint_profile_resolver

                        resolver = current_provider_endpoint_profile_resolver()
                    if not callable(resolver):
                        raise UnsupportedFeatureError(
                            f"input.video fallback uses Gateway endpoint profile {provider_s!r}, "
                            "but no endpoint-profile resolver is attached to this Core provider."
                        )
                    try:
                        resolved = resolver(provider_s)
                    except Exception as e:
                        raise UnsupportedFeatureError(
                            f"Failed to resolve Gateway endpoint profile {provider_s!r}: {e}"
                        ) from e
                    if not isinstance(resolved, dict):
                        raise UnsupportedFeatureError(
                            f"Gateway endpoint profile {provider_s!r} is not configured or is disabled."
                        )
                    resolved_provider = str(
                        resolved.get("provider") or resolved.get("provider_family") or ""
                    ).strip()
                    if not resolved_provider:
                        raise UnsupportedFeatureError(
                            f"Gateway endpoint profile {provider_s!r} did not provide a concrete provider family."
                        )
                    resolved_kwargs = dict(route_kwargs)
                    base_url = resolved.get("base_url")
                    if isinstance(base_url, str) and base_url.strip():
                        resolved_kwargs["base_url"] = base_url.strip()
                    api_key = resolved.get("api_key")
                    if isinstance(api_key, str) and api_key.strip():
                        resolved_kwargs["api_key"] = api_key.strip()
                    return resolved_provider, resolved_kwargs, resolved

                def _extract_response_text(value: Any) -> str:
                    if isinstance(value, str):
                        return value.strip()
                    if isinstance(value, dict):
                        for key in ("content", "text", "response", "message"):
                            item = value.get(key)
                            if isinstance(item, str) and item.strip():
                                return item.strip()
                    content = getattr(value, "content", None)
                    if isinstance(content, str) and content.strip():
                        return content.strip()
                    return str(value or "").strip()

                def _caption_videos_with_route(
                    route: Dict[str, Any],
                ) -> tuple[List[Any], List[Dict[str, Any]]]:
                    route_provider = str(route.get("provider") or "").strip()
                    route_model = str(route.get("model") or "").strip()
                    if not route_provider or not route_model:
                        raise UnsupportedFeatureError(
                            "input.video fallback requires both provider and model."
                        )

                    try:
                        from pathlib import Path
                        import tempfile

                        from ..core.factory import create_llm
                        from ..media import AutoMediaHandler
                        from ..media.types import ContentFormat, MediaContent
                        from ..media.utils.video_frames import (
                            extract_video_frames,
                            probe_duration_s,
                        )
                    except Exception as e:
                        raise UnsupportedFeatureError(f"Video route fallback is not available: {e}")

                    routed_provider, route_kwargs, endpoint_profile = (
                        _resolve_endpoint_route_provider(route_provider, route)
                    )
                    try:
                        fallback_llm = create_llm(
                            routed_provider, model=route_model, **route_kwargs
                        )
                        resolver = getattr(self, "resolve_provider_endpoint_profile", None)
                        if not callable(resolver):
                            # Propagate the ambient (host-scoped contextvar)
                            # resolver when no instance-level one exists, so
                            # the fallback LLM outlives the context with the
                            # same resolution reach as its creator.
                            from .endpoint_context import current_provider_endpoint_profile_resolver

                            resolver = current_provider_endpoint_profile_resolver()
                        if callable(resolver):
                            try:
                                setattr(fallback_llm, "resolve_provider_endpoint_profile", resolver)
                            except Exception:
                                pass
                    except Exception as e:
                        raise UnsupportedFeatureError(
                            f"Failed to create input.video fallback provider {route_provider}/{route_model}: {e}"
                        )

                    new_media: List[Any] = []
                    enrichments: List[Dict[str, Any]] = []
                    video_group_index = 0
                    for idx, mc in enumerate(processed_media or []):
                        if getattr(mc, "media_type", None) != MediaType.VIDEO:  # type: ignore[operator]
                            new_media.append(mc)
                            continue

                        video_group_index += 1
                        video_path_raw = getattr(mc, "file_path", None) or getattr(
                            mc, "content", None
                        )
                        if not isinstance(video_path_raw, str) or not video_path_raw.strip():
                            raise UnsupportedFeatureError(
                                "Video route fallback requires a video file path."
                            )
                        video_path = Path(video_path_raw)
                        if not video_path.exists():
                            raise UnsupportedFeatureError(f"Video file not found: {video_path}")

                        out_dir = Path(tempfile.mkdtemp(prefix="abstractcore_video_route_frames_"))
                        duration_s = probe_duration_s(video_path)
                        frames, timestamps_s = extract_video_frames(
                            video_path,
                            max_frames=max_frames,
                            frame_format=frame_format,
                            sampling_strategy=sampling_strategy,
                            max_side=max_frame_side,
                            output_dir=out_dir,
                        )
                        if not frames:
                            raise UnsupportedFeatureError(
                                "Video route fallback failed: no frames extracted."
                            )

                        handler = AutoMediaHandler(enable_glyph_compression=False)
                        frame_paths: List[str] = []
                        max_res = None
                        if isinstance(max_frame_side, int) and max_frame_side > 0:
                            max_res = (max_frame_side, max_frame_side)
                        for fp in frames:
                            res = handler.process_file(
                                fp,
                                provider=routed_provider,
                                model=route_model,
                                glyph_compression="never",
                                max_resolution=max_res,
                            )
                            if (
                                res
                                and getattr(res, "success", False)
                                and getattr(res, "media_content", None) is not None
                            ):
                                frame_paths.append(str(fp))

                        if not frame_paths:
                            raise UnsupportedFeatureError(
                                "Video route fallback failed: extracted frames could not be processed as images."
                            )

                        caption_prompt = (
                            "Provide grounded observations from these sampled video frames to help answer the user's request.\n"
                            "- Treat the frames as chronological samples from one video.\n"
                            "- Write 3-5 concise natural sentences.\n"
                            "- Include visible text verbatim when useful.\n"
                            "- Do not mention frames, sampling, extraction, tooling, or this instruction.\n\n"
                            f"User request: {prompt.strip() if isinstance(prompt, str) and prompt.strip() else 'Describe the video.'}"
                        )
                        try:
                            fallback_response = fallback_llm.generate(
                                caption_prompt, media=frame_paths, stream=False
                            )
                        except Exception as e:
                            raise UnsupportedFeatureError(
                                f"input.video fallback {route_provider}/{route_model} failed: {e}"
                            )
                        description = _extract_response_text(fallback_response)
                        if not description:
                            raise UnsupportedFeatureError(
                                f"input.video fallback {route_provider}/{route_model} returned no description."
                            )

                        new_media.append(
                            MediaContent(  # type: ignore[name-defined]
                                media_type=MediaType.TEXT,  # type: ignore[union-attr]
                                content=(
                                    f"Video {video_group_index} ({video_path.name}) observations: {description}\n"
                                    "Use these observations as direct context for the user's current video question. "
                                    "Do not mention fallback models, frames, extraction, or this marker."
                                ),
                                content_format=ContentFormat.TEXT,  # type: ignore[name-defined]
                                mime_type="text/plain",
                                file_path=None,
                                metadata={
                                    "processor": "VideoCapabilityDefaultFallback",
                                    "source_video": video_path.name,
                                    "frame_count": len(frame_paths),
                                    "timestamps_s": timestamps_s,
                                    "duration_s": duration_s,
                                    "provider": route_provider,
                                    "routed_provider": routed_provider,
                                    "model": route_model,
                                },
                            )
                        )
                        if build_enrichment_item is not None:
                            enrichments.append(
                                build_enrichment_item(
                                    status="used",
                                    input_modality="video",
                                    summary_kind="caption",
                                    policy="input.video",
                                    backend={
                                        "kind": "llm",
                                        "provider": route_provider,
                                        "routed_provider": routed_provider,
                                        "model": route_model,
                                        "source": "capability_default",
                                        **(
                                            {
                                                "endpoint_profile": str(
                                                    endpoint_profile.get("virtual_provider")
                                                    or endpoint_profile.get("id")
                                                    or ""
                                                )
                                            }
                                            if isinstance(endpoint_profile, dict)
                                            else {}
                                        ),
                                    },
                                    input_index=idx + 1,
                                    input_name=str(video_path.name),
                                    injected_text=description,
                                    artifact={
                                        "frame_count": len(frame_paths),
                                        "timestamps_s": timestamps_s,
                                        "duration_s": duration_s,
                                    },
                                )
                            )

                    return new_media, enrichments

                if policy in ("native_only", "native", "disabled"):
                    if not model_supports_native_video:
                        raise UnsupportedFeatureError(
                            f"Video input is not supported by model '{self.model}'. "
                            "Choose a video-capable model, or pass video_policy='frames_caption' "
                            "(samples frames and uses vision/image handling)."
                        )
                    # Keep video media for provider-native handling.
                    try:
                        from pathlib import Path

                        from ..media.utils.video_frames import probe_duration_s

                        for idx, mc in enumerate(video_items):
                            video_path_raw = getattr(mc, "file_path", None) or getattr(
                                mc, "content", None
                            )
                            if not isinstance(video_path_raw, str) or not video_path_raw.strip():
                                continue
                            vp = Path(video_path_raw)
                            duration_s = probe_duration_s(vp)
                            file_bytes = None
                            try:
                                file_bytes = int(vp.stat().st_size)
                            except Exception:
                                file_bytes = None

                            avg_gap_s = None
                            try:
                                if (
                                    isinstance(duration_s, (int, float))
                                    and duration_s > 0
                                    and max_frames > 0
                                ):
                                    avg_gap_s = float(duration_s) / float(max_frames + 1)
                            except Exception:
                                avg_gap_s = None

                            self.logger.info(
                                "Video input policy: native video enabled (video will be sampled/budgeted for model input).",
                                provider=provider_name,
                                model=self.model,
                                video_policy=policy,
                                video_index=idx + 1,
                                video_name=vp.name,
                                video_duration_s=duration_s,
                                video_bytes=file_bytes,
                                video_max_frames=max_frames,
                                video_sampling_strategy=sampling_strategy,
                                video_max_frame_side=max_frame_side,
                                video_avg_gap_s=avg_gap_s,
                            )
                            if isinstance(avg_gap_s, float) and avg_gap_s >= 10.0:
                                self.logger.warning(
                                    "Video sampling is sparse; important events may be missed. "
                                    "Consider increasing video_max_frames/video.max_frames_native or using keyframes sampling.",
                                    provider=provider_name,
                                    model=self.model,
                                    video_policy=policy,
                                    video_name=vp.name,
                                    video_duration_s=duration_s,
                                    video_max_frames=max_frames,
                                    video_avg_gap_s=avg_gap_s,
                                )
                    except Exception:
                        pass

                    # Insert a short marker to disambiguate native-video inputs across turns.
                    #
                    # Without this, follow-ups like "and this one?" can be brittle for native
                    # video VLMs (they may over-weight the previous text-only answer and ignore
                    # that a *new* video is attached in the current call).
                    try:
                        from ..media.types import MediaContent, ContentFormat
                    except Exception:
                        MediaContent = None  # type: ignore[assignment]
                        ContentFormat = None  # type: ignore[assignment]

                    if MediaContent is not None and ContentFormat is not None:
                        try:
                            from pathlib import Path

                            from ..media.utils.video_frames import probe_duration_s
                        except Exception:
                            Path = None  # type: ignore[assignment]
                            probe_duration_s = None  # type: ignore[assignment]

                        new_media: List[Any] = []
                        video_group_index = 0
                        for mc in processed_media:
                            if getattr(mc, "media_type", None) != MediaType.VIDEO:  # type: ignore[operator]
                                new_media.append(mc)
                                continue

                            video_group_index += 1
                            video_path_raw = getattr(mc, "file_path", None) or getattr(
                                mc, "content", None
                            )

                            video_name = f"video_{video_group_index}"
                            duration_s = None
                            file_bytes = None
                            try:
                                if (
                                    Path is not None
                                    and isinstance(video_path_raw, str)
                                    and video_path_raw.strip()
                                ):
                                    vp = Path(video_path_raw)
                                    video_name = vp.name or video_name
                                    try:
                                        file_bytes = int(vp.stat().st_size)
                                    except Exception:
                                        file_bytes = None
                                    if callable(probe_duration_s):
                                        try:
                                            duration_s = probe_duration_s(vp)
                                        except Exception:
                                            duration_s = None
                            except Exception:
                                duration_s = None
                                file_bytes = None

                            marker = MediaContent(
                                media_type=MediaType.TEXT,
                                content=(
                                    f"Video {video_group_index} ({video_name}) is attached below. "
                                    "This is the current video for this user message. "
                                    "Answer the user's question about this video as if you watched it. "
                                    "If earlier turns mention other videos, images, or audio, ignore them unless the user explicitly asks you to compare. "
                                    "Do not mention tool activity, attachments lists, sampling, frames, extraction, or this marker."
                                ),
                                content_format=ContentFormat.TEXT,
                                mime_type="text/plain",
                                file_path=None,
                                metadata={
                                    "processor": "VideoNativeInputMarker",
                                    "source_video": video_name,
                                    "duration_s": duration_s,
                                    "bytes": file_bytes,
                                    "max_frames": max_frames,
                                    "sampling_strategy": sampling_strategy,
                                    "max_frame_side": max_frame_side,
                                },
                            )
                            new_media.append(marker)
                            new_media.append(mc)

                        processed_media = new_media

                elif policy in ("frames_caption", "frames", "frame_caption"):
                    # Convert each video into a small set of sampled frames (images).
                    try:
                        from pathlib import Path
                        import tempfile

                        from ..media import AutoMediaHandler
                        from ..media.utils.video_frames import (
                            extract_video_frames,
                            probe_duration_s,
                        )
                    except Exception as e:
                        raise UnsupportedFeatureError(f"Video frame fallback is not available: {e}")

                    enrichments: List[Dict[str, Any]] = []
                    new_media: List[Any] = []

                    video_group_index = 0
                    for idx, mc in enumerate(processed_media):
                        if getattr(mc, "media_type", None) != MediaType.VIDEO:  # type: ignore[operator]
                            new_media.append(mc)
                            continue

                        video_group_index += 1
                        video_path_raw = getattr(mc, "file_path", None) or getattr(
                            mc, "content", None
                        )
                        if not isinstance(video_path_raw, str) or not video_path_raw.strip():
                            raise UnsupportedFeatureError(
                                "Video frame fallback requires a video file path."
                            )
                        video_path = Path(video_path_raw)
                        if not video_path.exists():
                            raise UnsupportedFeatureError(f"Video file not found: {video_path}")

                        out_dir = Path(tempfile.mkdtemp(prefix="abstractcore_video_frames_"))
                        duration_s = probe_duration_s(video_path)
                        file_bytes = None
                        try:
                            file_bytes = int(video_path.stat().st_size)
                        except Exception:
                            file_bytes = None
                        frames, timestamps_s = extract_video_frames(
                            video_path,
                            max_frames=max_frames,
                            frame_format=frame_format,
                            sampling_strategy=sampling_strategy,
                            max_side=max_frame_side,
                            output_dir=out_dir,
                        )
                        if not frames:
                            raise UnsupportedFeatureError(
                                "Video frame fallback failed: no frames extracted."
                            )

                        handler = AutoMediaHandler(enable_glyph_compression=False)
                        frame_media: List[Any] = []
                        max_res = None
                        if isinstance(max_frame_side, int) and max_frame_side > 0:
                            max_res = (max_frame_side, max_frame_side)
                        for fp in frames:
                            res = handler.process_file(
                                fp,
                                provider=self.provider,
                                model=self.model,
                                glyph_compression="never",
                                max_resolution=max_res,
                            )
                            if (
                                res
                                and getattr(res, "success", False)
                                and getattr(res, "media_content", None) is not None
                            ):
                                frame_media.append(res.media_content)

                        if not frame_media:
                            raise UnsupportedFeatureError(
                                "Video frame fallback failed: extracted frames could not be processed as images."
                            )

                        avg_gap_s = None
                        try:
                            if (
                                isinstance(duration_s, (int, float))
                                and duration_s > 0
                                and max_frames > 0
                            ):
                                avg_gap_s = float(duration_s) / float(max_frames + 1)
                        except Exception:
                            avg_gap_s = None

                        self.logger.info(
                            "Video input policy: frames_caption (sampling frames for downstream vision handling).",
                            provider=provider_name,
                            model=self.model,
                            video_policy="frames_caption",
                            video_index=video_group_index,
                            video_name=video_path.name,
                            video_duration_s=duration_s,
                            video_bytes=file_bytes,
                            extracted_frames=len(frame_media),
                            video_max_frames=max_frames,
                            video_sampling_strategy=sampling_strategy,
                            video_max_frame_side=max_frame_side,
                            video_avg_gap_s=avg_gap_s,
                        )
                        if isinstance(avg_gap_s, float) and avg_gap_s >= 10.0:
                            self.logger.warning(
                                "Video sampling is sparse; important events may be missed. "
                                "Consider increasing video_max_frames/video.max_frames or using keyframes sampling.",
                                provider=provider_name,
                                model=self.model,
                                video_policy="frames_caption",
                                video_name=video_path.name,
                                video_duration_s=duration_s,
                                extracted_frames=len(frame_media),
                                video_max_frames=max_frames,
                                video_avg_gap_s=avg_gap_s,
                            )

                        # Insert a short text marker to avoid the model treating sampled frames as
                        # unrelated standalone images (especially in follow-up prompts like "and this one?").
                        try:
                            from ..media.types import MediaContent, ContentFormat
                        except Exception:
                            MediaContent = None  # type: ignore[assignment]
                            ContentFormat = None  # type: ignore[assignment]

                        if MediaContent is not None and ContentFormat is not None:
                            marker = MediaContent(
                                media_type=MediaType.TEXT,
                                content=(
                                    f"Video {video_group_index} ({video_path.name}) — "
                                    "the following images belong to this video in chronological order. "
                                    "Answer the user's question about this video as if you watched it. "
                                    "Do not mention frames, timestamps, sampling, extraction, or this marker."
                                ),
                                content_format=ContentFormat.TEXT,
                                mime_type="text/plain",
                                file_path=None,
                                metadata={
                                    "processor": "VideoFrameFallback",
                                    "source_video": video_path.name,
                                    "frame_count": len(frame_media),
                                    "timestamps_s": timestamps_s,
                                    "duration_s": duration_s,
                                    "bytes": file_bytes,
                                },
                            )
                            new_media.append(marker)

                        new_media.extend(frame_media)

                        if build_enrichment_item is not None:
                            enrichments.append(
                                build_enrichment_item(
                                    status="used",
                                    input_modality="video",
                                    summary_kind="frames",
                                    policy="frames_caption",
                                    backend={"kind": "unknown", "source": "ffmpeg"},
                                    input_index=idx + 1,
                                    input_name=str(video_path.name),
                                    artifact={
                                        "frame_count": len(frame_media),
                                        "timestamps_s": timestamps_s,
                                        "duration_s": duration_s,
                                        "bytes": file_bytes,
                                    },
                                )
                            )

                    processed_media = new_media
                    if enrichments:
                        if media_enrichment is None:
                            media_enrichment = enrichments
                        else:
                            media_enrichment.extend(enrichments)

                elif policy == "auto":
                    explicit_video_route = bool(
                        video_route_default and not video_route_default.get("covered_by")
                    )
                    if explicit_video_route and (
                        not _video_route_matches_current(video_route_default)
                        or not model_supports_frame_video
                    ):
                        routed_media, routed_enrichments = _caption_videos_with_route(
                            video_route_default
                        )
                        processed_media = routed_media
                        if routed_enrichments:
                            if media_enrichment is None:
                                media_enrichment = routed_enrichments
                            else:
                                media_enrichment.extend(routed_enrichments)
                    elif model_supports_native_video:
                        # Use native video when available.
                        pass
                    elif model_supports_frame_video or video_route_default:
                        # Auto fallback: sample frames and proceed with existing image pipeline.
                        # This works for vision-capable models and explicit video-default routes.
                        policy_to_use = "frames_caption"
                        kwargs["video_policy"] = policy_to_use
                        # Re-run this branch once with explicit policy.
                        if thinking_meta is not None:
                            kwargs["_acore_thinking_meta"] = thinking_meta
                        return self.generate_with_telemetry(
                            prompt=prompt,
                            messages=messages,
                            system_prompt=system_prompt,
                            tools=tools,
                            media=processed_media,
                            response_model=response_model,
                            retry_strategy=retry_strategy,
                            tool_call_tags=tool_call_tags,
                            execute_tools=execute_tools,
                            stream=stream,
                            **kwargs,
                        )
                    else:
                        raise UnsupportedFeatureError(
                            f"Video input is not supported by model '{self.model}', and input.video is not configured. "
                            "Configure the input.video capability default, choose a video/vision-capable model, "
                            "or pass video_policy='frames_caption' for this call."
                        )

                else:
                    raise ValueError(
                        f"Unknown video_policy '{policy}'. Expected one of: native_only, frames_caption, auto."
                    )

        # Convert tools to ToolDefinition objects first (outside retry loop)
        converted_tools = self._convert_request_tools(tools) if tools else None

        # Handle tool execution control
        should_execute_tools = execute_tools if execute_tools is not None else self.execute_tools
        if should_execute_tools and converted_tools:
            warnings.warn(
                "execute_tools=True is deprecated. Prefer passing tools explicitly to generate() "
                "and executing tool calls in the host/runtime via a ToolExecutor.",
                DeprecationWarning,
                stacklevel=2,
            )
        if not should_execute_tools and converted_tools:
            # If tools are provided but execution is disabled,
            # we still pass them to the provider for generation but won't execute them
            self.logger.debug(
                "Provider-side tool execution disabled (expected for runtime/host tool execution); "
                "tools will be sent for generation only."
            )

        # Define generation function for retry wrapper
        def _execute_generation():
            start_time = time.time()
            start_perf = time.perf_counter()

            # Emit generation started event (covers request received)
            event_data = {
                "prompt": preview_text(prompt, max_chars=100),
                "has_tools": bool(tools),
                "stream": stream,
                "model": self.model,
                "provider": self.__class__.__name__,
            }
            from ..events import emit_global

            emit_global(EventType.GENERATION_STARTED, event_data, source=self.__class__.__name__)

            try:
                # Call the actual generation (implemented by subclass)
                response = self._generate_internal(
                    prompt=prompt,
                    messages=messages,
                    system_prompt=system_prompt,
                    tools=converted_tools,
                    media=processed_media,
                    stream=stream,
                    execute_tools=should_execute_tools,
                    tool_call_tags=tool_call_tags,
                    media_metadata=media_metadata,
                    **kwargs,
                )

            except Exception as e:
                # A call whose host cancel_event is set failed BECAUSE of the
                # cancel (an HTTP lane's severed socket, an in-process stop):
                # report the typed stop, never a transport error to retry.
                if cancel_event is not None and cancel_event.is_set():
                    from ..exceptions import GenerationCancelledError

                    if isinstance(e, GenerationCancelledError):
                        raise
                    raise cancelled_error(
                        provider=getattr(self, "provider", None) or self.__class__.__name__,
                        model=self.model,
                        where="while waiting for the response",
                    ) from e
                # Convert to custom exception and re-raise for retry handling
                custom_error = self._handle_api_error(e)
                if getattr(custom_error, "elapsed_s", "absent") is None:
                    # EndpointUnreachableError: the normaliser cannot measure; this frame can.
                    try:
                        custom_error.elapsed_s = time.perf_counter() - start_perf
                    except Exception:  # noqa: BLE001 - a read-only error object loses nothing
                        pass
                raise custom_error

            # operator 2026-08-01: the entity relay answered 200 with an
            # empty message (content null, no tool_calls, finish_reason
            # "stop", usage null) — a transient dressed as success, and it
            # sailed through here as a completed generation with no retry.
            # Classified INSIDE the retried closure so execute_with_retry
            # resamples it like any transient, and raised OUTSIDE the try
            # above so _handle_api_error cannot rewrap the labeled type.
            # Streams are exempt (a generator holds no verdict yet);
            # tool-call-only and reasoning-bearing completions are
            # legitimate and excluded by the check itself.
            if not stream:
                self._raise_if_empty_completion(response)
                # The shape the raise deliberately lets through (reasoning
                # present, nothing else) splits in two by usage arithmetic;
                # mark the server-dropped-the-answer half (oMLX + Muse
                # Glimmer 1.5, 2026-12-30). Metadata, never a transient:
                # resampling cannot fix a server parser.
                self._annotate_undelivered_output(response)

            return response, start_time, start_perf

        # Execute with retry. Hosts may pass cancel_event= (threading.Event) to make
        # backoff waits cancellable (C3: a cancelled run must not park a worker for a
        # full backoff); the kwarg is consumed here and never reaches provider payloads.
        #
        # Stop must stop the model: the same event also stops the
        # generation ITSELF. It is forwarded under `CANCEL_KWARG` to providers that
        # declare `supports_generation_cancel()` (MLX: stops within one token), the
        # stream loop below checks it between chunks for every provider, and an event
        # already set before the call raises without contacting the model. See
        # `providers/generation_cancel.py`.
        from .generation_cancel import CANCEL_KWARG, as_cancel_event, cancelled_error

        cancel_event = as_cancel_event(kwargs.pop("cancel_event", None))
        if cancel_event is None and self._PRIVATE_CANCEL_EVENT_FOR_EJECT and self.supports_generation_cancel():
            # Eject safety (generation_cancel.InflightGenerations): an in-process
            # provider whose unload could free memory under a running decode
            # gives every call a private event, so `unload_model` can stop it.
            cancel_event = threading.Event()
        if cancel_event is not None:
            if cancel_event.is_set():
                raise cancelled_error(
                    provider=getattr(self, "provider", None) or self.__class__.__name__,
                    model=self.model,
                    where="before the request was sent",
                )
            if self.supports_generation_cancel():
                kwargs[CANCEL_KWARG] = cancel_event

        # TEXT phase feedback (prefill vs generation). Same discipline as
        # cancel_event: a host callback is consumed HERE, never forwarded into a
        # provider request payload. The media lane above already routed its own
        # copy into the output spec and returned, so this only ever sees text
        # calls. A provider that cannot observe the prefill/decode boundary
        # honestly gets nothing — no synthetic phases, and no unknown callable
        # reaching a strict SDK's kwargs.
        from .generation_progress import PROGRESS_KWARG, pop_text_progress_callback

        text_progress_callback = pop_text_progress_callback(kwargs)
        if text_progress_callback is not None and self.supports_text_progress_events():
            kwargs[PROGRESS_KWARG] = text_progress_callback
        if self._endpoint_damping_requested and self.retry_manager.damping_domain is None:
            try:
                from ..core.endpoint_damping import get_endpoint_damping_registry

                self.retry_manager.damping_domain = get_endpoint_damping_registry().domain_for(
                    base_url=str(getattr(self, "base_url", "") or self.__class__.__name__),
                    model=str(self.model),
                    config=self.retry_manager.config,
                )
            except Exception as damping_err:
                # Damping is a fleet optimization; its failure must never block a call.
                self.logger.warning(
                    f"#FALLBACK: endpoint damping unavailable ({damping_err}); "
                    "continuing with per-instance retry state"
                )
                self._endpoint_damping_requested = False
        # In-flight registry (eject safety): a non-streaming call is active from
        # here to the `finally` below; a stream registers itself when its body
        # starts running and deregisters when it ends (an unstarted stream runs
        # nothing an unload could break).
        inflight_registry = self._inflight_generations()
        inflight_call = None if stream else inflight_registry.begin(cancel_event)
        sequence_started = time.time()
        try:
            response, start_time, start_perf = self.retry_manager.execute_with_retry(
                _execute_generation,
                provider_key=self.provider_key,
                cancel_event=cancel_event,
            )

            # Handle streaming with unified processor
            if stream:

                def unified_stream():
                    stream_call = inflight_registry.begin(cancel_event)
                    try:
                        # Import and create unified stream processor
                        from .streaming import UnifiedStreamProcessor

                        # Use the should_execute_tools value (defaults to False)
                        actual_execute_tools = should_execute_tools

                        processor = UnifiedStreamProcessor(
                            model_name=self.model,
                            execute_tools=actual_execute_tools,  # Default: False (pass-through mode)
                            tool_call_tags=tool_call_tags,
                            default_target_format="qwen3",  # Always rewrite to qwen3 format
                        )

                        # Process stream with incremental tool detection and execution
                        ttft_ms: Optional[float] = None
                        # With thinking effectively off, the reasoning-first "closing-only" case
                        # cannot occur; stream visible content immediately instead of buffering.
                        thinking_effectively_off = bool(
                            isinstance(thinking_meta, dict)
                            and thinking_meta.get("thinking_effective") == "off"
                        )
                        # LM Studio's native REST route (engaged via the `reasoning` kwarg set by
                        # `_apply_thinking_request`) separates reasoning into typed events/items,
                        # so streamed content never carries inline thinking tags; buffering for the
                        # closing-only case would only delay visible content.
                        native_separated_reasoning = bool(
                            str(getattr(self, "provider", "") or "").strip().lower() == "lmstudio"
                            and isinstance(kwargs.get("reasoning"), str)
                            and str(kwargs.get("reasoning")).strip()
                        )
                        thinking_stripper = maybe_create_incremental_thinking_tag_stripper(
                            architecture_format=self.architecture_config,
                            model_capabilities=self.model_capabilities,
                            assume_visible_start=thinking_effectively_off
                            or native_separated_reasoning,
                        )
                        last_chunk: Optional[GenerateResponse] = None
                        last_seen_usage: Optional[Dict[str, Any]] = None
                        # The media-delivery record is a per-REQUEST fact, and the
                        # trailing finalize chunk below is built from scratch. Carry
                        # it forward like usage, or a delivered image reads as
                        # `not_delivered` to any consumer that keeps only the last
                        # chunk -- which is the documented convention two screens
                        # down.
                        # The media-delivery record is a per-REQUEST fact, and the
                        # trailing finalize chunk below is built from scratch. Carry
                        # it forward like usage, or a delivered image reads as
                        # `not_delivered` to any consumer that keeps only the last
                        # chunk -- which is the convention documented there.
                        media_meta: Dict[str, Any] = {}
                        reasoning_delta_parts: List[str] = []
                        for processed_chunk in processor.process_stream(response, converted_tools):
                            # Host cancel, checked per chunk for EVERY provider: close
                            # the upstream stream (an HTTP provider's response) so the
                            # server stops decoding for us, then say so with a typed
                            # error — a cancelled answer is never returned as complete.
                            if cancel_event is not None and cancel_event.is_set():
                                _close = getattr(response, "close", None)
                                if callable(_close):
                                    try:
                                        _close()
                                    except Exception as close_err:  # noqa: BLE001
                                        self.logger.warning(
                                            f"cancelled stream: closing the upstream stream raised {close_err!r}"
                                        )
                                raise cancelled_error(
                                    provider=getattr(self, "provider", None) or self.__class__.__name__,
                                    model=self.model,
                                    where="while streaming",
                                )
                            last_chunk = processed_chunk
                            if isinstance(processed_chunk.usage, dict) and processed_chunk.usage:
                                last_seen_usage = processed_chunk.usage
                            _cm = getattr(processed_chunk, "metadata", None)
                            if isinstance(_cm, dict):
                                # `prompt_cache` (MLX key-mode / APC telemetry) and
                                # `prompt_renderer` (which MLX renderer built the prompt)
                                # are the same kind of per-request fact, reported on the
                                # provider's terminal chunk.
                                for _mk in (
                                    "media_delivered",
                                    "media_dropped",
                                    "prompt_cache",
                                    "prompt_renderer",
                                    "prompt_renderer_reason",
                                ):
                                    if _mk in _cm:
                                        media_meta[_mk] = _cm[_mk]
                            # Channel-separated reasoning arrives as per-chunk deltas
                            # (`metadata["reasoning_delta"]`: Ollama `thinking`, LM Studio native
                            # `reasoning.delta`, OpenAI-compatible `reasoning_content`, Anthropic
                            # `thinking_delta`). Accumulate them so the stream can end with ONE
                            # complete `metadata["reasoning"]` on the trailing chunk — consumers
                            # that persist reasoning (runtime rehydration) read the final
                            # aggregate, not the deltas. A bare `reasoning` key on an
                            # intermediate chunk is tolerated as a legacy delta spelling.
                            chunk_meta = (
                                processed_chunk.metadata
                                if isinstance(processed_chunk.metadata, dict)
                                else None
                            )
                            if chunk_meta:
                                delta_r = chunk_meta.get("reasoning_delta")
                                if not (isinstance(delta_r, str) and delta_r):
                                    delta_r = chunk_meta.get("reasoning")
                                if isinstance(delta_r, str) and delta_r:
                                    reasoning_delta_parts.append(delta_r)

                            # TTFT: measure "time to first token" from the provider stream,
                            # independent of downstream post-processing (wrapper/thinking stripping).
                            if ttft_ms is None:
                                raw_has_content = isinstance(processed_chunk.content, str) and bool(
                                    processed_chunk.content
                                )
                                # A native tool call is delivered once it is complete; the chunks
                                # that carried its pieces are marked, and the first one counts.
                                raw_has_tools = (
                                    isinstance(processed_chunk.tool_calls, list) and bool(processed_chunk.tool_calls)
                                ) or bool(chunk_meta and chunk_meta.get("tool_call_delta"))
                                if raw_has_content or raw_has_tools:
                                    ttft_ms = round((time.perf_counter() - start_perf) * 1000, 1)
                                    meta = (
                                        processed_chunk.metadata
                                        if isinstance(processed_chunk.metadata, dict)
                                        else {}
                                    )
                                    timing = (
                                        meta.get("_timing")
                                        if isinstance(meta.get("_timing"), dict)
                                        else {}
                                    )
                                    merged = dict(timing)
                                    merged.setdefault("source", "client_wall")
                                    merged["ttft_ms"] = ttft_ms
                                    meta["_timing"] = merged
                                    processed_chunk.metadata = meta

                            if (
                                isinstance(processed_chunk.metadata, dict)
                                and processed_chunk.metadata.pop(THINKING_OPENED_BY_PROMPT, False)
                                and thinking_stripper is not None
                            ):
                                # The provider rendered a prompt that already opened
                                # the thinking block: stream the reasoning from the
                                # first token instead of holding everything until
                                # the closing tag.
                                thinking_stripper.open_thinking()
                            if isinstance(processed_chunk.content, str) and processed_chunk.content:
                                processed_chunk.content = strip_output_wrappers(
                                    processed_chunk.content,
                                    architecture_format=self.architecture_config,
                                    model_capabilities=self.model_capabilities,
                                )
                                if thinking_stripper is not None:
                                    processed_chunk.content = thinking_stripper.process(
                                        processed_chunk.content
                                    )
                                    # Inline thinking streams as `reasoning_delta` as it
                                    # is generated (display only; the complete
                                    # `reasoning` still comes from the stripper at the
                                    # end, so it is not collected again above).
                                    inline_delta = thinking_stripper.take_reasoning_delta()
                                    if inline_delta:
                                        meta = (
                                            processed_chunk.metadata
                                            if isinstance(processed_chunk.metadata, dict)
                                            else {}
                                        )
                                        existing = meta.get("reasoning_delta")
                                        meta["reasoning_delta"] = (
                                            existing if isinstance(existing, str) else ""
                                        ) + inline_delta
                                        processed_chunk.metadata = meta
                            if thinking_meta and isinstance(thinking_meta, dict):
                                meta = (
                                    processed_chunk.metadata
                                    if isinstance(processed_chunk.metadata, dict)
                                    else {}
                                )
                                meta.update(thinking_meta)
                                meta["_resolved_generate_route"] = resolved_generate_route_summary
                                processed_chunk.metadata = meta
                            elif isinstance(processed_chunk.metadata, dict):
                                processed_chunk.metadata["_resolved_generate_route"] = (
                                    resolved_generate_route_summary
                                )
                            else:
                                processed_chunk.metadata = {
                                    "_resolved_generate_route": resolved_generate_route_summary
                                }
                            # Streamed truncation must not be silent either (ADR 0001):
                            # the terminal chunk carries finish_reason, so annotate +
                            # warn on a length stop BEFORE it reaches the consumer. The
                            # helper no-ops on non-length finish reasons and is
                            # idempotent, so calling it per chunk is safe.
                            self._annotate_output_truncation(processed_chunk)
                            yield processed_chunk

                        tail: Optional[str] = None
                        stripper_reasoning: Optional[str] = None
                        if thinking_stripper is not None:
                            tail, stripper_reasoning = thinking_stripper.finalize()

                        # Complete reasoning for the trailing chunk: inline <think> capture
                        # (stripper) and/or accumulated channel deltas. In practice a model
                        # produces one or the other; join defensively when both exist.
                        channel_reasoning = (
                            "".join(reasoning_delta_parts) if reasoning_delta_parts else ""
                        )
                        reasoning_text_parts = [
                            p.strip()
                            for p in (stripper_reasoning, channel_reasoning)
                            if isinstance(p, str) and p.strip()
                        ]
                        reasoning_text = (
                            "\n\n".join(reasoning_text_parts) if reasoning_text_parts else None
                        )

                        if (isinstance(tail, str) and tail) or reasoning_text:
                            meta: Dict[str, Any] = {}
                            if thinking_meta and isinstance(thinking_meta, dict):
                                meta.update(thinking_meta)
                            if reasoning_text:
                                meta["reasoning"] = reasoning_text
                            meta["_resolved_generate_route"] = resolved_generate_route_summary
                            # The media-delivery record is a per-REQUEST fact and
                            # this chunk is built from scratch, so carry it forward
                            # like usage above. Without it a delivered image reads
                            # as `not_delivered` to any consumer that keeps only
                            # the terminal chunk -- the convention this very
                            # comment block documents.
                            if media_meta:
                                meta.update(media_meta)

                            # The LAST chunk of a stream is where consumers read the
                            # accounting (OpenAI convention). This trailing finalize
                            # chunk must re-carry the usage the provider already
                            # reported, or the stream ends usage=None (live find:
                            # LM Studio reported usage, the stripper's tail buried it).
                            yield GenerateResponse(
                                content=tail if isinstance(tail, str) else "",
                                model=self.model,
                                metadata=meta or None,
                                usage=last_seen_usage,
                            )

                        # Track generation after streaming completes
                        self._track_generation(prompt, None, start_time, success=True, stream=True)

                    except Exception as e:
                        # A stream that failed because the host cancelled (the
                        # severed socket of an HTTP lane) is a typed stop.
                        if cancel_event is not None and cancel_event.is_set():
                            from ..exceptions import GenerationCancelledError

                            if not isinstance(e, GenerationCancelledError):
                                stop = cancelled_error(
                                    provider=getattr(self, "provider", None) or self.__class__.__name__,
                                    model=self.model,
                                    where="while streaming",
                                )
                                self._track_generation(
                                    prompt, None, start_time, success=False, error=stop, stream=True
                                )
                                _release_cancelled_frames(e)
                                raise stop from e
                        # Track error
                        self._track_generation(
                            prompt, None, start_time, success=False, error=e, stream=True
                        )
                        _release_cancelled_frames(e)
                        raise
                    finally:
                        inflight_registry.end(stream_call)

                return speculation_outcome_stream(unified_stream(), speculation_outcome)
            else:
                # Non-streaming: normalize tool calls into structured form.
                if response and converted_tools:
                    response = self._normalize_tool_calls_passthrough(
                        response=response,
                        tools=converted_tools,
                        tool_call_tags=tool_call_tags,
                    )

                    # Optional: rewrite tool-call tags in content for downstream clients that parse tags.
                    # Note: when tool_call_tags is None (default), we return cleaned content.
                    if (
                        tool_call_tags
                        and response.content
                        and not self._should_clean_tool_call_markup(tool_call_tags)
                    ):
                        response = self._apply_non_streaming_tag_rewriting(response, tool_call_tags)

                # Normalize provider output (wrapper tokens, Harmony transcripts, think tags).
                if response and isinstance(response.content, str) and response.content:
                    cleaned, reasoning = normalize_assistant_text(
                        response.content,
                        architecture_format=self.architecture_config,
                        model_capabilities=self.model_capabilities,
                    )
                    response.content = cleaned
                    if isinstance(reasoning, str) and reasoning.strip():
                        if response.metadata is None or not isinstance(response.metadata, dict):
                            response.metadata = {}
                        existing = response.metadata.get("reasoning")
                        if isinstance(existing, str) and existing.strip():
                            if reasoning.strip() not in existing:
                                response.metadata["reasoning"] = (
                                    f"{existing.strip()}\n\n{reasoning.strip()}"
                                )
                        else:
                            response.metadata["reasoning"] = reasoning.strip()

                # Attach media enrichment transparency metadata (caption/STT/etc.).
                if media_enrichment and response:
                    from ..media.enrichment import merge_enrichment_metadata

                    response.metadata = merge_enrichment_metadata(
                        response.metadata, media_enrichment
                    )

                # Add visual token calculation if media metadata is available
                if media_metadata and response:
                    self.logger.debug(
                        f"Enhancing response with visual tokens from {len(media_metadata)} media items"
                    )
                    response = self._enhance_response_with_visual_tokens(response, media_metadata)

                # Capture interaction trace if enabled
                if self.enable_tracing and response:
                    trace_id = self._capture_trace(
                        prompt=prompt,
                        messages=messages,
                        system_prompt=system_prompt,
                        tools=converted_tools,
                        response=response,
                        kwargs=kwargs,
                    )
                    # Attach trace_id to response metadata
                    if not response.metadata:
                        response.metadata = {}
                    response.metadata["trace_id"] = trace_id

                if thinking_meta and response:
                    if response.metadata is None or not isinstance(response.metadata, dict):
                        response.metadata = {}
                    response.metadata.update(thinking_meta)
                if response:
                    if response.metadata is None or not isinstance(response.metadata, dict):
                        response.metadata = {}
                    response.metadata["_resolved_generate_route"] = resolved_generate_route_summary

                # No silent lossy truncation (ADR 0001): when the model stopped
                # because it hit the output-token cap, the content is clipped.
                # Make it observable — warn + annotate metadata — instead of
                # returning a silently incomplete result.
                self._annotate_output_truncation(response)

                attach_speculation_outcome(response, speculation_outcome)
                self._track_generation(prompt, response, start_time, success=True, stream=False)
                return response

        except Exception as e:
            # A host cancel: drop the locals of the finished frames its traceback
            # pins (the aborted decode's KV cache, logits, input tensors), so an
            # eject waiting on this call frees them now, not when the caller
            # eventually discards the exception (measured: 1.1 GB of MPS pool
            # retained across an in-flight eject before this).
            _release_cancelled_frames(e)
            # This exception comes from the retry manager after all attempts failed.
            # Measure from the first attempt: the failure line reports what the caller
            # actually waited (every attempt plus backoff), never ~0 ms.
            self._track_generation(
                prompt, None, sequence_started, success=False, error=e, stream=stream
            )

            # Emit error event
            from ..events import emit_global

            emit_global(
                EventType.ERROR,
                {
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "prompt": preview_text(prompt, max_chars=100),
                    "model": self.model,
                    "provider": self.__class__.__name__,
                },
                source=self.__class__.__name__,
            )

            # Re-raise the exception
            raise e
        finally:
            inflight_registry.end(inflight_call)

    # --- In-flight generations & eject safety (generation_cancel.py) --------
    #: In-process providers whose unload could free memory under a running
    #: decode set this True: every call then carries a (private) cancel event
    #: so `cancel_inflight_generations` can stop it before an unload.
    _PRIVATE_CANCEL_EVENT_FOR_EJECT = False

    def _inflight_generations(self):
        """This instance's registry of in-flight (cancel-evented) generations."""
        registry = self.__dict__.get("_inflight_generation_registry")
        if registry is None:
            from .generation_cancel import InflightGenerations

            registry = self.__dict__.setdefault("_inflight_generation_registry", InflightGenerations())
        return registry

    def cancel_inflight_generations(
        self, *, reason: str = "model eject", drain_timeout_s: Optional[float] = None
    ) -> Dict[str, Any]:
        """Cancel every generation running on this instance and wait for them.

        Explicit bounded wait (`drain_timeout_s`, default
        `generation_cancel.DEFAULT_EJECT_DRAIN_TIMEOUT_S`); the outcome is
        logged and returned (`drained` False = something is still running)."""
        return self._inflight_generations().cancel_all(
            reason=reason,
            drain_timeout_s=drain_timeout_s,
            provider=getattr(self, "provider", None) or self.__class__.__name__,
            model=getattr(self, "model", None),
        )

    def _stop_inflight_before_unload(self, model_name: Any = None, *, drain_timeout_s: Optional[float] = None,
                                     refuse_if_running: bool = True) -> Dict[str, Any]:
        """The first step of every `unload_model`: stop what is running.

        With `refuse_if_running` (in-process lanes) a call that did not stop by
        the deadline makes the unload RAISE instead of freeing memory under it."""
        outcome = self.cancel_inflight_generations(
            reason=f"unload of {model_name or getattr(self, 'model', None)!s}",
            drain_timeout_s=drain_timeout_s,
        )
        self._last_unload_inflight = dict(outcome)
        if refuse_if_running and not outcome.get("drained", True):
            raise ProviderAPIError(
                f"Refusing to unload {getattr(self, 'model', None)!s}: {outcome.get('still_running')} "
                f"generation(s) still running {outcome.get('waited_s')}s after being cancelled "
                f"(drain_timeout_s={outcome.get('drain_timeout_s')}). Nothing was freed; retry the "
                "unload once they end."
            )
        return outcome

    def _structured_output_carries_media(self) -> bool:
        """Can this provider's structured-output lane transport media to the model?

        Provider-owned truth, in the shape ADR 0008 accepted for residency.
        Defaults to True: an HTTP provider sends the same multimodal body with a
        response_format attached. Override to False where the structured lane
        re-renders the prompt through a text-only encoder.
        """
        return True

    def supports_text_progress_events(self) -> bool:
        """Can this provider report the prefill/generation boundary for TEXT calls?

        Default False, and deliberately so: a phase line the UI renders is a
        claim about what the model is doing right now, and a provider that only
        learns the answer when the whole response arrives cannot make it. Only
        override where there is a real per-token / per-snapshot signal (see
        `abstractcore/providers/generation_progress.py`). When this is False the
        host's callback is dropped at the boundary and never reaches provider
        kwargs.
        """
        return False

    def supports_generation_cancel(self) -> bool:
        """Can this provider stop an in-flight generation when the host's event is set?

        Default False: the host's `cancel_event` is then consumed at the boundary
        (retry backoff + the base stream loop's per-chunk check) and never reaches
        provider kwargs. Override to True only where `_generate_internal` accepts
        `CANCEL_KWARG` and stops at a real observable point, raising
        `GenerationCancelledError` (see `providers/generation_cancel.py`).
        """
        return False

    def _generate_internal(
        self,
        prompt: str,
        messages: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        media: Optional[List["MediaContent"]] = None,
        stream: bool = False,
        response_model: Optional[Type[BaseModel]] = None,
        execute_tools: Optional[bool] = None,
        media_metadata: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> Union[GenerateResponse, Iterator[GenerateResponse]]:
        """
        Internal generation method to be implemented by subclasses.
        This is called by generate_with_telemetry.

        Args:
            prompt: The input prompt
            messages: Optional conversation history
            system_prompt: Optional system prompt
            tools: Optional list of available tools
            media: Optional list of processed MediaContent objects
            stream: Whether to stream the response
            response_model: Optional Pydantic model for structured output
            execute_tools: Whether to execute tools automatically (True) or let agent handle execution (False)
            **kwargs: Additional provider-specific parameters
        """
        raise NotImplementedError("Subclasses must implement _generate_internal")

    def _enhance_response_with_visual_tokens(
        self, response: GenerateResponse, media_metadata: List[Dict[str, Any]]
    ) -> GenerateResponse:
        """
        Enhance the response with visual token calculations for Glyph compression.
        This method is called automatically by BaseProvider for all providers.
        """
        try:
            # Calculate visual tokens using VLM token calculator
            provider_name = self.provider or self.__class__.__name__.lower().replace("provider", "")
            self.logger.debug(
                f"Calculating visual tokens for provider={provider_name}, model={self.model}"
            )

            visual_tokens = self._calculate_visual_tokens(media_metadata, provider_name, self.model)
            self.logger.debug(f"Calculated visual tokens: {visual_tokens}")

            if visual_tokens > 0:
                # Ensure response has metadata
                if not response.metadata:
                    response.metadata = {}

                # Add visual token information to metadata
                response.metadata["visual_tokens"] = visual_tokens

                # Ensure response has usage dict
                if not response.usage:
                    response.usage = {}

                # Add visual tokens to usage
                response.usage["visual_tokens"] = visual_tokens

                # Update total tokens to include visual tokens
                original_total = response.usage.get("total_tokens", 0)
                response.usage["total_tokens"] = original_total + visual_tokens

                self.logger.info(
                    f"Enhanced response with {visual_tokens} visual tokens (new total: {response.usage['total_tokens']})"
                )
            else:
                self.logger.debug("No visual tokens calculated - skipping enhancement")

        except Exception as e:
            self.logger.warning(f"Failed to enhance response with visual tokens: {e}")

        return response

    def _calculate_visual_tokens(
        self, media_metadata: List[Dict[str, Any]], provider: str, model: str
    ) -> int:
        """Calculate visual tokens from media metadata using VLM token calculator."""
        try:
            from ..utils.vlm_token_calculator import VLMTokenCalculator
            from pathlib import Path

            calculator = VLMTokenCalculator()
            total_visual_tokens = 0

            self.logger.debug(f"Processing {len(media_metadata)} media metadata items")

            for i, metadata in enumerate(media_metadata):
                self.logger.debug(
                    f"Metadata {i}: processing_method={metadata.get('processing_method')}"
                )

                # Check if this is Glyph compression
                if metadata.get("processing_method") == "direct_pdf_conversion":
                    glyph_cache_dir = metadata.get("glyph_cache_dir")
                    total_images = metadata.get("total_images", 0)

                    self.logger.debug(
                        f"Glyph metadata found: cache_dir={glyph_cache_dir}, total_images={total_images}"
                    )

                    if glyph_cache_dir and Path(glyph_cache_dir).exists():
                        # Get actual image paths
                        cache_dir = Path(glyph_cache_dir)
                        image_paths = list(cache_dir.glob("image_*.png"))

                        self.logger.debug(f"Found {len(image_paths)} images in cache directory")

                        if image_paths:
                            # Calculate tokens for all images
                            token_analysis = calculator.calculate_tokens_for_images(
                                image_paths=image_paths, provider=provider, model=model
                            )
                            total_visual_tokens += token_analysis["total_tokens"]

                            self.logger.debug(
                                f"Calculated {token_analysis['total_tokens']} visual tokens for {len(image_paths)} Glyph images"
                            )
                        else:
                            # Fallback: estimate based on total_images
                            base_tokens = calculator.PROVIDER_CONFIGS.get(provider, {}).get(
                                "base_tokens", 512
                            )
                            estimated_tokens = total_images * base_tokens
                            total_visual_tokens += estimated_tokens

                            self.logger.debug(
                                f"Estimated {estimated_tokens} visual tokens for {total_images} Glyph images (fallback)"
                            )
                    else:
                        self.logger.debug(
                            f"Cache directory not found or doesn't exist: {glyph_cache_dir}"
                        )

            self.logger.debug(f"Total visual tokens calculated: {total_visual_tokens}")
            return total_visual_tokens

        except Exception as e:
            self.logger.warning(f"Failed to calculate visual tokens: {e}")
            return 0

    def _initialize_token_limits(self):
        """Initialize default token limits based on model capabilities"""
        # Set default max_tokens if not provided
        if self.max_tokens is None:
            self.max_tokens = self._get_default_context_window()

        # Set default max_output_tokens if not provided. This is the model's
        # TRUE output ceiling from the registry — used as the value to send
        # ONLY when a caller did NOT specify a cap AND the provider's API
        # requires a bound (see _requires_output_cap). When the caller
        # explicitly set the cap, honor it verbatim (never overwrite with the
        # registry default, even if they happened to pass 2048).
        if (
            not getattr(self, "_max_output_tokens_explicit", False)
            and self.max_output_tokens == 2048
        ):
            default_max_output = self._get_default_max_output_tokens()
            if default_max_output != 2048:  # If we found a different default
                self.max_output_tokens = default_max_output

        # Validate parameters after setting defaults
        self._validate_token_parameters()

        # Run enhanced validation and warn about potential issues
        self._check_token_configuration_warnings()

    def _check_token_configuration_warnings(self):
        """Check token configuration and emit warnings for potential issues"""
        import warnings

        try:
            warnings_list = self.validate_token_constraints()
            for warning in warnings_list[:3]:  # Limit to first 3 warnings to avoid spam
                warnings.warn(
                    f"Token configuration warning for {self.model}: {warning}",
                    UserWarning,
                    stacklevel=4,
                )

            # Also log warnings for debugging
            if warnings_list and hasattr(self, "logger"):
                self.logger.debug(
                    f"Token configuration warnings for {self.model}: {'; '.join(warnings_list)}"
                )

        except Exception as e:
            # Don't fail provider initialization due to validation warnings
            if hasattr(self, "logger"):
                self.logger.debug(f"Error checking token configuration warnings: {e}")

    def _get_default_max_output_tokens(self) -> int:
        """Get default max_output_tokens using JSON capabilities as single source of truth"""
        from ..architectures import get_model_capabilities

        # Fallback chain: Exact model → Model family → Provider defaults → Global defaults
        capabilities = get_model_capabilities(self.model)

        if capabilities:
            max_output_tokens = capabilities.get("max_output_tokens")
            if max_output_tokens:
                self.logger.debug(
                    f"Using max_output_tokens {max_output_tokens} from model capabilities for {self.model}"
                )
                return max_output_tokens

        # If no exact match, try model family/generation fallback
        model_lower = self.model.lower()

        # Family-based fallback patterns (same as context window)
        family_patterns = {
            "gpt-4": ["gpt-4", "gpt4"],
            "gpt-3.5": ["gpt-3.5", "gpt3.5"],
            "claude-3": ["claude-3"],
            "claude-3.5": ["claude-3.5"],
            "llama": ["llama"],
            "qwen": ["qwen"],
            "mistral": ["mistral"],
        }

        for family, patterns in family_patterns.items():
            if any(pattern in model_lower for pattern in patterns):
                family_caps = get_model_capabilities(family)
                if family_caps and family_caps.get("max_output_tokens"):
                    max_output_tokens = family_caps["max_output_tokens"]
                    self.logger.debug(
                        f"Using max_output_tokens {max_output_tokens} from family {family} for {self.model}"
                    )
                    return max_output_tokens

        # Use JSON capabilities as single source of truth for defaults
        from ..architectures import get_context_limits

        limits = get_context_limits(self.model)
        max_output_tokens = limits["max_output_tokens"]
        self.logger.debug(
            f"Using default max_output_tokens {max_output_tokens} from model_capabilities.json for {self.model}"
        )
        return max_output_tokens

    def _get_default_context_window(self) -> int:
        """Get default context window using JSON capabilities as single source of truth"""
        from ..architectures import get_model_capabilities

        # Fallback chain: Exact model → Model family → Provider defaults → Global defaults
        capabilities = get_model_capabilities(self.model)

        if capabilities:
            max_tokens = capabilities.get("max_tokens")
            if max_tokens:
                self.logger.debug(
                    f"Using max_tokens {max_tokens} from model capabilities for {self.model}"
                )
                return max_tokens

        # If no exact match, try model family/generation fallback
        model_lower = self.model.lower()

        # Family-based fallback patterns
        family_patterns = {
            "gpt-4": ["gpt-4", "gpt4"],
            "gpt-3.5": ["gpt-3.5", "gpt3.5"],
            "claude-3": ["claude-3"],
            "claude-3.5": ["claude-3.5"],
            "llama": ["llama"],
            "qwen": ["qwen"],
            "mistral": ["mistral"],
        }

        for family, patterns in family_patterns.items():
            if any(pattern in model_lower for pattern in patterns):
                family_caps = get_model_capabilities(family)
                if family_caps and family_caps.get("max_tokens"):
                    max_tokens = family_caps["max_tokens"]
                    self.logger.debug(
                        f"Using max_tokens {max_tokens} from family {family} for {self.model}"
                    )
                    return max_tokens

        # Use JSON capabilities as single source of truth for defaults
        from ..architectures import get_context_limits

        limits = get_context_limits(self.model)
        max_tokens = limits["max_tokens"]
        self.logger.debug(
            f"Using default max_tokens {max_tokens} from model_capabilities.json for {self.model}"
        )
        return max_tokens

    def _verified_output_ceiling_source(self) -> Optional[str]:
        """Where this instance's output ceiling comes from, when it is a FACT; else None.

        A fact is a model_capabilities.json entry for the model (its own row, an alias,
        or the registry's partial-match ladder — never the architecture defaults
        `get_model_capabilities` falls back to for unknown models), or a runtime limit a
        provider measured itself and recorded in `_output_ceiling_source` (e.g. a GGUF
        n_ctx). Cached per model name.
        """
        own = getattr(self, "_output_ceiling_source", None)
        if isinstance(own, str) and own.strip():
            return own.strip()
        model = str(getattr(self, "model", "") or "")
        cache = getattr(self, "_registry_ceiling_cache", None)
        if isinstance(cache, tuple) and len(cache) == 2 and cache[0] == model:
            return cache[1]
        source: Optional[str] = None
        try:
            from ..architectures.detection import lookup_registry_model_capabilities

            row = lookup_registry_model_capabilities(model) if model else None
            if isinstance(row, dict) and row:
                source = "model_capabilities.json:max_output_tokens"
        except Exception:
            source = None
        self._registry_ceiling_cache = (model, source)
        return source

    def _prepare_generation_kwargs(self, **kwargs) -> Dict[str, Any]:
        """
        Prepare generation kwargs by translating unified token parameters
        to provider-specific ones.

        Args:
            **kwargs: Generation parameters including unified token params

        Returns:
            Dictionary with provider-specific parameters
        """
        # Get effective token limits
        max_tokens, max_output_tokens, max_input_tokens = self._calculate_effective_token_limits()

        result_kwargs = kwargs.copy()

        # Only carry an output cap forward when the CALLER actually chose one
        # (per-call kwarg or an explicit constructor value). When they did not,
        # DO NOT fabricate the registry default here — leaving the key absent
        # lets the provider resolver (_resolve_output_token_cap) decide
        # omit-vs-registry-max per its API (no silent budget; ADR 0001).
        caller_specified = (
            "max_output_tokens" in kwargs and kwargs.get("max_output_tokens") is not None
        ) or getattr(self, "_max_output_tokens_explicit", False)
        if caller_specified:
            # Safety clamp: never exceed the provider/model's configured
            # max_output_tokens. Upstream callers may request large budgets from
            # stale capabilities; providers must not forward values that violate
            # the model's hard limits (Anthropic returns 400 for this).
            requested = kwargs.get("max_output_tokens", self.max_output_tokens)
            try:
                effective_max_output_i = int(requested)
            except Exception:
                effective_max_output_i = int(max_output_tokens)
            if effective_max_output_i <= 0:
                effective_max_output_i = int(max_output_tokens)
            # An UNREGISTERED model's ceiling is a guessed default (4096 out of
            # `default_capabilities`), not a fact about the model, so it never cuts
            # a budget the caller asked for: the request goes out as given and the
            # server enforces its own limit (it rejects an invalid value loudly).
            # Live defect 2026-10-25: max_tokens=12000 on the then-unregistered
            # claude-haiku-5-5 / gpt-6-luna (OpenAI-compatible proxy) was cut to 4096
            # and the JSON answer came back truncated. A constructor cap is the
            # caller's own choice and still bounds per-call requests as before.
            ceiling_source = (
                "max_output_tokens set on this instance"
                if getattr(self, "_max_output_tokens_explicit", False)
                else self._verified_output_ceiling_source()
            )
            if effective_max_output_i > int(max_output_tokens) and ceiling_source is not None:
                # ADR-0026 §1: this reduction is a budget the caller explicitly
                # asked for and will not get. It must never happen quietly —
                # the overwhelmingly common cause is an UNDERSTATED
                # model_capabilities.json entry, not a real model limit, and
                # without this warning the symptom is an unexplained short
                # completion. Attribute it to the registry key so it is
                # actionable.
                detail = (
                    f"Clamping caller-requested max_output_tokens for {self.model}: "
                    f"requested={effective_max_output_i} "
                    f"clamped_to={int(max_output_tokens)} "
                    f"(source: {ceiling_source} for this model). If the model "
                    "really supports more, widen the registry entry."
                )
                # The comment above says "it must never happen quietly" and then
                # this happened quietly for every caller: importing abstractcore
                # sets the root logger to ERROR and leaves every `abstractcore.*`
                # logger at NOTSET, so a `logger.warning` record here is NEVER
                # CREATED — not filtered, not written, not anywhere. 204 of the 278
                # registry entries carry a limit below 81920, so this silently cut
                # a caller's budget on most models in the catalogue. ADR 0001
                # requires the reduction be visible; `warnings.warn` is on by
                # default and is what actually reaches the caller.
                self.logger.warning(detail)
                warnings.warn(f"#FALLBACK {detail}", RuntimeWarning, stacklevel=3)
                self._last_output_budget_clamp = {
                    "requested": effective_max_output_i,
                    "granted": int(max_output_tokens),
                    "source": ceiling_source,
                    "model": self.model,
                }
                effective_max_output_i = int(max_output_tokens)
            result_kwargs["max_output_tokens"] = effective_max_output_i
        else:
            # No caller cap: drop any inherited key so the resolver sees "unset".
            result_kwargs.pop("max_output_tokens", None)

        # Add unified generation parameters with fallback hierarchy:
        # kwargs -> constructor/model metadata -> legacy defaults.
        temperature = result_kwargs.get("temperature", self.temperature)
        if temperature is None:
            temperature = self.temperature
        result_kwargs["temperature"] = temperature

        for key in ("top_p", "top_k"):
            if key in result_kwargs:
                if result_kwargs.get(key) is None:
                    result_kwargs.pop(key, None)
                continue
            value = getattr(self, key, None)
            if value is None:
                value = self._metadata_generation_default(key, None)
            if value is not None:
                result_kwargs[key] = value

        seed_value = self._normalize_seed(result_kwargs.get("seed", self.seed))
        if seed_value is not None:
            result_kwargs["seed"] = seed_value
        else:
            # Do not forward seed when unset/random (None or negative sentinel like -1).
            result_kwargs.pop("seed", None)

        return result_kwargs

    @staticmethod
    def _normalize_seed(seed: Any) -> Optional[int]:
        """Normalize seed semantics across providers.

        - None or any negative value -> None (meaning: don't send a provider seed / random).
        - Non-bool numeric-ish values -> int(seed) if >= 0.
        """
        try:
            if seed is None:
                return None
            if isinstance(seed, bool):
                return None
            seed_i = int(seed)
            return seed_i if seed_i >= 0 else None
        except Exception:
            return None

    def _extract_generation_params(self, **kwargs) -> Dict[str, Any]:
        """
        Extract generation parameters with consistent fallback hierarchy.

        Returns:
            Dict containing temperature, seed, and other generation parameters
        """
        params = {}

        # Temperature (always present)
        temperature = kwargs.get("temperature", self.temperature)
        if temperature is None:
            temperature = self.temperature
        params["temperature"] = temperature

        for key in ("top_p", "top_k"):
            if key in kwargs:
                value = kwargs.get(key)
            else:
                value = getattr(self, key, self._metadata_generation_default(key, None))
            if value is not None:
                params[key] = value

        # Seed (only if not None)
        seed_value = self._normalize_seed(kwargs.get("seed", self.seed))
        if seed_value is not None:
            params["seed"] = seed_value

        return params

    @staticmethod
    def _looks_like_aborted_generation(response: Any) -> bool:
        """True when a 200 completion is the CORPSE of an aborted generation.

        operator 2026-08-02 (LM Studio, qwen3.6-35b-a3b): a generation that is
        cut mid-tool-call — client disconnect, server stop, backend abort —
        comes back as a perfectly ordinary-looking success::

            {"message": {"role":"assistant",
                         "content":"Good, I have the context. Let me continue…",
                         "tool_calls": []},
             "finish_reason": "stop",
             "usage": {"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}

        The tool call the model was actually emitting is dropped on the floor
        (server log: "Failed to generate a tool call (this tool call will be
        omitted from the response)"); the HTTP body carries NO error field, so
        `finish_reason` alone cannot tell this apart from a real answer.

        The one signal that survives is the usage block: a completion that
        produced text CANNOT have consumed zero prompt tokens and produced
        zero completion tokens. Zero-everything usage next to non-empty
        content is physically impossible for a completed generation — it is
        the abort marker (LM Studio also empties `stats`). We therefore key on
        exactly that pair, and only when there are NO tool calls (a response
        that carried its tool calls through is not lost work).

        Deliberately NOT flagged:
        - usage absent/None entirely — some providers simply do not report it,
          and "unknown" is not "aborted" (evidence law: missing evidence is
          UNKNOWN, never a verdict);
        - zero usage with empty content — that is the all-empty transient
          already owned by `_raise_if_empty_completion`;
        - any response bearing tool calls.
        """
        try:
            if response is None or not isinstance(response, GenerateResponse):
                return False
            if getattr(response, "tool_calls", None):
                return False
            usage = getattr(response, "usage", None)
            if not isinstance(usage, dict) or not usage:
                return False  # UNKNOWN, not aborted
            counters = [
                usage.get(k)
                for k in (
                    "input_tokens",
                    "output_tokens",
                    "total_tokens",
                    "prompt_tokens",
                    "completion_tokens",
                )
                if usage.get(k) is not None
            ]
            if not counters:
                return False  # UNKNOWN, not aborted
            if any(bool(c) for c in counters):
                return False  # real accounting -> a real completion
            content = getattr(response, "content", None)
            reasoning = getattr(response, "reasoning", None)
            spoke = bool(isinstance(content, str) and content.strip()) or bool(
                isinstance(reasoning, str) and reasoning.strip()
            )
            return spoke
        except Exception:
            return False

    def _annotate_output_truncation(self, response: Any) -> None:
        """Mark + warn when a response was cut off — by the output cap OR by an abort.

        Two ways a generation dies mid-flight, both of which must never be
        silent (ADR 0001), both annotated on `metadata`:

        - `output_truncated=True` + `truncation_kind="output_cap"`:
          finish_reason == 'length', the model reached max_output_tokens.
        - `output_truncated=True` + `truncation_kind="aborted_generation"`
          (+ `generation_aborted=True`): a zero-usage 200 whose tool call the
          server dropped — see `_looks_like_aborted_generation`. finish_reason
          lies ('stop'), so it is keyed on usage instead.

        Consumers (the runtime LLM_CALL effect, the agent loops' parse nodes)
        read `truncation_kind` to decide RETRY-THE-STEP vs accept-the-turn.
        Best-effort; never raises."""
        try:
            if response is None:
                return
            fr = str(getattr(response, "finish_reason", "") or "").strip().lower()
            capped = fr in ("length", "max_tokens", "max_output_tokens")
            aborted = (not capped) and self._looks_like_aborted_generation(response)
            if not capped and not aborted:
                return
            meta = getattr(response, "metadata", None)
            if not isinstance(meta, dict):
                meta = {}
                try:
                    response.metadata = meta
                except Exception:
                    return
            if meta.get("output_truncated"):
                return  # already annotated (e.g. structured retry re-entry)
            meta["output_truncated"] = True
            meta["truncation_kind"] = "output_cap" if capped else "aborted_generation"
            usage = getattr(response, "usage", None)
            produced = usage.get("output_tokens") if isinstance(usage, dict) else None
            import warnings as _warnings

            if aborted:
                meta["generation_aborted"] = True
                _warnings.warn(
                    f"Aborted generation for model '{getattr(self, 'model', '?')}': the provider "
                    f"returned a zero-usage completion (finish_reason={fr!r}, usage={usage!r}) with "
                    "content but no tool calls — the generation was cut mid-flight and any tool call "
                    "it was emitting was dropped. This is lost work, not an answer; retry the step.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return

            _warnings.warn(
                f"Output truncated for model '{getattr(self, 'model', '?')}': the response hit the "
                f"output-token limit (finish_reason={fr!r}"
                + (f", output_tokens={produced}" if produced is not None else "")
                + "). Content is incomplete; raise/omit max_output_tokens to allow a longer response.",
                RuntimeWarning,
                stacklevel=3,
            )
        except Exception:
            # Observability annotation must never break generation.
            pass

    def _requires_output_cap(self) -> bool:
        """Whether this provider's API REQUIRES an output-token bound.

        Default False: when the caller specified no cap we omit the parameter
        so the model uses its full output capability (ADR 0001 / use-full-
        capability). Providers whose API mandates a bound (Anthropic Messages)
        or whose backend default would truncate/run away (Ollama num_predict,
        local generators) override this to True and then send the model's true
        registry max as the bound. Overriding subclasses that keep their own
        `_get_provider_max_tokens_param` are unaffected.

        INSTANCE OVERRIDE (F5, 2026-07-15): a per-instance
        `requires_output_cap=True` (constructor kwarg or endpoint-profile field)
        forces the bound WITHOUT subclassing. This is the guard for arbitrary
        `base_url` OpenAI-compatible servers whose omit-default TRUNCATES — the
        confirmed case is Text-Generation-Inference (TGI), which defaults to
        ~100 output tokens when `max_tokens` is absent (a regression from the
        pre-fix registry send). Such deployments set `requires_output_cap: true`
        in their endpoint profile / at construction; no new subclass needed.
        """
        flag = getattr(self, "_requires_output_cap_override", None)
        if isinstance(flag, bool):
            return flag
        return False

    def _resolve_output_token_cap(self, kwargs: Dict[str, Any]) -> Optional[int]:
        """Shared resolution honoring caller intent.

        Returns the explicit cap when the caller set one (per-call kwarg or
        constructor); otherwise None ("omit — use full capability") unless the
        provider requires a bound, in which case the model's true registry max.
        """
        per_call = kwargs.get("max_output_tokens")
        if per_call is not None:
            return per_call
        if getattr(self, "_max_output_tokens_explicit", False):
            return self.max_output_tokens
        if self._requires_output_cap():
            return self.max_output_tokens
        return None

    def _get_provider_max_tokens_param(self, kwargs: Dict[str, Any]) -> Optional[int]:
        """
        Extract the appropriate max tokens parameter for this provider.
        Subclasses may override for provider-specific naming, but should defer
        to `_resolve_output_token_cap` for the explicit-vs-default policy.

        Returns the output-token cap, or None meaning "omit the parameter"
        (use the model's full capability).
        """
        return self._resolve_output_token_cap(kwargs)

    def _handle_prompted_tool_execution(
        self,
        response: GenerateResponse,
        tools: List[Dict[str, Any]],
        execute_tools_param: bool = None,
    ) -> GenerateResponse:
        """Handle tool execution for prompted responses (shared implementation)"""
        if not response.content:
            return response

        # Parse tool calls from response content using UniversalToolHandler
        tool_call_response = self.tool_handler.parse_response(response.content, mode="prompted")
        tool_calls = tool_call_response.tool_calls

        if not tool_calls:
            return response

        # Execute with events and return result
        return self._execute_tools_with_events(response, tool_calls, execute_tools_param)

    def _execute_tools_with_events(
        self, response: GenerateResponse, tool_calls: List, execute_tools_param: bool = None
    ) -> GenerateResponse:
        """Core tool execution with event emission (shared implementation)"""
        # Check if tool execution is enabled
        should_execute = (
            execute_tools_param if execute_tools_param is not None else self.execute_tools
        )

        if not should_execute:
            # Tool execution disabled - return response with tool calls but don't execute
            self.logger.debug(
                "Provider-side tool execution disabled (expected for runtime/host tool execution); "
                "returning response with tool calls."
            )
            return response

        # Emit tool started event
        event_data = {
            "tool_calls": [{"name": call.name, "arguments": call.arguments} for call in tool_calls],
            "tool_count": len(tool_calls),
            "model": self.model,
            "provider": self.__class__.__name__,
        }

        from ..events import emit_global

        emit_global(EventType.TOOL_STARTED, event_data, source=self.__class__.__name__)

        # Execute tools
        tool_results = execute_tools(tool_calls)

        # Emit tool completed event
        after_event_data = {
            "tool_results": [
                {
                    "name": call.name,
                    "success": result.success,
                    "error": str(result.error) if result.error else None,
                }
                for call, result in zip(tool_calls, tool_results)
            ],
            "successful_count": sum(1 for r in tool_results if r.success),
            "failed_count": sum(1 for r in tool_results if not r.success),
            "model": self.model,
            "provider": self.__class__.__name__,
        }

        emit_global(EventType.TOOL_COMPLETED, after_event_data, source=self.__class__.__name__)

        # Track tool calls
        for call, result in zip(tool_calls, tool_results):
            self._track_tool_call(
                tool_name=call.name,
                arguments=call.arguments,
                success=result.success,
                error=result.error if not result.success else None,
            )

        # Format tool results and append to response
        results_text = self._format_tool_results(tool_calls, tool_results)

        # Return updated response with tool results
        # Use the cleaned content from tool parsing
        tool_call_response = self.tool_handler.parse_response(response.content, mode="prompted")
        cleaned_content = tool_call_response.content or ""
        return GenerateResponse(
            content=cleaned_content + results_text,
            model=response.model,
            finish_reason=response.finish_reason,
            raw_response=response.raw_response,
            usage=response.usage,
            tool_calls=response.tool_calls,  # Keep original format
            metadata=response.metadata,
        )

    def _format_tool_results(self, tool_calls: List, tool_results: List) -> str:
        """Format tool results with tool transparency (shared implementation)"""
        results_text = "\n\nTool Results:\n"
        for call, result in zip(tool_calls, tool_results):
            # Format parameters for display (limit size)
            params_str = preview_text(
                str(call.arguments) if call.arguments else "{}", max_chars=100
            )

            # Show tool name and parameters for transparency
            results_text += f"🔧 Tool: {call.name}({params_str})\n"

            # Show result
            if result.success:
                results_text += f"- {result.output}\n"
            else:
                results_text += f"- Error: {result.error}\n"
            results_text += "\n"  # Add spacing between tool calls

        return results_text

    def _convert_native_tool_calls_to_standard(
        self, native_tool_calls: List[Dict[str, Any]]
    ) -> List:
        """Convert native API tool calls to standard ToolCall objects (shared implementation)"""
        from ..tools.core import ToolCall
        import json

        tool_calls = []
        for call in native_tool_calls:
            arguments = call.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}

            tool_calls.append(
                ToolCall(name=call.get("name", ""), arguments=arguments, call_id=call.get("id"))
            )
        return tool_calls

    # Timeout management methods
    def get_timeout(self) -> float:
        """Get the current HTTP request timeout in seconds."""
        return self._timeout

    def set_timeout(self, timeout: float) -> None:
        """Set the HTTP request timeout in seconds."""
        self._timeout = timeout
        # Update HTTP clients if they exist
        self._update_http_client_timeout()

    def get_recovery_timeout(self) -> float:
        """Get the current circuit breaker recovery timeout in seconds."""
        return self.retry_manager.config.recovery_timeout

    def set_recovery_timeout(self, timeout: float) -> None:
        """Set the circuit breaker recovery timeout in seconds."""
        self.retry_manager.config.recovery_timeout = timeout

    def get_tool_timeout(self) -> float:
        """Get the current tool execution timeout in seconds."""
        return self._tool_timeout

    def set_tool_timeout(self, timeout: float) -> None:
        """Set the tool execution timeout in seconds."""
        self._tool_timeout = timeout

    def _update_http_client_timeout(self) -> None:
        """Update HTTP client timeout if the provider has one. Override in subclasses."""
        pass

    # Prompt cache management methods
    def supports_prompt_cache(self) -> bool:
        """Return True if this provider supports best-effort prompt caching.

        Semantics differ by provider:
        - Remote providers (OpenAI): `prompt_cache_key` is forwarded; cache is managed server-side.
        - Local providers (MLX / llama.cpp): in-process KV/prefix caches can be retained across calls.
        """
        return False

    def prompt_cache_supports_kv_source_of_truth(self) -> bool:
        """Return True if this provider can use the prompt cache as the context source-of-truth.

        When True, callers may omit `system_prompt`, `tools`, and `messages` and send only the
        delta user `prompt` each turn, relying on the in-process KV cache keyed by
        `prompt_cache_key` to retain prior context (append-only semantics).
        """
        return False

    def get_prompt_cache_capabilities(self) -> PromptCacheCapabilities:
        """Return the provider prompt-cache capability profile.

        Providers may override this for richer capability reporting. The default implementation keeps
        backward compatibility with existing providers that only override `supports_prompt_cache()`
        and the optional backend hooks.
        """
        supported = bool(self.supports_prompt_cache())
        if not supported:
            return PromptCacheCapabilities()

        create_overridden = (
            type(self)._prompt_cache_backend_create is not BaseProvider._prompt_cache_backend_create
        )
        clone_overridden = (
            type(self)._prompt_cache_backend_clone is not BaseProvider._prompt_cache_backend_clone
        )
        append_overridden = (
            type(self)._prompt_cache_backend_append is not BaseProvider._prompt_cache_backend_append
        )
        set_overridden = type(self).prompt_cache_set is not BaseProvider.prompt_cache_set
        save_overridden = type(self).prompt_cache_save is not BaseProvider.prompt_cache_save
        load_overridden = type(self).prompt_cache_load is not BaseProvider.prompt_cache_load

        supports_update = bool(create_overridden and append_overridden)
        supports_fork = bool(create_overridden and clone_overridden)
        supports_prepare_modules = bool(
            create_overridden and clone_overridden and append_overridden
        )
        supports_ttl = bool(
            supports_prepare_modules or supports_update or supports_fork or set_overridden
        )
        mode = "local_control_plane" if supports_prepare_modules else "keyed"

        notes: List[str] = []
        if mode == "keyed":
            notes.append(
                "Provider accepts prompt cache keys but does not expose the full local prompt-cache control plane."
            )

        return PromptCacheCapabilities(
            supported=True,
            mode=mode,
            supports_set=True,
            supports_clear=True,
            supports_update=supports_update,
            supports_fork=supports_fork,
            supports_prepare_modules=supports_prepare_modules,
            supports_stats=True,
            supports_save=bool(save_overridden),
            supports_load=bool(load_overridden),
            supports_ttl=supports_ttl,
            notes=tuple(notes),
        )

    def prompt_cache_supports_operation(self, operation: str) -> bool:
        return self.get_prompt_cache_capabilities().supports_operation(operation)

    def prompt_cache_artifact_extension(self) -> str:
        """Return the default on-disk extension for durable prompt-cache artifacts."""
        return ".safetensors"

    def prompt_cache_cache_backend(self) -> str:
        """Return a stable backend id for in-process prompt-cache artifacts."""
        provider = str(getattr(self, "provider", "") or "").strip().lower()
        return provider or self.__class__.__name__.lower()

    def prompt_cache_engine_fingerprint(self) -> str:
        """Return a stable identifier of the inference ENGINE + version that
        produced (and can validly reload) a durable KV artifact.

        KV cache serialization/layout is engine-and-version specific: an
        mlx-lm or transformers upgrade can change what a saved cache means,
        and reloading a stale-layout artifact injects wrong KV with NO error
        (the silently-wrong-cache class, backlog 0817). This fingerprint is
        recorded at compile and checked at reuse: a MISMATCH refuses and
        recompiles; an ABSENT fingerprint (pre-0817 artifact) is accepted with
        a labeled #FALLBACK — never a silent stale-engine load.

        Default is "" (engine unknown / not version-pinnable). Providers that
        own a durable-artifact backend override this with e.g. ``mlx_lm==X.Y``.
        """
        return ""

    def prompt_cache_tokenizer_fingerprint(self) -> str:
        """Return a stable identity of the TOKENIZER + chat template whose
        token-id stream a durable KV artifact encodes (backlog 0817, axis 2).

        `rendered_recipe_sha256` hashes rendered TEXT; a tokenizer.json or
        chat-template refresh under the SAME model id changes text→ids and
        makes a reused artifact silently wrong. This fingerprint is recorded
        at compile and checked at reuse: a MISMATCH refuses (recompile or
        loud error), an ABSENT recorded value (pre-axis artifact) is accepted
        with a labeled #FALLBACK, and an unavailable CURRENT value (tokenizer
        not loaded yet) abstains — a later gate that has the tokenizer
        re-checks. Never a silent stale-tokenizer load.

        Default is "" (tokenizer identity not observable). Providers that own
        a loaded tokenizer override this via
        `tokenizer_fingerprint.tokenizer_fingerprint_for(...)`.
        """
        return ""

    def prompt_cache_model_config_fingerprint(self) -> str:
        """Return a stable identity of the model config's KV GEOMETRY whose
        tensors a durable KV artifact encodes (backlog 0817, axis 3).

        A `config.json` edit under the SAME model id — rope_theta/rope_scaling
        retunes, sliding-window layout changes — re-defines what the cached
        K/V tensors MEAN while leaving no textual (axis 0) or tokenizer
        (axis 2) trace. This fingerprint is recorded at compile and checked at
        reuse with the shared three-way verdict: MISMATCH refuses (recompile
        or loud error), an ABSENT recorded value (pre-axis artifact) is
        accepted with a labeled #FALLBACK, an unavailable CURRENT value
        (model not loaded yet) abstains for a later gate to re-check.

        Default is "" (config not observable). Providers that hold a loaded
        model config override this via
        `model_config_fingerprint.model_config_fingerprint_for(...)`.
        """
        return ""

    def prompt_cache_weights_fingerprint(self) -> str:
        """Return a CHEAP identity of the WEIGHTS that computed a durable KV
        artifact's tensors (backlog 0817, axis 4).

        A checkpoint swap under the same model id (force-pushed revision,
        re-quantized GGUF, edited shards) leaves text/tokenizer/config traces
        all identical while the projections that produced the cached tensors
        are gone. Recorded at compile, checked at reuse with the shared
        three-way verdict: MISMATCH refuses (recompile or loud error), ABSENT
        recorded value (pre-axis artifact) reuses with a labeled #FALLBACK,
        unavailable CURRENT value abstains for a later gate. Full-content
        hashing of multi-GB weights is deliberately out of scope (tiered
        cheap subjects; see `weights_fingerprint`).

        Default is "" (weights not observable). Providers that can see their
        weights override this via `weights_fingerprint.*`.
        """
        return ""

    def prompt_cache_artifact_format(self) -> str:
        """Return a stable provider artifact format id for durable prompt-cache artifacts."""
        return f"abstractcore-{self.prompt_cache_cache_backend()}-prompt-cache/v1"

    def prompt_cache_render_fragment(
        self,
        *,
        prompt: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
        prefilled_modules: Optional[Sequence[str]] = None,
    ) -> Optional[PromptCacheRenderedFragment]:
        """Render prompt input exactly as this provider would append it to a prompt cache.

        Providers with durable bloc-artifact support override this. Returning None means the
        provider cannot safely expose an exact rendered-prefix artifact for this request.
        """
        _ = (prompt, messages, system_prompt, tools, add_generation_prompt, prefilled_modules)
        return None

    # ------------------------------------------------------------------
    # Bloc composition (prompt-cache composability)
    # ------------------------------------------------------------------
    #
    # A BLOC is an independently-cached, independently-keyed slice of ONE
    # rendered conversation. The whole point of keeping `system`, `tools`,
    # `memory`, `history`, ... as separate blocs is that a bloc's KV state can
    # be built once and recombined across sessions and agents.
    #
    # THE COMPOSABILITY INVARIANT (this is the contract; everything below
    # exists to enforce it):
    #
    #   (C1) SLOT ORDER. Blocs are laid out in the renderer's slot order
    #        (system -> tools -> messages -> prompt -> generation prompt). A
    #        bloc may only occupy slots at or after its predecessor's highest
    #        slot. Out-of-order blocs would render INTO the middle of an
    #        already-cached region and are rejected.
    #
    #   (C2) SUCCESSOR INDEPENDENCE. Bloc k's rendered token sequence is a
    #        function of blocs 1..k ONLY. It must not change when bloc k+1
    #        changes or disappears. This is what makes a bloc's cache key
    #        (`PromptCacheModule.fingerprint`, which hashes blocs 1..k via the
    #        chained prefix hash) a truthful name for its bytes.
    #
    #   (C3) CONCATENATION EQUALS THE SINGLE-SHOT RENDER. For every k,
    #          concat(fragment_1..fragment_k)
    #        must be a token-for-token PREFIX of what this provider's own
    #        `generate()` builds for the union of blocs 1..k. Not "similar
    #        bytes": the same token ids, at the same positions.
    #
    # Why (C2) is not free: chat templates FOLD content together. Qwen/ChatML
    # (and every other format in `_build_prompt_fragment`) renders the tool
    # instructions INSIDE the single system turn — one `<|im_start|>system`
    # block, never two. So the bytes that follow the system text depend on
    # whether a tools bloc exists. Rendering each bloc as its own standalone
    # conversation emitted TWO consecutive `<|im_start|>system` blocks, bytes
    # `generate()` never produces; the tools bloc and everything after it was
    # dead weight in the KV cache (measured token LCP 618/2148 on the live
    # agent prefix, 375/668 on the fixture below).
    #
    # The fix is not to merge the blocs. It is to stop treating a bloc as a
    # conversation: a bloc boundary is a CUT INSIDE ONE RENDERED CONVERSATION.
    # The `system` bloc holds `<|im_start|>system\n<text>` — with the closing
    # tag deliberately NOT included, because the closing tag is exactly the
    # part a successor can still rewrite. The `tools` bloc then holds
    # `\n\n<tools><|im_end|>\n`, and the concatenation is byte-identical to the
    # single-shot render.
    #
    # Generalization to N blocs, with no per-template knowledge: the cut after
    # bloc k is the MAXIMAL SUCCESSOR-INDEPENDENT PREFIX of the render of
    # blocs 1..k — the longest string that is a prefix of the render under
    # EVERY admissible continuation. It is computed by rendering the union
    # against a fixed family of canonical probes and taking their common
    # prefix, then backing off to the last token index on which all probes
    # agree (BPE can merge across a character seam even when the strings
    # agree). Both steps depend on blocs 1..k only, so (C2) holds by
    # construction, and (C3) is asserted, not assumed.

    def prompt_cache_render_bloc_text(
        self,
        *,
        prompt: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
    ) -> Optional[str]:
        """Render logical content EXACTLY as this provider's `generate()` renders it.

        This is the single source of truth the bloc planner cuts up. A provider
        may only override this if the returned text is the same text
        `generate()` would build for the same arguments — the planner's whole
        guarantee is relative to it. Returning None (the default) means the
        provider has no such renderer and bloc planning is unavailable; the
        legacy per-module append path is used instead.
        """
        _ = (prompt, messages, system_prompt, tools, add_generation_prompt)
        return None

    def prompt_cache_encode_bloc_text(self, text: str) -> Optional[List[int]]:
        """Tokenize rendered text with the model's own tokenizer (no specials added)."""
        tok = getattr(self, "tokenizer", None)
        if tok is None or not isinstance(text, str):
            return None
        try:
            ids = tok.encode(text, add_special_tokens=False)
        except TypeError:
            try:
                ids = tok.encode(text)
            except Exception:
                return None
        except Exception:
            return None
        try:
            return [int(i) for i in ids]
        except Exception:
            return None

    @staticmethod
    def _bloc_union(modules: Sequence["PromptCacheModule"]) -> Dict[str, Any]:
        """Fold an ordered bloc list into the ONE logical conversation it denotes."""
        system_parts: List[str] = []
        tools: List[Dict[str, Any]] = []
        messages: List[Dict[str, Any]] = []
        prompt_parts: List[str] = []
        add_generation_prompt = False
        for mod in modules:
            if mod.system_prompt:
                system_parts.append(str(mod.system_prompt))
            if mod.tools:
                tools.extend(mod.tools)
            if mod.messages:
                messages.extend(mod.messages)
            if mod.prompt:
                prompt_parts.append(str(mod.prompt))
            if mod.add_generation_prompt:
                add_generation_prompt = True
        return {
            # `\n\n` joins multiple system blocs into the ONE system turn the
            # templates expect — the same separator the renderers use to fold
            # the tool instructions in.
            "system_prompt": "\n\n".join(system_parts) or None,
            "tools": tools or None,
            "messages": messages or None,
            "prompt": "\n\n".join(prompt_parts),
            "add_generation_prompt": add_generation_prompt,
        }

    @staticmethod
    def _bloc_slot_index(mod: "PromptCacheModule") -> int:
        """Highest renderer slot this bloc writes into (see C1)."""
        if mod.add_generation_prompt:
            return 4
        if mod.prompt:
            return 3
        if mod.messages:
            return 2
        if mod.tools:
            return 1
        return 0

    def _bloc_probe_renders(self, union: Dict[str, Any]) -> Optional[List[str]]:
        """Every admissible continuation of `union`, rendered.

        Depends on `union` ONLY — that is what makes the derived cut
        successor-independent (C2).
        """

        def _render(**over: Any) -> Optional[str]:
            args = dict(union)
            args.update(over)
            return self.prompt_cache_render_bloc_text(
                prompt=str(args.get("prompt") or ""),
                messages=args.get("messages"),
                system_prompt=args.get("system_prompt"),
                tools=args.get("tools"),
                add_generation_prompt=bool(args.get("add_generation_prompt")),
            )

        base = _render()
        if base is None:
            return None
        out: List[str] = [base]
        candidates: List[Dict[str, Any]] = []
        if not union.get("tools"):
            candidates.append({"tools": _BLOC_PROBE_TOOLS})
        if not union.get("prompt"):
            candidates.append(
                {"messages": list(union.get("messages") or []) + _BLOC_PROBE_MESSAGES}
            )
            candidates.append({"prompt": _BLOC_PROBE_PROMPT})
        if not union.get("add_generation_prompt"):
            candidates.append({"add_generation_prompt": True})
        for over in candidates:
            rendered = _render(**over)
            if rendered is None:
                return None
            out.append(rendered)
        return out

    @staticmethod
    def _common_prefix_len(a: Sequence[Any], b: Sequence[Any]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _bloc_stable_prefix(self, union: Dict[str, Any]) -> Optional[Tuple[str, List[int]]]:
        """The maximal successor-independent prefix of `union`'s render.

        Returns `(text, token_ids)` where `token_ids` is the token prefix every
        admissible continuation agrees on. Both are functions of `union` alone.
        """
        renders = self._bloc_probe_renders(union)
        if not renders:
            return None
        stable_text = renders[0]
        for other in renders[1:]:
            stable_text = stable_text[: self._common_prefix_len(stable_text, other)]
        ids = self.prompt_cache_encode_bloc_text(stable_text)
        if ids is None:
            return None
        # Character agreement is not token agreement: BPE merges can straddle
        # the seam, so the last token(s) of the stable text may be rewritten by
        # a continuation. Back off to the last token index all probes agree on.
        limit = len(ids)
        for other in renders:
            other_ids = self.prompt_cache_encode_bloc_text(other)
            if other_ids is None:
                return None
            limit = min(limit, self._common_prefix_len(ids, other_ids))
            if limit == 0:
                break
        return stable_text, ids[:limit]

    def prompt_cache_plan_bloc_chain(
        self, modules: Sequence["PromptCacheModule"]
    ) -> Optional[PromptCacheBlocPlan]:
        """Cut an ordered bloc chain into token fragments (see the invariant above).

        Returns None when this provider has no exact renderer/tokenizer, or
        when the chain violates slot order (C1) — callers then fall back to the
        legacy per-module append path.

        Two degradations, both explicit and both loud, never silent:
        - `unsound_at` — a boundary could not be made monotonic (a bloc rewrote
          bytes its predecessor already owns). The chain is truncated there.
        - `collapsed` — the plan-time seam check failed: the concatenated
          fragments are not a token prefix of the single-shot render, or a bloc
          ended up contributing zero tokens. The whole chain becomes ONE
          fragment. Blocs stop being independently reusable; the prefill stays
          whole and correct.
        """
        mods = list(modules or [])
        if not mods:
            return None
        if self.prompt_cache_render_bloc_text(system_prompt="probe") is None:
            return None

        highest = -1
        for mod in mods:
            slot = self._bloc_slot_index(mod)
            if slot < highest:
                logger.warning(
                    f"#FALLBACK prompt-cache bloc chain is out of slot order at module "
                    f"'{mod.module_id}' (slot {slot} after slot {highest}); a later bloc would "
                    f"render into an already-cached region. Falling back to per-module appends."
                )
                return None
            highest = max(highest, slot)

        fragments: List[List[int]] = []
        boundaries: List[int] = []
        stable_texts: List[str] = []
        prev_ids: List[int] = []
        for k in range(1, len(mods) + 1):
            stable = self._bloc_stable_prefix(self._bloc_union(mods[:k]))
            if stable is None:
                return None
            text, ids = stable
            if self._common_prefix_len(ids, prev_ids) < len(prev_ids):
                # Bloc k rewrote bytes bloc k-1 already owns. Composition is
                # unsound at this boundary for this template; report it rather
                # than silently caching a lie. (Not reachable for the shipped
                # renderers — kept because it is the honest failure mode for a
                # template that re-emits a header or a BOS mid-conversation.)
                reason = (
                    f"bloc '{mods[k - 1].module_id}' rewrites {len(prev_ids) - self._common_prefix_len(ids, prev_ids)} "
                    f"token(s) already owned by its predecessor"
                )
                logger.warning(f"#FALLBACK prompt-cache bloc composition unsound: {reason}")
                return PromptCacheBlocPlan(
                    fragments=fragments,
                    boundaries=boundaries,
                    stable_texts=stable_texts,
                    unsound_at=k - 1,
                    reason=reason,
                )
            fragments.append(list(ids[len(prev_ids) :]))
            boundaries.append(len(ids))
            stable_texts.append(text)
            prev_ids = list(ids)

        # ---- PLAN-TIME SEAM CHECK (C3), asserted, never assumed -------------
        #
        # `tokenize(a) + tokenize(b) == tokenize(a + b)` is NOT a property of
        # BPE: merges straddle raw-text seams (Llama-3 folds `"."` + `"\n\n"`
        # into one token, 19 ids becoming 18). The per-bloc token backoff above
        # is what keeps cuts on agreed boundaries; this is the independent check
        # that it actually worked, run against the FULL single-shot render — the
        # bytes `generate()` will really send.
        full_render = self.prompt_cache_render_bloc_text(**self._bloc_union(mods))
        full_ids = (
            self.prompt_cache_encode_bloc_text(full_render) if full_render is not None else None
        )
        chain_ids = [t for frag in fragments for t in frag]
        failure = ""
        if full_ids is None:
            failure = "the full chain render could not be tokenized"
        elif chain_ids != full_ids[: len(chain_ids)]:
            shared = self._common_prefix_len(chain_ids, full_ids)
            failure = (
                f"concatenated bloc fragments are not a token prefix of the single-shot render "
                f"(shared {shared} of {len(chain_ids)}); a tokenizer merge straddles a bloc seam"
            )
        else:
            for idx, frag in enumerate(fragments):
                if not frag:
                    failure = (
                        f"bloc '{mods[idx].module_id}' contributes 0 tokens after seam backoff; "
                        f"its cache key would name bytes it does not hold"
                    )
                    break

        if failure:
            logger.warning(
                f"#FALLBACK prompt-cache bloc seam check failed: {failure}. Collapsing "
                f"{len(mods)} blocs into one fragment — the prefill stays whole and correct, "
                f"but the blocs are no longer independently reusable."
            )
            collapsed_ids = list(full_ids) if full_ids is not None else chain_ids
            self._warn_bloc_tools_missing(mods, full_render)
            return PromptCacheBlocPlan(
                fragments=[collapsed_ids],
                boundaries=[len(collapsed_ids)],
                stable_texts=[full_render or ""],
                collapsed=True,
                reason=failure,
            )

        self._warn_bloc_tools_missing(mods, full_render)
        return PromptCacheBlocPlan(
            fragments=fragments, boundaries=boundaries, stable_texts=stable_texts
        )

    @staticmethod
    def _bloc_tool_names(tools: Optional[Sequence[Any]]) -> List[str]:
        """Names of the tools a bloc claims to carry (both dict shapes)."""
        names: List[str] = []
        for tool in tools or []:
            name = None
            if isinstance(tool, dict):
                fn = tool.get("function")
                if isinstance(fn, dict):
                    name = fn.get("name")
                if not name:
                    name = tool.get("name")
            else:
                name = getattr(tool, "name", None)
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
        return names

    def _warn_bloc_tools_missing(
        self, mods: Sequence["PromptCacheModule"], full_render: Optional[str]
    ) -> None:
        """A tools bloc whose tools are not in the rendered prompt is a lie. Say so.

        The plan can be perfectly sound and still describe a prompt the caller
        did not ask for. Measured 2026-08-07 on all three local lanes: a tool set
        whose descriptions exceeded `ToolDefinition`'s 200-char cap was converted
        to zero definitions, the renderers emitted no tool text, and the planner
        returned `boundaries=[1408, 1411]`, `collapsed=False`, `unsound_at=None`
        — a "tools bloc" holding 3 tokens of closing scaffolding and no tools.
        Every check passed because every check was about token seams, not about
        content. Nothing downstream could tell that apart from a real tools bloc.

        This is the content check: if a bloc carries tools whose names do not
        appear anywhere in the prompt this chain will actually send, the model
        cannot call them, and the caller hears about it here. The cache itself is
        not wrong (it matches what `generate()` renders) — the RENDER is missing
        the tools, which is why this warns instead of collapsing the plan.
        """
        if not isinstance(full_render, str) or not full_render:
            return
        missing: List[str] = []
        for mod in mods:
            for name in self._bloc_tool_names(getattr(mod, "tools", None)):
                if name not in full_render:
                    missing.append(f"{mod.module_id}:{name}")
        if not missing:
            return
        shown = ", ".join(missing[:8]) + (
            f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
        )
        message = (
            f"Prompt-cache bloc chain carries {len(missing)} tool(s) that do NOT appear in the "
            f"rendered prompt: {shown}. The bloc is cached faithfully, but the model will not see "
            f"these tools — they were dropped before rendering (a malformed tool entry: a dict "
            f"needs either 'name' + 'description' or an OpenAI-style 'function' entry) or this "
            f"model has no prompted tool support. An over-long description is NOT a cause: since "
            f"2026-08-07 those are adapted to the cap and reported, never dropped."
        )
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        logger.warning(message)

    def prompt_cache_key_meta(self, key: Any) -> Dict[str, Any]:
        """Return JSON-safe metadata for an in-process prompt-cache key."""
        normalized = self._normalize_prompt_cache_key(key)
        if normalized is None:
            return {}
        try:
            meta = self._prompt_cache_store.meta(normalized)
            return dict(meta or {}) if isinstance(meta, dict) else {}
        except Exception:
            return {}

    def prompt_cache_update_key_meta(
        self, key: Any, updates: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> bool:
        """Best-effort: merge metadata into an existing prompt-cache key.

        Fields may ride as keyword arguments or in the positional `updates`
        mapping — the latter exists so a meta field whose name collides with
        this signature (e.g. a field literally named "key") can still be set.
        None values are skipped either way.
        """
        normalized = self._normalize_prompt_cache_key(key)
        if normalized is None:
            return False
        merged: Dict[str, Any] = dict(updates) if isinstance(updates, dict) else {}
        merged.update(kwargs)
        store = getattr(self, "_prompt_cache_store", None)
        lock = getattr(store, "_lock", None)
        entries = getattr(store, "_entries", None)
        if lock is None or entries is None:
            return False
        try:
            with lock:
                entry = entries.get(normalized)
                if entry is None:
                    return False
                meta = dict(getattr(entry, "meta", {}) or {})
                for field_name, field_value in merged.items():
                    if field_value is not None:
                        meta[str(field_name)] = field_value
                entry.meta = meta
            return True
        except Exception:
            return False

    def prompt_cache_validate_binding(self, key: Any, binding: Dict[str, Any]) -> Dict[str, Any]:
        """Validate an optional exact-artifact binding against a live prompt-cache key.

        `prompt_cache_key` remains best-effort. This method is only used when a caller supplies an
        explicit binding returned by a durable bloc artifact load operation.
        """
        normalized = self._normalize_prompt_cache_key(key)
        if normalized is None:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "Prompt cache binding validation requires a non-empty prompt cache key.",
                operation="binding",
                provider=provider,
                model=model,
                code="prompt_cache_binding_invalid_key",
                capabilities=self.get_prompt_cache_capabilities(),
            )
        if not isinstance(binding, dict) or not binding:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "Prompt cache binding validation requires a non-empty binding object.",
                operation="binding",
                provider=provider,
                model=model,
                code="prompt_cache_binding_invalid",
                capabilities=self.get_prompt_cache_capabilities(),
            )

        meta = self.prompt_cache_key_meta(normalized)
        if not meta:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                f"Prompt cache key '{normalized}' is not loaded or has no binding metadata.",
                operation="binding",
                provider=provider,
                model=model,
                code="prompt_cache_binding_missing",
                capabilities=self.get_prompt_cache_capabilities(),
            )

        expected_fields = (
            "binding_id",
            "artifact_sha256",
            "bloc_sha256",
            "content_sha256",
            "rendered_recipe_sha256",
            "manifest_version",
            "provider",
            "model",
        )
        mismatches: Dict[str, Dict[str, str]] = {}
        for field_name in expected_fields:
            expected = binding.get(field_name)
            if expected is None:
                continue
            actual = meta.get(field_name)
            if str(actual).strip() != str(expected).strip():
                mismatches[field_name] = {
                    "expected": str(expected).strip(),
                    "actual": str(actual).strip() if actual is not None else "",
                }
        if mismatches:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                f"Prompt cache key '{normalized}' does not match the expected durable bloc binding.",
                operation="binding",
                provider=provider,
                model=model,
                code="prompt_cache_binding_mismatch",
                capabilities=self.get_prompt_cache_capabilities(),
            )

        return {"key": normalized, "meta": meta}

    def _apply_prompt_cache_binding_request(
        self, kwargs: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        binding = kwargs.pop("expected_prompt_cache_binding", None)
        second = kwargs.pop("prompt_cache_binding", None)
        if binding is None:
            binding = second
        elif second is not None and second != binding:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "expected_prompt_cache_binding and prompt_cache_binding must match when both are supplied.",
                operation="binding",
                provider=provider,
                model=model,
                code="prompt_cache_binding_conflict",
                capabilities=self.get_prompt_cache_capabilities(),
            )
        if binding is None:
            return None
        # A bare string is accepted as binding_id shorthand ONLY when a
        # prompt_cache_key rides alongside (the binding_id is then verified
        # against that key's loaded meta). Without a key it used to fall
        # through to validate_binding and fail 100% of the time with a
        # message that never named the fix — a trap for hosts that confuse
        # this param with per-session cache identity (which is
        # `prompt_cache_key`, best-effort). Vocabulary collision found live
        # 2026-07-11 (entity visit lane): refuse EARLY, naming both params
        # and their semantics. Never silently downgrade the strict param to
        # the best-effort one — that would break the verification guarantee
        # without a sound.
        bare_string_binding = isinstance(binding, str)
        if bare_string_binding:
            binding = {"binding_id": binding.strip()}
        if not isinstance(binding, dict):
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "prompt_cache_binding must be an object.",
                operation="binding",
                provider=provider,
                model=model,
                code="prompt_cache_binding_invalid",
                capabilities=self.get_prompt_cache_capabilities(),
            )
        binding_key = binding.get("key")
        current_key = kwargs.get("prompt_cache_key")
        if bare_string_binding and not (isinstance(current_key, str) and current_key.strip()):
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "prompt_cache_binding was given a bare string with no prompt_cache_key. "
                "prompt_cache_binding is the STRICT durable-bloc artifact verification "
                "(pass the binding object returned by a bloc load, optionally with "
                "prompt_cache_key); for best-effort per-session cache identity use "
                "prompt_cache_key instead.",
                operation="binding",
                provider=provider,
                model=model,
                code="prompt_cache_binding_bare_string",
                capabilities=self.get_prompt_cache_capabilities(),
            )
        if isinstance(binding_key, str) and binding_key.strip():
            binding_key_s = binding_key.strip()
            if (
                isinstance(current_key, str)
                and current_key.strip()
                and current_key.strip() != binding_key_s
            ):
                provider, model = self._prompt_cache_error_context()
                raise PromptCacheOperationError(
                    "prompt_cache_key and prompt_cache_binding.key must match.",
                    operation="binding",
                    provider=provider,
                    model=model,
                    code="prompt_cache_binding_key_mismatch",
                    capabilities=self.get_prompt_cache_capabilities(),
                )
            kwargs["prompt_cache_key"] = binding_key_s
            current_key = binding_key_s
        self.prompt_cache_validate_binding(current_key, binding)
        return dict(binding)

    def _prompt_cache_error_context(self) -> Tuple[Optional[str], Optional[str]]:
        provider = str(getattr(self, "provider", "") or "").strip() or self.__class__.__name__
        model = str(getattr(self, "model", "") or "").strip() or None
        return provider, model

    def _require_prompt_cache_operation(self, operation: str) -> PromptCacheCapabilities:
        caps = self.get_prompt_cache_capabilities()
        if not caps.supports_operation(operation):
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheUnsupportedError(
                operation=operation,
                provider=provider,
                model=model,
                capabilities=caps,
            )
        return caps

    # Provider-specific prompt cache backend hooks (optional)
    #
    # Providers that implement in-process KV caching (MLX, llama.cpp, etc.) can override these to enable
    # `prompt_cache_update`, `prompt_cache_fork`, and `prompt_cache_prepare_modules`.
    def _prompt_cache_backend_create(self) -> Optional[Any]:
        return None

    def _prompt_cache_store_after_set(self, key: str, cache_value: Any) -> None:
        """Hook: `key` was just stored. Providers bounding the store by bytes enforce it here.
        Default: nothing."""
        _ = (key, cache_value)

    def _prompt_cache_store_evicted(self, key: str, cache_value: Any) -> None:
        """Hook: `key` left the prompt-cache store WITHOUT an explicit clear
        (LRU capacity eviction or TTL expiry).

        Providers override this to release per-key side state that would
        otherwise outlive the entry — MLX drops the key's `_hybrid_snapshots`
        deepcopy; the HF transformers lane returns freed device pool memory.
        Default: nothing to release. Never raises (the store swallows errors,
        but keep overrides cheap: this can fire on a hot store.set)."""
        _ = (key, cache_value)

    def _prompt_cache_backend_clone(self, cache_value: Any) -> Optional[Any]:
        _ = cache_value
        return None

    def _prompt_cache_backend_append(
        self,
        cache_value: Any,
        *,
        prompt: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
        **kwargs,
    ) -> bool:
        _ = (cache_value, prompt, messages, system_prompt, tools, add_generation_prompt, kwargs)
        return False

    def _prompt_cache_backend_token_count(self, cache_value: Any) -> Optional[int]:
        _ = cache_value
        return None

    def _prompt_cache_value_bytes(self, cache_value: Any) -> Optional[int]:
        """Hook: best-effort byte size of one stored prompt-cache value.

        Providers with introspectable KV state (MLX arrays, HF transformers
        tensors) override this so `get_prompt_cache_stats()` can report per-key
        `bytes`. None means unknown — never guess."""
        _ = cache_value
        return None

    def _normalize_prompt_cache_key(self, key: Any) -> Optional[str]:
        if not isinstance(key, str):
            return None
        key = key.strip()
        return key if key else None

    def _apply_default_prompt_cache_key(self, kwargs: Dict[str, Any]) -> None:
        # Explicit caller override wins (even if None / empty to disable).
        if "prompt_cache_key" in kwargs:
            kwargs["prompt_cache_key"] = self._normalize_prompt_cache_key(
                kwargs.get("prompt_cache_key")
            )
            return

        if self._default_prompt_cache_key and self.supports_prompt_cache():
            kwargs["prompt_cache_key"] = self._default_prompt_cache_key

    def get_prompt_cache_stats(self) -> Dict[str, Any]:
        """Return basic prompt cache stats (in-process store only)."""
        caps = self._require_prompt_cache_operation("stats")
        stats = self._prompt_cache_store.stats()
        stats["default_key"] = self._default_prompt_cache_key
        stats["capabilities"] = caps.to_dict()
        try:
            keys = self._prompt_cache_store.keys()
            if isinstance(keys, list):
                stats["keys"] = list(keys)
                meta_by_key: Dict[str, Any] = {}
                for k in keys:
                    meta = self._prompt_cache_store.meta(k)
                    # Every key gets a row (a cache without caller meta still
                    # has a creation time — consumers list caches by age).
                    row = dict(meta) if isinstance(meta, dict) else {}
                    # Private bookkeeping stays off the stats surface: the
                    # fed-token-id record decodes back to the FULL prompt
                    # text (system prompts included) with the model's own
                    # tokenizer, and HTTP servers return these stats
                    # verbatim. Expose the count, never the ids.
                    fed_ids = row.pop("fed_token_ids", None)
                    if isinstance(fed_ids, list):
                        row["fed_token_count"] = len(fed_ids)
                    created = self._prompt_cache_store.created_at_s(k)
                    if created is not None:
                        row["created_at_s"] = created
                    # Best-effort per-key byte size (provider hook; peek avoids
                    # LRU recency churn from a pure visibility call).
                    try:
                        value_bytes = self._prompt_cache_value_bytes(
                            self._prompt_cache_store.peek(k)
                        )
                        if isinstance(value_bytes, int) and "bytes" not in row:
                            row["bytes"] = value_bytes
                    except Exception:
                        pass
                    if row:
                        meta_by_key[str(k)] = row
                if meta_by_key:
                    stats["meta_by_key"] = meta_by_key
        except Exception:
            pass
        return stats

    def prompt_cache_token_count(self, key: Optional[str] = None) -> Optional[int]:
        """Best-effort: return the current token count for an in-process cache key.

        Notes:
        - For local control-plane providers (MLX / GGUF / HF transformers KV reuse), the cache value
          stored in-process is mutated over time; this method queries the backend directly.
        - For server-managed caches (`mode="keyed"`), this typically returns None because there is
          no local KV/prefix state to introspect.
        """
        if not self.supports_prompt_cache():
            return None

        normalized = (
            self._default_prompt_cache_key if key is None else self._normalize_prompt_cache_key(key)
        )
        if normalized is None:
            return None

        cache_value = None
        try:
            cache_value = self._prompt_cache_store.get(normalized)
        except Exception:
            cache_value = None

        if cache_value is not None:
            try:
                tok = self._prompt_cache_backend_token_count(cache_value)
            except Exception:
                tok = None
            if isinstance(tok, int) and tok >= 0:
                return tok

        try:
            meta = self._prompt_cache_store.meta(normalized) or {}
            tok = meta.get("token_count")
            tok_i = int(tok)
            return tok_i if tok_i >= 0 else None
        except Exception:
            return None

    def prompt_cache_set(self, key: str, *, make_default: bool = True, **kwargs) -> bool:
        """Set the default prompt cache key for this provider instance.

        Provider-specific cache allocation/warming is implemented by subclasses when applicable.
        """
        caps = self._require_prompt_cache_operation("set")
        normalized = self._normalize_prompt_cache_key(key)
        if normalized is None:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "Prompt cache key must be a non-empty string.",
                operation="set",
                provider=provider,
                model=model,
                code="prompt_cache_invalid_key",
                capabilities=caps,
            )
        _ = kwargs
        # Best-effort: allocate backend cache if the provider supports it.
        if self._prompt_cache_store.get(normalized) is None:
            created = self._prompt_cache_backend_create()
            if created is not None:
                try:
                    self._prompt_cache_store.set(normalized, created, meta={"backend": "provider"})
                except Exception:
                    pass
        if make_default:
            self._default_prompt_cache_key = normalized
        return True

    def prompt_cache_update(
        self,
        key: str,
        *,
        prompt: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
        ttl_s: Optional[float] = None,
        **kwargs,
    ) -> bool:
        """Append new prompt context into an existing cache key (best-effort).

        Semantics:
        - Local runtimes can implement true KV prefill updates (append-only).
        - Remote providers typically cannot be “pre-filled” explicitly; they may ignore this.
        - `thinking` is applied through the same unified reasoning-control path as `generate()`
          before the cache fragment is appended.

        Arguments are intentionally similar to `generate()` so higher-level code can reuse its own
        prompt/module construction logic.
        """
        caps = self._require_prompt_cache_operation("update")
        normalized = self._normalize_prompt_cache_key(key)
        if normalized is None:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "Prompt cache key must be a non-empty string.",
                operation="update",
                provider=provider,
                model=model,
                code="prompt_cache_invalid_key",
                capabilities=caps,
            )

        # Ensure the cache exists if the provider can allocate a backend cache object.
        cache_value = self._prompt_cache_store.get(normalized)
        if cache_value is None:
            self.prompt_cache_set(normalized, make_default=False)
            cache_value = self._prompt_cache_store.get(normalized)
            if cache_value is None:
                provider, model = self._prompt_cache_error_context()
                raise PromptCacheOperationError(
                    f"Provider did not create prompt cache state for key '{normalized}'.",
                    operation="update",
                    provider=provider,
                    model=model,
                    code="prompt_cache_missing_backend_state",
                    capabilities=caps,
                )

        thinking = kwargs.pop("thinking", None)
        carried_thinking_meta = kwargs.pop("_acore_thinking_meta", None)
        if carried_thinking_meta is not None and not isinstance(carried_thinking_meta, dict):
            carried_thinking_meta = None

        prompt_text = str(prompt or "")
        messages, system_prompt = self._normalize_developer_messages(messages, system_prompt)
        prompt_text, messages, system_prompt, kwargs, thinking_meta = self._apply_thinking_request(
            thinking=thinking,
            prompt=prompt_text,
            messages=messages,
            system_prompt=system_prompt,
            kwargs=kwargs,
        )
        if thinking_meta is None and carried_thinking_meta is not None:
            thinking_meta = carried_thinking_meta
        _ = thinking_meta

        ok = self._prompt_cache_backend_append(
            cache_value,
            prompt=prompt_text,
            messages=messages,
            system_prompt=system_prompt,
            tools=tools,
            add_generation_prompt=bool(add_generation_prompt),
            **kwargs,
        )
        if not ok:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                f"Provider failed to append prompt context into cache key '{normalized}'.",
                operation="update",
                provider=provider,
                model=model,
                code="prompt_cache_append_failed",
                capabilities=caps,
            )

        # Update TTL/metadata best-effort.
        try:
            meta = self._prompt_cache_store.meta(normalized) or {}
            meta = dict(meta)
            tok = self._prompt_cache_backend_token_count(cache_value)
            if isinstance(tok, int) and tok >= 0:
                meta["token_count"] = tok
            if ttl_s is not None or meta:
                # When the caller gave no TTL, preserve the entry's existing
                # override — re-setting with ttl_s=None silently reverted a
                # per-key TTL to the store default (adversarial find 2026-07-13;
                # MLX's _fresh_full_feed already preserved it, the base lane
                # must match).
                effective_ttl = ttl_s
                if effective_ttl is None:
                    try:
                        effective_ttl = self._prompt_cache_store.ttl_s(normalized)
                    except Exception:
                        effective_ttl = None
                self._prompt_cache_store.set(
                    normalized, cache_value, ttl_s=effective_ttl, meta=meta
                )
        except Exception:
            pass
        return True

    def prompt_cache_fork(
        self,
        from_key: str,
        to_key: str,
        *,
        make_default: bool = False,
        ttl_s: Optional[float] = None,
        **kwargs,
    ) -> bool:
        """Create a new cache key by cloning another cache (best-effort).

        This is the primitive needed for hierarchical/module caches:
        - build stable shared prefixes (persona, memory blueprints, tool schemas)
        - fork them into per-session caches that can be appended/mutated safely.
        """
        caps = self._require_prompt_cache_operation("fork")
        _ = kwargs
        src = self._normalize_prompt_cache_key(from_key)
        dst = self._normalize_prompt_cache_key(to_key)
        if src is None or dst is None:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "Source and destination prompt cache keys must be non-empty strings.",
                operation="fork",
                provider=provider,
                model=model,
                code="prompt_cache_invalid_key",
                capabilities=caps,
            )

        src_value = self._prompt_cache_store.get(src)
        if src_value is None:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                f"Source prompt cache key '{src}' does not exist.",
                operation="fork",
                provider=provider,
                model=model,
                code="prompt_cache_missing_source_key",
                capabilities=caps,
            )

        cloned = self._prompt_cache_backend_clone(src_value)
        if cloned is None:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                f"Provider failed to clone prompt cache key '{src}'.",
                operation="fork",
                provider=provider,
                model=model,
                code="prompt_cache_clone_failed",
                capabilities=caps,
            )

        try:
            meta = self._prompt_cache_store.meta(src) or {}
            meta = dict(meta)
            meta.setdefault("forked_from", src)
            tok = self._prompt_cache_backend_token_count(cloned)
            if isinstance(tok, int) and tok >= 0:
                meta["token_count"] = tok
            self._prompt_cache_store.set(dst, cloned, ttl_s=ttl_s, meta=meta)
        except Exception:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                f"Provider failed to persist forked prompt cache key '{dst}'.",
                operation="fork",
                provider=provider,
                model=model,
                code="prompt_cache_store_failed",
                capabilities=caps,
            )

        if make_default:
            self._default_prompt_cache_key = dst
        return True

    def _prompt_cache_thinking_system_text(
        self, system_prompt: Optional[str], thinking: Optional[Union[bool, str]]
    ) -> Optional[str]:
        """The system text `generate(thinking=...)` will actually render.

        DERIVED from `_apply_thinking_request`, never mirrored: that is the one
        place thinking controls are decided (level mapping such as
        minimal→low, the Harmony `Reasoning:` line, each lane's
        `_acore_*_reasoning_effort` claim), so probing it cannot drift out of
        sync with `generate()`. The probe carries a `prompt_cache_key` because
        lanes that render by hand only in cache mode gate their claim on it.

        Every local HAND renderer that serializes `effort_system_lines` writes the
        sentence as `f"{line}\\n\\n{system}"` at the head of the FIRST system
        block, so folding it into the text here yields the bytes those renderers
        produce from `reasoning_effort=` — pinned per lane in
        tests/providers/test_prompt_cache_thinking_prefix.py for MLX
        `_build_prompt_fragment`, HF `_transformers_build_prompt_fragment` and GGUF
        `_gguf_render_chatml_prompt`. NOT covered: a GGUF rendering through its
        EMBEDDED Jinja template writes the model's own sentence from the kwarg, so
        parity there rests on the asset sentence matching that template exactly.
        A mismatch is a prefix miss — correct, uncached, never served as wrong KV
        (every lane gates reuse on a token-level prefix check). Only the MLX lane
        REPORTS such a miss today (`_warn_seed_diverged`); on the HuggingFace lanes
        it is silent.
        """
        base = system_prompt.strip() if isinstance(system_prompt, str) else ""
        with warnings.catch_warnings():
            # generate() issues these same warnings on the real call.
            warnings.simplefilter("ignore")
            _p, _m, sys_out, kw_out, _meta = self._apply_thinking_request(
                thinking=thinking,
                prompt="",
                messages=None,
                system_prompt=base or None,
                kwargs={"prompt_cache_key": "__acore_bloc_plan_probe__"},
                request_shape={"has_response_model": False, "has_media": False, "messages": None},
            )
        text = sys_out.strip() if isinstance(sys_out, str) else ""
        level = next(
            (
                v
                for k, v in (kw_out or {}).items()
                if isinstance(k, str)
                and k.startswith("_acore_")
                and k.endswith("_reasoning_effort")
                and isinstance(v, str)
                and v
            ),
            None,
        )
        if level:
            line = (self._thinking_control_surfaces().effort_system_lines or {}).get(level)
            if isinstance(line, str) and line.strip():
                text = f"{line.strip()}\n\n{text}" if text else line.strip()
        return text or None

    def _prompt_cache_default_thinking(self) -> Any:
        """The `thinking` value `generate()` assumes when its caller names none.

        `generate_with_telemetry` does not stop at `thinking=None`: it resolves the
        text route and adopts the reasoning effort configured on it
        (`if thinking is None and route.reasoning is not None`). A planner that
        treated None as "no control" therefore rebuilt the very bug it exists to
        prevent for every caller that leaves the level to configuration — measured
        by the adversarial pass, 2026-09-17: a client built without capability
        defaults on a machine configured `reasoning: minimal` prepared under None,
        generated under `low`, and got `rebuilt` cached=0 (shared 3 of 4760).
        Same two calls `generate()` makes, for a plain text request. The probe text
        must be NON-EMPTY: the route resolver only resolves the text route for a
        request that carries text, so an empty probe reads every configuration as
        "no reasoning default" (measured: scoped `reasoning: xhigh` → None).
        """
        request = self._build_generate_request(
            prompt="prompt-cache bloc plan", request=None, text=None, messages=None, media=None
        )
        route = self._resolve_generate_route(
            request=request,
            output={"modality": "text", "task": "text_generation"},
            thinking=None,
            kwargs={},
        )
        return route.reasoning

    def _prompt_cache_modules_with_thinking(
        self,
        modules: List[PromptCacheModule],
        thinking: Optional[Union[bool, str]],
    ) -> Tuple[List[PromptCacheModule], bool]:
        """Rewrite a bloc chain's system region the way `generate(thinking=...)` will.

        MEASURED 2026-09-17 (gateway session sess_de9ba93b…, Qwen3.8-27B-4bit, MLX):
        the runtime prepared a (system, tools) chain of 5354 tokens and forked it
        into the session key, then called `generate(thinking="minimal")`. Qwen3.8
        declares `effort_system_lines`, so the renderer opened the system block with
        "Reasoning effort is set to low. …" while the chain opened it with the
        persona: the two agreed on exactly 3 tokens (`<|im_start|>system\\n`). The
        whole prefix cache was unreachable, turn 1 AND turn 2 paid a full ~5.5k
        prefill (`rebuilt` cached=0, then `hit_restore` cached=3), and nothing
        warned. Tokenizer-only repro: effort None/medium → LCP 5354/5354,
        effort low → LCP 3/5354.

        The control lands in the FIRST system-bearing module (that is where every
        renderer puts it); a chain with no system text gets a leading synthetic
        module, which is the same single system block the renderers open when
        tools are the only system content.
        """
        if not modules:
            return modules, False
        first_idx = next((i for i, m in enumerate(modules) if m.system_prompt), None)
        current = modules[first_idx].system_prompt if first_idx is not None else None
        try:
            if thinking is None:
                thinking = self._prompt_cache_default_thinking()
            if thinking is None:
                return modules, False
            rewritten = self._prompt_cache_thinking_system_text(current, thinking)
        except ValueError:
            # An INVALID thinking value is the caller's error and `generate()` raises
            # on it too. Planning "without thinking" and answering success would hand
            # back keys for a chain the caller never asked for.
            raise
        except Exception as e:
            logger.warning(
                f"#FALLBACK prompt-cache bloc chain could not resolve thinking={thinking!r} "
                f"({e}); planned WITHOUT the thinking control. If generate() renders one into "
                f"the system block the prepared prefix will not match the prompt."
            )
            return modules, False
        if (rewritten or None) == (current or None):
            return modules, False
        out = list(modules)
        if first_idx is not None:
            out[first_idx] = dataclasses_replace(out[first_idx], system_prompt=rewritten)
        else:
            out.insert(0, PromptCacheModule(module_id="thinking", system_prompt=rewritten))
        return [m.normalized() for m in out], True

    def prompt_cache_prepare_modules(
        self,
        *,
        namespace: str,
        modules: List[Union[PromptCacheModule, Dict[str, Any]]],
        make_default: bool = False,
        ttl_s: Optional[float] = None,
        version: int = 1,
        thinking: Optional[Union[bool, str]] = None,
    ) -> Dict[str, Any]:
        """Ensure hierarchical prefix caches exist for an ordered module list (best-effort).

        This builds immutable prefix caches (by derived keys) so callers can:
        - reuse stable sub-prefixes (persona, memory blueprints, etc.)
        - fork the final prefix into a per-session cache for incremental chat

        `thinking` MUST be the same value the caller is about to pass to
        `generate(thinking=...)` — including None, which both sides resolve to the
        reasoning effort configured on the text route. Thinking controls can
        rewrite the HEAD of the system block (see
        `_prompt_cache_modules_with_thinking`), so a chain planned under a
        different request is a prefix of nothing `generate()` sends.

        Returns a JSON-serializable dict containing per-module derived keys.
        """
        caps = self._require_prompt_cache_operation("prepare_modules")
        ns = str(namespace or "").strip()
        if not ns:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "Prompt cache module preparation requires a non-empty namespace.",
                operation="prepare_modules",
                provider=provider,
                model=model,
                code="prompt_cache_invalid_namespace",
                capabilities=caps,
            )

        normalized_modules: List[PromptCacheModule] = []
        fingerprints: List[str] = []
        for idx, m in enumerate(modules or []):
            try:
                if isinstance(m, PromptCacheModule):
                    mod = m.normalized()
                elif isinstance(m, dict):
                    mod = PromptCacheModule(**m).normalized()
                else:
                    raise TypeError(f"Expected PromptCacheModule or dict, got {type(m).__name__}")

                if not mod.module_id:
                    raise ValueError("module_id must be a non-empty string")

                fp = mod.fingerprint(version=version)
                normalized_modules.append(mod)
                fingerprints.append(fp)
            except Exception as e:
                provider, model = self._prompt_cache_error_context()
                raise PromptCacheOperationError(
                    f"Invalid prompt cache module at index {idx}: {e}",
                    operation="prepare_modules",
                    provider=provider,
                    model=model,
                    code="prompt_cache_invalid_module",
                    capabilities=caps,
                ) from e

        if not normalized_modules:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "Prompt cache module preparation requires at least one valid module.",
                operation="prepare_modules",
                provider=provider,
                model=model,
                code="prompt_cache_no_modules",
                capabilities=caps,
            )

        # Fold the thinking control into the chain BEFORE keys are derived: the
        # rewritten system text changes the bytes every later bloc sits on, so it
        # must change every derived key too (these keys are shared across sessions —
        # one key for two effort levels would serve KV built for the other level).
        try:
            normalized_modules, thinking_applied = self._prompt_cache_modules_with_thinking(
                normalized_modules, thinking
            )
        except ValueError as e:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                f"Invalid `thinking` for prompt cache module preparation: {e}",
                operation="prepare_modules",
                provider=provider,
                model=model,
                code="prompt_cache_invalid_thinking",
                capabilities=caps,
            ) from e
        if thinking_applied:
            fingerprints = [mod.fingerprint(version=version) for mod in normalized_modules]

        # Derive deterministic prefix keys per module boundary.
        prefix_hash = hashlib.sha256(
            f"acore-prompt-cache:{int(version)}".encode("utf-8")
        ).hexdigest()
        derived: List[Dict[str, Any]] = []
        keys: List[str] = []
        for mod, fp in zip(normalized_modules, fingerprints):
            prefix_hash = hashlib.sha256((prefix_hash + fp).encode("utf-8")).hexdigest()
            key = f"{ns}:{prefix_hash[:32]}"
            keys.append(key)
            derived.append({"module_id": mod.module_id, "cache_key": key, "module_hash": fp})

        # Find the longest existing prefix cache. The chain's FINAL key is
        # checked first and on its own: a collapsed chain (seam check failed)
        # writes only that key, so a forward scan would find nothing and
        # re-prefill the whole prefix on every call.
        if self._prompt_cache_store.get(keys[-1]) is not None:
            if make_default:
                self._default_prompt_cache_key = keys[-1]
            warm_meta = self._prompt_cache_store.meta(keys[-1]) or {}
            result: Dict[str, Any] = {
                "supported": True,
                "capabilities": caps.to_dict(),
                "namespace": ns,
                "version": int(version),
                # Only report per-module keys that actually exist. A chain built
                # collapsed (seam check failed) wrote ONLY the final key, and
                # handing back the full list would name intermediate keys a
                # caller could fork from and get nothing.
                "modules": (
                    [
                        {
                            "module_id": str(
                                warm_meta.get("module_id") or derived[-1]["module_id"]
                            ),
                            "cache_key": keys[-1],
                            "module_hash": derived[-1].get("module_hash"),
                        }
                    ]
                    if warm_meta.get("bloc_collapsed")
                    else [
                        d
                        for d in derived
                        if self._prompt_cache_store.get(d["cache_key"]) is not None
                    ]
                    or derived
                ),
                "final_cache_key": keys[-1],
            }
            if warm_meta.get("bloc_collapsed"):
                result["bloc_plan"] = {"composable": False, "collapsed": True}
            return result

        start_idx = -1
        for i, key in enumerate(keys):
            if self._prompt_cache_store.get(key) is None:
                break
            start_idx = i

        # Plan the bloc cuts (see the composability invariant above). Planning
        # is render+tokenize work only, and it never runs when the chain is
        # already warm — the hot path returned above.
        plan: Optional[PromptCacheBlocPlan] = None
        try:
            plan = self.prompt_cache_plan_bloc_chain(normalized_modules)
        except Exception as e:
            logger.warning(
                f"#FALLBACK prompt-cache bloc planning failed ({e}); per-module appends."
            )
            plan = None
        if plan is not None and plan.unsound_at is not None and plan.unsound_at <= start_idx + 1:
            # The first module we actually have to build is the one that
            # cannot compose: no plan is better than a wrong plan.
            plan = None

        if plan is not None and plan.collapsed:
            # Seam check failed. Build the whole chain as ONE fragment into the
            # chain's final key and write nothing else — an intermediate key
            # would name a boundary the tokenizer refused to give us.
            return self._prompt_cache_prepare_collapsed_chain(
                caps=caps,
                ns=ns,
                version=version,
                keys=keys,
                derived=derived,
                plan=plan,
                make_default=make_default,
                ttl_s=ttl_s,
            )

        # Start from existing prefix (clone to avoid mutating the stored snapshot).
        current_cache: Optional[Any] = None
        if start_idx >= 0:
            existing = self._prompt_cache_store.get(keys[start_idx])
            if existing is not None:
                current_cache = self._prompt_cache_backend_clone(existing) or None
            if current_cache is None:
                # Clone of the found prefix FAILED: falling through to an
                # empty cache while the append loop still skips modules
                # 0..start_idx would build a cache whose key/meta claim the
                # full chain but whose content is missing the prefix — wrong
                # generations keyed as complete (adversarial find 2026-07-13).
                # Rebuild the whole chain from module 0 instead.
                logger.warning(
                    f"#FALLBACK: prompt-cache prefix clone failed for module chain at "
                    f"'{keys[start_idx]}'; rebuilding all {len(keys)} modules from empty."
                )
                start_idx = -1

        # If we have no starting cache, start from empty backend cache.
        if current_cache is None:
            current_cache = self._prompt_cache_backend_create()
            if current_cache is None:
                provider, model = self._prompt_cache_error_context()
                raise PromptCacheOperationError(
                    "Provider does not implement an in-process prompt-cache backend.",
                    operation="prepare_modules",
                    provider=provider,
                    model=model,
                    code="prompt_cache_backend_unavailable",
                    capabilities=caps,
                )

        # Build missing caches. `prior_meta` threads provider bookkeeping
        # (e.g. MLX fed-token-id records) through the module chain so the
        # FINAL prefix cache — the one sessions fork from — has a known
        # composition and downstream delta feeds can engage.
        prior_meta: Optional[Dict[str, Any]] = None
        if start_idx >= 0:
            prior_meta = self._prompt_cache_store.meta(keys[start_idx])
        last_j = len(keys) - 1
        if plan is not None and plan.unsound_at is not None:
            # Build up to the last sound boundary; the caller's `final_cache_key`
            # still names the full chain, so stop the whole chain there instead
            # of caching a key whose bytes do not match its name.
            last_j = plan.unsound_at - 1
        for j in range(start_idx + 1, last_j + 1):
            mod = normalized_modules[j]
            # `bloc_token_ids` is the planned cut for this bloc: the exact token
            # ids that make the cache after module j a true token prefix of the
            # prompt `generate()` builds for modules 0..j. Providers that honour
            # it MUST feed those ids verbatim (no re-rendering, no re-encoding).
            append_kwargs: Dict[str, Any] = {}
            if plan is not None and j < len(plan.fragments):
                append_kwargs["bloc_token_ids"] = plan.fragments[j]
                # The CUMULATIVE stable text for this boundary. A lane that keeps
                # a text/token pair (HF GGUF) needs the text that matches the ids
                # it just fed; re-deriving it from the module alone is exactly the
                # standalone re-render the plan exists to avoid. Providers that
                # do not keep prompt text ignore it.
                if j < len(plan.stable_texts):
                    append_kwargs["bloc_stable_text"] = plan.stable_texts[j]
            ok = self._prompt_cache_backend_append(
                current_cache,
                prompt=str(mod.prompt or ""),
                messages=mod.messages,
                system_prompt=mod.system_prompt,
                tools=mod.tools,
                add_generation_prompt=bool(mod.add_generation_prompt),
                **append_kwargs,
            )
            if not ok:
                provider, model = self._prompt_cache_error_context()
                raise PromptCacheOperationError(
                    f"Provider failed to append prompt cache module '{mod.module_id}'.",
                    operation="prepare_modules",
                    provider=provider,
                    model=model,
                    code="prompt_cache_append_failed",
                    capabilities=caps,
                )

            snapshot = self._prompt_cache_backend_clone(current_cache) or None
            if snapshot is None:
                provider, model = self._prompt_cache_error_context()
                raise PromptCacheOperationError(
                    "Provider does not support prompt-cache cloning for module preparation.",
                    operation="prepare_modules",
                    provider=provider,
                    model=model,
                    code="prompt_cache_clone_failed",
                    capabilities=caps,
                )

            meta = {
                "namespace": ns,
                "module_id": mod.module_id,
                "module_hash": fingerprints[j],
                "index": j,
                "backend": "provider",
            }
            tok = self._prompt_cache_backend_token_count(snapshot)
            if isinstance(tok, int) and tok >= 0:
                meta["token_count"] = tok
            if plan is not None and j < len(plan.boundaries):
                # The planned boundary this key claims to sit on. A later
                # reader can check `token_count == bloc_boundary_tokens` to know
                # the cache really landed where the plan said it would.
                meta["bloc_boundary_tokens"] = int(plan.boundaries[j])

            try:
                extras = self._prompt_cache_append_record_meta(prior_meta)
            except Exception:
                extras = None
            if isinstance(extras, dict) and extras:
                meta.update(extras)

            self._prompt_cache_store.set(keys[j], snapshot, ttl_s=ttl_s, meta=meta)
            prior_meta = meta

        final_key = keys[last_j]
        if make_default:
            self._default_prompt_cache_key = final_key

        result: Dict[str, Any] = {
            "supported": True,
            "capabilities": caps.to_dict(),
            "namespace": ns,
            "version": int(version),
            "modules": derived[: last_j + 1],
            "final_cache_key": final_key,
        }
        if plan is not None:
            result["bloc_plan"] = {
                "boundaries": [int(b) for b in plan.boundaries],
                "fragment_tokens": [len(f) for f in plan.fragments],
                "composable": plan.unsound_at is None,
            }
            if plan.unsound_at is not None:
                result["bloc_plan"]["unsound_at"] = int(plan.unsound_at)
                result["bloc_plan"]["reason"] = plan.reason
        return result

    def _prompt_cache_prepare_collapsed_chain(
        self,
        *,
        caps: "PromptCacheCapabilities",
        ns: str,
        version: int,
        keys: List[str],
        derived: List[Dict[str, Any]],
        plan: PromptCacheBlocPlan,
        make_default: bool,
        ttl_s: Optional[float],
    ) -> Dict[str, Any]:
        """Build a seam-check-failed chain as ONE bloc under the final key.

        The blocs are no longer independently reusable — that is the cost, and
        it is reported in the result so a caller can see the degradation rather
        than infer it from a performance number.
        """
        cache = self._prompt_cache_backend_create()
        if cache is None:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "Provider does not implement an in-process prompt-cache backend.",
                operation="prepare_modules",
                provider=provider,
                model=model,
                code="prompt_cache_backend_unavailable",
                capabilities=caps,
            )
        # `bloc_stable_text` is NOT optional here, despite the collapsed chain being
        # a single fragment. The GGUF backend honours a planned cut only when the
        # text verifies against the ids; with no text it cannot verify, warns, and
        # falls through to a rebuild branch that — with every content argument None —
        # renders an EMPTY conversation. Measured: 2 planned tokens, 0 prefilled,
        # `state.prompt_tokens == 0`, and `ok` still True. `prepare_modules` then
        # stored that empty cache under the chain's final key and every later call
        # found it "warm" and permanently empty. The normal (non-collapsed) loop at
        # ~6606 always passed both; only this path did not.
        # `stable_texts[0]` is the full render the collapsed ids were tokenized from,
        # so it verifies exactly.
        ok = self._prompt_cache_backend_append(
            cache,
            bloc_token_ids=plan.fragments[0],
            bloc_stable_text=(plan.stable_texts[0] if plan.stable_texts else None),
        )
        snapshot = self._prompt_cache_backend_clone(cache) if ok else None
        if not ok or snapshot is None:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                "Provider failed to build the collapsed prompt cache module chain.",
                operation="prepare_modules",
                provider=provider,
                model=model,
                code="prompt_cache_append_failed",
                capabilities=caps,
            )

        meta: Dict[str, Any] = {
            "namespace": ns,
            "module_id": "+".join(str(d.get("module_id") or "") for d in derived),
            "module_hash": derived[-1].get("module_hash"),
            "index": len(keys) - 1,
            "backend": "provider",
            "bloc_collapsed": True,
            "bloc_boundary_tokens": int(plan.boundaries[0]),
        }
        tok = self._prompt_cache_backend_token_count(snapshot)
        if isinstance(tok, int) and tok >= 0:
            meta["token_count"] = tok
        try:
            extras = self._prompt_cache_append_record_meta(None)
        except Exception:
            extras = None
        if isinstance(extras, dict) and extras:
            meta.update(extras)
        self._prompt_cache_store.set(keys[-1], snapshot, ttl_s=ttl_s, meta=meta)

        if make_default:
            self._default_prompt_cache_key = keys[-1]
        return {
            "supported": True,
            "capabilities": caps.to_dict(),
            "namespace": ns,
            "version": int(version),
            # ONE entry, naming the only key that exists. Reporting the full
            # per-module list here would hand callers `cache_key`s for
            # intermediate boundaries that were never written — a caller forking
            # from `modules[0]["cache_key"]` would fork from nothing and get a
            # cold key that looks prepared.
            "modules": [
                {
                    "module_id": meta["module_id"],
                    "cache_key": keys[-1],
                    "module_hash": derived[-1].get("module_hash"),
                }
            ],
            "final_cache_key": keys[-1],
            "bloc_plan": {
                "boundaries": [int(plan.boundaries[0])],
                "fragment_tokens": [len(plan.fragments[0])],
                "composable": False,
                "collapsed": True,
                "reason": plan.reason,
            },
        }

    def _prompt_cache_append_record_meta(
        self, prior_meta: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Provider hook: extra meta describing the cache content after a
        backend append (called by `prompt_cache_prepare_modules` per module).

        Providers that track exact fed content (e.g. MLX fed-token-id records)
        override this to keep module-chain caches "known composition" so
        sessions forked from them can take delta-feed paths. `prior_meta` is
        the previous module's stored meta (None for a chain starting empty).
        Default: no extra meta.
        """
        _ = prior_meta
        return None

    def prompt_cache_clear(self, key: Optional[str] = None) -> bool:
        """Clear prompt caches for this provider instance (best-effort)."""
        caps = self._require_prompt_cache_operation("clear")
        normalized = self._normalize_prompt_cache_key(key) if key is not None else None

        if normalized is None:
            self._default_prompt_cache_key = None
            self._prompt_cache_store.clear()
            return True

        cleared = self._prompt_cache_store.delete(normalized)
        if self._default_prompt_cache_key == normalized:
            self._default_prompt_cache_key = None
        if not cleared:
            provider, model = self._prompt_cache_error_context()
            raise PromptCacheOperationError(
                f"Prompt cache key '{normalized}' does not exist.",
                operation="clear",
                provider=provider,
                model=model,
                code="prompt_cache_missing_key",
                capabilities=caps,
            )
        return True

    def prompt_cache_save(self, key: str, filename: str, **kwargs) -> Dict[str, Any]:
        """Save an in-process prompt cache to disk (provider-specific; best-effort).

        Providers that expose serializable KV/prefix caches (for example MLX and some llama.cpp
        backends) override this method.
        """
        _ = (kwargs, filename)
        provider, model = self._prompt_cache_error_context()
        raise PromptCacheUnsupportedError(
            operation="save",
            provider=provider,
            model=model,
            capabilities=self.get_prompt_cache_capabilities(),
            detail="This provider does not support saving prompt caches.",
        )

    def prompt_cache_load(
        self,
        filename: str,
        *,
        key: Optional[str] = None,
        make_default: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        """Load a prompt cache from disk into this provider instance (provider-specific; best-effort)."""
        _ = (kwargs, filename, key, make_default)
        provider, model = self._prompt_cache_error_context()
        raise PromptCacheUnsupportedError(
            operation="load",
            provider=provider,
            model=model,
            capabilities=self.get_prompt_cache_capabilities(),
            detail="This provider does not support loading prompt caches.",
        )

    # Memory management methods
    @abstractmethod
    def unload_model(self, model_name: str) -> None:
        """
        Unload/cleanup resources for a specific model.

        This is the single canonical unload entrypoint across providers.
        Providers must implement this as a best-effort cleanup hook:

        - In-process providers (e.g. MLX, HuggingFace): free local model resources.
          Unloading also drops the instance's session/prompt caches (KV caches,
          snapshots): they are only useful with the weights resident, and they
          are the memory hogs.
        - Some self-hosted servers (e.g. Ollama): may request server-side eviction/unload.
        - OpenAI-compatible servers (e.g. LMStudio, vLLM, openai-compatible): typically only close client
          connections; server-side model unloading may not be available and is controlled by the server (TTL/eviction).
        - Cloud APIs (e.g. OpenAI, Anthropic): usually a no-op (safe to call).
        """

    def _clear_prompt_caches_for_unload(self) -> None:
        """Drop this instance's prompt/session caches as part of `unload_model`.

        Reuses the canonical `prompt_cache_clear()` path (which also releases
        provider-side per-key state: MLX hybrid snapshots, HF device pools).
        Falls back to the store's own clear when the capability gate refuses
        (e.g. a lane without prompt-cache support that still holds a store).
        Never raises — unload is best-effort."""
        try:
            self.prompt_cache_clear()
            return
        except Exception:
            pass
        try:
            self._default_prompt_cache_key = None
            store = getattr(self, "_prompt_cache_store", None)
            if store is not None:
                store.clear()
        except Exception:
            pass

    def list_loaded_models(self, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Best-effort list of models this provider instance can VERIFY as loaded.

        Default: derived from `get_model_residency()` (ADR 0008 — residency is
        provider-owned truth; unknown residency yields an empty list, never a
        guess). Records keep the residency-record field style plus normalized
        `size_bytes`/`size_vram_bytes` when the provider reports them.
        Server-backed providers (Ollama, LM Studio) override this to enumerate
        ALL models resident on their server via `list_server_loaded_models`.

        `filters` is accepted-and-ignored: capability handlers duck-type this
        name with a filters argument (capabilities/types.py `list_loaded_models`).
        """
        _ = filters
        try:
            residency = self.get_model_residency()
        except Exception:
            return []
        if not isinstance(residency, dict) or residency.get("loaded") is not True:
            return []
        record = dict(residency)
        for src, dst in (("size", "size_bytes"), ("size_vram", "size_vram_bytes")):
            if dst not in record and record.get(src) is not None:
                record[dst] = record[src]
        return [record]

    # Token configuration helpers - expose interface methods for user convenience
    def get_token_configuration_summary(self) -> str:
        """Get a human-readable summary of current token configuration"""
        return super().get_token_configuration_summary()

    def validate_token_constraints(self) -> List[str]:
        """Validate token configuration and return warnings/suggestions"""
        warnings_list = super().validate_token_constraints()

        # Embedding models are not text-generative: output token limits are irrelevant and can
        # legitimately be 0 (e.g. Nomic Embed). Suppress misleading output-token warnings.
        try:
            caps = getattr(self, "model_capabilities", None)
            model_type = caps.get("model_type") if isinstance(caps, dict) else None
            if isinstance(model_type, str) and model_type.strip().lower() == "embedding":
                warnings_list = [w for w in warnings_list if "max_output_tokens" not in str(w)]
        except Exception:
            pass

        return warnings_list

    def calculate_token_budget(
        self, input_text: str, desired_output_tokens: int, safety_margin: float = 0.1
    ) -> tuple[int, List[str]]:
        """Helper to estimate required max_tokens given input and desired output"""
        return super().calculate_token_budget(input_text, desired_output_tokens, safety_margin)

    def estimate_tokens(self, text: str) -> int:
        """Rough estimation of token count for given text"""
        return super().estimate_tokens(text)

    def _process_media_content(
        self,
        media: List[Union[str, Dict[str, Any], "MediaContent"]],
        glyph_compression: str = "auto",
    ) -> List["MediaContent"]:
        """
        Process media content from various input formats into standardized MediaContent objects.

        Args:
            media: List of media inputs (file paths, MediaContent objects, or dicts)
            glyph_compression: Glyph compression preference (auto, always, never)

        Returns:
            List of processed MediaContent objects

        Raises:
            ImportError: If media processing dependencies are not available
            ValueError: If media input format is invalid
        """
        if not media:
            return []

        try:
            # Import media handler components
            from ..media import AutoMediaHandler
            from ..media.types import MediaContent
        except ImportError as e:
            raise ImportError(
                f"Media processing requires additional dependencies. "
                f'Install with: pip install -U abstractcore. Error: {e}'
            )

        processed_media = []

        media_items = self._coerce_media_items(media)
        for i, media_item in enumerate(media_items):
            try:
                if isinstance(media_item, str):
                    # File path - process with auto media handler
                    handler = AutoMediaHandler(
                        enable_glyph_compression=True,
                        glyph_config=getattr(self, "glyph_config", None),
                    )
                    result = handler.process_file(
                        media_item,
                        provider=self.provider,
                        model=self.model,
                        glyph_compression=glyph_compression,
                    )
                    if result.success:
                        processed_media.append(result.media_content)
                    else:
                        self.logger.warning(
                            f"Failed to process media file {media_item}: {result.error_message}"
                        )
                        continue

                elif hasattr(media_item, "media_type"):
                    # Already a MediaContent object
                    processed_media.append(media_item)

                elif isinstance(media_item, dict):
                    file_path_raw = media_item.get("file_path")
                    if file_path_raw is None:
                        file_path_raw = media_item.get("filePath")
                    if file_path_raw is None:
                        file_path_raw = media_item.get("path")
                    has_inline_content = media_item.get("content") is not None
                    if (
                        isinstance(file_path_raw, str)
                        and file_path_raw.strip()
                        and not has_inline_content
                    ):
                        handler = AutoMediaHandler(
                            enable_glyph_compression=True,
                            glyph_config=getattr(self, "glyph_config", None),
                        )
                        result = handler.process_file(
                            file_path_raw.strip(),
                            provider=self.provider,
                            model=self.model,
                            glyph_compression=glyph_compression,
                        )
                        if result.success:
                            media_content = result.media_content
                            metadata = dict(getattr(media_content, "metadata", None) or {})
                            for key in (
                                "artifact_id",
                                "$artifact",
                                "filename",
                                "role",
                                "purpose",
                                "kind",
                            ):
                                value = media_item.get(key)
                                if value is not None and str(value).strip():
                                    metadata[key] = str(value).strip()
                            media_content.metadata = metadata
                            content_type = media_item.get("content_type") or media_item.get(
                                "mime_type"
                            )
                            if isinstance(content_type, str) and content_type.strip():
                                media_content.mime_type = content_type.strip()
                            processed_media.append(media_content)
                        else:
                            self.logger.warning(
                                f"Failed to process media file {file_path_raw}: {result.error_message}"
                            )
                        continue

                    # Dictionary format - convert to MediaContent
                    try:
                        media_content = MediaContent.from_dict(media_item)
                        processed_media.append(media_content)
                    except Exception as e:
                        self.logger.warning(f"Failed to convert media dict at index {i}: {e}")
                        continue

                else:
                    self.logger.warning(f"Unsupported media type at index {i}: {type(media_item)}")
                    continue

            except Exception as e:
                self.logger.warning(f"Failed to process media item at index {i}: {e}")
                continue

        if not processed_media and media:
            self.logger.warning("No media items were successfully processed")

        return processed_media

    @abstractmethod
    def list_available_models(self, **kwargs) -> List[str]:
        """
        List available models for this provider.

        Each provider must implement this method to return a list of available models.
        The server will use this method to aggregate models across all providers.

        Args:
            **kwargs: Provider-specific parameters including:
                - api_key: API key for authentication (if required)
                - base_url: Base URL for API endpoint (if applicable)
                - input_capabilities: Optional list of ModelInputCapability enums to filter by input capability
                    (e.g., [ModelInputCapability.IMAGE] for vision models)
                - output_capabilities: Optional list of ModelOutputCapability enums to filter by output capability
                    (e.g., [ModelOutputCapability.EMBEDDINGS] for embedding models)

        Returns:
            List of model names available for this provider, optionally filtered by capabilities

        Examples:
            >>> from abstractcore.providers import OpenAIProvider
            >>> from abstractcore.providers.model_capabilities import ModelInputCapability, ModelOutputCapability
            >>>
            >>> # Get all models
            >>> all_models = OpenAIProvider.list_available_models(api_key="...")
            >>>
            >>> # Get models that can analyze images
            >>> vision_models = OpenAIProvider.list_available_models(
            ...     api_key="...",
            ...     input_capabilities=[ModelInputCapability.IMAGE]
            ... )
            >>>
            >>> # Get embedding models
            >>> embedding_models = OpenAIProvider.list_available_models(
            ...     api_key="...",
            ...     output_capabilities=[ModelOutputCapability.EMBEDDINGS]
            ... )
            >>>
            >>> # Get vision models that generate text (most common case)
            >>> vision_text_models = OpenAIProvider.list_available_models(
            ...     api_key="...",
            ...     input_capabilities=[ModelInputCapability.TEXT, ModelInputCapability.IMAGE],
            ...     output_capabilities=[ModelOutputCapability.TEXT]
            ... )

        Note:
            This is an abstract method that MUST be implemented by all provider subclasses.
            Each provider should implement its own discovery logic (API calls, local scanning, etc.).
            Providers should apply the capability filters if provided in kwargs.
        """
        pass

    def health(self, timeout: Optional[float] = 5.0) -> Dict[str, Any]:
        """
        Check provider health and connectivity.

        This method tests if the provider is online and accessible by attempting
        to list available models. A successful model listing indicates the provider
        is healthy and ready to serve requests.

        Args:
            timeout: Maximum time in seconds to wait for health check (default: 5.0).
                    None means unlimited timeout (not recommended for health checks).

        Returns:
            Dict with health status information:
            {
                "status": bool,              # True if provider is healthy/online
                "provider": str,             # Provider class name (e.g., "OpenAIProvider")
                "models": List[str] | None,  # Available models if online, None if offline
                "model_count": int,          # Number of models available (0 if offline)
                "error": str | None,         # Error message if offline, None if healthy
                "latency_ms": float          # Time taken for health check in milliseconds
            }

        Example:
            >>> provider = OllamaProvider(model="llama2")
            >>> health = provider.health(timeout=3.0)
            >>> if health["status"]:
            >>>     print(f"Healthy! {health['model_count']} models available")
            >>> else:
            >>>     print(f"Offline: {health['error']}")

        Note:
            - This method never raises exceptions; errors are captured in the response
            - Uses list_available_models() as the connectivity test
            - Providers can override this method for custom health check logic
        """
        import time as time_module

        start_time = time_module.time()
        provider_name = self.__class__.__name__

        try:
            # Attempt to list models as connectivity test
            # Store original timeout if provider has HTTP client
            original_timeout = None
            timeout_changed = False

            if timeout is not None and hasattr(self, "_timeout"):
                original_timeout = self._timeout
                if original_timeout != timeout:
                    self.set_timeout(timeout)
                    timeout_changed = True

            try:
                models = self.list_available_models()

                # Restore original timeout if changed
                if timeout_changed and original_timeout is not None:
                    self.set_timeout(original_timeout)

                latency_ms = (time_module.time() - start_time) * 1000

                return {
                    "status": True,
                    "provider": provider_name,
                    "models": models,
                    "model_count": len(models) if models else 0,
                    "error": None,
                    "latency_ms": round(latency_ms, 2),
                }

            except Exception as e:
                # Restore original timeout on error
                if timeout_changed and original_timeout is not None:
                    try:
                        self.set_timeout(original_timeout)
                    except:
                        pass  # Best effort restoration
                raise  # Re-raise to be caught by outer handler

        except Exception as e:
            latency_ms = (time_module.time() - start_time) * 1000

            # Extract meaningful error message
            error_message = str(e)
            if not error_message:
                error_message = f"{type(e).__name__} occurred during health check"

            return {
                "status": False,
                "provider": provider_name,
                "models": None,
                "model_count": 0,
                "error": error_message,
                "latency_ms": round(latency_ms, 2),
            }

    def _needs_tag_rewriting(self, tool_call_tags) -> bool:
        """Check if tag rewriting is needed (tags are non-standard)"""
        try:
            from ..tools.tag_rewriter import ToolCallTags

            if isinstance(tool_call_tags, str):
                # String format - handle comma-separated format
                if "," in tool_call_tags:
                    # Comma-separated format like '<function_call>,</function_call>'
                    parts = tool_call_tags.split(",")
                    if len(parts) == 2:
                        opening_tag = parts[0].strip()
                        closing_tag = parts[1].strip()
                        if opening_tag == "<function_call>" and closing_tag == "</function_call>":
                            return False
                else:
                    # Single tag format
                    if tool_call_tags in ["<function_call>", "</function_call>"]:
                        return False
            elif isinstance(tool_call_tags, ToolCallTags):
                # ToolCallTags object - check if it contains standard tags
                if hasattr(tool_call_tags, "start_tag") and hasattr(tool_call_tags, "end_tag"):
                    # Only standard if exactly matches the standard format
                    if (
                        tool_call_tags.start_tag == "<function_call>"
                        and tool_call_tags.end_tag == "</function_call>"
                    ):
                        return False

            # Any other format or non-standard tags need rewriting
            return True

        except Exception:
            # If we can't determine, err on the side of applying rewriting
            return True

    def _apply_non_streaming_tag_rewriting(
        self, response: GenerateResponse, tool_call_tags: Optional[str] = None
    ) -> GenerateResponse:
        """Apply tag rewriting to non-streaming response content."""
        try:
            from .streaming import UnifiedStreamProcessor

            # Create a temporary processor for tag rewriting
            processor = UnifiedStreamProcessor(
                model_name=self.model,
                execute_tools=False,  # No execution, just rewriting
                tool_call_tags=tool_call_tags,
                default_target_format="qwen3",  # Always rewrite to qwen3 format
            )

            # Apply tag rewriting to the content
            if processor.tag_rewriter and response.content:
                rewritten_content = processor._apply_tag_rewriting_direct(response.content)

                # Return new response with rewritten content
                return GenerateResponse(
                    content=rewritten_content,
                    model=response.model,
                    finish_reason=response.finish_reason,
                    raw_response=response.raw_response,
                    usage=response.usage,
                    tool_calls=response.tool_calls,
                    metadata=response.metadata,
                    gen_time=response.gen_time,
                )

        except Exception as e:
            self.logger.debug(f"Non-streaming tag rewriting failed: {e}")

        # Return original response if rewriting fails
        return response

    def _normalize_tool_calls_passthrough(
        self,
        *,
        response: GenerateResponse,
        tools: List[Dict[str, Any]],
        tool_call_tags: Optional[str] = None,
    ) -> GenerateResponse:
        """Populate `response.tool_calls` (and usually clean `response.content`) in passthrough mode.

        Contract:
        - AbstractCore always returns structured `tool_calls` when tools are provided and the model emits tool syntax,
          even for prompted tool calling (tool calls embedded in `content`).
        - By default (`tool_call_tags is None`), tool-call markup is stripped from `content` for clean UX/history.
        - When `tool_call_tags` is set, we preserve `content` (for clients that parse tags) but still populate
          structured `tool_calls`.
        """

        # Only normalize when tools were actually provided.
        if not tools:
            return response

        allowed_names = self._get_allowed_tool_names(tools)

        # A native call the model did not finish (arguments that are not a JSON object, usually
        # an output that stopped at its limit) is reported, never delivered with empty arguments.
        complete_calls, incomplete_calls = split_incomplete_tool_calls(response.tool_calls)
        if incomplete_calls:
            response.tool_calls = complete_calls or None
            response.metadata = incomplete_tool_call_metadata(
                response.metadata if isinstance(response.metadata, dict) else None,
                incomplete_calls,
                finish_reason=response.finish_reason,
                available_tools=sorted(allowed_names or ()),
            )
        # 1) If provider already returned tool_calls (native tools), normalize shape + args.
        normalized_existing = self._normalize_tool_calls_payload(
            response.tool_calls,
            allowed_tool_names=allowed_names,
        )
        if normalized_existing:
            response.tool_calls = normalized_existing

            # Clean any echoed tool syntax from content unless the caller explicitly requested tag passthrough.
            if (
                self._should_clean_tool_call_markup(tool_call_tags)
                and isinstance(response.content, str)
                and response.content.strip()
            ):
                cleaned = self._clean_content_using_tool_calls(
                    response.content, normalized_existing
                )
                response.content = cleaned

            return response

        # 2) Prompted tools: parse tool calls embedded in content.
        content = response.content
        tool_handler = getattr(self, "tool_handler", None)
        if not isinstance(content, str) or not content.strip():
            # No visible answer. A provider that splits inline thinking BEFORE
            # this point (MLX, HuggingFace) may have moved the model's tool calls
            # into `metadata["reasoning"]`: the model wrote them before (or
            # without) its closing thinking tag. Left there, the calls are
            # never executed and an agent that falls back to the reasoning when
            # the content is empty returns the raw markup as its answer.
            if tool_handler is not None:
                self._recover_tool_calls_from_reasoning(
                    response, tool_handler=tool_handler, allowed_names=allowed_names
                )
            return response

        if tool_handler is None:
            return response

        try:
            parsed = tool_handler.parse_response(content, mode="prompted")
        except Exception:
            return response

        parsed_calls = getattr(parsed, "tool_calls", None)
        if not isinstance(parsed_calls, list) or not parsed_calls:
            # A response carrying explicit tool-call syntax that parsed to ZERO
            # calls must not silently become a final answer (that is how one
            # malformed `<function=functions.browser_probe>` call ended a whole
            # ReAct run) — flag it so hosts/UIs can surface or feed it back.
            self._warn_unrecognized_tool_syntax(response, content, allowed_names=allowed_names)
            return response

        normalized_parsed = self._normalize_tool_calls_payload(
            parsed_calls,
            allowed_tool_names=allowed_names,
        )
        if normalized_parsed:
            response.tool_calls = normalized_parsed
        else:
            # Calls parsed but every one was dropped (names outside the tool
            # roster that no alias/wrapped-name mapping could recover).
            dropped = [
                str(getattr(c, "name", None) or (c.get("name") if isinstance(c, dict) else "") or "")
                for c in parsed_calls
            ]
            self._warn_unrecognized_tool_syntax(
                response,
                content,
                dropped_names=[d for d in dropped if d],
                allowed_names=allowed_names,
            )

        # Use the cleaned content from AbstractCore parsing when we are not
        # explicitly preserving tags — but ONLY when calls were actually
        # recovered: when every parsed call was dropped, stripping the syntax
        # would leave an empty final answer on top of the lost call.
        if normalized_parsed and self._should_clean_tool_call_markup(tool_call_tags):
            cleaned_content = getattr(parsed, "content", None)
            if isinstance(cleaned_content, str):
                response.content = cleaned_content

        return response

    # Openers of the tool-call envelopes the prompted parsers understand; a
    # candidate start for "the reasoning ENDS with tool calls".
    _TOOL_ENVELOPE_OPENER_RE = re.compile(
        r"<tool_call\b|<\|tool_call\|>|<\|tool_call>|<\|tool_call_start\|>|<function_call>|```tool_code",
        re.IGNORECASE,
    )

    def _recover_tool_calls_from_reasoning(
        self,
        response: GenerateResponse,
        *,
        tool_handler: Any,
        allowed_names: set[str],
    ) -> None:
        """Move tool calls that END the reasoning into `response.tool_calls`.

        Only the TRAILING run of complete tool-call envelopes is taken (nothing
        but whitespace after them): a call the model drafted mid-thought and then
        reasoned past is not a call. Names are checked against the offered tools
        like any other prompted call. The recovered markup is removed from the
        reasoning. Tool-call syntax in the reasoning that is NOT recovered is
        reported in `metadata["warnings"]`, never dropped silently.
        """
        from ..architectures.response_postprocessing import TRUNCATED_REASONING_MARKER

        meta = response.metadata if isinstance(response.metadata, dict) else None
        reasoning = meta.get("reasoning") if meta else None
        if not isinstance(reasoning, str) or not reasoning.strip():
            return

        body = reasoning.rstrip()
        marker = TRUNCATED_REASONING_MARKER.strip()
        if body.endswith(marker):
            # An unclosed thinking block is reported with a truncation marker; a
            # block the model left open to go straight to its calls is not
            # truncated reasoning, it is the call.
            body = body[: -len(marker)].rstrip()

        for opener in self._TOOL_ENVELOPE_OPENER_RE.finditer(body):
            tail = body[opener.start():]
            try:
                parsed = tool_handler.parse_response(tail, mode="prompted")
            except Exception:
                continue
            calls = getattr(parsed, "tool_calls", None)
            leftover = getattr(parsed, "content", None)
            if not isinstance(calls, list) or not calls:
                continue
            if isinstance(leftover, str) and leftover.strip():
                continue  # prose after the calls: they are not the reasoning's end
            normalized = self._normalize_tool_calls_payload(calls, allowed_tool_names=allowed_names)
            if not normalized:
                dropped = [str(getattr(c, "name", None) or "") for c in calls]
                self._warn_unrecognized_tool_syntax(
                    response,
                    tail,
                    dropped_names=[d for d in dropped if d],
                    allowed_names=allowed_names,
                )
                return
            response.tool_calls = normalized
            remaining = body[: opener.start()].rstrip()
            if remaining:
                meta["reasoning"] = remaining
            else:
                meta.pop("reasoning", None)
            meta["tool_calls_from_reasoning"] = len(normalized)
            try:
                self.logger.info(
                    f"Recovered {len(normalized)} tool call(s) written inside the model's "
                    f"reasoning (no visible content) model={self.model}"
                )
            except Exception:
                pass
            return

        from ..tools.parser import detect_unparsed_tool_intent

        if detect_unparsed_tool_intent(body):
            msg = (
                "Tool-call syntax found inside the model's reasoning, not at its end, and no "
                "visible answer: nothing was executed. The response was returned without tool calls."
            )
            try:
                self.logger.warning(f"{msg} model={self.model}")
            except Exception:
                pass
            warnings_list = meta.get("warnings")
            if not isinstance(warnings_list, list):
                warnings_list = []
            warnings_list.append(msg)
            meta["warnings"] = warnings_list

    def _should_clean_tool_call_markup(self, tool_call_tags: Optional[str]) -> bool:
        """Return True when we should strip tool-call markup from assistant content."""
        if tool_call_tags is None:
            return True
        # OpenAI/Codex formats carry tool calls in structured fields, not in content.
        value = str(tool_call_tags).strip().lower()
        return value in {"openai", "codex"}

    def _warn_unrecognized_tool_syntax(
        self,
        response: GenerateResponse,
        content: str,
        *,
        dropped_names: Optional[List[str]] = None,
        allowed_names: Optional[set[str]] = None,
    ) -> None:
        """Flag tool-call syntax that produced no usable structured calls.

        Two shapes reach here: syntax that PARSED to zero calls (malformed), and
        parsed calls whose every name fell outside the tool roster. Both are
        logged and appended to `response.metadata["warnings"]` — the metadata
        rides the existing response wire, so hosts/UIs choose whether to show it,
        and agent hosts can feed it back to the model instead of concluding.
        """
        if dropped_names:
            roster = ", ".join(sorted(allowed_names)) if allowed_names else ""
            msg = (
                "Tool call not recognized: the model called "
                + ", ".join(f"'{n}'" for n in dropped_names[:4])
                + " but no such tool is available"
                + (f" (available: {roster})" if roster else "")
                + ". The response was returned as plain content."
            )
        else:
            from ..tools.parser import detect_unparsed_tool_intent

            if not detect_unparsed_tool_intent(content):
                return
            msg = (
                "Tool-call syntax detected in the response but no tool call could be "
                "parsed (malformed block?). The response was returned as plain content."
            )
        try:
            self.logger.warning(f"{msg} model={self.model}")
        except Exception:
            pass
        meta = response.metadata if isinstance(response.metadata, dict) else {}
        warnings_list = meta.get("warnings")
        if not isinstance(warnings_list, list):
            warnings_list = []
        warnings_list.append(msg)
        meta["warnings"] = warnings_list
        # Machine-readable feedback: agent hosts must not infer protocol failures
        # by matching the human-facing warning string. No calls were accepted.
        meta["tool_call_error"] = {
            "code": "unavailable_tool" if dropped_names else "invalid_tool_syntax",
            "available_tools": sorted(allowed_names or []),
        }
        response.metadata = meta

    def _convert_request_tools(
        self, tools: Optional[List[Any]], *, warn_unknown: bool = True
    ) -> List[Dict[str, Any]]:
        """Request tools (ToolDefinition, @tool function, plain function, dict) as dicts."""
        converted: List[Dict[str, Any]] = []
        for tool in tools or []:
            if hasattr(tool, "to_dict"):  # ToolDefinition object
                converted.append(tool.to_dict())
            elif callable(tool):  # Function - check for enhanced metadata
                if hasattr(tool, "_tool_definition"):
                    # Use the enhanced tool definition from @tool decorator
                    converted.append(tool._tool_definition.to_dict())
                else:
                    # Fall back to basic conversion
                    from ..tools.core import ToolDefinition

                    converted.append(ToolDefinition.from_function(tool).to_dict())
            elif isinstance(tool, dict):  # Already a dict
                converted.append(tool)
            elif warn_unknown:
                # Handle other types gracefully
                self.logger.warning(f"Unknown tool type: {type(tool)}, skipping")
        return converted

    def _get_allowed_tool_names(self, tools: List[Dict[str, Any]]) -> set[str]:
        """Extract allowed tool names from provider-normalized tool definitions."""
        names: set[str] = set()
        for tool in tools or []:
            if not isinstance(tool, dict):
                continue
            name = tool.get("name")
            if isinstance(name, str) and name.strip():
                names.add(name.strip())
                continue
            func = tool.get("function") if isinstance(tool.get("function"), dict) else None
            fname = func.get("name") if isinstance(func, dict) else None
            if isinstance(fname, str) and fname.strip():
                names.add(fname.strip())
        return names

    def _normalize_tool_calls_payload(
        self,
        tool_calls: Any,
        *,
        allowed_tool_names: Optional[set[str]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Normalize tool call shapes into a canonical dict form.

        Canonical shape:
            {"name": str, "arguments": dict, "call_id": Optional[str]}
        """
        if tool_calls is None or not isinstance(tool_calls, list):
            return None

        def _unwrap_arguments(arguments: Any, *, expected_tool_name: Optional[str]) -> Any:
            """Unwrap common wrapper payloads to get tool kwargs.

            Some providers/models emit nested wrappers like:
              {"name":"tool","arguments":{...},"call_id": "..."}
            inside the tool call `arguments` field (or even multiple times).

            We unwrap when the object looks like a wrapper (only wrapper keys) OR when
            it includes wrapper metadata fields (e.g. "name"/"call_id") and an inner
            "arguments" dict. When wrapper fields and tool kwargs are partially mixed,
            we merge the outer kwargs into the inner dict (inner takes precedence).
            """
            if not isinstance(arguments, dict):
                return arguments

            wrapper_keys = {"name", "arguments", "call_id", "id"}
            current = arguments
            for _ in range(4):
                if not isinstance(current, dict):
                    break
                keys = set(current.keys())
                if "arguments" not in current:
                    break
                inner = current.get("arguments")
                if isinstance(inner, dict) or isinstance(inner, str):
                    inner_dict: Any = inner
                    if isinstance(inner, str):
                        parsed = loads_dict_like(inner)
                        inner_dict = parsed if isinstance(parsed, dict) else None
                    if not isinstance(inner_dict, dict):
                        break

                    name_matches = False
                    raw_name = current.get("name")
                    if (
                        isinstance(raw_name, str)
                        and expected_tool_name
                        and raw_name.strip() == expected_tool_name
                    ):
                        name_matches = True

                    wrapperish = (
                        keys.issubset(wrapper_keys)
                        or name_matches
                        or bool(keys & {"call_id", "id"})
                    )
                    if not wrapperish:
                        break

                    # Merge any outer kwargs that were accidentally placed alongside wrapper fields.
                    extras = {k: v for k, v in current.items() if k not in wrapper_keys}
                    if extras:
                        merged = dict(inner_dict)
                        for k, v in extras.items():
                            merged.setdefault(k, v)
                        current = merged
                    else:
                        current = inner_dict
                    continue
                break

            return current

        def _map_wrapped_name_to_allowed(raw: str, allowed: set[str]) -> Optional[str]:
            """Best-effort mapping when a provider returns a wrapped tool name.

            Some OpenAI-compatible servers/models occasionally return tool names wrapped in
            extra tokens/text (e.g. "{function-name: write_file}"). If we can confidently
            detect an allowed tool name as a standalone token within the raw string, map it
            back to the exact allowed name so tool execution can proceed.
            """
            # Shared with the streaming lane; whole-name readings (dots ->
            # underscores, namespace-prefix stripping) outrank the token scan so
            # `browser.probe` maps to `browser_probe`, never a shorter `probe`.
            from ..tools.wire_naming import map_namespaced_tool_name

            return map_namespaced_tool_name(raw, allowed)

        normalized: List[Dict[str, Any]] = []

        for tc in tool_calls:
            name: Optional[str] = None
            arguments: Any = None
            call_id: Any = None

            if isinstance(tc, dict):
                call_id = tc.get("call_id", None)
                if call_id is None:
                    call_id = tc.get("id", None)

                raw_name = tc.get("name")
                raw_args = tc.get("arguments")

                func = tc.get("function") if isinstance(tc.get("function"), dict) else None
                if func and (not isinstance(raw_name, str) or not raw_name.strip()):
                    raw_name = func.get("name")
                if func and raw_args is None:
                    raw_args = func.get("arguments")

                if isinstance(raw_name, str) and raw_name.strip():
                    name = raw_name.strip()
                arguments = raw_args if raw_args is not None else {}
            else:
                raw_name = getattr(tc, "name", None)
                raw_args = getattr(tc, "arguments", None)
                call_id = getattr(tc, "call_id", None)
                if isinstance(raw_name, str) and raw_name.strip():
                    name = raw_name.strip()
                arguments = raw_args if raw_args is not None else {}

            if not isinstance(name, str) or not name:
                continue
            if (
                isinstance(allowed_tool_names, set)
                and allowed_tool_names
                and name not in allowed_tool_names
            ):
                # Wire-safe alias first: native declarations alias namespaced
                # names (mcp::server::tool) for strict endpoints, so the model
                # answers with the ALIAS — deterministic recomputation maps it
                # back to the original (see tools.wire_naming).
                try:
                    from ..tools.wire_naming import resolve_wire_tool_name

                    resolved = resolve_wire_tool_name(name, allowed_tool_names)
                except Exception:
                    resolved = None
                if isinstance(resolved, str) and resolved:
                    name = resolved
                else:
                    mapped = _map_wrapped_name_to_allowed(name, allowed_tool_names)
                    if not isinstance(mapped, str) or not mapped:
                        continue
                    name = mapped

            if isinstance(arguments, str):
                parsed = loads_dict_like(arguments)
                arguments = parsed if isinstance(parsed, dict) else {}

            # Recover tool kwargs from nested wrapper payloads when present.
            if isinstance(arguments, dict) and call_id is None:
                wrapper_id = arguments.get("call_id") or arguments.get("id")
                if isinstance(wrapper_id, str) and wrapper_id.strip():
                    call_id = wrapper_id.strip()
            arguments = _unwrap_arguments(arguments, expected_tool_name=name)
            if not isinstance(arguments, dict):
                arguments = {}

            try:
                from ..tools.arg_canonicalizer import canonicalize_tool_arguments

                arguments = canonicalize_tool_arguments(name, arguments)
            except Exception:
                pass

            normalized.append(
                {
                    "name": name,
                    "arguments": arguments,
                    "call_id": str(call_id) if call_id is not None else None,
                }
            )

        if not normalized:
            return None

        # Defense-in-depth: remove accidental duplicates introduced by overlapping parsing paths.
        unique: List[Dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for tc in normalized:
            try:
                args_key = json.dumps(tc.get("arguments", {}), sort_keys=True, ensure_ascii=False)
            except Exception:
                args_key = str(tc.get("arguments", {}))
            key = (str(tc.get("name") or ""), args_key)
            if key in seen:
                continue
            seen.add(key)
            unique.append(tc)

        return unique or None

    def _clean_content_using_tool_calls(
        self, content: str, tool_calls: List[Dict[str, Any]]
    ) -> str:
        """Strip tool-call markup from assistant content using known tool calls."""
        try:
            from ..tools.core import ToolCall as CoreToolCall
            from ..tools.parser import clean_tool_syntax

            core_calls: List[CoreToolCall] = []
            for tc in tool_calls or []:
                if not isinstance(tc, dict):
                    continue
                name = tc.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                args = tc.get("arguments")
                args_dict = dict(args) if isinstance(args, dict) else {}
                core_calls.append(
                    CoreToolCall(name=name.strip(), arguments=args_dict, call_id=tc.get("call_id"))
                )

            if not core_calls:
                return content
            return clean_tool_syntax(content, core_calls)
        except Exception:
            return content

    def _structured_handler_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Kwargs for the structured handler, which calls `_generate_internal` directly (never the
        plain path that consumes the host's `cancel_event=`): the event goes under the provider's
        one cancel kwarg when it supports generation cancel, and is dropped otherwise (it would
        reach the payload). Never a raw `cancel_event` (HuggingFaceProvider's GGUF lane got it twice:
        "got multiple values for keyword argument 'cancel_event'", OVH 2026-10-28)."""
        if "cancel_event" not in kwargs:
            return kwargs
        from .generation_cancel import CANCEL_KWARG, as_cancel_event

        out = dict(kwargs)
        event = as_cancel_event(out.pop("cancel_event", None))
        if event is not None and self.supports_generation_cancel():
            out.setdefault(CANCEL_KWARG, event)
        return out

    def _handle_tools_with_structured_output(
        self,
        prompt: str,
        messages: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        tools: Optional[List] = None,
        response_model: Optional[Type[BaseModel]] = None,
        retry_strategy=None,
        tool_call_tags: Optional[str] = None,
        execute_tools: Optional[bool] = None,
        stream: bool = False,
        **kwargs,
    ) -> BaseModel:
        """
        Handle the hybrid case: tools + structured output.

        Strategy: Sequential execution
        1. First, generate response with tools (may include tool calls)
        2. If tool calls are generated, execute them
        3. Then generate structured output using tool results as context

        Args:
            prompt: Input prompt
            messages: Optional message history
            system_prompt: Optional system prompt
            tools: List of available tools
            response_model: Pydantic model for structured output
            retry_strategy: Optional retry strategy for structured output
            tool_call_tags: Optional tool call tag format
            execute_tools: Whether to execute tools automatically
            stream: Whether to use streaming (not supported for hybrid mode)
            **kwargs: Additional parameters

        Returns:
            Validated instance of response_model

        Raises:
            ValueError: If streaming is requested (not supported for hybrid mode)
        """
        if stream:
            raise ValueError(
                "Streaming is not supported when combining tools with structured output. "
                "Please use either stream=True OR response_model, but not both."
            )

        # Step 1: Generate response with tools (normal tool execution flow)
        self.logger.info(
            "Hybrid mode: Executing tools first, then structured output",
            model=self.model,
            response_model=response_model.__name__,
            num_tools=len(tools) if tools else 0,
        )

        # Force tool execution for hybrid mode
        should_execute_tools = execute_tools if execute_tools is not None else True

        # Generate response with tools using the normal flow (without response_model)
        tool_response = self.generate_with_telemetry(
            prompt=prompt,
            messages=messages,
            system_prompt=system_prompt,
            tools=tools,
            stream=False,  # Never stream in hybrid mode
            response_model=None,  # No structured output in first pass
            tool_call_tags=tool_call_tags,
            execute_tools=should_execute_tools,
            **kwargs,
        )

        # Step 2: Generate structured output using tool results as context
        # Create enhanced prompt with tool execution context
        if hasattr(tool_response, "content") and tool_response.content:
            enhanced_prompt = f"""{prompt}

Based on the following tool execution results:
{tool_response.content}

Please provide a structured response."""
        else:
            enhanced_prompt = prompt

        self.logger.info(
            "Hybrid mode: Generating structured output with tool context",
            model=self.model,
            response_model=response_model.__name__,
            has_tool_context=bool(hasattr(tool_response, "content") and tool_response.content),
        )

        # Generate structured output using the enhanced prompt
        from ..structured import StructuredOutputHandler

        handler = StructuredOutputHandler(retry_strategy=retry_strategy)

        structured_result = handler.generate_structured(
            provider=self,
            prompt=enhanced_prompt,
            response_model=response_model,
            messages=messages,
            system_prompt=system_prompt,
            tools=None,  # No tools in structured output pass
            stream=False,
            **self._structured_handler_kwargs(kwargs),
        )

        self.logger.info(
            "Hybrid mode: Successfully completed tools + structured output",
            model=self.model,
            response_model=response_model.__name__,
            success=True,
        )

        return structured_result

    def generate(
        self,
        prompt: str = "",
        messages: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        media: Optional[List[Union[str, Dict[str, Any], "MediaContent"]]] = None,
        stream: bool = False,
        **kwargs,
    ) -> Union[GenerateResponse, Iterator[GenerateResponse], BaseModel]:
        """
        Generate response from the LLM.

        This method implements the AbstractCoreInterface and delegates to generate_with_telemetry.

        Args:
            prompt: The input prompt
            messages: Optional conversation history
            system_prompt: Optional system prompt
            tools: Optional list of available tools
            stream: Whether to stream the response
            **kwargs: Additional provider-specific parameters (including response_model)

        Returns:
            GenerateResponse, iterator of GenerateResponse for streaming, or BaseModel for structured output
        """
        return self.generate_with_telemetry(
            prompt=prompt,
            messages=messages,
            system_prompt=system_prompt,
            tools=tools,
            media=media,
            stream=stream,
            **kwargs,
        )

    async def agenerate(
        self,
        prompt: str = "",
        messages: Optional[List[Dict]] = None,
        system_prompt: Optional[str] = None,
        tools: Optional[List] = None,
        media: Optional[List] = None,
        stream: bool = False,
        **kwargs,
    ) -> Union[GenerateResponse, AsyncIterator[GenerateResponse], BaseModel]:
        """
        Async generation - works with all providers.

        Calls _agenerate_internal() which can be overridden for native async.
        Default implementation uses asyncio.to_thread() fallback.

        Args:
            prompt: Text prompt
            messages: Conversation history
            system_prompt: System instructions
            tools: Available tools
            media: Media attachments
            stream: Enable streaming
            **kwargs: Additional generation parameters (including response_model)

        Returns:
            GenerateResponse, AsyncIterator[GenerateResponse] for streaming, or BaseModel for structured output
        """
        from .speculation import prepare_provider_speculation, attach_speculation_outcome, speculation_outcome_async_stream
        speculation_outcome = prepare_provider_speculation(self, kwargs)
        system_prompt = self._normalize_system_prompt_alias(system_prompt, kwargs, stacklevel=3)
        thinking = kwargs.get("thinking")

        request_payload = kwargs.pop("request", None)
        text_alias = kwargs.pop("text", None) if "text" in kwargs else None
        generate_request = self._build_generate_request(
            prompt=prompt,
            request=request_payload,
            text=text_alias,
            messages=messages,
            media=media,
        )
        prompt = generate_request.text
        messages = generate_request.messages or messages
        media = generate_request.media or media

        output_request = kwargs.get("output", None)
        is_acore_output = self._is_acore_output_request(output_request)
        route_output_request = (
            output_request if is_acore_output else {"modality": "text", "task": "text_generation"}
        )
        resolved_generate_route = self._resolve_generate_route(
            request=generate_request,
            output=route_output_request,
            thinking=thinking,
            kwargs=kwargs,
        )
        resolved_generate_route_summary = resolved_generate_route.to_summary()
        thinking_source = THINKING_SOURCE_EXPLICIT if thinking is not None else None
        if thinking is None and resolved_generate_route.reasoning is not None:
            kwargs["thinking"] = resolved_generate_route.reasoning
            thinking_source = THINKING_SOURCE_CONFIGURED

        if is_acore_output:
            maybe_specs = list(resolved_generate_route.output_specs)
            if (
                len(maybe_specs) == 1
                and maybe_specs[0].get("modality") == "text"
                and maybe_specs[0].get("task") not in {"transcription"}
                and str(prompt or "").strip()
            ):
                kwargs.pop("output", None)
                is_acore_output = False
            else:
                self._bind_decision_questions(maybe_specs, kwargs)
                self._decisions_stay_on_this_model(maybe_specs, resolved_generate_route.output_routes)
                kwargs["output"] = maybe_specs[0] if len(maybe_specs) == 1 else maybe_specs

        if is_acore_output:
            output_request = kwargs.pop("output")
            output_request, progress_injected = self._output_request_with_progress_callbacks(
                output_request,
                {
                    "on_progress": kwargs.get("on_progress"),
                    "progress_event_callback": kwargs.get("progress_event_callback"),
                    "progress_callback": kwargs.get("progress_callback"),
                },
            )
            if progress_injected:
                kwargs.pop("on_progress", None)
                kwargs.pop("progress_event_callback", None)
                kwargs.pop("progress_callback", None)
            response_model = kwargs.pop("response_model", None)
            artifact_store = kwargs.pop("artifact_store", None)
            partial = bool(kwargs.pop("partial", False))
            result = await asyncio.to_thread(
                self._generate_multimodal_response,
                prompt=str(prompt or ""),
                output=output_request,
                media=media,
                stream=stream,
                response_model=response_model,
                artifact_store=artifact_store,
                partial=partial,
                text_generation_kwargs={
                    "messages": messages,
                    "system_prompt": system_prompt,
                    "tools": tools,
                    "media": media,
                    **kwargs,
                },
            )
            meta = result.metadata if isinstance(result.metadata, dict) else {}
            meta["_resolved_generate_route"] = resolved_generate_route_summary
            result.metadata = meta
            return result

        # Async boundary parity with the sync lane (adversarial find 2026-07-13:
        # agenerate silently IGNORED max_tokens and thinking — identical
        # arguments produced different requests than generate()).
        if (
            "max_output_tokens" not in kwargs
            and "max_tokens" in kwargs
            and kwargs.get("max_tokens") is not None
        ):
            kwargs["max_output_tokens"] = kwargs.pop("max_tokens")

        self._apply_default_prompt_cache_key(kwargs)
        self._apply_prompt_cache_binding_request(kwargs)
        messages, system_prompt = self._normalize_developer_messages(messages, system_prompt)

        thinking_request = kwargs.pop("thinking", None)
        prompt, messages, system_prompt, kwargs, thinking_meta = self._apply_thinking_request(
            thinking=thinking_request,
            prompt=prompt,
            messages=messages,
            system_prompt=system_prompt,
            kwargs=kwargs,
            request_shape={
                "has_response_model": kwargs.get("response_model") is not None,
                "has_media": bool(media),
                "messages": messages,
            },
        )

        thinking_meta = self._with_thinking_source(thinking_meta, thinking_source)

        response = await self._agenerate_internal(
            prompt, messages, system_prompt, tools, media, stream, **kwargs
        )

        # Native async lanes (OpenAI, OpenAI-compatible, Anthropic, Ollama
        # override `_agenerate_internal`) never cross the sync passthrough or
        # the UnifiedStreamProcessor, so their native calls still carry the
        # WIRE alias of a declared name. Restore it here for both stream modes
        # (backlog 0856); on the default lane the names are already declared
        # ones and this is a no-op.
        allowed_tool_names = (
            self._get_allowed_tool_names(self._convert_request_tools(tools, warn_unknown=False))
            if tools
            else set()
        )
        if (
            allowed_tool_names
            and not stream
            and isinstance(response, GenerateResponse)
            and response.tool_calls
        ):
            self._restore_native_tool_call_names(response, allowed_tool_names)

        if (
            thinking_meta
            and not stream
            and response is not None
            and isinstance(response, GenerateResponse)
        ):
            meta = response.metadata if isinstance(response.metadata, dict) else {}
            for key, value in thinking_meta.items():
                meta.setdefault(key, value)
            response.metadata = meta

        # Capture interaction trace if enabled (match sync generate_with_telemetry behavior)
        # Only for non-streaming responses that are GenerateResponse objects
        if (
            not stream
            and self.enable_tracing
            and response
            and isinstance(response, GenerateResponse)
        ):
            trace_id = self._capture_trace(
                prompt=prompt,
                messages=messages,
                system_prompt=system_prompt,
                tools=tools,
                response=response,
                kwargs=kwargs,
            )
            # Attach trace_id to response metadata
            if not response.metadata:
                response.metadata = {}
            response.metadata["trace_id"] = trace_id

        if not stream and response and isinstance(response, GenerateResponse):
            if response.metadata is None or not isinstance(response.metadata, dict):
                response.metadata = {}
            response.metadata["_resolved_generate_route"] = resolved_generate_route_summary
            # No silent truncation on the async lane either (ADR 0001 / F1,
            # 2026-07-15): the async path returned without annotating a
            # finish_reason=length stop — a fully-empty truncated result on a
            # reasoning model came back with zero signal. Mirror the sync lane.
            self._annotate_output_truncation(response)

        if stream and hasattr(response, "__aiter__"):
            # Wrap the async stream so a terminal finish_reason=length chunk is
            # annotated + warned before it reaches the consumer (mirror of the
            # sync unified_stream per-chunk annotation).
            if allowed_tool_names:
                response = self._restore_async_stream_tool_names(response, allowed_tool_names)
            return speculation_outcome_async_stream(self._annotate_async_stream(response), speculation_outcome)

        return attach_speculation_outcome(response, speculation_outcome)

    async def _restore_async_stream_tool_names(
        self, source: "AsyncIterator[GenerateResponse]", allowed_tool_names: set[str]
    ) -> "AsyncIterator[GenerateResponse]":
        """Restore declared tool names on each chunk's native calls (backlog 0856).

        Only names change, so partial deltas keep their ids and argument
        fragments. Lookups are memoized and unresolved names warned once per
        stream. When this generator is closed it closes its source."""
        cache: Dict[str, Optional[str]] = {}
        warned: set = set()
        try:
            async for chunk in source:
                if isinstance(chunk, GenerateResponse) and chunk.tool_calls:
                    self._restore_native_tool_call_names(
                        chunk, allowed_tool_names, cache=cache, warned=warned
                    )
                yield chunk
        finally:
            aclose = getattr(source, "aclose", None)
            if aclose is not None:
                await aclose()

    async def _annotate_async_stream(
        self, source: "AsyncIterator[GenerateResponse]"
    ) -> "AsyncIterator[GenerateResponse]":
        """Annotate output truncation on each chunk of an async stream (F1).

        `_annotate_output_truncation` no-ops on non-length finish reasons and is
        idempotent, so per-chunk calls are safe."""
        async for chunk in source:
            try:
                if isinstance(chunk, GenerateResponse):
                    self._annotate_output_truncation(chunk)
            except Exception:
                pass
            yield chunk

    def _restore_native_tool_call_names(
        self,
        response: GenerateResponse,
        allowed_tool_names: set[str],
        *,
        cache: Optional[Dict[str, Optional[str]]] = None,
        warned: Optional[set] = None,
    ) -> None:
        """Wire alias -> declared name on `response.tool_calls`, in place on the response.

        Same allowlist and warning as the sync stream (UnifiedStreamProcessor):
        a name no declared tool maps to is left as returned, for the host to refuse.
        """
        from ..tools.wire_naming import restore_tool_call_names, unresolved_tool_name_warning

        restored, unresolved = restore_tool_call_names(
            response.tool_calls, allowed_tool_names, cache=cache
        )
        response.tool_calls = restored
        if warned is not None:
            unresolved = [n for n in unresolved if n not in warned]
            warned.update(unresolved)
        if unresolved:
            meta = dict(response.metadata) if isinstance(response.metadata, dict) else {}
            warnings_list = list(meta.get("warnings") or []) if isinstance(meta.get("warnings"), list) else []
            for name in unresolved:
                message = unresolved_tool_name_warning(name, allowed_tool_names)
                if message not in warnings_list:
                    warnings_list.append(message)
                    self.logger.warning(message)
            meta["warnings"] = warnings_list
            response.metadata = meta

    async def _agenerate_internal(
        self,
        prompt: str,
        messages: Optional[List[Dict]],
        system_prompt: Optional[str],
        tools: Optional[List],
        media: Optional[List],
        stream: bool,
        **kwargs,
    ) -> Union[GenerateResponse, AsyncIterator[GenerateResponse], BaseModel]:
        """
        Internal async generation method.

        Default implementation: Uses asyncio.to_thread() to run sync generate().
        Providers override this for native async (3-10x faster for batch operations).

        Args:
            prompt: Text prompt
            messages: Conversation history
            system_prompt: System instructions
            tools: Available tools
            media: Media attachments
            stream: Enable streaming
            **kwargs: Additional generation parameters

        Returns:
            GenerateResponse, AsyncIterator[GenerateResponse] for streaming, or BaseModel for structured output
        """
        if stream:
            # Return async iterator for streaming
            return self._async_stream_generate(
                prompt, messages, system_prompt, tools, media, **kwargs
            )
        else:
            # Run sync generate in thread pool (fallback)
            return await asyncio.to_thread(
                self.generate,
                prompt=prompt,
                messages=messages,
                system_prompt=system_prompt,
                tools=tools,
                media=media,
                stream=stream,
                **kwargs,
            )

    async def _async_stream_generate(
        self,
        prompt: str,
        messages: Optional[List[Dict]],
        system_prompt: Optional[str],
        tools: Optional[List],
        media: Optional[List],
        **kwargs,
    ) -> AsyncIterator[GenerateResponse]:
        """
        Async streaming generator.

        Wraps sync streaming in async iterator, yielding control to event loop.
        """

        # Get sync generator in thread pool
        def get_sync_stream():
            # media MUST ride along (adversarial find 2026-07-13: it was
            # dropped here, so async streamed calls silently answered
            # without ever seeing the caller's images/documents).
            return self.generate(
                prompt, messages, system_prompt, tools, media, stream=True, **kwargs
            )

        sync_gen = await asyncio.to_thread(get_sync_stream)

        # Yield chunks asynchronously
        for chunk in sync_gen:
            yield chunk
            await asyncio.sleep(0)  # Yield control to event loop
