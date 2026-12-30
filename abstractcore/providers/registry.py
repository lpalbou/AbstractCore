"""
Provider Registry - Centralized provider discovery and metadata management.

This module provides a single source of truth for all AbstractCore providers,
eliminating the need for manual synchronization across factory.py, server/app.py,
and __init__.py files.
"""

import os
import sys
import platform
import importlib.util
from typing import List, Dict, Any, Optional, Type, Callable
from dataclasses import dataclass, field
from abc import ABC
import logging
from ..utils.install_settings import LIGHT_INSTALL, local_engines_setting, not_available_here, setting_install_command


class _LazyLogger:
    """A structured logger created on first use, not at import.

    The config store validates a profile's provider family against this
    registry (``config.provider_profiles``), and the FIRST config load runs
    inside ``utils.structured_logging``'s own import (its ``LogConfig()``).
    Importing ``get_logger`` here at module load would then fail on the
    partially initialised module, and the config loader reads that failure
    as a corrupt file (falls back to defaults). Resolved at first log call;
    while ``structured_logging`` is still importing (the registry built for
    that first load logs each registration), the call goes to the stdlib
    logger of the same name and resolution is retried on the next call.
    """

    def __init__(self, name: str):
        self._name = name
        self._logger = None

    def __getattr__(self, attr: str):
        if attr.startswith("_"):
            raise AttributeError(attr)
        if self._logger is None:
            partial = sys.modules.get("abstractcore.utils.structured_logging")
            if partial is not None and not hasattr(partial, "get_logger"):
                return getattr(logging.getLogger(self._name), attr)
            from ..utils.structured_logging import get_logger

            self._logger = get_logger(self._name)
        return getattr(self._logger, attr)


logger = _LazyLogger("provider_registry")

# Bounded pool for the provider-status fan-out. Discovery must not spawn a
# thread per provider on a box that is also running inference.
_PROVIDER_STATUS_MAX_WORKERS = 8


def enable_gguf_metal() -> bool:
    """Reserve Metal offload for GGUF in this process. Call it FIRST, before torch.

    WHY A HOST APPLICATION NEEDS THIS. GGUF Metal offload is only taken when
    `llama_cpp` was imported before PyTorch/transformers, and abstractcore does that
    for you — but only at `create_provider` time, which is too late if the host has
    already imported torch during its own boot. A host that builds, say, an embedding
    store at startup imports torch transitively, and from then on EVERY GGUF model in
    that process runs entirely on CPU. It is deterministic, not a race.

    Measured on an M5 Max: a 4B GGUF prefilled 10,102 tokens at ~31 tok/s on CPU
    against ~1900 tok/s for the same box on Metal. A host that trips this does not
    have a slow GGUF lane, it has an unusable one.

    Call this as the first abstractcore statement in your process:

        import abstractcore
        abstractcore.enable_gguf_metal()   # before anything imports torch
        ...                                # now build embedders, stores, etc.

    Returns True when Metal offload is reserved (or was already), False when it is
    too late or unavailable — a False return is worth logging, because it means every
    later GGUF load in this process will be CPU-only. Safe and cheap to call more
    than once; a no-op off macOS/arm64 and when `llama_cpp` is not installed.
    """
    _preimport_llama_cpp_for_macos()
    try:
        import sys as _sys

        mod = _sys.modules.get("llama_cpp")
        return bool(getattr(mod, "__abstractcore_preimported_for_metal", False))
    except Exception:  # noqa: BLE001
        return False


def _preimport_llama_cpp_for_macos() -> None:
    """Best-effort: import `llama_cpp` early on macOS to keep Metal offload stable.

    llama-cpp-python's Metal backend can SIGABRT when `llama_cpp` is imported *after*
    PyTorch/transformers in the same process. Many local backends import transformers
    transitively (tokenizers/config), so importing `llama_cpp` first avoids the unsafe
    order when GGUF is used later in the same interpreter.

    This is intentionally conservative:
    - macOS Apple Silicon only
    - only when `llama_cpp` is installed
    - only when PyTorch/transformers are not already imported
    """
    try:
        if platform.system().lower() != "darwin" or platform.machine().lower() != "arm64":
            return
        if "torch" in sys.modules or "transformers" in sys.modules:
            return
        if "llama_cpp" in sys.modules:
            try:
                import llama_cpp  # type: ignore

                setattr(llama_cpp, "__abstractcore_preimported_for_metal", True)
            except Exception:
                pass
            return
        if importlib.util.find_spec("llama_cpp") is None:
            return
        import llama_cpp  # type: ignore

        try:
            setattr(llama_cpp, "__abstractcore_preimported_for_metal", True)
        except Exception:
            pass
    except Exception:
        return


@dataclass
class ProviderInfo:
    """Information about a registered provider."""
    name: str
    display_name: str
    provider_class: Type
    description: str
    provider_type: str = "llm"
    default_model: Optional[str] = None
    supported_features: List[str] = field(default_factory=list)
    authentication_required: bool = True
    local_provider: bool = False
    # The install setting this provider needs beyond the light install: "apple" or "gpu",
    # or None when `pip install abstractcore` covers it (every remote provider).
    installation_extras: Optional[str] = None
    # True when the provider runs on this machine's local-engine setting (huggingface:
    # apple on Apple silicon, gpu on Linux and Windows x86_64). On a host with no setting (Intel Mac,
    # Windows on ARM) `installation_extras` is None and the provider is not available there
    # with the three install settings -- never a bare-package install (ruling 2026-09-29).
    local_engines: bool = False
    import_path: str = ""

    def install_command(self) -> Optional[str]:
        """The command that installs this provider's dependencies (docs/installation.md),
        or None when no install setting provides it on this machine."""
        if self.installation_extras:
            if self.local_provider and self.installation_extras != local_engines_setting():
                # MLX (apple) on a non-Apple-silicon host: no setting runs it here.
                return None
            return setting_install_command(self.installation_extras)
        if self.local_engines:
            return None
        return LIGHT_INSTALL

    def install_hint(self) -> str:
        """`Install with: <command>`, or the plain not-available sentence for this machine."""
        command = self.install_command()
        if command:
            return f"Install with: {command}"
        return not_available_here(f"The {self.display_name} provider")

    def __post_init__(self):
        """Set default values after initialization."""
        if not self.import_path:
            self.import_path = f"..providers.{self.name}_provider"


class ProviderRegistry:
    """
    Centralized registry for all AbstractCore providers.

    This registry serves as the single source of truth for provider discovery,
    metadata, and instantiation across the entire AbstractCore system.
    """

    def __init__(self):
        self._providers: Dict[str, ProviderInfo] = {}
        self._logger = _LazyLogger("ProviderRegistry")
        self._register_all_providers()

    def _has_configured_base_url(self, provider_name: str, *, env_var: str) -> bool:
        """Return True if a provider has an explicit base_url configured.

        We intentionally treat providers like `openai-compatible` / `vllm` as *opt-in* for
        model probing: their defaults (8080/8000) are not universally valid and can cause
        noisy timeouts in multi-service dev environments.
        """
        if isinstance(env_var, str) and env_var.strip():
            env_val = os.getenv(env_var)
            if isinstance(env_val, str) and env_val.strip():
                return True

        try:
            from ..config import get_provider_config

            cfg = get_provider_config(provider_name)
            base_url = cfg.get("base_url")
            if isinstance(base_url, str) and base_url.strip():
                return True
        except Exception:
            pass

        return False

    def _register_all_providers(self):
        """Register all available providers with their metadata."""

        # OpenAI Provider
        self.register_provider(ProviderInfo(
            name="openai",
            display_name="OpenAI",
            provider_class=None,  # Will be set during lazy loading
            description="Commercial API with GPT-4, GPT-3.5, and embedding models",
            default_model="gpt-5-nano-2025-08-07",
            supported_features=["chat", "completion", "embeddings", "native_tools", "streaming", "structured_output"],
            authentication_required=True,
            local_provider=False,
            installation_extras=None,
            import_path="..providers.openai_provider"
        ))

        # Anthropic Provider
        self.register_provider(ProviderInfo(
            name="anthropic",
            display_name="Anthropic",
            provider_class=None,
            description="Commercial API with Claude models",
            default_model="claude-haiku-4-5",
            supported_features=["chat", "completion", "native_tools", "streaming", "structured_output"],
            authentication_required=True,
            local_provider=False,
            installation_extras=None,
            import_path="..providers.anthropic_provider"
        ))

        # Ollama Provider
        self.register_provider(ProviderInfo(
            name="ollama",
            display_name="Ollama",
            provider_class=None,
            description="Local LLM server for running open-source models",
            default_model="qwen3:4b-instruct-2507-q4_K_M",
            supported_features=["chat", "completion", "embeddings", "prompted_tools", "streaming", "structured_output"],
            authentication_required=False,
            local_provider=True,
            installation_extras=None,
            import_path="..providers.ollama_provider"
        ))

        # LMStudio Provider
        self.register_provider(ProviderInfo(
            name="lmstudio",
            display_name="LMStudio",
            provider_class=None,
            description="Local model development and testing platform",
            default_model="qwen/qwen3-4b-2507",
            supported_features=["chat", "completion", "embeddings", "prompted_tools", "streaming", "structured_output"],
            authentication_required=False,
            local_provider=True,
            installation_extras=None,
            import_path="..providers.lmstudio_provider"
        ))

        # oMLX Provider
        self.register_provider(ProviderInfo(
            name="omlx",
            display_name="oMLX",
            provider_class=None,
            description="Apple Silicon MLX server with continuous batching and tiered KV caching",
            default_model="mlx-community/Qwen3-4B-4bit",
            supported_features=["chat", "completion", "embeddings", "prompted_tools", "streaming", "structured_output", "apple_silicon"],
            authentication_required=False,
            local_provider=True,
            installation_extras=None,
            import_path="..providers.omlx_provider"
        ))

        # MLX Provider
        self.register_provider(ProviderInfo(
            name="mlx",
            display_name="MLX",
            provider_class=None,
            description="Apple Silicon optimized local inference",
            default_model="mlx-community/Qwen3-4B-4bit",
            supported_features=["chat", "completion", "prompted_tools", "streaming", "structured_output", "apple_silicon"],
            authentication_required=False,
            local_provider=True,
            installation_extras="apple",
            import_path="..providers.mlx_provider"
        ))

        # HuggingFace Provider
        self.register_provider(ProviderInfo(
            name="huggingface",
            display_name="HuggingFace",
            provider_class=None,
            description="Access to HuggingFace models (transformers and embeddings)",
            default_model="unsloth/Qwen3-4B-Instruct-2507-GGUF",
            supported_features=["chat", "completion", "embeddings", "prompted_tools", "local_models", "structured_output"],
            authentication_required=False,  # Optional for public models
            local_provider=True,
            # Apple silicon -> apple, Linux and Windows x86_64 -> gpu; an Intel Mac or Windows on ARM has no
            # local-engine setting, so the provider is not available there with the
            # three install settings (install_hint says so; never a bare package).
            installation_extras=local_engines_setting(),
            local_engines=True,
            import_path="..providers.huggingface_provider"
        ))

        # vLLM Provider
        self.register_provider(ProviderInfo(
            name="vllm",
            display_name="vLLM",
            provider_class=None,
            description="High-throughput GPU inference with guided decoding, Multi-LoRA, and beam search",
            default_model="Qwen/Qwen3-Coder-30B-A3B-Instruct",
            supported_features=["chat", "completion", "embeddings", "prompted_tools", "streaming",
                               "structured_output", "guided_decoding", "multi_lora", "beam_search"],
            authentication_required=False,  # Optional API key
            local_provider=True,
            installation_extras=None,  # talks to a vLLM server over HTTP
            import_path="..providers.vllm_provider"
        ))

        # OpenAI-Compatible Generic Provider
        self.register_provider(ProviderInfo(
            name="openai-compatible",
            display_name="OpenAI-Compatible",
            provider_class=None,
            description="Generic provider for any OpenAI-compatible API endpoint (llama.cpp, text-generation-webui, LocalAI, etc.)",
            default_model="default",
            supported_features=["chat", "completion", "embeddings", "prompted_tools", "streaming",
                               "structured_output"],
            authentication_required=False,  # Optional API key
            local_provider=True,
            installation_extras=None,  # No extra dependencies
            import_path="..providers.openai_compatible_provider"
        ))

        # OpenRouter Provider
        self.register_provider(ProviderInfo(
            name="openrouter",
            display_name="OpenRouter",
            provider_class=None,
            description="OpenAI-compatible aggregator API (multi-provider routing and unified billing)",
            default_model="openai/gpt-4o-mini",
            supported_features=["chat", "completion", "embeddings", "native_tools", "streaming", "structured_output"],
            authentication_required=True,
            local_provider=False,
            installation_extras=None,
            import_path="..providers.openrouter_provider"
        ))

        # TypeSafe (hosted Jev) and generic System One endpoints: decision models only.
        self.register_provider(ProviderInfo(
            name="typesafe",
            display_name="TypeSafe (Jev)",
            provider_class=None,
            description="TypeSafe's hosted Jev decision model over the System One API (POST /v1/systemone); decisions only, no text generation",
            default_model="jev-latest",
            supported_features=["decision"],
            authentication_required=True,
            local_provider=False,
            installation_extras=None,
            import_path="..providers.typesafe_provider"
        ))
        self.register_provider(ProviderInfo(
            name="systemone",
            display_name="System One-compatible endpoint",
            provider_class=None,
            description="Any server speaking the System One decision API (a self-hosted Kev or Lev process, or another host)",
            default_model="kev-latest",
            supported_features=["decision"],
            authentication_required=False,
            local_provider=False,
            installation_extras=None,
            import_path="..providers.typesafe_provider"
        ))

        # Portkey Provider
        self.register_provider(ProviderInfo(
            name="portkey",
            display_name="Portkey",
            provider_class=None,
            description="OpenAI-compatible AI gateway with header-driven routing and governance",
            default_model="default",
            supported_features=["chat", "completion", "embeddings", "prompted_tools", "streaming",
                               "structured_output"],
            authentication_required=False,  # API key is common, but self-hosted deployments may omit it.
            local_provider=False,
            installation_extras=None,
            import_path="..providers.portkey_provider"
        ))


    def register_provider(self, provider_info: ProviderInfo):
        """Register a provider in the registry."""
        self._providers[provider_info.name] = provider_info
        self._logger.debug(f"Registered provider: {provider_info.name}")

    def _resolve_endpoint_profile(self, provider_name: str):
        """Resolve an explicit endpoint profile id, if provider_name is endpoint:<id>.

        Resolution order (2026-07-26 cross-package fix): the operator's LOCAL
        config always wins (zero behavior change for locally-configured
        profiles); only when the local config misses do we consult the
        host-injected contextvar resolver (see ``endpoint_context``) — the
        channel a host (e.g. AbstractGateway via AbstractRuntime's
        tool-dispatch site) opens around tool execution so a NESTED
        ``create_llm("endpoint:<id>", ...)`` can resolve profiles that live
        in the host's store, not in ``~/.abstractcore``.
        """
        raw = str(provider_name or "").strip()
        if not raw.lower().startswith("endpoint:"):
            return None
        try:
            from ..config import get_config_manager

            profile = get_config_manager().resolve_provider_profile(raw)
        except Exception:
            profile = None
        if profile is not None:
            return profile
        return self._endpoint_profile_from_context_resolver(raw)

    @staticmethod
    def _endpoint_profile_from_context_resolver(spec: str):
        """Resolve ``endpoint:<id>`` through the host-injected contextvar resolver.

        Returns a normalized ``ProviderProfile`` (marked as host-sourced so the
        create path can merge its transport kwargs and attach the resolver to
        the constructed instance), or ``None`` on any miss. A payload the
        resolver DID return but Core cannot use is a labeled ``#FALLBACK``
        warning, never a crash — and warnings/errors must never carry secret
        values (api_key is scrubbed defensively; base_url is fine to name).
        """
        try:
            from .endpoint_context import current_provider_endpoint_profile_resolver

            resolver = current_provider_endpoint_profile_resolver()
        except Exception:
            return None
        if resolver is None:
            return None
        try:
            payload = resolver(spec)
        except Exception as e:
            logger.warning(
                f"#FALLBACK: host-injected endpoint-profile resolver raised for {spec!r} "
                f"({type(e).__name__}); treating as unresolved"
            )
            return None
        if payload is None:
            # Clean miss: the host looked and does not know this profile.
            return None
        if not isinstance(payload, dict):
            logger.warning(
                f"#FALLBACK: host-injected endpoint-profile resolver returned "
                f"{type(payload).__name__} for {spec!r} (expected a dict); treating as unresolved"
            )
            return None

        from dataclasses import fields as dataclass_fields

        from ..config.provider_profiles import ProviderProfile

        data = dict(payload)
        # Gateway private_resolution() carries the family under BOTH "provider"
        # and "provider_family"; accept either spelling.
        if not str(data.get("provider_family") or "").strip() and str(data.get("provider") or "").strip():
            data["provider_family"] = data.get("provider")
        if not str(data.get("provider_family") or "").strip():
            # A payload with no family signal describes nothing constructible;
            # silently defaulting a family here would build a provider the
            # host never named (missing fields are a MISS, never a guess).
            logger.warning(
                f"#FALLBACK: host-injected endpoint-profile payload for {spec!r} carries no "
                "provider_family/provider; treating as unresolved"
            )
            return None
        if not str(data.get("id") or "").strip():
            # Default the profile id from the requested spec so a minimal
            # payload (family + base_url) is usable.
            data["id"] = spec
        allowed_fields = {f.name for f in dataclass_fields(ProviderProfile)}
        filtered = {k: v for k, v in data.items() if k in allowed_fields}
        secret = str(data.get("api_key") or "")
        try:
            profile = ProviderProfile(**filtered)
        except Exception as e:
            # Normalization refusals name fields/values, never secrets — but a
            # weird payload TYPE could echo input, so scrub the key defensively.
            message = str(e)
            if secret and secret in message:
                message = message.replace(secret, "[redacted]")
            logger.warning(
                f"#FALLBACK: host-injected endpoint-profile payload for {spec!r} is not "
                f"usable ({message}); treating as unresolved"
            )
            return None
        if not profile.enabled:
            logger.warning(
                f"#FALLBACK: host-injected endpoint profile {spec!r} is disabled; "
                "treating as unresolved"
            )
            return None
        # Mark the source so create_provider_instance can (a) merge transport
        # kwargs the local config cannot provide for this profile and (b)
        # attach the resolver to the constructed instance for nested/fallback
        # constructions (the BaseProvider setattr-propagation pattern).
        setattr(profile, "_abstractcore_profile_source", "host_resolver")
        setattr(profile, "_abstractcore_host_resolver", resolver)
        logger.debug(
            f"Resolved {spec!r} via host-injected endpoint-profile resolver "
            f"(family={profile.provider_family}, base_url={profile.base_url or '<none>'})"
        )
        return profile

    @staticmethod
    def _host_profile_transport_config(endpoint_profile) -> Dict[str, Any]:
        """Transport/meta config for a HOST-RESOLVED profile, {} otherwise.

        Locally-resolved profiles get their transport kwargs from
        ``ConfigurationManager.get_provider_config(<endpoint spec>)``, which
        knows them; the config manager knows NOTHING about host-resolved
        profiles, so the same key set is derived from the resolved profile
        itself. Mirrors the exact keys + empty-value filter the manager builds
        (config/manager.py::get_provider_config) so both sources feed provider
        construction identically; ``_provider_constructor_kwargs`` strips the
        metadata keys before the constructor sees them.
        """
        if getattr(endpoint_profile, "_abstractcore_profile_source", "local") != "host_resolver":
            return {}
        resolution = endpoint_profile.private_resolution()
        profile_config = {
            "provider_family": resolution.get("provider_family"),
            "base_url": resolution.get("base_url"),
            "api_key": resolution.get("api_key"),
            "allowed_models": resolution.get("allowed_models") or [],
            "virtual_provider": resolution.get("virtual_provider"),
            "provider_profile_id": resolution.get("id"),
        }
        return {k: v for k, v in profile_config.items() if v not in (None, "", [])}

    @staticmethod
    def _unknown_endpoint_suffix(provider_name: str) -> str:
        """Both-sources note for Unknown-provider errors, ONLY when a
        host-injected resolver was present and missed.

        Bare core (no resolver installed) must keep today's error strings
        byte-identical — consumers may pin them — so this returns "" unless
        the spec is endpoint-shaped AND a contextvar resolver is installed.
        """
        raw = str(provider_name or "").strip()
        if not raw.lower().startswith("endpoint:"):
            return ""
        try:
            from .endpoint_context import current_provider_endpoint_profile_resolver

            if current_provider_endpoint_profile_resolver() is None:
                return ""
        except Exception:
            return ""
        return (
            " (endpoint profile not found in the local AbstractCore config and the "
            "host-injected endpoint-profile resolver did not resolve it — the profile "
            "may be unregistered, disabled, or malformed on the host)"
        )

    @staticmethod
    def _provider_constructor_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Remove profile metadata before passing kwargs to provider constructors."""
        blocked = {"allowed_models", "provider_family", "provider_profile_id", "virtual_provider"}
        return {k: v for k, v in dict(kwargs or {}).items() if k not in blocked}

    def _filter_model_list(self, models: List[str], kwargs: Dict[str, Any]) -> List[str]:
        input_capabilities = kwargs.get("input_capabilities")
        output_capabilities = kwargs.get("output_capabilities")
        capability_routes = kwargs.get("capability_routes")
        if not input_capabilities and not output_capabilities and not capability_routes:
            return list(models)
        try:
            from .model_capabilities import filter_models_by_capabilities

            return filter_models_by_capabilities(
                list(models),
                input_capabilities=input_capabilities,
                output_capabilities=output_capabilities,
                capability_routes=capability_routes,
            )
        except Exception:
            return list(models)

    def get_provider_info(self, provider_name: str) -> Optional[ProviderInfo]:
        """Get information about a specific provider."""
        provider_key = str(provider_name or "").strip().lower()
        endpoint_profile = self._resolve_endpoint_profile(provider_key)
        if endpoint_profile is not None:
            family_info = self._providers.get(endpoint_profile.provider_family.lower())
            if family_info is None:
                return None
            return ProviderInfo(
                name=endpoint_profile.virtual_provider_id,
                display_name=endpoint_profile.display_name,
                provider_class=family_info.provider_class,
                description=endpoint_profile.description or family_info.description,
                provider_type=family_info.provider_type,
                default_model=(endpoint_profile.allowed_models[0] if endpoint_profile.allowed_models else family_info.default_model),
                supported_features=list(family_info.supported_features),
                authentication_required=family_info.authentication_required,
                local_provider=family_info.local_provider,
                installation_extras=family_info.installation_extras,
                local_engines=family_info.local_engines,
                import_path=family_info.import_path,
            )
        return self._providers.get(provider_key)

    def endpoint_provider_families(self) -> List[str]:
        """Registered providers an endpoint profile (``endpoint:<id>``) may name as its family.

        Every provider reached over HTTP: the ones the light install covers
        (``installation_extras`` None) and not an in-process engine (MLX,
        local HuggingFace), which has no endpoint to store. Derived from the
        registrations, so a provider added here is a valid profile family
        without a second list to keep in step (the System One providers were
        rejected by a hard-coded list on 2026-11-01). Reads the registrations
        only, never the config (whose profiles are validated against this).
        """
        return sorted(
            name
            for name, info in self._providers.items()
            if info.installation_extras is None and not info.local_engines
        )

    def list_provider_names(self) -> List[str]:
        """Get list of all registered provider names."""
        names = list(self._providers.keys())
        try:
            from ..config import get_config_manager

            existing = {name.lower() for name in names}
            for profile in get_config_manager().list_provider_profiles(include_disabled=False):
                virtual = str(profile.get("virtual_provider") or "").strip()
                if virtual and virtual.lower() not in existing:
                    names.append(virtual)
                    existing.add(virtual.lower())
        except Exception:
            pass
        return names

    def is_provider_available(self, provider_name: str) -> bool:
        """Check if a provider is registered."""
        provider_key = str(provider_name or "").strip().lower()
        return provider_key in self._providers or self._resolve_endpoint_profile(provider_key) is not None

    def get_provider_class(self, provider_name: str):
        """Get the provider class, loading it lazily if needed."""
        endpoint_profile = self._resolve_endpoint_profile(provider_name)
        if endpoint_profile is not None:
            return self.get_provider_class(endpoint_profile.provider_family)

        provider_info = self.get_provider_info(provider_name)
        if not provider_info:
            # Suffix is "" unless a host-injected resolver was present and
            # missed — bare-core error text stays byte-identical.
            from ..exceptions import UnknownProviderError

            raise UnknownProviderError(
                f"Unknown provider: {provider_name}{self._unknown_endpoint_suffix(provider_name)}"
            )

        # Lazy loading of provider class
        if provider_info.provider_class is None:
            provider_info.provider_class = self._load_provider_class(provider_info)

        return provider_info.provider_class

    def _load_provider_class(self, provider_info: ProviderInfo):
        """Dynamically load a provider class."""
        try:
            if provider_info.name == "openai":
                from ..providers.openai_provider import OpenAIProvider
                return OpenAIProvider
            elif provider_info.name == "anthropic":
                from ..providers.anthropic_provider import AnthropicProvider
                return AnthropicProvider
            elif provider_info.name == "ollama":
                from ..providers.ollama_provider import OllamaProvider
                return OllamaProvider
            elif provider_info.name == "lmstudio":
                from ..providers.lmstudio_provider import LMStudioProvider
                return LMStudioProvider
            elif provider_info.name == "omlx":
                from ..providers.omlx_provider import OMLXProvider
                return OMLXProvider
            elif provider_info.name == "mlx":
                from ..providers.mlx_provider import MLXProvider
                return MLXProvider
            elif provider_info.name == "huggingface":
                from ..providers.huggingface_provider import HuggingFaceProvider
                return HuggingFaceProvider
            elif provider_info.name == "vllm":
                from ..providers.vllm_provider import VLLMProvider
                return VLLMProvider
            elif provider_info.name == "openai-compatible":
                from ..providers.openai_compatible_provider import OpenAICompatibleProvider
                return OpenAICompatibleProvider
            elif provider_info.name == "openrouter":
                from ..providers.openrouter_provider import OpenRouterProvider
                return OpenRouterProvider
            elif provider_info.name == "portkey":
                from ..providers.portkey_provider import PortkeyProvider
                return PortkeyProvider
            elif provider_info.name == "typesafe":
                from ..providers.typesafe_provider import TypeSafeProvider
                return TypeSafeProvider
            elif provider_info.name == "systemone":
                from ..providers.typesafe_provider import SystemOneProvider
                return SystemOneProvider
            else:
                raise ImportError(f"No import logic for provider: {provider_info.name}")
        except ImportError as e:
            self._logger.warning(f"Failed to load provider {provider_info.name}: {e}")
            raise ImportError(
                f"{provider_info.display_name} dependencies not installed. "
                f"{provider_info.install_hint()}"
            ) from e

    def get_available_models(self, provider_name: str, **kwargs) -> List[str]:
        """
        Get available models for a specific provider.

        Args:
            provider_name: Name of the provider
            **kwargs: Provider-specific parameters including:
                - api_key: API key for authentication (if required)
                - base_url: Base URL for API endpoint (if applicable)
                - input_capabilities: List of ModelInputCapability enums to filter by input capability
                - output_capabilities: List of ModelOutputCapability enums to filter by output capability

        Returns:
            List of available model names, optionally filtered by capabilities
        """
        try:
            raise_on_error = bool(kwargs.get("raise_on_error", False))
            provider_name_norm = str(provider_name or "").strip().lower()
            endpoint_profile = self._resolve_endpoint_profile(provider_name_norm)
            endpoint_provider_name = provider_name_norm

            if endpoint_profile is not None:
                if endpoint_profile.allowed_models and not bool(kwargs.get("force_live_discovery", False)):
                    return self._filter_model_list(endpoint_profile.allowed_models, kwargs)
                provider_name_norm = endpoint_profile.provider_family.lower()

            # Merge in runtime provider configuration (configured via `configure_provider`).
            # Explicit kwargs always win.
            merged_kwargs = dict(kwargs)
            try:
                from ..config import get_provider_config

                runtime_config = get_provider_config(provider_name_norm)
                if endpoint_profile is not None:
                    endpoint_config = get_provider_config(endpoint_provider_name)
                    host_config = self._host_profile_transport_config(endpoint_profile)
                    if host_config:
                        # Live discovery for a host-resolved profile must probe
                        # the PROFILE's transport, not the family default.
                        endpoint_config = {**host_config, **endpoint_config}
                    runtime_config = {**runtime_config, **endpoint_config}
                if isinstance(runtime_config, dict) and runtime_config:
                    merged_kwargs = {**runtime_config, **merged_kwargs}
            except Exception:
                pass
            constructor_kwargs = self._provider_constructor_kwargs(merged_kwargs)

            base_url_override = constructor_kwargs.get("base_url")

            # Avoid probing generic OpenAI-compatible endpoints unless explicitly configured.
            # (Default ports like :8080/:8000 are often wrong in real setups.)
            if provider_name_norm == "openai-compatible" and not (
                isinstance(base_url_override, str) and base_url_override.strip()
            ):
                if not self._has_configured_base_url(provider_name_norm, env_var="OPENAI_BASE_URL"):
                    if raise_on_error:
                        raise ValueError(
                            "openai-compatible base_url is not configured. Set OPENAI_BASE_URL "
                            "or pass base_url=... for model discovery."
                        )
                    return []
            if provider_name_norm == "vllm" and not (isinstance(base_url_override, str) and base_url_override.strip()):
                if not self._has_configured_base_url(provider_name_norm, env_var="VLLM_BASE_URL"):
                    if raise_on_error:
                        raise ValueError(
                            "vllm base_url is not configured. Set VLLM_BASE_URL or pass base_url=... for model discovery."
                        )
                    return []

            provider_class = self.get_provider_class(provider_name_norm)

            # Handle providers that need instance for model listing
            if provider_name_norm in ["anthropic", "ollama", "lmstudio", "omlx", "openai-compatible", "openrouter", "portkey", "vllm"]:
                provider_info = self.get_provider_info(provider_name_norm)
                model_for_listing = provider_info.default_model
                try:
                    from .openai_compatible_provider import OpenAICompatibleProvider

                    if isinstance(provider_class, type) and issubclass(provider_class, OpenAICompatibleProvider):
                        # Skip model validation for discovery; list_available_models does not require a live model.
                        model_for_listing = "default"
                except Exception:
                    pass
                # Create minimal instance for API access
                instance = provider_class(model=model_for_listing, **constructor_kwargs)
                return instance.list_available_models(**constructor_kwargs)
            else:
                # Handle providers with static method or class method
                try:
                    # First try as static/class method
                    return provider_class.list_available_models(**constructor_kwargs)
                except TypeError:
                    # If that fails (method needs 'self'), create temporary instance
                    provider_info = self.get_provider_info(provider_name_norm)
                    instance = provider_class(model=provider_info.default_model, **constructor_kwargs)
                    return instance.list_available_models(**constructor_kwargs)

        except Exception as e:
            if bool(kwargs.get("raise_on_error", False)):
                raise
            self._logger.debug(f"Failed to get models from provider {provider_name}: {e}")
            return []

    def get_provider_status(self, provider_name: str) -> Dict[str, Any]:
        """
        Get detailed status information for a provider.

        Returns provider information including availability, model count, etc.
        This is used by the server /providers endpoint.
        """
        provider_info = self.get_provider_info(provider_name)
        if not provider_info:
            return {
                "name": provider_name,
                "status": "unknown",
                "error": "Provider not registered"
            }

        try:
            # Try to get models to test availability
            models = self.get_available_models(provider_name)

            return {
                "name": provider_info.name,
                "display_name": provider_info.display_name,
                "type": provider_info.provider_type,
                "model_count": len(models),
                "status": "available" if models else "no_models",
                "description": provider_info.description,
                "local_provider": provider_info.local_provider,
                "authentication_required": provider_info.authentication_required,
                "supported_features": provider_info.supported_features,
                "installation_extras": provider_info.installation_extras,
                "models": models
            }
        except Exception as e:
            return {
                "name": provider_info.name,
                "display_name": provider_info.display_name,
                "type": provider_info.provider_type,
                "model_count": 0,
                "status": "error",
                "description": provider_info.description,
                "error": str(e),
                "local_provider": provider_info.local_provider,
                "authentication_required": provider_info.authentication_required,
                "supported_features": provider_info.supported_features,
                "installation_extras": provider_info.installation_extras
            }

    def get_all_providers_status(self) -> List[Dict[str, Any]]:
        """Get status information for all registered providers.

        Providers are probed CONCURRENTLY. Each `get_provider_status` call is
        an independent round trip to a different host, and none of them reads
        another's answer, so probing them one after another made this cost the
        SUM of the probes instead of the slowest one. Measured with two
        configured provider hosts black-holed: 14.40s, of which two serial
        5.00s connects on a single thread -- and this is the fan-out behind
        `/discovery/providers?include_models=true`, a picker route.

        Order is preserved: `map` yields results positionally, so the returned
        list matches `list_provider_names()` exactly as the comprehension did.
        A provider that fails still returns its own status dict -- the
        per-provider try/except lives inside `get_provider_status`, unchanged.

        Safe to thread: `get_provider_status` builds a FRESH provider instance
        per call and shares nothing mutable between distinct provider names.
        The registry's only write is the idempotent lazy
        `provider_info.provider_class` assignment, which is per-provider and
        guarded underneath by the import lock; the config-manager singleton is
        warmed on THIS thread by `list_provider_names()` before any worker runs.
        """
        provider_names = list(self.list_provider_names())
        if len(provider_names) < 2:
            return [self.get_provider_status(name) for name in provider_names]

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(
            max_workers=min(len(provider_names), _PROVIDER_STATUS_MAX_WORKERS),
            thread_name_prefix="provider-status",
        ) as pool:
            return list(pool.map(self.get_provider_status, provider_names))

    def get_providers_with_models(self, include_models: bool = True) -> List[Dict[str, Any]]:
        """
        Get only providers that have available models.

        Args:
            include_models: If True, include actual model lists (slower).
                           If False, return metadata only (much faster). Default: True.
        """
        if include_models:
            # Original behavior - get full status including model lists
            all_providers = self.get_all_providers_status()
            return [
                provider for provider in all_providers
                if provider.get("status") == "available" and provider.get("model_count", 0) > 0
            ]
        else:
            # Fast path - get all provider metadata without model enumeration
            # Note: We return all providers since we can't quickly determine which have models
            return self.get_providers_metadata_only()

    def get_providers_metadata_only(self) -> List[Dict[str, Any]]:
        """
        Get provider metadata without enumerating models (fast path).

        This method returns provider information without making API calls
        or scanning for models, making it extremely fast for UI discovery.
        """
        providers_metadata = []

        for provider_name in self.list_provider_names():
            provider_info = self.get_provider_info(provider_name)
            if not provider_info:
                continue

            # Basic availability check without model enumeration
            try:
                provider_class = self.get_provider_class(provider_name)
                status = "available"  # Assume available if class can be imported
            except Exception:
                status = "error"

            metadata = {
                "name": provider_info.name,
                "display_name": provider_info.display_name,
                "type": provider_info.provider_type,
                "model_count": "unknown",  # Don't enumerate models
                "status": status,
                "description": provider_info.description,
                "local_provider": provider_info.local_provider,
                "authentication_required": provider_info.authentication_required,
                "supported_features": provider_info.supported_features,
                "installation_extras": provider_info.installation_extras,
                "models": []  # Empty list for fast response
            }

            providers_metadata.append(metadata)

        return providers_metadata

    def create_provider_instance(self, provider_name: str, model: Optional[str] = None, **kwargs):
        """
        Create a provider instance using the registry.

        This is used by the factory to create provider instances.
        """
        from ..config import get_provider_config

        _preimport_llama_cpp_for_macos()

        requested_provider = str(provider_name or "").strip()
        endpoint_profile = self._resolve_endpoint_profile(requested_provider)
        provider_lookup_name = endpoint_profile.provider_family if endpoint_profile is not None else requested_provider

        provider_info = self.get_provider_info(provider_lookup_name)
        if not provider_info:
            available_providers = ", ".join(self.list_provider_names())
            # Suffix is "" unless a host-injected resolver was present and
            # missed — bare-core error text stays byte-identical.
            from ..exceptions import UnknownProviderError

            raise UnknownProviderError(
                f"Unknown provider: {provider_name}{self._unknown_endpoint_suffix(provider_name)}. "
                f"Available providers: {available_providers}"
            )

        provider_class = self.get_provider_class(provider_lookup_name)
        model = model or provider_info.default_model

        # Get runtime config for this provider. Endpoint profile config wins over
        # family defaults, while explicit kwargs still win over everything.
        runtime_config = get_provider_config(provider_lookup_name)
        if endpoint_profile is not None:
            endpoint_config = get_provider_config(requested_provider)
            host_config = self._host_profile_transport_config(endpoint_profile)
            if host_config:
                # Host-resolved profile fields sit UNDER any explicit
                # endpoint-key runtime overrides, OVER family defaults — the
                # same precedence local profiles get through the config manager.
                endpoint_config = {**host_config, **endpoint_config}
            runtime_config = {**runtime_config, **endpoint_config}

        # Merge: runtime_config < kwargs (user kwargs take precedence)
        merged_kwargs = {**runtime_config, **kwargs}

        # Prompt caching at construction (agency-parity 0221): an INSTANCE-PER-SESSION
        # convenience — sets the instance-default cache key so every generate() on this
        # instance is cached without threading a per-call kwarg (explicit per-call
        # `prompt_cache_key` values still win, including explicit None to disable).
        # Deliberately NOT for pooled/shared instances (one instance serving many
        # sessions/tenants): pooling factories must not pass it.
        prompt_cache_key = merged_kwargs.pop("prompt_cache_key", None)

        constructor_kwargs = self._provider_constructor_kwargs(merged_kwargs)

        try:
            instance = provider_class(model=model, **constructor_kwargs)
            if endpoint_profile is not None:
                setattr(instance, "_abstractcore_virtual_provider", endpoint_profile.virtual_provider_id)
                setattr(instance, "_abstractcore_provider_profile_id", endpoint_profile.id)
                setattr(instance, "_abstractcore_provider_family", endpoint_profile.provider_family)
                setattr(instance, "_abstractcore_provider_profile", endpoint_profile.public_dict())
                host_resolver = getattr(endpoint_profile, "_abstractcore_host_resolver", None)
                if callable(host_resolver):
                    # Contextvar-hit constructions inherit the resolver on the
                    # INSTANCE (the BaseProvider setattr-propagation pattern),
                    # so nested/fallback constructions this instance performs
                    # can resolve host profiles even outside the contextvar
                    # scope. Never rides model-writable surfaces.
                    try:
                        setattr(instance, "resolve_provider_endpoint_profile", host_resolver)
                    except Exception:
                        pass
            if isinstance(prompt_cache_key, str) and prompt_cache_key.strip():
                self._apply_construction_prompt_cache_key(instance, prompt_cache_key.strip())
            return instance
        except ImportError as e:
            # Re-raise import errors with a helpful message, WITHOUT discarding the
            # original. A provider constructor raises ImportError for causes the extras
            # hint does not cover — a 4-bit load needing `bitsandbytes`, say — and
            # replacing that text with "install abstractcore[apple]" sends the
            # caller to a remedy that does not fix their problem and hides the one that
            # would. `from e` preserves the chain for a traceback, but the message a
            # caller reads (and logs) is this one, so the real cause belongs in it.
            if provider_info.installation_extras or provider_info.local_engines:
                raise ImportError(
                    f"{provider_info.display_name} provider could not be constructed: {e}\n"
                    f"If a core dependency is missing: "
                    f"{provider_info.install_hint()} — "
                    f"but read the underlying error above first; it names what actually failed."
                ) from e
            else:
                raise ImportError(
                    f"{provider_info.display_name} provider not available: {e}"
                ) from e

    @staticmethod
    def _apply_construction_prompt_cache_key(instance: Any, key: str) -> None:
        """Best-effort: set the instance-default prompt cache key at construction.

        Uses the public `prompt_cache_set` surface when the provider supports it (local
        control planes allocate a backend cache slot); for providers that support caching
        but not the `set` operation, falls back to the default-key slot directly (it is
        consumed by `_apply_default_prompt_cache_key` only when `supports_prompt_cache()`).
        Providers with no caching support degrade with a #FALLBACK warning — construction
        must never fail because caching is unavailable.
        """
        try:
            supports = bool(instance.supports_prompt_cache())
        except Exception:
            supports = False
        if not supports:
            try:
                if hasattr(instance, "logger"):
                    instance.logger.warning(
                        "#FALLBACK: prompt_cache_key was requested at construction but this "
                        "provider/model does not support prompt caching; continuing uncached"
                    )
            except Exception:
                pass
            return
        try:
            instance.prompt_cache_set(key, make_default=True)
            return
        except Exception:
            pass
        try:
            instance._default_prompt_cache_key = key
        except Exception:
            pass


# Global registry instance
_registry = None


def get_provider_registry() -> ProviderRegistry:
    """Get the global provider registry instance."""
    global _registry
    if _registry is None:
        _registry = ProviderRegistry()
    return _registry


# Convenience functions for external use
def list_available_providers() -> List[str]:
    """Get list of all available provider names."""
    return get_provider_registry().list_provider_names()


def get_provider_info(provider_name: str) -> Optional[ProviderInfo]:
    """Get information about a specific provider."""
    return get_provider_registry().get_provider_info(provider_name)


def is_provider_available(provider_name: str) -> bool:
    """Check if a provider is available."""
    return get_provider_registry().is_provider_available(provider_name)


def get_all_providers_with_models(include_models: bool = True) -> List[Dict[str, Any]]:
    """
    Get comprehensive information about all providers with available models.

    This is the main function that should be used throughout AbstractCore
    for provider discovery and information. It replaces the manual provider
    lists in factory.py and server/app.py.

    Args:
        include_models: If True, include actual model lists (slower). 
                       If False, return metadata only (much faster). Default: True.

    Returns:
        List of provider dictionaries with comprehensive metadata including:
        - name, display_name, type, description
        - model_count, status, supported_features
        - local_provider, authentication_required
        - installation_extras, sample models (if include_models=True)
    """
    return get_provider_registry().get_providers_with_models(include_models=include_models)


def get_all_providers_status() -> List[Dict[str, Any]]:
    """
    Get status information for all registered providers.

    This includes providers that may not have models available,
    useful for debugging and comprehensive provider listing.
    """
    return get_provider_registry().get_all_providers_status()


def create_provider(provider_name: str, model: Optional[str] = None, **kwargs):
    """
    Create a provider instance using the centralized registry.

    This replaces the factory logic and provides better error messages.
    """
    return get_provider_registry().create_provider_instance(provider_name, model, **kwargs)


def get_available_models_for_provider(provider_name: str, **kwargs) -> List[str]:
    """
    Get available models for a specific provider.

    Args:
        provider_name: Name of the provider
        **kwargs: Provider-specific parameters including:
            - api_key: API key for authentication (if required)
            - base_url: Base URL for API endpoint (if applicable)
            - input_capabilities: List of ModelInputCapability enums to filter by input capability
            - output_capabilities: List of ModelOutputCapability enums to filter by output capability

    Returns:
        List of available model names, optionally filtered by capabilities
    """
    return get_provider_registry().get_available_models(provider_name, **kwargs)
