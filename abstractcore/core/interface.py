"""
Core interface for LLM providers.
"""

from abc import ABC, abstractmethod
from typing import Mapping, List, Dict, Any, Optional, Union, Iterator, TYPE_CHECKING
from .types import GenerateResponse, Message

if TYPE_CHECKING:
    from ..media.types import MediaContent

# Sentinel: the caller did NOT specify an output-token cap. Distinguishing
# "unspecified" from the historical 2048 default lets providers use the model's
# FULL output capability by default instead of silently imposing the registry
# cap (ADR 0001 no-silent-degradation + use-full-capability). We keep the
# public attribute an int for backward compatibility; only the explicitness is
# tracked separately.
_MAX_OUTPUT_TOKENS_UNSET = object()


class AbstractCoreInterface(ABC):
    """
    Abstract base class for all LLM providers.

    AbstractCore Token Parameter Vocabulary (Unified Standard):
    =========================================================

    • max_tokens: Total context window budget (input + output combined) - YOUR BUDGET
    • max_output_tokens: Maximum tokens reserved for generation - RESERVE FOR OUTPUT
    • max_input_tokens: Maximum tokens allowed for input/prompt - AUTO-CALCULATED OR EXPLICIT

    Key Constraint: max_input_tokens + max_output_tokens ≤ max_tokens

    Configuration Strategies:
    ========================

    Strategy 1: Budget + Output Reserve (Recommended)
    -------------------------------------------------
    Specify total budget and how much to reserve for output:

        llm = create_llm(
            provider="openai",
            model="gpt-4o",
            max_tokens=8000,           # Total budget
            max_output_tokens=2000     # Reserve for output
            # max_input_tokens=6000    # Auto-calculated
        )

    Strategy 2: Explicit Input + Output (Advanced)
    ----------------------------------------------
    Explicitly specify input and output limits:

        llm = create_llm(
            provider="anthropic",
            model="claude-3.5-sonnet",
            max_input_tokens=6000,     # Explicit input limit
            max_output_tokens=2000     # Explicit output limit
            # max_tokens=8000          # Auto-calculated
        )

    Helper Methods:
    ==============

    • llm.get_token_configuration_summary() - View current setup
    • llm.validate_token_constraints() - Get warnings/suggestions
    • llm.calculate_token_budget(text, desired_output) - Estimate needed max_tokens
    • llm.estimate_tokens(text) - Rough token count estimation

    Provider Abstraction:
    ===================
    AbstractCore handles provider-specific parameter mapping internally:
    • OpenAI: max_tokens → max_completion_tokens (o1 models) or max_tokens (others)
    • Anthropic: max_output_tokens → max_tokens (output-focused API)
    • Google: max_output_tokens → max_output_tokens (direct mapping)
    • HuggingFace: max_tokens → n_ctx (context), max_output_tokens → max_tokens (output)

    This abstraction ensures your code works across all providers with consistent naming.
    """

    def __init__(self, model: str,
                 max_tokens: Optional[int] = None,
                 max_input_tokens: Optional[int] = None,
                 max_output_tokens: Any = _MAX_OUTPUT_TOKENS_UNSET,
                 temperature: float = 0.7,
                 seed: Optional[int] = -1,
                 debug: bool = False,
                 **kwargs):
        self.model = model
        self.config = kwargs
        self._capability_registry = None

        # Unified token parameters.
        # `_max_output_tokens_explicit` records whether the CALLER chose the
        # output cap. When they didn't, providers whose API allows it use the
        # model's full output capability rather than the 2048/registry default
        # (no silent budget). The public attribute stays an int (2048 default)
        # so existing readers are unaffected.
        self.max_tokens = max_tokens
        self.max_input_tokens = max_input_tokens
        if max_output_tokens is _MAX_OUTPUT_TOKENS_UNSET or max_output_tokens is None:
            self.max_output_tokens = 2048
            self._max_output_tokens_explicit = False
        else:
            self.max_output_tokens = max_output_tokens
            self._max_output_tokens_explicit = True

        # Unified generation parameters
        self.temperature = temperature
        # Default seed policy: -1 means "random" (do not forward a provider seed).
        # Accept None for backward compatibility and normalize it to -1.
        self.seed = -1 if seed is None else seed

        self.debug = debug

        # F5 (2026-07-15): opt-in "this endpoint REQUIRES an output-token bound"
        # for arbitrary base_url OpenAI-compatible servers whose omit-default
        # truncates (TGI defaults to ~100 tokens on absent max_tokens). Consumed
        # by `_requires_output_cap()`. Accepted as a constructor kwarg or an
        # endpoint-profile field; anything non-bool leaves the provider default.
        rc = kwargs.get("requires_output_cap")
        self._requires_output_cap_override = rc if isinstance(rc, bool) else None

        # Validate token parameters
        self._validate_token_parameters()

    @property
    def capabilities(self):
        """Capability registry (voice/audio/vision/music/scene3d plugins).

        Lazily created to avoid importing plugin machinery during `import abstractcore`.
        """
        if self._capability_registry is None:
            explicit_prefs = None
            try:
                explicit_prefs = self.config.get("capabilities_preferred_backends")
            except Exception:
                explicit_prefs = None

            merged_prefs: Dict[str, str] = {}
            # Where each preference came from, named in the registry's error when
            # it selects no registered backend (it never falls back to another).
            pref_sources: Dict[str, str] = {}

            # Global config (config-manager) — lowest precedence. Set only by the
            # user (`abstractcore config --set-stt-backend-id`); unset by default.
            try:
                from ..config.manager import get_config_manager

                stt_backend_id = getattr(getattr(get_config_manager().config, "audio", None), "stt_backend_id", None)
            except Exception:
                stt_backend_id = None
            if isinstance(stt_backend_id, str) and stt_backend_id.strip():
                merged_prefs["audio"] = stt_backend_id.strip()
                pref_sources["audio"] = "the AbstractCore config (audio.stt_backend_id)"

            # Convenience per-instance config (e.g. create_llm(..., music_backend="diffusers")).
            # A full plugin backend id or a short backend name: passed as written,
            # and the registry resolves it against the REGISTERED music backends
            # (`minimax-music3` -> `abstractmusic:minimax-music3`) or raises.
            try:
                mb = self.config.get("music_backend")
            except Exception:
                mb = None
            if isinstance(mb, str) and mb.strip():
                merged_prefs["music"] = mb.strip()
                pref_sources["music"] = "music_backend"
            elif mb is not None and mb != "":
                # Ignoring it would let the default backend serve a host that named another.
                from ..capabilities.backend_selectors import NAMED_BY_HOST, BackendSelectorError

                raise BackendSelectorError(
                    capability="music", selector=repr(mb), named_by=NAMED_BY_HOST, named_by_source="music_backend",
                    message=f"music_backend must be a backend id or short name (a non-blank string), got {type(mb).__name__} {mb!r}.",
                )

            # A configured music model with no stated backend selects the ONE
            # registered backend that declares it (`select_backend_id`); a model
            # no backend declares, or several do, is an error, never the
            # highest-priority backend. A stated backend preference wins, and
            # the backend itself then refuses a model it does not run.
            try:
                mm = self.config.get("music_model_id")
            except Exception:
                mm = None
            preferred_models: Dict[str, str] = {}
            if isinstance(mm, str) and mm.strip():
                preferred_models["music"] = mm.strip()
            elif mm is not None and not isinstance(mm, str):
                from ..capabilities.backend_selectors import NAMED_BY_HOST, ModelSelectorError

                raise ModelSelectorError(
                    capability="music", model=repr(mm), named_by=NAMED_BY_HOST, named_by_source="music_model_id",
                    message=f"music_model_id must be a model id (a string), got {type(mm).__name__} {mm!r}.",
                )

            # Per-instance explicit preferences — highest precedence. Passed as written: the
            # registry refuses an unknown capability key ("Music") and a non-string value by
            # name; None or "" means "no preference" for that capability.
            if explicit_prefs is not None and not isinstance(explicit_prefs, Mapping):
                from ..capabilities.backend_selectors import NAMED_BY_HOST, BackendSelectorError

                raise BackendSelectorError(
                    capability="unknown", selector=repr(explicit_prefs), named_by=NAMED_BY_HOST,
                    named_by_source="capabilities_preferred_backends",
                    message=(
                        "capabilities_preferred_backends must be a mapping {capability: backend}, "
                        f"got {type(explicit_prefs).__name__}."
                    ),
                )
            for k, v in dict(explicit_prefs or {}).items():
                if v is None or v == "":
                    continue
                merged_prefs[k] = v
                pref_sources[k] = f"capabilities_preferred_backends[{k!r}]"

            self._seed_host_voice_credentials()

            from ..capabilities.registry import CapabilityRegistry

            self._capability_registry = CapabilityRegistry(
                self,
                preferred_backends=merged_prefs or None,
                preferred_backend_sources=pref_sources or None,
                preferred_models=preferred_models or None,
                preferred_model_sources={"music": "music_model_id"} if preferred_models else None,
            )
            self._canonicalize_music_preference()
        return self._capability_registry

    def _canonicalize_music_preference(self) -> None:
        """Write the registered id the registry resolved the host's music preference to
        (`CapabilityRegistry._canonicalize_preferences`) back into this instance's own
        config keys (`music_backend`, `capabilities_preferred_backends['music']`), which
        AbstractMusic <= 0.2.1 reads itself. A preference that selects nothing is left
        as written: the registry refuses it by name."""
        registry = self._capability_registry
        resolved = registry.preferred_backend_id("music") if registry is not None else None
        config = getattr(self, "config", None)
        if not resolved or not isinstance(config, dict):
            return
        if isinstance(config.get("music_backend"), str) and config["music_backend"].strip():
            config["music_backend"] = resolved
        prefs = config.get("capabilities_preferred_backends")
        if isinstance(prefs, Mapping) and isinstance(prefs.get("music"), str) and prefs["music"].strip():
            config["capabilities_preferred_backends"] = {**dict(prefs), "music": resolved}

    def _seed_host_voice_credentials(self) -> None:
        """Hand the OpenAI key saved in AbstractCore's config to the voice plugin.

        AbstractVoice reads `voice_openai_api_key` from the host's plugin config
        (never an env var). The key comes from the config file this instance
        was created for (`_abstractcore_config_file`: the gateway's core config
        when the runtime creates it), else the global config. A value passed to
        `create_llm(..., voice_openai_api_key=...)` wins; with no key configured
        nothing is set and AbstractVoice keeps its own `OPENAI_API_KEY` fallback.
        """

        if not isinstance(self.config, dict) or str(self.config.get("voice_openai_api_key") or "").strip():
            return
        config_file = self.config.get("_abstractcore_config_file")
        try:
            if isinstance(config_file, str) and config_file.strip():
                from ..config.manager import ConfigurationManager

                manager = ConfigurationManager(config_file=config_file.strip(), apply_env=False)
            else:
                from ..config.manager import get_config_manager

                manager = get_config_manager()
            key = str(manager.config.api_keys.openai or "").strip()
        except Exception:
            # An unreadable config degrades like the global defaults read
            # above (lowest precedence, skipped): AbstractVoice then keeps its
            # own OPENAI_API_KEY fallback, exactly as with no key saved.
            return
        if key:
            self.config["voice_openai_api_key"] = key

    @property
    def capability_host_context(self):
        """Narrow host services exposed to optional capability plugins."""
        return self.capabilities.host_context

    @property
    def voice(self):
        return self.capabilities.voice

    @property
    def audio(self):
        return self.capabilities.audio

    @property
    def vision(self):
        return self.capabilities.vision

    @property
    def music(self):
        return self.capabilities.music

    @property
    def scene3d(self):
        return self.capabilities.scene3d

    @property
    def camera(self):
        # camera (seat: camera; owner review: core — commons c3168)
        return self.capabilities.camera

    def generate_with_outputs(
        self,
        prompt: str,
        *,
        outputs: Optional[Dict[str, Any]] = None,
        artifact_store: Optional[Any] = None,
        **kwargs,
    ):
        """Convenience wrapper: run `generate()` then optional deterministic capability calls.

        This intentionally does *not* change `generate()` semantics.

        `outputs` is a small, explicit contract (v0):
        - {"tts": {...}}: calls `core.voice.tts(...)` after text generation.
          - default text source is the LLM response content.
        - {"t2i": {...}}: calls `core.vision.t2i(...)` after text generation.
          - default prompt source is the LLM response content.
        - {"t2m": {...}}: calls `core.music.t2m(...)` after text generation.
          - default prompt source is the LLM response content.
        - {"t23d": {...}}: calls `core.scene3d.t23d(...)` after text generation.
          - default prompt source is the LLM response content.

        If `artifact_store` is provided, it is passed through to capability calls.
        """
        from ..capabilities.types import GenerateWithOutputsResult

        stream = bool(kwargs.get("stream", False))
        if stream:
            raise ValueError("generate_with_outputs does not support stream=True (v0)")

        resp = self.generate(prompt, **kwargs)
        out: Dict[str, Any] = {}

        cfg = outputs if isinstance(outputs, dict) else {}
        if cfg.get("tts"):
            tts_cfg = cfg.get("tts")
            tts_cfg = tts_cfg if isinstance(tts_cfg, dict) else {}
            text = tts_cfg.get("text")
            if text is None:
                text = getattr(resp, "content", "") or ""
            out["tts"] = self.voice.tts(
                str(text),
                voice=tts_cfg.get("voice"),
                format=str(tts_cfg.get("format") or "wav"),
                artifact_store=artifact_store,
                run_id=tts_cfg.get("run_id"),
                tags=tts_cfg.get("tags"),
                metadata=tts_cfg.get("metadata"),
            )

        if cfg.get("t2i"):
            t2i_cfg = cfg.get("t2i")
            t2i_cfg = t2i_cfg if isinstance(t2i_cfg, dict) else {}
            img_prompt = t2i_cfg.get("prompt")
            if img_prompt is None:
                img_prompt = getattr(resp, "content", "") or ""
            out["t2i"] = self.vision.t2i(
                str(img_prompt),
                artifact_store=artifact_store,
                run_id=t2i_cfg.get("run_id"),
                tags=t2i_cfg.get("tags"),
                metadata=t2i_cfg.get("metadata"),
                **{k: v for k, v in t2i_cfg.items() if k not in {"prompt", "run_id", "tags", "metadata"}},
            )

        if cfg.get("t2m"):
            t2m_cfg = cfg.get("t2m")
            t2m_cfg = t2m_cfg if isinstance(t2m_cfg, dict) else {}
            music_prompt = t2m_cfg.get("prompt")
            if music_prompt is None:
                music_prompt = getattr(resp, "content", "") or ""
            out["t2m"] = self.music.t2m(
                str(music_prompt),
                lyrics=t2m_cfg.get("lyrics"),
                format=str(t2m_cfg.get("format") or "wav"),
                artifact_store=artifact_store,
                run_id=t2m_cfg.get("run_id"),
                tags=t2m_cfg.get("tags"),
                metadata=t2m_cfg.get("metadata"),
                **{
                    k: v
                    for k, v in t2m_cfg.items()
                    if k not in {"prompt", "lyrics", "format", "run_id", "tags", "metadata"}
                },
            )

        if cfg.get("t23d"):
            t23d_cfg = cfg.get("t23d")
            t23d_cfg = t23d_cfg if isinstance(t23d_cfg, dict) else {}
            scene_prompt = t23d_cfg.get("prompt")
            if scene_prompt is None:
                scene_prompt = getattr(resp, "content", "") or ""
            out["t23d"] = self.scene3d.t23d(
                str(scene_prompt),
                format=str(t23d_cfg.get("format") or "glb"),
                artifact_store=artifact_store,
                run_id=t23d_cfg.get("run_id"),
                tags=t23d_cfg.get("tags"),
                metadata=t23d_cfg.get("metadata"),
                **{
                    k: v
                    for k, v in t23d_cfg.items()
                    if k not in {"prompt", "format", "run_id", "tags", "metadata"}
                },
            )

        return GenerateWithOutputsResult(response=resp, outputs=out)

    # Unified generation parameter accessors (provider-agnostic)
    def get_temperature(self) -> float:
        return float(self.temperature)

    def set_temperature(self, temperature: float) -> None:
        self.temperature = float(temperature)

    def get_seed(self) -> int:
        try:
            return int(self.seed)  # type: ignore[arg-type]
        except Exception:
            return -1

    def set_seed(self, seed: Optional[int]) -> None:
        # Normalize: None or negative -> -1 (random)
        if seed is None:
            self.seed = -1
            return
        try:
            seed_i = int(seed)
        except Exception:
            self.seed = -1
            return
        self.seed = seed_i if seed_i >= 0 else -1

    @abstractmethod
    def generate(self,
                prompt: str = "",
                messages: Optional[List[Dict[str, str]]] = None,
                system_prompt: Optional[str] = None,
                tools: Optional[List[Dict[str, Any]]] = None,
                media: Optional[List[Union[str, Dict[str, Any], 'MediaContent']]] = None,
                stream: bool = False,
                thinking: Optional[Union[bool, str]] = None,
                **kwargs) -> Union[GenerateResponse, Iterator[GenerateResponse]]:
        """
        Generate response from the LLM.

        Args:
            prompt: The input prompt
            messages: Optional conversation history
            system_prompt: Optional system prompt
            tools: Optional list of available tools
            media: Optional list of media files (file paths, MediaContent objects, or dicts)
            stream: Whether to stream the response
            thinking: Unified thinking/reasoning control (best-effort across providers/models)
            **kwargs: Additional provider-specific parameters. AbstractCore consumes
                output=... for opt-in multimodal generation before provider calls.
                Examples: output="image", output="voice", output=[{"modality": "text"}, {"modality": "voice"}].

        Returns:
            GenerateResponse or iterator of GenerateResponse for streaming. When output=... requests
            non-text modalities, returns MultimodalGenerateResponse.
        """
        pass

    @abstractmethod
    def get_capabilities(self) -> List[str]:
        """Get list of capabilities supported by this provider"""
        pass

    @abstractmethod
    def unload_model(self, model_name: str) -> None:
        """Unload/cleanup resources for a specific model (best-effort)."""
        pass

    def get_model_residency(self, *, task: str = "text_generation", model: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Return provider-owned residency truth when this provider can verify it.

        The default is intentionally unknown. Callers must not infer loaded state from provider
        construction, model configuration, available-model catalogs, or endpoint shape.
        """
        _ = kwargs
        model_s = str(model or self.model or "").strip() or None
        provider_s = getattr(self, "provider", None)
        provider_s = str(provider_s).strip().lower() if isinstance(provider_s, str) and provider_s.strip() else None
        return {
            "task": str(task or "text_generation").strip() or "text_generation",
            "provider": provider_s,
            "model": model_s,
            "provider_residency_verified": False,
            "provider_resident": None,
            "loaded": False,
            "state": "provider_residency_unknown",
            "source": "abstractcore.provider",
            "warnings": ["Provider does not expose verified model residency."],
        }

    def validate_config(self) -> bool:
        """Validate provider configuration"""
        return True


    def _validate_token_parameters(self):
        """Validate token parameter constraints"""
        if self.max_tokens is not None:
            if self.max_input_tokens is not None and self.max_output_tokens is not None:
                if self.max_input_tokens + self.max_output_tokens > self.max_tokens:
                    raise ValueError(
                        f"Token constraint violation: max_input_tokens ({self.max_input_tokens}) + "
                        f"max_output_tokens ({self.max_output_tokens}) = "
                        f"{self.max_input_tokens + self.max_output_tokens} > "
                        f"max_tokens ({self.max_tokens})"
                    )

    def _calculate_effective_token_limits(self) -> tuple[Optional[int], int, Optional[int]]:
        """
        Calculate effective token limits based on provided parameters.

        Returns:
            Tuple of (max_tokens, max_output_tokens, max_input_tokens)

        AUTO-DERIVED `max_input_tokens` (when the caller set none) is a PLANNING
        figure, not a wire-enforced reservation. No provider reserves the output
        ceiling out of the context window up front: `max_output_tokens` bounds
        the completion, and generation additionally stops when the window fills.
        Subtracting the full output CEILING therefore reports the worst case
        (caller asks for the maximum completion) as if it were the only case.

        That turns every honest widening of an output ceiling into a SILENT
        SHRINK of the input budget — the caller-asks-for-more-gets-less shape
        ADR-0026 forbids. Concretely, correcting qwen3-1.7b's ceiling from an
        understated 8192 to the vendor's 38912 would have dropped the derived
        input budget from 24576 to 2048, and with it the summarizer's chunking
        threshold from 23376 to its 8000 floor — a widening fix causing a
        four-fold reduction in usable input.

        So the auto-derivation reserves AT MOST a quarter of the window for
        generation: `max_input = max_tokens - min(max_output_tokens,
        max_tokens // 4)`. Because `min(out, ctx//4) <= out`, this is provably
        never smaller than the old `ctx - out` for any (ctx, out) pair — it is
        a widening-only rule that cannot regress any model, and it removes the
        inversion entirely. Explicitly configured `max_input_tokens` is
        untouched and still validated against `max_input + max_output <=
        max_tokens` by `_validate_token_parameters`.
        """
        effective_max_tokens = self.max_tokens
        effective_max_output_tokens = self.max_output_tokens
        effective_max_input_tokens = self.max_input_tokens

        # If max_tokens is set but max_input_tokens is not, calculate it
        if effective_max_tokens and effective_max_input_tokens is None:
            # Reserve at most a quarter of the window for generation. This is
            # >= the old `max_tokens - max_output_tokens` for every input, so
            # no model's budget can regress; it only stops large output
            # CEILINGS from being misread as large output RESERVATIONS.
            # It also makes the registry's shared-window class usable at all:
            # entries with `max_output_tokens >= max_tokens` (the vendor
            # publishes no separate completion cap — gpt-oss, Gemma, Mistral,
            # Phi, codestral, ...) previously derived max_input <= 0, i.e.
            # "this model accepts no input".
            reserve = min(
                int(effective_max_output_tokens or 0),
                int(effective_max_tokens) // 4,
            )
            derived = int(effective_max_tokens) - max(reserve, 0)
            if derived <= 0:
                derived = int(effective_max_tokens)
            effective_max_input_tokens = derived

        return effective_max_tokens, effective_max_output_tokens, effective_max_input_tokens

    def validate_token_usage(self, input_tokens: int, requested_output_tokens: int) -> bool:
        """
        Validate if the requested token usage is within limits.

        Args:
            input_tokens: Number of tokens in the input
            requested_output_tokens: Number of tokens requested for output

        Returns:
            True if within limits, False otherwise

        Raises:
            ValueError: If token limits would be exceeded
        """
        _, _, max_in = self._calculate_effective_token_limits()

        # Check input token limit
        if max_in is not None and input_tokens > max_in:
            raise ValueError(
                f"Input tokens ({input_tokens}) exceed max_input_tokens ({max_in})"
            )

        # Check total token limit
        if self.max_tokens is not None:
            total_tokens = input_tokens + requested_output_tokens
            if total_tokens > self.max_tokens:
                raise ValueError(
                    f"Total tokens ({total_tokens}) would exceed max_tokens ({self.max_tokens}). "
                    f"Input: {input_tokens}, Requested output: {requested_output_tokens}"
                )

        return True

    def calculate_token_budget(self, input_text: str, desired_output_tokens: int,
                              safety_margin: float = 0.1) -> tuple[int, List[str]]:
        """
        Helper to estimate required max_tokens given input and desired output.

        Args:
            input_text: The input text to estimate tokens for
            desired_output_tokens: Desired maximum output tokens
            safety_margin: Safety margin as percentage (0.1 = 10% buffer)

        Returns:
            Tuple of (recommended_max_tokens, warnings)
        """
        warnings = []

        # Use centralized token estimation for accuracy
        from ..utils.token_utils import TokenUtils
        estimated_input_tokens = TokenUtils.estimate_tokens(input_text, self.model)

        # Add safety margin
        input_with_margin = int(estimated_input_tokens * (1 + safety_margin))
        recommended_max_tokens = input_with_margin + desired_output_tokens

        # Check against current configuration
        if self.max_tokens is not None and recommended_max_tokens > self.max_tokens:
            warnings.append(
                f"Recommended max_tokens ({recommended_max_tokens}) exceeds current "
                f"max_tokens ({self.max_tokens}). Consider increasing max_tokens."
            )

        # Check if input would exceed calculated max_input_tokens
        _, _, max_input = self._calculate_effective_token_limits()
        if max_input is not None and input_with_margin > max_input:
            warnings.append(
                f"Estimated input tokens ({input_with_margin}) may exceed "
                f"max_input_tokens ({max_input}). Consider increasing max_tokens "
                f"or reducing input size."
            )

        # Warn if desired output is very large relative to typical context windows
        if desired_output_tokens > 8192:
            warnings.append(
                f"Desired output tokens ({desired_output_tokens}) is quite large. "
                f"Some models may not support such long outputs."
            )

        return recommended_max_tokens, warnings

    def validate_token_constraints(self) -> List[str]:
        """
        Validate token configuration and return warnings/suggestions.

        Returns:
            List of warning/suggestion messages
        """
        warnings = []
        max_tokens, max_output, max_input = self._calculate_effective_token_limits()

        # Check if max_tokens is not set
        if max_tokens is None:
            warnings.append(
                "max_tokens is not set. This may cause issues with long inputs. "
                "Consider setting an appropriate context window limit."
            )

        # Check if max_output_tokens is very small
        if max_output < 100:
            warnings.append(
                f"max_output_tokens ({max_output}) is very small. "
                "This may truncate responses unexpectedly."
            )

        # Check if max_output_tokens is very large relative to max_tokens
        if max_tokens is not None and max_output > max_tokens * 0.8:
            warnings.append(
                f"max_output_tokens ({max_output}) uses {max_output/max_tokens*100:.1f}% "
                f"of total context window. This leaves little room for input. "
                f"Consider adjusting the ratio."
            )

        # Check for common inefficient configurations
        if max_tokens is not None and max_input is not None:
            if max_input < 1000:
                warnings.append(
                    f"max_input_tokens ({max_input}) is quite small. "
                    "This may limit the usefulness of the model for complex prompts."
                )

            # Check if the split is reasonable
            input_ratio = max_input / max_tokens
            if input_ratio < 0.2:
                warnings.append(
                    f"Input tokens use only {input_ratio*100:.1f}% of context window. "
                    "Consider reducing max_output_tokens to allow more input."
                )

        # Provider-specific suggestions
        model_lower = self.model.lower()

        if "gpt-4" in model_lower and max_tokens is not None and max_tokens > 128000:
            warnings.append(
                "GPT-4 models support up to 128k tokens. Your max_tokens setting "
                "may exceed model capabilities."
            )
        elif "claude" in model_lower and max_tokens is not None and max_tokens > 200000:
            warnings.append(
                "Claude models typically support up to 200k tokens. Your max_tokens "
                "setting may exceed model capabilities."
            )
        elif "gemini" in model_lower and max_tokens is not None and max_tokens > 1000000:
            warnings.append(
                "Gemini models support up to 1M tokens but may have output limits. "
                "Check your max_output_tokens setting."
            )

        return warnings

    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for given text using centralized token utilities.

        Args:
            text: Text to estimate tokens for

        Returns:
            Estimated token count

        Note:
            Uses the centralized TokenUtils for accurate, model-aware estimation.
            For precise counts with tiktoken, use count_tokens_precise().
        """
        from ..utils.token_utils import TokenUtils
        return TokenUtils.estimate_tokens(text, self.model)

    def get_token_configuration_summary(self) -> str:
        """
        Get a human-readable summary of current token configuration.

        Returns:
            Formatted string describing the token setup
        """
        max_tokens, max_output, max_input = self._calculate_effective_token_limits()

        lines = [
            f"Token Configuration for {self.model}:",
            f"  • Total context window (max_tokens): {max_tokens or 'Not set'}",
            f"  • Maximum output tokens: {max_output}",
            f"  • Maximum input tokens: {max_input or 'Auto-calculated'}",
        ]

        if max_tokens and max_input:
            output_pct = (max_output / max_tokens) * 100
            input_pct = (max_input / max_tokens) * 100
            lines.extend([
                f"  • Output allocation: {output_pct:.1f}% of context",
                f"  • Input allocation: {input_pct:.1f}% of context"
            ])

        # Add warnings if any
        warnings = self.validate_token_constraints()
        if warnings:
            lines.append("\n⚠️  Warnings:")
            for warning in warnings:
                lines.append(f"  • {warning}")

        return "\n".join(lines)
