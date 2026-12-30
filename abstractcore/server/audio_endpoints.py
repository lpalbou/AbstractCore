"""
OpenAI-compatible audio endpoints for AbstractCore Server.

These endpoints are intentionally dependency-light:
- They do not require an LLM provider configuration.
- They delegate to AbstractCore capability plugins (e.g. AbstractVoice).

Endpoints:
- POST /v1/audio/transcriptions (multipart; STT)
- POST /v1/audio/translations (multipart; not yet supported)
- POST /v1/audio/speech (json; TTS)
- POST /v1/voice/clone (multipart; AbstractVoice-compatible extension)
- POST /v1/audio/music (json; text-to-music via capability plugins)
"""

from __future__ import annotations

import json
import math
import os
import threading
import urllib.parse
import base64
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, Body, File, Form, HTTPException, Path as FastAPIPath, Query, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..capabilities.backend_selectors import refusal_attributes
from ..capabilities.errors import CapabilityUnavailableError
from ..exceptions import AuthenticationError, InvalidRequestError, ModelNotFoundError, ProviderAPIError, RateLimitError
from ..utils.structured_logging import get_logger
from .credentials import MUSIC_BACKEND_KEY_CONFIG, MUSIC_SERVER_KEYS, guard_catalog_credentials, guard_music_credentials
from .credentials import saved_openai_api_key as _saved_openai_api_key

logger = get_logger(__name__)


router = APIRouter(tags=["audio"])
provider_router = APIRouter(tags=["audio"])

_CORE_LOCK = threading.Lock()
_CORE: Optional[Any] = None
# Warn-once memo for the config/env precedence warnings (the config builders
# run per-request; unguarded warnings spam every poll during migration).
_CAPABILITY_WARNED: set = set()
_PROVIDER_API_KEY_HEADERS = (
    "x-abstractcore-provider-api-key",
    "x-provider-api-key",
)
_PLACEHOLDER_API_KEYS = {"not-needed", "not_needed", "notneeded", "unused", "dummy", "empty", "none"}
_SUPPORTED_REMOTE_AUDIO_PROVIDERS = {"openai", "openrouter", "portkey", "openai-compatible"}
_REMOTE_AUDIO_PROVIDER_ALIASES = {"openai", "openrouter", "portkey", "openai-compatible", "remote"}
_PLUGIN_SERVICE_UNAVAILABLE_NEEDLES = (
    "requires openai_api_key",
    "requires openai api key",
    "requires remote_api_key",
    "requires remote api key",
    "missing ace music api key",
)
_LOCAL_AUDIO_MODEL_ALIASES = {
    # `local/abstractvoice` is kept as a backward-compatible alias; prefer
    # provider/model-style `abstractvoice/default` in docs and examples.
    "local/abstractvoice",
    "abstractvoice/default",
}
_DEFAULT_AUDIO_MAX_BYTES = 25 * 1024 * 1024


class AudioSpeechRequest(BaseModel):
    """OpenAI-compatible text-to-speech request body."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "model": "openai/gpt-4o-mini-tts",
                    "input": "Hello from AbstractCore.",
                    "text": None,
                    "voice": "coral",
                    "profile": None,
                    "response_format": "wav",
                    "format": None,
                    "speed": 1.0,
                    "quality_preset": "standard",
                    "instructions": "Speak clearly and calmly.",
                    "provider": {},
                    "base_url": None,
                }
            ]
        }
    )

    model: Optional[str] = Field(
        default=None,
        description=(
            "Optional provider/model id for remote TTS routing, e.g. "
            "`openai/gpt-4o-mini-tts`, `openai/tts-1`, `portkey/default`, or "
            "`openai-compatible/my-tts-model`. If omitted, AbstractCore delegates "
            "to local capability plugins such as abstractvoice. Clients that require "
            "a model string can use `abstractvoice/default` for local plugin fallback."
        ),
        examples=["openai/gpt-4o-mini-tts", "abstractvoice/default"],
    )
    input: Optional[str] = Field(
        default=None,
        description="Text to synthesize. Required unless using the AbstractCore-compatible `text` alias.",
        examples=["Hello from AbstractCore."],
    )
    text: Optional[str] = Field(
        default=None,
        description="AbstractCore-compatible alias for `input`.",
        examples=["Hello from AbstractCore."],
    )
    voice: Optional[str] = Field(
        default=None,
        description=(
            "Voice name supported by the selected provider/backend. For OpenAI TTS, common "
            "built-in voices include `alloy`, `ash`, `ballad`, `coral`, `echo`, `fable`, "
            "`nova`, `onyx`, `sage`, `shimmer`, `verse`, `marin`, and `cedar`. Defaults "
            "to `alloy` for remote OpenAI-compatible routing when omitted."
        ),
        examples=["coral"],
    )
    profile: Optional[str] = Field(
        default=None,
        description="Optional local AbstractVoice profile id. This is ignored by strict remote OpenAI-compatible providers.",
        examples=["en_US-amy-medium"],
    )
    response_format: Optional[str] = Field(
        default=None,
        description="Requested audio format for remote providers, e.g. `mp3`, `wav`, `opus`, `aac`, `flac`, or `pcm` when supported.",
        examples=["mp3"],
    )
    format: Optional[str] = Field(
        default=None,
        description="AbstractCore-compatible alias for `response_format`; defaults to `wav` for local plugin fallback.",
        examples=["wav"],
    )
    speed: Optional[float] = Field(
        default=None,
        description="Optional speech speed multiplier when supported by the provider.",
        examples=[1.0],
    )
    quality_preset: Optional[str] = Field(
        default=None,
        description="Optional local AbstractVoice quality preset: low, standard, or high. Aliases are normalized by AbstractVoice.",
        examples=["standard"],
    )
    quality: Optional[str] = Field(
        default=None,
        description="Compatibility alias for quality_preset.",
        examples=["high"],
    )
    instructions: Optional[str] = Field(
        default=None,
        description="Optional style/instruction text for providers that support expressive TTS controls.",
        examples=["Speak clearly and calmly."],
    )
    one_shot: Optional[bool] = Field(
        default=None,
        description=(
            "Local AbstractVoice extension: synthesize the whole text as ONE generation, with no "
            "sentence segmentation and no truncation, so the take keeps one voice from start to end. "
            "Supported by Qwen3-TTS voices (presets, designs, clones and built-in voices) up to 1000 "
            "characters; a longer text or another engine is refused with 422. Buffered "
            "`/v1/audio/speech` only; remote providers refuse it."
        ),
        examples=[True],
    )
    provider: Optional[Union[Dict[str, Any], str]] = Field(
        default=None,
        description=(
            "Optional provider-routing options forwarded to OpenAI-compatible gateways such as OpenRouter, "
            "or a local AbstractVoice engine id such as `piper` for capability-plugin routing."
        ),
    )
    base_url: Optional[str] = Field(
        default=None,
        description=(
            "Optional request-level base URL override. Use this mainly with "
            "`openai-compatible/...` or a gateway/local endpoint. If set with `openai/...`, "
            "the request is sent to that URL instead of api.openai.com. Loopback URLs are "
            "allowed by default; non-loopback URLs require ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
        examples=["http://127.0.0.1:5000/v1"],
    )


class AudioMusicRequest(BaseModel):
    """Text-to-music request body for capability-plugin backends."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "examples": [
                {
                    "model": "acemusic/ace-step-api",
                    "provider": "acemusic",
                    "prompt": "A short calm piano loop.",
                    "input": None,
                    "text": None,
                    "lyrics": None,
                    "duration_s": 8,
                    "seed": 42,
                    "num_inference_steps": 27,
                    "guidance_scale": 15.0,
                    "instrumental": True,
                    "enhance_prompt": True,
                    "text_planner_mode": "auto",
                    "response_format": "wav",
                    "format": None,
                }
            ]
        },
    )

    model: Optional[str] = Field(
        default=None,
        description=(
            "Optional music model id. For remote ACE Music this is commonly "
            "`acemusic/ace-step-api`; for local AbstractMusic backends this is commonly "
            "a Hugging Face repo id. With no `provider` (and no backend configured on the server), "
            "the model selects the one registered music backend that declares it "
            "(`AbstractFramework/minimax-music3-8bit` -> `minimax-music3`); a model no backend "
            "declares, or several do, is refused. With a `provider`, a model another backend "
            "declares is refused."
        ),
        examples=["ACE-Step/Ace-Step1.5", "acemusic/ace-step-api"],
    )
    provider: Optional[str] = Field(
        default=None,
        description=(
            "Optional music backend selector: a registered music backend id or its short name, "
            "for example `acestep15`, `moss-soundeffect`, `heartmula`, `minimax-music3`, `acestep`, `stable-audio-3`, "
            "`stable-audio`, `diffusers`, `elevenlabs-music` or `acemusic` (AbstractMusic's). A name no registered backend has is "
            "refused (400) with the registered list; no other backend is used in its place."
        ),
        examples=["acestep15", "acemusic"],
    )
    task: Optional[str] = Field(
        default=None,
        description=(
            "Optional music task: `text_to_music` (aliases `music`, `song`, `t2m`, `music_generation`), "
            "`lyrics_to_music`, or `text_to_audio` (aliases `sound`, `sfx`, `sound_generation`) for a sound effect. "
            "Not given: the selected model's own task (text_to_music for a music model, text_to_audio for a "
            "sound-effect model such as MOSS-SoundEffect)."
        ),
        examples=["text_to_music"],
    )
    prompt: Optional[str] = Field(
        default=None,
        description="Music prompt. Required unless using `input` or `text` alias.",
        examples=["A short calm piano loop."],
    )
    input: Optional[str] = Field(default=None, description="Alias for `prompt`.", examples=["A short calm piano loop."])
    text: Optional[str] = Field(default=None, description="Alias for `prompt`.", examples=["A short calm piano loop."])
    lyrics: Optional[str] = Field(default=None, description="Optional lyrics for backends that support vocal music.")
    duration_s: Optional[float] = Field(default=None, description="Requested output duration in seconds.", examples=[8.0])
    seconds: Optional[float] = Field(
        default=None,
        description=(
            "Requested length in seconds (the same value as `duration_s`; send one). Without it the model's own "
            "default length applies (5 s for Stable Audio 3 Small SFX, 10 s for MOSS-SoundEffect, 30 s for the "
            "Stable Audio 3 music checkpoint)."
        ),
        examples=[3.0],
    )
    seed: Optional[int] = Field(default=None, description="Optional deterministic seed.", examples=[42])
    num_inference_steps: Optional[int] = Field(default=None, description="Optional diffusion/sampling step count.", examples=[27])
    guidance_scale: Optional[float] = Field(default=None, description="Optional classifier-free guidance scale.", examples=[15.0])
    instrumental: Optional[bool] = Field(default=None, description="Request instrumental output when supported.")
    enhance_prompt: Optional[bool] = Field(default=None, description="Enable provider/plugin prompt enhancement when supported.")
    structure_prompt: Optional[bool] = Field(default=None, description="Enable structured prompt planning when supported.")
    auto_lyrics: Optional[bool] = Field(default=None, description="Ask the backend to infer or generate lyrics when supported.")
    text_planner_mode: Optional[str] = Field(default=None, description="Music text-planner mode such as `auto`, `on`, or `off`.")
    response_format: Optional[str] = Field(default=None, description="Output format. Supported by the server contract: `wav`, `mp3`, or `flac`.", examples=["wav"])
    format: Optional[str] = Field(default=None, description="Alias for `response_format`. Supported by the server contract: `wav`, `mp3`, or `flac`.", examples=["wav"])


def _model_payload(model: BaseModel) -> Dict[str, Any]:
    data = model.model_dump(exclude_none=True)
    extra = getattr(model, "model_extra", None)
    if isinstance(extra, dict):
        data.update(extra)
    return data


def _bool_env(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


# Behavior config for the voice/music capabilities. `abstractcore --config`
# (the capability_defaults route defaults) is the AUTHORITATIVE source; env is
# a labeled #FALLBACK only, retained for compatibility. Operator ruling
# 2026-07-21 (dm#177): "which engine/model/voice" is BEHAVIOR — it must live
# in config, never be silently flipped by an exported shell var (the
# ABSTRACTVOICE_TTS_ENGINE incident). This env map is the DEPRECATED path.
_CAPABILITY_ENV_MAP = {
    "ABSTRACTVOICE_LANGUAGE": "voice_language",
    "ABSTRACTVOICE_TTS_ENGINE": "voice_tts_engine",
    "ABSTRACTVOICE_STT_ENGINE": "voice_stt_engine",
    "ABSTRACTVOICE_WHISPER_MODEL": "voice_whisper_model",
    "ABSTRACTVOICE_TTS_MODEL": "voice_tts_model",
    "ABSTRACTVOICE_STT_MODEL": "voice_stt_model",
    "ABSTRACTVOICE_CLONING_ENGINE": "voice_cloning_engine",
    "ABSTRACTVOICE_REMOTE_TIMEOUT_S": "voice_remote_timeout_s",
    "ABSTRACTVOICE_TTS_DELIVERY_MODE": "voice_tts_delivery_mode",
}

# Music behaviour is never read from the environment (owner rule: environment variables
# carry credentials only). These names configured it up to 2.41.0; a stray one is ignored
# and reported (`ignored_music_environment`, the music discovery payloads).
IGNORED_MUSIC_ENV_VARS = (
    "ABSTRACTMUSIC_BACKEND",
    "ABSTRACTMUSIC_MODEL_ID",
    "ABSTRACTMUSIC_DEVICE",
    "ABSTRACTMUSIC_TORCH_DTYPE",
    "ABSTRACTMUSIC_PIPELINE_CLASS",
    "ABSTRACTMUSIC_NUM_INFERENCE_STEPS",
    "ABSTRACTMUSIC_DURATION_S",
    "ABSTRACTMUSIC_GUIDANCE_SCALE",
    "ABSTRACTMUSIC_TEXT_PLANNER",
    "ABSTRACTMUSIC_REVISION",
    "ABSTRACTCORE_MUSIC_BACKEND",
)


#: Request body keys that configure how a backend is LOADED (the host's `music_*` keys), not
#: what it generates: they select the capability core for the request
#: (`_music_capability_core_for_request`) and are not forwarded as request fields.
_MUSIC_LOAD_TIME_CONFIG = {
    "device": "music_device",
    "torch_dtype": "music_torch_dtype",
    "pipeline_class": "music_pipeline_class",
    "revision": "music_revision",
}


def ignored_music_environment() -> List[str]:
    """The music behaviour variables set in this process's environment, which nothing reads."""
    return [name for name in IGNORED_MUSIC_ENV_VARS if str(os.getenv(name) or "").strip()]


# Route-option name → plugin config key, for the voice routes. The capability-defaults
# schema names options in operator vocabulary (`voice`, `language`); the
# plugin reads different keys. Anything not here that isn't already a
# voice_*/music_* key is passed through with a warning (adversary finding).
# The output.music route is not mapped into host keys (see `_apply` below): its options
# travel as request fields, so a host key (`music_*`) among them is refused.
_ROUTE_OPTION_TRANSLATIONS = {
    ("voice", "language"): "voice_language",
    ("voice", "voice"): "voice_default_voice_id",
    ("voice", "delivery_mode"): "voice_tts_delivery_mode",
}
# Reverse map for operator-facing warnings (name the ENV VAR, not the kwarg).
_KWARG_TO_ENV = None  # built lazily below from _CAPABILITY_ENV_MAP


def _capability_config_from_config_defaults() -> Dict[str, Any]:
    """Behavior config for voice/music from the centralized config —
    `abstractcore --config`'s capability_defaults route defaults, the
    AUTHORITATIVE source (operator ruling dm#177).

    Maps route provider/model/base_url/options onto the plugin's `voice_*` /
    `music_*` kwargs: the route is the config home the wizard writes and the
    gateway reads, so core's own server now reads the SAME truth instead of a
    parallel env surface. Returns {} when nothing is configured (env #FALLBACK
    then applies).

    Route-option translation (adversary findings 2026-07-21): route options
    are NOT verbatim plugin kwargs — the schema's canonical option names
    (`voice`, `language`) differ from the plugin's config keys, and passing
    them raw makes them inert. Known options are translated to the plugin's
    vocabulary via `_ROUTE_OPTION_TRANSLATIONS`; unknown option keys are
    passed through but warned (never silently dropped or silently no-op'd);
    options NEVER clobber the route's own mapped identity keys.
    """
    out: Dict[str, Any] = {}
    try:
        from ..config.manager import get_config_manager

        manager = get_config_manager()
    except Exception as e:
        logger.warning(f"#FALLBACK voice/music config unreadable ({e}); falling back to env behavior config.")
        return out

    unknown_option_keys: list = []

    def _apply(
        kind: str,
        modality: str,
        provider_key: str,
        model_key: str,
        base_url_key: Optional[str] = None,
        extra_model_keys: tuple = (),
    ) -> None:
        try:
            route = manager.get_capability_default(kind, modality)
        except Exception:
            return
        if not isinstance(route, dict):
            return
        # An explicitly not-configured route carries no identity — skip it
        # (mirrors providers/base.py's source==not_configured early-return).
        if str(route.get("source") or "") == "not_configured":
            return
        provider = route.get("provider")
        model = route.get("model")
        base_url = route.get("base_url")
        options = route.get("options")
        identity_keys = {provider_key, model_key, *extra_model_keys}
        if base_url_key:
            identity_keys.add(base_url_key)
        if isinstance(provider, str) and provider.strip():
            out[provider_key] = provider.strip()
        if isinstance(model, str) and model.strip():
            out[model_key] = model.strip()
            # Fan the configured model to every plugin key that consumes it
            # (local whisper reads `voice_whisper_model`, remote STT reads
            # `voice_stt_model` — the plugin's own override path sets both).
            for extra in extra_model_keys:
                out[extra] = model.strip()
        if base_url_key and isinstance(base_url, str) and base_url.strip():
            out[base_url_key] = base_url.strip()
        if isinstance(options, dict):
            for raw_key, v in options.items():
                if v is None:
                    continue
                plugin_key = _ROUTE_OPTION_TRANSLATIONS.get((modality, str(raw_key)), str(raw_key))
                # Options never overwrite the route's own identity mapping.
                if plugin_key in identity_keys:
                    continue
                if (modality, str(raw_key)) not in _ROUTE_OPTION_TRANSLATIONS and not str(raw_key).startswith(
                    ("voice_", "music_")
                ):
                    unknown_option_keys.append(f"{kind}.{modality}:{raw_key}")
                out[plugin_key] = v

    _apply("output", "voice", "voice_tts_engine", "voice_tts_model", "voice_remote_base_url")
    # input.voice base_url shares the plugin's single voice_remote_base_url.
    _apply("input", "voice", "voice_stt_engine", "voice_stt_model", "voice_remote_base_url",
           extra_model_keys=("voice_whisper_model",))
    # The output.music route is NOT mapped into host keys (`music_backend` / `music_model_id`):
    # `generate` hands it to the capability registry as the stored-route level, once
    # (`CapabilityRegistry.select`: request > host > stored route), so it never refuses or
    # replaces a backend or model the request names.
    if unknown_option_keys:
        logger.warning(
            f"#FALLBACK voice/music route options not in the plugin vocabulary, passed through unverified: "
            f"{sorted(set(unknown_option_keys))}. Confirm they are real plugin config keys."
        )
    return out


def _capability_config_from_env() -> Dict[str, Any]:
    """DEPRECATED env source for voice/music behavior config (compat only).

    Kept so existing deployments that set ABSTRACTVOICE_*/ABSTRACTMUSIC_* env
    still work, but it is now a #FALLBACK BELOW config — `_capability_config`
    overrides any of these keys that the centralized config supplies, and
    warns when an env var is being consulted as a fallback so operators
    migrate to `abstractcore --config`.
    """
    config: Dict[str, Any] = {}
    for env_name, config_name in _CAPABILITY_ENV_MAP.items():
        value = os.getenv(env_name)
        if isinstance(value, str) and value.strip():
            config[config_name] = value.strip()
    # OPENAI_BASE_URL stays a deployment endpoint (not in the deprecated
    # behavior map) but still seeds the voice remote base when present.
    openai_base = os.getenv("OPENAI_BASE_URL")
    if isinstance(openai_base, str) and openai_base.strip():
        config.setdefault("voice_remote_base_url", openai_base.strip())
    if os.getenv("ABSTRACTVOICE_ALLOW_DOWNLOADS") is not None:
        config["voice_allow_downloads"] = _bool_env("ABSTRACTVOICE_ALLOW_DOWNLOADS", default=True)
    if os.getenv("ABSTRACTVOICE_CLONED_TTS_STREAMING") is not None:
        config["voice_cloned_tts_streaming"] = _bool_env("ABSTRACTVOICE_CLONED_TTS_STREAMING", default=True)
    if os.getenv("ABSTRACTVOICE_DEBUG") is not None:
        config["voice_debug_mode"] = _bool_env("ABSTRACTVOICE_DEBUG", default=False)
    return config


def _capability_config() -> Dict[str, Any]:
    """Effective voice/music behavior config: CONFIG WINS, env is #FALLBACK.

    Operator ruling dm#177: behavior config lives in `abstractcore --config`;
    an exported env var must never silently flip a configured default (the
    ABSTRACTVOICE_TTS_ENGINE incident). Precedence: centralized config route
    defaults override env for any overlapping key; env-only keys survive as a
    labeled deprecation so nothing breaks mid-migration.
    """
    env_config = _capability_config_from_env()
    config_defaults = _capability_config_from_config_defaults()

    def _env_names(kwargs) -> list:
        # Operator-facing: name the ENV VAR to unset, not the plugin kwarg.
        rev = {v: k for k, v in _CAPABILITY_ENV_MAP.items()}
        return sorted(rev.get(k, k) for k in kwargs)

    def _norm(v):
        # Type-insensitive compare so "30" (env str) == 30 (config num) is not
        # reported as an override.
        return str(v).strip()

    # Keys env supplies that config ALSO supplies → config wins.
    overridden = sorted(k for k in env_config if k in config_defaults and _norm(env_config[k]) != _norm(config_defaults[k]))
    env_only = sorted(k for k in env_config if k not in config_defaults)

    # Warn ONCE per distinct (overridden, env_only) state — these functions are
    # called per-request by the catalog/music builders, so an unguarded warn
    # spams every poll during the migration window (adversary finding).
    warn_state = (tuple(overridden), tuple(env_only) if config_defaults else ())
    if warn_state != (tuple(), tuple()) and warn_state not in _CAPABILITY_WARNED:
        _CAPABILITY_WARNED.add(warn_state)
        if overridden:
            logger.warning(
                "#FALLBACK voice/music behavior: centralized config (abstractcore --config) "
                f"overrides these env vars, whose exported values are IGNORED: {_env_names(overridden)}. "
                "Unset them and configure via `abstractcore --config`."
            )
        if env_only and config_defaults:
            logger.warning(
                f"#FALLBACK voice/music behavior still sourced from env (no config equivalent set): "
                f"{_env_names(env_only)}. Configure via `abstractcore --config`; env is deprecated."
            )

    merged = dict(env_config)
    merged.update(config_defaults)  # config wins
    # Credentials are NOT behavior config: the saved OpenAI key is handed to
    # AbstractVoice per request, only when the request may spend it
    # (`_voice_core_for_request`).
    return merged


_VOICE_ENGINE_CONFIG_KEYS = {"tts": "voice_tts_engine", "stt": "voice_stt_engine", "clone": "voice_cloning_engine"}
# AbstractVoice's engines when neither the request nor the config names one
# (abstractvoice/integrations/abstractcore_plugin.py, `_BaseVoice` settings:
# TTS and STT default to "openai", cloning to "omnivoice").
_ABSTRACTVOICE_DEFAULT_ENGINES = {"tts": "openai", "stt": "openai", "clone": "omnivoice"}


def _voice_engine_spends_server_keys(engine: str) -> tuple[str, bool]:
    """`(engine id, remote?)` in AbstractVoice's own words.

    A remote AbstractVoice engine (OpenAI, an OpenAI-compatible server, under
    any spelling AbstractVoice accepts: `remote`, `compatible`, `proxy`, ...)
    authenticates with an OpenAI key: the saved one handed over as its host
    setting `voice_openai_api_key`, or its own OPENAI_API_KEY fallback. The
    answer is `abstractvoice.engine_runtime.engine_runtime_status(...).remote`;
    an engine it does not know, or an AbstractVoice without that API, is
    treated as remote (fail closed: it may still spend the env key).
    """
    try:
        from abstractvoice.engine_runtime import engine_runtime_status
    except ImportError:
        return engine, True
    try:
        status = engine_runtime_status(engine)
    except ValueError:
        return engine, True
    return status.engine, bool(status.remote)


def _voice_core_for_request(request: Request, *, task: str, engine: Optional[str] = None) -> Any:
    """The capability core for one in-process voice request (`task`: tts/stt/clone).

    Server-held OpenAI credentials follow ONE rule on both audio lanes
    (`_guard_unauthenticated_server_provider_key_use`, the same guard as the
    `openai/...` model path): a request that is not server-authenticated
    never spends them. When the resolved engine (request, else config, else
    AbstractVoice's default) is remote in AbstractVoice's own words
    (`_voice_engine_spends_server_keys`):
    - a caller key (X-AbstractCore-Provider-API-Key) is the only key used;
    - else an unauthenticated request is refused (401) whenever the server
      holds a key (saved in the config, or OPENAI_API_KEY, which AbstractVoice
      would otherwise fall back to);
    - else an authenticated request gets the saved key, read fresh now.
    A core carrying a key is built for this request only and never cached, so
    a rotated or removed key takes effect on the next call. Local engines use
    the shared key-free core.
    """
    config = _capability_config()
    resolved = (
        _request_provider_value(engine)
        or _request_provider_value(config.get(_VOICE_ENGINE_CONFIG_KEYS[task]))
        or _ABSTRACTVOICE_DEFAULT_ENGINES[task]
    )
    canonical, remote = _voice_engine_spends_server_keys(resolved)
    if not remote:
        return _get_capability_core()
    caller_key = _provider_api_key_from_request(request)
    # An unknown engine is judged against the key AbstractVoice falls back to.
    guard_as = canonical if canonical in {"openai", "openai-compatible"} else "openai"
    _guard_unauthenticated_server_provider_key_use(guard_as, explicit_provider_key=bool(caller_key), request=request)
    if caller_key:
        keys = {"voice_openai_api_key": caller_key, "voice_remote_api_key": caller_key}
    else:
        # Past the guard: the request is authenticated, or no key is held.
        saved = _saved_openai_api_key()
        keys = {"voice_openai_api_key": saved} if saved else {}
    if not keys:
        return _get_capability_core()
    from .capability_generation import create_capability_generation_core

    return create_capability_generation_core(**{**config, **keys})


def _get_capability_core() -> Any:
    """Create/reuse the shared, credential-free host for capability plugins.

    It never carries a provider key (see `_voice_core_for_request`).
    """
    global _CORE, _CORE_CONFIG_FINGERPRINT
    config = _capability_config()
    fingerprint = _config_fingerprint(config)
    with _CORE_LOCK:
        # Rebuilt when the configuration it was built from changes (a route added,
        # changed or removed while the server runs): a removed route stops applying
        # and a changed one applies, without a restart.
        if _CORE is not None and fingerprint == _CORE_CONFIG_FINGERPRINT:
            return _CORE

        from .capability_generation import create_capability_generation_core

        _CORE = create_capability_generation_core(**config)
        _CORE_CONFIG_FINGERPRINT = fingerprint
        return _CORE


_CORE_CONFIG_FINGERPRINT: Optional[str] = None


def _config_fingerprint(config: Dict[str, Any]) -> str:
    """A stable text for a capability config (by value; objects JSON cannot write, by
    identity), so an unchanged configuration reuses the shared core and its backends."""
    import json

    return json.dumps(config, sort_keys=True, default=lambda o: f"<{type(o).__name__} {id(o)}>")


def _require_dict(data: Any, *, where: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise HTTPException(status_code=422, detail=f"Invalid request body for {where}: expected a JSON object.")
    return data

from .auth_policy import server_allows_unauthenticated as _server_allows_unauthenticated, server_auth_token

_SERVER_AUTH_TOKEN_ENV_VAR = "ABSTRACTCORE_AUTH_TOKEN"


def _server_auth_token() -> str:
    return server_auth_token()


def _server_auth_enabled() -> bool:
    return bool(_server_auth_token())


def _extract_bearer_token(auth_header: Any) -> str:
    auth = str(auth_header or "").strip()
    if not auth.lower().startswith("bearer "):
        return ""
    return auth[7:].strip()


def _extract_secret_header(header_value: Any) -> str:
    value = str(header_value or "").strip()
    if value.lower().startswith("bearer "):
        return value[7:].strip()
    return value


def _is_placeholder_api_key(token: Any) -> bool:
    text = str(token or "").strip()
    return not text or text.lower() in _PLACEHOLDER_API_KEYS


def _provider_api_key_from_request(request: Request) -> Optional[str]:
    for header_name in _PROVIDER_API_KEY_HEADERS:
        token = _extract_secret_header(request.headers.get(header_name))
        if not _is_placeholder_api_key(token):
            return token

    # When server auth is enabled, `Authorization` is reserved for the server
    # auth token and must never be forwarded upstream.
    if _server_auth_enabled():
        return None

    # Legacy/Swagger UI convenience: when server auth is disabled, treat
    # `Authorization: Bearer <token>` as the upstream provider key.
    token = _extract_bearer_token(request.headers.get("authorization"))
    if _is_placeholder_api_key(token):
        return None
    return token


def _request_has_server_auth(request: Request) -> bool:
    return bool(getattr(request.state, "abstractcore_server_authenticated", False))


def _provider_api_key_env_var(provider: str) -> Optional[str]:
    p = str(provider or "").strip().lower()
    if p == "openai":
        return "OPENAI_API_KEY"
    if p == "openrouter":
        return "OPENROUTER_API_KEY"
    if p == "portkey":
        return "PORTKEY_API_KEY"
    if p == "openai-compatible":
        return "OPENAI_API_KEY"
    return None


def _csv_env(name: str) -> list[str]:
    raw = os.getenv(name)
    if not isinstance(raw, str) or not raw.strip():
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _is_loopback_host(host: str) -> bool:
    h = str(host or "").strip().lower().strip("[]")
    return h in {"localhost", "127.0.0.1", "::1"} or h.startswith("127.")


def _allowlist_matches_url(url: str, allowlist: list[str]) -> bool:
    parsed = urllib.parse.urlsplit(str(url or "").strip())
    host = str(parsed.hostname or "").lower()
    netloc = str(parsed.netloc or "").lower()
    full = str(url or "").strip().lower().rstrip("/")
    for item in allowlist:
        raw = str(item or "").strip().lower().rstrip("/")
        if not raw:
            continue
        if raw.startswith(("http://", "https://")):
            if full.startswith(raw):
                return True
            continue
        if raw == host or raw == netloc:
            return True
    return False


def _validate_request_base_url(base_url: Any) -> Optional[str]:
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    value = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HTTPException(status_code=400, detail="base_url must be an absolute http(s) URL.")
    if _is_loopback_host(parsed.hostname):
        return value
    if _allowlist_matches_url(value, _csv_env("ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST")):
        return value
    raise HTTPException(
        status_code=403,
        detail=(
            "Request-level base_url overrides are restricted for security. "
            "Loopback URLs are allowed by default; set ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST "
            "to allow additional hosts or URL prefixes."
        ),
    )


def _server_has_provider_api_key(provider: str) -> bool:
    env_var = _provider_api_key_env_var(provider)
    if env_var and str(os.getenv(env_var) or "").strip():
        return True
    if str(provider or "").strip().lower() in {"openai", "openai-compatible"} and _saved_openai_api_key():
        # The saved OpenAI key is exported as OPENAI_API_KEY, the key both
        # names authenticate with.
        return True
    try:
        from ..config import manager as config_manager_module

        cfg = getattr(config_manager_module, "_config_manager", None)
        if cfg is not None:
            runtime_config = cfg.get_provider_config(provider)
            for key_name in ("api_key", "provider_api_key"):
                if str(runtime_config.get(key_name) or "").strip():
                    return True
    except Exception:
        pass
    return False


def _guard_unauthenticated_server_provider_key_use(provider: str, *, explicit_provider_key: bool, request: Request) -> None:
    if _request_has_server_auth(request) or explicit_provider_key:
        return
    if not _server_has_provider_api_key(provider):
        return
    env_var = _provider_api_key_env_var(provider) or "provider API key"
    raise HTTPException(
        status_code=401,
        detail=(
            f"Server-held {env_var} is configured, but inbound server auth is not. "
            "Set ABSTRACTCORE_AUTH_TOKEN and send "
            "Authorization: Bearer <server-token>, "
            "or pass an explicit provider key with X-AbstractCore-Provider-API-Key."
        ),
        headers={"WWW-Authenticate": "Bearer"},
    )


def _parse_model_string(model_string: str) -> tuple[str, str]:
    raw = str(model_string or "").strip()
    if not raw or "/" not in raw:
        raise HTTPException(
            status_code=400,
            detail="Audio provider routing requires model in provider/model format.",
        )
    provider, model = raw.split("/", 1)
    provider = provider.strip().lower()
    model = model.strip()
    if provider not in _SUPPORTED_REMOTE_AUDIO_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Audio provider '{provider}' is not supported. Supported providers: {', '.join(sorted(_SUPPORTED_REMOTE_AUDIO_PROVIDERS))}.",
        )
    if not model:
        raise HTTPException(status_code=400, detail="Audio model name must not be empty.")
    return provider, model


def _is_local_audio_model(model_string: str) -> bool:
    raw = str(model_string or "").strip().lower()
    return raw in _LOCAL_AUDIO_MODEL_ALIASES


def _request_provider_value(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        normalized = value.strip().lower().replace("_", "-")
        if normalized == "remote":
            return "openai-compatible"
        return normalized
    return None


def _resolve_audio_request_routing(
    *,
    model: Any,
    provider: Any = None,
    path_provider: Any = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Resolve route/body audio selectors into provider, remote model, and local model."""
    request_provider = _request_provider_value(path_provider) or _request_provider_value(provider)
    model_name = _optional_text(model)
    local_model = None

    if model_name and _is_local_audio_model(model_name):
        model_name = None

    if request_provider and model_name and "/" in model_name:
        prefix, rest = model_name.split("/", 1)
        if prefix.strip().lower().replace("_", "-") == request_provider:
            model_name = rest.strip() or None

    if request_provider and request_provider not in _REMOTE_AUDIO_PROVIDER_ALIASES:
        local_model = model_name
        model_name = None
    elif request_provider and model_name and "/" not in model_name:
        model_name = f"{request_provider}/{model_name}"

    return request_provider, model_name, local_model


def _create_audio_provider(
    provider: str,
    model: str,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
):
    kwargs: Dict[str, Any] = {}
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    if provider == "openai":
        from ..providers.openai_provider import OpenAIProvider

        return OpenAIProvider(model=model, **kwargs)
    if provider == "openrouter":
        from ..providers.openrouter_provider import OpenRouterProvider

        return OpenRouterProvider(model=model, validate_model=False, **kwargs)
    if provider == "portkey":
        from ..providers.portkey_provider import PortkeyProvider

        return PortkeyProvider(model=model, **kwargs)
    if provider == "openai-compatible":
        from ..providers.openai_compatible_provider import OpenAICompatibleProvider

        return OpenAICompatibleProvider(model=model, **kwargs)
    raise ValueError(f"Unsupported audio provider: {provider}")


def _provider_exception_status(exc: Exception) -> int:
    if isinstance(exc, AuthenticationError):
        return 401
    if isinstance(exc, RateLimitError):
        return 429
    if isinstance(exc, ModelNotFoundError):
        return 404
    if isinstance(exc, InvalidRequestError):
        return 400
    if isinstance(exc, ProviderAPIError):
        return 502
    text = str(exc).lower()
    if "api key" in text or "authentication" in text or "unauthorized" in text:
        return 401
    return 500


def refusal_status(exc: BaseException) -> Optional[int]:
    """The HTTP status of a refusal of the request as asked (the refusal contract, read by
    `refusal_attributes` along the explicit cause chain): 409 when the refused value was
    named by the host or a stored route (the server's configuration conflicts with the
    request), 400 when the request named it. None for anything else (a server failure)."""
    refusal = refusal_attributes(exc)
    if not refusal:
        return None
    return 409 if refusal.get("named_by") in ("host", "stored_route") else 400


def refusal_http_exception(exc: BaseException, message: str) -> Optional[HTTPException]:
    """The HTTP answer to a refusal, or None when `exc` is not one: the server's error
    envelope, machine-readable: `{"error": {"message", "type": "request_refused",
    "request_refused": true, "named_by", "named_by_source"}}` (`code` is added by the
    server's handler), status 400 or 409 (`refusal_status`)."""
    status = refusal_status(exc)
    if status is None:
        return None
    refusal = refusal_attributes(exc)
    return HTTPException(
        status_code=status,
        detail={
            "error": {
                "message": message,
                "type": "request_refused",
                "request_refused": True,
                "named_by": refusal.get("named_by"),
                "named_by_source": refusal.get("named_by_source"),
            }
        },
    )


def dependency_missing(exc: Optional[BaseException]) -> bool:
    """True when `exc` or an exception on its explicit cause chain says a runtime the
    plugin needs is not installed (`dependency_missing` is exactly True: AbstractMusic's
    `OptionalDependencyMissingError`). The server answers 501, as for a backend that is not
    part of this install."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, "dependency_missing", False) is True:
            return True
        exc = exc.__cause__
    return False


def _plugin_exception_status(exc: Exception) -> int:
    refused = refusal_status(exc)
    if refused is not None:
        return refused
    if dependency_missing(exc):
        return 501
    if isinstance(exc, (AuthenticationError, RateLimitError, ModelNotFoundError, InvalidRequestError, ProviderAPIError)):
        return _provider_exception_status(exc)

    text = str(exc).lower()
    if "http 504" in text or "gateway time-out" in text or "gateway timeout" in text:
        return 504
    if "http 502" in text or "bad gateway" in text:
        return 502
    if "http 503" in text or "service unavailable" in text:
        return 503
    if "http 5" in text:
        return 502
    if "rate limit" in text or "too many requests" in text or "http 429" in text:
        return 429
    if any(needle in text for needle in _PLUGIN_SERVICE_UNAVAILABLE_NEEDLES):
        return 503
    if "is not installed" in text and "install it with" in text:
        # AbstractVoice's engine-runtime refusal: the engine is not part of this install.
        return 501
    if "api key" in text or "authentication" in text or "unauthorized" in text or "http 401" in text or "http 403" in text:
        return 401
    return 500


def _optional_text(value: Any) -> Optional[str]:
    return str(value).strip() if isinstance(value, str) and value.strip() else None


def _optional_float(value: Any, *, field: str) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid {field}: expected a number.") from e


def _optional_int(value: Any, *, field: str) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid {field}: expected an integer.") from e


from ..capabilities.backend_selectors import normalize_backend_selector


def requested_backend(capability: str, selectors: List[tuple]) -> Optional[str]:
    """The registered `capability` backend a request names, None when it names none.

    `selectors` is `[(where, value), ...]` (body field, route prefix). Each named one is
    resolved by the registry (`resolve_backend_id`: a registered id or short name, never
    a static list); one that selects nothing is refused and the refusal lists the
    registered backends: 501 when the registry gives an install hint (nothing registered,
    or a backend the capability's plugin provides that this install does not register),
    400 otherwise (a typo, an ambiguous name, a blank or non-string value). Two that
    select different backends are refused (400): none silently overrides another, and
    nothing ever falls back to another backend."""
    from ..capabilities.backend_selectors import NAMED_BY_REQUEST, selection_refusal

    resolved: Dict[str, str] = {}
    try:
        for where, selector in selectors:
            if selector is None or selector == "":
                continue
            resolved[where] = _get_capability_core().capabilities.resolve_backend_id(
                capability, selector, named_by_source=where
            )
        if len(set(resolved.values())) > 1:
            raise selection_refusal(
                capability,
                f"The request names two {capability} backends: "
                + " and ".join(f"{where} {backend!r}" for where, backend in resolved.items())
                + ". Name one.",
                named_by=NAMED_BY_REQUEST,
                named_by_source=" and ".join(resolved),
            )
    except CapabilityUnavailableError as e:
        # A refusal of the name is the caller's (400); nothing installed is the server's (501).
        raise (refusal_http_exception(e, str(e)) or HTTPException(status_code=501, detail=str(e))) from e
    return next(iter(resolved.values()), None)


def _requested_music_backend(data: Dict[str, Any], *, path_provider: Optional[str] = None) -> Optional[str]:
    """The music backend the request names: body `provider`, its synonym `backend`, the
    route prefix (`requested_backend`)."""
    return requested_backend(
        "music",
        [("body provider", data.get("provider")), ("body backend", data.get("backend")), ("route prefix", path_provider)],
    )


_SELECTOR_QUERY_PARAMS = ("provider", "backend", "backend_id", "provider_id", "engine", "model", "model_id", "music_backend")


def refuse_unread_selectors(request: Request, data: Dict[str, Any]) -> None:
    """400 for a selector in the query string, which the route does not read: never
    ignored (an ignored selector runs another backend than the one named). Body fields
    are the capability facade's to resolve or refuse (`registry.request_selectors`)."""
    in_query = [name for name in _SELECTOR_QUERY_PARAMS if name in request.query_params]
    if in_query:
        raise HTTPException(
            status_code=400,
            detail=(
                f"The query string is not read for selection ({', '.join(in_query)}): send `provider` "
                "(or `backend`) and `model` in the JSON body, or use the /{provider}/v1/... route prefix."
            ),
        )


def _music_key_slot_backend(value: Any) -> Optional[str]:
    """The REMOTE music backend (`MUSIC_BACKEND_KEY_CONFIG`) `value` spells, or None.

    Credential routing only: it decides which owner-key slot a caller's key may
    fill, never which backend runs (the registry resolves that strictly, so a
    name it does not hold fails there)."""
    text = normalize_backend_selector(value)
    if not text:
        return None
    for backend_id in MUSIC_BACKEND_KEY_CONFIG:
        if text == backend_id or text == backend_id.rsplit(":", 1)[-1]:
            return backend_id
    return None


def _music_caller_key_config(backend: Optional[str]) -> tuple:
    """The owner keys a caller key is handed over as: only the selected backend's (none
    for a local backend); with no selection, every remote backend's (whichever the
    registry picks sees only the caller's key)."""
    if backend is None:
        return tuple(MUSIC_SERVER_KEYS.values())
    key = MUSIC_BACKEND_KEY_CONFIG.get(backend)
    return (key,) if key else ()


def _music_capability_core_for_request(
    data: Dict[str, Any], *, backend: Optional[str] = None, caller_key: Optional[str] = None
) -> Any:
    """The capability host that serves one music request: the shared core (its backends are
    built once and reused), or, when the request sets a load-time option or brings its own
    key, a core for that configuration (reused while it is unchanged; a caller key reaches
    only the selected backend, `_music_caller_key_config`). The request's backend and
    model are NOT configuration: they travel in the request (`CapabilityRegistry.select`)."""
    load_time_config = _MUSIC_LOAD_TIME_CONFIG
    overrides: Dict[str, Any] = {
        config_key: data[request_key] for request_key, config_key in load_time_config.items() if data.get(request_key) is not None
    }
    if caller_key:
        for config_key in _music_caller_key_config(backend):
            overrides[config_key] = caller_key
    if not overrides:
        return _get_capability_core()

    from .capability_generation import create_capability_generation_core

    config = _capability_config()
    config.update(overrides)
    if caller_key:
        return create_capability_generation_core(**config)  # never cached: it holds the caller's key
    fingerprint = _config_fingerprint(config)
    with _CORE_LOCK:
        core = _REQUEST_CORES.get(fingerprint)
        if core is None:
            if len(_REQUEST_CORES) >= 4:
                _REQUEST_CORES.pop(next(iter(_REQUEST_CORES)))
            core = _REQUEST_CORES[fingerprint] = create_capability_generation_core(**config)
        return core


_REQUEST_CORES: Dict[str, Any] = {}


def music_resident_cores() -> List[Any]:
    """The capability cores that may hold a resident music model, built so far: the shared core
    (`_get_capability_core`) and the cores built for requests with load-time options
    (`_music_capability_core_for_request`). Residency listing and unloading read these and
    build none: a core never built holds nothing. A core built for a caller's key is not
    cached, so it is not here: its model goes with the request that brought the key."""
    with _CORE_LOCK:
        cores: List[Any] = [] if _CORE is None else [_CORE]
        for core in _REQUEST_CORES.values():
            if core is not None and all(core is not held for held in cores):
                cores.append(core)
    return cores


def _audio_max_bytes() -> int:
    raw = str(os.getenv("ABSTRACTCORE_SERVER_AUDIO_MAX_BYTES") or "").strip()
    if not raw:
        return _DEFAULT_AUDIO_MAX_BYTES
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else _DEFAULT_AUDIO_MAX_BYTES
    except Exception:
        return _DEFAULT_AUDIO_MAX_BYTES


def _enforce_audio_size(audio: bytes) -> None:
    limit = _audio_max_bytes()
    if len(audio) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded audio exceeds server limit ({len(audio)} bytes > {limit} bytes).",
        )


def _json_or_raw_audio_response(content: bytes, content_type: str, *, fallback_media_type: str = "application/json"):
    media_type = str(content_type or fallback_media_type).split(";", 1)[0].strip() or fallback_media_type
    if media_type == "application/json" or media_type.endswith("+json"):
        try:
            return json.loads(content.decode("utf-8"))
        except Exception:
            return {"text": content.decode("utf-8", errors="replace")}
    return Response(content=content, media_type=media_type)


def _audio_catalog_core(request: Request, *, base_url: Optional[str], api_key: Optional[str]) -> Any:
    explicit_key = str(api_key).strip() if isinstance(api_key, str) else ""
    if _is_placeholder_api_key(explicit_key):
        explicit_key = ""
    provider_api_key = explicit_key or _provider_api_key_from_request(request)
    base_url_s = _validate_request_base_url(base_url)
    guard_catalog_credentials(request=request, explicit_provider_key=bool(provider_api_key), surface="audio")
    config = _capability_config()
    if base_url_s:
        config["voice_remote_base_url"] = base_url_s
    if provider_api_key:
        config["voice_remote_api_key"] = provider_api_key
    elif _request_has_server_auth(request):
        saved = _saved_openai_api_key()
        if saved:
            config["voice_openai_api_key"] = saved
    from .capability_generation import create_capability_generation_core

    return create_capability_generation_core(**config)


def _audio_catalog_error(exc: Exception) -> HTTPException:
    detail = {
        "available": False,
        "source": "abstractvoice",
        "stale": False,
        "error": str(exc),
    }
    if isinstance(exc, CapabilityUnavailableError):
        return HTTPException(status_code=501, detail=detail)
    msg = str(exc).lower()
    if "not configured" in msg or "missing" in msg or "does not expose" in msg or "not expose" in msg:
        return HTTPException(status_code=501, detail=detail)
    return HTTPException(status_code=502, detail=detail)


@router.post("/audio/transcriptions")
async def audio_transcriptions(
    request: Request,
    file: UploadFile = File(..., description="Audio file to transcribe. Common formats include mp3, mp4, mpeg, mpga, m4a, wav, and webm."),
    model: Optional[str] = Form(
        default=None,
        description=(
            "Optional provider/model id for remote STT routing, e.g. `openai/gpt-4o-mini-transcribe`, "
            "`openai/whisper-1`, `openrouter/...`, `portkey/...`, or `openai-compatible/...`. "
            "If omitted, AbstractCore delegates to local capability plugins such as abstractvoice. "
            "Clients that require a model string can use `abstractvoice/default` for local plugin fallback."
        ),
        examples=["openai/gpt-4o-mini-transcribe"],
    ),
    provider: Optional[str] = Form(
        default=None,
        description=(
            "Optional provider/engine hint. Use this for local plugin routing such as "
            "`faster-whisper` or `transformers-asr`, or remote routing such as `openai` "
            "or `openai-compatible`."
        ),
        examples=["faster-whisper"],
    ),
    language: Optional[str] = Form(default=None, description="Optional input language code such as `en` or `fr`.", examples=["en"]),
    prompt: Optional[str] = Form(default=None, description="Optional transcription prompt/context for providers that support it.", examples=["Technical discussion about AbstractCore endpoints."]),
    response_format: Optional[str] = Form(default=None, description="Optional provider response format such as `json`, `text`, `srt`, or `vtt`.", examples=["json"]),
    temperature: Optional[float] = Form(default=None, description="Optional sampling temperature for providers that support it.", examples=[0.0]),
    format: Optional[str] = Form(default=None, description="Optional audio format override used by providers such as OpenRouter base64 audio input.", examples=["mp3"]),
    base_url: Optional[str] = Form(
        default=None,
        description=(
            "Optional request-level base URL override. Use this mainly with "
            "`openai-compatible/...` or a gateway/local endpoint. If set with `openai/...`, "
            "the request is sent to that URL instead of api.openai.com. Loopback URLs are "
            "allowed by default; non-loopback URLs require ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
        examples=["http://127.0.0.1:5000/v1"],
    ),
):
    """OpenAI-compatible STT endpoint (multipart form with file)."""
    try:
        audio_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded audio file: {e}") from e
    _enforce_audio_size(bytes(audio_bytes))

    language = str(language).strip() if isinstance(language, str) and language.strip() else None
    request_provider, model, local_model = _resolve_audio_request_routing(model=model, provider=provider)
    if model:
        provider, model_name = _parse_model_string(model)
        provider_api_key = _provider_api_key_from_request(request)
        base_url_s = _validate_request_base_url(base_url)
        _guard_unauthenticated_server_provider_key_use(
            provider,
            explicit_provider_key=bool(provider_api_key),
            request=request,
        )
        filename = str(getattr(file, "filename", "") or "audio.wav")
        content_type = str(getattr(file, "content_type", "") or "application/octet-stream")
        try:
            audio_provider = _create_audio_provider(provider, model_name, api_key=provider_api_key, base_url=base_url_s)
            content, upstream_content_type = audio_provider.transcribe_audio(
                bytes(audio_bytes),
                filename=filename,
                content_type=content_type,
                language=language,
                prompt=_optional_text(prompt),
                response_format=_optional_text(response_format),
                temperature=_optional_float(temperature, field="temperature"),
                audio_format=_optional_text(format),
            )
        except Exception as e:
            raise HTTPException(status_code=_provider_exception_status(e), detail=f"Audio transcription failed: {e}") from e
        return _json_or_raw_audio_response(content, upstream_content_type)

    filename = str(getattr(file, "filename", "") or "audio.wav")
    content_type = str(getattr(file, "content_type", "") or "audio/wav")
    core = _voice_core_for_request(request, task="stt", engine=request_provider)
    try:
        result = core.generate(
            media={
                "type": "audio",
                "content": bytes(audio_bytes),
                "mime_type": content_type,
                "filename": filename,
            },
            output={
                "modality": "text",
                "task": "transcription",
                "language": language,
                "provider": request_provider,
                "model": local_model,
            },
        )
        text = getattr(getattr(result, "text", None), "content", None)
        text_meta = getattr(getattr(result, "text", None), "metadata", None)
    except CapabilityUnavailableError as e:
        raise HTTPException(status_code=501, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=_plugin_exception_status(e), detail=f"Audio transcription failed: {e}") from e

    # Round 18: the spoken-language facts beside the text — `language` is what the engine was told
    # (null = it detected the language), `detected_language` what it reported (null when none).
    detected = text_meta.get("detected_language") if isinstance(text_meta, dict) else None
    return {
        "text": str(text or "").strip(),
        "language": language,
        "detected_language": str(detected).strip().lower() if isinstance(detected, str) and detected.strip() else None,
    }


@provider_router.post("/{provider}/v1/audio/transcriptions")
async def provider_audio_transcriptions(
    request: Request,
    provider: str = FastAPIPath(
        ...,
        description="Audio provider route prefix, e.g. `openai`, `openrouter`, `portkey`, `openai-compatible`, or a local AbstractVoice engine.",
    ),
    file: UploadFile = File(..., description="Audio file to transcribe. Common formats include mp3, mp4, mpeg, mpga, m4a, wav, and webm."),
    model: Optional[str] = Form(
        default=None,
        description=(
            "Optional unprefixed model id for the provider route. If a provider/model id is supplied, "
            "the route provider takes precedence."
        ),
        examples=["gpt-4o-mini-transcribe"],
    ),
    provider_hint: Optional[str] = Form(
        default=None,
        alias="provider",
        description="Optional provider/engine hint. The route provider takes precedence when both are set.",
        examples=["openai"],
    ),
    language: Optional[str] = Form(default=None, description="Optional input language code such as `en` or `fr`.", examples=["en"]),
    prompt: Optional[str] = Form(default=None, description="Optional transcription prompt/context for providers that support it.", examples=["Technical discussion about AbstractCore endpoints."]),
    response_format: Optional[str] = Form(default=None, description="Optional provider response format such as `json`, `text`, `srt`, or `vtt`.", examples=["json"]),
    temperature: Optional[float] = Form(default=None, description="Optional sampling temperature for providers that support it.", examples=[0.0]),
    format: Optional[str] = Form(default=None, description="Optional audio format override used by providers such as OpenRouter base64 audio input.", examples=["mp3"]),
    base_url: Optional[str] = Form(
        default=None,
        description=(
            "Optional request-level base URL override. Use this mainly with "
            "`openai-compatible/...` or a gateway/local endpoint. If set with `openai/...`, "
            "the request is sent to that URL instead of api.openai.com. Loopback URLs are "
            "allowed by default; non-loopback URLs require ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
        examples=["http://127.0.0.1:5000/v1"],
    ),
):
    """Provider-scoped OpenAI-compatible STT endpoint."""
    return await audio_transcriptions(
        request=request,
        file=file,
        model=model,
        provider=provider_hint or provider,
        language=language,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        format=format,
        base_url=base_url,
    )


@router.post("/audio/translations")
async def audio_translations(
    file: UploadFile = File(..., description="Audio file to translate. This endpoint is reserved for OpenAI compatibility."),
    model: Optional[str] = Form(default=None, description="Requested translation model. Currently not implemented by AbstractCore Server.", examples=["openai/whisper-1"]),
):
    """OpenAI-compatible audio translations endpoint.

    AbstractCore's capability contract currently does not expose a translation operation.
    Return 501 with actionable messaging instead of silently falling back to transcription.
    """

    raise HTTPException(
        status_code=501,
        detail="audio/translations is not supported by AbstractCore Server (v1). Use /v1/audio/transcriptions instead.",
    )


_AUDIO_BINARY_RESPONSE = {"schema": {"type": "string", "format": "binary"}}


def _audio_response(content: bytes, *, media_type: str, filename_stem: str = "abstractcore-speech") -> Response:
    normalized_media_type = str(media_type or "application/octet-stream").split(";", 1)[0]
    extension = {
        "audio/mpeg": "mp3",
        "audio/mp3": "mp3",
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/opus": "opus",
        "audio/aac": "aac",
        "audio/flac": "flac",
        "audio/pcm": "pcm",
    }.get(normalized_media_type, "bin")
    return Response(
        content=bytes(content),
        media_type=normalized_media_type,
        headers={
            "Content-Disposition": f'inline; filename="{filename_stem}.{extension}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


def _tts_stream_jsonl(event: Dict[str, Any]) -> bytes:
    payload = dict(event)
    audio = payload.pop("audio", None)
    if isinstance(audio, (bytes, bytearray)):
        payload["audio_b64"] = base64.b64encode(bytes(audio)).decode("ascii")
        payload.setdefault("size_bytes", len(audio))
    elif audio is not None:
        payload["audio"] = audio
    return (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _close_stream_iterator(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _audio_dedupe_strings(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def _audio_voice_record_provider(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    params = item.get("params") if isinstance(item.get("params"), dict) else {}
    tags = item.get("tags") if isinstance(item.get("tags"), dict) else {}
    return str(
        item.get("provider")
        or item.get("engine_id")
        or item.get("engine")
        or tags.get("provider")
        or tags.get("engine_id")
        or tags.get("engine")
        or params.get("provider")
        or params.get("engine_id")
        or params.get("engine")
        or ""
    ).strip()


def _audio_voice_record_model(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    params = item.get("params") if isinstance(item.get("params"), dict) else {}
    return str(
        item.get("model")
        or item.get("model_id")
        or params.get("model")
        or params.get("model_id")
        or params.get("model_filename")
        or ""
    ).strip()


def _audio_provider_filtered_values(response: Dict[str, Any], provider: str, *keys: str) -> list[str]:
    wanted = str(provider or "").strip().lower()
    if not wanted:
        return []
    for key in keys:
        mapping = response.get(key)
        if not isinstance(mapping, dict):
            continue
        for provider_key, values in mapping.items():
            if str(provider_key or "").strip().lower() != wanted or not isinstance(values, list):
                continue
            return _audio_dedupe_strings([str(item).strip() for item in values if isinstance(item, str) and str(item).strip()])
    return []


def _filter_audio_voice_catalog_response(
    response: Dict[str, Any],
    *,
    provider: Optional[str],
    model: Optional[str],
    providers_only: bool,
) -> Dict[str, Any]:
    wanted_provider = str(provider or "").strip().lower()
    wanted_model = str(model or "").strip().lower()
    out = dict(response)

    record_values: list[Any] = []
    for key in ("profiles", "voices", "cloned_voices"):
        values = response.get(key)
        if isinstance(values, list):
            record_values.extend(values)

    derived_providers = [
        _audio_voice_record_provider(item)
        for item in record_values
        if isinstance(item, dict) and _audio_voice_record_provider(item)
    ]
    map_providers: list[str] = []
    for key in ("tts_models_by_provider", "tts_voices_by_provider", "tts_profiles_by_provider"):
        mapping = response.get(key)
        if isinstance(mapping, dict):
            map_providers.extend(str(k).strip() for k in mapping.keys() if str(k).strip())
    providers = _audio_dedupe_strings(
        [
            str(item).strip()
            for item in list(response.get("tts_providers") or response.get("providers") or []) + derived_providers + map_providers
            if isinstance(item, str) and str(item).strip()
        ]
    )
    stt_providers = _audio_dedupe_strings(
        [str(item).strip() for item in (response.get("stt_providers") or []) if isinstance(item, str) and str(item).strip()]
    )
    if wanted_provider:
        providers = [item for item in providers if item.lower() == wanted_provider]
        stt_providers = [item for item in stt_providers if item.lower() == wanted_provider]

    def keep_record(item: Any) -> bool:
        if not isinstance(item, dict):
            return not wanted_provider and not wanted_model
        item_provider = _audio_voice_record_provider(item).lower()
        item_model = _audio_voice_record_model(item).lower()
        if wanted_provider and item_provider and item_provider != wanted_provider:
            return False
        if wanted_model and item_model and item_model != wanted_model:
            return False
        return True

    if providers_only:
        out["providers"] = providers
        out["tts_providers"] = providers
        out["stt_providers"] = stt_providers
        out["profiles"] = []
        out["voices"] = []
        out["cloned_voices"] = []
        out["available"] = bool(providers or stt_providers)
        return out

    for key in ("profiles", "voices", "cloned_voices"):
        values = response.get(key)
        if isinstance(values, list):
            out[key] = [item for item in values if keep_record(item)]
    for key in ("tts_models_by_provider", "stt_models_by_provider", "tts_voices_by_provider", "tts_profiles_by_provider"):
        mapping = response.get(key)
        if isinstance(mapping, dict) and wanted_provider:
            out[key] = {k: v for k, v in mapping.items() if str(k).strip().lower() == wanted_provider}
    if wanted_provider:
        tts_models = _audio_provider_filtered_values(response, wanted_provider, "tts_models_by_provider", "models_by_provider")
        stt_models = _audio_provider_filtered_values(response, wanted_provider, "stt_models_by_provider")
        if not tts_models and str(response.get("active_tts_provider") or response.get("provider") or "").strip().lower() == wanted_provider:
            raw_tts = response.get("tts_models") or response.get("models")
            tts_models = (
                _audio_dedupe_strings([str(item).strip() for item in raw_tts if isinstance(item, str) and str(item).strip()])
                if isinstance(raw_tts, list)
                else []
            )
        if not stt_models and str(response.get("active_stt_provider") or "").strip().lower() == wanted_provider:
            raw_stt = response.get("stt_models")
            stt_models = (
                _audio_dedupe_strings([str(item).strip() for item in raw_stt if isinstance(item, str) and str(item).strip()])
                if isinstance(raw_stt, list)
                else []
            )
        out["models"] = tts_models
        out["tts_models"] = tts_models
        if "stt_models" in out or stt_models:
            out["stt_models"] = stt_models

    out["providers"] = providers or out.get("providers") or []
    out["tts_providers"] = providers or out.get("tts_providers") or []
    out["stt_providers"] = stt_providers or out.get("stt_providers") or []
    return out


def _audio_list_strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return _audio_dedupe_strings([str(item).strip() for item in value if isinstance(item, str) and str(item).strip()])


def _audio_mapping_strings(value: Any) -> Dict[str, list[str]]:
    if not isinstance(value, dict):
        return {}
    out: Dict[str, list[str]] = {}
    for key, items in value.items():
        provider = str(key or "").strip()
        if not provider or not isinstance(items, list):
            continue
        values = _audio_list_strings(items)
        if values:
            out[provider] = values
    return out


def _audio_provider_key(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def _audio_provider_matches(left: Any, right: Any) -> bool:
    return bool(_audio_provider_key(left)) and _audio_provider_key(left) == _audio_provider_key(right)


def _audio_catalog_available_provider_ids(catalog: Dict[str, Any], kind: str) -> list[str]:
    available = catalog.get("available_providers")
    if isinstance(available, dict):
        values = available.get(kind)
        if isinstance(values, list):
            return _audio_list_strings(values)
    key = {
        "tts": "available_tts_providers",
        "stt": "available_stt_providers",
        "cloning": "available_cloning_providers",
    }.get(kind)
    return _audio_list_strings(catalog.get(key)) if key else []


def _audio_provider_models(models_by_provider: Dict[str, list[str]]) -> list[Dict[str, str]]:
    out: list[Dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for provider, models in models_by_provider.items():
        provider_s = str(provider or "").strip()
        if not provider_s:
            continue
        for model in models:
            model_s = str(model or "").strip()
            if not model_s:
                continue
            routed = model_s if model_s.startswith(f"{provider_s}/") else f"{provider_s}/{model_s}"
            key = (provider_s.lower(), routed.lower())
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "id": model_s,
                    "model": routed,
                    "provider": provider_s,
                    "routed_model": routed,
                    "object": "model",
                    "owned_by": provider_s,
                }
            )
    return out


def _audio_models_by_provider(
    *,
    catalog: Dict[str, Any],
    kind: str,
    providers: list[str],
    models: list[str],
) -> Dict[str, list[str]]:
    if kind == "stt":
        mapping = _audio_mapping_strings(catalog.get("stt_models_by_provider"))
    elif kind == "cloning":
        mapping = _audio_mapping_strings(catalog.get("cloning_models_by_provider"))
        if not mapping:
            compat = catalog.get("compatibility_catalog")
            providers_by_kind = compat.get("providers") if isinstance(compat, dict) else None
            cloning = providers_by_kind.get("cloning") if isinstance(providers_by_kind, dict) else None
            if isinstance(cloning, dict):
                derived: Dict[str, list[str]] = {}
                for provider_id, entry in cloning.items():
                    provider_name = str(provider_id or "").strip()
                    if not provider_name or not isinstance(entry, dict):
                        continue
                    entries = entry.get("models")
                    if not isinstance(entries, dict):
                        continue
                    provider_models = _audio_dedupe_strings(
                        [str(model_name).strip() for model_name in entries if str(model_name or "").strip() and str(model_name).strip() != "*"]
                    )
                    if provider_models:
                        derived[provider_name] = provider_models
                mapping = derived
    else:
        mapping = _audio_mapping_strings(catalog.get("tts_models_by_provider"))
    if not mapping and len(providers) == 1 and models:
        mapping[providers[0]] = list(models)
    if models and mapping:
        allowed = {str(model).strip().lower() for model in models if str(model).strip()}
        mapping = {
            provider: [model for model in provider_models if str(model).strip().lower() in allowed]
            for provider, provider_models in mapping.items()
        }
        mapping = {provider: provider_models for provider, provider_models in mapping.items() if provider_models}
    return mapping


def _audio_model_catalog_payload(
    *,
    core: Any,
    kind: str,
    catalog: Dict[str, Any],
    models: list[str],
) -> Dict[str, Any]:
    if kind == "stt":
        provider_key = "stt_providers"
        active_provider = catalog.get("active_stt_provider")
    elif kind == "cloning":
        provider_key = "cloning_providers"
        active_provider = catalog.get("active_cloning_provider")
    else:
        provider_key = "tts_providers"
        active_provider = catalog.get("active_tts_provider") or catalog.get("engine_id")

    providers = _audio_list_strings(catalog.get(provider_key))
    available_providers = _audio_catalog_available_provider_ids(
        catalog,
        "stt" if kind == "stt" else ("cloning" if kind == "cloning" else "tts"),
    )
    if available_providers:
        providers = list(available_providers)
    models_by_provider = _audio_models_by_provider(catalog=catalog, kind=kind, providers=providers, models=models)
    if available_providers and models_by_provider:
        allowed = {provider.lower() for provider in available_providers}
        models_by_provider = {k: v for k, v in models_by_provider.items() if k.lower() in allowed}
        allowed_models = {str(model).lower() for values in models_by_provider.values() for model in values}
        if allowed_models:
            models = [model for model in models if str(model).lower() in allowed_models]
    if models_by_provider:
        for provider in models_by_provider:
            if provider not in providers:
                providers.append(provider)

    payload: Dict[str, Any] = {
        "available": True,
        "source": "abstractvoice",
        "stale": False,
        "error": None,
        "backend_id": getattr(core.voice, "backend_id", None),
        "providers": providers,
        "available_providers": available_providers,
        "active_provider": active_provider,
        "models": models,
        "models_by_provider": models_by_provider,
        "provider_models": _audio_provider_models(models_by_provider),
    }
    if kind == "tts":
        payload["controls"] = {
            "speed": {"supported": True, "min": 0.5, "max": 2.0, "default": 1.0},
            "quality_preset": {"supported": True, "values": ["low", "standard", "high"], "default": "standard"},
            "instructions": {"supported": True},
            "profile": {"supported": True},
            "voice_clone": {"supported": True},
        }
    return payload


def _audio_provider_catalog_payload(*, core: Any, catalog: Dict[str, Any], kind: str) -> Dict[str, Any]:
    if kind == "stt":
        providers = _audio_list_strings(catalog.get("stt_providers"))
        active_provider = catalog.get("active_stt_provider")
        available_providers = _audio_catalog_available_provider_ids(catalog, "stt")
    elif kind == "cloning":
        providers = _audio_list_strings(catalog.get("cloning_providers"))
        available_providers = _audio_catalog_available_provider_ids(catalog, "cloning")
        if not providers:
            providers = list(available_providers)
        active_provider = catalog.get("active_cloning_provider")
        if not active_provider:
            available = catalog.get("available_providers")
            if isinstance(available, dict):
                active_provider = available.get("active_cloning_provider")
    else:
        providers = _audio_list_strings(catalog.get("tts_providers") or catalog.get("providers"))
        active_provider = catalog.get("active_tts_provider") or catalog.get("engine_id")
        available_providers = _audio_catalog_available_provider_ids(catalog, "tts")
    if available_providers:
        providers = list(available_providers)

    return {
        "available": True,
        "source": "abstractvoice",
        "stale": False,
        "error": None,
        "backend_id": getattr(core.voice, "backend_id", None),
        "providers": providers,
        "available_providers": available_providers,
        "active_provider": active_provider,
    }


def _audio_voice_catalog_or_available(
    core: Any,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    providers_only: bool = False,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        if hasattr(core.voice, "voice_catalog"):
            kwargs: Dict[str, Any] = {"provider": provider, "model": model, "providers_only": providers_only}
            if language:
                kwargs["language"] = language
            catalog = core.voice.voice_catalog(**kwargs)
            if isinstance(catalog, dict):
                return dict(catalog)
    except Exception as catalog_error:
        if language:
            # The provider-only fallback cannot filter by language; answering with it
            # would read as "no voices speak this language".
            raise
        try:
            if hasattr(core.voice, "available_providers"):
                providers = core.voice.available_providers()
                if isinstance(providers, dict):
                    return {
                        "available_providers": dict(providers),
                        "tts_providers": _audio_list_strings(providers.get("tts_providers") or providers.get("tts")),
                        "stt_providers": _audio_list_strings(providers.get("stt_providers") or providers.get("stt")),
                        "cloning_providers": _audio_list_strings(providers.get("cloning_providers") or providers.get("cloning")),
                        "active_tts_provider": providers.get("active_tts_provider"),
                        "active_stt_provider": providers.get("active_stt_provider"),
                        "active_cloning_provider": providers.get("active_cloning_provider"),
                    }
        except Exception:
            pass
        raise catalog_error
    return {}


def _audio_voice_available_providers(core: Any) -> Dict[str, Any]:
    """Return lightweight availability from the capability plugin (best-effort)."""
    try:
        if hasattr(core.voice, "available_providers"):
            payload = core.voice.available_providers()
            if isinstance(payload, dict):
                return dict(payload)
    except Exception:
        return {}
    return {}


@router.get("/audio/voices")
async def audio_voices(
    request: Request,
    base_url: Optional[str] = Query(
        default=None,
        description=(
            "Optional OpenAI-compatible voice endpoint override for catalog discovery. "
            "Loopback is allowed by default; non-loopback URLs require "
            "ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
    ),
    api_key: Optional[str] = Query(
        default=None,
        description=(
            "Optional upstream provider API key override for discovery. Prefer "
            "`X-AbstractCore-Provider-API-Key`; this query parameter is supported for tooling/Swagger UI "
            "convenience and is redacted from server logs."
        ),
    ),
    provider: Optional[str] = Query(default=None, description="Optional TTS provider/engine filter."),
    model: Optional[str] = Query(default=None, description="Optional TTS model/language filter."),
    providers_only: bool = Query(default=False, description="Return provider names without model/voice lists."),
    language: Optional[str] = Query(
        default=None,
        description="Keep the voices that can speak this language (e.g. `fr`); native speakers come first.",
    ),
) -> Dict[str, Any]:
    """Discover configured TTS voices/profiles through the AbstractVoice plugin boundary.

    Every voice record carries `voice_id` (the value for `/v1/audio/speech` `voice`),
    `name`, `kind` (`profile` | `clone`), `provider`, `model`, `languages` and `language`
    (native language, when known).
    """
    try:
        core = _audio_catalog_core(request, base_url=base_url, api_key=api_key)
        catalog = _audio_voice_catalog_or_available(
            core, provider=provider, model=model, providers_only=providers_only, language=language
        )
        out = dict(catalog)
        out.setdefault("kind", "tts")
        out.setdefault(
            "controls",
            {
                "speed": {"supported": True, "min": 0.5, "max": 2.0, "default": 1.0},
                "quality_preset": {"supported": True, "values": ["low", "standard", "high"], "default": "standard"},
                "instructions": {"supported": True},
                "profile": {"supported": True},
                "voice_clone": {"supported": True},
            },
        )
        out.update(
            {
                "available": True,
                "source": "abstractvoice",
                "stale": False,
                "error": None,
                "backend_id": getattr(core.voice, "backend_id", None),
            }
        )
        return _filter_audio_voice_catalog_response(out, provider=provider, model=model, providers_only=providers_only)
    except HTTPException:
        raise
    except Exception as e:
        raise _audio_catalog_error(e) from e


@router.get("/audio/speech/providers")
async def audio_speech_providers(
    request: Request,
    base_url: Optional[str] = Query(
        default=None,
        description=(
            "Optional OpenAI-compatible voice endpoint override for TTS provider discovery. "
            "Loopback is allowed by default; non-loopback URLs require "
            "ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
    ),
    api_key: Optional[str] = Query(
        default=None,
        description=(
            "Optional upstream provider API key override for discovery. Prefer "
            "`X-AbstractCore-Provider-API-Key`; this query parameter is supported for tooling/Swagger UI "
            "convenience and is redacted from server logs."
        ),
    ),
) -> Dict[str, Any]:
    """Discover configured TTS providers through the AbstractVoice plugin boundary."""
    try:
        core = _audio_catalog_core(request, base_url=base_url, api_key=api_key)
        availability = _audio_voice_available_providers(core)
        if availability:
            catalog = {
                "tts_providers": availability.get("known_tts_providers") or availability.get("tts_providers") or availability.get("tts"),
                "available_providers": availability,
                "available_tts_providers": availability.get("tts"),
                "active_tts_provider": availability.get("active_tts_provider"),
            }
            return _audio_provider_catalog_payload(core=core, catalog=catalog, kind="tts")
        return _audio_provider_catalog_payload(core=core, catalog=_audio_voice_catalog_or_available(core), kind="tts")
    except HTTPException:
        raise
    except Exception as e:
        raise _audio_catalog_error(e) from e


@router.get("/audio/speech/models")
async def audio_speech_models(
    request: Request,
    provider: Optional[str] = Query(
        default=None,
        description="Optional provider filter (e.g. openai, openai-compatible, elevenlabs, supertonic).",
        examples=["openai"],
    ),
    base_url: Optional[str] = Query(
        default=None,
        description=(
            "Optional OpenAI-compatible voice endpoint override for TTS model discovery. "
            "Loopback is allowed by default; non-loopback URLs require "
            "ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
    ),
    api_key: Optional[str] = Query(
        default=None,
        description=(
            "Optional upstream provider API key override for discovery. Prefer "
            "`X-AbstractCore-Provider-API-Key`; this query parameter is supported for tooling/Swagger UI "
            "convenience and is redacted from server logs."
        ),
    ),
) -> Dict[str, Any]:
    """Discover configured TTS model ids through the AbstractVoice plugin boundary."""
    try:
        core = _audio_catalog_core(request, base_url=base_url, api_key=api_key)
        catalog = _audio_voice_catalog_or_available(core, provider=provider)
        try:
            models = _audio_list_strings(list(core.voice.list_tts_models(provider=provider) or []))
        except Exception:
            models = _audio_list_strings(catalog.get("tts_models") or catalog.get("models"))
        if not models:
            models = _audio_list_strings(catalog.get("tts_models") or catalog.get("models"))
        payload = _audio_model_catalog_payload(core=core, kind="tts", catalog=catalog, models=models)
        provider_norm = str(provider or "").strip()
        if provider_norm and isinstance(payload.get("models_by_provider"), dict):
            provider_lc = provider_norm.lower()
            models_by_provider = {
                k: v for k, v in payload["models_by_provider"].items() if str(k).strip().lower() == provider_lc
            }
            payload["models_by_provider"] = models_by_provider
            payload["providers"] = list(models_by_provider) or [provider_norm]
            payload["available_providers"] = [p for p in payload.get("available_providers") or [] if str(p).strip().lower() == provider_lc] or payload["providers"]
            models_filtered = [m for values in models_by_provider.values() for m in values]
            payload["models"] = models_filtered
            payload["provider_models"] = _audio_provider_models(models_by_provider)
        return payload
    except HTTPException:
        raise
    except Exception as e:
        raise _audio_catalog_error(e) from e


@router.get("/audio/transcriptions/providers")
async def audio_transcription_providers(
    request: Request,
    base_url: Optional[str] = Query(
        default=None,
        description=(
            "Optional OpenAI-compatible voice endpoint override for STT provider discovery. "
            "Loopback is allowed by default; non-loopback URLs require "
            "ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
    ),
    api_key: Optional[str] = Query(
        default=None,
        description=(
            "Optional upstream provider API key override for discovery. Prefer "
            "`X-AbstractCore-Provider-API-Key`; this query parameter is supported for tooling/Swagger UI "
            "convenience and is redacted from server logs."
        ),
    ),
) -> Dict[str, Any]:
    """Discover configured STT providers through the AbstractVoice plugin boundary."""
    try:
        core = _audio_catalog_core(request, base_url=base_url, api_key=api_key)
        availability = _audio_voice_available_providers(core)
        if availability:
            catalog = {
                "stt_providers": availability.get("known_stt_providers") or availability.get("stt_providers") or availability.get("stt"),
                "available_providers": availability,
                "available_stt_providers": availability.get("stt"),
                "active_stt_provider": availability.get("active_stt_provider"),
            }
            return _audio_provider_catalog_payload(core=core, catalog=catalog, kind="stt")
        return _audio_provider_catalog_payload(core=core, catalog=_audio_voice_catalog_or_available(core), kind="stt")
    except HTTPException:
        raise
    except Exception as e:
        raise _audio_catalog_error(e) from e


@router.get("/audio/transcriptions/models")
async def audio_transcription_models(
    request: Request,
    provider: Optional[str] = Query(
        default=None,
        description="Optional provider filter (e.g. openai, openai-compatible, whisper, deepgram).",
        examples=["openai"],
    ),
    base_url: Optional[str] = Query(
        default=None,
        description=(
            "Optional OpenAI-compatible voice endpoint override for STT model discovery. "
            "Loopback is allowed by default; non-loopback URLs require "
            "ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
    ),
    api_key: Optional[str] = Query(
        default=None,
        description=(
            "Optional upstream provider API key override for discovery. Prefer "
            "`X-AbstractCore-Provider-API-Key`; this query parameter is supported for tooling/Swagger UI "
            "convenience and is redacted from server logs."
        ),
    ),
) -> Dict[str, Any]:
    """Discover configured STT model ids through the AbstractVoice plugin boundary."""
    try:
        core = _audio_catalog_core(request, base_url=base_url, api_key=api_key)
        catalog = _audio_voice_catalog_or_available(core)
        try:
            models = _audio_list_strings(list(core.voice.list_stt_models() or []))
        except Exception:
            models = _audio_list_strings(catalog.get("stt_models"))
        if not models:
            models = _audio_list_strings(catalog.get("stt_models"))
        payload = _audio_model_catalog_payload(core=core, kind="stt", catalog=catalog, models=models)
        provider_norm = str(provider or "").strip()
        if provider_norm and isinstance(payload.get("models_by_provider"), dict):
            provider_lc = provider_norm.lower()
            models_by_provider = {
                k: v for k, v in payload["models_by_provider"].items() if str(k).strip().lower() == provider_lc
            }
            payload["models_by_provider"] = models_by_provider
            payload["providers"] = list(models_by_provider) or [provider_norm]
            payload["available_providers"] = [p for p in payload.get("available_providers") or [] if str(p).strip().lower() == provider_lc] or payload["providers"]
            models_filtered = [m for values in models_by_provider.values() for m in values]
            payload["models"] = models_filtered
            payload["provider_models"] = _audio_provider_models(models_by_provider)
        return payload
    except HTTPException:
        raise
    except Exception as e:
        raise _audio_catalog_error(e) from e


@router.get("/voice/clone/providers")
async def voice_clone_providers(
    request: Request,
    base_url: Optional[str] = Query(
        default=None,
        description=(
            "Optional OpenAI-compatible voice endpoint override for voice clone provider discovery. "
            "Loopback is allowed by default; non-loopback URLs require "
            "ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
    ),
    api_key: Optional[str] = Query(
        default=None,
        description=(
            "Optional upstream provider API key override for discovery. Prefer "
            "`X-AbstractCore-Provider-API-Key`; this query parameter is supported for tooling/Swagger UI "
            "convenience and is redacted from server logs."
        ),
    ),
) -> Dict[str, Any]:
    """Discover voice cloning providers through the AbstractVoice plugin boundary."""
    try:
        core = _audio_catalog_core(request, base_url=base_url, api_key=api_key)
        availability = _audio_voice_available_providers(core)
        if availability:
            catalog = {
                "cloning_providers": availability.get("known_cloning_providers") or availability.get("cloning_providers") or availability.get("cloning"),
                "available_providers": availability,
                "available_cloning_providers": availability.get("cloning"),
                "active_cloning_provider": availability.get("active_cloning_provider"),
            }
            return _audio_provider_catalog_payload(core=core, catalog=catalog, kind="cloning")
        return _audio_provider_catalog_payload(core=core, catalog=_audio_voice_catalog_or_available(core), kind="cloning")
    except HTTPException:
        raise
    except Exception as e:
        raise _audio_catalog_error(e) from e


@router.get("/voice/clone/models")
async def voice_clone_models(
    request: Request,
    provider: Optional[str] = Query(
        default=None,
        description="Optional provider filter (e.g. openai-compatible, openai, omnivoice, f5-tts, chroma).",
        examples=["openai-compatible"],
    ),
    base_url: Optional[str] = Query(
        default=None,
        description=(
            "Optional OpenAI-compatible voice endpoint override for voice cloning model discovery. "
            "Loopback is allowed by default; non-loopback URLs require "
            "ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
    ),
    api_key: Optional[str] = Query(
        default=None,
        description=(
            "Optional upstream provider API key override for discovery. Prefer "
            "`X-AbstractCore-Provider-API-Key`; this query parameter is supported for tooling/Swagger UI "
            "convenience and is redacted from server logs."
        ),
    ),
) -> Dict[str, Any]:
    """Discover voice cloning model ids (if any) through the AbstractVoice plugin boundary."""
    try:
        core = _audio_catalog_core(request, base_url=base_url, api_key=api_key)
        provider_norm = _optional_text(provider)
        catalog = _audio_voice_catalog_or_available(core)
        models = _audio_list_strings(core.voice.list_cloning_models(provider=provider_norm))
        payload = _audio_model_catalog_payload(core=core, kind="cloning", catalog=catalog, models=models)
        if provider_norm:
            filtered_mapping = {
                provider_id: provider_models
                for provider_id, provider_models in dict(payload.get("models_by_provider") or {}).items()
                if _audio_provider_matches(provider_id, provider_norm)
            }
            payload["models_by_provider"] = filtered_mapping
            payload["provider_models"] = _audio_provider_models(filtered_mapping)
            payload["models"] = _audio_dedupe_strings(
                [model_name for provider_models in filtered_mapping.values() for model_name in provider_models]
            ) or models
            payload["providers"] = list(filtered_mapping) or [
                provider_id
                for provider_id in payload.get("providers") or []
                if _audio_provider_matches(provider_id, provider_norm)
            ] or [provider_norm]
            payload["available_providers"] = [
                provider_id
                for provider_id in payload.get("available_providers") or []
                if _audio_provider_matches(provider_id, provider_norm)
            ] or payload["providers"]
        return payload
    except HTTPException:
        raise
    except Exception as e:
        raise _audio_catalog_error(e) from e


_AUDIO_SPEECH_RESPONSES = {
    200: {
        "description": "Generated audio bytes.",
        "content": {
            "audio/wav": _AUDIO_BINARY_RESPONSE,
            "audio/mpeg": _AUDIO_BINARY_RESPONSE,
            "audio/opus": _AUDIO_BINARY_RESPONSE,
            "audio/aac": _AUDIO_BINARY_RESPONSE,
            "audio/flac": _AUDIO_BINARY_RESPONSE,
            "audio/pcm": _AUDIO_BINARY_RESPONSE,
            "application/octet-stream": _AUDIO_BINARY_RESPONSE,
        },
    }
}


def _audio_speech_impl(
    request: Request,
    payload: AudioSpeechRequest,
    *,
    path_tts_engine: Optional[str] = None,
):
    data = _model_payload(payload)
    path_provider = _request_provider_value(path_tts_engine)

    input_text = data.get("input")
    if input_text is None:
        input_text = data.get("text")
    if not isinstance(input_text, str) or not input_text.strip():
        raise HTTPException(status_code=422, detail="Missing required field: input (string)")

    voice = data.get("voice")
    voice = str(voice).strip() if isinstance(voice, str) and voice.strip() else None

    fmt = data.get("format")
    if fmt is None:
        fmt = data.get("response_format")
    fmt = str(fmt).strip().lower() if isinstance(fmt, str) and fmt.strip() else None

    request_provider = path_provider or _request_provider_value(data.get("provider"))
    remote_provider_payload = data.get("provider") if isinstance(data.get("provider"), dict) else None
    local_model = None
    model = _optional_text(data.get("model"))
    if path_provider and model and "/" in model:
        _model_provider, model_tail = model.split("/", 1)
        model = model_tail.strip() or None
    if model and _is_local_audio_model(model):
        model = None
    if path_provider and path_provider in _REMOTE_AUDIO_PROVIDER_ALIASES and model and "/" not in model:
        model = f"{path_provider}/{model}"
    elif request_provider and request_provider not in _REMOTE_AUDIO_PROVIDER_ALIASES:
        local_model = model
        model = None
    elif request_provider in {"openai", "openai-compatible"} and model and "/" not in model:
        model = f"{request_provider}/{model}"
    one_shot = data.get("one_shot") is True
    if model:
        if one_shot:
            raise HTTPException(
                status_code=422,
                detail="one_shot is a local AbstractVoice setting (Qwen3-TTS voices); remote providers do not accept it.",
            )
        provider, model_name = _parse_model_string(model)
        provider_api_key = _provider_api_key_from_request(request)
        base_url_s = _validate_request_base_url(data.get("base_url"))
        _guard_unauthenticated_server_provider_key_use(
            provider,
            explicit_provider_key=bool(provider_api_key),
            request=request,
        )
        try:
            audio_provider = _create_audio_provider(provider, model_name, api_key=provider_api_key, base_url=base_url_s)
            content, content_type = audio_provider.synthesize_speech(
                str(input_text),
                voice=voice or "alloy",
                response_format=fmt,
                speed=_optional_float(data.get("speed"), field="speed"),
                instructions=_optional_text(data.get("instructions")),
                provider=remote_provider_payload,
            )
        except Exception as e:
            raise HTTPException(status_code=_provider_exception_status(e), detail=f"Audio synthesis failed: {e}") from e
        return _audio_response(content, media_type=str(content_type or "application/octet-stream"))

    fmt = fmt or "wav"

    core = _voice_core_for_request(request, task="tts", engine=request_provider)
    try:
        result = core.generate(
            text=str(input_text),
            output={
                "modality": "voice",
                "task": "tts",
                "voice": voice,
                "format": fmt,
                "speed": _optional_float(data.get("speed"), field="speed"),
                "quality_preset": _optional_text(data.get("quality_preset") or data.get("quality")),
                "instructions": _optional_text(data.get("instructions")),
                "profile": _optional_text(data.get("profile")),
                "provider": request_provider,
                "model": local_model,
                # Omitted unless requested: the output spec forwards non-None keys only.
                "one_shot": True if one_shot else None,
            },
        )
        voice_items = getattr(result, "outputs", {}).get("voice", [])
        audio_item = voice_items[0] if voice_items else None
        audio = getattr(audio_item, "data", None)
        content_type = getattr(audio_item, "content_type", None)
    except CapabilityUnavailableError as e:
        raise HTTPException(status_code=501, detail=str(e)) from e
    except ValueError as e:
        # A one_shot request the backend cannot honour (too long, wrong engine) is the
        # caller's to change; other ValueErrors keep the plugin mapping.
        status = 422 if one_shot and _plugin_exception_status(e) == 500 else _plugin_exception_status(e)
        raise HTTPException(status_code=status, detail=f"Audio synthesis failed: {e}") from e
    except Exception as e:
        raise HTTPException(status_code=_plugin_exception_status(e), detail=f"Audio synthesis failed: {e}") from e

    if not isinstance(audio, (bytes, bytearray)):
        raise HTTPException(
            status_code=500,
            detail="TTS backend returned an unexpected type (expected raw bytes).",
        )

    return _audio_response(bytes(audio), media_type=str(content_type or f"audio/{fmt}"))


_AUDIO_SPEECH_STREAM_RESPONSES = {
    200: {
        "description": "Generated audio stream events (JSON Lines).",
        "content": {
            "application/x-ndjson": {
                "schema": {"type": "string"},
                "examples": {
                    "start": {
                        "summary": "Start event",
                        "value": '{"type":"start","content_type":"audio/wav","chunk_format":"wav-segment"}\n',
                    }
                },
            }
        },
    }
}


def _audio_speech_stream_impl(
    request: Request,
    payload: AudioSpeechRequest,
    *,
    path_tts_engine: Optional[str] = None,
):
    data = _model_payload(payload)
    path_provider = _request_provider_value(path_tts_engine)

    input_text = data.get("input")
    if input_text is None:
        input_text = data.get("text")
    if not isinstance(input_text, str) or not input_text.strip():
        raise HTTPException(status_code=422, detail="Missing required field: input (string)")

    voice = data.get("voice")
    voice = str(voice).strip() if isinstance(voice, str) and voice.strip() else None

    fmt = data.get("format")
    if fmt is None:
        fmt = data.get("response_format")
    fmt = str(fmt).strip().lower() if isinstance(fmt, str) and fmt.strip() else "wav"
    if fmt == "wave":
        fmt = "wav"
    if fmt != "wav":
        raise HTTPException(
            status_code=422,
            detail="Streaming TTS currently supports response_format=format=wav only. Use /v1/audio/speech for other formats.",
        )
    if data.get("one_shot") is True:
        raise HTTPException(
            status_code=422,
            detail="one_shot applies to buffered synthesis. Use /v1/audio/speech with one_shot=true.",
        )

    request_provider = path_provider or _request_provider_value(data.get("provider"))
    local_model = None
    model = _optional_text(data.get("model"))
    if path_provider and model and "/" in model:
        _model_provider, model_tail = model.split("/", 1)
        model = model_tail.strip() or None
    if model and _is_local_audio_model(model):
        model = None
    if path_provider and path_provider in _REMOTE_AUDIO_PROVIDER_ALIASES and model and "/" not in model:
        model = f"{path_provider}/{model}"
    elif request_provider and request_provider not in _REMOTE_AUDIO_PROVIDER_ALIASES:
        local_model = model
        model = None
    elif request_provider in {"openai", "openai-compatible"} and model and "/" not in model:
        model = f"{request_provider}/{model}"
    if model:
        provider, _model_name = _parse_model_string(model)
        _guard_unauthenticated_server_provider_key_use(
            provider,
            explicit_provider_key=bool(_provider_api_key_from_request(request)),
            request=request,
        )
        raise HTTPException(
            status_code=501,
            detail="Streaming TTS is not available for remote audio providers yet. Use /v1/audio/speech.",
        )

    core = _voice_core_for_request(request, task="tts", engine=request_provider)
    cancel_event = threading.Event()
    try:
        stream = core.voice.tts_stream(
            str(input_text),
            voice=voice,
            format=fmt,
            speed=_optional_float(data.get("speed"), field="speed"),
            quality_preset=_optional_text(data.get("quality_preset") or data.get("quality")),
            instructions=_optional_text(data.get("instructions")),
            profile=_optional_text(data.get("profile")),
            provider=request_provider,
            model=local_model,
            cancel_event=cancel_event,
        )
    except CapabilityUnavailableError as e:
        raise HTTPException(status_code=501, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=_plugin_exception_status(e), detail=f"Audio stream setup failed: {e}") from e

    def _iter_jsonl():
        yield _tts_stream_jsonl(
            {
                "type": "start",
                "schema": "abstractcore.tts_stream.start.v1",
                "ok": True,
                "content_type": "audio/wav",
                "format": "wav",
                "chunk_format": "wav-segment",
                "transport": "jsonl",
                "provider": request_provider,
                "model": local_model,
            }
        )
        try:
            for event in stream:
                if cancel_event.is_set():
                    break
                if isinstance(event, dict):
                    yield _tts_stream_jsonl(event)
                else:
                    yield _tts_stream_jsonl({"type": "event", "value": str(event)})
        except GeneratorExit:
            cancel_event.set()
            _close_stream_iterator(stream)
            raise
        except Exception as e:
            yield _tts_stream_jsonl(
                {
                    "type": "error",
                    "schema": "abstractcore.tts_stream.error.v1",
                    "ok": False,
                    "error": str(e),
                }
            )
        finally:
            _close_stream_iterator(stream)

    return StreamingResponse(
        _iter_jsonl(),
        media_type="application/x-ndjson",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.post(
    "/audio/speech",
    response_class=Response,
    responses=_AUDIO_SPEECH_RESPONSES,
)
def audio_speech(request: Request, payload: AudioSpeechRequest = Body(...)):
    """OpenAI-compatible TTS endpoint (json with input text).

    Sync-def BY DESIGN (2026-07-19): awaits nothing and calls blocking
    synthesis — as async def it ran ON the event loop and serialized the
    whole server behind one TTS call (head-of-line wedge class). Sync
    handlers run in FastAPI's threadpool.
    """
    return _audio_speech_impl(request, payload)


@router.post(
    "/audio/speech/stream",
    response_class=StreamingResponse,
    responses=_AUDIO_SPEECH_STREAM_RESPONSES,
)
def audio_speech_stream(request: Request, payload: AudioSpeechRequest = Body(...)):
    """Text-to-speech stream endpoint (JSON Lines of audio/progress events)."""
    return _audio_speech_stream_impl(request, payload)


@provider_router.post(
    "/{provider}/v1/audio/speech",
    response_class=Response,
    responses=_AUDIO_SPEECH_RESPONSES,
)
def provider_audio_speech(
    request: Request,
    payload: AudioSpeechRequest = Body(...),
    provider: str = FastAPIPath(
        ...,
        description="TTS engine/provider route prefix, e.g. `piper`, `supertonic`, `openai`, or `openai-compatible`.",
    ),
):
    """Provider-scoped TTS endpoint. The route engine takes precedence over body routing fields."""
    return _audio_speech_impl(request, payload, path_tts_engine=provider)


@provider_router.post(
    "/{provider}/v1/audio/speech/stream",
    response_class=StreamingResponse,
    responses=_AUDIO_SPEECH_STREAM_RESPONSES,
)
def provider_audio_speech_stream(
    request: Request,
    payload: AudioSpeechRequest = Body(...),
    provider: str = FastAPIPath(
        ...,
        description="TTS engine/provider route prefix, e.g. `piper`, `supertonic`, `openai`, or `openai-compatible`.",
    ),
):
    """Provider-scoped streaming TTS endpoint. The route engine takes precedence over body routing fields."""
    return _audio_speech_stream_impl(request, payload, path_tts_engine=provider)


@router.post("/voice/clone")
async def voice_clone(
    request: Request,
    file: UploadFile = File(..., description="Reference voice audio file, commonly WAV/FLAC/OGG/MP3/M4A/WEBM."),
    model: Optional[str] = Form(
        default=None,
        description=(
            "Optional provider/model id for remote voice-clone routing. Use "
            "`openai-compatible/default` for an AbstractVoice-compatible server, or "
            "`openai/default` for OpenAI custom voice creation where available. "
            "If omitted, AbstractCore delegates to the local abstractvoice plugin path."
        ),
        examples=["openai-compatible/default"],
    ),
    provider: Optional[str] = Form(
        default=None,
        description=(
            "Optional provider/engine hint. Use this for local clone routing such as "
            "`omnivoice` or `f5-tts`, or remote routing such as `openai-compatible`."
        ),
        examples=["omnivoice"],
    ),
    name: Optional[str] = Form(default=None, description="Friendly cloned voice name.", examples=["my_voice"]),
    reference_text: Optional[str] = Form(default=None, description="Transcript of the reference audio when available.", examples=["Hello from AbstractCore voice cloning."]),
    language: Optional[str] = Form(
        default=None,
        description=(
            "Language of the recording (ISO 639-1). When omitted, the cloner identifies it from the "
            "transcript. Local cloning needs abstractvoice>=0.19.0 to record it; remote "
            "AbstractVoice-compatible servers receive it as a form field."
        ),
        examples=["fr"],
    ),
    validate: Optional[bool] = Form(default=None, description="Ask compatible clone servers to validate the clone before returning.", examples=[True]),
    base_url: Optional[str] = Form(
        default=None,
        description=(
            "Optional request-level base URL for OpenAI-compatible voice endpoints. "
            "Loopback URLs are allowed by default; non-loopback URLs require "
            "ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
        examples=["http://127.0.0.1:5000/v1"],
    ),
    clone_path: Optional[str] = Form(
        default=None,
        description=(
            "Optional provider-specific clone path. Defaults to `/voice/clone` for "
            "OpenAI-compatible servers and `/audio/voices` for OpenAI."
        ),
        examples=["/voice/clone"],
    ),
    file_field: Optional[str] = Form(
        default=None,
        description="Optional provider-specific multipart file field. Defaults to `file`; OpenAI uses `audio_sample`.",
        examples=["file"],
    ),
    consent: Optional[str] = Form(default=None, description="Optional provider-specific consent id for custom voice creation.", examples=["consent_123"]),
):
    """AbstractVoice-compatible voice-clone endpoint.

    `/v1/voice/clone` is an extension route. It mirrors AbstractVoice's
    compatible server contract and returns the upstream/local clone JSON.
    """
    try:
        audio_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded audio file: {e}") from e
    _enforce_audio_size(bytes(audio_bytes))

    request_provider, model, local_model = _resolve_audio_request_routing(model=model, provider=provider)
    if request_provider in _REMOTE_AUDIO_PROVIDER_ALIASES and not model:
        model = f"{request_provider}/default"

    filename = str(getattr(file, "filename", "") or "reference.wav")
    content_type = str(getattr(file, "content_type", "") or "audio/wav")

    if model:
        provider, model_name = _parse_model_string(model)
        provider_api_key = _provider_api_key_from_request(request)
        base_url_s = _validate_request_base_url(base_url)
        _guard_unauthenticated_server_provider_key_use(
            provider,
            explicit_provider_key=bool(provider_api_key),
            request=request,
        )
        try:
            audio_provider = _create_audio_provider(provider, model_name, api_key=provider_api_key, base_url=base_url_s)
            path = _optional_text(clone_path)
            if path is None:
                path = "/audio/voices" if provider == "openai" else "/voice/clone"
            field = _optional_text(file_field)
            if field is None:
                field = "audio_sample" if provider == "openai" else "file"
            out = audio_provider.clone_voice(
                bytes(audio_bytes),
                filename=filename,
                content_type=content_type,
                name=_optional_text(name),
                reference_text=_optional_text(reference_text),
                validate=validate,
                clone_path=path,
                language=_optional_text(language),
                file_field=field,
                consent=_optional_text(consent),
            )
        except Exception as e:
            raise HTTPException(status_code=_provider_exception_status(e), detail=f"Voice clone failed: {e}") from e
        return out

    core = _voice_core_for_request(request, task="clone", engine=request_provider)
    language_s = _optional_text(language)
    try:
        out = core.voice.clone(
            bytes(audio_bytes),
            # Only when stated: an absent language keeps the backend's own
            # identification (and the call unchanged for older plugins).
            **({"language": language_s} if language_s else {}),
            name=_optional_text(name),
            reference_text=_optional_text(reference_text),
            consent=_optional_text(consent),
            validate=validate,
            provider=request_provider,
            model=local_model,
            tts_model=local_model,
            # Request wins; then the config-first behavior config (route
            # options / env #FALLBACK) — a direct os.getenv here bypassed the
            # dm#177 repair and kept the clone engine incident-class.
            cloning_engine=request_provider or _capability_config().get("voice_cloning_engine") or None,
        )
        if isinstance(out, dict):
            out.setdefault("ok", True)
            return out
        voice_id = str(out if isinstance(out, str) else (getattr(out, "resource_id", "") or getattr(out, "voice_id", "") or "")).strip()
        if not voice_id:
            raise RuntimeError("Voice clone backend did not return a usable voice id.")
        metadata = getattr(out, "metadata", None)
        info = dict(metadata or {}) if isinstance(metadata, dict) else {}
        if not info:
            # The stored record (name, engine, reference_text, meta), as GET /v1/voice/clones/{id}
            # returns it. A backend without record lookup still created the voice: answer with the id.
            try:
                info = core.voice.get_cloned_voice(voice_id)
            except Exception:  # the voice exists; a failed lookup must not read as a failed clone
                info = {}
        return {"ok": True, "id": voice_id, "voice_id": voice_id, "voice": info}
    except CapabilityUnavailableError as e:
        raise HTTPException(status_code=501, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=_plugin_exception_status(e), detail=f"Voice clone failed: {e}") from e


@provider_router.post("/{provider}/v1/voice/clone")
async def provider_voice_clone(
    request: Request,
    provider: str = FastAPIPath(
        ...,
        description="Voice-clone provider route prefix, e.g. `openai-compatible` or `openai`.",
    ),
    file: UploadFile = File(..., description="Reference voice audio file, commonly WAV/FLAC/OGG/MP3/M4A/WEBM."),
    model: Optional[str] = Form(
        default=None,
        description="Optional unprefixed model id for the provider route. Defaults to `default` when omitted.",
        examples=["default"],
    ),
    provider_hint: Optional[str] = Form(
        default=None,
        alias="provider",
        description="Optional provider/engine hint. The route provider takes precedence when both are set.",
        examples=["openai-compatible"],
    ),
    name: Optional[str] = Form(default=None, description="Friendly cloned voice name.", examples=["my_voice"]),
    reference_text: Optional[str] = Form(default=None, description="Transcript of the reference audio when available.", examples=["Hello from AbstractCore voice cloning."]),
    language: Optional[str] = Form(
        default=None,
        description=(
            "Language of the recording (ISO 639-1). When omitted, the cloner identifies it from the "
            "transcript. Local cloning needs abstractvoice>=0.19.0 to record it; remote "
            "AbstractVoice-compatible servers receive it as a form field."
        ),
        examples=["fr"],
    ),
    validate: Optional[bool] = Form(default=None, description="Ask compatible clone servers to validate the clone before returning.", examples=[True]),
    base_url: Optional[str] = Form(
        default=None,
        description=(
            "Optional request-level base URL for OpenAI-compatible voice endpoints. "
            "Loopback URLs are allowed by default; non-loopback URLs require "
            "ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST."
        ),
        examples=["http://127.0.0.1:5000/v1"],
    ),
    clone_path: Optional[str] = Form(
        default=None,
        description="Optional provider-specific clone path.",
        examples=["/voice/clone"],
    ),
    file_field: Optional[str] = Form(
        default=None,
        description="Optional provider-specific multipart file field.",
        examples=["file"],
    ),
    consent: Optional[str] = Form(default=None, description="Optional provider-specific consent id for custom voice creation.", examples=["consent_123"]),
):
    """Provider-scoped voice-clone endpoint."""
    provider_s = _request_provider_value(provider_hint or provider)
    model_s = _optional_text(model)
    if provider_s in _REMOTE_AUDIO_PROVIDER_ALIASES and not model_s:
        model_s = "default"
    return await voice_clone(
        request=request,
        file=file,
        model=model_s,
        provider=provider_s,
        name=name,
        reference_text=reference_text,
        language=language,
        validate=validate,
        base_url=base_url,
        clone_path=clone_path,
        file_field=file_field,
        consent=consent,
    )


_AUDIO_MUSIC_RESPONSES = {
    200: {
        "description": "Generated music/audio bytes.",
        "content": {
            "audio/wav": _AUDIO_BINARY_RESPONSE,
            "audio/mpeg": _AUDIO_BINARY_RESPONSE,
            "audio/mp3": _AUDIO_BINARY_RESPONSE,
            "audio/flac": _AUDIO_BINARY_RESPONSE,
            "application/octet-stream": _AUDIO_BINARY_RESPONSE,
        },
        "headers": {
            "X-AbstractCore-Music-Backend": {
                "description": "The registered music backend that ran (e.g. `abstractmusic:minimax-music3`).",
                "schema": {"type": "string"},
            },
            "X-AbstractCore-Music-Model": {
                "description": "The model the backend reports it ran by (absent when it reports none; for a remote API the id the request ran by, the checkpoint the service names being `metadata.served_model_id`); printable ASCII, non-ASCII percent-encoded, at most 1 KiB.",
                "schema": {"type": "string"},
            },
            "X-AbstractCore-Music-Metadata": {
                "description": (
                    "The backend's own report of the run as compact ASCII JSON (AbstractMusic: model_id, "
                    "model_id_source, backend, runtime, settings_sources, ...), at most 4 KiB: over it, the "
                    "keys that fit, in order of usefulness, plus `truncated: true` and `omitted` (the keys left "
                    "out). The whole report is in the JSON answer (`Accept: application/json`)."
                ),
                "schema": {"type": "string"},
            },
        },
    }
}
_AUDIO_MUSIC_RESPONSES[200]["content"]["application/json"] = {
    "schema": {
        "type": "object",
        "description": (
            "Sent when the request's `Accept` header names `application/json` and no `audio/*` type: the audio as "
            "base64 with the full report, uncapped."
        ),
        "properties": {
            "audio_base64": {"type": "string", "description": "The generated audio bytes, base64."},
            "content_type": {"type": "string", "description": "The audio's MIME type (`audio/wav`, `audio/mpeg`, `audio/flac`)."},
            "format": {"type": ["string", "null"], "description": "`wav`, `mp3` or `flac` when known."},
            "backend_id": {"type": ["string", "null"], "description": "The registered music backend that ran."},
            "model": {"type": ["string", "null"], "description": "The model that ran, as the backend reports it."},
            "metadata": {"type": "object", "description": "The backend's own report of the run, whole."},
        },
        "required": ["audio_base64", "content_type", "metadata"],
    }
}


# ---------------------------------------------------------------------------
# Languages, cloned-voice management and voice design (AbstractVoice extensions)
#
# Listings follow the discovery rule (`guard_catalog_credentials`): the cloned-voice
# listing goes through the voice catalog, which may probe remote providers.
# Changes to the local voice store and voice design spend no provider key, so a
# caller's provider key does not authorize them: server auth does, or the
# explicit unauthenticated mode (`_require_server_operator`).
# ---------------------------------------------------------------------------


class VoiceDesignRequest(BaseModel):
    """Create a reusable voice from a written description."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "description": "A calm, warm female voice in her thirties, clear and friendly.",
                    "name": "Mira",
                    "language": "en",
                    "text": None,
                }
            ]
        }
    )

    description: str = Field(
        ...,
        description=(
            "What the voice sounds like. State the sex explicitly, in the reference language when it "
            "is not English."
        ),
        examples=["A calm, warm female voice in her thirties, clear and friendly."],
    )
    name: Optional[str] = Field(default=None, description="Friendly name for the voice.", examples=["Mira"])
    language: Optional[str] = Field(
        default=None,
        description="Language the reference is read in: en, fr, es, de, it, pt, ru, zh, ja or ko. Defaults to the backend's language when supported, else en.",
        examples=["en"],
    )
    text: Optional[str] = Field(default=None, description="Optional reference text replacing the built-in one for that language.")


class ClonedVoiceUpdateRequest(BaseModel):
    """Fields of a cloned voice that can be changed; send at least one."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"name": "Grace", "reference_text": None}]}
    )

    name: Optional[str] = Field(default=None, description="New name; the voice id is unchanged.", examples=["Grace"])
    reference_text: Optional[str] = Field(
        default=None,
        description="Corrected transcript of the voice's reference audio (a wrong one degrades cloned speech).",
    )


def _require_server_operator(request: Request, *, action: str) -> None:
    """Refuse (401) a voice-store change or a design run without server auth."""
    if _request_has_server_auth(request) or _server_allows_unauthenticated():
        return
    raise HTTPException(
        status_code=401,
        detail=(
            f"{action} changes this server's voices and needs server authentication: set "
            "ABSTRACTCORE_AUTH_TOKEN and send Authorization: Bearer <server-token>. A provider key "
            "does not authorize it."
        ),
        headers={"WWW-Authenticate": "Bearer"},
    )


def _voice_plugin_error(exc: Exception, *, action: str) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, CapabilityUnavailableError):
        return HTTPException(status_code=501, detail=str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=f"{action} failed: {exc.args[0] if exc.args else exc}")
    if isinstance(exc, ValueError):
        # These routes take caller input only (ids, names, descriptions); the plugin
        # raises ValueError for input it refuses.
        return HTTPException(status_code=422, detail=f"{action} failed: {exc}")
    return HTTPException(status_code=_plugin_exception_status(exc), detail=f"{action} failed: {exc}")


@router.get("/audio/languages")
def audio_languages(
    request: Request,
    kind: Optional[str] = Query(default=None, description="`tts`, `stt` or `cloning`; all three when omitted."),
    provider: Optional[str] = Query(default=None, description="One engine, e.g. `qwen3-tts` or `faster-whisper`."),
) -> Dict[str, Any]:
    """Languages each voice engine accepts, read without loading any model.

    Returns `{"languages": {kind: {provider: {provider, languages, open, declared}}}}`.
    `open` marks remote providers that decide their own languages; `declared: false`
    marks an engine that publishes no list. Unknown `provider`: 404; unknown `kind`: 422.
    """
    try:
        core = _audio_catalog_core(request, base_url=None, api_key=None)
        languages = core.voice.list_languages(kind=kind, provider=provider)
    except Exception as e:
        raise _voice_plugin_error(e, action="Language listing") from e
    return {"languages": languages, "source": "abstractvoice"}


@router.get("/voice/clones")
def voice_clones(
    request: Request,
    provider: Optional[str] = Query(default=None, description="Optional cloning engine filter, e.g. `qwen3-tts`."),
    model: Optional[str] = Query(default=None, description="Optional model filter."),
    language: Optional[str] = Query(default=None, description="Keep the voices that can speak this language; native speakers first."),
) -> Dict[str, Any]:
    """Cloned voices, including designed and built-in ones (`tags.builtin`, `tags.designed`)."""
    try:
        core = _audio_catalog_core(request, base_url=None, api_key=None)
        voices = core.voice.list_cloned_voices(provider=provider, model=model, language=language)
    except Exception as e:
        raise _voice_plugin_error(e, action="Cloned-voice listing") from e
    return {"voices": voices, "count": len(voices)}


@router.get("/voice/clones/{voice_id}")
def voice_clone_get(voice_id: str = FastAPIPath(..., description="Cloned voice id.")) -> Dict[str, Any]:
    """One cloned voice's stored record (`voice_id`, `name`, `engine`, `reference_text`, `meta`)."""
    try:
        return _get_capability_core().voice.get_cloned_voice(voice_id)
    except Exception as e:
        raise _voice_plugin_error(e, action="Cloned-voice lookup") from e


@router.patch("/voice/clones/{voice_id}")
def voice_clone_update(
    request: Request,
    payload: ClonedVoiceUpdateRequest = Body(...),
    voice_id: str = FastAPIPath(..., description="Cloned voice id."),
) -> Dict[str, Any]:
    """Rename a cloned voice and/or replace its reference transcript; returns the updated record.

    Both fields are checked before either is applied.
    """
    _require_server_operator(request, action="Updating a cloned voice")
    name, reference_text = payload.name, payload.reference_text
    if name is None and reference_text is None:
        raise HTTPException(status_code=422, detail="Send `name` and/or `reference_text`.")
    for field, value in (("name", name), ("reference_text", reference_text)):
        if value is not None and not value.strip():
            raise HTTPException(status_code=422, detail=f"`{field}` must not be empty.")
    voice = _get_capability_core().voice
    try:
        voice.get_cloned_voice(voice_id)  # unknown id: 404 before any change
        out: Dict[str, Any] = {}
        if name is not None:
            out = voice.rename_cloned_voice(voice_id, name)
        if reference_text is not None:
            out = voice.set_cloned_voice_reference_text(voice_id, reference_text)
        return out
    except Exception as e:
        raise _voice_plugin_error(e, action="Cloned-voice update") from e


@router.delete("/voice/clones/{voice_id}")
def voice_clone_delete(request: Request, voice_id: str = FastAPIPath(..., description="Cloned voice id.")) -> Dict[str, Any]:
    """Delete a cloned voice and its reference audio. Built-in voices are read-only (422)."""
    _require_server_operator(request, action="Deleting a cloned voice")
    try:
        return _get_capability_core().voice.delete_cloned_voice(voice_id)
    except Exception as e:
        raise _voice_plugin_error(e, action="Cloned-voice deletion") from e


@router.post("/voice/design")
def voice_design(request: Request, payload: VoiceDesignRequest = Body(...)) -> Dict[str, Any]:
    """Create a reusable voice from a written description, with no recording.

    AbstractVoice renders a reference with Qwen3-TTS 1.7B VoiceDesign and clones it with
    Qwen3-TTS 1.7B Base; the voice is stored as a cloned voice, so `/v1/audio/speech`
    uses it with `voice=<voice_id>`. Needs `abstractvoice[qwen3-tts]` and
    `abstractvoice[stt]`. Sync-def: synthesis blocks, so it runs in the threadpool.
    """
    _require_server_operator(request, action="Designing a voice")
    if not payload.description.strip():
        raise HTTPException(status_code=422, detail="`description` must not be empty.")
    try:
        return _get_capability_core().voice.design_voice(
            payload.description,
            name=_optional_text(payload.name),
            language=_optional_text(payload.language),
            text=_optional_text(payload.text),
        )
    except Exception as e:
        raise _voice_plugin_error(e, action="Voice design") from e


def _audio_music_impl(request: Request, payload: AudioMusicRequest, *, path_provider: Optional[str] = None):
    """Text-to-music endpoint (extension; no official OpenAI equivalent).

    Delegates to the `music` capability plugin (typically `abstractmusic`).
    Returns raw audio bytes.

    Sync-def BY DESIGN (2026-07-19, abstract3d's adversary on the scene3d
    twin): this handler awaits nothing and calls BLOCKING generation — as
    `async def` it ran ON the event loop, serializing every server request
    behind one generation for minutes. Sync handlers run in FastAPI's
    threadpool; do not "modernize" back to async without adding a real
    off-loop dispatch.
    """

    data = _model_payload(payload)
    refuse_unread_selectors(request, data)

    prompt = data.get("prompt")
    if prompt is None:
        prompt = data.get("input")
    if prompt is None:
        prompt = data.get("text")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(status_code=422, detail="Missing required field: prompt (string)")

    lyrics = data.get("lyrics")
    lyrics = str(lyrics) if isinstance(lyrics, str) else None

    fmt = data.get("format")
    response_format = data.get("response_format")
    if fmt is None:
        fmt = response_format
    # No format named: none is sent, the backend's own default applies (ElevenLabs Music
    # writes MP3 only), and the response's Content-Type says what came back.
    fmt = str(fmt).strip().lower() if isinstance(fmt, str) and fmt.strip() else None
    response_format = str(response_format).strip().lower() if isinstance(response_format, str) and response_format.strip() else None
    if fmt is not None and fmt not in {"wav", "mp3", "flac"}:
        raise HTTPException(status_code=422, detail="format must be one of: wav, mp3, flac.")
    if fmt is not None and response_format is not None and fmt != response_format:
        raise HTTPException(status_code=400, detail="format and response_format disagree; send one.")

    output_spec = {
        k: v
        for k, v in data.items()
        if k
        not in {
            "prompt",
            "input",
            "text",
            "lyrics",
            "format",
            "response_format",
            "task",
            *_MUSIC_LOAD_TIME_CONFIG,  # applied to the capability core, not request fields
        }
        and v is not None
    }
    output_spec.update({"modality": "music", "lyrics": lyrics})
    if data.get("task"):
        # Named: resolved or refused by the music facade. Not named: the selected model's own
        # task runs (a sound-effect model makes a sound effect), answered from the `sound` output.
        output_spec["task"] = str(data["task"])
    if fmt is not None:
        output_spec["format"] = fmt
    if data.get("duration_s") is not None:
        output_spec["duration_s"] = _optional_float(data.get("duration_s"), field="duration_s")
    if data.get("seconds") is not None:
        output_spec["seconds"] = _optional_float(data.get("seconds"), field="seconds")
    for length_key in ("duration_s", "seconds"):
        length = output_spec.get(length_key)
        if length is not None and not (math.isfinite(length) and length > 0):
            raise HTTPException(status_code=400, detail=f"{length_key} must be a positive number of seconds.")
    if output_spec.get("seconds") is not None and output_spec.get("duration_s") is not None:
        if output_spec["seconds"] != output_spec["duration_s"]:
            raise HTTPException(status_code=400, detail="seconds and duration_s disagree; send one.")
        output_spec.pop("duration_s")
    if data.get("guidance_scale") is not None:
        output_spec["guidance_scale"] = _optional_float(data.get("guidance_scale"), field="guidance_scale")
    if data.get("num_inference_steps") is not None:
        output_spec["num_inference_steps"] = _optional_int(data.get("num_inference_steps"), field="num_inference_steps")
    if data.get("seed") is not None:
        output_spec["seed"] = _optional_int(data.get("seed"), field="seed")

    caller_key = _provider_api_key_from_request(request)
    guard_music_credentials(request=request, explicit_provider_key=bool(caller_key), config=_capability_config())
    # The selected backend (body `provider` or route prefix) is pinned for the
    # call: the registry runs exactly it or refuses, never another backend.
    # Resolved after the credential guard, so a refused request learns nothing
    # about the registered backends.
    selected_backend = _requested_music_backend(data, path_provider=path_provider)  # 400/501 when it selects none
    if selected_backend is not None:
        output_spec["provider"] = selected_backend  # body provider/backend and prefix, reconciled
        output_spec.pop("backend", None)
    core = _music_capability_core_for_request(data, backend=selected_backend, caller_key=caller_key)
    try:
        result = core.generate(text=str(prompt), output=output_spec)
        # A sound effect (task text_to_audio) comes back under `sound`, music under `music`.
        outputs = getattr(result, "outputs", {}) or {}
        music_items = outputs.get("music") or outputs.get("sound") or []
        music_item = music_items[0] if music_items else None
        audio = getattr(music_item, "data", None)
        content_type = getattr(music_item, "content_type", None)
    except Exception as e:
        refused = refusal_http_exception(e, str(e))
        if refused is not None:
            raise refused from e
        if isinstance(e, CapabilityUnavailableError):
            raise HTTPException(status_code=501, detail=str(e)) from e
        raise HTTPException(status_code=_plugin_exception_status(e), detail=f"Music generation failed: {e}") from e

    if not isinstance(audio, (bytes, bytearray)):
        raise HTTPException(status_code=500, detail="Music backend returned an unexpected type (expected raw bytes).")

    if _wants_json(request):
        # The JSON answer: the audio as base64 and the whole report, no header cap.
        import base64

        from fastapi.responses import JSONResponse

        metadata = getattr(music_item, "metadata", None)
        return JSONResponse(
            {
                "audio_base64": base64.b64encode(bytes(audio)).decode("ascii"),
                "content_type": _safe_content_type(content_type),
                "format": getattr(music_item, "format", None),
                "backend_id": getattr(music_item, "backend_id", None),
                "model": getattr(music_item, "model", None),
                "metadata": json.loads(json.dumps(metadata, default=str)) if isinstance(metadata, dict) else {},
            }
        )
    # Reporting never turns a finished generation into an error: headers are bounded,
    # sanitized, and left out when they cannot be written.
    try:
        headers = _music_result_headers(music_item)
    except Exception:  # pragma: no cover - defensive: a reporting problem is not a failure
        headers = {}
    return Response(content=bytes(audio), media_type=_safe_content_type(content_type), headers=headers)


def _wants_json(request: Request) -> bool:
    """True when the request's `Accept` header names `application/json` (or a `+json` type) and
    no `audio/*` type: the caller wants the JSON answer (audio as base64, the whole report),
    not the audio bytes. `*/*` alone (curl's default) is the audio."""
    accept = str(request.headers.get("accept") or "")
    types = [part.split(";", 1)[0].strip().lower() for part in accept.split(",") if part.strip()]
    wants_json = any(t == "application/json" or t.endswith("+json") for t in types)
    wants_audio = any(t.startswith("audio/") for t in types)
    return wants_json and not wants_audio


#: Response headers that say what ran (the body stays the audio bytes, unchanged).
MUSIC_BACKEND_HEADER = "X-AbstractCore-Music-Backend"
MUSIC_MODEL_HEADER = "X-AbstractCore-Music-Model"
MUSIC_METADATA_HEADER = "X-AbstractCore-Music-Metadata"
_HEADER_VALUE_MAX = 1024
_METADATA_HEADER_MAX = 4096


def _header_value(value: Any, limit: int = _HEADER_VALUE_MAX) -> Optional[str]:
    """A header-safe value: printable ASCII only (anything else percent-encoded, control
    characters included), at most `limit` characters; None when empty or too long."""
    import urllib.parse

    if not isinstance(value, str) or not value.strip():
        return None
    text = urllib.parse.quote(value.strip(), safe="".join(chr(c) for c in range(0x20, 0x7F) if chr(c) not in "%"))
    return text if len(text) <= limit else None


def _safe_content_type(value: Any) -> str:
    """`type/subtype` (with optional `; params` of safe characters), else application/octet-stream."""
    import re

    text = value.strip() if isinstance(value, str) else ""
    # Spaces only between parameters: no control character (CR, LF, tab) is admitted.
    if re.fullmatch(r"[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+( *; *[A-Za-z0-9!#$&^_.+=\"-]+)*", text):
        return text
    return "application/octet-stream"


#: The metadata keys kept first when the report does not fit its header (what a reader
#: needs most: what ran, from where, how long), then the rest alphabetically.
_METADATA_PRIORITY = (
    "model_id", "model_id_source", "backend", "runtime", "task", "duration_s", "duration_source",
    "seed", "format", "sample_rate", "device", "dtype", "settings_sources",
)


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True, default=str)


def _bounded_metadata(metadata: Dict[str, Any], limit: int = _METADATA_HEADER_MAX) -> Optional[str]:
    """The metadata as a header value within `limit`: whole when it fits, else the keys that
    fit, taken in `_METADATA_PRIORITY` order then alphabetically, with `truncated: true` and
    `omitted` (the keys left out) so a reader knows the report is partial and where the whole
    one is (the JSON answer). None only when not even the marker fits."""
    try:
        safe = _header_value(_compact_json(metadata), limit)
    except (TypeError, ValueError):
        return None
    if safe:
        return safe
    order = [k for k in _METADATA_PRIORITY if k in metadata] + sorted(k for k in metadata if k not in _METADATA_PRIORITY)

    def name(key: str) -> str:  # a key name is itself bounded in the `omitted` list
        return key if len(key) <= 80 else key[:77] + "..."

    def marked(kept: Dict[str, Any]) -> Dict[str, Any]:
        return dict(kept, truncated=True, omitted=[name(k) for k in order if k not in kept])

    kept: Dict[str, Any] = {}
    for key in order:
        trial = dict(kept, **{key: metadata[key]})
        if _header_value(_compact_json(marked(trial)), limit):
            kept = trial
    value = _header_value(_compact_json(marked(kept)), limit)
    if value is None:  # not even the key names fit: say how many were left out
        value = _header_value(_compact_json(dict(kept, truncated=True, omitted_count=len(order) - len(kept))), limit)
    return value


def _music_result_headers(item: Any) -> Dict[str, str]:
    """`X-AbstractCore-Music-Backend` (the backend the registry selected), `-Model` (the
    model the backend reported it ran; absent when it reported none) and `-Metadata` (the
    backend's own report as compact ASCII JSON). Each value is printable ASCII (non-ASCII
    percent-encoded, no control characters); Backend and Model are capped at 1 KiB and left
    out over it; the metadata is bounded to 4 KiB (`_bounded_metadata`: the keys that fit,
    marked `truncated`), never dropped whole."""
    headers: Dict[str, str] = {}
    for name, value in ((MUSIC_BACKEND_HEADER, getattr(item, "backend_id", None)), (MUSIC_MODEL_HEADER, getattr(item, "model", None))):
        safe = _header_value(value)
        if safe:
            headers[name] = safe
    metadata = getattr(item, "metadata", None)
    if isinstance(metadata, dict) and metadata:
        safe = _bounded_metadata(metadata)
        if safe:
            headers[MUSIC_METADATA_HEADER] = safe
    return headers


@router.post(
    "/audio/music",
    response_class=Response,
    responses=_AUDIO_MUSIC_RESPONSES,
)
def audio_music(request: Request, payload: AudioMusicRequest = Body(...)):
    return _audio_music_impl(request, payload)


@provider_router.post(
    "/{provider}/v1/audio/music",
    response_class=Response,
    responses=_AUDIO_MUSIC_RESPONSES,
)
def provider_audio_music(
    request: Request,
    payload: AudioMusicRequest = Body(...),
    provider: str = FastAPIPath(
        ...,
        description="Music backend route prefix, e.g. `acemusic`, `acestep`, `stable-audio`, or `diffusers`.",
    ),
):
    return _audio_music_impl(request, payload, path_provider=provider)
