"""
JSON-based architecture detection system.

Loads architecture formats and model capabilities from JSON assets
to determine how to communicate with different models.
"""

import json
import os
import re
from typing import Dict, Any, Optional, List
from pathlib import Path
from ..utils.structured_logging import get_logger

logger = get_logger(__name__)

# Cache for loaded JSON data
_architecture_formats: Optional[Dict[str, Any]] = None
_model_capabilities: Optional[Dict[str, Any]] = None

# Cache for resolved model names and architectures to reduce redundant logging
_resolved_aliases_cache: Dict[str, str] = {}
_detected_architectures_cache: Dict[str, str] = {}
# Cache to avoid repeating default-capabilities warnings for the same unknown model.
_default_capabilities_warning_cache: set[str] = set()


# Some callers pass provider/model as a single string (e.g. "lmstudio/qwen/qwen3-next-80b").
# For capability lookup we want the underlying model id, not the provider prefix.
_KNOWN_PROVIDER_PREFIXES = {
    "anthropic",
    "azure",
    "bedrock",
    "fireworks",
    "gemini",
    "google",
    "groq",
    "huggingface",
    "lmstudio",
    "local",
    "mlx",
    "nvidia",
    "ollama",
    "openai",
    "openai-compatible",
    "openrouter",
    "portkey",
    "together",
    "vllm",
}

_VARIANT_EXTENSION_RE = re.compile(r"(?i)\.(?:gguf|safetensors|bin)$")
_VARIANT_TOKEN_RE = re.compile(
    r"(?i)^(?:"
    r"gguf|mlx|awq|gptq|bnb|quant|quantized|"
    r"(?:nv|mx)?fp\d+|bf\d+|f(?:16|32|64)|int\d+|uint\d+|nf4|"
    r"[1-9]bit|(?:i|t)?q[1-8](?:_[a-z0-9]+)*|"
    # MLX quantizer markers: mlx-community "OptiQ" (always followed by "-Nbit") and the
    # "oQ4e"/"oQ2e" mixed-affine tags used by Jundot and mlx-community conversions.
    r"optiq|oq[1-8]e?|"
    # mradermacher imatrix markers ("-i1-GGUF", "-imatrix").
    r"i1|imatrix|"
    # Google QAT / compressed-tensors packagings ("-it-qat-q4_0-gguf", "-it-qat-w4a16-ct",
    # "-it-qat-q4_0-unquantized", "-it-qat-mobile-transformers").
    r"qat|unquantized|ct|mobile|transformers|w\d+a\d+(?:c\d+)?"
    r")$"
)
# A quant tag after a colon: Ollama / LM Studio / `hf.co/org/repo:TAG` ids such as
# "unsloth/Qwen3.8-27B-GGUF:Q4_K_M", "...-GGUF:UD-Q4_K_XL" or "...:latest". Stripped before
# the trailing-token walk so the repo name is normalized like any other variant.
_COLON_QUANT_TAG_RE = re.compile(r"(?i):(?:ud-)?(?:(?:i|t)?q[1-8](?:_[a-z0-9]+)*|(?:nv|mx)?fp\d+|bf\d+|f(?:16|32)|[1-9]bit|latest)$")
# bartowski / mradermacher style "Org_Model-GGUF": the upstream org folded into the repo
# name with an underscore. Only a plain org-looking head is split off.
_UNDERSCORED_ORG_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z0-9.-]{1,40})_(?=[A-Za-z0-9])")
_TRAILING_VARIANT_SEGMENT_RE = re.compile(r"(?i)([-_.@])([a-z0-9_]+)$")
_MAX_TRAILING_VARIANT_TOKENS = 6
_FORMAT_VARIANT_TOKENS = {
    "gguf",
    "safetensors",
    "bin",
    "mlx",
    "awq",
    "gptq",
    "bnb",
    "quant",
    "quantized",
}


def _strip_provider_prefix(model_name: str) -> str:
    s = str(model_name or "").strip()
    if not s or "/" not in s:
        return s
    head, rest = s.split("/", 1)
    if head.strip().lower() in _KNOWN_PROVIDER_PREFIXES and rest.strip():
        return rest.strip()
    return s


def _variant_normalizations(name: str) -> List[str]:
    """Return normalized names with trailing precision/quantization/format tags removed."""
    s = str(name or "").strip()
    if not s:
        return []

    out: List[str] = []
    seen: set[str] = set()

    def _add(candidate: str) -> None:
        candidate = str(candidate or "").strip()
        if candidate and candidate not in seen:
            seen.add(candidate)
            out.append(candidate)

    def _is_variant_token(token: str) -> bool:
        return bool(_VARIANT_TOKEN_RE.fullmatch(str(token or "").strip()))

    _add(s)

    working = s
    tag_match = _COLON_QUANT_TAG_RE.search(working)
    if tag_match:
        working = working[:tag_match.start()]
        _add(working)
    trailing_tokens_reversed: List[tuple[str, str]] = []

    extension_match = _VARIANT_EXTENSION_RE.search(working)
    if extension_match:
        trailing_tokens_reversed.append((".", extension_match.group(0)[1:]))
        working = working[:extension_match.start()]

    while True:
        match = _TRAILING_VARIANT_SEGMENT_RE.search(working)
        if not match:
            break
        token = match.group(2)
        # Unsloth's UD marks a quant family only when it precedes an already
        # removed precision suffix; a model/fine-tune ending in UD is not a quant.
        ud_quant = token.lower() == "ud" and any(re.match(r"(?i)^(?:i|t)?q[1-8]", t) for _, t in trailing_tokens_reversed)
        if not _is_variant_token(token) and not ud_quant:
            break
        if len(trailing_tokens_reversed) >= _MAX_TRAILING_VARIANT_TOKENS:
            # The subset walk below is 2^n; real repo names carry at most four or
            # five tags, and an adversarial name must not stall capability lookup.
            break
        trailing_tokens_reversed.append((match.group(1), token))
        working = working[:match.start()].rstrip(".-_@")

    base = working.rstrip(".-_@")
    if not base or not trailing_tokens_reversed:
        return out

    trailing_tokens = list(reversed(trailing_tokens_reversed))

    subset_candidates: List[tuple[tuple[int, int, int, int], str]] = []
    full_mask = (1 << len(trailing_tokens)) - 1
    for mask in range(full_mask):
        parts = [base]
        selected_tokens: List[str] = []
        selected_indices: List[int] = []
        for idx, (sep, token) in enumerate(trailing_tokens):
            if mask & (1 << idx):
                parts.append(f"{sep}{token}")
                selected_tokens.append(token.lower())
                selected_indices.append(idx)

        candidate = "".join(parts)
        has_format = int(any(token in _FORMAT_VARIANT_TOKENS for token in selected_tokens))
        format_count = sum(1 for token in selected_tokens if token in _FORMAT_VARIANT_TOKENS)
        rightmost_index = max(selected_indices, default=-1)
        subset_candidates.append(((has_format, format_count, len(selected_indices), rightmost_index), candidate))

    for _, candidate in sorted(subset_candidates, key=lambda item: item[0], reverse=True):
        _add(candidate)

    return out


def _load_json_assets():
    """Load architecture formats and model capabilities from JSON files."""
    global _architecture_formats, _model_capabilities

    if _architecture_formats is not None and _model_capabilities is not None:
        return

    # Get the assets directory path
    current_dir = Path(__file__).parent.parent
    assets_dir = current_dir / "assets"

    # Load architecture formats
    arch_file = assets_dir / "architecture_formats.json"
    if arch_file.exists():
        with open(arch_file, 'r', encoding='utf-8') as f:
            _architecture_formats = json.load(f)
    else:
        logger.warning(f"Architecture formats file not found: {arch_file}")
        _architecture_formats = {"architectures": {}}

    # Load model capabilities
    cap_file = assets_dir / "model_capabilities.json"
    if cap_file.exists():
        with open(cap_file, 'r', encoding='utf-8') as f:
            _model_capabilities = json.load(f)
    else:
        logger.warning(f"Model capabilities file not found: {cap_file}")
        _model_capabilities = {"models": {}, "default_capabilities": {}}


def detect_architecture(model_name: str) -> str:
    """
    Detect model architecture from model name using JSON patterns.

    Args:
        model_name: Name of the model

    Returns:
        Architecture name (e.g., 'qwen', 'llama', 'openai')
    """
    # Check cache first to avoid redundant logging
    if model_name in _detected_architectures_cache:
        return _detected_architectures_cache[model_name]

    _load_json_assets()

    if not _architecture_formats or "architectures" not in _architecture_formats:
        _detected_architectures_cache[model_name] = "generic"
        return "generic"

    # Normalize model names for better pattern matching:
    # - HuggingFace cache names use `--` as `/` separators (models--org--name).
    # - Claude versions sometimes appear as `claude-3-5-sonnet` (normalize to `claude-3.5-sonnet`).
    model_lower = model_name.lower().replace("--", "/")
    model_lower = re.sub(r'(claude-\d+)-(\d+)(?=-|$)', r'\1.\2', model_lower)

    # Choose the most specific matching architecture.
    # Many architectures include broad patterns (e.g. "gpt") that can accidentally
    # match more specific models (e.g. "gpt-oss"). We resolve this by selecting the
    # longest matching pattern across all architectures.
    best_arch = "generic"
    best_pattern = ""

    for arch_name, arch_config in _architecture_formats["architectures"].items():
        patterns = arch_config.get("patterns", [])
        for pattern in patterns:
            pat = str(pattern).lower()
            if not pat:
                continue
            if pat in model_lower and len(pat) > len(best_pattern):
                best_arch = arch_name
                best_pattern = pat

    if best_arch != "generic":
        logger.debug(
            f"Detected architecture '{best_arch}' for model '{model_name}' (pattern: '{best_pattern}')"
        )
        _detected_architectures_cache[model_name] = best_arch
        return best_arch

    # Fallback to generic
    logger.debug(f"No specific architecture detected for '{model_name}', using generic")
    _detected_architectures_cache[model_name] = "generic"
    return "generic"


def get_architecture_format(architecture: str) -> Dict[str, Any]:
    """
    Get architecture format configuration.

    Args:
        architecture: Architecture name

    Returns:
        Architecture format configuration
    """
    _load_json_assets()

    if not _architecture_formats or "architectures" not in _architecture_formats:
        return {}

    return _architecture_formats["architectures"].get(architecture, {})


# Capability fields that are API-rejection FACTS (wire contract), not style/family
# inference. These must never be inherited through a low-confidence fuzzy match —
# see the partial-match guard in get_model_capabilities().
_WIRE_CONTRACT_CAPABILITY_FIELDS = ("unsupported_parameters", "token_param_name", "speculation")

# Separator characters that mark a token boundary in model names
# ("gpt-5-2025-08-07", "o1-preview", "qwen3-next-80b-a3b", "name:tag").
_MODEL_NAME_BOUNDARY_CHARS = frozenset("-.:_/@ ")


def _partial_match_is_prefix_aligned(name_lower: str, key_lower: str) -> bool:
    """True when a partial capability match is a PREFIX at a token boundary.

    Prefix-aligned matches ("gpt-5-2025-08-07" vs key "gpt-5"; "qwen3-next-80b"
    vs key "qwen3-next-80b-a3b") mean the name IS the registry family plus/minus
    a suffix — high enough confidence to carry wire-contract fields. A midfix
    hit ("Skywork-o1-Open-Llama-3.1-8B" catching key "o1") is family inference
    only and must not.
    """
    shorter, longer = (name_lower, key_lower) if len(name_lower) <= len(key_lower) else (key_lower, name_lower)
    if not shorter or not longer.startswith(shorter):
        return False
    if len(longer) == len(shorter):
        return True
    return longer[len(shorter)] in _MODEL_NAME_BOUNDARY_CHARS


_HF_CACHE_SNAPSHOT_RE = re.compile(r"models--([^/]+?)--([^/]+)/snapshots/[^/]+(?:/(?:.*/)?([^/]+))?/?$")


def resolve_model_alias(model_name: str, models: Dict[str, Any]) -> str:
    """
    Resolve a model name to its canonical name by checking aliases.

    Automatically converts "--" to "/" for HuggingFace cache format compatibility.
    Normalizes Claude version numbers (e.g., "claude-3-5-sonnet" -> "claude-3.5-sonnet").

    Args:
        model_name: Model name that might be an alias
        models: Models dictionary from capabilities JSON

    Returns:
        Canonical model name
    """
    # Check cache first to avoid redundant logging
    if model_name in _resolved_aliases_cache:
        return _resolved_aliases_cache[model_name]

    canonical_lower_map: Dict[str, str] = {}
    for canonical in models.keys():
        if not isinstance(canonical, str):
            continue
        lowered = canonical.strip().lower()
        if lowered and lowered not in canonical_lower_map:
            canonical_lower_map[lowered] = canonical

    # First check if it's already a canonical name
    if model_name in models:
        _resolved_aliases_cache[model_name] = model_name
        return model_name

    # A Hugging Face cache snapshot PATH (`.../models--org--name/snapshots/<rev>[/file]`)
    # names its repo only in the `models--` segment; the tail is a revision hash (or a
    # file). Resolve it as the repo id (then the file name), so a request made through
    # the local path gets the same registry entry as one made through the repo id.
    snapshot = _HF_CACHE_SNAPSHOT_RE.search(str(model_name or "").replace("\\", "/"))
    if snapshot:
        repo_id = f"{snapshot.group(1)}/{snapshot.group(2)}"
        for candidate in (repo_id, snapshot.group(3)):
            if not candidate:
                continue
            resolved = resolve_model_alias(candidate, models)
            if resolved in models:
                _resolved_aliases_cache[model_name] = resolved
                return resolved
    direct_lower_match = canonical_lower_map.get(str(model_name or "").strip().lower())
    if direct_lower_match is not None:
        _resolved_aliases_cache[model_name] = direct_lower_match
        return direct_lower_match

    # Normalize model name
    normalized_model_name = model_name

    # Convert "--" to "/" for HuggingFace cache format compatibility
    normalized_model_name = normalized_model_name.replace("--", "/")

    # Normalize Claude version numbers: convert "-X-Y-" to "-X.Y-" or "-X-Y" to "-X.Y"
    # Examples:
    #   "claude-3-5-sonnet" -> "claude-3.5-sonnet"
    #   "claude-4-1-opus" -> "claude-4.1-opus"
    #   "claude-3-5-sonnet-20241022" -> "claude-3.5-sonnet-20241022"
    normalized_model_name = re.sub(r'(claude-\d+)-(\d+)(?=-|$)', r'\1.\2', normalized_model_name)

    if normalized_model_name != model_name:
        logger.debug(f"Normalized model name '{model_name}' to '{normalized_model_name}'")

    # Also support "provider/model" strings by stripping known provider prefixes.
    stripped_model_name = _strip_provider_prefix(model_name)
    stripped_normalized_name = _strip_provider_prefix(normalized_model_name)

    def _tail(name: str) -> str:
        s = str(name or "").strip()
        if not s or "/" not in s:
            return s
        return s.split("/")[-1].strip()

    def _colon_variants(name: str) -> List[str]:
        """Generate best-effort candidates for Ollama-style `name:tag` ids."""
        s = str(name or "").strip()
        if not s or ":" not in s:
            return []
        head, rest = s.split(":", 1)
        head = head.strip()
        rest = rest.strip()
        if not head or not rest:
            return []
        first = rest.split("-", 1)[0].strip()
        out: List[str] = []
        # Avoid over-mapping specialized Ollama names (e.g., `qwen3-coder:30b`) onto
        # upstream base-model capability entries which may advertise much larger context
        # windows than the local runtime is configured to support by default.
        if "-" in head:
            out.append(head)
            return out
        if "-" in rest:
            out.append(f"{head}-{rest}")
        if first:
            out.append(f"{head}:{first}")
            out.append(f"{head}-{first}")
        out.append(head)
        return out

    def _candidates(*names: str) -> List[str]:
        out: List[str] = []
        for n in names:
            s = str(n or "").strip()
            if not s:
                continue
            for normalized in _variant_normalizations(s):
                out.append(normalized)
                for colon_variant in _colon_variants(normalized):
                    out.extend(_variant_normalizations(colon_variant))
                t = _tail(normalized)
                if t:
                    for tail_normalized in _variant_normalizations(t):
                        out.append(tail_normalized)
                        for colon_variant in _colon_variants(tail_normalized):
                            out.extend(_variant_normalizations(colon_variant))
        # "Org_Model" repo names (bartowski, mradermacher) also resolve as "Org/Model" and
        # as the bare model name. Alias matching is a set intersection, so these compete
        # with the other candidates on equal terms; only the canonical-key fallback walks
        # the list in order.
        for s in list(out):
            if "/" in s or "_" not in s:
                continue
            m = _UNDERSCORED_ORG_PREFIX_RE.match(s)
            if not m:
                continue
            rest = s[m.end():]
            if rest:
                out.append(f"{m.group(1)}/{rest}")
                out.append(rest)
        # Deduplicate while preserving order
        uniq: List[str] = []
        seen: set[str] = set()
        for s in out:
            if s in seen:
                continue
            seen.add(s)
            uniq.append(s)
        return uniq

    # Fast-path: check canonical keys without applying variant stripping.
    direct_candidates: List[str] = []
    for base in (normalized_model_name, stripped_normalized_name, stripped_model_name):
        s = str(base or "").strip()
        if not s:
            continue
        direct_candidates.append(s)
        direct_candidates.extend(_colon_variants(s))
        t = _tail(s)
        if t and t != s:
            direct_candidates.append(t)
            direct_candidates.extend(_colon_variants(t))
    seen_direct: set[str] = set()
    uniq_direct: List[str] = []
    for c in direct_candidates:
        if c in seen_direct:
            continue
        seen_direct.add(c)
        uniq_direct.append(c)
    for candidate in uniq_direct:
        if candidate in models:
            _resolved_aliases_cache[model_name] = candidate
            return candidate
        lower_match = canonical_lower_map.get(str(candidate).strip().lower())
        if lower_match is not None:
            _resolved_aliases_cache[model_name] = lower_match
            return lower_match

    # Check if it's an alias of any model (try both original and normalized).
    # Some JSON entries intentionally share aliases (e.g. base + variant). Prefer the
    # most specific canonical model name deterministically.
    candidates = _candidates(model_name, normalized_model_name, stripped_model_name, stripped_normalized_name)
    cand_set = {str(c).strip().lower() for c in candidates if isinstance(c, str) and str(c).strip()}
    alias_matches: List[str] = []
    for canonical_name, model_info in models.items():
        aliases = model_info.get("aliases", [])
        if not isinstance(aliases, list) or not aliases:
            continue
        alias_set = {str(a).strip().lower() for a in aliases if isinstance(a, str) and str(a).strip()}
        # A declared "org/Model" alias also answers to the bare "Model" tail, so a
        # re-packaged repo ("unsloth/Model-GGUF", "mlx-community/Model-4bit") that
        # strips to the tail still finds it. Only aliases with exactly one "/" qualify.
        alias_set |= {a.split("/", 1)[1] for a in alias_set if a.count("/") == 1 and a.split("/", 1)[1]}
        if alias_set and cand_set and alias_set.intersection(cand_set):
            alias_matches.append(canonical_name)

    if alias_matches:
        best = max(alias_matches, key=lambda n: (len(str(n)), str(n)))
        logger.debug(f"Resolved alias '{model_name}' to canonical name '{best}'")
        _resolved_aliases_cache[model_name] = best
        return best

    # Fall back to canonical key resolution with variant stripping.
    for candidate in candidates:
        if candidate in models:
            _resolved_aliases_cache[model_name] = candidate
            return candidate
        lower_match = canonical_lower_map.get(str(candidate).strip().lower())
        if lower_match is not None:
            _resolved_aliases_cache[model_name] = lower_match
            return lower_match

    # Return normalized name if no alias found
    fallback = stripped_normalized_name or normalized_model_name
    fallback_tail = _tail(fallback)
    if fallback_tail:
        fallback = fallback_tail
    _resolved_aliases_cache[model_name] = fallback
    return fallback


def resolve_registered_model_name(model_name: str) -> Optional[str]:
    """Resolve an explicit registry identity, without the partial-match ladder.

    Provider paths, aliases and trailing file/precision tags are accepted.
    Unknown fine-tunes stay unknown rather than inheriting a base-model identity.
    """
    _load_json_assets()
    models = (_model_capabilities or {}).get("models", {})
    canonical = resolve_model_alias(model_name, models)
    return canonical if canonical in models else None


def lookup_registry_model_capabilities(model_name: str) -> Optional[Dict[str, Any]]:
    """Return registry-resolved capabilities for a model, or None when unresolved.

    Resolution covers aliases, exact matches, and the partial-match ladder — the same
    steps `get_model_capabilities` runs — but WITHOUT the architecture-default
    fallback and without the unknown-model warning. Discovery surfaces (e.g. the
    server's model listing) use this to distinguish "the registry knows this model"
    from "defaults were guessed": absent knowledge must be presented as absent, not
    as a fabricated capability row.
    """
    _load_json_assets()

    if not _model_capabilities:
        return None

    models = _model_capabilities.get("models", {})

    # Step 1: Resolve aliases to canonical names
    canonical_name = resolve_model_alias(model_name, models)

    # Step 2: Try exact match with canonical name
    if canonical_name in models:
        capabilities = models[canonical_name].copy()
        # Remove alias-specific fields from capabilities
        capabilities.pop("canonical_name", None)
        capabilities.pop("aliases", None)
        # Add architecture if not present
        if "architecture" not in capabilities:
            capabilities["architecture"] = detect_architecture(canonical_name)
        return capabilities

    # Step 3: Try partial matches for common model naming patterns
    # Use canonical_name (which has been normalized) for better matching
    canonical_lower = canonical_name.lower()
    candidates_name_in_key: List[tuple[int, int, str]] = []
    candidates_key_in_name: List[tuple[int, str]] = []
    for model_key in models.keys():
        if not isinstance(model_key, str) or not model_key.strip():
            continue
        key_lower = model_key.lower()

        # Prefer a close "superstring" match where the canonical name is missing a suffix.
        # Example: "qwen3-next-80b" -> "qwen3-next-80b-a3b"
        if canonical_lower and canonical_lower in key_lower:
            extra = max(0, len(key_lower) - len(canonical_lower))
            candidates_name_in_key.append((extra, len(key_lower), model_key))
            continue

        # Otherwise, prefer the most specific substring match (e.g. provider/model prefixes).
        if key_lower in canonical_lower:
            candidates_key_in_name.append((len(key_lower), model_key))

    best_key: Optional[str] = None
    best_mode: Optional[str] = None
    if candidates_name_in_key:
        candidates_name_in_key.sort(key=lambda x: (x[0], -x[1]))
        best_key = candidates_name_in_key[0][2]
        best_mode = "name_in_key"
    elif candidates_key_in_name:
        best_key = max(candidates_key_in_name, key=lambda x: x[0])[1]
        best_mode = "key_in_name"

    if best_key is not None:
        capabilities = models.get(best_key)
        if isinstance(capabilities, dict):
            result = capabilities.copy()
            # Remove alias-specific fields
            result.pop("canonical_name", None)
            result.pop("aliases", None)
            if "architecture" not in result:
                result["architecture"] = detect_architecture(model_name)
            # WIRE-CONTRACT fields must not ride low-confidence fuzzy inheritance.
            # `unsupported_parameters` / `token_param_name` are API-rejection FACTS:
            # applied to the wrong model they actively break requests (dropped
            # temperature, max_tokens renamed to a key a local server ignores ->
            # uncapped generation). A midfix substring hit like local model
            # "Skywork-o1-Open-Llama-3.1-8B" catching registry key "o1" is family
            # STYLE inference (fine for soft capabilities: vision, context,
            # tool_support) but not identity. Only PREFIX-ALIGNED partial matches
            # (dated snapshots "gpt-5-2025-08-07" -> "gpt-5"; truncations
            # "qwen3-next-80b" -> "qwen3-next-80b-a3b") keep wire-contract fields —
            # there the name IS the registry family at a token boundary.
            if not _partial_match_is_prefix_aligned(canonical_lower, best_key.lower()):
                for wire_field in _WIRE_CONTRACT_CAPABILITY_FIELDS:
                    if wire_field in result:
                        result.pop(wire_field, None)
                        logger.debug(
                            f"Dropping wire-contract field '{wire_field}' inherited from "
                            f"'{best_key}' for '{model_name}': midfix partial match is "
                            f"family inference, not identity"
                        )
            logger.debug(f"Using capabilities from '{best_key}' for '{model_name}' (partial match: {best_mode})")
            return result

    return None


def get_model_capabilities(model_name: str) -> Dict[str, Any]:
    """
    Get model capabilities from JSON configuration with alias support.

    Args:
        model_name: Full model name (can be an alias)

    Returns:
        Model capabilities dictionary
    """
    _load_json_assets()

    if not _model_capabilities:
        return {}

    resolved = lookup_registry_model_capabilities(model_name)
    if resolved is not None:
        return resolved

    # Step 4: Fallback to default capabilities based on architecture
    architecture = detect_architecture(model_name)
    default_caps = _model_capabilities.get("default_capabilities", {}).copy()
    default_caps["architecture"] = architecture

    # Enhance defaults based on architecture.
    #
    # NOTE: `architecture_formats.json.tool_format` describes the *prompted transcript syntax*
    # for tool calls (e.g. XML-wrapped, <|tool_call|> blocks, etc). Some architectures/models
    # also support *native tool APIs* (provider-level `tools` payloads) even when their prompted
    # transcript format is non-native. For those cases, architectures can set an explicit
    # `default_tool_support` to avoid relying on tool_format heuristics.
    arch_format = get_architecture_format(architecture)

    explicit_support = str(arch_format.get("default_tool_support") or "").strip().lower()
    if explicit_support in {"native", "prompted", "none"}:
        default_caps["tool_support"] = explicit_support
    elif arch_format.get("tool_format") == "native":
        default_caps["tool_support"] = "native"
    elif arch_format.get("tool_format") in ["special_token", "json", "xml", "pythonic", "glm_xml"]:
        default_caps["tool_support"] = "prompted"
    else:
        default_caps["tool_support"] = "none"

    # Propagate architecture-level output wrappers into default capabilities.
    wrappers = arch_format.get("output_wrappers")
    if isinstance(wrappers, dict) and wrappers:
        default_caps["output_wrappers"] = dict(wrappers)

    logger.debug(f"Using default capabilities for '{model_name}' (architecture: {architecture})")

    # Emit a one-time warning for unknown models to keep model_capabilities.json up to date.
    try:
        raw_name = str(model_name).strip()
    except Exception:
        raw_name = ""

    placeholder_names = {"default"}
    if raw_name and raw_name.lower() not in placeholder_names and raw_name not in _default_capabilities_warning_cache:
        _default_capabilities_warning_cache.add(raw_name)
        logger.warning(
            "Model not found in model_capabilities.json; falling back to architecture defaults",
            model_name=raw_name,
            detected_architecture=architecture,
            default_tool_support=default_caps.get("tool_support"),
            next_steps=(
                "Add this model (or an alias) to abstractcore/abstractcore/assets/model_capabilities.json "
                "or email contact@abstractcore.ai with the exact model id and provider."
            ),
        )
    return default_caps


def format_messages(messages: List[Dict[str, str]], architecture: str) -> str:
    """
    Format messages according to architecture specifications.

    Args:
        messages: List of message dictionaries with 'role' and 'content'
        architecture: Architecture name

    Returns:
        Formatted message string
    """
    arch_format = get_architecture_format(architecture)
    if not arch_format:
        # Generic fallback
        return "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])

    formatted_parts = []
    bos = arch_format.get("bos_token")
    if isinstance(bos, str) and bos:
        formatted_parts.append(bos)

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if role == "system":
            prefix = arch_format.get("system_prefix", "")
            suffix = arch_format.get("system_suffix", "")
        elif role == "user":
            prefix = arch_format.get("user_prefix", "")
            suffix = arch_format.get("user_suffix", "")
        elif role == "assistant":
            prefix = arch_format.get("assistant_prefix", "")
            suffix = arch_format.get("assistant_suffix", "")
        else:
            prefix = suffix = ""

        formatted_parts.append(f"{prefix}{content}{suffix}")

    return "".join(formatted_parts)


# Convenience functions
def supports_tools(model_name: str) -> bool:
    """Check if model supports tools."""
    capabilities = get_model_capabilities(model_name)
    return capabilities.get("tool_support", "none") != "none"


def supports_vision(model_name: str) -> bool:
    """Check if model supports vision."""
    capabilities = get_model_capabilities(model_name)
    return capabilities.get("vision_support", False)


def supports_audio(model_name: str) -> bool:
    """Check if model supports audio."""
    capabilities = get_model_capabilities(model_name)
    return capabilities.get("audio_support", False)


def supports_embeddings(model_name: str) -> bool:
    """Check if model supports embeddings."""
    capabilities = get_model_capabilities(model_name)
    # Prefer explicit model metadata over name heuristics:
    # - `model_type: "embedding"` is the canonical signal in `assets/model_capabilities.json`.
    # - `embedding_support` is a legacy boolean (kept for backwards compatibility).
    if capabilities.get("model_type") == "embedding":
        return True
    return capabilities.get("embedding_support", False)


def get_context_limits(model_name: str) -> Dict[str, int]:
    """Get context and output token limits."""
    capabilities = get_model_capabilities(model_name)
    max_tokens = capabilities.get("max_tokens") or 16384
    raw_output = capabilities.get("max_output_tokens")
    if raw_output is None:
        # A registry entry with `"max_output_tokens": null` means "the vendor
        # publishes no separate completion cap" (e.g. grok-4, lfm2.5-8b-a1b) —
        # it does NOT mean "cap at 4096". Inventing a small bound here silently
        # truncated every request to such a model on providers that require an
        # output bound (Anthropic/Ollama/LM Studio/MLX send this value).
        # Output shares the context window, so the honest ceiling is that window.
        max_output_tokens = int(max_tokens)
    else:
        max_output_tokens = int(raw_output) or 4096
    return {
        "max_tokens": int(max_tokens),  # Total context window
        "max_output_tokens": int(max_output_tokens)  # Runtime default when hard cap is unpublished
    }


def is_instruct_model(model_name: str) -> bool:
    """Check if model is instruction-tuned."""
    model_lower = model_name.lower()
    instruct_indicators = ["instruct", "chat", "assistant", "turbo"]
    return any(indicator in model_lower for indicator in instruct_indicators)


def detect_model_type(model_name: str) -> str:
    """
    Detect high-level model type.

    Returns:
        Model type like 'chat', 'instruct', 'base', 'code', 'vision'
    """
    model_lower = model_name.lower()

    if any(x in model_lower for x in ["chat", "turbo", "assistant"]):
        return "chat"
    elif "instruct" in model_lower:
        return "instruct"
    elif any(x in model_lower for x in ["code", "coder", "starcoder", "codegen"]):
        return "code"
    elif any(x in model_lower for x in ["vision", "vl", "multimodal"]):
        return "vision"
    else:
        return "base"


def get_vision_capabilities(model_name: str) -> Dict[str, Any]:
    """
    Get vision-specific capabilities for a model with fallback to generic vision model.

    Args:
        model_name: Model name to get vision capabilities for

    Returns:
        Dictionary with vision capabilities, using generic fallback if model not found
    """
    from ..utils.structured_logging import get_logger
    logger = get_logger(__name__)

    # Get model capabilities
    capabilities = get_model_capabilities(model_name)

    # Check if model has vision support
    if not capabilities.get('vision_support', False):
        logger.warning(f"Model '{model_name}' does not have vision support")
        return {}

    # Extract vision-specific fields
    vision_fields = [
        'image_resolutions', 'max_image_resolution', 'image_patch_size', 
        'max_image_tokens', 'image_tokenization_method', 'adaptive_resolution',
        'vision_encoder', 'pixel_grouping', 'supported_resolutions',
        'base_tokens_per_resolution', 'fixed_resolution', 'tokens_per_tile',
        'tile_size', 'base_image_tokens', 'pixel_divisor', 'token_cap'
    ]

    vision_capabilities = {}
    for field in vision_fields:
        if field in capabilities:
            vision_capabilities[field] = capabilities[field]

    # If we have minimal vision capabilities, use generic fallback
    if not vision_capabilities or len(vision_capabilities) < 3:
        logger.warning(
            f"Model '{model_name}' has limited vision metadata, using generic vision model fallback",
            model=model_name,
            found_fields=list(vision_capabilities.keys())
        )

        # Get generic vision model capabilities
        _load_json_assets()
        if _model_capabilities and "generic_vision_model" in _model_capabilities:
            generic_caps = _model_capabilities["generic_vision_model"]
            for field in vision_fields:
                if field in generic_caps:
                    vision_capabilities[field] = generic_caps[field]

    return vision_capabilities


def get_glyph_compression_capabilities(model_name: str) -> Dict[str, Any]:
    """
    Get capabilities relevant for Glyph compression with intelligent fallbacks.

    Args:
        model_name: Model name to get Glyph capabilities for

    Returns:
        Dictionary with Glyph-relevant capabilities and recommendations
    """
    from ..utils.structured_logging import get_logger
    logger = get_logger(__name__)

    capabilities = get_model_capabilities(model_name)

    # Check if model supports vision (required for Glyph)
    if not capabilities.get('vision_support', False):
        logger.error(
            f"Model '{model_name}' does not support vision, cannot use Glyph compression",
            model=model_name
        )
        return {
            'glyph_compatible': False,
            'reason': 'no_vision_support'
        }

    # Get vision capabilities
    vision_caps = get_vision_capabilities(model_name)

    # Determine Glyph compatibility and optimal settings
    glyph_caps = {
        'glyph_compatible': True,
        'model_name': model_name,
        'vision_support': True
    }

    # Add vision-specific fields for token calculation
    glyph_caps.update(vision_caps)

    # Determine optimal compression settings based on model capabilities
    max_image_tokens = vision_caps.get('max_image_tokens', 2048)
    image_patch_size = vision_caps.get('image_patch_size', 16)

    # Recommend compression parameters
    if max_image_tokens >= 16000:
        glyph_caps['recommended_pages_per_image'] = 2
        glyph_caps['recommended_dpi'] = 150
    elif max_image_tokens >= 8000:
        glyph_caps['recommended_pages_per_image'] = 1
        glyph_caps['recommended_dpi'] = 120
    else:
        glyph_caps['recommended_pages_per_image'] = 1
        glyph_caps['recommended_dpi'] = 100

    # Check for Glyph-optimized models
    if capabilities.get('optimized_for_glyph', False):
        glyph_caps['glyph_optimized'] = True
        logger.info(f"Model '{model_name}' is optimized for Glyph compression")

    return glyph_caps


def check_vision_model_compatibility(model_name: str, provider: str = None) -> Dict[str, Any]:
    """
    Comprehensive check for vision model compatibility with detailed recommendations.

    Args:
        model_name: Model name to check
        provider: Provider name (optional, for provider-specific checks)

    Returns:
        Dictionary with compatibility status and recommendations
    """
    from ..utils.structured_logging import get_logger
    logger = get_logger(__name__)

    result = {
        'model_name': model_name,
        'provider': provider,
        'compatible': False,
        'vision_support': False,
        'glyph_compatible': False,
        'warnings': [],
        'recommendations': [],
        'capabilities': {}
    }

    # Get model capabilities
    capabilities = get_model_capabilities(model_name)

    # Check if this is an unknown model (architecture is 'generic' means it wasn't found in database)
    is_unknown_model = capabilities.get('architecture') == 'generic' and not capabilities.get('vision_support', False)

    if is_unknown_model:
        result['warnings'].append(f"Model '{model_name}' not found in capabilities database")
        result['recommendations'].append("Add model specifications to model_capabilities.json")
        result['recommendations'].append("Using generic vision model fallback for VLM calculations")

        # Use generic fallback - assume vision support for unknown models
        _load_json_assets()
        if _model_capabilities and "generic_vision_model" in _model_capabilities:
            generic_caps = _model_capabilities["generic_vision_model"].copy()
            result['compatible'] = True
            result['vision_support'] = True
            result['capabilities'] = generic_caps

            # Also get vision capabilities using the generic model
            vision_caps = generic_caps.copy()
            result['vision_capabilities'] = vision_caps

            # Check Glyph compatibility with generic model
            glyph_caps = {
                'glyph_compatible': True,
                'model_name': model_name,
                'vision_support': True,
                'recommended_pages_per_image': 1,
                'recommended_dpi': 100
            }
            glyph_caps.update(vision_caps)
            result['glyph_compatible'] = True
            result['glyph_capabilities'] = glyph_caps

            logger.warning(f"Using generic vision model fallback for unknown model '{model_name}'")

        return result

    # Check vision support
    vision_support = capabilities.get('vision_support', False)
    result['vision_support'] = vision_support
    result['capabilities'] = capabilities

    if not vision_support:
        result['warnings'].append(f"Model '{model_name}' does not support vision")
        result['recommendations'].append("Use a vision-capable model for image processing")
        return result

    result['compatible'] = True

    # Get vision-specific capabilities
    vision_caps = get_vision_capabilities(model_name)
    result['vision_capabilities'] = vision_caps

    # Check Glyph compatibility
    glyph_caps = get_glyph_compression_capabilities(model_name)
    result['glyph_compatible'] = glyph_caps.get('glyph_compatible', False)
    result['glyph_capabilities'] = glyph_caps

    # Add specific recommendations based on capabilities
    if not vision_caps.get('image_patch_size'):
        result['warnings'].append("No image_patch_size specified, using generic fallback")
        result['recommendations'].append("Add image_patch_size to model capabilities for better accuracy")

    if not vision_caps.get('max_image_tokens'):
        result['warnings'].append("No max_image_tokens specified")
        result['recommendations'].append("Add max_image_tokens to model capabilities")

    return result
