"""
Structured output handler for managing schema-based LLM responses.
"""

import json
import re
import time
import warnings
from typing import Type, Dict, Any, Optional, get_args, get_origin
from enum import Enum
from pydantic import BaseModel, ValidationError

from .retry import FeedbackRetry
from .schema_compat import is_schema_rejection_error, schema_rejection_registry
from ..architectures.response_postprocessing import normalize_assistant_text
from ..utils.structured_logging import get_logger
from ..utils.self_fixes import fix_json
from ..events import EventType, emit_global, create_structured_output_event


def _coerce_single_list_wrapper(data: Any, *, response_model: Type[BaseModel]) -> Any:
    """Repair common wrapper-shape drift for list-centric schemas.

    Some servers/models will emit either:
    - the list itself (instead of the object wrapper)
    - a single list item (instead of the wrapper with a 1-element list)

    When the response model is an object with exactly one list field, we can safely
    coerce these shapes back into the expected wrapper.
    """

    try:
        fields = getattr(response_model, "model_fields", None)
        if not isinstance(fields, dict) or len(fields) != 1:
            return data

        (field_name, field_info), = list(fields.items())
        if not isinstance(field_name, str) or not field_name:
            return data

        # If the model already returned the expected wrapper field, keep as-is.
        if isinstance(data, dict) and field_name in data:
            return data

        annotation = getattr(field_info, "annotation", None)
        origin = get_origin(annotation)
        args = get_args(annotation)
        if origin is not list or not args:
            return data

        item_type = args[0]
        item_model_fields = getattr(item_type, "model_fields", None) if isinstance(item_type, type) else None
        required: set[str] = set()
        if isinstance(item_model_fields, dict) and item_model_fields:
            for k, v in item_model_fields.items():
                if isinstance(k, str) and k and hasattr(v, "is_required") and v.is_required():
                    required.add(k)

        # If we got a list of items, wrap it.
        if isinstance(data, list):
            return {field_name: data}

        # If we got a single item-like object, wrap it.
        if isinstance(data, dict):
            # When the item type is a BaseModel, only coerce if required fields match.
            if required:
                if required.issubset(set(data.keys())):
                    return {field_name: [data]}
                return data
            # Otherwise (e.g. list[dict]), we can't validate shape here; still, this is a
            # safe coercion when the response model is a 1-field list wrapper.
            return {field_name: [data]}
    except Exception:
        return data

    return data


class StructuredOutputHandler:
    """
    Handles structured output generation using two strategies:
    1. Native support (when provider supports it)
    2. Prompted generation with validation and retry
    """

    def __init__(self, retry_strategy: Optional[FeedbackRetry] = None):
        """
        Initialize the handler.

        Args:
            retry_strategy: Strategy for handling validation failures
        """
        self.retry_strategy = retry_strategy or FeedbackRetry()
        self.logger = get_logger(__name__)

    @staticmethod
    def _normalize_system_prompt_alias(kwargs: Dict[str, Any], *, stacklevel: int) -> None:
        """Accept `system=` as a warned alias for direct structured-output calls."""
        if "system" not in kwargs:
            return

        system_alias = kwargs.pop("system")
        if kwargs.get("system_prompt") is None:
            warnings.warn(
                "`system=` is accepted as an alias for `system_prompt=`, but `system_prompt=` is the "
                "preferred AbstractCore parameter.",
                UserWarning,
                stacklevel=stacklevel,
            )
            kwargs["system_prompt"] = system_alias
            return

        warnings.warn(
            "Both `system_prompt=` and `system=` were provided; using `system_prompt=` and ignoring `system=`.",
            UserWarning,
            stacklevel=stacklevel,
        )

    def generate_structured(
        self,
        provider,
        prompt: str,
        response_model: Type[BaseModel],
        **kwargs
    ) -> BaseModel:
        """
        Generate structured output using the best available strategy.

        Args:
            provider: The LLM provider instance
            prompt: Input prompt
            response_model: Pydantic model to validate against
            **kwargs: Additional parameters passed to provider

        Returns:
            Validated instance of response_model

        Raises:
            ValidationError: If validation fails after all retries
        """
        start_time = time.time()
        provider_name = getattr(provider, '__class__', {}).__name__ or 'unknown'
        model_name = getattr(provider, 'model', 'unknown')
        self._normalize_system_prompt_alias(kwargs, stacklevel=3)

        # Note: STRUCTURED_OUTPUT_REQUESTED event removed in simplification
        # Structured output is just a special type of generation

        # Log structured output request
        self.logger.info("Starting structured output generation",
                        provider=provider_name,
                        model=model_name,
                        response_model=response_model.__name__,
                        prompt_length=len(prompt),
                        max_retries=self.retry_strategy.max_attempts)

        try:
            # Store provider for schema generation
            self.current_provider = provider

            # Strategy 1: Use native support if available
            if self._has_native_support(provider):
                prior_rejection = schema_rejection_registry.rejection_reason(provider, response_model)
                if prior_rejection is not None:
                    # This (provider, model, schema) already had its schema refused by the
                    # backend's validator this session — the refusal is deterministic, so
                    # skip the doomed native attempt instead of re-hitting the 4xx.
                    self.logger.warning(
                        "#FALLBACK: backend previously rejected this JSON schema for native "
                        "structured output; using prompted structured output",
                        provider=provider_name,
                        model=model_name,
                        response_model=response_model.__name__,
                        rejection=prior_rejection,
                    )
                    result = self._generate_prompted(provider, prompt, response_model, **kwargs)
                    strategy = "prompted_schema_fallback"
                else:
                    self.logger.debug("Using native structured output support",
                                    provider=provider_name)
                    try:
                        result = self._generate_native(provider, prompt, response_model, **kwargs)
                        strategy = "native"
                    except Exception as native_error:
                        # Schema-rejection 4xx (strict validators: OpenAI strict mode and
                        # relays in front of it). The refusal is about the SCHEMA, not the
                        # request content — deterministic on every retry — but the same
                        # schema is still satisfiable through the prompted lane. Anything
                        # that is not a schema rejection (auth, context length, rate
                        # limits, 5xx) keeps its existing semantics and re-raises.
                        if not is_schema_rejection_error(native_error):
                            raise
                        schema_rejection_registry.mark_rejected(
                            provider, response_model, str(native_error)
                        )
                        self.logger.warning(
                            "#FALLBACK: backend rejected the JSON schema for native structured "
                            "output; retrying through prompted structured output "
                            "(decision cached for this provider/model/schema)",
                            provider=provider_name,
                            model=model_name,
                            response_model=response_model.__name__,
                            error=str(native_error),
                        )
                        result = self._generate_prompted(provider, prompt, response_model, **kwargs)
                        strategy = "prompted_schema_fallback"
            else:
                self.logger.debug("Using prompted structured output with retry",
                                provider=provider_name)
                result = self._generate_prompted(provider, prompt, response_model, **kwargs)
                strategy = "prompted"

            # Note: Removed STRUCTURED_OUTPUT_GENERATED - using VALIDATION_SUCCEEDED instead
            duration_ms = (time.time() - start_time) * 1000

            # Log successful completion
            self.logger.info("Structured output generation completed",
                           provider=provider_name,
                           model=model_name,
                           response_model=response_model.__name__,
                           strategy=strategy,
                           duration_ms=duration_ms,
                           success=True)

            return result

        except Exception as e:
            # Emit failure event
            duration_ms = (time.time() - start_time) * 1000
            error_data = {
                "response_model": response_model.__name__,
                "error": str(e),
                "error_type": type(e).__name__,
                "success": False
            }
            emit_global(EventType.ERROR, error_data,
                       source="StructuredOutputHandler",
                       model_name=model_name,
                       provider_name=provider_name,
                       duration_ms=duration_ms)

            # Log failure
            self.logger.error("Structured output generation failed",
                            provider=provider_name,
                            model=model_name,
                            response_model=response_model.__name__,
                            duration_ms=duration_ms,
                            error=str(e),
                            error_type=type(e).__name__,
                            success=False)
            raise

    def _has_native_support(self, provider) -> bool:
        """
        Check if provider has native structured output support.

        Checks both provider type (Ollama, LMStudio, HuggingFace, MLX with Outlines)
        and model capabilities configuration as fallback.

        Args:
            provider: The LLM provider instance

        Returns:
            True if provider supports native structured outputs
        """
        # Ollama and LMStudio can support native structured outputs via provider/server
        # parameters (`format` / `response_format`). However, this is not universally
        # reliable across all model templates and deployments, so we allow explicit
        # per-model opt-out via `model_capabilities.json.structured_output`.
        provider_name = provider.__class__.__name__
        if provider_name in ['OllamaProvider', 'LMStudioProvider']:
            capabilities = getattr(provider, 'model_capabilities', {})
            if isinstance(capabilities, dict):
                explicit = capabilities.get("structured_output")
                if explicit in {"prompted", "none"}:
                    return False
            return True

        # HuggingFaceProvider supports native via GGUF or Transformers+Outlines
        if provider_name == 'HuggingFaceProvider':
            # Check if it's a GGUF model - these use llama-cpp-python which supports native structured outputs
            if hasattr(provider, 'model_type') and provider.model_type == 'gguf':
                # llama.cpp's grammar applies from the first generated token: behind a template
                # whose generation prompt opens a thinking block (LFM3), the JSON is written
                # inside that block, Core files it as unfinished reasoning, and the request is
                # generated a second time on the prompted lane. One prompted generation instead.
                lands_in_thinking = getattr(provider, "gguf_constrained_output_lands_in_thinking", None)
                return not (callable(lands_in_thinking) and lands_in_thinking())

            # Check if it's a Transformers model with Outlines available
            if hasattr(provider, 'model_type') and provider.model_type == 'transformers':
                try:
                    import outlines
                    return True
                except ImportError:
                    return False

        # MLXProvider supports native via Outlines, on its mlx-lm lane only: a model served
        # through mlx-vlm (LFM3, Qwen4-Exp, MTP checkpoints, batching) has no Outlines lane, so
        # a "native" attempt there was an unconstrained generation without the schema in the
        # prompt, and every request generated twice (measured on LFM3-1.7B, 2026-11-30: 3 native
        # + 3 prompted generations for 3 requests).
        if provider_name == 'MLXProvider':
            try:
                import outlines
            except ImportError:
                return False
            # An explicit `structured_output_method="native_outlines"` still goes to the
            # provider, which refuses it on the mlx-vlm lane (never a silent switch to prompted).
            return (
                getattr(provider, "_mtp_processor", None) is None
                or getattr(provider, "structured_output_method", "auto") == "native_outlines"
            )

        # For other providers, check model capabilities
        capabilities = getattr(provider, 'model_capabilities', {})
        return capabilities.get("structured_output") == "native"

    def _generate_native(
        self,
        provider,
        prompt: str,
        response_model: Type[BaseModel],
        **kwargs
    ) -> BaseModel:
        """
        Generate using provider's native structured output support.

        Args:
            provider: The LLM provider instance
            prompt: Input prompt
            response_model: Pydantic model to validate against
            **kwargs: Additional parameters

        Returns:
            Validated instance of response_model
        """
        def _is_truncated(resp: Any) -> bool:
            fr = getattr(resp, "finish_reason", None)
            fr_str = str(fr or "").strip().lower()
            return fr_str in {"length", "max_tokens", "max_output_tokens"}

        def _bump_max_output_tokens(current_kwargs: dict) -> dict:
            updated = dict(current_kwargs)
            raw = updated.get("max_output_tokens")
            if raw is None:
                raw = updated.get("max_tokens")
            cur = 0
            if raw is not None and not isinstance(raw, bool):
                try:
                    cur = int(raw)
                except Exception:
                    cur = 0
            if cur <= 0:
                try:
                    cur = int(getattr(provider, "max_output_tokens", 0) or 0)
                except Exception:
                    cur = 0
                if cur <= 0:
                    cur = 512

            # Prefer geometric growth; also add a fixed floor so small values ramp quickly.
            bumped = max(cur * 2, cur + 500)
            cap = 0
            try:
                # Use model capabilities (not provider defaults) to avoid accidental hard caps.
                from ..architectures.detection import get_context_limits

                model_name = getattr(provider, "model", None)
                limits = get_context_limits(str(model_name or ""))
                cap = int(limits.get("max_output_tokens") or 0)
            except Exception:
                cap = 0
            if cap <= 0:
                cap = 1_000_000
            updated["max_output_tokens"] = min(bumped, cap)
            # Avoid ambiguity when both keys are present.
            updated.pop("max_tokens", None)
            return updated

        last_error: Exception | None = None
        attempt_kwargs = dict(kwargs)
        def _coerce_boolish(value: Any) -> bool:
            if isinstance(value, bool):
                return bool(value)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value) != 0.0
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "y", "on"}
            return False

        allow_truncation_raw = attempt_kwargs.pop("allow_truncation", None)
        if allow_truncation_raw is None:
            allow_truncation_raw = attempt_kwargs.pop("allow_truncated", None)
        allow_truncation = _coerce_boolish(allow_truncation_raw) if allow_truncation_raw is not None else False

        max_attempts = int(getattr(self.retry_strategy, "max_attempts", 3) or 3)
        for attempt in range(1, max_attempts + 1):
            response = provider._generate_internal(
                prompt=prompt,
                response_model=response_model,
                **attempt_kwargs,
            )

            try:
                if isinstance(response.content, dict):
                    validated = response_model.model_validate(
                        _coerce_single_list_wrapper(response.content, response_model=response_model)
                    )
                    if _is_truncated(response) and not allow_truncation:
                        if attempt < max_attempts:
                            bumped = _bump_max_output_tokens(attempt_kwargs)
                            self.logger.warning(
                                "Structured output truncated; retrying with higher max_output_tokens",
                                finish_reason=str(getattr(response, "finish_reason", None)),
                                attempt=attempt,
                                max_output_tokens=attempt_kwargs.get("max_output_tokens") or attempt_kwargs.get("max_tokens"),
                                next_max_output_tokens=bumped.get("max_output_tokens"),
                            )
                            attempt_kwargs = bumped
                            continue
                        raise RuntimeError("Structured output was truncated (finish_reason=length). Increase max_output_tokens.")
                    return validated

                data = json.loads(response.content)
                validated = response_model.model_validate(_coerce_single_list_wrapper(data, response_model=response_model))
                if _is_truncated(response) and not allow_truncation:
                    if attempt < max_attempts:
                        bumped = _bump_max_output_tokens(attempt_kwargs)
                        self.logger.warning(
                            "Structured output truncated; retrying with higher max_output_tokens",
                            finish_reason=str(getattr(response, "finish_reason", None)),
                            attempt=attempt,
                            max_output_tokens=attempt_kwargs.get("max_output_tokens") or attempt_kwargs.get("max_tokens"),
                            next_max_output_tokens=bumped.get("max_output_tokens"),
                        )
                        attempt_kwargs = bumped
                        continue
                    raise RuntimeError("Structured output was truncated (finish_reason=length). Increase max_output_tokens.")
                return validated
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = e

                if _is_truncated(response) and attempt < max_attempts:
                    bumped = _bump_max_output_tokens(attempt_kwargs)
                    self.logger.warning(
                        "Structured output truncated; retrying with higher max_output_tokens",
                        finish_reason=str(getattr(response, "finish_reason", None)),
                        attempt=attempt,
                        max_output_tokens=attempt_kwargs.get("max_output_tokens") or attempt_kwargs.get("max_tokens"),
                        next_max_output_tokens=bumped.get("max_output_tokens"),
                    )
                    attempt_kwargs = bumped
                    continue

                fixed_json = None
                try:
                    fixed_json = fix_json(response.content)
                except Exception:
                    fixed_json = None

                if fixed_json:
                    try:
                        data = json.loads(fixed_json)
                        validated = response_model.model_validate(
                            _coerce_single_list_wrapper(data, response_model=response_model)
                        )
                        if _is_truncated(response) and not allow_truncation:
                            raise RuntimeError(
                                "Structured output was truncated (finish_reason=length) and only repaired via JSON self-fix. "
                                "Increase max_output_tokens."
                            )
                        return validated
                    except (json.JSONDecodeError, ValidationError):
                        pass

                # Non-truncation failures can still happen even in native mode; fall back to prompted.
                return self._generate_prompted(provider, prompt, response_model, **kwargs)

        assert last_error is not None
        raise last_error

    def _generate_prompted(
        self,
        provider,
        prompt: str,
        response_model: Type[BaseModel],
        **kwargs
    ) -> BaseModel:
        """
        Generate using prompted approach with validation and retry.

        Args:
            provider: The LLM provider instance
            prompt: Input prompt
            response_model: Pydantic model to validate against
            **kwargs: Additional parameters

        Returns:
            Validated instance of response_model

        Raises:
            ValidationError: If all retry attempts fail
        """
        # Create schema-enhanced prompt
        enhanced_prompt = self._create_schema_prompt(prompt, response_model)
        provider_name = getattr(provider, '__class__', {}).__name__ or 'unknown'
        model_name = getattr(provider, 'model', 'unknown')

        last_error = None
        current_prompt = enhanced_prompt
        current_kwargs = dict(kwargs)
        def _coerce_boolish(value: Any) -> bool:
            if isinstance(value, bool):
                return bool(value)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value) != 0.0
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "y", "on"}
            return False

        allow_truncation_raw = current_kwargs.pop("allow_truncation", None)
        if allow_truncation_raw is None:
            allow_truncation_raw = current_kwargs.pop("allow_truncated", None)
        allow_truncation = _coerce_boolish(allow_truncation_raw) if allow_truncation_raw is not None else False

        for attempt in range(1, self.retry_strategy.max_attempts + 1):
            attempt_start_time = time.time()

            # Note: Removed VALIDATION_STARTED - redundant, only tracking results

            self.logger.debug("Starting validation attempt",
                            provider=provider_name,
                            attempt=attempt,
                            max_attempts=self.retry_strategy.max_attempts,
                            response_model=response_model.__name__)

            try:
                # Generate response
                response = provider._generate_internal(
                    prompt=current_prompt,
                    **current_kwargs
                )

                # Extract and validate JSON
                json_content = self._extract_json(response.content)

                # Try parsing the extracted JSON
                try:
                    data = json.loads(json_content)
                    # Preprocess enum responses if we have mappings
                    if hasattr(self, '_enum_mappings') and self._enum_mappings:
                        data = self._preprocess_enum_response(data, self._enum_mappings)
                    result = response_model.model_validate(_coerce_single_list_wrapper(data, response_model=response_model))
                except (json.JSONDecodeError, ValidationError) as parse_error:
                    # Try to fix the JSON
                    self.logger.debug("JSON parsing failed, attempting self-fix", 
                                    error=str(parse_error), 
                                    json_length=len(json_content),
                                    attempt=attempt + 1)

                    fixed_json = fix_json(json_content)
                    if fixed_json:
                        try:
                            data = json.loads(fixed_json)
                            # Preprocess enum responses if we have mappings
                            if hasattr(self, '_enum_mappings') and self._enum_mappings:
                                data = self._preprocess_enum_response(data, self._enum_mappings)
                            result = response_model.model_validate(
                                _coerce_single_list_wrapper(data, response_model=response_model)
                            )
                            self.logger.info("JSON self-fix successful", attempt=attempt + 1)
                        except (json.JSONDecodeError, ValidationError) as fix_error:
                            self.logger.debug("Self-fix failed", error=str(fix_error), attempt=attempt + 1)
                            raise parse_error  # Re-raise original error for retry logic
                    else:
                        raise parse_error  # Re-raise original error for retry logic

                # Emit validation success event
                attempt_duration_ms = (time.time() - attempt_start_time) * 1000
                # Note: VALIDATION_SUCCEEDED event removed in simplification
                # Success is indicated by successfully parsing the response

                finish_reason = str(getattr(response, "finish_reason", "") or "").strip().lower()
                is_truncated = finish_reason in {"length", "max_tokens", "max_output_tokens"}
                if is_truncated and not allow_truncation:
                    if attempt < self.retry_strategy.max_attempts:
                        raw = current_kwargs.get("max_output_tokens")
                        if raw is None:
                            raw = current_kwargs.get("max_tokens")
                        cur = 0
                        if raw is not None and not isinstance(raw, bool):
                            try:
                                cur = int(raw)
                            except Exception:
                                cur = 0
                        if cur <= 0:
                            try:
                                cur = int(getattr(provider, "max_output_tokens", 0) or 0)
                            except Exception:
                                cur = 0
                            if cur <= 0:
                                cur = 512
                        bumped = max(cur * 2, cur + 500)
                        cap = 0
                        try:
                            from ..architectures.detection import get_context_limits

                            model_name = getattr(provider, "model", None)
                            limits = get_context_limits(str(model_name or ""))
                            cap = int(limits.get("max_output_tokens") or 0)
                        except Exception:
                            cap = 0
                        if cap <= 0:
                            cap = 1_000_000
                        next_budget = min(bumped, cap)
                        self.logger.warning(
                            "Structured output truncated; retrying with higher max_output_tokens",
                            finish_reason=finish_reason,
                            attempt=attempt,
                            max_output_tokens=current_kwargs.get("max_output_tokens") or current_kwargs.get("max_tokens"),
                            next_max_output_tokens=next_budget,
                        )
                        current_kwargs["max_output_tokens"] = next_budget
                        current_kwargs.pop("max_tokens", None)
                        current_prompt = enhanced_prompt
                        continue
                    raise RuntimeError("Structured output was truncated (finish_reason=length). Increase max_output_tokens.")

                # Log successful validation
                self.logger.info("Validation attempt succeeded",
                               provider=provider_name,
                               attempt=attempt,
                               max_attempts=self.retry_strategy.max_attempts,
                               response_model=response_model.__name__,
                               attempt_duration_ms=attempt_duration_ms,
                               response_length=len(response.content),
                               validation_success=True)

                return result

            except (json.JSONDecodeError, ValidationError) as e:
                last_error = e
                attempt_duration_ms = (time.time() - attempt_start_time) * 1000

                # Emit validation failure event
                failure_data = create_structured_output_event(
                    response_model=response_model.__name__,
                    validation_attempt=attempt,
                    validation_error=str(e),
                    error_type=type(e).__name__,
                    response_length=len(getattr(response, 'content', ''))
                )
                emit_global(EventType.VALIDATION_FAILED, failure_data,
                           source="StructuredOutputHandler",
                           model_name=model_name,
                           provider_name=provider_name,
                           duration_ms=attempt_duration_ms)

                # Log validation failure
                self.logger.warning("Validation attempt failed",
                                  provider=provider_name,
                                  attempt=attempt,
                                  max_attempts=self.retry_strategy.max_attempts,
                                  response_model=response_model.__name__,
                                  attempt_duration_ms=attempt_duration_ms,
                                  error_type=type(e).__name__,
                                  error_message=str(e),
                                  response_length=len(getattr(response, 'content', '')),
                                  validation_success=False)

                # Check if we should retry
                finish_reason = str(getattr(response, "finish_reason", "") or "").strip().lower()
                is_truncated = finish_reason in {"length", "max_tokens", "max_output_tokens"}
                if is_truncated and attempt < self.retry_strategy.max_attempts:
                    raw = current_kwargs.get("max_output_tokens")
                    if raw is None:
                        raw = current_kwargs.get("max_tokens")
                    cur = 0
                    if raw is not None and not isinstance(raw, bool):
                        try:
                            cur = int(raw)
                        except Exception:
                            cur = 0
                    if cur <= 0:
                        try:
                            cur = int(getattr(provider, "max_output_tokens", 0) or 0)
                        except Exception:
                            cur = 0
                        if cur <= 0:
                            cur = 512
                    bumped = max(cur * 2, cur + 500)
                    cap = 0
                    try:
                        from ..architectures.detection import get_context_limits

                        model_name = getattr(provider, "model", None)
                        limits = get_context_limits(str(model_name or ""))
                        cap = int(limits.get("max_output_tokens") or 0)
                    except Exception:
                        cap = 0
                    if cap <= 0:
                        cap = 1_000_000
                    next_budget = min(bumped, cap)
                    self.logger.warning(
                        "Structured output truncated; retrying with higher max_output_tokens",
                        finish_reason=finish_reason,
                        attempt=attempt,
                        max_output_tokens=current_kwargs.get("max_output_tokens") or current_kwargs.get("max_tokens"),
                        next_max_output_tokens=next_budget,
                    )
                    current_kwargs["max_output_tokens"] = next_budget
                    current_kwargs.pop("max_tokens", None)
                    # Keep the base prompt stable: appending more text makes truncation more likely.
                    current_prompt = enhanced_prompt
                    continue

                if self.retry_strategy.should_retry(attempt, e):
                    # Note: RETRY_ATTEMPTED event removed in simplification
                    # Retry logic tracked through VALIDATION_FAILED event with attempt number

                    self.logger.info("Preparing retry with validation feedback",
                                   provider=provider_name,
                                   attempt=attempt + 1,
                                   max_attempts=self.retry_strategy.max_attempts,
                                   retry_reason="validation_error")

                    # Prepare retry prompt with feedback
                    current_prompt = self.retry_strategy.prepare_retry_prompt(
                        enhanced_prompt, e, attempt
                    )
                else:
                    # No more retries
                    self.logger.error("All validation attempts exhausted",
                                    provider=provider_name,
                                    total_attempts=attempt,
                                    max_attempts=self.retry_strategy.max_attempts,
                                    response_model=response_model.__name__,
                                    final_error=str(e),
                                    validation_success=False)
                    break

        # All retries exhausted
        raise last_error

    def _create_schema_prompt(self, prompt: str, response_model: Type[BaseModel]) -> str:
        """
        Create a prompt that includes the JSON schema.

        Args:
            prompt: Original prompt
            response_model: Pydantic model

        Returns:
            Enhanced prompt with schema information
        """
        schema = response_model.model_json_schema()

        # For prompted providers, simplify enum schemas to avoid LLM confusion
        # Store original enum mappings for response preprocessing
        if hasattr(self, 'current_provider') and not self._has_native_support(self.current_provider):
            schema, self._enum_mappings = self._simplify_enum_schemas(schema)
        else:
            self._enum_mappings = {}

        model_name = response_model.__name__

        # Create example from schema
        example = self._create_example_from_schema(schema)

        schema_block = (
            f"Please respond with valid JSON that matches this exact schema for {model_name}:\n\n"
            f"{json.dumps(schema, indent=2)}\n\n"
            f"Example format:\n{json.dumps(example, indent=2)}\n\n"
            "Important: Return ONLY the JSON object, no additional text or formatting."
        )

        marker = "<<STRUCTURED_OUTPUT_SCHEMA>>"
        if marker in prompt:
            return prompt.replace(marker, schema_block, 1)

        return f"{prompt}\n\n{schema_block}"

    def _create_example_from_schema(self, schema: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a schema-faithful example from a JSON schema.

        The example must have the same SHAPE the schema demands — small models
        copy it nearly verbatim, so a flat placeholder in a structured slot
        becomes the model's answer (live incident 2026-07-12: an
        array-of-objects field exampled as ["example_item"] was echoed as the
        literal string and failed pydantic validation). Arrays example one
        element built from their `items` schema, nested objects recurse
        through `properties`, local `$ref`s resolve against `$defs`, and
        `anyOf`/`oneOf` (Optional fields) example their first non-null
        variant. Enums example their first member.

        Args:
            schema: JSON schema dictionary (pydantic `model_json_schema()` shape)

        Returns:
            Example data structure
        """
        defs = schema.get("$defs") or schema.get("definitions") or {}
        value = self._example_value_for_schema(schema, defs, depth=0)
        return value if isinstance(value, dict) else {}

    def _example_value_for_schema(self, field_schema: Any, defs: Dict[str, Any], depth: int) -> Any:
        """One example value for one schema node (recursive, depth-guarded)."""
        if not isinstance(field_schema, dict) or depth > 6:
            return None

        # Resolve local references (pydantic nests models via $defs + $ref).
        ref = field_schema.get("$ref")
        if isinstance(ref, str):
            name = ref.split("/")[-1]
            resolved = defs.get(name)
            if isinstance(resolved, dict):
                merged = {k: v for k, v in field_schema.items() if k != "$ref"}
                return self._example_value_for_schema({**resolved, **merged}, defs, depth + 1)
            return None

        # Optional[...] / unions: first variant that isn't the null arm.
        for union_key in ("anyOf", "oneOf"):
            variants = field_schema.get(union_key)
            if isinstance(variants, list) and variants:
                for variant in variants:
                    if isinstance(variant, dict) and variant.get("type") != "null":
                        return self._example_value_for_schema(variant, defs, depth + 1)
                return None

        # Schema-provided hints beat synthetic placeholders.
        if "examples" in field_schema and isinstance(field_schema["examples"], list) and field_schema["examples"]:
            return field_schema["examples"][0]
        if "default" in field_schema and field_schema["default"] is not None:
            return field_schema["default"]
        enum_values = field_schema.get("enum")
        if isinstance(enum_values, list) and enum_values:
            return enum_values[0]
        const_value = field_schema.get("const")
        if const_value is not None:
            return const_value

        field_type = field_schema.get("type")
        if isinstance(field_type, list):
            non_null = [t for t in field_type if t != "null"]
            field_type = non_null[0] if non_null else None

        if field_type == "string":
            return "example_string"
        if field_type == "integer":
            return 42
        if field_type == "number":
            return 3.14
        if field_type == "boolean":
            return True
        if field_type == "array":
            item_schema = field_schema.get("items")
            item = self._example_value_for_schema(item_schema, defs, depth + 1)
            return [item] if item is not None else ["example_item"]
        if field_type == "object" or "properties" in field_schema:
            properties = field_schema.get("properties")
            if isinstance(properties, dict) and properties:
                return {
                    name: self._example_value_for_schema(sub, defs, depth + 1)
                    for name, sub in properties.items()
                }
            return {"key": "value"}
        return None

    def _strip_reasoning_noise(self, content: str) -> str:
        """Remove model reasoning noise (think tags, Harmony markup, wrappers).

        The prompted lane calls `provider._generate_internal` directly, which
        returns RAW content — reasoning models can wrap output in
        `<think>...</think>` blocks whose braces defeat the JSON extraction
        regexes below. `normalize_assistant_text` is the shared, capability-
        gated helper (no-op for models without configured thinking tags).
        """
        provider = getattr(self, "current_provider", None)
        if provider is None or not isinstance(content, str) or not content:
            return content
        try:
            cleaned, _reasoning = normalize_assistant_text(
                content,
                architecture_format=getattr(provider, "architecture_config", None),
                model_capabilities=getattr(provider, "model_capabilities", None),
            )
        except Exception:
            return content
        # An all-reasoning response (empty after stripping) keeps the original
        # text so extraction can still scavenge JSON from inside the block.
        return cleaned if isinstance(cleaned, str) and cleaned.strip() else content

    def _extract_json(self, content: str) -> str:
        """
        Extract JSON from response content that might contain additional text.

        Args:
            content: Response content

        Returns:
            Extracted JSON string

        Raises:
            json.JSONDecodeError: If no valid JSON found
        """
        # First try to parse the content directly
        content = content.strip()
        if content.startswith('{') and content.endswith('}'):
            return content
        # A bare top-level ARRAY must survive extraction whole (adversarial
        # find 2026-07-13: the object regex below extracted only the FIRST
        # element of [{...}, {...}] — the single-list-wrapper coercer then
        # validated a one-item list and items 2..N were silently dropped).
        if content.startswith('[') and content.endswith(']'):
            return content

        # Reasoning noise (think blocks / Harmony markup) defeats the regexes
        # below — braces inside a <think> block win the first-object match.
        # Strip only AFTER the fast paths so pure-JSON content that merely
        # CONTAINS literal tag text inside a string value is never mutated.
        stripped = self._strip_reasoning_noise(content).strip()
        if stripped and stripped != content:
            content = stripped
            if content.startswith('{') and content.endswith('}'):
                return content
            if content.startswith('[') and content.endswith(']'):
                return content

        # Look for JSON within code blocks (object or array)
        json_pattern = r'```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```'
        match = re.search(json_pattern, content, re.DOTALL)
        if match:
            return match.group(1)

        # Look for JSON object in the content
        json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        match = re.search(json_pattern, content, re.DOTALL)
        if match:
            return match.group(0)

        # If nothing found, try the original content
        return content

    def _simplify_enum_schemas(self, schema: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, Dict[str, str]]]:
        """
        Simplify enum schemas for prompted providers while preserving enum mappings.

        Args:
            schema: Original JSON schema

        Returns:
            Tuple of (simplified_schema, enum_mappings)
            enum_mappings maps field_paths to {enum_notation: enum_value}
        """
        if '$defs' not in schema:
            return schema, {}

        # Find enum definitions and build mappings
        enum_mappings = {}
        enum_refs_to_simplify = {}

        for def_name, def_schema in schema['$defs'].items():
            if def_schema.get('type') == 'string' and 'enum' in def_schema:
                ref_key = f"#/$defs/{def_name}"
                enum_values = def_schema['enum']

                # Build mapping from Python enum notation to actual values
                enum_class_name = def_name
                field_mappings = {}
                for value in enum_values:
                    # Map both "EnumClass.VALUE_NAME" and "<EnumClass.VALUE_NAME: 'value'>" patterns
                    enum_notation = f"{enum_class_name}.{value.upper().replace(' ', '_')}"
                    field_mappings[enum_notation] = value
                    # Also handle the repr format
                    repr_notation = f"<{enum_class_name}.{value.upper().replace(' ', '_')}: '{value}'>"
                    field_mappings[repr_notation] = value

                enum_refs_to_simplify[ref_key] = {
                    'type': 'string',
                    'description': f"Use one of: {', '.join(enum_values)}. IMPORTANT: Use the exact string values, not Python enum notation.",
                    'enum': enum_values
                }

                # Store mappings by reference for later use
                enum_mappings[ref_key] = field_mappings

        # Create simplified schema by replacing enum references
        def replace_enum_refs(obj, path=""):
            if isinstance(obj, dict):
                if '$ref' in obj and obj['$ref'] in enum_refs_to_simplify:
                    # Store the field path for this enum reference
                    if path:
                        enum_mappings[path] = enum_mappings[obj['$ref']]
                    return enum_refs_to_simplify[obj['$ref']]
                return {k: replace_enum_refs(v, f"{path}.{k}" if path else k) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [replace_enum_refs(item, path) for item in obj]
            return obj

        simplified_schema = replace_enum_refs(schema)

        # Remove the $defs section since we've inlined the enum definitions
        if '$defs' in simplified_schema:
            # Only remove enum definitions, keep other definitions
            remaining_defs = {k: v for k, v in simplified_schema['$defs'].items() 
                            if not (v.get('type') == 'string' and 'enum' in v)}
            if remaining_defs:
                simplified_schema['$defs'] = remaining_defs
            else:
                del simplified_schema['$defs']

        return simplified_schema, enum_mappings

    def _preprocess_enum_response(self, data: Dict[str, Any], enum_mappings: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
        """
        Preprocess LLM response to convert Python enum notation back to valid enum values.

        Args:
            data: Parsed JSON data from LLM
            enum_mappings: Mappings from field paths to enum notation conversions

        Returns:
            Preprocessed data with enum notations converted to valid values
        """
        if not enum_mappings:
            return data

        def convert_enum_values(obj, path=""):
            if isinstance(obj, dict):
                result = {}
                for key, value in obj.items():
                    field_path = f"{path}.{key}" if path else key

                    # Check if this field has enum mappings
                    field_mappings = None
                    for enum_path, mappings in enum_mappings.items():
                        if field_path in enum_path or enum_path in field_path:
                            field_mappings = mappings
                            break

                    if field_mappings and isinstance(value, str):
                        # Try to convert enum notation to actual value
                        converted_value = field_mappings.get(value, value)
                        result[key] = converted_value
                    else:
                        result[key] = convert_enum_values(value, field_path)
                return result
            elif isinstance(obj, list):
                return [convert_enum_values(item, path) for item in obj]
            return obj

        return convert_enum_values(data)
