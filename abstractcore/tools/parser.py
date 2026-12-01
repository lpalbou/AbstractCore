"""
Architecture-based tool call parsing and formatting.

This module handles the detection and parsing of tool calls from model
responses based on their architecture.
"""

import ast
import functools
import json
import re
from typing import Any, Dict, Iterable, List, Optional
from enum import Enum

from .core import ToolCall, ToolDefinition
from ..architectures import detect_architecture, get_architecture_format
from ..utils.jsonish import loads_dict_like as _jsonish_loads_dict_like
from ..utils.structured_logging import get_logger

logger = get_logger(__name__)


def _loads_dict_like(raw: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON-ish or Python-literal dict safely.

    Many OSS models emit tool arguments with single quotes and Python literals
    (True/False/None) even when asked for strict JSON. We accept both to keep
    tool calling robust.
    """
    return _jsonish_loads_dict_like(raw)


class ToolFormat(Enum):
    """Tool call formats for different architectures."""

    # JSON-based
    RAW_JSON = "raw_json"              # {"name": "...", "arguments": {...}}
    FUNCTION_CALL = "function_call"    # <function_call>...</function_call>
    SPECIAL_TOKEN = "special_token"    # <|tool_call|>...

    # Code-based
    TOOL_CODE = "tool_code"           # ```tool_code\nfunc(...)```

    # XML-based
    XML_WRAPPED = "xml_wrapped"       # <tool_call>...</tool_call>
    XMLISH_PARAMETER = "xmlish_parameter"  # <tool_call><function=name><parameter=k>v</parameter></function></tool_call>

    # Native
    NATIVE = "native"                 # API-level tool calls


def _has_json_tool_pattern(response: str) -> bool:
    """Check if response contains JSON tool call pattern."""
    # Look for JSON objects that look like tool calls
    json_pattern = r'\{[^{}]*["\']name["\'][^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    return bool(re.search(json_pattern, response, re.DOTALL))

def _has_bracket_tool_prefix(response: str) -> bool:
    """Check if response contains a `tool: [name]: {...}` style tool call prefix."""
    if not response:
        return False
    return bool(re.search(r'(?im)^\s*tool\s*:\s*\[[^\]]+\]\s*:\s*\{', response))

def _has_harmony_tool_prefix(response: str) -> bool:
    """Check if response contains a Harmony/ChatML-style tool call marker.

    Example emitted by some models:
        <|channel|>commentary to=list_files <|constrain|>json<|message|>{"directory_path": "..."}
    """
    if not response:
        return False
    return "<|channel|>" in response and "<|message|>" in response and "to=" in response


def detect_tool_calls(response: str, model_name: Optional[str] = None) -> bool:
    """
    Detect if response contains tool calls.

    Args:
        response: Model response text
        model_name: Optional model name for architecture detection

    Returns:
        True if tool calls detected
    """
    if not response or not response.strip():
        return False

    # Get expected format from architecture
    tool_format = _get_tool_format(model_name)

    # Some models emit a CLI-like prefix format regardless of architecture.
    if _has_bracket_tool_prefix(response):
        return True
    if _has_harmony_tool_prefix(response):
        return True

    # Check format-specific patterns (case-insensitive)
    response_lower = response.lower()
    if tool_format == ToolFormat.TOOL_CODE:
        return "```tool_code" in response_lower or "```tool_call" in response_lower
    elif tool_format == ToolFormat.SPECIAL_TOKEN:
        # Qwen uses <|tool_call|> ... </|tool_call|>
        # Gemma4 uses <|tool_call> ... <tool_call|>
        # Liquid LFM2.5 uses <|tool_call_start|> ... <|tool_call_end|>
        return (
            "<|tool_call|>" in response_lower
            or "<|tool_call>" in response_lower
            or "<|tool_call_start|>" in response_lower
        )
    elif tool_format == ToolFormat.FUNCTION_CALL:
        return "<function_call" in response_lower or _has_json_tool_pattern(response)
    elif tool_format == ToolFormat.XML_WRAPPED:
        return "<tool_call>" in response_lower
    else:
        # Try common patterns (case-insensitive)
        return any([
            "```tool_code" in response_lower,
            "```tool_call" in response_lower,
            "<|tool_call|>" in response_lower,
            "<|tool_call>" in response_lower,
            "<|tool_call_start|>" in response_lower,
            "<function_call" in response_lower,
            "<tool_call>" in response_lower,
            _has_bracket_tool_prefix(response),
            _has_harmony_tool_prefix(response),
            _has_json_tool_pattern(response),
        ])

    # Additional check for plain JSON when no specific format is detected
    if tool_format == ToolFormat.RAW_JSON:
        return _has_json_tool_pattern(response)


def detect_unparsed_tool_intent(response: str) -> bool:
    """True when text carries explicit tool-call syntax despite parsing to zero calls.

    Callers use this AFTER `parse_tool_calls` returned nothing: a `<tool_call>`
    wrapper together with a `<function=` tag (or a JSON name/arguments pair) is
    near-certain tool INTENT, and treating such a response as a final answer
    silently ends an agent loop on a malformed call. Detection only — the caller
    decides how to surface it (log, response warning, feedback to the model).
    """
    if not isinstance(response, str):
        return False
    low = response.lower()
    has_wrapper = "<tool_call" in low
    has_function = "<function=" in low
    has_parameter = "<parameter=" in low
    if has_wrapper and (
        has_function
        or has_parameter  # e.g. <tool_call><web.search><parameter=...> — dotted bare tag
        or ('"name"' in low and '"arguments"' in low)
    ):
        return True
    # Wrapper-less qwen3_coder block: <function=...> plus at least one
    # <parameter=...> is still unmistakable intent; a bare mention of either
    # marker alone stays prose.
    return has_function and has_parameter


def offered_tool_name(name: Any, tool_names: Optional[Iterable[str]]) -> Optional[str]:
    """The offered tool `name` refers to (exact, wire alias or namespaced), or None.

    The one rule for a tool call written as a JSON object (an envelope-less object
    or a ```json block), streamed or not: it is a call only when it names a tool
    offered on this request. Without that, a JSON ANSWER that happens to carry a
    "name" key (`{"name": "Maria Lopez", ...}`) would become a call.
    """
    if not isinstance(name, str) or not name.strip() or not tool_names:
        return None
    name = name.strip()
    names = [n for n in tool_names if isinstance(n, str) and n]
    if name in names:
        return name
    from .wire_naming import map_namespaced_tool_name, resolve_wire_tool_name

    return resolve_wire_tool_name(name, names) or map_namespaced_tool_name(name, names)


def parse_tool_calls(
    response: str,
    model_name: Optional[str] = None,
    tool_names: Optional[Iterable[str]] = None,
) -> List[ToolCall]:
    """
    Parse tool calls from response.

    Args:
        response: Model response containing tool calls
        model_name: Optional model name for architecture detection
        tool_names: Names of the tools offered on this request. A call written as
            a JSON object (no tool-call envelope, or a ```json block) is kept only
            when it names one of them; with an empty collection no JSON object is
            a call. ``None`` means the caller does not know the offered tools:
            JSON objects are then read as before (any name), and the caller must
            check the names itself.

    Returns:
        List of parsed tool calls
    """
    if not response or not response.strip():
        return []

    # Get expected format
    tool_format = _get_tool_format(model_name)

    # Parse based on format
    parsers = {
        ToolFormat.TOOL_CODE: _parse_tool_code,
        ToolFormat.SPECIAL_TOKEN: _parse_special_token,
        ToolFormat.FUNCTION_CALL: _parse_function_call,
        ToolFormat.XML_WRAPPED: _parse_xml_wrapped,
        ToolFormat.RAW_JSON: _parse_raw_json,
        ToolFormat.NATIVE: _parse_any_format  # Native tools use any format as fallback
    }

    parser = parsers.get(tool_format, _parse_any_format)
    # JSON objects are read by `_parse_raw_json` alone (as the format's parser or
    # in the generic fallback); it keeps only calls to an offered tool. Where a bare
    # JSON object IS the declared call syntax (`json` families, unknown models), an
    # object with the call's shape naming no offered tool is still returned, so the
    # caller reports it as a call to an unavailable tool (`tool_call_error`) instead
    # of taking it for the answer.
    # With no tools offered nothing is a call: an empty roster keeps no call shape either.
    json_declared = (tool_format == ToolFormat.RAW_JSON or not model_name) and bool(tool_names)
    json_kwargs = {"tool_names": tool_names, "keep_call_shapes": json_declared}
    if parser in (_parse_raw_json, _parse_any_format):
        calls = parser(response, **json_kwargs)
    else:
        calls = parser(response)
    # Fallback: some models emit tool syntax that doesn't match their expected architecture format
    # (e.g., `tool: [name]: {...}` or partial tags). Try the generic parser when needed.
    if not calls and parser is not _parse_any_format:
        calls = _parse_any_format(response, **json_kwargs)
    if calls:
        from .arg_canonicalizer import canonicalize_tool_arguments

        for call in calls:
            call.arguments = canonicalize_tool_arguments(call.name, call.arguments)
    return calls


def format_tool_prompt(
    tools: List[ToolDefinition],
    model_name: Optional[str] = None,
    *,
    include_tool_list: bool = True,
    include_examples: bool = True,
) -> str:
    """
    Format tools into a system prompt based on model architecture.

    Args:
        tools: List of tool definitions
        model_name: Optional model name for architecture detection
        include_tool_list: If False, omit per-tool listings (only include tool-call protocol/rules)
        include_examples: If False, omit examples even if tools provide them

    Returns:
        Formatted system prompt
    """
    if not tools:
        return "You are a helpful AI assistant."

    # Get tool format
    tool_format = _get_tool_format(model_name)

    # A declared native CONVENTION wins over the generic syntax-family prompt.
    # Teaching a format the model never saw in training measurably degrades tool
    # calling: under the generic XML prompt, qwen3_6 emits `{"name": "read_file",
    # {...}}` — the "arguments" key missing entirely — and the call is unparseable.
    if _get_tool_calling_format(model_name) == "qwen3_coder":
        return _format_qwen3_coder_style(
            tools,
            model_name=model_name,
            include_tool_list=include_tool_list,
            include_examples=include_examples,
        )

    # Format based on architecture
    if tool_format == ToolFormat.TOOL_CODE:
        return _format_gemma_style(tools, include_tool_list=include_tool_list, include_examples=include_examples)
    elif tool_format == ToolFormat.SPECIAL_TOKEN:
        return _format_qwen_style(tools, model_name=model_name, include_tool_list=include_tool_list, include_examples=include_examples)
    elif tool_format == ToolFormat.FUNCTION_CALL:
        return _format_llama_style(tools, include_tool_list=include_tool_list, include_examples=include_examples)
    elif tool_format == ToolFormat.XML_WRAPPED:
        return _format_xml_style(tools, include_tool_list=include_tool_list, include_examples=include_examples)
    elif tool_format == ToolFormat.RAW_JSON:
        return _format_json_style(tools, include_tool_list=include_tool_list, include_examples=include_examples)
    else:
        return _format_generic_style(tools, include_tool_list=include_tool_list, include_examples=include_examples)


# Internal helpers

def _format_python_literal(value: Any) -> str:
    """Render a value as a Python literal for Pythonic tool-call formats."""
    return repr(value)


def _format_pythonic_call(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Format a Pythonic call expression such as `tool(arg="value")`."""
    if not isinstance(arguments, dict) or not arguments:
        return f"{tool_name}()"

    parts = []
    expanded: Dict[str, Any] = {}
    for key, value in arguments.items():
        key_str = str(key)
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key_str):
            parts.append(f"{key_str}={_format_python_literal(value)}")
        else:
            expanded[key_str] = value
    if expanded:
        parts.append(f"**{_format_python_literal(expanded)}")
    return f"{tool_name}({', '.join(parts)})"


def _literal_from_ast_node(node: ast.AST) -> Any:
    """Safely convert a Python AST expression node to a plain value."""
    try:
        return ast.literal_eval(node)
    except Exception:
        pass

    if isinstance(node, ast.Name):
        lower = node.id.lower()
        if lower == "true":
            return True
        if lower == "false":
            return False
        if lower in {"none", "null"}:
            return None
        return node.id

    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _call_name_from_ast(func: ast.AST) -> Optional[str]:
    """Return the dotted function name from an AST call node."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = _call_name_from_ast(func.value)
        return f"{base}.{func.attr}" if base else func.attr
    return None


def _parse_pythonic_tool_payload(payload: str) -> List[ToolCall]:
    """Parse Pythonic tool calls such as `[tool(arg="value")]`.

    Liquid LFM2.5 documents tool calls as a list of function-call expressions
    wrapped in `<|tool_call_start|>` / `<|tool_call_end|>` special tokens.
    This parser uses Python's AST, not eval, so emitted calls are inspected
    without executing model text.
    """
    source = (payload or "").strip()
    if not source:
        return []

    try:
        body = ast.parse(source, mode="eval").body
    except SyntaxError:
        if "[" in source and "]" in source:
            bracketed = source[source.find("[") : source.rfind("]") + 1]
            try:
                body = ast.parse(bracketed, mode="eval").body
            except SyntaxError:
                return []
        else:
            return []

    nodes: List[ast.AST]
    if isinstance(body, (ast.List, ast.Tuple)):
        nodes = list(body.elts)
    else:
        nodes = [body]

    tool_calls: List[ToolCall] = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue

        name = _call_name_from_ast(node.func)
        if not isinstance(name, str) or not name.strip():
            continue

        arguments: Dict[str, Any] = {}
        if node.args:
            if len(node.args) == 1:
                positional = _literal_from_ast_node(node.args[0])
                if isinstance(positional, dict):
                    arguments.update(positional)
                else:
                    arguments["_args"] = [positional]
            else:
                arguments["_args"] = [_literal_from_ast_node(arg) for arg in node.args]

        for keyword in node.keywords:
            value = _literal_from_ast_node(keyword.value)
            if keyword.arg is None:
                if isinstance(value, dict):
                    arguments.update(value)
                continue
            arguments[keyword.arg] = value

        tool_calls.append(ToolCall(name=name.strip(), arguments=arguments, call_id=None))

    return tool_calls

def _sanitize_tool_call_tags(response: str) -> str:
    """
    Sanitize malformed tool call tags before parsing.

    Handles common LLM output malformations across "special token" tool-call formats:
    - Doubled opening tags: <|tool_call|><|tool_call|> → <|tool_call|>
    - Doubled opening tags (Gemma4): <|tool_call><|tool_call> → <|tool_call>
    - Doubled closing tags: </|tool_call|></|tool_call|> → </|tool_call|>
    - Doubled closing tags (Gemma4): <tool_call|><tool_call|> → <tool_call|>
    - Malformed closing with }: </|tool_call|} → </|tool_call|>

    Args:
        response: Raw model response text

    Returns:
        Sanitized response with normalized tool call syntax
    """
    if not response:
        return response

    original = response

    # Fix doubled/multiple opening tags (collapse to single) for both:
    # - Qwen:   <|tool_call|>
    # - Gemma4: <|tool_call>
    response = re.sub(r'(<\|tool_call\|>\s*)+', r'<|tool_call|>', response, flags=re.IGNORECASE)
    response = re.sub(r'(<\|tool_call>\s*)+', r'<|tool_call>', response, flags=re.IGNORECASE)
    response = re.sub(r'(<\|tool_call_start\|>\s*)+', r'<|tool_call_start|>', response, flags=re.IGNORECASE)

    # Fix malformed closing tags with } instead of |>
    # Handles: </|tool_call|} → </|tool_call|>
    response = re.sub(
        r'</\|tool_call\|\}',
        r'</|tool_call|>',
        response,
        flags=re.IGNORECASE
    )

    # Fix doubled/multiple closing tags (collapse to single)
    response = re.sub(r'(</\|tool_call\|>\s*)+', r'</|tool_call|>', response, flags=re.IGNORECASE)
    response = re.sub(r'(<tool_call\|>\s*)+', r'<tool_call|>', response, flags=re.IGNORECASE)
    response = re.sub(r'(<\|tool_call_end\|>\s*)+', r'<|tool_call_end|>', response, flags=re.IGNORECASE)

    if response != original:
        logger.debug(f"Sanitized malformed tool call tags")

    return response


def _get_tool_calling_format(model_name: Optional[str]) -> str:
    """Read the architecture's declared native tool-call CONVENTION, if any.

    `tool_format` says which syntax family we parse; `tool_calling_format` names the
    exact convention the model was TRAINED on. The two are not interchangeable: the
    qwen3_6 / qwen3_5_agentic families declare `tool_format: "xml"` (so the parser
    accepts `<tool_call>` wrappers) AND `tool_calling_format: "qwen3_coder"`, whose
    payload is `<function=name><parameter=k>v</parameter></function>` — NOT the
    JSON-in-`<tool_call>` shape our generic XML prompt teaches.

    Until 2026-08-08 nothing outside the schema tests read this key, so those models
    were prompted with a convention they never saw in training. The read path already
    accepted both (`_parse_xml_wrapped` case 2), so only the prompt was wrong.
    """
    if not model_name:
        return ""
    try:
        architecture = detect_architecture(model_name)
        arch_format = get_architecture_format(architecture)
    except Exception:
        return ""
    return str((arch_format or {}).get("tool_calling_format") or "").strip().lower()


def _get_tool_format(model_name: Optional[str]) -> ToolFormat:
    """Get tool format for a model."""
    if not model_name:
        # When no model specified, use NATIVE which triggers _parse_any_format
        # This ensures all formats are tried including <|tool_call|> special tokens
        return ToolFormat.NATIVE

    architecture = detect_architecture(model_name)
    arch_format = get_architecture_format(architecture)

    tool_format = str(arch_format.get("tool_format", "json") or "").strip().lower()
    message_format = str(arch_format.get("message_format", "") or "").strip().lower()

    # tool_format values are defined in `abstractcore/assets/architecture_formats.json`.
    # We interpret them as the model's *preferred tool-call syntax* and fall back to
    # `_parse_any_format` when the model emits a different convention.
    if tool_format == "special_token":
        return ToolFormat.SPECIAL_TOKEN
    if tool_format in {"xml", "glm_xml"}:
        return ToolFormat.XML_WRAPPED
    if tool_format == "pythonic":
        return ToolFormat.TOOL_CODE
    if tool_format == "json":
        return ToolFormat.RAW_JSON
    if tool_format in {"openai_functions", "native", "none"}:
        # Native/OpenAI-functions tool calls are expected in structured response fields, not text.
        # If tool syntax leaks into content, we parse with the generic fallback.
        return ToolFormat.NATIVE

    if tool_format == "prompted":
        # "prompted" indicates the model relies on prompt-injected tool syntax.
        # Choose the most likely format based on the architecture's message format.
        # - Qwen/ChatML-like formats generally use <|tool_call|> special tokens.
        if message_format == "im_start_end":
            return ToolFormat.SPECIAL_TOKEN
        # - LLaMA-style prompted tools commonly use <function_call>...</function_call>.
        return ToolFormat.FUNCTION_CALL

    # Conservative fallback: function-call wrapper (and then _parse_any_format fallback).
    return ToolFormat.FUNCTION_CALL




def _parse_special_token(response: str) -> List[ToolCall]:
    """Parse special-token tool calls with robust fallback.

    Supported variants:
    - Qwen-style:   <|tool_call|>{...}</|tool_call|>
    - Gemma4-style: <|tool_call>call:tool_name{...}<tool_call|>
    - LFM2.5-style: <|tool_call_start|>[tool(arg="value")]<|tool_call_end|>
    """
    tool_calls = []

    # SANITIZE FIRST: Fix malformed tags (doubled tags, broken closing tags)
    response = _sanitize_tool_call_tags(response)

    # Pre-process: Remove markdown code fences that might wrap tool calls
    # This handles cases like ```json\n<|tool_call|>...\n```
    cleaned_response = re.sub(r'```(?:json|python|tool_code|tool_call)?\s*\n', '', response, flags=re.IGNORECASE)
    cleaned_response = re.sub(r'\n```\s*(?=\n|$)', '', cleaned_response)

    # First, find all tool call positions to avoid duplicates from overlapping patterns
    all_matches = []

    open_tag = r'<\|tool_call\|?>'
    close_tag = r'(?:</\|tool_call\|>|<tool_call\|>)'

    # Strategy 1: Look for properly closed tags (Qwen + Gemma4)
    pattern_with_close = open_tag + r'\s*(.*?)\s*' + close_tag
    for match in re.finditer(pattern_with_close, cleaned_response, re.DOTALL | re.IGNORECASE):
        all_matches.append((match.start(), match.end(), match.group(1).strip()))

    # Liquid LFM2.5-style special-token block.
    liquid_pattern = r'<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>'
    for match in re.finditer(liquid_pattern, cleaned_response, re.DOTALL | re.IGNORECASE):
        all_matches.append((match.start(), match.end(), match.group(1).strip()))

    # Strategy 2: Look for opening tags followed by valid JSON (no closing tag)
    pattern_no_close = (
        open_tag
        + r'\s*(\{(?:[^{}]|(?:\{[^{}]*\}))*\})\s*(?:'
        + close_tag
        + r'|$|\n|<)'
    )
    for match in re.finditer(pattern_no_close, cleaned_response, re.DOTALL | re.IGNORECASE):
        # Check if this match overlaps with any closed tag match
        overlaps = False
        for closed_start, closed_end, _ in all_matches:
            if match.start() >= closed_start and match.start() < closed_end:
                overlaps = True
                break
        if not overlaps:
            all_matches.append((match.start(), match.end(), match.group(1).strip()))

    # Strategy 3: Ultra-robust pattern - just find start tag + JSON, ignore ending completely
    pattern_start_json = open_tag + r'\s*(\{[^<]*?\})'
    for match in re.finditer(pattern_start_json, cleaned_response, re.DOTALL | re.IGNORECASE):
        # Check if this match overlaps with any previous matches
        overlaps = False
        for prev_start, prev_end, _ in all_matches:
            if match.start() >= prev_start and match.start() < prev_end:
                overlaps = True
                break
        if not overlaps:
            json_candidate = match.group(1).strip()
            # Basic validation that it looks like JSON and contains tool structure
            # Accept "name", "command", or "function" as valid tool identifiers
            if (json_candidate.startswith('{') and json_candidate.endswith('}') and
                ('"name"' in json_candidate or '"command"' in json_candidate or '"function"' in json_candidate)):
                all_matches.append((match.start(), match.end(), json_candidate))

    # Sort by position and parse each match
    all_matches.sort(key=lambda x: x[0])
    for _, _, payload in all_matches:
        try:
            payload = payload.strip()

            # Handle cases where there might be trailing text after the JSON
            if payload.count('{') > payload.count('}'):
                # Missing closing braces - try to add them
                missing_braces = payload.count('{') - payload.count('}')
                payload += '}' * missing_braces

            # Try to find the JSON object boundaries more precisely
            brace_count = 0
            json_end = -1
            for i, char in enumerate(payload):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_end = i + 1
                        break

            if json_end > 0:
                payload = payload[:json_end]

            tool_data: Any = None
            # Try normal JSON parsing first (Qwen-style tool payloads)
            try:
                tool_data = json.loads(payload)
            except json.JSONDecodeError:
                # Fallback: Escape newlines/tabs only inside JSON string values
                # This prevents escaping structural newlines which would break parsing
                # Algorithm: Track when inside/outside strings, only escape within strings
                in_string = False
                escaped = False
                fixed = []

                for char in payload:
                    if escaped:
                        # Previous char was backslash, this is part of escape sequence
                        fixed.append(char)
                        escaped = False
                    elif char == '\\':
                        # Start of escape sequence
                        fixed.append(char)
                        escaped = True
                    elif char == '"':
                        # Toggle string context
                        in_string = not in_string
                        fixed.append(char)
                    elif in_string and char == '\n':
                        # Newline inside string - escape it
                        fixed.append('\\n')
                    elif in_string and char == '\r':
                        # CR inside string - escape it
                        fixed.append('\\r')
                    elif in_string and char == '\t':
                        # Tab inside string - escape it
                        fixed.append('\\t')
                    else:
                        # Normal character or structural whitespace
                        fixed.append(char)

                fixed_json = ''.join(fixed)
                try:
                    tool_data = json.loads(fixed_json)
                except json.JSONDecodeError:
                    tool_data = None
            except Exception:
                tool_data = None

            if not isinstance(tool_data, dict):
                tool_data = _loads_dict_like(payload)

            if isinstance(tool_data, dict):
                # Normalize field names: accept "name", "command", "function", "tool", "action"
                tool_name = None
                if "name" in tool_data:
                    tool_name = tool_data["name"]
                elif "command" in tool_data:
                    tool_name = tool_data["command"]
                elif "function" in tool_data:
                    tool_name = tool_data["function"]
                elif "tool" in tool_data:
                    tool_name = tool_data["tool"]
                elif "action" in tool_data:
                    tool_name = tool_data["action"]

                if tool_name:
                    tool_calls.append(ToolCall(
                        name=tool_name,
                        arguments=tool_data.get("arguments", tool_data.get("params", tool_data.get("parameters", {}))),
                        call_id=tool_data.get("id")
                    ))
                continue

            # Gemma4-style payloads: `call:tool_name{...json...}`
            #
            # From tokenizer_config.json response_schema:
            #   call\:(?P<name>\w+)(?P<arguments>\{.*\})
            call_match = re.search(r'(?is)\bcall\s*:\s*(?P<name>\w+)\s*(?P<arguments>\{.*\})', payload)
            if call_match:
                name = call_match.group("name")
                args_raw = call_match.group("arguments")
                args = _loads_dict_like(args_raw)
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append(ToolCall(name=name, arguments=args, call_id=None))
                continue

            pythonic_calls = _parse_pythonic_tool_payload(payload)
            if pythonic_calls:
                tool_calls.extend(pythonic_calls)
        except json.JSONDecodeError as e:
            logger.debug(f"JSON decode error for tool call: {e}, payload: {repr(payload)}")
            continue

    return tool_calls


def _parse_function_call(response: str) -> List[ToolCall]:
    """Parse LLaMA-style <function_call> format."""
    tool_calls = []

    # Pattern for function call format
    pattern = r'<function_call>\s*({.*?})\s*</function_call>'

    for match in re.finditer(pattern, response, re.DOTALL):
        try:
            json_str = match.group(1)
            tool_data = _loads_dict_like(json_str)
            if not isinstance(tool_data, dict):
                continue

            tool_call = ToolCall(
                name=tool_data.get("name", ""),
                arguments=tool_data.get("arguments", tool_data.get("parameters", {})),
                call_id=tool_data.get("id")
            )
            tool_calls.append(tool_call)

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse function call JSON: {json_str} - {e}")

    return tool_calls


_XML_TOOL_NAME_PATTERN = r"[a-zA-Z_][a-zA-Z0-9_-]*"
# Inside an explicit `<function=...>` tag the context is already unambiguous tool
# intent, so the name charset can safely admit dots: models drift into OpenAI-style
# namespaced names (`functions.browser_probe` — observed live on Qwen3.8-Flash-Next,
# session acode-912712976c0c, where the dot made the whole block unparseable and the
# ReAct loop concluded on a tool call). The bare-tag fallback keeps the strict
# pattern: `<ns.tag>` in prose/HTML must not become a tool call.
_XML_FUNCTION_NAME_PATTERN = r"[a-zA-Z_][a-zA-Z0-9_.-]*"
_XML_TOOL_RESERVED_TAGS = {"tool_call", "function_call", "function", "parameter"}


def _strip_pretty_xml_parameter_value(raw_value: str) -> str:
    """Remove only pretty-print wrapper newlines from an XML-ish parameter value."""
    value = (raw_value or "").replace("\r\n", "\n")
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    return value


def _parse_xmlish_parameters(body: str) -> Dict[str, Any]:
    """Parse repeated <parameter=name>value</parameter> children."""
    arguments: Dict[str, Any] = {}
    for param_match in re.finditer(
        r"<parameter\s*=\s*([a-zA-Z0-9_-]+)\s*>(.*?)</parameter>",
        body or "",
        re.DOTALL | re.IGNORECASE,
    ):
        key = (param_match.group(1) or "").strip()
        if not key:
            continue
        arguments[key] = _strip_pretty_xml_parameter_value(param_match.group(2) or "")
    return arguments


def _has_unterminated_xmlish_parameter(block: str) -> bool:
    """True when the last `<parameter=...>` of an UNCLOSED function block never closed."""
    openers = list(re.finditer(r"<parameter\s*=", block or "", re.IGNORECASE))
    if not openers:
        return False
    closers = list(re.finditer(r"</parameter\s*>", block or "", re.IGNORECASE))
    return not closers or closers[-1].start() < openers[-1].start()


def _iter_xml_tool_call_bodies_with_closure(response: str):
    """Yield (body, closed) after each <tool_call>; `closed` is False for a body
    whose </tool_call> never came (a missing final close tag is accepted)."""
    open_re = re.compile(r"<tool_call\b[^>]*>", re.IGNORECASE)
    close_re = re.compile(r"</tool_call\s*>", re.IGNORECASE)
    pos = 0

    while True:
        open_match = open_re.search(response, pos)
        if not open_match:
            break

        close_match = close_re.search(response, open_match.end())
        if close_match:
            yield response[open_match.end():close_match.start()], True
            pos = close_match.end()
            continue

        next_open = open_re.search(response, open_match.end())
        body_end = next_open.start() if next_open else len(response)
        yield response[open_match.end():body_end], False
        pos = body_end


def _iter_xml_tool_call_bodies(response: str):
    """Yield bodies after <tool_call>, accepting a missing final </tool_call>."""
    for body, _closed in _iter_xml_tool_call_bodies_with_closure(response):
        yield body


_ARG_KV_TOOL_SEP_RE = re.compile(r"<tool_sep\s*>", re.IGNORECASE)


_ARG_KV_PAIR_RE = re.compile(
    r"<arg_key\s*>(.*?)</arg_key\s*>\s*<arg_value\s*>(.*?)</arg_value\s*>",
    re.DOTALL | re.IGNORECASE,
)
_ARG_KV_OPENER_RE = re.compile(r"<arg_(?:key|value)\b", re.IGNORECASE)


def _has_unterminated_arg_kv(region: str) -> bool:
    """True when an <arg_key>/<arg_value> pair was opened but never completed.

    A generation cut inside a value (length cap, abort) leaves the call
    incomplete; running it with that argument silently missing is worse than
    reporting it unparsed (same rule as the <parameter=...> lane).

    Structural, not a tag count: once every COMPLETE pair is removed, nothing may
    open another pair. A value that merely MENTIONS `<arg_key>k</arg_key>` (a file
    being written about this very format) sits inside a complete pair and is fine.
    """
    return bool(_ARG_KV_OPENER_RE.search(_ARG_KV_PAIR_RE.sub("", region or "")))


def _parse_arg_kv_tool_call(body: str, closed: bool = True) -> List[ToolCall]:
    """Parse the GLM/Laguna/HY V3 payload that pairs <arg_key> with <arg_value> tags.

    The tool name is bare leading text, not a tag:

        <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>

    HY V3 (Tencent Hy-Memory / Hy3) ends the name with a `<tool_sep>` token and may
    carry no arguments at all (wrapped in `<tool_calls>`, which the body iterator
    never mistakes for `<tool_call>`):

        <tool_call>get_weather<tool_sep>
        <arg_key>city</arg_key>
        <arg_value>Paris</arg_value>
        </tool_call>

    The name is ONLY the text before `<tool_sep>` (or before the first <arg_key>
    when the separator is absent) and must be a bare identifier: a malformed call
    whose "name" would be preamble prose is rejected, never returned garbled
    (mlx-lm PR #1211 review: a missing `<tool_sep>` made a parser return the whole
    preamble as the tool name).

    The separator can only END THE NAME, so it is looked for before the first
    <arg_key> only: an argument value that mentions `<tool_sep>` (GLM/Laguna writing
    a file about this format) never splits the call.

    `closed=False` marks a body whose </tool_call> never arrived. An argument-less
    HY call is accepted only when closed: `name<tool_sep>` followed by the end of
    the output is a generation cut before its arguments, not a call to run.

    Emitters render string arguments verbatim and JSON-encode everything else, so
    each value is decoded as JSON when possible and kept as raw text otherwise.
    """
    if not isinstance(body, str):
        return []
    first_key = re.search(r"<arg_key\s*>", body, re.IGNORECASE)
    sep = _ARG_KV_TOOL_SEP_RE.search(body, 0, first_key.start() if first_key else len(body))
    if sep is None and first_key is None:
        return []

    if sep is not None:
        raw_name = body[:sep.start()]
        region = body[sep.end():]
    else:
        raw_name = body[:first_key.start()]
        region = body[first_key.start():]

    name = raw_name.strip().strip("\"'")
    if not re.fullmatch(_XML_TOOL_NAME_PATTERN, name or ""):
        return []
    if _has_unterminated_arg_kv(region):
        return []

    arguments: Dict[str, Any] = {}
    for pair in _ARG_KV_PAIR_RE.finditer(region):
        key = (pair.group(1) or "").strip()
        if not key:
            continue

        raw_value = _strip_pretty_xml_parameter_value(pair.group(2) or "")
        try:
            arguments[key] = json.loads(raw_value.strip())
        except (json.JSONDecodeError, ValueError):
            arguments[key] = raw_value

    # Without the HY separator, a body with no complete pair is not this format.
    # With it, an argument-less call (`name<tool_sep>`) is a real call -- but only
    # when its </tool_call> arrived (otherwise it is a cut before the arguments).
    if not arguments and (sep is None or not closed):
        return []

    return [ToolCall(name=name, arguments=arguments, call_id=None)]


def _parse_xmlish_parameter_tool_calls(body: str) -> List[ToolCall]:
    """Parse XML-ish tool calls that encode arguments as <parameter=...> tags."""
    tool_calls: List[ToolCall] = []
    if not isinstance(body, str) or not body.strip():
        return tool_calls

    # Canonical Nemotron-style payload:
    #   <function=tool_name><parameter=x>...</parameter></function>
    function_re = re.compile(
        rf"<function\s*=\s*({_XML_FUNCTION_NAME_PATTERN})\s*>",
        re.IGNORECASE,
    )
    for func_match in function_re.finditer(body):
        func_name = (func_match.group(1) or "").strip()
        if not func_name:
            continue

        close_match = re.search(r"</function\s*>", body[func_match.end():], re.IGNORECASE)
        block_end = func_match.end() + close_match.start() if close_match else len(body)
        block = body[func_match.end():block_end]
        if not close_match and _has_unterminated_xmlish_parameter(block):
            # The output stopped INSIDE a parameter value (length cap, abort):
            # the call is incomplete. Running it with that argument silently
            # missing is worse than reporting it unparsed.
            continue
        arguments = _parse_xmlish_parameters(block)
        tool_calls.append(ToolCall(name=func_name, arguments=arguments, call_id=None))

    if tool_calls:
        return tool_calls

    # Recovery for malformed-but-observed payloads:
    #   <web_search><parameter=query>...</parameter></function>
    # or
    #   <web_search><parameter=query>...</parameter></web_search>
    direct_open_re = re.compile(rf"<({_XML_TOOL_NAME_PATTERN})\s*>", re.IGNORECASE)
    for open_match in direct_open_re.finditer(body):
        tool_name = (open_match.group(1) or "").strip()
        if not tool_name or tool_name.lower() in _XML_TOOL_RESERVED_TAGS:
            continue

        close_re = re.compile(rf"</(?:{re.escape(tool_name)}|function)\s*>", re.IGNORECASE)
        close_match = close_re.search(body, open_match.end())
        block_end = close_match.start() if close_match else len(body)
        arguments = _parse_xmlish_parameters(body[open_match.end():block_end])
        if not arguments:
            continue

        tool_calls.append(ToolCall(name=tool_name, arguments=arguments, call_id=None))

    return tool_calls


def _parse_xml_wrapped(response: str) -> List[ToolCall]:
    """Parse XML-wrapped tool calls."""
    tool_calls = []

    # Pattern for XML format.
    #
    # Supported inner payloads:
    # 1) JSON-ish dict (our canonical prompted-tool wrapper):
    #    <tool_call>{"name":"read_file","arguments":{...}}</tool_call>
    # 2) Nemotron XML-ish wrapper (observed in the wild):
    #    <tool_call>
    #      <function=write_file>
    #        <parameter=file_path>...</parameter>
    #        <parameter=content>...</parameter>
    #      </function>
    #    </tool_call>
    for body, closed in _iter_xml_tool_call_bodies_with_closure(response):
        if not isinstance(body, str):
            continue

        body_stripped = body.strip()

        # Case 1: JSON-ish dict inside <tool_call>...</tool_call>
        if body_stripped.startswith("{") and body_stripped.endswith("}"):
            try:
                tool_data = _loads_dict_like(body_stripped)
                if not isinstance(tool_data, dict):
                    continue

                tool_calls.append(ToolCall(
                    name=tool_data.get("name", ""),
                    arguments=tool_data.get("arguments", {}),
                    call_id=tool_data.get("id")
                ))
                continue
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse XML tool call JSON: {body_stripped} - {e}")
                continue

        # Case 2: GLM/Laguna/HY V3 <arg_key>/<arg_value> (and HY `name<tool_sep>`)
        # encoding, whose tool name is bare leading text rather than a tag, so it must
        # be tried before the tag scans below.
        arg_kv_calls = _parse_arg_kv_tool_call(body, closed=closed)
        if arg_kv_calls:
            tool_calls.extend(arg_kv_calls)
            continue

        # Case 3: XML-ish function/parameter encoding.
        tool_calls.extend(_parse_xmlish_parameter_tool_calls(body))

    return tool_calls


def _parse_tool_code(response: str) -> List[ToolCall]:
    """Parse tool_code block format."""
    tool_calls = []

    # Pattern for code block format
    pattern = r'```tool_code\s*\n(.*?)\n```'

    for match in re.finditer(pattern, response, re.DOTALL):
        code_content = match.group(1).strip()

        # Try to parse as JSON first
        try:
            tool_data = _loads_dict_like(code_content)
            if not isinstance(tool_data, dict):
                raise json.JSONDecodeError("not a dict", code_content, 0)
            tool_call = ToolCall(
                name=tool_data.get("name", ""),
                arguments=tool_data.get("arguments", {}),
                call_id=tool_data.get("id")
            )
            tool_calls.append(tool_call)

        except json.JSONDecodeError:
            # Try to parse as function call
            func_pattern = r'(\w+)\s*\((.*?)\)'
            func_match = re.search(func_pattern, code_content)

            if func_match:
                func_name = func_match.group(1)
                args_str = func_match.group(2)

                # Simple, safe argument parsing for common keyword args.
                arguments = {}
                if args_str.strip():
                    arg_pattern = r'(\w+)\s*=\s*(".*?"|\'.*?\'|[^,\)]+)'
                    for arg_match in re.finditer(arg_pattern, args_str):
                        key = arg_match.group(1)
                        raw_value = arg_match.group(2).strip()
                        value: Any = raw_value
                        if (raw_value.startswith('"') and raw_value.endswith('"')) or (
                            raw_value.startswith("'") and raw_value.endswith("'")
                        ):
                            value = raw_value[1:-1]
                        elif raw_value.lower() in ("true", "false"):
                            value = raw_value.lower() == "true"
                        elif raw_value.lower() in ("none", "null"):
                            value = None
                        else:
                            try:
                                value = int(raw_value)
                            except Exception:
                                try:
                                    value = float(raw_value)
                                except Exception:
                                    value = raw_value
                        arguments[str(key)] = value

                tool_call = ToolCall(
                    name=func_name,
                    arguments=arguments
                )
                tool_calls.append(tool_call)

    return tool_calls


def _parse_raw_json(
    response: str, *, tool_names: Optional[Iterable[str]] = None, keep_call_shapes: bool = False
) -> List[ToolCall]:
    """Parse tool calls written as JSON objects (envelope-less, or in a ```json block).

    With `tool_names` (the request's offered tools), an object is a call only when
    it names one of them (`offered_tool_name`, the rule the stream applies to
    ```json blocks); anything else is the model's answer. `None`: any name (a
    caller that does not know the offered tools). `keep_call_shapes`: also keep an
    object with the call's shape (`name` plus `arguments` or `parameters`) naming
    no offered tool, for a model whose declared syntax is that object.
    """
    tool_calls = []

    def _offered(tool_data: Dict[str, Any]) -> bool:
        if tool_names is None or offered_tool_name(tool_data.get("name"), tool_names) is not None:
            return True
        return keep_call_shapes and ("arguments" in tool_data or "parameters" in tool_data)

    # Try to find JSON objects that look like tool calls - handle nested objects
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*["\']name["\'][^{}]*(?:\{[^{}]*\}[^{}]*)*\}'

    read_spans = []
    for match in re.finditer(json_pattern, response):
        try:
            json_str = match.group(0)
            tool_data = _loads_dict_like(json_str)
            if not isinstance(tool_data, dict):
                continue

            if "name" in tool_data and _offered(tool_data):
                tool_call = ToolCall(
                    name=tool_data.get("name", ""),
                    arguments=tool_data.get("arguments", tool_data.get("parameters", {})),
                    call_id=tool_data.get("id")
                )
                tool_calls.append(tool_call)
                read_spans.append(match.span())

        except json.JSONDecodeError:
            continue

    # Also try to parse JSON from code blocks
    code_block_pattern = r'```(?:json|tool_code)?\s*\n(\{.*?\})\s*\n```'
    for match in re.finditer(code_block_pattern, response, re.DOTALL):
        start, end = match.span(1)
        if any(s <= start < e or start <= s < end for s, e in read_spans):
            continue  # the object inside this block was read above: one block, one call
        try:
            json_str = match.group(1).strip()
            tool_data = _loads_dict_like(json_str)
            if not isinstance(tool_data, dict):
                continue

            if "name" in tool_data and _offered(tool_data):
                tool_call = ToolCall(
                    name=tool_data.get("name", ""),
                    arguments=tool_data.get("arguments", tool_data.get("parameters", {})),
                    call_id=tool_data.get("id")
                )
                tool_calls.append(tool_call)

        except json.JSONDecodeError:
            continue

    return tool_calls


def _parse_bracket_tool_prefix(response: str) -> List[ToolCall]:
    """Parse `tool: [name]: { ... }` format (arguments-only JSON)."""
    tool_calls: List[ToolCall] = []
    if not response:
        return tool_calls

    def _find_matching_brace(text: str, start: int) -> int:
        """Return index of the matching '}' for a '{' at `start`, or -1."""
        depth = 0
        in_string = False
        quote = ""
        escaped = False

        for i in range(start, len(text)):
            ch = text[i]

            if in_string:
                if escaped:
                    escaped = False
                    continue
                if ch == "\\":
                    escaped = True
                    continue
                if ch == quote:
                    in_string = False
                    quote = ""
                continue

            if ch in ("'", '"'):
                in_string = True
                quote = ch
                continue

            if ch == "{":
                depth += 1
                continue
            if ch == "}":
                depth -= 1
                if depth == 0:
                    return i

        return -1

    # Common in some OSS model tool conventions.
    # Example (single-line):
    #   tool: [list_files]: {"directory_path":"rtype","recursive":true}
    # Example (multi-line):
    #   tool: [list_files]: {
    #     "directory_path": "rtype",
    #     "recursive": true
    #   }
    header_re = re.compile(r"(?im)^\s*tool\s*:\s*\[([a-zA-Z0-9_\-]+)\]\s*:\s*")
    for match in header_re.finditer(response):
        name = str(match.group(1) or "").strip()
        if not name:
            continue

        # Find the first opening brace after the header (allow whitespace/newlines).
        brace_start = response.find("{", match.end())
        if brace_start == -1:
            continue

        # Only allow whitespace between header end and '{' (avoid grabbing unrelated JSON).
        between = response[match.end() : brace_start]
        if between and any(not c.isspace() for c in between):
            continue

        brace_end = _find_matching_brace(response, brace_start)
        if brace_end == -1:
            continue

        raw_args = response[brace_start : brace_end + 1]
        args = _loads_dict_like(raw_args)
        if not isinstance(args, dict):
            continue

        tool_calls.append(ToolCall(name=name, arguments=args))

    return tool_calls


def _parse_harmony_tool_prefix(response: str) -> List[ToolCall]:
    """Parse Harmony/ChatML-style tool calls embedded in content.

    Example:
        <|channel|>commentary to=list_files <|constrain|>json<|message|>{"directory_path":"./x","recursive":true}
    """
    tool_calls: List[ToolCall] = []
    if not response:
        return tool_calls

    if "<|channel|>" not in response or "<|message|>" not in response or "to=" not in response:
        return tool_calls

    def _find_matching_brace(text: str, start: int) -> int:
        """Return index of the matching '}' for a '{' at `start`, or -1."""
        depth = 0
        in_string = False
        quote = ""
        escaped = False

        for i in range(start, len(text)):
            ch = text[i]

            if in_string:
                if escaped:
                    escaped = False
                    continue
                if ch == "\\":
                    escaped = True
                    continue
                if ch == quote:
                    in_string = False
                    quote = ""
                continue

            if ch in ("'", '"'):
                in_string = True
                quote = ch
                continue

            if ch == "{":
                depth += 1
                continue
            if ch == "}":
                depth -= 1
                if depth == 0:
                    return i

        return -1

    # Match "<|channel|>... to=TOOL_NAME" and then find the following <|message|>{...}.
    header_re = re.compile(
        r"(?i)<\|channel\|>\s*[a-zA-Z0-9_\-]+\s+to=([a-zA-Z0-9_\-\.]+)\b"
    )
    for match in header_re.finditer(response):
        raw_name = str(match.group(1) or "").strip()
        if not raw_name:
            continue

        # Normalize common prefixes used by some tool-call transcripts.
        name = raw_name
        if name.startswith("functions."):
            name = name.split(".", 1)[1].strip()
        if not name:
            continue

        # Find the next "<|message|>" after the header.
        msg_tag = "<|message|>"
        msg_start = response.find(msg_tag, match.end())
        if msg_start == -1:
            continue

        brace_start = response.find("{", msg_start + len(msg_tag))
        if brace_start == -1:
            continue

        # Only allow whitespace between the message tag and '{'.
        between = response[msg_start + len(msg_tag) : brace_start]
        if between and any(not c.isspace() for c in between):
            continue

        brace_end = _find_matching_brace(response, brace_start)
        if brace_end == -1:
            # Some models occasionally omit the final closing brace(s) when emitting a
            # Harmony tool transcript. Try a best-effort recovery by balancing braces
            # to the end of the message and parsing the result.
            raw_args = response[brace_start:].strip()

            def _balance_braces(text: str) -> str:
                depth = 0
                in_string = False
                quote = ""
                escaped = False
                for ch in text:
                    if in_string:
                        if escaped:
                            escaped = False
                            continue
                        if ch == "\\":
                            escaped = True
                            continue
                        if ch == quote:
                            in_string = False
                            quote = ""
                        continue
                    if ch in ("'", '"'):
                        in_string = True
                        quote = ch
                        continue
                    if ch == "{":
                        depth += 1
                        continue
                    if ch == "}":
                        depth -= 1
                        continue
                if depth > 0:
                    return text + ("}" * depth)
                return text

            raw_args = _balance_braces(raw_args)
        else:
            raw_args = response[brace_start : brace_end + 1]
        payload = _loads_dict_like(raw_args)
        if not isinstance(payload, dict):
            continue

        # Some models (notably OpenAI's gpt-oss via LM Studio) emit a wrapper payload:
        #   {"name":"tool_name","arguments":{...},"call_id": "..."}
        # In that case, unwrap `arguments` so runtime tool execution receives only
        # the tool kwargs (and not unexpected keys like "name").
        call_id = None
        args: Any = payload
        if "arguments" in payload:
            inner_args = payload.get("arguments")
            if isinstance(inner_args, dict):
                args = inner_args
            elif isinstance(inner_args, str):
                parsed = _loads_dict_like(inner_args)
                if isinstance(parsed, dict):
                    args = parsed

        call_id_value = payload.get("call_id") or payload.get("id")
        if isinstance(call_id_value, str) and call_id_value.strip():
            call_id = call_id_value.strip()

        if not isinstance(args, dict):
            continue

        tool_calls.append(ToolCall(name=name, arguments=args, call_id=call_id))

    return tool_calls


def _parse_any_format(
    response: str, *, tool_names: Optional[Iterable[str]] = None, keep_call_shapes: bool = False
) -> List[ToolCall]:
    """Try all parsing formats with comprehensive fallbacks.

    `tool_names`: see `_parse_raw_json` (JSON objects naming no offered tool are not calls)."""
    # SANITIZE FIRST: Fix malformed tags before trying any parser
    response = _sanitize_tool_call_tags(response)

    tool_calls = []

    # Try each parser and accumulate results
    parsers = [
        _parse_special_token,
        _parse_function_call,
        _parse_xml_wrapped,
        _parse_tool_code,
        _parse_harmony_tool_prefix,
        _parse_bracket_tool_prefix,
        functools.partial(_parse_raw_json, tool_names=tool_names, keep_call_shapes=keep_call_shapes),
    ]

    for parser in parsers:
        try:
            found_calls = parser(response)
            tool_calls.extend(found_calls)
        except Exception as e:
            logger.debug(f"Parser {getattr(parser, '__name__', None) or getattr(parser, 'func', parser).__name__} failed: {e}")

    # Additional fallback: Look for Python code blocks with common tool names
    if not tool_calls:
        tool_calls.extend(_parse_python_code_blocks(response))

    # Remove duplicates (same name and arguments)
    unique_calls = []
    seen = set()
    for call in tool_calls:
        try:
            args_key = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)
        except Exception:
            args_key = str(call.arguments)
        call_key = (call.name, args_key)
        if call_key not in seen:
            seen.add(call_key)
            unique_calls.append(call)

    return unique_calls


def _parse_python_code_blocks(response: str) -> List[ToolCall]:
    """Parse Python code blocks that might contain tool calls."""
    tool_calls = []

    # Look for common tool function calls in code blocks
    common_tools = ["list_files", "read_file", "search_files", "write_file"]

    for tool_name in common_tools:
        # Pattern for tool calls in code blocks
        pattern = rf'```(?:python|json)?\s*\n.*?{tool_name}\(([^)]*)\).*?\n```'
        for match in re.finditer(pattern, response, re.DOTALL):
            args_str = match.group(1).strip()
            arguments = {}

            # Parse simple keyword arguments if any
            if args_str:
                arg_pattern = r'(\w+)\s*=\s*([^,)]+)'
                for arg_match in re.finditer(arg_pattern, args_str):
                    key = arg_match.group(1)
                    value = arg_match.group(2).strip()

                    # Parse value
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    elif value.startswith("'") and value.endswith("'"):
                        value = value[1:-1]
                    elif value.lower() == 'true':
                        value = True
                    elif value.lower() == 'false':
                        value = False
                    elif value.isdigit():
                        value = int(value)

                    arguments[key] = value

            tool_calls.append(ToolCall(name=tool_name, arguments=arguments))

    return tool_calls


# Formatting functions

def _format_parameters_compact(parameters: Dict[str, Any]) -> str:
    """Render a compact, human/LLM-friendly parameter summary.

    We intentionally avoid dumping full JSON schema here to keep the tool prompt small.
    """
    if not isinstance(parameters, dict) or not parameters:
        return "(none)"

    def _fmt_default(value: Any) -> str:
        try:
            return json.dumps(value, ensure_ascii=False)
        except Exception:
            return str(value)

    parts: List[str] = []
    for name in sorted([k for k in parameters.keys() if isinstance(k, str)]):
        meta = parameters.get(name)
        ptype = "any"
        required = True
        default_repr: Optional[str] = None

        if isinstance(meta, dict):
            if isinstance(meta.get("type"), str) and meta.get("type"):
                ptype = str(meta.get("type"))
            required = "default" not in meta
            if not required:
                default_value = meta.get("default")
                # Avoid printing `default null` / `default None` in prompts; treat that as optional.
                if default_value is not None:
                    default_repr = _fmt_default(default_value)
        else:
            required = True

        if required:
            part = f"{name}: {ptype} (required)"
        elif default_repr is not None:
            part = f"{name}: {ptype} (default {default_repr})"
        else:
            part = f"{name}: {ptype} (optional)"

        # The parameter's meaning, first sentence only: the full text rides native JSON
        # Schema payloads; the prompted list stays compact but is no longer a bare name.
        gist = _parameter_gist(meta.get("description") if isinstance(meta, dict) else None)
        if gist:
            part = f"{part} - {gist}"
        parts.append(part)

    return "; ".join(parts) if parts else "(none)"


_PARAMETER_GIST_MAX_CHARS = 160


def _parameter_gist(description: Any) -> str:
    """The first sentence of a parameter description, one line, at most 160 characters."""
    text = " ".join(str(description or "").split())
    if not text:
        return ""
    # Cut at the first sentence end that is followed by a space, unless the "sentence" ends in
    # an abbreviation ("e.g.", "i.e.", "etc.", "vs.", "cf.", "approx.", "No.") or a single
    # letter ("v1.2 a. b."), which is not a sentence end.
    _abbrev = ("e.g", "i.e", "etc", "vs", "cf", "approx", "no", "max", "min", "incl", "resp")
    for idx, ch in enumerate(text):
        if ch in ".!?" and idx + 1 < len(text) and text[idx + 1] == " " and idx >= 12:
            head = text[:idx]
            last = head.rsplit(" ", 1)[-1].lower().lstrip("(")
            if ch == "." and (last in _abbrev or len(last) <= 1 or last.replace(".", "").isdigit()):
                continue
            text = text[: idx + 1]
            break
    if len(text) > _PARAMETER_GIST_MAX_CHARS:
        cut = text[:_PARAMETER_GIST_MAX_CHARS].rsplit(" ", 1)[0]
        text = cut.rstrip(",;:") + "..."
    return text


# Prompt footprint control: include `when_to_use` only when it will meaningfully
# improve tool selection, without bloating large tool catalogs.
_WHEN_TO_USE_PRIORITY_TOOLS: set[str] = {
    # Core editing loop / safety-sensitive tools
    "edit_file",
    "write_file",
    "execute_command",
    # Common web triage workflow tools
    "web_search",
    "skim_websearch",
    "skim_url",
    "fetch_url",
}


def _should_render_when_to_use(tool: ToolDefinition, *, total_tools: int) -> bool:
    """Always True. `when_to_use` is authored guidance and is never dropped.

    WHAT THIS USED TO DO, and why it was wrong. Above a 6-tool catalog this
    returned True only for the seven names in `_WHEN_TO_USE_PRIORITY_TOOLS`, so
    every other tool's `when_to_use` was discarded — silently, with no warning,
    no metadata flag and nothing in the payload. Measured on the standard
    catalog: 5 of 10 tools lost it, 950 characters of deliberately-authored
    model-visible guidance gone.

    ADR 0001 forbids exactly this: "Avoid silent lossy truncation on user-visible,
    MODEL-VISIBLE, or correctness-critical content", and "truncation or preview
    behavior must be explicit in names, metadata, warnings, or docs". It was none
    of those — the only trace was the comment "Prompt footprint control".

    The compounding is what makes it worth removing rather than merely warning
    about: the dropped strings are the RECOVERY INSTRUCTIONS FOR THE OTHER
    TRUNCATIONS. `read_file`'s guidance explains how to follow a `#TRUNCATION`
    notice's `start_char` continuation; `search_files`' is the only place its
    `head_limit` is documented at all. The system was truncating its own
    instructions for handling truncation, and the tools that lost theirs were the
    entire file-reading loop.

    Footprint is a real concern and it has a real answer: `when_to_use` is capped
    at 240 chars per tool at authoring time and RAISES if exceeded
    (`core._validate_tool_metadata`). The budget is enforced where it can be
    fixed — by the author — not by discarding it at render time from someone who
    cannot.
    """
    return bool(getattr(tool, "when_to_use", None))


def _append_tool_examples(
    prompt: str,
    tools: List[ToolDefinition],
    *,
    tool_format: ToolFormat,
    model_name: Optional[str] = None,
    max_examples_total: int = 8,
) -> str:
    """Append a small, globally-capped examples section.

    Notes:
    - Examples are useful, but they are extremely token-expensive when included per-tool.
    - We cap examples globally and prioritize the "core editing loop" tools first.
    """
    if max_examples_total <= 0:
        return prompt

    tools_with_examples = [t for t in tools if getattr(t, "examples", None)]
    if not tools_with_examples:
        return prompt

    by_name = {t.name: t for t in tools_with_examples if isinstance(t.name, str) and t.name}
    preferred_order = [
        "list_files",
        "search_files",
        "read_file",
        "edit_file",
        "write_file",
        "execute_command",
        "skim_websearch",
        "skim_url",
        "fetch_url",
        "web_search",
    ]

    ordered_names = []
    seen: set[str] = set()
    for name in preferred_order:
        if name in by_name and name not in seen:
            ordered_names.append(name)
            seen.add(name)
    for name in sorted(by_name.keys()):
        if name not in seen:
            ordered_names.append(name)

    out = prompt + "**EXAMPLES:**\n\n"
    added = 0
    for name in ordered_names:
        tool = by_name.get(name)
        if tool is None:
            continue
        examples = getattr(tool, "examples", None)
        if not isinstance(examples, list) or not examples:
            continue
        example = examples[0] if isinstance(examples[0], dict) else {}
        desc = str(example.get("description") or "Example").strip()
        args = example.get("arguments")
        args_dict = dict(args) if isinstance(args, dict) else {}

        out += f"- {tool.name}: {desc}\n"
        out += _format_tool_call_example(tool.name, args_dict, tool_format, model_name=model_name) + "\n\n"
        added += 1
        if added >= max_examples_total:
            break

    return out


def _format_qwen_style(
    tools: List[ToolDefinition],
    *,
    model_name: Optional[str] = None,
    include_tool_list: bool = True,
    include_examples: bool = True,
) -> str:
    """Format tools for special-token tool-call models.

    Defaults to Qwen-style:
      <|tool_call|>{"name": "...", "arguments": {...}}</|tool_call|>

    Adapts to Gemma4 when the architecture declares `tool_prefix: "<|tool_call>"`:
      <|tool_call>call:tool_name{...}<tool_call|>
    """
    if not tools:
        return ""

    prompt = "You are a helpful AI assistant with access to the following tools:\n\n"

    tool_call_start = "<|tool_call|>"
    tool_call_end = "</|tool_call|>"
    example_payload = '{"name": "tool_name", "arguments": {"param1": "value1", "param2": "value2"}}'
    multi_call_instruction = "To call multiple tools, repeat the block once per call."

    if model_name:
        try:
            architecture = detect_architecture(model_name)
            arch_format = get_architecture_format(architecture)
        except Exception:
            arch_format = {}

        tool_prefix = str(arch_format.get("tool_prefix") or "").strip()
        if tool_prefix == "<|tool_call>":
            tool_call_start = "<|tool_call>"
            tool_call_end = "<tool_call|>"
            example_payload = 'call:tool_name{"param1":"value1","param2":"value2"}'
        elif tool_prefix == "<|tool_call_start|>":
            tool_call_start = "<|tool_call_start|>"
            tool_call_end = "<|tool_call_end|>"
            example_payload = '[tool_name(param1="value1", param2="value2")]'
            multi_call_instruction = "To call multiple tools, include multiple calls in the list."

    if include_tool_list:
        total_tools = len(tools)
        for tool in tools:
            prompt += f"**{tool.name}**: {tool.description}\n"
            if tool.parameters:
                prompt += f"  • **Args**: {_format_parameters_compact(tool.parameters)}\n"
            if _should_render_when_to_use(tool, total_tools=total_tools):
                prompt += f"  • **When**: {tool.when_to_use}\n"
            prompt += "\n"

    prompt += (
        "To use a tool, respond with one or more tool-call blocks (no other text):\n"
        f"{tool_call_start}\n"
        f"{example_payload}\n"
        f"{tool_call_end}\n\n"
        f"{multi_call_instruction}\n"
        + _critical_rules()
    )


    if include_examples:
        prompt = _append_tool_examples(prompt, tools, tool_format=ToolFormat.SPECIAL_TOKEN, model_name=model_name)

    return prompt


def _format_llama_style(tools: List[ToolDefinition], *, include_tool_list: bool = True, include_examples: bool = True) -> str:
    """Format tools for LLaMA models using <function_call> format with enhanced metadata."""
    if not tools:
        return ""

    prompt = "You have access to the following functions. Use them when needed:\n\n"

    if include_tool_list:
        total_tools = len(tools)
        for tool in tools:
            prompt += f"**{tool.name}**: {tool.description}\n"
            if tool.parameters:
                prompt += f"  • **Args**: {_format_parameters_compact(tool.parameters)}\n"
            if _should_render_when_to_use(tool, total_tools=total_tools):
                prompt += f"  • **When**: {tool.when_to_use}\n"
            prompt += "\n"

    prompt += """To call a function, output one or more <function_call> blocks (no other text):
<function_call>
{"name": "function_name", "arguments": {"param1": "value1", "param2": "value2"}}
</function_call>

To call multiple functions, repeat the block once per call.
""" + _critical_rules()

    if include_examples:
        prompt = _append_tool_examples(prompt, tools, tool_format=ToolFormat.FUNCTION_CALL)

    return prompt


def _format_xml_style(tools: List[ToolDefinition], *, include_tool_list: bool = True, include_examples: bool = True) -> str:
    """Format tools for XML-based models."""
    if not tools:
        return ""

    prompt = "You have access to these tools:\n\n"

    if include_tool_list:
        total_tools = len(tools)
        for tool in tools:
            prompt += f'<tool name="{tool.name}">\n'
            prompt += f"  <description>{tool.description}</description>\n"
            if tool.parameters:
                prompt += f"  <args>{_format_parameters_compact(tool.parameters)}</args>\n"
            if _should_render_when_to_use(tool, total_tools=total_tools):
                prompt += f"  <when_to_use>{tool.when_to_use}</when_to_use>\n"
            prompt += "</tool>\n\n"

    prompt += """To use a tool, output one or more <tool_call> blocks (no other text):
<tool_call>
{"name": "tool_name", "arguments": {"param1": "value1"}}
</tool_call>

To call multiple tools, repeat the block once per call.
""" + _critical_rules()

    if include_examples:
        prompt = _append_tool_examples(prompt, tools, tool_format=ToolFormat.XML_WRAPPED)

    return prompt


def _format_qwen3_coder_style(
    tools: List[ToolDefinition],
    *,
    model_name: Optional[str] = None,
    include_tool_list: bool = True,
    include_examples: bool = True,
) -> str:
    """Format tools using the qwen3_coder convention the model was trained on.

    Payload is `<function=name>` with one `<parameter=key>` block per argument, all
    inside `<tool_call>`. Values are RAW TEXT on their own lines — not JSON — so
    multi-line arguments (file contents, patches) need no escaping. `_parse_xml_wrapped`
    case 2 already reads exactly this, so the prompt and the parser now agree.
    """
    if not tools:
        return ""

    prompt = "You have access to these tools:\n\n"

    if include_tool_list:
        total_tools = len(tools)
        for tool in tools:
            prompt += f'<tool name="{tool.name}">\n'
            prompt += f"  <description>{tool.description}</description>\n"
            if tool.parameters:
                prompt += f"  <args>{_format_parameters_compact(tool.parameters)}</args>\n"
            if _should_render_when_to_use(tool, total_tools=total_tools):
                prompt += f"  <when_to_use>{tool.when_to_use}</when_to_use>\n"
            prompt += "</tool>\n\n"

    prompt += """To use a tool, output one or more <tool_call> blocks (no other text):
<tool_call>
<function=tool_name>
<parameter=param1>
value1
</parameter>
</function>
</tool_call>

To call multiple tools, repeat the block once per call.
""" + _critical_rules(tool_format=ToolFormat.XMLISH_PARAMETER)

    if include_examples:
        prompt = _append_tool_examples(
            prompt, tools, tool_format=ToolFormat.XMLISH_PARAMETER, model_name=model_name
        )

    return prompt


def _format_json_style(tools: List[ToolDefinition], *, include_tool_list: bool = True, include_examples: bool = True) -> str:
    """Format tools for models that prefer raw JSON tool calls in content."""
    if not tools:
        return ""

    prompt = "You have access to the following tools:\n\n"

    if include_tool_list:
        total_tools = len(tools)
        for tool in tools:
            prompt += f"- {tool.name}: {tool.description}\n"
            if tool.parameters:
                prompt += f"  args: {_format_parameters_compact(tool.parameters)}\n"
            if _should_render_when_to_use(tool, total_tools=total_tools):
                prompt += f"  when: {tool.when_to_use}\n"

    prompt += """To use a tool, respond with one or more JSON objects (no extra text):
{"name": "tool_name", "arguments": {"param1": "value1", "param2": "value2"}}

To call multiple tools, output multiple JSON objects (one per line/block).
""" + _critical_rules()

    if include_examples:
        prompt = _append_tool_examples(prompt, tools, tool_format=ToolFormat.RAW_JSON)

    return prompt


def _format_gemma_style(tools: List[ToolDefinition], *, include_tool_list: bool = True, include_examples: bool = True) -> str:
    """Format tools for Gemma models using code blocks."""
    if not tools:
        return ""

    prompt = "You can use these tools by writing tool_code blocks:\n\n"

    if include_tool_list:
        total_tools = len(tools)
        for tool in tools:
            prompt += f"**{tool.name}**: {tool.description}\n"
            if tool.parameters:
                prompt += f"Args: {_format_parameters_compact(tool.parameters)}\n"
            if _should_render_when_to_use(tool, total_tools=total_tools):
                prompt += f"When: {tool.when_to_use}\n"
            prompt += "\n"

    prompt += """To call a tool, output one or more tool_code blocks (no other text):
```tool_code
{"name": "tool_name", "arguments": {"param1": "value1", "param2": "value2"}}
```

To call multiple tools, repeat the block once per call."""

    if include_examples:
        prompt = _append_tool_examples(prompt, tools, tool_format=ToolFormat.TOOL_CODE)

    return prompt


def _format_generic_style(tools: List[ToolDefinition], *, include_tool_list: bool = True, include_examples: bool = True) -> str:
    """Generic tool formatting for unknown architectures with enhanced metadata."""
    if not tools:
        return ""

    prompt = "You have access to the following tools:\n\n"

    if include_tool_list:
        total_tools = len(tools)
        for tool in tools:
            prompt += f"- {tool.name}: {tool.description}\n"
            if tool.parameters:
                prompt += f"  args: {_format_parameters_compact(tool.parameters)}\n"
            if _should_render_when_to_use(tool, total_tools=total_tools):
                prompt += f"  when: {tool.when_to_use}\n"

    prompt += _critical_rules()

    if include_examples:
        prompt = _append_tool_examples(prompt, tools, tool_format=ToolFormat.RAW_JSON)

    return prompt


def clean_tool_syntax(content: str, tool_calls: List[ToolCall] = None) -> str:
    """
    Remove all tool call syntax from content using sophisticated pattern matching.

    This function uses the same patterns as the parser to ensure consistency.

    Args:
        content: Text content that may contain tool call syntax
        tool_calls: Optional list of tool calls (if None, always clean)

    Returns:
        Content with tool call syntax removed
    """
    if not content:
        return content

    # Only clean if we have tool calls or if tool_calls is None (force clean)
    if tool_calls is not None and not tool_calls:
        return content

    import re

    # Strip Harmony/ChatML tool-call segments first (balanced JSON after <|message|>).
    # Regex alone is brittle here because tool arguments can contain nested braces.
    if "<|channel|>" in content and "<|message|>" in content and "to=" in content:
        def _find_matching_brace(text: str, start: int) -> int:
            depth = 0
            in_string = False
            quote = ""
            escaped = False
            for i in range(start, len(text)):
                ch = text[i]
                if in_string:
                    if escaped:
                        escaped = False
                        continue
                    if ch == "\\":
                        escaped = True
                        continue
                    if ch == quote:
                        in_string = False
                        quote = ""
                    continue
                if ch in ("'", '"'):
                    in_string = True
                    quote = ch
                    continue
                if ch == "{":
                    depth += 1
                    continue
                if ch == "}":
                    depth -= 1
                    if depth == 0:
                        return i
            return -1

        def _consume_trailing_kv_fragment(text: str, start_idx: int) -> int:
            """Consume malformed trailing JSON key/value fragments after a closed object.

            Some models (notably some OSS models emitting Harmony tool transcripts) occasionally
            close the JSON object early and then continue emitting extra fields outside of it,
            e.g.:
              <|message|>{"name":"write_file","arguments":{...},"call_id":null},"mode":"w"}

            Tool parsing can still succeed (the prefix is valid), but the tail fragment must
            not leak into cleaned assistant content (it otherwise shows up as "Thought" in UIs).
            """
            i = start_idx
            while i < len(text) and text[i].isspace():
                i += 1
            if i >= len(text) or text[i] != ",":
                return start_idx

            # Quick heuristic: only treat as a JSON-ish continuation if we see `,"key":...`.
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            if j >= len(text) or text[j] not in ("'", '"'):
                return start_idx

            in_string = False
            quote = ""
            escaped = False
            brace_depth = 0
            saw_colon = False
            pos = i
            while pos < len(text):
                # Do not swallow the next Harmony segment (if any).
                if not in_string and text.startswith("<|channel|>", pos):
                    return pos

                ch = text[pos]
                if in_string:
                    if escaped:
                        escaped = False
                        pos += 1
                        continue
                    if ch == "\\":
                        escaped = True
                        pos += 1
                        continue
                    if ch == quote:
                        in_string = False
                        quote = ""
                        pos += 1
                        continue
                    pos += 1
                    continue

                if ch in ("'", '"'):
                    in_string = True
                    quote = ch
                    pos += 1
                    continue

                if ch == ":":
                    saw_colon = True
                elif ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    if saw_colon and brace_depth == 0:
                        return pos + 1
                    if brace_depth > 0:
                        brace_depth -= 1
                pos += 1

            return len(text) if saw_colon else start_idx

        msg_tag = "<|message|>"
        out_parts = []
        i = 0
        while i < len(content):
            start = content.find("<|channel|>", i)
            if start == -1:
                out_parts.append(content[i:])
                break
            out_parts.append(content[i:start])

            msg_start = content.find(msg_tag, start)
            if msg_start == -1:
                out_parts.append(content[start:])
                break
            # Only treat as a tool call when there's a `to=` directive before the message tag.
            if "to=" not in content[start:msg_start]:
                out_parts.append(content[start:msg_start])
                i = msg_start
                continue

            brace_start = content.find("{", msg_start + len(msg_tag))
            if brace_start == -1:
                out_parts.append(content[start:msg_start])
                i = msg_start
                continue
            between = content[msg_start + len(msg_tag) : brace_start]
            if between and any(not c.isspace() for c in between):
                out_parts.append(content[start:brace_start])
                i = brace_start
                continue

            brace_end = _find_matching_brace(content, brace_start)
            if brace_end == -1:
                # Best-effort: drop the remainder of this segment up to the next Harmony marker
                # (or to end-of-content). Leaving partial tool payloads in `content` is more
                # harmful (it breaks agent scratchpads and UI "Thought" rendering).
                next_start = content.find("<|channel|>", brace_start + 1)
                if next_start == -1:
                    break
                i = next_start
                continue

            i = _consume_trailing_kv_fragment(content, brace_end + 1)

        content = "".join(out_parts)

    # Use the same sophisticated patterns as the _parse_special_token function
    patterns = [
        # Liquid LFM2.5: <|tool_call_start|>[tool(arg="value")]<|tool_call_end|>
        r'<\|tool_call_start\|>\s*.*?\s*<\|tool_call_end\|>',

        # Strategy 1: Properly closed special-token tool blocks
        # - Qwen:   <|tool_call|> ... </|tool_call|>
        # - Gemma4: <|tool_call> ... <tool_call|>
        r'<\|tool_call\|?>\s*.*?\s*(?:</\|tool_call\|>|<tool_call\|>)',

        # Strategy 2: Opening tag with JSON, flexible ending
        r'<\|tool_call\|?>\s*\{(?:[^{}]|(?:\{[^{}]*\}))*\}\s*(?:</\|tool_call\|>|<tool_call\|>|$|\n|<)',

        # Strategy 3: Ultra-robust - just start tag + JSON
        r'<\|tool_call\|?>\s*\{[^<]*?\}',

        # Other formats
        r'<function_call>.*?</function_call>',
        r'<tool_call\b[^>]*>\s*<function\s*=\s*[a-zA-Z_][a-zA-Z0-9_-]*\s*>.*?</function\s*>\s*(?:</tool_call\s*>)?',
        r'<tool_call\b[^>]*>\s*<[a-zA-Z_][a-zA-Z0-9_-]*\s*>.*?</function\s*>\s*(?:</tool_call\s*>)?',
        r'<tool_call\b[^>]*>\s*<([a-zA-Z_][a-zA-Z0-9_-]*)\s*>.*?</\1\s*>\s*(?:</tool_call\s*>)?',
        r'<tool_call>.*?</tool_call>',
        # An UNCLOSED trailing <tool_call> block: the parser accepts a missing final
        # </tool_call> (`_iter_xml_tool_call_bodies`), so its payload must not stay
        # behind as content (live: Hy-Memory GGUF ends `<tool_call>\n{json}` + EOS).
        # Only a body that STARTS like a call (JSON object, <function=, or
        # `name<tool_sep>` / `name<arg_key>`): prose that merely mentions
        # "<tool_call>" after a real call must survive.
        r'<tool_call>\s*(?:\{|<function\s*=|[A-Za-z_][\w.\-]*\s*(?:<tool_sep\s*>|<arg_key\s*>))(?:(?!</tool_call>).)*\Z',
        # HY V3 outer wrapper left empty once its <tool_call> blocks are removed.
        r'<tool_calls\s*>\s*</tool_calls\s*>',
        r'```tool_code.*?```',
        r'```tool_call.*?```'
        ,
        # CLI-like prefix format: tool: [name]: {...}
        r'(?im)^\s*tool\s*:\s*\[[^\]]+\]\s*:\s*\{.*\}\s*$',
        # Harmony/ChatML tool-call transcript format:
        #   <|channel|>commentary to=tool <|constrain|>json<|message|>{...}
        r'(?is)<\|channel\|>\s*[a-zA-Z0-9_\-]+\s+to=[a-zA-Z0-9_\-\.]+\b.*?<\|message\|>\s*\{.*?\}',
        # Orphan tags (some models emit a closing tag on its own line)
        r'(?im)^\s*<\|tool_call\|>\s*$',
        r'(?im)^\s*<\|tool_call>\s*$',
        r'(?im)^\s*<\|tool_call_start\|>\s*$',
        r'(?im)^\s*<\|tool_call_end\|>\s*$',
        r'(?im)^\s*</\|tool_call\|>\s*$',
        r'(?im)^\s*<tool_call\|>\s*$',
        r'(?im)^\s*<tool_call>\s*$',
        r'(?im)^\s*</tool_call>\s*$',
        r'(?im)^\s*</?tool_calls>\s*$',
        r'(?im)^\s*<\|channel\|>\s*$',
        r'(?im)^\s*<\|message\|>\s*$',
    ]

    # Apply all patterns
    for pattern in patterns:
        content = re.sub(pattern, '', content, flags=re.DOTALL | re.IGNORECASE)

    # Clean up extra whitespace and return
    return content.strip()


def render_transcript_tool_calls(
    tool_calls: Any,
    *,
    model_name: Optional[str] = None,
) -> List[str]:
    """Render PRIOR assistant tool calls for re-injection into a prompted transcript.

    This is the write-side twin of `parse_tool_calls`, for providers that hand-roll
    chat rendering instead of delegating to a server/tokenizer chat template (MLX
    today). Such a renderer receives OpenAI-shaped transcripts (assistant messages
    carrying `tool_calls`, `role="tool"` results) and must re-render the calls in
    the SAME convention the tool prompt teaches — dropping them renders an EMPTY
    assistant turn, so the model sees a transcript where it "did nothing" and a
    tool result that appeared from nowhere (live defect, MLX + Qwen3.6, 2026-08-08).

    Accepts both entry shapes that reach providers:
    - OpenAI wire: `{"type": "function", "id": ..., "function": {"name": ...,
      "arguments": "<json string>"}}` (abstractagent/abstractruntime payloads);
    - parsed/ledger: `{"name": ..., "arguments": {...}, "call_id": ...}`.

    Returns one rendered block per call (callers join with a newline, matching
    the trained layout). Entries without a usable name are skipped — there is
    nothing honest to render for them.
    """
    blocks: List[str] = []
    if not isinstance(tool_calls, (list, tuple)):
        return blocks
    for entry in tool_calls:
        name = ""
        arguments: Any = None
        if isinstance(entry, dict):
            fn = entry.get("function") if isinstance(entry.get("function"), dict) else None
            source = fn if fn is not None else entry
            name = str(source.get("name") or "").strip()
            arguments = source.get("arguments")
        else:
            # Tolerate ToolCall-like objects (name/arguments attributes).
            name = str(getattr(entry, "name", "") or "").strip()
            arguments = getattr(entry, "arguments", None)
        if not name:
            continue
        # The OpenAI wire carries `arguments` as a JSON STRING; the renderers
        # below want the object. A non-JSON string stays as-is (it renders as a
        # string value in the JSON convention — never guess structure).
        if isinstance(arguments, str) and arguments.strip():
            try:
                parsed = json.loads(arguments)
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                arguments = parsed
        if arguments is None:
            arguments = {}
        blocks.append(_render_transcript_tool_call(name, arguments, model_name=model_name))
    return blocks


def _render_transcript_tool_call(name: str, arguments: Any, *, model_name: Optional[str]) -> str:
    """One tool call -> the block a compliant model would have emitted for it."""
    if not isinstance(arguments, dict):
        # Non-dict arguments cannot ride the dict-shaped example renderers; fall
        # back to the canonical JSON convention with the value kept verbatim.
        payload = json.dumps({"name": name, "arguments": arguments}, separators=(",", ":"), ensure_ascii=False)
        return f"<tool_call>\n{payload}\n</tool_call>"
    if _get_tool_calling_format(model_name) == "qwen3_coder":
        return _format_tool_call_example(name, arguments, ToolFormat.XMLISH_PARAMETER)
    return _format_tool_call_example(name, arguments, _get_tool_format(model_name), model_name=model_name)


def _format_tool_call_example(
    tool_name: str,
    arguments: Dict[str, Any],
    tool_format: ToolFormat,
    *,
    model_name: Optional[str] = None,
) -> str:
    """
    Format a tool call example using the correct format for the architecture.

    Args:
        tool_name: Name of the tool
        arguments: Tool arguments
        tool_format: The tool format for the architecture

    Returns:
        Formatted tool call example string
    """
    tool_call_json = json.dumps({"name": tool_name, "arguments": arguments}, separators=(",", ":"), ensure_ascii=False)

    if tool_format == ToolFormat.XMLISH_PARAMETER:
        # qwen3_coder: raw-text values, one <parameter=...> block each. Booleans and
        # numbers render bare (true/1), matching the model's training distribution.
        parts = [f"<function={tool_name}>"]
        for key, value in (arguments or {}).items():
            if isinstance(value, bool):
                rendered = "true" if value else "false"
            elif isinstance(value, (int, float)):
                rendered = str(value)
            elif isinstance(value, str):
                rendered = value
            else:
                rendered = json.dumps(value, ensure_ascii=False)
            parts.append(f"<parameter={key}>\n{rendered}\n</parameter>")
        parts.append("</function>")
        body = "\n".join(parts)
        return f"<tool_call>\n{body}\n</tool_call>"

    if tool_format == ToolFormat.SPECIAL_TOKEN:
        # Qwen-style: <|tool_call|> ... </|tool_call|>
        # Gemma4-style: <|tool_call>call:tool_name{...}<tool_call|>
        tool_prefix = ""
        if model_name:
            try:
                architecture = detect_architecture(model_name)
                arch_format = get_architecture_format(architecture)
                tool_prefix = str(arch_format.get("tool_prefix") or "").strip()
            except Exception:
                tool_prefix = ""

        if tool_prefix == "<|tool_call>":
            args_json = json.dumps(arguments, separators=(",", ":"), ensure_ascii=False)
            return f"<|tool_call>\ncall:{tool_name}{args_json}\n<tool_call|>"
        if tool_prefix == "<|tool_call_start|>":
            return f"<|tool_call_start|>\n[{_format_pythonic_call(tool_name, arguments)}]\n<|tool_call_end|>"

        return f"<|tool_call|>\n{tool_call_json}\n</|tool_call|>"
    elif tool_format == ToolFormat.FUNCTION_CALL:
        # LLaMA3 format
        return f"<function_call>\n{tool_call_json}\n</function_call>"
    elif tool_format == ToolFormat.XML_WRAPPED:
        # XML format
        return f"<tool_call>\n{tool_call_json}\n</tool_call>"
    elif tool_format == ToolFormat.TOOL_CODE:
        # Gemma format
        return f"```tool_code\n{tool_call_json}\n```"
    else:
        # Generic format - just the JSON
        return tool_call_json


def _critical_rules(*, tool_format: Optional[ToolFormat] = None):
    """
    Returns the critical rules for tool usage as a string.

    This function is intended to provide a single source of truth for the
    critical tool usage rules, which can be referenced elsewhere in the codebase
    or for documentation purposes.

    Returns:
        str: The critical rules for tool usage.
    """
    # Rules 4-5 describe the JSON-in-<tool_call> payload. The qwen3_coder convention
    # has no JSON at all (values are raw text inside <parameter=...> blocks), so
    # stating them there would instruct the model to produce the wrong shape.
    if tool_format == ToolFormat.XMLISH_PARAMETER:
        return (
            "CRITICAL RULES FOR TOOL USAGE:\n"
            "1. If you can answer directly, do not call a tool.\n"
            "2. If you need info or an action, call the smallest relevant tool.\n"
            "3. Do not call tools to show off; if asked, describe capabilities.\n"
            "4. The tool name goes in the <function=...> tag, one <parameter=...> block per argument.\n"
            "5. Parameter values are raw text on their own lines - do not JSON-encode or quote them.\n"
            "6. Never fabricate tool results; outputs are returned separately.\n"
            "7. Do not write your own `tool:` result lines.\n"
            "8. You MAY batch multiple tool calls by repeating the tool-call block once per call (prefer independent calls).\n"
        )

    return (
        "CRITICAL RULES FOR TOOL USAGE:\n"
        "1. If you can answer directly, do not call a tool.\n"
        "2. If you need info or an action, call the smallest relevant tool.\n"
        "3. Do not call tools to show off; if asked, describe capabilities.\n"
        "4. The \"name\" field must be top-level (not inside \"arguments\").\n"
        "5. Use the exact tool-call JSON structure.\n"
        "6. Never fabricate tool results; outputs are returned separately.\n"
        "7. Do not write your own `tool:` result lines.\n"
        "8. You MAY batch multiple tool calls by repeating the tool-call block once per call (prefer independent calls).\n"
    )
