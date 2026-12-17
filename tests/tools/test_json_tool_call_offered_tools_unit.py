"""One rule for a tool call written as a JSON object, streamed or not (LFM3 fix round, 2026-12-01).

A JSON object (envelope-less, or in a ```json block) is a tool call only when it names a
tool OFFERED on this request; anything else is the model's answer. The rule is the same
for every family (no family switch) and on both paths:

- non-streamed: `BaseProvider._normalize_tool_calls_passthrough` hands the offered names
  to the parser (`parse_tool_calls(..., tool_names=...)`);
- streamed: `UnifiedStreamProcessor` checks the names of a ```json block (the same
  `parser.offered_tool_name`).

Regression pinned: the first LFM3 change removed the JSON reader from the parser's fallback
for every family that declares an envelope (Qwen, Gemma 4, Phi, LFM3, ~30 families), so a
fenced call to an offered tool became a call streamed and none non-streamed. The defect it
was fixing stays fixed: a JSON answer `{"name": "Maria Lopez", ...}` is not a call and
raises no `unavailable_tool` warning.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pytest

from abstractcore.core.types import GenerateResponse
from abstractcore.providers.base import BaseProvider
from abstractcore.providers.huggingface_provider import HuggingFaceProvider
from abstractcore.providers.streaming import UnifiedStreamProcessor
from abstractcore.tools.handler import create_handler

MODELS = [
    "Qwen/Qwen3-8B",  # special_token
    "google/gemma-4-e4b",  # special_token (Gemma 4)
    "phi-4",  # xml
    "LiquidAI/LFM3-1.7B-MLX-4bit",  # xml (lfm3)
    "mistralai/Mistral-7B-Instruct-v0.3",  # json
    "llama3.2:3b",  # prompted (llama3 header)
]

TOOLS = [{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]

FENCED_CALL = 'I will check.\n```json\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n```'
FENCED_ANSWER = 'Here you go.\n```json\n{"name": "Maria Lopez", "age": 34}\n```'
BARE_ANSWER = '{"name": "Maria Lopez", "age": 34, "skills": ["python", "sql"]}'
BARE_CALL = '{"name": "get_weather", "arguments": {"city": "Paris"}}'


def _provider(model: str) -> HuggingFaceProvider:
    p = object.__new__(HuggingFaceProvider)
    p.model = model
    p.logger = logging.getLogger("test.json_tool_rule")
    p.tool_handler = create_handler(model)
    return p


def _non_streamed(model: str, text: str, tools: Optional[List[Dict[str, Any]]]) -> GenerateResponse:
    return BaseProvider._normalize_tool_calls_passthrough(
        _provider(model), response=GenerateResponse(content=text, model=model), tools=tools, tool_call_tags=None
    )


def _streamed(model: str, text: str, tools: Optional[List[Dict[str, Any]]]):
    proc = UnifiedStreamProcessor(model, execute_tools=False)
    chunks = [GenerateResponse(content=text[i:i + 7], model=model) for i in range(0, len(text), 7)]
    chunks[-1].finish_reason = "stop"
    out = list(proc.process_stream(iter(chunks), tools))
    calls = [tc["name"] if isinstance(tc, dict) else tc.name for r in out for tc in (r.tool_calls or [])]
    content = "".join(r.content or "" for r in out)
    warned = any((r.metadata or {}).get("tool_call_error") for r in out)
    return calls, content, warned


def _names(response: GenerateResponse) -> List[str]:
    return [tc["name"] for tc in (response.tool_calls or [])]


@pytest.mark.parametrize("model", MODELS)
def test_a_fenced_call_to_an_offered_tool_is_one_call_streamed_and_not(model: str) -> None:
    response = _non_streamed(model, FENCED_CALL, TOOLS)
    assert _names(response) == ["get_weather"]
    assert response.tool_calls[0]["arguments"] == {"city": "Paris"}
    # (Non-streamed, the block stays in `content` beside the call, as in 2.41.0: the cleaner
    # removes envelopes, not JSON objects. Streamed, the block is withheld.)
    calls, content, _ = _streamed(model, FENCED_CALL, TOOLS)
    assert calls == ["get_weather"]
    assert content.strip() == "I will check."


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("text", [FENCED_ANSWER, BARE_ANSWER], ids=["fenced", "bare"])
def test_a_json_answer_naming_no_offered_tool_is_text_without_a_warning(model: str, text: str) -> None:
    response = _non_streamed(model, text, TOOLS)
    assert not response.tool_calls
    assert response.content == text
    assert not (response.metadata or {}).get("tool_call_error")
    assert not (response.metadata or {}).get("warnings")
    calls, content, warned = _streamed(model, text, TOOLS)
    assert calls == [] and content == text and not warned


@pytest.mark.parametrize("model", MODELS)
def test_an_envelope_less_call_to_an_offered_tool_is_a_call_non_streamed(model: str) -> None:
    """As in 2.41.0. Streamed, an envelope-less object is not detected at all (unchanged since
    2.41.0: the stream would have to hold back every `{` of an answer while tools are offered)."""
    assert _names(_non_streamed(model, BARE_CALL, TOOLS)) == ["get_weather"]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("text", [FENCED_CALL, BARE_CALL], ids=["fenced", "bare"])
def test_no_call_when_the_request_offered_no_tools(model: str, text: str) -> None:
    response = _non_streamed(model, text, None)
    assert not response.tool_calls and response.content == text
    calls, content, _ = _streamed(model, text, None)
    assert calls == [] and content == text


def test_harmony_stream_yields_no_call_when_no_tools_were_offered() -> None:
    """GPT-OSS raw transcript: a `to=functions.x` message is a call only for an offered tool;
    without tools its text is content (framing tokens removed, as on the rest of the lane)."""
    model = "openai/gpt-oss-20b"
    text = '<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city":"Paris"}<|call|>'
    calls, content, _ = _streamed(model, text, None)
    assert calls == []
    assert content == 'to=functions.get_weather {"city":"Paris"}'
    calls, content, _ = _streamed(model, text, TOOLS)
    assert calls == ["get_weather"] and content == ""


def test_one_fenced_block_is_one_call_for_a_json_format_model() -> None:
    """The JSON reader read the object inside a ```json block twice (once bare, once fenced):
    two calls for one block, non-streamed, on `json`-format models (Mistral)."""
    from abstractcore.tools.parser import parse_tool_calls

    assert [c.name for c in parse_tool_calls(FENCED_CALL, "mistralai/Mistral-7B-Instruct-v0.3")] == ["get_weather"]


@pytest.mark.parametrize("model", ["mistralai/Mistral-7B-Instruct-v0.3", "some-org/unknown-model-7b"])
@pytest.mark.parametrize("text", [
    '{"name": "lookup_weather", "arguments": {"city": "Paris"}}',
    'Calling it.\n```json\n{"name": "lookup_weather", "parameters": {"city": "Paris"}}\n```',
], ids=["bare", "fenced"])
def test_a_call_to_an_unknown_tool_is_still_reported_where_json_is_the_declared_syntax(model, text):
    """Re-check N4: for families whose declared call syntax IS a JSON object (and unknown models),
    an object with the call's shape naming no offered tool is a call to an unavailable tool
    (`tool_call_error`, which AbstractAgent feeds back), not the final answer. An object that is
    not call-shaped stays an answer (`BARE_ANSWER` above)."""
    response = _non_streamed(model, text, TOOLS)
    assert not response.tool_calls
    assert (response.metadata or {}).get("tool_call_error", {}).get("code") == "unavailable_tool"
