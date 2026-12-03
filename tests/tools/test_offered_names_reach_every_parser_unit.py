"""Every caller that parses tool calls hands the parser the request's offered tools (re-check N9, 2026-12-01).

The JSON tool-call rule (a JSON object is a call only when it names an offered tool) depends on each
caller passing the names. The first fix round's tests covered the passthrough, the stream and the
server's rewriter; these cover the other call sites, each of which went unnoticed when reverted:
the reasoning recovery, provider-side prompted tool execution (base and Ollama), the CLI, the stream's
end-of-output guards, and the retry layer's list of request errors it must not retry.
"""
from __future__ import annotations

import logging
import types

import pytest

from abstractcore.core.types import GenerateResponse
from abstractcore.providers.base import BaseProvider
from abstractcore.providers.huggingface_provider import HuggingFaceProvider
from abstractcore.tools.handler import create_handler

MODEL = "Qwen/Qwen3-8B"
TOOLS = [{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {}}}]


class _SpyHandler:
    """Records the `tool_names` every parse is given, then parses for real."""

    def __init__(self, model):
        self.real = create_handler(model)
        self.supports_prompted = True
        self.seen = []

    def parse_response(self, content, mode="prompted", tool_names=None):
        self.seen.append(None if tool_names is None else set(tool_names))
        return self.real.parse_response(content, mode=mode, tool_names=tool_names)


def _provider(cls=HuggingFaceProvider, model=MODEL):
    p = object.__new__(cls)
    p.model = model
    p.logger = logging.getLogger("test.names")
    p.tool_handler = _SpyHandler(model)
    p.execute_tools = False
    return p


def test_the_reasoning_recovery_passes_the_offered_names():
    p = _provider()
    r = GenerateResponse(content="", model=MODEL, metadata={
        "reasoning": 'Let me call it.\n<tool_call>\n{"name": "get_weather", "arguments": {}}\n</tool_call>'})
    out = BaseProvider._normalize_tool_calls_passthrough(p, response=r, tools=TOOLS, tool_call_tags=None)
    assert [c["name"] for c in out.tool_calls] == ["get_weather"]
    assert {"get_weather"} in p.tool_handler.seen and None not in p.tool_handler.seen


def test_provider_side_prompted_execution_passes_the_offered_names():
    p = _provider()
    r = GenerateResponse(content='{"name": "Maria Lopez", "arguments": {"age": 34}}', model=MODEL)
    out = BaseProvider._handle_prompted_tool_execution(p, r, TOOLS, execute_tools_param=False)
    assert out is r and p.tool_handler.seen == [{"get_weather"}]


def test_ollama_prompted_execution_passes_the_offered_names():
    from abstractcore.providers.ollama_provider import OllamaProvider

    p = _provider(OllamaProvider, "qwen3:4b")
    r = GenerateResponse(content='{"name": "Maria Lopez", "arguments": {"age": 34}}', model="qwen3:4b")
    out = OllamaProvider._handle_tool_execution(p, r, TOOLS)
    assert out is r and p.tool_handler.seen == [{"get_weather"}]


def test_the_cli_reads_a_json_object_as_a_call_only_for_a_session_tool():
    from abstractcore.utils.cli import SimpleCLI

    def get_weather(city: str) -> str:
        """Weather."""
        return city

    from abstractcore.tools import ToolDefinition

    cli = object.__new__(SimpleCLI)
    cli.session = types.SimpleNamespace(tools=[ToolDefinition.from_function(get_weather)])
    cli.model_name = MODEL
    cli.debug_mode = False
    answer = '{"name": "Maria Lopez", "arguments": {"age": 34}}'
    assert cli._parse_and_strip_tool_calls(answer) == (answer, [])
    _, calls = cli._parse_and_strip_tool_calls('{"name": "get_weather", "arguments": {"city": "Paris"}}')
    assert calls == [{"name": "get_weather", "arguments": {"city": "Paris"}}]


@pytest.mark.parametrize("terminal", [True, False], ids=["provider-finish", "end-of-output"])
def test_an_unclosed_envelope_at_the_end_of_a_stream_without_tools_is_no_call(terminal):
    """With tag rewriting on and no tools offered, the detector still runs; what it settles when
    the stream ends must not become a call (`streaming.py` `_drain` and the final drain)."""
    from abstractcore.providers.streaming import UnifiedStreamProcessor

    proc = UnifiedStreamProcessor(MODEL, execute_tools=False, tool_call_tags="qwen3")
    text = 'Sure.<|tool_call|>{"name": "get_weather", "arguments": {}}'
    chunks = [GenerateResponse(content=text[i:i + 6], model=MODEL) for i in range(0, len(text), 6)]
    if terminal:
        chunks[-1].finish_reason = "stop"
    out = list(proc.process_stream(iter(chunks), None))
    assert not [tc for r in out for tc in (r.tool_calls or [])]


@pytest.mark.parametrize("error", ["MediaProcessingError", "UnsupportedMediaTypeError", "FileSizeExceededError"])
def test_an_unreadable_attachment_is_not_retried(error):
    from abstractcore.core.retry import RetryConfig, RetryManager
    from abstractcore.media import base as media_base

    manager = RetryManager(RetryConfig())
    exc = getattr(media_base, error)("Cannot read document file 'x.json': network json timeout")
    assert manager.should_retry(exc, 1) is False


def test_the_mlx_stream_cleanup_passes_the_offered_names(monkeypatch):
    """`MLXProvider._stream_generate_with_tools` re-parses the streamed text to cut the tool results
    after it (scheduled lane); that parse gets the offered names too (review 2nd pass, the one H2
    call site left without a test)."""
    from abstractcore.providers.mlx_provider import MLXProvider

    p = _provider(MLXProvider, MODEL)
    text = 'Calling.<|tool_call|>{"name": "get_weather", "arguments": {}}</|tool_call|>'

    def fake_stream(*a, **k):
        yield GenerateResponse(content=text, model=MODEL)
        yield GenerateResponse(content="", model=MODEL, finish_reason="stop")

    monkeypatch.setattr(p, "_stream_generate", fake_stream, raising=False)
    monkeypatch.setattr(p, "supports_concurrent_generation", lambda: True, raising=False)
    cleaned = p.tool_handler.real.parse_response(text, mode="prompted", tool_names={"get_weather"}).content or ""
    monkeypatch.setattr(p, "_handle_prompted_tool_execution",
                        lambda response, tools, **k: GenerateResponse(content=cleaned + "\nRESULT", model=MODEL), raising=False)
    out = list(MLXProvider._stream_generate_with_tools(p, "prompt", 64, 0.0, 1.0, tools=TOOLS))
    assert p.tool_handler.seen == [{"get_weather"}]
    assert "".join(c.content or "" for c in out).endswith("\nRESULT")
