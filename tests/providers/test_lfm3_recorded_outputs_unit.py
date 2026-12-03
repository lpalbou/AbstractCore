"""AbstractCore's read path over raw LFM3-1.7B outputs recorded on real weights (2026-11-30).

Fixtures: tests/fixtures/lfm3/raw_outputs.json (special tokens kept). No model, no network.
What each pins:
- two tool calls in one reply parse as two calls (the registry says `parallel_tools`);
- with thinking OFF the model may still reason and then write a stray `</think>`: that text is
  reported as reasoning, never discarded, and the calls after it still parse;
- a structured-output answer `{"name": "Maria Lopez", ...}` is an answer, never a call to a
  tool named "Maria Lopez" when the request's tools are known (it names none of them);
- a prompt that ended with `<think></think>` did not open a thinking block, so a plain answer
  stays the answer (the flag set for such a prompt turned a whole answer into reasoning).
"""

from __future__ import annotations

import json
from pathlib import Path

from abstractcore.architectures import get_architecture_format, get_model_capabilities
from abstractcore.architectures.response_postprocessing import normalize_assistant_text, prompt_opens_thinking
from abstractcore.tools.parser import parse_tool_calls

RAW = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "lfm3" / "raw_outputs.json").read_text())
MODEL = "LiquidAI/LFM3-1.7B-MLX-4bit"
ARCH = get_architecture_format("lfm3")
CAPS = get_model_capabilities(MODEL)
END = "<|im_end|>"


def _split(raw: str, prompt_tail: str):
    opened = prompt_opens_thinking("<|im_start|>assistant\n" + prompt_tail, architecture_format=ARCH, model_capabilities=CAPS)
    return normalize_assistant_text(raw.replace(END, ""), architecture_format=ARCH, model_capabilities=CAPS,
                                    thinking_opened_by_prompt=opened)


def test_registry_declares_parallel_calls_and_two_calls_parse():
    assert CAPS["parallel_tools"] is True
    content, reasoning = _split(RAW["two_calls_thinking_on"], "<think>")
    assert reasoning and reasoning.startswith("We need to get the weather in Tokyo")
    calls = parse_tool_calls(content, MODEL)
    assert [(c.name, c.arguments) for c in calls] == [
        ("get_weather", {"city": "Tokyo"}), ("get_time", {"timezone": "Asia/Tokyo"})]


def test_thinking_off_leak_is_reported_as_reasoning_and_calls_survive():
    content, reasoning = _split(RAW["two_calls_thinking_off_stray_close"], "<think></think>")
    assert reasoning and reasoning.startswith("We need to get the weather in Tokyo")
    assert "</think>" not in content
    assert [c.name for c in parse_tool_calls(content, MODEL)] == ["get_weather", "get_time"]


def test_a_json_answer_is_never_a_tool_call():
    for key in ("json_answer_thinking_off", "json_answer_thinking_on"):
        tail = "<think></think>" if key.endswith("off") else "<think>"
        content, _ = _split(RAW[key], tail)
        assert json.loads(content)["name"] == "Maria Lopez"
        assert parse_tool_calls(content, MODEL, tool_names={"get_weather", "get_time"}) == []
        assert parse_tool_calls(content, MODEL, tool_names=set()) == []


def test_thinking_off_prompt_does_not_open_a_block():
    assert not prompt_opens_thinking("<|im_start|>assistant\n<think></think>", architecture_format=ARCH, model_capabilities=CAPS)
    content, reasoning = _split(RAW["json_answer_thinking_off"], "<think></think>")
    assert content.startswith("{") and reasoning is None
