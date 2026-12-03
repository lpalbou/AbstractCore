"""Which GGUF families get their template's own tool block and `tool` turns (LFM3 fix round, 2026-12-01).

The first LFM3 change handed every GGUF whose embedded template renders `tools` the template's own
tool block, and let `tool` turns ride the controlled lane for every embedded-template GGUF; it was
proved on LFM3 only. The parsers read a family's calls in the syntax its registry declares, which is
not always what its template teaches (Llama 3.1 teaches a bare JSON object, which the stream does not
detect; Mistral `[TOOL_CALLS]...`). So both are now opt-in per MODEL, declared in
`model_capabilities.json` (`gguf_template_tools: true`, today LFM3-1.7B only: its VL, Audio and Omni
siblings' templates differ or were never run with tools); every other GGUF keeps
AbstractCore's prompted block and the 2.41.0 lanes. No model, no llama.cpp: the llama object is a stub
whose `chat_format` is the one llama-cpp-python gives a GGUF whose name has no "qwen"/"coder"
(`chat_template.default`); Qwen-named GGUFs load as `chatml-function-calling` and never reach this.
"""
from __future__ import annotations

import types

import pytest

from abstractcore.architectures import detect_architecture, get_architecture_format, get_model_capabilities
from abstractcore.providers.huggingface_provider import HuggingFaceProvider
from abstractcore.tools.handler import create_handler

TEMPLATE = "{% if tools %}{% for t in tools %}{{ t | tojson }}{% endfor %}{% endif %}<|im_start|>{{ messages }}<|im_end|>"
TOOLS = [{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]


def _provider(model: str) -> HuggingFaceProvider:
    p = object.__new__(HuggingFaceProvider)
    p.model = model
    p.llm = types.SimpleNamespace(chat_format="chat_template.default", metadata={"tokenizer.chat_template": TEMPLATE})
    p.tool_handler = create_handler(model)
    p.architecture_config = get_architecture_format(detect_architecture(model))
    p.model_capabilities = get_model_capabilities(model)
    return p


def test_the_opted_in_family_gets_the_template_tool_block_and_tool_turns(monkeypatch):
    p = _provider("LiquidAI/LFM3-1.7B-GGUF")
    tools = p._gguf_template_tools(TOOLS)
    assert tools and tools[0]["function"]["name"] == "get_weather"
    monkeypatch.setattr(p, "_gguf_prompt_cache_control_plane_chat_format", lambda: "llama-cpp-chat-template")
    assert "tool" in p._gguf_control_plane_roles()


@pytest.mark.parametrize("model", [
    "LiquidAI/LFM3-VL-2B-GGUF", "LiquidAI/LFM3-Omni-2B-GGUF", "LiquidAI/LFM3-Audio-2B-GGUF",
    "unsloth/gemma-4-E4B-it-GGUF", "bartowski/Llama-3.2-3B-Instruct-GGUF", "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
    "bartowski/granite-3.3-8b-instruct-GGUF", "some-org/unknown-model-GGUF",
])
def test_every_other_family_keeps_the_prompted_block_and_the_2_41_lanes(model, monkeypatch):
    p = _provider(model)
    assert p.model_capabilities.get("gguf_template_tools") is None
    assert p._gguf_template_tools(TOOLS) is None
    monkeypatch.setattr(p, "_gguf_prompt_cache_control_plane_chat_format", lambda: "llama-cpp-chat-template")
    assert "tool" not in p._gguf_control_plane_roles()


def test_only_lfm3_1_7b_is_opted_in_today():
    from abstractcore.architectures import detection

    detection._load_json_assets()
    opted = sorted(k for k, v in detection._model_capabilities["models"].items() if v.get("gguf_template_tools"))
    assert opted == ["lfm3-1.7b"]
    assert not any(v.get("gguf_template_tools") for v in detection._architecture_formats["architectures"].values())
