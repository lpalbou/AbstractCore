from __future__ import annotations

import pytest

from abstractcore.architectures.response_postprocessing import IncrementalThinkingTagStripper


def test_incremental_thinking_tag_stripper_explicit_block_across_chunks() -> None:
    stripper = IncrementalThinkingTagStripper(start_tag="<think>", end_tag="</think>")

    out = ""
    out += stripper.process("<thi")
    out += stripper.process("nk>hello")
    out += stripper.process("</th")
    out += stripper.process("ink>\nFinal")

    tail, reasoning = stripper.finalize()
    out += tail

    assert "<think>" not in out
    assert "</think>" not in out
    # The answer starts at "Final": the non-streamed `strip_thinking_tags` returns
    # "Final" for the same text, and streamed content must equal it.
    assert out == "Final"
    assert reasoning == "hello"


def test_incremental_thinking_tag_stripper_closing_only_mode() -> None:
    stripper = IncrementalThinkingTagStripper(start_tag="<think>", end_tag="</think>")

    out = ""
    out += stripper.process("reasoning ")
    out += stripper.process("text</think>Answer")
    tail, reasoning = stripper.finalize()
    out += tail

    assert out == "Answer"
    assert reasoning == "reasoning text"


def test_incremental_thinking_tag_stripper_auto_closes_unclosed_block() -> None:
    # Truncated streams (e.g. finish_reason=length) auto-close the thinking block and
    # capture it as reasoning with a truncation marker instead of leaking it as content.
    stripper = IncrementalThinkingTagStripper(start_tag="<think>", end_tag="</think>")

    out = ""
    out += stripper.process("Hello <think>unfinished")
    tail, reasoning = stripper.finalize()
    out += tail

    assert out == "Hello "
    assert reasoning == "unfinished (...)"


def test_incremental_thinking_tag_stripper_assume_visible_start_streams_immediately() -> None:
    # With thinking effectively off, tagless streamed content must flow through
    # incrementally instead of being buffered until finalize().
    stripper = IncrementalThinkingTagStripper(
        start_tag="<think>", end_tag="</think>", assume_visible_start=True
    )

    first = stripper.process("Hello ")
    second = stripper.process("world")
    tail, reasoning = stripper.finalize()

    assert first == "Hello "
    assert second == "world"
    assert tail == ""
    assert reasoning is None


def test_incremental_thinking_tag_stripper_assume_visible_start_still_strips_full_blocks() -> None:
    stripper = IncrementalThinkingTagStripper(
        start_tag="<think>", end_tag="</think>", assume_visible_start=True
    )

    out = ""
    out += stripper.process("Answer: <think>internal")
    out += stripper.process(" reasoning</think> 42")
    tail, reasoning = stripper.finalize()
    out += tail

    assert out == "Answer:  42"
    assert reasoning == "internal reasoning"



@pytest.mark.parametrize("step", [1, 5, 1000])
def test_thinking_off_stream_never_shows_a_stray_closing_tag(step):
    """Recorded LFM3-1.7B reply with thinking OFF (`<think></think>` prefill, mlx-vlm and
    llama.cpp, 2026-11-30): it reasons in the answer, then writes a closing tag it was never
    given an opening for, then its tool calls. The streamed content used to carry the literal
    `</think>`; the tag is markup and never part of the answer."""
    raw = (
        "We need to get the weather in Tokyo and the current local time there.</think>"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
    )
    s = IncrementalThinkingTagStripper(start_tag="<think>", end_tag="</think>", assume_visible_start=True, strip_stray_close=True)
    out = "".join(s.process(raw[i:i + step]) for i in range(0, len(raw), step))
    tail, reasoning = s.finalize()
    assert "</think>" not in out + tail
    assert (out + tail).startswith("We need to get the weather") and "<tool_call>" in out + tail
    assert s.stray_close_tags == 1 and reasoning is None


@pytest.mark.parametrize("step", [1, 5, 1000])
def test_thinking_off_stream_keeps_an_answer_that_discusses_the_tag(step):
    """Only the format's one closing tag (the end of leaked reasoning, where the non-streamed
    path splits) is markup; an answer that then writes about `</think>` keeps every character
    (fix round 2026-12-01: every `</think>` before an opened block used to be deleted)."""
    raw = "Reasoning here.</think>A block is closed with </think>, and Qwen writes </think> too."
    s = IncrementalThinkingTagStripper(start_tag="<think>", end_tag="</think>", assume_visible_start=True, strip_stray_close=True)
    out = "".join(s.process(raw[i:i + step]) for i in range(0, len(raw), step))
    tail, _ = s.finalize()
    assert out + tail == "Reasoning here.A block is closed with </think>, and Qwen writes </think> too."
    assert s.stray_close_tags == 1


def test_without_the_declared_leak_every_tag_of_the_answer_stays():
    """Re-check N8: the removal is switched on only for a model whose registry entry declares the
    leak (LFM3); for any other model with thinking off, an answer that writes the tag keeps it."""
    raw = "The closing tag is </think> and it ends the block."
    s = IncrementalThinkingTagStripper(start_tag="<think>", end_tag="</think>", assume_visible_start=True)
    out = "".join(s.process(raw[i:i + 4]) for i in range(0, len(raw), 4))
    assert out + s.finalize()[0] == raw and s.stray_close_tags == 0


@pytest.mark.parametrize("model,expected", [
    ("LiquidAI/LFM3-1.7B-GGUF", True), ("LiquidAI/LFM3-VL-2B-GGUF", True), ("qwen/qwen3-4b", False), ("google/gemma-4-e4b", False),
])
def test_only_models_declaring_the_leak_strip_it(model, expected):
    import logging

    from abstractcore.architectures import get_model_capabilities
    from abstractcore.providers.base import BaseProvider

    class _P:
        model_capabilities = get_model_capabilities(model)

    strips = BaseProvider._strips_stray_close_tag
    assert strips(_P(), True, False) is expected
    assert strips(_P(), False, False) is False
    assert strips(_P(), True, True) is False  # LM Studio's separated reasoning


def test_the_stray_tag_count_reaches_the_streamed_metadata():
    """Review 2nd pass S8: the removal is reported, `metadata["thinking_stray_close_tags"]`, on the chunk
    whose text lost the tag (streamed through the provider base, thinking off, LFM3)."""
    from abstractcore.core.types import GenerateResponse
    from abstractcore.providers.base import ThinkingControlHandling
    from tests.provider_stubs import StaticProvider

    class _LeakingLFM3(StaticProvider):
        def _apply_provider_thinking_kwargs(self, *, enabled, level, kwargs, request_shape=None):
            return dict(kwargs or {}), ThinkingControlHandling(handled_enable_disable=True)

        def _generate_internal(self, prompt, messages=None, system_prompt=None, tools=None, media=None, stream=False,
                               response_model=None, execute_tools=None, media_metadata=None, **kwargs):
            text = "The user asks for a greeting.</think>Hello! The tag </think> closes a block."
            pieces = [GenerateResponse(content=text[i:i + 6], model=self.model) for i in range(0, len(text), 6)]
            pieces.append(GenerateResponse(content="", model=self.model, finish_reason="stop"))
            return iter(pieces)

    p = _LeakingLFM3("LiquidAI/LFM3-1.7B-GGUF")
    chunks = list(p.generate("Say hello.", stream=True, thinking="off"))
    text = "".join(c.content or "" for c in chunks)
    assert text == "The user asks for a greeting.Hello! The tag </think> closes a block."
    counts = [c.metadata["thinking_stray_close_tags"] for c in chunks
              if isinstance(c.metadata, dict) and "thinking_stray_close_tags" in c.metadata]
    assert counts == [1]
