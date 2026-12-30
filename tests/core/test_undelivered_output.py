"""Undelivered-output detection (oMLX + Muse Glimmer 1.5, 2026-12-30): the
model wrote its answer as a tool-channel message whose body was a bare JSON
object; the serving layer's parser accepted only structured blocks, dropped
the body silently and reported a plain stop. The host received reasoning and
nothing else — the panel showed 1.4k output tokens of which only 530 were
reasoning; the missing ~900 tokens were the tool call. Twelve first turns
failed this way before the server was fixed, every one reading as "the model
stopped after thinking".

`_raise_if_empty_completion` deliberately lets a reasoning-bearing empty
response through (its docstring: "usually an output-budget truncation").
That assumption is what failed here. The usage arithmetic splits the
let-through shape in two:

- output_tokens == reasoning_tokens: the model stopped after thinking — a
  model or effort problem; stays unflagged;
- output_tokens exceeds reasoning_tokens with no content, no calls and a
  plain stop: the server generated an answer and delivered none of it — a
  server parser problem.

Pins:
- the second case carries machine-readable metadata["undelivered_output"]
  with the two counts plus a human warning — the tool_call_error precedent;
- it is NEVER a transient error: one call, no resample (resampling cannot
  fix a parser; the empty-completion retry-cost rationale applies);
- stopped-after-thinking, glue-sized gaps, truncation (finish_reason=length),
  delivered content and delivered tool calls all stay unflagged;
- GenerateResponse.reasoning_tokens normalizes every provider spelling.
"""

from __future__ import annotations

from abstractcore.core.retry import RetryConfig
from abstractcore.core.types import GenerateResponse

from tests.core.test_empty_completion_retry import ScriptedProvider


def _provider(responses) -> ScriptedProvider:
    return ScriptedProvider(
        "muse-glimmer-1.5-30b",
        responses,
        retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, use_jitter=False),
    )


def _reasoning_only(output_tokens, reasoning_tokens, finish_reason="stop") -> GenerateResponse:
    return GenerateResponse(
        content="",
        model="muse-glimmer-1.5-30b",
        finish_reason=finish_reason,
        usage={
            "prompt_tokens": 2000,
            "completion_tokens": output_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
        metadata={"reasoning": "planning a JSON tool call..."},
    )


# ---------------------------------------------------------------------------
# The incident shape: generated 1.4k, delivered 530 of reasoning, lost ~900
# ---------------------------------------------------------------------------

def test_undelivered_output_is_flagged_with_counts_and_not_retried():
    provider = _provider([_reasoning_only(1400, 530)])

    response = provider.generate(prompt="record the intent")

    assert provider.calls == 1  # metadata, never a transient: no resample
    flag = (response.metadata or {}).get("undelivered_output")
    assert flag == {
        "output_tokens": 1400,
        "reasoning_tokens": 530,
        "undelivered_tokens": 870,
    }
    warnings = (response.metadata or {}).get("warnings") or []
    assert any("delivered only" in w and "server log" in w for w in warnings)


# ---------------------------------------------------------------------------
# The other half of the let-through: the model stopped after thinking
# ---------------------------------------------------------------------------

def test_stopped_after_thinking_is_not_flagged():
    provider = _provider([_reasoning_only(530, 530)])

    response = provider.generate(prompt="think")

    assert "undelivered_output" not in (response.metadata or {})


def test_glue_sized_gap_is_template_framing_not_a_dropped_answer():
    # Channel headers / think tags are counted as output but are neither
    # reasoning nor content; a gap within the margin stays unflagged.
    provider = _provider([_reasoning_only(546, 530)])

    response = provider.generate(prompt="think")

    assert "undelivered_output" not in (response.metadata or {})


def test_truncation_stays_with_the_truncation_lane():
    provider = _provider([_reasoning_only(1400, 530, finish_reason="length")])

    response = provider.generate(prompt="think hard")

    assert "undelivered_output" not in (response.metadata or {})


def test_delivered_content_is_never_flagged():
    response_in = GenerateResponse(
        content="here is the answer",
        model="stub",
        finish_reason="stop",
        usage={
            "completion_tokens": 1400,
            "completion_tokens_details": {"reasoning_tokens": 530},
        },
    )
    provider = _provider([response_in])

    response = provider.generate(prompt="answer")

    assert "undelivered_output" not in (response.metadata or {})


def test_delivered_tool_call_is_never_flagged():
    response_in = GenerateResponse(
        content="",
        model="stub",
        finish_reason="tool_calls",
        tool_calls=[{"name": "list_files", "arguments": {"path": ""}}],
        usage={
            "completion_tokens": 1400,
            "completion_tokens_details": {"reasoning_tokens": 530},
        },
    )
    provider = _provider([response_in])

    response = provider.generate(prompt="use tools")

    assert "undelivered_output" not in (response.metadata or {})


def test_missing_usage_counts_stay_silent():
    # No usage arithmetic, no verdict: the existing let-through behavior.
    response_in = GenerateResponse(
        content="",
        model="stub",
        finish_reason="stop",
        usage=None,
        metadata={"reasoning": "thinking..."},
    )
    provider = _provider([response_in])

    response = provider.generate(prompt="think")

    assert "undelivered_output" not in (response.metadata or {})


# ---------------------------------------------------------------------------
# The normalized reasoning_tokens read (every provider spelling)
# ---------------------------------------------------------------------------

def test_reasoning_tokens_normalizes_provider_spellings():
    top = GenerateResponse(content="x", usage={"reasoning_tokens": 7})
    openai_style = GenerateResponse(
        content="x", usage={"completion_tokens_details": {"reasoning_tokens": 11}}
    )
    anthropic_style = GenerateResponse(
        content="x", usage={"output_tokens_details": {"reasoning_tokens": 13}}
    )
    unmeasured = GenerateResponse(content="x", usage={"completion_tokens": 5})
    no_usage = GenerateResponse(content="x", usage=None)

    assert top.reasoning_tokens == 7
    assert openai_style.reasoning_tokens == 11
    assert anthropic_style.reasoning_tokens == 13
    assert unmeasured.reasoning_tokens is None  # not measured ≠ zero
    assert no_usage.reasoning_tokens is None
