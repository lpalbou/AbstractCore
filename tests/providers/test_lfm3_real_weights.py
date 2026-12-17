"""LFM3-1.7B on real weights through AbstractCore (opt-in, 2026-11-30).

MLX lane: `ABSTRACTCORE_RUN_MLX_TESTS=1` (LiquidAI/LFM3-1.7B-MLX-4bit, mlx-vlm >= 0.7.12).
GGUF lane: `ABSTRACTCORE_RUN_GGUF_TESTS=1` (LiquidAI/LFM3-1.7B-GGUF:Q4_K_M, llama-cpp-python >= 0.3.38).
Both read the operator's Hugging Face cache read-only and never download; a lane whose
weights or engine are absent skips with the reason. Small model (about 1 GB), one load per
lane for the whole module.
"""

from __future__ import annotations

import json
import os
import threading
from typing import List

import pytest
from pydantic import BaseModel

from abstractcore.exceptions import GenerationCancelledError

pytestmark = pytest.mark.real_home("loads LFM3-1.7B read-only from the operator's Hugging Face hub cache")

LANES = {
    "mlx": ("ABSTRACTCORE_RUN_MLX_TESTS", "mlx", "LiquidAI/LFM3-1.7B-MLX-4bit", {}),
    "gguf": ("ABSTRACTCORE_RUN_GGUF_TESTS", "huggingface", "LiquidAI/LFM3-1.7B-GGUF:Q4_K_M", {"max_tokens": 32768}),
}
TOOLS = [
    {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"city": {"type": "string", "description": "City name"}}},
    {"name": "get_time", "description": "Get the current local time in an IANA time zone.",
     "parameters": {"timezone": {"type": "string", "description": "IANA zone, e.g. Europe/Paris"}}},
]
BOTH = "What is the weather in Tokyo, and what time is it there (Asia/Tokyo)? Use the tools."


class Person(BaseModel):
    name: str
    age: int
    hobbies: List[str]


@pytest.fixture(scope="module", params=sorted(LANES))
def llm(request):
    switch, provider, model, opts = LANES[request.param]
    if os.getenv(switch) != "1":
        pytest.skip(f"real-weights LFM3 test; set {switch}=1")
    # huggingface_hub freezes its cache path at import: import it on the session's tmp home first
    # (the conftest refuses one frozen on the real home); AbstractCore's cache lookup reads the
    # environment at call time, so pointing it at the real cache below is a read-only lookup.
    import huggingface_hub.constants  # noqa: F401

    hub = os.path.join(os.environ["ABSTRACT_TEST_REAL_HOME"], ".cache", "huggingface", "hub")
    saved = {k: os.environ.get(k) for k in ("HF_HUB_CACHE", "HF_HUB_OFFLINE")}
    os.environ.update(HF_HUB_CACHE=hub, HF_HUB_OFFLINE="1")
    try:
        from abstractcore import create_llm

        try:
            yield create_llm(provider, model=model, **opts)
        except Exception as exc:  # noqa: BLE001 - not cached / no engine here: say so
            pytest.skip(f"{model} unavailable on {provider}: {type(exc).__name__}: {exc}")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_chat_answers_and_reasoning_is_separated(llm):
    r = llm.generate("What is the capital of Australia? One sentence.")
    assert "Canberra" in r.content and "<think>" not in r.content and "</think>" not in r.content
    assert (r.metadata or {}).get("reasoning")  # thinking is on by default for this model
    assert r.usage and r.usage["output_tokens"] > 0


def test_stream_carries_the_answer_without_tags(llm):
    chunks = list(llm.generate("What is the capital of Australia? One sentence.", stream=True))
    text = "".join(c.content or "" for c in chunks)
    assert "Canberra" in text and "</think>" not in text


def test_stop_mid_stream_raises_cancelled_and_the_provider_stays_usable(llm):
    ev = threading.Event()
    seen = 0
    with pytest.raises(GenerationCancelledError):
        for _ in llm.generate("Write 300 words about refrigerators.", stream=True, thinking="off", cancel_event=ev):
            seen += 1
            if seen == 8:
                ev.set()
    assert llm.generate("Say OK.", thinking="off", max_output_tokens=20).content


def test_two_tool_round_trip(llm):
    r = llm.generate(BOTH, tools=TOOLS)
    names = sorted(c["name"] for c in (r.tool_calls or []))
    assert names == ["get_time", "get_weather"], (r.content, r.tool_calls)  # registry: parallel_tools
    results = {"get_weather": {"city": "Tokyo", "temperature": 14, "sky": "light rain"},
               "get_time": {"timezone": "Asia/Tokyo", "time": "06:42"}}
    msgs = [{"role": "user", "content": BOTH},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"call_{i}", "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for i, c in enumerate(r.tool_calls)]}]
    msgs += [{"role": "tool", "tool_call_id": f"call_{i}", "name": c["name"], "content": json.dumps(results[c["name"]])}
             for i, c in enumerate(r.tool_calls)]
    final = llm.generate("", messages=msgs, tools=TOOLS)
    assert "14" in final.content and "06:42" in final.content and not final.tool_calls


def test_structured_output_ten_times(llm):
    for _ in range(10):
        p = llm.generate("Maria Lopez is 34 years old. She enjoys climbing, painting and chess. Extract the person.",
                         response_model=Person)
        assert isinstance(p, Person) and p.age == 34 and p.name.startswith("Maria")


def test_thinking_off_puts_no_tag_in_the_answer_and_on_reasons(llm):
    off = llm.generate("Give the steps to make a cup of tea, numbered.", thinking="off", max_output_tokens=600)
    assert off.content and "<think>" not in off.content and "</think>" not in off.content
    on = llm.generate("What is 17 * 23? Answer with the number.", thinking="on", max_output_tokens=1500)
    assert (on.metadata or {}).get("reasoning") and "391" in on.content


def test_twenty_thousand_token_document(llm):
    filler = " ".join(f"Record {i}: the river of district {i % 37} was inspected on day {(i * 7) % 365}." for i in range(1400))
    doc = "The access code for the north gate is 4417-KESTREL. " + filler + " The ferry to Sandholm leaves at 17:25."
    r = llm.generate(doc + "\n\nWhat is the access code for the north gate, and when does the ferry to Sandholm leave?",
                     thinking="off", max_output_tokens=200)
    assert r.usage["input_tokens"] > 18000
    assert "4417" in r.content and "17:25" in r.content


def test_four_turn_session_reuses_the_cache(llm):
    key = "lfm3-real-session"
    msgs, cached = [], []
    for q in ("My name is Ada and I keep three cats.", "Suggest a name for a fourth cat.",
              "Why that name?", "How many cats will I have, and what is my name?"):
        msgs.append({"role": "user", "content": q})
        # A system turn as real sessions have. Measured on MLX without one: turn 2 of this
        # system-less conversation (a first prompt of about 20 tokens) found no stored prefix
        # (cached 0, 0, 75, 188); with it, every later turn restores (39, 123, 239).
        r = llm.generate("", messages=list(msgs), system_prompt="You are a concise assistant. Answer in plain sentences.",
                         prompt_cache_key=key, thinking="off", max_output_tokens=200)
        cached.append((r.usage or {}).get("cached_input_tokens") or ((r.metadata or {}).get("prompt_cache") or {}).get("cached_tokens") or 0)
        msgs.append({"role": "assistant", "content": r.content})
    assert cached[0] == 0 and all(c > 0 for c in cached[1:]), cached
    assert "Ada" in msgs[-1]["content"]
