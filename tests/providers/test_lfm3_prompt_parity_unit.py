"""LFM3-1.7B: the prompt AbstractCore sends equals the model's own chat template (2026-11-30, 2026-12-01).

Liquid's chat templates are files of model repositories under the LFM Open License, so this repository
holds no copy of them. Two kinds of checks:

1. Against the OFFICIAL templates, read-only from the operator's local Hugging Face cache (skipped, never
   passed, when the model is not downloaded):
   - GGUF: the template embedded in `LiquidAI/LFM3-1.7B-GGUF` (`LFM3-1.7B-Q4_K_M.gguf`, metadata
     `tokenizer.chat_template`; byte-identical to `chat_template.jinja` of `LiquidAI/LFM3-1.7B`, used when the
     `gguf` reader is not installed);
   - MLX: `chat_template.jinja` of `LiquidAI/LFM3-1.7B-MLX-4bit`.
   Each case is rendered by the official template from canonical OpenAI-shaped input and compared byte for
   byte with what AbstractCore renders from its own inputs through each lane's real code path (MLX:
   `MLXProvider._build_prompt_fragment` over a tokenizer that renders the template; GGUF:
   `_gguf_build_chat_messages` + `_gguf_render_prompt_text` through llama-cpp-python's `Jinja2ChatFormatter`).

2. Without the cache (CI): `tests/fixtures/lfm3/rendered_prompts.json` records, for the same cases, the
   PROMPTS the official templates render (the wire format, a fact about the model, not the template's code)
   and the INPUTS AbstractCore hands each lane's renderer (messages, tools, thinking switch). CI checks that
   AbstractCore still hands exactly those inputs (captured through a recorder template of our own, written
   here, on the same code path), that the hand-built `lfm3` renderer matches the recorded prompt where it
   applies, and the wire facts in the recorded prompts. With the cache present, (1) also checks that the
   official template renders the recorded inputs into the recorded prompts, so the recording cannot drift.

Recorded from: `LiquidAI/LFM3-1.7B-GGUF@cd0c74c575b5c416f3011b5b4c298077f26ca8c2` (template sha256
f45005c5..., also `LiquidAI/LFM3-1.7B@1da06bec6a819da10b54c67e5c90972b46d81871`) and
`LiquidAI/LFM3-1.7B-MLX-4bit@91f34088d6946482cbcae11b85d4657093618c34` (sha256 306497f1...), 2026-12-01.
Regenerate (with both repositories in the local cache): `python tests/providers/test_lfm3_prompt_parity_unit.py
--regenerate`.
"""

from __future__ import annotations

import copy
import functools
import glob
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

jinja2 = pytest.importorskip("jinja2")
from jinja2.ext import Extension, loopcontrols  # noqa: E402
from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: E402

pytestmark = pytest.mark.real_home(
    "reads the LiquidAI/LFM3-1.7B-GGUF and -MLX-4bit chat templates from the Hugging Face cache (read-only); "
    "the recorded-prompt tests need no cache"
)

RECORDED_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "lfm3" / "rendered_prompts.json"
BOS, EOS = "<|startoftext|>", "<|im_end|>"
MLX_MODEL = "LiquidAI/LFM3-1.7B-MLX-4bit"
GGUF_MODEL = "LiquidAI/LFM3-1.7B-GGUF:Q4_K_M"

# Ours (a few lines written here, no model's code): every input it was given as JSON in a first block, then
# plain ChatML turns, which the GGUF lane's renderability probe requires. Used to capture what AbstractCore
# hands a template, on the real code path, without the official one.
RECORDER_TEMPLATE = (
    '{{ bos_token }}<|im_start|>inputs\n{{ {"messages": messages, "tools": tools, '
    '"enable_thinking": (enable_thinking if enable_thinking is defined else none), '
    '"add_generation_prompt": add_generation_prompt} | tojson }}<|im_end|>\n'
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{{ m.content if m.content is string else '' }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


# --- the official templates, from the local cache only ------------------------------------


def _hub() -> str:
    """Under pytest the operator's real home (the conftest moves HOME and HF_HUB_CACHE to a tmp folder and
    hands the real home over read-only, `real_home`); run as a script (`--regenerate`), HF_HUB_CACHE."""
    real_home = os.environ.get("ABSTRACT_TEST_REAL_HOME")
    if real_home:
        return os.path.join(real_home, ".cache", "huggingface", "hub")
    return os.environ.get("HF_HUB_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def _snapshot_file(repo: str, name: str) -> Optional[str]:
    root = os.path.join(_hub(), "models--" + repo.replace("/", "--"), "snapshots")
    hits = sorted(glob.glob(os.path.join(root, "*", name)))
    return hits[0] if hits else None


@functools.lru_cache(maxsize=None)
def _gguf_template() -> Optional[str]:
    path = _snapshot_file("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-Q4_K_M.gguf")
    if path:
        try:
            from gguf import GGUFReader

            field = GGUFReader(path).fields["tokenizer.chat_template"]
            return bytes(field.parts[field.data[0]]).decode("utf-8")
        except ImportError:
            pass
    path = _snapshot_file("LiquidAI/LFM3-1.7B", "chat_template.jinja")  # the same bytes the GGUF embeds
    return Path(path).read_text(encoding="utf-8") if path else None


@functools.lru_cache(maxsize=None)
def _mlx_template() -> Optional[str]:
    path = _snapshot_file("LiquidAI/LFM3-1.7B-MLX-4bit", "chat_template.jinja")
    return Path(path).read_text(encoding="utf-8") if path else None


def _need(template: Optional[str], repo: str) -> str:
    if template is None:
        pytest.skip(f"{repo} is not in the local Hugging Face cache ({_hub()}): its chat template is read from "
                    "there, never copied into this repository")
    return template


class _Generation(Extension):
    """transformers' `{% generation %}` tag: renders its body."""

    tags = {"generation"}

    def parse(self, parser):
        parser.stream.skip(1)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def official(template: str, messages, *, tools=None, add_generation_prompt=True, **kwargs) -> str:
    """Render with the Jinja settings transformers and llama-cpp-python both use."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, loopcontrols])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(
        messages=messages, tools=tools, bos_token=BOS, eos_token=EOS,
        add_generation_prompt=add_generation_prompt, **kwargs,
    )


# --- the conversations ------------------------------------------------------------------

SYSTEM = "You are a concise assistant. Answer in plain sentences."
CORE_TOOLS = [
    {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"}}},
    {"name": "get_time", "description": "Get the current local time in an IANA time zone.",
     "parameters": {"timezone": {"type": "string", "description": "IANA zone, e.g. Europe/Paris"}}},
]
OFFICIAL_TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "Get the current local time in an IANA time zone.",
        "parameters": {"type": "object", "properties": {
            "timezone": {"type": "string", "description": "IANA zone, e.g. Europe/Paris"}},
            "required": ["timezone"]}}},
]
ASK = "What is the weather in Tokyo, and what time is it there (Asia/Tokyo)? Use the tools."
CALLS = [("call_0", "get_weather", {"city": "Tokyo"}), ("call_1", "get_time", {"timezone": "Asia/Tokyo"})]
RESULTS = [{"city": "Tokyo", "temperature": 14, "unit": "celsius", "sky": "light rain"},
           {"timezone": "Asia/Tokyo", "time": "06:42"}]


def _round_trip(arguments_as_json: bool) -> List[Dict[str, Any]]:
    """User ask, the assistant's two calls, the two tool results (one `tool` turn each)."""
    msgs: List[Dict[str, Any]] = [{"role": "user", "content": ASK}, {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": cid, "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args) if arguments_as_json else args}}
                       for cid, name, args in CALLS]}]
    for (cid, name, _), result in zip(CALLS, RESULTS):
        msgs.append({"role": "tool", "tool_call_id": cid, "name": name, "content": json.dumps(result)})
    return msgs


HISTORY = [{"role": "user", "content": "My name is Ada and I keep three cats. Name a fourth?"},
           {"role": "assistant", "content": "How about Juniper?"},
           {"role": "user", "content": "How many cats will I have, and what is my name?"}]

# id -> (system, core messages, core tools, official messages, official tools, enable_thinking)
CASES = {
    "system_user_default": (SYSTEM, [{"role": "user", "content": "hi"}], None,
                            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}], None, None),
    "thinking_off": (SYSTEM, [{"role": "user", "content": "hi"}], None,
                     [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}], None, False),
    "thinking_on": (SYSTEM, [{"role": "user", "content": "hi"}], None,
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}], None, True),
    "multi_turn": (SYSTEM, HISTORY, None, [{"role": "system", "content": SYSTEM}] + HISTORY, None, None),
    "tools_ask": (SYSTEM, [{"role": "user", "content": ASK}], CORE_TOOLS,
                  [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ASK}], OFFICIAL_TOOLS, None),
    "tool_results": (SYSTEM, _round_trip(True), CORE_TOOLS,
                     [{"role": "system", "content": SYSTEM}] + _round_trip(False), OFFICIAL_TOOLS, None),
    "tool_results_thinking_off": (SYSTEM, _round_trip(True), CORE_TOOLS,
                                  [{"role": "system", "content": SYSTEM}] + _round_trip(False), OFFICIAL_TOOLS, False),
    "no_system_tools": (None, [{"role": "user", "content": ASK}], CORE_TOOLS,
                        [{"role": "user", "content": ASK}], OFFICIAL_TOOLS, None),
}


def _official(template: str, case: str) -> str:
    _, _, _, msgs, tools, thinking = CASES[case]
    kw = {} if thinking is None else {"enable_thinking": thinking}
    return official(template, copy.deepcopy(msgs), tools=tools, **kw)


# --- each lane's real code path ------------------------------------------------------------


class _Tokenizer:
    """The MLX checkpoint's tokenizer, as far as rendering goes. `template=None`: records what it is
    handed (the recorder), else renders that template."""

    bos_token = BOS

    def __init__(self, template: Optional[str]):
        self.chat_template = template if template is not None else RECORDER_TEMPLATE
        self.recording = template is None
        self.inputs: Dict[str, Any] = {}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None, **kwargs):
        assert tokenize is False
        if self.recording:
            self.inputs = {"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools),
                           "enable_thinking": kwargs.get("enable_thinking"), "add_generation_prompt": add_generation_prompt}
            return BOS + "<|im_start|>recorded<|im_end|>"
        return official(self.chat_template, messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


def _mlx_provider(template: Optional[str]):
    from abstractcore.architectures import detect_architecture, get_architecture_format, get_model_capabilities
    from abstractcore.providers.mlx_provider import MLXProvider
    from abstractcore.tools import UniversalToolHandler

    p = MLXProvider.__new__(MLXProvider)
    p.model = MLX_MODEL
    p.tokenizer = _Tokenizer(template)
    p.tool_handler = UniversalToolHandler(MLX_MODEL)
    p.architecture = detect_architecture(MLX_MODEL)
    p.architecture_config = get_architecture_format(p.architecture)
    p.model_capabilities = get_model_capabilities(MLX_MODEL)
    return p


def _mlx_render(case: str, template: Optional[str]):
    system, msgs, tools, _, _, thinking = CASES[case]
    p = _mlx_provider(template)
    got = p._build_prompt_fragment(prompt="", messages=copy.deepcopy(msgs), system_prompt=system, tools=tools,
                                   add_generation_prompt=True, enable_thinking=thinking)
    return got, p.tokenizer.inputs


class _FakeModel:
    def token_get_text(self, token_id):
        return {1: BOS, 2: EOS}[token_id]


def _gguf_provider(template: str):
    pytest.importorskip("llama_cpp")
    from abstractcore.architectures import detect_architecture, get_architecture_format, get_model_capabilities
    from abstractcore.providers.huggingface_provider import HuggingFaceProvider
    from abstractcore.tools import UniversalToolHandler

    llama = type("_FakeLlama", (), {
        "chat_format": "chat_template.default",
        "metadata": {"tokenizer.chat_template": template, "general.architecture": "lfm3"},
        "_model": _FakeModel(), "token_bos": lambda self: 1, "token_eos": lambda self: 2,
    })()
    p = HuggingFaceProvider.__new__(HuggingFaceProvider)
    p.model = GGUF_MODEL
    p.model_type = "gguf"
    p.__dict__["_llm_own"] = llama
    p.tool_handler = UniversalToolHandler(GGUF_MODEL)
    p.architecture = detect_architecture(GGUF_MODEL)
    p.architecture_config = get_architecture_format(p.architecture)
    p.model_capabilities = get_model_capabilities(GGUF_MODEL)
    return p


def _gguf_render(case: str, template: str) -> str:
    system, msgs, tools, _, _, thinking = CASES[case]
    p = _gguf_provider(template)
    assert p._gguf_prompt_cache_control_plane_chat_format() == "llama-cpp-chat-template"
    chat = p._gguf_build_chat_messages(system_prompt=system, messages=copy.deepcopy(msgs), tools=tools,
                                       user_message_content=None)
    assert p._gguf_control_plane_can_stream(chat)  # tool turns ride the controlled lane
    return p._gguf_render_prompt_text(messages=chat, add_generation_prompt=True, enable_thinking=thinking,
                                      tools=p._gguf_template_tools(tools))


def _gguf_inputs(case: str) -> Dict[str, Any]:
    out = _gguf_render(case, RECORDER_TEMPLATE)
    start = out.index("<|im_start|>inputs\n") + len("<|im_start|>inputs\n")
    return json.loads(out[start:out.index("<|im_end|>", start)])  # tojson escapes "<": no marker inside


def _recorded() -> Dict[str, Any]:
    return json.loads(RECORDED_PATH.read_text(encoding="utf-8"))


# --- 1. against the official templates (local cache) --------------------------------------


def test_the_reference_renders_what_the_engines_were_given():
    template = _need(_gguf_template(), "LiquidAI/LFM3-1.7B-GGUF")
    assert official(template, [{"role": "user", "content": "hi"}]) == (
        "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>")
    assert official(template, [{"role": "user", "content": "hi"}], enable_thinking=False).endswith(
        "<|im_start|>assistant\n<think></think>")


@pytest.mark.parametrize("case", sorted(CASES))
def test_mlx_prompt_equals_the_official_template(case):
    template = _need(_mlx_template(), "LiquidAI/LFM3-1.7B-MLX-4bit")
    got, _ = _mlx_render(case, template)
    assert got == _official(template, case)
    rec = _recorded()["cases"][case]
    assert got == rec["mlx_prompt"]
    inputs = rec["mlx_inputs"]
    kw = {} if inputs["enable_thinking"] is None else {"enable_thinking": inputs["enable_thinking"]}
    assert official(template, inputs["messages"], tools=inputs["tools"], **kw) == rec["mlx_prompt"]


@pytest.mark.parametrize("case", sorted(CASES))
def test_gguf_prompt_equals_the_official_template(case):
    template = _need(_gguf_template(), "LiquidAI/LFM3-1.7B-GGUF")
    got = _gguf_render(case, template)
    assert got == _official(template, case)
    assert got == _recorded()["cases"][case]["gguf_prompt"]


def test_thinking_off_marker_is_the_templates_own():
    from abstractcore.architectures import get_architecture_format, get_model_capabilities
    from abstractcore.architectures.thinking_controls import resolve_thinking_control_surfaces

    template = _need(_gguf_template(), "LiquidAI/LFM3-1.7B-GGUF")
    off = official(template, [{"role": "user", "content": "x"}], enable_thinking=False)
    marker = off[len(official(template, [{"role": "user", "content": "x"}], add_generation_prompt=False))
                 + len("<|im_start|>assistant\n"):]
    surfaces = resolve_thinking_control_surfaces(
        model_capabilities=get_model_capabilities(MLX_MODEL), architecture_format=get_architecture_format("lfm3"))
    assert surfaces.assistant_prefill_disable == marker == "<think></think>"
    assert surfaces.template_kwarg == "enable_thinking"


# --- 2. against the recorded prompts (no cache needed) -------------------------------------


@pytest.mark.parametrize("case", sorted(CASES))
def test_mlx_hands_the_template_the_recorded_inputs(case):
    _, inputs = _mlx_render(case, None)
    assert inputs == _recorded()["cases"][case]["mlx_inputs"]


@pytest.mark.parametrize("case", sorted(CASES))
def test_gguf_hands_the_template_the_recorded_inputs(case):
    assert _gguf_inputs(case) == _recorded()["cases"][case]["gguf_inputs"]


def test_the_recorded_prompts_carry_the_wire_format():
    cases = _recorded()["cases"]
    for lane in ("gguf_prompt", "mlx_prompt"):
        assert cases["system_user_default"][lane].startswith(BOS + "<|im_start|>system\n" + SYSTEM + EOS)
        assert cases["system_user_default"][lane].endswith("<|im_start|>assistant\n<think>")
        assert cases["thinking_off"][lane].endswith("<|im_start|>assistant\n<think></think>")
        assert '<tools>\n{"name": "get_weather"' in cases["tools_ask"][lane]
        assert "<|im_start|>tool\n<tool_response>\n" in cases["tool_results"][lane]


def test_hand_built_lfm3_format_opens_with_the_declared_bos():
    from abstractcore.architectures.detection import format_messages

    assert format_messages([{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}], "lfm3") == (
        "<|startoftext|><|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n")


def test_the_hand_built_renderer_matches_the_recorded_thinking_off_prompt():
    """A tokenizer without a chat template: the MLX provider's own renderer writes the declared BOS and
    the declared thinking-off marker, exactly as the official template does for this case."""

    class _NoTemplate:
        bos_token = BOS
        chat_template = None

    system, msgs, tools, _, _, thinking = CASES["thinking_off"]
    p = _mlx_provider(None)
    p.tokenizer = _NoTemplate()
    got = p._build_prompt_fragment(prompt="", messages=copy.deepcopy(msgs), system_prompt=system, tools=tools,
                                   add_generation_prompt=True, enable_thinking=thinking)
    assert got == _recorded()["cases"]["thinking_off"]["mlx_prompt"]


# --- regeneration --------------------------------------------------------------------------


def _regenerate() -> None:
    gguf_t, mlx_t = _gguf_template(), _mlx_template()
    if gguf_t is None or mlx_t is None:
        raise SystemExit("both LiquidAI/LFM3-1.7B-GGUF and LiquidAI/LFM3-1.7B-MLX-4bit must be in the local cache")
    out = {"_source": (
        "Prompts rendered by the official LFM3-1.7B chat templates for the cases of "
        "tests/providers/test_lfm3_prompt_parity_unit.py, and the inputs AbstractCore hands each lane's "
        "renderer. Templates (read from the local Hugging Face cache, not copied): GGUF embedded template sha256 "
        f"{hashlib.sha256(gguf_t.encode()).hexdigest()}, MLX chat_template.jinja sha256 "
        f"{hashlib.sha256(mlx_t.encode()).hexdigest()}. Regenerate: python "
        "tests/providers/test_lfm3_prompt_parity_unit.py --regenerate"), "cases": {}}
    for case in sorted(CASES):
        mlx_prompt, _ = _mlx_render(case, mlx_t)
        _, mlx_inputs = _mlx_render(case, None)
        out["cases"][case] = {
            "gguf_prompt": _gguf_render(case, gguf_t), "mlx_prompt": mlx_prompt,
            "gguf_inputs": _gguf_inputs(case), "mlx_inputs": mlx_inputs,
        }
        assert out["cases"][case]["gguf_prompt"] == _official(gguf_t, case)
        assert mlx_prompt == _official(mlx_t, case)
    RECORDED_PATH.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {RECORDED_PATH}")


if __name__ == "__main__" and "--regenerate" in sys.argv:
    _regenerate()
