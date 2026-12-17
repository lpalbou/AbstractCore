"""GGUF native structured output is constrained by llama.cpp (LFM3 fix round, 2026-12-01).

`_generate_gguf` sent `response_format={"type": "json_schema", "json_schema": {...}}`. llama-cpp-python's
chat handlers build a grammar only for `{"type": "json_object"}`, from its `schema` key
(`llama_chat_format._grammar_for_response_format`, 0.3.38), so the "native" request was an
unconstrained generation and the structured handler re-ran every request on the prompted lane
(measured on LFM3-1.7B: 3 native + 3 prompted generations for 3 requests). No model: the llama
object is a stub that records what it is asked.
"""
from __future__ import annotations

import logging

import pytest
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


class _RecordingLlama:
    chat_format = "chat_template.default"
    metadata = {}

    def __init__(self):
        self.seen = {}

    def __bool__(self):
        return True

    def create_chat_completion(self, **k):
        self.seen.update(k)
        return {"choices": [{"message": {"role": "assistant", "content": '{"name": "Ada", "age": 36}'},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14}}


def _gguf(model: str):
    from abstractcore.architectures import detect_architecture, get_architecture_format, get_model_capabilities
    from abstractcore.providers.huggingface_provider import HuggingFaceProvider
    from abstractcore.tools import UniversalToolHandler

    p = HuggingFaceProvider.__new__(HuggingFaceProvider)
    p.model = model
    p.model_type = "gguf"
    p.logger = logging.getLogger("test")
    p.__dict__["_llm_own"] = _RecordingLlama()
    p.tool_handler = UniversalToolHandler(model)
    p.architecture = detect_architecture(model)
    p.architecture_config = get_architecture_format(p.architecture)
    p.model_capabilities = get_model_capabilities(model)
    p.max_tokens, p.max_output_tokens, p.temperature, p.top_p, p.seed = 8192, 256, 0.0, 1.0, None
    p.max_input_tokens = None
    return p


def test_the_response_format_is_the_shape_llama_cpp_constrains():
    p = _gguf("bartowski/Llama-3.2-3B-Instruct-GGUF")
    p._generate_gguf("Ada is 36. Extract the person.", response_model=Person)
    rf = p.__dict__["_llm_own"].seen["response_format"]
    assert rf == {"type": "json_object", "schema": Person.model_json_schema()}
    chat_format = pytest.importorskip("llama_cpp.llama_chat_format")
    assert chat_format._grammar_for_response_format(rf) is not None
    # the shape sent before: no grammar at all
    assert chat_format._grammar_for_response_format(
        {"type": "json_schema", "json_schema": {"name": "Person", "schema": Person.model_json_schema()}}) is None


# --- N2 (re-check 2026-12-01): a template that opens <think> costs ONE generation ---------

from abstractcore.structured.handler import StructuredOutputHandler

# Ours, a few lines: ChatML turns and a generation prompt that opens a thinking block, as LFM3's template
# does by default (`enable_thinking | default(true)` -> `<think>`). That is all this test needs.
_OPENS_THINKING_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n<think>{% endif %}"
)


class _TemplateLlama(_RecordingLlama):
    """Answers like a grammar-constrained llama.cpp: the JSON from the first token when a
    response_format is given; otherwise a short reasoning closed by the model, then the JSON."""

    def __init__(self, template):
        super().__init__()
        self.metadata = {"tokenizer.chat_template": template} if template else {}
        self.calls = []

    def token_bos(self):
        return 1

    def token_eos(self):
        return 2

    def detokenize(self, toks, special=False):
        return {1: b"<|startoftext|>", 2: b"<|im_end|>"}.get(toks[0], b"")

    def tokenize(self, b, add_bos=False, special=True):
        return [5]

    def create_chat_completion(self, **k):
        self.calls.append(bool(k.get("response_format")))
        content = '{"name": "Ada", "age": 36}' if k.get("response_format") or not self.metadata else \
            'Ada is 36.</think>{"name": "Ada", "age": 36}'
        return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14}}


@pytest.mark.parametrize("model,template,constrained", [
    ("LiquidAI/LFM3-1.7B-GGUF", _OPENS_THINKING_TEMPLATE, False),  # the prompt opens <think>: one prompted generation
    ("bartowski/Llama-3.2-3B-Instruct-GGUF", "", True),  # no thinking block: one constrained generation
])
def test_structured_output_is_one_generation(model, template, constrained):
    if template:
        # Whether the prompt opens a thinking block is read by rendering the template through
        # llama-cpp-python's Jinja2ChatFormatter (the CI's [test] install has no llama-cpp-python).
        pytest.importorskip("llama_cpp")
    p = _gguf(model)
    p.__dict__["_llm_own"] = _TemplateLlama(template)
    out = StructuredOutputHandler().generate_structured(p, "Ada is 36. Extract the person.", Person)
    assert out == Person(name="Ada", age=36)
    assert p.__dict__["_llm_own"].calls == [constrained]


# --- Review 2nd pass S3: the prompted structured request keeps the thinking control ---------


class _ChatLlama(_TemplateLlama):
    """With what the control plane's render needs (token texts)."""

    class _Model:
        @staticmethod
        def token_get_text(token_id):
            return {1: "<|startoftext|>", 2: "<|im_end|>"}[token_id]

    _model = _Model()


def test_a_structured_request_behind_a_thinking_template_can_switch_thinking_off():
    """LFM3 GGUF: the structured request takes the prompted lane (the template opens <think>), an ordinary
    text request, so `thinking="off"` is honoured on it like on any other (it was declined because a
    structured request used to mean llama.cpp's constrained output, and LFM3 then reasoned ~4 s first)."""
    pytest.importorskip("llama_cpp")
    p = _gguf("LiquidAI/LFM3-1.7B-GGUF")
    p.__dict__["_llm_own"] = _ChatLlama(_OPENS_THINKING_TEMPLATE)
    assert p.gguf_constrained_output_lands_in_thinking() is True
    new_kwargs, handling = p._apply_provider_thinking_kwargs(
        enabled=False, level=None, kwargs={}, request_shape={"has_response_model": True})
    assert handling.handled_enable_disable is True and new_kwargs.get("_acore_gguf_enable_thinking") is False
    # A template whose prompt opens no thinking block keeps the constrained lane, where the switch has no
    # transport: declined, as before.
    q = _gguf("bartowski/Llama-3.2-3B-Instruct-GGUF")
    _, handling = q._apply_provider_thinking_kwargs(
        enabled=False, level=None, kwargs={}, request_shape={"has_response_model": True})
    assert handling.handled_enable_disable is False
