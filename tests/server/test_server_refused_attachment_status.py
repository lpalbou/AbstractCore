"""A request the route or model cannot carry is the caller's 400, not a 500 (LFM3 fix round, 2026-12-01).

The first LFM3 change made Core refuse an attachment it cannot deliver
(`UnsupportedFeatureError`) and, in this round, a file it cannot read (a corrupt PDF, a
binary type with no reader). Through Core's own server those refusals were HTTP 500
`server_error`: a remote caller could not tell them from a server fault, and
AbstractRuntime's remote client retries a 5xx three times. Now: 400,
`invalid_request_error`, the code `unsupported_feature`, the same message. A streaming
request is prepared (the provider's `generate(..., stream=True)` call, where every refusal
is raised) before the response starts: a refusal is a status, an accepted request answers
at once as on 2.41.0 (headers and `response.created` before the first token, Stop cancels
before it); an error raised after the stream opened is an error event with its type and
code. A real server fault stays a 500. No network, no model.
"""
from __future__ import annotations

import base64
import importlib

import pytest
from fastapi.testclient import TestClient

from abstractcore.core.types import GenerateResponse
from abstractcore.exceptions import UnsupportedFeatureError
from tests.provider_stubs import StaticProvider

CORRUPT_PDF = "data:application/pdf;base64," + base64.b64encode(b"%PDF-1.7\nnot a pdf body").decode()


class _Echo(StaticProvider):
    """Answers 'ok'; `refuse` makes it refuse the request the way a route without an audio
    transport does (raised while the request is built, before anything is sent)."""

    refuse = False
    fault = False

    def _generate_internal(self, prompt, messages=None, system_prompt=None, tools=None, media=None, stream=False,
                           response_model=None, execute_tools=None, media_metadata=None, **kwargs):
        if type(self).refuse:
            raise self._media_not_delivered(["clip.wav"], route="this route", cause="it carries no audio")
        if type(self).fault:
            raise RuntimeError("disk on fire")
        if stream:
            return iter([GenerateResponse(content="ok", model=self.model),
                         GenerateResponse(content="", model=self.model, finish_reason="stop")])
        return GenerateResponse(content="ok", model=self.model, finish_reason="stop")


@pytest.fixture
def client(monkeypatch):
    for name in ("ABSTRACTCORE_AUTH_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED", "1")
    core = importlib.import_module("abstractcore.server.app")
    _Echo.refuse = _Echo.fault = False
    monkeypatch.setattr(core, "create_llm", lambda provider, model=None, **kw: _Echo(model or "m"))
    return TestClient(core.app)


def _chat(client, *, stream: bool, content):
    return client.post("/v1/chat/completions", json={
        "model": "lmstudio/m", "stream": stream, "messages": [{"role": "user", "content": content}]})


def _responses(client, *, stream: bool, text: str):
    return client.post("/v1/responses", json={"model": "lmstudio/m", "stream": stream, "input": text})


def _assert_refused(r, code: str, *needles: str):
    assert r.status_code == 400, (r.status_code, r.text[:400])
    assert r.headers["content-type"].startswith("application/json"), r.headers["content-type"]
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error" and err["code"] == code, err
    for needle in needles:
        assert needle in err["message"], err["message"]


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
def test_an_attachment_the_route_cannot_carry_is_a_400(client, stream):
    _Echo.refuse = True
    _assert_refused(_chat(client, stream=stream, content="what is said?"), "unsupported_feature",
                    "clip.wav", "it carries no audio")


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
def test_an_unreadable_document_is_a_400(client, stream):
    content = [{"type": "text", "text": "summarise"}, {"type": "file", "file_url": {"url": CORRUPT_PDF}}]
    _assert_refused(_chat(client, stream=stream, content=content), "unsupported_feature",
                    "Cannot read document file", "Failed to process PDF")


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
def test_the_responses_api_refuses_with_a_400_too(client, stream):
    _Echo.refuse = True
    _assert_refused(_responses(client, stream=stream, text="what is said?"), "unsupported_feature", "clip.wav")


def test_a_server_fault_is_still_a_500(client):
    _Echo.fault = True
    r = _chat(client, stream=False, content="hi")
    assert r.status_code == 500


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
def test_an_accepted_request_still_answers(client, stream):
    r = _chat(client, stream=stream, content="hi")
    assert r.status_code == 200
    assert "ok" in r.text


def test_the_responses_stream_still_opens_with_response_created(client):
    r = _responses(client, stream=True, text="hi")
    assert r.status_code == 200
    events = [line for line in r.text.splitlines() if line.startswith("data: {")]
    assert '"response.created"' in events[0] and "ok" in r.text


def test_refusal_codes_and_the_shared_status_mapping():
    core = importlib.import_module("abstractcore.server.app")
    from abstractcore.media.base import MediaProcessingError

    assert core._provider_exception_status(UnsupportedFeatureError("x")) == 400
    assert core._provider_exception_status(MediaProcessingError("x")) == 400
    assert core._request_refusal_code(MediaProcessingError("x")) == "unsupported_feature"
    assert core._provider_exception_status(RuntimeError("x")) == 500


def test_the_syntax_rewriter_reads_a_json_answer_as_text():
    """H2 on the server: a JSON answer naming no tool of the request is not rewritten as a call."""
    core = importlib.import_module("abstractcore.server.app")
    from abstractcore.tools.syntax_rewriter import SyntaxFormat

    answer = '{"name": "Maria Lopez", "age": 34}'
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]
    for request_tools in (tools, None):
        rewriter = core.create_syntax_rewriter(SyntaxFormat.QWEN3, "lmstudio/qwen/qwen3-4b", request_tools)
        assert rewriter.rewrite_content(answer) == answer
    call = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
    rewritten = core.create_syntax_rewriter(SyntaxFormat.QWEN3, "lmstudio/qwen/qwen3-4b", tools).rewrite_content(call)
    assert "<|tool_call|>" in rewritten


@pytest.mark.parametrize("model", ["lmstudio/mistral-7b-instruct", "lmstudio/some-unknown-model"])
def test_with_no_tools_a_call_shaped_answer_is_not_rewritten_for_json_format_models(model):
    """Review 2nd pass S2: with no tools on the request nothing is a call, also for the families
    whose declared call syntax is a JSON object (and unknown models)."""
    core = importlib.import_module("abstractcore.server.app")
    from abstractcore.tools.syntax_rewriter import SyntaxFormat

    answer = '{"name": "resnet50", "parameters": {"lr": 0.01}}'
    assert core.create_syntax_rewriter(SyntaxFormat.QWEN3, model, None).rewrite_content(answer) == answer


def test_in_process_the_refusal_keeps_its_type_and_is_not_retried():
    """The provider base wrapped an `UnsupportedFeatureError` raised while the request was built
    into `ProviderAPIError("API error: ...")`, which the retry layer retries: the same refusal ran
    up to three times and reached callers (and the server) as a provider fault."""
    calls = []

    class _Counting(_Echo):
        refuse = True

        def _generate_internal(self, *a, **k):
            calls.append(1)
            return super()._generate_internal(*a, **k)

    with pytest.raises(UnsupportedFeatureError, match="it carries no audio"):
        _Counting("m").generate("what is said?")
    assert len(calls) == 1


# --- The stream opens at once; a refusal is a status; a late error is a typed event -------

import asyncio
import json as _json
import logging
import threading
import time as _time

from abstractcore.core.types import GenerateResponse as _GR


def _install(monkeypatch, provider_cls):
    monkeypatch.setenv("ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED", "1")
    for name in ("ABSTRACTCORE_AUTH_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    core = importlib.import_module("abstractcore.server.app")
    monkeypatch.setattr(core, "create_llm", lambda provider, model=None, **kw: provider_cls(model or "m"))
    return core


def _slow_provider(state, first_after=4.0):
    class _Slow(StaticProvider):
        def supports_concurrent_generation(self):
            return True

        def generate(self, prompt="", **kw):
            ev = kw.get("_cancel_event") or kw.get("cancel_event")
            model = self.model

            def gen():
                t0 = _time.time()
                while _time.time() - t0 < first_after:
                    if ev is not None and ev.is_set():
                        state["cancel_seen_after_s"] = _time.time() - t0
                        return
                    _time.sleep(0.02)
                state["first_chunk_after_s"] = _time.time() - t0
                yield _GR(content="ok", model=model)
                for _ in range(200):
                    if ev is not None and ev.is_set():
                        state["cancel_seen_after_first_chunk_s"] = _time.time() - t0
                        return
                    _time.sleep(0.02)
                yield _GR(content="", model=model, finish_reason="stop")

            return gen()

    return _Slow


def _asgi(core, path, *, leave_after=None, leave_after_first_body=False, timeout=8.0):
    """Drive the app at ASGI level; returns (sends with times, error log records)."""
    payload = {"model": "lmstudio/m", "stream": True}
    payload.update({"input": "hi"} if path.endswith("responses") else {"messages": [{"role": "user", "content": "hi"}]})
    body = _json.dumps(payload).encode()
    sent = []

    async def main():
        t0 = _time.time()
        msgs = [{"type": "http.request", "body": body, "more_body": False}]
        got_body = asyncio.Event()

        async def receive():
            if msgs:
                return msgs.pop(0)
            if leave_after_first_body:
                await got_body.wait()
            else:
                await asyncio.sleep(leave_after if leave_after is not None else timeout + 5)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append((_time.time() - t0, message["type"], message.get("status"), message.get("body") or b""))
            if message["type"] == "http.response.body" and message.get("body"):
                got_body.set()

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": path,
                 "raw_path": path.encode(), "query_string": b"", "headers": [(b"content-type", b"application/json"),
                 (b"host", b"t")], "client": ("127.0.0.1", 1), "server": ("t", 80), "scheme": "http", "root_path": ""}
        try:
            await asyncio.wait_for(core.app(scope, receive, send), timeout=timeout)
        except Exception:
            pass
        await asyncio.sleep(0.3)

    asyncio.run(main())
    return sent


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
def test_headers_come_at_once_and_a_stop_before_the_first_token_cancels(monkeypatch, caplog, path):
    """2.41.0 timing: the response starts before the first token (4 s here), a client that leaves
    at 0.5 s cancels the generation within a second, and a Stop is not logged as an error."""
    state = {}
    core = _install(monkeypatch, _slow_provider(state))
    with caplog.at_level(logging.WARNING):
        sent = _asgi(core, path, leave_after=0.5)
    start = next(s for s in sent if s[1] == "http.response.start")
    assert start[2] == 200 and start[0] < 0.3, sent[:2]
    if path.endswith("responses"):
        first_body = next(s for s in sent if s[1] == "http.response.body" and s[3])
        assert b"response.created" in first_body[3] and first_body[0] < 0.3
    assert "cancel_seen_after_s" in state and state["cancel_seen_after_s"] < 1.0, state
    assert "first_chunk_after_s" not in state
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], [r.getMessage() for r in caplog.records]


def test_a_stop_after_the_first_token_cancels(monkeypatch):
    state = {}
    core = _install(monkeypatch, _slow_provider(state, first_after=0.2))
    _asgi(core, "/v1/chat/completions", leave_after_first_body=True)
    assert "first_chunk_after_s" in state and "cancel_seen_after_first_chunk_s" in state, state
    assert state["cancel_seen_after_first_chunk_s"] - state["first_chunk_after_s"] < 1.0


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
def test_an_error_after_the_stream_opened_is_a_typed_event(monkeypatch, path):
    class _LateRefusal(StaticProvider):
        def generate(self, prompt="", **kw):
            model, provider = self.model, self

            def gen():
                yield _GR(content="partial ", model=model)
                raise provider._media_not_delivered(["clip.wav"], route="this route", cause="it carries no audio")

            return gen()

    core = _install(monkeypatch, _LateRefusal)
    r = TestClient(core.app).post(path, json={"model": "lmstudio/m", "stream": True,
                                              **({"input": "hi"} if path.endswith("responses") else
                                                 {"messages": [{"role": "user", "content": "hi"}]})})
    assert r.status_code == 200
    events = [_json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
    errors = [e["error"] for e in events if "error" in e]
    assert errors and errors[0]["type"] == "invalid_request_error" and errors[0]["code"] == "unsupported_feature"
    assert "clip.wav" in errors[0]["message"]


def test_a_late_server_fault_keeps_the_2_41_event():
    core = importlib.import_module("abstractcore.server.app")
    assert core._stream_error_event(RuntimeError("disk on fire")) == {
        "error": {"message": "disk on fire", "type": "server_error"}}
