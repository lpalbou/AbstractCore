"""A request the route or model cannot carry is the caller's 400, not a 500 (LFM3 fix round, 2026-12-01).

The first LFM3 change made Core refuse an attachment it cannot deliver
(`UnsupportedFeatureError`) and, in this round, a file it cannot read (a corrupt PDF, a
binary type with no reader). Through Core's own server those refusals were HTTP 500
`server_error`: a remote caller could not tell them from a server fault, and
AbstractRuntime's remote client retries a 5xx three times. Now: 400,
`invalid_request_error`, the code `unsupported_feature`, the same message. A streaming
request keeps the 2.41.0 stream path (the response opens at once, the provider is called on
the stream's own thread, where a shared busy model is waited for): its refusal is the
stream's first event, typed `invalid_request_error` / `unsupported_feature`, and Core's own
OpenAI-compatible provider raises the same `UnsupportedFeatureError` for that event as for
the 400. A real server fault stays a 500. No network, no model.
"""
from __future__ import annotations

import base64
import json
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
    if r.headers["content-type"].startswith("text/event-stream"):
        # A streamed request: 2.41.0's stream path, the refusal is its typed first error event.
        assert r.status_code == 200
        events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
        errors = [e["error"] for e in events if "error" in e]
        assert errors and errors[0]["type"] == "invalid_request_error" and errors[0]["code"] == code, events
        for needle in needles:
            assert needle in errors[0]["message"], errors[0]["message"]
        return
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


# --- Streams: 2.41.0 timing on a free and on a busy shared model; typed refusal event -------

import asyncio
import json as _json
import logging
import threading
import time as _time

from abstractcore.core.types import GenerateResponse as _GR


def _install(monkeypatch, provider_cls, *, resident=None):
    monkeypatch.setenv("ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED", "1")
    for name in ("ABSTRACTCORE_AUTH_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    core = importlib.import_module("abstractcore.server.app")
    monkeypatch.setattr(core, "create_llm", lambda provider, model=None, **kw: provider_cls(model or "m"))
    if resident is not None:
        monkeypatch.setattr(core, "_resident_provider_for_request",
                            lambda provider, model, kw: resident if model == "busy" else None)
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


def _shared_busy_model(state):
    """A provider instance lent to the route (the gateway's case) whose model another run holds:
    its calls go through the real `_InstanceGenerationWorker` of the Hugging Face provider."""
    from abstractcore.providers.huggingface_provider import _InstanceGenerationWorker

    worker = _InstanceGenerationWorker("test-busy-model")

    class _Shared(StaticProvider):
        def generate(self, prompt="", **kw):
            model = self.model
            if kw.get("refuse"):
                raise self._media_not_delivered(["clip.wav"], route="this route", cause="it carries no audio")

            def call():
                state["generations"] = state.get("generations", 0) + 1

                def gen():
                    yield _GR(content="x", model=model)
                    yield _GR(content="", model=model, finish_reason="stop")

                return gen()

            return worker.stream(call, cancel_event=kw.get("cancel_event"))

    return _Shared("busy"), worker


def _body(path, model):
    payload = {"model": f"huggingface/{model}", "stream": True}
    payload.update({"input": "hi"} if path.endswith("responses") else {"messages": [{"role": "user", "content": "hi"}]})
    return _json.dumps(payload).encode()


def _asgi(core, path, *, model="m", leave_after=None, leave_after_first_body=False, timeout=8.0):
    """Drive the app at ASGI level: [(t, type, status, body)]."""
    body = _body(path, model)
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


def _start(sent):
    return next(s for s in sent if s[1] == "http.response.start")


PATHS = ["/v1/chat/completions", "/v1/responses"]


# Group 1: a free model ------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_free_model_headers_at_once_and_stop_before_the_first_token_cancels(monkeypatch, caplog, path):
    state = {}
    core = _install(monkeypatch, _slow_provider(state))
    with caplog.at_level(logging.WARNING):
        sent = _asgi(core, path, leave_after=0.5)
    start = _start(sent)
    assert start[2] == 200 and start[0] < 0.3, sent[:2]
    if path.endswith("responses"):
        first_body = next(s for s in sent if s[1] == "http.response.body" and s[3])
        assert b"response.created" in first_body[3] and first_body[0] < 0.3
    assert "cancel_seen_after_s" in state and state["cancel_seen_after_s"] < 1.0, state
    assert "first_chunk_after_s" not in state
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], [r.getMessage() for r in caplog.records]


def test_free_model_stop_after_the_first_token_cancels(monkeypatch):
    state = {}
    core = _install(monkeypatch, _slow_provider(state, first_after=0.2))
    _asgi(core, "/v1/chat/completions", leave_after_first_body=True)
    assert "first_chunk_after_s" in state and "cancel_seen_after_first_chunk_s" in state, state
    assert state["cancel_seen_after_first_chunk_s"] - state["first_chunk_after_s"] < 1.0


# Group 2: a busy shared model (another run holds it for 4 s) ---------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_busy_model_headers_at_once_and_a_stop_during_the_wait_never_generates(monkeypatch, path):
    state = {}
    shared, worker = _shared_busy_model(state)
    core = _install(monkeypatch, _slow_provider({}), resident=shared)
    holder = threading.Thread(target=lambda: worker.run(lambda: _time.sleep(4.0)), daemon=True)
    holder.start()
    _time.sleep(0.1)
    sent = _asgi(core, path, model="busy", leave_after=0.5)
    start = _start(sent)
    assert start[2] == 200 and start[0] < 0.3, sent[:2]
    if path.endswith("responses"):
        first_body = next(s for s in sent if s[1] == "http.response.body" and s[3])
        assert b"response.created" in first_body[3] and first_body[0] < 0.3
    holder.join(timeout=6)
    _time.sleep(0.3)  # the queued call reaches the worker once the holder is done
    assert state.get("generations", 0) == 0, state


def test_busy_model_queue_does_not_starve_a_stream_to_a_free_model(monkeypatch):
    """30 streamed requests wait for the busy shared model; an unrelated stream to a free model gets
    its first token within 0.5 s (no shared pool thread is parked per waiting request)."""
    state = {}
    shared, worker = _shared_busy_model(state)

    class _Free(StaticProvider):
        def supports_concurrent_generation(self):
            return True

        def generate(self, prompt="", **kw):
            model = self.model

            def gen():
                for i in range(5):
                    _time.sleep(0.05)
                    yield _GR(content=f"t{i} ", model=model)
                yield _GR(content="", model=model, finish_reason="stop")

            return gen()

    core = _install(monkeypatch, _Free, resident=shared)
    holder = threading.Thread(target=lambda: worker.run(lambda: _time.sleep(4.0)), daemon=True)
    holder.start()
    _time.sleep(0.1)
    result = {}

    async def main():
        loop_t0 = _time.time()

        def scope(path):
            return {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                    "path": path, "raw_path": path.encode(), "query_string": b"",
                    "headers": [(b"content-type", b"application/json"), (b"host", b"t")],
                    "client": ("127.0.0.1", 1), "server": ("t", 80), "scheme": "http", "root_path": ""}

        def client(model, record=None):
            msgs = [{"type": "http.request", "body": _body("/v1/chat/completions", model), "more_body": False}]

            async def receive():
                if msgs:
                    return msgs.pop(0)
                await asyncio.sleep(30)
                return {"type": "http.disconnect"}

            async def send(message):
                if record is not None and message["type"] == "http.response.body" and b'"t0' in (message.get("body") or b""):
                    record.setdefault("first_token_s", _time.time() - record["t0"])

            return core.app(scope("/v1/chat/completions"), receive, send)

        waiting = [asyncio.ensure_future(client("busy")) for _ in range(30)]
        await asyncio.sleep(0.3)
        result["t0"] = _time.time()
        free = asyncio.ensure_future(client("free", result))
        await asyncio.wait_for(free, timeout=8)
        for w in waiting:
            w.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)

    asyncio.run(main())
    holder.join(timeout=6)
    assert result.get("first_token_s") is not None and result["first_token_s"] < 0.5, result


# Group 3: a refusal is reported at once, typed, never delayed by a busy model -----------------


@pytest.mark.parametrize("path", PATHS)
def test_a_refused_stream_is_a_typed_first_error_at_once_even_with_a_busy_model(monkeypatch, path):
    state = {}
    shared, worker = _shared_busy_model(state)
    original = type(shared).generate
    monkeypatch.setattr(type(shared), "generate", lambda self, prompt="", **kw: original(self, prompt, refuse=True, **kw))
    core = _install(monkeypatch, _slow_provider({}), resident=shared)
    holder = threading.Thread(target=lambda: worker.run(lambda: _time.sleep(4.0)), daemon=True)
    holder.start()
    _time.sleep(0.1)
    sent = _asgi(core, path, model="busy", timeout=3.0)
    events = [(t, _json.loads(line[6:])) for t, kind, _, body in sent if kind == "http.response.body"
              for line in body.decode().splitlines() if line.startswith("data: {")]
    errors = [(t, e["error"]) for t, e in events if "error" in e]
    assert errors, events
    t, err = errors[0]
    assert t < 0.3 and err["type"] == "invalid_request_error" and err["code"] == "unsupported_feature"
    assert "clip.wav" in err["message"]
    holder.join(timeout=6)


def test_cores_own_provider_raises_the_same_refusal_for_the_event_and_the_400(monkeypatch):
    """AbstractCore's OpenAI-compatible provider pointed at an AbstractCore server: the streamed
    refusal event and the non-streamed 400 both raise `UnsupportedFeatureError`, called once (not
    retried)."""
    calls = []

    class _Refusing(_Echo):
        refuse = True

        def _generate_internal(self, *a, **k):
            calls.append(1)
            return super()._generate_internal(*a, **k)

    core = _install(monkeypatch, _Refusing)
    from abstractcore.providers.openai_compatible_provider import OpenAICompatibleProvider

    p = OpenAICompatibleProvider(model="lmstudio/m", base_url="http://127.0.0.1:9/v1")
    p.base_url = "http://testserver/v1"
    p.client = TestClient(core.app)  # the server in process, no socket
    with pytest.raises(UnsupportedFeatureError, match="it carries no audio"):
        p.generate("what is said?")
    assert len(calls) == 1
    calls.clear()
    with pytest.raises(UnsupportedFeatureError, match="it carries no audio"):
        for _ in p.generate("what is said?", stream=True):
            pass
    assert len(calls) == 1


@pytest.mark.parametrize("error,expected", [
    ({"message": "m", "type": "invalid_request_error", "code": "unsupported_feature"}, "UnsupportedFeatureError"),
    ({"message": "m", "type": "invalid_request_error", "code": "invalid_request"}, "InvalidRequestError"),
    ({"message": "m", "type": "invalid_request_error", "code": "context_length_exceeded"}, "ProviderAPIError"),
    ({"message": "m", "type": "invalid_request_error"}, "ProviderAPIError"),
    ({"message": "m", "type": "server_error"}, "ProviderAPIError"),
], ids=["core-unsupported", "core-invalid", "other-code", "no-code", "server-error"])
def test_only_cores_own_codes_change_how_a_stream_error_event_is_raised(error, expected):
    """Review 4th pass U1: another server's event typed `invalid_request_error` (another code, or none)
    is handled as on 2.41.0 (a retried `ProviderAPIError`); only AbstractCore's two codes are typed."""
    from abstractcore.providers.openai_compatible_provider import OpenAICompatibleProvider

    p = OpenAICompatibleProvider(model="m", base_url="http://127.0.0.1:9/v1")
    with pytest.raises(Exception) as e:
        p._raise_on_stream_error_event({"error": error})
    assert type(e.value).__name__ == expected


@pytest.mark.parametrize("path", PATHS)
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


def test_a_late_server_fault_keeps_the_2_41_event():
    core = importlib.import_module("abstractcore.server.app")
    assert core._stream_error_event(RuntimeError("disk on fire")) == {
        "error": {"message": "disk on fire", "type": "server_error"}}
