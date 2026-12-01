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


# --- Streams: 2.41.0 behaviour on a free and on a busy shared model; typed refusal event ------
# Deterministic (ADR 0050 rule 6): the stub providers and the busy model wait on events the test
# controls, and the tests assert ORDER (headers while the provider is still blocked, the cancel seen
# while it is still blocked, only then released). Waits are bounded by `patient(20)` only to turn a
# hang into a failure. The latencies are reported by `timing_budget`, asserted under
# ABSTRACTCORE_TIMING_STRICT=1 only.

import asyncio
import json as _json
import logging
import threading
import time as _time

from abstractcore.core.types import GenerateResponse as _GR
from tests.timing import patient, timing_budget

LIMIT = patient(20.0)
PATHS = ["/v1/chat/completions", "/v1/responses"]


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


class _Gate:
    """What a gated stub provider reports, and the event that releases its first token."""

    def __init__(self):
        self.entered = threading.Event()       # the provider is producing (blocked before its first token)
        self.release = threading.Event()       # set by the test: produce the first token
        self.cancelled = threading.Event()     # the provider saw the route's cancel event
        self.first_token = threading.Event()   # the first token was produced
        self.cancel_event = None


def _gated_provider(gate: _Gate, *, then_block: bool = False):
    """A concurrent provider (the route gives it a cancel event) whose first token waits for
    `gate.release`; with `then_block`, it yields one token at once and then waits."""

    class _Gated(StaticProvider):
        def supports_concurrent_generation(self):
            return True

        def generate(self, prompt="", **kw):
            ev = kw.get("_cancel_event") or kw.get("cancel_event")
            gate.cancel_event = ev
            model = self.model

            def wait_release_or_cancel() -> bool:
                while not gate.release.is_set():
                    if ev is not None and ev.wait(0.01):
                        gate.cancelled.set()
                        return False
                return True

            def gen():
                gate.entered.set()
                if then_block:
                    gate.first_token.set()
                    yield _GR(content="ok", model=model)
                if not wait_release_or_cancel():
                    return
                if not then_block:
                    gate.first_token.set()
                    yield _GR(content="ok", model=model)
                yield _GR(content="", model=model, finish_reason="stop")

            return gen()

    return _Gated


def _shared_busy_model(state):
    """A provider instance lent to the route (the gateway's case) whose calls go through the real
    `_InstanceGenerationWorker` of the Hugging Face provider; `_hold(worker)` makes another run hold it."""
    from abstractcore.providers.huggingface_provider import _InstanceGenerationWorker

    worker = _InstanceGenerationWorker("test-busy-model")

    class _Shared(StaticProvider):
        def generate(self, prompt="", **kw):
            model = self.model
            state.setdefault("cancel_events", []).append(kw.get("cancel_event"))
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


def _hold(worker):
    """Another run holds the shared model until the returned event is set."""
    released, holding = threading.Event(), threading.Event()

    def run():
        holding.set()
        released.wait(LIMIT)

    thread = threading.Thread(target=lambda: worker.run(run), daemon=True)
    thread.start()
    assert holding.wait(LIMIT)
    return released, thread


def _drained(worker):
    """Every call queued on the worker before this one has been handled (the worker is FIFO)."""
    worker.run(lambda: None)


def _body(path, model):
    payload = {"model": f"huggingface/{model}", "stream": True}
    payload.update({"input": "hi"} if path.endswith("responses") else {"messages": [{"role": "user", "content": "hi"}]})
    return _json.dumps(payload).encode()


class _Client:
    """An ASGI client driven by the test: it leaves (http.disconnect) when `leave` is set."""

    def __init__(self, core, path, model="m"):
        self.core, self.path, self.model = core, path, model
        self.t0 = _time.monotonic()
        self.started = asyncio.Event()
        self.created = asyncio.Event()
        self.got_body = asyncio.Event()
        self.leave = asyncio.Event()
        self.started_after = None
        self.events = []

    async def receive(self):
        if not hasattr(self, "_sent_body"):
            self._sent_body = True
            return {"type": "http.request", "body": _body(self.path, self.model), "more_body": False}
        await self.leave.wait()
        return {"type": "http.disconnect"}

    async def send(self, message):
        if message["type"] == "http.response.start":
            self.started_after = _time.monotonic() - self.t0
            self.status = message.get("status")
            self.started.set()
        elif message["type"] == "http.response.body":
            body = message.get("body") or b""
            for line in body.decode(errors="replace").splitlines():
                if line.startswith("data: {"):
                    self.events.append(_json.loads(line[6:]))
            if b"response.created" in body:
                self.created.set()
            if body and b"response.created" not in body:
                self.got_body.set()

    def run(self):
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                 "path": self.path, "raw_path": self.path.encode(), "query_string": b"",
                 "headers": [(b"content-type", b"application/json"), (b"host", b"t")],
                 "client": ("127.0.0.1", 1), "server": ("t", 80), "scheme": "http", "root_path": ""}
        return asyncio.ensure_future(self.core.app(scope, self.receive, self.send))


async def _until(event: "asyncio.Event", what: str):
    try:
        await asyncio.wait_for(event.wait(), LIMIT)
    except asyncio.TimeoutError:
        raise AssertionError(f"never happened: {what}") from None


async def _until_thread(event: threading.Event, what: str):
    if not await asyncio.to_thread(event.wait, LIMIT):
        raise AssertionError(f"never happened: {what}")


async def _finish(task):
    try:
        await asyncio.wait_for(task, LIMIT)
    except Exception:
        pass


# Group 1: a free model ------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_free_model_answers_before_the_first_token_and_a_stop_then_cancels(monkeypatch, caplog, path):
    gate = _Gate()
    core = _install(monkeypatch, _gated_provider(gate))

    async def main():
        client = _Client(core, path)
        task = client.run()
        await _until(client.started, "response headers")
        if path.endswith("responses"):
            await _until(client.created, "response.created")
        assert client.status == 200 and not gate.first_token.is_set()  # answered while the provider waits
        timing_budget(client.started_after, 0.3, "stream headers, first token pending")
        await _until_thread(gate.entered, "the provider started")
        t_leave = _time.monotonic()
        client.leave.set()
        await _until_thread(gate.cancelled, "the provider saw the cancel")
        assert not gate.release.is_set() and not gate.first_token.is_set()  # cancelled while still blocked
        timing_budget(_time.monotonic() - t_leave, 1.0, "stop before the first token: cancel seen")
        gate.release.set()
        await _finish(task)

    with caplog.at_level(logging.WARNING):
        asyncio.run(main())
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], [r.getMessage() for r in caplog.records]


def test_free_model_stop_after_the_first_token_cancels(monkeypatch):
    gate = _Gate()
    core = _install(monkeypatch, _gated_provider(gate, then_block=True))

    async def main():
        client = _Client(core, "/v1/chat/completions")
        task = client.run()
        await _until(client.got_body, "the first token")
        client.leave.set()
        await _until_thread(gate.cancelled, "the provider saw the cancel")
        assert not gate.release.is_set()
        gate.release.set()
        await _finish(task)

    asyncio.run(main())


# Group 2: a busy shared model (another run holds it) ------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_busy_model_answers_at_once_and_a_stop_during_the_wait_never_generates(monkeypatch, caplog, path):
    state = {}
    shared, worker = _shared_busy_model(state)
    core = _install(monkeypatch, _gated_provider(_Gate()), resident=shared)
    released, holder = _hold(worker)

    async def main():
        client = _Client(core, path, model="busy")
        task = client.run()
        await _until(client.started, "response headers while the model is held")
        if path.endswith("responses"):
            await _until(client.created, "response.created while the model is held")
        assert client.status == 200 and not released.is_set()
        timing_budget(client.started_after, 0.3, "stream headers, shared model busy")
        await _until_thread(_wait_for_cancel_event(state), "the route handed the provider a cancel event")
        client.leave.set()
        await _until_thread(state["cancel_events"][0], "the cancel event set by the Stop")
        assert not released.is_set()  # seen while the model is still held
        released.set()
        await _finish(task)

    with caplog.at_level(logging.WARNING):
        asyncio.run(main())
        holder.join(LIMIT)
        _drained(worker)
    assert state.get("generations", 0) == 0, state  # the queued request never generated
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], [r.getMessage() for r in caplog.records]


def _wait_for_cancel_event(state) -> threading.Event:
    """Set once the provider was called with its cancel event (the call happens on the stream's thread)."""
    seen = threading.Event()

    def poll():
        while not state.get("cancel_events"):
            if seen.wait(0.01):
                return
        seen.set()

    threading.Thread(target=poll, daemon=True).start()
    return seen


def test_busy_model_queue_does_not_starve_a_stream_to_a_free_model(monkeypatch):
    """30 streamed requests wait for the held shared model; an unrelated stream to a free model gets
    its first token while the model is still held (no shared pool thread is parked per waiter)."""
    state = {}
    shared, worker = _shared_busy_model(state)
    free_gate = _Gate()
    free_gate.release.set()  # the free model answers at once
    core = _install(monkeypatch, _gated_provider(free_gate), resident=shared)
    released, holder = _hold(worker)

    async def main():
        waiting = [_Client(core, "/v1/chat/completions", model="busy") for _ in range(30)]
        tasks = [c.run() for c in waiting]
        for c in waiting:
            await _until(c.started, "a queued stream answered")
        free = _Client(core, "/v1/chat/completions", model="free")
        t0 = _time.monotonic()
        free_task = free.run()
        await _until(free.got_body, "the free model's first token while the shared model is held")
        assert not released.is_set()
        timing_budget(_time.monotonic() - t0, 0.5, "free stream first token, 30 queued on a busy model")
        await _finish(free_task)
        for c in waiting:
            c.leave.set()
        released.set()
        for t in tasks:
            await _finish(t)

    asyncio.run(main())
    holder.join(LIMIT)


# Group 3: a refusal is reported at once, typed, never delayed by a busy model -----------------


@pytest.mark.parametrize("path", PATHS)
def test_a_refused_stream_is_a_typed_first_error_while_the_model_is_held(monkeypatch, path):
    state = {}
    shared, worker = _shared_busy_model(state)
    original = type(shared).generate
    monkeypatch.setattr(type(shared), "generate", lambda self, prompt="", **kw: original(self, prompt, refuse=True, **kw))
    core = _install(monkeypatch, _gated_provider(_Gate()), resident=shared)
    released, holder = _hold(worker)

    async def main():
        client = _Client(core, path, model="busy")
        task = client.run()
        await _finish(task)  # the stream ends on its error event
        errors = [e["error"] for e in client.events if "error" in e]
        assert errors and not released.is_set()  # reported while the model is still held
        err = errors[0]
        assert err["type"] == "invalid_request_error" and err["code"] == "unsupported_feature"
        assert "clip.wav" in err["message"]
        timing_budget(client.started_after, 0.3, "refused stream answered, shared model busy")

    asyncio.run(main())
    released.set()
    holder.join(LIMIT)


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
