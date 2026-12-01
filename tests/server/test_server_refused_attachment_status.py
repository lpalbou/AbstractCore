"""A request the route or model cannot carry is the caller's 400, not a 500 (LFM3 fix round, 2026-12-01).

The first LFM3 change made Core refuse an attachment it cannot deliver
(`UnsupportedFeatureError`) and, in this round, a file it cannot read (a corrupt PDF, a
binary type with no reader). Through Core's own server those refusals were HTTP 500
`server_error`: a remote caller could not tell them from a server fault, and
AbstractRuntime's remote client retries a 5xx three times. Now: 400,
`invalid_request_error`, a stable code (`unsupported_feature` / `unreadable_attachment`),
the same message; on a streaming request the status comes before the first byte (the
provider builds its request before the stream starts), never a 200 stream carrying an
error event. A real server fault stays a 500. No network, no model.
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


# --- N1 (re-check 2026-12-01): a Stop before the first token still cancels ---------------

import asyncio
import json as _json
import time as _time

from abstractcore.core.types import GenerateResponse as _GR


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
def test_a_client_leaving_before_the_first_token_cancels_the_generation(monkeypatch, path):
    """The route now waits for the provider's first event before answering (so a refusal is a
    400); while it waits it must watch the connection. On 2.41.0 a client that left after 0.5 s
    cancelled a generation whose first chunk took 3 s at about 0.5 s; without the watch the
    cancel came only after the first chunk."""
    monkeypatch.setenv("ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED", "1")
    for name in ("ABSTRACTCORE_AUTH_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    core = importlib.import_module("abstractcore.server.app")
    state = {}

    class _Slow(StaticProvider):
        def supports_concurrent_generation(self):
            return True

        def generate(self, prompt="", **kw):
            ev = kw.get("_cancel_event") or kw.get("cancel_event")
            model = self.model

            def gen():
                t0 = _time.time()
                while _time.time() - t0 < 3.0:
                    if ev is not None and ev.is_set():
                        state["cancel_seen_after_s"] = _time.time() - t0
                        return
                    _time.sleep(0.02)
                yield _GR(content="ok", model=model)
                yield _GR(content="", model=model, finish_reason="stop")

            return gen()

    monkeypatch.setattr(core, "create_llm", lambda provider, model=None, **kw: _Slow(model or "m"))
    payload = {"model": "lmstudio/m", "stream": True}
    payload.update({"input": "hi"} if path.endswith("responses") else {"messages": [{"role": "user", "content": "hi"}]})
    body = _json.dumps(payload).encode()

    async def main():
        msgs = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            if msgs:
                return msgs.pop(0)
            await asyncio.sleep(0.5)  # the client leaves half a second after sending
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": path,
                 "raw_path": path.encode(), "query_string": b"", "headers": [(b"content-type", b"application/json"),
                 (b"host", b"t")], "client": ("127.0.0.1", 1), "server": ("t", 80), "scheme": "http", "root_path": ""}
        try:
            await asyncio.wait_for(core.app(scope, receive, send), timeout=8)
        except Exception:
            pass
        await asyncio.sleep(0.3)

    asyncio.run(main())
    assert "cancel_seen_after_s" in state and state["cancel_seen_after_s"] < 1.5, state
