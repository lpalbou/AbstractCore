"""oMLX provider: the scoped binding (adversarial review, 2026-12-30).

Pins:
- registry + factory resolution under the name "omlx", with the documented
  defaults (http://localhost:8000/v1, $OMLX_API_KEY for the credential, NO
  base-url environment variable — configuration travels as parameters);
- the wire shape oMLX actually reads (omlx/api/openai_models.py):
  top-level `chat_template_kwargs` and `reasoning_effort` request fields;
- the two admin verbs bound on purpose (`load_model`/`unload_model` →
  `/admin/api/models/{id}/load|unload`, Bearer-authenticated, model id
  URL-encoded) — and nothing else of the admin surface.
"""

from __future__ import annotations

import pytest

from abstractcore.core.retry import RetryConfig
from abstractcore.providers.omlx_provider import OMLXProvider


class _Resp:
    def __init__(self, body):
        self.status_code = 200
        self._body = dict(body)
        self.text = ""

    def json(self):
        return dict(self._body)

    def read(self):
        return b""


_ANSWER_BODY = {
    "choices": [{"message": {"content": "hello from omlx"}, "finish_reason": "stop"}],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "total_tokens": 30,
        "completion_tokens_details": {"reasoning_tokens": 5},
    },
}


class _RecordingClient:
    """Records every POST (url, json, headers) and answers a scripted body."""

    def __init__(self, body=_ANSWER_BODY):
        self.posts = []
        self._body = body

    def post(self, url, json=None, headers=None):  # noqa: A002 - httpx signature
        self.posts.append({"url": url, "json": json, "headers": headers})
        return _Resp(self._body)


def _provider(**kwargs) -> OMLXProvider:
    provider = OMLXProvider(
        model="mlx-community/Qwen3-4B-4bit",
        validate_model=False,
        retry_config=RetryConfig(max_attempts=1, initial_delay=0.0, use_jitter=False),
        **kwargs,
    )
    provider.client = _RecordingClient()
    return provider


def test_registry_resolves_omlx_with_documented_defaults():
    from abstractcore.providers.registry import get_provider_registry

    registry = get_provider_registry()
    info = registry.get_provider_info("omlx")
    assert info.display_name == "oMLX"
    assert info.local_provider is True

    cls = registry.get_provider_class("omlx")
    assert cls is OMLXProvider
    assert cls.DEFAULT_BASE_URL == "http://localhost:8000/v1"
    assert cls.API_KEY_ENV_VAR == "OMLX_API_KEY"
    # Configuration travels as parameters: no base-url env knob.
    assert getattr(cls, "BASE_URL_ENV_VAR", None) in (None, "OPENAI_BASE_URL")


def test_chat_template_kwargs_and_reasoning_effort_reach_the_top_level():
    provider = _provider()

    provider.generate(
        prompt="think",
        chat_template_kwargs={"enable_thinking": True},
        reasoning_effort="high",
    )

    sent = provider.client.posts[-1]["json"]
    # The fields oMLX's ChatCompletionRequest reads, at the TOP level —
    # a nested extra_body would reach the server literally and be ignored.
    assert sent["chat_template_kwargs"] == {"enable_thinking": True}
    assert sent["reasoning_effort"] == "high"
    assert "extra_body" not in sent


def test_load_and_unload_hit_the_admin_api_with_auth_and_encoding():
    provider = _provider(api_key="main-key-123")

    provider.load_model("mlx-community/Qwen3-4B-4bit")
    provider.unload_model("mlx-community/Qwen3-4B-4bit")

    load, unload = provider.client.posts[-2], provider.client.posts[-1]
    # Admin API lives beside /v1, never under it; the model id is one
    # path segment (slash encoded).
    assert load["url"] == (
        "http://localhost:8000/admin/api/models/"
        "mlx-community%2FQwen3-4B-4bit/load"
    )
    assert unload["url"].endswith("/unload")
    assert "/v1/" not in load["url"]
    auth = (load["headers"] or {}).get("Authorization", "")
    assert auth == "Bearer main-key-123"


def test_admin_verbs_refuse_without_a_model_name():
    provider = _provider()
    provider.model = ""

    with pytest.raises(ValueError, match="no model named"):
        provider.load_model("")
