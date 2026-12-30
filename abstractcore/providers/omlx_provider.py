"""oMLX provider: Apple-silicon MLX serving with continuous batching and
tiered KV caching (https://github.com/jundot/omlx).

oMLX exposes an OpenAI-compatible inference API (`/v1/chat/completions`,
`/v1/completions`, `/v1/embeddings`, `/v1/models`, …) plus an admin REST API
under `/admin/api/` (settings, model load/unload, downloads, quantization,
benchmarks). This provider subclasses `OpenAICompatibleProvider` and binds
ONLY the stable surfaces:

- inference over `/v1` with full thinking-control transport: oMLX reads
  top-level `chat_template_kwargs`, `enable_thinking` and `reasoning_effort`
  request fields (omlx/api/openai_models.py, read 2026-12-30), exactly the
  fields the shared `_mutate_payload` passthrough already sends;
- `load_model` / `unload_model` via the admin API — the same two verbs the
  LM Studio provider exposes, used by hosts that manage residency.

DELIBERATELY NOT BOUND (adversarial review, 2026-12-30): the rest of the
admin surface — global settings, per-model sampling/profiles, oQ
quantization, benchmarks, HF downloads. oMLX ships its own admin dashboard,
menu-bar app and CLI for those; mirroring a fast-moving third-party settings
surface here would create a second source of truth that drifts. Deep
administration belongs in oMLX's own UI at `{server}/admin`.

Authentication: `api_key=` (or `$OMLX_API_KEY`, oMLX's own convention — a
credential, so the env var is legitimate). The inference API accepts sub
keys; the admin API wants the main key (load also accepts sub keys). A
loopback server with authentication disabled needs no key at all.

Configuration travels as parameters: `base_url=` or a configured provider
profile — there is deliberately NO OMLX_BASE_URL environment variable.
"""

from typing import Any, Dict, List, Optional
from urllib.parse import quote

from .openai_compatible_provider import OpenAICompatibleProvider


class OMLXProvider(OpenAICompatibleProvider):
    """oMLX local server provider (Apple silicon, MLX runtime)."""

    PROVIDER_ID = "omlx"
    PROVIDER_DISPLAY_NAME = "oMLX"
    API_KEY_ENV_VAR = "OMLX_API_KEY"
    DEFAULT_BASE_URL = "http://localhost:8000/v1"

    # oMLX reads top-level `chat_template_kwargs` (and normalizes a top-level
    # `enable_thinking` into it server-side), so the asset-driven thinking
    # controls have a real transport here.
    supports_chat_template_kwargs = True

    def __init__(
        self,
        # oMLX serves models by directory name or alias; downloads made from
        # its dashboard keep the Hugging Face repo name.
        model: str = "mlx-community/Qwen3-4B-4bit",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(model=model, base_url=base_url, api_key=api_key, **kwargs)

    # ------------------------------------------------------------------
    # Admin API: residency verbs only (LM Studio parity)
    # ------------------------------------------------------------------

    def _admin_root_url(self) -> str:
        """The server root (admin API lives beside `/v1`, not under it)."""
        base = (self.base_url or self.DEFAULT_BASE_URL).rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return base

    def _admin_model_action(self, model_name: str, action: str) -> Dict[str, Any]:
        target = (model_name or self.model or "").strip()
        if not target:
            raise ValueError(f"omlx {action}: no model named")
        url = f"{self._admin_root_url()}/admin/api/models/{quote(target, safe='')}/{action}"
        response = self.client.post(url, json={}, headers=self._get_headers())
        self._raise_for_status(response, request_url=url)
        try:
            data = response.json()
        except Exception:
            data = {}
        return data if isinstance(data, dict) else {}

    def load_model(self, model_name: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        """Load a model into memory (`POST /admin/api/models/{id}/load`).

        Accepts sub keys as well as the main key, per oMLX's admin API.
        """
        return self._admin_model_action(model_name or self.model, "load")

    def unload_model(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Unload a model (`POST /admin/api/models/{id}/unload`; main key only)."""
        return self._admin_model_action(model_name or self.model, "unload")

    # ------------------------------------------------------------------

    def get_capabilities(self) -> List[str]:
        return ["streaming", "chat", "tools", "structured_output", "embeddings", "apple_silicon"]
