### Added

- **A dedicated oMLX provider** (`providers/omlx_provider.py`, `providers/registry.py`, `providers/README.md`,
  `docs/api-reference.md`). `create_llm("omlx", model=...)` talks to an [oMLX](https://github.com/jundot/omlx)
  server (Apple-silicon MLX, OpenAI-compatible) at `http://localhost:8000/v1` by default; `base_url=` points it
  elsewhere, and `$OMLX_API_KEY` carries the credential when the server requires one. oMLX reads vLLM-style
  top-level `chat_template_kwargs` and `reasoning_effort` request fields, so AbstractCore's thinking controls
  now have a real transport on this provider (the same gate LM Studio uses). Two admin verbs are bound for
  LM Studio parity — `load_model(model_id)` and `unload_model(model_id)` against `/admin/api/models/{id}/load|unload`
  with the same Bearer key — and deliberately nothing more: oMLX ships its own dashboard at `{server}/admin`
  for per-model settings and profiles, and mirroring that fast-moving surface here would create a second
  source of truth that drifts. Before, oMLX was reachable only as a generic `openai-compatible` endpoint
  with no thinking-control transport and no load/unload.
- **Undelivered output is now a machine-readable signal, not a silent empty answer**
  (`providers/base.py`, `core/types.py`). When a non-streaming completion finishes with a plain `stop`,
  no content and no tool calls, but usage arithmetic says the model produced materially more output
  tokens than reasoning tokens (gap > 16), the response now carries
  `metadata["undelivered_output"] = {"output_tokens", "reasoning_tokens", "undelivered_tokens"}` plus a
  warning in `metadata["warnings"]` (the `tool_call_error` precedent): the model generated an answer the
  server's parser dropped — a server-side bug worth reporting, not a transient failure worth retrying.
  Responses truncated by `length`, responses that genuinely stopped after thinking, and responses with
  delivered content or tool calls are not flagged. `GenerateResponse.reasoning_tokens` is a new property
  that normalizes the three provider spellings (top-level `reasoning_tokens`,
  `completion_tokens_details.reasoning_tokens`, `output_tokens_details.reasoning_tokens`) and returns
  `None` — never a fabricated 0 — when the provider reports nothing. Motivated by the Muse Glimmer 1.5 /
  oMLX incident of 2026-12-30, where harmony-format answers on the commentary channel were parsed to
  empty strings and surfaced as blank turns.
- **Four newly released models in the capability registry, three new architectures**
  (`assets/model_capabilities.json`, `assets/architecture_formats.json`). `qwen4-35b-a3b` and the hosted
  `qwen4-max` (architecture `qwen4_moe`: 1M context, vision+video, `reasoning_effort`
  off/low/high/xhigh), `glm-5.4` (architecture `glm_loop`: Z.ai's 754B Loop Transformer, 1M context,
  128K output, `reasoning_effort` low/high/max), and `muse-glimmer-1.5-30b` (architecture `muse_glimmer`:
  Meta Superintelligence Labs' 30B dense vision model, harmony-style template, `reasoning_effort`
  low/medium/high/xhigh). The Muse entry records the server-side parsing trap its tool-channel messages
  set for OpenAI-compatible servers. Detection verified against the existing registry: no new pattern
  steals an existing model's architecture.

### Changed

- **The console rides abstracttui 0.13** (`console-tui/`, crate `abstractcore-console` 0.9.0). Typed
  toasts replace the single-face notice chip: the console's own glyph vocabulary (`✓` success, `✗`
  failure, `?` not-proven, `⟳` in-flight) maps to abstracttui tones with per-tone durations, and the
  footer notice line inks by the same tone. Dirty-form protection now also covers clicking outside a
  modal (abstracttui 0.8 made outside-press close modals; the console routes it through the same
  discard guard as Esc). The `$ABSTRACTTUI_THEME` environment fallback is gone — `--theme` is the one
  way to pick a theme. Headless tests drive engine timers with a synthetic clock instead of sleeping.
