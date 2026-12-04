# 1371 — A registered backend states what an explicit download of a declared model fetches

> Type: feature
> Created: 2026-12-03
> Priority: normal
> Labels: materializer, downloads, capabilities, plugins, music
> Links: `abstractcore/config/model_materializer.py` (`_download`, `_music_download_tool`, `_probe_music_backend`), `abstractcore/capabilities/registry.py` (`declare_models`, `declared_models`), AbstractMusic `abstractmusic/runtimes/minimax_music3/weights.py` (`resolve_snapshot`), `contract.SNAPSHOT_ALLOW_PATTERNS`

## Summary

`abstractcore models download <provider> <model>` fetches a whole Hugging Face repository for the music
backends it has a row for (`supported_providers()`: `acestep`, `stable-audio`, `stable-audio-3`). For any other
registered music backend it refuses and points at the plugin's own command. That refusal is correct for
MiniMax-Music3: `MiniMaxAI/MiniMax-Music3` is fetched in part by design (only the component folders its runtimes
read, `SNAPSHOT_ALLOW_PATTERNS`), and a whole-repository download would fetch far more than 28.6 GB. The
`AbstractFramework/minimax-music3-8bit` and `-4bit` packages, on the other hand, are whole repositories. AbstractCore
cannot tell these cases apart, because nothing a plugin registers says what a download of a model fetches.

## Decision

Proposed: a registered backend states, per declared model, what an EXPLICIT download fetches, next to its static
model declaration (`declare_models`), for example a mapping `{model_id: {"repo_id": ..., "allow_patterns": [...] | None,
"revision": ... | None}}` given at registration. The materializer then downloads a declared model of a local backend
with `huggingface_hub.snapshot_download(repo_id, allow_patterns=..., revision=...)` (its existing progress, disk
pre-check and cancel machinery), and refuses, as today, a model whose backend states nothing. Nothing is ever
downloaded unasked; no backend or model name is hard-coded in AbstractCore. AbstractMusic would state:
`AbstractFramework/minimax-music3-8bit` and `-4bit` as whole repositories, `MiniMaxAI/MiniMax-Music3` with its
`allow_patterns`.

## Success criteria

- `abstractcore models download minimax-music3 MiniMaxAI/MiniMax-Music3` fetches exactly the plugin's allow patterns
  (a dry run shows them), and a package id fetches its whole repository.
- A backend that states no download plan is still refused with the plugin's own instruction.
- The weights probe keeps the plugin's own judgement (`cached_models`) of whether a partial snapshot is usable.
- No AbstractCore release is needed for a plugin to add a model with its download plan.

## Receipts

- Materializer refusal for `minimax-music3` and the generic "no whole-repository row" rule: this worktree,
  branch `music-stack/backend-selection` (2026-12-02/03).
- Implemented (2026-12-03, branch `fix/music-exposure`; reworked after review pass 6): downloads are part of
  `CapabilityRegistry.declare_models` (`{model_id: None | {"download": {...}}}`, read back in `declared_models`),
  repo ids checked with huggingface_hub's validator, `requires` for other repositories, ownership by the registering
  plugin, one job per backend and declared model; the materializer's plan path (`_download`, `_download_plan_parts`,
  `_download_huggingface(download_plan=)`), the plugin's verdict after the download (`_music_plan_outcome`);
  AbstractMusic `abstractcore_plugin.declared_model_downloads()`. Tests: `tests/test_capabilities_registry_backend_selection.py`,
  `tests/test_music_backend_selection_abstractmusic.py`. Move to completed when released.
