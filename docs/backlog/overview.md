# Backlog Overview

## Summary

This backlog is the durable planning record for AbstractCore package work. It should reflect the
codebase as it exists today, not what earlier notes assumed.

Use this file as the entry point for planning status, recommended next work, and lifecycle counts.

## Counts

- Planned: 33
- Proposed: 31
- Completed: 54
- Deprecated: 6
- Recurrent: 0

2026-12-03: added proposed [1372](proposed/1372_server_load_time_music_options_should_be_configuration_not_per_request_cores.md): load-time music options chosen per request build one capability each (a caller key with nothing named rebuilds the local default per request); make them server configuration.

2026-12-03: added proposed [1371](proposed/1371_a_registered_backend_states_what_an_explicit_download_fetches.md): a registered backend states per declared model what an explicit download fetches (`repo_id`, optional `allow_patterns`, `revision`), so `abstractcore models download` can fetch MiniMax-Music3's partial repository without a hard-coded name; today it refuses.

2026-12-02: added proposed `1370` (a music backend registered by a plugin, listed as installed and usable, cannot be
named by a request because `abstractcore/capabilities/music_selectors.py` keeps a fixed list of six; and a host given its
short name falls back with no error to the highest-priority backend, which can be a remote provider; found by the
AbstractMusic session with its MiniMax-Music3 backend). Filed first in the root repository's backlog the same morning and
moved here on the owner's word that each package keeps its own backlog; the number is global across the framework's
repositories. Recounted by folder (`find <state> -name '*.md'`, README excluded) when this record landed after 1371/1372:
planned 33, proposed 31, completed 54 (54 files where 53 were recorded — drift found, corrected here; no file moved).

2026-11-08: added planned `0884` (release 2.35.0 carrying the unreachable-endpoint, MCP handshake, speculation-default
and tool-description patch series that is on main unreleased; the runtime and gateway floors wait for it) and proposed
`0885` (nine WhatsApp/Telegram tool parameters that ask the model for environment-variable names). The search-walk
work (honour nested `.gitignore`s, wider default excludes, scan-cost footer, no deadline) stays in the root backlog as
1160 and is discussed with the operator before any code.

2026-11-10: 2.35.0 released (v2.35.0 on 4cd0ee17; 0884 to close). Added proposed `0886`: `pip install abstractcore`
fails on Python 3.14 because the light install pins `lxml<6` and lxml 5.x has no cp314 wheels (found on a Linux host;
the installers' Python 3.12 is unaffected); lift the ceiling to `<7` and add 3.14 to CI, or state the ceiling.

2026-11-10 (night): 2.35.1 cut (one release, operator's rule): llama.cpp CUDA self-swap for bare pip [gpu] installs, GGUF embedding atexit release (Mac abort), processor-only Linux hints, huggingface_hub in light, abstractvoice>=0.21.1, `0886` completed (lxml<7).

2026-11-10 (evening): added proposed `0887`: `abstractcore[gpu]` pulls vllm, which pins torch 2.13.0 for the whole framework `gpu` profile (+2 GB, cuDNN 9.20) and a bare pip gets the CPU llama.cpp wheel on NVIDIA hosts (measured on the Quadro RTX 5000 matrix install).

2026-11-07 hygiene pass (code audit by two reviewers, verified in the repository): completed `0233`, `0840`, `0842`,
`0870`, `0816`, `0825` (all shipped earlier, never closed); deprecated and renumbered three date-named items
(`0880` llama-cpp `chat_template_kwargs`, overtaken; `0881` MLX continuous batching, superseded by the native
runtime and `0871`; `0882` the MTP umbrella, historical); renumbered `792` to `0883` (the id was shared with
`0792`); corrected `789` (the server does require a bearer token); narrowed `0817` to its remaining four
points; filed proposed `0879` (ADR 0011 enforcement follow-ups from `0870`). Counts reconciled to disk.
Items that were missing from the ledgers are listed now. Top recommendations below reordered to the verified
defects: `0830`, `0833`, `0872`, `0838`, `0824`, `0839`, `0855`. Untracked signals worth an item: the MLX,
transformers and embedding loads skip the ADR 0010 memory-fit check (only GGUF has it); `0858`'s
`CHECKPOINT_ENTRIES = 8` evicts the turn anchor in tool loops of nine or more calls.

2026-10-28 (2.31.1): filed and completed `0859` (`/v1/chat/completions` reuses the model resident in the process instead of a second llama.cpp copy per request).
2026-10-28 (2.31.1): filed and completed `0860` (the LFM2 and LFM2.5 families in the download catalog, GGUF and MLX, operator QA).

2026-10-27 (2.31.0): completed `0856` (streamed native tool calls carry the declared name) and `0858`; `0857` item 1 (clone `language` over HTTP) shipped, items 2-3 stay planned.

2026-10-27: added planned `0857` (voice library: clone language over HTTP, deploy to a library, per-request voice stores on the server).

2026-10-22: added planned `0856` (streaming MCP wire-alias restoration). Planned count reconciled: disk held 31 before this addition; overview said 30.

2026-10-21: added proposed `0855` (`detect_tool_calls` disagrees with `parse_tool_calls` for
every format-specific family; pre-existing, surfaced by the Hy-Memory-30B-A3B review).

2026-09-23: added 0854 (models & engines backend follow-ups).

2026-09-20: added the [native inference track](planned/native_inference/README.md)
(0848–0853): Flash sidecar, shared negotiation, Transformers and GGUF adapters,
optional pressure eviction using existing locks, and capability-driven controls.
Counts reconciled to disk (23 planned before additions; prior overview said 22).
Immediate Runtime transport/scheduler repairs are abstractruntime-0846. The old
MTP proposal below retains history but is not current implementation guidance.

(2026-08-21: MLX vision investigation added `0840` and `0842` (planned), `0841` and `0843` (proposed).
Root finding: `MLXProvider` loads via `mlx_lm`, whose `qwen3_5.Model.sanitize` discards every
`vision_tower.*` weight — so 6 of 9 local `mlx-community` checkpoints ship a vision tower that
AbstractCore downloads, stores, and throws away at load. `0840` gives it sight by keeping mlx-lm
as the decoder and using mlx-vlm purely as a vision encoder (measured: +0.869 GB on the 27B, the
correct 48x ArraysCache + 16x KVCache hybrid preserved, text path token-identical). `0841` fixes
the second, independent defect — capability is keyed on model name alone, so discovery advertises
image input for transports that cannot carry it; ADR 0008 already decided this shape for
residency, so that ADR should be extended rather than duplicated. `0842` closes three honesty
holes that exist TODAY and are not vision-specific: `response_model=` drops media with no marker
at all, streaming attaches no media metadata, and the vision-fallback gate reads absence as
success. `0843` records the deliberately-deferred media-aware cache reuse. Evidence (22 measured
probes, two adversarial review rounds): `untracked/investigation-vision-mlx/EVIDENCE.md`;
strategy and rejected alternatives: `untracked/investigation/mlx-native-vision-strategy.md`.
Upstream: ml-explore/mlx-lm#1768 opened to add `position_ids` for M-RoPE — nothing in these items
depends on it.)

(2026-07-25 hygiene pass — counts reconciled to on-disk reality (prior overview drifted:
said 15/26/24, disk had 17/22/30). Tools-audit items now in their true lifecycle state:
COMPLETED (implemented + tested + completion reports, moved to completed/): `0827` skim_files
dead regexes, `0828` read_file byte-true continuation, `0829` edit_file exact-match-first
escapes, `0831` search_files context-lines + honest params, `0834` analyze_media .abstractignore,
`0835` consistency/robustness polish (items A/B/C; item D deferred in-report). `0826` vision
config-migration remainder implemented in-tree but STAYS proposed (its deferred cross-package
tier — GGUF/HF/PDF/CLI toggles — is still open). `0830` (execute_command policy) and `0832`
(read boundaries) REFINED/REFRAMED and STAY proposed — operator remains unconvinced, awaiting
direction. `0833` (atomic writes) stays proposed (not implemented). Added `0836` batch/multi-file
edit (research-backed SOTA-parity study, not a commitment). KNOWN filename-compliance debt
(pre-existing, NOT fixed this pass — renaming legacy audit records risks breaking references):
6 date-prefixed `proposed/YYYY-MM-DD_*.md` and ~15 date-prefixed `completed/YYYY-MM-DD_*.md`
plus `completed/788-response.md` violate the `NNNN_slug.md` rule — flagged for a dedicated
rename pass.)

(2026-07-25: tools quality audit added 9 proposed items `0827`–`0835` — per-tool
findings verified first-hand across a correctness pass and a SOTA/design pass over all
27 builtin tools. Highlights: `0827` skim_files dead structure regexes, `0828` read_file
byte-true continuation, `0829` edit_file exact-match-first escapes, `0830` execute_command
program-name denial + require_confirmation truthfulness. Full report:
`untracked/tools_quality_audit_2026-07-25.md`. Also this session: gpt-5.6 family +
Anthropic gen-5 (opus-5/opus-4-7/sonnet-5/fable-5/mythos-5) added to the model-capabilities
registry, and analyze_media's vision-fallback hint corrected — shipped in-tree, see CHANGELOG.)

(2026-07-14: added `proposed/0821_gguf_control_plane_embedded_chatml_template_detection.md`
— the Ornith-GGUF-→-keyed optimization gap found during the live prompt-cache
verification; the plain-generate GGUF snapshot-reuse defect found in the same
pass was fixed in-tree, not filed.)

(2026-07-15: `0822_output_token_cap_no_silent_budget` implemented and moved to
completed/ (no-silent-budget: omit the output cap when the caller sets none,
warn on truncation). Added `proposed/0823_native_tool_declaration_for_capable_models.md`
— the native-first tool-declaration hybrid (Tier 2), gated on a live A/B; the
Tier-1 tool-placement + MLX-rendering fixes that resolved the reported
abstractcode issue landed in-tree, see CHANGELOG.)

(2026-08-21 addition: `0839` import-cycle investigation added to planned/. Counts
reconciled to on-disk reality: planned 17 -> 19 (disk held 18 before this addition,
so the stated 17 had drifted by one), proposed 24 -> 25 (disk holds 25). completed 30
and deprecated 3 verified correct.

(Count repair 2026-07-13: proposed/ held 15 files while the overview said 12 —
`0816` was also missing from the proposed ledger. Corrected during the 0817/0818
addition pass; `0816` is IMPLEMENTED per its own status and awaits a move to
completed/ in a hygiene pass.)

## Next recommended work

0. `planned/0884_release_2_35_0_endpoint_unreachable_mcp_handshake_tool_descriptions.md`
   Cut 2.35.0 from main: no new code, changelog assemble, version, llms regen, tag. Unblocks the runtime's and
   gateway's floor raise for endpoint-unreachable parking (root 1168).
1. `proposed/0830_execute_command_program_name_denial.md`
   The command safety check blocks harmless text (`grep reboot notes.txt`) and lets `rm -fr`, `git reset
   --hard` and `git push --force` through; `require_confirmation` only logs and runs the command. Shared by the
   runtime and agent tools. Promote to planned.
2. `proposed/0833_atomic_writes_and_overwrite_disclosure.md`
   `write_file` and `edit_file` write in place (`tools/common_tools.py` ~4248, ~12757, ~13401): a crash or a full
   disk truncates the user's file. Promote to planned.
3. `planned/0872_reservation_order_embedder_leaves_room_for_the_text_default.md`
   The embedder sizes its input against the memory free at its own load time; the configured text default is
   not reserved, so load order decides whether the text model keeps its second slot.
4. `proposed/0838_tool_param_descriptions_reach_models.md`
   About 12 of 79 tool parameters carry a description on the wire; the rest reach the model as a bare type.
5. `planned/0824_finish_reason_truthfulness_and_output_cap_followups.md`
   Ollama and Anthropic streaming hardcode `finish_reason="stop"` (`ollama_provider.py` ~827, ~1072;
   `anthropic_provider.py` ~986-1011), so a stream cut by the output budget never triggers the truncation
   warning. MLX and HuggingFace already report `length`; the item is narrower than written.
6. `planned/0839_import_cycle_architectures_utils_media.md`
   The cycle `tools → architectures → utils → media → architectures` is still in the code, hidden only because
   the package root imports `utils.version` first.
7. `proposed/0855_detect_tool_calls_disagrees_with_parse_tool_calls.md`
   Eleven mismatches across four model families at HEAD; public API, one hour.
8. `planned/0817_kv_artifact_invalidation_key_audit.md`
   Four small remaining points (see its 2026-11-07 status); gates `0818`.
9. `planned/0810_resolved_generate_route_object_and_temporary_override_contract.md` and
   `planned/0809_generate_request_object_and_output_contract.md`
   Second-wave parity passes, unchanged.
10. `planned/789_server-auth-rate-limits.md`
   Tenant keys, quotas and rate limits on top of the existing bearer-token auth.

## Planned ledger

P1: [0884 — Release 2.35.0: unreachable endpoints typed, MCP handshake for strict servers, tool parameter descriptions](planned/0884_release_2_35_0_endpoint_unreachable_mcp_handshake_tool_descriptions.md); operator go required.

P2: [0883 — A top-level `abstractcore.generate()` so image, voice and music generation need no unused text model.](planned/0883_generation_entry_point_without_a_text_model.md)

P2: [0857 — voice library: clone language, deploy to a library, per-request voice stores](planned/0857_voice_library_personal_stores_language_and_deploy.md); follows AbstractVoice 0.19.0 and AbstractRuntime 0.13.0.

P3: [0878 — train Kev-2B, the missing rung between Kev-0.8B and Kev-4B](planned/0878_kev_2b_decision_model_training.md); the author's public recipe on Qwen3.5-2B-Base, on the operator's 5070 Ti, then the 0877 conversion / measurement / Hub pipeline.

Completed in 2.31.0: [0856 — streaming MCP wire-alias restoration](completed/0856_streaming_mcp_wire_alias_restoration.md).

| Native inference item | Scope |
| --- | --- |
| [0848](planned/native_inference/0848_flash_external_mtp_head.md) | Separate matching Flash MTP head; embedded path retained. |
| [0849](planned/native_inference/0849_shared_speculation_backend_contract.md) | Shared negotiation and honest unsupported outcomes. |
| [0850](planned/native_inference/0850_transformers_native_mtp_adapter.md) | Native Transformers execution adapter. |
| [0851](planned/native_inference/0851_gguf_native_mtp_adapter.md) | Native in-process GGUF driver/binding. |
| [0852](planned/native_inference/0852_opt_in_model_pressure_eviction.md) | Off-by-default pressure eviction; reuse managed locks, no new TTL policy. |
| [0853](planned/native_inference/0853_execution_capabilities_and_controls.md) | Instance-aware capabilities and Core/Gateway/application controls. |

| Item | Notes |
| --- | --- |
| `planned/0871_continuous_batching_llamacpp_and_mlx_lm.md` | ADR 0011, later: N sequences in one llama.cpp context (`n_seq_max`, `kv_unified`, low-level batch API) and the mlx-lm lane on `BatchGenerator`; same contract and tests as 0870, more throughput on the same memory. |
| `planned/0872_reservation_order_embedder_leaves_room_for_the_text_default.md` | ADR 0011 follow-up (OVH 8080 pass four): core #34 (flash attention + micro-batches, 6.7 → 1.8 GB) keeps a fit check that only yields when the LLM loads first; an embedder loading on an empty card still takes its whole reservation and can decide the text default's second slot on a tight card. The fit must leave room for the configured text default plus one slot, in either load order (two-order test). |
| `planned/0869_console_theme_copy_resyncs_to_ui_kit_0_9_6.md` | The console's generated theme copy (`themes.py`) is behind ui-kit 0.9.6: its drift pin fails against the sibling checkout and skips in CI. Re-sync it and add a CI-visible provenance pin. |
| `planned/0854_models_engines_backend_follow_ups.md` | Models & engines backend follow-ups: catalog id/size verification, hub geometry, quant-level HF deletes, LM Studio fallbacks and byte progress, live Ollama fixture, Windows smoke. |
| `planned/0847_shared_in_process_model_pool.md` | MLX model+prompt-cache sharing landed 2026-09-17 (one 15 GB model was resident 4x in one gateway); extend to the HuggingFace/GGUF lanes and decide the tenancy of a process-shared cache store. |
| `planned/0810_resolved_generate_route_object_and_temporary_override_contract.md` | In progress: Core now has `ResolvedGenerateRoute`; remaining work is cross-topology/server parity and stricter denial semantics. |
| `planned/0809_generate_request_object_and_output_contract.md` | In progress: `request=` now normalizes into the shared Core route substrate without breaking prompt-first callers; broader parity/docs follow-ups remain. |
| `planned/2026-03-30_qwen3-5_lfm2_nemotron_capabilities_and_thinking_controls.md` | Model-capability and reasoning-control coverage for newer model families. |
| `planned/2026-05-04_unified-lora-adapter-serving.md` | First-class text adapter lifecycle and hot-switch routing across providers. |
| `planned/2026-05-04_vllm-base-model-swap-orchestration.md` | Separate admin flow for switching the served vLLM base model. |
| `planned/2026-05-06_consensus-generate.md` | Consensus-generation orchestration work. |
| `planned/2026-05-06_robust-fallback-generate.md` | Stronger fallback behavior for generation paths. |
| `planned/2026-05-07_multimodal-generation-and-deterministic-inference-cache.md` | Multimodal generation plus deterministic cache behavior. |
| `planned/789_server-auth-rate-limits.md` | Server auth and rate-limit controls. |
| `planned/791_server-metrics-otel.md` | Server metrics and OpenTelemetry work. |
| `planned/0817_kv_artifact_invalidation_key_audit.md` | Operator-mandated audit of the KV-artifact validity key (model/quant/engine/tokenizer-template/position/attention-arch); per-axis mismatch tests must refuse loudly; gates 0818. |
| `planned/0801_rerank_manager.md` | First-class reranking manager (cross-encoder / hosted rerank APIs); linked to 0803/0804 for embedding/provider boundary decisions. |
| `planned/0803_image_embedding_manager_and_multimodal_embeddings.md` | First-class image/multimodal embedding manager and server endpoint extension. |
| `planned/0806_pdf_images_tables_and_extraction_strategy.md` | Richer PDF image/table/OCR strategy without reintroducing PyMuPDF-family packages into default profiles. |
| `planned/0844_hybrid_kv_rewind_and_fork_checkpoints.md` | Checkpoint ring for hybrid (recurrent) models so `/rewind` and forking re-prefill from the nearest message-boundary checkpoint instead of zero; evaluates native `n_rs_seq` rollback as the upstream lever. |

## Proposed ledger

| Item | Promotion criteria |
| --- | --- |
| `proposed/1370_music_backends_registered_by_a_plugin_cannot_be_chosen_per_request_and_a_short_name_falls_back_in_silence.md` | Promote when the operator decides how the AbstractMusic session's patch is applied (after pull request #58 or on its own branch), or when a plugin backend must be selectable per request; the patch is wider than the item and not yet adversarially reviewed. |
| `proposed/0885_tool_parameters_that_name_environment_variables.md` | Promote with the next comms-tools change or when the gateway exposes Twilio/Telegram settings. |
| `proposed/0879_adr_0011_enforcement_tests_and_status.md` | Promote with the next residency/concurrency change or before a release wave touching `gguf_slots.py`. |
| `proposed/0837_delegated_sight_session_route_and_first_run_seeding.md` | Core half (option B, session route) shipped with `0825`; option A (tool-result media refs) belongs to runtime and gateway. |
| `proposed/0843_media_aware_prompt_cache_prefix_reuse.md` | Deliberately deferred media-aware cache reuse; promote when media-bearing turns need prefix reuse. |
| `proposed/0826_behavior_env_to_config_migration.md` | Promote when the env-to-config migration is scheduled. |
| `proposed/0832_bound_unbounded_reads_edit_file_analyze_code.md` | Promote with the next tools pass (bounded reads in `edit_file` / `analyze_code`). |
| `proposed/0836_batch_and_multi_file_edit.md` | Promote when batch / multi-file edit is requested by an app. |
| `proposed/0841_model_vs_provider_capability_clarification.md` | Capability keyed on model name alone advertises image input for transports that cannot carry it; delete the `['vision','vl','visual']` name guess in `media/capabilities.py` first (one hour). |
| `proposed/2026-05-06_docs-site-publishing-strategy.md` | Promote when docs deployment scope and ownership are committed. |
| `proposed/2026-05-06_remote-prompt-cache-session-parity.md` | Promote when endpoint/session parity becomes blocking for runtime users. |
| `proposed/2026-05-08_dual-server-docker-image-profiles.md` | Promote when packaging/deployment scope becomes active. |
| `proposed/2026-05-20_composable-prompt-cache-recipes-for-immutable-memory-clusters.md` | Keep proposed until real workloads show stable superbloc reuse beyond single-bloc caches and the work is narrowed to one deterministic exact-prefix recipe per target backend. |
| `proposed/2026-05-20_audio-capability-matrix-consumption-from-abstractvoice.md` | Promote when Core needs truthful audio feature filtering, validation, or UI behavior beyond legacy `controls` booleans. |
| `proposed/0792_hf_transformers_metal_quantization_on_apple.md` | Promote after `Qwen/Qwen3.5-4B` proves MPS `MetalConfig(bits=4)` load/generation/cache correctness with optional `kernels`, clear failure modes, and measured memory/performance deltas. |
| `proposed/0793_public_prompt_cache_persistence_control_plane.md` | Keep proposed as an operator-only decision item. App-facing durable reuse should first ship through Runtime/Gateway exposure of `/acore/blocs/kv/*` and `prompt_cache_binding`; only promote this if hot local snapshot restore is still needed after that. |
| `proposed/0800_openai_compatible_web_search_tool_transport.md` | Promote only if Codex or another client needs AbstractCore `/v1/responses` to preserve native Responses `tools`; the current Codex Chat-route fix belongs in Codex. |
| `proposed/0802_generate_concurrency_and_async_streaming.md` | Promote once a minimal repro/test shows fallback async streaming blocks the event loop (or other concurrency bugs), or when new stateless compute surfaces would depend on the same concurrency guarantees. |
| `proposed/0804_huggingface_embedding_provider_boundary.md` | Promote when HuggingFace embedding routing, rerank CrossEncoder backend identity, residency, catalog truth, or image/multimodal embedding work needs a settled boundary between `EmbeddingManager`'s SentenceTransformers path and `HuggingFaceProvider`. |
| `proposed/0811_optional_trafilatura_html_extractor_for_web_tools.md` | Promote when a live benchmark shows better HTML/article extraction quality or lower token footprint than the current extractor, without making `trafilatura` a required default dependency. |
| `proposed/0814_reasoning_control_capture_followups.md` | Promote per item: async `thinking=` no-op and async normalization bypass are HIGH (promote when async providers are actively used with reasoning models); OpenRouter `reasoning` object mapping when hosted-route thinking control is needed; streaming default + vLLM gating need an asset/decision pass first. |
| `proposed/0815_system_message_handling_followups.md` | Promote per item: Opus 4.8 native mid-stream `system` when registry-gated placement validation is worth it; developer-role position awareness only with parity tests (current hoist is load-bearing); CachedSession replay verification opportunistically. |
| `proposed/0818_bloc_composability_framework_contract.md` | Promote when the private composability branch lands (defines the link/repair step) AND the 0817 audit closes; the designed contract lives in agora commons fs `research/cache-composability.md`. |
| `proposed/0855_detect_tool_calls_disagrees_with_parse_tool_calls.md` | Promote when a public-API caller gates on `detect_tool_calls` (it answers False for raw-JSON / `<|tool_call|>` / `<function_call>` / Gemma4 payloads the parser extracts, and for Qwen3's `<tool_call>{json}`); self-contained repro and RED-first test spec in the item. |
## Completed ledger

| Original path | Final path | Completed | Outcome | Comment | Key validation |
| --- | --- | --- | --- | --- | --- |
| `planned/0233_real_run_cancellation.md` | [completed/0233_real_run_cancellation.md](completed/0233_real_run_cancellation.md) | 2026-11-07 | Done (closed in hygiene) | Real run cancellation: in-flight registry, provider cancel support, unload cancels first. | `tests/providers/test_generation_cancel_*` (3 files); `docs/generation-cancel.md`. |
| `planned/0840_mlx_native_vision_via_vision_addon_encoder.md` | [completed/0840_mlx_native_vision_via_vision_addon_encoder.md](completed/0840_mlx_native_vision_via_vision_addon_encoder.md) | 2026-11-07 | Done (closed in hygiene) | MLX sight through the mlx-vlm vision add-on encoder; `mlx-vision` extra. | `tests/providers/test_mlx_media_delivery_contract.py`; CHANGELOG 2.13.41. |
| `planned/0842_positive_media_delivery_assertion.md` | [completed/0842_positive_media_delivery_assertion.md](completed/0842_positive_media_delivery_assertion.md) | 2026-11-07 | Done (closed in hygiene) | Positive media-delivery record; `vision_fallback` gate reads it. | `tests/providers/test_mlx_media_delivery_contract.py`; CHANGELOG 2.13.41. |
| `planned/0870_per_model_slot_scheduler_and_shared_gguf_weights.md` | [completed/0870_per_model_slot_scheduler_and_shared_gguf_weights.md](completed/0870_per_model_slot_scheduler_and_shared_gguf_weights.md) | 2026-11-07 | Done (closed in hygiene) | Shared GGUF weights and the per-model slot scheduler (2.32.0); ADR 0011 enforcement follow-ups in `0879`. | `tests/providers/test_gguf_shared_weights_unit.py`, `test_model_slot_scheduler_unit.py`; CHANGELOG 2.32.0. |
| `proposed/0816_retry_collapse_cancellable_backoff_and_herd_budgets.md` | [completed/0816_retry_collapse_cancellable_backoff_and_herd_budgets.md](completed/0816_retry_collapse_cancellable_backoff_and_herd_budgets.md) | 2026-11-07 | Done (closed in hygiene) | Retry collapse: cancellable backoff, Retry-After, endpoint damping, double-stack collapse. | `tests/core/test_retry_collapse_c3.py` (16). |
| `proposed/0825_analyze_media_tool_agent_sight.md` | [completed/0825_analyze_media_tool_agent_sight.md](completed/0825_analyze_media_tool_agent_sight.md) | 2026-11-07 | Done (closed in hygiene) | `analyze_media` uses the session's own route via the `_session_route` stamp. | `common_tools.py` `_analyze_media_session_route`; code audit 2026-11-07. |
| `completed/0877_decision_models_output_modality.md` | [completed/0877_decision_models_output_modality.md](completed/0877_decision_models_output_modality.md) | 2026-11-01 | Done, unreleased | Decision models (Kev family) as the `decision` output modality: `generate(..., output="decision")`, `/v1/decisions`, MLX / transformers / GGUF backends, registry entries, conversion tool. | `tests/decision/` (18), capability and catalog suites; real-weights parity across the three engines and the public dev set (`untracked/decision-eval/`). |
| `planned/0876_adapter_catalogue_metadata.md` | [completed/0876_adapter_catalogue_metadata.md](completed/0876_adapter_catalogue_metadata.md) | 2026-10-30 | Done, unreleased | Separate schema-backed adapter metadata; existing Vision inference registry preserved. | Core `0062fa69` / deployed `449aefce`; 168 Core checks, 38 Gateway checks, 248 browser assertions; live evidence in `abstractgateway/design/model-types-1001/REVIEW.md`. |
| `planned/0875_discovered_cached_assets_in_catalog.md` | [completed/0875_discovered_cached_assets_in_catalog.md](completed/0875_discovered_cached_assets_in_catalog.md) | 2026-10-30 | Done, unreleased | First-class discovered cache assets; Core `17662521` deployed as `8f2fd00b`. | 161 Core checks, 35 Gateway checks, 240 browser assertions; all 162 live inventory entries covered; `abstractgateway/design/catalog-assets-1000/REVIEW.md`. |
| `planned/0873_installed_model_catalog_identity.md` | [completed/0873_installed_model_catalog_identity.md](completed/0873_installed_model_catalog_identity.md) | 2026-10-30 | Done, unreleased | Registry-backed installed variants / primary-source metadata; Core `62581e63`/`8afe7771`. | 132 deployed Core tests; 23 LM Studio mappings; Gateway 36 tests / 214 browser assertions; `abstractgateway/design/model-library-catalog-0998/REVIEW.md`. |
| `planned/0874_local_model_registry_completion.md` | [completed/0874_local_model_registry_completion.md](completed/0874_local_model_registry_completion.md) | 2026-10-30 | Done, unreleased | Registry-backed installed variants / primary-source metadata; Core `62581e63`/`8afe7771`. | 132 deployed Core tests; 23 LM Studio mappings; Gateway 36 tests / 214 browser assertions; `abstractgateway/design/model-library-catalog-0998/REVIEW.md`. |
| `planned/2026-05-06_unified-multimodal-generate-api.md` | `completed/2026-05-06_unified-multimodal-generate-api.md` | 2026-05-06 | Done | Unified multimodal generation API landed. | Backlog completion report + targeted tests recorded in item. |
| `planned/2026-05-07_public-output-selector-contract.md` | `completed/2026-05-07_public-output-selector-contract.md` | 2026-05-07 | Done | Public output-selector helpers exposed for runtimes. | `tests/test_output_specs.py` and related validation recorded in item. |
| `planned/2026-05-07_task-only-text-generation-output-normalization.md` | `completed/2026-05-07_task-only-text-generation-output-normalization.md` | 2026-05-07 | Done | Task-only text-generation selectors normalized correctly. | Item records targeted pytest, compile, lint, and package checks. |
| `planned/2026-05-08_capability_plugin_catalog_discovery_routes.md` | `completed/2026-05-08_capability_plugin_catalog_discovery_routes.md` | 2026-05-08 | Done | Capability plugin catalog routes added. | Completion report in item. |
| `planned/2026-05-08_core_install_profiles_and_gateway_config_boundary.md` | `completed/2026-05-08_core_install_profiles_and_gateway_config_boundary.md` | 2026-05-08 | Done | Install-profile and gateway-config boundaries clarified. | Completion report in item. |
| `completed/0812_fetch_url_pdf_router_and_native_fallback_contract.md` | `completed/0812_fetch_url_pdf_router_and_native_fallback_contract.md` | 2026-06-21 | Done | Web-tool PDF handling now routes through a shared media seam with explicit native fallback provenance. | Focused pytest plus live `fetch_url` proof artifacts recorded in item. |
| `completed/0813_web_search_ddgs_num_results_boundary.md` | `completed/0813_web_search_ddgs_num_results_boundary.md` | 2026-06-21 | Done | `web_search` now normalizes stringified numeric counts before calling `ddgs`, preventing false fallback degradation. | Focused pytest plus live `web_search(..., num_results=\"5\")` proof recorded in item. |
| `planned/2026-05-18_memory-bloc-mlx-kv-compiler-loader.md` | `completed/2026-05-18_memory-bloc-mlx-kv-compiler-loader.md` | 2026-05-19 | Done | MLX exact bloc artifact compiler/loader is the completed baseline for provider parity work. | `tests/test_bloc_kv.py`, endpoint tests, and loaded-runtime bloc/cache tests. |
| `planned/2026-05-19_generalize_acore_models_residency.md` | `completed/2026-05-19_generalize_acore_models_residency.md` | 2026-05-19 | Done | Task-aware `/acore/models/*` residency control plane landed. | Item records targeted residency test suites and docs updates. |
| `planned/2026-05-20_public_local_vision_cache_catalog_helper.md` | `completed/2026-05-20_public_local_vision_cache_catalog_helper.md` | 2026-05-20 | Done | Public non-server local vision cache catalog helper landed. | Item records focused Core/Runtime pytest and compile validation. |
| `planned/2026-05-20_unified-bloc-kv-artifact-api-and-request-binding.md` | `completed/2026-05-20_unified-bloc-kv-artifact-api-and-request-binding.md` | 2026-05-20 | Done | Unified public durable bloc artifact API, strict optional binding, debug proof payloads, and ADR 0007 landed. | `pytest -q`; focused bloc/cache/server tests; real MLX, HF transformers, and HF GGUF smoke proofs. |
| `planned/2026-05-20_hf-transformers-bloc-kv-artifact-compiler-loader.md` | `completed/2026-05-20_hf-transformers-bloc-kv-artifact-compiler-loader.md` | 2026-05-20 | Done | HuggingFace transformers exact bloc artifacts now use the unified API and `.safetensors` provider artifact format. | Focused unit tests; real `Qwen/Qwen3.5-4B` proof with 2.54s -> 0.82s processing-phase speedup and correct cached answer. |
| `planned/2026-05-20_hf-gguf-bloc-kv-artifact-compiler-loader.md` | `completed/2026-05-20_hf-gguf-bloc-kv-artifact-compiler-loader.md` | 2026-05-20 | Done | HuggingFace GGUF exact-renderer paths now use the unified API and `.npz` artifact format. | Focused unit tests; real Qwen3-4B-Instruct GGUF proof with 1.37s -> 0.17s processing-phase speedup and correct cached answer. |
| `planned/0795_memory_bloc_delete_prune_control_plane.md` | `completed/0795_memory_bloc_delete_prune_control_plane.md` | 2026-05-20 | Done | Public local helpers and matching gateway/endpoint routes now list, delete, and prune memory blocs and bloc KV artifacts with live-binding safety. | `tests/test_bloc_kv.py`, `tests/test_bloc_kv_endpoint.py`, and OpenAPI route coverage. |
| `planned/0799_request_scoped_music_backend_selection_and_truthful_reporting.md` | `completed/2026-05-21_request_scoped_music_backend_selection_and_truthful_reporting.md` | 2026-05-21 | Done | Request-scoped music backend selection and truthful reporting now match the invoked backend (local and server). | New regression tests + real AbstractMusic 0.1.8 smoke (ACE Music, ACE-Step, Stable Audio 3) with correct duration forwarding. |
| `proposed/0798_provider_owned_text_residency_truth_contract.md` | `completed/0798_provider_owned_text_residency_truth_contract.md` | 2026-05-21 | Done | Provider-owned text residency truth contract (providers + `/acore/models/*`) is implemented and validated. | Provider/server unit coverage + hermetic suite run recorded in completion report. |
| `planned/0794_generic_capability_plugin_contract.md` | `completed/0794_generic_capability_plugin_contract.md` | 2026-05-21 | Done | Generic capability plugin contract (discovery + optional residency + host text service) is implemented and validated. | `tests/test_capabilities_registry.py` + server capability route + OpenAPI tests. |
| `planned/788-response.md` | `completed/788-response.md` | 2026-05-21 | Done | Vision image routing mismatch is resolved (provider/model normalization and provider-scoped routes). | Completion report cites current server routing helpers; hermetic suite coverage. |
| `planned/0805_permissive_pdf_document_media_dependencies.md` | `completed/0805_permissive_pdf_document_media_dependencies.md` | 2026-06-05 | Done | Core PDF/media defaults now use `pypdf`; PyMuPDF-family packages are isolated under `pdf-pymupdf-commercial`. | Focused py_compile, packaging/import-safety, PDF compatibility, and media processor tests recorded in item. |
| `planned/0807_task_specific_multimodal_default_routes.md` | `completed/0807_task_specific_multimodal_default_routes.md` | 2026-06-13 | Done | Core now supports task-specific generated-media defaults for text-to-image, image edit, image upscale, text-to-video, and image-to-video. | `tests/config/test_capability_defaults_config.py`, `tests/config/test_capability_defaults_server.py`, and focused py_compile. |
| `planned/0808_vision_adapter_discovery_and_batch_serving.md` | `completed/0808_vision_adapter_discovery_and_batch_serving.md` | 2026-06-13 | Done | Core now exposes Vision adapter discovery, stacked LoRA fields, and multi-seed batch serving without duplicating Vision compatibility truth. | Focused AbstractVision plugin tests plus Core capability/output/server suites. |
| `planned/0819_bloc_artifact_fed_token_record_persistence.md` | `completed/0819_bloc_artifact_fed_token_record_persistence.md` | 2026-07-14 | Done | KV artifacts persist fed-token-id records; recorded artifacts join the MLX delta lattice (divergence bypasses to protect shared blocs); `prompt_cache` telemetry struct ships on the sync key lane. | 15 new pins + 26 delta pins green; live two-process check: fresh-process load + full-context ask, cached=578 fed=32 (94.8% prefill skipped), correct answer, hit_extend telemetry. |

## Deprecated ledger

| Item | Reason |
| --- | --- |
| `deprecated/0880_llama_cpp_python_chat_template_kwargs.md` | Overtaken: AbstractCore renders the model's own chat template itself and drives the `enable_thinking` switch and effort from the registry (`abstractcore/providers/huggingface_provider.py`, the asset-driven thinking controls around lines 1505-1580), so the per-request toggle no longer depends on llama-cpp-python exposing `chat_template_kwargs`. An upstream change remains welcome but is not AbstractCore work. |
| `deprecated/0881_mlx_provider_continuous_batching.md` | Superseded: the native MLX runtime already batches on mlx-vlm's `BatchGenerator` (`abstractcore/providers/mlx_runtime.py` ~191); the remaining mlx-lm lane and the llama.cpp `n_seq_max` work are `planned/0871`. The code description in this item (one request at a time, per-request provider instances) is out of date. |
| `deprecated/0882_native_mtp_and_speculative_decoding_umbrella.md` | Historical umbrella, as its own 2026-09-20 update says: layers 1-3 shipped (`docs/speculative-decoding.md`), the remaining committed scope is the native inference track `planned/native_inference/` (0848-0853). Kept for history. |
| `deprecated/2026-05-20_transformers-and-gguf-prompt-cache-parity-for-exact-blocs-and-superblocs.md` | Superseded by completed unified API, transformers, and GGUF provider-specific items. |
| `deprecated/790_server-response-cache.md` | Superseded by `planned/2026-05-07_multimodal-generation-and-deterministic-inference-cache.md` (single cache source of truth with safer eligibility/keying requirements). |
| `deprecated/2026-05-07_runtime-ready-multimodal-generation-abstraction.md` | Core-side multimodal generation/capability catalog work is already implemented; remaining durable Runtime integration belongs in `../abstractruntime/`. |

## Adding or updating work

- Inspect code and current docs before writing or revising backlog text.
- Link governing ADRs explicitly for architecture-significant work.
- Prefer `proposed/` for uncertain ideas and `planned/` only for committed implementation work.
- When a planned item completes, move it to `completed/`, append a completion report, and update
  this overview in the same pass.

2026-10-30 operator catalogue follow-up:

- [0873 Robust installed-model identity and catalogue integration](completed/0873_installed_model_catalog_identity.md)
- [0874 Complete local model capabilities and architecture metadata](completed/0874_local_model_registry_completion.md)

2026-10-30: [0875 Discovered cached assets in the catalogue](completed/0875_discovered_cached_assets_in_catalog.md), operator follow-up for the remaining HF cache inventory.

2026-10-30: [0876 Adapter catalogue metadata](completed/0876_adapter_catalogue_metadata.md), operator correction to the model/adapter distinction.

2026-11-14: added planned [1213](planned/1213_bounded_huggingface_discovery.md) for the accepted release-recovery scope (root 1209).
