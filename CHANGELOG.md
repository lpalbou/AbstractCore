# Changelog

All notable changes to AbstractCore will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Unreleased changes live in [`changelog.d/`](changelog.d/README.md), one file per pull request;
`python scripts/changelog.py assemble X.Y.Z` writes them here at release.

## [Unreleased]

## [2.47.0] - 2026-12-30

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

## [2.46.0] - 2026-12-29

### Added

- **Music and sound-effect model residency through the server routes** (`server/app.py`,
  `capabilities/registry.py`). `POST /acore/models/load`, `GET /acore/models/loaded` and
  `POST /acore/models/unload` take the music capability's residency tasks: `music` (aliases
  `song`, `t2m`, `text_to_music`, `music_generation`), `lyrics_to_music` and `sound` (aliases
  `sfx`, `sound_generation`, `audio_generation`, `text_to_audio`) are one capability (one
  plugin covers music and sound effects), served by the music facade of the shared capability
  core `/v1/audio/music` generates from, so a loaded model is the one the next generation
  reuses. A load names its `model` (and optionally `provider`); no task is handed to the
  plugin, which records the loaded model's own task. The record is the plugin's, with
  `runtime_id` set to its `load_id`: `state`, `loaded_new`, and on a failed load
  `error.code` (`weights_missing`, `in_use`) as data in a `200` answer; a `provider` / `model`
  that selects no registered backend, or a model the backend refuses, is the refusal
  contract (`400`, `409` when the configuration named it); a music residency request takes
  `task`, `provider`, `model` (`runtime_id` to unload) and any other field it sends (`pin`,
  `lock`, `ttl_s`, `base_url`, `timeout_s`, a non-empty `options`) is refused by name. The
  unfiltered listing includes
  the resident music models (a music backend that cannot be read is a `warnings` entry); an
  unload by `runtime_id` reaches the backend that holds the load (a listing row's id works
  without a `task`), an id or model nothing holds is `404`, no target is `400`
  (`_MusicFacade.unload_resident_model` answers an id no built backend holds as not loaded
  without asking a backend). Before, a music load answered `501 not implemented` and `sound`
  was an unknown residency task.
- **Operation records say which backend lists them** (`capabilities/types.py`).
  `CapabilityOperationInfo.backend_id` (in `to_dict()` when known): the record's own
  `backend_id`, its `metadata.backend_id` (AbstractMusic), else the backend that answered.

### Changed

- **The music model a result reports** (`docs/capabilities.md`, the `X-AbstractCore-Music-Model`
  description) is the id the backend ran by; for a remote API the checkpoint the service says
  made the audio is the report's `served_model_id` (AbstractMusic's ACE Music API backend),
  carried whole in the result's `metadata` as before.

### Fixed

- **A capability's operations are listed across all its backends** (`capabilities/registry.py`).
  `CapabilityRegistry.list_operations(capability, task=...)` is the union, in priority order,
  of what EVERY registered backend lists (one record per backend and operation); a backend
  lists only what its own models do, so asking the selected backend alone answered `[]` for
  `task="text_to_audio"` although MOSS-SoundEffect and Stable Audio 3 list it. The music
  facade's `list_operations` and `capability_catalog(task=...)` list the union too.
- **Needs `abstractmusic>=0.8.0`** (`pyproject.toml`). The residency records carry the model's own
  task (`text_to_audio` for a sound-effect model that is not loaded, where 0.7.1 answered
  `text_to_music`), a refusal names who named the refused value and the field or key
  (`named_by`, `named_by_source`, where 0.7.1 answered `null`), every result names the model that
  ran under `model_id` with `model_id_source` (`request`, `host_config`, `backend_default`), the
  ACE-Step API backend's served checkpoint is `served_model_id`, and the operations union costs one
  parse of AbstractMusic's registry per process instead of two per backend.

## [2.45.0] - 2026-12-29

### Changed

- **The music task reaches AbstractMusic as the request names it, or not at all** (`core/output_specs.py`,
  `core/generate_contract.py`, `providers/base.py`, `capabilities/registry.py`, `server/audio_endpoints.py`).
  AbstractCore no longer fills in `text_to_music` for a request that names no task: `output="music"`
  (the capability), `llm.music.generate(prompt)` and `POST /v1/audio/music` without `task` hand no task
  to the backend, which runs the selected model's own task and reports it (`metadata["task"]`,
  `task_source`). A request that names only a sound-effect model
  (`{"model": "OpenMOSS-Team/MOSS-SoundEffect-v2.0"}`) is therefore a sound effect, answered from the
  `sound` output, where it was refused as "does not do the task 'text_to_music'". The result's modality
  (`sound` or `music`) follows the task that ran; a named task is still resolved (`MUSIC_TASKS`) or
  refused, and a backend named at any level that cannot do it still refuses it (never replaced).
  Needs `abstractmusic>=0.7.1`, which takes its text-planning decision and load notes from the same rule.
- **The priority default does the task** (`capabilities/registry.py`). With nothing named at any level
  (request, host, stored route) and a task named, the music facade's default is the highest-priority
  backend that lists an operation for that task, not the highest priority regardless: a sound effect
  with no `output.sound` route goes to a sound-effect backend instead of being refused by a song model
  the request never named; no backend doing the task is a refusal naming it. `BackendSelection` gains
  `named_by` (the level whose name decided the backend; `None` for the priority default) and the registry
  `backend_ids_by_priority(capability)`, the one priority order selection and discovery use.
- **Discovery resolves the task as a generation does** (`capabilities/registry.py`, `server/app.py`). The music
  facade's `available_providers`, `list_models`, `list_operations` and `provider_details`, and the server's
  `/v1/audio/music/providers|models|provider-details?task=`, resolve the task filter through the same table as
  `generate` (`music_task_name`: `song`, `sfx`, `sound_generation` ... in any case), where `?task=song` listed
  nothing while `POST {"task": "song"}` generated. An unknown task filter is refused (400 on the server, with
  the refusal contract) instead of listing nothing. `llm.music.t2m(prompt, task=...)` resolves its task and takes the
  task-aware default like `generate`. The task aliases `music` and `audio_generation` are canonical before the
  stored route is looked up, so they inherit `output.music` / `output.sound` like the other aliases.
- **Pin**: `abstractmusic>=0.7.1`.

## [2.44.0] - 2026-12-26

### Added

- **A recommended sound-effect model: MOSS-SoundEffect v2.0 (Apache-2.0) on AbstractMusic's own
  runtime** (`config/capability_defaults.py`, `config/recommendations.py`, `config/route_engines.py`,
  `assets/model_downloads_catalog.json`, `docs/recommended-models.md`). `output.sound` recommends
  `moss-soundeffect` with `OpenMOSS-Team/MOSS-SoundEffect-v2.0`: 0.1 to 30 s of 48 kHz mono sound from an
  English or Chinese description, with a negative prompt. Like music it is a
  recommendation you apply yourself (`abstractcore config set-default output.sound --provider
  moss-soundeffect --model OpenMOSS-Team/MOSS-SoundEffect-v2.0`, then `abstractcore models download
  moss-soundeffect OpenMOSS-Team/MOSS-SoundEffect-v2.0`, 11.2 GB). The row is fit-gated on the memory
  AbstractMusic measured on Apple MPS (6.6 GB of weights resident, 12.4 GB at the peak of a request):
  recommended from a 24 GB Mac and on a 16 GB NVIDIA GPU, on a GPU only; where it does not fit the
  entry names AbstractMusic's smaller Stable Audio 3 Small SFX. `abstractcore models recommendations`
  and its JSON (`model_recommendations_v1`) gain the `sound` capability (route `output.sound`).

### Changed

- **Music docs describe the backends AbstractMusic registers today** (`README.md`, `docs/capabilities.md`,
  `docs/server.md`). No music backend is chosen for a request: it names one (`provider`, any name the
  plugin registers, now including `acestep15` and `heartmula`) or a model one backend declares, or the host
  sets `music_backend`. The hosted ACE Music service is retired: the remote backends are `elevenlabs-music`
  and `acemusic` with a self-hosted server URL. The `/v1/audio/music` table lists the typed request fields
  the song models take (`positive_styles`, `negative_styles`, `bpm`, `keyscale`, `timesignature`,
  `vocal_language`, `composition_plan`, `negative_prompt`); the server already forwarded them.
- **Requires `abstractmusic>=0.7.0`** (`pyproject.toml`, base and the `apple` / `gpu` settings): the
  release that ships the `moss-soundeffect` backend, whose plugin lists `lyrics_to_music` for every
  lyrics model, refuses a host-configured length the model cannot make, and carries the
  `dependency_missing` contract the server reads.
- **The recommended music model is ACE-Step 1.5 (MIT) on AbstractMusic's own runtime**
  (`config/capability_defaults.py`, `config/recommendations.py`, `config/route_engines.py`,
  `assets/model_downloads_catalog.json`, `docs/recommended-models.md`). `output.music` recommends
  `acestep15` with `ACE-Step/Ace-Step1.5`: songs with lyrics or instrumentals, 10 s to 10 minutes,
  48 kHz stereo WAV; the download is the 6.3 GB the runtime reads (`abstractcore models download
  acestep15 ACE-Step/Ace-Step1.5`), and the model stays resident at 5.5 GB measured on Apple MPS, so
  it is recommended from a 16 GB Mac (the Diffusers ACE-Step 1.5 XL turbo needed an estimated
  10.9 GiB). It is recommended on a GPU (Apple MPS or CUDA); on the processor it runs in float32 at
  about twice that memory and is not timed, so the processor-only row names the remote backends
  instead. The XL turbo checkpoint stays in the catalog and runs as before on `acestep`.

### Fixed

- **The AbstractMusic selection tests follow the plugin's engine table** (`tests/test_music_backend_selection_abstractmusic.py`).
  Two tests asserted the 0.3.0 inventory (seven backends, four download plans) and failed with
  abstractmusic 0.4.0 and later, which register `acestep15` and `heartmula`; they now read
  `abstractmusic.engines.ENGINES` (0.6.0) and skip on an older AbstractMusic.
- **The music metadata header is bounded, never dropped whole** (`server/audio_endpoints.py`). Over
  4 KiB, `X-AbstractCore-Music-Metadata` carries the keys that fit (what ran first: `model_id`,
  `model_id_source`, `backend`, `runtime`, `task`, the length, ...), with `truncated: true` and
  `omitted` naming the keys left out; it was absent.
- **`POST /v1/audio/music` answers JSON on request** (`server/audio_endpoints.py`). With
  `Accept: application/json` (and no `audio/*` type) the route returns `audio_base64`,
  `content_type`, `format`, `backend_id`, `model` and the whole `metadata`, uncapped; the audio
  bytes with headers remain the answer for `audio/*` and `*/*`.
- **A music task the host does not know is refused, not "install abstractcore"** (`capabilities/registry.py`,
  `server/audio_endpoints.py`). `llm.music.generate(task="foo")` and `POST /v1/audio/music {"task": "foo"}` are
  request refusals (`400`, `named_by_source: task`) naming the tasks the host takes: `text_to_music` (aliases
  `music`, `song`, `t2m`, `music_generation`), `lyrics_to_music` and `text_to_audio` (aliases `sound`, `sfx`,
  `sound_generation`, `audio_generation`). They were `501 not_implemented` with an install hint.
- **`lyrics_to_music` reaches the plugin as its own operation on every path** (`core/output_specs.py`,
  `providers/base.py`, `config/capability_defaults.py`). `generate(output={"task": "lyrics_to_music"})` and the
  server route folded it into `text_to_music`, while `list_operations` advertised it; the plugin now receives
  the task the request named. The generated item's task stays `music_generation`.
- **The host's `music_*` configuration keys are refused as request fields and route options**
  (`capabilities/registry.py`, `providers/base.py`). `music_duration_s=20` sent as a request field, or set as an
  `output.music` route option, reached the backend as an unread request field and changed nothing. It is now
  refused by name: `400` from the request, `409` (`named_by: stored_route`) from the route. `music_model_id` is
  no longer a request model selector (`model`, synonym `model_id`), and `model` and `model_id` that disagree
  are refused, as `provider`/`backend` already were.
- **`format` and `response_format` that disagree are refused** (`server/audio_endpoints.py`, `providers/base.py`)
  with `400`, as `seconds`/`duration_s` already were; `format` silently won.
- **A music backend whose runtime this install lacks is answered `501`** (`server/audio_endpoints.py`), as the
  docs said, when the plugin's error carries `dependency_missing` (AbstractMusic's
  `OptionalDependencyMissingError`, 0.6.2); it was `500`.
- **The music discovery routes list every task unless one is asked** (`server/app.py`). `/v1/audio/music/models`,
  `/providers` and `/provider-details` filtered on `text_to_music` by default, hiding the sound-effect models and
  providers that `/v1/capabilities/music/models` showed; `task` is now optional on both families alike.
- **Load-time body keys are not forwarded as request fields** (`server/audio_endpoints.py`). `device`,
  `torch_dtype`, `pipeline_class` and `revision` configure the capability core for the request and no longer
  travel to the backend as well. The unread `text_planner` body key is gone; `text_planner_mode` is the
  request field, forwarded to the plugin.
- **The recommended ACE-Step download names the route's backend** (`docs/recommended-models.md`):
  `abstractcore models download acestep ACE-Step/acestep-v15-xl-turbo-diffusers`.

## [2.43.2] - 2026-12-12

### Changed

- **Importing the tools no longer imports pandas** (`media/processors/text_processor.py`). The text processor
  imported pandas (and with it numpy and pyarrow) when the module loaded, and `abstractcore.tools.common_tools`
  loads it through `media/pdf_routing.py` -> `media.processors`: every process that only wanted the tool list
  (AbstractRuntime's default toolsets, AbstractAgent, a gateway's first runtime build) paid for it. pandas is now
  imported when the first CSV or TSV file is read. `PANDAS_AVAILABLE` says whether pandas is installed without
  importing it (`importlib.util.find_spec`); `text_processor.pd` still gives the pandas module (importing it then)
  or None. A pandas that is installed but fails to import is tried once per process: one `#FALLBACK` warning with
  the reason, then `PANDAS_AVAILABLE` is False, `PANDAS_IMPORT_ERROR` holds the reason (also
  `get_processing_info()["capabilities"]["pandas_import_error"]`), and CSV/TSV files are read with the `csv` module.
  Small differences from before: `pd` is not in `dir(text_processor)` nor in a star import until first use;
  `hasattr(text_processor, "pd")` imports pandas; setting `text_processor.pd = None` now reads CSV/TSV with the
  `csv` module (before, the file fell back to plain text with a `processing_error`).
  Measured (macOS, Python 3.11, 8 cores, other work running: load average 4.8-5.8): pandas took 0.49-0.55 s in a
  process that had already imported the gateway; `python -X importtime -c "import abstractcore.tools.common_tools"`
  went from 1.00-1.31 s to 0.47-0.48 s (`abstractcore.media.pdf_routing`: 0.53-0.66 s to 0.03 s); a bare process
  calling AbstractRuntime's `get_default_toolsets()` from 1.26 s to 0.79 s (median of 5); the gateway's first
  runtime build on a seed sized like a real install (9 accounts, 280 workflow files, 26,000 runs) from 2.55 s to
  1.78 s (median of 7 alternating runs each; paired difference 0.32-1.72 s, median 0.57 s). numpy is still
  imported on that path, by AbstractVoice's capability plugin.

### Fixed

- **CSV/TSV metadata says which parser read the file, and the `csv` fallback keeps quoted fields whole**
  (`media/processors/text_processor.py`). Tabular metadata carries `parser: "pandas"` or `parser: "csv"`. Without
  pandas, data rows were joined with the delimiter and no quoting, so `"Smith, John",Paris` came out as
  `Smith, John,Paris` (three fields); they are now written with the `csv` module's quoting, as pandas' `to_csv`
  writes them. Rows without a delimiter, quote or newline in a field read as before.

## [2.43.1] - 2026-12-12

### Fixed

- **Python starts in the macOS sandbox when its path goes through links** (`tools/sandbox.py`).
  A venv's `python3` is a link to its base interpreter, and a managed runtime (uv, pyenv,
  Homebrew) often reaches its release folder through a version alias such as
  `cpython-3.12-macos-aarch64-none`. The profile made the release folder readable but not the
  links on the way, so under the `allowed_only` posture every command that started the host's
  Python failed with `Operation not permitted`. The profile now allows the metadata (never the
  contents) of each link on the way to `sys.executable`, `sys.prefix` and `sys.base_prefix`.
  Linux (bubblewrap, Landlock) is unchanged.
- **`web_search` leaves out results nobody can open** (`tools/common_tools.py`). DuckDuckGo
  sometimes answers with an opaque relative redirect (`/go/v1/...`) instead of the page's
  address: `fetch_url` refuses it and the redirect itself answers 410. A result without an
  absolute `http(s)` URL is now dropped, the others are renumbered, and the payload reports
  `dropped_results` with a warning; when every result is unusable the search fails with a
  plain error instead of succeeding with links that lead nowhere. `skim_websearch` inherits
  this through `web_search`.

## [2.43.0] - 2026-12-04

Requires `abstractmusic>=0.3.0` (the `apple` and `gpu` settings: `abstractmusic[all-apple]` /
`[all-gpu]>=0.3.0`).

### Added

- **Download a model a capability plugin declares** (`abstractcore models download <backend> <model>`,
  `model_materializer.download`, the host download jobs and the gateway route above them), for example
  `abstractcore models download minimax-music3 AbstractFramework/minimax-music3-8bit` (the whole package) or
  `... MiniMaxAI/MiniMax-Music3` (only the component folders the backend reads). A plugin states what an explicit
  download fetches in its model declaration: `CapabilityRegistry.declare_models(capability, backend_id, {model_id:
  None | {"download": {"repo_id", "allow_patterns", "revision", "size_bytes", "requires"}}}, remote=...)`, read
  back in `declared_models(capability)[backend_id]["downloads"]`. `repo_id` defaults to the model id; it, the patterns
  and the revision are checked at declaration (Hugging Face's own repo-id rule; a pattern cannot leave the
  repository), and nothing is created in the cache for an invalid one. `requires` names other repositories the model
  loads, fetched by the same job. Only the plugin that registered a backend declares for it, and another plugin
  cannot register the same backend id again. A dry run states the repository, the files, the size, the repositories
  it requires and the exact calls; the probe and the outcome carry `download_plan`; every spelling of one declared
  model joins one download job. A model whose plugin states no download is refused with the plugin's own
  instruction, and nothing is downloaded unasked. After the download the plugin's verdict (`provider_details`,
  `metadata.cached_models`) decides: files it does not accept make the download `failed`, naming its reason.
  **Migration:** a plain iterable of model ids keeps working; AbstractCore 2.42.0 reads such a mapping as its model
  ids and downloads none of them. Hosts read downloads from `declared_models`.
- **Delete a model a capability plugin declares** (`abstractcore models delete <backend> <model>`,
  `delete_artifact` / `delete_blockers`, the delete jobs, `POST /acore/models/delete`): the delete resolves the
  model through its declaration to the Hugging Face cache folder of the declared repository and removes only that.
  Blocked (409 with `delete_blockers`, overridable with `force`) while a registry in this process holds the model
  loaded (`loaded`), while a backend cannot list what it holds loaded (`loaded_state_unknown:<backend>`, with the
  error text), while another declared model downloads the same repository (`shared_repository:<backend>/<model>`)
  or requires it (`required_by:<backend>/<model>`). The generic `abstractcore models delete huggingface <repo>`
  applies the same blockers to a repository a backend declares. A model the backend declares no download for is
  refused (`no_declared_download`), as is a remote backend's model (`remote_engine`). A model loaded in another
  process is not seen here; the host that runs it owns that check.
- **The server reports model declarations and resolves a selection.** Every capability discovery payload carries
  `declared_models` (with `downloads`; `GET /v1/capabilities`: per capability), and
  `GET /v1/capabilities/{capability}/selection?provider=&model=&route_backend=&route_model=` answers what
  `CapabilityRegistry.select` answers for those names (`backend_id`, `selected_model`, `declaring_backends`,
  `registered_backends`) or the typed refusal (400; 409 for a route's names), building no backend, under the
  discovery routes' credential rule.
- **Music model residency through AbstractCore** (`llm.music.load_resident_model`, `unload_resident_model`,
  `list_loaded_models`, `list_resident_models`): a call reaches the backend its `provider` (or `backend`) and
  `model` select, then the host's and the configured route's, as a generation does; a name that selects nothing is
  refused. The backend's record is returned as given (`error.code: "in_use"` while a generation runs on it); a
  backend that loaded another model than the one named is an error. `provider` and `backend` that resolve to the
  same backend agree, for residency and for a generation.

### Changed

- **A model listing says what can run now**: `CapabilityModelInfo.usable` and `.cached` (in
  `registry.list_models(...)` records and the server's model listings) when the plugin states them; a plugin that
  lists every model it declares (AbstractMusic 0.3.0) marks each one. **Migration:** a consumer that read a listing
  as "what can run now" keeps the records whose `usable` is not false; a record without `usable` keeps its old
  meaning (it can run).
- **The engine behind a music route is judged by its plugin** (`route_engines.route_engine_missing` on
  `output.music` / `output.sound`): for any registered local music backend, the plugin's `provider_details` record
  (`installed: false`, its detail) gives `engine_missing`, with this machine's install setting.

### Fixed

- **A capability-default row read back as a route no longer sends its annotations to the backend**
  (`clean_capability_route_default`). The rows AbstractCore returns (`list_capability_defaults()`,
  `get_capability_default()`, `annotate_route_availability`) carry annotations (`configured`, `derived_from`,
  `covered_by`, `route_unavailable`, `availability` ...); a host that handed those rows back as its scoped routes
  (the gateway, after saving a default) had them turned into route options, so a saved `output.music` default made
  every music request carry `configured=True` and a backend that refuses unknown fields answered 400. 2.42.0 is
  affected. The annotations are one statement (`CAPABILITY_ROW_ANNOTATIONS`, beside `CAPABILITY_ROUTE_FIELDS`)
  shared by the row builders and the cleaner; a top-level plugin field in stored data (`{"provider": "piper",
  "voice": "amy"}`) still becomes an option.
- **An interrupted download is never reported installed**: AbstractCore's own evidence of an unfinished download
  (its download marker, or `.incomplete` blobs) wins over a backend's verdict in the weights probe, so
  `models status` says "Download interrupted." and `models download` resumes it instead of answering
  `already_installed`.
- **`GET /v1/capabilities` and `registry.status()` follow the configured route**: `selected_backend` is what a call
  that names nothing gets, the `output.music` / `output.scene3d` route included, and a route naming no registered
  backend is reported in `selection_error`, as by the other discovery routes. Discovery asks the backend the route
  selects first.
- **A music listing's unknown `provider` is refused** (`GET /v1/audio/music/models`,
  `/v1/capabilities/music/models`, and `/v1/audio/music/provider-details`, which now takes `provider` and keeps that
  backend's record): 400 with `request_refused`, where it answered an empty list.
- **A download asked for a remote music backend answers `not_applicable`**, as its probe does.
- **The recommendations no longer advise the retired hosted ACE Music service**: a host that cannot run the
  recommended music model is pointed at `elevenlabs-music`, or `acemusic` with a self-hosted ACE-Step API server
  (`docs/recommended-models.md` regenerated).

## [2.42.0] - 2026-12-03

### Added

- **Choose a music or 3D backend by the name its plugin registers** (`capabilities/registry.py`). A host
  (`create_llm(..., music_backend=...)`, `capabilities_preferred_backends={...}`, `set_preferred_backend`) or a
  request (`llm.music.generate(..., provider=...)` or its synonym `backend=`, `output={"modality": "music", ...}`,
  `/v1/audio/music` and `/{provider}/v1/audio/music`, the scene3d equivalents) names a backend by its full id
  (`abstractmusic:minimax-music3`) or its short name (`minimax-music3`), in any case or `_`/`-` spelling. A backend
  a plugin registers is selectable at once, with no AbstractCore release.
- **A model named alone selects the backend that declares it.** `llm.music.generate(prompt, model=
  "AbstractFramework/minimax-music3-8bit")`, a body `"model"` on `/v1/audio/music`, or a host's `music_model_id` runs
  on the one registered backend that declares that model. Declared by several: the host's preference among them,
  else refused naming them. Declared by none: the host's (or the configured route's) backend receives it only when
  it runs any checkpoint, else refused naming the model.
- **One order of precedence**: what the request names, then what the host was constructed with, then the configured
  `output.<modality>` route, then the highest priority. A configured route never replaces nor refuses a backend or a
  model the request or the host names. A model named at the same level as its backend (request, host, or route) must
  be one that backend runs, else the call is refused naming that level; a lower level's model goes only to a
  backend that declares it.
- **`registry.declare_models(capability, backend_id, models, *, remote=None)` for plugin authors**: declare at
  registration the models each backend runs (an empty list: it runs any checkpoint and is never selected by a model
  alone). Routing by model builds no other backend and opens no connection. `registry.select(...)` returns the
  backend and model a call would use; `registry.declared_models(...)` and `registry.selection_problem(...)` report.
- **A refusal contract** (`capabilities/backend_selectors.py`). A request refused as asked raises an error carrying
  `request_refused = True`, `named_by` (`request`, `host` or `stored_route`) and `named_by_source`; read it with
  `refusal_attributes(error)`. These errors survive pickling. The server answers 400 (409 when its own
  configuration named the refused value) with `{"error": {"message", "type": "request_refused", "code",
  "request_refused": true, "named_by", "named_by_source"}}`; a plugin's exception carrying the same attribute is
  answered the same way.
- **What ran is reported.** A music result's `backend_id` is the backend AbstractCore selected, `model` the model
  the backend reports it ran (the model it was handed is `metadata["requested_model"]`), and `metadata` the backend's
  own report. `/v1/audio/music` adds `X-AbstractCore-Music-Backend`, `X-AbstractCore-Music-Model` and
  `X-AbstractCore-Music-Metadata` headers (printable ASCII, capped; the body is unchanged).

### Changed

- **No music format is forced**: without `format`, the backend's own default applies and its MIME type is reported.
- **Discovery reports a preference or configured route that selects nothing** (`selection_error`,
  `unused_preferences` in `status()`)
  and keeps listing what is registered, including a second plugin's backends; only generation refuses.
- **The server reuses its capability backends** and follows its configuration while it runs: a changed or removed
  route applies at once, without a restart, and a backend a request names is built once.
- **A host without a text model** (`create_capability_host()`, the server's capability core) offers plugins no text
  service, so AbstractMusic plans music with its own planner instead of failing.

### Removed

- **Music configuration from the environment**: `ABSTRACTMUSIC_BACKEND`, `ABSTRACTMUSIC_MODEL_ID`,
  `ABSTRACTMUSIC_DEVICE`, `ABSTRACTMUSIC_TORCH_DTYPE`, `ABSTRACTMUSIC_PIPELINE_CLASS`,
  `ABSTRACTMUSIC_NUM_INFERENCE_STEPS`, `ABSTRACTMUSIC_DURATION_S`, `ABSTRACTMUSIC_GUIDANCE_SCALE`,
  `ABSTRACTMUSIC_TEXT_PLANNER`, `ABSTRACTMUSIC_REVISION` and `ABSTRACTCORE_MUSIC_BACKEND` no longer configure the
  server; a stray one is listed as `ignored_environment`. **Migration**: set `output.music` with
  `abstractcore config`.

- **Static backend tables**: `music_selectors.MUSIC_BACKEND_IDS` / `MUSIC_BACKEND_NAMES`,
  `scene3d_selectors.SCENE3D_BACKEND_IDS`, and the registry-free form of `resolve_music_backend_id` /
  `resolve_scene3d_backend_id` (both now take `registered_ids=`). **Migration**: list registered backends with
  `registry.list_backend_infos(capability)`.

### Fixed

- **A named backend, model or preference is used, or the call fails naming it**: an unknown, ambiguous, blank or
  non-string name, a request selector in the query string, or an unread keyword (`backend_id`, `engine`) used to be
  ignored and another backend, possibly a remote service, served. **Migration**: correct a preference or selector to
  one of the registered names the error lists, or remove it to keep the highest-priority backend.
  **Migration**: a host `music_model_id` naming a checkpoint no backend declares now needs a named backend
  (`music_backend="acestep"`, `music_backend="diffusers"`). **Migration**: a request naming a backend this install
  does not register is answered 400, not 501.
- **AbstractMusic floor**: `abstractmusic>=0.2.2` (model declarations, refusal attributes). **Migration**: upgrade
  AbstractMusic with AbstractCore.

## [2.41.0] - 2026-11-29

### Changed

- **`shell_exec` and `shell_write_stdin` return a dict instead of text** (`tools/shell_tools.py`). The text they
  returned is now the `rendered` field, with a final "❌ …" line on a failure and a note when the session has no
  pipefail: code that used the returned string reads `result["rendered"]`, and a host tests `result["success"]`
  instead of reading the text. `shell_close` still returns text.
  - `shell_exec` returns `success`, `error` (a short sentence on failure, else null), `command`, `session_id`,
    `return_code` and `exit_code` (the same value), `pipefail`, `timed_out`, `session_ended`, `not_run`,
    `output_truncated`, `rendered` and, under a sandbox, `sandbox`.
  - `success` is false on a non-zero exit, on an exit code that could not be read, on a timeout, and when the
    command ended the session's shell (`exit 3`, `set -e` then a failure, a sourced script that exits; `exit 0` too,
    since the session's state is lost): "The shell session ended during this command (exit code N)", with the signal
    named when one killed it.
  - As in 2.40.0, the call waits `timeout` seconds, at most 600 and at least 1; 0, a negative or a non-numeric
    value means 120.
  - A refusal (an empty command, no sandbox, a session that could not start, a session closed because it could not
    be resynchronised after a timed-out command) is `{success: false, error, command, rendered}`.
  - `shell_write_stdin` returns `success`, `error`, `session_id`, `return_code` / `exit_code` (null unless the input
    ended the shell), `session_ended`, `output_truncated` and `rendered`. Input that ends the shell (`exit 3`) is a
    failure, and a refusal (no active session, a failed write) is `{success: false, error, session_id, rendered}`.
- **A failed `execute_command` says "Command failed"** (`tools/common_tools.py`, `tools/command_verdict.py`). A
  non-zero exit ends `rendered` with "❌ Command failed (exit code N)" and sets `error` to "Command failed (exit
  code N)", where both read "Command completed with non-zero exit code: N"; `success` is false as before. Code that
  matched the old sentence tests `success` or `return_code`. The result names the signal when one killed the shell,
  says "(no output)" when there was none, and has a new `pipefail` field (see Fixed).
- **The descriptions the model reads for `execute_command`, `shell_exec` and `shell_write_stdin` are rewritten**, so
  a stored copy of these tool definitions (a prompt snapshot, a test fixture) differs from 2.40.0's.
  - On macOS and Linux, `execute_command` and `shell_exec` say that pipelines use pipefail, tell the model never to
    pipe into `head` (`execute_command` adds that output is already previewed), and show how to keep a grep test
    from hiding a failure: `cmd | { grep pat || [ $? -eq 1 ]; }` accepts no match (grep's own errors still fail),
    and `cmd | { grep pat >/dev/null && echo y || echo n; }` tests for a match.
  - On Windows, `execute_command`'s description, guidance and examples are the `cmd.exe` ones: no pipefail promise
    and no POSIX grouping syntax.
  - `shell_exec` tells the model not to run a command that prompts (`read -p`, a `[Y/n]` confirmation) without
    giving its answer in the command (`echo y | cmd`). The tool's status line waits in the terminal's input queue
    while the command runs, so the prompt reads that line as its answer and carries on, and the call then waits out
    its timeout. `shell_write_stdin` and the timeout message say that only a process still waiting for input (a
    REPL, a later prompt of the same command) can be fed.
- **AbstractVision 0.3.39 is the floor** (base dependency, the `apple` / `gpu` settings and the `vision-*` aliases;
  it was 0.3.37). On Apple silicon, `abstractcore[apple]` now installs MLX-Gen 0.40.4 or later
  (`mlx-gen>=0.40.4,<0.41`); `mlx>=0.32.4` is unchanged. With MLX-Gen 0.40.3 or earlier (AbstractVision 0.3.37 and
  0.3.38 accepted 0.40.1 to 0.40.3), no Bonsai image generation could complete. AbstractVision 0.3.39 also lists
  the Bonsai binary 1-bit checkpoint (`prism-ml/bonsai-image-binary-4B-mlx-1bit`) as its own model. AbstractCore's
  vision routes and vision Python API are unchanged. An existing Apple install gets MLX-Gen 0.40.4 with
  `pip install -U "abstractcore[apple]"`. With `[gpu]` or no extra, the same command only moves AbstractVision to
  0.3.39: neither installs MLX-Gen.

### Fixed

- **A failing command in a pipeline fails `execute_command` and `shell_exec`** (`tools/common_tools.py`,
  `tools/command_verdict.py`, `tools/sandbox.py`, `tools/shell_session.py`, `tools/shell_tools.py`). Commands ran
  in `/bin/sh` without pipefail, so a pipeline reported its last stage's status: `cargo build 2>&1 | grep -E
  '^error' | head -60` failed to build and the tool said "Return code: 0" and "Command completed successfully".
  - `execute_command` on macOS and Linux: a command given as a string, sandboxed or not, runs in
    `/bin/sh -o pipefail -c` when that shell supports it (macOS, where `/bin/sh` is bash; Ubuntu's dash 0.5.12),
    else in `bash --posix -o pipefail -c`, else in plain `/bin/sh -c`. The choice is probed once per process; a
    probe that gave no answer is not remembered. Neither shell reads `$BASH_ENV`. The result's `pipefail` field
    says whether pipefail was on, and the rendered text says so when it was not.
  - `execute_command` on Windows: the command still runs in `cmd.exe` (the Windows sandbox runs a string command
    through its own launcher as before), which has no pipefail. `pipefail` is false and every finished command's
    result says that a pipeline reports its last command's exit code.
  - `shell_exec`: each session turns pipefail on at start, measures it in the session itself and turns it back on
    after every command and after a timeout. A shell that refuses it (for example after `exec dash`) is then
    reported as having none, and an unfinished measurement as unknown.
  - Exit 141 is explained in the result: a process killed by SIGPIPE, usually cut off by a stage such as `head`
    that stopped reading.
- **A long failing output keeps its end** (`tools/command_verdict.py`). The preview of a failing `execute_command`
  keeps the head and the tail of its output, since a failing command usually says why at the end (a successful one
  keeps its head, as before); `stdout` and `stderr` are still returned in full. A long failing or timed-out
  `shell_exec` output keeps its head and its latest output; omitted counts are on the normalised text.
- **`shell_exec` reports the status of the command it ran** (`tools/shell_session.py`). Each command runs in a
  `{ … }` group read as a whole.
  - A command line left open (a trailing `&&`, `||` or `|`, an unclosed `if` or quote) fails at once with a syntax
    error instead of reporting the previous call's status; a trailing `\` keeps its status.
  - Nothing the command defines (`exit() { :; }`, an alias) can change the reported status; an alias defined in a
    call applies from the next call.
  - History expansion is off (`!` is literal) and completion is off (a TAB reaches the command).
- **A shell that ends while a timed-out command is being interrupted is reported as ended**
  (`tools/shell_session.py`). The `shell_exec` call that follows a timeout first interrupts the session. When the
  shell ends during that interrupt (the timed-out command was `exec sleep 100`, an INT trap exits, the shell exits
  by itself, or the session is closed from elsewhere), the call reports an ended session with the shell's exit
  code or signal when known, `not_run: true`, and an error saying its command was not run.
- **On Linux, a shell session is kept after a timed-out command that has ended on its own**
  (`tools/shell_session.py`). The `shell_exec` call that follows a timeout interrupts the session and waits for a
  marker line. When the timed-out command was no longer running (it finished late, or its prompt had read the
  tool's status line and carried on) or was waiting in the shell's `read`, the shell reading the terminal lost
  the start of the marker line (bash) or the whole line (dash), on each of the three attempts. Since 2.40.0 that
  call failed after 15 seconds with "could not be resynchronised … (its foreground process kept running through 3
  interrupts)" although nothing was running, and the session was closed with its working directory and
  environment. A no-op line now precedes the marker line, so the call runs in the same session. macOS was not
  affected.

## [2.40.0] - 2026-11-27

### Added

- **Vision routes take memory modes, load-time quantization and video soundtracks** (`server/vision_endpoints.py`,
  `server/capability_generation.py`). Every image, edit, upscale and video route, and each job, declares `memory_mode`
  (`default`, `low`, `lowest`) and `quantize` (bits, or `none`); the video routes also declare `soundscape`, `music`,
  `generate_audio` and `audio_shift` (MiniMax-H3). They reach AbstractVision as typed request fields, and the backend
  decides what it honours: a value it refuses is answered with 422 and
  `{"error": {"code": "capability_not_supported", "field", "supported", "message"}}` before any model loads, and the
  refused request leaves nothing loaded or cached. A value the backend rejects as invalid (an unknown mode name, a
  top-level value and `extra` that disagree) is 400 `invalid_request`; a value of the wrong type is refused with 422
  `validation_error` and its `field` (400 on a form). `extra` reaches the backend unchanged; a key named like an option is that option only for
  a backend that lists it. The OpenAI-compatible remote lane forwards requests as before and refuses the typed fields
  with 422 (`supported: []`).
- **Video responses describe their soundtrack** (`audio`, AbstractVision's `audio_summary()`: `present`, `sample_rate`,
  `channels`, `codec`, `muxed`, `duration_seconds`, and the track as `wav` when the engine could not mux it;
  `{"present": false}` without one), on each item and at the top level. `memory_mode_used` is the memory mode the
  backend recorded for the run. A succeeded job's `result` is the synchronous response body; a failed job carries the
  synchronous route's `error_code` (`capability_not_supported` with `error_field` and `error_supported`, or
  `invalid_request`).
- **Cancelling a vision job** (`POST /v1/vision/jobs/{job_id}/cancel`, 404 for an unknown job). The job's cancel event
  is the backend request's `cancel_event`: MLX-Gen stops at its next step and the job ends `cancelled`. A synchronous
  request is cancelled the same way when its client disconnects.
- **Vision discovery lists what each model honours** (`GET /v1/vision/models`): every entry carries `memory_modes`,
  `supports_audio` and `audio_fields`, and its `routed_model` is what a request sends to run it on the backend it
  states (an MLX-Gen package found in the cache is published as `mlx-gen/<repo>`, no longer as the bare repo id the
  router sends to Diffusers); `memory_modes_by_provider` and `defaults` (per task, the model a request that
  names none runs in process, listed as `default`) are added, and `detail=true` relays AbstractVision's measured
  `memory_peaks` for each entry as it returns them. `llm.vision.memory_peaks(model)` reaches the same
  call from Python.
- **MiniMax-H3 in the downloads catalog** (`assets/model_downloads_catalog.json`): `AbstractFramework/minimax-h3-8bit`
  (the row's pre-selected package), `-bf16` and `-4bit`, sizes and revisions read from the Hugging Face API, each with
  mlx-gen's measured `default`-mode footprint as `resident`. The packages are `gated` (a new catalog artifact field) under
  the MiniMax H3 Community License; the row is never a starter nor a `--recommended` download, so nothing downloads it
  implicitly.

### Changed

- **The vision test images carry no location or serial number.** The GPS data of four images and the camera serial
  number of one were blanked in place in `tests/vision_examples/`; every other byte, including the pictures
  themselves, is unchanged. The Portkey provider's notes no longer name a specific gateway.
- **In-process vision generation runs one request at a time** (`server/vision_endpoints.py`), across the synchronous
  routes and the jobs: a synchronous request waits for its turn, and a job is refused with 409 while a generation runs.
  The remote lane is not limited.
- **A configured vision route's options are split into backend settings and request defaults** (one table per backend
  kind). Backend settings (`base_model`, `device`, upstream paths, ...) only build the backend and no longer reach the
  request's `extra`; every other option (`steps`, upscale `resolution`, `memory_mode`, ...) is a request default for
  requests that name the route's model or none, on the synchronous routes and the jobs alike, and the backend checks
  it like a request value.
- **`POST /acore/models/load` preloads a vision model with its route's `memory_mode` and `quantize` defaults** (checked
  by AbstractVision as a request's are; a default the model cannot honour is refused with the structured 422, leaving a
  model already loaded as it was) and pins
  it, so a request naming nothing runs on that instance; a pinned model is never evicted. The loaded state
  `GET /acore/models/loaded` reports is the backend's own `has_loaded_model()`: a `low` or `lowest` run drops the model,
  and a pinned model dropped that way keeps its pin and is loaded again by its next request.
- **Every HTTP error body has `error.code`** (`server/app.py`), and `error.field` when one field is at fault; a structured
  detail passes through with the status's code added when it has none.
- **The upscale routes pass `quantize` to SeedVR2 as sent** (an integer as bits): the backend decides, and `none`,
  `0`, `false`, `off` and `no` load it unquantized; the server's own list of accepted widths is gone.
- **AbstractVision 0.3.37 is the floor** (base dependency, the `apple` / `gpu` settings and the `vision-*` aliases).

### Fixed

- **No vision or residency response carries a filesystem path** (`server/vision_endpoints.py`). A model loaded from a
  local folder is listed by the folder's name (`diffusers/<name>` selects it again) and a configured local default
  as `default`; cache and snapshot
  directories are no longer published, and an unexpected engine error returns its type only (the server log has the
  message).
- **A video model a request loaded is listed under its task**: `GET /acore/models/loaded?task=text_to_video` left out
  a loaded MiniMax-H3 or Wan model.
- **A refusal the vision backend raises is 422, not 500.**
- **A refused `NaN` no longer breaks the validation error response** (`server/app.py`).
- **The OpenAI API is recognised by AbstractVision's rule** (`looks_like_openai_api`: the parsed host is
  `api.openai.com` or a regional `*.api.openai.com`), not a substring of the URL.
- **A model a failed or cancelled run left loaded is listed and can be unloaded**: the server keeps a backend after its
  run when the run succeeded or the backend still holds its model, and only a request refused before anything loaded
  leaves no entry.
- **A local engine missing or outside AbstractVision's version bounds is 501 with AbstractVision's message** (MLX-Gen:
  `mlx-gen>=0.40.1,<0.41` with AbstractVision 0.3.37, `mlx-gen>=0.40.3,<0.41` from 0.3.38, and `mlx>=0.32.4` on
  macOS).
- **A gated Hugging Face repository is reported as gated** (`download.py`). `GatedRepoError` subclasses
  `RepositoryNotFoundError`, so a gated model was reported as not found; the message now names the model page where the
  licence is accepted and the token to retry with.
- **A shell session never returns a previous command's output after a timeout** (`tools/shell_session.py`). A
  timed-out command that kept running through the interrupt could leave its output to the next command. The session
  now interrupts again with a new sync marker until one is seen, and is closed when none is (that call reports it and
  the next `shell_exec` starts a new session). The terminal is also set up before the shell starts: on a loaded machine
  the shell could echo every command it ran into the output.

## [2.39.0] - 2026-11-25

### Added

- **Commands run sandboxed on Windows under every workspace posture** (`tools/sandbox.py`,
  `tools/sandbox_windows.py`). "Deny everything, allow listed workspaces" and "Allow everything,
  refuse listed workspaces" with a read-only default no longer refuse every command:
  `host_sandbox_kind` is `windows-restricted-token` for both postures. Under both, writes are
  limited to the read & write rows, the run's private workspace and its `.tmp`: the command's
  restricted token runs at an integrity level between Low and Medium (so every write elsewhere,
  the registry included, is refused) and those folders are labelled for it, once. A folder one
  run may write stays read-only to every other run's command that can reach it. "Deny
  everything" refuses the user's data computed from the machine: the profile, and on each fixed
  drive the drive itself or each folder at its root that the user may change (not `Windows`,
  `Program Files*`, `ProgramData`), plus the user's recycle bin folder; the host's own Python
  stays readable. Limits (Git Bash, folders and registry keys Windows labels Low, what the user
  cannot change) are listed in `abstractcore/tools/README.md` (*Command sandbox*, Windows).
- **Drives the Windows sandbox cannot protect are reported** (`sandbox.windows_unprotected_volumes`).
  A drive without permissions (FAT, exFAT) or a network share: where writes are limited to the
  rows, a command's result says so (`sandbox.unprotected`, `sandbox.unprotected_note`, the
  `Sandbox:` line); a refused or read-only row there stops the command with one line naming it.

### Removed

- `WINDOWS_ALLOW_LIST_UNEXPRESSIBLE` and `WINDOWS_READ_ONLY_UNEXPRESSIBLE` (`tools/sandbox.py`):
  nothing is refused for its posture on Windows any more.

### Fixed

- **git runs in rows inside a refused folder on Windows** (`tools/sandbox_windows.py`). A refused
  folder with a row inside it could not be listed, and git stopped with "unable to get current
  working directory" wherever a folder on the way had a name that could be a short (8.3) name (a
  `src` row in a refused project). Such folders now list the names directly inside them (never
  their content); folders carved by 2.38.0 are rewritten in place at the next command.
- **A folder can change its role between runs** (`tools/sandbox_windows.py`). A folder made inside
  a refused folder after a first command, then listed read & write or read-only (or on the way to
  a deeper row), answered "Access is denied"; it now takes its new role, and a row that is no
  longer listed is refused again.
- **What a command makes in a read & write row inside a refused folder is fully its own**
  (`tools/sandbox_windows.py`), its permissions included: `icacls` on it works, as do programs
  that set permissions on what they create (`tempfile.mkdtemp`, hence `python -m venv` and
  `pip install`). The row folder's own permissions stay closed to the command.
- **A sandboxed command can no longer stop every later command** (`tools/sandbox_windows.py`). The
  launchers' lock was a named object of the session, which any command could hold (every later
  launch waited) or create with a refusing access list (every later launch failed). It is now a
  file in the launcher's state folder, which every policy refuses; a launch waits for it at most
  10 minutes and then says which process holds it.
- **The launcher's state is refused to every command** (`tools/sandbox.py`), read & write by default
  included. Another run's read & write folder no longer depends on the launcher's list to stay
  read-only (`tools/sandbox_windows.py`): each such folder also refuses writes to one of 256
  bucket identifiers, held by every other run whose writes are limited unless one of its own
  rows shares the bucket; this also refuses a command that was already running when the folder
  was first listed. A lost or damaged list is started again on its own.
- **Reparse points that are not links are refused** (`tools/sandbox_windows.py`). Inside a
  refused folder that has a row in it, a cloud file placeholder (OneDrive) or an app alias was
  skipped like a junction and stayed readable. Only links (junctions, symbolic links), which a
  lookup follows to a target with its own rules, are left alone now. Paths longer than 260
  characters are handled whether or not Windows' long paths are enabled.

## [2.38.0] - 2026-11-24

### Added

- **Commands run sandboxed on Windows** (`abstractcore.tools.sandbox`, `abstractcore/tools/sandbox_windows.py`).
  `execute_command` and the other process-spawning tools were refused on Windows ("unsupported platform"),
  because the command sandbox had macOS and Linux backends only. Windows has its own: the kind
  `windows-restricted-token` ("Windows restricted token"), for runs set to "Allow everything, refuse listed
  workspaces" with read & write by default. Each command starts with a restricted token, in a job that ends
  with it, behind a small launcher run by the host's interpreter; the run's workspaces are enforced by entries
  in the folders' access lists, written once per folder and inert for every other program. A refused folder
  and the built-in refusals are closed to the command and everything it starts, a read-only row refuses every
  write, and the run's own folder inside a refused data folder stays usable. A string command runs through
  `%ComSpec% /c`, as it does unsandboxed.
  - `host_sandbox_kind("any_except_denied")` returns `windows-restricted-token` on Windows;
    `host_sandbox_kind("allowed_only")` returns `none` there, and a run with a read-only default is refused:
    a restricted token cannot express either, and the refusal says which
    (`WINDOWS_ALLOW_LIST_UNEXPRESSIBLE`, `WINDOWS_READ_ONLY_UNEXPRESSIBLE`). A host that allowed unsandboxed
    commands runs them unsandboxed, as on Linux with Landlock.
  - New public names: `KIND_WINDOWS`, `windows_rules(spec)`, `windows_policy(rules)`.
  - Limits, documented in `abstractcore/tools/README.md` (*Command sandbox*, Windows): Windows' own TLS
    (`curl.exe`, `Invoke-WebRequest`, .NET) and Store app aliases are not available to a restricted token;
    the sandbox shapes file access and does not stop a command from asking another service of the user's
    session to act for it; a rule on a folder whose permissions the user cannot change is not written and the
    command does not run (exit code 126).

### Fixed

- **The sandbox's path rules follow the platform** (`sandbox._under`, `path_readable`). Nested rows were
  compared with `/` separators and exact letter case, so on Windows no path was ever "under" another:
  `path_readable`, which scopes `browser_probe`'s local pages to the run's workspaces, answered wrongly there.
  Paths are compared by the platform's own rules (separators, and letter case on Windows), `\\?\` spellings
  resolve to the same folder, and a path that names a data stream or a device, or that the host cannot
  resolve, is rejected as a malformed stamp.

## [2.37.0] - 2026-11-23

### Added

- **Thinking Machines Inkling family in the capability registry** (`assets/model_capabilities.json`,
  `assets/architecture_formats.json`). Inkling 2 Mini, Inkling 2 Small, Inkling and Inkling Small resolve to
  their entries (`inkling-2-mini-26b-a3b`, `inkling-2-small-594b-a17b`, `inkling-975b-a41b`,
  `inkling-small-276b-a12b`) from the plain names (`inkling-2-mini`, `inkling`, ...), the published repository
  names (`thinkingmachines/Inkling-2-Mini`, `thinkingmachines/Inkling-2-Small-MXFP8`,
  `thinkingmachines/Inkling-NVFP4`, ...) and GGUF or MLX re-packagings, and to the new `inkling` architecture.
  Tool calling is native, so OpenAI-compatible servers running vLLM or SGLang with `--tool-call-parser inkling`
  receive the tools in the request's `tools` field and return parsed `tool_calls`. Reasoning arrives in
  `message.reasoning`. `thinking` maps to `reasoning_effort`: `minimal`, `low`, `medium` and `high` on every
  model, plus `xhigh` on Inkling 2; `thinking="off"` sends the lowest effort, because no Inkling effort value
  turns reasoning off. Entries declare a 1,048,576-token context, image input (and voice and sound input on
  Inkling and Inkling Small), and `max_output_tokens` 32,768. An Inkling release the registry does not list yet
  (`thinkingmachines/Inkling-3-...`) gets native tool calling from the architecture, and a model whose name only
  contains the word (`twinkling-7b`) is not read as an Inkling model.
- **`nvidia/Qwen3.8-27B-NVFP4-QAD` is an alias of `qwen3.8-27b`** (`assets/model_capabilities.json`), so
  NVIDIA's quantization-aware-distilled NVFP4 build resolves to the registered model by name.
- **Chunks that carry the pieces of a native tool call are marked** with
  `chunk.metadata["tool_call_delta"] = True` (OpenAI-compatible, OpenAI and Anthropic streams). You can use it
  to show that a call is on its way; time to first token counts the first marked chunk.

### Changed

- **A native tool call the model did not finish is reported, not delivered** (`providers/native_tool_calls.py`,
  `providers/base.py`). When a model stops in the middle of a call, usually at `max_output_tokens`
  (`finish_reason: "length"`), its arguments are not a JSON object. Such a call used to come back as a tool
  call with empty arguments (`{}`), which an agent could execute. It is now left out of `tool_calls`, streamed
  or not, and reported in `metadata["unparsed_tool_call"]` (`format: "native"`, everything the model wrote, and
  `reason: "unclosed"` or `"unparseable"`) with `metadata["tool_call_error"]` and a warning, the same way an
  unparsed text tool call is reported. A call without arguments (`""`, `null` or `{}`) is delivered as before.

### Fixed

- **Troubleshooting covers announced but missing tool calls** (`docs/troubleshooting.md`). When a server
  reports a model under a name the registry does not know, tools are sent in prompted mode, and servers that parse
  tool calls per model (vLLM or SGLang `--tool-call-parser`) return no call. The guide shows how to check the
  resolved `tool_support` and how to fix it.
- **Streamed native tool calls arrive complete** (`providers/native_tool_calls.py`,
  `providers/openai_compatible_provider.py`, `providers/openai_provider.py`,
  `providers/anthropic_provider.py`). With `stream=True`, OpenAI and OpenAI-compatible servers (vLLM, LM Studio,
  OpenRouter, Portkey) send a tool call as a named first delta followed by fragments of its arguments, and
  Anthropic sends a call's input in pieces. Each call is now delivered once, complete:
  - OpenAI-compatible and OpenAI streams join the fragments by index and deliver the calls on the chunk that
    carries the `finish_reason`, as `{"id", "type", "name", "arguments": "<JSON string>"}`; parallel calls
    arrive together and in order, and an OpenAI-compatible stream that ends without a finish reason still
    delivers its calls on a last chunk.
  - Anthropic streams deliver each call when its content block ends, and a tool without arguments arrives
    with `"arguments": "{}"` (it used to be missing).
  - OpenAI streams no longer repeat, on the chunk that carries the calls, the text already streamed in that
    turn.

  A streamed call carries the same name and argument values as the non-streamed one. If you assembled
  `delta.tool_calls` fragments from `chunk.tool_calls` yourself, use the complete call, or read the raw deltas
  from `chunk.raw_response`.

## [2.36.0] - 2026-11-18

### Added

- **Text embeddings are part of the recommended starter set** (`embedding.text`, selector `embeddings`): Qwen3
  Embedding 0.6B on AbstractCore's embedder (1024-dimension vectors). A fresh install is seeded with it, and
  `apply-recommended` fills an empty embedding route with it. A store seeded by an earlier version is not changed
  on its own, and the embedder's built-in fallback for a store with no embedding route stays all-MiniLM-L6-v2, so
  vectors already stored keep matching.
- `CircuitBreakerOpenError` (a `ProviderAPIError`): raised when a provider's circuit breaker refuses a call. It
  carries `retry_after_s` and `retryable = False`.

### Changed

- **The recommended text model on an NVIDIA GPU follows the total GPU memory** (`model_catalog.CUDA_TEXT_TIERS`):
  Qwen3.8 27B on LM Studio (`qwen/qwen3.8-27b@q4_k_m`) from 22 GiB, counted across all GPUs, and Qwen3.5 9B below.
  The recommendations matrix lists the two NVIDIA classes.
- **`apply-recommended` replaces a value written by the fresh-install seed** when the full host reading recommends
  another one (the seed runs without a GPU probe, so an NVIDIA host is seeded the portable text model). A route you
  configured yourself is kept, as before.
- **The circuit-breaker error names its cause**: the provider's last error (status, message, URL) and the seconds
  until the next attempt.
- **The CUDA memory reading sums every GPU** (`utils/memory.py`), like the host profile.

### Fixed

- A half-open circuit breaker whose probe calls ended without a counted result (endpoint unreachable, cancelled)
  starts a new round of probes after the recovery pause instead of refusing every later call.
- An image or video route reads as downloaded whether its model is stored as `<repo>` or as AbstractVision's routed
  name `<engine>/<repo>` (for example `diffusers/black-forest-labs/FLUX.2-klein-4B`).

## [2.35.2] - 2026-11-14

### Fixed

- Hugging Face catalog searches use bounded summary pages without per-result or curated-repository metadata fanout. A shared credential-scoped cooldown honors quota responses across queries; cached results remain available. Full metadata is explicit through `detail_repo` or `models catalog --detail-repo org/repo`. Missing sizes remain unknown or labelled estimates. Discovery uses finite transport limits and leaves download clients unchanged.

## [2.35.1] - 2026-11-10

### Changed

- **AbstractVision 0.3.36 is the floor** (base dependency, the `all-apple` / `all-gpu` extras and the `vision-*`
  extras): the release proven on Linux NVIDIA and processor-only hosts and on Apple silicon (CPU float32 default,
  8-bit GGUF first on CUDA, trimmed Diffusers downloads, `GpuOutOfMemoryError`), whose one-shot commands run on
  the machine's own engine with FLUX.2 [klein] 4B in 8 bits by default.
- **AbstractVoice 0.21.1 is the floor** (base dependency and the `all-apple` / `all-gpu` extras): 0.21.0's
  `gpu` extra added a second cuDNN wheel next to torch's on Linux and every CUDA convolution failed with
  `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH` once abstractcore's `gpu` extra (vllm, torch 2.13) was in the
  same environment; 0.21.1 keeps cuDNN Windows-only.
- **lxml up to 6.x** (`lxml>=4.9.0,<7.0.0`, backlog 0886): lxml 5 has no CPython 3.14 wheels, so a plain
  `pip install abstractcore` on Python 3.14 tried to build it from source and failed without the libxml2
  headers; 6.1 ships them. BeautifulSoup's `lxml` and `xml` parsers are unchanged.
- **vLLM on cards older than Ampere** (`docs/prerequisites.md`): measured on a Quadro RTX 5000 (compute
  capability 7.5) with vLLM 0.30.0, the version `abstractcore[gpu]` resolves: it falls back to float16 by
  itself and uses its Triton attention backend; 236 tokens/s on Qwen2.5-0.5B through `create_llm("vllm")`.
  No flag and no other version needed.

### Fixed

- **A release inside Context7's refresh window no longer ends with a failed job** (`.github/workflows/release.yml`,
  `context7-refresh.yml`). Context7 allows one re-index per project every 10 days; the 2.35.0 release asked two days
  after the previous refresh and the last job of the run failed with `HTTP 400 too-early` although everything was
  published. That answer is now a notice on the run (Context7 re-indexes on its own schedule, and the on-demand
  workflow can be run after the window); any other non-200 answer still fails the job visibly.
- **`pip install "abstractcore[gpu]"` on a Linux NVIDIA host now runs GGUF models on the GPU**
  (`abstractcore/utils/llama_cuda_swap.py`). PyPI carries `llama-cpp-python` as a source build only, so pip
  resolved abetlen's prebuilt *processor* wheel and every GGUF model ran on the CPU while PyTorch saw the
  card (`llama_supports_gpu_offload()` False; on a Quadro RTX 5000 a 4B Q4_K_M answered in 9 s on the
  processor, 0.7 s on the card). The CUDA builds live on abetlen's
  own index, which a pip extra cannot name, and are too large for PyPI. The one-line installers already
  swapped the CUDA build in; AbstractCore now does the same swap itself, once per environment, before its
  first `import llama_cpp` on an x86_64 Linux host where `torch/version.py` says CUDA 12 or 13 and
  `nvidia-smi` reports a driver new enough (525 / 580): the installers' command (`pip`, or `uv pip` when the
  environment has no pip, `--no-index --no-deps --find-links <index>/<cu130|cu125>/llama-cpp-python/`, the
  installed version), one line on the console before and one after, whatever the log level, the outcome written to
  `llama_cpp/.abstractcore-cuda-swap.json` so a failed swap is not retried at every load. A host set up by
  the installer has the CUDA build already and nothing runs. When the swap cannot happen (offline,
  read-only site-packages, no driver, `ABSTRACTCORE_LLAMA_CUDA_SWAP=0`) GGUF stays on the processor and the
  HuggingFace provider's runtime info (`llama_cuda_swap`) and a warning say why. Proven from a bare `uv pip`
  install on the GPU host: the swap ran by itself in 0.8 s and the next answer came from the card; a second
  process ran no swap. Tests: the swap runs once with the right build for torch's CUDA major (both the plain and the
  annotated `cuda = '13.0'` forms of `torch/version.py`) and never again; never on a CUDA build; never with
  the opt-out, without a CUDA torch, or with a driver too old; a failed swap is recorded and not retried.
- **A process that embedded with a GGUF model no longer aborts at exit on Apple silicon**
  (`abstractcore/embeddings/manager.py`, `release_shared_gguf_embeddings_at_exit`). After every call had
  succeeded, the interpreter died in `exit()` with `ggml-metal-device.m: GGML_ASSERT([rsets->data count] ==
  0)` (exit code 134): the llama.cpp context was freed during module teardown, after the Metal device.
  The resident GGUF encoders are now closed by an `atexit` handler, before teardown (verified with
  `CompendiumLabs/bge-small-en-v1.5-gguf` on Apple silicon).
- **Install hints on a processor-only Linux host say what works.** With no llama.cpp installed, the hint
  for GGUF models said `pip install "abstractcore[gpu]"`, which compiles llama-cpp-python from source
  (PyPI has no wheel) and, on a host without a card, installs the CUDA stack for nothing. On Linux the hint
  now names the AbstractCore installer, which adds the prebuilt build for the machine (then the CUDA swap
  above), and says that the `gpu` setting alone builds from source; still only the three settings as pip
  targets. `huggingface_hub` is part of the light set (`abstractcore models download` failed on a plain
  install with the same `gpu` hint; a missing one now reads as a broken install to repair).

## [2.35.0] - 2026-11-10

### Added

- **Context7 re-indexes the user docs after each release** (`.github/workflows/release.yml`, `context7.json`). Once the
  release is on PyPI the workflow asks Context7 to re-index this repository, so coding agents reading AbstractCore
  through the Context7 MCP see the published version. `context7.json` limits the index to the user docs
  (`docs/`, the README and the llms files), keeping the backlog, ADRs, reports and sources out. The only credential
  is `CONTEXT7_API_KEY` in the GitHub environment `context7`; without it the job reports a warning and does nothing,
  and required reviewers on that environment turn the refresh into an approved step. The same step runs on demand
  from the Actions tab (`context7-refresh.yml`) after a docs-only change.
- **Current vendor lineups are in the capability registry** (`assets/model_capabilities.json`,
  `assets/architecture_formats.json`), so an `input.image`, `input.video` or `input.voice` route can name them instead
  of the text-only architecture default. New entries, each read from the vendor page or Hugging Face card on 2026-11-07:
  - OpenAI `gpt-6-astra`, `gpt-6-sol`, `gpt-6.1-sol`, `gpt-6.1-terra`.
  - Anthropic `claude-fable-5-1`, `claude-mythos-5-1`, `claude-opus-5-5`, `claude-sonnet-5-5`.
  - xAI `grok-4.7`, `grok-4.6`, `grok-4.5`, `grok-4.3`, `grok-4.20-0309-reasoning`, `grok-4.20-0309-non-reasoning`,
    `grok-4.20-multi-agent-0309`, `grok-build-0.1` (alias `grok-code-fast-1`), with the published alias lists.
  - Qwen `qwen3.8-2.4t-a95b` (open weights), hosted `qwen3.8-max`, `qwen3.8-flash`, `qwen3.8-omni-flash`.
  - Liquid AI `lfm3-vl-2b`, `lfm3-audio-2b`, `lfm3-omni-2b`; Spark `spark-x2.5-4b`, `spark-x2.5-1.7b`, `spark-x2.6-1.7b`,
    and the complete official XHToken repo, Ollama tag and GGUF aliases on every Spark X2.5/X2.6 size.
  - DeepSeek `deepseek-v4.1-flash`, `deepseek-v4.1-flash-1017` (alias `deepseek-flash`); Z.ai `glm-5.3`, `glm-5.3-flash`
    (alias `glm-5.3-flashx`); MiniMax `minimax-m2.7`, `minimax-m3.1-flash`, with `minimax-m3` gaining video input and
    every MiniMax M2/M2.1/M2.5/M3 entry its official, unsloth, lmstudio-community, bartowski and NVIDIA repo aliases.
  - Moonshot `kimi-k3`, `kimi-k3.1-pro`, `kimi-k2.7-code`, `kimi-k2.5`; Baidu `ernie-5.5-flash-base`, `unlimited-ocr-2`.
  - Prism `ternary-bonsai-27b`, the Bonsai 2 family (`ternary-bonsai-2-27b/9b/4b/2b`), the 1-bit `bonsai-8b/4b/1.7b` and
    `ternary-bonsai-8b/4b/1.7b`, each with its gguf, mlx and unpacked repo aliases.
  - NVIDIA `nemotron-3-ultra-550b-a55b`, `nemotron-3.5-lightning-30b-a3b`, `nemotron-3.5-bolt-74b-a9b`,
    `nemotron-3.5-bolt-e4b`, `nemotron-3.5-super-vl-120b-a12b`, `nemotron-nano-9b-v2`, `nemotron-nano-12b-v2-vl`,
    the `nemotron-3-embed-1b` and `nemotron-3.5-embed-1b` embedders, `nemotron-3.5-transcribe-30b-a4b` (voice in),
    `nemotron-3.5-parse` and `nemotron-parse-2.0` (document OCR).
  - Gemma 4 `-it` entries alias Google's `-it-assistant` and QAT (`q4_0-gguf`, `w4a16-ct`, `unquantized`) repos, and the
    `qat`, `unquantized`, `ct`, `mobile`, `transformers` and `wNaM` packaging tokens strip like any other variant suffix.
- Transcription language facts: `generate(..., output={"task": "transcription"})` records `language` (what the engine was told; `None` = it detected the language) and `detected_language` (what it reported) in the transcript's metadata, through the audio facade's `transcribe_detailed` (`AudioCapability` may implement it — AbstractVoice does; a backend with `transcribe` only reports neither). `POST /v1/audio/transcriptions` on a local engine answers `{text, language, detected_language}`.
- **AbstractCore installs in one line, with no admin rights and no Python needed** (`scripts/install.sh`,
  `scripts/install.ps1`). `curl -LsSf https://abstractframework.ai/core/install.sh | sh` on macOS and
  Linux, `powershell -ExecutionPolicy ByPass -c "irm https://abstractframework.ai/core/install.ps1 | iex"`
  on Windows: the script gets uv when it is missing and Python 3.12 through uv, picks the install
  setting from the machine (Apple Silicon with macOS 14 or later: `abstractcore[apple]`; an NVIDIA
  card or ROCm: `abstractcore[gpu]`; anything else: the light install), and installs AbstractCore
  alone as a uv tool, pinned to this release, with the `abstractcore`, `abstractcore-config`,
  `abstractcore-chat` and `abstractcore-endpoint` commands and the apps on PATH. It never starts a
  compiler: llama.cpp comes from upstream's prebuilt Metal or CPU build, and the two optional
  packages without wheels (echo cancellation, stable-diffusion.cpp) are left out. With an NVIDIA
  card the `gpu` setting then gets llama.cpp's CUDA build matching PyTorch's CUDA (`cu130` or
  `cu125`; on Windows `cu130`, `cu132` or `cu125`), kept only when it loads the way AbstractCore
  loads it and `llama_supports_gpu_offload()` is True, else the CPU build with the reason (ROCm
  included). On Windows the `gpu` setting also gets PyTorch's CUDA build for the driver. Every step prints its command; `--print`
  shows the plan and changes nothing; running it again upgrades in place and keeps the setting;
  `--profile`, `--pin VERSION|latest` and `--from PATH` choose otherwise. On a machine where
  AbstractFramework's installer already provides the `abstractcore` command, it stops and says so
  (a standalone AbstractCore beside the framework's gateway tool is not supported). A `curl | sh`
  cut mid-download runs nothing (the script runs from one function called on its last line); an
  `nvidia-smi` that does not answer is named as the reason; the summary names what the prebuilt-only
  rule leaves out (echo cancellation, stable-diffusion.cpp); Windows takes `-DryRun` and `-Verbose`.
  See [One-line install](docs/installation.md#one-line-install).

### Changed

- **Console theme copy regenerated from ui-kit 0.9.27** (`abstractcore/console/themes.py`,
  `abstractcore/console/theme_sync.py`). The colours and fonts are unchanged; the recorded kit version and the floor
  the theme test checks against (`KIT_THEME_FLOOR`) move to 0.9.27, the kit the apps are built on.

### Fixed

- **A settings file that cannot be parsed stops the program instead of being renamed and replaced by defaults**
  (`abstractcore/config/manager.py`, `abstractcore/config/provider_profiles.py`, `abstractcore/server/app.py`). The
  loader raises `ConfigParseError` with the file path and the parse error (`OSError` when the file cannot be read);
  the file is never copied to `abstractcore.json.corrupt-<ts>.bak`, never shadowed by default settings, and no later
  save can overwrite it. A provider profile's family is accepted as written while the provider registry is still
  importing (it is validated when the profile is used), so a load that happens during `import abstractcore` no
  longer fails. The `abstractcore config` CLI prints the error and exits with status 1, and the server refuses to
  start on such a file instead of coming up with no settings. `ConfigParseError` is exported from
  `abstractcore.config`.
- **GGUF and MLX re-packagings of a registered model resolve to its entry** (`architectures/detection.py`). An
  Ollama or LM Studio quant tag after the repo name (`unsloth/Qwen3.8-27B-GGUF:Q4_K_M`, `hf.co/...:UD-Q4_K_XL`,
  `...:latest`), the `OptiQ-4bit`, `oQ4e` and `i1` quantizer markers, bartowski's and mradermacher's `Org_Model-GGUF`
  repo names, and a re-packaged tail whose base alias is declared only as `org/Model` (the dated Mistral and
  Devstral names) all resolved to nothing and fell back to the text-only architecture default. They now reach the
  registry entry of the model they wrap; a dedicated FP8 or GGUF entry still wins over its parent, and a
  speculative-decoding drafter still does not inherit its target.
- **MCP handshake accepted by every schema-validated server** (`abstractcore/mcp/client.py`). `initialize` now
  declares `capabilities: {}` as the specification and the reference client do; the previous envelope sent five
  capabilities set to `null`, which strict servers such as Context7 refused ("Invalid input: expected record,
  received null"), so their tools never reached the model. A `404` to a request carrying `MCP-Session-Id` now
  starts a new session with a fresh `initialize` and replays the request once, as the Streamable HTTP transport
  requires after a server restart. `McpHttpError` carries `status_code`.
- **An unreachable endpoint is reported as such, never as a spent timeout** (`abstractcore/providers/base.py`,
  `abstractcore/core/retry.py`, `abstractcore/exceptions`). When no TCP connection to the provider's endpoint can
  be made (machine off or asleep, connection refused, DNS failure), providers raise the new
  `EndpointUnreachableError` with `base_url`, the transport exception class (`cause`), `errno`, the measured
  `elapsed_s` and `retryable` (False when the connect attempt itself timed out). Hosts can import it by name to
  park the step and probe the endpoint instead of failing the run. Such failures no longer count toward the
  circuit breaker, and a connect that timed out is not retried (a second attempt would block for the same OS
  budget). Timeout detection is type-first: the message is consulted only for exceptions that carry no type
  information, so an `OSError` whose text says "Operation timed out" no longer prints
  "timed out after 7200.0s (configured timeout)". Every normalisation logs the original exception class, and
  the "Generation failed" line reports the elapsed time from the first attempt (it used to print ~0 ms for
  every failure).
- **A stored speculation default never fails a call** (`abstractcore/providers/speculation.py`). When
  `require_acceleration=True` comes from the provider-lifetime default (constructor `speculation=`, a stored
  profile or host setting) and the provider has no native MTP adapter, the call runs without speculation with
  one warning, and `metadata["speculation"]` carries `applied: false` and `degraded_from_default: true`. An
  explicit per-call `require_acceleration=True` still raises `SpeculationUnavailableError`.
- **Residency snapshot during an embeddings import** (`abstractcore/providers/process_residency.py`). The
  in-process residency view treated `abstractcore.embeddings.manager` as loaded as soon as it appeared in
  `sys.modules`, which is true while another thread is still importing it, and failed with "partially
  initialized module has no attribute". The backend counts as loaded only once its functions exist.
- **Tool parameters carry their meaning** (`abstractcore/tools/core.py`, `abstractcore/tools/parser.py`). The tool
  schema built from a decorated function now takes each parameter's `description` from the docstring's `Args:`
  section (Google style, or `:param name:` lines); it used to emit the type and default only, so native tool
  payloads and prompted tool lists showed the model bare parameter names. Native payloads carry the full text as
  JSON Schema `description`; the prompted tool list shows each parameter's first sentence. An explicit
  `description` set on the schema afterwards still wins. Every built-in tool parameter is now described, and a
  test keeps it that way.

## [2.34.0] - 2026-11-03

### Added

- **A model no call has used for 60 minutes is unloaded; a kept-loaded model never is** (`providers/process_residency.py`,
  core ADR 0012, root backlog 1115).
  - **Scope:** HuggingFace (transformers and GGUF), MLX and in-process embedding models are unloaded by the
    process-wide eject (every holder, `gc`, the allocator cache) after the idle-unload time. The default is 60
    minutes (`DEFAULT_IDLE_UNLOAD_S = 3600`).
  - **Setting:** `set_idle_unload(seconds)` sets the time for the process (`0` or `None`: off); `get_idle_unload()`
    reads it.
  - **What keeps a model:** never a locked model (Keep loaded), never one a call runs on, never one a claimant is
    still building.
  - **Never cancels:** new calls to the model wait during the unload, the model is checked again with them held, and
    a call that started in between keeps it. A waiting call then reloads the model on demand. No check runs while
    a model loads.
  - **Log and timer:** each unload logs `unloaded <model> after <N> min idle; freed <X.Y GB>` (seconds under two minutes). The timer starts with
    the first load in the process; one reaper thread runs per process.
  - **Rows:** `resident_model_states()` covers MLX and embeddings too (also for the ADR 0010 fit failsafe), with
    `last_used_at`, `in_use`, `locked_by` and `idle_unload_at`.

### Changed

- **Docs and the agent skill describe 2.34.0** (`skills/abstractcore/`, `llms.txt`, `docs/native-mlx-runtime.md`).
  The skill (`package-version` 2.34.0) teaches the idle unload and the one-provider rule for a caller's key on the
  discovery routes; `docs/native-mlx-runtime.md` no longer calls the shipped AbstractRuntime integration unreleased.

### Fixed

- **The release-PR changelog check refuses an empty release section, and sees every fragment**
  (`scripts/changelog.py`). A release PR whose `## [X.Y.Z] - <date>` section had no entries passed when its
  fragments were deleted without being assembled; only the tag-time validation would have caught it. It now fails,
  naming the version. `fragment_files` reads `changelog.d/**/*.md` in any case (README excluded), so a fragment left
  in a subfolder or named `fix.MD` is listed by `check` and written by `assemble`, no longer invisible. On an
  ordinary PR, only such a `.md` file counts as the fragment a source change needs: a `notes.txt` under
  `changelog.d/` used to satisfy the check, and `assemble` would never have read it. Entries are `- ` bullets.
- **The web console's theme copy is re-synced to ui-kit 0.9.14 and a stale copy fails CI everywhere**
  (`console/theme_sync.py`, `console/themes.py`, core backlog 0869).
  - `themes.py` records the ui-kit version it was generated from (`KIT_SOURCE_PROVENANCE["kit_version"]`), and a test
    compares it with `theme_sync.KIT_THEME_FLOOR` (0.9.14) without the abstractuic checkout. Before, the only check
    was the byte-for-byte drift test, which skips when the kit source is absent (as in CI).
  - The responsive token layer copies only bare `:root` (or `:root[attr]`) rules. A component rule written under
    `:root` (`:root .af-session-card.af-automation-card`, new in ui-kit 0.9.14) is no longer taken for a token.
- **Every call counts as in use and stamps the model's last use** (`providers/generation_cancel.py`).
  - Before, a call without a cancel event was not registered and did not stamp `last_used_at`, so it could look
    idle while it ran.
  - MLX now gives every call a private cancel event, as HuggingFace does.
  - Embedding managers stamp their last encode.
  - The MLX `ttl_s` / `keep_alive` warning names the process-wide idle unload.

### Security

- **A caller's provider key on a discovery route reaches only the provider the request names** (`server/app.py`,
  root backlog 0955).
  - Before, `X-AbstractCore-Provider-API-Key` on `/v1/capabilities` and the capability and music discovery routes
    was handed to every key slot the capability has (OpenAI and the OpenAI-compatible server for voice, AceMusic and
    ElevenLabs for music, all of them on `/v1/capabilities`), so a key meant for one vendor could reach another.
  - Now the key goes to one provider: the one named with `?provider=<id>` (voice: `openai` or an OpenAI-compatible
    server; music: a backend such as `acemusic`, and the request's registry uses only that backend), else the
    configured music backend, or the single vision endpoint.
  - A request that sends the key without naming one provider (`GET /v1/capabilities`,
    `GET /v1/capabilities/voice/providers`, an unknown music provider) is refused with 400 and the key reaches
    nobody. Authenticate to the server and leave the key out to list every provider.
  - Keys the server holds follow their own rule, unchanged: a request without its own key spends them only when it is
    server-authenticated (otherwise 401 while the server holds a key the route could spend).

## [2.33.0] - 2026-11-03

GGUF prompt-cache snapshots without their unused `scores` copy and under a byte budget, a typed
`ModelNotDownloadedError`, an OpenAI-compatible key check that refuses a wrong key where the model list is
public, hosted decision models listed and routed as decision models (and a decision model that answers its own
decisions), and a config that keeps a provider profile it cannot read instead of resetting itself.

### Added

- **A model that is not downloaded raises `ModelNotDownloadedError`, which names it** (`abstractcore.exceptions`).
  A subclass of `ModelNotFoundError` with `model` (the id to download) and `provider` (the provider that serves
  it) as attributes, so a host says "download X" without parsing the message (the gateway recovered the embedding
  model's id from the message text). The messages keep their wording. Raised where a local-only load finds
  nothing on this computer: embeddings (`EmbeddingManager`), transformers (not cached, or a download that did not
  finish), GGUF, MLX, and an MLX drafter. Existing `except ModelNotFoundError` handlers still catch it.

### Changed

- **AbstractVoice floor 0.20.0** (`pyproject.toml`: the base install, `[apple]` and `[gpu]`; `ABSTRACTVOICE_ENGINE_RUNTIME_FLOOR`).
- **The changelog check recognises a release pull request** (`scripts/changelog.py check`). A PR that bumps
  `abstractcore/utils/version.py` to X.Y.Z, adds `CHANGELOG.md`'s dated `## [X.Y.Z] - YYYY-MM-DD` section and leaves
  no fragment in `changelog.d/` passes. Before, every release PR was red, because it edits `CHANGELOG.md` and source
  without adding a fragment. A release that leaves a fragment behind fails and names it. Any other PR that touches
  `abstractcore/` still needs a fragment.
- **A GGUF model that is not downloaded now reaches the caller as `ModelNotDownloadedError`**, not as a
  `RuntimeError("Failed to load GGUF model ...")` wrapping it; the message is the same "not found in local caches"
  text without that prefix. An MLX model that is not downloaded keeps its own message (the caches searched and the
  download tip) instead of the generic "Model not found for MLX provider" list.
- **The test suite never fails on a slow machine** (`tests/timing.py`, `ABSTRACTCORE_TIMING_STRICT`). Every
  elapsed-time assertion in `tests/` was audited. A "did not block" check became an event or state check:
  - the slot pool's dropped holder: the blocked work is still running when `gc.collect()` returns;
  - the cancelled slot request: at most one token after the cancel;
  - `execute_command`'s drains: below the child's own `sleep 30/40`, the wait the code must not do;
  - the retry that fails fast: below the 30 s backoff.

  Latency budgets (cancel promptness, ReDoS guards, streaming overheads, live-provider response times) go through
  `timing_budget`: one `[timing]` line on stderr by default, asserted only with `ABSTRACTCORE_TIMING_STRICT=1`,
  mirroring the gateway's `tests/timing.py`. The session's terminal summary lists every measure ("timing budgets",
  over-budget first), so the numbers are in every CI log. A blowup guard also passes `ceiling=`: a generous bound
  asserted always (a ReDoS regression is never a slow green). Test-only.

### Fixed

- **A key check on an OpenAI-compatible endpoint with a public model list checks the KEY**
  (`openai_compatible_provider.py`). OVH AI Endpoints answers `GET /v1/models` with 200 for no key and for a wrong
  one (measured 2026-10-29), so the gateway's Connect said "Connected · N models" to a wrong key. With
  `raise_on_error=True` (a key check) and a key set, when `/models` also answers WITHOUT the key, the listing now
  asks `POST /chat/completions` for a model that does not exist (`abstractcore-key-check`, nothing is generated):
  401/403 raises `AuthenticationError` with the service's reason (OVH: 403 "authentication failed"); any other
  answer (404 "model not found") keeps the key. An endpoint whose `/models` needs the key (Mistral, Groq, …) is not
  probed; plain listing is unchanged; OpenRouter keeps its `GET /key` check (`PUBLIC_MODELS_KEY_PROBE = False`).
  Tests: `tests/providers/test_compatible_key_probe_unit.py`.
- **Hosted decision models are listed as decision models, and only there** (`providers/typesafe_provider.py`,
  `server/app.py`). `GET /v1/models` showed `typesafe/jev-latest` (and any `systemone` model) as a text model
  (`capabilities.output: ["text"]`, no `decision` block), and listed it under every capability filter, so text,
  image and embedding model pickers offered it and a chat on it then failed with `decision_model`. The `typesafe` and
  `systemone` providers now list their models only for a filter a decision model satisfies (`input.text`,
  `output.decision`), and `/v1/models` gives their entries `capabilities: {input: [text], output: [decision]}` and
  `decision: {endpoint: /v1/decisions, kind: systemone, ...}`, like the local Kev, Lev and Laya models.
- **An `output.decision` default on the hosted Jev runs the hosted Jev** (`providers/base.py`, `decision/pool.py`).
  With the default set to provider `typesafe` and model `jev-latest`, a decision from a workflow (or any
  `generate(..., output="decision")` on a text provider) read `jev-latest` as the alias of the most recently used
  local decision model: it ran that local model instead, or failed with "names no resident decision model yet" when
  none was loaded. `kev-latest` / `jev-latest` are aliases only on a local route; on `typesafe` and `systemone` they
  are the hosted model's own name.
- **A decision model answers its own decisions; the `output.decision` default is for models that cannot decide**
  (`providers/base.py` `_decisions_stay_on_this_model`). Before, with a default of `typesafe` + `jev-latest`, a local
  Kev instance (`create_llm("mlx", model="…kev…").generate(doc, output="decision", questions=…)`, no route) sent the
  document to the hosted Jev because of a global setting. Now an instance whose own model is a decision model (a
  local Kev / Lev / Laya checkpoint on mlx or huggingface, or a `typesafe` / `systemone` instance) answers itself when
  the request names no decision provider or model. A route the request names still wins, and a text model still
  uses the default. Review of #41, Q1.
- **A GGUF prompt-cache eviction no longer clears a cache that a prefill is reading** (`huggingface_provider.py`).
  `prompt_cache_fork` / `prompt_cache_set` store a cache from the caller's thread. The store's after-set hook enforces
  the snapshot byte budget, and evicting a key clears that key's `cache_state`. Neither took the GGUF prompt-cache
  lock, so a prefill holding the lock on another thread could fail with "OrderedDict mutated during iteration" or
  miss its restore. The count-based LRU eviction had the same gap. Both store hooks now take
  `_gguf_prompt_cache_lock`, now a reentrant lock (the save site holds it while the eviction it triggers runs the
  hooks). Review of #37, M1.
- **A GGUF prompt-cache snapshot no longer carries half a gigabyte it never uses, and the snapshots stay under a byte
  budget** (8080 pass four, 2026-10-29: the model host child grew 1.65 GB per basic-agent run, 4.60 to 9.57 GB in
  three runs). `Llama.save_state` copies a `scores` array of `n_batch x n_vocab` float32 into every snapshot, 508 MB
  for a Qwen3.5 vocabulary. With `logits_all=False` llama.cpp never writes or reads that array, and nothing counted
  it, so the stats showed 0.42 GB of caches per run while 1.5 GB more stayed resident. A stored snapshot now keeps
  one zero row, which `load_state` broadcasts; with `logits_all=True` the array is kept whole. Per-key `bytes` and
  `cache_state_total_bytes` count the arrays too. The snapshots of every key together are held to
  `gguf_prompt_cache_max_gb` in the AbstractCore config (GiB; the environment variable
  `ABSTRACTCORE_GGUF_PROMPT_CACHE_MAX_GB` overrides it; default min(8 GiB, a quarter of physical RAM), the MLX prefix
  cache's rule; documented in `docs/centralized-config.md`, Model Memory). The least recently used keys are evicted on every insert path through a new `PromptCacheStore` `on_set`
  hook and `evict()`, and `get_prompt_cache_stats()["gguf"]` reports `prompt_cache_budget_bytes` and
  `prompt_cache_total_bytes`. Measured on a Mac with `unsloth/Qwen3.5-4B-GGUF` through a real gateway
  (`--model-host process`), ten basic-agent runs:
  - before: child RSS 14.77 to 29.95 GB, +1.69 GB a run;
  - after: 13.28 to 15.69 GB, +0.27 GB a run while keys accumulate;
  - with a 1.5 GiB budget: the caches hold at 1.61 GB from run 5 to run 15, and RSS stays within 11.2 to 13.5 GB.

  A restore from a compacted snapshot answers token for token like a cold prefill
  (`tests/providers/test_gguf_snapshot_restore_real.py`, opt-in `ABSTRACTCORE_RUN_GGUF_TESTS=1`): the provider never
  samples from restored logits, because a restore covering the whole prompt is rolled back one token and that token is
  decoded (the zero-feed guard in `_gguf_prefill_prompt_cache`, pinned by a unit test).
- **A provider profile whose family this AbstractCore does not know no longer makes the whole config read as
  corrupt** (`config/provider_profiles.py`, `config/manager.py`). 2026-11-03: the abstractcore 2.31 installs in the
  gateway and assistant environments (whose family list predates `typesafe`/`systemone`, added in 2.32.0) read a
  config holding a TypeSafe connection. The row's "Unsupported provider family 'typesafe'" error quarantined the file
  (a `.corrupt-<stamp>.bak` copy on every import) and ran the session on DEFAULTS, without any of the other profiles
  or settings. Such a row is now skipped with one WARNING naming it ("provider profile 'typesafe-key' is not loaded by
  this AbstractCore (...); it stays in the config file unchanged"). The rest of the config loads, nothing is written,
  and a later save keeps the row exactly as stored (the same carry that keeps a newer Core's route keys and columns).
  The same applies to any profile row that does not validate. `typesafe` and `systemone` are profile families since
  2.32.0, derived from the provider registry.
- **The MLX owner-retirement tests prove "the GC callback did not block" with events, not a stopwatch**
  (`tests/providers/test_mlx_native_owner_retirement_unit.py`). Three tests asserted that a whole `gc.collect()` took
  under 0.5 s. In the Local-model CI job, a full collection alone takes about 0.55 s (torch and transformers loaded,
  thousands of tests' objects alive), so `main` went red at 9d46642 and de1f9c85 with no MLX change. The tests now
  check that the blocked CPU backend, or the blocked close hook, has not returned when `gc.collect()` returns: a
  callback that waited for it could only return after it. There is no wall-clock bound, and the intent is unchanged.
  A mutant whose GC callback joins the worker turns all three red. Test-only.

## [2.32.0] - 2026-11-02

Decision models (text in, calibrated typed decisions out: `output="decision"`, `POST /v1/decisions`),
one llama.cpp weights instance per GGUF with a per-model slot pool for concurrent requests, a reserved
context computed from free memory and settable per model, shared embedding models, and a catalogue
that lists every installed or cached asset by its exact identity.

### Added

- **Every quant of a model, on demand** (backlog 0865).
  `catalog(hub=True, extended=True)` and `?extended=true` list, per row, every quant its own GGUF repos ship (UD-IQ1_S
  to Q8_0, BF16), each with its exact size and its fit, marked `extended: true` and never pre-selected. Labels the
  download pattern cannot fetch exactly are left out. `gguf_quant_labels(facts)` is the enumeration.
- **Model residency failsafe (ADR 0010): a load never fills the card.** Before llama.cpp allocates (one full-offload
  CUDA card), the GGUF load checks weights + KV at its smallest context + the reserve against the free device
  memory; when it does not fit, resident models that are neither locked (a "Keep loaded" pin) nor in use are
  evicted, least recently used first, one at a time (`process_residency.make_room`); if it still does not fit, the
  load fails before allocating with `ModelDoesNotFitError` (`needed_bytes`, `free_bytes`, `kept`, `evicted`,
  `suggestions`: smaller artifacts of the same model from the catalog) and a sentence ("X needs 13.7 GB but only
  9.2 GB is free on the GPU (kept: Y (locked by the runtime of account default/admin)). Choose a smaller model, for
  example ..."). The CPU fallback is checked against available RAM the same way. `InflightGenerations.last_used_at`
  and `_residency_registered_at` give the order.
- **Every cached asset appears in the catalogue** (backlog 0875; `catalog()`, `/acore/models/catalog`). A local
  repository or engine model that matches no curated row is listed as a discovered row (`source: "installed"`,
  id `installed:<provider>:<reference>`), with its exact reference, size, kind, tasks and their source, so local
  files stay manageable from one list. Each row carries `asset_kind` (`model`, `adapter`, `component`, `unknown`) and
  each artifact an `inventory` object (`present`, `complete`, `kind`, `tasks`, `files`, `incomplete_files`,
  `missing_shards`, `bytes`). Adapters, components and incomplete downloads are never offered as runnable chat
  models: their fit is `unknown`, they are not downloadable and never recommended. The catalogue summary counts them
  as `discovered`. No remote metadata is fetched to classify local files.
- **Adapter metadata, separate from full models** (backlog 0876; `assets/adapter_metadata.schema.json`). A cached
  adapter's `inventory.adapter` object reports its declared adapter type, exact base checkpoints, tasks, trigger
  words, target modules and rank, read from `adapter_config.json` and the model card's front matter, each value with
  its source; undeclared values stay empty. A Hugging Face search hit packaged as an adapter carries
  `asset_kind: "adapter"`. Declared bases describe the adapter; they are not a compatibility guarantee. Full
  fine-tuned checkpoints remain models.
- **Installed models land on their catalogue card by exact identity** (backlog 0873; `config/model_catalog.py`,
  `architectures.detection.resolve_registered_model_name`). An installed build (an LM Studio, Ollama, MLX or
  Hugging Face artifact) joins the card of the registry model it is, read from explicit registry aliases and, for
  LM Studio, from the engine's own model path, and appears as its own artifact with its exact engine identifier,
  presence, size and quantization. Fine-tunes, QAT builds and precisions stay distinct: an unknown fine-tune is never
  grouped under its base model by a partial name match. Quantization suffixes such as `IQ2_XXS`, `TQ1_0`, `1bit` and
  Unsloth's `UD-` prefix are recognised as variant tags.
- **Registry entries for more local models** (backlog 0874; `assets/model_capabilities.json`,
  `assets/architecture_formats.json`, `assets/model_downloads_catalog.json`): Spark X2.6 4B, LFM3 1.7B, Bonsai 27B,
  Qwen3.6-35B-A3B HauhauCS Aggressive and all-MiniLM-L6-v2, with their architecture formats, plus download rows for
  the Gemma E2B / 12B instruction and QAT builds. Facts come from the models' own cards, configs and chat templates.
- **Decision models: text in, calibrated typed decisions out** (`abstractcore/decision/`, `generate(..., output="decision")`,
  `POST /v1/decisions`). One abstraction over every decision model AbstractCore can reach: hosted Jev through the new
  `typesafe` provider and any System One-compatible host through `systemone` (HTTP only, light install), and local
  checkpoints on `mlx` and `huggingface` (transformers or GGUF): the Kev family (pointer head on Qwen3.5), Lev (label
  logits on Qwen3.5-4B) and Laya (ModernBERT encoder with a marker scorer), all Apache-2.0; OpenJev-style checkpoints
  run through the same label-logit engine. Questions are `choice` (1–255 named options), `noul` (the probability a
  statement is true) and `score` (ordered levels); answers carry calibrated probabilities and confidence in the public
  System One request/answer shape, the format every decision-model host shares. The Kev state prefix is cached across calls.
  `MultimodalGenerateResponse.decision` / `.decisions` carry the answers; a decision model refuses text generation with
  a pointer to `output="decision"`. `python -m abstractcore.decision.convert` folds a Kev adapter into a merged
  transformers or mlx-lm checkpoint (bf16, 8-bit, or the measured mixed 4-bit recipe). Registry: `kev-0.8b/4b/9b/27b`,
  `lev`, `laya`, `openjev` in `model_capabilities.json` (`capability_routes.output: ["decision"]`, the new `decision`
  route modality, a `decision.kind` block), the `kev` / `lev` / `laya` / `openjev` architectures, download-catalog rows.
  A pointer-head GGUF runs on every released llama-cpp-python: when the bundled llama.cpp predates
  ggml-org/llama.cpp#29818, AbstractCore derives a backbone copy once and applies the head itself (`gguf_compat.py`,
  removed with abetlen/llama-cpp-python#2398). `/v1/models` entries carry additive `capabilities` (input / output
  modalities) and, for decision models, a `decision` object naming `/v1/decisions`; a chat completion against a
  decision model is a 400 (`code: decision_model`) with that pointer (`DecisionModelError`). The label-logit engine reuses
  the prompt prefix every question of a request shares (the state runs once; transformers, mlx-lm, llama.cpp); Laya scans a
  long state in overlapping windows as its runtime does. Kev-0.8B joins the registry and catalog; the AbstractFramework Hub
  collection *Decision models* carries `kev-4b-mlx-8bit`, `kev-4b-mlx-4bit`, `kev-0.8b-mlx-8bit`, `kev-0.8b-mlx-4bit`.
  Docs: `docs/decision-models.md`.
- **`output.decision` capability default and a shared decision pool.** `abstractcore config set-default
  output.decision --provider mlx --model jaredpalmer/kev-4b` names the decision model every provider
  instance uses for `output="decision"` (the route resolver puts it on the spec; an explicit route on the
  spec wins). `abstractcore.decision.pool` keeps at most two decision models resident per process, shared
  by `generate(output="decision")` and `/v1/decisions`; `model: "kev-latest"` on the server falls back to
  the configured default when nothing is loaded yet. `output_has_generated_media` is False for a decision
  (typed answers, never bytes), so hosts need no artifact store for it.
  Decision models also have residency: `POST /acore/models/load` / `unload` with `task: "decision"` (listed as
  `process:decision:<provider>:<model>` rows of `/acore/models/loaded`); catalog rows carry a `decision` capability
  flag; `/v1/decisions` accepts the question shorthand; the decision provider is recorded as
  `metadata.decision_provider`.
  The mlx provider lists the decision models it can run from the local caches (Kev / Lev adapters whose base
  checkpoint is on disk, merged decision conversions), so pickers filtered on `output.decision` offer them.
- **The reserved context is explicit and the person's** (ADR 0010 point 8). Residency claims
  of a loaded GGUF carry `advertised_context_length` and `context_source` (`memory`: the fit rule / allocation ladder
  chose it; `configured`: a person set it; `explicit`: the caller passed `max_tokens`) beside `context_length`, so the
  Models page can say "Context 65,536 (model advertises 262,144; limited by memory)". A person sets a model's context
  with `abstractcore.config.model_contexts.set_model_context(provider, model, tokens)` (config key `model_contexts`):
  it is loaded as is and refused with the readable sentence when it does not fit, never shrunk. A request longer than
  the loaded context still fails with `ContextWindowExceededError`; nothing is cut.
- **Concurrent generations on one weights instance: a per-model slot pool** (`providers/gguf_slots.py`, ADR 0011).
  - A slot is one llama.cpp context with its own KV, at the model's reserved context. Every slot of a pool has the same n_ctx.
  - Provider instances own no context. A generation borrows a slot for its duration, and the provider's `llm` is that slot while the call runs.
  - Bounds: 4 slots on a GPU or Metal and 1 on CPU-only by default. `model_concurrency` (`config/model_contexts.py`) sets the bound per model: the slots are built at load, or the load is refused with the numbers.
  - Extra slots are built lazily, only when their KV fits free memory now. A slot never evicts another model and never gets a smaller context; when it does not fit, the request waits and the reason is kept.
  - The queue is FIFO and bounded. `ModelQueueFullError` (503) and `ModelQueueTimeoutError` (504) are request-local and carry a Retry-After. A cancel while queued is a `GenerationCancelledError`.
  - Idle extra slots are freed after 300 s.
  - The queued state is visible in a new progress phase `queued` (with `queue_position`) and on the residency rows: `slots`, `slots_max`, `active`, `queued`, `slot_refusal_reason`, `slot_bytes`. A pool with work running or waiting counts as in use (never evicted).
  - Measured on Metal with Qwen3.5-4B Q4_K_M: RSS was 3.14 GiB for one holder, 3.14 GiB for two and 3.86 GiB with 4 slots. A short request completed in 0.10 s during a 3.95 s decode. Four equal decodes took 0.94 x the serial wall clock (separate contexts do not batch weight reads; batched decode is backlog 0871).
- **A GGUF the installed llama.cpp cannot load says whether updating llama.cpp fixes it.** AbstractCore ships the
  architecture table of the newest llama-cpp-python release (`assets/llamacpp_known_architectures.json`: 0.3.36,
  153 architectures from the vendored llama.cpp's `LLM_ARCH_NAMES`, spark2_5 included). An installed or catalog
  GGUF whose architecture the installed llama.cpp does not know but 0.3.36 does carries `llamacpp_update`
  (`{architecture, installed, update_to}`) and the sentence "... cannot load the spark2_5 architecture;
  llama-cpp-python 0.3.36 can: update llama.cpp." (the console offers "Update llama.cpp"); only an architecture no
  release knows stays greyed ("No llama.cpp release supports the X architecture yet"). Every catalog GGUF's Hub
  architecture (86 repos, 28 architectures, checked 2026-10-29) is in the 0.3.36 table.
- Start and stop an authenticated Core HTTP listener with `abstractcore.server.managed.start_managed_server` while retaining its host's resident model resources. The listener uses Core's server configuration and first-run token handling.

### Changed

- **`abstractvoice>=0.19.5`** (base install, `[apple]` and `[gpu]`; `ABSTRACTVOICE_ENGINE_RUNTIME_FLOOR`):
  each `tts_stream` audio event carries at most 2 s of audio, so a client on a slow link starts playing a long
  sentence before the whole segment has downloaded, and every Qwen3-TTS generation of a cloned reply is scored
  against the clone before its audio is delivered: a reply is spoken in one voice or fails with
  `ClonedVoiceNotAppliedError`.
- **The model catalog never offers MLX off Apple silicon**: the
  mlx / mlx-gen / mlx-vlm artifacts are left out on a host whose engine registry says MLX cannot run (they were
  listed, not downloadable), and a row with only MLX builds (the Wan video rows) is not listed there.
- **`sse-starlette>=1.8,<4`** (was `<2.0.0`): AbstractCore never imports it (the server streams with Starlette's
  `StreamingResponse`), and `mcp` 2.3 requires `sse-starlette>=3`, so every environment holding both ended in a pip
  conflict. Checked with sse-starlette 3.6.0 (starlette 0.52.1, fastapi 0.136.1): the server app starts and
  `tests/server` passes as with 1.8.2; `uv pip compile` resolves abstractcore + sse-starlette 3.6.0 + mcp 2.3.0.
- **Faster catalogue and presence sweeps.** One catalogue build checks engine compatibility and provider support once
  per sweep, a presence sweep resolves the Hugging Face cache roots once, and whether the installed llama.cpp knows a
  GGUF architecture is cached per installed library.
- **Changelog entries are fragments** (`changelog.d/`, `scripts/changelog.py`). A pull request adds
  `changelog.d/<pr-or-slug>.md` instead of editing `CHANGELOG.md`'s `[Unreleased]` section, which conflicted on every
  merge of main; the release assembles the fragments (`python scripts/changelog.py assemble X.Y.Z`) and CI fails a pull
  request that changes `abstractcore/` without one. The `[Unreleased]` section as of 2026-10-29 is the first fragment.
- **The embedding model's device is the person's choice**. `EmbeddingManager(device=...)`
  or the embedding route's `options.device` ("gpu" / "cpu"; the route's option example is `{"device": "gpu"}`); unset
  means the GPU when there is room. On the GGUF lane "cpu" stays all on the CPU (no KV or compute buffers on the
  card), "gpu" that does not fit is refused with the sentence ("... could not be placed on the GPU ...; free GPU
  memory or set its Device to CPU"), and the default falls back to the CPU and says so (`device_note`). The GGUF
  embedder measures what it took on the GPU (`device_bytes` on its residency claim).
- **A GGUF reserves the maximum context that fits, computed**. The smaller of the advertised
  context and the largest whose weights + KV + compute fit the free device memory minus a 5 % safety buffer
  (`model_memory_buffer`), by inverting the KV-size formula; an allocation that still fails halves the context. This
  replaces the "KV at most half of the free memory" rule and the fixed 131,072 / 65,536 / ... rungs, and the
  calibration seed no longer shrinks a load. Measured numbers for Kimi-9B on the 16 GB card: about 135k of 262,144
  (was 65,536). Logged, and on the claim as `context_reservation`.

### Fixed

- **A GGUF this computer's llama.cpp cannot load says so before it is chosen** (backlog 0867).
  XHToken/Spark-X2.6-4B (architecture `spark2_5`) downloaded fine and failed only at its first call. An installed
  GGUF's row now carries `architecture`, and, when this install's llama-cpp-python does not name that architecture,
  `loadable: false` with `unloadable_reason`: "This computer's llama.cpp (llama-cpp-python 0.3.x) cannot load the
  spark2_5 architecture. Update llama-cpp-python, or choose another model." The check reads llama.cpp's own table of
  architecture names in `libllama`, without importing it (`llamacpp_knows_architecture`).
- **A GGUF-only model in the Hugging Face cache says what it is** (backlog 0866). The repos the
  catalog downloads hold only the quant file, with no config or card, so `models list` reported them as an unknown
  model with no task. The kind and tasks now come from the file's own `general.architecture`:
  - an architecture the catalog's GGUF repos use (`qwen35`, `gemma4`, `llama`, `lfm2`, ...): text generation; any
    other architecture stays unknown;
  - `qwen3-tts`: text to speech;
  - `flux`: text to image;
  - an embedding repo (its name says so; Qwen3-Embedding reuses `qwen3`): text embedding.
  `tasks_source: "gguf"`. A model outside the catalog can then be offered as the default text model.
- **An embedding default that is not downloaded says so, once, and can be downloaded from the console.** The
  availability probe resolves an embedding route's catalog alias (`huggingface/qwen3-embedding`) to the repo the
  embedding manager loads (`Qwen/Qwen3-Embedding-0.6B`), so the route reads "not downloaded" with a
  `download_artifact` (it read "not checked": "'qwen3-embedding' is not an <org>/<repo> Hugging Face reference").
  A not-cached model raises its "download it first" `ModelNotFoundError` without an ERROR log line (one per
  account on every boot on the Linux test server); the caller says it.
- **An embedding default whose repo is not downloaded runs on the installed GGUF build of the same model.** When
  `Qwen/Qwen3-Embedding-0.6B` is absent and `Qwen/Qwen3-Embedding-0.6B-GGUF` is installed (the Linux test server),
  the embedding manager loads the GGUF through llama.cpp (`embedding=True`, CPU, L2-normalized, the most faithful
  quant first: f16, bf16, Q8_0, ...) under that repo's id (another build is another embedding space), and the
  Defaults grid reads "installed: served by the installed GGUF build ...". Measured there: 1024 dimensions,
  similarity 0.775 for two cat sentences vs 0.262 against a revenue sentence. Only without any build the route reads
  "not downloaded" with Download.

- **A host's installed engine is offered first in the download catalog** (backlog 0863). On a Linux server with
  llama.cpp and neither LM Studio nor Ollama, the Qwen3.5 9B row listed and pre-selected the LM Studio build.
  39 curated chat rows had no GGUF build. Each now has one: a Q4_K_M, read from the Hugging Face API on
  2026-10-29, with its size and revision. A curated pick for an absent engine yields to an artifact an installed
  engine serves. Every artifact carries `engine_installed`, and a row lists the pre-selection first, then
  installed engines' artifacts.

- **Hugging Face search pages, counts, and finds an exact handle** (backlog 0864).
  - `catalog(..., hub_page=, hub_page_size=)` and the `/acore/models/catalog` route serve one page of results at a
    time. `hub.search` reports the page, how many rows it added, and whether another page exists.
  - Searching `Qwen/Qwen3.5-9B` now lists that repo first, then the GGUF builds of `Qwen3.5-9B`. Before, it
    returned neither the repo nor the curated row.
  - A hyphenated or slashed query (`qwen3.5-9B`) now finds the curated row. Before, the query was split only on
    spaces.

- **Structured output with a host's `cancel_event`** no longer fails on the HuggingFace GGUF lane with "got multiple
  values for keyword argument 'cancel_event'" (backlog 0861): the structured branch hands the event over once,
  under the provider's cancel kwarg.
- **A GGUF context that fills up mid-request** (llama.cpp "failed to find a memory slot", `llama_decode returned 1`)
  frees the engine's context memory and fails with a clear `ContextWindowExceededError` sentence, instead of an
  "Error: llama_decode returned 1" answer and a memory left full for the next request (backlog 0862).

- **A Hugging Face GGUF this computer's llama.cpp cannot load is flagged before download** (backlog 0868, following
  0867). With `--hub`, the catalog reads each GGUF repo's `gguf.architecture` from the Hugging Face API and checks
  it against llama-cpp-python's `libllama`. A build it cannot load carries `loadable: false`, `unloadable_reason`
  (the sentence) and `downloadable: false`, is never the pre-selection, and says why in its fit notes. A known
  architecture is `loadable: true`. When it cannot be told, the value is `null` and the build stays offered.
- **A partially downloaded Hugging Face checkpoint reads as not installed in the catalogue.** When the local inventory
  lists a repository whose weights, shards or checkpoint index are incomplete, the checkpoint probe stays
  authoritative and the artifact reads absent ("cache checkpoint incomplete or unverified").
- **A first model load never waits on a provider module that is still importing** (`providers/process_residency.py`).
  The residency admission check skips a model registry whose module has not finished initializing (it cannot hold
  weights yet), so a load that runs while another thread imports the embeddings or MLX modules proceeds instead of
  failing or blocking on that import.
- **A text longer than the embedding model reads is refused, never cut** (framework ADR 0026). The GGUF embedding lane
  had a 4,096-token context and llama-cpp-python's `embed()` truncated by default; it now loads at the model's own
  sequence length (8,192 for Qwen3-Embedding-0.6B), embeds with `truncate=False`, and a longer text raises
  `ContextWindowExceededError` ("This text is N tokens, but the embedding model X reads at most M; split it before
  embedding it (nothing was cut).").
- **The sentence-transformers embedding lane never cuts a text either.** The library truncated every text at its
  `max_seq_length` (model-defined, often 512) silently, and a non-strict manager turned failures into zero vectors. The
  model now reads its full length (the catalog's `max_sequence_length`, e.g. 8,192 for Qwen3-Embedding), a text one token
  over raises `ContextWindowExceededError` with the same sentence (counted with the model's own tokenizer, specials
  included), and that error is never replaced by a zero vector.
- **A GGUF embedding repository id is served by llama.cpp** (`embeddings/manager.py`). `/v1/embeddings` with `huggingface/Qwen/Qwen3-Embedding-0.6B-GGUF` used to reach sentence-transformers, which cannot read a GGUF, and answered 500 "Unrecognized model". A `-GGUF` id now goes straight to the llama.cpp lane.
- **The GGUF embedder reserves the largest input that fits, and says so.** With n_batch = n_ubatch = n_ctx, llama.cpp's compute buffers grow with the input length squared. At 8,192 tokens the 0.6B Qwen3 embedder held 6.6 GB of GPU memory on a 16 GB card, leaving no room for a second LLM slot, and its row read `device_bytes: None`.
  - On a CUDA GPU the encoder now reserves the largest input (a multiple of 256, at most the model's maximum) whose weights, KV and compute buffers fit the free memory minus the safety buffer (`model_memory_buffer`, 5 %). It logs the choice.
  - The row carries `context_length`, `advertised_context_length`, `context_source` (`memory` / `configured`), `memory_buffer` and `context_reservation`, the same fields as an LLM context row.
  - A maximum input an admin set (`model_contexts`, the same per-model setting as an LLM context) is used exactly. On a GPU-only device that cannot hold it, the load is refused in words.
  - A longer text is refused with "split it before embedding it", never cut.
  - `device_bytes` is measured through NVML when torch has no CUDA context, as in the gateway's model host.
- **The GGUF embedder reads long inputs in 512-token micro-batches.** With n_ubatch = 8,192, llama.cpp reserved a 5.1 GB compute buffer: the output projection for every token of the micro-batch, 8,192 × 151,669 vocabulary × 4 bytes, plus the attention scratch. A causal embedder (`<arch>.attention.causal`, or a decoder architecture: Qwen3-Embedding) now reads its full input (n_ctx = n_batch = the model's maximum, 8,192) in 512-token micro-batches with flash attention. A bidirectional encoder keeps the whole input in one micro-batch.
  - Measured with Qwen3-Embedding-0.6B Q8_0 at 8,192 tokens, the same buffer sizes on a 16 GB CUDA card (llama-cpp-python 0.3.36) and on an Apple Silicon Mac (Metal, 0.3.35). Compute buffer 5,092 → 306 MiB; model 604 MiB and f16 KV 896 MiB unchanged. Total GPU memory on the CUDA card went from 6,710 to 1,808 MB.
  - Vectors are equivalent: minimum cosine against the previous path over 20 texts (up to 7,581 tokens) is 0.99958 on CUDA and 0.999999 on Metal.
  - With flash attention the default reservation is the model's full maximum. The fit, set-value and refusal logic above remains the safety net.
  - The row now also says which build serves it (`quant`: `Q8_0`, `model_file`) and carries `flash_attn` and `micro_batch`.
- **The residency failsafe never evicts a model it cannot replace** (ADR 0010). On a busy GPU host the unlocked
  text model was evicted for a 14B load that was then refused anyway (the free memory after the eviction was still
  short), leaving neither model. `make_room` now plans first: it evicts only when the free memory plus what the
  evictable models hold covers the need; otherwise it refuses with everything kept.
- **The GGUF embedding lane runs entirely on the CPU.** With `n_gpu_layers=0` llama.cpp's CUDA build still placed the
  KV cache and the `n_ubatch`-sized compute buffers on the GPU (`offload_kqv` defaults on): 4.9 GiB of device memory
  for `Qwen3-Embedding-0.6B-GGUF`, shown on no Models row (gateway backlog 0966). Now `offload_kqv=False` (and
  `op_offload=False` where supported) and the context is bounded at 4,096 tokens; measured on the same server, the
  embedder process holds 118 MiB of GPU (the CUDA context) instead of failing to allocate next to the text model.
- **The GGUF architecture gate never refuses a model over a value that is not an architecture** (`utils/model_cache.py`). `llamacpp_knows_architecture` / `gguf_unloadable_reason` answer only for a GGUF `general.architecture` token, read from the INSTALLED `libllama`. Anything else (a model id such as `unsloth/Qwen3.5-4B-GGUF`, a file name) is "cannot be told" (None). Before, a model id passed in read as "No llama.cpp release supports the unsloth/Qwen3.5-4B-GGUF architecture yet", although the installed llama.cpp loads that model (qwen35, gemma4 and qwen2vl all load on this Mac's 0.3.35 Metal build). New real-file test: every GGUF in the account's hub cache that the installed llama.cpp opens (`vocab_only`) is never refused by the gate.
- **One llama.cpp weights instance per GGUF model in a process** (`providers/gguf_shared.py`, ADR 0011). Before, every provider instance of a resident GGUF loaded the weights again: a second account's runtime pool, a gateway-side client (run summary, Ask, sandbox, entity chat) or a server request each held a full copy. The 2026-10-29 audit measured 11.8, then 23.3, then 34.9 GB RSS for three holders of one 4B model, and the residency failsafe then refused the extra copies. Now every llama.cpp context of a model borrows the one resident `LlamaModel`. The weights are freed with the last context.
- **A key check says whether the KEY works** (`openrouter_provider.py`, `anthropic_provider.py`; the gateway's setup
  guide checks a pasted key by listing models with `raise_on_error=True`). OpenRouter's `GET /models` is public: it
  answered 200 with the whole catalogue for a wrong key (measured 2026-10-29), so the check said "Key works · N models"
  to a typo. `OpenRouterProvider.list_available_models` now asks the authenticated `GET /key` first: a 401/403 lists
  nothing, and with `raise_on_error=True` raises `AuthenticationError` with OpenRouter's reason ("User not found.").
  Any other answer (a proxy `base_url` without `/key`) falls through to the listing as before. Anthropic's listing
  returned `[]` with no reason for a wrong key even with `raise_on_error=True`; it now raises `AuthenticationError`
  ("Anthropic API error (401): invalid x-api-key"), or `ProviderAPIError` for another status. Without
  `raise_on_error` both keep their old answer (`[]`). Tests: `tests/providers/test_key_check_listing_unit.py`.
- Managed local loaders reuse compatible resident artifacts or refuse conflicting second allocations across MLX, HuggingFace and embedding paths. Explicit incompatible placement, native target/head or Qwen4 PLE settings require unloading first; Transformers callers reuse the resident provider.
- Pinned GGUF concurrency can construct its context slots within a model load while preserving serialization between concurrent loaders.
- **Endpoint profiles accept every provider the registry reaches over HTTP** (`config/provider_profiles.py`,
  `providers/registry.py`). The profile validator kept its own list of eight families, so the new decision
  providers were refused on save ("Unsupported provider family 'typesafe'") although `create_llm("typesafe")`
  worked. The accepted families are now `ProviderRegistry.endpoint_provider_families()`: every registered
  provider the light install covers that is not an in-process engine (MLX, local HuggingFace stay refused). The
  registry's logger is created on first use: the first config load runs inside `utils.structured_logging`'s
  import, and building the registry there to validate a stored profile would otherwise be an import cycle,
  which the loader reads as a corrupt config (defaults for the session). Tests:
  `tests/config/test_provider_profiles_config.py`.
- **One loaded embedding model per (model, device, backend) in a process** (`embeddings/manager.py`). Before, every `EmbeddingManager` loaded the weights again: each account's runtime service held its own full copy of the embedder. Now a manager whose model is already loaded adopts it, and stays a cheap facade (its caches, output dims and provider settings are its own). Unloading one manager detaches it. The weights go with the last manager that holds them, whether it unloads or is dropped. An eject still unloads every manager. The residency rows count the weights once (`copies` = distinct models, `holders` = managers, `shared_weights`). The GGUF encoder already serializes its own encodes, so sharing it is safe.
- **`/v1/embeddings` reuses the loaded embedding model**. The route built a new `EmbeddingManager` for every request, and the manager loads the weights
  in its constructor, so each request was a full load of the embedding model and another copy beside the previous
  request's (measured on the residency probe: 4 managers alive after 2 requests). The server now keeps one manager per
  (provider, model, dimensions, provider settings) for the life of the process; an ejected model reloads on its next
  call as before, and the residency listing and eject see the same manager.

### Migration

- **Embeddings are never truncated.** A text longer than the embedding model reads raises
  `ContextWindowExceededError` on both the GGUF and the sentence-transformers lanes, and a non-strict
  `EmbeddingManager` no longer turns that error into a zero vector. Split long texts before embedding them.
- **A GGUF reserves the largest context that fits** the free device memory (minus a 5 % buffer), instead of
  the earlier half-of-free-memory rule and fixed rungs. To keep a specific context, set it per model with
  `abstractcore.config.model_contexts.set_model_context(provider, model, tokens)`; a set value is used exactly
  or refused, never shrunk.
- **Conflicting local allocations are refused.** A second allocation of a resident artifact with an
  incompatible placement (another backend, device, native target/head or Qwen4 PLE setting) raises instead of
  loading a second copy: unload the resident model first. Compatible callers reuse the resident one.
- **Key checks raise on a wrong key.** `OpenRouterProvider.list_available_models(raise_on_error=True)` and the
  Anthropic listing raise `AuthenticationError` for a rejected key; without `raise_on_error` they still
  return `[]`.
- **Chat completions against a decision model answer 400** (`code: "decision_model"`) with a pointer to
  `/v1/decisions`; `generate()` without `output="decision"` on a decision model raises `DecisionModelError`.
- **`sse-starlette>=1.8,<4`**: environments that also install `mcp` 2.3 resolve without a conflict.
- **The catalogue lists discovered assets.** Clients that render every catalogue row should filter on
  `asset_kind` (`model` for runnable models) or `source` when they want curated or full-model rows only.

## [2.31.1] - 2026-10-28

### Added

- **The LFM2 and LFM2.5 families in the download catalog, from 350M to 24B-A2B** (backlog 0860; LFM2.5 230M not
  yet): 11 new rows (LFM2 350M, 700M, 1.2B, 2.6B,
  8B-A1B, 24B-A2B; LFM2.5 350M, 1.2B Instruct, 1.2B Thinking, 8B-A1B, 24B-A2B) and GGUF on LFM2.5 2.6B, each with
  GGUF (Liquid AI official and unsloth) and MLX (mlx-community, else Liquid AI's own) artifacts, every id and size
  checked on Hugging Face on 2026-10-28; the capability registry gains `lfm2.5-24b-a2b` and the repo-id aliases.
  Searching "lfm" in a Models catalog listed one row before.

### Fixed

- **GGUF residency rows report the KV cache llama.cpp really allocates, and the context it was built
  with.** The estimate counted every block as an attention layer: `Qwen3.5-9B-Kimi-k3-Distilled-GGUF`
  (qwen35, 33 blocks, a KV cache on one block in four) at 65,536 tokens read "+ 8.3 GiB cache" on a
  16 GB card whose GPU held 9.1 GiB in total; it is 2.0 GiB. The layer walk (`utils.kv_geometry`)
  reads the layout from the GGUF header (`full_attention_interval`, per-layer `head_count_kv`,
  sliding-window layers and widths, shared/MTP layers) and is used by the residency rows, the
  context-fit estimate and the load. Rows and claims carry `context_length`, `kv_cache_bytes`
  (`kv_cache_estimated: true`).
- **The GGUF context is sized to the card before allocating** (one CUDA/ROCm card, full offload):
  the KV cache may take at most half of the free device memory after the weights and a reserve of
  max(1 GiB, 10%); rungs above are skipped and the rule's pick is not stored as a calibration
  (docs/memory-management.md). An explicit `max_tokens` is never resized.
- **A skipped eject names its holders in words** (`owner_label` of the claim, "the runtime of account
  default/bob"), never "runtime client 70a5b844f350" (ADR 0043).
- **A prompt longer than the loaded GGUF context fails clearly, before any eval**
  (`ContextWindowExceededError`, a subclass of `InvalidRequestError`): it used to fill the KV cache
  ("decode: failed to find a memory slot for batch of size 512"), retry cold, rebuild the engine and
  answer "Error: failed to prefill GGUF prompt cache ..." as text; llama-cpp-python's own "exceed
  context window" refusal is raised the same way. Decoding that reaches the end of the context
  stops with `finish_reason="length"` instead of appending "Error: llama_decode returned 1".

- **`/v1/chat/completions` (and `/v1/responses`) reuse a model already resident in the process** instead of loading
  another copy per request (backlog 0859). With no model loaded in the server's own registry, the chat route called
  `create_llm` for every request; a host that keeps the model in another holder (AbstractGateway's runtime pool, which
  serves `/v1` through this app) got a second full llama.cpp instance per request. Found on a fresh Linux install: a
  2.5 GB GGUF on a 16 GB GPU answered 500 "Failed to create llama_context"; reproduced on Metal: holders 1 -> 2 -> 3
  -> 4 and the process 11.2 -> 43.4 GB over three calls. Now the route reuses the alive `huggingface` holder of the
  same model (new `process_residency.resident_provider(provider, model)`, matched by name or path like the eject):
  holders stay at 1 and the process at 11.2 GB. Not with `unload_after` (it would unload the holder's model) nor with
  request-specific provider settings (an explicit provider key, a `base_url`); an instance the server built for one
  request is never lent; MLX instances already share weights and are not lent. A lent instance keeps its own tracing
  (no `X-AbstractCore-Trace-Id` for that request) and ignores the request's `timeout_s`.
- **Every operation on a HuggingFace provider instance's model runs on one worker thread of that instance, one at a
  time** (`HuggingFaceProvider._generation_worker`): generations, the prompt-cache prefills, set/clear/save/load,
  the bloc planner's tokenization, `load_model` and the free step of `unload_model`. Before, only the GGUF prompt-cache prefill took an instance lock, so a pool serving
  two runs (or a run and a lent `/v1` request) could run two operations on one llama.cpp context at once. A stream is
  produced on the worker into a queue, so it never waits for its consumer (no deadlock with a call waiting for the
  instance, or two streams advanced by one thread); a consumer that stops early stops the producer at its next chunk;
  a stream counts as in flight from the call (an unload cancels and waits for it); the reload of an ejected model is
  decided on the worker; the caller's contextvars travel with the call; Ctrl-C while waiting cancels the generation.
- A lent instance answers `/v1` off the event loop, with a client disconnect cancelling its generation (it queues
  behind the holder's runs; the server's own in-process instances still answer on the loop as before). It keeps its
  holder's construction defaults (seed, default max output tokens, context size) for settings the request omits,
  shares the holder's prompt-cache store (by default 32 entries, least recently used), and, when the holder has tracing on,
  its trace buffer.

## [2.31.0] - 2026-10-27

### Added

- **Clone language over HTTP**: `POST /v1/voice/clone` and `POST /{provider}/v1/voice/clone` take an
  optional `language` form field (ISO 639-1), passed to the voice plugin (recorded with
  `abstractvoice` 0.19.0 or later) and to remote AbstractVoice-compatible servers (OpenAI custom
  voices do not take it). Without it, the cloner identifies the language from the transcript.

### Fixed

- **Streamed tool calls carry the declared tool name**: a native tool whose name is not wire-safe
  (an MCP tool such as `mcp::RAGnarok::query`, declared to strict APIs as
  `mcp_RAGnarok_query_b6ff8949`) is returned under its declared name in streaming responses, as it
  already was without streaming, from `generate()` and `agenerate()` (including the native async
  paths of providers with their own async client, streaming or not).
  Complete calls and partial deltas keep their ids, indexes and argument fragments. Only names
  declared in the request's `tools=` are restored; any other name is returned unchanged, with a
  warning, for the host's allowlist to refuse.
- MLX native lane (mlx-vlm prefix cache, MTP speculation): the per-call snapshot is placed before
  trailing `system` riders (a host's per-call attachment index), measured in tokens against the
  same request rendered without them. A hybrid model restores only an exact stored prefix, and a
  snapshot that contained the rider matched no later prompt: every tool-loop call of an
  attachment-bearing session re-prefilled the whole conversation (operator run: 10 of 10 calls
  cold, 24,552 tokens at step 10). Replayed on `Jundot/Qwen3.8-27B-oQ4e-mtp`: steps 2–4 now restore
  8,536 / 11,424 / 14,764 tokens. New telemetry field `prompt_cache.snapshot_excludes_tail_tokens`.
  The scheduled lane (`mlx_batching=True`) keeps the default placement (backlog 0858).

## [2.30.0] - 2026-10-26

First published release since 2.26.3: it also ships the changes listed under 2.26.4
through 2.29.0 below. The AbstractVoice, AbstractVision, AbstractMusic and Abstract3D
plugins are pinned to their latest releases.

### Added

- **Voice navigation by engine and language**: `llm.voice.list_voices(provider=..., model=...,
  language=...)`, `list_cloned_voices(...)` and `voice_catalog(language=...)`; `GET /v1/audio/voices`
  and the new `GET /v1/voice/clones` take `language`. Every voice record carries `voice_id` (the
  value for `voice=`), `name`, `kind` (`profile` | `clone`), `provider`, `model`, `languages` and the native
  `language` when known; native speakers of the requested language come first.
- **Languages per engine**: `llm.voice.list_languages(kind=..., provider=...)` and
  `GET /v1/audio/languages` list the languages of every TTS, STT and cloning engine without loading
  a model.
- **Cloned-voice management**: `llm.voice.get_cloned_voice`, `rename_cloned_voice`,
  `set_cloned_voice_reference_text`, `delete_cloned_voice`, and `GET|PATCH|DELETE
  /v1/voice/clones/{voice_id}`. Built-in voices are read-only (`422`); an unknown id is `404`.
  `PATCH`, `DELETE` and `POST /v1/voice/design` need server authentication (or
  `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1`); a provider key does not authorize them.
- **Voice design**: `llm.voice.design_voice(description, name=..., language=..., text=...)` and
  `POST /v1/voice/design` create a reusable voice from a written description (Qwen3-TTS
  VoiceDesign, then cloned; needs the `qwen3-tts` and `stt` extras of AbstractVoice, included in
  `abstractcore[apple]` and `abstractcore[gpu]`).
- **`one_shot` on `/v1/audio/speech`**: the whole text as one generation, so the take keeps one
  voice (Qwen3-TTS voices, up to 1000 characters). The stream route and remote models answer `422`.
- `llm.voice.compatibility_catalog()`: feature support per provider and model.

- **Guide: [choosing a model for knowledge-graph extraction](docs/knowledge-graph-extraction-models.md)**:
  a measured comparison of local and hosted models on ontology-constrained entity and relationship
  extraction (precision, coverage, time), the prompt rules and second-pass strategies that change
  results, and recommendations.
- **Registry entries**: `claude-haiku-5-5` (1M context, 128K output, adaptive thinking, effort
  low..xhigh plus `max`) and `gpt-6-luna` (1,050,000 context, 128,000 output,
  `reasoning_effort` none..xhigh plus `max`), from the vendors' model pages (2026-10-25).
- **Mailbox access is an explicit choice**: `EmailAccount.access`, `"read"` (Read only) or `"write"`
  (Read and write), stored in `to_dict()` / `from_dict()`; `access_text` says it in words.
  `can_write` is the choice (it was "IMAP and SMTP"); `can_send` is `can_write` and an outgoing
  server set. An account stored without it keeps what it could do: `"write"` with an outgoing
  server, else `"read"`. `EmailAccountStore.set_access(access, *, smtp=None, test=True)` changes it
  without connecting again (a new outgoing server is signed in to first with the stored sign-in);
  `public()` has `access` / `access_text`; `abstractcore email status` and the terminal console's
  Email line say "Read only" / "Read and write".

### Changed

- **Plugin floors**: `abstractvoice>=0.18.2`, `abstractvision>=0.3.34`, `abstractmusic>=0.1.17`,
  `abstract3d>=0.3.2` (base install and the `apple`, `gpu`, `all-apple`, `all-gpu` and `vision-*`
  extras).
- `POST /v1/voice/clone` returns the stored record of a local clone under `voice` (name, engine,
  reference text, meta).
- A `one_shot` TTS request the voice backend refuses (too long, unsupported engine) answers `422`
  with the backend's reason.
- A voice request for an engine missing from this install (AbstractVoice names the extra to
  install) answers `501` with the install command instead of `500`.
- A read-only mailbox refuses changes and sends in plain words: "The mailbox <address> is
  read-only: automations only read it." / "Turn on Read and write for <address> to change it or
  send from it." (`email_mailbox_read_only`). `guarded_send` on a read-only account with an
  outgoing server now refuses with `EmailMailboxReadOnly` before connecting.

### Fixed

- The HuggingFace provider's MoE experts fallback no longer raises `ModuleNotFoundError` when
  `transformers` is not installed; it answers "not applicable" as intended.
- **A configured reasoning default overrode the caller's `reasoning_effort=`**: with
  `reasoning: minimal` on the text route, `generate(..., reasoning_effort="high")` (or `"none"`)
  ran as `thinking="minimal"`, mapped to the model's `"low"`, and sent `reasoning_effort: "low"`. Precedence is now `thinking=` >
  a provider-native field on the call (`reasoning_effort=`, `reasoning=`, `think=`, sent as
  given) > the configured effort > nothing. The configured effort also applies only to an
  instance the route describes (same provider or endpoint profile, same model; a reasoning-only
  route applies everywhere): it used to reach every model on the machine. The planner behind
  `prompt_cache_prepare_modules(thinking=None)` follows the same rule. Metadata gains
  `thinking_source` (`thinking` | `reasoning_effort` | `configured_default`); a raw
  `reasoning_effort=` is reported as `thinking_requested`, and as `thinking_effective` on
  providers that forward it verbatim; the route summary reports an unapplied default as
  `reasoning: None`, `reasoning_source: not_applied:<reason>`.
- **An explicit output budget was cut to a guessed ceiling on unregistered models**:
  `max_tokens=12000` on a model missing from `model_capabilities.json` was clamped to the
  4096 `default_capabilities` guess, truncating JSON output. For an unregistered model the per-call
  budget is now sent as given and the server enforces its real limit; registered models and
  constructor caps still clamp, with the warning naming the actual source. A GGUF n_ctx clamp
  stays in force for unregistered local models.
- **LM Studio `thinking=` reached the model only for "off"**: the control rode
  `chat_template_kwargs`, which LM Studio's OpenAI-compatible endpoint ignores, while metadata
  reported `thinking_effective="on"`. The unified control now travels as the top-level
  `reasoning_effort` (`"none"` = off, the declared level, or `"medium"` for on), which LM Studio
  maps into the chat template on plain, message-history and tool-history requests, sync and
  async. `thinking="off"` no longer appends the assistant
  no-think prefill on top (it rendered the empty think block twice); the prefill remains the
  off switch only after the server rejected `reasoning_effort`. Models without a surface LM
  Studio can drive (Kimi `thinking` param, budget-only, surface-less) are no longer claimed.
  `thinking=` no longer routes to the native `/api/v1/chat` endpoint, which dropped the control
  for history/tool/async requests while still claiming it; `reasoning=` keeps that lane.
- **vLLM thinking controls never reached the server**: they were posted inside a literal
  `extra_body` JSON field, which vLLM ignores. `chat_template_kwargs`, `reasoning_effort`,
  `thinking_token_budget` and the other vLLM extensions are now sent at the top level, and a
  caller's `reasoning_effort=` / `chat_template_kwargs=` are forwarded. The template switch is
  sent under the name the model declares (no guessed `enable_thinking` claimed for models that
  have none); models with levels and no switch (DeepSeek V4, Mistral Small 4) get
  `reasoning_effort`; GPT-OSS gets `reasoning_effort`; Seed-OSS gets `thinking_budget`;
  Nemotron `low_effort` is sent; a token budget alone is no longer reported as an applied level.
- **OpenRouter ignored `thinking=`**: it is now sent as OpenRouter's `reasoning` object
  (`effort` / `enabled`), with the lowest declared effort (warned) for models whose reasoning
  cannot be disabled.
- **MLX text-lane usage counted the prompt with a character estimate** although the tokenizer
  was loaded. The prompt is now counted with
  the loaded tokenizer exactly as mlx_lm tokenizes it; the estimate is used only when no
  tokenizer can count.

## [2.29.0] - 2026-10-25

### Added

- `MessageSummary.labels`: the message's Gmail labels (`X-GM-LABELS`), read with every summary and detail
  (`get`, `get_many`, `search`, `fetch_new`, `thread`) when the server advertises `X-GM-EXT-1`, never asked of
  another server; `()` elsewhere (IMAP keywords stay in `flags`). In `to_dict()` as `labels`.
- The fake IMAP server's `add_message(..., labels=...)`.

## [2.28.0] - 2026-10-25

### Added

- Mailbox verbs on `EmailClient`, each on a list of UIDs and inside `session(write=True)`:
  `mark(uids, seen=, flagged=)` (\\Seen, \\Flagged), `label(uids, add=, remove=)` (Gmail labels through
  `X-GM-LABELS` when the server advertises `X-GM-EXT-1`, IMAP keywords elsewhere), `move(uids, to_folder)`
  (`UID MOVE`, else COPY + \\Deleted + `UID EXPUNGE` of exactly those messages) and `delete(uids,
  permanent=False)` (to the special-use \\Trash folder, else a usual trash name; `permanent=True` expunges).
  They run on a connection limited to those commands (`MailboxIMAP4`; a body FETCH stays PEEK-only).
- `EmailAccount.can_write` (IMAP and SMTP; `can_write` in `EmailAccountStore.public()`): an account with IMAP
  only is a read-only mailbox and every change refuses before connecting with `EmailMailboxReadOnly`
  (`email_mailbox_read_only`).
- `client.search(...)` takes a typed query: `from_` (address or domain), `to`, `subject`, `text`, `since`,
  `until`, `unseen`, `flagged`, `labels`, with `folder` and `limit`; newest first. `SearchCriteria` gains
  `text`, `flagged` and `labels`.
- `client.thread(uid)`: the conversation of a message (References / In-Reply-To both ways), oldest first.
- `client.build_forward(uid, to=, note=, include_attachments=)` and, through the recipient policy and send
  limits, `EmailContext.reply(uid, text, reply_all=)` and `EmailContext.forward(uid, to, note=,
  include_attachments=)`.
- `session(write=True)`: one connection for reads and changes.
- Test servers: the fake IMAP server applies STORE (flags, keywords, Gmail labels), COPY, MOVE (optional),
  EXPUNGE / UID EXPUNGE, lists a special-use \\Trash, and searches TEXT, FLAGGED, KEYWORD, X-GM-LABELS and
  HEADER.

## [2.27.0] - 2026-10-25

### Added

- `EmailClient.session()`: one read-only IMAP connection (one sign-in) for every read inside it
  (`fetch_new`, `get`, `get_many`, `search`...); nested sessions reuse the outer one.
- `EmailClient.get_many(uids, folder=..., max_message_bytes=...)`: several messages, each exactly as
  `get(uid)` reads it (whole text/HTML bodies up to the reading limit, `skipped` over it, attachments as
  metadata), on one connection with one header/structure FETCH per 100 UIDs and one PEEK FETCH per
  distinct text section; a UID the folder does not hold is a typed `EmailMessageNotFound` value, never a
  failure of the others. A mail watcher reading 50 new messages now signs in once and sends at most four
  FETCHes (it opened one connection per message before, about 10 s each on a remote server).

### Fixed

- `session()` types only its own connection and sign-in failures: an error of the caller's own raised
  inside the block (a full disk while storing what was read) passes unchanged instead of reading as a
  mail connection error.
- A message a server refuses to FETCH no longer blocks a mailbox read with `get_many`: the refusal is a
  message-level error (`email_protocol_error`, `email_server_error`, `email_message_not_found`), so a
  caller can read the batch one by one and pass only that message (AbstractRuntime's mail watcher does,
  from its release that requires 2.27.0).

## [2.26.4] - 2026-10-21

### Added

- **AI agent skill** at `skills/abstractcore/SKILL.md`, with portable Python integration and
  operating recipes for provider selection, bounded generation, sessions, streaming, typed
  extraction, host-controlled tools, embeddings, model management and HTTP serving. See
  [Integrating and operating AbstractCore](docs/agent-usage.md) for the canonical guide.
- **Tencent Hy-Memory-30B-A3B** (`hy_v3`, 30B total / 3B active MoE, for long-term memory
  extraction): registry architecture `hy_v3` and model `hy-memory-30b-a3b`, with
  aliases for the BF16, FP8 and GGUF repositories and the three GGUF file names. Runs through
  `huggingface` (transformers and GGUF) and `mlx`.
- **MLX `hy_v3` model class** (`abstractcore/providers/mlx_hy_v3.py`). mlx-lm ships none; the
  class is registered as `mlx_lm.models.hy_v3` only when mlx-lm has no module of that name. It
  matches transformers' `HYV3ForCausalLM` (float32 router, correction bias that chooses experts
  without weighting them, float32 shared-expert sum) and keeps the router in full precision when
  quantizing. The same file can ship next to converted weights as `hy_v3.py`. Its weight names
  follow the mlx-lm MoE convention (`mlp.switch_mlp.*`, `mlp.router.expert_bias`), so
  `mlx-community/Hy3-preview-*` quants load too.
- Published MLX quants of Hy-Memory-30B-A3B, made with that class:
  `mlx-community/Hy-Memory-30B-A3B-4bit` (4.5 bits per weight, 16.9 GB) and
  `mlx-community/Hy-Memory-30B-A3B-8bit` (8.5 bits per weight, 32.0 GB), affine group 64 with the
  router and its correction bias in full precision. They bundle the class as `hy_v3.py`, so plain
  mlx-lm loads them too. Both, with the tencent GGUF Q4_K_M, are in the model download catalog
  (row `hy-memory-30b-a3b`).
- `thinking_control.effort_disable_value`: for templates whose one effort variable is also the
  on/off switch (Hy-Memory `reasoning_effort`: `high`, `low`, `no_think`). The MLX, transformers,
  GGUF, vLLM and OpenAI-compatible providers send `no_think` for `thinking=False` and a declared
  level for `thinking=True` (`high` for Hy-Memory), instead of an `enable_thinking` flag the
  template ignores. OpenAI-compatible servers get `no_think` only inside `chat_template_kwargs`,
  never as the top-level `reasoning_effort`. Metadata reports `no_think` as `off`.

### Fixed

- Tool calls in the `<tool_calls><tool_call>name<tool_sep><arg_key>…` form are parsed, including
  calls without arguments, and the wrapper no longer leaks into streamed or cleaned content.
  A call whose name would be prose (no `<tool_sep>`) is rejected instead of returned with a
  garbled name, and a call cut inside an argument value is not executed. A generation cut right
  after `name<tool_sep>` (for example at `max_tokens`) is not executed as an argument-less call:
  an argument-less call counts only when its `</tool_call>` arrived.
- Tool parsing (GLM / Laguna / HY V3 `<arg_key>` lane): a call whose argument value mentions
  `<tool_sep>` or `<arg_key>…</arg_key>` (for example a file being written about this format) is
  parsed; `<tool_sep>` is recognised only where it ends the tool name.
- `clean_tool_syntax`: an unclosed trailing `<tool_call>` is removed once parsed as a call, but
  only when its body starts like a call (JSON object, `<function=`, `name<tool_sep>` or
  `name<arg_key>`); prose after a call that mentions `<tool_call>` is kept.
- Streaming: a closed tool envelope whose body no parser accepts is reported in
  `metadata["unparsed_tool_call"]` with `reason: "unparseable"` instead of disappearing (all
  families). The HY V3 `<tool_calls>` wrapper is scanned only for the `hy_v3` architecture, so
  Laguna, GLM and unnamed streams keep prose that mentions `<tool_calls>`.
- Transformers: assistant `tool_calls` from the OpenAI wire (arguments as a JSON string) reach
  the chat template as objects. Templates that iterate the arguments (Hy-Memory, GLM, Laguna)
  used to raise, and the lane fell back to a plain prompt without the model's format or its
  thinking control. A request with an empty prompt after a tool result no longer adds an empty
  user turn.
- GGUF control plane: explicit sampler zeros are values (`temperature=0.0` is greedy, `top_k=0`
  and `min_p=0.0` disable those filters) and `top_k`, `min_p`, `typical_p` and `repeat_penalty`
  follow the request, the provider and the registry before the lane defaults. This changes
  `temperature=0.0` and `top_k` for every GGUF model on that lane.
- Transformers: Hy-Memory's experts are sized from `expert_hidden_dim` (the checkpoint's
  `moe_intermediate_size` does not match its tensors), and MoE models use Transformers' `eager`
  experts loop when torch has no `grouped_mm` kernel on the device (torch 2.8: CPU and MPS).
- A Hugging Face cache snapshot path (`.../models--org--name/snapshots/<revision>`) resolves to
  the repository's registry entry; it used to fall back to architecture defaults.
- Transformers on Apple/MPS: torch 2.8.x and 2.10.x get a load-time warning. Their causal
  `scaled_dot_product_attention` in float16/bfloat16 is wrong past about 20 prompt tokens
  (`ABSTRACTCORE_TRANSFORMERS_ATTN_IMPL=eager` avoids it).

### Changed

- Documentation includes agent-skill registration, explicit credential handling, retry and
  timeout defaults, and matching AI-readable indexes for version 2.26.4.
- GLM / Laguna `<arg_key>` tool calls cut inside an argument value (with or without a closing
  `</tool_call>`) are no longer executed with that argument missing; they are reported as
  unparsed. Previously they ran with that argument missing.

## [2.26.3] - 2026-10-18

2.26.1 and 2.26.2 were not published on PyPI; their Windows fixes ship in this release.

### Fixed

- **Hugging Face (transformers) prompt cache with transformers 5.20 or newer**: a warm call
  feeds only the new part of the conversation again. transformers 5.20 removed `Cache.crop`
  with a positive length; the cache is now cropped with the negative form (drop that many
  tokens), which every supported transformers version accepts. With 5.20, every warm call
  re-read the whole conversation (correct output, no prefill savings).

## [2.26.1] - 2026-10-17

Windows fixes.

### Fixed

- **Console output**: `abstractcore` (`--status`, `--config`), `abstractcore-chat`,
  `abstractcore-endpoint` and the apps (`summarizer`, `extractor`, `judge`, `intent`,
  `deepsearch`) no longer stop with `UnicodeEncodeError` when their output is piped or redirected
  on Windows; a character the code page lacks is written as `?`
  (`abstractcore.utils.stdio.safe_stdio`).
- **Process trees on Windows**: a command or browser tool that is stopped (`hard_kill_tree`) ends
  every process it started (`taskkill /T /F`), not only its own process.
- **LM Studio models** in `~/.lmstudio/models` are found by the vision catalog on every OS.
- **Model downloads into a cache without symbolic links** (Windows without Developer Mode, where
  huggingface_hub stores each file as a copy in `snapshots/<revision>/`): `abstractcore models
  download huggingface <repo>` reports the download as complete instead of "planned file(s) are not
  whole", and an interrupted-download marker counts those copies as finished.
- **Hugging Face downloads on Windows** run to the end. The download process stops when the
  process that started it exits; on Windows it now watches that process through a process handle,
  because a virtual environment's `python.exe` is a launcher and the parent process id is the
  launcher's. Downloads from the gateway console (for example the default speech-to-text model,
  faster-whisper `large-v3`) previously stopped after a second with "the Hugging Face download
  process exited 75".

## [2.26.0] - 2026-10-15

### Security

- **No OS keychain, on any OS** (operator ruling 2026-10-10). `abstractcore.comms.email.SecretVault` seals with AES-256-GCM under ONE key file — by default `<config dir>/secrets/sealing.key` (0600 in a 0700 folder, 32 bytes from `os.urandom`, made on first use); a host passes its own (`SecretVault(dir, key_file=...)`, `EmailAccountStore(..., key_file=..., vault=...)`; AbstractGateway uses `<data dir>/secrets/sealing.key` for every store of its data folder). Each seal binds the store's place relative to the key root, so a folder moved or restored with its `secrets/` keeps working and a sealed file copied into another store does not open. The `keyring` dependency is removed and nothing imports it (the email test suite fails any test during which `keyring` is imported). On Windows, where Python's modes only toggle the read-only flag, the key folder and file also get a best-effort owner-only ACL (`icacls /inheritance:r /grant:r <user>`). New helpers `ensure_key_file`, `read_key_file`, `key_fingerprint`.
- Credentials sealed by an older version with the key in a keychain are **never opened** (no keychain call, no password prompt): `load()` raises `EmailSecretUnavailable` (`email_secret_sealed_with_keychain`, or the host's own sentence and code), `legacy_keychain()` / `retire_legacy_keychain()` let a host mark or move such a store, and `public()` says `secret_storage: "old-keychain"` with the sentence in `secret_warning`. Stores sealed with the older per-store key file (`secret.key`) are opened and re-sealed under the sealing key (`reseal_legacy=False` reads without writing). `secret_storage` is now `sealing-key` | `old-keychain` | `key-file` (was `os-keychain` | `key-file`); `--key-storage` accepts `auto` / `file` only (both mean the key file), `key_backend="keyring"` is refused. What the key file protects (copies without `secrets/`; not code running as the same user, as before) is in docs/email.md.

### Changed

- Requires AbstractVoice 0.15.0 or newer in the base install and in the `[apple]` and `[gpu]` extras (`abstractvoice[all-apple]`, `abstractvoice[all-gpu]`), the version whose engine runtime carries the mlx-whisper engine; the route engine check's floor moves with it.
- Speech input (`input.voice`) recommends Whisper `large-v3` on every host (was `base`). On Apple silicon with the apple setting the pick is AbstractVoice's `mlx-whisper` engine, which runs it on the Apple GPU (about 1.4 s for a 17-second clip on an M5 Max, against about 20 s on the processor); the light install and every other host keep `faster-whisper` (CUDA on an NVIDIA GPU). Stored routes are never changed; fresh installs and `apply-recommended` follow the new pick. On a processor, the recommendation notes that `large-v3-turbo` is faster (about 6 s for that clip).

### Added

- `mlx-whisper` speech-input provider: route alias, weights probe and download (`abstractcore models download mlx-whisper large-v3`), catalog rows `whisper-large-v3` and `whisper-large-v3-turbo` (both Whisper engines).
- `recommendations.voice_input_hint(route, host)`: the served one-line hint for a configured speech-input route (on Apple silicon, a faster-whisper route runs on the processor while mlx-whisper runs the same model on the GPU). The capability-defaults grid carries it on the `input.voice` row as `route_hint` `{code, sentence, route}`.

### Fixed

- The Hugging Face weights probe counts `.npz` weight files (MLX checkpoints such as `mlx-community/whisper-large-v3-mlx`), which it reported as not downloaded.

## [2.25.1] - 2026-10-08

### Security

- **macOS command sandbox, "Deny everything, allow listed workspaces": the shared temp folders are
  denied too.** The profile denied only user data (`/Users`, `/Volumes`, `/private/var/root`,
  `$HOME`), so an unlisted file under `/private/tmp` or `/private/var/folders` stayed readable. Both
  are now denied (read and write); system folders (`/usr`, `/System`, `/Library`, `/opt`,
  `/usr/local`, `/Applications`) stay readable and unwritable; xcrun's cache files and the run's
  private TMPDIR keep working. Test: `tests/tools/test_sandbox_macos.py`.
- **`browser_probe` serves local pages from a scoped loopback origin, never `file://`.** A page in
  an allowed workspace could embed `file://` subresources (img, iframe, stylesheet) from a refused
  folder, and Chromium loaded them. Local targets are now served from a private
  `http://<random name>.localhost:<port>` origin that answers only for files the run's `_sandbox`
  stamp can read (new `sandbox.path_readable`, the most-specific-row rule; symlinks resolved);
  `file://` URLs and out-of-scope files are refused and listed in the report ("Local files
  BLOCKED"). A page outside the scope is refused before the browser starts; on a host that called
  `configure_host` a local page without a stamp is refused; library use without a host policy serves
  what the process can read. `browser_probe` accepts the hidden `_sandbox` argument (not in the
  model-facing schema). Side effect: ES-module and `fetch()` pages render as they do over http (the
  `file://` CORS blank no longer happens). Tests: `tests/tools/test_browser_probe.py`.

### Fixed

- **Linux command sandbox: an allowed folder inside a refused one is reachable under bubblewrap.**
  The bwrap profile masked a refused folder with a tmpfs and remounted it read-only at once, so
  bwrap could not create the mount point of a more specific allowed folder inside it ("bwrap: Can't
  mkdir …/parent/child: Read-only file system") and every command failed. The masks are now made
  read-only after every row is bound, so the most specific row wins on Linux as on macOS (a refused
  folder inside the allowed child still refuses its subtree). Landlock already granted the child of
  a refused parent; a test now proves it. Tests: `tests/tools/test_sandbox_spec.py`
  (argv order) and `tests/tools/test_sandbox_linux.py` (real bwrap and Landlock runs, CI job
  `linux-sandbox`).
- **Every provider a capability route can name has a local-weights answer.** The gateway console's
  Voice Input row (faster-whisper / `large-v3`) read "not checked: AbstractCore has no local-weights
  probe for provider 'faster-whisper'" on a machine that had `Systran/faster-whisper-large-v3`
  cached, and output sound and music (stable-audio-3) said the same. `model_materializer.probe` now
  maps each engine's own model id to its storage with that engine's table: faster-whisper
  (AbstractVoice's aliases, then faster-whisper's `_MODELS`, read from its source so CTranslate2
  and torch are never imported), transformers-asr, audiodit, omnivoice, qwen3-tts, piper, f5_tts,
  chroma, stable-audio-3, stable-audio, acestep, sdcpp and mlx-gen / mflux presets, triposr,
  trellis2, step1x and hunyuan3d. Hugging Face storage is judged by the same reader as every other
  HF route; `acemusic` and `elevenlabs-music` are remote. A voice route's provider is resolved the way the
  route runs it before the probe (`local` / `hf` on input.voice, AbstractVoice's `remote` / `compatible` /
  `proxy` aliases are remote). The engines that resolve to a Hugging Face
  repo download it (`abstractcore models download faster-whisper large-v3`). `supported_providers()`
  lists them. Only an id no route offers still answers `unknown` (`no materializer`), now naming
  the provider and what to do. Tests: `tests/config/test_engine_weight_probes.py` (cache layouts
  per provider, no network or subprocess allowed, every route provider covered).
- **`ModelPresence.summary`**: one short sentence per answer ("In the Hugging Face cache.", "Not in
  Piper's voice folder.") that grids print under the state; the long `detail` stays for tooltips.
  Always present in `to_dict()`.
- **Web console Email: no "Advanced" disclosure.** Your own sign-in client is the visible section
  **Sign-in app** and the recipient rules, send limits and watched folder are **Recipients and
  limits** (the operator's rule: no "Advanced" anywhere; the names the consoles share). The sign-in
  refusal says "add your own client id under Sign-in app". Tests: `tests/test_console_email_tab.py`.

## [2.25.0] - 2026-10-05

### Added

- **Command sandbox** (`abstractcore.tools.sandbox`): `execute_command` and the persistent
  `shell_exec` session run inside an OS sandbox built from the run's effective workspace set, which
  the host stamps as the hidden `_sandbox` argument (`SandboxSpec`: private workspace, posture
  `allowed_only` | `any_except_denied`, default mode, allowed rows ro/rw, refused rows, built-in
  refusals and the host's exceptions). macOS: `sandbox-exec` with a generated profile; Linux:
  `bwrap`, or Landlock for the allow-list posture. The most specific row wins; built-in refusals
  are absolute. No sandbox available: the call returns `success: false` with one sentence and runs
  nothing, unless the host allowed unsandboxed commands. `configure_host(env=…,
  unsandboxed_commands_allowed=…)` (set once by the host at boot) gives the scrubbed environment
  every command starts from (plus a private `TMPDIR` in the run's workspace) and makes an unstamped
  spawning call refuse; `host_policy()` / `host_sandbox_kind()` report it. Results carry
  `sandbox: {kind, …}` and a `Sandbox: …` line. Library use without a host policy is unchanged.

- CI: a `linux-sandbox` job installs bubblewrap on Ubuntu and runs `tests/tools/test_sandbox_linux.py`
  (bwrap and Landlock); the job fails when any of those tests is skipped, so the Linux sandbox is verified
  on a real Linux host on every push to main and every pull request.

- `POST /v1/chat/completions` accepts OpenAI's `response_format` on every provider:
  `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"name", "schema", "strict"}}`.
  Providers that constrain decoding receive the schema; every answer goes through the
  structured-output handler and is validated against the caller's schema (feedback retries). An
  unusable `response_format` answers `400 invalid_response_format`, `response_format` with `tools`
  answers `400 unsupported_parameter`, and an answer that still does not match answers
  `500 structured_output_invalid`. A streamed request receives the validated JSON as one chunk.
  `abstractcore.structured.json_schema` (`response_model_for`, `validate_instance`) is the validator.

- Console **About** (the *i* button in the top bar): the compact About card shared by every
  AbstractFramework app (UI kit `AfAbout`) with AbstractCore's version, the AbstractFramework and
  AbstractGateway versions installed on this host, the links and the licence line; no package list.
  `abstractcore.utils.identity.about_card_html` (with `about_version_facts`, `about_links`) renders
  it; the kit's `af-about` CSS is vendored by `python -m abstractcore.console.theme_sync`.

- `POST /v1/audio/music` accepts `seconds` (the clip length; same value as `duration_s`, which
  stays accepted). A non-positive length or two lengths that disagree answer `400`. The sound
  output's `seconds`/`duration_s` and `model` reach the music plugin with the task
  (`text_to_audio`), so a sound effect runs the route's model for the requested length.

- `models delete huggingface org/repo:QUANT` (and the Gateway's Models-page Delete) removes only
  that GGUF quant's files and keeps the repo's other quants; the whole repo goes when it was the
  last model file set. A quant that is not in the cache answers `not_found`.

### Fixed

- `POST /v1/audio/music` with `task: "text_to_audio"` returns the generated sound effect; it read
  only the `music` output and answered `500` for the `sound` output a sound effect produces.

- `POST /v1/chat/completions` with an unknown provider, or a model the provider reports missing, answers `404` with `code: "model_not_found"` in the OpenAI error envelope instead of `500`. The registry raises `UnknownProviderError` (a `ModelNotFoundError` and still a `ValueError`).

- A Hugging Face / MLX cache delete is planned on its own repo only. The cache API resolves a
  commit hash to the first repo that holds it, so a mirror or duplicated repo sharing a commit
  could be deleted in place of (or along with) the requested one.

### Changed

- The music plugin floor is `abstractmusic>=0.1.16` (base, `[apple]` and `[gpu]`): 0.1.16 runs the requested Stable Audio 3 checkpoint (the SFX checkpoint for sound effects) for the requested `seconds`.

- Console theme CSS re-synced from UI kit 0.8.0. The terminal console crate
  `abstractcore-console` is versioned 0.8.0 with this release.

## [2.24.0] - 2026-10-03

### Added

- Hosting applications can compose the Core ASGI server with a request-scoped
  `ServerAuthPolicy` and `use_server_auth_policy()` context manager. Host tokens
  stay separate from standalone server credentials; policies remain isolated
  across concurrent requests and restore after errors. Optional unauthenticated
  access preserves restrictions on server-held provider credentials.

### Fixed

- Prompted tool-call parsing exposes structured `tool_call_error` diagnostics for
  rejected calls; streaming malformed envelopes expose the same diagnostic so
  agents can recover.

## [2.23.1] - 2026-10-02

### Fixed

- MLX native lane, prefix cache on small Macs: the prompt cache now sizes itself to the machine — budget `min(8 GiB, working_set / 4)` and a 512 MiB reserve on top of the measured free memory — instead of mlx-vlm's automatic `working_set / 10` budget plus a `max(1 GiB, working_set / 10)` reserve. On a 24 GB Mac running a 27B model that reserve alone was more than the model left free, so every snapshot store was skipped (`native_apc_store_skipped`) and every turn re-prefilled the whole conversation. `mlx_cache_memory_max_gb` still sets the budget explicitly; the degraded reason now also names free memory as a cause.
- MLX native MTP: a text route with no `speculation` key now inherits optional MTP (`native_mtp`, `require_acceleration: false`) for an artifact whose MTP support is verified, as the console's "Workflow / Gateway default" label always said. Only an explicit `false` turns it off. Before, absence meant off, so any save that dropped the key (a provider move, an MTP picker left on "default") silently disabled speculation (9 instead of 17 tok/s on Qwen3.8-27B oQ4e).

## [2.23.0] - 2026-10-01


### Added

- `McpClient.initialize()` and `McpStdioClient.initialize()` run the MCP handshake explicitly and
  return the server's `initialize` result (`serverInfo`, `protocolVersion`, `capabilities`);
  `initialize_result` keeps it. `list_tools_page(cursor=None)` returns one `tools/list` page and
  its `nextCursor`.
- `McpStdioClient(..., inherit_env=False)` starts the server with exactly the given `env`
  instead of this process's environment plus `env`.

### Changed

- A stored policy written before the two lists existed migrates on load: an allowlist's entries
  become Always allowed, a denylist's entries become Always denied, the mode is kept. The stored
  and returned policy keeps `entries` (the list the mode uses), so readers of `{mode, entries}`
  keep their meaning; `{mode, entries}` bodies are still accepted.
- A domain entry now also covers its subdomains (`example.com` matches `a@mail.example.com`,
  never `a@badexample.com`); before, each subdomain needed its own entry.
- The account's own addresses (registered address and mailbox address) are always allowed; the
  email context, `POST /acore/email/policy/check` and `abstractcore email policy check` pass them.

### Fixed

- `McpClient` (Streamable HTTP) now sends `initialize` and the `notifications/initialized`
  notification before its first request, sends the server's `MCP-Session-Id` on every later
  request and the negotiated `MCP-Protocol-Version`, and reads responses sent as
  `text/event-stream`. It used to post `tools/list` without a handshake, which conformant servers
  refuse.
- `McpStdioClient` sends `notifications/initialized` after `initialize` (it sent `initialized`,
  which servers ignore, so strict servers refused every later request).
- `list_tools()` on both clients follows `nextCursor` and returns every page (it returned the
  first page only); a server that repeats a cursor or exceeds 100 pages raises `McpProtocolError`.
- Recipient rules: the email recipient policy has two lists, `always_allow` ("Always allowed")
  and `always_deny` ("Always denied"), each holding exact addresses (`name@example.com`) or
  domains (`example.com`, which also covers its subdomains). The mode decides only recipients on
  neither list: `allowlist` ("Only the Allowed list") refuses them, `denylist` ("Anyone not on
  the Denied list") allows them. Precedence, in one function (`evaluate`): the account's own
  address is allowed, then Always denied refuses, then Always allowed allows, then the mode.
  To, Cc and Bcc are all checked, for agent sends and notifications alike. A refusal reads
  "Not sent: x@denied.gov is on your Always denied list (denied.gov)."
- `GET /acore/email` policy carries `self_addresses` (the own addresses, normalised: always
  allowed, shown fixed by the consoles).
- `RecipientPolicy.build(..., always_allow=, always_deny=)`, `with_changes(always_allow=,
  always_deny=)` (a given list replaces that list), `EmailAccountStore.set_policy(always_allow=,
  always_deny=)`, `PUT /acore/email/policy` fields `always_allow` / `always_deny`, and
  `abstractcore email policy set --always-allow <entry> --always-deny <entry>`. `policy show`
  prints both lists. Each verdict carries `source` (`self`, `always_deny`, `always_allow`,
  `mode`).
- In denylist mode the account's own address was denied when a caller passed it as "self" (it was
  merged into the mode's matched set). Self is now its own first precedence step.
- Changing the registered address stored the policy as an object instead of its dict form.
- The web console's Email tab (Advanced) shows the mode ("Only the Allowed list" / "Anyone not on
  the Denied list"), the **Always allowed** and **Always denied** lists and the sentence "Denied
  always wins. Your own address is always allowed. A domain also covers its subdomains."; every
  add, remove or mode change saves at once. The own address shows as a fixed chip ("(your
  address)", not removable). The limits read "Send at most [n] per hour and [n] per day.".

## [2.22.0] - 2026-10-01

Mailbox servers are found from the address, the web console's Email tab connects over IMAP with
every server field visible and pre-filled, a settings save keeps the keys this version does not
know, and transcription routes written with a download provider are repaired. The terminal console
`abstractcore-console` 0.6.0 ships with this release.

### Added
- `abstractcore.comms.email.discovery.discover_servers(address)` and `POST /acore/email/discover`:
  a mailbox's IMAP and SMTP servers are found from its address (known providers, the domain's
  autoconfig file, the Thunderbird ISPDB, DNS SRV, then MX; HTTPS only, public hosts only, safe
  XML). `PUT /acore/email` and `abstractcore email connect` without servers discover them; nothing
  found is a 400 `email_discovery_failed` listing the steps tried. `abstractcore email discover
  <address>` prints the result.
- `abstractcore.comms.email.discovery.server_defaults(address, discovered=None)`: the server
  fields a mailbox form pre-fills (the discovered servers and login, else the standard
  `imap.<domain>` 993 SSL and `smtp.<domain>` 465 SSL), with one sentence saying which.
  `POST /acore/email/discover` and `abstractcore email discover --json` return it as `defaults`.
- `PUT /acore/email/folder`, `EmailAccountStore.set_folder()` and `abstractcore email folder
  <name>`: the folder the mailbox is read from changes without connecting again (empty = INBOX).
- `GET /acore/email` and `abstractcore email status --json` list `oauth_providers` (whether this
  version has a built-in sign-in client for Google and Microsoft) and `registered_address_stored`.
- `abstractcore.console.themes.KIT_SWITCH_CSS` and `KIT_FORM_CSS`: the UI kit's switch and form,
  card and tabs rules (ui-kit 0.3.3), copied verbatim by `abstractcore.console.theme_sync`
  (`parse_kit_block`), which refuses a kit without them.
- Model catalog: an artifact may carry `route: {key, provider, model}`, the capability route that
  runs it when the engine is not the download provider (`model_catalog.route_for_download`).
  The speech input model (Hugging Face `Systran/faster-whisper-base`) is run by faster-whisper
  `base`.

### Changed
- Web console, Email tab: in order, **Email address** (the only field with a Save button),
  **Mailbox**, the **Agent email tools** switch, and **Advanced**. The Mailbox tabs are **IMAP**
  (first, the default), **Google** and **Microsoft**. The IMAP pane shows every field: Mailbox
  address, Password, and Incoming mail (IMAP) and Outgoing mail (SMTP) as Server / Port / Security
  rows, filled with `imap.<domain>` 993 SSL and `smtp.<domain>` 465 SSL as soon as the address has
  a domain, then with the discovered settings, never over a field you edited; one line says where
  they came from. There are no User name or Display name fields: a small link "My provider uses a
  different login name" shows a Login field, and "Custom certificate" shows the CA file. One
  **Connect** tests reading and sending, then stores; an error names the step that failed. Once
  connected, the Mailbox card shows the status line, the **Active** switch, **Test**, and
  **Disconnect** with an inline confirmation. Advanced is three short sentences saved as you edit:
  who your agents may send to, "At most N per hour and N per day", and the watched folder.
  "Save and test", "Turn on/off", "Save policy" and "Save limits" are gone; the CLI hint uses
  `--password-stdin`. Forms are at most 720 px wide with labels above the fields.
- Web console and terminal console, Email: the address is asked once. With no email address
  stored and no mailbox, the mailbox form's address is the only address field (connecting sets the
  email address from it). With an email address stored, the mailbox form shows "Mailbox account:
  <address> — Use a different account"; the link shows the field, prefilled, and the email address
  is read-only until you connect or go back to it. "Your mailbox is a different account" shows only
  when the two addresses differ.
- Email send limits default to 100 per hour and 1000 per day (were 20 and 100). Connecting a
  mailbox does not store the defaults, so an account where nobody set limits follows the
  defaults; limits set with `abstractcore email limits set`, `PUT /acore/email/limits` or the
  console are stored with `set_by: "user"` (only the windows set) and kept across upgrades.
  `abstractcore email limits reset` (`EmailAccountStore.reset_limits()`) follows the defaults
  again. The limits document gains `source`: `default` | `user` | `legacy`.
- Connecting a mailbox sets the email address when none is stored. A connection given no display
  name keeps the stored one, else uses the address's local part (`abstractcore email connect
  --display-name` still sets it); a connection given no user name signs in with the discovered
  form, else the address.
- Web console on phones: the content uses the full width (flat sections, one page scroll); the
  list panels fold from their heading and the browser remembers it. The dark/light control is a
  "Dark theme" switch.
- `abstractcore email` texts say "Email address" and "Use this mailbox".
- Terminal console `abstractcore-console` 0.6.0: the **Email** screen follows the web console card
  by card: Email address with its own Save; the Mailbox card with the tabs **IMAP** (first, the
  default), Google and Microsoft, the IMAP tab showing every server field pre-filled from the
  address (standard values at once, then `abstractcore email discover --json` `defaults`, never
  over an edit), Login and CA file behind small links, the address asked once, and one Connect;
  connected: status line, the **Active** switch, Test and Disconnect with an inline confirmation;
  the **Agent email tools** switch; Advanced as three sentences (recipients, limits, watched
  folder) saved as you edit, every failure with its cause inline. On/off settings on every screen
  are switches (`[x]` on, `[ ]` off, `[-]` unavailable with the reason; `Space` or `Enter`) that
  apply at once; switching on a flag marked UNSAFE still asks first. The Routes screen reads a
  route whose provider is no engine (for example `input.voice` = `huggingface`) as "unknown
  engine" with AbstractCore's reason. It needs this release's `abstractcore email discover` and
  `abstractcore email folder`. See [Terminal console](docs/console-tui.md#email-keys).

### Fixed
- A Hugging Face model on a computer with no Hugging Face cache yet reads as not downloaded
  (`absent`, downloadable), not `unknown`: a fresh install's Transcription card said "Unknown" and
  "Download all" skipped the model.
- Transcription showed "Engine missing: unknown AbstractVoice engine 'huggingface'": the
  recommended download plan asked AbstractVoice for the engine of the download provider
  (`huggingface`) instead of the route's engine (`faster-whisper`). Plan rows carry
  `route_provider` / `route_model` and judge that engine; the grid probes the transcription
  model's weights in the Hugging Face cache. Any other unknown voice provider says to pick a
  transcription engine (Multimodal page in the gateway console, Routes in the core console).
  Speech input accepts AbstractVoice's aliases (`whisper`, `local`, `hf`, `transformers`).
- The default allowlist entry follows the registered address when it changes
  (`EmailAccountStore.set_registered_address` swaps the old address for the new one), so a sign-in
  code or a notification to a changed address is no longer refused as "not in the allowlist".
  `evaluate(..., self_addresses=)` lets a caller treat given addresses as allowlist entries.
- Web console: Copy buttons work when the console is opened over plain http from another machine
  (textarea fallback when the Clipboard API is unavailable) and say "Copy failed — select and
  copy" when nothing was copied.
- A settings save keeps the keys this version does not know in `abstractcore.json`: top-level
  keys, unknown fields of every section, unknown `capability_defaults` keys and route keys this
  version cannot parse, unknown `provider_profiles` keys and unknown columns of a profile that
  still exists are written back unchanged. Before, the first save after a restart (any setter: a
  route, a default, a timeout) removed a key you added yourself (a top-level key,
  `vision.user_note`) and every key a newer AbstractCore had written. Known keys are validated as
  before, and a route or profile you delete stays deleted.

### Migration
- Config repair on load: a stored `input.voice` route that holds a catalog download pair
  (`huggingface` / `Systran/faster-whisper-base`) is rewritten to the catalog's route
  (`faster-whisper` / `base`) the first time this version loads the config, after writing a copy
  of the file to `abstractcore.json.route-repair-<time>.bak` (mode 0600). The repair runs once and
  changes nothing else; any other route is left as it is.
- Send limits: an unmarked 20 / 100 stored by 2.21 or earlier (the old defaults, written at
  connect) follows the new defaults 100 / 1000; any other unmarked value is kept as a `legacy`
  limit. Run `abstractcore email limits set` to keep 20 / 100, or `abstractcore email limits
  reset` to follow the defaults.
- Keys written by a newer AbstractCore, or added by hand, survive saves from this version: a
  downgrade followed by an upgrade keeps them.
- `abstractcore-console` 0.6.0 calls `abstractcore email discover` and `abstractcore email
  folder`: upgrade AbstractCore to 2.22.0 together with the terminal console.

### Documentation
- Docker: the server examples name the current image, `ghcr.io/lpalbou/abstractcore-server:2.22.0`.
- [Email](docs/email.md) describes server discovery, the folder verb, the Email tab's cards and
  the terminal Email screen; [Centralized Config](docs/centralized-config.md) describes how a save
  keeps unknown keys and the voice-route repair.

## [2.21.0] - 2026-09-30

The web console works on phones, tablets and any window size, following the AbstractFramework
responsive system of `@abstractframework/ui-kit` 0.3.2.

### Added
- `abstractcore.console.themes.KIT_RESPONSIVE_CSS`: the UI kit's responsive token layer
  (`--tap-min`, `--vh-full`, `--safe-*`, `--gutter`, the coarse-pointer floors,
  `text-size-adjust`). `abstractcore.console.theme_sync` generates it with the themes and refuses
  a kit without that layer. `themes.py` is regenerated from ui-kit 0.3.2.

### Changed
- Web console (`/console`): it uses the framework breakpoints (480, 768, 1024 and 1440 px wide,
  500 px tall), `viewport-fit=cover`, and safe-area padding on the top bar, tabs and page.
  Dialogs open as bottom sheets below 768 px wide or 500 px tall. On touch screens, targets are
  44 px, fields use 16 px text, native selects show a drawn chevron at 44 px, and table text is
  14 px. Card and form grids stay within their pane.
- On phones, the console's tables scroll sideways inside their frame, and long artifact ids stay
  on one line with an ellipsis (the full id is the tooltip).

### Fixed
- Long configuration paths in the Providers and Email tabs wrap inside their pane.
- The Overview key/value cards (Engines) stay within the page at 320 px and with the largest font
  size.

## [2.20.2] - 2026-09-30

Automatic mail is marked so automations never answer themselves, recommendations only name
engines your install has, and media requests can run without a text model.

### Added
- Automatic mail (RFC 3834): `OutgoingMessage(auto_submitted=..., automation_marker=...)` sends
  `Auto-Submitted` (`auto-generated` or `auto-replied`) and `X-AbstractFramework-Automation:
  <marker>`; `EmailContext.automation_marker` stamps both on every `guarded_send` through that
  context (`auto-replied` when `in_reply_to` is set), and `on_sent` reports them with the
  Message-ID. `mark_automatic`, `auto_submitted_value` and the header constants are exported from
  `abstractcore.comms.email`. See [Email](docs/email.md#automatic-mail).
- Message summaries and details carry `auto_submitted` (the `Auto-Submitted` keyword, `None` when
  absent) and `framework_marker` (the `X-AbstractFramework-Automation` value, `""` when absent),
  also in the email tools' results.
- `abstractcore.providers.capability_host.CapabilityHostProvider`: a provider with no text model
  that runs media-only outputs (image, video, voice, music, transcription) through the capability
  plugins. Asking it for text raises `TextGenerationUnavailable` (an `InvalidRequestError`).
- Every host profile carries `engines_installed` (`{mlx, mlx-gen, diffusers, acestep}` ->
  installed in this Python environment; module lookups only).

### Changed
- Recommendations and the fresh-install seed never name an in-process engine your install does
  not have. On Apple silicon without MLX (the light install profile) the text recommendation is
  the tier's model on LM Studio (`qwen/qwen3.5-9b` below 24 GiB, `qwen/qwen3.8-27b` from 24 GiB;
  Qwen3.8 Flash-Next has no LM Studio build, so 128 GiB Macs get the 27B), with
  `basis: apple_silicon_engine_fallback` and the reason in `tier`. MLX-Gen image and video rows
  stay unset with the reason and the install command. With MLX installed the unified-memory tiers
  are unchanged.
- A capability-route write that moves a route to another provider and names no options drops the
  stored speculation request (for example an MLX route's `speculation: native_mtp`);
  `speculation: false` and every other option are kept.

## [2.20.1] - 2026-09-30

Email secrets never on a command line, and the terminal console `abstractcore-console` 0.5.0 (its
2.20.0 publish stopped on a Linux test failure; 0.5.0 never reached crates.io and ships with this
release, with the fixes below).

### Added
- `abstractcore email connect --password-stdin` and `--client-secret-stdin`: read the password or
  the OAuth client secret from stdin (exactly one line; only the trailing newline is removed) so a
  script or program never puts it on a command line, where every local user can read it (`ps`)
  while the command runs. Each refuses to combine with its argv form (`--password <value>`,
  `--client-secret <value>`), with the other stdin flag, or with the wrong sign-in
  (`--password-stdin` with `--oauth`, `--client-secret-stdin` without it), with a typed
  `email_invalid_settings` error naming the fix. `--password <value>` stays for people typing
  commands.

### Security
- The terminal console's Email screen passed the password (`--password=<value>`) and the OAuth
  client secret (`--client-secret=<value>`) in the argv of `abstractcore email connect`, visible
  to other local users while the command ran. It now runs the command with
  `--password-stdin` / `--client-secret-stdin`, writes the secret to its stdin and closes it.
- A request validation error (422) on a secret field of the wrong type (`"password": 123`,
  `"client_secret": [...]`) no longer logs or returns the value: the server redacts the input of
  any error whose field path names a secret, on every route.

### Fixed
- Terminal console: cancelling or timing out a command kills its whole process group, so a
  child it started cannot keep the output pipes open (on Linux the OAuth2 **Cancel sign-in**
  waited 30 s; this failed the crate's release test).

## [2.20.0] - 2026-09-30

Email becomes a configured, encrypted, policy-bound account. The terminal console ships as
`abstractcore-console` 0.5.0 with a new Email screen.

### Added
- `abstractcore.comms.email`: one typed mail library used by the CLI, the consoles, the tools and
  hosts. IMAP is read-only (EXAMINE, BODY.PEEK, and a connection that refuses any mutating
  command); SMTP sends with attachments and reply threading; TLS is always verified (SSL or
  STARTTLS, optional private CA); search takes typed fields (sender address or domain, recipient,
  subject text, dates, read state); `fetch_new` reads incrementally with UIDVALIDITY cursors;
  bodies are returned whole. Errors are typed from protocol codes with a cause and a fix
  (`email_auth_failed`, `email_tls_failed`, `email_unreachable`, `email_mailbox_missing`,
  `email_quota_exceeded`, `email_recipient_refused`, ...).
- Credentials encrypted at rest (AES-256-GCM, key in the OS keychain; a 0600 key file on hosts
  without one, reported by `status`).
- OAuth2 sign-in for Google and Microsoft (XOAUTH2 on IMAP and SMTP, token refresh and rotation,
  device-code and browser flows, custom providers) with your own OAuth client or the built-in
  AbstractFramework client when one is registered for the provider (`BUILTIN_CLIENTS`,
  `resolve_oauth_client`; settings record `client_source`). Available from the CLI (`--oauth
  google|microsoft --client-id <value> --client-secret <value>`; with `--json` the sign-in prompt
  is one stderr line `{"oauth_prompt": ...}`), `/acore/email/oauth/start|finish|cancel`, the web
  console (**Sign in with OAuth2**) and the terminal console (`g`).
- Recipient policy (`allowlist` / `denylist` of exact addresses and domains over To, Cc and Bcc;
  any refused recipient refuses the whole message with the addresses and rule named). A new account
  starts with an allowlist holding the registered address.
- Send limits per rolling hour and day (default 20 / 100), durable across processes.
- `abstractcore email connect|test|status|folders|disconnect|enable|disable|registered-address`,
  `abstractcore email policy show|set|check`, `abstractcore email limits show|set` (all with
  `--json`); credentials as direct parameters.
- `/acore/email` server routes and an **Email** tab in the web console; an **Email** screen (`@`)
  in the terminal console.
- Tools `search_emails`, `get_email_attachment` and `reply_email`; email tool results carry
  `content_trust: "untrusted"` and a fixed notice. Hosts inject a per-user account with
  `set_email_account_resolver` / `use_email_context`.
- Refiner id `send_email_recipient@v2` (self set plus pre-authorised recipients), declared on
  `send_email` and `reply_email`.
- `abstractcore.testing.mailserver`: hermetic IMAP, SMTP (aiosmtpd) and OAuth2 servers with a
  throwaway CA for tests. `aiosmtpd` joins the `test` extra.
- Base dependencies `cryptography` and `keyring`.
- **Agent email tools** (off by default): the email tools use the local account only when it is
  turned on (`abstractcore email agent-tools on|off`, `PUT /acore/email/agent-tools`, the web
  console's Email tab, `a` on the terminal console's Email screen); otherwise they answer
  `email_agent_tools_off`. The settings document carries `agent_tools: {enabled, active, reason}`
  (config field `email.agent_tools`). Hosts with their own resolver keep their own switch.
- Reading by MIME structure: `read_email` / `EmailClient.get` fetch BODYSTRUCTURE and then only
  the text and HTML parts; `get_email_attachment` / `download_attachment` fetch only that part.
  A reading limit (`max_message_bytes`, default 25 MiB) returns a typed skip record
  (`email_message_too_large`, `body_skipped`, bodies `null`) instead of the bodies.
- Message summaries add `has_attachments`, `reply_to`, `in_reply_to`, `list_unsubscribe` and the
  typed priority headers `importance`, `x_priority`, `priority`; `search_emails(has_attachment=)`
  and `SearchCriteria(has_attachment=)`; a `list_email_folders` tool.
- `list_emails` / `search_emails` return `has_more` and `next_cursor` (pass `cursor=` for the next
  page); `limit` is 1 to 100 (`MAX_LIST_LIMIT`).
- Both consoles name the account they configure (the AbstractCore install's, with its settings
  file); [Email](docs/email.md) explains how it differs from a gateway user's account.

### Changed
- `send_email` no longer accepts a `headers` argument (From and Reply-To are always the account's;
  threading headers come from `reply_email`). `read_email`'s `max_body_chars` is accepted and
  ignored: bodies are never truncated.
- `send_email` results no longer include the SMTP host and user name.
- Attachment `size` in `read_email` / `MessageDetail` is the part's size on the wire (encoded) as
  the server reports it; the saved file's size is in the download result.
- `fetch_new` after a UIDVALIDITY rebuild with nothing to resynchronise returns a new baseline
  (`reset=True, baseline=True`, cursor at the newest message) instead of a cursor at UID 0.
- A `limit` above 100 in `list_emails` / `search_emails` is refused with `email_invalid_settings`.

### Removed
- `abstractcore.tools.email_digests.send_email_digest` (sending outside the tools and the host's
  approval gate). Render with `render_email_digest_text` and send with `send_email` or
  `EmailContext.send`.
- The terminal console's Server screen no longer lists the legacy flat email fields.

### Migration
- The `ABSTRACT_EMAIL_*` environment variables, the `ABSTRACT_EMAIL_ACCOUNTS_CONFIG` accounts file
  and the flat `email.smtp_*` / `email.imap_*` config fields are no longer read at use time. The
  first time email is used without a configured account, that configuration is imported once
  (password included, then sealed); afterwards the variables are ignored and `abstractcore email
  status` names each one still set and its replacement. Only the default account of a
  multi-account file is imported. `configs/emails.yaml` is removed.
- Hosts that grant tools by risk refiner: `send_email` now declares `send_email_recipient@v2`; an
  enforcement lane that only knows `@v1` holds the approval ceiling (asks) until it implements v2.

## [2.19.2] - 2026-09-29

A fresh install now transcribes speech locally, and "Use recommended defaults" writes what it
reports.

### Changed
- Speech input joins the recommended starter set: `input.voice` is `faster-whisper/base`
  (AbstractVoice's faster-whisper engine: CUDA on an NVIDIA GPU, the processor elsewhere, Apple
  silicon included) on every host whose platform CTranslate2 supports. The fresh-install defaults,
  `abstractcore config apply-recommended` (the consoles' "Use recommended defaults") and
  `abstractcore models download --recommended` include it, so speech-to-text works without an
  OpenAI key. A route you set yourself is kept. Select it alone with
  `apply-recommended --only stt`.
- The fresh-install marker is `seeded: recommended-v2`. A store an earlier fresh install wrote
  (`recommended-v1`) gains `input.voice` the next time it loads when that route is empty, and is
  stamped `recommended-v2` on its next save; a speech-input route another process saved in the
  meantime is kept. Stores that were never seeded are unchanged.

### Fixed
- `apply-recommended` compares against the store file and always saves. Right after a grid read on
  an NVIDIA host, a fresh store (no file yet) could report the image route "already set", save
  nothing, and show it missing on the next read: the unsaved fresh-install defaults in memory
  followed a cached full host probe. The report's `before` is now what is on disk, and the result
  is written even when every route already matched.

### Security
- Email connections verify TLS (framework backlog 0992 WP0). `list_emails`, `read_email` and
  `send_email` passed no SSL context to `imaplib.IMAP4_SSL`, `smtplib.SMTP_SSL` and
  `SMTP.starttls()`, and on CPython 3.12 that default checks neither the certificate nor the host
  name: anyone on the network path could read the password. Every connection now uses
  `ssl.create_default_context()`; a failed check is refused before login, with the host, the reason
  and the fix. There is no switch that turns verification off. A server signed by a private CA is
  trusted with the new optional `ca_file` field of an account's `imap`/`smtp` block in the accounts
  file (it adds that CA; the host name is still checked).
- `password_env_var` is always the name of an environment variable. A value that did not look like
  a variable name used to be read as the password itself; it is now refused (in the accounts file
  when it loads, and at connection time for the environment/config account) with an error naming the
  fix that never echoes the value. `list_email_accounts` no longer reports such a value as a set
  password.

### Dependencies
- Floors: `abstractvoice>=0.13.2` (PyAV held below 19, which faster-whisper 1.2.1 needs to decode
  audio files) and `abstractvision>=0.3.33` (Diffusers on CUDA falls back to sequential CPU offload
  when model CPU offload does not fit the free GPU memory), in the light install and in the
  `apple` and `gpu` settings.

## [2.19.1] - 2026-09-29

This release makes the `gpu` setting work on Linux + NVIDIA and lets `abstractcore[gpu]` install on
Windows x86_64 with wheels only. Run on a Quadro RTX 5000 (driver 595, CUDA 13): LM Studio text,
llama.cpp GGUF on CUDA, faster-whisper on CUDA, Supertonic speech and Diffusers FLUX.2 klein
images. vLLM installs (0.22, PyTorch 2.11) but was not validated: its first start needs a C
compiler (`build-essential`). The Windows changes are not yet validated on Windows hardware.

### Dependencies
- `openai>=1.0.0,<3.0.0` (was `<2.0.0`). The old cap held vLLM at 0.11.0 in `abstractcore[gpu]`,
  which does not start with Transformers 5; on Linux the gpu setting now resolves a current vLLM
  (0.22 with torch 2.11 on CUDA 13 at release time). The OpenAI API calls AbstractCore makes are unchanged in openai 2.x.
- Floors: `abstractvision>=0.3.32` (its `gpu` settings no longer install MLX-Gen, about 2.1 GB less
  on Linux, and leave stable-diffusion.cpp out on Windows) and `abstractvoice>=0.13.1`
  (faster-whisper on CUDA with CUDA 12 cuBLAS; speech-to-text without TTS credentials), in the
  light install and in the `apple` and `gpu` settings.
- `abstractcore[gpu]` installs on Windows x86_64 with wheels only:
  `vllm; sys_platform == 'linux'` (vLLM is Linux only upstream) and
  `llama-cpp-python; sys_platform != 'win32'` (a source build on PyPI; the AbstractFramework
  installer adds llama.cpp's prebuilt CUDA / Vulkan / CPU build on Windows). The deprecated
  `all-gpu` and `vllm` aliases still map to `gpu`.

### Changed
- Install hints name only the three settings. Every error, CLI message, engine install plan and
  doc says `pip install -U abstractcore` for a light dependency, `abstractcore[apple]` or
  `abstractcore[gpu]` for a local engine, and, on a host with no local-engine setting (Intel Mac,
  Windows on ARM), that the capability is not available there. No message advises a bare package
  or a plugin's own extra.
- The Engines screen installs `abstractcore[apple]` / `abstractcore[gpu]` for MLX, llama.cpp, vLLM
  and Hugging Face. `abstractcore --download-vision-model` no longer pip-installs
  transformers/torch on its own.
- Windows x86_64 has the `gpu` setting in install hints and the Engines screen. The llama.cpp hint
  and engine row there say that the AbstractFramework installer adds llama.cpp's prebuilt GPU
  build and that, with plain pip, llama.cpp is not part of `abstractcore[gpu]` on Windows.
- The camera endpoints and capability hint say the camera plugin (`abstractcamera`) is outside the
  install settings instead of printing a pip command.
- Recommendations on NVIDIA GPUs: `output.image` is `diffusers` /
  `black-forest-labs/FLUX.2-klein-4B` (AbstractVision's Diffusers backend on CUDA, float16).
  With AbstractVision 0.3.32's automatic model CPU offload it generates 768x768 in about 17 s with
  an 8.3 GiB GPU peak on a 16 GB card (about 15 GiB of system RAM holds the idle weights). It is
  fit-gated with that measured peak: an 8 GB card is reported unavailable with a GPU-memory next
  step. Apple silicon keeps MLX-Gen; hosts without a GPU stay "not available". The catalog row is
  now named "FLUX.2 [klein] 4B".
- The recommended LM Studio text download is `qwen/qwen3.5-9b@q4_k_m` (was `@4bit`, an MLX variant
  that LM Studio does not offer off Apple silicon, where LM Studio is the recommendation).
- `apply-recommended`, the defaults grid and `models download --recommended` read the full host
  probe off Apple silicon, so an NVIDIA host gets its image route from `apply-recommended`.

### Fixed
- Speech-to-text runs on the configured `input.voice` route. A transcription
  (`output={"modality": "text", "task": "transcription"}`) with no provider used AbstractVoice's
  default OpenAI engine instead of the configured one (for example local faster-whisper). The
  route now fills a missing provider/model/base_url under the same rules as every other route (a
  provider named on the request, or a call-level `stt_provider`/`stt_model`, still wins), also for
  audio given as an artifact reference without a content type.
- Linux + NVIDIA: llama.cpp's CUDA wheels load without importing torch first.
  `prepare_llama_cpp_import()` also runs on Linux and, for a CUDA build of llama-cpp-python,
  preloads the NVIDIA wheels' `libcudart` / `libcublasLt` / `libcublas` (CUDA 12 and CUDA 13
  layouts), so GGUF models run on the GPU instead of the CPU.
- GGUF on CUDA: when llama.cpp cannot allocate a large context on the GPU, the load takes the next
  smaller context on the GPU and falls back to the CPU only after the smallest one fails there too
  (a CPU retry at a 262144-token context could exhaust system memory). Apple silicon keeps its
  immediate CPU retry.
- Windows: before AbstractCore first imports `llama_cpp`, it adds PyTorch's `torch\lib` folder
  (cuBLAS, cudart) to the DLL search (`os.add_dll_directory` and `PATH`), so llama.cpp's prebuilt
  CUDA wheel can find those libraries without the CUDA toolkit (not yet validated on Windows
  hardware)
  (`abstractcore.utils.windows_dll.prepare_llama_cpp_import`; torch is not imported).
- Windows: the GGUF lane runs `llama_backend_init()` before asking llama.cpp whether it can offload
  to the GPU (the Windows CUDA / Vulkan wheels ship the GPU backend as a separate library loaded at init; not
  yet validated on Windows hardware).
- The server's `/v1/responses` usage reports `input_tokens_details.cache_write_tokens` (0 when the
  provider reports none), which the Responses usage schema of openai 2.x requires.

## [2.19.0] - 2026-09-29

AbstractCore has three install settings: `pip install abstractcore` (light) runs every remote
provider out of the box, `pip install "abstractcore[apple]"` adds every local engine an Apple
silicon Mac can run, and `pip install "abstractcore[gpu]"` adds every local engine an NVIDIA or
AMD machine can run. `abstractcore models recommendations` shows the recommended model for every
capability on every kind of machine. On Apple silicon the fit estimate matches the measured GPU
memory limit, a text model that runs only with a small context says so with the `sysctl` command
for more, the image route is memory-gated, and the Wan2.2 video figures are
AbstractVision/mlx-gen's measurements at AbstractVision 0.3.31's default 832x480 canvas. The
terminal console `abstractcore-console` 0.4.1 switches screens with the Left/Right arrows.

### Install settings

- `pip install abstractcore` now installs everything a remote-inference application needs: the
  OpenAI and Anthropic SDKs (OpenRouter, Portkey, Ollama, LM Studio, vLLM servers and any
  OpenAI-compatible endpoint already used the built-in HTTP client), the built-in tools, media
  inputs (images, PDFs, Office documents), token counting, Glyph compression, the HTTP server and
  console, and the AbstractVoice, AbstractVision, AbstractMusic and Abstract3D capability plugins
  with their remote backends (music and 3D on Python 3.10+). It includes no local engine. The
  install is larger than before (about 600 MB in a fresh Python 3.12 environment, mostly the
  Office-document parsers).
- `abstractcore[apple]` is light plus MLX (text and image input), HuggingFace/GGUF, local
  embeddings, local voice, image, video and music engines, and Playwright for `browser_probe`.
  It installs everything the previous Apple aggregate installed, plus Playwright and Abstract3D.
- `abstractcore[gpu]` is light plus vLLM, HuggingFace/GGUF, local embeddings, local voice, image,
  video and music engines, and Playwright. It installs everything the previous GPU aggregate
  installed, plus Playwright and Abstract3D.
- Install hints in errors, the console and the CLI name only these three settings; the provider
  registry's `installation_extras` is `None` for every provider that talks to a server (vLLM
  included), `apple` for MLX, and the host's setting for HuggingFace. The Engines screen installs the HuggingFace
  engine through the host's setting (Apple silicon: `apple`; Linux: `gpu`; Intel Macs and
  Windows: the transformers stack directly).
- The server image (`ghcr.io/lpalbou/abstractcore-server`) installs the light setting.
- Migration: every previous extra name still installs, with at least the packages it installed
  before, as a deprecated alias kept for compatibility. Replace it with light (no extra), `apple`
  or `gpu`; the mapping is in [Installation](docs/installation.md#deprecated-aliases).

### Added

- `abstractcore models recommendations [--host] [--json | --markdown] [--output PATH]`: the
  recommended model for every capability (text, image input, speech output, speech input, image,
  video, music) on every machine class (Apple silicon by unified memory, Linux or Windows with an
  NVIDIA GPU, processor-only Linux or Windows, Intel Macs), or for this machine with `--host`.
  Each cell is `recommended`, `covered` (image input is read by the text model) or `unavailable`
  with the reason and what to use instead, and carries the engine, device, download size, memory
  need, fit verdict and, where needed, the GPU memory `sysctl`. The JSON is
  `model_recommendations_v1`; Python: `abstractcore.config.recommendations.recommended_models()`
  and `recommendation_matrix()`. See [Recommended Models](docs/recommended-models.md), whose
  tables are generated from the same data (`scripts/update_recommended_models_doc.py --check`).
- Recommendations for speech input (Whisper base on AbstractVoice's faster-whisper engine) and
  music (ACE-Step 1.5 XL turbo on AbstractMusic's `acestep` backend, memory-gated like video).
  They are listed everywhere recommendations are shown and are not written by the fresh-install
  defaults, `apply-recommended` or `models download --recommended`: set them with
  `abstractcore config set-default`. Both models are in the download catalog with their verified
  sizes.

### Changed

- Apple silicon fit estimates follow the operator's measurement on a 24 GB Mac mini (GPU memory
  limit 17.8 GB = 16.6 GiB; Qwen3.8 27B 4-bit, 16.2 GB of weights, runs out of the box with a small
  context, and with about 30k tokens at `iogpu.wired_limit_mb=20480`). A text model whose weights
  fit under the GPU memory limit itself but not 8k tokens of context is `tight` with
  `small_context: true` ("Tight: it runs with a small context by default; close other apps
  first"), with no estimated token count; the 8 GB Mac's Qwen3.5 9B and the 24 GB Mac's Qwen3.8 27B
  read so. The only GPU memory limit ever suggested is the highest safe one, RAM minus
  max(4 GiB, 12.5% of RAM) (was the smallest whole GiB that fits, under RAM minus 8 GiB): 20480 MB
  on 24 GB, 114688 MB on 128 GB (the Flash-Next command was 117760); a `tight` Apple silicon fit
  carries it as `raised_limit`, and the one measured context is stated with it. MLX's reserve
  beside the weights and cache is a flat 2 GiB (was max(2 GiB, 5%)). The sentences name the GPU
  memory limit itself, never only the remainder as "what this computer can give a model", and no
  longer say "a smaller model from the catalog is the safe choice". `models recommendations`
  entries gain `context: {small, measured}`, and their `gpu_limit_command` also carries the
  command for a tight text fit.
- The Apple silicon text tiers are unchanged from 2.18.0 (operator ruling): below 24 GiB Qwen3.5
  9B (an 8 GB Mac keeps it, read as tight with a small context), 24 to below 128 GiB Qwen3.8 27B,
  128 GiB and above Qwen3.8 Flash-Next. A text tier whose model has no MTP build would carry no
  MTP `speculation` policy.
- The recommended image route (FLUX.2 klein 4B, about 8.5 GiB) is memory-gated like video and
  music: an 8 GB Mac gets no image route, with the reason.
- Wan2.2 video memory needs are AbstractVision/mlx-gen's peaks measured at each model's default
  canvas in AbstractVision 0.3.31 (832x480; tiled VAE decode): TI2V-5B about 16.6 GiB (832x480,
  121 frames; image-to-video, the larger of its two tasks -- text-to-video peaks at 16.3 GiB, same
  MLX allocator measurement; the one checkpoint serves both, so the route uses 16.6), so the recommended video route is written on Macs with 32 GiB of unified memory or
  more, and a 24 GiB Mac is told the GPU memory limit that makes it fit; T2V-A14B and I2V-A14B
  about 38.3 and 38.4 GiB (832x480, 81 frames). Every sentence labels the figure as that engine's
  (it keeps the text encoder and VAE in memory), not the model's own requirement: catalog
  `resident.measured_with`. Other measured sizes stay in the catalog: `resident.larger_canvases`
  (new; TI2V-5B at 1280x704: 25.4 GiB; T2V-A14B at 1280x720: 53.5 GiB; I2V-A14B at 1280x720: 71.7 GiB, measured with AbstractVision 0.3.30's untiled decode) and `resident.smaller_canvases`
  (T2V-A14B at 640x352: 35.1 GiB). Catalog artifacts carry `larger_canvas: {canvas, need_bytes, verdict}` (with
  a fit note) when a measured larger size also fits the machine, and `smaller_canvas` when only a
  measured smaller size does.
- The AbstractVision floor is `abstractvision>=0.3.31` (light, `apple`, `gpu`):
  the memory figures above hold for its 832x480 defaults and tiled decode, and an older
  AbstractVision would generate TI2V-5B at 1280x704 by default (about 60 GiB).
- `capability_defaults.RECOMMENDED_MODELS` is the one table of recommended models;
  `RECOMMENDED_CAPABILITY_DEFAULT_ROUTES` and `RECOMMENDED_MODEL_DOWNLOADS` are its starter-set
  views and keep their values.
- The reason a memory-gated recommendation is unavailable says whether the memory need is
  measured or estimated.

- Terminal console (`abstractcore-console` 0.4.1): Left/Right switch to the previous and next
  screen in browse mode, wrapping at both ends, like `Ctrl+P` / `Ctrl+N`; a focused text field,
  screen bar or dialog keeps the arrows. See `console-tui/CHANGELOG.md`.

### Fixed

- A saved image or video route whose catalog model does not fit this computer's memory is flagged
  `route_unavailable` (grid, `abstractcore config defaults`, `apply-recommended`) with the reason
  the recommendation gives, from the same fit verdict: an 8 GB Mac's saved FLUX.2 klein 4B route
  no longer reads as fine and runs out of memory at first use. A `tight` fit, or one that needs
  the GPU memory `sysctl`, is not flagged, nor is a video route that runs at a measured smaller
  canvas (the route the reason tells a 64 GB Mac to set); the check never changes the saved routes.
- `abstractcore config apply-recommended --force` can now clear a saved image or video route whose
  model does not fit this Mac, where nothing recommended runs either.
- `input.image` says why it has no recommendation where the recommended text model does not read
  images or no text engine runs (`recommended_unavailable_routes`, the grid's
  `recommendation_unavailable`), instead of a bare "not configured".
- A measured memory need (the Wan2.2 video `resident` peaks) is the need itself: the fit no longer
  adds the estimate's overhead (max(0.5 GiB, 5%)) on top, which made TI2V-5B read "needs about
  17.4 GiB ... (measured ...)" for its measured 16.6 GiB (`estimate_fit(need_measured=True)`).
  T2V-A14B and I2V-A14B (about 38.3 and 38.4 GiB) now fit a 48 GiB Mac once its GPU memory limit
  is raised (`needs_gpu_limit`, with the command) instead of reading `too_large`.
- The light install no longer imports `unstructured` to learn whether Office documents are
  supported (`importlib.util.find_spec`): building a media handler, for a text file say, sent
  unstructured's telemetry request to packages.unstructured.io and ran `nvidia-smi`. Processing an
  Office document imports it with its telemetry opted out (`SCARF_NO_ANALYTICS` and
  `DO_NOT_TRACK` default to `true`; an explicit value is kept).
- Install hints name the three settings: the HuggingFace provider on an Intel Mac or Windows
  installs the transformers stack directly (as the Engines screen does), never `abstractcore[gpu]`
  (vLLM); missing MLX points to `abstractcore[apple]`; missing llama.cpp / Transformers to this
  machine's setting; a missing OpenAI or Anthropic SDK (shipped with every install) to
  `pip install -U abstractcore`.

## [2.18.0] - 2026-09-28

Capability routes say when their engine is not installed, Apple silicon fits account for the GPU
memory limit macOS can raise, the saved OpenAI key reaches AbstractVoice (never for a request the
server has not authenticated), and neither `abstractcore engines open` nor the terminal console
(`abstractcore-console` 0.4.0) tries to open a browser on a machine without a display.

### Added

- `engine_missing: {engine, name, reason, install[, engine_row]}` on capability routes whose
  in-process engine is not installed in this Python environment: MLX (mlx-lm), MLX-Gen
  (abstractvision + mlx-gen), llama.cpp (GGUF models on the `huggingface` provider), Transformers
  (other `huggingface` models) and every local voice engine (Supertonic, faster-whisper, ...), whose
  answer is AbstractVoice's own `abstractvoice.engine_runtime` probe (an AbstractVoice older than
  0.13.0 is itself the missing engine of those routes, with its upgrade command, and the rest of
  the grid is unaffected). `install` targets this Python interpreter, like the Engines screen's
  rows (`uv pip install --python <interpreter> ...` in a pip-less uv environment, else
  `<interpreter> -m pip install ...`). It appears on
  `config defaults` rows, `apply-recommended` entries and the recommended download plan, and the
  CLI prints it. It is distinct from `route_unavailable` (this host cannot run the engine at all)
  and from weights that are not downloaded. See [Centralized config](docs/centralized-config.md).
- Fit verdict `needs_gpu_limit` (Apple silicon): the model does not fit the current GPU memory
  limit but fits under one macOS can grant; `fit.gpu_limit` carries the exact
  `sudo sysctl iogpu.wired_limit_mb=<MB>` command, the value and the verdict after it. A raised
  `iogpu.wired_limit_mb` is the ceiling in the light host reading too. The 128 GiB tier's
  recommended text model reports this verdict with its command instead of `too_large`, and the
  `--fits` filter keeps such models. See [Local models](docs/models.md).
- The OpenAI API key saved in AbstractCore's config reaches the voice plugin as AbstractVoice's host
  setting `voice_openai_api_key`: from the config file an instance was created for (the gateway's
  core config), else the global config. An explicit `create_llm(..., voice_openai_api_key=...)`
  wins; with no key saved nothing is set. In the server's audio routes the key is read on every
  request and handed over only to server-authenticated requests whose voice engine is `openai` or
  `openai-compatible`, on a capability host built for that request (never cached): a rotated key
  is used on the next call, a removed one is no longer sent. See [Server](docs/server.md).
- Wan2.2 T2V-A14B and I2V-A14B 8-bit carry their measured run-time memory (`resident`): about
  72 GiB each at AbstractVision's default canvas (1280x720, 81 frames), so their fit reads
  `too_large` on 64 GiB Macs, `needs_gpu_limit` on 96 GiB Macs and `fits` from 128 GiB. The
  recommended video route is unchanged (Wan2.2 TI2V-5B from about 96 GiB).
- The Supertonic voice artifact (`supertonic-3`) carries its download size (401,276,744 bytes).
- CI job `local-models`: the whole suite with CPU torch, Transformers and llama.cpp installed; the
  release workflow requires it.

### Changed

- Server audio routes without a `provider/model` (the AbstractVoice path: speech, speech stream,
  transcriptions, voice clone, and their `/{provider}/v1/...` forms) apply the same rule as
  `model=openai/...`: when the engine that would run is remote in AbstractVoice's own words
  (`abstractvoice.engine_runtime`: OpenAI or an OpenAI-compatible server, under every spelling it
  accepts, such as `remote`, `compatible` or `proxy`), or is an engine AbstractVoice does not know,
  and the server holds an OpenAI key (saved, or `OPENAI_API_KEY`, which AbstractVoice would fall
  back to), a request that is not server-authenticated gets `401` (also with
  `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1`); an explicit `X-AbstractCore-Provider-API-Key`
  is then the only key used. Local engines are unaffected. The audio discovery routes
  (`/v1/audio/voices`, `.../providers`, `.../models`) follow the same rule: the saved key counts as
  server-held, `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1` no longer exempts them, and they pass
  the saved key to AbstractVoice only for authenticated requests.
- The vision routes guarded by server-held OpenAI credentials (`/v1/vision/providers/`,
  `/v1/vision/models` and the other vision discovery routes, and image/video generation, edits and
  upscale through OpenAI or an OpenAI-compatible upstream) apply the same rule, through the one
  guard the audio discovery routes use (`abstractcore.server.credentials`): an unauthenticated
  request gets `401` when the server holds an OpenAI key (saved or `OPENAI_API_KEY`), also with
  `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1`; an explicit `X-AbstractCore-Provider-API-Key` is
  spent instead.
- `/v1/audio/music` and `/{provider}/v1/audio/music`: while the server holds a key AbstractMusic
  reads (`ACEMUSIC_API_KEY`, `ELEVENLABS_API_KEY`, in the environment or as the matching
  `music_*_api_key` route option), a request that is not server-authenticated gets `401` whatever
  backend it names, also with `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1`; an explicit
  `X-AbstractCore-Provider-API-Key` is handed to the remote music backends in place of the
  server's keys. Local music on a server holding none of these keys works unauthenticated. This is
  an interim rule until AbstractMusic can say which of its backends are remote.
- The capability discovery routes (`/v1/capabilities`, `/v1/capabilities/{capability}/providers`,
  `/v1/capabilities/{capability}/models`, `/v1/audio/music/providers`, `/v1/audio/music/models`,
  `/v1/audio/music/provider-details`) follow the same rules: they call into the plugins, which
  probe their remote providers with the keys they read, so a request that is not
  server-authenticated gets `401` while the server holds a key the capability could spend (OpenAI
  for voice, audio and vision; the music keys for music; both for `/v1/capabilities` and for any
  other capability). A caller's own key is handed to the plugins in place of the server's.
- Music requests: an unknown backend selector (body `provider` or route prefix, e.g.
  `/elevenlabs/v1/audio/music`; AbstractMusic's ElevenLabs selector is `elevenlabs-music`) is
  refused with `400` instead of running another backend; a selected backend that is not installed
  is refused (`501`) instead of falling back to another one; a caller's own key reaches only the
  backend the request selected.
- `abstractcore engines open` prints the link and launches nothing without a display (SSH session;
  Linux/BSD without `DISPLAY` or `WAYLAND_DISPLAY`), with the reason (`not_opened` in `--json`):
  the console crate's rule, now also `abstractcore.utils.display` in Python.
- The voice extras (`voice`, `audio`, `all`, `all-apple`, `all-gpu`, `all-non-mlx`, `full-dev`)
  require `abstractvoice>=0.13.0`, the first release with the public engine runtime probe.
- vLLM's engine row on a host without an NVIDIA GPU reads "vLLM needs Linux with an NVIDIA GPU
  (CUDA); use a remote vLLM server instead".
- `abstractcore-console` 0.4.0: `o` never launches a browser without a display (SSH
  sessions; Linux/BSD without `DISPLAY` or `WAYLAND_DISPLAY`) and prints the link instead; routes
  whose engine is not installed read `engine not installed` with the install command; models that
  need a raised GPU limit show the command; remote-only engines read `remote only`.

### Fixed

- Five local-model tests (Transformers cached lane, GGUF control plane) match the provider's
  current signatures and cache contracts.
- The Transformers snapshot-lane tests load their tokenizer at test time from the cached snapshot
  directory, and skip without network when it is not cached: loading it by repo id at collection
  made huggingface_hub 1.33 contact huggingface.co, and the test network guard failed the
  `local-models` job.
- Clearing a configured API key (`set_api_key(provider, "")`) restores the environment variable
  value it had shadowed (or unsets it), so the removed key stops being used in this process.

## [2.17.0] - 2026-09-27

Recommended defaults now fit the machine they are written on, video joins the model catalog and the
recommendations, and the terminal console reaches parity with the web console's Models and Engines
screens (`abstractcore-console` 0.3.0).

### Added

- Video in the model catalog: Wan2.2 TI2V-5B, T2V-A14B and I2V-A14B (MLX-Gen, Apple silicon), with a
  `video` tag. Where the run-time memory was measured at the default canvas (`resident_bytes`), the fit
  verdict uses it instead of the file size (TI2V-5B is a 16.9 GiB download that needs about 58 GiB while
  it generates); the A14B models have no such measurement yet, so their fit uses the file size.
  See [Local models](docs/models.md).
- A recommended `output.video` route: MLX-Gen Wan2.2 TI2V-5B (one model for text-to-video and
  image-to-video), written by the first-run seed, `abstractcore config apply-recommended` (also
  `--only video`), "download all" and the catalog starter only on Apple silicon where the catalog's
  fit says it fits (about 96 GiB of unified memory or more).
- `route_unavailable: {provider, model, reason}` on configured capability routes this host cannot run
  (an `mlx`, `mlx-gen` or `supertonic` route on a machine without that engine). `abstractcore config
  defaults` prints it on the row. `apply-recommended` keeps and flags such a route; `apply-recommended
  --force` replaces it with this host's recommendation, or removes it (new action `cleared`, counted in
  the report) where nothing recommended runs. Server and cloud routes are never flagged.
- `abstractcore-console` 0.3.0 (Rust crate): Hugging Face search (`h`), set the default text model
  (`u`), a live downloads view, parallel downloads, a model-type filter (`t`, video included), engine
  server start/stop (`s`), continuing a paused install (`a`, `y` copies its command), admin-gated
  host-changing verbs for embedding consoles, and route/apply screens that show `route_unavailable`,
  `recommendation_unavailable` and the `cleared` action. See [Terminal console](docs/console-tui.md).

### Changed

- Recommended capability defaults are host-aware for every route, not only text. A route is written
  only where its engine runs: off Apple silicon `output.image` (MLX-Gen) and `output.video` stay unset;
  Intel Macs get the Ollama build of the portable text model (LM Studio has no Intel build); hosts
  with neither LM Studio nor Ollama (FreeBSD, 32-bit ARM, RISC-V) get no local text route. Each unset
  route says why (`recommendation_unavailable` in the grid, action `unavailable` in the apply plan) and
  names the next step. Apple silicon defaults are unchanged. The per-host table is in
  [Centralized config](docs/centralized-config.md).
- `abstractcore engines status` checks the CPU architecture: the Ollama and LM Studio install plans
  report `available: false` with the reason on architectures and operating systems their vendors do
  not build for (see [Local engines](docs/engines.md)).

### Fixed

- Cloning a voice with a local engine (`POST /{omnivoice|qwen3-tts}/v1/voice/clone`) returned HTTP 500
  when the voice plugin answered with a plain voice id; it now returns the new voice.

### Migrating `abstractcore-console` from 0.2

0.3.0 is a breaking release for library hosts that embed the console screens (for example the
gateway console): `ScreensCtx::new` takes a `Signal<Access>`, `ConsoleTransport::start_download`
takes `expected_bytes`, a backend whose job route does not know download groups implements
`download_job`, and the growing public types are `#[non_exhaustive]`. The full list is under
"Migrating from 0.2" in `console-tui/CHANGELOG.md`. The `abstractcore-console` binary itself needs no
migration.

## [2.16.1] - 2026-09-26

Local MLX models now see the conversation exactly as their own chat template renders it, so agent
loops with tool calls keep working on Qwen3.x MLX builds with thinking on, and every MLX response says
which prompt renderer it used.

### Fixed

- MLX prompts are rendered by the model's own chat template (`tokenizer.apply_chat_template`) on every
  MLX lane (mlx-lm, native MTP/APC, vision add-on). Earlier assistant turns keep their tool calls, tool
  results are rendered as the template renders them (Qwen3.x: `<tool_response>` inside a user turn),
  `tools=` reaches the template's own tool block, and the generation prompt opens `<think>` when the
  template does. Agent loops on Qwen3.x MLX builds with thinking on used to stop at the third
  iteration with a one-sentence announcement ("Let me verify … before writing the digest.") and no
  tool call; they now keep calling tools and finish with an answer. A system message in the middle of
  a conversation is sent as a `<system_instruction>` user turn, as on strict OpenAI-compatible servers.
  Models whose tokenizer has no chat template keep the built-in renderer; the log names the renderer
  once per model. Prompt-cache fragments rendered by a chat template carry a new serializer version
  (`mlx-prompt-fragment/v2:chat-template:<sha>`), so KV artifacts compiled with the previous renderer
  are rebuilt rather than reused.
- An MLX conversation whose history holds a tool call with non-JSON-object `arguments` stays on the
  chat-template renderer: the arguments reach the template as `{"raw_arguments": "<text>"}` instead of
  making every later call of the run fall back to the built-in renderer. Every MLX response names its
  renderer in `metadata["prompt_renderer"]` (`chat_template`, `builtin` or `builtin_fallback`, with
  `metadata["prompt_renderer_reason"]` for a fallback). A streamed call carries both keys on its last
  chunk, including when the stream carries reasoning.

## [2.16.0] - 2026-09-26

Ejecting a model now frees it from the whole process for every in-process backend (MLX,
HuggingFace transformers and GGUF, embedding models), and the memory report gives one figure for
what the process holds on the accelerator.

### Fixed

- Tool calls a local model writes inside its thinking block (for example Qwen3-Coder style `<tool_call><function=…>` blocks before `</think>`) are recovered and executed when the reply has no visible answer; a call naming a tool that was not offered, or one cut off mid-parameter, is reported instead of silently dropped or run with missing arguments.
- A thinking model now streams its reasoning while it thinks. When the chat template opens the
  thinking block itself (Qwen3.x with thinking on), a stream used to show nothing until the model
  closed it: minutes for a long reasoning, with the first text arriving only with the answer. The
  reasoning now arrives as `metadata["reasoning_delta"]` from the first token (inline `<think>`
  blocks stream the same way), the answer follows as text, and the final record, including
  `metadata["reasoning"]`, equals the non-streamed one. This covers every lane that renders the chat
  template in-process: MLX, HuggingFace transformers and GGUF (llama.cpp). OpenAI-compatible
  servers render it themselves; there the reasoning streams only when the server sends it
  separately. A streamed answer no longer starts with the
  blank lines the model writes after `</think>`; whitespace inside the answer is kept.
- Non-streamed calls on MLX, HuggingFace transformers and GGUF now also know when the chat template
  opened the thinking block: a reply cut off while thinking is returned as reasoning marked
  truncated (` (...)`) with an empty answer, instead of the thinking as the answer, and a reply with
  a later thinking block no longer leaves `</think>` in the text.
- `POST /acore/models/unload` and `unload_after` now free the model from every holder in the server
  process, not only from the server's own runtime, once no other managed runtime serves it. The
  response includes a `process_eject` report and is `ok: false` when weights remain in memory.
  Before, a model shared with another instance, or a HuggingFace copy held elsewhere, stayed in
  memory while the unload reported success.
- An embedding model could never leave memory: every `EmbeddingManager` stayed referenced for the
  life of the process. It is now freed when dropped, `EmbeddingManager.unload()` frees it on
  request, and the next embedding after an unload loads the model again. `unload()` leaves embedders
  served by Ollama, LM Studio or another server untouched (`in_process: false`).
- An unload never ejects a model that something else in the process still uses. Before, an
  unload for another spelling of a model name (for example `MLX-Community/qwen3-4b-4bit`) or for
  its hub-cache path ejected a managed runtime's model, even a locked one. Such an unload is now
  refused with `409` (`model_locked` or `model_in_use`). Every owner of models in the process (the
  server's managed runtimes, runtime clients) registers what it uses, and an eject checks all of
  them with the same name matching the eject itself uses.
- Unloading an embedding model while an embedding is running no longer breaks that call. The
  unload waits for it to finish; if it is still running after `drain_timeout_s`, nothing is freed
  and the report says the call is in flight.
- `device.process_held_bytes` on NVIDIA GPUs now counts what torch has reserved on the GPU
  (`device.torch_cuda_reserved_bytes`, basis `cuda_device_counter`), plus the llama.cpp figure when
  a GGUF model is loaded. Before, it read 0 while torch held the model.
- `MLXProvider.load_model()` accepted `ttl_s` and `keep_alive` and ignored them without saying so.
  MLX has no idle or time-based unload; the response now lists them under `unsupported_options`
  with a warning.
- A streamed MLX call now reports what a non-streamed one does. The stream ends with one chunk
  carrying `finish_reason`, `usage` and, when the call has a `prompt_cache_key`,
  `metadata["prompt_cache"]`, identical to the non-streamed response for the same prompt and key.
  Before, MLX streams carried no usage or finish reason at all (except on the native runtime), and
  the prompt-cache record was only attached to non-streamed calls, so hosts that need it, such as
  AbstractRuntime, did not stream on MLX.
- When a streamed model opens a tool call and never closes it, or writes one no parser accepts,
  the text is no longer printed as the answer (it was, together with a second copy of the text
  before it). It is reported on the final chunk as `metadata["unparsed_tool_call"]`
  (`format`, `text`, `reason`) with a warning.
- A tool call written as a ```` ```json ```` block (`{"name": ..., "arguments": ...}`,
  `{"tool_calls": [...]}`, a list of calls, or the OpenAI `function` shape) is now recognised while
  streaming when it names a tool the request offered: it is kept out of the text and returned in
  `tool_calls`. Any other ```` ```json ```` block stays text, including one that names a tool the
  request did not offer, and every one when the request has no tools.
- Streaming a GPT-OSS model whose backend returns the raw Harmony transcript no longer holds the
  whole answer back until the end. The `final` channel streams as text, `analysis` as reasoning
  (`metadata["reasoning_delta"]`, joined into `metadata["reasoning"]` at the end), `commentary`
  without a recipient as text, and a `to=` message as a tool call. The `<|channel|>` and other
  framing tokens never appear in the text.
- A GPT-OSS reply cut off before its `final` message (typically by `max_output_tokens`) no longer
  returns the model's unfinished thinking as the answer. The reply is empty, the thinking is in
  `metadata["reasoning"]` marked truncated (` (...)`), and `finish_reason` is `"length"` when the
  output limit was the cause; streamed and non-streamed calls now agree. On MLX, a Harmony tool
  call in a non-streamed reply is no longer lost when the reply starts with `analysis`.
- `<|return|>` and `<|call|>` never appear in a GPT-OSS answer, streamed or not; a non-streamed
  answer used to end with them when a backend emitted those tokens.
- Two scheduled requests running at the same time on one MLX native-runtime provider can no longer
  report each other's cached and fed token counts.
- The last chunk of a stream is the one carrying the provider's `finish_reason` and `usage`. Text
  held back because it might have started a tool call is now sent before it; before, it came after
  with `finish_reason: "stop"`, which hid a `"length"` stop.

### Added

- `GET /acore/models/loaded` lists models the server process holds outside its managed runtimes,
  including embedding models (`runtime_id` `process:<task>:<provider>:<model>`), and such rows can
  be unloaded. `task: "embedding"` is accepted by the listing and the unload.
- `abstractcore.providers.process_residency`: `resident_rows()` and `eject()` for the MLX,
  HuggingFace and embeddings backends in one place; `abstractcore.providers.hf_residency` and
  `abstractcore.embeddings.manager.eject_embedding_models()` for each backend.
- The memory snapshot reports `device.process_held_bytes`, the accelerator memory this process
  holds across MLX, torch and llama.cpp, with `device.process_held_basis` saying how it was obtained
  (the Metal device counter when torch is loaded, else a sum), plus
  `torch_mps_allocated_bytes`, `torch_mps_driver_bytes`, `llama_cpp_bytes`,
  `metal_process_allocated_bytes`, and a `resident` block listing every in-process model across
  backends. GGUF rows whose cache figure includes the f16 KV-cache estimate carry
  `kv_bytes_estimated: true`.
- `abstractcore.utils.identity`: `app_identity()`, `about_fields()`, `about_lines()`,
  `about_html()` and `gateway_version_rows()` give every AbstractFramework application the same
  About facts (version, framework, author, licence, source, documentation, issues, feedback) from a
  descriptor shipped with the package.

## [2.15.3] - 2026-09-25

Ejecting an MLX model now frees all the memory it held, and the memory snapshot shows what MLX
still keeps.

### Fixed

- Ejecting an MLX model now frees everything it held: the weights, its prompt and KV caches and the
  drafter, from every holder in the process, and MLX's allocator cache is cleared. The eject
  (`abstractcore.providers.mlx_residency.eject_model`) reports what it freed and any residual
  instead of claiming success. Who is affected: anyone who ejects models to reclaim memory —
  previously a gateway could hold tens of GB of Metal buffers with no model listed. On a 27B model
  the process footprint now drops from 22 GB to 0.65 GB after the eject; before, it stayed at 22 GB.
- A residency record for an MLX instance that released its hold while another instance in the
  process still keeps the weights now reads loaded, with `provider_state:
  "resident_via_other_holders"` and the `held_bytes` still in memory, instead of "not loaded".

### Added

- The memory snapshot (`get_memory_snapshot()`, `GET /acore/memory`) reports MLX active, cache,
  peak and held bytes (`device.mlx_*_bytes`), the MLX models alive in the process and their holders
  (`held`), and, on macOS, the process's physical footprint (`process.footprint_bytes`), which
  includes Metal memory that RSS leaves out.

## [2.15.2] - 2026-09-25

The default MLX model now names a repo that exists, so a first MLX download works, and
`llms-full.txt` covers every page the docs index links.

### Fixed

- The default MLX model is now `mlx-community/Qwen3-4B-4bit`, a repo that exists on Hugging Face.
  `create_llm("mlx")` without a model and `abstractcore-endpoint` without `--model` asked for
  `mlx-community/Qwen3-4B`, which does not exist, so the first download failed. Examples in the
  package READMEs use the same id.

### Documentation

- `llms-full.txt` now includes every page the docs index links, including Web and Document Tools,
  Prompt Caching, Hugging Face Model Compatibility, Fallbacks, Memory and Model Residency, Reasoning
  Control and the CLI app guides, which it left out before. The page list comes from `docs/README.md`,
  and a docs page the index does not link fails the check.

## [2.15.1] - 2026-09-24

A download that stops on its own now ends `failed` with a plain reason, and `cancelled` only after
a real cancel request, which records who made it. The fit warning states the two numbers its
verdict compared, and a copied Hugging Face cache with missing links reads absent.

### Fixed

- A model's "may not fit" warning now states the two numbers its verdict compared: the total need
  (weights plus working memory and cache) against the memory a model can use (the ceiling minus the
  part kept free for the system). A 24 GiB Mac read "needs about 16 GiB; can give about 18 GiB: may
  not fit"; it now reads "needs about 16.4 GiB in total (15.2 GiB of weights plus 1.2 GiB ...); this
  computer can give a model about 16.0 GiB (... 18.0 GiB, and 2.0 GiB of that is kept free ...)".
  The fit block adds `usable_bytes`, `reserve_bytes` and `overhead_bytes`.
- A download that stops on its own is never reported "cancelled". Host jobs record who asked for a
  cancel (`cancelled_by`: `console`, `api`, `cli`, `other_process`; `cancelled_by_user`) and say
  why a job ended in one plain sentence (`ended_reason`): a dropped connection, a Hub error, a full
  disk, the owning process restarting, a failed MTP companion. A job whose owner exited reads
  `failed` in every field (its `state` said `downloading`).
- The Hugging Face download child stops when the process that started it exits (it kept
  downloading after a gateway restart and held the file lock a retry then waited on).
- Download messages no longer promise a resume huggingface_hub does not do: files that finished are
  kept; the file that was in progress starts over. A failed download's instruction follows from what
  failed (it always talked about gated models and an environment variable).
- A Hugging Face cache copied without its symbolic links (rsync without `-a`) or without its blobs is
  no longer reported installed; the model reads "absent" with a plain reason, and a download repairs
  the missing links without fetching the data again.

## [2.15.0] - 2026-09-24

On a Mac the recommended local model now follows the computer's memory, downloads report real
progress and bring a model's MTP companion along, and loading a model stays offline without
switching the whole process offline. Fetched PDFs no longer leave the machine by default.

### Added

- **On a Mac the recommended text model follows the computer's memory.** One function,
  `model_catalog.recommended_text_model()`, decides it for every surface: the
  catalog's `recommended`/`starter` flags, the fresh-install defaults,
  `config apply-recommended`, `models download --recommended` and, through the
  runtime facade, the Gateway's guide. On Apple silicon it is an MLX build by
  unified memory: below 24 GiB `mlx-community/Qwen3.5-9B-MLX-4bit`, 24 GiB to
  below 128 GiB `mlx-community/Qwen3.8-27B-4bit`, 128 GiB and above
  `mlx-community/Qwen3.8-Flash-Next-4bit` (new catalog row
  `qwen3.8-flash-next`). MLX now leads the Apple-silicon provider order; LM
  Studio and Ollama builds stay listed and downloadable. Other hosts keep LM
  Studio `qwen/qwen3.5-9b@4bit`. Each tier also lists its MTP build
  (`mlx-works/Qwen3.5-9B-oQ4e-mtp`, `Jundot/Qwen3.8-27B-oQ4e-mtp`,
  `Jundot/Qwen3.8-Flash-Next-oQ4e-mtp`, with the `speculation` options);
  `MTP_RECOMMENDED` (off) switches the recommendation to them. A tier the fit
  estimate says will not fit is still the tier, with `fits: false` and a
  one-sentence `warning`; `recommended_plan()` carries both on the text row.
  New `capability_defaults.recommended_capability_default_routes()` /
  `recommended_model_downloads()` are the host-aware views of the portable
  tables. See [docs/models.md](docs/models.md#the-recommended-text-model).
- **8-bit builds in the catalog, every id verified upstream.** 95 artifacts
  added: 39 MLX `-8bit` repos (plus the 5 tier builds), 24 GGUF `Q8_0` files
  in the repos the catalog already used for `Q4_K_M`, and 27 Ollama `-q8_0`
  tags whose registry config matches the tag the catalog already lists. Each
  carries `upstream: {method, checked, revision?}` and the size read upstream;
  the seed validator (and schema) reject an `upstream` artifact without that
  size. LM Studio `@8bit` ids are not added: they cannot be verified upstream
  without running `lms`.
- **`quant_class` and `quant_class_source` on every catalog artifact**:
  `2bit`, `3bit`, `4bit`, `5bit`, `6bit`, `8bit`, `16bit`, `full` or
  `unknown`, `stated` when the reference names its quant, `assumed` for a bare
  Ollama tag or LM Studio id (the engine's default build, as the fit estimate
  assumes), `null` with `unknown`. Artifacts also carry `options`, `note`,
  `companions` (an MLX build's MTP drafter, read from the MLX drafter
  registry, `speculation.mlx_companion_repos`, never hand-typed) and
  `companion_bytes` (the drafter's verified size, recorded in the seed's new
  `companion_sizes`); a catalog-sized `download_bytes` includes the
  companion, and so does the fit estimate. `quant` and `bits` are unchanged. See
  [docs/models.md](docs/models.md#quant_class).
- **Fit estimates for the hybrid Qwen3.5/3.8 tier rows use their real KV
  geometry.** The rows carry `kv_geometry` read from the upstream
  `config.json` (full-attention layers only: 8 of 32, 16 of 64, 12 of 48),
  used before and after install. Qwen3.8 Flash-Next 4-bit went from an
  estimated ~199 GiB (a KV cache guessed from 180B parameters) to ~109 GiB
  (103.9 GiB of upstream weights + 0.2 GiB KV + 5.2 GiB overhead). A `tight`
  pick now says it fits tightly.
- **Download jobs report real progress from the first second, for every
  source.** A `host_job_v1` download now carries `state` (queued, resolving,
  downloading, verifying, installing, done, failed, cancelled, stalled),
  `bytes_done`/`bytes_total`, `size_unknown` + `size_note`, `percent`,
  `bytes_per_second` (last 5 s; falls to 0 when bytes stop), `eta_s`,
  `updated_at` (at least every 0.5 s), `files` and `current_file`, a
  one-sentence `message` ("Downloading model.safetensors (2 of 5) · 1.2 GB of
  4.8 GB · 38 MB/s · 1 min left"), the tool's own line in `detail`, and
  `transitions`. A download with no bytes for 15 s turns `stalled`, says so,
  is logged, and recovers by itself (`ABSTRACTCORE_DOWNLOAD_STALL_S`). Every
  update is appended to `<jobs dir>/<job_id>.events.jsonl`, never capped.
  Hugging Face / MLX / mlx-gen: file list and sizes before the first byte,
  per-file bytes from the cache. Ollama: layers added up into one total (the
  bar used to restart at 0 % for each layer). LM Studio: the bytes, total and
  speed `lms get` prints (its bar reached the job only as raw text, so no
  bytes or percent were ever set), or the bytes landing in the models folder
  when it prints none. Supertonic:
  per-file bytes, sizes read first. See [docs/models.md](docs/models.md#download-progress).
- **Installed-model rows say what each artifact is and can do.**
  `models_installed_v1` rows gain `kind` (`model` | `adapter` | `encoder` |
  `embedding`, or `null`), `tasks` (for example `text_generation`,
  `image_to_text`, `text_embedding`, `speech_to_text`, `text_to_image`) and
  `tasks_source`. The values come from local evidence only: the cached model
  card's `pipeline_tag`, `config.json` architectures, `adapter_config.json`,
  sentence-transformers files, and `lms ls --json` `type`/`vision`. No card
  is fetched. A LoRA is now visibly an adapter, not a model to load. Ollama
  rows stay unknown (`null`/`[]`). See
  [docs/models.md](docs/models.md#installed-models).
- **`abstractcore models repair-refs [--dry-run] [--cache-dir DIR] [--json]`.**
  Writes the missing `refs/main` of cached Hugging Face repos left by earlier
  pinned downloads, so they load by repo id offline again. A repo is repaired
  only when it has no `refs/main` and exactly one complete snapshot (no
  `.incomplete` blob or unfinished download marker, no dangling file, every
  shard of a `*.index.json` present, a config or weight file). Repos with
  several complete snapshots are reported as `ambiguous` and left alone; an
  existing `refs/main` is never changed (one naming a missing snapshot is
  reported as `dangling_ref`); quarantined caches are not scanned. See
  [docs/models.md](docs/models.md#repairing-refsmain).

### Fixed

- **`fetch_url` no longer sends fetched PDFs to OpenAI because an API key is set.** On the default `auto` route the PDF router uploaded every
  small fetched PDF to the OpenAI-compatible endpoint whenever `OPENAI_API_KEY` was
  present, with no enable flag. Local extraction (`pypdf`, then `pymupdf` when
  installed) is now the only default; remote extraction is an explicit operator
  opt-in, the new config key `offline.allow_remote_pdf_extraction` (default `false`;
  `abstractcore --allow-remote-pdf-extraction` / `--disallow-remote-pdf-extraction`).
  It gates `preferred_backend="native_llm"` too. Results say which extractor ran:
  `pdf_text_backend`, `pdf_summary_backend`, `pdf_backend_attempts` (the remote route
  is listed as skipped with `remote_extraction_disabled`) and the new
  `pdf_remote_extraction_enabled`. See [docs/web-tools.md](docs/web-tools.md#documents).
- **Embedding caches are no longer emptied at interpreter exit.** Every
  `EmbeddingManager` pickled its whole in-memory cache over the on-disk file at exit,
  last writer wins: a process that loaded the cache while it was empty (a test run, a
  second app on the same model) and exited later replaced a populated cache with an
  empty one. Saves now
  merge with the file as it is on disk (under a lock where the OS has one), are
  written to a temp file and renamed into place, never write an empty cache, and are
  skipped when the process added nothing.
- **`EmbeddingManager` no longer writes `HF_HOME`, `TRANSFORMERS_CACHE` and
  `HF_DATASETS_CACHE` into the process environment.** Those writes leaked
  into every later import and child process (`HF_DATASETS_CACHE` with the wrong
  layout). The load location is now per call: the resolved snapshot directory, or
  `cache_folder=` when a download is allowed.
- **Model lookups read every Hugging Face cache, not only `~/.cache/huggingface/hub`.** The GGUF search, the similar-GGUF suggestions and
  `list_available_models` of the HuggingFace provider, the MLX provider's
  `list_available_models`, the embeddings ONNX probe and the model materializer's
  fallback now share `utils.model_cache.hf_hub_cache_dirs()` (the cache
  `huggingface_hub` uses, then `cache.huggingface_cache_dir`), so a relocated cache is
  no longer reported as missing.
- **`abstractcore --download-vision-model` honours `cache.local_models_cache_dir`.** It always wrote to `~/.abstractcore/models`. See [docs/models.md](docs/models.md#installed-models).
- **An MTP-preserving MLX checkpoint never loads through mlx-lm.** mlx-lm ≤ 0.31.3 `qwen3_5.Model.sanitize` treats any `mtp.` tensor as a raw Hugging
  Face checkpoint and adds +1.0 to every RMSNorm weight. So `mlx-works/Qwen3.5-9B-oQ4e-mtp`
  and `Jundot/Qwen3.8-27B-oQ4e-mtp` were shifted twice and generated garbage whenever the MTP
  lane was not entered: companion missing (always the case on a fresh install),
  `speculation=False`, or no drafter. The provider now reads the local index `weight_map`
  (`mlx_native_session.mtp_weight_keys`) and loads such checkpoints through mlx-vlm in every
  lane. A failed mlx-vlm load raises `ProviderAPIError` naming the model and the reason,
  never an mlx-lm fallback. Fixed upstream on mlx-lm `main` (ml-explore/mlx-lm#1623), not
  released. See [docs/speculative-decoding.md](docs/speculative-decoding.md#mtp-preserving-checkpoints-never-load-through-mlx-lm).
- **A model's MTP companion is downloaded, listed and deleted with it.**
  `abstractcore models download mlx <model>`, the Gateway's download jobs and `--recommended`
  fetch the registry's MLX drafter (`speculation.runtimes.mlx.drafter`) in the same job. It
  appears as child file rows (`role: "mtp_companion"`), its size is in `bytes_total` from the
  start, cancel covers it, and the job is `done` (and the model `installed`) only when both
  are whole. `models list` shows the companion under its model (`companions`). `models
  delete` offers to remove it (`--with-companion` / `--keep-companion`, `companion_offer`
  in JSON) and keeps it while another installed model uses it. Flash-Next (built-in head)
  has no companion. New `providers.speculation.mlx_companion_repos()` and
  `model_materializer.companion_artifacts()`.
- **A missing companion is said in words.** The response's `speculation.message` and the
  discovery capabilities' `message` read: "MTP acceleration off: companion … is not
  downloaded; download it with `abstractcore models download mlx …`". The Gateway's web
  and terminal consoles show that text instead of the bare `mtp_head_not_cached` slug.
- **`abstractcore models verify <repo>`**: a fresh-install inference check. It loads an
  installed model with the default configuration (never downloads), checks the answer to
  a fixed question and, for a model with a companion, checks `speculation.used`. The same
  check runs as the opt-in slow test `tests/providers/test_mlx_fresh_install_inference_slow.py`.
- Native MLX error texts name the checkpoint (`<model> (model_type qwen3_5)`) instead of
  "Native Qwen4" for every model.
- `abstractcore models download --help` lists every provider with a download verb, `mlx`
  included. The refusal text already told users to run `models download mlx …`.
- The re-read upstream size of `mlx-community/Qwen3.8-27B-4bit` is
  16,054,541,349 bytes (the seed had 16,081,490,933 from an older revision).
- **A pinned Hugging Face download now leaves `refs/main`.** The downloader
  pins the commit it listed (`snapshot_download(revision=<sha>)`), and
  huggingface_hub writes no `refs/main` for a commit-hash revision, so every
  loader that resolves a repo by id offline (transformers with
  `local_files_only`, `mlx_lm.load("<id>")`, vLLM, your own scripts) failed
  with "couldn't find them in the cached files". After every planned file is
  verified whole, the download writes `<repo>/refs/main` = that sha when the
  repo has no `refs/main` yet. An existing `refs/main` naming another commit
  is never overwritten; the completion message then says which commit loading
  by name resolves. Existing caches: run `abstractcore models repair-refs`.
- **Embedding models apply offline-first on each load.** `EmbeddingManager`
  called `SentenceTransformer(model_id)` with no `local_files_only`; it stayed
  offline only when the Hugging Face provider had already written
  `HF_HUB_OFFLINE=1` into the process, a write that is now gone. With
  offline-first on (or `force_local_files_only`), the model id resolves to its
  cached snapshot directory (`resolve_hf_load_snapshot`; a bare legacy name is
  also looked up as `sentence-transformers/<name>`) and loads with
  `local_files_only=True`, making no network call. An uncached model raises
  `ModelNotFoundError` with the same "download it first" message as the
  Hugging Face provider.
- **`--download-vision-model` and the config wizard's "download embeddings
  now" say why they cannot download.** These are explicit downloads, so
  `offline_first` does not apply and they carry no `local_files_only`. When
  the operator set `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` before start,
  they now stop with a message naming the variable instead of a bare
  `OfflineModeIsEnabled`. The wizard no longer says an uncached embedding
  model "will download on first use", which is false under offline-first.
- **Importing the Hugging Face provider no longer switches the whole process to
  Hugging Face offline mode.** With `offline_first` on (the default), importing
  `abstractcore.providers.huggingface_provider` wrote `TRANSFORMERS_OFFLINE`,
  `HF_DATASETS_OFFLINE` and `HF_HUB_OFFLINE` = 1 into `os.environ`. Every child
  process inherited them: engine installs, app launches, the tray and tools ran
  offline. The write is removed. Offline-first is now applied on each load
  call: every transformers call (`AutoConfig`, `AutoTokenizer`,
  `AutoModelForCausalLM` / `AutoModel`, `AutoProcessor`,
  `AutoModelForImageTextToText`) gets the cached snapshot directory plus
  `local_files_only=True`. The vision loader also no longer writes
  `TRANSFORMERS_VERBOSITY` / `DISABLE_TQDM` into the environment.
- **A fully cached Hugging Face model loads offline.** Loads could fail with "We
  couldn't connect to 'https://huggingface.co' ... couldn't find them in the
  cached files" even though every file was on disk, when the repo had no
  `refs/main`. The provider now finds the snapshot itself
  (`utils.model_cache.resolve_hf_load_snapshot`: `refs/main`, else the newest
  snapshot that has a config) and passes transformers the directory, so no
  load makes a network call. A PEFT adapter (LoRA) whose base model is cached
  loads the same way: the base comes from its snapshot and the adapter is
  attached from its own directory. Before the base loads, the provider checks
  that the installed `peft` meets transformers' own `MIN_PEFT_VERSION` (0.19.1
  for transformers 5.17). If `peft` is missing, too old or cannot be imported,
  the load raises a plain `ProviderError` naming both installed versions and the
  `pip install -U "peft>=…"` fix. It no longer surfaces as an `ImportError`
  wrapped in `RuntimeError`.
- **An uncached or incomplete Hugging Face model fails at once with a plain
  message.** With offline-first on, the load raises `ModelNotFoundError`
  instead of a network timeout. The message names the model and the fix
  (`abstractcore models download huggingface <repo>`). It also covers a
  snapshot with a config but no weights, a snapshot with only a README (for
  example a diffusion LoRA loaded as text), and an adapter whose base model is
  not cached.
- **An explicitly named MLX drafter that is not cached is no longer downloaded
  silently.** With offline-first on, `resolve_native_drafter_path` refuses it
  with the same plain message (`abstractcore models download mlx <repo>`).
  With offline-first off, it downloads the drafter and logs a warning.
- **The bitsandbytes fused-kernel check no longer lifts an offline flag.**
  AbstractCore no longer sets that flag. The check runs once per process, and
  any failure is reported without a second network attempt.
- **Loading an MLX model no longer switches the whole process to Hugging Face
  offline mode.** With `offline_first` on (the default), each MLX load used to
  write `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `HF_DATASETS_OFFLINE` = 1
  into `os.environ` for the rest of the process, and every child process
  inherited it (in the gateway, download jobs started after the first MLX load
  failed with `OfflineModeIsEnabled`). The write is removed. "No on-demand
  download while loading" still holds: the load resolves to a local cache
  directory and raises `ModelNotFoundError` on a miss.
- **An explicit Hugging Face download always reaches the Hub.** Download jobs
  build the child's `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and
  `HF_DATASETS_OFFLINE` from the values the operator set before the process
  started (new `config.manager.explicit_download_hf_env()`). Values written
  later in-process are not passed on, for example by the Hugging Face
  provider's import. Detached job processes are started with the same values.
  The job log says which ones were withheld. An offline
  flag the operator set before start makes the download fail at once, with a
  message naming the variable. See
  [docs/models.md](docs/models.md#downloading).
- **Cancelling a download stops it within a second and leaves nothing that
  reads as installed.** A Hugging Face download from a job runs in a child
  process that is stopped at once (it used to run on in a thread until the
  hub library's next progress callback); its temporary files
  are removed, and a marker keeps a download cancelled between two files from
  reading as installed. A quiet Ollama pull is stopped by closing the
  connection instead of waiting for the next line. `lms get` is stopped the way
  its own Ctrl-C does, answering No to "continue in the background?", so LM
  Studio stops downloading too. Supertonic removes the partial file.
- **Engine detection finds Ollama and LM Studio installed for one user.** A
  Mac app placed in `~/Applications` (a user-level install, no administrator
  rights; what AbstractGateway's Install does on a standard account) is now
  reported as installed, like one in `/Applications`. Ollama's CLI is found
  inside the app bundle when `/usr/local/bin/ollama` was never linked.

### Tests

- **Tests never touch your home or the network.**
  `tests/conftest.py` moves `HOME`, `HF_HOME`
  and `HF_HUB_CACHE` to tmp at import and per test, clears the exported
  `ABSTRACT*`/`HF_*` path settings and `XDG_*`, and fails loudly if
  `huggingface_hub` froze its cache path on the real home. A socket guard
  refuses non-loopback destinations and the live local services on loopback
  (8080, 1234, 11434, 18850); every refused attempt fails its test and is listed
  with its host and port. `@pytest.mark.network("reason")` (skipped unless
  `pytest --allow-network`) and `@pytest.mark.real_home("reason")` are the
  opt-outs; a bare marker is a collection error. Tests that need a public host
  name use the new `fake_public_dns` fixture, and live-provider tests carry
  `network` markers. See
  [CONTRIBUTING.md](CONTRIBUTING.md#tests-never-touch-your-home-or-the-network).

## [2.14.0] - 2026-09-23

Browse, download and delete local models and install local engines from one place: the
command line, a browser console served by `abstractcore serve`, or the terminal console.

### Added

- **Ready on first run.** A bare `abstractcore serve` now starts on `127.0.0.1:8000` and prints
  a one-time console link, `http://127.0.0.1:8000/console#claim=<code>` (valid 10 minutes).
  On a loopback address with no `ABSTRACTCORE_AUTH_TOKEN`, the server creates its bearer token
  once and keeps it in `<config dir>/server-token` (readable by you only); opening the link
  signs the browser tab in. `abstractcore serve --print-token` prints the token for API
  clients and `abstractcore serve --claim-url` prints a fresh link. The link is redeemed
  through `POST /acore/session/claim`, which answers only direct connections from the same
  machine. See [First run](docs/server.md#first-run-on-your-machine).
- **Web console at `/console`.** `abstractcore serve` now serves a browser console with four
  tabs: Overview (host profile, engines summary, server health), Models (catalog search and
  filters including "Fits this machine", weights status, fit badges with evidence, Download,
  Delete with confirmation, job progress and Cancel), Engines (status, Install with a
  confirmation that shows the exact command and the host it runs on, Open download page) and
  Providers (read-only). Every action shows its CLI equivalent. The console keeps the
  server token in the tab's session storage only, and asks for it when it has none. Themes
  come from the AbstractFramework UI kit and follow the system light/dark preference. See
  [Web Console](docs/console.md).
- **Embeddable Models and Engines screens.** `abstractcore.console.web.fragment("models" |
  "engines")` and `GET /console/fragment/{kind}` return `{html, js, css}` that a host console
  mounts with `window.AbstractCoreConsole.mount(kind, rootEl, {apiBase, request, isAdmin,
  onJob, hostName, cliPrefix})`, injecting its own request function for auth and CSRF.
- **Terminal console Models and Engines screens.** The `abstractcore-console` terminal app
  (0.2.0) gains screen 9 "Models" and screen 0 "Engines" with the same labels and keys as the
  web console (`w` download, `d` delete, `i` install, `o` open download page, `/` filter,
  `f` fits only, `c` cancel), and ships as a library so other consoles can mount the same
  screens. See [Terminal console](docs/console-tui.md).
- **Local model browser.** `abstractcore models catalog` and `models search` list downloadable
  models (a curated catalog of 76 models across 46 families: chat, coding, vision, embedding)
  with, for each engine artifact, whether it is installed, its download size, and a fit verdict
  for this machine (`fits`, `tight`, `too_large`, `partial_offload`, `unknown`) with the
  memory it needs, the largest context it allows, and a disk check. One artifact per model is
  pre-selected for your hardware. `--hub` adds exact sizes and search results from Hugging Face
  (cached 24 hours). See [Local Models](docs/models.md).
- **Installed models with sizes, and delete.** `abstractcore models list` shows every model
  installed in Ollama, LM Studio and the Hugging Face cache (split into MLX and transformers /
  GGUF) with sizes, quantization and whether it is loaded. `abstractcore models delete` removes
  one with the engine's own mechanism, refusing loaded, remote or shared-cache models unless
  `--force`.
- **Engine detection and installs.** `abstractcore engines status|install|open` detects Ollama,
  LM Studio, MLX, llama.cpp, vLLM and transformers, shows the exact vendor install command for
  your OS, and runs it after confirmation. See [Local Engines](docs/engines.md).
- **`abstractcore host profile`**: accelerator, memory ceiling, free memory and free disk per
  model store.
- **Background jobs.** Downloads, deletes and engine installs run as jobs with progress and
  cancel: `abstractcore models jobs`, `abstractcore models cancel`, and
  `models download --detach`. With `--json`, `models download <provider> <artifact>` and
  `engines install` stream one job object per line.
- **Server routes**: `GET /acore/host/profile`, `GET /acore/models/catalog`,
  `GET /acore/models/installed`, `POST /acore/models/download`, `POST /acore/models/delete`,
  `GET /acore/engines`, `POST /acore/engines/{id}/install`, `GET /acore/jobs`,
  `GET /acore/jobs/{id}`, `POST /acore/jobs/{id}/cancel`. Host-changing routes need a server
  principal; engine installs are enabled by default only on a loopback-bound server
  (`ABSTRACTCORE_ALLOW_ENGINE_INSTALL` overrides).
- **GGUF quant selection**: a Hugging Face artifact `org/Repo-GGUF:Q4_K_M` downloads only that
  quant's files, and a download that cannot fit on disk is refused before it starts.

### Changed

- **`abstractcore serve` binds `127.0.0.1` by default** (it was `0.0.0.0`). Pass
  `--host 0.0.0.0` (or set `HOST`) to listen on every interface; a non-loopback server still
  requires `ABSTRACTCORE_AUTH_TOKEN`, and its start banner now says so. The Docker image sets
  `HOST=0.0.0.0` and is unaffected.
- `abstractcore models download <provider> <artifact> --json` prints one `host_job_v1` object
  per line while the download runs; the last line keeps the previous `ok` and `results` keys.
- `psutil` may now be 6.x or 7.x (`psutil>=5.9,<8`), so the extras that use it install from
  wheels on Linux ARM64 (Graviton, Raspberry Pi, Docker on Apple Silicon) without a compiler.

## [2.13.42] - 2026-09-23

### Fixed

- **GPU and non-MLX install profiles resolve again on Python 3.11 and 3.12.** `all-gpu` and
  `all-non-mlx` still capped NumPy below 2 on Python < 3.13, while `abstractvision[all-gpu]`
  requires NumPy 2. So `abstractcore[all-gpu]`, and every GPU profile built on it
  (`abstractruntime[gpu]`, `abstractagent[gpu]`, `abstractgateway[gpu]`,
  `abstractframework[gpu]`), could only be installed on Python 3.13. Both extras now allow
  `numpy>=1.20.0,<3.0.0`, as `all`, `embeddings`, `full-dev` and `test` already did.
- Known limit: on Python 3.10, `all-gpu` and `all-apple` are still not installable. The TTS
  engine that `abstractvoice[all-gpu]` / `abstractvoice[all-apple]` bring in (f5-tts) needs
  NumPy 1.x on Python 3.10, and the vision and MLX stacks need NumPy 2. Use Python 3.11 or
  newer for these profiles.

## [2.13.41] - 2026-09-23

2.13.39 and 2.13.40 were not published to PyPI separately; their changes (listed below) ship
with 2.13.41.

### Added

- **Native MLX runtime.** In-process Qwen3.8-27B and Qwen3.8-Flash-Next support on the `mlx`
  provider with embedded multi-token prediction (MTP), per-request draft depth, bounded native
  prefix caching (RAM and optional SSD), image input with MTP on or off, and speculation
  telemetry. Opt-in request scheduling (`mlx_batching=True`) adds continuous batching, bounded
  admission and shared model ownership; the AbstractCore server and single-model endpoints admit
  scheduled requests concurrently. See [native MLX runtime](docs/native-mlx-runtime.md),
  [speculative decoding](docs/speculative-decoding.md) and
  [M5 Max benchmarks](docs/native-mlx-benchmarks.md).
- **Core-owned MTP defaults and execution-capability discovery.** Fresh configurations use draft
  depth 2 on compatible native-MLX models with cached heads; existing settings are preserved.
  Applications keep per-request Off/depth overrides, and unsupported strict requests fail
  explicitly. Defaults never download weights.
- **Generation cancel.** Pass a `threading.Event` as `cancel_event=` to `generate()`: providers
  that declare `supports_generation_cancel()` stop the running decode (MLX per sampled token and
  during mlx-lm prefill; HuggingFace transformers and llama.cpp per step or prefill slice;
  OpenAI-compatible, LM Studio, vLLM, OpenRouter, Portkey and Ollama by severing the in-flight
  HTTP request). A stopped call raises the new typed `GenerationCancelledError`, which is never
  retried. See [generation cancel](docs/generation-cancel.md).
- **Safe eject and reload.** `unload_model()` cancels and drains the instance's in-flight calls
  first (bounded, 30 s by default); MLX and HuggingFace refuse to free memory under a running
  decode. MLX and HuggingFace gain `load_model()` and reload on demand after an eject. HTTP
  providers stay usable after `unload_model()`.
- **Live generation phase and prefill progress.** `generate(progress_callback=...)` (alias
  `on_progress=`) receives JSON-safe `{"kind": "llm", "phase": "prefill" | "generate" |
  "complete", ...}` events with prompt, cached and generated token counts, prefill position and
  throughput, TTFT and tokens per second, at most one event per 0.5 s
  (`ABSTRACTCORE_PROGRESS_MIN_INTERVAL_S`). Implemented on MLX and HuggingFace; providers report
  support through `supports_text_progress_events()` and HTTP providers emit nothing.
- **AbstractCore server:** a client disconnect cancels HTTP-backed providers as well as the MLX
  scheduler, and a cancelled request answers 499.
- **Host memory and residency visibility (2.13.40).** `get_memory_snapshot()`, host-wide
  `sweep_loaded_models()`, `list_loaded_models()` on every provider, per-model memory on
  residency records, prompt-cache size stats, `POST /acore/prompt_cache/key_meta`, and model
  locks (`POST /acore/models/lock` / `unlock`).
- **Reasoning effort on local providers (2.13.39).** `thinking="low|medium|high|xhigh"` is
  enforced where the model supports it, with a `reasoning_effort` compatibility net for
  OpenAI-compatible servers. A reasoning effort configured on the text route applies to calls that
  name none, and is settable through the server.
- **Web and document tools.** `fetch_url` returns one canonical structure-preserving markdown
  `content`, can render JavaScript pages, escalates bot-challenge 403s to a real browser, reads
  Reddit threads through their feeds, recovers headlines from site feeds when every client is
  refused, and reports honest terminal classes (`captcha_required`, `paywall`, `login_required`,
  `blocked_by_site`). `browser_probe` verifies rendered pages. An SSRF guard validates every hop.
  See [web and document tools](docs/web-tools.md).
- **`analyze_media` tool** gives text-only agents delegated sight through a vision model.
- **`analyze_code`** covers 34 languages, marks every place output is withheld, and ends with
  runnable recovery steps.
- **Persistent shell sessions** (`tools/shell_session.py`, `tools/shell_tools.py`), schema-aware
  tool-argument coercion, tool risk tiers and side-effect tags, and an authoritative builtin-tool
  inventory (`abstractcore.tools.inventory`).
- **Retry wall-clock budget** (`RetryConfig.max_total_wall_clock_s`,
  `create_llm(..., retry_wall_clock_budget_s=...)`) and an LLM read-idle timeout that aborts a
  stalled stream.
- **Provider endpoint profiles registered at runtime** (`register_runtime_provider_profile`) and
  `create_llm(..., prompt_cache_key=...)`.
- **Durable prompt-cache artifacts** are gated by engine, tokenizer, model-config and weights
  identity, and support q8 KV storage. MLX warm-cache reuse covers Gated-DeltaNet hybrids
  (Qwen3.5 / Qwen3.6 / Ornith 1.0).
- **Machine-level data-home registry** (`abstractcore.utils.data_registry`).
- **Model registry:** Anthropic generation-5 models, Poolside Laguna, Nemotron 3 Nano 4B and
  recent Hugging Face models.

### Changed

- **Dependencies.** MLX and Apple installation profiles require `mlx>=0.32.2`, `mlx-lm>=0.31.3`
  and `mlx-vlm>=0.7.1,<0.8.0`; `mlx-vlm` is part of every MLX profile, so `mlx-vision` is a
  compatibility alias. Media plugin floors: `abstractvoice>=0.11.2`, `abstractvision>=0.3.29`,
  `abstractmusic>=0.1.15`. The `embeddings`, `all` and `full-dev` extras accept NumPy 2 on every
  Python version, so they combine with the MLX profiles (`mlx-vlm` 0.7 requires NumPy 2).
- **Configuration is config-first.** A config-set API key supersedes the environment variable;
  vision, voice and music behavior on the standalone server is read from configuration. Writing
  one field of a capability route keeps the rest of the route.
- **Native MLX `num_draft_tokens`** counts proposals excluding the target seed, including
  separate 27B MTP heads.
- **Native MLX prefix-cache checkpoints** default to a 256-token interval with 4 resident
  snapshots; the `APC_CHECKPOINT_*` environment variables still override them.
- **`skim_url`** uses the same extraction and SSRF guard as `fetch_url`; `time_range` and
  `require_in` accept plain-English values.
- **Unload also frees session caches** on in-process providers, and `pinned` on managed
  residency records is an alias of `locked`.

### Fixed

- MLX `stream=True` no longer raises `TypeError` on the mlx-lm / mlx-vlm lanes.
- `response_model=` keeps attached media on MLX; streaming responses carry `media_delivered` and
  `media_dropped`; images with uncommon extensions are recognized by content.
- MLX responses report `finish_reason="length"` at the output cap; vision prompt usage includes
  expanded image tokens.
- Prepared prompt-cache prefixes accept `thinking=` and use the same reasoning control as
  generation; MLX prepared-prefix forks report a visible `#FALLBACK` when the context diverges.
- Structured output on strict-schema backends falls back to prompted generation; MLX and
  HuggingFace Outlines output is validated.
- Tool-call history with non-string argument values renders on LM Studio and HuggingFace GGUF.
- Anthropic and OpenAI native providers keep `role: "system"` messages; Anthropic cache usage is
  reported; streamed OpenAI-compatible usage is accounted.
- MCP tool names survive strict native endpoints; Ollama `num_ctx` is forwarded.
- `execute_command` timeouts kill the whole process tree and return captured output.
- `edit_file` preserves CRLF line endings and can write literal escape sequences.
- Configuration loading never silently regenerates defaults.
- GGUF residency reports weights across split shards; `device.host_in_use_bytes` measures
  accelerator-heap memory.

## [2.13.40] - 2026-08-27

### Added
- **Host memory snapshot.** `abstractcore.utils.memory.get_memory_snapshot()` reports system RAM,
  process RSS, and device allocation (`metal` / `cuda` / `mps`) in one best-effort call that never
  raises; unknown values stay `None`. Served over HTTP as `GET /acore/memory`. When verifying that
  an unload freed memory, read `device.allocated_bytes`: on Metal hosts, process RSS behaves as a
  high-water mark (freed device buffers return to the process allocator, not to the OS) and does
  not drop after an in-process unload. See the new
  [Memory and Model Residency](docs/memory-management.md) guide.
- **The device block separates process-local from host-wide accelerator memory.**
  `device.allocated_bytes` is what *this process's* accelerator allocator holds — truthful for an
  in-process MLX model, but blind to a model resident in another process (LM Studio, Ollama) and
  blind to a llama.cpp/GGUF model resident in this one, whose weights are mapped outside that
  allocator. So `allocated_bytes: 0` means "this allocator holds nothing", never "nothing is
  loaded on this host". Two Metal-only fields now carry the rest: `device.host_in_use_bytes`, the
  host-wide accelerator memory in use across all processes (IORegistry `"In use system memory"`),
  and `device.wired_limit_bytes`, the enforced ceiling (`sysctl iogpu.wired_limit_mb` when set,
  else Metal's `max_recommended_working_set_size` — the same ceiling `estimate_context_fit()`
  budgets against, through the shared `abstractcore.utils.memory.metal_wired_limit_bytes()`).
  Both are `None` on non-Metal backends.
- **Host-wide resident-model sweep.** `abstractcore.utils.residency.sweep_loaded_models()`
  enumerates the models resident on the host's local model servers (Ollama `/api/ps`, LM Studio
  loaded instances) without constructing model-bound providers; unreachable servers are silently
  skipped and records are tagged `source: "provider_server"`. The module also exposes the matching
  vocabulary as public API: `SWEEP_PROVIDERS`, `normalize_sweep_model()` (case + Ollama `:latest`
  alias), and `sweep_models_match()` (per-provider alias rules, including LM Studio's substring key
  resolution).
- **Provider loaded-model listings.** `list_loaded_models(filters=None)` on every provider returns
  the models the instance can verify as loaded; Ollama and LM Studio instances enumerate their
  whole server. New classmethods
  `OllamaProvider.list_server_loaded_models()` and `LMStudioProvider.list_server_loaded_models()`
  answer the same server-wide question without a provider instance. Residency records carry
  normalized `size_bytes` / `size_vram_bytes` where the backend reports sizes.
- **Per-model memory on residency records.** The in-process providers report a best-effort
  `est_weights_bytes` on their residency claim — MLX sums the loaded parameter arrays, HuggingFace
  uses the resolved `.gguf` file size for a GGUF model (a memory-mapped quant's on-disk size *is*
  its weight footprint) or the summed parameter bytes for a transformers model. It is the only
  size such a runtime can report: there is no model server to ask for `size_bytes`. Managed
  residency records served by the gateway additionally carry `cache_bytes`, the total bytes that
  runtime's prompt-cache store holds (per-key `bytes` plus MLX hybrid boundary-snapshot bytes).
  Both are absent when unknown, never zero, and the two are separate footprints — adding
  `cache_bytes` into a model's size double-counts. A client rendering one size per row should read
  the first known of `size_bytes`, `size_vram_bytes`, `est_weights_bytes`.
- **`GET /acore/models/loaded` merges the host sweep.** Models resident on local model servers but
  not loaded through the gateway appear as `source: "provider_server"` rows in unfiltered and
  text-generation listings, deduplicated against gateway runtimes by the provider's own alias rules
  (so a resident `qwen3:latest` also matches `?model=qwen3`). Sweep rows carry no `task` label —
  server enumerations cannot classify what is resident. A sweep failure never fails the endpoint.
- **Prompt-cache size visibility.** `get_prompt_cache_stats()` reports a best-effort per-key
  `bytes` in `meta_by_key` where the backend can compute it (MLX KV arrays, HuggingFace
  transformers KV tensors, GGUF cache state), and MLX stats add a top-level
  `snapshots: {count, bytes}` entry for hybrid-architecture boundary snapshots.
- **`GET /acore/prompt_cache/stats` without a selector** enumerates cache stats across every loaded
  gateway runtime (previously a selector was required). Per-runtime failures are reported inline;
  a runtime busy generating reports `error: "busy"` instead of stalling the listing.
- **`POST /acore/prompt_cache/key_meta`.** Merge caller attribution metadata (for example
  `session_id`, `run_id`, `workflow_id`, `node_id`, `namespace`) into an existing prompt-cache
  key, visible in later stats. Provider-internal bookkeeping keys are rejected
  (`prompt_cache_meta_reserved_key`), and payloads above 16 KB serialized are rejected
  (`prompt_cache_meta_too_large`). The Python counterpart is
  `BaseProvider.prompt_cache_update_key_meta(key, updates)`.
- **Model locks on gateway runtimes.** `POST /acore/models/lock` and `POST /acore/models/unlock`
  set or clear a registry-level lock on a text runtime whose model is provider-verified
  **resident**, and `POST /acore/models/load` accepts `"lock": true` to lock in the same call.
  Lock requires residency: a warm registry runtime alone is configuration, not memory, and
  locking a non-resident model refuses with HTTP `409` (`error: "model_not_resident"`) —
  load with `"lock": true` instead. A locked runtime refuses
  `POST /acore/models/unload` with HTTP `409` (`error: "model_locked"`) unless `"force": true`
  (which unlocks and unloads; a failed provider unload leaves the runtime registered and locked),
  and `unload_after` cleanup skips locked runtimes — including requests that reach the same
  server-resident model outside the managed runtime. Where the provider has a residency knob, the
  lock also applies it best-effort and reports the outcome as `provider_side` (Ollama:
  `keep_alive: -1` on lock, restored to `"5m"` on unlock; unlock skips the restore when the
  model was since evicted so it is never loaded back as a side effect — locks are never
  stranded); providers without one report `provider_side.supported: false`
  while the gateway lock still enforces. Managed residency records carry `locked`, `lockable`,
  and `locked_at`.
- **Locking adopts a sweep-resident model.** Models resident on the host's local model servers are
  often not loaded through this gateway — you loaded one in the LM Studio app, or `ollama run` left
  it warm. A `provider` + `model` selector naming no managed runtime now creates the registry entry
  for such a model through the same ensure path a load uses — **client construction only, never a
  provider-side model load**, so the weights are not loaded a second time — re-verifies residency
  with the provider's own probe, and applies the lock; the response carries `"adopted": true`.
  A pair the sweep does not verify resident refuses with the same `409`
  (`error: "model_not_resident"`, `runtime_id: null` — nothing was adopted), and a provider probe
  that contradicts the sweep drops the just-created entry rather than leaving a stray "configured"
  row. Adoption covers the sweep providers (Ollama, LM Studio) only, and a `runtime_id` selector
  never adopts. Sweep-only rows therefore now carry `lockable: true`.
- **LM Studio locks state what they do not cover.** LM Studio exposes no residency-pin knob, so a
  lock there answers `provider_side: {"supported": false, "applied": false, "detail": "lock guards
  this stack's unloads; the external server may still evict on its own policy"}`. The lock is real
  against this stack's unloads and `unload_after` cleanup, but the external server keeps its own
  eviction policy (idle TTL, JIT model switching, a manual eject) — re-read
  `GET /acore/models/loaded` rather than treating a lock as a residency guarantee.
- **Context calibration and estimation.** GGUF loads that settle their context through the probe
  ladder record the settled `n_ctx` to a per-machine calibration store
  (`~/.abstractcore/calibration/`, directory overridable with `ABSTRACTCORE_CALIBRATION_DIR`;
  atomic, capped) and seed later loads of the same model on the same hardware — the seeded rung is
  still probed. Residency records carry `context_calibrated` / `calibrated_context_length` where
  the ladder ran. New `abstractcore.utils.context_estimate.estimate_context_fit()` — served over
  HTTP as `GET /acore/models/context_estimate` — answers how much context a provider/model can
  sustain on this host without loading weights, labeling every answer `"calibrated"`,
  `"estimated"`, or `"unknown"` (calibration wins; the function never raises). The memory
  budget uses a real ceiling instead of a blanket fraction: on Metal/MPS the
  `iogpu.wired_limit_mb` sysctl when set, else Metal's `max_recommended_working_set_size`
  (mlx `device_info()`), else a labeled 75% fallback; on CUDA the `mem_get_info` free bytes —
  minus a small `max(2 GiB, 5%)` reserve, with basis and reserve stated in `notes` and the
  number in `budget_bytes`. The response splits weights-fit from context-fit with tri-state
  `fits_weights` / `fits_requested_context`, and `predicted_max_context` is the context that
  fits beside the weights (`(budget − est_weights_bytes) // kv_bytes_per_token`, clamped to the
  model max; `null` when the weights alone exceed the budget). The f16-KV assumption stays
  stated in `notes`; the estimate is advisory only — no load path gates on it. Geometry comes
  from HF `config.json`
  (`model_geometry_for()`), GGUF headers (`read_gguf_geometry()`), or Ollama `/api/show`;
  LM Studio exposes no geometry source, and unknown stays unknown.
- **Modalities and host identity on residency records.**
  `abstractcore.providers.model_capabilities.modalities_for_model()` returns the
  registry-declared modality routes for a model, or `None` on a registry miss — never a text-only
  guess. Text-generation and sweep residency records carry `modalities` where declared; an MLX
  runtime whose vision lane is unusable has `input.image` removed with
  `modalities_note: "vision_unusable"`. New
  `abstractcore.utils.hostinfo.get_host_identity()` names the observing machine (`host_id` is a
  stable 12-hex hostname hash); every row served by `GET /acore/models/loaded` carries
  `host_id` / `host_name`, and `get_memory_snapshot()` gains a top-level `host` block.

### Changed
- **Unload also frees session caches.** `unload_model()` on the in-process providers (MLX,
  HuggingFace) now drops the instance's prompt-cache store — on MLX including hybrid KV boundary
  snapshots — along with the weights. Session caches are only useful while the weights are
  resident; unload means free the memory, including them.
- **`pinned` on managed residency records is a truthful alias of `locked`.** Managed gateway
  runtime rows previously reported `pinned: true` unconditionally; both fields now reflect the
  gateway-managed lock state. Provider-side keep-alive residency (Ollama) shows through the
  record's `expires_at` rather than through `locked`/`pinned`.

## [2.13.39] - 2026-08-20

### Added
- **Reasoning effort levels are enforced on local providers.** `thinking="low|medium|xhigh"`
  now reaches models that expose a reasoning-effort control, instead of being reduced to
  "thinking enabled". Two registry surfaces drive it: `thinking_control.effort_template_kwarg`
  names the chat-template variable for backends that render the template (LM Studio,
  OpenAI-compatible servers, vLLM, HuggingFace transformers, GGUF builds with an embedded
  template), and `thinking_control.effort_system_lines` carries the template's per-level
  instruction text so providers that serialize prompts locally (MLX, and the HuggingFace
  cached and ChatML renderers) reproduce it exactly. `Qwen3.8-27B` and `Qwen3.8-27B-FP8`
  declare both and accept `low`, `medium`, and `xhigh`. Adding a model needs registry entries
  only, no provider code. See the new [Reasoning Control](docs/reasoning-control.md) guide.
- **`reasoning_effort` compatibility net for OpenAI-compatible servers.** A server that
  rejects the field gets one automatic retry without it, and the request succeeds with a
  `RuntimeWarning` stating that the requested level was not applied. Subsequent calls on the
  same provider instance skip the field.

### Changed
- **LM Studio effort transport.** Levels are sent as the OpenAI-standard `reasoning_effort`
  request field, which LM Studio maps into the model's chat template on every request shape,
  including multi-turn conversations with tools. `chat_template_kwargs` is still sent for
  builds that consume it, and `thinking="off"` keeps the empty-think-block hard switch.
- **HuggingFace GGUF thinking control.** Requests that set a thinking control are served by
  AbstractCore's local renderer whether or not a `prompt_cache_key` is supplied, so the
  no-think marker lands at the generation boundary the model's own template uses.
- **Reasoning metadata reports enforcement, not intent.** `thinking_effective` and
  `thinking_handled_level` describe the control that actually reached the model. Requests
  served by a path that carries no control artifact — structured output, media, tool-role or
  content-part histories on GGUF, a prefilled system bloc in KV cache mode, or a stripped
  `reasoning_effort` field — report the control as unhandled and warn. Callers reading these
  fields will see fewer `"off"`/level claims and more explicit warnings where the underlying
  path could not honor the request.

### Fixed
- **`thinking="off"` on HuggingFace GGUF without a `prompt_cache_key`.** The disable marker
  was appended as a completed assistant turn, which chat templates render as history rather
  than as a generation prefill, so models continued to emit reasoning. The local renderer now
  serves these requests and the marker takes effect.
- **Reasoning controls on secondary generation paths.** Structured output on MLX and
  HuggingFace transformers, and the HuggingFace vision paths, built their prompts without the
  requested thinking controls; they now carry them. A chat-template render that fails and
  falls back to the plain text format now warns when thinking controls were riding on it.

## [2.13.38] - 2026-06-14

### Added
- **Workspace-path utilities**: added shared `abstractcore.utils.workspace_paths`
  helpers for canonical workspace path normalization, mount alias generation,
  and safe root-bound path resolution.
- **File-family utilities**: added shared `abstractcore.utils.file_filters`
  helpers for extension normalization and media/code/document family matching.

### Changed
- **Voice plugin floor**: raised AbstractVoice integration requirements to
  `abstractvoice>=0.10.18` so Core installs pick up the corrected local TTS
  model discovery surface used by Gateway and AbstractFlow.

## [2.13.37] - 2026-06-13

### Fixed
- **Release packaging guard**: `tests/test_packaging_extras.py` now verifies AbstractVision extra wiring by dependency prefix instead of hard-coding one historical plugin floor, so AbstractCore patch releases no longer fail CI when the released AbstractVision minimum is bumped intentionally.

## [2.13.36] - 2026-06-13

### Added
- **Vision adapter discovery**: added `llm.vision.list_provider_adapters(...)` plus `GET /v1/vision/adapters` so Core can surface installed compatible LoRA adapters for a selected provider/model/task route without duplicating AbstractVision compatibility truth.
- **Batch generated media through Core**: added first-class batch delegation for `t2i`, `i2i`, `t2v`, and `i2v` through the Python capability facade, unified `generate(..., output=...)`, sync media routes, and async vision jobs.

### Changed
- **Vision plugin floor**: raised AbstractVision integration requirements to `abstractvision>=0.3.26` so Core installs pick up the released plugin exposure for adapter discovery and batch request delegation.
- **Generated media contract**: image/video output specs now preserve `count`/`n`, explicit `seeds`, stacked `lora_adapters`, `flow_shift`, and typed `guidance_2` across the full Core facade/server boundary instead of flattening them into generic extras or repeating the same singular call.
- **Server async vision boundary**: `/v1/vision/jobs/images/*` and `/v1/vision/jobs/videos/*` now delegate batch seed planning, backend request construction, and progress-method selection through `ServerVisionFacade`, so the server keeps HTTP/job orchestration while AbstractVision integration remains the source of request semantics.

### Fixed
- **Server batch seed planning**: `/v1/images/*`, `/v1/videos/*`, and async `/v1/vision/jobs/*` routes now return all requested outputs and honor explicit seed lists instead of reusing one singular generation path.
- **Remote/local bridge parity**: the server-local capability bridge now preserves typed LoRA stacks and task-specific video controls for both direct local backends and OpenAI-compatible proxy paths.
- **Async progress totals without explicit steps**: async image, image-edit, text-to-video, and image-to-video jobs now preserve backend-reported denoise totals when the caller omits `steps`, instead of pre-committing misleading totals from request defaults or frame counts.

## [2.13.35] - 2026-06-07

### Added
- **Image upscaling routes**: added `/v1/images/upscale`, `/{provider}/v1/images/upscale`, and async `/v1/vision/jobs/images/upscale` with polling/progress support.
- **Generated image upscaling**: `generate(..., output={"task": "image_upscale"})` routes source images through the AbstractVision upscaler capability.
- **HTTP server CLI**: added `abstractcore serve` as the first-class command for starting the OpenAI-compatible AbstractCore server. Existing module and uvicorn entrypoints remain available for compatibility.
- **MLX-Gen reference-image edits**: `/v1/images/edits` and async `/v1/vision/jobs/images/edits` now accept repeated multipart `reference_images` files and forward them to AbstractVision backends for composition/style-reference image edits.
- **Image progress events**: async image generation/edit jobs now capture AbstractVision `on_progress(event)` payloads in `progress.last_event`, matching the existing video job surface.
- **Wan A14B second guidance**: video generation routes, async video jobs, and generated-video output specs now accept typed `guidance_2` for dual-transformer video models.

### Removed
- **Capability default CLI compatibility flags**: removed the top-level `abstractcore --set-capability-default` / `--clear-capability-default` form. Use `abstractcore config set-default`, `abstractcore config defaults`, and `abstractcore config clear-default` instead.

### Changed
- **Permissive PDF media path**: moved the default `PDFProcessor` and `media`/aggregate install profiles from PyMuPDF-family packages to the BSD-licensed `pypdf` baseline. PyMuPDF4LLM and `pymupdf-layout` remain available only through the explicit `pdf-pymupdf-commercial` opt-in extra.
- **Vision plugin floor**: raised AbstractVision integration requirements to `abstractvision>=0.3.22` so Core installs pick up MLX-Gen `0.18.13`, SeedVR2 image upscaling, canonical q8/q4 upscaler packages, and the current upscaler progress event surface.
- **Vision job progress semantics**: normalized server job payloads now preserve AbstractVision `step_progress` and `frame_progress`; `progress` follows the backend event's canonical progress value, which is denoise-step progress for MLX-Gen.
- **Generated media examples**: updated Core docs and OpenAPI examples to use task-specific MLX-Gen A14B text-to-video and image-to-video model ids.

### Fixed
- **PDF capability truth**: the default `pypdf` processor no longer advertises image extraction support, and page-level text extraction errors are reported as warnings instead of aborting the whole document.
- **Vision upscaler discovery**: local vision catalogs now surface MLX-Gen models that only support `image_upscale`, including canonical `AbstractFramework/seedvr2-{3b,7b}-{8bit,4bit}` packages.
- **Generated image callback forwarding**: server-local generated image/edit dispatch now forwards top-level progress callbacks and backend-specific parameters through the same AbstractVision `extra` path used for video generation.
- **Reference media routing**: unified Python image-edit generation forwards `media` items with `reference`, `style`, or `context` roles as AbstractVision `reference_images`.
- **Upscale Swagger examples**: multipart OpenAPI examples now cover direct, provider-scoped, and async SeedVR2 image upscaling routes.
- **Python 3.9 configuration import**: `ConfigurationManager` constructor annotations remain importable on Python 3.9.

## [2.13.32] - 2026-06-03

### Added
- **Provider endpoint profiles**: added first-class Core config support for reusable OpenAI-compatible/provider endpoint profiles, including model discovery with profile-specific base URLs and API keys.
- **Capability default CLI**: expanded `abstractcore config` so provider/model defaults can be set, listed, cleared, and discovered from the same Core config surface used by Gateway.
- **Audio understanding registry**: added reviewed audio-understanding model metadata for Qwen Omni/Audio candidates while keeping Qwen3.6 text/vision models marked as non-audio.

### Changed
- **Capability routing metadata**: refined multimodal route metadata for text, image, video, speech, sound effects, music, and embeddings so hosts can distinguish generation routes and fallback routes.
- **Generated media outputs**: tightened output-spec normalization and media typing so image/video/voice/music/sound artifacts are routed consistently through Core.
- **Plugin floors**: raised AbstractMusic to `>=0.1.13` and AbstractVision to `>=0.3.19`.

### Fixed
- **Provider discovery**: model listing now honors per-provider/profile base URLs instead of falling back to the global provider endpoint.
- **Embedding discovery**: embedding managers use provider endpoint profile configuration when resolving remote embedding models.
- **Media content round-trips**: audio/video/media payload normalization preserves content dictionaries used by Gateway sandbox and Runtime calls.

## [2.13.31] - 2026-05-31

### Changed
- **Vision plugin floor**: raised AbstractVision integration requirements to `abstractvision>=0.3.18` so Core installs pick up the MLX-Gen `0.18.8` runtime floor and Wan 2.2 A14B text-to-video/image-to-video catalog support.

### Fixed
- **Embedding endpoint validation**: LM Studio, vLLM, and generic OpenAI-compatible embedding clients now skip eager chat-model catalogue validation for embedding-only setup. Embedding requests still surface provider errors at call time, but incomplete `/models` catalogues no longer disable remote embeddings before the first request.
- **Remote-light voice/audio extras**: `abstractcore[voice]` and `abstractcore[audio]` now install the AbstractVoice capability plugin without `omnivoice`, `torch`, or `torchaudio`. Local OmniVoice engines remain in the explicit local aggregate profiles such as `abstractcore[all-apple]` and `abstractcore[all-gpu]`.

## [2.13.30] - 2026-05-29

### Changed
- **Vision plugin floor**: raised AbstractVision integration requirements to `abstractvision>=0.3.17` so Core installs pick up the MLX-Gen `0.18.7` runtime floor and latest Wan video/model fixes.
- **Voice plugin floor**: raised AbstractVoice integration requirements to `abstractvoice>=0.10.17` so Core optional installs pick up the one-shot TTS CLI release and current voice package metadata.

## [2.13.29] - 2026-05-26

### Added
- **Video generation through Core**: added Python `generate(..., output={"task":"text_to_video"|"image_to_video"})` callback forwarding for AbstractVision progress events, plus OpenAI-compatible `/v1/videos/generations`, `/v1/videos/edits`, and async `/v1/vision/jobs/videos/*` routes.
- **Video job progress**: async video jobs now capture normalized backend progress events in `progress.last_event` while preserving step/frame counters for polling clients.

### Changed
- **Vision plugin floor**: raised AbstractVision integration requirements to `abstractvision>=0.3.16` so Core installs pick up MLX-Gen 0.18.6, exact model id routing, and text/image-to-video support.

### Fixed
- **Generated media callback boundary**: top-level progress callbacks supplied to multimodal `generate(...)` calls are attached to generated image/video output specs instead of leaking into the text-provider kwargs path.

### Verified
- `pytest tests/test_packaging_extras.py tests/test_output_specs.py tests/test_multimodal_generate_output.py tests/server/test_server_vision_image_endpoints.py tests/capabilities/test_vision_catalog_helper.py tests/server/test_server_model_residency_control_plane.py -q`

## [2.13.28] - 2026-05-26

### Changed
- **Capability plugin floors**: updated optional capability plugin install floors to `abstractvoice>=0.10.16` and `abstractvision>=0.3.14` so Core installs consume the latest OmniVoice catalog and MLX-Gen vision surfaces.
- **Capability defaults**: added shared capability default configuration support for server and downstream hosts.
- **Embedding configuration**: expanded remote embedding provider configuration and server routing coverage.

### Fixed
- **Vision catalog propagation**: preserved AbstractVision's canonical `mlx-gen` q4/q8 model catalog through Core discovery without hardcoded provider fallbacks.

## [2.13.27] - 2026-05-23

### Changed
- **Capability plugin floors**: updated optional capability plugin install floors to `abstractvoice>=0.10.15`, `abstractvision>=0.3.13`, and `abstractmusic>=0.1.12` (plus matching turnkey profiles and docs references).

### Verified
- **Hermetic test suite**: `pytest` passes with local/provider/live tests disabled (CI-style defaults).

## [2.13.26] - 2026-05-23

### Changed
- **Server music routing contract**: `/v1/audio/music` now documents `provider` as the music backend selector (aligned with the server’s 422 rejection of legacy `backend` / `music_backend` fields).

### Fixed
- **Dev server plugin resolution**: the server now prefers a sibling `../abstractmusic/src` checkout (alongside `abstractvision` and `abstractvoice`) when `ABSTRACTCORE_DEV_PREFER_SIBLINGS=1`, avoiding stale site-packages imports during local plugin development.
- **README install matrix**: added the missing `abstractcore[music]` extra so users can install the AbstractMusic capability plugin directly from the main install section.

### Verified
- **Hermetic test suite**: `pytest` passes with local/provider/live tests disabled (CI-style defaults).

## [2.13.25] - 2026-05-22

### Changed
- **Capability plugin floors**: updated optional capability plugin install floors to `abstractvoice>=0.10.14`, `abstractvision>=0.3.9`, and `abstractmusic>=0.1.8` (plus matching turnkey profiles).
- **Docs**: refreshed plugin-floor references across README, Server, Capabilities, and `llms*.txt`.

### Verified
- **Capability residency integration**: `/acore/models/load`, `/acore/models/loaded`, and `/acore/models/unload` were validated against the released plugin builds for STT/TTS, voice-clone engine preloads, and local MFLUX image residency.

## [2.13.24] - 2026-05-21

### Changed
- **Lightweight music integration**: raised the optional `abstractcore[music]` floor to `abstractmusic>=0.1.4`, which installs AbstractMusic's lightweight remote-capable base package without local model runtime extras.
- **Remote ACE Music routing**: `music_backend` / server `backend` selectors now recognize `acemusic`, `ace-music`, `remote`, and related ACE aliases as `abstractmusic:acemusic`, while still allowing explicit plugin backend ids.
- **Music server formats**: `/v1/audio/music` and `/{provider}/v1/audio/music` now accept and document `wav`, `mp3`, and `flac`, matching the remote ACE Music backend's advertised formats.

### Fixed
- **Music API diagnostics**: plugin-side upstream 5xx/timeouts, including ACE Music HTTP 504 responses, now preserve gateway-style HTTP statuses instead of being collapsed into generic 500 errors.

## [2.13.23] - 2026-05-21

### Added
- **Generic capability plugin contract**: added the planned Core/plugin contract record for optional modality plugins, including shared provider/model discovery, typed task methods, host text-generation access, and cycle-free plugin integration expectations.
- **Music capability integration**: added first-class music output routing through `llm.generate(..., output="music")`, the `llm.music.generate(...)` facade, and typed server routes for `POST /v1/audio/music` and `POST /{provider}/v1/audio/music` when `abstractmusic` is installed.
- **Memory bloc maintenance control plane**: added public local helpers and matching server operations to list, delete, and prune blocs or provider/model KV artifacts while preserving live-binding safety checks for loaded cache keys.

### Changed
- **Capability registry consistency**: normalized voice, audio, vision, and music plugin discovery around a shared Core-owned registry surface so optional plugins can expose capabilities without hard dependencies or import cycles.
- **Server media routing**: music requests now support request-level backend/model/provider routing and typed music parameters instead of relying only on environment-selected plugin defaults.
- **Documentation set**: refreshed README, API, server, capabilities, memory-bloc, backlog, and LLM index docs for the new music and bloc-maintenance surfaces.

### Verified
- **Music smoke proofs**: generated valid 3-second WAV outputs through both Python `generate(..., output="music")` and the server music route using the local AbstractMusic ACE-Step backend.

## [2.13.22] - 2026-05-20

### Added
- **Provider-wide durable memory bloc caches**: unified exact durable bloc KV artifacts across MLX, HuggingFace Transformers, and HuggingFace GGUF, including shared Python/server APIs, provider-native artifact formats, manifest validation, and request-time `prompt_cache_binding` proof.
- **Durable cache validation tooling and reports**: added the durable bloc cache benchmark script plus real-provider validation reports covering processing-phase speedups, correct cached answers, artifact sizes, and provider compatibility limits.
- **HuggingFace cache-state coverage**: expanded Transformers prompt-cache save/load coverage for standard dynamic caches, sliding-window caches, Qwen3.5 hybrid cache state, and Mamba-style tensor state; expanded GGUF persistence around llama.cpp RAM-cache state.
- **Prompt-cache planning records**: completed the unified bloc-cache, HF Transformers, and HF GGUF backlog items; accepted ADR 0007 for durable memory bloc cache binding; kept speculative superbloc/exact-prefix recipe and live snapshot persistence work proposed.

### Changed
- **Generation defaults**: providers now consume `inference_parameters` from model/architecture metadata for omitted sampling knobs such as `temperature`, `top_p`, and `top_k`; Hugging Face Transformers also applies loaded `generation_config.json` defaults when present.
- **MLX sampling controls**: MLX generation now builds an `mlx-lm` sampler from unified `temperature`, `top_p`, and `top_k` values instead of ignoring those controls at decode time.
- **Prompt-cache compatibility metadata**: architecture and model capability assets now capture cache, reasoning/thinking, quantization, and generation-parameter defaults used by provider capability discovery.
- **Voice/audio compatibility floors**: optional voice/audio install profiles now target `abstractvoice>=0.10.11` and `omnivoice>=0.1.5`.

### Fixed
- **HuggingFace greedy decoding**: Transformers pipeline generation now treats `temperature=0` as greedy decoding (`do_sample=false`) instead of forwarding an invalid sampling temperature.
- **HuggingFace model compatibility failures**: unsupported FP8-on-MPS and broken quantized Transformers load paths now fail explicitly instead of being mistaken for prompt-cache failures.
- **Prompt-cache abstraction boundaries**: live prompt-cache snapshot persistence is now documented as a proposed local-admin decision, not as a durable bloc or thin-client binding surface.

## [2.13.21] - 2026-05-20

### Added
- **ADR baseline**: added an accepted ADR set covering engineering guardrails, validation/evidence, provider and capability ownership boundaries, server trust boundaries, source-first fixes, and the planned text-generation adapter lifecycle contract.
- **Prompt-cache research backlog**: recorded narrower proposed backlog items for exact-prefix memory-cluster recipes, external cache-binding semantics, and transformers/GGUF parity boundaries so future cache work starts from current code reality instead of stale assumptions.

### Changed
- **Loaded-runtime execution model**: gateway-loaded local runtimes now route prompt-cache control-plane calls, bloc-KV ensure/load operations, and chat generation through one stable provider worker thread, while streaming responses bridge out through an unbounded queue instead of tying provider progress to client drain speed.
- **Planning and docs ownership**: the package backlog now points to `docs/backlog/overview.md` as the canonical planning entry point, the old ad hoc `docs/KnowledgeBase.md` was retired in favor of ADR-backed durable policy, and the adapter example docs now describe the current vLLM lifecycle reality without claiming portable `model=` hot-switching.

### Fixed
- **Loaded-runtime thread affinity**: loaded local runtimes no longer risk wedging when streaming cleanup happens on a different ASGI worker thread, and thread-affine local prompt-cache/bloc reuse paths now stay on the same provider thread across save/load/update/generate operations.

## [2.13.20] - 2026-05-20

### Added
- **Public local vision cache catalog helper**: added `abstractcore.capabilities.get_local_vision_cache_catalog()` and `abstractcore.capabilities.vision_catalog.get_local_vision_cache_catalog()` as dependency-light local cached-vision snapshot helpers for Runtime, Gateway, and other in-process consumers.

### Changed
- **Server local vision catalog delegation**: `/v1/vision/models` now delegates its local cache snapshot to the public helper, keeps server-only active-backend state in the route layer, and avoids duplicate local cache scans within the same request path.
- **AbstractVision release target**: optional vision-enabled install profiles now target `abstractvision>=0.3.8`, the current validated plugin release for this Core boundary update.

### Fixed
- **Runtime/Core discovery boundary**: local cached-vision discovery no longer needs to import `abstractcore.server.vision_endpoints`, which removes accidental FastAPI/server-extra coupling from non-server consumers.

## [2.13.19] - 2026-05-19

### Fixed
- **Python 3.9 server imports**: replaced Python 3.10 union annotations in the gateway and single-model endpoint request paths so the release test matrix passes on the project-supported Python 3.9 runtime.

## [2.13.18] - 2026-05-19

### Added
- **Task-aware model residency**: generalized `/acore/models/load`, `/acore/models/loaded`, and `/acore/models/unload` into a single residency control plane for `text_generation`, `image_generation`, `tts`, and `stt`, while keeping omitted `task` backward-compatible with existing text-generation runtime loading.
- **Capability residency facade methods**: exposed optional Python residency hooks on `llm.vision`, `llm.voice`, and `llm.audio`: `load_resident_model(...)`, `list_loaded_models(...)`, `list_resident_models(...)`, and `unload_resident_model(...)`.
- **Developer message compatibility**: server chat requests now accept OpenAI-style `developer` messages, preserving them for OpenAI and normalizing them for providers that only support system/user/assistant/tool roles.

### Changed
- **Server image residency reuse**: image loading now uses the same server backend cache as `/v1/images/*`, calls backend preload/unload hooks when available, clears load records on cache eviction, and reports remote OpenAI-compatible image providers as `configured` rather than locally loaded.
- **Voice/audio residency routing**: `task=tts` and `task=stt` now route through the shared AbstractVoice-backed capability core used by speech and transcription endpoints, so Core owns the stable control-plane contract while AbstractVoice owns model-specific warmup semantics.
- **Model residency contract**: `loaded_new` is now treated as a load-call event signal, not a `loaded` alias. Capability-backed loads return `loaded_new=true` only when the backend explicitly reports or clearly implies that the call transitioned the model from not loaded to loaded.
- **Runtime documentation and backlog status**: documented task-aware residency in the server docs, server module README, memory-bloc docs, and moved the residency proposal to completed with an implementation report.

### Fixed
- **MLX Qwen no-thinking control**: `thinking="off"` for Qwen-family MLX models now serializes the Qwen no-thinking assistant prefill so models such as Qwen3.6 stop emitting visible `<think>` content when reasoning is disabled.

### Removed
- **Vision-specific model control endpoints**: removed the public `/v1/vision/model/load` and `/v1/vision/model/unload` endpoints from the server surface and OpenAPI docs now that `/acore/models/*` is the stable model residency API.

## [2.13.17] - 2026-05-19

### Added
- **Shared Responses/chat request surface**: `/v1/responses` now accepts the same shared text-inference controls as `/v1/chat/completions` for OpenAI-style `input` payloads, including routing (`base_url`), agent format conversion, reasoning control, prompt-cache fields, and standard generation knobs such as `stop`/`seed`/penalties.

### Changed
- **Prompt-cache control-plane consistency**: `/acore/prompt_cache/update` now accepts optional `thinking` on both the gateway and `AbstractEndpoint`, and `BaseProvider.prompt_cache_update()` applies reasoning control before appending cached prompt state so cache-prefilled requests stay aligned with later generation calls.
## [2.13.16] - 2026-05-19

### Added
- **Gateway warm-runtime control plane**: added `/acore/models/load`, `/acore/models/loaded`, and `/acore/models/unload` so the multi-provider server can keep local runtimes warm and expose a stable runtime selector for follow-up prompt-cache and memory-bloc operations.
- **Direct gateway bloc/prompt-cache orchestration**: the server now supports local prompt-cache and MLX bloc-KV control-plane calls against loaded gateway runtimes instead of requiring every workflow to proxy through a separate `AbstractEndpoint`.
- **MLX bloc artifact integrity coverage**: added focused unit/integration coverage for suffix-preserving artifact writes, resolved-model-id cache loading, gateway runtime reuse, and local/proxied bloc control-plane behavior.

### Changed
- **Gateway reuse path**: `/v1/chat/completions` now reuses a matching warm runtime when one has already been loaded into the gateway, including MLX prompt-cache/bloc workflows that need model state to stay hot across requests.
- **Control-plane contract**: prompt-cache and memory-bloc server routes now accept `runtime_id` as the cleanest selector for a loaded runtime when multiple warm runtimes share the same `provider` + `model`, with `provider`/`model` and optional `base_url` remaining as stable fallback selectors.
- **Documentation set**: server, endpoint, memory-bloc, and server README docs now describe both direct gateway mode and upstream `AbstractEndpoint` proxy mode, and they document that `/acore/blocs/kv/load` returns `artifact.key` for reuse as `prompt_cache_key`.

### Fixed
- **Bloc control-plane HTTP semantics**: `AbstractEndpoint` memory-bloc routes now return real HTTP error statuses for missing blocs/manifests and execution failures instead of always returning `200` with `ok: false`.
- **Real MLX artifact persistence**: bloc KV temp artifact handling now preserves the original artifact suffix, which fixes practical save/load behavior against real MLX prompt-cache files.
- **MLX metadata generation reuse path**: bloc metadata generation now consumes the shared MLX bloc-KV loader path correctly and avoids mutating the provider default cache key as a side effect.

## [2.13.15] - 2026-05-18

### Added
- **Voice and vision provider-availability catalogs**: the capability registry now exposes lightweight `available_providers()` queries for voice and vision backends so server routes can report what is configured without constructing heavy local runtimes.
- **Qwen3.6 MTP GGUF catalog entries**: added capability metadata for `unsloth/Qwen3.6-27B-MTP-GGUF` and `unsloth/Qwen3.6-35B-A3B-MTP-GGUF`, plus explicit GGUF quant selector resolution for model ids such as `:Q4_K_M` and `:UD-Q4_K_M`.

### Changed
- **Canonical server auth naming**: the HTTP gateway now uses `ABSTRACTCORE_AUTH_TOKEN` consistently across runtime config, CLI commands, Python config helpers, docs, and Swagger guidance.
- **Swagger auth behavior**: `/docs` keeps the native Swagger `Authorize` flow, but only advertises the AbstractCore bearer scheme when server auth is actually enabled and validates the token through `/acore/auth/validate` before storing it client-side.
- **Media gateway consistency**: image/audio catalog and generation routes now share a cleaner provider/model/base_url override contract and use the current AbstractVoice/AbstractVision capability package floors (`abstractvoice>=0.10.3`, `abstractvision>=0.3.6`).
- **Apple aggregate profile alignment**: `abstractcore[all-apple]` now matches the current Apple-local dependency stack required by `abstractvoice[all-apple]`, `abstractvision[all-apple]`, `mflux`, and the newer llama.cpp bindings.
- **OpenAI-compatible env surface**: the generic OpenAI-compatible provider, registry, config manager, and related docs/tests now consistently use `OPENAI_BASE_URL` and `OPENAI_API_KEY`.

### Fixed
- **`all-apple` install resolution**: repaired the resolver conflict between `numpy`, `Pillow`, `torch`, `mflux`, and plugin extra floors so `pip install -e ".[all-apple]"` no longer backtracks across an impossible dependency graph.
- **Swagger false authorization state**: the browser docs no longer show a misleading authorized state for arbitrary bearer values when server auth is configured.
- **Generated media provider metadata**: multimodal output routing now preserves explicit voice/vision provider selectors in generated artifacts and resource metadata instead of collapsing them back to the active LLM provider class name.

## [2.13.14] - 2026-05-13

### Fixed
- Generated image, voice, and transcription output specs now pass per-call media model selectors through capability plugins while keeping runtime LLM provider routing out of plugin kwargs.
- Media classification now honors dict `content_type` metadata so artifact-backed, extensionless audio remains valid for transcription.

### Changed
- Raised AbstractVision and AbstractVoice capability floors to `abstractvision>=0.3.5` and `abstractvoice>=0.9.4`.


## [2.13.13] - 2026-05-12

### Added
- Added a Voice capability `list_stt_models()` contract and `/v1/audio/transcriptions/models` server catalog route so Gateway and thin clients can discover speech-to-text models instead of hard-coding defaults.

### Changed
- Raised AbstractVoice capability floors to `abstractvoice>=0.9.3` for voice-enabled install profiles.

## [2.13.12] - 2026-05-08

### Changed
- **Capability plugin floors**: optional vision/voice/music install profiles now
  require `abstractvision>=0.3.3`, `abstractvoice>=0.9.2`, and
  `abstractmusic>=0.1.1`.
- **Native aggregate profiles**: `abstractcore[all-apple]` now cascades to
  `abstractvision[all-apple]`, `abstractvoice[all-apple]`, and
  `abstractmusic[all-apple]`; `abstractcore[all-gpu]` now cascades to the
  matching `all-gpu` capability packages.
- **Profile boundary**: `abstractcore[apple]` remains the MLX local LLM alias
  and `abstractcore[gpu]` remains the vLLM local LLM alias. Full media/capability
  installs use `all-apple` or `all-gpu`.

## [2.13.11] - 2026-05-08

### Added
- **Capability catalog discovery**: added `llm.vision.list_provider_models(...)`,
  `llm.voice.list_profiles(...)`, `llm.voice.list_tts_models()`, and
  `llm.voice.voice_catalog()` facade methods over optional capability plugins.
- **Server media catalog routes**: added `GET /v1/vision/provider_models`,
  `GET /v1/audio/voices`, and `GET /v1/audio/speech/models` so thin clients can
  discover image models, TTS models, and voice profiles without importing
  AbstractVision or AbstractVoice directly.

### Changed
- **Plugin compatibility floors**: optional voice/audio extras now require
  `abstractvoice>=0.9.1`; optional vision extras now require
  `abstractvision>=0.3.2` so Core can rely on the released plugin catalog
  boundary while keeping local engines behind explicit plugin extras.
- **Install profile alignment**: added `abstractcore[apple]` as the hardware
  alias for the MLX local LLM stack and `abstractcore[gpu]` as the hardware
  alias for the vLLM local LLM stack, while keeping `all-apple` and `all-gpu`
  as broader aggregate profiles.

### Fixed
- **Audio catalog route HTTP status preservation**: `/v1/audio/voices` and
  `/v1/audio/speech/models` now preserve route-level `HTTPException` statuses
  for server-held credential auth failures and invalid/disallowed `base_url`
  overrides instead of wrapping them as `502` catalog failures.

## [2.13.10] - 2026-05-07

### Fixed
- **Task-only text generation selectors**: `generate(...)` and `agenerate(...)` calls with
  `output={"task": "text_generation"}` now normalize through the public output selector contract as
  `modality="text"` and follow the normal chat/text generation path instead of being treated as
  generated media or non-chat dispatch.

### Changed
- **Backlog completion**: moved the task-only text generation output-normalization proposal to
  completed with an implementation report, acceptance-criteria results, and validation notes.

## [2.13.9] - 2026-05-07

### Added
- **Public output selector contract for runtimes**: added `abstractcore.core.output_specs` so AbstractRuntime and other durable callers can identify and normalize `generate(..., output=...)` selectors without importing private provider helpers or maintaining a drift-prone mirror of AbstractCore dispatch semantics.
- **Output routing guardrail helpers**: exposed helpers for selector detection, output-spec normalization, generated-media detection, non-chat dispatch detection, runtime metadata stripping, and backend plugin kwargs extraction.
- **Selector contract tests**: added parity tests for string, dict, list, unsupported, alias-normalization, transcription, generated-media, non-chat-dispatch, and runtime-metadata cases.

### Changed
- **Provider selector delegation**: `BaseProvider._is_acore_output_request(...)`, `_normalize_output_spec(...)`, `_normalize_output_specs(...)`, and `_output_plugin_kwargs(...)` now delegate to the public Core helper module while preserving existing behavior and compatibility quirks, including the current string-vs-dict `"audio"` selector behavior.
- **Backlog completion**: moved the public output selector proposal to completed with an implementation report and validation notes.

## [2.13.8] - 2026-05-07

### Added
- **Unified generated media output**: `generate(..., output=...)` now supports a narrow opt-in multimodal path over optional capability plugins. `output="image"` routes to AbstractVision image generation/edit, while `output="voice"` routes to AbstractVoice TTS or voice clone/register depending on whether audio media is supplied. Text-only `generate(...)` remains unchanged.
- **Multimodal result types**: added `MultimodalGenerateResponse`, `GeneratedItem`, and `GeneratedResource` so generated binary artifacts and reusable resources such as cloned voices have separate, inspectable result shapes.
- **Unified output tests**: added fake-plugin coverage for image generation, image edit, TTS, voice clone/register, transcription, multi-output text chaining, streaming rejection, and provider-kwarg backward compatibility.

### Changed
- **Plugin compatibility floors**: optional voice/audio extras now require `abstractvoice>=0.9.0`; optional vision extras now require `abstractvision>=0.3.1`.
- **Media input normalization**: media dicts now accept the public `{"type": "...", "path": "...", "role": "..."}` shape and preserve roles for output routing.
- **Async generated media parity**: `agenerate(..., output=...)` now uses the same central multimodal dispatcher as sync generation instead of bypassing optional voice/vision plugins in native async providers.
- **Generated media routing hardening**: task-only output specs now infer their modality, masked image edits infer image-to-image correctly, empty `output=[]` remains a provider kwarg, and ambiguous audio+voice clone requests are rejected.
- **AbstractVoice clone compatibility**: the library clone path can reuse AbstractVoice's `VoiceManager` clone methods when the capability shim exposes TTS/STT but not a direct `clone(...)` method.
- **Generated artifact metadata**: output items now record backend/provider identity when available, forward TTS backend kwargs, decode base64 `MediaContent` payloads for plugin calls, and store returned raw bytes through `artifact_store` when provided.
- **Server media wiring**: synchronous image generation/edit routes and local/plugin audio speech, transcription, and voice-clone routes now reuse the same `generate(..., output=...)` dispatcher while preserving their OpenAI-compatible HTTP contracts.
- **Server documentation**: documented tested curl examples for image generation, image edit, TTS, STT, and image analysis, and moved the unified multimodal generation backlog item to completed with a completion report.

## [2.13.7] - 2026-05-07

### Fixed
- **GHCR image packaging**: corrects the 2.13.6 image release path by installing the exact PyPI release wheel by direct URL from PyPI metadata, avoiding PyPI simple-index propagation lag during release builds.
- **Docker image scope**: the published server image remains a lightweight remote/server gateway with `abstractcore[server,remote,media,tokens,compression]`. AbstractVoice and AbstractVision local plugin runtimes remain optional custom-image installs because their current packages pull large native inference stacks; remote OpenAI-compatible audio and image routes still work in the default image.
- **Docker configuration docs**: server-image examples now show explicit secret values in `.env` files instead of shell interpolation that `docker run --env-file` would treat literally.

## [2.13.6] - 2026-05-07

### Added
- **Provider/model image routing for local and remote vision**: `/v1/images/generations` and `/v1/images/edits` use provider/model ids for explicit routing. Local models use `diffusers/default`, `diffusers/<huggingface-repo>`, or `sdcpp/default`; remote OpenAI-compatible image endpoints use `openai-compatible/<model>` with a configured base URL. AbstractCore no longer hardcodes a local image model as its default.
- **AbstractVision environment compatibility**: server image endpoints now understand `ABSTRACTVISION_*` configuration aliases in addition to `ABSTRACTCORE_VISION_*`, making AbstractCore Server and direct AbstractVision plugin setups easier to share.
- **Vision route regression coverage**: added tests for OpenAI-compatible image proxy success, image edit proxy success, provider/model local Diffusers routing, rejection of removed local/default aliases, and the packaging split between lightweight server installs and optional local vision runtimes.
- **Voice/audio plugin extras**: added `abstractcore[voice]` and `abstractcore[audio]` as lightweight aliases for installing the compatible `abstractvoice` plugin path without making the default or server extras heavier.
- **OpenAI-compatible voice cloning route**: `/v1/voice/clone` can forward to AbstractVoice-compatible/OpenAI-compatible voice-clone endpoints with provider/model routing and loopback-safe `base_url` overrides, while preserving local AbstractVoice fallback when configured.
- **Server image plugin coverage**: the GHCR server image now installs `abstractcore[server,remote,media,tokens,compression,voice,vision]` so AbstractVoice and AbstractVision plugin entry points are available by default for remote/OpenAI-compatible voice and vision capability paths.

### Changed
- **Cleaner image generation contract**: omitted `model` now selects the configured AbstractVision/OpenAI-compatible image default only when the server environment provides one. Explicit image models must use provider/model routing such as `diffusers/default`, `sdcpp/default`, or `openai-compatible/<model>`. The JSON generation schema documents `width`/`height` instead of OpenAI's legacy `size`; legacy `size` is still accepted and translated for compatibility.
- **Server endpoint documentation pass**: expanded the server docs with a complete endpoint map, parameter tables for image/audio/embedding/model-discovery routes, provider-specific chat guidance, local vision model/job helper docs, and prompt-cache control-plane docs; Swagger now groups core routes under explicit tags instead of the default bucket.
- **Safer local vision downloads**: local Diffusers server generation is cache-only by default, matching AbstractVision 0.2.6. Set `ABSTRACTCORE_VISION_ALLOW_DOWNLOAD=1` or `ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1` only when runtime model downloads are intentional.
- **Plugin compatibility floors**: optional vision extras now require `abstractvision>=0.2.6`, and optional voice/audio extras require `abstractvoice>=0.8.5`. Server-local generation, direct `llm.vision` plugin calls, local/remote audio fallback, and voice-clone routing were rechecked against those latest plugin releases.

### Fixed
- **Swagger TTS preview reliability**: `/docs` now patches Swagger's audio preview for authenticated binary `POST` responses by converting generated audio to a browser `blob:` URL; `/v1/audio/speech` examples now prefer WAV and audio responses include inline filename headers, while preserving MP3 and other formats for API clients.
- **Strict image upstream compatibility**: OpenAI-compatible image proxy requests no longer forward local-only top-level fields such as `seed`, `steps`, `guidance_scale`, or `negative_prompt` by default; custom upstreams can still receive those fields through `extra` / `extra_json`.
- **Swagger audio response docs**: `/v1/audio/speech` now advertises binary `audio/*` responses in OpenAPI instead of documenting the successful response as JSON.
- **Swagger media examples and error docs**: OpenAPI now provides complete executable examples for image, audio, voice-clone, vision-job, prompt-cache, and model-load request bodies, and documents standard AbstractCore error responses so Swagger no longer labels common 4xx/5xx responses as undocumented.

## [2.13.5] - 2026-05-06

### Added
- **Local audio model alias**: `/v1/audio/speech` and `/v1/audio/transcriptions` now accept `model="abstractvoice/default"` for local `abstractvoice` plugin fallback, which makes OpenAI SDK-style clients usable without relying on an empty model string. The earlier `local/abstractvoice` spelling remains accepted as a backward-compatible alias.

### Documentation
- Clarified `abstractvoice` 0.8.4 compatibility: the base AbstractCore plugin path can install on Python 3.9, while Python 3.10+ remains recommended because optional/heavier engines such as OpenF5/F5-TTS, Chroma, and OmniVoice are Python 3.10+ paths.

## [2.13.4] - 2026-05-04

### Added
- **Remote embeddings in the OpenAI-compatible server**: `/v1/embeddings` now routes `openai/...`, `openrouter/...`, `portkey/...`, `openai-compatible/...`, and `lmstudio/...` models in addition to the existing local/native embedding providers. OpenAI-compatible fields such as `dimensions`, `encoding_format`, and `user` are forwarded where supported, and `base_url` can target loopback/local OpenAI-compatible embedding endpoints under the existing server allowlist policy.
- **Remote STT/TTS server routing**: `/v1/audio/transcriptions` and `/v1/audio/speech` now route to remote provider endpoints when `model` is supplied (`openai/...`, `openrouter/...`, `portkey/...`, `openai-compatible/...`) while preserving the existing `abstractvoice` capability-plugin fallback when `model` is omitted.
- **Dependency-light image proxy routes**: `/v1/images/generations` and `/v1/images/edits` can proxy to an OpenAI-compatible upstream without installing local Diffusers/stable-diffusion.cpp vision runtimes. Local image generation remains opt-in via `abstractcore[server,vision]`.
- **Swagger UI authentication support**: `/docs` now exposes an OpenAPI Bearer auth scheme so users can click `Authorize` and run authenticated requests directly from the browser. Docs/schema stay public by default so Swagger can load before auth; `ABSTRACTCORE_SERVER_PROTECT_DOCS=1` protects them for locked-down deployments.
- **GHCR server image release path**: the release workflow now publishes `ghcr.io/lpalbou/abstractcore-server:<version>` after PyPI publishing succeeds. The image is built from the PyPI package with `abstractcore[server,remote,media,tokens,compression]==<version>`.

### Changed
- **Server embedding errors are strict**: HTTP embedding requests now surface upstream/provider failures as errors instead of silently returning zero-vector fallbacks.
- **Server extra remains remote-friendly**: `abstractcore[server]` now installs the FastAPI server stack without pulling local image-generation runtimes; install `abstractcore[server,vision]` for local Diffusers/sdcpp image generation.
- **Server docs for deployment and remote modalities**: updated server documentation for remote embeddings, remote audio, provider-key handling, OpenAI-compatible local endpoints, and the PyPI-backed Docker image.

### Fixed
- **Remote embedding parameter forwarding**: server-backed embedding providers now receive requested dimensions so OpenAI-compatible providers can perform provider-native dimension reduction instead of only local truncation.

## [2.13.3] - 2026-05-04

### Added
- **Centralized server auth config**: `abstractcore --config` and direct config commands now cover the hardened HTTP server auth model. Users can persist the AbstractCore server master key, unauthenticated local/dev mode, `base_url` and URL-fetch allowlists, safe media root, local-file toggle, and default server bind host/port.

### Changed
- **Provider key config coverage**: centralized API-key storage now includes `openai-compatible` and `vllm` in addition to OpenAI, Anthropic, OpenRouter, Portkey, and Google. Persisted provider and server settings are injected into environment variables only when deployment env vars are absent.
- **Configuration wizard coverage**: the interactive wizard's HTTP server step now covers the full persisted server security surface, including URL-fetch allowlists, unsafe local-file toggles, and default bind host/port.

## [2.13.2] - 2026-05-03

### Added
- **Model registry refresh**: added capability entries and architecture detection for Gemma 4, Qwen3.6, Mistral Medium 3.5, Kimi K2.6, DeepSeek V4 Pro/Flash, NVIDIA Nemotron 3 Nano Omni, and IBM Granite 4.1 models.

### Changed
- **Package maturity metadata**: updated PyPI classifiers to `Development Status :: 5 - Production/Stable` and added Science/Research, Information Technology, and typed-package classifiers.
- **Qwen3.6 thinking controls**: Qwen3.6 now uses the same `enable_thinking` request handling path as Qwen3 and Qwen3.5 in local/OpenAI-compatible providers.

## [2.13.1] - 2026-05-03

### Added
- **Install extras for common deployment paths**: added `remote` as a lightweight hosted-SDK bundle (`openai` + `anthropic`) and explicit no-dependency extras for `openrouter`, `portkey`, and `openai-compatible` so installation commands are clearer and compose cleanly.
- **Automated release workflow**: pushing a `vX.Y.Z` tag now validates the version/changelog, runs tests, builds docs, builds and checks distributions, publishes to PyPI via Trusted Publishing, and creates a GitHub Release with notes from `CHANGELOG.md`.
- **GGUF streaming regression coverage**: added a focused unit test ensuring HuggingFace/GGUF streaming setup errors are returned as error responses with the original message.

### Changed
- **Version bumped to 2.13.1** for the install-quality and release-automation cleanup.
- **Structured native test runtime**: simplified `tests/structured/test_comprehensive_native.py` so normal runs use a fast fake-native handler regression test, local provider inference is gated behind `ABSTRACTCORE_RUN_LOCAL_PROVIDER_TESTS=1`, the three-level live matrix is opt-in with `ABSTRACTCORE_RUN_COMPREHENSIVE_NATIVE_STRUCTURED_TESTS=1`, and native structured skip output no longer prints huge local model inventories.
- **Install guidance**: README and docs now emphasize the lightweight core install, `abstractcore[remote]` for hosted SDKs, composable extras, `all-apple` for Apple Silicon local stacks, and `all-gpu` for NVIDIA/vLLM stacks. The legacy `all-non-mlx` extra remains available but is no longer promoted as a primary install path.
- **Product positioning**: README and comparison docs now present AbstractCore as an offline-capable, open-source-first provider layer that can run local, self-hosted, hosted, or hybrid deployments from the same `create_llm(...)` application code.
- **Comparison guide**: refreshed `docs/comparison.md` with a clearer AbstractCore vs LiteLLM/LangChain/LangGraph/LlamaIndex distinction, including offline/self-hosted/remote deployment posture and AbstractFramework ecosystem positioning.
- **Lint configuration**: updated Ruff settings to the current `[tool.ruff.lint]` / `[tool.ruff.lint.per-file-ignores]` layout.
- **Formatting baseline**: removed the full-repo W293 blank-line-with-whitespace noise so focused lint checks can be more meaningful.
- **System prompt alias compatibility**: provider `generate()`/`agenerate()` calls now accept `system=` as a warned alias for `system_prompt=`, prefer explicit `system_prompt=` when both are supplied, and remove the alias before provider-specific kwargs are dispatched.
- **Structured output system alias**: direct `StructuredOutputHandler.generate_structured()` calls now apply the same warned `system=` alias handling.
- **CI Python matrix**: GitHub CI now tests Python 3.9, 3.10, 3.11, 3.12, and 3.13; NumPy dependency markers allow NumPy 2.x on Python 3.13 while keeping the existing NumPy 1.x constraint on older supported Python versions.

### Fixed
- **Optional import hygiene**: provider/interface type-only media references now use `TYPE_CHECKING` so core/provider imports stay lightweight and do not pull optional media modules at runtime.
- **HuggingFace/GGUF streaming errors**: streaming setup failures now preserve the original exception text in the returned error chunk instead of closing over an exception variable that Python clears after the `except` block.
- **Glyph text renderer fallback**: PIL text-width fallback now uses the active font size when Pillow lacks `textbbox`/`textsize`.
- **Server auth/provider credential routing**: `ABSTRACTCORE_SERVER_API_KEY` now acts as the server master key for all configured providers, `X-AbstractCore-Provider-API-Key` overrides only the requested upstream provider, and `Authorization` is forwarded as a provider key only when server auth is not configured. Body/query `api_key` fields remain disabled and secret-bearing headers/URLs are redacted.
- **Server request hardening**: request-level `base_url` overrides now default to loopback or explicit allowlists, remote overrides cannot silently inherit server environment API keys, URL media fetches block non-public targets across redirects, and HTTP-request local media paths require an explicit safe root or unsafe opt-in.
- **Server URL allowlists**: URL-based allowlist entries now parse and compare scheme, exact host, effective port, and path-segment prefixes to prevent host-confusion and path-prefix bypasses.
- **CachedSession system alias safety**: prompt-cache key/KV modes now warn and strip per-call `system=` overrides in sync and async generation so cached session context cannot be silently desynced.
- **LM Studio unload for reasoning REPL**: `LMStudioProvider.unload_model()` now uses LM Studio's native REST unload endpoint and resolves model keys/variants to loaded instance IDs so `examples/reasoning/qwen_thinking_repl.py` can free LM Studio models via `:unload` (automatic unload-on-switch remains HuggingFace-only).
- **CI vs local provider test gating**: clarified and fixed the split between real implementation tests and GitHub CI. Most provider tests intentionally exercise real providers with real SDKs, API keys, local model servers, and model caches. GitHub CI does not have access to LLM provider credentials or local inference services, so credential/local-provider-dependent tests now skip in that environment instead of failing during provider construction, while still running normally in a configured local test environment.

### Documentation
- README badges now include GitHub Actions CI status and tested Python versions read from the CI matrix.
- Clarified tool calling defaults (pass-through) and removed misleading “tools executed” wording from the quick start.
- Documented `CachedSession` more consistently across core docs and `llms*.txt` (getting started, API map, sessions, structured output hybrid note).
- Updated install examples across README, getting started, prerequisites, FAQ, troubleshooting, media docs, app docs, and contributing guidance.


## [2.13.0] - 2026-05-02

### Added
- **Prompt caching sessions**: `CachedSession` selects the best prompt-cache strategy automatically (KV mode for MLX + HuggingFace transformers; otherwise stable `prompt_cache_key`).
- **File “boxes” for large contexts**: `CachedSession.attach_files()` extracts text from attached files and appends one immutable transcript “box” per file (reused via KV/prefix caches).
- **Prompt cache persistence + REPL demo**: providers expose `prompt_cache_save()` / `prompt_cache_load()` when supported (capability-gated); `examples/prompt_caching/prompt_cache_repl_demo.py` reports TTFT/TIFT + cache token counts.
- **HuggingFace transformers KV reuse**: cross-call KV caching (`past_key_values` / `DynamicCache`) keyed by `prompt_cache_key`, including the local control plane (`prepare_modules`/`fork`/`update`) and `.safetensors` save/load.
- **Memory blocs (persistent file ↔ bloc ↔ KV artifacts)**: `FileBlocStore` stores extracted text snapshots and optional per-(provider,model) KV artifacts; `generate_bloc_metadata_jsonld()` produces JSON-LD metadata using `abstractcore/assets/bloc-schema.jsonld`.
- **Reasoning/thinking controls**: `GenerateResponse.reasoning` property, thinking/tag stripping in streaming, and expanded `thinking_support` / `reasoning_levels` coverage in model capability assets.
- **Model registry expansion**: improved model/variant detection, new capability entries (incl. Gemma 4), and tooling to normalize vendor/model id variants.
- **Telegram tooling**: expanded Telegram Bot API tools + tests, and improved tool transcript handling in the OpenAI provider.

### Changed
- **Capability-driven parameter filtering**: providers enforce `unsupported_parameters` and `token_param_name` from `model_capabilities.json` (reduces model-name heuristics).
- **GGUF prompt caching**: stable-prefix control plane for supported chat formats (delta-only append/update to reduce prompt re-rendering for long sessions).
- **Prompt-cache REPL observability**: clearer TTFT/TIFT + throughput reporting and attach timing breakdown (extract vs cache work).

### Fixed
- **Reasoning model token parameter mapping**: consistent `max_completion_tokens` vs `max_tokens` handling via `token_param_name`.
- **MLX prompt cache persistence**: safetensors metadata is stringified to satisfy `mlx-lm`, and cache cloning handles newer cache layer variants.
- **GGUF prompt cache persistence**: NumPy 2.x compatibility fixes for metadata encoding.

### Documentation
- Updated docs for prompt caching and memory blocs.

## [2.12.0] - 2026-02-12

### Added
- **`--install` readiness check**: comprehensive check of all subsystems (default model, provider connectivity, embeddings model, vision fallback, STT/TTS models, ffmpeg, abstractvision, API keys). Reports ✅/⚠️/❌ for each area and offers to download/install missing models interactively. Use `--yes` (`-y`) to auto-accept all downloads for non-interactive environments (e.g. `abstractcore --install --yes`).
- **Embeddings: 7 providers supported** (was 3). `EmbeddingManager` now accepts `openai`, `openrouter`, `portkey`, and `openai-compatible` in addition to the existing `huggingface`, `ollama`, and `lmstudio`. Added `OpenAIProvider.embed()` method; gateway providers (`OpenRouterProvider`, `PortkeyProvider`) already inherit `embed()` from `OpenAICompatibleProvider`. All server/cloud providers return embeddings in OpenAI-compatible format.
- **Interactive config wizard (`--config`) — expanded to 7 steps**:
  - Step 1: now asks for **base URL** when the selected provider is a local server (ollama, lmstudio, vllm, openai-compatible). Shows the env var name, current value if set, default URL, and prints the `export` command for shell persistence.
  - Step 4 (NEW): **Audio strategy** — defaults to `auto` on Enter. Asks about `native_only` / `auto` / `speech_to_text` for audio attachment handling. Mentions `abstractvoice` dependency when needed.
  - Step 5 (NEW): **Video strategy** — defaults to `auto` on Enter. Asks about `native_only` / `auto` / `frames_caption` for video attachment handling. Mentions `ffmpeg` dependency when needed.
  - Step 6 (NEW): **Embeddings provider/model** — asks for embeddings configuration with examples across all 7 supported providers. Validates provider before saving.
  - Step 7: Console logging verbosity (renumbered from step 4).

### Changed
- Interactive config wizard now covers all major configuration areas (model, base URL, vision, API keys, audio, video, embeddings, logging). Previously only covered model, vision, API keys, and logging.
- **`--install` embeddings check**: now provider-aware — server-based providers (ollama, lmstudio, openai, openrouter, portkey, openai-compatible) check reachability or API key instead of trying to download via `sentence-transformers`. When `sentence-transformers` is missing, `--install` offers to `pip install "abstractcore[embeddings]"` and then download the model.

### Fixed
- **Audio strategy default changed from `native_only` to `auto`**: the `AudioConfig.strategy` default was `native_only`, which caused audio attachments to fail on text-only models unless the user explicitly configured it. Changed to `auto` (matching `VideoConfig.strategy` which was already `auto`). With `auto`, audio works seamlessly when `abstractvoice` is installed (STT fallback) and raises a clear error with install hints when it is not.
- **Config-persisted API keys now injected into environment**: API keys saved via `abstractcore --set-api-key` (or `--config`) were stored in `~/.abstractcore/config/abstractcore.json` but providers only read from `os.environ` (e.g. `OPENAI_API_KEY`). Added `_apply_api_keys_to_env()` to bridge config-persisted keys into the environment at config load time. Environment variables always take precedence (config keys are injected only when the env var is absent).
- **`--install` TTS/STT severity**: failed model downloads are now reported as `⚠️` (warning) instead of `❌` (critical) since TTS/STT are optional subsystems.
- **`--install` TTS/STT verification**: download results are now verified by re-checking the filesystem instead of trusting the subprocess exit code (some prefetch commands exit 0 even on failure).

## [2.11.9] - 2026-02-09

### Changed
- Documentation and internal improvements.

## [2.11.8] - 2026-02-08

### Added
- **Portkey provider**: OpenAI-compatible gateway with config-based routing (env: `PORTKEY_API_KEY`, `PORTKEY_CONFIG`; optional `PORTKEY_BASE_URL`).
- **Tests**: Portkey provider payload adaptation, reasoning model restrictions, explicit-None handling, and base URL validation.

### Changed
- **Portkey payload hygiene**: forward optional generation parameters only when explicitly set.
- **Token parameter mapping**: use `max_completion_tokens` for OpenAI reasoning families (gpt-5/o1); keep legacy `max_tokens` for other backends.
- **Reasoning model compatibility**: drop unsupported parameters (temperature/top_p/penalties) with structured logging.
- **Error diagnostics**: base URL validation and improved DNS/connectivity hints.
- **Server logging**: route Python warnings through structured logging; avoid raw stderr warnings at default ERROR verbosity.
- **Server UX**: print internal/external access URLs outside logging on startup.
- **OpenAPI schema**: normalize request examples to prevent `/openapi.json` validation failures.

### Fixed
- Config CLI: interactive vision fallback now accepts any provider/model and uses provider-agnostic guidance.
- Config CLI: interactive console logging default now uses ERROR to match package defaults.

### Documentation
- Portkey usage guidance added across core docs.
- Media docs: clarified vision fallback examples as provider-agnostic.
- Server docs: moved interactive API docs links to the top of the page.

## [2.11.6] - 2026-02-06

### Added
- Config CLI: video defaults (`--set-video-*`) and `--config` alias for interactive setup.

### Changed
- Faster CLI startup by lazily importing optional web parsing deps in `abstractcore.tools.common_tools`.
- Docs: clarified requirements and configuration for image/video/audio fallbacks (including `abstractcore --config`).


## [2.11.5] - 2026-02-06

### Changed
- STT fallback when abstractvoice is installed
- faster utils.cli with lazy loading of the providers

## [2.11.3] - 2026-02-04

### Changed
- Updated the timeout settings (abstractcore config 3600s)

## [2.11.2] - 2026-02-04

### Added
- **Skim tool benchmarks**: added `examples/tools/skim_tools_benchmark.py` to measure output footprint and latency for `skim_websearch`/`web_search` and `skim_url`/`fetch_url`.
- **Import-safety test**: added a test to ensure `import abstractcore` does not eagerly import optional deps (`requests`, `bs4`, `sentence_transformers`, `pymupdf*`, ...).

### Changed
- **Skim outputs stay compact**: `skim_websearch` now truncates long titles/snippets to keep tool outputs prompt-friendly by default.
- **Tool guidance for prompted models**: tool prompts now render short `when_to_use` hints for small tool sets and a few high-impact tools (edit/write/execute + web triage tools).
- **Tool examples**: globally-capped examples now include `skim_websearch`/`skim_url` earlier so models learn the token-efficient web triage workflow.
- **Native tool payload compatibility**: native tool schemas no longer include non-standard metadata keys (`tags`, `when_to_use`, `examples`) to avoid strict provider schema validation failures.
- **Docs accuracy**: clarified `fetch_url` behavior for PDFs/binaries and documented the recommended `skim_*` → `fetch_*` workflow in the docs entry points.

## [2.11.1] - 2026-02-04

### Added
- **Security policy**: added `SECURITY.md` with responsible disclosure guidance.
- **API overview doc**: added `docs/api.md` as a user-facing map of the public Python API.
- **FAQ**: added `docs/faq.md` and linked it from the docs entry points.
- **Events + logging docs**: added `docs/events.md` and `docs/structured-logging.md`.
- **Skim tools**: added `skim_url` (fast URL triage) and `skim_websearch` (compact/filtered search) to keep agent prompts smaller when you only need “what is this about?”.

### Changed
- **Install composition (default stays small)**: docs and packaging emphasize a lightweight core install, with heavy features enabled via explicit extras (`tools`, `media`, `embeddings`, `server`, provider SDKs).
- **Dependency compatibility**: relaxed `abstractcore[huggingface]` `transformers` upper bound to `<6` so it can co-install with `abstractcore[mlx]` (as `mlx-lm` currently pins `transformers==5.0.0rc*`).
- **Documentation polish**: refreshed wording and navigation for external users; ensured internal links/anchors resolve across docs.
- **Skim output footprint**: tuned `skim_url` defaults (smaller preview/headings) and made `skim_websearch` JSON compact so tool outputs are more token-efficient by default.
- **Web search URLs**: `web_search` now unwraps DuckDuckGo redirect URLs (more readable links; smaller tool outputs).

### Fixed
- **Docs accuracy**: aligned event fields and examples with the current codebase (events, telemetry, and usage data).
- **Optional imports**: made Telegram Bot API tools import-safe when `requests` is not installed (returns a clear `abstractcore[tools]` install hint when used).
- **HTML extraction edge cases**: improved main-content selection/pruning so `fetch_url`/`skim_url` previews don’t get wiped by over-aggressive boilerplate removal on some pages.

## [2.11.0] - 2026-01-28

### Added
- **MLX throughput benchmarking**: `examples/performance/mlx_concurrency_benchmark.py` to sweep concurrency with continuous batching (`mlx-lm`) and generate summary CSVs + PNG plots.

### Changed
- **MLX install extras**: refreshed/clarified `mlx` + `mlx-bench` optional dependencies for Apple Silicon throughput benchmarking.

### Fixed
- **Embedding model detection**: treat `model_type: "embedding"` as the canonical signal; add `nomic-embed-text-v1.5` (incl. LMStudio alias `text-embedding-nomic-embed-text-v1.5@q6_k`) to `assets/model_capabilities.json`.
- **MLX model discovery**: `MLXProvider.list_available_models()` now also scans LM Studio's local cache (`~/.lmstudio/models`) (including `lmstudio-community/*` and `mlx-community/*`) and loads from those local directories when present.
- **GPT-OSS (Harmony) on MLX**: improved prompt formatting (prefers tokenizer chat templates), extracts Harmony transcripts into clean `content` (stores reasoning in `metadata.reasoning`), and propagates correct `finish_reason` (`stop`/`length`) for truncation handling.

### Documentation
- **Concurrency guide**: added MLX concurrency benchmarking notes and tracked benchmark plots/CSVs under `docs/assets/` so docs don't depend on the ignored `test_results/` folder.

## [2.10.1] - 2026-01-11

### Fixed
- **Config CLI parity**: implemented missing `ConfigurationManager` methods used by `abstractcore` config commands (streaming defaults, embeddings config, cache dirs, logging controls, vision fallback chain).
- **OpenAI-compatible auth**: `openai-compatible` provider now reads `OPENAI_COMPATIBLE_API_KEY` when set.
- **CLI provider selection**: `abstractcore.utils.cli` now exposes `openrouter`, `openai-compatible`, and `vllm` in `--provider` choices (and updates usage examples).
- **CLI token controls**: `abstractcore.utils.cli` now supports `--max-output-tokens` and interactive `/max-tokens` + `/max-output-tokens`.

### Documentation
- Updated provider/config/CLI/server docs to reflect OpenAI-compatible consolidation, OpenRouter usage, current Claude model naming, and `base_url` usage for OpenAI-compatible endpoints.

## [2.10.0] - 2026-01-10

### Added
- **OpenRouter provider**: `create_llm("openrouter", ...)` via the OpenAI-compatible API (`https://openrouter.ai/api/v1`), with config support for `OPENROUTER_API_KEY`.

### Changed
- **OpenAI-compatible consolidation**: refactored `OpenAICompatibleProvider` into the shared implementation and made `LMStudioProvider` / `VLLMProvider` thin subclasses.
- **Config**: added `api_keys.openrouter` support and wiring for `abstractcore --set-api-key openrouter ...`.
- **Defaults**: updated Anthropic default model to `claude-haiku-4-5`.

### Fixed
- **Test stability**: live-network and local-server provider tests are consistently opt-in via env flags; tracing tests no longer require a running Ollama server.
- **Media validation**: `AnthropicMediaHandler.validate_media_for_model()` now relies on centralized vision capability detection for newer Claude naming (e.g. `claude-haiku-4-5`).

## [2.9.1] - 2026-01-07

### Fixed
- **Packaging / installability**: `pip install abstractcore` now includes `beautifulsoup4` so `import abstractcore` does not fail due to `ModuleNotFoundError: bs4`.

## [2.9.0] - 2025-01-06

### Added

- **MCP (Model Context Protocol) Integration**: First-class support for MCP servers
  - New `abstractcore.mcp` package with HTTP and stdio client implementations
  - `McpClient` for HTTP-based MCP servers with session management
  - `McpStdioClient` for local stdio-based MCP server processes
  - `McpToolSource` for automatic tool discovery and schema normalization
  - Tool namespacing (`mcp:server_name:tool_name`) to prevent collisions
  - Comprehensive test coverage for MCP integration

- **Model Support**: Added 5 new models to capabilities database
  - `claude-haiku-4-5`: Claude Haiku 4.5 with 64K max output, 200K context
  - `claude-opus-4-5`: Claude Opus 4.5 with 64K max output, 200K context
  - `glm-4.7`: GLM-4.7 358B MoE with enhanced coding and reasoning (32K output, 128K context)
  - `minimax-m2.1`: MiniMax M2.1 229B MoE optimized for coding (128K output, 200K context)
  - `nemotron-3-nano-30b-a3b`: NVIDIA Nemotron 30B hybrid MoE (23 Mamba-2 + 6 Attention layers, 256K context)

- **Architecture Support**: Added `nemotron_hybrid_moe` architecture in `architecture_formats.json` for hybrid Mamba-2/Attention models

- **Model Name Resolution**: Enhanced architecture detection to strip provider prefixes (`nvidia`, `azure`, `bedrock`, `fireworks`, `gemini`, `google`, `groq`, `together`, etc.) from model names for capability lookups (e.g., `lmstudio/qwen/qwen3-next-80b` → `qwen3-next-80b`)

- **Tools Infrastructure**:
  - Filesystem ignore policy (`abstractcore.tools.abstractignore`) with `.abstractignore` support and default patterns for `*.d/` runtime directories
  - Argument canonicalization (`arg_canonicalizer.py`) for flexible parameter naming (e.g., `file_path`/`filepath`/`path`)
  - JSON-ish parser (`abstractcore.utils.jsonish`) for robust LLM-generated JSON parsing
  - Tool schema now includes `required_args` field in `ToolDefinition.to_dict()`

- **Documentation**:
  - GLM-4.6V tool format troubleshooting guide (`docs/misc/glm-4.6v-tool-format-inconsistency.md`)
  - Enhanced `docs/tool-calling.md` with best practices
  - Backlog organization with `docs/backlog/README.md` and completed items moved to subdirectory

### Changed

- **Tool Output Format** (Breaking): Core tools now return structured JSON
  - `execute_command`: Returns `{success, return_code, stdout, stderr, rendered}` dict
  - `fetch_url`: Returns `{rendered, raw_text, normalized_text, ...}` dict
  - Maintains `rendered` field for human-readable output
  - Tool Registry supports structured failure reporting

- **Provider Enhancements**:
  - `max_tokens` parameter (if provided without `max_output_tokens`) is automatically mapped to `max_output_tokens` for backward compatibility with callers using legacy terminology. Within AbstractCore, `max_output_tokens` remains the first-class citizen alongside `max_input_tokens` and `max_tokens` (context window)
  - Centralized timeout configuration from `abstractcore/config`
  - Server endpoint `/v1/chat/completions` accepts `timeout_s` request field
  - Refactored tool prompt handling for better model-specific format support
  - Enhanced performance tracking with detailed timing metrics

- **File Operations**:
  - `read_file` max lines increased from 600 to 1000
  - `list_files` now includes directories and uses relative paths
  - `edit_file` enhanced with idempotent insertion behavior, better error messages, diff observability

### Fixed

- **Provider Fixes**:
  - **Anthropic**: Unknown `claude*` models default to native tool calling; `claude-haiku-4-5` and `claude-opus-4-5` properly recognized; `role="tool"` messages converted to `tool_result` content blocks
  - **OpenAI-Compatible**: Fixed tool call normalization for wrapped tool names (e.g., `"{function-name: write_file}"`)
  - **Ollama**: Added `metadata._provider_request` for provider-wire observability
  - **VLLM**: Enhanced tool call handling
  - **LMStudio**: Improved timeout handling
  - **All**: Normalized timeout errors, enhanced metadata handling, better architecture detection

- **Tool Fixes**:
  - **Web Search**: Prefer `ddgs` with fallback to `duckduckgo_search`; bounded retries with query cleaning; region fallback; relevance scoring
  - **File Operations**: `write_file` now requires `content` parameter; `edit_file` improved diagnostics; enhanced `search_files` and `read_file` context handling
  - **Code Analysis**: Enhanced `analyze_code` documentation

- **Tool Calling Infrastructure**:
  - Parser handles doubled tags, broken closing tags, unescaped control characters
  - Bracket prefix support for alternative formats
  - Better Nemotron XMLish format handling
  - Wrapped tool name mapping in `BaseProvider`
  - Enhanced tag rewriting and normalization

- **Model Capabilities**:
  - Caching for default capabilities warnings (reduces log noise)
  - Updated multiple models to "native" tool support (including `qwen3-next-80b-a3b`)
  - Proper max output token clamping with better error messages

- **Testing**: Added 30+ new test files for MCP, tool calling, providers, filesystem policy, streaming, and packaging

### Migration Notes

- **Tool Outputs**: Update code parsing `execute_command` or `fetch_url` outputs to handle dicts with `rendered` field
- **File Operations**: Explicitly provide `content` parameter to `write_file` (use `content=""` for empty files)
- **Claude Models**: Review tool support settings for Claude 4.5 models (now default to native)

### Statistics

- **43 commits** improving tools, providers, MCP integration, and infrastructure
- **120 files changed**: 8,738 insertions, 12,472 deletions
- **5 new models** added to capabilities database (135 total models)
- **30+ new test files** for comprehensive coverage
- **21,385 total lines changed** across the codebase

## [2.8.1 - 2025-12-21

### Added
Add workflow event types: Introduce new event types for workflow progress tracking

- Added EVENT_TYPE constants for workflow steps: WORKFLOW_STEP_STARTED, WORKFLOW_STEP_COMPLETED, WORKFLOW_STEP_WAITING, and WORKFLOW_STEP_FAILED.
- Enhances event tracking capabilities for durable execution processes.



## [2.8.0] - 2025-12-18

### Added
- **Model Support**: Added 15+ new models including GLM-4.6V, Qwen3-VL series, Devstral, GPT-OSS, MiniMax-M2, and Granite-4.0-H
  - Vision models with enhanced OCR (32 languages) and visual agent capabilities
  - MoE models with detailed expert configurations and quantization specs
  - Coding models optimized for agentic workflows
- **Architecture Support**: Added 8 new architectures (glm4v_moe, mistral3, ministral3, granitemoehybrid, gpt_oss, qwen3_vl, qwen3_vl_moe, minimax_m2, harmony)
- **Compression Modes**: Added `CompressionMode` enum for chat history summarization (LIGHT/STANDARD/HEAVY)
- **Trace Metadata**: Added HTTP header extraction for distributed tracing support
- **Token Budget Control**: `BasicSummarizer` now supports AUTO mode for token management
  - `max_tokens=-1` (AUTO): Uses model's full context window capability
  - `max_tokens=N`: Hard limit for deployment constraints (GPU/RAM)
  - Same logic applies to `max_output_tokens`
  - CLI supports `--max-tokens auto` or specific values

### Enhanced
- **Tool Call Parsing**: Improved robustness with sanitization for malformed LLM output
  - Handles doubled tags, broken closing tags, and unescaped control characters
  - String-aware JSON escaping preserves structural whitespace
- **Summarization**: Smart token budget management prevents OOM while optimizing performance
  - AUTO mode uses model's full capability
  - Hard limits respect deployment constraints (GPU memory)
  - Reduces API calls on large-context models (up to 12x improvement)
  - Fallback parsing when structured output fails
- **File Editing**: Added flexible whitespace matching and unified diff support to `edit_file`
  - Matches patterns ignoring indentation differences
  - Preserves file's original indentation style
- **Error Handling**: Added fallback strategies throughout for improved reliability

### Fixed
- **Async Trace Capture**: Improved reliability of trace capture in `agenerate()` for async LLM calls

### Technical Details
- All changes maintain backward compatibility
- Default changed to `max_tokens=-1` (AUTO) for optimal performance
- Token limits prevent OOM in memory-constrained environments
- Added deprecation warnings for `execute_tools` parameter

## [2.6.7] - 2025-12-13

### Fixed
- Made PIL/Pillow a required core dependency
  - Providers need media handling, so PIL cannot be optional
  - Fixes import errors when using abstractcore without explicit media installation
  - Modified files: `pyproject.toml`, `abstractcore/media/utils/image_scaler.py`, `abstractcore/utils/vlm_token_calculator.py`

## [2.6.6] - 2025-12-13

### Fixed
- Fixed `NameError: name 'Image' is not defined` when importing tools module without PIL/Pillow installed
  - `image_scaler.py` used PIL types in annotations but imported conditionally, causing NameError instead of ImportError
  - Changed to direct imports with clear error messages
  - Core functionality (`tools`, `create_llm`) now works without PIL installed
  - Modified files: `abstractcore/media/utils/image_scaler.py`, `abstractcore/utils/vlm_token_calculator.py`

- Fixed `compression` installation group to depend on `media` (includes Pillow)

- Added missing installation groups: `all-non-mlx`, `all-providers-non-mlx`, `local-providers-non-mlx`

## [2.6.5] - 2025-12-10

### Added
- **Dynamic Base URL Support for Server Endpoint**: POST parameter for runtime base_url configuration
  - **New Parameter**: `base_url` field in `/v1/chat/completions` request body
  - **Use Case**: Connect to custom OpenAI-compatible endpoints without environment variables
  - **Example**: `{"model": "openai-compatible/model-name", "base_url": "http://localhost:1234/v1", ...}`
  - **Integration**: Works with openai-compatible provider and any provider supporting base_url
  - **Logging**: Custom base URLs logged with 🔗 emoji for easy debugging
  - **Priority**: POST parameter > environment variable > provider default
  - **Zero Breaking Changes**: Optional parameter, existing code unchanged

### Fixed
- **OpenAI-Compatible Provider Model Listing**: Fixed `/v1/models?provider=openai-compatible` endpoint
  - **Solution**: Skip model validation when model == "default" (registry placeholder)
  - **Impact**: `/v1/models` endpoint now correctly lists all 27 models from LMStudio/llama.cpp servers
  - **Verified**: Works with environment variable (`OPENAI_COMPATIBLE_BASE_URL`) configuration
  - **Model Prefix**: All models returned with correct `openai-compatible/` prefix

### Enhanced
- **Provider Registry**: Added openai-compatible to instance-based model listing
  - **Previous**: Attempted static method call, failed with openai-compatible
  - **Fixed**: Added "openai-compatible" to instance-based providers list alongside ollama, lmstudio, anthropic
  - **Benefit**: Proper model discovery with base_url injection from environment variables

### Technical Details
- **Files Modified**:
  - `abstractcore/server/app.py` (added base_url field to ChatCompletionRequest, ~18 lines)
  - `abstractcore/providers/openai_compatible_provider.py` (skip validation for "default" model, ~3 lines)
  - `abstractcore/providers/registry.py` (added openai-compatible to instance providers, 1 line)
  - `abstractcore/utils/version.py` (version bump to 2.6.5)
- **Architecture**: Clean parameter injection pattern, minimal code changes
- **Testing**: Validated with LMStudio server on localhost:1234 (qwen/qwen3-next-80b model)

### Usage Examples
```bash
# POST with dynamic base_url parameter (NEW in v2.6.5)
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai-compatible/qwen/qwen3-next-80b",
    "messages": [{"role": "user", "content": "Hello"}],
    "base_url": "http://localhost:1234/v1"
  }'

# List models with environment variable (FIXED in v2.6.5)
export OPENAI_COMPATIBLE_BASE_URL="http://localhost:1234/v1"
curl http://localhost:8080/v1/models?provider=openai-compatible
# Returns all 27 models with openai-compatible/ prefix
```

## [2.6.4] - 2025-12-10

### Added
- **vLLM Provider**: Dedicated provider for high-throughput GPU inference on NVIDIA CUDA hardware
  - **Native vLLM Features**: Exposes guided decoding, Multi-LoRA, and beam search capabilities
  - **Guided Decoding**: `guided_regex`, `guided_json`, `guided_grammar` parameters for 100% syntax-safe code generation
  - **Multi-LoRA Support**: `load_adapter()`, `unload_adapter()`, `list_adapters()` for dynamic adapter management
  - **Beam Search**: `best_of`, `use_beam_search` parameters for higher accuracy on complex tasks
  - **Full Async Support**: Native async implementation with lazy-loaded httpx.AsyncClient
  - **OpenAI-Compatible**: Uses `/v1/chat/completions` endpoint while exposing vLLM extensions via `extra_body`
  - **Shared Cache**: Automatically shares HuggingFace cache with HF/MLX providers via `HF_HOME`
  - **Environment Variables**: `VLLM_BASE_URL` (default: `http://localhost:8000/v1`), `VLLM_API_KEY` (optional)
  - **Default Model**: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (or use Qwen2.5-Coder-7B-Instruct for testing)
  - **Registry Integration**: Listed in `get_all_providers_status()` alongside other 6 providers
  - **Implementation**: 823 lines of provider code, 371 lines of tests, comprehensive GPU testing guide
  - **Use Cases**: Production GPU deployments, multi-GPU tensor parallelism, specialized AI agents with LoRA adapters

- **OpenAI-Compatible Generic Provider**: Universal provider for any OpenAI-compatible API endpoint
  - **Maximum Compatibility**: Works with llama.cpp, text-generation-webui, LocalAI, FastChat, Aphrodite, SGLang, proxies
  - **Optional Authentication**: API key support (optional, many local servers don't require it)
  - **Feature Parity**: Chat completions, streaming, async, embeddings, structured output, prompted tools
  - **Environment Variables**: `OPENAI_COMPATIBLE_BASE_URL` (default: `http://localhost:8080/v1`), `OPENAI_COMPATIBLE_API_KEY` (optional)
  - **Default Model**: `"default"` (server-dependent)
  - **8 Providers Total**: Completes provider ecosystem alongside OpenAI, Anthropic, Ollama, LMStudio, MLX, HuggingFace, vLLM
  - **Implementation**: 764 lines of provider code, 328 lines of tests
  - **Architecture**: Inherits from BaseProvider, uses httpx for HTTP communication
  - **Use Cases**: llama.cpp local servers, text-generation-webui deployments, OpenAI-compatible proxies, custom endpoints
  - **Future Enhancement**: Planned refactoring to create base class for vLLM/LMStudio to reduce code duplication (see `docs/backlog/`)

### Documentation
- **Hardware Requirements**: Updated README.md and docs/prerequisites.md with hardware compatibility warnings
  - Added "Hardware" column to provider table (MLX: Apple Silicon only, vLLM: NVIDIA CUDA only)
  - Clear installation guidance per hardware platform
- **Multi-GPU Setup**: Complete guide for tensor parallelism on 4x NVIDIA L4 GPUs
  - Startup commands for single GPU, multi-GPU, production with LoRA
  - Key parameters documentation (`--tensor-parallel-size`, `--gpu-memory-utilization`, `--max-num-seqs`)
  - OOM troubleshooting based on real deployment experience
- **Testing Infrastructure**: GPU test scripts for quick verification and comprehensive integration testing
  - `test-repl-gpu.py`: Interactive REPL for direct vLLM provider testing
  - `test-gpu.py`: Full stack test with AbstractCore server + curl examples
  - FastDoc UI available at `http://localhost:8080/docs` when server running

### Deployment Experience
- Validated on **4x NVIDIA L4 GPUs** (23GB VRAM each, Scaleway Paris)
- Successfully resolved multi-GPU tensor parallelism requirements
- Fixed sampler warm-up OOM by reducing `--max-num-seqs` from 256 to 128
- Documented Triton kernel compilation issues with MoE models (recommend 7B models for reliability)

### Technical Details
- **Files Created**:
  - `abstractcore/providers/vllm_provider.py` (823 lines)
  - `abstractcore/providers/openai_compatible_provider.py` (764 lines)
  - `tests/providers/test_vllm_provider.py` (371 lines)
  - `tests/providers/test_openai_compatible_provider.py` (328 lines)
- **Files Modified**:
  - `abstractcore/providers/registry.py` (added 2 provider registrations)
  - `abstractcore/providers/__init__.py` (exported 2 new providers)
  - `README.md` (hardware requirements)
  - `docs/prerequisites.md` (multi-GPU setup guide)
- **Architecture**: Both providers inherit from BaseProvider (not OpenAIProvider) for clean httpx implementation
- **Pattern**: vLLM uses `extra_body` for vLLM-specific params; OpenAI-compatible is pure OpenAI-compatible
- **Branch**: `vllm-provider` (pending merge to main)

## [2.6.3] - 2025-12-10

### Changed
- **More Stringent Assessment Scoring**: BasicJudge now applies rigorous, context-aware scoring to prevent grade inflation (2025-12-10)
  - **Anti-Grade-Inflation**: Explicit guidance to avoid defaulting to high scores (3-4) for adequate work
  - **Context-Aware Criteria**: Scores criteria based on task type (e.g., innovation=1-2 for routine calculations, not 3)
  - **Task-Appropriate Expectations**: Different rubrics for routine tasks vs creative work vs complex problem-solving
  - **New Evaluation Step**: "Assess if each criterion meaningfully applies to this task (if not, score 1-2)"
  - **Impact**: More accurate and fair assessments that distinguish between routine competence and genuine excellence
  - **Example**: Basic arithmetic now correctly scores innovation=1-2 (routine formula), not 3 (adequate innovation)
  - **Zero Breaking Changes**: Assessment API unchanged, only internal scoring logic improved

### Added
- **Complete Score Visibility**: `session.generate_assessment()` now returns all predefined criterion scores in structured format
  - **New Field**: `scores` dict containing clarity, simplicity, actionability, soundness, innovation, effectiveness, relevance, completeness, coherence
  - **Before**: Only overall_score, custom_scores, and text feedback visible
  - **After**: Full transparency with individual scores for both predefined and custom criteria
  - **Impact**: Users can now see exactly how each criterion was scored, not just overall and custom scores
  - **Backward Compatible**: New `scores` field added to assessment result without breaking existing code

### Technical Details
- **Files Modified**: `abstractcore/processing/basic_judge.py` (scoring principles), `abstractcore/core/session.py` (score extraction)
- **Prompt Enhancement**: Added "SCORING PRINCIPLES - CRITICAL" section with 6 explicit guidelines
- **Implementation**: ~15 lines added to scoring rubric, ~10 lines to session assessment storage

## [2.6.2] - 2025-12-01

### Added
- **Programmatic Provider Configuration**: Runtime configuration API for provider settings without environment variables (2025-12-01)
  - **Simple API**: `configure_provider()`, `get_provider_config()`, `clear_provider_config()` functions
  - **Runtime Configuration**: Set provider base URLs and other settings programmatically
  - **Automatic Application**: All future `create_llm()` calls automatically use configured settings
  - **Provider Discovery**: `get_all_providers_with_models()` automatically uses runtime configuration
  - **Use Cases**:
    - Web UI settings pages: Configure providers through user interfaces
    - Docker startup scripts: Read from custom env vars and configure programmatically
    - Integration testing: Set mock server URLs without environment variables
    - Multi-tenant deployments: Configure different base URLs per tenant
  - **Priority System**: Constructor parameter > Runtime configuration > Environment variable > Default value
  - **Implementation**: ~65 lines across 3 files (config/manager.py, config/__init__.py, providers/registry.py)
  - **Testing**: 9/9 tests passing with real implementations (no mocking)
  - **Zero Breaking Changes**: Optional runtime configuration, all existing code works unchanged
  - **Feature Request**: Extension of Digital Article team's base URL configuration request

### Documentation
- **README.md**: Added Programmatic Configuration section with use cases and priority system
- **llms.txt**: Added feature line for v2.6.2
- **llms-full.txt**: Added comprehensive section with Web UI, Docker, testing, and multi-tenant examples
- **FEATURE_REQUEST_RESPONSE_ENV_VARS.md**: Updated with programmatic API examples

### Technical Details
- **Architecture**: Runtime-only (in-memory), not persisted to config JSON file
- **Injection Point**: `ProviderRegistry.create_provider_instance()` merges runtime config into kwargs
- **Pattern**: `merged_kwargs = {**runtime_config, **kwargs}` ensures user kwargs take precedence
- **Backward Compatibility**: All 6 providers work automatically via registry injection
- **Test Coverage**: Unit tests for config methods, provider creation, precedence, and registry integration

## [2.6.1] - 2025-12-01

### Added
- **Environment Variable Support for Provider Base URLs**: Ollama and LMStudio providers now respect environment variables for custom base URLs (2025-12-01)
  - **Ollama Provider**: Supports `OLLAMA_BASE_URL` and `OLLAMA_HOST` environment variables
  - **LMStudio Provider**: Supports `LMSTUDIO_BASE_URL` environment variable
  - **Provider Discovery**: `get_all_providers_with_models()` automatically respects environment variables when checking provider availability
  - **Use Cases**:
    - Remote Ollama servers (e.g., GPU server on `http://192.168.1.100:11434`)
    - Docker/Kubernetes deployments with custom networking
    - Non-standard ports for multi-instance deployments (e.g., `:11435`, `:1235`)
    - Accurate provider availability detection in distributed environments
  - **Priority System**: Programmatic `base_url` parameter > Environment variable > Default value
  - **Implementation**: ~30 lines across 2 providers, follows existing OpenAI/Anthropic pattern
  - **Testing**: 12/12 tests passing with real implementations (no mocking)
  - **Zero Breaking Changes**: Optional environment variables, defaults unchanged, fully backward compatible
  - **Feature Request**: Submitted by Digital Article team for computational notebook deployment

### Documentation
- **README.md**: Added Environment Variables section with examples for all providers
- **llms.txt**: Added feature line for v2.6.1
- **llms-full.txt**: Added comprehensive Environment Variables section with use cases and code examples

### Technical Details
- **Architecture**: Consistent with OpenAI/Anthropic providers (implemented in v2.6.0)
- **Pattern**: `base_url or os.getenv("PROVIDER_BASE_URL") or default_value`
- **Providers Updated**: `ollama_provider.py`, `lmstudio_provider.py`
- **Test Coverage**: Unit tests for env var reading, precedence, defaults, and integration with provider registry

## [2.6.0] - 2025-12-01

### Added
- **Model Download API**: Provider-agnostic async model download with progress reporting (2025-12-01)
  - **Top-Level Function**: `from abstractcore import download_model` - simple, discoverable API
  - **Async Progress Reporting**: Real-time status updates via async generator pattern
  - **Provider Support**:
    - ✅ **Ollama**: Full progress with percent and bytes via `/api/pull` streaming NDJSON
    - ✅ **HuggingFace**: Start/complete messages via `huggingface_hub.snapshot_download`
    - ✅ **MLX**: Same as HuggingFace (uses HF Hub internally)
  - **Progress Information**: `DownloadProgress` dataclass with status, message, percent, downloaded_bytes, total_bytes
  - **Error Handling**: Clear error messages for connection failures, missing models, and gated repositories
  - **Use Cases**: Docker deployments, automated setup, web UIs with SSE streaming, batch downloads
  - **Implementation**: ~240 lines in `abstractcore/download.py`, 11/11 tests passing with real implementations
  - **Zero Breaking Changes**: New functionality only, fully backward compatible

- **Custom Base URL Support**: Configure custom API endpoints for OpenAI and Anthropic providers (2025-12-01)
  - **OpenAI Provider**: `base_url` parameter + `OPENAI_BASE_URL` environment variable
  - **Anthropic Provider**: `base_url` parameter + `ANTHROPIC_BASE_URL` environment variable
  - **Use Cases**:
    - OpenAI-compatible proxies (Portkey, etc.) for observability, caching, cost management
    - Local OpenAI-compatible servers
    - Enterprise gateways for security and compliance
    - Custom endpoints for testing and development
  - **Configuration Methods**: Programmatic parameter (recommended) or environment variables
  - **Implementation**: ~30 lines across 2 providers, follows Ollama/LMStudio pattern
  - **Testing**: 8/10 tests passing, 2 appropriately skipped (OpenAI model validation with test keys)
  - **Zero Breaking Changes**: Optional parameter with None default, fully backward compatible
  - **Note**: Azure OpenAI NOT supported (requires AzureOpenAI SDK class)

- **Production-Ready Native Async Support**: Complete async/await implementation with validated 6-7.5x performance improvement (2025-11-30)
  - **Native Async Providers**: Ollama, LMStudio, OpenAI, Anthropic now use native async clients (httpx.AsyncClient, AsyncOpenAI, AsyncAnthropic)
  - **Performance Validated**:
    - Ollama: 7.5x faster for concurrent requests
    - LMStudio: 6.5x faster for concurrent requests
    - OpenAI: 6.0x faster for concurrent requests
    - Anthropic: 7.4x faster for concurrent requests
  - **Fallback Providers**: MLX and HuggingFace use `asyncio.to_thread()` (industry standard for non-async libraries)
  - **Implementation Time**: 15-16 hours (vs 80-120 hours originally planned) - simplified approach
  - **Code Changes**: ~529 lines across 4 provider files (Ollama, LMStudio native implementations)
  - **Zero Breaking Changes**: All sync APIs unchanged, async purely additive
  - **Testing**: Comprehensive validation with real models (no mocking), 100% success rate

- **Structured Logging Standardization**: Completed migration of 14 core modules to structured logging (2025-12-01)
  - **100% Migration Rate**: 14/14 target files successfully migrated to `get_logger()` from `abstractcore.utils.structured_logging`
  - **Modules Migrated**: tools/ (6 files), architectures/, core/, embeddings/, media/, providers/, utils/
  - **Simplified Approach**: 2 hours implementation (vs 6-12 hours originally planned) - 5-6x more efficient
  - **SOTA Compliance**: Follows PEP 282, Django, FastAPI, and cloud-native patterns
  - **Zero Breaking Changes**: Fully backward compatible, all tests passing
  - **Benefits**: Consistent structured logs, JSON output support, cloud-native ready, improved observability

### Enhanced
- **Async Documentation**:
  - Updated README.md with performance data and provider-specific details
  - Educational [async CLI demo](examples/cli/async_cli_demo.py) with 8 core async/await patterns
  - Created comprehensive async guide in docs/async-guide.md
  - Backlog documents: `async-mlx-hf.md` (investigation), `batching.md` (future enhancement)

- **Observability**: Consistent structured logging across all critical infrastructure
  - Module-level loggers using `get_logger(__name__)` pattern
  - Structured fields support for machine-readable logs (ELK/Datadog/Splunk)
  - Cloud-native JSON output ready
  - No file dependencies (stdout/stderr only)

### Technical Details
- **Architecture**:
  - `BaseProvider._agenerate_internal()` as extension point for native async
  - Lazy-loaded async clients (zero overhead for sync-only users)
  - Proper async cleanup in `unload()` methods
  - Pattern follows SOTA from LangChain, LiteLLM, Pydantic-AI
- **Why MLX/HF use fallback**: Libraries don't expose async APIs, direct function calls (no HTTP layer)
- **SOTA Validation**: Research confirmed approach matches industry best practices

### Performance
- **Average Speedup**: ~7x faster for concurrent requests across all providers
- **Real Concurrency**: True async I/O overlap for network providers (HTTP client/server architecture)
- **Fallback Efficiency**: MLX/HF keep event loop responsive for mixing with async I/O operations

### Documentation
- [Async/Await Support](README.md#async) - Updated usage examples
- [Async Guide](docs/async-guide.md) - Comprehensive examples and patterns
- [Async CLI Demo](examples/cli/async_cli_demo.py) - Educational reference for learning

## [2.5.4] - 2025-11-27

### Added
- **Async/Await Support**: Native async API for concurrent LLM requests with 3-10x performance improvement
  - **`agenerate()` Method**: Async version of `generate()` works with all 6 providers (OpenAI, Anthropic, Ollama, LMStudio, MLX, HuggingFace)
  - **Concurrent Execution**: Use `asyncio.gather()` for parallel requests with proven 3.52x speedup on real workloads
  - **Async Streaming**: Full streaming support with `AsyncIterator` for real-time token generation
  - **Session Async**: `BasicSession.agenerate()` maintains conversation history in async workflows
  - **Zero Breaking Changes**: All sync APIs continue to work unchanged - async is purely additive
  - **FastAPI Compatible**: Works seamlessly with async web frameworks and non-blocking applications
  - **Real Concurrency Verified**: Benchmark tests confirm true async concurrency, not fake async wrappers
  - **Implementation**: ~90 lines in 2 files using `asyncio.to_thread()` for thread-pool async execution
  - **Files Modified**: `abstractcore/providers/base.py`, `abstractcore/core/session.py`
  - **Tests**: Comprehensive test suite with real provider implementations (no mocking) in `tests/async/`

- **Cross-Platform Installation Options**: New installation extras for Linux/Windows users
  - `abstractcore[all-non-mlx]` - Complete installation without MLX (for Linux/Windows)
  - `abstractcore[all-providers-non-mlx]` - All providers except MLX
  - `abstractcore[local-providers-non-mlx]` - Ollama and LMStudio without MLX
  - Fixes installation failures when trying to install MLX on non-macOS systems
  - Comprehensive installation guide: `docs/installation-guide.md`
  - Updated README with platform-specific installation instructions

### Enhanced
- **Async Documentation**: Comprehensive documentation updates across all guides
  - **README.md**: Added async to Key Features and dedicated Async/Await section with examples
  - **docs/getting-started.md**: New Section 6 covering async patterns and use cases
  - **docs/api-reference.md**: Complete API documentation for `agenerate()` methods
  - **docs/README.md**: Added async to Essential Guides navigation
  - **llms.txt**: Added async code examples and capabilities for AI consumption
  - **llms-full.txt**: Comprehensive async section with 4 subsections (basic, streaming, session, multi-provider)

### Fixed
- **Platform Compatibility**: `pip install abstractcore[all]` no longer fails on Linux/Windows
  - Previously, `abstractcore[all]` would fail on non-macOS systems due to MLX dependencies
  - Users should now use `abstractcore[all-non-mlx]` on Linux/Windows for complete installation

### Technical
- **Async Implementation Details**:
  - Uses `asyncio.to_thread()` to run sync methods in thread pool without blocking event loop
  - Proper `AsyncIterator` protocol for streaming responses
  - Works with all existing provider implementations automatically via `BaseProvider`
  - Full parameter passthrough for all generation options
  - Tested with real LLM calls across all providers

### Performance
- **Verified Speedup**: Benchmark testing shows 3.52x improvement for concurrent requests
  - Sequential: 0.93s for 3 requests
  - Concurrent: 0.26s for 3 requests with `asyncio.gather()`
  - Real async concurrency confirmed (not fake async wrappers)

### Use Cases
- Batch document processing
- Multi-provider consensus/comparison
- Non-blocking web applications (FastAPI, async frameworks)
- Parallel data extraction tasks
- High-throughput API endpoints

## [2.5.3] - 2025-11-10

### Added
- Added programmatic interaction tracing to capture complete LLM interaction history, enabling debugging, compliance, and performance analysis.
- Introduced provider-level and session-level tracing with customizable metadata and automatic trace collection.
- Implemented trace retrieval and export utilities for JSONL, JSON, and Markdown formats.
- Enhanced documentation and examples for interaction tracing usage and benefits.
- Comprehensive test coverage added for tracing functionality, ensuring reliability and correctness.

- **MiniMax M2 Model Support**: Added comprehensive detection for MiniMax M2 Mixture-of-Experts model
  - **Model Specs**: 230B total parameters with 10B active (MoE architecture)
  - **Capabilities**: Native tool calling, structured outputs, interleaved thinking with `<think>` tags
  - **Context Window**: 204K tokens (industry-leading), optimized for coding and agentic workflows
  - **Variant Detection**: Supports all distribution formats:
    - `minimax-m2` (canonical name)
    - `MiniMaxAI/MiniMax-M2` (HuggingFace official)
    - `mlx-community/minimax-m2` (MLX quantized)
    - `unsloth/MiniMax-M2-GGUF` (GGUF format)
  - **Case-Insensitive**: All variants detected regardless of case (e.g., `MiniMax-M2`, `MINIMAX-m2`)
  - **Source**: Official MiniMax documentation (minimax-m2.org, HuggingFace, GitHub)
  - **License**: Apache-2.0 with no commercial restrictions
  - **Note**: Added single entry in `model_capabilities.json` with comprehensive aliases for automatic detection across all distribution formats

- **[EXPERIMENTAL] Glyph Visual-Text Compression**: Renders long text as optimized images for VLM processing
  - ⚠️ **Vision Model Requirement**: ONLY works with vision-capable models (gpt-4o, claude-3-5-sonnet, llama3.2-vision, etc.)
  - ⚠️ **Error Handling**: `glyph_compression="always"` raises `UnsupportedFeatureError` if model lacks vision support
  - ⚠️ **Auto Mode**: `glyph_compression="auto"` (default) logs warning and falls back to text processing for non-vision models
  - PIL-based text rendering with custom font support and proper DPI scaling
  - Markdown-like formatting with hierarchical headers, bold/italic text, and smart newline handling
  - Multi-column layout support with configurable spacing and margins
  - Special OCRB font family support with separate regular/italic variants and stroke-based bold effect
  - Font customization via `--font` (by name) and `--font-path` (by file) parameters
  - Research-based VLM token calculator with provider-specific formulas
  - Thread-safe caching system in `~/.abstractcore/glyph_cache/`
  - Optional dependencies: `pip install abstractcore[compression]` (removed ReportLab dependency)
  - Vision capability validation in `AutoMediaHandler._should_apply_compression()`

### Enhanced
- **Model Capability Filtering**: Clean, type-safe system for filtering models by input/output capabilities
  - **Input Capabilities**: Filter by what models can analyze (TEXT, IMAGE, AUDIO, VIDEO)
  - **Output Capabilities**: Filter by what models generate (TEXT, EMBEDDINGS)
  - **Python API**: `list_available_models(input_capabilities=[...], output_capabilities=[...])`
  - **HTTP API**: `/v1/models?input_type=image&output_type=text`
  - **All Providers**: Works consistently across OpenAI, Anthropic, Ollama, LMStudio, MLX, HuggingFace

- **Text File Support**: Media module now supports 90+ text-based file extensions with intelligent content detection
  - **Expanded Mappings**: Added support for programming languages (.py, .js, .r, .R, .rs, .go, .jl, etc.), notebooks (.ipynb, .rmd), config files (.yaml, .toml, .ini), web files (.css, .vue, .svelte), build scripts (.sh, .dockerfile), and more
  - **Smart Detection**: Unknown extensions are analyzed via content sampling (UTF-8, Latin-1, etc.) to automatically detect text files
  - **Programmatic Access**: New `get_all_supported_extensions()` and `get_supported_extensions_by_type()` functions for querying supported formats
  - **CLI Enhancement**: `@filepath` syntax now works with ANY text-based file (R scripts, Jupyter notebooks, SQL files, etc.)
  - **Fallback Processing**: TextProcessor handles all text files via plain text fallback, ensuring universal support
- **Model Capabilities**: Added 50+ VLM models (Mistral Small 3.1/3.2, LLaMA 4, Qwen3-VL, Granite Vision)
- **Detection System**: All model queries go through `detection.py` with structured logging
- **Token Calculation**: Accurate image tokenization using model-specific parameters
- **Offline-First Architecture**: AbstractCore now enforces offline-first operation by default
  - Added centralized offline configuration in `config/manager.py` 
  - HuggingFace provider loads models directly from local cache when offline
  - Environment variables (`TRANSFORMERS_OFFLINE`, `HF_HUB_OFFLINE`) set automatically
  - Uses centralized cache directory configuration
  - Designed primarily for open source LLMs with full offline capability
- **HuggingFace Provider**: Added vision model support for GLM4V architecture (Glyph, GLM-4.1V)
  - Upgraded transformers requirement to >=4.57.1 for GLM4V architecture support
  - Added `_is_vision_model()` detection for AutoModelForImageTextToText models
  - Added `_load_vision_model()` and `_generate_vision_model()` methods
  - Proper multimodal message handling with AutoProcessor
  - Suppressed progress bars and processor warnings during model loading
- **Vision Compression**: Enhanced test script with exact token counting from API responses
  - Added `--detail` parameter for Qwen3-VL token optimization (`low`, `high`, `auto`, `custom`)
  - Added `--target-tokens` parameter for precise token control per image
  - Improved compression ratio calculation using actual vs estimated tokens
  - Added model-specific context window validation and warnings
- **Media Handler Architecture**: Clarified OpenAI vs Local handler usage patterns
  - LMStudio uses OpenAIMediaHandler for vision models (API compatibility)
  - Ollama uses LocalMediaHandler with custom image array format
  - Added comprehensive architecture documentation and diagrams

### Fixed
- **Cache Creation**: Automatic directory creation with proper error handling
- **Dependency Validation**: Structured logging for missing libraries  
- **Compression Pipeline**: Fixed parameter passing and quality threshold bypass
- **GLM4V Architecture**: Fixed `KeyError: 'glm4v'` when loading Glyph and GLM-4.1V models
- **Text Formatting Performance**: Fixed infinite loop in inline formatting parser for large files
- **Text Pagination**: Implemented proper multi-image splitting for long texts
- **Literal Newline Handling**: Fixed `\\n` sequences not being converted to actual newlines
- **Token Estimation**: Added model-specific visual token calculations and context overflow protection
- **Media Path Logging**: Fixed media output paths not showing in INFO logs
- **Qwen3-VL Context Management**: Auto-adjusts detail level to prevent memory allocation errors
- **LMStudio GLM-4.1V Compatibility**: Documented LMStudio's internal vision config limitations
- **HuggingFace GLM4V Support**: Added proper error handling for transformers version requirements
- Requires vision-capable models (llama3.2-vision, qwen2.5vl, gpt-4o, claude-3-5-sonnet, zai-org/Glyph)
- System dependency on poppler-utils may require manual installation on some systems
- Quality assessment heuristics may be overly conservative for some document types

## [2.5.2] - 2025-10-26

### Added
- **Native Structured Output Support for HuggingFace GGUF Models**: HuggingFace provider now supports server-side schema enforcement for GGUF models via llama-cpp-python's `response_format` parameter
  - GGUF models loaded through HuggingFace provider automatically get native structured output support
  - Uses the same OpenAI-compatible `response_format` parameter as LMStudio
  - Server-side schema enforcement validates output against the provided schema
  - Transformers models continue to use prompted approach as fallback
  - Provider registry updated to advertise structured output capability
- **Native Structured Output via Outlines for HuggingFace Transformers**: HuggingFace Transformers models now support native structured output via optional Outlines integration
  - Constrained decoding ensures 100% schema compliance without validation retries
  - Optional dependency - only installed with `pip install abstractcore[huggingface]`
  - Automatic detection and activation when Outlines is available
  - Graceful fallback to prompted approach if Outlines not installed
  - Works with any transformers-compatible model
  - Server-side logit filtering guarantees valid token selection
- **Native Structured Output via Outlines for MLX**: MLX models now support native structured output via optional Outlines integration
  - Constrained decoding on Apple Silicon with 100% schema compliance
  - Optional dependency - only installed with `pip install abstractcore[mlx]`
  - Automatic detection and activation when Outlines is available
  - Graceful fallback to prompted approach if Outlines not installed
  - Optimized for Apple M-series processors
  - Zero validation retries required

### Changed
- **StructuredOutputHandler**: Enhanced provider detection to identify HuggingFace GGUF models, Transformers with Outlines, and MLX with Outlines as having native support
  - Checks for `model_type == "gguf"` to determine GGUF native support
  - Checks for `model_type == "transformers"` with Outlines availability for Transformers native support
  - Checks for Outlines availability for MLX native support
  - GGUF models benefit from llama-cpp-python's constrained sampling
  - Transformers and MLX models benefit from Outlines constrained decoding when available
  - Automatic fallback to prompted strategy if Outlines not installed
- **Structured Output Control**: Added `structured_output_method` parameter to HuggingFace and MLX providers for explicit control
  - `"auto"` (default): Use Outlines if available, fallback to prompted
  - `"native_outlines"`: Force Outlines usage (error if unavailable)
  - `"prompted"`: Always use prompted fallback (recommended - fastest, 100% success)
  - Allows users to optimize for performance vs theoretical guarantees
- **Model Capabilities**: Verified and documented native structured output support for Ollama and LMStudio providers
  - Ollama: Confirmed correct implementation using `format` parameter with full JSON schema
  - LMStudio: Documented existing OpenAI-compatible `response_format` implementation
  - Both providers leverage server-side schema enforcement for schema compliance
- **Dependencies**: Added Outlines as optional dependency for HuggingFace and MLX providers
  - `pip install abstractcore[huggingface]` now includes Outlines for native structured output
  - `pip install abstractcore[mlx]` now includes Outlines for native structured output
  - Base installation remains lightweight - Outlines only installed when needed

### Fixed
- **HuggingFace Provider**: Added missing `response_model` parameter propagation through internal generation methods
  - Fixed `_generate_internal()` to pass `response_model` to both GGUF and transformers backends
  - Both `_generate_gguf()` and `_generate_transformers()` now accept and handle `response_model` parameter
- **Provider Registry**: Added `"structured_output"` to supported features for Ollama, LMStudio, HuggingFace, and MLX providers
  - Ensures accurate capability reporting for structured output functionality

### Performance Notes

**Surprising Findings from Comprehensive Testing** (October 26, 2025):

Extensive testing on Apple Silicon M4 Max revealed unexpected performance characteristics:

**MLX Provider** (mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit):
- **Prompted fallback**: 745-4,193ms, 100% success rate
- **Outlines native**: 2,031-9,840ms, 100% success rate
- **Overhead**: 173-409% slower with Outlines constrained generation
- **Conclusion**: Both approaches achieve 100% schema compliance, but prompted is 2-5x faster

**Key Insight**: The prompted approach (client-side validation) achieves identical 100% success rate at significantly better performance than Outlines' server-side constrained generation. This is contrary to typical expectations where server-side constraints should be more reliable.

**Recommendation**:
- Default to `structured_output_method="prompted"` for best performance with proven reliability
- Use `structured_output_method="native_outlines"` only when theoretical guarantees are required despite performance cost
- The `"auto"` setting uses Outlines if installed, which may impact performance without improving reliability

This finding suggests that for these specific models and use cases, the overhead of constrained decoding outweighs its benefits when client-side validation already achieves 100% success.

## [2.5.1] - 2025-10-24

### Added
- New `intent` CLI application for analyzing conversation intents and detecting deception patterns
- `/intent` command in interactive CLI to analyze participant motivations in real-time conversations
- Support for multi-participant conversation analysis with focus on specific participants
- **Native Structured Output Support**: LMStudio provider now supports server-side schema enforcement via OpenAI-compatible `response_format` parameter
  - Structured outputs are now guaranteed to match the provided schema without retry logic
  - Works seamlessly with Pydantic models through the existing `response_model` parameter
  - Provider registry updated to advertise structured output capability

### Changed
- Renamed "Internal CLI" to "AbstractCore CLI" throughout documentation
- File renamed: `docs/internal-cli.md` → `docs/acore-cli.md`
- **Model Capabilities**: Updated 50+ Ollama-compatible models to report native structured output support (Llama, Qwen, Gemma, Mistral, Phi families)
  - This reflects the actual server-side schema enforcement capabilities these models have when used with Ollama
- **Provider Registry**: Added `"structured_output"` to supported features for both Ollama and LMStudio providers

### Fixed
- Updated all documentation cross-references to use new CLI naming
- **Ollama Provider**: Improved documentation of native structured output implementation (was already correct, now better documented)
- **StructuredOutputHandler**: Enhanced provider detection logic to correctly identify Ollama and LMStudio as having native support regardless of configuration

## [2.4.9] - 2025-10-21

### Fixed
- **Configuration System**: Fixed missing configuration module that caused `'NoneType' object is not callable` error
  - Renamed `abstractcore/cli` to `abstractcore/config` to match expected import path
  - Added complete configuration manager implementation with vision, embeddings, and app defaults
  - Fixed `abstractcore --set-vision-provider` and all other configuration commands

## [2.4.7] - 2025-10-21

### Fixed
- **Tools Dependencies**: Added missing `requests` dependency to core requirements and created `tools` optional extra for enhanced functionality

### Added

#### Consistent Token Terminology
- **Unified Token Naming**: Standardized token terminology across AbstractCore to match input parameter naming
  - `GeneratedResponse` now provides `input_tokens`, `output_tokens`, `total_tokens` properties
  - Maintains backward compatibility with legacy `prompt_tokens` and `completion_tokens` keys
  - All providers now use consistent terminology in usage dictionaries
  - Token counts sourced from: Provider APIs (OpenAI, Anthropic, LMStudio) or AbstractCore's `token_utils.py` (MLX, HuggingFace)

#### Token Count Source Transparency
- **Provider-Specific Token Handling**: Clear documentation of token count sources
  - **From Provider APIs**: OpenAI, Anthropic, LMStudio (native API token counts)
  - **From AbstractCore**: MLX, HuggingFace providers (calculated using `token_utils.py`)
  - **Mixed Sources**: Ollama (combination of provider and calculated tokens)
- **Consistent Interface**: All providers normalized through unified `GeneratedResponse.usage` structure

#### Generation Time Tracking
- **Universal Timing**: Added `gen_time` property to `GeneratedResponse` across all providers (in milliseconds)
  - **Precise Measurement**: Tracks actual API call duration for network-based providers (OpenAI, Anthropic, LMStudio, Ollama)
  - **Local Processing Time**: Measures inference time for local providers (MLX, HuggingFace)
  - **Simulated Timing**: Local providers include realistic timing simulation
  - **Precision**: Rounded to 1 decimal place for clean, readable output
- **Performance Insights**: Enables performance monitoring, optimization, and comparative analysis across providers
- **Summary Integration**: Generation time automatically included in `response.get_summary()` output

## [2.4.6] - 2025-10-21

### Added

#### Enhanced fetch_url Tool Performance
- **Optimized HTML Parsing**: Added lxml parser support for 2-3x faster HTML processing (with html.parser fallback)
- **Session-Based Connection Reuse**: Improved network performance through connection pooling
- **Enhanced Encoding Detection**: Multiple encoding fallback strategies for better text decoding reliability
- **Improved Content Extraction**: Better main content detection, removes navigation/footer/sidebar elements
- **Smart Download Chunking**: Optimized chunk sizes based on content type (32KB for binary, 16KB for text)
- **Better JSON Formatting**: Smart truncation at logical boundaries for improved readability

#### Universal SEED and Temperature Control
- **Unified Parameter Support**: Added comprehensive `seed` and `temperature` parameter support across all 6 providers
  - **Provider-Level**: All providers now accept `seed` and `temperature` parameters in constructor and generate() calls
  - **Session-Level**: BasicSession now supports persistent `temperature` and `seed` parameters across conversation
  - **Parameter Inheritance**: Session parameters are used as defaults, can be overridden per generate() call
  - **Consistent Interface**: Same API works across OpenAI, Anthropic, HuggingFace, Ollama, LMStudio, and MLX providers

#### Provider-Specific SEED Implementation
- **OpenAI**: Native `seed` parameter support for deterministic outputs (except reasoning models like o1)
- **Anthropic**: Graceful fallback with debug logging (Claude API doesn't support seed natively)
- **HuggingFace**: Full seed support for both transformers (`torch.manual_seed()`) and GGUF models (`llama-cpp-python`)
- **Ollama**: Native `seed` parameter support via options
- **LMStudio**: OpenAI-compatible `seed` parameter support
- **MLX**: Graceful fallback with debug logging (MLX-LM has limited seed support)

#### Enhanced Temperature Control
- **Consistent Handling**: Improved temperature parameter consistency across all providers
- **Session Persistence**: Temperature can be set at session level and persists across generate() calls
- **Provider Defaults**: Each provider maintains its own default temperature (0.7) when not specified

### Enhanced

#### Architectural Improvements (Post-Implementation Review)
- **Interface-Level Parameter Declaration**: Moved `temperature` and `seed` to `AbstractCoreInterface` for consistent contract
- **Eliminated Code Duplication**: Removed redundant parameter initialization from all 6 providers (DRY principle)
- **Centralized Parameter Logic**: Added `_extract_generation_params()` helper method for consistent parameter extraction
- **Cleaner Provider Code**: Providers now focus only on their specific configuration, inheriting common parameters
- **Robust Fallback Hierarchy**: kwargs → instance variables → interface defaults with elegant one-liner implementation

#### Session Management
- **Parameter Persistence**: Session-level temperature and seed are maintained across conversation
- **Flexible Override**: Per-call parameters override session defaults without changing session state
- **Enhanced Documentation**: Updated session docstrings with parameter descriptions

### Technical Details

#### Implementation Strategy & Architecture Review
- **Non-Breaking**: All changes are backward compatible - existing code continues to work
- **Provider-Agnostic**: Same seed/temperature API works regardless of underlying provider capabilities
- **Graceful Degradation**: Providers that don't support seed log debug messages instead of failing
- **Clean Architecture**: Leveraged existing parameter inheritance system in BaseProvider

#### Code Quality Improvements (Independent Review)
- **Eliminated Duplication**: Removed 12 lines of identical parameter initialization across 6 providers
- **Interface Contract**: Parameters now declared at interface level, ensuring consistent API contract
- **Centralized Logic**: Single `_extract_generation_params()` method replaces scattered parameter handling
- **Simplified Providers**: Each provider reduced by 2-4 lines, focusing only on provider-specific concerns
- **Maintainability**: Future parameter additions only require interface-level changes, not per-provider updates

#### Usage Examples
```python
# Provider-level parameters
llm = create_llm("openai", model="gpt-4", temperature=0.3, seed=42)
response = llm.generate("Hello", temperature=0.8)  # Override temperature for this call

# Session-level parameters
session = BasicSession(provider=llm, temperature=0.5, seed=123)
response1 = session.generate("First message")  # Uses session temperature=0.5, seed=123
response2 = session.generate("Second message", temperature=0.9)  # Override temperature, keep seed
```

### Architecture Review Summary

After independent analysis, the implementation was **refactored for maximum elegance and maintainability**:

#### Original Issues Identified
- Code duplication across 6 providers (12 identical lines)
- Inconsistent parameter handling patterns
- Missing interface-level parameter contract
- Scattered parameter extraction logic

#### Architectural Improvements Applied
- **Interface-Level Declaration**: Parameters moved to `AbstractCoreInterface` for consistent contract
- **DRY Principle**: Eliminated all parameter duplication across providers
- **Centralized Logic**: Single `_extract_generation_params()` method for consistent behavior
- **Cleaner Providers**: Each provider reduced by 2-4 lines, focusing only on provider-specific concerns
- **Future-Proof**: New parameters require only interface-level changes, not per-provider updates

#### Quality Metrics
- **Lines Reduced**: 12 lines of duplication eliminated
- **Maintainability**: 83% reduction in parameter-related code across providers
- **Consistency**: 100% uniform parameter handling across all 6 providers
- **Extensibility**: New parameters can be added with 2 lines instead of 12

See [Generation Parameters Architecture](docs/generation-parameters.md) for detailed technical analysis.

### Testing & Verification

#### Comprehensive Test Suite
- **Basic Parameter Tests**: `tests/test_seed_temperature_basic.py` - CI/CD compatible parameter handling tests
- **Determinism Tests**: `tests/test_seed_determinism.py` - Real-world determinism verification across providers
- **Manual Verification**: `tests/manual_seed_verification.py` - Interactive script for testing actual determinism
- **Test Documentation**: `tests/README_SEED_TESTING.md` - Complete testing guide and troubleshooting

#### Provider Support Verification
- **OpenAI**: ✅ Native seed support (verified deterministic)
- **Anthropic**: ❌ No seed support (issues UserWarning when seed provided)
- **HuggingFace**: ✅ Full support for transformers and GGUF models
- **Ollama**: ✅ Native seed support via options
- **LMStudio**: ✅ OpenAI-compatible seed support
- **MLX**: ✅ Native seed support via mx.random.seed() (corrected implementation)

#### Real-World Testing & Verification ✅
**Empirically Verified**: All providers except Anthropic achieve true determinism with `seed + temperature=0`:

```bash
# Verified deterministic behavior (100% success rate):
✅ OpenAI (gpt-3.5-turbo): Same seed → Identical outputs
✅ Ollama (gemma3:1b): Same seed → Identical outputs  
✅ MLX (Qwen3-4B): Same seed → Identical outputs
⚠️ Anthropic (claude-3-haiku): temperature=0 → Consistent outputs (no seed support)
```

**Test Commands**:
```bash
# Test all available providers
python tests/manual_seed_verification.py

# Test specific provider determinism
python tests/manual_seed_verification.py --provider openai --prompt "Count to 5"
```

## [2.4.5] - 2025-10-21

### Fixed

#### Critical Package Distribution Bug
- **Missing Media Subpackages**: Fixed critical package installation bug where media subpackages were not included in distribution
  - **Issue**: `pyproject.toml` only listed `abstractcore.media` parent package but not its subpackages
  - **Impact**: Import `from abstractcore import create_llm` failed with `ModuleNotFoundError: No module named 'abstractcore.media.processors'`
  - **Missing Packages**:
    - `abstractcore.media.processors` (ImageProcessor, PDFProcessor, OfficeProcessor, TextProcessor)
    - `abstractcore.media.handlers` (OpenAIMediaHandler, AnthropicMediaHandler, LocalMediaHandler)
    - `abstractcore.media.utils` (image_scaler utilities)
  - **Solution**: Explicitly added all media subpackages to packages list in `pyproject.toml`
  - **Workaround for 2.4.4**: Use `from abstractcore.core.factory import create_llm` instead of `from abstractcore import create_llm`
  - **Credit**: Bug discovered and reported during production deployment testing

#### Missing CLI Package
- **Missing abstractcore.cli Module**: Fixed missing `abstractcore.cli` package from distribution
  - **Issue**: CLI entry point `abstractcore` command referenced `abstractcore.cli.main:main` but module was not included in package
  - **Impact**: Configuration CLI commands would fail after installation from PyPI
  - **Solution**: Added `abstractcore.cli` to packages list in `pyproject.toml`

### Added

#### CLI Entry Point Improvements
- **New Entry Points**: Added convenient aliases to clarify CLI purpose and improve user experience
  - `abstractcore-config`: Alias for `abstractcore` command (configuration CLI for settings, API keys, models)
  - `abstractcore-chat`: New entry point for interactive REPL (`abstractcore.utils.cli` → LLM interaction)
  - **Purpose**: Distinguish between configuration CLI (manage settings) and interactive chat CLI (talk to LLMs)
  - **Backwards Compatible**: All existing commands continue to work (`abstractcore`, `python -m abstractcore.utils.cli`)

### Technical

#### Package Configuration
- **Updated packages list** in `pyproject.toml` to include all required modules:
  ```toml
  packages = [
      # ... existing packages ...
      "abstractcore.media",
      "abstractcore.media.processors",  # ✅ Added
      "abstractcore.media.handlers",    # ✅ Added
      "abstractcore.media.utils",       # ✅ Added
      "abstractcore.cli"                # ✅ Added
  ]
  ```
- **Verification**: All 19 packages now properly included in distribution
- **Testing**: Recommended to always test `pip install` from built wheel before PyPI release

### Benefits
- **Installation Works**: Users can now successfully `pip install abstractcore[all]` or `pip install abstractcore[media]`
- **Complete Media System**: All media processing capabilities (images, PDFs, Office docs) now accessible after installation
- **Clear CLI Commands**: Users have obvious entry points for different CLI purposes
- **Production Ready**: Package installation thoroughly tested and verified

### Migration Guide

No migration needed - this is a pure bug fix release. If you experienced installation issues with 2.4.4:

1. **Upgrade**: `pip install --upgrade abstractcore`
2. **Verify**: `python -c "from abstractcore import create_llm; print('✅ Works!')"`
3. **Use new CLI aliases** (optional):
   - `abstractcore-config --status` instead of `abstractcore --status`
   - `abstractcore-chat` instead of `python -m abstractcore.utils.cli`

## [2.4.4] - 2025-10-21

### Added

#### Provider Health Check System
- **NEW `.health()` Method**: Unified health check interface for all providers
  - **Structured Response**: Consistent health status format across all providers
  - **Connectivity Testing**: Uses `list_available_models()` as implicit connectivity test
  - **Smart Timeout Management**: Configurable timeout (default: 5.0s) with automatic restoration
  - **Never Throws**: Errors captured in response structure, never raises exceptions
  - **Rich Information**: Returns status, provider name, model list, model count, error message, and latency
  - **Universal Compatibility**: Works with all provider types (API, local, server-based)
  - **Override-able**: Providers can customize health check logic if needed

#### Health Check Response Structure
```python
{
    "status": bool,              # True if provider is healthy/online
    "provider": str,             # Provider class name (e.g., "OllamaProvider")
    "models": List[str] | None,  # Available models if online, None if offline
    "model_count": int,          # Number of models available (0 if offline)
    "error": str | None,         # Error message if offline, None if healthy
    "latency_ms": float          # Health check duration in milliseconds
}
```

### Fixed

#### HuggingFace Token Counting Consistency
- **Centralized Token Counter**: Fixed HuggingFace provider to use centralized `TokenUtils` for consistency
  - **Problem**: HuggingFace was the only provider using provider-specific `tokenizer.encode()` for token counting
  - **Solution**: Added `_calculate_usage()` method matching MLX provider pattern using `TokenUtils.estimate_tokens()`
  - **Impact**: All local providers now consistently use centralized token counting infrastructure
  - **Benefits**:
    - ✅ Consistency across all providers (MLX, HuggingFace)
    - ✅ Robustness when tokenizer unavailable (GGUF models)
    - ✅ Content-type detection for better accuracy (code vs text vs JSON)
    - ✅ Model-family adjustments (qwen, llama, mistral tokenization patterns)

### Enhanced

#### Token Usage Tracking
- **Comprehensive Token Capture**: All providers consistently capture THREE token metrics
  - **prompt_tokens**: Input/context tokens (system prompt + history + current prompt)
  - **completion_tokens**: Generated/output tokens (model's response)
  - **total_tokens**: Sum of prompt + completion (used for billing/quotas)
  - **API Providers**: OpenAI, Anthropic, Ollama, LMStudio use exact API-provided counts
  - **Local Providers**: MLX, HuggingFace use centralized `TokenUtils` estimation

### Technical

#### Token Counting Implementation
- **Centralized Infrastructure**: Located at `abstractcore/utils/token_utils.py`
  - `TokenUtils.estimate_tokens(text, model)`: Fast estimation with content-type detection
  - `TokenUtils.count_tokens(text, model, method)`: Flexible counting (auto/precise/fast)
  - `TokenUtils.count_tokens_precise(text, model)`: Accurate counting with tiktoken when available
  - Multi-tiered strategy: tiktoken (precise) → provider tokenizer → model-aware heuristics → fast fallback

#### Files Modified
- `abstractcore/providers/base.py`: Added `health()` method (lines 870-965)
- `abstractcore/providers/huggingface_provider.py`:
  - Added `_calculate_usage()` method using centralized TokenUtils (lines 890-902)
  - Updated `_single_generate_transformers()` to use centralized token counting (lines 867-868)

### Benefits
- **Health Monitoring**: Simple interface to check provider connectivity and availability
- **Consistency**: Unified token counting across all providers with same methodology
- **Production Ready**: Built-in timeout management prevents hanging health checks
- **Developer Experience**: Rich health information enables better error handling and monitoring
- **Maintainability**: Single centralized token counter to update/improve

### Migration Guide

#### For Health Check Users
New `.health()` method available on all providers:

```python
from abstractcore.core.factory import create_llm

# Check single provider
provider = create_llm("ollama", model="llama2")
health = provider.health(timeout=3.0)

if health["status"]:
    print(f"✅ {health['provider']} is healthy!")
    print(f"   📦 {health['model_count']} models available")
    print(f"   ⏱️  {health['latency_ms']}ms response time")
else:
    print(f"❌ {health['provider']} is offline")
    print(f"   Error: {health['error']}")
```

#### For Token Counting
No changes required - all existing code continues to work. HuggingFace provider now uses the same centralized token counting infrastructure as other local providers, improving consistency and accuracy.

## [2.4.3] - 2025-10-20

### Major Features

#### OpenAI Responses API Compatibility
- **NEW `/v1/responses` Endpoint**: 100% compatible with OpenAI's Responses API format
  - **input_file Support**: Native support for `{"type": "input_file", "file_url": "..."}` in content arrays
  - **Backward Compatible**: Existing `messages` format continues to work alongside new `input` format
  - **Automatic Format Detection**: Server automatically detects and converts between OpenAI and legacy formats
  - **Streaming Support**: Optional streaming with `"stream": true` for real-time responses (defaults to `false`)
  - **Universal File Processing**: Works with all file types (PDF, DOCX, XLSX, CSV, images) across all providers

#### Enhanced File Attachment System
- **type="file" Support**: New content type alongside `"text"` and `"image_url"` for explicit file attachments
  - **Unified Format**: `{"type": "file", "file_url": {"url": "..."}}` works consistently across all endpoints
  - **Multiple Sources**: Supports HTTP(S) URLs, local file paths, and base64 data URLs
  - **Content-Type Detection**: Intelligent file type detection from headers and URL extensions
  - **Generic Downloader**: Replaces image-only downloader with universal file download supporting 15+ file types

#### Production-Grade PDF Processing
- **Complete Text Extraction**: Full PDF content extraction using PyMuPDF4LLM with formatting preservation
  - **40,000+ Character Support**: Successfully tested with large documents (Berkshire Hathaway annual letter)
  - **LLM-Optimized Output**: Markdown formatting with preserved tables, headers, and structure
  - **Automatic Installation**: Added PyMuPDF4LLM, PyMuPDF, and Pillow to dependencies
  - **Graceful Fallbacks**: Multi-level fallback ensures content extraction even if advanced processing fails

#### Centralized Configuration System
- **Global Configuration Management**: Unified configuration at `~/.abstractcore/config/abstractcore.json`
  - **App-Specific Defaults**: Set different models for CLI, summarizer, extractor, and judge apps
  - **Global Fallbacks**: Configure fallback models when app-specific settings aren't available
  - **API Key Management**: Centralized API key storage for all providers
  - **Cache Configuration**: Configurable cache directories for HuggingFace, local models, and general cache
  - **Logging Control**: Console and file logging levels with enable/disable commands
  - **Streaming Defaults**: Configure default streaming behavior for CLI applications

#### Comprehensive Media Handling System
- **Universal Media API**: Same `media=[]` parameter works across all providers with automatic format conversion
  - **Image Processing**: Automatic resolution optimization for each model's maximum capability (GPT-4o: 4096px, Claude 3.5: 1568px, qwen2.5vl: 3584px)
  - **Document Processing**: Full support for PDF, DOCX, XLSX, PPTX with complete content extraction
  - **Data Files**: CSV, TSV, JSON, XML with intelligent parsing and analysis
  - **Provider-Specific Formatting**: Automatic conversion to OpenAI JSON, Anthropic Messages API, or local text embedding
  - **Error Handling**: Multi-level fallback strategy ensures users always get meaningful results

#### Vision Capabilities and Fallback System
- **Vision Fallback for Text-Only Models**: Transparent two-stage pipeline enables image processing for any model
  - **Automatic Detection**: Identifies when text-only models receive images and activates fallback
  - **One-Command Setup**: `abstractcore --download-vision-model` downloads and configures BLIP vision model
  - **Flexible Configuration**: Supports local models (BLIP, ViT-GPT2, GIT), Ollama, LMStudio, and cloud APIs
  - **Transparent Operation**: Users don't need to change code - system handles vision fallback automatically

### Server Enhancements

#### Enhanced Debug and Logging
- **Command-Line Arguments**: Added `--debug`, `--host`, and `--port` flags for flexible server startup
  - **Debug Mode**: `--debug` enables comprehensive request/response logging with timing metrics
  - **Custom Binding**: `--host` and `--port` allow custom server addresses (default: 127.0.0.1:8000)
  - **Environment Integration**: Follows centralized config patterns with `ABSTRACTCORE_DEBUG` variable

- **Comprehensive Error Reporting**: Enhanced 422 validation error handling with actionable diagnostics
  - **Field-Level Details**: Shows exact field path, validation message, and problematic input
  - **Request Body Capture**: In debug mode, logs full request body for troubleshooting
  - **Structured Logging**: JSON-formatted logs with client IP, timing, and error context
  - **Before vs After**: "422 Unprocessable Entity" now shows detailed field validation errors

#### Media Processing Integration
- **OpenAI Vision API Format**: Full support for `image_url` objects with base64 data URLs and HTTP(S) URLs
- **File Processing Pipeline**: Automatic media extraction, validation, and cleanup with request-specific prefixes
- **Size Limits**: 10MB per file, 32MB total per request with comprehensive validation
- **Cleanup Logic**: Automatic temporary file cleanup for `abstractcore_img_*`, `abstractcore_file_*`, and `abstractcore_b64_*` prefixes
- **Prompt Adaptation**: Intelligent prompt adaptation based on file types to avoid confusion

### Fixed

#### Critical Runtime Issues
- **Time Module Scoping**: Removed redundant local `import time` statements causing "cannot access local variable" errors
  - Fixed in lines 1995-1996 and 2123-2124 of `abstractcore/server/app.py`
  - Now uses global time import consistently throughout server

- **Boolean Syntax**: Corrected JavaScript boolean syntax (`false`/`true`) to Python syntax (`False`/`True`)
  - Fixed in lines 625, 813, 824, 1170, 1181, 1214 across request examples and defaults

- **Streaming Default**: Changed `/v1/responses` endpoint default from `stream=True` to `stream=False`
  - Aligns with OpenAI API standard behavior (streaming opt-in, not opt-out)
  - Line 361 in `OpenAIResponsesRequest` model

#### Swagger UI Integration
- **Payload Input Issue**: Fixed `/v1/responses` endpoint not showing request body in Swagger "Try it out"
  - Replaced raw `Request` parameter with proper FastAPI `Body(...)` annotation
  - Added comprehensive examples for OpenAI format, legacy format, file analysis, and streaming
  - Lines 1148-1220 now properly expose request schema to OpenAPI documentation

#### Media Processing Reliability
- **PDF Download Failures**: Created generic file downloader replacing image-only version
  - Added proper `Accept: */*` headers instead of image-specific headers
  - Comprehensive content-type mapping for PDF, DOCX, XLSX, CSV, and 10+ other types
  - URL extension fallback when content-type header missing
  - Lines 1502-1627 in `abstractcore/server/app.py`

### Enhanced

#### CLI Applications
- **Centralized Configuration Integration**: All CLI apps (summarizer, extractor, judge) now use centralized config
  - Apps respect `abstractcore --set-app-default` configuration
  - Fallback to global defaults when app-specific config not set
  - Enhanced `--debug` mode for all applications

- **Vision Configuration CLI**: New `abstractcore/cli/vision_config.py` for vision fallback setup
  - Interactive configuration wizard
  - Model download commands
  - Status checking and validation

#### Documentation
- **Centralized Configuration**: Created `docs/centralized-config.md` with complete configuration system documentation
  - All available commands with examples
  - Configuration file format and priority system
  - Troubleshooting guide and common tasks

- **Media Handling System**: Comprehensive `docs/media-handling-system.md` with production-tested examples
  - "How It Works Behind the Scenes" section explaining multi-layer architecture
  - Provider-specific formatting documentation (OpenAI JSON, Anthropic Messages API)
  - Real-world CLI usage examples with verified working commands
  - Model compatibility matrix and resolution limits

- **Server Documentation**: Updated `docs/server.md` with `/v1/responses` endpoint details
  - OpenAI Responses API format examples
  - File attachment workflows
  - Streaming configuration
  - Media processing capabilities

### Technical

#### Architecture Improvements
- **Provider Registry Enhancement**: Leverages centralized provider registry for model discovery
  - `/providers` endpoint returns complete provider metadata
  - No hardcoded provider lists - all dynamic discovery
  - Registry version 2.0 indicators in API responses

- **Message Preprocessing**: New `MessagePreprocessor` for `@filename` syntax in CLI
  - Extracts file attachments from text
  - Validates file existence
  - Cleans text for LLM processing

- **Media Type Detection**: Intelligent file type detection and processor selection
  - AutoMediaHandler coordinates specialized processors
  - ImageProcessor, PDFProcessor, OfficeProcessor, TextProcessor
  - Graceful fallback ensures processing never fails completely

#### Test Coverage
- **Media Examples**: Added comprehensive test assets in `tests/media_examples/`
  - PDF reports, Office documents, spreadsheets, presentations
  - CSV/TSV data files with various encodings
  - Image examples with metadata

- **Server Testing**: Enhanced test suite for media processing and OpenAI compatibility
  - Real file processing tests (not mocked)
  - Cross-provider media handling verification
  - Streaming with media attachments

### Breaking Changes
None. All changes maintain full backward compatibility with version 2.4.x.

### Migration Guide

#### For Server Users
The `/v1/responses` endpoint now accepts both OpenAI's `input` format and our legacy `messages` format:

**OpenAI Responses API Format (Recommended):**
```json
{
  "model": "gpt-4o",
  "input": [
    {
      "role": "user",
      "content": [
        {"type": "input_text", "text": "Analyze this document"},
        {"type": "input_file", "file_url": "https://example.com/doc.pdf"}
      ]
    }
  ],
  "stream": false
}
```

**Legacy Format (Still Supported):**
```json
{
  "model": "openai/gpt-4",
  "messages": [
    {"role": "user", "content": "Tell me a story"}
  ],
  "stream": false
}
```

**Note**: Streaming is now opt-in (set `"stream": true`) instead of automatic, matching OpenAI's behavior.

#### For Configuration Users
New centralized configuration system available:

```bash
# Set global default model
abstractcore --set-global-default ollama/llama3:8b

# Set app-specific defaults
abstractcore --set-app-default summarizer openai gpt-4o-mini
abstractcore --set-app-default extractor ollama qwen3:4b-instruct

# Configure logging
abstractcore --set-console-log-level WARNING
abstractcore --enable-file-logging

# Check current configuration
abstractcore --status
```

Configuration is stored in `~/.abstractcore/config/abstractcore.json` and respects priority:
1. Explicit parameters (highest priority)
2. App-specific configuration
3. Global configuration
4. Hardcoded defaults (lowest priority)

#### For Media Processing Users
Media processing now supports explicit file types:

**CLI (Using @filename syntax):**
```bash
python -m abstractcore.utils.cli --prompt "Analyze @report.pdf and @chart.png"
```

**Python API:**
```python
response = llm.generate(
    "Analyze these documents",
    media=["report.pdf", "chart.png", "data.xlsx"]
)
```

**Server API (New type="file"):**
```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Analyze this file"},
        {"type": "file", "file_url": {"url": "https://example.com/doc.pdf"}}
      ]
    }
  ]
}
```

All formats work identically across all providers with automatic format conversion.

### Dependencies Added
- `pymupdf4llm` (0.0.27): LLM-optimized PDF text extraction
- `pymupdf` (1.26.5): Core PDF processing library
- `pydantic` (2.12.3): Request validation and serialization
- `fastapi`: Enhanced with latest features
- `pillow` (12.0.0): Image processing support

### Benefits
- **Users**: Seamless file attachment across all providers with `@filename` CLI syntax and `media=[]` API
- **Developers**: OpenAI-compatible server endpoints with comprehensive media processing
- **Production**: Robust error handling, detailed logging, and graceful degradation
- **Configuration**: Single source of truth for all package-wide preferences and defaults

## [2.4.3] - 2025-10-19

### Fixed
- **Media System Critical Fixes**: Resolved implementation issues preventing full media processing functionality
  - **PDF Processing**: Fixed `output_format` parameter conflict in `PDFProcessor._create_media_content()` call (line 128) causing "got multiple values for keyword argument" error
  - **Office Document Processing**: Fixed element iteration errors in `OfficeProcessor` by replacing `convert_to_dict()` approach with direct element processing for DOCX, XLSX, and PPTX files
  - **Unstructured Library Integration**: Updated office processor to work correctly with current unstructured library API, eliminating "'NarrativeText' object is not iterable" and "'Table' object is not iterable" errors

### Enhanced
- **Production-Ready Media System**: All file types now working perfectly with comprehensive content extraction
  - **PDF Files**: Full text extraction with formatting preservation using PyMuPDF4LLM
  - **Word Documents**: Complete document analysis with structure preservation (DOCX)
  - **Excel Spreadsheets**: Sheet-by-sheet content extraction with intelligent data analysis (XLSX)
  - **PowerPoint Presentations**: Slide content extraction with comprehensive presentation analysis (PPTX)
  - **CSV/TSV Files**: Intelligent data parsing with quality assessment and recommendations
  - **Images**: Seamless vision model integration with existing test infrastructure

- **Server Debug Support**: Comprehensive debug mode for troubleshooting API issues
  - **Command Line Interface**: Added `--debug`, `--host`, and `--port` arguments to server startup with comprehensive help
  - **Enhanced Error Logging**: Detailed 422 validation error reporting with field-level diagnostics and request body capture
  - **Request/Response Tracking**: Full HTTP request logging with client information, timing metrics, and structured JSON output
  - **Centralized Configuration Integration**: Follows centralized config system patterns with environment variable support
  - **Before vs After**: Uninformative "422 Unprocessable Entity" messages now provide actionable field validation details

### Verified
- **CLI Integration**: Confirmed `@filename` syntax works flawlessly across all file types
  - Tested with real files: PDF reports, Office documents, spreadsheets, presentations, data files, and images
  - Cross-provider compatibility verified with OpenAI, Anthropic, and LMStudio providers
  - All examples documented in `docs/media-handling-system.md` are production-tested and working

### Documentation
- **Comprehensive Media System Documentation**: Completely rewrote `docs/media-handling-system.md` to reflect actual implementation
  - Added detailed "How It Works Behind the Scenes" section explaining the multi-layer architecture
  - Documented provider-specific formatting (OpenAI JSON, Anthropic Messages API, local text embedding)
  - Added real-world CLI usage examples with verified working commands
  - Included cross-provider workflow diagrams and error handling strategies
- **Architecture Documentation**: Updated `docs/architecture.md` with comprehensive media system architecture section
  - Added media processing workflow diagrams and component descriptions
  - Documented graceful fallback strategy and provider-specific formatting
  - Included unified media API documentation and CLI integration details

### Technical
- **Robust Error Handling**: Multi-level fallback strategy ensures users always get meaningful results
  - Advanced processing with specialized libraries (PyMuPDF4LLM, Unstructured)
  - Basic processing fallbacks for text extraction
  - Metadata-only fallbacks when all else fails
  - System never crashes or fails completely
- **Test Infrastructure**: Leveraged existing `tests/vision_examples/` with production-quality test assets
  - 5 high-quality images with comprehensive JSON metadata for validation
  - Real-world testing with actual provider APIs and file processing

### Benefits
- **Users**: Can immediately attach any file type using `@filename` syntax with excellent analysis results
- **Developers**: Universal `media=[]` parameter works identically across all providers
- **Production**: Reliable media processing with comprehensive error handling and graceful degradation
- **CLI**: Simple file attachment workflow that works with all supported file formats

## [2.4.2] - 2025-10-16

### Added
- **Centralized Provider Registry System**: Unified provider discovery and metadata management
  - **Single Source of Truth**: Created `abstractcore/providers/registry.py` with `ProviderRegistry` class for centralized provider management
  - **Package-wide Discovery Function**: `get_all_providers_with_models()` provides unified access to ALL providers with complete metadata
  - **Complete Model Lists**: Fixed truncation issue - now returns all models without "... and X more" truncation
  - **Rich Metadata**: Installation instructions, features, authentication requirements, supported capabilities automatically available
  - **HTTP API Integration**: Server `/providers` endpoint now uses centralized registry (registry_version: "2.0")
  - **Dynamic Discovery**: Automatically discovers providers without hardcoding, eliminating manual synchronization

### Enhanced
- **Factory System**: Simplified `create_llm()` from 70+ line if/elif chain to single registry call while maintaining full backward compatibility
- **Server Endpoints**: Enhanced `/providers` endpoint with comprehensive metadata including model counts, features, and installation instructions
- **Documentation**: Added "Provider Discovery" section to both `llms.txt` and `llms-full.txt` with Python API and HTTP API examples
- **Error Messages**: Improved error messages with dynamic provider lists from registry

### Fixed
- **Manual Provider Synchronization**: Eliminated need to manually update provider lists across factory.py, server/app.py, and documentation
- **Model List Truncation**: Fixed "... and X more" truncation - now returns complete model lists for all providers
- **Provider Metadata Inconsistency**: Centralized all provider information including features, authentication requirements, and installation extras

### Technical
- **Comprehensive Test Suite**: Added 50 tests in `tests/provider_registry/` covering core functionality, server integration, and factory integration
- **Lazy Loading**: Provider classes loaded on-demand for better performance and memory usage
- **Backward Compatibility**: All existing code continues to work unchanged - no breaking changes
- **Extensible Architecture**: Easy to add new providers by registering them in the centralized registry

### Benefits
- **Developers**: Single function to discover all providers programmatically
- **Server Users**: Enhanced `/providers` endpoint with rich metadata
- **Maintainers**: No more manual provider list synchronization across multiple files
- **Documentation**: Always up-to-date provider information in docs

## [2.4.1] - 2025-10-16

### Fixed
- **Critical Package Distribution Fix**: Fixed `ModuleNotFoundError: No module named 'abstractcore.exceptions'` that occurred when installing from PyPI
  - Added missing `abstractcore.exceptions` and `abstractcore.media` packages to the setuptools configuration in `pyproject.toml`
  - This issue was introduced during the refactoring process when these modules were not included in the package distribution list
  - Users can now successfully import `from abstractcore import create_llm` after installing from PyPI
  - Verified fix by building and testing the wheel package with the corrected configuration

## [2.4.0] - 2025-10-15

### Breaking Changes
- **Complete Rebranding**: Comprehensive rename from "AbstractLLM" to "AbstractCore" throughout the entire project
  - **Package Name**: Internal package `abstractllm/` → `abstractcore/` to align with published package name
  - **Product Name**: "AbstractLLM Core" → "AbstractCore" in all documentation and branding
  - **Import statements**: All `from abstractcore import ...` must become `from abstractcore import ...`
  - **Console scripts**: Entry points changed from `abstractllm.apps.*` to `abstractcore.apps.*`
  - **Interface names**: `AbstractLLMInterface` → `AbstractCoreInterface`, `AbstractLLMError` → `AbstractCoreError`
  - **Environment variables**: `ABSTRACTLLM_*` → `ABSTRACTCORE_*` (e.g., `ABSTRACTCORE_ONNX_VERBOSE`)
  - **Cache directories**: `~/.abstractllm/` → `~/.abstractcore/`
  - **Log files**: `abstractllm_*.log` → `abstractcore_*.log`
  - **Module paths**: All absolute imports updated throughout codebase
  - **Impact**: This affects all users - complete migration required from AbstractLLM to AbstractCore branding
  
### Migration Guide
To migrate from 2.3.x to 2.4.0, update all references to AbstractLLM:

**1. Import Statements:**
```python
# Before (2.3.x)
from abstractcore import create_llm
from abstractllm.processing import BasicSummarizer
from abstractllm.embeddings import EmbeddingManager

# After (2.4.0+)
from abstractcore import create_llm
from abstractcore.processing import BasicSummarizer  
from abstractcore.embeddings import EmbeddingManager
```

**2. Interface Names:**
```python
# Before (2.3.x) 
from abstractllm.core.interface import AbstractLLMInterface

# After (2.4.0+)
from abstractcore.core.interface import AbstractCoreInterface
```

**3. Environment Variables:**
```bash
# Before (2.3.x)
export ABSTRACTLLM_ONNX_VERBOSE=1

# After (2.4.0+)
export ABSTRACTCORE_ONNX_VERBOSE=1
```

**4. Console Scripts:**
Console scripts remain the same (both `summarizer` and `abstractcore-summarizer` work), but internal module paths have changed to `abstractcore.apps.*`.

### Technical
- **Directory Structure**: Renamed main package directory from `abstractllm/` to `abstractcore/`
- **Configuration Updates**: Updated `pyproject.toml` with new package names, console scripts, and version paths
- **Build System**: Cleaned and regenerated all build artifacts with correct package structure
- **Documentation**: Updated all code examples, CLI usage, and module references across documentation
- **Examples**: Updated all example files with new import statements
- **Tests**: Updated all test imports and references throughout test suite

## [2.3.9] - 2025-10-25
### Fixed
- **Timeout Handling**: Comprehensive timeout parameter handling across all providers
  - All providers now properly handle `timeout=None` (infinity) as the default
  - **HuggingFace Provider**: Issues warning when non-None timeout is provided (local models don't support timeouts)
  - **MLX Provider**: Issues warning when non-None timeout is provided (local models don't support timeouts)  
  - **Local Providers**: Accept timeout parameters appropriately
  - **API Providers** (OpenAI, Anthropic, Ollama, LMStudio): Properly pass timeout to HTTP clients
  - Added `_update_http_client_timeout()` method for providers that need to update client timeouts
- Setting timeout default to None (infinity)

## [2.3.8] - 2025-10-25
### Fixed
- Issue with the version

## [2.3.7] - 2025-10-25

### Fixed
- **Syntax Warning**: Fixed invalid escape sequence `\(` in `common_tools.py` docstring example
- **CLI Enhancement**: Added optional focus parameter to `/compact` command for targeted conversation summarization
  - Usage: `/compact [focus]` where focus can be "technical details", "key decisions", etc.
  - Leverages existing `BasicSummarizer` focus functionality for more precise compaction
  - Maintains backward compatibility (no focus = default behavior)

## [2.3.6] - 2025-10-14

### Added
- **Vector Embeddings**: SOTA open-source models with EmbeddingGemma as default, ONNX optimization, multi-provider support (HuggingFace, Ollama, LMStudio)
- **Processing Applications**: BasicSummarizer, BasicExtractor, BasicJudge with CLI tools and structured output
- **GitHub Pages Website**: Professional documentation site with responsive design and provider showcase
- **Unified Streaming Architecture**: Real-time tool call detection and execution across all providers
- **Memory Management**: Provider unload() methods for resource management in constrained environments
- **Session Management**: Complete serialization with analytics (summary, assessment, facts)
- **CLI Enhancements**: Interactive REPL with tool integration, session persistence, and comprehensive help system

### Fixed
- **Critical Tool Compatibility**: Tools + structured output now work together with sequential execution pattern
- **Ollama Endpoint Selection**: Fixed verbose responses by using correct `/api/chat` endpoint
- **Streaming Tool Execution**: Consistent formatting between streaming and non-streaming modes
- **Architecture Detection**: Corrected Qwen3-Next models and universal tool call parsing
- **Session Serialization**: Fixed parameter consistency and tool result integration
- **Timeout Configuration**: Unified timeout management across all components (default: 5 minutes)
- **Package Dependencies**: Made processing module core dependency, fixed installation extras

### Enhanced
- **Multi-Provider Embedding**: Unified API across HuggingFace, Ollama, LMStudio with caching and optimization
- **Tool Call Syntax Rewriting**: Server-side format conversion for agentic CLI compatibility
- **Documentation**: Consolidated and professional tone, comprehensive tool calling guide
- **Token Management**: Helper methods and validation with provider-specific recommendations
- **Test Coverage**: 346+ tests with real models, comprehensive provider testing

### Technical
- **Event System**: Real-time monitoring and observability with OpenTelemetry compatibility
- **Circuit Breakers**: Netflix Hystrix pattern with exponential backoff retry strategy
- **FastAPI Server**: OpenAI-compatible endpoints with comprehensive parameter support
- **Model Discovery**: Heuristic-based filtering and provider-specific routing

## [2.3.5] - 2025-10-14

### Fixed

#### CRITICAL: Tools + Structured Output Compatibility
- **Problem**: AbstractCore's `tools` and `response_model` parameters were mutually exclusive, preventing users from combining function calling with structured output validation
- **Solution**: Implemented sequential execution pattern - tools execute first, then structured output uses results as context
- **Impact**: Enables sophisticated LLM applications requiring both function calling and structured output validation
- **Usage**: `llm.generate(tools=[func], response_model=Model, execute_tools=True)` now works seamlessly
- **Limitation**: Streaming not supported in hybrid mode (clear error message provided)

#### Enhanced BaseProvider Interface
- **Added**: `generate()` method to BaseProvider implementing AbstractCoreInterface
- **Fixed**: Proper delegation from `generate()` to `generate_with_telemetry()` with full parameter passthrough
- **Impact**: Ensures consistent API behavior across all provider implementations

### Technical

#### Implementation Details
- Added `_handle_tools_with_structured_output()` method with sequential execution strategy
- Modified `generate_with_telemetry()` to detect and route hybrid requests appropriately
- Enhanced prompt engineering to inject tool execution results into structured output context
- Maintained full backward compatibility for single-mode usage (tools-only or structured-only)

#### Files Modified
- `abstractcore/providers/base.py`: Added hybrid handling logic and generate() method implementation
- Sequential execution: Tool execution → Context enhancement → Structured output generation
- Clean error handling with descriptive messages for unsupported combinations

#### Test Results
✅ Tools-only mode: Works correctly  
✅ Structured output-only mode: Works correctly  
✅ **NEW**: Hybrid mode (tools + structured output): Now works correctly  
✅ Backward compatibility: All existing functionality preserved  
✅ Error handling: Clear messages for unsupported streaming + hybrid combination

## [2.3.4] - 2025-10-14

### Added

#### State-of-the-Art GitHub Pages Website
- **Professional Website**: Created comprehensive GitHub Pages website at `https://lpalbou.github.io/AbstractCore/`
- **Modern UI/UX**: Responsive design with dark/light theme toggle, smooth animations, and mobile-first approach
- **Interactive Features**: Code block copy functionality, smooth scrolling navigation, and dynamic theme switching
- **Provider Showcase**: Visual display of all supported LLM providers (OpenAI, Anthropic, Ollama, MLX, LMStudio, HuggingFace)
- **SEO Optimization**: Complete sitemap.xml, robots.txt, and meta tags for search engine visibility
- **LLM Integration**: Added `llms.txt` and `llms-full.txt` files for enhanced LLM compatibility and content discovery

#### Comprehensive Tool Calling Documentation
- **New Documentation**: Created `docs/tool-calling.md` with complete coverage of the tool calling system
- **Rich Decorator Examples**: Documented the full capabilities of the `@tool` decorator including metadata injection
- **Architecture-Aware Formatting**: Explained how tool definitions adapt to different model architectures (Qwen, LLaMA, Gemma)
- **Tool Syntax Rewriting**: Integrated comprehensive documentation of Tag Rewriter and Syntax Rewriter systems
- **Real-World Examples**: Showcased actual tools from `common_tools.py` with full metadata and system prompt integration

### Enhanced

#### Documentation Consolidation and Cleanup
- **Professional Tone**: Removed pretentious language, excessive emojis, and marketing hype from all documentation
- **Consolidated Content**: Merged `tool-syntax-rewriting.md` into comprehensive `tool-calling.md` documentation
- **Fixed Cross-References**: Updated all internal links in README.md, docs/README.md, and getting-started.md
- **Consistent Styling**: Standardized documentation format and removed redundant content
- **HTML Documentation**: Created HTML versions of all documentation for the GitHub Pages website

#### Website Architecture
- **Static Site Generation**: Pure HTML/CSS/JavaScript implementation for maximum performance and compatibility
- **Asset Organization**: Structured asset directory with optimized SVG logos and provider icons
- **GitHub Pages Optimization**: Added `.nojekyll` file and proper CNAME configuration for custom domains
- **Documentation Integration**: Seamless integration between website and documentation with consistent navigation

### Technical

#### Files Added
- `index.html`: Main landing page with hero section, features showcase, and provider display
- `assets/css/main.css`: Comprehensive styling with CSS variables for theming and responsive design
- `assets/js/main.js`: Interactive functionality including theme switching and mobile navigation
- `llms.txt`: Concise LLM-friendly project overview with key documentation links
- `llms-full.txt`: Complete documentation content aggregated for LLM consumption
- `docs/tool-calling.html`: HTML version of comprehensive tool calling documentation
- `robots.txt` and `sitemap.xml`: SEO optimization files for search engine discovery

#### Documentation Updates
- Enhanced `docs/tool-calling.md` with complete `@tool` decorator capabilities and real-world examples
- Updated README.md, docs/README.md, and docs/getting-started.md with professional tone and correct links
- Removed redundant `docs/tool-syntax-rewriting.md` after content integration
- Fixed all cross-references and internal navigation links

#### GitHub Pages Deployment
- Created clean `gh-pages` branch with optimized website content
- Implemented proper GitHub Pages configuration with SEO optimization
- Added comprehensive LLM compatibility files for enhanced discoverability
- Structured deployment ready for custom domain configuration

### Impact
- **Enhanced Developer Experience**: Professional website provides clear project overview and easy navigation
- **Improved Documentation Quality**: Consolidated, professional documentation without redundancy or pretentious language
- **Better LLM Integration**: Structured `llms.txt` files enable better LLM understanding and interaction with the project
- **Increased Discoverability**: SEO-optimized website improves project visibility and accessibility
- **Comprehensive Tool Documentation**: Complete coverage of tool calling system with practical examples and architecture details

## [2.3.3] - 2025-10-14

### Fixed

#### ONNX Runtime Warning Suppression
- **Problem**: ONNX Runtime displayed verbose CoreML execution provider warnings on macOS during embedding model initialization
- **Solution**: Added ONNX Runtime log level configuration in `_suppress_onnx_warnings()` to suppress harmless informational messages
- **Impact**: Cleaner console output during embedding operations while preserving debugging capability via `ABSTRACTLLM_ONNX_VERBOSE=1` environment variable
- **Technical**: Set `onnxruntime.set_default_logger_severity(3)` to suppress warnings that don't affect performance or quality

## [2.3.2] - 2025-10-14

### Fixed

#### Critical Ollama Endpoint Selection Bug
- **Problem**: Ollama provider was generating excessively verbose responses (1000+ characters for simple questions like "What is 2+2?")
- **Solution**: Updated endpoint selection logic to use `/api/chat` by default, following Ollama's API design recommendations
- **Impact**: Reduced response length from 977+ characters to 15 characters for simple queries, eliminated "infinite text" generation issue
- **Technical**: Modified `_generate_internal()` method to use `use_chat_format = tools is not None or messages is not None or True` for proper endpoint routing

#### Session Serialization Parameter Consistency
- **Problem**: Inconsistent parameter naming between `session.add_message()` using `name` and `session.generate()` using `username`
- **Solution**: Standardized both methods to use `name` parameter, aligning with `session_schema.json` specification
- **Impact**: Consistent API across session methods, improved developer experience

#### Tool Execution Results in Live Sessions
- **Problem**: Tool execution results were missing from chat history during live CLI sessions but appeared after session reload
- **Solution**: Modified `_execute_tool_calls()` in CLI to explicitly add `role="tool"` messages with execution metadata
- **Impact**: Tool results now immediately available to assistant during conversation, consistent behavior between live and serialized sessions

#### Common Tools Defensive Programming
- **Problem**: `list_files` and `search_files` tools failed with type errors when `head_limit` parameter was passed as string
- **Solution**: Added defensive type conversion with fallback to default values on `ValueError`
- **Impact**: Improved tool reliability and error handling

### Enhanced

#### Comprehensive Session Management System
- **Session Serialization**: Complete session state preservation including provider, model, parameters, system prompt, tool registry, and conversation history
- **Optional Analytics**: Added `generate_summary()`, `generate_assessment()`, and `extract_facts()` methods for session-level insights
- **Versioned Schema**: Implemented `session-archive/v1` format with JSON schema validation in `abstractcore/assets/session_schema.json`
- **CLI Integration**: Added `/save <file> [--summary] [--assessment] [--facts]` and `/load <file>` commands with optional analytics generation
- **Backward Compatibility**: Graceful handling of legacy session formats during load operations

#### Enhanced CLI User Experience
- **Improved Help System**: Comprehensive, aesthetically pleasing help text with detailed command documentation and usage examples
- **Tool Integration**: Added `search_files` tool to CLI with full documentation and status reporting
- **Better Banner**: Informative startup banner with quick commands and available tools overview
- **Parameter Documentation**: Clear documentation of `/save` command options and usage patterns

#### Metadata System Redesign
- **Extensible Metadata**: Moved `name` field into `metadata` dictionary for better extensibility
- **Location Support**: Added `location` property backed by `metadata['location']` for geographical context
- **Property-Based Access**: Clean API with `message.name` and `message.location` properties while maintaining metadata flexibility
- **Backward Compatibility**: Automatic migration of legacy `name` field to `metadata['name']` during deserialization

### Technical

#### Files Modified
- `abstractcore/providers/ollama_provider.py`: Fixed endpoint selection logic to use `/api/chat` by default
- `abstractcore/core/session.py`: Enhanced serialization, standardized parameter naming, added analytics methods
- `abstractcore/core/types.py`: Redesigned metadata system with property-based access
- `abstractcore/utils/cli.py`: Improved help system, added tool integration, enhanced save/load commands
- `abstractcore/tools/common_tools.py`: Added defensive programming for parameter type handling
- `abstractcore/assets/session_schema.json`: Created comprehensive JSON schema for session validation
- `docs/session.md`: New documentation explaining session management and serialization benefits

#### Test Results
✅ Ollama responses now concise (15 chars vs 977+ chars previously)  
✅ Session serialization preserves complete state including analytics  
✅ Tool execution results properly integrated into live chat history  
✅ Parameter consistency across all session methods  
✅ Defensive tool parameter handling prevents type errors  
✅ Backward compatibility maintained for existing session files

## [2.3.0] - 2025-10-12

### Major Changes

#### Server Simplification and Enhancement
- Simplified server implementation in `abstractcore/server/app.py` (reduced from ~4000 to ~1500 lines)
- Removed complex model discovery in favor of direct provider queries
- Added comprehensive endpoint documentation with OpenAI-style descriptions
- Enhanced request/response models with detailed parameter descriptions and examples

#### Multi-Provider Embedding Support
- `EmbeddingManager` now supports three providers: HuggingFace, Ollama, and LMStudio
- Unified embedding API across all providers with automatic format conversion
- Provider-specific caching for isolation and performance
- Backward compatible with existing HuggingFace-only code (default provider)

#### Tool Call Syntax Rewriting
- Added `syntax_rewriter.py` for server-side tool call format conversion
- Supports multiple formats: OpenAI, Codex, Qwen3, LLaMA3, Gemma, XML
- Automatic format detection based on headers, user-agent, and model name
- Enables seamless integration with agentic CLIs (Codex, Crush, Gemini CLI)

#### Model Discovery and Filtering
- Added `/v1/models?type=text-embedding` endpoint for filtering embedding models
- Heuristic-based model type detection (embedding vs text-generation)
- Embedding patterns: "embed", "all-minilm", "bert-", "-bert", "bge-", "gte-", etc.
- Provider-specific model filtering via query parameters

### Server Enhancements

#### API Endpoints
- Enhanced `/v1/embeddings` endpoint with multi-provider support
- Added `type` parameter to `/v1/models` for model type filtering (text-generation/text-embedding)
- Improved `/v1/chat/completions` with comprehensive parameter documentation
- Added `/{provider}/v1/chat/completions` for provider-specific requests
- Enhanced `/v1/responses` endpoint for agentic CLI compatibility
- Updated `/providers` endpoint with detailed provider information

#### Request/Response Models
- Added detailed field descriptions and examples to all Pydantic models
- `EmbeddingRequest`: Comprehensive parameter explanations using OpenAI reference style
- `ChatCompletionRequest`: Enhanced with field-level documentation and examples
- `ChatMessage`: Detailed role and content descriptions with use cases
- Default examples updated to use working models

#### Format Conversion
- Automatic tool call format conversion for different agentic CLIs
- Support for custom tool call tags via `agent_format` parameter
- Configurable tool execution (server-side vs client-side)
- Environment variable configuration for default formats

### Core Library Improvements

#### Embeddings
- Provider parameter added to `EmbeddingManager.__init__()` (default: "huggingface")
- `embed()` and `embed_batch()` methods now delegate to provider-specific implementations
- Ollama provider: Added `embed()` method using `/api/embeddings` endpoint
- LMStudio provider: Added `embed()` method using `/v1/embeddings` endpoint
- Cache naming includes provider for proper isolation

#### Providers
- Enhanced provider base classes with improved error handling
- Better streaming support across all providers
- Consistent timeout handling and retry logic
- Improved tool call detection and parsing

#### Exception Handling
- Added `UnsupportedProviderError` for better error messages
- Enhanced exception types for embedding-specific errors
- Improved error context and debugging information

### Documentation Overhaul

#### Consolidated Documentation
- Merged `common-mistakes.md` into `troubleshooting.md` with cross-references
- Merged `server-api-reference.md` into simplified `server.md` (1006 → 479 lines)
- Created comprehensive `docs/README.md` as navigation hub
- Removed redundant documentation files (8 files consolidated)

#### New Documentation
- Created `tool-syntax-rewriting.md` covering both tag and syntax rewriters
- Enhanced `embeddings.md` with multi-provider support and examples
- Updated `architecture.md` with server architecture and present-tense language
- Improved `getting-started.md` with comprehensive tool documentation

#### Documentation Organization
- Moved `basic-*.md` files to `docs/apps/` subdirectory
- Created `docs/archive/` for superseded documentation
- Added `docs/archive/README.md` explaining archived content
- Updated all cross-references across documentation

#### Documentation Style
- Removed historical/refactoring language ("replaced", "improved", "before/after")
- Converted all documentation to present tense
- Focused on current capabilities and actionable content
- Simplified language for clarity and accessibility

#### Root README Updates
- Added clearer distinction between core library and optional server
- Enhanced documentation section with better organization
- Added "Architecture & Advanced" section
- Improved Quick Links with comprehensive navigation

### Technical Improvements

#### Code Quality
- Removed unused `simple_model_discovery.py` module
- Cleaned up temporary debug files and scripts
- Removed integration.py tool module (functionality moved to providers)
- Better separation of concerns between core and server

#### Testing
- Added comprehensive tests for embedding providers
- Enhanced server endpoint testing
- Improved tool call syntax rewriting tests
- Better test coverage for multi-provider scenarios

### Breaking Changes
None. All changes are backward compatible with version 2.2.x.

### Migration Guide

#### For Embedding Users
If you were using embeddings, no changes needed. The default behavior remains HuggingFace.

To use other providers:
```python
from abstractcore.embeddings import EmbeddingManager

# HuggingFace (default, unchanged)
embedder = EmbeddingManager(model="sentence-transformers/all-MiniLM-L6-v2")

# Ollama (new)
embedder = EmbeddingManager(model="granite-embedding:278m", provider="ollama")

# LMStudio (new)
embedder = EmbeddingManager(model="text-embedding-all-minilm-l6-v2-embedding", provider="lmstudio")
```

#### For Server Users
Server API endpoints remain compatible. New features:
- Use `?type=text-embedding` to filter embedding models
- Use `agent_format` parameter for custom tool call formats
- Environment variables for default configuration

#### For Documentation Users
- Use `docs/server.md` instead of `server-api-reference.md`
- Use `docs/troubleshooting.md` for all troubleshooting (includes common mistakes)
- Use `docs/README.md` as navigation hub
- Reference `prerequisites.md` instead of deleted `providers.md`

## [2.2.4] - 2025-10-10

### Fixed
- **ONNX Optimization and Warning Management**: Improved embedding performance and user experience
  - **Smart ONNX Model Selection**: EmbeddingManager now automatically selects optimized `model_O3.onnx` for better performance
  - **Warning Suppression**: Eliminated harmless warnings from PyTorch 2.8+ and sentence-transformers during model loading
  - **Graceful Fallbacks**: Multiple fallback layers ensure reliability (optimized ONNX → basic ONNX → PyTorch)
  - **Performance Improvement**: ONNX optimization provides significant speedup for batch embedding operations
  - **Clean Implementation**: Conservative approach with minimal code changes (40 lines) for maintainability

### Technical
- Added `_suppress_onnx_warnings()` context manager to handle known harmless warnings
- Added `_get_optimal_onnx_model()` function for intelligent ONNX variant selection
- Enhanced `_load_model()` with multi-layer fallback strategy and clear logging
- Zero breaking changes - all improvements are additive with sensible defaults

## [2.2.3] - 2025-10-10

### Fixed
- **Installation Package [all] Extra**: Fixed `pip install abstractcore[all]` to truly install ALL modules
  - **Issue**: The `[all]` extra was missing development dependencies (dev, test, docs)
  - **Solution**: Updated `[all]` extra to include complete dependency set (12 total extras)
  - **Coverage**: Now includes all providers, features, and development tools
    - **All Providers** (6): openai, anthropic, ollama, lmstudio, huggingface, mlx
    - **All Features** (3): embeddings, processing, server
    - **All Development** (3): dev, test, docs
  - **Impact**: Users can now confidently use `abstractcore[all]` for complete installation without missing dependencies

### Technical
- **Comprehensive Installation**: `pip install abstractcore[all]` now installs 12 dependency groups
- **Development Ready**: Includes all testing frameworks (pytest-cov, responses), code tools (black, mypy, ruff), and documentation tools (mkdocs)
- **Verified Configuration**: All referenced extras exist and are properly defined with no circular dependencies

## [2.2.2] - 2025-10-10

### Added
- **LLM-as-a-Judge**: Production-ready objective evaluation with structured assessments
  - **BasicJudge** class for critical assessment with constructive skepticism
  - **Multiple file support** with sequential processing to avoid context overflow
  - **Global assessment synthesis** for multi-file evaluations (appears first, followed by individual file results)
  - **Enhanced assessment structure** with judge summary, source reference, and optional criteria details
  - **9 evaluation criteria**: clarity, simplicity, actionability, soundness, innovation, effectiveness, relevance, completeness, coherence
  - **CLI with simple command**: `judge file1.py file2.py --context="code review"` (console script entry point)
  - **Flexible output formats**: JSON, plain text, YAML with structured scoring (1-5 scale)
  - **Optional global assessment control**: `--exclude-global` flag for original list behavior

### Enhanced
- **Built-in Applications**: BasicJudge added to production-ready application suite
  - **Structured output integration** with Pydantic validation and FeedbackRetry for validation error recovery
  - **Chain-of-thought reasoning** for transparent evaluation with low temperature (0.1) for consistency
  - **Custom criteria support** and reference-based evaluation for specialized assessment needs
  - **Comprehensive error handling** with graceful fallbacks and detailed diagnostics

### Documentation
- **Complete BasicJudge documentation**: Enhanced `docs/basic-judge.md` with API reference, examples, and best practices
  - **Real-world examples**: Code review, documentation assessment, academic writing evaluation, multiple file scenarios
  - **CLI parameter documentation** with practical usage patterns and advanced options
  - **Global assessment examples** showing synthesis of multiple file evaluations
- **Updated README.md**: Added BasicJudge to built-in applications with 30-second examples
- **Internal CLI integration**: Added `/judge` command for conversation quality evaluation with detailed feedback

### Technical
- **Context overflow prevention**: Optimized global assessment prompts to work within model context limits
- **Production-grade architecture**: Proper Pydantic integration, sequential file processing, backward compatibility
- **Console script integration**: Simple `judge` command available after package installation (matches `extractor`, `summarizer`)
- **Full backward compatibility**: All existing functionality preserved, optional features clearly marked

## [2.2.1] - 2025-10-10

### Enhanced
- **Timeout Configuration**: Unified timeout management across all components
  - Updated default HTTP timeout from 180s to 300s (5 minutes) for better reliability with large models
  - All providers now consistently inherit timeout from base configuration
  - Server endpoints updated to use unified 5-minute default
  - Improved handling of large language models (36B+ parameters) that require longer processing time

- **Extractor CLI Improvements**: Enhanced command-line interface for knowledge graph extraction
  - Added `--timeout` parameter with proper validation (30s minimum, 2 hours maximum)
  - Users can now configure timeout for large documents and models: `--timeout 3600` for 60 minutes
  - Improved error messages for timeout validation
  - Better support for processing large documents with resource-intensive models

### Fixed
- **BasicExtractor JSON-LD Consistency**: Resolved structural inconsistencies in knowledge graph output
  - Fixed JSON-LD reference normalization where some providers generated string references instead of proper object format
  - Corrected refinement prompt to match initial extraction format exactly (`@type: "s:Relationship"` vs `@type: "r:provides"`)
  - Added missing `s:name` and `strength` fields in relationship refinement
  - All providers now generate consistent, properly structured JSON-LD output

- **Cross-Provider Compatibility**: Improved extraction reliability across different LLM providers
  - LMStudio models now generate proper JSON-LD object references through automatic normalization
  - Reduced warning noise by converting normalization messages to debug level
  - Enhanced iterative refinement to follow exact same structure rules as initial extraction

### Technical
- **Centralized Timeout Management**: All timeout configuration now emanates from `base.py`
  - Providers inherit timeout via `self._timeout` from BaseProvider class
  - Factory system properly propagates timeout parameters through `**kwargs`
  - No hardcoded timeout values remain in provider implementations
  - Consistent 300-second default across HTTP clients, tool execution, and embeddings

### Documentation
- **Updated Model References**: Modernized documentation to use current recommended models
  - Updated `docs/getting-started.md` to use `qwen3:4b-instruct-2507-q4_K_M` (default) and `qwen3-coder:30b` (premium)
  - Replaced outdated `qwen2.5-coder:7b` references throughout getting started guide
  - Added proper cross-references to reorganized documentation (`server.md`, `acore-cli.md`)
  - Enhanced "What's Next?" section with links to universal API server and CLI documentation

- **Cross-Reference Validation**: Verified all documentation links and anchors
  - Confirmed `docs/prerequisites.md` section anchors match README.md references
  - Validated provider setup links point to correct sections (#openai-setup, #anthropic-setup, etc.)
  - Ensured consistent documentation structure across all guides

## Previous Versions

Previous version history is available in the git commit log.
