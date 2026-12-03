### Changed

- **A backend preference that selects no registered backend is an error, never another backend**
  (`capabilities/registry.py`, `core/interface.py`). Up to 2.41.0 a preference that did not name a registered
  backend id was ignored and the highest-priority backend served instead, with no error: for example
  `create_llm(..., music_backend="minimax-music3")` generated with `abstractmusic:acemusic`, a remote service. Now
  every preference resolves against the backends that are registered, for every capability (voice, audio, vision,
  music, scene3d, camera), and one that selects none raises `CapabilityUnavailableError` naming the preference,
  where it was set, and the registered backends. This applies to `create_llm(..., music_backend=...)`,
  `capabilities_preferred_backends={...}`, `CapabilityRegistry(..., preferred_backends=...)`,
  `registry.set_preferred_backend(...)` (new optional `source=`, named in the error) and the
  `audio.stt_backend_id` setting (`abstractcore config --set-stt-backend-id`). `llm.capabilities.status()` reports
  the error as `selection_error` and `selected_backend: null`. With no preference, the highest-priority backend
  still serves.
  - **Migration**: a preference that was misspelled, or names a plugin that is not installed, used to be ignored
    and now fails at the first use of that capability. Correct it to one of the ids the error lists, or remove it
    to keep the highest-priority backend. AbstractRuntime's discovery registry reads its preferences from
    `ABSTRACTCORE_VOICE_BACKEND`, `ABSTRACTCORE_AUDIO_BACKEND`, `ABSTRACTCORE_VISION_BACKEND` and
    `ABSTRACTCORE_MUSIC_BACKEND`: the same rule applies to them.

### Fixed

- **A music or 3D backend is selectable by name as soon as its plugin registers it** (`capabilities/registry.py`,
  `capabilities/backend_selectors.py`, `capabilities/music_selectors.py`, `capabilities/scene3d_selectors.py`,
  `server/audio_endpoints.py`, `config/model_materializer.py`). Selectors were checked against a list kept in
  AbstractCore, so `llm.music.generate(..., provider="minimax-music3")`, `/v1/audio/music` with
  `"provider": "minimax-music3"` and `/minimax-music3/v1/audio/music` were refused as unknown although
  AbstractMusic 0.1.18 registers `abstractmusic:minimax-music3`, and a `create_llm(..., music_backend=...)` short
  name for it fell back to another backend (see Changed). Selectors now resolve against the registered backends: a
  full id (`abstractmusic:minimax-music3`), or a short name (`minimax-music3`) when exactly one registered id ends
  with it (two or more is an error that names them); abstract3d's aliases (`trellis2`, `step1x`, `hunyuan3d`)
  select their target when it is registered. A name that selects nothing raises and lists the registered backends;
  the server answers 400 with that list, or 501 for a backend AbstractMusic provides that this install does not
  register (it used to list a fixed set of names). The server now checks the music credentials before resolving
  the selector, so a request refused for credentials (401) is not told which backends exist. For music, `backend`
  is now a synonym of `provider` on every path (`llm.music.generate(...)`, `output={"modality": "music", ...}`,
  the `/v1/audio/music` body), where it used to be refused as a legacy field; two that name different backends
  are refused; `music_backend` stays the host's configuration key and is refused as a request field.
- **A music model selects the backend that declares it** (`capabilities/registry.py`,
  `capabilities/backend_selectors.py`, `core/interface.py`). Up to 2.41.0 a model named with no backend
  (`llm.music.t2m(prompt, model="AbstractFramework/minimax-music3-8bit")`, `/v1/audio/music` with only `"model"`,
  or a host's `music_model_id`) went to the highest-priority backend (ACE-Step), which then refused it. Now one
  rule picks the backend of every call (`select_backend_id`): what the REQUEST names, then what the HOST was
  constructed with, then a stored route or the default, a lower level never overriding a higher one: the
  request's `provider`/`backend`, else the request's `model` (which selects its declaring backend), else the
  host's backend preference, else the host's `music_model_id`, else the configured `output.music` /
  `output.scene3d` route (whose provider used to become a per-request provider and replace the host's named
  backend, even with a remote one), else the highest priority. A model
  selects the one registered backend that declares it, read from the plugin's own discovery records (`provider_details`, else `list_models`; they list
  models that are not downloaded yet, so such a model reaches its backend and fails there with that backend's
  missing-weights error). A model no backend declares, or that several declare, raises
  `CapabilityUnavailableError` naming the model, where it was set, and the declared models or the candidates. A
  named backend (per call or preference) with a model another backend declares is refused, whatever the host
  configuration says (the server used to copy a request's model into the host's `music_model_id`, which let
  ACE-Step accept a MiniMax-Music3 model). New registry API: `select_backend_id(capability, backend=, model=)`,
  `resolve_backend_for_model(...)`, `declared_models(capability)`, `set_preferred_model(...)`, and the
  `preferred_models=` / `preferred_model_sources=` constructor arguments; `music.t2m(...)` now routes like
  `music.generate(...)`.
  - A stated preference is kept as the registered id it selects, and written back as that id into the host's
    own `music_backend` / `capabilities_preferred_backends['music']` keys: AbstractMusic 0.2.1 reads them and
    refused a call routed away from a short name with a false "fell back" message.
  - **Migration**: a host that sets `music_model_id` to a checkpoint no backend declares (a fine-tune for
    ACE-Step, a Diffusers repo) without a `music_backend` used to run it on the highest-priority backend; it now
    fails and must name the backend (`music_backend="acestep"`, `music_backend="diffusers"`). Declarations are
    read once per registry from backends built with an empty configuration; AbstractMusic's discovery imports no
    model runtime and opens a connection only to probe a remote music service whose API key is set in the
    process environment.
- **The weights probe and the download of a music backend follow the plugin** (`config/model_materializer.py`).
  The probe (`abstractcore models status`, the console's Weights cell) recognises every local music backend
  AbstractMusic registers; for a model the backend declares, the plugin's own judgement of usable weights
  decides (`metadata.cached_models`), so a MiniMax-Music3 repository downloaded only in part is reported absent
  with the plugin's reason instead of installed. Which music backends are remote services is read from their
  records, not from a list in AbstractCore. `abstractcore models download` fetches a music backend only where a
  whole Hugging Face repository is its download (`acestep`, `stable-audio`, `stable-audio-3`); for
  any other music backend (MiniMax-Music3 downloads part of its repository by design; AbstractCore has no hook to
  ask a plugin what to fetch), it refuses and
  points at AbstractMusic's own `--download`. The materializer reads registered backends from one registry per
  process (`capability_view()`, `invalidate_capability_view()`), not one per probe.
- **What ran reaches the caller** (`capabilities/registry.py`, `providers/base.py`, `server/audio_endpoints.py`).
  The music facade wrapped a backend's bytes as `{"data", "backend_id"}` and dropped their `.metadata`, and the
  library read no metadata from bytes or from an artifact a plugin stored itself, whose result was then reported
  as the DEFAULT backend's. Now `GeneratedItem.metadata` carries the backend's own report (AbstractMusic:
  `model_id`, `model_id_source`, `backend`, `runtime`, `settings_sources`), `backend_id`/`provider`/`model` name
  what ran, and `/v1/audio/music` adds `X-AbstractCore-Music-Backend`, `X-AbstractCore-Music-Model` and
  `X-AbstractCore-Music-Metadata` response headers (the body is unchanged). A call that names nothing still gets
  the backend's result unchanged from `llm.music.generate(...)`.
- **No music format is forced** (`providers/base.py`, `server/audio_endpoints.py`). `output={"modality": "music"}`
  and `/v1/audio/music` sent `format="wav"` when none was named, which ElevenLabs Music (MP3 only) refuses. Now no
  format is sent unless named; the result's MIME type is reported (the backend's, else read from the bytes).
- **A media-only host no longer offers a text service it cannot run** (`capabilities/host.py`,
  `providers/capability_host.py`). `create_capability_host()` handed plugins a host text service that refuses
  every request, so AbstractMusic's planner (on by default) failed every music request made through it unless
  the caller sent `planning=False`. A host whose owner sets `host_text_generation_available = False` now offers
  none, and the plugin uses its deterministic planner.
- **Music discovery lists every registered backend** (`capabilities/registry.py`). `available_providers("music")`,
  `list_models("music")` and `llm.music.provider_details()` asked only the selected backend, so a second plugin's
  music backends were not listed. They now ask one backend per plugin answer group (AbstractMusic answers for its
  seven backends at once) and merge the records.
- **Selectors are checked by type and place** (`capabilities/registry.py`, `core/interface.py`,
  `server/audio_endpoints.py`, `server/scene3d_endpoints.py`). A non-string or blank selector (a list, a number,
  `"  "`), the keywords `backend_id` / `provider_id` / `engine`, a selector in the server's query string and a
  miscased body field (`Provider`) used to be ignored and the default backend served; they are refused by name
  (an empty string still means "not named"). `music.t2m(provider=...)` is resolved like `generate`. A preference
  of None or "" means "no preference"; a non-string preference or an unknown capability key (`"Music"`) raises
  `ValueError`. Two registered ids equal after normalization, or a bare id equal to another's short name, are an
  ambiguity error. `/{provider}/v1/scene3d/generations` refuses an unknown prefix and a prefix that disagrees with
  the body `provider` (400; an unknown name used to be 501).
- **Discovery answers with a bad preference** (`capabilities/registry.py`, `server/app.py`). A preference or route
  that selects nothing made `available_providers`, `list_models`, `list_operations` and the server's discovery
  routes fail for every family; they now list what is registered and report the problem
  (`registry.selection_problem(capability)`, `selection_error` in the server payloads). Generation still refuses.
- **The server follows its configuration while it runs** (`server/audio_endpoints.py`). The shared capability host
  kept the configured route for the life of the process (a removed remote route kept running, a changed one
  failed with HTTP 500 until a restart); it is rebuilt when the configuration changes.

- **A refusal contract the layers above can read** (`capabilities/backend_selectors.py`, `capabilities/registry.py`,
  `server/audio_endpoints.py`, `server/scene3d_endpoints.py`). Every selection refusal is a `BackendSelectorError`
  or `ModelSelectorError` carrying `request_refused = True`, `named_by` (`request`, `host`, `stored_route`) and
  `named_by_source`; a `CapabilityUnavailableError` that re-raises one carries the same attributes and keeps it
  as `__cause__`. "Not installed" and "failed to initialize" carry none. The server maps the attribute (also on a
  plugin's own exceptions) to 400, or 409 when the server's configuration named the refused value, and no longer
  infers it from class names or messages. A request naming a backend this install does not register is now 400
  (was 501).

- **Static model declarations** (`capabilities/registry.py`). A plugin declares the models of each backend at
  registration (`registry.declare_models(capability, backend_id, models, *, remote=None)`); `declared_models()`
  uses that declaration without building or asking the backend, so routing a request by its model builds only the
  selected backend and makes no network attempt, even with a remote service's API key in the environment.
  Backends without a declaration are still asked through discovery. A stored route whose provider or model is not
  a string is refused by name (`BackendSelectorError`, `named_by="stored_route"`) instead of being dropped.

### Removed

- **Music behaviour from the environment** (`server/audio_endpoints.py`). `ABSTRACTMUSIC_BACKEND`,
  `ABSTRACTMUSIC_MODEL_ID`, `ABSTRACTMUSIC_DEVICE`, `ABSTRACTMUSIC_TORCH_DTYPE`, `ABSTRACTMUSIC_PIPELINE_CLASS`,
  `ABSTRACTMUSIC_NUM_INFERENCE_STEPS`, `ABSTRACTMUSIC_DURATION_S`, `ABSTRACTMUSIC_GUIDANCE_SCALE`,
  `ABSTRACTMUSIC_TEXT_PLANNER`, `ABSTRACTMUSIC_REVISION` (and `ABSTRACTCORE_MUSIC_BACKEND`) no longer configure the
  server: environment variables carry credentials only. A stray one is ignored and listed as
  `ignored_environment` in the music discovery payloads. Use `abstractcore config` (`output.music`). The
  `ABSTRACTVOICE_*` equivalents still apply (deprecated, unchanged here).
- **A table of model families in the music facade** (`capabilities/registry.py`): the hard-coded Stable Audio /
  Stable Audio 3 mismatch check is replaced by the declaration rule (a named backend and a model another
  registered backend declares are refused).

### Changed (second review)

- **One decider for the backend and the model** (`capabilities/registry.py`). `CapabilityRegistry.select(...)`
  returns `BackendSelection(backend_id, model)`; the music and scene3d facades hand the backend that model only.
  The model handed over is the highest-level one the backend can run (one it declares, or any when its
  declaration is empty or absent): a host `music_model_id` of another backend never refuses a request naming its
  backend. A model declared by none goes to the host's preference, else the route's backend, only when that
  backend runs any checkpoint. A request naming a backend and a model it cannot run is refused.
- **The stored route is applied once, beside the request** (`core/generate_contract.py`, `providers/base.py`,
  `server/audio_endpoints.py`). The server no longer copies `output.music` into `music_backend` /
  `music_model_id` (a route with a model refused every request naming another backend); the route is no longer
  written into the request's spec (`_route_supplied` removed); the runners pass it as `stored_route=StoredRoute(...)`.
- **Declarations only from registration** (`capabilities/registry.py`). The discovery fallback that built every
  undeclared backend with an empty owner is removed: a backend that declares nothing is never selected by a model.
  `declare_models` replaces on a second call; an exact registered id always selects itself.
- **One way to raise a refusal, one reader** (`capabilities/backend_selectors.py`): `selection_refusal(...)`
  raises, `refusal_attributes(error)` reads (explicit cause chain, `request_refused is True`). The server's refusal
  body is `{"error": {"message", "type": "request_refused", "code", "request_refused": true, "named_by",
  "named_by_source"}}`.
- **Preferences are checked when used** (`capabilities/registry.py`, `core/interface.py`). No fixed list of
  capability families: a preference for a capability a plugin registers is valid; one for a capability nothing
  registers is listed as `unused_preferences` in `status()`. The host's config keys are never rewritten (the
  write-back for AbstractMusic 0.2.1 is removed; the floor is `abstractmusic>=0.2.2`).
- **Discovery asks one backend per registering plugin** for every capability (no per-family special case).
- **The server reuses its backends** (`server/audio_endpoints.py`): a request naming a backend or a model uses the
  shared core (its backend built once); per-request cores only for load-time options (`device`, `torch_dtype`,
  `pipeline_class`, `revision`, `text_planner`) or a caller key; the configuration fingerprint compares values (a
  list-valued option no longer rebuilds the core on every call). Its capability core offers no host text service.
- **Result headers are bounded and sanitized**: printable ASCII (non-ASCII percent-encoded), Backend and Model at
  most 1 KiB, Metadata at most 4 KiB (left out when larger), the content type `type/subtype` or
  `application/octet-stream`; a reporting problem never fails a finished generation. `model` is what the backend
  reported, never the request's model echoed (that one is `metadata["requested_model"]`).

