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
