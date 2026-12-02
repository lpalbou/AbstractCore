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
  or a host's `music_model_id`) went to the highest-priority backend (ACE-Step), which then refused it. Now what
  the request names wins over what the host stores: the request's `provider`/`backend`, else the request's
  `model` (which selects its declaring backend whatever the host's preference or stored `output.music` route;
  the preference only picks among several declaring backends or receives a checkpoint no backend declares),
  else the host's backend preference, else the host's `music_model_id`, else the highest priority. A model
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
  - **Known limit**: AbstractMusic 0.2.1 itself refuses a library call routed away from a host preference
    written as a SHORT name (`music_backend="acestep"` with `model="AbstractFramework/minimax-music3-8bit"`),
    in its own guard for older AbstractCore versions; with the full id, and on the server (which hands the
    plugin the resolved id), the request runs on the model's backend.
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
  `minimax-music3` (28.6 GB, partial by design) and any backend AbstractCore has no row for, it refuses and
  points at AbstractMusic's own `--download`.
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
