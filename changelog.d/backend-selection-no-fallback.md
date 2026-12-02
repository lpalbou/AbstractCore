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
  the selector, so a request refused for credentials (401) is not told which backends exist. The weights probe
  (`abstractcore models status`, the console's Weights cell) recognises every local music backend AbstractMusic
  registers, so an `output.music` route on `minimax-music3` / `MiniMaxAI/MiniMax-Music3` is checked against the
  Hugging Face cache instead of answering "no local-weights probe".
