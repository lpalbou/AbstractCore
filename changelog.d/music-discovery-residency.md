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
