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
