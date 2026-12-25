### Fixed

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
