### Changed

- **Music docs describe the backends AbstractMusic registers today** (`README.md`, `docs/capabilities.md`,
  `docs/server.md`). No music backend is chosen for a request: it names one (`provider`, any name the
  plugin registers, now including `acestep15` and `heartmula`) or a model one backend declares, or the host
  sets `music_backend`. The hosted ACE Music service is retired: the remote backends are `elevenlabs-music`
  and `acemusic` with a self-hosted server URL. The `/v1/audio/music` table lists the typed request fields
  the song models take (`positive_styles`, `negative_styles`, `bpm`, `keyscale`, `timesignature`,
  `vocal_language`, `composition_plan`, `negative_prompt`); the server already forwarded them.

### Fixed

- **The AbstractMusic selection tests follow the plugin's engine table** (`tests/test_music_backend_selection_abstractmusic.py`).
  Two tests asserted the 0.3.0 inventory (seven backends, four download plans) and failed with
  abstractmusic 0.4.0 and later, which register `acestep15` and `heartmula`; they now read
  `abstractmusic.engines.ENGINES` (0.6.0) and skip on an older AbstractMusic.
