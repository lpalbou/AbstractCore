### Added

- **A recommended sound-effect model: MOSS-SoundEffect v2.0 (Apache-2.0) on AbstractMusic's own
  runtime** (`config/capability_defaults.py`, `config/recommendations.py`, `config/route_engines.py`,
  `assets/model_downloads_catalog.json`, `docs/recommended-models.md`). `output.sound` recommends
  `moss-soundeffect` with `OpenMOSS-Team/MOSS-SoundEffect-v2.0`: 1 to 30 s of 48 kHz mono sound from a
  text description in any language its tokenizer covers, with a negative prompt. Like music it is a
  recommendation you apply yourself (`abstractcore config set-default output.sound --provider
  moss-soundeffect --model OpenMOSS-Team/MOSS-SoundEffect-v2.0`, then `abstractcore models download
  moss-soundeffect OpenMOSS-Team/MOSS-SoundEffect-v2.0`, 11.2 GB). The row is fit-gated on the memory
  AbstractMusic measured on Apple MPS (6.6 GB of weights resident, 12.4 GB at the peak of a request):
  recommended from a 24 GB Mac and on a 16 GB NVIDIA GPU, on a GPU only; where it does not fit the
  entry names AbstractMusic's smaller Stable Audio 3 Small SFX. `abstractcore models recommendations`
  and its JSON (`model_recommendations_v1`) gain the `sound` capability (route `output.sound`).

### Changed

- **Requires `abstractmusic>=0.7.0`** (`pyproject.toml`, base and the `apple` / `gpu` settings): the
  release that ships the `moss-soundeffect` backend, whose plugin lists `lyrics_to_music` for every
  lyrics model, refuses a host-configured length the model cannot make, and carries the
  `dependency_missing` contract the server reads.
