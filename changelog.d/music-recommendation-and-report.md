### Changed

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
- **Requires `abstractmusic>=0.6.2`** (`pyproject.toml`, base and the `apple` / `gpu` settings): the
  release whose plugin lists `lyrics_to_music` for every lyrics model, refuses a host-configured
  length the model cannot make, and carries the `dependency_missing` contract the server reads.

### Fixed

- **The music metadata header is bounded, never dropped whole** (`server/audio_endpoints.py`). Over
  4 KiB, `X-AbstractCore-Music-Metadata` carries the keys that fit (what ran first: `model_id`,
  `model_id_source`, `backend`, `runtime`, `task`, the length, ...), with `truncated: true` and
  `omitted` naming the keys left out; it was absent.
- **`POST /v1/audio/music` answers JSON on request** (`server/audio_endpoints.py`). With
  `Accept: application/json` (and no `audio/*` type) the route returns `audio_base64`,
  `content_type`, `format`, `backend_id`, `model` and the whole `metadata`, uncapped; the audio
  bytes with headers remain the answer for `audio/*` and `*/*`.
