# AbstractCore Capabilities

This document clearly explains what AbstractCore **can and cannot do**, helping you understand when to use it and when to look elsewhere.

## What AbstractCore IS

AbstractCore is **production-ready LLM infrastructure**. It provides a unified, reliable interface to language models with essential features built-in.

### Core Philosophy
- **Infrastructure, not application logic**
- **Reliability over features**
- **Simplicity over complexity**
- **Provider agnostic**

## Capability plugins (voice/audio/vision/music/3D)

Deterministic modality APIs (STT/TTS, generative vision, music, 3D) live in separate packages and
are exposed through the capability plugin layer. The light install (`pip install abstractcore`)
includes these plugins with their remote backends:

- `abstractvoice` → `llm.voice` / `llm.audio` (TTS/STT)
- `abstractvision` → `llm.vision` (text→image, image→image, image upscaling, text→video, image→video, provider model discovery, and provider adapter discovery)
- `abstractmusic` → `llm.music` for text→music (Python 3.10+)
- `abstract3d` → `llm.scene3d` for text→3D and image→3D (Python 3.10+)

Their local engines come with `abstractcore[apple]` or `abstractcore[gpu]`. One plugin,
`abstractcamera` (`llm.camera`: real-camera piloting of webcams and tethered bodies), is a separate
package that is not part of the three install settings; when it is present in the environment it
registers like the others.

```bash
pip install abstractcore      # voice, vision, music and 3D plugins
```

`abstract3d` and `abstractcamera` register through the same
`abstractcore.capabilities_plugins` entry point group as the voice/vision/music
plugins, so `llm.capabilities.status()` reports their availability and selected
backend id, and a missing plugin fails with an actionable install hint rather
than a silent stub.

A backend you name is the backend that runs, or the call fails naming it and the
registered backends; no other backend is used in its place. A name selects a registered
backend by its full id (`abstractmusic:minimax-music3`) or its short name
(`minimax-music3`), in any case or `_`/`-` spelling; an exact registered id always selects
itself, a name two backends answer to is refused as ambiguous, and abstract3d's aliases
(`trellis2`, `step1x`, `hunyuan3d`) select their target when it is registered.

**Selection: one order for every call.** `CapabilityRegistry.select(capability, *,
backend=, model=, route_backend=, route_model=)` decides the backend AND the model of
every call and returns `BackendSelection(backend_id, model)` (`select_backend_id` returns
its backend). Levels, highest first; a lower level never overrides a higher one:

1. the REQUEST: `provider` (music also accepts the synonym `backend`; two naming
   different backends are refused) and `model` (`llm.music.generate(...)`, `t2m(...)`,
   `output={"modality": "music", ...}`, the `/v1/audio/music` body and route prefix,
   `llm.scene3d.generate(...)`, `/v1/scene3d/generations`);
2. the HOST: its backend preference (`create_llm(..., music_backend=...)`,
   `capabilities_preferred_backends={...}`, `registry.set_preferred_backend(...)`,
   `abstractcore config --set-stt-backend-id`), then its `music_model_id`;
3. the configured `output.<modality>` route (its provider, then its model), read once
   and handed to the registry beside the request, never written into it;
4. the highest-priority registered backend.

A model named without a backend selects the ONE registered backend that declares it (ids
compared case-insensitively). Declared by several: the host's preference if it is one of
them, else refused naming them. Declared by none: the host's preference, else the route's
backend, receives it only when its declaration is empty or absent (it runs any
checkpoint); else refused naming the model. A model named at the same level as the
backend (request `provider` + `model`, host `music_backend` + `music_model_id`, route
provider + model) must be one that backend runs (one it declares, or any when its
declaration is empty or absent), else the call is refused naming that level; it is never
dropped. With no model at that level, a model from a strictly lower level is handed over
only to a backend that DECLARES it (a backend that runs any checkpoint receives a model
only from the level that selected it or from the request). A selector that is not a string or is blank is refused
(an empty string means "not named"); so are `backend_id`, `provider_id`, `engine`,
the host's `music_*` configuration keys (`music_backend`, `music_model_id`, `music_duration_s`)
as request fields or `output.music` route options, a miscased `Provider`, two model fields
(`model`, `model_id`) that disagree, and on the server a selector in the query string. A preference of None or "" means "no preference"; a preference is checked
against what is registered, and by type, when the capability is used; the host's config is
never rewritten.

Discovery (`available_providers`, `list_models`, the server's discovery routes) asks the
selected backend, then the highest-priority backend of every other plugin that registered
backends for the capability (a plugin's answer covers its backends). `list_operations` asks
EVERY registered backend, in priority order, and lists one record per backend and
operation (`backend_id` says which): a backend lists only what its own models do, so
`list_operations("music", task="text_to_audio")` names the sound-effect backends although
the selected backend is a song model's. It builds every registered backend's capability
object (cached afterwards), so one backend whose factory fails fails the whole listing,
loudly, rather than listing the rest as if it did not exist. When the host's preference,
or the configured route, selects nothing, discovery still lists what is registered and
reports the problem
(`registry.selection_problem(...)`, `selection_error` in the server payloads and in
`status()` / `GET /v1/capabilities`, whose `selected_backend` is the backend a call that
names nothing gets, configured route included; a
preference for a capability nothing registers is listed as `unused_preferences` in
`status()`); only generation refuses. Music behaviour is never read from the environment
(`ABSTRACTMUSIC_*` and `ABSTRACTCORE_MUSIC_BACKEND` are ignored and listed as
`ignored_environment`). The server's capability host is built once per configuration and
reused with its backends; a changed configuration rebuilds it.

**For plugin authors and hosts.**

- *Registration.* A plugin registers its backends from `register(registry)`
  (`registry.register_music_backend(backend_id=..., factory=..., priority=...)` and the
  other `register_*_backend` methods); every registered backend is selectable by name
  at once.
- *Model declarations.* Right after registering a backend, the plugin declares the
  models it runs: `registry.declare_models("music", backend_id, [model ids], remote=None)`
  (`remote=True` for a remote service; feature-detect the method on older AbstractCore
  releases). Include models whose weights are not downloaded yet: such a model still
  selects its backend, which then reports the missing weights. An EMPTY declaration means
  "runs any checkpoint": the backend is never selected by a model alone, and it receives
  the model of the level that selected it or of the request. A backend that declares nothing is never selected by a model.
  Declaring again replaces; declaring for a backend that is not registered raises
  `ValueError`. Routing by model reads only declarations: it builds no backend but the
  selected one and opens no connection.
- *Downloads, in the same declaration.* `models` may be a mapping that also states what an
  EXPLICIT download of a model of a local backend fetches:
  `registry.declare_models("music", backend_id, {model_id: None | {"download": {"repo_id":
  ..., "allow_patterns": [...] | None, "revision": ..., "size_bytes": ..., "requires":
  [{"repo_id", "allow_patterns", "revision", "size_bytes"}]}}}, remote=...)`. `repo_id`
  defaults to the model id and is checked with Hugging Face's own repo-id rule;
  `allow_patterns` None is the whole repository (a pattern may not leave it: no `..`, no
  leading `/`); `revision` None is the default branch; `size_bytes` is approximate, shown
  before the download starts; `requires` names other repositories the model loads, fetched
  by the same download. Every field is checked and an unknown one refused (`ValueError`,
  nothing stored). AbstractCore 2.42.0 reads such a mapping as its model ids and downloads
  none of them. Downloads are read only by an explicit download (`abstractcore models
  download <backend> <model>`, `model_materializer.download`, the host download jobs above
  it); nothing is fetched at registration, selection or probe, and a model with no download
  is never downloaded by AbstractCore. `registry.declared_models(capability)` returns them
  per backend (`downloads`). After a download, the plugin's own discovery record
  (`metadata.cached_models`) still decides whether the model is usable: files it does not
  accept make the download `failed`, not `completed`. One download job runs per backend and
  declared model, whatever spelling asked for it.
- *Listings.* A model record a plugin returns from `list_models` may state `usable` (the
  model can run on this machine now) and `cached` (its weights are here; None for a remote
  service); AbstractCore keeps both on its normalized record (`CapabilityModelInfo.usable`,
  `.cached`, in `to_dict()` when stated). A plugin that lists every model it declares states
  them, so a consumer keeps `usable` records for "what can run now". Absent means what it
  always meant: the listed model can run. A plugin's listing answers "the files are present";
  whether a download is unfinished is AbstractCore's own marker, which governs the weights
  probe and the download job.
- *Deletes follow the declaration.* `abstractcore models delete <backend> <model>` (and
  `model_materializer.delete_artifact` / `delete_blockers`, the host delete jobs, `POST
  /acore/models/delete`) resolves a registered backend's declared model to the Hugging Face
  cache folder of its declared repository and removes only that. Blocked (409, `delete_blockers`)
  while a registry in this process holds the model loaded (`loaded`, the backend's own residency
  records; `loaded_state_unknown:<backend>` with the error when a backend cannot list them; a
  model loaded in ANOTHER process is not seen here, the host that runs it owns that check) or
  while another declared model or backend states the same repository
  (`shared_repository:<backend>/<model>`; `required_by:<backend>/<model>` when another model
  `requires` it), unless forced. The generic verb (`abstractcore models delete huggingface
  <repo>`) applies the same blockers to a repository a backend declares. A model the backend declares no
  download for is refused (`no_declared_download`), as is a remote backend's model
  (`remote_engine`).
- *Ownership.* Only the plugin that registered a backend declares for it, and another plugin
  cannot register the same backend id again (`ValueError`, recorded in `status()`
  `plugin_errors`).
- *Refusals.* An exception that refuses the request as asked (the caller must change it;
  a host answers 4xx and never retries it) carries `request_refused = True`, and may carry
  `named_by` (`"request"`, `"host"` or `"stored_route"`: who named the refused value) and
  `named_by_source` (the argument or setting: `provider`, `model`, `music_backend`,
  `preferred_backends['music']`, `output.music route`). AbstractCore raises its selection
  refusals as a `CapabilityUnavailableError` carrying these attributes, whose `__cause__`
  is the `BackendSelectorError` or `ModelSelectorError` stating it; a plugin marks its own
  refusal classes with the same attributes. Read them with
  `abstractcore.capabilities.backend_selectors.refusal_attributes(error)` (it walks the
  explicit cause chain and accepts only `request_refused is True`), never by class name.
  These errors survive `pickle` and `copy` with their message and attributes, so a host
  that runs capabilities in another process reads them the same way. "No plugin
  installed" and "backend failed to initialize" are not refusals. The server answers a
  refusal with 400 when the request named the value, 409 when its own configuration did,
  in its error envelope:
  `{"error": {"message", "type": "request_refused", "code", "request_refused": true, "named_by", "named_by_source"}}`.
- *Selection precedence.* As above: request, then host, then the configured route, then
  the highest priority.

**What ran is reported.** A music result's `backend_id` is the backend the registry
selected (never a plugin's claim), its `model` the model the backend reports it ran by
(absent when it reports none; the model it was handed is `metadata["requested_model"]`;
for a remote API this is the id the request ran by, and the checkpoint the service says
made the audio, when it says, is `metadata["served_model_id"]`), and its `metadata` the
backend's own report, whole (AbstractMusic: `model_id`, `model_id_source`, `backend`,
`runtime`, `settings_sources`, `served_model_id` for a remote API), whether the backend returned
bytes or stored an artifact itself. `/v1/audio/music` answers the audio bytes with the
headers `X-AbstractCore-Music-Backend`, `X-AbstractCore-Music-Model` (printable ASCII,
non-ASCII percent-encoded, at most 1 KiB; left out over it) and `X-AbstractCore-Music-Metadata`
(the report as compact ASCII JSON, at most 4 KiB: over it, the keys that fit, what ran first,
with `truncated: true` and `omitted` naming the keys left out); a reporting problem never
fails a finished generation; the `Content-Type` is the result's when it is a valid
`type/subtype`, else `application/octet-stream`. With `Accept: application/json` the route
answers JSON instead: `audio_base64`, `content_type`, `format`, `backend_id`, `model` and the
whole `metadata`, uncapped. With no `format` named, none is
sent: the backend's own default applies. A host without a text model
(`create_capability_host()`, the server's capability core) offers plugins no text service,
so AbstractMusic plans music with its own deterministic planner.

`abstractvoice` 0.11.0+ can install its base AbstractCore plugin path on
Python 3.9 without OmniVoice, torch, or torchaudio. Python 3.10+ is
recommended. Local voice engines and clone backends come with
`abstractcore[apple]` or `abstractcore[gpu]`; AEC requires Python 3.11+.

AbstractVoice provides the local Qwen3-TTS engine (included with
`abstractcore[apple]` and `abstractcore[gpu]`, Python 3.10+): preset speakers, 70
built-in voices in six languages, voice cloning from a few seconds of reference
audio, and voice *design* from a natural-language description, either per call via
the `instructions` selector or as a stored, reusable voice with
`llm.voice.design_voice(...)`. All of it flows through `llm.voice.tts(...)` /
`/v1/audio/speech`, since the plugin owns discovery and per-model capability
reporting. Discovery is engine-free: listing providers, models and languages, or the
voices of one provider, answers from static tables and the model cache without
importing torch or loading weights.

```python
from abstractcore import create_llm

llm = create_llm("openai", model="gpt-4o-mini")  # example; pick a provider/model you have access to
print(llm.capabilities.status())  # availability + selected backend ids + install hints
print(llm.capabilities.list_backend_infos())  # registered backend metadata, no backend instantiation

# Voice/audio
wav_bytes = llm.voice.tts("Hello", format="wav")
events = llm.voice.tts_stream("Hello", format="wav")  # optional JSON-safe stream events when the backend supports it
text = llm.audio.transcribe("speech.wav")
voices = llm.voice.voice_catalog()
tts_models = llm.voice.list_tts_models()
# Optional: llm.voice.clone(...) is available only when the selected voice
# backend exposes cloning. The HTTP server also provides /v1/voice/clone.

# Find voices: by engine and/or language (native speakers first). Every record
# carries voice_id (pass it as voice=), name, kind, provider, languages, language.
french = llm.voice.list_voices(language="fr")
piper_voices = llm.voice.list_voices(provider="piper")
languages = llm.voice.list_languages(kind="tts")  # {"tts": {provider: {"languages": [...], ...}}}
clones = llm.voice.list_cloned_voices(provider="qwen3-tts")

# Create, manage and use voices
designed = llm.voice.design_voice("A calm, warm female voice in her thirties.", name="Mira")
llm.voice.rename_cloned_voice(designed["voice_id"], "Mira (narrator)")
wav = llm.voice.tts("Good morning.", voice=designed["voice_id"], one_shot=True)
llm.voice.delete_cloned_voice(designed["voice_id"])

# Vision via AbstractVision
# Configure AbstractVision's backend/default first, or pass backend-specific kwargs.
png_bytes = llm.vision.t2i("a red square", width=512, height=512, steps=20)
image_models = llm.vision.list_provider_models(task="text_to_image")
image_adapters = llm.vision.list_provider_adapters(
    provider="mlx-gen",
    model="AbstractFramework/qwen-image-edit-2511-8bit",
    task="image_to_image",
)
mp4_bytes = llm.vision.t2v(
    "A slow camera move through a luminous data center.",
    provider="mlx-gen",
    model="AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
    width=432,
    height=240,
    num_frames=41,
    fps=24,
    steps=20,
    guidance_scale=4.0,
    guidance_2=3.0,
    extra={"max_sequence_length": 256},
)

batch = llm.vision.t2i_batch(
    "An isometric research outpost on an icy exoplanet at blue hour.",
    provider="mlx-gen",
    model="AbstractFramework/qwen-image-2512-8bit",
    count=2,
    seeds=[2512, 2513],
    lora_adapters=[
        {
            "source": "prithivMLmods/Qwen-Image-2512-Pixel-Art-LoRA:Qwen-Image-2512-Master-Pixel-Art-LoRA.safetensors",
            "scale": 1.0,
        }
    ],
)

# Generic discovery for plugins that expose the shared contract.
music_providers = llm.capabilities.available_providers("music", task="text_to_music")
music_models = llm.capabilities.list_models("music", task="text_to_music")

# Why is a music provider missing from available_providers? provider_details
# (abstractmusic >= 0.1.14) reports every known provider with `usable` and the
# reason it is not — a missing API key, an uninstalled extra, or weights that
# have not been downloaded — so an empty provider list is never a dead end.
music_provider_details = llm.music.provider_details(task="text_to_music")

# Music via AbstractMusic when installed.
wav_music = llm.music.generate(
    "A short calm piano loop.",
    provider="acemusic",
    duration_s=8,
    format="wav",
)

# 3D via abstract3d when installed. Text-to-3D or image-to-3D; returns model
# bytes (GLB by default). Backends: triposr (image→3D), step1x, hunyuan3d21,
# trellis2 (license/hardware vary — see each backend's install hint).
glb_bytes = llm.scene3d.i23d(
    media=[{"type": "image", "path": "photo.jpg", "role": "source"}],
    provider="triposr",
    format="glb",
)

# Camera piloting via abstractcamera when installed. Discovery is
# non-invasive; capture opens the device. Bytes ride as JSON-safe base64 or
# artifact refs, never raw frames in the JSON body.
cameras = llm.camera.list_cameras()
opened = llm.camera.open()                      # default device (built-in webcam)
shot = llm.camera.capture_photo()               # writes a file; returns its path
llm.camera.close_all()

# Remote OpenAI-compatible path:
# export ABSTRACTVISION_BACKEND=openai
# export OPENAI_BASE_URL=http://localhost:8000/v1
# unset ABSTRACTVISION_MODEL_ID  # omit model and use the server's configured image default
# png_bytes = llm.vision.t2i("a red square")
```

### Unified `generate(..., output=...)` convenience

For common cases, the normal generation API can route to these optional
capabilities:

```python
# Image generation.
image = llm.generate("A red square on a white background.", output="image")

# Image edit. Source plus optional reference/style media infers image-to-image.
edited = llm.generate(
    "Make it blue using the second image as a style reference.",
    media=[
        {"type": "image", "path": "red-square.png", "role": "source"},
        {"type": "image", "path": "style.png", "role": "style"},
    ],
    output="image",
)

# Text-to-video. Top-level progress callbacks are forwarded to AbstractVision.
video = llm.generate(
    "A slow camera move through a luminous data center.",
    on_progress=lambda event: print(event),
    output={
        "task": "text_to_video",
        "provider": "mlx-gen",
        "model": "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
        "width": 432,
        "height": 240,
        "num_frames": 41,
        "fps": 24,
        "steps": 20,
        "guidance_scale": 4.0,
        "guidance_2": 3.0,
        "extra": {"max_sequence_length": 256},
    },
)

# Image-to-video. Mark the image as the source frame.
i2v = llm.generate(
    "Slow camera push-in.",
    media={"type": "image", "path": "first-frame.png", "role": "source"},
    output={
        "task": "image_to_video",
        "provider": "mlx-gen",
        "model": "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
        "width": 432,
        "height": 240,
        "num_frames": 41,
        "fps": 24,
        "steps": 20,
        "guidance_scale": 3.5,
        "guidance_2": 3.5,
        "extra": {"max_sequence_length": 256},
    },
)

# TTS. Text plus output="voice" returns generated audio.
speech = llm.generate(text="Hello from AbstractCore.", output="voice")

# Music. Text plus output="music" returns generated music/audio.
music = llm.generate(
    text="A short calm piano loop.",
    output={"modality": "music", "provider": "acemusic", "duration_s": 8, "format": "wav"},
)

# Voice clone/register. Audio media plus output="voice" returns a reusable voice id
# when the selected AbstractVoice backend supports local or remote cloning.
clone = llm.generate(text="Optional transcript.", media="reference.wav", output="voice")
voice_id = clone.resources["voice"][0].resource_id

# Decision models (Kev family): text in, calibrated typed decisions out. The prompt is the
# state; questions are choice / noul (yes-no probability) / score. See decision-models.md.
decided = llm.generate(
    "Shoes arrived two weeks late and in the wrong size. Also I see two charges on my card.",
    output="decision",
    questions={
        "department": {"type": "choice", "instructions": "Which team should handle this?",
                       "criteria": {"returns": None, "shipping": None, "billing": None}},
        "escalate": "Does this need urgent human attention?",
    },
)
decided.decisions["department"].choice         # "returns"
decided.decisions["escalate"].noul             # 0.72
```

Decision output needs a decision model: a local one on the `mlx` or `huggingface` provider
(`create_llm("mlx", model="jaredpalmer/kev-4b")`), a hosted one on `typesafe` or `systemone`, or,
from any other provider, the `output.decision` capability default
(`abstractcore config set-default output.decision --provider mlx --model jaredpalmer/kev-4b`);
see [Decision Models](decision-models.md).

Text-only `generate(...)` is unchanged. Ambiguous media cases require explicit
roles, for example `role="source"` and `role="mask"` for image edits with masks.
Use `task="tts"` when audio media is a temporary voice reference rather than a
clone/register sample.

Direct `llm.vision` calls are provided by `abstractvision`. For local Diffusers,
choose an explicit model/default in AbstractVision, pre-download model weights,
or explicitly opt in to runtime downloads with
`ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1`. For local MLX-Gen, select exact
model repo ids such as `AbstractFramework/qwen-image-2512-4bit`,
`briaai/FIBO`, `AbstractFramework/seedvr2-3b-8bit`,
`AbstractFramework/seedvr2-7b-8bit`,
`AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit`,
or `AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit`; quantized image models are
selected by repo id, while SeedVR2 upscaling accepts runtime `quantize` through
the AbstractVision request. For
server/OpenAI-compatible use, point `OPENAI_BASE_URL` at a media endpoint such
as AbstractCore Server's `/v1`.

The server exposes the same deep catalogs through:

- `GET /v1/vision/providers/`
- `GET /v1/vision/models`
- `GET /v1/audio/voices` (optional `language`)
- `GET /v1/audio/languages`
- `GET /v1/voice/clones`, `GET|PATCH|DELETE /v1/voice/clones/{voice_id}`
- `POST /v1/voice/design`
- `GET /v1/audio/speech/models`
- `GET /v1/capabilities`
- `GET /v1/capabilities/{capability}/providers`
- `GET /v1/capabilities/{capability}/models`
- `GET /v1/capabilities/{capability}/selection` (`provider`, `model`, `route_backend`, `route_model`)
- `POST /v1/audio/music`
- `POST /{provider}/v1/audio/music`
- `GET /v1/audio/music/providers`
- `GET /v1/audio/music/models`
- `GET /v1/audio/music/provider-details`
- `POST /v1/videos/generations`
- `POST /v1/videos/edits`
- `POST /v1/images/upscale`
- `POST /v1/vision/jobs/images/generations`
- `POST /v1/vision/jobs/images/edits`
- `POST /v1/vision/jobs/images/upscale`
- `POST /v1/vision/jobs/videos/generations`
- `POST /v1/vision/jobs/videos/edits`

A music or sound-effect request names its backend (`provider`, any name AbstractMusic registers:
`acestep15`, `moss-soundeffect`, `heartmula`, `minimax-music3`, `acestep`, `stable-audio-3`,
`stable-audio`, `diffusers`, `elevenlabs-music`, `acemusic`) or a model one backend declares, or the host sets
`music_backend`; no backend is chosen for you. The remote backends are `elevenlabs-music`
(`ELEVENLABS_API_KEY`) and `acemusic` with `music_acemusic_base_url` pointing at a self-hosted
ACE-Step API server (the hosted ACE Music service is retired). The server music route accepts
`wav`, `mp3`, and `flac`; individual backends may support fewer formats. The request fields a
model takes (lyrics, `instrumental`, `positive_styles`, `negative_styles`, `bpm`, `keyscale`,
`timesignature`, `vocal_language`, `composition_plan`, `negative_prompt`, the length) are
listed per backend and operation by `llm.music.list_operations()`; a field the selected model has no
channel for is refused by name (400 on the server).

Every capability discovery payload carries what the registered backends declared:
`declared_models` (`{backend_id: {"models", "remote", "downloads"}}`); `GET /v1/capabilities`
carries it per capability.
`GET /v1/capabilities/{capability}/selection` answers what names select, as
`CapabilityRegistry.select` decides it (`provider` / `model`: a request's; `route_backend` /
`route_model`: a stored route's; the server's own preferences are not consulted):
`{"backend_id", "selected_model", "declaring_backends", "registered_backends", ...}`, or the
typed refusal (400; 409 for the route's names). It builds no backend and probes nothing, and
applies the discovery routes' credential rule (401 unauthenticated while the server holds a key). A
music listing's `provider` (`/v1/audio/music/models`, `/v1/capabilities/music/models`,
`/v1/audio/music/provider-details`, which keeps that backend's record) that selects no
registered backend is the typed refusal (400), never an empty list.

Music residency goes through the same selection: `llm.music.load_resident_model({"provider",
"model", ...})`, `unload_resident_model(...)` and `list_loaded_models(filters)` /
`list_resident_models(filters)` reach the backend the request names (by backend or model, then
the host and the configured route), and return its record as given: a load names the model to
load, and an unload or a model switch during a generation answers `error.code: "in_use"`. A
listing with no names covers the backends built so far (listing builds none).

`/v1/audio/music/providers` lists only providers that are runnable right now
(installed, weights cached, API answering). `/v1/audio/music/provider-details`
explains the rest: every known provider with `usable` and, when it is not, the
reason in `metadata.reason`. Local `acestep` generations also report quality
diagnostics from abstractmusic 0.1.15 — for example
`audio_stats.probably_noise_texture`, a warning-grade screen for the
noise-collapse signature — in the generation metadata that flows through the
plugin unchanged.

Keep `/v1/models` for LLM/embedding provider discovery. Generated-media
catalogs are intentionally separate so image and voice backends can expose their
own provider-specific metadata without blurring the LLM model taxonomy.

`/v1/models` supports precise route filters for model metadata that belongs in
the LLM/embedding registry:

```bash
curl 'http://localhost:8000/v1/models?capability_route=input.image,output.text'
curl 'http://localhost:8000/v1/models?capability_route=input.sound,output.text'
curl 'http://localhost:8000/v1/models?capability_route=input.music,output.text'
curl 'http://localhost:8000/v1/models?capability_route=embedding.text'
```

Route filters use the same `<kind>.<modality>` vocabulary as capability
defaults and are backed by `abstractcore/assets/model_capabilities.json`
`capability_routes` metadata plus compatibility derivation for older entries.
They do not report plugin readiness, download status, configured defaults, or
generated-media backend catalogs.

### Plugin host text service

Plugins that need text planning can use the host context supplied by AbstractCore instead of
constructing their own LLM provider. The public seam is narrow:

- `owner.capability_host_context.text.generate_text(...)`
- `owner.capability_host_context.text.generate_structured(..., response_model=...)`

The service forces text-only generation (`output=None`, no media, no streaming) and prevents
capability recursion. Plugins should treat it as an optional host service and keep their base
package usable without importing AbstractCore.

Direct `llm.voice` / `generate(..., output="voice")` calls are provided by
`abstractvoice`. For remote OpenAI TTS/STT, configure the provider before
creating the LLM:

```python
llm = create_llm(
    "openai",
    model="gpt-4o-mini",
    voice_tts_engine="openai",
    voice_stt_engine="openai",
)

speech = llm.generate(
    text="Hello from AbstractCore.",
    output={"modality": "voice", "voice": "coral", "format": "wav"},
)
```

For OpenAI-compatible audio servers, use `voice_tts_engine="openai-compatible"`
and set `voice_remote_base_url` / `voice_remote_api_key`, or the equivalent
`OPENAI_BASE_URL` / `OPENAI_API_KEY` environment
variables. Voice clone/register also requires a backend that exposes a local or
remote clone route.

## What AbstractCore Does Well

### 1. Universal LLM Provider Interface

**What it does**: Provides identical APIs across all major LLM providers.

```python
# Same code works with any provider
def ask_llm(provider_name, question):
    llm = create_llm(provider_name, model="default")
    return llm.generate(question)

# All of these use the same API surface
ask_llm("openai", "What is Python?")
ask_llm("anthropic", "What is Python?")
ask_llm("ollama", "What is Python?")
```

**Why this helps**: Provides consistent tool calling, streaming, and structured output across supported providers.

### 2. Production-Grade Reliability

**What it does**: Handles failures gracefully with retry logic, circuit breakers, and comprehensive error handling.

- **Automatic retries** with exponential backoff for rate limits and network errors
- **Circuit breakers** prevent cascade failures when providers go down
- **Smart error classification** - retries recoverable errors, fails fast on auth errors
- **Event system** for monitoring and alerting

**Why this helps**: Includes production reliability features like retry logic and error handling.

### 3. Universal Tool Calling

**What it does**: Tools work consistently across supported providers, even those without native tool support.

```python
tools = [{"name": "get_weather", "description": "Get weather", ...}]

# Works with providers that have native tool support
openai_response = openai_llm.generate("Weather in Paris?", tools=tools)

# Also works with providers that don't (via intelligent prompting)
ollama_response = ollama_llm.generate("Weather in Paris?", tools=tools)
```

**Why this helps**: Tools work with any provider, including those without native tool support.

### 4. Tool Call Tag Rewriting for Agentic CLI Compatibility

**What it does**: Automatically rewrites tool call tags to match different agentic CLI requirements in real-time.

```python
# Rewrite tool calls for different CLIs
# Use a prompted-tools provider (tool-call markup lives in assistant content)
llm = create_llm("ollama", model="qwen3:4b-instruct")

# For Codex CLI (Qwen3 format)
response = llm.generate("Weather in Paris?", tools=tools, tool_call_tags="qwen3")
# Output: <|tool_call|>{"name": "get_weather", "arguments": {"location": "Paris"}}</|tool_call|>

# For Crush CLI (LLaMA3 format)  
response = llm.generate("Weather in Paris?", tools=tools, tool_call_tags="llama3")
# Output: <function_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</function_call>

# For Gemini CLI (XML format)
response = llm.generate("Weather in Paris?", tools=tools, tool_call_tags="xml")
# Output: <tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>
```

**Why this helps**: Works with different agentic CLIs without code changes.

### 5. Tool Execution Control

**What it does**: Control whether AbstractCore executes tools automatically or lets the agent handle execution.

```python
# Default (recommended): passthrough mode (tools are *not* executed in AbstractCore)
llm = create_llm("openai", model="gpt-4o-mini")
response = llm.generate("Weather in Paris?", tools=tools)
# response.tool_calls contains structured tool call requests; host/runtime executes them

# Optional (deprecated): direct execution in AbstractCore for simple scripts only
# llm = create_llm("openai", model="gpt-4o-mini", execute_tools=True)
```

**Why this helps**: Allows flexible tool execution control for different deployment scenarios.

### 6. Structured Output with Automatic Retry

**What it does**: Gets typed Python objects from LLMs with automatic validation and retry on failures.

```python
class Product(BaseModel):
    name: str
    price: float

# Automatically retries with error feedback if validation fails
product = llm.generate(
    "Extract: Gaming laptop for $1200",
    response_model=Product
)
```

**Why this helps**: Built-in validation retry reduces manual error handling.

> **See**: [Structured Output Guide](structured-output.md) for native vs prompted strategies, schema design, and production deployment

### 5. Streaming with Tool Support

**What it does**: Real-time response streaming that properly handles tool calls.

```python
# Streams content in real-time, executes tools at the end
for chunk in llm.generate("Tell me about Paris weather", tools=tools, stream=True):
    print(chunk.content, end="", flush=True)
```

**Why this helps**: Streaming works correctly with tool calls.

### 6. Event-Driven Observability

**What it does**: Comprehensive events for monitoring, debugging, and control.

```python
from abstractcore.events import EventType, on_global

def cost_monitor(event):
    if event.type != EventType.GENERATION_COMPLETED:
        return
    cost = event.data.get("cost_usd")
    if isinstance(cost, (int, float)) and cost > 0.10:
        # NOTE: `cost_usd` is a best-effort estimate based on token usage.
        alert(f"High estimated cost: ${cost:.2f}")

on_global(EventType.GENERATION_COMPLETED, cost_monitor)
```

**Why this helps**: Provides built-in observability for monitoring and debugging.

### 7. Built-in Production Applications

**What it does**: Provides ready-to-use command-line applications for common LLM tasks without any programming.

```bash
# Document summarization with multiple strategies
summarizer document.pdf --style executive --length brief
summarizer report.txt --focus "technical details" --output summary.txt

# Entity and relationship extraction
extractor research_paper.pdf --format json-ld --focus technology
extractor article.txt --entity-types person,organization,location

# Text evaluation and scoring
judge essay.txt --criteria clarity,accuracy,coherence --context "academic writing"
judge code.py --context "code review" --format plain

# Intent analysis and deception detection
intent conversation.txt --focus-participant user --depth comprehensive
intent email.txt --format plain --context document --verbose
```

**Available Applications:**
- **Summarizer**: Document summarization with customizable styles and focus areas
- **Extractor**: Entity and relationship extraction with multiple output formats
- **Judge**: Text evaluation with custom criteria and scoring rubrics
- **Intent Analyzer**: Psychological intent analysis with deception detection

**Why this helps**: Provides ready-to-use CLI tools that work with any LLM provider.

## What AbstractCore Does NOT Do

Understanding limitations is crucial for choosing the right tool.

### 1. RAG Pipelines (Use Specialized Tools)

**What AbstractCore provides**: Vector embeddings via `EmbeddingManager`
**What it doesn't provide**: Document chunking, vector databases, retrieval strategies

```python
# AbstractCore gives you this
from abstractcore.embeddings import EmbeddingManager
embedder = EmbeddingManager()
similarity = embedder.compute_similarity("query", "document")

# You need to build this yourself
def rag_pipeline(query, documents):
    # 1. Chunk documents - YOU implement
    # 2. Store in vector DB - YOU implement
    # 3. Retrieve relevant chunks - YOU implement
    # 4. Construct prompt - YOU implement
    return llm.generate(prompt)
```

**Better alternatives**:
- **[LlamaIndex](https://github.com/run-llama/llama_index)** - Full RAG framework
- **[LangChain](https://github.com/langchain-ai/langchain)** - RAG components and chains

### 2. Complex Agent Workflows (Use Agent Frameworks)

**What AbstractCore provides**: Single LLM calls with tool execution
**What it doesn't provide**: Multi-step agent reasoning, planning, memory persistence

```python
# AbstractCore is great for this
response = llm.generate("What's 2+2?", tools=[calculator_tool])

# AbstractCore is NOT for this
def complex_agent():
    # 1. Plan multi-step solution - NOT provided
    # 2. Execute steps with memory - NOT provided
    # 3. Reflect and re-plan - NOT provided
    # 4. Persist agent state - NOT provided
    pass
```

**Better alternatives**:
- **[AbstractAgent](https://github.com/lpalbou/AbstractAgent)** - Built on AbstractCore
- **[LangGraph](https://github.com/langchain-ai/langgraph)** - Agent orchestration
- **[AutoGPT](https://github.com/Significant-Gravitas/AutoGPT)** - Autonomous agents

### 3. Advanced Memory Systems (Use Memory Frameworks)

**What AbstractCore provides**: Basic conversation history via `BasicSession`
**What it doesn't provide**: Semantic memory, long-term memory, knowledge graphs

```python
# AbstractCore provides basic sessions
session = BasicSession(provider=llm)
session.generate("My name is Alice")
session.generate("What's my name?")  # Remembers within session

# For advanced memory, use specialized tools
temporal_graph = AbstractMemory()  # Persistent, semantic memory
temporal_graph.add_memory("Alice likes Python programming", context="conversation")
```

**Better alternatives**:
- **[AbstractMemory](https://github.com/lpalbou/AbstractMemory)** - Temporal knowledge graphs
- **[Mem0](https://github.com/mem0ai/mem0)** - Personalized memory layer

### 4. Prompt Template Management (Use Template Libraries)

**What AbstractCore provides**: Direct prompt strings
**What it doesn't provide**: Template engines, prompt optimization, A/B testing

```python
# AbstractCore expects you to handle prompts
prompt = f"Translate '{text}' to {language}"
response = llm.generate(prompt)

# For advanced templating, use other tools
template = PromptTemplate("Translate '{text}' to {language}")  # Not provided
```

**Better alternatives**:
- **[Jinja2](https://jinja.palletsprojects.com/)** - Template engine
- **[LangChain Prompts](https://python.langchain.com/docs/modules/model_io/prompts/)** - Prompt management
- **[Guidance](https://github.com/guidance-ai/guidance)** - Prompt programming

### 5. Training and Fine-tuning (Use ML Frameworks)

**What AbstractCore provides**: Interface to existing models
**What it doesn't provide**: Model training, fine-tuning, or optimization

**Better alternatives**:
- **[Transformers](https://github.com/huggingface/transformers)** - Model training
- **[Axolotl](https://github.com/OpenAccess-AI-Collective/axolotl)** - Fine-tuning framework
- **[Unsloth](https://github.com/unslothai/unsloth)** - Fast fine-tuning

### 6. Multi-Agent Orchestration (Use Orchestration Frameworks)

**What AbstractCore provides**: Single agent with tools
**What it doesn't provide**: Agent-to-agent communication, hierarchical agents

**Better alternatives**:
- **[CrewAI](https://github.com/joaomdmoura/crewAI)** - Multi-agent teams
- **[AutoGen](https://github.com/microsoft/autogen)** - Agent conversations
- **[LangGraph](https://github.com/langchain-ai/langgraph)** - Agent networks

## When to Choose AbstractCore

### Choose AbstractCore When You Need:

1. **Reliable LLM Infrastructure**
   - Production-ready error handling and retry logic
   - Consistent interface across different providers
   - Built-in monitoring and observability

2. **Provider Flexibility**
   - Easy switching between OpenAI, Anthropic, Ollama, etc.
   - Provider-agnostic code that runs anywhere
   - Local and cloud provider support

3. **Universal Tool Calling**
   - Tools that work across supported providers
   - Consistent tool execution regardless of native support
   - Event-driven tool control and monitoring

4. **Structured Output Reliability**
   - Type-safe responses with automatic validation
   - Built-in retry logic for validation failures
   - Production-grade error handling

5. **Streaming with Tools**
   - Real-time responses that handle tools correctly
   - Proper streaming implementation across providers

### Don't Choose AbstractCore When You Need:

1. **Full RAG Frameworks** → Use LlamaIndex or LangChain
2. **Complex Agent Workflows** → Use AbstractAgent or LangGraph
3. **Advanced Memory Systems** → Use AbstractMemory or Mem0
4. **Prompt Template Management** → Use Jinja2 or LangChain Prompts
5. **Model Training/Fine-tuning** → Use Transformers or Axolotl
6. **Multi-Agent Systems** → Use CrewAI or AutoGen

## AbstractCore in the Ecosystem

AbstractCore is designed to be **the foundation** that other tools build on:

```mermaid
graph TD
    A[Your Application] --> B[AbstractAgent]
    A --> C[AbstractMemory]
    A --> D[Custom RAG Pipeline]

    B --> E[AbstractCore]
    C --> E
    D --> E

    E --> F[OpenAI]
    E --> G[Anthropic]
    E --> H[Ollama]
    E --> I[MLX]

    style E fill:#e1f5fe
    style A fill:#fff3e0
```

**AbstractCore** = The reliable foundation
**AbstractAgent** = Agent workflows and planning
**AbstractMemory** = Advanced memory and knowledge graphs
**Your Application** = Business logic and user interface

## Decision Tree

```
Need LLM functionality?
├── Simple LLM calls with reliability? → AbstractCore ✅
├── Complex agents with planning? → AbstractAgent (built on AbstractCore)
├── Advanced memory/knowledge graphs? → AbstractMemory (with AbstractCore)
├── Full RAG with document management? → LlamaIndex or LangChain
├── Multi-agent conversations? → CrewAI or AutoGen
└── Just API compatibility? → LiteLLM
```

## Capabilities Summary

| Capability | AbstractCore | When You Need More |
|------------|--------------|-------------------|
| **LLM Provider Interface** | ✅ Universal | Covers most use cases |
| **Production Reliability** | ✅ Built-in | Covers most use cases |
| **Tool Calling** | ✅ Universal | Multi-step reasoning → AbstractAgent |
| **Structured Output** | ✅ With retry | Complex validation → Custom logic |
| **Streaming** | ✅ With tools | Covers most use cases |
| **Basic Memory** | ✅ Sessions | Semantic memory → AbstractMemory |
| **Vector Embeddings** | ✅ SOTA models | Full RAG → LlamaIndex |
| **Events/Monitoring** | ✅ Comprehensive | Covers most use cases |
| **Agent Workflows** | ❌ Single calls | Complex agents → AbstractAgent |
| **Advanced Memory** | ❌ Session only | Knowledge graphs → AbstractMemory |
| **RAG Pipelines** | ❌ Embeddings only | Document processing → LlamaIndex |
| **Prompt Templates** | ❌ Raw strings | Template management → Jinja2 |

## Next Steps

Based on your needs:

- **Start with AbstractCore**: [Getting Started Guide](getting-started.md)
- **Need agents**: Check out [AbstractAgent](https://github.com/lpalbou/AbstractAgent)
- **Need advanced memory**: Check out [AbstractMemory](https://github.com/lpalbou/AbstractMemory)
- **Compare frameworks**: Read [Framework Comparison](comparison.md)
- **See real examples**: Browse [Examples](examples.md)

---

**Remember**: AbstractCore is infrastructure, not a full framework. It focuses on LLM provider abstraction and integrates with specialized tools for other needs.
