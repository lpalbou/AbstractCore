# AbstractCore Server

Transform AbstractCore into an OpenAI-compatible API server. One server, all models, any client.

If you want a dedicated **single-model** `/v1` server (one provider/model per worker), see [Endpoint](endpoint.md).

## Serving through AbstractGateway

Native framework clients use Gateway run APIs and replay Runtime's ledger. They do not need an
OpenAI-compatible endpoint. Gateway can optionally start Core's direct listener in the existing
execution owner: its address and authentication come from Core's server configuration, and
requests are handled by Core without Gateway/Runtime run orchestration. The direct listener is
disabled by default and has a separate lifecycle from native execution.

Gateway also offers a separate compatibility API at `<gateway-url>/v1` (the deprecated
`/core/v1` prefix redirects there). That API uses Gateway account admission, named OpenAI API
keys and its network policy. Its credentials are distinct from a direct Core listener's token.
See [Gateway's OpenAI API guide](https://github.com/lpalbou/abstractgateway/blob/main/docs/openai-api.md)
for its configuration and key rules. Core continues to own inference and upstream credential
policy. See [Operator control and server trust boundary](adr/0004-operator-control-and-server-trust-boundary.md).

### Managed listener in an execution owner

Hosts that already own Core inference can explicitly start its authenticated HTTP app without
launching another model-owning process:

```python
from abstractcore.server.managed import start_managed_server

listener = start_managed_server()  # Core's configured server host/port
try:
    print(listener.url)
    print(listener.status())
    # Keep the host's normal service loop running here.
finally:
    listener.stop()
```

The default address is `127.0.0.1:8000`; explicit `host=` and `port=` override the persisted
server configuration, and `port=0` selects an available port. Importing the helper does not
import the HTTP application or bind a socket. Starting it uses Core's existing first-run token
handling and authentication; it does not accept Gateway credentials as Core credentials.
The actual listener bind controls the default engine-install policy, independently for each
concurrent listener. An explicit `ABSTRACTCORE_ALLOW_ENGINE_INSTALL` setting still wins.

`status()` returns `running`, `url` and `error`; `is_running` and `last_error` are also available.
Startup is bounded by `timeout_s` (15 seconds by default); invalid timeouts and failed binds
raise before serving. `stop(timeout_s=6.0)` is repeatable and stops HTTP serving without
unloading resident weights or restarting the execution owner. It raises if the listener cannot
stop, so hosts can report and retry cleanup. Hosts own supervision and service recovery.

The listener shares process resources with Python callers under the
[managed-loader sharing rules](memory-management.md#one-resident-artifact-per-process).
Launching `abstractcore serve` separately creates an independent process and pool.

### Embedding Core in an ASGI host

A hosting application can supply a request-scoped authentication policy without
changing process environment variables:

```python
from abstractcore.server.app import app as core_app
from abstractcore.server.auth_policy import ServerAuthPolicy, use_server_auth_policy

policy = ServerAuthPolicy(token="host-managed-core-token", allow_unauthenticated=False)

async def serve_core(scope, receive, send):
    with use_server_auth_policy(policy):
        await core_app(scope, receive, send)
```

Keep the context active for the complete ASGI call, including streamed response
bodies. Policies are isolated between concurrent requests, propagate to
context-aware worker threads, and restore the previous policy when the context
exits. The host owns endpoint enablement, route exposure, network restrictions,
and token persistence and rotation.

`ServerAuthPolicy` requires a non-empty token and a boolean open-access flag.
When `allow_unauthenticated=True`, requests without `Authorization` may proceed,
but they receive no server-authenticated provider credential privileges. Any
supplied `Authorization` must still be the valid Core bearer token; explicit
provider credentials use `X-AbstractCore-Provider-API-Key`.

Outside a host policy, standalone server authentication continues to use its
existing environment/configuration settings. See [API reference](api.md#request-scoped-server-authentication).

## Web console

`abstractcore serve` prints a one-time link, `http://127.0.0.1:8000/console#claim=<code>`,
that opens the browser console already signed in: host profile, model catalog with fit badges,
download and delete, engine status and install, providers. Each action shows its CLI
equivalent. See [First run](#first-run-on-your-machine) and [Web Console](console.md).

## Interactive API docs (start here)

Visit while the server is running:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **Lightweight endpoint index**: `http://localhost:8000/docs-lite`

Swagger UI keeps its standard `Authorize` button when server auth is enabled.
When `ABSTRACTCORE_AUTH_TOKEN` is set,
AbstractCore wraps that authorize
flow and validates the entered bearer token through `/acore/auth/validate`
before Swagger stores it for `Try it out` requests. Invalid tokens stay
unauthorized and render an auth error inside the modal. The docs and OpenAPI
schema are public by default so the UI can load before authentication, but API
operations remain protected. Set `ABSTRACTCORE_SERVER_PROTECT_DOCS=1` if you
also want `/docs`, `/docs-lite`, `/redoc`, and `/openapi.json` behind server auth.
When server auth is disabled, the server bearer scheme is omitted from the docs,
so Swagger does not render a misleading server-token authorize flow.

The OpenAPI schema includes executable examples for every request body. JSON
examples intentionally show optional aliases as `null` when sending both fields
would be ambiguous; the server drops nulls before routing. For local/custom
OpenAI-compatible endpoints, set `base_url` only when you intentionally want to
route away from the provider's default API host.

## Quick Start

### Install and Run (2 minutes)

On your own machine:

```bash
pip install abstractcore
abstractcore serve
# AbstractCore server
#   Config dir: ~/.abstractcore/config
#   URL:        http://127.0.0.1:8000
#   ...
#   Open the console (one-time link, valid 10 minutes):
#     http://127.0.0.1:8000/console#claim=...

export ABSTRACTCORE_AUTH_TOKEN="$(abstractcore serve --print-token)"   # for API clients
curl http://localhost:8000/health
# Response: {"status":"healthy"}
```

Open the printed link, then use the **Models** and **Engines** tabs. The server listens on
`127.0.0.1` only and created its bearer token for you (see
[First run](#first-run-on-your-machine)).

On a network or in production, choose the token yourself and bind every interface:

```bash
export ABSTRACTCORE_AUTH_TOKEN="acore-server-secret"
export OPENAI_API_KEY="sk-..."
abstractcore serve --host 0.0.0.0 --port 8000

# Or with uvicorn directly (no generated token: set ABSTRACTCORE_AUTH_TOKEN)
uvicorn abstractcore.server.app:app --host 0.0.0.0 --port 8000
```

### First run on your machine

`abstractcore serve` on a loopback address (`127.0.0.1`, the default, `localhost` or `::1`)
with neither `ABSTRACTCORE_AUTH_TOKEN` nor `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED` set
(nor their persisted forms, `abstractcore --set-server-auth-token` and
`abstractcore --allow-unauthenticated-server`):

- creates a bearer token once and keeps it in `<config dir>/server-token`, readable by you
  only (`~/.abstractcore/config/server-token` by default; `ABSTRACTCORE_CONFIG_DIR` moves it),
  and uses it as the server token on every start;
- prints a one-time console link, `http://127.0.0.1:<port>/console#claim=<code>`, valid for
  10 minutes and for one use. Opening it signs that browser tab in: the console exchanges the
  code for the token, keeps the token in the tab's session storage and removes the code from
  the address bar;
- prints the command-line equivalents.

| You want | Run |
|---|---|
| The token for an API client or the terminal | `abstractcore serve --print-token` |
| A fresh console link for a running server | `abstractcore serve --claim-url --port <port>` |
| Your own fixed token | `ABSTRACTCORE_AUTH_TOKEN=<token> abstractcore serve`, or write it into `<config dir>/server-token` |
| No auth at all (local development only) | `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1 abstractcore serve` |

The link is redeemed with `POST /acore/session/claim` `{"code": "<code>"}`, which returns
`{"ok": true, "token_type": "bearer", "token": "..."}`. It answers only a direct connection
from the same machine: a request from another address, one carrying a forwarding header
(`X-Forwarded-For`, `Forwarded`, `X-Real-IP`, ...) or one whose `Host` is not a loopback name
is refused with 403, and a used, expired or unknown code is refused with 403 too. When the
token comes from `ABSTRACTCORE_AUTH_TOKEN` (or `--set-server-auth-token`), no links are issued
and the route answers 404.

A server bound to any other address (`--host 0.0.0.0`, a LAN address) never generates a token:
set `ABSTRACTCORE_AUTH_TOKEN`, or every API call answers `server_auth_not_configured`. The
start banner says which case applies. Starting the app with `uvicorn` directly skips the first
run too.

### First Request

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN" \
  -d '{
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

Or with Python:

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["ABSTRACTCORE_AUTH_TOKEN"])

response = client.chat.completions.create(
    model="anthropic/claude-haiku-4-5",
    messages=[{"role": "user", "content": "Explain quantum computing"}]
)
print(response.choices[0].message.content)
```

---

## Configuration

You can configure the server through environment variables or through AbstractCore's centralized config. Environment variables always take precedence over config-persisted values.

```bash
# Persisted local/server config
abstractcore --set-server-auth-token acore-server-secret
abstractcore --set-api-key openai sk-...
abstractcore --set-api-key anthropic sk-ant-...
abstractcore --set-api-key openrouter sk-or-...
abstractcore --set-api-key portkey pk_...

# Optional hardening/defaults
abstractcore --set-server-base-url-allowlist "https://example.com/v1"
abstractcore --set-server-url-fetch-allowlist "https://files.example.com"
abstractcore --set-server-media-root /srv/abstractcore-media
abstractcore --set-server-host 127.0.0.1
abstractcore --set-server-port 8000
```

### Environment Variables

```bash
# Provider API keys
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENROUTER_API_KEY="sk-or-..."
export PORTKEY_API_KEY="pk_..."         # optional (Portkey)
export PORTKEY_CONFIG="pcfg_..."        # required for Portkey routing

# Server auth token. Authenticated clients can use all server-configured providers.
export ABSTRACTCORE_AUTH_TOKEN="acore-server-secret"

# Optional: also protect /docs, /docs-lite, /redoc, and /openapi.json.
export ABSTRACTCORE_SERVER_PROTECT_DOCS=1

# Local providers
export OLLAMA_BASE_URL="http://localhost:11434"          # (or legacy: OLLAMA_HOST)
export LMSTUDIO_BASE_URL="http://localhost:1234/v1"
export VLLM_BASE_URL="http://localhost:8000/v1"
export OPENAI_BASE_URL="http://localhost:1234/v1"
export OPENAI_API_KEY="your-endpoint-key"                # optional, if the endpoint requires auth

# Server bind (used by `abstractcore serve` and compatibility module entrypoints).
# The default is 127.0.0.1; 0.0.0.0 listens on every interface and needs ABSTRACTCORE_AUTH_TOKEN.
export HOST="127.0.0.1"
export PORT="8000"

# Debug mode
export ABSTRACTCORE_DEBUG=true

# Dangerous (multi-tenant hazard): allow unload_after for providers that can unload shared server state (e.g. Ollama)
export ABSTRACTCORE_ALLOW_UNSAFE_UNLOAD_AFTER=1

# Server security controls (recommended)
#
# - Request-level base_url overrides are loopback-only by default.
#   URL entries match scheme + exact host + default/explicit port + path-segment prefix.
#   Bare entries match hostname globs, e.g. "*.example.com".
export ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST="https://api.openai.com,https://example.com/v1"
#
# - Remote URL fetches for attachments are blocked for private/loopback/link-local targets by default (SSRF protection).
#   To allow specific hosts/prefixes, use the same structured allowlist syntax:
export ABSTRACTCORE_SERVER_URL_FETCH_ALLOWLIST="https://www.berkshirehathaway.com"
#
# - Local file paths in HTTP requests are disabled by default (including @/path/to/file in message strings).
#   To allow local file paths safely, restrict them under a single directory:
export ABSTRACTCORE_SERVER_MEDIA_ROOT="/srv/abstractcore-media"
#
# - Unsafe escape hatch: allow arbitrary local file paths from HTTP requests (not recommended)
export ABSTRACTCORE_SERVER_ALLOW_LOCAL_FILES=1
```

### Startup Options

```bash
# Using AbstractCore's built-in CLI
abstractcore serve --help                              # View all options
abstractcore serve --debug                             # Debug mode
abstractcore serve --port 8080                         # Custom port (binds 127.0.0.1)
abstractcore serve --host 0.0.0.0 --port 8080          # Every interface (set ABSTRACTCORE_AUTH_TOKEN)
abstractcore serve --print-token                       # Print the local server's token, then exit
abstractcore serve --claim-url --port 8080             # Print a fresh one-time console link, then exit
abstractcore serve --debug --port 8001                 # Debug on custom port
abstractcore serve --reload                            # Development auto-reload

# Compatibility module entrypoints
python -m abstractcore.server
python -m abstractcore.server.app

# Using uvicorn directly
uvicorn abstractcore.server.app:app --reload                # Development with auto-reload
uvicorn abstractcore.server.app:app --workers 4             # Production with multiple workers
uvicorn abstractcore.server.app:app --port 3000             # Custom port
```

---

## API Endpoints

### Endpoint Map

All API operations except `GET /health` use the same server auth policy:
send `Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN` when `ABSTRACTCORE_AUTH_TOKEN` is configured. Provider-key overrides use
`X-AbstractCore-Provider-API-Key`. Provider keys in request bodies remain disabled; select
discovery endpoints accept an `api_key` query parameter for tooling/Swagger UI convenience.

| Group | Method | Endpoint | Purpose | Main parameters |
|---|---:|---|---|---|
| Health | GET | `/health` | Liveness/version probe; never requires auth | none |
| Console | GET | `/console` | Web console page; never requires auth (its API calls do) | none |
| Console | GET | `/console/fragment/{kind}` | Embeddable Models/Engines screen as `{kind, html, js, css}`; never requires auth | path `kind`: `models` or `engines` |
| Console | POST | `/acore/session/claim` | Trade a one-time console link code for the bearer token ([first run](#first-run-on-your-machine)); loopback peers only, no auth | JSON `code` |
| Configuration | GET | `/v1/config/capability-defaults` | List explicit input/output/embedding/rerank route defaults | none |
| Configuration | PUT | `/v1/config/capability-defaults/{kind}/{modality}` | Set one capability route default | path `kind`, `modality`; body `provider`, `model`, `base_url`, `options` |
| Configuration | PUT | `/v1/config/capability-defaults/{kind}/{modality}/{task}` | Set one task-specific generated-media route default | path `kind`, `modality`, `task`; body `provider`, `model`, `base_url`, `options` |
| Configuration | DELETE | `/v1/config/capability-defaults/{kind}/{modality}` | Clear one capability route default | path `kind`, `modality` |
| Configuration | DELETE | `/v1/config/capability-defaults/{kind}/{modality}/{task}` | Clear one task-specific generated-media route default | path `kind`, `modality`, `task` |
| Discovery | GET | `/v1/models` | List models and filter by provider/capabilities | `provider`, `input_type`, `output_type`, `capability_route`, `base_url`, `api_key` |
| Discovery | GET | `/providers` | Provider status/capabilities | `include_models` |
| Discovery | GET | `/v1/vision/providers/` | AbstractVision provider catalog for image/video generation models | optional `task`, `provider`, `include_models`, `base_url`, `api_key` |
| Discovery | GET | `/v1/vision/adapters` | Installed compatible AbstractVision adapter catalog for one provider/model/task route | optional `provider`, `model`, `task`, `base_url`, `api_key` |
| Discovery | GET | `/v1/audio/voices` | AbstractVoice voice/profile catalog for TTS | optional `provider`, `model`, `language`, `providers_only`, `base_url`, `api_key` |
| Discovery | GET | `/v1/audio/languages` | Languages each TTS, STT and cloning engine accepts (no model loaded) | optional `kind` (`tts`/`stt`/`cloning`), `provider` |
| Discovery | GET | `/v1/audio/speech/models` | AbstractVoice TTS model/provider catalog | optional `provider`, `base_url`, `api_key` |
| Discovery | GET | `/v1/audio/speech/providers` | AbstractVoice TTS provider catalog | optional `base_url` |
| Discovery | GET | `/v1/audio/transcriptions/models` | AbstractVoice STT model/provider catalog | optional `provider`, `base_url`, `api_key` |
| Discovery | GET | `/v1/audio/transcriptions/providers` | AbstractVoice STT provider catalog | optional `base_url` |
| Discovery | GET | `/v1/voice/clone/providers` | AbstractVoice voice clone provider catalog | optional `base_url` |
| Discovery | GET | `/v1/voice/clones` | Cloned voices: your own, designed and built-in | optional `provider`, `model`, `language` |
| Chat | POST | `/v1/chat/completions` | OpenAI-compatible chat, streaming, tools, media | `model`, `messages`, `stream`, `tools`, `tool_choice`, `temperature`, `max_tokens`, `base_url`, `agent_format`, `thinking` |
| Chat | POST | `/{provider}/v1/chat/completions` | Provider-scoped chat route where body model is unprefixed | path `provider`, body `model`, `messages`, chat parameters |
| Responses | POST | `/v1/responses` | OpenAI Responses API (`object:"response"`) + legacy chat fallback | `model`, `input` or `messages`, `stream`, generation parameters, `base_url`, `agent_format`, `thinking`, `prompt_cache_key`, `prompt_cache_binding` |
| Embeddings | POST | `/v1/embeddings` | OpenAI-compatible embedding vectors | `model`, `input`, `dimensions`, `encoding_format`, `user`, `base_url` |
| Decisions | POST | `/v1/decisions` | Typed questions (choice / noul / score) about a state, answered by a local or hosted decision model with calibrated probabilities (System One request/answer shape) | `model`, `state`, `questions`, `truncate` |
| Decisions | POST | `/{provider}/v1/decisions` | Provider-scoped decisions route where the body model is unprefixed | path `provider`, body `model`, `state`, `questions`, `truncate` |
| Images | POST | `/v1/images/generations` | Text-to-image generation | `prompt`, optional `model`, `provider`, `base_url`, `width`, `height`, `size`, `n`, `seeds`, `steps`, `guidance_scale`, `seed`, `lora_adapters`, `quality`, `memory_mode`, `quantize`, `extra` |
| Images | POST | `/{provider}/v1/images/generations` | Provider-scoped text-to-image route where body model is unprefixed | path `provider`, body `model`, optional `base_url`, image generation parameters |
| Images | POST | `/v1/images/edits` | Image edit/inpaint via multipart form | `prompt`, `image`, optional `mask`, repeatable `reference_images`, `model`, `provider`, `base_url`, `n`, `seeds`, `size`, `steps`, `guidance_scale`, `seed`, `lora_adapters_json`, `memory_mode`, `quantize`, `extra_json` |
| Images | POST | `/{provider}/v1/images/edits` | Provider-scoped image edit route where body model is unprefixed | path `provider`, optional `base_url`, image edit form fields |
| Images | POST | `/v1/images/upscale` | Image upscaling via multipart form | `image`, optional `model`, `provider`, `base_url`, `scale`, `resolution`, `softness`, `seed`, `quantize`, `vae_tiling`, `memory_mode`, `extra_json` |
| Images | POST | `/{provider}/v1/images/upscale` | Provider-scoped image upscale route where body model is unprefixed | path `provider`, optional `base_url`, image upscale form fields |
| Videos | POST | `/v1/videos/generations` | Text-to-video generation; the response carries the soundtrack's `audio` object and `memory_mode_used` | `prompt`, optional `model`, `provider`, `base_url`, `width`, `height`, `fps`, `num_frames`, `n`, `seeds`, `steps`, `guidance_scale`, `guidance_2`, `flow_shift`, `lora_adapters`, `memory_mode`, `quantize`, `soundscape`, `music`, `generate_audio`, `audio_shift`, `extra` |
| Videos | POST | `/{provider}/v1/videos/generations` | Provider-scoped text-to-video route where body model is unprefixed | path `provider`, body `model`, optional `base_url`, video generation parameters |
| Videos | POST | `/v1/videos/edits` | Image-to-video via multipart form | `prompt`, `image`, optional `model`, `provider`, `base_url`, `width`, `height`, `fps`, `num_frames`, `n`, `seeds`, `steps`, `guidance_scale`, `guidance_2`, `flow_shift`, `lora_adapters_json`, `memory_mode`, `quantize`, `soundscape`, `music`, `generate_audio`, `audio_shift`, `extra_json` |
| Videos | POST | `/{provider}/v1/videos/edits` | Provider-scoped image-to-video route where body model is unprefixed | path `provider`, optional `base_url`, image-to-video form fields |
| Vision Jobs | POST | `/v1/vision/jobs/images/generations` | Async image generation with polling and progress events | same body as `/v1/images/generations` |
| Vision Jobs | POST | `/v1/vision/jobs/images/edits` | Async image edit with polling and progress events | same form fields as `/v1/images/edits` |
| Vision Jobs | POST | `/v1/vision/jobs/images/upscale` | Async image upscale with polling and progress events | same form fields as `/v1/images/upscale` |
| Vision Jobs | POST | `/v1/vision/jobs/videos/generations` | Async text-to-video with polling and progress events | same body as `/v1/videos/generations` |
| Vision Jobs | POST | `/v1/vision/jobs/videos/edits` | Async image-to-video with polling and progress events | same form fields as `/v1/videos/edits` |
| Vision Jobs | GET | `/v1/vision/jobs/{job_id}` | Poll/consume async job state (`queued`, `running`, `succeeded`, `failed`, `cancelled`); a succeeded job's `result` is the synchronous response body; a refused job carries `error_code`, `error_field`, `error_supported` | path `job_id`, query `consume` |
| Vision Jobs | POST | `/v1/vision/jobs/{job_id}/cancel` | Cancel a queued or running job; the backend stops at its next step (`404` for an unknown job) | path `job_id` |
| Vision Models | GET | `/v1/vision/models` | Available AbstractVision model catalog; each entry lists `memory_modes`, `supports_audio` and `audio_fields`; `defaults` holds the server default per task | optional `task`, `provider`, `detail` (adds AbstractVision's `memory_peaks`), `base_url`, `api_key` |
| Audio | POST | `/v1/audio/transcriptions` | Speech-to-text multipart endpoint. Local engines answer `{text, language, detected_language}`: `language` is what the engine was told (`null` = it detected the language), `detected_language` the ISO 639-1 code it reported (`null` when it reports none). | `file`, optional `provider`, `model`, `language` (ISO 639-1; absent = detected), `prompt`, `response_format`, `temperature`, `format`, `base_url` |
| Audio | POST | `/{provider}/v1/audio/transcriptions` | Provider-scoped speech-to-text route where body model is unprefixed | path `provider`, optional `base_url`, STT form fields |
| Audio | POST | `/v1/audio/speech` | Text-to-speech endpoint | `input`/`text`, optional `provider`, `model`, `voice`, `response_format`/`format`, `speed`, `instructions`, `profile`, `quality_preset`, `quality`, `one_shot`, `base_url` |
| Audio | POST | `/{provider}/v1/audio/speech` | Provider-scoped text-to-speech route where body model is unprefixed | path `provider`, optional `base_url`, TTS body fields |
| Audio | POST | `/v1/audio/speech/stream` | Text-to-speech JSON Lines stream endpoint | Local/plugin TTS stream events; currently `wav` segment chunks only |
| Audio | POST | `/{provider}/v1/audio/speech/stream` | Provider-scoped text-to-speech stream route | path `provider`; currently local/plugin `wav` segment chunks only |
| Audio | POST | `/v1/voice/clone` | AbstractVoice-compatible voice-clone/custom-voice extension | `file`, optional `provider`, `model`, `tts_model`, `cloning_engine`, `base_url`, `name`, `reference_text`, `language`, `validate` |
| Audio | POST | `/{provider}/v1/voice/clone` | Provider-scoped voice-clone route where body model is unprefixed | path `provider`, optional `base_url`, voice-clone form fields |
| Audio | GET | `/v1/voice/clones/{voice_id}` | One cloned voice's stored record | path `voice_id` |
| Audio | PATCH | `/v1/voice/clones/{voice_id}` | Rename a cloned voice and/or replace its reference transcript | path `voice_id`; body `name` and/or `reference_text` |
| Audio | DELETE | `/v1/voice/clones/{voice_id}` | Delete a cloned voice (built-in voices are read-only) | path `voice_id` |
| Audio | POST | `/v1/voice/design` | Create a reusable voice from a written description | body `description`, optional `name`, `language`, `text` |
| Audio | POST | `/v1/audio/translations` | Reserved OpenAI-compatible translation route | `file`, `model`; returns `501` in this version |
| Audio | POST | `/v1/audio/music` | Extension endpoint for text-to-music and sound-effect plugins | `prompt`/`input`/`text`, optional `task`, `provider`, `model`, `lyrics`, `seconds`/`duration_s`, `seed`, `num_inference_steps`, `guidance_scale`, `format`; requires a music capability plugin |
| Audio | POST | `/{provider}/v1/audio/music` | Backend-scoped text-to-music route | path `provider`, music body fields |
| Scene3D | POST | `/v1/scene3d/generations` | Extension endpoint for 3D generation plugins | `prompt` (text→3D) or `image_b64` (image→3D), optional `provider`, `model`, `task` (`t23d`/`i23d`), `format` (`glb` default), backend options (`seed`, `mc_resolution`, …); returns raw model bytes; requires a scene3d capability plugin |
| Scene3D | POST | `/{provider}/v1/scene3d/generations` | Backend-scoped 3D generation route | path `provider` (e.g. `triposr`, `step1x`, `hunyuan3d21`, `trellis2`), scene3d body fields |
| Camera | GET | `/v1/camera/devices` | List cameras (non-invasive discovery) | none; requires a camera capability plugin |
| Camera | POST | `/v1/camera/open` | Claim a camera and start its session | optional `camera` |
| Camera | POST | `/v1/camera/close` | Release a camera | optional `camera` |
| Camera | GET | `/v1/camera/status` | Camera status (one or all) | optional `camera` |
| Camera | GET | `/v1/camera/preview` | Latest live-view frame (JPEG) | optional `camera` |
| Camera | POST | `/v1/camera/photo` | Capture a photo | optional `camera`, `timeout_s` |
| Camera | POST | `/v1/camera/video` | Record a bounded video clip | `duration_s`, optional `camera`, `timeout_s` |
| Camera | POST | `/v1/camera/recording/stop` | Stop a running recording | optional `camera` |
| Camera | POST | `/v1/camera/detection` | Arm detection (motion/lightning/meteor) | detection fields; optional `camera` |
| Camera | POST | `/v1/camera/detection/stop` | Disarm detection | optional `camera` |
| Camera | GET | `/v1/camera/events` | Camera event log (cursor-paginated) | optional `camera`, cursor params |
| Runtime | POST | `/acore/models/load` | Load and keep warm a task-specific model runtime | optional `task` (`text_generation` default, `image_generation`, `video_generation`, `text_to_video`, `image_to_video`, `tts`, `stt`, `music` or `sound` and their aliases), `provider`, `model`, `options`, `pin`, `lock`, `base_url`, `timeout_s` |
| Runtime | GET | `/acore/models/loaded` | List task-aware loaded runtimes, merged with a host sweep of local model servers (Ollama/LM Studio) and with every model held in the server process (MLX, HuggingFace, embeddings) | optional `task` (including `embedding`, and `music` or `sound` and their aliases), `provider`, `model` |
| Runtime | POST | `/acore/models/unload` | Unload a task-specific runtime and eject the model from every holder in the server process; a locked runtime returns `409` unless `force` | `runtime_id` or `provider` + `model`, optional `task`, `base_url`, `force`, `options` |
| Runtime | POST | `/acore/models/lock` | Lock a resident text runtime against unloading, adopting a sweep-resident model when no runtime is managed for it (`409 model_not_resident` otherwise) | `runtime_id` or `provider` + `model`, optional `base_url` |
| Runtime | POST | `/acore/models/unlock` | Clear a text runtime's lock (works even after eviction) | `runtime_id` or `provider` + `model`, optional `base_url` |
| Runtime | GET | `/acore/models/context_estimate` | Analytical context-fit estimate for a provider/model on this host | `provider`, `model`, optional `context_length` |
| Email | GET | `/acore/email` | The email account, policy, limits and last test (`email_settings_v1`; never a secret) — see [Email](email.md) | — |
| Email | POST | `/acore/email/discover` | Find the mailbox's IMAP and SMTP servers from its address; `defaults` holds the values a form pre-fills (discovered, else the standard `imap.<domain>` 993 / `smtp.<domain>` 465 SSL) — see [Email](email.md#server-discovery) | JSON `address` |
| Email | PUT | `/acore/email` | Connect: test IMAP/SMTP, then store (the password is sealed, never returned). Without `imap` and `smtp` the servers are discovered from the address (400 `email_discovery_failed` with `tried` when none are found); sets the email address when none is stored | JSON `address`, `password`, optional `imap{host,port,security,folder,ca_file}`, `smtp{...}`, `display_name` (default: the stored one, else the local part), `username` (default: the discovered form, else the address), `registered_address`, `test` |
| Email | POST | `/acore/email/test` | Sign in to IMAP and SMTP with the stored account | — |
| Email | DELETE | `/acore/email` | Disconnect: delete the credentials and account (policy and limits kept) | — |
| Email | PUT | `/acore/email/policy` | Replace the recipient policy | JSON `mode` (`allowlist`/`denylist`), `entries` |
| Email | POST | `/acore/email/policy/check` | Evaluate recipients against the policy | JSON `addresses` |
| Email | PUT | `/acore/email/limits` | Set the send limits | JSON `per_hour`, `per_day` |
| Email | PUT | `/acore/email/enabled` | Turn email on or off | JSON `enabled` |
| Email | PUT | `/acore/email/agent-tools` | Turn **Agent email tools** on or off (default off); the response's `agent_tools` is `{enabled, active, reason}` | JSON `enabled` |
| Email | PUT | `/acore/email/folder` | Set the folder the mailbox is read from, without connecting again | JSON `folder` (empty = `INBOX`) |
| Email | PUT | `/acore/email/registered-address` | Set your own address (the default allowlist entry) | JSON `address` |
| Email | POST | `/acore/email/oauth/start`, `/acore/email/oauth/finish` | OAuth2 sign-in (device code or browser on the server's machine), then connect; `finish` answers `{pending: true}` until the sign-in is approved and a flow is used once | JSON `address`, `provider`, optional `client_id` (empty = the built-in client when registered), `client_secret`, `flow`, `tenant`, `ca_file`; then `flow_id`, `wait_s` (at most 60) |
| Email | POST | `/acore/email/oauth/cancel` | Drop a pending OAuth2 sign-in (closes its loopback listener) | JSON `flow_id` |
| Models & engines | GET | `/acore/host/profile` | Host profile: accelerator, memory ceiling, free memory, disk per model store (see [Local Models](models.md)) | optional `refresh` |
| Models & engines | GET | `/acore/models/catalog` | Downloadable model catalog with presence and fit verdicts | `q`, `engine`, `fits`, `hub`, `tag`, `hub_page`, `hub_page_size` |
| Models & engines | GET | `/acore/models/installed` | Installed models per engine, with sizes and delete blockers | optional `provider` |
| Models & engines | POST | `/acore/models/download` | Start (or join) a download job | `provider`, `artifact`, `dry_run`, optional `expected_bytes` |
| Models & engines | POST | `/acore/models/delete` | Start a delete job; `409` with `delete_blockers` when refused | `provider`, `artifact`, `dry_run`, `force` |
| Models & engines | GET | `/acore/engines` | Engine status (see [Local Engines](engines.md)) | optional `probe` |
| Models & engines | POST | `/acore/engines/{id}/install` | Install an engine as a job (`403` unless allowed, `409` when busy) | `dry_run`, `force` |
| Models & engines | GET | `/acore/jobs`, `/acore/jobs/{id}` | Download/delete/install jobs, newest first | `kind`, `status` |
| Models & engines | POST | `/acore/jobs/{id}/cancel` | Cancel a job | none |
| Runtime | GET | `/acore/memory` | Best-effort host memory snapshot (RAM, process, device backend incl. process-local and cross-process accelerator-heap bytes, host identity) | none |
| Prompt Cache | GET | `/acore/prompt_cache/stats` | Cache stats on a loaded gateway runtime or upstream AbstractEndpoint; with no selector, enumerate stats across all loaded runtimes | optional `provider` + `model` or `base_url`; provider key header if required |
| Prompt Cache | GET | `/acore/prompt_cache/capabilities` | Cache capability discovery on a loaded gateway runtime or upstream AbstractEndpoint | `provider` + `model` or `base_url`; provider key header if required |
| Prompt Cache | POST | `/acore/prompt_cache/set` | Select/create a cache key locally or upstream | `provider` + `model` or `base_url`, `key`, `make_default`, `ttl_s` |
| Prompt Cache | POST | `/acore/prompt_cache/update` | Prepare prompt/messages/tools locally or upstream | `provider` + `model` or `base_url`, `key`, `prompt` or `messages`, `system_prompt`, `tools`, optional `thinking`, `ttl_s` |
| Prompt Cache | POST | `/acore/prompt_cache/fork` | Fork one cache key to another locally or upstream | `provider` + `model` or `base_url`, `from_key`, `to_key`, `make_default`, `ttl_s` |
| Prompt Cache | POST | `/acore/prompt_cache/clear` | Clear local or upstream cache state | `provider` + `model` or `base_url`, optional `key` |
| Prompt Cache | POST | `/acore/prompt_cache/prepare_modules` | Prepare reusable module/tool context locally or upstream | `provider` + `model` or `base_url`, `namespace`, `modules`, `make_default`, `ttl_s`, `version` |
| Prompt Cache | POST | `/acore/prompt_cache/key_meta` | Merge caller attribution metadata into an existing cache key | `runtime_id` or `provider` + `model` or `base_url`, `key`, `meta` |
| Memory Blocs | POST | `/acore/blocs/upsert_text` | Persist extracted text into the gateway-local bloc store or an upstream AbstractEndpoint bloc store | optional `base_url`, `path`, `content`, optional bloc metadata |
| Memory Blocs | GET | `/acore/blocs` | List gateway-local or upstream bloc records | optional `base_url`, `sha256`, `bloc_id` |
| Memory Blocs | GET | `/acore/blocs/record` | Inspect a gateway-local or upstream bloc record | optional `base_url`, `sha256` or `bloc_id` |
| Memory Blocs | POST | `/acore/blocs/delete` | Delete one bloc with optional live KV safety checks | optional `base_url`, `sha256` or `bloc_id`, `delete_kv`, `clear_loaded`, `force`, `dry_run` |
| Memory Blocs | GET | `/acore/blocs/kv/manifest` | Inspect a gateway-local or upstream bloc KV manifest | `provider` + `model` or `base_url`, `sha256` or `bloc_id`, optional `artifact_path` |
| Memory Blocs | GET | `/acore/blocs/kv/list` | List manifest-backed bloc KV artifacts | optional `base_url`, `provider`, `model`, `sha256`, `bloc_id` |
| Memory Blocs | POST | `/acore/blocs/kv/ensure` | Compile or validate a local or upstream provider-backed bloc KV artifact | `provider` + `model` or `base_url`, `sha256` or `bloc_id`, optional `artifact_path`, `force_rebuild`, `debug` |
| Memory Blocs | POST | `/acore/blocs/kv/load` | Load or fork a local or upstream provider-backed bloc KV artifact into a cache key | `provider` + `model` or `base_url`, `sha256` or `bloc_id`, optional `artifact_path`, `stable_cache_key`, `key`, `make_default`, `force_rebuild`, `debug` |
| Memory Blocs | POST | `/acore/blocs/kv/delete` | Delete one bloc KV artifact with live-binding safety | `provider` + `model` or `base_url` when checking live state, `sha256` or `bloc_id`, optional `artifact_path`, `clear_loaded`, `force`, `dry_run`, `debug` |
| Memory Blocs | POST | `/acore/blocs/kv/prune` | Delete matching bloc KV artifacts by filter | optional `provider`, `model`, `base_url`, `sha256`, `bloc_id`, `clear_loaded`, `force`, `dry_run`, `debug` |
| Capabilities | GET | `/v1/capabilities` | Inspect optional capability plugin availability and backend metadata | none |
| Capabilities | GET | `/v1/capabilities/{capability}/providers` | List normalized providers for one capability plugin | path `capability`, optional `task` |
| Capabilities | GET | `/v1/capabilities/{capability}/models` | List normalized models for one capability plugin | path `capability`, optional `task`, `provider` |
| Audio | GET | `/v1/audio/music/providers` | List music capability providers | optional `task` (none: every task, sound-effect models included) |
| Audio | GET | `/v1/audio/music/models` | List music capability models | optional `task`, `provider` |

### Capability Routing Defaults

`/v1/config/capability-defaults` exposes the execution host's explicit route
defaults for `input`, `output`, `embedding`, and `rerank` capabilities. Gateway
uses this route as its control-plane source when `ABSTRACTCORE_SERVER_BASE_URL`
points at a remote Core server.

Generated-media defaults may use task-specific routes such as
`output.image.text_to_image`, `output.image.image_to_image`,
`output.image.image_upscale`, `output.video.text_to_video`, and
`output.video.image_to_video`. The broad `output.image` and `output.video`
routes remain compatibility fallbacks; Gateway Console presents the
task-specific routes as the normal generated-media configuration surface.

These defaults are configuration only; they do not load a model. Use the
runtime residency routes under `/acore/models/*` to inspect or change
provider-loaded state.

### Shared Request Conventions

- `model` usually uses `provider/model` format, for example
  `openai/gpt-4o-mini`, `anthropic/claude-haiku-4-5`,
  `ollama/qwen3:4b`, `lmstudio/qwen/qwen3-vl-4b`, or
  `openai-compatible/my-model`.
- `base_url` is an AbstractCore extension for routing a provider to a specific
  OpenAI-compatible endpoint. Loopback URLs are allowed by default; non-loopback
  URLs require `ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST`.
- Media routes also accept an optional `provider` routing hint. This is mainly
  useful when you omit `model`, use a provider-scoped route, or pair a custom
  `base_url` with the default local/plugin path.
- `X-AbstractCore-Provider-API-Key` overrides only the requested upstream
  provider for that request. It does not replace the AbstractCore server token.
- On the capability discovery routes (`/v1/capabilities...`, `/v1/audio/music/providers|models|provider-details`)
  the key reaches one provider only: the one named with `?provider=<id>` (voice: `openai` or an OpenAI-compatible
  server; music: a backend such as `acemusic`), the configured music backend, or the single vision endpoint. A
  request that sends the key without naming one provider (for example `GET /v1/capabilities`) is refused with
  400 instead of handing the key to every provider it checks.
- Provider keys in request bodies remain disabled; use `X-AbstractCore-Provider-API-Key`
  for per-request upstream overrides. Select discovery endpoints accept an `api_key`
  query parameter for tooling/Swagger UI convenience.
- Remote URL media fetches are SSRF-protected by default. Local file paths are
  disabled unless `ABSTRACTCORE_SERVER_MEDIA_ROOT` or
  `ABSTRACTCORE_SERVER_ALLOW_LOCAL_FILES=1` is configured.

### Chat Completions

**Endpoint:** `POST /v1/chat/completions`

Standard OpenAI-compatible endpoint. Works with all providers.

Server auth:
- If `ABSTRACTCORE_AUTH_TOKEN` is configured, every non-health endpoint requires
  `Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN`. Authenticated clients can use all
  provider keys/endpoints configured on the server.
- If `ABSTRACTCORE_AUTH_TOKEN` is not configured, either set
  `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1` for intentional local/dev use, or provide an
  upstream provider key explicitly via `X-AbstractCore-Provider-API-Key`.
- Health checks (`GET /health`) are always unauthenticated.

**Request:**
```json
{
  "model": "provider/model-name",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hello!"}
  ],
  "temperature": 0.7,
  "max_tokens": 1000,
  "stream": false
}
```

**Key Parameters:**
- `model` (required): Prefer `"provider/model-name"` (e.g., `"openai/gpt-4o-mini"`). If you pass a bare model name (no `/`), the server will best-effort auto-detect a provider.
- `messages` (required): Array of message objects
- `stream` (optional): Enable streaming responses
- `tools` (optional): Tools for function calling
- `response_format` (optional): OpenAI structured outputs — `{"type": "text"}` (default), `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {...}}`. See [Structured outputs](#structured-outputs-response_format) below.
- `agent_format` (optional, AbstractCore extension): Tool-call syntax output format for agentic clients (`"auto"|"openai"|"codex"|"qwen3"|"llama3"|"gemma"|"xml"|"passthrough"`). When omitted, the server auto-detects from user-agent + model heuristics.
- `api_key` (deprecated/disabled, AbstractCore extension): Provider API keys are not accepted in request bodies. Configure provider keys on the server or use `X-AbstractCore-Provider-API-Key` for a per-request provider override. Select discovery endpoints accept an `api_key` query parameter for tooling/Swagger UI convenience.
- `base_url` (optional, AbstractCore extension): Override the provider endpoint (include `/v1` for OpenAI-compatible servers like LM Studio / vLLM / OpenRouter)
- `unload_after` (optional, AbstractCore extension): If `true`, calls `llm.unload_model(model)` after the request completes. Disabled for `ollama/*` unless `ABSTRACTCORE_ALLOW_UNSAFE_UNLOAD_AFTER=1`.
- `prompt_cache_key` (optional, AbstractCore extension): Best-effort prompt caching key (semantics depend on provider/backend). See `docs/prompt-caching.md`.
- `prompt_cache_binding` (optional, AbstractCore extension): Exact durable bloc binding returned
  by `/acore/blocs/kv/load`. When supplied, the server verifies the cache key before generation or
  streaming; stale/missing bindings return `409`.
- `prompt_cache_retention` (optional, AbstractCore extension): Prompt cache retention policy (OpenAI: `"in_memory"` or `"24h"`; ignored by other providers). See `docs/prompt-caching.md`.
- `thinking` (optional, AbstractCore extension): Unified thinking/reasoning control (`null|"auto"|"on"|"off"|"none"` or `"low"|"medium"|"high"|"xhigh"` when supported). Note: `"none"` is treated as an alias for `"off"`.
- `temperature`, `max_tokens`, `top_p`: Standard LLM parameters

#### Thinking (AbstractCore extension)

The server forwards `thinking` to the underlying provider using AbstractCore’s unified thinking mapping (see [Generation Parameters](generation-parameters.md)).

Example (route to LM Studio + Qwen3.5, disable thinking):

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lmstudio/qwen3.5-27b@q4_k_m",
    "base_url": "http://localhost:1234/v1",
    "messages": [{"role": "user", "content": "Compute 17*23 - 19*11. Reply with the integer only."}],
    "thinking": "none",
    "max_tokens": 64
  }'
```

Notes:
- On **LM Studio**, `thinking="none"` maps to the top-level `reasoning_effort: "none"`, which LM Studio maps into the model's chat template; the Qwen empty-think-block prefill is used only if the server rejects that field. This avoids injecting “reasoning effort” instructions into the system prompt.
- Not every backend supports per-effort budgets for `low|medium|high`; when unavailable, levels degrade to “thinking enabled”.

**Example with streaming:**

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["ABSTRACTCORE_AUTH_TOKEN"])

stream = client.chat.completions.create(
    model="ollama/qwen3-coder:30b",
    messages=[{"role": "user", "content": "Write a story"}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

#### Structured outputs (`response_format`)

`POST /v1/chat/completions` (and the provider-specific route) accepts OpenAI's `response_format`
on every provider:

- `{"type": "json_object"}` — the answer is a JSON object.
- `{"type": "json_schema", "json_schema": {"name": "invoice", "schema": {...}, "strict": true}}` —
  the answer matches your JSON Schema. `name` uses letters, digits, `_` and `-` (up to 64), and the
  root schema describes an object.

Providers that can constrain decoding (Ollama, LM Studio, llama.cpp and OpenAI-compatible servers,
MLX or Transformers with Outlines, Anthropic) receive your schema as is; other providers get it in
the prompt. Every answer is validated against your schema through AbstractCore's
[structured-output handler](structured-output.md), with feedback retries when it does not match.
The validator covers the schema subset OpenAI structured outputs accept (types, `properties`,
`required`, `additionalProperties`, `items`/`prefixItems`, `enum`/`const`, `anyOf`/`oneOf`/`allOf`,
local `$ref` into `$defs`, length, size, `pattern` and numeric bounds); `format` and annotation
keywords are accepted and not enforced.

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN" \
  -d '{
    "model": "ollama/qwen3:4b",
    "messages": [{"role": "user", "content": "Extract: Ada Lovelace, born 1815."}],
    "response_format": {"type": "json_schema", "json_schema": {"name": "person", "strict": true,
      "schema": {"type": "object", "properties": {"name": {"type": "string"}, "born": {"type": "integer"}},
                 "required": ["name", "born"], "additionalProperties": false}}}
  }'
```

The validated JSON is the message `content`. With `"stream": true` it arrives as one content chunk
followed by the stop chunk and `[DONE]`, because the answer is validated before it is sent.

| Status | `error.code` | When |
|---|---|---|
| `400` | `invalid_response_format` | The `response_format` is not usable (unknown `type`, missing `name` or `schema`, a schema that does not describe an object or is not valid); `error.param` names the field. Checked before any model loads. |
| `400` | `unsupported_parameter` | `response_format` sent together with `tools`; send one or the other. |
| `500` | `structured_output_invalid` | The model's answer still did not match the schema after the retries; the message names the first violation. |

An unknown provider, or a model the provider reports missing, answers `404` with
`code: "model_not_found"` in the same OpenAI error envelope.

#### Provider `base_url` override (AbstractCore extension)

Route a provider to a specific endpoint (useful for remote OpenAI-compatible servers):

Security notes:
- Request-level `base_url` overrides are **loopback-only by default**. To allow additional
  origins or host globs, set `ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST`. URL entries are parsed
  and matched on scheme, exact host, effective port, and path-segment prefix.
- If the server has an environment provider key set (e.g. `OPENAI_API_KEY`) and you route to a **non-loopback** `base_url`, the request is refused unless the provider key was supplied explicitly with `X-AbstractCore-Provider-API-Key`, or with `Authorization` when server auth is disabled.

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lmstudio/qwen/qwen3-4b-2507",
    "base_url": "http://localhost:1234/v1",
    "messages": [{"role": "user", "content": "Hello from a remote LM Studio endpoint"}]
  }'
```

#### Provider Authentication

Do not put provider keys in request bodies. Those fields are disabled because they leak through
logs, shell history, browser history, and reverse proxies. For discovery/model catalog endpoints,
an `api_key` query parameter exists for tooling/Swagger UI convenience, but headers remain preferred.

```bash
# Preferred: configure provider keys on the server and authenticate to AbstractCore.
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN" \
  -d '{
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

When `ABSTRACTCORE_AUTH_TOKEN` is not configured, either set
`ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1` for intentional local/dev use, or provide an
upstream provider key explicitly via `X-AbstractCore-Provider-API-Key`. Once server auth is
enabled, `Authorization` is reserved for the AbstractCore server auth token and is never forwarded
upstream.

To override a single upstream provider while still using the server auth token, send the provider
key in `X-AbstractCore-Provider-API-Key`. The override applies only to the requested provider:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN" \
  -H "X-AbstractCore-Provider-API-Key: $ANTHROPIC_API_KEY" \
  -d '{
    "model": "anthropic/claude-haiku-4-5",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Provider-Specific Chat Route

**Endpoint:** `POST /{provider}/v1/chat/completions`

This route is useful for clients that already route by base URL path and expect
the body `model` to be provider-local. It is equivalent to using
`POST /v1/chat/completions` with `model="{provider}/{model}"`.

Parameters:
- Path `provider` (required): provider route prefix such as `openai`,
  `anthropic`, `ollama`, `openrouter`, `portkey`, `lmstudio`, `vllm`, or
  `openai-compatible`.
- Body `model` (required): provider-local model id, without the provider prefix.
- Body `messages`, `stream`, `tools`, `tool_choice`, `agent_format`,
  `thinking`, `base_url`, and other chat parameters behave like
  `/v1/chat/completions`.

Example:

```bash
curl -X POST http://localhost:8000/openai/v1/chat/completions \
  -H "Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Media generation endpoints (optional)

AbstractCore Server can optionally expose OpenAI-compatible **image/video generation** and **audio** endpoints, plus **extension** endpoints for **3D generation** (`/v1/scene3d/generations`) and **camera piloting** (`/v1/camera/*`). OpenAI has no 3D or camera API, so these follow the same shape as `/v1/audio/music`: raw bytes back, `501` with an install hint when the plugin is absent.

Important notes:
- These are **interoperability-first** endpoints (return `b64_json` or raw bytes), not an artifact-first durability contract.
- If the required plugin/backend is not available, the server returns `501` with actionable messaging.
- Long-running generation handlers (music, speech, 3D) run in the server threadpool, so one synchronous generation does not stall other requests.

3D example (image→3D through the `abstract3d` plugin):

```bash
# image_b64 is the base64 of a source image; returns raw GLB bytes.
curl -sS -X POST "$BASE/v1/scene3d/generations" \
  -H "Content-Type: application/json" \
  -d "{\"image_b64\":\"$(base64 -i photo.jpg)\",\"task\":\"i23d\",\"provider\":\"triposr\",\"format\":\"glb\"}" \
  -o reconstruction.glb
```

Camera example (capture one photo through the `abstractcamera` plugin):

```bash
curl -sS "$BASE/v1/camera/devices"                 # non-invasive discovery
curl -sS -X POST "$BASE/v1/camera/open"            # claim the default device
curl -sS -X POST "$BASE/v1/camera/photo" -o shot.jpg
curl -sS -X POST "$BASE/v1/camera/close"
```

#### Capability catalogs

Thin clients can preflight the configured media surface without importing
`abstractvision` or `abstractvoice` directly:

| Endpoint | Purpose | Notes |
|---|---|---|
| `GET /v1/vision/providers/` | Lists provider image/video catalog entries through the selected AbstractVision backend. | Optional `task`, `provider`, `include_models`, `base_url`, `api_key`. Set `include_models=true` to include full provider model catalogs (slower). |
| `GET /v1/audio/voices` | Lists TTS profiles/voices, active profile, active model, and bounded catalog data through AbstractVoice. | Optional `provider`, `model`, `language`, `providers_only`, `base_url`, `api_key`. Every voice record carries `voice_id`, `name`, `kind`, `provider`, `model`, `languages` and `language`. |
| `GET /v1/audio/languages` | Languages per engine for `tts`, `stt` and `cloning`. | Optional `kind`, `provider`. Answered from static tables; no engine is built. |
| `GET /v1/audio/speech/models` | TTS model id projection with provider/model route strings. | Includes `models_by_provider` and `provider_models` for clients that route via `provider/model`. |
| `GET /v1/audio/speech/providers` | TTS provider projection. | Useful for clients that pick `/{provider}/v1/audio/speech` first and then choose a model. |
| `GET /v1/audio/transcriptions/models` | STT model id projection with provider/model route strings. | Includes `models_by_provider` and `provider_models`. |
| `GET /v1/audio/transcriptions/providers` | STT provider projection. | Mirrors speech provider discovery for `/v1/audio/transcriptions`. |
| `GET /v1/voice/clone/providers` | Voice cloning provider projection. | Uses AbstractVoice clone provider availability. |

These routes instantiate only the selected capability backend needed for deep
catalog discovery. Shallow plugin availability remains available through the
library `llm.capabilities.status()` call. Server-held provider keys (the OpenAI key saved in the
config, or `OPENAI_API_KEY`) remain behind server auth, also with
`ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1`, on these routes and on image/video generation
through OpenAI or an OpenAI-compatible upstream; per-request upstream key overrides must use
`X-AbstractCore-Provider-API-Key`. For tooling/Swagger UI convenience, these catalog routes also accept an `api_key` query parameter (redacted from server logs).

#### Images (generate/edit)

Endpoints:
- `POST /v1/images/generations`
- `POST /{provider}/v1/images/generations`
- `POST /v1/images/edits`
- `POST /{provider}/v1/images/edits`

Remote OpenAI-compatible image proxying is part of the light install
and is enabled by setting `OPENAI_BASE_URL`.
The synchronous image routes use the same internal `generate(..., output="image")`
dispatcher as the Python API, then serialize the result back to the
OpenAI-compatible `b64_json` response shape.

Install for remote image proxying:
```bash
pip install abstractcore
```

Install the local engines only when you want the server to load Diffusers,
MLX-Gen, or stable-diffusion.cpp models itself:
```bash
pip install "abstractcore[apple]"   # Apple silicon
pip install "abstractcore[gpu]"     # NVIDIA / AMD
```

Use provider/model-style image ids:
- Omit `model` only when this server has a configured AbstractVision/OpenAI-compatible
  image default, for example via `OPENAI_BASE_URL` plus an optional default model id.
- Provider-scoped routes such as `/openai-compatible/v1/images/generations`
  and `/diffusers/v1/images/generations` accept an unprefixed body `model`
  and internally route it as `provider/model`, matching
  `/{provider}/v1/chat/completions`.
- `diffusers/default` selects the configured local Diffusers default:
  `ABSTRACTCORE_VISION_MODEL_ID` / `ABSTRACTVISION_DIFFUSERS_MODEL_ID` /
  `ABSTRACTVISION_MODEL_ID`.
- `diffusers/<huggingface-repo>` selects an explicit local Diffusers model.
- `mlx-gen/default` selects the configured local MLX-Gen model; use
  AbstractVision's q4 AbstractFramework presets by default and q8 variants when
  quality is paramount.
- `mlx-gen/<exact-huggingface-repo>` selects an explicit cached MLX-Gen model
  such as `mlx-gen/AbstractFramework/flux.2-klein-4b-4bit` or
  `mlx-gen/AbstractFramework/qwen-image-edit-2511-4bit`. Official MLX-Gen
  runtime snapshots such as `mlx-gen/briaai/FIBO`,
  `mlx-gen/AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit`, and
  `mlx-gen/AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit` are selected the same way. Legacy
  `mflux` prefixes remain accepted as compatibility aliases, but the model id
  itself must be the exact published repo id.
- `sdcpp/default` selects the configured stable-diffusion.cpp model.
- `openai-compatible/<model>` routes to the configured OpenAI-compatible image
  endpoint.
- `openai/gpt-image-1` or provider-scoped `/openai/v1/images/generations`
  routes to OpenAI's Images API and uses `OPENAI_API_KEY` when an explicit
  AbstractVision upstream base URL is not configured.

Local Diffusers generation is cache-only by default; set
`ABSTRACTCORE_VISION_ALLOW_DOWNLOAD=1` or
`ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1` only when runtime downloads are
intentional.

`POST /v1/images/generations` JSON parameters:

| Field | Required | Notes |
|---|---:|---|
| `prompt` | yes | Text prompt to render. |
| `model` | no | Omit for the server's configured AbstractVision default. If present, use provider/model routing: `diffusers/default`, `diffusers/<huggingface-repo>`, `mlx-gen/default`, `mlx-gen/<exact-huggingface-repo>`, `sdcpp/default`, `openai-compatible/<model>`, or `openai/gpt-image-1`. Provider-scoped routes accept the same model without the prefix. |
| `provider` | no | Optional routing hint when you want the configured default model/backend for a specific provider, or when pairing a request with `base_url`. |
| `width`, `height` | no | Requested output dimensions in pixels. These are the natural fields for local engines and remain accepted for remote routes. |
| `size` | no | OpenAI-style size such as `1024x1024`. The server normalizes `size` with `width`/`height` so OpenAI-style and local-engine clients can use the same route. |
| `n` | no | Number of images; clamped to `1..10`. |
| `response_format` | no | Server response format. `b64_json` is the supported response shape. |
| `negative_prompt` | no | Local/backend-specific negative prompt. Strict OpenAI-compatible upstreams do not receive this top-level field; use `extra` only when your custom upstream supports it. |
| `seed` | no | Local deterministic seed. Strict OpenAI-compatible upstreams do not receive this top-level field; use `extra.seed` only when your custom upstream supports it. |
| `seeds` | no | Explicit seed list for batch generation. When supplied, `n` must match the number of seeds. |
| `steps` | no | Local denoising/inference step count. Strict OpenAI-compatible upstreams do not receive this top-level field; use `extra.steps` only when your custom upstream supports it. |
| `guidance_scale` | no | Local classifier-free guidance scale. Strict OpenAI-compatible upstreams do not receive this top-level field; use `extra.guidance_scale` only when your custom upstream supports it. |
| `lora_adapters` | no | Ordered LoRA adapter stack for local backends that support adapters. Each item can include `source`, `scale`, `weight_name`, `subfolder`, `adapter_name`, and `target_role`. |
| `quality`, `style`, `user`, `background`, `output_format`, `output_compression`, `moderation` | no | Named OpenAI-compatible passthrough fields for upstream image endpoints. |
| `base_url` | no | OpenAI-compatible endpoint override. Prefer this with `openai-compatible/...`; if set with `openai/...`, the request is sent to that URL instead of api.openai.com. Loopback is allowed by default; non-loopback requires allowlist. |
| `extra` | no | JSON object for backend-specific passthrough fields. Prefer this over arbitrary top-level keys so the schema stays explicit. |

`POST /v1/images/edits` multipart parameters:

| Field | Required | Notes |
|---|---:|---|
| `prompt` | yes | Edit/inpaint instruction. |
| `image` | yes | Source image file. |
| `mask` | no | Optional mask image for inpainting/edit-capable backends. |
| `reference_images` | no | Repeatable file field for optional style/layout/composition reference images. Forwarded to AbstractVision backends that support multi-image edits. |
| `model` | no | Same provider/model routing as generation; omit for the server default. Provider-scoped routes accept the same model without the prefix. |
| `provider` | no | Optional routing hint when you want the configured default backend for a specific provider, or when pairing a request with `base_url`. |
| `size` | no | OpenAI-style edit output size such as `1024x1024`; multipart edit compatibility keeps this field. |
| `response_format` | no | Server response shape; `b64_json` is supported. |
| `n`, `seeds` | no | Batch edit controls. `seeds` is a comma-separated list for multipart forms, and its length must match `n`. |
| `negative_prompt`, `seed`, `steps`, `guidance_scale` | no | Local/backend-specific fields. Strict OpenAI-compatible upstreams do not receive them as top-level fields; use `extra_json` only when your custom upstream supports them. |
| `lora_adapters_json` | no | JSON array describing an ordered LoRA adapter stack for local backends that support adapters. |
| `base_url` | no | OpenAI-compatible endpoint override. Loopback is allowed by default; non-loopback requires allowlist. |
| `extra_json` | no | JSON object string with backend/upstream-specific parameters. |

Async image jobs are available when a request can take long enough that polling
is preferable:
- `POST /v1/vision/jobs/images/generations` uses the same JSON body as
  `/v1/images/generations` and returns `{"job_id": "..."}`.
- `POST /v1/vision/jobs/images/edits` uses the same multipart fields as
  `/v1/images/edits` and returns `{"job_id": "..."}`.
- `POST /v1/vision/jobs/images/upscale` uses the same multipart fields as
  `/v1/images/upscale` and returns `{"job_id": "..."}`.
- `GET /v1/vision/jobs/{job_id}` returns `queued`, `running`, `succeeded`, or
  `failed`. Add `?consume=true` to remove a completed job from the in-memory job
  store after reading it.
When the backend reports rich progress events, image jobs include the latest
event in `progress.last_event`.

Use `GET /v1/vision/adapters` to inspect installed compatible adapters before a
local run:

```bash
curl -sS "$BASE/v1/vision/adapters?provider=mlx-gen&task=text_to_video&model=AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit" \
  -H "Authorization: Bearer $TOKEN"
```

#### Videos (text-to-video/image-to-video)

Endpoints:
- `POST /v1/videos/generations`
- `POST /{provider}/v1/videos/generations`
- `POST /v1/videos/edits`
- `POST /{provider}/v1/videos/edits`
- `POST /v1/vision/jobs/videos/generations`
- `POST /v1/vision/jobs/videos/edits`

The synchronous video routes use the same internal
`generate(..., output={"modality": "video"})` dispatcher as the Python API and
return `{"data":[{"b64_json":"..."}]}` with MP4 bytes encoded in base64.
Async video jobs are the preferred path for longer local runs; polling
`GET /v1/vision/jobs/{job_id}` includes `progress.last_event` when the selected
backend reports richer progress events. For MLX-Gen, `progress` is denoise-step
progress; video frame context is exposed separately as `frame`, `total_frames`,
and `frame_progress`.

Use exact provider/model ids. For MLX-Gen, select the published model repo id,
for example:

- `mlx-gen/AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` for text-to-video.
- `mlx-gen/AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit` for image-to-video.
- `mlx-gen/AbstractFramework/qwen-image-2512-4bit` for text-to-image.

Q4/Q8 choices are part of the model id that AbstractVision/MLX-Gen loads. The
`quantize` field quantizes a source snapshot at load time; the prepared
packages refuse it (see [Vision memory modes and sound](#vision-memory-modes-and-sound)).

`POST /v1/videos/generations` JSON parameters:

| Field | Required | Notes |
|---|---:|---|
| `prompt` | yes | Text prompt to render as video. |
| `model` | no | Provider/model id such as `mlx-gen/AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` or `openai-compatible/<model>`. Provider-scoped routes accept the same model without the prefix. |
| `provider` | no | Optional routing hint, e.g. `mlx-gen` or `openai-compatible`. |
| `width`, `height`, `size` | no | Requested output dimensions. `size` accepts `WIDTHxHEIGHT`. |
| `fps`, `num_frames` / `frames` | no | Video frame rate and frame count. |
| `response_format` | no | `b64_json` is the supported response shape. |
| `negative_prompt`, `seed`, `steps`, `guidance_scale`, `guidance_2`, `flow_shift` | no | Backend-specific generation controls. `guidance_2` is the typed second-stage/low-noise guidance control for dual-transformer video models such as Wan A14B. `flow_shift` is a typed video control used by models such as Wan TI2V 5B. |
| `n`, `seeds` | no | Batch generation controls. When `seeds` is provided, its length must match `n`. |
| `lora_adapters` | no | Ordered LoRA adapter stack for local video backends that support adapters. |
| `memory_mode`, `quantize` | no | Memory mode (`default`, `low`, `lowest`) and load-time quantization; see [Vision memory modes and sound](#vision-memory-modes-and-sound). |
| `soundscape`, `music`, `generate_audio`, `audio_shift` | no | The soundtrack of a model that generates one (MiniMax-H3); a model without one refuses them with `422`. |
| `extra.max_sequence_length` | no | Useful for MLX-Gen Wan-style video runs. |

`POST /v1/videos/edits` multipart parameters mirror generation and add
required `image=@first-frame.png`. Send `guidance_2` as a normal form field
when the selected image-to-video model declares that parameter, and `flow_shift`
when the selected route supports it. This route is
the image-to-video path; the
alias `/v1/videos/from-image` is accepted for clients that prefer a literal
name.

Examples:

```bash
# Remote OpenAI-compatible image endpoint.
BASE=http://127.0.0.1:8000
TOKEN=replace-with-server-token

curl -sS -X POST "$BASE/v1/images/generations" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model":"openai-compatible/gpt-image-1","prompt":"A clean product photo of a red ceramic mug on a white table.","n":1,"width":1024,"height":1024,"response_format":"b64_json","quality":"low"}' \
  > /tmp/acore-image.json

python - <<'PY'
import base64
import json
from pathlib import Path

data = json.loads(Path("/tmp/acore-image.json").read_text())
Path("/tmp/acore-image.png").write_bytes(base64.b64decode(data["data"][0]["b64_json"]))
PY

# Image edit using the generated image.
curl -sS -X POST "$BASE/v1/images/edits" \
  -H "Authorization: Bearer $TOKEN" \
  -F "model=openai-compatible/gpt-image-1" \
  -F "prompt=Make the mug blue while keeping the white table." \
  -F "image=@/tmp/acore-image.png;type=image/png" \
  -F "reference_images=@./style-reference.png;type=image/png" \
  -F "size=1024x1024" \
  -F "response_format=b64_json" \
  -F 'extra_json={"quality":"low"}' \
  > /tmp/acore-edit.json

python - <<'PY'
import base64
import json
from pathlib import Path

data = json.loads(Path("/tmp/acore-edit.json").read_text())
Path("/tmp/acore-edit.png").write_bytes(base64.b64decode(data["data"][0]["b64_json"]))
PY

# Configured server image default
curl -sS -X POST "$BASE/v1/images/generations" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a red fox in snow","width":512,"height":512,"response_format":"b64_json"}'

# Text-to-video, asynchronous job with progress polling.
curl -sS -X POST "$BASE/v1/vision/jobs/videos/generations" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"provider":"mlx-gen","model":"AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit","prompt":"A slow camera move through a luminous data center.","width":432,"height":240,"fps":24,"num_frames":41,"steps":20,"guidance_scale":4.0,"guidance_2":3.0,"extra":{"max_sequence_length":256}}'

# Image upscale, asynchronous job with progress polling. Use the canonical
# SeedVR2 q8 package by default, or the 7B/q4 variants explicitly.
JOB_ID=$(curl -sS -X POST "$BASE/v1/vision/jobs/images/upscale" \
  -H "Authorization: Bearer $TOKEN" \
  -F "provider=mlx-gen" \
  -F "model=AbstractFramework/seedvr2-3b-8bit" \
  -F "image=@./input.png;type=image/png" \
  -F "resolution=2x" \
  -F "softness=0.25" \
  -F "seed=2405" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["job_id"])')

# Poll until `status` is terminal. MLX-Gen progress is denoise-step progress;
# the latest callback is available at `progress.last_event`.
curl -sS "$BASE/v1/vision/jobs/$JOB_ID" \
  -H "Authorization: Bearer $TOKEN"

# Image-to-video, synchronous multipart route.
curl -sS -X POST "$BASE/v1/videos/edits" \
  -H "Authorization: Bearer $TOKEN" \
  -F "provider=mlx-gen" \
  -F "model=AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit" \
  -F "prompt=Slow camera push-in." \
  -F "image=@./first-frame.png;type=image/png" \
  -F "width=432" \
  -F "height=240" \
  -F "fps=24" \
  -F "num_frames=41" \
  -F "steps=20" \
  -F "guidance_scale=3.5" \
  -F "guidance_2=3.5" \
  -F 'extra_json={"max_sequence_length":256}'
```

#### Vision memory modes and sound

Every image, edit, upscale and video route, and each job form, takes two more
optional fields, at the top level of a JSON body or as form fields:

- `memory_mode`: `default`, `low` or `lowest`. `low` lowers the memory peak and
  runs slower; `lowest` also streams the model's weights from disk, on the models
  that support it (MiniMax-H3). Unset: the server process default
  `ABSTRACTVISION_MEMORY_MODE`, else `default`.
- `quantize`: load-time quantization in bits (for example `8`), or `none`.
  Prepared packages are already quantized and refuse it. On the upscale routes
  the form value reaches SeedVR2 as sent (an integer as bits): `none`, `0`,
  `false`, `off` and `no` load it unquantized.

Video routes also take the soundtrack fields of a model that generates one
(MiniMax-H3): `soundscape` and `music` (text), `generate_audio` (boolean;
`false` writes a silent clip) and `audio_shift` (a finite number). A form sends
booleans as `true` / `false`.

A value of the wrong type is refused before anything runs: `422` with
`"code": "validation_error"` and the `field` on a JSON body, `400` on a form.
A value the backend rejects as invalid (an unknown memory mode name, a top-level
value and `extra` that disagree) is `400` with `"code": "invalid_request"`; a
job that fails this way carries `"error_code": "invalid_request"`.

The backend decides what it honours, and refuses the rest with `422` before
any model loads; nothing is dropped:

```json
{"error": {"code": "capability_not_supported", "type": "capability_not_supported",
           "message": "MFluxVisionBackend cannot honour memory_mode='lowest' for text_to_image with its configured model and device (supported: default, low). ...",
           "field": "memory_mode", "supported": ["default", "low"]}}
```

`field` names the request field at fault and `supported` the values the backend
accepts there, when the backend states them (`null` otherwise). A job refused
this way ends `failed` with `error_code`, `error_field` and `error_supported`
next to `error`. A request the backend refuses leaves no model loaded or cached.

`extra` (`extra_json` on forms) is passed to the backend as it is. A key named
like one of these options is that option for a backend that lists it (the same
value at the top level and in `extra` is accepted; two different values are
refused with `400`); for any other backend it stays an opaque `extra` key.

On the OpenAI-compatible remote lane (`openai-compatible/...`, `base_url`), the
server forwards the request as before: the typed fields are refused with `422`
(`supported: []`), and backend-specific values go in `extra`, which the remote
receives unchanged.

Video responses carry the soundtrack in an `audio` object, on each `data[]`
item and, for the first video, at the top level, next to `memory_mode_used`:

```json
{"created": 1764000000,
 "data": [{"b64_json": "<mp4>", "audio": {"present": true, "sample_rate": 32000, "channels": 2,
                                           "codec": "aac", "muxed": true, "duration_seconds": 5.17}}],
 "audio": {"present": true, "sample_rate": 32000, "channels": 2, "codec": "aac", "muxed": true, "duration_seconds": 5.17},
 "memory_mode_used": "low"}
```

The object is AbstractVision's soundtrack summary (`GeneratedAsset.audio_summary()`).
The returned MP4 holds the soundtrack when it was muxed. When the engine could
not mux it, `muxed` is `false`, `codec` is the WAV's (`pcm_s16le`) and the track
is in `audio.wav` (`{"b64_json": "...", "mime_type": "audio/wav"}`). A video
without a soundtrack has `{"present": false}`. `memory_mode_used` is the memory
mode the backend recorded for the run (`metadata["memory_mode"]`), on image and
video responses; it is absent when the backend recorded none. A succeeded job's
`result` (`GET /v1/vision/jobs/{job_id}`) is the same body as the synchronous
response.

`POST /v1/vision/jobs/{job_id}/cancel` cancels a queued or running job (`404`
for an unknown id): the job's cancel event is the backend request's
`cancel_event`, so MLX-Gen stops at its next step and a batch does not start its
next item; the job then reports `state: "cancelled"`. A finished job is returned
unchanged.

One generation at a time: in-process generation (every backend except the
remote lane) runs one request at a time across the synchronous routes and the
jobs, because local models share the machine's memory. A synchronous request
waits for its turn, and its run is cancelled when its client disconnects. A job
is refused with `409` (`"code": "conflict"`) while a generation runs or another
job is queued or running.

Every vision error body has `error.code` (`invalid_request`, `not_found`,
`conflict`, `capability_not_supported`, `validation_error`, `server_error`, ...),
and `error.field` when one field is at fault. A local engine that is missing,
or installed outside the versions the installed AbstractVision requires (MLX-Gen:
`mlx-gen>=0.40.4,<0.41` with AbstractVision 0.3.39, the oldest version AbstractCore
installs with, and, on macOS, `mlx>=0.32.4`), is `501` (`not_implemented`) with AbstractVision's
message naming the versions to install. An unexpected engine error is `500`
with its type only; the server log has its message.

Discovery (`GET /v1/vision/models`):

- An entry's `id` is its display identifier; its `routed_model` is what a
  request sends as `model` to run it, on the backend the entry describes.
- Each entry lists `memory_modes` (the model's own list where AbstractVision
  publishes one, else its provider's), `supports_audio` and `audio_fields`;
  `memory_modes_by_provider` lists what each provider honours on this host.
- `defaults` holds, per task (`text_to_image`, `image_to_image`,
  `image_upscale`, `text_to_video`, `image_to_video`), the model a request that
  names none runs in process: `{"id": "default", "model": "default",
  "routed_model": "<provider>/default", "server_default": true, "memory_modes",
  "supports_audio", "audio_fields"}`, the backend's own answers for its
  configured model, read without loading it. A request runs it by naming no
  model or its `routed_model`. A client that names no model reads
  `defaults[<task>]`; `active` is the 2.39.0 object, unchanged.
- `detail=true` adds `memory_peaks` to each entry: AbstractVision's measured
  peak memory of the package (`llm.vision.memory_peaks(model)`), as it returns
  them, one row per task and memory mode: `{task, memory_mode, width, height,
  frames, steps, peak_bytes, machine_total_ram_bytes}`. A model without a
  measurement has `[]`.

No vision or residency response carries a filesystem path: a model the server
loads from a local folder is listed by the folder's name (its `routed_model`,
`diffusers/<folder name>`, selects that folder again), a configured local
default as `default`; cache and snapshot directories are not published.

A configured `output.image` / `output.video` route's `options` are of two kinds.
Backend settings build the backend (`base_model`, `model_dir`, `allow_download`
on MLX-Gen; `device`, `torch_dtype`, ... on Diffusers; the upstream paths on
the remote lane; the binary and model files on stable-diffusion.cpp). Every
other option is a request default (`steps`, upscale `resolution`, `memory_mode`,
`quantize`, the soundtrack fields, ...): it applies to the synchronous routes
and the jobs for a request that names the route's model or none, a value the
request sets wins, and the backend checks it like a request value.

Residency:

- `POST /acore/models/load` with a vision `task` preloads the model with the
  route's request defaults `memory_mode` and `quantize`
  (AbstractVision's `preload(memory_mode=, quantize=)`, which checks them as a
  request's are) and pins it. A request that then names nothing (or the route's
  model) runs on that instance; a route `lowest` default is preloaded streamed.
  In `low` or `lowest` the preload runs no warm-up and the preloaded instance
  serves one request, whose run ends with the model dropped.
  A default the model cannot honour is refused by the load with the structured
  `422` and loads nothing (a pinned model already loaded stays loaded and
  listed); every request that applies that default is
  refused the same way until the route is fixed (the default is never dropped).
- The loaded state the server reports (`GET /acore/models/loaded`) is the
  backend's own `has_loaded_model()`. A run in `low` or `lowest` ends with the
  model dropped; `default` keeps it, a failed or cancelled run included, and
  the model is then listed and can be unloaded. A model a request loaded and
  then dropped is no longer listed. A pinned model a `low` or `lowest` request dropped keeps
  its pin and its backend: it is listed with `loaded: false`,
  `state: "not_loaded"`, and the next request loads it again.
- Request-loaded backends are evicted least recently used first past
  `ABSTRACTCORE_VISION_BACKEND_CACHE_MAX` (default 4); a pinned model is never
  evicted. `POST /acore/models/unload` and an eviction run the backend's own
  unload.

MiniMax-H3 example (its peaks per memory mode:
`GET /v1/vision/models?task=text_to_video&detail=true`):

```bash
curl -sS -X POST "$BASE/v1/vision/jobs/videos/generations" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"provider":"mlx-gen","model":"AbstractFramework/minimax-h3-8bit","prompt":"A red fox trots through fresh snow at dawn.","soundscape":"Soft crunch of paws in dry snow.","music":"Sparse solo piano.","memory_mode":"low","seed":42}'
```

The MiniMax-H3 packages are gated on Hugging Face (MiniMax H3 Community
License): accept the licence on the model page and download them explicitly
(`abstractvision download AbstractFramework/minimax-h3-8bit --base-model minimax-h3-turbo-544p`);
the server never fetches them during generation.

Local vision model helper endpoint:

| Endpoint | Purpose | Notes |
|---|---|---|
| `GET /v1/vision/models` | List available AbstractVision provider models. | Includes remote providers when their API key/base URL is configured and local models when they are present in known caches. Each entry lists `memory_modes`, `supports_audio` and `audio_fields`; `detail=true` adds AbstractVision's `memory_peaks`. |

#### Audio (STT/TTS)

Endpoints:
- `POST /v1/audio/transcriptions` (multipart; `file=...`)
- `POST /{provider}/v1/audio/transcriptions` (multipart; provider-scoped STT)
- `POST /v1/audio/speech` (json; `input=...`, optional `voice`, optional `format`)
- `POST /{provider}/v1/audio/speech` (json; provider-scoped TTS)
- `POST /v1/voice/clone` (multipart; extension route for AbstractVoice-compatible voice cloning)
- `POST /{provider}/v1/voice/clone` (multipart; provider-scoped voice cloning)
- `GET /v1/voice/clones`, `GET|PATCH|DELETE /v1/voice/clones/{voice_id}` (cloned-voice listing and management)
- `POST /v1/voice/design` (json; a reusable voice from a written description)
- `GET /v1/audio/languages` (languages per TTS, STT and cloning engine)
- `POST /v1/audio/translations` (multipart; reserved for compatibility, returns `501`)
- `POST /v1/audio/music` (json; extension endpoint, requires a music capability plugin)
- `POST /{provider}/v1/audio/music` (json; provider/backend-scoped music route)

Local plugin fallback is enabled when `model` is omitted. OpenAI SDK-style
clients that require a non-empty model string can use `abstractvoice/default`.

Remote provider routing is enabled when `model` is supplied in `provider/model` format:
- `openai/gpt-4o-mini-transcribe`, `openai/whisper-1`
- `openai/gpt-4o-mini-tts`, `openai/tts-1`
- `openrouter/...` for OpenRouter STT/TTS models
- `portkey/...` for Portkey-routed OpenAI-compatible audio models
- `openai-compatible/...` for endpoints that implement OpenAI-compatible audio routes

Provider-scoped audio routes mirror chat routing. For example,
`POST /openai/v1/audio/transcriptions` with `model=gpt-4o-mini-transcribe`
is equivalent to `POST /v1/audio/transcriptions` with
`model=openai/gpt-4o-mini-transcribe`; the same applies to
`/openai-compatible/v1/audio/speech` and other supported provider prefixes.

For `openai-compatible/...`, request-level `base_url` can point to a local
AbstractVoice/OpenAI-compatible audio server. Loopback URLs are allowed by
default; non-loopback URLs require `ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST`.

If `model` is omitted, the endpoint delegates to local capability plugins
(typically `abstractvoice`) and returns `501` when no suitable plugin is installed.
Those local/plugin paths use the same internal `generate(..., output=...)`
dispatcher as the Python API; provider/model remote routes keep their
OpenAI-compatible HTTP wire behavior.

Server-held OpenAI credentials follow one rule on both paths. When the engine
that would run (the request's `provider` or route prefix, else the configured
voice route, else AbstractVoice's default, `openai`) is remote in
AbstractVoice's own words (OpenAI or an OpenAI-compatible server, under any
spelling it accepts: `remote`, `compatible`, `proxy`, ...), or is an engine
AbstractVoice does not know, a request that is not server-authenticated gets
`401` whenever the server holds an OpenAI key (saved with
`abstractcore --set-api-key openai`, or `OPENAI_API_KEY`), exactly like
`model=openai/...`, also with `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1`;
an explicit `X-AbstractCore-Provider-API-Key` is then the only key used. The
discovery routes (`/v1/audio/voices`, `.../providers`, `.../models`) apply the
same rule. An authenticated
request gets the saved key, read on every request: a rotated key is used on
the next call and a removed one is no longer sent. Local engines (Supertonic,
Piper, faster-whisper, ...) never receive a key.

Remote audio and plugin-backed routing both work with the light install, which
includes the AbstractVoice plugin:
```bash
pip install abstractcore
```

Notes:
- The light install carries AbstractVoice without OmniVoice, torch, or
  torchaudio (Python 3.9+; 3.10+ recommended). Local voice engines come with
  `abstractcore[apple]` or `abstractcore[gpu]`; AEC requires Python 3.11+.
- `/v1/audio/transcriptions` parses forms with `python-multipart` (part of the light install).
- Uploaded audio is limited by `ABSTRACTCORE_SERVER_AUDIO_MAX_BYTES` (default: 25 MB).

`POST /v1/audio/transcriptions` multipart parameters:

| Field | Required | Notes |
|---|---:|---|
| `file` | yes | Audio file to transcribe, commonly `mp3`, `mp4`, `mpeg`, `mpga`, `m4a`, `wav`, or `webm`. |
| `model` | no | Provider/model id for remote STT (`openai/gpt-4o-mini-transcribe`, `openai/whisper-1`, `openrouter/...`, `portkey/...`, `openai-compatible/...`). Omit for local `abstractvoice` plugin fallback; `abstractvoice/default` is accepted for clients that require a model string. |
| `provider` | no | Optional routing hint when omitting `model`, using a provider-scoped route, or pairing the request with `base_url`. |
| `language` | no | Input language code such as `en` or `fr`. |
| `prompt` | no | Provider transcription prompt/context. |
| `response_format` | no | Provider response format such as `json`, `text`, `srt`, or `vtt`. |
| `temperature` | no | Provider sampling temperature where supported. |
| `format` | no | Audio format override for providers that need it, notably OpenRouter base64 audio input. |
| `base_url` | no | Endpoint override for local/gateway routing. Prefer this with `openai-compatible/...`; if set with `openai/...`, the request is sent to that URL instead of api.openai.com. Loopback is allowed by default; non-loopback requires allowlist. |

`POST /v1/audio/speech` JSON parameters:

| Field | Required | Notes |
|---|---:|---|
| `input` or `text` | yes | Text to synthesize. `text` is the AbstractCore-compatible alias. |
| `model` | no | Provider/model id for remote TTS (`openai/gpt-4o-mini-tts`, `openai/tts-1`, `openrouter/...`, `portkey/...`, `openai-compatible/...`). Omit for local plugin fallback; `abstractvoice/default` is accepted. |
| `voice` | no | Provider/backend voice name; remote OpenAI-compatible routing defaults to `alloy`. OpenAI TTS voices include `alloy`, `ash`, `ballad`, `coral`, `echo`, `fable`, `nova`, `onyx`, `sage`, `shimmer`, `verse`, `marin`, and `cedar`; the Swagger example uses `coral`. |
| `response_format` or `format` | no | Audio output format. Remote providers commonly support `mp3`, `wav`, `opus`, `aac`, `flac`, or `pcm`; local plugin fallback defaults to `wav`. |
| `speed` | no | Speech speed multiplier when supported. |
| `instructions` | no | Provider-specific style/instruction text for expressive TTS. |
| `provider` | no | Optional routing hint when omitting `model`, using a provider-scoped route, or pairing the request with `base_url`. |
| `profile` | no | AbstractVoice profile hint for compatible local/plugin backends. |
| `quality_preset` | no | AbstractVoice/local-backend quality preset when supported. |
| `quality` | no | OpenAI-compatible quality selector or backend-specific quality hint. |
| `one_shot` | no | AbstractVoice extension: synthesize the whole text as one generation, so the take keeps one voice from start to end. Qwen3-TTS voices (presets, designed, cloned and built-in) up to 1000 characters; a longer text, another engine, a remote `model` or the stream route answers `422`. |
| `base_url` | no | Endpoint override for local/gateway routing. Prefer this with `openai-compatible/...`; if set with `openai/...`, the request is sent to that URL instead of api.openai.com. Loopback is allowed by default, non-loopback requires allowlist. |

A `one_shot` request the backend refuses (over its limit, or an engine without one-shot
synthesis) answers `422` with the backend's reason.

`POST /v1/audio/speech/stream` accepts the same local/plugin routing fields but
returns `application/x-ndjson` stream events. Audio events carry base64 WAV
segment chunks (`audio_b64`, `content_type=audio/wav`), followed by a terminal
`done`, `cancelled`, or `error` event. The stream route currently supports
`response_format`/`format="wav"` only and returns `501` for remote provider
models that do not expose a native streaming TTS method.

Swagger UI can execute `/v1/audio/speech`. AbstractCore serves a small custom
Swagger wrapper that converts authenticated binary audio `POST` responses into
browser `blob:` URLs before Swagger renders the player. The example uses
`response_format="wav"` because WAV has explicit duration metadata and is the
most reliable inline preview format. If a browser still cannot play the inline
preview, use the response download or a curl `--output` command; the endpoint
returns normal `audio/*` bytes and includes a filename in `Content-Disposition`.

`POST /v1/voice/clone` and `POST /{provider}/v1/voice/clone` multipart parameters:

| Field | Required | Notes |
|---|---:|---|
| `file` | yes | Reference voice audio file. |
| `model` | no | Provider/model id for remote clone routing. Use `openai-compatible/default` for an AbstractVoice-compatible server, or `openai/default` where OpenAI custom voice creation is available. Omit for local AbstractVoice clone fallback. |
| `provider` | no | Optional routing hint when omitting `model`, using a provider-scoped route, or pairing the request with `base_url`. |
| `tts_model` | no | Optional TTS model to associate with the clone for compatible local/plugin backends. |
| `cloning_engine` | no | Optional clone backend/engine selector for compatible local/plugin backends. |
| `name` | no | Friendly cloned voice name. |
| `reference_text` | no | Transcript of the reference audio when available. |
| `language` | no | Language of the recording (ISO 639-1, for example `fr`). When omitted, the cloner identifies it from the transcript. Local cloning records it with `abstractvoice` 0.19.0 or later; remote AbstractVoice-compatible servers receive it as a form field; OpenAI custom voices do not take it. |
| `validate` | no | Ask compatible clone servers to validate/smoke-test the clone before returning. |
| `base_url` | no | OpenAI-compatible endpoint override for `openai-compatible/...`; loopback is allowed by default, non-loopback requires allowlist. |
| `clone_path` | no | Provider-specific clone path. Defaults to `/voice/clone` for OpenAI-compatible servers and `/audio/voices` for OpenAI. |
| `file_field` | no | Provider-specific multipart file field. Defaults to `file`; OpenAI uses `audio_sample`. |
| `consent` | no | Provider-specific consent id when custom voice creation requires it. |

The returned `voice_id` / `id` can be used as the `voice` value in
`/v1/audio/speech` when the selected backend supports custom voices. For a local
clone, `voice` carries the stored record (`name`, `engine`, `reference_text`, `meta`).

#### Voices: finding, managing and designing them

Every voice record returned by `GET /v1/audio/voices` and `GET /v1/voice/clones`
has the same navigation fields:

| Field | Meaning |
|---|---|
| `voice_id` | The value to send as `voice` to `/v1/audio/speech`. |
| `name` | Display name. |
| `kind` | `profile` (an engine voice) or `clone` (a stored voice: your own, designed or built-in). |
| `provider` | The engine that speaks it. |
| `model` | The checkpoint it belongs to; a Qwen3-TTS preset speaker is listed once per installed checkpoint (filter with `model`). |
| `languages` | Languages the voice can speak; empty when the provider does not restrict them (remote providers). |
| `language` | The voice's native language when known (Piper voices, Qwen3-TTS presets, built-in and designed voices), else `null`. |

Use `language=fr` on either listing to keep the voices that can speak French, native
French voices first. `GET /v1/audio/languages?kind=tts` lists the languages of each
engine. Cloned voices are managed under `/v1/voice/clones/{voice_id}`: `GET` reads the
stored record, `PATCH` renames it (`name`) or replaces its transcript
(`reference_text`; both fields are checked before either is applied), `DELETE` removes
it. Built-in voices are read-only (`422`); an unknown id answers `404`. `PATCH`,
`DELETE` and `POST /v1/voice/design` change this server's voices, so they need server
authentication (`Authorization: Bearer <ABSTRACTCORE_AUTH_TOKEN>`) or
`ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1`; a provider key does not authorize them
(`401`). The listings follow the discovery rule of the other audio catalogs.

`POST /v1/voice/design` creates a reusable voice from a written description, with no
recording: AbstractVoice renders a reference with Qwen3-TTS 1.7B VoiceDesign, keeps the
part after the warm-up the model needs to settle, and clones it with Qwen3-TTS 1.7B
Base. The response is the stored record; its `voice_id` works like any cloned voice.
Body fields: `description` (required; state the voice's sex explicitly, in the
reference language when it is not English), `name`, `language` (`en`, `fr`, `es`,
`de`, `it`, `pt`, `ru`, `zh`, `ja` or `ko`), `text` (replaces the built-in reference
text). It needs `abstractvoice[qwen3-tts]` and `abstractvoice[stt]`, both included in
`abstractcore[apple]` and `abstractcore[gpu]`.

Design runs one at a time per server process and takes tens of seconds. A voice
backend without these methods answers `501` naming the missing method, including a
`language` filter the backend cannot apply.

`POST /v1/audio/music` and `POST /{provider}/v1/audio/music` JSON parameters:

| Field | Required | Notes |
|---|---:|---|
| `prompt` or `input` or `text` | yes | Music generation prompt. |
| `provider` | no | Music backend selector: any name AbstractMusic registers, by full id or short name, for example `acestep15`, `moss-soundeffect`, `heartmula`, `minimax-music3`, `acestep`, `stable-audio-3`, `stable-audio`, `diffusers`, `elevenlabs-music` or `acemusic`. The provider-scoped path can also select a backend, e.g. `/acestep15/v1/audio/music`. A name no registered backend has is `400`. |
| `model` | no | Music model id: a Hugging Face repo id one registered backend declares (`ACE-Step/Ace-Step1.5`, `OpenMOSS-Team/MOSS-SoundEffect-v2.0`); named alone it selects that backend. `acemusic/ace-step-api` for a self-hosted ACE-Step API server. |
| `lyrics` | no | Optional lyrics for vocal music backends. |
| `task` | no | `text_to_music` (aliases `music`, `song`, `t2m`, `music_generation`), `lyrics_to_music` (the plugin's lyrics operation, kept distinct) or `text_to_audio` (aliases `sound`, `sfx`, `sound_generation`) for a sound effect; anything else is `400`. Not given: the selected model's own task runs (`text_to_music` for a music model, `text_to_audio` for a sound-effect model such as MOSS-SoundEffect), so `{"model": "OpenMOSS-Team/MOSS-SoundEffect-v2.0", "prompt": "a door slams"}` is a sound effect. A sound effect is answered from the `sound` output; the report's `task` and `task_source` say what ran and why. |
| `seconds` / `duration_s` | no | Clip length in seconds (one value; both must agree, and it must be positive, else `400`). Without it the model's own default length applies (5 s for Stable Audio 3 Small SFX, 10 s for MOSS-SoundEffect, 30 s for the Stable Audio 3 music checkpoint); the model's maximum still applies. |
| `seed` | no | Deterministic seed when supported. |
| `num_inference_steps` | no | Diffusion/sampling step count when supported. |
| `guidance_scale` | no | Guidance scale when supported. |
| `instrumental` | no | Request instrumental output when supported. |
| `positive_styles` / `negative_styles` | no | Style words (lists of strings) for models with a style input; `negative_styles` is refused by name where the model has no channel for it. |
| `bpm` / `keyscale` / `timesignature` | no | Tempo (whole number), key (`F major`, `Am`) and metre (`4/4`) for the song models that take them (ACE-Step 1.5, HeartMuLa, MiniMax-Music3). |
| `vocal_language` | no | Language code (ISO 639-1 such as `en`, `fr`; `yue` for Cantonese) or an English language name for sung lyrics. |
| `composition_plan` | no | A plan object (`sections` with `name`, `duration_ms`, `lines`; `positive_global_styles`, `negative_global_styles`): rendered into section-tagged lyrics, styles and the length for the local song models, sent as written to ElevenLabs. |
| `negative_prompt` | no | For the models that have one (MOSS-SoundEffect, the ACE-Step XL checkpoints). |
| `enhance_prompt` / `structure_prompt` / `auto_lyrics` | no | Prompt/lyrics planning controls for compatible music backends. |
| `text_planner_mode` | no | Host/plugin text-planning mode such as `auto`, `on`, or `off`. |
| `response_format` or `format` | no | Server contract supports `wav`, `mp3`, and `flac`; backend support can be narrower. Both given and different: `400`. |
| `Accept` header | no | `audio/*` or `*/*` (curl's default): the audio bytes, with `X-AbstractCore-Music-Backend`, `-Model` and `-Metadata` headers (the metadata at most 4 KiB: over it the keys that fit, marked `truncated: true` with `omitted`). `application/json` (and no `audio/*`): a JSON answer with `audio_base64`, `content_type`, `format`, `backend_id`, `model` and the whole `metadata`. |
| extra top-level fields | no | Forwarded as request fields to the installed music capability plugin, which resolves or refuses them. The host's `music_*` configuration keys (`music_model_id`, `music_duration_s`) are refused by name (`400`); `device`, `torch_dtype`, `pipeline_class` and `revision` configure how the backend is loaded and are not forwarded. |

The base install includes AbstractMusic's remote backends: `elevenlabs-music`
(`ELEVENLABS_API_KEY`) and `acemusic`, which needs `music_acemusic_base_url` pointing at a
self-hosted ACE-Step API server (the hosted ACE Music service is retired; `ACEMUSIC_API_KEY`
is that server's key). The local engines (`acestep15`, `moss-soundeffect`, `heartmula`, `minimax-music3`,
`acestep`, `stable-audio-3`, `stable-audio`, `diffusers`) come with `abstractcore[apple]` or
`abstractcore[gpu]`; `GET /v1/audio/music/provider-details` says which can run on this machine
and `abstractcore models download <backend> <model>` fetches declared weights.

While the server holds a music provider key (`ACEMUSIC_API_KEY` or `ELEVENLABS_API_KEY`, in its
environment or as the `music_acemusic_api_key` / `music_elevenlabs_api_key` route option), a
music request that is not server-authenticated gets `401`, whatever backend it names and also
with `ABSTRACTCORE_SERVER_ALLOW_UNAUTHENTICATED=1`; an explicit
`X-AbstractCore-Provider-API-Key` is then used in place of the server's keys, and only by the
backend the request selected. Local music on a server that holds none of these keys works
unauthenticated. An unknown backend selector is refused with `400` (the ElevenLabs selector is
`elevenlabs-music`), and a selected backend that is not installed, or whose runtime (torch, the
model's package) this install lacks, is refused with `501`; neither ever runs another backend. The music and capability discovery routes (`/v1/audio/music/providers`,
`/v1/audio/music/models`, `/v1/audio/music/provider-details`, `/v1/capabilities...`) follow the
same key rule.

Examples:

```bash
BASE=http://127.0.0.1:8000
TOKEN=replace-with-server-token

# Local/plugin TTS through AbstractCore's unified output dispatcher.
curl -sS -X POST "$BASE/v1/audio/speech" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -H "Accept: audio/wav" \
  -d '{"input":"Hello from the updated AbstractCore server.","voice":"coral","response_format":"wav"}' \
  --output /tmp/acore-speech.wav

# Local/plugin STT through AbstractCore's unified output dispatcher.
curl -sS -X POST "$BASE/v1/audio/transcriptions" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@/tmp/acore-speech.wav;type=audio/wav" \
  -F "language=en"

# Remote speech-to-text (STT)
curl -sS -X POST "$BASE/v1/audio/transcriptions" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@speech.wav" \
  -F "model=openai/gpt-4o-mini-transcribe" \
  -F "language=en"

# Remote text-to-speech (TTS)
curl -sS -X POST "$BASE/v1/audio/speech" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model":"openai/gpt-4o-mini-tts","input":"Hello!","voice":"coral","response_format":"wav"}' \
  --output hello.wav

# Local abstractvoice TTS through the OpenAI-compatible endpoint
curl -sS -X POST "$BASE/v1/audio/speech" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model":"abstractvoice/default","input":"Hello!","voice":"alloy","format":"wav"}' \
  --output hello.wav

# Remote ACE Music through AbstractMusic.
# Start the server with ACEMUSIC_API_KEY set in its environment.
curl -sS -X POST "$BASE/v1/audio/music" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"A short calm piano loop.","provider":"acemusic","duration_s":8,"format":"mp3"}' \
  --output music.mp3

# French voices, native speakers first; then speak with one of them
curl -sS "$BASE/v1/audio/voices?language=fr" -H "Authorization: Bearer $TOKEN"
curl -sS -X POST "$BASE/v1/audio/speech" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"input":"Bonjour et bienvenue.","voice":"fr-female-camille","one_shot":true}' \
  --output bonjour.wav

# Design a voice from a description, rename it, delete it
curl -sS -X POST "$BASE/v1/voice/design" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"description":"A calm, warm female voice in her thirties.","name":"Mira","language":"en"}'
curl -sS -X PATCH "$BASE/v1/voice/clones/$VOICE_ID" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" -d '{"name":"Mira (narrator)"}'
curl -sS -X DELETE "$BASE/v1/voice/clones/$VOICE_ID" -H "Authorization: Bearer $TOKEN"

# Remote/local OpenAI-compatible voice clone endpoint
curl -sS -X POST "$BASE/v1/voice/clone" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@reference.wav" \
  -F "model=openai-compatible/default" \
  -F "base_url=http://127.0.0.1:5000/v1" \
  -F "name=my_voice" \
  -F "reference_text=Hello from my reference recording." \
  -F "validate=true"
```

If you want to “ask a model about an audio file”, prefer one of:
- Run STT first (`/v1/audio/transcriptions`) then send the transcript to `POST /v1/chat/completions`, or
- Configure the server’s default audio strategy (`config.audio.strategy`) to enable STT fallback for audio attachments, then attach audio in chat requests.

### Multimodal Requests (Images, Documents, Files)

AbstractCore server supports comprehensive file attachments using OpenAI-compatible multimodal message format, plus AbstractCore's convenient `@filename` syntax.

Security note (HTTP server): local file paths are disabled by default (including `@/path/to/file` and `{"url": "/path/to/file"}`).
Use `http(s)` URLs or `data:` base64, or enable local paths via `ABSTRACTCORE_SERVER_MEDIA_ROOT` (safe) / `ABSTRACTCORE_SERVER_ALLOW_LOCAL_FILES=1` (unsafe).

Image analysis example using a local generated image:

```bash
BASE=http://127.0.0.1:8000
TOKEN=replace-with-server-token

python - <<'PY'
import base64
from pathlib import Path

Path("/tmp/acore-image.b64").write_text(base64.b64encode(Path("/tmp/acore-image.png").read_bytes()).decode("ascii"))
PY

jq -n --rawfile img /tmp/acore-image.b64 '{
  model: "openai/gpt-4o-mini",
  messages: [{
    role: "user",
    content: [
      {type: "text", text: "Describe this image in one concise sentence."},
      {type: "image_url", image_url: {url: ("data:image/png;base64," + $img)}}
    ]
  }],
  max_tokens: 80,
  temperature: 0
}' > /tmp/acore-vision-chat.json

curl -sS -X POST "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  --data-binary @/tmp/acore-vision-chat.json \
  | jq -r '.choices[0].message.content'
```

#### Supported File Types

- **Images**: PNG, JPEG, GIF, WEBP, BMP, TIFF
- **Documents**: PDF, DOCX, XLSX, PPTX
- **Data/Text**: CSV, TSV, TXT, MD, JSON, XML
- **Size Limits**: 10MB per file, 32MB total per request

#### Method 1: @filename Syntax (AbstractCore Extension)

Simple syntax that works with all providers (requires local paths enabled via `ABSTRACTCORE_SERVER_MEDIA_ROOT` or `ABSTRACTCORE_SERVER_ALLOW_LOCAL_FILES=1`):

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai/gpt-4o",
    "messages": [
      {"role": "user", "content": "What is in this document? @/path/to/report.pdf"}
    ]
  }'
```

#### Method 2: OpenAI Vision API Format (Image URLs)

Standard OpenAI format for images:

```json
{
  "model": "anthropic/claude-haiku-4-5",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this image?"},
        {
          "type": "image_url",
          "image_url": {
            "url": "https://example.com/image.jpg"
          }
        }
      ]
    }
  ]
}
```

**Base64 Images:**
```json
{
  "type": "image_url",
  "image_url": {
    "url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD..."
  }
}
```

#### Method 3: OpenAI File Format (Forward-Compatible)

AbstractCore supports OpenAI's planned file format with simplified structure (consistent with image_url):

**File URL Format (Recommended - Same Pattern as image_url):**
```json
{
  "model": "ollama/qwen3:4b",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Analyze this document"},
        {
          "type": "file",
          "file_url": {
            "url": "https://example.com/documents/report.pdf"
          }
        }
      ]
    }
  ]
}
```

**Local File Path:**
```json
{
  "type": "file",
  "file_url": {
    "url": "/Users/username/documents/data.csv"
  }
}
```

Note: local file paths require `ABSTRACTCORE_SERVER_MEDIA_ROOT` (safe) or `ABSTRACTCORE_SERVER_ALLOW_LOCAL_FILES=1` (unsafe) on the server.

**Base64 Data URL:**
```json
{
  "type": "file",
  "file_url": {
    "url": "data:application/pdf;base64,JVBERi0xLjQKMSAwIG9iago<PAovVHlwZS..."
  }
}
```

**Filename Extraction:**
- **URLs/Paths**: Extracted automatically (`/path/file.pdf` → `file.pdf`)
- **Base64**: Generated from MIME type (`data:application/pdf;base64,...` → `document.pdf`)

#### Mixed Content Example

Combine text, images, and documents in a single request:

```json
{
  "model": "openai/gpt-4o",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Compare this chart with the data in the spreadsheet"},
        {
          "type": "image_url",
          "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANS..."}
        },
        {
          "type": "file",
          "file_url": {
            "url": "https://example.com/data/sales_data.xlsx"
          }
        }
      ]
    }
  ]
}
```

#### Python Client Examples

**Using OpenAI Client:**
```python
import os
from openai import OpenAI
import base64

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["ABSTRACTCORE_AUTH_TOKEN"])

# Method 1: @filename syntax
response = client.chat.completions.create(
    model="anthropic/claude-haiku-4-5",
    messages=[{"role": "user", "content": "Summarize @document.pdf"}]
)

# Method 2: File URL (HTTP/HTTPS)
response = client.chat.completions.create(
    model="openai/gpt-4o",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What are the key findings?"},
            {
                "type": "file",
                "file_url": {
                    "url": "https://example.com/documents/report.pdf"
                }
            }
        ]
    }]
)

# Method 3: Local file path
response = client.chat.completions.create(
    model="anthropic/claude-haiku-4-5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Analyze this local document"},
            {
                "type": "file",
                "file_url": {
                    "url": "/Users/username/documents/report.pdf"
                }
            }
        ]
    }]
)

# Method 4: Base64 data URL
with open("report.pdf", "rb") as f:
    file_data = base64.b64encode(f.read()).decode()

response = client.chat.completions.create(
    model="lmstudio/qwen/qwen3-next-80b",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What are the key findings?"},
            {
                "type": "file",
                "file_url": {
                    "url": f"data:application/pdf;base64,{file_data}"
                }
            }
        ]
    }]
)
```

**Universal Provider Support:**
```python
# Same syntax works across all providers
providers_models = [
    "openai/gpt-4o",
    "anthropic/claude-haiku-4-5",
    "ollama/qwen2.5vl:7b",
    "lmstudio/qwen/qwen2.5-vl-7b"
]

for model in providers_models:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Analyze @data.csv and @chart.png"}]
    )
    print(f"{model}: {response.choices[0].message.content[:100]}...")
```

---

### OpenAI Responses API

**Endpoint:** `POST /v1/responses`

AbstractCore implements an OpenAI-compatible Responses-style API, including `input_file` support.

#### Why Use /v1/responses?

- **OpenAI Compatible**: Accepts OpenAI Responses API requests and returns an OpenAI Responses `object: "response"` payload
- **Native File Support**: `input_file` type designed specifically for document attachments
- **Cleaner API**: Explicit separation between text (`input_text`) and files (`input_file`)
- **Backward Compatible**: Existing `messages` format still works alongside new `input` format
- **Optional Streaming**: `"stream": true` streams OpenAI Responses events (OpenAI format) or chat-completions chunks (legacy format)

#### Request Format

**OpenAI Responses API Format (Recommended):**
```json
{
  "model": "gpt-4o",
  "input": [
    {
      "role": "user",
      "content": [
        {"type": "input_text", "text": "Analyze this document"},
        {"type": "input_file", "file_url": "https://example.com/report.pdf"}
      ]
    }
  ],
  "tools": [
    {"type": "web_search", "external_web_access": true}
  ],
  "tool_choice": "auto",
  "stream": false,
  "max_output_tokens": 2000,
  "temperature": 0.7
}
```

Key parameters:

| Field | Required | Notes |
|---|---:|---|
| `model` | yes | Provider/model id. Bare model ids may be auto-detected, but provider/model is preferred. |
| `input` | yes, unless `messages` is used | OpenAI Responses input. Supports a string, or an array of input items such as `{"type":"message","role":"user","content":"..."}` and `{"type":"function_call_output","call_id":"...","output":"..."}`. Message content can be a string or an array of `input_text` / `input_file` / `input_image` items. |
| `messages` | yes, unless `input` is used | Backward-compatible chat-completions request shape. |
| `instructions` | no | System-level instructions prepended ahead of `input` (best-effort). |
| `stream` | no | When `true`, returns server-sent events. |
| `tools` | no | Responses-style tools. AbstractCore does not execute tools server-side; tools are only transported to the model prompt. `web_search*` tools are normalized into function tools for local-model prompting and host-side execution. Unsupported built-in tool types return a 400 error. |
| `tool_choice` | no | Tool selection control; normalized where needed (best-effort). |
| `max_output_tokens` / `max_tokens`, `temperature`, `top_p`, `stop`, `seed`, `frequency_penalty`, `presence_penalty` | no | Standard generation controls, forwarded where supported. |
| `base_url`, `agent_format`, `thinking`, `prompt_cache_key`, `prompt_cache_retention`, `timeout_s`, `unload_after` | no | AbstractCore text-inference extensions with the same behavior as `/v1/chat/completions` for shared fields. |

**Legacy Format (Still Supported):**
```json
{
  "model": "openai/gpt-4",
  "messages": [
    {"role": "user", "content": "Tell me a story"}
  ],
  "stream": false
}
```

#### Automatic Format Detection

The server automatically detects which format you're using:
- **OpenAI Format**: Presence of `input` field → converts to internal format
- **Legacy Format**: Presence of `messages` field → processes directly
- **Error**: Missing both fields → returns 400 error with clear message

#### Examples

**Simple Text Request:**
```bash
curl -X POST http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lmstudio/qwen/qwen3-next-80b",
    "input": [
      {
        "role": "user",
        "content": [
          {"type": "input_text", "text": "What is Python?"}
        ]
      }
    ]
  }'
```

**File Analysis:**
```bash
curl -X POST http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai/gpt-4o",
    "input": [
      {
        "role": "user",
        "content": [
          {"type": "input_text", "text": "Analyze the letter and summarize key points"},
          {"type": "input_file", "file_url": "https://www.berkshirehathaway.com/letters/2024ltr.pdf"}
        ]
      }
    ],
    "thinking": "off",
    "prompt_cache_key": "tenantA:doc-review"
  }'
```

**Multiple Files:**
```bash
curl -X POST http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "anthropic/claude-haiku-4-5",
    "input": [
      {
        "role": "user",
        "content": [
          {"type": "input_text", "text": "Compare these documents"},
          {"type": "input_file", "file_url": "https://example.com/report1.pdf"},
          {"type": "input_file", "file_url": "https://example.com/report2.pdf"},
          {"type": "input_file", "file_url": "https://example.com/chart.png"}
        ]
      }
    ],
    "max_tokens": 2000
  }'
```

**Streaming Response:**
```bash
curl -X POST http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai/gpt-4o",
    "input": [
      {
        "role": "user",
        "content": [
          {"type": "input_text", "text": "Summarize this document"},
          {"type": "input_file", "file_url": "https://example.com/document.pdf"}
        ]
      }
    ],
    "stream": true
  }' --no-buffer
```

#### Supported Media Types

All file types supported via URL, local path, or base64:

- **Documents**: PDF, DOCX, XLSX, PPTX
- **Data Files**: CSV, TSV, JSON, XML
- **Text Files**: TXT, MD
- **Images**: PNG, JPEG, GIF, WEBP, BMP, TIFF
- **Size Limits**: 10MB per file, 32MB total per request

**Source Options:**
```json
// HTTP/HTTPS URL
{"type": "input_file", "file_url": "https://example.com/report.pdf"}

// Local file path
{"type": "input_file", "file_url": "/path/to/document.xlsx"}

// Base64 data URL
{"type": "input_file", "file_url": "data:application/pdf;base64,JVBERi0x..."}
```

#### Python Client Example

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["ABSTRACTCORE_AUTH_TOKEN"])

# Direct request to /v1/responses endpoint
import requests

response = requests.post(
    "http://localhost:8000/v1/responses",
    json={
        "model": "gpt-4o",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Analyze this document"},
                    {"type": "input_file", "file_url": "https://example.com/report.pdf"}
                ]
            }
        ]
    }
)

result = response.json()
print(result["choices"][0]["message"]["content"])
```

---

### Decisions

**Endpoint:** `POST /v1/decisions`

Answer typed questions about a document with a decision model: the System One request and answer
shape, the format every decision-model host shares. Nothing is generated;
every answer is a calibrated probability distribution over the options you supply.

**Request:**
```json
{
  "model": "mlx/jaredpalmer/kev-4b",
  "state": "Shoes arrived two weeks late and in the wrong size. Also I see two charges on my card.",
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should handle this?",
                   "criteria": {"returns": "Exchanges, refunds, wrong or damaged items",
                                "shipping": "Delivery status, delays, lost packages",
                                "billing": "Charges, invoices, payment problems"}},
    "escalate":   {"type": "noul",  "instructions": "Does this need urgent human attention?"},
    "frustration": {"type": "score", "instructions": "How frustrated is the customer?",
                    "criteria": ["Calm", "Frustrated", "Very angry"]}
  }
}
```

**Response:** `answers` by question name (`choice` + `probabilities` + `confidence`; `noul`;
`score` + `legend` + `probabilities` + `confidence`), `usage`, `latency_ms`.

**Models:** `typesafe/jev-latest` (hosted Jev, `TYPESAFE_API_KEY`), `mlx/jaredpalmer/kev-4b` (Apple silicon),
`huggingface/ggml-org/Kev-4B-GGUF:Q4_K_M` (llama.cpp), `huggingface/ggml-org/lev-GGUF:Q8_0`,
`huggingface/convaiinnovations/laya`, `huggingface/jaredpalmer/kev-4b` (transformers). A bare handle picks the local engine;
`kev-latest` / `jev-latest` reuse the decision model loaded most recently, else the configured
`output.decision` capability default. The first request loads the model and later ones reuse it; the
two most recently used decision models stay resident.
Errors: 400 invalid request, 404 model not downloaded, 422 state over the context limit. See
[Decision Models](decision-models.md).

**Discovery and the OpenAI routes:** `GET /v1/models?output_type=decision` lists decision models; every
`/v1/models` entry carries an additive `capabilities` object (`input` / `output` modalities from the
registry) and a decision model also a `decision` object (`endpoint: "/v1/decisions"`, `kind`,
`question_types`, `generates_text: false`). OpenAI clients ignore the extra fields. A chat completion or
`/v1/responses` call against a decision model answers 400 (`code: "decision_model"`, with the endpoint
in the error), never a silent empty completion: there is no OpenAI-compatible shape for calibrated typed
decisions, and the System One request/response is the format every decision-model host shares.

---

### Embeddings

**Endpoint:** `POST /v1/embeddings`

Generate embedding vectors for semantic search, RAG, and similarity analysis.

**Request:**
```json
{
  "input": "Text to embed",
  "model": "huggingface/sentence-transformers/all-MiniLM-L6-v2"
}
```

**Supported Providers:**
- **HuggingFace**: Local models with ONNX acceleration
- **Ollama**: `ollama/granite-embedding:278m`, etc.
- **LMStudio**: Any loaded embedding model
- **OpenAI**: `openai/text-embedding-3-small`, `openai/text-embedding-3-large`
- **OpenRouter**: `openrouter/openai/text-embedding-3-small`, etc.
- **Portkey**: `portkey/...` with your Portkey routing configuration
- **OpenAI-compatible**: `openai-compatible/...` against configured/local `/v1/embeddings` endpoints

Anthropic does not expose a native embeddings API. Use OpenAI, OpenRouter,
Portkey, an OpenAI-compatible endpoint, or a local embedding provider.

For endpoint-backed providers such as LM Studio, vLLM, and generic
OpenAI-compatible servers, the embedding route does not require the embedding
model to appear in a chat model catalogue before the request is sent. This
supports embedding-only endpoints whose `/models` response is incomplete or
chat-only.

OpenAI-compatible request fields are forwarded where supported:
- `dimensions`
- `encoding_format`
- `user`
- `base_url` (AbstractCore extension; loopback by default, allowlist required for non-loopback)

Parameters:

| Field | Required | Notes |
|---|---:|---|
| `input` | yes | String or array of strings. Arrays return one vector per input item. |
| `model` | yes | Provider/model id such as `openai/text-embedding-3-small`, `openrouter/openai/text-embedding-3-small`, `portkey/...`, `openai-compatible/...`, `ollama/...`, `lmstudio/...`, or `huggingface/...`. |
| `encoding_format` | no | `float` by default; `base64` is accepted where supported by the provider/backend. |
| `dimensions` | no | Requested output dimensions for providers that support native dimension reduction; local backends may truncate when appropriate. |
| `user` | no | End-user identifier forwarded to providers that support abuse monitoring. |
| `base_url` | no | OpenAI-compatible endpoint override with the same allowlist policy as chat. |
| `api_key` | no | Deprecated/disabled in the body. Use `X-AbstractCore-Provider-API-Key` for provider overrides. |

**Batch Embedding:**
```bash
curl -X POST http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["text 1", "text 2", "text 3"],
    "model": "ollama/granite-embedding:278m"
  }'
```

---

### Model Discovery

**Endpoint:** `GET /v1/models`

List all available models from configured providers.

**Query Parameters:**
- `provider`: Filter by provider (e.g., `ollama`, `openai`, `anthropic`, `lmstudio`, `openai-compatible`).
- `input_type`: Legacy broad input filter such as `text`, `image`, `audio`, or `video`.
- `output_type`: Legacy broad output filter such as `text` or `embeddings`.
- `capability_route`: Precise route-key filter. Repeat the query parameter or
  comma-separate values, for example `capability_route=input.image,output.text`
  or `capability_route=embedding.text`. Model-discovery route keys use broad
  `<kind>.<modality>` values and
  are normalized through the same vocabulary as capability defaults.
- `base_url`: Optional upstream base URL override for providers that support OpenAI-compatible discovery. Loopback is allowed by default; non-loopback requires `ABSTRACTCORE_SERVER_BASE_URL_ALLOWLIST`.
- `api_key`: Optional upstream provider API key override for discovery. Requires `provider=...` so the override target is unambiguous. Prefer `X-AbstractCore-Provider-API-Key`.

**Examples:**
```bash
# All models
curl http://localhost:8000/v1/models

# Ollama models only
curl http://localhost:8000/v1/models?provider=ollama

# Embedding models only
curl http://localhost:8000/v1/models?output_type=embeddings

# Text embedding models only, using the route filter
curl http://localhost:8000/v1/models?capability_route=embedding.text

# Vision-capable input models
curl http://localhost:8000/v1/models?input_type=image

# Vision models that return text, using precise route keys
curl 'http://localhost:8000/v1/models?capability_route=input.image,output.text'

# Ollama embeddings
curl http://localhost:8000/v1/models?provider=ollama&output_type=embeddings
```

---

### Provider Status

**Endpoint:** `GET /providers`

List all available providers and their status.

**Query Parameters:**
- `include_models` (optional, default `false`): Include model lists for each
  provider. This is slower because it may query provider registries/endpoints.

**Response:**
```json
{
  "providers": [
    {
      "name": "ollama",
      "type": "llm",
      "model_count": 15,
      "status": "available"
    }
  ]
}
```

---

### Health Check

**Endpoint:** `GET /health`

Server health check for monitoring.

**Response:** includes `status`, server `version`, and enabled feature flags.

---

### Runtime Control Plane

If you want the gateway itself to keep a local model warm, use:

- `POST /acore/models/load`
- `GET /acore/models/loaded`
- `POST /acore/models/unload`
- `POST /acore/models/lock` / `POST /acore/models/unlock`
- `GET /acore/models/context_estimate`
- `GET /acore/memory`

`/acore/models/load` creates or reuses a task-specific runtime. Omitted `task`
keeps the existing text behavior, keyed by `provider`, `model`, optional
`base_url`, and the explicit provider-key override when one is supplied. Later
`/v1/chat/completions` calls that target the same provider/model automatically
reuse that warm runtime instead of creating a fresh provider instance per
request. Pass `"lock": true` to lock the runtime against unloading in the same
call (see [Model locks](#model-locks)); the response then carries
`lock: {"locked": true, "provider_side": {...}}`. The separate `pin` field
(default `true`) is a best-effort provider-side residency hint applied at load
where supported (Ollama `keep_alive: -1`); unlike `lock`, it is not enforced by
the gateway, and the server-side state it produces shows through the record's
`expires_at` rather than through `locked`/`pinned`.

For text-generation runtimes, Core reports provider-owned loaded-model truth
separately from gateway client cache state. A configured default model, model
catalog row, reachable server, or cached Core client is not proof that the
provider has a model loaded. Providers that can verify residency expose it
through `get_model_residency(...)`; providers that cannot verify it report
`provider_residency_verified=false`, `provider_resident=null`, and `loaded=false`.
When a provider exposes a native load/warm hook, `/acore/models/load` calls it
and then verifies the result through the same residency contract.

For non-text tasks, the same route delegates to capability-owned load/list/unload:
`image_generation`, `video_generation`, `text_to_video`, and `image_to_video`
reuse the server's AbstractVision backend cache, while `tts` and `stt` delegate
through the shared AbstractVoice capability core when the selected plugin
exposes residency hooks. Remote OpenAI-compatible image/video/audio providers
are reported as configured rather than locally loaded unless the upstream
exposes a real loaded-state signal.

Music and sound effects are one capability (AbstractMusic), so one residency
task covers both: `task` `music` (aliases `song`, `t2m`, `text_to_music`,
`music_generation`), `lyrics_to_music`, or `sound` (aliases `sfx`,
`sound_generation`, `audio_generation`, `text_to_audio`) all reach the music
capability of the shared capability core, the one `/v1/audio/music` generates
from, so the next generation reuses the loaded weights. A load names its model
(`model`: a repo id one registered backend declares, which selects that
backend; `provider` names the backend) and the task is not handed to the
plugin: the plugin loads the named model and records that model's own task in
the record's `task` (`text_to_audio` for MOSS-SoundEffect, `text_to_music` for
ACE-Step). The record is the plugin's, with `runtime_id` set to its `load_id`
(the plugin's word for the same identifier, kept): `state` (`loaded`; `failed`;
`not_resident` for a memory mode that keeps nothing between generations;
`stateless` for a remote backend), `loaded_new`, and on a failed load
`error.code` (`weights_missing`: the weights are not on this machine; `in_use`:
a generation is running on the backend) as data in a `200` answer. A `provider`
or `model` that selects no registered music backend, or a model the selected
backend refuses, is the refusal contract (`400`, or `409` when the server's
configuration named the refused value), as `/v1/audio/music` answers it. A music
residency request takes `task`, `provider` and `model` (`runtime_id` to unload);
any other field it sends (`pin`, `lock`, `ttl_s`, `base_url`, `timeout_s`,
`force`, a non-empty `options`) has no reading for a music model, which stays
resident until it is unloaded, and is refused by name (`400`, the refusal
contract, `named_by_source` the field). `GET /acore/models/loaded` lists the resident music models with a
music or sound `task` filter and in the unfiltered listing (where a music
backend that cannot be read is reported in `warnings`, never as nothing
resident). `POST /acore/models/unload` takes `runtime_id` (unloaded from
whichever backend holds it; a listing row's `runtime_id` also works without a
`task`) or `model` (a model selects its backend); neither is `400`, and an id or
model nothing holds is `404 not_found`, as for a text runtime.

`loaded_new` is an event signal for the load call, not a synonym for `loaded`.
For capability-backed tasks it is true only when the backend reports or clearly
implies that this request transitioned the model from not loaded to loaded.
Already-loaded models should return `loaded_new=false`.

#### Models held in the server process

A model can be held in the server process by something other than a managed runtime: a
per-request provider, an instance that shares MLX weights with it, or an embedding model loaded
by `/v1/embeddings`. `GET /acore/models/loaded` lists these too, with `runtime_id`
`process:<task>:<provider>:<model>` (`task` is `text_generation` or `embedding`),
`provider_state: "resident_via_other_holders"`, `process_holders`, `held_bytes` and
`lockable: false`. Managed rows get `process_holders` when other instances hold the same model.

`POST /acore/models/unload` frees a model from every holder in the process, not just the managed
runtime's instance, once no other managed runtime serves that provider and model. The response
includes a `process_eject` report. When weights remain in memory, `ok` is `false` and `error`
names what is still held. A `process:` row can be unloaded by its `runtime_id`, or by `provider`
plus `model`. An embedding model can be unloaded with `task: "embedding"` and its `model`.
Requests with `unload_after` use the same process-wide eject.

The eject never takes a model that another owner in the process still uses. The server's managed
runtimes and AbstractRuntime clients register the models they pool, lock or are loading, and names
are matched case-insensitively and by local or hub-cache path. When you unload a managed runtime
whose model another owner still claims, the runtime is unloaded, the weights stay, and
`process_eject` reports `skipped: true` with the `claims`. An unload that targets such a model
without a managed runtime of its own (a `process:` row, or `provider` plus `model` in another
spelling) is refused with HTTP `409`:

```json
{"ok": false, "error": "model_in_use",
 "detail": "... is still in use by ...; not ejected; unload it by its runtime_id",
 "claims": [{"kind": "managed_runtime", "owner": "...", "runtime_id": "...", "model": "...", "locked": false}]}
```

`error` is `model_locked` when a claiming owner holds the model locked. Unload that owner's runtime
by its `runtime_id` (with `force: true` when it is locked). For embedding models, an unload waits
for embeddings that are running; if one is still running after the drain timeout (30 seconds),
nothing is freed and the report carries `in_flight`.

#### Host model-server sweep in `/acore/models/loaded`

For unfiltered and text-generation listings, `GET /acore/models/loaded` merges a
best-effort sweep of the host's local model servers (Ollama `/api/ps`, LM Studio
loaded instances — see
[Memory and Model Residency](memory-management.md#host-wide-residency-which-models-are-loaded-on-this-machine)).
Models resident on those servers but not loaded through the gateway appear as
additional rows with `source: "provider_server"`, `loaded: true`,
`resident: true`, and no `task` label (the server enumerations cannot classify
what is resident — Ollama's running-model list includes embedding models too).
Rows the gateway already tracks are not duplicated: sweep records matching a
gateway runtime by the provider's own alias rules (case and Ollama's `:latest`
alias; LM Studio's substring key resolution) only contribute missing
`size_bytes` / `size_vram_bytes` fields. The `model` query filter applies the
same alias normalization, so `?model=qwen3` matches a resident `qwen3:latest`.
A sweep failure never fails the endpoint, and the sweep is skipped entirely
when a `provider` filter excludes both `ollama` and `lmstudio`. Residency
records also carry normalized `size_bytes` / `size_vram_bytes` where the
backend reports sizes.

Managed rows carry two more per-model memory figures where they are knowable,
both best-effort (absent means unknown, never zero):

- `est_weights_bytes` — the in-memory weight footprint from the provider's own
  residency claim, for providers that serve the model in this process: MLX sums
  the loaded parameter arrays, and HuggingFace uses the total on-disk size of
  the resolved `.gguf` for a GGUF model (**every shard** of a split set, not
  just the first shard llama-cpp was handed) or the summed parameter bytes for
  a transformers model. It is the only size an in-process runtime can report —
  there is no server to ask for `size_bytes`. A memory-mapped GGUF's weights
  are resident as process RSS and are absent from
  `memory.device.host_in_use_bytes`.
- `cache_bytes` — the total bytes that runtime's prompt-cache store holds
  (per-key `bytes` plus MLX hybrid boundary-snapshot bytes). It is a **separate**
  footprint from the weights; adding the two into one "size" double-counts.

A client that renders one size per row should read the first known of
`size_bytes`, `size_vram_bytes`, `est_weights_bytes`.

Every record the listing serves carries the observing machine's `host_id` /
`host_name`, and text-generation and sweep records whose model the capability
registry knows carry `modalities` (registry route keys; a registry miss omits
the field rather than guessing text-only, and an MLX runtime whose vision lane
is unusable has `input.image` removed with `modalities_note:
"vision_unusable"`; capability-task rows such as image or TTS runtimes do not
carry the field). Managed rows
report lock state (`locked`, `lockable: true`, `locked_at` while locked, with
`pinned` as a compatibility alias of `locked`); sweep-only rows carry
`lockable: true` as well — locking one adopts it into the registry (see
[Model locks](#model-locks)). See
[Memory and Model Residency](memory-management.md#modalities-and-host-identity-on-residency-records).

#### Model locks

`POST /acore/models/lock` and `POST /acore/models/unlock` set or clear a
registry-level lock on a text runtime whose model is verified **resident** in
provider memory. Select the runtime with `runtime_id` or `provider` + `model`
(optional `base_url`); a missing selector returns `400` and an unknown runtime
`404`. Lock requires provider-verified residency (`provider_resident: true`):
a warm registry runtime alone is configuration, not memory, and locking a
non-resident model returns HTTP `409` with body
`{"ok": false, "error": "model_not_resident", "detail": "...", "runtime_id": "..."}` —
load the model first (`POST /acore/models/load` with `"lock": true`). Unlock
never requires residency, so a locked-but-since-evicted runtime is always
unlockable.

```bash
curl -X POST http://localhost:8000/acore/models/lock \
  -H "Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"provider": "ollama", "model": "qwen3-coder:30b"}'
```

Response (both routes):

```json
{
  "ok": true,
  "locked": true,
  "runtime_id": "1234567890abcdef",
  "provider": "ollama",
  "model": "qwen3-coder:30b",
  "provider_side": {"supported": true, "applied": true}
}
```

##### Adopting a sweep-resident model

A `provider` + `model` selector that names **no** managed runtime does not
return `404` when the host sweep verifies that model resident on its server
(Ollama or LM Studio — for example a model you loaded in the LM Studio app, or
one `ollama run` left resident). The lock **adopts** it: the managed runtime
entry is created through the same ensure path the load route uses — **client
construction only, never a provider-side model load**, so the weights are not
loaded a second time — residency is re-verified with the provider's own probe,
and the lock is applied. The response then carries `"adopted": true`:

```json
{
  "ok": true,
  "locked": true,
  "adopted": true,
  "runtime_id": "1234567890abcdef",
  "provider": "lmstudio",
  "model": "qwen/qwen3-vl-4b",
  "provider_side": {"supported": false, "applied": false,
                    "detail": "lock guards this stack's unloads; the external server may still evict on its own policy"}
}
```

A pair the sweep does **not** verify resident refuses with the usual
`409 model_not_resident` body and `"runtime_id": null` — nothing was adopted.
When the provider's own probe contradicts the sweep, the just-created entry is
dropped and the same `409` is returned, so no stray "configured" row is left
behind. Adoption covers the sweep providers only (Ollama, LM Studio): MLX and
HuggingFace residency lives on an owning provider instance rather than on a
server the sweep can ask, so a cold pair there still returns `404`. A
`runtime_id` selector never adopts — it addresses an existing runtime or
nothing.

The registry lock is the enforcement truth:

- `POST /acore/models/unload` on a locked runtime returns HTTP `409` with body
  `{"ok": false, "error": "model_locked", "detail": "...", "runtime_id": "..."}`.
  Pass `"force": true` to unlock and unload in one call; when the provider
  unload fails, the runtime stays registered and locked.
- `unload_after` cleanup on chat requests skips locked runtimes — including
  requests that reach the same server-resident model outside the managed
  runtime (matched with the same alias rules as the sweep).

`provider_side` reports the best-effort provider-side reinforcement: on Ollama,
lock applies `keep_alive: -1` and unlock restores the server default (`"5m"`);
a failure is reported as `applied: false` with a `detail` and never fails the
lock. Providers without a residency knob report `supported: false` while the
gateway lock still enforces. LM Studio is the case that needs stating plainly:
a lock there answers `{"supported": false, "applied": false, "detail": "lock
guards this stack's unloads; the external server may still evict on its own
policy"}`. The lock is real against this stack's unloads and `unload_after`
cleanup, but LM Studio runs its own eviction policy (idle TTL, JIT model
switching, a manual eject), so a locked model can still disappear — re-read
`GET /acore/models/loaded` rather than treating a lock as a residency
guarantee. Two Ollama notes: the record's `locked`/`pinned`
fields reflect the gateway-managed lock only (Ollama's own server-side
keep-alive shows through `expires_at`), and because the keep-alive setting
rides Ollama's native load request, unlocking a runtime whose model was since
evicted skips the keep-alive restore (`applied: false` with a detail) so the
unlock never loads the model back as a side effect — the residency-required
lock rule already prevents the lock-side equivalent.

#### Context-fit estimates

`GET /acore/models/context_estimate?provider=&model=&context_length=` answers
how large a context the model could sustain on this host, and what a requested
context would cost in KV memory, without loading any weights. Geometry comes
from local configs, GGUF headers, or Ollama `/api/show` metadata; a measured
calibration entry (recorded when a GGUF load settles its context ladder on
this machine) wins over any estimate. `confidence` is `"calibrated"`,
`"estimated"`, or `"unknown"`. The memory budget uses a real ceiling: on
Metal/MPS the `iogpu.wired_limit_mb` sysctl when set, else Metal's
`max_recommended_working_set_size`, else a labeled 75% fallback; on CUDA the
`mem_get_info` free bytes — minus a small `max(2 GiB, 5%)` reserve, with basis
and reserve stated in `notes` (`budget_bytes` carries the number). The response
splits weights-fit from context-fit: `fits_weights` and
`fits_requested_context` are tri-state (`true`/`false`/`null` when unknown),
and `predicted_max_context` is the context that fits beside the weights
(`null` when the weights alone exceed the budget). Estimates state their
remaining assumptions (f16 KV cache) in `notes`, unknown members are omitted,
the route never fails, and the estimate is advisory only — no load path gates
on it.
See [Memory and Model Residency](memory-management.md#context-calibration-and-estimation)
for the full contract and the Python equivalent
(`abstractcore.utils.context_estimate.estimate_context_fit()`).

#### Host memory snapshot

`GET /acore/memory` returns a best-effort host memory snapshot for capacity
decisions (for example, whether another local model fits):

```json
{
  "ok": true,
  "ts": 1700000000.0,
  "ram": {"total_bytes": 137438953472, "available_bytes": 33013366784, "used_bytes": 95548260352, "percent": 76.0},
  "process": {"rss_bytes": 175357952},
  "device": {"backend": "metal", "allocated_bytes": 0, "total_bytes": 137438953472, "free_bytes": null,
             "host_in_use_bytes": 105743990784, "wired_limit_bytes": 115343360000},
  "host": {"host_id": "a1b2c3d4e5f6", "host_name": "studio.local", "kind": "local"}
}
```

Unknown values are `null`; the route never fails. `device.backend` is
`"metal"`, `"cuda"`, `"mps"`, or `null`.

The device block carries three figures that answer three different questions:

- `allocated_bytes` is **process-local** — what this server process's own
  accelerator allocator holds. It is the signal to read when verifying that an
  in-process unload freed memory. It does not see a model resident in another
  process (LM Studio, Ollama), and it does not see a llama.cpp/GGUF model
  resident in *this* process either, because those weights are mapped outside
  that allocator. `allocated_bytes: 0` means "this allocator holds nothing",
  never "nothing is loaded on this host".
- `host_in_use_bytes` (Metal only, else `null`) is the **accelerator heap
  across processes**: driver-allocated Metal buffers, read from IORegistry. It
  is NOT the host's total memory use. Memory-mapped GGUF/llama.cpp weights are
  absent from it — they are file-backed no-copy buffers, visible instead as
  `process.rss_bytes` and the model's own `est_weights_bytes` — so a resident-
  model total routinely exceeds it. Render it labelled as the accelerator heap,
  never as the machine's memory use; use `ram` for the system picture.
- `wired_limit_bytes` (Metal only, else `null`) is the enforced accelerator
  ceiling — `sysctl iogpu.wired_limit_mb` when set, else Metal's
  `max_recommended_working_set_size` — the same ceiling
  `/acore/models/context_estimate` budgets against. Compare `host_in_use_bytes`
  against it for headroom.

On Metal hosts `process.rss_bytes` behaves as a high-water mark (freed device
buffers return to the process allocator, not to the OS) and does not drop after
an in-process unload, so it is not an unload signal. Neither device total is a
per-model number; for that, read the residency records' `size_bytes` /
`size_vram_bytes` / `est_weights_bytes`. See
[Memory and Model Residency](memory-management.md#reading-the-snapshot-process-local-accelerator-heap-and-process-rss).

### Prompt Cache Control Plane

Prompt-cache routes support two modes:

- direct gateway mode:
  - target a previously loaded runtime with `provider` + `model`
- proxy mode:
  - target an upstream [AbstractEndpoint](endpoint.md) with `base_url`

In proxy mode, the gateway normalizes `base_url`, enforces the same base URL
allowlist rules as other request-level routing, and forwards provider auth only
from `X-AbstractCore-Provider-API-Key` or from `Authorization` when server auth
is disabled.

Common fields:

| Field | Location | Required | Notes |
|---|---|---:|---|
| `runtime_id` | query or JSON body | no | Stable selector returned by `/acore/models/load`. Use this when multiple warm runtimes share the same `provider` + `model`. |
| `provider` + `model` | query or JSON body | yes, unless `base_url` is provided | Select a loaded gateway-local runtime. |
| `base_url` | query or JSON body | yes, unless `runtime_id` or `provider` + `model` is provided | Upstream AbstractEndpoint URL. It may include `/v1`; the proxy strips that suffix for control-plane calls. In local mode it can also disambiguate a warm runtime that was loaded with a base URL. |
| `X-AbstractCore-Provider-API-Key` | header | no | Upstream endpoint token when required. |
| `api_key` | query/body | no | Deprecated/disabled; do not use. |
| `ttl_s` | JSON body | no | Optional upstream cache TTL in seconds, where supported. |

Operations:

| Endpoint | Method | Parameters | Result |
|---|---:|---|---|
| `/acore/prompt_cache/capabilities` | GET | `provider` + `model` or `base_url` | Cache features on the selected local or upstream runtime. |
| `/acore/prompt_cache/stats` | GET | optional `provider` + `model` or `base_url` | Cache stats on the selected local or upstream runtime. With no selector: stats across every loaded gateway runtime. |
| `/acore/prompt_cache/set` | POST | `provider` + `model` or `base_url`, `key`, `make_default`, `ttl_s` | Select/create a cache key locally or upstream. |
| `/acore/prompt_cache/update` | POST | `provider` + `model` or `base_url`, `key`, `prompt` or `messages`, `system_prompt`, `tools`, optional `thinking`, `add_generation_prompt`, `ttl_s` | Prepare prompt/messages/tools into a local or upstream cache key. |
| `/acore/prompt_cache/fork` | POST | `provider` + `model` or `base_url`, `from_key`, `to_key`, `make_default`, `ttl_s` | Fork an existing local or upstream key. |
| `/acore/prompt_cache/clear` | POST | `provider` + `model` or `base_url`, optional `key` | Clear a local or upstream key, or default/all cache state depending on backend support. |
| `/acore/prompt_cache/prepare_modules` | POST | `provider` + `model` or `base_url`, `namespace`, `modules`, `make_default`, `ttl_s`, `version` | Prepare reusable module/tool context locally or upstream. |
| `/acore/prompt_cache/key_meta` | POST | `runtime_id` or `provider` + `model` or `base_url`, `key`, `meta` | Merge caller metadata into an existing cache key. |

Stats enumeration: `GET /acore/prompt_cache/stats` with no selector returns
`{"ok": true, "operation": "stats", "runtimes": [...]}` with one row per loaded
gateway runtime (`runtime_id`, `provider`, `model`, `stats`). Per-runtime
failures are reported inline in an `error` field instead of failing the
enumeration; a runtime busy generating reports `"stats": null, "error": "busy"`
rather than stalling the listing. Per-key stats include a best-effort `bytes`
size where the backend can compute it — see
[Prompt Caching](prompt-caching.md#cache-residency-and-memory).

Key metadata: `POST /acore/prompt_cache/key_meta` merges attribution metadata —
for example `session_id`, `run_id`, `workflow_id`, `node_id`, `namespace` —
into an existing cache key's metadata, where it appears in later stats
(`meta_by_key`). `null` values are skipped. Two validation rules apply before
any merge:

- provider-internal bookkeeping keys (cache-composition and binding-verification
  fields such as `fed_token_ids`, `token_count`, `backend`, `binding_id`,
  `artifact_sha256`, `provider`, `model`) are rejected with
  `code: "prompt_cache_meta_reserved_key"`;
- `meta` serialized above 16 KB is rejected with
  `code: "prompt_cache_meta_too_large"`.

A key that does not exist returns `code: "prompt_cache_missing_key"`. The same
operation is available in Python as
`BaseProvider.prompt_cache_update_key_meta(key, updates)`.

Example:

```bash
curl -X POST http://localhost:8000/acore/prompt_cache/update \
  -H "Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "base_url": "http://127.0.0.1:8001/v1",
    "key": "project-default",
    "messages": [{"role": "system", "content": "You are concise."}],
    "thinking": "off",
    "ttl_s": 3600
  }'
```

`thinking` on `/acore/prompt_cache/update` is applied before the provider appends the cached fragment. This keeps cache-prefilled prompt state aligned with later `/v1/chat/completions` or `/v1/responses` calls when reasoning control changes prompt serialization.

### Memory Blocs Control Plane

Memory-bloc routes also support two modes:

- direct gateway mode:
  - `POST /acore/models/load`
  - local `POST /acore/blocs/upsert_text`
  - local `POST /acore/blocs/kv/ensure`
  - local `POST /acore/blocs/kv/load`
  - then normal `/v1/chat/completions`
- proxy mode:
  - the same `/acore/blocs/*` routes with `base_url` targeting an upstream `AbstractEndpoint`

That distinction matters:

- gateway-local bloc records live in the gateway bloc store
- gateway-local loaded cache keys live on the selected loaded runtime
- proxy-mode loaded cache keys live on the upstream `AbstractEndpoint`

Operations:

| Endpoint | Method | Parameters | Result |
|---|---:|---|---|
| `/acore/blocs/upsert_text` | POST | optional `base_url`, `path`, `content`, optional bloc metadata | Persist extracted text into the local bloc store or upstream bloc store. |
| `/acore/blocs/record` | GET | optional `base_url`, `sha256` or `bloc_id` | Inspect a local or upstream bloc record. |
| `/acore/blocs/kv/manifest` | GET | `runtime_id` or `provider` + `model` or `base_url`, `sha256` or `bloc_id`, optional `artifact_path` | Inspect the local or upstream KV manifest for the selected model. |
| `/acore/blocs/kv/ensure` | POST | `runtime_id` or `provider` + `model` or `base_url`, `sha256` or `bloc_id`, optional `artifact_path`, `force_rebuild`, `debug` | Compile or validate the durable provider/model bloc KV artifact locally or upstream. |
| `/acore/blocs/kv/load` | POST | `runtime_id` or `provider` + `model` or `base_url`, `sha256` or `bloc_id`, optional `artifact_path`, `stable_cache_key`, `key`, `make_default`, `force_rebuild`, `debug` | Load or fork the local or upstream artifact into a prompt-cache key and return `prompt_cache_binding`. |

Typical direct gateway flow:

1. `POST /acore/models/load`
2. `POST /acore/blocs/upsert_text`
3. `POST /acore/blocs/kv/ensure`
4. `POST /acore/blocs/kv/load`
5. call `/v1/chat/completions` with returned `artifact.prompt_cache_binding` when exact binding is required

Typical remote flow:

1. `POST /acore/blocs/upsert_text`
2. `POST /acore/blocs/kv/ensure`
3. `POST /acore/blocs/kv/load`
4. call `/v1/chat/completions` with returned `artifact.prompt_cache_binding` when exact binding is required

Example:

```bash
curl -X POST http://localhost:8000/acore/blocs/kv/load \
  -H "Authorization: Bearer $ABSTRACTCORE_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "base_url": "http://127.0.0.1:8001/v1",
    "sha256": "abababababababababababababababababababababababababababababababab",
    "stable_cache_key": "stable:orbit",
    "key": "work:orbit",
    "make_default": false,
    "debug": true
  }'
```

The load response includes:

- `artifact.key`: the worker-local runtime cache key
- `artifact.binding_id`: the opaque exact-artifact identity
- `artifact.prompt_cache_binding`: object to pass to chat as `prompt_cache_binding`
- `artifact.debug`: verbose proof fields when `debug=true`

Supported local artifact backends share this route shape: MLX, HuggingFace transformers, and
HuggingFace GGUF exact-renderer paths. Remote providers and unsupported GGUF chat formats remain
best-effort `prompt_cache_key` paths.

---

## Agentic CLI integration

AbstractCore Server is **OpenAI-compatible**. Most OpenAI-compatible CLIs/SDKs can be pointed at it by setting:

- `OPENAI_BASE_URL="http://localhost:8000/v1"` (or an equivalent flag)
- `OPENAI_API_KEY="unused"` (many clients require a non-empty key even for local servers)

### Tool calling interoperability

- The server **does not execute tools** (it always returns tool calls; your host/runtime executes them).
- It can emit tool calls either as structured `tool_calls` (OpenAI/Codex style) **or** as tagged content for clients that parse tool calls from assistant text.
- Control the output format with `agent_format` (request body, AbstractCore extension), or rely on auto-detection (user-agent + model heuristics).

Supported `agent_format` values: `auto`, `openai`, `codex`, `qwen3`, `llama3`, `gemma`, `xml`, `passthrough`.

### Codex CLI (example)

```bash
export OPENAI_BASE_URL="http://localhost:8000/v1"
export OPENAI_API_KEY="unused"

codex --model "ollama/qwen3-coder:30b" "Write a factorial function"
```

### Forcing a format (curl)

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama/qwen3:4b-instruct-2507-q4_K_M",
    "messages": [{"role": "user", "content": "Use the tool."}],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get weather by city",
          "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
          }
        }
      }
    ],
    "agent_format": "llama3"
  }'
```

---

## Deployment

### Docker

Release images are published to GitHub Container Registry after the matching
PyPI release succeeds:

```bash
ghcr.io/lpalbou/abstractcore-server:<version>
```

The image is built from PyPI, not from the repository checkout, and installs the
light setting:

```bash
abstractcore==<version>
```

It includes remote chat/responses, remote embeddings, remote STT/TTS routing,
remote OpenAI-compatible image proxying, the server, media parsing, token
counting, compression helpers, and the voice/vision/music plugins with their
remote backends. It does not include local engines (vLLM, MLX, transformers,
`sentence-transformers`, local voice/image/music engines). Build a custom image
on `abstractcore[gpu]` when you want local native inference engines.

**Run:**
```bash
docker pull ghcr.io/lpalbou/abstractcore-server:2.22.0
```

For local development, keep secrets in an uncommitted `.env` file:

```bash
ABSTRACTCORE_AUTH_TOKEN=replace-with-a-server-token
OPENAI_API_KEY=sk-...
OPENROUTER_API_KEY=sk-or-...
ANTHROPIC_API_KEY=sk-ant-...
PORTKEY_API_KEY=pk_...
PORTKEY_CONFIG=pcfg_...
OPENAI_BASE_URL=http://host.docker.internal:1234/v1
```

Then run the image with that environment file:

```bash
docker run --rm --name abstractcore-server \
  -p 127.0.0.1:8000:8000 \
  --env-file .env \
  ghcr.io/lpalbou/abstractcore-server:2.22.0
```

`ABSTRACTCORE_AUTH_TOKEN` is the AbstractCore server auth token. Clients send it as `Authorization: Bearer <token>`.
At `/docs`, use Swagger UI's normal `Authorize` button when server auth is
enabled; AbstractCore validates that bearer token before Swagger marks it
authorized. Provider keys such as
`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, and
`PORTKEY_API_KEY` stay inside the server container.

Set `ABSTRACTCORE_SERVER_PROTECT_DOCS=1` if `/docs`, `/redoc`, and
`/openapi.json` should require the same server token.

For local OpenAI-compatible endpoints such as LM Studio or Ollama's `/v1`
server, point the container at a URL reachable from Docker:

```bash
docker run --rm --name abstractcore-server \
  -p 127.0.0.1:8000:8000 \
  -e ABSTRACTCORE_AUTH_TOKEN="$ABSTRACTCORE_AUTH_TOKEN" \
  -e OPENAI_BASE_URL="http://host.docker.internal:1234/v1" \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  ghcr.io/lpalbou/abstractcore-server:2.22.0
```

### Docker Compose

```yaml
version: '3.8'

services:
  abstractcore:
    image: ghcr.io/lpalbou/abstractcore-server:2.22.0
    ports:
      - "8000:8000"
    environment:
      - ABSTRACTCORE_AUTH_TOKEN=${ABSTRACTCORE_AUTH_TOKEN}
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - OPENROUTER_API_KEY=${OPENROUTER_API_KEY}
      - PORTKEY_API_KEY=${PORTKEY_API_KEY}
      - PORTKEY_CONFIG=${PORTKEY_CONFIG}
      - OPENAI_BASE_URL=${OPENAI_BASE_URL}
    restart: unless-stopped
```

### Production with Gunicorn

```bash
pip install gunicorn

gunicorn abstractcore.server.app:app \
  --worker-class uvicorn.workers.UvicornWorker \
  --workers 4 \
  --bind 0.0.0.0:8000
```

---

## Debug and Monitoring

### Enable Debug Mode

Debug mode provides comprehensive logging and detailed error reporting for troubleshooting API issues.

```bash
# Method 1: Using command line flag (recommended)
abstractcore serve --debug

# Method 2: Using environment variable
export ABSTRACTCORE_DEBUG=true
abstractcore serve

# Method 3: With uvicorn directly
export ABSTRACTCORE_DEBUG=true
uvicorn abstractcore.server.app:app --host 0.0.0.0 --port 8000
```

### Debug Features

**Enhanced Error Reporting:**
- **Before**: Uninformative "422 Unprocessable Entity" messages
- **After**: Detailed field validation errors with request body capture

**Example Debug Output:**
```json
🔴 Request Validation Error (422) | method=POST | error_count=2 | errors=[
  {"field": "body -> model", "message": "Field required", "type": "missing"},
  {"field": "body -> messages", "message": "Field required", "type": "missing"}
] | client=127.0.0.1

📋 Request Body (Validation Error) | body={"invalid": "data"}
```

**Request/Response Tracking:**
- Full HTTP request details (method, URL, headers, client IP)
- Response status codes and processing times
- Structured JSON logging for machine processing

**Log Files:**
- `logs/abstractcore_TIMESTAMP.log` - Structured events
- `logs/YYYYMMDD-payloads.jsonl` - Full request bodies
- `logs/verbatim_TIMESTAMP.jsonl` - Complete I/O

**Useful Commands:**
```bash
# Find errors
grep '"level": "error"' logs/abstractcore_*.log

# Track token usage
cat logs/verbatim_*.jsonl | jq '.metadata.tokens | .input + .output' | \
  awk '{sum+=$1} END {print "Total:", sum}'

# Monitor specific model
grep '"model": "qwen3-coder:30b"' logs/verbatim_*.jsonl
```

## Common Patterns

### Multi-Provider Fallback

```python
import requests

providers = [
    "ollama/qwen3-coder:30b",
    "openai/gpt-4o-mini",
    "anthropic/claude-haiku-4-5"
]

def generate_with_fallback(prompt):
    for model in providers:
        try:
            response = requests.post(
                "http://localhost:8000/v1/chat/completions",
                json={"model": model, "messages": [{"role": "user", "content": prompt}]},
                timeout=30
            )
            if response.status_code == 200:
                return response.json()
        except Exception:
            continue
    raise Exception("All providers failed")
```

### Local Model Gateway

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3-coder:30b

# Use via AbstractCore server
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama/qwen3-coder:30b",
    "messages": [{"role": "user", "content": "Write a Python function"}]
  }'
```

---

## Troubleshooting

### Server Won't Start

```bash
# Check port availability
lsof -i :8000

# Use different port
uvicorn abstractcore.server.app:app --port 3000
```

### No Models Available

```bash
# Check providers
curl http://localhost:8000/providers

# Check API keys
echo $OPENAI_API_KEY

# Start Ollama
ollama serve
ollama list
```

### Authentication Errors

```bash
# Set API keys
export ABSTRACTCORE_AUTH_TOKEN="acore-server-secret"
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."

# Restart server after setting keys
```

---

## Why AbstractCore Server?

- **Universal**: One API for all providers  
- **OpenAI Compatible**: Drop-in replacement  
- **Simple**: Clean, focused endpoints  
- **Fast**: Lightweight, high-performance  
- **Debuggable**: Comprehensive logging  
- **CLI Ready**: Codex, Gemini CLI, Crush support  
- **Production Ready**: Docker, multi-worker, health checks  

---

## Related Documentation

- **[Getting Started](getting-started.md)** - Core library quick start
- **[Architecture](architecture.md)** - System architecture including server
- **[Python API Reference](api-reference.md)** - Core library API
- **[Embeddings Guide](embeddings.md)** - Embeddings deep dive
- **[Troubleshooting](troubleshooting.md)** - Common issues and solutions

---

**AbstractCore Server** - One server, all models, any client.
