# AbstractCore

[![PyPI version](https://img.shields.io/pypi/v/abstractcore.svg)](https://pypi.org/project/abstractcore/)
[![CI](https://github.com/lpalbou/AbstractCore/actions/workflows/ci.yml/badge.svg)](https://github.com/lpalbou/AbstractCore/actions/workflows/ci.yml)
[![Tested Python](https://img.shields.io/badge/dynamic/yaml?url=https%3A%2F%2Fraw.githubusercontent.com%2Flpalbou%2FAbstractCore%2Fmain%2F.github%2Fworkflows%2Fci.yml&query=%24.jobs.test.strategy.matrix%5B%22python-version%22%5D&label=tested%20python&color=blue)](https://github.com/lpalbou/AbstractCore/actions/workflows/ci.yml)
[![license](https://img.shields.io/github/license/lpalbou/AbstractCore)](https://github.com/lpalbou/AbstractCore/blob/main/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/lpalbou/AbstractCore?style=social)](https://github.com/lpalbou/AbstractCore/stargazers)

Unified LLM Interface
> Write once, run everywhere

What's new in 2.47.0: a dedicated `omlx` provider for [oMLX](https://github.com/jundot/omlx) servers on Apple silicon — thinking controls travel as oMLX's top-level `chat_template_kwargs`/`reasoning_effort`, and `load_model()`/`unload_model()` drive its admin API. A completion whose answer the serving stack dropped is now detectable: `metadata["undelivered_output"]` carries the output-vs-reasoning token counts with a warning, and `response.reasoning_tokens` normalizes the provider spellings. The capability registry adds Qwen4-35B-A3B, qwen4-max, GLM-5.4 and Muse Glimmer 1.5 (architectures `qwen4_moe`, `glm_loop`, `muse_glimmer`). The terminal console rides abstracttui 0.13 with tone-typed toasts. See [CHANGELOG.md](CHANGELOG.md#2470---2026-12-30).

What's new in 2.46.0: music and sound-effect models are loaded, listed and unloaded through `POST /acore/models/load`, `GET /acore/models/loaded` and `POST /acore/models/unload` like text runtimes (`task: music` or `sound`; a load names its `model`; records carry `runtime_id`; a field the music capability does not take is refused by name), and a capability's operations are listed across every registered backend (`CapabilityRegistry.list_operations`, records carry `backend_id`). Needs `abstractmusic>=0.8.0`, which names the model that ran and who named it in every result, completes the refusal contract (`named_by`, `named_by_source`) and parses its registry once per process. See [CHANGELOG.md](CHANGELOG.md#2460---2026-12-29).

What's new in 2.45.0: the music task reaches AbstractMusic as the request names it, or not at all. A request that names no task (`output="music"`, `llm.music.generate(prompt)`, `POST /v1/audio/music` without `task`) runs the selected model's own task and the result follows what ran (`sound` or `music`), so naming a sound-effect model such as `OpenMOSS-Team/MOSS-SoundEffect-v2.0` is enough to get a sound effect. With nothing named, a request that names a task goes to the highest-priority backend that does it, and discovery (`/v1/audio/music/providers?task=`, `llm.music.list_models(task=)`) resolves the task exactly as a generation does; an unknown task is refused by name on every surface. Requires `abstractmusic>=0.7.1`. See [CHANGELOG.md](CHANGELOG.md#2450---2026-12-29).

What's new in 2.44.0: AbstractCore recommends a sound-effect model, MOSS-SoundEffect v2.0 (Apache-2.0) on AbstractMusic's own PyTorch runtime: `output.sound` recommends `moss-soundeffect` with `OpenMOSS-Team/MOSS-SoundEffect-v2.0`, 0.1 to 30 s of 48 kHz sound from an English or Chinese description, with a negative prompt. Like music it is applied by you (`abstractcore config set-default output.sound --provider moss-soundeffect --model OpenMOSS-Team/MOSS-SoundEffect-v2.0`, then `abstractcore models download moss-soundeffect OpenMOSS-Team/MOSS-SoundEffect-v2.0`), recommended on a GPU from a 24 GB Mac or a 16 GB NVIDIA GPU (its memory is measured on Apple MPS); `abstractcore models recommendations` gains the `sound` capability. Requires `abstractmusic>=0.7.0`. See [CHANGELOG.md](CHANGELOG.md#2440---2026-12-26).

What's new in 2.43.0: a capability plugin states in its model declaration what an explicit download of each model fetches, so `abstractcore models download minimax-music3 AbstractFramework/minimax-music3-8bit` (and the gateway's download) works for a plugin's models, with the size before it starts; a delete follows the same declaration, blocked while the model is loaded or another model needs its repository. Model listings say which models can run now (`usable`, `cached`), an interrupted download is never reported installed, and a saved music default no longer breaks music requests (a capability-default row's annotations never become request options; 2.42.0 is affected). The server reports model declarations and resolves a selection (`GET /v1/capabilities/{capability}/selection`), and music model residency works through AbstractCore. Requires `abstractmusic>=0.3.0`. See [CHANGELOG.md](CHANGELOG.md#2430---2026-12-04).

What's new in 2.42.0: a music or 3D backend is chosen by the name its plugin registers (full id or short name), per host or per request, and a model named alone selects the backend that declares it, in one order of precedence: the request, then the host, then the configured route. A name that selects nothing is refused with the registered names, never replaced by another backend; refusals carry `request_refused` and who named the value, and the server answers them 400 or 409. Music results report the backend and model that ran. Music settings no longer come from `ABSTRACTMUSIC_*` environment variables. Requires `abstractmusic>=0.2.2`. See [CHANGELOG.md](CHANGELOG.md).

What's new in 2.41.0: the agent tools `execute_command` and `shell_exec` report a pipeline as failed when any of its commands fails (pipelines run with pipefail on macOS and Linux), so a build that fails behind `| grep` or `| head` is no longer reported as a success; `shell_exec` and `shell_write_stdin` return a dict with `success` and `rendered` instead of text (code that used the returned string reads `rendered`); on Linux a shell session is no longer closed when its timed-out command had already ended on its own; AbstractVision 0.3.39 is the oldest version installed (with the `apple` setting, MLX-Gen 0.40.4 or later). See [CHANGELOG.md](CHANGELOG.md#2410---2026-11-29).

What's new in 2.40.0: the server's vision routes take a memory mode (`default`, `low`, `lowest`), a load-time `quantize` and, for MiniMax-H3, soundtrack fields; discovery lists each model's memory modes, sound support and measured memory peaks; a running generation job can be cancelled; responses carry no filesystem paths and every error has an `error.code`. See [CHANGELOG.md](CHANGELOG.md#2400---2026-11-27).

What's new in 2.39.0: on Windows, agents' shell commands run inside the command sandbox under every workspace setting ("Allow everything, refuse listed workspaces" read & write or read-only by default, and "Deny everything, allow listed workspaces"); a drive that stores no permissions (exFAT, FAT, a network share) is named in each command's result as not protected. In 2.38.0: the first Windows sandbox, for the read & write default. See the [changelog](CHANGELOG.md#2390---2026-11-25).

What's new in 2.37.0: with `stream=True`, a native tool call arrives once and complete from OpenAI, OpenAI-compatible (vLLM, LM Studio, OpenRouter, Portkey) and Anthropic streams; a tool call the model did not finish (output stopped at its limit) is reported in `metadata["unparsed_tool_call"]` instead of being delivered with empty arguments, streamed or not; and the registry covers the Thinking Machines Inkling family (Inkling 2 Mini, Inkling 2 Small, Inkling, Inkling Small) with native tool calling. See the [changelog](CHANGELOG.md#2370---2026-11-23).

What's new in 2.36.0: on an NVIDIA GPU the recommended text model follows the total GPU memory (Qwen3.8 27B from 22 GiB, across all GPUs); Qwen3 Embedding 0.6B joins the recommended starter set; a circuit-breaker refusal names the provider's last error and when the next attempt is made.

What's new in 2.35.1: a plain `pip install "abstractcore[gpu]"` on a Linux NVIDIA machine now runs GGUF models on the GPU (AbstractCore installs llama.cpp's CUDA build itself, once, the first time it is needed). In 2.35.0: the model capability registry covers the current vendor lineups (GPT-6 and GPT-6.1, Claude 5.5 and Fable 5.1, Grok 4.3 to 4.7, Qwen 3.8, DeepSeek V4.1 Flash, GLM 5.3, MiniMax M3.1 Flash, Kimi K3 and K3.1 Pro, LFM3, Spark X2.5/X2.6, Nemotron 3.5, Bonsai 2 and more), so an image, video or voice route can name them; and a GGUF or MLX re-packaging of a registered model (`unsloth/...-GGUF:Q4_K_M`, `mlx-community/...-4bit`, bartowski's `Org_Model-GGUF`) resolves to that model's entry instead of the text-only default. Transcriptions report `language` and `detected_language`. See the [changelog](CHANGELOG.md#2351---2026-11-10).

What's new in 2.34.0: a local model that no call has used for 60 minutes is unloaded from memory and loads
again on its next call; a model kept loaded (Keep loaded) never is, and no running call is interrupted
(`process_residency.set_idle_unload(seconds)`, `0` turns it off). A provider key you send to the server's discovery
routes now reaches only the provider you name, never every provider those routes check. The web console's themes
match ui-kit 0.9.14. See the [changelog](CHANGELOG.md#2340---2026-11-03).

AbstractCore is an offline-capable, open-source-first LLM infrastructure layer
for Python applications. It gives you one `create_llm(...)` API across local
runtimes, self-hosted servers, cloud APIs, and OpenAI-compatible gateways.

Use it in-process from Python, or run it as a universal `/v1` endpoint for apps
that already speak the OpenAI API. The same application can run fully offline
once local model assets are installed, stay private on your own inference
server, or route to hosted providers when you want managed capacity.

The goal is simple: put LLM capability at your fingertips without tying your
product to a vendor, network connection, or model family. AbstractCore keeps
application code portable while the model underneath moves between OpenAI,
Anthropic, Ollama, LM Studio, MLX, HuggingFace/GGUF, vLLM, OpenRouter, Portkey,
or any OpenAI-compatible backend.

The default install (`pip install abstractcore`) runs every remote provider with
no further setup; `abstractcore[apple]` and `abstractcore[gpu]` add the local
engines for Apple silicon and NVIDIA / AMD machines. For local runtimes, AbstractCore is
cache-first and offline-first: it will not silently download model weights; you
download the models you want (`abstractcore models download ...`), then run
without internet when your chosen provider and tools are local.

First-class support for:
- offline-capable local operation with explicit model setup (no silent downloads)
- local/open-weight model backends (Ollama, LM Studio, MLX, HuggingFace/GGUF, vLLM)
- cloud, hosted gateway, and generic OpenAI-compatible providers
- sync + async
- streaming + non-streaming
- universal tool calling (native + prompted tool syntax)
- structured output (Pydantic)
- unified generation parameters, capability detection, and provider quirks
- session memory, prompt caching, durable memory bloc cache artifacts, events, tracing, and retry-aware reliability hooks
- media input (images/audio/video + documents) with explicit, policy-driven fallbacks (*)
- optional capability plugins (`core.voice/core.audio/core.vision/core.music/core.scene3d/core.camera`) for deterministic TTS/STT, generative vision, music, 3D generation, and real-camera piloting (via packages such as `abstractvoice`, `abstractvision`, `abstractmusic`, `abstract3d`, and `abstractcamera`)
- decision models (text in, calibrated typed decisions out): `generate(document, output="decision", questions=...)` with one abstraction over hosted Jev (`typesafe`), any System One host (`systemone`), and local Kev / Lev / Laya checkpoints on MLX, transformers or GGUF; the server speaks the System One API (`POST /v1/decisions`); see [Decision Models](docs/decision-models.md)
- glyph visual-text compression for long documents (**)
- optional OpenAI-compatible `/v1` gateway server (multi-provider, including `response_format`
  structured outputs validated against your schema) and single-model endpoint

(*) Media input is policy-driven (no silent semantic changes). If a model doesn’t support images, AbstractCore can use a configured vision model to generate short visual observations and inject them into your text-only request (vision fallback). Audio/video attachments are also policy-driven (`audio_policy`, `video_policy`) and may require capability plugins for fallbacks. See [Media Handling](docs/media-handling-system.md) and [Centralized Config](docs/centralized-config.md).
(**) Optional visual-text compression: render long text/PDFs into images and process them with a vision model to reduce token usage. See [Glyph Visual-Text Compression](docs/glyphs.md) (included in the light install).

Generative vision uses `abstractvision` when installed. In server mode, omit
`model` only when the server has a configured default, or use explicit
provider/model ids such as `diffusers/default`, `diffusers/<huggingface-repo>`,
`mlx-gen/AbstractFramework/qwen-image-2512-4bit`,
`mlx-gen/AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit`, `sdcpp/default`, or
`openai-compatible/<model>`. Quantized MLX-Gen models are selected by their
published repo id; Core does not add a separate quant override.

Docs: [Getting Started](docs/getting-started.md) · [FAQ](docs/faq.md) · [Docs Index](docs/README.md) · https://lpalbou.github.io/AbstractCore

For AI assistants and doc-indexing tools, this repository also publishes
[`llms.txt`](llms.txt) and [`llms-full.txt`](llms-full.txt). MCP clients such as
Context7 can query the public documentation directly as well.

## For AI agents

Register and use the [`abstractcore` agent skill](https://github.com/lpalbou/AbstractCore/tree/main/skills/abstractcore)
to write integrations and operate the Python API, CLI and HTTP server. Start by reading
[`skills/abstractcore/SKILL.md`](https://raw.githubusercontent.com/lpalbou/AbstractCore/main/skills/abstractcore/SKILL.md);
keep its `references/` folder alongside it when copying the skill into your agent's skill directory.
In a source checkout, tell another agent: **Read `skills/abstractcore/SKILL.md` and use its
references for this task.**

The skill covers provider and artifact selection, token/time/cost limits, host-controlled
tools, sessions, typed output, media and diagnostics. The canonical
[integration and operations guide](docs/agent-usage.md) contains the same supported workflows;
source contributors should also read [Contributing](CONTRIBUTING.md).

## Why AbstractCore

Many libraries can call an LLM. AbstractCore is for the messy middle of real
applications, where you need the same product code to survive different model
families, local inference servers, API dialects, offline deployments, and
capability gaps.

Open-source and self-hosted models are first-class, not a demo path. AbstractCore
handles the things that often break when you move beyond a single hosted API:
prompted vs native tools, schema-following differences, structured-output retry,
reasoning text, media support, token budget vocabulary, local server discovery,
and prompt/cache behavior.

That makes it a practical foundation for privacy-sensitive assistants, local
developer tools, document workflows, research machines, edge deployments, and
cloud-backed production services. You can build remote-first products, fully
local products, or hybrid products that move between the two as cost, privacy,
latency, and hardware constraints change.

Use AbstractCore when you want a focused provider layer that stays close to your
application code. Use the wider AbstractFramework stack when you also need
durable runtime execution, agents, flows, gateways, agentic CLI surfaces, memory,
or assistant applications such as
[AbstractAssistant](https://github.com/lpalbou/abstractassistant).

## AbstractFramework ecosystem

AbstractCore is part of the **AbstractFramework** ecosystem:

- **AbstractFramework (umbrella)**: https://github.com/lpalbou/AbstractFramework
- **AbstractCore (this package)**: provider-agnostic LLM I/O + reliability primitives
- **AbstractRuntime**: durable tool/effect execution, workflows, and state persistence (recommended host runtime) — https://github.com/lpalbou/abstractruntime
- **Wider stack**: agents, flows, gateway control, agentic CLI integrations, memory, semantics, coding tools, and digital assistant surfaces built on the same foundation

By default, AbstractCore is **pass-through for tools** (`execute_tools=False`): it returns structured tool calls in `response.tool_calls`, and your runtime decides *whether/how* to execute them (policy, sandboxing, retries, persistence). See [Tool Calling](docs/tool-calling.md) and [Architecture](docs/architecture.md).

```mermaid
graph LR
  APP["Your app"] --> AC["AbstractCore"]
  AF["AbstractFramework optional"] --> AC
  AF --> RT["AbstractRuntime / Agent / Flow / Gateway"]
  AC --> P["Provider adapter"]
  P --> LLM["LLM backend"]
  AC -.->|tool calls| RT
  RT -.->|tool results| AC
```

## Install

**Install in one line** (no admin rights, no Python needed):

- **macOS / Linux:**

  ```bash
  curl -LsSf https://abstractframework.ai/core/install.sh | sh
  ```

- **Windows 10 / 11** (PowerShell):

  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://abstractframework.ai/core/install.ps1 | iex"
  ```

The script detects the machine (Apple Silicon with macOS 14+: `abstractcore[apple]`; an NVIDIA or
ROCm card: `abstractcore[gpu]`; anything else: the light install) and installs AbstractCore alone
with uv and Python 3.12, giving you the `abstractcore`, `abstractcore-chat` and
`abstractcore-endpoint` commands and the apps; run it again to upgrade. It never starts a compiler,
so echo cancellation and stable-diffusion.cpp are left out (Diffusers / MLX-Gen cover image
generation; with a C compiler you can add them yourself). Options and details:
[One-line install](docs/installation.md#one-line-install).

**With pip**, in your own Python environment, AbstractCore has three install settings:

```bash
# Light: every remote provider (OpenAI, Anthropic, OpenRouter, Portkey, any OpenAI-compatible
# endpoint, LM Studio, Ollama, a vLLM server), tools, media inputs, the HTTP server,
# and the voice / vision / music / 3D capability plugins
pip install abstractcore

# Apple silicon: light + every local engine a Mac can run (MLX text and vision,
# HuggingFace/GGUF, local embeddings, local voice, image, video and music engines)
pip install "abstractcore[apple]"

# NVIDIA / AMD GPU: light + every local engine a GPU machine can run (vLLM,
# HuggingFace/GGUF, local embeddings, local voice, image, video and music engines)
pip install "abstractcore[gpu]"
```

`apple` and `gpu` each include everything in light. See [Installation](docs/installation.md)
for what each setting contains, platform requirements, and the optional headless browser.

## Quickstart

Pick, download and run a local model from the browser:

```bash
pip install "abstractcore[apple]"    # Apple silicon; "abstractcore[gpu]" on NVIDIA / AMD
abstractcore serve
# open the printed link: http://127.0.0.1:8000/console#claim=...
```

The **Models** tab lists models that fit this machine and downloads one in a click; the
**Engines** tab installs Ollama, LM Studio, MLX or llama.cpp with one confirmation that shows
the exact command. Each action prints its CLI twin (`abstractcore models download ...`,
`abstractcore engines install ...`). See [Local Models](docs/models.md),
[Recommended Models](docs/recommended-models.md),
[Local Engines](docs/engines.md) and [Web Console](docs/console.md).

Local/offline example (requires Ollama running with `ollama pull qwen3:4b`
already done):

```python
from abstractcore import create_llm

llm = create_llm("ollama", model="qwen3:4b")
response = llm.generate("Draft a privacy-preserving onboarding checklist.")
print(response.content)
```

Remote API example (works with the light install; set `OPENAI_API_KEY`):

```python
from abstractcore import create_llm

llm = create_llm("openai", model="gpt-4o-mini")
response = llm.generate("What is the capital of France?")
print(response.content)
```

### Request/output form

The prompt-first API remains fully supported, but the lower-level multimodal shape is now the
keyword `request=` plus `output=` form:

```python
from abstractcore import create_llm

llm = create_llm("openai", model="gpt-4o-mini")
resp = llm.generate(
    request={"text": "A red ceramic mug on a white table."},
    output={"modality": "image", "format": "png"},
)
```

Legacy `prompt`, `text`, `messages`, and `media` kwargs normalize into the same internal request
contract. Manual provider/model/base URL selection remains available on output specs and provider
construction; the new contract is additive, not a breaking API change. For debugging, responses may
also expose a bounded `_resolved_generate_route` metadata summary.

### Conversation state (`BasicSession`)

```python
from abstractcore import create_llm, BasicSession

session = BasicSession(create_llm("anthropic", model="claude-haiku-4-5"))
print(session.generate("Give me 3 bakery name ideas.").content)
print(session.generate("Pick the best one and explain why.").content)
```

### Streaming

```python
from abstractcore import create_llm

llm = create_llm("ollama", model="qwen3:4b")
for chunk in llm.generate("Write a short poem about distributed systems.", stream=True):
    print(chunk.content or "", end="", flush=True)
```

### Async

```python
import asyncio
from abstractcore import create_llm

async def main():
    llm = create_llm("openai", model="gpt-4o-mini")
    resp = await llm.agenerate("Give me 5 bullet points about HTTP caching.")
    print(resp.content)

asyncio.run(main())
```

## Token budgets (unified)

```python
from abstractcore import create_llm

llm = create_llm(
    "openai",
    model="gpt-4o-mini",
    max_tokens=8000,        # total budget (input + output)
    max_output_tokens=1200, # output cap
)
```

## Providers (common)

Open-source-first: local providers (Ollama, LMStudio, oMLX, vLLM, openai-compatible, HuggingFace, MLX) are first-class. Cloud and gateway providers are optional.

- `openai`: `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`
- `anthropic`: `ANTHROPIC_API_KEY`, optional `ANTHROPIC_BASE_URL`
- `openrouter`: `OPENROUTER_API_KEY`, optional `OPENROUTER_BASE_URL` (default: `https://openrouter.ai/api/v1`)
- `portkey`: `PORTKEY_API_KEY`, `PORTKEY_CONFIG` (config id), optional `PORTKEY_BASE_URL` (default: `https://api.portkey.ai/v1`)
- `ollama`: local server at `OLLAMA_BASE_URL` (or legacy `OLLAMA_HOST`)
- `lmstudio`: OpenAI-compatible local server at `LMSTUDIO_BASE_URL` (default: `http://localhost:1234/v1`)
- `omlx`: [oMLX](https://github.com/jundot/omlx) Apple-silicon MLX server (default: `http://localhost:8000/v1`; pass `base_url=` for another address, `OMLX_API_KEY` when the server requires a key; `load_model()`/`unload_model()` drive its admin API)
- `vllm`: OpenAI-compatible server at `VLLM_BASE_URL` (default: `http://localhost:8000/v1`)
- `openai-compatible`: generic OpenAI-compatible endpoints via `OPENAI_BASE_URL` (default: `http://localhost:1234/v1`)
- `huggingface`: local models via Transformers (optional `HUGGINGFACE_TOKEN` for gated downloads)
- `mlx`: Apple Silicon local models (optional `HUGGINGFACE_TOKEN` for gated downloads)

You can also persist settings (including API keys) via the config CLI:
- `abstractcore --status`
- `abstractcore --configure` (alias: `--config`)
- `abstractcore --set-api-key openai sk-...`
- `abstractcore --set-server-auth-token acore-server-secret`

## What’s inside (quick tour)

- Tools: universal tool calling across providers → [Tool Calling](docs/tool-calling.md)
- Built-in tools (optional): web + filesystem helpers (`skim_websearch`, `skim_url`, `fetch_url`, `read_file`, …) → [Tool Calling](docs/tool-calling.md)
- Tool syntax rewriting: `tool_call_tags` (Python) and `agent_format` (server) → [Tool Syntax Rewriting](docs/tool-syntax-rewriting.md)
- Structured output: Pydantic-first with provider-aware strategies → [Structured Output](docs/structured-output.md)
- Media input: images/audio/video + documents (policies + fallbacks) → [Media Handling](docs/media-handling-system.md) and [Vision Capabilities](docs/vision-capabilities.md)
- Capability plugins (optional): deterministic `llm.voice/llm.audio/llm.vision/llm.music` surfaces and shared provider/model discovery → [Capabilities](docs/capabilities.md)
- Glyph visual-text compression: scale long-context document analysis via VLMs → [Glyph Visual-Text Compression](docs/glyphs.md)
- Embeddings and semantic search → [Embeddings](docs/embeddings.md)
- Observability: global event bus + interaction traces → [Architecture](docs/architecture.md), [API Reference (Events)](docs/api-reference.md#eventtype), [Interaction Tracing](docs/interaction-tracing.md)
- MCP (Model Context Protocol): discover tools from MCP servers (HTTP/stdio) → [MCP](docs/mcp.md)
- Email: one IMAP/SMTP account (password or OAuth2; servers found from the address), encrypted credentials, recipient policy, send limits, Read only or Read and write access, and email tools → [Email](docs/email.md)
- OpenAI-compatible server: one `/v1` gateway for chat + optional `/v1/images/*` and `/v1/audio/*` endpoints → [Server](docs/server.md)

## Tool calling (passthrough by default)

By default (`execute_tools=False`), AbstractCore:
- returns clean assistant text in `response.content`
- returns structured tool calls in `response.tool_calls` (host/runtime executes them)

```python
from abstractcore import create_llm, tool

@tool
def get_weather(city: str) -> str:
    return f"{city}: 22°C and sunny"

llm = create_llm("openai", model="gpt-4o-mini")
resp = llm.generate("What's the weather in Paris? Use the tool.", tools=[get_weather])

print(resp.content)
print(resp.tool_calls)
```

If you need tool-call markup preserved/re-written in `content` for downstream parsers, pass
`tool_call_tags=...` (e.g. `"qwen3"`, `"llama3"`, `"xml"`). See [Tool Syntax Rewriting](docs/tool-syntax-rewriting.md).

## Structured output

```python
from pydantic import BaseModel
from abstractcore import create_llm

class Answer(BaseModel):
    title: str
    bullets: list[str]

llm = create_llm("openai", model="gpt-4o-mini")
answer = llm.generate("Summarize HTTP/3 in 3 bullets.", response_model=Answer)
print(answer.bullets)
```

## Media input (images/audio/video)

Media handling is part of the light install.

```python
from abstractcore import create_llm

llm = create_llm("anthropic", model="claude-haiku-4-5")
resp = llm.generate("Describe the image.", media=["./image.png"])
print(resp.content)
```

Notes:
- **Images**: use a vision-capable model, or configure **vision fallback** for text-only models (`abstractcore --config`; `abstractcore --set-vision-provider PROVIDER MODEL`).
- **Video**: `video_policy="auto"` (default) uses native video when supported, otherwise samples frames (requires `ffmpeg`/`ffprobe`) and routes them through image/vision handling (so you still need a vision-capable model or vision fallback configured).
- **Audio**: use an audio-capable model, or set `audio_policy="auto"`/`"speech_to_text"` for speech-to-text through AbstractVoice (part of the light install).
  `abstractvoice` installs its base plugin path on Python 3.9 without OmniVoice, torch, or torchaudio. Local voice engines and clone backends are part of explicit local aggregate profiles.

Configure defaults (optional):

```bash
abstractcore --status
abstractcore --set-vision-provider lmstudio qwen/qwen3-vl-4b
abstractcore --set-audio-strategy auto
abstractcore --set-video-strategy auto
```

See [Media Handling](docs/media-handling-system.md) and [Vision Capabilities](docs/vision-capabilities.md).

## Generated media output

Optional capability plugins can also generate media through the normal
`generate(...)` surface:

```python
# Image generation via abstractvision.
image = llm.generate("A red ceramic mug on a white table.", output="image")
png_bytes = image.outputs["image"][0].data

# Image edit: source plus optional reference/style media infers image-to-image.
edited = llm.generate(
    "Make the mug blue using the second image as a style reference.",
    media=[
        {"type": "image", "path": "mug.png", "role": "source"},
        {"type": "image", "path": "style.png", "role": "style"},
    ],
    output="image",
)

def progress(event):
    print("media progress", event)

# Image upscale via the AbstractVision plugin. Canonical q8 packages do not
# need runtime quantize; pass a local prepared folder as model when needed.
upscaled_direct = llm.vision.upscale_image(
    "mug.png",
    provider="mlx-gen",
    model="AbstractFramework/seedvr2-3b-8bit",
    scale="2x",
    on_progress=progress,
)

upscaled = llm.generate(
    media={"type": "image", "path": "mug.png", "role": "source"},
    on_progress=progress,
    output={
        "task": "image_upscale",
        "provider": "mlx-gen",
        "model": "AbstractFramework/seedvr2-3b-8bit",
        "scale": "2x",
    },
)
upscaled_png = upscaled.outputs["image"][0].data

# Text-to-video via abstractvision. The callback is forwarded to the plugin.
video = llm.generate(
    "A red fox walking through a snowy forest, cinematic.",
    on_progress=progress,
    output={
        "modality": "video",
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
mp4_bytes = video.outputs["video"][0].data

# Image-to-video uses image media plus task="image_to_video".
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

# TTS via abstractvoice.
speech = llm.generate(text="Hello from AbstractCore.", output="voice")
wav_bytes = speech.outputs["voice"][0].data

# Music via abstractmusic.
music = llm.generate(
    text="A short calm piano loop.",
    output={"modality": "music", "provider": "acemusic", "duration_s": 8, "format": "wav"},
)
music_wav = music.outputs["music"][0].data

# Voice clone/register: audio media + voice output returns a reusable voice id
# when the selected AbstractVoice backend supports local or remote cloning.
clone = llm.generate(text="Optional transcript.", media="reference.wav", output="voice")
voice_id = clone.resources["voice"][0].resource_id
```

Text-only `generate(...)` is unchanged. For advanced/provider-specific work,
the direct `llm.vision.*`, `llm.voice.*`, `llm.audio.*`, and `llm.music.*` facades remain
available. Configure `abstractvision` and `abstractvoice` backends first for
real generation; configure `abstractmusic` for music generation. A music request names its
backend (`provider="acestep15"`, any name the plugin registers) or its model, or the host sets
`music_backend`; nothing is chosen for you. Local music engines come with `abstractcore[apple]`
or `abstractcore[gpu]`; the remote ones are `elevenlabs-music` (`ELEVENLABS_API_KEY`) and
`acemusic` with `music_acemusic_base_url` pointing at a self-hosted ACE-Step API server.

Catalog helpers are available for UI/dropdown preflight:

```python
image_models = llm.vision.list_provider_models(task="text_to_image")
voices = llm.voice.voice_catalog()
tts_models = llm.voice.list_tts_models()
stt_models = llm.voice.list_stt_models()
music_models = llm.capabilities.list_models("music", task="text_to_music")
```

Voices are navigable by engine and by language, and you can create your own:

```python
french = llm.voice.list_voices(language="fr")      # native French voices first
piper = llm.voice.list_voices(provider="piper")    # one engine's voices
languages = llm.voice.list_languages(kind="tts")   # languages per engine, no model loaded
# Each record: voice_id (pass as voice=), name, kind (profile|clone), provider, model, languages, language

mira = llm.voice.design_voice("A calm, warm female voice in her thirties.", name="Mira")
wav = llm.voice.tts("Good morning.", voice=mira["voice_id"], one_shot=True)
llm.voice.rename_cloned_voice(mira["voice_id"], "Mira (narrator)")
llm.voice.delete_cloned_voice(mira["voice_id"])
```

`one_shot=True` synthesizes the whole text as one generation, so the take keeps one
voice from start to end (Qwen3-TTS voices, up to 1000 characters).

The HTTP server exposes equivalent discovery at
`/v1/vision/providers/`, `/v1/vision/models`, `/v1/audio/voices` (with `language`),
`/v1/audio/languages`, `/v1/audio/speech/models`, `/v1/audio/transcriptions/models`,
`/v1/voice/clone/providers` and `/v1/voice/clones`, plus `/v1/audio/music/providers`
and `/v1/audio/music/models`. Voices are created and managed with
`POST /v1/voice/clone`, `POST /v1/voice/design` and
`GET|PATCH|DELETE /v1/voice/clones/{voice_id}`; see [Server](docs/server.md).
Generated media HTTP routes include `/v1/images/generations`,
`/v1/images/edits`, `/v1/videos/generations`, `/v1/videos/edits`, and
async polling routes under `/v1/vision/jobs/images/*` and
`/v1/vision/jobs/videos/*`; image and video jobs include the latest backend
progress event when the selected backend reports it.
`/v1/models` remains focused on LLM and embedding provider models.
Use `capability_route` to filter those models by precise route-keyed support:
`/v1/models?capability_route=input.image,output.text`,
`/v1/models?capability_route=input.sound,output.text`,
`/v1/models?capability_route=input.music,output.text`, or
`/v1/models?capability_route=embedding.text`. Generated-media provider
readiness and download/setup status remain on the capability plugin catalog
routes, not in `/v1/models`.

## HTTP server (OpenAI-compatible gateway)

```bash
pip install abstractcore                  # the server is part of the light install
abstractcore serve                        # 127.0.0.1:8000; prints a one-time console link
export ABSTRACTCORE_AUTH_TOKEN="$(abstractcore serve --print-token)"
```

On your own machine the server creates its bearer token on first run; on a network, set
`ABSTRACTCORE_AUTH_TOKEN` yourself and pass `--host 0.0.0.0`. See
[First run](docs/server.md#first-run-on-your-machine).

Use any OpenAI-compatible client, and route to any provider/model via `model="provider/model"`:

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["ABSTRACTCORE_AUTH_TOKEN"])
resp = client.chat.completions.create(
    model="ollama/qwen3:4b",
    messages=[{"role": "user", "content": "Hello from the gateway!"}],
)
print(resp.choices[0].message.content)
```

See [Server](docs/server.md).

The server also serves a web console at `/console` (open the link `abstractcore serve` prints):
see what this machine can run, browse and download models with fit badges, delete weights, and install engines such as
Ollama with one confirmation. Every action shows its CLI equivalent. See [Web Console](docs/console.md).

Single-model `/v1` endpoint (one provider/model per worker): see [Endpoint](docs/endpoint.md) (`abstractcore-endpoint`).

## CLI (optional)

Interactive chat:

```bash
abstractcore-chat --provider openai --model gpt-4o-mini
abstractcore-chat --provider lmstudio --model qwen/qwen3-4b-2507 --base-url http://localhost:1234/v1
abstractcore-chat --provider openrouter --model openai/gpt-4o-mini
```

Token limits:
- startup: `abstractcore-chat --max-tokens 8192 --max-output-tokens 1024 ...`
- in-REPL: `/max-tokens 8192` and `/max-output-tokens 1024`

Local models and engines (see [Local Models](docs/models.md) and [Local Engines](docs/engines.md)):

```bash
abstractcore host profile                        # accelerator, memory ceiling, free disk
abstractcore models catalog --fits               # downloadable models that fit this machine
abstractcore models download ollama qwen3:8b
abstractcore models list                         # installed models per engine, with sizes
abstractcore models verify qwen3:8b --provider ollama   # load it once and check the answer
abstractcore models delete ollama qwen3:8b --yes
abstractcore engines status --probe              # Ollama / LM Studio / MLX / llama.cpp / ...
abstractcore engines install ollama --dry-run    # the exact install command
```

Email (see [Email](docs/email.md)):

```bash
abstractcore email connect --address me@example.com --password <value>   # servers found from the address
abstractcore email test
abstractcore email status
```

## Built-in CLI apps

AbstractCore also ships with ready-to-use CLI apps:
- `summarizer`, `extractor`, `judge`, `intent`, `deepsearch` (see [docs/apps/](docs/apps/))

## Documentation map

Start here:
- [Docs Index](docs/README.md) — navigation for all docs
- [Installation](docs/installation.md) — the three install settings: light, `apple`, `gpu`
- [Prerequisites](docs/prerequisites.md) — provider setup (keys, local servers, hardware notes)
- [Getting Started](docs/getting-started.md) — first call + core concepts
- [FAQ](docs/faq.md) — common questions and setup gotchas
- [Examples](docs/examples.md) — end-to-end patterns and recipes
- [Framework Comparison](docs/comparison.md) — where AbstractCore and AbstractFramework fit next to LiteLLM, LangChain, LangGraph, and LlamaIndex
- [Troubleshooting](docs/troubleshooting.md) — common failures and fixes

Core features:

- [Native MLX Runtime](docs/native-mlx-runtime.md) — in-process Qwen3.8 inference, vision, selectable MTP depth, concurrent requests and RAM/SSD prefix reuse; [M5 Max measurements](docs/native-mlx-benchmarks.md)
- [Stopping a Generation](docs/generation-cancel.md) — `cancel_event=` per provider, `GenerationCancelledError`, safe eject and reload
- [Tool Calling](docs/tool-calling.md) — universal tools across providers (native + prompted)
- [Tool Syntax Rewriting](docs/tool-syntax-rewriting.md) — rewrite tool-call syntax for different runtimes/clients
- [Structured Output](docs/structured-output.md) — schema enforcement + retry strategies
- [Media Handling](docs/media-handling-system.md) — images/audio/video + documents (policies + fallbacks)
- [Vision Capabilities](docs/vision-capabilities.md) — image/video input, vision fallback, and how this differs from generative vision
- [Glyph Visual-Text Compression](docs/glyphs.md) — compress long documents into images for VLMs
- [Generation Parameters](docs/generation-parameters.md) — unified parameter vocabulary, default hierarchy, caller overrides, and provider quirks
- [Session Management](docs/session.md) — conversation history, persistence, and compaction
- [Embeddings](docs/embeddings.md) — embeddings API and RAG building blocks
- [Local Models](docs/models.md) — model catalog with fit verdicts, installed models, download and delete
- [Recommended Models](docs/recommended-models.md) — the recommended model for text, vision, speech, image, video and music on every kind of machine (`abstractcore models recommendations`)
- [Local Engines](docs/engines.md) — engine detection and one-command installs
- [Async Guide](docs/async-guide.md) — async patterns, concurrency, best practices
- [Centralized Config](docs/centralized-config.md) — `~/.abstractcore/config/abstractcore.json` + CLI config commands
- [Capabilities](docs/capabilities.md) — supported features and current limitations
- [Interaction Tracing](docs/interaction-tracing.md) — inspect prompts/responses/usage for observability
- [MCP](docs/mcp.md) — consume MCP tool servers (HTTP/stdio) as tool sources
- [Email](docs/email.md) — connect a mailbox, recipient policy, send limits, email tools and the `abstractcore.comms.email` library

Reference and internals:
- [Architecture](docs/architecture.md) — system overview + event system
- [API (Python)](docs/api.md) — how to use the public API
- [API Reference](docs/api-reference.md) — Python API (including events)
- [Server](docs/server.md) — OpenAI-compatible gateway with tool/media support
- [Web Console](docs/console.md) — `/console`: models, engines and providers in the browser; embeddable screens
- [Terminal Console](docs/console-tui.md) — `abstractcore-console`: the same Models and Engines screens in a terminal
- [CLI Guide](docs/acore-cli.md) — interactive `abstractcore-chat` walkthrough

Project:
- [Changelog](CHANGELOG.md) — version history and upgrade notes
- [Contributing](CONTRIBUTING.md) — dev setup and contribution guidelines
- [Security](SECURITY.md) — responsible vulnerability reporting
- [Acknowledgements](ACKNOWLEDGEMENTS.md) — upstream projects and communities

## License

MIT
