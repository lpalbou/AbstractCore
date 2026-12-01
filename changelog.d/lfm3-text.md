### Added

- **LFM3-1.7B runs on MLX and GGUF** (`providers/mlx_provider.py`, `providers/huggingface_provider.py`,
  `assets/`). `create_llm("mlx", model="LiquidAI/LFM3-1.7B-MLX-4bit")` loads it through mlx-vlm, because no
  mlx-lm release has this architecture yet. The lane is chosen from the checkpoint's `config.json` `model_type`
  (never its name), only for a type the registry declares verified there (`mlx_vlm_model_types` in
  `architecture_formats.json`: `lfm3`, from mlx-vlm 0.7.12), and it moves back to mlx-lm by itself once mlx-lm
  ships the module. Any other type mlx-lm lacks keeps mlx-lm's own error. With mlx-vlm missing or older than the
  declared version (0.7.11 has the module but leaks the reasoning into the answer), the load says which version it
  needs, which one is installed and what to install. The GGUF (`LiquidAI/LFM3-1.7B-GGUF:Q4_K_M` on the
  `huggingface` provider) needs llama-cpp-python 0.3.38 or newer; with an older one the load stops at once and
  says which release can load it. Chat, streaming, stopping, two tool calls in one reply, structured output,
  thinking on and off, long documents and multi-turn sessions with prompt-cache reuse were checked on real
  weights on both.

### Changed

- **Attachments that cannot reach the model are refused instead of being dropped or replaced** (all providers,
  `media/`, `providers/base.py`). Callers must now catch `UnsupportedFeatureError` (HTTP 400 through
  AbstractCore's server) where they used to get a text-only answer, and act on its message, which names the model,
  the route, each attachment and what to do next:
  - a picture, recording or document that could not be encoded: several providers logged a warning and sent the
    text alone (the OpenAI-compatible provider for LM Studio and others, Anthropic, Ollama, the transformers text
    lane), and the GGUF lane wrote image markers with no picture behind them (it loads no vision projector: send
    images through the MLX, LM Studio or Ollama provider);
  - a file that cannot be read (`media/auto_handler.py`): a corrupt PDF or DOCX, or one whose reader is not
    installed, reached every model as `[Document: name]`, and a binary file of a type with no reader (`.zip`,
    `.bin`, `.doc`) as its raw bytes. The reader's own error now comes back with the file's name and kind (attach
    a valid copy, or a text or PDF version);
  - a voice note on a route with no audio transport (Ollama, LM Studio, the GGUF lane, the MLX native lane): with
    `audio_policy="auto"` the configured speech-to-text (`input.voice`) now serves it, also for a model the
    registry says hears; without one the error names `input.voice` and `audio_policy="speech_to_text"`.
  MLX keeps reporting what it could not carry in `media_dropped`. Ollama now sends an attachment on a plain prompt
  too (it used the route that ignores attachments), and an Ollama or LM Studio vision model given a picture and a
  document receives both (the document's text in the message).
- **Through AbstractCore's server a refused request is the caller's error, never a server fault**
  (`server/app.py`): a plain request gets HTTP 400 with `type` `invalid_request_error` and code
  `unsupported_feature`, where it used to get a 500 that remote clients retried; in process the error keeps its type
  (`providers/base.py` wrapped it into a `ProviderAPIError`, which was retried). A streamed request opens at once as
  before (the model is called on the stream's own thread, where a busy shared model is waited for); its refusal
  arrives as the stream's error event, typed `invalid_request_error` with the code `unsupported_feature` (an invalid
  request: `invalid_request_error` / `invalid_request`; any other error keeps the `server_error` event).
  AbstractCore's own OpenAI-compatible provider raises `UnsupportedFeatureError`, not retried, for that event as for
  the 400 (and `InvalidRequestError` for the invalid-request event); another server's events are read as before.
- **A request stopped while it waited for a busy shared Hugging Face model never starts its generation**
  (`providers/huggingface_provider.py`), streamed or not: when an instance serves another run (a host pool, the
  server lending a resident model), a caller that stopped in the meantime (its cancel event set, e.g. a client that
  left) gets `GenerationCancelledError` instead of a generation started once the model is free.
- **The `abstractcore[apple]` setting needs mlx-vlm 0.7.12 or newer** (still below 0.8.0): the first release
  that loads LFM3 without leaking its reasoning into the answer. It brings mlx 0.32.4 and transformers 5.14 or
  newer with it.
- **LFM3 registry entries follow the model's own files.** LFM3-1.7B uses the card's sampling (temperature 0.1,
  top_k 50, repetition penalty 1.1), allows several tool calls per reply, and switches thinking off with the
  template's own `<think></think>` (it was Qwen's `<think>\n\n</think>\n\n`, which the model was not trained on).
  Thinking control is now declared per model, not for the whole LFM3 family (the Audio model has no switch; Omni's is off by default). The
  download catalog gives the real sizes, and the memory estimate counts only the 6 full-attention layers
  (12,288 bytes per token).
- **The LFM3-1.7B GGUF gets its template's own tool block** (`providers/huggingface_provider.py`). The tools reach the
  model exactly as its template writes them (`<tools>` JSON lines) instead of AbstractCore's prompted instructions,
  as the MLX provider already did, and tool results (`tool` turns) stay on the lane that honours `thinking="off"`.
  This is opt-in per model in the registry (`gguf_template_tools` in `model_capabilities.json`, today
  LFM3-1.7B only, the model it was run on); every other GGUF keeps the 2.41.0 behaviour. For LFM3 the GGUF context is built with flash attention and
  a window-sized sliding-attention cache (at 32K tokens: 320 MiB of cache and 880 MiB of compute buffer less).
  The model's chat template is compiled once, not at every render (about 24 ms per render for LFM3's template).
- **The GGUF lane applies the model card's `top_k` and repetition penalty on every request**, not only on
  prompt-cached ones; the MLX lane applies the card's repetition penalty when it runs through mlx-vlm.

### Fixed

- **A JSON answer is not a tool call** (`tools/parser.py`, `providers/base.py`, `providers/streaming.py`). A
  structured answer such as `{"name": "Maria Lopez", "age": 34}` was read as a call to a tool named "Maria
  Lopez" and reported as an unavailable tool. A call written as a JSON object, fenced or not, now counts only when
  it names one of the request's tools, for every model, streamed or not (`parse_tool_calls(..., tool_names=)`;
  without `tool_names` the parser reads any name, as before). Where a bare JSON object is the declared call syntax
  (JSON-format families such as Mistral, and unknown models), an object with a call's shape (`name` plus
  `arguments`) naming no offered tool is still reported as a call to an unavailable tool. A streamed reply produces
  tool calls only when the request offered tools (GPT-OSS Harmony included). A fenced JSON call on a JSON-format
  model is one call, not two.
- **Structured output on an MLX model served through mlx-vlm generates once** (`structured/handler.py`). Outlines
  constrains only the mlx-lm lane; on the mlx-vlm lane (LFM3, Qwen4-Exp, MTP checkpoints, batching) the "native"
  attempt was an unconstrained generation without the schema, so every request ran twice. It now goes straight to
  the prompted lane, which gives the model the schema. An explicit `structured_output_method="native_outlines"`
  there is refused, as before, instead of turning into prompted output in silence.
- **GGUF structured output generates once.** The schema was sent in the OpenAI `json_schema` shape, which
  llama-cpp-python ignores, so the "native" attempt was unconstrained and a request could run twice; it is now
  sent as `{"type": "json_object", "schema": ...}`, from which llama.cpp builds a grammar. For a GGUF whose
  template opens a thinking block in the generation prompt (LFM3), the grammar would put the JSON inside that
  block, so those models take the prompted lane directly: one generation, and like any other request it honours
  `thinking="off"` (LFM3-1.7B: 0.4 s instead of 3.4-5.4 s with its default reasoning).
- **Thinking switched off no longer leaves a stray `</think>` in LFM3's streamed answer.** LFM3-1.7B and LFM3-VL
  (registry `thinking_off_leaks_close_tag`) sometimes reason in the answer and then close a block they were never
  given; that one closing tag is removed from the stream and counted in `metadata["thinking_stray_close_tags"]`.
  Every other model's answer keeps every character. Without streaming, the text before that tag is reported as
  reasoning.
- **GGUF streams its first words at once** (`providers/huggingface_provider.py`). The lane that serves
  prompt-cached and thinking-controlled requests held its text back until 160 characters were decoded (measured on
  LFM3-1.7B: first text after 0.39 s, now 0.015-0.045 s).
