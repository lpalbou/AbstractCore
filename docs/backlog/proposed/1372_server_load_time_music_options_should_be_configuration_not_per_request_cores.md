# 1372 — The server's load-time music options are chosen per request and multiply capabilities

> Type: bug
> Created: 2026-12-03
> Priority: normal
> Labels: server, music, capabilities, memory
> Links: `abstractcore/server/audio_endpoints.py` (`_music_capability_core_for_request`, `_REQUEST_CORES`, `_music_caller_key_config`)

## Summary

`POST /v1/audio/music` accepts load-time options in the request body (`device`, `torch_dtype`, `pipeline_class`,
`revision`, `text_planner`). Each distinct combination builds its own capability host, and so its own backend: six
requests with six `revision` values built six capabilities (measured by the review's `r02_server.py`). The cache of
those hosts keeps four and drops the oldest, but dropping one does not unload its backend: the weights stay in memory
until garbage collection, which a loaded model does not reliably reach. A request that brings its own provider key
(`X-AbstractCore-Provider-API-Key`) with nothing named also gets a new host, never cached (it holds the key), so the
local default backend is built again for every such request.

This existed in 2.41.0 in a wider form: `git show f5cf410f:abstractcore/server/audio_endpoints.py` builds a new
capability host for EVERY request that set any override (a backend, a model, `duration_s`, `num_inference_steps`,
`guidance_scale`, `text_planner_mode`, the load-time options, or a caller key), with no cache at all. The 2.42.0 work
narrowed it to the load-time options and the caller key, and reuses a host per configuration.

## Decision

Proposed (the reviewer's): load-time options are SERVER configuration, not request fields. Delete `_REQUEST_CORES`;
refuse those fields in a request (400, `request_refused`, naming the server setting to use), or accept only values
equal to the server's configuration. For a caller key, hand the key to the selected remote backend per request
without building a host (the local default backend never needs it), so no backend is rebuilt per request.

## Success criteria

- N requests with N different load-time values build no capability beyond the server's own.
- A request with a caller key and nothing named reuses the server's local default backend.
- A remote backend still sees only the caller's key when one is sent.
