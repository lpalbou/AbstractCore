# 1370 — A music backend registered by a plugin cannot be chosen per request, and a short name falls back in silence

> Package: abstractcore (capabilities: music selectors, registry, materializer), abstractmusic (the backend that exposed it)
> Type: bug
> Created: 2026-12-02
> Priority: normal
> Labels: music, capabilities, plugins, silent-fallback, not-started

## Summary

AbstractCore keeps its own fixed list of the music backends a request may name. A music backend that the
AbstractMusic plugin registers, and that AbstractCore therefore lists as installed and usable, cannot be chosen
by a request unless its name is in that list. And when a host is given a backend by its short name on the one
path that accepts unknown names, the name does not match any registered backend and the request goes, with no
error, to whichever backend has the highest priority, which can be a remote provider. Reported on 2026-12-02 by
the session adding MiniMax-Music3 to AbstractMusic (0.1.18 on its `main`, not yet on PyPI); the two code facts
below were re-read in AbstractCore the same day. Nothing is changed by this item.

## Why

Two rulings of the operator bind here. AbstractCore is an abstraction over AI capabilities: "we are an
integration and abstract layer, we don't marry with anyone" (a plugin must be able to add a backend without an
AbstractCore release). And no defensive layer may hide a cause: a request that names a backend and silently
reaches another one is exactly that, and here the other one can be a paid remote service while the person
asked for a local model.

An AbstractMusic release with the new backend is otherwise discoverable but not selectable per request, so the
order of releases depends on this item: either AbstractCore changes first, or the AbstractMusic release notes
say that the backend can only be chosen as a host's preferred music backend, by its full name.

## Current code reality (audited 2026-12-02, abstractcore `origin/main` f5cf410f = 2.41.0)

- **The fixed list.** `abstractcore/capabilities/music_selectors.py:16-23`: `MUSIC_BACKEND_IDS` holds six ids, each
  with the `abstractmusic:` prefix (`acemusic`, `elevenlabs-music`, `acestep`, `stable-audio`, `stable-audio-3`,
  `diffusers`); `MUSIC_BACKEND_NAMES` (`:25`) is the same six without the prefix.
  `resolve_music_backend_id` (`:34-47`) returns a name only if it is in that list, unless the caller passes
  `allow_unknown=True`, in which case it returns the text as given, without adding the `abstractmusic:` prefix
  to a short name.
- **Per request: refused.** `abstractcore/capabilities/registry.py:1948` resolves a request's `provider` without
  `allow_unknown`; the music session measured `registry.music.generate(prompt, provider="minimax-music3")` and
  the full id raising `CapabilityUnavailableError: Unknown music backend selector`. The server's audio endpoints
  import the same resolver (`abstractcore/server/audio_endpoints.py:913`).
- **Per host, full name: works.** `abstractcore/core/interface.py:158-160` resolves a host's `music_backend`
  with `allow_unknown=True`. Measured by the music session with the registry constructor
  (`preferred_backends={"music": "abstractmusic:minimax-music3"}`): the backend is selected and its own limits
  apply (an over-long duration is refused by the backend).
- **Per host, short name: silent fallback.** With `allow_unknown=True` the short name `minimax-music3` comes
  back unprefixed. `CapabilityRegistry._select_backend_id` (`registry.py:658-680`) uses a preferred backend only
  if it is among the registered ids; otherwise it takes the highest-priority registered backend and says
  nothing. The music session measured this for the registry constructor (the request went to
  `abstractmusic:acemusic`, a remote provider) and read it for `create_llm(..., music_backend="minimax-music3")`.
- **Downloads and engines do not know the backend.** `abstractcore/config/model_materializer.py:1163-1168`
  (`_music_backend`) uses the same fixed list, and `:1152` names the remote backends; there is no probe or
  download entry for a new local backend. The music session reports the same for `abstractcore/config/route_engines.py` and
  `abstractcore/config/capability_defaults.py` (not re-read here). For MiniMax-Music3 the download is 28.6 GB, the plugin never
  starts it by itself, and its repository is downloaded only in part by design, so a generic "repository fully
  cached" check would call it incomplete.
- **The registry already knows what is registered.** Discovery through AbstractCore lists the new backend as
  installed, cached and usable (`registry.music.available_providers()`, `list_models()`, `provider_details()`,
  measured by the music session).

Reproduction scripts, in the AbstractMusic repository (discovery and routing only, they load no model):
`untracked/minimax-music3/lead/core/probe_core.py` and `probe_preferred.py`.

## Scope

### In scope

- A request's music backend resolved against the backends the plugins have registered, by full id or by short
  name, the fixed list kept at most as a fallback for when no plugin is loaded.
- A named backend that is not registered is refused by name, on every path (per request and per host): no
  fallback to another backend.
- The materializer's music table and the engine judgement able to describe a backend the plugin declares: what
  to probe, that a download happens only on an explicit request, which tool fetches it, and the plugin's own
  `provider_details` as the authority on whether a partly downloaded repository is usable.
- The same question asked once for the other capability families that keep a fixed list of backends (voice,
  vision): are they open to the same two defects.

### Out of scope

- Any change to AbstractMusic or to the MiniMax-Music3 backend itself.
- Starting a 28.6 GB download from AbstractCore without an explicit request.
- The open AbstractCore pull request #58 (LFM3-1.7B): this item is a separate change.

## Acceptance criteria

- [ ] A music backend registered by a plugin and absent from AbstractCore's fixed list is selected by
      `provider=` on a request, by its full id and by its short name.
- [ ] A host or a request that names a music backend which is not registered gets an error naming that backend
      and the registered ones; a test shows the request never reaches another backend.
- [ ] The model browser and the materializer list the new backend with the truth about its files (usable when
      the plugin says so), and never start its download unasked.
- [ ] The check for the same two defects in the other capability families is written down, with a follow-up
      item for each family that has them.

## Receipts

- Operator to the AbstractMusic session, 2026-12-02, as relayed by that session: "we must NEVER do a silent
  fallback and unless i explicitly authorize it, there should be none. if i ask to generate a music with minimax,
  i want it to be generate by it or fail if there is an issue." On that word the AbstractMusic session is
  preparing a patch against AbstractCore `origin/main` (to be at AbstractMusic,
  `untracked/minimax-music3/lead/core/abstractcore-music-backend-selection.patch`); how it is
  applied (after pull request #58, or on a branch) is the operator's decision.
- State of that patch as reported by the AbstractMusic session later the same day (not read or run here; not
  yet adversarially reviewed; no real model was run): one patch file at the path above, against `f5cf410f`, with
  tests, a changelog fragment and the docs. It is wider than this item: a stated backend preference that selects
  nothing raises for EVERY capability (voice, audio, vision, music, scene3d, camera), naming the preference, its
  source and the registered ids; music and scene3d selectors resolve against the registered backends. Two things
  to check before it is applied: it touches `abstractcore/server/audio_endpoints.py` and two import lines of `abstractcore/server/app.py`,
  which pull request #58 also changes; and AbstractRuntime's discovery, which reads the backend preferences from
  its settings, will then raise on a misspelled value where it used another backend. The same session lists six
  other silent substitutions in the capability routing that the patch does NOT fix (discovery filters dropped
  when a plugin method lacks the parameter; the voice catalog dropping `provider` and `model`; a failed request
  core answered from an unpinned registry; path against body precedence in the speech, transcription and scene3d
  routes; a setting overridden by a configured route with only a log line): each needs its own item once read
  in the code.

- Cross-session message from the AbstractMusic session, 2026-12-02 (finding, then the corrected facts: selectable
  per host instance with the full backend id, not selectable per request; the short name falls back in silence).
- `abstractcore/capabilities/music_selectors.py:16-47`, `abstractcore/capabilities/registry.py:658-680` and
  `:1948`, `abstractcore/core/interface.py:158-160`, `abstractcore/config/model_materializer.py:1152-1168`
  (re-read 2026-12-02 at `f5cf410f`).
- Filed first in the root repository's backlog on 2026-12-02 and moved here, with its number and file name, the
  same day, on the owner's word that each package keeps its own backlog.
