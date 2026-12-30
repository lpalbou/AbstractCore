//! Headless UI tests: the REAL interface driven through AbstractTUI's
//! capture harness — same pipeline as production, no pty, no network,
//! and no real config file (fixtures are applied to the store between
//! frames exactly as the worker's posted closures would).

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use abstracttui::app::Driver;
use abstracttui::prelude::*;
use abstracttui::testing::CaptureTerm;
use serde_json::{json, Value};

use abstractcore_console::config::{self, ConfigPath, FileState, PathSource};
use abstractcore_console::screens::{Access, ScreensCtx, ScreensOptions, ScreensStore};
use abstractcore_console::store::{
    AvailabilityData, ConfigMirror, Loadable, ProfilesData, RoutesData, Store,
};
use abstractcore_console::ui::{self, Ctx, UiState};
use abstractcore_console::worker::Cmd;

struct Harness {
    app: App,
    term: CaptureTerm,
    driver: Driver,
    store: Store,
    ui: UiState,
    rx: mpsc::Receiver<Cmd>,
    /// The Models/Engines backend: contract fixtures + a call log.
    mock: Arc<MockTransport>,
    screens: ScreensStore,
    /// URLs the `o` verb asked to open (never a real browser in tests).
    opened: Rc<RefCell<Vec<String>>>,
    /// When set, the opener answers `OpenError::NoDisplay` (an SSH or
    /// headless machine) and records nothing.
    no_display: Rc<std::cell::Cell<bool>>,
}

fn harness() -> Harness {
    harness_sized(Size::new(110, 34))
}

fn harness_sized(size: Size) -> Harness {
    harness_with(size, MockTransport::default())
}

/// A harness whose Models/Engines backend implements every optional
/// verb (the gateway's shape).
fn harness_full() -> Harness {
    harness_with(
        Size::new(120, 40),
        MockTransport {
            caps: abstractcore_console::transport::TransportCaps::ALL,
            ..MockTransport::default()
        },
    )
}

fn harness_with(size: Size, mock: MockTransport) -> Harness {
    abstracttui::app::set_theme_by_id("abstract-dark");
    let mut app = App::new(size);
    let overlays = app.overlays();
    let quitter = app.quitter();
    let (tx, rx) = mpsc::channel::<Cmd>();
    let store_slot: Rc<RefCell<Option<Store>>> = Rc::new(RefCell::new(None));
    let store_out = store_slot.clone();
    let ui_slot: Rc<RefCell<Option<UiState>>> = Rc::new(RefCell::new(None));
    let ui_out = ui_slot.clone();
    let mock = Arc::new(mock);
    let mock_mount = mock.clone();
    let screens_slot: Rc<RefCell<Option<ScreensStore>>> = Rc::new(RefCell::new(None));
    let screens_out = screens_slot.clone();
    let opened: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
    let opened_mount = opened.clone();
    let no_display: Rc<std::cell::Cell<bool>> = Rc::new(std::cell::Cell::new(false));
    let no_display_mount = no_display.clone();
    app.mount(move |cx| {
        let store = Store::create(cx);
        *store_out.borrow_mut() = Some(store);
        let ui_state = UiState::create(cx);
        *ui_out.borrow_mut() = Some(ui_state);
        let opened_rec = opened_mount.clone();
        let no_display_rec = no_display_mount.clone();
        // The core console's posture: the local operator (tests flip it
        // to ReadOnly through `h.screens.access`).
        let access = cx.signal(Access::Admin);
        let screens = ScreensCtx::new(
            cx,
            mock_mount.clone(),
            overlays.clone(),
            access,
            ScreensOptions {
                notice: Some(store.notice),
                // Fast polls: a job walks running → completed in a few
                // frames instead of seconds.
                poll_interval: Duration::from_millis(10),
                opener: Some(Rc::new(move |url: &str| {
                    if no_display_rec.get() {
                        return Err(abstractcore_console::OpenError::NoDisplay {
                            why: "this is an SSH session".into(),
                        });
                    }
                    opened_rec.borrow_mut().push(url.to_string());
                    Ok(())
                })),
                ..ScreensOptions::default()
            },
        );
        *screens_out.borrow_mut() = Some(screens.store);
        let ctx = Ctx {
            tx: tx.clone(),
            overlays: overlays.clone(),
            quitter: quitter.clone(),
            store,
            ui: ui_state,
            modal: Rc::new(RefCell::new(None)),
            screens,
        };
        ui::root(cx, ctx)
    })
    .expect("mount");
    let mut term = CaptureTerm::new(size);
    let cfg = RunConfig {
        probe: false,
        // Fixed capabilities: the host's TERM must not steer assertions.
        caps: Some(abstracttui::term::Capabilities::with(|c| {
            c.truecolor = true;
            c.colors_256 = true;
            c.unicode_ok = true;
        })),
        // Production posture (lib.rs) — the harness drives the SAME
        // pipeline, so the hover-ink mouse mode must not differ.
        hover_ink: true,
        // The one deliberate divergence: the host-clipboard fallback
        // spawns pbcopy/wl-copy/xclip synchronously. A test suite must
        // never overwrite the clipboard of whoever runs it — the exact
        // bug abstracttui 0.3.0 fixed in its OWN suite, and the reason
        // the flag exists.
        platform_clipboard: false,
        ..RunConfig::default()
    };
    let driver = Driver::new(&mut app, &mut term, cfg).expect("driver");
    let store = store_slot.borrow().expect("store created");
    let ui = ui_slot.borrow().expect("ui state created");
    let screens = screens_slot.borrow().expect("screens created");
    Harness {
        app,
        term,
        driver,
        store,
        ui,
        rx,
        mock,
        screens,
        opened,
        no_display,
    }
}

impl Harness {
    fn turn(&mut self) -> String {
        self.driver
            .turn(&mut self.app, &mut self.term)
            .expect("turn");
        self.term.screen().to_text()
    }

    /// One turn = one render pass; an effect triggered by a signal
    /// write runs on the NEXT pass — `turns(n)` is the effect-depth of
    /// the change under test, not magic.
    fn turns(&mut self, n: usize) -> String {
        let mut last = String::new();
        for _ in 0..n {
            last = self.turn();
        }
        last
    }

    /// Freeze the reactive loop clock (`after`/`interval`/animations)
    /// at its current reading: engine time stops for the UI, and the
    /// returned cell is the ONLY clock — set it forward to make a
    /// timer due. Worker threads and input parsing keep real time.
    /// This is the door the engine built for timer tests
    /// (`Driver::set_clock`): a test that races a real debounce
    /// against real typing flakes whenever the suite's parallel load
    /// stretches its turns past the debounce.
    fn freeze_clock(&mut self) -> std::rc::Rc<std::cell::Cell<Duration>> {
        let base = std::time::Instant::now();
        let offset = std::rc::Rc::new(std::cell::Cell::new(Duration::ZERO));
        let o = offset.clone();
        self.driver.set_clock(move || base + o.get());
        offset
    }

    fn key(&mut self, bytes: &[u8]) {
        self.term.push_input(bytes);
    }

    fn type_text(&mut self, text: &str) {
        self.term.push_input(text.as_bytes());
    }

    fn press_escape(&mut self) {
        // Bare-ESC disambiguation: byte arrives, ~30ms deadline, then
        // the parser resolves it as a lone Escape.
        self.term.push_input(&[0x1b]);
        self.turn();
        std::thread::sleep(std::time::Duration::from_millis(45));
        self.turn();
    }

    /// Drain EVERY queued worker command — negative asserts must
    /// assert emptiness, not absence-of-match.
    fn drain_cmds(&mut self) -> Vec<Cmd> {
        let mut out = Vec::new();
        while let Ok(c) = self.rx.try_recv() {
            out.push(c);
        }
        out
    }

    fn load_fixtures(&mut self) {
        self.store
            .cfg
            .set(Loadable::Ready(mirror_of(config_fixture_value())));
        self.store
            .routes
            .set(Loadable::Ready(RoutesData::from_value(&routes_fixture())));
        self.store
            .profiles
            .set(Loadable::Ready(ProfilesData::from_value(
                &profiles_fixture(),
            )));
        self.store
            .availability
            .set(Loadable::Ready(AvailabilityData::from_value(
                &availability_fixture(),
            )));
        self.turns(2);
    }

    fn goto_screen(&mut self, n: usize) -> String {
        self.ui.screen.set(n);
        self.turns(3)
    }

    /// Select a route row BY KEY, so a test never hardcodes a grid index
    /// that reordering or a new route would silently shift.
    fn select_route(&mut self, key: &str) -> String {
        let idx = self
            .store
            .routes
            .with_untracked(|d| {
                d.ready()
                    .and_then(|d| d.rows.iter().position(|r| r.key == key))
            })
            .unwrap_or_else(|| panic!("route {key} is not in the fixture grid"));
        self.ui.route_sel.set(idx);
        self.turns(2)
    }
}

fn test_path() -> ConfigPath {
    ConfigPath {
        path: "/tmp/console-test/abstractcore.json".into(),
        source: PathSource::Default,
    }
}

fn mirror_of(raw: Value) -> ConfigMirror {
    ConfigMirror {
        path: test_path(),
        state: FileState::Ready(config::fold(&raw, 4321, None, Some(0o600))),
        loaded_at: "12:00:00Z".into(),
    }
}

/// Heavy, shape-faithful config: every section present (Python's save
/// writes all of them), several set values, two broken fields, one
/// secret, one unknown section, one unknown key.
fn config_fixture_value() -> Value {
    json!({
        "audio_strategy_explicit": false,
        "vision": {"strategy": "disabled", "caption_provider": null,
                   "caption_model": null, "fallback_chain": [], "local_models_path": null},
        "audio": {"strategy": "auto", "stt_backend_id": null, "stt_language": null,
                  "caption_provider": null, "caption_model": null, "fallback_chain": []},
        "video": {"strategy": "auto", "max_frames": "three", "max_frames_native": 8,
                  "frame_format": "jpg", "sampling_strategy": "uniform",
                  "max_frame_side": 1024, "max_video_size_bytes": null,
                  "brand_new_knob": true},
        "embeddings": {"provider": "lmstudio",
                       "model": "text-embedding-qwen3-embedding-0.6b", "base_url": null},
        "app_defaults": {
            "cli_provider": "huggingface", "cli_model": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
            "summarizer_provider": "huggingface", "summarizer_model": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
            "extractor_provider": "huggingface", "extractor_model": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
            "judge_provider": "huggingface", "judge_model": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
            "intent_provider": "huggingface", "intent_model": "unsloth/Qwen3-4B-Instruct-2507-GGUF"
        },
        "default_models": {"global_provider": "lmstudio",
                           "global_model": "qwen/qwen3.6-35b-a3b",
                           "chat_model": null, "code_model": null},
        "capability_defaults": {"version": 1, "routes": {
            "input.text": {"provider": "lmstudio", "model": "qwen3-0.6b",
                            "base_url": "http://localhost:1234/v1"},
            "output.voice": {"provider": "supertonic", "model": "supertonic-3",
                              "options": {"voice": "M2"}},
            "embedding.text": {"provider": "lmstudio",
                                "model": "text-embedding-qwen3-embedding-0.6b"}
        }},
        "provider_profiles": {"profiles": {
            "ovh-provider": {"id": "ovh-provider", "display_name": "OVH Provider",
                "description": "hosted", "provider_family": "openai-compatible",
                "base_url": "https://oai.example.net/v1",
                "api_key": "sk-live-topsecret-body", "api_key_env_var": "",
                "allowed_models": [], "enabled": true,
                "created_at": "2026-06-02T19:32:36Z", "updated_at": "2026-06-02T19:32:36Z"}
        }},
        "api_keys": {"openai": "sk-test-secret-abc", "anthropic": null,
                     "openrouter": null, "portkey": null, "openai_compatible": null,
                     "vllm": null, "google": null},
        "server": {"auth_token": "tok-super-secret", "allow_unauthenticated": true,
                   "base_url_allowlist": null, "url_fetch_allowlist": null,
                   "media_root": null, "allow_local_files": false,
                   "host": null, "port": 8000},
        "cache": {"default_cache_dir": "~/.cache/abstractcore",
                  "huggingface_cache_dir": "~/.cache/huggingface",
                  "local_models_cache_dir": "~/.abstractcore/models",
                  "glyph_cache_dir": "~/.abstractcore/glyph_cache"},
        "logging": {"console_level": "chatty", "file_level": "DEBUG",
                    "file_logging_enabled": false, "log_base_dir": null,
                    "verbatim_enabled": true, "console_json": false, "file_json": true},
        "streaming": {"cli_stream_default": false},
        "timeouts": {"default_timeout": 600.0, "tool_timeout": 600.0},
        "offline": {"offline_first": true, "allow_network": false,
                    "force_local_files_only": true},
        "maintenance": {"triage_llm_enabled": false,
                        "triage_llm_base_url": "http://localhost:1234",
                        "triage_llm_model": "qwen/qwen3-next-80b",
                        "triage_llm_temperature": 0.2, "triage_llm_max_tokens": 800,
                        "triage_llm_timeout_s": 30.0},
        "email": {"smtp_host": "", "smtp_port": 587, "smtp_username": "",
                  "smtp_password_env_var": "EMAIL_PASSWORD", "smtp_use_starttls": true,
                  "from_email": null, "reply_to": null, "imap_host": "",
                  "imap_port": 993, "imap_username": "",
                  "imap_password_env_var": "EMAIL_PASSWORD", "imap_folder": "INBOX"},
        "future_section": {"anything": 1}
    })
}

/// Shape-faithful to `abstractcore config defaults --json` (live probe
/// 2026-07-25), covering all 24 route keys with a realistic mix.
fn routes_fixture() -> Value {
    let mut routes = vec![
        json!({"key": "input.text", "kind": "input", "modality": "text",
               "label": "Text Input", "provider": "lmstudio", "model": "qwen3-0.6b",
               "base_url": "http://localhost:1234/v1", "configured": true,
               "source": "abstractcore.capability_defaults"}),
        json!({"key": "input.image", "kind": "input", "modality": "image",
               "label": "Image Input", "provider": "lmstudio", "model": "qwen3-0.6b",
               "configured": true, "covered_by": "input.text", "read_only": true,
               "source": "abstractcore.capability_defaults"}),
        json!({"key": "input.video", "kind": "input", "modality": "video",
               "label": "Video Input", "provider": "lmstudio", "model": "qwen3-0.6b",
               "configured": true, "covered_by": "input.text", "overrideable": true,
               "source": "abstractcore.capability_defaults"}),
        // The derived text-output row, in the LIVE shape: the CLI marks
        // it `derived_from` + `read_only` (manager.py:1138-1151), and
        // the console reads derived-ness from those fields — never from
        // a hardcoded key.
        json!({"key": "output.text", "kind": "output", "modality": "text",
               "label": "Text Output", "provider": "lmstudio", "model": "qwen3-0.6b",
               "configured": true, "read_only": true, "derived_from": "input.text",
               "source": "abstractcore.capability_defaults"}),
        json!({"key": "output.voice", "kind": "output", "modality": "voice",
               "label": "Voice Output", "provider": "supertonic", "model": "supertonic-3",
               "options": {"voice": "M2"}, "configured": true,
               "source": "abstractcore.capability_defaults"}),
        json!({"key": "embedding.text", "kind": "embedding", "modality": "text",
               "label": "Text Embeddings", "provider": "lmstudio",
               "model": "text-embedding-qwen3-embedding-0.6b", "configured": true,
               "source": "abstractcore.capability_defaults"}),
    ];
    for key in [
        "input.voice",
        "input.sound",
        "input.music",
        "input.scene3d",
        "output.image",
        "output.image.text_to_image",
        "output.image.image_to_image",
        "output.image.image_upscale",
        "output.video",
        "output.video.text_to_video",
        "output.video.image_to_video",
        "output.sound",
        "output.music",
        "output.scene3d",
        "output.scene3d.text_to_scene3d",
        "output.scene3d.image_to_scene3d",
        "embedding.image",
        "rerank.text",
    ] {
        let segs: Vec<&str> = key.split('.').collect();
        let mut row = json!({
            "key": key, "kind": segs[0], "modality": segs[1],
            "label": key, "configured": false, "source": "not_configured",
            "package_hint": "abstractvision or a vision-capable LLM"
        });
        // THE ROUTE HIERARCHY the payload actually carries
        // (`manager._decorate_route_hierarchy`): a task row names its
        // parent, a parent names its task rows. Without these the
        // fixture rendered four flat `output.image*` siblings — the very
        // shape that made an operator ask whether the parent was a
        // remnant. `covered_by_tasks` is absent here on purpose: this
        // fixture's task rows are unconfigured, so the parent IS the
        // missing setting and must still read "not configured".
        if segs.len() >= 3 {
            row["broad_key"] = json!(format!("{}.{}", segs[0], segs[1]));
        } else if ["output.image", "output.video", "output.scene3d"].contains(&key) {
            let tasks: Vec<String> = [
                "output.image.text_to_image",
                "output.image.image_to_image",
                "output.image.image_upscale",
                "output.video.text_to_video",
                "output.video.image_to_video",
                "output.scene3d.text_to_scene3d",
                "output.scene3d.image_to_scene3d",
            ]
            .iter()
            .filter(|t| t.starts_with(&format!("{key}.")))
            .map(|t| t.to_string())
            .collect();
            row["task_keys"] = json!(tasks);
        }
        routes.push(row);
    }
    json!({
        "ok": true, "authority": "abstractcore.local",
        "config_file": "/tmp/console-test/abstractcore.json",
        "writable": true, "errors": [], "routes": routes
    })
}

/// `abstractcore models status --json` for the fixture machine: the
/// text route's weights are MISSING (the recommended 4-bit build), the
/// voice route's are here, the embedding route's provider cannot be
/// consulted, and an unconfigured route reports `route not configured`
/// — which is not a missing download and must never be offered as one.
///
/// `input.text` IS configured, so `gaps` is empty even though the
/// recommended 4-bit build is absent: the operator routed text at a model
/// of their own and owes the starter kit nothing. That is the machine the
/// banner used to warn at on every visit.
fn availability_fixture() -> Value {
    json!({
        "ok": true,
        "routes": [
            {"key": "input.text", "provider": "lmstudio", "model": "qwen3-0.6b",
             "download_artifact": "qwen/qwen3.5-9b@4bit",
             "availability": {"provider": "lmstudio", "artifact": "qwen/qwen3.5-9b@4bit",
                              "status": "absent", "downloadable": true,
                              "evidence": "lms ls --json",
                              "instruction": "lms get qwen/qwen3.5-9b@4bit"}},
            {"key": "output.voice", "provider": "supertonic", "model": "supertonic-3",
             "availability": {"provider": "supertonic", "artifact": "supertonic-3",
                              "status": "installed", "downloadable": true,
                              "location": "/cache/supertonic-3"}},
            {"key": "embedding.text", "provider": "lmstudio",
             "model": "text-embedding-qwen3-embedding-0.6b",
             "availability": {"provider": "lmstudio",
                              "artifact": "text-embedding-qwen3-embedding-0.6b",
                              "status": "unknown", "downloadable": false,
                              "evidence": "no lms CLI, server unreachable",
                              "instruction": "Install LM Studio and enable its CLI"}},
            {"key": "output.image", "provider": "", "model": "",
             "availability": {"status": "unknown", "evidence": "route not configured"}}
        ],
        "recommended": {
            "total": 3, "installed": 2, "absent": 1, "unknown": 0,
            "would_download": [
                {"provider": "lmstudio", "artifact": "qwen/qwen3.5-9b@4bit", "route": "input.text"}
            ],
            "gaps": [], "routes_unanswered": 0
        }
    })
}

/// The same machine BEFORE anyone configured it: `input.text` has nothing
/// routed to it and the recommended build is not on disk. This is the one
/// shape the weights banner exists for.
fn availability_fixture_fresh_install() -> Value {
    json!({
        "ok": true,
        "routes": [
            {"key": "input.text", "provider": "", "model": "",
             "availability": {"status": "unknown", "evidence": "route not configured"}}
        ],
        "recommended": {
            "total": 3, "installed": 2, "absent": 1, "unknown": 0,
            "would_download": [
                {"provider": "lmstudio", "artifact": "qwen/qwen3.5-9b@4bit", "route": "input.text"}
            ],
            "gaps": [
                {"provider": "lmstudio", "artifact": "qwen/qwen3.5-9b@4bit", "route": "input.text"}
            ],
            "routes_unanswered": 1
        }
    })
}

fn profiles_fixture() -> Value {
    json!({
        "ok": true, "writable": true, "probed": true,
        "config_file": "/tmp/console-test/abstractcore.json",
        // THE PROVIDER INVENTORY, not the api_keys section: the screen
        // used to enumerate api_keys and therefore hid ollama, lmstudio,
        // mlx and huggingface entirely. Row 0 stays `openai` so the key
        // editor's fixed selection still lands on a key-taking row.
        //
        // The stored profiles ride this SAME array as `endpoint:<id>`
        // rows (live shape: model_materializer.provider_inventory folds
        // the profile store into the inventory), which is what lets the
        // screen render ONE list.
        "providers": [
            {"provider": "openai", "kind": "cloud_api", "auth": "required",
             "api_key_field": "openai", "api_key_env_var": "OPENAI_API_KEY",
             "api_key_set": true, "api_key_source": "config",
             "api_key_fingerprint": "9f1c33aa", "base_url": "", "base_url_source": "",
             "reachable": null, "reachability": "", "note": ""},
            {"provider": "anthropic", "kind": "cloud_api", "auth": "required",
             "api_key_field": "anthropic", "api_key_env_var": "ANTHROPIC_API_KEY",
             "api_key_set": false, "api_key_source": "", "api_key_fingerprint": "",
             "base_url": "", "base_url_source": "",
             "reachable": null, "reachability": "", "note": ""},
            // A key that comes from the ENVIRONMENT — the row core can
            // show and the gateway's `env` origin means.
            {"provider": "openrouter", "kind": "cloud_api", "auth": "required",
             "api_key_field": "openrouter", "api_key_env_var": "OPENROUTER_API_KEY",
             "api_key_set": true, "api_key_source": "env:OPENROUTER_API_KEY",
             "api_key_fingerprint": "c0ffee11", "base_url": "", "base_url_source": "",
             "reachable": null, "reachability": "", "note": ""},
            {"provider": "lmstudio", "kind": "local_server", "auth": "none",
             "api_key_field": "", "api_key_env_var": "", "api_key_set": false,
             "api_key_source": "", "api_key_fingerprint": "",
             "base_url": "http://localhost:1234/v1", "base_url_source": "default",
             "reachable": true, "reachability": "reachable (43 models)", "note": ""},
            {"provider": "ollama", "kind": "local_server", "auth": "none",
             "api_key_field": "", "api_key_env_var": "", "api_key_set": false,
             "api_key_source": "", "api_key_fingerprint": "",
             "base_url": "http://localhost:11434", "base_url_source": "default",
             "reachable": false, "reachability": "GET .../api/tags unreachable", "note": ""},
            {"provider": "mlx", "kind": "local_engine", "auth": "none",
             "api_key_field": "", "api_key_env_var": "", "api_key_set": false,
             "api_key_source": "", "api_key_fingerprint": "",
             "base_url": "", "base_url_source": "",
             "reachable": null, "reachability": "",
             "note": "Apple Silicon text/vision inference"},
            {"provider": "huggingface", "kind": "local_engine", "auth": "optional",
             "api_key_field": "", "api_key_env_var": "HF_TOKEN", "api_key_set": false,
             "api_key_source": "", "api_key_fingerprint": "",
             "base_url": "", "base_url_source": "",
             "reachable": null, "reachability": "",
             "note": "HF_TOKEN only for gated/private repos"},
            {"provider": "endpoint:ovh-provider", "kind": "endpoint_profile",
             "auth": "optional", "api_key_field": "", "api_key_env_var": "",
             "api_key_set": true, "api_key_source": "profile",
             "api_key_fingerprint": "35982521",
             "base_url": "https://oai.example.net/v1", "base_url_source": "endpoint profile",
             "reachable": true, "reachability": "reachable (22 models)",
             "note": "endpoint profile (openai-compatible)"},
            {"provider": "endpoint:team-proxy", "kind": "endpoint_profile",
             "auth": "optional", "api_key_field": "", "api_key_env_var": "TEAM_KEY",
             "api_key_set": false, "api_key_source": "", "api_key_fingerprint": "",
             "base_url": "https://proxy.example/v1", "base_url_source": "endpoint profile",
             "reachable": null, "reachability": "",
             "note": "endpoint profile (openai)"}
        ],
        "profiles": [
            {"id": "ovh-provider", "display_name": "OVH Provider",
             "description": "hosted endpoint", "provider_family": "openai-compatible",
             "base_url": "https://oai.example.net/v1",
             "api_key_set": true, "api_key_fingerprint": "35982521",
             "api_key_env_var": "", "allowed_models": [], "enabled": true,
             "virtual_provider": "endpoint:ovh-provider"},
            {"id": "team-proxy", "display_name": "Team proxy",
             "description": "", "provider_family": "openai",
             "base_url": "https://proxy.example/v1",
             "api_key_set": false, "api_key_fingerprint": null,
             "api_key_env_var": "TEAM_KEY", "allowed_models": ["gpt-x"], "enabled": false}
        ]
    })
}

// =======================================================================
// The honest mirror
// =======================================================================

#[test]
fn boot_shows_loading_then_the_mirror() {
    let mut h = harness();
    h.store.cfg.set(Loadable::Loading);
    let s = h.turns(2);
    assert!(s.contains("reading"), "loading state renders:\n{s}");

    h.load_fixtures();
    let s = h.turns(2);
    assert!(s.contains("AbstractCore Console"), "header present:\n{s}");
    assert!(s.contains("loaded"), "file state in header:\n{s}");
    assert!(s.contains("abstractcore.json"), "config path named:\n{s}");
    assert!(s.contains("default_models"), "sections table renders:\n{s}");
}

#[test]
fn overview_states_set_default_broken() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.turns(2);
    // default_models is set (2 fields differ from defaults).
    assert!(s.contains("● 2 set"), "set counts render:\n{s}");
    // video has one broken field, logging another.
    assert!(s.contains("✗ 1 broken"), "broken sections marked:\n{s}");
    // api_keys shows which keys, never values.
    assert!(s.contains("● 1 of 7"), "api key count renders:\n{s}");
    assert!(s.contains("openai"), "the set key is named:\n{s}");
    // Unknown section warning.
    assert!(
        s.contains("future_section"),
        "unknown sections surfaced:\n{s}"
    );
    // Python-agreement line (fixture echoes the same path).
    assert!(s.contains("reads the same file"), "agreement line:\n{s}");
}

#[test]
fn secrets_never_render_on_any_screen() {
    let mut h = harness();
    h.load_fixtures();
    for screen in 0..8 {
        let s = h.goto_screen(screen);
        assert!(
            !s.contains("sk-test-secret-abc"),
            "api key leaked on screen {screen}:\n{s}"
        );
        assert!(
            !s.contains("tok-super-secret"),
            "auth token leaked on screen {screen}:\n{s}"
        );
        assert!(
            !s.contains("sk-live-topsecret-body"),
            "profile key leaked on screen {screen}:\n{s}"
        );
    }
    // The Providers screen shows presence + fingerprint instead.
    let s = h.goto_screen(2);
    assert!(
        s.contains("stored (9f1c33aa)"),
        "fingerprint presence renders:\n{s}"
    );
}

#[test]
fn corrupt_file_is_a_hard_stop_with_backups() {
    let mut h = harness();
    h.store.cfg.set(Loadable::Ready(ConfigMirror {
        path: test_path(),
        state: FileState::Corrupt {
            error: "expected `,` at line 3 column 7".into(),
            backups: vec![
                "abstractcore.json.corrupt-20260725-080000.bak".into(),
                "abstractcore.json.bak-repair-143715".into(),
            ],
        },
        loaded_at: "12:00:00Z".into(),
    }));
    let s = h.turns(2);
    assert!(s.contains("CORRUPT"), "header names the state:\n{s}");
    assert!(
        s.contains("will NOT write"),
        "the refusal is explicit:\n{s}"
    );
    assert!(
        s.contains("corrupt-20260725-080000"),
        "backups listed:\n{s}"
    );
    assert!(s.contains("expected `,`"), "the parse error is shown:\n{s}");
}

#[test]
fn missing_file_shows_the_defaults_honestly() {
    let mut h = harness();
    h.store.cfg.set(Loadable::Ready(ConfigMirror {
        path: test_path(),
        state: FileState::Missing,
        loaded_at: "12:00:00Z".into(),
    }));
    let s = h.turns(2);
    assert!(
        s.contains("no config file yet"),
        "missing state named:\n{s}"
    );
    assert!(
        s.contains("built-in defaults"),
        "explains what Python runs with:\n{s}"
    );
    assert!(
        s.contains("default_models"),
        "the section inventory still teaches:\n{s}"
    );
}

/// The P1-1 mirror lane: a valid-JSON file whose profile row carries
/// one unknown key is a file PYTHON refuses (whole-file defaults +
/// backup) — the mirror must say so on the Overview AND in the header,
/// never vouch for it.
#[test]
fn python_refused_file_is_flagged_not_vouched_for() {
    let mut h = harness();
    let mut raw = config_fixture_value();
    raw["provider_profiles"]["profiles"]["ovh-provider"]["future_field"] = serde_json::json!(true);
    h.store.cfg.set(Loadable::Ready(mirror_of(raw)));
    let s = h.turns(2);
    assert!(
        s.contains("Python will refuse this file"),
        "fold-side refusal banner:\n{s}"
    );
    assert!(
        s.contains("unknown field \"future_field\""),
        "the exact row/field is named:\n{s}"
    );
    assert!(
        s.contains("Python REFUSES it"),
        "the header must not wear the green label:\n{s}"
    );
}

/// The P1-1 CLI lane: an exit-0 abstractcore run that printed a
/// #FALLBACK stderr line (Python refused the file, ran on defaults)
/// surfaces as a loud banner and poisons the agreement line.
#[test]
fn python_fallback_stderr_becomes_a_loud_banner() {
    let mut h = harness();
    h.load_fixtures();
    h.store.python_fallback.set(Some(
        "#FALLBACK abstractcore config at /tmp/console-test/abstractcore.json could not \
         be parsed (…); falling back to DEFAULTS for this session."
            .into(),
    ));
    let s = h.turns(2);
    assert!(
        s.contains("PYTHON REFUSES THIS FILE"),
        "the banner renders:\n{s}"
    );
    assert!(
        s.contains("backs it up and uses DEFAULTS"),
        "the consequence is spelled out:\n{s}"
    );
    assert!(
        s.contains("REFUSES its content"),
        "the agreement line must not say ✓ same file:\n{s}"
    );
    assert!(
        !s.contains("reads the same file this console shows"),
        "the vouching line is gone:\n{s}"
    );
}

#[test]
fn unreadable_file_renders_distinctly() {
    let mut h = harness();
    h.store.cfg.set(Loadable::Ready(ConfigMirror {
        path: test_path(),
        state: FileState::Unreadable {
            error: "/x is a DIRECTORY — ABSTRACTCORE_CONFIG_FILE must name a file \
                    (ABSTRACTCORE_CONFIG_DIR names the directory)"
                .into(),
        },
        loaded_at: "12:00:00Z".into(),
    }));
    let s = h.turns(2);
    assert!(s.contains("unreadable"), "header names the state:\n{s}");
    assert!(s.contains("DIRECTORY"), "the dir mistake is named:\n{s}");
    assert!(
        s.contains("fix the path or its permissions"),
        "the hint covers both causes:\n{s}"
    );
}

/// The ✗ DIFFERENT FILES branch — and its inverse guard: an
/// unnormalized-but-identical path must NOT alarm (component compare).
#[test]
fn agreement_alarm_fires_only_for_truly_different_files() {
    let mut h = harness();
    h.load_fixtures();
    // Doubled slash, same file: no alarm.
    let mut same = routes_fixture();
    same["config_file"] = serde_json::json!("/tmp/console-test//abstractcore.json");
    h.store
        .routes
        .set(Loadable::Ready(RoutesData::from_value(&same)));
    let s = h.turns(2);
    assert!(
        s.contains("reads the same file"),
        "unnormalized same path stays ✓:\n{s}"
    );

    let mut other = routes_fixture();
    other["config_file"] = serde_json::json!("/etc/elsewhere/abstractcore.json");
    h.store
        .routes
        .set(Loadable::Ready(RoutesData::from_value(&other)));
    let s = h.turns(2);
    assert!(s.contains("DIFFERENT FILES"), "the alarm fires:\n{s}");
    assert!(
        s.contains("ABSTRACTCORE_CONFIG_FILE"),
        "and teaches the cause:\n{s}"
    );
}

/// review P2-1: the api_keys Overview row must not hide broken keys —
/// the section holding the secrets is the last place to drop states.
#[test]
fn api_keys_broken_state_visible_on_overview() {
    let mut h = harness();
    let mut raw = config_fixture_value();
    raw["api_keys"]["openai"] = serde_json::json!(12345);
    h.store.cfg.set(Loadable::Ready(mirror_of(raw)));
    let s = h.turns(2);
    assert!(
        s.contains("✗ 1 broken") && s.contains("openai:"),
        "api_keys row shows the broken key:\n{s}"
    );
    assert!(!s.contains("12345"), "the value never renders:\n{s}");
}

/// Navigation and browsing send NOTHING to the worker — reads happen
/// at boot and on r only (negative assert drains the whole queue).
#[test]
fn navigation_sends_no_commands() {
    let mut h = harness();
    h.load_fixtures();
    h.drain_cmds();
    for key in [
        b"2" as &[u8],
        b"4",
        b"7",
        &[0x0e],
        &[0x10],
        b"\t",
        b"\x1b[B",
    ] {
        h.key(key);
        h.turns(2);
    }
    let cmds = h.drain_cmds();
    assert!(cmds.is_empty(), "browsing must not trigger loads: {cmds:?}");
}

#[test]
fn cli_missing_degrades_honestly() {
    let mut h = harness();
    h.store
        .cfg
        .set(Loadable::Ready(mirror_of(config_fixture_value())));
    h.store
        .routes
        .set(Loadable::Failed(abstractcore_console::cli::CliError::core(
            abstractcore_console::cli::CliErrorKind::NotFound,
            "no $ABSTRACTCORE_CLI, nothing on PATH, ~/.local/bin or ./.venv".into(),
        )));
    let s = h.turns(2);
    assert!(s.contains("not found"), "cli line says not found:\n{s}");
    let s = h.goto_screen(3);
    assert!(
        s.contains("abstractcore CLI not found"),
        "routes screen explains:\n{s}"
    );
    assert!(s.contains("ABSTRACTCORE_CLI"), "and teaches the fix:\n{s}");
}

// =======================================================================
// Navigation
// =======================================================================

#[test]
fn digits_and_chords_switch_screens() {
    let mut h = harness();
    h.load_fixtures();
    h.key(b"4");
    let s = h.turns(3);
    assert!(
        s.contains("route") && s.contains("input.text"),
        "digit 4 lands on Routes:\n{s}"
    );
    assert_eq!(h.ui.screen.get_untracked(), 3);

    // Ctrl+N advances to Media.
    h.key(&[0x0e]);
    let s = h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), 4, "Ctrl+N advances:\n{s}");
    // Ctrl+P goes back.
    h.key(&[0x10]);
    h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), 3);
}

#[test]
fn overview_enter_jumps_to_the_owning_screen() {
    let mut h = harness();
    h.load_fixtures();
    // Row 0 = default_models → Model screen (index 1).
    h.key(b"\r");
    let s = h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), 1, "Enter jumps:\n{s}");
    assert!(
        s.contains("global_provider"),
        "the Model screen shows the section:\n{s}"
    );
}

#[test]
fn r_reloads_everything() {
    let mut h = harness();
    h.load_fixtures();
    h.drain_cmds();
    h.key(b"r");
    h.turns(2);
    let cmds = h.drain_cmds();
    let dbg = format!("{cmds:?}");
    assert!(dbg.contains("LoadConfig"), "reload sends LoadConfig: {dbg}");
    assert!(dbg.contains("LoadRoutes"), "reload sends LoadRoutes: {dbg}");
    assert!(
        dbg.contains("LoadProfiles"),
        "reload sends LoadProfiles: {dbg}"
    );
}

// =======================================================================
// Screens
// =======================================================================

/// THE SHARED STATE VOCABULARY. These four strings are the words the
/// gateway console's routes table prints for the same four states —
/// one grid, whichever entry point the operator opened.
#[test]
fn routes_screen_speaks_the_shared_state_vocabulary() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.goto_screen(3);
    assert!(s.contains("writable"), "the write door leads:\n{s}");
    assert!(s.contains("6 of 24 configured"), "the banner counts:\n{s}");
    assert!(s.contains("configured"), "configured state:\n{s}");
    assert!(
        s.contains("covered by input.text"),
        "coverage decorations:\n{s}"
    );
    assert!(s.contains("derived ← input.text"), "derived state:\n{s}");
    assert!(s.contains("not configured"), "unconfigured state:\n{s}");
}

/// THE ROUTE GRID READS AS A HIERARCHY, NOT AS DUPLICATE KEYS. The
/// operator's question (2026-08-01) was "why do we have output.image and
/// output.video? are those remnants?" — asked because the grid printed
/// the parent as a flat sibling ABOVE its own three children with a red
/// "not configured". It is the opposite of a remnant: it is the one
/// value that serves every image task with no row of its own, which is
/// exactly what the fresh-install seed writes. So the parent keeps its
/// full key and the task rows indent beneath it.
#[test]
fn routes_screen_groups_task_rows_under_their_modality_row() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.goto_screen(3);
    assert!(
        s.contains("output.image") && s.contains("output.video"),
        "the parent rows are present and keep their full key:\n{s}"
    );
    for task in [
        "text_to_image",
        "image_to_image",
        "image_upscale",
        "image_to_video",
    ] {
        assert!(
            s.contains(&format!("└ {task}")),
            "{task} indents under its modality row:\n{s}"
        );
    }
    assert!(
        !s.contains("output.image.text_to_image"),
        "the child does not repeat its parent's prefix — that width is the model column's:\n{s}"
    );
    // A modality with no task rows is the PRIMARY key, not a fallback:
    // it must stay a plain, un-indented row.
    assert!(
        s.contains("output.voice") && !s.contains("└ output.voice"),
        "voice/sound/music have no task rows and take no indent:\n{s}"
    );
}

/// The detail line answers "what IS this row" for both hierarchy levels:
/// the parent says what it serves, a task row names what it overrides,
/// and the FULL key stays readable there now that the grid abbreviates
/// it (it is what `config set-default` needs typed).
#[test]
fn routes_detail_line_explains_the_hierarchy_level() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(3);
    let s = h.select_route("output.image");
    assert!(
        s.contains("output.image") && s.contains("serves any image task with no row of its own"),
        "the parent row says what it is for:\n{s}"
    );
    let s = h.select_route("output.image.text_to_image");
    assert!(
        s.contains("output.image.text_to_image"),
        "the full key stays copyable on the detail line:\n{s}"
    );
    assert!(
        s.contains("overrides output.image"),
        "a task row names the parent it overrides:\n{s}"
    );
}

/// The Providers screen at a width where the payload fits whole. The
/// width policy (`ui::widths`) is measured, not capped, so a narrow
/// terminal legitimately middle-truncates a 21-character
/// `endpoint:<id>`; these tests are about the CELLS, not the cut.
fn providers_harness() -> Harness {
    harness_sized(Size::new(140, 40))
}

/// Select a provider row BY NAME — the unified list's order is the
/// CLI's, and a hardcoded index would silently shift when core adds a
/// backend or the operator adds a connection.
fn select_provider(h: &mut Harness, name: &str) -> String {
    let idx = h
        .store
        .profiles
        .with_untracked(|d| {
            d.ready()
                .and_then(|d| d.connections().iter().position(|c| c.provider == name))
        })
        .unwrap_or_else(|| panic!("{name} is not in the unified provider list"));
    h.ui.profile_sel.set(idx);
    h.turns(2)
}

/// THE PARITY RULING (2026-08-01, with screenshots of both consoles):
/// "I do not understand why the providers are displayed in a different
/// fashion between gateway and core; they should have the exact same.
/// Gateway is the one we want. Profiles are just indicated as profile
/// of the openai-compatible endpoint, and we should have a way to
/// configure as many as necessary, like in the gateway console."
///
/// ONE table, the gateway console-TUI's seven columns, every stored
/// profile INLINE as its `endpoint:<id>` row — and no second table.
#[test]
fn providers_screen_is_one_table_in_the_gateway_columns() {
    let mut h = providers_harness();
    h.load_fixtures();
    let s = h.goto_screen(2);
    for column in [
        "provider", "family", "base URL", "API key", "models", "enabled", "origin",
    ] {
        assert!(
            s.contains(column),
            "gateway column `{column}` is here:\n{s}"
        );
    }
    assert!(
        s.contains("Available providers (a adds a connection)"),
        "the gateway's own block title:\n{s}"
    );
    // The second table is GONE — its editing moved onto the rows.
    assert!(
        !s.contains("Provider endpoint profiles"),
        "one list, not two:\n{s}"
    );
    // The old screen's vocabulary went with it.
    for gone in [
        "local server",
        "local engine",
        "cloud API",
        "answering",
        "key / endpoint",
    ] {
        assert!(
            !s.contains(gone),
            "the old vocabulary `{gone}` is gone:\n{s}"
        );
    }

    // A profile is a row like any other, saying which endpoint family
    // it is a profile OF.
    let (_, row) = find_row(&s, "endpoint:ovh-provider").expect("the profile row is IN the list");
    let cells = s.lines().nth(row as usize).unwrap_or_default();
    assert!(
        cells.contains("openai-compatible"),
        "the profile row names its family:\n{cells}"
    );
    assert!(
        cells.contains("https://oai.example.net/v1") && cells.contains("stored (35982521)"),
        "base URL + the shared key vocabulary on one row:\n{cells}"
    );
    assert!(
        cells.contains("22 live") && cells.contains("yes") && cells.contains("config"),
        "models / enabled / origin:\n{cells}"
    );
    // As many connections as necessary: the second one is a row too.
    assert!(
        find_row(&s, "endpoint:team-proxy").is_some(),
        "every stored profile gets a row:\n{s}"
    );
}

/// The `origin` column answers "where does this row come from?" — the
/// gateway's question, in core's four words. Key precedence (a stored
/// key beats the environment) is READABLE from the column instead of
/// being a footnote under the table.
#[test]
fn origin_column_says_where_each_row_comes_from() {
    let mut h = providers_harness();
    h.load_fixtures();
    let s = h.goto_screen(2);
    let origin_of = |screen: &str, provider: &str| {
        let (_, row) = find_row(screen, provider).unwrap_or_else(|| panic!("{provider} row"));
        screen
            .lines()
            .nth(row as usize)
            .unwrap_or_default()
            .trim_matches(|c: char| c == ' ' || c == '│')
            .split_whitespace()
            .next_back()
            .unwrap_or_default()
            .to_string()
    };
    assert_eq!(
        origin_of(&s, "openai"),
        "config",
        "a key stored in this file"
    );
    assert_eq!(
        origin_of(&s, "openrouter"),
        "env",
        "a key resolved from the environment"
    );
    assert_eq!(
        origin_of(&s, "lmstudio"),
        "auto",
        "a local server that ANSWERED at its default address"
    );
    assert_eq!(
        origin_of(&s, "ollama"),
        "registry",
        "a default address with nothing behind it is not configured"
    );
    assert_eq!(origin_of(&s, "endpoint:ovh-provider"), "config");

    // The footer's two facts, gateway-shaped.
    assert!(
        s.contains("core default: lmstudio / qwen/qwen3.6-35b-a3b"),
        "what answers when nothing names a provider:\n{s}"
    );
    assert!(
        s.contains("not configured yet (k sets a key · a adds a connection)"),
        "the affordance leads the unconfigured line:\n{s}"
    );
    assert!(
        s.contains("anthropic"),
        "an unconfigured backend is named there:\n{s}"
    );
}

/// THE EARLIER DEFECT, still fixed: the screen once listed the
/// `api_keys` SECTION, so every provider that takes no key had no row
/// at all ("how come we don't have ollama, lmstudio, huggingface and
/// mlx?", 2026-08-01). Unifying the list must not lose them again.
#[test]
fn providers_screen_lists_every_provider_not_just_keyed_ones() {
    let mut h = providers_harness();
    h.load_fixtures();
    let s = h.goto_screen(2);
    for keyless in ["ollama", "lmstudio", "mlx", "huggingface"] {
        assert!(
            find_row(&s, keyless).is_some(),
            "keyless provider {keyless} has a row:\n{s}"
        );
    }
    // A probe that counted models says how many are live, beside the
    // address it counted them at.
    assert!(s.contains("43 live"), "the probe's live count:\n{s}");
    assert!(
        s.contains("http://localhost:1234/v1"),
        "the address it was probed at:\n{s}"
    );
    // Key presence stays a FINGERPRINT, never key material; a missing
    // key names the var it would have come from.
    assert!(s.contains("stored (9f1c33aa)"), "key presence proof:\n{s}");
    assert!(
        s.contains("none ($ANTHROPIC_API_KEY)"),
        "a missing key names the var it would come from:\n{s}"
    );
    // A registry provider has no enable switch in core — the cell says
    // so instead of advertising a toggle with nothing behind it.
    let (_, row) = find_row(&s, "mlx").expect("mlx row");
    let cells = s.lines().nth(row as usize).unwrap_or_default();
    assert!(
        cells.contains('—') && cells.contains("registry"),
        "no fabricated enabled flag on a registry row:\n{cells}"
    );

    // The selected row's summary carries the probe's own words.
    let s = select_provider(&mut h, "ollama");
    assert!(
        s.contains("unreachable"),
        "an unreachable local server says so:\n{s}"
    );
    assert!(
        s.contains("k/e set the key") || s.contains("no key to set"),
        "the summary says what THIS row supports:\n{s}"
    );

    // The reserved `google` row is gone: the registry has no google
    // provider, so a registry-driven list cannot invent one.
    assert!(
        find_row(&s, "google").is_none(),
        "no provider row for a provider that does not exist:\n{s}"
    );
}

/// Per-row verbs, gateway's set: every one either acts or REFUSES WITH
/// THE REASON — an advertised key that silently does nothing reads as
/// a dead app.
#[test]
fn row_verbs_act_or_refuse_with_the_reason() {
    let mut h = providers_harness();
    h.load_fixtures();
    h.goto_screen(2);

    // `k` on a row with no key: the refusal names the provider and why.
    select_provider(&mut h, "mlx");
    h.drain_cmds();
    h.key(b"k");
    let s = h.turns(2);
    assert!(
        s.contains("mlx takes no API key"),
        "the refusal names the provider and why:\n{s}"
    );
    assert!(!s.contains("Secret — api_keys"), "no editor opened:\n{s}");
    assert!(h.drain_cmds().is_empty(), "nothing sent");

    // `d` on a builtin: only stored connections delete here.
    h.key(b"d");
    let s = h.turns(2);
    assert!(
        s.contains("only stored connections delete here"),
        "the delete refusal teaches the alternative:\n{s}"
    );
    assert!(h.drain_cmds().is_empty(), "nothing sent");

    // `e` on a key-taking builtin opens the masked api_keys editor —
    // that IS how a builtin is configured in core.
    select_provider(&mut h, "openai");
    h.key(b"e");
    let s = h.turns(2);
    assert!(
        s.contains("Secret — api_keys.openai"),
        "e configures the selected row:\n{s}"
    );
    h.press_escape();
    h.turns(2);

    // `m` asks for THIS row's models, by the name it answers to.
    select_provider(&mut h, "endpoint:ovh-provider");
    h.drain_cmds();
    h.key(b"m");
    let s = h.turns(2);
    assert!(s.contains("Models — endpoint:ovh-provider"), "{s}");
    let cmds = h.drain_cmds();
    assert!(
        matches!(cmds.as_slice(), [Cmd::LoadModels { provider }] if provider == "endpoint:ovh-provider"),
        "one discovery for the selected row: {cmds:?}"
    );
}

/// `d` on a stored connection confirms with the consequence spelled
/// out, then deletes through `config delete-provider` (verified by
/// re-read, like every write here).
#[test]
fn delete_connection_confirms_then_writes() {
    let mut h = providers_harness();
    h.load_fixtures();
    h.goto_screen(2);
    select_provider(&mut h, "endpoint:team-proxy");
    h.drain_cmds();
    h.key(b"d");
    let s = h.turns(2);
    assert!(
        s.contains("Delete provider connection 'team-proxy'?"),
        "the confirm names the connection:\n{s}"
    );
    assert!(
        s.contains("endpoint:team-proxy"),
        "…and the consequence for anything routing through it:\n{s}"
    );
    assert!(
        h.drain_cmds().is_empty(),
        "nothing written before the answer"
    );
    // The danger confirm defaults to KEEP — Enter must not delete.
    h.key(b"\r");
    h.turns(2);
    assert!(h.drain_cmds().is_empty(), "the default answer keeps it");
}

#[test]
fn embeddings_screen_shows_the_route_mirror() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.goto_screen(5);
    assert!(
        s.contains("route embedding.text"),
        "route mirror line:\n{s}"
    );
    assert!(
        s.contains("setters keep both in sync"),
        "the mirror rule is taught:\n{s}"
    );
}

#[test]
fn review_screen_proves_the_one_file_identity() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.goto_screen(7);
    assert!(
        s.contains("✓ same file"),
        "agreement per derived view:\n{s}"
    );
    assert!(
        s.contains("no actions recorded"),
        "empty journal is honest:\n{s}"
    );
}

#[test]
fn audio_effective_note_renders_on_media() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(4);
    // Select the audio.strategy row (vision's 5 fields precede it) —
    // the detail line under the table carries the FULL effective-rule
    // note that the table cell truncates.
    h.ui.media_sel.set(5);
    let s = h.turns(2);
    assert!(
        s.contains("audio.strategy"),
        "detail line names the field:\n{s}"
    );
    assert!(
        s.contains("not explicit — effective"),
        "the smart-default rule shows in full:\n{s}"
    );
}

// =======================================================================
// M2: editors + the write lane's UI half + wizard mode
// =======================================================================

/// The scalar editor: open on a section-page row, validate a bad
/// value, save a good one, and prove the whole write-done round trip
/// (form closes only on the verified outcome).
#[test]
fn scalar_editor_validates_submits_and_closes_on_success() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(4);
    // vision(5) + audio(6) precede video; max_frames is video's 2nd.
    h.ui.media_sel.set(12);
    h.drain_cmds();
    h.key(b"e");
    let s = h.turns(2);
    assert!(
        s.contains("Edit video.max_frames"),
        "editor modal opens:\n{s}"
    );
    assert!(s.contains("integer ≥ 1"), "the kind hint teaches:\n{s}");
    assert!(s.contains("applies now"), "the truth line renders:\n{s}");

    // The fixture value is broken ("three") — the editor prefills it
    // with the cursor at 0 (engine gap: no cursor-at-end open; End
    // first). Clear it, type garbage, submit: validation refuses
    // BEFORE any command is sent.
    h.key(b"\x1b[F"); // End
    for _ in 0..8 {
        h.key(&[0x7f]); // backspace
    }
    h.turn();
    h.type_text("abc");
    h.turn();
    h.key(b"\r");
    let s = h.turns(2);
    assert!(
        s.contains("not an integer"),
        "validation refuses locally:\n{s}"
    );
    assert!(h.drain_cmds().is_empty(), "no command left the form");

    for _ in 0..3 {
        h.key(&[0x7f]);
    }
    h.turn();
    h.type_text("9");
    h.turn();
    h.key(b"\r");
    let dbg_screen = h.turns(2);
    let cmds = h.drain_cmds();
    let write = cmds
        .iter()
        .find_map(|c| match c {
            Cmd::Write(spec) => Some(spec.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("a write was sent — cmds: {cmds:?}\nscreen:\n{dbg_screen}"));
    let dbg = format!("{write:?}");
    assert!(
        dbg.contains("--set-video-max-frames"),
        "routes through the CLI setter: {dbg}"
    );
    assert!(dbg.contains("\"9\""), "argv carries the value: {dbg}");

    // Simulate the worker's verified completion → the form closes.
    let form_id = write.form_id.expect("form correlated");
    h.ui.write_done.set(Some((form_id, Ok("verified".into()))));
    let s = h.turns(3);
    assert!(
        !s.contains("Edit video.max_frames"),
        "form closed on success:\n{s}"
    );

    // And a FAILED outcome keeps the next form open with the error.
    h.key(b"e");
    h.turns(2);
    h.key(b"\x1b[F");
    for _ in 0..8 {
        h.key(&[0x7f]);
    }
    h.type_text("7");
    h.turn();
    h.key(b"\r");
    h.turns(2);
    let write2 = h
        .drain_cmds()
        .into_iter()
        .find_map(|c| match c {
            Cmd::Write(spec) => Some(spec),
            _ => None,
        })
        .expect("second write");
    h.ui.write_done.set(Some((
        write2.form_id.unwrap(),
        Err("route input.text verifies as —/— (configured: false)".into()),
    )));
    let s = h.turns(3);
    assert!(
        s.contains("Edit video.max_frames"),
        "form stays open on failure:\n{s}"
    );
    assert!(
        s.contains("verifies as"),
        "the verbatim verify error shows:\n{s}"
    );
}

/// The dirty-Esc guard: the first Esc warns, the second discards.
#[test]
fn dirty_form_esc_warns_then_discards() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(4);
    h.ui.media_sel.set(12);
    h.key(b"e");
    h.turns(2);
    h.type_text("5");
    h.turn();
    h.press_escape();
    let s = h.turns(2);
    assert!(s.contains("Esc again to discard"), "first Esc warns:\n{s}");
    assert!(s.contains("Edit video.max_frames"), "form still open:\n{s}");
    h.press_escape();
    let s = h.turns(2);
    assert!(
        !s.contains("Edit video.max_frames"),
        "second Esc discards:\n{s}"
    );
}

/// Engine 0.8 law, adapted: a press OUTSIDE a dirty form rides the
/// SAME warn-then-discard guard as Esc — one stray click must not
/// discard typed input. Remove the `on_outside_press` hook in
/// `open_form_guarded` and the first assert goes red (the engine's
/// default rule closes the modal at once).
#[test]
fn dirty_form_outside_press_warns_then_discards() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(4);
    h.ui.media_sel.set(12);
    h.key(b"e");
    h.turns(2);
    h.type_text("5");
    h.turn();
    h.click_at(1, 1);
    let s = h.turns(2);
    assert!(
        s.contains("Esc again to discard"),
        "first outside press warns:\n{s}"
    );
    assert!(s.contains("Edit video.max_frames"), "form still open:\n{s}");
    h.click_at(1, 1);
    let s = h.turns(2);
    assert!(
        !s.contains("Edit video.max_frames"),
        "second outside press discards:\n{s}"
    );
}

/// The secret editor: typed keys render as bullets, never plaintext;
/// the drained command redacts structurally; the label carries no
/// secret.
#[test]
fn secret_editor_masks_and_redacts() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(2);
    h.ui.profile_sel.set(0); // openai — the first row of the unified list
    h.drain_cmds();
    h.key(b"k");
    let s = h.turns(2);
    assert!(
        s.contains("Secret — api_keys.openai"),
        "masked editor opens:\n{s}"
    );
    h.type_text("sk-typed-secret-xyz");
    let s = h.turns(2);
    assert!(
        !s.contains("sk-typed-secret-xyz"),
        "typed secret never renders:\n{s}"
    );
    assert!(s.contains("••"), "bullets render instead:\n{s}");
    h.key(b"\r");
    h.turns(2);
    let cmds = h.drain_cmds();
    let dbg = format!("{cmds:?}");
    assert!(dbg.contains("set API key openai"), "{dbg}");
    assert!(
        !dbg.contains("sk-typed-secret-xyz"),
        "the command debug redacts: {dbg}"
    );
    assert!(dbg.contains("«redacted»"), "{dbg}");
}

/// Blank submit in the secret editor is refused with the teaching
/// (blank keeps; clear is explicit).
#[test]
fn secret_editor_blank_refuses_with_reason() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(2);
    h.drain_cmds();
    h.key(b"k");
    h.turns(2);
    h.key(b"\r");
    let s = h.turns(2);
    assert!(
        s.contains("blank keeps the stored secret"),
        "refusal teaches:\n{s}"
    );
    assert!(h.drain_cmds().is_empty(), "nothing sent");
}

/// The route editor opens for editable rows and refuses the alias/
/// locked rows with reasons; x clears through the confirm.
#[test]
fn route_editor_and_clear_respect_editability() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(3);
    h.drain_cmds();

    // output.text (row 3) is the derived row — e refuses with the
    // teaching, in the gateway console's exact words.
    h.ui.route_sel.set(3);
    h.key(b"e");
    let s = h.turns(2);
    assert!(
        s.contains("output.text derives from input.text — edit that route instead"),
        "derived-row refusal teaches:\n{s}"
    );

    // input.text (row 0) is editable — the editor opens prefilled.
    h.ui.route_sel.set(0);
    h.key(b"e");
    let s = h.turns(2);
    assert!(
        s.contains("Route — Text Input (input.text)"),
        "editor opens:\n{s}"
    );
    h.press_escape();
    h.turns(2);

    // x on a configured route asks first; the danger option clears.
    h.ui.route_sel.set(4); // output.voice, configured
    h.key(b"x");
    let s = h.turns(2);
    assert!(
        s.contains("Clear the override on output.voice"),
        "confirm prompt:\n{s}"
    );
    // Danger confirms default to KEEP — move up to the clear option.
    h.key(b"\x1b[A");
    h.turn();
    h.key(b"\r");
    h.turns(2);
    let cmds = h.drain_cmds();
    let dbg = format!("{cmds:?}");
    assert!(
        dbg.contains("clear-default") && dbg.contains("output.voice"),
        "the clear went through the honest CLI verb: {dbg}"
    );
}

/// `a` on Routes applies the framework recommendation — the other half
/// of the weights banner. Safe by default (routes the operator
/// configured are KEPT); replacing them is a separate, danger-tinted
/// answer, never the accidental one.
#[test]
fn a_on_routes_applies_the_recommended_defaults() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.goto_screen(3);
    assert!(
        s.contains("a applies the recommended routes"),
        "the banner names the verb:\n{s}"
    );
    h.drain_cmds();

    h.key(b"a");
    let s = h.turns(2);
    assert!(
        s.contains("Apply the framework's recommended routes"),
        "the prompt asks first:\n{s}"
    );
    // Default answer is the SAFE one.
    h.key(b"\r");
    h.turns(2);
    let cmds = h.drain_cmds();
    let dbg = format!("{cmds:?}");
    assert!(
        dbg.contains("apply-recommended"),
        "the honest CLI verb: {dbg}"
    );
    assert!(
        !dbg.contains("--force"),
        "the default answer never overrules the operator: {dbg}"
    );

    // The second answer is the explicit overrule.
    h.key(b"a");
    h.turns(2);
    h.key(b"\x1b[B");
    h.turn();
    h.key(b"\r");
    h.turns(2);
    let dbg = format!("{:?}", h.drain_cmds());
    assert!(
        dbg.contains("apply-recommended") && dbg.contains("--force"),
        "the danger answer forces: {dbg}"
    );
}

/// THE PARTIAL-UPDATE CONTRACT, end to end through the editor.
/// `set-default` preserves the fields a command does not name, so the
/// editor sends ONLY what the operator moved. Changing the reasoning
/// must produce a command with `--reasoning` and NOTHING else — no
/// echo of the provider/model the grid happened to render, which is
/// exactly how a value set from the gateway console between render and
/// save would get silently overwritten.
#[test]
fn route_editor_sends_only_the_field_the_operator_edited() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(3);
    h.ui.route_sel.set(0); // input.text — the text-generation route
    h.key(b"e");
    let s = h.turns(2);
    assert!(
        s.contains("Route — Text Input (input.text)"),
        "editor opens:\n{s}"
    );
    // The stored truth leads the form — never the local picks.
    assert!(
        s.contains("Applies now: lmstudio / qwen3-0.6b"),
        "the editor states what applies now:\n{s}"
    );
    assert!(
        s.contains("reasoning"),
        "the reasoning row is present:\n{s}"
    );
    h.drain_cmds();

    // Saving an UNTOUCHED form refuses instead of rewriting the row
    // with its own rendered values. Tab order: provider, model, base
    // URL, reasoning, options, MTP policy, [Save].
    for _ in 0..6 {
        h.key(b"\t");
        h.turn();
    }
    h.type_text("\r");
    let s = h.turns(2);
    assert!(
        s.contains("nothing changed"),
        "untouched save refuses:\n{s}"
    );
    assert!(
        h.drain_cmds().is_empty(),
        "an untouched form sends no write"
    );

    // Move ONLY the reasoning select: focus it and pick "high".
    h.press_escape();
    h.turns(2);
    h.key(b"e");
    h.turns(2);
    for _ in 0..3 {
        h.key(b"\t"); // provider → model → base URL → reasoning
        h.turn();
    }
    h.type_text("\r"); // open the select
    h.turns(2);
    for _ in 0..4 {
        h.key(b"\x1b[B"); // not set → minimal → low → medium → high
        h.turn();
    }
    h.type_text("\r"); // commit
    h.turns(2);
    for _ in 0..3 {
        h.key(b"\t"); // options → MTP policy → Save
        h.turn();
    }
    h.type_text("\r");
    h.turns(2);

    let cmds = h.drain_cmds();
    let dbg = format!("{cmds:?}");
    assert!(dbg.contains("set-default"), "a write went out: {dbg}");
    assert!(
        dbg.contains("--reasoning") && dbg.contains("high"),
        "the edited field is sent: {dbg}"
    );
    for unsent in ["--provider", "--model", "--base-url", "--option"] {
        assert!(
            !dbg.contains(unsent),
            "{unsent} must NOT be sent — the store keeps what the editor did not touch: {dbg}"
        );
    }
}

/// The reasoning effort is a property of TEXT GENERATION: the control
/// exists on the text route and on no other row.
#[test]
fn reasoning_row_appears_only_on_the_text_route() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(3);
    h.ui.route_sel.set(4); // output.voice
    h.key(b"e");
    let s = h.turns(2);
    assert!(
        s.contains("Route — Voice Output (output.voice)"),
        "editor opens:\n{s}"
    );
    assert!(
        !s.contains("reasoning"),
        "no reasoning control on a non-text route:\n{s}"
    );
}

/// Keep (the default) on the danger confirm sends NOTHING — drained
/// to emptiness, not absence-of-match.
#[test]
fn danger_confirm_defaults_to_keep() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(3);
    h.drain_cmds();
    h.ui.route_sel.set(4);
    h.key(b"x");
    h.turns(2);
    h.key(b"\r"); // commit the DEFAULT (keep)
    h.turns(2);
    assert!(h.drain_cmds().is_empty(), "keep sends nothing");
}

/// The write door on a Python-refused file matches the worker's split
/// (M2 review P2-3): CLI-routed editors refuse (a setter would RESET
/// the file to defaults); direct-write editors stay open with a
/// warning (RMW preserves every byte — including the refused rows).
#[test]
fn refused_file_door_splits_cli_from_rmw() {
    let mut h = harness();
    let mut raw = config_fixture_value();
    raw["provider_profiles"]["profiles"]["ovh-provider"]["future_field"] = serde_json::json!(true);
    h.store.cfg.set(Loadable::Ready(mirror_of(raw)));
    h.store
        .routes
        .set(Loadable::Ready(RoutesData::from_value(&routes_fixture())));
    h.turns(2);
    h.goto_screen(4);
    h.drain_cmds();

    // Row 0 = vision.strategy → CLI-routed → refused with the reason.
    h.key(b"e");
    let s = h.turns(2);
    assert!(
        s.contains("CLI writes would RESET it"),
        "the CLI door refuses with the reason:\n{s}"
    );
    assert!(
        !s.contains("Edit vision.strategy") && !s.contains("Vision strategy"),
        "no editor opened:\n{s}"
    );
    assert!(h.drain_cmds().is_empty(), "nothing sent");

    // Row 8 = audio.caption_provider → RMW-routed → the editor OPENS
    // with the careful-warning (the file stays preservable).
    h.ui.media_sel.set(8);
    h.turns(2);
    h.key(b"e");
    let s = h.turns(2);
    assert!(
        s.contains("Edit audio.caption_provider"),
        "the RMW editor opens:\n{s}"
    );
    assert!(
        s.contains("careful: Python refuses this file"),
        "with the warning notice:\n{s}"
    );
}

/// The chain editor counts REAL entries (an `org/model` id used to
/// double-count via display-slash counting — review P2-6) and the add
/// form sends the array-path-verified write (review P1-1's surface).
#[test]
fn chain_editor_counts_real_entries_and_adds() {
    let mut h = harness();
    let mut raw = config_fixture_value();
    raw["vision"]["fallback_chain"] = serde_json::json!([
        {"provider": "huggingface", "model": "unsloth/Qwen3-4B-Instruct-2507-GGUF"}
    ]);
    h.store.cfg.set(Loadable::Ready(mirror_of(raw)));
    h.turns(2);
    h.goto_screen(4);
    h.ui.media_sel.set(3); // vision.fallback_chain
    h.drain_cmds();
    h.key(b"e");
    let s = h.turns(2);
    assert!(s.contains("(1 entries)"), "org/model id counts ONCE:\n{s}");
    // First option (Add) is highlighted; Enter commits it.
    h.key(b"\r");
    let s = h.turns(2);
    assert!(s.contains("Add vision fallback"), "add form opens:\n{s}");
    h.type_text("ollama/qwen2.5vl");
    h.turn();
    h.key(b"\r");
    h.turns(2);
    let cmds = h.drain_cmds();
    let dbg = format!("{cmds:?}");
    assert!(
        dbg.contains("--add-vision-fallback"),
        "the CLI append verb: {dbg}"
    );
    assert!(
        dbg.contains("fallback_chain") && dbg.contains("\"1\""),
        "the expectation walks the array to the NEW slot: {dbg}"
    );
}

// =======================================================================
// Wizard mode
// =======================================================================

#[test]
fn wizard_walks_the_phases_and_filters_sections() {
    let mut h = harness();
    h.load_fixtures();
    // w enters the wizard at step 1 (Overview orientation).
    h.key(b"w");
    let s = h.turns(3);
    assert!(s.contains("Step 1/10"), "step line renders:\n{s}");
    assert!(s.contains("wizard"), "header mode flips:\n{s}");

    // Ctrl+N → the default-model phase on the Model screen, filtered
    // to default_models (app_defaults rows are hidden).
    h.key(&[0x0e]);
    let s = h.turns(3);
    assert!(s.contains("Step 2/10"), "step advances:\n{s}");
    assert!(s.contains("Default model (1/8)"), "phase title:\n{s}");
    assert!(s.contains("global_provider"), "focused section shows:\n{s}");
    assert!(
        !s.contains("summarizer_provider"),
        "other sections filtered while the wizard focuses:\n{s}"
    );
    assert_eq!(h.ui.screen.get_untracked(), 1);

    // Digits are refused with a reason in wizard mode.
    h.key(b"5");
    let s = h.turns(2);
    assert_eq!(h.ui.screen.get_untracked(), 1, "digit did not jump");
    assert!(
        s.contains("digit jumps work in browse mode"),
        "refusal teaches:\n{s}"
    );

    // Walk the remaining phases: vision → keys → server → audio →
    // video → embeddings → logging → review.
    let expects = [
        (4usize, "Vision (2/8)"),
        (2, "API keys (3/8)"),
        (6, "Server (4/8)"),
        (4, "Audio (5/8)"),
        (4, "Video (6/8)"),
        (5, "Embeddings (7/8)"),
        (6, "Logging (8/8)"),
        (7, "Review"),
    ];
    for (screen, title) in expects {
        h.key(&[0x0e]);
        let s = h.turns(3);
        assert_eq!(h.ui.screen.get_untracked(), screen, "screen for {title}");
        assert!(s.contains(title), "step title {title}:\n{s}");
    }

    // Past the last step: refused with the finish teaching.
    h.key(&[0x0e]);
    let s = h.turns(2);
    assert!(s.contains("f finishes"), "last-step refusal:\n{s}");

    // f finishes into browse; the free surface re-arms.
    h.key(b"f");
    let s = h.turns(3);
    assert!(s.contains("browse"), "browse mode:\n{s}");
    h.key(b"4");
    h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), 3, "digits live again");
}

/// Esc walks back through wizard steps; q is refused with a reason.
#[test]
fn wizard_esc_back_and_q_refusal() {
    let mut h = harness();
    h.load_fixtures();
    h.key(b"w");
    h.turns(2);
    h.key(&[0x0e]);
    h.turns(2);
    assert_eq!(h.ui.step.get_untracked(), 1);
    h.press_escape();
    assert_eq!(h.ui.step.get_untracked(), 0, "Esc steps back");
    h.key(b"q");
    let s = h.turns(2);
    assert!(
        s.contains("q quits in browse mode"),
        "q refused with reason:\n{s}"
    );
}

// =======================================================================
// M3 test verbs: the probe commands the screens send, the single-flight
// guard, and the Review evidence render.
// =======================================================================

/// `t` on Providers tests the SELECTED row — the gateway's per-row
/// verb. It could not be selected-row before: the old top table WAS
/// the api_keys section, so keyless lmstudio/ollama (the wizard's own
/// recommended targets) had no row to select, and the verb had to open
/// a picker over a list the screen did not show. The unified list gives
/// every provider a row, so the picker is gone. `g` (anywhere) still
/// sends the default-route generation. Each posts exactly one Probe.
#[test]
fn test_verbs_send_probe_commands() {
    use abstractcore_console::probes::ProbeKind;
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(2); // Providers
    h.drain_cmds();

    // A keyless local server — unreachable through the old picker-less
    // path, and the reason the picker existed at all.
    select_provider(&mut h, "lmstudio");
    h.key(b"t");
    h.turns(2);
    let cmds = h.drain_cmds();
    let [Cmd::Probe(spec)] = cmds.as_slice() else {
        panic!("expected exactly one Probe, got {cmds:?}");
    };
    let ProbeKind::ListModels { target, reach } = &spec.kind else {
        panic!("expected ListModels, got {spec:?}");
    };
    assert_eq!(target, "lmstudio", "the verb tests the SELECTED row");
    assert_eq!(
        reach.as_ref().map(|hp| hp.port),
        Some(1234),
        "the row's own base URL feeds the reach check: {reach:?}"
    );
    h.store.probe_busy.set(false);

    // The single-flight guard: while a probe runs, the verb refuses at
    // the door with the teaching notice.
    h.store.probe_busy.set(true);
    h.key(b"t");
    let s = h.turns(2);
    assert!(h.drain_cmds().is_empty(), "no probe queued while busy");
    assert!(s.contains("a test is already running"), "{s}");
    h.store.probe_busy.set(false);

    // A stored connection answers to `endpoint:<id>` — the name the
    // first column prints and a route's provider field takes.
    select_provider(&mut h, "endpoint:ovh-provider");
    h.key(b"t");
    h.turns(2);
    let cmds = h.drain_cmds();
    let [Cmd::Probe(spec)] = cmds.as_slice() else {
        panic!("expected exactly one Probe, got {cmds:?}");
    };
    let ProbeKind::ListModels { target, reach } = &spec.kind else {
        panic!("expected ListModels, got {spec:?}");
    };
    assert_eq!(target, "endpoint:ovh-provider");
    // The fixture profile is httpS — the console never speaks TLS, so
    // the reach check honestly stays out (CLI-only verdict). The http
    // lane is pinned in probes::tests::endpoints_config_first_then_….
    assert!(reach.is_none(), "https base_url must NOT be TCP-probed");

    // send_probe latches probe_busy SYNCHRONOUSLY (M3 review P2-2 —
    // waiting for the worker's begin-post left queued probes invisible
    // to the guard); with no worker in this harness, completion is
    // simulated by clearing it.
    assert!(h.store.probe_busy.get_untracked(), "send latches the guard");
    h.store.probe_busy.set(false);

    // g from any screen: the default-route generation.
    h.key(b"g");
    h.turns(2);
    let cmds = h.drain_cmds();
    let [Cmd::Probe(spec)] = cmds.as_slice() else {
        panic!("expected exactly one Probe, got {cmds:?}");
    };
    assert!(
        matches!(
            &spec.kind,
            ProbeKind::Generate {
                provider: None,
                model: None
            }
        ),
        "{spec:?}"
    );
}

/// `t` on Routes checks the SELECTED route's model against the live
/// list; unset routes refuse with a reason instead of probing nothing.
#[test]
fn route_test_verb_checks_membership_or_refuses() {
    use abstractcore_console::probes::ProbeKind;
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(3); // Routes
    h.drain_cmds();

    h.key(b"t");
    h.turns(2);
    let cmds = h.drain_cmds();
    let [Cmd::Probe(spec)] = cmds.as_slice() else {
        panic!("expected exactly one Probe, got {cmds:?}");
    };
    let ProbeKind::RouteCheck {
        capability,
        provider,
        model,
        ..
    } = &spec.kind
    else {
        panic!("expected RouteCheck, got {spec:?}");
    };
    assert!(!capability.is_empty() && !provider.is_empty() && !model.is_empty());

    // An unset route: selection moved to a row with no provider/model
    // resolves to a refusal notice, zero commands.
    let unset_idx = h.store.routes.with_untracked(|r| {
        r.ready()
            .and_then(|d| d.rows.iter().position(|row| row.provider.is_none()))
    });
    if let Some(idx) = unset_idx {
        h.ui.route_sel.set(idx);
        h.turns(1);
        h.key(b"t");
        let s = h.turns(2);
        assert!(h.drain_cmds().is_empty(), "unset route sends nothing");
        assert!(s.contains("nothing to test"), "{s}");
    }
}

/// The pair editor's model picker: a prefilled provider kicks
/// discovery at OPEN, and once the domain holds models the row is a
/// Combobox filtered to the pair's class — embedding models for the
/// embeddings pair, with the hidden generative count named.
#[test]
fn pair_editor_populates_a_class_filtered_model_picker() {
    let mut h = harness();
    h.load_fixtures();

    // Discovery already known: mixed lmstudio list (2 embedding-shaped,
    // 2 generative).
    h.store.models.update(|m| {
        m.insert(
            "lmstudio".into(),
            Loadable::Ready(vec![
                "text-embedding-qwen3-embedding-0.6b".into(),
                "gemma-3-1b-it".into(),
                "bge-small-en-v1.5".into(),
                "granite-4.1-3b".into(),
            ]),
        );
    });
    h.goto_screen(5); // Embeddings; row 0 = provider (the pair field)
    h.drain_cmds();
    h.key(b"e");
    let s = h.turns(3);
    assert!(
        s.contains("Embeddings (legacy pair"),
        "pair editor opens:\n{s}"
    );
    assert!(
        s.contains("2 embedding models · 2 other hidden"),
        "class filter + hidden count:\n{s}"
    );
    // The CURRENT model (fixture pair) displays as the picker value.
    assert!(
        s.contains("text-embedding-qwen3-embedding-0.6b"),
        "prefilled value visible:\n{s}"
    );
    assert!(
        h.drain_cmds().is_empty(),
        "known discovery is not re-kicked"
    );

    // Second editor with NO discovery: the open KICKS it and the row
    // stays a typeable input with the loading state named.
    let mut h2 = harness();
    h2.load_fixtures();
    h2.goto_screen(5);
    h2.drain_cmds();
    h2.key(b"e");
    let s = h2.turns(3);
    assert!(s.contains("discovering"), "kick at open shows:\n{s}");
    let cmds = h2.drain_cmds();
    assert!(
        cmds.iter()
            .any(|c| matches!(c, Cmd::LoadModels { provider } if provider == "lmstudio")),
        "prefilled provider kicks discovery at open: {cmds:?}"
    );

    // Discovery landing WHILE the form is open (the live sequence):
    // the row swaps input → picker in place; the MODAL SURVIVES.
    h2.store.models.update(|m| {
        m.insert(
            "lmstudio".into(),
            Loadable::Ready(vec![
                "text-embedding-qwen3-embedding-0.6b".into(),
                "gemma-3-1b-it".into(),
            ]),
        );
    });
    let s = h2.turns(3);
    assert!(
        s.contains("Embeddings (legacy pair"),
        "the modal survives the domain update:\n{s}"
    );
    assert!(
        s.contains("1 embedding models · 1 other hidden"),
        "row swapped to the filtered picker:\n{s}"
    );
}

/// Routes-lane reach parity (M3 review P2-4): an `endpoint:<id>` route
/// with no route-level base_url resolves the PROFILE's http endpoint
/// for the TCP disambiguation — the same target must not give weaker
/// evidence from Routes than from the Providers picker.
#[test]
fn route_test_resolves_endpoint_profile_reach() {
    use abstractcore_console::probes::ProbeKind;
    let mut h = harness();
    h.load_fixtures();
    h.store
        .routes
        .set(Loadable::Ready(RoutesData::from_value(&json!({
            "ok": true, "config_file": "/tmp/console-test/abstractcore.json",
            "routes": [
                {"key": "input.text", "kind": "input", "modality": "text",
                 "label": "Text Input", "provider": "endpoint:local-lab",
                 "model": "m1", "configured": true, "source": "configured"},
            ]
        }))));
    h.store
        .profiles
        .set(Loadable::Ready(ProfilesData::from_value(&json!({
            "ok": true, "config_file": "/tmp/console-test/abstractcore.json",
            "profiles": [
                {"id": "local-lab", "display_name": "Lab", "description": "",
                 "provider_family": "lmstudio", "base_url": "http://localhost:9999/v1",
                 "api_key_set": false, "api_key_fingerprint": null,
                 "api_key_env_var": "", "allowed_models": [], "enabled": true}
            ]
        }))));
    h.goto_screen(3);
    h.drain_cmds();
    h.key(b"t");
    h.turns(2);
    let cmds = h.drain_cmds();
    let [Cmd::Probe(spec)] = cmds.as_slice() else {
        panic!("expected exactly one Probe, got {cmds:?}");
    };
    let ProbeKind::RouteCheck {
        provider, reach, ..
    } = &spec.kind
    else {
        panic!("expected RouteCheck, got {spec:?}");
    };
    assert_eq!(provider, "endpoint:local-lab");
    let hp = reach
        .as_ref()
        .expect("profile base_url feeds the reach check");
    assert_eq!((hp.host.as_str(), hp.port), ("localhost", 9999));
}

/// Review renders the latest evidence per target with honest verdicts —
/// and an empty state that teaches the verbs.
#[test]
fn review_renders_test_evidence() {
    use abstractcore_console::probes::{TestResult, Verdict};
    let mut h = harness();
    h.load_fixtures();
    let s = h.goto_screen(7);
    assert!(s.contains("no tests run yet"), "teaching empty state:\n{s}");

    h.store.record_test(TestResult {
        when: "12:00:01Z".into(),
        label: "test lmstudio".into(),
        verdict: Verdict::Proven,
        detail: "48 models served · e.g. gemma-3-1b-it".into(),
    });
    h.store.record_test(TestResult {
        when: "12:00:02Z".into(),
        label: "generation test (default route)".into(),
        verdict: Verdict::NotProven,
        detail: "the CLI reports success with ZERO models".into(),
    });
    let s = h.turns(3);
    assert!(s.contains("✓ proven") && s.contains("48 models"), "{s}");
    assert!(s.contains("? NOT PROVEN"), "{s}");

    // A re-test REPLACES its prior entry (latest evidence per target).
    h.store.record_test(TestResult {
        when: "12:00:03Z".into(),
        label: "test lmstudio".into(),
        verdict: Verdict::Failed,
        detail: "boom".into(),
    });
    let s = h.turns(3);
    assert!(!s.contains("48 models"), "stale evidence replaced:\n{s}");
    assert!(s.contains("✗ FAILED"), "{s}");
    let count = h.store.tests.with_untracked(|t| t.len());
    assert_eq!(count, 2, "one entry per label");
}

// =======================================================================
// 0.3.0 posture: hover ink
// =======================================================================

/// Grid position (col, row) of the first occurrence of `needle` in a
/// `to_text()` dump — the text and the cell grid share coordinates.
fn find_text(screen: &str, needle: &str) -> Option<(i32, i32)> {
    screen.lines().enumerate().find_map(|(row, line)| {
        line.find(needle).map(|byte_col| {
            let col = line[..byte_col].chars().count();
            (col as i32, row as i32)
        })
    })
}

/// The engine has ALWAYS drawn Button hover ink; before 0.3.0 nothing
/// armed motion-with-no-button-held, so it never fired. Two halves,
/// and they guard DIFFERENT things — verified by flipping the flag off
/// and watching which assertion moved:
///
///   1. the armed mouse mode — the ONLY half that catches `hover_ink`
///      being dropped from the RunConfig;
///   2. the Save button's ink under the pointer — the widget-side
///      visual. `push_input` feeds the parser directly, so this half
///      passes even with the flag off (a real terminal, not the
///      harness, is what withholds the motion report). It guards the
///      ink, never the arming — do not read a green (2) as (1).
#[test]
fn hover_ink_is_armed_and_buttons_light_under_the_pointer() {
    let mut h = harness();
    h.load_fixtures();

    // Half 1 — RunConfig::hover_ink reached the terminal as mode 1003.
    // ButtonDrag (the default) would deliver motion only while a button
    // is held, which is exactly the state a hover never has.
    assert_eq!(
        h.term.enter_options().map(|o| o.mouse),
        Some(abstracttui::term::MouseMode::AnyMotion),
        "hover_ink must arm AnyMotion (1003), not the ButtonDrag default"
    );

    // Half 2 — the scalar editor's Save/Cancel row: the crate's densest
    // button surface, and the one a user meets on every write.
    h.goto_screen(4);
    h.ui.media_sel.set(12);
    h.key(b"e");
    let s = h.turns(2);
    let (col, row) = find_text(&s, "Save").unwrap_or_else(|| panic!("Save renders:\n{s}"));
    let ink_cold = h.term.screen().cell(col, row).expect("Save cell").paint.fg;

    // SGR motion, NO button held (the 1003 report), 1-based coords.
    h.key(format!("\x1b[<35;{};{}M", col + 1, row + 1).as_bytes());
    h.turns(2);
    let ink_hot = h.term.screen().cell(col, row).expect("Save cell").paint.fg;
    assert_ne!(
        ink_cold, ink_hot,
        "the hovered Save button shifts ink (accent garnish)"
    );

    // Hover is a garnish, not a latch: leaving restores the cold ink.
    h.key(b"\x1b[<35;1;1M");
    h.turns(2);
    let ink_left = h.term.screen().cell(col, row).expect("Save cell").paint.fg;
    assert_eq!(
        ink_cold, ink_left,
        "ink restores when the pointer leaves the button"
    );

    // The modal survived the whole gesture — hover must never disturb
    // the form it garnishes.
    let s = h.turns(1);
    assert!(s.contains("Edit video.max_frames"), "form intact:\n{s}");
}

// =======================================================================
// Row activation: Enter / Space / double-click open the SAME editor as
// the screen's edit verb, on every table that has one.
// =======================================================================

/// Position of a TABLE ROW whose first cell is `cell` — the row's own
/// line, not the first place the text happens to appear. Notices and
/// refusals quote route keys, so a plain substring search finds prose
/// and clicks the wrong line.
fn find_row(screen: &str, cell: &str) -> Option<(i32, i32)> {
    screen.lines().enumerate().find_map(|(row, line)| {
        let indent = line.len() - line.trim_start_matches([' ', '│']).len();
        let rest = &line[indent..];
        let after = rest.strip_prefix(cell)?;
        // The cell must END here — `input.text` must not match the
        // `input.text.foo` row, and column padding follows a real cell.
        if after.starts_with(' ') || after.is_empty() {
            Some((indent as i32, row as i32))
        } else {
            None
        }
    })
}

impl Harness {
    /// A true double-click on a row: press 1 selects, press 2 (inside
    /// the chain's timing window) activates. SGR press+release pairs,
    /// 1-based coords — the same bytes a terminal sends.
    fn double_click(&mut self, col: i32, row: i32) {
        let (cx, cy) = (col + 1, row + 1);
        for _ in 0..2 {
            self.key(format!("\x1b[<0;{cx};{cy}M").as_bytes()); // press
            self.key(format!("\x1b[<0;{cx};{cy}m").as_bytes()); // release
        }
        self.turns(2);
    }
}

/// Routes was the screen with NO `on_activate` at all: the footer
/// promised "Enter/e edit route" and neither Enter nor a double-click
/// did anything. Both triggers must now reach the same editor `e` does.
#[test]
fn routes_rows_activate_by_enter_and_double_click() {
    for (label, activate) in [
        (
            "enter",
            &(|h: &mut Harness| h.key(b"\r")) as &dyn Fn(&mut Harness),
        ),
        ("double-click", &|h: &mut Harness| {
            let s = h.turns(1);
            let (c, r) = find_row(&s, "input.text").expect("input.text row on screen");
            h.double_click(c, r);
        }),
    ] {
        let mut h = harness();
        h.load_fixtures();
        h.goto_screen(3);
        h.ui.route_sel.set(0); // input.text — editable
        h.turns(1);
        activate(&mut h);
        let s = h.turns(2);
        assert!(
            s.contains("Route — Text Input (input.text)"),
            "{label} opens the route editor:\n{s}"
        );
    }
}

/// Activation is the `e` verb, so it inherits every refusal — a
/// double-click on the output.text alias must teach, not open a form
/// that would write to the wrong route.
#[test]
fn activation_inherits_the_edit_refusals() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(3);
    h.ui.route_sel.set(3); // output.text — the alias
    h.turns(1);
    h.key(b"\r");
    let s = h.turns(2);
    assert!(
        s.contains("output.text derives from input.text — edit that route instead"),
        "Enter refuses the derived row with the same teaching as e:\n{s}"
    );
    assert!(
        !s.contains("Route — Text Output"),
        "no editor opened for a read-only row:\n{s}"
    );
}

/// Table cells must carry no double-width emoji. The alias row's
/// "not editable" marker was `🔒` U+1F512 (Emoji=Yes, 2 cells): the
/// engine measured 2, terminals drew something else, and every column
/// after it on that row slid out of alignment — the one visibly broken
/// row on the Routes screen. `⊘` U+2298 is width 1 in both
/// unicode-width conventions and emoji-data never touches its block.
#[test]
fn locked_route_marker_is_not_a_double_width_emoji() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.goto_screen(3);
    assert!(
        !s.contains('\u{1F512}'),
        "no padlock emoji in the routes table:\n{s}"
    );
    let (_, row) = find_row(&s, "output.text").expect("the alias row renders");
    let line = s.lines().nth(row as usize).expect("row line");
    assert!(
        line.contains('\u{2298}'),
        "the alias row still marks itself locked:\n{line}"
    );
    // Alignment is the point: the marked row's `state` cell must start
    // in the same screen column as an unmarked row's.
    let state_x = |row_key: &str, state: &str| -> usize {
        let (_, r) = find_row(&s, row_key).expect("row");
        let l = s.lines().nth(r as usize).expect("line");
        let byte = l.find(state).unwrap_or_else(|| panic!("{state} in {l:?}"));
        l[..byte].chars().count()
    };
    assert_eq!(
        state_x("output.text", "derived ← input.text"),
        state_x("output.voice", "configured"),
        "the marked row's state column lines up with an unmarked row's:\n{s}"
    );
}

/// `a` ADDS A CONNECTION — "we should have a way to configure as many
/// as necessary, like in the gateway console". The write lands in
/// CORE's own store: `config set-provider <id>` writes
/// `provider_profiles.profiles.<id>`, and the spec verifies by re-read
/// that the profile exists afterwards.
#[test]
fn add_connection_writes_a_provider_profile_to_core() {
    use abstractcore_console::writes::{Arg, Expect, WriteVerb};
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(2);
    h.drain_cmds();

    h.key(b"a");
    let s = h.turns(2);
    assert!(
        s.contains("Add a provider connection (endpoint:<id>)"),
        "the create door says what it creates:\n{s}"
    );

    // Tab order: id, family, base URL, API key, clear-key, display
    // name, description, enabled, [Save].
    h.type_text("paritytest");
    h.turns(1);
    h.key(b"\t");
    h.turn();
    // The family select opens with a PLACEHOLDER — never a fabricated
    // choice; `openai-compatible` is the 5th of PROFILE_FAMILIES.
    h.type_text("\r");
    h.turns(2);
    for _ in 0..5 {
        h.key(b"\x1b[B");
        h.turn();
    }
    h.type_text("\r");
    h.turns(2);
    h.key(b"\t");
    h.turn();
    h.type_text("http://127.0.0.1:1234/v1");
    h.turns(2);
    for _ in 0..6 {
        h.key(b"\t");
        h.turn();
    }
    h.type_text("\r"); // Save
    h.turns(2);

    let cmds = h.drain_cmds();
    let [Cmd::Write(spec)] = cmds.as_slice() else {
        panic!("expected exactly one Write, got {cmds:?}");
    };
    let [WriteVerb::Cli(args)] = spec.verbs.as_slice() else {
        panic!("expected one CLI verb, got {:?}", spec.verbs);
    };
    let argv: Vec<&str> = args.iter().map(Arg::value).collect();
    assert_eq!(
        argv,
        vec![
            "config",
            "set-provider",
            "paritytest",
            "--family",
            "openai-compatible",
            "--base-url",
            "http://127.0.0.1:1234/v1",
            "--enabled",
        ],
        "the add-connection argv writes CORE's provider_profiles"
    );
    assert_eq!(
        spec.expects,
        vec![Expect::ProfileExists {
            id: "paritytest".into()
        }],
        "the write proves itself by re-reading the store"
    );
}

/// The profiles table had selection but no activation — `e` worked,
/// Enter and double-click did not.
#[test]
fn profile_rows_activate_into_the_profile_editor() {
    let mut h = providers_harness();
    h.load_fixtures();
    h.goto_screen(2);
    let s = h.turns(1);
    // The row's first cell is the PROVIDER NAME — `endpoint:<id>`, the
    // spelling a route's provider field takes and the gateway console's
    // column too.
    let (c, r) = find_row(&s, "endpoint:ovh-provider").expect("profile row on screen");
    h.double_click(c, r);
    let s = h.turns(2);
    // Assert on the EDITOR's own title — the row's id is on screen
    // either way, so `contains("ovh-provider")` alone would pass with
    // no editor at all.
    assert!(
        s.contains("Edit profile ovh-provider"),
        "the profile editor opened:\n{s}"
    );
}

/// The section screens (Model/Media/Embeddings/Server/Logging) share
/// one table — activation there opens the field editor.
#[test]
fn section_field_rows_activate_into_the_field_editor() {
    let mut h = harness();
    h.load_fixtures();
    h.goto_screen(4);
    h.ui.media_sel.set(12); // video.max_frames — a scalar editor
    h.turns(1);
    h.key(b"\r");
    let s = h.turns(2);
    assert!(
        s.contains("Edit video.max_frames"),
        "Enter opens the field editor:\n{s}"
    );
}

/// The disposal bug behind the whole class: activation used to open the
/// modal on the DYN's scope, so the next config re-render (a reload
/// landing, a write completing) disposed the scope and took the open
/// form with it. Editing then silently lost the user's typing. The
/// modal belongs to the page scope, which outlives data churn.
///
/// This is the regression the `e` verb never had — it always captured
/// the page scope — which is exactly why it went unnoticed.
#[test]
fn a_form_opened_by_activation_survives_a_reload() {
    // Every screen whose activation opens a form, driven by Enter.
    let cases: [(usize, Option<usize>, &str); 3] = [
        (2, None, "Secret — api_keys."),        // providers / api_keys
        (3, Some(0), "Route — Text Input"),     // routes
        (4, Some(12), "Edit video.max_frames"), // media / section field
    ];
    for (screen, sel, needle) in cases {
        let mut h = harness();
        h.load_fixtures();
        h.goto_screen(screen);
        if let Some(i) = sel {
            match screen {
                3 => h.ui.route_sel.set(i),
                _ => h.ui.media_sel.set(i),
            }
            h.turns(1);
        }
        h.key(b"\r");
        let s = h.turns(2);
        assert!(s.contains(needle), "screen {screen} form opened:\n{s}");

        // A reload landing mid-edit re-renders the config dyn.
        h.store
            .cfg
            .set(Loadable::Ready(mirror_of(config_fixture_value())));
        h.store
            .routes
            .set(Loadable::Ready(RoutesData::from_value(&routes_fixture())));
        let s = h.turns(3);
        assert!(
            s.contains(needle),
            "screen {screen} form SURVIVES the reload:\n{s}"
        );
    }
}

// =======================================================================
// Capture minting (evidence artifacts, not assertions): run on demand
// with `cargo test --test headless_ui mint_captures -- --ignored`.
// Writes deterministic SVGs of the fixture-loaded screens into
// docs/captures/ for reports.
// =======================================================================

#[test]
#[ignore = "mints report artifacts; run explicitly"]
fn mint_captures() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/captures");
    std::fs::create_dir_all(&dir).expect("captures dir");
    let mut h = harness_sized(Size::new(110, 30));
    h.load_fixtures();
    for (screen, name) in [(0usize, "m1-overview"), (3, "m1-routes"), (6, "m1-server")] {
        h.goto_screen(screen);
        let shot = h.term.screen().screenshot();
        shot.write_svg(dir.join(format!("{name}.svg")))
            .expect("svg");
    }
    // The corrupt refusal — the state worth showing in every report.
    h.store.cfg.set(Loadable::Ready(ConfigMirror {
        path: test_path(),
        state: FileState::Corrupt {
            error: "expected `,` at line 3 column 7".into(),
            backups: vec!["abstractcore.json.corrupt-20260725-080000.bak".into()],
        },
        loaded_at: "12:00:00Z".into(),
    }));
    h.goto_screen(0);
    let shot = h.term.screen().screenshot();
    shot.write_svg(dir.join("m1-corrupt.svg")).expect("svg");

    // M2: the wizard walk and an open typed editor.
    let mut h = harness_sized(Size::new(110, 30));
    h.load_fixtures();
    h.key(b"w");
    h.key(&[0x0e]); // Ctrl+N → step 2: the default-model phase
    h.turns(3);
    let shot = h.term.screen().screenshot();
    shot.write_svg(dir.join("m2-wizard-model.svg"))
        .expect("svg");

    let mut h = harness_sized(Size::new(110, 30));
    h.load_fixtures();
    h.goto_screen(4); // Media
    h.turns(2);
    for _ in 0..12 {
        h.key(b"\x1b[B"); // down to video.max_frames — a scalar editor
    }
    h.key(b"e");
    h.turns(3);
    let shot = h.term.screen().screenshot();
    shot.write_svg(dir.join("m2-editor.svg")).expect("svg");

    // M3: the Review evidence surface with all three verdicts.
    let mut h = harness_sized(Size::new(110, 30));
    h.load_fixtures();
    for r in [
        abstractcore_console::probes::TestResult {
            when: "12:00:01Z".into(),
            label: "test lmstudio".into(),
            verdict: abstractcore_console::probes::Verdict::Proven,
            detail: "48 models available · e.g. gemma-3-1b-it".into(),
        },
        abstractcore_console::probes::TestResult {
            when: "12:00:07Z".into(),
            label: "generation test (default route)".into(),
            verdict: abstractcore_console::probes::Verdict::Proven,
            detail: "lmstudio/gemma-3-1b-it — replied in 3s: “PONG”".into(),
        },
        abstractcore_console::probes::TestResult {
            when: "12:00:12Z".into(),
            label: "test ollama".into(),
            verdict: abstractcore_console::probes::Verdict::NotProven,
            detail: "TCP localhost:11434 → Connection refused (os error 61) — the server \
                     looks DOWN; the CLI reports success with ZERO models (also its answer \
                     for a dead server)"
                .into(),
        },
        abstractcore_console::probes::TestResult {
            when: "12:00:15Z".into(),
            label: "test route input.text".into(),
            verdict: abstractcore_console::probes::Verdict::Failed,
            detail: "model ghost-9b is NOT among the 48 the provider serves — edit the \
                     route (e) and pick from the live list — lmstudio/ghost-9b"
                .into(),
        },
    ] {
        h.store.record_test(r);
    }
    h.goto_screen(7);
    h.turns(2);
    let shot = h.term.screen().screenshot();
    shot.write_svg(dir.join("m3-review-evidence.svg"))
        .expect("svg");
}

// =======================================================================
// The chrome-survival matrix (born-knowing lesson #1): all screens ×
// the definition-of-done sizes, WITH heavy fixtures — the header, tab
// bar and footer hints must never be flex-crushed by content.
// =======================================================================

/// The refusal states carry safety copy — it must survive the tightest
/// chartered size too (review audit #6).
#[test]
fn corrupt_refusal_survives_tight_size() {
    let mut h = harness_sized(Size::new(60, 16));
    h.store.cfg.set(Loadable::Ready(ConfigMirror {
        path: test_path(),
        state: FileState::Corrupt {
            error: "expected `,` at line 3 column 7".into(),
            backups: vec![
                "abstractcore.json.corrupt-20260725-080000.bak".into(),
                "abstractcore.json.corrupt-20260724-120000.bak".into(),
                "abstractcore.json.bak-repair-143715".into(),
            ],
        },
        loaded_at: "12:00:00Z".into(),
    }));
    let s = h.turns(3);
    let lines: Vec<&str> = s.lines().collect();
    assert!(
        lines[0].contains("AbstractCore Console"),
        "chrome survives:\n{s}"
    );
    assert!(
        s.contains("will NOT write"),
        "the refusal line survives 60x16:\n{s}"
    );
}

#[test]
fn chrome_survives_every_screen_at_every_size() {
    for (w, hgt) in [(80u16, 24u16), (100, 24), (60, 16)] {
        let mut h = harness_sized(Size::new(w as i32, hgt as i32));
        h.load_fixtures();
        for screen in 0..ui::SCREENS.len() {
            let s = h.goto_screen(screen);
            let lines: Vec<&str> = s.lines().collect();
            assert!(
                lines
                    .first()
                    .map(|l| l.contains("AbstractCore Console"))
                    .unwrap_or(false),
                "title bar at row 0 ({w}x{hgt} screen={screen}):\n{s}"
            );
            // The strip windows around the active tab at narrow widths
            // — the ACTIVE label is the one always guaranteed visible.
            let active_label = format!("{} {}", ui::screen_key(screen), ui::SCREENS[screen]);
            assert!(
                lines
                    .get(1)
                    .map(|l| l.contains(&active_label))
                    .unwrap_or(false),
                "tab bar at row 1 shows {active_label} ({w}x{hgt} screen={screen}):\n{s}"
            );
            let hint_row = lines.last().unwrap_or(&"");
            assert!(
                hint_row.contains("1-9,0"),
                "footer hints at the last row ({w}x{hgt} screen={screen}):\n{s}"
            );
        }
    }
}

// =======================================================================
// WEIGHTS: the `d` verb (model downloads)
// =======================================================================

/// The weights column speaks the SAME four words as the gateway console
/// and the gateway TUI — and there is NO banner, because every route on
/// this machine is answered.
///
/// The absent artifact here is the recommended text build on a machine
/// that routes text at its own model. The column still reports it
/// honestly (that route's own weights are genuinely not downloaded); what
/// must not happen is the screen presenting it as a shortfall the
/// operator is expected to fix.
#[test]
fn routes_screen_shows_weight_availability_and_no_banner_when_every_route_is_answered() {
    let mut h = harness_sized(Size::new(150, 40));
    h.load_fixtures();
    let s = h.goto_screen(3);
    assert!(
        !s.contains("no model yet") && !s.contains("recommended:"),
        "a fully routed machine is never told it is short of a model:\n{s}"
    );
    assert!(
        s.contains("not downloaded"),
        "absent weights read plainly:\n{s}"
    );
    assert!(
        s.contains("installed"),
        "present weights read plainly:\n{s}"
    );
    assert!(s.contains("weights"), "the column is labelled:\n{s}");
    assert!(
        s.contains("download weights"),
        "the hint row offers the verb on THIS screen:\n{s}"
    );
    // The unconfigured route carries no weights word at all: an absent
    // answer must not read as an answer.
    assert!(
        !s.contains("output.image  not downloaded"),
        "an unconfigured route is not a missing download:\n{s}"
    );
}

/// ...and the machine the banner DOES exist for: a route with nothing
/// routed to it, whose recommended model is not on disk. It names the
/// route, names the ARTIFACT (`@4bit`, not the served id a route would
/// store), and keeps the actionable verb.
#[test]
fn routes_screen_banners_only_the_routes_with_no_model_at_all() {
    let mut h = harness_sized(Size::new(150, 40));
    h.load_fixtures();
    h.store
        .availability
        .set(Loadable::Ready(AvailabilityData::from_value(
            &availability_fixture_fresh_install(),
        )));
    let s = h.goto_screen(3);
    assert!(
        s.contains("1 route with no model yet"),
        "the banner counts ROUTES that need one, not catalog entries:\n{s}"
    );
    assert!(
        s.contains("input.text"),
        "it names the route the operator has to answer:\n{s}"
    );
    assert!(
        s.contains("qwen/qwen3.5-9b@4bit"),
        "the banner names the ARTIFACT, not the served id:\n{s}"
    );
    assert!(
        s.contains("w downloads"),
        "the actionable verb survives the elastic list:\n{s}"
    );
}

/// `d` on an ABSENT row confirms first, names the artifact and the
/// provider, and only then sends the download — the one command in this
/// console that spends gigabytes never fires on a single keystroke.
#[test]
fn w_confirms_then_downloads_the_recommended_artifact() {
    let mut h = harness_sized(Size::new(150, 40));
    h.load_fixtures();
    h.goto_screen(3);
    h.drain_cmds();

    h.ui.route_sel.set(0); // input.text — weights absent
    h.key(b"w");
    let s = h.turns(2);
    assert!(
        s.contains("Download qwen/qwen3.5-9b@4bit with lmstudio"),
        "the confirm names artifact and provider:\n{s}"
    );
    assert!(
        h.drain_cmds().is_empty(),
        "nothing is downloaded before the operator confirms"
    );
    // Danger confirms default to the SAFE option; move to Download.
    h.key(b"\x1b[A");
    h.turn();
    h.key(b"\r");
    h.turns(2);
    let dbg = format!("{:?}", h.drain_cmds());
    assert!(
        dbg.contains("DownloadModel") && dbg.contains("qwen/qwen3.5-9b@4bit"),
        "the download names the artifact: {dbg}"
    );
    assert!(
        dbg.contains("LoadAvailability"),
        "the weights are re-probed right after: {dbg}"
    );
}

/// The three refusals, each with its reason — an installed model, a
/// provider with nothing to fetch, and an `unknown` answer. `unknown`
/// is the important one: guessing there spends the operator's disk.
#[test]
fn w_refuses_with_a_reason_instead_of_guessing() {
    let mut h = harness_sized(Size::new(150, 40));
    h.load_fixtures();
    h.goto_screen(3);

    h.ui.route_sel.set(4); // output.voice — installed
    h.key(b"w");
    let s = h.turns(2);
    assert!(s.contains("already installed"), "installed refusal:\n{s}");
    assert!(
        h.drain_cmds().is_empty(),
        "no download for an installed model"
    );

    h.ui.route_sel.set(5); // embedding.text — unknown
    h.key(b"w");
    let s = h.turns(2);
    assert!(
        s.contains("availability is unknown"),
        "unknown is never treated as absent:\n{s}"
    );
    assert!(
        h.drain_cmds().is_empty(),
        "no download on an unknown answer"
    );

    h.ui.route_sel.set(2); // input.video — no weights row at all
    h.key(b"w");
    let s = h.turns(2);
    assert!(
        s.contains("no weight information yet"),
        "an unprobed route says so:\n{s}"
    );
    assert!(h.drain_cmds().is_empty(), "no download without evidence");
}

/// The routes grid AS RENDERED: the header row and every data row under
/// it, up to the first blank line. Row LABELS belong to the row model;
/// this helper only cares which cells the width policy drew.
fn grid_rows(screen: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut inside = false;
    for l in screen.lines() {
        if l.trim_start().starts_with("route ") {
            inside = true;
            continue;
        }
        if inside {
            if l.trim().is_empty() {
                break;
            }
            out.push(l.to_string());
        }
    }
    out
}

/// THE OPERATOR'S BUG REPORT, rendered: "don't truncate the text in the
/// column when not necessary".
///
/// A 200-cell terminal has room for every model artifact and source
/// module the fixture carries — so the routes grid must print them
/// WHOLE. Before `ui::widths` this screen spent constants (`Cells(30)`,
/// `Cells(20)`, `ellipsize(model, 40)`) and handed the slack to a Flex
/// model column, so `text-embedding-qwen3-embedding-0.6b` and
/// `abstractcore.capability_defaults` wore ellipses beside seventy blank
/// cells.
#[test]
fn routes_grid_prints_whole_names_when_the_terminal_has_room() {
    let mut h = harness_sized(Size::new(200, 40));
    h.load_fixtures();
    let s = h.goto_screen(3);
    for whole in [
        "text-embedding-qwen3-embedding-0.6b",
        "abstractcore.capability_defaults",
        "covered by input.text",
    ] {
        assert!(s.contains(whole), "{whole:?} must print whole at 200:\n{s}");
    }
    // Not one cut anywhere in the grid — the banner above may still
    // elide an open-ended list; the GRID has no excuse at this width.
    let grid = grid_rows(&s);
    assert!(grid.len() >= 20, "the grid rendered:\n{s}");
    assert!(
        !grid.iter().any(|l| l.contains('\u{2026}')),
        "no ellipsis belongs in a 200-cell grid:\n{}",
        grid.join("\n")
    );
}

/// And when the terminal is genuinely too narrow, the cut keeps the end
/// that tells rows apart. `text-embedding-qwen3-embedding-0.6b` is the
/// fixture's long artifact: head-first it renders as its neighbours'
/// twin (`text-embed…`), middle-first it still ends in the size tag that
/// says WHICH embedding model this route runs.
#[test]
fn narrow_routes_grid_keeps_the_discriminating_tail() {
    let mut h = harness_sized(Size::new(84, 40));
    h.load_fixtures();
    let s = h.goto_screen(3);
    let row = grid_rows(&s)
        .into_iter()
        .find(|l| l.contains("embedding") && l.contains("0.6b"))
        .unwrap_or_else(|| panic!("no embedding row survived:\n{s}"));
    assert!(
        row.contains('\u{2026}'),
        "84 cells really is too narrow for this artifact: {row:?}"
    );
    assert!(
        row.contains("\u{2026}") && row.contains("embedding-0.6b"),
        "the discriminating tail survives the cut: {row:?}"
    );
    assert!(
        !row.contains("text-embedding-qwen3-embedding-0.6b"),
        "the cell really was cut (otherwise this test proves nothing): {row:?}"
    );
    // The closed vocabularies keep their whole word at every width.
    assert!(
        s.contains("not configured"),
        "the state vocabulary is not squeezed into nonsense:\n{s}"
    );
}

// =======================================================================
// MODELS (9) and ENGINES (0): the shared library screens over a mock
// transport answering with the contract A–E fixtures.
// =======================================================================

use abstractcore_console::transport::{
    ConsoleTransport, InstallLocation, ServerAction, TransportCaps, TransportError,
};

fn fixture(name: &str) -> Value {
    let text = match name {
        "host_profile" => include_str!("fixtures/host_profile.json"),
        "engines_status" => include_str!("fixtures/engines_status.json"),
        "model_catalog" => include_str!("fixtures/model_catalog.json"),
        "models_installed" => include_str!("fixtures/models_installed.json"),
        "job_running" => include_str!("fixtures/job_running.json"),
        "job_completed" => include_str!("fixtures/job_completed.json"),
        other => panic!("no fixture {other}"),
    };
    serde_json::from_str(text).expect("fixture parses")
}

/// The contract backend, in memory: answers every read from the
/// fixtures (filtering the catalog the way the real backend does),
/// records every call, and walks jobs through `polls`.
#[derive(Default)]
struct MockTransport {
    calls: Mutex<Vec<String>>,
    /// Successive `job()` answers; empty = the last job, completed.
    polls: Mutex<VecDeque<Value>>,
    last_job: Mutex<Option<Value>>,
    cancelled: Mutex<bool>,
    /// When set, `delete_model` refuses with this error.
    refuse_delete: Mutex<Option<TransportError>>,
    /// Downloads started so far (each gets its own id, like a backend).
    downloads: Mutex<u32>,
    /// Every started job by id (a poll answers about ITS subject).
    by_id: Mutex<std::collections::HashMap<String, Value>>,
    /// Optional verbs this backend claims (default: none, like a bare
    /// contract-H transport).
    caps: TransportCaps,
    /// Jobs whose polls answer this document unchanged (a PAUSED job
    /// stays paused until someone continues it).
    held: Mutex<std::collections::HashMap<String, Value>>,
    /// Replaces the engines fixture when set.
    engines_doc: Mutex<Option<Value>>,
    /// The capability-defaults document (`u` writes into it).
    defaults_doc: Mutex<Value>,
    /// Replaces the installed fixture when set (e.g. nothing installed).
    installed_doc: Mutex<Option<Value>>,
    /// Download jobs someone ELSE started (a "download all" group and its
    /// children): listed by the feed, answered by `download_job` only.
    foreign_downloads: Mutex<Vec<Value>>,
    /// When set, `engines_status` fails with this error.
    engines_error: Mutex<Option<TransportError>>,
}

impl MockTransport {
    fn record(&self, call: String) {
        self.calls.lock().unwrap().push(call);
    }

    fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }

    fn called(&self, prefix: &str) -> bool {
        self.calls().iter().any(|c| c.starts_with(prefix))
    }

    fn job_doc(kind: &str, status: &str, extra: Value) -> Value {
        let mut j = fixture("job_running");
        j["kind"] = json!(kind);
        j["status"] = json!(status);
        j["job_id"] = json!(format!("{kind}_1"));
        // Only the download fixture's own progress belongs to a download.
        if kind != "download" {
            j["log_tail"] = json!([]);
            j["downloaded_bytes"] = Value::Null;
            j["total_bytes"] = Value::Null;
        }
        if let Value::Object(m) = extra {
            for (k, v) in m {
                j[k] = v;
            }
        }
        j
    }

    fn started(&self, doc: Value) -> Result<Value, TransportError> {
        *self.last_job.lock().unwrap() = Some(doc.clone());
        if let Some(id) = doc["job_id"].as_str() {
            self.by_id
                .lock()
                .unwrap()
                .insert(id.to_string(), doc.clone());
        }
        Ok(doc)
    }
}

impl ConsoleTransport for MockTransport {
    fn host_profile(&self) -> Result<Value, TransportError> {
        self.record("host_profile".into());
        Ok(fixture("host_profile"))
    }
    fn engines_status(&self, probe: bool) -> Result<Value, TransportError> {
        self.record(format!("engines_status probe={probe}"));
        if let Some(e) = self.engines_error.lock().unwrap().clone() {
            return Err(e);
        }
        Ok(self
            .engines_doc
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| fixture("engines_status")))
    }
    fn models_catalog(
        &self,
        q: &str,
        engine: Option<&str>,
        fits_only: bool,
    ) -> Result<Value, TransportError> {
        self.record(format!(
            "catalog q={q} engine={} fits={fits_only}",
            engine.unwrap_or("-")
        ));
        let mut c = fixture("model_catalog");
        let q = q.to_lowercase();
        let rows: Vec<Value> = c["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| q.is_empty() || r["id"].as_str().unwrap().contains(&q))
            .map(|r| {
                let mut r = r.clone();
                let arts: Vec<Value> = r["artifacts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|a| engine.is_none_or(|e| a["provider"] == e))
                    .filter(|a| {
                        !fits_only || matches!(a["fit"]["verdict"].as_str(), Some("fits" | "tight"))
                    })
                    .cloned()
                    .collect();
                r["artifacts"] = json!(arts);
                r
            })
            .collect();
        c["rows"] = json!(rows);
        Ok(c)
    }
    fn models_installed(&self, provider: Option<&str>) -> Result<Value, TransportError> {
        self.record(format!("installed provider={}", provider.unwrap_or("-")));
        Ok(self
            .installed_doc
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| fixture("models_installed")))
    }
    fn start_download(
        &self,
        provider: &str,
        artifact: &str,
        expected_bytes: Option<u64>,
    ) -> Result<Value, TransportError> {
        self.record(format!("download {provider} {artifact}"));
        self.record(format!(
            "expected_bytes {provider} {artifact} {}",
            expected_bytes
                .map(|n| n.to_string())
                .unwrap_or_else(|| "-".into())
        ));
        let n = {
            let mut d = self.downloads.lock().unwrap();
            *d += 1;
            *d
        };
        self.started(Self::job_doc(
            "download",
            "running",
            json!({"provider": provider, "artifact": artifact, "percent": 0.0,
                   "downloaded_bytes": 0, "message": "pulling manifest",
                   "job_id": format!("download_{n}")}),
        ))
    }
    fn delete_model(
        &self,
        provider: &str,
        artifact: &str,
        force: bool,
    ) -> Result<Value, TransportError> {
        self.record(format!("delete {provider} {artifact} force={force}"));
        if let Some(e) = self.refuse_delete.lock().unwrap().clone() {
            return Err(e);
        }
        self.started(Self::job_doc(
            "delete",
            "completed",
            json!({"provider": provider, "artifact": artifact, "percent": 100.0,
                   "command": ["lms", "rm", artifact]}),
        ))
    }
    fn engine_install(&self, id: &str, dry_run: bool) -> Result<Value, TransportError> {
        self.record(format!("install {id} dry_run={dry_run}"));
        let command = json!(["brew", "install", id]);
        if dry_run {
            return self.started(Self::job_doc(
                "engine_install",
                "completed",
                json!({"provider": null, "artifact": null, "engine": id, "dry_run": true,
                       "command": command, "percent": null}),
            ));
        }
        self.started(Self::job_doc(
            "engine_install",
            "running",
            json!({"provider": null, "artifact": null, "engine": id, "command": command,
                   "percent": null, "message": "==> Downloading ollama"}),
        ))
    }
    fn job(&self, id: &str) -> Result<Value, TransportError> {
        self.record(format!("job {id}"));
        if let Some(doc) = self.held.lock().unwrap().get(id).cloned() {
            return Ok(doc);
        }
        let last = self
            .by_id
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .or_else(|| self.last_job.lock().unwrap().clone())
            .expect("a job started");
        if *self.cancelled.lock().unwrap() {
            let mut j = last;
            j["status"] = json!("cancelled");
            return Ok(j);
        }
        if let Some(mut next) = self.polls.lock().unwrap().pop_front() {
            // The backend answers about the job it was asked for.
            for k in ["job_id", "kind", "provider", "artifact", "engine"] {
                if !last[k].is_null() {
                    next[k] = last[k].clone();
                }
            }
            next["job_id"] = json!(id);
            return Ok(next);
        }
        let mut j = last;
        j["status"] = json!("completed");
        j["percent"] = json!(100.0);
        j["job_id"] = json!(id);
        Ok(j)
    }
    fn cancel_job(&self, id: &str) -> Result<Value, TransportError> {
        self.record(format!("cancel {id}"));
        *self.cancelled.lock().unwrap() = true;
        let mut j = self
            .last_job
            .lock()
            .unwrap()
            .clone()
            .expect("a job started");
        j["status"] = json!("cancelled");
        Ok(j)
    }
    fn host_label(&self) -> String {
        "test-host".into()
    }
    fn capabilities(&self) -> TransportCaps {
        self.caps
    }
    fn cancel_download(&self, id: &str) -> Result<Value, TransportError> {
        self.record(format!("cancel_download {id}"));
        *self.cancelled.lock().unwrap() = true;
        let mut j = self
            .by_id
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .expect("a started download");
        j["status"] = json!("cancelled");
        Ok(j)
    }
    fn models_catalog_hub(
        &self,
        q: &str,
        engine: Option<&str>,
        fits_only: bool,
    ) -> Result<Value, TransportError> {
        self.record(format!(
            "hub q={q} engine={} fits={fits_only}",
            engine.unwrap_or("-")
        ));
        let mut c = fixture("model_catalog");
        let mut row = c["rows"][0].clone();
        row["id"] = json!("hf-hit");
        row["display_name"] = json!("Tiny HF Hit");
        row["source"] = json!("hf_search");
        row["artifacts"][0]["artifact"] = json!("org/tiny-hit");
        row["artifacts"][0]["provider"] = json!("huggingface");
        c["rows"] = json!([row]);
        c["hub"] = json!({"ok": false, "errors": ["rate limited"]});
        Ok(c)
    }
    fn download_jobs(&self) -> Result<Value, TransportError> {
        self.record("download_jobs".into());
        let mut jobs: Vec<Value> = self
            .by_id
            .lock()
            .unwrap()
            .values()
            .filter(|j| j["kind"] == "download")
            .cloned()
            .collect();
        jobs.extend(self.foreign_downloads.lock().unwrap().iter().cloned());
        Ok(json!({"jobs": jobs}))
    }
    /// The download route: a foreign job (a group only this route knows)
    /// finishes on its first poll; everything else is the job route.
    fn download_job(&self, id: &str) -> Result<Value, TransportError> {
        self.record(format!("download_job {id}"));
        let foreign = self
            .foreign_downloads
            .lock()
            .unwrap()
            .iter()
            .find(|j| j["job_id"] == id)
            .cloned();
        match foreign {
            Some(mut j) => {
                j["status"] = json!("completed");
                j["percent"] = json!(100.0);
                // The gateway's envelope: `{"ok": true, "job": {...}}`.
                Ok(json!({"ok": true, "job": j}))
            }
            None => self.job(id),
        }
    }
    fn capability_defaults(&self) -> Result<Value, TransportError> {
        self.record("defaults".into());
        Ok(self.defaults_doc.lock().unwrap().clone())
    }
    fn set_text_default(&self, provider: &str, model: &str) -> Result<Value, TransportError> {
        self.record(format!("set_default {provider} {model}"));
        let doc = json!({"routes": [{"key": "output.text", "provider": provider, "model": model}]});
        *self.defaults_doc.lock().unwrap() = doc.clone();
        Ok(doc)
    }
    fn engine_install_at(
        &self,
        id: &str,
        dry_run: bool,
        location: InstallLocation,
    ) -> Result<Value, TransportError> {
        if location == InstallLocation::Auto {
            return self.engine_install(id, dry_run);
        }
        self.record(format!(
            "install {id} dry_run={dry_run} location={}",
            location.as_str()
        ));
        if dry_run {
            let (target, admin) = match location {
                InstallLocation::System => ("/Applications/Ollama.app", true),
                _ => ("/Users/me/Applications/Ollama.app", false),
            };
            return Ok(
                json!({"job_id": null, "kind": "engine_install", "engine": id,
                "dry_run": true, "status": "completed",
                "plan": {"target": target, "needs_admin": admin,
                         "admin_reason": if admin { "/Applications is not writable by this account" } else { "" }}}),
            );
        }
        self.started(Self::job_doc(
            "engine_install",
            "running",
            json!({"provider": null, "artifact": null, "engine": id, "percent": null,
                   "location": location.as_str(), "message": "Downloading Ollama"}),
        ))
    }
    fn engine_job_continue(
        &self,
        job_id: &str,
        action: Option<&str>,
    ) -> Result<Value, TransportError> {
        self.record(format!("continue {job_id} {}", action.unwrap_or("-")));
        let mut doc = self
            .held
            .lock()
            .unwrap()
            .remove(job_id)
            .expect("a held job");
        doc["state"] = json!("installing");
        doc["admin_prompt"] = Value::Null;
        doc["continue_actions"] = json!([]);
        doc["message"] = json!("Continuing");
        self.by_id
            .lock()
            .unwrap()
            .insert(job_id.to_string(), doc.clone());
        Ok(doc)
    }
    fn engine_server(&self, id: &str, action: ServerAction) -> Result<Value, TransportError> {
        self.record(format!("server {id} {}", action.as_str()));
        Ok(json!({"ok": true, "engine": id, "action": action.as_str(),
                  "running": action == ServerAction::Start}))
    }
}

/// The gateway's paused Ollama install (Linux, not root): state
/// `needs_admin`, status still `running`, a manual sudo command.
fn paused_install_doc() -> Value {
    json!({
        "schema": "host_job_v1", "job_id": "ei_paused", "kind": "engine_install",
        "engine": "ollama", "state": "needs_admin", "status": "running", "percent": 10.0,
        "message": "Ollama's Linux installer needs root.",
        "admin_prompt": {"command": "sudo sh -c 'curl -fsSL https://ollama.com/install.sh | sh'",
                         "method": "manual", "button": "I ran it -- re-check",
                         "where": "a terminal on the gateway host", "reason": "needs root"},
        "continue_actions": ["recheck"], "provider": null, "artifact": null
    })
}

/// The engines fixture with gateway v2 extras on Ollama: an app install,
/// a Start action, and (optionally) the paused job as its active job.
fn engines_v2(paused: bool) -> Value {
    let mut d = fixture("engines_status");
    for e in d["engines"].as_array_mut().unwrap() {
        if e["id"] == "ollama" {
            e["install"]["method"] = json!("app");
            e["actions"] = json!([{"id": "install", "enabled": true},
                                  {"id": "docs", "enabled": true}]);
            if paused {
                e["active_job"] = json!({"job_id": "ei_paused", "state": "needs_admin"});
            }
        }
        if e["id"] == "mlx" {
            e["actions"] = json!([{"id": "docs", "enabled": true}]);
        }
    }
    let mut lm = d["engines"][0].clone();
    lm["id"] = json!("lmstudio");
    for e in d["engines"].as_array_mut().unwrap() {
        if e["id"] == "lmstudio" {
            *e = lm.clone();
            e["name"] = json!("LM Studio");
            e["installed"] = json!(true);
            e["running"] = json!(true);
            e["actions"] = json!([{"id": "stop", "label": "Stop", "enabled": true}]);
            e["active_job"] = Value::Null;
            e["install"]["method"] = json!("app");
        }
    }
    d
}

impl Harness {
    /// Turn frames until `pred` holds on the screen text (the worker
    /// thread answers asynchronously); panics with the last frame.
    fn settle_until(&mut self, what: &str, pred: impl Fn(&str) -> bool) -> String {
        let mut last = String::new();
        for _ in 0..400 {
            last = self.turn();
            if pred(&last) {
                return last;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("never saw {what}:\n{last}\ncalls: {:?}", self.mock.calls());
    }

    /// Turn frames until the mock's call log satisfies `pred`.
    fn wait_for_call(&mut self, what: &str, pred: impl Fn(&[String]) -> bool) {
        for _ in 0..400 {
            if pred(&self.mock.calls()) {
                return;
            }
            self.turn();
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("never saw {what}: {:?}", self.mock.calls());
    }

    fn settle_until_contains(&mut self, needle: &str) -> String {
        let n = needle.to_string();
        self.settle_until(needle, move |s| s.contains(&n))
    }

    fn open_models(&mut self) -> String {
        self.key(b"9");
        self.settle_until("the catalog rows", |s| {
            s.contains("Qwen3 8B") && s.contains("Apple M5 Max")
        })
    }

    fn open_engines(&mut self) -> String {
        self.key(b"0");
        self.settle_until("the engines table", |s| {
            s.contains("Ollama") && s.contains("llama.cpp")
        })
    }

    fn select_artifact(&mut self, artifact: &str) -> String {
        let idx = self
            .screens
            .catalog
            .with_untracked(|c| {
                c.ready()
                    .and_then(|d| d.rows.iter().position(|r| r.artifact == artifact))
            })
            .unwrap_or_else(|| panic!("{artifact} is not in the catalog fixture"));
        self.screens.catalog_sel.set(idx);
        self.turns(2)
    }

    fn select_engine(&mut self, id: &str) -> String {
        let idx = self
            .screens
            .engines
            .with_untracked(|e| {
                e.ready()
                    .and_then(|d| d.engines.iter().position(|r| r.id == id))
            })
            .unwrap_or_else(|| panic!("{id} is not in the engines fixture"));
        self.screens.engine_sel.set(idx);
        self.turns(2)
    }
}

#[test]
fn models_screen_renders_the_catalog_in_the_shared_vocabulary() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.open_models();
    // Tab 9, the host profile line, the four fixture models.
    assert!(s.contains("9 Models"), "{s}");
    assert!(s.contains("128.0 GiB unified"), "host summary:\n{s}");
    assert!(s.contains("models up to 96.0 GiB"), "{s}");
    for model in ["Qwen3 8B", "Gemma 3 27B", "DeepSeek R1 671B", "GPT-OSS 20B"] {
        assert!(s.contains(model), "{model} listed:\n{s}");
    }
    // Contract G vocabulary: fit badges and weight labels.
    for word in ["fits", "tight", "too large", "not downloaded", "installed"] {
        assert!(s.contains(word), "{word} rendered:\n{s}");
    }
    assert!(
        s.contains("★ Qwen3 8B"),
        "recommended artifact starred:\n{s}"
    );
    // The installed read's per-engine errors are shown, not swallowed.
    assert!(s.contains("ollama: unreachable"), "{s}");
    // Footer names this screen's verbs.
    assert!(s.contains("download") && s.contains("filter"), "{s}");
    // Entering the screen read host, catalog and installed ONCE each.
    let calls = h.mock.calls();
    assert_eq!(
        calls.iter().filter(|c| c.starts_with("catalog")).count(),
        1,
        "{calls:?}"
    );
    assert!(h.mock.called("host_profile") && h.mock.called("installed"));
    // Leaving and re-entering does not re-read (r does).
    h.key(b"1");
    h.turns(3);
    h.key(b"9");
    h.turns(3);
    assert_eq!(
        h.mock
            .calls()
            .iter()
            .filter(|c| c.starts_with("catalog"))
            .count(),
        1
    );
    h.key(b"r");
    h.wait_for_call("a second catalog read", |calls| {
        calls.iter().filter(|c| c.starts_with("catalog")).count() == 2
    });
    h.settle_until_contains("Qwen3 8B");
}

#[test]
fn models_filter_slash_requeries_with_the_typed_text() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    h.key(b"/");
    let s = h.turns(2);
    assert!(s.contains("Filter models"), "the filter input opens:\n{s}");
    h.type_text("gemma");
    h.turns(1);
    h.key(b"\r");
    let s = h.settle_until("only gemma", |s| {
        s.contains("Gemma 3 27B") && !s.contains("Qwen3 8B")
    });
    assert!(
        s.contains("filter \"gemma\""),
        "the status line names it:\n{s}"
    );
    assert!(
        h.mock.called("catalog q=gemma engine=- fits=false"),
        "{:?}",
        h.mock.calls()
    );
    // Empty clears.
    h.key(b"/");
    h.turns(2);
    h.key(b"\x1b[F"); // End: the prefilled cursor starts at column 0
    for _ in 0..5 {
        h.key(&[0x7f]);
    }
    h.turns(1);
    h.key(b"\r");
    h.settle_until("every model back", |s| {
        s.contains("Qwen3 8B") && s.contains("no filter")
    });
}

#[test]
fn models_fits_only_f_toggles_the_backend_filter() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.open_models();
    assert!(s.contains("DeepSeek R1 671B"));
    h.key(b"f");
    let s = h.settle_until("the too-large row gone", |s| {
        !s.contains("DeepSeek R1 671B") && s.contains("Qwen3 8B")
    });
    assert!(s.contains("fits only"), "{s}");
    assert!(h.mock.called("catalog q= engine=- fits=true"));
    h.key(b"f");
    h.settle_until_contains("DeepSeek R1 671B");
}

#[test]
fn models_engine_e_cycles_through_seen_engines() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    h.key(b"e");
    let s = h.settle_until("an engine filter", |s| s.contains("engine ollama"));
    assert!(!s.contains("GPT-OSS 20B"), "only ollama artifacts:\n{s}");
    assert!(h.mock.called("catalog q= engine=ollama fits=false"));
}

#[test]
fn download_w_polls_the_job_to_a_completion_toast() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    // The backend reports 42% on every poll until the test has seen it
    // (polls run every 10 ms: two queued answers could be gone before a
    // frame on a loaded machine), then completes the job.
    let mut running = fixture("job_running");
    running["job_id"] = json!("download_1");
    h.mock
        .held
        .lock()
        .unwrap()
        .insert("download_1".into(), running);
    h.select_artifact("qwen3:8b");
    h.key(b"w");
    let s = h.settle_until("the job at 42%", |s| s.contains("42%"));
    assert!(
        s.contains("download ollama qwen3:8b"),
        "the strip names it:\n{s}"
    );
    assert!(s.contains("2.0 GiB / 4.8 GiB"), "bytes shown:\n{s}");
    assert!(s.contains("c cancels"), "{s}");
    assert!(h.mock.called("download ollama qwen3:8b"));
    h.mock.held.lock().unwrap().remove("download_1");
    let s = h.settle_until_contains("✓ download ollama qwen3:8b completed");
    assert!(s.contains("completed"), "{s}");
    assert!(!h.screens.job_running());
    // A finished download re-reads what is on disk and the catalog.
    h.wait_for_call("the post-job reloads", |calls| {
        let after = calls
            .iter()
            .position(|c| c.starts_with("download "))
            .unwrap();
        calls[after..].iter().any(|c| c.starts_with("installed"))
            && calls[after..].iter().any(|c| c.starts_with("catalog"))
    });
}

#[test]
fn download_w_refuses_installed_and_confirms_oversized() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    h.select_artifact("qwen/qwen3-8b@4bit");
    h.key(b"w");
    h.settle_until_contains("already on disk");
    assert!(!h.mock.called("download"));
    h.select_artifact("deepseek-ai/DeepSeek-R1");
    h.key(b"w");
    let s = h.turns(2);
    assert!(
        s.contains("Download deepseek-ai/DeepSeek-R1?") && s.contains("Download anyway"),
        "oversized asks first:\n{s}"
    );
    h.key(b"\r"); // default = don't download
    h.turns(2);
    assert!(!h.mock.called("download"), "{:?}", h.mock.calls());
}

#[test]
fn delete_d_confirms_then_deletes() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    h.select_artifact("qwen/qwen3-8b@4bit");
    h.key(b"d");
    let s = h.turns(2);
    assert!(
        s.contains("Delete qwen/qwen3-8b@4bit from lmstudio?"),
        "{s}"
    );
    assert!(s.contains("runs on   test-host"), "the host is named:\n{s}");
    assert!(s.contains("frees     4.3 GiB"), "{s}");
    // Default is KEEP.
    h.key(b"\r");
    h.turns(2);
    assert!(!h.mock.called("delete"), "Enter keeps it");
    h.key(b"d");
    h.turns(2);
    h.key(b"1");
    h.turns(1);
    h.key(b"\r");
    let s = h.settle_until_contains("✓ delete lmstudio qwen/qwen3-8b@4bit completed");
    assert!(s.contains("completed"), "{s}");
    assert!(h
        .mock
        .called("delete lmstudio qwen/qwen3-8b@4bit force=false"));
}

#[test]
fn delete_d_shows_blockers_and_the_backend_refusal() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    // The installed view: the loaded MLX model.
    h.key(b"v");
    let s = h.settle_until_contains("3 installed");
    assert!(s.contains("loaded"), "{s}");
    let idx = h
        .screens
        .installed
        .with_untracked(|i| {
            i.ready()
                .and_then(|d| d.rows.iter().position(|r| r.provider == "mlx"))
        })
        .unwrap();
    h.screens.installed_sel.set(idx);
    h.turns(2);
    h.key(b"d");
    let s = h.turns(2);
    assert!(s.contains("It is blocked"), "{s}");
    assert!(
        s.contains("loaded in memory right now"),
        "the blocker is spelled out:\n{s}"
    );
    assert!(s.contains("Delete anyway (force)"), "{s}");
    // The backend still refuses (say the model got pinned meanwhile).
    *h.mock.refuse_delete.lock().unwrap() = Some(TransportError::refused(
        "model is pinned",
        Some(json!({"delete_blockers": ["loaded"]})),
    ));
    h.key(b"1");
    h.turns(1);
    h.key(b"\r");
    let s = h.settle_until_contains("refused: model is pinned");
    assert!(
        s.contains("(loaded)"),
        "the refusal's reasons ride along:\n{s}"
    );
    assert!(h
        .mock
        .called("delete mlx mlx-community/gpt-oss-20b-4bit force=true"));
    assert!(
        h.screens.job.get_untracked().is_none(),
        "nothing is running"
    );
}

#[test]
fn engines_screen_renders_status_and_refuses_with_reasons() {
    let mut h = harness();
    h.load_fixtures();
    let s = h.open_engines();
    assert!(s.contains("0 Engines"), "{s}");
    assert!(s.contains("test-host"), "the host is named:\n{s}");
    for word in [
        "installed",
        "not installed",
        // vLLM on a host without CUDA: usable only as a remote server.
        "remote only",
        "i: brew",
        "o: page",
    ] {
        assert!(s.contains(word), "{word}:\n{s}");
    }
    assert!(h.mock.called("engines_status probe=false"));
    h.select_engine("vllm");
    h.key(b"i");
    h.settle_until_contains("needs Linux with an NVIDIA GPU");
    h.select_engine("mlx");
    h.key(b"i");
    h.settle_until_contains("MLX is already installed (v0.26.1)");
    h.select_engine("lmstudio");
    h.key(b"i");
    h.settle_until_contains("installs from its download page");
    assert!(!h.mock.called("install"), "{:?}", h.mock.calls());
    // r probes.
    h.key(b"r");
    h.wait_for_call("a probing status read", |calls| {
        calls.iter().any(|c| c == "engines_status probe=true")
    });
}

#[test]
fn install_i_confirm_shows_argv_host_and_notes() {
    let mut h = harness();
    h.load_fixtures();
    h.open_engines();
    h.select_engine("ollama");
    h.key(b"i");
    let s = h.turns(2);
    assert!(s.contains("Install Ollama on test-host?"), "{s}");
    assert!(
        s.contains("command   brew install ollama"),
        "the exact argv:\n{s}"
    );
    assert!(s.contains("runs on   test-host"), "{s}");
    assert!(s.contains("Homebrew install — no sudo needed"), "{s}");
    assert!(s.contains("Dry run"), "{s}");
    // Default = cancel.
    h.key(b"\r");
    h.settle_until_contains("install cancelled — nothing ran");
    assert!(!h.mock.called("install"));
    // Dry run: asks the backend, runs nothing.
    h.key(b"i");
    h.turns(2);
    h.key(b"2");
    h.turns(1);
    h.key(b"\r");
    h.settle_until_contains("dry run: install ollama would run `brew install ollama`");
    assert!(h.mock.called("install ollama dry_run=true"));
    // llama.cpp: a pip install into this environment.
    h.select_engine("llamacpp");
    h.key(b"i");
    let s = h.turns(2);
    assert!(s.contains("-m pip install llama-cpp-python"), "{s}");
    assert!(
        s.contains("Python environment abstractcore runs from"),
        "{s}"
    );
    assert!(s.contains("downloads about 57.2 MiB"), "{s}");
}

#[test]
fn install_then_cancel_c_stops_the_job() {
    let mut h = harness();
    h.load_fixtures();
    h.open_engines();
    // Keep the install running until cancelled.
    h.mock.polls.lock().unwrap().extend(
        (0..400).map(|_| MockTransport::job_doc("engine_install", "running", json!({"engine": "ollama", "provider": null, "artifact": null, "percent": null, "message": "==> Downloading ollama"}))),
    );
    h.select_engine("ollama");
    h.key(b"i");
    h.turns(2);
    h.key(b"1");
    h.turns(1);
    h.key(b"\r");
    let s = h.settle_until_contains("Downloading ollama");
    assert!(s.contains("install ollama"), "{s}");
    assert!(h.screens.job_running());
    // q refuses while it runs.
    h.key(b"q");
    h.settle_until_contains("models/engines job is running");
    h.key(b"c");
    let s = h.settle_until_contains("⊘ install ollama cancelled");
    assert!(s.contains("cancelled"), "{s}");
    assert!(h.mock.called("cancel engine_install_1"));
    assert!(!h.screens.job_running());
}

#[test]
fn open_o_hands_the_download_page_to_the_opener() {
    let mut h = harness();
    h.load_fixtures();
    h.open_engines();
    h.select_engine("lmstudio");
    h.key(b"o");
    h.settle_until_contains("opened https://lmstudio.ai/download");
    assert_eq!(*h.opened.borrow(), vec!["https://lmstudio.ai/download"]);
}

#[test]
fn downloads_run_in_parallel_and_the_same_artifact_is_not_started_twice() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    h.mock
        .polls
        .lock()
        .unwrap()
        .extend((0..800).map(|_| fixture("job_running")));
    h.select_artifact("qwen3:8b");
    h.key(b"w");
    h.settle_until_contains("42%");
    // A second, different download starts at once (the web console's
    // behaviour) — no single-flight door.
    h.select_artifact("gemma3:27b");
    h.key(b"w");
    h.wait_for_call("the second download", |calls| {
        calls.iter().any(|c| c == "download ollama gemma3:27b")
    });
    let s = h.settle_until("both downloads in the strip", |s| {
        s.contains("download ollama qwen3:8b") && s.contains("download ollama gemma3:27b")
    });
    assert!(!s.contains("is still running"), "{s}");
    let live = h
        .screens
        .jobs
        .with_untracked(|v| v.iter().filter(|j| j.is_active()).count());
    assert_eq!(live, 2, "two live jobs");
    // The SAME artifact again is refused here (the backend would join).
    h.key(b"w");
    h.settle_until_contains("gemma3:27b is already downloading");
    assert_eq!(
        h.mock
            .calls()
            .iter()
            .filter(|c| c.starts_with("download "))
            .count(),
        2
    );
    // The downloads view lists both; c there asks before stopping.
    h.key(b"v");
    h.turns(2);
    h.key(b"v");
    let s = h.settle_until_contains("2 downloads · 2 running");
    assert!(s.contains("qwen3:8b") && s.contains("gemma3:27b"), "{s}");
    // Newest first: row 0 is the gemma download (download_2).
    h.screens.downloads_sel.set(0);
    h.turns(2);
    h.key(b"c");
    let s = h.turns(2);
    assert!(
        s.contains("Stop downloading") && s.contains("Keep downloading"),
        "{s}"
    );
    h.key(b"\r"); // default = keep
    h.settle_until_contains("still downloading");
    assert!(!h.mock.called("cancel"), "{:?}", h.mock.calls());
    h.key(b"c");
    h.turns(2);
    h.key(b"2");
    h.turns(1);
    h.key(b"\r");
    h.wait_for_call("the cancel", |calls| {
        calls.iter().any(|c| c == "cancel_download download_2")
    });
    // A download is cancelled on the DOWNLOAD route, never the generic one.
    assert!(!h.mock.called("cancel download_"), "{:?}", h.mock.calls());
}

// ---------------------------------------------------------------------
// Parity with the web console: optional transport verbs (0.3.0)
// ---------------------------------------------------------------------

#[test]
fn a_paused_install_shows_its_command_continues_and_blocks_nothing() {
    let mut h = harness_full();
    h.load_fixtures();
    *h.mock.engines_doc.lock().unwrap() = Some(engines_v2(true));
    h.mock
        .held
        .lock()
        .unwrap()
        .insert("ei_paused".into(), paused_install_doc());
    h.mock
        .by_id
        .lock()
        .unwrap()
        .insert("ei_paused".into(), paused_install_doc());
    h.open_engines();
    // The row's active_job is adopted: the paused state shows, with the
    // exact command on its own line.
    h.select_engine("ollama");
    let s = h.settle_until("the paused install", |s| {
        s.contains("needs admin")
            && s.contains("sudo sh -c 'curl -fsSL https://ollama.com/install.sh | sh'")
    });
    assert!(
        s.contains("run this yourself, then press a (re-check)"),
        "{s}"
    );
    assert!(s.contains("a terminal on the gateway host"), "{s}");
    assert!(s.contains("a: Re-check"), "{s}");
    assert!(h.mock.called("job ei_paused"), "{:?}", h.mock.calls());
    // y copies the command.
    h.key(b"y");
    h.settle_until_contains("copied: sudo sh -c");
    // The paused install blocks NOTHING else: a download starts at once.
    h.key(b"9");
    h.settle_until_contains("Qwen3 8B");
    h.select_artifact("qwen3:8b");
    h.key(b"w");
    h.wait_for_call("a download while the install is paused", |calls| {
        calls.iter().any(|c| c == "download ollama qwen3:8b")
    });
    // …while installing Ollama again says how to go on instead.
    h.key(b"0");
    h.settle_until_contains("needs admin");
    h.select_engine("ollama");
    h.key(b"i");
    h.settle_until_contains("a continues it, c cancels it");
    assert!(!h.mock.called("install ollama"), "{:?}", h.mock.calls());
    // a = the job's one continue action (recheck), then it finishes.
    h.key(b"a");
    h.wait_for_call("the continue", |calls| {
        calls.iter().any(|c| c == "continue ei_paused recheck")
    });
    h.settle_until_contains("✓ install ollama completed");
}

#[test]
fn start_stop_s_follows_the_row_actions_and_refuses_with_reasons() {
    let mut h = harness_full();
    h.load_fixtures();
    *h.mock.engines_doc.lock().unwrap() = Some(engines_v2(false));
    h.open_engines();
    h.select_engine("lmstudio");
    h.key(b"s");
    h.settle_until_contains("✓ lmstudio is stopped");
    assert!(
        h.mock.called("server lmstudio stop"),
        "{:?}",
        h.mock.calls()
    );
    // The outcome is verified with a fresh PROBING read.
    h.wait_for_call("the probing re-read", |calls| {
        let at = calls
            .iter()
            .position(|c| c == "server lmstudio stop")
            .unwrap();
        calls[at..].iter().any(|c| c == "engines_status probe=true")
    });
    h.select_engine("vllm");
    h.key(b"s");
    h.settle_until_contains("does not run on this host");
    assert_eq!(
        h.mock
            .calls()
            .iter()
            .filter(|c| c.starts_with("server"))
            .count(),
        1
    );
}

#[test]
fn optional_verbs_over_a_bare_transport_say_not_here_never_fake() {
    // Wide enough that the footer's tail (the optional verbs) shows.
    let mut h = harness_sized(Size::new(230, 34));
    h.load_fixtures();
    let s = h.open_models();
    assert!(
        s.contains("Hugging Face: not here"),
        "the footer says so:\n{s}"
    );
    h.key(b"h");
    h.settle_until_contains("Hugging Face search is not available over test-host");
    h.select_artifact("qwen/qwen3-8b@4bit");
    h.key(b"u");
    h.settle_until_contains("changing the default text model is not available over test-host");
    h.open_engines();
    h.select_engine("ollama");
    h.key(b"s");
    h.settle_until_contains("starting or stopping engine servers is not available over test-host");
    let calls = h.mock.calls();
    assert!(
        !calls.iter().any(|c| c.starts_with("hub")
            || c.starts_with("set_default")
            || c.starts_with("server")
            || c == "download_jobs"
            || c == "defaults"),
        "no optional verb was called: {calls:?}"
    );
}

#[test]
fn app_engine_install_asks_where_with_the_two_real_plans() {
    let mut h = harness_full();
    h.load_fixtures();
    *h.mock.engines_doc.lock().unwrap() = Some(engines_v2(false));
    h.open_engines();
    h.select_engine("ollama");
    h.key(b"i");
    let s = h.settle_until("both plans in the question", |s| {
        s.contains("/Users/me/Applications/Ollama.app")
            && s.contains("/Applications is not writable")
    });
    assert!(
        s.contains("Install just for you") && s.contains("Install for all users"),
        "{s}"
    );
    assert!(h.mock.called("install ollama dry_run=true location=user"));
    assert!(h.mock.called("install ollama dry_run=true location=system"));
    // Default = cancel: nothing runs.
    h.key(b"\r");
    h.settle_until_contains("install cancelled — nothing ran");
    assert!(
        !h.mock.called("install ollama dry_run=false"),
        "{:?}",
        h.mock.calls()
    );
    // "for all users" sends location=system.
    h.key(b"i");
    h.turns(2);
    h.key(b"2");
    h.turns(1);
    h.key(b"\r");
    h.wait_for_call("the located install", |calls| {
        calls
            .iter()
            .any(|c| c == "install ollama dry_run=false location=system")
    });
}

#[test]
fn hub_search_h_queries_hugging_face_and_an_empty_query_leaves() {
    let mut h = harness_full();
    h.load_fixtures();
    h.open_models();
    h.key(b"h");
    let s = h.turns(2);
    assert!(s.contains("Search Hugging Face"), "{s}");
    h.type_text("tiny");
    h.turns(1);
    h.key(b"\r");
    let s = h.settle_until("the hub rows", |s| {
        s.contains("Tiny HF Hit") && !s.contains("Gemma 3 27B")
    });
    assert!(s.contains("Hugging Face"), "{s}");
    assert!(
        s.contains("answered in part") && s.contains("rate limited"),
        "{s}"
    );
    assert!(
        h.mock.called("hub q=tiny engine=- fits=false"),
        "{:?}",
        h.mock.calls()
    );
    // Empty Enter: back to the curated catalog.
    h.key(b"h");
    h.turns(2);
    h.key(b"\x1b[F");
    for _ in 0..4 {
        h.key(&[0x7f]);
    }
    h.turns(1);
    h.key(b"\r");
    h.settle_until("the catalog back", |s| {
        s.contains("Gemma 3 27B") && s.contains("no filter")
    });
}

#[test]
fn u_makes_an_installed_text_model_the_default_and_verifies_it() {
    let mut h = harness_full();
    *h.mock.defaults_doc.lock().unwrap() =
        json!({"routes": [{"key": "output.text", "provider": "mlx", "model": "other"}]});
    h.load_fixtures();
    h.open_models();
    h.wait_for_call("the defaults read", |calls| {
        calls.iter().any(|c| c == "defaults")
    });
    // Not downloaded yet: refused with the reason.
    h.select_artifact("qwen3:8b");
    h.key(b"u");
    h.settle_until_contains("is not downloaded yet");
    // The installed LM Studio build: the route stores the SERVED id.
    h.select_artifact("qwen/qwen3-8b@4bit");
    let s = h.turns(2);
    assert!(s.contains("u makes it the default text model"), "{s}");
    h.key(b"u");
    h.settle_until_contains("✓ default text model: lmstudio · qwen/qwen3-8b");
    assert!(
        h.mock.called("set_default lmstudio qwen/qwen3-8b"),
        "{:?}",
        h.mock.calls()
    );
    let s = h.settle_until_contains("default text model");
    assert!(s.contains("default text lmstudio · qwen/qwen3-8b"), "{s}");
    // Pressing u again says so instead of rewriting it.
    h.key(b"u");
    h.settle_until_contains("is already the default text model");
    assert_eq!(
        h.mock
            .calls()
            .iter()
            .filter(|c| c.starts_with("set_default"))
            .count(),
        1
    );
}

// =======================================================================
// 0.3.0 review fixes (M4 admin, M7 core bugs, video follow-ups).
// =======================================================================

/// M7: the screen's keys live on the page element and reach it only
/// through the focus path. An EMPTY list replaced the table (the focus
/// owner) with a one-line placeholder, so nothing was focused and `v`
/// could not leave an empty installed list — the Downloads view was
/// unreachable on a machine with nothing installed.
#[test]
fn an_empty_list_still_owns_the_screen_keys() {
    let mut h = harness_full();
    *h.mock.installed_doc.lock().unwrap() =
        Some(json!({"schema": "models_installed_v1", "rows": []}));
    h.load_fixtures();
    h.open_models();
    h.key(b"v");
    let s = h.settle_until_contains("no models on disk");
    assert!(
        s.contains("v shows the downloads"),
        "the hint names where v goes:\n{s}"
    );
    h.key(b"v");
    let s = h.settle_until_contains("no downloads yet");
    assert!(s.contains(" downloads · 0 downloads"), "{s}");
    // …and back out of the (also empty) downloads view.
    h.key(b"v");
    h.settle_until_contains("Qwen3 8B");

    // Engines: a failed read keeps `r` (retry) working.
    *h.mock.engines_error.lock().unwrap() = Some(TransportError::unavailable("gateway down"));
    h.key(b"0");
    h.settle_until_contains("could not list its engines");
    let before = h
        .mock
        .calls()
        .iter()
        .filter(|c| *c == "engines_status probe=true")
        .count();
    h.key(b"r");
    h.wait_for_call("the retry", |calls| {
        calls
            .iter()
            .filter(|c| *c == "engines_status probe=true")
            .count()
            > before
    });
}

/// M7: downloads someone else started (a "download all" group and its
/// children, adopted from the feed) are POLLED on the download route
/// until they end — they used to stay "running" forever, holding the
/// quit guard.
#[test]
fn downloads_adopted_from_the_feed_are_polled_to_the_end() {
    let mut h = harness_full();
    h.mock.foreign_downloads.lock().unwrap().extend([
        json!({"schema": "host_job_v1", "job_id": "grp_1", "kind": "download_group",
               "status": "running", "percent": 10.0, "label": "Download all"}),
        json!({"schema": "host_job_v1", "job_id": "dl_child", "kind": "download",
               "status": "running", "provider": "lmstudio", "artifact": "qwen/qwen3.5-9b@4bit",
               "percent": 10.0, "parent_job": "grp_1"}),
    ]);
    h.load_fixtures();
    h.open_models();
    h.wait_for_call("both polled on the download route", |calls| {
        calls.iter().any(|c| c == "download_job grp_1")
            && calls.iter().any(|c| c == "download_job dl_child")
    });
    h.settle_until_contains("completed");
    for _ in 0..50 {
        if !h.screens.job_running() {
            break;
        }
        h.turn();
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        !h.screens.job_running(),
        "{:?}",
        h.screens.jobs.get_untracked()
    );
    // Nothing runs, so q quits.
    h.key(b"q");
    h.turns(2);
    assert!(h.app.quit_requested());
}

/// M7: a paused install waits for a person — it never holds `q`.
#[test]
fn a_paused_install_does_not_hold_the_quit() {
    let mut h = harness_full();
    h.load_fixtures();
    *h.mock.engines_doc.lock().unwrap() = Some(engines_v2(true));
    h.mock
        .held
        .lock()
        .unwrap()
        .insert("ei_paused".into(), paused_install_doc());
    h.open_engines();
    h.select_engine("ollama");
    h.settle_until_contains("needs admin");
    assert!(h
        .screens
        .jobs
        .with_untracked(|v| v.iter().any(|j| j.is_paused())));
    assert!(!h.screens.job_running());
    h.key(b"q");
    h.turns(2);
    assert!(h.app.quit_requested(), "a paused install blocked q");
}

/// M4: with read-only access every host-changing verb is refused with the
/// host's reason, the footer says "admin only", browsing stays open, and
/// NOTHING reaches the backend. Admin again: the verbs work.
#[test]
fn read_only_access_refuses_every_host_changing_verb_with_the_reason() {
    let mut h = harness_full();
    *h.mock.engines_doc.lock().unwrap() = Some(engines_v2(true));
    h.mock
        .held
        .lock()
        .unwrap()
        .insert("ei_paused".into(), paused_install_doc());
    h.load_fixtures();
    h.screens
        .access
        .set(Access::ReadOnly("signed in as ana, not an admin".into()));
    let s = h.open_models();
    assert!(s.contains("w download: admin only"), "footer:\n{s}");
    let refused = |h: &mut Harness, key: &[u8], what: &str| {
        h.key(key);
        h.settle_until_contains(&format!(
            "only an admin can {what} — signed in as ana, not an admin"
        ));
    };
    h.select_artifact("qwen3:8b");
    refused(&mut h, b"w", "download models");
    h.select_artifact("qwen/qwen3-8b@4bit");
    refused(&mut h, b"d", "delete models");
    refused(&mut h, b"u", "change the default model");
    refused(&mut h, b"c", "cancel downloads");
    // Browsing is not a change.
    h.key(b"f");
    h.settle_until_contains("showing only what fits this host");
    h.key(b"0");
    h.settle_until_contains("needs admin");
    h.select_engine("ollama");
    refused(&mut h, b"a", "continue an install");
    h.select_engine("lmstudio");
    refused(&mut h, b"s", "start or stop engines");
    h.select_engine("llamacpp");
    refused(&mut h, b"i", "install engines");
    for verb in [
        "download ",
        "delete ",
        "install ",
        "server ",
        "set_default",
        "continue",
        "cancel",
    ] {
        assert!(
            !h.mock.called(verb),
            "{verb} reached the backend: {:?}",
            h.mock.calls()
        );
    }

    // The host signs in as an admin: the same key works.
    h.screens.access.set(Access::Admin);
    h.key(b"9");
    h.settle_until_contains("Qwen3 8B");
    h.select_artifact("qwen3:8b");
    h.key(b"w");
    h.wait_for_call("the download", |calls| {
        calls.iter().any(|c| c == "download ollama qwen3:8b")
    });
}

/// The footer pairs follow access AND capabilities.
#[test]
fn hints_say_admin_only_and_not_here() {
    use abstractcore_console::screens::{catalog, engines};
    let ro = Access::ReadOnly("not signed in".into());
    let cat = catalog::hints(TransportCaps::ALL, &ro);
    assert!(cat.contains(&("w", "download: admin only")), "{cat:?}");
    assert!(cat.contains(&("d", "delete: admin only")), "{cat:?}");
    assert!(cat.contains(&("u", "default: admin only")), "{cat:?}");
    assert!(cat.contains(&("t", "type")), "{cat:?}");
    assert!(catalog::hints(TransportCaps::ALL, &Access::Admin).contains(&("w", "download")));
    let eng = engines::hints(TransportCaps::ALL, &ro);
    for pair in [
        ("i", "install: admin only"),
        ("s", "start/stop: admin only"),
        ("a", "continue: admin only"),
    ] {
        assert!(eng.contains(&pair), "{eng:?}");
    }
    // A missing verb says so whoever asks.
    let bare = engines::hints(TransportCaps::default(), &ro);
    assert!(bare.contains(&("s", "start/stop: not here")), "{bare:?}");
}

/// Video follow-up: `t` filters the catalog by model type, the web
/// console's capability chips (video included), locally.
#[test]
fn t_filters_the_catalog_by_type_like_the_web_chips() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    // The catalog now answers a video model and an image model too.
    let mut doc = fixture("model_catalog");
    let mut video = doc["rows"][0].clone();
    video["id"] = json!("wan");
    video["display_name"] = json!("Wan 2.2 TI2V");
    video["capabilities"] = json!({"video_generation": true, "text": false});
    video["artifacts"] = json!([video["artifacts"][0].clone()]);
    video["artifacts"][0]["artifact"] = json!("AbstractFramework/wan2.2");
    video["artifacts"][0]["provider"] = json!("mlx-gen");
    let mut image = video.clone();
    image["id"] = json!("flux");
    image["display_name"] = json!("FLUX Klein");
    image["capabilities"] = json!({"image_generation": true});
    image["artifacts"][0]["artifact"] = json!("AbstractFramework/flux");
    doc["rows"].as_array_mut().unwrap().extend([video, image]);
    h.screens
        .catalog
        .set(abstractcore_console::screens::Remote::Ready(
            abstractcore_console::screens::CatalogData::from_value(&doc),
        ));
    let s = h.settle_until_contains("Wan 2.2 TI2V");
    assert!(s.contains("type all"), "{s}");
    // text → thinking → tools → vision → audio → embedding → voice → image → video
    for _ in 0..9 {
        h.key(b"t");
        h.turns(2);
    }
    let s = h.settle_until_contains("type Video");
    assert!(s.contains("Wan 2.2 TI2V"), "{s}");
    assert!(
        !s.contains("Qwen3 8B") && !s.contains("FLUX Klein"),
        "only video rows:\n{s}"
    );
    assert!(s.contains("1 artifacts"), "{s}");
    // The selection points into the FILTERED list.
    let sel = abstractcore_console::screens::catalog::selected_artifact(&h.screens, false);
    assert_eq!(
        sel.map(|r| r.artifact).as_deref(),
        Some("AbstractFramework/wan2.2")
    );
    h.key(b"t");
    let s = h.settle_until_contains("type all");
    assert!(s.contains("Qwen3 8B") && s.contains("FLUX Klein"), "{s}");
    // Text: the text models, not the generators.
    h.key(b"t");
    let s = h.settle_until_contains("type Text");
    assert!(s.contains("Qwen3 8B") && !s.contains("Wan 2.2 TI2V"), "{s}");
}

/// Minor: `w` hands the backend the catalog's vouched size (the gateway's
/// disk pre-check); a size the catalog does not vouch for is not sent.
#[test]
fn w_sends_the_catalog_size_only_when_the_catalog_vouches_for_it() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    // An estimated size (no catalog/hf_api source) is never a promise.
    let mut doc = fixture("model_catalog");
    doc["rows"][1]["artifacts"][0]["size_source"] = json!("estimate");
    h.screens
        .catalog
        .set(abstractcore_console::screens::Remote::Ready(
            abstractcore_console::screens::CatalogData::from_value(&doc),
        ));
    h.turns(2);
    h.select_artifact("gemma3:27b");
    h.key(b"w");
    h.wait_for_call("the unsized download", |calls| {
        calls
            .iter()
            .any(|c| c == "expected_bytes ollama gemma3:27b -")
    });
    h.select_artifact("qwen3:8b");
    h.key(b"w");
    h.wait_for_call("the sized download", |calls| {
        calls
            .iter()
            .any(|c| c == "expected_bytes ollama qwen3:8b 5200000000")
    });
}

/// Routes: Core's `route_unavailable` (a CONFIGURED route this computer
/// cannot run) and `recommendation_unavailable` (why an UNSET row has
/// no recommendation) are rendered — the first never reads "configured"
/// as if it worked. Both optional: the fixture's other rows are unchanged.
#[test]
fn routes_screen_flags_routes_this_computer_cannot_run() {
    let mut h = harness_sized(Size::new(200, 40));
    h.load_fixtures();
    let mut doc = routes_fixture();
    for r in doc["routes"].as_array_mut().unwrap() {
        if r["key"] == "output.voice" {
            r["route_unavailable"] = json!({"provider": "supertonic", "model": "supertonic-3",
                                             "reason": "Supertonic has no build for this CPU"});
        }
        if r["key"] == "output.video" {
            r["recommendation_unavailable"] = json!({"provider": "mlx-gen", "model": "wan2.2",
                                                     "reason": "MLX-Gen needs Apple silicon"});
        }
    }
    h.store
        .routes
        .set(Loadable::Ready(RoutesData::from_value(&doc)));
    h.goto_screen(3);
    let s = h.select_route("output.voice");
    let voice = s
        .lines()
        .find(|l| l.contains("output.voice") && l.contains("supertonic"))
        .unwrap_or("");
    assert!(voice.contains("cannot run here"), "state column:\n{s}");
    assert!(
        s.contains(
            "configured but cannot run on this computer: Supertonic has no build for this CPU — Enter edits it, x clears it"
        ),
        "detail line:\n{s}"
    );
    let s = h.select_route("output.video");
    assert!(
        s.contains("the recommended mlx-gen · wan2.2 cannot run on this computer: MLX-Gen needs Apple silicon"),
        "{s}"
    );
    // A row without either field keeps its old words.
    let s = h.select_route("embedding.text");
    assert!(
        !s.contains("cannot run on this computer"),
        "the detail line of a runnable row:\n{s}"
    );
}

/// A read-only person hears "only an admin can …" FIRST — before any
/// capability, selection or row-state answer ("is not a server", "no job
/// is running", "not downloaded yet", "not available over …").
#[test]
fn the_admin_refusal_comes_before_every_state_answer() {
    // A bare backend (no optional verbs) and rows in every awkward state.
    let mut h = harness();
    h.load_fixtures();
    h.screens
        .access
        .set(Access::ReadOnly("not signed in".into()));
    h.open_engines();
    let refused = |h: &mut Harness, key: &[u8], what: &str| {
        h.store.notice.set(None);
        h.key(key);
        h.settle_until_contains(&format!("only an admin can {what} — not signed in"));
    };
    h.select_engine("llamacpp"); // not a server, nothing running, no job
    refused(&mut h, b"s", "start or stop engines");
    refused(&mut h, b"c", "cancel jobs");
    refused(&mut h, b"a", "continue an install");
    h.select_engine("ollama");
    refused(&mut h, b"i", "install engines");
    h.open_models();
    h.select_artifact("qwen3:8b"); // not downloaded: `u` would say so
    refused(&mut h, b"u", "change the default model");
    refused(&mut h, b"c", "cancel downloads");
    h.select_artifact("gemma3:27b"); // nothing to delete
    refused(&mut h, b"d", "delete models");
}

/// `o` on a machine with no display (SSH, headless Linux) launches
/// nothing: the notice prints the URL for the person to open on their
/// own computer, and nothing reaches a browser.
#[test]
fn open_without_a_display_shows_the_url_instead() {
    let mut h = harness();
    h.load_fixtures();
    h.open_engines();
    h.select_engine("lmstudio");
    h.no_display.set(true);
    h.key(b"o");
    // The URL leads the notice: a narrow terminal clips the tail, never the link.
    let s = h.settle_until_contains("open https://lmstudio.ai/download on your computer");
    assert!(s.contains("no display on this machine"), "{s}");
    assert!(h.opened.borrow().is_empty(), "nothing was launched");
}

/// A vLLM row on a host without CUDA reads `remote only` and its detail
/// line is the engine data's own plain reason.
#[test]
fn a_remote_only_engine_row_says_why_in_plain_words() {
    let mut h = harness_sized(Size::new(120, 34));
    h.load_fixtures();
    h.open_engines();
    let s = h.select_engine("vllm");
    let row = s.lines().find(|l| l.contains("vLLM")).unwrap_or("");
    assert!(row.contains("remote only"), "status + kind columns:\n{s}");
    assert!(
        s.contains(
            "does not run on this computer: vLLM needs Linux with an NVIDIA GPU (CUDA); use a remote vLLM server instead"
        ),
        "{s}"
    );
}

/// Routes: Core's `engine_missing` (the computer can run the route but
/// its engine is not installed) reads `engine not installed`, and the
/// detail line carries Core's sentence and the Engines row that installs it.
#[test]
fn routes_screen_flags_a_route_whose_engine_is_not_installed() {
    let mut h = harness_sized(Size::new(220, 40));
    h.load_fixtures();
    let mut doc = routes_fixture();
    for r in doc["routes"].as_array_mut().unwrap() {
        if r["key"] == "output.voice" {
            r["engine_missing"] = json!({"engine": "supertonic", "name": "Supertonic",
                "reason": "Supertonic is not installed. Install it with: pip install \"abstractvoice[supertonic]\"",
                "install": "pip install \"abstractvoice[supertonic]\""});
        }
    }
    h.store
        .routes
        .set(Loadable::Ready(RoutesData::from_value(&doc)));
    h.goto_screen(3);
    let s = h.select_route("output.voice");
    let voice = s
        .lines()
        .find(|l| l.contains("output.voice") && l.contains("supertonic"))
        .unwrap_or("");
    assert!(voice.contains("engine not installed"), "state column:\n{s}");
    assert!(
        s.contains("engine not installed: Supertonic is not installed. Install it with: pip install \"abstractvoice[supertonic]\""),
        "detail line:\n{s}"
    );
    let s = h.select_route("embedding.text");
    assert!(
        !s.contains("engine not installed:"),
        "a runnable row's detail line:\n{s}"
    );
}

/// The transcription route (round 2, item 1). A route whose provider is
/// no engine at all (the download source `huggingface`, Core's
/// `engine_missing` with nothing to install) reads `unknown engine` with
/// Core's true reason — never "engine not installed". The repaired route
/// (`faster-whisper · base`) names the engine that runs the weights and
/// where they are fetched from, and `w` fetches them with THAT provider.
#[test]
fn routes_transcription_route_shows_its_engine_and_a_true_reason() {
    let mut h = harness_sized(Size::new(240, 40));
    h.load_fixtures();
    let why = "'huggingface' is not a transcription engine AbstractVoice has (it has: faster-whisper, transformers-asr). Pick a transcription engine on the Multimodal page.";
    let mut doc = routes_fixture();
    for r in doc["routes"].as_array_mut().unwrap() {
        if r["key"] == "input.voice" {
            r["provider"] = json!("huggingface");
            r["model"] = json!("Systran/faster-whisper-base");
            r["configured"] = json!(true);
            r["engine_missing"] = json!({"engine": "huggingface", "name": "huggingface",
                "reason": why, "install": null});
        }
    }
    h.store
        .routes
        .set(Loadable::Ready(RoutesData::from_value(&doc)));
    h.goto_screen(3);
    let s = h.select_route("input.voice");
    let row = s
        .lines()
        .find(|l| l.contains("input.voice") && l.contains("huggingface"))
        .unwrap_or_else(|| panic!("the input.voice row:\n{s}"));
    assert!(row.contains("unknown engine"), "state column: {row}");
    assert!(
        !s.contains("engine not installed"),
        "not a missing install:\n{s}"
    );
    assert!(s.contains(why), "Core's reason on the detail line:\n{s}");

    // Repaired: faster-whisper runs `base`, fetched from Hugging Face.
    let mut doc = routes_fixture();
    for r in doc["routes"].as_array_mut().unwrap() {
        if r["key"] == "input.voice" {
            r["provider"] = json!("faster-whisper");
            r["model"] = json!("base");
            r["configured"] = json!(true);
        }
    }
    h.store
        .routes
        .set(Loadable::Ready(RoutesData::from_value(&doc)));
    let mut avail = availability_fixture();
    avail["routes"].as_array_mut().unwrap().push(json!({
        "key": "input.voice", "provider": "faster-whisper", "model": "base",
        "download_provider": "huggingface",
        "download_artifact": "Systran/faster-whisper-base",
        "availability": {"provider": "huggingface", "artifact": "Systran/faster-whisper-base",
                         "status": "absent", "downloadable": true,
                         "instruction": "abstractcore models download huggingface Systran/faster-whisper-base"}}));
    h.store
        .availability
        .set(Loadable::Ready(AvailabilityData::from_value(&avail)));
    let s = h.select_route("input.voice");
    let row = s
        .lines()
        .find(|l| l.contains("input.voice") && l.contains("faster-whisper"))
        .unwrap_or_else(|| panic!("the input.voice row:\n{s}"));
    assert!(row.contains("base"), "{row}");
    assert!(
        s.contains("run by faster-whisper, fetched from huggingface Systran/faster-whisper-base"),
        "detail line:\n{s}"
    );
    assert!(!s.contains("unknown engine"), "{s}");
    h.drain_cmds();
    h.key(b"w");
    let s = h.turns(2);
    assert!(
        s.contains("Download Systran/faster-whisper-base with") && s.contains("huggingface?"),
        "the weights are fetched by the download provider:\n{s}"
    );
}

/// Models: a model that fits once the Mac's GPU memory limit is raised
/// (Core `needs_gpu_limit`, backlog 0947) shows the verdict and the exact
/// command on its detail line — never a bare "too large".
#[test]
fn catalog_detail_shows_the_gpu_limit_command() {
    let mut h = harness_sized(Size::new(200, 34));
    h.load_fixtures();
    h.open_models();
    let mut doc = fixture("model_catalog");
    let art = &mut doc["rows"][0]["artifacts"][0];
    art["fit"]["verdict"] = json!("needs_gpu_limit");
    art["fit"]["gpu_limit"] = json!({"sysctl": "iogpu.wired_limit_mb", "current_mb": 0,
        "required_mb": 117760, "command": "sudo sysctl iogpu.wired_limit_mb=117760",
        "needs_admin": true, "resets_at_restart": true, "verdict_with_limit": "tight"});
    let artifact = art["artifact"].as_str().unwrap().to_string();
    h.screens
        .catalog
        .set(abstractcore_console::screens::Remote::Ready(
            abstractcore_console::screens::CatalogData::from_value(&doc),
        ));
    h.turns(2);
    let s = h.select_artifact(&artifact);
    assert!(s.contains("fit needs GPU limit"), "{s}");
    assert!(
        s.contains("fits once macOS lets the GPU use 115 GiB: run `sudo sysctl iogpu.wired_limit_mb=117760`"),
        "{s}"
    );
}

// =======================================================================
// 0984: Left/Right switch the global tab (browse mode)
// =======================================================================

const RIGHT: &[u8] = b"\x1b[C";
const LEFT: &[u8] = b"\x1b[D";

/// Left = previous screen, Right = next, one step per press, wrapping at
/// both ends — the same cycle as Ctrl+P / Ctrl+N.
#[test]
fn arrows_switch_the_global_tab_and_wrap() {
    let mut h = harness();
    h.load_fixtures();
    assert_eq!(h.ui.screen.get_untracked(), 0);
    h.key(RIGHT);
    h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), 1, "Right → the next screen");
    h.key(RIGHT);
    h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), 2, "one step per press");
    h.key(LEFT);
    h.turns(3);
    h.key(LEFT);
    h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), 0, "Left → the previous screen");
    h.key(LEFT);
    h.turns(3);
    assert_eq!(
        h.ui.screen.get_untracked(),
        ui::SCREENS.len() - 1,
        "Left on the first screen wraps to the last"
    );
    h.key(RIGHT);
    h.turns(3);
    assert_eq!(
        h.ui.screen.get_untracked(),
        0,
        "Right on the last screen wraps to the first"
    );
    assert!(
        h.drain_cmds().iter().all(|c| !matches!(c, Cmd::Write(_))),
        "switching screens writes nothing"
    );
}

/// Every screen, at the focus it lands with, passes Right on: ten
/// presses walk the whole bar in page order and come back to the start.
#[test]
fn right_walks_every_screen_in_order() {
    let mut h = harness();
    h.load_fixtures();
    for step in 1..=ui::SCREENS.len() {
        h.key(RIGHT);
        h.turns(3);
        assert_eq!(
            h.ui.screen.get_untracked(),
            step % ui::SCREENS.len(),
            "Right from {} must reach the next screen",
            ui::SCREENS[step - 1]
        );
    }
    for step in (0..ui::SCREENS.len()).rev() {
        h.key(LEFT);
        h.turns(3);
        assert_eq!(
            h.ui.screen.get_untracked(),
            step,
            "Left walks back through {}",
            ui::SCREENS[step]
        );
    }
}

/// A focused text field keeps Left/Right for its caret (the Models
/// filter, `/`); with the field closed, Right switches the tab.
#[test]
fn arrows_move_the_caret_in_a_focused_text_field() {
    let mut h = harness();
    h.load_fixtures();
    h.open_models();
    h.key(b"/");
    let s = h.turns(2);
    assert!(s.contains("Filter models"), "the filter input opens:\n{s}");
    h.type_text("gemma");
    h.turns(1);
    h.key(LEFT);
    h.key(LEFT);
    h.key(RIGHT);
    h.turns(1);
    h.type_text("X");
    h.turns(1);
    assert_eq!(h.ui.screen.get_untracked(), ui::SCREEN_CATALOG);
    h.key(b"\r");
    h.settle_until("the filter applied", |s| s.contains("filter \"gemmXa\""));
    // The screen shows the filter before the worker thread has made the
    // call: wait for the call itself (a bare assert here raced the
    // worker under a loaded parallel run).
    h.wait_for_call("the caret moved inside the field", |calls| {
        calls
            .iter()
            .any(|c| c == "catalog q=gemmXa engine=- fits=false")
    });
    assert_eq!(h.ui.screen.get_untracked(), ui::SCREEN_CATALOG);
    // Positive control: the field is closed, Right is global.
    h.key(RIGHT);
    h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), ui::SCREEN_ENGINES);
}

/// A widget that uses Left/Right keeps them: the focused screen bar moves
/// ONE screen per press (its own key — the root does not fire as well).
/// Off the bar, the root's arrow is what switches.
#[test]
fn arrows_stay_with_the_focused_screen_bar() {
    let mut h = harness();
    h.load_fixtures();
    // Positive control first: from the Overview list, Right is global.
    h.key(RIGHT);
    h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), 1);
    // The Model screen's list holds the focus: Down moves its selection.
    let sel = h.ui.model_sel.get_untracked();
    h.key(b"\x1b[B");
    h.turns(2);
    assert_ne!(h.ui.model_sel.get_untracked(), sel, "the list has focus");
    h.key(b"\x1b[A");
    h.turns(2);
    let sel = h.ui.model_sel.get_untracked();
    // Focus the bar: click the active tab (a same-page switch).
    let s = h.turns(1);
    let (col, row) = s
        .lines()
        .enumerate()
        .find_map(|(r, l)| {
            l.find("2 Model")
                .map(|c| (l[..c].chars().count() as i32, r as i32))
        })
        .expect("the screen bar renders");
    h.key(format!("\x1b[<0;{};{}M", col + 2, row + 1).as_bytes());
    h.key(format!("\x1b[<0;{};{}m", col + 2, row + 1).as_bytes());
    h.turns(2);
    assert_eq!(
        h.ui.screen.get_untracked(),
        1,
        "clicking the active tab stays"
    );
    h.key(b"\x1b[B");
    h.turns(2);
    assert_eq!(
        h.ui.model_sel.get_untracked(),
        sel,
        "the bar has the focus now (Down no longer reaches the list)"
    );
    h.key(RIGHT);
    h.turns(3);
    assert_eq!(
        h.ui.screen.get_untracked(),
        2,
        "the bar takes Right exactly once (not the bar AND the root)"
    );
    h.key(LEFT);
    h.turns(3);
    assert_eq!(h.ui.screen.get_untracked(), 1);
}

/// The wizard gates its order: the arrows do not jump screens there, and
/// the refusal says what walks the wizard.
#[test]
fn arrows_refuse_with_a_reason_in_the_wizard() {
    let mut h = harness();
    h.load_fixtures();
    h.key(b"w");
    h.turns(3);
    let before = h.ui.screen.get_untracked();
    h.store.notice.set(None);
    h.key(RIGHT);
    h.turns(2);
    assert_eq!(h.ui.screen.get_untracked(), before);
    let notice = h.store.notice.get_untracked().unwrap_or_default();
    assert!(
        notice.contains("←/→") && notice.contains("Ctrl+N"),
        "the refusal names the walk: {notice:?}"
    );
}

/// The footer teaches the arrows in browse mode.
#[test]
fn footer_lists_the_arrow_keys_for_screens() {
    let mut h = harness_sized(Size::new(200, 34));
    h.load_fixtures();
    let s = h.turns(2);
    assert!(s.contains("←/→ screens"), "footer:\n{s}");
}

// ---------------------------------------------------------------------
// Email screen (@): the account-page design (single user) — Email
// address with its own Save, the Mailbox card (tabs IMAP / Google /
// Microsoft, the IMAP servers visible and pre-filled, ONE Connect;
// connected: status + Active + Test + Disconnect), the Agent email tools
// switch, Advanced (recipients, limits, folder). Every write goes through
// `abstractcore email`.
// ---------------------------------------------------------------------

fn email_doc(configured: bool) -> Value {
    if !configured {
        return json!({
            "schema": "email_settings_v1", "configured": false, "enabled": true,
            "agent_tools": {"enabled": false, "active": false, "reason": "off (your choice; default)"},
            "policy": {"mode": "allowlist", "entries": [], "default": true},
            "limits": {"per_hour": 20, "per_day": 100, "used_last_hour": 0, "used_last_day": 0},
            "registered_address": "me@fastmail.test", "registered_address_stored": "me@fastmail.test",
            "status": {"last_test": "", "legs": {}}, "secret_set": false, "secret_storage": "",
            "config_file": "/home/me/.abstractcore/config/abstractcore.json",
            "oauth_providers": [
                {"id": "google", "available": false, "reason": "No built-in Google sign-in client in this version: add your own client id under Advanced."},
                {"id": "microsoft", "available": true, "reason": null}],
        });
    }
    json!({
        "schema": "email_settings_v1", "configured": true, "enabled": true,
        "address": "me@example.test", "display_name": "Me", "username": "me@example.test",
        "auth_kind": "password",
        "imap": {"host": "imap.example.test", "port": 993, "security": "ssl", "folder": "INBOX", "ca_file": ""},
        "smtp": {"host": "smtp.example.test", "port": 587, "security": "starttls", "ca_file": ""},
        "secret_set": true, "secret_storage": "os-keychain", "secret_warning": "",
        "policy": {"mode": "allowlist", "entries": ["me@example.test", "example.org"], "default": false},
        "limits": {"per_hour": 20, "per_day": 100, "used_last_hour": 2, "used_last_day": 5},
        "registered_address": "me@example.test", "registered_address_stored": "me@example.test",
        "agent_tools": {"enabled": false, "active": false, "reason": "off (your choice; default)"},
        "config_file": "/home/me/.abstractcore/config/abstractcore.json",
        "status": {"last_test": "2026-09-29T20:00:00+00:00",
                   "last_error": {"code": "email_auth_failed", "cause": "The SMTP server rejected the user name or password.", "fix": "Check the password."},
                   "legs": {"imap": {"ok": true}, "smtp": {"ok": false, "cause": "The SMTP server rejected the user name or password."}}},
        "notices": [],
    })
}

fn discovery_found(address: &str) -> Value {
    json!({"address": address, "result": {
        "address": address, "domain": "fastmail.test", "found": true, "source": "known",
        "provider": null,
        "imap": {"host": "imap.fastmail.test", "port": 993, "security": "ssl"},
        "smtp": {"host": "smtp.fastmail.test", "port": 465, "security": "ssl"},
        "username": address, "tried": [{"step": "known", "result": "found"}],
        "defaults": {
            "imap": {"host": "imap.fastmail.test", "port": 993, "security": "ssl"},
            "smtp": {"host": "smtp.fastmail.test", "port": 587, "security": "starttls"},
            "login": address, "source": "discovered", "provider": null,
            "message": "Settings found for fastmail.test."}}})
}

fn discovery_missing(address: &str) -> Value {
    json!({"address": address, "result": {
        "address": address, "domain": "nowhere.test", "found": false, "source": null,
        "provider": null, "imap": null, "smtp": null, "username": address,
        "tried": [{"step": "known", "result": "not listed"}, {"step": "mx", "result": "no record"}],
        "defaults": {
            "imap": {"host": "imap.nowhere.test", "port": 993, "security": "ssl"},
            "smtp": {"host": "smtp.nowhere.test", "port": 465, "security": "ssl"},
            "login": address, "source": "standard", "provider": null,
            "message": "Standard settings for nowhere.test — change them if your provider uses others."}}})
}

/// The stdin line of each email action (the secret, never in argv).
fn email_stdin_lines(cmds: &[Cmd]) -> Vec<Option<String>> {
    cmds.iter()
        .filter_map(|c| match c {
            Cmd::Email(a) => Some(a.stdin_secret.as_ref().map(|s| s.line())),
            _ => None,
        })
        .collect()
}

fn email_actions(cmds: Vec<Cmd>) -> Vec<(String, Vec<String>, String)> {
    cmds.into_iter()
        .filter_map(|c| match &c {
            Cmd::Email(a) => Some((
                a.label.clone(),
                a.args.iter().map(|x| x.value().to_string()).collect(),
                format!("{c:?}"),
            )),
            _ => None,
        })
        .collect()
}

fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// Write a buffer snapshot when CORE_TUI_SHOTS names a directory (the
/// report's before/after evidence); always returns the screen.
fn shot(h: &mut Harness, name: &str) -> String {
    let s = h.turns(3);
    if let Ok(dir) = std::env::var("CORE_TUI_SHOTS") {
        let size = h.term.screen().size();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/{name}-{}x{}.txt", size.w, size.h), &s).unwrap();
    }
    s
}

fn email_harness(size: Size, doc: Value) -> Harness {
    let mut h = harness_sized(size);
    h.load_fixtures();
    h.store.email.set(Loadable::Ready(doc));
    h.goto_screen(ui::SCREEN_EMAIL);
    h
}

impl Harness {
    /// One left click (SGR press + release, 1-based) on a cell.
    fn click_at(&mut self, col: i32, row: i32) {
        let (cx, cy) = (col + 1, row + 1);
        self.key(format!("\x1b[<0;{cx};{cy}M").as_bytes());
        self.key(format!("\x1b[<0;{cx};{cy}m").as_bytes());
        self.turns(2);
    }

    /// Click the first occurrence of `needle` on the screen.
    fn click(&mut self, needle: &str) {
        let s = self.turns(2);
        let (col, row) =
            find_text(&s, needle).unwrap_or_else(|| panic!("{needle:?} is on screen:\n{s}"));
        self.click_at(col + 1, row);
    }

    /// Click the LAST `needle` on the first row that also contains
    /// `row_has` (a button sits right of its row's label).
    fn click_on_row(&mut self, row_has: &str, needle: &str) {
        let s = self.turns(2);
        let hit = s.lines().enumerate().find_map(|(row, l)| {
            if !l.contains(row_has) {
                return None;
            }
            l.rfind(needle)
                .map(|b| (l[..b].chars().count() as i32, row as i32))
        });
        let (col, row) =
            hit.unwrap_or_else(|| panic!("{needle:?} on a row with {row_has:?}:\n{s}"));
        self.click_at(col + 1, row);
    }

    /// Click the FIRST `needle` on the first row containing `row_has`.
    fn click_first_on_row(&mut self, row_has: &str, needle: &str) {
        let s = self.turns(2);
        let hit = s.lines().enumerate().find_map(|(row, l)| {
            if !l.contains(row_has) {
                return None;
            }
            l.find(needle)
                .map(|b| (l[..b].chars().count() as i32, row as i32))
        });
        let (col, row) =
            hit.unwrap_or_else(|| panic!("{needle:?} on a row with {row_has:?}:\n{s}"));
        self.click_at(col + 1, row);
    }

    /// The paint of the first cell of `needle` on screen.
    fn paint_of(&mut self, needle: &str) -> abstracttui::testing::Paint {
        let s = self.turns(2);
        let (col, row) =
            find_text(&s, needle).unwrap_or_else(|| panic!("{needle:?} is on screen:\n{s}"));
        self.term.screen().cell(col, row).expect("cell").paint
    }
}

fn tokens() -> abstracttui::theme::TokenSet {
    abstracttui::app::current_theme().tokens
}

fn is_bold(p: &abstracttui::testing::Paint) -> bool {
    p.attrs.contains(abstracttui::testing::Attrs::BOLD)
}

fn email_cmds(cmds: &[Cmd]) -> Vec<&abstractcore_console::worker::EmailAction> {
    cmds.iter()
        .filter_map(|c| match c {
            Cmd::Email(a) => Some(a.as_ref()),
            _ => None,
        })
        .collect()
}

/// Not connected: tabs IMAP (first, the default) / Google / Microsoft.
/// The IMAP pane shows every field at once, the servers pre-filled with
/// the standard imap./smtp.<domain> 993/465 SSL before any lookup
/// answers, and one source line; no User name, no Display name, no
/// "Server settings" fold; the CA file and the login sit behind small
/// links. The prefilled address is looked up at once.
#[test]
fn email_imap_tab_is_first_with_the_servers_visible_and_prefilled() {
    let mut h = email_harness(Size::new(120, 40), email_doc(false));
    let cmds = h.drain_cmds();
    assert!(
        cmds.iter()
            .any(|c| matches!(c, Cmd::EmailDiscover { address } if address == "me@fastmail.test")),
        "the prefilled address is looked up: {cmds:?}"
    );
    let s = h.turns(2);
    assert_eq!(h.ui.email.tab.get_untracked(), ui::email::TAB_IMAP);
    let bar = s
        .lines()
        .find(|l| l.contains("IMAP") && l.contains("Google"))
        .unwrap_or_else(|| panic!("the tab bar:\n{s}"));
    let at = |w: &str| bar.find(w).unwrap();
    assert!(
        at("IMAP") < at("Google") && at("Google") < at("Microsoft"),
        "IMAP first: {bar}"
    );
    for want in [
        "Mailbox account: me@fastmail.test",
        "› Use a different account",
        "The account your agents read and send from — usually your own address.",
        "Password",
        "Use an app password if your provider needs one.",
        "Incoming mail (IMAP)",
        "imap.fastmail.test",
        "993",
        "Outgoing mail (SMTP)",
        "smtp.fastmail.test",
        "465",
        "Standard settings for fastmail.test — change them if your provider uses others.",
        "⟳ looking up the settings for fastmail.test…",
        "› My provider uses a different login name",
        "› Custom certificate",
        "Connect",
        "[-] Agent email tools — Connect a mailbox first.",
        "▸ Advanced",
    ] {
        assert!(s.contains(want), "missing {want:?}:\n{s}");
    }
    assert_eq!(h.ui.email.smtp_port.get_untracked(), "465");
    for gone in [
        "Mailbox address",
        "User name",
        "Display name",
        "Server settings",
        "CA file",
        "Other",
        "Login ",
        "Save and test",
        "smtp.example.com",
        "Turn on",
        "Registered address",
        "optional",
    ] {
        assert!(!s.contains(gone), "{gone:?} is gone:\n{s}");
    }
}

/// The address fields on screen: rows holding a label and an input.
fn address_inputs(s: &str) -> Vec<&'static str> {
    ["Email address", "Mailbox address"]
        .into_iter()
        .filter(|label| s.lines().any(|l| l.contains(label) && l.contains('▐')))
        .collect()
}

/// ONE address question (DESIGN v2 §11 G5): no email address stored and
/// no mailbox -> the mailbox form's address is the only address field,
/// and Connect sends it (the CLI's connect sets the email address).
#[test]
fn email_one_address_question_without_an_email_address() {
    let mut doc = email_doc(false);
    doc["registered_address_stored"] = json!("");
    doc["registered_address"] = json!("");
    let mut h = email_harness(Size::new(120, 50), doc);
    let s = h.turns(3);
    assert_eq!(address_inputs(&s), vec!["Mailbox address"], "{s}");
    assert!(s.contains(ui::email::ADDRESS_PENDING), "{s}");
    assert!(!s.contains("Use a different account"), "{s}");
    h.ui.email.tab.set(1);
    let s = h.turns(3);
    assert_eq!(address_inputs(&s), vec!["Mailbox address"], "Google: {s}");
    h.ui.email.tab.set(0);
    h.turns(2);
    h.click_first_on_row("Mailbox address", "▐");
    h.type_text("me@fastmail.test");
    h.click_first_on_row("Password", "▐");
    h.type_text("app-pass");
    h.turns(2);
    h.drain_cmds();
    h.click_on_row("│  Connect ", "Connect"); // the button, not the card-1 sentence
    let s = h.turns(2);
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1, "{cmds:?}\n{s}");
    let args: Vec<String> = acts[0].args.iter().map(|a| a.value().to_string()).collect();
    assert!(
        args.contains(&"--address=me@fastmail.test".to_string()),
        "{args:?}"
    );
    // Connected (the CLI stored the email address): only the Email address field.
    h.store.email.set(Loadable::Ready(email_doc(true)));
    let s = h.turns(3);
    assert_eq!(address_inputs(&s), vec!["Email address"], "{s}");
}

/// An email address stored: the mailbox form shows "Mailbox account: x@y"
/// and "› Use a different account"; the link shows the field (prefilled), the
/// Email address reads as text meanwhile, and "Use x@y instead" goes
/// back. Never two address fields.
#[test]
fn email_one_address_question_with_an_email_address() {
    let mut h = email_harness(Size::new(120, 50), email_doc(false));
    let s = h.turns(3);
    assert_eq!(address_inputs(&s), vec!["Email address"], "{s}");
    assert!(
        s.contains("Mailbox account: me@fastmail.test") && s.contains("› Use a different account"),
        "{s}"
    );
    h.ui.email.tab.set(2);
    let s = h.turns(3);
    assert!(
        s.contains("Mailbox account: me@fastmail.test") && s.contains("› Use a different account"),
        "Microsoft: {s}"
    );
    assert_eq!(address_inputs(&s), vec!["Email address"], "{s}");
    h.ui.email.tab.set(0);
    h.turns(2);
    h.click("Use a different account");
    let s = h.turns(3);
    assert_eq!(address_inputs(&s), vec!["Mailbox address"], "{s}");
    assert_eq!(
        h.ui.email.mb_address.get_untracked(),
        "me@fastmail.test",
        "prefilled"
    );
    assert!(s.contains(ui::email::ADDRESS_LOCKED), "{s}");
    assert!(s.contains("› Use me@fastmail.test instead"), "{s}");
    h.ui.email.mb_address.set("box@corp.test".into());
    h.ui.email.tab.set(1);
    let s = h.turns(3);
    assert_eq!(address_inputs(&s), vec!["Mailbox address"], "Google: {s}");
    h.ui.email.tab.set(0);
    h.turns(2);
    h.click("Use me@fastmail.test instead");
    let s = h.turns(3);
    assert_eq!(address_inputs(&s), vec!["Email address"], "{s}");
    assert_eq!(h.ui.email.mb_address.get_untracked(), "me@fastmail.test");
    // A new email address saved (or written by another console): the
    // line and the form follow it.
    let mut doc = email_doc(false);
    doc["registered_address_stored"] = json!("me@work.test");
    h.store.email.set(Loadable::Ready(doc));
    let s = h.turns(3);
    assert!(
        s.contains("Mailbox account: me@work.test") && s.contains("› Use a different account"),
        "{s}"
    );
    assert_eq!(h.ui.email.mb_address.get_untracked(), "me@work.test");
    assert_eq!(h.ui.email.imap_host.get_untracked(), "imap.work.test");
}

/// Connected: one Email address field; the different-account note only
/// when the addresses really differ (case-insensitive).
#[test]
fn email_connected_says_a_different_account_only_when_it_is_one() {
    for (stored, note) in [
        ("me@example.test", false),
        ("ME@Example.test", false),
        ("me@home.test", true),
    ] {
        let mut doc = email_doc(true);
        doc["registered_address_stored"] = json!(stored);
        let mut h = email_harness(Size::new(120, 50), doc);
        let s = h.turns(3);
        assert_eq!(address_inputs(&s), vec!["Email address"], "{s}");
        assert_eq!(
            s.contains("Your mailbox is a different account: me@example.test."),
            note,
            "{stored}: {s}"
        );
        assert!(!s.contains("Mailbox account:"), "{s}");
    }
}

/// The lookup's defaults replace the standard values (587 STARTTLS
/// here) and the source line says where they come from — except in a
/// field the person edited.
#[test]
fn email_discovered_defaults_replace_every_field_the_person_did_not_edit() {
    let mut h = email_harness(Size::new(120, 40), email_doc(false));
    h.turns(2);
    // The person types their own IMAP server.
    h.click_first_on_row("imap.fastmail.test", "▐");
    h.key(b"\x1b[F");
    h.turn();
    for _ in 0.."imap.fastmail.test".len() {
        h.key(b"\x7f");
    }
    h.type_text("mail.custom.test");
    h.turns(2);
    assert_eq!(h.ui.email.imap_host.get_untracked(), "mail.custom.test");
    h.store
        .email_discovery
        .set(Some(discovery_found("me@fastmail.test")));
    let s = h.turns(3);
    assert_eq!(
        h.ui.email.imap_host.get_untracked(),
        "mail.custom.test",
        "edited: kept"
    );
    assert_eq!(h.ui.email.smtp_port.get_untracked(), "587");
    assert_eq!(h.ui.email.smtp_sec.get_untracked(), 1);
    for want in [
        "mail.custom.test",
        "587",
        "STARTTLS",
        "Settings found for fastmail.test.",
    ] {
        assert!(s.contains(want), "missing {want:?}:\n{s}");
    }
    assert!(!s.contains("Standard settings"), "{s}");
    assert!(!s.contains("⟳ looking up"), "{s}");
}

/// A Google address stays on IMAP (the default) and says the Google tab
/// signs in without a password.
#[test]
fn email_a_google_mailbox_is_pointed_to_its_tab() {
    let mut h = email_harness(Size::new(120, 40), email_doc(false));
    let mut found = discovery_found("me@fastmail.test");
    found["result"]["defaults"]["provider"] = json!("google");
    h.store.email_discovery.set(Some(found));
    let s = h.turns(3);
    assert_eq!(h.ui.email.tab.get_untracked(), ui::email::TAB_IMAP);
    assert!(
        s.contains("This is a Google mailbox: the Google tab signs in without a password."),
        "{s}"
    );
}

/// Nothing found: the standard values stay, with the standard sentence.
/// An AbstractCore that sends no `defaults` is said loudly, and a lookup
/// that failed says its cause.
#[test]
fn email_lookup_failures_keep_the_standard_values_and_say_why() {
    let mut doc = email_doc(false);
    doc["registered_address_stored"] = json!("me@nowhere.test");
    let mut h = email_harness(Size::new(120, 40), doc);
    h.store
        .email_discovery
        .set(Some(discovery_missing("me@nowhere.test")));
    let s = h.turns(3);
    for want in [
        "imap.nowhere.test",
        "smtp.nowhere.test",
        "Standard settings for nowhere.test — change them if your provider uses others.",
    ] {
        assert!(s.contains(want), "missing {want:?}:\n{s}");
    }
    h.store
        .email_discovery
        .set(Some(json!({"address": "me@nowhere.test",
        "result": {"found": true, "imap": {"host": "x"}}})));
    let s = h.turns(3);
    assert!(
        s.contains("This AbstractCore sent no server defaults"),
        "an old core is said loudly:\n{s}"
    );
    assert_eq!(h.ui.email.imap_host.get_untracked(), "imap.nowhere.test");
    h.store.email_discovery.set(Some(
        json!({"address": "me@nowhere.test", "error": "the lookup timed out"}),
    ));
    let s = h.turns(3);
    assert!(
        s.contains("Couldn't look up the mail servers: the lookup timed out"),
        "{s}"
    );
}

/// Typing a new address fills its domain's standard servers at once and
/// looks it up when typing pauses (~400 ms), once.
#[test]
fn email_typing_an_address_prefills_then_looks_it_up_after_a_pause() {
    let mut h = email_harness(Size::new(120, 40), email_doc(false));
    // Frozen clock: "no lookup while typing" must hold HOWEVER long
    // the suite's parallel load stretches these turns — with real
    // time, a loaded machine let the legitimate 400 ms debounce fire
    // between the last keystroke and the assert.
    let clock = h.freeze_clock();
    h.turns(2);
    h.click("Use a different account");
    h.click_first_on_row("Mailbox address", "▐");
    h.key(b"\x1b[F");
    h.turn();
    for _ in 0.."fastmail.test".len() {
        h.key(b"\x7f");
    }
    h.turn();
    h.drain_cmds();
    h.type_text("corp.example");
    let s = h.turns(2);
    assert!(
        s.contains("imap.corp.example") && s.contains("smtp.corp.example"),
        "{s}"
    );
    let early = h.drain_cmds();
    assert!(
        !early
            .iter()
            .any(|c| matches!(c, Cmd::EmailDiscover { address } if address == "me@corp.example")),
        "no lookup while typing: {early:?}"
    );
    clock.set(Duration::from_millis(450));
    h.turns(3);
    let cmds = h.drain_cmds();
    let lookups: Vec<_> = cmds
        .iter()
        .filter(|c| matches!(c, Cmd::EmailDiscover { .. }))
        .collect();
    assert_eq!(lookups.len(), 1, "{cmds:?}");
    assert!(
        matches!(lookups[0], Cmd::EmailDiscover { address } if address == "me@corp.example"),
        "{lookups:?}"
    );
}

/// Connect sends the address, the password (stdin, masked) and the
/// servers exactly as shown; no user name, no display name. The login
/// link reveals ONE Login field whose value is sent only when it is not
/// the address; the certificate link reveals the CA file.
#[test]
fn email_connect_sends_the_visible_servers_and_the_login_only_when_it_differs() {
    let mut h = email_harness(Size::new(120, 50), email_doc(false));
    h.store
        .email_discovery
        .set(Some(discovery_found("me@fastmail.test")));
    h.turns(3);
    h.click_first_on_row("Password", "▐");
    h.type_text("-dash-Secret-42");
    h.turns(2);
    h.drain_cmds();
    h.click_on_row("Connect", "Connect");
    let s = h.turns(2);
    assert!(!s.contains("-dash-Secret-42"), "masked:\n{s}");
    assert!(s.contains("⟳ connecting"), "busy while connecting:\n{s}");
    let cmds = h.drain_cmds();
    assert_eq!(
        email_stdin_lines(&cmds),
        vec![Some("-dash-Secret-42\n".to_string())]
    );
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1, "ONE primary action");
    assert_eq!(acts[0].label, "Connect");
    assert_eq!(acts[0].form_id, Some(h.ui.email.fid_connect));
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&[
            "connect",
            "--address=me@fastmail.test",
            "--password-stdin",
            "--imap-host=imap.fastmail.test",
            "--imap-port=993",
            "--imap-security=ssl",
            "--smtp-host=smtp.fastmail.test",
            "--smtp-port=587",
            "--smtp-security=starttls",
        ])
    );
    assert!(!format!("{cmds:?}").contains("Secret-42"));

    // The worker answers: refused, with the step and the cause.
    h.ui.write_done.set(Some((
        h.ui.email.fid_connect,
        Err("Sign-in refused by imap.fastmail.test — check the password.".into()),
    )));
    let s = h.turns(3);
    assert!(
        s.contains("✗ Sign-in refused by imap.fastmail.test — check the password."),
        "{s}"
    );
    assert!(!h.ui.email.connecting.get_untracked());

    // A different login name, and a custom certificate.
    h.click("› My provider uses a different login name");
    let s = h.turns(2);
    assert!(
        s.contains("Login") && s.contains(ui::email::LOGIN_HELP),
        "{s}"
    );
    assert_eq!(
        h.ui.email.login.get_untracked(),
        "me@fastmail.test",
        "prefilled"
    );
    h.ui.email.login.set("me".into());
    h.click("› Custom certificate");
    let s = h.turns(2);
    assert!(s.contains("CA file"), "{s}");
    h.ui.email.ca_file.set("/etc/ssl/corp.pem".into());
    h.turns(2);
    h.drain_cmds();
    h.click_on_row("Connect", "Connect");
    let cmds = h.drain_cmds();
    let args: Vec<String> = email_cmds(&cmds)[0]
        .args
        .iter()
        .map(|a| a.value().to_string())
        .collect();
    assert!(args.contains(&"--username=me".to_string()), "{args:?}");
    assert!(
        args.contains(&"--ca-file=/etc/ssl/corp.pem".to_string()),
        "{args:?}"
    );
    assert!(
        !args.iter().any(|a| a.starts_with("--display-name")),
        "{args:?}"
    );
}

/// Connected: one status line, the Active switch (relocated from
/// Advanced), Test + Disconnect; Disconnect asks inline first, Cancel
/// keeps the mailbox; a failed Test or Active says its cause inline.
#[test]
fn email_connected_status_active_test_and_disconnect_confirm() {
    let mut h = email_harness(Size::new(120, 40), email_doc(true));
    let s = h.turns(2);
    for want in [
        "Connected as me@example.test · Password · checked",
        "Last check failed: The SMTP server rejected the user name or password.",
        "Fix: Check the password.",
        "[x] Active",
        "Off pauses watching and sending; your settings are kept.",
        "Test",
        "Disconnect",
    ] {
        assert!(s.contains(want), "missing {want:?}:\n{s}");
    }
    assert!(!s.contains("Google"), "no tabs once connected:\n{s}");
    assert!(!s.contains("Use this mailbox"), "renamed Active:\n{s}");
    h.drain_cmds();
    h.click_on_row("Test", "Test");
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1);
    assert_eq!(acts[0].form_id, Some(h.ui.email.fid_mailbox));
    h.ui.write_done.set(Some((
        h.ui.email.fid_mailbox,
        Err("Couldn't reach smtp.example.test:587 (connection refused).".into()),
    )));
    let s = h.turns(3);
    assert!(
        s.contains("✗ Couldn't reach smtp.example.test:587 (connection refused)."),
        "a failed Test says why, inline:\n{s}"
    );

    h.click("[x] Active");
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1, "{cmds:?}");
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&["disable"])
    );
    assert_eq!(acts[0].form_id, Some(h.ui.email.fid_mailbox));
    assert_eq!(
        acts[0].ok_notice.as_deref(),
        Some("Your mailbox is paused; your settings are kept.")
    );
    let s = h.turns(2);
    assert!(
        !s.contains("✗ Couldn't reach"),
        "a new attempt clears the old cause:\n{s}"
    );

    h.click_on_row("Test", "Disconnect");
    let s = h.turns(2);
    assert!(
        s.contains("Disconnect this mailbox? Your agents lose email until you connect again.")
            && s.contains("Policy and limits are kept."),
        "{s}"
    );
    assert!(
        email_actions(h.drain_cmds()).is_empty(),
        "asking writes nothing"
    );
    h.click_on_row("Cancel", "Cancel");
    let s = h.turns(2);
    assert!(!s.contains("Disconnect this mailbox?"), "{s}");
    assert!(email_actions(h.drain_cmds()).is_empty(), "Cancel keeps it");

    h.click_on_row("Test", "Disconnect");
    h.click_on_row("Cancel", "Disconnect");
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1);
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&["disconnect", "--yes"])
    );
    assert_eq!(
        acts[0].ok_notice.as_deref(),
        Some("Mailbox disconnected. Policy and limits are kept.")
    );
}

/// The Agent email tools switch: `[ ]` plain, `[x]` accent + bold,
/// `[-]` faint with its reason; click and Space switch; an unavailable
/// switch answers with its reason and writes nothing.
#[test]
fn email_agent_tools_is_a_switch_with_its_three_states() {
    let t = tokens();
    let mut h = email_harness(Size::new(120, 40), email_doc(true));
    let p = h.paint_of("[ ] Agent email tools");
    assert_eq!(p.fg, Some(t.text), "OFF is plain text");
    assert!(!is_bold(&p));
    h.drain_cmds();
    h.click("[ ] Agent email tools");
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1, "{cmds:?}");
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&["agent-tools", "on"])
    );
    assert_eq!(
        acts[0].ok_notice.as_deref(),
        Some("Agent email tools are on.")
    );
    assert_eq!(acts[0].form_id, Some(h.ui.email.fid_tools));
    h.ui.write_done.set(Some((
        h.ui.email.fid_tools,
        Err("Connect a mailbox that passed its connection test first.".into()),
    )));
    let s = h.turns(3);
    assert!(
        s.contains("✗ Connect a mailbox that passed its connection test first."),
        "a refused switch says why, inline:\n{s}"
    );

    let mut on = email_doc(true);
    on["agent_tools"] = json!({"enabled": true, "active": true, "reason": ""});
    h.store.email.set(Loadable::Ready(on));
    h.turns(3);
    // Focus sits on the switch after the click: move it off to read the
    // resting ink, then Space from a fresh click.
    let s = h.turns(2);
    assert!(s.contains("[x] Agent email tools"), "{s}");
    h.key(b" ");
    h.turns(2);
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1, "Space switches the focused switch: {cmds:?}");
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&["agent-tools", "off"])
    );
    h.key(b"\t");
    h.turns(2);
    let p = h.paint_of("[x] Agent email tools");
    assert_eq!(p.fg, Some(t.accent), "ON wears the accent");
    assert!(is_bold(&p), "ON is bold");

    let mut paused = email_doc(true);
    paused["enabled"] = json!(false);
    h.store.email.set(Loadable::Ready(paused));
    let s = h.turns(3);
    assert!(
        s.contains("[-] Agent email tools — Your mailbox is paused (Mailbox → Active is off)."),
        "{s}"
    );

    h.store.email.set(Loadable::Ready(email_doc(false)));
    h.turns(3);
    let p = h.paint_of("[-] Agent email tools — Connect a mailbox first.");
    assert_eq!(p.fg, Some(t.text_faint), "UNAVAILABLE is faint");
    h.drain_cmds();
    h.click("[-] Agent email tools");
    let s = h.turns(2);
    assert!(
        email_cmds(&h.drain_cmds()).is_empty(),
        "unavailable writes nothing"
    );
    assert!(
        s.contains("Agent email tools: Connect a mailbox first."),
        "the attempt answers with the reason:\n{s}"
    );
}

/// The Email address card: one field, its own Save, "Saved" inline.
#[test]
fn email_address_saves_inline() {
    let mut h = email_harness(Size::new(120, 40), email_doc(true));
    h.ui.email.address.set("new@example.test".into());
    h.turns(2);
    h.drain_cmds();
    h.click_on_row("Email address", "Save");
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1, "{cmds:?}");
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&["registered-address", "new@example.test"])
    );
    assert_eq!(acts[0].form_id, Some(h.ui.email.fid_address));
    h.ui.write_done
        .set(Some((h.ui.email.fid_address, Ok("ok".into()))));
    let s = h.turns(3);
    assert!(s.contains("✓ Saved"), "{s}");
    h.ui.write_done.set(Some((
        h.ui.email.fid_address,
        Err("'x' is not a valid email address.".into()),
    )));
    let s = h.turns(3);
    assert!(s.contains("✗ 'x' is not a valid email address."), "{s}");
    assert_eq!(
        s.matches("Save").count(),
        1,
        "the ONE Save on the screen is the address field's:\n{s}"
    );
}

/// Advanced: three plain sentences — who your agents may send to (mode +
/// entries; add/remove apply at once, a refusal says why inline), "At
/// most N per hour and M per day" (saved on Enter) with the usage, and
/// the watched folder. The mailbox switch is no longer here.
#[test]
fn email_advanced_is_three_sentences() {
    let mut h = email_harness(Size::new(120, 70), email_doc(true));
    h.click("▸ Advanced");
    let s = h.turns(3);
    for want in [
        "Your agents may send to",
        "Only these recipients",
        "· example.org",
        "Remove",
        "At most",
        "per hour and",
        "per day.",
        "2 sent in the last hour, 5 in the last day.",
        "Watch folder",
        "INBOX",
    ] {
        assert!(s.contains(want), "missing {want:?}:\n{s}");
    }
    let limits = s.lines().find(|l| l.contains("At most")).unwrap();
    assert!(
        limits.contains("20") && limits.contains("per hour and") && limits.contains("100"),
        "one sentence: {limits}"
    );
    for gone in [
        "Use this mailbox",
        "Send limits",
        "Per hour",
        "(allowlist)",
        "Mode ",
    ] {
        assert!(!s.contains(gone), "{gone:?} is gone:\n{s}");
    }
    h.drain_cmds();
    let s = h.turns(2);
    h.click_on_row("· example.org", "Remove");
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert!(!acts.is_empty(), "Remove writes:\n{s}");
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&["policy", "set", "--remove=example.org"])
    );
    assert_eq!(acts[0].form_id, Some(h.ui.email.fid_policy));
    h.ui.write_done.set(Some((
        h.ui.email.fid_policy,
        Err("example.org is not in the list.".into()),
    )));
    let s = h.turns(3);
    assert!(s.contains("✗ example.org is not in the list."), "{s}");

    h.ui.email.policy_add.set("corp.test".into());
    h.turns(2);
    h.click_on_row("corp.test", "Add");
    let acts = email_actions(h.drain_cmds());
    assert_eq!(acts[0].1, strs(&["policy", "set", "--add=corp.test"]));

    h.click_first_on_row("At most", "▐");
    h.key(b"\x1b[F");
    h.turn();
    h.key(b"\x7f\x7f");
    h.turn();
    h.type_text("5\r");
    h.turns(2);
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1, "{cmds:?}");
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&["limits", "set", "--per-hour=5", "--per-day=100"])
    );
    h.ui.write_done
        .set(Some((h.ui.email.fid_limits, Ok("ok".into()))));
    let s = h.turns(3);
    assert!(
        s.contains("✓ Saved"),
        "{:?} {:?}\n{s}",
        h.ui.email.limits_note.get_untracked(),
        h.ui.write_done.get_untracked()
    );

    // Folder: saved on Enter, without reconnecting.
    h.click_first_on_row("Watch folder", "▐");
    h.key(b"\x1b[F");
    h.turn();
    for _ in 0..5 {
        h.key(b"\x7f");
        h.turn();
    }
    h.type_text("Archive\r");
    h.turns(2);
    let cmds = h.drain_cmds();
    let acts = email_cmds(&cmds);
    assert_eq!(acts.len(), 1, "{cmds:?}");
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&["folder", "Archive"])
    );
    assert_eq!(acts[0].form_id, Some(h.ui.email.fid_folder));
    h.ui.write_done.set(Some((
        h.ui.email.fid_folder,
        Err("The folder Archive does not exist on imap.example.test.".into()),
    )));
    let s = h.turns(3);
    assert!(
        s.contains("✗ The folder Archive does not exist on imap.example.test."),
        "{s}"
    );
}

/// Microsoft: the built-in client is available; an own client secret
/// rides stdin; the device code shows while the sign-in waits. Google
/// without a built-in client: the button is unavailable with the reason.
#[test]
fn email_oauth_tabs_sign_in_and_stream_the_prompt() {
    let mut h = email_harness(Size::new(120, 40), email_doc(false));
    h.click_on_row("IMAP", "Google");
    let s = h.turns(2);
    assert_eq!(h.ui.email.tab.get_untracked(), 1, "{s}");
    assert!(
        !s.contains("Incoming mail"),
        "the IMAP pane is IMAP's:\n{s}"
    );
    h.drain_cmds();
    h.click("Sign in with Google");
    assert!(
        email_cmds(&h.drain_cmds()).is_empty(),
        "an unavailable sign-in starts nothing"
    );
    h.click("Microsoft");
    let s = h.turns(2);
    assert_eq!(h.ui.email.tab.get_untracked(), 2, "{s}");
    assert!(s.contains("Sign in with Microsoft"), "{s}");
    h.ui.email.client_id.set("my-client-id".into());
    h.ui.email.client_secret.set("-client-Secret-77".into());
    h.click("▸ Advanced: your own sign-in client");
    let s = h.turns(3);
    assert!(s.contains("Client secret") && s.contains("Tenant"), "{s}");
    assert!(!s.contains("client-Secret-77"), "masked:\n{s}");
    h.drain_cmds();
    h.click("Sign in with Microsoft");
    let cmds = h.drain_cmds();
    assert_eq!(
        email_stdin_lines(&cmds),
        vec![Some("-client-Secret-77\n".to_string())]
    );
    let acts = email_cmds(&cmds);
    assert!(acts[0].oauth);
    assert_eq!(
        acts[0]
            .args
            .iter()
            .map(|a| a.value().to_string())
            .collect::<Vec<_>>(),
        strs(&[
            "connect",
            "--address=me@fastmail.test",
            "--oauth=microsoft",
            "--client-id=my-client-id",
            "--client-secret-stdin"
        ])
    );
    h.store.email_oauth_prompt.set(Some(json!({
        "flow": "device", "user_code": "WDJB-MJHT",
        "verification_uri": "https://example.test/device", "expires_at": 0,
    })));
    let s = h.turns(2);
    assert!(
        s.contains("Open https://example.test/device and enter the code WDJB-MJHT"),
        "{s}"
    );
    assert!(s.contains("Cancel sign-in"), "{s}");
}

#[test]
fn email_screen_is_reached_with_at_and_loads_when_not_asked() {
    let mut h = harness();
    h.load_fixtures();
    h.drain_cmds();
    h.key(b"@");
    let s = h.turns(3);
    assert_eq!(
        h.ui.screen.get_untracked(),
        ui::SCREEN_EMAIL,
        "@ jumps to Email:\n{s}"
    );
    let cmds = h.drain_cmds();
    assert!(
        cmds.iter().any(|c| matches!(c, Cmd::LoadEmail)),
        "the screen asks for its view: {cmds:?}"
    );
    h.store.email.set(Loadable::Ready(email_doc(false)));
    let s = h.turns(3);
    assert!(s.contains("Incoming mail (IMAP)"), "{s}");
    assert!(
        s.contains("space switch"),
        "the footer teaches the switch key:\n{s}"
    );
}

// ---------------------------------------------------------------------
// Settings switches (Server / Media / Model / Embeddings screens).
// ---------------------------------------------------------------------

/// An on/off setting reads as a switch and Space applies it at once;
/// the write's label names the NEW state. Only switching an UNSAFE
/// flag ON still asks.
#[test]
fn bool_settings_are_switches_that_apply_at_once() {
    let mut h = harness_sized(Size::new(120, 40));
    h.load_fixtures();
    // A file Python accepts (the fixture's broken rows would close the
    // CLI write door, which is not what this test is about).
    let clean = || {
        let mut raw = config_fixture_value();
        raw["logging"]["console_level"] = json!("INFO");
        raw["video"]["max_frames"] = json!(3);
        raw
    };
    h.store.cfg.set(Loadable::Ready(mirror_of(clean())));
    let s = h.goto_screen(6);
    assert!(
        s.lines()
            .any(|l| l.contains("allow_unauthentic") && l.contains("[x] on")),
        "{s}"
    );
    assert!(
        s.lines()
            .any(|l| l.contains("allow_local_files") && l.contains("[ ] off")),
        "{s}"
    );
    assert!(s.contains("space switch"), "footer:\n{s}");
    h.ui.server_sel.set(23); // offline.allow_network (off)
    h.turns(2);
    h.drain_cmds();
    h.key(b" ");
    let s = h.turns(2);
    assert!(
        !s.contains("Keep as is"),
        "no confirmation for a plain switch:\n{s}"
    );
    let cmds = h.drain_cmds();
    let [Cmd::Write(spec)] = cmds.as_slice() else {
        panic!("one write, got {cmds:?}\n{s}")
    };
    assert_eq!(spec.label, "offline.allow_network is on");

    h.ui.server_sel.set(16); // logging.verbatim_enabled (on), by Enter
    h.turns(2);
    h.key(b"\r");
    h.turns(2);
    let cmds = h.drain_cmds();
    let [Cmd::Write(spec)] = cmds.as_slice() else {
        panic!("Enter switches too, got {cmds:?}")
    };
    assert_eq!(spec.label, "logging.verbatim_enabled is off");

    h.ui.server_sel.set(1); // server.allow_unauthenticated (on → off)
    h.turns(2);
    h.key(b" ");
    h.turns(2);
    let cmds = h.drain_cmds();
    let [Cmd::Write(spec)] = cmds.as_slice() else {
        panic!("switching an unsafe flag OFF applies at once, got {cmds:?}")
    };
    assert_eq!(spec.label, "server.allow_unauthenticated is off");

    // Switching an UNSAFE flag ON asks first.
    h.ui.server_sel.set(5); // server.allow_local_files (off)
    h.turns(2);
    h.key(b" ");
    let s = h.turns(2);
    assert!(
        s.contains("abstractcore flags server.allow_local_files UNSAFE"),
        "{s}"
    );
    assert!(
        !h.drain_cmds().iter().any(|c| matches!(c, Cmd::Write(_))),
        "nothing written before the answer"
    );
}

// ---------------------------------------------------------------------
// Buffer snapshots (report evidence): `CORE_TUI_SHOTS=<dir> cargo test
// --test headless_ui write_after_shots -- --ignored`.
// ---------------------------------------------------------------------

#[test]
#[ignore]
fn write_after_shots() {
    assert!(
        std::env::var("CORE_TUI_SHOTS").is_ok(),
        "set CORE_TUI_SHOTS"
    );
    for size in [Size::new(120, 40), Size::new(60, 30)] {
        let mut h = email_harness(size, email_doc(false));
        shot(&mut h, "email-not-connected-imap");
        h.store
            .email_discovery
            .set(Some(discovery_found("me@fastmail.test")));
        shot(&mut h, "email-imap-settings-found");
        h.ui.email.login_open.set(true);
        h.ui.email.ca_open.set(true);
        shot(&mut h, "email-imap-login-and-certificate");
        h.ui.email.login_open.set(false);
        h.ui.email.ca_open.set(false);
        h.ui.email.connecting.set(true);
        shot(&mut h, "email-imap-connecting");
        h.ui.email.connecting.set(false);
        h.ui.email.connect_error.set(Some(
            "Sign-in refused by imap.fastmail.test — check the password.".into(),
        ));
        shot(&mut h, "email-imap-connect-error");
        h.ui.email.connect_error.set(None);
        h.ui.email.tab.set(1);
        shot(&mut h, "email-not-connected-google");
        h.ui.email.tab.set(2);
        shot(&mut h, "email-not-connected-microsoft");

        let mut doc = email_doc(false);
        doc["registered_address_stored"] = json!("me@nowhere.test");
        let mut h = email_harness(size, doc);
        h.store
            .email_discovery
            .set(Some(discovery_missing("me@nowhere.test")));
        shot(&mut h, "email-imap-servers-not-found");

        // ONE address question (G5).
        let mut doc = email_doc(false);
        doc["registered_address_stored"] = json!("");
        doc["registered_address"] = json!("");
        let mut h = email_harness(size, doc);
        shot(&mut h, "email-no-email-address");
        let mut h = email_harness(size, email_doc(false));
        h.ui.email.other_account.set(true);
        shot(&mut h, "email-different-account-open");

        let mut h = email_harness(size, email_doc(true));
        shot(&mut h, "email-connected");
        h.ui.email.confirm_disconnect.set(true);
        shot(&mut h, "email-connected-disconnect-confirm");
        h.ui.email.confirm_disconnect.set(false);
        h.ui.email.mailbox_note.set(Some(Err(
            "Couldn't reach smtp.example.test:587 (connection refused).".into(),
        )));
        shot(&mut h, "email-connected-test-failed");
        h.ui.email.mailbox_note.set(None);
        let mut on = email_doc(true);
        on["agent_tools"] = json!({"enabled": true, "active": true, "reason": ""});
        h.store.email.set(Loadable::Ready(on));
        shot(&mut h, "email-connected-agent-tools-on");
        h.ui.email.advanced_folded.set(false);
        shot(&mut h, "email-connected-advanced");
        let mut paused = email_doc(true);
        paused["enabled"] = json!(false);
        h.store.email.set(Loadable::Ready(paused));
        h.ui.email.advanced_folded.set(true);
        shot(&mut h, "email-connected-paused");
        let mut other = email_doc(true);
        other["registered_address_stored"] = json!("me@home.test");
        h.store.email.set(Loadable::Ready(other));
        shot(&mut h, "email-connected-different-account");

        // Routes: the transcription route (unknown engine, then repaired).
        let mut h = harness_sized(size);
        h.load_fixtures();
        let mut doc = routes_fixture();
        for r in doc["routes"].as_array_mut().unwrap() {
            if r["key"] == "input.voice" {
                r["provider"] = json!("huggingface");
                r["model"] = json!("Systran/faster-whisper-base");
                r["configured"] = json!(true);
                r["engine_missing"] = json!({"engine": "huggingface", "name": "huggingface",
                    "reason": "'huggingface' is not a transcription engine AbstractVoice has (it has: faster-whisper, transformers-asr). Pick a transcription engine on the Multimodal page.",
                    "install": null});
            }
        }
        h.store
            .routes
            .set(Loadable::Ready(RoutesData::from_value(&doc)));
        h.goto_screen(3);
        h.select_route("input.voice");
        shot(&mut h, "routes-transcription-unknown-engine");
        let mut doc = routes_fixture();
        for r in doc["routes"].as_array_mut().unwrap() {
            if r["key"] == "input.voice" {
                r["provider"] = json!("faster-whisper");
                r["model"] = json!("base");
                r["configured"] = json!(true);
            }
        }
        h.store
            .routes
            .set(Loadable::Ready(RoutesData::from_value(&doc)));
        let mut avail = availability_fixture();
        avail["routes"].as_array_mut().unwrap().push(json!({
            "key": "input.voice", "provider": "faster-whisper", "model": "base",
            "download_provider": "huggingface",
            "download_artifact": "Systran/faster-whisper-base",
            "availability": {"provider": "huggingface", "artifact": "Systran/faster-whisper-base",
                             "status": "absent", "downloadable": true}}));
        h.store
            .availability
            .set(Loadable::Ready(AvailabilityData::from_value(&avail)));
        h.select_route("input.voice");
        shot(&mut h, "routes-transcription-repaired");

        let mut h = harness_sized(size);
        h.load_fixtures();
        h.goto_screen(6);
        shot(&mut h, "server-settings");
        h.ui.server_sel.set(23);
        shot(&mut h, "server-settings-switch-selected");
    }
}
