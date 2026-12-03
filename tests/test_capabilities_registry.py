import importlib.metadata

import pytest

from abstractcore.core.interface import AbstractCoreInterface
from abstractcore.core.types import GenerateResponse
from abstractcore.capabilities.errors import CapabilityUnavailableError


class _FakeEntryPoint:
    def __init__(self, *, name: str, value: str, obj):
        self.name = name
        self.value = value
        self._obj = obj

    def load(self):
        return self._obj


class _EntryPoints:
    def __init__(self, eps):
        self._eps = list(eps)

    def select(self, *, group: str):
        if group == "abstractcore.capabilities_plugins":
            return list(self._eps)
        return []


class _DummyProvider(AbstractCoreInterface):
    def generate(self, prompt: str, **kwargs):
        self.last_generate_prompt = prompt
        self.last_generate_kwargs = dict(kwargs)
        return GenerateResponse(content=str(prompt))

    def get_capabilities(self):
        return []

    def unload_model(self, model_name: str) -> None:
        return None


@pytest.mark.basic
def test_capabilities_status_empty(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([]))

    llm = _DummyProvider(model="dummy")
    status = llm.capabilities.status()
    assert status["plugins_loaded"] is True
    assert status["capabilities"]["voice"]["available"] is False
    assert status["capabilities"]["voice"]["install_hint"] == 'pip install -U abstractcore'
    assert status["capabilities"]["vision"]["available"] is False
    assert status["capabilities"]["vision"]["install_hint"] == 'pip install -U abstractcore'
    assert status["capabilities"]["scene3d"]["available"] is False
    assert status["capabilities"]["scene3d"]["install_hint"] == 'pip install -U abstractcore'


@pytest.mark.basic
def test_missing_capability_raises_actionable_error(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([]))

    llm = _DummyProvider(model="dummy")
    with pytest.raises(CapabilityUnavailableError) as e:
        llm.voice.tts("hello")
    assert "voice:" in str(e.value)
    assert 'pip install -U abstractcore' in str(e.value)


@pytest.mark.basic
def test_missing_music_capability_raises_actionable_error(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([]))

    llm = _DummyProvider(model="dummy")
    with pytest.raises(CapabilityUnavailableError) as e:
        llm.music.t2m("hello")
    assert "music:" in str(e.value)
    assert 'pip install -U abstractcore' in str(e.value)


@pytest.mark.basic
def test_missing_scene3d_capability_raises_actionable_error(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([]))

    llm = _DummyProvider(model="dummy")
    with pytest.raises(CapabilityUnavailableError) as e:
        llm.scene3d.t23d("hello")
    assert "scene3d:" in str(e.value)
    assert 'pip install -U abstractcore' in str(e.value)


@pytest.mark.basic
def test_plugin_registration_and_backend_resolution(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_fake_plugin_ep()]))

    llm = _DummyProvider(model="dummy")
    assert llm.capabilities.status()["capabilities"]["voice"]["available"] is True
    assert llm.voice.tts("hello") == b"wav-bytes"
    assert llm.audio.transcribe(b"123") == "transcript"
    assert llm.voice.list_profiles()[0]["profile_id"] == "coral"
    assert llm.voice.list_tts_models() == ["tts-test"]
    assert llm.voice.voice_catalog()["active_model"] == "tts-test"
    assert llm.vision.list_provider_models(task="text_to_image") == [
        {"id": "image-test", "task": "text_to_image"}
    ]
    assert llm.vision.list_provider_adapters(
        model="AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
        task="text_to_video",
        provider="mlx-gen",
    )[0]["provider"] == "mlx-gen"
    assert llm.music.t2m("hello") == b"mp3-bytes"
    out = llm.music.generate("hello", duration_s=4)  # the selected backend is reported with its result
    assert out["data"] == b"mp3-bytes" and out["backend_id"] == llm.music.backend_id
    assert llm.scene3d.t23d("hello")["data"] == b"glb-bytes"
    assert llm.scene3d.i23d("object.png")["format"] == "glb"


@pytest.mark.basic
def test_generic_capability_discovery_does_not_instantiate_for_backend_infos(monkeypatch):
    calls = {"factory": 0}

    def register(registry):
        class _Music:
            backend_id = "music-a"

            def t2m(self, prompt: str, **kwargs):
                _ = prompt, kwargs
                return b"wav"

        def factory(_owner):
            calls["factory"] += 1
            return _Music()

        registry.register_music_backend(backend_id="music-a", factory=factory, priority=3, description="Music A")

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="fake", value="tests.fake_generic:register", obj=register)]))

    llm = _DummyProvider(model="dummy")
    infos = llm.capabilities.list_backend_infos()
    assert [info.to_dict()["backend_id"] for info in infos] == ["music-a"]
    assert calls["factory"] == 0


@pytest.mark.basic
def test_generic_capability_provider_model_and_operation_discovery(monkeypatch):
    def register(registry):
        class _Music:
            backend_id = "music-a"

            def available_providers(self, task=None):
                return [{"provider_id": "local-music", "display_name": "Local Music", "tasks": [task], "local": True, "status": "available"}]

            def list_models(self, task=None, provider=None):
                return [{"model_id": "music-model", "provider_id": provider or "local-music", "tasks": [task], "modalities": ["audio"], "local": True}]

            def list_operations(self, task=None):
                return [{"operation_id": task or "text_to_music", "task": task or "text_to_music", "input_modalities": ["text"], "output_modalities": ["audio"]}]

            def t2m(self, prompt: str, **kwargs):
                _ = prompt, kwargs
                return b"wav"

        registry.register_music_backend(backend_id="music-a", factory=lambda _owner: _Music(), priority=0)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="fake", value="tests.fake_generic_discovery:register", obj=register)]))

    llm = _DummyProvider(model="dummy")
    providers = llm.capabilities.available_providers("music", task="text_to_music")
    models = llm.capabilities.list_models("music", task="text_to_music", provider="local-music")
    operations = llm.capabilities.list_operations("music", task="text_to_music")

    assert providers[0]["provider_id"] == "local-music"
    assert providers[0]["capability"] == "music"
    assert models[0]["model_id"] == "music-model"
    assert models[0]["provider_id"] == "local-music"
    assert operations[0]["operation_id"] == "text_to_music"
    assert llm.music.available_providers(task="text_to_music")[0]["provider_id"] == "local-music"
    assert llm.music.list_models(task="text_to_music", provider="local-music")[0]["model_id"] == "music-model"
    assert llm.music.list_operations(task="text_to_music")[0]["operation_id"] == "text_to_music"
    assert llm.music.capability_catalog(task="text_to_music")["models"][0]["model_id"] == "music-model"


@pytest.mark.basic
def test_music_provider_details_passthrough_and_catalog_key(monkeypatch):
    details_payload = [
        {
            "provider_id": "acestep",
            "usable": True,
            "models": ["ACE-Step/acestep-v15-xl-turbo-diffusers"],
            "metadata": {"reason": "", "cached_models": ["ACE-Step/acestep-v15-xl-turbo-diffusers"]},
        },
        {
            "provider_id": "acemusic",
            "usable": False,
            "models": ["acemusic/ace-step-api"],
            "metadata": {"reason": "no API key configured", "cached_models": []},
        },
    ]

    def register(registry):
        class _Music:
            backend_id = "music-detailed"

            def available_providers(self, task=None):
                return [{"provider_id": "acestep", "tasks": [task], "local": True}]

            def list_models(self, task=None, provider=None):
                return []

            def list_operations(self, task=None):
                return []

            def provider_details(self, *, task=None):
                _ = task
                return details_payload

            def t2m(self, prompt: str, **kwargs):
                _ = prompt, kwargs
                return b"wav"

        registry.register_music_backend(backend_id="music-detailed", factory=lambda _owner: _Music(), priority=0)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="fake", value="tests.fake_music_details:register", obj=register)]))

    llm = _DummyProvider(model="dummy")
    details = llm.music.provider_details(task="text_to_music")
    # Records pass through untouched: the backend is the authority on shape,
    # so `usable`, `models`, and `metadata.reason` must survive.
    assert details == details_payload
    # Per-read copies cover the top level AND the metadata dict (the mutation
    # surface consumers actually touch) — a caller's edit must not poison the
    # backend's own records.
    details[0]["usable"] = False
    details[1]["metadata"]["reason"] = "clobbered"
    assert details_payload[0]["usable"] is True
    assert details_payload[1]["metadata"]["reason"] == "no API key configured"

    catalog = llm.music.capability_catalog(task="text_to_music")
    assert catalog["provider_details"] == details_payload


@pytest.mark.basic
def test_music_provider_details_accepts_wrapped_payload_shape(monkeypatch):
    # Sibling discovery routes accept {"providers": [...]} wrappers; a backend
    # answering provider_details in that shape must not be flattened to a
    # silent [].
    def register(registry):
        class _Music:
            backend_id = "music-wrapped"

            def provider_details(self, *, task=None):
                _ = task
                return {"providers": [{"provider_id": "acestep", "usable": True, "metadata": {}}, "not-a-record"]}

            def t2m(self, prompt: str, **kwargs):
                _ = prompt, kwargs
                return b"wav"

        registry.register_music_backend(backend_id="music-wrapped", factory=lambda _owner: _Music(), priority=0)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="fake", value="tests.fake_music_wrapped:register", obj=register)]))

    llm = _DummyProvider(model="dummy")
    details = llm.music.provider_details(task="text_to_music")
    assert details == [{"provider_id": "acestep", "usable": True, "metadata": {}}]


@pytest.mark.basic
def test_music_provider_details_absent_backend_method_raises_actionable_error(monkeypatch):
    def register(registry):
        class _Music:
            backend_id = "music-minimal"

            def available_providers(self, task=None):
                return []

            def list_models(self, task=None, provider=None):
                return []

            def list_operations(self, task=None):
                return []

            def t2m(self, prompt: str, **kwargs):
                _ = prompt, kwargs
                return b"wav"

        registry.register_music_backend(backend_id="music-minimal", factory=lambda _owner: _Music(), priority=0)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="fake", value="tests.fake_music_minimal:register", obj=register)]))

    llm = _DummyProvider(model="dummy")
    with pytest.raises(CapabilityUnavailableError) as e:
        llm.music.provider_details(task="text_to_music")
    assert "provider_details" in str(e.value)
    assert "abstractmusic >= 0.1.14" in str(e.value)
    # The catalog must OMIT the key (not publish []) when the backend cannot answer.
    assert "provider_details" not in llm.music.capability_catalog(task="text_to_music")


@pytest.mark.basic
def test_capability_host_text_service_is_text_only_and_plugin_safe(monkeypatch):
    def register(registry):
        class _Music:
            backend_id = "music-planner"

            def __init__(self, owner):
                self._text = owner.capability_host_context.text

            def t2m(self, prompt: str, **kwargs):
                _ = kwargs
                planned = self._text.generate_text(prompt, purpose="music_prompt_plan", max_output_tokens=24)
                return planned.to_dict()

        registry.register_music_backend(backend_id="music-planner", factory=lambda owner: _Music(owner), priority=0)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="fake", value="tests.fake_host_text:register", obj=register)]))

    llm = _DummyProvider(model="dummy")
    out = llm.music.t2m("make a short motif")

    assert out["content"] == "make a short motif"
    assert out["metadata"]["purpose"] == "music_prompt_plan"
    assert llm.last_generate_kwargs["stream"] is False
    assert llm.last_generate_kwargs["media"] is None
    assert llm.last_generate_kwargs["output"] is None
    assert llm.last_generate_kwargs["max_output_tokens"] == 24


@pytest.mark.basic
def test_preferred_backend_beats_priority(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_backend_plugin_ep()]))

    llm_default = _DummyProvider(model="dummy")
    assert llm_default.capabilities.status()["capabilities"]["voice"]["selected_backend"] == "b"

    llm_prefer_a = _DummyProvider(model="dummy", capabilities_preferred_backends={"voice": "a"})
    assert llm_prefer_a.capabilities.status()["capabilities"]["voice"]["selected_backend"] == "a"
    assert llm_prefer_a.voice.tts("hello") == b"a"


@pytest.mark.basic
def test_voice_facade_delegates_remote_voice_to_backend(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_remote_voice_plugin_ep()]))

    llm = _DummyProvider(model="dummy")
    assert llm.voice.tts("hello", voice="coral", format="wav", speed=1.1) == b"remote:coral:wav:1.1"


@pytest.mark.basic
def test_scene3d_provider_field_selects_requested_backend(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_scene3d_plugin_ep()]))

    llm = _DummyProvider(model="dummy")
    out = llm.scene3d.generate(
        "table lamp",
        provider="trellis2",
        model="microsoft/TRELLIS.2-4B",
    )

    assert out["data"] == b"abstract3d:trellis2-local"
    assert out["backend_id"] == "abstract3d:trellis2-local"
    assert out["provider"] == "abstract3d:trellis2-local"
    assert out["model_id"] == "microsoft/TRELLIS.2-4B"


@pytest.mark.basic
def test_scene3d_provider_field_selects_step1x_backend(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_scene3d_plugin_ep()]))

    llm = _DummyProvider(model="dummy")
    out = llm.scene3d.generate(
        "teapot",
        provider="step1x",
        model="stepfun-ai/Step1X-3D",
    )

    assert out["data"] == b"abstract3d:step1x-local"
    assert out["backend_id"] == "abstract3d:step1x-local"
    assert out["provider"] == "abstract3d:step1x-local"
    assert out["model_id"] == "stepfun-ai/Step1X-3D"


@pytest.mark.basic
def test_voice_facade_respects_provider_override_before_adapter_voice_fast_path(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_provider_override_voice_plugin_ep()]))

    llm = _DummyProvider(model="dummy")
    assert llm.voice.tts("hello", voice="alloy", provider="openai", format="wav") == b"backend:openai:alloy"


@pytest.mark.basic
def test_voice_facade_delegates_local_profile_voice_to_backend(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_local_profile_voice_plugin_ep()]))

    llm = _DummyProvider(model="dummy")
    assert (
        llm.voice.tts(
            "hello",
            voice="M1",
            provider="supertonic",
            model="supertonic-3",
            format="wav",
        )
        == b"backend:supertonic:supertonic-3:M1"
    )


@pytest.mark.basic
def test_voice_clone_uses_public_backend_clone_method(monkeypatch):
    def register(registry):
        class _Voice:
            backend_id = "abstractvoice:default"

            def clone(self, audio, **kwargs):
                return {
                    "audio": audio,
                    "name": kwargs.get("name"),
                    "reference_text": kwargs.get("reference_text"),
                    "provider": kwargs.get("provider"),
                }

            def tts(self, text: str, **kwargs):
                _ = text, kwargs
                return b"wav"

            def stt(self, audio, **kwargs):
                _ = audio, kwargs
                return "transcript"

        registry.register_voice_backend(backend_id="abstractvoice:default", factory=lambda _owner: _Voice(), priority=0)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="fake", value="tests.fake_legacy_clone:register", obj=register)]))

    llm = _DummyProvider(model="dummy")
    out = llm.voice.clone(b"abc", name="voice-a", reference_text="hello", provider="omnivoice")
    assert out == {
        "audio": b"abc",
        "name": "voice-a",
        "reference_text": "hello",
        "provider": "omnivoice",
    }


@pytest.mark.basic
def test_voice_clone_uses_public_backend_clone_voice_alias(monkeypatch):
    def register(registry):
        class _Voice:
            backend_id = "alias-voice"

            def clone_voice(self, audio, **kwargs):
                return {"audio": audio, "model": kwargs.get("model"), "provider": kwargs.get("provider")}

            def tts(self, text: str, **kwargs):
                _ = text, kwargs
                return b"wav"

            def stt(self, audio, **kwargs):
                _ = audio, kwargs
                return "transcript"

        registry.register_voice_backend(backend_id="alias-voice", factory=lambda _owner: _Voice(), priority=0)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="fake", value="tests.fake_clone_voice_alias:register", obj=register)]))

    llm = _DummyProvider(model="dummy")
    out = llm.voice.clone(b"abc", provider="f5-tts", model="f5-tts/F5TTS_v1_Base")
    assert out == {"audio": b"abc", "model": "f5-tts/F5TTS_v1_Base", "provider": "f5-tts"}


@pytest.mark.basic
def test_voice_list_cloning_models_uses_backend_discovery_surface(monkeypatch):
    def register(registry):
        class _Voice:
            backend_id = "fake-voice"

            def tts(self, text: str, **kwargs):
                _ = text, kwargs
                return b"wav"

            def stt(self, audio, **kwargs):
                _ = audio, kwargs
                return "transcript"

            def list_cloning_models(self, provider=None):
                if provider == "fake-clone":
                    return ["clone-test"]
                if provider:
                    return []
                return ["clone-test", "clone-backup"]

        registry.register_voice_backend(backend_id="fake-voice", factory=lambda _owner: _Voice(), priority=0)

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_FakeEntryPoint(name="fake", value="tests.fake_clone_discovery:register", obj=register)]))

    llm = _DummyProvider(model="dummy")
    assert llm.voice.list_cloning_models() == ["clone-test", "clone-backup"]
    assert llm.voice.list_cloning_models(provider="fake-clone") == ["clone-test"]
    assert llm.voice.list_models(kind="cloning", provider="fake-clone") == ["clone-test"]


def _make_fake_plugin_ep():
    def register(registry):
        class _Voice:
            backend_id = "fake-voice"

            def tts(self, text: str, **kwargs):
                return b"wav-bytes"

            def stt(self, audio, **kwargs):
                return "transcript"

            def list_profiles(self, *, kind: str = "tts"):
                return [{"profile_id": "coral", "kind": kind}]

            def list_tts_models(self):
                return ["tts-test"]

            def voice_catalog(self):
                return {
                    "kind": "tts",
                    "engine_id": "fake",
                    "active_profile": {"profile_id": "coral"},
                    "active_model": "tts-test",
                    "profiles": [{"profile_id": "coral"}],
                    "tts_models": ["tts-test"],
                }

        class _Audio:
            backend_id = "fake-audio"

            def transcribe(self, audio, **kwargs):
                return "transcript"

        class _Vision:
            backend_id = "fake-vision"

            def list_provider_models(self, *, task=None):
                return [{"id": "image-test", "task": task}]

            def list_provider_adapters(self, *, model=None, task=None, provider=None):
                return [
                    {
                        "id": "owner/wan-lora",
                        "provider": provider or "mlx-gen",
                        "model": model,
                        "compatible_tasks": [task] if task else [],
                    }
                ]

            def t2i(self, prompt: str, **kwargs):
                return b"png-bytes"

            def i2i(self, prompt: str, image, **kwargs):
                return b"edited-png-bytes"

            def t2v(self, prompt: str, **kwargs):
                return b"mp4-bytes"

            def i2v(self, image, **kwargs):
                return b"mp4-bytes"

        class _Music:
            backend_id = "fake-music"

            def t2m(self, prompt: str, **kwargs):
                return b"mp3-bytes"

        class _Scene3d:
            backend_id = "fake-scene3d"

            def t23d(self, prompt: str, **kwargs):
                _ = prompt, kwargs
                return {"data": b"glb-bytes", "content_type": "model/gltf-binary", "format": "glb"}

            def i23d(self, image, *, prompt=None, **kwargs):
                _ = image, prompt, kwargs
                return {"data": b"glb-bytes", "content_type": "model/gltf-binary", "format": "glb"}

        registry.register_voice_backend(
            backend_id="fake-voice",
            factory=lambda _owner: _Voice(),
            priority=0,
            description="Fake voice backend for tests",
        )
        registry.register_audio_backend(
            backend_id="fake-audio",
            factory=lambda _owner: _Audio(),
            priority=0,
            description="Fake audio backend for tests",
        )
        registry.register_vision_backend(
            backend_id="fake-vision",
            factory=lambda _owner: _Vision(),
            priority=0,
            description="Fake vision backend for tests",
        )
        registry.register_music_backend(
            backend_id="fake-music",
            factory=lambda _owner: _Music(),
            priority=0,
            description="Fake music backend for tests",
        )
        registry.register_scene3d_backend(
            backend_id="fake-scene3d",
            factory=lambda _owner: _Scene3d(),
            priority=0,
            description="Fake scene3d backend for tests",
        )

    return _FakeEntryPoint(name="fake", value="tests.fake_plugin:register", obj=register)


def _make_multi_backend_plugin_ep():
    def register(registry):
        class _VoiceA:
            backend_id = "a"

            def tts(self, text: str, **kwargs):
                return b"a"

            def stt(self, audio, **kwargs):
                return "a"

        class _VoiceB:
            backend_id = "b"

            def tts(self, text: str, **kwargs):
                return b"b"

            def stt(self, audio, **kwargs):
                return "b"

        # Lower priority, but explicitly preferred in one test.
        registry.register_voice_backend(backend_id="a", factory=lambda _owner: _VoiceA(), priority=0)
        registry.register_voice_backend(backend_id="b", factory=lambda _owner: _VoiceB(), priority=10)

    return _FakeEntryPoint(name="fake-multi", value="tests.fake_plugin_multi:register", obj=register)


def _make_multi_scene3d_plugin_ep():
    def register(registry):
        class _Scene3d:
            def __init__(self, backend_id: str):
                self.backend_id = backend_id

            def t23d(self, prompt: str, **kwargs):
                _ = prompt
                return {
                    "data": self.backend_id.encode(),
                    "content_type": "model/gltf-binary",
                    "format": "glb",
                    "model_id": kwargs.get("model"),
                }

            def i23d(self, image, **kwargs):
                _ = image
                return {
                    "data": self.backend_id.encode(),
                    "content_type": "model/gltf-binary",
                    "format": "glb",
                    "model_id": kwargs.get("model"),
                }

        registry.register_scene3d_backend(
            backend_id="abstract3d:triposr",
            factory=lambda _owner: _Scene3d("abstract3d:triposr"),
            priority=50,
        )
        registry.register_scene3d_backend(
            backend_id="abstract3d:step1x-local",
            factory=lambda _owner: _Scene3d("abstract3d:step1x-local"),
            priority=20,
        )
        registry.register_scene3d_backend(
            backend_id="abstract3d:trellis2-local",
            factory=lambda _owner: _Scene3d("abstract3d:trellis2-local"),
            priority=10,
        )

    return _FakeEntryPoint(
        name="fake-scene3d-multi",
        value="tests.fake_plugin_scene3d_multi:register",
        obj=register,
    )


def _make_remote_voice_plugin_ep():
    def register(registry):
        class _Adapter:
            def is_available(self):
                return True

            def synthesize_to_bytes_with_voice(self, text: str, *, format: str, voice: str, speed=None, instructions=None):
                _ = (text, instructions)
                return f"remote:{voice}:{format}:{speed}".encode()

        class _VM:
            tts_adapter = _Adapter()

            def get_cloned_voice(self, voice_id: str):
                _ = voice_id
                return None

        class _Voice:
            backend_id = "remote-voice"

            def _get_vm(self):
                return _VM()

            def tts(self, text: str, **kwargs):
                _ = text
                return f"remote:{kwargs.get('voice')}:{kwargs.get('format')}:{kwargs.get('speed')}".encode()

            def stt(self, audio, **kwargs):
                return "transcript"

        registry.register_voice_backend(
            backend_id="remote-voice",
            factory=lambda _owner: _Voice(),
            priority=0,
        )

    return _FakeEntryPoint(name="fake-remote-voice", value="tests.fake_remote_voice:register", obj=register)


def _make_provider_override_voice_plugin_ep():
    def register(registry):
        class _Adapter:
            engine_id = "piper"

            def is_available(self):
                return True

            def synthesize_to_bytes_with_voice(self, text: str, *, format: str, voice: str, speed=None, instructions=None):
                raise AssertionError("provider override should bypass the active adapter fast path")

        class _VM:
            tts_adapter = _Adapter()
            _tts_engine_name = "piper"

            def get_cloned_voice(self, voice_id: str):
                _ = voice_id
                return None

        class _Voice:
            backend_id = "provider-override-voice"

            def _get_vm(self):
                return _VM()

            def tts(self, text: str, **kwargs):
                _ = text
                return f"backend:{kwargs.get('provider')}:{kwargs.get('voice')}".encode()

            def stt(self, audio, **kwargs):
                return "transcript"

        registry.register_voice_backend(
            backend_id="provider-override-voice",
            factory=lambda _owner: _Voice(),
            priority=0,
        )

    return _FakeEntryPoint(name="fake-provider-override-voice", value="tests.fake_provider_override_voice:register", obj=register)


def _make_local_profile_voice_plugin_ep():
    def register(registry):
        class _Adapter:
            engine_id = "supertonic"

            def is_available(self):
                return True

            def synthesize_to_bytes_with_voice(self, text: str, *, format: str, voice: str, speed=None, instructions=None):
                _ = (text, format, speed, instructions)
                raise AssertionError("local provider profile voices must be routed through backend.tts")

        class _VM:
            tts_adapter = _Adapter()
            _tts_engine_name = "supertonic"

            def get_cloned_voice(self, voice_id: str):
                _ = voice_id
                return None

        class _Voice:
            backend_id = "local-profile-voice"

            def _get_vm(self):
                return _VM()

            def tts(self, text: str, **kwargs):
                _ = text
                return f"backend:{kwargs.get('provider')}:{kwargs.get('model')}:{kwargs.get('voice')}".encode()

            def stt(self, audio, **kwargs):
                return "transcript"

        registry.register_voice_backend(
            backend_id="local-profile-voice",
            factory=lambda _owner: _Voice(),
            priority=0,
        )

    return _FakeEntryPoint(name="fake-local-profile-voice", value="tests.fake_local_profile_voice:register", obj=register)
