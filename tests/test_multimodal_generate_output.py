import importlib.metadata

import pytest

from abstractcore.config import manager as capability_config_manager
from abstractcore.core.multimodal_generation import MultimodalGenerateResponse
from abstractcore.core.types import GenerateResponse
from abstractcore.media.types import MediaContent, MediaType
from abstractcore.providers.base import BaseProvider


class _FakeEntryPoint:
    name = "fake"
    value = "tests.fake_multimodal_plugin:register"

    def __init__(self, obj):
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


class _FakeProvider(BaseProvider):
    def __init__(self):
        super().__init__(model="fake-model")
        self.provider = "fake"
        self.provider_calls = []
        self.plugin_calls = []

    def _generate_internal(
        self,
        prompt,
        messages=None,
        system_prompt=None,
        tools=None,
        media=None,
        stream=False,
        **kwargs,
    ):
        self.provider_calls.append(
            {
                "prompt": prompt,
                "messages": messages,
                "system_prompt": system_prompt,
                "tools": tools,
                "media": media,
                "stream": stream,
                "kwargs": dict(kwargs),
            }
        )
        return GenerateResponse(content=f"generated:{prompt}", model=self.model)

    def get_capabilities(self):
        return []

    def unload_model(self, model_name: str) -> None:
        return None

    def list_available_models(self, **kwargs):
        return [self.model]


class _NativeAsyncFakeProvider(_FakeProvider):
    async def _agenerate_internal(
        self, prompt, messages, system_prompt, tools, media, stream, **kwargs
    ):
        self.provider_calls.append(
            {
                "prompt": prompt,
                "messages": messages,
                "system_prompt": system_prompt,
                "tools": tools,
                "media": media,
                "stream": stream,
                "kwargs": dict(kwargs),
                "native_async": True,
            }
        )
        return GenerateResponse(content=f"async-generated:{prompt}", model=self.model)


def _make_plugin_ep():
    def register(registry):
        class _Voice:
            backend_id = "fake-voice"

            def __init__(self, owner):
                self.owner = owner

            def tts(self, text: str, *, voice=None, format="wav", **kwargs):
                self.owner.plugin_calls.append(("tts", text, voice, format, kwargs))
                return b"voice-bytes"

            def stt(self, audio, **kwargs):
                return "voice transcript"

            def clone(self, audio, *, name=None, reference_text=None, consent=None, **kwargs):
                self.owner.plugin_calls.append(
                    ("clone", audio, name, reference_text, consent, kwargs)
                )
                return {"voice_id": "voice-123", "name": name or "clone"}

        class _Audio:
            backend_id = "fake-audio"

            def __init__(self, owner):
                self.owner = owner

            def transcribe(self, audio, **kwargs):
                self.owner.plugin_calls.append(("transcribe", audio, kwargs))
                return "transcribed audio"

        class _Vision:
            backend_id = "fake-vision"

            def __init__(self, owner):
                self.owner = owner

            def t2i(self, prompt: str, **kwargs):
                self.owner.plugin_calls.append(("t2i", prompt, kwargs))
                return b"png-bytes"

            def t2i_batch(self, prompt: str, **kwargs):
                self.owner.plugin_calls.append(("t2i_batch", prompt, kwargs))
                seeds = list(kwargs.get("seeds") or [])
                if not seeds:
                    count = int(kwargs.get("count") or 1)
                    base_seed = kwargs.get("seed")
                    if base_seed is not None:
                        seeds = [int(base_seed) + index for index in range(count)]
                    else:
                        seeds = [None for _ in range(count)]
                return [f"png-{seed}".encode() for seed in seeds]

            def i2i(self, prompt: str, image, *, mask=None, **kwargs):
                self.owner.plugin_calls.append(("i2i", prompt, image, mask, kwargs))
                return b"edited-png-bytes"

            def i2i_batch(self, prompt: str, image, *, mask=None, **kwargs):
                self.owner.plugin_calls.append(("i2i_batch", prompt, image, mask, kwargs))
                seeds = list(kwargs.get("seeds") or [])
                if not seeds:
                    count = int(kwargs.get("count") or 1)
                    base_seed = kwargs.get("seed")
                    if base_seed is not None:
                        seeds = [int(base_seed) + index for index in range(count)]
                    else:
                        seeds = [None for _ in range(count)]
                return [f"edited-{seed}".encode() for seed in seeds]

            def upscale_image(self, image, **kwargs):
                self.owner.plugin_calls.append(("upscale_image", image, kwargs))
                return b"upscaled-png-bytes"

            def t2v(self, prompt: str, **kwargs):
                self.owner.plugin_calls.append(("t2v", prompt, kwargs))
                return b"mp4"

            def t2v_batch(self, prompt: str, **kwargs):
                self.owner.plugin_calls.append(("t2v_batch", prompt, kwargs))
                seeds = list(kwargs.get("seeds") or [])
                if not seeds:
                    count = int(kwargs.get("count") or 1)
                    base_seed = kwargs.get("seed")
                    if base_seed is not None:
                        seeds = [int(base_seed) + index for index in range(count)]
                    else:
                        seeds = [None for _ in range(count)]
                return [f"mp4-{seed}".encode() for seed in seeds]

            def i2v(self, image, **kwargs):
                self.owner.plugin_calls.append(("i2v", image, kwargs))
                return b"mp4"

            def i2v_batch(self, image, **kwargs):
                self.owner.plugin_calls.append(("i2v_batch", image, kwargs))
                seeds = list(kwargs.get("seeds") or [])
                if not seeds:
                    count = int(kwargs.get("count") or 1)
                    base_seed = kwargs.get("seed")
                    if base_seed is not None:
                        seeds = [int(base_seed) + index for index in range(count)]
                    else:
                        seeds = [None for _ in range(count)]
                return [f"i2v-{seed}".encode() for seed in seeds]

        class _Music:
            backend_id = "fake-music"

            def __init__(self, owner):
                self.owner = owner

            def t2m(self, prompt: str, *, lyrics=None, format="wav", **kwargs):
                self.owner.plugin_calls.append(("t2m", prompt, lyrics, format, kwargs))
                return b"music-bytes"

            def provider_details(self, task=None):
                # The model a request names selects the backend that declares it.
                return [{"provider_id": "fake", "backend_id": self.backend_id,
                         "metadata": {"models": ["ACE-Step/acestep-v15-xl-turbo-diffusers"]}}]

        class _Scene3d:
            backend_id = "fake-scene3d"

            def __init__(self, owner):
                self.owner = owner

            def t23d(self, prompt: str, *, format="glb", **kwargs):
                self.owner.plugin_calls.append(("t23d", prompt, kwargs))
                payload = b"glb-bytes" if str(format).lower() == "glb" else b"obj-bytes"
                mime = "model/gltf-binary" if str(format).lower() == "glb" else "model/obj"
                return {"data": payload, "content_type": mime, "format": format, "backend_id": self.backend_id}

            def i23d(self, image, *, prompt=None, format="glb", **kwargs):
                self.owner.plugin_calls.append(("i23d", image, prompt, kwargs))
                payload = b"glb-bytes" if str(format).lower() == "glb" else b"obj-bytes"
                mime = "model/gltf-binary" if str(format).lower() == "glb" else "model/obj"
                return {"data": payload, "content_type": mime, "format": format, "backend_id": self.backend_id}

        registry.register_voice_backend(
            backend_id="fake-voice", factory=lambda owner: _Voice(owner)
        )
        registry.register_audio_backend(
            backend_id="fake-audio", factory=lambda owner: _Audio(owner)
        )
        registry.register_vision_backend(
            backend_id="fake-vision", factory=lambda owner: _Vision(owner)
        )
        registry.register_music_backend(
            backend_id="fake-music", factory=lambda owner: _Music(owner)
        )
        registry.register_scene3d_backend(
            backend_id="fake-scene3d", factory=lambda owner: _Scene3d(owner)
        )

    return _FakeEntryPoint(register)


def _make_multi_music_plugin_ep():
    def register(registry):
        class _Music:
            def __init__(self, owner, backend_id: str):
                self.owner = owner
                self.backend_id = backend_id

            def t2m(self, prompt: str, *, lyrics=None, format="wav", **kwargs):
                self.owner.plugin_calls.append(("t2m", self.backend_id, prompt, lyrics, format, dict(kwargs)))
                # Return dict so BaseProvider can surface truthful metadata.
                return {
                    "data": f"{self.backend_id}".encode(),
                    "mime_type": f"audio/{str(format or 'wav').lower()}",
                    "model_id": kwargs.get("model"),
                }

        # Make the remote backend the default (highest priority) to reproduce
        # the original drift bug when request-scoped selection is ignored.
        registry.register_music_backend(
            backend_id="abstractmusic:acemusic",
            factory=lambda owner: _Music(owner, "abstractmusic:acemusic"),
            priority=50,
        )
        registry.register_music_backend(
            backend_id="abstractmusic:acestep",
            factory=lambda owner: _Music(owner, "abstractmusic:acestep"),
            priority=10,
        )
        registry.register_music_backend(
            backend_id="abstractmusic:stable-audio",
            factory=lambda owner: _Music(owner, "abstractmusic:stable-audio"),
            priority=0,
        )

        class _DeclaringMusic(_Music):
            def provider_details(self, task=None):
                return [{"provider_id": "stable-audio-3", "backend_id": "abstractmusic:stable-audio-3",
                         "metadata": {"models": ["stabilityai/stable-audio-3-small-music"]}}]

        registry.register_music_backend(
            backend_id="abstractmusic:stable-audio-3",
            factory=lambda owner: _DeclaringMusic(owner, "abstractmusic:stable-audio-3"),
            priority=-1,
        )

    return _FakeEntryPoint(register)


def _make_multi_scene3d_plugin_ep():
    def register(registry):
        class _Scene3d:
            def __init__(self, owner, backend_id: str):
                self.owner = owner
                self.backend_id = backend_id

            def t23d(self, prompt: str, *, format="glb", **kwargs):
                self.owner.plugin_calls.append(("t23d", self.backend_id, prompt, format, dict(kwargs)))
                return {
                    "data": self.backend_id.encode(),
                    "content_type": "model/gltf-binary",
                    "format": format,
                    "model_id": kwargs.get("model"),
                }

            def i23d(self, image, *, prompt=None, format="glb", **kwargs):
                self.owner.plugin_calls.append(("i23d", self.backend_id, image, prompt, format, dict(kwargs)))
                return {
                    "data": self.backend_id.encode(),
                    "content_type": "model/gltf-binary" if str(format).lower() == "glb" else "model/obj",
                    "format": format,
                    "model_id": kwargs.get("model"),
                }

        registry.register_scene3d_backend(
            backend_id="abstract3d:triposr",
            factory=lambda owner: _Scene3d(owner, "abstract3d:triposr"),
            priority=50,
        )
        registry.register_scene3d_backend(
            backend_id="abstract3d:step1x-local",
            factory=lambda owner: _Scene3d(owner, "abstract3d:step1x-local"),
            priority=20,
        )
        registry.register_scene3d_backend(
            backend_id="abstract3d:trellis2-local",
            factory=lambda owner: _Scene3d(owner, "abstract3d:trellis2-local"),
            priority=10,
        )

    return _FakeEntryPoint(register)


@pytest.fixture()
def fake_plugins(monkeypatch):
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda: _EntryPoints([_make_plugin_ep()])
    )


@pytest.fixture(autouse=True)
def isolate_capability_defaults(monkeypatch):
    class _EmptyCapabilityConfigManager:
        def get_capability_default(self, *args, **kwargs):
            _ = args, kwargs
            return {"source": "not_configured"}

    monkeypatch.setattr(
        capability_config_manager,
        "get_config_manager",
        lambda: _EmptyCapabilityConfigManager(),
    )


@pytest.mark.basic
def test_generate_without_output_keeps_text_path_and_does_not_load_plugins(monkeypatch):
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda: (_ for _ in ()).throw(AssertionError("plugins loaded")),
    )

    llm = _FakeProvider()
    response = llm.generate("hello")

    assert isinstance(response, GenerateResponse)
    assert response.content == "generated:hello"
    assert llm.provider_calls[0]["kwargs"].get("output") is None


@pytest.mark.basic
def test_output_image_without_media_calls_t2i_not_text_provider(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "red cube", output={"modality": "image", "width": 64, "height": 64, "format": "png"}
    )

    assert isinstance(response, MultimodalGenerateResponse)
    assert response.outputs["image"][0].data == b"png-bytes"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0] == "t2i"
    assert llm.plugin_calls[0][1] == "red cube"
    assert llm.plugin_calls[0][2]["width"] == 64
    assert "format" not in llm.plugin_calls[0][2]


@pytest.mark.basic
def test_output_image_top_level_progress_callback_reaches_t2i_plugin(fake_plugins):
    llm = _FakeProvider()

    def on_progress(event):
        return None

    llm.generate(
        "red cube",
        output={"modality": "image", "width": 64, "height": 64},
        on_progress=on_progress,
    )

    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0] == "t2i"
    assert llm.plugin_calls[0][2]["on_progress"] is on_progress


@pytest.mark.basic
def test_output_image_with_one_image_media_infers_edit(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "make it watercolor",
        media="source.png",
        output={"modality": "image", "width": 1024, "height": 1024},
    )

    assert response.outputs["image"][0].task == "image_edit"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0] == ("i2i", "make it watercolor", "source.png", None, {})


@pytest.mark.basic
def test_output_image_edit_forwards_reference_media_and_progress(fake_plugins):
    llm = _FakeProvider()

    def on_progress(event):
        return None

    llm.generate(
        "compose source with the style reference",
        media=[
            {"type": "image", "path": "source.png", "role": "source"},
            {"type": "image", "path": "style.png", "role": "style"},
        ],
        output={"task": "image_edit", "provider": "mlx-gen"},
        on_progress=on_progress,
    )

    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0:4] == (
        "i2i",
        "compose source with the style reference",
        "source.png",
        None,
    )
    kwargs = llm.plugin_calls[0][4]
    assert kwargs["provider"] == "mlx-gen"
    assert kwargs["reference_images"] == ["style.png"]
    assert kwargs["on_progress"] is on_progress


@pytest.mark.basic
def test_output_image_upscale_calls_upscale_plugin(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "",
        media={"type": "image", "path": "source.png", "role": "source"},
        output={"task": "image_upscale", "scale": "2x", "provider": "mlx-gen"},
    )

    assert response.outputs["image"][0].task == "image_upscale"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0] == (
        "upscale_image",
        "source.png",
        {"scale": "2x", "provider": "mlx-gen"},
    )


@pytest.mark.basic
def test_output_image_with_source_and_mask_roles(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "change only the masked region",
        media=[
            {"type": "image", "path": "source.png", "role": "source"},
            {"type": "image", "path": "mask.png", "role": "mask"},
        ],
        output="image",
    )

    assert response.outputs["image"][0].task == "image_edit"
    assert llm.plugin_calls[0] == (
        "i2i",
        "change only the masked region",
        "source.png",
        "mask.png",
        {},
    )


@pytest.mark.basic
def test_output_image_with_unroled_source_and_mask_infers_edit(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "change only the masked region",
        media=[
            "source.png",
            {"type": "image", "path": "mask.png", "role": "mask"},
        ],
        output="image",
    )

    assert response.outputs["image"][0].task == "image_edit"
    assert llm.plugin_calls[0] == (
        "i2i",
        "change only the masked region",
        "source.png",
        "mask.png",
        {},
    )


@pytest.mark.basic
def test_output_image_with_ambiguous_images_raises(fake_plugins):
    llm = _FakeProvider()

    with pytest.raises(ValueError, match="Multiple image media items require explicit roles"):
        llm.generate("edit these", media=["a.png", "b.png"], output="image")


@pytest.mark.basic
def test_output_image_batch_uses_t2i_batch_and_returns_multiple_items(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "red cube",
        output={
            "modality": "image",
            "task": "text_to_image",
            "count": 2,
            "seeds": [41, 42],
            "lora_adapters": [{"source": "owner/flux-style:adapter.safetensors", "scale": 0.8}],
            "format": "png",
        },
    )

    assert [item.data for item in response.outputs["image"]] == [b"png-41", b"png-42"]
    assert llm.plugin_calls[0][0:2] == ("t2i_batch", "red cube")
    assert llm.plugin_calls[0][2]["count"] == 2
    assert llm.plugin_calls[0][2]["seeds"] == [41, 42]
    assert llm.plugin_calls[0][2]["lora_adapters"][0]["scale"] == 0.8


@pytest.mark.basic
def test_output_video_without_media_calls_t2v(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "slow dolly shot over a misty valley",
        output={
            "modality": "video",
            "provider": "mlx-gen",
            "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "num_frames": 17,
            "guidance_2": 3.0,
            "format": "mp4",
        },
    )

    assert response.outputs["video"][0].task == "text_to_video"
    assert response.outputs["video"][0].data == b"mp4"
    assert response.outputs["video"][0].content_type == "video/mp4"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0:2] == ("t2v", "slow dolly shot over a misty valley")
    assert llm.plugin_calls[0][2]["provider"] == "mlx-gen"
    assert llm.plugin_calls[0][2]["model"] == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    assert llm.plugin_calls[0][2]["num_frames"] == 17
    assert llm.plugin_calls[0][2]["guidance_2"] == 3.0


@pytest.mark.basic
def test_output_video_top_level_progress_callback_reaches_t2v_plugin(fake_plugins):
    llm = _FakeProvider()

    def on_progress(event):
        return None

    llm.generate(
        "slow dolly shot",
        output={"task": "t2v", "provider": "mlx-gen"},
        on_progress=on_progress,
    )

    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0] == "t2v"
    assert llm.plugin_calls[0][2]["on_progress"] is on_progress


@pytest.mark.basic
def test_output_video_explicit_spec_progress_callback_wins(fake_plugins):
    llm = _FakeProvider()

    def top_progress(event):
        return None

    def spec_progress(event):
        return None

    llm.generate(
        "slow dolly shot",
        output={"task": "t2v", "on_progress": spec_progress},
        on_progress=top_progress,
    )

    assert llm.plugin_calls[0][0] == "t2v"
    assert llm.plugin_calls[0][2]["on_progress"] is spec_progress


@pytest.mark.basic
@pytest.mark.asyncio
async def test_async_output_video_top_level_progress_callback_reaches_plugin(fake_plugins):
    llm = _NativeAsyncFakeProvider()

    def on_progress(event):
        return None

    await llm.agenerate(
        "slow dolly shot",
        output={"task": "t2v", "provider": "mlx-gen"},
        on_progress=on_progress,
    )

    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0] == "t2v"
    assert llm.plugin_calls[0][2]["on_progress"] is on_progress


@pytest.mark.basic
def test_output_video_with_one_image_media_infers_i2v(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "slow camera push-in",
        media={"type": "image", "path": "first-frame.png", "role": "source"},
        output={"task": "i2v", "provider": "mlx-gen", "guidance_2": 3.5},
    )

    assert response.outputs["video"][0].task == "image_to_video"
    assert response.outputs["video"][0].data == b"mp4"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0] == (
        "i2v",
        "first-frame.png",
        {"prompt": "slow camera push-in", "provider": "mlx-gen", "guidance_2": 3.5},
    )


@pytest.mark.basic
def test_output_video_batch_uses_i2v_batch_and_returns_multiple_items(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "slow camera push-in",
        media={"type": "image", "path": "first-frame.png", "role": "source"},
        output={
            "task": "image_to_video",
            "provider": "mlx-gen",
            "count": 2,
            "seeds": [101, 202],
            "guidance_2": 3.5,
            "flow_shift": 3.0,
            "lora_adapters": [
                {"source": "owner/wan-lora:video.safetensors", "target_role": "high_noise_transformer"}
            ],
        },
    )

    assert [item.data for item in response.outputs["video"]] == [b"i2v-101", b"i2v-202"]
    assert llm.plugin_calls[0][0:2] == ("i2v_batch", "first-frame.png")
    assert llm.plugin_calls[0][2]["prompt"] == "slow camera push-in"
    assert llm.plugin_calls[0][2]["seeds"] == [101, 202]
    assert llm.plugin_calls[0][2]["flow_shift"] == 3.0


@pytest.mark.basic
def test_output_voice_with_text_calls_tts_without_text_model(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        text="Hello from AbstractCore.", output={"modality": "voice", "voice": "coral"}
    )

    assert response.outputs["voice"][0].task == "tts"
    assert response.outputs["voice"][0].data == b"voice-bytes"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0:4] == ("tts", "Hello from AbstractCore.", "coral", "wav")


@pytest.mark.basic
def test_output_voice_tts_forwards_backend_kwargs(fake_plugins):
    llm = _FakeProvider()

    llm.generate(
        text="Hello from AbstractCore.",
        output={
            "modality": "voice",
            "voice": "coral",
            "format": "wav",
            "speed": 1.1,
            "provider": "supertonic",
            "model": "supertonic-3",
            "run_id": "run-1",
            "tags": {"case": "tts"},
            "metadata": {"source": "test"},
        },
    )

    assert llm.plugin_calls[0][0:4] == ("tts", "Hello from AbstractCore.", "coral", "wav")
    assert llm.plugin_calls[0][4]["speed"] == 1.1
    assert llm.plugin_calls[0][4]["provider"] == "supertonic"
    assert llm.plugin_calls[0][4]["model"] == "supertonic-3"
    assert llm.plugin_calls[0][4]["run_id"] == "run-1"
    assert llm.plugin_calls[0][4]["tags"] == {"case": "tts"}
    assert llm.plugin_calls[0][4]["metadata"] == {"source": "test"}


@pytest.mark.basic
def test_output_music_with_text_calls_music_generate(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        text="A bright analog synth hook.",
        output={
            "modality": "music",
            "lyrics": "[Instrumental]",
            "format": "wav",
            "duration_s": 8,
            "model": "ACE-Step/acestep-v15-xl-turbo-diffusers",
        },
    )

    assert response.outputs["music"][0].task == "music_generation"
    assert response.outputs["music"][0].data == b"music-bytes"
    assert response.outputs["music"][0].content_type == "audio/wav"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0:4] == (
        "t2m",
        "A bright analog synth hook.",
        "[Instrumental]",
        "wav",
    )
    assert llm.plugin_calls[0][4]["duration_s"] == 8
    assert llm.plugin_calls[0][4]["model"] == "ACE-Step/acestep-v15-xl-turbo-diffusers"


@pytest.mark.basic
def test_output_sound_uses_text_to_audio_task(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        text="A short notification chime.",
        output={
            "modality": "music",
            "task": "text_to_audio",
            "format": "wav",
        },
    )

    assert response.outputs["sound"][0].task == "sound_generation"
    assert response.outputs["sound"][0].modality == "sound"
    assert response.outputs["sound"][0].data == b"music-bytes"
    assert llm.plugin_calls[0][0:4] == (
        "t2m",
        "A short notification chime.",
        None,
        "wav",
    )


@pytest.mark.basic
def test_output_scene3d_without_media_calls_t23d(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        text="A glossy red cube.",
        output={"modality": "scene3d", "format": "glb", "mc_resolution": 96},
    )

    assert response.outputs["scene3d"][0].task == "text_to_scene3d"
    assert response.outputs["scene3d"][0].data == b"glb-bytes"
    assert response.outputs["scene3d"][0].content_type == "model/gltf-binary"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0:2] == ("t23d", "A glossy red cube.")
    assert llm.plugin_calls[0][2]["mc_resolution"] == 96


@pytest.mark.basic
def test_output_scene3d_with_source_image_calls_i23d(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        text="Turn this into an OBJ mesh.",
        media={"type": "image", "path": "source.png", "role": "source"},
        output={"modality": "scene3d", "task": "image_to_scene3d", "format": "obj"},
    )

    assert response.outputs["scene3d"][0].task == "image_to_scene3d"
    assert response.outputs["scene3d"][0].data == b"obj-bytes"
    assert response.outputs["scene3d"][0].content_type == "model/obj"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0] == ("i23d", "source.png", "Turn this into an OBJ mesh.", {})


@pytest.mark.basic
def test_output_scene3d_provider_field_selects_backend(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_scene3d_plugin_ep()]))

    llm = _FakeProvider()
    resp = llm.generate(
        text="brass desk lamp",
        output={
            "modality": "scene3d",
            "provider": "trellis2",
            "model": "microsoft/TRELLIS.2-4B",
            "format": "glb",
        },
    )

    item = resp.outputs["scene3d"][0]
    assert item.backend_id == "abstract3d:trellis2-local"
    assert item.provider == "abstract3d:trellis2-local"
    assert item.model == "microsoft/TRELLIS.2-4B"
    assert llm.plugin_calls[0][0] == "t23d"
    assert llm.plugin_calls[0][1] == "abstract3d:trellis2-local"


@pytest.mark.basic
def test_output_scene3d_provider_field_selects_step1x_backend(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_scene3d_plugin_ep()]))

    llm = _FakeProvider()
    resp = llm.generate(
        text="red teapot",
        output={
            "modality": "scene3d",
            "provider": "step1x",
            "model": "stepfun-ai/Step1X-3D",
            "format": "glb",
        },
    )

    item = resp.outputs["scene3d"][0]
    assert item.backend_id == "abstract3d:step1x-local"
    assert item.provider == "abstract3d:step1x-local"
    assert item.model == "stepfun-ai/Step1X-3D"
    assert llm.plugin_calls[0][0] == "t23d"
    assert llm.plugin_calls[0][1] == "abstract3d:step1x-local"


@pytest.mark.basic
def test_output_scene3d_unknown_backend_does_not_silently_fall_back(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_scene3d_plugin_ep()]))

    llm = _FakeProvider()
    with pytest.raises(Exception, match="Unknown scene3d backend selector"):
        llm.generate(
            text="brass desk lamp",
            output={"modality": "scene3d", "provider": "definitely-not-a-backend", "format": "glb"},
        )


@pytest.mark.basic
def test_output_music_request_scoped_backend_selection_is_real_and_reporting_is_truthful(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_music_plugin_ep()]))

    llm = _FakeProvider()
    resp = llm.generate(
        text="driving techno groove with punchy kick",
        output={
            "modality": "music",
            "provider": "stable-audio",
            "model": "stabilityai/stable-audio-open-small",
            "duration_s": 10,
            "format": "wav",
        },
    )

    item = resp.outputs["music"][0]
    assert item.backend_id == "abstractmusic:stable-audio"
    assert item.provider == "abstractmusic:stable-audio"
    assert item.model == "stabilityai/stable-audio-open-small"

    # The invoked backend should match the reported backend.
    assert llm.plugin_calls[0][0] == "t2m"
    assert llm.plugin_calls[0][1] == "abstractmusic:stable-audio"
    assert llm.plugin_calls[0][5]["duration_s"] == 10


@pytest.mark.basic
def test_output_music_provider_field_selects_backend(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_music_plugin_ep()]))

    llm = _FakeProvider()
    resp = llm.generate(
        text="cinematic orchestral build",
        output={
            "modality": "music",
            "provider": "acestep",
            "model": "ACE-Step/acestep-v15-xl-turbo-diffusers",
            "duration_s": 8,
            "format": "wav",
        },
    )

    item = resp.outputs["music"][0]
    assert item.backend_id == "abstractmusic:acestep"
    assert item.provider == "abstractmusic:acestep"
    assert llm.plugin_calls[0][1] == "abstractmusic:acestep"


@pytest.mark.basic
def test_output_music_unknown_backend_does_not_silently_fall_back(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_music_plugin_ep()]))

    llm = _FakeProvider()
    with pytest.raises(Exception, match="Unknown music backend selector|Requested music provider/backend"):
        llm.generate(
            text="ambient pads",
            output={"modality": "music", "provider": "definitely-not-a-backend", "format": "wav"},
        )


@pytest.mark.basic
def test_output_music_backend_model_mismatch_fails_with_clear_error(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_music_plugin_ep()]))

    llm = _FakeProvider()
    # The model is declared by another registered backend (its plugin says so), so the
    # named backend is refused by name: no table of model families in AbstractCore.
    with pytest.raises(Exception, match="does not run model 'stabilityai/stable-audio-3-small-music'.*abstractmusic:stable-audio-3"):
        llm.generate(
            text="ambient pads",
            output={
                "modality": "music",
                "provider": "stable-audio",
                "model": "stabilityai/stable-audio-3-small-music",
                "format": "wav",
            },
        )


@pytest.mark.basic
def test_output_music_backend_is_a_synonym_of_provider_and_music_backend_is_refused(monkeypatch):
    """`backend` selects like `provider` on every music path (library, facade, server);
    `music_backend` is the host's configuration key and stays refused as a request field."""
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints([_make_multi_music_plugin_ep()]))
    llm = _FakeProvider()

    resp = llm.generate(text="ambient pads", output={"modality": "music", "backend": "stable-audio", "format": "wav"})
    assert resp.outputs["music"][0].backend_id == "abstractmusic:stable-audio"

    with pytest.raises(ValueError, match="music_backend"):
        llm.generate(text="ambient pads", output={"modality": "music", "music_backend": "stable-audio"})


@pytest.mark.basic
def test_output_voice_with_audio_media_infers_clone_resource(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        text="Optional transcript.",
        media={"type": "audio", "path": "reference.wav", "role": "clone_sample"},
        output={"modality": "voice", "name": "narrator", "consent": "consent-1"},
    )

    assert response.outputs == {}
    assert response.resources["voice"][0].resource_id == "voice-123"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0:5] == (
        "clone",
        "reference.wav",
        "narrator",
        "Optional transcript.",
        "consent-1",
    )


@pytest.mark.basic
def test_output_voice_with_audio_and_voice_id_requires_explicit_task(fake_plugins):
    llm = _FakeProvider()

    with pytest.raises(ValueError, match="ambiguous"):
        llm.generate(
            text="Hello.",
            media={"type": "audio", "path": "reference.wav"},
            output={"modality": "voice", "voice": "existing"},
        )


@pytest.mark.basic
def test_output_voice_with_audio_and_voice_id_without_prompt_is_ambiguous(fake_plugins):
    llm = _FakeProvider()

    with pytest.raises(ValueError, match="ambiguous"):
        llm.generate(
            media={"type": "audio", "path": "reference.wav"},
            output={"modality": "voice", "voice": "existing"},
        )


@pytest.mark.basic
def test_task_only_output_specs_infer_modality(fake_plugins):
    llm = _FakeProvider()

    speech = llm.generate(text="Hello.", output={"task": "tts"})
    image = llm.generate("red square", output={"task": "t2i"})
    video = llm.generate("red square moving", output={"task": "t2v"})
    clone = llm.generate(
        media={"type": "audio", "path": "reference.wav"}, output={"task": "voice_clone"}
    )
    transcript = llm.generate(
        media={"type": "audio", "path": "meeting.wav"}, output={"task": "transcription"}
    )

    assert speech.outputs["voice"][0].task == "tts"
    assert image.outputs["image"][0].task == "image_generation"
    assert video.outputs["video"][0].task == "text_to_video"
    assert clone.resources["voice"][0].resource_id == "voice-123"
    assert transcript.text.content == "transcribed audio"


@pytest.mark.basic
@pytest.mark.parametrize(
    "output",
    [
        {"task": "text_generation"},
        {"modality": "text", "task": "text_generation"},
    ],
)
def test_text_generation_output_selectors_use_normal_text_path(fake_plugins, output):
    llm = _FakeProvider()

    response = llm.generate("Hello.", output=output)

    assert isinstance(response, GenerateResponse)
    assert response.content == "generated:Hello."
    assert llm.provider_calls[0]["kwargs"].get("output") is None
    assert llm.plugin_calls == []


@pytest.mark.basic
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output",
    [
        {"task": "text_generation"},
        {"modality": "text", "task": "text_generation"},
    ],
)
async def test_native_async_text_generation_output_selectors_use_normal_text_path(
    fake_plugins, output
):
    llm = _NativeAsyncFakeProvider()

    response = await llm.agenerate("Hello.", output=output)

    assert isinstance(response, GenerateResponse)
    assert response.content == "async-generated:Hello."
    assert llm.provider_calls[0]["native_async"] is True
    assert llm.provider_calls[0]["kwargs"].get("output") is None
    assert llm.plugin_calls == []


@pytest.mark.basic
def test_output_text_with_audio_and_no_prompt_transcribes(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(media={"type": "audio", "path": "meeting.wav"}, output="text")

    assert response.text.content == "transcribed audio"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0] == ("transcribe", "meeting.wav", {})


@pytest.mark.basic
def test_multi_output_single_text_feeds_image_and_voice(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate(
        "write a short story",
        output=[
            {"id": "story", "modality": "text"},
            {"modality": "image"},
            {"modality": "voice", "format": "mp3"},
        ],
    )

    assert response.text.content == "generated:write a short story"
    assert response.outputs["image"][0].data == b"png-bytes"
    assert response.outputs["voice"][0].data == b"voice-bytes"
    assert len(llm.provider_calls) == 1
    assert llm.plugin_calls[0][0:2] == ("t2i", "generated:write a short story")
    assert llm.plugin_calls[1][0:4] == ("tts", "generated:write a short story", None, "mp3")


@pytest.mark.basic
def test_streaming_non_text_output_raises(fake_plugins):
    llm = _FakeProvider()

    with pytest.raises(ValueError, match="stream=True"):
        llm.generate("hello", output="voice", stream=True)


@pytest.mark.basic
def test_unknown_output_kw_still_reaches_provider(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate("hello", output="json")

    assert response.content == "generated:hello"
    assert llm.provider_calls[0]["kwargs"]["output"] == "json"


@pytest.mark.basic
def test_empty_output_list_still_reaches_provider(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate("hello", output=[])

    assert response.content == "generated:hello"
    assert llm.provider_calls[0]["kwargs"]["output"] == []


@pytest.mark.basic
def test_generated_item_records_backend_and_provider(fake_plugins):
    llm = _FakeProvider()

    response = llm.generate("red cube", output="image")

    item = response.outputs["image"][0]
    assert item.backend_id == "fake-vision"
    assert item.provider == "fake-vision"


@pytest.mark.basic
@pytest.mark.asyncio
async def test_async_output_voice_preserves_media_and_routes_like_sync(fake_plugins):
    llm = _FakeProvider()

    response = await llm.agenerate(
        text="Optional transcript.",
        media={"type": "audio", "path": "reference.wav", "role": "clone_sample"},
        output="voice",
    )

    assert response.resources["voice"][0].resource_id == "voice-123"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0:4] == ("clone", "reference.wav", None, "Optional transcript.")


@pytest.mark.basic
@pytest.mark.asyncio
async def test_native_async_output_routes_through_multimodal_dispatch(fake_plugins):
    llm = _NativeAsyncFakeProvider()

    response = await llm.agenerate("red cube", output="image")

    assert response.outputs["image"][0].data == b"png-bytes"
    assert llm.provider_calls == []
    assert llm.plugin_calls[0][0] == "t2i"


@pytest.mark.basic
def test_media_dict_public_shape_preserves_role():
    media = MediaContent.from_dict({"type": "Image", "path": "source.png", "role": "source"})

    assert media.media_type is MediaType.IMAGE
    assert media.file_path == "source.png"
    assert media.metadata["role"] == "source"


@pytest.mark.basic
def test_transcription_uses_configured_input_voice_route(fake_plugins):
    """Framework backlog 0989: `text/transcription` has no output route; its default
    lives on `input.voice`. The route was resolved and then dropped, so a bare
    transcription reached the voice backend with no provider and ran its own default
    STT engine (openai) instead of the configured local faster-whisper."""

    llm = _FakeProvider()
    llm._abstractcore_capability_defaults = {  # type: ignore[attr-defined]
        "input.voice": {"key": "input.voice", "provider": "faster-whisper", "model": "base"},
    }

    response = llm.generate(
        media={"type": "audio", "path": "meeting.wav"},
        output={"modality": "text", "task": "transcription"},
    )

    assert response.text.content == "transcribed audio"
    kind, _audio, kwargs = llm.plugin_calls[0]
    assert kind == "transcribe"
    assert kwargs["provider"] == "faster-whisper"
    assert kwargs["model"] == "base"


@pytest.mark.basic
def test_transcription_explicit_provider_wins_over_input_voice_route(fake_plugins):
    llm = _FakeProvider()
    llm._abstractcore_capability_defaults = {  # type: ignore[attr-defined]
        "input.voice": {"key": "input.voice", "provider": "faster-whisper", "model": "base"},
    }

    llm.generate(
        media={"type": "audio", "path": "meeting.wav"},
        output={"modality": "text", "task": "transcription", "provider": "openai", "model": "whisper-1"},
    )

    _kind, _audio, kwargs = llm.plugin_calls[0]
    assert kwargs["provider"] == "openai"
    assert kwargs["model"] == "whisper-1"

