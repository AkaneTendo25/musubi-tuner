from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from musubi_tuner.minimax_h3 import inference, integration, references
from musubi_tuner.minimax_h3.cache import H3_REFERENCE_VIDEO_SOURCE_FPS_KEY, logical_cache_key, reference_key_suffix
from musubi_tuner.minimax_h3.inference import encode_reference_media
from musubi_tuner.minimax_h3.media import MediaAsset, MediaModality
from musubi_tuner.minimax_h3.packing import (
    MiniMaxH3GuideGeometry,
    MiniMaxH3ReferenceGeometry,
    build_ref2va_packed_sequence,
    reference_time_span,
)
from musubi_tuner.minimax_h3.references import H3PreparedReference, H3ReferenceKind, reference_video_rope_stride


def _layout(refs, *, reserved=0.0, guides=()):
    return build_ref2va_packed_sequence(
        torch.ones(3, dtype=torch.long),
        refs,
        num_latent_frames=2,
        latent_height=2,
        latent_width=2,
        num_audio_latents=2,
        patch_size=(1, 2, 2),
        reserved_reference_time=reserved,
        guides=guides,
    )


def test_source_time_positions_preserve_reference_order_audio_and_aligned_guide():
    aligned = MiniMaxH3ReferenceGeometry(1, 2, 2, 2, aligned_to_target=True)
    image = MiniMaxH3ReferenceGeometry(0, 1, 2, 2)
    video = MiniMaxH3ReferenceGeometry(1, 2, 2, 2, num_audio_latents=3, video_time_stride=12.0)
    audio = MiniMaxH3ReferenceGeometry(2, num_audio_latents=3)
    refs = (aligned, image, video, audio)
    layout = _layout(refs, guides=(MiniMaxH3GuideGeometry(frame_index=1, num_video_latents=1),))
    # Image uses one unit; the video's two latents span (1 + 4) * 5/3 * 12 = 100;
    # the audio reference uses 3 units. The aligned clip contributes no prefix span.
    assert reference_time_span(refs) == pytest.approx(104.0)
    target_origin = 107.0
    times = layout.position_ids[:, 0]
    torch.testing.assert_close(
        times[layout.video_indices[:2]], torch.tensor([target_origin, target_origin + 5 / 3], dtype=torch.float64)
    )
    assert times[layout.video_indices[2]].item() == 3.0
    torch.testing.assert_close(times[layout.video_indices[3:5]], torch.tensor([4.0, 24.0], dtype=torch.float64))
    torch.testing.assert_close(times[layout.audio_indices[:6]], torch.tensor([4, 5, 6, 4, 5, 6], dtype=torch.float64))
    torch.testing.assert_close(times[layout.audio_indices[6:12]], torch.tensor([104, 105, 106, 104, 105, 106], dtype=torch.float64))
    assert times[layout.video_indices[5]].item() == pytest.approx(target_origin + 5 / 3)
    torch.testing.assert_close(
        times[layout.video_indices[-2:]], torch.tensor([target_origin, target_origin + 5 / 3], dtype=torch.float64)
    )
    torch.testing.assert_close(times[layout.audio_indices[-4:]], torch.tensor([107, 108, 107, 108], dtype=torch.float64))

    # A branch omitting the reference prefix retains the very same target clock.
    empty = _layout((), reserved=reference_time_span(refs))
    torch.testing.assert_close(empty.position_ids[empty.video_indices], layout.position_ids[layout.video_indices[-2:]])
    torch.testing.assert_close(empty.position_ids[empty.audio_indices], layout.position_ids[layout.audio_indices[-4:]])


def test_fractional_rate_and_legacy_positions():
    stride = reference_video_rope_stride(2.5, 29.97)
    assert stride == pytest.approx(9.6)
    source_time = MiniMaxH3ReferenceGeometry(1, 2, 2, 2, video_time_stride=stride)
    legacy = MiniMaxH3ReferenceGeometry(1, 2, 2, 2)
    timed = _layout((source_time,))
    ordinary = _layout((legacy,))
    assert timed.position_ids[timed.video_indices[1], 0].item() == pytest.approx(3 + 16)
    assert ordinary.position_ids[ordinary.video_indices[1], 0].item() == pytest.approx(3 + 5 / 3)
    assert reference_time_span((source_time,)) == pytest.approx(80)
    with pytest.raises(ValueError, match="positive"):
        reference_video_rope_stride(0, 24)
    with pytest.raises(ValueError, match="source fps"):
        reference_video_rope_stride(2, None)
    assert reference_video_rope_stride(2, 1) == 24
    with pytest.raises(ValueError, match="unaligned"):
        _layout((MiniMaxH3ReferenceGeometry(1, 2, 2, 2, aligned_to_target=True, video_time_stride=12),))


def test_reference_decoding_retains_source_fps_and_leaves_aligned_video_on_target_grid(monkeypatch):
    calls = []

    def decode(path, target_frames=None, *, sample_fps=None):
        calls.append((path.name, target_frames, sample_fps))
        return np.zeros((22, 32, 32, 3), dtype=np.uint8), 29.97

    monkeypatch.setattr(references, "_decode_video", decode)
    ordinary = MediaAsset(Path("ordinary.mp4"), MediaModality.VIDEO, "reference", metadata={"include_audio": False})
    aligned = MediaAsset(
        Path("aligned.mp4"), MediaModality.VIDEO, "reference", metadata={"aligned_to_target": True, "include_audio": False}
    )
    prepared = references.prepare_references(
        SimpleNamespace(h3_media_assets=(ordinary, aligned), frame_count=22, bucket_size=(32, 32)),
        video_short_edge=32,
        video_max_pixels=1024,
        video_sample_fps=2.5,
    )
    assert calls == [("ordinary.mp4", None, 2.5), ("aligned.mp4", None, None)]
    assert prepared[0].sample_fps == 2.5 and prepared[0].source_fps == 29.97
    assert prepared[1].source_fps is None and prepared[1].aligned_to_target
    assert prepared[1].frames.shape[0] == 22
    assert references.reference_modality_variant(prepared, "video")[0].source_fps == 29.97


def test_real_reference_video_decodes_two_fps_across_the_clip(tmp_path):
    import av

    path = tmp_path / "source.mp4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        for index in range(60):
            rgb = np.full((32, 32, 3), index * 3, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    asset = MediaAsset(path, MediaModality.VIDEO, "reference", metadata={"include_audio": False})
    prepared = references.prepare_references(
        SimpleNamespace(h3_media_assets=(asset,), frame_count=22, bucket_size=(32, 32)),
        video_short_edge=32,
        video_max_pixels=1024,
        video_sample_fps=2,
    )[0]
    assert prepared.source_fps == 24 and prepared.sample_fps == 2
    assert prepared.frames.shape == (5, 32, 32, 3)
    assert prepared.frames.mean(axis=(1, 2, 3)).tolist() == pytest.approx([0, 36, 72, 108, 144], abs=4)


class _FakeVideoEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def encode_reference(self, pixels, *, image):
        return (torch.zeros(24, 1 if image else 2, 2, 2),)


class _FakeAudioEncoder:
    def encode(self, audio):
        return torch.zeros(2, 32, 1)


def _fake_references():
    frames = np.zeros((5, 32, 32, 3), dtype=np.uint8)
    return (
        H3PreparedReference(H3ReferenceKind.VIDEO, frames=frames, waveform=torch.zeros(2, 800), sample_fps=2, source_fps=24),
        H3PreparedReference(H3ReferenceKind.IMAGE, image=Image.new("RGB", (32, 32))),
        H3PreparedReference(H3ReferenceKind.VIDEO, frames=frames, sample_fps=2, source_fps=30, aligned_to_target=True),
    )


@pytest.mark.parametrize("source_rate,expected_stride", [(24.0, 12.0), (1.0, 24.0)])
def test_inference_and_cache_have_identical_geometry_and_old_caches_stay_legacy(monkeypatch, source_rate, expected_stride):
    monkeypatch.setattr(inference, "load_video_vae_encoder", lambda *_: _FakeVideoEncoder())
    monkeypatch.setattr(inference, "load_audio_vae_encoder", lambda *_: _FakeAudioEncoder())
    original = _fake_references()
    prepared = (replace(original[0], source_fps=source_rate), *original[1:])
    encoded = encode_reference_media(Path("vae"), Path("audio"), prepared, torch.device("cpu"), video_stride_rope=True)
    legacy = encode_reference_media(Path("vae"), Path("audio"), prepared, torch.device("cpu"))
    assert [geometry.video_time_stride for geometry in encoded.geometries] == [expected_stride, 1, 1]
    assert [geometry.video_time_stride for geometry in legacy.geometries] == [1, 1, 1]
    assert encoded.geometries[2].aligned_to_target

    cache_encoder = integration._NativeLatentEncoder(None, None, torch.float32, reference_video_fps=2)
    monkeypatch.setattr(cache_encoder, "_encode_reference_video", lambda content, image: torch.zeros(24, 1 if image else 2, 2, 2))
    monkeypatch.setattr(cache_encoder, "_encode_reference_audio", lambda waveform: torch.zeros(2, 32, 1))
    tensors = cache_encoder._encode_references(None, list(prepared))
    batch = {logical_cache_key(key): value for key, value in tensors.items()}
    source_key = H3_REFERENCE_VIDEO_SOURCE_FPS_KEY + reference_key_suffix(2048, video_sample_fps=2)
    assert batch[source_key].tolist() == [source_rate, 0, 30]
    backend = integration._NativeTrainingBackend(object(), "ref2va", reference_video_fps=2, reference_video_stride_rope=True)
    kwargs = dict(patch_size=(1, 2, 2), video_width=96, audio_width=32, device=torch.device("cpu"), dtype=torch.float32)
    geometry, video_rows, audio_rows = backend._reference_cache(batch, **kwargs)
    assert geometry == encoded.geometries
    assert video_rows.shape == encoded.video_rows.shape and audio_rows.shape == encoded.audio_rows.shape
    video_only, _, _ = backend._reference_cache(batch, reference_modality="video", **kwargs)
    assert [item.video_time_stride for item in video_only] == [expected_stride, 1, 1]
    old_batch = {key: value for key, value in batch.items() if key != source_key}
    with pytest.raises(ValueError, match="re-cache"):
        backend._reference_cache(old_batch, **kwargs)
    backend.reference_video_stride_rope = False
    old_geometry, _, _ = backend._reference_cache(old_batch, **kwargs)
    assert old_geometry == legacy.geometries


def test_safetensors_cache_batch_and_empty_conditioning_keep_reference_timing(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from musubi_tuner.dataset.bucket import BucketBatchManager
    from musubi_tuner.minimax_h3.cache import (
        H3_ALIGNED_GUIDE_COUNT_KEY,
        H3_CONDITIONING_TASK_IDS,
        H3_CONDITIONING_TASK_KEY,
        H3_EMPTY_TEXT_HIDDEN_KEY,
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY,
        H3_REFERENCE_VIDEO_FPS_KEY,
        H3_TEXT_HIDDEN_KEY,
        H3_TEXT_TOKEN_TAGS_KEY,
    )
    from musubi_tuner.minimax_h3.rollout import is_reference_bundle_key

    prepared = _fake_references()
    cache_encoder = integration._NativeLatentEncoder(None, None, torch.float32, reference_video_fps=2)
    monkeypatch.setattr(cache_encoder, "_encode_reference_video", lambda content, image: torch.zeros(24, 1 if image else 2, 2, 2))
    monkeypatch.setattr(cache_encoder, "_encode_reference_audio", lambda waveform: torch.zeros(2, 32, 1))
    latent_tensors = cache_encoder._encode_references(None, list(prepared))
    latent_path, text_path = tmp_path / "latent.safetensors", tmp_path / "text.safetensors"
    save_file(latent_tensors, str(latent_path))
    save_file(
        {
            f"varlen_{H3_TEXT_HIDDEN_KEY}_float32": torch.zeros(3, 8),
            f"varlen_{H3_TEXT_TOKEN_TAGS_KEY}_int64": torch.tensor([1, 0, 1]),
            f"varlen_{H3_EMPTY_TEXT_HIDDEN_KEY}_float32": torch.zeros(3, 8),
            f"varlen_{H3_EMPTY_TEXT_TOKEN_TAGS_KEY}_int64": torch.tensor([1, 0, 1]),
            H3_CONDITIONING_TASK_KEY: torch.tensor(H3_CONDITIONING_TASK_IDS["ref2va"]),
            H3_REFERENCE_VIDEO_FPS_KEY: torch.tensor(2.0, dtype=torch.float64),
            H3_ALIGNED_GUIDE_COUNT_KEY: torch.tensor(1),
        },
        str(text_path),
    )
    item = SimpleNamespace(latent_cache_path=str(latent_path), text_encoder_output_cache_path=str(text_path), item_key="clip")
    batch = BucketBatchManager({(32, 32, 5): [item]}, 1)[0]
    source_key = H3_REFERENCE_VIDEO_SOURCE_FPS_KEY + reference_key_suffix(2048, video_sample_fps=2)
    assert is_reference_bundle_key(source_key)
    torch.testing.assert_close(batch[source_key][0], torch.tensor([24.0, 0.0, 30.0], dtype=torch.float64))
    model = SimpleNamespace(config=SimpleNamespace(in_channels=24, audio_in_channels=32, text_dim=8, patch_size=(1, 2, 2)))
    backend = integration._NativeTrainingBackend(model, mode="ref2va", reference_video_fps=2, reference_video_stride_rope=True)
    outputs = [
        backend._prepare_training_forward(
            model,
            batch,
            torch.zeros(1, 24, 2, 2, 2),
            torch.zeros(1, 2, 32, 2),
            torch.tensor([0.4]),
            torch.tensor([0.5]),
            conditioning=conditioning,
        )
        for conditioning in ("prompt", "empty")
    ]
    torch.testing.assert_close(outputs[0].kwargs["position_ids"], outputs[1].kwargs["position_ids"])
    encoded_geometry, _, _ = backend._reference_cache(
        batch,
        patch_size=(1, 2, 2),
        video_width=96,
        audio_width=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    expected = _layout(encoded_geometry)
    torch.testing.assert_close(outputs[0].kwargs["position_ids"], expected.position_ids)


def test_cli_request_and_dashboard_pass_fps_and_stride(tmp_path):
    from musubi_tuner import minimax_h3_generate_video as generate
    from musubi_tuner.gui_dashboard.command_builder import build_inference_cmd, build_training_cmd
    from musubi_tuner.gui_dashboard.project_schema import ProjectConfig

    parser = generate.create_parser()
    base = ["--model", "h3.safetensors", "--output", "out.mp4", "--prompt", "scene", "--reference_video", "ref.mp4"]
    legacy = generate.request_from_args(parser.parse_args(base))
    assert legacy.reference_video_fps == 0 and not legacy.reference_video_stride_rope
    request = generate.request_from_args(
        parser.parse_args(base + ["--reference_video_fps", "2.5", "--h3_reference_video_stride_rope"])
    )
    assert request.reference_video_fps == 2.5 and request.reference_video_stride_rope
    with pytest.raises(ValueError, match="positive"):
        generate.request_from_args(parser.parse_args(base + ["--h3_reference_video_stride_rope"]))

    config = ProjectConfig(project_dir=str(tmp_path))
    config.inference.h3_model = "h3.safetensors"
    config.inference.prompt = "scene"
    config.inference.h3_reference_video = "ref.mp4"
    config.inference.h3_reference_video_fps = 2.5
    config.inference.h3_reference_video_stride_rope = True
    config.training.model_type = "minimax_h3"
    config.training.h3_model = "h3.safetensors"
    config.training.reference_video_fps = 2.5
    config.training.h3_reference_video_stride_rope = True
    config = ProjectConfig.model_validate_json(config.model_dump_json())
    command = build_inference_cmd(config)
    script_index = next(i for i, arg in enumerate(command) if arg.endswith("minimax_h3_generate_video.py"))
    from_gui = generate.request_from_args(parser.parse_args(command[script_index + 1 :]))
    assert from_gui.reference_video_fps == 2.5 and from_gui.reference_video_stride_rope
    train_command = build_training_cmd(config)
    assert train_command[train_command.index("--reference_video_fps") + 1] == "2.5"
    assert "--h3_reference_video_stride_rope" in train_command


def test_adapter_metadata_warns_when_inference_reference_timing_differs(tmp_path):
    from safetensors.torch import save_file

    from musubi_tuner.minimax_h3.request import H3GenerationRequest, H3Reference, ReferenceKind

    path = tmp_path / "adapter.safetensors"
    save_file(
        {"dummy": torch.ones(1)},
        str(path),
        metadata={"ss_h3_reference_video_fps": "2", "ss_h3_reference_video_stride_rope": "True"},
    )
    request = H3GenerationRequest(
        "scene",
        Path("out.mp4"),
        references=(H3Reference(Path("ref.mp4"), ReferenceKind.VIDEO),),
        reference_video_fps=2,
        reference_video_stride_rope=True,
    )
    assert integration.warn_target_slot_metadata(path, request) == []
    warnings = integration.warn_target_slot_metadata(
        path, replace(request, reference_video_fps=0, reference_video_stride_rope=False)
    )
    assert any("reference-video FPS" in message for message in warnings)
    assert any("reference-video source-time RoPE" in message for message in warnings)


def test_native_request_forwards_fps_to_reference_decoder_without_retiming_guides(monkeypatch):
    from musubi_tuner.minimax_h3.request import H3GenerationRequest, H3Reference, ReferenceKind

    captured = {}
    prepared = (_fake_references()[0],)

    def prepare(item, *args, **kwargs):
        captured.update(item=item, fps=kwargs.get("video_sample_fps"))
        return prepared

    monkeypatch.setattr(integration, "prepare_references", prepare)
    generator = integration._NativeGenerator.__new__(integration._NativeGenerator)
    generator.reference_image_short_edge = 2048
    generator.reference_image_size_mode = "short_edge"
    generator.reference_image_max_pixels = 0
    generator.reference_video_short_edge = 768
    generator.reference_video_max_pixels = 1032192
    request = H3GenerationRequest(
        "scene",
        Path("out.mp4"),
        references=(H3Reference(Path("ref.mp4"), ReferenceKind.VIDEO),),
        reference_video_fps=2,
        reference_video_stride_rope=True,
    )
    assert generator._prepare_references(request, 32, 32) == prepared
    assert captured["fps"] == 2
    assert captured["item"].h3_media_assets[0].modality is MediaModality.VIDEO


def test_training_preview_video_uses_same_rate_and_stride(monkeypatch):
    from musubi_tuner import minimax_h3_train_network as training
    from musubi_tuner.minimax_h3.cache import H3_TEXT_HIDDEN_KEY, H3_TEXT_TOKEN_TAGS_KEY

    args = training.create_parser().parse_args(
        [
            "--sdpa",
            "--h3_training_mode",
            "ref2va",
            "--reference_video_fps",
            "2",
            "--h3_reference_video_stride_rope",
            "--text_encoder",
            "encoder",
            "--vae",
            "vae",
            "--audio_vae",
            "audio",
        ]
    )
    prompt = {"prompt": "scene", "reference_path": ["ref.mp4"], "frame_count": 22, "height": 32, "width": 32}
    monkeypatch.setattr(training, "load_prompts", lambda *_: [prompt])
    calls = {}

    class Encoder:
        def encode_reference_prompt(self, text, prepared):
            return {H3_TEXT_HIDDEN_KEY: torch.zeros(3, 5120), H3_TEXT_TOKEN_TAGS_KEY: torch.ones(3, dtype=torch.long)}

        def close(self):
            pass

    def prepare(item, *values):
        calls["item"], calls["fps"] = item, values[-1]
        return (replace(_fake_references()[0], waveform=None),)

    monkeypatch.setattr(training, "create_conditioning_encoder", lambda **kwargs: Encoder())
    monkeypatch.setattr(training, "prepare_references", prepare)
    monkeypatch.setattr(training, "encode_keyframe_images", lambda *_: [])
    monkeypatch.setattr(inference, "load_video_vae_encoder", lambda *_: _FakeVideoEncoder())
    trainer = training.MiniMaxH3NetworkTrainer()
    result = trainer.process_sample_prompts(args, SimpleNamespace(device=torch.device("cpu"), num_processes=1), "prompts.txt")
    assert calls["fps"] == 2
    assert calls["item"].h3_media_assets[0].modality is MediaModality.VIDEO
    assert result[0]["_h3_encoded_references"].geometries[0].video_time_stride == 12
