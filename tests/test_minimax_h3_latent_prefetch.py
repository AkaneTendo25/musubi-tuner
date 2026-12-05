"""Regression tests for opt-in CPU reference prefetch during H3 latent caching."""

from __future__ import annotations

import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from PIL import Image

from musubi_tuner.minimax_h3 import integration
from musubi_tuner.minimax_h3.media import MediaAsset, MediaModality


class _DummyVideoEncoder:
    def __init__(self, on_encode=None) -> None:
        self._on_encode = on_encode

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        if self._on_encode is not None:
            self._on_encode()
        batch = pixels.shape[0]
        return torch.full((batch, 24, 2, 4, 4), float(pixels.mean().item()), dtype=torch.float32)

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        if self._on_encode is not None:
            self._on_encode()
        batch = pixels.shape[0]
        return torch.full((batch, 24, 1, 4, 4), float(pixels.mean().item()), dtype=torch.float32)


def _make_encoder(on_encode=None) -> integration._NativeLatentEncoder:
    enc = integration._NativeLatentEncoder.__new__(integration._NativeLatentEncoder)
    enc.video_encoder = _DummyVideoEncoder(on_encode=on_encode)
    enc.audio_encoder = None
    enc.device = torch.device("cpu")
    enc.output_dtype = torch.float32
    enc.reference_image_short_edge = 32
    enc.reference_image_size_mode = "short_edge"
    enc.reference_image_max_pixels = 0
    enc.reference_video_short_edge = 32
    enc.reference_video_max_pixels = 32 * 32
    enc.reference_video_fps = 0.0
    enc._video_pixels = lambda content: torch.from_numpy(content[None] if content.ndim == 3 else content).float()
    enc._encode_reference_video_batch = lambda contents, image: [
        torch.full((24, 1, 4, 4), float(np.mean(c)), dtype=torch.float32) for c in contents
    ]
    enc._encode_references = lambda item, refs, pooled: {
        **{f"ref_{slot}": latent for slot, latent in sorted(pooled.items())},
        **{f"ref_audio_{i}": ref.waveform.clone() for i, ref in enumerate(refs) if ref.waveform is not None},
    }
    return enc


def _write_tiny_video(path: Path, value: int, frames: int = 5) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width = 48
        stream.height = 48
        stream.pix_fmt = "yuv420p"
        for f in range(frames):
            arr = np.full((48, 48, 3), min(255, value + f * 5), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _write_tiny_wav(path: Path, sample_rate: int = 32_000, samples: int = 6400) -> None:
    t = np.linspace(0.0, 1.0, samples, dtype=np.float32)
    pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype(np.int16)
    stereo = np.stack([pcm, pcm], axis=-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo.tobytes())


def _make_item(tmp_path: Path, idx: int, *, include_video_and_audio_ref: bool = False) -> SimpleNamespace:
    img_path = tmp_path / f"ref_{idx}.png"
    arr = np.full((48, 48, 3), 20 + idx * 30, dtype=np.uint8)
    Image.fromarray(arr).save(img_path)
    target = MediaAsset(path=tmp_path / f"target_{idx}.png", modality=MediaModality.IMAGE, role="target")
    assets = [target, MediaAsset(path=img_path, modality=MediaModality.IMAGE, role="reference")]
    if include_video_and_audio_ref:
        vid_path = tmp_path / f"ref_vid_{idx}.mp4"
        wav_path = tmp_path / f"ref_aud_{idx}.wav"
        _write_tiny_video(vid_path, value=40 + idx * 20)
        _write_tiny_wav(wav_path)
        assets.append(MediaAsset(path=vid_path, modality=MediaModality.VIDEO, role="reference", metadata={"include_audio": False}))
        assets.append(MediaAsset(path=wav_path, modality=MediaModality.AUDIO, role="reference"))
    return SimpleNamespace(
        item_key=f"item_{idx}",
        content=np.full((32, 32, 3), 10 + idx * 15, dtype=np.uint8),
        bucket_size=(32, 32),
        original_size=(32, 32),
        frame_count=5 if include_video_and_audio_ref else 1,
        h3_target_mode="video",
        h3_image_mode="none",
        h3_one_frame=False,
        h3_media_assets=tuple(assets),
    )


def test_latent_prefetch_barrier_overlap_and_multimodal_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = [_make_item(tmp_path, i, include_video_and_audio_ref=True) for i in range(2)]
    monkeypatch.delenv("MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS", raising=False)
    seq_enc = _make_encoder()
    seq_out = seq_enc.encode_latents(items)

    # Barrier(2) succeeds ONLY when encode_image and item_0's prepare_references execute concurrently.
    barrier = threading.Barrier(2, timeout=3.0)
    orig_prepare = integration.prepare_references

    def concurrent_prepare(item, *args, **kwargs):
        if item.item_key == "item_0":
            barrier.wait()
        return orig_prepare(item, *args, **kwargs)

    def on_encode():
        barrier.wait()

    monkeypatch.setattr(integration, "prepare_references", concurrent_prepare)
    monkeypatch.setenv("MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS", "2")
    par_enc = _make_encoder(on_encode=on_encode)
    par_out = par_enc.encode_latents(items)

    assert len(par_out) == len(seq_out)
    for expected, actual in zip(seq_out, par_out):
        assert {"ref_0", "ref_1", "ref_audio_2"}.issubset(expected.keys())
        assert set(expected.keys()) == set(actual.keys())
        for key in expected:
            assert torch.equal(expected[key], actual[key])


def test_latent_prefetch_cancels_queued_joins_running_and_propagates_worker_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = [_make_item(tmp_path, i) for i in range(3)]
    enc = _make_encoder()

    monkeypatch.setenv("MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS", "bogus")
    with pytest.raises(ValueError, match="MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS"):
        enc.encode_latents(items)

    monkeypatch.setenv("MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS", "-1")
    with pytest.raises(ValueError, match="non-negative"):
        enc.encode_latents(items)

    # With 1 worker, item 0 runs while items 1 and 2 sit queued. When target encoding fails,
    # queued items must be cancelled and running item 0 must be joined before encode_latents exits.
    monkeypatch.setenv("MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS", "1")
    started_keys: list[str] = []
    job0_started = threading.Event()
    release_job0 = threading.Event()
    job0_finished = threading.Event()
    cancelled_count = 0
    orig_executor_cls = integration.ThreadPoolExecutor

    class _ObservingExecutor(orig_executor_cls):
        def submit(self, fn, /, *args, **kwargs):
            fut = super().submit(fn, *args, **kwargs)
            orig_cancel = fut.cancel

            def tracked_cancel():
                nonlocal cancelled_count
                result = orig_cancel()
                if result:
                    cancelled_count += 1
                    if cancelled_count == 2:
                        release_job0.set()
                return result

            fut.cancel = tracked_cancel
            return fut

    def slow_prepare(item, *args, **kwargs):
        started_keys.append(item.item_key)
        job0_started.set()
        assert release_job0.wait(timeout=3.0)
        job0_finished.set()
        return ()

    monkeypatch.setattr(integration, "ThreadPoolExecutor", _ObservingExecutor)
    monkeypatch.setattr(integration, "prepare_references", slow_prepare)

    def boom():
        assert job0_started.wait(timeout=3.0)
        raise RuntimeError("simulated encode failure")

    with pytest.raises(RuntimeError, match="simulated encode failure"):
        _make_encoder(on_encode=boom).encode_latents(items)

    assert cancelled_count == 2
    assert job0_finished.is_set(), "running prefetch worker must be joined before exiting"
    assert started_keys == ["item_0"], f"queued prefetch jobs should have been cancelled, got {started_keys}"
    monkeypatch.setattr(integration, "ThreadPoolExecutor", orig_executor_cls)

    # Worker exceptions must propagate cleanly in item order.
    monkeypatch.setenv("MUSUBI_TUNER_H3_LATENT_PREFETCH_WORKERS", "auto")

    def failing_prepare(item, *args, **kwargs):
        if item.item_key == "item_1":
            raise OSError("corrupt reference file")
        return ()

    monkeypatch.setattr(integration, "prepare_references", failing_prepare)
    with pytest.raises(OSError, match="corrupt reference file"):
        _make_encoder().encode_latents(items)
