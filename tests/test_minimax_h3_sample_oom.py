from __future__ import annotations

import sys
import weakref
from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.minimax_h3 import inference
from musubi_tuner import minimax_h3_train_network as training


class _Scratch:
    pass


class _Decoder:
    def __init__(self, name, events, fail_at=None):
        self.name = name
        self.events = events
        self.fail_at = fail_at
        self.location = "cpu"
        self.failed_frame = None

    def _fail_once(self, stage):
        if self.fail_at == stage:
            self.fail_at = None
            scratch = _Scratch()
            self.failed_frame = weakref.ref(scratch)
            raise torch.cuda.OutOfMemoryError(f"{self.name} {stage}")

    def to(self, target):
        self.location = "cpu" if isinstance(target, str) else "device"
        self.events.append((self.name, f"to-{self.location}"))
        if self.location == "device":
            self._fail_once("transfer")
        return self

    def eval(self):
        self.events.append((self.name, "eval"))
        self._fail_once("eval")
        return self

    def decode(self, latents):
        del latents
        self.events.append((self.name, "decode"))
        self._fail_once("decode")
        if self.name == "video":
            return torch.zeros(1, 3, 4, 2, 2)
        return torch.zeros(1, 2, 6000)


@pytest.mark.parametrize("failing_decoder", ["video", "audio"])
@pytest.mark.parametrize("stage", ["transfer", "eval", "decode"])
def test_sequential_decode_returns_active_decoder_to_cpu_after_failure(monkeypatch, failing_decoder, stage):
    events = []
    monkeypatch.setattr(inference, "clean_memory_on_device", lambda _device: events.append(("inference", "clean")))
    video = _Decoder("video", events, stage if failing_decoder == "video" else None)
    audio = _Decoder("audio", events, stage if failing_decoder == "audio" else None)

    with pytest.raises(torch.cuda.OutOfMemoryError):
        inference.decode_latents_sequentially(video, audio, torch.zeros(1), torch.zeros(1), torch.device("cpu"))

    assert video.location == audio.location == "cpu"
    assert events[-2:] == [(failing_decoder, "to-cpu"), ("inference", "clean")]
    if failing_decoder == "video":
        assert all(name != "audio" for name, _ in events)
    else:
        assert events.index(("video", "to-cpu")) < events.index(("audio", "to-device"))


class _Transformer:
    def __init__(self, events, decoders, failed_decoder):
        self.events = events
        self.decoders = decoders
        self.failed_decoder = failed_decoder

    def _check_failed_decode_released(self):
        assert sys.exc_info() == (None, None, None)
        assert self.failed_decoder.failed_frame is not None
        assert self.failed_decoder.failed_frame() is None
        assert all(decoder.location == "cpu" for decoder in self.decoders)

    def to(self, target):
        if isinstance(target, str):
            self._check_failed_decode_released()
            self.events.append(("transformer", "offload"))
        else:
            self.events.append(("transformer", "restore"))
        return self

    def offload_block_swap_to_cpu(self):
        self._check_failed_decode_released()
        self.events.append(("transformer", "offload"))

    def move_to_device_except_swap_blocks(self, _device):
        self.events.append(("transformer", "restore"))

    def switch_block_swap_for_inference(self):
        self.events.append(("transformer", "inference"))


def _sample(monkeypatch, video, audio, transformer, frame_count, *, block_swap):
    monkeypatch.setattr(training, "denoise_fl2va", lambda *_args, **_kwargs: (torch.zeros(1), torch.zeros(1)))
    monkeypatch.setattr(training, "clean_memory_on_device", lambda _device: video.events.append(("training", "clean")))
    monkeypatch.setattr(inference, "clean_memory_on_device", lambda _device: video.events.append(("inference", "clean")))
    trainer = object.__new__(training.MiniMaxH3NetworkTrainer)
    trainer.blocks_to_swap = int(block_swap)
    trainer._overlay_training_only = False
    trainer._overlay_network = None
    trainer._h3_sample_keep_dit_resident = True
    sample = {
        training.H3_TEXT_HIDDEN_KEY: torch.zeros(1, 4, 12),
        training.H3_TEXT_TOKEN_TAGS_KEY: torch.zeros(1, 4, dtype=torch.long),
        "frame_count": frame_count,
        "sample_steps": 1,
    }
    return trainer._generate_sample(
        SimpleNamespace(device=torch.device("cpu")),
        transformer,
        SimpleNamespace(video_decoder=video, audio_decoder=audio),
        sample,
    )[0]


@pytest.mark.parametrize("block_swap", [False, True])
def test_sample_audio_oom_releases_failed_frame_then_retries(monkeypatch, block_swap):
    events = []
    video = _Decoder("video", events)
    audio = _Decoder("audio", events, "decode")
    transformer = _Transformer(events, (video, audio), audio)

    media = _sample(monkeypatch, video, audio, transformer, 4, block_swap=block_swap)

    assert media.video is not None and media.audio is not None
    assert events.count(("video", "decode")) == events.count(("audio", "decode")) == 2
    assert events.index(("audio", "to-cpu")) < events.index(("transformer", "offload"))
    assert events.index(("transformer", "offload")) < events.index(("training", "clean"), 1)
    assert events[-2:] == (
        [("transformer", "restore"), ("transformer", "inference")]
        if block_swap
        else [("inference", "clean"), ("transformer", "restore")]
    )
    assert video.location == audio.location == "cpu"


def test_single_frame_decoder_transfer_oom_cleans_up_before_retry(monkeypatch):
    events = []
    video = _Decoder("video", events, "transfer")
    audio = _Decoder("audio", events)
    transformer = _Transformer(events, (video, audio), video)

    media = _sample(monkeypatch, video, audio, transformer, 1, block_swap=True)

    assert media.video is not None and media.audio is None
    assert events.count(("video", "to-device")) == 2
    assert events.count(("video", "decode")) == 1
    assert events.index(("video", "to-cpu")) < events.index(("transformer", "offload"))
    assert not any(name == "audio" for name, _ in events)
    assert events[-2:] == [("transformer", "restore"), ("transformer", "inference")]
