import json
import subprocess
import sys
from types import SimpleNamespace

import av
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from musubi_tuner import minimax_h3_train_network as training
from musubi_tuner.minimax_h3 import sample_vae_worker as worker
from musubi_tuner.minimax_h3.one_frame import target_slot_output_paths
from musubi_tuner.minimax_h3.video_vae import MiniMaxH3VideoDecoderModel


class TinyDecoder(torch.nn.Module):
    def decode(self, x):
        return x * 0.5


def test_cpu_video_decode_keeps_half_weights():
    conv = torch.nn.Conv3d(24, 3, 1).half()
    decoder = SimpleNamespace(
        latents_mean=torch.zeros(24),
        latents_std=torch.ones(24),
        post_quant_conv=conv,
        _decode_temporal=conv,
    )
    weight = conv.weight.data_ptr()
    pixels = MiniMaxH3VideoDecoderModel.decode(decoder, torch.ones(1, 24, 1, 2, 2))
    assert pixels.shape == (1, 3, 1, 2, 2) and pixels.isfinite().all()
    assert conv.weight.dtype == torch.float16 and conv.weight.data_ptr() == weight


def inputs(frames=22):
    video = torch.arange(3 * 2 * 16 * 16).reshape(1, 3, 2, 16, 16).float() / 1536
    audio = torch.linspace(-1, 1, 6400).reshape(1, 2, -1) if frames != 1 else None
    metadata = dict(height=16, width=16, seed=5, sigma_points=3, metrics={"joint_denoising": {"seconds": 1.5}})
    if frames == 1:
        metadata.update(target_indices=[-1, 2], target_index=None)
    else:
        metadata.update(frames=frames)
    return video, audio, metadata


@pytest.mark.parametrize("frames", [1, 22])
def test_atomic_job_and_decode(tmp_path, monkeypatch, frames):
    video, audio, metadata = inputs(frames)
    output = tmp_path / ("image.png" if frames == 1 else "video.mp4")
    paths = []
    replace = worker.os.replace

    def record(src, dst):
        assert src.suffix == ".tmp"
        paths.append(dst)
        replace(src, dst)

    monkeypatch.setattr(worker.os, "replace", record)
    manifest = worker.spool_sample_job(tmp_path, output, video, audio, metadata)
    payload = manifest.with_suffix(".safetensors")
    assert paths == [payload, manifest]
    job = json.loads(manifest.read_text())
    assert job["output_name"] == output.name and job["output_path"] == str(output)
    assert job["metadata"] == metadata and job["one_frame_target_indices"] == metadata.get("target_indices")
    raw = load_file(str(payload))
    assert torch.equal(raw["video_latents"], video)
    bundle = SimpleNamespace(video_decoder=TinyDecoder(), audio_decoder=TinyDecoder())
    if audio is not None:
        assert torch.equal(raw["audio_latents"], audio)
        expected = training.decode_latents_sequentially(
            bundle.video_decoder, bundle.audio_decoder, video, audio, torch.device("cpu")
        )
    else:
        assert "audio_latents" not in raw
        expected = SimpleNamespace(video=video * 0.5, audio=None)
    del raw
    saved = []

    def capture(media, *args):
        saved.append(media)

    monkeypatch.setattr(worker, "save_sample", capture)
    result = worker.decode_and_save_sample_job(manifest, bundle, "cpu")
    assert result["ok"] and not list(tmp_path.iterdir())
    assert torch.equal(expected.video, saved[0].video)
    if audio is not None:
        assert torch.equal(expected.audio, saved[0].audio)
    assert result["metrics"]["sequential_av_decode"]["device"] == "cpu"


# Substitute only the checkpoint loaders in a fresh interpreter. Exercise the
# actual module entry point, pipes, codecs and filesystem on both platforms.
BOOTSTRAP = """
import runpy,torch
from musubi_tuner.minimax_h3 import component_loader
class Decoder(torch.nn.Module):
    def decode(self,x):
        return x*0.5
component_loader.load_video_vae_decoder=component_loader.load_audio_vae_decoder=lambda *_:Decoder()
runpy.run_module("musubi_tuner.minimax_h3.sample_vae_worker",run_name="__main__")
"""


def handle(queue=None):
    args = SimpleNamespace(
        vae="v", audio_vae="a", h3_sample_vae_queue_dir=queue, h3_async_sample_vae_device=None if queue else "cpu"
    )
    trainer = training.MiniMaxH3NetworkTrainer()
    obj = trainer.load_vae(args, None, None)
    assert not list(obj.parameters()) and obj.process is None
    return obj


def test_pipe_drain_and_failure(tmp_path, monkeypatch):
    popen = subprocess.Popen

    def spawn(cmd, **kwargs):
        assert cmd[:3] == [sys.executable, "-m", "musubi_tuner.minimax_h3.sample_vae_worker"]
        return popen([sys.executable, "-c", BOOTSTRAP, *cmd[3:]], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    obj = handle()
    job = obj.submit(tmp_path / "clip.mp4", *inputs())
    child = obj.process
    image = tmp_path / "test.png"
    obj.submit(image, *inputs(1))
    obj.close(drain=True)
    assert child.poll() == 0 and not job.exists()
    with av.open(str(tmp_path / "clip.mp4")) as container:
        assert {stream.codec_context.name for stream in container.streams} == {"h264", "aac"}
    assert (tmp_path / "clip.mp4.json").exists()
    for path, index in zip(target_slot_output_paths(image, [-1, 2]), [-1, 2]):
        with Image.open(path) as im:
            assert im.size == (16, 16)
        assert json.loads(path.with_suffix(".json").read_text())["target_index"] == index
    obj = handle()
    v, _, meta = inputs()
    job = obj.submit(tmp_path / "bad.mp4", v, None, meta)
    child = obj.process
    with pytest.raises(RuntimeError, match="audio latents"):
        obj.close(drain=True)
    assert child.poll() != 0 and not job.exists()
    assert "audio latents" in json.loads(job.with_suffix(".failed.json").read_text())["error"]
    assert job.with_suffix(".safetensors").exists()


def test_detached_once(tmp_path):
    queue = tmp_path / "queue"
    dest = tmp_path / "override"
    obj = handle(queue)
    manifest = obj.submit(tmp_path / "clip.mp4", *inputs())
    assert obj.process is None and manifest.exists()
    subprocess.run(
        [
            sys.executable,
            "-c",
            BOOTSTRAP,
            "--watch",
            str(queue),
            "--once",
            "--device",
            "cpu",
            "--vae",
            "v",
            "--audio_vae",
            "a",
            "--output_dir",
            str(dest),
        ],
        check=True,
        timeout=60,
    )
    assert not list(queue.iterdir()) and not (tmp_path / "clip.mp4").exists()
    assert (dest / "clip.mp4").exists() and (dest / "clip.mp4.json").exists()


def test_abort_and_eof(tmp_path):
    proc = subprocess.Popen(
        [sys.executable, "-m", "musubi_tuner.minimax_h3.sample_vae_worker", "--mode", "pipe", "--device", "cpu", "--vae", "unused"],
        stdin=subprocess.PIPE,
    )
    proc.stdin.close()
    assert proc.wait(timeout=60) == 0
    obj = handle()
    obj.submit(tmp_path / "abort.mp4", *inputs())
    proc = obj.process
    obj.close(drain=False)
    assert proc.poll() is not None


@pytest.mark.parametrize("interval", ["nan", "inf"])
def test_invalid_poll_interval(monkeypatch, capsys, interval):
    monkeypatch.setattr(sys, "argv", ["worker", "--mode", "pipe", "--vae", "unused", "--poll_interval", interval])
    with pytest.raises(SystemExit) as exc:
        worker.main()
    assert exc.value.code == 2 and "--poll_interval must be finite" in capsys.readouterr().err


def test_locked_payload_after_save(tmp_path, monkeypatch, caplog):
    output = tmp_path / "image.png"
    manifest = worker.spool_sample_job(tmp_path, output, *inputs(1))
    payload = manifest.with_suffix(".safetensors")
    unlink = worker.Path.unlink

    def locked(path, **kwargs):
        if path == payload:
            assert not manifest.exists()
            raise PermissionError("locked")
        return unlink(path, **kwargs)

    monkeypatch.setattr(worker.Path, "unlink", locked)
    result = worker.decode_and_save_sample_job(manifest, SimpleNamespace(video_decoder=TinyDecoder()), "cpu")
    assert result["ok"] and payload.exists() and "locked" in caplog.text
    assert not manifest.with_suffix(".failed.json").exists()
    assert all(path.exists() for path in target_slot_output_paths(output, [-1, 2]))


@pytest.mark.parametrize("exited", [True, False])
def test_submit_records_worker_exit(tmp_path, exited):
    obj = handle()

    def write(line):
        assert not exited
        raise BrokenPipeError

    obj.process = SimpleNamespace(poll=lambda: 7 if exited else None, returncode=7, stdin=SimpleNamespace(write=write))
    manifest = obj.submit(tmp_path / "clip.mp4", *inputs())
    assert not obj.pending and len(obj.errors) == 1 and not manifest.exists()
    failed = json.loads(manifest.with_suffix(".failed.json").read_text())
    assert failed["output_name"] == "clip.mp4"
    assert "Sample VAE worker exited (7)" in failed["error"] and failed["error"] in obj.errors[0]


def test_failed_job_retains_removed_manifest(tmp_path):
    manifest = tmp_path / "removed.json"
    worker._failed_job(manifest, RuntimeError("failed"), job={"seed": 5})
    assert json.loads(manifest.with_suffix(".failed.json").read_text())["seed"] == 5


def test_trainer_checks_all_training_devices_before_loading_prompts():
    args = SimpleNamespace(h3_async_sample_vae_device="cuda:1")
    accelerator = SimpleNamespace(device=torch.device("cuda:0"), num_processes=2)
    with pytest.raises(ValueError, match="training CUDA"):
        training.MiniMaxH3NetworkTrainer().process_sample_prompts(args, accelerator, "unused.txt")


def test_validation():
    args = SimpleNamespace(h3_async_sample_vae_device="cuda:1", h3_sample_vae_queue_dir="jobs")
    with pytest.raises(ValueError, match="mutually exclusive"):
        worker.validate_sample_worker(args)
    args.h3_sample_vae_queue_dir = None
    worker.validate_sample_worker(args, torch.device("cuda:0"))
    with pytest.raises(ValueError, match="training CUDA"):
        worker.validate_sample_worker(args, torch.device("cuda:0"), num_processes=2)
    with pytest.raises(ValueError, match="training CUDA"):
        worker.validate_sample_worker(args, torch.device("cuda:1"))
    args.h3_async_sample_vae_device = "cuda"
    with pytest.raises(ValueError, match="training CUDA"):
        worker.validate_sample_worker(args, torch.device("cuda:0"))
    args.h3_async_sample_vae_device = "bad"
    with pytest.raises(ValueError):
        worker.validate_sample_worker(args)


def test_queue_trainer_skips_offload_and_decode(tmp_path, monkeypatch):
    trainer = training.MiniMaxH3NetworkTrainer()
    trainer.blocks_to_swap = 2
    args = SimpleNamespace(h3_sample_vae_queue_dir=tmp_path / "jobs", output_name="preview")
    vae = trainer.load_vae(args, None, None)
    video, audio, _ = inputs()
    monkeypatch.setattr(training, "denoise_fl2va", lambda *a, **kw: (video, audio))
    params = {
        training.H3_TEXT_HIDDEN_KEY: torch.zeros(1, 4, 12),
        training.H3_TEXT_TOKEN_TAGS_KEY: torch.zeros(1, 4, dtype=torch.long),
        "prompt": "flowers",
        "frame_count": 22,
        "sample_steps": 3,
        "seed": 5,
    }
    trainer.sample_image_inference(
        SimpleNamespace(device=torch.device("cpu")), args, object(), None, vae, tmp_path, params, None, 10
    )
    (path,) = args.h3_sample_vae_queue_dir.glob("*.json")
    job = json.loads(path.read_text())
    assert job["frame_count"] == 22 and job["metadata"]["prompt"] == "flowers"
    assert job["metadata"]["training_step"] == 10 and job["metadata"]["model_evaluations"] == 2
    assert "sequential_av_decode" not in job["metadata"]["metrics"]
    assert vae.process is None


@pytest.mark.parametrize("fail", [False, True])
def test_trainer_closes_worker_on_exit(monkeypatch, fail):
    calls = []

    def train(self, args):
        self._sample_worker = SimpleNamespace(close=lambda drain: calls.append(drain))
        if fail:
            raise KeyboardInterrupt
        return 42

    monkeypatch.setattr(training.NetworkTrainer, "train", train)
    trainer = training.MiniMaxH3NetworkTrainer()
    if fail:
        with pytest.raises(KeyboardInterrupt):
            trainer.train(None)
    else:
        assert trainer.train(None) == 42
    assert calls == [not fail]
