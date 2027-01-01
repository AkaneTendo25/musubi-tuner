"""Decode training previews from a trusted local pipe or shared spool."""

import argparse
import contextlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid

import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from musubi_tuner.minimax_h3.component_loader import load_audio_vae_decoder, load_video_vae_decoder
from musubi_tuner.minimax_h3.inference import decode_latents_sequentially, save_av_mp4
from musubi_tuner.minimax_h3.one_frame import target_slot_output_paths
from musubi_tuner.utils.device_utils import clean_memory_on_device

logger = logging.getLogger(__name__)


def validate_sample_worker(args, training_device=None, num_processes: int = 1):
    device = getattr(args, "h3_async_sample_vae_device", None)
    queue = getattr(args, "h3_sample_vae_queue_dir", None)
    if queue is not None and not str(queue).strip():
        raise ValueError("--h3_sample_vae_queue_dir needs a directory")
    if device is None:
        return
    if queue is not None:
        raise ValueError("--h3_async_sample_vae_device and --h3_sample_vae_queue_dir are mutually exclusive")
    try:
        worker = torch.device(device)
    except RuntimeError as exc:
        raise ValueError(f"Invalid sample VAE device: {device}") from exc
    if worker.type not in ("cpu", "cuda"):
        raise ValueError("Sample VAE device must be cpu or cuda[:index]")
    if training_device is not None and training_device.type == worker.type == "cuda":
        # A fresh Python process defaults to logical device zero.
        index = training_device.index if training_device.index is not None else torch.cuda.current_device()
        if (worker.index or 0) == index or (worker.index or 0) < int(num_processes):
            raise ValueError("Sample VAE worker cannot use the training CUDA device")


def _atomic_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def spool_sample_job(directory, output, video_latents, audio_latents, metadata):
    manifest, _ = _spool_sample_job(directory, output, video_latents, audio_latents, metadata)
    return manifest


def _spool_sample_job(directory, output, video_latents, audio_latents, metadata):
    directory = Path(directory).absolute()
    directory.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex
    payload = directory / f"{job_id}.safetensors"
    manifest = directory / f"{job_id}.json"
    tensors = {"video_latents": video_latents.detach().cpu().contiguous()}
    if audio_latents is not None:
        tensors["audio_latents"] = audio_latents.detach().cpu().contiguous()
    job = dict(
        job_id=job_id,
        latents_file=payload.name,
        output_path=str(output.absolute()),
        output_name=output.name,
        frame_count=metadata.get("frames", 1),
        height=metadata["height"],
        width=metadata["width"],
        sample_steps=metadata["sigma_points"],
        seed=metadata["seed"],
        one_frame_target_indices=metadata.get("target_indices"),
        metadata=metadata,
        joint_denoising_metrics=metadata["metrics"]["joint_denoising"],
        cuda_autocast=str(torch.get_autocast_dtype("cuda")) if torch.is_autocast_enabled("cuda") else None,
    )
    tmp = payload.with_suffix(".safetensors.tmp")
    try:
        save_file(tensors, str(tmp))
        os.replace(tmp, payload)
        _atomic_json(manifest, job)
    except BaseException:
        tmp.unlink(missing_ok=True)
        payload.unlink(missing_ok=True)
        manifest.with_suffix(".json.tmp").unlink(missing_ok=True)
        raise
    return manifest, job


@torch.no_grad()
def decode_sample(bundle, video, audio, device, frames, slots, decode_av=decode_latents_sequentially):
    if frames != 1:
        if bundle.audio_decoder is None or audio is None:
            raise ValueError("Video samples require --audio_vae and audio latents")
        # The audio decoder uses transposed convolutions whose default CUDA
        # algorithms can differ even on repeated calls with identical inputs.
        with torch.backends.cudnn.flags(enabled=True, deterministic=True) if device.type == "cuda" else contextlib.nullcontext():
            return decode_av(bundle.video_decoder, bundle.audio_decoder, video, audio, device)
    try:
        decoder = bundle.video_decoder
        decoder.to(device).eval()
        if slots is None:
            pixels = decoder.decode(video.to(device)).cpu()
        else:
            pixels = torch.cat([decoder.decode(video[:, :, i : i + 1].to(device)).cpu() for i in range(len(slots))], dim=2)
        return SimpleNamespace(video=pixels, audio=None)
    finally:
        bundle.video_decoder.to("cpu")
        clean_memory_on_device(device)


def decode_metrics(device, started):
    cuda = device.type == "cuda"
    if cuda:
        # perf-lint-ok: Include pending GPU work in the sample worker's elapsed decode time.
        torch.cuda.synchronize(device)
    return dict(
        seconds=time.perf_counter() - started,
        device=str(device),
        peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
        peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30 if cuda else None,
    )


def save_sample(media, output, metadata):
    output.parent.mkdir(parents=True, exist_ok=True)
    if metadata.get("frames", 1) != 1:
        save_av_mp4(media, output, metadata)
        return
    slots = metadata["target_indices"]
    outputs = target_slot_output_paths(output, slots) if slots is not None else (output,)
    for index, image_output in enumerate(outputs):
        pixels = (media.video[0, :, index].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype("uint8")
        Image.fromarray(pixels).save(image_output)
        info = dict(metadata, target_index=slots[index] if slots is not None else metadata["target_index"])
        image_output.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def decode_and_save_sample_job(manifest, bundle, device, output_dir=None):
    manifest = Path(manifest)
    job = None
    try:
        job = json.loads(manifest.read_text(encoding="utf-8"))
        if job["job_id"] != manifest.stem or job["latents_file"] != manifest.with_suffix(".safetensors").name:
            raise ValueError("Mismatched sample manifest and payload names")
        payload = manifest.with_suffix(".safetensors")
        output = Path(job["output_path"])
        if output_dir is not None:
            name = job["output_name"]
            if not name or "/" in name or "\\" in name or ":" in name or name in (".", ".."):
                raise ValueError("Invalid sample output basename")
            output = Path(output_dir) / name
        tensors = load_file(str(payload), device="cpu")
        device = torch.device(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        dtype = {"torch.float16": torch.float16, "torch.bfloat16": torch.bfloat16}.get(job.get("cuda_autocast"))
        with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda" and dtype is not None):
            media = decode_sample(
                bundle,
                tensors["video_latents"],
                tensors.get("audio_latents"),
                device,
                job["frame_count"],
                job["one_frame_target_indices"],
            )
        metadata = job["metadata"]
        metadata["metrics"]["sequential_av_decode"] = decode_metrics(device, started)
        save_sample(media, output, metadata)
        del tensors
        manifest.unlink()
        try:
            payload.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Saved sample but could not remove %s: %s", payload, exc)
        return dict(job_id=manifest.stem, ok=True, output=str(output), metrics=metadata["metrics"])
    except Exception as exc:
        return _failed_job(manifest, exc, job=job)


def _failed_job(manifest, exc, job=None):
    try:
        job = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    error = f"{type(exc).__name__}: {exc}"
    _atomic_json(manifest.with_suffix(".failed.json"), {**(job if isinstance(job, dict) else {}), "error": error})
    manifest.unlink(missing_ok=True)
    return dict(job_id=manifest.stem, ok=False, error=error)


class SampleVAEWorker(torch.nn.Module):
    """Weightless trainer handle. Only managed jobs have a child process."""

    def __init__(self, args):
        super().__init__()
        validate_sample_worker(args)
        self.device_name = getattr(args, "h3_async_sample_vae_device", None)
        self.queue = getattr(args, "h3_sample_vae_queue_dir", None)
        self.vae = getattr(args, "vae", None)
        self.audio_vae = getattr(args, "audio_vae", None)
        self.process = None
        self.pending = set()
        self.errors = []

    def _read(self):
        for line in self.process.stdout:
            try:
                status = json.loads(line)
                if status["job_id"] not in self.pending:
                    raise ValueError("Unexpected job ID")
                if not status["ok"]:
                    self.errors.append(str(status))
                    logger.error("Sample decode failed: %s", status)
                else:
                    logger.info("Sample decoded: %s", status)
                self.pending.remove(status["job_id"])
            except (ValueError, KeyError, TypeError):
                logger.warning("Sample worker: %s", line.rstrip())

    def submit(self, output, video, audio, metadata):
        directory = Path(self.queue) if self.queue else output.parent / ".vae_jobs"
        manifest, job = _spool_sample_job(directory, output, video, audio, metadata)
        logger.info("Queued sample %s", manifest)
        if self.device_name is None:
            return manifest
        if self.process is None:
            cmd = [
                sys.executable,
                "-m",
                "musubi_tuner.minimax_h3.sample_vae_worker",
                "--mode",
                "pipe",
                "--device",
                self.device_name,
                "--vae",
                str(self.vae),
            ]
            if self.audio_vae:
                cmd.extend(["--audio_vae", str(self.audio_vae)])
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env=dict(os.environ, H3_SAMPLE_PARENT_PID=str(os.getpid())),
            )
            self.reader = threading.Thread(target=self._read, daemon=True)
            self.reader.start()
        self.pending.add(manifest.stem)
        try:
            if self.process.poll() is not None:
                raise BrokenPipeError
            print(json.dumps({"job": str(manifest)}), file=self.process.stdin, flush=True)
        except (BrokenPipeError, OSError):
            self.pending.discard(manifest.stem)
            status = _failed_job(manifest, RuntimeError(f"Sample VAE worker exited ({self.process.returncode})"), job=job)
            self.errors.append(str(status))
            logger.error("Sample submission failed: %s", status)
        return manifest

    def close(self, drain=True):
        proc = self.process
        if proc is None:
            return
        try:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
            if drain:
                proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            self.reader.join()
            proc.stdout.close()
            self.process = None
        if drain and (proc.returncode or self.pending or self.errors):
            raise RuntimeError(f"Sample VAE worker exited {proc.returncode}, unfinished={self.pending}, errors={self.errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mode", choices=["pipe"])
    mode.add_argument("--watch", type=Path)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll_interval", type=float, default=1.0)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--audio_vae", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        parser.error("--poll_interval must be finite and positive")
    stop = threading.Event()
    if args.watch:
        args.watch.mkdir(parents=True, exist_ok=True)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
    elif sys.platform == "linux":
        # Also stop during a long decode if the trainer disappears before EOF is read.
        import ctypes

        # A trainer killed during imports may have already been replaced by init.
        parent = int(os.environ.get("H3_SAMPLE_PARENT_PID", os.getppid()))
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent:
            return 1
    bundle = None
    failed = False

    def run(path):
        nonlocal bundle, failed
        try:
            if bundle is None:
                if args.device.type == "cuda":
                    torch.cuda.set_device(args.device.index or 0)
                video = load_video_vae_decoder(args.vae, "cpu")
                bundle = SimpleNamespace(
                    video_decoder=video, audio_decoder=load_audio_vae_decoder(args.audio_vae, "cpu") if args.audio_vae else None
                )
        except Exception as exc:
            status = _failed_job(path, exc)
        else:
            status = decode_and_save_sample_job(path, bundle, args.device, args.output_dir)
        print(json.dumps(status), flush=True)
        failed |= not status["ok"]

    if args.watch:
        while not stop.is_set():
            for path in sorted(args.watch.glob("*.json")):
                if stop.is_set():
                    break
                if len(path.stem) == 32 and all(c in "0123456789abcdef" for c in path.stem):
                    run(path)
            if args.once:
                break
            stop.wait(args.poll_interval)
    else:
        for line in sys.stdin:
            run(Path(json.loads(line)["job"]))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
