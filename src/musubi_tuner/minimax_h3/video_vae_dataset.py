"""Deterministic H3 video tile plans and worker-side RGB decoding."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .video_vae import MiniMaxH3VideoEncoderModel
from .video_vae_cache import VideoVAEViewSpec, read_view_cache, temporal_windows_for_clip


def _av_frames(path, start, count, seek):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if seek:
            if stream.start_time is None or not stream.average_rate or not stream.time_base:
                raise ValueError("Missing video time base")
            step = 1 / (stream.average_rate * stream.time_base)
            container.seek(stream.start_time + int(start * step), stream=stream, backward=True, any_frame=False)
        previous = None
        for i, frame in enumerate(container.decode(stream)):
            if seek:
                if frame.pts is None:
                    raise ValueError("Missing frame timestamp")
                position = (frame.pts - stream.start_time) / step
                i = round(position)
                if abs(i - position) > 0.001 or (previous is None and i > start) or (previous is not None and i != previous + 1):
                    raise ValueError("Unreliable frame timestamps")
                previous = i
            if i >= start:
                yield frame.to_ndarray(format="rgb24")
            if i + 1 >= start + count:
                break


def _cv_frames(path, start, count):
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(start + count):
            ok, frame = cap.read()
            if not ok:
                break
            if i >= start:
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def decode_video_window_u8(
    video_path: str | Path,
    start_frame: int,
    num_frames: int,
    target_height: int,
    target_width: int,
    backend: str = "pyav",
    *,
    use_seek: bool = False,
) -> np.ndarray:
    """Read exactly the requested RGB interval, falling back to sequential decode on ambiguous seeks."""
    if start_frame < 0 or num_frames <= 0 or min(target_height, target_width) <= 0 or target_height % 16 or target_width % 16:
        raise ValueError("Invalid frame interval or resolution (must be multiples of 16)")
    if backend not in ("pyav", "pyav_seek", "cv2"):
        raise ValueError(f"Unknown video backend: {backend}")
    out = np.empty((num_frames, target_height, target_width, 3), dtype=np.uint8)

    def collect(frames):
        n = 0
        for frame in frames:
            if frame.shape[:2] != (target_height, target_width):
                mode = cv2.INTER_AREA if frame.shape[0] >= target_height and frame.shape[1] >= target_width else cv2.INTER_LINEAR
                cv2.resize(frame, (target_width, target_height), dst=out[n], interpolation=mode)
            else:
                out[n] = frame
            n += 1
        if n != num_frames:
            raise ValueError(f"Short video {video_path}: got {n} of {num_frames} frames at {start_frame}")
        return out

    if backend == "cv2":
        return collect(_cv_frames(video_path, start_frame, num_frames))
    if (use_seek or backend == "pyav_seek") and start_frame:
        try:
            return collect(_av_frames(video_path, start_frame, num_frames, True))
        except (av.error.FFmpegError, ValueError, OverflowError, ZeroDivisionError):
            pass
    return collect(_av_frames(video_path, start_frame, num_frames, False))


def tile_starts(length: int) -> list[int]:
    if length < 256 or length % 16:
        raise ValueError("Tile grid requires an aligned dimension of at least 256")
    return MiniMaxH3VideoEncoderModel._split_tiles(MiniMaxH3VideoEncoderModel, length, 256, 64)[0]


@dataclass(frozen=True)
class SamplePlan:
    view_index: int
    t_tok: int
    f0: int
    y0: int
    x0: int
    axis: str
    overlap_px: int
    coord_key: str
    jitter_scale: float
    apply_noise: bool
    noise_seed: int
    seed: int
    epoch: int
    signature: str
    cursor: int = 0

    @property
    def bucket_id(self):
        return f"{self.axis}{self.overlap_px}" if self.overlap_px else "single"

    @property
    def sampler_checkpoint(self):
        return dict(signature=self.signature, seed=self.seed, epoch=self.epoch, cursor=self.cursor)


class BucketedVideoVAEBatchSampler(Sampler[list[SamplePlan]]):
    """Call advance_consumed(batch["sampler_checkpoint"]) after each consumed batch.

    Prefetch advances only iterator-local queues. Replaying a cursor needs no media or cache reads.
    Call set_epoch for a new shuffle. Partial buckets are flushed at epoch end.
    """

    def __init__(
        self,
        views: list[VideoVAEViewSpec],
        batch_size: int | None = None,
        *,
        seed=0,
        weighted_sampling=False,
        stitch_prob=0.28,
        jitter_prob=0.1,
        motion_crop_prob=0.5,
        frag_crop_prob=0.0,
        latent_noise_prob=0.25,
    ):
        self.views = tuple(views)
        self.batch_size = batch_size
        self.seed = seed
        self.weighted_sampling = weighted_sampling
        self.stitch_prob = stitch_prob
        self.jitter_prob = jitter_prob
        self.motion_crop_prob = motion_crop_prob
        self.frag_crop_prob = frag_crop_prob
        self.latent_noise_prob = latent_noise_prob
        probabilities = (stitch_prob, jitter_prob, motion_crop_prob, frag_crop_prob, latent_noise_prob)
        if any(not 0 <= p <= 1 for p in probabilities):
            raise ValueError("Probabilities must be in [0,1]")
        if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("Invalid batch size")
        self.indices = [i for i, v in enumerate(self.views) for _ in range(v.repeat_count)]
        self.views_per_epoch = len(self.indices)
        dimensions = {n for v in self.views for n in (v.target_height, v.target_width)}
        self.grids = {n: tile_starts(n) for n in dimensions}
        settings = (batch_size, weighted_sampling, probabilities)
        digest = hashlib.sha256(repr(settings).encode())
        for view in self.views:
            digest.update(
                repr(
                    (
                        view.view_id,
                        view.frame_offset,
                        view.num_frames,
                        view.target_height,
                        view.target_width,
                        view.is_replay,
                        view.repeat_count,
                        view.sample_weight,
                        view.batch_size,
                    )
                ).encode()
            )
        self.signature = digest.hexdigest()
        self.set_epoch(0)

    def set_epoch(self, epoch: int):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Invalid epoch")
        self.epoch = epoch
        self.cursor = 0
        self._length = None

    def state_dict(self) -> dict:
        return dict(signature=self.signature, seed=self.seed, epoch=self.epoch, cursor=self.cursor)

    def load_state_dict(self, state: dict) -> None:
        if (
            state["signature"] != self.signature
            or type(state["seed"]) is not int
            or type(state["cursor"]) is not int
            or not 0 <= state["cursor"] <= self.views_per_epoch
        ):
            raise ValueError("Incompatible sampler checkpoint")
        self.set_epoch(state["epoch"])
        self.seed = state["seed"]
        self.cursor = state["cursor"]

    def advance_consumed(self, batch_step_state: dict):
        if batch_step_state != {**self.state_dict(), "cursor": self.cursor + 1}:
            raise ValueError("Out-of-order sampler checkpoint")
        self.cursor += 1

    def _plan(self, rng, index):
        view = self.views[index]
        t, f = rng.choice(temporal_windows_for_clip(view.num_frames))
        ys, xs = self.grids[view.target_height], self.grids[view.target_width]
        noise = rng.random() < self.latent_noise_prob
        axis, overlap, key, jitter = "x", 0, "", 1.0
        if rng.random() < self.stitch_prob and (len(xs) > 1 or len(ys) > 1):
            if len(xs) == 1 or (len(ys) > 1 and rng.random() < 0.3):
                axis = "y"
                i = rng.randrange(len(ys) - 1)
                y, x = ys[i], rng.choice(xs)
                overlap = y + 256 - ys[i + 1]
            else:
                i = rng.randrange(len(xs) - 1)
                y, x = rng.choice(ys), xs[i]
                overlap = x + 256 - xs[i + 1]
        else:
            if not view.is_replay and rng.random() < self.motion_crop_prob:
                key = "fragment_coords" if rng.random() < self.frag_crop_prob else "contour_coords"
                y = x = 0
            elif rng.random() < 0.5:
                y, x = rng.choice(ys), rng.choice(xs)
            else:
                y = rng.randint(0, (view.target_height - 256) // 16) * 16
                x = rng.randint(0, (view.target_width - 256) // 16) * 16
            if rng.random() < self.jitter_prob:
                jitter = rng.uniform(0.98, 1.05)
        return SamplePlan(
            index, t, f, y, x, axis, overlap, key, jitter, noise, rng.getrandbits(63), self.seed, self.epoch, self.signature
        )

    def _batches(self):
        rng = random.Random(self.seed + self.epoch)
        order = self.indices.copy()
        if self.weighted_sampling:
            order = rng.choices(order, weights=[self.views[i].sample_weight for i in order], k=len(order))
        else:
            rng.shuffle(order)
        queues = defaultdict(list)
        for index in order:
            plan = self._plan(rng, index)
            size = self.batch_size or self.views[index].batch_size
            key = (plan.bucket_id, size)
            queues[key].append(plan)
            if len(queues[key]) == size:
                yield queues.pop(key)
        yield from queues.values()

    def __iter__(self):
        consumed = self.cursor
        for step, batch in enumerate(self._batches(), 1):
            if step > consumed:
                yield [replace(plan, cursor=step) for plan in batch]

    def __len__(self):
        if self._length is None:
            self._length = sum(1 for _ in self._batches())
        return self._length - self.cursor


class VideoVAEDecoderDataset(Dataset):
    def __init__(
        self, views: list[VideoVAEViewSpec], *, video_backend="pyav", latent_noise_std=0.0, vae_sha256=None, fingerprint_mode="stat"
    ):
        self.views = tuple(views)
        self.video_backend = video_backend
        self.latent_noise_std = latent_noise_std
        self.vae_sha256 = vae_sha256
        self.fingerprint_mode = fingerprint_mode

    def __len__(self):
        return len(self.views)

    def __getitem__(self, plan: SamplePlan):
        view = self.views[plan.view_index]
        cache = read_view_cache(view, self.vae_sha256, self.fingerprint_mode)
        y, x = plan.y0, plan.x0
        if plan.coord_key:
            y, x = cache[plan.coord_key][plan.t_tok // 5].tolist()
        z = cache["latents"][:, plan.t_tok : plan.t_tok + 7]
        if plan.apply_noise and self.latent_noise_std > 0:
            generator = torch.Generator().manual_seed(plan.noise_seed)
            noise = torch.randn(z.shape, generator=generator, dtype=torch.float32)
            z = (z.float() + noise * self.latent_noise_std).half()

        def tile(top, left):
            return z[..., top // 16 : top // 16 + 16, left // 16 : left // 16 + 16]

        a = tile(y, x)
        dy = dx = 0
        if plan.overlap_px:
            if plan.axis == "x":
                dx = 256 - plan.overlap_px
            else:
                dy = 256 - plan.overlap_px
            latents = torch.stack((a, tile(y + dy, x + dx)))
        elif plan.jitter_scale != 1.0:
            latents = (a.float() * plan.jitter_scale).half()
        else:
            latents = a.contiguous()
        gt = decode_video_window_u8(
            view.video_path, view.frame_offset + plan.f0, 22, view.target_height, view.target_width, self.video_backend
        )
        gt_u8 = torch.from_numpy(gt[:, y : y + 256 + dy, x : x + 256 + dx].copy())
        return dict(plan=plan, latents=latents, gt_u8=gt_u8, is_replay=view.is_replay, view_id=view.view_id)


def collate_video_vae_batch(samples):
    plans = [s["plan"] for s in samples]
    first = plans[0]
    if any(p.bucket_id != first.bucket_id or p.sampler_checkpoint != first.sampler_checkpoint for p in plans):
        raise ValueError("Expected a single bucket and sampler step")
    return dict(
        bucket_id=first.bucket_id,
        is_stitch=bool(first.overlap_px),
        axis=first.axis,
        overlap_px=first.overlap_px,
        latents=torch.stack([s["latents"] for s in samples]),
        gt_u8=torch.stack([s["gt_u8"] for s in samples]),
        start_frames=torch.tensor([p.f0 for p in plans], dtype=torch.long),
        is_replay=torch.tensor([s["is_replay"] for s in samples], dtype=torch.bool),
        view_ids=[s["view_id"] for s in samples],
        sampler_checkpoint=first.sampler_checkpoint,
    )
