import gc
import hashlib
import json
import weakref
from dataclasses import replace
from itertools import islice
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader

from musubi_tuner import minimax_h3_train_vae_decoder as training
from musubi_tuner.minimax_h3 import video_vae as vae
from musubi_tuner.minimax_h3 import video_vae_cache as cache
from musubi_tuner.minimax_h3 import video_vae_eval as evaluation
from musubi_tuner.minimax_h3.video_vae_losses import VideoVAELossConfig, backward_video_vae_losses, compute_video_vae_losses
from musubi_tuner.minimax_h3.video_vae_soup import soup_video_vae_checkpoints
from musubi_tuner.minimax_h3_soup_vae import main as soup_main
from musubi_tuner.minimax_h3.video_vae_dataset import (
    BucketedVideoVAEBatchSampler,
    VideoVAEDecoderDataset,
    collate_video_vae_batch,
    decode_video_window_u8,
    tile_starts,
)
from musubi_tuner.minimax_h3_cache_vae_latents import main


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        yield
    torch.set_num_threads(previous)


def _small_decoder(dtype=torch.float32):
    model = vae.MiniMaxH3VideoViTDecoder3d(patch_size=2, num_layers=2, num_attention_heads=2, attention_head_dim=8)
    with torch.no_grad():
        for block in model.transformer_blocks:
            block.scale1.fill_(0.25)
            block.scale2.fill_(0.12)
    return model.to(dtype)


def _run(model, x):
    model.zero_grad(set_to_none=True)
    y = model(x)
    y.float().square().mean().backward()
    return y.detach(), {k: p.grad.clone() for k, p in model.named_parameters()}


def test_rotary_cache_and_backprop():
    model = _small_decoder()
    x = torch.randn(2, 24, 3, 2, 4)
    keys = set(model.state_dict())
    with patch.object(model.rope, "forward", wraps=model.rope.forward) as calls:
        with torch.inference_mode():
            model(x[:1])
        actual, grads = _run(model, x)
        assert calls.call_count == 1
        assert calls.call_args.args[0].shape == (1, 29, 3)
        assert calls.call_args.args[0].dtype == torch.float32
        assert next(iter(model._rope_cache.values()))[0].shape == (1, 29, 1, 6)

    def uncached(t, h, w, device, dtype):
        grids = [2 * (torch.arange(0.5, n) / n) - 1 for n in (t, h, w)]
        pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), -1).reshape(1, -1, 3).expand(2, -1, -1)
        return model.rope(torch.cat((pos, torch.zeros(2, 5, 3)), 1))

    with patch.object(model, "_rotary_embedding", uncached):
        expected, ref = _run(model, x)
    torch.testing.assert_close(actual, expected)
    for name in ("x_embedder.weight", "transformer_blocks.0.attn.to_qkv.weight", "transformer_blocks.0.scale1"):
        torch.testing.assert_close(grads[name], ref[name])
    model.rope.inv_freq.mul_(0.5)
    assert not torch.equal(actual, model(x))
    for width in range(1, 36):
        model._rotary_embedding(1, 1, width, x.device, x.dtype)
    assert len(model._rope_cache) == 32
    assert keys == set(model.state_dict())
    _small_decoder().load_state_dict(model.state_dict(), strict=True, assign=True)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_checkpoint_prefix(dtype, tol):
    model = _small_decoder(dtype)
    x = torch.randn(2, 24, 2, 2, 2, dtype=dtype)
    model.set_gradient_checkpointing(0)
    expected, ref = _run(model, x)
    for count in (1, True):
        model.set_gradient_checkpointing(count)
        with patch("torch.utils.checkpoint.checkpoint", wraps=torch.utils.checkpoint.checkpoint) as check:
            actual, grads = _run(model, x)
            with torch.no_grad():
                model(x)
            assert check.call_count == (2 if count is True else 1)
            assert all(c.kwargs["use_reentrant"] is False for c in check.call_args_list)
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        torch.testing.assert_close(grads, ref, rtol=tol, atol=tol)
    model.set_gradient_checkpointing(False)
    assert not model.gradient_checkpointing
    for invalid in (-1, 3, 0.5):
        with pytest.raises(ValueError):
            model.set_gradient_checkpointing(invalid)


@pytest.mark.parametrize("policy", ["fp32_accum_cast", "cast_scale"])
def test_residual_dtype(policy):
    model = _small_decoder()
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.bfloat16()
    model.set_residual_dtype_policy(policy)
    outputs = []
    for block in model.transformer_blocks:
        with torch.no_grad():
            block.scale1.fill_(2.8e-5)
        block.register_forward_hook(lambda m, args, out: outputs.append(out.dtype))
    _run(model, torch.randn(2, 24, 2, 2, 2, dtype=torch.bfloat16))
    assert outputs == [torch.bfloat16] * 2
    for block in model.transformer_blocks:
        for param in (block.scale1, block.norm1.weight):
            assert param.grad.dtype == torch.float32 and param.grad.count_nonzero()
        if policy == "fp32_accum_cast":
            x = torch.zeros(16, dtype=torch.bfloat16)
            update = torch.linspace(0.01, 1, 16).bfloat16()
            result = block._residual(x, update, block.scale1)
            assert torch.equal(result, (update.float() * 2.8e-5).bfloat16()) and result.count_nonzero()
    with pytest.raises(ValueError):
        model.set_residual_dtype_policy("unknown")


class _TileDecoder(nn.Module):
    def forward(self, x):
        rgb = x[:, :3] + x[:, :3, :, :1, :1] * 0.3
        return nn.functional.interpolate(rgb, scale_factor=(4, 16, 16), mode="nearest")


@pytest.mark.parametrize("axis,starts", [("x", [0, 144, 288, 448, 608]), ("y", [0, 112, 224])])
def test_raw_tile_and_stitched_seams(monkeypatch, axis, starts):
    monkeypatch.setattr(vae, "MiniMaxH3VideoViTDecoder3d", _TileDecoder)
    model = vae.MiniMaxH3VideoDecoderModel((0.2,) * 24, (1.2,) * 24).requires_grad_(False)
    dim = -1 if axis == "x" else -2
    length = starts[-1] + 256
    assert tile_starts(length) == starts
    shape = [1, 24, 7, 16, 16]
    shape[dim] = length // 16
    z = torch.randn(shape)
    full = model.decode(z)

    def tile(start):
        return z.narrow(dim, start // 16, 16).clone().requires_grad_()

    raw = vae.decode_latent_window_raw(model, tile(0))
    assert raw.shape == (1, 3, 22, 256, 256)
    torch.testing.assert_close(raw.narrow(dim, 0, 96).clamp(0, 1), full.narrow(dim, 0, 96))
    assert vae.decode_latent_window_raw(model, tile(0) * 100).abs().max() > 1
    with pytest.raises(ValueError):
        vae.decode_latent_window_raw(model, z[:, :, :6])
    for left, right in zip(starts, starts[1:]):
        a, b = tile(left), tile(right)
        ov = left + 256 - right
        with patch.object(model.decoder, "forward", wraps=model.decoder.forward) as calls:
            out = vae.decode_stitched_pair_raw(model, a, b, ov, axis)
            assert calls.call_count == 1 and calls.call_args.args[0].size(0) == 2
        seam = out.narrow(dim, 256 - ov, ov)
        with torch.no_grad():
            wshape = [1] * 5
            wshape[dim] = ov
            w = (torch.arange(ov) / ov).view(wshape)
            expected = (
                vae.decode_latent_window_raw(model, a).narrow(dim, 256 - ov, ov) * (1 - w)
                + vae.decode_latent_window_raw(model, b).narrow(dim, 0, ov) * w
            )
            torch.testing.assert_close(seam, expected)
            # The central vertical strip has contributions from three rows.
            trim = 32 if axis == "y" else 0
            torch.testing.assert_close(
                seam.narrow(dim, trim, ov - 2 * trim).clamp(0, 1), full.narrow(dim, right + trim, ov - 2 * trim)
            )
        seam.mean().backward()
        assert a.grad.narrow(dim, 16 - ov // 16, ov // 16).count_nonzero()
        assert b.grad.narrow(dim, 0, ov // 16).count_nonzero()


def test_config_directory_and_manifest(tmp_path, capsys):
    directory = tmp_path / "clips"
    directory.mkdir()
    (directory / "b.mp4").touch()
    (directory / "a.mp4").touch()
    manifest = tmp_path / "videos.jsonl"
    rows = [
        dict(
            video_path="clips/a.mp4", clip_id="first", is_replay=True, sample_weight=0.25, bucket="archive", width=1280, height=720
        ),
        dict(video_path="clips/b.mp4", views=[dict(offset=3, length=39)], category="custom"),
        dict(video_path="clips/a.mp4", frame_offset=6, num_frames=39),
    ]
    manifest.write_text("\n".join(map(json.dumps, rows)))
    config = tmp_path / "dataset.toml"
    config.write_text("""[general]
cache_directory="cache"
extra_offset_view=true
batch_size=2
num_repeats=3
[[datasets]]
video_directory="clips"
clip_views=[{offset=0,length=56},{offset=5,length=39}]
[[datasets]]
video_jsonl_file="videos.jsonl"
latent_cache_directory="encoded"
frame_offsets=[0]
clip_lengths=[56]
resolution=[640,320]
""")
    specs = cache.parse_dataset_config(config)
    assert specs == cache.parse_dataset_config(config)
    assert [(s.frame_offset, s.num_frames) for s in specs] == [(0, 56), (5, 39)] * 2 + [(0, 56), (3, 39), (6, 39)]
    assert specs[0].video_path.name == "a.mp4" and specs[0].target_width == 864 and specs[0].target_height == 480
    assert specs[4].is_replay and specs[4].sample_weight == 0.25 and specs[4].category == "archive"
    assert specs[4].cache_path.parent == tmp_path / "encoded"
    assert specs[5].target_width == 640 and specs[5].target_height == 320 and specs[5].category == "custom"
    assert BucketedVideoVAEBatchSampler(specs).views_per_epoch == 21
    main(["--dataset_config", str(config), "--dry_run"])
    summary = capsys.readouterr().out
    assert "7 views" in summary and "56f=3" in summary and "39f=4" in summary and "GiB" in summary
    config.write_text(config.read_text().replace("640", "641"))
    with pytest.raises(ValueError, match="multiples"):
        cache.parse_dataset_config(config)
    config.write_text('[[datasets]]\nvideo_directory="clips"')
    with pytest.raises(ValueError, match="cache_directory"):
        cache.parse_dataset_config(config)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "motion.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (432, 240))
    assert writer.isOpened()
    try:
        for i in range(56):
            frame = np.full((240, 432, 3), (12, 32, 2 * i), np.uint8)
            cv2.rectangle(frame, (210 + 3 * i, 148), (242 + 3 * i, 182), (200, 240, 40), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_window_decode(video):
    full = decode_video_window_u8(video, 0, 56, 240, 432, "cv2")
    assert full.dtype == np.uint8 and full[45, 0, 0, 0] > full[45, 0, 0, 2]
    for backend in ("pyav", "cv2", "pyav_seek"):
        actual = decode_video_window_u8(video, 22, 22, 240, 432, backend)
        np.testing.assert_array_equal(actual, full[22:44])
    cap = cv2.VideoCapture(str(video))
    with patch.object(cv2, "VideoCapture", return_value=Mock(wraps=cap)) as capture:
        decode_video_window_u8(video, 5, 22, 240, 432, "cv2")
        assert capture.return_value.read.call_count == 27
    with pytest.raises(ValueError, match="Short video"):
        decode_video_window_u8(video, 36, 22, 240, 432)


class _Encoder(vae.MiniMaxH3VideoEncoderModel):
    def __init__(self):
        nn.Module.__init__(self)
        self.encoder = nn.Conv3d(3, 1, 1)
        self.quant_conv = nn.Identity()
        self.register_buffer("latents_mean", torch.zeros(24))
        self.register_buffer("latents_std", torch.ones(24))

    def _encode_clip(self, pixels):
        assert pixels.dtype == self.encoder.weight.dtype and pixels.shape[2] == 17
        return pixels[:, :, ::4, ::16, ::16].repeat(1, 16, 1, 1, 1)


@pytest.fixture(scope="module")
def views(video):
    config = video.parent / "dataset.toml"
    config.write_text("""[[datasets]]
video_directory="."
cache_directory="cache"
extra_offset_view=true
num_repeats=14
batch_size=2
""")
    a, b = cache.parse_dataset_config(config)
    for view in (a, b):
        assert cache.cache_view(view, _Encoder(), "test")
    return [a, replace(b, is_replay=True)]


def test_cache_geometry_and_validation(views, tmp_path):
    for view, tokens in zip(views, (17, 12)):
        windows = cache.temporal_windows_for_clip(view.num_frames)
        assert windows == ((0, 0), (5, 17), (10, 34))[: 3 if tokens == 17 else 2]
        data = cache.read_view_cache(view, "test")
        assert data["latents"].shape == (24, tokens, 30, 54) and data["latents"].dtype == torch.float16
        rgb = decode_video_window_u8(view.video_path, view.frame_offset, view.num_frames, 480, 864)
        expected = ((torch.from_numpy(rgb[0, ::16, ::16, 0]).float() / 255 - 0.485) / 0.229).half()
        assert torch.equal(data["latents"][0, 0], expected)
        for key, fn in (("contour_coords", cache.find_motion_contour_tile), ("fragment_coords", cache.find_small_fragment_tile)):
            coords = data[key]
            assert coords.dtype == torch.int32 and coords.shape == (len(windows), 2)
            assert coords.tolist() == [list(fn(rgb[f : f + 22])) for _, f in windows]
            assert coords[0].min() > 0
        assert not cache.cache_view(view, None, "test")
        assert not cache.cache_is_valid(view, "other")
        assert not cache.cache_is_valid(replace(view, frame_offset=2), "test")
    other = replace(views[1], cache_path=tmp_path / "latents.safetensors")
    other.cache_path.write_bytes(b"broken")
    assert cache.cache_view(other, _Encoder(), "test")
    assert cache.cache_is_valid(other, "test")
    for key in data:
        invalid = {**data, key: data[key].float()}
        save_file(invalid, str(other.cache_path), metadata=cache._metadata(other, "test", "stat"))
        assert not cache.cache_is_valid(other, "test")
    with pytest.raises(ValueError):
        cache.temporal_windows_for_clip(21)


def test_cli_cache_workers(video, tmp_path, monkeypatch):
    from musubi_tuner.minimax_h3 import component_loader

    config = tmp_path / "dataset.toml"
    config.write_text(f"""[[datasets]]
video_directory="{video.parent.as_posix()}"
cache_directory="encoded"
extra_offset_view=true
""")
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"test")
    monkeypatch.setattr(component_loader, "resolve_video_vae_checkpoint", lambda p: p)
    with patch.object(component_loader, "load_video_vae_encoder", return_value=_Encoder()) as load:
        args = ["--dataset_config", str(config), "--vae", str(path), "--device", "cpu", "--num_workers", "2"]
        main(args)
        main(args)
        assert load.call_count == 1
        main(args + ["--force", "--max_items", "1"])
        assert load.call_count == 2
    assert all(cache.cache_is_valid(v, hashlib.sha256(b"test").hexdigest()) for v in cache.parse_dataset_config(config))

    recorded = {}

    class _FastCapture(_Encoder):
        def configure_fast_encode(self, **kwargs):
            recorded.update(kwargs)

    with patch.object(component_loader, "load_video_vae_encoder", return_value=_FastCapture()):
        main(args + ["--force", "--max_items", "1", "--fast_encode", "--no-compile", "--log_every", "1"])
    assert recorded == {
        "tile_batch_size": 5,
        "channels_last_3d": True,
        "short_tail": True,
        "compile_encoder": False,
        "compile_mode": "default",
    }


def test_bucket_shapes_and_shared_noise(views):
    sampler = BucketedVideoVAEBatchSampler(views, seed=12, stitch_prob=0.75, latent_noise_prob=1)
    dataset = VideoVAEDecoderDataset(views, latent_noise_std=0.1)
    shapes = {"single": (256, 256), "x112": (256, 400), "x96": (256, 416), "y144": (368, 256)}
    seen = set()
    for plans in sampler:
        if plans[0].bucket_id in seen or len(plans) < 2:
            continue
        batch = collate_video_vae_batch([dataset[p] for p in plans])
        seen.add(batch["bucket_id"])
        gt = batch["gt_u8"]
        assert gt.shape == (2, 22, *shapes[batch["bucket_id"]], 3) and gt.dtype == torch.uint8
        assert batch["start_frames"].tolist() == [p.f0 for p in plans]
        assert batch["is_replay"].tolist() == [views[p.view_index].is_replay for p in plans]
        z = batch["latents"]
        assert z.dtype == torch.float16
        if batch["is_stitch"]:
            assert z.shape == (2, 2, 24, 7, 16, 16)
            dim = -1 if batch["axis"] == "x" else -2
            n = batch["overlap_px"] // 16
            assert torch.equal(z[:, 0].narrow(dim, 16 - n, n), z[:, 1].narrow(dim, 0, n))
            assert not torch.equal(z[0], VideoVAEDecoderDataset(views)[plans[0]]["latents"])
        else:
            assert z.shape == (2, 24, 7, 16, 16)
    assert seen == set(shapes)


def test_epoch_sampling(views):
    views = [replace(views[0], sample_weight=0), views[1]]
    for weighted in (False, True):
        sampler = BucketedVideoVAEBatchSampler(views, weighted_sampling=weighted)
        batches = list(sampler)
        assert len(batches) == len(sampler)
        indices = [p.view_index for batch in batches for p in batch]
        assert len(indices) == sampler.views_per_epoch == 28
        assert indices.count(0) == (0 if weighted else 14)
        sampler.set_epoch(1)
        assert list(sampler) != batches


@pytest.mark.parametrize("workers", [0, 2])
def test_prefetched_resume(views, workers):
    dataset = VideoVAEDecoderDataset(views, latent_noise_std=0.05)

    def run(count, state=None):
        sampler = BucketedVideoVAEBatchSampler(
            views, seed=31 if state is None else 0, stitch_prob=0.6, latent_noise_prob=1, jitter_prob=1
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=workers,
            prefetch_factor=2 if workers else None,
            collate_fn=collate_video_vae_batch,
        )
        if state is not None:
            sampler.load_state_dict(json.loads(json.dumps(state)))
        outputs = []
        for batch in islice(loader, count):
            checkpoint = batch["sampler_checkpoint"]
            assert sampler.state_dict()["cursor"] == checkpoint["cursor"] - 1
            sampler.advance_consumed(checkpoint)
            assert sampler.state_dict() == checkpoint
            outputs.append(
                (
                    batch["bucket_id"],
                    batch["view_ids"],
                    batch["start_frames"].tolist(),
                    batch["is_replay"].tolist(),
                    *(hashlib.sha256(batch[k].numpy()).digest() for k in ("latents", "gt_u8")),
                )
            )
        assert len(outputs) == count
        return outputs, checkpoint

    expected, end = run(8)
    prefix, state = run(4)
    suffix, resumed = run(4, state)
    assert prefix + suffix == expected and resumed == end


def test_distinct_motion_crops():
    # A broad low-contrast edge and a small bright fragment move at the same speed.
    frames = np.zeros((22, 480, 864, 3), dtype=np.uint8)
    for i, frame in enumerate(frames):
        frame[64:192, 64 + 4 * i : 240 + 4 * i] = 165
        frame[336:364, 640 + 4 * i : 668 + 4 * i] = 255
    assert cache.find_motion_contour_tile(frames) == (0, 32)
    assert cache.find_small_fragment_tile(frames) == (96, 464)
    frames.fill(0)
    assert cache.find_small_fragment_tile(frames) == cache.find_motion_contour_tile(frames) == (0, 0)


def test_video_fingerprint(tmp_path, views):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"abc")
    view = replace(views[0], video_path=source)
    key = cache.compute_view_cache_key(view, "test")
    by_name = cache.compute_view_cache_key(view, "test", "name")
    source.write_bytes(b"abcd")
    assert cache.compute_view_cache_key(view, "test") != key
    assert cache.compute_view_cache_key(view, "test", "name") == by_name
    moved = replace(view, video_path=source.rename(tmp_path / "new.mp4"))
    assert cache.compute_view_cache_key(moved, "test", "name") != by_name


def test_seek_fallback(video):
    from musubi_tuner.minimax_h3 import video_vae_dataset as dataset

    sequential = dataset._av_frames
    attempts = []

    def unreliable(path, start, count, seek):
        attempts.append(seek)
        if seek:
            raise ValueError("Missing frame timestamp")
        return sequential(path, start, count, False)

    expected = decode_video_window_u8(video, 17, 22, 240, 432)
    with patch.object(dataset, "_av_frames", unreliable):
        actual = decode_video_window_u8(video, 17, 22, 240, 432, use_seek=True)
    assert attempts == [True, False]
    np.testing.assert_array_equal(actual, expected)


class _Distance(nn.Module):
    def __init__(self):
        super().__init__()
        self.sizes = []

    def forward(self, p, g):
        self.sizes.append(len(p))
        return (p - g).square().mean((1, 2, 3), keepdim=True)


def _moving_video():
    target = torch.full((2, 3, 22, 32, 32), 0.8)
    for i in range(22):
        x = 5 + 9 * (i % 2)
        target[:, :, i, :, x : x + 5] = 0.1
    target[1, :, :, :, :12] = 0.45
    return target


@pytest.mark.parametrize("extended", [False, True])
def test_video_loss_batch_means(extended):
    target = _moving_video()
    pred = (target * 0.65 + 0.35 * torch.rand_like(target)).requires_grad_()
    config = VideoVAELossConfig()
    extra = ("flat", "holds", "patch_swd", "seam16")
    assert config.w_ink == 0 and all(getattr(config, "w_" + key) == 0 for key in extra)
    if extended:
        config = replace(config, w_ink=0.08, w_flat=1, w_holds=1, w_patch_swd=1, w_seam16=1, relax_moving_inb=True)
    starts = [0, 6 if extended else 17]
    model = _Distance()
    loss, stats = compute_video_vae_losses(pred, target, model, starts, [False, True], config, seed=3)
    singles = [
        compute_video_vae_losses(pred[i : i + 1], target[i : i + 1], model, [starts[i]], [bool(i)], config, seed=3)
        for i in range(2)
    ]
    torch.testing.assert_close(loss, (singles[0][0] + singles[1][0]) / 2)
    assert {"l1", "lpips", "dog", "tex", "ghost", "ink", "phase", "sat", *extra} <= stats.keys()
    for key, value in stats.items():
        assert value.ndim == 0 and not value.requires_grad and value.device == pred.device
        torch.testing.assert_close(value, (singles[0][1][key] + singles[1][1][key]) / 2)
    for name in extra:
        assert bool(stats[name] > 0) == extended
    for name in ("ghost", "ink"):
        assert singles[0][1][name] > 0 and singles[1][1][name] == 0
    loss.backward()
    assert pred.grad.isfinite().all()


def test_video_phase_stop_gradient_and_small_contour():
    target = _moving_video()[:1, :, :5]
    pred = target.clone()
    pred[:, :, 1:4] *= 0.5
    cfg = VideoVAELossConfig(w_l1=0, w_lpips=0, w_dog=0, w_tex=0, w_ghost=0, w_ink=0, w_sat=0, w_phase=1)
    loss, _ = compute_video_vae_losses(pred.requires_grad_(), target, None, [0], [False], cfg)
    loss.backward()
    assert loss > 0 and pred.grad[:, :, 1:4].abs().sum() > 0 and pred.grad[:, :, 4].count_nonzero() == 0
    small = torch.zeros(1, 3, 3, 16, 16)
    small[:, :, 0, 5:11, 6:9] = 1
    loss, metrics = compute_video_vae_losses(small.roll(1, 2), small, None, [0], [False])
    assert loss.isfinite() and metrics["ghost"] == 0


@pytest.mark.parametrize("chunk", [3, 4, 0, 44])
def test_chunked_perceptual_backward(chunk):
    target = _moving_video()
    x = torch.rand_like(target) * 2 - 0.5
    scale = nn.Parameter(torch.tensor(1.0))
    cfg = VideoVAELossConfig(lpips_chunk_frames=chunk, relax_moving_inb=True)
    args = (target, _Distance(), torch.tensor([0, 9]), torch.tensor([False, True]), cfg)
    eager = scale * x
    eager.retain_grad()
    expected, _ = compute_video_vae_losses(eager, *args)
    (expected * 0.375).backward()
    expected_grad = scale.grad
    scale.grad = None
    raw = scale * x
    raw.retain_grad()
    calls = []
    scale.register_hook(lambda grad: calls.append(grad))
    args[1].sizes.clear()
    actual, stats = backward_video_vae_losses(raw, *args, loss_scale=0.375)
    assert len(calls) == 1 and sum(args[1].sizes) == 44 and max(args[1].sizes) <= (chunk or 44)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(stats["total"], expected)
    torch.testing.assert_close(raw.grad, eager.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(scale.grad, expected_grad, rtol=1e-4, atol=1e-5)


def test_chunked_decoder_parameter_gradients():
    decoder = _small_decoder()
    z = torch.randn(2, 24, 2, 8, 8)
    target = torch.rand(2, 3, 8, 16, 16)
    args = (target, _Distance(), [0, 7], [False, True], VideoVAELossConfig(lpips_chunk_frames=3))
    expected, _ = compute_video_vae_losses(decoder(z), *args)
    expected.backward()
    grads = {k: p.grad.clone() for k, p in decoder.named_parameters()}
    decoder.zero_grad(set_to_none=True)
    actual, _ = backward_video_vae_losses(decoder(z), *args)
    torch.testing.assert_close(actual, expected)
    for key, param in decoder.named_parameters():
        torch.testing.assert_close(param.grad, grads[key], rtol=1e-4, atol=1e-5)


def test_clip_diagnostics():
    target = _moving_video()[:1]
    gt = target[0].permute(1, 2, 3, 0).mul(255).byte().numpy()
    metrics = evaluation.analyze_video_clip_metrics(gt, gt)
    assert metrics["ghost_total"] == metrics["dark_ink_washout"] == 0
    assert metrics["moving_line_psnr"] == 100 and metrics["moving_line_contrast"] == 1
    assert evaluation.analyze_video_clip_metrics(gt, np.roll(gt, 1, axis=0))["ghost_total"] == 2
    freq = evaluation.compute_temporal_frequency_metrics(gt)
    assert freq["abs_F_phase_sharp_bias"] == abs(freq["F_phase_sharp_bias"])
    assert np.isfinite(list(freq.values())).all()
    halo, coverage = evaluation.compute_halo_ring_metric(target, target)
    assert coverage > 0 and halo == 0
    assert evaluation.compute_halo_ring_metric(target + 0.2, target)[0] > 0
    m = dict(B4_012=1, ghost_total=0.5, abs_F_phase_sharp_bias=0.2, H_hump=0.1, anchor=0.1, ph3=0.2)
    assert evaluation.compute_selection_score(m) == pytest.approx(1.28)
    m["DISTS_B4"] = 0.5
    assert evaluation.compute_selection_score(m, dict(anchor=0.09, ph3=0.19)) == pytest.approx(1.728)


@pytest.fixture
def stock_decoder(tmp_path, monkeypatch):
    cls = vae.MiniMaxH3VideoViTDecoder3d
    monkeypatch.setattr(vae, "MiniMaxH3VideoViTDecoder3d", lambda: cls(num_layers=2, num_attention_heads=2, attention_head_dim=8))
    mean, std = (0.0,) * 24, (1.0,) * 24
    model = vae.MiniMaxH3VideoDecoderModel(mean, std)
    with torch.no_grad():
        for block in model.decoder.transformer_blocks:
            block.scale1.fill_(0.1)
            block.scale2.fill_(0.1)
    state = {k: v.half() for k, v in model.state_dict().items()}
    state["decoder.register_tokens"] = state["decoder.register_tokens"].float()
    state.update({f"encoder.layer.{i}": torch.zeros(2) for i in range(117)})
    state.update(
        {
            "quant_conv.weight": torch.ones(1),
            "decoder.mask_token": torch.zeros(1),
            "latents_mean": torch.tensor(mean),
            "latents_std": torch.tensor(std),
        }
    )
    metadata = {"minimax_h3_video_vae": json.dumps(dict(vae_clip_length=17, vae_token_drop=3, latents_mean=mean, latents_std=std))}
    path = tmp_path / "stock.safetensors"
    save_file(state, path, metadata=metadata)
    return model, path, state, metadata


def test_decoder_buffer_placement(stock_decoder):
    _, path, state, _ = stock_decoder

    # Simulate a non-CPU checkpoint target without requiring CUDA or meta I/O.
    def open_cpu(path, framework, device="cpu"):
        return safe_open(path, framework=framework, device="cpu")

    with patch("musubi_tuner.minimax_h3.component_loader.safe_open", open_cpu):
        model = evaluation.load_video_vae_decoder(path, "meta")
    assert all(buf.is_meta for buf in model.buffers())
    assert model.decoder.rope.inv_freq.dtype == torch.float32
    assert {k: v.dtype for k, v in model.named_parameters()} == {k: state[k].dtype for k, _ in model.named_parameters()}

    rope = vae.MiniMaxH3VideoRotaryPosEmbed(6).half()
    cos, sin = rope(torch.empty(1, 5, 3, device="meta"))
    assert cos.is_meta and sin.is_meta and cos.dtype == sin.dtype == torch.float32


@pytest.mark.parametrize("mode", ["stock", "fp32", "full", "early_lora"])
def test_decoder_autocast(stock_decoder, mode):
    model, path, _, _ = stock_decoder
    if mode == "stock":
        model = evaluation.load_video_vae_decoder(path, "cpu")
    elif mode != "fp32":
        training.setup_trainable(model, _training_args("--unfreeze_mode", mode, "--early_blocks", "1"))
        assert model.post_quant_conv.weight.dtype == torch.float32
        assert model.decoder.x_embedder.weight.dtype == torch.float32

    z = torch.randn(1, 24, 5, 2, 2)
    # Exercise CUDA policy on CPU, then run real CPU parity decoding.
    with (
        patch.object(model, "_decode_temporal", return_value=z[:, :3]),
        patch.object(torch.Tensor, "device", torch.device("cuda")),
        patch("torch.autocast") as amp,
    ):
        model.decode(z)
    with (
        patch.object(model, "_decode_temporal", return_value=z[:, :3]),
        patch.object(torch.Tensor, "device", torch.device("cuda")),
        patch("torch.is_autocast_enabled", return_value=True),
        patch("torch.autocast") as nested,
    ):
        model.decode(z)
        nested.assert_not_called()
    expected = torch.bfloat16 if mode in ("full", "early_lora") else torch.float16
    amp.assert_called_once_with(device_type="cuda", dtype=expected, enabled=True)
    assert torch.isfinite(evaluation._decode_for_parity(model, z)).all()


def test_decoder_evaluation(stock_decoder, tmp_path, video):
    model = stock_decoder[0]
    z = torch.randn(24, 5, 2, 2)
    gt = decode_video_window_u8(video, 2, 17, 32, 32)
    path = tmp_path / "latent.safetensors"
    save_file({"latents": z}, path)
    items = [
        dict(clip_id="memory", latents=z[None], gt_u8=gt),
        dict(clip_id="disk", cache_path=path, video_path=video, frame_offset=2, num_frames=17),
    ]
    lp, ds = _Distance(), _Distance()
    result = evaluation.evaluate_video_vae_decoder(model, items, lpips_model=lp, dists_model=ds, eval_chunk_frames=3)
    assert model.training and max(lp.sizes + ds.sizes) == 3
    assert result["per_clip"]["memory"] == result["per_clip"]["disk"]
    metrics = result["mean"]
    assert metrics["B4_012"] == pytest.approx(4 * metrics["DISTS_B4"], abs=3e-5)
    assert metrics["H_hump"] == pytest.approx(metrics["B4_012"] - metrics["ph3"], abs=2e-5)
    assert metrics["sel_score"] == evaluation.compute_selection_score(metrics)
    basic = evaluation.evaluate_video_vae_decoder(model, items[:1])["mean"]
    assert "DISTS_B4" not in basic and basic["sel_score"] is None


class _MergedLinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.delta = nn.Parameter(torch.full_like(base.weight, 0.015625))

    def merged_weight_fp32(self):
        return self.base.weight.float() + self.delta.float()

    def forward(self, x):
        return nn.functional.linear(x, self.merged_weight_fp32(), self.base.bias)


@pytest.mark.parametrize(
    "dtype, overrides, expected",
    [
        (torch.float32, {}, (0.01, 0.01)),
        (torch.bfloat16, {}, (0.02, 0.02)),
        (torch.bfloat16, {"parity_rtol": 0.0}, (0.0, 0.02)),
        (torch.float32, {"parity_atol": 0.005}, (0.01, 0.005)),
    ],
)
def test_export_parity_tolerances(stock_decoder, tmp_path, dtype, overrides, expected):
    model, path, *_ = stock_decoder
    model.to(dtype)
    with patch.object(evaluation, "_decode_for_parity"), patch.object(torch.testing, "assert_close") as check:
        evaluation.export_video_vae_decoder_safetensors(
            path, model, tmp_path / "export.safetensors", parity_latents=torch.zeros(1), **overrides
        )
    check.assert_called_once()
    assert check.call_args.kwargs == {"rtol": expected[0], "atol": expected[1]}


@pytest.mark.parametrize("wrapped", [False, True])
def test_export_stock_decoder(stock_decoder, tmp_path, wrapped):
    model, path, stock, metadata = stock_decoder
    model.bfloat16()
    embed = model.decoder.x_embedder
    with torch.no_grad():
        model.decoder.register_tokens.fill_(0.125)
        embed.weight.add_(0.03125)
        embed.bias.add_(0.25)
    expected = embed.weight.float()
    if wrapped:
        model.decoder.x_embedder = _MergedLinear(embed)
        expected = model.decoder.x_embedder.merged_weight_fp32()
    out = tmp_path / "export.safetensors"
    base = tmp_path / "base.safetensors"
    save_file({**stock, "latents_std": torch.zeros(24)}, base)
    evaluation.export_video_vae_decoder_safetensors(path, model, out, base_path=base, parity_latents=torch.randn(1, 24, 5, 2, 2))
    state = load_file(out)
    with safe_open(out, framework="pt") as src:
        assert src.metadata() == metadata
    assert state.keys() == stock.keys()
    assert all(v.dtype == stock[k].dtype != torch.bfloat16 for k, v in state.items())
    assert state["decoder.x_embedder.weight"].equal(expected.half())
    assert state["decoder.x_embedder.bias"].equal(embed.bias.half())
    assert (state["decoder.register_tokens"] == 0.125).all()
    assert evaluation.verify_protected_stock_tensors(state, stock) == 121
    with pytest.raises(ValueError):
        evaluation.verify_protected_stock_tensors(state, stock, expected_count=120)
    key = "decoder.mask_token"
    changed = state[key].clone()
    changed.view(torch.uint8)[0] ^= 1
    for invalid in (changed, state[key].half(), state[key].reshape(1, 1)):
        with pytest.raises(ValueError, match="mask_token"):
            evaluation.verify_protected_stock_tensors({**state, key: invalid}, stock)


def test_checkpoint_interpolation(stock_decoder, tmp_path):
    _, path, stock, metadata = stock_decoder
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    for filename, value in ((a, 2), (b, 6)):
        save_file({k: v if evaluation.is_protected_stock_key(k) else torch.full_like(v, value) for k, v in stock.items()}, filename)
    grid = tmp_path / "grid"
    soup_main(
        ["--model_a", str(a), "--model_b", str(b), "--stock", str(path), "--output_dir", str(grid), "--alphas", "0.25", "0.75"]
    )
    assert len(list(grid.glob("*.safetensors"))) == 2
    layered = tmp_path / "layered.safetensors"
    soup_video_vae_checkpoints(
        a, b, path, layered, split_block=1, early_alpha=0.0, late_alpha=0.5, head_alpha=1.0, verify_reload=True
    )
    for filename in (grid / "video_vae_0.25.safetensors", layered):
        output = load_file(filename)
        with safe_open(filename, framework="pt") as src:
            assert src.metadata() == metadata
        assert evaluation.verify_protected_stock_tensors(output, stock) == 121
        for key, tensor in output.items():
            if evaluation.is_protected_stock_key(key):
                continue
            expected = 3
            if filename == layered:
                expected = 2 if ".transformer_blocks.0." in key else 4 if ".transformer_blocks.1." in key else 6
            assert tensor.dtype == stock[key].dtype and (tensor == expected).all()


@pytest.mark.parametrize("issue", ["missing", "extra", "shape", "dtype", "protected_a", "protected_b"])
def test_invalid_checkpoint_interpolation(stock_decoder, tmp_path, issue):
    _, path, stock, _ = stock_decoder
    bad, out = tmp_path / "invalid.safetensors", tmp_path / "out.safetensors"
    key = "decoder.proj_out.weight"
    if issue == "missing":
        del stock[key]
    elif issue == "extra":
        stock["decoder.extra"] = torch.ones(1)
    elif issue == "shape":
        stock[key] = stock[key][:1]
    elif issue == "dtype":
        stock[key] = stock[key].float()
    else:
        stock["encoder.layer.0"][0] = 1
    save_file(stock, bad)
    with pytest.raises(ValueError):
        soup_video_vae_checkpoints(*((bad, path) if issue == "protected_a" else (path, bad)), path, out)
    assert not out.exists()


def _training_args(*extra):
    return training.parse_args(
        [
            "--vae",
            "stock.safetensors",
            "--dataset_config",
            "dataset.toml",
            "--output_dir",
            ".",
            "--device",
            "cpu",
            "--w_lpips",
            "0",
            "--warmup_steps",
            "0",
            *extra,
        ]
    )


def _mini_batch(sampler):
    return dict(
        bucket_id="single",
        latents=torch.randn(1, 24, 7, 2, 2),
        gt_u8=torch.randint(256, (1, 22, 32, 32, 3), dtype=torch.uint8),
        is_stitch=False,
        start_frames=[0],
        is_replay=[False],
        sampler_checkpoint={**sampler.state_dict(), "cursor": sampler.cursor + 1},
    )


def _snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("lr", [5e-6, 1e-5])
def test_decoder_small_updates(stock_decoder, views, lr):
    model = stock_decoder[0]
    sampler = BucketedVideoVAEBatchSampler(views, 1)
    trainer = training.DecoderTrainer(model, _training_args("--lr", str(lr)), sampler, 25)
    before = _snapshot(model)
    assert not model.decoder.register_tokens.requires_grad
    assert not any(p.requires_grad for p in model.decoder.x_embedder.parameters())
    assert model.post_quant_conv.weight.dtype == model.latents_mean.dtype == model.latents_std.dtype == torch.float32
    residuals = []
    for block in model.decoder.transformer_blocks:
        block.register_forward_hook(lambda m, x, y: residuals.append(y.dtype))
    losses = []
    for _ in range(25):
        loss, _ = trainer.train_step(iter([_mini_batch(sampler)]), 1)
        losses.append(loss)
    assert torch.isfinite(torch.stack(losses)).all()
    assert len(residuals) >= 50 and set(residuals) == {torch.bfloat16}
    stats = training.measure_parameter_update_stats(before, model)
    for key in ("bf16_matrices", "fp32_scales", "fp32_norms"):
        assert stats[key]["changed_fraction"] > 0
        assert np.isfinite(stats[key]["update_rms"]) and stats[key]["update_rms"] > 0
    for name, p in trainer.params.items():
        if ".norm" in name or ".scale" in name:
            assert p.dtype == torch.float32 and not p.equal(before[name])


@pytest.mark.parametrize("extra", [["--max_grad_norm", "1"], ["--max_grad_norm", "0", "--grad_accum", "2"]])
def test_fused_decoder_constraints(extra):
    with pytest.raises(ValueError, match="max_grad_norm=0 and grad_accum=1"):
        _training_args("--optimizer_mode", "bf16_adafactor_sr_fused", *extra)


def test_decoder_ema_cli_interval():
    assert _training_args().ema_every == 4
    assert _training_args("--ema_every", "1").ema_every == 1


def test_fused_decoder_optimizer_collection():
    args = _training_args("--optimizer_mode", "bf16_adafactor_sr_fused", "--max_grad_norm", "0")
    model = nn.Linear(4, 4, bias=False).bfloat16()
    opt = training.build_optimizer([{"params": list(model.parameters())}], args)
    model.weight.float().sum().backward()
    refs = weakref.ref(model), weakref.ref(opt), weakref.ref(model.weight)
    del opt
    gc.collect()
    assert refs[1]() is None
    model.weight.float().sum().backward()
    assert model.weight.grad.equal(torch.ones_like(model.weight))
    del model
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_fused_decoder_chunked_backward(stock_decoder, views):
    model = stock_decoder[0]
    sampler = BucketedVideoVAEBatchSampler(views, 1)
    metric = _Distance()
    args = _training_args(
        "--optimizer_mode",
        "bf16_adafactor_sr_fused",
        "--max_grad_norm",
        "0",
        "--w_lpips",
        "0.75",
        "--lpips_chunk_frames",
        "4",
        "--warmup_steps",
        "3",
    )
    trainer = training.DecoderTrainer(model, args, sampler, 6, metric)
    before = _snapshot(model)
    with patch.object(trainer.optimizer, "step", side_effect=AssertionError):
        for i in range(3):
            assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(args.lr * (i + 1) / 3)
            trainer.train_step(iter([_mini_batch(sampler)]), 1)
            assert all(p.grad is None for p in trainer.params.values())
            assert all(trainer.optimizer.state[p]["step"] == i + 1 for p in trainer.params.values())
    assert metric.sizes == [4, 4, 4, 4, 4, 2] * 3
    assert training.measure_parameter_update_stats(before, model)["bf16_matrices"]["changed_fraction"] > 0
    bad = _mini_batch(sampler)
    bad["latents"].fill_(float("nan"))
    before = _snapshot(model)
    with pytest.raises(FloatingPointError):
        trainer.train_step(iter([bad]), 1)
    assert all(p.equal(before[n]) for n, p in trainer.params.items())


def test_decoder_adam_moments(stock_decoder, views):
    model = stock_decoder[0]
    sampler = BucketedVideoVAEBatchSampler(views, 1)
    args = _training_args("--optimizer_mode", "fp32_adamw8bit", "--allow_cpu_adamw_fallback", "--train_embedder")
    trainer = training.DecoderTrainer(model, args, sampler, 4)
    opt = trainer.optimizer
    assert all(p.dtype == torch.float32 for p in trainer.params.values())
    assert all(p.requires_grad for p in model.decoder.x_embedder.parameters()) and model.decoder.register_tokens.requires_grad
    assert isinstance(opt.sensitive, torch.optim.AdamW)
    assert all(g["weight_decay"] == 0 and g["betas"] == (0.9, 0.99) for g in opt.sensitive.param_groups)
    for _ in range(2):
        trainer.train_step(iter([_mini_batch(sampler)]), 1)
    saved = opt.state_dict()
    opt.load_state_dict(saved)
    for n, p in trainer.params.items():
        sensitive = ".scale" in n or ".norm" in n or n == "decoder.register_tokens"
        assert (p in opt.sensitive.state) == sensitive and (p in opt.matrices.state) != sensitive
        state = (opt.sensitive if sensitive else opt.matrices).state[p]
        assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32
        assert state["step"] == 2


def test_decoder_lora_export(stock_decoder, tmp_path, views):
    model, path, stock, _ = stock_decoder
    sampler = BucketedVideoVAEBatchSampler(views, 1)
    args = _training_args("--unfreeze_mode", "early_lora", "--early_blocks", "1", "--lora_rank", "4", "--lr", "0.001")
    trainer = training.DecoderTrainer(model, args, sampler, 4)
    early, late = model.decoder.transformer_blocks
    assert all(p.requires_grad for p in early.parameters())
    assert not late.norm1.weight.requires_grad and not late.norm2.weight.requires_grad
    assert late.scale1.dtype == late.scale2.dtype == torch.float32 and late.scale1.requires_grad and late.scale2.requires_grad
    layers = {n: m for n, m in model.named_modules() if isinstance(m, training.DecoderLoRALinear)}
    assert len(layers) == 4
    for layer in layers.values():
        assert not layer.base.weight.requires_grad and not layer.bias.requires_grad
        assert layer.lora_a.dtype == layer.lora_b.dtype == torch.float32 and layer.lora_b.count_nonzero() == 0
    for _ in range(3):
        trainer.train_step(iter([_mini_batch(sampler)]), 1)
    for layer in layers.values():
        assert layer.lora_b.count_nonzero() and layer.lora_a.grad.count_nonzero() and layer.lora_b.grad.count_nonzero()
    out = tmp_path / "merged.safetensors"
    z = torch.randn(1, 24, 5, 2, 2)
    result = evaluation.export_video_vae_decoder_safetensors(path, model, out, parity_latents=z)
    assert result["protected_count"] == 121 and result["verified_reload"]
    state = load_file(out)
    assert state.keys() == stock.keys() and all(v.dtype == stock[k].dtype != torch.bfloat16 for k, v in state.items())
    for name, layer in layers.items():
        assert state[name + ".weight"].equal(layer.merged_weight_fp32().half())
        assert state[name + ".bias"].equal(layer.bias.half())
    loaded = evaluation.load_video_vae_decoder(out, "cpu")
    with torch.no_grad():
        torch.testing.assert_close(evaluation._decode(model, z), evaluation._decode(loaded, z), atol=0.01, rtol=0.01)


def _compact_collate(samples):
    batch = collate_video_vae_batch(samples)
    # Keep the real overlap and full length along the stitching axis.
    h = 16 if batch["is_stitch"] and batch["axis"] == "y" else 2
    w = 16 if batch["is_stitch"] and batch["axis"] == "x" else 2
    batch["latents"] = batch["latents"][..., :h, :w].contiguous()
    batch["gt_u8"] = batch["gt_u8"][:, :, : 32 if h == 2 else None, : 32 if w == 2 else None].contiguous()
    return batch


@pytest.mark.parametrize("mode", ["bf16_adafactor_sr", "bf16_adafactor_sr_fused", "fp32_adamw8bit"])
def test_decoder_training_resume(stock_decoder, views, tmp_path, mode):
    args = _training_args(
        "--optimizer_mode",
        mode,
        "--max_grad_norm",
        "0",
        "--allow_cpu_adamw_fallback",
        "--warmup_steps",
        "2",
        "--ema_device",
        "cpu",
        "--ema_decay",
        "0.99",
        "--ema_every",
        "2",
        "--unfreeze_mode",
        "early_lora",
        "--early_blocks",
        "1",
        "--lora_rank",
        "4",
        "--lr",
        "0.0002",
    )
    path = tmp_path / "trainer_state.pt"

    def run(steps, resume=False):
        torch.manual_seed(456 if resume else 123)
        sampler = BucketedVideoVAEBatchSampler(views, 1, seed=82, stitch_prob=0.5, latent_noise_prob=1)
        loader = DataLoader(
            VideoVAEDecoderDataset(views, latent_noise_std=0.03),
            batch_sampler=sampler,
            collate_fn=_compact_collate,
            generator=torch.Generator().manual_seed(7),
        )
        trainer = training.DecoderTrainer(evaluation.load_video_vae_decoder(stock_decoder[1], "cpu"), args, sampler, 6)
        if resume:
            training.load_training_state(path, trainer)
        sequence = []
        iterator = iter(loader)
        for _ in range(steps):
            batch = next(iterator)
            lrs = [g["lr"] for g in trainer.optimizer.param_groups]
            trainer.train_step(iter([batch]), 1)
            sequence.append((batch["view_ids"], batch["bucket_id"], batch["start_frames"].tolist(), lrs, trainer.ema.ema_updates))
        return trainer, sequence

    whole, expected = run(6)
    partial, first = run(3)
    training.save_training_state(path, partial)
    resumed, last = run(3, True)
    assert first + last == expected
    assert len({row[1] for row in expected}) > 1
    assert resumed.sampler.state_dict() == whole.sampler.state_dict()
    assert resumed.ema.ema_updates == whole.ema.ema_updates == 3
    assert resumed.scheduler.state_dict() == whole.scheduler.state_dict()
    for name, p in whole.params.items():
        assert resumed.params[name].equal(p), name
        assert resumed.ema.ema_params[name].equal(whole.ema.ema_params[name]), name


def test_decoder_ema():
    model = nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
    model.weight.data.zero_()
    ema = training.AsyncCPUEMA(model.named_parameters(), 0.99, every=2)
    model.weight.data.fill_(2)
    ema.update(model.named_parameters(), step_ok=False)
    ema.update(model.named_parameters())
    assert ema.ema_updates == 0
    ema.update(model.named_parameters())
    expected = torch.full((2, 3), 2 * (1 - 0.1**2))
    torch.testing.assert_close(ema.ema_params["weight"], expected)
    model.weight.data.fill_(-1)
    for _ in range(2):
        ema.update(model.named_parameters())
    decay = (2 / 11) ** 2
    expected = expected * decay - (1 - decay)
    clone = training.AsyncCPUEMA(model.named_parameters(), 0.5)
    clone.load_state_dict(ema.state_dict())
    assert clone.ema_updates == 2 and clone.steps == 4 and clone.every == 2
    torch.testing.assert_close(clone.ema_params["weight"], expected)
    with pytest.raises(RuntimeError, match="exit"):
        with clone.apply_ema(model):
            assert model.weight.equal(expected.bfloat16())
            raise RuntimeError("exit")
    assert (model.weight == -1).all()


@pytest.mark.parametrize("mode", ["full", "early_lora"])
def test_decoder_cli_profile(stock_decoder, video, tmp_path, mode):
    _, path, stock, _ = stock_decoder
    config = tmp_path / "dataset.toml"
    config.write_text(
        f"""[[datasets]]
video_directory="{video.parent.as_posix()}"
cache_directory="cache"
resolution=[256,256]
clip_lengths=[22]
num_repeats=4
batch_size=1
""",
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for view in cache.parse_dataset_config(config):
        cache.cache_view(view, _Encoder(), digest)
    output = tmp_path / "out"
    training.main(
        [
            "--dataset_config",
            str(config),
            "--vae",
            str(path),
            "--output_dir",
            str(output),
            "--eval_dataset_config",
            str(config),
            "--eval_every",
            "3",
            "--device",
            "cpu",
            "--max_steps",
            "4",
            "--profile_steps",
            "4",
            "--unfreeze_mode",
            mode,
            "--early_blocks",
            "1",
            "--lora_rank",
            "4",
            "--w_lpips",
            "0",
            "--stitch_prob",
            "0",
            "--warmup_steps",
            "1",
        ]
    )
    profile = json.loads((output / "profile_summary.json").read_text())
    assert len(profile["steps"]) == profile["aggregate"]["count"] == profile["by_bucket"]["single"]["count"] == 4
    for key in ("data_ms", "fwd_ms", "loss_bwd_ms", "opt_ms", "ema_ms", "step_ms", "peak_vram_gib", "rss_gib"):
        assert profile["aggregate"][key] >= 0 and all(row[key] >= 0 for row in profile["steps"])
    saved = torch.load(output / "trainer_state.pt", map_location="cpu", weights_only=True)
    assert saved["global_step"] == saved["sampler_state_dict"]["cursor"] == 4
    assert [entry["step"] for entry in saved["curve"]] == [3, 4]
    assert saved["best_step"] in (3, 4)
    assert evaluation.verify_protected_stock_tensors(load_file(output / "best_decoder.safetensors"), stock) == 121
    result = load_file(output / "last_decoder.safetensors")
    assert evaluation.verify_protected_stock_tensors(result, stock) == 121
    assert result.keys() == stock.keys() and all(v.dtype == stock[k].dtype for k, v in result.items())
    assert not result["decoder.proj_out.weight"].equal(stock["decoder.proj_out.weight"])


def test_decoder_compiled_warmup(stock_decoder, views, monkeypatch):
    model = stock_decoder[0]
    args = _training_args(
        "--compile",
        "--batch_size",
        "1",
        "--unfreeze_mode",
        "early_lora",
        "--early_blocks",
        "1",
        "--lora_rank",
        "4",
        "--optimizer_mode",
        "bf16_adafactor_sr_fused",
        "--max_grad_norm",
        "0",
    )
    compiled = []
    compile_module = torch.compile

    def backend(graph, inputs):
        compiled.append(graph)
        return graph.forward

    def compile_decoder(module, mode):
        assert module is model.decoder and mode == args.compile_mode
        return compile_module(module, backend=backend)

    monkeypatch.setattr(torch, "compile", compile_decoder)
    trainer = training.DecoderTrainer(model, args, BucketedVideoVAEBatchSampler(views, 1), 2)
    assert not trainer.optimizer.state and all(p.grad is None for p in trainer.params.values())
    assert compiled
    count = len(compiled)
    for size in (1, 2):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            raw = vae.decode_latent_window_raw(trainer.forward_model, torch.zeros(size, 24, 7, 16, 16))
        raw.mean().backward()
    assert len(compiled) == count
    assert all(trainer.optimizer.state[p]["step"] == 2 for p in trainer.params.values())


def test_decoder_accumulation_and_groups(stock_decoder, views):
    model = stock_decoder[0]
    args = _training_args(
        "--grad_accum",
        "2",
        "--early_blocks",
        "1",
        "--early_lr_mult",
        "0.1",
        "--late_lr_mult",
        "0.2",
        "--head_lr_mult",
        "0.3",
        "--scales_lr_mult",
        "0.4",
        "--freeze_post_quant",
        "--train_embedder",
    )
    sampler = BucketedVideoVAEBatchSampler(views, 1)
    trainer = training.DecoderTrainer(model, args, sampler, 3)
    groups = {g["name"]: g for g in trainer.optimizer.param_groups}
    assert not model.post_quant_conv.weight.requires_grad
    for name, mult in dict(early=0.1, late=0.2, proj_head=0.3, scales=0.4, norms=0.4, embedder=1).items():
        group = groups[name]
        assert group["lr"] == pytest.approx(args.lr * mult)
        assert group["weight_decay"] == (args.weight_decay if name in ("early", "late") else 0)
        assert all(trainer.params[n] is p for n, p in zip(group["param_names"], group["params"]))
    trainer.train_step((_mini_batch(sampler) for _ in range(2)), 2)
    assert sampler.cursor == 2 and trainer.global_step == 1
    assert all(trainer.optimizer.state[p]["step"] == 1 for p in trainer.params.values())


def test_portable_cache_identity(video, tmp_path):
    from musubi_tuner.minimax_h3 import component_loader

    source = tmp_path / "source"
    source.mkdir()
    (source / video.name).write_bytes(video.read_bytes())
    config = tmp_path / "dataset.toml"
    template = '[[datasets]]\nvideo_directory="{}"\ncache_directory="encoded"\nresolution=256\nclip_lengths=[22]\n'
    config.write_text(template.format("source"))
    stock = tmp_path / "stock.safetensors"
    stock.write_bytes(b"stock")
    digest = hashlib.sha256(b"stock").hexdigest()
    args = [
        "--dataset_config",
        str(config),
        "--vae",
        str(stock),
        "--device",
        "cpu",
        "--fingerprint_mode",
        "name",
        "--encoder_dtype",
        "fp32",
        "--video_backend",
        "cv2",
    ]
    with (
        patch.object(component_loader, "resolve_video_vae_checkpoint", return_value=stock),
        patch.object(component_loader, "load_video_vae_encoder", return_value=_Encoder()) as load,
    ):
        main(args)
        source.rename(tmp_path / "moved")
        config.write_text(template.format("moved"))
        main(args)
        assert load.call_count == 1
    views = cache.parse_dataset_config(config, "name")
    (view,) = views
    assert cache.cache_is_valid(view, digest, "name", "fp32", "cv2")
    assert not cache.cache_is_valid(view, digest, "name", "fp16", "cv2")
    assert not cache.cache_is_valid(view, digest, "name", "fp32", "pyav")
    dataset = VideoVAEDecoderDataset(views, fingerprint_mode="name", vae_sha256=digest, video_backend="pyav_seek")
    plan = next(iter(BucketedVideoVAEBatchSampler(views, 1, stitch_prob=0)))[0]
    assert dataset[plan]["latents"].isfinite().all()
    data = {k: v.clone() for k, v in cache.read_view_cache(view, digest, "name").items()}
    data["latents"][0, 0, 0, 0] = torch.nan
    save_file(data, view.cache_path, metadata=cache._metadata(view, digest, "name", "fp32", "cv2"))
    with pytest.raises(ValueError, match="Nonfinite cached latents"):
        cache.read_view_cache(view, digest, "name")
    source.mkdir()
    (source / video.name).touch()
    config.write_text(template.format("source") + template.format("moved"))
    with pytest.raises(ValueError, match="basename"):
        cache.parse_dataset_config(config, "name")


def test_eval_boundaries(stock_decoder):
    mask = np.zeros((1, 8, 8), dtype=bool)
    mask[0, 0, 0] = True
    dilated = evaluation._dilate_edges(mask)
    assert dilated.sum() == 9 and dilated[0, :3, :3].all()
    item = dict(clip_id="short", latents=torch.randn(24, 7, 2, 2), gt_u8=np.zeros((21, 32, 32, 3), np.uint8))
    with pytest.raises(ValueError, match="Temporal length"):
        evaluation.evaluate_video_vae_decoder(stock_decoder[0], [item])


@pytest.mark.parametrize("soup", [True, False])
def test_failed_reload_preserves_output(stock_decoder, tmp_path, soup):
    from musubi_tuner.minimax_h3 import video_vae_soup

    model, path, *_ = stock_decoder
    output = tmp_path / "published.safetensors"
    output.write_bytes(b"previous")
    with patch.object(video_vae_soup if soup else evaluation, "load_video_vae_decoder", side_effect=ValueError("reload")) as load:
        with pytest.raises(ValueError, match="reload"):
            if soup:
                soup_video_vae_checkpoints(path, path, path, output, verify_reload=True)
            else:
                evaluation.export_video_vae_decoder_safetensors(path, model, output)
    temp = load.call_args.args[0]
    assert temp.parent == tmp_path and temp.suffix == ".safetensors" and not temp.exists()
    assert output.read_bytes() == b"previous"


def test_short_ema_export_and_parity(stock_decoder, views, tmp_path):
    _, path, stock, _ = stock_decoder
    args = _training_args("--ema_device", "cpu", "--ema_decay", "0.9", "--max_steps", "1", "--lr", "0.001")
    args.output_dir = tmp_path
    model = evaluation.load_video_vae_decoder(path, "cpu")
    sampler = BucketedVideoVAEBatchSampler(views, 1)
    metric = _Distance()
    trainer = training.DecoderTrainer(model, args, sampler, 1, dists_model=metric)
    trainer.train_step(iter([_mini_batch(sampler)]), 1)
    assert trainer.ema.ema_updates == 0
    key = "decoder.proj_out.weight"
    live = trainer.params[key].detach().half().clone()
    with trainer.ema.apply_ema(model):
        assert trainer.params[key].half().equal(live)
    with patch.object(training, "evaluate_video_vae_decoder", return_value={"mean": {"sel_score": 0.1}}) as evaluate:
        training._evaluate_and_export(trainer, path, views, "test")
        assert evaluate.call_args.kwargs["dists_model"] is metric
    output = tmp_path / "last_decoder.safetensors"
    assert load_file(output)[key].equal(live) and not live.equal(stock[key])
    previous = output.read_bytes()
    with patch.object(evaluation, "_decode_for_parity", side_effect=[torch.zeros(1), torch.ones(1)]) as decode:
        with pytest.raises(AssertionError):
            training._evaluate_and_export(trainer, path, [], "test")
        assert decode.call_args.args[1].equal(torch.randn(1, 24, 7, 4, 4, generator=torch.Generator().manual_seed(0)))
    assert output.read_bytes() == previous
    trainer.ema.close()


def test_frozen_stock_and_lora_lr(stock_decoder, views, tmp_path):
    _, path, stock, _ = stock_decoder
    model = evaluation.load_video_vae_decoder(path, "cpu")
    args = _training_args("--unfreeze_mode", "early_lora", "--early_blocks", "0", "--lora_targets", "to_qkv", "--lora_lr_mult", "3")
    trainer = training.DecoderTrainer(model, args, BucketedVideoVAEBatchSampler(views, 1), 2)
    assert next(g for g in trainer.optimizer.param_groups if g["name"] == "lora")["lr"] == pytest.approx(3 * args.lr)
    block = model.decoder.transformer_blocks[0]
    assert model.decoder.x_embedder.weight.dtype == block.norm1.weight.dtype == block.norm2.weight.dtype == torch.float32
    output = tmp_path / "frozen.safetensors"
    with torch.no_grad():
        for p in (
            model.decoder.x_embedder.weight,
            block.norm1.weight,
            block.norm2.weight,
            block.attn.to_out.weight,
            block.attn.to_qkv.bias,
        ):
            p.zero_()
    evaluation.export_video_vae_decoder_safetensors(path, model, output, preserve_frozen=True)
    state = load_file(output)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            key = name.replace(".base.", ".")
            assert state[key].equal(stock[key]), key
    layer = block.attn.to_qkv
    with torch.no_grad():
        layer.lora_b.fill_(0.1)
    output = tmp_path / "trained.safetensors"
    evaluation.export_video_vae_decoder_safetensors(path, model, output, preserve_frozen=True)
    key = "decoder.transformer_blocks.0.attn.to_qkv.weight"
    assert load_file(output)[key].equal((stock[key].float() + layer.lora_delta_fp32()).half())


def test_resume_validation_is_atomic(stock_decoder, views, tmp_path):
    args = _training_args("--unfreeze_mode", "early_lora", "--early_blocks", "1", "--lora_alpha", "2", "--lora_rank", "4")
    sampler = BucketedVideoVAEBatchSampler(views, 1)
    trainer = training.DecoderTrainer(stock_decoder[0], args, sampler, 4, vae_sha256="expected")
    path = tmp_path / "trainer_state.pt"
    training.save_training_state(path, trainer)
    trainer.train_step(iter([_mini_batch(sampler)]), 1)
    before = _snapshot(trainer.model)
    schedule = trainer.scheduler.state_dict()
    for key in (
        "lora_alpha",
        "lora_scales",
        "vae_sha256",
        "shape",
        "dtype",
        "early_blocks",
        "lora_rank",
        "parameter_groups",
        "ema_state_dict",
    ):
        state = torch.load(path, weights_only=True)
        if key in ("shape", "dtype"):
            params = state["trainable_state_dict"]
            last = next(reversed(params))
            params[last] = params[last][:1] if key == "shape" else params[last].double()
        elif key == "lora_scales":
            scales = state[key]
            scales[next(iter(scales))] *= 2
        else:
            state[key] = "invalid"
        bad = tmp_path / "invalid.pt"
        torch.save(state, bad)
        with patch.object(trainer.optimizer, "load_state_dict") as load, pytest.raises(ValueError):
            training.load_training_state(bad, trainer)
        load.assert_not_called()
        assert trainer.global_step == sampler.cursor == 1 and trainer.scheduler.state_dict() == schedule
        assert all(p.equal(before[name]) for name, p in trainer.params.items())


@pytest.mark.parametrize("clip", ["0", "1"])
@pytest.mark.parametrize("fault", ["gradient", "loss"])
def test_adamw_nonfinite_guard(stock_decoder, views, clip, fault):
    args = _training_args(
        "--optimizer_mode",
        "fp32_adamw8bit",
        "--allow_cpu_adamw_fallback",
        "--max_grad_norm",
        clip,
        "--ema_device",
        "cpu",
        "--ema_decay",
        "0.9",
        "--ema_every",
        "1",
    )
    sampler = BucketedVideoVAEBatchSampler(views, 1)
    trainer = training.DecoderTrainer(stock_decoder[0], args, sampler, 2)
    before = _snapshot(trainer.model)

    def backward(pred, *args, before_backward, **kwargs):
        loss = pred.mean() + (float("nan") if fault == "loss" else 0)
        before_backward(loss.detach())
        loss.backward()
        if fault == "gradient":
            trainer.params["decoder.proj_out.weight"].grad.fill_(float("inf"))
        return loss.detach(), {}

    with patch.object(training, "backward_video_vae_losses", backward), patch.object(trainer.optimizer, "step") as update:
        with pytest.raises(FloatingPointError):
            trainer.train_step(iter([_mini_batch(sampler)]), 1)
        update.assert_not_called()
    assert trainer.global_step == trainer.scheduler.completed == trainer.ema.steps == 0
    assert all(p.grad is None and p.equal(before[name]) for name, p in trainer.params.items())


def test_weighted_accumulation_and_seeds(stock_decoder, views):
    args = _training_args(
        "--optimizer_mode", "fp32_adamw8bit", "--allow_cpu_adamw_fallback", "--grad_accum", "2", "--max_grad_norm", "0"
    )
    sampler = BucketedVideoVAEBatchSampler(views, 1)
    trainer = training.DecoderTrainer(stock_decoder[0], args, sampler, 2)
    seeds = []

    def batches():
        for values in ([1.0, 2.0], [6.0]):
            yield dict(_mini_batch(sampler), latents=torch.tensor(values))

    def backward(pred, *args, loss_scale, seed, **kwargs):
        seeds.append(seed)
        loss = pred.mean()
        (loss * loss_scale).backward()
        return loss.detach(), {}

    values = torch.ones(3, requires_grad=True)

    def forward(batch):
        x = batch["latents"]
        return x * (values[:2] if len(x) == 2 else values[2:]), None

    with patch.object(training, "backward_video_vae_losses", backward), patch.object(trainer, "_forward", forward):
        for _ in range(2):
            values.grad = None
            total, _ = trainer.train_step(batches(), 2)
            assert total == pytest.approx(3.0)
            torch.testing.assert_close(values.grad, torch.tensor([1.0, 2.0, 6.0]) / 3)
    assert seeds == list(range(args.seed, args.seed + 4))


@pytest.mark.parametrize("extra", [("--ema_device", "cpu"), ("--ema_decay", "0.98")])
def test_partial_ema_args(extra):
    with pytest.raises(ValueError, match="ema_decay"):
        _training_args(*extra)


def test_restored_seed_epoch_total(views):
    args = _training_args("--epochs", "4", "--grad_accum", "2")
    sampler = BucketedVideoVAEBatchSampler(views, 4, seed=17)
    expected = 0
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        expected += (len(list(sampler)) + 1) // 2
    sampler.set_epoch(1)
    sampler.cursor = 1
    state = sampler.state_dict()
    resumed = BucketedVideoVAEBatchSampler(views, 4, seed=42)
    resumed.load_state_dict(state)
    assert training._total_steps(args, resumed) == expected
    assert resumed.state_dict() == state
