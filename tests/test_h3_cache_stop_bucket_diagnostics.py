"""CPU regression tests for H3 latent cache geometry checks, mid-GAS dashboard stop, and bucket/packing diagnostics."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import load_file, save_file

from musubi_tuner import minimax_h3_cache_latents as h3_cache_latents
from musubi_tuner.dataset.architectures import ARCHITECTURE_MINIMAX_H3
from musubi_tuner.dataset.bucket import BucketBatchManager, estimate_h3_bucket_tokens
from musubi_tuner.dataset.image_video_dataset import ItemInfo, VideoDataset, _validate_h3_cache_pair
from musubi_tuner.gui_dashboard.project_schema import DatasetEntry, ProjectConfig
from musubi_tuner.gui_dashboard.routers.cache_status import cache_status
from musubi_tuner.minimax_h3.cache import save_latent_cache_minimax_h3
from musubi_tuner.minimax_h3.media import MediaAsset, MediaModality
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser
from musubi_tuner.training.trainer_base import NetworkTrainer
from musubi_tuner.utils import async_save, train_utils


def _latent_cache_predicate(monkeypatch, argv=()):
    captured = {}

    def encode_datasets(datasets, encode, args, existing_cache_valid=None):
        captured["predicate"] = existing_cache_valid

    adapter = SimpleNamespace(requires_video=False, requires_audio=False)
    monkeypatch.setattr(h3_cache_latents.config_utils, "load_user_config", lambda path: {})
    monkeypatch.setattr(h3_cache_latents, "create_h3_dataset_group", lambda config, args: (SimpleNamespace(datasets=[]), adapter))
    monkeypatch.setattr(h3_cache_latents, "create_latent_encoder", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(h3_cache_latents, "attach_h3_media", lambda batch, dataset_adapter, **kwargs: None)
    monkeypatch.setattr(h3_cache_latents.cache_latents, "encode_datasets", encode_datasets)
    h3_cache_latents.main(["--dataset_config", "dataset.toml", *argv])
    return captured["predicate"]


def test_skip_existing_invalidates_stale_video_resolution_and_frame_count(monkeypatch, tmp_path):
    valid = _latent_cache_predicate(monkeypatch)
    path = str(tmp_path / "clip_00000-022_1920x1080_mmh3.safetensors")
    # 512x288 bucket -> latent 32x18 (W=32, H=18); 22 pixel frames -> 7 video latent frames, 37 audio frames.
    item = ItemInfo("clip", "caption", (1920, 1080), (512, 288), frame_count=22, latent_cache_path=path)
    item.h3_target_mode = "av"
    save_latent_cache_minimax_h3(
        item,
        {
            "latents_7x18x32_float32": torch.zeros(24, 7, 18, 32),
            "latents_audio_2x32x37_float32": torch.zeros(2, 32, 37),
            "audio_loss_mask": torch.ones(37, dtype=torch.bool),
        },
    )

    # Matching effective bucket and frame count stays a cache hit.
    assert valid(item, path) is True

    # Changing target resolution while keeping the same original_size & filename must miss.
    item_resized = ItemInfo("clip", "caption", (1920, 1080), (768, 432), frame_count=22, latent_cache_path=path)
    item_resized.h3_target_mode = "av"
    assert valid(item_resized, path) is False

    # Changing frame count (39 frames -> 12 latent frames) must miss.
    item_longer = ItemInfo("clip", "caption", (1920, 1080), (512, 288), frame_count=39, latent_cache_path=path)
    item_longer.h3_target_mode = "av"
    assert valid(item_longer, path) is False


def test_skip_existing_invalidates_one_frame_control_resolution_mismatch(monkeypatch, tmp_path):
    valid = _latent_cache_predicate(monkeypatch)
    path = str(tmp_path / "one_frame.safetensors")
    item = ItemInfo("img", "", (1024, 1024), (32, 32), frame_count=1, latent_cache_path=path)
    item.h3_media_assets = (MediaAsset(Path("img.png"), MediaModality.IMAGE, "target"),)
    item.h3_target_mode = "video"
    item.h3_one_frame = True
    item.h3_one_frame_target_index = 1
    item.h3_one_frame_control_indices = (0,)
    item.h3_cache_metadata = {"one_frame_content_fingerprint": "c", "one_frame_latent_fingerprint": "l"}
    save_latent_cache_minimax_h3(
        item,
        {
            "latents_1x2x2_float32": torch.zeros(24, 1, 2, 2),
            "latents_cond_000_1x2x2_float32": torch.zeros(24, 1, 2, 2),
            "latents_audio_2x32x2_float32": torch.zeros(2, 32, 2),
            "audio_loss_mask": torch.zeros(2, dtype=torch.bool),
        },
    )
    assert valid(item, path) is True

    item.bucket_size = (64, 64)
    assert valid(item, path) is False


def test_prepare_for_training_rejects_stale_h3_latent_bucket_resolution(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    latent_path = cache_dir / "clip_00000-022_1920x1080_mmh3.safetensors"
    text_path = cache_dir / "clip_00000-022_mmh3_te.safetensors"
    # Cached at 512x288 (latent H=18, W=32) for 22 frames (F=7).
    save_file({"latents_7x18x32_float32": torch.zeros(24, 7, 18, 32)}, str(latent_path))
    save_file({"varlen_text_float32": torch.zeros(1, 4)}, str(text_path))

    # Matching resolution passes.
    ds_match = VideoDataset(
        resolution=(512, 288),
        caption_extension=".txt",
        batch_size=1,
        num_repeats=1,
        enable_bucket=False,
        bucket_no_upscale=False,
        target_frames=[22],
        video_directory=str(tmp_path),
        cache_directory=str(cache_dir),
        architecture=ARCHITECTURE_MINIMAX_H3,
    )
    ds_match.prepare_for_training()
    assert ds_match.num_train_items == 1

    # Reconfigured to 768x432 without recaching must fail loudly.
    ds_mismatch = VideoDataset(
        resolution=(768, 432),
        caption_extension=".txt",
        batch_size=1,
        num_repeats=1,
        enable_bucket=False,
        bucket_no_upscale=False,
        target_frames=[22],
        video_directory=str(tmp_path),
        cache_directory=str(cache_dir),
        architecture=ARCHITECTURE_MINIMAX_H3,
    )
    with pytest.raises(ValueError, match="does not match configured target bucket 768x432"):
        ds_mismatch.prepare_for_training()

    # Wrong latent frame count vs window frame count also fails loudly.
    with pytest.raises(ValueError, match="does not match expected 12 latent frames"):
        _validate_h3_cache_pair(
            str(latent_path),
            str(text_path),
            expected_bucket_size=(512, 288),
            expected_frame_count=39,
        )


class _GasNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([2.0]))

    def on_epoch_start(self, transformer):
        pass

    def on_step_start(self):
        pass

    def snapshot_weights(self, dtype):
        return async_save.snapshot_state_dict(self.state_dict(), dtype)

    def save_weights(self, path, dtype, metadata):
        async_save.write_state_dict_file(self.snapshot_weights(dtype), path, metadata)


class _GasTrainer(NetworkTrainer):
    should_save_final_checkpoint = MiniMaxH3Trainer.should_save_final_checkpoint
    architecture = "mmh3"
    architecture_full_name = "tiny_h3_gas_test"

    def __init__(self, *, grad_accum: int, num_batches: int):
        super().__init__()
        self._grad_accum = grad_accum
        self._num_batches = num_batches
        self.seen_microbatches: list[float] = []

    def _train_impl(self, args):
        self.accelerator = Accelerator(cpu=True, gradient_accumulation_steps=self._grad_accum)
        network = _GasNetwork()
        optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        network, optimizer, scheduler = self.accelerator.prepare(network, optimizer, scheduler)
        dataset = SimpleNamespace(batch_size=1, get_metadata=lambda: {})
        group = SimpleNamespace(num_train_items=self._num_batches, datasets=[dataset])
        rows = [{"latents": torch.tensor([float(i + 1)])} for i in range(self._num_batches)]
        batches = torch.utils.data.DataLoader(rows, batch_size=1, shuffle=False)
        self._run_training_loop(
            args,
            self.accelerator,
            1,
            0.0,
            group,
            batches,
            SimpleNamespace(value=0),
            network,
            network,
            network,
            optimizer,
            "SGD",
            {},
            lambda: None,
            lambda: None,
            scheduler,
            [],
            None,
            None,
            torch.float32,
            torch.float32,
        )

    def scale_shift_latents(self, latents):
        return latents

    def process_batch(self, args, accelerator, transformer, network, batch, latents, *unused):
        self.seen_microbatches.append(float(latents.item()))
        return ((network.weight - latents) ** 2).mean(), {}


def _gas_args(tmp_path: Path, *, max_train_steps: int, grad_accum: int):
    args = create_parser().parse_args([])
    args.output_dir = str(tmp_path)
    args.output_name = "gas_tiny"
    args.max_train_steps = max_train_steps
    args.gradient_accumulation_steps = grad_accum
    args.save_every_n_steps = None
    args.save_every_n_epochs = None
    args.skip_final_save = False
    args.save_state = False
    args.save_state_on_train_end = True
    args.full_bf16 = False
    args.mixed_precision = "no"
    args.max_grad_norm = 0.0
    args.seed = 7
    return args


def test_dashboard_stop_mid_gas_finishes_accumulation_window_before_saving(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSUBI_DASHBOARD_METRICS", raising=False)

    # Reference: uninterrupted 1 optimizer step (4 microbatches).
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    monkeypatch.setattr(train_utils, "is_dashboard_stop_requested", lambda: False)
    ref_trainer = _GasTrainer(grad_accum=4, num_batches=8)
    ref_trainer.train(_gas_args(ref_dir, max_train_steps=1, grad_accum=4))
    ref_weight = load_file(str(ref_dir / "gas_tiny.safetensors"))["weight"]

    # Stopped mid-window after 2nd microbatch (step=1): must finish microbatches 3 & 4, step optimizer, and save at step_in_epoch=4.
    stop_dir = tmp_path / "stop_mid"
    stop_dir.mkdir()
    stop_trainer = _GasTrainer(grad_accum=4, num_batches=8)
    monkeypatch.setattr(train_utils, "is_dashboard_stop_requested", lambda: len(stop_trainer.seen_microbatches) >= 2)
    stop_trainer.train(_gas_args(stop_dir, max_train_steps=10, grad_accum=4))

    assert stop_trainer.seen_microbatches == [1.0, 2.0, 3.0, 4.0]
    stopped_weight = load_file(str(stop_dir / "gas_tiny.safetensors"))["weight"]
    assert torch.equal(stopped_weight, ref_weight)

    meta = train_utils.load_resume_metadata(str(stop_dir / "gas_tiny-state"))
    assert meta is not None
    assert meta["global_step"] == 1
    assert meta["step_in_epoch"] == 4


def test_dashboard_stop_at_gas_boundary_exits_without_extra_microbatches(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSUBI_DASHBOARD_METRICS", raising=False)
    stop_dir = tmp_path / "stop_boundary"
    stop_dir.mkdir()
    trainer = _GasTrainer(grad_accum=4, num_batches=8)
    # Trigger stop right after the 1st full GAS window (4 microbatches) completes.
    monkeypatch.setattr(train_utils, "is_dashboard_stop_requested", lambda: len(trainer.seen_microbatches) >= 4)
    trainer.train(_gas_args(stop_dir, max_train_steps=10, grad_accum=4))

    assert trainer.seen_microbatches == [1.0, 2.0, 3.0, 4.0]
    meta = train_utils.load_resume_metadata(str(stop_dir / "gas_tiny-state"))
    assert meta is not None
    assert meta["global_step"] == 1
    assert meta["step_in_epoch"] == 4


def test_bucket_batch_manager_diagnostics_and_packing_metrics(caplog):
    full_items = [ItemInfo(f"clip_a_{i}", "", (512, 288), (512, 288, 22)) for i in range(4)]
    # 1 unique clip repeated twice: unique_count=1, count=2, batch_size=4 -> fill_ratio=0.5.
    repeated = ItemInfo("rare_clip_01", "", (640, 352), (640, 352, 56))
    # 5 clips with batch_size=4 -> 2 batches, tail_items=1 -> unpaired tail clip.
    tail_items = [ItemInfo(f"clip_b_{i}", "", (768, 416), (768, 416, 56)) for i in range(5)]

    manager = BucketBatchManager(
        {
            (512, 288, 22): full_items,
            (640, 352, 56): [repeated, repeated],
            (768, 416, 56): tail_items,
        },
        batch_size=4,
    )

    assert estimate_h3_bucket_tokens((512, 288, 22)) == 7 * (512 // 32) * (288 // 32) + 37

    diag = manager.get_bucket_diagnostics(max_files_per_bucket=3, pack_tokens=4096)
    summary = diag["summary"]
    assert summary["total_buckets"] == 3
    assert summary["unique_shapes"] == 3
    assert summary["total_items"] == 11
    assert summary["unique_items"] == 10
    assert summary["total_batches"] == 4
    assert summary["underfilled_buckets"] == 2
    assert summary["small_buckets"] == 1
    assert summary["unpaired_tail_clips"] == 1
    assert summary["most_expensive_bucket"] == [768, 416, 56]
    assert summary["overflow_clips"] == 5  # 768x416x56 > 4096 tokens per clip
    assert diag["smallest_buckets"][0]["bucket"] == [640, 352, 56]
    assert diag["smallest_buckets"][0]["unique_count"] == 1
    assert diag["smallest_buckets"][0]["files"] == ["rare_clip_01"]

    by_bucket = {tuple(row["bucket"]): row for row in diag["buckets"]}
    assert by_bucket[(768, 416, 56)]["truncated_files"] == 2
    assert by_bucket[(512, 288, 22)]["underfilled"] is False
    assert by_bucket[(512, 288, 22)]["pack_utilization"] > 0.0

    with caplog.at_level(logging.INFO, logger="musubi_tuner.dataset.bucket"):
        manager.show_bucket_info()
    assert "bucket fill summary:" in caplog.text
    assert "rare_clip_01" in caplog.text


def test_cache_status_reports_smallest_buckets_files_and_h3_packing_summary(tmp_path):
    video_dir = tmp_path / "videos"
    cache_dir = tmp_path / "cache"
    video_dir.mkdir()
    cache_dir.mkdir()

    for idx in range(4):
        (video_dir / f"short_{idx}.mp4").write_bytes(b"v")
        (cache_dir / f"short_{idx}_00000-022_0512x0288_mmh3.safetensors").write_bytes(b"lat")
        (cache_dir / f"short_{idx}_00000-022_mmh3_te.safetensors").write_bytes(b"te")

    (video_dir / "outlier.mp4").write_bytes(b"v")
    (cache_dir / "outlier_00000-056_0768x0416_mmh3.safetensors").write_bytes(b"lat")
    (cache_dir / "outlier_00000-056_mmh3_te.safetensors").write_bytes(b"te")

    config = ProjectConfig()
    config.caching.model_type = "minimax_h3"
    config.h3_full_finetune.h3_pack_clips = True
    config.h3_full_finetune.h3_pack_tokens = 4096
    config.dataset.datasets = [DatasetEntry(type="video", directory=str(video_dir), cache_directory=str(cache_dir), batch_size=4)]

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(project_config=config)))
    result = asyncio.run(cache_status(request))
    row = result.rows[0]

    assert len(row.buckets) == 2
    assert row.smallest_buckets[0].bucket == "768x416x56f"
    assert row.smallest_buckets[0].count == 1
    assert row.smallest_buckets[0].underfilled is True
    assert row.smallest_buckets[0].fill_ratio == 0.25
    assert row.smallest_buckets[0].files == [str(video_dir / "outlier.mp4")]

    assert row.packing_summary is not None
    assert row.packing_summary["unique_shapes"] == 2
    assert row.packing_summary["underfilled_buckets"] == 1
    assert row.packing_summary["unpaired_tail_clips"] == 1
    assert row.packing_summary["most_expensive_bucket"] == "768x416x56f"
    assert row.packing_summary["overflow_clips"] == 1
