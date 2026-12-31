from __future__ import annotations

import json
import logging
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from PIL import Image

from musubi_tuner.dataset import config_utils, media_utils
from musubi_tuner.dataset.datasources import VideoJsonlDatasource
from musubi_tuner.dataset.image_video_dataset import ARCHITECTURE_MINIMAX_H3, VideoDataset
from musubi_tuner.dataset.media_utils import load_video
from musubi_tuner.dataset.vfr_utils import (
    _monotonic_relative_times,
    analyze_pts_timing,
    demux_clip_timing,
    frame_timestamp_seconds,
    probe_video_timing,
    resample_indices_by_pts,
    validate_vfr_policy,
)
from musubi_tuner.minimax_h3 import conditioning, references
from musubi_tuner.minimax_h3.media import MediaAsset, MediaModality


def _write_cfr_video(
    path: Path,
    *,
    num_frames: int,
    fps: Fraction | int,
    codec: str = "mpeg4",
    size: int = 32,
    pixel_values: list[int] | None = None,
) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(codec, rate=fps)
        stream.width = size
        stream.height = size
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            val = pixel_values[i] if pixel_values is not None else int(round((i / max(1, num_frames - 1)) * 220))
            rgb = np.full((size, size, 3), val, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def _write_vfr_mkv(
    path: Path,
    timestamps_s: list[float],
    *,
    pixel_values: list[int] | None = None,
    declared_rate: int = 24,
    size: int = 32,
) -> Path:
    """Write a real VFR Matroska video with verified millisecond PTS per frame.

    Uses lossless ``ffv1`` and explicit codec/stream 1/1000 time_base so decoded
    timestamps and pixel intensities match the requested schedule exactly.
    """
    with av.open(str(path), mode="w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=declared_rate)
        stream.width = size
        stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        for idx, t_s in enumerate(timestamps_s):
            val = pixel_values[idx] if pixel_values is not None else min(255, int(round(t_s * 60.0)))
            rgb = np.full((size, size, 3), val, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.time_base = Fraction(1, 1000)
            frame.pts = int(round(t_s * 1000.0))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    # Verify decoded PTS fidelity against requested timestamps (P2 #3).
    decoded_ts: list[float] = []
    with av.open(str(path)) as verify_container:
        vstream = verify_container.streams.video[0]
        tb = float(vstream.time_base)
        for frame in verify_container.decode(vstream):
            ts = frame_timestamp_seconds(frame, tb)
            assert ts is not None
            decoded_ts.append(ts)
    assert len(decoded_ts) == len(timestamps_s)
    assert decoded_ts == pytest.approx(timestamps_s, abs=0.002)
    return path


def test_validate_vfr_policy():
    for policy in ("warn", "cfr", "error", "ignore"):
        assert validate_vfr_policy(policy) == policy
    with pytest.raises(ValueError, match="vfr_policy"):
        validate_vfr_policy("bogus")


def test_analyze_pts_timing_distinguishes_cfr_ntsc_mkv_missing_short_and_vfr():
    # Exact 24 fps CFR.
    cfr24 = [i / 24.0 for i in range(48)]
    info = analyze_pts_timing(cfr24, avg_fps=24.0, r_fps=24.0, time_base=1 / 24000)
    assert not info.is_vfr and not info.pts_vfr and not info.header_vfr

    # P1 #1 regression: long exact 23.976 NTSC CFR (600 frames) with both headers rounded to 24.0
    # must NEVER false-positive as VFR.
    ntsc_fps = 24000 / 1001
    long_ntsc = [i / ntsc_fps for i in range(600)]
    info_long_ntsc = analyze_pts_timing(long_ntsc, avg_fps=24.0, r_fps=24.0, time_base=1 / 24000)
    assert not info_long_ntsc.is_vfr and not info_long_ntsc.pts_vfr

    # P1 #1 regression: long 24 fps 1 ms MKV CFR (300 frames) with missing header rates
    # must NEVER false-positive from 42 ms median drift.
    long_mkv24 = [round(i * 1000 / 24.0) / 1000.0 for i in range(300)]
    info_long_mkv = analyze_pts_timing(long_mkv24, avg_fps=None, r_fps=None, time_base=1 / 1000)
    assert not info_long_mkv.is_vfr and not info_long_mkv.pts_vfr

    # P1 #2 regression: missing interior PTS in a 25 fps CFR clip must NOT manufacture VFR.
    missing_interior = [0.0, 0.04, None, 0.12, 0.16, None, None, 0.28, 0.32]
    info_missing = analyze_pts_timing(missing_interior, avg_fps=25.0, r_fps=25.0, time_base=1 / 1000)
    assert not info_missing.is_vfr and not info_missing.pts_vfr

    # P1 #3 regression: short CFR clips (2 frames) or 0-PTS clips with misleading headers
    # must NOT be flagged as VFR from headers alone.
    info_short_hdr = analyze_pts_timing([0.0, 1 / 24.0], avg_fps=24.0, r_fps=60.0, time_base=1 / 24000)
    assert info_short_hdr.header_vfr and not info_short_hdr.is_vfr
    info_none_hdr = analyze_pts_timing([None, None, None], avg_fps=24.0, r_fps=60.0)
    assert info_none_hdr.header_vfr and not info_none_hdr.is_vfr
    # Two frames with non-monotonic PTS are still caught.
    info_short_bad = analyze_pts_timing([0.1, 0.05], avg_fps=24.0, r_fps=24.0)
    assert info_short_bad.is_vfr and info_short_bad.non_monotonic_pts

    # Single dropped frame (dt = 2/24 s) is VFR.
    dropped = [i / 24.0 for i in range(30) if i != 12]
    info_drop = analyze_pts_timing(dropped, avg_fps=24.0, r_fps=24.0, time_base=1 / 24000)
    assert info_drop.is_vfr and info_drop.pts_vfr

    # Hidden VFR: avg_fps == r_fps == 25.0, but first 2s at 10fps and next 2s at 40fps.
    hidden = [i * 0.1 for i in range(20)] + [2.0 + i * 0.025 for i in range(80)]
    info_hidden = analyze_pts_timing(hidden, avg_fps=25.0, r_fps=25.0, time_base=1 / 1000)
    assert info_hidden.is_vfr and info_hidden.pts_vfr and not info_hidden.header_vfr
    assert info_hidden.max_drift_s > 0.25

    # Non-monotonic / duplicate PTS is flagged as VFR.
    dup = [0.0, 0.04, 0.04, 0.08, 0.12]
    info_dup = analyze_pts_timing(dup, avg_fps=25.0, r_fps=25.0, time_base=1 / 1000)
    assert info_dup.is_vfr and info_dup.non_monotonic_pts

    # Misleading header (r_fps=60, avg_fps=24), but decoded PTS are clean 24 fps CFR.
    info_false_hdr = analyze_pts_timing(cfr24, avg_fps=24.0, r_fps=60.0, time_base=1 / 24000)
    assert info_false_hdr.header_vfr and not info_false_hdr.pts_vfr and not info_false_hdr.is_vfr


def test_resample_indices_by_pts_rates_hold_tail_and_resets():
    # 24 -> 24 identity.
    t24 = [i / 24.0 for i in range(24)]
    assert resample_indices_by_pts(t24, 24.0) == list(range(24))

    # 48 -> 24 downsampling must pick frame 0 at t=0, not frame 1.
    t48 = [i / 48.0 for i in range(48)]
    assert resample_indices_by_pts(t48, 24.0)[:6] == [0, 2, 4, 6, 8, 10]

    # 12 -> 24 upsampling must causally hold each frame (never leak future frame early).
    t12 = [i / 12.0 for i in range(12)]
    assert resample_indices_by_pts(t12, 24.0)[:8] == [0, 0, 1, 1, 2, 2, 3, 3]

    # Stall / pause [0.0, 1.0, 1.1, 1.2] at 10 fps: slots 0..9 hold frame 0, slot 10 switches to frame 1.
    stall = [0.0, 1.0, 1.1, 1.2]
    res_stall = resample_indices_by_pts(stall, 10.0)
    assert res_stall[:11] == [0] * 10 + [1]

    # P1 #6 regression: [0.0, 0.04, 10.0] at 24 fps must NOT fabricate a 5-second tail (360 frames).
    # With q25 cadence (0.04s) or explicit last_frame_duration_s=0.04, total duration is ~10.04s -> 241 frames.
    res_big_gap = resample_indices_by_pts([0.0, 0.04, 10.0], 24.0)
    assert len(res_big_gap) == 241
    res_explicit_dur = resample_indices_by_pts([0.0, 0.04, 10.0], 24.0, last_frame_duration_s=0.04)
    assert len(res_explicit_dur) == 241

    # P1 #2 regression: interior None interpolation stays bounded between anchors without overshooting.
    res_missing = resample_indices_by_pts([0.0, 0.04, None, 0.12, 0.16], 25.0)
    assert res_missing == [0, 1, 2, 3, 4]

    # P2 #1 regression: PTS reset mid-clip [0.0, 0.04, 0.08, 0.0, 0.04, 0.08] unwraps cleanly
    # into a continuous 25 fps timeline instead of collapsing frames 3..5 onto t=0.08.
    res_reset = resample_indices_by_pts([0.0, 0.04, 0.08, 0.0, 0.04, 0.08], 25.0)
    assert res_reset == [0, 1, 2, 3, 4, 5]

    # VFR 2s@10fps + 2s@40fps subsampled to 2 fps lands on exact timestamps 0.0, 0.5, ..., 3.5.
    vfr = [i * 0.1 for i in range(20)] + [2.0 + i * 0.025 for i in range(80)]
    sub = resample_indices_by_pts(vfr, 2.0)
    assert sub == [0, 5, 10, 15, 20, 40, 60, 80]


def test_real_cfr_mp4_is_bit_exact_and_silent(tmp_path, caplog):
    cfr_path = _write_cfr_video(tmp_path / "cfr24.mp4", num_frames=48, fps=24)
    ntsc_path = _write_cfr_video(tmp_path / "ntsc.mp4", num_frames=48, fps=Fraction(24000, 1001))

    assert not probe_video_timing(cfr_path).is_vfr
    assert not demux_clip_timing(cfr_path).is_vfr
    assert not probe_video_timing(ntsc_path).is_vfr
    assert not demux_clip_timing(ntsc_path).is_vfr

    with caplog.at_level(logging.WARNING):
        frames_warn = load_video(str(cfr_path), vfr_policy="warn")
        frames_ignore = load_video(str(cfr_path), vfr_policy="ignore")
        frames_cfr = load_video(str(cfr_path), vfr_policy="cfr", vfr_target_fps=24.0)
        frames_err = load_video(str(cfr_path), vfr_policy="error")
        ref_frames, ref_fps = references._decode_video(cfr_path, sample_fps=2.0)

    assert not caplog.records
    assert len(frames_warn) == 48
    assert np.array_equal(np.stack(frames_warn), np.stack(frames_ignore))
    assert np.array_equal(np.stack(frames_warn), np.stack(frames_cfr))
    assert np.array_equal(np.stack(frames_warn), np.stack(frames_err))
    assert ref_fps == pytest.approx(24.0)
    assert ref_frames.shape[0] == 4


def test_real_vfr_mkv_reference_subsampling_and_cfr_resampling(tmp_path, caplog):
    # 2.0s @ 10fps (20 frames) + 2.0s @ 40fps (80 frames) = 100 frames over 4.0s.
    # Pixel intensity encodes exact source timestamp: val = round(t_s * 60).
    timestamps = [i * 0.1 for i in range(20)] + [2.0 + i * 0.025 for i in range(80)]
    vfr_path = _write_vfr_mkv(tmp_path / "vfr_split.mkv", timestamps, declared_rate=25)

    timing = probe_video_timing(vfr_path)
    assert timing.is_vfr and timing.pts_vfr
    assert timing.max_drift_s > 0.25

    # 1) Reference subsampling at 2 fps must sample t = 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5s
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        sub_frames, eff_fps = references._decode_video(vfr_path, sample_fps=2.0)
    assert any("VFR video detected" in rec.message for rec in caplog.records)
    assert eff_fps == pytest.approx(99 / 3.975, rel=0.02)
    assert sub_frames.shape[0] == 8
    means = sub_frames.mean(axis=(1, 2, 3)).tolist()
    assert means == pytest.approx([0, 30, 60, 90, 120, 150, 180, 210], abs=3.0)

    # 2) Reference 24 fps CFR normalization with target_frames=48 (2.0s).
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cfr_frames, out_fps = references._decode_video(vfr_path, target_frames=48)
    assert any("VFR video detected" in rec.message for rec in caplog.records)
    assert out_fps == pytest.approx(24.0)
    assert cfr_frames.shape[0] == 48
    assert cfr_frames[0].mean() == pytest.approx(0.0, abs=2.0)
    assert cfr_frames[24].mean() == pytest.approx(60.0, abs=3.0)
    assert cfr_frames[36].mean() == pytest.approx(90.0, abs=3.0)

    # 3) Qwen controls path automatically benefits from _decode_video VFR normalization.
    item = SimpleNamespace(h3_media_assets=(MediaAsset(vfr_path, MediaModality.VIDEO, "qwen_control"),))
    controls = conditioning.prepare_qwen_controls(item, video_sample_fps=2.0)
    assert len(controls) == 1
    ctrl_means = controls[0].frames.mean(axis=(1, 2, 3)).tolist()
    assert ctrl_means[:8] == pytest.approx([0, 30, 60, 90, 120, 150, 180, 210], abs=4.0)


def test_prefix_regular_hidden_vfr_caught_by_clip_demux_in_load_video_and_references(tmp_path, caplog):
    # P1 #4 regression: first 2.0s are exact 60 fps (120 frames), then 1.0s at 10 fps (10 frames),
    # with declared_rate=60 so the first 48 frames look like pure 60 fps CFR.
    timestamps = [i / 60.0 for i in range(120)] + [2.0 + i * 0.1 for i in range(10)]
    vfr_path = _write_vfr_mkv(tmp_path / "vfr_late_drop.mkv", timestamps, declared_rate=60)

    # Clip-level demux catches the late 10 fps transition immediately.
    assert demux_clip_timing(vfr_path).is_vfr

    # 1) load_video with end_frame=48 & vfr_policy="cfr" at 24 fps must span 2.0s (frame 36 @ t=1.5s -> ~90),
    #    NOT stop at source frame 48 (0.8s -> ~48).
    cfr_frames = load_video(str(vfr_path), start_frame=0, end_frame=48, vfr_policy="cfr", vfr_target_fps=24.0)
    assert len(cfr_frames) == 48
    assert cfr_frames[36].mean() == pytest.approx(90.0, abs=3.0)

    # 2) load_video with end_frame=48 & vfr_policy="error" must STILL reject the clip.
    with pytest.raises(ValueError, match="VFR video detected"):
        load_video(str(vfr_path), start_frame=0, end_frame=48, vfr_policy="error")

    # 3) load_video with end_frame=48 & vfr_policy="warn" must STILL warn.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        load_video(str(vfr_path), start_frame=0, end_frame=48, vfr_policy="warn")
    assert any("VFR video detected" in rec.message for rec in caplog.records)

    # 4) references._decode_video with target_frames=48 must also span full 2.0s.
    ref_frames, out_fps = references._decode_video(vfr_path, target_frames=48)
    assert out_fps == pytest.approx(24.0)
    assert ref_frames.shape[0] == 48
    assert ref_frames[36].mean() == pytest.approx(90.0, abs=3.0)


def test_held_duplicate_frames_are_writable_independent_copies(tmp_path):
    # P1 #5 regression: 10 fps opening upsampled to 24 fps produces held duplicate frames.
    # Mutating frame 0 must NEVER mutate frame 1 (no ndarray memory aliasing).
    timestamps = [i * 0.1 for i in range(10)] + [1.0 + i * 0.025 for i in range(20)]
    vfr_path = _write_vfr_mkv(tmp_path / "vfr_hold.mkv", timestamps, declared_rate=24)

    frames = load_video(str(vfr_path), start_frame=0, end_frame=10, vfr_policy="cfr", vfr_target_fps=24.0)
    assert len(frames) == 10
    assert np.array_equal(frames[0], frames[1])
    assert not np.shares_memory(frames[0], frames[1])
    frames[0][:] = 255
    assert frames[1].mean() == pytest.approx(0.0, abs=2.0)


def test_low_rate_vfr_reference_preserves_uniform_grid_with_holds(tmp_path):
    # P2 #2 regression: low-rate VFR clip (~0.75 fps avg) with a 2.5s stall must preserve
    # uniform spacing at grid_fps = min(sample_fps, eff_fps) using holds, never deduplicating stalls.
    timestamps = [0.0, 2.5, 3.0, 3.5]
    vfr_path = _write_vfr_mkv(tmp_path / "vfr_lowrate.mkv", timestamps, pixel_values=[10, 100, 150, 200], declared_rate=2)

    frames, eff_fps = references._decode_video(vfr_path, sample_fps=2.0)
    assert eff_fps == pytest.approx(3 / 3.5, rel=0.05)
    # Uniform grid at ~0.857 fps over ~4.0s -> ~3-4 evenly spaced slots; slot 1 (t≈1.17s) holds frame 0 (val=10).
    assert frames.shape[0] >= 3
    assert frames[0].mean() == pytest.approx(10.0, abs=2.0)
    assert frames[1].mean() == pytest.approx(10.0, abs=2.0)
    assert frames[-1].mean() == pytest.approx(200.0, abs=2.0)


def test_paired_vfr_target_with_cfr_control_and_image_dir_mask_stay_aligned(tmp_path):
    # P1 #7 regression: VFR target normalized to 24 fps paired with (a) a 30 fps CFR control video
    # spanning the same 2.0s timeline, and (b) a per-source-frame PNG loss-mask directory.
    target_ts = [i * 0.1 for i in range(10)] + [1.0 + i * 0.025 for i in range(40)]  # 50 frames, 2.0s
    target_vals = [min(255, int(round(t * 100))) for t in target_ts]
    target_path = _write_vfr_mkv(tmp_path / "target.mkv", target_ts, pixel_values=target_vals, declared_rate=25)

    # Control video: exact 30 fps CFR over the same 2.0s (60 frames), pixel value = round(t * 100).
    ctrl_vals = [min(255, int(round((i / 30.0) * 100))) for i in range(60)]
    control_path = _write_cfr_video(tmp_path / "control.mp4", num_frames=60, fps=30, codec="mpeg4", pixel_values=ctrl_vals)

    # Per-source-frame PNG mask directory matching the 50 raw source frames of target.mkv.
    mask_dir = tmp_path / "mask_frames"
    mask_dir.mkdir()
    for idx, val in enumerate(target_vals):
        Image.fromarray(np.full((32, 32), val, dtype=np.uint8)).save(mask_dir / f"{idx:04d}.png")

    jsonl_path = tmp_path / "meta.jsonl"
    jsonl_path.write_text(
        json.dumps(
            {
                "video_path": str(target_path),
                "control_path": str(control_path),
                "loss_mask_path": str(mask_dir),
                "caption": "test clip",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    ds = VideoJsonlDatasource(str(jsonl_path))
    ds.set_start_and_end_frame(0, 48)
    ds.set_vfr_policy("cfr", 24.0)

    _, video, _, control, loss_mask = ds.get_video_data(0)
    assert len(video) == 48
    assert control is not None and len(control) == 48
    assert loss_mask is not None and len(loss_mask) == 48

    # At output frame 24 (t = 1.0s), target, 30 fps CFR control, and frame-indexed PNG mask must all read ~100!
    assert video[24].mean() == pytest.approx(100.0, abs=4.0)
    assert control[24].mean() == pytest.approx(100.0, abs=5.0)
    assert np.asarray(loss_mask[24]).mean() == pytest.approx(100.0, abs=4.0)
    # At output frame 36 (t = 1.5s), all three must read ~150!
    assert video[36].mean() == pytest.approx(150.0, abs=4.0)
    assert control[36].mean() == pytest.approx(150.0, abs=5.0)
    assert np.asarray(loss_mask[36]).mean() == pytest.approx(150.0, abs=4.0)


def test_load_video_vfr_policies_warn_error_ignore_cfr(tmp_path, caplog):
    timestamps = [i * 0.1 for i in range(20)] + [2.0 + i * 0.025 for i in range(80)]
    vfr_path = _write_vfr_mkv(tmp_path / "vfr_target.mkv", timestamps, declared_rate=25)

    # warn: logs warning and preserves legacy frame-index decoding (100 frames).
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        warn_frames = load_video(str(vfr_path), vfr_policy="warn")
    assert len(warn_frames) == 100
    assert any("VFR video detected" in rec.message for rec in caplog.records)

    # ignore: no warning, 100 frames.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ign_frames = load_video(str(vfr_path), vfr_policy="ignore")
    assert len(ign_frames) == 100
    assert not caplog.records

    # error: fail-fast ValueError.
    with pytest.raises(ValueError, match="VFR video detected"):
        load_video(str(vfr_path), vfr_policy="error")

    # cfr: normalizes onto 24 fps grid and slices [24:48] -> t in [1.0s, 2.0s), brightness ~60..114.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cfr_slice = load_video(
            str(vfr_path),
            start_frame=24,
            end_frame=48,
            vfr_policy="cfr",
            vfr_target_fps=24.0,
        )
    assert any("normalizing to CFR at 24.000 fps" in rec.message for rec in caplog.records)
    assert len(cfr_slice) == 24
    assert cfr_slice[0].mean() == pytest.approx(60.0, abs=3.0)
    assert cfr_slice[12].mean() == pytest.approx(90.0, abs=3.0)


def test_config_utils_and_video_dataset_wire_vfr_policy(tmp_path):
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    _write_cfr_video(video_dir / "clip.mp4", num_frames=24, fps=24)

    toml_path = tmp_path / "dataset.toml"
    toml_path.write_text(
        f"""
[general]
resolution = [32, 32]
batch_size = 1

[[datasets]]
video_directory = "{video_dir.as_posix()}"
target_frames = [22]
vfr_policy = "cfr"
""",
        encoding="utf-8",
    )
    user_config = config_utils.load_user_config(str(toml_path))
    blueprint = config_utils.BlueprintGenerator(config_utils.ConfigSanitizer()).generate(
        user_config, SimpleNamespace(debug_dataset=False), architecture=ARCHITECTURE_MINIMAX_H3
    )
    params = blueprint.dataset_group.datasets[0].params
    assert params.vfr_policy == "cfr"

    group = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group, training=False)
    ds = group.datasets[0]
    assert isinstance(ds, VideoDataset)
    assert ds.vfr_policy == "cfr"
    assert ds.get_metadata()["vfr_policy"] == "cfr"

    with pytest.raises(ValueError, match="vfr_policy"):
        VideoDataset(
            resolution=(32, 32),
            caption_extension=".txt",
            batch_size=1,
            num_repeats=1,
            enable_bucket=False,
            bucket_no_upscale=False,
            target_frames=[22],
            vfr_policy="invalid_mode",
            video_directory=str(video_dir),
            architecture=ARCHITECTURE_MINIMAX_H3,
        )


def test_duplicate_pts_and_long_final_frame_duration():
    # Duplicate PTS must NOT shift subsequent valid timestamps or fabricate extra duration.
    dup_ts = [0.0, 0.04, 0.04, 0.08, 0.12]
    rel = _monotonic_relative_times(dup_ts, fallback_fps=25.0)
    assert rel == pytest.approx([0.0, 0.04, 0.04, 0.08, 0.12], abs=1e-9)
    assert resample_indices_by_pts(dup_ts, 25.0) == [0, 1, 3, 4]

    # Legitimate 2.0-second final hold must NOT be discarded by a 1.0-second cap.
    res_long_tail = resample_indices_by_pts([0.0, 0.04, 0.08], 25.0, last_frame_duration_s=2.0)
    assert len(res_long_tail) == 52  # (0.08 + 2.0) * 25 = 52 frames
    assert res_long_tail[:3] == [0, 1, 2]
    assert all(idx == 2 for idx in res_long_tail[2:])


def test_demux_missing_packet_pts_and_dts_anomaly_defer_to_decoded_cfr(tmp_path, monkeypatch, caplog):
    # A clean 25 fps CFR video whose demuxed packets have a missing PTS or non-monotonic DTS
    # must NEVER false-positive as VFR once decoded frame PTS are confirmed regular.
    dummy_file = tmp_path / "cfr_ambiguous_demux.mkv"
    dummy_file.write_bytes(b"placeholder")

    def _make_fake_av(packets_spec):
        stream = SimpleNamespace(
            average_rate=Fraction(25, 1),
            base_rate=Fraction(25, 1),
            guessed_rate=Fraction(25, 1),
            time_base=Fraction(1, 1000),
            duration=None,
            start_time=0,
        )
        decoded_pts_ms = [0, 40, 80, 120, 160]

        class _FakeFrame:
            def __init__(self, idx: int, pts_ms: int):
                self.pts = pts_ms
                self.time_base = Fraction(1, 1000)
                self.duration = 40
                self._val = idx * 40

            def to_image(self):
                return Image.fromarray(np.full((16, 16, 3), self._val, dtype=np.uint8))

            def to_ndarray(self, *, format: str = "rgb24"):
                assert format == "rgb24"
                return np.full((16, 16, 3), self._val, dtype=np.uint8)

        class _FakeContainer:
            streams = SimpleNamespace(video=[stream])

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def demux(self, _stream):
                for dts, pts in packets_spec:
                    yield SimpleNamespace(dts=dts, pts=pts)

            def decode(self, *_args, **_kwargs):
                for idx, pts_ms in enumerate(decoded_pts_ms):
                    yield _FakeFrame(idx, pts_ms)

        return SimpleNamespace(open=lambda _p: _FakeContainer())

    # Case 1: missing packet PTS [0, 40, None, 120, 160] with clean decoded CFR [0, 40, 80, 120, 160].
    fake_missing = _make_fake_av([(0, 0), (40, 40), (80, None), (120, 120), (160, 160)])
    monkeypatch.setitem(__import__("sys").modules, "av", fake_missing)
    monkeypatch.setattr(media_utils, "av", fake_missing)

    clip_info = demux_clip_timing(dummy_file)
    assert clip_info.needs_decoded_verification and not clip_info.is_vfr

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        frames_err = load_video(str(dummy_file), vfr_policy="error")
        frames_cfr = load_video(str(dummy_file), vfr_policy="cfr", vfr_target_fps=24.0)
        ref_frames, ref_fps = references._decode_video(dummy_file)
    assert not caplog.records
    assert len(frames_err) == 5
    assert len(frames_cfr) == 5
    assert ref_fps == pytest.approx(25.0)
    assert ref_frames.shape[0] == 5

    # Case 2: non-monotonic DTS with clean packet & decoded PTS.
    fake_dts = _make_fake_av([(0, 0), (40, 40), (40, 80), (120, 120), (160, 160)])
    monkeypatch.setitem(__import__("sys").modules, "av", fake_dts)
    monkeypatch.setattr(media_utils, "av", fake_dts)

    clip_info_dts = demux_clip_timing(dummy_file)
    assert clip_info_dts.needs_decoded_verification and not clip_info_dts.is_vfr
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert len(load_video(str(dummy_file), vfr_policy="error")) == 5
        assert references._decode_video(dummy_file)[0].shape[0] == 5
    assert not caplog.records


def test_stale_prior_frame_duration_is_not_reused_for_final_frame(tmp_path, monkeypatch):
    # Durations [0.04, 0.8, None]: final frame has duration=None and stream.duration=None,
    # so last_dur MUST be None (never inherit 0.8 from frame 1).
    dummy_file = tmp_path / "stale_dur.mkv"
    dummy_file.write_bytes(b"placeholder")
    stream = SimpleNamespace(
        average_rate=Fraction(25, 1),
        base_rate=Fraction(25, 1),
        guessed_rate=Fraction(25, 1),
        time_base=Fraction(1, 1000),
        duration=None,
        start_time=0,
    )
    frame_specs = [(0, 40), (40, 800), (840, None)]

    class _FakeContainer:
        streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, *_args, **_kwargs):
            for pts_ms, dur_ms in frame_specs:
                yield SimpleNamespace(pts=pts_ms, duration=dur_ms, time_base=Fraction(1, 1000))

    fake_av = SimpleNamespace(open=lambda _p: _FakeContainer())
    monkeypatch.setitem(__import__("sys").modules, "av", fake_av)
    monkeypatch.setattr(media_utils, "av", fake_av)

    _, _, _, _, _, media_last_dur = media_utils._scan_video_file_pts(str(dummy_file))
    _, _, _, _, _, ref_last_dur = references._scan_video_timestamps(dummy_file)
    assert media_last_dur is None
    assert ref_last_dur is None


def test_cfr_target_with_vfr_control_stay_aligned_on_target_timeline(tmp_path):
    # Reverse mixed-rate pairing: 30 fps CFR target (source_fps=None) + VFR control
    # (10 fps + 40 fps over 2.0s, declared_rate=24). Target stays 30 fps CFR; paired VFR
    # control must normalize to target's 30 fps timeline (NOT 24 fps!).
    target_vals = [min(255, int(round((i / 30.0) * 100))) for i in range(60)]
    target_path = _write_cfr_video(tmp_path / "target_cfr30.mp4", num_frames=60, fps=30, codec="mpeg4", pixel_values=target_vals)
    ctrl_ts = [i * 0.1 for i in range(10)] + [1.0 + i * 0.025 for i in range(40)]
    ctrl_vals = [min(255, int(round(t * 100))) for t in ctrl_ts]
    control_path = _write_vfr_mkv(tmp_path / "control_vfr.mkv", ctrl_ts, pixel_values=ctrl_vals, declared_rate=24)

    jsonl_path = tmp_path / "reverse_meta.jsonl"
    jsonl_path.write_text(
        json.dumps({"video_path": str(target_path), "control_path": str(control_path), "caption": "rev"}) + "\n",
        encoding="utf-8",
    )

    for vfr_target_fps in (None, 24.0):
        ds = VideoJsonlDatasource(str(jsonl_path))
        ds.set_start_and_end_frame(0, 60)
        ds.set_vfr_policy("cfr", vfr_target_fps)
        _, video, _, control, _ = ds.get_video_data(0)
        assert len(video) == 60
        assert control is not None and len(control) == 60
        # Frame 24 = 0.80s -> intensity ~80 on BOTH target and control (24 fps would give 1.00s -> 100!).
        assert video[24].mean() == pytest.approx(80.0, abs=5.0)
        assert control[24].mean() == pytest.approx(80.0, abs=4.0)
        # Frame 45 = 1.50s -> intensity ~150 on BOTH.
        assert video[45].mean() == pytest.approx(150.0, abs=5.0)
        assert control[45].mean() == pytest.approx(150.0, abs=4.0)


def test_missing_selected_indices_raise_instead_of_silently_truncating(tmp_path):
    cfr_path = _write_cfr_video(tmp_path / "short.mp4", num_frames=5, fps=24)
    img_dir = tmp_path / "short_masks"
    img_dir.mkdir()
    for idx in range(3):
        Image.fromarray(np.full((16, 16), idx * 50, dtype=np.uint8)).save(img_dir / f"{idx:04d}.png")

    with pytest.raises(ValueError, match="could not be decoded"):
        media_utils._materialize_video_file_indices(str(cfr_path), [0, 2, 10], None, None)

    with pytest.raises(ValueError, match="out of range"):
        media_utils._materialize_image_dir_indices(
            sorted(str(p) for p in img_dir.glob("*.png")), [0, 1, 5], None, None, source_dir=str(img_dir)
        )

    with pytest.raises(ValueError, match="could not be decoded"):
        references._materialize_video_indices(cfr_path, [0, 2, 10])


def test_cfr_target_source_lt_target_fps_with_vfr_control_and_nonzero_slice(tmp_path):
    # Legacy CFR with source_fps=12, target_fps=24 never duplicates frames: over 2.0s it yields
    # 12 fps frames, and slice [6:30] selects target_frame_index 6, 8, ..., 28 (12 frames, t=0.25..1.167s).
    # Paired VFR control must align 1-to-1 with those exact 12 timestamps, NOT produce 24 or 48 frames.
    target_vals = [min(255, int(round((i / 12.0) * 100))) for i in range(24)]
    target_path = _write_cfr_video(tmp_path / "target_cfr12.mp4", num_frames=24, fps=12, codec="mpeg4", pixel_values=target_vals)
    ctrl_ts = [i * 0.1 for i in range(10)] + [1.0 + i * 0.025 for i in range(40)]
    ctrl_vals = [min(255, int(round(t * 100))) for t in ctrl_ts]
    control_path = _write_vfr_mkv(tmp_path / "control_vfr12.mkv", ctrl_ts, pixel_values=ctrl_vals, declared_rate=24)

    jsonl_path = tmp_path / "upsample_meta.jsonl"
    jsonl_path.write_text(
        json.dumps({"video_path": str(target_path), "control_path": str(control_path), "caption": "up"}) + "\n",
        encoding="utf-8",
    )

    ds = VideoJsonlDatasource(str(jsonl_path))
    ds.set_source_and_target_fps(12.0, 24.0)
    ds.set_start_and_end_frame(6, 30)
    ds.set_vfr_policy("cfr", 24.0)
    _, video, _, control, _ = ds.get_video_data(0)

    assert len(video) == 12
    assert control is not None and len(control) == 12
    # Frame 0 -> t=0.25s (~25), frame 3 -> t=0.50s (~50), frame 9 -> t=1.00s (~100).
    assert video[0].mean() == pytest.approx(25.0, abs=4.0)
    assert control[0].mean() == pytest.approx(25.0, abs=6.0)
    assert video[3].mean() == pytest.approx(50.0, abs=4.0)
    assert control[3].mean() == pytest.approx(50.0, abs=4.0)
    assert video[9].mean() == pytest.approx(100.0, abs=4.0)
    assert control[9].mean() == pytest.approx(100.0, abs=4.0)


def test_cfr_target_missing_pts_with_known_source_fps_aligns_vfr_control(tmp_path, monkeypatch):
    # Even when all target frame PTS are missing (pts=None), known source_fps=12 with target_fps=24
    # and slice [6:30] must still propagate [idx / 12.0] so paired VFR control returns 12 aligned frames.
    target_path = tmp_path / "target_no_pts.mkv"
    target_path.write_bytes(b"placeholder")
    ctrl_ts = [i * 0.1 for i in range(10)] + [1.0 + i * 0.025 for i in range(40)]
    ctrl_vals = [min(255, int(round(t * 100))) for t in ctrl_ts]
    control_path = _write_vfr_mkv(tmp_path / "control_vfr_nopts.mkv", ctrl_ts, pixel_values=ctrl_vals, declared_rate=24)

    real_av_open = av.open
    target_stream = SimpleNamespace(
        average_rate=None,
        base_rate=None,
        guessed_rate=None,
        time_base=Fraction(1, 1000),
        duration=None,
        start_time=0,
    )

    class _NoPtsFrame:
        def __init__(self, idx: int):
            self.pts = None
            self.duration = None
            self.time_base = Fraction(1, 1000)
            self._val = min(255, int(round((idx / 12.0) * 100)))

        def to_image(self):
            return Image.fromarray(np.full((32, 32, 3), self._val, dtype=np.uint8))

    class _NoPtsContainer:
        streams = SimpleNamespace(video=[target_stream])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def demux(self, _stream):
            for _ in range(24):
                yield SimpleNamespace(dts=None, pts=None, size=64)

        def decode(self, *_args, **_kwargs):
            for idx in range(24):
                yield _NoPtsFrame(idx)

    def _patched_open(path, *args, **kwargs):
        if Path(str(path)) == target_path:
            return _NoPtsContainer()
        return real_av_open(path, *args, **kwargs)

    fake_av = SimpleNamespace(open=_patched_open)
    monkeypatch.setattr(media_utils, "av", fake_av)
    monkeypatch.setattr(av, "open", _patched_open)

    jsonl_path = tmp_path / "nopts_meta.jsonl"
    jsonl_path.write_text(
        json.dumps({"video_path": str(target_path), "control_path": str(control_path), "caption": "nopts"}) + "\n",
        encoding="utf-8",
    )

    ds = VideoJsonlDatasource(str(jsonl_path))
    ds.set_source_and_target_fps(12.0, 24.0)
    ds.set_start_and_end_frame(6, 30)
    ds.set_vfr_policy("cfr", 24.0)
    _, video, _, control, _ = ds.get_video_data(0)

    assert len(video) == 12
    assert control is not None and len(control) == 12
    assert video[3].mean() == pytest.approx(50.0, abs=4.0)
    assert control[3].mean() == pytest.approx(50.0, abs=4.0)
    assert video[9].mean() == pytest.approx(100.0, abs=4.0)
    assert control[9].mean() == pytest.approx(100.0, abs=4.0)


def test_nonempty_packet_missing_both_dts_and_pts_triggers_decoded_verification(tmp_path, monkeypatch):
    dummy_file = tmp_path / "pkt_no_ts.mkv"
    dummy_file.write_bytes(b"placeholder")
    stream = SimpleNamespace(
        average_rate=Fraction(25, 1),
        base_rate=Fraction(25, 1),
        guessed_rate=Fraction(25, 1),
        time_base=Fraction(1, 1000),
    )

    class _FakeContainer:
        streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def demux(self, _stream):
            yield SimpleNamespace(dts=0, pts=0, size=100)
            yield SimpleNamespace(dts=40, pts=40, size=100)
            # Non-empty payload packet with neither DTS nor PTS -> must request decoded verification.
            yield SimpleNamespace(dts=None, pts=None, size=100)
            yield SimpleNamespace(dts=120, pts=120, size=100)
            # Empty flush packet (size=0) -> ignored.
            yield SimpleNamespace(dts=None, pts=None, size=0)

    monkeypatch.setitem(__import__("sys").modules, "av", SimpleNamespace(open=lambda _p: _FakeContainer()))
    timing = demux_clip_timing(dummy_file)
    assert timing.needs_decoded_verification and not timing.is_vfr


def test_sampled_vfr_reference_respects_target_frames_bound(tmp_path):
    # 6.0s VFR clip (3.0s @ 10fps + 3.0s @ 40fps) requested with target_frames=48 (2.0s @ 24fps)
    # and sample_fps=2.0 -> must return 4 samples (0.0, 0.5, 1.0, 1.5s), NOT 12 samples across 6.0s.
    timestamps = [i * 0.1 for i in range(30)] + [3.0 + i * 0.025 for i in range(120)]
    vfr_path = _write_vfr_mkv(tmp_path / "vfr_long_ref.mkv", timestamps, declared_rate=25)

    bounded, _ = references._decode_video(vfr_path, target_frames=48, sample_fps=2.0)
    assert bounded.shape[0] == 4
    means = bounded.mean(axis=(1, 2, 3)).tolist()
    assert means == pytest.approx([0, 30, 60, 90], abs=3.0)
