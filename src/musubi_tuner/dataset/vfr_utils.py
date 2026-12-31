"""Variable Frame Rate (VFR) detection and PTS-accurate frame resampling utilities.

Uses PyAV stream metadata and decoded frame presentation timestamps (PTS) without
spawning external ``ffprobe``/``ffmpeg`` processes or adding third-party libraries.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VFR_POLICIES: tuple[str, ...] = ("warn", "cfr", "error", "ignore")

# Header threshold: >2% divergence between r_frame_rate (base_rate) and average_rate.
# Safely ignores NTSC 1000/1001 (~0.1%) ratios such as 23.976 vs 24 or 29.97 vs 30.
_HEADER_FPS_REL_TOL = 0.02

# Relative step jitter above time_base quantization noise that indicates VFR.
_PTS_STEP_REL_TOL = 0.15

# Accumulated PTS drift (in median frame intervals) relative to the fitted linear CFR grid.
_PTS_DRIFT_FRAMES_TOL = 0.5

# Floor tolerance (seconds) for container timestamp rounding (e.g., 1 ms MKV/WebM).
_MIN_TIME_TOL_S = 0.002
_MAX_TIME_BASE_FOR_TOL_S = 0.01

# Guard against malformed huge container durations on the final frame (e.g. INT64_MAX),
# while preserving legitimate multi-second final holds.
_MAX_SANE_LAST_FRAME_DURATION_S = 60.0


def validate_vfr_policy(policy: str) -> str:
    if not isinstance(policy, str) or policy not in VFR_POLICIES:
        allowed = ", ".join(VFR_POLICIES)
        raise ValueError(f"vfr_policy must be one of ({allowed}), got {policy!r}")
    return policy


def _positive_rate(value: Any) -> float | None:
    if value is None:
        return None
    try:
        rate = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(rate) or rate <= 0.0:
        return None
    return rate


def stream_rates(stream: Any) -> tuple[float | None, float | None, float | None, float | None]:
    """Return ``(avg_fps, r_fps, guessed_fps, time_base_s)`` for a PyAV video stream."""
    avg_fps = _positive_rate(getattr(stream, "average_rate", None))
    r_fps = _positive_rate(getattr(stream, "base_rate", None))
    guessed_fps = _positive_rate(getattr(stream, "guessed_rate", None))
    time_base = _positive_rate(getattr(stream, "time_base", None))
    return avg_fps, r_fps, guessed_fps, time_base


def frame_timestamp_seconds(frame: Any, stream_time_base: float | None = None) -> float | None:
    """Extract a decoded PyAV frame's presentation timestamp in seconds, if present."""
    pts = getattr(frame, "pts", None)
    if pts is None:
        return None
    tb = _positive_rate(getattr(frame, "time_base", None)) or stream_time_base
    if tb is None:
        return None
    ts = float(pts) * tb
    return ts if math.isfinite(ts) else None


def frame_duration_seconds(frame: Any, stream_time_base: float | None = None) -> float | None:
    """Extract a PyAV frame or packet duration in seconds, if positive and finite."""
    dur = getattr(frame, "duration", None)
    if dur is None or dur <= 0:
        return None
    tb = _positive_rate(getattr(frame, "time_base", None)) or stream_time_base
    if tb is None:
        return None
    val = float(dur) * tb
    return val if (math.isfinite(val) and val > 0.0) else None


def stream_end_seconds(stream: Any, stream_time_base: float | None = None) -> float | None:
    """Return stream end time in seconds if start_time and duration are valid."""
    dur = getattr(stream, "duration", None)
    if dur is None or dur <= 0:
        return None
    tb = stream_time_base or _positive_rate(getattr(stream, "time_base", None))
    if tb is None:
        return None
    start = getattr(stream, "start_time", None)
    start_ticks = int(start) if start is not None else 0
    end_s = float(start_ticks + int(dur)) * tb
    return end_s if math.isfinite(end_s) else None


def header_indicates_vfr(avg_fps: float | None, r_fps: float | None) -> bool:
    if avg_fps is None or r_fps is None:
        return False
    hi = max(avg_fps, r_fps)
    if hi <= 0.0:
        return False
    return abs(r_fps - avg_fps) / hi > _HEADER_FPS_REL_TOL


@dataclass(frozen=True)
class VideoTimingInfo:
    avg_fps: float | None
    r_fps: float | None
    guessed_fps: float | None
    time_base: float | None
    nominal_fps: float | None
    header_vfr: bool
    pts_vfr: bool
    is_vfr: bool
    frame_count: int
    min_dt: float | None = None
    max_dt: float | None = None
    median_dt: float | None = None
    max_drift_s: float = 0.0
    non_monotonic_pts: bool = False
    fitted_fps: float | None = None
    needs_decoded_verification: bool = False

    @property
    def effective_fps(self) -> float | None:
        """Best estimate of the clip's true average cadence in frames per second."""
        if self.fitted_fps is not None and self.fitted_fps > 0.0:
            return self.fitted_fps
        if self.median_dt is not None and self.median_dt > 0.0 and self.nominal_fps is None:
            return 1.0 / self.median_dt
        return self.nominal_fps


def _fit_linear_cadence(valid_pairs: Sequence[tuple[int, float]]) -> tuple[float, float] | None:
    """Ordinary least squares fit ``t ≈ intercept + slope * orig_idx``."""
    n = len(valid_pairs)
    if n < 2:
        return None
    mean_x = sum(x for x, _ in valid_pairs) / n
    mean_y = sum(y for _, y in valid_pairs) / n
    sxx = sum((x - mean_x) ** 2 for x, _ in valid_pairs)
    if sxx <= 0.0:
        return None
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in valid_pairs)
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    return intercept, slope


def analyze_pts_timing(
    timestamps_s: Sequence[float | None],
    *,
    avg_fps: float | None = None,
    r_fps: float | None = None,
    guessed_fps: float | None = None,
    time_base: float | None = None,
    nominal_fps: float | None = None,
) -> VideoTimingInfo:
    """Classify a decoded frame sequence as CFR or VFR using real PTS regularity.

    Uses original frame indices so missing interior PTS do not manufacture artificial
    gaps, and measures drift against the PTS-fitted linear cadence so rounded headers
    (e.g., 24.0 header on exact 23.976 NTSC CFR) or 1 ms MKV quantization never cause
    false positives. Header disagreement (``header_vfr``) is recorded diagnostically
    without overriding actual PTS evidence or rejecting short/PTS-less clips.
    """
    resolved_nominal = _positive_rate(nominal_fps) or avg_fps or guessed_fps or r_fps
    hdr_vfr = header_indicates_vfr(avg_fps, r_fps)
    valid_pairs: list[tuple[int, float]] = [
        (idx, float(t)) for idx, t in enumerate(timestamps_s) if t is not None and math.isfinite(float(t))
    ]
    n_valid = len(valid_pairs)

    if n_valid < 2:
        return VideoTimingInfo(
            avg_fps=avg_fps,
            r_fps=r_fps,
            guessed_fps=guessed_fps,
            time_base=time_base,
            nominal_fps=resolved_nominal,
            header_vfr=hdr_vfr,
            pts_vfr=False,
            is_vfr=False,
            frame_count=len(timestamps_s),
        )

    per_frame_deltas: list[float] = []
    non_monotonic = False
    for k in range(1, n_valid):
        i_prev, t_prev = valid_pairs[k - 1]
        i_curr, t_curr = valid_pairs[k]
        dt = t_curr - t_prev
        if dt <= 0.0:
            non_monotonic = True
        else:
            gap = i_curr - i_prev
            per_frame_deltas.append(dt / gap)

    if not per_frame_deltas:
        return VideoTimingInfo(
            avg_fps=avg_fps,
            r_fps=r_fps,
            guessed_fps=guessed_fps,
            time_base=time_base,
            nominal_fps=resolved_nominal,
            header_vfr=hdr_vfr,
            pts_vfr=True,
            is_vfr=True,
            frame_count=len(timestamps_s),
            non_monotonic_pts=True,
        )

    median_dt = float(statistics.median(per_frame_deltas))
    min_dt = float(min(per_frame_deltas))
    max_dt = float(max(per_frame_deltas))

    if n_valid == 2:
        fitted_fps = (1.0 / median_dt) if median_dt > 0.0 else None
        pts_vfr = non_monotonic
        return VideoTimingInfo(
            avg_fps=avg_fps,
            r_fps=r_fps,
            guessed_fps=guessed_fps,
            time_base=time_base,
            nominal_fps=resolved_nominal or fitted_fps,
            header_vfr=hdr_vfr,
            pts_vfr=pts_vfr,
            is_vfr=pts_vfr,
            frame_count=len(timestamps_s),
            min_dt=min_dt,
            max_dt=max_dt,
            median_dt=median_dt,
            non_monotonic_pts=non_monotonic,
            fitted_fps=fitted_fps,
        )

    tb_tol = max(2.5 * min(time_base or 0.0, _MAX_TIME_BASE_FOR_TOL_S), _MIN_TIME_TOL_S)
    step_tol = max(tb_tol, _PTS_STEP_REL_TOL * median_dt)
    delta_spread_vfr = any(abs(d - median_dt) > step_tol for d in per_frame_deltas)

    fit = _fit_linear_cadence(valid_pairs)
    if fit is not None and fit[1] > 0.0:
        intercept, slope = fit
        fitted_fps = 1.0 / slope
        max_drift_s = max(abs(t - (intercept + slope * idx)) for idx, t in valid_pairs)
        drift_ref_dt = slope
    else:
        fitted_fps = 1.0 / median_dt
        i0, t0 = valid_pairs[0]
        max_drift_s = max(abs((t - t0) - (idx - i0) * median_dt) for idx, t in valid_pairs)
        drift_ref_dt = median_dt

    drift_tol = max(tb_tol, _PTS_DRIFT_FRAMES_TOL * drift_ref_dt)
    drift_vfr = max_drift_s > drift_tol

    pts_vfr = non_monotonic or delta_spread_vfr or drift_vfr
    return VideoTimingInfo(
        avg_fps=avg_fps,
        r_fps=r_fps,
        guessed_fps=guessed_fps,
        time_base=time_base,
        nominal_fps=resolved_nominal or fitted_fps,
        header_vfr=hdr_vfr,
        pts_vfr=pts_vfr,
        is_vfr=pts_vfr,
        frame_count=len(timestamps_s),
        min_dt=min_dt,
        max_dt=max_dt,
        median_dt=median_dt,
        max_drift_s=max_drift_s,
        non_monotonic_pts=non_monotonic,
        fitted_fps=fitted_fps,
    )


def demux_clip_timing(path: str | Path) -> VideoTimingInfo:
    """Fast clip-level VFR inspection using packet PTS only (no pixel decoding).

    Sorts packet presentation timestamps into display order so B-frame reordering
    never triggers false non-monotonicity, while still catching late VFR transitions,
    dropped frames, duplicate PTS, and container-level timing resets across the whole clip.
    """
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"video has no video stream: {path}")
        stream = container.streams.video[0]
        avg_fps, r_fps, guessed_fps, tb = stream_rates(stream)
        demux_fn = getattr(container, "demux", None)
        if not callable(demux_fn):
            return analyze_pts_timing(
                [],
                avg_fps=avg_fps,
                r_fps=r_fps,
                guessed_fps=guessed_fps,
                time_base=tb,
            )
        packet_pts: list[float] = []
        missing_packet_pts = False
        dts_non_monotonic = False
        prev_dts: int | None = None
        for packet in demux_fn(stream):
            if packet.dts is None and packet.pts is None:
                # Empty decoder-flush packets carry no payload; non-empty timestamp-less
                # packets require decoded PTS verification.
                if (getattr(packet, "size", 0) or 0) > 0:
                    missing_packet_pts = True
                continue
            if packet.dts is not None:
                if prev_dts is not None and packet.dts <= prev_dts:
                    dts_non_monotonic = True
                prev_dts = packet.dts
            if packet.pts is not None and tb is not None:
                ts = float(packet.pts) * tb
                if math.isfinite(ts):
                    packet_pts.append(ts)
                else:
                    missing_packet_pts = True
            else:
                missing_packet_pts = True

    if missing_packet_pts:
        # Packet PTS has gaps; never manufacture artificial intervals from dropped packets.
        # Defer classification to full decoded frame PTS verification.
        hdr_vfr = header_indicates_vfr(avg_fps, r_fps)
        return VideoTimingInfo(
            avg_fps=avg_fps,
            r_fps=r_fps,
            guessed_fps=guessed_fps,
            time_base=tb,
            nominal_fps=avg_fps or guessed_fps or r_fps,
            header_vfr=hdr_vfr,
            pts_vfr=False,
            is_vfr=False,
            frame_count=len(packet_pts),
            needs_decoded_verification=True,
        )

    packet_pts.sort()
    timing = analyze_pts_timing(
        packet_pts,
        avg_fps=avg_fps,
        r_fps=r_fps,
        guessed_fps=guessed_fps,
        time_base=tb,
    )
    if dts_non_monotonic and not timing.is_vfr:
        # Irregular DTS alone does not prove VFR when presentation timestamps are regular;
        # request full decoded PTS verification rather than forcing a false positive.
        return VideoTimingInfo(
            avg_fps=timing.avg_fps,
            r_fps=timing.r_fps,
            guessed_fps=timing.guessed_fps,
            time_base=timing.time_base,
            nominal_fps=timing.nominal_fps,
            header_vfr=timing.header_vfr,
            pts_vfr=timing.pts_vfr,
            is_vfr=timing.is_vfr,
            frame_count=timing.frame_count,
            min_dt=timing.min_dt,
            max_dt=timing.max_dt,
            median_dt=timing.median_dt,
            max_drift_s=timing.max_drift_s,
            non_monotonic_pts=timing.non_monotonic_pts,
            fitted_fps=timing.fitted_fps,
            needs_decoded_verification=True,
        )
    return timing


def probe_video_timing(path: str | Path, *, max_frames: int | None = None) -> VideoTimingInfo:
    """Inspect a video file's stream timing and PTS regularity using PyAV."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"video has no video stream: {path}")
        stream = container.streams.video[0]
        avg_fps, r_fps, guessed_fps, tb = stream_rates(stream)
        timestamps: list[float | None] = []
        for idx, frame in enumerate(container.decode(stream)):
            timestamps.append(frame_timestamp_seconds(frame, tb))
            if max_frames is not None and idx + 1 >= max_frames:
                break
    return analyze_pts_timing(
        timestamps,
        avg_fps=avg_fps,
        r_fps=r_fps,
        guessed_fps=guessed_fps,
        time_base=tb,
    )


def _robust_cadence_dt(pos_deltas: Sequence[float], fallback_fps: float | None, target_fps: float | None = None) -> float:
    """Estimate a single-frame duration without letting a large stall inflate the tail."""
    if pos_deltas:
        sorted_dts = sorted(pos_deltas)
        # Lower quartile resists both single huge stalls ([0.04, 9.96] -> 0.04) and rare 1ms glitches.
        q25 = float(sorted_dts[len(sorted_dts) // 4])
        return min(q25, _MAX_SANE_LAST_FRAME_DURATION_S)
    if fallback_fps is not None and math.isfinite(fallback_fps) and fallback_fps > 0.0:
        return min(1.0 / float(fallback_fps), _MAX_SANE_LAST_FRAME_DURATION_S)
    if target_fps is not None and math.isfinite(target_fps) and target_fps > 0.0:
        return min(1.0 / float(target_fps), _MAX_SANE_LAST_FRAME_DURATION_S)
    return 1.0 / 24.0


def _monotonic_relative_times(timestamps_s: Sequence[float | None], fallback_fps: float | None = None) -> list[float]:
    """Build strictly-continuous non-decreasing relative timestamps (seconds from frame 0).

    - Interior missing PTS (``None``) are linearly interpolated between valid anchors so
      reconstructed timestamps never overshoot the next valid anchor.
    - Timestamp resets/wraps (``t_curr <= t_prev``) shift subsequent timestamps forward
      by a continuous segment offset instead of collapsing the rest of the clip to one timestamp.
    """
    n = len(timestamps_s)
    if n == 0:
        return []

    valid_pairs: list[tuple[int, float]] = [
        (idx, float(val)) for idx, val in enumerate(timestamps_s) if val is not None and math.isfinite(float(val))
    ]
    default_step = (1.0 / fallback_fps) if (fallback_fps is not None and fallback_fps > 0.0) else (1.0 / 24.0)
    if not valid_pairs:
        return [i * default_step for i in range(n)]

    pos_per_frame = [
        (valid_pairs[k][1] - valid_pairs[k - 1][1]) / (valid_pairs[k][0] - valid_pairs[k - 1][0])
        for k in range(1, len(valid_pairs))
        if valid_pairs[k][1] > valid_pairs[k - 1][1]
    ]
    step = _robust_cadence_dt(pos_per_frame, fallback_fps=fallback_fps)

    # First unwrap any backward resets/duplicates across valid anchors into a continuous timeline.
    unwrapped_anchors: list[tuple[int, float]] = []
    first_idx, first_raw = valid_pairs[0]
    offset = -first_raw + first_idx * step
    prev_idx = first_idx
    prev_raw = first_raw
    prev_unwrapped = first_idx * step
    unwrapped_anchors.append((first_idx, prev_unwrapped))

    for idx, raw in valid_pairs[1:]:
        gap = idx - prev_idx
        if raw < prev_raw:
            # Backward timestamp reset / wrap: start a new continuous segment.
            new_time = prev_unwrapped + gap * step
            offset = new_time - raw
            cur_time = new_time
        elif raw == prev_raw:
            # Duplicate PTS: preserve equal presentation time without shifting subsequent valid timestamps.
            cur_time = prev_unwrapped
        else:
            cur_time = raw + offset
        unwrapped_anchors.append((idx, cur_time))
        prev_idx = idx
        prev_raw = raw
        prev_unwrapped = cur_time

    # Fill leading, interior (linear interpolation), and trailing missing PTS.
    rel: list[float] = [0.0] * n
    a0_idx, a0_t = unwrapped_anchors[0]
    for i in range(a0_idx):
        rel[i] = max(0.0, a0_t - (a0_idx - i) * step)
    rel[a0_idx] = a0_t

    for k in range(1, len(unwrapped_anchors)):
        li, lt = unwrapped_anchors[k - 1]
        ri, rt = unwrapped_anchors[k]
        span = ri - li
        for i in range(li + 1, ri):
            frac = (i - li) / span
            rel[i] = lt + frac * (rt - lt)
        rel[ri] = rt

    last_idx, last_t = unwrapped_anchors[-1]
    for i in range(last_idx + 1, n):
        rel[i] = last_t + (i - last_idx) * step

    # Shift so frame 0 starts at exactly 0.0.
    base = rel[0]
    if base != 0.0:
        rel = [t - base for t in rel]
    return rel


def effective_pts_fps(timestamps_s: Sequence[float | None], fallback_fps: float | None = None) -> float:
    """Compute effective average FPS from relative PTS span, falling back cleanly."""
    rel = _monotonic_relative_times(timestamps_s, fallback_fps=fallback_fps)
    if len(rel) >= 2 and rel[-1] > 0.0:
        return (len(rel) - 1) / rel[-1]
    if fallback_fps is not None and math.isfinite(fallback_fps) and fallback_fps > 0.0:
        return float(fallback_fps)
    return 24.0


def _select_index_at_time(rel: Sequence[float], t_k: float, half_slot: float, eps: float = 1e-9) -> int:
    """Select the source frame index for query time ``t_k`` (nearest in half-slot window, else causal hold)."""
    n = len(rel)
    lo = bisect.bisect_left(rel, t_k - half_slot - eps)
    hi = bisect.bisect_right(rel, t_k + half_slot + eps)

    if lo < hi:
        pos = bisect.bisect_left(rel, t_k, lo, hi)
        if pos <= lo:
            return lo
        if pos >= hi:
            return hi - 1
        left_idx = pos - 1
        right_idx = pos
        dist_left = abs(t_k - rel[left_idx])
        dist_right = abs(rel[right_idx] - t_k)
        return right_idx if dist_right <= dist_left + eps else left_idx

    # Pause / upsampling gap: causal sample-and-hold of the latest frame <= t_k.
    pos = bisect.bisect_right(rel, t_k + eps) - 1
    return max(0, min(n - 1, pos))


def resample_indices_at_times(
    timestamps_s: Sequence[float | None],
    query_times_s: Sequence[float],
    *,
    fallback_fps: float | None = None,
) -> list[int]:
    """Map source frames onto an explicit sequence of relative query timestamps (seconds from clip start)."""
    n = len(timestamps_s)
    if n == 0 or not query_times_s:
        return []
    if n == 1:
        return [0] * len(query_times_s)

    rel = _monotonic_relative_times(timestamps_s, fallback_fps=fallback_fps)
    q_deltas = [
        query_times_s[i] - query_times_s[i - 1] for i in range(1, len(query_times_s)) if query_times_s[i] > query_times_s[i - 1]
    ]
    if q_deltas:
        half_slot = 0.5 * float(statistics.median(q_deltas))
    elif fallback_fps is not None and math.isfinite(fallback_fps) and fallback_fps > 0.0:
        half_slot = 0.5 / float(fallback_fps)
    else:
        half_slot = 0.5 / 24.0

    return [_select_index_at_time(rel, float(t_k), half_slot) for t_k in query_times_s]


def resample_indices_by_pts(
    timestamps_s: Sequence[float | None],
    target_fps: float,
    *,
    fallback_fps: float | None = None,
    max_output_frames: int | None = None,
    deduplicate: bool = False,
    last_frame_duration_s: float | None = None,
) -> list[int]:
    """Map source frames onto a uniform ``target_fps`` grid using real PTS.

    For each output slot ``k`` at ``T_k = k / target_fps``:
    - If one or more source frames fall within ``[T_k - 0.5/target_fps, T_k + 0.5/target_fps]``,
      select the frame closest to ``T_k`` (ties break upward, matching half-up rounding).
    - Otherwise (a pause or low-FPS section), hold the latest source frame with ``t <= T_k``
      so future frames never leak early across a VFR stall.
    """
    if not math.isfinite(target_fps) or target_fps <= 0.0:
        raise ValueError(f"target_fps must be positive and finite, got {target_fps}")
    n = len(timestamps_s)
    if n == 0:
        return []
    if n == 1:
        return [0]

    rel = _monotonic_relative_times(timestamps_s, fallback_fps=fallback_fps)
    pos_deltas = [rel[i] - rel[i - 1] for i in range(1, n) if rel[i] > rel[i - 1]]
    if (
        last_frame_duration_s is not None
        and math.isfinite(last_frame_duration_s)
        and 0.0 < last_frame_duration_s <= _MAX_SANE_LAST_FRAME_DURATION_S
    ):
        tail_dt = float(last_frame_duration_s)
    else:
        tail_dt = _robust_cadence_dt(pos_deltas, fallback_fps=fallback_fps, target_fps=target_fps)
    total_duration = rel[-1] + tail_dt

    num_out = max(
        1,
        math.floor(total_duration * target_fps + 0.5),
        math.floor(rel[-1] * target_fps + 1e-9) + 1,
    )
    if max_output_frames is not None:
        num_out = min(num_out, max(1, int(max_output_frames)))

    half_slot = 0.5 / target_fps
    indices: list[int] = []
    prev_selected = -1

    for k in range(num_out):
        chosen = _select_index_at_time(rel, k / target_fps, half_slot)
        if deduplicate and chosen == prev_selected:
            continue
        indices.append(chosen)
        prev_selected = chosen

    return indices or [0]


def format_vfr_warning(
    path: str | Path,
    timing: VideoTimingInfo,
    *,
    action: str | None = None,
) -> str:
    """Build a concise human-readable diagnostic message for a detected VFR clip."""
    parts: list[str] = []
    if timing.avg_fps is not None:
        parts.append(f"avg_fps={timing.avg_fps:.3f}")
    if timing.r_fps is not None:
        parts.append(f"r_fps={timing.r_fps:.3f}")
    if timing.min_dt is not None and timing.max_dt is not None and timing.median_dt is not None:
        parts.append(f"dt_ms=[{timing.min_dt * 1000:.1f}..{timing.max_dt * 1000:.1f}] (med={timing.median_dt * 1000:.1f})")
    if timing.max_drift_s > 0.0:
        parts.append(f"max_pts_drift={timing.max_drift_s * 1000:.1f}ms")
    if timing.non_monotonic_pts:
        parts.append("non_monotonic_pts=True")
    details = ", ".join(parts) if parts else "irregular timestamps"
    suffix = f"; {action}" if action else ""
    return f"VFR video detected ({path}): {details}{suffix}"
