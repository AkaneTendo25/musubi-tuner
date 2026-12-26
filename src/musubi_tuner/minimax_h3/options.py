"""Shared H3 option values and validation without the training runtime."""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Sequence

from musubi_tuner.minimax_h3.architecture import CANVAS_MULTIPLE

REFERENCE_IMAGE_SHORT_EDGE = 2048
REFERENCE_IMAGE_SIZE_MODES = ("short_edge", "target_area")
REFERENCE_VIDEO_SHORT_EDGE = 768
REFERENCE_VIDEO_MAX_PIXELS = 768 * 1344
REFERENCE_VIDEO_FPS = 0.0


def validate_reference_image_short_edge(short_edge: int) -> int:
    if short_edge < CANVAS_MULTIPLE:
        raise ValueError(f"H3 reference image short edge must be at least {CANVAS_MULTIPLE}, got {short_edge}")
    return short_edge


def validate_reference_image_sizing(mode: str, max_pixels: int) -> tuple[str, int]:
    if mode not in REFERENCE_IMAGE_SIZE_MODES:
        raise ValueError(f"unsupported H3 reference image sizing mode: {mode}")
    if max_pixels < 0:
        raise ValueError(f"H3 reference image max pixels must be non-negative, got {max_pixels}")
    if mode == "short_edge" and max_pixels:
        raise ValueError("H3 reference image max pixels applies only to target_area sizing")
    return mode, max_pixels


def validate_reference_video_fps(sample_fps: float) -> float:
    """Accept the opt-in reference subsampling rate; 0 keeps the released truncation."""
    value = float(sample_fps)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"H3 reference video fps must be a finite non-negative rate (0 disables), got {sample_fps}")
    return value


# How a teacher may be privileged. ``auto`` reads the caches and decides; the
# explicit values exist only to pin the channel when a corpus happens to carry
# more than one and the operator wants to measure a particular one.
TEACHER_PRIVILEGE_CHANNELS = ("auto", "qwen", "reference", "keyframe", "caption")


# A window longer than this stops being a local correction: every sub-step past
# the first is taken under stop-grad from the student's own prediction, so the
# state drifts away from anything the teacher was measured on.
MAX_ROLLOUT_WINDOW = 3


H3_TEACHER_CONDITION_IDS = {"first,last": 1, "ref": 2, "subject_ref": 3}


def parse_scale_schedule(text: str) -> tuple[float, float]:
    try:
        values = tuple(float(value.strip()) for value in text.split(","))
    except (ValueError, AttributeError) as error:
        raise ValueError("--h3_repair_scale must be constant or intercept,slope") from error
    if len(values) not in (1, 2) or not all(math.isfinite(value) for value in values):
        raise ValueError("--h3_repair_scale must contain one or two finite numbers")
    if (len(values) == 1 or values[1] == 0) and values[0] < 1:
        raise ValueError("constant --h3_repair_scale must be at least 1")
    return values[0], values[1] if len(values) == 2 else 0.0


REAMPLIFY_AUTO = "auto"
_FLOAT32_MAX = float.fromhex("0x1.fffffep+127")


def parse_reamplify_schedule(value: str | None) -> tuple[float, ...] | str | None:
    """Parse one or more explicit field scales; an empty value disables the objective."""
    if value is None or not str(value).strip():
        return None
    if str(value).strip().lower() == "auto":
        return REAMPLIFY_AUTO
    try:
        schedule = tuple(float(item.strip()) for item in str(value).split(","))
    except ValueError as error:
        raise ValueError("--h3_reamplify_scale requires comma-separated finite factors greater than 1") from error
    if not schedule or any(
        not math.isfinite(item) or item <= 1.0 or item > _FLOAT32_MAX or struct.unpack("<f", struct.pack("<f", item))[0] <= 1.0
        for item in schedule
    ):
        raise ValueError("--h3_reamplify_scale factors must be finite in FP32 and greater than 1")
    return schedule


def parse_block_spec(spec: str) -> set[int]:
    """Parse ``"0-19,45"`` into block indices; bounds are checked against the model later."""
    indices: set[int] = set()
    for item in spec.split(","):
        item = item.strip()
        if not item:
            raise ValueError(f"empty entry in block list {spec!r}")
        start, separator, end = item.partition("-")
        try:
            first = int(start)
            last = int(end) if separator else first
        except ValueError:
            raise ValueError(f"invalid block list entry {item!r}; expected N or N-M") from None
        if first < 0 or last < first:
            raise ValueError(f"invalid block range {item!r}")
        indices.update(range(first, last + 1))
    return indices


def compile_freeze_patterns(patterns: Sequence[str] | None) -> list[re.Pattern]:
    compiled = []
    for pattern in patterns or []:
        try:
            compiled.append(re.compile(pattern))
        except re.error as error:
            raise ValueError(f"invalid --h3_freeze_params pattern {pattern!r}: {error}") from None
    return compiled


def _parse_cfg_consistency_scales(spec: str, flag_name: str) -> tuple[float, ...]:
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError(f"{flag_name} must be a comma-separated list of finite scales >= 1.0")
    try:
        values = tuple(float(piece.strip()) for piece in raw.split(",") if piece.strip())
    except ValueError as error:
        raise ValueError(f"{flag_name} must contain numeric scales >= 1.0; got {spec!r}") from error
    if not values or any(not math.isfinite(v) or v < 1.0 for v in values):
        raise ValueError(f"{flag_name} scales must be finite and >= 1.0; got {spec!r}")
    return values


def _split_lora_lr_multiplier_entries(spec: str) -> list[str]:
    """Split a comma- or semicolon-delimited regex=mult spec outside brackets/braces/parens."""
    entries: list[str] = []
    buf: list[str] = []
    char_class_stage = 0  # 0=outside, 1=just saw '[', 2=just saw '[^', 3=inside body
    brace_depth = 0
    paren_depth = 0
    escaped = False
    for ch in spec:
        if escaped:
            buf.append(ch)
            escaped = False
            if char_class_stage in (1, 2):
                char_class_stage = 3
            continue
        if ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if char_class_stage > 0:
            buf.append(ch)
            if char_class_stage == 1:
                char_class_stage = 2 if ch == "^" else 3
            elif char_class_stage == 2:
                char_class_stage = 3
            elif ch == "]":
                char_class_stage = 0
            continue
        if ch == "[":
            char_class_stage = 1
            buf.append(ch)
        elif ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}" and brace_depth > 0:
            brace_depth -= 1
            buf.append(ch)
        elif ch == "(":
            paren_depth += 1
            buf.append(ch)
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
            buf.append(ch)
        elif ch in (",", ";") and brace_depth == 0 and paren_depth == 0:
            item = "".join(buf).strip()
            if not item:
                raise ValueError(f"--h3_lora_lr_multipliers contains an empty entry in {spec!r}")
            entries.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if not tail:
        raise ValueError(f"--h3_lora_lr_multipliers contains an empty trailing entry in {spec!r}")
    entries.append(tail)
    return entries


def _parse_lora_lr_multipliers(spec: str | None) -> list[tuple[str, re.Pattern[str], float]]:
    """Parse --h3_lora_lr_multipliers into validated (pattern_str, regex, mult) rules."""
    raw = str(spec or "").strip()
    if not raw:
        return []
    rules: list[tuple[str, re.Pattern[str], float]] = []
    seen_patterns: set[str] = set()
    for entry in _split_lora_lr_multiplier_entries(raw):
        if "=" not in entry:
            raise ValueError(f"--h3_lora_lr_multipliers entry {entry!r} must have 'PATTERN=MULTIPLIER' syntax")
        pattern_str, mult_str = entry.rsplit("=", 1)
        pattern_str = pattern_str.strip()
        mult_str = mult_str.strip()
        if not pattern_str:
            raise ValueError(f"--h3_lora_lr_multipliers entry {entry!r} has an empty pattern")
        if pattern_str in seen_patterns:
            raise ValueError(f"--h3_lora_lr_multipliers contains duplicate pattern {pattern_str!r}")
        try:
            compiled = re.compile(pattern_str)
        except re.error as exc:
            raise ValueError(f"--h3_lora_lr_multipliers invalid regex {pattern_str!r}: {exc}") from exc
        try:
            mult = float(mult_str)
        except ValueError as exc:
            raise ValueError(f"--h3_lora_lr_multipliers invalid multiplier {mult_str!r} for pattern {pattern_str!r}") from exc
        if not math.isfinite(mult) or mult <= 0.0:
            raise ValueError(f"--h3_lora_lr_multipliers multiplier must be finite and > 0; got {mult!r} for {pattern_str!r}")
        seen_patterns.add(pattern_str)
        rules.append((pattern_str, compiled, mult))
    return rules


_H3_IMAGE_TIMESTEP_SAMPLING = (
    "auto",
    "inherit",
    "sigma",
    "uniform",
    "sigmoid",
    "shift",
    "logsnr",
    "krea2_shift",
)


_H3_LORA_TARGETS = ("attention", "mlp", "audio", "video", "token_refiner")


_H3_TRANSFORMER_BLOCKS = 50


def _parse_h3_block_ranges(spec: str) -> tuple[int, ...]:
    """Parse a compact block selection such as ``0-7,16,24-31``."""
    selected: set[int] = set()
    for raw_piece in spec.split(","):
        piece = raw_piece.strip()
        if not piece:
            raise ValueError("H3 LoRA target contains an empty block selection")
        if "-" in piece:
            endpoints = piece.split("-", 1)
            if len(endpoints) != 2 or not all(endpoint.isdigit() for endpoint in endpoints):
                raise ValueError(f"invalid H3 LoRA block range {piece!r}")
            first, last = (int(endpoint) for endpoint in endpoints)
            if first > last:
                raise ValueError(f"H3 LoRA block range {piece!r} is descending")
            selected.update(range(first, last + 1))
        elif piece.isdigit():
            selected.add(int(piece))
        else:
            raise ValueError(f"invalid H3 LoRA block entry {piece!r}")
    if not selected:
        raise ValueError("H3 LoRA target must select at least one block")
    if max(selected) >= _H3_TRANSFORMER_BLOCKS:
        raise ValueError(f"H3 LoRA block indices must be between 0 and {_H3_TRANSFORMER_BLOCKS - 1}")
    return tuple(sorted(selected))


def _parse_h3_lora_targets(spec: str | None) -> dict[str, tuple[int, ...] | None]:
    """Parse ``attention:0-13;mlp:3-5;audio`` into named target groups."""
    if spec is None:
        return {}
    selected: dict[str, tuple[int, ...] | None] = {}
    for raw_entry in spec.split(";"):
        entry = raw_entry.strip()
        if not entry:
            raise ValueError("--h3_lora_targets contains an empty target")
        name, separator, ranges = entry.partition(":")
        name = name.strip()
        if name not in _H3_LORA_TARGETS:
            raise ValueError(f"unknown H3 LoRA target {name!r}; choose from {', '.join(_H3_LORA_TARGETS)}")
        if name in selected:
            raise ValueError(f"--h3_lora_targets repeats {name!r}")
        if separator and name not in {"attention", "mlp"}:
            raise ValueError(f"H3 LoRA target {name!r} does not have numbered main blocks")
        if separator and not ranges.strip():
            raise ValueError(f"H3 LoRA target {name!r} has an empty block range")
        selected[name] = _parse_h3_block_ranges(ranges.strip()) if separator else None
    return selected


_ROLLOUT_PROBABILITY_DEFAULT = 0.5
_ROLLOUT_STEPS_DEFAULT = 2
_ROLLOUT_WINDOW_DEFAULT = 1
_ROLLOUT_INACTIVE_MODES = ("off", "teacher_velocity", "teacher_gap", "teacher_match")
_ROLLOUT_INACTIVE_WEIGHT_DEFAULT = 1.0
_ROLLOUT_INACTIVE_PROBABILITY_DEFAULT = 1.0
_TEACHER_MATCH_SIGMA_MAX_DEFAULT = 0.75
_TEACHER_MATCH_DC_WEIGHT_DEFAULT = 1.0
_TEACHER_MATCH_MAG_WEIGHT_DEFAULT = 1.0
_TEACHER_MATCH_PRESERVATION_WEIGHT_DEFAULT = 1.0
