from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Optional


SUPPORTED_GROUP_LR_SCHEDULERS = {
    "constant",
    "constant_with_warmup",
    "linear",
    "cosine",
    "cosine_with_restarts",
    "polynomial",
}


def parse_group_lr_warmup_args(raw_args: list[str] | None) -> dict[str, int]:
    """Parse ``pattern=warmup_steps`` CLI entries."""
    if not raw_args:
        return {}

    warmups: dict[str, int] = {}
    for entry in raw_args:
        if "=" not in entry:
            raise ValueError(f"Invalid --lr_group_warmup_args entry (expected pattern=steps): {entry}")
        pattern, steps = entry.split("=", 1)
        pattern = pattern.strip()
        if not pattern:
            raise ValueError("--lr_group_warmup_args patterns must not be empty")
        re.compile(pattern)
        warmup_steps = int(steps)
        if warmup_steps < 0:
            raise ValueError(f"--lr_group_warmup_args warmup steps must be >= 0: {entry}")
        warmups[pattern] = warmup_steps
    return warmups


@dataclass(frozen=True)
class GroupLRScheduleRule:
    pattern: str
    scheduler: str
    warmup_steps: Optional[int] = None
    stable_steps: int = 0
    decay_steps: Optional[int] = None
    min_lr_ratio: float = 0.0
    num_cycles: float = 0.5
    power: float = 1.0


def parse_group_lr_scheduler_args(raw_args: list[str] | None) -> list[GroupLRScheduleRule]:
    """Parse ordered ``pattern=scheduler=...,key=value`` group schedule rules."""
    if not raw_args:
        return []

    rules: list[GroupLRScheduleRule] = []
    seen_patterns: set[str] = set()
    allowed_keys = {
        "scheduler",
        "warmup_steps",
        "stable_steps",
        "decay_steps",
        "min_lr_ratio",
        "num_cycles",
        "power",
    }
    for entry in raw_args:
        if "=" not in entry:
            raise ValueError(f"Invalid --lr_group_scheduler_args entry (expected pattern=scheduler=...,key=value): {entry}")
        pattern, raw_config = entry.split("=", 1)
        pattern = pattern.strip()
        if not pattern:
            raise ValueError("--lr_group_scheduler_args patterns must not be empty")
        if pattern in seen_patterns:
            raise ValueError(f"Duplicate --lr_group_scheduler_args pattern: {pattern}")
        re.compile(pattern)
        seen_patterns.add(pattern)

        values: dict[str, str] = {}
        for item in raw_config.split(","):
            if "=" not in item:
                raise ValueError(f"Invalid --lr_group_scheduler_args setting (expected key=value in {entry!r}): {item}")
            key, value = item.split("=", 1)
            key = key.strip()
            value = value.strip()
            if key not in allowed_keys:
                raise ValueError(f"Unknown --lr_group_scheduler_args key {key!r}; expected one of {sorted(allowed_keys)}")
            if key in values:
                raise ValueError(f"Duplicate --lr_group_scheduler_args key {key!r} in: {entry}")
            values[key] = value

        scheduler = values.get("scheduler", "").lower()
        if scheduler not in SUPPORTED_GROUP_LR_SCHEDULERS:
            raise ValueError(f"Group scheduler must be one of {sorted(SUPPORTED_GROUP_LR_SCHEDULERS)}; got {scheduler!r}")

        warmup_steps = int(values["warmup_steps"]) if "warmup_steps" in values else None
        stable_steps = int(values.get("stable_steps", 0))
        decay_steps = int(values["decay_steps"]) if "decay_steps" in values else None
        min_lr_ratio = float(values.get("min_lr_ratio", 0.0))
        num_cycles = float(values.get("num_cycles", 0.5))
        power = float(values.get("power", 1.0))
        if warmup_steps is not None and warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0 in: {entry}")
        if stable_steps < 0:
            raise ValueError(f"stable_steps must be >= 0 in: {entry}")
        if decay_steps is not None and decay_steps <= 0:
            raise ValueError(f"decay_steps must be > 0 in: {entry}")
        if not math.isfinite(min_lr_ratio) or not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError(f"min_lr_ratio must be finite and within [0, 1] in: {entry}")
        if not math.isfinite(num_cycles) or num_cycles <= 0.0:
            raise ValueError(f"num_cycles must be finite and > 0 in: {entry}")
        if not math.isfinite(power) or power <= 0.0:
            raise ValueError(f"power must be finite and > 0 in: {entry}")

        rules.append(
            GroupLRScheduleRule(
                pattern=pattern,
                scheduler=scheduler,
                warmup_steps=warmup_steps,
                stable_steps=stable_steps,
                decay_steps=decay_steps,
                min_lr_ratio=min_lr_ratio,
                num_cycles=num_cycles,
                power=power,
            )
        )
    return rules
