"""Lightweight runtime fallback telemetry for MiniMax H3 fused kernels."""

from __future__ import annotations

import logging
import os
import threading

import torch

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_COUNTS: dict[tuple[str, str], int] = {}
_WARNED: set[tuple[str, str]] = set()


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    fn = getattr(compiler, "is_compiling", None)
    return bool(fn()) if fn is not None else False


def _warn_enabled() -> bool:
    return os.environ.get("MUSUBI_TUNER_H3_PERF_WARN", "").strip().lower() in ("1", "true", "yes", "on")


def record_fallback(op: str, reason: str, *, unexpected: bool = False) -> None:
    """Record a fused-kernel fallback without impacting fast paths or Dynamo traces."""
    if _is_compiling():
        return
    key = (op, reason)
    should_warn = False
    with _LOCK:
        _COUNTS[key] = _COUNTS.get(key, 0) + 1
        if unexpected and _warn_enabled() and key not in _WARNED:
            _WARNED.add(key)
            should_warn = True
    if should_warn:
        logger.warning("[h3:perf] %s fell back to reference path (%s)", op, reason)


def get_fallback_counts() -> dict[tuple[str, str], int]:
    """Return a snapshot of ``{(op, reason): count}``."""
    with _LOCK:
        return dict(_COUNTS)


def reset_fallback_counts() -> None:
    """Clear recorded fallback counts and warn-once state."""
    with _LOCK:
        _COUNTS.clear()
        _WARNED.clear()


def format_fallback_summary() -> str:
    """Format recorded fallback counts as a compact deterministic string."""
    snapshot = get_fallback_counts()
    if not snapshot:
        return "none"
    return " ".join(f"{op}:{reason}={count}" for (op, reason), count in sorted(snapshot.items()))
