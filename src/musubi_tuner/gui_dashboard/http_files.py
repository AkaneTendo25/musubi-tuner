"""Shared dashboard HTTP file handling and bind policy."""

import logging
import os
import re
from ipaddress import ip_address
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote

from fastapi import HTTPException
from fastapi.responses import FileResponse

NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


def warn_external_bind(host: str) -> None:
    if host.lower() == "localhost":
        return
    try:
        if ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    logging.getLogger(__name__).warning(
        "Binding dashboard to %s may allow unauthenticated LAN access to the filesystem and process execution.", host
    )


def checked_path(directory: str | Path, path: str) -> Path:
    # ASGI has already decoded the URL once. Reject residual encoded traversal too.
    for value in (path, unquote(path)):
        if PureWindowsPath(value).anchor or ":" in value or "\\" in value or ".." in value.split("/") or "\x00" in value:
            raise HTTPException(404)
    try:
        root = Path(directory).resolve()
        target = (root / path).resolve()
        target.relative_to(root)
        return target
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(404) from exc


def frontend_response(directory: str, target: Path) -> FileResponse:
    if not target.is_file():
        target = checked_path(directory, "index.html")
    if not target.is_file():
        raise HTTPException(404)
    return FileResponse(target, headers=NO_CACHE_HEADERS)


# Matches save_path produced by ltx2_sampling.py:
#   {output_name?}_{numsuffix}_{prompt_idx:02d}_{ts(14)}{_seed?}.{ext}
# where numsuffix is "e######" (epoch) or "######" (step).
_SAMPLE_RE = re.compile(r"^(?P<prefix>.+?_)?(?P<step_kind>e?\d+)_(?P<prompt>\d{2})_(?P<ts>\d{14})(?:_(?P<seed>\d+))?$")
# Per-prompt IC-LoRA / I2V source files copied by ltx2_sampling._publish_sample_sources.
_SOURCE_RE = re.compile(r"^_source_p(?P<prompt>\d{2})_(?P<kind>i2v|v2v|refaudio)$")
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def samples_index(sample_dir: str) -> dict:
    if not os.path.isdir(sample_dir):
        return {"samples": []}
    groups: dict[tuple, dict] = {}
    sources_by_prompt: dict[int, dict] = {}
    try:
        entries = os.listdir(sample_dir)
    except OSError:
        return {"samples": []}
    for name in sorted(entries):
        full = os.path.join(sample_dir, name)
        if not os.path.isfile(full):
            continue
        stem, ext = os.path.splitext(name)
        ext = ext.lower()
        src_match = _SOURCE_RE.match(stem)
        if src_match:
            prompt_idx = int(src_match.group("prompt"))
            src_kind = src_match.group("kind")
            if ext in _IMAGE_EXTS:
                media = "image"
            elif ext in _VIDEO_EXTS:
                media = "video"
            elif ext in _AUDIO_EXTS:
                media = "audio"
            else:
                continue
            sources_by_prompt.setdefault(prompt_idx, {})[src_kind] = {
                "url": f"/data/samples/{name}",
                "media": media,
            }
            continue
        if ext not in (".mp4", ".wav", ".png", ".jpg", ".jpeg", ".webp"):
            continue
        kind = ext.lstrip(".")
        if ext == ".mp4" and stem.endswith("_av"):
            stem = stem[:-3]
            kind = "av"
        m = _SAMPLE_RE.match(stem)
        if not m:
            continue
        step_kind = m.group("step_kind")
        try:
            step = int(step_kind.lstrip("e"))
        except ValueError:
            continue
        prompt_idx = int(m.group("prompt"))
        ts = m.group("ts")
        key = (m.group("prefix") or "", step_kind.startswith("e"), step, prompt_idx, ts, m.group("seed") or "")
        entry = groups.setdefault(
            key,
            {
                "step": step,
                "prompt_idx": prompt_idx,
                "is_epoch": step_kind.startswith("e"),
                "ts": ts,
                "files": {},
            },
        )
        entry["files"][kind] = f"/data/samples/{name}"
    items = []
    for entry in groups.values():
        files = entry["files"]
        video_url = files.get("av") or files.get("mp4")
        image_url = files.get("png") or files.get("jpg") or files.get("jpeg") or files.get("webp")
        audio_url = files.get("wav")
        if video_url is not None:
            kind = "video"
            url = video_url
            has_audio = "av" in files or audio_url is not None
        elif image_url is not None:
            kind = "image"
            url = image_url
            has_audio = audio_url is not None
        elif audio_url is not None:
            kind = "audio"
            url = audio_url
            has_audio = True
        else:
            continue
        items.append(
            {
                "step": entry["step"],
                "prompt_idx": entry["prompt_idx"],
                "is_epoch": entry["is_epoch"],
                "ts": entry["ts"],
                "kind": kind,
                "url": url,
                "audio_url": audio_url,
                "has_audio": has_audio,
                "sources": sources_by_prompt.get(entry["prompt_idx"], {}),
            }
        )
    items.sort(key=lambda i: (-i["step"], i["prompt_idx"]))
    return {"samples": items}
