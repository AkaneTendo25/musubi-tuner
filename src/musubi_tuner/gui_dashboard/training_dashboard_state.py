from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Optional

from musubi_tuner.gui_dashboard.cli_defaults import get_ltx2_training_output_dir_default
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.utils.state_files import is_complete_state_dir


def _get_training_section(config: ProjectConfig, process_type: str = "training"):
    if process_type == "full_finetune":
        return config.h3_full_finetune if config.full_finetune.backend == "minimax_h3" else config.full_finetune
    return config.training


def get_training_run_dir(config: ProjectConfig, process_type: str = "training") -> Optional[Path]:
    if not config.project_dir:
        return None

    section = _get_training_section(config, process_type)
    output_dir = section.output_dir or get_ltx2_training_output_dir_default()
    run_dir = Path(output_dir)
    if not run_dir.is_absolute():
        run_dir = Path(config.project_dir) / run_dir
    return run_dir


def get_latest_local_autoresume_state(config: ProjectConfig, process_type: str = "training") -> Optional[Path]:
    run_dir = get_training_run_dir(config, process_type)
    if run_dir is None or not run_dir.is_dir():
        return None

    try:
        state_paths = list(run_dir.iterdir())
    except OSError:
        return None

    latest_path: Optional[Path] = None
    latest_mtime = -1.0
    for path in state_paths:
        try:
            if path.name.endswith("-state") and is_complete_state_dir(str(path)):
                mtime = path.stat().st_mtime
                if mtime > latest_mtime:
                    latest_path = path
                    latest_mtime = mtime
        except OSError:
            continue
    return latest_path


def has_local_autoresume_state(config: ProjectConfig, process_type: str = "training") -> bool:
    return get_latest_local_autoresume_state(config, process_type) is not None


def training_is_resume(config: ProjectConfig, process_type: str = "training") -> bool:
    t = _get_training_section(config, process_type)
    if t.resume or t.resume_from_huggingface:
        return True
    return bool(t.autoresume and has_local_autoresume_state(config, process_type))


def clear_training_dashboard_files(config: ProjectConfig, *, keep_history: bool = False, process_type: str = "training") -> None:
    run_dir = get_training_run_dir(config, process_type)
    if run_dir is None:
        return

    dashboard_dir = run_dir / "dashboard"
    filenames = ("status.json",) if keep_history else ("metrics.parquet", "status.json", "events.json")
    for filename in filenames:
        path = dashboard_dir / filename
        try:
            if path.exists():
                os.remove(path)
        except OSError:
            pass


def write_training_launch_status(config: ProjectConfig, process_type: str = "training") -> None:
    run_dir = get_training_run_dir(config, process_type)
    if run_dir is None:
        return

    section = _get_training_section(config, process_type)
    dashboard_dir = run_dir / "dashboard"
    status_path = dashboard_dir / "status.json"
    try:
        dashboard_dir.mkdir(parents=True, exist_ok=True)
        status_path.write_text(
            json.dumps(
                {
                    "status": "launching",
                    "step": 0,
                    "max_steps": int(section.max_train_steps or 0),
                    "epoch": 0,
                    "max_epochs": 0,
                    "elapsed_sec": 0.0,
                    "speed_steps_per_sec": 0.0,
                    "time": time.time(),
                }
            ),
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError):
        pass
