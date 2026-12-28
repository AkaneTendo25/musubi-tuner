import json
import os
import re

STATE_MANIFEST_NAME = "state_manifest.json"
RESUME_METADATA_NAME = "resume_metadata.json"


def load_state_manifest(state_dir: str) -> dict | None:
    path = os.path.join(state_dir, STATE_MANIFEST_NAME)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(manifest, dict) or not manifest.get("complete"):
        return None
    return manifest


def is_complete_state_dir(state_dir: str, process_index: int | None = None) -> bool:
    """Return whether a directory contains a complete, resumable Accelerate state."""
    if not os.path.isdir(state_dir):
        return False
    # A failed overwrite can leave a valid old manifest beside new model weights
    # and old optimizer files. Dense saves retain this marker until all parts finish.
    if os.path.exists(os.path.join(state_dir, "h3_dense_state.incomplete")):
        return False

    try:
        names = os.listdir(state_dir)
    except OSError:
        return False

    manifest = load_state_manifest(state_dir)
    if manifest is None and os.path.lexists(os.path.join(state_dir, STATE_MANIFEST_NAME)):
        return False
    if manifest is not None:
        files = manifest.get("files")
        if not isinstance(files, list) or not all(
            isinstance(name, str) and os.path.isfile(os.path.join(state_dir, name)) for name in files
        ):
            return False

    has_model = any(
        name in {"model.safetensors", "pytorch_model.bin"} or re.match(r"model_\d+\.(safetensors|bin)$", name) for name in names
    )
    has_optimizer = any(name == "optimizer.bin" or re.match(r"optimizer_\d+\.bin$", name) for name in names)
    has_position = RESUME_METADATA_NAME in names or "scheduler.bin" in names
    if not (has_model and has_optimizer and has_position):
        return False
    if process_index is not None and f"random_states_{process_index}.pkl" not in names:
        return False
    return True
