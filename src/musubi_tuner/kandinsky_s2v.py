"""Training contracts for the native Kandinsky S2V 1.0 source runtime.

Upstream source: kandinskylab/kandinsky-s2v, commit
904f984c77b3b6284b7b4546834d2964f540b077 (MIT). Imports the native model and
conditioning implementation directly.
"""

import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from musubi_tuner.networks.lora_kandinsky_s2v import create_arch_network_from_weights


UPSTREAM_COMMIT = "904f984c77b3b6284b7b4546834d2964f540b077"
CACHE_VERSION = "kandinsky-s2v-first-chunk-v1"
S2V_CONVROT_TARGET_LAYER_KEYS = (
    "visual_transformer_blocks.",
    "text_transformer_blocks.",
    "audio_transformer_blocks.",
)
S2V_CONVROT_EXCLUDE_LAYER_KEYS = ("modulation", "norm")
S2V_CONVROT_ALLOWED_GROUPSIZES = (256, 64)


def is_s2v_prequantized_checkpoint(path, *, disable_numpy_memmap=False):
    """Return True if the S2V safetensors checkpoint carries ComfyUI INT8 metadata."""
    from musubi_tuner.modules.convrot_int8_utils import has_comfy_quant_tensors

    return has_comfy_quant_tensors([str(path)], disable_numpy_memmap=disable_numpy_memmap)


def load_s2v_dit(
    cfg,
    device,
    attention_engine,
    *,
    convrot_int8=False,
    convrot_int8_bwd="bf16",
    quant_device="cuda",
    disable_numpy_memmap=False,
):
    """Load the native S2V DiT in BF16 or streamed ConvRot INT8."""
    from kandinsky_s2v.pipeline.factory import create_bare_dit

    if not convrot_int8 and is_s2v_prequantized_checkpoint(cfg.paths.dit, disable_numpy_memmap=disable_numpy_memmap):
        convrot_int8 = True
    if not convrot_int8:
        return create_bare_dit(cfg, device, attention_engine)

    if cfg.piflow.enabled:
        raise ValueError("ConvRot INT8 S2V loading supports base Lite/Pro velocity checkpoints, not distilled pi-Flow checkpoints")

    from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V
    from kandinsky_s2v.pipeline.factory import _materialize_meta_buffers
    from kandinsky_s2v.pipeline.weights import resolve
    from musubi_tuner.modules.convrot_int8_utils import ConvRotInt8Quantizer, apply_convrot_int8_monkey_patch
    from musubi_tuner.utils.lora_utils import load_safetensors_with_lora_and_fp8

    target_device = torch.device(device)
    calc_device = torch.device(quant_device)
    dit_kwargs = cfg.dit.model_dump()
    dit_kwargs["attention_engine"] = attention_engine

    with torch.device("meta"):
        dit = DiffusionTransformer3DS2V(**dit_kwargs)

    quantizer = ConvRotInt8Quantizer(
        target_layer_keys=list(S2V_CONVROT_TARGET_LAYER_KEYS),
        exclude_layer_keys=list(S2V_CONVROT_EXCLUDE_LAYER_KEYS),
        allowed_groupsizes=S2V_CONVROT_ALLOWED_GROUPSIZES,
        allow_unrotated=True,
    )
    state = load_safetensors_with_lora_and_fp8(
        model_files=[str(resolve(cfg.paths.dit))],
        lora_weights_list=None,
        lora_multipliers=None,
        fp8_optimization=False,
        calc_device=calc_device,
        move_to_device=target_device == calc_device,
        dit_weight_dtype=None,
        disable_numpy_memmap=disable_numpy_memmap,
        quantizer=quantizer,
    )
    apply_convrot_int8_monkey_patch(dit, state, bwd_mode=convrot_int8_bwd, groupsize_map=quantizer.module_groupsizes)
    dit.requires_grad_(False)
    for key, value in state.items():
        if key.endswith(".scale_weight") and value.dtype != torch.float32:
            value = value.float()
        if target_device.type != "cpu" and value.device != target_device:
            value = value.to(target_device)
        state[key] = value
    dit.load_state_dict(state, strict=True, assign=True)
    del state

    _materialize_meta_buffers(dit, torch.device("cpu"))
    if target_device.type != "cpu":
        dit = dit.to(target_device)
    return dit.eval()


def add_source_repo(repo):
    source = Path(repo).resolve() / "src"
    if not (source / "kandinsky_s2v/core/components/dit.py").is_file():
        raise ValueError("--s2v_repo must point to a native kandinskylab/kandinsky-s2v checkout")
    sys.path.insert(0, str(source))


def load_training_config(path):
    from kandinsky_s2v.pipeline.config import load_config

    cfg = load_config(path)
    if cfg.piflow.enabled:
        raise ValueError("S2V LoRA training supports base Lite/Pro velocity checkpoints, not distilled pi-Flow checkpoints")
    if cfg.generation.fps != 25:
        raise ValueError("S2V speech features require 25 fps")
    if cfg.generation.scheduler_scale <= 0:
        raise ValueError("S2V scheduler_scale must be positive")
    return cfg


def cache_signature(cfg):
    # A cache must not silently cross model widths, FramePack layouts or timelines.
    contract = {
        "dit": cfg.dit.model_dump(),
        "encoders": {key: getattr(cfg.paths, key) for key in ("vae", "qwen_omni", "clip")},
        "text": cfg.text.model_dump(),
        "fps": cfg.generation.fps,
        "latent_frames": cfg.generation.latent_frames,
        "scale_factor": cfg.generation.scale_factor,
    }
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def require_local_weights(cfg, keys):
    """Fail before upstream resolution could initiate an implicit network download."""
    for key in keys:
        value = getattr(cfg.paths, key)
        if not Path(value).exists():
            raise FileNotFoundError(f"S2V {key} must be an existing local model path: {value}")


def validate_encoder_runtime():
    """Check the pinned embedder's root-Thinker API without allocating a model.

    Its audio hook expects the pre-refactor graph whose prefix is ``thinker``.
    Newer wrappers move the tower beneath ``model``; accepting them requires a
    separately validated embedder integration, not an attribute alias here.
    """
    import transformers

    thinker_class = transformers.Qwen2_5OmniThinkerForConditionalGeneration
    prefix = getattr(thinker_class, "base_model_prefix", None)
    if prefix != "thinker":
        version = getattr(transformers, "__version__", "unknown")
        raise RuntimeError(
            f"Native S2V encoder API is incompatible with Transformers {version}: "
            f"Thinker base_model_prefix={prefix!r}, expected 'thinker' for the root audio_tower hook. "
            "Transformers 5.22.1 uses the incompatible nested wrapper. "
            "Use Transformers 5.14.1 in an isolated S2V environment."
        )


def validate_cached_example(example, cfg):
    d = cfg.dit
    latent = example["latents"]
    if latent.ndim != 4 or latent.shape[0] != cfg.generation.latent_frames or latent.shape[-1] != d.in_visual_dim:
        raise ValueError("S2V cache has an invalid video latent shape")
    if example["reference"].shape != (1, *latent.shape[1:]):
        raise ValueError("S2V reference latent must contain one frame at the video resolution")
    allowed = {(height // 8, width // 8) for height, width in cfg.generation.allowed_resolutions}
    if tuple(latent.shape[1:3]) not in allowed or any(size % patch for size, patch in zip(latent.shape[:3], d.patch_size)):
        raise ValueError("S2V latent spatial shape must match a configured bucket and whole patches")
    for key, width in (("text", d.in_text_dim), ("audio", d.in_audio_dim), ("pooled", d.in_text_dim2)):
        value = example[key]
        if value.ndim != 2 or value.shape[-1] != width or value.shape[0] < 1:
            raise ValueError(f"Invalid S2V {key} conditioning shape")
    if example["pooled"].shape[0] != 1 or example["audio"].shape[0] != (latent.shape[0] - 1) * 4 + 1:
        raise ValueError("S2V requires one pooled text vector and one audio token per pixel frame")
    for key, value in example.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite values in S2V cache tensor {key}")


class CachedS2VDataset(torch.utils.data.Dataset):
    def __init__(self, directory, cfg):
        self.files = sorted(Path(directory).glob("*.safetensors"))
        if not self.files:
            raise ValueError("No S2V cache files found")
        self.cfg = cfg
        fingerprint = hashlib.sha256()
        signature = cache_signature(cfg)
        for path in self.files:
            with safe_open(path, framework="pt") as handle:
                meta = handle.metadata() or {}
            if meta.get("format") != CACHE_VERSION or meta.get("signature") != signature:
                raise ValueError(f"Incompatible S2V cache: {path}; recache with the training config")
            validate_cached_example(load_file(str(path)), cfg)
            fingerprint.update(path.name.encode())
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    fingerprint.update(chunk)
        self.fingerprint = fingerprint.hexdigest()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        return load_file(str(self.files[index]))


def flow_training_pair(clean, noise, uniform, shift):
    if shift <= 0:
        raise ValueError("scheduler_scale must be positive")
    sigma = shift * uniform / (1 + (shift - 1) * uniform)
    return clean * (1 - sigma) + noise * sigma, noise - clean, sigma


def conditioned_forward(dit, noisy, sigma, example, cfg):
    from kandinsky_s2v.core.algo.denoise_loop import ChunkContext, TextContext, dit_forward
    from kandinsky_s2v.core.algo.prepare_latents import init_memory
    from kandinsky_s2v.core.algo.prepare_ropes import (
        audio_rope_pos,
        memory_rope_pos,
        ref_rope_pos,
        text_rope_pos,
        visual_rope_pos,
    )

    d = cfg.dit
    frames, height, width, channels = noisy.shape
    coefs = (d.patch_proj1x_coef, d.patch_proj2x_coef, d.patch_proj4x_coef)
    memory = init_memory(d.frame_buckets, coefs, d.patch_size, height, width, channels, noisy.device)
    memory = [value.to(noisy.dtype) for value in memory]
    context = ChunkContext(
        ref=example["reference"],
        memory=memory,
        audio_embeds=example["audio"],
        visual_rope_pos=visual_rope_pos(frames, height, width, d.patch_size, noisy.device),
        ref_rope_pos=ref_rope_pos(d.index_rope_ref_image, height, width, d.patch_size, noisy.device),
        memory_rope_pos=memory_rope_pos(memory, d.frame_buckets, coefs, d.patch_size, noisy.device),
        audio_rope_pos=audio_rope_pos(example["audio"].shape[0], frames, noisy.device),
        duration=frames,
        scale_factor=cfg.generation.scale_factor,
    )
    text = TextContext(example["text"], example["pooled"], text_rope_pos(example["text"].shape[0], noisy.device))
    return dit_forward(dit, noisy, sigma.reshape(1), context, text)


def apply_lora(dit, path, multiplier=1.0, device=None):
    """Attach a saved Musubi adapter to an upstream pipeline's native ``dit``.

    Keep the returned network alive for inference. Call before compiling the DiT.
    For module-offloaded pipelines, pass ``device=pipe.device``: the adapter is
    separate from the frozen DiT and stays on the execution device.
    """
    state = load_file(str(path))
    network = create_arch_network_from_weights(multiplier, state, unet=dit, for_inference=True)
    network.apply_to([], dit, apply_text_encoder=False)
    network.load_state_dict(state, strict=True)
    parameter = next(dit.parameters())
    network.to(device=parameter.device if device is None else device, dtype=torch.bfloat16).eval()
    return network
