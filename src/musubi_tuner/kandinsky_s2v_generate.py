"""Offline native S2V generation with frozen H2D block streaming.

The upstream sampler, CFG, conditioning and VAE path are used unchanged. Only
the DiT stage is replaced: never move the complete Pro transformer to CUDA.
"""

import argparse
from contextlib import contextmanager
import functools
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import types

import torch

from musubi_tuner.kandinsky_s2v import (
    add_source_repo,
    apply_lora,
    is_s2v_prequantized_checkpoint,
    load_s2v_dit,
    load_training_config,
    validate_encoder_runtime,
)
from musubi_tuner.kandinsky_s2v_training import block_swap_groups, configure_pinned_allocator_rounding
from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig, create_offloader


class StreamingDiTStage:
    """Own one denoising stage, including every conditional/unconditional call.

    Offloaders are rebuilt at each stage after restoring their CPU masters.
    This releases the ring before VAE decode and avoids stale GPU aliases.
    """

    def __init__(self, dit, device, blocks_to_swap, ring_size=2, pinned=False):
        self.dit = dit
        self.device = torch.device(device)
        self.groups = block_swap_groups(dit.visual_transformer_blocks, blocks_to_swap)
        self.config = BlockSwapConfig(
            self.device, supports_backward=False, use_pinned_memory=pinned, h2d_only=True, ring_size=ring_size
        )
        if blocks_to_swap < 1 or ring_size < 1:
            raise ValueError("blocks_to_swap and block_swap_ring_size must be positive")
        if self.device.type != "cuda":
            raise ValueError("S2V block streaming requires CUDA")
        dit.requires_grad_(False)
        if pinned:
            configure_pinned_allocator_rounding()
        self.active = False

    @contextmanager
    def staged(self):
        if self.active:
            raise RuntimeError("S2V DiT stage is already active")
        self.active = True
        offloaders, originals = [], []
        dit = self.dit
        try:
            # Move only the nonvisual modules; the offloader owns visual blocks.
            visual = dit.visual_transformer_blocks
            dit.visual_transformer_blocks = torch.nn.ModuleList()
            try:
                dit.to(self.device)
            finally:
                dit.visual_transformer_blocks = visual
            managed = {id(block) for group, _ in self.groups for _, block in group}
            for block in visual:
                if id(block) not in managed:
                    block.to(self.device)
            for group, count in self.groups:
                blocks = [block for _, block in group]
                offloader = create_offloader("kandinsky_s2v", blocks, len(blocks), count, self.config)
                offloaders.append((blocks, offloader))
                for rank, block in enumerate(blocks):
                    original = block.forward
                    originals.append((block, original))

                    def wrap(original, offloader, blocks, rank):
                        @functools.wraps(original)
                        def forward(*args, **kwargs):
                            offloader.wait_for_block(rank)
                            result = original(*args, **kwargs)
                            offloader.submit_move_blocks_forward(blocks, rank)
                            return result

                        return forward

                    block.forward = wrap(original, offloader, blocks, rank)

            # Prepare once per stage; forward_only ring offloaders wrap around
            # asynchronously across CFG branches and denoising steps without per-forward sync.
            for blocks, offloader in offloaders:
                offloader.prepare_block_devices_before_forward(blocks)
            yield
        finally:
            # Join worker copies before releasing ring storage, including errors.
            try:
                for _, offloader in offloaders:
                    offloader.copier.sync()
                torch.cuda.synchronize(self.device)
                for _, offloader in offloaders:
                    for index, master in offloader.cpu_master.items():
                        offloader._bind(index, master)
            finally:
                for block, original in originals:
                    block.forward = original
                try:
                    for _, offloader in offloaders:
                        pool = getattr(offloader.copier, "_pool", None)
                        if pool is not None:
                            pool.shutdown(wait=True)
                finally:
                    try:
                        dit.to("cpu")
                    finally:
                        offloaders.clear()
                        self.active = False
                        torch.cuda.empty_cache()


class _LazyDiTSentinel:
    """Placeholder for pipe.dit until the embedder stage finishes and frees RAM."""


def _release_cpu_and_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def install_streaming_stage(
    pipe,
    blocks_to_swap,
    ring_size=2,
    pinned=False,
    *,
    release_embedder=False,
    dit_loader=None,
    release_dit_after_stage=False,
):
    """Replace DiT staging only; preserve native encoder/VAE stage behavior.

    When ``release_embedder`` is True, ``pipe.embedder`` is dropped immediately
    after its encoding stage completes so Qwen2.5-Omni (~21 GB) and the S2V Pro
    DiT (~43 GB BF16 / ~21.5 GB ConvRot INT8) never overlap in host RAM.
    When ``dit_loader`` is supplied, the DiT (and optional LoRA) are loaded
    lazily when the denoising stage starts.
    """
    if not pipe.offload or pipe.cfg.compile.strategy != "none":
        raise ValueError("Streaming requires module offload and compile.strategy: none")
    if pipe.sequence_parallel is not None:
        raise ValueError("S2V streaming inference supports one CUDA process")
    dit_sentinel = pipe.dit if dit_loader is not None else None
    controller = None if dit_loader is not None else StreamingDiTStage(pipe.dit, pipe.device, blocks_to_swap, ring_size, pinned)
    native_stage = pipe._staged

    @contextmanager
    def staged(self, *modules):
        nonlocal controller
        is_dit_stage = any(
            (module is self.dit and self.dit is not None) or (dit_sentinel is not None and module is dit_sentinel)
            for module in modules
        )
        if is_dit_stage:
            if len(modules) != 1:
                raise ValueError("The streaming DiT must have its own stage")
            if release_embedder and getattr(self, "embedder", None) is not None:
                self.embedder = None
                _release_cpu_and_cuda()
            if dit_loader is not None and self.dit is dit_sentinel:
                self.dit = dit_loader()
                controller = StreamingDiTStage(self.dit, self.device, blocks_to_swap, ring_size, pinned)
            try:
                with controller.staged():
                    yield
            finally:
                if release_dit_after_stage:
                    self.dit = None
                    controller = None
                    _release_cpu_and_cuda()
        else:
            is_embedder_stage = release_embedder and any(
                module is self.embedder and self.embedder is not None for module in modules
            )
            try:
                with native_stage(*modules):
                    yield
            finally:
                if is_embedder_stage:
                    self.embedder = None
                    _release_cpu_and_cuda()

    pipe._staged = types.MethodType(staged, pipe)
    return controller


def offline_config(cfg, vae_tiling=False):
    """Reject unresolved Hub identifiers before any native loader is called."""
    paths = {}
    for key in ("dit", "vae", "qwen_omni", "clip"):
        path = Path(getattr(cfg.paths, key)).expanduser().resolve()
        if not (path.is_file() if key == "dit" else path.is_dir()):
            raise FileNotFoundError(f"S2V offline generation requires a local {key} asset: {path}")
        paths[key] = str(path)
    return cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(update=paths),
            "offload": cfg.offload.model_copy(update={"strategy": "module", "vae_tiling": vae_tiling}),
            "compile": cfg.compile.model_copy(update={"strategy": "none"}),
        }
    )


def setup_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2v_repo", required=True)
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--dit")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--negative_prompt")
    parser.add_argument("--network_weights")
    parser.add_argument("--multiplier", type=float, default=1.0)
    parser.add_argument("--blocks_to_swap", type=int, required=True)
    parser.add_argument("--block_swap_ring_size", type=int, default=2)
    parser.add_argument("--use_pinned_memory_for_block_swap", action="store_true")
    parser.add_argument(
        "--convrot_int8", action="store_true", help="Stream and quantize frozen S2V DiT Linear weights to ConvRot INT8"
    )
    parser.add_argument("--disable_numpy_memmap", action="store_true")
    parser.add_argument("--vae_tiling", action="store_true")
    parser.add_argument("--num_steps", type=int)
    parser.add_argument("--guidance_weight", type=float)
    parser.add_argument("--scheduler_scale", type=float)
    parser.add_argument("--seed", type=int)
    return parser


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_first_chunk_audio(cfg, audio):
    from kandinsky_s2v.core.algo.audio_io import audio_duration, chunk_duration_sec

    expected = chunk_duration_sec(cfg.generation.latent_frames, cfg.generation.fps)
    if abs(audio_duration(audio) - expected) > 1e-6:
        raise ValueError(f"First-chunk generation requires exactly {expected:g} seconds of audio")


@torch.inference_mode()
def main(argv=None):
    args = setup_parser().parse_args(argv)
    if args.blocks_to_swap and args.use_pinned_memory_for_block_swap:
        configure_pinned_allocator_rounding()
    # Set before importing native loaders/transformers/huggingface_hub.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    add_source_repo(args.s2v_repo)
    cfg = load_training_config(args.model_config)
    if args.dit:
        cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"dit": args.dit})})
    cfg = offline_config(cfg, args.vae_tiling)
    validate_encoder_runtime()
    for value in (args.audio, args.image, args.network_weights):
        if value is not None and not Path(value).is_file():
            raise FileNotFoundError(value)
    if Path(args.output).exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    receipt_path = Path(str(args.output) + ".json")
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("S2V streaming inference requires one CUDA process")
    # Validate before allocating encoders. Exact tracks also avoid the native
    # temporary silence-padding file and its implicit global-temp cleanup.
    validate_first_chunk_audio(cfg, args.audio)
    if args.blocks_to_swap < 1 or args.block_swap_ring_size < 1:
        raise ValueError("blocks_to_swap and block_swap_ring_size must be positive")
    capacity = sum(
        max(0, count - 2)
        for count in (len(cfg.dit.audio_inject_layers), cfg.dit.num_visual_blocks - len(cfg.dit.audio_inject_layers))
    )
    if args.blocks_to_swap > capacity:
        raise ValueError(f"blocks_to_swap exceeds S2V capacity {capacity}")
    if not torch.cuda.is_available():
        raise ValueError("S2V generation requires CUDA")
    if not args.convrot_int8 and is_s2v_prequantized_checkpoint(cfg.paths.dit, disable_numpy_memmap=args.disable_numpy_memmap):
        args.convrot_int8 = True
    from kandinsky_s2v.core.components.omni_embedder import S2VTextAudioEmbedder
    from kandinsky_s2v.pipeline.factory import build_vae
    from kandinsky_s2v.pipeline.pipeline import KandinskyS2VPipeline
    from kandinsky_s2v.pipeline.weights import resolve

    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    load_device = torch.device("cpu")
    pipe = KandinskyS2VPipeline(
        cfg=cfg,
        dit=_LazyDiTSentinel(),
        vae=build_vae(resolve(cfg.paths.vae), load_device, tiling=cfg.offload.vae_tiling),
        embedder=S2VTextAudioEmbedder(
            resolve(cfg.paths.qwen_omni),
            resolve(cfg.paths.clip),
            device=load_device,
            clip_max_length=cfg.text.clip_max_length,
        ),
        device=device,
        sequence_parallel=None,
    )
    adapter_holder = [None]

    def _load_dit():
        dit = load_s2v_dit(
            cfg,
            load_device,
            "sdpa",
            convrot_int8=args.convrot_int8,
            quant_device=device,
            disable_numpy_memmap=args.disable_numpy_memmap,
        )
        dit.sequence_parallel = None
        if args.network_weights:
            # Keep the adapter alive; its parameters remain on the execution GPU.
            adapter_holder[0] = apply_lora(dit, args.network_weights, args.multiplier, device=pipe.device)
        return dit

    install_streaming_stage(
        pipe,
        args.blocks_to_swap,
        args.block_swap_ring_size,
        args.use_pinned_memory_for_block_swap,
        release_embedder=True,
        dit_loader=_load_dit,
        release_dit_after_stage=True,
    )
    pipe(
        audio=args.audio,
        image=args.image,
        text=args.prompt,
        negative_text=args.negative_prompt,
        num_steps=args.num_steps,
        guidance_weight=args.guidance_weight,
        scheduler_scale=args.scheduler_scale,
        seed=args.seed,
        chunks=1,
        save_path=args.output,
        show_progress=True,
    )
    adapter = adapter_holder[0]
    torch.cuda.synchronize()
    native_root = Path(args.s2v_repo) / "src/kandinsky_s2v"
    receipt = dict(
        config=cfg.model_dump(mode="json"),
        arguments=vars(args),
        config_sha256=file_sha256(args.model_config),
        inputs={
            key: file_sha256(value)
            for key, value in (("audio", args.audio), ("image", args.image), ("adapter", args.network_weights))
            if value
        },
        source_sha256={
            name: file_sha256(native_root / name)
            for name in ("pipeline/pipeline.py", "core/algo/denoise_loop.py", "core/components/dit.py")
        },
        seconds=time.monotonic() - started,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    return adapter


if __name__ == "__main__":
    main()
