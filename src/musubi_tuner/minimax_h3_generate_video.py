from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Sequence
from pathlib import Path

from musubi_tuner.minimax_h3.parsers import create_inference_parser as create_parser
from musubi_tuner.minimax_h3.one_frame import (
    parse_one_frame_options,
    target_slot_output_paths,
)
from musubi_tuner.minimax_h3.request import H3GenerationRequest, H3Guide, make_references
from musubi_tuner.minimax_h3.weights import inspect_checkpoint


def _parse_keyframe(entry: str) -> tuple[int, str]:
    index, separator, path = entry.partition(":")
    try:
        parsed_index = int(index.strip())
    except ValueError:
        parsed_index = None
    if not separator or not path or parsed_index is None:
        raise ValueError(f"--keyframe expects INDEX:PATH with an integer index, got {entry!r}")
    return parsed_index, path


def _parse_guides(image_entries: list[str], video_entries: list[str], audio_entries: list[str]) -> tuple[H3Guide, ...]:
    by_frame: dict[int, dict[str, Path]] = {}
    for kind, entries in (("image", image_entries), ("video", video_entries), ("audio", audio_entries)):
        for entry in entries:
            frame, path = _parse_keyframe(entry)
            if kind in by_frame.setdefault(frame, {}):
                raise ValueError(f"--guide_{kind} lists pixel frame {frame} twice")
            by_frame[frame][kind] = Path(path)
    return tuple(H3Guide(frame, **media) for frame, media in by_frame.items())


def request_from_args(args: argparse.Namespace) -> H3GenerationRequest:
    first_frame = args.first_frame
    last_frame = args.last_frame
    one_frame = args.frame_count == 1
    if args.one_frame is not None and not one_frame:
        raise ValueError("--one_frame placement options require --frame_count 1")
    if one_frame and args.h3_image_mode != "none":
        raise ValueError("--frame_count 1 cannot be combined with legacy --h3_image_mode")
    if args.h3_image_mode == "first":
        if not first_frame:
            raise ValueError("--h3_image_mode first requires --first_frame")
        if last_frame and last_frame != first_frame:
            raise ValueError("--h3_image_mode first does not accept a different --last_frame")
        last_frame = first_frame
    elif args.h3_image_mode == "first_last" and (not first_frame or not last_frame):
        raise ValueError("--h3_image_mode first_last requires --first_frame and --last_frame")
    if args.condition_image and (first_frame or last_frame):
        raise ValueError("--condition_image cannot be combined with --first_frame/--last_frame")
    target_index, control_indices = parse_one_frame_options(args.one_frame)
    target_indices = None
    if isinstance(target_index, tuple):
        target_indices, target_index = target_index, None
    if args.condition_image and not one_frame:
        raise ValueError("--condition_image requires --frame_count 1")
    references = make_references(
        first_frame=first_frame,
        last_frame=last_frame,
        keyframes=[_parse_keyframe(entry) for entry in args.keyframe],
        images=args.reference_image,
        videos=args.reference_video,
        audio=args.reference_audio,
    )
    return H3GenerationRequest(
        args.prompt,
        args.output,
        args.duration,
        args.ratio,
        args.seed,
        references,
        args.frame_count if args.frame_count is not None else (args.h3_image_frame_count if args.h3_image_mode != "none" else None),
        args.h3_select_frame,
        _parse_guides(args.guide_image, args.guide_video, args.guide_audio),
        tuple(Path(path) for path in args.condition_image),
        target_index if one_frame else None,
        control_indices if one_frame else None,
        target_indices if one_frame else None,
        getattr(args, "h3_target_noise_coupling", "independent"),
        getattr(args, "h3_reference_route", "dual"),
        reference_video_fps=args.reference_video_fps,
        reference_video_stride_rope=args.h3_reference_video_stride_rope,
    )


def expected_outputs(request: H3GenerationRequest) -> tuple[Path, ...]:
    """Files a finished request writes: one image per target slot, or the output itself."""
    if request.one_frame_target_indices is not None:
        return target_slot_output_paths(request.output, request.one_frame_target_indices)
    return (request.output,)


def _require_outputs(request: H3GenerationRequest) -> None:
    missing = [path for path in expected_outputs(request) if not path.is_file()]
    if missing:
        raise RuntimeError(f"H3 implementation returned without creating {', '.join(str(path) for path in missing)}")


def parse_prompt_line(line: str) -> dict[str, object]:
    """Parse upstream-compatible per-line ``--ci`` and ``--of`` controls."""
    parts = ["", *line[2:].split(" --")] if line.startswith("--") else line.split(" --")
    result: dict[str, object] = {}
    if parts[0].strip():
        result["prompt"] = parts[0].strip().replace("\\n", "\n")
    condition_images: list[str] = []
    references: list[str] = []
    names = {
        "i": "first_frame",
        "ei": "last_frame",
        "of": "one_frame",
        "o": "output",
        "d": "seed",
        "f": "frame_count",
        "w": "width",
        "h": "height",
        "s": "steps",
        "duration": "duration",
        "ratio": "ratio",
    }
    integer_options = {"d", "f", "w", "h", "s", "duration"}
    for part in parts[1:]:
        option, separator, value = part.strip().partition(" ")
        value = value.strip()
        if not separator or not value:
            raise ValueError(f"MiniMax H3 prompt-line --{option} requires a value")
        if option == "ci":
            condition_images.append(value)
        elif option == "ref":
            references.append(value)
        elif option in names:
            result[names[option]] = int(value) if option in integer_options else value
        else:
            raise ValueError(f"MiniMax H3 prompt line has unknown option --{option}")
    if condition_images:
        result["condition_image"] = condition_images
    if references:
        result["reference_image"] = references
    return result


def apply_prompt_overrides(args: argparse.Namespace, overrides: dict[str, object], index: int) -> argparse.Namespace:
    item = copy.deepcopy(args)
    for name, value in overrides.items():
        if name == "output":
            output = Path(value)
            value = output if output.is_absolute() else args.output / output
        setattr(item, name, value)
    if "output" not in overrides:
        suffix = ".png" if item.frame_count == 1 else ".mp4"
        item.output = args.output / f"{index:04d}{suffix}"
    return item


def create_generator(*args, **kwargs):
    from musubi_tuner.minimax_h3.backend import create_generator as factory

    return factory(*args, **kwargs)


def generator_from_args(args: argparse.Namespace, request: H3GenerationRequest):
    """Create one reusable H3 generator from validated CLI arguments."""
    from musubi_tuner.minimax_h3.ref_token_compress import RefVisualCompression

    compression = RefVisualCompression.from_args(args)
    return create_generator(
        **({"ref_compression": compression} if compression.enabled else {}),
        model=args.model,
        text_encoder=args.text_encoder,
        tokenizer=args.tokenizer,
        video_vae=args.vae,
        audio_vae=args.audio_vae,
        device=args.device,
        dtype=args.dtype,
        request=request,
        num_inference_steps=args.steps,
        sampler=args.sampler,
        base_schedule=args.base_schedule,
        video_shift=args.video_shift,
        audio_shift=args.audio_shift,
        sde_eta=args.sde_eta,
        res_c2=args.res_c2,
        height=args.height,
        width=args.width,
        fp8_scaled=args.fp8_base,
        int8_convrot=args.int8_convrot_base,
        text_encoder_quantization=args.text_encoder_quantization,
        text_encoder_blocks_to_stream=args.h3_text_encoder_blocks_to_stream,
        text_encoder_nvfp4_scaled_mm=args.h3_nvfp4_scaled_mm,
        blocks_to_swap=args.blocks_to_swap,
        block_swap_h2d_only=args.block_swap_h2d_only,
        block_swap_ring_size=args.block_swap_ring_size,
        block_swap_granularity=args.block_swap_granularity,
        use_pinned_memory_for_block_swap=args.use_pinned_memory_for_block_swap,
        lora_weights=tuple(args.lora_weight),
        lora_multipliers=tuple(args.lora_multiplier),
        learned_contexts=tuple(args.h3_learned_context),
        learned_context_multipliers=tuple(args.h3_learned_context_multiplier),
        learned_context_composition=args.h3_learned_context_composition,
        first_pass_scale=args.first_pass_scale,
        first_pass_steps=args.first_pass_steps,
        second_pass_strength=args.second_pass_strength,
        first_pass_lora=args.first_pass_lora,
        null_guidance_scale=args.h3_null_guidance_scale,
        latent_upscaler=args.latent_upscaler,
        latent_upscale_scale=args.latent_upscale_scale,
        compile_model=args.compile,
        compile_backend=args.compile_backend,
        compile_mode=args.compile_mode,
        compile_dynamic=args.compile_dynamic,
        compile_fullgraph=args.compile_fullgraph,
        compile_cache_size_limit=args.compile_cache_size_limit,
        compile_auto_cache_size_limit=args.compile_auto_cache_size_limit,
        compile_fallback_to_eager=args.compile_fallback_to_eager,
        inductor_config=tuple(args.inductor_config),
        fused_qk_norm_rope=args.h3_fused_qk_norm_rope,
        reference_image_short_edge=args.reference_image_short_edge,
        reference_image_size_mode=args.reference_image_size_mode,
        reference_image_max_pixels=args.reference_image_max_pixels,
        reference_video_short_edge=args.reference_video_short_edge,
        reference_video_max_pixels=args.reference_video_max_pixels,
        text_visual_max_pixels=args.h3_text_visual_max_pixels,
        text_visual_max_tokens=args.h3_text_visual_max_tokens,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = create_parser()
    args = parser.parse_args(argv)
    try:
        if args.fp8_base and args.int8_convrot_base:
            raise ValueError("--int8_convrot_base cannot be combined with --fp8_base")
        if args.from_file:
            if args.prompt:
                raise ValueError("--from_file cannot be combined with --prompt")
            args.output.mkdir(parents=True, exist_ok=True)
            lines = args.from_file.read_text(encoding="utf-8").splitlines()
            item_args = [
                apply_prompt_overrides(args, parse_prompt_line(line.strip()), index)
                for index, line in enumerate(lines)
                if line.strip() and not line.lstrip().startswith("#")
            ]
            if not item_args:
                raise ValueError("--from_file contains no prompt lines")
            requests = [request_from_args(item) for item in item_args]
            for request in requests:
                request.validate(check_files=True)
                request.output.parent.mkdir(parents=True, exist_ok=True)
            requirements = [("--text_encoder", args.text_encoder), ("--vae", args.vae)]
            if any(request.frame_count_override != 1 for request in requests):
                requirements.append(("--audio_vae", args.audio_vae))
            missing = [name for name, value in requirements if value is None]
            if missing:
                raise ValueError("native H3 generation requires " + ", ".join(missing))
            for item, request in zip(item_args, requests):
                generator = generator_from_args(item, request)
                generator.generate(request)
                _require_outputs(request)
            return
        if not args.prompt:
            raise ValueError("--prompt is required unless --from_file is used")
        request = request_from_args(args)
        request.validate(check_files=True)
        image_suffixes = {".png", ".jpg", ".jpeg", ".webp"}
        if args.output.suffix.lower() in image_suffixes and args.h3_image_mode == "none" and args.frame_count != 1:
            raise ValueError("image-file output requires --frame_count 1 or --h3_image_mode first/first_last")
        if args.h3_text_visual_max_pixels < 0:
            raise ValueError("--h3_text_visual_max_pixels must be non-negative")
        if args.h3_text_visual_max_tokens < 0:
            raise ValueError("--h3_text_visual_max_tokens must be non-negative")
        inventory = inspect_checkpoint(args.model)
        if args.inspect:
            print(json.dumps({"mode": request.mode, "checkpoint": inventory.to_dict()}, indent=2))
            return
        image_output = (args.h3_image_mode != "none" or args.frame_count == 1) and args.output.suffix.lower() in image_suffixes
        required = {
            "--text_encoder": args.text_encoder,
            "--vae": args.vae,
        }
        if not image_output:
            required["--audio_vae"] = args.audio_vae
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError("native H3 generation requires " + ", ".join(missing))
        request.output.parent.mkdir(parents=True, exist_ok=True)
        generator = generator_from_args(args, request)
        generator.generate(request)
        _require_outputs(request)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
