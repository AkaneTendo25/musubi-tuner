"""Cache paired, one-chunk speech videos for native Kandinsky S2V LoRA."""

import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file

from musubi_tuner.kandinsky_s2v import (
    CACHE_VERSION,
    UPSTREAM_COMMIT,
    add_source_repo,
    cache_signature,
    load_training_config,
    require_local_weights,
    validate_encoder_runtime,
    validate_cached_example,
)


def read_manifest(path):
    path = Path(path).resolve()
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("video", "audio", "image"):
            if key not in row:
                raise ValueError(f"Manifest line {number} requires {key}")
            row[key] = str((path.parent / row[key]).resolve())
            if not Path(row[key]).is_file():
                raise FileNotFoundError(row[key])
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"Manifest line {number} requires a nonempty prompt")
        rows.append(row)
    if not rows:
        raise ValueError("Empty S2V manifest")
    return rows


def read_video(path, cfg, resolution):
    import av
    from kandinsky_s2v.core.algo.prepare_latents import crop_and_resize
    from torchvision.transforms.functional import to_tensor

    expected = (cfg.generation.latent_frames - 1) * 4 + 1
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate is None or abs(float(stream.average_rate) - cfg.generation.fps) > 0.01:
            raise ValueError(f"{path}: prepare a constant 25 fps clip before caching")
        for index, frame in enumerate(container.decode(stream)):
            if index >= expected:
                raise ValueError(f"{path}: expected exactly {expected} frames; split long videos into separate clips")
            if frame.time is None:
                raise ValueError(f"{path}: video frames require timestamps")
            if index == 0:
                start_time = frame.time
            if abs(frame.time - start_time - index / cfg.generation.fps) > 0.5 / cfg.generation.fps:
                raise ValueError(f"{path}: variable-rate or discontinuous video timestamps; prepare constant 25 fps")
            image = crop_and_resize(frame.to_image().convert("RGB"), *resolution)
            frames.append(to_tensor(image))
    if len(frames) != expected:
        raise ValueError(f"{path}: expected exactly {expected} frames, found {len(frames)}")
    return torch.stack(frames, dim=1).unsqueeze(0) * 2 - 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2v_repo", required=True)
    parser.add_argument("--model_config", required=True, help="Native base s2v_lite.yaml or s2v_pro.yaml")
    parser.add_argument("--manifest", required=True, help="JSONL: video, audio, image, prompt; paths relative to manifest")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vae_tiling", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit_dir", help="Save VAE roundtrip contact sheets and pixel-error receipts for inspection")
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    add_source_repo(args.s2v_repo)
    cfg = load_training_config(args.model_config)
    require_local_weights(cfg, ("qwen_omni", "clip", "vae"))
    validate_encoder_runtime()
    rows = read_manifest(args.manifest)
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("S2V output_dir must be empty; use a new directory when recaching")

    import librosa
    from kandinsky_s2v.core.algo.prepare_latents import encode_reference_image, select_best_resolution
    from kandinsky_s2v.core.components.omni_embedder import S2VTextAudioEmbedder
    from kandinsky_s2v.pipeline.factory import build_vae
    from kandinsky_s2v.pipeline.weights import resolve

    # Fail bad media before resolving large encoder weights. No temporal resampling,
    # random crops or audio padding that could silently change lip synchronization.
    frames = (cfg.generation.latent_frames - 1) * 4 + 1
    seconds = frames / cfg.generation.fps
    for row in rows:
        duration = librosa.get_duration(path=row["audio"])
        if abs(duration - seconds) > 1 / 16000:
            raise ValueError(f"{row['audio']}: expected {seconds:g} seconds of synchronized speech, found {duration:g}")
        with Image.open(row["image"]) as image:
            image.verify()
        resolution = select_best_resolution(row["image"], cfg.generation.allowed_resolutions)
        read_video(row["video"], cfg, resolution)

    output.mkdir(parents=True, exist_ok=True)
    embedder = S2VTextAudioEmbedder(
        resolve(cfg.paths.qwen_omni),
        resolve(cfg.paths.clip),
        device=args.device,
        clip_max_length=cfg.text.clip_max_length,
    )
    # Encoder and VAE run in separate passes: no DiT is needed during caching.
    for index, row in enumerate(rows):
        text, pooled, audio = embedder.encode(row["prompt"], row["audio"], 0.0, seconds)
        if audio is None or audio.shape[0] != frames:
            raise ValueError(
                f"{row['audio']}: Qwen produced {None if audio is None else audio.shape[0]} audio tokens, expected {frames}"
            )
        save_file(
            {"text": text.cpu().contiguous(), "pooled": pooled.cpu().contiguous(), "audio": audio.cpu().contiguous()},
            str(output / f"{index:06d}.conditioning"),
        )
    del embedder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vae = build_vae(resolve(cfg.paths.vae), args.device, tiling=args.vae_tiling)
    from safetensors.torch import load_file

    with torch.no_grad():
        for index, row in enumerate(rows):
            resolution = select_best_resolution(row["image"], cfg.generation.allowed_resolutions)
            video = read_video(row["video"], cfg, resolution).to(device=args.device, dtype=torch.float16)
            generator = torch.Generator(device=args.device).manual_seed(args.seed + index)
            latent = vae.encode(video).latent_dist.sample(generator) * vae.config.scaling_factor
            latent = latent.squeeze(0).permute(1, 2, 3, 0)
            reference = encode_reference_image(row["image"], resolution, vae, args.device, generator)
            if args.audit_dir:
                from kandinsky_s2v.core.algo.postprocess import decode_latent

                decoded = decode_latent(latent, vae).cpu()
                original = ((video[0].float().cpu() + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
                if decoded.shape != original.shape:
                    raise ValueError(f"VAE roundtrip changed shape: {decoded.shape} vs {original.shape}")
                audit = Path(args.audit_dir)
                audit.mkdir(parents=True, exist_ok=True)
                height, width = decoded.shape[-2:]
                sheet = Image.new("RGB", (width * 4, height * 2))
                for column, frame in enumerate((0, frames // 3, 2 * frames // 3, frames - 1)):
                    for line, tensor in enumerate((original, decoded)):
                        image = Image.fromarray(tensor[:, frame].permute(1, 2, 0).contiguous().numpy())
                        sheet.paste(image, (column * width, line * height))
                sheet.save(audit / f"{index:06d}-original-top-roundtrip-bottom.png")
                receipt = {
                    "source": row,
                    "seed": args.seed + index,
                    "shape": list(decoded.shape),
                    "pixel_mse_0_255": float((original.float() - decoded.float()).square().mean()),
                    "limitation": "VAE reconstruction error is not a training or lip-sync metric",
                }
                (audit / f"{index:06d}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            temporary = output / f"{index:06d}.conditioning"
            example = load_file(str(temporary))
            example.update(latents=latent.cpu().contiguous(), reference=reference.cpu().contiguous())
            validate_cached_example(example, cfg)
            save_file(
                example,
                str(output / f"{index:06d}.safetensors"),
                metadata={
                    "format": CACHE_VERSION,
                    "signature": cache_signature(cfg),
                    "upstream_commit": UPSTREAM_COMMIT,
                    "source": json.dumps(row),
                    "vae_seed": str(args.seed + index),
                },
            )
            # Retain conditioning intermediates alongside the cache for reproducibility and inspection.
            print(f"Cached {index + 1}/{len(rows)}: {row['video']}")


if __name__ == "__main__":
    main()
