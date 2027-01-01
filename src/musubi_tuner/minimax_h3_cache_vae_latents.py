"""Cache normalized video latents and aligned motion crops for H3 decoder training."""

import argparse
import hashlib
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from musubi_tuner.minimax_h3.video_vae_cache import (
    cache_is_valid,
    cache_view,
    expected_latent_frames,
    parse_dataset_config,
    prepare_view,
)


def _prepared_views(views, backend, workers):
    if not workers:
        for view in views:
            yield view, prepare_view(view, backend)
        return
    # Bound decoded RGB memory independently of the size of the dataset.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for view in views:
            pending.append((view, pool.submit(prepare_view, view, backend)))
            if len(pending) > workers:
                item, future = pending.popleft()
                yield item, future.result()
        for item, future in pending:
            yield item, future.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_config", required=True, type=Path, help="Dataset TOML with resolution [width, height] in multiples of 16"
    )
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--device", default="auto")
    dtypes = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    parser.add_argument("--encoder_dtype", choices=dtypes, default="fp16")
    parser.add_argument("--fingerprint_mode", choices=("stat", "name"), default="stat")
    parser.add_argument("--video_backend", choices=("pyav", "cv2"), default="pyav")
    parser.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max_items", type=int)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--tile_batch_size", type=int, default=None)
    parser.add_argument("--channels_last_3d", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--short_tail", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--compile_mode", default="default")
    parser.add_argument(
        "--fast_encode", action="store_true", help="Preset: tile_batch_size=5, channels_last_3d, short_tail, compile"
    )
    parser.add_argument("--cudnn_benchmark", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args(argv)
    if args.num_workers < 0 or (args.max_items is not None and args.max_items < 0):
        parser.error("num_workers and max_items must be nonnegative")
    tile_batch_size = (5 if args.fast_encode else 2) if args.tile_batch_size is None else args.tile_batch_size
    if tile_batch_size < 1 or args.log_every < 1:
        parser.error("tile_batch_size and log_every must be positive")
    channels_last_3d = args.fast_encode if args.channels_last_3d is None else args.channels_last_3d
    short_tail = args.fast_encode if args.short_tail is None else args.short_tail
    use_compile = args.fast_encode if args.compile is None else args.compile
    views = parse_dataset_config(args.dataset_config, fingerprint_mode=args.fingerprint_mode)[: args.max_items]
    counts = Counter(v.num_frames for v in views)
    unique = list({v.cache_path: v for v in views}.values())
    size = sum(48 * expected_latent_frames(v.num_frames) * (v.target_height // 16) * (v.target_width // 16) for v in unique)
    summary = ", ".join(f"{n}f={counts[n]}" for n in sorted(counts, reverse=True))
    print(f"{len(views)} views ({summary}), FP16 latents: {size / 2**30:.6f} GiB")
    if args.dry_run or not views:
        return
    if args.vae is None:
        parser.error("--vae is required for encoding")
    from musubi_tuner.minimax_h3.component_loader import load_video_vae_encoder, resolve_video_vae_checkpoint

    path = resolve_video_vae_checkpoint(args.vae)
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    sha = digest.hexdigest()
    identity = dict(fingerprint_mode=args.fingerprint_mode, encoder_dtype=args.encoder_dtype, video_backend=args.video_backend)
    if args.skip_existing and not args.force:
        unique = [v for v in unique if not cache_is_valid(v, sha, **identity)]
    if not unique:
        print("All views already cached")
        return
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    use_fast = tile_batch_size != 2 or channels_last_3d or short_tail or use_compile
    if str(device).startswith("cuda"):
        cudnn_bench = use_fast if args.cudnn_benchmark is None else args.cudnn_benchmark
        torch.backends.cudnn.benchmark = bool(cudnn_bench)
    encoder = load_video_vae_encoder(path, device).eval().requires_grad_(False)
    # Keep normalization buffers in FP32.
    encoder.encoder.to(dtype=dtypes[args.encoder_dtype])
    encoder.quant_conv.to(dtype=dtypes[args.encoder_dtype])
    if use_fast and hasattr(encoder, "configure_fast_encode"):
        encoder.configure_fast_encode(
            tile_batch_size=tile_batch_size,
            channels_last_3d=channels_last_3d,
            short_tail=short_tail,
            compile_encoder=use_compile,
            compile_mode=args.compile_mode,
        )
    t_start = time.perf_counter()
    t_steady: float | None = None
    total = len(unique)
    for i, (view, prepared) in enumerate(_prepared_views(unique, args.video_backend, args.num_workers), 1):
        cache_view(view, encoder, sha, skip_existing=False, prepared=prepared, **identity)
        if use_compile and i == 1:
            t_steady = time.perf_counter()
        if i % args.log_every == 0 or i == total:
            now = time.perf_counter()
            if t_steady is not None and i > 1:
                sec_per_view = (now - t_steady) / (i - 1)
            else:
                sec_per_view = (now - t_start) / i
            eta_min = (total - i) * sec_per_view / 60.0
            print(
                f"Cached {i}/{total} views ({sec_per_view:.2f} s/view, ETA {eta_min:.1f}m)",
                flush=True,
            )


if __name__ == "__main__":
    main()
