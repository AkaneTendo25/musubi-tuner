"""Fixed-noise denoising evaluation; does not measure heldout video quality."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from musubi_tuner.kandinsky_s2v import (
    UPSTREAM_COMMIT,
    CachedS2VDataset,
    add_source_repo,
    apply_lora,
    flow_training_pair,
    is_s2v_prequantized_checkpoint,
    load_s2v_dit,
    load_training_config,
    require_local_weights,
)
from musubi_tuner.kandinsky_s2v_training import S2VTrainingModel, configure_pinned_allocator_rounding
from musubi_tuner.networks.lora_kandinsky_s2v import create_arch_network


def evaluation_pair(clean, seed, uniform, shift):
    """CPU-generated bank independent of model RNG and checkpoint loading."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(clean)
    # Training draws time in FP32 even when cached latents are BF16. Do not
    # quantize the rational scheduler shift by constructing time via new_tensor.
    time_value = torch.tensor(uniform, device=clean.device, dtype=torch.float32)
    return flow_training_pair(clean, noise, time_value, shift)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2v_repo", required=True)
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--output", required=True, help="New JSON receipt; existing files are never replaced")
    parser.add_argument("--adapter", help="Omit for base model")
    parser.add_argument("--dit")
    parser.add_argument("--seed", type=int, default=27011)
    parser.add_argument("--uniform", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--blocks_to_swap", type=int, default=0)
    parser.add_argument("--use_pinned_memory_for_block_swap", action="store_true")
    parser.add_argument("--block_swap_h2d_only", action="store_true")
    parser.add_argument("--block_swap_ring_size", type=int, default=2)
    parser.add_argument("--convrot_int8", action="store_true")
    parser.add_argument("--disable_numpy_memmap", action="store_true")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if not args.uniform or any(not 0 < value < 1 for value in args.uniform):
        raise ValueError("Evaluation uniforms must be strictly between zero and one")
    if args.block_swap_h2d_only and not args.blocks_to_swap:
        raise ValueError("H2D-only swapping requires --blocks_to_swap")
    if args.blocks_to_swap and args.use_pinned_memory_for_block_swap:
        configure_pinned_allocator_rounding()
    add_source_repo(args.s2v_repo)
    cfg = load_training_config(args.model_config)
    if args.dit:
        cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"dit": args.dit})})
    require_local_weights(cfg, ("dit",))
    dataset = CachedS2VDataset(args.cache_dir, cfg)
    if not torch.cuda.is_available():
        raise ValueError("Actual-model evaluation requires a CUDA runtime")

    device = torch.device("cuda")
    if not args.convrot_int8 and is_s2v_prequantized_checkpoint(cfg.paths.dit, disable_numpy_memmap=args.disable_numpy_memmap):
        args.convrot_int8 = True
    dit = load_s2v_dit(
        cfg,
        "cpu",
        "sdpa",
        convrot_int8=args.convrot_int8,
        quant_device=device,
        disable_numpy_memmap=args.disable_numpy_memmap,
    ).requires_grad_(False)
    if args.adapter:
        network = apply_lora(dit, args.adapter, device="cpu")
    else:
        network = create_arch_network(1.0, 1, 1.0, None, [], dit)
        network.apply_to([], dit, apply_text_encoder=False)
    options = SimpleNamespace(**vars(args), gradient_checkpointing=False, gradient_checkpointing_cpu_offload=False)
    model = S2VTrainingModel(dit, network, cfg, options, device, supports_backward=False)
    records = []
    started = time.monotonic()
    try:
        model.place(device)
        model.eval()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for index in range(len(dataset)):
                example = {key: value.to(device=device, dtype=torch.bfloat16) for key, value in dataset[index].items()}
                for bank_index, uniform in enumerate(args.uniform):
                    # The cache fingerprint and this bank identify exactly which
                    # inputs must be reused when comparing different checkpoints.
                    seed = args.seed + index * len(args.uniform) + bank_index
                    noisy, target, sigma = evaluation_pair(example["latents"], seed, uniform, cfg.generation.scheduler_scale)
                    prediction = model(noisy, sigma, example)
                    loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite evaluation loss")
                    records.append(
                        dict(file=dataset.files[index].name, seed=seed, uniform=uniform, sigma=float(sigma), mse=float(loss))
                    )
        torch.cuda.synchronize(device)
        result = dict(
            format="s2v-fixed-denoising-v1",
            upstream_commit=UPSTREAM_COMMIT,
            dataset_fingerprint=dataset.fingerprint,
            config=cfg.model_dump(mode="json"),
            adapter=args.adapter,
            adapter_sha256=file_sha256(args.adapter) if args.adapter else None,
            bank_seed=args.seed,
            uniforms=args.uniform,
            records=records,
            mean_mse=sum(row["mse"] for row in records) / len(records),
            peak_cuda_bytes=torch.cuda.max_memory_allocated(device),
            seconds=time.monotonic() - started,
            limitation="Same-clip denoising is not evidence of heldout generation quality",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    finally:
        model.close()


if __name__ == "__main__":
    main()
