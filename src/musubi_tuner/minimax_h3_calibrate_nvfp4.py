"""Calibrate frozen NVFP4 weights from real H3 flow-matching batches."""

import gc
import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from musubi_tuner.minimax_h3.frozen_nvfp4 import PROJECTIONS, FrozenNvfp4Quantizer
from musubi_tuner.minimax_h3.frozen_nvfp4_gptq import SCALE_SEARCH_MODES, calibrate_weight
from musubi_tuner.minimax_h3.model import MiniMaxH3TokenTag
from musubi_tuner.minimax_h3.model_loader import resolve_transformer_checkpoint
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser, read_config_from_file

_AUDIO_TAG = int(MiniMaxH3TokenTag.AUDIO)


class CaptureTrainer(MiniMaxH3NetworkTrainer):
    """Keep the original backward, including checkpoint replay, without optimizer updates."""

    def on_train_start(self, args, accelerator, network, transformer, optimizer):
        if accelerator.num_processes != 1:
            raise ValueError("calibration requires a single process")
        super().on_train_start(args, accelerator, network, transformer, optimizer)
        unwrapped = accelerator.unwrap_model(transformer)
        for block in getattr(unwrapped, "blocks", ()):
            if getattr(getattr(block, "mlp", None), "chunk_rows", 0):
                raise ValueError("calibration does not support chunked FFN/SwiGLU rows")
        modules = FrozenNvfp4Quantizer(unwrapped).modules
        self.keys = set(modules)
        self.directory = Path(args.calibration_dir)
        self.step = 0
        self.current_token_tags = None
        self.handles = [unwrapped.register_forward_pre_hook(self._capture_token_tags, with_kwargs=True)]
        for key, module in modules.items():
            self.handles.append(module.register_forward_hook(self._hook(key)))

    def _capture_token_tags(self, module, args, kwargs):
        tags = kwargs.get("token_tags")
        if tags is None and len(args) > 5:
            tags = args[5]
        if tags is None:
            return
        flat = tags.detach().reshape(-1).to(device="cpu", dtype=torch.int8).contiguous()
        self.current_token_tags = flat
        save_file({"token_tags": flat}, self.directory / f"{self.step}.token_tags")

    def _hook(self, key):
        def forward(module, inputs, output):
            # Reentrant checkpoints first run without grad. Non-reentrant
            # replay must not count the same projection a second time.
            if not output.requires_grad or key in self.seen:
                return
            x = inputs[0].detach().flatten(0, -2)
            tags = getattr(self, "current_token_tags", None)
            if tags is not None and x.shape[0] != tags.numel():
                raise ValueError(f"calibration token count mismatch on {key}: got {x.shape[0]} rows, expected {tags.numel()}")
            self.seen.add(key)
            save_file({"x": x.cpu().contiguous()}, self.directory / f"{self.step}.{key}.x")

            def backward(gradient):
                if key in self.completed:
                    raise ValueError(f"duplicate calibrated projection: {key}")
                g = gradient.detach().flatten(0, -2)
                if tags is not None and g.shape[0] != tags.numel():
                    raise ValueError(
                        f"calibration gradient token count mismatch on {key}: got {g.shape[0]} rows, expected {tags.numel()}"
                    )
                self.completed.add(key)
                self.save_gradient(key, g, tags)

            output.register_hook(backward)

        return forward

    def save_gradient(self, key, g, token_tags=None):
        g_sq = g.float().square()
        energy = g_sq.sum(0).cpu()
        if token_tags is None:
            save_file({"energy": energy}, self.directory / f"{self.step}.{key}.g")
            return
        tags = token_tags.to(g.device)
        valid = tags >= 0
        is_audio = tags == _AUDIO_TAG
        is_non_audio = valid & ~is_audio
        save_file(
            {
                "energy": energy,
                "energy_non_audio": g_sq[is_non_audio].sum(0).cpu(),
                "energy_audio": g_sq[is_audio].sum(0).cpu(),
            },
            self.directory / f"{self.step}.{key}.g",
        )

    def _predict(self, *args, **kwargs):
        self.calls += 1
        if self.calls != 1:
            raise ValueError("calibration requires a single flow-matching forward")
        return super()._predict(*args, **kwargs)

    def _predict_fused(self, *args, **kwargs):
        raise ValueError("calibration does not support auxiliary forwards")

    def process_batch(self, args, accelerator, transformer, network, batch, latents, *rest, **kwargs):
        if latents.shape[0] != 1:
            raise ValueError("calibration requires batch size one")
        self.calls = 0
        self.seen, self.completed = set(), set()
        self.current_token_tags = None
        loss, metrics = super().process_batch(args, accelerator, transformer, network, batch, latents, *rest, **kwargs)
        self.backward_loss(accelerator, loss)
        if self.completed != self.keys:
            raise ValueError(f"missing projection gradients: {sorted(self.keys - self.completed)[:4]}")
        self.step += 1
        return loss.detach(), metrics

    def skip_optimizer_step(self, *args):
        return True

    def should_save_final_checkpoint(self, args):
        return False

    def train(self, args):
        try:
            super().train(args)
            if self.step != args.calibration_batches:
                raise ValueError("incomplete calibration")
        finally:
            for handle in getattr(self, "handles", []):
                handle.remove()


def statistics(directory, key, batches, device, *, av_gram_lambda=0.0, av_dx_floor=0.0):
    if not (math.isfinite(av_gram_lambda) and av_gram_lambda >= 0.0):
        raise ValueError("av_gram_lambda must be finite and nonnegative")
    if not (math.isfinite(av_dx_floor) and 0.0 <= av_dx_floor < 1.0):
        raise ValueError("av_dx_floor must be finite and in [0, 1)")
    directory = Path(directory)
    use_av_gram = av_gram_lambda > 0.0
    use_av_dx = av_dx_floor > 0.0

    gram = gram_na = gram_a = None
    energy = energy_na = energy_a = None
    for step in range(batches):
        x = load_file(directory / f"{step}.{key}.x")["x"].to(device, torch.float32)
        if use_av_gram:
            tags_path = directory / f"{step}.token_tags"
            if not tags_path.is_file():
                raise ValueError(f"AV-balanced calibration requires per-step token_tags shard: {tags_path}")
            tags = load_file(tags_path)["token_tags"].to(device)
            if x.shape[0] != tags.numel():
                raise ValueError(f"token_tags length {tags.numel()} does not match {x.shape[0]} activation rows for {key}")
            valid = tags >= 0
            is_audio = tags == _AUDIO_TAG
            is_non_audio = valid & ~is_audio
            x_na = x[is_non_audio]
            x_a = x[is_audio]
            k = x.shape[1]
            if gram_na is None:
                gram_na = x_na.T @ x_na if x_na.numel() else x.new_zeros((k, k))
                gram_a = x_a.T @ x_a if x_a.numel() else x.new_zeros((k, k))
            else:
                if x_na.numel():
                    gram_na.addmm_(x_na.T, x_na)
                if x_a.numel():
                    gram_a.addmm_(x_a.T, x_a)
        elif gram is None:
            gram = x.T @ x
        else:
            gram.addmm_(x.T, x)

        g_shard = load_file(directory / f"{step}.{key}.g")
        if use_av_dx:
            if "energy_non_audio" not in g_shard or "energy_audio" not in g_shard:
                raise ValueError(f"AV-balanced calibration requires modality-split gradient energies in {step}.{key}.g")
            e_na = g_shard["energy_non_audio"].to(device, torch.float32)
            e_a = g_shard["energy_audio"].to(device, torch.float32)
            if energy_na is None:
                energy_na = e_na.clone()
                energy_a = e_a.clone()
            else:
                energy_na.add_(e_na)
                energy_a.add_(e_a)
        else:
            h = g_shard["energy"].to(device)
            if energy is None:
                energy = h.clone()
            else:
                energy.add_(h)

    if use_av_gram:
        tr_na = gram_na.diagonal().sum()
        tr_a = gram_a.diagonal().sum()
        if tr_na.item() > 0.0 and tr_a.item() > 0.0:
            k = gram_na.shape[0]
            gram = (gram_na * (k / tr_na) + av_gram_lambda * (gram_a * (k / tr_a))) / (1.0 + av_gram_lambda)
        else:
            gram = gram_na + gram_a

    if use_av_dx:
        sum_na_f = float(energy_na.to(torch.float64).sum().item())
        sum_a_f = float(energy_a.to(torch.float64).sum().item())
        if sum_na_f > 0.0 and sum_a_f > 0.0 and sum_a_f < av_dx_floor * (sum_na_f + sum_a_f):
            target_a = sum_na_f * (av_dx_floor / (1.0 - av_dx_floor))
            boosted_a = (energy_a.to(torch.float64) / sum_a_f * target_a).to(energy_na.dtype)
            energy = energy_na + boosted_a
        else:
            energy = energy_na + energy_a
    return gram, energy


@torch.no_grad()
def pack_checkpoint(
    checkpoint, directory, batches, output, *, device="cuda", blocks=50, av_gram_lambda=0.0, av_dx_floor=0.0, **options
):
    payloads = {}
    with safe_open(checkpoint, framework="pt") as source:
        for i in range(blocks):
            for suffix in PROJECTIONS:
                key = f"blocks.{i}.{suffix}.weight"
                gram, energy = statistics(
                    directory,
                    key,
                    batches,
                    device,
                    av_gram_lambda=av_gram_lambda,
                    av_dx_floor=av_dx_floor,
                )
                weight = source.get_tensor(key).to(device)
                payloads[key] = calibrate_weight(weight, gram, energy, **options).cpu()
                del weight, gram, energy
            print(f"Calibrated block {i + 1}/{blocks}", flush=True)
    metadata = {
        "format": "h3-frozen-nvfp4-v1",
        "method": "shifted-gptq",
        "projection_keys": json.dumps(list(payloads)),
        "checkpoint": Path(checkpoint).name,
        "batches": str(batches),
        "av_gram_lambda": json.dumps(av_gram_lambda),
        "av_dx_floor": json.dumps(av_dx_floor),
        **{k: json.dumps(v) for k, v in options.items()},
    }
    save_file(payloads, output, metadata=metadata)


def main(argv=None):
    parser = create_parser()
    parser.add_argument("--calibration_dir", required=True, help="new directory for activation and gradient shards")
    parser.add_argument("--calibration_output", required=True, help="new frozen NVFP4 safetensors file")
    parser.add_argument("--calibration_batches", type=int, default=2)
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--lambda_dx", type=float, default=0.3)
    parser.add_argument("--raw_lambda", action="store_true")
    parser.add_argument("--no_four_over_six", action="store_true")
    parser.add_argument(
        "--av_gram_lambda",
        type=float,
        default=0.0,
        help="trace-normalized audio weight in activation Gram mix (0 = pooled; 0.35 recommended for AV)",
    )
    parser.add_argument(
        "--av_dx_floor",
        type=float,
        default=0.0,
        help="minimum audio share of output gradient energy (0 = natural; 0.25 recommended for AV)",
    )
    parser.add_argument(
        "--scale_search",
        choices=SCALE_SEARCH_MODES,
        default="default",
        help="per-group FP8 scale candidate search ('default' = /6 and /4; 'fp8_pm1' = +-1 FP8 ULP around /6 and /4)",
    )
    args = read_config_from_file(parser.parse_args(argv), parser, argv)
    if (
        args.calibration_batches < 1
        or args.bins < 1
        or not math.isfinite(args.lambda_dx)
        or args.lambda_dx < 0
        or not math.isfinite(args.av_gram_lambda)
        or args.av_gram_lambda < 0
        or not math.isfinite(args.av_dx_floor)
        or not (0.0 <= args.av_dx_floor < 1.0)
        or args.seed is None
    ):
        parser.error("set --seed, positive batches and bins, nonnegative lambda/av_gram_lambda, and av_dx_floor in [0, 1)")
    if args.network_module not in ("networks.lora_minimax_h3", "musubi_tuner.networks.lora_minimax_h3"):
        parser.error("use the standard H3 LoRA network")
    if (
        args.resume
        or args.autoresume
        or args.network_weights
        or args.dim_from_weights
        or args.base_weights
        or args.h3_frozen_nvfp4
        or args.h3_frozen_nvfp4_file
        or getattr(args, "h3_frozen_nvfp4_pack_mode", "rtn") != "rtn"
        or args.h3_overlay_weights
        or args.h3_adaln_rank is not None
        or args.fp8_base
        or args.h3_convrot_int8
        or args.int8_convrot_base
        or args.fused_backward_pass
        or args.sample_prompts
        or args.validation_dataset_config
        or args.compile
        or getattr(args, "h3_swiglu_chunk_rows", 0)
        or getattr(args, "h3_ffn_chunk_rows", 0)
    ):
        parser.error(
            "use an unmerged dense base and fresh adapter without compile, fused backward, chunked FFN, previews or validation"
        )
    checkpoint = resolve_transformer_checkpoint(Path(args.dit), args.h3_training_mode)
    directory = Path(args.calibration_dir)
    output = Path(args.calibration_output)
    if output.exists():
        raise FileExistsError(output)
    directory.mkdir(parents=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    args.max_train_steps = args.calibration_batches
    args.max_train_epochs = args.dit_dtype = None
    args.gradient_accumulation_steps = 1
    args.save_every_n_steps = args.save_every_n_epochs = None
    args.save_state = args.save_state_on_train_end = False
    args.save_request_file = args.save_and_stop_request_file = None
    start = time.monotonic()
    CaptureTrainer().train(args)
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("highest")
    pack_checkpoint(
        checkpoint,
        directory,
        args.calibration_batches,
        output,
        bins=args.bins,
        lambda_dx=args.lambda_dx,
        normalize_lambda=not args.raw_lambda,
        four_over_six=not args.no_four_over_six,
        scale_search=args.scale_search,
        av_gram_lambda=args.av_gram_lambda,
        av_dx_floor=args.av_dx_floor,
    )
    print(f"Saved {output} in {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
