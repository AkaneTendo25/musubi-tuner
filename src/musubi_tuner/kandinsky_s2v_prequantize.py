"""Export a native Kandinsky S2V DiT checkpoint in ComfyUI ConvRot INT8 format."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import torch

from musubi_tuner.kandinsky_s2v import (
    S2V_CONVROT_ALLOWED_GROUPSIZES,
    S2V_CONVROT_EXCLUDE_LAYER_KEYS,
    S2V_CONVROT_TARGET_LAYER_KEYS,
)
from musubi_tuner.modules.convrot_int8_utils import ConvRotInt8Quantizer
from musubi_tuner.utils.safetensors_utils import mem_eff_save_file


@dataclass(frozen=True)
class S2VExportReport:
    source: Path
    output: Path
    tensor_count: int
    quantized_layer_count: int
    groupsize_counts: dict[int, int]
    estimated_tensor_bytes: int
    output_bytes: int


def _comfy_quant_tensor(groupsize: int) -> torch.Tensor:
    spec = {
        "format": "int8_tensorwise",
        "convrot": True,
        "convrot_groupsize": groupsize,
    }
    return torch.tensor(list(json.dumps(spec, separators=(",", ":")).encode("utf-8")), dtype=torch.uint8)


def export_prequantized_s2v_checkpoint(
    source: str | Path,
    output: str | Path,
    *,
    quant_device: str | torch.device = "cuda",
    overwrite: bool = False,
    disable_numpy_memmap: bool = False,
) -> S2VExportReport:
    source_path = Path(source).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"S2V DiT checkpoint not found: {source_path}")
    output_path = Path(output).expanduser().resolve()
    if source_path == output_path:
        raise ValueError("Source and output must be different files")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path} (pass --overwrite to replace it)")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    quantizer = ConvRotInt8Quantizer(
        target_layer_keys=list(S2V_CONVROT_TARGET_LAYER_KEYS),
        exclude_layer_keys=list(S2V_CONVROT_EXCLUDE_LAYER_KEYS),
        allowed_groupsizes=S2V_CONVROT_ALLOWED_GROUPSIZES,
    )
    state = quantizer.load_and_quantize(
        [str(source_path)],
        calc_device=torch.device(quant_device),
        move_to_device=False,
        disable_numpy_memmap=disable_numpy_memmap,
    )
    if not quantizer.module_groupsizes:
        raise ValueError(f"No Kandinsky S2V transformer Linear layers found to quantize in {source_path}")

    exported: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.endswith(".scale_weight"):
            exported[key[: -len(".scale_weight")] + ".weight_scale"] = value.float().cpu()
        else:
            # Preserve per-tensor dtypes from the source checkpoint (FP32 norms/time_embedding, BF16 bulk).
            exported[key] = value.cpu()
    for module_path, groupsize in quantizer.module_groupsizes.items():
        exported[module_path + ".comfy_quant"] = _comfy_quant_tensor(groupsize)

    groupsize_counts: dict[int, int] = {}
    for groupsize in quantizer.module_groupsizes.values():
        groupsize_counts[groupsize] = groupsize_counts.get(groupsize, 0) + 1
    estimated_tensor_bytes = sum(t.numel() * t.element_size() for t in exported.values())
    metadata = {
        "kandinsky_s2v.source": str(source_path),
        "kandinsky_s2v.quantization": "convrot_int8_comfy",
        "kandinsky_s2v.tensor_count": str(len(exported)),
        "kandinsky_s2v.quantized_layer_count": str(len(quantizer.module_groupsizes)),
        "kandinsky_s2v.groupsize_counts": json.dumps(groupsize_counts, sort_keys=True),
        "kandinsky_s2v.estimated_tensor_bytes": str(estimated_tensor_bytes),
    }

    temporary_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    try:
        mem_eff_save_file(exported, str(temporary_path), metadata)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return S2VExportReport(
        source=source_path,
        output=output_path,
        tensor_count=len(exported),
        quantized_layer_count=len(quantizer.module_groupsizes),
        groupsize_counts=groupsize_counts,
        estimated_tensor_bytes=estimated_tensor_bytes,
        output_bytes=output_path.stat().st_size,
    )


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Source native S2V DiT safetensors checkpoint")
    parser.add_argument("output", help="Destination ComfyUI ConvRot INT8 safetensors file")
    parser.add_argument("--quant-device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--disable-numpy-memmap", action="store_true")
    return parser


def main(argv=None) -> int:
    args = setup_parser().parse_args(argv)
    report = export_prequantized_s2v_checkpoint(
        args.source,
        args.output,
        quant_device=args.quant_device,
        overwrite=args.overwrite,
        disable_numpy_memmap=args.disable_numpy_memmap,
    )
    print(
        f"Exported S2V ConvRot INT8 checkpoint: {report.output} "
        f"({report.quantized_layer_count} layers, groupsizes={report.groupsize_counts}, "
        f"{report.output_bytes / (1024**3):.2f} GiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
