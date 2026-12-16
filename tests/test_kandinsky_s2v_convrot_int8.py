"""CPU tests for Kandinsky S2V ConvRot INT8 quantization, prequantization, and LoRA training."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import torch
from safetensors.torch import save_file

from musubi_tuner.kandinsky_s2v import (
    S2V_CONVROT_ALLOWED_GROUPSIZES,
    S2V_CONVROT_EXCLUDE_LAYER_KEYS,
    S2V_CONVROT_TARGET_LAYER_KEYS,
    is_s2v_prequantized_checkpoint,
    load_s2v_dit,
)
from musubi_tuner.kandinsky_s2v_prequantize import export_prequantized_s2v_checkpoint
from musubi_tuner.networks.lora_kandinsky_s2v import create_arch_network


class _TinyModulation(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.out_layer = torch.nn.Linear(dim, dim)

    def forward(self, x):
        return self.out_layer(x)


class TransformerDecoderBlock(torch.nn.Module):
    def __init__(self, dim: int, enable_audio: bool = False):
        super().__init__()
        self.enable_audio = enable_audio
        self.norm = torch.nn.LayerNorm(dim)
        self.modulation = _TinyModulation(dim)
        self.to_query = torch.nn.Linear(dim, dim, bias=True)
        self.feed_forward = torch.nn.Sequential(
            torch.nn.Linear(dim, dim, bias=False),
        )

    def forward(self, x):
        h = self.norm(x.float()).to(x.dtype)
        return x + self.to_query(h) + self.feed_forward(h) + self.modulation(h) * 0.01


class _TinyS2VDiT(torch.nn.Module):
    def __init__(self, dim: int = 64, attention_engine: str = "sdpa"):
        super().__init__()
        self.attention_engine = attention_engine
        self.time_embed = torch.nn.Linear(dim, dim)
        self.text_transformer_blocks = torch.nn.ModuleList([TransformerDecoderBlock(dim)])
        self.audio_transformer_blocks = torch.nn.ModuleList([TransformerDecoderBlock(dim)])
        self.visual_transformer_blocks = torch.nn.ModuleList(
            [TransformerDecoderBlock(dim, enable_audio=(i % 2 == 0)) for i in range(2)]
        )
        self.register_buffer("rope_table", torch.ones(4, dim), persistent=False)

    def materialize_buffers(self):
        self.rope_table.fill_(1.0)

    def forward(self, x):
        for block in self.visual_transformer_blocks:
            x = block(x)
        return x + self.time_embed(x.float()).to(x.dtype) * 0.01


def _install_fake_upstream(monkeypatch, dim: int):
    fake_dit_mod = SimpleNamespace(
        DiffusionTransformer3DS2V=lambda **kwargs: _TinyS2VDiT(dim=dim, attention_engine=kwargs["attention_engine"])
    )

    def _materialize(module, device):
        for mod in module.modules():
            for name, buf in list(mod._buffers.items()):
                if buf is not None and buf.device.type == "meta":
                    mod._buffers[name] = torch.empty(buf.shape, dtype=buf.dtype, device=device)
            if hasattr(mod, "materialize_buffers"):
                mod.materialize_buffers()

    fake_factory_mod = SimpleNamespace(
        create_bare_dit=lambda cfg, device, engine: _TinyS2VDiT(dim=dim, attention_engine=engine),
        _materialize_meta_buffers=_materialize,
    )
    fake_weights_mod = SimpleNamespace(resolve=lambda p: str(p))
    monkeypatch.setitem(sys.modules, "kandinsky_s2v", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kandinsky_s2v.core", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kandinsky_s2v.core.components", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kandinsky_s2v.core.components.dit", fake_dit_mod)
    monkeypatch.setitem(sys.modules, "kandinsky_s2v.pipeline", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kandinsky_s2v.pipeline.factory", fake_factory_mod)
    monkeypatch.setitem(sys.modules, "kandinsky_s2v.pipeline.weights", fake_weights_mod)


def _make_cfg(ckpt_path: Path):
    return SimpleNamespace(
        paths=SimpleNamespace(dit=str(ckpt_path)),
        dit=SimpleNamespace(model_dump=lambda: {}),
        piflow=SimpleNamespace(enabled=False),
    )


def test_s2v_convrot_int8_on_the_fly_prequantize_autodetect_and_lora(tmp_path, monkeypatch):
    torch.manual_seed(7)
    dim = 64
    _install_fake_upstream(monkeypatch, dim)

    base = _TinyS2VDiT(dim=dim)
    # Mix FP32 (norm/time_embed) and BF16 (transformer weights) exactly like real S2V checkpoints.
    state = {}
    for key, tensor in base.state_dict().items():
        if key.startswith(("time_embed.",)) or ".norm." in key:
            state[key] = tensor.float()
        else:
            state[key] = tensor.bfloat16()
    raw_ckpt = tmp_path / "s2v_raw.safetensors"
    save_file(state, str(raw_ckpt))
    assert not is_s2v_prequantized_checkpoint(raw_ckpt)

    # 1. On-the-fly ConvRot INT8 load preserves FP32 norms/time_embed and quantizes target Linear layers.
    dit_otf = load_s2v_dit(
        _make_cfg(raw_ckpt),
        device="cpu",
        attention_engine="sdpa",
        convrot_int8=True,
        quant_device="cpu",
    )
    assert getattr(dit_otf, "is_convrot_int8", False) is True
    assert dit_otf.visual_transformer_blocks[0].to_query.weight.dtype == torch.int8
    assert dit_otf.visual_transformer_blocks[0].to_query.scale_weight.dtype == torch.float32
    # Modulation and time_embed stay unquantized; FP32 norms/time_embed stay FP32.
    assert dit_otf.visual_transformer_blocks[0].modulation.out_layer.weight.dtype == torch.bfloat16
    assert dit_otf.visual_transformer_blocks[0].norm.weight.dtype == torch.float32
    assert dit_otf.time_embed.weight.dtype == torch.float32
    assert dit_otf.rope_table.device.type == "cpu" and float(dit_otf.rope_table.mean()) == 1.0

    # 2. Prequantize export -> ComfyUI INT8 auto-detection without explicit convrot_int8=True.
    preq_ckpt = tmp_path / "s2v_convrot_int8.safetensors"
    report = export_prequantized_s2v_checkpoint(raw_ckpt, preq_ckpt, quant_device="cpu")
    assert report.quantized_layer_count == 8  # (1 text + 1 audio + 2 visual) * (to_query + ff.0)
    assert report.groupsize_counts == {64: 8}
    assert is_s2v_prequantized_checkpoint(preq_ckpt)

    dit_preq = load_s2v_dit(
        _make_cfg(preq_ckpt),
        device="cpu",
        attention_engine="sdpa",
        convrot_int8=False,  # auto-detected
        quant_device="cpu",
    )
    assert getattr(dit_preq, "is_convrot_int8", False) is True
    assert dit_preq.visual_transformer_blocks[0].to_query.weight.dtype == torch.int8
    assert dit_preq.time_embed.weight.dtype == torch.float32

    # 3. Numerical parity between on-the-fly and prequantized ConvRot INT8, plus LoRA forward/backward.
    x = torch.randn(2, 4, dim, dtype=torch.bfloat16)
    y_otf = dit_otf(x)
    y_preq = dit_preq(x)
    torch.testing.assert_close(y_otf, y_preq, rtol=0, atol=0)

    network = create_arch_network(1.0, 4, 4.0, None, [], dit_preq)
    network.apply_to([], dit_preq, apply_text_encoder=False)
    for lora_mod in network.unet_loras:
        torch.nn.init.normal_(lora_mod.lora_up.weight, std=0.02)
    x_req = x.clone().requires_grad_(True)
    out = dit_preq(x_req)
    loss = out.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in network.parameters())
    assert S2V_CONVROT_TARGET_LAYER_KEYS and S2V_CONVROT_EXCLUDE_LAYER_KEYS and S2V_CONVROT_ALLOWED_GROUPSIZES
