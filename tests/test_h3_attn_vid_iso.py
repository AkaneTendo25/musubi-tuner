"""Unit tests for H3 video-token attention isolation regularizer."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3.attn_vid_iso import (
    H3AttnVidIsoCollector,
    H3AttnVidIsoConfig,
    parse_attn_vid_iso_blocks,
    parse_attn_vid_iso_weights,
)


class _DummyLoRA(nn.Module):
    def __init__(self, target: nn.Linear, lora_name: str, rank: int = 4, alpha: float = 4.0) -> None:
        super().__init__()
        self.lora_name = lora_name
        self.lora_down = nn.Linear(target.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, target.out_features, bias=False)
        self.scale = alpha / rank
        self.multiplier = 1.0
        self.enabled = True
        self.split_dims = None
        nn.init.normal_(self.lora_down.weight, std=0.2)
        nn.init.normal_(self.lora_up.weight, std=0.2)
        self.org_forward = target.forward
        target.forward = self.forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.org_forward(x)
        if not self.enabled:
            return base
        return base + self.lora_up(self.lora_down(x)) * (self.multiplier * self.scale)


class _DummyAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        return self.out_proj((q + k + v) / 3.0)


class _DummyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.pre = nn.Linear(dim, dim, bias=False)
        self.attn = _DummyAttn(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attn(self.pre(x))


class _DummyTransformer(nn.Module):
    def __init__(self, num_blocks: int = 4, dim: int = 8, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_DummyBlock(dim) for _ in range(num_blocks)])
        self.use_checkpoint = use_checkpoint
        self._last_video_indices: torch.Tensor | None = None
        self._last_text_indices: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        video_indices: torch.Tensor,
        text_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._last_video_indices = video_indices
        self._last_text_indices = text_indices
        h = x
        for block in self.blocks:
            if self.use_checkpoint and torch.is_grad_enabled():
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        return h


class _DummyNetwork:
    def __init__(self, loras: list[_DummyLoRA]) -> None:
        self.unet_loras = loras


def _attach_loras(model: _DummyTransformer, blocks: range) -> _DummyNetwork:
    loras: list[_DummyLoRA] = []
    for idx in blocks:
        loras.append(_DummyLoRA(model.blocks[idx].attn.qkv_proj, f"lora_unet_blocks_{idx}_attn_qkv_proj"))
        loras.append(_DummyLoRA(model.blocks[idx].attn.out_proj, f"lora_unet_blocks_{idx}_attn_out_proj"))
    return _DummyNetwork(loras)


def test_parsers_validate_inputs() -> None:
    assert parse_attn_vid_iso_weights("0.1,1.0,1.0,0.5") == (0.1, 1.0, 1.0, 0.5)
    assert parse_attn_vid_iso_blocks("0:3", 5) == (0, 1, 2)
    assert parse_attn_vid_iso_blocks("all", 3) == (0, 1, 2)
    assert parse_attn_vid_iso_blocks("2,0", 4) == (0, 2)

    with pytest.raises(ValueError):
        parse_attn_vid_iso_weights("0.1,1.0,1.0")
    with pytest.raises(ValueError):
        parse_attn_vid_iso_weights("0,0,0,0")
    with pytest.raises(ValueError):
        parse_attn_vid_iso_blocks("0:10", 4)


def test_text_tokens_ignored_and_upstream_detached() -> None:
    torch.manual_seed(0)
    model = _DummyTransformer(num_blocks=3, dim=8)
    network = _attach_loras(model, range(2))
    collector = H3AttnVidIsoCollector(
        H3AttnVidIsoConfig(weight=10.0, q_weight=0.1, k_weight=1.0, v_weight=1.0, out_weight=0.5, blocks_spec="0:2")
    )

    x1 = torch.randn(1, 10, 8)
    x2 = x1.clone()
    # Mutate ONLY non-video (text) tokens 0..3; video tokens 4..9 are identical.
    x2[:, :4, :] = torch.randn(1, 4, 8) * 5.0
    vid_idx = torch.arange(4, 10)

    # Disable LoRA on frozen empty pass to verify exact video-only invariance on block 0.
    for lora in network.unet_loras:
        lora.enabled = False
    collector.begin_step()
    with torch.no_grad(), collector.capture(model, network, role="empty", include_out=True):
        _ = model(x1, vid_idx)
    for lora in network.unet_loras:
        lora.enabled = True
    res1 = collector.compute_loss(x1.device)
    assert res1 is not None
    assert res1.num_qkv == 2 and res1.num_out == 2

    # Run backward on isolation loss alone: upstream pre-layers must receive ZERO gradient (h.detach() invariant),
    # while targeted LoRA parameters receive non-zero gradient.
    res1.loss.backward()
    for block in model.blocks:
        assert block.pre.weight.grad is None
    assert any(
        lora.lora_up.weight.grad is not None and lora.lora_up.weight.grad.abs().sum().item() > 0 for lora in network.unet_loras
    )

    # Check exact block-0 invariance to text tokens: zero out block 1 LoRA so only block 0 contributes.
    model0 = _DummyTransformer(num_blocks=2, dim=8)
    net0 = _attach_loras(model0, range(1))
    col0 = H3AttnVidIsoCollector(H3AttnVidIsoConfig(weight=1.0, blocks_spec="0:1", out_mode="empty"))
    col0.begin_step()
    with torch.no_grad(), col0.capture(model0, net0, role="empty", include_out=True):
        _ = model0(x1, vid_idx)
    r_a = col0.compute_loss(x1.device)

    col0.begin_step()
    with torch.no_grad(), col0.capture(model0, net0, role="empty", include_out=True):
        _ = model0(x2, vid_idx)
    r_b = col0.compute_loss(x2.device)
    assert r_a is not None and r_b is not None
    assert math.isclose(float(r_a.loss.item()), float(r_b.loss.item()), rel_tol=1e-6, abs_tol=1e-7)


def test_exact_qkv_out_weighting_and_out_empty_mode() -> None:
    torch.manual_seed(1)
    model = _DummyTransformer(num_blocks=2, dim=6)
    network = _attach_loras(model, range(1))
    qkv_lora, out_lora = network.unet_loras

    # Zero out Q and V slices of qkv_lora.lora_up so ONLY K slice has non-zero delta.
    with torch.no_grad():
        qkv_lora.lora_up.weight[:6].zero_()
        qkv_lora.lora_up.weight[12:].zero_()
        out_lora.lora_up.weight.zero_()

    x = torch.randn(1, 8, 6)
    vid_idx = torch.arange(2, 8)

    col_k = H3AttnVidIsoCollector(
        H3AttnVidIsoConfig(weight=1.0, q_weight=0.0, k_weight=1.0, v_weight=0.0, out_weight=0.0, blocks_spec="0:1")
    )
    col_q = H3AttnVidIsoCollector(
        H3AttnVidIsoConfig(weight=1.0, q_weight=1.0, k_weight=0.0, v_weight=0.0, out_weight=0.0, blocks_spec="0:1")
    )
    col_k.begin_step()
    with col_k.capture(model, network, role="prompt", include_out=False):
        _ = model(x, vid_idx)
    rk = col_k.compute_loss(x.device)

    col_q.begin_step()
    with col_q.capture(model, network, role="prompt", include_out=False):
        _ = model(x, vid_idx)
    rq = col_q.compute_loss(x.device)

    assert rk is not None and rq is not None
    assert rk.num_qkv == 1 and rk.num_out == 0
    assert float(rk.loss.item()) > 0.0
    assert float(rq.loss.item()) == pytest.approx(0.0, abs=1e-12)


def test_checkpoint_replay_does_not_double_count_and_removes_hooks() -> None:
    torch.manual_seed(2)
    model = _DummyTransformer(num_blocks=2, dim=8, use_checkpoint=True)
    network = _attach_loras(model, range(2))
    collector = H3AttnVidIsoCollector(H3AttnVidIsoConfig(weight=5.0, blocks_spec="0:2"))

    x = torch.randn(1, 10, 8, requires_grad=True)
    vid_idx = torch.arange(4, 10)
    collector.begin_step()
    with collector.capture(model, network, role="empty", include_out=True):
        out = model(x, vid_idx)

    # Hooks must be removed immediately after capture context exits (before backward/checkpoint replay).
    for idx in range(2):
        assert len(model.blocks[idx].attn.qkv_proj._forward_hooks) == 0
        assert len(model.blocks[idx].attn.out_proj._forward_hooks) == 0

    res = collector.compute_loss(x.device)
    assert res is not None
    assert res.num_qkv == 2 and res.num_out == 2
    total = out.square().mean() + 5.0 * res.loss
    total.backward()
    # Still no lingering hooks or captured tensors after backward replay.
    assert len(collector._captured) == 0
    for idx in range(2):
        assert len(model.blocks[idx].attn.qkv_proj._forward_hooks) == 0
        assert len(model.blocks[idx].attn.out_proj._forward_hooks) == 0


def test_bind_fails_loud_when_no_matching_loras() -> None:
    model = _DummyTransformer(num_blocks=2, dim=8)
    network = _DummyNetwork([])
    collector = H3AttnVidIsoCollector(H3AttnVidIsoConfig(weight=1.0, blocks_spec="0:2"))
    with pytest.raises(ValueError, match="matched 0 LoRA modules"):
        collector.bind(model, network)


def test_rms_mode_and_empty_text_isolation_only_on_empty_role() -> None:
    torch.manual_seed(3)
    model = _DummyTransformer(num_blocks=2, dim=6)
    network = _attach_loras(model, range(1))
    collector = H3AttnVidIsoCollector(
        H3AttnVidIsoConfig(
            weight=15.0,
            q_weight=0.1,
            k_weight=1.0,
            v_weight=1.0,
            out_weight=0.5,
            blocks_spec="0:1",
            loss_mode="rms",
            empty_text_weight=1.5,
        )
    )
    txt_idx = torch.arange(0, 3)
    vid_idx = torch.arange(3, 8)
    x_empty = torch.randn(1, 8, 6)
    x_prompt_a = x_empty.clone()
    x_prompt_b = x_empty.clone()
    # Mutate ONLY prompt text tokens: prompt text must NEVER affect the penalty!
    x_prompt_b[:, :3, :] = torch.randn(1, 3, 6) * 10.0

    # 1. On role="prompt", empty_text is NOT captured -> prompt text mutations have zero effect.
    collector.begin_step()
    with collector.capture(model, network, role="prompt", include_out=False):
        _ = model(x_prompt_a, vid_idx, txt_idx)
    ra = collector.compute_loss(x_empty.device)

    collector.begin_step()
    with collector.capture(model, network, role="prompt", include_out=False):
        _ = model(x_prompt_b, vid_idx, txt_idx)
    rb = collector.compute_loss(x_empty.device)
    assert ra is not None and rb is not None
    assert ra.num_empty_text == 0 and rb.num_empty_text == 0
    assert math.isclose(float(ra.loss.item()), float(rb.loss.item()), rel_tol=1e-6, abs_tol=1e-7)

    # 2. On role="empty", empty_text IS captured and scales linearly (~RMS, not tiny RMS^2).
    collector.begin_step()
    with torch.no_grad(), collector.capture(model, network, role="empty", include_out=True):
        _ = model(x_empty, vid_idx, txt_idx)
    re_res = collector.compute_loss(x_empty.device)
    assert re_res is not None
    assert re_res.num_empty_text == 1  # qkv only on block 0 (never diluted by out_proj)
    assert float(re_res.empty_text_rel_rms.item()) > 0.0
    assert float(re_res.loss.item()) == pytest.approx(
        (2.1 * float(re_res.qkv_loss.item()) + 0.5 * float(re_res.out_loss.item()) + 1.5 * float(re_res.empty_text_loss.item()))
        / 4.1,
        rel=1e-5,
    )
    # Verify smooth RMS gives non-zero finite gradients on LoRA params even at tiny LoRA scale (1e-4).
    with torch.no_grad():
        for lora in network.unet_loras:
            lora.lora_up.weight.mul_(1e-4)
    collector.begin_step()
    with torch.no_grad(), collector.capture(model, network, role="empty", include_out=True):
        _ = model(x_empty, vid_idx, txt_idx)
    r_tiny = collector.compute_loss(x_empty.device)
    assert r_tiny is not None
    r_tiny.loss.backward()
    for lora in network.unet_loras:
        assert lora.lora_up.weight.grad is not None
        assert torch.isfinite(lora.lora_up.weight.grad).all()
        assert lora.lora_up.weight.grad.abs().sum().item() > 1e-6


def test_empty_text_block_rms_concentrates_gradient_on_leaking_block() -> None:
    torch.manual_seed(4)
    model = _DummyTransformer(num_blocks=4, dim=6)
    network = _attach_loras(model, range(4))
    # Only block 0 has large qkv LoRA delta; blocks 1..3 are near zero.
    with torch.no_grad():
        for lora in network.unet_loras:
            if not lora.lora_name.startswith("lora_unet_blocks_0_attn_qkv"):
                lora.lora_up.weight.mul_(1e-3)
    collector = H3AttnVidIsoCollector(
        H3AttnVidIsoConfig(
            weight=35.0,
            q_weight=0.0,
            k_weight=0.0,
            v_weight=0.0,
            out_weight=0.0,
            blocks_spec="0:4",
            loss_mode="rms",
            empty_text_weight=6.0,
        )
    )
    txt_idx = torch.arange(0, 3)
    vid_idx = torch.arange(3, 8)
    x_empty = torch.randn(1, 8, 6)
    collector.begin_step()
    with torch.no_grad(), collector.capture(model, network, role="empty", include_out=True):
        _ = model(x_empty, vid_idx, txt_idx)
    res = collector.compute_loss(x_empty.device)
    assert res is not None
    assert res.num_empty_text == 4  # strictly qkv across 4 blocks
    assert res.num_qkv == 0 and res.num_out == 0
    # Block-wise RMS: loss ≈ rel_rms (within Charbonnier offset 1e-5), NOT 1/4 diluted flat mean.
    assert float(res.empty_text_loss.item()) == pytest.approx(float(res.empty_text_rel_rms.item()), rel=1e-2, abs=1e-4)
    res.loss.backward()
    b0_qkv = [m for m in network.unet_loras if m.lora_name == "lora_unet_blocks_0_attn_qkv_proj"][0]
    b1_qkv = [m for m in network.unet_loras if m.lora_name == "lora_unet_blocks_1_attn_qkv_proj"][0]
    assert b0_qkv.lora_up.weight.grad is not None and b1_qkv.lora_up.weight.grad is not None
    assert b0_qkv.lora_up.weight.grad.norm().item() > 10.0 * b1_qkv.lora_up.weight.grad.norm().item()


def test_capture_and_compute_loss_perform_zero_item_host_syncs(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(5)
    model = _DummyTransformer(num_blocks=2, dim=8)
    network = _attach_loras(model, range(2))
    collector = H3AttnVidIsoCollector(
        H3AttnVidIsoConfig(
            weight=10.0,
            blocks_spec="0:2",
            loss_mode="rms",
            empty_text_weight=1.0,
        )
    )
    txt_idx = torch.arange(0, 3)
    vid_idx = torch.arange(3, 10)
    x = torch.randn(1, 10, 8)

    def _forbid_item(self: torch.Tensor) -> float:
        raise AssertionError("Tensor.item() must not be called during capture or compute_loss")

    collector.begin_step()
    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    with torch.no_grad(), collector.capture(model, network, role="empty", include_out=True):
        _ = model(x, vid_idx, txt_idx)
    res = collector.compute_loss(x.device)
    monkeypatch.undo()

    assert res is not None
    assert res.num_qkv == 2 and res.num_out == 2 and res.num_empty_text == 2
    assert math.isfinite(float(res.loss.item()))


@pytest.mark.parametrize("loss_mode", ["mse", "rms"])
def test_qkv_relative_weights_are_scale_invariant_below_eps(loss_mode: str) -> None:
    torch.manual_seed(6)
    model = _DummyTransformer(num_blocks=2, dim=6)
    network = _attach_loras(model, range(1))
    x = torch.randn(1, 8, 6)
    vid_idx = torch.arange(2, 8)

    col_unit = H3AttnVidIsoCollector(
        H3AttnVidIsoConfig(
            weight=1.0, q_weight=1.0, k_weight=0.0, v_weight=0.0, out_weight=0.0, blocks_spec="0:1", loss_mode=loss_mode
        )
    )
    col_tiny = H3AttnVidIsoCollector(
        H3AttnVidIsoConfig(
            weight=1.0, q_weight=1e-8, k_weight=0.0, v_weight=0.0, out_weight=0.0, blocks_spec="0:1", loss_mode=loss_mode
        )
    )

    col_unit.begin_step()
    with col_unit.capture(model, network, role="prompt", include_out=False):
        _ = model(x, vid_idx)
    res_unit = col_unit.compute_loss(x.device)

    col_tiny.begin_step()
    with col_tiny.capture(model, network, role="prompt", include_out=False):
        _ = model(x, vid_idx)
    res_tiny = col_tiny.compute_loss(x.device)

    assert res_unit is not None and res_tiny is not None
    assert float(res_tiny.qkv_loss.item()) == pytest.approx(float(res_unit.qkv_loss.item()), rel=1e-6, abs=1e-12)
    assert float(res_tiny.loss.item()) == pytest.approx(float(res_unit.loss.item()), rel=1e-6, abs=1e-12)
