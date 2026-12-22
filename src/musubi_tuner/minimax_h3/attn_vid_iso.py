"""Video-token & empty-text attention isolation regularizer for MiniMax H3 LoRA training.

Penalises LoRA output deltas ``BAh`` on detached video-token activations (and
optionally detached empty-prompt text activations on the ``empty`` branch) inside
early transformer attention projections (``qkv_proj`` and ``out_proj``),
normalised by token count and the corresponding base-projection energy.

Design invariants:
- Inputs ``h`` are strictly detached (``h.detach()``) so upstream blocks cannot
  learn to game or route around the penalty.
- Forward hooks are installed only for the duration of an explicit forward pass
  and removed in ``finally:`` before ``backward()``, preventing checkpoint-replay
  double counting and keeping zero overhead when disabled.
- Prompt text tokens are NEVER penalised, so early attention LoRAs are driven to
  align with prompt-specific text subspaces rather than video or empty-text tokens.
- Works identically across plain BF16, FP8, ConvRot INT8 fused LoRA epilogues,
  opaque/cached attention branches, and H2D block swapping.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import re
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

_LORA_ATTN_RE = re.compile(r"(?:^|[_./])blocks[_./](\d+)[_./]attn[_./](qkv_proj|out_proj)$")
_CHARBONNIER_EPS = 1e-10
_CHARBONNIER_OFFSET = math.sqrt(_CHARBONNIER_EPS)


@dataclass(frozen=True)
class H3AttnVidIsoConfig:
    weight: float
    q_weight: float = 0.1
    k_weight: float = 1.0
    v_weight: float = 1.0
    out_weight: float = 0.5
    blocks_spec: str = "0:10"
    max_tokens: int = 256
    out_mode: str = "empty"
    loss_mode: str = "mse"  # "mse" or "rms" (smooth Charbonnier relative RMS)
    empty_text_weight: float = 0.0


@dataclass(frozen=True)
class H3AttnVidIsoResult:
    loss: torch.Tensor
    qkv_loss: torch.Tensor
    out_loss: torch.Tensor
    empty_text_loss: torch.Tensor
    qkv_rel_rms: torch.Tensor
    out_rel_rms: torch.Tensor
    empty_text_rel_rms: torch.Tensor
    num_qkv: int
    num_out: int
    num_empty_text: int


def parse_attn_vid_iso_weights(spec: str) -> tuple[float, float, float, float]:
    """Parse ``q,k,v,out`` non-negative relative weights."""
    parts = [part.strip() for part in str(spec).split(",")]
    if len(parts) != 4:
        raise ValueError(f"--h3_attn_vid_iso_qkv_out_weights must be 4 comma-separated numbers (q,k,v,out), got {spec!r}")
    values = []
    for part in parts:
        try:
            value = float(part)
        except ValueError as exc:
            raise ValueError(f"--h3_attn_vid_iso_qkv_out_weights contains non-numeric entry {part!r}") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"--h3_attn_vid_iso_qkv_out_weights entries must be finite and >= 0, got {value}")
        values.append(value)
    if sum(values) <= 0.0:
        raise ValueError("--h3_attn_vid_iso_qkv_out_weights must have positive total weight")
    return (values[0], values[1], values[2], values[3])


def parse_attn_vid_iso_blocks(spec: str, num_blocks: int) -> tuple[int, ...]:
    """Parse block selector: ``all``, slice ``start:end``, or comma list ``0,1,2``."""
    if num_blocks <= 0:
        raise ValueError(f"num_blocks must be positive, got {num_blocks}")
    text = str(spec).strip().lower()
    if not text:
        raise ValueError("--h3_attn_vid_iso_blocks must not be empty")
    if text == "all":
        return tuple(range(num_blocks))
    indices: list[int] = []
    seen: set[int] = set()
    for token in text.split(","):
        item = token.strip()
        if not item:
            continue
        if ":" in item:
            bounds = item.split(":")
            if len(bounds) != 2:
                raise ValueError(f"Invalid block range {item!r} in --h3_attn_vid_iso_blocks")
            start = int(bounds[0]) if bounds[0].strip() else 0
            end = int(bounds[1]) if bounds[1].strip() else num_blocks
            if start < 0 or end > num_blocks or start >= end:
                raise ValueError(f"Block range {item!r} out of bounds for {num_blocks} blocks in --h3_attn_vid_iso_blocks")
            for idx in range(start, end):
                if idx not in seen:
                    seen.add(idx)
                    indices.append(idx)
        else:
            idx = int(item)
            if idx < 0 or idx >= num_blocks:
                raise ValueError(f"Block index {idx} out of bounds for {num_blocks} blocks")
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
    if not indices:
        raise ValueError(f"--h3_attn_vid_iso_blocks selected no blocks: {spec!r}")
    return tuple(sorted(indices))


def _unwrap_lora_delta(lora_mod: Any, h: torch.Tensor) -> torch.Tensor:
    """Compute differentiable LoRA delta ``scale * multiplier * B(A(h))`` in fp32."""
    scale = float(getattr(lora_mod, "multiplier", 1.0)) * float(getattr(lora_mod, "scale", 1.0))
    split_dims = getattr(lora_mod, "split_dims", None)
    effective_down = getattr(lora_mod, "effective_down_weight", None)
    if split_dims is None:
        down_mod = lora_mod.lora_down
        up_mod = lora_mod.lora_up
        down_w = effective_down(down_mod) if callable(effective_down) else down_mod.weight
        up_w = up_mod.weight
        h_cast = h.to(device=down_w.device, dtype=down_w.dtype)
        lx = F.linear(h_cast, down_w)
        delta = F.linear(lx.to(dtype=up_w.dtype), up_w)
    else:
        chunks = []
        for down_mod, up_mod in zip(lora_mod.lora_down, lora_mod.lora_up, strict=True):
            down_w = effective_down(down_mod) if callable(effective_down) else down_mod.weight
            up_w = up_mod.weight
            h_cast = h.to(device=down_w.device, dtype=down_w.dtype)
            lx = F.linear(h_cast, down_w)
            chunks.append(F.linear(lx.to(dtype=up_w.dtype), up_w))
        delta = torch.cat(chunks, dim=-1)
    return delta.float() * scale


def _subsample_indices(indices: torch.Tensor, max_tokens: int) -> torch.Tensor:
    idx = indices.reshape(-1)
    n = int(idx.numel())
    if max_tokens <= 0 or n <= max_tokens:
        return idx
    positions = torch.linspace(0, n - 1, steps=max_tokens, device=idx.device).round().long()
    return idx.index_select(0, positions)


def _shape_ratio(ratio_sq: torch.Tensor, loss_mode: str) -> torch.Tensor:
    if loss_mode == "rms":
        return torch.sqrt(ratio_sq + _CHARBONNIER_EPS) - _CHARBONNIER_OFFSET
    return ratio_sq


@dataclass
class _TargetBinding:
    block_index: int
    kind: str  # "qkv" or "out"
    linear: nn.Module
    lora: Any


@dataclass
class _CapturedActivation:
    binding: _TargetBinding
    role: str  # "empty" or "prompt"
    token_group: str  # "video" or "empty_text"
    h_tok: torch.Tensor
    energies: tuple[torch.Tensor, ...]
    token_mask: torch.Tensor | None = None


class H3AttnVidIsoCollector:
    """Collects detached video/empty-text activations and computes the isolation penalty."""

    def __init__(self, config: H3AttnVidIsoConfig) -> None:
        if config.loss_mode not in ("mse", "rms"):
            raise ValueError(f"loss_mode must be 'mse' or 'rms', got {config.loss_mode!r}")
        if not math.isfinite(config.empty_text_weight) or config.empty_text_weight < 0.0:
            raise ValueError(f"empty_text_weight must be finite and >= 0, got {config.empty_text_weight}")
        self.config = config
        self._bindings: list[_TargetBinding] | None = None
        self._captured: list[_CapturedActivation] = []
        self._captured_roles: set[tuple[str, str, int, str]] = set()
        self._eps = 1e-6

    def bind(self, transformer: nn.Module, network: Any) -> int:
        """Resolve targeted ``blocks.<i>.attn.{qkv_proj,out_proj}`` LoRA modules once."""
        blocks = getattr(transformer, "blocks", None)
        if blocks is None:
            raise ValueError("H3AttnVidIsoCollector requires a transformer with .blocks")
        target_blocks = set(parse_attn_vid_iso_blocks(self.config.blocks_spec, len(blocks)))

        linear_by_id: dict[int, tuple[int, str, nn.Module]] = {}
        linear_by_key: dict[tuple[int, str], nn.Module] = {}
        for idx in sorted(target_blocks):
            attn = getattr(blocks[idx], "attn", None)
            if attn is None:
                continue
            for kind, attr in (("qkv", "qkv_proj"), ("out", "out_proj")):
                linear = getattr(attn, attr, None)
                if linear is not None:
                    linear_by_id[id(linear)] = (idx, kind, linear)
                    linear_by_key[(idx, kind)] = linear

        unet_loras = list(getattr(network, "unet_loras", ()) or ())
        bindings: list[_TargetBinding] = []
        seen_keys: set[tuple[int, str]] = set()
        for lora_mod in unet_loras:
            base_module = getattr(getattr(lora_mod, "org_forward", None), "__self__", None)
            matched = linear_by_id.get(id(base_module)) if base_module is not None else None
            if matched is None:
                lora_name = str(getattr(lora_mod, "lora_name", ""))
                if "token_refiner" not in lora_name and "refiner" not in lora_name:
                    m = _LORA_ATTN_RE.search(lora_name)
                    if m is not None:
                        idx = int(m.group(1))
                        kind = "qkv" if m.group(2) == "qkv_proj" else "out"
                        linear = linear_by_key.get((idx, kind))
                        if linear is not None:
                            matched = (idx, kind, linear)
            if matched is None:
                continue
            idx, kind, linear = matched
            if (idx, kind) in seen_keys:
                continue
            seen_keys.add((idx, kind))
            bindings.append(_TargetBinding(block_index=idx, kind=kind, linear=linear, lora=lora_mod))

        if not bindings:
            raise ValueError(
                f"--h3_attn_vid_iso_weight > 0 matched 0 LoRA modules in blocks={self.config.blocks_spec!r}; "
                "ensure LoRA targets blocks.<idx>.attn.{qkv_proj,out_proj}."
            )
        bindings.sort(key=lambda item: (item.block_index, 0 if item.kind == "qkv" else 1))
        self._bindings = bindings
        return len(bindings)

    def begin_step(self) -> None:
        self._captured.clear()
        self._captured_roles.clear()

    def clear_step(self) -> None:
        self._captured.clear()
        self._captured_roles.clear()

    def has_role(self, role: str) -> bool:
        return any(r == role for (r, _, _, _) in self._captured_roles)

    @contextmanager
    def capture(
        self,
        transformer: nn.Module,
        network: Any,
        *,
        role: str,
        include_out: bool,
        video_indices: torch.Tensor | None = None,
        text_indices: torch.Tensor | None = None,
    ) -> Iterator[None]:
        if self._bindings is None:
            self.bind(transformer, network)
        assert self._bindings is not None

        explicit_vid = video_indices
        explicit_txt = text_indices
        capture_empty_text = role == "empty" and self.config.empty_text_weight > 0.0
        handles: list[Any] = []
        sub_idx_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor | None]] = {}

        def _record_group(
            binding: _TargetBinding,
            token_group: str,
            raw_idx: torch.Tensor | None,
            is_implicit: bool,
            x: torch.Tensor,
            y: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
        ) -> None:
            key = (role, token_group, binding.block_index, binding.kind)
            if key in self._captured_roles:
                return
            if raw_idx is None or raw_idx.numel() == 0:
                return
            seq_len = x.shape[1]
            if is_implicit:
                last_seq_len = getattr(transformer, "_last_seq_len", None)
                if last_seq_len is not None and int(last_seq_len) != seq_len:
                    return
            cache_key = (id(raw_idx), x.device)
            cached_sub = sub_idx_cache.get(cache_key)
            if cached_sub is None:
                idx = raw_idx.reshape(-1)
                if idx.device != x.device or idx.dtype != torch.long:
                    idx = idx.to(device=x.device, dtype=torch.long)
                n = int(idx.numel())
                if self.config.max_tokens <= 0 or n <= self.config.max_tokens:
                    sub_pos = None
                    sub_idx = idx
                else:
                    sub_pos = torch.linspace(0, n - 1, steps=self.config.max_tokens, device=idx.device).round().long()
                    sub_idx = idx.index_select(0, sub_pos)
                sub_idx_cache[cache_key] = (sub_idx, sub_pos)
            else:
                sub_idx, sub_pos = cached_sub
            h_tok = x.index_select(1, sub_idx).detach().clone()
            y_tok = y.index_select(1, sub_idx).float()
            mask_f: torch.Tensor | None = None
            if valid_mask is not None:
                m = valid_mask.to(device=x.device, dtype=torch.bool)
                if sub_pos is not None:
                    m = m.index_select(-1, sub_pos)
                if m.ndim == 1:
                    m = m[None, :].expand(x.shape[0], -1)
                h_tok = h_tok.masked_fill(~m.unsqueeze(-1), 0)
                mask_f = m.to(dtype=torch.float32).unsqueeze(-1)
            if binding.kind == "qkv":
                yq, yk, yv = y_tok.chunk(3, dim=-1)
                if mask_f is not None:
                    denom = mask_f.sum().clamp_min(1.0) * yq.shape[-1]
                    energies = (
                        (yq.square() * mask_f).sum().div(denom).clamp_min(self._eps),
                        (yk.square() * mask_f).sum().div(denom).clamp_min(self._eps),
                        (yv.square() * mask_f).sum().div(denom).clamp_min(self._eps),
                    )
                else:
                    energies = (
                        yq.square().mean().clamp_min(self._eps),
                        yk.square().mean().clamp_min(self._eps),
                        yv.square().mean().clamp_min(self._eps),
                    )
            else:
                if mask_f is not None:
                    denom = mask_f.sum().clamp_min(1.0) * y_tok.shape[-1]
                    energies = ((y_tok.square() * mask_f).sum().div(denom).clamp_min(self._eps),)
                else:
                    energies = (y_tok.square().mean().clamp_min(self._eps),)
            self._captured_roles.add(key)
            self._captured.append(
                _CapturedActivation(
                    binding=binding,
                    role=role,
                    token_group=token_group,
                    h_tok=h_tok,
                    energies=energies,
                    token_mask=mask_f,
                )
            )

        def _make_hook(binding: _TargetBinding):
            def _hook(_module: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                if not inp or not isinstance(inp[0], torch.Tensor) or not isinstance(out, torch.Tensor):
                    return
                if inp[0].ndim != 3 or out.ndim != 3:
                    return
                with torch.no_grad():
                    x = inp[0].detach()
                    y = out.detach()
                    raw_vid = explicit_vid if explicit_vid is not None else getattr(transformer, "_last_video_indices", None)
                    _record_group(binding, "video", raw_vid, explicit_vid is None, x, y)
                    if capture_empty_text and binding.kind == "qkv":
                        raw_txt = explicit_txt if explicit_txt is not None else getattr(transformer, "_last_text_indices", None)
                        valid_txt_mask: torch.Tensor | None = None
                        if explicit_txt is None and raw_txt is not None:
                            txt_pad = getattr(transformer, "_last_text_is_padding", None)
                            if (
                                isinstance(txt_pad, torch.Tensor)
                                and txt_pad.ndim in (1, 2)
                                and txt_pad.shape[-1] == raw_txt.numel()
                                and (txt_pad.ndim == 1 or txt_pad.shape[0] == x.shape[0])
                            ):
                                valid_txt_mask = ~txt_pad
                        _record_group(binding, "empty_text", raw_txt, explicit_txt is None, x, y, valid_mask=valid_txt_mask)

            return _hook

        for binding in self._bindings:
            if binding.kind == "out" and (not include_out or self.config.out_weight <= 0.0):
                continue
            if (
                binding.kind == "qkv"
                and (self.config.q_weight + self.config.k_weight + self.config.v_weight) <= 0.0
                and not capture_empty_text
            ):
                continue
            handles.append(binding.linear.register_forward_hook(_make_hook(binding)))

        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def compute_loss(self, device: torch.device) -> H3AttnVidIsoResult | None:
        if not self._captured:
            return None
        cfg = self.config
        qkv_by_role: dict[str, list[torch.Tensor]] = {}
        qkv_unweighted_ratios: list[torch.Tensor] = []
        out_by_role: dict[str, list[torch.Tensor]] = {}
        out_ratios: list[torch.Tensor] = []
        empty_text_ratios: list[torch.Tensor] = []

        w_qkv = cfg.q_weight + cfg.k_weight + cfg.v_weight
        for rec in self._captured:
            lora_mod = rec.binding.lora
            if not getattr(lora_mod, "enabled", True):
                continue
            delta = _unwrap_lora_delta(lora_mod, rec.h_tok)
            if rec.token_group == "empty_text":
                if rec.binding.kind == "qkv":
                    dq, dk, dv = delta.chunk(3, dim=-1)
                    e0 = rec.energies[0].to(device=delta.device, dtype=torch.float32)
                    e1 = rec.energies[1].to(device=delta.device, dtype=torch.float32)
                    e2 = rec.energies[2].to(device=delta.device, dtype=torch.float32)
                    if rec.token_mask is not None:
                        mask_f = rec.token_mask.to(device=delta.device, dtype=torch.float32)
                        denom = mask_f.sum().clamp_min(1.0) * dq.shape[-1]
                        rq = (dq.square() * mask_f).sum().div(denom) / e0
                        rk = (dk.square() * mask_f).sum().div(denom) / e1
                        rv = (dv.square() * mask_f).sum().div(denom) / e2
                    else:
                        rq = dq.square().mean() / e0
                        rk = dk.square().mean() / e1
                        rv = dv.square().mean() / e2
                    empty_text_ratios.append((rq + rk + rv) / 3.0)
                continue

            if rec.binding.kind == "qkv":
                if w_qkv <= 0.0:
                    continue
                dq, dk, dv = delta.chunk(3, dim=-1)
                e0 = rec.energies[0].to(device=delta.device, dtype=torch.float32)
                e1 = rec.energies[1].to(device=delta.device, dtype=torch.float32)
                e2 = rec.energies[2].to(device=delta.device, dtype=torch.float32)
                rq = dq.square().mean() / e0
                rk = dk.square().mean() / e1
                rv = dv.square().mean() / e2
                weighted = (
                    cfg.q_weight * _shape_ratio(rq, cfg.loss_mode)
                    + cfg.k_weight * _shape_ratio(rk, cfg.loss_mode)
                    + cfg.v_weight * _shape_ratio(rv, cfg.loss_mode)
                ) / w_qkv
                qkv_by_role.setdefault(rec.role, []).append(weighted)
                qkv_unweighted_ratios.append((rq + rk + rv) / 3.0)
            else:
                if cfg.out_weight <= 0.0:
                    continue
                e0 = rec.energies[0].to(device=delta.device, dtype=torch.float32)
                ro = delta.square().mean() / e0
                out_by_role.setdefault(rec.role, []).append(_shape_ratio(ro, cfg.loss_mode))
                out_ratios.append(ro)

        self.clear_step()
        if not qkv_by_role and not out_by_role and not empty_text_ratios:
            return None

        zero = torch.zeros((), device=device, dtype=torch.float32)
        if qkv_by_role:
            role_means = [torch.stack(vals).mean() for vals in qkv_by_role.values()]
            qkv_loss = torch.stack(role_means).mean()
            qkv_rel_rms = torch.stack(qkv_unweighted_ratios).mean().clamp_min(0.0).sqrt().detach()
            num_qkv = sum(len(v) for v in qkv_by_role.values())
        else:
            qkv_loss = zero
            qkv_rel_rms = zero
            num_qkv = 0

        if out_by_role:
            role_means = [torch.stack(vals).mean() for vals in out_by_role.values()]
            out_loss = torch.stack(role_means).mean()
            out_rel_rms = torch.stack(out_ratios).mean().clamp_min(0.0).sqrt().detach()
            num_out = sum(len(v) for v in out_by_role.values())
        else:
            out_loss = zero
            out_rel_rms = zero
            num_out = 0

        if empty_text_ratios:
            # Block-wise RMS aggregation: sqrt(mean_b(r_b) + eps) - offset in rms mode
            # concentrates gradient on whichever block (e.g. b00) leaks empty-text delta
            # instead of diluting b00 by 1/N across quiet deeper blocks.
            empty_text_mean_sq = torch.stack(empty_text_ratios).mean()
            empty_text_loss = _shape_ratio(empty_text_mean_sq, cfg.loss_mode)
            empty_text_rel_rms = empty_text_mean_sq.clamp_min(0.0).sqrt().detach()
            num_empty_text = len(empty_text_ratios)
        else:
            empty_text_loss = zero
            empty_text_rel_rms = zero
            num_empty_text = 0

        total_w = (
            (w_qkv if num_qkv > 0 else 0.0)
            + (cfg.out_weight if num_out > 0 else 0.0)
            + (cfg.empty_text_weight if num_empty_text > 0 else 0.0)
        )
        if total_w <= 0.0:
            return None
        combined = (
            (w_qkv * qkv_loss if num_qkv > 0 else 0.0)
            + (cfg.out_weight * out_loss if num_out > 0 else 0.0)
            + (cfg.empty_text_weight * empty_text_loss if num_empty_text > 0 else 0.0)
        ) / total_w

        return H3AttnVidIsoResult(
            loss=combined,
            qkv_loss=qkv_loss.detach(),
            out_loss=out_loss.detach(),
            empty_text_loss=empty_text_loss.detach(),
            qkv_rel_rms=qkv_rel_rms,
            out_rel_rms=out_rel_rms,
            empty_text_rel_rms=empty_text_rel_rms,
            num_qkv=num_qkv,
            num_out=num_out,
            num_empty_text=num_empty_text,
        )
