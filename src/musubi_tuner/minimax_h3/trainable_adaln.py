"""Eager H3 AdaLN with disjoint FP32 partials for repeated modulation indices."""

import torch
from torch.autograd.function import once_differentiable

from .perf_telemetry import record_fallback
from .triton_kernels import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _forward(X, B, G, W, H, S, I, R, Y, Inv, gs, hs, ss, n, eps, D: tl.constexpr, BLOCK: tl.constexpr, FMA: tl.constexpr):
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < D
        pos = row * D + d
        t = tl.load(I + row % n).to(tl.int64)
        x = tl.load(X + pos, mask, 0.0).to(tl.float32)
        if B is not None:
            b = tl.load(B + pos, mask, 0.0).to(tl.float32)
            g = tl.load(G + t * gs + d, mask, 0.0).to(tl.float32)
            if FMA:
                x = tl.fma(b, g, x)
            else:
                x = x + (b * g).to(X.dtype.element_ty).to(tl.float32)
            x = x.to(X.dtype.element_ty).to(tl.float32)
            tl.store(R + pos, x, mask)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        tl.store(Inv + row, inv)
        w = tl.load(W + d, mask, 0.0).to(tl.float32)
        h = tl.load(H + t * hs + d, mask, 0.0).to(tl.float32)
        s = tl.load(S + t * ss + d, mask, 0.0).to(tl.float32)
        norm = (x * inv * w).to(X.dtype.element_ty).to(tl.float32)
        factor = (1.0 + s).to(X.dtype.element_ty).to(tl.float32)
        if FMA:
            y = tl.fma(norm, factor, h)
        else:
            y = (norm * factor).to(X.dtype.element_ty).to(tl.float32) + h
        tl.store(Y + pos, y, mask)

    @triton.jit
    def _row_vjp(R, W, S, G, I, Inv, DY, DR, DX, DB, ss, gs, n, D: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        mask = d < D
        pos = row * D + d
        t = tl.load(I + row % n).to(tl.int64)
        inv = tl.load(Inv + row)
        x = tl.load(R + pos, mask, 0.0).to(tl.float32) * inv
        w = tl.load(W + d, mask, 0.0).to(tl.float32)
        s = tl.load(S + t * ss + d, mask, 0.0).to(tl.float32)
        dy = tl.load(DY + pos, mask, 0.0)
        dn = (dy * (1.0 + s).to(dy.dtype)).to(dy.dtype).to(tl.float32) * w
        dx = ((dn - x * (tl.sum(dn * x, 0) / D)) * inv).to(dy.dtype)
        if DR is not None:
            dx = (dx + tl.load(DR + pos, mask, 0.0)).to(dy.dtype)
        tl.store(DX + pos, dx, mask)
        if DB is not None:
            tl.store(DB + pos, dx * tl.load(G + t * gs + d, mask, 0.0), mask)

    @triton.jit
    def _partials(
        R,
        W,
        S,
        B,
        Inv,
        DY,
        DX,
        Order,
        Bounds,
        Owners,
        P,
        ss,
        D: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
        TILE: tl.constexpr,
        WEIGHT: tl.constexpr,
        SHIFT: tl.constexpr,
        SCALE: tl.constexpr,
        GATE: tl.constexpr,
    ):
        slot = tl.program_id(0).to(tl.int64)
        d = tl.program_id(1) * TILE + tl.arange(0, TILE)
        t = tl.load(Owners + slot)
        start = tl.load(Bounds + t)
        end = tl.load(Bounds + t + 1)
        k = start + (slot - t - start // M) * M + tl.arange(0, M)
        row = tl.load(Order + k, k < end, 0)
        mask = (k[:, None] < end) & (d[None, :] < D)
        pos = row[:, None] * D + d[None, :]
        out = slot * D + d
        dy = tl.load(DY + pos, mask, 0.0)
        if WEIGHT or SCALE:
            inv = tl.load(Inv + row, k < end, 0.0)
            x = tl.load(R + pos, mask, 0.0).to(tl.float32) * inv[:, None]
        if WEIGHT:
            s = tl.load(S + t * ss + d, d < D, 0.0).to(tl.float32)
            dn = (dy * (1.0 + s).to(dy.dtype)[None, :]).to(dy.dtype)
            tl.store(P + out, tl.sum(dn.to(tl.float32) * x, 0), d < D)
        if SHIFT:
            tl.store(P + (N + slot) * D + d, tl.sum(dy.to(tl.float32), 0), d < D)
        if SCALE:
            w = tl.load(W + d, d < D, 0.0).to(tl.float32)
            norm = (x * w[None, :]).to(dy.dtype)
            tl.store(P + (2 * N + slot) * D + d, tl.sum((dy * norm).to(dy.dtype).to(tl.float32), 0), d < D)
        if GATE:
            dg = tl.load(DX + pos, mask, 0.0) * tl.load(B + pos, mask, 0.0)
            tl.store(P + (3 * N + slot) * D + d, tl.sum(dg.to(dy.dtype).to(tl.float32), 0), d < D)

    @triton.jit
    def _finish(P, Starts, Out, D: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
        t = tl.program_id(0)
        d = tl.program_id(1) * TILE + tl.arange(0, TILE)
        if Starts is None:
            lo = 0
            hi = N
        else:
            lo = tl.load(Starts + t)
            hi = tl.load(Starts + t + 1)
        acc = tl.zeros((16, TILE), tl.float32)
        for i in tl.range(lo, hi, 16):
            rows = i + tl.arange(0, 16)
            acc += tl.load(P + rows[:, None] * D + d[None, :], (rows[:, None] < hi) & (d[None, :] < D), 0.0)
        tl.store(Out + t.to(tl.int64) * D + d, tl.sum(acc, 0), d < D)


def _segments(indices, rows, tables, chunk):
    # Reserve floor(end/chunk) - floor(start/chunk) + 1 slots for each key.
    # This upper bound telescopes to a host-known size even for empty keys.
    flat = indices.reshape(-1)
    if flat.numel() != rows:
        flat = flat.repeat(rows // flat.numel())
    keys, order = flat.sort(stable=True)
    ids = torch.arange(tables + 1, device=flat.device, dtype=flat.dtype)
    bounds = torch.searchsorted(keys, ids)
    starts = bounds // chunk + ids
    slots = torch.arange(rows // chunk + tables, device=flat.device)
    owners = torch.searchsorted(starts, slots, right=True) - 1
    return order, bounds, starts, owners


class _TrainableAdaLN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, branch, gate, weight, shift, scale, indices, eps, fma):
        width = x.shape[-1]
        rows = x.numel() // width
        residual = torch.empty_like(x) if branch is not None else x
        y = torch.empty_like(x)
        inv = torch.empty(rows, device=x.device, dtype=torch.float32)
        ctx.gs = gate.stride(0) if gate is not None else 0
        ctx.branch_dtype = branch.dtype if branch is not None else None
        ctx.block = triton.next_power_of_2(width)
        _forward[(rows,)](
            x,
            branch,
            gate,
            weight,
            shift,
            scale,
            indices,
            residual,
            y,
            inv,
            ctx.gs,
            shift.stride(0),
            scale.stride(0),
            indices.numel(),
            float(eps),
            width,
            ctx.block,
            fma,
            enable_fp_fusion=fma,
            num_warps=8,
        )
        ctx.save_for_backward(
            residual,
            branch if ctx.needs_input_grad[2] else None,
            gate if ctx.needs_input_grad[1] else None,
            weight,
            scale,
            indices,
            inv,
        )
        ctx.set_materialize_grads(False)
        return (residual if branch is not None else None), y

    @staticmethod
    @once_differentiable
    def backward(ctx, dr, dy):
        r, branch, gate, w, s, indices, inv = ctx.saved_tensors
        nx, nb, ng, nw, nh, ns = ctx.needs_input_grad[:6]
        tables, width = s.shape
        rows = inv.numel()
        dy = dy.contiguous() if dy is not None else torch.zeros_like(r)
        dx = db = dg = dw = dh = ds = None
        if nx or nb or ng:
            dx = torch.empty_like(r)
            db = torch.empty_like(r, dtype=ctx.branch_dtype) if nb else None
            _row_vjp[(rows,)](
                r,
                w,
                s,
                gate,
                indices,
                inv,
                dy,
                dr.contiguous() if dr is not None else None,
                dx,
                db,
                s.stride(0),
                ctx.gs,
                indices.numel(),
                width,
                ctx.block,
                num_warps=8,
            )
        if nw or nh or ns or ng:
            chunk, tile = 32, 64
            order, bounds, starts, owners = _segments(indices, rows, tables, chunk)
            slots = owners.numel()
            partials = torch.empty((4 if ng else 3, slots, width), device=r.device, dtype=torch.float32)
            tiles = triton.cdiv(width, tile)
            _partials[(slots, tiles)](
                r,
                w,
                s,
                branch,
                inv,
                dy,
                dx,
                order,
                bounds,
                owners,
                partials,
                s.stride(0),
                width,
                chunk,
                slots,
                tile,
                nw,
                nh,
                ns,
                ng,
            )

            def finish(channel, is_weight=False):
                out = torch.empty_like(w) if is_weight else s.new_empty(s.shape)
                _finish[(1 if is_weight else tables, tiles)](
                    partials[channel], None if is_weight else starts, out, width, slots, tile
                )
                return out

            dw = finish(0, True) if nw else None
            dh = finish(1) if nh else None
            ds = finish(2) if ns else None
            dg = finish(3) if ng else None
        return dx if nx else None, db, dg, dw, dh, ds, None, None, None


def fallback_reason(x, weight, shift, scale, indices, branch=None, gate=None):
    if torch.compiler.is_compiling():
        return "compiling"
    if x.device.type != "cuda":
        return "non_cuda"
    if not HAS_TRITON:
        return "no_triton"
    if x.ndim != 3 or not x.numel() or x.shape[-1] > 8192 or x.numel() >= 2**31:
        return "shape"
    batch, seq, width = x.shape
    if weight.shape != (width,) or shift.ndim != 2 or not shift.numel() or shift.shape != scale.shape or shift.shape[1] != width:
        return "shape"
    if (branch is None) != (gate is None) or (branch is not None and (branch.shape != x.shape or gate.shape != shift.shape)):
        return "shape"
    tables = (shift, scale) if gate is None else (shift, scale, gate)
    dense = (x, weight) if branch is None else (x, weight, branch)
    if any(v.device != x.device for v in (*dense, *tables, indices)):
        return "device_mismatch"
    # CUDA autocast can promote the refiner's final RMSNorm and thus the entire
    # residual stream to FP32. Keep it there, including its modulation tables.
    mixed = (
        x.dtype == torch.float32
        and weight.dtype == torch.bfloat16
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and (branch is None or branch.dtype == torch.bfloat16)
        and all(v.dtype == x.dtype for v in tables)
    )
    if not mixed and (x.dtype not in (torch.float16, torch.bfloat16) or any(v.dtype != x.dtype for v in (*dense, *tables))):
        return "dtype"
    if indices.shape not in ((seq,), (batch, seq)) or indices.dtype not in (torch.int32, torch.int64):
        return "indices"
    if any(not v.is_contiguous() for v in (*dense, indices)) or any(v.stride(1) != 1 for v in tables):
        return "stride"
    return None


def try_trainable_adaln(x, weight, shift, scale, indices, eps, *, branch=None, gate=None, fma=True):
    """Use trusted H3 modality indices, as in the frozen indexed kernel."""
    reason = fallback_reason(x, weight, shift, scale, indices, branch, gate)
    if reason is not None:
        if reason != "compiling":
            record_fallback("trainable_adaln", reason, unexpected=reason != "non_cuda")
        return None
    with torch.cuda.device(x.device):
        residual, y = _TrainableAdaLN.apply(x, branch, gate, weight, shift, scale, indices, eps, fma)
    return y if branch is None else (residual, y)
