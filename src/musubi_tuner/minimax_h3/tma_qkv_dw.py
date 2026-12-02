"""SM120 BF16 QKV weight gradient using row-major TMA loads."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

BLOCK_M, BLOCK_N, BLOCK_K = 64, 256, 32


@triton.jit
def _weight_grad(
    dy, x, out, m: tl.constexpr, n: tl.constexpr, k: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr
):
    p = tl.program_id(0)
    nt: tl.constexpr = tl.cdiv(n, bn)
    row, col = (p // nt) * bm, (p % nt) * bn
    acc = tl.full((bm, bn), 0, tl.float32)
    for kk in tl.range(tl.cdiv(k, bk), num_stages=3):
        x_tile = x.load([kk * bk, col])
        dy_tile = dy.load([kk * bk, row])
        acc = tl.dot(tl.trans(dy_tile), x_tile, acc)
    rr = row + tl.arange(0, bm)
    cc = col + tl.arange(0, bn)
    tl.store(out + rr[:, None] * n + cc[None, :], acc, (rr[:, None] < m) & (cc[None, :] < n))


def weight_grad(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    tokens, outputs = dy.shape
    inputs = x.shape[1]
    bm, bn, bk = BLOCK_M, BLOCK_N, BLOCK_K
    grad = dy.new_empty((outputs, inputs))
    with torch.cuda.device(dy.device):
        desc_dy = TensorDescriptor.from_tensor(dy, [bk, bm])
        desc_x = TensorDescriptor.from_tensor(x, [bk, bn])
        _weight_grad[(triton.cdiv(outputs, bm) * triton.cdiv(inputs, bn),)](
            desc_dy,
            desc_x,
            grad,
            outputs,
            inputs,
            tokens,
            bm,
            bn,
            bk,
            num_warps=4,
            num_stages=3,
        )
    return grad
