"""Fused stochastic BF16 writeback for APOLLO-Mini."""

import triton
import triton.language as tl


@triton.jit
def _apply_scaled_gradient(weights, gradient, scale, seed, size: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    weight = tl.load(weights + idx, idx < size, 0).to(tl.float32)
    grad = tl.load(gradient + idx, idx < size, 0).to(tl.float32)
    result = weight - tl.load(scale) * grad
    bits = result.to(tl.int32, bitcast=True)
    noise = (tl.randint(seed, idx) & 0xFFFF).to(tl.int32)
    result = ((bits + noise) & -65536).to(tl.float32, bitcast=True)
    tl.store(weights + idx, result, idx < size)


def apply_scaled_gradient(parameter, gradient, scale, seed):
    _apply_scaled_gradient[(triton.cdiv(parameter.numel(), 1024),)](parameter, gradient, scale, seed, parameter.numel(), 1024)
