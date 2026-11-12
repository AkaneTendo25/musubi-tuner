"""Token-indexed AdaLN modulation with FP32 gradient accumulation."""

from __future__ import annotations

import torch


def gather_adaln(table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Preserve rounded modulation values while reducing repeated-index VJPs in FP32."""
    if table.requires_grad and table.dtype in (torch.bfloat16, torch.float16):
        # Widen the already-rounded table: moving its original cast after the
        # gather would change the projection's gradient rounding boundary.
        # AOTAutograd then gives index_put an FP32 destination, including on
        # devices where Inductor otherwise emits native BF16 atomic additions.
        return table.float()[indices].to(table.dtype)
    return table[indices]
