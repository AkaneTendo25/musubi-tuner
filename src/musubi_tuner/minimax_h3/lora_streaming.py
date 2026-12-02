"""Preserve H2D ring backward hook order at a frozen LoRA prefix."""

import torch

from musubi_tuner.modules.custom_offloading_utils import LoRAStreamOffloader


def _require_boundary_gradient(adapters):
    def hook(_block, inputs):
        value, *rest = inputs
        if torch.is_grad_enabled() and not value.requires_grad and any(adapter.enabled for adapter in adapters):
            # A full backward hook otherwise fires on the output before checkpoint replay.
            return (value.detach().requires_grad_(), *rest)
        return None

    return hook


def install_lora_streaming_boundaries(transformer, network) -> None:
    offloader = getattr(transformer, "offloader", None)
    if not isinstance(offloader, LoRAStreamOffloader):
        return

    adapters_by_target = {}
    for adapter in getattr(network, "unet_loras", ()):
        target = getattr(getattr(adapter, "org_forward", None), "__self__", None)
        if target is not None and any(parameter.requires_grad for parameter in adapter.parameters()):
            adapters_by_target.setdefault(id(target), []).append(adapter)

    for index, block in enumerate(transformer.blocks):
        if not (offloader.is_stream[index] or (index > 0 and offloader.is_stream[index - 1])):
            continue
        adapters = tuple(adapter for layer in block.modules() for adapter in adapters_by_target.get(id(layer), ()))
        if adapters:
            handle = block.register_forward_pre_hook(_require_boundary_gradient(adapters), prepend=True)
            offloader.remove_handles.append(handle)
