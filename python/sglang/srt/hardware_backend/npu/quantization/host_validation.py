"""Opt-in host validation of checkpoint metadata for simulation backends."""
import os

import torch


def validation_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Read actual tensor data; never substitute a validation result or a scale.

    Bounded transfers also work with VirtualMem's small-copy preservation limit.
    Normal NPU deployments keep the existing device validation unless opted in.
    """
    if os.getenv("SGLANG_MODELSLIM_HOST_VALIDATION", "0") != "1":
        return tensor
    if tensor.device.type == "cpu":
        return tensor.detach()
    if not tensor.is_contiguous():
        raise ValueError("Host scale validation requires contiguous checkpoint scales")
    flat = tensor.detach().view(-1)
    chunk_elements = max(1, (512 * 1024) // tensor.element_size())
    parts = [flat[start:start + chunk_elements].cpu()
             for start in range(0, flat.numel(), chunk_elements)]
    if not parts:
        return torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device="cpu")
    return torch.cat(parts).reshape(tensor.shape)
