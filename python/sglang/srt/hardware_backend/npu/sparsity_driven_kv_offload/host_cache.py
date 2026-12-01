"""External host-DRAM KV cache backed by device-visible shared memory.

This is the local counterpart of the remote Pool: full-history KV lives in host
DRAM, allocated through ``create_shm_tensor`` so the device can address it with
the returned ``dev_ptr``. Only rows selected by the sparse plan are gathered
into device staging before SFA, so HBM holds just the resident working set.

No remote pool, URMA or ``RaCustomChannel`` dependency is involved here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Packed C8 KV row width (FP8 latent + scale tail), shared with the native ABI.
C8_ROW_BYTES = 656


def load_shm_tensor():
    """Resolve ``create_shm_tensor``/``free_shm`` from sgl-kernel-npu lazily."""
    try:
        from sgl_kernel_npu.sparsity_driven_kv_offload import (
            create_shm_tensor,
            free_shm,
        )
    except ImportError as error:  # pragma: no cover - hardware package is optional
        raise RuntimeError(
            "Local host KV cache requires an sgl-kernel-npu wheel exposing "
            "sparsity_driven_kv_offload.create_shm_tensor"
        ) from error
    return create_shm_tensor, free_shm


@dataclass(frozen=True)
class HostCacheSpec:
    """Geometry of one per-rank external host cache."""

    tokens: int
    layers: int = 1
    row_bytes: int = C8_ROW_BYTES
    dtype: torch.dtype = torch.uint8
    name: str = "local_host_kv"

    def __post_init__(self) -> None:
        if self.tokens <= 0:
            raise ValueError("host KV cache needs a positive token capacity")
        if self.layers <= 0:
            raise ValueError("host KV cache needs at least one layer")
        if self.row_bytes <= 0:
            raise ValueError("host KV cache row width must be positive")


class HostKVCache:
    """Per-layer host-DRAM KV storage addressable from the NPU.

    ``host_tensor(layer)`` is a CPU view backed by device-visible memory; the
    device writes/reads it by passing ``dev_ptr(layer)`` as ``src_ptr``/``dst_ptr``
    to ``unidex_copy_inplace`` (or the MTE gather op).
    """

    def __init__(
        self,
        spec: HostCacheSpec,
        *,
        device_id: int = 0,
        create_shm_tensor=None,
    ) -> None:
        self.spec = spec
        self.device_id = device_id
        create = create_shm_tensor or load_shm_tensor()[0]
        shape = (spec.tokens, spec.row_bytes)
        self._tensors: list[torch.Tensor] = []
        self._host_ptrs: list[int] = []
        self._dev_ptrs: list[int] = []
        for layer in range(spec.layers):
            tensor, host_ptr, dev_ptr = create(
                shape, spec.dtype, device_id, f"{spec.name}.{layer}"
            )
            self._tensors.append(tensor)
            self._host_ptrs.append(int(host_ptr))
            self._dev_ptrs.append(int(dev_ptr))
        self._closed = False

    @property
    def tokens(self) -> int:
        return self.spec.tokens

    @property
    def layers(self) -> int:
        return self.spec.layers

    def host_tensor(self, layer: int) -> torch.Tensor:
        return self._tensors[layer]

    def host_ptr(self, layer: int) -> int:
        return self._host_ptrs[layer]

    def dev_ptr(self, layer: int) -> int:
        return self._dev_ptrs[layer]

    def rows(self, layer: int, slots: torch.Tensor) -> torch.Tensor:
        """Gather host rows for ``slots`` (CPU-side view, no device copy)."""
        return self._tensors[layer].index_select(0, slots.to(torch.long))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        free_shm = load_shm_tensor()[1]
        for tensor in self._tensors:
            try:
                free_shm(tensor)
            except TypeError:  # pragma: no cover - ABI may accept no argument
                free_shm()
        self._tensors.clear()
        self._host_ptrs.clear()
        self._dev_ptrs.clear()


def try_host_kv_cache(spec: HostCacheSpec, *, device_id: int = 0) -> HostKVCache | None:
    """Build a host cache, returning ``None`` when the kernel package is absent."""
    try:
        return HostKVCache(spec, device_id=device_id)
    except RuntimeError:
        return None
