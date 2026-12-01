"""Gather missed KV rows from host DRAM into a contiguous device staging buffer.

Preferred path is the MemFabric MTE batch copy (``cpu_du_mte_copy_batch``,
H2G). When the SMEM handle is unavailable, we fall back to
``unidex_copy_inplace`` with ``src_ptr`` pointing at the host cache's device VA,
which is the same mechanism the native manager already uses for H2D misses.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.host_cache import (
    C8_ROW_BYTES,
)


def load_mte_copy() -> tuple[Callable | None, Callable | None]:
    """Return ``(copy_batch, wait)`` from the extension, or ``(None, None)``."""
    try:
        from kvcache_scatter_copy_custom_ops import custom_ops_lib
    except ImportError:
        return None, None
    copy_batch = getattr(custom_ops_lib, "cpu_du_mte_copy_batch", None)
    wait = getattr(custom_ops_lib, "cpu_du_mte_wait", None)
    if copy_batch is None or wait is None:
        return None, None
    return copy_batch, wait


def load_unidex_copy():
    try:
        from sgl_kernel_npu.sparsity_driven_kv_offload import (
            unidex_copy_inplace,
        )
    except ImportError as error:  # pragma: no cover - hardware package is optional
        raise RuntimeError(
            "Host-to-device staging requires sgl-kernel-npu unidex_copy_inplace"
        ) from error
    return unidex_copy_inplace


class HostToDeviceStaging:
    """Reusable device staging buffer fed from the external host-KV cache."""

    def __init__(
        self,
        rows: int,
        *,
        row_bytes: int = C8_ROW_BYTES,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.uint8,
        mte_gather: Callable | None = None,
        buffer: torch.Tensor | None = None,
    ) -> None:
        if rows <= 0:
            raise ValueError("staging buffer needs a positive row capacity")
        self.rows = rows
        self.row_bytes = row_bytes
        self.buffer = (
            buffer
            if buffer is not None
            else torch.empty((rows, row_bytes), dtype=dtype, device=device)
        )
        self.mte_gather = mte_gather

    def gather(
        self,
        host_cache,
        layer: int,
        src_slots: torch.Tensor,
        *,
        dst_rows: torch.Tensor | None = None,
        block_dim: int = 8,
    ) -> torch.Tensor:
        """Copy ``src_slots`` host rows into staging rows and return ``dst_rows``."""
        return self.gather_tensor(
            host_cache.host_tensor(layer),
            host_cache.dev_ptr(layer),
            src_slots,
            dst_rows=dst_rows,
            block_dim=block_dim,
        )

    def gather_tensor(
        self,
        host_tensor: torch.Tensor,
        host_dev_ptr: int | None,
        src_slots: torch.Tensor,
        *,
        dst_rows: torch.Tensor | None = None,
        block_dim: int = 8,
        valid: torch.Tensor | None = None,
        src_ptr: int | None = None,
    ) -> torch.Tensor:
        """Gather from an already-resolved tensor (host VA or device tensor)."""
        src_slots = src_slots.to(device=self.buffer.device, dtype=torch.int32)
        count = src_slots.numel()
        if count > self.rows:
            raise ValueError(
                f"gather count {count} exceeds staging capacity {self.rows}"
            )
        if dst_rows is None:
            dst_rows = torch.arange(count, dtype=torch.int32, device=self.buffer.device)
        else:
            dst_rows = dst_rows.to(device=self.buffer.device, dtype=torch.int32)
        if self.mte_gather is not None and valid is None:
            self.mte_gather(src_slots, dst_rows, self.row_bytes)
            return dst_rows
        if valid is None:
            valid = torch.ones(count, dtype=torch.bool, device=self.buffer.device)
        base = host_dev_ptr if src_ptr is None else src_ptr
        kwargs = {} if base is None else {"src_ptr": base}
        load_unidex_copy()(
            host_tensor,
            self.buffer,
            src_slots,
            dst_rows,
            valid,
            1,
            1,
            block_dim=block_dim,
            **kwargs,
        )
        return dst_rows

    def scatter_staged(
        self, scatter_fn: Callable, *, dst_slots: torch.Tensor, **kwargs
    ):
        """Write staged rows into packed HBM slots via an injected scatter op."""
        return scatter_fn(self.buffer, dst_slots, **kwargs)

    def close(self) -> None:
        self.buffer = None
