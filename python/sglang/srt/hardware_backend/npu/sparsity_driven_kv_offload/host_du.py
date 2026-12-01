"""Host-side dynamic-update (DU) planner for local sparse KV offload.

``cpu_lidu_du_update_union`` (from the vLLM ``kvcache_scatter_copy_custom_ops``
extension) computes the hit/miss union, slot allocation and eviction entirely on
the host. A double-buffered top-k ring lets decode step *N* consume step *N-1*'s
top-k while the device is still computing step *N*, keeping device-to-host sync
off the hot path.

Everything here degrades gracefully when the extension or the shared-memory
kernel is unavailable: callers can fall back to the native fused path.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.host_cache import (
    load_shm_tensor,
)

# Native DU contract: at most four MTP queries per request, 2048 sparse slots.
MAX_MTP_QUERIES = 4
SPARSE_TOP_K = 2048


def load_cpu_du() -> Callable | None:
    """Resolve the host DU entry point, or ``None`` when the extension is absent."""
    try:
        from kvcache_scatter_copy_custom_ops import custom_ops_lib
    except ImportError:
        return None
    return getattr(custom_ops_lib, "cpu_lidu_du_update_union", None)


def load_unidex_copy():
    try:
        from sgl_kernel_npu.sparsity_driven_kv_offload import (
            unidex_copy_inplace,
        )
    except ImportError as error:  # pragma: no cover - hardware package is optional
        raise RuntimeError(
            "Host DU ring requires sgl-kernel-npu unidex_copy_inplace"
        ) from error
    return unidex_copy_inplace


@dataclass
class DuUnionResult:
    """Decoded 13-tuple returned by ``cpu_lidu_du_update_union``."""

    source_ids: torch.Tensor
    destination_slots: torch.Tensor
    miss_counts: torch.Tensor
    unique_miss_src: torch.Tensor
    unique_miss_dst: torch.Tensor
    evicted: torch.Tensor
    token_to_slot: torch.Tensor
    generation: int
    union_hit_src: torch.Tensor
    union_hit_slot: torch.Tensor
    union_hit_ref: torch.Tensor
    union_hit_mask: torch.Tensor
    union_miss_mask: torch.Tensor

    @classmethod
    def from_tuple(cls, values) -> DuUnionResult:
        if len(values) != 13:
            raise ValueError(f"DU union expected 13 outputs, got {len(values)}")
        return cls(*values)


class TopkRing:
    """Two-slot host ring holding device-produced top-k, addressable from NPU."""

    def __init__(
        self,
        *,
        queries: int,
        topk: int = SPARSE_TOP_K,
        slots: int = 2,
        device_id: int = 0,
        dtype: torch.dtype = torch.int32,
        create_shm_tensor=None,
    ) -> None:
        create = create_shm_tensor or load_shm_tensor()[0]
        self.slots = slots
        self.queries = queries
        self.topk = topk
        self.tensor, self.host_ptr, self.dev_ptr = create(
            (slots, queries, topk), dtype, device_id, "local_topk_ring"
        )

    def view(self, parity: int) -> torch.Tensor:
        return self.tensor[parity % self.slots]

    def write_rows(self, parity: int, topk_device: torch.Tensor, *, block_dim: int = 8):
        """Device-to-host copy of the current step's top-k into ring ``parity``."""
        rows = topk_device.shape[0]
        if rows > self.queries:
            raise ValueError(f"top-k rows {rows} exceed ring capacity {self.queries}")
        slot = parity % self.slots
        dst = self.view(slot)[:rows]
        # ``dev_ptr`` is the base of the whole ring; address the selected slot.
        slot_bytes = self.queries * self.topk * self.tensor.element_size()
        src_idx = torch.arange(rows, dtype=torch.int32, device=topk_device.device)
        dst_idx = torch.arange(rows, dtype=torch.int32, device=topk_device.device)
        valid = torch.ones(rows, dtype=torch.bool, device=topk_device.device)
        load_unidex_copy()(
            topk_device,
            dst,
            src_idx,
            dst_idx,
            valid,
            1,
            1,
            block_dim=block_dim,
            dst_ptr=self.dev_ptr + slot * slot_bytes,
        )
        return dst


class HostDUPlanner:
    """Double-buffered host DU scheduler over an external host cache."""

    def __init__(
        self,
        *,
        queries: int,
        topk: int = SPARSE_TOP_K,
        device_id: int = 0,
        ring: TopkRing | None = None,
        du_fn: Callable | None = None,
    ) -> None:
        self.du_fn = du_fn if du_fn is not None else load_cpu_du()
        self._ring = ring
        self._queries = queries
        self._topk = topk
        self._device_id = device_id

    @property
    def ring(self) -> TopkRing:
        # Build the shared-memory ring lazily so host-DU-only callers (and
        # environments without create_shm_tensor) still work.
        if self._ring is None:
            self._ring = TopkRing(
                queries=self._queries, topk=self._topk, device_id=self._device_id
            )
        return self._ring

    @property
    def available(self) -> bool:
        return self.du_fn is not None

    def submit(self, parity: int, topk_device: torch.Tensor) -> torch.Tensor:
        """Publish this step's device top-k into the host ring."""
        return self.ring.write_rows(parity, topk_device)

    def consume(self, parity: int) -> torch.Tensor:
        """Host view of the top-k staged for a previous step."""
        return self.ring.view(parity)

    def update(
        self,
        topk_host: torch.Tensor,
        token_to_slot: torch.Tensor,
        *,
        cache_budget: int,
        candidate_length: int,
        generation: int = 0,
        hits_first: bool = True,
    ) -> DuUnionResult:
        """Run the host union DU for one step and decode its 13-tuple output."""
        if self.du_fn is None:
            raise RuntimeError(
                "cpu_lidu_du_update_union is unavailable; install the "
                "kvcache_scatter_copy_custom_ops extension or use the native path"
            )
        try:
            raw = self.du_fn(
                topk_host,
                token_to_slot,
                cache_budget,
                candidate_length,
                generation=generation,
                hits_first=hits_first,
            )
        except TypeError:  # pragma: no cover - positional-only pybind fallback
            raw = self.du_fn(
                topk_host, token_to_slot, cache_budget, candidate_length, generation
            )
        return DuUnionResult.from_tuple(raw)
