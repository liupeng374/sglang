"""Plan persistent allocations for native LIM and CopySFA offload."""

from __future__ import annotations

import logging
from copy import copy
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import torch
from sglang.srt.environ import envs
from sglang.srt.utils.common import ceil_div

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

# Fixed native LIM ABI dimensions, independent of model geometry.
logger = logging.getLogger(__name__)

MISS_CAPACITY = 32768
MAX_QUERY_WIDTH = 14
C8_ROW_BYTES = 656


@dataclass(frozen=True)
class BufferSpec:
    """Shape, dtype and multiplicity of a persistent tensor allocation."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    count: int = 1

    @property
    def nbytes(self) -> int:
        return prod(self.shape) * self.dtype.itemsize * self.count

    def allocate(self, device, fill_value=None) -> torch.Tensor:
        """Allocate one tensor using this spec, optionally initializing it."""
        if fill_value is not None:
            return torch.full(self.shape, fill_value, dtype=self.dtype, device=device)
        return torch.empty(self.shape, dtype=self.dtype, device=device)


class BudgetPlan:
    """Persistent buffer geometry and accounting for one native KV pool."""

    def __init__(
        self,
        *,
        request_rows: int,
        context_len: int,
        num_layers: int,
        top_k: int,
        kv_dtype: torch.dtype,
        copy_sfa_query_heads: int,
        max_query_width: int,
        batch_capacity: int,
        cache_tokens: int,
        page_size: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        index_head_dim: int,
        prefill_workspace_tokens: int = 0,
        resident_rows: int | None = None,
        packed_c8: bool = False,
        shared_index_layers: list[bool] | None = None,
    ) -> None:
        resident_rows = request_rows if resident_rows is None else resident_rows
        if not 1 <= resident_rows <= request_rows:
            raise ValueError("Resident rows must be between 1 and request rows.")
        self.request_rows = request_rows
        self.resident_rows = resident_rows
        self.packed_c8 = packed_c8
        self.context_len = context_len
        self.num_layers = num_layers
        self.top_k = top_k
        self.kv_dtype = kv_dtype
        self.copy_sfa_query_heads = copy_sfa_query_heads
        self.max_query_width = max_query_width
        self.batch_capacity = batch_capacity
        self.cache_tokens = cache_tokens
        self.page_size = page_size
        self.index_head_dim = index_head_dim
        self.kv_cache_dim = kv_lora_rank + qk_rope_head_dim
        self.prefill_workspace_tokens = prefill_workspace_tokens
        self.shared_index_layers = list(shared_index_layers or [False] * num_layers)
        if len(self.shared_index_layers) != num_layers:
            raise ValueError(
                "Shared-index layer pattern must match the KV pool layer count."
            )
        metadata_dtype = torch.int32
        self.manager_buffers = {
            "device_kv_buffer": BufferSpec(
                (resident_rows, cache_tokens, 1, kv_lora_rank),
                kv_dtype,
                num_layers,
            ),
            "device_rope_buffer": BufferSpec(
                (resident_rows, cache_tokens, 1, qk_rope_head_dim),
                kv_dtype,
                num_layers,
            ),
            "device_slot_map": BufferSpec(
                (resident_rows + 1, context_len), metadata_dtype, num_layers
            ),
            "resident_begin": BufferSpec((num_layers, request_rows), metadata_dtype),
            "resident_end": BufferSpec((num_layers, request_rows), metadata_dtype),
            "planner_hbm_block_table": BufferSpec(
                (batch_capacity, cache_tokens // page_size), metadata_dtype
            ),
        }
        if packed_c8:
            # C8 shared attention copies the full selected TopK into one
            # rolling workspace and runs QSFA from it. No per-layer sparse HBM
            # cache or LIM miss/slot map is needed on this path.
            for name in (
                "device_kv_buffer",
                "device_rope_buffer",
                "device_slot_map",
                "resident_begin",
                "resident_end",
                "planner_hbm_block_table",
            ):
                del self.manager_buffers[name]
            self.manager_buffers.pop("slot_to_source", None)
            shared_prefetch = any(self.shared_index_layers)
            self.prefetch_spec = BufferSpec(
                (batch_capacity * max_query_width * top_k, 1, C8_ROW_BYTES),
                torch.int8,
                1 if shared_prefetch else 0,
            )
        else:
            self.prefetch_spec = BufferSpec((0,), torch.int8)
        if packed_c8 and envs.SGLANG_NPU_REMOTE_POOL_CONFIG.get():
            if cache_tokens not in (8192, 10240, 12288):
                raise ValueError(
                    "Remote MTP3 requires resident budget 8192/10240/12288"
                )
            # Include the two parity tail pages and one mirror per Full group.
            shared_count = sum(self.shared_index_layers)
            group_count = num_layers - shared_count
            self.manager_buffers["remote_resident"] = BufferSpec(
                (shared_count, resident_rows, cache_tokens + 256, 1, C8_ROW_BYTES),
                torch.int8,
            )
            self.manager_buffers["remote_mirror"] = BufferSpec(
                (group_count, resident_rows - 1, ceil_div(context_len, 16) * 16),
                torch.int32,
            )
        if resident_rows < request_rows:
            self.manager_buffers["request_to_resident"] = BufferSpec(
                (request_rows,), metadata_dtype
            )
        if prefill_workspace_tokens:
            self.manager_buffers.update(
                prefill_nope=BufferSpec(
                    (prefill_workspace_tokens, 1, kv_lora_rank), kv_dtype
                ),
                prefill_rope=BufferSpec(
                    (prefill_workspace_tokens, 1, qk_rope_head_dim), kv_dtype
                ),
            )
        self.adapter_buffers = {
            "source_ids": BufferSpec(
                (batch_capacity * max_query_width, top_k), metadata_dtype
            ),
            "device_slots": BufferSpec(
                (batch_capacity * max_query_width, top_k), metadata_dtype
            ),
            "topk_misses": BufferSpec(
                (batch_capacity * max_query_width,), metadata_dtype
            ),
            "miss_sources": BufferSpec((batch_capacity, MISS_CAPACITY), metadata_dtype),
            "miss_slots": BufferSpec((batch_capacity, MISS_CAPACITY), metadata_dtype),
            "miss_counts": BufferSpec((batch_capacity,), metadata_dtype),
            "query_ends": BufferSpec((max_query_width, batch_capacity), metadata_dtype),
            "block_table": BufferSpec(
                (batch_capacity, context_len // page_size), metadata_dtype
            ),
            "last_prefix": BufferSpec((num_layers, resident_rows + 1), metadata_dtype),
        }
        # Per batch row: six int32 metadata arrays and two boolean masks.
        for name in (
            "request_safe_slots",
            "resident_safe_slots",
            "_pre_lengths",
            "_pre_states",
            "_pre_next_prefix",
            "_pre_cache_sizes",
        ):
            self.adapter_buffers[name] = BufferSpec((batch_capacity,), metadata_dtype)
        for name in ("_pre_sparse", "_pre_valid"):
            self.adapter_buffers[name] = BufferSpec((batch_capacity,), torch.bool)
        if packed_c8:
            # C8's rolling shared path does not consume CopySFA's per-token
            # device slots or host-miss lists.
            for name in (
                "device_slots",
                "topk_misses",
                "miss_sources",
                "miss_slots",
                "miss_counts",
            ):
                del self.adapter_buffers[name]
        local_host_offload = (
            packed_c8
            and envs.SGLANG_NPU_LOCAL_HOST_KV_OFFLOAD.get()
            and not envs.SGLANG_NPU_REMOTE_POOL_CONFIG.get()
        )
        if local_host_offload:
            if max_query_width != 4:
                raise ValueError(
                    "Local host KV offload requires four MTP queries per request."
                )
            # Resident set: one packed page-aligned window per shared layer,
            # indexed by request row. The 256-row tail ring mirrors vLLM.
            shared_layers = sum(self.shared_index_layers)
            window = cache_tokens + 256
            pages = window // page_size
            union_cap = min(cache_tokens, top_k * max_query_width)
            self.manager_buffers.update(
                local_resident=BufferSpec(
                    (shared_layers, resident_rows, window, 1, C8_ROW_BYTES),
                    torch.int8,
                ),
                local_prepared=BufferSpec(
                    (batch_capacity * max_query_width, 1, top_k + 256),
                    metadata_dtype,
                ),
                local_resolved=BufferSpec(
                    (batch_capacity * max_query_width, 1, top_k + 256),
                    metadata_dtype,
                ),
                local_offsets=BufferSpec((batch_capacity + 1,), metadata_dtype),
                local_records=BufferSpec(
                    (batch_capacity * union_cap, 3), metadata_dtype
                ),
                local_query_offsets=BufferSpec(
                    (batch_capacity, max_query_width + 1), metadata_dtype
                ),
                local_routes=BufferSpec(
                    (batch_capacity * max_query_width * top_k,), metadata_dtype
                ),
                local_miss_tokens=BufferSpec(
                    (batch_capacity * union_cap,), metadata_dtype
                ),
                local_miss_rows=BufferSpec(
                    (batch_capacity * union_cap,), metadata_dtype
                ),
                local_current_mask=BufferSpec(
                    (batch_capacity * union_cap,), torch.bool
                ),
                local_current_rows=BufferSpec(
                    (batch_capacity * union_cap,), metadata_dtype
                ),
                local_table=BufferSpec((batch_capacity, pages), metadata_dtype),
                local_lengths=BufferSpec((batch_capacity,), metadata_dtype),
                local_actual_q=BufferSpec((batch_capacity,), metadata_dtype),
                local_completion=BufferSpec((64,), torch.uint8),
                local_staging=BufferSpec(
                    (batch_capacity * union_cap, C8_ROW_BYTES), torch.uint8
                ),
            )
        self.device_kv_bytes = sum(
            spec.nbytes
            for name, spec in self.manager_buffers.items()
            if name in ("device_kv_buffer", "device_rope_buffer")
        )
        self.slot_map_bytes = self.manager_buffers.get(
            "device_slot_map", BufferSpec((0,), metadata_dtype)
        ).nbytes
        # Reserve one maximal forward output without allocating it persistently.
        self.output_scratch_bytes = (
            0
            if packed_c8
            else BufferSpec(
                (batch_capacity * max_query_width, copy_sfa_query_heads, kv_lora_rank),
                kv_dtype,
            ).nbytes
        )
        if packed_c8 and envs.SGLANG_NPU_REMOTE_POOL_CONFIG.get():
            # The external extension owns eight registered reply regions
            # (16 requests * 4 queries * 2048 * 656 payload bytes each),
            # plus commands/metadata. Charge a conservative 1 GiB before
            # native token-pool sizing; connect allocates these lazily.
            self.output_scratch_bytes += 1024**3
        self.prefetch_bytes = self.prefetch_spec.nbytes
        self.copy_sfa_bytes = sum(
            s.nbytes
            for n, s in self.manager_buffers.items()
            if n not in ("device_kv_buffer", "device_rope_buffer", "device_slot_map")
            and not n.startswith("prefill_")
        )
        self.prefill_workspace_bytes = sum(
            s.nbytes
            for n, s in self.manager_buffers.items()
            if n.startswith("prefill_")
        )
        self.adapter_bytes = sum(s.nbytes for s in self.adapter_buffers.values())
        self.host_token_capacity = None
        self.host_kv_spec = None

    @property
    def managed_hbm_bytes(self) -> int:
        return (
            self.device_kv_bytes
            + self.slot_map_bytes
            + self.copy_sfa_bytes
            + self.output_scratch_bytes
            + self.prefill_workspace_bytes
            + self.adapter_bytes
            + self.prefetch_bytes
        )

    @property
    def host_kv_bytes(self) -> int:
        """Report the physical Host allocation only after native pool binding."""
        if self.host_kv_spec is None:
            raise RuntimeError("Bind the native KV pool before reading Host KV bytes.")
        return self.host_kv_spec.nbytes

    def without_prefill_workspace(self) -> BudgetPlan:
        """Return an unbound plan without the optional workspace."""
        result = copy(self)
        result.manager_buffers = {
            name: spec
            for name, spec in self.manager_buffers.items()
            if name not in ("prefill_nope", "prefill_rope")
        }
        result.prefill_workspace_tokens = 0
        result.prefill_workspace_bytes = 0
        return result

    def bind_native_pool(self, pool) -> BudgetPlan:
        """Bind the physical layout once after native pool creation."""
        indexer_layer_ids = getattr(pool, "indexer_layer_ids", (pool.start_layer,))
        if not indexer_layer_ids:
            raise ValueError("Native LIM requires at least one indexer K layer.")
        key = pool.get_index_k_buffer(indexer_layer_ids[0])
        if (
            key.dtype != (torch.float8_e4m3fn if self.packed_c8 else torch.bfloat16)
            or key.ndim != 4
            or tuple(key.shape[1:]) != (self.page_size, 1, self.index_head_dim)
        ):
            raise ValueError("Native index keys do not match the model budget plan.")
        # get_index_k_buffer returns one layer: [pages, page_size, 1, head_dim].
        # Its pages already include the native allocator's dummy page.
        host_token_capacity = key.shape[0] * self.page_size
        self.host_token_capacity = host_token_capacity
        self.host_kv_spec = BufferSpec(
            (
                1,
                self.host_token_capacity,
                1,
                C8_ROW_BYTES if self.packed_c8 else self.kv_cache_dim,
            ),
            torch.int8 if self.packed_c8 else self.kv_dtype,
            self.num_layers,
        )
        return self


def resolve_sparse_kv_budget(
    *,
    model_config: ModelConfig,
    page_size: int,
    request_rows: int,
    context_len: int,
    num_layers: int,
    top_k: int,
    kv_bytes_per_token: int,
    copy_sfa_query_heads: int,
    kv_dtype: torch.dtype = torch.bfloat16,
    cache_tokens: int = 0,
    hbm_budget_bytes: int = 0,
    max_query_width: int = 1,
    graph_batch_capacity: int = 0,
    prefill_workspace_tokens: int = 0,
    resident_rows: int | None = None,
    shared_index_layers: list[bool] | None = None,
) -> BudgetPlan:
    """Resolve and validate native persistent allocations before pool sizing."""
    kv_lora_rank = model_config.kv_lora_rank
    qk_rope_head_dim = model_config.qk_rope_head_dim
    index_head_dim = model_config.index_head_dim
    packed_c8 = kv_dtype == torch.float8_e4m3fn
    if context_len > 2**21:
        raise ValueError("Native LIM requires context length <= 2**21.")
    if not 1 <= max_query_width <= MAX_QUERY_WIDTH or not (
        1 <= copy_sfa_query_heads <= 64 or copy_sfa_query_heads == 128
    ):
        raise ValueError("Invalid native LIM query geometry.")
    if packed_c8:
        if (
            (kv_lora_rank, qk_rope_head_dim, index_head_dim, page_size, top_k)
            != (512, 64, 128, 128, 2048)
            or kv_bytes_per_token != C8_ROW_BYTES
            or context_len > 262144
            or copy_sfa_query_heads not in (8, 16, 32, 64, 128)
        ):
            raise ValueError("Invalid A5 packed C8 geometry.")
        prefill_workspace_tokens = 0
    elif (
        kv_dtype != torch.bfloat16
        or kv_bytes_per_token != (kv_lora_rank + qk_rope_head_dim) * kv_dtype.itemsize
    ):
        raise ValueError("Native LIM requires BF16 MLA KV storage.")
    capacity = cache_tokens or max_query_width * top_k
    if (
        capacity < max_query_width * top_k
        or capacity + page_size > MISS_CAPACITY
        or capacity % page_size
    ):
        raise ValueError(
            "Native LIM cache capacity must cover query width * TopK, be <= 32640 and aligned to 128."
        )
    resident_rows = request_rows if resident_rows is None else resident_rows
    plan_options = {
        "request_rows": request_rows,
        "resident_rows": resident_rows,
        "context_len": ceil_div(context_len, page_size) * page_size,
        "num_layers": num_layers,
        "top_k": top_k,
        "kv_dtype": kv_dtype,
        "copy_sfa_query_heads": copy_sfa_query_heads,
        "max_query_width": max_query_width,
        "batch_capacity": max(resident_rows, graph_batch_capacity),
        "cache_tokens": capacity,
        "page_size": page_size,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": qk_rope_head_dim,
        "index_head_dim": index_head_dim,
        "packed_c8": packed_c8,
        "shared_index_layers": shared_index_layers,
    }
    base = BudgetPlan(**plan_options)
    workspace_bytes = sum(
        BufferSpec((prefill_workspace_tokens, 1, width), kv_dtype).nbytes
        for width in (kv_lora_rank, qk_rope_head_dim)
    )
    planned_bytes = base.managed_hbm_bytes + workspace_bytes
    if (
        prefill_workspace_tokens
        and hbm_budget_bytes
        and planned_bytes > hbm_budget_bytes
    ):
        logger.warning(
            "Disabling sparse prefill workspace (%d tokens): planned HBM %d bytes "
            "exceeds budget %d bytes.",
            prefill_workspace_tokens,
            planned_bytes,
            hbm_budget_bytes,
        )
        prefill_workspace_tokens = 0
    result = (
        BudgetPlan(**plan_options, prefill_workspace_tokens=prefill_workspace_tokens)
        if prefill_workspace_tokens
        else base
    )
    if hbm_budget_bytes and result.managed_hbm_bytes > hbm_budget_bytes:
        raise ValueError(
            f"Sparse KV manager needs {result.managed_hbm_bytes} bytes, exceeding SGLANG_NPU_SPARSE_KV_HBM_BUDGET_MB ({hbm_budget_bytes} bytes)."
        )
    return result
