"""Single-card C8 offload controller mirroring the vLLM CPU-DU flow.

Full-history KV lives in the external host cache (``manager.host_kv_buffer``).
Each decode step the anchor layer's sparse indexer publishes its TopK into a
device-visible host ring; the CPU runs ``cpu_lidu_du_update_union`` to decide
which tokens own a resident HBM slot (hit/miss union, allocation, eviction).
Miss rows are then gathered once per layer from host DRAM into one contiguous
device staging buffer, and ``scatter_io_from_staging_c8_plan_out`` installs them
into the packed resident cache before ``sparse_tail_attention_mtp_c8_out`` runs
the sparse attention. This is the local counterpart of ``RemoteC8Controller``
and the direct SGLang port of vLLM's LI -> CPU DU -> H2G -> Scatter -> SFA
pipeline.

Batches that cannot be served by this path (short contexts, non-MTP width,
missing extension, prefill) return ``None`` so the existing rolling prefetch
stays in charge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_lim import (
    LIMSelection,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.host_du import (
    MAX_MTP_QUERIES,
    HostDUPlanner,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.staging import (
    HostToDeviceStaging,
)

logger = logging.getLogger(__name__)

TAIL_TOKENS = 256
PAGE_SIZE = 128


def load_local_ops():
    """Resolve the scatter/SFA extension entry points, or ``(None, None)``."""
    try:
        plan_op = getattr(torch.ops.custom, "scatter_io_from_staging_c8_plan_out", None)
        sfa_op = getattr(
            torch.ops.nanovllm_dsa, "sparse_tail_attention_mtp_c8_out", None
        )
    except (AttributeError, RuntimeError):
        return None, None
    return plan_op, sfa_op


@dataclass
class LocalPlan:
    """Per-anchor metadata shared by all shared layers of one selection group."""

    forward_batch: object
    generation: int
    rows: int
    record_count: int
    prepared: torch.Tensor
    resolved: torch.Tensor
    offsets: torch.Tensor
    records: torch.Tensor
    query_offsets: torch.Tensor
    routes: torch.Tensor
    miss_tokens: torch.Tensor
    miss_rows: torch.Tensor
    current_mask: torch.Tensor
    current_rows: torch.Tensor
    table: torch.Tensor
    lengths: torch.Tensor
    actual_q: torch.Tensor
    event: torch.Event
    topk: torch.Tensor
    parity: int
    group: int
    positions_cpu: torch.Tensor
    requests_cpu: torch.Tensor
    batch_size: int
    valid_rows: torch.Tensor
    populated: bool = False


class LocalC8Controller:
    """CPU-DU driven packed-C8 residency for one local rank."""

    def __init__(self, manager) -> None:
        self.manager = manager
        budget = manager.budget
        self.plan_op, self.sfa_op = load_local_ops()
        self.planner = HostDUPlanner(
            queries=budget.batch_capacity * MAX_MTP_QUERIES,
            topk=manager.sparse_topk,
            device_id=torch.device(manager.device).index or 0,
        )
        self.groups: dict[int, list[int]] = {}
        self.shared_slot: dict[int, int] = {}
        anchor = None
        for layer, shared in enumerate(budget.shared_index_layers):
            if shared:
                if anchor is not None:
                    self.groups.setdefault(anchor, []).append(layer)
            else:
                anchor = layer
        if not self.groups:
            self.available = False
            return
        for slots in self.groups.values():
            for layer in slots:
                self.shared_slot[layer] = len(self.shared_slot)
        self.available = (
            self.plan_op is not None
            and self.sfa_op is not None
            and self.planner.available
            and manager.max_query_width == MAX_MTP_QUERIES
            and manager.page_size == PAGE_SIZE
            and manager.request_to_resident is None
            and budget.copy_sfa_query_heads > 0
            and getattr(manager, "local_resident", None) is not None
            and manager.local_prepared.shape[-1] == manager.sparse_topk + TAIL_TOKENS
            and len(self.shared_slot) == sum(budget.shared_index_layers)
            and not budget.shared_index_layers[0]
        )
        if not self.available:
            logger.info(
                "Local C8 offload disabled: plan_op=%s sfa_op=%s du=%s width=%d",
                self.plan_op is not None,
                self.sfa_op is not None,
                self.planner.available,
                manager.max_query_width,
            )
            return
        try:
            ring = self.planner.ring  # force host-ring allocation now
            del ring
        except Exception as error:  # noqa: BLE001 - missing shm support
            logger.info("Local C8 offload disabled: top-k ring unavailable (%s)", error)
            self.available = False
            return
        self.width = MAX_MTP_QUERIES
        self.capacity = int(budget.cache_tokens)
        if self.capacity < manager.sparse_topk:
            logger.info(
                "Local C8 offload disabled: resident budget %d below TopK %d",
                self.capacity,
                manager.sparse_topk,
            )
            self.available = False
            return
        self.context = int(budget.context_len)
        self.pages = (self.capacity + TAIL_TOKENS) // PAGE_SIZE
        self.group_index = {anchor: index for index, anchor in enumerate(self.groups)}
        self.staging = HostToDeviceStaging(
            rows=manager.local_staging.shape[0],
            buffer=manager.local_staging,
        )
        self.states: dict[int, dict[int, torch.Tensor]] = {}
        self.generations: dict[int, dict[int, int]] = {}
        # Per (shared layer, resident row) next logical position whose KV is in
        # the 256-token tail ring. A mismatch means the ring must be refilled
        # from the host cache (first use, preemption, prefix rewind).
        self.ring_next: dict[int, dict[int, int]] = {}
        self.completion_values = torch.zeros(
            8, dtype=torch.int64, device=manager.device
        )
        self.maximum = torch.empty(1, dtype=torch.float32, device=manager.device)
        self.total = torch.empty(1, dtype=torch.float32, device=manager.device)
        self.step = 0
        self.batch = None
        self.plan: LocalPlan | None = None
        logger.info(
            "Local C8 offload enabled: groups=%d shared_layers=%d C=%d staging_rows=%d",
            len(self.groups),
            len(self.shared_slot),
            self.capacity,
            self.staging.rows,
        )

    # ------------------------------------------------------------------ lifecycle
    def reset_rows(self, rows) -> None:
        """Drop per-request CPU DU state for released resident rows."""
        if not self.available:
            return
        for row in rows:
            row = int(row)
            for states in self.states.values():
                states.pop(row, None)
            for generations in self.generations.values():
                generations.pop(row, None)
            for ring in self.ring_next.values():
                ring.pop(row, None)

    def is_batch(self, forward_batch) -> bool:
        return self.available and self.batch is forward_batch and self.plan is not None

    # ------------------------------------------------------------------ selection
    def select(self, topk, batch, width: int, layer_index: int):
        """Build the population plan from this anchor's TopK, or fall back."""
        self.batch = None
        self.plan = None
        if not self.available:
            return None
        if width != self.width or layer_index not in self.groups:
            return None
        batch_size = batch.batch_size
        rows = batch_size * width
        if batch_size == 0 or rows > self.manager.local_prepared.shape[0]:
            return None
        requests = batch.req_pool_indices[:batch_size]
        requests_cpu = requests.cpu()
        if bool((requests_cpu < 0).any()) or bool(
            (requests_cpu >= self.manager.size).any()
        ):
            return None
        positions = batch.positions[:rows].reshape(batch_size, width)
        positions_cpu = positions.cpu()
        if bool((positions_cpu[:, 0] < self.manager.sparse_topk).any()):
            return None

        parity = self.step & 1
        self.step += 1
        self.planner.submit(parity, topk)
        # Record the async D2H without waiting here: the CPU DU runs at the
        # first shared layer, so its latency hides behind the anchor attention.
        event = torch.npu.Event()
        event.record()
        manager = self.manager
        table = requests.to(torch.int32)[:, None] * self.pages + torch.arange(
            self.pages, dtype=torch.int32, device=manager.device
        )
        valid_rows = (
            batch.seq_lens[:batch_size] > 0
            if batch.seq_lens is not None
            else torch.ones(batch_size, dtype=torch.bool, device=manager.device)
        )
        manager.local_table[:batch_size].copy_(table)
        manager.local_lengths[:batch_size].fill_(self.capacity + TAIL_TOKENS)
        manager.local_actual_q[:batch_size].copy_(
            torch.arange(
                width,
                rows + 1,
                width,
                dtype=torch.int32,
                device=manager.device,
            )
        )
        self.batch = batch
        self.plan = LocalPlan(
            forward_batch=batch,
            generation=int(self.step),
            rows=rows,
            record_count=0,
            prepared=manager.local_prepared[:rows],
            resolved=manager.local_resolved[:rows],
            offsets=manager.local_offsets[: batch_size + 1],
            records=manager.local_records[:1],
            query_offsets=manager.local_query_offsets[:batch_size],
            routes=manager.local_routes[:1],
            miss_tokens=manager.local_miss_tokens[:0],
            miss_rows=manager.local_miss_rows[:0],
            current_mask=manager.local_current_mask[:0],
            current_rows=manager.local_current_rows[:0],
            table=manager.local_table[:batch_size],
            lengths=manager.local_lengths[:batch_size],
            actual_q=manager.local_actual_q[:batch_size],
            event=event,
            topk=topk,
            parity=parity,
            group=self.group_index[layer_index],
            positions_cpu=positions_cpu,
            requests_cpu=requests_cpu,
            batch_size=batch_size,
            valid_rows=valid_rows,
        )
        return LIMSelection(
            source_ids=topk,
            device_slots=None,
            topk_misses=None,
            miss_sources=None,
            miss_slots=None,
            miss_counts=None,
            sparse_rows=batch.req_pool_indices[:batch_size] > 0,
            valid_rows=valid_rows,
            request_safe_slots=batch.req_pool_indices[:batch_size],
            resident_safe_slots=batch.req_pool_indices[:batch_size],
            query_width=width,
            owner_layer=layer_index,
        )

    # ------------------------------------------------------------------ populate
    def _populate(self, plan: LocalPlan) -> None:
        """Run the host DU once the asynchronous TopK D2H has landed."""
        plan.event.synchronize()
        manager = self.manager
        width = self.width
        batch_size = plan.batch_size
        rows = plan.rows
        positions_cpu = plan.positions_cpu
        topk_host = self.planner.consume(plan.parity)[:rows]
        positions_rows = positions_cpu.reshape(rows)
        if bool((topk_host < 0).any()) or bool(
            (topk_host > positions_rows[:, None]).any()
        ):
            raise RuntimeError("Local CPU-DU received an out-of-range TopK.")
        prepared_cpu = torch.full(
            (rows, manager.sparse_topk + TAIL_TOKENS),
            -1,
            dtype=torch.int32,
        )
        records_cpu: list[torch.Tensor] = []
        routes_cpu: list[torch.Tensor] = []
        offsets_cpu = [0]
        query_offsets_cpu: list[torch.Tensor] = []
        miss_tokens_cpu: list[torch.Tensor] = []
        miss_rows_cpu: list[torch.Tensor] = []
        routes_total = 0
        states = self.states.setdefault(plan.group, {})
        generations = self.generations.setdefault(plan.group, {})
        for request in range(batch_size):
            row = int(plan.requests_cpu[request])
            start = request * width
            query_topk = topk_host[start : start + width]
            state = states.get(row)
            if state is None:
                state = torch.full((self.context,), -1, dtype=torch.int32)
                states[row] = state
            # Speculative positions are rewritten every step; drop their stale
            # slot mapping so rejected draft KV can never be reused as a hit.
            state[
                int(positions_cpu[request, 0]) : int(positions_cpu[request, width - 1])
                + 1
            ] = -1
            result = self.planner.update(
                query_topk,
                state,
                cache_budget=self.capacity,
                candidate_length=int(positions_cpu[request, width - 1]) + 1,
                generation=generations.get(row, 0),
            )
            generations[row] = int(result.generation)
            states[row] = result.token_to_slot
            sources = result.unique_miss_src
            destinations = result.unique_miss_dst
            records_cpu.append(
                torch.stack((sources, destinations, result.evicted), dim=1).to(
                    torch.int32
                )
            )
            miss_tokens_cpu.append(sources.to(torch.int32))
            miss_rows_cpu.append(torch.full((sources.numel(),), row, dtype=torch.int32))
            resolved = result.token_to_slot[query_topk.long()]
            prepared_cpu[start : start + width, : manager.sparse_topk] = torch.where(
                resolved >= 0, resolved, -query_topk.to(torch.int32) - 1
            )
            tail_start = int(positions_cpu[request, 0])
            # Dense tail: the ring keeps the newest TAIL_TOKENS positions of the
            # request, so each query reads the last (TAIL_TOKENS - width) history
            # rows plus its own causal prefix p0..p0+query. This mirrors the
            # framework layout that TailCount() consumes as a valid prefix with
            # -1 padding.
            history = TAIL_TOKENS - width
            for query in range(width):
                count = history + query + 1
                indices = (tail_start - history + torch.arange(count)) % TAIL_TOKENS
                prepared_cpu[
                    start + query,
                    manager.sparse_topk : manager.sparse_topk + count,
                ] = (self.capacity + indices).to(torch.int32)
            rank = torch.full((self.context,), -1, dtype=torch.int32)
            rank[sources.long()] = torch.arange(sources.numel(), dtype=torch.int32)
            seen = torch.zeros(sources.numel(), dtype=torch.bool)
            bounds = [routes_total]
            for query in range(width):
                ordinal = rank[query_topk[query].long()]
                ordinals = ordinal[ordinal >= 0]
                first = ~seen[ordinals.long()]
                routes_cpu.append(ordinals | (first.to(torch.int32) << 31))
                seen[ordinals.long()] = True
                bounds.append(bounds[-1] + ordinals.numel())
            query_offsets_cpu.append(torch.tensor(bounds, dtype=torch.int32))
            routes_total = bounds[-1]
            offsets_cpu.append(offsets_cpu[-1] + sources.numel())

        records_total = offsets_cpu[-1]
        plan.prepared.copy_(prepared_cpu.unsqueeze(1))
        plan.offsets.copy_(torch.tensor(offsets_cpu, dtype=torch.int32))
        if records_total:
            manager.local_records[:records_total].copy_(torch.cat(records_cpu, dim=0))
            manager.local_miss_tokens[:records_total].copy_(torch.cat(miss_tokens_cpu))
            manager.local_miss_rows[:records_total].copy_(torch.cat(miss_rows_cpu))
        plan.query_offsets.copy_(torch.stack(query_offsets_cpu))
        if routes_total:
            manager.local_routes[:routes_total].copy_(
                torch.cat([route for route in routes_cpu if route.numel()])
            )
        plan.record_count = records_total
        plan.records = manager.local_records[: max(records_total, 1)]
        plan.routes = manager.local_routes[: max(routes_total, 1)]
        plan.miss_tokens = manager.local_miss_tokens[:records_total]
        plan.miss_rows = manager.local_miss_rows[:records_total]
        if records_total:
            source_tokens = torch.cat(miss_tokens_cpu).long()
            source_rows = torch.cat(miss_rows_cpu).long()
            offset = source_tokens - positions_cpu[:, 0][source_rows]
            in_window = (offset >= 0) & (offset < width)
            manager.local_current_mask[:records_total].copy_(in_window)
            manager.local_current_rows[:records_total].copy_(
                (source_rows * width + offset.clamp(0, width - 1)).to(torch.int32)
            )
        plan.current_mask = manager.local_current_mask[:records_total]
        plan.current_rows = manager.local_current_rows[:records_total]
        if records_total == 0:
            manager.local_records[:1].zero_()
        if routes_total == 0:
            manager.local_routes[:1].zero_()
        plan.populated = True

    # ------------------------------------------------------------------ attention
    def attention(self, layer_index, q, q_rope, batch, scale, current_inputs):
        plan = self.plan
        if (
            plan is None
            or plan.forward_batch is not batch
            or layer_index not in self.shared_slot
        ):
            raise RuntimeError("C8 shared layer has no matching local CPU-DU plan.")
        if not plan.populated:
            self._populate(plan)
        manager = self.manager
        resident = manager.local_resident[self.shared_slot[layer_index]]
        rows = plan.rows
        current, _, _ = current_inputs
        current_rows_view = (
            None
            if current is None
            else current[:rows].reshape(rows, -1).view(torch.uint8)
        )
        if current_rows_view is not None:
            # Refresh the tail ring first: it reuses the staging buffer, which
            # the miss gather below immediately overwrites.
            self._maintain_tail(plan, layer_index, resident)
            positions = batch.positions[:rows].reshape(batch.batch_size, self.width)
            slots = (positions % TAIL_TOKENS) + self.capacity
            row_index = plan.requests_cpu.to(manager.device)[:, None] * (
                self.capacity + TAIL_TOKENS
            )
            flat = (row_index + slots).reshape(-1).long()
            resident.view(-1, 656).index_copy_(0, flat, current_rows_view)
        if plan.record_count:
            destinations = torch.arange(
                plan.record_count, dtype=torch.int32, device=manager.device
            )
            physical = manager.req_to_token_pool.req_to_token[
                plan.miss_rows.long(), plan.miss_tokens.long()
            ]
            self.staging.gather_tensor(
                manager.host_kv_buffer[layer_index].view(torch.uint8).view(-1, 656),
                manager.dev_ptr_list[layer_index],
                physical.reshape(-1),
                dst_rows=destinations,
                valid=~plan.current_mask,
                block_dim=24,
            )
            if current_rows_view is not None:
                self.staging.gather_tensor(
                    current_rows_view.view(-1, 656),
                    None,
                    plan.current_rows,
                    dst_rows=destinations,
                    valid=plan.current_mask,
                    block_dim=24,
                )
        values = self.completion_values
        values[0:2].fill_(plan.generation)
        values[2:].zero_()
        manager.local_completion.view(torch.int64).copy_(values)
        packed = resident.view(torch.uint8).view(-1, PAGE_SIZE, 656)
        self.plan_op(
            packed,
            self.staging.buffer,
            manager.local_completion,
            plan.table,
            plan.offsets,
            plan.records,
            plan.query_offsets,
            plan.routes,
            plan.prepared,
            True,
            plan.resolved,
        )
        heads = q.shape[1]
        padded_heads = manager.budget.copy_sfa_query_heads
        if heads > padded_heads:
            raise RuntimeError(
                f"Local SFA query heads {heads} exceed padded {padded_heads}."
            )
        query = torch.cat((q[:rows], q_rope[:rows]), dim=-1)
        if heads < padded_heads:
            query = torch.nn.functional.pad(query, (0, 0, 0, padded_heads - heads))
        output = torch.empty(
            (rows, padded_heads, manager.kv_lora_rank),
            dtype=torch.bfloat16,
            device=manager.device,
        )
        self.sfa_op(
            query.contiguous(),
            resident.view(torch.float8_e4m3fn).view(-1, PAGE_SIZE, 1, 656),
            plan.resolved,
            plan.table,
            plan.actual_q,
            plan.lengths,
            float(scale),
            output,
            self.maximum,
            self.total,
        )
        output = output[:, :heads].reshape(rows, -1)
        live = plan.valid_rows[:, None].expand(-1, self.width).reshape(rows)
        output.masked_fill_(~live[:, None], 0)
        return output

    def _maintain_tail(self, plan: LocalPlan, layer_index: int, resident) -> None:
        """Refill the 256-token ring from the host cache when it went cold.

        The ring keeps the newest ``TAIL_TOKENS`` positions of a request, so a
        normal decode step only has to append its own window (done by the
        caller). First use, preemption and prefix rewinds break the
        position continuity and need the last ``TAIL_TOKENS - width`` history
        rows copied from the external host cache.
        """
        manager = self.manager
        width = self.width
        history = TAIL_TOKENS - width
        ring = self.ring_next.setdefault(layer_index, {})
        stale: list[tuple[int, int, int]] = []
        for request in range(plan.batch_size):
            row = int(plan.requests_cpu[request])
            start = int(plan.positions_cpu[request, 0])
            if ring.get(row) != start:
                stale.append((request, row, start))
            ring[row] = int(plan.positions_cpu[request, width - 1]) + 1
        if not stale:
            return
        spans = []
        owners = []
        for _, row, start in stale:
            spans.append(torch.arange(start - history, start, dtype=torch.int64))
            owners.append(torch.full((history,), row, dtype=torch.int64))
        positions = torch.cat(spans).to(manager.device)
        owned_by = torch.cat(owners).to(manager.device)
        physical = manager.req_to_token_pool.req_to_token[owned_by, positions].reshape(
            -1
        )
        destinations = torch.arange(
            history * len(stale), dtype=torch.int32, device=manager.device
        )
        self.staging.gather_tensor(
            manager.host_kv_buffer[layer_index].view(torch.uint8).view(-1, 656),
            manager.dev_ptr_list[layer_index],
            physical,
            dst_rows=destinations,
            valid=physical >= 0,
            block_dim=24,
        )
        staged = self.staging.buffer[: destinations.numel()].view(-1, 656)
        resident_rows = resident.view(-1, 656)
        window = self.capacity + TAIL_TOKENS
        for index, (_, row, start) in enumerate(stale):
            slots = torch.arange(start - history, start, dtype=torch.int64)
            slots = ((slots % TAIL_TOKENS) + self.capacity + row * window).to(
                manager.device
            )
            resident_rows.index_copy_(
                0,
                slots,
                staged[index * history : (index + 1) * history],
            )
