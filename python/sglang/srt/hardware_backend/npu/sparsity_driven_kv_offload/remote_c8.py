"""Eager C8 manager integration for the remote CPU DU/Gather Pool.

The initial uploader deliberately synchronizes and sends confirmed full pages
through Store control RPCs. Decode miss payloads use native grouped URMA, not
Python H2D copies. This is a correctness path, not an asynchronous PUT path.
"""

import atexit
import json
import secrets
from pathlib import Path

import torch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_lim import (
    LIMSelection,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.remote_pool import (
    MTP3RemotePool,
    RemotePoolConnection,
)


class RemoteC8Controller:
    def __init__(self, manager):
        from kvcache_scatter_copy_custom_ops import custom_ops_lib

        self.manager = manager
        raw = json.loads(Path(envs.SGLANG_NPU_REMOTE_POOL_CONFIG.get()).read_text())
        if set(raw) != {"devices"}:
            raise ValueError("Remote Pool JSON requires only a devices mapping")
        device = str(torch.device(manager.device))
        cfg = raw["devices"][device]
        required = {"host", "port", "device_eid", "store_endpoint"}
        if not required <= cfg.keys() or set(cfg) - required - {
            "eid_index",
            "pool_eid",
        }:
            raise ValueError("Invalid remote Pool device configuration")
        self.connection_fields = {k: v for k, v in cfg.items() if k != "store_endpoint"}
        self.store_endpoint = cfg["store_endpoint"]
        self.native = custom_ops_lib
        self.store = self.remote = None
        self.namespace = secrets.randbits(62)
        # Single-cohort state. ``cohort`` maps request id -> dense row
        # (first-appearance order 0..b-1); the row_* arrays are indexed by row.
        self.cohort = None
        self.cohort_invalidated = False
        self.row_handles = None
        self.row_pages = None
        self.row_versions = None
        self.group_layers = []
        self.layer_group = {}
        self.shared_slot = {}
        for layer, shared in enumerate(manager.budget.shared_index_layers):
            if not shared:
                self.group_layers.append([])
            if not self.group_layers:
                raise ValueError("IndexShare must start with a Full layer")
            self.group_layers[-1].append(layer)
            self.layer_group[layer] = len(self.group_layers) - 1
            if shared:
                self.shared_slot[layer] = len(self.shared_slot)
        anchors = [g for g in self.group_layers if len(g) > 1]
        if not anchors:
            raise ValueError("Remote Pool requires at least one Shared layer")
        self.first_anchor = anchors[0][0]
        self.capacity = manager.budget.resident_rows - 1
        self.source_capacity = manager.budget.context_len
        manager.remote_mirror.fill_(-1)
        self.batch = None
        atexit.register(self._shutdown)

    def _shutdown(self):
        # Interpreter teardown may already have released the NPU runtime; never
        # raise from an atexit hook.
        try:
            self.close()
        except Exception:  # noqa: BLE001, S110
            pass

    def close(self):
        # Retire the whole cohort only at process teardown. Native close drains
        # the transport before Store handles are released; requests are never
        # closed per request because Store::Close does not reclaim handles.
        if self.remote is not None:
            self.remote.close()
            self.remote = None
        if self.store is not None and self.row_handles:
            handles = [h for h in self.row_handles if h]
            if handles:
                self.store.close_requests(torch.tensor(handles, dtype=torch.int64))
        self.cohort = None
        self.row_handles = None
        self.row_pages = None
        self.row_versions = None
        self.batch = None

    def _open_store(self):
        if self.store is None:
            self.store = self.native.RemoteKvStoreClient(self.store_endpoint)
            layers, rows, capacity, page, width = self.store.layout
            if (
                layers != self.manager.layer_num
                or rows < self.capacity
                or capacity < self.source_capacity
                or page != 128
                or width != 656
            ):
                raise ValueError("Remote Store layout does not match SGLang C8 pool")

    def invalidate_requests(self, request_ids):
        # Pool indices identify reusable slots, not request lifetimes. A reset
        # must invalidate the cohort even if a replacement has a longer prefix.
        if self.cohort is not None and any(
            int(request_id) in self.cohort for request_id in request_ids
        ):
            self.cohort_invalidated = True

    def _begin(self, batch):
        if self.cohort_invalidated:
            raise RuntimeError(
                "Single-cohort Remote Pool: a cohort request was reset; "
                "restart the process before reusing request slots"
            )
        manager = self.manager
        b = batch.batch_size
        positions = batch.positions[: 4 * b].reshape(b, 4).cpu().long()
        if not torch.equal(positions, positions[:, :1] + torch.arange(4)):
            raise ValueError("Remote MTP3 requires consecutive query positions")
        request_ids = batch.req_pool_indices[:b].cpu().long()
        cohort = request_ids.tolist()
        candidates = positions[:, 0] // 128 * 128
        self._open_store()
        # All previous device producers, including MF TP publish, must be
        # complete before CPU reads their host payloads or physical token map.
        torch.npu.current_stream(manager.device).synchronize()

        if self.cohort is None:
            # First cohort: assign dense rows 0..b-1 in first-appearance order
            # and CREATE each Store request exactly once. Handles are opaque
            # descriptor ids from the native BIND table, not tied to the row.
            if b > 16:
                raise ValueError(
                    "Single-cohort Remote Pool supports at most 16 requests; "
                    "split the batch into multiple cohorts"
                )
            if b > self.capacity:
                raise ValueError("Cohort exceeds the resident row capacity")
            self.cohort = {rid: row for row, rid in enumerate(cohort)}
            ordered = sorted(self.cohort.items(), key=lambda kv: kv[1])
            keys = torch.tensor(
                [[self.namespace, row + 1] for _, row in ordered], dtype=torch.int64
            )
            capacities = torch.full((b,), self.source_capacity, dtype=torch.int32)
            handles = self.store.create_requests(keys, capacities).tolist()
            # Native descriptor handles come from the BIND table
            # (lis_send_device.h:80-83), so they need not be 1..b; they only
            # need to be positive and unique per cohort row.
            if len(set(handles)) != b or any(h <= 0 for h in handles):
                raise RuntimeError(f"Store returned invalid cohort handles: {handles}")
            self.row_handles = [0] * self.capacity
            self.row_pages = [0] * self.capacity
            self.row_versions = [0] * self.capacity
            for handle, (_, row) in zip(handles, ordered):
                self.row_handles[row] = handle
        elif set(cohort) != set(self.cohort) or len(cohort) != len(self.cohort):
            # One fixed cohort per process. Adding, removing, or reusing a request
            # row changes the set; rows cannot be recycled without a restart.
            # Pure reordering is allowed (native Start does not require order),
            # and ``stable`` is rebuilt below from the current order.
            raise RuntimeError(
                "Single-cohort Remote Pool: requests may not be added, removed, "
                "or have rows reused mid-run; restart the process to start a new "
                "cohort"
            )

        # Incrementally upload only newly confirmed full pages per dense row.
        for rid, end in zip(cohort, candidates.tolist()):
            row = self.cohort[rid]
            start_page, end_page = self.row_pages[row], end // 128
            if end < start_page * 128:
                raise RuntimeError(
                    "Single-cohort Remote Pool: request prefix moved backwards "
                    "(row reused without restart)"
                )
            handle = self.row_handles[row]
            for start in range(start_page, end_page, 64):
                stop = min(start + 64, end_page)
                physical = manager.req_to_token_pool.req_to_token[
                    rid, start * 128 : stop * 128
                ].long()
                host_ids = physical.cpu()
                handles = torch.full((stop - start,), handle, dtype=torch.int64)
                pages = torch.arange(start, stop, dtype=torch.int32)
                for layer in range(manager.layer_num):
                    if manager.budget.shared_index_layers[layer]:
                        source = (
                            manager.host_kv_buffer[layer]
                            .view(torch.uint8)
                            .reshape(-1, 656)
                        )
                        payload = source.index_select(0, host_ids)
                    else:
                        slot = manager.paged_kv_cache.dense_layer_buffer_map[layer]
                        source = (
                            manager.paged_kv_cache.k_buffer[slot]
                            .view(torch.uint8)
                            .reshape(-1, 656)
                        )
                        payload = source.index_select(0, physical).cpu()
                    self.store.put_packed_pages(
                        layer,
                        handles,
                        pages,
                        payload.reshape(-1, 128, 656).contiguous(),
                    )
            done_handles, versions, full_blocks = self.store.wait_put_done(
                torch.tensor([handle], dtype=torch.int64),
                torch.tensor([end_page], dtype=torch.int32),
            )
            if int(done_handles[0]) != handle or int(full_blocks[0]) < end_page:
                raise RuntimeError("Remote Store did not confirm uploaded pages")
            self.row_pages[row], self.row_versions[row] = end_page, int(versions[0])

        bound = torch.zeros((self.capacity, 3), dtype=torch.int64)
        for row in range(len(self.cohort)):
            bound[row] = torch.tensor(
                [
                    self.row_handles[row],
                    self.row_versions[row],
                    self.row_pages[row] * 128,
                ]
            )
        # Dense cohort rows are passed both as ``rows`` and as
        # ``normalized_req_pool_entries`` (same values, positionally ordered by
        # the current request order); handles live in the BIND table and are
        # independent of the row numbering.
        stable = torch.tensor([self.cohort[rid] for rid in cohort], dtype=torch.int64)
        cohort_size = len(self.cohort)
        if self.remote is None:
            config = RemotePoolConnection(
                **self.connection_fields,
                store_id=self.store.store_id,
                source_capacity=self.source_capacity,
                resident_tokens=manager.device_cache_size,
            )
            self.remote = MTP3RemotePool(
                config,
                device=manager.device,
                bound=bound,
                groups=self.group_layers,
                num_layers=manager.layer_num,
                query_heads=manager.budget.copy_sfa_query_heads,
                batch=cohort_size,
            )
        # REFRESH binds the same handles/versions with the updated full-page
        # prefixes; it never issues another CREATE.
        self.remote.begin_step(bound)
        self.batch = batch
        self.request_ids = request_ids
        self.stable = stable
        self.candidates = candidates
        self.visible = positions[:, -1] + 1

    def select(
        self,
        *,
        query,
        weights,
        key,
        block_table,
        forward_batch,
        layer_id,
        query_scale,
        key_scale,
    ):
        batch = forward_batch
        b = batch.batch_size
        local = layer_id - self.manager.start_layer
        if local == self.first_anchor:
            self.batch = None
        # Memory profiling uses padding request row zero; do not CREATE or
        # connect real Pool state for those synthetic forwards.
        ids = batch.req_pool_indices[:b].cpu()
        if b == 0 or bool((ids == 0).all()):
            return None
        if bool((ids <= 0).any()) or query.shape[0] != 4 * b:
            raise ValueError("Remote eager MTP3 does not accept mixed padding or Q!=4")
        # Native CPU DU requires at least 2048 durable candidate tokens.
        # Keep the existing rolling path for the whole short-context batch.
        if bool((batch.positions[: 4 * b].reshape(b, 4)[:, 0] < 2048).any()):
            return None
        if local == self.first_anchor:
            self._begin(batch)
        elif self.batch is not batch:
            raise RuntimeError("Remote group has no prepared forward")
        group = self.layer_group[local]
        device = self.manager.device
        rows = self.stable.to(device=device, dtype=torch.int32)
        modes = torch.full((b,), 2, dtype=torch.int32, device=device)
        full = self.remote.select(
            group,
            query=query,
            key=key,
            weights=weights,
            query_scale=query_scale,
            key_scale=key_scale,
            actual_q=torch.arange(1, b + 1, device=device, dtype=torch.int32) * 4,
            rows=rows,
            candidates=self.candidates.to(device=device, dtype=torch.int32),
            visible=self.visible.to(device=device, dtype=torch.int32),
            row_modes=modes,
            indexer_table=block_table[:b],
            mirror=self.manager.remote_mirror[group],
        )
        return LIMSelection(
            source_ids=full.reshape(4 * b, -1),
            device_slots=None,
            topk_misses=None,
            miss_sources=None,
            miss_slots=None,
            miss_counts=None,
            sparse_rows=modes.bool(),
            valid_rows=modes.bool(),
            request_safe_slots=batch.req_pool_indices[:b],
            resident_safe_slots=rows,
            query_width=4,
            owner_layer=local,
        )

    def attention(self, layer, q, q_rope, batch, scale, current_inputs):
        if batch is not self.batch:
            raise RuntimeError("Remote attention has no matching forward")
        manager = self.manager
        resident = manager.remote_resident[self.shared_slot[layer]]
        budget = manager.device_cache_size
        # offload_v2 has just published this layer's current four tokens. Copy
        # confirmed partial-page history and causal query tokens into parity tails.
        torch.npu.current_stream(manager.device).synchronize()
        source = manager.host_kv_buffer[layer].view(torch.uint8).reshape(-1, 656)
        current, _, valid = current_inputs
        if current is None or current.shape[0] != 4 * batch.batch_size:
            raise ValueError(
                "Remote MTP3 requires four packed current KV rows per request"
            )
        for index, (rid, row, start, end) in enumerate(
            zip(
                self.request_ids.tolist(),
                self.stable.tolist(),
                self.candidates.tolist(),
                self.visible.tolist(),
            )
        ):
            # Draft rows are not necessarily committed to req_to_token yet.
            # Only historical positions may use that map; current KV comes
            # directly from the producer, as in the original rolling path.
            history_end = end - 4
            physical = (
                manager.req_to_token_pool.req_to_token[rid, start:history_end]
                .long()
                .cpu()
            )
            payload = source.index_select(0, physical).to(manager.device)
            slots = (
                torch.arange(start, history_end, device=manager.device) % 256 + budget
            )
            resident[row + 1].view(torch.uint8).reshape(-1, 656).index_copy_(
                0, slots, payload
            )
            if not bool(valid[index * 4 : (index + 1) * 4].all()):
                raise ValueError("Invalid live MTP3 KV producer rows")
            slots = torch.arange(history_end, end, device=manager.device) % 256 + budget
            resident[row + 1].view(torch.uint8).reshape(-1, 656).index_copy_(
                0,
                slots,
                current[index * 4 : (index + 1) * 4].view(torch.uint8).reshape(4, 656),
            )
        pages = (budget + 256) // 128
        table = (self.stable.to(manager.device, dtype=torch.int32) + 1)[
            :, None
        ] * pages + torch.arange(pages, device=manager.device, dtype=torch.int32)[
            None, :
        ]
        out = self.remote.attention(
            layer,
            query=torch.cat((q, q_rope), dim=-1).contiguous(),
            packed_kv=resident.reshape(-1, 128, 1, 656).view(torch.float8_e4m3fn),
            block_table=table,
            scale=scale,
        )
        return out.flatten(1)
