"""Eager MTP3 bridge to remote-offload-ops LISSend and Scatter-SFA.

Native CPU Pool owns DU, grouped Gather and URMA completion. The caller must
upload full KV pages and obtain PUT_DONE before binding them here. This is a
single-cohort offline bridge: the cohort batch is fixed for the process
lifetime, dense rows are ``0..batch-1``, and Store handles are opaque positive IDs.
Binding columns are (Store handle, version, durable tokens), indexed by dense
cohort row. No mock runtime or Python replacement for the wire protocol is used.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RemotePoolConnection:
    host: str
    port: int
    device_eid: str
    store_id: int
    source_capacity: int
    resident_tokens: int
    eid_index: int = -1
    pool_eid: str = ""


class MTP3RemotePool:
    """One native connection per worker; all operations use its producer stream.

    Eager-only single-cohort bridge. ``batch`` is the fixed cohort concurrency
    (at most 16); it fixes ``network_groups`` and the generation period, while
    ``bound`` still carries capacity rows. It synchronizes status before
    returning from a group, so REFRESH cannot reuse unconsumed slot state.
    Graph replay requires caller-owned step inputs and is not enabled here.
    """

    def __init__(
        self, config, *, device, bound, groups, num_layers, query_heads, batch
    ):
        from kvcache_scatter_copy_custom_ops import custom_ops_lib

        if query_heads not in (32, 64):
            raise ValueError("Remote Scatter-SFA requires 32 or 64 local query heads")
        if not 1 <= batch <= 16:
            raise ValueError(
                "Single-cohort Remote Pool batch must be in [1,16]; split larger "
                "batches into multiple cohorts"
            )
        self.groups = tuple(tuple(group) for group in groups)
        flat = [layer for group in self.groups for layer in group]
        if flat != list(range(num_layers)) or any(len(g) < 1 for g in self.groups):
            raise ValueError("Groups must partition layers in Full, Shared... order")
        if not any(len(g) > 1 for g in self.groups):
            raise ValueError("Remote Pool requires at least one Shared layer")
        if any(len(g) > 9 for g in self.groups):
            raise ValueError("Group APPLIED supports at most eight Shared layers")
        self._check_bound(bound)
        if not 8192 <= config.source_capacity <= 262144 or config.source_capacity % 128:
            raise ValueError(
                "Remote source capacity must be page aligned in [8192,262144]"
            )
        if config.resident_tokens not in (8192, 10240, 12288):
            raise ValueError("Unsupported MTP3 resident budget")
        if config.resident_tokens > config.source_capacity:
            raise ValueError(
                "Remote resident tokens must not exceed the source capacity"
            )
        for feature in (
            "lis_send_group_gather_version",
            "lis_send_fused_output_version",
            "lis_send_weight_stride_version",
        ):
            if getattr(custom_ops_lib, feature, lambda: 0)() < 1:
                raise RuntimeError(f"Rebuild remote-offload-ops: missing {feature}")
        self.native = custom_ops_lib
        self.device = torch.device(device)
        self.config = config
        self.num_layers = num_layers
        self.query_heads = query_heads
        self.capacity = bound.shape[0]
        self.batch = batch
        self.network_groups = (self.batch + 15) // 16
        if any((len(g) - 1) * self.network_groups > 8 for g in self.groups):
            raise ValueError("Grouped Gather exceeds the eight native reply slots")
        self.period = ((num_layers * self.network_groups + 7) // 8) * 8
        self.step = -1
        self.active = None
        self.failed = False
        self.handle = None
        self.bound = bound.clone()
        owners = torch.full(
            (len(self.groups), self.capacity, config.resident_tokens),
            -1,
            dtype=torch.int32,
        )
        self.handle = self.native.lis_send_pool_connect_selection(
            config.host,
            config.port,
            config.device_eid,
            str(self.device),
            owners,
            config.source_capacity,
            self.batch,
            num_layers,
            [group[0] for group in self.groups],
            config.store_id,
            None,
            False,
            config.eid_index,
            config.pool_eid,
            reserve=True,
            group_gather=True,
        )

    @staticmethod
    def _check_bound(bound):
        if (
            bound.device.type != "cpu"
            or bound.dtype != torch.int64
            or bound.ndim != 2
            or bound.shape[1] != 3
            or not 1 <= bound.shape[0] <= 32
            or not bound.is_contiguous()
        ):
            raise ValueError("Pool binding must be contiguous CPU int64 [1..32,3]")
        if bool((bound < 0).any()) or bool((bound[:, 2] % 128 != 0).any()):
            raise ValueError("Invalid Store binding or non-page-aligned durable length")

    def _idle(self):
        if self.handle is None or self.failed or self.active is not None:
            raise RuntimeError(
                "Remote Pool is closed, failed, or has an unconsumed group"
            )

    def begin_step(self, bound):
        self._idle()
        self._check_bound(bound)
        if bound.shape != self.bound.shape:
            raise ValueError("Stable Pool row capacity cannot change")
        # REFRESH performs the native drain/bind handshake before row reuse.
        self.native.lis_send_pool_refresh(self.handle, bound)
        self.bound = bound.clone()
        self.step += 1
        self.generations = (
            torch.arange(self.num_layers * self.network_groups, dtype=torch.int64)
            .reshape(self.num_layers, self.network_groups)
            .add(self.step * self.period + 1)
            .to(self.device)
        )

    def select(
        self,
        group_id,
        *,
        query,
        key,
        weights,
        query_scale,
        key_scale,
        actual_q,
        rows,
        candidates,
        visible,
        row_modes,
        indexer_table,
        mirror,
    ):
        self._idle()
        if self.step < 0:
            raise RuntimeError("Call begin_step before selection")
        group = self.groups[group_id]
        if len(group) < 2:
            raise ValueError("Anchor-only groups must use native attention")
        b = rows.numel()
        if not 1 <= b <= self.batch or tuple(query.shape) != (4 * b, 32, 128):
            raise ValueError("LISSend requires MTP3 [4B,32,128] indexer queries")
        host_rows = rows.cpu().long()
        if (
            host_rows.unique().numel() != b
            or bool((host_rows < 0).any())
            or bool((host_rows >= self.capacity).any())
        ):
            raise ValueError("Eager selection requires distinct live stable Pool rows")
        if actual_q.cpu().tolist() != [4 * (i + 1) for i in range(b)]:
            raise ValueError("MTP3 requires four query tokens per request")
        if bool((row_modes.cpu() != 2).any()):
            raise ValueError("Remote eager bridge accepts sparse rows only")
        durable = candidates.cpu()
        if (
            bool((durable < 0).any())
            or bool((durable % 128 != 0).any())
            or bool((durable > self.bound[host_rows, 2]).any())
        ):
            raise ValueError("Selection exceeds page-aligned PUT_DONE prefix")
        tail = visible.cpu() - durable
        if bool(((tail < 4) | (tail > 256)).any()):
            raise ValueError("MTP3 causal tail must fit two pages")
        # Native LISSend requires an exactly fixed-width logical page table
        # (source_capacity/128). The backend hands us a variable-width prefix
        # (ceil(seq_lens/128)); pad with zeros for pages beyond the causal
        # prefix and trim any padding columns. QLI only dereferences columns in
        # [0, D/128) where D is the durable candidate prefix, so the zero-padded
        # columns beyond it are never read.
        pages = self.config.source_capacity // 128
        table = indexer_table[:b]
        if table.shape[1] != pages:
            padded = table.new_zeros((b, pages))
            cols = min(pages, table.shape[1])
            padded[:, :cols] = table[:, :cols]
            table = padded
        table = table.contiguous()
        ng = self.network_groups
        data = {
            "group": group,
            "next": 1,
            "rows": torch.empty_like(rows),
            "mirror": mirror,
            "prepared": torch.empty(
                (4 * b, 1, 2304), dtype=torch.int32, device=self.device
            ),
            "full": torch.empty(
                (4 * b, 1, 2304), dtype=torch.int32, device=self.device
            ),
            "ticket": torch.zeros((ng, 2), dtype=torch.int64, device=self.device),
            "statuses": torch.zeros(
                ((len(group) - 1) * b, 4), dtype=torch.int64, device=self.device
            ),
            "actual_q": actual_q,
            "batch": b,
            "network_groups": ng,
        }
        self.active = data
        try:
            torch.ops.nanovllm_dsa.lis_send(
                query.contiguous(),
                key,
                weights,
                query_scale.contiguous(),
                key_scale.contiguous(),
                actual_q,
                rows,
                candidates,
                table,
                self.generations[group[1], :ng],
                data["ticket"],
                mirror,
                data["prepared"],
                final_seq_lengths_kv=visible,
                row_modes=row_modes,
                full_attention_indices=data["full"],
                normalized_req_pool_entries=data["rows"],
            )
            ticket = data["ticket"].cpu()
            if bool(ticket[:, 1].any()) or not torch.equal(
                ticket[:, 0], self.generations[group[1], :ng].cpu()
            ):
                raise RuntimeError(f"LISSend failed: {ticket.tolist()}")
        except Exception:
            self.failed = True
            raise
        return data["full"]

    def attention(self, layer, *, query, packed_kv, block_table, scale):
        data = self.active
        if self.failed or data is None or layer != data["group"][data["next"]]:
            raise RuntimeError("Shared layer does not match the active remote group")
        b, ng = data["batch"], data["network_groups"]
        if tuple(query.shape) != (4 * b, self.query_heads, 576):
            raise ValueError("Scatter-SFA requires [4B,H,576], H=32/64")
        ordinal = data["next"] - 1
        status = data["statuses"][ordinal * b : (ordinal + 1) * b]
        last = data["next"] == len(data["group"]) - 1
        generation = self.generations[layer, :ng]
        out = torch.empty(
            (4 * b, self.query_heads, 512), dtype=query.dtype, device=self.device
        )
        maximum = torch.empty(1, dtype=torch.float32, device=self.device)
        total = torch.empty_like(maximum)
        try:
            torch.ops.nanovllm_dsa.copy_sfa_mtp_c8_out(
                query.contiguous(),
                packed_kv,
                data["prepared"],
                block_table.contiguous(),
                data["actual_q"],
                data["rows"],
                generation,
                data["ticket"],
                data["mirror"],
                scale,
                out,
                maximum,
                total,
                status,
                last,
            )
            # Validate this layer's Scatter-SFA reply before publishing APPLIED
            # so a failed install never confirms the group to the Pool.
            result = status.cpu()
            if bool(result[:, 1].any()) or not torch.equal(
                result[:, 0], generation.cpu().repeat_interleave(16)[:b]
            ):
                raise RuntimeError(f"Scatter-SFA failed: {result.tolist()}")
            if last:
                torch.ops.custom.remote_du_applied_out(
                    out, data["rows"], generation, data["statuses"], data["ticket"]
                )
                ticket = data["ticket"].cpu()
                # APPLIED preserves the first payload's ordering ticket. Its
                # input generation identifies the final payload, not the plan.
                expected = self.generations[data["group"][1], :ng].cpu()
                if bool(ticket[:, 1].any()) or not torch.equal(ticket[:, 0], expected):
                    raise RuntimeError(f"Group APPLIED failed: {ticket.tolist()}")
                self.active = None
            else:
                data["next"] += 1
        except Exception:
            self.failed = True
            raise
        return out

    def close(self):
        if self.handle is not None:
            # Native close drains the transport before releasing registered memory.
            self.native.lis_send_pool_close(self.handle)
            self.handle = None
            self.active = None
