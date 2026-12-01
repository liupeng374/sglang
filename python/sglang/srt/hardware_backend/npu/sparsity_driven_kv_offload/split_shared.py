"""Rolling full-topk KV prefetch for split CKV/KPE shared layers."""

from __future__ import annotations

import torch
import torch_npu
from sgl_kernel_npu.sparsity_driven_kv_offload import unidex_copy_inplace

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.c8_resident import (
    selection_masks,
)


class RollingSplitSharedPrefetch:
    """Copy host history ahead of each shared layer into reusable CKV/KPE rows."""

    def __init__(self, manager):
        self.manager = manager
        self.groups = {}
        self.layer_to_anchor = {}
        anchor = None
        for layer, shared in enumerate(manager.budget.shared_index_layers):
            if shared:
                if anchor is not None:
                    self.groups.setdefault(anchor, []).append(layer)
                    self.layer_to_anchor[layer] = anchor
            else:
                anchor = layer

        self.stream = torch.npu.Stream()
        self.kv_buffer = manager.shared_prefetch_kv
        self.rope_buffer = manager.shared_prefetch_rope
        self.ready = torch.npu.Event()
        self.pending = None
        self._cached_sources = None
        self._cached_historical = None

    def start_anchor(self, anchor, batch, plan):
        group = self.groups.get(anchor, ())
        if not group:
            return
        if self.pending is not None:
            self.stream.synchronize()
            self.pending = None
        positions = batch.positions[: plan.source_ids.shape[0]].reshape(
            batch.batch_size, plan.query_width
        )
        self._cached_sources = None
        self._cached_historical = None
        self._prefetch(group[0], batch, plan.source_ids, positions)

    def _prefetch(self, layer, batch, topk, positions):
        if self.pending is not None:
            raise RuntimeError("Rolling split prefetch buffer is still in use.")
        manager = self.manager
        rows, count = topk.shape
        width = positions.shape[1]
        total = rows * count
        if total > self.kv_buffer.shape[0] or total > self.rope_buffer.shape[0]:
            raise RuntimeError("Split shared prefetch exceeds its planned workspace.")

        producer = torch.npu.current_stream(manager.device)
        self.stream.wait_stream(producer)
        for tensor in (topk, positions, batch.seq_lens, batch.req_pool_indices):
            tensor.record_stream(self.stream)
        with torch.npu.stream(self.stream):
            if self._cached_sources is None:
                historical, _ = selection_masks(
                    topk,
                    positions,
                    batch.seq_lens,
                    batch.req_pool_indices,
                    manager.size,
                )
                requests = (
                    batch.req_pool_indices[:, None, None]
                    .expand(-1, width, count)
                    .reshape(rows, count)
                )
                sources = manager.host_source_indices(requests, topk).reshape(-1)
                self._cached_sources = sources
                self._cached_historical = historical
            else:
                historical = self._cached_historical
                sources = self._cached_sources
            destinations = torch.arange(total, dtype=torch.long, device=topk.device)
            valid = historical.reshape(-1)
            selected_kv = self.kv_buffer[:total].view(-1, 1, manager.kv_lora_rank)
            selected_rope = self.rope_buffer[:total].view(
                -1, 1, manager.qk_rope_head_dim
            )
            selected_kv.zero_()
            selected_rope.zero_()
            unidex_copy_inplace(
                manager.host_k_buffer[layer],
                selected_kv,
                sources,
                destinations,
                valid,
                2,
                2,
                block_dim=48,
                src_ptr=manager.dev_ptr_list[layer],
            )
            unidex_copy_inplace(
                manager.host_v_buffer[layer],
                selected_rope,
                sources,
                destinations,
                valid,
                2,
                2,
                block_dim=48,
                src_ptr=manager.rope_dev_ptr_list[layer],
            )
            self.ready.record(self.stream)
        self.pending = (layer, batch, rows, width, count)

    def attention(self, layer_obj, q, q_rope, batch, plan, current_inputs):
        manager = self.manager
        local = layer_obj.layer_id - manager.start_layer
        pending = self.pending
        if (
            pending is None
            or pending[0] != local
            or pending[1] is not batch
            or pending[2] != plan.source_ids.shape[0]
            or pending[3] != plan.query_width
            or pending[4] != plan.source_ids.shape[1]
        ):
            self.pending = None
            raise RuntimeError("Shared split layer has no matching rolling prefetch.")
        self.pending = None
        _, _, rows, width, count = pending
        batch_size = batch.batch_size
        stream = torch.npu.current_stream(manager.device)
        stream.wait_event(self.ready)

        total = rows * count
        selected_kv = self.kv_buffer[:total].view(
            rows, count, 1, manager.kv_lora_rank
        )
        selected_rope = self.rope_buffer[:total].view(
            rows, count, 1, manager.qk_rope_head_dim
        )
        selected_kv.record_stream(stream)
        selected_rope.record_stream(stream)
        historical, current_mask = selection_masks(
            plan.source_ids,
            batch.positions[:rows].reshape(batch_size, width),
            batch.seq_lens,
            batch.req_pool_indices,
            manager.size,
        )
        current, _, current_valid = current_inputs
        if current is not None:
            current_k, current_rope = (
                part.contiguous()
                for part in current.split(
                    [manager.kv_lora_rank, manager.qk_rope_head_dim], dim=-1
                )
            )
            topk = plan.source_ids.reshape(batch_size, width, count)
            row_positions = batch.positions[:rows].reshape(batch_size, width)
            offsets = topk - row_positions[:, :1, None]
            current_rows = (
                torch.arange(batch_size, device=q.device)[:, None, None] * width
                + offsets
            ).reshape(-1).long()
            destinations = torch.arange(total, device=q.device, dtype=torch.long)
            current_mask &= current_valid[:rows].reshape(
                batch_size, width, 1
            ).expand(-1, -1, count).reshape(rows, count)
            for component, output in zip(
                (current_k, current_rope),
                (
                    selected_kv.view(-1, 1, manager.kv_lora_rank),
                    selected_rope.view(-1, 1, manager.qk_rope_head_dim),
                ),
            ):
                unidex_copy_inplace(
                    component,
                    output,
                    current_rows,
                    destinations,
                    current_mask.reshape(-1),
                    1,
                    2,
                    block_dim=48,
                )

        valid = historical | current_mask
        sparse_indices = torch.where(
            valid,
            torch.arange(count, dtype=torch.int32, device=q.device)[None, :],
            -1,
        )
        sparse_indices[:, 0] = torch.where(
            valid.any(dim=1),
            sparse_indices[:, 0],
            torch.zeros_like(sparse_indices[:, 0]),
        )
        kv_lengths = valid.sum(dim=1).clamp_min(1).to(torch.int32).contiguous()
        query_ends = torch.ones(rows, dtype=torch.int32, device=q.device)
        heads = q.shape[1]
        padded_heads = manager.budget.copy_sfa_query_heads
        if heads < padded_heads:
            q = torch.nn.functional.pad(q, (0, 0, 0, padded_heads - heads))
            q_rope = torch.nn.functional.pad(
                q_rope, (0, 0, 0, padded_heads - q_rope.shape[1])
            )
        result = torch_npu.npu_sparse_flash_attention(
            query=q.view(rows, 1, q.shape[1], manager.kv_lora_rank).contiguous(),
            key=selected_kv,
            value=selected_kv,
            sparse_indices=sparse_indices.view(rows, 1, 1, count).contiguous(),
            scale_value=layer_obj.scaling,
            actual_seq_lengths_query=query_ends,
            actual_seq_lengths_kv=kv_lengths,
            query_rope=q_rope.view(
                rows, 1, q_rope.shape[1], manager.qk_rope_head_dim
            ).contiguous(),
            key_rope=selected_rope,
            sparse_block_size=1,
            layout_query="BSND",
            layout_kv="BSND",
            sparse_mode=0,
            attention_mode=2,
            return_softmax_lse=False,
        )
        output = result[0] if isinstance(result, tuple) else result
        output = output[:, 0, :heads].reshape(rows, -1)
        live = plan.valid_rows[:, None].expand(-1, width).reshape(rows)
        output.masked_fill_(~live[:, None], 0)

        anchor = self.layer_to_anchor[local]
        group = self.groups[anchor]
        next_index = group.index(local) + 1
        if next_index < len(group):
            self.stream.wait_stream(stream)
            positions = batch.positions[:rows].reshape(batch_size, width)
            self._prefetch(group[next_index], batch, plan.source_ids, positions)
        return torch.nn.functional.pad(output, (0, 0, 0, q.shape[0] - rows))
