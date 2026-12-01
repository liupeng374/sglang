"""Transactional adapter to remote-offload-ops' native CPU DU implementation.

The caller must commit only after every payload layer has installed the plan.
This module deliberately does not publish device readiness or emulate a Pool.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CpuDUPlan:
    source_ids: torch.Tensor
    destination_slots: torch.Tensor
    miss_counts: torch.Tensor
    unique_miss_source_ids: torch.Tensor
    unique_miss_destination_slots: torch.Tensor
    token_to_slot: torch.Tensor
    generation: int


class CpuDUPlanner:
    """One instance per request incarnation and IndexShare group.

    Reuse the extension algorithm, including its multi-query union/victim policy.
    Keep speculative state private until payload installation succeeds, so a
    failed transfer cannot turn absent KV into a cache hit in the next step.
    """

    def __init__(self, context_capacity: int, cache_budget: int):
        from kvcache_scatter_copy_custom_ops import custom_ops_lib

        if context_capacity <= 0 or cache_budget < 2048:
            raise ValueError(
                "CPU DU needs positive context capacity and budget >= 2048"
            )
        self._update = custom_ops_lib.cpu_lidu_du_update_union
        self._state = torch.full((context_capacity,), -1, dtype=torch.int32)
        self._budget = cache_budget
        self._generation = 0
        self._pending = None

    def prepare(self, topk: torch.Tensor, candidate_length: int) -> CpuDUPlan:
        if self._pending is not None:
            raise RuntimeError("Previous CPU DU plan has not been committed or aborted")
        if topk.device.type != "cpu" or topk.dtype != torch.int32:
            raise ValueError(
                "CPU DU requires CPU int32 top-k; caller owns D2H ordering"
            )
        if tuple(topk.shape) not in ((4, 2048), (4, 1, 2048)):
            raise ValueError(
                "MTP3 CPU DU requires four queries with 2048 top-k entries"
            )
        if not 0 <= candidate_length <= self._state.numel():
            raise ValueError("CPU DU candidate length exceeds request context capacity")
        result = self._update(
            topk.contiguous(),
            self._state.clone(),
            self._budget,
            candidate_length,
            self._generation,
            True,
        )
        plan = CpuDUPlan(
            source_ids=result[0],
            destination_slots=result[1],
            miss_counts=result[2],
            unique_miss_source_ids=result[3],
            unique_miss_destination_slots=result[4],
            token_to_slot=result[6],
            generation=result[7],
        )
        self._pending = plan
        return plan

    def commit(self, plan: CpuDUPlan) -> None:
        if plan is not self._pending:
            raise RuntimeError("Stale or foreign CPU DU plan")
        self._state = plan.token_to_slot
        self._generation = plan.generation
        self._pending = None

    def abort(self, plan: CpuDUPlan) -> None:
        if plan is not self._pending:
            raise RuntimeError("Stale or foreign CPU DU plan")
        self._pending = None
