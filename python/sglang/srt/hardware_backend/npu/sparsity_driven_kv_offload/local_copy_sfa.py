"""Build CopySFA metadata and invoke the fused packed-C8 scatter+SFA op.

This mirrors the vLLM division of labour: the host DU already produced hit/miss
slots, the staging buffer holds the gathered miss rows, and this module encodes
``prepared_slots``/``routes``/``mirror`` so ``copy_sfa_mtp_c8_out`` can install
KV rows and run sparse+tail attention in one fused call.
"""

from __future__ import annotations

import torch

SPARSE_TOP_K = 2048
TAIL_COLUMNS = 256
ATTENTION_COLUMNS = SPARSE_TOP_K + TAIL_COLUMNS


def load_copy_sfa_op():
    """Resolve ``copy_sfa_mtp_c8_out`` from the built extension, or ``None``."""
    for library in ("nanovllm_dsa", "custom"):
        namespace = getattr(torch.ops, library, None)
        if namespace is None:
            continue
        op = getattr(namespace, "copy_sfa_mtp_c8_out", None)
        if op is not None:
            return op.default
    return None


def build_prepared_slots(
    hit_slots: torch.Tensor,
    hit_mask: torch.Tensor,
    miss_token_ids: torch.Tensor | None = None,
    *,
    top_k: int = SPARSE_TOP_K,
    tail: int = TAIL_COLUMNS,
) -> torch.Tensor:
    """Encode ``[rows, 1, top_k + tail]``: hit=slot, miss=``-token-1``.

    The trailing ``tail`` columns stay ``-1``; the native op fills the tail ring.
    """
    rows = hit_slots.shape[0]
    out = torch.full(
        (rows, 1, top_k + tail), -1, dtype=torch.int32, device=hit_slots.device
    )
    hit_slots = hit_slots.to(torch.int32)
    hit_mask = hit_mask.to(torch.bool)
    if miss_token_ids is None:
        miss = torch.full_like(hit_slots, -1)
    else:
        miss = -miss_token_ids.to(torch.int32) - 1
    out[:, 0, :top_k] = torch.where(hit_mask, hit_slots, miss)
    return out


def build_routes(
    miss_ordinal: torch.Tensor,
    *,
    top_k: int = SPARSE_TOP_K,
    tail: int = TAIL_COLUMNS,
) -> torch.Tensor:
    """Encode per-query union-miss ordinals (``-1`` for hits/tail)."""
    rows = miss_ordinal.shape[0]
    out = torch.full(
        (rows, 1, top_k + tail), -1, dtype=torch.int32, device=miss_ordinal.device
    )
    out[:, 0, :top_k] = miss_ordinal.to(torch.int32)
    return out


@torch.no_grad()
def update_mirror(
    mirror: torch.Tensor,
    token_ids: torch.Tensor,
    slots: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Publish ``token -> packed slot`` for installed rows."""
    token_ids = token_ids.to(torch.int64)
    slots = slots.to(torch.int32)
    if valid is not None:
        token_ids = token_ids[valid.to(torch.bool)]
        slots = slots[valid.to(torch.bool)]
    mirror[token_ids] = slots
    return mirror


def schema_argument_names(op) -> list[str] | None:
    schemas = getattr(op, "_schemas", None)
    if not schemas:
        return None
    return [argument.name for argument in schemas[0].arguments]


def run_copy_sfa(op, tensors: dict, **overrides):
    """Call a schema-driven fused CopySFA op with a name->tensor mapping.

    Building the argument list from the registered schema avoids hard-coding an
    ABI that may differ between wheel versions.
    """
    names = schema_argument_names(op)
    if names is None:
        raise RuntimeError("copy_sfa_mtp_c8_out exposes no registered schema")
    values = dict(tensors)
    values.update(overrides)
    missing = [name for name in names if name not in values]
    if missing:
        raise KeyError(f"missing CopySFA arguments: {', '.join(missing)}")
    return op(*(values[name] for name in names))
