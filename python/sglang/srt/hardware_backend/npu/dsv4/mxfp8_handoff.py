# SPDX-License-Identifier: Apache-2.0
"""Ascend MXFP8 direct write from Mega-mHC into the next sublayer.

The Mega-mHC boundary kernel already materializes the next hyper-connection's
normed rows. DeepGEMM-Ascend's ``mega_mhc`` can write those same rows a second
time as MXFP8 -- ``y_fp8`` plus exactly one scale destination -- while they are
still in UB, which removes the standalone ``npu_dynamic_mx_quant`` the next
sublayer would otherwise run and, for the MegaMoE flavour, the two ``copy_``s
into the EP symmetric buffer as well.

Two destinations exist and differ only in the scale layout:

``routed``
    Row-major ``[rows, hidden // 64]`` int16 UE8M0 words, two block-32 exponent
    bytes packed per word. This is ``x``/``x_sf`` of the DeepGEMM-Ascend
    ``SymmBuffer`` that MegaMoE reads, so the producer writes the buffer the
    consumer loads from and no staging copy is left.
``gemm``
    Column-major ``[rows, hidden // 64]`` int16 (``stride(0) == 1``), which is
    what ``deep_gemm.experimental.v41f_qkv_lora`` takes for its activation SF.

The producer tags the rows tensor it filled; each consumer verifies the tag and
the view it is about to read. A leading slice of the staged rows still counts --
``_forward_real_rows`` re-enters attention with ``x[:real_num_tokens]`` of a
padded batch, whose leading rows the kernel already quantized, and both
consumers index the scale factors through ``stride(1)``, so the shorter view
stays legal. Anything else -- a different buffer, an interior slice, another
tensor, a grow row set -- falls back to the ordinary dynamic quantization, so
the handoff can only ever skip work it actually did.
"""

from __future__ import annotations

from functools import lru_cache
from inspect import signature
from typing import Any, NamedTuple, Optional

import torch

from sglang.srt.environ import envs

# Set on the normed rows the producer filled, mirroring the CUDA MegaMoE
# ``MEGA_MOE_INPUT_TAG`` handoff in ``layers/moe/mega_moe.py``. A tensor
# attribute is bound to one Python object, so a re-viewed or copied activation
# reads no tag and takes the fallback.
MXFP8_HANDOFF_TAG = "_npu_mhc_mxfp8_handoff"

# ``aclnnDynamicMxQuant`` scale_algorithm: 0 derives the E8M0 exponent straight
# from the block maximum, 1 rounds it up to the destination FP8 range. The
# Mega-mHC epilogue quantizes with 1, so the fallback has to ask for the same
# exponent or the same rows would quantize differently depending on which path
# produced them.
SCALE_ALG_CEIL = 1

# Row bound for the scratch ``gemm`` flavour only. That consumer is the fused
# DSv4.1 QKV kernel, which runs for decode and target verify, so the pair is a
# per-graph temporary. The ``routed`` flavour has no bound of its own: it fills
# the rows of the EP registration, which is already sized for prefill.
MAX_HANDOFF_ROWS = 4096

# The producer is the same kernel in both flavours, and it requires the hidden
# size it normalizes to be a positive multiple of 1024.
HIDDEN_MULTIPLE = 1024


class Mxfp8Handoff(NamedTuple):
    """MXFP8 rows the Mega-mHC kernel wrote for one sublayer's input."""

    rows: int
    x_fp8: torch.Tensor
    sf: torch.Tensor
    routed: bool
    # The ``SymmBuffer`` these views belong to; None for a scratch pair.
    buffer: Any = None
    # The rows tensor the kernel filled, kept alive so a prefix of it stays
    # recognisable (``_forward_real_rows`` re-enters attention with one).
    src: Optional[torch.Tensor] = None

    def covers(self, rows: int, hidden: int) -> bool:
        return (
            self.rows == rows
            and self.x_fp8.shape == (rows, hidden)
            and self.sf.shape == (rows, hidden // 64)
            and self.x_fp8.dtype == torch.float8_e4m3fn
            and self.sf.dtype == torch.int16
        )

    def prefix(self, rows: int) -> Mxfp8Handoff:
        """The first ``rows`` of the same staging.

        Both consumers read the scale factors through their ``stride(1)``, and
        that stride stays the padded one, so a shorter view is still a legal
        MN-major layout for them (``stride(1) >= rows``).
        """
        return self._replace(rows=rows, x_fp8=self.x_fp8[:rows], sf=self.sf[:rows])


@lru_cache(maxsize=1)
def has_mega_mhc_fp8_output() -> bool:
    """Whether the installed DeepGEMM-Ascend can write the MXFP8 epilogue."""
    try:
        import deep_gemm
    except ImportError:
        return False
    mega_mhc = getattr(deep_gemm, "mega_mhc", None)
    if not callable(mega_mhc):
        return False
    try:
        params = signature(mega_mhc).parameters
    except (TypeError, ValueError):
        params = {}
    # The Python wrapper can be newer than its loaded pybind extension; pybind
    # also exposes the accepted keywords in the function docstring.
    doc = getattr(mega_mhc, "__doc__", None) or ""
    return all(
        name in params or name in doc for name in ("y_fp8", "y_gemm_sf", "y_routed_sf")
    )


def handoff_enabled() -> bool:
    return envs.SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF.get() and has_mega_mhc_fp8_output()


def fallback_scale_alg() -> Optional[int]:
    """The ``npu_dynamic_mx_quant`` algorithm every fallback must ask for.

    Pinned for the whole model, not per call: the handoff and the fallback then
    agree on the E8M0 exponent for identical input rows.
    """
    return SCALE_ALG_CEIL if handoff_enabled() else None


# The last staging, so a leading slice of it is still recognisable. A slice is a
# different Python object and carries no attribute, which is exactly the case
# ``_forward_real_rows`` creates. Keeping the rows referenced is what makes the
# match sound: a live tensor's storage cannot be handed out again, so another
# tensor cannot report the same ``data_ptr``.
_staged: Optional[Mxfp8Handoff] = None


def stage(rows: torch.Tensor, handoff: Mxfp8Handoff) -> None:
    """Publish ``handoff`` for the consumer of these exact activation rows."""
    global _staged
    _staged = handoff._replace(src=rows)
    setattr(rows, MXFP8_HANDOFF_TAG, _staged)


def clear() -> None:
    """Drop the last staging; tests and teardown use it."""
    global _staged
    _staged = None


def _prefix_hit(handoff: Mxfp8Handoff, rows: torch.Tensor) -> Optional[Mxfp8Handoff]:
    """``rows`` is a leading slice of the rows the producer filled.

    ``_forward_real_rows`` re-enters attention with ``x[:real_num_tokens]``, a new
    tensor over the same storage. The kernel already quantized those leading rows
    of the padded batch, so they can be claimed as they are. Requiring the same
    ``data_ptr`` (a prefix, not an interior slice), stride and trailing extent
    keeps a different tensor from matching.
    """
    src = handoff.src
    if src is None or rows.data_ptr() != src.data_ptr():
        return None
    if rows.dtype != src.dtype or rows.stride() != src.stride():
        return None
    count = rows.shape[0]
    if count <= 0 or count > handoff.rows or rows.shape[1:] != src.shape[1:]:
        return None
    return handoff.prefix(count)


def take(
    rows: torch.Tensor,
    *,
    buffer: Any = None,
    routed: Optional[bool] = None,
) -> Optional[Mxfp8Handoff]:
    """The handoff staged for these rows, or a leading slice of one."""
    handoff = getattr(rows, MXFP8_HANDOFF_TAG, None)
    if isinstance(handoff, Mxfp8Handoff) and handoff.covers(
        rows.shape[0], rows.shape[-1]
    ):
        claim = handoff
    else:
        # Not the tagged object itself: only the storage it starts at can claim
        # the staging, so a short batch still matches its leading rows.
        claim = _prefix_hit(_staged, rows) if _staged is not None else None
        if claim is None:
            return None
    if routed is not None and claim.routed != routed:
        return None
    if buffer is not None and claim.buffer is not buffer:
        return None
    return claim


def _symm_buffer_of(moe) -> Any:
    """The DeepGEMM-Ascend EP symmetric buffer behind this MoE module."""
    candidates = (
        moe,
        getattr(moe, "experts", None),
        getattr(getattr(moe, "experts", None), "dispatcher", None),
    )
    for candidate in candidates:
        buffer = getattr(candidate, "_mega_moe_symm_buffer", None)
        if buffer is not None:
            return buffer
    return None


def _stages_through_the_buffer(moe) -> bool:
    """Whether this layer's MoE is the DeepGEMM provider, i.e. `_stage_tile`.

    The provider owns that staging for both phases: ``dispatch`` routes every
    DeepGEMM fused op through it regardless of the phase mode, while the CANN
    provider and the MC2 low-latency path take their activations as arguments and
    never read the symmetric buffer.
    """
    dispatcher = getattr(getattr(moe, "experts", None), "dispatcher", None)
    config = getattr(dispatcher, "moe_ascend_ops_config", None)
    return getattr(config, "fused_op_provider", None) == "deepgemm"


def mega_moe_destination(moe, rows: int) -> Optional[Mxfp8Handoff]:
    """The symmetric-buffer rows the next MegaMoE will load, if writable.

    The DeepGEMM provider registers the buffer on the layer's first MoE call, so
    the first forward of the process -- and every layer before its own first
    call in that forward -- gets None and quantizes as before. Both capture
    warmups and the captured graph itself already see it.
    """
    if not handoff_enabled():
        return None
    if not _stages_through_the_buffer(moe):
        return None
    buffer = _symm_buffer_of(moe)
    if buffer is None:
        return None
    x, sf = getattr(buffer, "x", None), getattr(buffer, "x_sf", None)
    if x is None or sf is None or x.dim() != 2 or sf.dim() != 2:
        return None
    # The kernel writes fp8 bytes and int16 scale words; a differently typed
    # registration would make either side a numeric cast instead of a copy.
    if x.dtype != torch.float8_e4m3fn or sf.dtype != torch.int16:
        return None
    hidden = x.shape[1]
    if hidden <= 0 or hidden % HIDDEN_MULTIPLE or sf.shape[1] * 64 != hidden:
        return None
    if rows <= 0 or rows > min(x.shape[0], sf.shape[0]):
        return None
    # A borrowed view over the registration, not a copy: the kernel writes the
    # exact rows MegaMoE pulls from.
    dst_x, dst_sf = x[:rows], sf[:rows]
    if not dst_x.is_contiguous() or not dst_sf.is_contiguous():
        return None
    return Mxfp8Handoff(rows, dst_x, dst_sf, True, buffer)


def attention_destination(rows: int, hidden: int, device) -> Optional[Mxfp8Handoff]:
    """A per-forward MXFP8 pair for the fused QKV kernel's activation input."""
    if not handoff_enabled():
        return None
    if rows <= 0 or rows > MAX_HANDOFF_ROWS or hidden % HIDDEN_MULTIPLE:
        return None
    x_fp8 = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
    # Column-major, and that row stride is the MN-major leading dimension both
    # kernels read: mega_mhc wants it a multiple of four, the fused QKV kernel
    # only wants it at least the token count. Round up so a short batch fits.
    stride = (rows + 3) // 4 * 4
    sf = torch.empty_strided(
        (rows, hidden // 64), (1, stride), dtype=torch.int16, device=device
    )
    return Mxfp8Handoff(rows, x_fp8, sf, False)


def handoff_sf_bytes(handoff: Mxfp8Handoff) -> torch.Tensor:
    """The row-major E8M0 bytes of a ``routed`` handoff.

    ``npu_dynamic_mx_quant`` returns the scale as ``[rows, hidden / 32]``
    one-byte exponents; the packed int16 words view straight back to them.
    """
    return handoff.sf.view(torch.uint8)
