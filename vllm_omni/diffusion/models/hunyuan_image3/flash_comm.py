# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashComm (v1) switch for the HunyuanImage3 DiT.

FlashComm v1 keeps the whole transformer stack on a tensor-parallel *token
shard* of the padded sequence instead of the fully replicated token axis;
only attention and the MoE see the complete token axis:

    layer 0: complete sequence in (from the embedding)
        -> attention on all tokens (layers > 0 all-gather their shard and
           drop the padding rows before ``qkv_proj``; layer 0 needs nothing)
        -> o_proj: matmul + reduce-scatter instead of all-reduce
        -> residual add + RMSNorm on ``num_tokens / tp_size`` tokens (the
           first layer pads and slices its residual once)
        -> all-gather of the normalized hidden states only
        -> MoE on all tokens with its closing reduction patched out
        -> the sparse MoE block reduce-scatters the output back to the shard
        -> shard-local residual add -> next layer (token shard)
    last layer: all-gather the block output and slice the padding rows off

The element-wise section of every block is sequence parallel: the residual
add and the RMSNorms run on ``num_tokens / tp_size`` tokens. The MoE's
reduce-scatter both sums the tensor-parallel partials and produces the next
layer's token shard, so the added residual never has to leave the shard.

This module is the *single source of truth* for the switch. Everything that
has to branch on FlashComm v1 -- the transformer, the row-parallel projection
and the NPU platform glue -- reads it from here, so there is exactly one
environment variable and one gate:

    HY_IMAGE_3_ENABLE_FLASHCOMM1=1

The gate is intentionally conservative: it stays off when the platform is not
NPU or when there is no tensor parallelism, because both cases have no token
axis to shard. The result only depends on process-wide configuration, so it is
resolved once and cached.

The tensor parallel group is built *after* ``import vllm_omni`` (the NPU
platform glue resolves the switch eagerly, the diffusion worker only
initialises the distributed environment later), so the gate is *undecided*
until then: it reports the feature as off instead of raising, and is resolved
properly on the first call that happens once the groups exist.

This module is free of NPU and model imports so it can be used both by the
platform independent transformer and by the Ascend specific glue code.
"""

from __future__ import annotations

import os

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger

logger = init_logger(__name__)

# Environment switch that turns the whole feature on. Named after the model
# (like the other ``HY_IMAGE_3_*`` switches) so the AR and DiT sides of
# HunyuanImage3 share one variable.
FLASH_COMM_V1_ENV: str = "HY_IMAGE_3_ENABLE_FLASHCOMM1"

_FALSY = frozenset({"0", "", "false", "off", "no"})

_gate: bool | None = None


def flash_comm_v1_requested() -> bool:
    """Static gate: environment switch + platform + tensor parallel world size.

    Returns ``False`` while the tensor parallel group does not exist yet,
    without caching that answer, so the caller sees the feature as off during
    import and gets the real decision from the first call made after the
    distributed environment is initialised.
    """
    global _gate
    if _gate is None:
        resolved = _resolve_gate()
        if resolved is None:
            return False
        _gate = resolved
    return _gate


def flash_comm_v1_env_enabled() -> bool:
    """Environment switch only, without touching the parallel groups.

    The Ascend side of the feature (``unique_prefix`` registration, MoE
    all-gather / reduce-scatter) is gated on vllm-ascend's own
    ``enable_flashcomm1``. That has to be decided while the worker config is
    built, i.e. before any parallel group exists, so the propagation reads the
    environment directly. The full gate still applies afterwards.
    """
    return os.getenv(FLASH_COMM_V1_ENV, "0").strip().lower() not in _FALSY


def _tensor_parallel_world_size() -> int | None:
    """Tensor parallel world size, or ``None`` before the groups are built.

    ``get_tensor_model_parallel_world_size`` asserts when the tensor parallel
    group has not been created yet, which is exactly what happens when the NPU
    platform glue resolves this switch while ``vllm_omni`` is being imported.
    """
    try:
        return get_tensor_model_parallel_world_size()
    except AssertionError:
        return None


def _resolve_gate() -> bool | None:
    """Resolve the switch; ``None`` means "not decidable yet"."""
    if os.getenv(FLASH_COMM_V1_ENV, "0").strip().lower() in _FALSY:
        return False

    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_npu():
        logger.info_once(
            "FlashComm v1 is only supported on NPU, ignoring %s.", FLASH_COMM_V1_ENV
        )
        return False

    tp_world_size = _tensor_parallel_world_size()
    if tp_world_size is None:
        # Distributed groups are not initialised yet: decide later.
        return None
    if tp_world_size <= 1:
        logger.info_once(
            "FlashComm v1 requires a tensor parallel world size greater than 1, "
            "disabling it."
        )
        return False
    logger.info_once(
        "HunyuanImage3 FlashComm v1 enabled (tp_size=%d).",
        tp_world_size,
    )
    return True


def fc1_pad_size(num_tokens: int, world_size: int) -> int:
    """Padding that rounds ``num_tokens`` up to a multiple of ``world_size``.

    The DiT concatenates image and text tokens on the same axis, so the token
    count is arbitrary and rarely aligned to the tensor parallel world size.
    The rows are appended before the reduce-scatter (which needs equally sized
    shards) and dropped again when the block output is gathered back.
    """
    return (world_size - (num_tokens % world_size)) % world_size
