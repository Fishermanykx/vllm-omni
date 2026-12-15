# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashComm-aware row-parallel linear used by the HunyuanImage3 DiT.

vLLM's :class:`RowParallelLinear` finishes with a tensor-parallel
all-reduce, which restores the complete (replicated) token axis before the
following MLP/MoE stage. FlashComm v1 replaces that all-reduce with a
reduce-scatter so the MLP/MoE only handles ``num_tokens / tp_size`` tokens.

The concrete implementation is resolved through
:meth:`OmniPlatform.get_diffusion_model_impl_qualname` so that every platform
gets a sane default and NPU can install the Ascend specific version without
touching the model code again.
"""

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.utils.import_utils import resolve_obj_by_qualname

from vllm_omni.diffusion.models.hunyuan_image3.flash_comm import (
    flash_comm_v1_requested,
)

logger = init_logger(__name__)

# Key used by ``get_diffusion_model_impl_qualname``.
HUNYUAN_ROW_PARALLEL_LINEAR = "hunyuan_row_parallel_linear"


class HunyuanRowParallelLinearDefault(RowParallelLinear):
    """Platform default: behaves exactly like vLLM's ``RowParallelLinear``.

    Kept as a separate class so that platform specific implementations can
    extend it instead of vLLM's base class directly.
    """


_runtime_prepared = False


def HunyuanRowParallelLinear(*args: Any, **kwargs: Any) -> RowParallelLinear:
    """Build the platform specific row-parallel linear used by ``o_proj``.

    The platform is resolved lazily: this runs while the model is built, and
    resolving ``current_omni_platform`` at import time would trigger the
    platform construction too early.
    """
    global _runtime_prepared

    from vllm_omni.platforms import current_omni_platform

    if not _runtime_prepared:
        _runtime_prepared = True
        # Lets the platform declare the per-forward fields the FlashComm aware
        # implementation publishes (a no-op where the feature is unavailable).
        current_omni_platform.prepare_diffusion_op_runtime(
            HUNYUAN_ROW_PARALLEL_LINEAR
        )

    qualname = current_omni_platform.get_diffusion_model_impl_qualname(
        HUNYUAN_ROW_PARALLEL_LINEAR
    )
    impl: type[RowParallelLinear] = resolve_obj_by_qualname(qualname)
    logger.info_once(
        "HunyuanImage3 o_proj: platform=%s impl=%s flash_comm_v1=%s",
        type(current_omni_platform).__name__,
        qualname.rsplit(".", 1)[-1],
        flash_comm_v1_requested(),
    )
    return impl(*args, **kwargs)