# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
import vllm.distributed.parallel_state as vllm_parallel_state
import vllm.forward_context as _vllm_fc
from vllm.config import VllmConfig
from vllm.distributed import get_dp_group, get_ep_group
from vllm.distributed.parallel_state import (
    init_model_parallel_group as vllm_init_model_parallel_group,
)
from vllm.logger import init_logger
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe.moe_comm_method import _MoECommMethods
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

from vllm_omni.diffusion.distributed.parallel_state import (
    get_expert_parallel_group_ranks,
    get_world_group,
)
from vllm_omni.diffusion.forward_context import get_forward_context as omni_get_ctx
from vllm_omni.diffusion.hunyuan_image3_sp8 import expert_route

logger = init_logger(__name__)


def _ensure_forward_context_attr(name: str, annotation: Any, default: Any) -> None:
    if name not in _vllm_fc.ForwardContext.__annotations__:
        _vllm_fc.ForwardContext.__annotations__[name] = annotation
    if not hasattr(_vllm_fc.ForwardContext, name):
        setattr(_vllm_fc.ForwardContext, name, default)


# Fields the Ascend FlashComm operators read unconditionally, with their
# annotation and default:

# * ``pad_size`` is read by ``maybe_all_gather_and_maybe_unpad`` /
#   ``pad_and_reduce``. The diffusion path pads the token axis to a multiple
#   of ``tp_size`` before the attention output projection reduce-scatters it,
#   and publishes that padding here; 0 is the default for forwards that do
#   not use FlashComm.
# * ``dp_metadata`` selects the tensor-parallel branch of those ops (``None``
#   means "no expert parallel data").
# * ``is_draft_model`` / ``is_draft_model_prefill`` gate the MTP special
#   cases, which never apply to a diffusion forward.
# * ``mmrs_fusion`` / ``fc1_pad_size`` are published by the FlashComm v1 aware
#   row-parallel projection and are declared here so the MoE stage can read
#   them back without ``getattr`` defaults.
# * ``moe_comm_type_name`` mirrors ``moe_comm_type`` as a string so the model
#   code can branch on it without importing Ascend enums.
_FLASH_COMM_FORWARD_CONTEXT_FIELDS: tuple[tuple[str, Any, Any], ...] = (
    ("pad_size", int, 0),
    ("dp_metadata", Any, None),
    ("is_draft_model", bool, False),
    ("is_draft_model_prefill", bool, False),
    ("mmrs_fusion", bool, False),
    ("fc1_pad_size", int, 0),
    ("moe_comm_type_name", str | None, None),
)


def ensure_flash_comm_v1_forward_context_attrs() -> None:
    """Declare the FlashComm fields on ``ForwardContext``.

    The diffusion worker builds its own (partial) ``ForwardContext``, so the
    fields the Ascend FlashComm operators read unconditionally have to be
    declared first.
    """
    for name, annotation, default in _FLASH_COMM_FORWARD_CONTEXT_FIELDS:
        _ensure_forward_context_attr(name, annotation, default)


def ensure_flash_comm_v1_forward_context_defaults(forward_context: Any) -> None:
    """Fill in the FlashComm fields a freshly built forward context lacks.

    The diffusion worker re-creates the forward context per forward, so the
    defaults have to be applied to the live object as well.
    """
    for name, _annotation, default in _FLASH_COMM_FORWARD_CONTEXT_FIELDS:
        if not hasattr(forward_context, name):
            try:
                setattr(forward_context, name, default)
            except AttributeError:  # pragma: no cover - slotted context
                logger.warning_once(
                    "Cannot set %s on the forward context; FlashComm v1 may be disabled.",
                    name,
                )


def _init_mc2_group_for_diffusion(
    backend: str,
    local_rank: int,
    group_ranks: list[list[int]],
) -> None:
    import vllm_ascend.distributed.parallel_state as vllm_ascend_parallel_state

    if getattr(vllm_ascend_parallel_state, "_MC2", None) is not None:
        return
    vllm_ascend_parallel_state._MC2 = vllm_init_model_parallel_group(
        group_ranks,
        local_rank,
        backend,
        group_name="mc2",
    )


def _select_moe_comm_method(vllm_config: VllmConfig) -> MoECommType | None:
    soc_version = get_ascend_device_type()
    if not vllm_config.parallel_config.enable_expert_parallel or get_ep_group().world_size == 1:
        moe_comm_type = MoECommType.ALLGATHER
    elif soc_version in {AscendDeviceType.A2}:
        moe_comm_type = MoECommType.ALLGATHER
    elif soc_version in {AscendDeviceType.A3}:
        moe_comm_type = MoECommType.ALLTOALL
    elif soc_version in {AscendDeviceType._310P}:
        moe_comm_type = MoECommType.ALLGATHER
    elif soc_version in {AscendDeviceType.A5}:
        moe_comm_type = MoECommType.ALLGATHER
        #moe_comm_type = MoECommType.ALLTOALL
    else:
        raise ValueError(f"Unsupported soc_version: {soc_version}")
    return moe_comm_type


def select_moe_comm_type() -> MoECommType | None:
    """MoE communication type the Ascend runner uses in the diffusion worker."""
    return _select_moe_comm_method(vllm_config=omni_get_ctx().vllm_config)


def prepare_fused_moe_runtime() -> None:
    vllm_config = omni_get_ctx().vllm_config

    backend = torch.distributed.get_backend(get_world_group().device_group)
    local_rank = get_world_group().local_rank
    _init_mc2_group_for_diffusion(
        backend=backend,
        local_rank=local_rank,
        group_ranks=get_expert_parallel_group_ranks(),
    )

    moe_comm_type = _select_moe_comm_method(vllm_config=vllm_config)
    _ensure_forward_context_attr("num_tokens", int | None, None)
    _ensure_forward_context_attr("in_profile_run", bool, False)
    _ensure_forward_context_attr("moe_comm_type", MoECommType | None, moe_comm_type)
    _ensure_forward_context_attr("moe_comm_method", Any, _MoECommMethods.get(moe_comm_type))
    _ensure_forward_context_attr("flash_comm_v1_enabled", bool, False)
    _ensure_forward_context_attr("max_tokens_across_dp", int | None, None)
    _ensure_forward_context_attr("max_tokens_across_pcp", int | None, None)
    # The decoder layer reads ``moe_comm_type_name`` *before* the first MoE
    # forward of a pass (to decide whether to all-gather the normalized hidden
    # states), so the class-level default must be the real value, not ``None``.
    _ensure_forward_context_attr(
        "moe_comm_type_name",
        str | None,
        moe_comm_type.name if moe_comm_type is not None else None,
    )
    ensure_flash_comm_v1_forward_context_attrs()
    _force_tp_shared_experts_for_flash_comm_v1()
    _patch_moe_finalize_for_token_shard_reduce()
    _patch_moe_runner_final_reduce()


def _force_tp_shared_experts_for_flash_comm_v1() -> None:
    """Keep the shared experts on the tensor-parallel FlashComm path.

    ``AscendConfig.enable_shared_expert_dp`` defaults to
    ``enable_flashcomm1``, so it is switched on together with FlashComm v1.
    That flag tells the Ascend MoE runner to treat the shared experts as
    replicated over TP and to skip both the all-gather before and the
    reduce-scatter after them (``_flashcomm_uses_tp_shared_experts`` becomes
    ``False``).

    HunyuanImage3's shared MLP is *sharded*, not replicated
    (``MergedColumnParallelLinear`` + ``RowParallelLinear(reduce_results=False)``),
    so skipping them leaves every rank with an unreconciled tensor-parallel
    partial sum on its own token shard: the output is numerically wrong even
    though all shapes line up. Force the TP path whenever FlashComm v1 is on.
    """
    from vllm_omni.diffusion.models.hunyuan_image3.flash_comm import flash_comm_v1_requested

    if not flash_comm_v1_requested():
        return

    try:
        from vllm_ascend.utils import enable_sp_by_pass, get_ascend_config

        ascend_config = get_ascend_config()
    except Exception:  # pragma: no cover - ascend config not initialised
        return

    if getattr(ascend_config, "enable_shared_expert_dp", False):
        ascend_config.enable_shared_expert_dp = False
        logger.info_once(
            "FlashComm v1: disabling enable_shared_expert_dp so the shared experts keep "
            "the tensor-parallel all-gather / reduce-scatter path."
        )
    try:
        sp_by_pass = enable_sp_by_pass()
    except Exception:  # pragma: no cover
        sp_by_pass = False
    if sp_by_pass:
        logger.warning_once(
            "FlashComm v1: enable_sp_by_pass is enabled, which forces the shared experts "
            "onto the replicated (DP) path and breaks their tensor-parallel weights."
        )


_moe_finalize_patched = False
_moe_runner_reduce_patched = False


def _moe_output_is_token_sharded() -> bool:
    """Whether the MoE stage output is reduce-scattered by the model.

    FlashComm v1 keeps the token axis sharded between the attention output
    projection and the end of the decoder layer: the sparse MoE block
    reduce-scatters the stage output back to the token shard (summing the
    tensor-parallel partials of the shared and the routed experts in one
    collective), so the MoE stage itself must not reduce anything.
    """
    from vllm_omni.diffusion.models.hunyuan_image3.flash_comm import flash_comm_v1_requested

    return flash_comm_v1_requested()


def _patch_moe_finalize_for_token_shard_reduce() -> None:
    """Keep the all-gather MoE finalize a no-op under FlashComm v1.

    vllm-ascend closes the all-gather MoE stage inside ``finalize``: with
    ``flash_comm_v1_enabled`` on it *reduce-scatters* the routed output, and
    with the flag off it *all-reduces* it. FlashComm v1 runs the experts on
    the complete sequence with the flag off and lets the sparse MoE block
    reduce-scatter the combined output (see ``_sparse_moe_block_forward`` in
    ``models.hunyuan_image3``), so any reduction here would either reduce the
    routed output twice or reduce it separately from the shared one.

    Returning the routed output unchanged keeps it next to the (TP sharded,
    ``reduce_results=False``) shared expert output; the runner sums the two
    and the block reduce-scatter is the single reduction point.
    """
    global _moe_finalize_patched
    if _moe_finalize_patched:
        return

    try:
        from vllm_ascend.ops.fused_moe.prepare_finalize import (
            PrepareAndFinalizeWithAllGather,
        )
    except Exception:  # pragma: no cover - vllm-ascend layout changed
        logger.warning_once(
            "FlashComm v1: cannot locate PrepareAndFinalizeWithAllGather; the MoE "
            "stage keeps the all-gather + reduce-scatter pair."
        )
        _moe_finalize_patched = True
        return

    original_finalize = PrepareAndFinalizeWithAllGather._finalize_with_ep_group

    def _finalize_with_ep_group(self, hidden_states):
        if _moe_output_is_token_sharded() and int(getattr(self.moe_config, "pcp_size", 1)) <= 1:
            return hidden_states
        return original_finalize(self, hidden_states)

    PrepareAndFinalizeWithAllGather._finalize_with_ep_group = _finalize_with_ep_group
    _moe_finalize_patched = True


def _patch_moe_runner_final_reduce() -> None:
    """Skip the MoE runner's closing all-reduce under FlashComm v1.

    ``AscendMoERunner._maybe_reduce_final_output`` all-reduces the combined
    shared + routed output on the all-gather communication path (the flag is
    off, see ``fused_moe_forward_context_pre_hook``). FlashComm v1 instead
    hands the unreduced complete sequence to the sparse MoE block, whose
    reduce-scatter is the single reduction point and also produces the token
    shard the decoder layer continues with -- an all-reduce here would reduce
    the output a second time.
    """
    global _moe_runner_reduce_patched
    if _moe_runner_reduce_patched:
        return

    try:
        from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
    except Exception:  # pragma: no cover - vllm-ascend layout changed
        logger.warning_once(
            "FlashComm v1: cannot locate AscendMoERunner; the MoE stage keeps its "
            "closing all-reduce and the block output stays on the complete sequence."
        )
        _moe_runner_reduce_patched = True
        return

    original_reduce = AscendMoERunner._maybe_reduce_final_output

    def _maybe_reduce_final_output(self, states, trunc_size):
        if _moe_output_is_token_sharded():
            return states[..., :trunc_size]
        return original_reduce(self, states, trunc_size)

    AscendMoERunner._maybe_reduce_final_output = _maybe_reduce_final_output
    _moe_runner_reduce_patched = True


def reset_fused_moe_forward_context() -> None:
    try:
        forward_context = _vllm_fc.get_forward_context()
    except AssertionError:
        return

    # MoE input token counts can change between transformer forwards, for
    # example when text tokens are present only in some forwards. Clear cached
    # DP/PCP padding bounds so the first MoE layer recomputes them.
    forward_context.max_tokens_across_dp = None
    forward_context.max_tokens_across_pcp = None


def _set_max_tokens(forward_context: Any, hidden_states: torch.Tensor) -> None:
    if (
        getattr(forward_context, "max_tokens_across_dp", None) is not None
        or getattr(forward_context, "max_tokens_across_pcp", None) is not None
    ):
        return

    num_tokens_before_pcp = hidden_states.shape[0]
    dp_metadata = getattr(forward_context, "dp_metadata", None)
    if dp_metadata is not None:
        max_tokens_across_dp = int(dp_metadata.num_tokens_across_dp_cpu.max().item())
        forward_context.max_tokens_across_dp = max_tokens_across_dp
        # DP prepare pads each rank to max_tokens_across_dp, then gathers
        # all DP ranks before the PCP gather.
        num_tokens_before_pcp = max_tokens_across_dp * get_dp_group().world_size

    pcp_group = getattr(vllm_parallel_state, "_PCP", None)
    if pcp_group is None or getattr(pcp_group, "world_size", 1) <= 1:
        return

    if expert_route.get() is not None and pcp_group.world_size == 8 and dp_metadata is None:
        # Ulysses auto-padding guarantees equal token counts on these eight ranks.
        forward_context.max_tokens_across_pcp = int(num_tokens_before_pcp)
        return
    gathered_num_tokens: list[int | None] = [None] * pcp_group.world_size
    torch.distributed.all_gather_object(
        gathered_num_tokens,
        int(num_tokens_before_pcp),
        group=pcp_group.cpu_group,
    )
    if any(num_tokens is None for num_tokens in gathered_num_tokens):
        raise RuntimeError(f"Failed to gather MoE PCP token counts: {gathered_num_tokens}")
    forward_context.max_tokens_across_pcp = max(gathered_num_tokens)


def fused_moe_forward_context_pre_hook(
    module: Any,
    args: Any,
    kwargs: Any,
) -> None:
    forward_context = _vllm_fc.get_forward_context()
    ensure_flash_comm_v1_forward_context_defaults(forward_context)

    hidden_states = kwargs.get("hidden_states")
    if hidden_states is None and args:
        hidden_states = args[0]
    if hidden_states is not None:
        _set_max_tokens(forward_context, hidden_states)

    moe_comm_type = _select_moe_comm_method(vllm_config=omni_get_ctx().vllm_config)
    forward_context.moe_comm_type = moe_comm_type
    method = _MoECommMethods.get(moe_comm_type)
    if expert_route.get() is not None:
        from .hunyuan_image3_moe import optimized_method

        if get_ep_group().world_size != 8:
            raise RuntimeError("HY3_SP8_EP8 requires eight EP ranks")
        method = optimized_method(method)
    forward_context.moe_comm_method = method
    forward_context.moe_comm_type_name = moe_comm_type.name if moe_comm_type is not None else None

    # Only the element-wise section between the attention output projection and
    # the MoE is sharded by FlashComm v1, and the all-gather that closes it
    # hands the complete sequence back, so the MoE stage keeps its stock
    # communication pattern: the experts run on the complete sequence and the
    # stage is closed by a single tensor-parallel all-reduce.
    #
    # Turning ``flash_comm_v1_enabled`` on for the MoE would instead let the
    # all-gather prepare/finalize pair all-gather the sequence again, run the
    # experts on it and reduce-scatter the result -- a second (and duplicated)
    # shard round trip that also reduces the routed output separately from the
    # shared one. Keeping the flags off leaves the reduction to
    # ``_maybe_reduce_final_output``, which collapses the shared and the routed
    # output with one all-reduce (see
    # ``_patch_moe_finalize_for_token_shard_reduce``).
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX

    forward_context.flash_comm_v1_enabled = False
    _EXTRA_CTX.flash_comm_v1_enabled = False
