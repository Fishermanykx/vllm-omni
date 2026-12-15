# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ascend-specific optimizations for HunyuanImage3.

Two groups of optimizations live here, each with its own switch:

* fused operators (RoPE, Add+RMSNorm, SwiGLU) that the model code calls
  directly;
* patches installed by :func:`apply_patch` -- the direct
  ``torch_npu.npu_fusion_attention`` attention backend with its attention mask
  cache (``HY_IMAGE_3_ENABLE_NPU_FUSION_ATTENTION``, on by default) and
  FlashComm v1, which keeps the element-wise part of every decoder block on
  this rank's tensor-parallel token shard (``HY_IMAGE_3_ENABLE_FLASHCOMM1``).

:func:`apply_patch` is called when ``vllm_omni.platforms.npu`` is imported and
again once the tensor parallel group exists, so it has to stay idempotent.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm_ascend.ops.linear import AscendRowParallelLinear
from vllm_ascend.ops.linear_op import SequenceRowParallelOp

from vllm_omni.diffusion.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
)
from vllm_omni.diffusion.attention.backends.registry import (
    DiffusionAttentionBackendEnum,
    register_diffusion_backend,
)
from vllm_omni.diffusion.attention.backends.sdpa import _maybe_reshape_attn_mask
from vllm_omni.diffusion.models.hunyuan_image3.flash_comm import (
    fc1_pad_size,
    flash_comm_v1_requested,
)
from vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_transformer import (
    _apply_hunyuan_image3_add_rms_norm,
    HunyuanImage3DecoderLayer,
    HunYuanAttention,
    HunYuanSparseMoeBlock,
)

logger = init_logger(__name__)

_FUSED_ROPE_ENV = "VLLM_OMNI_HUNYUAN_IMAGE3_FUSED_ROPE"
_ROPE_PREEXPAND_ENV = "VLLM_OMNI_HUNYUAN_IMAGE3_ROPE_PREEXPAND"
_FUSED_ADD_RMS_NORM_ENV = "VLLM_OMNI_HUNYUAN_IMAGE3_FUSED_ADD_RMS_NORM"
_FUSED_SWIGLU_ENV = "DIT_FUSE_SWIGLU"
_FUSED_SWIGLU_LOG_ENV = "DIT_FUSE_LOG"
_NPU_FUSION_ATTN_ENV = "HY_IMAGE_3_ENABLE_NPU_FUSION_ATTENTION"
_DISABLED_VALUES = frozenset({"0", "false", "no", "off", "disabled", "disable"})
_missing_fused_rope_logged = False
_missing_fused_add_rms_norm_logged = False
_fused_swiglu_patched = False
_attention_backend_installed = False
_attention_forward_installed = False
_flash_comm_installed = False


def _is_optimization_enabled(env_name: str) -> bool:
    """Return ``False`` only when an optimization is explicitly disabled."""
    value = os.environ.get(env_name, "").strip().lower()
    return value not in _DISABLED_VALUES


def is_hunyuan_image3_fused_rope_enabled() -> bool:
    """Return whether HunyuanImage3 Q/K fused RoPE is enabled.

    The optimization is enabled by default. Set
    ``VLLM_OMNI_HUNYUAN_IMAGE3_FUSED_ROPE=0`` before starting the process to
    restore the original two single-input RoPE calls.
    """
    return _is_optimization_enabled(_FUSED_ROPE_ENV)


def is_hunyuan_image3_fused_rope_available() -> bool:
    """Return whether the enabled HunyuanImage3 fused RoPE API is callable."""
    return is_hunyuan_image3_fused_rope_enabled() and callable(getattr(torch_npu, "npu_apply_rotary_pos_emb", None))


def is_hunyuan_image3_fused_add_rms_norm_enabled() -> bool:
    """Return whether HunyuanImage3 fused Add+RMSNorm is enabled.

    The optimization is enabled by default. Set
    ``VLLM_OMNI_HUNYUAN_IMAGE3_FUSED_ADD_RMS_NORM=0`` before starting the
    process to restore the separate residual add and RMSNorm calls.
    """
    return _is_optimization_enabled(_FUSED_ADD_RMS_NORM_ENV)


def is_hunyuan_image3_fused_add_rms_norm_available() -> bool:
    """Return whether the enabled fused Add+RMSNorm API is callable."""
    return is_hunyuan_image3_fused_add_rms_norm_enabled() and callable(getattr(torch_npu, "npu_add_rms_norm", None))


def apply_hunyuan_image3_add_rms_norm_npu(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    fallback: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse the post-attention residual add and RMSNorm when available.

    The second returned tensor is the sum before normalization and remains the
    residual for the following MLP branch. Runtime errors from the fused operator
    are not caught because the operator may have already modified its inputs.
    """
    global _missing_fused_add_rms_norm_logged

    fused_enabled = is_hunyuan_image3_fused_add_rms_norm_enabled()
    fused_add_rms_norm = cast(
        Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None,
        getattr(torch_npu, "npu_add_rms_norm", None) if fused_enabled else None,
    )
    if not callable(fused_add_rms_norm):
        if not _missing_fused_add_rms_norm_logged:
            reason = f"disabled by {_FUSED_ADD_RMS_NORM_ENV}" if not fused_enabled else "unavailable in torch-npu"
            logger.debug(
                "HunyuanImage3 fused Add+RMSNorm is %s; using separate residual add and RMSNorm calls",
                reason,
            )
            _missing_fused_add_rms_norm_logged = True
        added = residual + hidden_states
        return fallback(added), added

    normalized, _, added = fused_add_rms_norm(hidden_states, residual, weight, epsilon)
    return normalized, added


def is_hunyuan_image3_rope_preexpand_enabled() -> bool:
    """Return whether model-level cos/sin expansion is enabled.

    Pre-expansion is enabled by default and has an independent kill switch so
    it can be disabled without losing the existing fused Q/K RoPE optimization.
    """
    return _is_optimization_enabled(_ROPE_PREEXPAND_ENV)


def can_preexpand_hunyuan_image3_rope() -> bool:
    """Return whether full-width frequencies may safely enter the fused path."""
    return is_hunyuan_image3_rope_preexpand_enabled() and is_hunyuan_image3_fused_rope_available()


def prepare_hunyuan_image3_rope_frequencies_npu(
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert half-width HunyuanImage3 frequencies to fused BSND layout.

    The model calls this once after sequence-parallel sharding and shares the
    resulting ``[B, S, 1, D]`` tensors across all local decoder layers. A 4-D
    input is accepted so each layer can reuse that prepared pair without copying.
    """
    if cos.shape != sin.shape:
        raise ValueError(f"cos and sin must have identical shapes, got {cos.shape} and {sin.shape}")
    if cos.dtype != sin.dtype or cos.device != sin.device:
        raise ValueError("cos and sin must have the same dtype and device")

    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)

    if cos.ndim == 3:
        if cos.shape[-1] * 2 != head_dim:
            raise ValueError(f"RoPE frequency width must be half of head_dim={head_dim}, got {cos.shape[-1]}")
        cos = torch.cat((cos, cos), dim=-1).unsqueeze(2)
        sin = torch.cat((sin, sin), dim=-1).unsqueeze(2)
    elif cos.ndim == 4:
        if cos.shape[2] != 1 or cos.shape[-1] != head_dim:
            raise ValueError(f"Full-width RoPE frequencies must have shape [B, S, 1, {head_dim}], got {cos.shape}")
    else:
        raise ValueError(f"Hunyuan RoPE frequencies must be [S, D/2], [B, S, D/2], or [B, S, 1, D], got {cos.shape}")

    if cos.shape[1] != seq_len:
        raise ValueError(f"RoPE sequence length mismatch: expected {seq_len}, got {cos.shape[1]}")

    freq_batch = cos.shape[0]
    if freq_batch == 1 and batch_size != 1:
        cos = cos.expand(batch_size, -1, -1, -1)
        sin = sin.expand(batch_size, -1, -1, -1)
    elif freq_batch != batch_size:
        raise ValueError(f"RoPE batch size must be 1 or {batch_size}, got {freq_batch}")

    if cos.device != device or cos.dtype != dtype:
        cos = cos.to(device=device, dtype=dtype)
        sin = sin.to(device=device, dtype=dtype)
    if not cos.is_contiguous():
        cos = cos.contiguous()
    if not sin.is_contiguous():
        sin = sin.contiguous()
    return cos, sin


def apply_hunyuan_image3_rope_npu(
    rope: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply HunyuanImage3 NeoX RoPE to Q/K with the Ascend fused operator.

    ``npu_apply_rotary_pos_emb`` updates query and key in place and returns both
    tensors. Capability is checked before any input is modified; older torch-npu
    packages therefore retain the established pair of single-input RoPE calls.
    Runtime errors from the fused operator are intentionally not caught because
    retrying with already-mutated inputs could apply RoPE twice.
    """
    global _missing_fused_rope_logged

    fused_rope_enabled = is_hunyuan_image3_fused_rope_enabled()
    fused_rope = cast(
        Callable[..., tuple[torch.Tensor, torch.Tensor]] | None,
        getattr(torch_npu, "npu_apply_rotary_pos_emb", None) if fused_rope_enabled else None,
    )
    if not callable(fused_rope):
        if not _missing_fused_rope_logged:
            reason = f"disabled by {_FUSED_ROPE_ENV}" if not fused_rope_enabled else "unavailable in torch-npu"
            logger.debug(
                "HunyuanImage3 fused Q/K RoPE is %s; using the existing two-call single-input RoPE path",
                reason,
            )
            _missing_fused_rope_logged = True
        return rope(query, cos, sin), rope(key, cos, sin)

    if query.ndim != 4 or key.ndim != 4:
        raise ValueError(f"query and key must use BSND layout, got {query.shape} and {key.shape}")
    if query.shape[:2] != key.shape[:2] or query.shape[-1] != key.shape[-1]:
        raise ValueError(f"query and key BSND shapes are incompatible: {query.shape} and {key.shape}")
    if query.dtype != key.dtype or query.device != key.device:
        raise ValueError("query and key must have the same dtype and device")

    batch_size, seq_len, _, head_dim = query.shape
    # Q/K normally become contiguous when BF16 activations are converted to
    # FP32. Keep a guarded copy for FP32 or wrapper inputs that remain strided
    # split views; the in-place NPU operator must not receive aliased views of
    # the original packed QKV tensor.
    if not query.is_contiguous():
        query = query.contiguous()
    if not key.is_contiguous():
        key = key.contiguous()

    cos, sin = prepare_hunyuan_image3_rope_frequencies_npu(
        cos,
        sin,
        batch_size=batch_size,
        seq_len=seq_len,
        head_dim=head_dim,
        dtype=query.dtype,
        device=query.device,
    )

    return fused_rope(
        query,
        key,
        cos,
        sin,
        layout="BSND",
        rotary_mode="half",
    )


# ==================================================================
# SwiGLU 融合 (SiluAndMul -> npu_swiglu)
# ==================================================================
# 背景：vLLM 上游 ``vllm.model_executor.layers.activation.SiluAndMul`` 只实现
# 了 forward_cuda/native/xpu/cpu，没有 forward_npu。``CustomOp.dispatch_forward``
# 在 NPU 平台走 ``is_out_of_tree() -> forward_oot``，而 CustomOp 默认的
# ``forward_oot`` 会 fallback 到 ``forward_native``（Slice + Silu + Mul 三个
# 独立 kernel）。这里通过一次 monkey-patch 把 ``SiluAndMul.forward_oot`` 替
# 换成 ``torch_npu.npu_swiglu``，使 NPU 上所有 ``SiluAndMul`` 实例（包括
# HunyuanImage3 的普通 MLP 与 shared expert）复用同一条融合实现。


def _fused_swiglu_log_enabled() -> bool:
    """SwiGLU patch 生效日志是否开启（默认开）。"""
    return _is_optimization_enabled(_FUSED_SWIGLU_LOG_ENV)


def _log_swiglu(msg: str) -> None:
    if _fused_swiglu_log_enabled():
        print(f"[hunyuan_image3_fusion] {msg}", flush=True)


def is_hunyuan_image3_fused_swiglu_enabled() -> bool:
    """Return whether HunyuanImage3 fused SwiGLU (SiluAndMul->npu_swiglu) is enabled.

    The optimization is enabled by default. Set ``DIT_FUSE_SWIGLU=0`` before
    starting the process to fall back to the native Slice + Silu + Mul path.
    """
    return _is_optimization_enabled(_FUSED_SWIGLU_ENV)


def is_hunyuan_image3_fused_swiglu_available() -> bool:
    """Return whether the enabled fused SwiGLU API is callable."""
    return is_hunyuan_image3_fused_swiglu_enabled() and callable(getattr(torch_npu, "npu_swiglu", None))


def apply_hunyuan_image3_fused_swiglu_patch() -> bool:
    """Install ``torch_npu.npu_swiglu`` as ``SiluAndMul`` forward path.
    Idempotent: safe to call multiple times. Returns ``True`` if the patch has
    been (or was already) applied, ``False`` otherwise.
    """
    global _fused_swiglu_patched
    if _fused_swiglu_patched:
        return True
    if not is_hunyuan_image3_fused_swiglu_enabled():
        return False

    try:
        from vllm.model_executor.layers.activation import SiluAndMul
    except Exception as e:  # pragma: no cover - depends on vLLM install
        _log_swiglu(f"cannot import SiluAndMul: {e!r}")
        return False

    # Someone else (e.g. a future vllm-ascend version) may already provide the
    # NPU forward; do not stack patches on top of it.
    if getattr(SiluAndMul, "_omni_swiglu_patched", False):
        _log_swiglu("SiluAndMul already patched by another module; skip")
        _fused_swiglu_patched = True
        return True

    if not callable(getattr(torch_npu, "npu_swiglu", None)):
        _log_swiglu("torch_npu.npu_swiglu unavailable; skip SwiGLU fusion")
        return False

    warn_holder = {"warned": False}

    def _fused_swiglu_impl(x):
        try:
            return torch_npu.npu_swiglu(x)
        except Exception as e:  # pragma: no cover - runtime fallback
            if not warn_holder["warned"]:
                _log_swiglu(f"npu_swiglu failed, fallback to native: {e!r}")
                warn_holder["warned"] = True
            d = x.shape[-1] // 2
            import torch.nn.functional as F

            return F.silu(x[..., :d]) * x[..., d:]

    def forward_oot(self, x):
        return _fused_swiglu_impl(x)

    def forward(self, x):  # override CustomOp.forward for SiluAndMul
        return _fused_swiglu_impl(x)

    SiluAndMul._orig_forward_oot = SiluAndMul.forward_oot
    SiluAndMul._orig_forward = SiluAndMul.forward
    SiluAndMul.forward_oot = forward_oot
    SiluAndMul.forward = forward  # <-- critical: 让已存在实例也立刻生效

    # 覆盖当前进程里所有已存在的 SiluAndMul 实例的 _forward_method 快照
    rebound = 0
    try:
        import gc

        for obj in gc.get_objects():
            if isinstance(obj, SiluAndMul):
                # 绑定新的 forward_oot 到实例上，替换 __init__ 里存下的旧引用
                try:
                    obj._forward_method = forward_oot.__get__(obj, SiluAndMul)
                    rebound += 1
                except Exception:  # pragma: no cover - defensive
                    pass
    except Exception as e:  # pragma: no cover - defensive
        _log_swiglu(f"failed to rebind existing SiluAndMul instances: {e!r}")

    SiluAndMul._omni_swiglu_patched = True
    _fused_swiglu_patched = True
    _log_swiglu(
        "patched SiluAndMul.forward/forward_oot -> npu_swiglu"
        f" (rebound {rebound} existing instance(s))"
    )
    return True


# Apply the patch at import time so it takes effect exactly like the previous
# ``diffusion/patches/hunyuan_image3_fusion.py`` behavior.
apply_hunyuan_image3_fused_swiglu_patch()


# ==================================================================
# Attention: torch_npu.npu_fusion_attention + attention mask cache
# ==================================================================


class _AttentionMaskCache:
    """Inverted attention mask shared by all decoder layers.

    ``npu_fusion_attention`` expects ``True`` where a position must *not* take
    part in the attention, i.e. the inverse of the mask the model builds, so
    every call would pay a ``logical_not`` for it. HunyuanImage3 hands the
    same mask to all of its layers, so the first layer of a forward inverts it
    and every later layer reuses the result -- ``num_layers - 1`` inversions
    per forward disappear.

    The entry is keyed on the mask's storage (data pointer, shape, stride,
    dtype) plus its version counter when the tensor tracks one; tensors built
    under ``torch.inference_mode`` do not -- and reading ``_version`` raises --
    but they cannot be modified in place either. The mask is keyed *before*
    the ``[B, 1, Q, K]`` reshape, which hands out a fresh tensor on every
    call, so a layer that rebuilds an equal wrapper around the same storage
    (``attention_mask.contiguous()``) still hits. A layer handed a different
    mask simply inverts it again, so the cache never changes the result.

    The cached mask is kept alive by a strong reference, without which the
    data pointer of the entry could be recycled by another tensor.
    """

    def __init__(self) -> None:
        self._mask: torch.Tensor | None = None
        self._inverted: torch.Tensor | None = None
        self._key: tuple | None = None

    def reset(self) -> None:
        """Drop the cached inversion."""
        self._mask = None
        self._inverted = None
        self._key = None

    @staticmethod
    def _key_of(mask: torch.Tensor) -> tuple:
        """Identity of the mask content the cached inversion belongs to."""
        try:
            version = mask._version
        except RuntimeError:  # inference tensor: no version counter, immutable
            version = None
        return (
            mask.data_ptr(),
            tuple(mask.shape),
            tuple(mask.stride()),
            mask.dtype,
            version,
        )

    def get_inverted(
        self,
        mask: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> torch.Tensor:
        """Return the reshaped ``~mask``, recomputed only when it changed."""
        inverted = self._inverted
        if inverted is not None and self._key == self._key_of(mask):
            return inverted

        reshaped = _maybe_reshape_attn_mask(query, key, mask, mask_mode="full_qk")
        inverted = ~reshaped.to(torch.bool)
        self._mask = mask
        self._inverted = inverted
        self._key = self._key_of(mask)
        return inverted


_ATTENTION_MASK_CACHE = _AttentionMaskCache()


class NpuFusionAttentionBackend(FlashAttentionBackend):
    """Attention backend that runs ``torch_npu.npu_fusion_attention`` directly.

    The stock NPU path goes through ``mindiesd.attention_forward``, which
    validates its arguments, looks the operator up in a dispatch table and
    finally calls the same kernel. Calling the kernel directly drops that
    wrapper from every attention call; the numerics are unchanged.
    """

    @staticmethod
    def get_name() -> str:
        return "NPU_FUSION_ATTN"

    @staticmethod
    def get_impl_cls():
        return NpuFusionAttentionImpl


class NpuFusionAttentionImpl(FlashAttentionImpl):
    """``FlashAttentionImpl`` without the MindIE-SD wrapper.

    Mirrors what ``mindiesd.attention_forward`` ends up doing
    (``FlashAttentionScore.forward_attn_bsnd``): invert the mask and call
    ``torch_npu.npu_fusion_attention`` with ``input_layout="BSND"``,
    ``pre_tockens=next_tockens=2147483647`` and ``head_num=query.shape[-2]``.
    """

    # ``npu_fusion_attention`` clamps the sliding window to the full sequence
    # with these values, exactly like the MindIE-SD operator does.
    _MAX_TOKENS = 2147483647

    def forward_fa_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata=None,
    ) -> torch.Tensor:
        attention_mask = attn_metadata.attn_mask if attn_metadata is not None else None
        if attention_mask is not None:
            # The model hands the same mask to every layer of a forward, so
            # the reshape and the inversion are shared (see
            # ``_AttentionMaskCache``).
            attention_mask = _ATTENTION_MASK_CACHE.get_inverted(attention_mask, query, key)

        input_layout = self.qkv_layout or "BSND"
        head_num = query.shape[1] if input_layout == "BNSD" else query.shape[-2]

        return torch_npu.npu_fusion_attention(
            query,
            key,
            value,
            atten_mask=attention_mask,
            input_layout=input_layout,
            scale=self.softmax_scale,
            pre_tockens=self._MAX_TOKENS,
            next_tockens=self._MAX_TOKENS,
            head_num=head_num,
        )[0]


def _install_npu_fusion_attention_backend() -> None:
    """Install :class:`NpuFusionAttentionBackend` for the NPU attention layers.

    Two hooks are used because the backend class may already have been
    resolved -- ``vllm_omni.diffusion.attention.selector`` caches the
    resolution per (backend, head size) pair:

    * ``register_diffusion_backend`` makes every *newly resolved* FLASH_ATTN
      backend the direct ``torch_npu`` one;
    * ``FlashAttentionBackend.get_impl_cls`` is replaced too, so layers built
      from an already resolved backend class still get the direct kernel --
      ``Attention`` asks the backend for its implementation class on every
      construction.
    """
    register_diffusion_backend(
        DiffusionAttentionBackendEnum.FLASH_ATTN,
        f"{NpuFusionAttentionBackend.__module__}.{NpuFusionAttentionBackend.__qualname__}",
    )
    FlashAttentionBackend.get_impl_cls = staticmethod(lambda: NpuFusionAttentionImpl)  # type: ignore[method-assign]
    logger.info_once(
        "HunyuanImage3: using the 'NPU_FUSION_ATTN' attention backend "
        "(torch_npu.npu_fusion_attention, attention mask inverted once per forward)."
    )


def _install_attention_forward() -> None:
    """Reset the mask cache at the start of every transformer forward.

    The first layer of a forward fills the cache and the following layers read
    it, so the entry has to be dropped between forwards: a mask buffer that
    the allocator recycles for a later forward would otherwise be mistaken for
    the previous one, and inference tensors carry no version counter to detect
    that. The same hook also picks the FlashComm v1 attention forward once the
    switch is on, since the switch can only be resolved after the tensor
    parallel group exists.
    """
    stock_attention_forward = HunYuanAttention.forward

    def forward(self, *args: Any, **kwargs: Any):
        if not self.layer_id:
            _ATTENTION_MASK_CACHE.reset()
        if flash_comm_v1_requested():
            return _flash_comm_attention_forward(self, *args, **kwargs)
        return stock_attention_forward(self, *args, **kwargs)

    HunYuanAttention.forward = forward  # type: ignore[method-assign]


# ==================================================================
# FlashComm v1
# ==================================================================
# With ``HY_IMAGE_3_ENABLE_FLASHCOMM1=1`` the whole layer stack runs on this
# rank's *token shard* of the padded sequence; only attention and the MoE see
# the complete token axis:
#
# * the first decoder layer is handed the complete sequence by the model, every
#   later layer all-gathers its shard before ``qkv_proj``;
# * ``o_proj`` is an :class:`AscendHunyuanRowParallelLinear`: a fused
#   matmul + reduce-scatter instead of an all-reduce, so each rank ends up
#   with its own token shard;
# * the residual add and both RMSNorms run on that shard, i.e. on
#   ``1 / tp_size`` of the tokens;
# * the all-gather MoE path runs the experts on the complete sequence and the
#   sparse MoE block reduce-scatters the output back to the shard, so the
#   closing residual add is shard-local (the all-to-all path consumes and
#   returns the shard directly);
# * the last layer all-gathers the block output and drops the padding rows, so
#   the model loop gets the original ``(bs, q_len, hidden_size)`` back.


def _moe_comm_type_name() -> str | None:
    """Name of the Ascend MoE communication type of the current forward."""
    return getattr(get_forward_context(), "moe_comm_type_name", None)


def _all_gather_tokens(hidden_states: torch.Tensor) -> torch.Tensor:
    """All-gather the token (dim 0) axis back to the complete sequence.

    Runs on the tensor parallel group, which is the group the output
    projection reduce-scattered over.
    """
    world_size = get_tensor_model_parallel_world_size()
    gathered = torch.zeros(
        [world_size * hidden_states.shape[0], *hidden_states.shape[1:]],
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    dist.all_gather_into_tensor(
        gathered, hidden_states.contiguous(), group=get_tp_group().device_group
    )
    return gathered.contiguous()


def _reduce_scatter_tokens(hidden_states: torch.Tensor) -> torch.Tensor:
    """Reduce-scatter the complete (padded) sequence back to token shards.

    Sums the tensor-parallel partials and hands each rank its own token
    shard -- the communication that closes the MoE stage under FlashComm v1.
    """
    world_size = get_tensor_model_parallel_world_size()
    if hidden_states.size(0) % world_size != 0:
        raise ValueError(
            "MoE output token axis must be a multiple of the tensor parallel "
            f"world size, got {hidden_states.size(0)} and {world_size}."
        )
    out = torch.empty(
        (hidden_states.size(0) // world_size, *hidden_states.shape[1:]),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    chunks = list(torch.chunk(hidden_states, world_size, dim=0))
    dist.reduce_scatter(out, chunks, group=get_tp_group().device_group)
    return out


def _shard_tokens(
    hidden_states: torch.Tensor,
    pad_size: int,
    rank: int,
    world_size: int,
) -> torch.Tensor:
    """Slice the complete sequence down to ``rank``'s token shard.

    The reduce-scatter padded the token axis up to a multiple of
    ``world_size`` before splitting it, so the same padding has to be
    appended here for the slices to line up. It stays local: the complete
    sequence is identical on every rank, so this is a plain slice.
    """
    if pad_size:
        hidden_states = F.pad(hidden_states, (0, 0, 0, pad_size))
    return torch.chunk(hidden_states, world_size, dim=0)[rank]


class HunyuanSequenceRowParallelOp(SequenceRowParallelOp):
    """Sequence-parallel row projection used by FlashComm v1.

    vllm-ascend reaches :meth:`matmul_and_reduce` through
    ``torch.ops.vllm.matmul_and_reduce``, which looks the layer up in the
    forward context's ``no_compile_layers`` table. That table is only filled in
    when ``VLLM_ASCEND_ENABLE_FLASHCOMM1`` is set -- but HunyuanImage3 is
    switched on with ``HY_IMAGE_3_ENABLE_FLASHCOMM1``, so the fused
    matmul + reduce-scatter is invoked directly here instead. Everything else
    (input sharding, bias handling, padding, ``mmrs_fusion``) is inherited
    unchanged from vllm-ascend.
    """

    def apply_impl(
        self, input_: torch.Tensor
    ) -> tuple[torch.Tensor, torch.nn.Parameter | None]:
        input_parallel = self.get_input_parallel(input_)

        assert self.quant_method is not None
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        if self.tp_size == 1 or not self.reduce_results:
            output = self.quant_method.apply(self.layer, input_parallel, bias=bias_)
        else:
            output = self.matmul_and_reduce(input_parallel, bias_)

        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


class AscendHunyuanRowParallelLinear(AscendRowParallelLinear):
    """Row-parallel linear with an optional FlashComm v1 reduce-scatter.

    Deriving from :class:`AscendRowParallelLinear` is what makes the fused
    matmul + reduce-scatter available, but it also stores the weights in
    FRACTAL_NZ, which changes the numerics of the projection. The platform
    therefore only selects this class with the switch on; with the switch off
    it behaves exactly like :class:`AscendRowParallelLinear`.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # Prevent o_proj from being NZ-converted.
        #
        # AscendUnquantizedLinearMethod.process_weights_after_loading converts
        # weight to FRACTAL_NZ when VLLM_ASCEND_ENABLE_NZ=2.  However the
        # FlashComm v1 path calls npu_mm_reduce_scatter_base(x, weight.t()),
        # and .t() on a FRACTAL_NZ tensor silently drops the format tag back
        # to ND while the physical memory retains the NZ block layout — the
        # kernel then reads corrupt data producing mosaic artifacts.
        #
        # Additionally, the device's MatmulReduceScatterV2 does not support
        # x2=FRACTAL_NZ at all (only ND is listed in the OpDef SupportInfo).
        #
        # Fix: replace quant_method so process_weights_after_loading never
        # converts the weight to NZ.  The diffusion loader invokes
        # module.quant_method.process_weights_after_loading(module).
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        self.quant_method = UnquantizedLinearMethod()

        if not flash_comm_v1_requested():
            return
        if isinstance(self.custom_op, HunyuanSequenceRowParallelOp):
            return
        # ``AscendRowParallelLinear`` only installs a sequence-parallel op when
        # ``VLLM_ASCEND_ENABLE_FLASHCOMM1`` is set; FlashComm v1 driven by
        # ``HY_IMAGE_3_ENABLE_FLASHCOMM1`` installs it here. If Ascend already
        # installed one, it is replaced by the direct-dispatch variant so it
        # never goes through the ``no_compile_layers`` lookup.
        if not hasattr(self, "unique_prefix"):
            # Ascend publishes ``unique_prefix`` only when its own FlashComm
            # switch is on (see ``AscendRowParallelLinear.__init__``). The
            # direct-dispatch op below never looks the layer up through
            # ``no_compile_layers``, so the attribute only has to exist.
            self.unique_prefix = None
        self.custom_op = HunyuanSequenceRowParallelOp(self)
        self.custom_op.update_attrs()

    def forward(
        self, input_: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, ...] | torch.Tensor:
        if not flash_comm_v1_requested():
            return super().forward(input_, **kwargs)

        # Round the token axis up to a multiple of the tensor parallel world
        # size so the reduce-scatter can split it into equally sized shards.
        # The padding rows are appended here and dropped again when the block
        # output is all-gathered back.
        pad_size = fc1_pad_size(input_.shape[0], self.tp_size)

        forward_context = get_forward_context()
        forward_context.mmrs_fusion = True
        forward_context.fc1_pad_size = pad_size

        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        _EXTRA_CTX.flash_comm_v1_enabled = True
        _EXTRA_CTX.mmrs_fusion = True
        _EXTRA_CTX.pad_size = pad_size

        return super().forward(input_, **kwargs)


def prepare_hunyuan_row_parallel_linear_runtime() -> None:
    """Declare the FlashComm v1 fields the row-parallel projection publishes.

    The diffusion worker builds a partial ``ForwardContext``, so the fields the
    projection writes on every forward (and the MoE stage reads back) have to
    be declared before the first forward pass. The values themselves are
    published per forward in :meth:`AscendHunyuanRowParallelLinear.forward`.
    """
    import vllm.forward_context as vllm_fc

    for name, annotation, default in (
        ("mmrs_fusion", bool, False),
        ("fc1_pad_size", int, 0),
    ):
        if name not in vllm_fc.ForwardContext.__annotations__:
            vllm_fc.ForwardContext.__annotations__[name] = annotation
        if not hasattr(vllm_fc.ForwardContext, name):
            setattr(vllm_fc.ForwardContext, name, default)


def _flash_comm_attention_forward(
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    kv_states: tuple[torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    custom_pos_emb: tuple[torch.FloatTensor] | None = None,
    **kwargs,
):
    """Attention on the complete token axis, handing back a token shard.

    Every layer but the first is handed this rank's token shard and all-gathers
    it -- dropping the reduce-scatter padding rows -- so the QKV projection and
    the attention see all tokens. ``o_proj`` reduce-scatters the result, so the
    block continues on the flat shard.
    """
    query_lens = kwargs.get("query_lens")
    bsz = len(query_lens)
    q_len = query_lens[0]

    hidden_size = hidden_states.shape[-1]
    hidden_states = hidden_states.reshape(-1, hidden_size)
    if self.layer_id:
        world_size = get_tensor_model_parallel_world_size()
        hidden_states = _all_gather_tokens(hidden_states)
        pad_size = fc1_pad_size(bsz * q_len, world_size)
        if pad_size:
            hidden_states = hidden_states[:-pad_size]
    qkv, _ = self.qkv_proj(hidden_states)
    qkv = qkv.reshape(bsz, q_len, -1)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

    past_key_value = kwargs.get("past_key_value", None)
    if past_key_value is not None:
        key_states = k.reshape(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = v.reshape(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        cache_kwargs = {"cache_position": kwargs.get("position_ids")}
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_id, cache_kwargs
        )

    if kwargs.get("mode", "gen_text") == "gen_image":
        q, k = self.image_rope2d_emb(q, k, hidden_states, custom_pos_emb, **kwargs)
    else:
        q, k = self.rotary_emb(positions, q, k)

    if self.use_qk_norm:
        q = self.query_layernorm(q.view(-1, self.num_heads, self.head_dim).contiguous())
        k = self.key_layernorm(k.view(-1, self.num_kv_heads, self.head_dim).contiguous())

    if kwargs.get("mode", "gen_text") == "gen_image":
        self.image_attn._hy3_layer_idx = self.layer_id  # type: ignore[attr-defined]
        attn_output = self.image_attn(q, k, v, attention_mask=attention_mask, **kwargs)
    else:
        attn_output = self.attn(q, k, v)

    # image_attn may return a non-contiguous tensor; reshape is safe here.
    attn_output = attn_output.reshape(q.shape[0], -1)
    output, _ = self.o_proj(attn_output)
    return output, None, past_key_value


def _sparse_moe_block_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """MoE stage that returns this rank's token shard.

    The all-gather path runs the experts on the complete sequence with their
    closing reduction patched out, so the partials are summed and sharded here;
    the all-to-all path consumes and returns the shard natively.
    """
    # NOTE: hidden_states can have either 1D or 2D shape.
    orig_shape = hidden_states.shape
    hidden_dim = hidden_states.shape[-1]
    hidden_states = hidden_states.view(-1, hidden_dim)

    # router_logits: (num_tokens, n_experts)
    router_logits, _ = self.gate(hidden_states)
    final_hidden_states = self.experts(
        hidden_states=hidden_states, router_logits=router_logits
    )

    if self.tp_size > 1:
        moe_comm_type_name = _moe_comm_type_name()
        if moe_comm_type_name == "ALLTOALL":
            # The all-to-all MoE consumed this rank's token shard and its
            # combine already returned this rank's shard, fully reduced.
            return final_hidden_states.view(orig_shape)
        if moe_comm_type_name == "ALLGATHER":
            return _reduce_scatter_tokens(final_hidden_states)
        raise ValueError(
            "FlashComm v1 requires the Ascend all-to-all or all-gather MoE "
            f"communication path, but got {moe_comm_type_name!r}."
        )

    return final_hidden_states.view(orig_shape)


def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_value: tuple[torch.Tensor] | None = None,
    output_attentions: bool | None = False,
    use_cache: bool | None = False,
    custom_pos_emb: tuple[torch.FloatTensor] | None = None,
    precomputed_input_norm: torch.Tensor | None = None,
    next_input_layernorm=None,
    **kwargs,
):
    """Decoder layer on the tensor-parallel token shard.

    Same structure as the stock implementation, except that everything
    outside attention and the MoE works on this rank's token shard of the
    padded sequence: the residual add and the RMSNorms run on
    ``num_tokens / tp_size`` tokens, only the normalized hidden states are
    all-gathered before the MoE, and the MoE output comes back as a shard,
    so the closing residual add is shard-local. The last layer all-gathers
    the block output and slices the padding rows off.
    """
    rank = get_tensor_model_parallel_rank()
    world_size = get_tensor_model_parallel_world_size()
    query_lens = kwargs.get("query_lens")
    bs = len(query_lens)
    q_len = query_lens[0]
    origin_len = bs * q_len
    pad_size = fc1_pad_size(origin_len, world_size)
    is_first_layer = self.layer_idx == 0
    is_last_layer = self.layer_idx == self.num_hidden_layers - 1

    if is_first_layer:
        # The model hands the complete sequence as (bs, q_len, hidden); every
        # later layer receives this rank's flat token shard from the previous
        # layer and needs no reshape.
        hidden_states = hidden_states.reshape(origin_len, -1)

    residual = hidden_states
    cross_layer_norm = precomputed_input_norm is not None or next_input_layernorm is not None

    if precomputed_input_norm is None:
        hidden_states = self.input_layernorm(hidden_states)
    else:
        if precomputed_input_norm.shape != hidden_states.shape:
            raise ValueError(
                "Precomputed input norm shape must match hidden states: "
                f"{precomputed_input_norm.shape} != {hidden_states.shape}"
            )
        hidden_states = precomputed_input_norm

    hidden_states, self_attn_weights, present_key_value = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        custom_pos_emb=custom_pos_emb,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
        **kwargs,
    )
    # ``o_proj`` reduce-scattered the token axis, so this is this rank's
    # shard of the padded sequence.

    if is_first_layer:
        # Only the first layer still holds the complete residual: pad it the
        # same way the projection padded the token axis and slice this rank's
        # shard. Later layers already hold the padded shard.
        residual = _shard_tokens(residual, pad_size, rank, world_size)

    # Sequence-parallel element-wise section: add + RMSNorm on ``1 / W`` of
    # the tokens.
    hidden_states, residual = _apply_hunyuan_image3_add_rms_norm(
        self.post_attention_layernorm,
        hidden_states,
        residual,
    )

    # The all-gather MoE path runs the experts on the complete sequence:
    # all-gather the normalized hidden states (the padding rows stay -- the
    # reduce-scatter at the end of the MoE block expects the padded length).
    # The residual is *not* gathered: the MoE block reduce-scatters its
    # output back, so the closing add below is shard-local.
    if _moe_comm_type_name() == "ALLGATHER":
        hidden_states = _all_gather_tokens(hidden_states)

    hidden_states = self.mlp(hidden_states)
    if hidden_states.size(0) != residual.size(0):
        # A dense MLP (layers below ``moe_layer_num_skipped``) keeps its own
        # all-reduce and returns the complete sequence; the sparse MoE block
        # reduce-scatters instead. Either way the block continues on this
        # rank's token shard.
        hidden_states = torch.chunk(hidden_states, world_size, dim=0)[rank]

    next_input_norm = None
    if next_input_layernorm is None:
        hidden_states = residual + hidden_states
    else:
        next_input_norm, hidden_states = _apply_hunyuan_image3_add_rms_norm(
            next_input_layernorm, hidden_states, residual
        )

    if is_last_layer:
        # Close the sequence-parallel section: gather the shard back to the
        # complete sequence and drop the reduce-scatter padding rows, so the
        # model loop sees the original (bs, q_len, hidden) sequence again.
        hidden_states = _all_gather_tokens(hidden_states)[:origin_len]
        hidden_states = hidden_states.reshape(bs, q_len, -1)

    outputs = (hidden_states,)

    if output_attentions:
        outputs += (self_attn_weights,)

    if use_cache:
        outputs += (present_key_value,)
    if cross_layer_norm:
        outputs += (next_input_norm,)

    return outputs


def apply_patch() -> None:
    """Install the HunyuanImage3 NPU patches; safe to call more than once.

    * the ``NPU_FUSION_ATTN`` backend (``torch_npu.npu_fusion_attention`` with
      the attention mask inverted once per forward) unless
      ``HY_IMAGE_3_ENABLE_NPU_FUSION_ATTENTION`` is switched off;
    * with ``HY_IMAGE_3_ENABLE_FLASHCOMM1=1`` the FlashComm v1 forwards that
      keep the element-wise part of every block on this rank's token shard.

    The FlashComm switch needs the tensor parallel group, which does not exist
    while ``vllm_omni`` is imported, so the installation of the FlashComm part
    is retried on every call.
    """
    global _attention_backend_installed, _attention_forward_installed, _flash_comm_installed

    fusion_attn_enabled = _is_optimization_enabled(_NPU_FUSION_ATTN_ENV)

    if not _attention_backend_installed:
        _attention_backend_installed = True
        if fusion_attn_enabled:
            _install_npu_fusion_attention_backend()
        else:
            logger.debug(
                "HunyuanImage3: %s is disabled, keeping the MindIE-SD attention path.",
                _NPU_FUSION_ATTN_ENV,
            )

    # Needed by either switch: it resets the mask cache for the fusion backend
    # and dispatches to the FlashComm v1 attention forward.
    if not _attention_forward_installed and (fusion_attn_enabled or flash_comm_v1_requested()):
        _attention_forward_installed = True
        _install_attention_forward()

    if not _flash_comm_installed and flash_comm_v1_requested():
        _flash_comm_installed = True
        HunYuanSparseMoeBlock.forward = _sparse_moe_block_forward  # type: ignore[method-assign]
        HunyuanImage3DecoderLayer.forward = _decoder_layer_forward  # type: ignore[method-assign]


__all__ = [
    "AscendHunyuanRowParallelLinear",
    "apply_hunyuan_image3_add_rms_norm_npu",
    "apply_hunyuan_image3_fused_swiglu_patch",
    "apply_hunyuan_image3_rope_npu",
    "apply_patch",
    "can_preexpand_hunyuan_image3_rope",
    "is_hunyuan_image3_fused_add_rms_norm_available",
    "is_hunyuan_image3_fused_add_rms_norm_enabled",
    "is_hunyuan_image3_fused_rope_available",
    "is_hunyuan_image3_fused_rope_enabled",
    "is_hunyuan_image3_fused_swiglu_available",
    "is_hunyuan_image3_fused_swiglu_enabled",
    "is_hunyuan_image3_rope_preexpand_enabled",
    "prepare_hunyuan_image3_rope_frequencies_npu",
    "prepare_hunyuan_row_parallel_linear_runtime",
]
