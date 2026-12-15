# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_omni.platforms.npu.platform import NPUOmniPlatform

__all__ = ["NPUOmniPlatform"]

# FlashComm v1 patches are installed eagerly but only when
# ``HY_IMAGE_3_ENABLE_FLASHCOMM1=1``; with the switch off nothing is replaced.
from vllm_omni.platforms.npu.models.hunyuan_image3 import apply_patch

apply_patch()
