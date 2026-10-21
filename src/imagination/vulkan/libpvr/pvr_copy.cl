/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"

#include "pvr_copy.h"

/* One VkCopyMemoryIndirectCommandKHR per row of workgroups, whose invocations
 * stride its dwords. Records are only 4-byte aligned.
 */
KERNEL(PVR_COPY_WG_SIZE)
cs_copy_memory_indirect(uint64_t records, uint32_t stride_B, uint32_t first)
{
   constant uint32_t *rec =
      (constant uint32_t *)(records +
                            (uint64_t)(first + cl_global_id.y) * stride_B);
   global uint32_t *src =
      (global uint32_t *)(uintptr_t)(rec[0] | ((uint64_t)rec[1] << 32));
   global uint32_t *dst =
      (global uint32_t *)(uintptr_t)(rec[2] | ((uint64_t)rec[3] << 32));
   const uint32_t dwords =
      (uint32_t)((rec[4] | ((uint64_t)rec[5] << 32)) >> 2);

   for (uint32_t i = cl_global_id.x; i < dwords;
        i += PVR_COPY_WG_SIZE * PVR_COPY_GROUPS)
      dst[i] = src[i];
}
