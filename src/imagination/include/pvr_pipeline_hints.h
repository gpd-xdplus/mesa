/*
 * Copyright © 2026 Imagination Technologies Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_PIPELINE_HINTS_H
#define PVR_PIPELINE_HINTS_H

#include <vulkan/vulkan_core.h>

/* Private to Mesa: chained to VkGraphicsPipelineCreateInfo by Zink. */
#define VK_STRUCTURE_TYPE_PIPELINE_HINTS_PVR ((VkStructureType)1000999001)

typedef struct VkPipelineHintsPVR {
   VkStructureType sType;
   const void *pNext;
   /* No sampler bound to this pipeline blends a custom border colour of a
    * compressed format.
    */
   VkBool32 noCompressedCustomBorder;
} VkPipelineHintsPVR;

#endif /* PVR_PIPELINE_HINTS_H */
