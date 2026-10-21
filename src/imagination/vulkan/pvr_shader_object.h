/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_SHADER_OBJECT_H
#define PVR_SHADER_OBJECT_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "pvr_limits.h"
#include "vk_object.h"

struct pvr_cmd_buffer;
struct pvr_device;

/* VK_EXT_shader_object over the pipeline compiler: a shader keeps its
 * SPIR-V and interface; graphics pipelines are built per draw state and
 * cached on the device, compute ones at creation.
 */
struct pvr_shader_object {
   struct vk_object_base base;

   uint64_t id;
   VkShaderStageFlagBits stage;
   VkShaderCreateFlagsEXT flags;
   VkShaderStageFlags next_stage;

   uint32_t *spirv;
   size_t spirv_size;
   char *name;

   VkSpecializationInfo spec;
   uint32_t required_subgroup_size;

   uint32_t set_layout_count;
   VkDescriptorSetLayout set_layouts[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t push_range_count;
   VkPushConstantRange push_ranges[8];

   VkPipelineLayout layout;
   VkPipeline compute_pipeline;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_shader_object,
                               base,
                               VkShaderEXT,
                               VK_OBJECT_TYPE_SHADER_EXT)

#ifdef PVR_PER_ARCH
void PVR_PER_ARCH(shader_object_cache_init)(struct pvr_device *device);
void PVR_PER_ARCH(shader_object_cache_finish)(struct pvr_device *device);
VkResult PVR_PER_ARCH(cmd_shader_object_pipeline)(struct pvr_cmd_buffer *cmd_buffer,
                                                  VkPipeline *pipeline_out);
#endif

#endif /* PVR_SHADER_OBJECT_H */
