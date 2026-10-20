/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

/* VK_EXT_shader_object. A shader object keeps its SPIR-V and interface.
 * Compute shaders build their pipeline at creation; graphics shaders build
 * one at draw time from the bound shaders, the rendering formats and the
 * state the pipeline compiler bakes in, cached on the device by a hash of
 * all three. Every other state stays dynamic.
 */

#include <string.h>

#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_macros.h"
#include "pvr_shader_object.h"

#include "util/mesa-blake3.h"
#include "util/hash_table.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "vk_util.h"

#define PVR_SO_BINARY_MAGIC 0x4f535650u /* "PVSO" */
#define PVR_SO_BINARY_VERSION 1u

struct pvr_so_binary_header {
   uint32_t magic;
   uint32_t version;
   uint32_t stage;
   uint32_t flags;
   uint32_t next_stage;
   uint32_t required_subgroup_size;
   uint32_t spirv_size;
   uint32_t name_size;
   uint32_t spec_map_count;
   uint32_t spec_data_size;
};

static uint64_t pvr_so_next_id = 1;

static void pvr_shader_object_free(struct pvr_device *device,
                                   struct pvr_shader_object *so,
                                   const VkAllocationCallbacks *allocator)
{
   VkDevice _device = pvr_device_to_handle(device);

   if (so->compute_pipeline)
      device->vk.dispatch_table.DestroyPipeline(_device, so->compute_pipeline, NULL);
   if (so->layout)
      device->vk.dispatch_table.DestroyPipelineLayout(_device, so->layout, NULL);

   vk_free2(&device->vk.alloc, allocator, so->spirv);
   vk_free2(&device->vk.alloc, allocator, so->name);
   vk_free2(&device->vk.alloc, allocator, (void *)so->spec.pMapEntries);
   vk_free2(&device->vk.alloc, allocator, (void *)so->spec.pData);
   vk_object_free(&device->vk, allocator, so);
}

static void *pvr_so_dup(struct pvr_device *device,
                        const VkAllocationCallbacks *allocator,
                        const void *src,
                        size_t size)
{
   if (!size)
      return NULL;

   void *dst = vk_alloc2(&device->vk.alloc,
                         allocator,
                         size,
                         8,
                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (dst)
      memcpy(dst, src, size);

   return dst;
}

static VkPipelineShaderStageCreateFlags
pvr_so_stage_flags(VkShaderCreateFlagsEXT flags)
{
   VkPipelineShaderStageCreateFlags out = 0;

   if (flags & VK_SHADER_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT_EXT)
      out |= VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
   if (flags & VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT)
      out |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;

   return out;
}

/* A pipeline stage for one shader object; the module and subgroup size go
 * through the caller's storage.
 */
static void
pvr_so_fill_stage(const struct pvr_shader_object *so,
                  VkPipelineShaderStageCreateInfo *stage,
                  VkShaderModuleCreateInfo *module,
                  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup)
{
   *module = (VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = so->spirv_size,
      .pCode = so->spirv,
   };

   if (so->required_subgroup_size) {
      *subgroup = (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo){
         .sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
         .requiredSubgroupSize = so->required_subgroup_size,
      };
      module->pNext = subgroup;
   }

   *stage = (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = module,
      .flags = pvr_so_stage_flags(so->flags),
      .stage = so->stage,
      .pName = so->name,
      .pSpecializationInfo = so->spec.mapEntryCount || so->spec.dataSize
                                ? &so->spec
                                : NULL,
   };
}

static VkResult pvr_so_parse_binary(struct pvr_device *device,
                                    const VkAllocationCallbacks *allocator,
                                    const VkShaderCreateInfoEXT *info,
                                    struct pvr_shader_object *so)
{
   const struct pvr_physical_device *pdevice = device->pdevice;
   struct pvr_so_binary_header hdr;

   if (info->codeSize < sizeof(hdr) + VK_UUID_SIZE)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   const uint8_t *p = info->pCode;
   if (memcmp(p, pdevice->vk.properties.shaderBinaryUUID, VK_UUID_SIZE))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   p += VK_UUID_SIZE;

   memcpy(&hdr, p, sizeof(hdr));
   p += sizeof(hdr);

   const size_t spec_map_size = hdr.spec_map_count * sizeof(VkSpecializationMapEntry);
   if (hdr.magic != PVR_SO_BINARY_MAGIC || hdr.version != PVR_SO_BINARY_VERSION ||
       hdr.stage != info->stage ||
       info->codeSize != VK_UUID_SIZE + sizeof(hdr) + hdr.spirv_size +
                            hdr.name_size + spec_map_size + hdr.spec_data_size) {
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }

   /* A binary queried back must match the one it was created from. */
   so->flags = hdr.flags;
   so->next_stage = hdr.next_stage;
   so->required_subgroup_size = hdr.required_subgroup_size;
   so->spirv_size = hdr.spirv_size;
   so->spirv = pvr_so_dup(device, allocator, p, hdr.spirv_size);
   p += hdr.spirv_size;
   so->name = pvr_so_dup(device, allocator, p, hdr.name_size);
   p += hdr.name_size;
   so->spec.mapEntryCount = hdr.spec_map_count;
   so->spec.pMapEntries = pvr_so_dup(device, allocator, p, spec_map_size);
   p += spec_map_size;
   so->spec.dataSize = hdr.spec_data_size;
   so->spec.pData = pvr_so_dup(device, allocator, p, hdr.spec_data_size);

   if (!so->spirv || !so->name || (spec_map_size && !so->spec.pMapEntries) ||
       (hdr.spec_data_size && !so->spec.pData)) {
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   return VK_SUCCESS;
}

static VkResult pvr_shader_object_create(struct pvr_device *device,
                                         const VkShaderCreateInfoEXT *info,
                                         const VkAllocationCallbacks *allocator,
                                         VkShaderEXT *out)
{
   VkDevice _device = pvr_device_to_handle(device);
   struct pvr_shader_object *so;
   VkResult result;

   so = vk_object_zalloc(&device->vk,
                         allocator,
                         sizeof(*so),
                         VK_OBJECT_TYPE_SHADER_EXT);
   if (!so)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   so->id = p_atomic_inc_return(&pvr_so_next_id);
   so->stage = info->stage;
   so->flags = info->flags;
   so->next_stage = info->nextStage;

   if (info->codeType == VK_SHADER_CODE_TYPE_BINARY_EXT) {
      result = pvr_so_parse_binary(device, allocator, info, so);
      if (result != VK_SUCCESS)
         goto err_free;
   } else {
      const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup =
         vk_find_struct_const(
            info->pNext,
            PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
      if (subgroup)
         so->required_subgroup_size = subgroup->requiredSubgroupSize;

      so->spirv_size = info->codeSize;
      so->spirv = pvr_so_dup(device, allocator, info->pCode, info->codeSize);
      so->name = pvr_so_dup(device, allocator, info->pName, strlen(info->pName) + 1);

      if (info->pSpecializationInfo) {
         const VkSpecializationInfo *spec = info->pSpecializationInfo;
         so->spec.mapEntryCount = spec->mapEntryCount;
         so->spec.pMapEntries =
            pvr_so_dup(device,
                       allocator,
                       spec->pMapEntries,
                       spec->mapEntryCount * sizeof(*spec->pMapEntries));
         so->spec.dataSize = spec->dataSize;
         so->spec.pData = pvr_so_dup(device, allocator, spec->pData, spec->dataSize);
      }

      if (!so->spirv || !so->name) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free;
      }
   }

   so->set_layout_count = MIN2(info->setLayoutCount, ARRAY_SIZE(so->set_layouts));
   for (uint32_t i = 0; i < so->set_layout_count; i++)
      so->set_layouts[i] = info->pSetLayouts[i];

   so->push_range_count =
      MIN2(info->pushConstantRangeCount, ARRAY_SIZE(so->push_ranges));
   for (uint32_t i = 0; i < so->push_range_count; i++)
      so->push_ranges[i] = info->pPushConstantRanges[i];

   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = so->set_layout_count,
      .pSetLayouts = so->set_layouts,
      .pushConstantRangeCount = so->push_range_count,
      .pPushConstantRanges = so->push_ranges,
   };
   result = device->vk.dispatch_table.CreatePipelineLayout(_device,
                                                           &layout_info,
                                                           NULL,
                                                           &so->layout);
   if (result != VK_SUCCESS)
      goto err_free;

   if (so->stage == VK_SHADER_STAGE_COMPUTE_BIT) {
      VkShaderModuleCreateInfo module;
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup;
      VkComputePipelineCreateInfo cs_info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .flags = (so->flags & VK_SHADER_CREATE_DISPATCH_BASE_BIT_EXT)
                     ? VK_PIPELINE_CREATE_DISPATCH_BASE_BIT
                     : 0,
         .layout = so->layout,
      };

      pvr_so_fill_stage(so, &cs_info.stage, &module, &subgroup);
      result = device->vk.dispatch_table.CreateComputePipelines(_device,
                                                                VK_NULL_HANDLE,
                                                                1,
                                                                &cs_info,
                                                                NULL,
                                                                &so->compute_pipeline);
      if (result != VK_SUCCESS)
         goto err_free;
   }

   *out = pvr_shader_object_to_handle(so);
   return VK_SUCCESS;

err_free:
   pvr_shader_object_free(device, so, allocator);
   return result;
}

VkResult PVR_PER_ARCH(CreateShadersEXT)(VkDevice _device,
                                        uint32_t createInfoCount,
                                        const VkShaderCreateInfoEXT *pCreateInfos,
                                        const VkAllocationCallbacks *pAllocator,
                                        VkShaderEXT *pShaders)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult first_error = VK_SUCCESS;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      pShaders[i] = VK_NULL_HANDLE;

      VkResult result = pvr_shader_object_create(device,
                                                 &pCreateInfos[i],
                                                 pAllocator,
                                                 &pShaders[i]);
      if (result != VK_SUCCESS && first_error == VK_SUCCESS)
         first_error = result;
   }

   return first_error;
}

void PVR_PER_ARCH(DestroyShaderEXT)(VkDevice _device,
                                    VkShaderEXT shader,
                                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_shader_object, so, shader);

   if (!so)
      return;

   pvr_shader_object_free(device, so, pAllocator);
}

VkResult PVR_PER_ARCH(GetShaderBinaryDataEXT)(VkDevice _device,
                                              VkShaderEXT shader,
                                              size_t *pDataSize,
                                              void *pData)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_shader_object, so, shader);

   const size_t name_size = strlen(so->name) + 1;
   const size_t spec_map_size =
      so->spec.mapEntryCount * sizeof(VkSpecializationMapEntry);
   const size_t size = VK_UUID_SIZE + sizeof(struct pvr_so_binary_header) +
                       so->spirv_size + name_size + spec_map_size +
                       so->spec.dataSize;

   if (!pData) {
      *pDataSize = size;
      return VK_SUCCESS;
   }

   if (*pDataSize < size) {
      *pDataSize = 0;
      return VK_INCOMPLETE;
   }

   const struct pvr_so_binary_header hdr = {
      .magic = PVR_SO_BINARY_MAGIC,
      .version = PVR_SO_BINARY_VERSION,
      .stage = so->stage,
      .flags = so->flags,
      .next_stage = so->next_stage,
      .required_subgroup_size = so->required_subgroup_size,
      .spirv_size = so->spirv_size,
      .name_size = name_size,
      .spec_map_count = so->spec.mapEntryCount,
      .spec_data_size = so->spec.dataSize,
   };

   uint8_t *p = pData;
   memcpy(p, device->pdevice->vk.properties.shaderBinaryUUID, VK_UUID_SIZE);
   p += VK_UUID_SIZE;
   memcpy(p, &hdr, sizeof(hdr));
   p += sizeof(hdr);
   memcpy(p, so->spirv, so->spirv_size);
   p += so->spirv_size;
   memcpy(p, so->name, name_size);
   p += name_size;
   if (spec_map_size)
      memcpy(p, so->spec.pMapEntries, spec_map_size);
   p += spec_map_size;
   if (so->spec.dataSize)
      memcpy(p, so->spec.pData, so->spec.dataSize);

   *pDataSize = size;
   return VK_SUCCESS;
}

/* Graphics pipelines per shader set and baked state. */

struct pvr_so_pipeline {
   VkPipeline pipeline;
   VkPipelineLayout layout;
};

struct pvr_so_key {
   uint64_t ids[MESA_SHADER_FRAGMENT + 1];

   /* Rendering: a render pass and subpass, or the dynamic formats. */
   uint64_t render_pass;
   uint32_t subpass;
   uint32_t color_count;
   VkFormat color_formats[PVR_MAX_COLOR_ATTACHMENTS];
   VkFormat depth_format;
   VkFormat stencil_format;
   uint32_t view_mask;
   uint8_t cal[MESA_VK_MAX_COLOR_ATTACHMENTS];
   uint8_t ial[MESA_VK_MAX_COLOR_ATTACHMENTS];
   uint8_t ial_depth, ial_stencil;

   /* State the compiler bakes in. */
   uint32_t topology_class;
   struct vk_vertex_input_state vi;
   uint8_t patch_control_points;
   uint8_t domain_origin;
   uint32_t provoking_vertex;
   uint32_t rasterization_stream;
   bool depth_clip_negative_one_to_one;
   bool alpha_to_coverage;
   bool logic_op_enable;
   uint8_t logic_op;
   uint8_t color_write_enables;
   struct vk_color_blend_attachment_state attachments[PVR_MAX_COLOR_ATTACHMENTS];
};

static uint32_t pvr_so_hash(const void *key)
{
   uint32_t h;
   memcpy(&h, key, sizeof(h));
   return h;
}

static bool pvr_so_equal(const void *a, const void *b)
{
   return !memcmp(a, b, BLAKE3_OUT_LEN);
}

void PVR_PER_ARCH(shader_object_cache_init)(struct pvr_device *device)
{
   simple_mtx_init(&device->so_cache_mtx, mtx_plain);
   device->so_cache = _mesa_hash_table_create(NULL, pvr_so_hash, pvr_so_equal);
}

void PVR_PER_ARCH(shader_object_cache_finish)(struct pvr_device *device)
{
   VkDevice _device = pvr_device_to_handle(device);

   if (device->so_cache) {
      hash_table_foreach (device->so_cache, entry) {
         struct pvr_so_pipeline *p = entry->data;
         device->vk.dispatch_table.DestroyPipeline(_device, p->pipeline, NULL);
         device->vk.dispatch_table.DestroyPipelineLayout(_device, p->layout, NULL);
         free(p);
         free((void *)entry->key);
      }
      _mesa_hash_table_destroy(device->so_cache, NULL);
   }

   simple_mtx_destroy(&device->so_cache_mtx);
}

static uint32_t pvr_so_topology_class(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return 0;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return 1;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
      return 3;
   default:
      return 2;
   }
}

static void pvr_so_build_key(const struct pvr_cmd_buffer *cmd_buffer,
                             struct pvr_so_key *key)
{
   const struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd_buffer->vk.dynamic_graphics_state;

   memset(key, 0, sizeof(*key));

   for (unsigned s = 0; s <= MESA_SHADER_FRAGMENT; s++)
      key->ids[s] = state->so.gfx[s] ? state->so.gfx[s]->id : 0;

   if (state->render_pass_info.pass && !state->render_pass_info.dynamic_render) {
      key->render_pass = (uintptr_t)state->render_pass_info.pass;
      key->subpass = state->render_pass_info.subpass_idx;
   } else {
      key->color_count = state->so_rp.color_count;
      memcpy(key->color_formats,
             state->so_rp.color_formats,
             sizeof(key->color_formats));
      key->depth_format = state->so_rp.depth_format;
      key->stencil_format = state->so_rp.stencil_format;
      key->view_mask = state->so_rp.view_mask;
   }

   memcpy(key->cal, dyn->cal.color_map, sizeof(key->cal));
   memcpy(key->ial, dyn->ial.color_map, sizeof(key->ial));
   key->ial_depth = dyn->ial.depth_att;
   key->ial_stencil = dyn->ial.stencil_att;

   key->topology_class = pvr_so_topology_class(dyn->ia.primitive_topology);
   if (dyn->vi) {
      key->vi.bindings_valid = dyn->vi->bindings_valid;
      key->vi.attributes_valid = dyn->vi->attributes_valid;
      u_foreach_bit (b, dyn->vi->bindings_valid) {
         key->vi.bindings[b].input_rate = dyn->vi->bindings[b].input_rate;
         key->vi.bindings[b].divisor = dyn->vi->bindings[b].divisor;
      }
      u_foreach_bit (a, dyn->vi->attributes_valid)
         key->vi.attributes[a] = dyn->vi->attributes[a];
   }

   if (key->ids[MESA_SHADER_TESS_CTRL] || key->ids[MESA_SHADER_TESS_EVAL]) {
      key->patch_control_points = dyn->ts.patch_control_points;
      key->domain_origin = dyn->ts.domain_origin;
   }

   key->provoking_vertex = dyn->rs.provoking_vertex;
   key->rasterization_stream = dyn->rs.rasterization_stream;
   key->depth_clip_negative_one_to_one = dyn->vp.depth_clip_negative_one_to_one;
   key->alpha_to_coverage = dyn->ms.alpha_to_coverage_enable;
   key->logic_op_enable = dyn->cb.logic_op_enable;
   key->logic_op = dyn->cb.logic_op_enable ? dyn->cb.logic_op : 0;
   key->color_write_enables = dyn->cb.color_write_enables;

   const uint32_t color_count = key->render_pass ? PVR_MAX_COLOR_ATTACHMENTS
                                                 : key->color_count;
   for (uint32_t i = 0; i < MIN2(color_count, PVR_MAX_COLOR_ATTACHMENTS); i++)
      key->attachments[i] = dyn->cb.attachments[i];
}

static VkResult pvr_so_create_pipeline(struct pvr_cmd_buffer *cmd_buffer,
                                       const struct pvr_so_key *key,
                                       struct pvr_so_pipeline *out)
{
   struct pvr_device *device = cmd_buffer->device;
   VkDevice _device = pvr_device_to_handle(device);
   const struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd_buffer->vk.dynamic_graphics_state;
   VkResult result;

   /* Stages, and a layout with every bound stage's push constants. */
   VkPipelineShaderStageCreateInfo stages[MESA_SHADER_FRAGMENT + 1];
   VkShaderModuleCreateInfo modules[MESA_SHADER_FRAGMENT + 1];
   VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroups[MESA_SHADER_FRAGMENT + 1];
   VkPushConstantRange push_ranges[8 * (MESA_SHADER_FRAGMENT + 1)];
   const struct pvr_shader_object *layout_src = NULL;
   uint32_t stage_count = 0, push_range_count = 0;
   bool tess = false;

   for (unsigned s = 0; s <= MESA_SHADER_FRAGMENT; s++) {
      const struct pvr_shader_object *so = state->so.gfx[s];
      if (!so)
         continue;

      pvr_so_fill_stage(so, &stages[stage_count], &modules[stage_count],
                        &subgroups[stage_count]);
      stage_count++;

      if (s == MESA_SHADER_TESS_CTRL || s == MESA_SHADER_TESS_EVAL)
         tess = true;

      if (!layout_src || so->set_layout_count > layout_src->set_layout_count)
         layout_src = so;

      for (uint32_t r = 0; r < so->push_range_count; r++)
         push_ranges[push_range_count++] = so->push_ranges[r];
   }

   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = layout_src ? layout_src->set_layout_count : 0,
      .pSetLayouts = layout_src ? layout_src->set_layouts : NULL,
      .pushConstantRangeCount = push_range_count,
      .pPushConstantRanges = push_ranges,
   };
   result = device->vk.dispatch_table.CreatePipelineLayout(_device,
                                                           &layout_info,
                                                           NULL,
                                                           &out->layout);
   if (result != VK_SUCCESS)
      return result;

   /* Vertex input, the one fully static state. */
   VkVertexInputBindingDescription bindings[MESA_VK_MAX_VERTEX_BINDINGS];
   VkVertexInputBindingDivisorDescriptionKHR divisors[MESA_VK_MAX_VERTEX_BINDINGS];
   VkVertexInputAttributeDescription attribs[MESA_VK_MAX_VERTEX_ATTRIBUTES];
   uint32_t binding_count = 0, divisor_count = 0, attrib_count = 0;

   u_foreach_bit (b, key->vi.bindings_valid) {
      bindings[binding_count++] = (VkVertexInputBindingDescription){
         .binding = b,
         .stride = dyn->vi_binding_strides[b],
         .inputRate = key->vi.bindings[b].input_rate,
      };
      if (key->vi.bindings[b].input_rate == VK_VERTEX_INPUT_RATE_INSTANCE &&
          key->vi.bindings[b].divisor != 1) {
         divisors[divisor_count++] = (VkVertexInputBindingDivisorDescriptionKHR){
            .binding = b,
            .divisor = key->vi.bindings[b].divisor,
         };
      }
   }

   u_foreach_bit (a, key->vi.attributes_valid) {
      attribs[attrib_count++] = (VkVertexInputAttributeDescription){
         .location = a,
         .binding = key->vi.attributes[a].binding,
         .format = key->vi.attributes[a].format,
         .offset = key->vi.attributes[a].offset,
      };
   }

   const VkPipelineVertexInputDivisorStateCreateInfoKHR divisor_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_KHR,
      .vertexBindingDivisorCount = divisor_count,
      .pVertexBindingDivisors = divisors,
   };
   const VkPipelineVertexInputStateCreateInfo vi_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .pNext = divisor_count ? &divisor_info : NULL,
      .vertexBindingDescriptionCount = binding_count,
      .pVertexBindingDescriptions = bindings,
      .vertexAttributeDescriptionCount = attrib_count,
      .pVertexAttributeDescriptions = attribs,
   };

   const VkPipelineInputAssemblyStateCreateInfo ia_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = dyn->ia.primitive_topology,
   };

   const VkPipelineTessellationDomainOriginStateCreateInfo domain_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO,
      .domainOrigin = key->domain_origin,
   };
   const VkPipelineTessellationStateCreateInfo ts_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
      .pNext = &domain_info,
      .patchControlPoints = MAX2(key->patch_control_points, 1),
   };

   const VkPipelineViewportDepthClipControlCreateInfoEXT clip_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
      .negativeOneToOne = key->depth_clip_negative_one_to_one,
   };
   const VkPipelineViewportStateCreateInfo vp_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .pNext = key->depth_clip_negative_one_to_one ? &clip_info : NULL,
   };

   const VkPipelineRasterizationStateStreamCreateInfoEXT stream_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT,
      .rasterizationStream = key->rasterization_stream,
   };
   const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pv_info = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
      .pNext = key->rasterization_stream ? &stream_info : NULL,
      .provokingVertexMode = key->provoking_vertex,
   };
   const VkPipelineRasterizationStateCreateInfo rs_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = &pv_info,
      .lineWidth = 1.0f,
   };

   const VkPipelineMultisampleStateCreateInfo ms_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      .alphaToCoverageEnable = key->alpha_to_coverage,
   };

   const VkPipelineDepthStencilStateCreateInfo ds_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
   };

   VkPipelineColorBlendAttachmentState cb_atts[PVR_MAX_COLOR_ATTACHMENTS];
   uint32_t cb_count = key->render_pass ? 0 : key->color_count;
   if (key->render_pass) {
      const struct pvr_render_pass *pass = state->render_pass_info.pass;
      cb_count = pass->subpasses[key->subpass].color_count;
   }

   for (uint32_t i = 0; i < cb_count; i++) {
      const struct vk_color_blend_attachment_state *att = &key->attachments[i];
      cb_atts[i] = (VkPipelineColorBlendAttachmentState){
         .blendEnable = att->blend_enable,
         .srcColorBlendFactor = att->src_color_blend_factor,
         .dstColorBlendFactor = att->dst_color_blend_factor,
         .colorBlendOp = att->color_blend_op,
         .srcAlphaBlendFactor = att->src_alpha_blend_factor,
         .dstAlphaBlendFactor = att->dst_alpha_blend_factor,
         .alphaBlendOp = att->alpha_blend_op,
         /* Baked into the mask: a dynamic enable makes objects translucent. */
         .colorWriteMask = (key->color_write_enables & BITFIELD_BIT(i))
                              ? att->write_mask
                              : 0,
      };
   }

   /* Pipelines carry one advanced-blend state; attachment 0's stands for all. */
   const VkPipelineColorBlendAdvancedStateCreateInfoEXT cb_adv_info = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_ADVANCED_STATE_CREATE_INFO_EXT,
      .srcPremultiplied = key->attachments[0].src_premultiplied,
      .dstPremultiplied = key->attachments[0].dst_premultiplied,
      .blendOverlap = key->attachments[0].blend_overlap,
   };

   const VkPipelineColorBlendStateCreateInfo cb_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .pNext = &cb_adv_info,
      .logicOpEnable = key->logic_op_enable,
      .logicOp = key->logic_op,
      .attachmentCount = cb_count,
      .pAttachments = cb_atts,
   };

   static const VkDynamicState dynamic_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
      VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
      VK_DYNAMIC_STATE_LINE_WIDTH,
      VK_DYNAMIC_STATE_DEPTH_BIAS,
      VK_DYNAMIC_STATE_BLEND_CONSTANTS,
      VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
      VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
      VK_DYNAMIC_STATE_STENCIL_REFERENCE,
      VK_DYNAMIC_STATE_CULL_MODE,
      VK_DYNAMIC_STATE_FRONT_FACE,
      VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
      VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE,
      VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
      VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
      VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
      VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
      VK_DYNAMIC_STATE_STENCIL_OP,
      VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
      VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
      VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
      VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT,
      VK_DYNAMIC_STATE_POLYGON_MODE_EXT,
      VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT,
      VK_DYNAMIC_STATE_SAMPLE_MASK_EXT,
      VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT,
      VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT,
      VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT,
   };
   const VkPipelineDynamicStateCreateInfo dyn_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(dynamic_states),
      .pDynamicStates = dynamic_states,
   };

   /* Dynamic rendering formats and local-read maps. */
   uint32_t locations[MESA_VK_MAX_COLOR_ATTACHMENTS];
   uint32_t input_indices[MESA_VK_MAX_COLOR_ATTACHMENTS];
   uint32_t depth_index, stencil_index;
   for (uint32_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++) {
      locations[i] = key->cal[i] == MESA_VK_ATTACHMENT_UNUSED ? VK_ATTACHMENT_UNUSED
                                                              : key->cal[i];
      input_indices[i] = key->ial[i] == MESA_VK_ATTACHMENT_UNUSED
                            ? VK_ATTACHMENT_UNUSED
                            : key->ial[i];
   }
   depth_index = key->ial_depth;
   stencil_index = key->ial_stencil;

   const uint32_t color_count = MIN2(key->color_count, MESA_VK_MAX_COLOR_ATTACHMENTS);
   const VkRenderingInputAttachmentIndexInfoKHR ial_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR,
      .colorAttachmentCount = color_count,
      .pColorAttachmentInputIndices = input_indices,
      .pDepthInputAttachmentIndex =
         key->ial_depth == MESA_VK_ATTACHMENT_NO_INDEX ? NULL : &depth_index,
      .pStencilInputAttachmentIndex =
         key->ial_stencil == MESA_VK_ATTACHMENT_NO_INDEX ? NULL : &stencil_index,
   };
   const VkRenderingAttachmentLocationInfoKHR cal_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .pNext = &ial_info,
      .colorAttachmentCount = color_count,
      .pColorAttachmentLocations = locations,
   };
   const VkPipelineRenderingCreateInfo rendering_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .pNext = &cal_info,
      .viewMask = key->view_mask,
      .colorAttachmentCount = color_count,
      .pColorAttachmentFormats = key->color_formats,
      .depthAttachmentFormat = key->depth_format,
      .stencilAttachmentFormat = key->stencil_format,
   };

   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = key->render_pass ? NULL : &rendering_info,
      .stageCount = stage_count,
      .pStages = stages,
      .pVertexInputState = &vi_info,
      .pInputAssemblyState = &ia_info,
      .pTessellationState = tess ? &ts_info : NULL,
      .pViewportState = &vp_info,
      .pRasterizationState = &rs_info,
      .pMultisampleState = &ms_info,
      .pDepthStencilState = &ds_info,
      .pColorBlendState = &cb_info,
      .pDynamicState = &dyn_info,
      .layout = out->layout,
      .renderPass = key->render_pass
                       ? pvr_render_pass_to_handle(
                            (struct pvr_render_pass *)state->render_pass_info.pass)
                       : VK_NULL_HANDLE,
      .subpass = key->subpass,
   };

   result = device->vk.dispatch_table.CreateGraphicsPipelines(_device,
                                                              VK_NULL_HANDLE,
                                                              1,
                                                              &info,
                                                              NULL,
                                                              &out->pipeline);
   if (result != VK_SUCCESS) {
      device->vk.dispatch_table.DestroyPipelineLayout(_device, out->layout, NULL);
      out->layout = VK_NULL_HANDLE;
   }

   return result;
}

VkResult PVR_PER_ARCH(cmd_shader_object_pipeline)(struct pvr_cmd_buffer *cmd_buffer,
                                                  VkPipeline *pipeline_out)
{
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_so_key key;
   uint8_t hash[BLAKE3_OUT_LEN];

   pvr_so_build_key(cmd_buffer, &key);
   _mesa_blake3_compute(&key, sizeof(key), hash);

   simple_mtx_lock(&device->so_cache_mtx);
   struct hash_entry *entry = _mesa_hash_table_search(device->so_cache, hash);
   simple_mtx_unlock(&device->so_cache_mtx);

   if (entry) {
      *pipeline_out = ((struct pvr_so_pipeline *)entry->data)->pipeline;
      return VK_SUCCESS;
   }

   struct pvr_so_pipeline *p = calloc(1, sizeof(*p));
   uint8_t *stored_key = malloc(BLAKE3_OUT_LEN);
   if (!p || !stored_key) {
      free(p);
      free(stored_key);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   VkResult result = pvr_so_create_pipeline(cmd_buffer, &key, p);
   if (result != VK_SUCCESS) {
      free(p);
      free(stored_key);
      return result;
   }

   memcpy(stored_key, hash, BLAKE3_OUT_LEN);

   simple_mtx_lock(&device->so_cache_mtx);
   entry = _mesa_hash_table_search(device->so_cache, hash);
   if (entry) {
      /* Another recording thread built the same pipeline first. */
      VkDevice _device = pvr_device_to_handle(device);
      device->vk.dispatch_table.DestroyPipeline(_device, p->pipeline, NULL);
      device->vk.dispatch_table.DestroyPipelineLayout(_device, p->layout, NULL);
      free(p);
      free(stored_key);
      p = entry->data;
   } else {
      _mesa_hash_table_insert(device->so_cache, stored_key, p);
   }
   simple_mtx_unlock(&device->so_cache_mtx);

   *pipeline_out = p->pipeline;
   return VK_SUCCESS;
}
