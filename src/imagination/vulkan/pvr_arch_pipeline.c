/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on v3dv driver which is:
 * Copyright © 2019 Raspberry Pi
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "pvr_iface.h"
#include "pvr_cmd_buffer.h"
#include "util/u_atomic.h"
#include "pvr_pipeline.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "compiler/shader_enums.h"
#include "hwdef/rogue_hw_utils.h"
#include "nir/nir.h"
#include "nir/nir_deref.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_serialize.h"
#include "pco/pco.h"
#include "pco/pco_data.h"

#include "pvr_bo.h"
#include "pvr_debug.h"
#include "pvr_csb.h"
#include "pvr_csb_enum_helpers.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_hw_pass.h"
#include "pvr_macros.h"
#include "pvr_nir_lower_bary.h"
#include "pvr_nir_lower_tess.h"
#include "pvr_nir_lower_ycbcr.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline_hints.h"
#include "pvr_precomp.h"
#include "pvr_robustness.h"
#include "pvr_sampler.h"
#include "pvr_types.h"
#include "pvr_usc.h"

#include "util/blob.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/shader_stats.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_blend.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_log.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_object.h"
#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"
#include "vk_shader_module.h"
#include "vk_render_pass.h"
#include "vk_util.h"
#include "vulkan/runtime/vk_pipeline.h"
#include "poly/nir/poly_nir.h"
#include "pvr_tess.h"
#include "vulkan/vulkan_core.h"

#include "pdsc/programs/pdsc_coeff.h"

/*****************************************************************************
   PDS functions
*****************************************************************************/

static inline size_t pvr_pds_get_max_vertex_program_const_map_size_in_bytes(
   const struct pvr_device_info *dev_info,
   bool robust_buffer_access)
{
   /* FIXME: Use more local variable to improve formatting. */

   /* Maximum memory allocation needed for const map entries in
    * pvr_pds_generate_vertex_primary_program().
    * When robustBufferAccess is disabled, it must be >= 410.
    * When robustBufferAccess is enabled, it must be >= 570.
    *
    * 1. Size of entry for base instance
    *        (pvr_const_map_entry_base_instance)
    *
    * 2. Max. number of vertex inputs (PVR_MAX_VERTEX_INPUT_BINDINGS) * (
    *     if (!robustBufferAccess)
    *         size of vertex attribute entry
    *             (pvr_const_map_entry_vertex_attribute_address) +
    *     else
    *         size of robust vertex attribute entry
    *             (pvr_const_map_entry_robust_vertex_attribute_address) +
    *         size of entry for max attribute index
    *             (pvr_const_map_entry_vertex_attribute_max_index) +
    *     fi
    *     size of Unified Store burst entry
    *         (pvr_const_map_entry_literal32) +
    *     size of entry for vertex stride
    *         (pvr_const_map_entry_literal32) +
    *     size of entries for DDMAD control word
    *         (num_ddmad_literals * pvr_const_map_entry_literal32))
    *
    * 3. Size of entry for DOUTW vertex/instance control word
    *     (pvr_const_map_entry_literal32)
    *
    * 4. Size of DOUTU entry (pvr_const_map_entry_doutu_address)
    */

   const size_t attribute_size =
      (!robust_buffer_access)
         ? sizeof(struct pvr_const_map_entry_vertex_attribute_address)
         : sizeof(struct pvr_const_map_entry_robust_vertex_attribute_address) +
              sizeof(struct pvr_const_map_entry_vertex_attribute_max_index);

   /* If has_pds_ddmadt the DDMAD control word is now a DDMADT control word
    * and is increased by one DWORD to contain the data for the DDMADT's
    * out-of-bounds check.
    */
   const size_t pvr_pds_const_map_vertex_entry_num_ddmad_literals =
      1U + (size_t)PVR_HAS_FEATURE(dev_info, pds_ddmadt);

   return (sizeof(struct pvr_const_map_entry_base_instance) +
           PVR_MAX_VERTEX_INPUT_BINDINGS *
              (attribute_size +
               (2 + pvr_pds_const_map_vertex_entry_num_ddmad_literals) *
                  sizeof(struct pvr_const_map_entry_literal32)) +
           sizeof(struct pvr_const_map_entry_literal32) +
           sizeof(struct pvr_const_map_entry_doutu_address));
}

static inline void
pvr_pds_free_pds_info_map_entries(struct pvr_device *const device,
                                  const VkAllocationCallbacks *const allocator,
                                  struct pvr_const_map_entry **const entries)
{
   if (entries && *entries) {
      vk_free2(&device->vk.alloc, allocator, *entries);
      *entries = NULL;
   }
}

static VkResult pvr_pds_vertex_attrib_program_create_and_upload(
   struct pvr_device *const device,
   const VkAllocationCallbacks *const allocator,
   struct pvr_pds_vertex_primary_program_input *const input,
   bool robust,
   struct pvr_pds_attrib_program *const program_out)
{
   const size_t const_entries_size_in_bytes =
      pvr_pds_get_max_vertex_program_const_map_size_in_bytes(
         &device->pdevice->dev_info,
         robust);
   struct pvr_pds_upload *const program = &program_out->program;
   struct pvr_pds_info *const info = &program_out->info;
   struct pvr_const_map_entry *new_entries;
   ASSERTED uint32_t code_size_in_dwords;
   size_t staging_buffer_size;
   uint32_t *staging_buffer;
   VkResult result;

   memset(info, 0, sizeof(*info));

   info->entries = vk_alloc2(&device->vk.alloc,
                             allocator,
                             const_entries_size_in_bytes,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!info->entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   info->entries_size_in_bytes = const_entries_size_in_bytes;

   pvr_pds_generate_vertex_primary_program(
      input,
      NULL,
      info,
      robust,
      &device->pdevice->dev_info);

   code_size_in_dwords = info->code_size_in_dwords;
   staging_buffer_size = PVR_DW_TO_BYTES(info->code_size_in_dwords);

   staging_buffer = vk_alloc2(&device->vk.alloc,
                              allocator,
                              staging_buffer_size,
                              8,
                              VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_entries;
   }

   /* This also fills in info->entries. */
   pvr_pds_generate_vertex_primary_program(
      input,
      staging_buffer,
      info,
      robust,
      &device->pdevice->dev_info);

   assert(info->code_size_in_dwords <= code_size_in_dwords);

   new_entries = vk_realloc2(&device->vk.alloc,
                             allocator,
                             info->entries,
                             info->entries_written_size_in_bytes,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!new_entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_staging_buffer;
   }

   info->entries = new_entries;
   info->entries_size_in_bytes = info->entries_written_size_in_bytes;

   /* FIXME: Figure out the define for alignment of 16. */
   result = pvr_gpu_upload_pds(device,
                               NULL,
                               0,
                               0,
                               staging_buffer,
                               info->code_size_in_dwords,
                               16,
                               16,
                               program);
   if (result != VK_SUCCESS)
      goto err_free_staging_buffer;

   vk_free2(&device->vk.alloc, allocator, staging_buffer);

   return VK_SUCCESS;

err_free_staging_buffer:
   vk_free2(&device->vk.alloc, allocator, staging_buffer);

err_free_entries:
   pvr_pds_free_pds_info_map_entries(device, allocator, &info->entries);

err_out:
   return result;
}

static inline void pvr_pds_vertex_attrib_program_destroy(
   struct pvr_device *const device,
   const struct VkAllocationCallbacks *const allocator,
   struct pvr_pds_attrib_program *const program)
{
   pvr_bo_suballoc_free(program->program.pvr_bo);
   pvr_pds_free_pds_info_map_entries(device, allocator, &program->info.entries);
}

/* This is a const pointer to an array of pvr_pds_attrib_program structs.
 * The array being pointed to is of PVR_PDS_VERTEX_ATTRIB_PROGRAM_COUNT size.
 */
typedef struct pvr_pds_attrib_program (*const pvr_pds_attrib_programs_array_ptr)
   [PVR_PDS_VERTEX_ATTRIB_PROGRAM_COUNT];

/* Generate and uploads a PDS program for DMAing vertex attribs into USC vertex
 * inputs. This will bake the code segment and create a template of the data
 * segment for the command buffer to fill in.
 */
/* If allocator == NULL, the internal one will be used.
 *
 * programs_out_ptr is a pointer to the array where the outputs will be placed.
 */
static VkResult pvr_pds_vertex_attrib_programs_create_and_upload(
   struct pvr_device *device,
   const VkAllocationCallbacks *const allocator,
   pco_data *shader_data,
   const struct pvr_pds_vertex_dma
      dma_descriptions[static const PVR_MAX_VERTEX_ATTRIB_DMAS],
   uint32_t dma_count,
   pvr_pds_attrib_programs_array_ptr programs_out_ptr)
{
   struct pvr_pds_vertex_primary_program_input input = {
      .dma_list = dma_descriptions,
      .dma_count = dma_count,
   };
   uint32_t usc_temp_count = shader_data->common.temps;
   struct pvr_pds_attrib_program *const programs_out = *programs_out_ptr;
   VkResult result;

   pco_range *sys_vals = shader_data->common.sys_vals;
   if (sys_vals[SYSTEM_VALUE_VERTEX_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_VERTEX_ID_REQUIRED;
      input.vertex_id_register = sys_vals[SYSTEM_VALUE_VERTEX_ID].start;
   }

   if (sys_vals[SYSTEM_VALUE_INSTANCE_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_INSTANCE_ID_REQUIRED;
      input.instance_id_register = sys_vals[SYSTEM_VALUE_INSTANCE_ID].start;
   }

   if (sys_vals[SYSTEM_VALUE_BASE_INSTANCE].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_INSTANCE_REQUIRED;
      input.base_instance_register = sys_vals[SYSTEM_VALUE_BASE_INSTANCE].start;
   }

   if (sys_vals[SYSTEM_VALUE_BASE_VERTEX].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_VERTEX_REQUIRED;
      input.base_vertex_register = sys_vals[SYSTEM_VALUE_BASE_VERTEX].start;
   }

   if (sys_vals[SYSTEM_VALUE_DRAW_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_DRAW_INDEX_REQUIRED;
      input.draw_index_register = sys_vals[SYSTEM_VALUE_DRAW_ID].start;
   }

   if (sys_vals[SYSTEM_VALUE_VIEW_INDEX].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_VIEW_INDEX_REQUIRED;
      input.view_index_register = sys_vals[SYSTEM_VALUE_VIEW_INDEX].start;
   }

   pvr_pds_setup_doutu(&input.usc_task_control,
                       0,
                       usc_temp_count,
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       false);

   /* Note: programs_out_ptr is a pointer to an array so this is fine. See the
    * typedef.
    */
   for (uint32_t i = 0; i < ARRAY_SIZE(*programs_out_ptr); i++) {
      uint32_t extra_flags;

      switch (i) {
      case PVR_PDS_VERTEX_ATTRIB_PROGRAM_BASIC:
         extra_flags = 0;
         break;

      case PVR_PDS_VERTEX_ATTRIB_PROGRAM_BASE_INSTANCE:
         extra_flags = PVR_PDS_VERTEX_FLAGS_BASE_INSTANCE_VARIANT;
         break;

      case PVR_PDS_VERTEX_ATTRIB_PROGRAM_DRAW_INDIRECT:
         extra_flags = PVR_PDS_VERTEX_FLAGS_DRAW_INDIRECT_VARIANT;
         break;

      default:
         UNREACHABLE("Invalid vertex attrib program type.");
      }

      input.flags |= extra_flags;

      result =
         pvr_pds_vertex_attrib_program_create_and_upload(
            device,
            allocator,
            &input,
            shader_data->common.robust_vertex_input,
            &programs_out[i]);
      if (result != VK_SUCCESS) {
         for (uint32_t j = 0; j < i; j++) {
            pvr_pds_vertex_attrib_program_destroy(device,
                                                  allocator,
                                                  &programs_out[j]);
         }

         return result;
      }

      input.flags &= ~extra_flags;
   }

   return VK_SUCCESS;
}

static void pvr_pds_descriptor_program_destroy(
   struct pvr_device *const device,
   const struct VkAllocationCallbacks *const allocator,
   struct pvr_stage_allocation_descriptor_state *const descriptor_state)
{
   if (!descriptor_state)
      return;

   pvr_bo_suballoc_free(descriptor_state->pds_code.pvr_bo);
   pvr_pds_free_pds_info_map_entries(device,
                                     allocator,
                                     &descriptor_state->pds_info.entries);
   pvr_bo_suballoc_free(descriptor_state->static_consts);
}

/******************************************************************************
   Precompiled kernels
 ******************************************************************************/

static void pvr_precomp_range(pco_range *range, uint8_t start, unsigned count)
{
   if (start == PCO_PRECOMP_NONE)
      return;

   *range = (pco_range){ .start = start, .count = count };
}

/* Kernel arguments are pushed as push constants from shared register 0. */
static void pvr_precomp_init_data(pco_data *data,
                                  const pco_precomp_data *precomp)
{
   pco_common_data *common = &data->common;

   assert(precomp->spill_info_shared != PCO_PRECOMP_NONE);

   common->temps = precomp->temps;
   common->vtxins = precomp->vtxins;
   common->coeffs = precomp->coeffs;
   common->shareds = precomp->shareds;
   common->spilled_temps = precomp->spilled_temps;
   common->scratch = precomp->scratch_B;
   common->uses.barriers = precomp->uses_barriers;
   common->uses.atomics = precomp->uses_atomics;

   pvr_precomp_range(&common->sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX],
                     precomp->local_idx_vtxin,
                     1);
   pvr_precomp_range(&common->sys_vals[SYSTEM_VALUE_WORKGROUP_ID],
                     precomp->wg_id_coeff,
                     3);
   pvr_precomp_range(&common->sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS],
                     precomp->num_wgs_coeff,
                     3);
   pvr_precomp_range(&common->spill_info, precomp->spill_info_shared, 3);
   pvr_precomp_range(&common->scratch_info, precomp->scratch_info_shared, 3);

   common->api_stage = MESA_SHADER_COMPUTE;
   common->push_consts.range = (pco_range){
      .start = 0,
      .count = precomp->spill_info_shared,
   };

   data->cs.workgroup_size[0] = precomp->wg_size;
   data->cs.workgroup_size[1] = 1;
   data->cs.workgroup_size[2] = 1;
   data->cs.zero_shmem = precomp->zero_shmem;
   data->cs.shmem = (pco_range){
      .start = precomp->shmem_coeff,
      .count = precomp->shmem_dwords,
   };
}

VkResult PVR_PER_ARCH(precomp_pipeline_create)(
   struct pvr_device *device,
   enum pvr_libpoly_program program,
   struct pvr_compute_pipeline **pipeline_out)
{
   static struct vk_pipeline_layout empty_layout = { 0 };
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   const pco_precomp_data *precomp = pvr_precomp_data(dev_info, program);
   struct pvr_compute_pipeline *pipeline;
   VkResult result;

   if (!precomp)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   pipeline = vk_zalloc(&device->vk.alloc,
                        sizeof(*pipeline),
                        8,
                        VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pipeline->base.type = PVR_PIPELINE_TYPE_COMPUTE;
   pipeline->base.layout = &empty_layout;

   pvr_precomp_init_data(&pipeline->cs_data, precomp);

   result = pvr_gpu_upload_usc(device,
                               precomp->binary,
                               precomp->size_dwords * sizeof(uint32_t),
                               cache_line_size,
                               &pipeline->shader_state.shader_bo);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, pipeline);
      return result;
   }

   *pipeline_out = pipeline;

   return VK_SUCCESS;
}

void PVR_PER_ARCH(precomp_pipeline_destroy)(
   struct pvr_device *device,
   struct pvr_compute_pipeline *pipeline)
{
   if (!pipeline)
      return;

   pvr_bo_suballoc_free(pipeline->shader_state.shader_bo);

   vk_free(&device->vk.alloc, pipeline);
}

void PVR_PER_ARCH(precomp_finish)(struct pvr_device *device)
{
   for (unsigned p = 0; p < ARRAY_SIZE(device->precomp.kernels); ++p)
      pvr_arch_precomp_pipeline_destroy(device, device->precomp.kernels[p]);

   simple_mtx_destroy(&device->precomp.mtx);
}

/******************************************************************************
   Generic pipeline functions
 ******************************************************************************/

static uint64_t pvr_pipeline_serial;

static void pvr_pipeline_init(struct pvr_device *device,
                              enum pvr_pipeline_type type,
                              const VkPipelineLayout layout,
                              VkPipelineCreateFlags2KHR flags,
                              struct pvr_pipeline *const pipeline)
{
   vk_object_base_init(&device->vk, &pipeline->base, VK_OBJECT_TYPE_PIPELINE);

   pipeline->type = type;
   pipeline->pipeline_flags = flags;
   pipeline->serial = p_atomic_inc_return(&pvr_pipeline_serial);

   assert(!pipeline->layout);
   pipeline->layout = vk_pipeline_layout_from_handle(layout);
   if (pipeline->layout)
      vk_pipeline_layout_ref(pipeline->layout);
}

static void pvr_pipeline_finish(struct pvr_device *device,
                                struct pvr_pipeline *pipeline)
{
   if (pipeline->layout)
      vk_pipeline_layout_unref(&device->vk, pipeline->layout);
   vk_object_base_finish(&pipeline->base);
}

static bool pvr_lower_view_index_zero(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_int(b, 0));
   return true;
}

static void pvr_early_init_shader_data(pco_data *data,
                                       nir_shader *nir,
                                       const void *pCreateInfo,
                                       struct pvr_device *const device);

static void
pvr_preprocess_shader_data(pco_data *data,
                           nir_shader *nir,
                           const void *pCreateInfo,
                           struct vk_pipeline_layout *layout,
                           const struct vk_graphics_pipeline_state *state,
                           struct usc_mrt_setup *mrt_setup);

static void pvr_postprocess_shader_data(pco_data *data,
                                        nir_shader *nir,
                                        const void *pCreateInfo,
                                        struct vk_pipeline_layout *layout,
                                        struct usc_mrt_setup *setup);

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
   /* Conversions of the formats converted in the shader, or the rest. */
   bool sw;
};

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state,
                        uint32_t set,
                        uint32_t binding,
                        uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct pvr_descriptor_set_layout *set_layout =
      vk_to_pvr_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct pvr_descriptor_set_layout_binding *bind_layout =
      &set_layout->bindings[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->immutable_sampler_count - 1);

   const struct pvr_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   if (!sampler || !sampler->vk.ycbcr_conversion)
      return NULL;

   const struct vk_ycbcr_conversion_state *conversion =
      &sampler->vk.ycbcr_conversion->state;

   return pvr_ycbcr_format_is_sw(conversion->format) == state->sw ? conversion
                                                                  : NULL;
}

/******************************************************************************
   Compute pipeline functions
 ******************************************************************************/

static VkResult
pvr_compute_pipeline_compile(struct pvr_device *const device,
                             struct vk_pipeline_cache *cache,
                             const VkComputePipelineCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *const allocator,
                             struct pvr_compute_pipeline *const compute_pipeline);

static VkResult
pvr_compute_pipeline_init(struct pvr_device *device,
                          struct vk_pipeline_cache *cache,
                          const VkComputePipelineCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *allocator,
                          struct pvr_compute_pipeline *compute_pipeline)
{
   VkResult result;

   compute_pipeline->base.pipeline_flags =
      vk_compute_pipeline_create_flags(pCreateInfo);

   pvr_pipeline_init(device,
                     PVR_PIPELINE_TYPE_COMPUTE,
                     pCreateInfo->layout,
                     vk_compute_pipeline_create_flags(pCreateInfo),
                     &compute_pipeline->base);

   result = pvr_compute_pipeline_compile(device,
                                         cache,
                                         pCreateInfo,
                                         allocator,
                                         compute_pipeline);
   if (result != VK_SUCCESS) {
      pvr_pipeline_finish(device, &compute_pipeline->base);
      return result;
   }

   return VK_SUCCESS;
}

/* Only a hit in the application's own cache counts as one. */
static void pvr_pipeline_creation_feedback(const void *pnext,
                                           bool cache_hit,
                                           int64_t start)
{
   VkPipelineCreationFeedbackCreateInfo *info =
      vk_find_struct((void *)pnext, PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
   if (!info)
      return;

   const VkPipelineCreationFeedbackFlags flags =
      VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT |
      (cache_hit
          ? VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT
          : 0);

   info->pPipelineCreationFeedback->flags = flags;
   info->pPipelineCreationFeedback->duration = os_time_get_nano() - start;

   for (uint32_t i = 0; i < info->pipelineStageCreationFeedbackCount; i++) {
      info->pPipelineStageCreationFeedbacks[i].flags = flags;
      info->pPipelineStageCreationFeedbacks[i].duration = 0;
   }
}

static VkResult
pvr_compute_pipeline_create(struct pvr_device *device,
                            struct vk_pipeline_cache *cache,
                            const VkComputePipelineCreateInfo *pCreateInfo,
                            const VkAllocationCallbacks *allocator,
                            VkPipeline *const pipeline_out)
{
   struct pvr_compute_pipeline *compute_pipeline;
   VkResult result;

   compute_pipeline = vk_zalloc2(&device->vk.alloc,
                                 allocator,
                                 sizeof(*compute_pipeline),
                                 8,
                                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!compute_pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const int64_t start = os_time_get_nano();

   /* Compiles and uploads shaders and PDS programs. */
   result = pvr_compute_pipeline_init(device,
                                      cache,
                                      pCreateInfo,
                                      allocator,
                                      compute_pipeline);

   if (PVR_IS_DEBUG_SET(PCACHE)) {
      mesa_logi("pvr pcache: compute %s %08x %s %" PRId64 " us",
                compute_pipeline->base.cache_hit ? "hit" : "miss",
                compute_pipeline->base.cache_key_prefix,
                cache ? "app" : "none",
                (os_time_get_nano() - start) / 1000);
   }

   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, allocator, compute_pipeline);
      return result;
   }

   pvr_pipeline_creation_feedback(pCreateInfo->pNext,
                                  compute_pipeline->base.app_cache_hit,
                                  start);

   *pipeline_out = pvr_pipeline_to_handle(&compute_pipeline->base);

   return VK_SUCCESS;
}

static void pvr_pipeline_destroy_shader_data(pco_data *data, bool vs);

static void pvr_compute_pipeline_destroy(
   struct pvr_device *const device,
   const VkAllocationCallbacks *const allocator,
   struct pvr_compute_pipeline *const compute_pipeline)
{
   pvr_pds_descriptor_program_destroy(device,
                                      allocator,
                                      &compute_pipeline->descriptor_state);
   pvr_bo_suballoc_free(compute_pipeline->shader_state.shader_bo);

   pvr_pipeline_destroy_shader_data(&compute_pipeline->cs_data, false);

   pvr_pipeline_finish(device, &compute_pipeline->base);

   vk_free2(&device->vk.alloc, allocator, compute_pipeline->cs_stats);
   ralloc_free((void *)compute_pipeline->cs_nir_str);

   vk_free2(&device->vk.alloc, allocator, compute_pipeline);
}

VkResult PVR_PER_ARCH(CreateComputePipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkComputePipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkResult local_result =
         pvr_compute_pipeline_create(device,
                                     cache,
                                     &pCreateInfos[i],
                                     pAllocator,
                                     &pPipelines[i]);
      if (local_result != VK_SUCCESS) {
         result = local_result;
         pPipelines[i] = VK_NULL_HANDLE;

         if (vk_compute_pipeline_create_flags(&pCreateInfos[i]) &
             VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {
            for (uint32_t j = i + 1; j < createInfoCount; j++)
               pPipelines[j] = VK_NULL_HANDLE;
            break;
         }
      }
   }

   return result;
}

/******************************************************************************
   Graphics pipeline functions
 ******************************************************************************/
static void pvr_pipeline_xfb_shader_state_fini(
   struct pvr_device *const device,
   struct pvr_graphics_pipeline *const gfx_pipeline,
   const VkAllocationCallbacks *const allocator)
{
   struct pvr_xfb_shader_state *const local_xfb_state =
      &gfx_pipeline->shader_state.xfb_shader_state;

   pvr_bo_suballoc_free(local_xfb_state->indirect_byte_count);
   local_xfb_state->indirect_byte_count = NULL;

   pvr_bo_suballoc_free(local_xfb_state->counter_buffer_offsets);
   local_xfb_state->counter_buffer_offsets = NULL;

   vk_free2(&device->vk.alloc, allocator, local_xfb_state->varyings);
   local_xfb_state->varyings = NULL;
}

static void pvr_pipeline_destroy_shader_data(pco_data *data, bool vs)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->common.desc_sets); ++u) {
      ralloc_free(data->common.desc_sets[u].bindings);
   }

   if (vs)
      ralloc_free(data->vs.xfb_info);
}

static void pvr_tess_cs_destroy(struct pvr_device *device,
                                const VkAllocationCallbacks *allocator,
                                struct pvr_compute_pipeline *cs_pipeline);

static void pvr_vi_deferred_destroy(struct pvr_device *device,
                                    const VkAllocationCallbacks *allocator,
                                    struct pvr_vi_deferred *def);

static void
pvr_graphics_pipeline_destroy(struct pvr_device *const device,
                              const VkAllocationCallbacks *const allocator,
                              struct pvr_graphics_pipeline *const gfx_pipeline)
{
   if (gfx_pipeline->vi_deferred) {
      pvr_vi_deferred_destroy(device, allocator, gfx_pipeline->vi_deferred);
      pvr_pipeline_finish(device, &gfx_pipeline->base);
      vk_free2(&device->vk.alloc, allocator, gfx_pipeline);
      return;
   }

   const uint32_t num_vertex_attrib_programs =
      ARRAY_SIZE(gfx_pipeline->shader_state.vertex.pds_attrib_programs);

   pvr_pds_descriptor_program_destroy(
      device,
      allocator,
      &gfx_pipeline->shader_state.fragment.descriptor_state);

   pvr_pds_descriptor_program_destroy(
      device,
      allocator,
      &gfx_pipeline->shader_state.fragment.count.descriptor_state);

   pvr_pds_descriptor_program_destroy(
      device,
      allocator,
      &gfx_pipeline->shader_state.vertex.descriptor_state);

   for (uint32_t i = 0; i < num_vertex_attrib_programs; i++) {
      struct pvr_pds_attrib_program *const attrib_program =
         &gfx_pipeline->shader_state.vertex.pds_attrib_programs[i];

      pvr_pds_vertex_attrib_program_destroy(device, allocator, attrib_program);
   }

   pvr_bo_suballoc_free(gfx_pipeline->shader_state.fragment.shader_bo);
   pvr_bo_suballoc_free(gfx_pipeline->shader_state.vertex.shader_bo);
   pvr_pipeline_xfb_shader_state_fini(device, gfx_pipeline, allocator);

   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->gs.main);
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->gs.pre_gs);
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->gs.count);
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->tess.tes);
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->tess.tcs);
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->tess.vs);

   pvr_pipeline_finish(device, &gfx_pipeline->base);

   pvr_pipeline_destroy_shader_data(&gfx_pipeline->vs_data, true);
   pvr_pipeline_destroy_shader_data(&gfx_pipeline->fs_data, false);

   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->vs_stats);
   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->fs_stats);

   ralloc_free((void *)gfx_pipeline->vs_nir_str);
   ralloc_free((void *)gfx_pipeline->fs_nir_str);

   vk_free2(&device->vk.alloc, allocator, gfx_pipeline);
}

static void pvr_pco_data_copy(pco_data *dst, const pco_data *src);

/* Descriptor sets a stage's descriptor data reads. */
static uint32_t pvr_pco_data_desc_set_mask(const pco_data *data)
{
   uint32_t mask = 0;

   for (unsigned s = 0; s < ARRAY_SIZE(data->common.desc_sets); s++) {
      if (data->common.desc_sets[s].used)
         mask |= BITFIELD_BIT(s);
   }

   for (unsigned u = 0; u < data->common.promoted_ubos.count; u++)
      mask |= BITFIELD_BIT(data->common.promoted_ubos.ubos[u].desc_set);

   return mask;
}

static void pvr_vertex_state_save(struct pvr_graphics_pipeline *gfx_pipeline,
                                  const pco_data *shader_data)
{
   struct pvr_vertex_shader_state *vertex_state =
      &gfx_pipeline->shader_state.vertex;

   pvr_pco_data_copy(&gfx_pipeline->vs_data, shader_data);
   vertex_state->descriptor_state.desc_set_mask =
      pvr_pco_data_desc_set_mask(shader_data);

   /* This ends up unused since we'll use the temp_usage for the PDS program we
    * end up selecting, and the descriptor PDS program doesn't use any temps.
    * Let's set it to ~0 in case it ever gets used.
    */
   vertex_state->stage_state.pds_temps_count = ~0;
}

static void pvr_fragment_state_save(struct pvr_graphics_pipeline *gfx_pipeline,
                                    const pco_data *shader_data,
                                    bool raster_order_color,
                                    bool dynamic_rendering)
{
   struct pvr_fragment_shader_state *fragment_state =
      &gfx_pipeline->shader_state.fragment;

   pvr_pco_data_copy(&gfx_pipeline->fs_data, shader_data);
   fragment_state->descriptor_state.desc_set_mask =
      pvr_pco_data_desc_set_mask(shader_data);

   if (shader_data->fs.uses.depth_feedback)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_DEPTH_FEEDBACK;
   else if (shader_data->fs.uses.discard)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_PUNCH_THROUGH;
   /* Ordered attachment reads need every earlier fragment shaded. */
   else if (shader_data->fs.uses.fbfetch || raster_order_color)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_TRANSLUCENT;
   /* A local read sees the tile's loaded contents only in a translucent pass. */
   else if (dynamic_rendering && shader_data->fs.uses.onchip_ia)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_TRANSLUCENT;
   else
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_OPAQUE;

   /* We can't initialize it yet since we still need to generate the PDS
    * programs so set it to `~0` to make sure that we set this up later on.
    */
   fragment_state->stage_state.pds_temps_count = ~0;
}

static int pvr_vertex_dma_cmp(const void *a, const void *b)
{
   const struct pvr_pds_vertex_dma *da = a, *db = b;

   if (da->binding_index != db->binding_index)
      return da->binding_index < db->binding_index ? -1 : 1;
   if (da->offset != db->offset)
      return da->offset < db->offset ? -1 : 1;
   return 0;
}

/* Attributes that follow each other both in the binding and in the vtxin
 * registers, with no packing in between, go out as one DMA.
 */
static void pvr_merge_vertex_dmas(struct pvr_pds_vertex_dma *const dmas,
                                  uint32_t *const dma_count)
{
   uint32_t n = 0;

   qsort(dmas, *dma_count, sizeof(*dmas), pvr_vertex_dma_cmp);

   for (uint32_t i = 0; i < *dma_count; i++) {
      struct pvr_pds_vertex_dma *cur = n ? &dmas[n - 1] : NULL;
      const struct pvr_pds_vertex_dma *next = &dmas[i];

      if (cur && cur->binding_index == next->binding_index &&
          cur->flags == next->flags && cur->divisor == next->divisor &&
          cur->attrib_size_in_bytes == cur->size_in_dwords * 4 &&
          next->attrib_size_in_bytes == next->size_in_dwords * 4 &&
          next->offset == cur->offset + cur->attrib_size_in_bytes &&
          next->destination == cur->destination + cur->size_in_dwords &&
          cur->attrib_size_in_bytes + next->attrib_size_in_bytes <= UINT8_MAX) {
         cur->size_in_dwords += next->size_in_dwords;
         cur->attrib_size_in_bytes += next->attrib_size_in_bytes;
         continue;
      }

      dmas[n++] = *next;
   }

   *dma_count = n;
}

static void pvr_graphics_pipeline_setup_vertex_dma(
   struct pvr_graphics_pipeline *gfx_pipeline,
   const VkPipelineVertexInputStateCreateInfo *const vertex_input_state,
   const struct vk_vertex_input_state *vi,
   struct pvr_pds_vertex_dma *const dma_descriptions,
   uint32_t *const dma_count)
{
   pco_vs_data *vs_data = &gfx_pipeline->vs_data.vs;

   const VkVertexInputBindingDescription
      *sorted_bindings[PVR_MAX_VERTEX_INPUT_BINDINGS] = { 0 };

   /* Vertex attributes map to the `layout(location = x)` annotation in the
    * shader where `x` is the attribute's location.
    * Vertex bindings have NO relation to the shader. They have nothing to do
    * with the `layout(set = x, binding = y)` notation. They instead indicate
    * where the data for a collection of vertex attributes comes from. The
    * application binds a VkBuffer with vkCmdBindVertexBuffers() to a specific
    * binding number and based on that we'll know which buffer to DMA the data
    * from, to fill in the collection of vertex attributes.
    */

   for (uint32_t i = 0; i < vertex_input_state->vertexBindingDescriptionCount;
        i++) {
      const VkVertexInputBindingDescription *binding_desc =
         &vertex_input_state->pVertexBindingDescriptions[i];

      sorted_bindings[binding_desc->binding] = binding_desc;
   }

   for (uint32_t i = 0; i < vertex_input_state->vertexAttributeDescriptionCount;
        i++) {
      const VkVertexInputAttributeDescription *attribute =
         &vertex_input_state->pVertexAttributeDescriptions[i];

      gl_vert_attrib location = attribute->location + VERT_ATTRIB_GENERIC0;
      const VkVertexInputBindingDescription *binding =
         sorted_bindings[attribute->binding];
      struct pvr_pds_vertex_dma *dma_desc = &dma_descriptions[*dma_count];
      const struct util_format_description *fmt_description =
         vk_format_description(attribute->format);

      const pco_range *attrib_range = &vs_data->attribs[location];

      /* Skip unused attributes. */
      if (!attrib_range->count)
         continue;

      /* DMA setup. */

      /* The PDS program sets up DDMADs to DMA attributes into vtxin regs.
       *
       * DDMAD -> Multiply, add, and DOUTD (i.e. DMA from that address).
       *          DMA source addr = src0 * src1 + src2
       *          DMA params = src3
       *
       * In the PDS program we setup src0 with the binding's stride and src1
       * with either the instance id or vertex id (both of which get filled by
       * the hardware). We setup src2 later on once we know which VkBuffer to
       * DMA the data from so it's saved for later when we patch the data
       * section.
       */

      /* TODO: Right now we're setting up a DMA per attribute. In a case where
       * there are multiple attributes packed into a single binding with
       * adjacent locations we'd still be DMAing them separately. This is not
       * great so the DMA setup should be smarter and could do with some
       * optimization.
       */

      *dma_desc = (struct pvr_pds_vertex_dma){ 0 };

      /* In relation to the Vulkan spec. 22.4. Vertex Input Address Calculation
       * this corresponds to `attribDesc.offset`.
       * The PDS program doesn't do anything with it but just save it in the
       * PDS program entry.
       */
      dma_desc->offset = attribute->offset;

      /* In relation to the Vulkan spec. 22.4. Vertex Input Address Calculation
       * this corresponds to `bindingDesc.stride`.
       * The PDS program will calculate the `effectiveVertexOffset` with this
       * and add it to the address provided in the patched data segment.
       */
      dma_desc->stride = binding->stride;

      dma_desc->flags = 0;
      if (binding->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
         dma_desc->flags |= PVR_PDS_VERTEX_DMA_FLAGS_INSTANCE_RATE;

      /* Size to DMA per vertex attribute. Used to setup src3 in the DDMAD. */
      dma_desc->size_in_dwords = attrib_range->count;

      /* Vtxin reg offset to start DMAing into. */
      dma_desc->destination = attrib_range->start;

      /* Will be used by the driver to figure out buffer address to patch in the
       * data section. I.e. which binding we should DMA from.
       */
      dma_desc->binding_index = attribute->binding;

      dma_desc->divisor = 1;
      if (binding->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
         dma_desc->divisor = vi->bindings[attribute->binding].divisor;

      /* Will be used to generate PDS code that takes care of robust buffer
       * access, and later on by the driver to write the correct robustness
       * buffer address to DMA the fallback values from.
       */
      dma_desc->robustness_buffer_offset =
         pvr_get_robustness_buffer_format_offset(attribute->format);

      /* Used by later on by the driver to figure out if the buffer is being
       * accessed out of bounds, for robust buffer access.
       */
      dma_desc->attrib_size_in_bytes = fmt_description->block.bits / 8;

      ++*dma_count;
   }

   /* Robust fetches substitute per-attribute values, so they stay separate. */
   if (container_of(gfx_pipeline->base.base.device, struct pvr_device, vk)
          ->vk.enabled_features.robustBufferAccess)
      return;

   pvr_merge_vertex_dmas(dma_descriptions, dma_count);
}

static void pvr_graphics_pipeline_setup_fragment_coeff_program(
   struct pvr_graphics_pipeline *gfx_pipeline,
   uint64_t varyings_used,
   const uint8_t *interp)
{
   struct pvr_fragment_shader_state *fragment_state =
      &gfx_pipeline->shader_state.fragment;
   struct pvr_varying_state *varying_state = &fragment_state->varyings;

   pco_vs_data *vs_data = &gfx_pipeline->vs_data.vs;
   pco_fs_data *fs_data = &gfx_pipeline->fs_data.fs;

   unsigned fpu = 0;
   unsigned dest = 0;

   varying_state->has_z = fs_data->uses.z;
   varying_state->has_w = fs_data->uses.w;
   varying_state->has_pntc = fs_data->uses.pntc;

   if (varying_state->has_z) {
      varying_state->douti[fpu++] = (struct pdsc_douti_src0){
         .f32_offset = varying_state->has_w ? sizeof(uint16_t) : 0,
         .f16_offset = varying_state->has_w ? sizeof(uint16_t) : 0,
         .shademodel = PDSC_DOUTI_SHADEMODEL_GOURAUD,
         .size = PDSC_DOUTI_SIZE_1D,
         .dest = dest,
      };
      dest++;
   }

   if (varying_state->has_w) {
      varying_state->douti[fpu++] = (struct pdsc_douti_src0){
         .f32_offset = 0,
         .f16_offset = 0,
         .shademodel = PDSC_DOUTI_SHADEMODEL_GOURAUD,
         .size = PDSC_DOUTI_SIZE_1D,
         .dest = dest,
      };
      dest++;
   }

   if (varying_state->has_pntc) {
      varying_state->douti[fpu++] = (struct pdsc_douti_src0){
         .f32_offset = 0,
         .f16_offset = 0,
         .shademodel = PDSC_DOUTI_SHADEMODEL_GOURAUD,
         .size = PDSC_DOUTI_SIZE_2D,
         .dest = dest,
         .point_sprite = true,
      };
      dest += 2;
   }

   u_foreach_bit64 (varying, varyings_used) {
      pco_range *cf_range = &fs_data->varyings[varying];
      assert(cf_range->count > 0);
      assert(!(cf_range->start % ROGUE_USC_COEFFICIENT_SET_SIZE));
      assert(!(cf_range->count % ROGUE_USC_COEFFICIENT_SET_SIZE));

      pco_range *vtxout_range = &vs_data->varyings[varying];
      assert(vtxout_range->count > 0);
      assert(vtxout_range->start >= 4);

      if (vtxout_range->count !=
          cf_range->count / ROGUE_USC_COEFFICIENT_SET_SIZE) {
         pvr_finishme("Mismatch in vs output/fs input counts; "
                      "amend nir var linking.");
      }

      unsigned count = cf_range->count / ROGUE_USC_COEFFICIENT_SET_SIZE;

      unsigned vtxout = vtxout_range->start;

      /* pos.x, pos.y unused. */
      vtxout -= 2;

      /* pos.z unused. */
      if (!fs_data->uses.z)
         vtxout -= 1;

      /* pos.w unused. */
      if (!fs_data->uses.w)
         vtxout -= 1;

      varying_state->douti[fpu] = (struct pdsc_douti_src0){
         .f32_offset = vtxout * sizeof(uint16_t),
         .f16_offset = vtxout * sizeof(uint16_t),
         .f16 = false,
         .perspective = interp[varying - VARYING_SLOT_VAR0] == INTERP_MODE_SMOOTH,
         .dest = cf_range->start / ROGUE_USC_COEFFICIENT_SET_SIZE,
         .size = PDSC_DOUTI_SIZE_1D + count - 1,
      };
      if (interp[varying - VARYING_SLOT_VAR0] != INTERP_MODE_FLAT) {
         varying_state->douti[fpu].shademodel = PDSC_DOUTI_SHADEMODEL_GOURAUD;
      }
      fpu++;
   }

   if (fpu) {
      varying_state->douti[fpu - 1].last_issue = true;
   }

   varying_state->num_iterations = fpu;

   varying_state->p = pdsc_coeff_loading(NULL, 0, fpu);
}

static void set_var(pco_range *allocation_list,
                    unsigned to,
                    nir_variable *var,
                    unsigned dwords_each)
{
   unsigned slots = glsl_count_dword_slots(var->type, false);

   allocation_list[var->data.location] = (pco_range){
      .start = to,
      .count = slots * dwords_each,
   };
}

static void allocate_var(pco_range *allocation_list,
                         unsigned *counter,
                         nir_variable *var,
                         unsigned dwords_each)
{
   unsigned slots = glsl_count_dword_slots(var->type, false);

   allocation_list[var->data.location] = (pco_range){
      .start = *counter,
      .count = slots * dwords_each,
   };

   *counter += slots * dwords_each;
}

static void try_allocate_var(pco_range *allocation_list,
                             unsigned *counter,
                             nir_shader *nir,
                             uint64_t bitset,
                             nir_variable_mode mode,
                             int location,
                             unsigned dwords_each)
{
   if (!(bitset & BITFIELD64_BIT(location)))
      return;

   nir_variable *var = nir_find_variable_with_location(nir, mode, location);
   assert(var);

   allocate_var(allocation_list, counter, var, dwords_each);
}

static void allocate_val(pco_range *allocation_list,
                         unsigned *counter,
                         unsigned location,
                         unsigned dwords_each)
{
   allocation_list[location] = (pco_range){
      .start = *counter,
      .count = dwords_each,
   };

   *counter += dwords_each;
}

static void try_allocate_vars(pco_range *allocation_list,
                              unsigned *counter,
                              nir_shader *nir,
                              uint64_t *bitset,
                              nir_variable_mode mode,
                              bool any,
                              bool f16,
                              enum glsl_interp_mode interp_mode,
                              unsigned dwords_each)
{
   uint64_t skipped = 0;

   while (*bitset) {
      int location = u_bit_scan64(bitset);
      unsigned end = 0;

      nir_foreach_variable_with_modes (var, nir, mode) {
         const unsigned slots = glsl_count_attribute_slots(var->type, false);
         if (location < var->data.location ||
             location >= var->data.location + slots)
            continue;

         if (!any && (glsl_type_is_16bit(
                         glsl_without_array_or_matrix(var->type)) != f16 ||
                      var->data.interpolation != interp_mode)) {
            skipped |= BITFIELD64_BIT(location);
            break;
         }

         /* Each slot of a variable on its own, which may start past x. */
         end = MAX2(end,
                    var->data.location_frac +
                       pvr_glsl_slot_words(var->type,
                                           location - var->data.location));
      }

      if (skipped & BITFIELD64_BIT(location))
         continue;

      const unsigned accum = end * dwords_each;
      allocate_val(allocation_list, counter, location, accum);
   }

   *bitset |= skipped;
}

static void check_unused_sysvals(
   BITSET_WORD system_values_read[static BITSET_WORDS(SYSTEM_VALUE_MAX)])
{
#if MESA_DEBUG
   if (!__bitset_is_empty(system_values_read, BITSET_WORDS(SYSTEM_VALUE_MAX))) {
      gl_system_value sysval;
      BITSET_FOREACH_SET (sysval, system_values_read, SYSTEM_VALUE_MAX) {
         debug_printf("unhandled sysval: %s\n", gl_system_value_name(sysval));
      }
   }
#endif
}

static void pvr_alloc_vs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value sys_vals[] = {
      SYSTEM_VALUE_VERTEX_ID,     SYSTEM_VALUE_INSTANCE_ID,
      SYSTEM_VALUE_BASE_INSTANCE, SYSTEM_VALUE_BASE_VERTEX,
      SYSTEM_VALUE_DRAW_ID,       SYSTEM_VALUE_VIEW_INDEX,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, sys_vals[u])) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         allocate_val(data->common.sys_vals,
                      &data->common.vtxins,
                      sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, sys_vals[u]);
      }
   }

   check_unused_sysvals(system_values_read);
   assert(BITSET_IS_EMPTY(system_values_read));
}

static void pvr_init_vs_attribs(
   pco_data *data,
   const VkPipelineVertexInputStateCreateInfo *const vertex_input_state)
{
   for (unsigned u = 0; u < vertex_input_state->vertexAttributeDescriptionCount;
        ++u) {
      const VkVertexInputAttributeDescription *attrib =
         &vertex_input_state->pVertexAttributeDescriptions[u];

      gl_vert_attrib location = attrib->location + VERT_ATTRIB_GENERIC0;

      data->vs.attrib_formats[location] =
         vk_format_to_pipe_format(attrib->format);
   }
}

static void pvr_alloc_vs_attribs(pco_data *data, nir_shader *nir)
{
   nir_foreach_shader_in_variable (var, nir) {
      allocate_var(data->vs.attribs, &data->common.vtxins, var, 1);
   }

   /* A 64-bit attribute past 4 dwords is read as its next slot too. */
   for (unsigned l = VERT_ATTRIB_GENERIC0; l < VERT_ATTRIB_GENERIC15; l++) {
      const pco_range *r = &data->vs.attribs[l];

      if (r->count > 4 && !data->vs.attribs[l + 1].count) {
         data->vs.attribs[l + 1] = (pco_range){
            .start = r->start + 4,
            .count = r->count - 4,
         };
      }
   }
}

static void pvr_alloc_vs_varyings(pco_data *data, nir_shader *nir)
{
   uint64_t vars_mask = nir->info.outputs_written &
                        BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);

   /* Varying ordering is specific. */
   try_allocate_var(data->vs.varyings,
                    &data->vs.vtxouts,
                    nir,
                    nir->info.outputs_written,
                    nir_var_shader_out,
                    VARYING_SLOT_POS,
                    1);

   nir_foreach_variable_with_modes (var, nir, nir_var_shader_out) {
      if (var->data.location < VARYING_SLOT_VAR0 ||
          var->data.location >= VARYING_SLOT_VAR0 + MAX_VARYING) {
         continue;
      }

      /* TODO: f16 support. */
      assert(!glsl_type_is_16bit(glsl_without_array_or_matrix(var->type)));

      /* pco_rev_link_nir didn't run, probably xfb; override here. */
      if (var->data.interpolation == INTERP_MODE_NONE)
         var->data.interpolation = INTERP_MODE_SMOOTH;
   }

   /* The counts are the words each class takes, padding included. */
   for (unsigned f16 = 0; f16 <= 1; ++f16) {
      for (enum glsl_interp_mode interp_mode = INTERP_MODE_SMOOTH;
           interp_mode <= INTERP_MODE_NOPERSPECTIVE;
           ++interp_mode) {
         const unsigned start = data->vs.vtxouts;
         try_allocate_vars(data->vs.varyings,
                           &data->vs.vtxouts,
                           nir,
                           &vars_mask,
                           nir_var_shader_out,
                           false,
                           f16,
                           interp_mode,
                           1);
         const unsigned words = data->vs.vtxouts - start;

         switch (interp_mode) {
         case INTERP_MODE_SMOOTH:
            *(f16 ? &data->vs.f16_smooth : &data->vs.f32_smooth) += words;
            break;
         case INTERP_MODE_FLAT:
            *(f16 ? &data->vs.f16_flat : &data->vs.f32_flat) += words;
            break;
         case INTERP_MODE_NOPERSPECTIVE:
            *(f16 ? &data->vs.f16_npc : &data->vs.f32_npc) += words;
            break;
         default:
            UNREACHABLE("");
         }
      }
   }

   if (vars_mask) {
      mesa_loge("pvr: vertex outputs 0x%" PRIx64 " left without a slot",
                vars_mask);
   }

   const gl_varying_slot last_slots[] = {
      VARYING_SLOT_PSIZ,       VARYING_SLOT_VIEWPORT,   VARYING_SLOT_LAYER,
      VARYING_SLOT_CLIP_DIST0, VARYING_SLOT_CLIP_DIST1,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(last_slots); ++u) {
      try_allocate_var(data->vs.varyings,
                       &data->vs.vtxouts,
                       nir,
                       nir->info.outputs_written,
                       nir_var_shader_out,
                       last_slots[u],
                       1);
   }
}

static void pvr_alloc_fs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value sys_vals[] = {
      SYSTEM_VALUE_FRONT_FACE,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, sys_vals[u])) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         allocate_val(data->common.sys_vals,
                      &data->common.shareds,
                      sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, sys_vals[u]);
      }
   }

   /* Clear built-in sysvals. */
   gl_system_value builtin_sys_vals[] = {
      SYSTEM_VALUE_SAMPLE_ID,
      SYSTEM_VALUE_LAYER_ID,
      SYSTEM_VALUE_SAMPLE_POS,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_COORD,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE,
      SYSTEM_VALUE_BARYCENTRIC_PULL_MODEL,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(builtin_sys_vals); ++u)
      BITSET_CLEAR(system_values_read, builtin_sys_vals[u]);

   check_unused_sysvals(system_values_read);
   assert(BITSET_IS_EMPTY(system_values_read));

   data->fs.meta = (pco_range){
      .start = data->common.shareds,
      .count = 1,
   };

   ++data->common.shareds;
}

static void pvr_alloc_fs_varyings(pco_data *data, nir_shader *nir)
{
   uint64_t vars_mask = nir->info.inputs_read &
                        BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);

   assert(!data->common.coeffs);

   /* Save the z/w locations. */
   unsigned zw_count = !!data->fs.uses.z + !!data->fs.uses.w;
   allocate_val(data->fs.varyings,
                &data->common.coeffs,
                VARYING_SLOT_POS,
                zw_count * ROGUE_USC_COEFFICIENT_SET_SIZE);

   /* If point coords are used, they come after z/w (if present). */
   nir_variable *var = nir_find_variable_with_location(nir,
                                                       nir_var_shader_in,
                                                       VARYING_SLOT_PNTC);
   if (var) {
      assert(!var->data.location_frac);
      unsigned count = glsl_get_components(var->type);
      assert(count == 2);

      allocate_var(data->fs.varyings,
                   &data->common.coeffs,
                   var,
                   ROGUE_USC_COEFFICIENT_SET_SIZE);

      data->fs.uses.pntc = true;
   }

   /* Allocate the rest of the input varyings. */
   try_allocate_vars(data->fs.varyings,
                     &data->common.coeffs,
                     nir,
                     &vars_mask,
                     nir_var_shader_in,
                     true,
                     false,
                     0,
                     ROGUE_USC_COEFFICIENT_SET_SIZE);
}

static void
pvr_init_fs_outputs(pco_data *data,
                    const struct pvr_render_pass *pass,
                    const struct pvr_render_subpass *const subpass,
                    const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   unsigned u;
   pco_fs_data *fs = &data->fs;

   for (u = 0; u < subpass->color_count; ++u) {
      unsigned idx = subpass->color_attachments[u];
      const struct usc_mrt_resource *mrt_resource;
      bool tile_buffer;

      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      VkFormat vk_format = pass->attachments[idx].vk_format;
      fs->output_formats[location] = vk_format_to_pipe_format(vk_format);

      mrt_resource = &hw_subpass->setup.mrt_resources[u];
      tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->output_tile_buffers |= BITFIELD_BIT(u);
      }
   }

   fs->z_replicate = ~0u;
   if (hw_subpass->z_replicate >= 0) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[u];
      bool tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      fs->output_formats[location] = PIPE_FORMAT_R32_FLOAT;
      fs->z_replicate = location;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->output_tile_buffers |= BITFIELD_BIT(u);
      }
   }
}

static void pvr_init_fs_outputs_mrt(pco_data *data,
                                    const struct vk_render_pass_state *rp,
                                    const struct usc_mrt_setup *setup)
{
   unsigned u;
   pco_fs_data *fs = &data->fs;

   if (!vk_render_pass_state_has_attachment_info(rp))
      goto early_exit;

   for (u = 0; u < PVR_MAX_COLOR_ATTACHMENTS; u++) {
      if (!(rp->attachments & MESA_VK_RP_ATTACHMENT_COLOR_BIT(u)))
         continue;

      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      bool tile_buffer;

      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      VkFormat vk_format = rp->color_attachment_formats[u];
      fs->output_formats[location] = vk_format_to_pipe_format(vk_format);

      tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->output_tile_buffers |= BITFIELD_BIT(u);
      }
   }

early_exit:
   fs->z_replicate = ~0u;
}

static void
pvr_setup_fs_outputs(pco_data *data,
                     nir_shader *nir,
                     const struct pvr_render_subpass *const subpass,
                     const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   uint64_t outputs_written = nir->info.outputs_written;
   pco_fs_data *fs = &data->fs;

   unsigned u;
   for (u = 0; u < subpass->color_count; ++u) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      unsigned idx = subpass->color_attachments[u];
      const struct usc_mrt_resource *mrt_resource;
      bool tile_buffer;
      nir_variable *var;

      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      var = nir_find_variable_with_location(nir, nir_var_shader_out, location);
      if (!var)
         continue;

      mrt_resource = &hw_subpass->setup.mrt_resources[u];
      tile_buffer = fs->output_tile_buffers & BITFIELD_BIT(u);

      set_var(fs->outputs,
              tile_buffer ? mrt_resource->mem.tile_buffer
                          : mrt_resource->reg.output_reg,
              var,
              DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)));

      if (tile_buffer)
         fs->outputs[location].offset = mrt_resource->mem.offset_dw;

      outputs_written &= ~BITFIELD64_BIT(location);
   }

   if (hw_subpass->z_replicate >= 0) {
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[hw_subpass->z_replicate];
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      nir_variable *var =
         nir_find_variable_with_location(nir, nir_var_shader_out, location);
      if (var) {
         bool tile_buffer = fs->output_tile_buffers & BITFIELD_BIT(u);

         set_var(fs->outputs,
                 tile_buffer ? mrt_resource->mem.tile_buffer
                             : mrt_resource->reg.output_reg,
                 var,
                 DIV_ROUND_UP(mrt_resource->intermediate_size,
                              sizeof(uint32_t)));

         if (tile_buffer)
            fs->outputs[location].offset = mrt_resource->mem.offset_dw;

         outputs_written &= ~BITFIELD64_BIT(location);
      }
   }

   assert(!outputs_written);
}

static void pvr_setup_fs_outputs_mrt(pco_data *data,
                                     nir_shader *nir,
                                     const struct usc_mrt_setup *setup)
{
   uint64_t outputs_written = nir->info.outputs_written;
   pco_fs_data *fs = &data->fs;

   unsigned u;
   for (u = 0; u < setup->num_render_targets; u++) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      bool tile_buffer;
      nir_variable *var;

      var = nir_find_variable_with_location(nir, nir_var_shader_out, location);
      if (!var)
         continue;

      tile_buffer = fs->output_tile_buffers & BITFIELD_BIT(u);

      set_var(fs->outputs,
              tile_buffer ? mrt_resource->mem.tile_buffer
                          : mrt_resource->reg.output_reg,
              var,
              DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)));

      if (tile_buffer)
         fs->outputs[location].offset = mrt_resource->mem.offset_dw;

      outputs_written &= ~BITFIELD64_BIT(location);
   }

   assert(!outputs_written);
}

static void pvr_init_fs_input_attachments(
   pco_data *data,
   const struct pvr_render_pass *pass,
   const struct pvr_render_subpass *const subpass,
   const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   pco_fs_data *fs = &data->fs;
   /* Inputs past the on-chip table are read from their images. */
   const unsigned input_count =
      MIN2(subpass->input_count, ARRAY_SIZE(fs->ia_formats));
   for (unsigned u = 0; u < input_count; ++u) {
      unsigned idx = subpass->input_attachments[u].attachment_idx;
      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      bool onchip = hw_subpass->input_access[u].type !=
                    PVR_RENDERPASS_HWSETUP_INPUT_ACCESS_OFFCHIP;
      if (!onchip)
         continue;

      VkFormat vk_format = pass->attachments[idx].vk_format;
      bool has_stencil = vk_format_has_stencil(vk_format);
      if (hw_subpass->input_access[u].type ==
          PVR_RENDERPASS_HWSETUP_INPUT_ACCESS_ONCHIP_ZREPLICATE) {
         vk_format = VK_FORMAT_R32_SFLOAT;
      }

      fs->ia_formats[u] = vk_format_to_pipe_format(vk_format);
      assert(fs->ia_formats[u] != PIPE_FORMAT_NONE);
      if (has_stencil)
         fs->ia_has_stencil |= BITFIELD_BIT(u);

      unsigned mrt_idx = hw_subpass->input_access[u].on_chip_rt;
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[mrt_idx];

      bool tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->ia_tile_buffers |= BITFIELD_BIT(u);
      }
   }
}

static void
pvr_init_fs_input_attachments_mrt(pco_data *data,
                                  const struct vk_render_pass_state *rp,
                                  const struct usc_mrt_setup *setup)
{
   pco_fs_data *fs = &data->fs;
   for (unsigned u = 0; u < rp->color_attachment_count; u++) {
      VkFormat vk_format = rp->color_attachment_formats[u];
      bool has_stencil = vk_format_has_stencil(vk_format);

      if (vk_format == VK_FORMAT_UNDEFINED)
         continue;

      fs->ia_formats[u] = vk_format_to_pipe_format(vk_format);
      assert(fs->ia_formats[u] != PIPE_FORMAT_NONE);
      if (has_stencil)
         fs->ia_has_stencil |= BITFIELD_BIT(u);

      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      bool tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->ia_tile_buffers |= BITFIELD_BIT(u);
      }
   }
}

static void pvr_init_fs_blend(pco_data *data,
                              const struct vk_color_blend_state *cb)
{
   nir_lower_blend_options *blend_opts = &data->fs.blend_opts;
   if (!cb)
      return;

   blend_opts->scalar_blend_const = true;
   blend_opts->logicop_enable = cb->logic_op_enable;
   blend_opts->logicop_func = vk_logic_op_to_pipe(cb->logic_op);

   unsigned count = cb->attachment_count;
   for (unsigned u = 0; u < count; ++u) {
      const struct vk_color_blend_attachment_state *rt = &cb->attachments[u];
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      blend_opts->rt[u].format = data->fs.output_formats[location];
      /* A8 is an RGBA8 word on chip: blend keeps alpha, not channel 0. */
      if (blend_opts->rt[u].format == PIPE_FORMAT_A8_UNORM)
         blend_opts->rt[u].format = PIPE_FORMAT_R8G8B8A8_UNORM;

      if (cb->logic_op_enable) {
         /* No blending, but we get the colour mask below */
      } else if (!rt->blend_enable) {
         const nir_lower_blend_channel replace = {
            .func = PIPE_BLEND_ADD,
            .src_factor = PIPE_BLENDFACTOR_ONE,
            .dst_factor = PIPE_BLENDFACTOR_ZERO,
         };

         blend_opts->rt[u].rgb = replace;
         blend_opts->rt[u].alpha = replace;
      } else if (rt->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
         blend_opts->rt[u].advanced_blend = true;
         blend_opts->rt[u].blend_mode =
            vk_advanced_blend_op_to_pipe(rt->color_blend_op);
         blend_opts->rt[u].src_premultiplied = rt->src_premultiplied;
         blend_opts->rt[u].dst_premultiplied = rt->dst_premultiplied;
         blend_opts->rt[u].overlap = vk_blend_overlap_to_pipe(rt->blend_overlap);
      } else {
         blend_opts->rt[u].rgb.func = vk_blend_op_to_pipe(rt->color_blend_op);
         blend_opts->rt[u].rgb.src_factor =
            vk_blend_factor_to_pipe(rt->src_color_blend_factor);
         blend_opts->rt[u].rgb.dst_factor =
            vk_blend_factor_to_pipe(rt->dst_color_blend_factor);

         blend_opts->rt[u].alpha.func = vk_blend_op_to_pipe(rt->alpha_blend_op);
         blend_opts->rt[u].alpha.src_factor =
            vk_blend_factor_to_pipe(rt->src_alpha_blend_factor);
         blend_opts->rt[u].alpha.dst_factor =
            vk_blend_factor_to_pipe(rt->dst_alpha_blend_factor);
      }

      blend_opts->rt[u].colormask = rt->write_mask;
   }
}

/* A colour output with no channel enabled leaves its attachment alone. */
static void pvr_drop_fs_masked_outputs(const pco_data *data,
                                       nir_shader *nir,
                                       const struct vk_color_blend_state *cb)
{
   bool dropped = false;

   if (!cb)
      return;

   nir_foreach_shader_out_variable (var, nir) {
      const unsigned u = var->data.location - FRAG_RESULT_DATA0;

      if (var->data.location < FRAG_RESULT_DATA0 ||
          u >= cb->attachment_count || cb->attachments[u].write_mask ||
          var->data.location == data->fs.z_replicate ||
          data->fs.output_formats[var->data.location] == PIPE_FORMAT_NONE)
         continue;

      var->data.mode = nir_var_shader_temp;
      dropped = true;
   }

   if (!dropped)
      return;

   nir_fixup_deref_modes(nir);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
}

/* The tile's output registers are emitted whether the shader wrote them or
 * not: an attachment it leaves alone gets an output the compiler writes back
 * from the tile.
 */
static void pvr_init_fs_unwritten_outputs(pco_data *data,
                                          nir_shader *nir,
                                          bool hides_tile_buffers)
{
   for (unsigned u = 0; u < PVR_MAX_COLOR_ATTACHMENTS; ++u) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      enum pipe_format format = data->fs.output_formats[location];
      if (format == PIPE_FORMAT_NONE || location == data->fs.z_replicate ||
          nir_find_variable_with_location(nir, nir_var_shader_out, location))
         continue;

      /* A tile buffer keeps what the shader leaves alone and needs no
       * write-back, but the fragments under this one must still be shaded.
       */
      if (data->fs.output_tile_buffers & BITFIELD_BIT(u)) {
         if (!hides_tile_buffers)
            data->fs.unwritten_tile_buffers |= BITFIELD_BIT(u);
         continue;
      }

      enum glsl_base_type base = util_format_is_pure_uint(format) ? GLSL_TYPE_UINT
                                 : util_format_is_pure_sint(format) ? GLSL_TYPE_INT
                                                                    : GLSL_TYPE_FLOAT;
      nir_variable *var = nir_variable_create(nir,
                                              nir_var_shader_out,
                                              glsl_vector_type(base, 4),
                                              "unwritten");
      var->data.location = location;
      data->fs.unwritten_outputs |= BITFIELD_BIT(u);
   }
}

static void pvr_setup_fs_input_attachments(
   pco_data *data,
   nir_shader *nir,
   const struct pvr_render_subpass *const subpass,
   const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   pco_fs_data *fs = &data->fs;
   /* Inputs past the on-chip table are read from their images. */
   const unsigned input_count =
      MIN2(subpass->input_count, ARRAY_SIZE(fs->ia_formats));
   for (unsigned u = 0; u < input_count; ++u) {
      unsigned idx = subpass->input_attachments[u].attachment_idx;
      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      bool onchip = hw_subpass->input_access[u].type !=
                    PVR_RENDERPASS_HWSETUP_INPUT_ACCESS_OFFCHIP;
      if (!onchip)
         continue;

      unsigned mrt_idx = hw_subpass->input_access[u].on_chip_rt;
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[mrt_idx];

      bool tile_buffer = fs->ia_tile_buffers & BITFIELD_BIT(u);

      fs->ias_onchip[u] = (pco_range){
         .start = tile_buffer ? mrt_resource->mem.tile_buffer
                              : mrt_resource->reg.output_reg,
         .count =
            DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)),
      };

      if (tile_buffer)
         fs->ias_onchip[u].offset = mrt_resource->mem.offset_dw;
   }
}

static void pvr_setup_fs_input_attachments_mrt(pco_data *data,
                                               nir_shader *nir,
                                               struct usc_mrt_setup *setup)
{
   pco_fs_data *fs = &data->fs;
   for (unsigned u = 0; u < setup->num_render_targets; ++u) {
      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];

      bool tile_buffer = fs->ia_tile_buffers & BITFIELD_BIT(u);

      fs->ias_onchip[u] = (pco_range){
         .start = tile_buffer ? mrt_resource->mem.tile_buffer
                              : mrt_resource->reg.output_reg,
         .count =
            DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)),
      };

      if (tile_buffer)
         fs->ias_onchip[u].offset = mrt_resource->mem.offset_dw;
   }
}

static void pvr_setup_fs_blend(pco_data *data)
{
   unsigned num_blend_consts = util_bitcount(data->fs.blend_consts_needed);
   if (!num_blend_consts)
      return;

   data->fs.blend_consts = (pco_range){
      .start = data->common.shareds,
      .count = num_blend_consts,
   };

   data->common.shareds += num_blend_consts;
}

static void pvr_init_fs_tile_buffers(pco_data *data)
{
   if (!data->fs.num_tile_buffers)
      return;

   unsigned tile_buffer_addr_dwords =
      data->fs.num_tile_buffers * (sizeof(uint64_t) / sizeof(uint32_t));

   data->fs.tile_buffers = (pco_range){
      .count = tile_buffer_addr_dwords,
      .stride = sizeof(uint64_t) / sizeof(uint32_t),
   };
}

static void pvr_setup_fs_tile_buffers(pco_data *data)
{
   if (!data->fs.tile_buffers.count)
      return;

   data->fs.tile_buffers.start = data->common.shareds;
   data->common.shareds += data->fs.tile_buffers.count;
}

static void pvr_setup_fs_sample_locations(pco_data *data)
{
   if (!data->fs.uses.sample_locations)
      return;

   data->fs.sample_locations.start = data->common.shareds;
   data->fs.sample_locations.count = 4; /* TODO */
   data->common.shareds += data->fs.sample_locations.count;
}

static void pvr_alloc_cs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value vtxin_sys_vals[] = {
      SYSTEM_VALUE_LOCAL_INVOCATION_INDEX,
   };

   gl_system_value coeff_sys_vals[] = {
      SYSTEM_VALUE_WORKGROUP_ID,
      SYSTEM_VALUE_NUM_WORKGROUPS,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(vtxin_sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, vtxin_sys_vals[u])) {
         nir_intrinsic_op op =
            nir_intrinsic_from_system_value(vtxin_sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         allocate_val(data->common.sys_vals,
                      &data->common.vtxins,
                      vtxin_sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, vtxin_sys_vals[u]);
      }
   }

   for (unsigned u = 0; u < ARRAY_SIZE(coeff_sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, coeff_sys_vals[u])) {
         nir_intrinsic_op op =
            nir_intrinsic_from_system_value(coeff_sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         if (dwords > 1 && data->common.coeffs & 1)
            ++data->common.coeffs;

         allocate_val(data->common.sys_vals,
                      &data->common.coeffs,
                      coeff_sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, coeff_sys_vals[u]);
      }
   }

   check_unused_sysvals(system_values_read);
   assert(BITSET_IS_EMPTY(system_values_read));
}

static void pvr_alloc_cs_shmem(pco_data *data, nir_shader *nir)
{
   assert(!nir->info.cs.has_variable_shared_mem);

   data->cs.zero_shmem = nir->info.zero_initialize_shared_memory;
   data->cs.shmem.count = nir->info.shared_size;

   if (data->cs.global_shmem) {
      /* Reserve space for the shared memory buffer base address. */
      data->cs.shmem.start = data->common.shareds;
      data->common.shareds += 2;
   } else {
      /* Reserve space in coefficients for use as shared memory. */
      data->cs.shmem.start = data->common.coeffs;

      /* DWORD granularity; a partial last dword still needs its register. */
      data->cs.shmem.count = DIV_ROUND_UP(data->cs.shmem.count, 4);
      data->common.coeffs += data->cs.shmem.count;
   }
}

static void pvr_init_descriptors(pco_data *data,
                                 nir_shader *nir,
                                 struct vk_pipeline_layout *layout)
{
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      if (!layout->set_layouts[desc_set])
         continue;

      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];

      /* If the descriptor set isn't for this stage, skip it. */
      if (!(BITFIELD_BIT(data->common.api_stage) & set_layout->stage_flags))
         continue;

      desc_set_data->binding_count = set_layout->binding_count;
      desc_set_data->bindings =
         rzalloc_array_size(NULL,
                            sizeof(*desc_set_data->bindings),
                            set_layout->binding_count);

      for (unsigned binding = 0; binding < set_layout->binding_count;
           ++binding) {
         const struct pvr_descriptor_set_layout_binding *layout_binding =
            &set_layout->bindings[binding];
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];

         binding_data->is_img_smp = layout_binding->type ==
                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

         binding_data->is_inline_ubo = layout_binding->type ==
                                       VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;

         binding_data->ycbcr_planes = layout_binding->plane_count;
      }
   }
}

static void pvr_setup_descriptors(pco_data *data,
                                  nir_shader *nir,
                                  struct vk_pipeline_layout *layout)
{
   mesa_shader_stage stage = data->common.api_stage;

   data->common.shareds = ALIGN_POT(data->common.shareds, 4);

   /* Directly addressed data first: operands above sh255 need an index
    * register, so the descriptor sets, read through one anyway, go last.
    */
   if (data->common.push_consts.used > 0) {
      unsigned count = data->common.push_consts.used;

      if (count == ~0U) {
         count = 0;
         for (unsigned u = 0; u < layout->push_range_count; ++u) {
            VkPushConstantRange *range = &layout->push_ranges[u];
            if (!(mesa_to_vk_shader_stage(stage) & range->stageFlags))
               continue;

            count = MAX2(count, range->offset + range->size);
         }

         assert(!(count % 4));
         count = count / 4;

         /* Driver data past the application's ranges is loaded by constant
          * offset.
          */
         count = MAX2(count, data->common.push_consts.const_used);
      }

      data->common.push_consts.range = (pco_range){
         .start = data->common.shareds,
         .count = count,
      };

      data->common.shareds += count;
   }

   ASSERTED unsigned promoted_dwords = 0;
   for (unsigned u = 0; u < data->common.promoted_ubos.count; ++u) {
      pco_promoted_ubo *ubo = &data->common.promoted_ubos.ubos[u];

      if (!ubo->count)
         continue;

      ubo->start = data->common.shareds;
      data->common.shareds += ubo->count;
      promoted_dwords += ubo->count;
   }
   assert(promoted_dwords <= PCO_MAX_PROMOTED_UBO_DWORDS);

   if (data->common.lod_consts.range.count > 0) {
      data->common.lod_consts.range.start = data->common.shareds;
      data->common.shareds += data->common.lod_consts.range.count;
   }

   /* Immediates directly after: only as far as an operand reaches without
    * an index register.
    */
   if (data->common.imm_consts.range.count > 0) {
      unsigned room = data->common.shareds < 256 ? 256 - data->common.shareds
                                                 : 0;

      data->common.imm_consts.placed = true;
      data->common.imm_consts.range.start = data->common.shareds;
      data->common.imm_consts.range.count =
         MIN2(data->common.imm_consts.range.count, room);
      data->common.shareds += data->common.imm_consts.range.count;
   }

   if (data->common.uses.point_sampler) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4);
      /* Two states: the plain one, then one with the LOD pinned at zero. */
      data->common.point_sampler = (pco_range){
         .start = data->common.shareds,
         .count = 2 * ROGUE_NUM_TEXSTATE_DWORDS,
         .stride = ROGUE_NUM_TEXSTATE_DWORDS,
      };

      data->common.shareds += 2 * ROGUE_NUM_TEXSTATE_DWORDS;
   }

   if (data->common.uses.ia_sampler) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4);
      data->common.ia_sampler = (pco_range){
         .start = data->common.shareds,
         .count = ROGUE_NUM_TEXSTATE_DWORDS,
      };

      data->common.shareds += ROGUE_NUM_TEXSTATE_DWORDS;
   }

   if (true || data->common.spilled_temps) {
      data->common.spill_info = (pco_range){
         .start = data->common.shareds,
         .count = 3,
      };

      data->common.shareds += 3;
   }

   if (data->common.scratch) {
      data->common.scratch_info = (pco_range){
         .start = data->common.shareds,
         .count = 3,
      };

      data->common.shareds += 3;
   }

   /* Allocate shareds for the dynamic descriptors. */
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      if (!layout->set_layouts[desc_set])
         continue;

      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      const unsigned desc_set_dynamic_size_dw =
         (set_layout->dynamic_buffer_count *
          sizeof(struct pvr_buffer_descriptor)) /
         sizeof(uint32_t);
      pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];
      pco_range *desc_set_dynamic_range = &desc_set_data->dynamic_range;

      if (!desc_set_dynamic_size_dw)
         continue;

      /* If the descriptor set isn't for this stage or is unused, skip it. */
      if (!(BITFIELD_BIT(stage) & set_layout->stage_flags)) {
         assert(!desc_set_data->used);
         continue;
      }

      if (!desc_set_data->used)
         continue;

      desc_set_dynamic_range->start = data->common.shareds;
      desc_set_dynamic_range->count = desc_set_dynamic_size_dw;
      data->common.shareds += desc_set_dynamic_size_dw;

      for (unsigned binding = 0; binding < set_layout->binding_count;
           ++binding) {
         const struct pvr_descriptor_set_layout_binding *layout_binding =
            &set_layout->bindings[binding];
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];

         /* Skip non-dynamic bindings. */
         if (layout_binding->dynamic_buffer_idx == ~0)
            continue;

         binding_data->range = (pco_range){
            .start = desc_set_dynamic_range->start +
                     ((layout_binding->dynamic_buffer_idx *
                       sizeof(struct pvr_buffer_descriptor)) /
                      sizeof(uint32_t)),
            .count =
               (layout_binding->stride * layout_binding->descriptor_count) /
               sizeof(uint32_t),
            .stride = layout_binding->stride / sizeof(uint32_t),
         };
      }
   }

   data->common.shareds = ALIGN_POT(data->common.shareds, 4);

   /* Allocate shareds for the descriptors. */
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      if (!layout->set_layouts[desc_set])
         continue;

      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      const unsigned desc_set_size_dw = set_layout->size / sizeof(uint32_t);
      pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];
      pco_range *desc_set_range = &desc_set_data->range;

      assert(!(set_layout->size % sizeof(uint32_t)));

      /* If the descriptor set isn't for this stage or is unused, skip it. */
      if (!(BITFIELD_BIT(stage) & set_layout->stage_flags)) {
         assert(!desc_set_data->used);
         continue;
      }

      if (!desc_set_data->used)
         continue;

      desc_set_range->start = data->common.shareds;
      desc_set_range->count = desc_set_size_dw;
      data->common.shareds += desc_set_size_dw;

      for (unsigned binding = 0; binding < set_layout->binding_count;
           ++binding) {
         const struct pvr_descriptor_set_layout_binding *layout_binding =
            &set_layout->bindings[binding];
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];

         /* Skip dynamic buffer bindings. */
         if (layout_binding->offset == ~0)
            continue;

         /* Shaders index a YCbCr binding's planes as elements. */
         binding_data->range = (pco_range){
            .start = desc_set_range->start +
                     (layout_binding->offset / sizeof(uint32_t)),
            .count =
               (layout_binding->stride * layout_binding->descriptor_count) /
               sizeof(uint32_t),
            .stride = layout_binding->stride /
                      MAX2(layout_binding->plane_count, 1) / sizeof(uint32_t),
         };
      }
   }
}

static void
pvr_preprocess_shader_data(pco_data *data,
                           nir_shader *nir,
                           const void *pCreateInfo,
                           struct vk_pipeline_layout *layout,
                           const struct vk_graphics_pipeline_state *state,
                           struct usc_mrt_setup *mrt_setup)
{
   const VkGraphicsPipelineCreateInfo *pGraphicsCreateInfo = pCreateInfo;

   for (unsigned s = 0; s < layout->set_count; ++s) {
      struct vk_descriptor_set_layout *set_layout = layout->set_layouts[s];
      if (set_layout && vk_to_pvr_descriptor_set_layout(set_layout)->flags &
                           VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT)
         data->common.descriptor_buffer = true;
   }

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX: {
      const VkPipelineVertexInputStateCreateInfo *const vertex_input_state =
         pGraphicsCreateInfo->pVertexInputState;

      /* A tessellation evaluation shader has no vertex input. */
      if (data->common.api_stage == MESA_SHADER_VERTEX)
         pvr_init_vs_attribs(data, vertex_input_state);
      break;
   }

   case MESA_SHADER_FRAGMENT: {
      if (pGraphicsCreateInfo->renderPass) {
         VK_FROM_HANDLE(pvr_render_pass, pass, pGraphicsCreateInfo->renderPass);
         const struct pvr_render_subpass *const subpass =
            &pass->subpasses[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hw_map *subpass_map =
            &pass->hw_setup->subpass_map[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hwsetup_subpass *hw_subpass =
            &pass->hw_setup->renders[subpass_map->render]
                .subpasses[subpass_map->subpass];

         pvr_init_fs_outputs(data, pass, subpass, hw_subpass);
         pvr_init_fs_input_attachments(data, pass, subpass, hw_subpass);
      } else {
         pvr_init_fs_outputs_mrt(data, state->rp, mrt_setup);
         pvr_init_fs_input_attachments_mrt(data, state->rp, mrt_setup);
      }

      pvr_init_fs_blend(data, state->cb);
      pvr_drop_fs_masked_outputs(data, nir, state->cb);
      /* At 8 samples an ordered pass over tile buffers locks the fragment
       * data master up: such a draw stays opaque and may hide writes to them.
       */
      pvr_init_fs_unwritten_outputs(
         data,
         nir,
         state->ms &&
            !BITSET_TEST(state->dynamic,
                         MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) &&
            state->ms->rasterization_samples == VK_SAMPLE_COUNT_8_BIT);
      pvr_init_fs_tile_buffers(data);

      data->fs.uses.alpha_to_coverage = false;
      data->fs.uses.partial_sample_mask = false;
      data->fs.uses.multisampled = false;
      data->fs.uses.alpha_to_one = false;
      if (state->ms) {
         data->fs.uses.alpha_to_one =
            BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE) ||
            state->ms->alpha_to_one_enable;
         data->fs.uses.multisampled =
            BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
            state->ms->rasterization_samples > VK_SAMPLE_COUNT_1_BIT;
         data->fs.uses.alpha_to_coverage = state->ms->alpha_to_coverage_enable;
         data->fs.uses.partial_sample_mask =
            BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK) ||
            (state->ms->sample_mask & 0xffff) != 0xffff;
      }

      if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES) ||
          (state->cb && state->cb->color_write_enables !=
                           BITFIELD_MASK(MESA_VK_MAX_COLOR_ATTACHMENTS))) {
         data->fs.meta_present.color_write_enable = true;
      }

      if (state->ms)
         nir->info.fs.uses_sample_shading |= state->ms->sample_shading_enable;

      /* TODO: push consts, dynamic state, etc. */
      break;
   }

   case MESA_SHADER_COMPUTE: {
      break;
   }

   default:
      UNREACHABLE("");
   }

   pvr_init_descriptors(data, nir, layout);

   /* TODO: common things, like large constants being put into shareds. */
}

static void pvr_postprocess_shader_data(pco_data *data,
                                        nir_shader *nir,
                                        const void *pCreateInfo,
                                        struct vk_pipeline_layout *layout,
                                        struct usc_mrt_setup *mrt_setup)
{
   const VkGraphicsPipelineCreateInfo *pGraphicsCreateInfo = pCreateInfo;

   if (data->common.uses.preamble) {
      data->common.preamble.start = data->common.shareds;
      data->common.shareds += data->common.preamble.count;
   }

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX: {
      pvr_alloc_vs_sysvals(data, nir);
      pvr_alloc_vs_attribs(data, nir);
      pvr_alloc_vs_varyings(data, nir);
      break;
   }

   case MESA_SHADER_FRAGMENT: {
      pvr_alloc_fs_sysvals(data, nir);
      pvr_alloc_fs_varyings(data, nir);

      if (pGraphicsCreateInfo->renderPass) {
         VK_FROM_HANDLE(pvr_render_pass, pass, pGraphicsCreateInfo->renderPass);
         const struct pvr_render_subpass *const subpass =
            &pass->subpasses[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hw_map *subpass_map =
            &pass->hw_setup->subpass_map[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hwsetup_subpass *hw_subpass =
            &pass->hw_setup->renders[subpass_map->render]
                .subpasses[subpass_map->subpass];
         pvr_setup_fs_outputs(data, nir, subpass, hw_subpass);
         pvr_setup_fs_input_attachments(data, nir, subpass, hw_subpass);
      } else {
         pvr_setup_fs_outputs_mrt(data, nir, mrt_setup);
         pvr_setup_fs_input_attachments_mrt(data, nir, mrt_setup);
      }

      pvr_setup_fs_blend(data);
      pvr_setup_fs_tile_buffers(data);
      pvr_setup_fs_sample_locations(data);

      /* TODO: push consts, blend consts, dynamic state, etc. */
      break;
   }

   case MESA_SHADER_COMPUTE: {
      pvr_alloc_cs_sysvals(data, nir);
      pvr_alloc_cs_shmem(data, nir);
      break;
   }

   default:
      UNREACHABLE("");
   }

   pvr_setup_descriptors(data, nir, layout);

   /* TODO: common things, like large constants being put into shareds. */
}

/* The shader blend of custom border colours on compressed formats is only
 * needed where such a sampler can exist.
 */
static bool pvr_pipeline_no_border_blend(const struct pvr_device *device,
                                         const void *pCreateInfo)
{
   const VkBaseInStructure *base = pCreateInfo;

   if (!device->vk.enabled_features.customBorderColors)
      return true;

   for (const VkBaseInStructure *ext = base->pNext; ext; ext = ext->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_PIPELINE_HINTS_PVR)
         return ((const VkPipelineHintsPVR *)ext)->noCompressedCustomBorder;
   }

   return false;
}

/* The colour attachment written at a location; slots past the attachment
 * count keep their identity entries, so only real attachments match.
 */
static unsigned pvr_cal_attachment(const struct vk_graphics_pipeline_state *state,
                                   unsigned loc)
{
   unsigned count = MESA_VK_MAX_COLOR_ATTACHMENTS;
   if (state->rp &&
       state->rp->color_attachment_count != MESA_VK_COLOR_ATTACHMENT_COUNT_UNKNOWN)
      count = MIN2(state->rp->color_attachment_count, count);

   for (unsigned j = 0; j < count; j++) {
      if (state->cal->color_map[j] == loc)
         return j;
   }

   return ~0u;
}

static bool pvr_remap_tile_image_location(nir_builder *b,
                                          nir_intrinsic_instr *intr,
                                          void *data)
{
   const struct vk_graphics_pipeline_state *state = data;

   if (intr->intrinsic != nir_intrinsic_load_tile_image)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < FRAG_RESULT_DATA0)
      return false;

   unsigned att = pvr_cal_attachment(state, sem.location - FRAG_RESULT_DATA0);
   if (att == ~0u)
      return false;

   sem.location = FRAG_RESULT_DATA0 + att;
   nir_intrinsic_set_io_semantics(intr, sem);
   return true;
}

/* Dynamic rendering addresses colour outputs and on-chip input attachments
 * by colour attachment; the rest of the input attachments use descriptors.
 */
static void
pvr_fs_remap_local_read(nir_shader *nir,
                        const struct vk_graphics_pipeline_state *state)
{
   const struct vk_color_attachment_location_state *cal = state->cal;
   const struct vk_input_attachment_location_state *ial = state->ial;
   bool dead = false;

   if (cal && !vk_color_attachment_location_state_is_identity(cal)) {
      NIR_PASS(_, nir, nir_lower_io_array_vars_to_elements_no_indirects, true);
      NIR_PASS(_,
               nir,
               nir_shader_intrinsics_pass,
               pvr_remap_tile_image_location,
               nir_metadata_all,
               (void *)state);

      nir_foreach_shader_out_variable_safe (var, nir) {
         if (var->data.location < FRAG_RESULT_DATA0)
            continue;

         unsigned att =
            pvr_cal_attachment(state, var->data.location - FRAG_RESULT_DATA0);

         if (att == ~0u) {
            var->data.mode = nir_var_shader_temp;
            dead = true;
         } else {
            var->data.location = FRAG_RESULT_DATA0 + att;
         }
      }
   }

   if (ial) {
      unsigned count = ial->color_attachment_count ==
                             MESA_VK_COLOR_ATTACHMENT_COUNT_UNKNOWN
                          ? ARRAY_SIZE(ial->color_map)
                          : ial->color_attachment_count;

      nir_foreach_variable_with_modes (var, nir, nir_var_image | nir_var_uniform) {
         const struct glsl_type *type = glsl_without_array(var->type);
         if (!glsl_type_is_image(type) ||
             (glsl_get_sampler_dim(type) != GLSL_SAMPLER_DIM_SUBPASS &&
              glsl_get_sampler_dim(type) != GLSL_SAMPLER_DIM_SUBPASS_MS))
            continue;

         unsigned idx = var->data.index;
         unsigned att = NIR_VARIABLE_NO_INDEX;
         if (idx != NIR_VARIABLE_NO_INDEX && idx != ial->depth_att &&
             idx != ial->stencil_att && !glsl_type_is_array(var->type)) {
            for (unsigned j = 0; j < count; j++) {
               if (ial->color_map[j] == idx) {
                  att = j;
                  break;
               }
            }
         }
         var->data.index = att;
      }
   }

   if (dead) {
      nir_fixup_deref_modes(nir);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_temp, NULL);
   }
}

static void pvr_early_init_shader_data(pco_data *data,
                                       nir_shader *nir,
                                       const void *pCreateInfo,
                                       struct pvr_device *const device)
{
   const VkGraphicsPipelineCreateInfo *pGraphicsCreateInfo = pCreateInfo;
   const VkBaseInStructure *base = pCreateInfo;
   const void *stage_pNext = NULL;

   if (base->sType == VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO) {
      const VkComputePipelineCreateInfo *info = pCreateInfo;
      stage_pNext = info->stage.pNext;
   } else {
      for (uint32_t u = 0; u < pGraphicsCreateInfo->stageCount; ++u) {
         const VkPipelineShaderStageCreateInfo *stage =
            &pGraphicsCreateInfo->pStages[u];
         if (vk_to_mesa_shader_stage(stage->stage) == nir->info.stage)
            stage_pNext = stage->pNext;
      }
   }

   /* Robustness is per pipeline (VK_EXT_pipeline_robustness). */
   struct vk_pipeline_robustness_state rs;
   vk_pipeline_robustness_state_fill(&device->vk.robustness_state,
                                     &rs,
                                     base->pNext,
                                     stage_pNext);

   data->common.robust_buffer_access =
      rs.storage_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
      rs.uniform_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
   data->common.robust_ubo2 =
      rs.uniform_buffers ==
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
   data->common.robust_ssbo2 =
      rs.storage_buffers ==
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
   data->common.robust_image_access =
      rs.images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
   data->common.robust_image2 =
      rs.images == VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2_EXT;
   data->common.robust_vertex_input =
      rs.vertex_inputs != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;

   data->common.null_descriptor = device->vk.enabled_features.nullDescriptor;
   data->common.null_ubo_zero_page = true;

   data->common.image_2d_view_of_3d =
      device->vk.enabled_features.image2DViewOf3D;
   data->common.sampler_2d_view_of_3d =
      device->vk.enabled_features.sampler2DViewOf3D;

   data->common.image_sliced_view_of_3d =
      device->vk.enabled_features.imageSlicedViewOf3D;
   data->common.no_border_blend =
      pvr_pipeline_no_border_blend(device, pCreateInfo);
   data->common.nonseamless_cube =
      device->vk.enabled_features.nonSeamlessCubeMap;

   data->common.api_stage = nir->info.stage;

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_FRAGMENT: {
      VK_FROM_HANDLE(pvr_render_pass, pass, pGraphicsCreateInfo->renderPass);
      if (pass) {
         data->common.multiview = pass->multiview_enabled;
      } else {
         const VkPipelineRenderingCreateInfo *ri =
            vk_find_struct_const(pGraphicsCreateInfo->pNext,
                                 PIPELINE_RENDERING_CREATE_INFO);
         if (ri)
            data->common.multiview = !!ri->viewMask;
         else
            data->common.multiview = false;
      }

      /* Without a view mask the view index is 0, whatever the stage
       * feeding the fragment shader holds.
       */
      bool reads_view_index = false;
      nir_foreach_variable_with_modes (var, nir, nir_var_system_value)
         reads_view_index |= var->data.location == SYSTEM_VALUE_VIEW_INDEX;

      if (!data->common.multiview && reads_view_index) {
         NIR_PASS(_, nir, nir_lower_system_values);
         NIR_PASS(_,
                  nir,
                  nir_shader_intrinsics_pass,
                  pvr_lower_view_index_zero,
                  nir_metadata_control_flow,
                  NULL);
      }

      break;
   }

   case MESA_SHADER_TESS_CTRL:
   case MESA_SHADER_TESS_EVAL:
   case MESA_SHADER_COMPUTE:
      break;

   default:
      UNREACHABLE("Unsupported stage.");
   }
}

static void pvr_xfb_sort_outputs(const nir_xfb_info *const xfb_info,
                                 uint32_t *const indices)
{
   for (uint32_t i = 0; i < xfb_info->output_count; i++)
      indices[i] = i;

   for (uint32_t i = 1; i < xfb_info->output_count; i++) {
      const uint32_t key = indices[i];
      const nir_xfb_output_info *const key_out = &xfb_info->outputs[key];
      uint32_t j = i;

      while (j > 0) {
         const nir_xfb_output_info *const prev =
            &xfb_info->outputs[indices[j - 1]];

         if (prev->buffer < key_out->buffer ||
             (prev->buffer == key_out->buffer &&
              prev->offset <= key_out->offset)) {
            break;
         }

         indices[j] = indices[j - 1];
         j--;
      }

      indices[j] = key;
   }
}

static bool
pvr_xfb_output_is_contiguous(const nir_xfb_info *const xfb_info,
                             const struct pvr_xfb_varying *const run,
                             const nir_xfb_output_info *const output,
                             uint32_t out_reg_start)
{
   const uint32_t out_reg_count = util_bitcount(output->component_mask);

   /* Must target the same capture buffer. */
   if (run->xfb_buffer != output->buffer)
      return false;

   /* Must be the next vertex register. */
   if (run->register_start + run->register_count != out_reg_start)
      return false;

   /* Must be the next dword in the capture buffer. */
   if (run->xfb_offset + PVR_DW_TO_BYTES(run->register_count) != output->offset)
      return false;

   /* Must share the stride the varying was started with. */
   if (run->xfb_stride != xfb_info->buffers[run->xfb_buffer].stride)
      return false;

   /* The combined varying must still fit within the buffer stride. */
   if (run->register_count + out_reg_count > run->xfb_stride / sizeof(uint32_t))
      return false;

   return true;
}

static uint32_t
pvr_xfb_build_varyings(const struct pvr_graphics_pipeline *const gfx_pipeline,
                       const nir_xfb_info *const xfb_info,
                       const uint32_t *const indices,
                       struct pvr_xfb_varying *const varyings)
{
   const nir_xfb_output_info *const first = &xfb_info->outputs[indices[0]];
   const pco_range *const vs_varyings = gfx_pipeline->vs_data.vs.varyings;
   struct pvr_xfb_varying run;
   uint32_t varying_count = 0;

   assert(first->location < ARRAY_SIZE(gfx_pipeline->vs_data.vs.varyings));

   run = (struct pvr_xfb_varying){
      .register_start =
         vs_varyings[first->location].start + first->component_offset,
      .register_count = util_bitcount(first->component_mask),
      .xfb_buffer = first->buffer,
      .xfb_offset = first->offset,
      .xfb_stride = xfb_info->buffers[first->buffer].stride,
   };

   for (uint32_t i = 1; i < xfb_info->output_count; i++) {
      const nir_xfb_output_info *const out = &xfb_info->outputs[indices[i]];
      uint32_t out_reg_start;

      assert(out->location < ARRAY_SIZE(gfx_pipeline->vs_data.vs.varyings));

      out_reg_start = vs_varyings[out->location].start + out->component_offset;

      if (pvr_xfb_output_is_contiguous(xfb_info, &run, out, out_reg_start)) {
         run.register_count += util_bitcount(out->component_mask);
         continue;
      }

      varyings[varying_count++] = run;

      run = (struct pvr_xfb_varying){
         .register_start = out_reg_start,
         .register_count = util_bitcount(out->component_mask),
         .xfb_buffer = out->buffer,
         .xfb_offset = out->offset,
         .xfb_stride = xfb_info->buffers[out->buffer].stride,
      };
   }

   varyings[varying_count++] = run;

   return varying_count;
}

static void pvr_xfb_group_varyings(struct pvr_xfb_shader_state *xfb_state,
                                   uint32_t varying_count)
{
   uint32_t group_count = 0;

   uint32_t i = 0;
   while (i < varying_count) {
      uint32_t cur_buf = xfb_state->varyings[i].xfb_buffer;

      /* Count varyings in this buffer group. */
      uint32_t group_size = 0;
      while (i < varying_count &&
             xfb_state->varyings[i].xfb_buffer == cur_buf) {
         group_size++;
         i++;
      }

      assert(group_count < ARRAY_SIZE(xfb_state->group_varying_count));
      xfb_state->group_varying_count[group_count] = group_size;
      group_count++;
   }

   xfb_state->buffer_group_count = group_count;
}

static VkResult pvr_pipeline_xfb_shader_state_init(
   struct pvr_device *device,
   struct pvr_graphics_pipeline *const gfx_pipeline,
   const VkAllocationCallbacks *const allocator)
{
   struct pvr_xfb_shader_state *const pipeline_xfb_state =
      &gfx_pipeline->shader_state.xfb_shader_state;
   const nir_xfb_info *const xfb_info = gfx_pipeline->vs_data.vs.xfb_info;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_xfb_shader_state new_state = { 0 };
   VkResult result;

   if (xfb_info) {
      assert(xfb_info->streams_written <= PVR_XFB_MAX_STREAMS);

      if (xfb_info->output_count) {
         uint32_t *sorted_indices;

         new_state.varyings =
            vk_alloc2(&device->vk.alloc,
                      allocator,
                      xfb_info->output_count * sizeof(*new_state.varyings),
                      8U,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!new_state.varyings)
            return VK_ERROR_OUT_OF_HOST_MEMORY;

         sorted_indices =
            vk_alloc2(&device->vk.alloc,
                      allocator,
                      xfb_info->output_count * sizeof(*sorted_indices),
                      8U,
                      VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
         if (!sorted_indices) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto err_free_xfb_state;
         }

         pvr_xfb_sort_outputs(xfb_info, sorted_indices);

         new_state.varying_count = pvr_xfb_build_varyings(gfx_pipeline,
                                                          xfb_info,
                                                          sorted_indices,
                                                          new_state.varyings);

         vk_free2(&device->vk.alloc, allocator, sorted_indices);
      }

      for (uint32_t i = 0; i < ARRAY_SIZE(new_state.buffer_strides); i++) {
         if (xfb_info->buffers_written & BITFIELD_BIT(i))
            new_state.buffer_strides[i] = xfb_info->buffers[i].stride;
      }

      pvr_xfb_group_varyings(&new_state, new_state.varying_count);

      result = pvr_bo_suballoc(&device->suballoc_general,
                               sizeof(new_state.buffer_strides),
                               cache_line_size,
                               true,
                               &new_state.counter_buffer_offsets);
      if (result != VK_SUCCESS)
         goto err_free_xfb_state;
   }

   result = pvr_bo_suballoc(&device->suballoc_general,
                            sizeof(VkDrawIndirectCommand),
                            cache_line_size,
                            true,
                            &new_state.indirect_byte_count);
   if (result != VK_SUCCESS)
      goto err_free_xfb_state;

   *pipeline_xfb_state = new_state;

   return VK_SUCCESS;

err_free_xfb_state:
   pvr_bo_suballoc_free(new_state.indirect_byte_count);
   pvr_bo_suballoc_free(new_state.counter_buffer_offsets);
   vk_free2(&device->vk.alloc, allocator, new_state.varyings);

   return result;
}

/******************************************************************************
   Emulated tessellation
 ******************************************************************************/

static unsigned pvr_tess_type_size(const struct glsl_type *type,
                                   UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static void pvr_tess_lower_io(nir_shader *nir, nir_variable_mode modes)
{
   NIR_PASS(_, nir, nir_lower_var_copies);

   /* nir_lower_io takes a compact (clip/cull) array index as a component
    * only when it is constant.
    */
   struct set *compact = _mesa_pointer_set_create(NULL);
   nir_foreach_variable_with_modes (var, nir, modes) {
      if (var->data.compact)
         _mesa_set_add(compact, var);
   }
   if (compact->entries)
      NIR_PASS(_, nir, nir_lower_indirect_var_derefs_to_if_else_trees, compact);
   _mesa_set_destroy(compact, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   if (modes & nir_var_shader_in)
      nir_assign_io_var_locations(nir, nir_var_shader_in);

   if (modes & nir_var_shader_out)
      nir_assign_io_var_locations(nir, nir_var_shader_out);

   NIR_PASS(_,
            nir,
            nir_lower_io,
            modes,
            pvr_tess_type_size,
            nir_lower_io_lower_64bit_to_32);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

static void pvr_tess_remove_io_vars(nir_shader *nir, nir_variable_mode modes)
{
   nir_foreach_variable_with_modes_safe (var, nir, modes)
      exec_node_remove(&var->node);
}

static void pvr_tess_to_compute(nir_shader *nir, unsigned workgroup_size)
{
   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.workgroup_size[0] = workgroup_size;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   nir->info.workgroup_size_variable = false;
   nir->xfb_info = NULL;
}

static void pvr_tess_merge_info(struct pvr_tess_info *info,
                                const struct shader_info *nir_info)
{
   if (nir_info->tess._primitive_mode != TESS_PRIMITIVE_UNSPECIFIED)
      info->mode = nir_info->tess._primitive_mode;

   if (nir_info->tess.spacing != TESS_SPACING_UNSPECIFIED)
      info->spacing = nir_info->tess.spacing;

   info->ccw |= nir_info->tess.ccw;
   info->points |= nir_info->tess.point_mode;
}

/* What poly's passthrough geometry shader needs from the vertex shader. */
struct pvr_passthrough_src {
   /* Holds clones of the vertex shader's output variables. */
   nir_shader *templates;
   struct poly_passthrough_gs_key *key;
   enum mesa_prim prim;
};

/* The last vertex stage need not write gl_Position, but the passthrough GS
 * that replays it for transform feedback draws what it reads; garbage there
 * locks up the TA. The value is undefined, so give it a harmless one.
 */
static bool pvr_nir_default_position(nir_shader *nir)
{
   if (nir->info.outputs_written & VARYING_BIT_POS)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_store_output(&b,
                    nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0),
                    .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = (nir_io_semantics){
                       .location = VARYING_SLOT_POS,
                       .num_slots = 1,
                    });

   nir->info.outputs_written |= VARYING_BIT_POS;
   return nir_progress(true, impl, nir_metadata_control_flow);
}

/* The vertex shader fetches its own attributes and writes its outputs to
 * memory for the next stage.
 */
static void pvr_tess_lower_vs(struct pvr_graphics_pipeline *gfx_pipeline,
                              nir_shader *nir,
                              pco_data *data,
                              const VkPipelineVertexInputStateCreateInfo *vi_info,
                              const struct vk_vertex_input_state *vi,
                              struct pvr_passthrough_src *src,
                              void *mem_ctx)
{
   struct pvr_tess_attrib attribs[PVR_TESS_MAX_ATTRIBS] = { 0 };

   /* Outputs go to memory, so nothing may read them back. */
   NIR_PASS(_,
            nir,
            nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir),
            nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   if (src) {
      src->templates =
         nir_shader_create(mem_ctx, MESA_SHADER_VERTEX, nir->options);

      nir_foreach_shader_out_variable (var, nir) {
         nir_shader_add_variable(src->templates,
                                 nir_variable_clone(var, src->templates));
      }
   }

   pvr_tess_lower_io(nir, nir_var_shader_in | nir_var_shader_out);

   NIR_PASS(_, nir, pvr_nir_default_position);
   if (src)
      src->key = pvr_nir_passthrough_gs_key(mem_ctx, nir, src->prim);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, pvr_nir_lower_instance_index);

   pvr_init_vs_attribs(data, vi_info);
   NIR_PASS(_, nir, pco_nir_pvi, &data->vs);

   u_foreach_bit (a, vi->attributes_valid) {
      const struct vk_vertex_attribute_state *attr = &vi->attributes[a];
      const struct vk_vertex_binding_state *binding =
         &vi->bindings[attr->binding];

      attribs[a] = (struct pvr_tess_attrib){
         .present = true,
         .per_instance = binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE,
         .binding = attr->binding,
         .divisor = binding->divisor,
         .offset = attr->offset,
         .size = vk_format_get_blocksize(attr->format),
      };
   }

   NIR_PASS(_, nir, pvr_nir_pull_vertex_attribs, attribs);
   pvr_tess_remove_io_vars(nir, nir_var_shader_in);

   NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
   gfx_pipeline->tess.vs_outputs = nir->info.outputs_written;
   gfx_pipeline->gs.producer_outputs = nir->info.outputs_written;
   pvr_tess_remove_io_vars(nir, nir_var_shader_out);

   NIR_PASS(_, nir, pvr_nir_lower_vertex_id_zero_base);
   pvr_tess_to_compute(nir, PVR_TESS_VS_WG_SIZE);
   NIR_PASS(_, nir, poly_nir_lower_sw_vs);
   pvr_nir_guard_sw_vs(nir);
   NIR_PASS(_,
            nir,
            pvr_nir_lower_tess_sysvals,
            gfx_pipeline->tess.vs_outputs,
            false,
            false);

   /* The union held vertex data until now. */
   memset(&data->cs, 0, sizeof(data->cs));
}

/* True if nothing between load and store in their block may write memory. */
static bool pvr_no_write_between(nir_instr *load, nir_instr *store)
{
   if (load->block != store->block)
      return false;

   for (nir_instr *instr = nir_instr_next(load); instr != store;
        instr = nir_instr_next(instr)) {
      if (!instr)
         return false;

      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_deref &&
          !(nir_intrinsic_infos[intr->intrinsic].flags &
            NIR_INTRINSIC_CAN_ELIMINATE)) {
         return false;
      }
   }

   return true;
}

/* spirv_to_nir writes one output component by storing back the whole vector
 * it loaded; invocations share output memory, so store only what changed.
 */
static bool pvr_tcs_store_changed_comps(nir_builder *b,
                                        nir_intrinsic_instr *store,
                                        UNUSED void *data)
{
   if (store->intrinsic != nir_intrinsic_store_deref)
      return false;

   nir_deref_instr *dst = nir_src_as_deref(store->src[0]);
   if (!nir_deref_mode_is(dst, nir_var_shader_out))
      return false;

   unsigned mask = nir_intrinsic_write_mask(store);
   unsigned keep = mask;

   u_foreach_bit (c, mask) {
      nir_scalar s = nir_scalar_resolved(store->src[1].ssa, c);
      if (s.comp != c || !nir_scalar_is_intrinsic(s) ||
          nir_scalar_intrinsic_op(s) != nir_intrinsic_load_deref) {
         continue;
      }

      nir_intrinsic_instr *load = nir_def_as_intrinsic(s.def);
      nir_deref_instr *src = nir_src_as_deref(load->src[0]);
      if ((nir_compare_derefs(src, dst) & nir_derefs_equal_bit) &&
          pvr_no_write_between(&load->instr, &store->instr)) {
         keep &= ~BITFIELD_BIT(c);
      }
   }

   if (keep == mask)
      return false;

   if (!keep) {
      nir_instr_remove(&store->instr);
      return true;
   }

   /* Rebuild the value from the stored channels so the load can go. */
   nir_def *val = store->src[1].ssa;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   b->cursor = nir_before_instr(&store->instr);
   for (unsigned c = 0; c < val->num_components; c++) {
      comps[c] = keep & BITFIELD_BIT(c)
                    ? nir_mov_scalar(b, nir_scalar_resolved(val, c))
                    : nir_undef(b, 1, val->bit_size);
   }

   nir_src_rewrite(&store->src[1], nir_vec(b, comps, val->num_components));
   nir_intrinsic_set_write_mask(store, keep);
   return true;
}

/* A posted store is not ordered before another instance's load; reading
 * it back from the storing instance waits until it has landed.
 */
static bool pvr_tcs_flush_output_store(nir_builder *b,
                                       nir_intrinsic_instr *intr,
                                       UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_global)
      return false;

   unsigned first = ffs(nir_intrinsic_write_mask(intr)) - 1;
   unsigned offset = first * intr->src[0].ssa->bit_size / 8;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *addr = nir_iadd_imm(b, intr->src[1].ssa, offset);
   nir_dma_flush_pco(b, nir_unpack_64_2x32(b, addr));
   return true;
}

static void pvr_tess_lower_tcs(struct pvr_graphics_pipeline *gfx_pipeline,
                               nir_shader *nir)
{
   NIR_PASS(_,
            nir,
            nir_shader_intrinsics_pass,
            pvr_tcs_store_changed_comps,
            nir_metadata_control_flow,
            NULL);
   NIR_PASS(_, nir, nir_opt_dce);

   pvr_tess_lower_io(nir, nir_var_shader_in | nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_system_values);

   pvr_tess_merge_info(&gfx_pipeline->tess.info, &nir->info);

   /* The patch's invocations share one task, so pco drops their barrier. */
   const bool reads_outputs =
      nir->info.outputs_read || nir->info.patch_outputs_read;

   NIR_PASS(_, nir, poly_nir_lower_tcs, false);

   if (reads_outputs) {
      NIR_PASS(_,
               nir,
               nir_shader_intrinsics_pass,
               pvr_tcs_flush_output_store,
               nir_metadata_control_flow,
               NULL);
   }

   gfx_pipeline->tess.tcs_output_patch_size = nir->info.tess.tcs_vertices_out;
   gfx_pipeline->tess.tcs_per_vertex_outputs = poly_tcs_per_vertex_outputs(nir);
   gfx_pipeline->tess.tcs_nr_patch_outputs =
      util_last_bit(nir->info.patch_outputs_written);
   gfx_pipeline->tess.tcs_output_stride = poly_tcs_output_stride(nir);

   pvr_tess_remove_io_vars(nir, nir_var_shader_in | nir_var_shader_out);
   pvr_tess_to_compute(nir, gfx_pipeline->tess.tcs_output_patch_size);
   NIR_PASS(_,
            nir,
            pvr_nir_lower_tess_sysvals,
            gfx_pipeline->tess.vs_outputs,
            false,
            false);
}

/* The evaluation shader is the hardware vertex shader, or ahead of a
 * geometry stage a compute shader writing its outputs to memory; src is
 * filled when that geometry stage is poly's passthrough.
 */
static void pvr_tess_lower_tes(struct pvr_graphics_pipeline *gfx_pipeline,
                               nir_shader *nir,
                               bool to_compute,
                               struct pvr_passthrough_src *src,
                               void *mem_ctx)
{
   pvr_tess_merge_info(&gfx_pipeline->tess.info, &nir->info);

   const struct pvr_tess_info *info = &gfx_pipeline->tess.info;

   /* The modes may be declared in the control shader only; the evaluation
    * shader's lowering reads its own.
    */
   nir->info.tess._primitive_mode = info->mode;
   nir->info.tess.spacing = info->spacing;
   nir->info.tess.ccw = info->ccw;
   nir->info.tess.point_mode = info->points;
   if (info->points)
      gfx_pipeline->tess.prim = MESA_PRIM_POINTS;
   else if (info->mode == TESS_PRIMITIVE_ISOLINES)
      gfx_pipeline->tess.prim = MESA_PRIM_LINES;
   else
      gfx_pipeline->tess.prim = MESA_PRIM_TRIANGLES;

   if (to_compute) {
      /* Outputs go to memory, so nothing may read them back. */
      NIR_PASS(_,
               nir,
               nir_lower_io_vars_to_temporaries,
               nir_shader_get_entrypoint(nir),
               nir_var_shader_out);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);

      if (src) {
         src->templates =
            nir_shader_create(mem_ctx, MESA_SHADER_VERTEX, nir->options);
         nir_foreach_shader_out_variable (var, nir) {
            nir_shader_add_variable(src->templates,
                                    nir_variable_clone(var, src->templates));
         }
         src->prim = gfx_pipeline->tess.prim;
      }

      pvr_tess_lower_io(nir, nir_var_shader_in | nir_var_shader_out);
      if (src) {
         NIR_PASS(_, nir, pvr_nir_default_position);
         src->key = pvr_nir_passthrough_gs_key(mem_ctx, nir, src->prim);
      }
   } else {
      pvr_tess_lower_io(nir, nir_var_shader_in);
   }

   NIR_PASS(_,
            nir,
            nir_lower_patch_vertices,
            gfx_pipeline->tess.tcs_output_patch_size,
            NULL);
   NIR_PASS(_, nir, nir_lower_system_values);

   NIR_PASS(_, nir, poly_nir_lower_tes, !to_compute);

   if (to_compute) {
      NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
      gfx_pipeline->gs.producer_outputs = nir->info.outputs_written;
      pvr_tess_remove_io_vars(nir, nir_var_shader_in | nir_var_shader_out);
      pvr_tess_to_compute(nir, PVR_TESS_VS_WG_SIZE);
      pvr_nir_guard_sw_vs(nir);
   } else {
      pvr_tess_remove_io_vars(nir, nir_var_shader_in);
   }

   NIR_PASS(_,
            nir,
            pvr_nir_lower_tess_sysvals,
            gfx_pipeline->tess.vs_outputs,
            false,
            false);
}

/* Slots past the API stages: poly's geometry shader run as compute, and
 * its count shader.
 */
#define PVR_SLOT_GS_MAIN MESA_SHADER_STAGES
#define PVR_SLOT_GS_COUNT (MESA_SHADER_STAGES + 1)
#define PVR_SLOTS (MESA_SHADER_STAGES + 2)

/* Shader data without the descriptor binding arrays: only compilation reads
 * them, and the compile-time copies are freed once it is done.
 */
static size_t pvr_pco_data_xfb_size(const pco_data *data)
{
   return data->common.has_xfb_info
             ? nir_xfb_info_size(data->vs.xfb_info->output_count)
             : 0;
}

/* Every holder of shader data owns its own xfb info. */
static void pvr_pco_data_copy(pco_data *dst, const pco_data *src)
{
   memcpy(dst, src, sizeof(*dst));

   for (unsigned u = 0; u < ARRAY_SIZE(dst->common.desc_sets); ++u)
      dst->common.desc_sets[u].bindings = NULL;

   if (src->common.has_xfb_info) {
      dst->vs.xfb_info =
         ralloc_memdup(NULL, src->vs.xfb_info, pvr_pco_data_xfb_size(src));
   }
}

static void pvr_pco_data_fini(pco_data *data)
{
   if (data->common.has_xfb_info)
      ralloc_free(data->vs.xfb_info);
}

static bool pvr_pco_data_equal(const pco_data *a, const pco_data *b)
{
   pco_data ta = *a, tb = *b;

   if (a->common.has_xfb_info != b->common.has_xfb_info)
      return false;

   if (a->common.has_xfb_info) {
      if (pvr_pco_data_xfb_size(a) != pvr_pco_data_xfb_size(b) ||
          memcmp(a->vs.xfb_info, b->vs.xfb_info, pvr_pco_data_xfb_size(a)))
         return false;
      ta.vs.xfb_info = tb.vs.xfb_info = NULL;
   }

   return !memcmp(&ta, &tb, sizeof(ta));
}

/* A compiled graphics pipeline in a pipeline cache: every slot's binary and
 * shader data, and what compilation derived for instantiation and draws.
 */
struct pvr_pcache_slot {
   void *binary;
   uint32_t size;
   pco_data data;
};

/* What compilation writes into the pipeline's tess and gs blocks; the rest
 * of those blocks are compute pipelines built at instantiation.
 */
struct pvr_pcache_derived {
   uint64_t tess_vs_outputs;
   uint64_t tess_tcs_per_vertex_outputs;
   uint64_t gs_producer_outputs;
   struct pvr_tess_info tess_info;
   uint32_t tess_tcs_output_patch_size;
   uint32_t tess_tcs_nr_patch_outputs;
   uint32_t tess_tcs_output_stride;
   uint32_t tess_prim;
   uint32_t gs_count_words;
   uint32_t gs_shape;
   uint32_t gs_rast_prim;
   uint32_t gs_max_indices;
   bool tess_enabled;
   bool gs_enabled;
   bool gs_api;
   bool gs_plain_prim;
   bool gs_prefix_sum;
   uint8_t gs_topology[64];
};

struct pvr_pcache_obj {
   struct vk_pipeline_cache_object base;
   blake3_hash key;

   /* Only the slots the pipeline uses are allocated. */
   struct pvr_pcache_slot *slots[PVR_SLOTS];

   /* What the fragment coefficient program reads from the shader. */
   uint64_t fs_inputs_read;
   uint8_t fs_interp[MAX_VARYING];
   bool fs_passthrough;

   struct pvr_pcache_derived derived;
};

static void pvr_pcache_derived_save(struct pvr_pcache_derived *d,
                                    const struct pvr_graphics_pipeline *gfx)
{
   memset(d, 0, sizeof(*d));
   d->tess_vs_outputs = gfx->tess.vs_outputs;
   d->tess_tcs_per_vertex_outputs = gfx->tess.tcs_per_vertex_outputs;
   d->gs_producer_outputs = gfx->gs.producer_outputs;
   d->tess_info = gfx->tess.info;
   d->tess_tcs_output_patch_size = gfx->tess.tcs_output_patch_size;
   d->tess_tcs_nr_patch_outputs = gfx->tess.tcs_nr_patch_outputs;
   d->tess_tcs_output_stride = gfx->tess.tcs_output_stride;
   d->tess_prim = gfx->tess.prim;
   d->gs_count_words = gfx->gs.count_words;
   d->gs_shape = gfx->gs.shape;
   d->gs_rast_prim = gfx->gs.rast_prim;
   d->gs_max_indices = gfx->gs.max_indices;
   d->tess_enabled = gfx->tess.enabled;
   d->gs_enabled = gfx->gs.enabled;
   d->gs_api = gfx->gs.api;
   d->gs_plain_prim = gfx->gs.plain_prim;
   d->gs_prefix_sum = gfx->gs.prefix_sum;
   memcpy(d->gs_topology, gfx->gs.topology, sizeof(d->gs_topology));
}

static void pvr_pcache_derived_restore(struct pvr_graphics_pipeline *gfx,
                                       const struct pvr_pcache_derived *d)
{
   gfx->tess.vs_outputs = d->tess_vs_outputs;
   gfx->tess.tcs_per_vertex_outputs = d->tess_tcs_per_vertex_outputs;
   gfx->gs.producer_outputs = d->gs_producer_outputs;
   gfx->tess.info = d->tess_info;
   gfx->tess.tcs_output_patch_size = d->tess_tcs_output_patch_size;
   gfx->tess.tcs_nr_patch_outputs = d->tess_tcs_nr_patch_outputs;
   gfx->tess.tcs_output_stride = d->tess_tcs_output_stride;
   gfx->tess.prim = d->tess_prim;
   gfx->gs.count_words = d->gs_count_words;
   gfx->gs.shape = d->gs_shape;
   gfx->gs.rast_prim = d->gs_rast_prim;
   gfx->gs.max_indices = d->gs_max_indices;
   gfx->tess.enabled = d->tess_enabled;
   gfx->gs.enabled = d->gs_enabled;
   gfx->gs.api = d->gs_api;
   gfx->gs.plain_prim = d->gs_plain_prim;
   gfx->gs.prefix_sum = d->gs_prefix_sum;
   memcpy(gfx->gs.topology, d->gs_topology, sizeof(d->gs_topology));
}

static void pvr_pcache_obj_destroy(struct vk_device *vk_device,
                                   struct vk_pipeline_cache_object *object)
{
   struct pvr_pcache_obj *obj =
      container_of(object, struct pvr_pcache_obj, base);

   for (unsigned s = 0; s < PVR_SLOTS; ++s) {
      if (obj->slots[s]) {
         free(obj->slots[s]->binary);
         pvr_pco_data_fini(&obj->slots[s]->data);
      }
      free(obj->slots[s]);
   }

   vk_pipeline_cache_object_finish(&obj->base);
   vk_free(&vk_device->alloc, obj);
}

static struct pvr_pcache_obj *pvr_pcache_obj_create(struct pvr_device *device,
                                                    const blake3_hash key);

/* Raw structs are safe to store: the cache UUID includes the driver's build
 * id, so data only ever comes back to the binary that wrote it.
 */
#define PVR_PCACHE_VERSION 4

/* Shader data is mostly zeros, and Android's blob cache takes at most 64 KiB
 * per entry: store it as (zero run, literal run, literal bytes) pairs.
 */
static void pvr_blob_write_sparse(struct blob *blob, const void *data, size_t size)
{
   const uint8_t *bytes = data;
   size_t i = 0;

   while (i < size) {
      size_t zeros = 0, literal = 0;
      while (i + zeros < size && !bytes[i + zeros] && zeros < UINT16_MAX)
         zeros++;
      while (i + zeros + literal < size && bytes[i + zeros + literal] &&
             literal < UINT16_MAX)
         literal++;

      blob_write_uint16(blob, zeros);
      blob_write_uint16(blob, literal);
      blob_write_bytes(blob, bytes + i + zeros, literal);
      i += zeros + literal;
   }
}

static void pvr_blob_read_sparse(struct blob_reader *blob, void *data, size_t size)
{
   uint8_t *bytes = data;
   size_t i = 0;

   memset(data, 0, size);
   while (i < size && !blob->overrun) {
      const size_t zeros = blob_read_uint16(blob);
      const size_t literal = blob_read_uint16(blob);
      if (i + zeros + literal > size) {
         blob->overrun = true;
         return;
      }

      blob_copy_bytes(blob, bytes + i + zeros, literal);
      i += zeros + literal;
   }
}

static bool pvr_pcache_obj_serialize(struct vk_pipeline_cache_object *object,
                                     struct blob *blob)
{
   const struct pvr_pcache_obj *obj =
      container_of(object, struct pvr_pcache_obj, base);

   blob_write_uint32(blob, PVR_PCACHE_VERSION);

   for (unsigned s = 0; s < PVR_SLOTS; ++s) {
      const struct pvr_pcache_slot *slot = obj->slots[s];

      blob_write_uint32(blob, slot ? slot->size : 0);
      if (!slot)
         continue;

      blob_write_bytes(blob, slot->binary, slot->size);
      pvr_blob_write_sparse(blob, &slot->data, sizeof(slot->data));
      blob_write_uint32(blob, pvr_pco_data_xfb_size(&slot->data));
      if (slot->data.common.has_xfb_info) {
         blob_write_bytes(blob,
                          slot->data.vs.xfb_info,
                          pvr_pco_data_xfb_size(&slot->data));
      }
   }

   blob_write_uint64(blob, obj->fs_inputs_read);
   blob_write_bytes(blob, obj->fs_interp, sizeof(obj->fs_interp));
   blob_write_uint8(blob, obj->fs_passthrough);
   pvr_blob_write_sparse(blob, &obj->derived, sizeof(obj->derived));

   if (PVR_IS_DEBUG_SET(PCACHE))
      mesa_logi("pvr pcache: stored %zu bytes", blob->size);

   return !blob->out_of_memory;
}

static struct vk_pipeline_cache_object *
pvr_pcache_obj_deserialize(struct vk_pipeline_cache *cache,
                           const void *key_data,
                           size_t key_size,
                           struct blob_reader *blob)
{
   struct pvr_device *device =
      container_of(cache->base.device, struct pvr_device, vk);

   if (key_size != sizeof(blake3_hash) ||
       blob_read_uint32(blob) != PVR_PCACHE_VERSION) {
      return NULL;
   }

   struct pvr_pcache_obj *obj = pvr_pcache_obj_create(device, key_data);
   if (!obj)
      return NULL;

   for (unsigned s = 0; s < PVR_SLOTS && !blob->overrun; ++s) {
      const uint32_t size = blob_read_uint32(blob);
      if (!size)
         continue;

      const void *binary = blob_read_bytes(blob, size);
      if (blob->overrun)
         break;

      struct pvr_pcache_slot *slot = calloc(1, sizeof(*slot));
      if (!slot)
         goto err_unref;
      obj->slots[s] = slot;

      slot->binary = malloc(size);
      if (!slot->binary)
         goto err_unref;

      slot->size = size;
      memcpy(slot->binary, binary, size);
      pvr_blob_read_sparse(blob, &slot->data, sizeof(slot->data));
      for (unsigned u = 0; u < ARRAY_SIZE(slot->data.common.desc_sets); ++u)
         slot->data.common.desc_sets[u].bindings = NULL;

      /* The stored pointer is stale: the xfb info follows the data. */
      const uint32_t xfb_size = blob_read_uint32(blob);
      if (slot->data.common.has_xfb_info) {
         slot->data.vs.xfb_info = NULL;
         const void *xfb = blob_read_bytes(blob, xfb_size);
         if (blob->overrun || !xfb_size) {
            slot->data.common.has_xfb_info = false;
            goto err_unref;
         }
         slot->data.vs.xfb_info = ralloc_memdup(NULL, xfb, xfb_size);
      }
   }

   obj->fs_inputs_read = blob_read_uint64(blob);
   blob_copy_bytes(blob, obj->fs_interp, sizeof(obj->fs_interp));
   obj->fs_passthrough = blob_read_uint8(blob);
   pvr_blob_read_sparse(blob, &obj->derived, sizeof(obj->derived));

   if (blob->overrun)
      goto err_unref;

   return &obj->base;

err_unref:
   vk_pipeline_cache_object_unref(&device->vk, &obj->base);
   return NULL;
}

static const struct vk_pipeline_cache_object_ops pvr_pcache_obj_ops = {
   .serialize = pvr_pcache_obj_serialize,
   .deserialize = pvr_pcache_obj_deserialize,
   .destroy = pvr_pcache_obj_destroy,
};

static struct pvr_pcache_obj *pvr_pcache_obj_create(struct pvr_device *device,
                                                    const blake3_hash key)
{
   struct pvr_pcache_obj *obj = vk_zalloc(&device->vk.alloc,
                                          sizeof(*obj),
                                          8,
                                          VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!obj)
      return NULL;

   memcpy(obj->key, key, sizeof(obj->key));
   vk_pipeline_cache_object_init(&device->vk,
                                 &obj->base,
                                 &pvr_pcache_obj_ops,
                                 obj->key,
                                 sizeof(obj->key));

   return obj;
}

static VkResult pvr_pcache_slot_set(struct pvr_pcache_slot **slot_out,
                                    pco_shader *pco)
{
   struct pvr_pcache_slot *slot = calloc(1, sizeof(*slot));
   if (!slot)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   *slot_out = slot;

   slot->size = pco_shader_binary_size(pco);
   slot->binary = malloc(slot->size);
   if (!slot->binary)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   memcpy(slot->binary, pco_shader_binary_data(pco), slot->size);
   pvr_pco_data_copy(&slot->data, pco_shader_data(pco));

   return VK_SUCCESS;
}

#define PVR_HASH(ctx, value) _mesa_blake3_update(ctx, &(value), sizeof(value))

/* Everything that reaches the shader compiler through the render pass. */
static void pvr_hash_render_pass(struct mesa_blake3 *ctx,
                                 const VkGraphicsPipelineCreateInfo *info,
                                 const struct vk_render_pass_state *rp)
{
   if (!info->renderPass && !rp)
      return;

   if (!info->renderPass) {
      PVR_HASH(ctx, rp->attachments);
      PVR_HASH(ctx, rp->color_attachment_count);
      for (unsigned u = 0; u < rp->color_attachment_count; ++u)
         PVR_HASH(ctx, rp->color_attachment_formats[u]);
      PVR_HASH(ctx, rp->depth_attachment_format);
      PVR_HASH(ctx, rp->stencil_attachment_format);
      return;
   }

   VK_FROM_HANDLE(pvr_render_pass, pass, info->renderPass);
   const struct pvr_render_subpass *subpass = &pass->subpasses[info->subpass];
   const struct pvr_renderpass_hw_map *map =
      &pass->hw_setup->subpass_map[info->subpass];
   const struct pvr_renderpass_hwsetup_subpass *hw =
      &pass->hw_setup->renders[map->render].subpasses[map->subpass];

   PVR_HASH(ctx, info->subpass);
   PVR_HASH(ctx, pass->multiview_enabled);

   PVR_HASH(ctx, subpass->color_count);
   for (unsigned u = 0; u < subpass->color_count; ++u) {
      const uint32_t idx = subpass->color_attachments[u];
      const VkFormat format = idx == VK_ATTACHMENT_UNUSED
                                 ? VK_FORMAT_UNDEFINED
                                 : pass->attachments[idx].vk_format;
      PVR_HASH(ctx, format);
   }

   PVR_HASH(ctx, subpass->input_count);
   for (unsigned u = 0; u < subpass->input_count; ++u) {
      const uint32_t idx = subpass->input_attachments[u].attachment_idx;
      const VkFormat format = idx == VK_ATTACHMENT_UNUSED
                                 ? VK_FORMAT_UNDEFINED
                                 : pass->attachments[idx].vk_format;
      PVR_HASH(ctx, format);
      PVR_HASH(ctx, hw->input_access[u].type);
      PVR_HASH(ctx, hw->input_access[u].on_chip_rt);
   }

   PVR_HASH(ctx, hw->z_replicate);
   PVR_HASH(ctx, hw->setup.num_render_targets);
   PVR_HASH(ctx, hw->setup.num_output_regs);
   PVR_HASH(ctx, hw->setup.num_tile_buffers);
   for (unsigned u = 0; u < hw->setup.num_render_targets; ++u) {
      const struct usc_mrt_resource *res = &hw->setup.mrt_resources[u];
      const uint32_t fields[] = {
         res->type,           res->intermediate_size,
         res->reg.output_reg, res->reg.offset,
      };
      _mesa_blake3_update(ctx, fields, sizeof(fields));
   }
}

/* Every input of shader compilation but the shader stages, never raw
 * structs whose padding may hold garbage.
 */
static void pvr_graphics_state_hash(struct mesa_blake3 *ctx_ptr,
                                    const struct pvr_device *device,
                                    const VkGraphicsPipelineCreateInfo *info,
                                    const struct pvr_graphics_pipeline *gfx,
                                    const struct vk_graphics_pipeline_state *state)
{
   const struct vk_pipeline_layout *layout = gfx->base.layout;
   struct mesa_blake3 ctx = *ctx_ptr;

   PVR_HASH(&ctx, layout->set_count);
   for (uint32_t s = 0; s < layout->set_count; s++) {
      static const blake3_hash none = { 0 };
      const struct vk_descriptor_set_layout *set = layout->set_layouts[s];
      _mesa_blake3_update(&ctx, set ? set->blake3 : none, sizeof(blake3_hash));
   }
   PVR_HASH(&ctx, layout->push_range_count);
   for (uint32_t r = 0; r < layout->push_range_count; r++)
      PVR_HASH(&ctx, layout->push_ranges[r]);

   const bool features[] = {
      device->vk.enabled_features.nullDescriptor,
      device->vk.enabled_features.image2DViewOf3D,
      device->vk.enabled_features.sampler2DViewOf3D,
      device->vk.enabled_features.transformFeedback,
      pvr_pipeline_no_border_blend(device, info),
      device->vk.enabled_features.nonSeamlessCubeMap,
   };
   _mesa_blake3_update(&ctx, features, sizeof(features));

   if (state->vi) {
      PVR_HASH(&ctx, state->vi->bindings_valid);
      u_foreach_bit (b, state->vi->bindings_valid) {
         PVR_HASH(&ctx, state->vi->bindings[b].input_rate);
         PVR_HASH(&ctx, state->vi->bindings[b].divisor);
      }
      PVR_HASH(&ctx, state->vi->attributes_valid);
      u_foreach_bit (a, state->vi->attributes_valid)
         PVR_HASH(&ctx, state->vi->attributes[a]);
   }

   if (info->pVertexInputState) {
      const VkPipelineVertexInputStateCreateInfo *vi = info->pVertexInputState;
      for (uint32_t a = 0; a < vi->vertexAttributeDescriptionCount; a++) {
         PVR_HASH(&ctx, vi->pVertexAttributeDescriptions[a].location);
         PVR_HASH(&ctx, vi->pVertexAttributeDescriptions[a].format);
      }
   }

   if (state->ia)
      PVR_HASH(&ctx, state->ia->primitive_topology);
   if (state->ts)
      PVR_HASH(&ctx, state->ts->patch_control_points);
   if (state->rs)
      PVR_HASH(&ctx, state->rs->provoking_vertex);
   if (state->vp)
      PVR_HASH(&ctx, state->vp->depth_clip_negative_one_to_one);
   if (state->ms) {
      PVR_HASH(&ctx, state->ms->alpha_to_coverage_enable);
      PVR_HASH(&ctx, state->ms->sample_shading_enable);
      PVR_HASH(&ctx, state->ms->sample_mask);
      PVR_HASH(&ctx, state->ms->rasterization_samples);
      PVR_HASH(&ctx, state->ms->alpha_to_one_enable);
   }

   if (state->cb) {
      const struct vk_color_blend_state *cb = state->cb;
      PVR_HASH(&ctx, cb->logic_op_enable);
      PVR_HASH(&ctx, cb->logic_op);
      PVR_HASH(&ctx, cb->attachment_count);
      PVR_HASH(&ctx, cb->color_write_enables);
      for (unsigned u = 0; u < cb->attachment_count; ++u) {
         const struct vk_color_blend_attachment_state *att = &cb->attachments[u];
         const uint32_t fields[] = {
            att->blend_enable,           att->src_color_blend_factor,
            att->dst_color_blend_factor, att->src_alpha_blend_factor,
            att->dst_alpha_blend_factor, att->write_mask,
            att->color_blend_op,         att->alpha_blend_op,
            att->src_premultiplied,      att->dst_premultiplied,
            att->blend_overlap,          att->clamp_results,
         };
         _mesa_blake3_update(&ctx, fields, sizeof(fields));
      }
   }

   _mesa_blake3_update(&ctx, state->dynamic, sizeof(state->dynamic));
   if (state->mv)
      PVR_HASH(&ctx, state->mv->view_mask);
   if (state->cal)
      PVR_HASH(&ctx, *state->cal);
   if (state->ial)
      PVR_HASH(&ctx, *state->ial);
   pvr_hash_render_pass(&ctx, info, state->rp);

   *ctx_ptr = ctx;
}

/* The only create flag that reaches the compiler. */
static VkPipelineCreateFlags2KHR
pvr_graphics_pipeline_key_flags(const struct pvr_graphics_pipeline *gfx)
{
   return gfx->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_VIEW_INDEX_FROM_DEVICE_INDEX_BIT_KHR;
}

/* The pipeline cache key: the stages, then the rest of the state. */
static void pvr_graphics_pipeline_key(const struct pvr_device *device,
                                      const VkGraphicsPipelineCreateInfo *info,
                                      const struct pvr_graphics_pipeline *gfx,
                                      const struct vk_graphics_pipeline_state *state,
                                      blake3_hash key)
{
   const VkPipelineCreateFlags2KHR flags = pvr_graphics_pipeline_key_flags(gfx);
   struct mesa_blake3 ctx;

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "pvr-gfx", 7);
   PVR_HASH(&ctx, flags);

   for (uint32_t i = 0; i < info->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *stage = &info->pStages[i];
      struct vk_pipeline_robustness_state rs;
      unsigned char stage_hash[BLAKE3_KEY_LEN];

      vk_pipeline_robustness_state_fill(&device->vk.robustness_state,
                                        &rs,
                                        info->pNext,
                                        stage->pNext);
      vk_pipeline_hash_shader_stage(flags, stage, &rs, stage_hash);
      _mesa_blake3_update(&ctx, stage_hash, sizeof(stage_hash));
   }

   pvr_graphics_state_hash(&ctx, device, info, gfx, state);
   _mesa_blake3_final(&ctx, key);
}

/* Per-slot compile cache. A slot's key is the state hash plus its NIR as it
 * reaches pco_preprocess_nir; slots linked through varyings (the hardware
 * vertex shader and the fragment shader) are cached together.
 */
struct pvr_scache_entry {
   blake3_hash key;
   uint64_t fs_inputs_read;
   uint8_t fs_interp[MAX_VARYING];
   pco_data data;
   uint32_t size;
   uint8_t binary[];
};

struct pvr_scache {
   bool enabled;
   blake3_hash base;
   blake3_hash key[PVR_SLOTS];
   bool hashed[PVR_SLOTS];
   bool group[PVR_SLOTS];
   bool deferred[PVR_SLOTS];
   bool done[PVR_SLOTS];
   /* PVR_SCACHE_VERIFY: what the cache held, compared after compiling. */
   struct pvr_pcache_slot *expect[PVR_SLOTS];
   uint64_t expect_fs_inputs_read;
   uint8_t expect_fs_interp[MAX_VARYING];
};

static uint32_t pvr_scache_key_hash(const void *key)
{
   uint32_t h;
   memcpy(&h, key, sizeof(h));
   return h;
}

static bool pvr_scache_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(blake3_hash));
}

static void pvr_scache_free_entry(struct hash_entry *entry)
{
   free(entry->data);
}

static void pvr_scache_init(struct pvr_scache *sc,
                            const struct pvr_device *device,
                            const VkGraphicsPipelineCreateInfo *info,
                            const struct pvr_graphics_pipeline *gfx,
                            const struct vk_graphics_pipeline_state *state)
{
   const VkPipelineCreateFlags capture =
      VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
      VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
   const VkPipelineCreateFlags2KHR flags = pvr_graphics_pipeline_key_flags(gfx);
   struct mesa_blake3 ctx;

   memset(sc, 0, sizeof(*sc));

   /* An application geometry shader links with the fragment shader after
    * preprocessing; its pipelines are not split.
    */
   sc->enabled = device->scache_max && !(info->flags & capture) &&
                 !(device->cache_disable & PVR_CACHE_DISABLE_PIPELINES) &&
                 !gfx->gs.api;
   if (!sc->enabled)
      return;

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "pvr-slot", 8);
   PVR_HASH(&ctx, flags);

   for (uint32_t i = 0; i < info->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *stage = &info->pStages[i];
      struct vk_pipeline_robustness_state rs;

      vk_pipeline_robustness_state_fill(&device->vk.robustness_state,
                                        &rs,
                                        info->pNext,
                                        stage->pNext);
      const uint32_t fields[] = {
         stage->stage,       rs.storage_buffers,
         rs.uniform_buffers, rs.vertex_inputs,
         rs.images,          rs.null_uniform_buffer_descriptor,
         rs.null_storage_buffer_descriptor,
      };
      _mesa_blake3_update(&ctx, fields, sizeof(fields));
   }

   pvr_graphics_state_hash(&ctx, device, info, gfx, state);
   _mesa_blake3_final(&ctx, sc->base);
}

static bool pvr_scache_hash_nir(struct pvr_scache *sc,
                                unsigned slot,
                                nir_shader *nir)
{
   struct mesa_blake3 ctx;
   struct blob blob;

   /* Lowering leaves dead derefs of removed I/O variables behind, which the
    * serializer cannot name.
    */
   nir_remove_dead_derefs(nir);

   blob_init(&blob);
   nir_serialize(&blob, nir, true);
   if (blob.out_of_memory) {
      blob_finish(&blob);
      return false;
   }

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, sc->base, sizeof(sc->base));
   PVR_HASH(&ctx, slot);
   _mesa_blake3_update(&ctx, blob.data, blob.size);
   _mesa_blake3_final(&ctx, sc->key[slot]);
   blob_finish(&blob);

   return true;
}

/* Copies a cached slot out; the cache may be cleared by another thread. */
static bool pvr_scache_get(struct pvr_device *device,
                           const blake3_hash key,
                           struct pvr_pcache_slot **slot_out,
                           uint64_t *fs_inputs_read,
                           uint8_t *fs_interp)
{
   struct pvr_pcache_slot *slot = NULL;
   bool found = false;

   simple_mtx_lock(&device->scache_mtx);
   struct hash_entry *he =
      device->scache ? _mesa_hash_table_search(device->scache, key) : NULL;
   if (he) {
      const struct pvr_scache_entry *e = he->data;

      slot = calloc(1, sizeof(*slot));
      if (slot)
         slot->binary = malloc(e->size);

      if (slot && slot->binary) {
         slot->size = e->size;
         memcpy(slot->binary, e->binary, e->size);
         pvr_pco_data_copy(&slot->data, &e->data);
         if (fs_inputs_read)
            *fs_inputs_read = e->fs_inputs_read;
         if (fs_interp)
            memcpy(fs_interp, e->fs_interp, sizeof(e->fs_interp));
         found = true;
      } else if (slot) {
         free(slot);
         slot = NULL;
      }
   }
   simple_mtx_unlock(&device->scache_mtx);

   *slot_out = slot;
   return found;
}

static void pvr_scache_put(struct pvr_device *device,
                           const blake3_hash key,
                           const struct pvr_pcache_slot *slot,
                           uint64_t fs_inputs_read,
                           const uint8_t *fs_interp)
{
   const size_t xfb_offset = ALIGN_POT(slot->size, 8);
   const size_t xfb_size = pvr_pco_data_xfb_size(&slot->data);
   struct pvr_scache_entry *e = malloc(sizeof(*e) + xfb_offset + xfb_size);
   if (!e)
      return;

   memcpy(e->key, key, sizeof(e->key));
   e->fs_inputs_read = fs_inputs_read;
   memcpy(e->fs_interp, fs_interp, sizeof(e->fs_interp));
   /* The entry is freed whole, so its xfb info lives inline. */
   memcpy(&e->data, &slot->data, sizeof(e->data));
   for (unsigned u = 0; u < ARRAY_SIZE(e->data.common.desc_sets); ++u)
      e->data.common.desc_sets[u].bindings = NULL;
   if (xfb_size) {
      e->data.vs.xfb_info = (nir_xfb_info *)(e->binary + xfb_offset);
      memcpy(e->data.vs.xfb_info, slot->data.vs.xfb_info, xfb_size);
   }
   e->size = slot->size;
   memcpy(e->binary, slot->binary, slot->size);

   simple_mtx_lock(&device->scache_mtx);
   if (!device->scache) {
      device->scache = _mesa_hash_table_create(NULL,
                                               pvr_scache_key_hash,
                                               pvr_scache_key_equal);
   } else if (device->scache->entries >= device->scache_max) {
      _mesa_hash_table_clear(device->scache, pvr_scache_free_entry);
   }

   if (device->scache && !_mesa_hash_table_search(device->scache, e->key)) {
      _mesa_hash_table_insert(device->scache, e->key, e);
      e = NULL;
   }
   simple_mtx_unlock(&device->scache_mtx);

   free(e);
}

static void pvr_scache_slot_free(struct pvr_pcache_slot **slot)
{
   if (*slot) {
      free((*slot)->binary);
      pvr_pco_data_fini(&(*slot)->data);
   }
   free(*slot);
   *slot = NULL;
}

/* Runs pco_preprocess_nir for a slot unless the cache has it; a linked
 * slot is deferred until its whole group is known.
 */
static void pvr_slot_preprocess(struct pvr_device *device,
                                struct pvr_scache *sc,
                                struct pvr_pcache_obj *obj,
                                unsigned slot,
                                bool group,
                                pco_ctx *pco_ctx,
                                nir_shader *nir,
                                pco_data *data)
{
   if (sc && sc->enabled) {
      sc->group[slot] = group;
      sc->hashed[slot] = pvr_scache_hash_nir(sc, slot, nir);

      if (group && sc->hashed[slot]) {
         sc->deferred[slot] = true;
         return;
      }

      if (sc->hashed[slot]) {
         if (device->scache_verify) {
            pvr_scache_get(device, sc->key[slot], &sc->expect[slot], NULL, NULL);
         } else if (pvr_scache_get(device,
                                   sc->key[slot],
                                   &obj->slots[slot],
                                   NULL,
                                   NULL)) {
            sc->done[slot] = true;
            return;
         }
      }
   }

   pco_preprocess_nir(pco_ctx, nir, data);
}

/* Looks the linked group up as a whole; on a miss its slots are
 * preprocessed, in slot order, as they would have been.
 */
static void pvr_scache_resolve_group(struct pvr_device *device,
                                     struct pvr_scache *sc,
                                     struct pvr_pcache_obj *obj,
                                     pco_ctx *pco_ctx,
                                     nir_shader **nir_shaders,
                                     pco_data *shader_data)
{
   bool all_hashed = true, any = false;
   struct mesa_blake3 ctx;
   blake3_hash group_key;
   uint32_t members = 0;

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "pvr-group", 9);
   for (unsigned s = 0; s < PVR_SLOTS; s++) {
      if (!sc->group[s])
         continue;

      any = true;
      members |= BITFIELD_BIT(s);
      all_hashed &= sc->hashed[s];
      _mesa_blake3_update(&ctx, sc->key[s], sizeof(sc->key[s]));
   }
   PVR_HASH(&ctx, members);
   _mesa_blake3_final(&ctx, group_key);

   if (!any)
      return;

   if (all_hashed) {
      for (unsigned s = 0; s < PVR_SLOTS; s++) {
         if (!sc->group[s])
            continue;

         _mesa_blake3_init(&ctx);
         _mesa_blake3_update(&ctx, group_key, sizeof(group_key));
         PVR_HASH(&ctx, s);
         _mesa_blake3_final(&ctx, sc->key[s]);
      }

      bool hit = true;
      for (unsigned s = 0; s < PVR_SLOTS && hit; s++) {
         if (!sc->group[s])
            continue;

         struct pvr_pcache_slot **dst =
            device->scache_verify ? &sc->expect[s] : &obj->slots[s];
         const bool fs = s == MESA_SHADER_FRAGMENT;
         hit = pvr_scache_get(device,
                              sc->key[s],
                              dst,
                              fs ? (device->scache_verify
                                       ? &sc->expect_fs_inputs_read
                                       : &obj->fs_inputs_read)
                                 : NULL,
                              fs ? (device->scache_verify ? sc->expect_fs_interp
                                                          : obj->fs_interp)
                                 : NULL);
      }

      if (hit && !device->scache_verify) {
         for (unsigned s = 0; s < PVR_SLOTS; s++) {
            if (sc->group[s])
               sc->done[s] = true;
         }
         return;
      }

      if (!hit) {
         for (unsigned s = 0; s < PVR_SLOTS; s++) {
            if (sc->group[s])
               pvr_scache_slot_free(device->scache_verify ? &sc->expect[s]
                                                          : &obj->slots[s]);
         }
      }
   } else {
      for (unsigned s = 0; s < PVR_SLOTS; s++)
         sc->hashed[s] &= !sc->group[s];
   }

   for (unsigned s = 0; s < PVR_SLOTS; s++) {
      if (sc->deferred[s])
         pco_preprocess_nir(pco_ctx, nir_shaders[s], &shader_data[s]);
   }
}

/* Stores what this build compiled; in verify mode, compares it first. */
static void pvr_scache_store(struct pvr_device *device,
                             struct pvr_scache *sc,
                             struct pvr_pcache_obj *obj)
{
   for (unsigned s = 0; s < PVR_SLOTS; s++) {
      if (!sc->hashed[s] || sc->done[s] || !obj->slots[s])
         continue;

      const bool fs = s == MESA_SHADER_FRAGMENT;
      const struct pvr_pcache_slot *a = obj->slots[s], *b = sc->expect[s];
      if (b) {
         const bool same =
            a->size == b->size && !memcmp(a->binary, b->binary, a->size) &&
            pvr_pco_data_equal(&a->data, &b->data) &&
            (!fs || (obj->fs_inputs_read == sc->expect_fs_inputs_read &&
                     !memcmp(obj->fs_interp,
                             sc->expect_fs_interp,
                             sizeof(obj->fs_interp))));
         mesa_logi("pvr scache verify: slot %u %s", s, same ? "same" : "DIFFERENT");
         pvr_scache_slot_free(&sc->expect[s]);
         continue;
      }

      pvr_scache_put(device,
                     sc->key[s],
                     a,
                     fs ? obj->fs_inputs_read : 0,
                     obj->fs_interp);
   }

   for (unsigned s = 0; s < PVR_SLOTS; s++)
      pvr_scache_slot_free(&sc->expect[s]);
}

/* poly's geometry shader lowering by the hash of its input: the shaders it
 * produces, serialized, and its info.
 */
struct pvr_gscache_entry {
   blake3_hash key;
   struct poly_gs_info info;
   uint32_t sizes[4];
   uint8_t data[];
};

static void pvr_gscache_key(nir_shader *gs, blake3_hash key)
{
   struct mesa_blake3 ctx;
   struct blob blob;

   blob_init(&blob);
   nir_serialize(&blob, gs, false);
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "pvr-gslow", 9);
   PVR_HASH(&ctx, blob.out_of_memory);
   _mesa_blake3_update(&ctx, blob.data, blob.size);
   _mesa_blake3_final(&ctx, key);
   blob_finish(&blob);
}

/* shaders: gs, gs_count, gs_copy, pre_gs, each optional. */
static bool pvr_gscache_get(struct pvr_device *device,
                            const blake3_hash key,
                            void *mem_ctx,
                            nir_shader **shaders,
                            struct poly_gs_info *info)
{
   bool found = false;

   simple_mtx_lock(&device->scache_mtx);
   struct hash_entry *he =
      device->gscache ? _mesa_hash_table_search(device->gscache, key) : NULL;
   if (he) {
      const struct pvr_gscache_entry *e = he->data;
      const uint8_t *data = e->data;

      found = true;
      for (unsigned i = 0; i < 4; i++) {
         shaders[i] = NULL;
         if (!e->sizes[i])
            continue;

         struct blob_reader reader;
         blob_reader_init(&reader, data, e->sizes[i]);
         shaders[i] = nir_deserialize(mem_ctx, pco_nir_options(), &reader);
         found &= shaders[i] && !reader.overrun;
         data += e->sizes[i];
      }
      *info = e->info;
   }
   simple_mtx_unlock(&device->scache_mtx);

   return found;
}

static void pvr_gscache_put(struct pvr_device *device,
                            const blake3_hash key,
                            nir_shader *const *shaders,
                            const struct poly_gs_info *info)
{
   struct blob blobs[4];
   size_t total = 0;
   bool ok = true;

   for (unsigned i = 0; i < 4; i++) {
      blob_init(&blobs[i]);
      if (shaders[i])
         nir_serialize(&blobs[i], shaders[i], false);
      ok &= !blobs[i].out_of_memory;
      total += blobs[i].size;
   }

   struct pvr_gscache_entry *e = ok ? malloc(sizeof(*e) + total) : NULL;
   if (e) {
      uint8_t *data = e->data;

      memcpy(e->key, key, sizeof(e->key));
      e->info = *info;
      for (unsigned i = 0; i < 4; i++) {
         e->sizes[i] = blobs[i].size;
         memcpy(data, blobs[i].data, blobs[i].size);
         data += blobs[i].size;
      }
   }

   for (unsigned i = 0; i < 4; i++)
      blob_finish(&blobs[i]);

   if (!e)
      return;

   simple_mtx_lock(&device->scache_mtx);
   if (!device->gscache) {
      device->gscache = _mesa_hash_table_create(NULL,
                                                pvr_scache_key_hash,
                                                pvr_scache_key_equal);
   } else if (device->gscache->entries >= device->scache_max / 4) {
      _mesa_hash_table_clear(device->gscache, pvr_scache_free_entry);
   }

   if (device->gscache && !_mesa_hash_table_search(device->gscache, e->key)) {
      _mesa_hash_table_insert(device->gscache, e->key, e);
      e = NULL;
   }
   simple_mtx_unlock(&device->scache_mtx);

   free(e);
}

/* Splits a geometry shader, lowered for poly, into the rasterization shader
 * (the hardware vertex shader), pre_gs, and the compute shaders that write
 * indices and counts; templates hold its output variables.
 */
static bool pvr_lower_rasterization_stream(nir_builder *b,
                                           nir_intrinsic_instr *intr,
                                           void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_rasterization_stream)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_imm_intN_t(b, (uintptr_t)data, intr->def.bit_size));
   return true;
}

static void pvr_gs_finish(struct pvr_graphics_pipeline *gfx_pipeline,
                          pco_ctx *pco_ctx,
                          nir_shader *gs,
                          nir_shader *templates,
                          const struct vk_graphics_pipeline_state *state,
                          const VkGraphicsPipelineCreateInfo *pCreateInfo,
                          struct pvr_device *device,
                          nir_shader **nir_shaders,
                          pco_data *shader_data,
                          struct pvr_scache *sc,
                          struct pvr_pcache_obj *obj,
                          void *mem_ctx)
{
   nir_shader *gs_count = NULL, *gs_copy = NULL, *pre_gs = NULL;
   struct poly_gs_info info;
   blake3_hash gs_key;
   nir_shader *lowered[4];

   if (sc && sc->enabled) {
      pvr_gscache_key(gs, gs_key);
      if (!device->scache_verify &&
          pvr_gscache_get(device, gs_key, mem_ctx, lowered, &info)) {
         gs = lowered[0];
         gs_count = lowered[1];
         gs_copy = lowered[2];
         pre_gs = lowered[3];
         goto lowered;
      }
   }

   poly_nir_lower_gs(gs, &gs_count, &gs_copy, &pre_gs, &info);
   ralloc_steal(mem_ctx, gs_copy);
   ralloc_steal(mem_ctx, pre_gs);
   if (gs_count)
      ralloc_steal(mem_ctx, gs_count);

   if (sc && sc->enabled) {
      nir_shader *const out[4] = { gs, gs_count, gs_copy, pre_gs };
      pvr_gscache_put(device, gs_key, out, &info);
   }

lowered:

   gfx_pipeline->gs.shape = info.shape;
   gfx_pipeline->gs.rast_prim = info.mode;
   gfx_pipeline->gs.max_indices = info.max_indices;
   gfx_pipeline->gs.count_words = info.count_words;
   gfx_pipeline->gs.prefix_sum = info.prefix_sum;
   memcpy(gfx_pipeline->gs.topology, info.topology, sizeof(info.topology));

   const bool provoking_last =
      state->rs &&
      state->rs->provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
   const bool provoking_dynamic =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX);

   NIR_PASS(_,
            gs_copy,
            nir_lower_idiv,
            &(nir_lower_idiv_options){ .allow_fp16 = false });

   /* Vertices of the other streams are culled; the stream is static. */
   const unsigned rast_stream = state->rs ? state->rs->rasterization_stream : 0;
   NIR_PASS(_,
            gs_copy,
            nir_shader_intrinsics_pass,
            pvr_lower_rasterization_stream,
            nir_metadata_control_flow,
            (void *)(uintptr_t)rast_stream);
   NIR_PASS(_,
            gs_copy,
            pvr_nir_lower_tess_sysvals,
            gfx_pipeline->tess.vs_outputs,
            provoking_last,
            provoking_dynamic);
   if (state->vp && state->vp->depth_clip_negative_one_to_one)
      NIR_PASS(_, gs_copy, pvr_nir_lower_clip_halfz_io);
   NIR_PASS(_, gs_copy, pvr_nir_outputs_to_vars, templates);

   const bool multiview = state->mv && state->mv->view_mask;
   if (multiview) {
      NIR_PASS(_, gs_copy, pvr_nir_lower_sw_view_index, true);
      NIR_PASS(_, pre_gs, pvr_nir_lower_sw_view_index, false);
   }

   /* As a vertex shader it writes its outputs once, as stream 0 does. */
   nir_foreach_shader_out_variable (var, gs_copy)
      var->data.stream = 0;

   NIR_PASS(_,
            pre_gs,
            pvr_nir_lower_tess_sysvals,
            gfx_pipeline->tess.vs_outputs,
            provoking_last,
            provoking_dynamic);

   /* Free slots of a graphics pipeline, compiled like the others. */
   nir_shaders[MESA_SHADER_GEOMETRY] = gs_copy;
   nir_shaders[MESA_SHADER_COMPUTE] = pre_gs;

   /* Only a dynamic topology needs the geometry shader itself, to write the
    * rasterization indices; counts not known statically need the count
    * shader, which pre_gs always reads.
    */
   struct {
      nir_shader *nir;
      unsigned slot;
   } compute[] = {
      { info.shape == POLY_GS_SHAPE_DYNAMIC_INDEXED ? gs : NULL,
        PVR_SLOT_GS_MAIN },
      { gs_count, PVR_SLOT_GS_COUNT },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(compute); i++) {
      nir_shader *nir = compute[i].nir;
      if (!nir)
         continue;

      pvr_tess_to_compute(nir, PVR_TESS_WG_SIZE);
      pvr_nir_guard_gs(nir);
      NIR_PASS(_,
               nir,
               pvr_nir_lower_tess_sysvals,
               gfx_pipeline->tess.vs_outputs,
               provoking_last,
               provoking_dynamic);
      if (multiview)
         NIR_PASS(_, nir, pvr_nir_lower_sw_view_index, false);
      nir_shaders[compute[i].slot] = nir;
   }

   const unsigned slots[] = { PVR_SLOT_GS_MAIN,
                              PVR_SLOT_GS_COUNT,
                              MESA_SHADER_GEOMETRY,
                              MESA_SHADER_COMPUTE };
   for (unsigned i = 0; i < ARRAY_SIZE(slots); i++) {
      if (!nir_shaders[slots[i]])
         continue;

      pvr_early_init_shader_data(&shader_data[slots[i]],
                                 nir_shaders[slots[i]],
                                 pCreateInfo,
                                 device);

      /* The application's shader keeps its descriptors and push constants. */
      if (gfx_pipeline->gs.api)
         shader_data[slots[i]].common.api_stage = MESA_SHADER_GEOMETRY;

      pvr_slot_preprocess(device,
                          sc,
                          obj,
                          slots[i],
                          slots[i] == MESA_SHADER_GEOMETRY,
                          pco_ctx,
                          nir_shaders[slots[i]],
                          &shader_data[slots[i]]);
   }
}

/* Transform feedback from the last vertex stage: poly's passthrough geometry
 * shader gives a rasterization shader that captures, and pre_gs.
 */
static void pvr_xfb_build_gs(struct pvr_graphics_pipeline *gfx_pipeline,
                             pco_ctx *pco_ctx,
                             const struct pvr_passthrough_src *src,
                             const struct pvr_bary_plan *bary,
                             const struct vk_graphics_pipeline_state *state,
                             const VkGraphicsPipelineCreateInfo *pCreateInfo,
                             struct pvr_device *device,
                             nir_shader **nir_shaders,
                             pco_data *shader_data,
                             struct pvr_scache *sc,
                             struct pvr_pcache_obj *obj,
                             void *mem_ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  pco_nir_options(),
                                                  "xfb passthrough");
   ralloc_steal(mem_ctx, b.shader);
   poly_nir_passthrough_gs(&b, src->key);
   if (bary->count)
      pvr_nir_bary_passthrough_gs(b.shader, src->key, bary);

   pvr_gs_finish(gfx_pipeline,
                 pco_ctx,
                 b.shader,
                 src->templates,
                 state,
                 pCreateInfo,
                 device,
                 nir_shaders,
                 shader_data,
                 sc,
                 obj,
                 mem_ctx);

   /* A passthrough emits a fixed count per input primitive. */
   assert(!gfx_pipeline->gs.count_words);
}

static bool pvr_pipeline_wants_xfb(const struct pvr_device *device,
                                   const nir_shader *vs)
{
   return device->vk.enabled_features.transformFeedback && vs->xfb_info &&
          vs->xfb_info->output_count;
}

/* With tessellation and no geometry shader the fragment shader's
 * gl_PrimitiveID is the evaluation shader's, handed over as a flat varying.
 */
static void pvr_tes_link_primitive_id(nir_shader *tes, nir_shader *fs)
{
   nir_variable *in = nir_find_variable_with_location(fs,
                                                      nir_var_system_value,
                                                      SYSTEM_VALUE_PRIMITIVE_ID);
   if (!in)
      return;

   nir_function_impl *tes_impl = nir_shader_get_entrypoint(tes);
   nir_shader_gather_info(tes, tes_impl);
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));

   const uint64_t used = tes->info.outputs_written | fs->info.inputs_read;
   unsigned slot = VARYING_SLOT_VAR0;
   while (slot < VARYING_SLOT_VAR31 && (used & BITFIELD64_BIT(slot)))
      slot++;

   in->data.mode = nir_var_shader_in;
   in->data.location = slot;
   in->data.interpolation = INTERP_MODE_FLAT;
   nir_fixup_deref_modes(fs);
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));

   nir_variable *out = nir_variable_create(tes,
                                           nir_var_shader_out,
                                           in->type,
                                           "pvr_primitive_id");
   out->data.location = slot;
   out->data.interpolation = INTERP_MODE_FLAT;

   nir_builder b = nir_builder_at(nir_before_impl(tes_impl));
   nir_store_var(&b, out, nir_load_primitive_id(&b), 0x1);
   nir_progress(true, tes_impl, nir_metadata_control_flow);
   nir_shader_gather_info(tes, tes_impl);
}

/* The vertex pipeline has no slot for gl_PrimitiveID: the rasterization
 * shader hands it to the fragment shader as a flat generic varying.
 */
static void pvr_gs_link_primitive_id(nir_shader *copy, nir_shader *fs)
{
   nir_variable *out = nir_find_variable_with_location(copy,
                                                       nir_var_shader_out,
                                                       VARYING_SLOT_PRIMITIVE_ID);
   nir_variable *in =
      fs ? nir_find_variable_with_location(fs,
                                           nir_var_shader_in,
                                           VARYING_SLOT_PRIMITIVE_ID)
         : NULL;
   if (!out)
      return;

   if (!in) {
      out->data.mode = nir_var_shader_temp;
      nir_fixup_deref_modes(copy);
      NIR_PASS(_, copy, nir_opt_dce);
      NIR_PASS(_, copy, nir_remove_dead_variables, nir_var_shader_temp, NULL);
      nir_shader_gather_info(copy, nir_shader_get_entrypoint(copy));
      return;
   }

   const uint64_t used = copy->info.outputs_written | fs->info.inputs_read;
   unsigned slot = VARYING_SLOT_VAR0;
   while (slot < VARYING_SLOT_VAR31 && (used & BITFIELD64_BIT(slot)))
      slot++;

   out->data.location = slot;
   out->data.interpolation = INTERP_MODE_FLAT;
   in->data.location = slot;
   in->data.interpolation = INTERP_MODE_FLAT;

   nir_shader_gather_info(copy, nir_shader_get_entrypoint(copy));
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
}

/* The application's geometry shader in the form poly lowers: outputs copied
 * out at each emit (constant offsets), inputs and outputs as intrinsics.
 */
static nir_shader *pvr_gs_lower_api(const struct pvr_device *device,
                                    nir_shader *nir,
                                    void *mem_ctx)
{
   NIR_PASS(_,
            nir,
            nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir),
            nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   nir_shader *templates =
      nir_shader_create(mem_ctx, MESA_SHADER_VERTEX, nir->options);
   nir_foreach_shader_out_variable (var, nir)
      nir_shader_add_variable(templates, nir_variable_clone(var, templates));

   pvr_tess_lower_io(nir, nir_var_shader_in | nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_system_values);

   if (!pvr_pipeline_wants_xfb(device, nir))
      nir->xfb_info = NULL;

   return templates;
}

/* Uploads a vertex or control shader compiled as compute. */
static VkResult
pvr_tess_cs_create(struct pvr_device *device,
                   const VkAllocationCallbacks *allocator,
                   struct vk_pipeline_layout *layout,
                   mesa_shader_stage api_stage,
                   const struct pvr_pcache_slot *cs,
                   struct pvr_compute_pipeline *cs_pipeline)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);

   cs_pipeline->base.type = PVR_PIPELINE_TYPE_COMPUTE;
   cs_pipeline->base.layout = layout;
   pvr_pco_data_copy(&cs_pipeline->cs_data, &cs->data);

   return pvr_gpu_upload_usc(device,
                             cs->binary,
                             cs->size,
                             cache_line_size,
                             &cs_pipeline->shader_state.shader_bo);
}

static void pvr_tess_cs_destroy(struct pvr_device *device,
                                const VkAllocationCallbacks *allocator,
                                struct pvr_compute_pipeline *cs_pipeline)
{
   pvr_bo_suballoc_free(cs_pipeline->shader_state.shader_bo);
   cs_pipeline->shader_state.shader_bo = NULL;
   pvr_pipeline_destroy_shader_data(&cs_pipeline->cs_data, false);
}

static bool pvr_build_fs_passthrough(bool no_fragment_shader,
                                     const struct pvr_device_info *dev_info)
{
   bool is_arch_rogue = dev_info->ident.arch == PVR_DEVICE_ARCH_ROGUE;

   return is_arch_rogue && no_fragment_shader;
}

static mesa_shader_stage
pvr_last_vertex_stage(const struct pvr_graphics_pipeline *gfx_pipeline)
{
   if (gfx_pipeline->stage_indices[MESA_SHADER_GEOMETRY] != ~0)
      return MESA_SHADER_GEOMETRY;
   if (gfx_pipeline->stage_indices[MESA_SHADER_TESS_EVAL] != ~0)
      return MESA_SHADER_TESS_EVAL;
   return MESA_SHADER_VERTEX;
}

/* Compiles and uploads shaders and PDS programs. */
/* Compiles every stage into obj; the pipeline itself only gets what
 * compilation derives for the draw path (tess and gs blocks, debug captures).
 */
static VkResult
pvr_graphics_pipeline_build(struct pvr_device *const device,
                            const VkGraphicsPipelineCreateInfo *pCreateInfo,
                            const VkAllocationCallbacks *const allocator,
                            struct pvr_graphics_pipeline *const gfx_pipeline,
                            const struct vk_graphics_pipeline_state *state,
                            struct pvr_pcache_obj *obj)
{
   struct vk_pipeline_layout *layout = gfx_pipeline->base.layout;
   VkResult result;

   struct usc_mrt_setup mrt_setup = { 0 };

   if (!pCreateInfo->renderPass) {
      const struct vk_render_pass_state *rp = state->rp;
      VkFormat attachment_formats[rp->color_attachment_count];
      uint32_t mrt_attachment_map[rp->color_attachment_count];
      struct usc_mrt_setup mrt_setup_tmp = { 0 };
      uint32_t mrt_count = 0;

      for (uint32_t i = 0; i < rp->color_attachment_count; i++) {
         if (rp->color_attachment_formats[i] == VK_FORMAT_UNDEFINED) {
            mrt_attachment_map[i] = VK_ATTACHMENT_UNUSED;
            attachment_formats[mrt_count] = VK_FORMAT_UNDEFINED;
            continue;
         }

         mrt_attachment_map[i] = mrt_count;
         attachment_formats[mrt_count++] = rp->color_attachment_formats[i];
      }

      result = pvr_arch_init_usc_mrt_setup(device,
                                           mrt_count,
                                           attachment_formats,
                                           &mrt_setup_tmp);
      if (result != VK_SUCCESS)
         return result;

      result =
         pvr_arch_mrt_setup_partial_init(device,
                                         &mrt_setup,
                                         rp->color_attachment_count,
                                         mrt_setup_tmp.num_output_regs,
                                         mrt_setup_tmp.num_tile_buffers);
      if (result != VK_SUCCESS) {
         pvr_arch_destroy_mrt_setup(device, &mrt_setup_tmp);
         return result;
      }

      for (uint32_t i = 0; i < rp->color_attachment_count; i++) {
         if (mrt_attachment_map[i] != VK_ATTACHMENT_UNUSED) {
            memcpy(&mrt_setup.mrt_resources[i],
                   &mrt_setup_tmp.mrt_resources[mrt_attachment_map[i]],
                   sizeof(mrt_setup_tmp.mrt_resources[0]));
         }
      }

      pvr_arch_destroy_mrt_setup(device, &mrt_setup_tmp);
   }

   pco_ctx *pco_ctx = device->pdevice->pco_ctx;

   nir_shader *producer = NULL;
   nir_shader *consumer = NULL;
   pco_data shader_data[PVR_SLOTS] = { 0 };
   pco_data *producer_data = NULL;
   nir_shader *nir_shaders[PVR_SLOTS] = { 0 };
   pco_shader *pco_shaders[PVR_SLOTS] = { 0 };
   pco_shader **vs = &pco_shaders[MESA_SHADER_VERTEX];
   pco_shader **fs = &pco_shaders[MESA_SHADER_FRAGMENT];
   void *shader_mem_ctx = ralloc_context(NULL);

   bool build_fs_passthrough = false;

   const bool tess = gfx_pipeline->tess.enabled;
   if (tess)
      vs = &pco_shaders[MESA_SHADER_TESS_EVAL];

   struct pvr_passthrough_src xfb_src = { 0 };
   const bool gs_api = gfx_pipeline->gs.api;

   /* gl_PrimitiveID has no source without a geometry stage: such a fragment
    * shader gets the passthrough geometry shader that writes it, or with
    * tessellation the evaluation shader's. Barycentrics always take one.
    */
   bool fs_prim_id = false;
   bool fs_bary = false;
   struct pvr_bary_plan bary = { 0 };
   const size_t fs_index = gfx_pipeline->stage_indices[MESA_SHADER_FRAGMENT];
   if (fs_index != ~0) {
      result =
         vk_pipeline_shader_stage_to_nir(&device->vk,
                                         gfx_pipeline->base.pipeline_flags,
                                         &pCreateInfo->pStages[fs_index],
                                         pco_spirv_options(),
                                         pco_nir_options(),
                                         shader_mem_ctx,
                                         &nir_shaders[MESA_SHADER_FRAGMENT]);
      if (result != VK_SUCCESS)
         goto err_free_build_context;

      fs_prim_id = !gs_api && nir_find_variable_with_location(
                                 nir_shaders[MESA_SHADER_FRAGMENT],
                                 nir_var_system_value,
                                 SYSTEM_VALUE_PRIMITIVE_ID) != NULL;
      fs_bary = pvr_nir_fs_uses_bary(nir_shaders[MESA_SHADER_FRAGMENT]);
   }

   /* Without an application geometry shader, the passthrough one. */
   const bool bary_gs = fs_bary && !gs_api;
   const mesa_shader_stage bary_src =
      tess ? MESA_SHADER_TESS_EVAL : MESA_SHADER_VERTEX;
   const bool provoking_last =
      state->rs &&
      state->rs->provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;

   struct pvr_scache sc;
   pvr_scache_init(&sc, device, pCreateInfo, gfx_pipeline, state);
   if (fs_prim_id || fs_bary)
      sc.enabled = false;

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      size_t stage_index = gfx_pipeline->stage_indices[stage];

      /* Skip unused/inactive stages. */
      if (stage_index == ~0)
         continue;

      if (nir_shaders[stage])
         goto converted;

      result =
         vk_pipeline_shader_stage_to_nir(&device->vk,
                                         gfx_pipeline->base.pipeline_flags,
                                         &pCreateInfo->pStages[stage_index],
                                         pco_spirv_options(),
                                         pco_nir_options(),
                                         shader_mem_ctx,
                                         &nir_shaders[stage]);
      if (result != VK_SUCCESS)
         goto err_free_build_context;

   converted:
      if (stage == MESA_SHADER_FRAGMENT && !pCreateInfo->renderPass)
         pvr_fs_remap_local_read(nir_shaders[stage], state);

      /* The viewport maps [0, w]: move a [-w, w] depth there. Captured
       * stages are converted in their rasterization copy instead.
       */
      if (state->vp && state->vp->depth_clip_negative_one_to_one &&
          stage == pvr_last_vertex_stage(gfx_pipeline) &&
          stage != MESA_SHADER_GEOMETRY &&
          !(stage == MESA_SHADER_VERTEX && fs_prim_id && !tess) &&
          !(stage == bary_src && bary_gs) &&
          !pvr_pipeline_wants_xfb(device, nir_shaders[stage])) {
         /* One final full store of gl_Position to convert. */
         NIR_PASS(_,
                  nir_shaders[stage],
                  nir_lower_io_vars_to_temporaries,
                  nir_shader_get_entrypoint(nir_shaders[stage]),
                  nir_var_shader_out);
         NIR_PASS(_, nir_shaders[stage], nir_lower_global_vars_to_local);
         NIR_PASS(_, nir_shaders[stage], nir_lower_var_copies);
         NIR_PASS(_, nir_shaders[stage], pvr_nir_lower_clip_halfz_deref);
      }

      pvr_early_init_shader_data(&shader_data[stage],
                                 nir_shaders[stage],
                                 pCreateInfo,
                                 device);

      /* An application geometry shader is the last vertex stage: only its
       * capture counts, and it takes over the hardware vertex shader.
       */
      if (stage == MESA_SHADER_GEOMETRY) {
         nir_shader *templates =
            pvr_gs_lower_api(device, nir_shaders[stage], shader_mem_ctx);
         if (fs_bary &&
             pvr_nir_lower_bary_fs(nir_shaders[MESA_SHADER_FRAGMENT],
                                   nir_shaders[stage]->info.outputs_written,
                                   &bary) &&
             pvr_nir_lower_bary_api_gs(nir_shaders[stage],
                                       &bary,
                                       provoking_last)) {
            pvr_nir_bary_add_templates(templates, &bary);
         }
         pvr_gs_finish(gfx_pipeline,
                       pco_ctx,
                       nir_shaders[stage],
                       templates,
                       state,
                       pCreateInfo,
                       device,
                       nir_shaders,
                       shader_data,
                       NULL,
                       obj,
                       shader_mem_ctx);
         continue;
      }

      if (!tess && stage == MESA_SHADER_VERTEX && gs_api) {
         pvr_tess_lower_vs(gfx_pipeline,
                           nir_shaders[stage],
                           &shader_data[stage],
                           pCreateInfo->pVertexInputState,
                           state->vi,
                           NULL,
                           NULL);
      }

      if (tess && stage == MESA_SHADER_TESS_EVAL && !gs_api &&
          (bary_gs || pvr_pipeline_wants_xfb(device, nir_shaders[stage]))) {
         gfx_pipeline->gs.enabled = true;
      }

      if (tess && stage == MESA_SHADER_TESS_EVAL && fs_prim_id &&
          !gfx_pipeline->gs.enabled) {
         pvr_tes_link_primitive_id(nir_shaders[stage],
                                   nir_shaders[MESA_SHADER_FRAGMENT]);
      }

      /* The hardware capture neither stops at the buffer limit nor counts
       * primitives needed: a vertex shader alone captures through poly too. */
      if (!tess && !gs_api && stage == MESA_SHADER_VERTEX &&
          (fs_prim_id || bary_gs ||
           pvr_pipeline_wants_xfb(device, nir_shaders[stage]))) {
         gfx_pipeline->gs.enabled = true;
         xfb_src.prim = u_decomposed_prim(
            vk_topology_to_mesa(state->ia->primitive_topology));

         /* A dynamic topology may be any of its class, so the pipeline's is a
          * placeholder: build for the plain primitive, draws strip adjacency. */
         if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY)) {
            xfb_src.prim = pvr_plain_prim(xfb_src.prim);
            gfx_pipeline->gs.plain_prim = true;
         }

         pvr_tess_lower_vs(gfx_pipeline,
                           nir_shaders[stage],
                           &shader_data[stage],
                           pCreateInfo->pVertexInputState,
                           state->vi,
                           &xfb_src,
                           shader_mem_ctx);
      }

      if (tess) {
         switch (stage) {
         case MESA_SHADER_VERTEX:
            pvr_tess_lower_vs(gfx_pipeline,
                              nir_shaders[stage],
                              &shader_data[stage],
                              pCreateInfo->pVertexInputState,
                              state->vi,
                              NULL,
                              NULL);
            break;

         case MESA_SHADER_TESS_CTRL:
            pvr_tess_lower_tcs(gfx_pipeline, nir_shaders[stage]);
            break;

         case MESA_SHADER_TESS_EVAL:
            pvr_tess_lower_tes(gfx_pipeline,
                               nir_shaders[stage],
                               gfx_pipeline->gs.enabled,
                               gfx_pipeline->gs.enabled && !gs_api ? &xfb_src
                                                                   : NULL,
                               shader_mem_ctx);
            break;

         default:
            break;
         }
      }

      if (state->mv && state->mv->view_mask) {
         const bool sw_vs = stage == MESA_SHADER_VERTEX &&
                            (tess || gs_api || gfx_pipeline->gs.enabled);
         if (sw_vs || stage == MESA_SHADER_TESS_CTRL ||
             stage == MESA_SHADER_TESS_EVAL) {
            NIR_PASS(_,
                     nir_shaders[stage],
                     pvr_nir_lower_sw_view_index,
                     stage == MESA_SHADER_TESS_EVAL && !gfx_pipeline->gs.enabled);
         }
      }

      if (bary_gs && stage == bary_src && xfb_src.key &&
          pvr_nir_lower_bary_fs(nir_shaders[MESA_SHADER_FRAGMENT],
                                xfb_src.key->outputs,
                                &bary)) {
         pvr_nir_bary_add_templates(xfb_src.templates, &bary);
      }

      /* Only the hardware vertex shader and the fragment shader link. */
      const bool linked =
         stage == MESA_SHADER_FRAGMENT ||
         (!gfx_pipeline->gs.enabled &&
          stage == (tess ? MESA_SHADER_TESS_EVAL : MESA_SHADER_VERTEX));
      pvr_slot_preprocess(device,
                          &sc,
                          obj,
                          stage,
                          linked,
                          pco_ctx,
                          nir_shaders[stage],
                          &shader_data[stage]);
   }

   const bool xfb = gfx_pipeline->gs.enabled;
   if (xfb && !gs_api) {
      if (fs_prim_id) {
         xfb_src.key->primitive_id = true;
         nir_variable *var = nir_variable_create(xfb_src.templates,
                                                 nir_var_shader_out,
                                                 glsl_uint_type(),
                                                 "gl_PrimitiveID");
         var->data.location = VARYING_SLOT_PRIMITIVE_ID;
         var->data.interpolation = INTERP_MODE_FLAT;
      }

      pvr_xfb_build_gs(gfx_pipeline,
                       pco_ctx,
                       &xfb_src,
                       &bary,
                       state,
                       pCreateInfo,
                       device,
                       nir_shaders,
                       shader_data,
                       &sc,
                       obj,
                       shader_mem_ctx);

      if (fs_prim_id) {
         pvr_gs_link_primitive_id(nir_shaders[MESA_SHADER_GEOMETRY],
                                  nir_shaders[MESA_SHADER_FRAGMENT]);
      }
   }

   if (sc.enabled) {
      pvr_scache_resolve_group(device,
                               &sc,
                               obj,
                               pco_ctx,
                               nir_shaders,
                               shader_data);
   }

   if (xfb)
      vs = &pco_shaders[MESA_SHADER_GEOMETRY];

   if (gs_api) {
      pvr_gs_link_primitive_id(nir_shaders[MESA_SHADER_GEOMETRY],
                               nir_shaders[MESA_SHADER_FRAGMENT]);
   }

   /* Stages run as compute ahead of the render share memory with the next
    * dispatch of the same job, and the rasterization shader reads it.
    */
   for (unsigned slot = 0; slot < PVR_SLOTS; slot++) {
      if (nir_shaders[slot] &&
          (nir_shaders[slot]->info.stage == MESA_SHADER_COMPUTE ||
           (xfb && slot == MESA_SHADER_GEOMETRY))) {
         shader_data[slot].common.coherent_memory = true;
      }
   }

   /* With tessellation or capture, only the hardware vertex shader and the
    * fragment shader pass varyings; the other stages go through memory.
    */
   const mesa_shader_stage first_linked = xfb    ? MESA_SHADER_GEOMETRY
                                          : tess ? MESA_SHADER_TESS_EVAL
                                                 : MESA_SHADER_VERTEX;

   for (mesa_shader_stage stage = first_linked; stage <= MESA_SHADER_FRAGMENT;
        ++stage) {
      if (!nir_shaders[stage] || sc.done[stage])
         continue;

      if (producer)
         pco_link_nir(pco_ctx,
                      producer,
                      nir_shaders[stage],
                      producer_data,
                      &shader_data[stage]);

      producer = nir_shaders[stage];
      producer_data = &shader_data[stage];
   }

   for (mesa_shader_stage stage = MESA_SHADER_FRAGMENT + 1;
        stage-- > first_linked;) {
      if (!nir_shaders[stage] || sc.done[stage])
         continue;

      if (consumer)
         pco_rev_link_nir(pco_ctx, nir_shaders[stage], consumer);

      consumer = nir_shaders[stage];
   }

   /* Check if the fragment passthrough shader should be built. */
   build_fs_passthrough =
      pvr_build_fs_passthrough(!nir_shaders[MESA_SHADER_FRAGMENT],
                               &device->pdevice->dev_info);

   if (build_fs_passthrough) {
      nir_shader *fs_pass = pvr_usc_fs_pfo_passthrough_nir(pco_ctx);
      ralloc_steal(shader_mem_ctx, fs_pass);
      nir_shaders[MESA_SHADER_FRAGMENT] = fs_pass;
   }

   for (unsigned stage = 0; stage < PVR_SLOTS; ++stage) {
      if (!nir_shaders[stage] || sc.done[stage])
         continue;

      pvr_preprocess_shader_data(&shader_data[stage],
                                 nir_shaders[stage],
                                 pCreateInfo,
                                 layout,
                                 state,
                                 &mrt_setup);

      const struct lower_ycbcr_state ycbcr_state = {
         .set_layout_count = layout->set_count,
         .set_layouts = layout->set_layouts,
      };
      const struct lower_ycbcr_state ycbcr_sw_state = {
         .set_layout_count = layout->set_count,
         .set_layouts = layout->set_layouts,
         .sw = true,
      };
      NIR_PASS(_,
               nir_shaders[stage],
               nir_vk_lower_ycbcr_tex,
               lookup_ycbcr_conversion,
               &ycbcr_sw_state);
      NIR_PASS(_,
               nir_shaders[stage],
               nir_pvr_lower_ycbcr_tex,
               lookup_ycbcr_conversion,
               &ycbcr_state);
      if (stage == MESA_SHADER_FRAGMENT && !xfb) {
         const nir_shader *last =
            nir_shaders[tess ? MESA_SHADER_TESS_EVAL : MESA_SHADER_VERTEX];
         shader_data[stage].fs.single_layer =
            last && !(last->info.outputs_written & VARYING_BIT_LAYER);
      }

      pco_lower_nir(pco_ctx, nir_shaders[stage], &shader_data[stage]);

      pco_postprocess_nir(pco_ctx, nir_shaders[stage], &shader_data[stage]);

      pvr_postprocess_shader_data(&shader_data[stage],
                                  nir_shaders[stage],
                                  pCreateInfo,
                                  layout,
                                  &mrt_setup);
   }

   for (unsigned stage = 0; stage < PVR_SLOTS; ++stage) {
      pco_shader **pco = &pco_shaders[stage];

      /* Skip unused/inactive stages and cached ones. */
      if (!nir_shaders[stage] || sc.done[stage])
         continue;

      *pco = pco_trans_nir(pco_ctx,
                           nir_shaders[stage],
                           &shader_data[stage],
                           shader_mem_ctx);
      if (!*pco) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto err_free_build_context;
      }

      pco_process_ir(pco_ctx, *pco);
      pco_encode_ir(pco_ctx, *pco);
   }

   for (unsigned slot = 0; slot < PVR_SLOTS; ++slot) {
      if (!pco_shaders[slot])
         continue;

      result = pvr_pcache_slot_set(&obj->slots[slot], pco_shaders[slot]);
      if (result != VK_SUCCESS)
         goto err_free_build_context;
   }

   if (nir_shaders[MESA_SHADER_FRAGMENT] && !sc.done[MESA_SHADER_FRAGMENT]) {
      nir_shader *fs_nir = nir_shaders[MESA_SHADER_FRAGMENT];

      obj->fs_inputs_read = fs_nir->info.inputs_read &
                            BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);
      u_foreach_bit64 (varying, obj->fs_inputs_read) {
         nir_variable *var =
            nir_find_variable_with_location(fs_nir, nir_var_shader_in, varying);
         assert(var);
         obj->fs_interp[varying - VARYING_SLOT_VAR0] = var->data.interpolation;
      }
   }
   obj->fs_passthrough = build_fs_passthrough;

   if (sc.enabled)
      pvr_scache_store(device, &sc, obj);

   pvr_pcache_derived_save(&obj->derived, gfx_pipeline);

   if (pCreateInfo->flags & VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR ||
       gfx_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR) {
      struct pvr_stats stats = pco_get_pvr_stats(*vs);
      gfx_pipeline->vs_stats = vk_zalloc2(&device->vk.alloc,
                                          allocator,
                                          sizeof(stats),
                                          8,
                                          VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!gfx_pipeline->vs_stats) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free_build_context;
      }

      memcpy(gfx_pipeline->vs_stats, &stats, sizeof(stats));

      if (*fs) {
         stats = pco_get_pvr_stats(*fs);
         gfx_pipeline->fs_stats =
            vk_zalloc2(&device->vk.alloc,
                       allocator,
                       sizeof(stats),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!gfx_pipeline->fs_stats) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto err_free_build_context;
         }

         memcpy(gfx_pipeline->fs_stats, &stats, sizeof(stats));
      }
   }

   if (pCreateInfo->flags &
          VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR ||
       gfx_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
      gfx_pipeline->vs_nir_str = nir_shader_as_str(
         nir_shaders[xfb    ? MESA_SHADER_GEOMETRY
                     : tess ? MESA_SHADER_TESS_EVAL
                            : MESA_SHADER_VERTEX],
         NULL);

      if (*fs) {
         gfx_pipeline->fs_nir_str =
            nir_shader_as_str(nir_shaders[MESA_SHADER_FRAGMENT], NULL);
      }
   }

   result = VK_SUCCESS;

err_free_build_context:
   /* obj holds its own copies of the descriptor binding arrays. */
   for (unsigned slot = 0; slot < PVR_SLOTS; ++slot) {
      pvr_pipeline_destroy_shader_data(&shader_data[slot],
                                       shader_data[slot].common.has_xfb_info);
      pvr_scache_slot_free(&sc.expect[slot]);
   }
   ralloc_free(shader_mem_ctx);
   if (!pCreateInfo->renderPass)
      pvr_arch_destroy_mrt_setup(device, &mrt_setup);
   return result;
}

/* The invocation-counting prologue reading its counter address from the
 * shareds after a shader's own, compiled once per device and shared count.
 */
static VkResult pvr_fs_prologue_get(struct pvr_device *device,
                                    uint32_t shareds,
                                    const struct pvr_fs_prologue **out)
{
   struct util_dynarray *progs = &device->fs_prologues.progs;
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&device->fs_prologues.mtx);

   const unsigned count =
      util_dynarray_num_elements(progs, struct pvr_fs_prologue *);
   if (shareds >= count &&
       !util_dynarray_grow(progs, struct pvr_fs_prologue *, shareds + 1 - count)) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }

   if (shareds >= count) {
      memset(util_dynarray_element(progs, struct pvr_fs_prologue *, count),
             0,
             (shareds + 1 - count) * sizeof(struct pvr_fs_prologue *));
   }

   struct pvr_fs_prologue **slot =
      util_dynarray_element(progs, struct pvr_fs_prologue *, shareds);
   if (!*slot) {
      pco_shader *shader =
         pvr_usc_fs_count_prologue(device->pdevice->pco_ctx, shareds);
      const unsigned size = pco_shader_binary_size(shader);
      struct pvr_fs_prologue *prog = vk_alloc(&device->vk.alloc,
                                              sizeof(*prog) + size,
                                              8,
                                              VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (!prog) {
         ralloc_free(shader);
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }

      prog->size = size;
      prog->temps = pco_shader_data(shader)->common.temps;
      memcpy(prog->code, pco_shader_binary_data(shader), size);
      ralloc_free(shader);
      *slot = prog;
   }

   *out = *slot;

out:
   simple_mtx_unlock(&device->fs_prologues.mtx);
   return result;
}

/* Uploads a compiled pipeline and builds its PDS programs; the same for a
 * fresh compile and a cache hit.
 */
static VkResult
pvr_graphics_pipeline_instantiate(struct pvr_device *const device,
                                  const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                  const VkAllocationCallbacks *const allocator,
                                  struct pvr_graphics_pipeline *const gfx_pipeline,
                                  const struct vk_graphics_pipeline_state *state,
                                  const struct pvr_pcache_obj *obj)
{
   struct vk_pipeline_layout *layout = gfx_pipeline->base.layout;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_vertex_shader_state *vertex_state =
      &gfx_pipeline->shader_state.vertex;
   struct pvr_fragment_shader_state *fragment_state =
      &gfx_pipeline->shader_state.fragment;
   struct pvr_pds_vertex_dma vtx_dma_descriptions[PVR_MAX_VERTEX_ATTRIB_DMAS];
   uint32_t vtx_dma_count = 0;
   VkResult result;

   pvr_pcache_derived_restore(gfx_pipeline, &obj->derived);

   const bool tess = gfx_pipeline->tess.enabled;
   const bool xfb = gfx_pipeline->gs.enabled;
   struct pvr_pcache_slot *const *slots = obj->slots;
   const struct pvr_pcache_slot *vs =
      slots[xfb    ? MESA_SHADER_GEOMETRY
            : tess ? MESA_SHADER_TESS_EVAL
                   : MESA_SHADER_VERTEX];
   const struct pvr_pcache_slot *fs = slots[MESA_SHADER_FRAGMENT];

   pvr_vertex_state_save(gfx_pipeline, &vs->data);

   if (tess || xfb) {
      result = pvr_tess_cs_create(device,
                                  allocator,
                                  layout,
                                  MESA_SHADER_VERTEX,
                                  slots[MESA_SHADER_VERTEX],
                                  &gfx_pipeline->tess.vs);
      if (result != VK_SUCCESS)
         return result;
   }

   if (tess) {
      result = pvr_tess_cs_create(device,
                                  allocator,
                                  layout,
                                  MESA_SHADER_TESS_CTRL,
                                  slots[MESA_SHADER_TESS_CTRL],
                                  &gfx_pipeline->tess.tcs);
      if (result != VK_SUCCESS)
         goto err_free_tess_vs;
   }

   if (tess && xfb) {
      result = pvr_tess_cs_create(device,
                                  allocator,
                                  layout,
                                  MESA_SHADER_TESS_EVAL,
                                  slots[MESA_SHADER_TESS_EVAL],
                                  &gfx_pipeline->tess.tes);
      if (result != VK_SUCCESS)
         goto err_free_tess_tcs;
   }

   if (xfb) {
      const struct {
         unsigned slot;
         struct pvr_compute_pipeline *cs;
      } gs_cs[] = {
         { MESA_SHADER_COMPUTE, &gfx_pipeline->gs.pre_gs },
         { PVR_SLOT_GS_MAIN, &gfx_pipeline->gs.main },
         { PVR_SLOT_GS_COUNT, &gfx_pipeline->gs.count },
      };

      for (unsigned i = 0; i < ARRAY_SIZE(gs_cs); i++) {
         if (!slots[gs_cs[i].slot])
            continue;

         result = pvr_tess_cs_create(device,
                                     allocator,
                                     layout,
                                     slots[gs_cs[i].slot]->data.common.api_stage,
                                     slots[gs_cs[i].slot],
                                     gs_cs[i].cs);
         if (result != VK_SUCCESS)
            goto err_free_tess_tcs;
      }
   }

   if (!tess && !xfb) {
      pvr_graphics_pipeline_setup_vertex_dma(gfx_pipeline,
                                             pCreateInfo->pVertexInputState,
                                             state->vi,
                                             vtx_dma_descriptions,
                                             &vtx_dma_count);
   }

   result = pvr_gpu_upload_usc(device,
                               vs->binary,
                               vs->size,
                               cache_line_size,
                               &vertex_state->shader_bo);
   if (result != VK_SUCCESS)
      goto err_free_tess_tcs;

   result = pvr_pipeline_xfb_shader_state_init(device, gfx_pipeline, allocator);
   if (result != VK_SUCCESS)
      goto err_free_vertex_bo;

   if (fs) {
      pvr_fragment_state_save(gfx_pipeline,
                              &fs->data,
                              state->rasterization_order_access &
                                 VK_IMAGE_ASPECT_COLOR_BIT,
                              pCreateInfo->renderPass == VK_NULL_HANDLE);
      fragment_state->is_passthrough = obj->fs_passthrough;

      pvr_graphics_pipeline_setup_fragment_coeff_program(gfx_pipeline,
                                                         obj->fs_inputs_read,
                                                         obj->fs_interp);

      /* With statistics enabled, the counting prologue sits ahead of the
       * shader, which stays entered past it unless a query counts.
       */
      const struct pvr_fs_prologue *prologue = NULL;
      if (device->vk.enabled_features.pipelineStatisticsQuery &&
          !obj->fs_passthrough) {
         result = pvr_fs_prologue_get(device,
                                      fs->data.common.shareds,
                                      &prologue);
         if (result != VK_SUCCESS)
            goto err_free_vertex_bo;
      }

      if (prologue) {
         uint8_t *code = vk_alloc(&device->vk.alloc,
                                  prologue->size + fs->size,
                                  8,
                                  VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
         if (!code) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto err_free_vertex_bo;
         }

         /* The prologue falls through into the entry point: insert it there,
          * behind the preamble.
          */
         const uint32_t entry = fs->data.common.entry_offset;
         memcpy(code, fs->binary, entry);
         memcpy(code + entry, prologue->code, prologue->size);
         memcpy(code + entry + prologue->size,
                (const uint8_t *)fs->binary + entry,
                fs->size - entry);
         result = pvr_gpu_upload_usc(device,
                                     code,
                                     prologue->size + fs->size,
                                     cache_line_size,
                                     &fragment_state->shader_bo);
         vk_free(&device->vk.alloc, code);

         gfx_pipeline->fs_data.common.entry_offset = entry + prologue->size;
      } else {
         result = pvr_gpu_upload_usc(device,
                                     fs->binary,
                                     fs->size,
                                     cache_line_size,
                                     &fragment_state->shader_bo);
      }
      if (result != VK_SUCCESS)
         goto err_free_pipeline_xfb_state;

      /* While counting, the counter address follows the shader's shareds. */
      if (prologue) {
         fragment_state->count.size = prologue->size;
         fragment_state->count.temps =
            MAX2(fs->data.common.temps, prologue->temps);
         fragment_state->count.shareds = fs->data.common.shareds + 2;
      }
   }

   result = pvr_pds_vertex_attrib_programs_create_and_upload(
      device,
      allocator,
      &gfx_pipeline->vs_data,
      vtx_dma_descriptions,
      vtx_dma_count,
      &vertex_state->pds_attrib_programs);
   if (result != VK_SUCCESS)
      goto err_free_fragment_bo;

   /* FIXME: When the temp_buffer_total_size is non-zero we need to allocate a
    * scratch buffer for both vertex and fragment stage.
    * Figure out the best place to do this.
    */
   /* assert(pvr_pds_descriptor_program_variables.temp_buff_total_size == 0); */
   /* TODO: Implement spilling with the above. */

   return VK_SUCCESS;

err_free_fragment_bo:
   pvr_bo_suballoc_free(fragment_state->shader_bo);
err_free_pipeline_xfb_state:
   pvr_pipeline_xfb_shader_state_fini(device, gfx_pipeline, allocator);
err_free_vertex_bo:
   pvr_bo_suballoc_free(vertex_state->shader_bo);
err_free_tess_tcs:
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->tess.tcs);
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->gs.pre_gs);
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->gs.main);
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->gs.count);
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->tess.tes);
err_free_tess_vs:
   pvr_tess_cs_destroy(device, allocator, &gfx_pipeline->tess.vs);
   return result;
}

/* The device-wide cache behind every VkPipelineCache: a pipeline built once
 * in this process is found again whichever cache object the caller passes.
 */
static struct vk_pipeline_cache *
pvr_pcache_shared_get(struct pvr_device *device, bool for_add)
{
   simple_mtx_assert_locked(&device->pcache_shared_mtx);

   if (device->pcache_shared_max == 0)
      return NULL;

   if (for_add && device->pcache_shared &&
       device->pcache_shared_count >= device->pcache_shared_max) {
      vk_pipeline_cache_destroy(device->pcache_shared, &device->vk.alloc);
      device->pcache_shared = NULL;
      device->pcache_shared_count = 0;
   }

   if (!device->pcache_shared) {
      device->pcache_shared = vk_pipeline_cache_create(
         &device->vk,
         &(struct vk_pipeline_cache_create_info){ .skip_disk_cache = true },
         NULL);
   }

   return device->pcache_shared;
}

static struct pvr_pcache_obj *
pvr_pcache_shared_lookup(struct pvr_device *device,
                         const blake3_hash key)
{
   struct vk_pipeline_cache_object *object = NULL;

   simple_mtx_lock(&device->pcache_shared_mtx);
   struct vk_pipeline_cache *cache = pvr_pcache_shared_get(device, false);
   if (cache) {
      object = vk_pipeline_cache_lookup_object(cache,
                                               key,
                                               sizeof(blake3_hash),
                                               &pvr_pcache_obj_ops,
                                               NULL);
   }
   simple_mtx_unlock(&device->pcache_shared_mtx);

   return object ? container_of(object, struct pvr_pcache_obj, base) : NULL;
}

/* Takes obj's reference; returns the object the cache holds. */
static struct pvr_pcache_obj *
pvr_pcache_shared_add(struct pvr_device *device, struct pvr_pcache_obj *obj)
{
   simple_mtx_lock(&device->pcache_shared_mtx);
   struct vk_pipeline_cache *cache = pvr_pcache_shared_get(device, true);
   if (cache) {
      obj = container_of(vk_pipeline_cache_add_object(cache, &obj->base),
                         struct pvr_pcache_obj,
                         base);
      device->pcache_shared_count++;
   }
   simple_mtx_unlock(&device->pcache_shared_mtx);

   return obj;
}

/* Compiled shaders come from the pipeline cache when an identical pipeline
 * was built before, in this process or (through the cache's data) earlier.
 */
static VkResult
pvr_graphics_pipeline_compile(struct pvr_device *const device,
                              struct vk_pipeline_cache *cache,
                              const VkGraphicsPipelineCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *const allocator,
                              struct pvr_graphics_pipeline *const gfx_pipeline,
                              const struct vk_graphics_pipeline_state *state)
{
   const VkPipelineCreateFlags capture =
      VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
      VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
   struct pvr_pcache_obj *obj = NULL;
   blake3_hash key;
   VkResult result;

   const bool app_cache = cache != NULL;
   if (!cache)
      cache = device->vk.mem_cache;
   const VkPipelineCreateFlags2KHR capture2 =
      VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR |
      VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
   if ((pCreateInfo->flags & capture) ||
       (gfx_pipeline->base.pipeline_flags & capture2) ||
       (device->cache_disable & PVR_CACHE_DISABLE_PIPELINES))
      cache = NULL;

   pvr_graphics_pipeline_key(device, pCreateInfo, gfx_pipeline, state, key);
   memcpy(&gfx_pipeline->base.cache_key_prefix,
          key,
          sizeof(gfx_pipeline->base.cache_key_prefix));

   if (cache) {
      struct vk_pipeline_cache_object *object =
         vk_pipeline_cache_lookup_object(cache,
                                         key,
                                         sizeof(key),
                                         &pvr_pcache_obj_ops,
                                         NULL);
      if (object) {
         obj = container_of(object, struct pvr_pcache_obj, base);
         gfx_pipeline->base.cache_hit = true;
         gfx_pipeline->base.app_cache_hit = app_cache;
      }
   }

   if (!obj && cache) {
      obj = pvr_pcache_shared_lookup(device, key);
      if (obj) {
         gfx_pipeline->base.cache_hit = true;
         obj = container_of(vk_pipeline_cache_add_object(cache, &obj->base),
                            struct pvr_pcache_obj,
                            base);
      }
   }

   if (!obj) {
      if (vk_graphics_pipeline_create_flags(pCreateInfo) &
          VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)
         return VK_PIPELINE_COMPILE_REQUIRED;

      obj = pvr_pcache_obj_create(device, key);
      if (!obj)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      result = pvr_graphics_pipeline_build(device,
                                           pCreateInfo,
                                           allocator,
                                           gfx_pipeline,
                                           state,
                                           obj);
      if (result != VK_SUCCESS) {
         vk_pipeline_cache_object_unref(&device->vk, &obj->base);
         return result;
      }

      if (cache) {
         obj = pvr_pcache_shared_add(device, obj);
         obj = container_of(vk_pipeline_cache_add_object(cache, &obj->base),
                            struct pvr_pcache_obj,
                            base);
      }
   }

   result = pvr_graphics_pipeline_instantiate(device,
                                              pCreateInfo,
                                              allocator,
                                              gfx_pipeline,
                                              state,
                                              obj);
   vk_pipeline_cache_object_unref(&device->vk, &obj->base);

   return result;
}

/* Compiles the compute shader into obj. */
static VkResult
pvr_compute_pipeline_build(struct pvr_device *const device,
                           const VkComputePipelineCreateInfo *pCreateInfo,
                           const VkAllocationCallbacks *const allocator,
                           struct pvr_compute_pipeline *const compute_pipeline,
                           struct pvr_pcache_obj *obj)
{
   struct vk_pipeline_layout *layout = compute_pipeline->base.layout;
   pco_ctx *pco_ctx = device->pdevice->pco_ctx;
   void *shader_mem_ctx = ralloc_context(NULL);
   pco_data shader_data = { 0 };
   nir_shader *nir;
   pco_shader *cs;

   VkResult result;

   result =
      vk_pipeline_shader_stage_to_nir(&device->vk,
                                      compute_pipeline->base.pipeline_flags,
                                      &pCreateInfo->stage,
                                      pco_spirv_options(),
                                      pco_nir_options(),
                                      shader_mem_ctx,
                                      &nir);
   if (result != VK_SUCCESS)
      goto err_free_build_context;

   pvr_early_init_shader_data(&shader_data, nir, pCreateInfo, device);
   pco_preprocess_nir(pco_ctx, nir, &shader_data);
   pvr_preprocess_shader_data(&shader_data,
                              nir,
                              pCreateInfo,
                              layout,
                              NULL,
                              NULL);

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = layout->set_count,
      .set_layouts = layout->set_layouts,
   };
   const struct lower_ycbcr_state ycbcr_sw_state = {
      .set_layout_count = layout->set_count,
      .set_layouts = layout->set_layouts,
      .sw = true,
   };
   NIR_PASS(_,
            nir,
            nir_vk_lower_ycbcr_tex,
            lookup_ycbcr_conversion,
            &ycbcr_sw_state);
   NIR_PASS(_,
            nir,
            nir_pvr_lower_ycbcr_tex,
            lookup_ycbcr_conversion,
            &ycbcr_state);
   pco_lower_nir(pco_ctx, nir, &shader_data);
   pco_postprocess_nir(pco_ctx, nir, &shader_data);
   pvr_postprocess_shader_data(&shader_data, nir, pCreateInfo, layout, NULL);

   cs = pco_trans_nir(pco_ctx, nir, &shader_data, shader_mem_ctx);
   if (!cs) {
      result = VK_ERROR_INITIALIZATION_FAILED;
      goto err_free_build_context;
   }

   pco_process_ir(pco_ctx, cs);
   pco_encode_ir(pco_ctx, cs);

   result = pvr_pcache_slot_set(&obj->slots[MESA_SHADER_COMPUTE], cs);
   if (result != VK_SUCCESS)
      goto err_free_build_context;

   if (pCreateInfo->flags & VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR ||
       compute_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR) {
      struct pvr_stats stats = pco_get_pvr_stats(cs);
      compute_pipeline->cs_stats =
         vk_zalloc2(&device->vk.alloc,
                    allocator,
                    sizeof(stats),
                    8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!compute_pipeline->cs_stats) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free_build_context;
      }

      memcpy(compute_pipeline->cs_stats, &stats, sizeof(stats));
   }

   if (pCreateInfo->flags &
          VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR ||
       compute_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
      compute_pipeline->cs_nir_str = nir_shader_as_str(nir, NULL);
   }

   result = VK_SUCCESS;

err_free_build_context:
   pvr_pipeline_destroy_shader_data(&shader_data, false);
   ralloc_free(shader_mem_ctx);
   return result;
}

/* Uploads a compiled compute shader and builds its programs; the same for a
 * fresh compile and a cache hit.
 */
static VkResult
pvr_compute_pipeline_instantiate(struct pvr_device *const device,
                                 const VkAllocationCallbacks *const allocator,
                                 struct pvr_compute_pipeline *const compute_pipeline,
                                 const struct pvr_pcache_obj *obj)
{
   const struct pvr_pcache_slot *cs = obj->slots[MESA_SHADER_COMPUTE];
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);

   pvr_pco_data_copy(&compute_pipeline->cs_data, &cs->data);

   return pvr_gpu_upload_usc(device,
                             cs->binary,
                             cs->size,
                             cache_line_size,
                             &compute_pipeline->shader_state.shader_bo);
}


/* The compute counterpart of pvr_graphics_pipeline_key: the stage, the
 * layout and the device features compilation reads.
 */
static void pvr_compute_pipeline_key(const struct pvr_device *device,
                                     const VkComputePipelineCreateInfo *info,
                                     const struct pvr_compute_pipeline *cs,
                                     blake3_hash key)
{
   const struct vk_pipeline_layout *layout = cs->base.layout;
   const VkPipelineCreateFlags2KHR flags =
      cs->base.pipeline_flags &
      VK_PIPELINE_CREATE_2_VIEW_INDEX_FROM_DEVICE_INDEX_BIT_KHR;
   struct vk_pipeline_robustness_state rs;
   unsigned char stage_hash[BLAKE3_KEY_LEN];
   struct mesa_blake3 ctx;

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "pvr-cs", 6);
   PVR_HASH(&ctx, flags);

   vk_pipeline_robustness_state_fill(&device->vk.robustness_state,
                                     &rs,
                                     info->pNext,
                                     info->stage.pNext);
   vk_pipeline_hash_shader_stage(flags, &info->stage, &rs, stage_hash);
   _mesa_blake3_update(&ctx, stage_hash, sizeof(stage_hash));

   PVR_HASH(&ctx, layout->set_count);
   for (uint32_t s = 0; s < layout->set_count; s++) {
      static const blake3_hash none = { 0 };
      const struct vk_descriptor_set_layout *set = layout->set_layouts[s];
      _mesa_blake3_update(&ctx, set ? set->blake3 : none, sizeof(blake3_hash));
   }
   PVR_HASH(&ctx, layout->push_range_count);
   for (uint32_t r = 0; r < layout->push_range_count; r++)
      PVR_HASH(&ctx, layout->push_ranges[r]);

   const bool features[] = {
      device->vk.enabled_features.nullDescriptor,
      device->vk.enabled_features.image2DViewOf3D,
      device->vk.enabled_features.sampler2DViewOf3D,
      pvr_pipeline_no_border_blend(device, info),
      device->vk.enabled_features.nonSeamlessCubeMap,
   };
   _mesa_blake3_update(&ctx, features, sizeof(features));

   _mesa_blake3_final(&ctx, key);
}

static VkResult
pvr_compute_pipeline_compile(struct pvr_device *const device,
                             struct vk_pipeline_cache *cache,
                             const VkComputePipelineCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *const allocator,
                             struct pvr_compute_pipeline *const compute_pipeline)
{
   const VkPipelineCreateFlags capture =
      VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
      VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
   struct pvr_pcache_obj *obj = NULL;
   blake3_hash key;
   VkResult result;

   const bool app_cache = cache != NULL;
   if (!cache)
      cache = device->vk.mem_cache;
   const VkPipelineCreateFlags2KHR capture2 =
      VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR |
      VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
   if ((pCreateInfo->flags & capture) ||
       (compute_pipeline->base.pipeline_flags & capture2) ||
       (device->cache_disable & PVR_CACHE_DISABLE_PIPELINES))
      cache = NULL;

   pvr_compute_pipeline_key(device, pCreateInfo, compute_pipeline, key);
   memcpy(&compute_pipeline->base.cache_key_prefix,
          key,
          sizeof(compute_pipeline->base.cache_key_prefix));

   if (cache) {
      struct vk_pipeline_cache_object *object =
         vk_pipeline_cache_lookup_object(cache,
                                         key,
                                         sizeof(key),
                                         &pvr_pcache_obj_ops,
                                         NULL);
      if (object) {
         obj = container_of(object, struct pvr_pcache_obj, base);
         compute_pipeline->base.cache_hit = true;
         compute_pipeline->base.app_cache_hit = app_cache;
      }
   }

   if (!obj && cache) {
      obj = pvr_pcache_shared_lookup(device, key);
      if (obj) {
         compute_pipeline->base.cache_hit = true;
         obj = container_of(vk_pipeline_cache_add_object(cache, &obj->base),
                            struct pvr_pcache_obj,
                            base);
      }
   }

   if (!obj) {
      if (vk_compute_pipeline_create_flags(pCreateInfo) &
          VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)
         return VK_PIPELINE_COMPILE_REQUIRED;

      obj = pvr_pcache_obj_create(device, key);
      if (!obj)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      result = pvr_compute_pipeline_build(device,
                                          pCreateInfo,
                                          allocator,
                                          compute_pipeline,
                                          obj);
      if (result != VK_SUCCESS) {
         vk_pipeline_cache_object_unref(&device->vk, &obj->base);
         return result;
      }

      if (cache) {
         obj = pvr_pcache_shared_add(device, obj);
         obj = container_of(vk_pipeline_cache_add_object(cache, &obj->base),
                            struct pvr_pcache_obj,
                            base);
      }
   }

   /* A graphics object under a colliding key has no compute slot. */
   if (!obj->slots[MESA_SHADER_COMPUTE]) {
      vk_pipeline_cache_object_unref(&device->vk, &obj->base);
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   result = pvr_compute_pipeline_instantiate(device,
                                             allocator,
                                             compute_pipeline,
                                             obj);
   vk_pipeline_cache_object_unref(&device->vk, &obj->base);

   return result;
}


static void
pvr_rendering_info_setup(const VkGraphicsPipelineCreateInfo *const info,
                         struct vk_multiview_state *mv,
                         struct vk_render_pass_state *rp)
{
   const VkPipelineRenderingCreateInfo *ri =
      vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);

   if (!ri) {
      /* From the Vulkan spec for VkPipelineRenderingCreateInfo:
       *
       *    "if this structure is not specified, and the pipeline does not
       * include a VkRenderPass, viewMask and colorAttachmentCount are 0, and
       *     depthAttachmentFormat and stencilAttachmentFormat are
       *     VK_FORMAT_UNDEFINED.
       */
      *mv = (struct vk_multiview_state) {
         .view_mask = 0,
      };
      *rp = (struct vk_render_pass_state){
         .attachments = 0,
         .color_attachment_count = 0,
         .depth_attachment_format = VK_FORMAT_UNDEFINED,
         .stencil_attachment_format = VK_FORMAT_UNDEFINED,
      };

      return;
   }

   mv->view_mask = ri->viewMask;
   rp->attachments = 0;

   rp->color_attachment_count = ri->colorAttachmentCount;
   for (int i = 0; i < ri->colorAttachmentCount; i++) {
      rp->color_attachment_formats[i] = ri->pColorAttachmentFormats[i];
      if (rp->color_attachment_formats[i] != VK_FORMAT_UNDEFINED)
         rp->attachments |= MESA_VK_RP_ATTACHMENT_COLOR_BIT(i);
   }

   rp->depth_attachment_format = ri->depthAttachmentFormat;
   if (ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED)
      rp->attachments |= MESA_VK_RP_ATTACHMENT_DEPTH_BIT;

   rp->stencil_attachment_format = ri->stencilAttachmentFormat;
   if (ri->stencilAttachmentFormat != VK_FORMAT_UNDEFINED)
      rp->attachments |= MESA_VK_RP_ATTACHMENT_STENCIL_BIT;
}

static void
pvr_create_renderpass_state(const VkGraphicsPipelineCreateInfo *const info,
                            struct vk_multiview_state *mv,
                            struct vk_render_pass_state *rp)
{
   if (!info->renderPass)
      return pvr_rendering_info_setup(info, mv, rp);

   VK_FROM_HANDLE(pvr_render_pass, pass, info->renderPass);
   const struct pvr_render_subpass *const subpass =
      &pass->subpasses[info->subpass];
   enum vk_rp_attachment_flags attachments = 0;

   assert(info->subpass < pass->subpass_count);

   for (uint32_t i = 0; i < subpass->color_count; i++) {
      if (subpass->color_attachments[i] == VK_ATTACHMENT_UNUSED)
         continue;

      if (pass->attachments[subpass->color_attachments[i]].aspects)
         attachments |= MESA_VK_RP_ATTACHMENT_COLOR_0_BIT << i;
   }

   if (subpass->depth_stencil_attachment != VK_ATTACHMENT_UNUSED) {
      VkImageAspectFlags ds_aspects =
         pass->attachments[subpass->depth_stencil_attachment].aspects;
      if (ds_aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
         attachments |= MESA_VK_RP_ATTACHMENT_DEPTH_BIT;
      if (ds_aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
         attachments |= MESA_VK_RP_ATTACHMENT_STENCIL_BIT;
   }

   *rp = (struct vk_render_pass_state){
      .attachments = attachments,
   };
   *mv = (struct vk_multiview_state){
      /* Single-view subpasses carry a mask of 1; that is not multiview. */
      .view_mask = pass->multiview_enabled ? subpass->view_mask : 0,
   };
}

/******************************************************************************
   Graphics pipeline libraries
 ******************************************************************************/

/* A library compiles nothing: it keeps its state and copies of its stages,
 * and the pipeline linking it compiles everything as one.
 */
static void pvr_copy_shader_stage(void *mem_ctx,
                                  VkPipelineShaderStageCreateInfo *dst,
                                  const VkPipelineShaderStageCreateInfo *src)
{
   const void *code = NULL;
   size_t code_size = 0;

   if (src->module != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_shader_module, module, src->module);
      code = module->data;
      code_size = module->size;
   } else {
      const VkShaderModuleCreateInfo *module_info =
         vk_find_struct_const(src->pNext, SHADER_MODULE_CREATE_INFO);
      if (module_info) {
         code = module_info->pCode;
         code_size = module_info->codeSize;
      }
   }

   *dst = *src;
   dst->module = VK_NULL_HANDLE;
   dst->pNext = NULL;
   dst->pName = ralloc_strdup(mem_ctx, src->pName);

   VkShaderModuleCreateInfo *module_copy =
      rzalloc(mem_ctx, VkShaderModuleCreateInfo);
   module_copy->sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
   module_copy->codeSize = code_size;
   module_copy->pCode = ralloc_memdup(mem_ctx, code, code_size);
   dst->pNext = module_copy;

   const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup =
      vk_find_struct_const(
         src->pNext,
         PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
   if (subgroup) {
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *copy =
         ralloc_memdup(mem_ctx, subgroup, sizeof(*subgroup));
      copy->pNext = dst->pNext;
      dst->pNext = copy;
   }

   const VkPipelineRobustnessCreateInfoEXT *robustness =
      vk_find_struct_const(src->pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
   if (robustness) {
      VkPipelineRobustnessCreateInfoEXT *copy =
         ralloc_memdup(mem_ctx, robustness, sizeof(*robustness));
      copy->pNext = dst->pNext;
      dst->pNext = copy;
   }

   if (src->pSpecializationInfo) {
      const VkSpecializationInfo *spec = src->pSpecializationInfo;
      VkSpecializationInfo *copy = rzalloc(mem_ctx, VkSpecializationInfo);

      copy->mapEntryCount = spec->mapEntryCount;
      copy->pMapEntries =
         ralloc_memdup(mem_ctx,
                       spec->pMapEntries,
                       spec->mapEntryCount * sizeof(*spec->pMapEntries));
      copy->dataSize = spec->dataSize;
      copy->pData = ralloc_memdup(mem_ctx, spec->pData, spec->dataSize);
      dst->pSpecializationInfo = copy;
   }
}

static VkPipelineRenderingCreateInfo *
pvr_copy_rendering_info(void *mem_ctx, const VkPipelineRenderingCreateInfo *ri)
{
   VkPipelineRenderingCreateInfo *copy = ralloc_memdup(mem_ctx, ri, sizeof(*ri));

   copy->pNext = NULL;
   copy->pColorAttachmentFormats =
      ralloc_memdup(mem_ctx,
                    ri->pColorAttachmentFormats,
                    ri->colorAttachmentCount * sizeof(VkFormat));
   return copy;
}

static void pvr_graphics_library_take(struct pvr_graphics_library *lib,
                                      struct vk_graphics_pipeline_state *state,
                                      const struct pvr_graphics_library *src)
{
   vk_graphics_pipeline_state_merge(state, &src->state);
   lib->lib_flags |= src->lib_flags;

   for (uint32_t s = 0; s < src->stage_count; s++) {
      pvr_copy_shader_stage(lib->mem_ctx,
                            &lib->stages[lib->stage_count++],
                            &src->stages[s]);
   }

   if (src->render_pass) {
      lib->render_pass = src->render_pass;
      lib->subpass = src->subpass;
   }

   if (src->rendering && !lib->rendering)
      lib->rendering = pvr_copy_rendering_info(lib->mem_ctx, src->rendering);
}

static void pvr_graphics_library_destroy(struct pvr_device *device,
                                         const VkAllocationCallbacks *allocator,
                                         struct pvr_graphics_library *lib)
{
   vk_free2(&device->vk.alloc, allocator, lib->state_mem);
   ralloc_free(lib->mem_ctx);
   pvr_pipeline_finish(device, &lib->base);
   vk_free2(&device->vk.alloc, allocator, lib);
}

static void pvr_layout_union_add(const struct vk_pipeline_layout *layout,
                                 VkDescriptorSetLayout *sets,
                                 uint32_t *set_count,
                                 VkPushConstantRange *ranges,
                                 uint32_t *range_count)
{
   if (!layout)
      return;

   for (uint32_t s = 0; s < layout->set_count; s++) {
      if (!sets[s] && layout->set_layouts[s]) {
         sets[s] = vk_descriptor_set_layout_to_handle(layout->set_layouts[s]);
         *set_count = MAX2(*set_count, s + 1);
      }
   }

   for (uint32_t r = 0; r < layout->push_range_count; r++) {
      uint32_t i;
      for (i = 0; i < *range_count; i++) {
         if (!memcmp(&ranges[i], &layout->push_ranges[r], sizeof(ranges[i])))
            break;
      }
      if (i == *range_count && i < MESA_VK_MAX_PUSH_CONSTANT_RANGES - 1)
         ranges[(*range_count)++] = layout->push_ranges[r];
   }
}

/* Independent-set libraries each carry only the sets their stages use; the
 * pipeline gets the union. *owned is set when a new layout was made.
 */
static VkResult
pvr_library_layout(struct pvr_device *device,
                   VkPipelineLayout base,
                   const VkPipelineLibraryCreateInfoKHR *lib_info,
                   VkPipelineLayout *layout_out,
                   bool *owned)
{
   VkDescriptorSetLayout sets[MESA_VK_MAX_DESCRIPTOR_SETS] = { 0 };
   VkPushConstantRange ranges[MESA_VK_MAX_PUSH_CONSTANT_RANGES];
   struct vk_pipeline_layout *only = vk_pipeline_layout_from_handle(base);
   uint32_t set_count = 0, range_count = 0;
   bool distinct = false;

   *owned = false;

   for (uint32_t l = 0; lib_info && l < lib_info->libraryCount; l++) {
      VK_FROM_HANDLE(pvr_pipeline, src, lib_info->pLibraries[l]);
      if (!src->layout || src->layout == only)
         continue;
      if (only)
         distinct = true;
      else
         only = src->layout;
   }

   if (!distinct) {
      *layout_out = vk_pipeline_layout_to_handle(only);
      return VK_SUCCESS;
   }

   pvr_layout_union_add(vk_pipeline_layout_from_handle(base),
                        sets, &set_count, ranges, &range_count);
   for (uint32_t l = 0; l < lib_info->libraryCount; l++) {
      VK_FROM_HANDLE(pvr_pipeline, src, lib_info->pLibraries[l]);
      pvr_layout_union_add(src->layout, sets, &set_count, ranges, &range_count);
   }

   const VkPipelineLayoutCreateInfo create_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .flags = VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT,
      .setLayoutCount = set_count,
      .pSetLayouts = sets,
      .pushConstantRangeCount = range_count,
      .pPushConstantRanges = ranges,
   };
   struct vk_pipeline_layout *layout =
      vk_pipeline_layout_zalloc(&device->vk, sizeof(*layout), &create_info);
   if (!layout)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   *layout_out = vk_pipeline_layout_to_handle(layout);
   *owned = true;
   return VK_SUCCESS;
}

static VkResult
pvr_graphics_library_create(struct pvr_device *device,
                            const VkGraphicsPipelineCreateInfo *info,
                            const VkAllocationCallbacks *allocator,
                            VkPipeline *pipeline_out)
{
   const VkPipelineLibraryCreateInfoKHR *lib_info =
      vk_find_struct_const(info->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   const VkGraphicsPipelineLibraryCreateInfoEXT *gpl_info =
      vk_find_struct_const(info->pNext,
                           GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
   struct vk_graphics_pipeline_all_state all_state;
   struct vk_graphics_pipeline_state state = { 0 };
   struct vk_multiview_state mv_state;
   struct vk_render_pass_state rp_state;
   VkPipelineLayout layout = info->layout;
   const int64_t start = os_time_get_nano();
   VkResult result;

   struct pvr_graphics_library *lib =
      vk_zalloc2(&device->vk.alloc,
                 allocator,
                 sizeof(*lib),
                 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!lib)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   bool layout_owned;
   result = pvr_library_layout(device, info->layout, lib_info, &layout,
                               &layout_owned);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, allocator, lib);
      return result;
   }

   pvr_pipeline_init(device,
                     PVR_PIPELINE_TYPE_GRAPHICS_LIBRARY,
                     layout,
                     vk_graphics_pipeline_create_flags(info),
                     &lib->base);
   if (layout_owned)
      vk_pipeline_layout_unref(&device->vk, lib->base.layout);
   lib->mem_ctx = ralloc_context(NULL);

   for (uint32_t l = 0; lib_info && l < lib_info->libraryCount; l++) {
      VK_FROM_HANDLE(pvr_pipeline, src, lib_info->pLibraries[l]);
      pvr_graphics_library_take(lib, &state, to_pvr_graphics_library(src));
   }

   if (gpl_info)
      lib->lib_flags |= gpl_info->flags;

   pvr_create_renderpass_state(info, &mv_state, &rp_state);

   result = vk_graphics_pipeline_state_fill(&device->vk,
                                            &state,
                                            info,
                                            &mv_state,
                                            &rp_state,
                                            0,
                                            &all_state,
                                            NULL,
                                            0,
                                            NULL);
   if (result != VK_SUCCESS)
      goto err_destroy;

   result = vk_graphics_pipeline_state_copy(&device->vk,
                                            &lib->state,
                                            &state,
                                            allocator,
                                            VK_SYSTEM_ALLOCATION_SCOPE_OBJECT,
                                            &lib->state_mem);
   if (result != VK_SUCCESS)
      goto err_destroy;

   for (uint32_t i = 0; i < info->stageCount; i++) {
      if (!(state.shader_stages & info->pStages[i].stage))
         continue;

      pvr_copy_shader_stage(lib->mem_ctx,
                            &lib->stages[lib->stage_count++],
                            &info->pStages[i]);
   }

   if (gpl_info &&
       (gpl_info->flags &
        (VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT |
         VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT))) {
      if (info->renderPass) {
         lib->render_pass = info->renderPass;
         lib->subpass = info->subpass;
      } else {
         const VkPipelineRenderingCreateInfo *ri =
            vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);
         if (ri && !lib->rendering)
            lib->rendering = pvr_copy_rendering_info(lib->mem_ctx, ri);
      }
   }

   pvr_pipeline_creation_feedback(info->pNext, false, start);

   *pipeline_out = pvr_pipeline_to_handle(&lib->base);
   return VK_SUCCESS;

err_destroy:
   pvr_graphics_library_destroy(device, allocator, lib);
   return result;
}

/* The create info a linked pipeline compiles from: the libraries' stages,
 * render pass or rendering info, and layout, with their state merged.
 */
static const VkGraphicsPipelineCreateInfo *
pvr_link_create_info(const VkGraphicsPipelineCreateInfo *info,
                     const VkPipelineLibraryCreateInfoKHR *lib_info,
                     struct vk_graphics_pipeline_state *state,
                     VkGraphicsPipelineCreateInfo *linked,
                     VkPipelineShaderStageCreateInfo *stages,
                     VkPipelineRenderingCreateInfo *rendering)
{
   const bool has_rendering =
      vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);
   bool rendering_added = false;
   uint32_t count = 0;

   *linked = *info;

   for (uint32_t l = 0; l < lib_info->libraryCount; l++) {
      VK_FROM_HANDLE(pvr_pipeline, pipeline, lib_info->pLibraries[l]);
      const struct pvr_graphics_library *lib =
         to_pvr_graphics_library(pipeline);

      vk_graphics_pipeline_state_merge(state, &lib->state);

      for (uint32_t s = 0; s < lib->stage_count; s++)
         stages[count++] = lib->stages[s];

      if (!linked->renderPass && lib->render_pass) {
         linked->renderPass = lib->render_pass;
         linked->subpass = lib->subpass;
      }

      if (!has_rendering && !rendering_added && lib->rendering) {
         *rendering = *lib->rendering;
         rendering->pNext = linked->pNext;
         linked->pNext = rendering;
         rendering_added = true;
      }
   }

   for (uint32_t i = 0; i < info->stageCount; i++)
      stages[count++] = info->pStages[i];

   linked->stageCount = count;
   linked->pStages = stages;

   return linked;
}


/******************************************************************************
   Dynamic vertex input
 ******************************************************************************/

/* Vertex input reaches the vertex shader and its PDS programs, so such a
 * pipeline keeps copies of its create info and compiles per vertex input.
 * The tile layout follows the rendering colour formats, so a dynamic
 * rendering pipeline keeps them too, for a render whose formats differ.
 */
struct pvr_vi_deferred {
   simple_mtx_t mtx;
   struct hash_table *variants;

   struct vk_graphics_pipeline_state state;
   void *state_mem;

   void *mem_ctx;
   uint32_t stage_count;
   VkPipelineShaderStageCreateInfo stages[MESA_SHADER_STAGES];
   VkRenderPass render_pass;
   uint32_t subpass;
   VkPipelineRenderingCreateInfo *rendering;
   VkPipelineRobustnessCreateInfoEXT *robustness;
   VkPipelineHintsPVR *hints;
   VkPipelineCreateFlags2KHR flags;
};

struct pvr_vi_variant {
   blake3_hash key;
   struct pvr_graphics_pipeline *pipeline;
};

static VkResult
pvr_vi_deferred_create(struct pvr_device *device,
                       const VkGraphicsPipelineCreateInfo *info,
                       const VkAllocationCallbacks *allocator,
                       const struct vk_graphics_pipeline_state *state,
                       struct pvr_graphics_pipeline *gfx_pipeline)
{
   const VkPipelineCreateFlags2KHR drop =
      VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR |
      VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR |
      VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR |
      VK_PIPELINE_CREATE_2_LINK_TIME_OPTIMIZATION_BIT_EXT |
      VK_PIPELINE_CREATE_2_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT;
   VkResult result;

   assert(info->stageCount <= MESA_SHADER_STAGES);

   struct pvr_vi_deferred *def =
      vk_zalloc2(&device->vk.alloc,
                 allocator,
                 sizeof(*def),
                 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!def)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_graphics_pipeline_state_copy(&device->vk,
                                            &def->state,
                                            state,
                                            allocator,
                                            VK_SYSTEM_ALLOCATION_SCOPE_OBJECT,
                                            &def->state_mem);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, allocator, def);
      return result;
   }

   def->variants =
      _mesa_hash_table_create(NULL, pvr_scache_key_hash, pvr_scache_key_equal);
   def->mem_ctx = ralloc_context(NULL);
   if (!def->variants || !def->mem_ctx) {
      _mesa_hash_table_destroy(def->variants, NULL);
      ralloc_free(def->mem_ctx);
      vk_free2(&device->vk.alloc, allocator, def->state_mem);
      vk_free2(&device->vk.alloc, allocator, def);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   simple_mtx_init(&def->mtx, mtx_plain);

   for (uint32_t i = 0; i < info->stageCount; i++) {
      pvr_copy_shader_stage(def->mem_ctx,
                            &def->stages[def->stage_count++],
                            &info->pStages[i]);
   }

   if (info->renderPass) {
      def->render_pass = info->renderPass;
      def->subpass = info->subpass;
   } else {
      const VkPipelineRenderingCreateInfo *ri =
         vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);
      if (ri)
         def->rendering = pvr_copy_rendering_info(def->mem_ctx, ri);
   }

   const VkPipelineRobustnessCreateInfoEXT *robustness =
      vk_find_struct_const(info->pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
   if (robustness) {
      def->robustness =
         ralloc_memdup(def->mem_ctx, robustness, sizeof(*robustness));
      def->robustness->pNext = NULL;
   }

   const VkPipelineHintsPVR *hints =
      __vk_find_struct((void *)info->pNext, VK_STRUCTURE_TYPE_PIPELINE_HINTS_PVR);
   if (hints) {
      def->hints = ralloc_memdup(def->mem_ctx, hints, sizeof(*hints));
      def->hints->pNext = NULL;
   }

   def->flags = gfx_pipeline->base.pipeline_flags & ~drop;
   gfx_pipeline->vi_deferred = def;

   return VK_SUCCESS;
}

static void pvr_vi_deferred_destroy(struct pvr_device *device,
                                    const VkAllocationCallbacks *allocator,
                                    struct pvr_vi_deferred *def)
{
   hash_table_foreach (def->variants, entry) {
      struct pvr_vi_variant *v = entry->data;
      pvr_graphics_pipeline_destroy(device, NULL, v->pipeline);
      free(v);
   }
   _mesa_hash_table_destroy(def->variants, NULL);
   simple_mtx_destroy(&def->mtx);

   ralloc_free(def->mem_ctx);
   vk_free2(&device->vk.alloc, allocator, def->state_mem);
   vk_free2(&device->vk.alloc, allocator, def);
}

/* A render pass may be destroyed after pipeline creation: compile against
 * the compatible one being drawn in.
 */
static VkResult
pvr_vi_variant_compile(struct pvr_device *device,
                       const struct pvr_graphics_pipeline *parent,
                       const struct vk_vertex_input_state *vi,
                       const struct pvr_render_pass *pass,
                       uint32_t color_count,
                       const VkFormat *color_formats,
                       struct pvr_graphics_pipeline **variant_out)
{
   const struct pvr_vi_deferred *def = parent->vi_deferred;
   VkVertexInputBindingDescription bindings[MESA_VK_MAX_VERTEX_BINDINGS];
   VkVertexInputAttributeDescription attribs[MESA_VK_MAX_VERTEX_ATTRIBUTES];
   VkResult result;

   /* Strides stay dynamic; the draw reads them. */
   VkPipelineVertexInputStateCreateInfo vi_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .pVertexBindingDescriptions = bindings,
      .pVertexAttributeDescriptions = attribs,
   };

   u_foreach_bit (b, vi->bindings_valid) {
      bindings[vi_info.vertexBindingDescriptionCount++] =
         (VkVertexInputBindingDescription){
            .binding = b,
            .stride = vi->bindings[b].stride,
            .inputRate = vi->bindings[b].input_rate,
         };
   }

   u_foreach_bit (a, vi->attributes_valid) {
      attribs[vi_info.vertexAttributeDescriptionCount++] =
         (VkVertexInputAttributeDescription){
            .location = a,
            .binding = vi->attributes[a].binding,
            .format = vi->attributes[a].format,
            .offset = vi->attributes[a].offset,
         };
   }

   VkPipelineCreateFlags2CreateInfoKHR flags_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
      .flags = def->flags,
   };
   VkPipelineRobustnessCreateInfoEXT robustness;
   VkPipelineHintsPVR hints;
   VkPipelineRenderingCreateInfo rendering;
   const void *next = &flags_info;

   if (def->robustness) {
      robustness = *def->robustness;
      robustness.pNext = next;
      next = &robustness;
   }

   if (def->hints) {
      hints = *def->hints;
      hints.pNext = next;
      next = &hints;
   }

   if (def->rendering) {
      rendering = *def->rendering;
      rendering.pNext = next;
      next = &rendering;

      if (color_formats) {
         rendering.colorAttachmentCount = color_count;
         rendering.pColorAttachmentFormats = color_formats;
      }
   }

   VkRenderPass render_pass = def->render_pass;
   if (render_pass && pass)
      render_pass = pvr_render_pass_to_handle((struct pvr_render_pass *)pass);

   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = next,
      .flags = (VkPipelineCreateFlags)def->flags,
      .stageCount = def->stage_count,
      .pStages = def->stages,
      .pVertexInputState = &vi_info,
      .layout = vk_pipeline_layout_to_handle(parent->base.layout),
      .renderPass = render_pass,
      .subpass = def->subpass,
   };

   struct vk_graphics_pipeline_state state = def->state;
   state.vi = vi;
   BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_VI);
   BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_VI_BINDINGS_VALID);

   /* Laid out as the render's attachments. One the pipeline has no format
    * for keeps its contents; one the render has no image for is not written.
    */
   struct vk_render_pass_state rp;
   struct vk_color_blend_state cb;
   if (color_formats && state.rp) {
      rp = *state.rp;
      rp.attachments &= ~MESA_VK_RP_ATTACHMENT_ANY_COLOR_BITS;
      rp.color_attachment_count = color_count;

      if (state.cb) {
         cb = *state.cb;
      } else {
         cb = (struct vk_color_blend_state){
            .color_write_enables =
               BITFIELD_MASK(MESA_VK_MAX_COLOR_ATTACHMENTS),
         };
      }
      cb.attachment_count = MAX2(cb.attachment_count, color_count);

      for (uint32_t i = 0; i < color_count; i++) {
         rp.color_attachment_formats[i] = color_formats[i];
         if (color_formats[i] == VK_FORMAT_UNDEFINED)
            continue;

         rp.attachments |= MESA_VK_RP_ATTACHMENT_COLOR_BIT(i);

         if (i < parent->rp_color_count &&
             parent->rp_color_formats[i] != VK_FORMAT_UNDEFINED) {
            if (!state.cb)
               cb.attachments[i].write_mask = 0xf;
            continue;
         }

         cb.attachments[i] = (struct vk_color_blend_attachment_state){
            .write_mask = 0,
         };
      }

      state.rp = &rp;
      state.cb = &cb;
   }

   struct pvr_graphics_pipeline *variant =
      vk_zalloc(&device->vk.alloc,
                sizeof(*variant),
                8,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!variant)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pvr_pipeline_init(device,
                     PVR_PIPELINE_TYPE_GRAPHICS,
                     info.layout,
                     parent->base.pipeline_flags,
                     &variant->base);

   variant->dynamic_state = parent->dynamic_state;
   memcpy(variant->stage_indices,
          parent->stage_indices,
          sizeof(variant->stage_indices));
   variant->tess.enabled = parent->tess.enabled;
   variant->gs.enabled = parent->gs.enabled;
   variant->gs.api = parent->gs.api;

   result = pvr_graphics_pipeline_compile(device,
                                          NULL,
                                          &info,
                                          NULL,
                                          variant,
                                          &state);
   if (result != VK_SUCCESS) {
      pvr_pipeline_finish(device, &variant->base);
      vk_free(&device->vk.alloc, variant);
      return result;
   }

   *variant_out = variant;
   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(graphics_pipeline_vi_variant)(
   struct pvr_device *device,
   const struct pvr_graphics_pipeline *pipeline,
   const struct vk_vertex_input_state *dyn_vi,
   const struct pvr_render_pass *pass,
   uint32_t color_count,
   const VkFormat *color_formats,
   struct pvr_vi_variant_cache *cache,
   const struct pvr_graphics_pipeline **variant_out)
{
   struct pvr_vi_deferred *def = pipeline->vi_deferred;
   struct vk_vertex_input_state vi_state;
   struct vk_vertex_input_state *const vi = &vi_state;
   uint8_t kbuf[PVR_VI_VARIANT_KEY_MAX];
   uint8_t *k = kbuf;
   blake3_hash key;

   memset(vi, 0, sizeof(*vi));
   if (pipeline->vi_dynamic) {
      vi->bindings_valid = dyn_vi->bindings_valid;
      vi->attributes_valid = dyn_vi->attributes_valid;
      u_foreach_bit (b, vi->bindings_valid) {
         vi->bindings[b].input_rate = dyn_vi->bindings[b].input_rate;
         vi->bindings[b].divisor = dyn_vi->bindings[b].divisor;
      }
      u_foreach_bit (a, vi->attributes_valid)
         vi->attributes[a] = dyn_vi->attributes[a];
   } else if (def->state.vi) {
      *vi = *def->state.vi;
   }

   /* Only the valid entries are hashed. */
   memcpy(k, &vi->bindings_valid, sizeof(uint32_t));
   k += sizeof(uint32_t);
   memcpy(k, &vi->attributes_valid, sizeof(uint32_t));
   k += sizeof(uint32_t);
   u_foreach_bit (b, vi->bindings_valid) {
      const struct vk_vertex_binding_state binding = {
         .input_rate = vi->bindings[b].input_rate,
         .divisor = vi->bindings[b].divisor,
      };
      memcpy(k, &binding, sizeof(binding));
      k += sizeof(binding);
   }
   u_foreach_bit (a, vi->attributes_valid) {
      memcpy(k, &vi->attributes[a], sizeof(vi->attributes[a]));
      k += sizeof(vi->attributes[a]);
   }
   const uint32_t kcount = color_formats ? color_count : UINT32_MAX;
   memcpy(k, &kcount, sizeof(kcount));
   k += sizeof(kcount);
   if (color_formats) {
      assert(color_count <= PVR_MAX_COLOR_ATTACHMENTS);
      memcpy(k, color_formats, color_count * sizeof(VkFormat));
      k += color_count * sizeof(VkFormat);
   }
   const uint32_t klen = k - kbuf;

   if (cache) {
      for (unsigned i = 0; i < PVR_VI_VARIANT_CACHE_ENTRIES; i++) {
         if (cache->e[i].pipeline == pipeline &&
             cache->e[i].serial == pipeline->base.serial &&
             cache->e[i].key_len == klen &&
             !memcmp(cache->e[i].key, kbuf, klen)) {
            *variant_out = cache->e[i].variant;
            return VK_SUCCESS;
         }
      }
   }

   _mesa_blake3_compute(kbuf, klen, key);

   simple_mtx_lock(&def->mtx);
   struct hash_entry *entry = _mesa_hash_table_search(def->variants, key);
   simple_mtx_unlock(&def->mtx);

   if (entry) {
      *variant_out = ((struct pvr_vi_variant *)entry->data)->pipeline;
      goto out_cache;
   }

   struct pvr_vi_variant *v = malloc(sizeof(*v));
   if (!v)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   memcpy(v->key, key, sizeof(key));
   VkResult result = pvr_vi_variant_compile(device,
                                            pipeline,
                                            vi,
                                            pass,
                                            color_count,
                                            color_formats,
                                            &v->pipeline);
   if (result != VK_SUCCESS) {
      free(v);
      return result;
   }

   simple_mtx_lock(&def->mtx);
   entry = _mesa_hash_table_search(def->variants, key);
   if (entry) {
      /* Another recording thread compiled it first. */
      pvr_graphics_pipeline_destroy(device, NULL, v->pipeline);
      free(v);
      v = entry->data;
   } else {
      _mesa_hash_table_insert(def->variants, v->key, v);
   }
   simple_mtx_unlock(&def->mtx);

   *variant_out = v->pipeline;

out_cache:
   if (cache) {
      const unsigned i = cache->next++ % PVR_VI_VARIANT_CACHE_ENTRIES;
      cache->e[i].pipeline = pipeline;
      cache->e[i].serial = pipeline->base.serial;
      cache->e[i].variant = *variant_out;
      cache->e[i].key_len = klen;
      memcpy(cache->e[i].key, kbuf, klen);
   }
   return VK_SUCCESS;
}

static VkResult
pvr_graphics_pipeline_init(struct pvr_device *device,
                           struct vk_pipeline_cache *cache,
                           const VkGraphicsPipelineCreateInfo *pCreateInfo,
                           const VkAllocationCallbacks *allocator,
                           struct pvr_graphics_pipeline *gfx_pipeline)
{
   struct vk_dynamic_graphics_state *const dynamic_state =
      &gfx_pipeline->dynamic_state;
   struct vk_graphics_pipeline_all_state all_state;
   struct vk_graphics_pipeline_state state = { 0 };
   struct vk_multiview_state mv_state;
   struct vk_render_pass_state rp_state;
   VkGraphicsPipelineCreateInfo linked;
   VkPipelineShaderStageCreateInfo linked_stages[MESA_SHADER_STAGES * 2];
   VkPipelineRenderingCreateInfo linked_rendering;
   VkResult result;

   gfx_pipeline->base.pipeline_flags =
      vk_graphics_pipeline_create_flags(pCreateInfo);

   const VkPipelineLibraryCreateInfoKHR *lib_info =
      vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   if (lib_info && lib_info->libraryCount) {
      pCreateInfo = pvr_link_create_info(pCreateInfo,
                                         lib_info,
                                         &state,
                                         &linked,
                                         linked_stages,
                                         &linked_rendering);
   }

   pvr_create_renderpass_state(pCreateInfo, &mv_state, &rp_state);

   VkPipelineLayout layout;
   bool layout_owned;
   result = pvr_library_layout(device, pCreateInfo->layout, lib_info, &layout,
                               &layout_owned);
   if (result != VK_SUCCESS)
      return result;

   pvr_pipeline_init(device,
                     PVR_PIPELINE_TYPE_GRAPHICS,
                     layout,
                     vk_graphics_pipeline_create_flags(pCreateInfo),
                     &gfx_pipeline->base);
   if (layout_owned)
      vk_pipeline_layout_unref(&device->vk, gfx_pipeline->base.layout);

   result = vk_graphics_pipeline_state_fill(&device->vk,
                                            &state,
                                            pCreateInfo,
                                            &mv_state,
                                            &rp_state,
                                            0,
                                            &all_state,
                                            NULL,
                                            0,
                                            NULL);
   if (result != VK_SUCCESS)
      goto err_pipeline_finish;

   gfx_pipeline->view_mask = state.mv ? state.mv->view_mask : 0;

   vk_dynamic_graphics_state_init(dynamic_state);

   /* Load static state into base dynamic state holder. */
   vk_dynamic_graphics_state_fill(dynamic_state, &state);

   /* The value of ms.rasterization_samples is undefined when
    * rasterizer_discard_enable is set, but we need a specific value.
    * Fill that in here.
    */
   if (state.rs->rasterizer_discard_enable)
      dynamic_state->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;

   memset(gfx_pipeline->stage_indices, ~0, sizeof(gfx_pipeline->stage_indices));

   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      VkShaderStageFlagBits vk_stage = pCreateInfo->pStages[i].stage;
      mesa_shader_stage gl_stage = vk_to_mesa_shader_stage(vk_stage);
      /* From the Vulkan 1.2.192 spec for VkPipelineShaderStageCreateInfo:
       *
       *    "stage must not be VK_SHADER_STAGE_ALL_GRAPHICS,
       *    or VK_SHADER_STAGE_ALL."
       *
       * So we don't handle that.
       *
       * Tessellation and geometry stages are emulated through poly.
       */
      switch (pCreateInfo->pStages[i].stage) {
      case VK_SHADER_STAGE_VERTEX_BIT:
      case VK_SHADER_STAGE_FRAGMENT_BIT:
         gfx_pipeline->stage_indices[gl_stage] = i;
         break;
      case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
      case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
         gfx_pipeline->stage_indices[gl_stage] = i;
         gfx_pipeline->tess.enabled = true;
         break;
      case VK_SHADER_STAGE_GEOMETRY_BIT:
         gfx_pipeline->stage_indices[gl_stage] = i;
         gfx_pipeline->gs.enabled = true;
         gfx_pipeline->gs.api = true;
         break;
      default:
         UNREACHABLE("Unsupported stage.");
      }
   }

   /* Only a geometry shader writes other streams: without one, a
    * rasterization stream other than 0 rasterizes nothing.
    */
   if (state.rs && state.rs->rasterization_stream != 0 && !gfx_pipeline->gs.api)
      dynamic_state->rs.rasterizer_discard_enable = true;

   if (!pCreateInfo->renderPass && state.rp &&
       state.rp->color_attachment_count <= PVR_MAX_COLOR_ATTACHMENTS) {
      gfx_pipeline->rp_dynamic = true;
      gfx_pipeline->rp_color_count = state.rp->color_attachment_count;
      memcpy(gfx_pipeline->rp_color_formats,
             state.rp->color_attachment_formats,
             state.rp->color_attachment_count * sizeof(VkFormat));
   }

   /* Compiled at draw time, once the vertex input is known. */
   if (BITSET_TEST(state.dynamic, MESA_VK_DYNAMIC_VI)) {
      gfx_pipeline->vi_dynamic = true;
      result = pvr_vi_deferred_create(device,
                                      pCreateInfo,
                                      allocator,
                                      &state,
                                      gfx_pipeline);
      if (result != VK_SUCCESS)
         goto err_pipeline_finish;

      return VK_SUCCESS;
   }

   /* A linked pipeline's vertex input lives in its library's state. */
   VkVertexInputBindingDescription vi_bindings[MESA_VK_MAX_VERTEX_BINDINGS];
   VkVertexInputAttributeDescription vi_attribs[MESA_VK_MAX_VERTEX_ATTRIBUTES];
   VkPipelineVertexInputStateCreateInfo vi_info;
   if (pCreateInfo == &linked && !linked.pVertexInputState && state.vi) {
      vi_info = (VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
         .pVertexBindingDescriptions = vi_bindings,
         .pVertexAttributeDescriptions = vi_attribs,
      };

      u_foreach_bit (b, state.vi->bindings_valid) {
         vi_bindings[vi_info.vertexBindingDescriptionCount++] =
            (VkVertexInputBindingDescription){
               .binding = b,
               .stride = state.vi->bindings[b].stride,
               .inputRate = state.vi->bindings[b].input_rate,
            };
      }

      u_foreach_bit (a, state.vi->attributes_valid) {
         vi_attribs[vi_info.vertexAttributeDescriptionCount++] =
            (VkVertexInputAttributeDescription){
               .location = a,
               .binding = state.vi->attributes[a].binding,
               .format = state.vi->attributes[a].format,
               .offset = state.vi->attributes[a].offset,
            };
      }

      linked.pVertexInputState = &vi_info;
   }

   /* Kept for a render whose attachments differ from the pipeline's. */
   if (gfx_pipeline->rp_dynamic &&
       device->vk.enabled_features.dynamicRenderingUnusedAttachments) {
      result = pvr_vi_deferred_create(device,
                                      pCreateInfo,
                                      allocator,
                                      &state,
                                      gfx_pipeline);
      if (result != VK_SUCCESS)
         goto err_pipeline_finish;
   }

   /* Compiles and uploads shaders and PDS programs. */
   result = pvr_graphics_pipeline_compile(device,
                                          cache,
                                          pCreateInfo,
                                          allocator,
                                          gfx_pipeline,
                                          &state);
   if (result != VK_SUCCESS) {
      if (gfx_pipeline->vi_deferred) {
         pvr_vi_deferred_destroy(device, allocator, gfx_pipeline->vi_deferred);
         gfx_pipeline->vi_deferred = NULL;
      }
      goto err_pipeline_finish;
   }

   return VK_SUCCESS;

err_pipeline_finish:
   pvr_pipeline_finish(device, &gfx_pipeline->base);

   return result;
}


/* If allocator == NULL, the internal one will be used. */
static VkResult
pvr_graphics_pipeline_create(struct pvr_device *device,
                             struct vk_pipeline_cache *cache,
                             const VkGraphicsPipelineCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *allocator,
                             VkPipeline *const pipeline_out)
{
   struct pvr_graphics_pipeline *gfx_pipeline;
   VkResult result;

   gfx_pipeline = vk_zalloc2(&device->vk.alloc,
                             allocator,
                             sizeof(*gfx_pipeline),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!gfx_pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const int64_t start = os_time_get_nano();

   /* Compiles and uploads shaders and PDS programs too. */
   result = pvr_graphics_pipeline_init(device,
                                       cache,
                                       pCreateInfo,
                                       allocator,
                                       gfx_pipeline);

   if (PVR_IS_DEBUG_SET(PCACHE)) {
      mesa_logi("pvr pcache: gfx %s %08x %s %" PRId64 " us",
                gfx_pipeline->base.cache_hit ? "hit" : "miss",
                gfx_pipeline->base.cache_key_prefix,
                cache ? "app" : "none",
                (os_time_get_nano() - start) / 1000);
   }

   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, allocator, gfx_pipeline);
      return result;
   }

   pvr_pipeline_creation_feedback(pCreateInfo->pNext,
                                  gfx_pipeline->base.app_cache_hit,
                                  start);

   *pipeline_out = pvr_pipeline_to_handle(&gfx_pipeline->base);

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(CreateGraphicsPipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkGraphicsPipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkPipelineCreateFlags2KHR flags =
         vk_graphics_pipeline_create_flags(&pCreateInfos[i]);
      const VkResult local_result =
         (flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR)
            ? pvr_graphics_library_create(device,
                                          &pCreateInfos[i],
                                          pAllocator,
                                          &pPipelines[i])
            : pvr_graphics_pipeline_create(device,
                                           cache,
                                           &pCreateInfos[i],
                                           pAllocator,
                                           &pPipelines[i]);
      if (local_result != VK_SUCCESS) {
         result = local_result;
         pPipelines[i] = VK_NULL_HANDLE;

         if (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {
            for (uint32_t j = i + 1; j < createInfoCount; j++)
               pPipelines[j] = VK_NULL_HANDLE;
            break;
         }
      }
   }

   return result;
}

/*****************************************************************************
   Other functions
*****************************************************************************/

void PVR_PER_ARCH(DestroyPipeline)(VkDevice _device,
                                   VkPipeline _pipeline,
                                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_pipeline, pipeline, _pipeline);
   VK_FROM_HANDLE(pvr_device, device, _device);

   if (!pipeline)
      return;

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      pvr_graphics_pipeline_destroy(device, pAllocator, gfx_pipeline);
      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      struct pvr_compute_pipeline *const compute_pipeline =
         to_pvr_compute_pipeline(pipeline);

      pvr_compute_pipeline_destroy(device, pAllocator, compute_pipeline);
      break;
   }

   case PVR_PIPELINE_TYPE_GRAPHICS_LIBRARY:
      pvr_graphics_library_destroy(device,
                                   pAllocator,
                                   to_pvr_graphics_library(pipeline));
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }
}

static uint32_t pvr_get_executable_count(struct pvr_pipeline *pipeline)
{
   uint32_t exe_count = 0;

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      if (gfx_pipeline->vi_dynamic)
         break;

      exe_count = 1;
      if (gfx_pipeline->stage_indices[MESA_SHADER_FRAGMENT] != ~0)
         exe_count++;
      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      /* Compute pipelines always only have one executable. */
      exe_count = 1;
      break;
   }

   case PVR_PIPELINE_TYPE_GRAPHICS_LIBRARY:
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return exe_count;
}

VkResult PVR_PER_ARCH(GetPipelineExecutableStatisticsKHR)(
   UNUSED VkDevice _device,
   const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pStatisticCount,
   VkPipelineExecutableStatisticKHR *pStatistics)
{
   VK_FROM_HANDLE(pvr_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR,
                          out,
                          pStatistics,
                          pStatisticCount);

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      if (pExecutableInfo->executableIndex == 0) {
         if (gfx_pipeline->vs_stats)
            vk_add_pvr_stats(out, gfx_pipeline->vs_stats);
      } else {
         assert(pExecutableInfo->executableIndex == 1);
         if (gfx_pipeline->fs_stats)
            vk_add_pvr_stats(out, gfx_pipeline->fs_stats);
      }
      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      struct pvr_compute_pipeline *const compute_pipeline =
         to_pvr_compute_pipeline(pipeline);

      assert(pExecutableInfo->executableIndex == 0);
      if (compute_pipeline->cs_stats)
         vk_add_pvr_stats(out, compute_pipeline->cs_stats);
      break;
   }

   case PVR_PIPELINE_TYPE_GRAPHICS_LIBRARY:
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return vk_outarray_status(&out);
}

VkResult PVR_PER_ARCH(GetPipelineExecutablePropertiesKHR)(
   VkDevice _device,
   const VkPipelineInfoKHR *pPipelineInfo,
   uint32_t *pExecutableCount,
   VkPipelineExecutablePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_pipeline, pipeline, pPipelineInfo->pipeline);
   ASSERTED uint32_t actualExeCount = pvr_get_executable_count(pipeline);

   /* Due to individual shaders currently being stored as individual members
    * of pvr_graphics_pipeline, if support is added for a new shader stage,
    * this code will need to be updated.
    */
   assert(actualExeCount >= 1 && actualExeCount <= 2);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR,
                          out,
                          pProperties,
                          pExecutableCount);

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                &out,
                                vertProps) {
         vertProps->stages |= VK_SHADER_STAGE_VERTEX_BIT;
         VK_COPY_STR(vertProps->name, "vertex");
         VK_COPY_STR(vertProps->description, "Vulkan Vertex Shader");
         vertProps->subgroupSize = device->pdevice->vk.properties.subgroupSize;
      }

      if (gfx_pipeline->stage_indices[MESA_SHADER_FRAGMENT] != ~0) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   fragProps) {
            fragProps->stages |= VK_SHADER_STAGE_FRAGMENT_BIT;
            VK_COPY_STR(fragProps->name, "fragment");
            VK_COPY_STR(fragProps->description, "Vulkan Fragment Shader");
            fragProps->subgroupSize =
               device->pdevice->vk.properties.subgroupSize;
         }
      }

      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                &out,
                                compProps) {
         compProps->stages = VK_SHADER_STAGE_COMPUTE_BIT;
         VK_COPY_STR(compProps->name, "compute");
         VK_COPY_STR(compProps->description, "Vulkan Compute Shader");
         compProps->subgroupSize = device->pdevice->vk.properties.subgroupSize;
      }
      break;
   }
   case PVR_PIPELINE_TYPE_GRAPHICS_LIBRARY:
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return vk_outarray_status(&out);
}

static bool
write_ir_text(VkPipelineExecutableInternalRepresentationKHR *ir,
              const char *data)
{
   ir->isText = VK_TRUE;

   size_t data_len = strlen(data) + 1;

   if (ir->pData == NULL) {
      ir->dataSize = data_len;
      return true;
   }

   strncpy(ir->pData, data, ir->dataSize);
   if (ir->dataSize < data_len)
      return false;

   ir->dataSize = data_len;
   return true;
}

VkResult PVR_PER_ARCH(GetPipelineExecutableInternalRepresentationsKHR)(
   UNUSED VkDevice _device,
   UNUSED const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pInternalRepresentationCount,
   VkPipelineExecutableInternalRepresentationKHR *pInternalRepresentations)
{
   VK_FROM_HANDLE(pvr_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableInternalRepresentationKHR, out,
                          pInternalRepresentations,
                          pInternalRepresentationCount);
   bool incomplete_text = false;

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      if (pExecutableInfo->executableIndex == 0) {
         if (gfx_pipeline->vs_nir_str) {
            vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
               VK_COPY_STR(ir->name, "Final NIR shader IR");
               VK_COPY_STR(ir->description, "Final NIR shader IR to be ingested by the PCO backend");
               if (!write_ir_text(ir, gfx_pipeline->vs_nir_str))
                  incomplete_text = true;
            }
         }
      } else {
         assert(pExecutableInfo->executableIndex == 1);

         if (gfx_pipeline->fs_nir_str) {
            vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
               VK_COPY_STR(ir->name, "Final NIR shader IR");
               VK_COPY_STR(ir->description, "Final NIR shader IR to be ingested by the PCO backend");
               if (!write_ir_text(ir, gfx_pipeline->fs_nir_str))
                  incomplete_text = true;
            }
         }
      }

      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      struct pvr_compute_pipeline *const compute_pipeline =
         to_pvr_compute_pipeline(pipeline);

      assert(pExecutableInfo->executableIndex == 0);

      if (compute_pipeline->cs_nir_str) {
         vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
            VK_COPY_STR(ir->name, "Final NIR shader IR");
            VK_COPY_STR(ir->description, "Final NIR shader IR to be ingested by the PCO backend");
            if (!write_ir_text(ir, compute_pipeline->cs_nir_str))
               incomplete_text = true;
         }
      }

      break;
   }

   case PVR_PIPELINE_TYPE_GRAPHICS_LIBRARY:
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return incomplete_text ? VK_INCOMPLETE : vk_outarray_status(&out);
}
