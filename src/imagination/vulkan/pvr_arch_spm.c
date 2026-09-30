/*
 * Copyright © 2023 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

#include "hwdef/rogue_hw_utils.h"
#include "pvr_csb.h"
#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_csb_enum_helpers.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "pvr_framebuffer.h"
#include "pvr_hw_pass.h"
#include "pvr_iface.h"
#include "pvr_job_common.h"
#include "pvr_macros.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_spm.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "pvr_tex_state.h"
#include "pvr_types.h"
#include "pvr_usc.h"
#include "util/macros.h"
#include "vk_alloc.h"
#include "vk_log.h"

#include "pdsc/pdsc.h"
#include "pdsc/pdsc_isa_pack.h"
#include "pdsc/programs/pdsc_kick_usc.h"
#include "pdsc/programs/pdsc_pixel_event.h"
#include "pdsc/programs/pdsc_texture_uniform.h"

struct pvr_spm_scratch_buffer {
   uint32_t ref_count;
   struct pvr_bo *bo;
   uint64_t size;
};

uint64_t pvr_arch_spm_scratch_buffer_calc_required_size(
   const struct pvr_renderpass_hwsetup_render *renders,
   uint32_t render_count,
   uint32_t sample_count,
   uint32_t framebuffer_width,
   uint32_t framebuffer_height)
{
   uint64_t dwords_per_pixel;
   uint64_t buffer_size;

   uint32_t max_used_tile_buffers = 0;

   /* The maximum number of output registers / tile buffer dwords it ever
    * encountered when allocating space in the output registers and any tile
    * buffers.
    */
   uint32_t max_used_dwords = 1;

   for (uint32_t i = 0; i < render_count; i++) {
      const struct pvr_renderpass_hwsetup_render *hw_render = &renders[i];

      max_used_tile_buffers = MAX2(max_used_tile_buffers, hw_render->tile_buffers_count);
      max_used_dwords = MAX2(max_used_dwords, hw_render->output_regs_count);
   }

   /* Add one to the number of tile buffers to account for the output registers,
    * which are always used 
    */
   dwords_per_pixel = (uint64_t)sample_count * max_used_dwords * (1 + max_used_tile_buffers);

   buffer_size = ALIGN_POT((uint64_t)framebuffer_width,
                           ROGUE_CR_PBE_WORD0_MRT0_LINESTRIDE_ALIGNMENT);
   buffer_size *=
      (uint64_t)framebuffer_height * PVR_DW_TO_BYTES(dwords_per_pixel);

   return buffer_size;
}

VkResult pvr_arch_device_init_spm_load_state(struct pvr_device *device)
{
   pdsc_program *kick_usc = device->pdsc_precomp_programs.kick_usc;
   uint32_t pds_kick_aligned_offsets[PVR_NUM_SPM_LOAD_SHADERS];
   uint32_t usc_aligned_offsets[PVR_NUM_SPM_LOAD_SHADERS];
   pco_shader *shaders[PVR_NUM_SPM_LOAD_SHADERS];
   uint32_t pds_allocation_size = 0;
   uint32_t usc_allocation_size = 0;
   struct pvr_suballoc_bo *pds_bo;
   struct pvr_suballoc_bo *usc_bo;
   uint8_t *mem_ptr;
   VkResult result;

   /* TODO: We don't need to upload all the programs since the set contains
    * programs for devices with 8 output regs as well. We can save some memory
    * by not uploading them on devices without the feature.
    * It's likely that once the compiler is hooked up we'll be using the shader
    * cache and generate the shaders as needed so this todo will be unnecessary.
    */

   /* Build and upload USC shaders. */

   struct pvr_spm_load_props props;

   /* Layered variants are only used under render target arrays. */
   const unsigned layered_max =
      PVR_HAS_FEATURE(dev_info, gs_rta_support) ? 1 : 0;
   const unsigned shader_count =
      PVR_NUM_SPM_LOAD_SHADERS / 2 * (layered_max + 1);

   for (unsigned v = 0; v < 2 * (layered_max + 1); ++v) {
      const bool is_multisampled = v & 1;
      const bool layered = v >> 1;

      for (unsigned output_reg_count_log2 = 0; output_reg_count_log2 <= 2;
           ++output_reg_count_log2) {
         unsigned output_reg_count = 1 << output_reg_count_log2;

         props = (struct pvr_spm_load_props){
            .output_reg_count = output_reg_count,
            .tile_buffer_count = 0,
            .is_multisampled = is_multisampled,
            .layered = layered,
         };

         unsigned u = pvr_uscgen_spm_load_index(&props);
         shaders[u] = pvr_uscgen_spm_load(device->pdevice->pco_ctx, &props);
         usc_allocation_size += pco_shader_binary_size(shaders[u]);

         if (output_reg_count != 4)
            continue;

         for (unsigned tile_buffer_count = 1; tile_buffer_count <= 7;
              ++tile_buffer_count) {
            props.tile_buffer_count = tile_buffer_count;

            u = pvr_uscgen_spm_load_index(&props);
            shaders[u] = pvr_uscgen_spm_load(device->pdevice->pco_ctx, &props);
            usc_allocation_size += pco_shader_binary_size(shaders[u]);
         }
      }
   }

   result = pvr_bo_suballoc(&device->suballoc_usc,
                            usc_allocation_size,
                            4,
                            false,
                            &usc_bo);
   if (result != VK_SUCCESS)
      return result;

   mem_ptr = (uint8_t *)pvr_bo_suballoc_get_map_addr(usc_bo);

   unsigned offset = 0;
   for (unsigned u = 0; u < shader_count; ++u) {
      unsigned shader_size = pco_shader_binary_size(shaders[u]);

      usc_aligned_offsets[u] = offset;
      memcpy(&mem_ptr[offset], pco_shader_binary_data(shaders[u]), shader_size);

      offset += shader_size;
   }

   /* Upload PDS programs. */

   for (unsigned u = 0; u < shader_count; ++u) {
      pds_kick_aligned_offsets[u] = pds_allocation_size;
      pds_allocation_size +=
         ALIGN_POT(pdsc_program_linked_size(
                      kick_usc,
                      ROGUE_TA_STATE_PDS_SHADERBASE_ADDR_CODE_OFFSET),
                   ROGUE_TA_STATE_PDS_SHADERBASE_ADDR_ALIGNMENT);
   }

   /* FIXME: Figure out the define for alignment of 16. */
   result = pvr_bo_suballoc(&device->suballoc_pds,
                            pds_allocation_size,
                            16,
                            false,
                            &pds_bo);
   if (result != VK_SUCCESS) {
      pvr_bo_suballoc_free(usc_bo);
      return result;
   }

   mem_ptr = (uint8_t *)pvr_bo_suballoc_get_map_addr(pds_bo);

   for (unsigned u = 0; u < shader_count; ++u) {
      const pvr_dev_addr_t usc_program_dev_addr =
         PVR_DEV_ADDR_OFFSET(usc_bo->dev_addr, usc_aligned_offsets[u]);

      pco_data *shader_data = pco_shader_data(shaders[u]);

      struct pdsc_doutu_src0 doutu = {
         .exe_off = usc_program_dev_addr.addr,
         .temps = shader_data->common.temps,
         .sample_rate = shader_data->fs.uses.sample_shading
                           ? PDSC_DOUTU_SAMPLE_RATE_FULL
                           : PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
      };

      void *patch_addr = pdsc_program_write_linked(
         kick_usc,
         mem_ptr + pds_kick_aligned_offsets[u],
         ROGUE_TA_STATE_PDS_SHADERBASE_ADDR_CODE_OFFSET);

      pdsc_patch_kick_usc(kick_usc, &doutu, patch_addr);

      device->spm_load_state.load_program[u].pds_pixel_program_offset =
         PVR_DEV_ADDR_OFFSET(pds_bo->dev_addr, pds_kick_aligned_offsets[u]);
   }

   device->spm_load_state.usc_programs = usc_bo;
   device->spm_load_state.pds_programs = pds_bo;

   for (unsigned u = 0; u < shader_count; ++u)
      ralloc_free(shaders[u]);

   return VK_SUCCESS;
}

void pvr_arch_device_finish_spm_load_state(struct pvr_device *device)
{
   pvr_bo_suballoc_free(device->spm_load_state.pds_programs);
   pvr_bo_suballoc_free(device->spm_load_state.usc_programs);
}

static inline enum ROGUE_PBESTATE_PACKMODE
pvr_spm_get_pbe_packmode(uint32_t dword_count)
{
   switch (dword_count) {
   case 0:
      FALLTHROUGH;  /* No output regs (no attachments), just choose a value */
   case 1:
      return ROGUE_PBESTATE_PACKMODE_U32;
   case 2:
      return ROGUE_PBESTATE_PACKMODE_U32U32;
   case 3:
      return ROGUE_PBESTATE_PACKMODE_U32U32U32;
   case 4:
      return ROGUE_PBESTATE_PACKMODE_U32U32U32U32;
   default:
      UNREACHABLE("Unsupported dword_count");
   }
}

/**
 * \brief Sets up PBE registers and state values per a single render output.
 *
 * On a PR we want to store tile data to the scratch buffer so we need to
 * setup the Pixel Back End (PBE) to write the data to the scratch buffer. This
 * function sets up the PBE state and register values required to do so, for a
 * single resource whether it be a tile buffer or the output register set.
 *
 * \return Size of the data saved into the scratch buffer in bytes.
 */
static uint64_t pvr_spm_setup_pbe_state(
   const struct pvr_device_info *dev_info,
   const VkExtent2D *framebuffer_size,
   uint32_t dword_count,
   enum pvr_pbe_source_start_pos source_start,
   uint32_t sample_count,
   pvr_dev_addr_t scratch_buffer_addr,
   uint32_t pbe_state_words_out[static const ROGUE_NUM_PBESTATE_STATE_WORDS],
   uint64_t pbe_reg_words_out[static const ROGUE_NUM_PBESTATE_REG_WORDS])
{
   const uint32_t stride =
      ALIGN_POT(framebuffer_size->width,
                ROGUE_PBESTATE_REG_WORD0_LINESTRIDE_UNIT_SIZE);

   const struct pvr_pbe_surf_params surface_params = {
      .swizzle = {
         [0] = PIPE_SWIZZLE_X,
         [1] = PIPE_SWIZZLE_Y,
         [2] = PIPE_SWIZZLE_Z,
         [3] = PIPE_SWIZZLE_W,
      },
      .pbe_packmode = pvr_spm_get_pbe_packmode(dword_count),
      .source_format = ROGUE_PBESTATE_SOURCE_FORMAT_8_PER_CHANNEL,
      .addr = scratch_buffer_addr,
      .mem_layout = PVR_MEMLAYOUT_LINEAR,
      .stride = stride,
   };
   const struct pvr_pbe_render_params render_params = {
      .max_x_clip = framebuffer_size->width - 1,
      .max_y_clip = framebuffer_size->height - 1,
      .source_start = source_start,
   };

   pvr_arch_pbe_pack_state(dev_info,
                           &surface_params,
                           &render_params,
                           pbe_state_words_out,
                           pbe_reg_words_out);

   return (uint64_t)stride * framebuffer_size->height * sample_count *
          PVR_DW_TO_BYTES(dword_count);
}

static inline void pvr_set_pbe_all_valid_mask(struct usc_mrt_desc *desc)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(desc->valid_mask); i++)
      desc->valid_mask[i] = ~0;
}

/**
 * \brief Sets up PBE registers, PBE state values and MRT data per a single
 * render output requiring 8 dwords to be written.
 *
 * On a PR we want to store tile data to the scratch buffer so we need to
 * setup the Pixel Back End (PBE) to write the data to the scratch buffer, as
 * well as setup the Multiple Render Target (MRT) info so the compiler knows
 * what data needs to be stored (output regs or tile buffers) and generate the
 * appropriate EOT shader.
 *
 * This function is only available for devices with the eight_output_registers
 * feature thus requiring 8 dwords to be stored.
 *
 * \return Size of the data saved into the scratch buffer in bytes.
 */
static uint64_t pvr_spm_setup_pbe_eight_dword_write(
   const struct pvr_device_info *dev_info,
   const VkExtent2D *framebuffer_size,
   uint32_t sample_count,
   enum usc_mrt_resource_type source_type,
   uint32_t tile_buffer_idx,
   pvr_dev_addr_t scratch_buffer_addr,
   uint32_t pbe_state_word_0_out[static const ROGUE_NUM_PBESTATE_STATE_WORDS],
   uint32_t pbe_state_word_1_out[static const ROGUE_NUM_PBESTATE_STATE_WORDS],
   uint64_t pbe_reg_word_0_out[static const ROGUE_NUM_PBESTATE_REG_WORDS],
   uint64_t pbe_reg_word_1_out[static const ROGUE_NUM_PBESTATE_REG_WORDS],
   uint32_t *render_target_used_out)
{
   const uint32_t max_pbe_write_size_dw = 4;
   uint32_t render_target_used = 0;
   uint64_t mem_stored;

   assert(PVR_HAS_FEATURE(dev_info, eight_output_registers));
   assert(source_type != USC_MRT_RESOURCE_TYPE_INVALID);

   /* To store 8 dwords we need to split this into two
    * ROGUE_PBESTATE_PACKMODE_U32U32U32U32 stores with the second one using
    * PVR_PBE_STARTPOS_BIT128 as the source offset to store the last 4 dwords.
    */

   mem_stored = pvr_spm_setup_pbe_state(dev_info,
                                        framebuffer_size,
                                        max_pbe_write_size_dw,
                                        PVR_PBE_STARTPOS_BIT0,
                                        sample_count,
                                        scratch_buffer_addr,
                                        pbe_state_word_0_out,
                                        pbe_reg_word_0_out);

   scratch_buffer_addr = PVR_DEV_ADDR_OFFSET(scratch_buffer_addr, mem_stored);

   render_target_used++;

   mem_stored += pvr_spm_setup_pbe_state(dev_info,
                                         framebuffer_size,
                                         max_pbe_write_size_dw,
                                         PVR_PBE_STARTPOS_BIT128,
                                         sample_count,
                                         scratch_buffer_addr,
                                         pbe_state_word_1_out,
                                         pbe_reg_word_1_out);

   scratch_buffer_addr = PVR_DEV_ADDR_OFFSET(scratch_buffer_addr, mem_stored);

   render_target_used++;
   *render_target_used_out = render_target_used;

   return mem_stored;
}

/**
 * \brief Create and upload the EOT PDS program.
 *
 * Essentially DOUTU the USC EOT shader.
 */
/* TODO: See if we can dedup this with
 * pvr_sub_cmd_gfx_per_job_fragment_programs_create_and_upload().
 */
static VkResult pvr_pds_pixel_event_program_create_and_upload(
   struct pvr_device *device,
   const struct pvr_suballoc_bo *usc_eot_program,
   uint32_t usc_temp_count,
   struct pvr_pds_upload *const pds_upload_out)
{
   pdsc_program *pixel_event = device->pdsc_precomp_programs.pixel_event_eor;
   VkResult result;

   result =
      pvr_gpu_upload_pds(device,
                         pdsc_program_data(pixel_event),
                         pdsc_program_data_size(pixel_event) / sizeof(uint32_t),
                         4,
                         NULL,
                         0,
                         0,
                         4,
                         pds_upload_out);
   if (result != VK_SUCCESS)
      return result;

   uint32_t *pds_data = pvr_bo_suballoc_get_map_addr(pds_upload_out->pvr_bo);
   pdsc_patch_pixel_event(pixel_event,
                          usc_temp_count,
                          usc_eot_program->dev_addr.addr,
                          0,
                          NULL,
                          pds_data);

   return VK_SUCCESS;
}

/**
 * \brief Sets up the End of Tile (EOT) program for SPM.
 *
 * This sets up an EOT program to store the render pass'es on-chip and
 * off-chip tile data to the SPM scratch buffer on the EOT event.
 */
#define PVR_EOT_CACHE_MAX_ENTRIES 256U

struct pvr_eot_key {
   uint32_t emit_count;
   uint32_t msaa_samples;
   uint32_t num_output_regs;
   uint32_t alignment;
   uint32_t state_words[PVR_MAX_COLOR_ATTACHMENTS *
                        ROGUE_NUM_PBESTATE_STATE_WORDS];
   uint64_t tile_buffer_addrs[PVR_MAX_COLOR_ATTACHMENTS];
   uint32_t layer_stride_dw[PVR_MAX_COLOR_ATTACHMENTS];
};

struct pvr_eot_cache_entry {
   struct pvr_eot_key key;
   struct pvr_suballoc_bo *bo;
   uint32_t temps;
   /* For the PVR_CACHE_DISABLE=8 self-check. */
   uint32_t binary_hash;
   uint32_t binary_size;
};

static uint32_t pvr_eot_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct pvr_eot_key));
}

static bool pvr_eot_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct pvr_eot_key));
}

static VkResult pvr_eot_program_compile(struct pvr_device *device,
                                        struct pvr_eot_props *props,
                                        uint32_t alignment,
                                        struct pvr_suballoc_bo **bo_out,
                                        uint32_t *temps_out,
                                        uint32_t *hash_out,
                                        uint32_t *size_out)
{
   pco_shader *eot = pvr_usc_eot(device->pdevice->pco_ctx,
                                 props,
                                 &device->pdevice->dev_info);
   VkResult result;

   *temps_out = pco_shader_data(eot)->common.temps;
   *size_out = pco_shader_binary_size(eot);
   *hash_out = _mesa_hash_data(pco_shader_binary_data(eot), *size_out);
   result = pvr_gpu_upload_usc(device,
                               pco_shader_binary_data(eot),
                               pco_shader_binary_size(eot),
                               alignment,
                               bo_out);
   ralloc_free(eot);

   return result;
}

/* An uncached program (*cached_out false) belongs to the caller. */
VkResult PVR_PER_ARCH(eot_program_get)(struct pvr_device *device,
                                       struct pvr_eot_props *props,
                                       uint32_t alignment,
                                       struct pvr_suballoc_bo **bo_out,
                                       uint32_t *temps_out,
                                       bool *cached_out)
{
   struct pvr_eot_cache_entry *entry;
   uint32_t binary_hash, binary_size;
   struct pvr_eot_key key;
   struct hash_entry *he;
   VkResult result;

   *cached_out = false;

   if ((device->cache_disable & 4) || props->shared_words ||
       props->emit_count > PVR_MAX_COLOR_ATTACHMENTS)
      return pvr_eot_program_compile(device,
                                     props,
                                     alignment,
                                     bo_out,
                                     temps_out,
                                     &binary_hash,
                                     &binary_size);

   memset(&key, 0, sizeof(key));
   key.emit_count = props->emit_count;
   key.msaa_samples = props->msaa_samples;
   key.num_output_regs = props->num_output_regs;
   key.alignment = alignment;
   memcpy(key.state_words,
          props->state_words,
          sizeof(uint32_t) * props->emit_count * ROGUE_NUM_PBESTATE_STATE_WORDS);
   memcpy(key.tile_buffer_addrs,
          props->tile_buffer_addrs,
          sizeof(uint64_t) * props->emit_count);
   memcpy(key.layer_stride_dw,
          props->layer_stride_dw,
          sizeof(uint32_t) * props->emit_count);

   simple_mtx_lock(&device->eot_cache_mtx);

   if (!device->eot_cache) {
      device->eot_cache =
         _mesa_hash_table_create(NULL, pvr_eot_key_hash, pvr_eot_key_equal);
   }

   he = device->eot_cache ? _mesa_hash_table_search(device->eot_cache, &key)
                          : NULL;
   if (he) {
      entry = he->data;

      if (device->cache_disable & 8) {
         pco_shader *eot = pvr_usc_eot(device->pdevice->pco_ctx,
                                       props,
                                       &device->pdevice->dev_info);
         uint32_t size = pco_shader_binary_size(eot);
         uint32_t hash = _mesa_hash_data(pco_shader_binary_data(eot), size);

         if (size != entry->binary_size || hash != entry->binary_hash ||
             pco_shader_data(eot)->common.temps != entry->temps)
            mesa_loge("pvr: EOT cache hit differs from a fresh compile");

         ralloc_free(eot);
      }

      *bo_out = entry->bo;
      *temps_out = entry->temps;
      *cached_out = true;
      simple_mtx_unlock(&device->eot_cache_mtx);
      return VK_SUCCESS;
   }

   result = pvr_eot_program_compile(device,
                                    props,
                                    alignment,
                                    bo_out,
                                    temps_out,
                                    &binary_hash,
                                    &binary_size);
   if (result != VK_SUCCESS || !device->eot_cache ||
       _mesa_hash_table_num_entries(device->eot_cache) >=
          PVR_EOT_CACHE_MAX_ENTRIES)
      goto out_unlock;

   entry = vk_zalloc(&device->vk.alloc,
                     sizeof(*entry),
                     8,
                     VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!entry)
      goto out_unlock;

   entry->key = key;
   entry->bo = *bo_out;
   entry->temps = *temps_out;
   entry->binary_hash = binary_hash;
   entry->binary_size = binary_size;
   _mesa_hash_table_insert(device->eot_cache, &entry->key, entry);
   *cached_out = true;

out_unlock:
   simple_mtx_unlock(&device->eot_cache_mtx);

   return result;
}

void PVR_PER_ARCH(eot_cache_finish)(struct pvr_device *device)
{
   if (device->eot_cache) {
      hash_table_foreach (device->eot_cache, he) {
         struct pvr_eot_cache_entry *entry = he->data;

         pvr_bo_suballoc_free(entry->bo);
         vk_free(&device->vk.alloc, entry);
      }

      _mesa_hash_table_destroy(device->eot_cache, NULL);
   }

   simple_mtx_destroy(&device->eot_cache_mtx);
}

VkResult pvr_arch_spm_init_eot_state(
   struct pvr_device *device,
   struct pvr_spm_eot_state *spm_eot_state,
   const struct pvr_render_state *rstate,
   const struct pvr_renderpass_hwsetup_render *hw_render)
{
   const VkExtent2D framebuffer_size = {
      .width = rstate->width,
      .height = rstate->height,
   };
   uint32_t pbe_state_words[PVR_MAX_COLOR_ATTACHMENTS]
                           [ROGUE_NUM_PBESTATE_STATE_WORDS];
   uint64_t tile_buffer_addrs[PVR_MAX_COLOR_ATTACHMENTS] = {0};
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   uint32_t total_render_target_used = 0;
   struct pvr_pds_upload pds_eot_program;
   struct pvr_eot_props props;
   uint32_t usc_temp_count;
   VkResult result;

   pvr_dev_addr_t next_scratch_buffer_addr =
      rstate->scratch_buffer->bo->vma->dev_addr;
   uint64_t mem_stored;

   /* TODO: See if instead of having a separate path for devices with 8 output
    * regs we can instead do this in a loop and dedup some stuff.
    */
   assert(util_is_power_of_two_or_zero(hw_render->output_regs_count) &&
          hw_render->output_regs_count <= 8);
   if (hw_render->output_regs_count == 8) {
      uint32_t render_targets_used;

      /* Store on-chip tile data (i.e. output regs). */

      mem_stored = pvr_spm_setup_pbe_eight_dword_write(
         dev_info,
         &framebuffer_size,
         hw_render->sample_count,
         USC_MRT_RESOURCE_TYPE_OUTPUT_REG,
         0,
         next_scratch_buffer_addr,
         pbe_state_words[total_render_target_used],
         pbe_state_words[total_render_target_used + 1],
         spm_eot_state->pbe_reg_words[total_render_target_used],
         spm_eot_state->pbe_reg_words[total_render_target_used + 1],
         &render_targets_used);

      next_scratch_buffer_addr =
         PVR_DEV_ADDR_OFFSET(next_scratch_buffer_addr, mem_stored);
      total_render_target_used += render_targets_used;

      /* Store off-chip tile data (i.e. tile buffers). */

      for (uint32_t i = 0; i < hw_render->tile_buffers_count; i++) {
         assert(!"Add support for tile buffers in EOT");
         pvr_finishme("Add support for tile buffers in EOT");

         /* `+ 1` since we have 2 emits per tile buffer. */
         assert(total_render_target_used + 1 < PVR_MAX_COLOR_ATTACHMENTS);

         mem_stored = pvr_spm_setup_pbe_eight_dword_write(
            dev_info,
            &framebuffer_size,
            hw_render->sample_count,
            USC_MRT_RESOURCE_TYPE_MEMORY,
            i,
            next_scratch_buffer_addr,
            pbe_state_words[total_render_target_used],
            pbe_state_words[total_render_target_used + 1],
            spm_eot_state->pbe_reg_words[total_render_target_used],
            spm_eot_state->pbe_reg_words[total_render_target_used + 1],
            &render_targets_used);

         next_scratch_buffer_addr =
            PVR_DEV_ADDR_OFFSET(next_scratch_buffer_addr, mem_stored);
         total_render_target_used += render_targets_used;
      }
   } else {
      /* Store on-chip tile data (i.e. output regs). */

      mem_stored = pvr_spm_setup_pbe_state(
         dev_info,
         &framebuffer_size,
         hw_render->output_regs_count,
         PVR_PBE_STARTPOS_BIT0,
         hw_render->sample_count,
         next_scratch_buffer_addr,
         pbe_state_words[total_render_target_used],
         spm_eot_state->pbe_reg_words[total_render_target_used]);

      next_scratch_buffer_addr =
         PVR_DEV_ADDR_OFFSET(next_scratch_buffer_addr, mem_stored);

      total_render_target_used++;

      /* Store off-chip tile data (i.e. tile buffers). */
      const struct pvr_device_tile_buffer_state *tile_buffer_state =
         &device->tile_buffer_state;

      for (uint32_t i = 0; i < hw_render->tile_buffers_count; i++) {
         assert(total_render_target_used < PVR_MAX_COLOR_ATTACHMENTS);
         assert(i < tile_buffer_state->buffer_count);

         mem_stored = pvr_spm_setup_pbe_state(
            dev_info,
            &framebuffer_size,
            hw_render->output_regs_count,
            PVR_PBE_STARTPOS_BIT0,
            hw_render->sample_count,
            next_scratch_buffer_addr,
            pbe_state_words[total_render_target_used],
            spm_eot_state->pbe_reg_words[total_render_target_used]);

         tile_buffer_addrs[total_render_target_used] = tile_buffer_state->buffers[i]->vma->dev_addr.addr;

         next_scratch_buffer_addr =
            PVR_DEV_ADDR_OFFSET(next_scratch_buffer_addr, mem_stored);

         total_render_target_used++;
      }
   }

   props = (struct pvr_eot_props){
      .emit_count = total_render_target_used,
      .shared_words = false,
      .state_words = pbe_state_words[0],
      .num_output_regs = hw_render->output_regs_count,
      .msaa_samples = hw_render->sample_count,
   };

   memcpy(props.tile_buffer_addrs, tile_buffer_addrs, sizeof(tile_buffer_addrs));

   /* Each layer stores to its own copy of the whole layout above. */
   for (uint32_t u = 0; u < total_render_target_used; u++) {
      props.layer_stride_dw[u] =
         rstate->spm_layer_stride / sizeof(uint32_t);
   }

   result = pvr_arch_eot_program_get(device,
                                     &props,
                                     16,
                                     &spm_eot_state->usc_eot_program,
                                     &usc_temp_count,
                                     &spm_eot_state->usc_eot_program_cached);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_pds_pixel_event_program_create_and_upload(
      device,
      spm_eot_state->usc_eot_program,
      usc_temp_count,
      &pds_eot_program);
   if (result != VK_SUCCESS) {
      if (!spm_eot_state->usc_eot_program_cached)
         pvr_bo_suballoc_free(spm_eot_state->usc_eot_program);
      return result;
   }

   spm_eot_state->pixel_event_program_data_upload = pds_eot_program.pvr_bo;
   spm_eot_state->pixel_event_program_data_offset = pds_eot_program.data_offset;

   return VK_SUCCESS;
}

static VkFormat pvr_get_format_from_dword_count(uint32_t dword_count)
{
   switch (dword_count) {
   case 0:
      FALLTHROUGH;  /* No output regs (no attachments), just choose a value */
   case 1:
      return VK_FORMAT_R32_UINT;
   case 2:
      return VK_FORMAT_R32G32_UINT;
   case 4:
      return VK_FORMAT_R32G32B32A32_UINT;
   default:
      UNREACHABLE("Invalid dword_count");
   }
}

static VkResult
pvr_spm_setup_texture_state_words(struct pvr_device *device,
                                  uint32_t dword_count,
                                  const VkExtent2D framebuffer_size,
                                  uint32_t sample_count,
                                  pvr_dev_addr_t scratch_buffer_addr,
                                  void *image_state_ptr,
                                  uint64_t *mem_used_out)
{
   const uint64_t aligned_fb_width =
      ALIGN_POT(framebuffer_size.width,
                ROGUE_CR_PBE_WORD0_MRT0_LINESTRIDE_ALIGNMENT);

   /* Layer 0's copy; the load shader offsets it for the others. */
   struct pvr_texture_state_info info = {
      .format = pvr_get_format_from_dword_count(dword_count),
      .mem_layout = PVR_MEMLAYOUT_LINEAR,

      .type = VK_IMAGE_VIEW_TYPE_2D,
      .tex_state_type = PVR_TEXTURE_STATE_STORAGE,
      .extent = {
         .width = framebuffer_size.width,
         .height = framebuffer_size.height,
      },

      .mip_levels = 1,

      .sample_count = sample_count,
      .stride = aligned_fb_width,

      .addr = scratch_buffer_addr,
   };
   const uint64_t fb_area = aligned_fb_width * framebuffer_size.height;
   struct pvr_image_descriptor image_descriptor;
   const uint8_t *format_swizzle;
   VkResult result;

   format_swizzle = pvr_get_format_swizzle(info.format);
   memcpy(info.swizzle, format_swizzle, sizeof(info.swizzle));

   result = pvr_arch_pack_tex_state(device, &info, &image_descriptor);
   if (result != VK_SUCCESS)
      return result;

   memcpy(image_state_ptr,
          image_descriptor.words,
          sizeof(image_descriptor.words));

   *mem_used_out = fb_area * PVR_DW_TO_BYTES(dword_count) * sample_count;

   return VK_SUCCESS;
}

/* FIXME: Can we dedup this with pvr_load_op_pds_data_create_and_upload() ? */
static VkResult
pvr_pds_bgnd_program_create_and_upload(struct pvr_device *device,
                                       const struct pvr_bo *consts_buffer,
                                       uint32_t const_shared_regs,
                                       struct pvr_pds_upload *pds_upload_out)
{
   VkResult result;

   struct pdsc_texture_uniform_arguments args = {
      .buffer_addr = consts_buffer->vma->dev_addr.addr,
      .buffer_count = const_shared_regs,
   };

   pdsc_program *texture_uniform =
      device->pdsc_precomp_programs.texture_uniform;

   /* FIXME: Figure out the define for alignment of 16. */
   result = pvr_gpu_upload_pds(device,
                               pdsc_program_data(texture_uniform),
                               pdsc_program_data_size(texture_uniform) /
                                  sizeof(uint32_t),
                               16,
                               NULL,
                               0,
                               0,
                               16,
                               pds_upload_out);

   if (result != VK_SUCCESS)
      return result;

   void *map = pvr_bo_suballoc_get_map_addr(pds_upload_out->pvr_bo);
   pdsc_patch_texture_uniform(texture_uniform, &args, map);

   return VK_SUCCESS;
}

VkResult pvr_arch_spm_init_bgobj_state(
   struct pvr_device *device,
   struct pvr_spm_bgobj_state *spm_bgobj_state,
   const struct pvr_render_state *rstate,
   const struct pvr_renderpass_hwsetup_render *hw_render)
{
   const VkExtent2D framebuffer_size = {
      .width = rstate->width,
      .height = rstate->height,
   };
   pvr_dev_addr_t next_scratch_buffer_addr =
      rstate->scratch_buffer->bo->vma->dev_addr;
   struct pvr_spm_per_load_program_state *load_program_state;
   struct pvr_pds_upload pds_texture_data_upload;
   struct pvr_sampler_descriptor *descriptor;
   uint64_t consts_buffer_size;
   uint32_t dword_count;
   uint32_t *mem_ptr;
   VkResult result;

   /* Even if we might have 8 output regs we can only pack and write 4 dwords
    * using R32G32B32A32_UINT.
    */
   if (hw_render->tile_buffers_count > 0)
      dword_count = 4;
   else
      dword_count = MIN2(hw_render->output_regs_count, 4);

   struct pvr_spm_load_props props = {
      .output_reg_count = dword_count,
      .tile_buffer_count = hw_render->tile_buffers_count,
      .is_multisampled = hw_render->sample_count > 1,
      .layered = rstate->spm_layer_stride != 0,
   };

   /* If there are no output registers, just use the shader for 1 output reg */
   if (!props.output_reg_count)
      props.output_reg_count = 1;

   const uint32_t spm_load_program_idx = pvr_uscgen_spm_load_index(&props);

   consts_buffer_size = PVR_DW_TO_BYTES(pvr_uscgen_spm_load_data_size(&props));

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         consts_buffer_size,
                         sizeof(uint32_t),
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &spm_bgobj_state->consts_buffer);
   if (result != VK_SUCCESS)
      return result;

   mem_ptr = spm_bgobj_state->consts_buffer->bo->map;

   if (props.layered) {
      mem_ptr[pvr_uscgen_spm_layer_stride_data(&props)] =
         rstate->spm_layer_stride;
   }

   for (unsigned u = 0; u < hw_render->tile_buffers_count; ++u) {
      unsigned tile_buffer_addr_location = pvr_uscgen_spm_buffer_data(u, true);
      pvr_dev_addr_t tile_buffer_addr =
         device->tile_buffer_state.buffers[u]->vma->dev_addr;

      mem_ptr[tile_buffer_addr_location] = tile_buffer_addr.addr & 0xffffffff;
      mem_ptr[tile_buffer_addr_location + 1] = tile_buffer_addr.addr >> 32;
   }

   descriptor =
      (struct pvr_sampler_descriptor *)&mem_ptr[PVR_SPM_LOAD_DATA_SMP];
   pvr_csb_pack (&descriptor->words[0], TEXSTATE_SAMPLER_WORD0, sampler) {
      sampler.non_normalized_coords = true;
      sampler.addrmode_v = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_u = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.minfilter = ROGUE_TEXSTATE_FILTER_POINT;
      sampler.magfilter = ROGUE_TEXSTATE_FILTER_POINT;
      sampler.maxlod = ROGUE_TEXSTATE_CLAMP_MIN;
      sampler.minlod = ROGUE_TEXSTATE_CLAMP_MIN;
      sampler.dadjust = ROGUE_TEXSTATE_DADJUST_ZERO_UINT;
   }

   pvr_csb_pack (&descriptor->words[1], TEXSTATE_SAMPLER_WORD1, sampler) {}

   uint64_t mem_used = 0;
   /* Setup image descriptor for reg output. */
   result =
      pvr_spm_setup_texture_state_words(device,
                                        dword_count,
                                        framebuffer_size,
                                        hw_render->sample_count,
                                        next_scratch_buffer_addr,
                                        &mem_ptr[PVR_SPM_LOAD_DATA_REG_TEX],
                                        &mem_used);
   if (result != VK_SUCCESS)
      goto err_free_consts_buffer;

   next_scratch_buffer_addr =
      PVR_DEV_ADDR_OFFSET(next_scratch_buffer_addr, mem_used);

   /* Setup image descriptors for tile buffer outputs. */
   for (unsigned u = 0; u < hw_render->tile_buffers_count; ++u) {
      unsigned tile_buffer_tex_state_location =
         pvr_uscgen_spm_buffer_data(u, false);

      result = pvr_spm_setup_texture_state_words(
         device,
         dword_count,
         framebuffer_size,
         hw_render->sample_count,
         next_scratch_buffer_addr,
         &mem_ptr[tile_buffer_tex_state_location],
         &mem_used);
      if (result != VK_SUCCESS)
         goto err_free_consts_buffer;

      next_scratch_buffer_addr =
         PVR_DEV_ADDR_OFFSET(next_scratch_buffer_addr, mem_used);
   }

   load_program_state =
      &device->spm_load_state.load_program[spm_load_program_idx];

   result =
      pvr_pds_bgnd_program_create_and_upload(device,
                                             spm_bgobj_state->consts_buffer,
                                             consts_buffer_size,
                                             &pds_texture_data_upload);
   if (result != VK_SUCCESS)
      goto err_free_consts_buffer;

   spm_bgobj_state->pds_texture_data_upload = pds_texture_data_upload.pvr_bo;

   /* TODO: Is it worth to dedup this with pvr_pds_bgnd_pack_state() ? */

   /* clang-format off */
   pvr_csb_pack (&spm_bgobj_state->pds_reg_values[0],
                 CR_PDS_BGRND0_BASE,
                 value) {
      /* clang-format on */
      value.shader_addr = load_program_state->pds_pixel_program_offset;
      value.texunicode_addr = PVR_DEV_ADDR(
         device->pdsc_precomp_programs.texture_uniform_code.code_offset);
   }

   /* clang-format off */
   pvr_csb_pack (&spm_bgobj_state->pds_reg_values[1],
                 CR_PDS_BGRND1_BASE,
                 value) {
      /* clang-format on */
      value.texturedata_addr =
         PVR_DEV_ADDR(pds_texture_data_upload.data_offset);
   }

   pdsc_program *texture_uniform =
      device->pdsc_precomp_programs.texture_uniform;

   /* clang-format off */
   pvr_csb_pack (&spm_bgobj_state->pds_reg_values[2],
                 CR_PDS_BGRND3_SIZEINFO,
                 value) {
      /* clang-format on */
      value.usc_sharedsize =
         DIV_ROUND_UP(consts_buffer_size,
                      ROGUE_CR_PDS_BGRND3_SIZEINFO_USC_SHAREDSIZE_UNIT_SIZE);
      value.pds_texturestatesize = DIV_ROUND_UP(
         pdsc_program_data_size(texture_uniform),
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEXTURESTATESIZE_UNIT_SIZE);
      value.pds_tempsize =
         DIV_ROUND_UP(MAX2(pdsc_program_temps_used(texture_uniform), 1),
                      ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEMPSIZE_UNIT_SIZE);
   }

   return VK_SUCCESS;

err_free_consts_buffer:
   pvr_bo_free(device, spm_bgobj_state->consts_buffer);

   return result;
}
