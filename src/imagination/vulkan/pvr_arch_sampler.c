/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_sampler.h"

#include "vk_log.h"

#include "pvr_border.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_physical_device.h"
#include "util/half_float.h"
#include "vk_format.h"

static uint32_t
pvr_sampler_get_hw_filter_from_vk(const struct pvr_device_info *dev_info,
                                  VkFilter filter)
{
   switch (filter) {
   case VK_FILTER_NEAREST:
      return ROGUE_TEXSTATE_FILTER_POINT;
   case VK_FILTER_LINEAR:
      return ROGUE_TEXSTATE_FILTER_LINEAR;
   default:
      UNREACHABLE("Unknown filter type.");
   }
}

static uint32_t
pvr_sampler_get_hw_addr_mode_from_vk(VkSamplerAddressMode addr_mode)
{
   switch (addr_mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return ROGUE_TEXSTATE_ADDRMODE_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return ROGUE_TEXSTATE_ADDRMODE_FLIP;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      return ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      return ROGUE_TEXSTATE_ADDRMODE_FLIP_ONCE_THEN_CLAMP;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER;
   default:
      UNREACHABLE("Invalid sampler address mode.");
   }
}

static void pvr_sampler_word0_set_filter(void *word, uint32_t filter)
{
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 word0;

   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(word, &word0);
   word0.minfilter = filter;
   word0.magfilter = filter;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(word, &word0);
}

VkResult PVR_PER_ARCH(CreateSampler)(VkDevice _device,
                                     const VkSamplerCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkSampler *pSampler)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_sampler *sampler;
   float lod_rounding_bias;
   VkFilter min_filter;
   VkFilter mag_filter;
   VkResult result;
   float min_lod;
   float max_lod;

   sampler =
      vk_sampler_create(&device->vk, pCreateInfo, pAllocator, sizeof(*sampler));
   if (!sampler) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   mag_filter = pCreateInfo->magFilter;
   min_filter = pCreateInfo->minFilter;

   /* Replay: the border entries the captured sampler had. */
   uint32_t replay[2] = { 0, 0 };
   if (pCreateInfo->flags &
       VK_SAMPLER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT) {
      const VkOpaqueCaptureDescriptorDataCreateInfoEXT *capture =
         vk_find_struct_const(pCreateInfo->pNext,
                              OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT);
      if (capture && capture->opaqueCaptureDescriptorData)
         memcpy(replay, capture->opaqueCaptureDescriptorData, sizeof(replay));
   }
   sampler->replay_table_index = replay[0];

   const bool sw_ycbcr =
      sampler->vk.ycbcr_conversion &&
      pvr_ycbcr_format_is_sw(sampler->vk.ycbcr_conversion->state.format);

   sampler->formatless = vk_border_color_is_custom(sampler->vk.border_color) &&
                         sampler->vk.format == VK_FORMAT_UNDEFINED &&
                         !sampler->vk.ycbcr_conversion;

   /* A D16S8 view samples D24S8 texels; its border is laid out the same. */
   if (sampler->vk.format == VK_FORMAT_D16_UNORM_S8_UINT)
      sampler->vk.format = VK_FORMAT_D24_UNORM_S8_UINT;

   /* Without enhanced border colours the TPU decodes a compressed texture's
    * border as one block of its format, which cannot hold every colour. Sample
    * with the exact white and black borders instead and blend in the shader.
    */
   bool blend_border =
      !PVR_HAS_FEATURE(&device->pdevice->dev_info, tpu_border_colour_enhanced) &&
      sampler->vk.border_color == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT &&
      vk_format_is_compressed(sampler->vk.format);

   sampler->border0_table_index = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;

   if (blend_border) {
      /* The border takes the format's range, as a texel would. */
      const float lo = vk_format_is_snorm(sampler->vk.format) ? -1.0f : 0.0f;
      float c[4];
      for (unsigned i = 0; i < 4; i++)
         c[i] = CLAMP(sampler->vk.border_color_value.float32[i], lo, 1.0f);
      /* Built-in entries decode inexactly in compressed slots: use custom
       * exact white and transparent black entries.
       */
      struct pvr_sampler tmp = *sampler;
      tmp.vk.border_color_value = (VkClearColorValue){ .float32 = { 1, 1, 1, 1 } };
      result = pvr_arch_border_color_table_get_or_create_entry(
         device,
         &tmp,
         device->border_color_table,
         &sampler->border_color_table_index);
      if (result != VK_SUCCESS)
         goto err_free_sampler;

      tmp.vk.border_color_value = (VkClearColorValue){ .float32 = { 0 } };
      tmp.replay_table_index = replay[1];
      result = pvr_arch_border_color_table_get_or_create_entry(
         device,
         &tmp,
         device->border_color_table,
         &sampler->border0_table_index);
      if (result != VK_SUCCESS) {
         pvr_arch_border_color_table_release_entry(device->border_color_table,
                                                   sampler);
         goto err_free_sampler;
      }

      sampler->descriptor.meta[PCO_SAMPLER_META_BORDER_RG] =
         _mesa_float_to_half(c[0]) | ((uint32_t)_mesa_float_to_half(c[1]) << 16);
      sampler->descriptor.meta[PCO_SAMPLER_META_BORDER_BA] =
         _mesa_float_to_half(c[2]) | ((uint32_t)_mesa_float_to_half(c[3]) << 16);
      /* Nonzero meta selects the blend; -0.0 keeps it for a zero colour. */
      if (!sampler->descriptor.meta[PCO_SAMPLER_META_BORDER_RG] &&
          !sampler->descriptor.meta[PCO_SAMPLER_META_BORDER_BA])
         sampler->descriptor.meta[PCO_SAMPLER_META_BORDER_RG] = 0x8000;
   } else if (sampler->formatless) {
      /* Its own entry fills every slot: made only if sampled without a view. */
      sampler->border_color_table_index = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      sampler->entry_pending = true;
   } else {
      result = pvr_arch_border_color_table_get_or_create_entry(
         device,
         sampler,
         device->border_color_table,
         &sampler->border_color_table_index);
      if (result != VK_SUCCESS)
         goto err_free_sampler;
   }

   if (PVR_HAS_QUIRK(&device->pdevice->dev_info, 51025)) {
      /* The min/mag filters may need adjustment here, the GPU should decide
       * which of the two filters to use based on the clamped LOD value: LOD
       * <= 0 implies magnification, while LOD > 0 implies minification.
       *
       * As a workaround, we override magFilter with minFilter if we know that
       * the magnification filter will never be used due to clamping anyway
       * (i.e. minLod > 0). Conversely, we override minFilter with magFilter
       * if maxLod <= 0.
       */
      if (pCreateInfo->minLod > 0.0f) {
         /* The clamped LOD will always be positive => always minify. */
         mag_filter = pCreateInfo->minFilter;
      }

      if (pCreateInfo->maxLod <= 0.0f) {
         /* The clamped LOD will always be negative or zero => always
          * magnify.
          */
         min_filter = pCreateInfo->magFilter;
      }
   }

   if (pCreateInfo->compareEnable) {
      sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] =
         pCreateInfo->compareOp;
   } else {
      sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] =
         VK_COMPARE_OP_NEVER;
   }

   sampler->descriptor.meta[PCO_SAMPLER_META_MIRROR_UV] =
      (pCreateInfo->addressModeU == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT) |
      ((pCreateInfo->addressModeV == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT)
       << 1);

   sampler->border_alt_table_index =
      sampler->vk.border_color == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
         ? device->border_color_table->opaque_black_alt
         : sampler->border_color_table_index;

   pvr_csb_pack (&sampler->descriptor.words[0], TEXSTATE_SAMPLER_WORD0, word) {
      const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
      const float lod_clamp_max = (float)ROGUE_TEXSTATE_CLAMP_MAX /
                                  (1 << ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      const float max_dadjust = ((float)(ROGUE_TEXSTATE_DADJUST_MAX_UINT -
                                         ROGUE_TEXSTATE_DADJUST_ZERO_UINT)) /
                                (1 << ROGUE_TEXSTATE_DADJUST_FRACTIONAL_BITS);
      const float min_dadjust = ((float)(ROGUE_TEXSTATE_DADJUST_MIN_UINT -
                                         ROGUE_TEXSTATE_DADJUST_ZERO_UINT)) /
                                (1 << ROGUE_TEXSTATE_DADJUST_FRACTIONAL_BITS);

      word.magfilter = pvr_sampler_get_hw_filter_from_vk(dev_info, mag_filter);
      word.minfilter = pvr_sampler_get_hw_filter_from_vk(dev_info, min_filter);

      if (pCreateInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR)
         word.mipfilter = true;

      word.addrmode_u =
         pvr_sampler_get_hw_addr_mode_from_vk(pCreateInfo->addressModeU);
      word.addrmode_v =
         pvr_sampler_get_hw_addr_mode_from_vk(pCreateInfo->addressModeV);
      word.addrmode_w =
         pvr_sampler_get_hw_addr_mode_from_vk(pCreateInfo->addressModeW);

      /* The Vulkan 1.0.205 spec says:
       *
       *    The absolute value of mipLodBias must be less than or equal to
       *    VkPhysicalDeviceLimits::maxSamplerLodBias.
       */
      word.dadjust =
         ROGUE_TEXSTATE_DADJUST_ZERO_UINT +
         util_signed_fixed(
            CLAMP(pCreateInfo->mipLodBias, min_dadjust, max_dadjust),
            ROGUE_TEXSTATE_DADJUST_FRACTIONAL_BITS);

      word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_DISABLED;
      if (pCreateInfo->anisotropyEnable) {
         if (pCreateInfo->maxAnisotropy >= 16.0f)
            word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_X16;
         else if (pCreateInfo->maxAnisotropy >= 8.0f)
            word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_X8;
         else if (pCreateInfo->maxAnisotropy >= 4.0f)
            word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_X4;
         else if (pCreateInfo->maxAnisotropy >= 2.0f)
            word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_X2;
      }

      if (PVR_HAS_QUIRK(&device->pdevice->dev_info, 51025) &&
          pCreateInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST) {
         /* When MIPMAP_MODE_NEAREST is enabled, the LOD level should be
          * selected by adding 0.5 and then truncating the input LOD value.
          * This hardware adds the 0.5 bias before clamping against
          * lodmin/lodmax, while Vulkan specifies the bias to be added after
          * clamping. We compensate for this difference by adding the 0.5
          * bias to the LOD bounds, too.
          */
         lod_rounding_bias = 0.5f;
      } else {
         lod_rounding_bias = 0.0f;
      }

      min_lod = pCreateInfo->minLod + lod_rounding_bias;
      word.minlod = util_unsigned_fixed(CLAMP(min_lod, 0.0f, lod_clamp_max),
                                        ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);

      max_lod = pCreateInfo->maxLod + lod_rounding_bias;
      word.maxlod = util_unsigned_fixed(CLAMP(max_lod, 0.0f, lod_clamp_max),
                                        ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);

      word.bordercolor_index = sampler->border_color_table_index;

      if (pCreateInfo->unnormalizedCoordinates)
         word.non_normalized_coords = true;

      /* These fields overlap with plane addresses on rogue */
      if (sampler->vk.ycbcr_conversion && !sw_ycbcr) {
         word.bordercolor_index = 0;
         word.addrmode_w = ROGUE_TEXSTATE_ADDRMODE_REPEAT;
      }
   }

   pvr_csb_pack (&sampler->descriptor.words[1], TEXSTATE_SAMPLER_WORD1, word) {
      word.cemedge_dontfilter =
         (pCreateInfo->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT);
   }

#ifndef NDEBUG
   /* YUV plane addresses are stored in the sampler on rogue. We need to add
    * them whilst writing descriptor sets. We assert here that none of the
    * bits that overlap with plane addresses are set.
    */
   if (sampler->vk.ycbcr_conversion && !sw_ycbcr) {
      uint64_t yuv_word0_addr_mask = 0;
      pvr_csb_pack (&yuv_word0_addr_mask, TEXSTATE_SAMPLER_WORD0, word) {
         word.texaddr_plane2_lo = PVR_DEV_ADDR(~0);
      }
      assert(!(sampler->descriptor.words[0] & yuv_word0_addr_mask));
   }
#endif

   /* Setup gather sampler. */

   struct ROGUE_TEXSTATE_SAMPLER_WORD0 word0;
   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(&sampler->descriptor.words[0], &word0);
   word0.mipfilter = false;
   word0.minfilter = ROGUE_TEXSTATE_FILTER_LINEAR;
   word0.magfilter = ROGUE_TEXSTATE_FILTER_LINEAR;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->descriptor.gather_words[0],
                                     &word0);

   memcpy(&sampler->descriptor.gather_words[1],
          &sampler->descriptor.words[1],
          sizeof(sampler->descriptor.words[1]));

   /* The black-border pair for the shader blend. */
   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(&sampler->descriptor.words[0], &word0);
   word0.bordercolor_index = sampler->border0_table_index;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->descriptor.border0_words[0],
                                     &word0);
   sampler->descriptor.border0_words[1] = sampler->descriptor.words[1];

   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(&sampler->descriptor.gather_words[0],
                                       &word0);
   word0.bordercolor_index = sampler->border0_table_index;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(
      &sampler->descriptor.border0_gather_words[0],
      &word0);
   sampler->descriptor.border0_gather_words[1] = sampler->descriptor.words[1];

   /* Explicit LOD of zero: the LOD range pinned to clamp(bias, minLod,
    * maxLod), one filter for both cases, no anisotropy.
    */
   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(&sampler->descriptor.words[0], &word0);
   {
      const float lod_clamp_max = (float)ROGUE_TEXSTATE_CLAMP_MAX /
                                  (1 << ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      const float lod0 = CLAMP(pCreateInfo->mipLodBias, pCreateInfo->minLod,
                               pCreateInfo->maxLod);
      const uint32_t pinned =
         util_unsigned_fixed(CLAMP(lod0 + lod_rounding_bias, 0.0f,
                                   lod_clamp_max),
                             ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);

      if (lod0 > 0.0f)
         word0.magfilter = word0.minfilter;
      else
         word0.minfilter = word0.magfilter;
      word0.minlod = pinned;
      word0.maxlod = pinned;
      word0.dadjust = ROGUE_TEXSTATE_DADJUST_ZERO_UINT;
      word0.anisoctl = ROGUE_TEXSTATE_ANISOCTL_DISABLED;
   }
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->descriptor.lod0_words[0],
                                     &word0);
   sampler->descriptor.lod0_words[1] = sampler->descriptor.words[1];

   /* Texel fetches: the sampler's filters, LOD range and bias do not apply. */
   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(&sampler->descriptor.words[0], &word0);
   word0.minfilter = ROGUE_TEXSTATE_FILTER_POINT;
   word0.magfilter = ROGUE_TEXSTATE_FILTER_POINT;
   word0.mipfilter = false;
   word0.minlod = ROGUE_TEXSTATE_CLAMP_MIN;
   word0.maxlod = ROGUE_TEXSTATE_CLAMP_MIN;
   word0.dadjust = ROGUE_TEXSTATE_DADJUST_ZERO_UINT;
   word0.anisoctl = ROGUE_TEXSTATE_ANISOCTL_DISABLED;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->descriptor.fetch0_words[0],
                                     &word0);
   sampler->descriptor.fetch0_words[1] = sampler->descriptor.words[1];

   word0.maxlod = ROGUE_TEXSTATE_CLAMP_MAX;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->descriptor.fetch_words[0],
                                     &word0);
   sampler->descriptor.fetch_words[1] = sampler->descriptor.words[1];

   sampler->plane_count = 1;
   if (sw_ycbcr) {
      const struct vk_ycbcr_conversion_state *conv =
         &sampler->vk.ycbcr_conversion->state;
      const uint32_t chroma_filter =
         pvr_sampler_get_hw_filter_from_vk(&device->pdevice->dev_info,
                                           conv->chroma_filter);
      struct pvr_sampler_descriptor *chroma = &sampler->chroma_descriptor;

      sampler->plane_count = vk_format_get_plane_count(conv->format);
      *chroma = sampler->descriptor;
      pvr_sampler_word0_set_filter(chroma->words, chroma_filter);
      pvr_sampler_word0_set_filter(chroma->border0_words, chroma_filter);
      pvr_sampler_word0_set_filter(chroma->lod0_words, chroma_filter);
   }

   if (sampler->formatless) {
      const VkSamplerBorderColorComponentMappingCreateInfoEXT *mapping =
         vk_find_struct_const(
            pCreateInfo->pNext,
            SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT);

      sampler->create_info = *pCreateInfo;
      sampler->create_info.pNext = NULL;
      sampler->has_component_mapping = mapping != NULL;
      if (mapping) {
         sampler->component_mapping = *mapping;
         sampler->component_mapping.pNext = NULL;
      }
      simple_mtx_init(&sampler->view_mtx, mtx_plain);
   }

   *pSampler = pvr_sampler_to_handle(sampler);

   return VK_SUCCESS;

err_free_sampler:
   vk_object_free(&device->vk, pAllocator, sampler);

err_out:
   return result;
}

void PVR_PER_ARCH(DestroySampler)(VkDevice _device,
                                  VkSampler _sampler,
                                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_sampler, sampler, _sampler);

   if (!sampler)
      return;

   if (sampler->formatless) {
      for (uint32_t i = 0; i < sampler->view_count; i++) {
         PVR_PER_ARCH(DestroySampler)(_device,
                                      pvr_sampler_to_handle(
                                         sampler->views[i].sampler),
                                      &device->vk.alloc);
      }
      simple_mtx_destroy(&sampler->view_mtx);
   }

   pvr_arch_border_color_table_release_entry(device->border_color_table,
                                             sampler);

   if (sampler->border0_table_index != VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK) {
      struct pvr_sampler tmp = *sampler;
      tmp.border_color_table_index = sampler->border0_table_index;
      pvr_arch_border_color_table_release_entry(device->border_color_table,
                                                &tmp);
   }

   vk_sampler_destroy(&device->vk, pAllocator, &sampler->vk);
}

/* The sampler a formatless custom border colour samples this view format
 * with: one made as if the colour carried that format. Falls back to the
 * formatless sampler when none can be made.
 */
struct pvr_sampler *
PVR_PER_ARCH(sampler_for_view)(struct pvr_device *device,
                               struct pvr_sampler *sampler,
                               VkFormat view_format)
{
   struct pvr_sampler *result = sampler;

   if (!sampler->formatless)
      return sampler;

   if (view_format == VK_FORMAT_UNDEFINED) {
      PVR_PER_ARCH(sampler_ensure_entry)(device, sampler);
      return sampler;
   }

   simple_mtx_lock(&sampler->view_mtx);

   for (uint32_t i = 0; i < sampler->view_count; i++) {
      if (sampler->views[i].format == view_format) {
         result = sampler->views[i].sampler;
         goto out;
      }
   }

   if (sampler->view_count < ARRAY_SIZE(sampler->views)) {
      VkSamplerReductionModeCreateInfo reduction = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
         .reductionMode = sampler->vk.reduction_mode,
      };
      VkSamplerCustomBorderColorCreateInfoEXT border = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
         .pNext = &reduction,
         .customBorderColor = sampler->vk.border_color_value,
         .format = view_format,
      };
      VkSamplerBorderColorComponentMappingCreateInfoEXT mapping =
         sampler->component_mapping;
      VkSamplerCreateInfo info = sampler->create_info;
      VkSampler handle;

      if (sampler->has_component_mapping) {
         mapping.pNext = &border;
         info.pNext = &mapping;
      } else {
         info.pNext = &border;
      }

      if (PVR_PER_ARCH(CreateSampler)(pvr_device_to_handle(device),
                                      &info,
                                      &device->vk.alloc,
                                      &handle) == VK_SUCCESS) {
         result = pvr_sampler_from_handle(handle);
         sampler->views[sampler->view_count].format = view_format;
         sampler->views[sampler->view_count].sampler = result;
         sampler->view_count++;
      }
   }

out:
   simple_mtx_unlock(&sampler->view_mtx);

   if (result == sampler)
      PVR_PER_ARCH(sampler_ensure_entry)(device, sampler);

   return result;
}

/* Give a formatless sampler its own entry on first use without a view. Keeps
 * a built-in border if the table is full.
 */
void PVR_PER_ARCH(sampler_ensure_entry)(struct pvr_device *device,
                                        struct pvr_sampler *sampler)
{
   if (!sampler->formatless)
      return;

   simple_mtx_lock(&sampler->view_mtx);

   if (sampler->entry_pending) {
      uint32_t index;

      sampler->entry_pending = false;
      if (pvr_arch_border_color_table_get_or_create_entry(
             device,
             sampler,
             device->border_color_table,
             &index) == VK_SUCCESS) {
         const uint64_t mask = BITFIELD64_RANGE(50, 6);
         uint64_t *const word0[] = {
            &sampler->descriptor.words[0],
            &sampler->descriptor.gather_words[0],
            &sampler->descriptor.lod0_words[0],
            &sampler->descriptor.fetch0_words[0],
            &sampler->descriptor.fetch_words[0],
         };

         sampler->border_color_table_index = index;
         sampler->border_alt_table_index = index;
         for (unsigned i = 0; i < ARRAY_SIZE(word0); i++)
            *word0[i] = (*word0[i] & ~mask) | ((uint64_t)index << 50);
      }
   }

   simple_mtx_unlock(&sampler->view_mtx);
}
