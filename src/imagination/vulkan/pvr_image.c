/*
 * Copyright © 2022 Imagination Technologies Ltd.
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

#include "pvr_image.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "drm-uapi/drm_fourcc.h"
#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_sparse.h"
#include "pvr_tex_state.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "wsi_common.h"

#ifdef VK_USE_PLATFORM_ANDROID_KHR
#   include "vk_android.h"
#   include "vulkan/vk_android_native_buffer.h"
#endif

static void pvr_image_init_memlayout(struct pvr_image *image)
{
   switch (image->vk.tiling) {
   default:
      UNREACHABLE("bad VkImageTiling");
   case VK_IMAGE_TILING_OPTIMAL:
      /* Planes sampled in the shader twiddle like their plane formats. */
      if (image->vk.wsi_legacy_scanout ||
          (vk_format_get_ycbcr_info(image->vk.format) &&
           !pvr_ycbcr_format_is_sw(image->vk.format)))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      else if (image->vk.image_type == VK_IMAGE_TYPE_3D)
         image->memlayout = PVR_MEMLAYOUT_3DTWIDDLED;
      else
         image->memlayout = PVR_MEMLAYOUT_TWIDDLED;
      break;
   case VK_IMAGE_TILING_LINEAR:
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      /* Support only LINEAR now */
      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR);
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   }
}

static void pvr_image_plane_init_physical_extent(
   struct pvr_image *image,
   const VkImageCreateInfo *pCreateInfo,
   unsigned pbe_stride_align,
   const struct vk_format_ycbcr_info *ycbcr_info,
   uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   /* clang-format off */
   if (image->vk.mip_levels > 1 ||
      image->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
      image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      /* clang-format on */
      plane->physical_extent.width =
         util_next_power_of_two(image->vk.extent.width);
      plane->physical_extent.height =
         util_next_power_of_two(image->vk.extent.height);
      plane->physical_extent.depth =
         util_next_power_of_two(image->vk.extent.depth);
   } else {
      assert(image->memlayout == PVR_MEMLAYOUT_LINEAR);
      plane->physical_extent = image->vk.extent;

      /* Align the image for being rendered to (written by the PBE); a
       * subsampled plane keeps that alignment after the division.
       */
      unsigned subsample = 1;
      for (unsigned p = 0; ycbcr_info && p < ycbcr_info->n_planes; p++)
         subsample = MAX2(subsample, ycbcr_info->planes[p].denominator_scales[0]);
      plane->physical_extent.width =
         align(plane->physical_extent.width, pbe_stride_align * subsample);

      if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
         const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
            vk_find_struct_const(
               pCreateInfo->pNext,
               IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
         if (explicit_mod) {
            const uint32_t bpp = vk_format_get_blocksize(
               vk_format_get_plane_format(image->vk.format, i));
            /* The pitch is the plane's own; undo the subsampling below. */
            const uint32_t subsample =
               ycbcr_info ? ycbcr_info->planes[i].denominator_scales[0] : 1;
            plane->physical_extent.width =
              explicit_mod->pPlaneLayouts[i].rowPitch / bpp * subsample;
            if (i == 0)
               image->import_offset = explicit_mod->pPlaneLayouts[0].offset;
         }
      }
   }

   if (ycbcr_info) {
      plane->physical_extent.width /=
         ycbcr_info->planes[i].denominator_scales[0];
      plane->physical_extent.height /=
         ycbcr_info->planes[i].denominator_scales[1];
   }
}

static void pvr_image_init_physical_extent(struct pvr_image *image,
                                           const VkImageCreateInfo *pCreateInfo,
                                           unsigned pbe_stride_align)
{
   assert(image->memlayout != PVR_MEMLAYOUT_UNDEFINED);

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(image->vk.format);

   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_init_physical_extent(image,
                                           pCreateInfo,
                                           pbe_stride_align,
                                           ycbcr_info,
                                           plane);
   }
}

static void pvr_image_plane_setup_mip_levels(struct pvr_image *image, uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   VkFormat plane_format = vk_format_get_plane_format(image->vk.format, i);

   const uint32_t extent_alignment =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? 4 : 1;
   const unsigned int cpp = vk_format_get_blocksize(plane_format);
   VkExtent3D extent =
      vk_image_extent_to_elements(&image->vk, plane->physical_extent);

   /* The TPU sizes a compressed twiddled level from the power of two of the
    * block count, not from the padded texel extent; they differ unless the
    * block is 4x4, and the texel rule under-allocates the levels it reads.
    */
   if (vk_format_is_compressed(plane_format) &&
       (image->vk.mip_levels > 1 ||
        image->memlayout == PVR_MEMLAYOUT_TWIDDLED)) {
      extent.width = util_next_power_of_two(
         DIV_ROUND_UP(image->vk.extent.width,
                      vk_format_get_blockwidth(plane_format)));
      extent.height = util_next_power_of_two(
         DIV_ROUND_UP(image->vk.extent.height,
                      vk_format_get_blockheight(plane_format)));
   }

   assert(image->vk.mip_levels <= ARRAY_SIZE(plane->mip_levels));

   plane->layer_size = 0;
   bool tail_added = false;

   for (uint32_t i = 0; i < image->vk.mip_levels; i++) {
      struct pvr_mip_level *mip_level = &plane->mip_levels[i];
      tail_added = extent.width == 1 && extent.height == 1 && extent.depth == 1;

      mip_level->pitch = cpp * align(extent.width, extent_alignment);
      mip_level->height_pitch = align(extent.height, extent_alignment);
      mip_level->size = image->vk.samples * mip_level->pitch *
                        mip_level->height_pitch *
                        align(extent.depth, extent_alignment);
      mip_level->offset = plane->layer_size;

      plane->layer_size += mip_level->size;

      extent.height = u_minify(extent.height, 1);
      extent.width = u_minify(extent.width, 1);
      extent.depth = u_minify(extent.depth, 1);
   }

   if (image->vk.mip_levels > 1) {
      /* The hw strides layers by the physical extent's full mip chain down to
       * 1x1x1, which can be a level longer than the API chain. */
      while (!tail_added) {
         const uint32_t height_pitch = align(extent.height, extent_alignment);
         const uint32_t pitch = cpp * align(extent.width, extent_alignment);

         plane->layer_size += image->vk.samples * pitch * height_pitch *
                              align(extent.depth, extent_alignment);
         tail_added = extent.width == 1 && extent.height == 1 && extent.depth == 1;

         extent.height = u_minify(extent.height, 1);
         extent.width = u_minify(extent.width, 1);
         extent.depth = u_minify(extent.depth, 1);
      }
   }

   /* TODO: It might be useful to store the alignment in the image so it can be
    * checked (via an assert?) when setting
    * RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN, assuming this is where the
    * requirement comes from.
    */
   if (image->vk.array_layers > 1)
      plane->layer_size = align64(plane->layer_size, image->alignment);

   plane->size = plane->layer_size * image->vk.array_layers;
}

static void pvr_image_setup_mip_levels(struct pvr_image *image)
{
   VkDeviceSize offset = 0;
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_setup_mip_levels(image, plane);

      offset = align(offset, image->alignment);
      image->planes[plane].offset = image->disjoint ? 0 : offset;
      offset += image->planes[plane].size;
   }

   image->total_size = offset;
}

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info);

static VkResult pvr_pick_modifier(const VkImageCreateInfo *pCreateInfo,
                                  unsigned pbe_stride_align,
                                  uint64_t *modifier)
{
   const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);

   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
      vk_find_struct_const(
         pCreateInfo->pNext,
         IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);

   /* Only support LINEAR now */
   *modifier = DRM_FORMAT_MOD_INVALID;

   if (mod_list)
      for (unsigned i = 0; i < mod_list->drmFormatModifierCount; i++)
         if (mod_list->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_LINEAR)
            *modifier = DRM_FORMAT_MOD_LINEAR;

   if (explicit_mod) {
      const struct vk_format_ycbcr_info *ycbcr_info =
         vk_format_get_ycbcr_info(pCreateInfo->format);
      const uint32_t plane_count = vk_format_get_plane_count(pCreateInfo->format);

      assert(explicit_mod->drmFormatModifier == DRM_FORMAT_MOD_LINEAR &&
             explicit_mod->drmFormatModifierPlaneCount == plane_count);
      *modifier = explicit_mod->drmFormatModifier;

      for (uint32_t p = 0; p < plane_count; p++) {
         const VkSubresourceLayout *layout = &explicit_mod->pPlaneLayouts[p];
         const uint32_t bpp = vk_format_get_blocksize(
            vk_format_get_plane_format(pCreateInfo->format, p));
         const uint32_t width =
            pCreateInfo->extent.width /
            (ycbcr_info ? ycbcr_info->planes[p].denominator_scales[0] : 1);

         if (layout->rowPitch % (bpp * pbe_stride_align) != 0)
            return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

         if (layout->rowPitch < width * bpp)
            return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

         /* The texture unit addresses memory in 32-bit units. */
         if (layout->offset % 4 != 0 ||
             (p > 0 && !(pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT) &&
              layout->offset < explicit_mod->pPlaneLayouts[0].offset))
            return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
      }
   }

   return VK_SUCCESS;
}

#ifdef VK_USE_PLATFORM_ANDROID_KHR
/* Lays the image out the way gralloc laid the buffer out. */
static VkResult pvr_image_init_gralloc_layout(
   struct pvr_device *device,
   const VkImageCreateInfo *pCreateInfo,
   VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_info,
   struct pvr_image *image)
{
   VkImageCreateInfo create_info = *pCreateInfo;
   uint64_t modifier;
   VkResult result;

   /* Some gralloc versions report linear buffers with no modifier at all. */
   if (mod_info->drmFormatModifier == DRM_FORMAT_MOD_INVALID)
      mod_info->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;

   if (mod_info->drmFormatModifier != DRM_FORMAT_MOD_LINEAR ||
       mod_info->drmFormatModifierPlaneCount !=
          vk_format_get_plane_count(image->vk.format)) {
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }

   mod_info->pNext = pCreateInfo->pNext;
   create_info.pNext = mod_info;
   create_info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   /* An external format (YCbCr AHB) leaves the API format undefined. */
   create_info.format = image->vk.format;

   /* pvr_image_init() only asserts on the layout, so reject it here. */
   result = pvr_pick_modifier(&create_info,
                              get_pbe_stride_align(&device->pdevice->dev_info),
                              &modifier);
   if (result != VK_SUCCESS)
      return result;

   image->vk.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   pvr_image_init(device, &create_info, image);

   return VK_SUCCESS;
}

/* pCreateInfo must chain the VkNativeBufferANDROID to take the layout from. */
static VkResult pvr_image_init_anb(struct pvr_device *device,
                                   const VkImageCreateInfo *pCreateInfo,
                                   struct pvr_image *image)
{
   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layout;
   VkResult result;

   result = vk_android_get_anb_layout(pCreateInfo, &mod_info, &layout, 1);
   if (result != VK_SUCCESS)
      return result;

   return pvr_image_init_gralloc_layout(device, pCreateInfo, &mod_info, image);
}

/* An AHB image has no layout until the buffer backing it is known. */
VkResult pvr_image_init_ahb(struct pvr_device *device,
                            struct pvr_image *image,
                            struct AHardwareBuffer *ahb)
{
   const VkImageCreateInfo *create_info =
      image->vk.android_deferred_create_info;
   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layouts[3];
   VkResult result;

   if (!create_info || !ahb)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   /* Multi-planar buffers keep gralloc's plane offsets (see pvr_image_init). */
   result = vk_android_get_ahb_layout(ahb, &mod_info, layouts,
                                      ARRAY_SIZE(layouts));
   if (result != VK_SUCCESS)
      return result;

   return pvr_image_init_gralloc_layout(device, create_info, &mod_info, image);
}

static bool pvr_image_is_gralloc(const VkImageCreateInfo *pCreateInfo)
{
   const VkImageSwapchainCreateInfoKHR *swapchain_info =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_SWAPCHAIN_CREATE_INFO_KHR);

   const VkExternalMemoryImageCreateInfo *external_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           EXTERNAL_MEMORY_IMAGE_CREATE_INFO);

   if (vk_find_struct_const(pCreateInfo->pNext, NATIVE_BUFFER_ANDROID))
      return true;

   if (external_info &&
       (external_info->handleTypes &
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)) {
      return true;
   }

   return swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE;
}

static VkResult pvr_create_gralloc_image(struct pvr_device *device,
                                         const VkImageCreateInfo *pCreateInfo,
                                         const VkAllocationCallbacks *pAllocator,
                                         VkImage *pImage)
{
   struct pvr_image *image;
   VkResult result;

   image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (vk_image_is_android_native_buffer(&image->vk)) {
      result = pvr_image_init_anb(device, pCreateInfo, image);
      if (result == VK_SUCCESS) {
         /* The imported memory is owned by the image. */
         result = vk_android_import_anb(&device->vk,
                                        pCreateInfo,
                                        pAllocator,
                                        &image->vk);
      }
   } else {
      /* Swapchain alias or AHB: the buffer only shows up later. */
      result = vk_android_init_deferred_image(&device->vk,
                                              &image->vk,
                                              pCreateInfo,
                                              pAllocator);
   }

   if (result != VK_SUCCESS) {
      pvr_DestroyImage(pvr_device_to_handle(device),
                       pvr_image_to_handle(image),
                       pAllocator);
      return vk_error(device, result);
   }

   *pImage = pvr_image_to_handle(image);

   return VK_SUCCESS;
}

static VkResult pvr_bind_gralloc_alias(struct pvr_device *device,
                                       const VkBindImageMemoryInfo *bind_info,
                                       struct pvr_image *image,
                                       VkDeviceMemory *mem_out)
{
   VkImageCreateInfo *create_info = image->vk.android_deferred_create_info;
   const VkNativeBufferANDROID *anb =
      vk_find_struct_const(bind_info->pNext, NATIVE_BUFFER_ANDROID);
   VkNativeBufferANDROID local_anb;
   VkResult result;

   if (!create_info || !anb)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   local_anb = *anb;
   local_anb.pNext = create_info->pNext;
   create_info->pNext = &local_anb;
   result = pvr_image_init_anb(device, create_info, image);
   create_info->pNext = local_anb.pNext;
   if (result != VK_SUCCESS)
      return vk_error(device, result);

   result = vk_android_import_anb_memory(&device->vk,
                                         &image->vk,
                                         anb,
                                         &device->vk.alloc);
   if (result != VK_SUCCESS)
      return vk_error(device, result);

   *mem_out = image->vk.anb_memory;

   return VK_SUCCESS;
}
#endif /* VK_USE_PLATFORM_ANDROID_KHR */

VkResult pvr_CreateImage(VkDevice _device,
                         const VkImageCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkImage *pImage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image *image;

#ifdef VK_USE_PLATFORM_ANDROID_KHR
   /* On Android the swapchain handle belongs to the loader, not to wsi. */
   if (pvr_image_is_gralloc(pCreateInfo)) {
      return pvr_create_gralloc_image(device, pCreateInfo, pAllocator, pImage);
   }
#endif

   if (wsi_common_is_swapchain_image(pCreateInfo)) {
      return wsi_common_create_swapchain_image(&device->pdevice->wsi_device,
                                               pCreateInfo,
                                               pImage);
   }

   image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pvr_image_init(device, pCreateInfo, image);

   if (pCreateInfo->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) {
      VkResult result;

      assert(!image->disjoint && !image->import_offset);
      result = pvr_sparse_create(device,
                                 align64(image->total_size, image->alignment),
                                 0,
                                 false,
                                 PVR_WINSYS_HEAP_ALLOC_ANY,
                                 &image->sparse);
      if (result != VK_SUCCESS) {
         vk_image_destroy(&device->vk, pAllocator, &image->vk);
         return result;
      }

      image->dev_addr = image->sparse->vma->dev_addr;
      pvr_address_binding_report(device,
                                 &image->vk.base,
                                 image->sparse->vma->dev_addr.addr,
                                 image->sparse->vma->size,
                                 VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
   }

   *pImage = pvr_image_to_handle(image);

   return VK_SUCCESS;
}

void pvr_DestroyImage(VkDevice _device,
                      VkImage _image,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, _image);

   if (!image)
      return;

   pvr_image_fini(device, image);
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

void pvr_image_init(struct pvr_device *device,
                    const VkImageCreateInfo *pCreateInfo,
                    struct pvr_image *image)
{
   unsigned pbe_stride_align = get_pbe_stride_align(&device->pdevice->dev_info);

   if (image->vk.format == VK_FORMAT_D16_UNORM_S8_UINT) {
      image->vk.format = VK_FORMAT_D24_UNORM_S8_UINT;
      image->d16s8 = true;
   }

   image->plane_count = vk_format_get_plane_count(image->vk.format);
   image->alignment = device->pdevice->ws->page_size;
   image->disjoint = (pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT) &&
                     image->plane_count > 1;

   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      VkResult res = pvr_pick_modifier(pCreateInfo,
                                       pbe_stride_align,
                                       &image->vk.drm_format_mod);
      if (res != VK_SUCCESS)
         assert(res == VK_SUCCESS);

      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR);
   }

   pvr_image_init_memlayout(image);
   pvr_image_init_physical_extent(image, pCreateInfo, pbe_stride_align);
   pvr_image_setup_mip_levels(image);

   /* An imported multi-planar buffer: its planes are where gralloc put them. */
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
      vk_find_struct_const(pCreateInfo->pNext,
                           IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
   if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
       explicit_mod && image->disjoint) {
      /* Each plane's layout offset is into its own memory. */
      image->import_offset = 0;
      for (uint8_t plane = 0; plane < image->plane_count; plane++)
         image->planes[plane].offset = explicit_mod->pPlaneLayouts[plane].offset;
   } else if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
              explicit_mod && image->plane_count > 1) {
      image->total_size = 0;
      for (uint8_t plane = 0; plane < image->plane_count; plane++) {
         image->planes[plane].offset = explicit_mod->pPlaneLayouts[plane].offset -
                                       explicit_mod->pPlaneLayouts[0].offset;
         image->total_size = MAX2(image->total_size,
                                  image->planes[plane].offset +
                                     image->planes[plane].size);
      }
   }
}

/* An image inside its memory's whole mapping has no vma of its own. */
static void pvr_image_binding_report(struct pvr_device *device,
                                     struct pvr_image *image,
                                     VkDeviceAddressBindingTypeEXT type)
{
   if (image->vma) {
      pvr_address_binding_report(device,
                                 &image->vk.base,
                                 image->vma->dev_addr.addr,
                                 image->vma->size,
                                 type);
   } else {
      pvr_address_binding_report(device,
                                 &image->vk.base,
                                 image->dev_addr.addr,
                                 image->total_size,
                                 type);
   }
}

void pvr_image_fini(struct pvr_device *device, struct pvr_image *image)
{
   if (image->sparse) {
      pvr_address_binding_report(device,
                                 &image->vk.base,
                                 image->sparse->vma->dev_addr.addr,
                                 image->sparse->vma->size,
                                 VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
   }

   pvr_sparse_destroy(device, image->sparse);

   if (image->vma || (!image->sparse && image->dev_addr.addr)) {
      pvr_image_binding_report(device,
                               image,
                               VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
   }

   if (image->vma)
      pvr_unbind_memory(device, image->vma);

   for (uint8_t plane = 1; plane < image->plane_count; plane++) {
      if (!image->planes[plane].vma)
         continue;

      pvr_address_binding_report(device,
                                 &image->vk.base,
                                 image->planes[plane].vma->dev_addr.addr,
                                 image->planes[plane].vma->size,
                                 VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);

      pvr_unbind_memory(device, image->planes[plane].vma);
   }
}

/* clang-format off */
/* Consider a 4 page buffer object.
 *   _________________________________________
 *  |         |          |         |          |
 *  |_________|__________|_________|__________|
 *                  |
 *                  \__ offset (0.5 page size)
 *
 *                  |___size(2 pages)____|
 *
 *            |__VMA size required (3 pages)__|
 *
 *                  |
 *                  \__ returned dev_addr = vma + offset % page_size
 *
 *   VMA size = align(size + offset % page_size, page_size);
 *
 *   Note: the above handling is currently divided between generic
 *   driver code and winsys layer. Given are the details of how this is
 *   being handled.
 *   * As winsys vma allocation interface does not have offset information,
 *     it can not calculate the extra size needed to adjust for the unaligned
 *     offset. So generic code is responsible for allocating a VMA that has
 *     extra space to deal with the above scenario.
 *   * Remaining work of mapping the vma to bo is done by vma_map interface,
 *     as it contains offset information, we don't need to do any adjustments
 *     in the generic code for this part.
 *
 *  TODO: Look into merging heap_alloc and vma_map into single interface.
 */
/* clang-format on */

VkResult pvr_BindImageMemory2(VkDevice _device,
                              uint32_t bindInfoCount,
                              const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint32_t i;

   for (i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);
      VkDeviceSize offset = pBindInfos[i].memoryOffset;
      VkResult result;

#ifdef VK_USE_PLATFORM_ANDROID_KHR
      if (vk_image_is_android_native_buffer_alias(&image->vk)) {
         VkDeviceMemory _anb_memory;

         result = pvr_bind_gralloc_alias(device,
                                         &pBindInfos[i],
                                         image,
                                         &_anb_memory);
         if (result != VK_SUCCESS)
            goto err_unbind;

         mem = pvr_device_memory_from_handle(_anb_memory);
         offset = 0;
      } else if (vk_image_is_android_hardware_buffer(&image->vk)) {
         /* Normally laid out at allocation, through the dedicated info. */
         if (!image->total_size) {
            result =
               pvr_image_init_ahb(device, image, mem->vk.ahardware_buffer);
            if (result != VK_SUCCESS) {
               result = vk_error(device, result);
               goto err_unbind;
            }
         }
      }
#elif defined(PVR_USE_WSI_PLATFORM)
      const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

      if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
         VkDeviceMemory _swapchain_memory =
            wsi_common_get_memory(swapchain_info->swapchain,
                                  swapchain_info->imageIndex);
         VK_FROM_HANDLE(pvr_device_memory, swapchain_memory, _swapchain_memory);

         mem = swapchain_memory;
         offset = 0;
      }
#endif

      const VkBindImagePlaneMemoryInfo *plane_info =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_PLANE_MEMORY_INFO);
      if (image->disjoint && plane_info) {
         const unsigned p =
            pvr_plane_from_aspect(image, plane_info->planeAspect) -
            image->planes;
         struct pvr_image_plane *plane = &image->planes[p];

         result = pvr_bind_memory(device,
                                  mem,
                                  offset,
                                  pvr_image_plane_bind_size(image, p),
                                  image->alignment,
                                  p ? &plane->vma : &image->vma,
                                  p ? &plane->dev_addr : &image->dev_addr);
         if (result != VK_SUCCESS)
            goto err_unbind;

         if (p) {
            plane->host_mem = mem;
            plane->host_offset = offset;
         } else {
            image->host_mem = mem;
            image->host_offset = offset;
         }

         const struct pvr_winsys_vma *bound = p ? plane->vma : image->vma;
         pvr_address_binding_report(device,
                                    &image->vk.base,
                                    bound->dev_addr.addr,
                                    bound->size,
                                    VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);

         pvr_set_bind_status(pBindInfos[i].pNext, VK_SUCCESS);
         continue;
      }

      if (mem->vk.alloc_flags &
          VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) {
         /* Inside the memory's whole mapping, so the address replays. */
         image->vma = NULL;
         image->dev_addr = PVR_DEV_ADDR_OFFSET(mem->dev_addr,
                                               offset + image->import_offset);
      } else {
         result = pvr_bind_memory(device,
                                  mem,
                                  offset + image->import_offset,
                                  image->total_size,
                                  image->alignment,
                                  &image->vma,
                                  &image->dev_addr);
         if (result != VK_SUCCESS)
            goto err_unbind;
      }

      pvr_image_binding_report(device,
                               image,
                               VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
      image->host_mem = mem;
      image->host_offset = offset + image->import_offset;

      pvr_set_bind_status(pBindInfos[i].pNext, VK_SUCCESS);
      continue;

err_unbind:
      pvr_set_bind_status(pBindInfos[i].pNext, result);
      while (i--) {
         VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);
         const VkBindImagePlaneMemoryInfo *plane_info =
            vk_find_struct_const(pBindInfos[i].pNext,
                                 BIND_IMAGE_PLANE_MEMORY_INFO);
         struct pvr_winsys_vma **vma = &image->vma;

         if (image->disjoint && plane_info) {
            struct pvr_image_plane *plane =
               pvr_plane_from_aspect(image, plane_info->planeAspect);
            if (plane != image->planes)
               vma = &plane->vma;
         }

         if (*vma) {
            pvr_address_binding_report(device,
                                       &image->vk.base,
                                       (*vma)->dev_addr.addr,
                                       (*vma)->size,
                                       VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);

            pvr_unbind_memory(device, *vma);
         } else if (vma == &image->vma) {
            pvr_image_binding_report(device,
                                     image,
                                     VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
         }
         *vma = NULL;
      }

      return result;
   }

   return VK_SUCCESS;
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout)
{
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, subresource->aspectMask);
   const struct pvr_mip_level *mip_level =
      &plane->mip_levels[subresource->mipLevel];

   layout->offset = plane->offset +
                    subresource->arrayLayer * plane->layer_size +
                    mip_level->offset;
   layout->rowPitch = mip_level->pitch;
   layout->depthPitch = mip_level->pitch * mip_level->height_pitch;
   layout->arrayPitch = plane->layer_size;
   layout->size = mip_level->size;
}

void pvr_GetImageSubresourceLayout2(VkDevice device,
                                    VkImage _image,
                                    const VkImageSubresource2 *pSubresource,
                                    VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_image, image, _image);

   pvr_get_image_subresource_layout(image,
                                    &pSubresource->imageSubresource,
                                    &pLayout->subresourceLayout);

   VkSubresourceHostMemcpySize *memcpy_size =
      vk_find_struct(pLayout->pNext, SUBRESOURCE_HOST_MEMCPY_SIZE);
   if (memcpy_size)
      memcpy_size->size = pLayout->subresourceLayout.size;

   VkImageCompressionPropertiesEXT *compression =
      vk_find_struct(pLayout->pNext, IMAGE_COMPRESSION_PROPERTIES_EXT);
   if (compression) {
      compression->imageCompressionFlags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
      compression->imageCompressionFixedRateFlags =
         VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
   }
}

void pvr_GetDeviceImageSubresourceLayout(
   VkDevice _device,
   const VkDeviceImageSubresourceInfo *pInfo,
   VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   pvr_image_init(device, pInfo->pCreateInfo, &image);

   pvr_GetImageSubresourceLayout2(_device,
                                  pvr_image_to_handle(&image),
                                  pInfo->pSubresource,
                                  pLayout);

   pvr_image_fini(device, &image);
   vk_image_finish(&image.vk);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_csb.h"

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info)
{
   return PVR_HAS_FEATURE(dev_info, pbe_stride_align_1pixel)
             ? 1
             : ROGUE_PBESTATE_REG_WORD0_LINESTRIDE_UNIT_SIZE;
}
