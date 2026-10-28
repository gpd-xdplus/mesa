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

#ifndef PVR_IMAGE_H
#define PVR_IMAGE_H

#include <stdint.h>

#include "util/simple_mtx.h"
#include "vk_image.h"

#include "pvr_common.h"
#include "pvr_types.h"

#define PVR_MAX_PLANE_COUNT 3

struct pvr_device;
struct pvr_sparse;

struct pvr_mip_level {
   /* Offset of the mip level in bytes */
   uint32_t offset;

   /* Aligned mip level size in bytes */
   uint32_t size;

   /* Aligned row length in bytes */
   uint32_t pitch;

   /* Aligned height in bytes */
   uint32_t height_pitch;
};

struct pvr_image_plane {
   /* Derived and other state */
   VkExtent3D physical_extent;

   VkDeviceSize layer_size;
   VkDeviceSize size;
   VkDeviceSize offset;

   struct pvr_mip_level mip_levels[14];

   /* A disjoint image's planes 1 and 2 are bound here; plane 0 is the image's
    * own binding.
    */
   struct pvr_winsys_vma *vma;
   pvr_dev_addr_t dev_addr;
   struct pvr_device_memory *host_mem;
   VkDeviceSize host_offset;
};

struct pvr_image {
   struct vk_image vk;

   /* vma this image is bound to */
   struct pvr_winsys_vma *vma;

   /* Device address the image is mapped to in device virtual address space */
   pvr_dev_addr_t dev_addr;

   /* The memory and offset the image is bound at, for host copies. */
   struct pvr_device_memory *host_mem;
   VkDeviceSize host_offset;

   enum pvr_memlayout memlayout;

   VkDeviceSize alignment;
   VkDeviceSize total_size;

   /* Where an imported plane starts inside its dma-buf; chroma planes of a
    * YUV buffer share one and are imported as images of their own.
    */
   VkDeviceSize import_offset;

   uint8_t plane_count;
   struct pvr_image_plane planes[PVR_MAX_PLANE_COUNT];

   /* D16_UNORM_S8_UINT, stored as D24_UNORM_S8_UINT: the ZLS has no packed
    * 16-bit depth with stencil.
    */
   bool d16s8;

   /* Each plane is bound on its own, at offset 0 of its memory. */
   bool disjoint;

   /* Address range of a sparse image, which never binds a vma. */
   struct pvr_sparse *sparse;
};

/* The address a plane's offsets are relative to. */
static inline pvr_dev_addr_t pvr_image_plane_base(const struct pvr_image *image,
                                                  unsigned plane)
{
   return image->disjoint && plane ? image->planes[plane].dev_addr
                                   : image->dev_addr;
}

static inline pvr_dev_addr_t pvr_image_plane_addr(const struct pvr_image *image,
                                                  unsigned plane)
{
   return PVR_DEV_ADDR_OFFSET(pvr_image_plane_base(image, plane),
                              image->planes[plane].offset);
}

/* Bytes of memory one plane of a disjoint image is bound to. */
static inline VkDeviceSize
pvr_image_plane_bind_size(const struct pvr_image *image, unsigned plane)
{
   return image->planes[plane].offset + image->planes[plane].size;
}

static inline struct pvr_device_memory *
pvr_image_plane_host_mem(const struct pvr_image *image, unsigned plane)
{
   return image->disjoint && plane ? image->planes[plane].host_mem
                                   : image->host_mem;
}

static inline VkDeviceSize
pvr_image_plane_host_offset(const struct pvr_image *image, unsigned plane)
{
   return image->disjoint && plane ? image->planes[plane].host_offset
                                   : image->host_offset;
}

/* Gets the first plane and asserts we only have one plane. For use in areas
 * where we never want to deal with multiplanar images.
 */
static inline struct pvr_image_plane *pvr_single_plane(struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

static inline const struct pvr_image_plane *
pvr_single_plane_const(const struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

static inline struct pvr_image_plane *
pvr_plane_from_aspect(struct pvr_image *image, VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

static inline const struct pvr_image_plane *
pvr_plane_from_aspect_const(const struct pvr_image *image,
                            VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane_const(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

struct pvr_image_view {
   struct vk_image_view vk;

   /* Prepacked Texture Image dword 0 and 1. It will be copied to the
    * descriptor info during pvr_UpdateDescriptorSets().
    *
    * We create separate texture states for sampling, storage and input
    * attachment cases.
    */
   struct pvr_image_descriptor image_state[PVR_TEXTURE_STATE_MAX_ENUM];

   /* Prepacked Sampler Words with YCbCr plane addresses */
   uint64_t sampler_words[ROGUE_NUM_TEXSTATE_SAMPLER_WORDS];

   /* Opaque black borders take the alternate border table entry. */
   bool border_alt;

   /* Per-plane sample states of a YCbCr view converted in the shader. */
   uint8_t plane_count;
   struct pvr_image_descriptor plane_state[PVR_MAX_PLANE_COUNT];

   /* Implicit 2, 4 and 8 sample attachments of a single-sampled view
    * rendered multisampled, made on first use.
    */
   simple_mtx_t mrtss_mtx;
   struct {
      VkImage image;
      VkDeviceMemory memory;
      struct pvr_image_view *view;
   } mrtss[3];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image_view,
                               vk.base,
                               VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)

static inline const struct pvr_image *
vk_to_pvr_image(const struct vk_image *image)
{
   return container_of(image, const struct pvr_image, vk);
}

static inline const struct pvr_image *
pvr_image_view_get_image(const struct pvr_image_view *const iview)
{
   return vk_to_pvr_image(iview->vk.image);
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout);

void pvr_image_init(struct pvr_device *device,
                    const VkImageCreateInfo *pCreateInfo,
                    struct pvr_image *image);
void pvr_image_fini(struct pvr_device *device, struct pvr_image *image);

#ifdef PVR_PER_ARCH
VkResult PVR_PER_ARCH(image_view_get_mrtss)(struct pvr_device *device,
                                            struct pvr_image_view *iview,
                                            uint32_t samples,
                                            struct pvr_image_view **view_out);
#   define pvr_arch_image_view_get_mrtss PVR_PER_ARCH(image_view_get_mrtss)

VkResult PVR_PER_ARCH(pack_buffer_view_state)(struct pvr_device *device,
                                              pvr_dev_addr_t addr,
                                              VkFormat format,
                                              uint64_t range,
                                              struct pvr_image_descriptor *state);
#   define pvr_arch_pack_buffer_view_state PVR_PER_ARCH(pack_buffer_view_state)
#endif

#ifdef VK_USE_PLATFORM_ANDROID_KHR
struct AHardwareBuffer;

VkResult pvr_image_init_ahb(struct pvr_device *device,
                            struct pvr_image *image,
                            struct AHardwareBuffer *ahb);
#endif

#endif /* PVR_IMAGE_H */
