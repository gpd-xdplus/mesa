/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

/* VK_EXT_host_image_copy: CPU copies between host memory and linear or
 * twiddled images, block by block.
 */

#include <stdlib.h>
#include <string.h>

#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"

#include "util/u_math.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_log.h"

static uint32_t pvr_twiddle2d(uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
   w = util_next_power_of_two(w);
   h = util_next_power_of_two(h);

   const uint32_t common_bits = util_logbase2(MIN2(w, h));
   uint32_t common = 0;

   for (uint32_t b = 0; b < common_bits; b++) {
      common |= ((y >> b) & 1) << (2 * b);
      common |= ((x >> b) & 1) << (2 * b + 1);
   }

   const uint32_t remaining = (x >> common_bits) | (y >> common_bits);

   return common | (remaining << (2 * common_bits));
}

static uint32_t pvr_twiddle3d(uint32_t x,
                              uint32_t y,
                              uint32_t z,
                              uint32_t w,
                              uint32_t h,
                              uint32_t d)
{
   w = util_next_power_of_two(MAX2(w, 4)) / 4;
   h = util_next_power_of_two(MAX2(h, 4)) / 4;
   d = util_next_power_of_two(MAX2(d, 4)) / 4;

   const uint32_t cx = x / 4, cy = y / 4, cz = z / 4;
   uint32_t cube = 0, shift = 0;

   for (uint32_t i = 0; w > 1 || h > 1 || d > 1; i++) {
      if (h > 1) {
         cube |= ((cy >> i) & 1) << shift++;
         h >>= 1;
      }
      if (w > 1) {
         cube |= ((cx >> i) & 1) << shift++;
         w >>= 1;
      }
      if (d > 1) {
         cube |= ((cz >> i) & 1) << shift++;
         d >>= 1;
      }
   }

   const uint32_t in_slice = (y & 1) | ((x & 1) << 1) | ((y & 2) << 1) |
                             ((x & 2) << 2);

   return cube * 4 * 4 * 4 + 4 * 4 * (z % 4) + in_slice;
}

/* Byte offset, from the image's start in its memory, of the block at x, y
 * (in blocks) and depth z of one layer of one level.
 */
static uint64_t pvr_host_block_offset(const struct pvr_image *image,
                                      const struct pvr_image_plane *plane,
                                      uint32_t level,
                                      uint32_t layer,
                                      uint32_t x,
                                      uint32_t y,
                                      uint32_t z,
                                      uint32_t block_size)
{
   const struct pvr_mip_level *mip = &plane->mip_levels[level];
   const uint32_t w = mip->pitch / block_size;
   const uint32_t h = mip->height_pitch;
   uint64_t offset = plane->offset + layer * plane->layer_size + mip->offset;

   switch (image->memlayout) {
   case PVR_MEMLAYOUT_LINEAR:
      return offset + (uint64_t)z * mip->pitch * h +
             (uint64_t)y * mip->pitch + (uint64_t)x * block_size;

   case PVR_MEMLAYOUT_TWIDDLED: {
      /* A level twiddles at its own extent, not the padded one. */
      const uint32_t bw = vk_format_get_blockwidth(image->vk.format);
      const uint32_t bh = vk_format_get_blockheight(image->vk.format);
      const uint32_t tw =
         DIV_ROUND_UP(u_minify(image->vk.extent.width, level), bw);
      const uint32_t th =
         DIV_ROUND_UP(u_minify(image->vk.extent.height, level), bh);
      return offset + (uint64_t)pvr_twiddle2d(x, y, tw, th) * block_size;
   }

   case PVR_MEMLAYOUT_3DTWIDDLED: {
      const uint32_t tw = u_minify(image->vk.extent.width, level);
      const uint32_t th = u_minify(image->vk.extent.height, level);
      const uint32_t td = u_minify(image->vk.extent.depth, level);
      return offset + (uint64_t)pvr_twiddle3d(x, y, z, tw, th, td) * block_size;
   }

   default:
      UNREACHABLE("unsupported memory layout");
   }
}

/* Each plane's map points where its offsets are relative to. */
struct pvr_image_host_map {
   uint8_t *planes[PVR_MAX_PLANE_COUNT];
   /* Byte range the copies touch, per binding, relative to its map. */
   uint64_t lo[PVR_MAX_PLANE_COUNT];
   uint64_t hi[PVR_MAX_PLANE_COUNT];
};

struct pvr_host_region {
   VkImageSubresourceLayers subres;
   VkOffset3D offset;
   VkExtent3D extent;
};

/* The byte range of one aspect of a region, relative to its plane's map.
 * The twiddle index grows with x and with y, so the corners bound it.
 */
static void pvr_host_region_range(const struct pvr_image *image,
                                  const struct pvr_host_region *region,
                                  VkImageAspectFlags aspect,
                                  VkHostImageCopyFlags flags,
                                  uint64_t *lo,
                                  uint64_t *hi)
{
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, aspect);
   const VkFormat format = vk_format_get_aspect_format(image->vk.format, aspect);
   const uint32_t bw = vk_format_get_blockwidth(format);
   const uint32_t bh = vk_format_get_blockheight(format);
   const bool packed_ds = vk_format_has_depth(image->vk.format) &&
                          vk_format_has_stencil(image->vk.format);
   const uint32_t bs = packed_ds ? vk_format_get_blocksize(image->vk.format)
                                 : vk_format_get_blocksize(format);
   const uint32_t layers =
      vk_image_subresource_layer_count(&image->vk, &region->subres);
   const uint32_t level = region->subres.mipLevel;
   const uint32_t l0 = region->subres.baseArrayLayer;
   const uint32_t l1 = l0 + layers - 1;

   if ((flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) ||
       image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      *lo = pvr_host_block_offset(image, plane, level, l0, 0, 0, 0, bs);
      *hi = pvr_host_block_offset(image, plane, level, l1, 0, 0, 0, bs) +
            plane->mip_levels[level].size;
      return;
   }

   const uint32_t x0 = region->offset.x / bw;
   const uint32_t y0 = region->offset.y / bh;
   const uint32_t x1 = x0 + DIV_ROUND_UP(region->extent.width, bw) - 1;
   const uint32_t y1 = y0 + DIV_ROUND_UP(region->extent.height, bh) - 1;
   const uint32_t z0 = region->offset.z;
   const uint32_t z1 = z0 + region->extent.depth - 1;

   *lo = pvr_host_block_offset(image, plane, level, l0, x0, y0, z0, bs);
   *hi = pvr_host_block_offset(image, plane, level, l1, x1, y1, z1, bs) + bs;
}

/* The planes of a non-disjoint image share plane 0's binding. */
static unsigned pvr_image_host_binding_count(const struct pvr_image *image)
{
   return image->disjoint ? image->plane_count : 1;
}

static VkDeviceSize pvr_image_host_binding_size(const struct pvr_image *image,
                                                unsigned plane)
{
   return image->disjoint ? pvr_image_plane_bind_size(image, plane)
                          : image->total_size;
}

static void pvr_image_host_unmap_planes(struct pvr_device *device,
                                        const struct pvr_image *image,
                                        const struct pvr_image_host_map *map,
                                        unsigned count,
                                        bool written)
{
   for (unsigned p = 0; p < count; p++) {
      struct pvr_device_memory *mem = pvr_image_plane_host_mem(image, p);

      if (written && map->hi[p] > map->lo[p]) {
         pvr_device_memory_host_sync(device,
                                     mem,
                                     pvr_image_plane_host_offset(image, p) +
                                        map->lo[p],
                                     map->hi[p] - map->lo[p],
                                     false);
      }

      pvr_device_memory_host_unmap(device, mem);
   }
}

/* Maps the image's bindings and invalidates the lines the regions touch. */
static VkResult pvr_image_host_map(struct pvr_device *device,
                                   const struct pvr_image *image,
                                   const struct pvr_host_region *regions,
                                   uint32_t region_count,
                                   VkHostImageCopyFlags flags,
                                   struct pvr_image_host_map *map)
{
   const unsigned count = pvr_image_host_binding_count(image);

   for (unsigned p = 0; p < PVR_MAX_PLANE_COUNT; p++) {
      map->lo[p] = UINT64_MAX;
      map->hi[p] = 0;
   }

   for (uint32_t i = 0; i < region_count; i++) {
      u_foreach_bit (a, regions[i].subres.aspectMask) {
         const struct pvr_image_plane *plane =
            pvr_plane_from_aspect_const(image, BITFIELD_BIT(a));
         const unsigned b = image->disjoint ? plane - image->planes : 0;
         uint64_t lo, hi;

         pvr_host_region_range(image, &regions[i], BITFIELD_BIT(a), flags,
                               &lo, &hi);
         map->lo[b] = MIN2(map->lo[b], lo);
         map->hi[b] = MAX2(map->hi[b], hi);
      }
   }

   for (unsigned p = 0; p < count; p++) {
      struct pvr_device_memory *mem = pvr_image_plane_host_mem(image, p);
      const VkDeviceSize offset = pvr_image_plane_host_offset(image, p);
      uint8_t *ptr;

      VkResult result = pvr_device_memory_host_map(device, mem, &ptr);
      if (result != VK_SUCCESS) {
         pvr_image_host_unmap_planes(device, image, map, p, false);
         return result;
      }

      /* Partial writes flush whole lines: drop stale ones first. */
      if (map->hi[p] > map->lo[p]) {
         pvr_device_memory_host_sync(device,
                                     mem,
                                     offset + map->lo[p],
                                     map->hi[p] - map->lo[p],
                                     true);
      }

      map->planes[p] = ptr + offset;
   }

   for (unsigned p = count; p < PVR_MAX_PLANE_COUNT; p++)
      map->planes[p] = map->planes[0];

   return VK_SUCCESS;
}

static void pvr_image_host_unmap(struct pvr_device *device,
                                 const struct pvr_image *image,
                                 const struct pvr_image_host_map *map,
                                 bool written)
{
   pvr_image_host_unmap_planes(device,
                               image,
                               map,
                               pvr_image_host_binding_count(image),
                               written);
}

/* Copies between an image region and host memory laid out by layout. */
static void pvr_host_copy_region(const struct pvr_image *image,
                                 const struct pvr_image_host_map *map,
                                 uint8_t *mem,
                                 const struct vk_image_buffer_layout *layout,
                                 const struct pvr_host_region *region,
                                 VkHostImageCopyFlags flags,
                                 bool to_image)
{
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, region->subres.aspectMask);
   uint8_t *img_map = map->planes[plane - image->planes];
   const VkFormat format =
      vk_format_get_aspect_format(image->vk.format, region->subres.aspectMask);
   const uint32_t bw = vk_format_get_blockwidth(format);
   const uint32_t bh = vk_format_get_blockheight(format);
   const uint32_t bs = vk_format_get_blocksize(format);
   const uint32_t layers =
      vk_image_subresource_layer_count(&image->vk, &region->subres);
   const uint32_t level = region->subres.mipLevel;

   /* Packed depth/stencil: an aspect is part of each texel; depth sits in
    * the low bytes, stencil in the byte after it.
    */
   const bool packed_ds = vk_format_has_depth(image->vk.format) &&
                          vk_format_has_stencil(image->vk.format);
   const uint32_t img_bs =
      packed_ds ? vk_format_get_blocksize(image->vk.format) : bs;
   const bool stencil = region->subres.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT;
   const uint32_t sub_off = packed_ds && stencil ? (img_bs == 4 ? 3 : 4) : 0;
   const uint32_t sub_len =
      packed_ds ? (stencil ? 1 : (img_bs == 4 ? 3 : 4)) : bs;

   if (flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) {
      const uint32_t size = plane->mip_levels[level].size;

      for (uint32_t l = 0; l < layers; l++) {
         uint8_t *img = img_map +
                        pvr_host_block_offset(image,
                                              plane,
                                              level,
                                              region->subres.baseArrayLayer + l,
                                              0,
                                              0,
                                              0,
                                              bs);
         if (to_image)
            memcpy(img, mem + (uint64_t)l * size, size);
         else
            memcpy(mem + (uint64_t)l * size, img, size);
      }
      return;
   }

   const uint32_t x0 = region->offset.x / bw;
   const uint32_t y0 = region->offset.y / bh;
   const uint32_t w = DIV_ROUND_UP(region->extent.width, bw);
   const uint32_t h = DIV_ROUND_UP(region->extent.height, bh);

   /* The 2D twiddle is separable: one table per axis replaces a bit
    * interleave per block.
    */
   uint32_t *xt = NULL, *yt = NULL;
   if (image->memlayout == PVR_MEMLAYOUT_TWIDDLED) {
      const uint32_t tw =
         DIV_ROUND_UP(u_minify(image->vk.extent.width, level), bw);
      const uint32_t th =
         DIV_ROUND_UP(u_minify(image->vk.extent.height, level), bh);
      xt = malloc((w + h) * sizeof(*xt));
      if (xt) {
         yt = xt + w;
         for (uint32_t x = 0; x < w; x++)
            xt[x] = pvr_twiddle2d(x0 + x, 0, tw, th);
         for (uint32_t y = 0; y < h; y++)
            yt[y] = pvr_twiddle2d(0, y0 + y, tw, th);
      }
   }

   for (uint32_t l = 0; l < layers; l++) {
      const uint32_t layer = region->subres.baseArrayLayer + l;

      for (uint32_t z = 0; z < region->extent.depth; z++) {
         uint8_t *mem_slice =
            mem + (uint64_t)(l + z) * layout->image_stride_B;

         /* 4-byte blocks into a twiddled level: a 4x4 tile is one 64-byte
          * line, so each tile is written whole before the next.
          */
         if (xt && to_image && sub_len == 4 && !(sub_off & 3)) {
            uint8_t *img_level = img_map + pvr_host_block_offset(image,
                                                                 plane,
                                                                 level,
                                                                 layer,
                                                                 0,
                                                                 0,
                                                                 0,
                                                                 img_bs) +
                                 sub_off;

            for (uint32_t y = 0; y < h; y += 4) {
               const uint32_t rows = MIN2(4, h - y);

               for (uint32_t x = 0; x < w; x += 4) {
                  const uint32_t cols = MIN2(4, w - x);

                  for (uint32_t dy = 0; dy < rows; dy++) {
                     const uint8_t *src =
                        mem_slice + (uint64_t)(y + dy) * layout->row_stride_B +
                        (size_t)x * bs;
                     const uint32_t ty = yt[y + dy];

                     for (uint32_t dx = 0; dx < cols; dx++) {
                        uint32_t v;
                        memcpy(&v, src + (size_t)dx * bs, 4);
                        memcpy(img_level + (size_t)(xt[x + dx] | ty) * img_bs,
                               &v,
                               4);
                     }
                  }
               }
            }
            continue;
         }

         for (uint32_t y = 0; y < h; y++) {
            uint8_t *mem_row = mem_slice + (uint64_t)y * layout->row_stride_B;

            if (image->memlayout == PVR_MEMLAYOUT_LINEAR && !packed_ds) {
               uint8_t *img = img_map + pvr_host_block_offset(image,
                                                              plane,
                                                              level,
                                                              layer,
                                                              x0,
                                                              y0 + y,
                                                              region->offset.z + z,
                                                              bs);
               if (to_image)
                  memcpy(img, mem_row, (size_t)w * bs);
               else
                  memcpy(mem_row, img, (size_t)w * bs);
               continue;
            }

            if (xt) {
               /* 2D twiddle: the block index is xt[x] | yt[y]. */
               uint8_t *img_level = img_map + pvr_host_block_offset(image,
                                                                    plane,
                                                                    level,
                                                                    layer,
                                                                    0,
                                                                    0,
                                                                    0,
                                                                    img_bs) +
                                    sub_off;
               const uint32_t ty = yt[y];

               if (to_image) {
                  for (uint32_t x = 0; x < w; x++)
                     memcpy(img_level + (size_t)(xt[x] | ty) * img_bs,
                            mem_row + (size_t)x * bs,
                            sub_len);
               } else {
                  for (uint32_t x = 0; x < w; x++) {
                     uint8_t *texel = mem_row + (size_t)x * bs;
                     memset(texel, 0, bs);
                     memcpy(texel,
                            img_level + (size_t)(xt[x] | ty) * img_bs,
                            sub_len);
                  }
               }
               continue;
            }

            for (uint32_t x = 0; x < w; x++) {
               uint8_t *img = img_map + pvr_host_block_offset(image,
                                                              plane,
                                                              level,
                                                              layer,
                                                              x0 + x,
                                                              y0 + y,
                                                              region->offset.z + z,
                                                              img_bs) +
                              sub_off;
               uint8_t *texel = mem_row + (size_t)x * bs;
               if (to_image) {
                  memcpy(img, texel, sub_len);
               } else {
                  memset(texel, 0, bs);
                  memcpy(texel, img, sub_len);
               }
            }
         }
      }
   }

   free(xt);
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_CopyMemoryToImage(VkDevice _device, const VkCopyMemoryToImageInfo *info)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, info->dstImage);
   struct pvr_image_host_map map;

   struct pvr_host_region *regions =
      malloc(info->regionCount * sizeof(*regions));
   if (!regions)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      regions[i] = (struct pvr_host_region){
         .subres = info->pRegions[i].imageSubresource,
         .offset = info->pRegions[i].imageOffset,
         .extent = info->pRegions[i].imageExtent,
      };
   }

   VkResult result = pvr_image_host_map(device,
                                        image,
                                        regions,
                                        info->regionCount,
                                        info->flags,
                                        &map);
   if (result != VK_SUCCESS) {
      free(regions);
      return result;
   }

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkMemoryToImageCopy *r = &info->pRegions[i];
      const struct vk_image_buffer_layout layout =
         vk_memory_to_image_copy_layout(&image->vk, r);

      pvr_host_copy_region(image,
                           &map,
                           (uint8_t *)r->pHostPointer,
                           &layout,
                           &regions[i],
                           info->flags,
                           true);
   }

   pvr_image_host_unmap(device, image, &map, true);
   free(regions);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_CopyImageToMemory(VkDevice _device, const VkCopyImageToMemoryInfo *info)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, info->srcImage);
   struct pvr_image_host_map map;

   struct pvr_host_region *regions =
      malloc(info->regionCount * sizeof(*regions));
   if (!regions)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      regions[i] = (struct pvr_host_region){
         .subres = info->pRegions[i].imageSubresource,
         .offset = info->pRegions[i].imageOffset,
         .extent = info->pRegions[i].imageExtent,
      };
   }

   VkResult result = pvr_image_host_map(device,
                                        image,
                                        regions,
                                        info->regionCount,
                                        info->flags,
                                        &map);
   if (result != VK_SUCCESS) {
      free(regions);
      return result;
   }

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageToMemoryCopy *r = &info->pRegions[i];
      const struct vk_image_buffer_layout layout =
         vk_image_to_memory_copy_layout(&image->vk, r);

      pvr_host_copy_region(image,
                           &map,
                           r->pHostPointer,
                           &layout,
                           &regions[i],
                           info->flags,
                           false);
   }

   pvr_image_host_unmap(device, image, &map, false);
   free(regions);
   return VK_SUCCESS;
}

/* Image to image goes through a linear staging copy of each region. */
VKAPI_ATTR VkResult VKAPI_CALL
pvr_CopyImageToImage(VkDevice _device, const VkCopyImageToImageInfo *info)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, src, info->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, info->dstImage);
   struct pvr_image_host_map src_map, dst_map;
   VkResult result;

   struct pvr_host_region *regions =
      malloc(2 * info->regionCount * sizeof(*regions));
   if (!regions)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct pvr_host_region *const src_regions = regions;
   struct pvr_host_region *const dst_regions = regions + info->regionCount;
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];

      src_regions[i] = (struct pvr_host_region){
         .subres = r->srcSubresource,
         .offset = r->srcOffset,
         .extent = r->extent,
      };
      dst_regions[i] = (struct pvr_host_region){
         .subres = r->dstSubresource,
         .offset = r->dstOffset,
         .extent = r->extent,
      };
   }

   result = pvr_image_host_map(device,
                               src,
                               src_regions,
                               info->regionCount,
                               info->flags,
                               &src_map);
   if (result != VK_SUCCESS) {
      free(regions);
      return result;
   }

   result = pvr_image_host_map(device,
                               dst,
                               dst_regions,
                               info->regionCount,
                               info->flags,
                               &dst_map);
   if (result != VK_SUCCESS) {
      pvr_image_host_unmap(device, src, &src_map, false);
      free(regions);
      return result;
   }

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];

      u_foreach_bit (a, r->srcSubresource.aspectMask) {
         VkImageSubresourceLayers src_subres = r->srcSubresource;
         VkImageSubresourceLayers dst_subres = r->dstSubresource;
         src_subres.aspectMask = BITFIELD_BIT(a);
         if (util_bitcount(dst_subres.aspectMask) > 1)
            dst_subres.aspectMask = BITFIELD_BIT(a);

         const struct pvr_image_plane *plane =
            pvr_plane_from_aspect_const(src, src_subres.aspectMask);
         const VkFormat format =
            vk_format_get_aspect_format(src->vk.format, src_subres.aspectMask);
         const uint32_t bw = vk_format_get_blockwidth(format);
         const uint32_t bh = vk_format_get_blockheight(format);
         const uint32_t bs = vk_format_get_blocksize(format);
         const uint32_t layers =
            vk_image_subresource_layer_count(&src->vk, &src_subres);
         const bool memcpy_copy = info->flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT;

         struct vk_image_buffer_layout layout = {
            .element_size_B = bs,
            .row_stride_B = DIV_ROUND_UP(r->extent.width, bw) * bs,
         };
         layout.image_stride_B =
            layout.row_stride_B * DIV_ROUND_UP(r->extent.height, bh);

         const uint64_t slices = (uint64_t)layers * r->extent.depth;
         const uint64_t size =
            memcpy_copy
               ? (uint64_t)layers * plane->mip_levels[src_subres.mipLevel].size
               : slices * layout.image_stride_B;
         uint8_t *staging = malloc(size);
         if (!staging) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto out_unmap;
         }

         const struct pvr_host_region src_region = {
            .subres = src_subres,
            .offset = r->srcOffset,
            .extent = r->extent,
         };
         const struct pvr_host_region dst_region = {
            .subres = dst_subres,
            .offset = r->dstOffset,
            .extent = r->extent,
         };

         pvr_host_copy_region(src,
                              &src_map,
                              staging,
                              &layout,
                              &src_region,
                              info->flags,
                              false);
         pvr_host_copy_region(dst,
                              &dst_map,
                              staging,
                              &layout,
                              &dst_region,
                              info->flags,
                              true);
         free(staging);
      }
   }

out_unmap:
   pvr_image_host_unmap(device, dst, &dst_map, true);
   pvr_image_host_unmap(device, src, &src_map, false);
   free(regions);
   return result;
}

/* Layouts change nothing in memory. */
VKAPI_ATTR VkResult VKAPI_CALL
pvr_TransitionImageLayout(VkDevice device,
                          uint32_t transitionCount,
                          const VkHostImageLayoutTransitionInfo *pTransitions)
{
   return VK_SUCCESS;
}
