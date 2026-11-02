/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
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

#include "pvr_device.h"

#include <assert.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"
#include "pvr_bo.h"
#include "vk_debug_utils.h"
#include "pvr_buffer.h"
#include "pvr_debug.h"
#include "pvr_entrypoints.h"
#include "pvr_framebuffer.h"
#include "pvr_free_list.h"
#include "pvr_hw_pass.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_rt_dataset.h"
#include "pvr_sparse.h"
#include "pvr_types.h"
#include "pvr_usc.h"
#include "pvr_util.h"
#include "pvr_winsys.h"
#include "pvr_wsi.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/os_file.h"
#include "util/os_misc.h"
#include "util/u_math.h"
#include "vk_android.h"
#include "vk_device_memory.h"
#include "vk_extensions.h"
#include "vk_log.h"
#include "vk_memory.h"
#include "vk_object.h"
#include "vk_physical_device_features.h"
#include "vk_physical_device_properties.h"
#include "vk_sampler.h"
#include "vk_util.h"

/** Gets the amount of memory to allocate per-core for a tile buffer. */
static uint32_t
pvr_get_tile_buffer_size_per_core(const struct pvr_device *device)
{
   uint32_t clusters =
      PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info, num_clusters, 1U);

   /* Round the number of clusters up to the next power of two. */
   if (!PVR_HAS_FEATURE(&device->pdevice->dev_info, tile_per_usc))
      clusters = util_next_power_of_two(clusters);

   /* Tile buffer is (total number of partitions across all clusters) * 16 * 16
    * (quadrant size in pixels).
    */
   return device->pdevice->dev_runtime_info.total_reserved_partition_size *
          clusters * sizeof(uint32_t);
}

/**
 * Gets the amount of memory to allocate for a tile buffer on the current BVNC.
 */
static uint32_t pvr_get_tile_buffer_size(const struct pvr_device *device)
{
   /* On a multicore system duplicate the buffer for each core. */
   /* TODO: Optimise tile buffer size to use core_count, not max_num_cores. */
   return pvr_get_tile_buffer_size_per_core(device) *
          rogue_get_max_num_cores(&device->pdevice->dev_info);
}

/**
 * \brief Ensures that a certain amount of tile buffers are allocated.
 *
 * Make sure that \p capacity amount of tile buffers are allocated. If less were
 * present, append new tile buffers of \p size_in_bytes each to reach the quota.
 */
VkResult pvr_device_tile_buffer_ensure_cap(struct pvr_device *device,
                                           uint32_t capacity)
{
   uint32_t size_in_bytes = pvr_get_tile_buffer_size(device);
   struct pvr_device_tile_buffer_state *tile_buffer_state =
      &device->tile_buffer_state;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   simple_mtx_lock(&tile_buffer_state->mtx);

   /* Clamping in release and asserting in debug. */
   assert(capacity <= ARRAY_SIZE(tile_buffer_state->buffers));
   capacity = CLAMP(capacity,
                    tile_buffer_state->buffer_count,
                    ARRAY_SIZE(tile_buffer_state->buffers));

   /* TODO: Implement bo multialloc? To reduce the amount of syscalls and
    * allocations.
    */
   for (uint32_t i = tile_buffer_state->buffer_count; i < capacity; i++) {
      result = pvr_bo_alloc(device,
                            device->heaps.general_heap,
                            size_in_bytes,
                            cache_line_size,
                            0,
                            &tile_buffer_state->buffers[i]);
      if (result != VK_SUCCESS) {
         for (uint32_t j = tile_buffer_state->buffer_count; j < i; j++)
            pvr_bo_free(device, tile_buffer_state->buffers[j]);

         goto err_release_lock;
      }
   }

   tile_buffer_state->buffer_count = capacity;

   simple_mtx_unlock(&tile_buffer_state->mtx);

   return VK_SUCCESS;

err_release_lock:
   simple_mtx_unlock(&tile_buffer_state->mtx);

   return result;
}

void pvr_rstate_entry_add(struct pvr_device *device,
                          struct pvr_render_state *rstate)
{
   simple_mtx_lock(&device->rs_mtx);
   list_addtail(&rstate->link, &device->render_states);
   simple_mtx_unlock(&device->rs_mtx);
}

void pvr_rstate_entry_remove(struct pvr_device *device,
                             const struct pvr_render_state *rstate)
{
   simple_mtx_lock(&device->rs_mtx);
   assert(rstate);

   list_for_each_entry_safe (struct pvr_render_state,
                             entry,
                             &device->render_states,
                             link) {
      if (entry != rstate)
         continue;

      pvr_render_state_cleanup(device, &device->vk.alloc, rstate);
      list_del(&entry->link);

      vk_free(&device->vk.alloc, entry);
   }

   simple_mtx_unlock(&device->rs_mtx);
}

#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
#   include <vndk/hardware_buffer.h>

static bool pvr_is_ahb_memory(const VkMemoryAllocateInfo *pAllocateInfo)
{
   const VkExportMemoryAllocateInfo *export_info =
      vk_find_struct_const(pAllocateInfo->pNext, EXPORT_MEMORY_ALLOCATE_INFO);

   if (vk_find_struct_const(pAllocateInfo->pNext,
                            IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID)) {
      return true;
   }

   return export_info &&
          export_info->handleTypes ==
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
}

/* Imports the dma-buf behind an AHB, allocating the AHB first for an export. */
static VkResult pvr_allocate_ahb_memory(struct pvr_device *device,
                                        const VkMemoryAllocateInfo *pAllocateInfo,
                                        const VkAllocationCallbacks *pAllocator,
                                        VkDeviceMemory *pMem)
{
   const VkImportAndroidHardwareBufferInfoANDROID *ahb_info =
      vk_find_struct_const(pAllocateInfo->pNext,
                           IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID);
   const VkMemoryDedicatedAllocateInfo *dedicated_info =
      vk_find_struct_const(pAllocateInfo->pNext,
                           MEMORY_DEDICATED_ALLOCATE_INFO);
   VkDeviceSize size = pAllocateInfo->allocationSize;
   const native_handle_t *handle;
   struct AHardwareBuffer *ahb;
   VkResult result;
   int fd;

   if (ahb_info) {
      ahb = ahb_info->buffer;
      AHardwareBuffer_acquire(ahb);
   } else {
      ahb = vk_alloc_ahardware_buffer(pAllocateInfo);
      if (!ahb)
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   handle = AHardwareBuffer_getNativeHandle(ahb);
   if (!handle || handle->numFds < 1) {
      result = vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      goto err_release_ahb;
   }

   if (dedicated_info && dedicated_info->image != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(pvr_image, image, dedicated_info->image);

      result = pvr_image_init_ahb(device, image, ahb);
      if (result != VK_SUCCESS) {
         result = vk_error(device, result);
         goto err_release_ahb;
      }

      /* An export has no size of its own; an import must cover the image. */
      size = image->import_offset + image->total_size;
   }

   if (!size) {
      result = vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      goto err_release_ahb;
   }

   fd = os_dupfd_cloexec(handle->data[0]);
   if (fd < 0) {
      result = vk_error(device,
                        errno == EMFILE ? VK_ERROR_TOO_MANY_OBJECTS
                                        : VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_release_ahb;
   }

   const VkImportMemoryFdInfoKHR fd_info = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      .fd = fd,
   };
   const VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &fd_info,
      .allocationSize = size,
      .memoryTypeIndex = pAllocateInfo->memoryTypeIndex,
   };

   result = pvr_AllocateMemory(pvr_device_to_handle(device),
                               &alloc_info,
                               pAllocator,
                               pMem);
   if (result != VK_SUCCESS) {
      close(fd);
      goto err_release_ahb;
   }

   /* The reference is dropped by vk_device_memory_destroy(). */
   VK_FROM_HANDLE(pvr_device_memory, mem, *pMem);
   mem->vk.ahardware_buffer = ahb;
   if (!ahb_info) {
      mem->vk.export_handle_types =
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
   }

   return VK_SUCCESS;

err_release_ahb:
   AHardwareBuffer_release(ahb);

   return result;
}
#endif

static VkResult pvr_bind_memory_at(struct pvr_device *device,
                                   struct pvr_device_memory *mem,
                                   VkDeviceSize offset,
                                   VkDeviceSize size,
                                   VkDeviceSize alignment,
                                   uint64_t addr,
                                   struct pvr_winsys_vma **const vma_out,
                                   pvr_dev_addr_t *const dev_addr_out);

VkResult pvr_AllocateMemory(VkDevice _device,
                            const VkMemoryAllocateInfo *pAllocateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkDeviceMemory *pMem)
{
   const VkImportMemoryFdInfoKHR *fd_info = NULL;
   VK_FROM_HANDLE(pvr_device, device, _device);
   enum pvr_winsys_bo_type type = PVR_WINSYS_BO_TYPE_GPU;
   struct pvr_device_memory *mem;
   VkResult result;

   assert(pAllocateInfo->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);

#if defined(VK_USE_PLATFORM_ANDROID_KHR) && ANDROID_API_LEVEL >= 26
   if (pvr_is_ahb_memory(pAllocateInfo)) {
      return pvr_allocate_ahb_memory(device, pAllocateInfo, pAllocator, pMem);
   }
#endif

   assert(pAllocateInfo->allocationSize > 0);

   const VkMemoryType *mem_type =
      &device->pdevice->memory.memoryTypes[pAllocateInfo->memoryTypeIndex];
   const VkMemoryHeap *mem_heap =
      &device->pdevice->memory.memoryHeaps[mem_type->heapIndex];

   VkDeviceSize aligned_alloc_size =
      ALIGN_POT(pAllocateInfo->allocationSize, device->ws->page_size);

   if (aligned_alloc_size > mem_heap->size)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   mem = vk_device_memory_create(&device->vk,
                                 pAllocateInfo,
                                 pAllocator,
                                 sizeof(*mem));
   if (!mem)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   simple_mtx_init(&mem->vma_mtx, mtx_plain);
   mem->vma = NULL;

   vk_foreach_struct_const (sType, ext, pAllocateInfo->pNext) {
      switch ((unsigned)sType) {
      case VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA:
         if (device->ws->display_fd >= 0)
            type = PVR_WINSYS_BO_TYPE_DISPLAY;
         break;
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR:
         fd_info = ext;
         break;
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
         break;
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO:
         /* We don't have particular optimizations associated with memory
          * allocations that won't be suballocated to multiple resources.
          */
         break;
      case VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO:
         /* We're not yet using any of the flags provided. */
         break;
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }

   if (fd_info && fd_info->handleType) {
      assert(
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

      result = device->ws->ops->buffer_create_from_fd(device->ws,
                                                      fd_info->fd,
                                                      &mem->bo);
      if (result != VK_SUCCESS)
         goto err_vk_device_memory_destroy;

      /* For security purposes, we reject importing the bo if it's smaller
       * than the requested allocation size. This prevents a malicious client
       * from passing a buffer to a trusted client, lying about the size, and
       * telling the trusted client to try and texture from an image that goes
       * out-of-bounds. This sort of thing could lead to GPU hangs or worse
       * in the trusted client. The trusted client can protect itself against
       * this sort of attack but only if it can trust the buffer size.
       */
      if (aligned_alloc_size > mem->bo->size) {
         result = vk_errorf(device,
                            VK_ERROR_INVALID_EXTERNAL_HANDLE,
                            "Aligned requested size too large for the given fd "
                            "%" PRIu64 "B > %" PRIu64 "B",
                            pAllocateInfo->allocationSize,
                            mem->bo->size);
         goto err_winsys_buffer_destroy;
      }

      /* From the Vulkan spec:
       *
       *    "Importing memory from a file descriptor transfers ownership of
       *    the file descriptor from the application to the Vulkan
       *    implementation. The application must not perform any operations on
       *    the file descriptor after a successful import."
       *
       * If the import fails, we leave the file descriptor open.
       */
      close(fd_info->fd);
   } else {
      /* Align physical allocations to the page size of the heap that will be
       * used when binding device memory (see pvr_bind_memory()) to ensure the
       * entire allocation can be mapped.
       */
      const uint64_t alignment = device->heaps.general_heap->page_size;

      /* FIXME: Need to determine the flags based on
       * device->pdevice->memory.memoryTypes[pAllocateInfo->memoryTypeIndex].propertyFlags.
       *
       * The alternative would be to store the flags alongside the memory
       * types as an array that's indexed by pAllocateInfo->memoryTypeIndex so
       * that they can be looked up.
       */
      uint32_t ws_flags = PVR_WINSYS_BO_FLAG_CPU_ACCESS;

      /* With more than one cluster, MCU write-backs through the SLC can drop
       * atomic and write-back store results; keep the SLC out of the path.
       */
      if (PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info, num_clusters, 1U) > 1 &&
          !PVR_IS_DEBUG_SET(SLC_MEM))
         ws_flags |= PVR_WINSYS_BO_FLAG_GPU_UNCACHED;

      if (mem_type->propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
         ws_flags |= PVR_WINSYS_BO_FLAG_CPU_CACHED;

      /* Keep reads just past a buffer at the end of the allocation mapped. */
      VkDeviceSize bo_size = pAllocateInfo->allocationSize;
      if (bo_size % device->ws->page_size == 0 ||
          bo_size % device->ws->page_size >
             device->ws->page_size - PVR_BUFFER_MEMORY_PADDING_SIZE) {
         bo_size += PVR_BUFFER_MEMORY_PADDING_SIZE;
      }

      result = device->ws->ops->buffer_create(device->ws,
                                              bo_size,
                                              alignment,
                                              type,
                                              ws_flags,
                                              &mem->bo);
      if (result != VK_SUCCESS)
         goto err_vk_device_memory_destroy;
   }

   if (!vk_memory_budget_try_add(device->pdevice->heaps_budget,
                                 mem_type->heapIndex,
                                 mem->bo->size, mem_heap->size)) {
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto err_winsys_buffer_destroy;
   }

   /* A capture-replay allocation gets its whole mapping now, at the replayed
    * address or apart from ordinary ones; buffers and images bind inside it.
    */
   if (mem->vk.alloc_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) {
      const VkMemoryOpaqueCaptureAddressAllocateInfo *capture =
         vk_find_struct_const(pAllocateInfo->pNext,
                              MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO);
      const uint64_t addr = capture && capture->opaqueCaptureAddress
                               ? capture->opaqueCaptureAddress
                               : PVR_WINSYS_HEAP_ALLOC_CAPTURE;

      result = pvr_bind_memory_at(device,
                                  mem,
                                  0,
                                  mem->bo->size,
                                  device->heaps.general_heap->page_size,
                                  addr,
                                  &mem->vma,
                                  &mem->dev_addr);
      if (result != VK_SUCCESS) {
         vk_memory_budget_sub(device->pdevice->heaps_budget,
                              mem_type->heapIndex,
                              mem->bo->size);
         goto err_winsys_buffer_destroy;
      }
   }

   *pMem = pvr_device_memory_to_handle(mem);

   vk_device_memory_report_emit(&device->vk, VK_SUCCESS, /* is_alloc */ true,
                                mem->vk.import_handle_type != 0,
                                mem->bo ? (uintptr_t)mem->bo : 0,
                                mem->vk.size ? mem->vk.size : 0,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uintptr_t)mem, mem_type->heapIndex);

   return VK_SUCCESS;

err_winsys_buffer_destroy:
   device->ws->ops->buffer_destroy(mem->bo);

err_vk_device_memory_destroy:
   vk_device_memory_report_emit(&device->vk, result, /* is_alloc */ true,
                                mem->vk.import_handle_type != 0,
                                mem->bo ? (uintptr_t)mem->bo : 0,
                                mem->vk.size ? mem->vk.size : 0,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uintptr_t)mem, mem_type->heapIndex);

   vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);

   return result;
}

VkResult pvr_GetMemoryFdKHR(VkDevice _device,
                            const VkMemoryGetFdInfoKHR *pGetFdInfo,
                            int *pFd)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pGetFdInfo->memory);

   assert(pGetFdInfo->sType == VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR);

   assert(
      pGetFdInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
      pGetFdInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

   return device->ws->ops->buffer_get_fd(mem->bo, pFd);
}

VkResult
pvr_GetMemoryFdPropertiesKHR(VkDevice _device,
                             VkExternalMemoryHandleTypeFlagBits handleType,
                             int fd,
                             VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   switch (handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
      /* FIXME: This should only allow memory types having
       * VK_MEMORY_PROPERTY_HOST_CACHED_BIT flag set, as
       * dma-buf should be imported using cacheable memory types,
       * given exporter's mmap will always map it as cacheable.
       * Ref:
       * https://www.kernel.org/doc/html/latest/driver-api/dma-buf.html#c.dma_buf_ops
       */
      pMemoryFdProperties->memoryTypeBits =
         pvr_memory_type_bits(device->pdevice, false);
      return VK_SUCCESS;
   default:
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }
}

/* Imports of one dma-buf share a bo, so its map count spans memory objects. */
static simple_mtx_t pvr_host_map_mtx = SIMPLE_MTX_INITIALIZER;

void pvr_FreeMemory(VkDevice _device,
                    VkDeviceMemory _mem,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, _mem);

   if (!mem)
      return;

   const VkMemoryType *mem_type =
      &device->pdevice->memory.memoryTypes[mem->vk.memory_type_index];

   vk_device_memory_report_emit(&device->vk, VK_SUCCESS, /* is_alloc */ false,
                                mem->vk.import_handle_type != 0,
                                (uintptr_t)mem->bo, mem->bo->size,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uintptr_t)mem, mem_type->heapIndex);

   /* From the Vulkan spec (§11.2.13. Freeing Device Memory):
    *   If a memory object is mapped at the time it is freed, it is implicitly
    *   unmapped.
    */
   if (mem->map) {
      simple_mtx_lock(&pvr_host_map_mtx);
      device->ws->ops->buffer_unmap(mem->bo, false);
      simple_mtx_unlock(&pvr_host_map_mtx);
   }

   vk_memory_budget_sub(device->pdevice->heaps_budget,
                        mem_type->heapIndex,
                        mem->bo->size);

   if (mem->vma)
      pvr_unbind_memory(device, mem->vma);

   simple_mtx_destroy(&mem->vma_mtx);

   device->ws->ops->buffer_destroy(mem->bo);

   vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);
}

VkResult pvr_MapMemory2(VkDevice _device,
                        const VkMemoryMapInfo *pMemoryMapInfo,
                        void **ppData)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pMemoryMapInfo->memory);
   VkDeviceSize offset;
   VkDeviceSize size;
   VkResult result;

   if (!mem) {
      *ppData = NULL;
      return VK_SUCCESS;
   }

   offset = pMemoryMapInfo->offset;
   size = vk_device_memory_range(&mem->vk, offset, pMemoryMapInfo->size);

   void *addr = NULL;
   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *placed_info =
         vk_find_struct_const(pMemoryMapInfo->pNext,
                              MEMORY_MAP_PLACED_INFO_EXT);
      addr = placed_info->pPlacedAddress;
   }

   /* From the Vulkan spec version 1.0.32 docs for MapMemory:
    *
    *  * If size is not equal to VK_WHOLE_SIZE, size must be greater than 0
    *    assert(size != 0);
    *  * If size is not equal to VK_WHOLE_SIZE, size must be less than or
    *    equal to the size of the memory minus offset
    */

   assert(size > 0);
   assert(offset + size <= mem->bo->size);

   /* From the Vulkan 1.2.194 spec:
    *
    *    "memory must not be currently host mapped"
    */
   if (mem->map != NULL) {
      return vk_errorf(device,
                       VK_ERROR_MEMORY_MAP_FAILED,
                       "Memory object already mapped.");
   }

   vk_foreach_struct_const (sType, ext, pMemoryMapInfo->pNext) {
      vk_debug_ignored_stype(sType);
   }

   /* A placed map covers only the allocation: the bo may be larger, and the
    * pages after the allocation belong to the application.
    */
   simple_mtx_lock(&pvr_host_map_mtx);
   if (addr && !mem->bo->map)
      mem->bo->map_len = ALIGN_POT(mem->vk.size, device->ws->page_size);
   result = device->ws->ops->buffer_map(mem->bo, addr);
   if (result == VK_SUCCESS)
      mem->map = mem->bo->map;
   else if (!mem->bo->map)
      mem->bo->map_len = 0;
   simple_mtx_unlock(&pvr_host_map_mtx);
   if (result != VK_SUCCESS)
      return result;

   *ppData = (uint8_t *)mem->map + offset;

   return VK_SUCCESS;
}

VkResult pvr_device_memory_host_map(struct pvr_device *device,
                                    struct pvr_device_memory *mem,
                                    uint8_t **map)
{
   simple_mtx_lock(&pvr_host_map_mtx);
   VkResult result = device->ws->ops->buffer_map(mem->bo, NULL);
   *map = mem->bo->map;
   simple_mtx_unlock(&pvr_host_map_mtx);

   return result;
}

void pvr_device_memory_host_unmap(struct pvr_device *device,
                                  struct pvr_device_memory *mem)
{
   simple_mtx_lock(&pvr_host_map_mtx);
   device->ws->ops->buffer_unmap(mem->bo, false);
   simple_mtx_unlock(&pvr_host_map_mtx);
}

/* Only the HOST_CACHED type needs cleaning or invalidating. */
void pvr_device_memory_host_sync(struct pvr_device *device,
                                 struct pvr_device_memory *mem,
                                 VkDeviceSize offset,
                                 VkDeviceSize size,
                                 bool to_cpu)
{
   const VkMemoryType *type =
      &device->pdevice->memory.memoryTypes[mem->vk.memory_type_index];

   if (device->ws->ops->buffer_sync &&
       (type->propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
      device->ws->ops->buffer_sync(mem->bo, offset, size, to_cpu, true);
}

VkResult pvr_UnmapMemory2(VkDevice _device,
                          const VkMemoryUnmapInfo *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_device_memory, mem, pMemoryUnmapInfo->memory);

   if (mem && mem->map) {
      bool reserve =
         !!(pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT);
      VkResult result;

      mem->map = NULL;
      simple_mtx_lock(&pvr_host_map_mtx);
      result = device->ws->ops->buffer_unmap(mem->bo, reserve);
      simple_mtx_unlock(&pvr_host_map_mtx);
      return result;
   }

   return VK_SUCCESS;
}

/* Only the HOST_CACHED type is non-coherent. */
static void pvr_sync_mapped_ranges(struct pvr_device *device,
                                   uint32_t count,
                                   const VkMappedMemoryRange *ranges,
                                   bool to_cpu)
{
   if (!device->ws->ops->buffer_sync)
      return;

   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, ranges[i].memory);
      const VkMemoryType *type =
         &device->pdevice->memory.memoryTypes[mem->vk.memory_type_index];
      const uint64_t size =
         ranges[i].size == VK_WHOLE_SIZE ? 0 : ranges[i].size;

      /* Clean before invalidating, so an unflushed write inside the range is
       * not lost; other ranges of the buffer are left alone. */
      if (type->propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
         device->ws->ops->buffer_sync(mem->bo, ranges[i].offset, size,
                                      to_cpu, true);
   }
}

VkResult pvr_FlushMappedMemoryRanges(VkDevice _device,
                                     uint32_t memoryRangeCount,
                                     const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   pvr_sync_mapped_ranges(device, memoryRangeCount, pMemoryRanges, false);
   return VK_SUCCESS;
}

VkResult
pvr_InvalidateMappedMemoryRanges(VkDevice _device,
                                 uint32_t memoryRangeCount,
                                 const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   pvr_sync_mapped_ranges(device, memoryRangeCount, pMemoryRanges, true);
   return VK_SUCCESS;
}

void pvr_GetImageSparseMemoryRequirements2(
   VkDevice device,
   const VkImageSparseMemoryRequirementsInfo2 *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}

void pvr_GetDeviceMemoryCommitment(VkDevice device,
                                   VkDeviceMemory memory,
                                   VkDeviceSize *pCommittedMemoryInBytes)
{
   VK_FROM_HANDLE(pvr_device_memory, mem, memory);

   /* Lazily allocated memory is committed in full when allocated. */
   *pCommittedMemoryInBytes = mem->vk.size;
}

static VkResult pvr_bind_memory_at(struct pvr_device *device,
                                   struct pvr_device_memory *mem,
                                   VkDeviceSize offset,
                                   VkDeviceSize size,
                                   VkDeviceSize alignment,
                                   uint64_t addr,
                                   struct pvr_winsys_vma **const vma_out,
                                   pvr_dev_addr_t *const dev_addr_out)
{
   VkDeviceSize virt_size =
      size + (offset & (device->heaps.general_heap->page_size - 1));
   struct pvr_winsys_vma *vma;
   pvr_dev_addr_t dev_addr;
   VkResult result;

   /* Valid usage:
    *
    *   "memoryOffset must be an integer multiple of the alignment member of
    *    the VkMemoryRequirements structure returned from a call to
    *    vkGetBufferMemoryRequirements with buffer"
    *
    *   "memoryOffset must be an integer multiple of the alignment member of
    *    the VkMemoryRequirements structure returned from a call to
    *    vkGetImageMemoryRequirements with image"
    */
   assert(offset % alignment == 0);
   assert(offset < mem->bo->size);

   result = device->ws->ops->heap_alloc_at(device->heaps.general_heap,
                                           addr,
                                           virt_size,
                                           alignment,
                                           &vma);
   if (result != VK_SUCCESS)
      goto err_out;

   result = device->ws->ops->vma_map(vma, mem->bo, offset, size, &dev_addr);
   if (result != VK_SUCCESS)
      goto err_free_vma;

   *dev_addr_out = dev_addr;
   *vma_out = vma;

   return VK_SUCCESS;

err_free_vma:
   device->ws->ops->heap_free(vma);

err_out:
   return result;
}

VkResult pvr_bind_memory(struct pvr_device *device,
                         struct pvr_device_memory *mem,
                         VkDeviceSize offset,
                         VkDeviceSize size,
                         VkDeviceSize alignment,
                         struct pvr_winsys_vma **const vma_out,
                         pvr_dev_addr_t *const dev_addr_out)
{
   return pvr_bind_memory_at(device,
                             mem,
                             offset,
                             size,
                             alignment,
                             PVR_WINSYS_HEAP_ALLOC_ANY,
                             vma_out,
                             dev_addr_out);
}

void pvr_unbind_memory(struct pvr_device *device, struct pvr_winsys_vma *vma)
{
   device->ws->ops->vma_unmap(vma);
   device->ws->ops->heap_free(vma);
}

/* Maps the whole allocation once so that buffer binds need no GPU VM map of
 * their own; a suballocator creates and binds buffers constantly.
 */
static VkResult pvr_memory_get_dev_addr(struct pvr_device *device,
                                        struct pvr_device_memory *mem,
                                        pvr_dev_addr_t *const dev_addr_out)
{
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&mem->vma_mtx);
   if (!mem->vma) {
      result = pvr_bind_memory(device,
                               mem,
                               0,
                               mem->bo->size,
                               device->heaps.general_heap->page_size,
                               &mem->vma,
                               &mem->dev_addr);
   }
   *dev_addr_out = mem->dev_addr;
   simple_mtx_unlock(&mem->vma_mtx);

   return result;
}

/* A buffer in its memory's shared mapping has no vma of its own. */
static void pvr_buffer_binding_report(struct pvr_device *device,
                                      struct pvr_buffer *buffer,
                                      VkDeviceAddressBindingTypeEXT type)
{
   if (buffer->vma) {
      pvr_address_binding_report(device,
                                 &buffer->vk.base,
                                 buffer->vma->dev_addr.addr,
                                 buffer->vma->size,
                                 type);
   } else {
      pvr_address_binding_report(device,
                                 &buffer->vk.base,
                                 buffer->dev_addr.addr,
                                 buffer->vk.size,
                                 type);
   }
}

VkResult pvr_BindBufferMemory2(VkDevice _device,
                               uint32_t bindInfoCount,
                               const VkBindBufferMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint32_t i;

   for (i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_buffer, buffer, pBindInfos[i].buffer);
      VkResult result;

      /* Capture-replay memory is always mapped whole: its buffers sit in it. */
      const bool replay = mem->vk.alloc_flags &
                          VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
      if ((replay || !(device->cache_disable & 32)) &&
          !(pBindInfos[i].memoryOffset % buffer->alignment)) {
         pvr_dev_addr_t mem_addr;

         result = pvr_memory_get_dev_addr(device, mem, &mem_addr);
         if (result == VK_SUCCESS) {
            buffer->vma = NULL;
            buffer->dev_addr =
               PVR_DEV_ADDR_OFFSET(mem_addr, pBindInfos[i].memoryOffset);
            pvr_buffer_binding_report(device,
                                      buffer,
                                      VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
            pvr_set_bind_status(pBindInfos[i].pNext, VK_SUCCESS);
            continue;
         }
      }

      result = pvr_bind_memory(device,
                               mem,
                               pBindInfos[i].memoryOffset,
                               buffer->vk.size,
                               buffer->alignment,
                               &buffer->vma,
                               &buffer->dev_addr);
      pvr_set_bind_status(pBindInfos[i].pNext, result);
      if (result != VK_SUCCESS) {
         while (i--) {
            VK_FROM_HANDLE(pvr_buffer, buffer, pBindInfos[i].buffer);
            pvr_buffer_binding_report(device,
                                      buffer,
                                      VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
            if (buffer->vma)
               pvr_unbind_memory(device, buffer->vma);
         }

         return result;
      }

      pvr_buffer_binding_report(device,
                                buffer,
                                VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
   }

   return VK_SUCCESS;
}

/* Event functions. */

VkResult pvr_CreateEvent(VkDevice _device,
                         const VkEventCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkEvent *pEvent)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   struct pvr_event *event = vk_object_alloc(&device->vk,
                                             pAllocator,
                                             sizeof(*event),
                                             VK_OBJECT_TYPE_EVENT);
   if (!event)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   event->sync = NULL;
   event->state = PVR_EVENT_STATE_RESET_BY_HOST;

   *pEvent = pvr_event_to_handle(event);

   return VK_SUCCESS;
}

void pvr_DestroyEvent(VkDevice _device,
                      VkEvent _event,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_event, event, _event);

   if (!event)
      return;

   if (event->sync)
      vk_sync_destroy(&device->vk, event->sync);

   vk_object_free(&device->vk, pAllocator, event);
}

VkResult pvr_GetEventStatus(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_event, event, _event);
   VkResult result;

   switch (event->state) {
   case PVR_EVENT_STATE_SET_BY_DEVICE:
      if (!event->sync)
         return VK_EVENT_RESET;

      result =
         vk_sync_wait(&device->vk, event->sync, 0U, VK_SYNC_WAIT_COMPLETE, 0);
      result = (result == VK_SUCCESS) ? VK_EVENT_SET : VK_EVENT_RESET;
      break;

   case PVR_EVENT_STATE_RESET_BY_DEVICE:
      if (!event->sync)
         return VK_EVENT_RESET;

      result =
         vk_sync_wait(&device->vk, event->sync, 0U, VK_SYNC_WAIT_COMPLETE, 0);
      result = (result == VK_SUCCESS) ? VK_EVENT_RESET : VK_EVENT_SET;
      break;

   case PVR_EVENT_STATE_SET_BY_HOST:
      result = VK_EVENT_SET;
      break;

   case PVR_EVENT_STATE_RESET_BY_HOST:
      result = VK_EVENT_RESET;
      break;

   default:
      UNREACHABLE("Event object in unknown state");
   }

   return result;
}

VkResult pvr_SetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(pvr_event, event, _event);

   if (event->sync) {
      VK_FROM_HANDLE(pvr_device, device, _device);

      const VkResult result = vk_sync_signal(&device->vk, event->sync, 0);
      if (result != VK_SUCCESS)
         return result;
   }

   event->state = PVR_EVENT_STATE_SET_BY_HOST;

   return VK_SUCCESS;
}

VkResult pvr_ResetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(pvr_event, event, _event);

   if (event->sync) {
      VK_FROM_HANDLE(pvr_device, device, _device);

      const VkResult result = vk_sync_reset(&device->vk, event->sync);
      if (result != VK_SUCCESS)
         return result;
   }

   event->state = PVR_EVENT_STATE_RESET_BY_HOST;

   return VK_SUCCESS;
}

/* Buffer functions. */

VkResult pvr_CreateBuffer(VkDevice _device,
                          const VkBufferCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const uint32_t alignment = device->pdevice->ws->page_size;
   struct pvr_buffer *buffer;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);

   /* We check against (ULONG_MAX - alignment) to prevent overflow issues */
   if (pCreateInfo->size >= ULONG_MAX - alignment)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   buffer =
      vk_buffer_create(&device->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   assert(buffer->vk.usage != 0);
   buffer->alignment = alignment;

   if (pCreateInfo->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) {
      /* A capture-replay sparse buffer replays the address it captured. */
      uint64_t addr = PVR_WINSYS_HEAP_ALLOC_ANY;
      if (pCreateInfo->flags &
          (VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT |
           VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT)) {
         const VkBufferOpaqueCaptureAddressCreateInfo *addr_info =
            vk_find_struct_const(pCreateInfo->pNext,
                                 BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO);
         const VkOpaqueCaptureDescriptorDataCreateInfoEXT *data_info =
            vk_find_struct_const(pCreateInfo->pNext,
                                 OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT);
         addr = PVR_WINSYS_HEAP_ALLOC_CAPTURE;
         if (addr_info && addr_info->opaqueCaptureAddress)
            addr = addr_info->opaqueCaptureAddress;
         else if (data_info && *(const uint64_t *)data_info->opaqueCaptureDescriptorData)
            addr = *(const uint64_t *)data_info->opaqueCaptureDescriptorData;
      }

      /* A page of dummy after the end absorbs vertex fetch over-reads. */
      VkResult result = pvr_sparse_create(
         device,
         pCreateInfo->size,
         PVR_BUFFER_MEMORY_PADDING_SIZE,
         pCreateInfo->flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
         addr,
         &buffer->sparse);
      if (result != VK_SUCCESS) {
         vk_buffer_destroy(&device->vk, pAllocator, &buffer->vk);
         return result;
      }

      buffer->dev_addr = buffer->sparse->vma->dev_addr;
      pvr_buffer_binding_report(device,
                                buffer,
                                VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
   }

   *pBuffer = pvr_buffer_to_handle(buffer);

   return VK_SUCCESS;
}

VkDeviceAddress
pvr_GetBufferDeviceAddress(UNUSED VkDevice device,
                           const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, pInfo->buffer);

   return buffer->dev_addr.addr;
}

/* A bound buffer's address follows from its memory's; a sparse one owns it. */
uint64_t
pvr_GetBufferOpaqueCaptureAddress(UNUSED VkDevice device,
                                  const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, pInfo->buffer);

   return buffer->sparse ? buffer->dev_addr.addr : 0;
}

uint64_t pvr_GetDeviceMemoryOpaqueCaptureAddress(
   UNUSED VkDevice device,
   const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   VK_FROM_HANDLE(pvr_device_memory, mem, pInfo->memory);

   return mem->vma ? mem->dev_addr.addr : 0;
}

void pvr_DestroyBuffer(VkDevice _device,
                       VkBuffer _buffer,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);

   if (!buffer)
      return;

   if (buffer->vma || buffer->dev_addr.addr) {
      pvr_buffer_binding_report(device,
                                buffer,
                                VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
   }

   if (buffer->vma)
      pvr_unbind_memory(device, buffer->vma);

   pvr_sparse_destroy(device, buffer->sparse);
   vk_buffer_destroy(&device->vk, pAllocator, &buffer->vk);
}

VkResult pvr_gpu_upload(struct pvr_device *device,
                        struct pvr_winsys_heap *heap,
                        const void *data,
                        size_t size,
                        uint64_t alignment,
                        struct pvr_suballoc_bo **const pvr_bo_out)
{
   struct pvr_suballoc_bo *suballoc_bo = NULL;
   struct pvr_suballocator *allocator;
   VkResult result;
   void *map;

   assert(size > 0);

   if (heap == device->heaps.general_heap)
      allocator = &device->suballoc_general;
   else if (heap == device->heaps.pds_heap)
      allocator = &device->suballoc_pds;
   else if (heap == device->heaps.transfer_frag_heap)
      allocator = &device->suballoc_transfer;
   else if (heap == device->heaps.usc_heap)
      allocator = &device->suballoc_usc;
   else
      UNREACHABLE("Unknown heap type");

   result = pvr_bo_suballoc(allocator, size, alignment, false, &suballoc_bo);
   if (result != VK_SUCCESS)
      return result;

   map = pvr_bo_suballoc_get_map_addr(suballoc_bo);
   if (data)
      memcpy(map, data, size);

   *pvr_bo_out = suballoc_bo;

   return VK_SUCCESS;
}

VkResult pvr_gpu_upload_usc(struct pvr_device *device,
                            const void *code,
                            size_t code_size,
                            uint64_t code_alignment,
                            struct pvr_suballoc_bo **const pvr_bo_out)
{
   return pvr_gpu_upload_usc_arena(device,
                                   NULL,
                                   code,
                                   code_size,
                                   code_alignment,
                                   pvr_bo_out);
}

VkResult pvr_gpu_upload_usc_arena(struct pvr_device *device,
                                  struct pvr_bo_arena *arena,
                                  const void *code,
                                  size_t code_size,
                                  uint64_t code_alignment,
                                  struct pvr_suballoc_bo **const pvr_bo_out)
{
   struct pvr_suballoc_bo *suballoc_bo = NULL;
   VkResult result;
   void *map;

   assert(code_size > 0);

   /* The USC will prefetch the next instruction, so over allocate by 1
    * instruction to prevent reading off the end of a page into a potentially
    * unallocated page.
    */
   if (arena) {
      result = pvr_bo_arena_alloc(arena,
                                  code_size + ROGUE_MAX_INSTR_BYTES,
                                  code_alignment,
                                  false,
                                  &suballoc_bo);
   } else {
      result = pvr_bo_suballoc(&device->suballoc_usc,
                               code_size + ROGUE_MAX_INSTR_BYTES,
                               code_alignment,
                               false,
                               &suballoc_bo);
   }
   if (result != VK_SUCCESS)
      return result;

   map = pvr_bo_suballoc_get_map_addr(suballoc_bo);
   memcpy(map, code, code_size);
   memset((uint8_t *)map + code_size, 0, ROGUE_MAX_INSTR_BYTES);

   *pvr_bo_out = suballoc_bo;

   return VK_SUCCESS;
}

/**
 * \brief Upload PDS program data and code segments from host memory to device
 * memory.
 *
 * \param[in] device            Logical device pointer.
 * \param[in] data              Pointer to PDS data segment to upload.
 * \param[in] data_size_dwords  Size of PDS data segment in dwords.
 * \param[in] data_alignment    Required alignment of the PDS data segment in
 *                              bytes. Must be a power of two.
 * \param[in] code              Pointer to PDS code segment to upload.
 * \param[in] code_size_dwords  Size of PDS code segment in dwords.
 * \param[in] code_alignment    Required alignment of the PDS code segment in
 *                              bytes. Must be a power of two.
 * \param[in] min_alignment     Minimum alignment of the bo holding the PDS
 *                              program in bytes.
 * \param[out] pds_upload_out   On success will be initialized based on the
 *                              uploaded PDS program.
 * \return VK_SUCCESS on success, or error code otherwise.
 */
VkResult pvr_gpu_upload_pds(struct pvr_device *device,
                            const uint32_t *data,
                            uint32_t data_size_dwords,
                            uint32_t data_alignment,
                            const uint32_t *code,
                            uint32_t code_size_dwords,
                            uint32_t code_alignment,
                            uint64_t min_alignment,
                            struct pvr_pds_upload *const pds_upload_out)
{
   return pvr_gpu_upload_pds_arena(device,
                                   NULL,
                                   data,
                                   data_size_dwords,
                                   data_alignment,
                                   code,
                                   code_size_dwords,
                                   code_alignment,
                                   min_alignment,
                                   pds_upload_out);
}

VkResult pvr_gpu_upload_pds_arena(struct pvr_device *device,
                                  struct pvr_bo_arena *arena,
                                  const uint32_t *data,
                                  uint32_t data_size_dwords,
                                  uint32_t data_alignment,
                                  const uint32_t *code,
                                  uint32_t code_size_dwords,
                                  uint32_t code_alignment,
                                  uint64_t min_alignment,
                                  struct pvr_pds_upload *const pds_upload_out)
{
   /* All alignment and sizes below are in bytes. */
   const size_t data_size = PVR_DW_TO_BYTES(data_size_dwords);
   const size_t code_size = PVR_DW_TO_BYTES(code_size_dwords);
   const uint64_t data_aligned_size = ALIGN_POT(data_size, data_alignment);
   const uint64_t code_aligned_size = ALIGN_POT(code_size, code_alignment);
   const uint32_t code_offset = ALIGN_POT(data_aligned_size, code_alignment);
   const uint64_t bo_alignment = MAX2(min_alignment, data_alignment);
   const uint64_t bo_size = (!!code) ? (code_offset + code_aligned_size)
                                     : data_aligned_size;
   VkResult result;
   void *map;

   assert(code || data);
   assert(!code || (code_size_dwords != 0 && code_alignment != 0));
   assert(!data || (data_size_dwords != 0 && data_alignment != 0));

   if (arena) {
      result = pvr_bo_arena_alloc(arena,
                                  bo_size,
                                  bo_alignment,
                                  true,
                                  &pds_upload_out->pvr_bo);
   } else {
      result = pvr_bo_suballoc(&device->suballoc_pds,
                               bo_size,
                               bo_alignment,
                               true,
                               &pds_upload_out->pvr_bo);
   }
   if (result != VK_SUCCESS)
      return result;

   map = pvr_bo_suballoc_get_map_addr(pds_upload_out->pvr_bo);

   if (data) {
      memcpy(map, data, data_size);

      pds_upload_out->data_offset = pds_upload_out->pvr_bo->dev_addr.addr -
                                    device->heaps.pds_heap->base_addr.addr;

      /* Store data size in dwords. */
      assert(data_aligned_size % 4 == 0);
      pds_upload_out->data_size = data_aligned_size / 4;
   } else {
      pds_upload_out->data_offset = 0;
      pds_upload_out->data_size = 0;
   }

   if (code) {
      memcpy((uint8_t *)map + code_offset, code, code_size);

      pds_upload_out->code_offset =
         (pds_upload_out->pvr_bo->dev_addr.addr + code_offset) -
         device->heaps.pds_heap->base_addr.addr;

      /* Store code size in dwords. */
      assert(code_aligned_size % 4 == 0);
      pds_upload_out->code_size = code_aligned_size / 4;
   } else {
      pds_upload_out->code_offset = 0;
      pds_upload_out->code_size = 0;
   }

   return VK_SUCCESS;
}

void pvr_render_targets_fini(struct pvr_render_target *render_targets,
                             uint32_t render_targets_count)
{
   for (uint32_t i = 0; i < render_targets_count; i++) {
      pvr_render_targets_datasets_destroy(&render_targets[i]);
      pthread_mutex_destroy(&render_targets[i].mutex);
   }
}

void pvr_render_state_cleanup(struct pvr_device *device,
                              const VkAllocationCallbacks *pAllocator,
                              const struct pvr_render_state *rstate)
{
   if (!rstate)
      return;

   for (uint32_t i = 0; i < rstate->render_count; i++) {
      pvr_spm_finish_bgobj_state(device,
                                 &rstate->spm_bgobj_state_per_render[i]);

      pvr_spm_finish_eot_state(device, &rstate->spm_eot_state_per_render[i]);
   }

   pvr_spm_scratch_buffer_release(device, rstate->scratch_buffer);
   pvr_render_targets_fini(rstate->render_targets,
                           rstate->render_targets_count);
   pvr_bo_suballoc_free(rstate->ppp_state_bo);
   vk_free2(&device->vk.alloc, pAllocator, rstate->render_targets);
}

void pvr_GetBufferMemoryRequirements2(
   VkDevice _device,
   const VkBufferMemoryRequirementsInfo2 *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, pInfo->buffer);
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint64_t size;

   /* The Vulkan 1.0.166 spec says:
    *
    *    memoryTypeBits is a bitmask and contains one bit set for every
    *    supported memory type for the resource. Bit 'i' is set if and only
    *    if the memory type 'i' in the VkPhysicalDeviceMemoryProperties
    *    structure for the physical device is supported for the resource.
    *
    * All types are currently supported for buffers.
    */
   pMemoryRequirements->memoryRequirements.memoryTypeBits =
      pvr_memory_type_bits(device->pdevice, false);

   pMemoryRequirements->memoryRequirements.alignment = buffer->alignment;

   /* The over-read padding is added to the allocation instead. */
   size = buffer->vk.size;

   /* Use align64 to prevent overflow for large buffers (> 4GB). */
   pMemoryRequirements->memoryRequirements.size =
      align64(size, buffer->alignment);

   vk_foreach_struct (sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *req =
            (VkMemoryDedicatedRequirements *)ext;

         req->requiresDedicatedAllocation = false;
         req->prefersDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

void pvr_GetDeviceBufferMemoryRequirements(
   VkDevice _device,
   const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_buffer buffer = { 0 };

   /* Initialize a minimal buffer structure */
   vk_buffer_init(&device->vk, &buffer.vk, pInfo->pCreateInfo);
   buffer.alignment = device->pdevice->ws->page_size;

   VkBufferMemoryRequirementsInfo2 buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
      .buffer = pvr_buffer_to_handle(&buffer),
   };

   pvr_GetBufferMemoryRequirements2(_device, &buffer_info, pMemoryRequirements);

   /* Clean up the temporary buffer */
   vk_buffer_finish(&buffer.vk);
}

void pvr_GetDeviceImageMemoryRequirements(
   VkDevice _device,
   const VkDeviceImageMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   pvr_image_init(device, pInfo->pCreateInfo, &image);

   VkImagePlaneMemoryRequirementsInfo plane_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
      .planeAspect = pInfo->planeAspect,
   };
   VkImageMemoryRequirementsInfo2 image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
      .pNext = image.disjoint ? &plane_info : NULL,
      .image = pvr_image_to_handle(&image),
   };

   pvr_GetImageMemoryRequirements2(_device, &image_info, pMemoryRequirements);

   pvr_image_fini(device, &image);
   vk_image_finish(&image.vk);
}

void pvr_GetDeviceImageSparseMemoryRequirements(
   VkDevice device,
   const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   /* Sparse images are not yet supported */
   *pSparseMemoryRequirementCount = 0;
}

void pvr_GetImageMemoryRequirements2(VkDevice _device,
                                     const VkImageMemoryRequirementsInfo2 *pInfo,
                                     VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, pInfo->image);

   /* The Vulkan 1.0.166 spec says:
    *
    *    memoryTypeBits is a bitmask and contains one bit set for every
    *    supported memory type for the resource. Bit 'i' is set if and only
    *    if the memory type 'i' in the VkPhysicalDeviceMemoryProperties
    *    structure for the physical device is supported for the resource.
    *
    * All types are currently supported for images.
    */
   const uint32_t memory_types = pvr_memory_type_bits(
      device->pdevice,
      image->vk.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT);

   /* TODO: The returned size is aligned here in case of arrays/CEM (as is done
    * in GetImageMemoryRequirements()), but this should be known at image
    * creation time (pCreateInfo->arrayLayers > 1). This is confirmed in
    * ImageCreate()/ImageGetMipMapOffsetInBytes() where it aligns the size to
    * 4096 if pCreateInfo->arrayLayers > 1. So is the alignment here actually
    * necessary? If not, what should it be when pCreateInfo->arrayLayers == 1?
    *
    * Note: Presumably the 4096 alignment requirement comes from the Vulkan
    * driver setting RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN when setting up
    * render and compute jobs.
    */
   const VkImagePlaneMemoryRequirementsInfo *plane_info =
      vk_find_struct_const(pInfo->pNext, IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO);
   VkDeviceSize size = image->total_size;

   if (image->disjoint && plane_info) {
      const unsigned p =
         pvr_plane_from_aspect(image, plane_info->planeAspect) - image->planes;
      size = pvr_image_plane_bind_size(image, p);
   }

   pMemoryRequirements->memoryRequirements.alignment = image->alignment;
   pMemoryRequirements->memoryRequirements.size =
      align64(size, image->alignment);
   pMemoryRequirements->memoryRequirements.memoryTypeBits = memory_types;

   vk_foreach_struct (sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         bool has_ext_handle_types = image->vk.external_handle_types != 0;
         VkMemoryDedicatedRequirements *req =
            (VkMemoryDedicatedRequirements *)ext;

         req->prefersDedicatedAllocation = has_ext_handle_types;
         req->requiresDedicatedAllocation = has_ext_handle_types;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

void pvr_local_arena_init(struct pvr_local_arena *arena)
{
   memset(arena, 0, sizeof(*arena));
   simple_mtx_init(&arena->mtx, mtx_plain);
   util_dynarray_init(&arena->retired, NULL);
}

static void pvr_local_arena_cur_free(struct pvr_device *device,
                                     struct pvr_local_arena_cur *cur)
{
   if (!cur)
      return;

   pvr_bo_free(device, cur->info_bo);
   pvr_bo_free(device, cur->bo);
   free(cur);
}

void pvr_local_arena_finish(struct pvr_device *device,
                            struct pvr_local_arena *arena)
{
   util_dynarray_foreach (&arena->retired, struct pvr_local_arena_cur *, cur)
      pvr_local_arena_cur_free(device, *cur);
   util_dynarray_fini(&arena->retired);
   pvr_local_arena_cur_free(device, arena->cur);
   simple_mtx_destroy(&arena->mtx);
}

/* Returns the address of the {base lo, base hi, stride} block the shader
 * reads. A buffer large enough is read without the lock; growing replaces
 * the published block, and the old one stays valid for work in flight.
 */
VkResult pvr_local_arena_get(struct pvr_device *device,
                             struct pvr_local_arena *arena,
                             uint32_t block_size,
                             pvr_dev_addr_t *info_addr_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_local_arena_cur *cur = p_atomic_read(&arena->cur);
   VkResult result = VK_SUCCESS;

   if (cur && block_size <= cur->stride) {
      *info_addr_out = cur->info_addr;
      return VK_SUCCESS;
   }

   simple_mtx_lock(&arena->mtx);

   cur = arena->cur;
   if (!cur || block_size > cur->stride) {
      const uint32_t stride = util_next_power_of_two(MAX2(block_size, 16));
      const uint64_t size =
         (uint64_t)stride * rogue_get_total_instance_count(dev_info);
      struct pvr_local_arena_cur *next = calloc(1, sizeof(*next));

      if (!next) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }

      result = pvr_bo_alloc(device,
                            device->heaps.general_heap,
                            size,
                            pvr_get_slc_cache_line_size(dev_info),
                            PVR_BO_ALLOC_FLAG_NO_ZERO,
                            &next->bo);
      if (result != VK_SUCCESS) {
         free(next);
         goto out;
      }

      result = pvr_bo_alloc(device,
                            device->heaps.general_heap,
                            16,
                            pvr_get_slc_cache_line_size(dev_info),
                            PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                            &next->info_bo);
      if (result != VK_SUCCESS) {
         pvr_bo_free(device, next->bo);
         free(next);
         goto out;
      }

      uint32_t *info = next->info_bo->bo->map;
      info[0] = next->bo->vma->dev_addr.addr & 0xffffffff;
      info[1] = next->bo->vma->dev_addr.addr >> 32;
      info[2] = stride;
      next->stride = stride;
      next->info_addr = next->info_bo->vma->dev_addr;

      if (cur)
         util_dynarray_append_typed(&arena->retired, struct pvr_local_arena_cur *, cur);
      p_atomic_set(&arena->cur, next);
      cur = next;
   }

   *info_addr_out = cur->info_addr;

out:
   simple_mtx_unlock(&arena->mtx);
   return result;
}
