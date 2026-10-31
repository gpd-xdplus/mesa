/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

/* Sparse binding on the powervr VM_MAP uAPI. A map may land over existing
 * mappings, which the kernel splits; an unmap must name one mapping exactly,
 * so every kernel mapping is mirrored here. Residency resources keep their
 * unbound pages on a shared dummy bo: reads are undefined but never fault.
 */

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_sparse.h"
#include "pvr_winsys.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "vk_queue.h"

/* Largest dummy run one kernel mapping covers. */
#define PVR_SPARSE_DUMMY_SIZE (1024U * 1024U)

struct pvr_sparse_bind {
   struct rb_node node;
   uint64_t offset;
   uint64_t size;
   struct pvr_winsys_bo *bo;
   uint64_t bo_offset;
};

static inline struct pvr_sparse_bind *to_bind(struct rb_node *node)
{
   return node ? rb_node_data(struct pvr_sparse_bind, node, node) : NULL;
}

static int pvr_sparse_bind_cmp(const struct rb_node *a, const struct rb_node *b)
{
   const struct pvr_sparse_bind *x = to_bind((struct rb_node *)a);
   const struct pvr_sparse_bind *n = to_bind((struct rb_node *)b);

   return n->offset < x->offset ? -1 : n->offset > x->offset;
}

static int pvr_sparse_bind_search(const struct rb_node *a, const void *key)
{
   const struct pvr_sparse_bind *x = to_bind((struct rb_node *)a);
   const uint64_t offset = *(const uint64_t *)key;

   if (offset < x->offset)
      return -1;

   return offset >= x->offset + x->size;
}

/* The first bind ending after offset. */
static struct pvr_sparse_bind *pvr_sparse_find(struct pvr_sparse *sparse,
                                               uint64_t offset)
{
   struct pvr_sparse_bind *bind = to_bind(
      rb_tree_search_sloppy(&sparse->binds, &offset, pvr_sparse_bind_search));

   if (bind && bind->offset + bind->size <= offset)
      bind = to_bind(rb_node_next(&bind->node));

   return bind;
}

bool pvr_sparse_supported(const struct pvr_physical_device *pdevice)
{
   const struct pvr_winsys_ops *ops = pdevice->ws->ops;

   return ops->vma_bind && ops->vma_unbind && ops->buffer_acquire;
}

void pvr_sparse_device_init(struct pvr_device *device)
{
   simple_mtx_init(&device->sparse.mtx, mtx_plain);
   device->sparse.dummy_bo = NULL;
   device->sparse.flush_vma = NULL;
}

void pvr_sparse_device_finish(struct pvr_device *device)
{
   if (device->sparse.flush_vma)
      device->ws->ops->heap_free(device->sparse.flush_vma);

   if (device->sparse.dummy_bo)
      device->ws->ops->buffer_destroy(device->sparse.dummy_bo);

   simple_mtx_destroy(&device->sparse.mtx);
}

static VkResult pvr_sparse_device_get(struct pvr_device *device)
{
   struct pvr_winsys_heap *heap = device->heaps.general_heap;
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&device->sparse.mtx);

   if (!device->sparse.dummy_bo) {
      result = device->ws->ops->buffer_create(device->ws,
                                              PVR_SPARSE_DUMMY_SIZE,
                                              heap->page_size,
                                              PVR_WINSYS_BO_TYPE_GPU,
                                              0,
                                              &device->sparse.dummy_bo);
      if (result != VK_SUCCESS)
         goto out;
   }

   if (!device->sparse.flush_vma) {
      result = device->ws->ops->heap_alloc(heap,
                                           heap->page_size,
                                           heap->page_size,
                                           &device->sparse.flush_vma);
   }

out:
   simple_mtx_unlock(&device->sparse.mtx);

   return result;
}

/* Maps never flush the GPU MMU caches; the next job submit does. A bind
 * signals without one, so an unmap of a scratch page flushes them now.
 */
static VkResult pvr_sparse_flush(struct pvr_device *device)
{
   const struct pvr_winsys_ops *ops = device->ws->ops;
   struct pvr_winsys_vma *vma = device->sparse.flush_vma;
   VkResult result;

   if (!vma)
      return VK_SUCCESS;

   const uint64_t size = vma->heap->page_size;

   simple_mtx_lock(&device->sparse.mtx);
   result = ops->vma_bind(vma, 0, device->sparse.dummy_bo, 0, size);
   if (result == VK_SUCCESS)
      result = ops->vma_unbind(vma, 0, size);
   simple_mtx_unlock(&device->sparse.mtx);

   return result;
}

static struct pvr_sparse_bind *pvr_sparse_bind_alloc(struct pvr_device *device)
{
   return vk_alloc(&device->vk.alloc,
                   sizeof(struct pvr_sparse_bind),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
}

static void pvr_sparse_bind_free(struct pvr_device *device,
                                 struct pvr_sparse *sparse,
                                 struct pvr_sparse_bind *bind)
{
   rb_tree_remove(&sparse->binds, &bind->node);
   device->ws->ops->buffer_destroy(bind->bo);
   vk_free(&device->vk.alloc, bind);
}

/* Drops [offset, offset + size) from the mirror, as the kernel did when a map
 * landed there. A bind split in two needs the spare node.
 */
static void pvr_sparse_carve(struct pvr_device *device,
                             struct pvr_sparse *sparse,
                             uint64_t offset,
                             uint64_t size,
                             struct pvr_sparse_bind **const spare)
{
   const uint64_t end = offset + size;
   struct pvr_sparse_bind *bind = pvr_sparse_find(sparse, offset);

   while (bind && bind->offset < end) {
      struct pvr_sparse_bind *next = to_bind(rb_node_next(&bind->node));
      const uint64_t bind_end = bind->offset + bind->size;

      if (bind->offset < offset && bind_end > end) {
         struct pvr_sparse_bind *tail = *spare;

         *spare = NULL;
         *tail = (struct pvr_sparse_bind){
            .offset = end,
            .size = bind_end - end,
            .bo = bind->bo,
            .bo_offset = bind->bo_offset + (end - bind->offset),
         };
         device->ws->ops->buffer_acquire(bind->bo);
         bind->size = offset - bind->offset;
         rb_tree_insert(&sparse->binds, &tail->node, pvr_sparse_bind_cmp);
         break;
      }

      if (bind->offset < offset) {
         bind->size = offset - bind->offset;
      } else if (bind_end > end) {
         bind->bo_offset += end - bind->offset;
         bind->size = bind_end - end;
         bind->offset = end;
      } else {
         pvr_sparse_bind_free(device, sparse, bind);
      }

      bind = next;
   }
}

/* Maps bo over the range and mirrors it; the kernel replaces what was there. */
static VkResult pvr_sparse_map(struct pvr_device *device,
                               struct pvr_sparse *sparse,
                               uint64_t offset,
                               uint64_t size,
                               struct pvr_winsys_bo *bo,
                               uint64_t bo_offset)
{
   struct pvr_sparse_bind *bind = pvr_sparse_bind_alloc(device);
   struct pvr_sparse_bind *spare = pvr_sparse_bind_alloc(device);
   VkResult result;

   if (!bind || !spare) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }

   result =
      device->ws->ops->vma_bind(sparse->vma, offset, bo, bo_offset, size);
   if (result != VK_SUCCESS)
      goto out;

   pvr_sparse_carve(device, sparse, offset, size, &spare);

   *bind = (struct pvr_sparse_bind){
      .offset = offset,
      .size = size,
      .bo = bo,
      .bo_offset = bo_offset,
   };
   device->ws->ops->buffer_acquire(bo);
   rb_tree_insert(&sparse->binds, &bind->node, pvr_sparse_bind_cmp);
   bind = NULL;

out:
   vk_free(&device->vk.alloc, spare);
   vk_free(&device->vk.alloc, bind);

   return result;
}

static VkResult pvr_sparse_map_dummy(struct pvr_device *device,
                                     struct pvr_sparse *sparse,
                                     uint64_t offset,
                                     uint64_t size)
{
   const uint64_t end = offset + size;

   for (uint64_t o = offset; o < end; o += PVR_SPARSE_DUMMY_SIZE) {
      VkResult result = pvr_sparse_map(device,
                                       sparse,
                                       o,
                                       MIN2(end - o, PVR_SPARSE_DUMMY_SIZE),
                                       device->sparse.dummy_bo,
                                       0);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

/* A part of a mapping is unmapped by remapping it alone, then unmapping
 * that: the pages stay valid until the unmap.
 */
static VkResult pvr_sparse_unmap(struct pvr_device *device,
                                 struct pvr_sparse *sparse,
                                 uint64_t offset,
                                 uint64_t size)
{
   const uint64_t end = offset + size;
   struct pvr_sparse_bind *bind;

   while ((bind = pvr_sparse_find(sparse, offset)) && bind->offset < end) {
      const uint64_t start = MAX2(bind->offset, offset);
      const uint64_t stop = MIN2(bind->offset + bind->size, end);
      VkResult result;

      if (start != bind->offset || stop != bind->offset + bind->size) {
         result = pvr_sparse_map(device,
                                 sparse,
                                 start,
                                 stop - start,
                                 bind->bo,
                                 bind->bo_offset + (start - bind->offset));
         if (result != VK_SUCCESS)
            return result;

         bind = pvr_sparse_find(sparse, start);
      }

      result = device->ws->ops->vma_unbind(sparse->vma,
                                           bind->offset,
                                           bind->size);
      if (result != VK_SUCCESS)
         return result;

      pvr_sparse_bind_free(device, sparse, bind);
      offset = stop;
   }

   return VK_SUCCESS;
}

VkResult pvr_sparse_create(struct pvr_device *device,
                           uint64_t size,
                           uint64_t pad,
                           bool residency,
                           uint64_t addr,
                           struct pvr_sparse **const sparse_out)
{
   struct pvr_winsys_heap *heap = device->heaps.general_heap;
   struct pvr_sparse *sparse;
   VkResult result;

   size = align64(size, heap->page_size);
   pad = align64(pad, heap->page_size);
   if (!size || size + pad > heap->size)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   result = pvr_sparse_device_get(device);
   if (result != VK_SUCCESS)
      return result;

   sparse = vk_zalloc(&device->vk.alloc,
                      sizeof(*sparse),
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!sparse)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   sparse->size = size;
   sparse->residency = residency;
   simple_mtx_init(&sparse->mtx, mtx_plain);
   rb_tree_init(&sparse->binds);

   result = device->ws->ops->heap_alloc_at(heap,
                                           addr,
                                           size + pad,
                                           heap->page_size,
                                           &sparse->vma);
   if (result != VK_SUCCESS) {
      if (result != VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS)
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      result = vk_error(device, result);
      goto err_free;
   }

   result = pvr_sparse_map_dummy(device,
                                 sparse,
                                 residency ? 0 : size,
                                 residency ? size + pad : pad);
   if (result != VK_SUCCESS)
      goto err_destroy;

   *sparse_out = sparse;

   return VK_SUCCESS;

err_destroy:
   pvr_sparse_destroy(device, sparse);
   return result;

err_free:
   simple_mtx_destroy(&sparse->mtx);
   vk_free(&device->vk.alloc, sparse);
   return result;
}

void pvr_sparse_destroy(struct pvr_device *device, struct pvr_sparse *sparse)
{
   if (!sparse)
      return;

   rb_tree_foreach_safe (struct pvr_sparse_bind, bind, &sparse->binds, node) {
      device->ws->ops->vma_unbind(sparse->vma, bind->offset, bind->size);
      pvr_sparse_bind_free(device, sparse, bind);
   }

   if (sparse->vma)
      device->ws->ops->heap_free(sparse->vma);

   simple_mtx_destroy(&sparse->mtx);
   vk_free(&device->vk.alloc, sparse);
}

static VkResult pvr_sparse_bind_range(struct pvr_device *device,
                                      struct pvr_sparse *sparse,
                                      const VkSparseMemoryBind *bind)
{
   VK_FROM_HANDLE(pvr_device_memory, mem, bind->memory);
   const uint64_t page_size = device->heaps.general_heap->page_size;
   uint64_t size;
   VkResult result;

   if (bind->resourceOffset >= sparse->size)
      return VK_SUCCESS;

   /* Only a bind reaching the end of the resource may end off a page. */
   size = MIN2(align64(bind->size, page_size),
               sparse->size - bind->resourceOffset);

   simple_mtx_lock(&sparse->mtx);

   if (mem) {
      result = pvr_sparse_map(device,
                              sparse,
                              bind->resourceOffset,
                              size,
                              mem->bo,
                              bind->memoryOffset);
   } else if (sparse->residency) {
      result = pvr_sparse_map_dummy(device, sparse, bind->resourceOffset, size);
   } else {
      result = pvr_sparse_unmap(device, sparse, bind->resourceOffset, size);
   }

   simple_mtx_unlock(&sparse->mtx);

   return result;
}

VkResult pvr_sparse_queue_submit(struct pvr_device *device,
                                 struct vk_queue_submit *submit)
{
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < submit->buffer_bind_count; i++) {
      const VkSparseBufferMemoryBindInfo *info = &submit->buffer_binds[i];
      VK_FROM_HANDLE(pvr_buffer, buffer, info->buffer);

      for (uint32_t j = 0; j < info->bindCount; j++) {
         result =
            pvr_sparse_bind_range(device, buffer->sparse, &info->pBinds[j]);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   for (uint32_t i = 0; i < submit->image_opaque_bind_count; i++) {
      const VkSparseImageOpaqueMemoryBindInfo *info =
         &submit->image_opaque_binds[i];
      VK_FROM_HANDLE(pvr_image, image, info->image);

      for (uint32_t j = 0; j < info->bindCount; j++) {
         result =
            pvr_sparse_bind_range(device, image->sparse, &info->pBinds[j]);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   /* No sparseResidencyImage*: there are no block binds. */
   assert(!submit->image_bind_count);

   return pvr_sparse_flush(device);
}
