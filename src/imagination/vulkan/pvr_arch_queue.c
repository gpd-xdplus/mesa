/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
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

/**
 * This file implements VkQueue, VkFence, and VkSemaphore
 */

#include "pvr_debug.h"
#include "pvr_queue.h"
#include "util/os_misc.h"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_job_compute.h"
#include "pvr_job_context.h"
#include "pvr_job_render.h"
#include "pvr_job_transfer.h"
#include "pvr_limits.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"
#include "pvr_rt_dataset.h"
#include "pvr_sparse.h"

#include "util/macros.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_fence.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_queue.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_sync_dummy.h"
#include "vk_util.h"

static inline enum pvr_winsys_ctx_priority
pvr_winsys_from_vk_queue_priority(const VkQueueGlobalPriority priority)
{
   switch (priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_LOW:
      return PVR_WINSYS_CTX_PRIORITY_LOW;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM:
      return PVR_WINSYS_CTX_PRIORITY_MEDIUM;
   case VK_QUEUE_GLOBAL_PRIORITY_HIGH:
   case VK_QUEUE_GLOBAL_PRIORITY_REALTIME:
      return PVR_WINSYS_CTX_PRIORITY_HIGH;
   default:
      UNREACHABLE("Invalid queue global priority.");
   }
}

/* Every distinct sync of the sets of all job types. */
#define PVR_QUEUE_GATHER_MAX (PVR_JOB_TYPE_MAX * PVR_WINSYS_JOB_MAX_WAITS)

static bool pvr_queue_sync_set_has(const struct pvr_queue_sync_set *set,
                                   const struct vk_sync *sync)
{
   for (uint32_t i = 0; i < set->count; i++) {
      if (set->syncs[i] == sync)
         return true;
   }

   return false;
}

static bool pvr_queue_sync_in_use(const struct pvr_queue *queue,
                                  const struct vk_sync *sync)
{
   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      if (pvr_queue_sync_set_has(&queue->last_job_signal[i], sync) ||
          pvr_queue_sync_set_has(&queue->next_job_wait[i], sync)) {
         return true;
      }
   }

   for (uint32_t i = 0; i < ARRAY_SIZE(queue->submit_done_sync); i++) {
      if (queue->submit_done_sync[i] == sync)
         return true;
   }

   return false;
}

/* Destroys sync unless a set or a submit_done slot still holds it. */
/* Recycles sync unless a set or a submit_done slot still holds it. A job or
 * null job that signals a recycled syncobj replaces its old fence.
 */
static void pvr_queue_sync_release(struct pvr_queue *queue,
                                   struct vk_sync *sync)
{
   if (!sync || pvr_queue_sync_in_use(queue, sync))
      return;

   if (queue->sync_pool_count < ARRAY_SIZE(queue->sync_pool))
      queue->sync_pool[queue->sync_pool_count++] = sync;
   else
      vk_sync_destroy(&queue->device->vk, sync);
}

static VkResult pvr_queue_sync_create(struct pvr_queue *queue,
                                      struct vk_sync **sync_out)
{
   struct pvr_device *device = queue->device;

   if (queue->sync_pool_count) {
      *sync_out = queue->sync_pool[--queue->sync_pool_count];
      return VK_SUCCESS;
   }

   return vk_sync_create(&device->vk,
                         &device->pdevice->ws->syncobj_type,
                         0U,
                         0UL,
                         sync_out);
}

/* A new sync signalled once every sync in syncs[] is. */
static VkResult pvr_queue_sync_merge(struct pvr_queue *queue,
                                     struct vk_sync *const *syncs,
                                     uint32_t sync_count,
                                     struct vk_sync **sync_out)
{
   struct pvr_device *device = queue->device;
   struct vk_sync_signal signal;
   struct vk_sync *merged;
   VkResult result;

   STACK_ARRAY(struct vk_sync_wait, waits, sync_count);
   if (!waits)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < sync_count; i++) {
      waits[i] = (struct vk_sync_wait){
         .sync = syncs[i],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };
   }

   result = pvr_queue_sync_create(queue, &merged);
   if (result != VK_SUCCESS)
      goto out_free_waits;

   signal = (struct vk_sync_signal){
      .sync = merged,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .signal_value = 0,
   };

   result =
      device->ws->ops->null_job_submit(device->ws, waits, sync_count, &signal);
   if (result != VK_SUCCESS) {
      pvr_queue_sync_release(queue, merged);
      goto out_free_waits;
   }

   *sync_out = merged;

out_free_waits:
   STACK_ARRAY_FINISH(waits);

   return result;
}

/* Adds sync to set, merging a full set into one sync first. The caller's
 * reference to sync is not taken over.
 */
#define PVR_QUEUE_TAG_JOB_TYPE(tag) ((uint32_t)((tag) & 7U))

/* Adds sync to set, merging a full set into one sync first. The caller's
 * reference to sync is not taken over. Jobs of one type run on one context
 * and complete in submit order, so a job signal covers any earlier one of
 * its type and the set keeps only the latest.
 */
static VkResult pvr_queue_sync_set_add(struct pvr_queue *queue,
                                       struct pvr_queue_sync_set *set,
                                       struct vk_sync *sync,
                                       uint64_t tag)
{
   const uint32_t limit = CLAMP(queue->device->ws->features.max_job_waits,
                                1U,
                                PVR_WINSYS_JOB_MAX_WAITS);
   struct vk_sync *all[PVR_WINSYS_JOB_MAX_WAITS + 1];
   struct pvr_queue_sync_set old;
   struct vk_sync *merged;
   VkResult result;

   if (pvr_queue_sync_set_has(set, sync))
      return VK_SUCCESS;

   if (tag) {
      for (uint32_t i = 0; i < set->count; i++) {
         struct vk_sync *prev = set->syncs[i];

         if (!set->tags[i] || PVR_QUEUE_TAG_JOB_TYPE(set->tags[i]) !=
                                 PVR_QUEUE_TAG_JOB_TYPE(tag)) {
            continue;
         }

         if (set->tags[i] > tag)
            return VK_SUCCESS;

         set->syncs[i] = sync;
         set->tags[i] = tag;
         pvr_queue_sync_release(queue, prev);

         return VK_SUCCESS;
      }
   }

   if (set->count < limit) {
      set->syncs[set->count] = sync;
      set->tags[set->count] = tag;
      set->count++;
      return VK_SUCCESS;
   }

   memcpy(all, set->syncs, set->count * sizeof(all[0]));
   all[set->count] = sync;

   result = pvr_queue_sync_merge(queue, all, set->count + 1, &merged);
   if (result != VK_SUCCESS)
      return result;

   old = *set;
   set->syncs[0] = merged;
   set->tags[0] = 0;
   set->count = 1;

   for (uint32_t i = 0; i < old.count; i++)
      pvr_queue_sync_release(queue, old.syncs[i]);

   return VK_SUCCESS;
}

static VkResult pvr_queue_sync_set_add_set(struct pvr_queue *queue,
                                           struct pvr_queue_sync_set *set,
                                           const struct pvr_queue_sync_set *src)
{
   const struct pvr_queue_sync_set add = *src;

   for (uint32_t i = 0; i < add.count; i++) {
      VkResult result =
         pvr_queue_sync_set_add(queue, set, add.syncs[i], add.tags[i]);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

/* Replaces the set's syncs with sync, or with none when sync is NULL. */
/* Replaces the set's syncs with sync, or with none when sync is NULL. */
static void pvr_queue_sync_set_reset(struct pvr_queue *queue,
                                     struct pvr_queue_sync_set *set,
                                     struct vk_sync *sync,
                                     uint64_t tag)
{
   const struct pvr_queue_sync_set old = *set;

   set->count = 0;
   if (sync) {
      set->syncs[0] = sync;
      set->tags[0] = tag;
      set->count = 1;
   }

   for (uint32_t i = 0; i < old.count; i++)
      pvr_queue_sync_release(queue, old.syncs[i]);
}

/* The distinct syncs of the sets of the job types in job_mask. */
static uint32_t pvr_queue_sync_gather(const struct pvr_queue_sync_set *sets,
                                      uint32_t job_mask,
                                      struct vk_sync **syncs)
{
   uint32_t count = 0;

   u_foreach_bit (i, job_mask & BITFIELD_MASK(PVR_JOB_TYPE_MAX)) {
      for (uint32_t j = 0; j < sets[i].count; j++) {
         uint32_t k;

         for (k = 0; k < count; k++) {
            if (syncs[k] == sets[i].syncs[j])
               break;
         }

         if (k == count)
            syncs[count++] = sets[i].syncs[j];
      }
   }

   assert(count <= PVR_QUEUE_GATHER_MAX);

   return count;
}

static inline struct pvr_winsys_waits
pvr_queue_job_waits(const struct pvr_queue *queue, enum pvr_job_type type)
{
   return (struct pvr_winsys_waits){
      .syncs = queue->next_job_wait[type].syncs,
      .count = queue->next_job_wait[type].count,
   };
}

/* Wait for the submit that is submit_depth back, then drop it. */
static VkResult pvr_queue_throttle(struct pvr_queue *queue)
{
   struct vk_sync *oldest = queue->submit_done_sync[0];
   VkResult result;

   if (!oldest)
      return VK_SUCCESS;

   result = vk_sync_wait(&queue->device->vk,
                         oldest,
                         0,
                         VK_SYNC_WAIT_COMPLETE,
                         UINT64_MAX);
   if (result != VK_SUCCESS)
      return vk_error(queue, result);

   memmove(&queue->submit_done_sync[0],
           &queue->submit_done_sync[1],
           sizeof(queue->submit_done_sync[0]) * (queue->submit_depth - 1));
   queue->submit_done_sync[queue->submit_depth - 1] = NULL;
   pvr_queue_sync_release(queue, oldest);

   return VK_SUCCESS;
}

/* Record a sync that signals once every job submitted so far is done. */
static VkResult pvr_queue_record_submit_done(struct pvr_queue *queue)
{
   struct vk_sync *syncs[PVR_QUEUE_GATHER_MAX];
   struct vk_sync *done;
   uint32_t sync_count;
   VkResult result;
   uint32_t slot;

   for (slot = 0; slot < queue->submit_depth; slot++) {
      if (!queue->submit_done_sync[slot])
         break;
   }
   assert(slot < queue->submit_depth);

   sync_count = pvr_queue_sync_gather(queue->last_job_signal,
                                      BITFIELD_MASK(PVR_JOB_TYPE_MAX),
                                      syncs);
   if (sync_count == 1) {
      done = syncs[0];
   } else {
      result = pvr_queue_sync_merge(queue, syncs, sync_count, &done);
      if (result != VK_SUCCESS)
         return result;
   }

   queue->submit_done_sync[slot] = done;

   return VK_SUCCESS;
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit);

static VkResult pvr_queue_init(struct pvr_device *device,
                               struct pvr_queue *queue,
                               const VkDeviceQueueCreateInfo *pCreateInfo,
                               uint32_t index_in_family)
{
   struct pvr_transfer_ctx *transfer_ctx;
   struct pvr_compute_ctx *compute_ctx;
   struct pvr_compute_ctx *query_ctx;
   struct pvr_render_ctx *gfx_ctx;
   VkResult result;

   const VkDeviceQueueGlobalPriorityCreateInfo *gp =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);

   const VkQueueGlobalPriority global_priority =
      gp ? gp->globalPriority : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;

   /* With the priority query enabled, only the priorities the queue family
    * reports may be requested; realtime is not one of them.
    */
   if (device->vk.enabled_features.globalPriorityQuery &&
       global_priority == VK_QUEUE_GLOBAL_PRIORITY_REALTIME)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   /* A high-priority context needs a capability the kernel grants to few
    * processes, so ask for it and drop to medium when it is refused.
    */
   enum pvr_winsys_ctx_priority ws_priority =
      pvr_winsys_from_vk_queue_priority(global_priority);

   *queue = (struct pvr_queue){ 0 };

   result =
      vk_queue_init(&queue->vk, &device->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      return result;

   if (device->ws->features.supports_threaded_submit) {
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto err_vk_queue_finish;
   }

   result = pvr_arch_transfer_ctx_create(device, ws_priority, &transfer_ctx);
   if (result != VK_SUCCESS && ws_priority == PVR_WINSYS_CTX_PRIORITY_HIGH) {
      ws_priority = PVR_WINSYS_CTX_PRIORITY_MEDIUM;
      result = pvr_arch_transfer_ctx_create(device, ws_priority, &transfer_ctx);
   }
   if (result != VK_SUCCESS)
      goto err_vk_queue_finish;

   result = pvr_arch_compute_ctx_create(
      device,
      ws_priority,
      &compute_ctx);
   if (result != VK_SUCCESS)
      goto err_transfer_ctx_destroy;

   result = pvr_arch_compute_ctx_create(
      device,
      ws_priority,
      &query_ctx);
   if (result != VK_SUCCESS)
      goto err_compute_ctx_destroy;

   result = pvr_arch_render_ctx_create(
      device,
      ws_priority,
      &gfx_ctx);
   if (result != VK_SUCCESS)
      goto err_query_ctx_destroy;

   queue->device = device;
   queue->gfx_ctx = gfx_ctx;
   queue->compute_ctx = compute_ctx;
   queue->query_ctx = query_ctx;
   queue->transfer_ctx = transfer_ctx;

   queue->vk.driver_submit = pvr_driver_queue_submit;

   return VK_SUCCESS;

err_query_ctx_destroy:
   pvr_arch_compute_ctx_destroy(query_ctx);

err_compute_ctx_destroy:
   pvr_arch_compute_ctx_destroy(compute_ctx);

err_transfer_ctx_destroy:
   pvr_arch_transfer_ctx_destroy(transfer_ctx);

err_vk_queue_finish:
   vk_queue_finish(&queue->vk);

   return result;
}

VkResult pvr_arch_queues_create(struct pvr_device *device,
                                const VkDeviceCreateInfo *pCreateInfo)
{
   VkResult result;

   if (device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_ROGUE) {
      pvr_finishme(
         "Missing support for creating queues for %s architecture",
         pvr_device_arch_to_str(device->pdevice->dev_info.ident.arch));
      return VK_SUCCESS;
   }

   uint32_t total = 0;
   for (uint32_t f = 0; f < pCreateInfo->queueCreateInfoCount; f++)
      total += pCreateInfo->pQueueCreateInfos[f].queueCount;

   device->queues = vk_alloc(&device->vk.alloc,
                             MAX2(total, 1) * sizeof(*device->queues),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device->queues)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   device->queue_count = 0;
   device->gfx_queue_count = 0;

   /* Every queue has its own contexts, whichever family it belongs to. */
   for (uint32_t f = 0; f < pCreateInfo->queueCreateInfoCount; f++) {
      const VkDeviceQueueCreateInfo *queue_create =
         &pCreateInfo->pQueueCreateInfos[f];

      assert(queue_create->queueFamilyIndex < PVR_QUEUE_FAMILY_COUNT);

      for (uint32_t i = 0; i < queue_create->queueCount; i++) {
         result = pvr_queue_init(device,
                                 &device->queues[device->queue_count],
                                 queue_create,
                                 i);
         if (result != VK_SUCCESS)
            goto err_queues_finish;

         device->queue_count++;
         if (queue_create->queueFamilyIndex == 0)
            device->gfx_queue_count++;
      }
   }

   return VK_SUCCESS;

err_queues_finish:
   pvr_arch_queues_destroy(device);
   return result;
}

static void pvr_queue_finish(struct pvr_queue *queue)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(queue->submit_done_sync); i++) {
      struct vk_sync *sync = queue->submit_done_sync[i];

      queue->submit_done_sync[i] = NULL;
      pvr_queue_sync_release(queue, sync);
   }

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      pvr_queue_sync_set_reset(queue, &queue->next_job_wait[i], NULL, 0);
      pvr_queue_sync_set_reset(queue, &queue->last_job_signal[i], NULL, 0);
   }

   while (queue->sync_pool_count)
      vk_sync_destroy(&queue->device->vk,
                      queue->sync_pool[--queue->sync_pool_count]);

   pvr_arch_render_ctx_destroy(queue->gfx_ctx);
   pvr_arch_compute_ctx_destroy(queue->query_ctx);
   pvr_arch_compute_ctx_destroy(queue->compute_ctx);
   pvr_arch_transfer_ctx_destroy(queue->transfer_ctx);

   vk_queue_finish(&queue->vk);
}

void pvr_arch_queues_destroy(struct pvr_device *device)
{
   if (device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_ROGUE) {
      pvr_finishme(
         "Missing support for destroying queues for %s architecture",
         pvr_device_arch_to_str(device->pdevice->dev_info.ident.arch));
      return;
   }

   for (uint32_t q_idx = 0; q_idx < device->queue_count; q_idx++)
      pvr_queue_finish(&device->queues[q_idx]);

   vk_free(&device->vk.alloc, device->queues);
}

/* *sync as a job's waits: none when it is NULL. */
#define PVR_WAITS_ONE(sync) \
   (&(struct pvr_winsys_waits){ .syncs = (sync), .count = *(sync) ? 1U : 0U })

static void pvr_update_job_syncs(struct pvr_device *device,
                                 struct pvr_queue *queue,
                                 struct vk_sync *new_signal_sync,
                                 enum pvr_job_type submitted_job_type)
{
   const uint64_t tag = ++queue->job_seq << 3 | submitted_job_type;

   STATIC_ASSERT(PVR_JOB_TYPE_MAX <= 8);

   pvr_queue_sync_set_reset(queue,
                            &queue->next_job_wait[submitted_job_type],
                            NULL,
                            0);
   pvr_queue_sync_set_reset(queue,
                            &queue->last_job_signal[submitted_job_type],
                            new_signal_sync,
                            tag);
}

static VkResult pvr_split_sync_create(struct pvr_queue *queue,
                                      struct util_dynarray *syncs,
                                      struct vk_sync **sync_out)
{
   VkResult result = pvr_queue_sync_create(queue, sync_out);
   if (result == VK_SUCCESS)
      util_dynarray_append(syncs, *sync_out);

   return result;
}

static void pvr_split_syncs_destroy(struct pvr_queue *queue,
                                    struct util_dynarray *syncs)
{
   util_dynarray_foreach (syncs, struct vk_sync *, sync)
      pvr_queue_sync_release(queue, *sync);
   util_dynarray_fini(syncs);
}

static VkResult
pvr_process_graphics_cmd_for_view(struct pvr_device *device,
                                  struct pvr_queue *queue,
                                  struct pvr_cmd_buffer *cmd_buffer,
                                  struct pvr_sub_cmd_gfx *sub_cmd,
                                  uint32_t view_index)
{
   pvr_dev_addr_t original_ctrl_stream_addr = { 0 };
   struct pvr_render_job *job = &sub_cmd->job;
   const pvr_dev_addr_t whole_ctrl_stream_addr = job->ctrl_stream_addr;
   const struct pvr_winsys_waits frag_waits =
      pvr_queue_job_waits(queue, PVR_JOB_TYPE_FRAG);
   struct pvr_winsys_waits geom_waits =
      pvr_queue_job_waits(queue, PVR_JOB_TYPE_GEOM);
   struct vk_sync *split_wait = NULL;
   struct util_dynarray split_syncs;

   util_dynarray_init(&split_syncs, NULL);
   struct vk_sync *geom_signal_sync;
   struct vk_sync *frag_signal_sync = NULL;
   VkResult result;

   job->ds.addr = PVR_DEV_ADDR_OFFSET(job->ds.addr, job->ds.layer_size *
      (view_index + job->ds.base_array_layer));
   job->view_state.view_index = view_index;

   result = pvr_queue_sync_create(queue, &geom_signal_sync);
   if (result != VK_SUCCESS)
      return result;

   if (job->run_frag) {
      result = pvr_queue_sync_create(queue, &frag_signal_sync);
      if (result != VK_SUCCESS)
         goto err_destroy_geom_sync;
   }

   /* FIXME: DoShadowLoadOrStore() */

   /* Earlier geometry kicks of a render split at transform feedback captures;
    * the last segment is submitted below as a whole render would be. A split
    * with a compute job runs it between the kicks.
    */
   util_dynarray_foreach (&sub_cmd->geom_splits, struct pvr_geom_split, split) {
      const bool geometry_terminate = job->geometry_terminate;
      const bool run_frag = job->run_frag;
      struct vk_sync *kick_sync = NULL;

      if (split->compute) {
         result = pvr_split_sync_create(queue, &split_syncs, &kick_sync);
         if (result != VK_SUCCESS)
            goto err_destroy_frag_sync;
      }

      job->geometry_terminate = false;
      job->run_frag = false;

      result = pvr_arch_render_job_submit(queue->gfx_ctx,
                                          &sub_cmd->job,
                                          &geom_waits,
                                          NULL,
                                          kick_sync,
                                          NULL);

      job->geometry_terminate = geometry_terminate;
      job->run_frag = run_frag;

      if (result != VK_SUCCESS)
         goto err_destroy_frag_sync;

      if (split->compute) {
         result = pvr_split_sync_create(queue, &split_syncs, &split_wait);
         if (result != VK_SUCCESS)
            goto err_destroy_frag_sync;

         result = pvr_arch_compute_job_submit(queue->compute_ctx,
                                              &split->compute->compute,
                                              PVR_WAITS_ONE(&kick_sync),
                                              split_wait);
         if (result != VK_SUCCESS)
            goto err_destroy_frag_sync;

         geom_waits = (struct pvr_winsys_waits){
            .syncs = &split_wait,
            .count = 1,
         };
      }

      job->ctrl_stream_addr = split->addr;
   }

   /* Perform two render submits when using multiple framebuffer layers. The
    * first submit contains just geometry, while the second only terminates
    * (and triggers the fragment render if originally specified). This is needed
    * because the render target cache gets cleared on terminating submits, which
    * could result in missing primitives.
    */
   if (pvr_sub_cmd_gfx_requires_split_submit(sub_cmd)) {
      /* If fragment work shouldn't be run there's no need for a split,
       * and if geometry_terminate is false this kick can't have a fragment
       * stage without another terminating geometry kick.
       */
      assert(job->geometry_terminate && job->run_frag);

      /* First submit must not touch fragment work. */
      job->geometry_terminate = false;
      job->run_frag = false;

      result = pvr_arch_render_job_submit(queue->gfx_ctx,
                                          &sub_cmd->job,
                                          &geom_waits,
                                          NULL,
                                          NULL,
                                          NULL);

      job->geometry_terminate = true;
      job->run_frag = true;

      if (result != VK_SUCCESS)
         goto err_destroy_frag_sync;

      original_ctrl_stream_addr = job->ctrl_stream_addr;

      /* Second submit contains only a trivial control stream to terminate the
       * geometry work.
       */
      assert(sub_cmd->terminate_ctrl_stream);
      job->ctrl_stream_addr = sub_cmd->terminate_ctrl_stream->vma->dev_addr;
   } else if (sub_cmd->view_index_wanted) {
      original_ctrl_stream_addr = job->ctrl_stream_addr;
      job->ctrl_stream_addr.addr =
         sub_cmd->multiview_ctrl_stream->vma->dev_addr.addr +
         (view_index * PVR_DW_TO_BYTES(sub_cmd->multiview_ctrl_stream_stride));
   }

   result =
      pvr_arch_render_job_submit(queue->gfx_ctx,
                                 &sub_cmd->job,
                                 &geom_waits,
                                 &frag_waits,
                                 geom_signal_sync,
                                 frag_signal_sync);

   if (original_ctrl_stream_addr.addr > 0)
      job->ctrl_stream_addr = original_ctrl_stream_addr;
   job->ctrl_stream_addr = whole_ctrl_stream_addr;

   if (result != VK_SUCCESS)
      goto err_destroy_frag_sync;

   pvr_update_job_syncs(device, queue, geom_signal_sync, PVR_JOB_TYPE_GEOM);

   if (job->run_frag)
      pvr_update_job_syncs(device, queue, frag_signal_sync, PVR_JOB_TYPE_FRAG);

   /* FIXME: DoShadowLoadOrStore() */

   pvr_split_syncs_destroy(queue, &split_syncs);

   return VK_SUCCESS;

err_destroy_frag_sync:
   job->ctrl_stream_addr = whole_ctrl_stream_addr;
   pvr_split_syncs_destroy(queue, &split_syncs);
   pvr_queue_sync_release(queue, frag_signal_sync);
err_destroy_geom_sync:
   pvr_queue_sync_release(queue, geom_signal_sync);

   return result;
}

static VkResult pvr_process_graphics_cmd(struct pvr_device *device,
                                         struct pvr_queue *queue,
                                         struct pvr_cmd_buffer *cmd_buffer,
                                         struct pvr_sub_cmd_gfx *sub_cmd)
{
   const pvr_dev_addr_t ds_addr = sub_cmd->job.ds.addr;

   u_foreach_bit (view_idx, sub_cmd->view_mask) {
      VkResult result;

      result = pvr_process_graphics_cmd_for_view(device,
                                                 queue,
                                                 cmd_buffer,
                                                 sub_cmd,
                                                 view_idx);
      sub_cmd->job.ds.addr = ds_addr;

      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_process_compute_cmd(struct pvr_device *device,
                                        struct pvr_queue *queue,
                                        struct pvr_sub_cmd_compute *sub_cmd)
{
   const struct pvr_winsys_waits waits =
      pvr_queue_job_waits(queue, PVR_JOB_TYPE_COMPUTE);
   struct vk_sync *sync;
   VkResult result;

   result = pvr_queue_sync_create(queue, &sync);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_arch_compute_job_submit(
      queue->compute_ctx,
      sub_cmd,
      &waits,
      sync);
   if (result != VK_SUCCESS) {
      pvr_queue_sync_release(queue, sync);
      return result;
   }

   pvr_update_job_syncs(device, queue, sync, PVR_JOB_TYPE_COMPUTE);

   return result;
}

static VkResult pvr_process_transfer_cmds(struct pvr_device *device,
                                          struct pvr_queue *queue,
                                          struct pvr_sub_cmd_transfer *sub_cmd)
{
   const struct pvr_winsys_waits waits =
      pvr_queue_job_waits(queue, PVR_JOB_TYPE_TRANSFER);
   struct vk_sync *sync;
   VkResult result;

   result = pvr_queue_sync_create(queue, &sync);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_arch_transfer_job_submit(
      queue->transfer_ctx,
      sub_cmd,
      &waits,
      sync);
   if (result != VK_SUCCESS) {
      pvr_queue_sync_release(queue, sync);
      return result;
   }

   pvr_update_job_syncs(device, queue, sync, PVR_JOB_TYPE_TRANSFER);

   return result;
}

static VkResult pvr_process_query_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_compute *sub_cmd)
{
   const struct pvr_winsys_waits waits =
      pvr_queue_job_waits(queue, PVR_JOB_TYPE_QUERY);
   struct vk_sync *sync;
   VkResult result;

   /* TODO: Currently we add barrier event sub commands to handle the sync
    * necessary for the different query types. Would we get any speed
    * up in processing the queue by doing that sync here without using event sub
    * commands?
    */

   result = pvr_queue_sync_create(queue, &sync);
   if (result != VK_SUCCESS)
      return result;

   result =
      pvr_arch_compute_job_submit(queue->query_ctx,
                                  sub_cmd,
                                  &waits,
                                  sync);
   if (result != VK_SUCCESS) {
      pvr_queue_sync_release(queue, sync);
      return result;
   }

   pvr_update_job_syncs(device, queue, sync, PVR_JOB_TYPE_QUERY);

   return result;
}

static VkResult
pvr_process_event_cmd_barrier(struct pvr_device *device,
                              struct pvr_queue *queue,
                              struct pvr_sub_cmd_event_barrier *sub_cmd)
{
   const uint32_t src_mask = sub_cmd->wait_for_stage_mask;
   const uint32_t dst_mask = sub_cmd->wait_at_stage_mask;

   assert(!(src_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));
   assert(!(dst_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));

   /* The next job of each destination stage also waits for the source
    * stages' latest work; syncs are resolved when that job is submitted.
    */
   u_foreach_bit (dst, dst_mask) {
      u_foreach_bit (src, src_mask) {
         VkResult result =
            pvr_queue_sync_set_add_set(queue,
                                       &queue->next_job_wait[dst],
                                       &queue->last_job_signal[src]);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}

static VkResult
pvr_process_event_cmd_set_or_reset(struct pvr_device *device,
                                   struct pvr_queue *queue,
                                   struct pvr_sub_cmd_event_set_reset *sub_cmd,
                                   const enum pvr_event_state new_event_state)
{
   struct vk_sync *syncs[PVR_QUEUE_GATHER_MAX];
   struct vk_sync *signal_sync;
   uint32_t sync_count;
   VkResult result;

   assert(!(sub_cmd->wait_for_stage_mask & ~PVR_PIPELINE_STAGE_ALL_BITS));

   sync_count = pvr_queue_sync_gather(queue->last_job_signal,
                                      sub_cmd->wait_for_stage_mask,
                                      syncs);

   /* The event outlives the queue's syncs, so it gets a sync of its own. */
   result = pvr_queue_sync_merge(queue, syncs, sync_count, &signal_sync);
   if (result != VK_SUCCESS)
      return result;

   if (sub_cmd->event->sync)
      vk_sync_destroy(&device->vk, sub_cmd->event->sync);

   sub_cmd->event->sync = signal_sync;
   sub_cmd->event->state = new_event_state;

   return VK_SUCCESS;
}

static inline VkResult
pvr_process_event_cmd_set(struct pvr_device *device,
                          struct pvr_queue *queue,
                          struct pvr_sub_cmd_event_set_reset *sub_cmd)
{
   return pvr_process_event_cmd_set_or_reset(device,
                                             queue,
                                             sub_cmd,
                                             PVR_EVENT_STATE_SET_BY_DEVICE);
}

static inline VkResult
pvr_process_event_cmd_reset(struct pvr_device *device,
                            struct pvr_queue *queue,
                            struct pvr_sub_cmd_event_set_reset *sub_cmd)
{
   return pvr_process_event_cmd_set_or_reset(device,
                                             queue,
                                             sub_cmd,
                                             PVR_EVENT_STATE_RESET_BY_DEVICE);
}

/**
 * \brief Process an event sub command of wait type.
 *
 * This sets up barrier syncobjs to create a dependency from the event syncobjs
 * onto the next job submissions.
 *
 * The barriers are setup by taking into consideration each event's dst stage
 * mask so this is in line with vkCmdWaitEvents2().
 *
 * \param[in] device                       Device to create the syncobjs on.
 * \param[in] sub_cmd                      Sub command to process.
 * \param[in,out] barriers                 Current barriers as input. Barriers
 *                                         for the next jobs as output.
 * \parma[in,out] per_cmd_buffer_syncobjs  Completion syncobjs for the command
 *                                         buffer being processed.
 */
static VkResult
pvr_process_event_cmd_wait(struct pvr_device *device,
                           struct pvr_queue *queue,
                           struct pvr_sub_cmd_event_wait *sub_cmd)
{
   struct vk_sync *snapshots[PVR_JOB_TYPE_MAX] = { NULL };
   uint32_t dst_mask = 0;
   VkResult result = VK_SUCCESS;

   STACK_ARRAY(struct vk_sync *, syncs, sub_cmd->count);
   if (!syncs)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < sub_cmd->count; i++)
      dst_mask |= sub_cmd->wait_at_stage_masks[i];

   u_foreach_bit (stage, dst_mask & BITFIELD_MASK(PVR_JOB_TYPE_MAX)) {
      uint32_t sync_count = 0;

      for (uint32_t i = 0; i < sub_cmd->count; i++) {
         /* An event only ever set by the host has nothing to wait on. */
         if (!sub_cmd->events[i]->sync)
            continue;

         if (sub_cmd->wait_at_stage_masks[i] & BITFIELD_BIT(stage))
            syncs[sync_count++] = sub_cmd->events[i]->sync;
      }

      if (!sync_count)
         continue;

      /* Stages waiting on the same events share one snapshot. */
      u_foreach_bit (prev, BITFIELD_MASK(stage) & dst_mask) {
         bool same = snapshots[prev] != NULL;

         for (uint32_t i = 0; same && i < sub_cmd->count; i++) {
            const uint32_t m = sub_cmd->wait_at_stage_masks[i];

            if (sub_cmd->events[i]->sync &&
                !(m & BITFIELD_BIT(stage)) != !(m & BITFIELD_BIT(prev))) {
               same = false;
            }
         }

         if (same) {
            snapshots[stage] = snapshots[prev];
            break;
         }
      }

      /* Events can be set again or destroyed: wait on their current fences. */
      if (!snapshots[stage]) {
         result = pvr_queue_sync_merge(queue,
                                       syncs,
                                       sync_count,
                                       &snapshots[stage]);
         if (result != VK_SUCCESS)
            break;
      }

      result = pvr_queue_sync_set_add(queue,
                                      &queue->next_job_wait[stage],
                                      snapshots[stage],
                                      0);
      if (result != VK_SUCCESS)
         break;
   }

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      bool first = true;

      for (uint32_t j = 0; j < i; j++) {
         if (snapshots[j] == snapshots[i])
            first = false;
      }

      if (first)
         pvr_queue_sync_release(queue, snapshots[i]);
   }

   STACK_ARRAY_FINISH(syncs);

   return result;
}

static VkResult pvr_process_event_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_event *sub_cmd)
{
   switch (sub_cmd->type) {
   case PVR_EVENT_TYPE_SET:
      return pvr_process_event_cmd_set(device, queue, &sub_cmd->set_reset);
   case PVR_EVENT_TYPE_RESET:
      return pvr_process_event_cmd_reset(device, queue, &sub_cmd->set_reset);
   case PVR_EVENT_TYPE_WAIT:
      return pvr_process_event_cmd_wait(device, queue, &sub_cmd->wait);
   case PVR_EVENT_TYPE_BARRIER:
      return pvr_process_event_cmd_barrier(device, queue, &sub_cmd->barrier);
   default:
      UNREACHABLE("Invalid event sub-command type.");
   };
}

/* A scene a failed submit left open: drop its dataset, start a new one. */
static void pvr_sub_cmd_gfx_start_scene(struct pvr_sub_cmd_gfx *sub_cmd)
{
   struct pvr_rt_dataset **rt_datasets = sub_cmd->job.view_state.rt_datasets;

   if (!rt_datasets)
      return;

   u_foreach_bit (view_idx, sub_cmd->view_mask) {
      struct pvr_rt_dataset *d = rt_datasets[view_idx];

      if (d && d->need_frag) {
         pvr_rt_dataset_pool_poison(d);
         d->need_frag = false;
      }
   }
}

struct pvr_suspended_data {
   struct pvr_rt_dataset **rts;
   bool frag_uses_atomic_ops;
   bool disable_compute_overlap;
   bool get_vis_results;
   const struct pvr_query_pool *query_pool;
   pvr_dev_addr_t scissor_table_addr;
   pvr_dev_addr_t depth_bias_table_addr;
};

static VkResult pvr_process_cmd_buffer(struct pvr_device *device,
                                       struct pvr_queue *queue,
                                       struct pvr_cmd_buffer *cmd_buffer,
                                       struct pvr_suspended_data *suspended_data)
{
   VkResult result;

   list_for_each_entry_safe (struct pvr_sub_cmd,
                             sub_cmd,
                             &cmd_buffer->sub_cmds,
                             link) {
      if (PVR_IS_DEBUG_SET(SERIAL) && sub_cmd->type != PVR_SUB_CMD_TYPE_EVENT) {
         struct pvr_sub_cmd_event_barrier barrier = {
            .wait_for_stage_mask = PVR_PIPELINE_STAGE_ALL_BITS,
            .wait_at_stage_mask = PVR_PIPELINE_STAGE_ALL_BITS,
         };

         result = pvr_process_event_cmd_barrier(device, queue, &barrier);
         if (result != VK_SUCCESS)
            break;
      }

      switch (sub_cmd->type) {
      case PVR_SUB_CMD_TYPE_GRAPHICS: {
         /* If the fragment job utilizes queries, for data integrity
          * it needs to wait for the query to be processed.
          */
         if (sub_cmd->gfx.has_query) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_QUERY_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         if (sub_cmd->gfx.wait_on_previous_transfer) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         /* Only a resume or a suspended render's next part continues a
          * scene.
          */
         if (!sub_cmd->is_resume && !suspended_data->rts)
            pvr_sub_cmd_gfx_start_scene(&sub_cmd->gfx);

         if (sub_cmd->is_resume) {
            sub_cmd->gfx.job.view_state.rt_datasets = suspended_data->rts;
            sub_cmd->gfx.job.frag_uses_atomic_ops |=
               suspended_data->frag_uses_atomic_ops;
            sub_cmd->gfx.job.disable_compute_overlap |=
               suspended_data->disable_compute_overlap;
            sub_cmd->gfx.job.get_vis_results |= suspended_data->get_vis_results;

            /* The last part's fragment job rasterizes the earlier parts'
             * primitives too: a part with no table keeps theirs.
             */
            if (!sub_cmd->gfx.job.scissor_table_addr.addr) {
               sub_cmd->gfx.job.scissor_table_addr =
                  suspended_data->scissor_table_addr;
            }
            if (!sub_cmd->gfx.job.depth_bias_table_addr.addr) {
               sub_cmd->gfx.job.depth_bias_table_addr =
                  suspended_data->depth_bias_table_addr;
            }

            if (!sub_cmd->gfx.query_pool) {
               sub_cmd->gfx.query_pool = suspended_data->query_pool;
            } else if (suspended_data->query_pool &&
                       sub_cmd->gfx.query_pool != suspended_data->query_pool) {
               pvr_finishme(
                  "Emit a barrier between suspending and resuming jobs with different query pools");
            }
         }

         if (sub_cmd->is_suspend) {
            suspended_data->rts = sub_cmd->gfx.job.view_state.rt_datasets;
            suspended_data->frag_uses_atomic_ops =
               sub_cmd->gfx.job.frag_uses_atomic_ops;
            suspended_data->disable_compute_overlap =
               sub_cmd->gfx.job.disable_compute_overlap;
            suspended_data->get_vis_results = sub_cmd->gfx.job.get_vis_results;
            suspended_data->query_pool = sub_cmd->gfx.query_pool;
            suspended_data->scissor_table_addr =
               sub_cmd->gfx.job.scissor_table_addr;
            suspended_data->depth_bias_table_addr =
               sub_cmd->gfx.job.depth_bias_table_addr;
         } else {
            suspended_data->rts = NULL;
            suspended_data->frag_uses_atomic_ops = false;
            suspended_data->disable_compute_overlap = false;
            suspended_data->get_vis_results = false;
            suspended_data->query_pool = NULL;
            suspended_data->scissor_table_addr = PVR_DEV_ADDR_INVALID;
            suspended_data->depth_bias_table_addr = PVR_DEV_ADDR_INVALID;
         }

         assert(sub_cmd->gfx.job.view_state.rt_datasets);
         result =
            pvr_process_graphics_cmd(device, queue, cmd_buffer, &sub_cmd->gfx);
         break;
      }

      case PVR_SUB_CMD_TYPE_COMPUTE:
         result = pvr_process_compute_cmd(device, queue, &sub_cmd->compute);
         break;

      case PVR_SUB_CMD_TYPE_TRANSFER: {
         const bool serialize_with_frag = sub_cmd->transfer.serialize_with_frag;

         if (serialize_with_frag) {
            /* Render work: after the last render and what the next waits on. */
            struct pvr_queue_sync_set *const wait =
               &queue->next_job_wait[PVR_JOB_TYPE_TRANSFER];

            result = pvr_queue_sync_set_add_set(
               queue,
               wait,
               &queue->last_job_signal[PVR_JOB_TYPE_FRAG]);
            if (result != VK_SUCCESS)
               break;

            result = pvr_queue_sync_set_add_set(
               queue,
               wait,
               &queue->next_job_wait[PVR_JOB_TYPE_FRAG]);
            if (result != VK_SUCCESS)
               break;
         }

         result = pvr_process_transfer_cmds(device, queue, &sub_cmd->transfer);

         if (serialize_with_frag) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            if (result != VK_SUCCESS)
               break;

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;

            /* Fragment-stage waits must cover this transfer too. */
            result = pvr_queue_sync_set_add_set(
               queue,
               &queue->last_job_signal[PVR_JOB_TYPE_FRAG],
               &queue->last_job_signal[PVR_JOB_TYPE_TRANSFER]);
         }

         break;
      }

      case PVR_SUB_CMD_TYPE_QUERY:
         result = pvr_process_query_cmd(device, queue, &sub_cmd->compute);
         break;

      case PVR_SUB_CMD_TYPE_EVENT:
         result = pvr_process_event_cmd(device, queue, &sub_cmd->event);
         break;

      default:
         mesa_loge("Unsupported sub-command type %d", sub_cmd->type);
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      if (result != VK_SUCCESS)
         return result;

      p_atomic_inc(&device->global_cmd_buffer_submit_count);
   }

   return VK_SUCCESS;
}

static VkResult pvr_clear_last_submits_syncs(struct pvr_queue *queue)
{
   struct vk_sync_wait waits[2 * PVR_QUEUE_GATHER_MAX];
   struct vk_sync *syncs[PVR_QUEUE_GATHER_MAX];
   uint32_t wait_count = 0;
   VkResult result;

   for (uint32_t s = 0; s < 2; s++) {
      const uint32_t count =
         pvr_queue_sync_gather(s ? queue->last_job_signal
                                 : queue->next_job_wait,
                               BITFIELD_MASK(PVR_JOB_TYPE_MAX),
                               syncs);

      for (uint32_t i = 0; i < count; i++) {
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = syncs[i],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }
   }

   result = vk_sync_wait_many(&queue->device->vk,
                              wait_count,
                              waits,
                              VK_SYNC_WAIT_COMPLETE,
                              UINT64_MAX);

   if (result != VK_SUCCESS)
      return vk_error(queue, result);

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      pvr_queue_sync_set_reset(queue, &queue->next_job_wait[i], NULL, 0);
      pvr_queue_sync_set_reset(queue, &queue->last_job_signal[i], NULL, 0);
   }

   return VK_SUCCESS;
}

/* The job types a signal waits for. Query jobs are internal, so user syncs
 * never name them as a source stage, but they always count.
 */
static uint32_t pvr_queue_signal_job_mask(const struct vk_sync_signal *signal)
{
   return (pvr_stage_mask_src(signal->stage_mask) |
           BITFIELD_BIT(PVR_JOB_TYPE_QUERY)) &
          BITFIELD_MASK(PVR_JOB_TYPE_MAX);
}

static VkResult pvr_process_queue_signals(struct pvr_queue *queue,
                                          struct vk_sync_signal *signals,
                                          uint32_t signal_count)
{
   struct vk_sync_wait signal_waits[PVR_QUEUE_GATHER_MAX];
   struct vk_sync *syncs[PVR_QUEUE_GATHER_MAX];
   struct pvr_device *device = queue->device;
   VkResult result;

   for (uint32_t signal_idx = 0; signal_idx < signal_count; signal_idx++) {
      const uint32_t job_mask =
         pvr_queue_signal_job_mask(&signals[signal_idx]);
      uint32_t group_count = 0;
      uint32_t sync_count;
      bool done = false;

      for (uint32_t i = 0; i < signal_count; i++) {
         if (pvr_queue_signal_job_mask(&signals[i]) != job_mask)
            continue;

         if (i < signal_idx)
            done = true;
         else
            group_count++;
      }

      /* Signalled along with an earlier signal of the same stages. */
      if (done)
         continue;

      sync_count =
         pvr_queue_sync_gather(queue->last_job_signal, job_mask, syncs);

      if (group_count == 1) {
         for (uint32_t i = 0; i < sync_count; i++) {
            signal_waits[i] = (struct vk_sync_wait){
               .sync = syncs[i],
               .stage_mask = ~(VkPipelineStageFlags2)0,
               .wait_value = 0,
            };
         }

         result = device->ws->ops->null_job_submit(device->ws,
                                                   signal_waits,
                                                   sync_count,
                                                   &signals[signal_idx]);
         if (result != VK_SUCCESS)
            return result;

         continue;
      }

      /* Merge once, then copy the result into every signal of the group. */
      struct vk_sync *merged = sync_count == 1 ? syncs[0] : NULL;

      if (!merged) {
         result = pvr_queue_sync_merge(queue, syncs, sync_count, &merged);
         if (result != VK_SUCCESS)
            return result;
      }

      signal_waits[0] = (struct vk_sync_wait){
         .sync = merged,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };

      result = VK_SUCCESS;
      for (uint32_t i = signal_idx; i < signal_count; i++) {
         if (pvr_queue_signal_job_mask(&signals[i]) != job_mask)
            continue;

         result = device->ws->ops->null_job_submit(device->ws,
                                                   signal_waits,
                                                   1,
                                                   &signals[i]);
         if (result != VK_SUCCESS)
            break;
      }

      if (sync_count != 1)
         pvr_queue_sync_release(queue, merged);

      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_process_queue_waits(struct pvr_queue *queue,
                                        struct vk_sync_wait *waits,
                                        uint32_t wait_count)
{
   struct vk_sync *snapshots[PVR_JOB_TYPE_MAX] = { NULL };
   struct pvr_device *device = queue->device;
   VkResult result = VK_SUCCESS;

   STACK_ARRAY(struct vk_sync_wait, stage_waits, wait_count);
   if (!stage_waits)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      uint32_t stage_wait_count = 0;

      for (uint32_t wait_idx = 0; wait_idx < wait_count; wait_idx++) {
         if (!(pvr_stage_mask_dst(waits[wait_idx].stage_mask) &
               BITFIELD_BIT(i))) {
            continue;
         }

         stage_waits[stage_wait_count++] = (struct vk_sync_wait){
            .sync = waits[wait_idx].sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = waits[wait_idx].wait_value,
         };
      }

      if (!stage_wait_count)
         continue;

      /* Stages waiting on the same semaphores share one snapshot. */
      for (uint32_t prev = 0; prev < i && !snapshots[i]; prev++) {
         bool same = snapshots[prev] != NULL;

         for (uint32_t w = 0; same && w < wait_count; w++) {
            const uint32_t m = pvr_stage_mask_dst(waits[w].stage_mask);

            if (!(m & BITFIELD_BIT(i)) != !(m & BITFIELD_BIT(prev)))
               same = false;
         }

         if (same)
            snapshots[i] = snapshots[prev];
      }

      /* The semaphores' payloads can change once the submit returns. */
      if (!snapshots[i]) {
         struct vk_sync_signal signal;

         result = pvr_queue_sync_create(queue, &snapshots[i]);
         if (result != VK_SUCCESS)
            break;

         signal = (struct vk_sync_signal){
            .sync = snapshots[i],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .signal_value = 0,
         };

         result = device->ws->ops->null_job_submit(device->ws,
                                                   stage_waits,
                                                   stage_wait_count,
                                                   &signal);
         if (result != VK_SUCCESS)
            break;
      }

      result = pvr_queue_sync_set_add(queue,
                                      &queue->next_job_wait[i],
                                      snapshots[i],
                                      0);
      if (result != VK_SUCCESS)
         break;
   }

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      bool first = true;

      for (uint32_t j = 0; j < i; j++) {
         if (snapshots[j] == snapshots[i])
            first = false;
      }

      if (first)
         pvr_queue_sync_release(queue, snapshots[i]);
   }

   STACK_ARRAY_FINISH(stage_waits);

   return result;
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit)
{
   struct pvr_queue *driver_queue = container_of(queue, struct pvr_queue, vk);
   struct pvr_device *device = driver_queue->device;
   VkResult result;

   /* The syncs left by the previous submit stay as dependencies of this
    * one's jobs; waiting for them here stalls the CPU on the GPU per submit.
    */
   if (device->cache_disable & 32) {
      result = pvr_clear_last_submits_syncs(driver_queue);
      if (result != VK_SUCCESS)
         return result;
   } else if (driver_queue->submit_depth) {
      /* Full: every slot holds a submit that may still be running. */
      if (driver_queue->submit_done_sync[driver_queue->submit_depth - 1]) {
         result = pvr_queue_throttle(driver_queue);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   /* Binds run on the CPU once their waits complete; their signals then
    * cover all earlier work, as a bind batch names no stages.
    */
   if (vk_queue_submit_has_bind(submit)) {
      result = vk_sync_wait_many(&device->vk,
                                 submit->wait_count,
                                 submit->waits,
                                 VK_SYNC_WAIT_COMPLETE,
                                 UINT64_MAX);
      if (result != VK_SUCCESS)
         return vk_error(queue, result);

      result = pvr_sparse_queue_submit(device, submit);
      if (result != VK_SUCCESS)
         return result;

      for (uint32_t i = 0; i < submit->signal_count; i++)
         submit->signals[i].stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

      return pvr_process_queue_signals(driver_queue,
                                       submit->signals,
                                       submit->signal_count);
   }

   if (submit->wait_count) {
      result = pvr_process_queue_waits(driver_queue,
                                       submit->waits,
                                       submit->wait_count);
      if (result != VK_SUCCESS)
         return result;
   }

   struct pvr_suspended_data suspended_data = {0};

   /* Queues share datasets' scene state; submits must not interleave. */
   result = VK_SUCCESS;
   simple_mtx_lock(&device->rt_submit_mtx);
   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      result = pvr_process_cmd_buffer(
         device,
         driver_queue,
         container_of(submit->command_buffers[i], struct pvr_cmd_buffer, vk),
         &suspended_data);
      if (result != VK_SUCCESS)
         break;
   }
   simple_mtx_unlock(&device->rt_submit_mtx);
   if (result != VK_SUCCESS)
      return result;

   assert(suspended_data.rts == NULL && "suspended graphics job never resumed");

   result = pvr_process_queue_signals(driver_queue,
                                      submit->signals,
                                      submit->signal_count);
   if (result != VK_SUCCESS)
      return result;

   if (!(device->cache_disable & 32) && driver_queue->submit_depth)
      return pvr_queue_record_submit_done(driver_queue);

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(QueueBindSparse)(VkQueue _queue,
                                       uint32_t bindInfoCount,
                                       const VkBindSparseInfo *pBindInfo,
                                       VkFence fence)
{
   return vk_common_QueueBindSparse(_queue, bindInfoCount, pBindInfo, fence);
}
