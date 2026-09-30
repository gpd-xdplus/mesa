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

#ifndef PVR_QUEUE_H
#define PVR_QUEUE_H

#include "pvr_macros.h"
#include "vk_queue.h"

#include "pvr_common.h"
#include "pvr_winsys.h"

struct vk_sync;

struct pvr_device;
struct pvr_render_ctx;
struct pvr_compute_ctx;
struct pvr_transfer_ctx;

#define PVR_QUEUE_MAX_SUBMIT_DEPTH 4
#define PVR_QUEUE_SYNC_POOL_SIZE 32

/* Syncs that together stand for one dependency. A sync can be in several
 * sets and is destroyed when the last one drops it.
 */
struct pvr_queue_sync_set {
   struct vk_sync *syncs[PVR_WINSYS_JOB_MAX_WAITS];
   /* Job signals: submit order << 3 | job type. 0 for any other sync. */
   uint64_t tags[PVR_WINSYS_JOB_MAX_WAITS];
   uint32_t count;
};

struct pvr_queue {
   struct vk_queue vk;

   struct pvr_device *device;

   struct pvr_render_ctx *gfx_ctx;
   struct pvr_compute_ctx *compute_ctx;
   struct pvr_compute_ctx *query_ctx;
   struct pvr_transfer_ctx *transfer_ctx;

   /* Completion of each job type's latest work. */
   struct pvr_queue_sync_set last_job_signal[PVR_JOB_TYPE_MAX];
   /* What the next job of each type waits for. */
   struct pvr_queue_sync_set next_job_wait[PVR_JOB_TYPE_MAX];
   uint64_t job_seq;

   /* Completion of the most recent submits, oldest first. A submit waits
    * for the oldest, which bounds how far the CPU runs ahead of the GPU.
    */
   struct vk_sync *submit_done_sync[PVR_QUEUE_MAX_SUBMIT_DEPTH];
   uint32_t submit_depth;

   /* Released syncs, reused before creating new ones. */
   struct vk_sync *sync_pool[PVR_QUEUE_SYNC_POOL_SIZE];
   uint32_t sync_pool_count;
};

VK_DEFINE_HANDLE_CASTS(pvr_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

#ifdef PVR_PER_ARCH
VkResult PVR_PER_ARCH(queues_create)(struct pvr_device *device,
                                     const VkDeviceCreateInfo *pCreateInfo);
#   define pvr_arch_queues_create PVR_PER_ARCH(queues_create)

void PVR_PER_ARCH(queues_destroy)(struct pvr_device *device);
#   define pvr_arch_queues_destroy PVR_PER_ARCH(queues_destroy)

#endif /* PVR_PER_ARCH */

#endif /* PVR_QUEUE_H */
