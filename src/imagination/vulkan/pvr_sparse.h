/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_SPARSE_H
#define PVR_SPARSE_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "util/rb_tree.h"
#include "util/simple_mtx.h"

struct pvr_device;
struct pvr_physical_device;
struct pvr_winsys_bo;
struct pvr_winsys_vma;
struct vk_queue_submit;

/* A sparse resource's device address range. Each node mirrors one kernel
 * mapping, which an unbind must remove whole.
 */
struct pvr_sparse {
   struct pvr_winsys_vma *vma;
   /* Bytes the application binds; any padding after it stays on the dummy. */
   uint64_t size;
   /* Unbound pages read the dummy rather than fault. */
   bool residency;

   simple_mtx_t mtx;
   struct rb_tree binds;
};

bool pvr_sparse_supported(const struct pvr_physical_device *pdevice);

VkResult pvr_sparse_create(struct pvr_device *device,
                           uint64_t size,
                           uint64_t pad,
                           bool residency,
                           uint64_t addr,
                           struct pvr_sparse **const sparse_out);
void pvr_sparse_destroy(struct pvr_device *device, struct pvr_sparse *sparse);

VkResult pvr_sparse_queue_submit(struct pvr_device *device,
                                 struct vk_queue_submit *submit);

void pvr_sparse_device_init(struct pvr_device *device);
void pvr_sparse_device_finish(struct pvr_device *device);

#endif /* PVR_SPARSE_H */
