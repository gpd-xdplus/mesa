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

#ifndef PVR_DRM_JOB_COMMON_H
#define PVR_DRM_JOB_COMMON_H

#include "drm-uapi/pvr_drm.h"
#include "pvr_winsys.h"
#include "util/macros.h"
#include "vk_drm_syncobj.h"
#include "vk_sync.h"

static enum drm_pvr_ctx_priority
pvr_drm_from_winsys_priority(enum pvr_winsys_ctx_priority priority)
{
   switch (priority) {
   case PVR_WINSYS_CTX_PRIORITY_HIGH:
      return DRM_PVR_CTX_PRIORITY_HIGH;
   case PVR_WINSYS_CTX_PRIORITY_MEDIUM:
      return DRM_PVR_CTX_PRIORITY_NORMAL;
   case PVR_WINSYS_CTX_PRIORITY_LOW:
      return DRM_PVR_CTX_PRIORITY_LOW;
   default:
      UNREACHABLE("Invalid winsys context priority.");
   }
}

/* Appends a wait op per sync; returns the new op count. */
static inline uint32_t pvr_drm_add_wait_ops(struct drm_pvr_sync_op *ops,
                                            uint32_t op_count,
                                            const struct pvr_winsys_waits *waits)
{
   assert(waits->count <= PVR_WINSYS_JOB_MAX_WAITS);

   for (uint32_t i = 0; i < waits->count; i++) {
      assert(!(waits->syncs[i]->flags & VK_SYNC_IS_TIMELINE));
      ops[op_count++] = (struct drm_pvr_sync_op){
         .handle = vk_sync_as_drm_syncobj(waits->syncs[i])->syncobj,
         .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
                  DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ,
         .value = 0,
      };
   }

   return op_count;
}

#endif /* PVR_DRM_JOB_COMMON_H */
