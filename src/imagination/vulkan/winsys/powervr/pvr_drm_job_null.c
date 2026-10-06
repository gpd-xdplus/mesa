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

#include <stddef.h>
#include <stdint.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_drm.h"
#include "pvr_drm_job_null.h"
#include "pvr_winsys.h"
#include "util/libsync.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include "vk_sync.h"
#include "vk_util.h"

VkResult pvr_drm_winsys_null_job_submit(struct pvr_winsys *ws,
                                        struct vk_sync_wait *waits,
                                        uint32_t wait_count,
                                        struct vk_sync_signal *signal_sync)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   uint32_t tmp_syncobj;
   VkResult result;
   int ret;

   if (wait_count == 1) {
      struct vk_sync *src_sync = waits[0].sync;
      struct vk_sync *dst_sync = signal_sync->sync;

      ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                               vk_sync_as_drm_syncobj(dst_sync)->syncobj,
                               signal_sync->signal_value,
                               vk_sync_as_drm_syncobj(src_sync)->syncobj,
                               waits[0].wait_value,
                               0);
      if (ret) {
         return vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to submit transfer syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
      }

      return VK_SUCCESS;
   }

   /* Nothing to wait for: signal in place. */
   if (wait_count == 0) {
      struct vk_sync *dst_sync = signal_sync->sync;
      uint32_t handle = vk_sync_as_drm_syncobj(dst_sync)->syncobj;
      uint64_t point = signal_sync->signal_value;

      if (dst_sync->flags & VK_SYNC_IS_TIMELINE)
         ret = drmSyncobjTimelineSignal(drm_ws->base.render_fd,
                                        &handle,
                                        &point,
                                        1);
      else
         ret = drmSyncobjSignal(drm_ws->base.render_fd, &handle, 1);

      if (ret) {
         return vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to signal syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
      }

      return VK_SUCCESS;
   }

   /* Merge the waits as sync files, not on a timeline: a signalled chain
    * reports only its last point's time, so a sync file exported from it
    * could say the work finished before it did.
    */
   simple_mtx_lock(&drm_ws->null_job_mtx);

   if (!drm_ws->null_job_syncobj) {
      ret = drmSyncobjCreate(drm_ws->base.render_fd,
                             0,
                             &drm_ws->null_job_syncobj);
   } else {
      ret = drmSyncobjReset(drm_ws->base.render_fd,
                            &drm_ws->null_job_syncobj,
                            1);
   }
   if (ret) {
      result = vk_errorf(NULL,
                         VK_ERROR_OUT_OF_DEVICE_MEMORY,
                         "Failed to set up temporary syncobj. Errno: %d - %s.",
                         errno,
                         strerror(errno));
      goto out_unlock;
   }

   tmp_syncobj = drm_ws->null_job_syncobj;

   int merged_fd = -1;
   for (uint32_t i = 0; i < wait_count; i++) {
      struct vk_sync *src_sync = waits[i].sync;
      int fd = -1;

      if (!src_sync)
         continue;

      ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                               tmp_syncobj,
                               0,
                               vk_sync_as_drm_syncobj(src_sync)->syncobj,
                               waits[i].wait_value,
                               0);
      if (!ret)
         ret = drmSyncobjExportSyncFile(drm_ws->base.render_fd, tmp_syncobj, &fd);
      if (!ret && merged_fd >= 0) {
         int both = sync_merge("pvr null job", merged_fd, fd);
         close(fd);
         close(merged_fd);
         merged_fd = both;
         if (both < 0)
            ret = -1;
      } else if (!ret) {
         merged_fd = fd;
      }
      if (ret) {
         if (merged_fd >= 0)
            close(merged_fd);
         result =
            vk_errorf(NULL,
                      VK_ERROR_OUT_OF_DEVICE_MEMORY,
                      "Failed to merge null job waits. Errno: %d - %s.",
                      errno,
                      strerror(errno));
         goto out_unlock;
      }
   }

   if (merged_fd >= 0) {
      ret = drmSyncobjImportSyncFile(drm_ws->base.render_fd, tmp_syncobj, merged_fd);
      close(merged_fd);
      if (ret) {
         result = vk_errorf(NULL,
                            VK_ERROR_OUT_OF_DEVICE_MEMORY,
                            "Failed to import merged waits. Errno: %d - %s.",
                            errno,
                            strerror(errno));
         goto out_unlock;
      }
   }

   ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                            vk_sync_as_drm_syncobj(signal_sync->sync)->syncobj,
                            signal_sync->signal_value,
                            tmp_syncobj,
                            0,
                            0);
   if (ret) {
      result = vk_errorf(NULL,
                         VK_ERROR_OUT_OF_DEVICE_MEMORY,
                         "Syncobj transfer failed. Errno: %d - %s.",
                         errno,
                         strerror(errno));
   } else {
      result = VK_SUCCESS;
   }

out_unlock:
   simple_mtx_unlock(&drm_ws->null_job_mtx);
   return result;
}
