/*
 * Copyright © 2023 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_rt_dataset.h"

#include "pvr_device.h"
#include "pvr_free_list.h"

static void pvr_rt_rgn_headers_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->rt_datas); i++)
      rt_dataset->rt_datas[i].rgn_headers_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->rgn_headers_bo);
   rt_dataset->rgn_headers_bo = NULL;
}

void pvr_rt_mlist_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->rt_datas); i++)
      rt_dataset->rt_datas[i].mlist_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->mlist_bo);
   rt_dataset->mlist_bo = NULL;
}

void pvr_rt_mta_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   if (rt_dataset->mta_bo == NULL)
      return;

   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->rt_datas); i++)
      rt_dataset->rt_datas[i].mta_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->mta_bo);
   rt_dataset->mta_bo = NULL;
}

void pvr_rt_datas_fini(struct pvr_rt_dataset *rt_dataset)
{
   pvr_rt_rgn_headers_data_fini(rt_dataset);
   pvr_rt_mlist_data_fini(rt_dataset);
   pvr_rt_mta_data_fini(rt_dataset);
}

void pvr_rt_tpc_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   pvr_bo_free(rt_dataset->device, rt_dataset->tpc_bo);
   rt_dataset->tpc_bo = NULL;
}

void pvr_rt_vheap_rtc_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   rt_dataset->rtc_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->vheap_rtc_bo);
   rt_dataset->vheap_rtc_bo = NULL;
}

void pvr_render_target_dataset_destroy(struct pvr_rt_dataset *rt_dataset)
{
   struct pvr_device *device = rt_dataset->device;

   device->ws->ops->render_target_dataset_destroy(rt_dataset->ws_rt_dataset);

   pvr_rt_datas_fini(rt_dataset);
   pvr_rt_tpc_data_fini(rt_dataset);
   pvr_rt_vheap_rtc_data_fini(rt_dataset);

   pvr_free_list_destroy(rt_dataset->local_free_list);

   vk_free(&device->vk.alloc, rt_dataset);
}

struct pvr_rt_dataset *pvr_rt_dataset_pool_get(struct pvr_device *device,
                                               uint32_t width,
                                               uint32_t height,
                                               uint32_t samples,
                                               uint32_t layers)
{
   struct pvr_rt_dataset *rt_dataset = NULL;

   if (device->cache_disable & 1)
      return NULL;

   simple_mtx_lock(&device->rt_pool_mtx);
   for (uint32_t i = 0; i < PVR_RT_DATASET_POOL_SIZE; i++) {
      struct pvr_rt_dataset *entry = device->rt_pool[i];

      if (!entry || entry->width != width || entry->height != height ||
          entry->samples != samples || entry->layers != layers)
         continue;

      rt_dataset = entry;
      device->rt_pool[i] = NULL;
      break;
   }
   simple_mtx_unlock(&device->rt_pool_mtx);

   return rt_dataset;
}

void pvr_rt_dataset_pool_put(struct pvr_rt_dataset *rt_dataset)
{
   struct pvr_device *device = rt_dataset->device;
   struct pvr_rt_dataset *evicted;

   if (device->cache_disable & 1) {
      pvr_render_target_dataset_destroy(rt_dataset);
      return;
   }

   /* Slot 0 is the oldest entry; a full pool drops it. */
   simple_mtx_lock(&device->rt_pool_mtx);
   evicted = device->rt_pool[0];
   for (uint32_t i = 0; i < PVR_RT_DATASET_POOL_SIZE; i++) {
      if (device->rt_pool[i])
         continue;

      device->rt_pool[i] = rt_dataset;
      evicted = NULL;
      break;
   }

   if (evicted) {
      memmove(&device->rt_pool[0],
              &device->rt_pool[1],
              sizeof(device->rt_pool[0]) * (PVR_RT_DATASET_POOL_SIZE - 1));
      device->rt_pool[PVR_RT_DATASET_POOL_SIZE - 1] = rt_dataset;
   }
   simple_mtx_unlock(&device->rt_pool_mtx);

   if (evicted)
      pvr_render_target_dataset_destroy(evicted);
}

void pvr_rt_dataset_pool_finish(struct pvr_device *device)
{
   for (uint32_t i = 0; i < PVR_RT_DATASET_POOL_SIZE; i++) {
      if (device->rt_pool[i])
         pvr_render_target_dataset_destroy(device->rt_pool[i]);

      device->rt_pool[i] = NULL;
   }

   simple_mtx_destroy(&device->rt_pool_mtx);
}
