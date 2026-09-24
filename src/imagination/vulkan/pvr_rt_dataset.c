/*
 * Copyright © 2023 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_rt_dataset.h"

#include "pvr_device.h"
#include "pvr_free_list.h"
#include "util/log.h"
#include "util/u_dynarray.h"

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

static inline bool pvr_rt_dataset_matches(const struct pvr_rt_dataset *d,
                                          uint32_t width,
                                          uint32_t height,
                                          uint32_t samples,
                                          uint32_t layers)
{
   return d->width == width && d->height == height && d->samples == samples &&
          d->layers == layers;
}

/* rt_pool_mtx held. */
static bool pvr_rt_pool_insert(struct pvr_device *device,
                               struct pvr_rt_dataset *d)
{
   struct pvr_rt_dataset **slot =
      util_dynarray_grow(&device->rt_pool, struct pvr_rt_dataset *, 1);
   uint32_t count;

   if (!slot)
      return false;

   *slot = d;
   d->in_pool = true;

   count = util_dynarray_num_elements(&device->rt_pool, struct pvr_rt_dataset *);
   if (count >= device->rt_pool_warn) {
      mesa_logw("pvr: %u RT datasets pooled", count);
      device->rt_pool_warn *= 2;
   }

   return true;
}

/* rt_pool_mtx held. */
static void pvr_rt_pool_remove(struct pvr_device *device,
                               struct pvr_rt_dataset *d)
{
   struct pvr_rt_dataset **e = util_dynarray_begin(&device->rt_pool);
   const uint32_t n =
      util_dynarray_num_elements(&device->rt_pool, struct pvr_rt_dataset *);

   for (uint32_t i = 0; i < n; i++) {
      if (e[i] != d)
         continue;

      e[i] = e[n - 1];
      device->rt_pool.size -= sizeof(e[0]);
      d->in_pool = false;
      return;
   }

   assert(!"RT dataset not pooled");
}

/* rt_pool_mtx held. Parks an unreferenced dataset; returns one to destroy. */
static struct pvr_rt_dataset *pvr_rt_pool_make_idle(struct pvr_device *device,
                                                    struct pvr_rt_dataset *d)
{
   struct pvr_rt_dataset *lru = NULL;

   /* A scene left open by a failed submit is never reused. */
   if (d->poisoned || d->need_frag) {
      if (d->in_pool)
         pvr_rt_pool_remove(device, d);
      return d;
   }

   if (!d->in_pool && !pvr_rt_pool_insert(device, d))
      return d;

   d->pool_stamp = ++device->rt_pool_stamp;
   if (++device->rt_pool_idle <= PVR_RT_DATASET_POOL_SIZE)
      return NULL;

   util_dynarray_foreach (&device->rt_pool, struct pvr_rt_dataset *, e) {
      if (!(*e)->pool_refs && (!lru || (*e)->pool_stamp < lru->pool_stamp))
         lru = *e;
   }

   pvr_rt_pool_remove(device, lru);
   device->rt_pool_idle--;

   return lru;
}

/* An idle dataset for exclusive use (framebuffers, multi-queue devices). */
struct pvr_rt_dataset *pvr_rt_dataset_pool_get(struct pvr_device *device,
                                               uint32_t width,
                                               uint32_t height,
                                               uint32_t samples,
                                               uint32_t layers)
{
   struct pvr_rt_dataset *d = NULL;

   if (device->cache_disable & 1)
      return NULL;

   simple_mtx_lock(&device->rt_pool_mtx);
   util_dynarray_foreach (&device->rt_pool, struct pvr_rt_dataset *, e) {
      if (!(*e)->pool_refs &&
          pvr_rt_dataset_matches(*e, width, height, samples, layers)) {
         d = *e;
         break;
      }
   }

   if (d) {
      pvr_rt_pool_remove(device, d);
      device->rt_pool_idle--;
      assert(!d->need_frag);
   }
   simple_mtx_unlock(&device->rt_pool_mtx);

   return d;
}

/* A referenced dataset of this size for a dynamic render, or NULL: then
 * create one and pool_add() it. force shares a busy one below the ways.
 */
struct pvr_rt_dataset *pvr_rt_dataset_pool_share(struct pvr_device *device,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 uint32_t samples,
                                                 uint32_t layers,
                                                 uint32_t view,
                                                 bool force)
{
   struct pvr_rt_dataset *idle = NULL;
   struct pvr_rt_dataset *shared = NULL;
   uint32_t shared_count = 0;

   if (device->cache_disable & 1)
      return NULL;

   simple_mtx_lock(&device->rt_pool_mtx);
   util_dynarray_foreach (&device->rt_pool, struct pvr_rt_dataset *, e) {
      struct pvr_rt_dataset *d = *e;

      if (d->poisoned ||
          !pvr_rt_dataset_matches(d, width, height, samples, layers)) {
         continue;
      }

      if (!d->pool_refs) {
         idle = d;
      } else if (d->pool_view == view) {
         shared_count++;
         if (!shared || d->pool_stamp < shared->pool_stamp)
            shared = d;
      }
   }

   if (shared_count < device->rt_pool_ways) {
      if (idle) {
         device->rt_pool_idle--;
         idle->pool_view = view;
         shared = idle;
      } else if (!force) {
         shared = NULL;
      }
   }

   if (shared) {
      shared->pool_refs++;
      shared->pool_stamp = ++device->rt_pool_stamp;
   }
   simple_mtx_unlock(&device->rt_pool_mtx);

   return shared;
}

void pvr_rt_dataset_pool_add(struct pvr_rt_dataset *d, uint32_t view)
{
   struct pvr_device *device = d->device;

   if (device->cache_disable & 1)
      return;

   simple_mtx_lock(&device->rt_pool_mtx);
   if (pvr_rt_pool_insert(device, d)) {
      d->pool_refs = 1;
      d->pool_view = view;
      d->pool_stamp = ++device->rt_pool_stamp;
   }
   simple_mtx_unlock(&device->rt_pool_mtx);
}

void pvr_rt_dataset_pool_put(struct pvr_rt_dataset *d)
{
   struct pvr_device *device = d->device;
   struct pvr_rt_dataset *destroy = NULL;

   if (device->cache_disable & 1) {
      pvr_render_target_dataset_destroy(d);
      return;
   }

   simple_mtx_lock(&device->rt_pool_mtx);
   if (d->pool_refs) {
      if (!--d->pool_refs)
         destroy = pvr_rt_pool_make_idle(device, d);
   } else if (!d->in_pool) {
      /* Exclusive: a framebuffer's, or made while the pool could not grow. */
      destroy = pvr_rt_pool_make_idle(device, d);
   } else {
      assert(!"RT dataset put while idle");
   }
   simple_mtx_unlock(&device->rt_pool_mtx);

   if (destroy)
      pvr_render_target_dataset_destroy(destroy);
}

void pvr_rt_dataset_pool_poison(struct pvr_rt_dataset *d)
{
   simple_mtx_lock(&d->device->rt_pool_mtx);
   d->poisoned = true;
   simple_mtx_unlock(&d->device->rt_pool_mtx);

   mesa_logw("pvr: dropping an RT dataset a failed submit left mid-scene");
}

/* Frees every idle dataset; returns how many. */
uint32_t pvr_rt_dataset_pool_trim(struct pvr_device *device)
{
   uint32_t count = 0;

   for (;;) {
      struct pvr_rt_dataset *idle = NULL;

      simple_mtx_lock(&device->rt_pool_mtx);
      util_dynarray_foreach (&device->rt_pool, struct pvr_rt_dataset *, e) {
         if (!(*e)->pool_refs) {
            idle = *e;
            break;
         }
      }

      if (idle) {
         pvr_rt_pool_remove(device, idle);
         device->rt_pool_idle--;
      }
      simple_mtx_unlock(&device->rt_pool_mtx);

      if (!idle)
         return count;

      pvr_render_target_dataset_destroy(idle);
      count++;
   }
}

void pvr_rt_dataset_pool_finish(struct pvr_device *device)
{
   util_dynarray_foreach (&device->rt_pool, struct pvr_rt_dataset *, e) {
      assert(!(*e)->pool_refs);
      pvr_render_target_dataset_destroy(*e);
   }

   util_dynarray_fini(&device->rt_pool);
   simple_mtx_destroy(&device->rt_pool_mtx);
}
