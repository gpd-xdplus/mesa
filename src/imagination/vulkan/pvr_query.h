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

#ifndef PVR_QUERY_H
#define PVR_QUERY_H

#include "pvr_bo.h"
#include "vk_object.h"

#include "pvr_common.h"

struct pvr_device;

struct pvr_query_pool {
   struct vk_object_base base;

   /* Values per query counted by kernels, in counted_buffer; the hardware
    * counts of result_buffer, if any, are added to the first of them.
    */
   uint32_t value_count;
   struct pvr_suballoc_bo *counted_buffer;

   /* For pipeline statistics, one counter per bit in bit order. */
   VkQueryPipelineStatisticFlags pipeline_statistics;

   /* Stride of result_buffer to get to the start of the results for the next
    * Phantom.
    */
   uint32_t result_stride;

   VkQueryType query_type;
   uint32_t query_count;
   uint32_t query_report_count;

   /* Bytes between consecutive queries' results in result_buffer. */
   uint32_t result_elem_stride;

   struct pvr_suballoc_bo *result_buffer;
   struct pvr_suballoc_bo *availability_buffer;
};

static inline bool pvr_query_pool_is_counted(const struct pvr_query_pool *pool)
{
   return pool->query_type != VK_QUERY_TYPE_OCCLUSION;
}

/* The hardware's transform feedback counters, which kernels add in. */
static inline uint64_t pvr_query_pool_hw_addr(const struct pvr_query_pool *pool)
{
   return pool->query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT
             ? pool->result_buffer->dev_addr.addr
             : 0;
}

struct pvr_query_info {
   enum pvr_query_type type;

   struct {
      bool is_dynamic_render : 1;
      bool is_suspend : 1;
   };

   union {
      struct {
         uint32_t num_query_indices;
         struct pvr_suballoc_bo *index_bo;
         uint32_t num_queries;
         struct pvr_suballoc_bo *availability_bo;
      } availability_write;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
      } reset_query_pool;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
         VkBuffer dst_buffer;
         VkDeviceSize dst_offset;
         VkDeviceSize stride;
         VkQueryResultFlags flags;
      } copy_query_results;
   };
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_query_pool,
                               base,
                               VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(device_create_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_create_compute_query_programs \
      PVR_PER_ARCH(device_create_compute_query_programs)

void PVR_PER_ARCH(device_destroy_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_destroy_compute_query_programs \
      PVR_PER_ARCH(device_destroy_compute_query_programs)

#endif

#endif /* PVR_QUERY_H*/
