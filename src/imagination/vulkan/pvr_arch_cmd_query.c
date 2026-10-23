/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_cmd_buffer.h"
#include "pvr_entrypoints.h"
#include "pvr_hw_pass.h"
#include "pvr_macros.h"
#include "pvr_pass.h"
#include "pvr_query.h"
#include "pvr_xfb.h"
#include "pvr_buffer.h"
#include "pvr_precomp.h"

void PVR_PER_ARCH(CmdResetQueryPool)(VkCommandBuffer commandBuffer,
                                     VkQueryPool queryPool,
                                     uint32_t firstQuery,
                                     uint32_t queryCount)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_query_info query_info;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   if (queryCount == 0)
      return;

   VK_FROM_HANDLE(pvr_query_pool, pool, queryPool);
   if (pvr_query_pool_is_counted(pool)) {
      const struct cs_query_reset_args args = {
         .results = pool->counted_buffer->dev_addr.addr,
         .availability = pool->availability_buffer->dev_addr.addr,
         .hw = pvr_query_pool_hw_addr(pool),
         .first = firstQuery,
         .count = queryCount,
         .values = pool->value_count,
         .hw_stride = pool->result_elem_stride / sizeof(uint32_t),
         .hw_values = pool->query_report_count,
      };

      pvr_arch_cmd_precomp_standalone(cmd_buffer,
                                      CS_QUERY_RESET,
                                      &args,
                                      sizeof(args));
      return;
   }

   query_info.type = PVR_QUERY_TYPE_RESET_QUERY_POOL;

   query_info.reset_query_pool.query_pool = queryPool;
   query_info.reset_query_pool.first_query = firstQuery;
   query_info.reset_query_pool.query_count = queryCount;

   /* make the query-reset program wait for previous geom/frag,
    * to not overwrite them
    */
   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return;

   cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_BARRIER,
      .barrier = {
         .wait_for_stage_mask = PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS,
         .wait_at_stage_mask = PVR_PIPELINE_STAGE_QUERY_BIT,
      },
   };

   /* add the query-program itself */
   result = pvr_arch_add_query_program(cmd_buffer, &query_info);
   if (result != VK_SUCCESS)
      return;

   /* make future geom/frag wait for the query-reset program to
    * reset the counters to 0
    */
   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return;

   cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_BARRIER,
      .barrier = {
         .wait_for_stage_mask = PVR_PIPELINE_STAGE_QUERY_BIT,
         .wait_at_stage_mask = PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS,
      },
   };
}

void PVR_PER_ARCH(CmdCopyQueryPoolResults)(VkCommandBuffer commandBuffer,
                                           VkQueryPool queryPool,
                                           uint32_t firstQuery,
                                           uint32_t queryCount,
                                           VkBuffer dstBuffer,
                                           VkDeviceSize dstOffset,
                                           VkDeviceSize stride,
                                           VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_query_info query_info;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   if (queryCount == 0)
      return;

   VK_FROM_HANDLE(pvr_query_pool, pool, queryPool);
   if (pvr_query_pool_is_counted(pool)) {
      VK_FROM_HANDLE(pvr_buffer, dst, dstBuffer);
      const struct cs_query_copy_args args = {
         .results = pool->counted_buffer->dev_addr.addr,
         .availability = pool->availability_buffer->dev_addr.addr,
         .hw = pvr_query_pool_hw_addr(pool),
         .dst = dst->dev_addr.addr + dstOffset,
         .stride = stride,
         .first = firstQuery,
         .count = queryCount,
         .values = pool->value_count,
         .flags = flags,
         .hw_stride = pool->result_elem_stride / sizeof(uint32_t),
         .hw_values = pool->query_report_count,
      };

      pvr_arch_cmd_precomp_standalone(cmd_buffer,
                                      CS_QUERY_COPY,
                                      &args,
                                      sizeof(args));
      return;
   }

   query_info.type = PVR_QUERY_TYPE_COPY_QUERY_RESULTS;

   query_info.copy_query_results.query_pool = queryPool;
   query_info.copy_query_results.first_query = firstQuery;
   query_info.copy_query_results.query_count = queryCount;
   query_info.copy_query_results.dst_buffer = dstBuffer;
   query_info.copy_query_results.dst_offset = dstOffset;
   query_info.copy_query_results.stride = stride;
   query_info.copy_query_results.flags = flags;

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return;

   /* The Vulkan 1.3.231 spec says:
    *
    *    "vkCmdCopyQueryPoolResults is considered to be a transfer operation,
    *    and its writes to buffer memory must be synchronized using
    *    VK_PIPELINE_STAGE_TRANSFER_BIT and VK_ACCESS_TRANSFER_WRITE_BIT before
    *    using the results."
    *
    */
   /* We record barrier event sub commands to sync the compute job used for the
    * copy query results program with transfer jobs to prevent an overlapping
    * transfer job with the compute job.
    */

   cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_BARRIER,
      .barrier = {
         .wait_for_stage_mask = PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS | PVR_PIPELINE_STAGE_TRANSFER_BIT,
         .wait_at_stage_mask = PVR_PIPELINE_STAGE_QUERY_BIT,
      },
   };

   result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
   if (result != VK_SUCCESS)
      return;

   pvr_arch_add_query_program(cmd_buffer, &query_info);

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return;

   cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_BARRIER,
      .barrier = {
         .wait_for_stage_mask = PVR_PIPELINE_STAGE_QUERY_BIT,
         .wait_at_stage_mask = PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS | PVR_PIPELINE_STAGE_TRANSFER_BIT,
      },
   };
}

static inline const uint32_t
pvr_cmd_buffer_state_get_view_count(const struct pvr_cmd_buffer_state *state)
{
   const struct pvr_render_pass_info *render_pass_info =
      &state->render_pass_info;
   const struct pvr_sub_cmd_gfx *gfx_sub_cmd = &state->current_sub_cmd->gfx;
   const uint32_t hw_render_idx = gfx_sub_cmd->hw_render_idx;
   const struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(render_pass_info, hw_render_idx);
   const uint32_t view_count = util_bitcount(hw_render->view_mask);

   assert(state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS);
   /* hw_render view masks have 1 bit set at least. */
   assert(view_count);

   return view_count;
}

static pvr_dev_addr_t pvr_counted_query_addr(const struct pvr_query_pool *pool,
                                             uint32_t query)
{
   return PVR_DEV_ADDR_OFFSET(pool->counted_buffer->dev_addr,
                              query * pool->value_count * sizeof(uint32_t));
}

static void pvr_stats_query_begin(struct pvr_cmd_buffer *cmd_buffer,
                                  struct pvr_query_pool *pool,
                                  uint32_t query)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   if (state->inherited_stats.counts.addr) {
      memcpy(state->inherited_stats.host,
             state->counted_queries.stats_host,
             sizeof(state->inherited_stats.host));
   }

   state->counted_queries.stats = pvr_counted_query_addr(pool, query);
   state->counted_queries.stats_flags = pool->pipeline_statistics;
   memset(state->counted_queries.stats_host,
          0,
          sizeof(state->counted_queries.stats_host));

   if (pvr_cmd_counts_fs_invocations(state)) {
      state->counted_queries.fs_stats_src = PVR_DEV_ADDR_INVALID;
      state->dirty.fs_stats = true;
   }
}

/* Counts known when recording go in with the availability write. */
static void pvr_cmd_end_stats_query(struct pvr_cmd_buffer *cmd_buffer,
                                    const struct pvr_query_pool *pool,
                                    uint32_t query)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   uint32_t deltas[PVR_STAT_COUNT];
   uint32_t values = 0;
   bool any = false;

   u_foreach_bit (bit, pool->pipeline_statistics) {
      if (bit >= PVR_STAT_COUNT)
         break;

      deltas[values] = state->counted_queries.stats_host[bit];
      any |= !!deltas[values];
      values++;
   }

   const bool count_fs = pvr_cmd_counts_fs_invocations(state);
   if (count_fs) {
      state->counted_queries.fs_stats_src = PVR_DEV_ADDR_INVALID;
      state->dirty.fs_stats = true;
   }

   state->counted_queries.stats = PVR_DEV_ADDR_INVALID;
   state->counted_queries.stats_flags = 0;

   if (state->inherited_stats.counts.addr)
      pvr_cmd_count_inherited_stats(state);

   /* Inherited statistics of executed secondaries are folded in later. */
   const bool folds =
      state->current_sub_cmd &&
      state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
      util_dynarray_num_elements(&state->current_sub_cmd->gfx.stats_folds,
                                 struct pvr_stats_fold);

   struct cs_query_stats_end_args args = {
      .results = pvr_counted_query_addr(pool, query).addr,
      .availability = pool->availability_buffer->dev_addr.addr +
                      query * sizeof(uint32_t),
      .values = values,
   };

   if (any) {
      struct pvr_suballoc_bo *deltas_bo;
      VkResult result =
         pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                            deltas,
                                            values * sizeof(uint32_t),
                                            &deltas_bo);
      if (result != VK_SUCCESS)
         return;

      args.deltas = deltas_bo->dev_addr.addr;
   }

   if (state->current_sub_cmd &&
       state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      /* Fragment shaders count until the render's fragment job is done. */
      if (count_fs || folds) {
         util_dynarray_append(&state->current_sub_cmd->gfx.stats_availability,
                              args.availability);
         args.availability = 0;
      }

      pvr_arch_cmd_precomp_pre_render(cmd_buffer,
                                      CS_QUERY_STATS_END,
                                      &args,
                                      sizeof(args));
   } else {
      pvr_arch_cmd_precomp_standalone(cmd_buffer,
                                      CS_QUERY_STATS_END,
                                      &args,
                                      sizeof(args));
   }
}

/* Marks a kernel-counted query available once the counts written ahead of
 * the current render are done.
 */
static void pvr_counted_query_end(struct pvr_cmd_buffer *cmd_buffer,
                                  const struct pvr_query_pool *pool,
                                  uint32_t query)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct cs_write_u32_args args = {
      .address = pool->availability_buffer->dev_addr.addr +
                 query * sizeof(uint32_t),
      .value = 1,
   };

   if (state->current_sub_cmd &&
       state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      pvr_arch_cmd_precomp_pre_render(cmd_buffer,
                                      CS_WRITE_U32,
                                      &args,
                                      sizeof(args));
   } else {
      pvr_arch_cmd_precomp_standalone(cmd_buffer,
                                      CS_WRITE_U32,
                                      &args,
                                      sizeof(args));
   }
}

static void pvr_occlusion_query_begin(struct pvr_cmd_buffer *cmd_buffer,
                                      struct pvr_query_pool *pool,
                                      uint32_t query)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   uint32_t view_count = 1;

   /* Occlusion queries can't be nested. */
   assert(!state->vis_test_enabled || state->vis_inherited);

   if (state->current_sub_cmd &&
       state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      if (!state->current_sub_cmd->gfx.query_pool) {
         state->current_sub_cmd->gfx.query_pool = pool;
      } else if (state->current_sub_cmd->gfx.query_pool != pool) {
         VkResult result;

         /* Kick render. */
         state->current_sub_cmd->gfx.barrier_store = true;

         result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
         if (result != VK_SUCCESS)
            return;

         result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                    PVR_SUB_CMD_TYPE_GRAPHICS);
         if (result != VK_SUCCESS)
            return;

         /* Use existing render setup, but load color attachments from HW
          * BGOBJ.
          */
         state->current_sub_cmd->gfx.barrier_load = true;
         state->current_sub_cmd->gfx.barrier_store = false;
         state->current_sub_cmd->gfx.query_pool = pool;
      }

      view_count = pvr_cmd_buffer_state_get_view_count(state);
   }

   state->query_pools[PVR_QUERY_POOL_INDEX_OCCLUSION] = pool;
   state->vis_test_enabled = true;
   state->vis_inherited = false;
   state->vis_reg = query;
   state->dirty.vis_test = true;

   /* Add the index to the list for this render. */
   for (uint32_t i = 0; i < view_count; i++) {
      util_dynarray_append(&state->query_indices, query + i);
   }
}

static void pvr_occlusion_query_end(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   /* A secondary goes back to its inherited query's test. */
   state->vis_inherited = cmd_buffer->vk.level ==
                             VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
                          cmd_buffer->inherited_occlusion;
   state->vis_test_enabled = state->vis_inherited;
   state->dirty.vis_test = true;
}

void PVR_PER_ARCH(CmdBeginQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                           VkQueryPool queryPool,
                                           uint32_t query,
                                           VkQueryControlFlags flags,
                                           uint32_t index)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_query_pool, pool, queryPool);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   switch (pool->query_type) {
   case VK_QUERY_TYPE_OCCLUSION:
      pvr_occlusion_query_begin(cmd_buffer, pool, query);
      break;

   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      assert(index < PVR_MAX_XFB_STREAMS);
      cmd_buffer->state.counted_queries.xfb[index] =
         pvr_counted_query_addr(pool, query);

      /* The hardware captures stream 0 only. */
      if (index == 0)
         PVR_PER_ARCH(xfb_query_pool_begin)(cmd_buffer, pool, query);
      break;

   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT:
      assert(index < PVR_MAX_XFB_STREAMS);
      cmd_buffer->state.counted_queries.prims_generated[index] =
         pvr_counted_query_addr(pool, query);
      break;

   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
      pvr_stats_query_begin(cmd_buffer, pool, query);
      break;

   default:
      UNREACHABLE("unsupported query type");
   }
}

void PVR_PER_ARCH(CmdEndQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                         VkQueryPool queryPool,
                                         uint32_t query,
                                         uint32_t index)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_query_pool, pool, queryPool);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   switch (pool->query_type) {
   case VK_QUERY_TYPE_OCCLUSION:
      pvr_occlusion_query_end(cmd_buffer);
      break;

   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      assert(index < PVR_MAX_XFB_STREAMS);
      cmd_buffer->state.counted_queries.xfb[index] = PVR_DEV_ADDR_INVALID;

      /* The hardware end program writes availability after its counts. */
      if (index == 0)
         PVR_PER_ARCH(xfb_query_pool_end)(cmd_buffer, pool, query);
      else
         pvr_counted_query_end(cmd_buffer, pool, query);
      break;

   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT:
      assert(index < PVR_MAX_XFB_STREAMS);
      cmd_buffer->state.counted_queries.prims_generated[index] =
         PVR_DEV_ADDR_INVALID;
      pvr_counted_query_end(cmd_buffer, pool, query);
      break;

   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
      pvr_cmd_end_stats_query(cmd_buffer, pool, query);
      break;

   default:
      UNREACHABLE("unsupported query type");
   }
}
