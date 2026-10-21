/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_PRECOMP_H
#define PVR_PRECOMP_H

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "pco/pco_data.h"
#include "pvr_libpoly_programs.h"
#include "pvr_types.h"
#include "util/simple_mtx.h"

struct pvr_cmd_buffer;
struct pvr_compute_pipeline;
struct pvr_device;
struct pvr_device_info;
struct pvr_sub_cmd_compute;

/* Kernels from the libpvr OpenCL library, built on first use. */
struct pvr_precomp_state {
   simple_mtx_t mtx;
   struct pvr_compute_pipeline *kernels[PVR_LIBPOLY_NUM_PROGRAMS];
};

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(precomp_pipeline_create)(
   struct pvr_device *device,
   enum pvr_libpoly_program program,
   struct pvr_compute_pipeline **pipeline_out);

#   define pvr_arch_precomp_pipeline_create \
      PVR_PER_ARCH(precomp_pipeline_create)

void PVR_PER_ARCH(precomp_pipeline_destroy)(
   struct pvr_device *device,
   struct pvr_compute_pipeline *pipeline);

#   define pvr_arch_precomp_pipeline_destroy \
      PVR_PER_ARCH(precomp_pipeline_destroy)

void PVR_PER_ARCH(precomp_finish)(struct pvr_device *device);

#   define pvr_arch_precomp_finish PVR_PER_ARCH(precomp_finish)

/* Grid in workgroups; an indirect address overrides it. */
VkResult PVR_PER_ARCH(cmd_dispatch_precomp)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *sub_cmd,
   enum pvr_libpoly_program program,
   const void *args,
   size_t args_size,
   const uint32_t grid[static 3],
   pvr_dev_addr_t indirect_addr);

#   define pvr_arch_cmd_dispatch_precomp PVR_PER_ARCH(cmd_dispatch_precomp)

/* Orders the previous dispatch's writes before the next dispatch. */
void PVR_PER_ARCH(cmd_precomp_barrier)(struct pvr_cmd_buffer *cmd_buffer,
                                       struct pvr_sub_cmd_compute *sub_cmd);

#   define pvr_arch_cmd_precomp_barrier PVR_PER_ARCH(cmd_precomp_barrier)

/* One invocation ahead of the current render's geometry, in recording order
 * with the render's other pre-render work.
 */
void PVR_PER_ARCH(cmd_precomp_pre_render)(struct pvr_cmd_buffer *cmd_buffer,
                                          enum pvr_libpoly_program program,
                                          const void *args,
                                          size_t args_size);

#   define pvr_arch_cmd_precomp_pre_render PVR_PER_ARCH(cmd_precomp_pre_render)

/* One invocation outside a render, ordered against all other work. */
void PVR_PER_ARCH(cmd_precomp_standalone)(struct pvr_cmd_buffer *cmd_buffer,
                                          enum pvr_libpoly_program program,
                                          const void *args,
                                          size_t args_size);

#   define pvr_arch_cmd_precomp_standalone PVR_PER_ARCH(cmd_precomp_standalone)

/* The same over a grid of workgroups. */
void PVR_PER_ARCH(cmd_precomp_standalone_grid)(
   struct pvr_cmd_buffer *cmd_buffer,
   enum pvr_libpoly_program program,
   const void *args,
   size_t args_size,
   const uint32_t grid[static 3]);

#   define pvr_arch_cmd_precomp_standalone_grid \
      PVR_PER_ARCH(cmd_precomp_standalone_grid)

#endif

const pco_precomp_data *
pvr_precomp_data(const struct pvr_device_info *dev_info,
                 enum pvr_libpoly_program program);

bool pvr_precomp_supported(const struct pvr_device_info *dev_info);

#endif /* PVR_PRECOMP_H */
