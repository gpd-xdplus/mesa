/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "poly/cl/tessellator.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "util/macros.h"

#include "pvr_tess.h"

/* Sizes the indirect draw's buffers from the heap; grids are in workgroups.
 * The compute data master reads them past the cache: store write-through.
 */
KERNEL(1)
cs_tess_setup_indirect(global struct poly_tess_params *p,
                       volatile global uint32_t *grids,
                       global struct poly_vertex_params *vp,
                       constant uint32_t *indirect,
                       uint64_t in_index_buffer,
                       uint32_t in_index_buffer_range_el,
                       uint32_t in_index_size_B,
                       uint64_t vertex_outputs)
{
   uint32_t count = indirect[0];
   uint32_t instance_count = indirect[1];
   uint32_t in_patches = count / p->input_patch_size;
   uint32_t unrolled_patches = in_patches * instance_count;

   uint32_t alloc = 0;
   uint32_t tcs_out_offs = alloc;
   alloc += unrolled_patches * p->tcs_stride_el * 4;

   uint32_t patch_coord_offs = alloc;
   alloc += unrolled_patches * 4;

   uint32_t count_offs = alloc;
   alloc += unrolled_patches * sizeof(uint32_t);

   uint32_t vb_offs = alloc;
   alloc += poly_tcs_in_size(count * instance_count, vertex_outputs);

   uint32_t blob_offs = poly_heap_alloc_offs(p->heap, alloc);
   global uchar *blob = p->heap->base + blob_offs;

   /* Out of heap: this draw does no work; the driver grows the heap. */
   if (poly_heap_alloc_failed(p->heap, blob_offs)) {
      count = instance_count = in_patches = unrolled_patches = 0;
      tcs_out_offs = patch_coord_offs = count_offs = vb_offs = 0;
   }

   p->tcs_buffer = (global float *)(blob + tcs_out_offs);
   p->patches_per_instance = in_patches;
   p->coord_allocs = (global uint *)(blob + patch_coord_offs);
   p->nr_patches = unrolled_patches;
   p->counts = (global uint32_t *)(blob + count_offs);

   vp->output_buffer = (uintptr_t)(blob + vb_offs);
   vp->outputs = vertex_outputs;
   vp->verts_per_instance = count;

   if (in_index_size_B) {
      vp->index_buffer = in_index_buffer + (indirect[2] * in_index_size_B);
      vp->index_buffer_range_el =
         poly_index_buffer_range_el(in_index_buffer_range_el, indirect[2]);
   }

   grids[0] = DIV_ROUND_UP(count, PVR_TESS_VS_WG_SIZE);
   grids[1] = instance_count;
   grids[2] = 1;

   grids[3] = in_patches;
   grids[4] = instance_count;
   grids[5] = 1;

   grids[6] = DIV_ROUND_UP(unrolled_patches, PVR_TESS_WG_SIZE);
   grids[7] = 1;
   grids[8] = 1;
}

/* Both passes take 32 patches per workgroup. Count: an invocation per patch,
 * allocating its points. Emit: the group's lanes shared between its patches.
 */
static inline bool
pvr_tess_emit_lane(constant struct poly_tess_params *p, private uint *patch,
                   private uint *lane, private uint *nr_lanes)
{
   uint first = cl_group_id.x * PVR_TESS_WG_SIZE;
   if (first >= p->nr_patches)
      return false;

   uint patches = min(p->nr_patches - first, (uint)PVR_TESS_WG_SIZE);
   uint i;
   if (!poly_tess_lane_split(cl_local_id.x, PVR_TESS_WG_SIZE, patches, &i,
                             lane, nr_lanes))
      return false;

   *patch = first + i;
   return true;
}

KERNEL(PVR_TESS_WG_SIZE)
cs_tess_isoline(constant struct poly_tess_params *p,
                enum poly_tess_mode tess_mode)
{
   if (tess_mode == POLY_TESS_MODE_COUNT) {
      uint patch = cl_global_id.x;
      if (patch < p->nr_patches)
         poly_tess_isoline_lanes(p, patch, POLY_TESS_MODE_COUNT, true, 0, 1);
   } else {
      uint patch, lane, nr_lanes;
      if (pvr_tess_emit_lane(p, &patch, &lane, &nr_lanes))
         poly_tess_isoline_lanes(p, patch, POLY_TESS_MODE_WITH_COUNTS, true,
                                 lane, nr_lanes);
   }
}

KERNEL(PVR_TESS_WG_SIZE)
cs_tess_tri(constant struct poly_tess_params *p, enum poly_tess_mode tess_mode)
{
   if (tess_mode == POLY_TESS_MODE_COUNT) {
      uint patch = cl_global_id.x;
      if (patch < p->nr_patches)
         poly_tess_tri_lanes(p, patch, POLY_TESS_MODE_COUNT, true, 0, 1);
   } else {
      uint patch, lane, nr_lanes;
      if (pvr_tess_emit_lane(p, &patch, &lane, &nr_lanes))
         poly_tess_tri_lanes(p, patch, POLY_TESS_MODE_WITH_COUNTS, true,
                             lane, nr_lanes);
   }
}

KERNEL(PVR_TESS_WG_SIZE)
cs_tess_quad(constant struct poly_tess_params *p, enum poly_tess_mode tess_mode)
{
   if (tess_mode == POLY_TESS_MODE_COUNT) {
      uint patch = cl_global_id.x;
      if (patch < p->nr_patches)
         poly_tess_quad_lanes(p, patch, POLY_TESS_MODE_COUNT, true, 0, 1);
   } else {
      uint patch, lane, nr_lanes;
      if (pvr_tess_emit_lane(p, &patch, &lane, &nr_lanes))
         poly_tess_quad_lanes(p, patch, POLY_TESS_MODE_WITH_COUNTS, true,
                              lane, nr_lanes);
   }
}

/* Prefix sums the per-patch index counts, then emits the indexed draw. One
 * invocation: subgroup scans are emulated through memory on this GPU.
 */
KERNEL(1)
cs_tess_prefix_sum(global struct poly_tess_params *p)
{
   uint32_t total = 0;
   bool wrapped = false;
   for (uint32_t i = 0; i < p->nr_patches; ++i) {
      uint32_t n = p->counts[i];
      total += n;
      wrapped |= total < n;
      p->counts[i] = total;
   }

   wrapped |= total > ~0u / sizeof(uint32_t);
   uint32_t alloc_B = poly_heap_alloc_offs(
      p->heap, wrapped ? ~0u : total * sizeof(uint32_t));
   p->index_buffer = (global uint32_t *)(((uintptr_t)p->heap->base) + alloc_B);

   /* Out of heap: the tessellator writes no indices and nothing is drawn. */
   const bool empty = poly_heap_alloc_failed(p->heap, alloc_B);
   if (empty)
      p->nr_patches = 0;

   global uint32_t *desc = p->out_draws;
   desc[0] = empty ? 0 : total;
   desc[1] = empty ? 0 : 1;
   desc[2] = alloc_B / sizeof(uint32_t);
   desc[3] = 0;
   desc[4] = 0;
}

KERNEL(1)
cs_write_u32(global uint32_t *address, uint32_t value)
{
   *address = value;
}

/* Starts a render's allocations over, keeping the most any earlier render
 * used for the driver to check once the command buffer has completed.
 */
KERNEL(1)
cs_tess_heap_reset(volatile global struct poly_heap *heap,
                   volatile global uint32_t *high_water)
{
   *high_water = max(*high_water, heap->bottom);
   heap->bottom = 0;
}

