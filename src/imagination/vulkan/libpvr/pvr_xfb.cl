/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "poly/geometry.h"
#include "util/macros.h"

#include "pvr_tess.h"

/* Capture resumes at each counter's byte offset; no counter starts at 0. */
KERNEL(1)
cs_xfb_begin(global uint32_t *offsets,
             uint64_t counter0,
             uint64_t counter1,
             uint64_t counter2,
             uint64_t counter3)
{
   uint64_t counters[4] = { counter0, counter1, counter2, counter3 };

   for (uint32_t i = 0; i < 4; ++i)
      offsets[i] = counters[i] ? *(global uint32_t *)counters[i] : 0;
}

KERNEL(1)
cs_xfb_end(constant uint32_t *offsets,
           uint64_t counter0,
           uint64_t counter1,
           uint64_t counter2,
           uint64_t counter3)
{
   uint64_t counters[4] = { counter0, counter1, counter2, counter3 };

   for (uint32_t i = 0; i < 4; ++i) {
      if (counters[i])
         *(global uint32_t *)counters[i] = offsets[i];
   }
}

/* Sizes an indirect captured draw: the vertex and geometry shaders' grids in
 * workgroups, their buffers from the heap, and the rasterization draw. The
 * compute data master reads the grids past the cache: store write-through.
 */
KERNEL(1)
cs_xfb_setup_indirect(global struct poly_vertex_params *vp,
                      global struct poly_geometry_params *p,
                      volatile global uint32_t *grid,
                      constant uint32_t *indirect,
                      global struct poly_heap *heap,
                      uint64_t in_index_buffer,
                      uint32_t in_index_buffer_range_el,
                      uint32_t in_index_size_B,
                      uint32_t prim,
                      uint32_t shape,
                      uint32_t max_indices,
                      uint32_t prefix_sum)
{
   uint32_t count = indirect[0];
   uint32_t instance_count = indirect[1];

   if (in_index_size_B) {
      vp->index_buffer = in_index_buffer + (indirect[2] * in_index_size_B);
      vp->index_buffer_range_el =
         poly_index_buffer_range_el(in_index_buffer_range_el, indirect[2]);
   }

   poly_vertex_params_set_draw(vp, count, instance_count);
   vp->output_buffer = (uintptr_t)poly_heap_alloc(
      heap,
      poly_tcs_in_size(count * instance_count, vp->outputs));

   poly_geometry_params_set_draw(p,
                                 prim,
                                 shape,
                                 max_indices,
                                 count,
                                 instance_count);

   if (prefix_sum) {
      p->count_buffer = (global uint *)poly_heap_alloc(
         heap,
         p->input_primitives * p->count_buffer_stride);
   }

   /* The draw indexes from the heap's base. */
   if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      uint32_t offs = poly_heap_alloc_offs(
         heap,
         p->input_primitives * max_indices * sizeof(uint32_t));

      p->output_index_buffer = (global uint *)(heap->base + offs);
      p->draw.first_index = offs / sizeof(uint32_t);
   }

   grid[0] = DIV_ROUND_UP(count, PVR_TESS_VS_WG_SIZE);
   grid[1] = instance_count;
   grid[2] = 1;

   grid[3] = DIV_ROUND_UP(p->grid[0], PVR_TESS_WG_SIZE);
   grid[4] = instance_count;
   grid[5] = 1;
}

/* Inclusive sums of each count word over the input primitives, the capture
 * offsets. One invocation: poly's wide scan needs barriers this GPU lacks.
 */
KERNEL(1)
cs_gs_prefix_sum(global struct poly_geometry_params *p, uint32_t count_words)
{
   global uint *counts = p->count_buffer;

   for (uint32_t w = 0; w < count_words; ++w) {
      uint32_t total = 0;

      for (uint32_t i = 0; i < p->input_primitives; ++i) {
         total += counts[i * count_words + w];
         counts[i * count_words + w] = total;
      }
   }
}

/* One count feeding two queries. */
KERNEL(1)
cs_add_counter(global uint32_t *a, global uint32_t *b, constant uint32_t *src)
{
   *a += *src;
   *b += *src;
}

/* Sizes a captured tessellated draw from the tessellator's index count: the
 * evaluation shader runs once per index, then the geometry path. The grids
 * are fetched past the cache: store write-through.
 */
KERNEL(1)
cs_xfb_setup_tess(constant uint32_t *tess_draw,
                  global struct poly_vertex_params *vp,
                  global struct poly_geometry_params *p,
                  volatile global uint32_t *grid,
                  global struct poly_heap *heap,
                  uint32_t prim,
                  uint32_t shape,
                  uint32_t max_indices,
                  uint32_t prefix_sum)
{
   uint32_t count = tess_draw[0];

   poly_vertex_params_set_draw(vp, count, 1);
   vp->output_buffer =
      (uintptr_t)poly_heap_alloc(heap, poly_tcs_in_size(count, vp->outputs));

   poly_geometry_params_set_draw(p, prim, shape, max_indices, count, 1);

   if (prefix_sum) {
      p->count_buffer = (global uint *)poly_heap_alloc(
         heap,
         p->input_primitives * p->count_buffer_stride);
   }

   if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      uint32_t offs = poly_heap_alloc_offs(
         heap,
         p->input_primitives * max_indices * sizeof(uint32_t));

      p->output_index_buffer = (global uint *)(heap->base + offs);
      p->draw.first_index = offs / sizeof(uint32_t);
   }

   grid[0] = DIV_ROUND_UP(count, PVR_TESS_VS_WG_SIZE);
   grid[1] = 1;
   grid[2] = 1;

   grid[3] = DIV_ROUND_UP(p->grid[0], PVR_TESS_WG_SIZE);
   grid[4] = 1;
   grid[5] = 1;
}
