/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "poly/geometry.h"
#include "poly/prim.h"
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
   uint32_t vb_offs = poly_heap_alloc_offs(
      heap,
      poly_tcs_in_size(count * instance_count, vp->outputs), 16);
   vp->output_buffer = (uintptr_t)(heap->base + vb_offs);
   bool oom = poly_heap_alloc_failed(heap, vb_offs);

   poly_geometry_params_set_draw(p,
                                 prim,
                                 shape,
                                 max_indices,
                                 count,
                                 instance_count);

   if (prefix_sum) {
      uint32_t offs = poly_heap_alloc_offs(
         heap,
         p->input_primitives * p->count_buffer_stride, 16);
      p->count_buffer = (global uint *)(heap->base + offs);
      oom |= poly_heap_alloc_failed(heap, offs);
   }

   /* The draw indexes from the heap's base. */
   if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      uint32_t offs = poly_heap_alloc_offs(
         heap,
         p->input_primitives * max_indices * sizeof(uint32_t), 16);

      p->output_index_buffer = (global uint *)(heap->base + offs);
      p->draw.first_index = offs / sizeof(uint32_t);
      oom |= poly_heap_alloc_failed(heap, offs);
   }

   pvr_heap_write_through(heap);

   /* Out of heap: the draw does no work; the driver grows the heap. */
   if (oom) {
      count = instance_count = 0;
      poly_vertex_params_set_draw(vp, 0, 0);
      poly_geometry_params_set_draw(p, prim, shape, max_indices, 0, 0);
      p->draw.index_count = 0;
      p->draw.instance_count = 0;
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

/* Rewrites a restarted indexed draw as a list of its primitives in the heap,
 * with the draw record over it. Serial: poly's version needs subgroup votes.
 */
KERNEL(1)
cs_gs_unroll_restart(global uint32_t *out_draw,
                     global struct poly_heap *heap,
                     constant uint32_t *in_draw,
                     uint64_t index_buffer,
                     uint32_t index_buffer_range_el,
                     uint32_t index_size_B,
                     uint32_t restart_index,
                     uint32_t flatshade_first,
                     uint32_t mode,
                     uint32_t out_mode)
{
   uint32_t count = in_draw[0];
   uint32_t per_prim = mesa_vertices_per_prim(out_mode);

   /* Dropping adjacency: the real vertices are 0, 2, 4 of six for triangles
    * and 1, 2 of four for lines. */
   uint32_t v_step = 1, v_first = 0;
   if (mode == MESA_PRIM_TRIANGLES_ADJACENCY ||
       mode == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY) {
      v_step = 2;
   } else if (mode == MESA_PRIM_LINES_ADJACENCY ||
              mode == MESA_PRIM_LINE_STRIP_ADJACENCY) {
      v_first = 1;
   }
   if (mesa_vertices_per_prim(mode) == per_prim)
      v_step = 1, v_first = 0;

   /* Restarts only shrink the list, so size it as if there were none. */
   uint32_t offs = poly_heap_alloc_offs(
      heap,
      u_decomposed_prims_for_vertices(mode, count) * per_prim * 4, 16);
   global uint32_t *out = (global uint32_t *)(heap->base + offs);
   pvr_heap_write_through(heap);

   out_draw[1] = in_draw[1];
   out_draw[2] = offs / 4;
   /* A plain draw command is four words: its first vertex is in_draw[2]. */
   out_draw[3] = index_size_B ? in_draw[3] : 0;
   out_draw[4] = index_size_B ? in_draw[4] : in_draw[3];

   /* Out of heap: an empty draw; the driver grows the heap. */
   if (poly_heap_alloc_failed(heap, offs)) {
      out_draw[0] = 0;
      out_draw[1] = 0;
      return;
   }

   /* poly_load_index reads element 0 for an out-of-range index and returns
    * 0, so element 0 must stay inside the buffer.
    */
   uint32_t in_range_el =
      poly_index_buffer_range_el(index_buffer_range_el, in_draw[2]);
   uintptr_t in = index_buffer;
   if (in_range_el)
      in += (uintptr_t)in_draw[2] * index_size_B;
   uint32_t out_prims = 0, start = 0;

   while (start < count) {
      uint32_t end = start;
      /* No index buffer: the vertex id is the index, and nothing restarts. */
      while (end < count &&
             (!index_size_B ||
              poly_load_index(in, in_range_el, end, index_size_B) != restart_index))
         end++;

      uint32_t prims = u_decomposed_prims_for_vertices(mode, end - start);
      for (uint32_t i = 0; i < prims; ++i) {
         for (uint32_t v = 0; v < per_prim; ++v) {
            uint32_t id = poly_vertex_id_for_topology(mode, flatshade_first, i,
                                                      v_first + v * v_step, prims);
            out[(out_prims + i) * per_prim + v] =
               index_size_B ? poly_load_index(in, in_range_el, start + id, index_size_B)
                            : in_draw[2] + start + id;
         }
      }

      out_prims += prims;
      start = end + 1;
   }

   out_draw[0] = out_prims * per_prim;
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
   uint32_t vb_offs =
      poly_heap_alloc_offs(heap, poly_tcs_in_size(count, vp->outputs), 16);
   vp->output_buffer = (uintptr_t)(heap->base + vb_offs);
   bool oom = poly_heap_alloc_failed(heap, vb_offs);

   poly_geometry_params_set_draw(p, prim, shape, max_indices, count, 1);

   if (prefix_sum) {
      uint32_t offs = poly_heap_alloc_offs(
         heap,
         p->input_primitives * p->count_buffer_stride, 16);
      p->count_buffer = (global uint *)(heap->base + offs);
      oom |= poly_heap_alloc_failed(heap, offs);
   }

   if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      uint32_t offs = poly_heap_alloc_offs(
         heap,
         p->input_primitives * max_indices * sizeof(uint32_t), 16);

      p->output_index_buffer = (global uint *)(heap->base + offs);
      p->draw.first_index = offs / sizeof(uint32_t);
      oom |= poly_heap_alloc_failed(heap, offs);
   }

   pvr_heap_write_through(heap);

   /* Out of heap: the draw does no work; the driver grows the heap. */
   if (oom) {
      count = 0;
      poly_vertex_params_set_draw(vp, 0, 0);
      poly_geometry_params_set_draw(p, prim, shape, max_indices, 0, 0);
      p->draw.index_count = 0;
      p->draw.instance_count = 0;
   }

   grid[0] = DIV_ROUND_UP(count, PVR_TESS_VS_WG_SIZE);
   grid[1] = 1;
   grid[2] = 1;

   grid[3] = DIV_ROUND_UP(p->grid[0], PVR_TESS_WG_SIZE);
   grid[4] = 1;
   grid[5] = 1;
}
