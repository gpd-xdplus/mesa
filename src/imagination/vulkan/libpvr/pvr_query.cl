/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "compiler/shader_enums.h"

/* Counter-based queries: `values` u32 counters per query, then availability
 * in a separate array. Hardware counters, when given, sit `hw_stride` words
 * apart and are added to the first `hw_values` counters.
 */
KERNEL(1)
cs_query_reset(global uint32_t *results,
               global uint32_t *availability,
               global uint32_t *hw,
               uint32_t first,
               uint32_t count,
               uint32_t values,
               uint32_t hw_stride,
               uint32_t hw_values)
{
   for (uint32_t q = first; q < first + count; ++q) {
      for (uint32_t v = 0; v < values; ++v)
         results[q * values + v] = 0;

      if (hw) {
         for (uint32_t v = 0; v < hw_values; ++v)
            hw[q * hw_stride + v] = 0;
      }

      availability[q] = 0;
   }
}

KERNEL(1)
cs_query_copy(constant uint32_t *results,
              constant uint32_t *availability,
              constant uint32_t *hw,
              uint64_t dst,
              uint64_t stride,
              uint32_t first,
              uint32_t count,
              uint32_t values,
              uint32_t flags,
              uint32_t hw_stride,
              uint32_t hw_values)
{
   for (uint32_t i = 0; i < count; ++i) {
      uint32_t q = first + i;
      bool available = availability[q] != 0;
      uintptr_t out = dst + i * stride;

      if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT)) {
         for (uint32_t v = 0; v < values; ++v) {
            uint32_t value = results[q * values + v];

            if (hw && v < hw_values)
               value += hw[q * hw_stride + v];

            vk_write_query(out, v, flags, value);
         }
      }

      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         vk_write_query(out, values, flags, available);
   }
}

static inline void
pvr_count(global uint32_t *counter, uint32_t value)
{
   if (counter)
      *counter += value;
}

static inline uint32_t
pvr_prims_for_vertices(uint32_t prim, uint32_t patch_size, uint32_t vertices)
{
   return prim == MESA_PRIM_PATCHES
             ? vertices / patch_size
             : u_decomposed_prims_for_vertices(prim, vertices);
}

/* Adds the primitives of a draw, or of each record of an indirect draw, to
 * up to four counters and its vertices to up to two; null ones are skipped.
 */
KERNEL(1)
cs_count_prims(global uint32_t *prims0,
               global uint32_t *prims1,
               global uint32_t *prims2,
               global uint32_t *prims3,
               global uint32_t *verts0,
               global uint32_t *verts1,
               constant uint32_t *indirect,
               uint32_t indirect_stride_B,
               uint32_t draw_count,
               uint32_t vertex_count,
               uint32_t instance_count,
               uint32_t prim,
               uint32_t patch_size)
{
   uint32_t prims = 0, verts = 0;

   for (uint32_t d = 0; d < draw_count; ++d) {
      if (indirect) {
         constant uint32_t *draw =
            (constant uint32_t *)((uintptr_t)indirect + d * indirect_stride_B);

         vertex_count = draw[0];
         instance_count = draw[1];
      }

      prims += pvr_prims_for_vertices(prim, patch_size, vertex_count) *
               instance_count;
      verts += vertex_count * instance_count;
   }

   pvr_count(prims0, prims);
   pvr_count(prims1, prims);
   pvr_count(prims2, prims);
   pvr_count(prims3, prims);
   pvr_count(verts0, verts);
   pvr_count(verts1, verts);
}

/* The same for an indexed draw with primitive restart: each run of indices
 * between restarts is its own strip, and restarts are not vertices.
 */
KERNEL(1)
cs_count_prims_restart(global uint32_t *prims0,
                       global uint32_t *prims1,
                       global uint32_t *prims2,
                       global uint32_t *prims3,
                       global uint32_t *verts0,
                       global uint32_t *verts1,
                       constant uint32_t *indirect,
                       uint64_t index_buffer,
                       uint32_t indirect_stride_B,
                       uint32_t draw_count,
                       uint32_t index_size_B,
                       uint32_t index_range_el,
                       uint32_t index_count,
                       uint32_t first_index,
                       uint32_t instance_count,
                       uint32_t prim,
                       uint32_t patch_size)
{
   uint32_t restart = index_size_B == 1   ? 0xffu
                      : index_size_B == 2 ? 0xffffu
                                          : 0xffffffffu;
   uint32_t prims = 0, verts = 0;

   for (uint32_t d = 0; d < draw_count; ++d) {
      if (indirect) {
         constant uint32_t *draw =
            (constant uint32_t *)((uintptr_t)indirect + d * indirect_stride_B);

         index_count = draw[0];
         instance_count = draw[1];
         first_index = draw[2];
      }

      uint32_t run = 0, draw_prims = 0, draw_verts = 0;
      for (uint32_t i = 0; i < index_count; ++i) {
         uint32_t el = first_index + i;
         uint32_t index = 0;

         if (el < index_range_el) {
            uintptr_t addr = index_buffer + (uintptr_t)el * index_size_B;

            if (index_size_B == 1)
               index = *(constant uint8_t *)addr;
            else if (index_size_B == 2)
               index = *(constant uint16_t *)addr;
            else
               index = *(constant uint32_t *)addr;
         }

         if (index == restart) {
            draw_prims += pvr_prims_for_vertices(prim, patch_size, run);
            run = 0;
         } else {
            ++run;
            ++draw_verts;
         }
      }

      draw_prims += pvr_prims_for_vertices(prim, patch_size, run);
      prims += draw_prims * instance_count;
      verts += draw_verts * instance_count;
   }

   pvr_count(prims0, prims);
   pvr_count(prims1, prims);
   pvr_count(prims2, prims);
   pvr_count(prims3, prims);
   pvr_count(verts0, verts);
   pvr_count(verts1, verts);
}

/* Adds a tessellated draw's primitives, from the index count it generated. */
KERNEL(1)
cs_count_tess_prims(global uint32_t *counter0,
                    global uint32_t *counter1,
                    global uint32_t *counter2,
                    constant uint32_t *draw,
                    uint32_t verts_per_prim)
{
   uint32_t prims = draw[0] / verts_per_prim;

   pvr_count(counter0, prims);
   pvr_count(counter1, prims);
   pvr_count(counter2, prims);
}

/* Adds an indirect dispatch's invocations. */
KERNEL(1)
cs_count_dispatch(global uint32_t *counter,
                  constant uint32_t *groups,
                  uint32_t local_size)
{
   *counter += groups[0] * groups[1] * groups[2] * local_size;
}

/* Ends a pipeline statistics query: adds the counts known when recording,
 * then marks it available unless something still counts later.
 */
KERNEL(1)
cs_query_stats_end(global uint32_t *results,
                   constant uint32_t *deltas,
                   global uint32_t *availability,
                   uint32_t values)
{
   if (deltas) {
      for (uint32_t v = 0; v < values; ++v)
         results[v] += deltas[v];
   }

   if (availability)
      *availability = 1;
}

/* Adds a secondary's inherited statistics, one counter per bit of
 * count_stats, to a query packed by result_stats, then zeroes them.
 */
KERNEL(1)
cs_query_stats_fold(global uint32_t *results,
                    global uint32_t *counts,
                    uint32_t count_stats,
                    uint32_t result_stats)
{
   uint32_t c = 0, r = 0;

   for (uint32_t bit = 0; bit < 32; ++bit) {
      const uint32_t mask = 1u << bit;

      if (count_stats & mask) {
         if (results && (result_stats & mask))
            results[r] += counts[c];

         counts[c++] = 0;
      }

      if (result_stats & mask)
         r++;
   }
}

/* Copies the indirect records of a count draw, zeroing every record from the
 * count on, so the draw can run as a plain indirect draw of max_draws.
 */
KERNEL(1)
cs_draw_count(global uint32_t *dst,
              constant uint32_t *src,
              uint32_t src_stride_B,
              constant uint32_t *count,
              uint32_t max_draws,
              uint32_t dwords)
{
   uint32_t n = min(*count, max_draws);

   for (uint32_t d = 0; d < max_draws; ++d) {
      constant uint32_t *rec =
         (constant uint32_t *)((uintptr_t)src + d * src_stride_B);

      for (uint32_t w = 0; w < dwords; ++w)
         dst[d * dwords + w] = d < n ? rec[w] : 0;
   }
}

static bool
pvr_cond_discards(constant uint32_t *pred, uint32_t inverted)
{
   return (*pred != 0) == (inverted != 0);
}

/* Zeroes records the driver wrote when the conditional rendering predicate
 * discards them. The data masters read them past the cache.
 */
KERNEL(1)
cs_cond_zero(volatile global uint32_t *dst,
             uint32_t dwords,
             constant uint32_t *pred,
             uint32_t inverted)
{
   if (!pvr_cond_discards(pred, inverted))
      return;

   for (uint32_t w = 0; w < dwords; ++w)
      dst[w] = 0;
}

/* Writes a secondary's inherited predicate: zero when the executing command
 * buffer's predicate discards, else one.
 */
KERNEL(1)
cs_cond_inherit(volatile global uint32_t *dst,
                constant uint32_t *pred,
                uint32_t inverted)
{
   *dst = pred && pvr_cond_discards(pred, inverted) ? 0 : 1;
}

/* Copies indirect records, all of them zeroed when the predicate discards
 * them; with a count, every record from the count on is zeroed too.
 */
KERNEL(1)
cs_cond_records(volatile global uint32_t *dst,
                constant uint32_t *src,
                uint32_t src_stride_B,
                constant uint32_t *count,
                uint32_t max_records,
                uint32_t dwords,
                constant uint32_t *pred,
                uint32_t inverted)
{
   uint32_t n = count ? min(*count, max_records) : max_records;

   if (pvr_cond_discards(pred, inverted))
      n = 0;

   for (uint32_t d = 0; d < max_records; ++d) {
      constant uint32_t *rec =
         (constant uint32_t *)((uintptr_t)src + d * src_stride_B);

      for (uint32_t w = 0; w < dwords; ++w)
         dst[d * dwords + w] = d < n ? rec[w] : 0;
   }
}

/* Splits indexed records at the end of the index range: max_records in-range
 * records, then max_records drawing the rest from up to zero_el zero indices.
 */
KERNEL(1)
cs_index_robust(volatile global uint32_t *dst,
                constant uint32_t *src,
                uint32_t src_stride_B,
                uint32_t max_records,
                uint32_t range_el,
                uint32_t zero_el)
{
   for (uint32_t d = 0; d < max_records; ++d) {
      constant uint32_t *rec =
         (constant uint32_t *)((uintptr_t)src + d * src_stride_B);
      volatile global uint32_t *in_rec = dst + d * 5;
      volatile global uint32_t *out_rec = dst + (max_records + d) * 5;

      uint32_t count = rec[0];
      uint32_t first = rec[2];
      uint32_t in = first < range_el ? min(count, range_el - first) : 0;

      in_rec[0] = in;
      out_rec[0] = min(count - in, zero_el);
      out_rec[2] = 0;
      in_rec[2] = first;

      for (uint32_t w = 1; w < 5; ++w) {
         if (w == 2)
            continue;
         in_rec[w] = rec[w];
         out_rec[w] = rec[w];
      }
   }
}
