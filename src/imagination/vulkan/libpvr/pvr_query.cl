/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "compiler/shader_enums.h"

/* Counter-based queries: `values` u32 counters per query, then availability
 * in a separate array.
 */
KERNEL(1)
cs_query_reset(global uint32_t *results,
               global uint32_t *availability,
               uint32_t first,
               uint32_t count,
               uint32_t values)
{
   for (uint32_t q = first; q < first + count; ++q) {
      for (uint32_t v = 0; v < values; ++v)
         results[q * values + v] = 0;

      availability[q] = 0;
   }
}

KERNEL(1)
cs_query_copy(constant uint32_t *results,
              constant uint32_t *availability,
              uint64_t dst,
              uint64_t stride,
              uint32_t first,
              uint32_t count,
              uint32_t values,
              uint32_t flags)
{
   for (uint32_t i = 0; i < count; ++i) {
      uint32_t q = first + i;
      bool available = availability[q] != 0;
      uintptr_t out = dst + i * stride;

      if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT)) {
         for (uint32_t v = 0; v < values; ++v)
            vk_write_query(out, v, flags, results[q * values + v]);
      }

      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         vk_write_query(out, values, flags, available);
   }
}

/* Adds the primitives of a draw, or of each record of an indirect draw, to a
 * counter.
 */
KERNEL(1)
cs_count_prims(global uint32_t *counter,
               constant uint32_t *indirect,
               uint32_t indirect_stride_B,
               uint32_t draw_count,
               uint32_t vertex_count,
               uint32_t instance_count,
               uint32_t prim)
{
   uint32_t prims = 0;

   for (uint32_t d = 0; d < draw_count; ++d) {
      if (indirect) {
         constant uint32_t *draw =
            (constant uint32_t *)((uintptr_t)indirect + d * indirect_stride_B);

         vertex_count = draw[0];
         instance_count = draw[1];
      }

      prims += u_decomposed_prims_for_vertices(prim, vertex_count) *
               instance_count;
   }

   *counter += prims;
}

/* The same for an indexed draw with primitive restart: each run of indices
 * between restarts is its own strip.
 */
KERNEL(1)
cs_count_prims_restart(global uint32_t *counter,
                       constant uint32_t *indirect,
                       uint32_t indirect_stride_B,
                       uint32_t draw_count,
                       uint64_t index_buffer,
                       uint32_t index_size_B,
                       uint32_t index_range_el,
                       uint32_t index_count,
                       uint32_t first_index,
                       uint32_t instance_count,
                       uint32_t prim)
{
   uint32_t restart = index_size_B == 1   ? 0xffu
                      : index_size_B == 2 ? 0xffffu
                                          : 0xffffffffu;
   uint32_t prims = 0;

   for (uint32_t d = 0; d < draw_count; ++d) {
      if (indirect) {
         constant uint32_t *draw =
            (constant uint32_t *)((uintptr_t)indirect + d * indirect_stride_B);

         index_count = draw[0];
         instance_count = draw[1];
         first_index = draw[2];
      }

      uint32_t run = 0, draw_prims = 0;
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
            draw_prims += u_decomposed_prims_for_vertices(prim, run);
            run = 0;
         } else {
            ++run;
         }
      }

      draw_prims += u_decomposed_prims_for_vertices(prim, run);
      prims += draw_prims * instance_count;
   }

   *counter += prims;
}

/* Adds a tessellated draw's primitives, from the index count it generated. */
KERNEL(1)
cs_count_tess_prims(global uint32_t *counter,
                    constant uint32_t *draw,
                    uint32_t verts_per_prim)
{
   *counter += draw[0] / verts_per_prim;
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
