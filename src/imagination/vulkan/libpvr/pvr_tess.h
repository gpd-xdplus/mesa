/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_TESS_H
#define PVR_TESS_H

/* Workgroup sizes shared by the kernels and the driver's dispatches. */
#define PVR_TESS_VS_WG_SIZE 64
#define PVR_TESS_WG_SIZE 32

/* Tessellator workgroups for a number of patches: a single workgroup runs
 * latency-bound, so a few patches still spread over several.
 */
#define PVR_TESS_MIN_GROUPS 8
#define PVR_TESS_GROUPS(patches)                                               \
   ((patches) ? MAX2(DIV_ROUND_UP(patches, PVR_TESS_WG_SIZE),                  \
                     PVR_TESS_MIN_GROUPS)                                      \
              : 0)

/* Words of the grid written by cs_tess_setup_indirect: VS, TCS, tessellator. */
#define PVR_TESS_GRIDS_DWORDS 9

/* Heap BO layout: struct poly_heap, the high-water mark of earlier renders,
 * then the data.
 */
#define PVR_TESS_HEAP_HIGH_WATER_OFFSET 16
#define PVR_TESS_HEAP_DATA_OFFSET 32

/* Bytes per command buffer, plus poly's overflow region. A render that
 * overflows draws its heap-backed work empty; the driver then grows the heap.
 */
#define PVR_TESS_HEAP_MIN_SIZE (16u * 1024u * 1024u)
#define PVR_TESS_HEAP_MAX_SIZE (256u * 1024u * 1024u)

#ifdef __OPENCL_VERSION__
/* Heap atomics can be lost from the cache later in the job, rolling the next
 * draw's allocations back over this one's: write the bottom through.
 */
static inline void
pvr_heap_write_through(global struct poly_heap *heap)
{
   uint32_t bottom = atomic_fetch_add((volatile atomic_uint *)&heap->bottom, 0u);
   *(volatile global uint32_t *)&heap->bottom = bottom;
}
#endif

#endif /* PVR_TESS_H */
