/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

/* Host build of the tessellator: the serial entry points and the lanes. */
#include "poly/cl/tessellator.h"

uint
tess_patch_stride(void)
{
   return POLY_TES_PATCH_ID_STRIDE;
}

/* A workgroup's lanes shared between its patches, as a driver does. */
uint
tess_split(uint local_id, uint wg_lanes, uint patches, global uint *out)
{
   uint i, lane, nr_lanes;
   bool active = poly_tess_lane_split(local_id, wg_lanes, patches, &i, &lane,
                                      &nr_lanes);
   out[0] = i;
   out[1] = lane;
   out[2] = nr_lanes;
   return active;
}

void
tess_run(constant struct poly_tess_params *p, uint prim, uint patch,
         uint mode, uint lanes, uint lane, uint nr_lanes)
{
   enum poly_tess_mode m = (enum poly_tess_mode)mode;

   if (!lanes) {
      if (prim == 0)
         poly_tess_isoline_process(p, patch, m);
      else if (prim == 1)
         poly_tess_tri_process(p, patch, m);
      else
         poly_tess_quad_process(p, patch, m);
   } else {
      if (prim == 0)
         poly_tess_isoline_lanes(p, patch, m, true, lane, nr_lanes);
      else if (prim == 1)
         poly_tess_tri_lanes(p, patch, m, true, lane, nr_lanes);
      else
         poly_tess_quad_lanes(p, patch, m, true, lane, nr_lanes);
   }
}
