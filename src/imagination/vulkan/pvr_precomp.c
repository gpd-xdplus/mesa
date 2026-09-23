/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#include "pvr_precomp.h"

#include "common/pvr_device_info.h"

const pco_precomp_data *
pvr_precomp_data(const struct pvr_device_info *dev_info,
                 enum pvr_libpoly_program program)
{
   const uint64_t bvnc = pvr_get_packed_bvnc(dev_info);

   for (unsigned t = 0; t < PVR_LIBPOLY_NUM_TARGETS; ++t) {
      if (pvr_libpoly_target_id_map[t] == bvnc)
         return (const pco_precomp_data *)pvr_libpoly_targets[t][program];
   }

   return NULL;
}

bool pvr_precomp_supported(const struct pvr_device_info *dev_info)
{
   for (unsigned p = 0; p < PVR_LIBPOLY_NUM_PROGRAMS; ++p) {
      if (!pvr_precomp_data(dev_info, p))
         return false;
   }

   return true;
}
