/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_TESS_H
#define PVR_TESS_H

/* Workgroup sizes shared by the kernels and the driver's dispatches. */
#define PVR_TESS_VS_WG_SIZE 64
#define PVR_TESS_WG_SIZE 32

/* Words of the grid written by cs_tess_setup_indirect: VS, TCS, tessellator. */
#define PVR_TESS_GRIDS_DWORDS 9

#endif /* PVR_TESS_H */
