/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_NIR_LOWER_BARY_H
#define PVR_NIR_LOWER_BARY_H

#include <stdbool.h>
#include <stdint.h>

#include "nir.h"

/* Fragment shader barycentrics and per-vertex inputs, emulated by a geometry
 * stage that hands each primitive's vertices over as varyings: one-hot
 * weights the TSP interpolates, and every vertex's values as flat copies.
 */

#define PVR_BARY_MAX_VARS 16U

enum pvr_bary_kind {
   PVR_BARY_PERSP,
   PVR_BARY_LINEAR,
   PVR_BARY_PER_VERTEX,
};

struct pvr_bary_var {
   enum pvr_bary_kind kind;

   /* First fragment shader slot; a per-vertex input takes 3 * slots. */
   uint8_t slot;

   /* Per-vertex: the producer's slot, one vertex's slot count, component. */
   uint8_t src;
   uint8_t slots;
   uint8_t frac;

   /* Per-vertex: one vertex's type. */
   const struct glsl_type *type;
};

struct pvr_bary_plan {
   unsigned count;
   struct pvr_bary_var vars[PVR_BARY_MAX_VARS];
};

bool pvr_nir_fs_uses_bary(const nir_shader *fs);

bool pvr_nir_lower_bary_fs(nir_shader *fs,
                           uint64_t producer_outputs,
                           struct pvr_bary_plan *plan);

void pvr_nir_bary_add_templates(nir_shader *templates,
                                const struct pvr_bary_plan *plan);

struct poly_passthrough_gs_key;

void pvr_nir_bary_passthrough_gs(nir_shader *gs,
                                 const struct poly_passthrough_gs_key *key,
                                 const struct pvr_bary_plan *plan);

bool pvr_nir_lower_bary_api_gs(nir_shader *gs,
                               const struct pvr_bary_plan *plan,
                               bool provoking_last);

#endif /* PVR_NIR_LOWER_BARY_H */
