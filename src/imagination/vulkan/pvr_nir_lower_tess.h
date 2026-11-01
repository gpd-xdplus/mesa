/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_NIR_LOWER_TESS_H
#define PVR_NIR_LOWER_TESS_H

#include <stdbool.h>
#include <stdint.h>

#include "common/pvr_limits.h"
#include "nir.h"

/* Per-draw values of emulated tessellation, after the application's push
 * constants in the vertex/geometry push constant buffer.
 */
struct pvr_tess_push {
   uint64_t tess_params;
   uint64_t vertex_params;
   uint64_t vb_table;
   uint64_t first_vertex_addr;
   uint64_t base_instance_addr;
   uint64_t geometry_params;

   /* PVR_SINK_SIZE bytes: zeros to read, then scratch to write. */
   uint64_t sink;

   /* Where poly's pre_gs adds each statistic, by PIPE_STAT_QUERY index. */
   uint64_t stats;

   uint32_t index_size_B;
   uint32_t draw_id;

   /* Read only by pipelines with dynamic provoking vertex. */
   uint32_t provoking_last;

   /* The view a multiview draw replays the emulated stages for. */
   uint32_t view_index;
};

#define PVR_SINK_RW_OFFSET 64U
#define PVR_SINK_SIZE 128U

#define PVR_TESS_PUSH_OFFSET PVR_MAX_PUSH_CONSTANTS_SIZE
#define PVR_TESS_PUSH_END (PVR_TESS_PUSH_OFFSET + sizeof(struct pvr_tess_push))

/* One vertex buffer binding as the pulling vertex shader sees it. */
struct pvr_tess_vb {
   uint64_t addr;
   uint32_t stride;
   uint32_t size;
};

#define PVR_TESS_MAX_ATTRIBS 16U

/* A vertex attribute fetched by the shader instead of the PDS. */
struct pvr_tess_attrib {
   bool present;
   bool per_instance;
   uint8_t binding;
   uint32_t divisor;
   uint32_t offset;
   uint32_t size;
};

bool pvr_nir_lower_instance_index(nir_shader *nir);

bool pvr_nir_pull_vertex_attribs(
   nir_shader *nir,
   const struct pvr_tess_attrib attribs[static PVR_TESS_MAX_ATTRIBS]);

bool pvr_nir_lower_vertex_id_zero_base(nir_shader *nir);

void pvr_nir_guard_sw_vs(nir_shader *nir);

void pvr_nir_guard_gs(nir_shader *nir);
bool pvr_nir_lower_sw_view_index(nir_shader *nir, bool rast);

bool pvr_nir_lower_tess_sysvals(nir_shader *nir,
                                uint64_t vs_outputs,
                                bool provoking_last,
                                bool provoking_dynamic);

struct poly_passthrough_gs_key;

struct poly_passthrough_gs_key *
pvr_nir_passthrough_gs_key(void *mem_ctx,
                           const nir_shader *vs,
                           enum mesa_prim prim);

const struct glsl_type *pvr_glsl_slot_leaf(const struct glsl_type *type,
                                           unsigned slot,
                                           unsigned *rem);

unsigned pvr_glsl_slot_words(const struct glsl_type *type, unsigned slot);

bool pvr_nir_outputs_to_vars(nir_shader *nir, const nir_shader *templates);
bool pvr_nir_lower_clip_halfz_io(nir_shader *nir);
bool pvr_nir_lower_clip_halfz_deref(nir_shader *nir);

#endif /* PVR_NIR_LOWER_TESS_H */
