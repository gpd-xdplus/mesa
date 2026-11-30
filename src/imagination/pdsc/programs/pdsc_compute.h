/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_COMPUTE_H
#define PDSC_COMPUTE_H

#include <stdbool.h>
#include <stdint.h>

typedef struct _pdsc_program pdsc_program;
enum pdsc_feature;

pdsc_program *pdsc_compute_shader_gen(void *mem_ctx,
                                      enum pdsc_feature features);

/* The DOUT writes a compute shader variant issues. */
enum pdsc_compute_write {
   PDSC_COMPUTE_WRITE_ZERO = 1 << 0,
   PDSC_COMPUTE_WRITE_NUM_WGS = 1 << 1,
   PDSC_COMPUTE_WRITE_WGID_XY = 1 << 2,
   PDSC_COMPUTE_WRITE_WGID_Z = 1 << 3,
   PDSC_COMPUTE_WRITE_CCS_LID_XY = 1 << 4,
   PDSC_COMPUTE_WRITE_CCS_LID_Z = 1 << 5,
   PDSC_COMPUTE_WRITE_CS_LID_XY = 1 << 6,
   PDSC_COMPUTE_WRITE_CS_LID_Z = 1 << 7,
};

#define PDSC_COMPUTE_WRITES_ALL 0xffu
#define PDSC_COMPUTE_WRITES_COUNT (PDSC_COMPUTE_WRITES_ALL + 1)

pdsc_program *pdsc_compute_shader_writes_gen(void *mem_ctx,
                                             enum pdsc_feature features,
                                             unsigned writes);

struct pdsc_compute_arguments {
   uint32_t global_base_group[3];

   uint64_t zero_addr;
   uint32_t zero_start;
   uint32_t zero_count;

   uint64_t num_wgs_addr;
   uint32_t num_wgs_start;
   uint32_t num_wgs_count;

   uint32_t wgid_start;
   uint32_t wgid_count;

   uint32_t ccs_lid_start;
   uint32_t ccs_lid_count;

   uint32_t coeff_update_shader_temps;
   uint64_t coeff_update_shader_addr;

   uint32_t cs_lid_start;
   uint32_t cs_lid_count;

   uint64_t cond_render_addr;
   bool cond_render_invert;

   uint32_t shader_temps;
   uint64_t shader_addr;
};

void pdsc_patch_compute_shader(pdsc_program *p,
                               struct pdsc_compute_arguments *args,
                               uint32_t *const_buffer);

unsigned pdsc_compute_shader_writes(const struct pdsc_compute_arguments *args);

#endif /* PDSC_COMPUTE_H */
