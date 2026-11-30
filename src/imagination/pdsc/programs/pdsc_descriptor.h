/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_DESCRIPTOR_H
#define PDSC_DESCRIPTOR_H

#include <stdbool.h>
#include <stdint.h>

typedef struct _pdsc_program pdsc_program;
enum pdsc_feature;

pdsc_program *pdsc_descriptor_gen(void *mem_ctx, enum pdsc_feature features);

#define PDSC_DESCRIPTOR_PROGRAM_MAX_BUFFERS 32

struct pdsc_descriptor_arguments {
   struct {
      uint32_t start;
      uint32_t count;
      uint64_t addr;
   } buffer[PDSC_DESCRIPTOR_PROGRAM_MAX_BUFFERS];

   uint32_t sec_shader_temps;
   uint64_t sec_shader_addr;
};

void pdsc_patch_descriptor(pdsc_program *p,
                           struct pdsc_descriptor_arguments *args,
                           uint32_t *const_buffer);

pdsc_program *pdsc_descriptor_linear(void *mem_ctx,
                                     enum pdsc_feature features,
                                     unsigned buffer_count,
                                     bool secondary);

void pdsc_patch_descriptor_linear(pdsc_program *p,
                                  const struct pdsc_descriptor_arguments *args,
                                  unsigned buffer_count,
                                  uint32_t *const_buffer);

#endif /* PDSC_DESCRIPTOR_H */
