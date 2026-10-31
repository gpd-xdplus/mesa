/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_SAMPLER_H
#define PVR_SAMPLER_H

#include <stdint.h>

#include "util/simple_mtx.h"
#include "vk_sampler.h"

#include "pvr_common.h"

struct pvr_sampler {
   struct vk_sampler vk;
   struct pvr_sampler_descriptor descriptor;
   uint32_t border_color_table_index;
   /* Black entry of the shader border blend; builtin when unused. */
   uint32_t border0_table_index;
   /* Custom entry a replayed sampler asks for first; 0 for none. */
   uint32_t replay_table_index;
   /* The entry for views needing the alternate opaque black. */
   uint32_t border_alt_table_index;
   /* Descriptors per element: the planes of a shader-converted YCbCr format,
    * whose chroma planes take chroma_descriptor.
    */
   uint32_t plane_count;
   struct pvr_sampler_descriptor chroma_descriptor;

   /* A formatless custom border colour: samplers made for the formats of the
    * views it is combined with, from a copy of its create info.
    */
   bool formatless;
   bool entry_pending;
   VkSamplerCreateInfo create_info;
   VkSamplerBorderColorComponentMappingCreateInfoEXT component_mapping;
   bool has_component_mapping;
   simple_mtx_t view_mtx;
   uint32_t view_count;
   struct {
      VkFormat format;
      struct pvr_sampler *sampler;
   } views[8];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_sampler,
                               vk.base,
                               VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

#endif /* PVR_SAMPLER_H */
