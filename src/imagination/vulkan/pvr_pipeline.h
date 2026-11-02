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

#ifndef PVR_PIPELINE_H
#define PVR_PIPELINE_H

#include "vk_object.h"
#include "vk_graphics_state.h"
#include "vk_synchronization.h"

#include "pvr_common.h"
#include "pvr_csb.h"
#include "pvr_macros.h"
#include "pvr_pds.h"
#include "util/shader_stats.h"

#include "pdsc/pdsc.h"
#include "pdsc/pdsc_isa_pack.h"

struct pvr_suballoc_bo;

struct pvr_pipeline_stage_state {
   uint32_t pds_temps_count;
};

struct pvr_compute_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;
};

struct pvr_pds_attrib_program {
   struct pvr_pds_info info;
   /* The uploaded PDS program stored here only contains the code segment,
    * meaning the data size will be 0, unlike the data size stored in the
    * 'info' member above.
    */
   struct pvr_pds_upload program;
};

struct pvr_stage_allocation_descriptor_state {
   struct pvr_pds_upload pds_code;
   /* Since we upload the code segment separately from the data segment
    * pds_code->data_size might be 0 whilst
    * pds_info->data_size_in_dwords might be >0 in the case of this struct
    * referring to the code upload.
    */
   struct pvr_pds_info pds_info;

   /* Descriptor sets the program's data reads. */
   uint32_t desc_set_mask;

   /* Already setup compile time static consts. */
   struct pvr_suballoc_bo *static_consts;
};

struct pvr_vertex_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;

   struct pvr_pds_attrib_program
      pds_attrib_programs[PVR_PDS_VERTEX_ATTRIB_PROGRAM_COUNT];

   struct pvr_pipeline_stage_state stage_state;
   /* FIXME: Move this into stage_state? */
   struct pvr_stage_allocation_descriptor_state descriptor_state;
};

typedef struct _pdsc_program pdsc_program;

struct pvr_varying_state {
   pdsc_program *p;
   unsigned num_iterations;
   struct pdsc_douti_src0 douti[PVR_MAXIMUM_ITERATIONS];
   bool has_z;
   bool has_w;
   bool has_pntc;
};

struct pvr_fragment_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;

   struct pvr_pipeline_stage_state stage_state;
   /* FIXME: Move this into stage_state? */
   struct pvr_stage_allocation_descriptor_state descriptor_state;
   enum ROGUE_TA_PASSTYPE pass_type;

   struct pvr_varying_state varyings;

   /* The main entry's packed USC task control. */
   uint32_t doutu[2];

   /* The invocation-counting prologue ahead of the main entry, when the
    * device can count: its size, and the task's temps and shareds with it.
    */
   struct {
      uint32_t size;
      uint32_t temps;
      uint32_t shareds;
      struct pvr_stage_allocation_descriptor_state descriptor_state;
   } count;

   bool is_passthrough;
};

struct pvr_xfb_varying {
   uint32_t register_start;
   uint32_t register_count;
   uint32_t xfb_buffer;
   uint32_t xfb_offset;
   uint32_t xfb_stride;
};

struct pvr_xfb_shader_state {
   uint32_t varying_count;
   struct pvr_xfb_varying *varyings;
   uint32_t buffer_strides[PVR_XFB_MAX_BUFFERS];

   uint32_t buffer_group_count;
   uint32_t group_varying_count[PVR_XFB_MAX_BUFFERS];

   struct pvr_suballoc_bo *counter_buffer_offsets;

   struct pvr_suballoc_bo *indirect_byte_count;
};

struct pvr_pipeline {
   struct vk_object_base base;
   enum pvr_pipeline_type type;
   struct vk_pipeline_layout *layout;
   VkPipelineCreateFlags2KHR pipeline_flags;

   /* The compiled shaders came from a pipeline cache. */
   bool cache_hit;
   /* Found in the application's own cache. */
   bool app_cache_hit;
   uint32_t cache_key_prefix;

   /* Unique for the process's life: tells a reused address apart. */
   uint64_t serial;
};

struct pvr_graphics_library {
   struct pvr_pipeline base;

   VkGraphicsPipelineLibraryFlagsEXT lib_flags;
   struct vk_graphics_pipeline_state state;
   void *state_mem;

   /* Copies of what linking reads from a create info. */
   void *mem_ctx;
   uint32_t stage_count;
   VkPipelineShaderStageCreateInfo stages[MESA_SHADER_STAGES];
   VkRenderPass render_pass;
   uint32_t subpass;
   VkPipelineRenderingCreateInfo *rendering;
};

static inline struct pvr_graphics_library *
to_pvr_graphics_library(struct pvr_pipeline *pipeline)
{
   assert(pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS_LIBRARY);
   return container_of(pipeline, struct pvr_graphics_library, base);
}

struct pvr_compute_pipeline {
   struct pvr_pipeline base;

   pco_data cs_data;

   struct pvr_compute_shader_state shader_state;
   struct pvr_stage_allocation_descriptor_state descriptor_state;

   /* Debug Info */
   struct pvr_stats *cs_stats;
   const char *cs_nir_str;
};

/* Tessellation state merged from the control and evaluation shaders. */
struct pvr_tess_info {
   enum tess_primitive_mode mode;
   enum gl_tess_spacing spacing;
   bool ccw;
   bool points;
};

struct pvr_vi_deferred;

struct pvr_graphics_pipeline {
   struct pvr_pipeline base;

   struct vk_dynamic_graphics_state dynamic_state;

   /* Multiview replays software draws per view of this mask. */
   uint32_t view_mask;

   /* Draws bind a variant: for a dynamic vertex input, which compiles
    * nothing itself, or for rendering formats unlike the pipeline's.
    */
   struct pvr_vi_deferred *vi_deferred;
   bool vi_dynamic;

   /* Dynamic rendering colour formats the pipeline was compiled for. */
   bool rp_dynamic;
   uint32_t rp_color_count;
   VkFormat rp_color_formats[PVR_MAX_COLOR_ATTACHMENTS];

   /* Derived and other state */
   size_t stage_indices[MESA_SHADER_STAGES];

   pco_data vs_data;
   pco_data fs_data;

   struct {
      struct pvr_vertex_shader_state vertex;
      struct pvr_fragment_shader_state fragment;
      struct pvr_xfb_shader_state xfb_shader_state;
   } shader_state;

   /* Emulated tessellation: the vertex and control shaders run as compute
    * before the draw, the evaluation shader is the hardware vertex shader.
    */
   struct {
      bool enabled;
      struct pvr_compute_pipeline vs;
      struct pvr_compute_pipeline tcs;

      /* The evaluation shader as compute, when it feeds capture. */
      struct pvr_compute_pipeline tes;
      uint64_t vs_outputs;

      struct pvr_tess_info info;
      uint32_t tcs_output_patch_size;
      uint64_t tcs_per_vertex_outputs;
      uint32_t tcs_nr_patch_outputs;
      uint32_t tcs_output_stride;
      enum mesa_prim prim;
   } tess;

   /* The geometry stage through poly: the application's geometry shader, or
    * for transform feedback poly's passthrough one. The producing stage runs
    * as compute (tess.vs or tess.tes), pre_gs advances the capture state and
    * poly's rasterization shader is the hardware vertex shader.
    */
   struct {
      bool enabled;

      /* The application supplied the geometry shader. */
      bool api;

      /* The passthrough takes plain primitives; a draw with an adjacency
       * topology drops the adjacent vertices first. */
      bool plain_prim;

      /* Writes the rasterization indices; only for dynamic topologies. */
      struct pvr_compute_pipeline main;
      struct pvr_compute_pipeline pre_gs;

      /* Counts what each input primitive emits, when that is not static. */
      struct pvr_compute_pipeline count;
      uint32_t count_words;
      bool prefix_sum;

      /* Outputs of the stage feeding the geometry shader, in memory. */
      uint64_t producer_outputs;

      /* enum poly_gs_shape */
      uint32_t shape;
      enum mesa_prim rast_prim;
      uint32_t max_indices;
      uint8_t topology[64];
   } gs;

   /* Debug Info */
   struct pvr_stats *vs_stats;
   struct pvr_stats *fs_stats;

   const char *vs_nir_str;
   const char *fs_nir_str;
};

/* The primitive with strips decomposed and adjacency dropped. */
static inline enum mesa_prim pvr_plain_prim(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_LINES_ADJACENCY:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return MESA_PRIM_LINES;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return MESA_PRIM_TRIANGLES;
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_LINE_LOOP:
      return MESA_PRIM_LINES;
   default:
      return prim;
   }
}

struct pvr_private_compute_pipeline {
   /* Used by pvr_compute_update_kernel_private(). */
   uint32_t pds_code_offset;
   uint32_t pds_data_offset;
   uint32_t pds_data_size_dw;
   uint32_t pds_temps_used;
   uint32_t coeff_regs_count;
   uint32_t unified_store_regs_count;
   VkExtent3D workgroup_size;

   /* Used by pvr_compute_update_shared_private(). */
   uint32_t pds_shared_update_code_offset;
   uint32_t pds_shared_update_data_offset;
   uint32_t pds_shared_update_data_size_dw;

   /* Used by both pvr_compute_update_{kernel,shared}_private(). */
   uint32_t const_shared_regs_count;

   pvr_dev_addr_t const_buffer_addr;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_pipeline,
                               base,
                               VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

#ifdef PVR_PER_ARCH
struct pvr_device;
struct pvr_render_pass;

struct pvr_vi_variant_cache;

/* The pipeline compiled for the current vertex input, when dynamic, and
 * for the rendering colour formats, when given.
 */
VkResult PVR_PER_ARCH(graphics_pipeline_vi_variant)(
   struct pvr_device *device,
   const struct pvr_graphics_pipeline *pipeline,
   const struct vk_vertex_input_state *vi,
   const struct pvr_render_pass *pass,
   uint32_t color_count,
   const VkFormat *color_formats,
   struct pvr_vi_variant_cache *cache,
   const struct pvr_graphics_pipeline **variant_out);
#endif

static inline struct pvr_compute_pipeline *
to_pvr_compute_pipeline(struct pvr_pipeline *pipeline)
{
   assert(pipeline->type == PVR_PIPELINE_TYPE_COMPUTE);
   return container_of(pipeline, struct pvr_compute_pipeline, base);
}

static inline struct pvr_graphics_pipeline *
to_pvr_graphics_pipeline(struct pvr_pipeline *pipeline)
{
   assert(pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS);
   return container_of(pipeline, struct pvr_graphics_pipeline, base);
}

static enum pvr_pipeline_stage_bits
pvr_stage_mask(VkPipelineStageFlags2 stage_mask)
{
   enum pvr_pipeline_stage_bits stages = 0;

   if (stage_mask & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
      return PVR_PIPELINE_STAGE_ALL_BITS;

   stage_mask = vk_expand_pipeline_stage_flags2(stage_mask);

   if (stage_mask & (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT))
      stages |= PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS;

   if (stage_mask & (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                     VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
                     VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
                     VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT)) {
      stages |= PVR_PIPELINE_STAGE_GEOM_BIT;
   }

   /* Tessellation, geometry and transform feedback run these stages as
    * compute jobs ahead of the render.
    */
   if (stage_mask & (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT)) {
      stages |= PVR_PIPELINE_STAGE_COMPUTE_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)) {
      stages |= PVR_PIPELINE_STAGE_FRAG_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                     VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)) {
      stages |= PVR_PIPELINE_STAGE_COMPUTE_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                     VK_PIPELINE_STAGE_2_COPY_BIT |
                     VK_PIPELINE_STAGE_2_BLIT_BIT |
                     VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                     VK_PIPELINE_STAGE_2_CLEAR_BIT))
      stages |= PVR_PIPELINE_STAGE_TRANSFER_BIT;

   if (stage_mask & (VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT))
      stages |= PVR_PIPELINE_STAGE_QUERY_BIT;

   return stages;
}

static inline enum pvr_pipeline_stage_bits
pvr_stage_mask_src(VkPipelineStageFlags2 stage_mask)
{
   /* If the source is bottom of pipe, all stages will need to be waited for. */
   if (stage_mask & VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)
      return PVR_PIPELINE_STAGE_ALL_BITS;

   return pvr_stage_mask(stage_mask);
}

static inline enum pvr_pipeline_stage_bits
pvr_stage_mask_dst(VkPipelineStageFlags2 stage_mask)
{
   /* If the destination is top of pipe, all stages should be blocked by prior
    * commands.
    */
   if (stage_mask & VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
      return PVR_PIPELINE_STAGE_ALL_BITS;

   return pvr_stage_mask(stage_mask);
}

#endif /* PVR_PIPELINE_H */
