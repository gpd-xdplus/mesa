/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_DATA_H
#define PCO_DATA_H

/**
 * \file pco_data.h
 *
 * \brief PCO shader-specific data/compiler-driver interface.
 */

#include "common/pvr_limits.h"
#include "compiler/shader_enums.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "util/format/u_format.h"

#include <stdbool.h>

#define PCO_POINT_SAMPLER 0xffff
#define PCO_IA_SAMPLER 0xfffe

/* Compiler-specific forward-declarations. */
typedef struct _pco_shader pco_shader;

/** Generic range struct. */
/** Subpass input attachment indices that can be read from on-chip storage. */
#define PCO_MAX_INPUT_ATTACHMENTS 16U

typedef struct _pco_range {
   unsigned start;
   unsigned count;
   union {
      unsigned stride;
      unsigned offset;
   };
} pco_range;

/** PCO vertex shader-specific data. */
typedef struct _pco_vs_data {
   /** Attributes/input mappings. */
   pco_range attribs[VERT_ATTRIB_MAX];

   enum pipe_format attrib_formats[VERT_ATTRIB_MAX];

   /** Varyings/output mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   unsigned clip_count;
   unsigned cull_count;

   nir_xfb_info *xfb_info;

   unsigned f32_smooth; /** Number of F32 linear varyings. */
   unsigned f32_flat; /** Number of F32 flat varyings. */
   unsigned f32_npc; /** Number of F32 NPC varyings. */

   unsigned f16_smooth; /** Number of F16 linear varyings. */
   unsigned f16_flat; /** Number of F16 flat varyings. */
   unsigned f16_npc; /** Number of F16 NPC varyings. */

   unsigned vtxouts; /** How many vertex outputs are written to. */
} pco_vs_data;

enum pco_front_face_op {
   PCO_FRONT_FACE_OP_NOP,
   PCO_FRONT_FACE_OP_SWAP,
   PCO_FRONT_FACE_OP_TRUE,
};

/** PCO fragment shader-specific data. */
typedef struct _pco_fs_data {
   /** Varyings/input mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   /** Results/output mappings. */
   pco_range outputs[FRAG_RESULT_MAX];

   /** If outputs are to be placed in tile buffers. */
   uint8_t output_tile_buffers;

   /** Fragment output formats. */
   enum pipe_format output_formats[FRAG_RESULT_MAX];

   /** On-chip input attachment mappings. */
   pco_range ias_onchip[PCO_MAX_INPUT_ATTACHMENTS];

   /** On-chip input attachment formats. */
   enum pipe_format ia_formats[PCO_MAX_INPUT_ATTACHMENTS];

   uint16_t ia_tile_buffers;
   uint16_t ia_has_stencil;

   unsigned num_tile_buffers;

   pco_range meta;

   gl_frag_result z_replicate;

   /* Colour attachments the shader leaves alone: written back as read. */
   uint8_t unwritten_outputs;

   /* Those in tile buffers: kept as they are, but earlier writes must land. */
   uint8_t unwritten_tile_buffers;

   /* Blend options. */
   nir_lower_blend_options blend_opts;
   pco_range blend_consts;
   uint8_t blend_consts_needed;

   uint16_t rasterization_samples;

   pco_range tile_buffers;

   pco_range sample_locations;

   /* Invocation counter address, for the counting prologue. */
   pco_range stats_addr;

   /* A prologue: no end of its own, it runs into the shader placed after. */
   bool prologue;

   gl_varying_slot view_index_slot;

   /** No stage ahead of the fragment shader can pick a layer. */
   bool single_layer;

   struct {
      bool w; /** Whether the shader uses pos.w. */
      bool z; /** Whether the shader uses pos.z */
      bool pntc; /** Whether the shader uses point coord. */
      bool phase_change; /** Whether the shader does a phase change. */
      bool fbfetch; /** Whether the shader fetches from the framebuffer. */
      bool onchip_ia; /** Whether the shader reads an input attachment from the tile. */
      bool depth_feedback;
      bool discard;
      bool sample_shading;
      bool sample_locations;
      bool alpha_to_coverage;
      bool partial_sample_mask; /** The API sample mask may drop samples. */
      bool multisampled; /** The pipeline may rasterize more than one sample. */
      bool alpha_to_one; /** The pipeline enables alpha to one. */
      bool olchk_skip;
      bool visible_output; /** Whether the shader writes colour or memory. */
   } uses;

   struct {
      bool color_write_enable;
   } meta_present;
} pco_fs_data;

/** PCO compute shader-specific data. */
typedef struct _pco_cs_data {
   unsigned workgroup_size[3]; /** Workgroup size. */

   pco_range shmem;
   bool zero_shmem;
   bool global_shmem;

   /* Instances past the workgroup size must not run the shader. */
   bool instance_check;
} pco_cs_data;

/** PCO image descriptor metadata. */
enum pco_image_meta {
   PCO_IMAGE_META_LAYER_SIZE,
   PCO_IMAGE_META_BUFFER_ELEMS,
   PCO_IMAGE_META_Z_SLICE,
   PCO_IMAGE_META_PCK_INFO,
   /* A cube view's faces as a single-layer 2D texture state. */
   PCO_IMAGE_META_FACE_STATE,
   PCO_IMAGE_META_FACE_STATE_END = PCO_IMAGE_META_FACE_STATE + 3,

   PCO_IMAGE_META_COUNT,
};

/* A non-buffer image's base level offset within a layer, for addressed
 * access; it has no element count to keep there.
 */
#define PCO_IMAGE_META_LEVEL_OFFSET PCO_IMAGE_META_BUFFER_ELEMS

/* BUFFER_ELEMS of a null combined image sampler, whose state samples zeros. */
#define PCO_IMAGE_META_NULL 0xffffffffu

/** PCO sampler descriptor metadata. */
enum pco_sampler_meta {
   PCO_SAMPLER_META_COMPARE_OP,
   PCO_SAMPLER_META_MIRROR_UV, /* Bit n: axis n is MIRRORED_REPEAT. */
   /* Custom border of a compressed texture as f16 pairs; nonzero means the
    * shader blends it in from a white and a black border sample.
    */
   PCO_SAMPLER_META_BORDER_RG,
   PCO_SAMPLER_META_BORDER_BA,

   PCO_SAMPLER_META_COUNT,
};

/** PCO descriptor binding data. */
typedef struct _pco_binding_data {
   pco_range range; /** Descriptor location range. */
   bool used; /** Whether the descriptor binding is used by the shader. */

   /** Whether the descriptor binding is a combined image sampler. */
   bool is_img_smp;

   /** Whether the descriptor binding is an inline uniform block. */
   bool is_inline_ubo;

   /** Combined image samplers per element, one per YCbCr plane (or 0/1). */
   unsigned ycbcr_planes;
} pco_binding_data;

/** PCO descriptor set data. */
typedef struct _pco_descriptor_set_data {
   pco_range range; /** Descriptor location range. */
   pco_range dynamic_range; /** Dynamic descriptor location range. */

   unsigned binding_count; /** Number of bindings. */
   pco_binding_data *bindings; /** Descriptor set bindings. */

   bool used; /** Whether the descriptor set is used by the shader. */
} pco_descriptor_set_data;

/** PCO push constant data. */
typedef struct _pco_push_const_data {
   pco_range range; /** Push constant range. */

   unsigned used;
   unsigned const_used; /** End of the constant-offset loads. */
} pco_push_const_data;

#define PCO_MAX_LOD_CONSTS 16U

/** PCO constant sample LOD data. */
typedef struct _pco_lod_const_data {
   pco_range range;
   uint32_t vals[PCO_MAX_LOD_CONSTS];
} pco_lod_const_data;

#define PCO_MAX_IMM_CONSTS 64U

/** PCO immediates held in shared registers. */
typedef struct _pco_imm_const_data {
   pco_range range; /** Reserved registers, directly after the LOD ones. */
   bool placed; /** The driver gave the range its registers. */
   unsigned used;
   uint32_t vals[PCO_MAX_IMM_CONSTS];
} pco_imm_const_data;

#define PCO_MAX_PROMOTED_UBOS 8U
#define PCO_MAX_PROMOTED_UBO_DWORDS 512U

/** PCO uniform buffer range promoted to the common store. */
typedef struct _pco_promoted_ubo {
   unsigned desc_set;
   unsigned binding;
   unsigned elem;

   unsigned offset; /** Start of the range in the buffer, in dwords. */
   unsigned count; /** Range size in dwords; 0 if not promoted. */
   unsigned start; /** First shared register holding the range. */
} pco_promoted_ubo;

/** PCO promoted uniform buffer data. */
typedef struct _pco_promoted_ubo_data {
   unsigned count;
   pco_promoted_ubo ubos[PCO_MAX_PROMOTED_UBOS];
} pco_promoted_ubo_data;

/** PCO common data. */
typedef struct _pco_common_data {
   /** System value mappings. */
   pco_range sys_vals[SYSTEM_VALUE_MAX];

   /** Descriptor set data. */
   pco_descriptor_set_data desc_sets[PVR_MAX_DESCRIPTOR_SETS];

   /** Push constant data. */
   pco_push_const_data push_consts;

   /** Uniform buffer ranges read from the common store. */
   pco_promoted_ubo_data promoted_ubos;

   pco_range point_sampler;
   pco_range ia_sampler;

   /* Constant sample LODs and biases, loaded into shared registers. */
   pco_lod_const_data lod_consts;

   /* Immediates with no constant register, loaded into shared registers. */
   pco_imm_const_data imm_consts;

   unsigned temps; /** Number of allocated temp registers. */
   unsigned vtxins; /** Number of allocated vertex input registers. */
   unsigned interns; /** Number of allocated internal registers. */
   unsigned preamble_temps; /** Number of allocated temps for preamble func. */

   unsigned spilled_temps;
   pco_range spill_info; /* addr_lo, addr_hi, block_size */

   unsigned scratch;
   pco_range scratch_info; /* addr_lo, addr_hi, block_size */

   unsigned coeffs; /** Number of allocated coefficient registers. */
   unsigned shareds; /** Number of allocated shared registers. */

   unsigned entry_offset; /** Offset of the shader entrypoint. */
   unsigned preamble_offset; /** Offset of the shader preamble. */

   pco_range preamble; /** Preamble shared register info. */

   struct {
      bool atomics; /** Whether the shader uses atomics. */
      bool barriers; /** Whether the shader uses barriers. */
      bool side_effects; /** Whether the shader has side effects. */
      bool empty; /** Whether the shader is empty. */
      bool point_sampler; /** Whether the shader uses a point sampler. */
      bool ia_sampler; /** Does the shader use an input attachment sampler? */
      bool usclib; /** Does the shader use usclib functions? */
      bool preamble; /** Does the shader have a preamble shader? */
   } uses;

   /* Stage whose descriptors and push constants the shader uses. */
   mesa_shader_stage api_stage;

   /* vs.xfb_info is set: the union holds vertex data that owns it. */
   bool has_xfb_info;

   bool robust_buffer_access;
   /* Sets come from descriptor buffers: their contents are only read by the
    * GPU, never snapshot on the CPU when a draw is recorded.
    */
   bool descriptor_buffer;
   /* robustBufferAccess2: out-of-bounds loads read zero, not in-bounds data. */
   bool robust_ubo2, robust_ssbo2;

   /* Global stores write through the per-USC cache: for data other
    * dispatches of the same job read.
    */
   bool coherent_memory;
   bool robust_image_access;
   /* robustImageAccess2: out-of-bounds texel fetches read zero too. */
   bool robust_image2;
   bool robust_vertex_input;
   bool null_descriptor;
   /* Null uniform buffer descriptors address readable zeros. */
   bool null_ubo_zero_page;
   bool image_2d_view_of_3d;
   bool image_sliced_view_of_3d;
   bool sampler_2d_view_of_3d; /** Sampled 2D views of 3D images. */
   bool multiview;
   /* No sampler needs the custom border colour blend. */
   bool no_border_blend;
   bool nonseamless_cube; /** Non-seamless cube samplers may be bound. */
} pco_common_data;

/** PCO shader data. */
typedef struct _pco_data {
   union {
      pco_vs_data vs;
      pco_fs_data fs;
      pco_cs_data cs;
   };

   pco_common_data common;
} pco_data;

/** PCO precompiled shader data. */
typedef struct PACKED _pco_precomp_data {
   uint8_t temps;
   uint8_t vtxins;

   uint16_t coeffs : 12;
   uint16_t shareds : 12;

   uint16_t size_dwords;

   uint8_t pad[1];

   /* Register positions, PCO_PRECOMP_NONE if unused. */
   uint8_t local_idx_vtxin;
   uint8_t wg_id_coeff;
   uint8_t num_wgs_coeff;
   uint8_t spill_info_shared;
   uint8_t scratch_info_shared;

   uint8_t zero_shmem : 1;
   uint8_t uses_barriers : 1;
   uint8_t uses_atomics : 1;
   uint8_t pad2 : 5;

   uint16_t spilled_temps;
   uint16_t scratch_B;
   uint16_t wg_size;

   uint16_t shmem_coeff;
   uint16_t shmem_dwords;

   uint32_t binary[];
} pco_precomp_data;
static_assert(sizeof(pco_precomp_data) == 24,
              "sizeof(pco_precomp_data) != 24");

#define PCO_PRECOMP_NONE 0xffu

pco_precomp_data pco_get_precomp_data(pco_shader *shader);

struct pvr_stats pco_get_pvr_stats(pco_shader *shader);
#endif /* PCO_DATA_H */
