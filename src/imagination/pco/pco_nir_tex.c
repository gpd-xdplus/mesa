/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_tex.c
 *
 * \brief PCO NIR texture/image/sampler lowering passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_common.h"
#include "pco_internal.h"

#include "pco_usclib.h"
#include "pvr_iface.h"
#include "pvr_limits.h"

/* Out-of-bounds texel (robustness2): zero, with alpha 1 for formats that
 * have none.
 */
static nir_def *oob_texel(nir_builder *b,
                          unsigned desc_set,
                          unsigned binding,
                          nir_def *elem,
                          nir_def *texel,
                          nir_alu_type base_type)
{
   nir_def *zero = nir_imm_zero(b, 1, texel->bit_size);
   if (texel->num_components < 4)
      return nir_imm_zero(b, texel->num_components, texel->bit_size);

   nir_def *meta = nir_load_tex_meta_pco(b,
                                         PCO_IMAGE_META_COUNT,
                                         elem,
                                         .desc_set = desc_set,
                                         .binding = binding);
   nir_def *no_alpha =
      nir_test_mask(b,
                    nir_channel(b, meta, PCO_IMAGE_META_PCK_INFO),
                    PVR_PCK_INFO_NO_ALPHA_BIT);
   nir_def *one = base_type == nir_type_float
                     ? nir_imm_floatN_t(b, 1.0, texel->bit_size)
                     : nir_imm_intN_t(b, 1, texel->bit_size);

   return nir_vec4(b, zero, zero, zero, nir_bcsel(b, no_alpha, one, zero));
}
#include "util/u_dynarray.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

struct state {
   pco_data *data;
   pco_ctx *ctx;
};

static inline nir_def *get_src_def(nir_tex_instr *tex,
                                   nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   return src_idx >= 0 ? tex->src[src_idx].src.ssa : NULL;
}

/**
 * \brief Lowers a basic texture query (no sampling required).
 *
 * \param[in] b NIR builder.
 * \param[in] tex NIR texture instruction.
 * \param[in] tex_state Texture state words.
 * \return True if progress was made.
 */
static bool lower_tex_query_basic(nir_builder *b,
                                  nir_tex_instr *tex,
                                  nir_def *tex_state,
                                  nir_def *tex_meta,
                                  pco_data *data)
{
   nir_def *new_def;

   b->cursor = nir_before_instr(&tex->instr);

   switch (tex->op) {
   case nir_texop_query_levels:
      data->common.uses.usclib = true;
      new_def = usclib_tex_state_levels(b, tex_state);
      break;

   case nir_texop_texture_samples:
      data->common.uses.usclib = true;
      new_def = usclib_tex_state_samples(b, tex_state);
      break;

   case nir_texop_txs: {
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(tex->def.num_components == 1);
         assert(!tex->is_array);

         new_def = nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         break;
      }

      nir_def *num_comps = nir_imm_int(b, tex->def.num_components);
      nir_def *dim = nir_imm_int(b, tex->sampler_dim);
      nir_def *is_array = nir_imm_bool(b, tex->is_array);
      nir_def *is_image = nir_imm_bool(b, false);
      nir_def *lod = get_src_def(tex, nir_tex_src_lod);
      nir_def *size_comps = usclib_tex_state_size(b,
                                                  tex_state,
                                                  num_comps,
                                                  dim,
                                                  is_array,
                                                  is_image,
                                                  lod);

      data->common.uses.usclib = true;

      new_def = nir_trim_vector(b, size_comps, tex->def.num_components);
      break;
   }

   default:
      UNREACHABLE("");
   }

   nir_def_rewrite_uses(&tex->def, new_def);
   return true;
}

static inline enum pco_dim to_pco_dim(enum glsl_sampler_dim dim)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_BUF:
      return PCO_DIM_1D;

   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      return PCO_DIM_2D;

   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      return PCO_DIM_3D;

   /* case GLSL_SAMPLER_DIM_RECT: */
   /* case GLSL_SAMPLER_DIM_EXTERNAL: */
   default:
      break;
   }

   UNREACHABLE("");
}

static nir_def *lower_tex_query_lod(nir_builder *b,
                                    nir_def *coords,
                                    nir_def *smp_coeffs,
                                    pco_smp_params *params,
                                    pco_data *data,
                                    pco_ctx *ctx)
{
   nir_def *lod_dval_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_POST_CLAMP);
   nir_def *lod_dval_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_PRE_CLAMP);
   nir_def *tfrac_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_POST_CLAMP);
   nir_def *tfrac_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_PRE_CLAMP);

   /* Unpack. */
   lod_dval_post_clamp = nir_fmul_imm(b, lod_dval_post_clamp, 255.0f);
   lod_dval_pre_clamp = nir_fmul_imm(b, lod_dval_pre_clamp, 255.0f);

   tfrac_post_clamp = nir_fmul_imm(b, tfrac_post_clamp, 255.0f);
   tfrac_pre_clamp = nir_fmul_imm(b, tfrac_pre_clamp, 255.0f);

   /* Scale. */
   tfrac_post_clamp = nir_fdiv_imm(b, tfrac_post_clamp, 256.0f);
   tfrac_pre_clamp = nir_fdiv_imm(b, tfrac_pre_clamp, 256.0f);

   if (PVR_HAS_QUIRK(ctx->dev_info, 74056)) {
      lod_dval_post_clamp =
         usclib_tex_lod_dval_post_clamp_resource_to_view_space(
            b,
            params->tex_state,
            params->smp_state,
            lod_dval_post_clamp);

      data->common.uses.usclib = true;
   }

   /* Calculate coord deltas. */
   nir_def *coord_deltas = nir_imm_int(b, 0);
   for (unsigned c = 0; c < coords->num_components; ++c) {
      nir_def *coord = nir_channel(b, coords, c);
      coord_deltas = nir_fadd(b,
                              coord_deltas,
                              nir_fadd(b,
                                       nir_fabs(b, nir_ddx(b, coord)),
                                       nir_fabs(b, nir_ddy(b, coord))));
   }

   nir_def *lod_comps[2] = {
      [0] = nir_fadd(b, lod_dval_post_clamp, tfrac_post_clamp),
      [1] = nir_fadd(
         b,
         nir_fadd_imm(b, tfrac_pre_clamp, -128.0f),
         nir_fcsel(b, coord_deltas, lod_dval_pre_clamp, nir_imm_float(b, 0.0f))),
   };

   return nir_vec(b, lod_comps, ARRAY_SIZE(lod_comps));
}

static inline unsigned process_coords(nir_builder *b,
                                      bool is_array,
                                      bool coords_are_float,
                                      nir_def *coords,
                                      nir_def **float_coords,
                                      nir_def **int_coords,
                                      nir_def **float_array_index,
                                      nir_def **int_array_index)
{
   unsigned num_comps = coords->num_components;

   *float_coords = coords_are_float ? coords : nir_i2f32(b, coords);
   *int_coords = !coords_are_float ? coords : nir_f2i32(b, coords);
   *float_array_index = NULL;
   *int_array_index = NULL;

   if (!is_array)
      return num_comps;

   *float_array_index = nir_channel(b, *float_coords, num_comps - 1);
   *int_array_index = coords_are_float
                         ? nir_f2i32_rtne(b, *float_array_index)
                         : nir_channel(b, *int_coords, num_comps - 1);

   /* A layer converted from a signed integer: use the integer. */
   if (coords_are_float) {
      nir_scalar layer = nir_scalar_resolved(coords, num_comps - 1);
      if (nir_scalar_is_alu(layer) && nir_scalar_alu_op(layer) == nir_op_i2f32)
         *int_array_index =
            nir_mov_scalar(b, nir_scalar_chase_alu_src(layer, 0));
   }

   *float_coords = nir_trim_vector(b, *float_coords, num_comps - 1);
   *int_coords = nir_trim_vector(b, *int_coords, num_comps - 1);

   return num_comps - 1;
}

static inline bool tex_src_is_float(nir_tex_instr *tex,
                                    nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   assert(src_idx >= 0);
   return nir_tex_instr_src_type(tex, src_idx) == nir_type_float;
}

nir_intrinsic_instr *pco_emit_nir_smp(nir_builder *b, pco_smp_params *params)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   unsigned count = 0;
   pco_smp_flags smp_flags = {
      .dim = to_pco_dim(params->sampler_dim),
      .fcnorm = nir_alu_type_get_base_type(params->dest_type) == nir_type_float,
      .nncoords = params->nncoords,
      .lod_mode = PCO_LOD_MODE_NORMAL,
      .integer = params->int_mode,
   };

   /* Emit coords (excluding array component if present). */
   for (unsigned c = 0; c < params->coords->num_components; ++c)
      comps[count++] = nir_channel(b, params->coords, c);

   /* Emit projector (if present). */
   if (params->proj) {
      comps[count++] = params->proj;
      smp_flags.proj = true;
   }

   /* Emit hardware array component (if present). */
   if (params->array_index) {
      comps[count++] = params->array_index;
      smp_flags.array = true;
   }

   /* Emit LOD (if present). */
   bool lod_present = false;
   assert(!!params->lod_ddx == !!params->lod_ddy);
   assert((!!params->lod_bias + !!params->lod_replace + !!params->lod_ddx) < 2);
   uint32_t shared_lod_bits = 0;
   nir_def *shared_lod = NULL;
   if (params->lod_shared) {
      /* A uniform LOD or bias is read from a shared register; the per-pixel
       * LOD path is several times slower.
       */
      assert(params->lod_bias || params->lod_replace);
      lod_present = true;
      shared_lod = params->lod_bias ? params->lod_bias : params->lod_replace;
      shared_lod_bits = params->lod_shared_ref;
      smp_flags.shared_lod = true;
      smp_flags.lod_mode = params->lod_bias ? PCO_LOD_MODE_BIAS
                                            : PCO_LOD_MODE_REPLACE;
   } else if (params->lod_bias) {
      lod_present = true;
      comps[count++] = params->lod_bias;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
   } else if (params->lod_zero) {
      /* LOD zero from a constant register, exact through the LOD-pinned
       * sampler state; the per-pixel LOD path is several times slower.
       */
      assert(!params->addr_lo && !params->offset && !params->ms_index);
      lod_present = true;
      smp_flags.lod_zero = true;
      smp_flags.lod_mode = PCO_LOD_MODE_REPLACE;
   } else if (params->lod_replace) {
      lod_present = true;
      comps[count++] = params->lod_replace;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_REPLACE;
   } else if (params->lod_ddx) {
      lod_present = true;

      for (unsigned c = 0; c < params->lod_ddx->num_components; ++c) {
         comps[count++] = nir_channel(b, params->lod_ddx, c);
         comps[count++] = nir_channel(b, params->lod_ddy, c);
      }

      smp_flags.lod_mode = PCO_LOD_MODE_GRADIENTS;
   }

   /* Emit address override (if present). */
   assert(!!params->addr_lo == !!params->addr_hi);
   if (params->addr_lo) {
      /* Set a per-pixel lod bias of 0 if none has been set yet. */
      if (!lod_present) {
         comps[count++] = nir_imm_int(b, 0);
         smp_flags.pplod = true;
         smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
         lod_present = true;
      }

      comps[count++] = params->addr_lo;
      comps[count++] = params->addr_hi;

      smp_flags.tao = true;
   }

   /* Emit lookup options (if present). */
   if (params->offset || params->ms_index) {
      nir_def *lookup = nir_imm_int(b, 0);

      if (params->offset) {
         const unsigned packed_offset_start[] = { ROGUE_SMP_LOOKUP_U_OFF_START,
                                                  ROGUE_SMP_LOOKUP_V_OFF_START,
                                                  ROGUE_SMP_LOOKUP_W_OFF_START };
         const unsigned packed_offset_size[] = { ROGUE_SMP_LOOKUP_U_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_V_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_W_OFF_BITS };

         for (unsigned c = 0; c < params->offset->num_components; ++c) {
            lookup = nir_bitfield_insert(b,
                                         lookup,
                                         nir_channel(b, params->offset, c),
                                         nir_imm_int(b, packed_offset_start[c]),
                                         nir_imm_int(b, packed_offset_size[c]));
         }

         smp_flags.soo = true;
      }

      if (params->ms_index) {
         lookup =
            nir_bitfield_insert(b,
                                lookup,
                                params->ms_index,
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_START),
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_BITS));

         smp_flags.sno = true;
      }

      comps[count++] = lookup;
   }

   /* Emit write data (if present). */
   if (params->write_data) {
      for (unsigned c = 0; c < params->write_data->num_components; ++c)
         comps[count++] = nir_channel(b, params->write_data, c);

      smp_flags.wrt = true;
   }

   /* Pad out the rest of the data words. */
   assert(count <= NIR_MAX_VEC_COMPONENTS);

   nir_def *undef = nir_undef(b, 1, 32);
   for (unsigned c = count; c < ARRAY_SIZE(comps); ++c)
      comps[c] = undef;

   /* The shared LOD rides the data word after the range. */
   if (shared_lod) {
      assert(count < ARRAY_SIZE(comps));
      comps[count] = shared_lod;
   }

   nir_def *smp_data = nir_vec(b, comps, ARRAY_SIZE(comps));

   if (params->sample_coeffs) {
      assert(!params->sample_raw);
      assert(!params->sample_components);
      assert(!params->write_data);

      nir_def *def = nir_smp_coeffs_pco(b,
                                        smp_data,
                                        params->tex_state,
                                        params->smp_state,
                                        .smp_flags_pco = smp_flags._,
                                        .smp_shared_lod_pco = shared_lod_bits,
                                        .range = count);

      return nir_def_as_intrinsic(def);
   }

   if (params->sample_raw) {
      assert(!params->sample_coeffs);
      assert(params->sample_components >= 1 && params->sample_components <= 4);
      assert(!params->write_data);

      nir_def *def = nir_smp_raw_pco(b,
                                     smp_data,
                                     params->tex_state,
                                     params->smp_state,
                                     .smp_flags_pco = smp_flags._,
                                        .smp_shared_lod_pco = shared_lod_bits,
                                     .range = count,
                                     .enabled_channels = params->sample_components);

      return nir_def_as_intrinsic(def);
   }

   if (params->write_data) {
      assert(!params->sample_coeffs);
      assert(!params->sample_raw);
      assert(!params->sample_components);

      return nir_smp_write_pco(b,
                               smp_data,
                               params->tex_state,
                               params->smp_state,
                               .smp_flags_pco = smp_flags._,
                                        .smp_shared_lod_pco = shared_lod_bits,
                               .range = count);
   }

   assert(!params->sample_coeffs);
   assert(!params->sample_raw);
   assert(!params->write_data);

   if (!params->sample_components)
      params->sample_components = 4;

   nir_def *def = nir_smp_pco(b,
                              params->sample_components,
                              smp_data,
                              params->tex_state,
                              params->smp_state,
                              .smp_flags_pco = smp_flags._,
                                        .smp_shared_lod_pco = shared_lod_bits,
                              .range = count);

   return nir_def_as_intrinsic(def);
}

static nir_def *
lower_tex_gather(nir_builder *b, nir_tex_instr *tex, nir_def *raw_data)
{
   assert(!nir_tex_instr_has_explicit_tg4_offsets(tex));

#define TG4_SEL(sample) (((sample) * (tex->component + 1)) + tex->component)
   unsigned swiz[] = { TG4_SEL(2), TG4_SEL(3), TG4_SEL(1), TG4_SEL(0) };
#undef TG4_SEL

   return nir_swizzle(b, raw_data, swiz, ARRAY_SIZE(swiz));
}

/**
 * \brief Moves a 2D gather footprint on a MIRRORED_REPEAT axis into period 0.
 *
 * On a non-power-of-two size the TPU mirrors the normalized coordinate, so a
 * gather in an odd period returns its texel pair reversed and applies texel
 * offsets after the mirror. Fold the offset into the coordinate, point it at
 * the same pair in period 0, and return per axis whether to swap it back.
 */
static void lower_tex_gather_mirror(nir_builder *b,
                                    pco_smp_params *params,
                                    nir_def *mirror_uv,
                                    nir_def *size,
                                    nir_def *swap[2])
{
   nir_def *coords[2];
   nir_def *offsets[2];

   for (unsigned c = 0; c < 2; ++c) {
      nir_def *coord = nir_channel(b, params->coords, c);
      nir_def *offset = params->offset ? nir_channel(b, params->offset, c)
                                       : nir_imm_int(b, 0);
      nir_def *n = nir_u2f32(b, nir_channel(b, size, c));
      nir_def *two_n = nir_fmul_imm(b, n, 2.0f);
      nir_def *is_mirror = nir_i2b(b, nir_iand_imm(b, mirror_uv, 1 << c));

      /* First footprint texel, unwrapped, then reduced mod 2n. */
      nir_def *first = nir_ffma(b, coord, n, nir_i2f32(b, offset));
      first = nir_ffloor(b, nir_fadd_imm(b, first, -0.5f));
      nir_def *period =
         nir_ffloor(b, nir_fdiv(b, nir_fadd_imm(b, first, 0.5f), two_n));
      nir_def *m = nir_fsub(b, first, nir_fmul(b, period, two_n));
      nir_def *odd = nir_fge(b, m, n);

      /* Centre of the pair in period 0; an edge pair stays inside the edge. */
      nir_def *centre = nir_bcsel(b,
                                  odd,
                                  nir_fsub(b, nir_fadd_imm(b, two_n, -1.0f), m),
                                  nir_fadd_imm(b, m, 1.0f));
      centre = nir_fclamp(b,
                          centre,
                          nir_imm_float(b, 0.25f),
                          nir_fadd_imm(b, n, -0.25f));

      coords[c] = nir_bcsel(b, is_mirror, nir_fdiv(b, centre, n), coord);
      offsets[c] = nir_bcsel(b, is_mirror, nir_imm_int(b, 0), offset);
      swap[c] = nir_iand(b, is_mirror, odd);
   }

   params->coords = nir_vec(b, coords, 2);
   if (params->offset)
      params->offset = nir_vec(b, offsets, 2);
}

static nir_def *
swap_tex_gather_pairs(nir_builder *b, nir_def *result, nir_def *swap[2])
{
   /* Result is (i0j1, i1j1, i1j0, i0j0): swap i0/i1, then j0/j1. */
   static const unsigned swiz[2][4] = { { 1, 0, 3, 2 }, { 3, 2, 1, 0 } };

   for (unsigned c = 0; c < 2; ++c) {
      result = nir_bcsel(b,
                         swap[c],
                         nir_swizzle(b, result, swiz[c], 4),
                         result);
   }

   return result;
}

static nir_def *lower_tex_shadow(nir_builder *b,
                                 nir_def *data,
                                 nir_def *comparator,
                                 nir_def *compare_op)
{
   nir_def *result_comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned u = 0; u < data->num_components; ++u) {
      result_comps[u] =
         nir_alphatst_pco(b, nir_channel(b, data, u), comparator, compare_op);
   }

   return nir_vec(b, result_comps, data->num_components);
}

/* Sample with the black-border sampler state instead of the white one. */
#define PCO_TEX_FLAG_BORDER0 (1u << 31)
/* Coords are (s, t, face[, cube layer]): sample one cube face as 2D. */
#define PCO_TEX_FLAG_CUBE_FACE (1u << 30)
/* The seamless side of that branch; not lowered again. */
#define PCO_TEX_FLAG_SEAMLESS_DONE (1u << 29)

static inline enum gl_access_qualifier tex_access(const nir_tex_instr *tex)
{
   return (enum gl_access_qualifier)(tex->backend_flags &
                                     ~(PCO_TEX_FLAG_BORDER0 |
                                       PCO_TEX_FLAG_CUBE_FACE |
                                       PCO_TEX_FLAG_SEAMLESS_DONE));
}

static nir_tex_instr *clone_tex(nir_builder *b, nir_tex_instr *tex, bool border0)
{
   nir_tex_instr *clone = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   if (border0)
      clone->backend_flags |= PCO_TEX_FLAG_BORDER0;
   nir_builder_instr_insert(b, &clone->instr);
   return clone;
}

/* Cube face selection (Vulkan "Cube Map Face Selection"): returns
 * (s, t, face) with s and t in [0, 1] on the selected face.
 */
static nir_def *cube_face_coords(nir_builder *b, nir_def *dir)
{
   nir_def *x = nir_channel(b, dir, 0);
   nir_def *y = nir_channel(b, dir, 1);
   nir_def *z = nir_channel(b, dir, 2);
   nir_def *ax = nir_fabs(b, x);
   nir_def *ay = nir_fabs(b, y);
   nir_def *az = nir_fabs(b, z);

   nir_def *is_x = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
   nir_def *is_y = nir_iand(b, nir_inot(b, is_x), nir_fge(b, ay, az));

   nir_def *px = nir_fge_imm(b, x, 0.0f);
   nir_def *py = nir_fge_imm(b, y, 0.0f);
   nir_def *pz = nir_fge_imm(b, z, 0.0f);

   nir_def *sc_x = nir_bcsel(b, px, nir_fneg(b, z), z);
   nir_def *sc_z = nir_bcsel(b, pz, x, nir_fneg(b, x));
   nir_def *tc_y = nir_bcsel(b, py, z, nir_fneg(b, z));

   nir_def *sc = nir_bcsel(b, is_x, sc_x, nir_bcsel(b, is_y, x, sc_z));
   nir_def *tc = nir_bcsel(b, is_y, tc_y, nir_fneg(b, y));
   nir_def *ma = nir_bcsel(b, is_x, ax, nir_bcsel(b, is_y, ay, az));

   nir_def *face_x = nir_bcsel(b, px, nir_imm_int(b, 0), nir_imm_int(b, 1));
   nir_def *face_y = nir_bcsel(b, py, nir_imm_int(b, 2), nir_imm_int(b, 3));
   nir_def *face_z = nir_bcsel(b, pz, nir_imm_int(b, 4), nir_imm_int(b, 5));
   nir_def *face =
      nir_bcsel(b, is_x, face_x, nir_bcsel(b, is_y, face_y, face_z));

   nir_def *rcp = nir_fdiv(b, nir_imm_float(b, 0.5f), ma);
   nir_def *s = nir_ffma(b, sc, rcp, nir_imm_float(b, 0.5f));
   nir_def *t = nir_ffma(b, tc, rcp, nir_imm_float(b, 0.5f));

   return nir_vec3(b, s, t, nir_i2f32(b, face));
}

/* The TPU always filters across cube faces (the sampler word's edge bit is
 * inert; the CR_TPU one is per job). A non-seamless sampler, flagged by that
 * sampler bit, takes the cube LOD and samples the selected face as 2D.
 */
static bool lower_nonseamless_cube(nir_builder *b,
                                   nir_tex_instr *tex,
                                   void *cb_data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE ||
       (tex->backend_flags &
        (PCO_TEX_FLAG_CUBE_FACE | PCO_TEX_FLAG_SEAMLESS_DONE)))
      return false;

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_tg4:
      break;
   default:
      return false;
   }

   unsigned smp_desc_set;
   unsigned smp_binding;
   pco_unpack_desc(tex->sampler_index, &smp_desc_set, &smp_binding);
   if (smp_desc_set == PCO_POINT_SAMPLER || smp_desc_set == PCO_IA_SAMPLER)
      return false;

   nir_def *smp_elem = get_src_def(tex, nir_tex_src_backend2);
   if (!smp_elem)
      smp_elem = nir_imm_int(b, 0);

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *smp_state = nir_load_smp_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               smp_elem,
                                               .desc_set = smp_desc_set,
                                               .binding = smp_binding,
                                               .flags = 0);
   nir_def *nonseamless =
      nir_ine_imm(b, nir_iand_imm(b, nir_channel(b, smp_state, 3), 1u << 31), 0);

   nir_push_if(b, nonseamless);
   nir_def *face_def;
   {
      nir_tex_instr *face = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      face->backend_flags |= PCO_TEX_FLAG_CUBE_FACE;
      nir_builder_instr_insert(b, &face->instr);
      b->cursor = nir_before_instr(&face->instr);

      int coord_idx = nir_tex_instr_src_index(face, nir_tex_src_coord);
      nir_def *coord = face->src[coord_idx].src.ssa;
      nir_def *fc = cube_face_coords(b, coord);
      if (tex->is_array)
         fc = nir_vec4(b, nir_channel(b, fc, 0), nir_channel(b, fc, 1),
                       nir_channel(b, fc, 2), nir_channel(b, coord, 3));

      if (tex->op == nir_texop_tex || tex->op == nir_texop_txb) {
         nir_def *lod;
         if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
            nir_tex_instr *query = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
            query->op = nir_texop_lod;
            query->is_shadow = false;
            query->is_new_style_shadow = false;
            query->dest_type = nir_type_float32;
            query->def.num_components = 2;
            nir_builder_instr_insert(b, &query->instr);
            int qidx = nir_tex_instr_src_index(query, nir_tex_src_bias);
            if (qidx >= 0)
               nir_tex_instr_remove_src(query, qidx);
            qidx = nir_tex_instr_src_index(query, nir_tex_src_comparator);
            if (qidx >= 0)
               nir_tex_instr_remove_src(query, qidx);
            lod = nir_channel(b, &query->def, 1);
         } else {
            lod = nir_imm_float(b, 0.0f);
         }

         int bias_idx = nir_tex_instr_src_index(face, nir_tex_src_bias);
         if (bias_idx >= 0) {
            lod = nir_fadd(b, lod, face->src[bias_idx].src.ssa);
            nir_tex_instr_remove_src(face, bias_idx);
         }
         face->op = nir_texop_txl;
         nir_tex_instr_add_src(face, nir_tex_src_lod, lod);
      }

      coord_idx = nir_tex_instr_src_index(face, nir_tex_src_coord);
      nir_src_rewrite(&face->src[coord_idx].src, fc);
      b->cursor = nir_after_instr(&face->instr);
      face_def = &face->def;
   }
   nir_push_else(b, NULL);
   nir_def *cube_def;
   {
      nir_tex_instr *cube = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      cube->backend_flags |= PCO_TEX_FLAG_SEAMLESS_DONE;
      nir_builder_instr_insert(b, &cube->instr);
      cube_def = &cube->def;
   }
   nir_pop_if(b, NULL);

   nir_def_rewrite_uses(&tex->def, nir_if_phi(b, face_def, cube_def));
   nir_instr_remove(&tex->instr);
   return true;
}

bool pco_nir_lower_nonseamless_cube(nir_shader *shader, pco_data *data)
{
   /* Every cube sample would branch on its sampler. */
   if (shader->info.internal || !data->common.nonseamless_cube)
      return false;

   return nir_shader_tex_pass(shader,
                              lower_nonseamless_cube,
                              nir_metadata_none,
                              NULL);
}

/* A custom border colour of a compressed texture is sampled twice, with an
 * exact white and an exact black border, and the true border is blended in
 * from their difference; filtering is linear, so this is exact.
 */
static bool lower_tex_border(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_tg4:
      break;
   default:
      return false;
   }

   if (tex->is_shadow || tex->sampler_dim == GLSL_SAMPLER_DIM_BUF ||
       nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
      return false;

   unsigned smp_desc_set;
   unsigned smp_binding;
   pco_unpack_desc(tex->sampler_index, &smp_desc_set, &smp_binding);

   nir_def *smp_elem = get_src_def(tex, nir_tex_src_backend2);
   if (!smp_elem)
      smp_elem = nir_imm_int(b, 0);

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *meta = nir_load_smp_meta_pco(b,
                                         2,
                                         smp_elem,
                                         .desc_set = smp_desc_set,
                                         .binding = smp_binding,
                                         .component = PCO_SAMPLER_META_BORDER_RG);
   nir_def *blend = nir_ine_imm(b, nir_ior(b, nir_channel(b, meta, 0),
                                           nir_channel(b, meta, 1)), 0);

   /* The plain sample stays unconditional so the common path is one
    * straight-line sample; only the blend path adds the black-border one.
    */
   nir_def *white = &clone_tex(b, tex, false)->def;

   nir_push_if(b, blend);
   nir_def *blended;
   {
      nir_def *border = nir_vec4(b,
                                 nir_channel(b, nir_unpack_half_2x16(b, nir_channel(b, meta, 0)), 0),
                                 nir_channel(b, nir_unpack_half_2x16(b, nir_channel(b, meta, 0)), 1),
                                 nir_channel(b, nir_unpack_half_2x16(b, nir_channel(b, meta, 1)), 0),
                                 nir_channel(b, nir_unpack_half_2x16(b, nir_channel(b, meta, 1)), 1));
      nir_def *black = &clone_tex(b, tex, true)->def;

      if (tex->op == nir_texop_tg4) {
         /* Four texels of one component: a border texel differs between the
          * two samples.
          */
         nir_def *comp = nir_channel(b, border, tex->component);
         blended = nir_bcsel(b, nir_feq(b, white, black), white,
                             nir_replicate(b, comp, white->num_components));
      } else {
         /* flrp is already lowered at this point. */
         blended = nir_ffma(b,
                            nir_trim_vector(b, border, white->num_components),
                            nir_fsub(b, white, black), black);
      }
   }
   nir_pop_if(b, NULL);

   nir_def_rewrite_uses(&tex->def, nir_if_phi(b, blended, white));
   nir_instr_remove(&tex->instr);
   return true;
}

bool pco_nir_lower_tex_border(nir_shader *shader, pco_data *data)
{
   /* The driver's own shaders never sample with a custom border colour. */
   if (PCO_DEBUG(NO_BORDER_BLEND) || data->common.no_border_blend ||
       shader->info.internal) {
      return false;
   }

   return nir_shader_tex_pass(shader, lower_tex_border, nir_metadata_none, NULL);
}

/**
 * \brief Lowers a texture instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] instr NIR texture instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
/* The shared register a sample LOD value can be read from, if any: a
 * compile-time constant gets a slot of its own, a push constant or promoted
 * uniform buffer dword is already there. Anything else is per pixel.
 */
/* After I/O lowering a UBO load names its descriptor as a packed constant,
 * as translation reads it: look the promoted range up the same way.
 */
static bool ubo_load_promoted_packed(const pco_common_data *common,
                                     const nir_intrinsic_instr *intr)
{
   if (!nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]) ||
       intr->def.bit_size != 32)
      return false;

   unsigned desc_set, binding;
   pco_unpack_desc(nir_src_comp_as_uint(intr->src[0], 0), &desc_set, &binding);
   unsigned elem = nir_src_comp_as_uint(intr->src[0], 1);
   unsigned byte_offset = nir_src_as_uint(intr->src[1]);
   if (byte_offset % 4)
      return false;
   unsigned offset = byte_offset / 4;

   const pco_promoted_ubo_data *promoted = &common->promoted_ubos;
   for (unsigned u = 0; u < promoted->count; ++u) {
      const pco_promoted_ubo *ubo = &promoted->ubos[u];
      if (ubo->count && ubo->desc_set == desc_set && ubo->binding == binding &&
          ubo->elem == elem) {
         return offset >= ubo->offset &&
                offset + intr->def.num_components <= ubo->offset + ubo->count;
      }
   }
   return false;
}

static bool shared_lod_ref(nir_def *v, pco_common_data *common, uint32_t *ref)
{
   nir_scalar s = nir_scalar_resolved(v, 0);

   if (nir_scalar_is_const(s)) {
      uint32_t bits = nir_scalar_as_uint(s);
      pco_lod_const_data *consts = &common->lod_consts;
      unsigned slot;
      for (slot = 0; slot < consts->range.count; ++slot)
         if (consts->vals[slot] == bits)
            break;

      if (slot == consts->range.count) {
         if (slot == PCO_MAX_LOD_CONSTS)
            return false;
         consts->vals[consts->range.count++] = bits;
      }

      *ref = PCO_SHARED_LOD_REF(PCO_SHARED_LOD_CONST, slot);
      return true;
   }

   if (!nir_scalar_is_intrinsic(s))
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(s.def));
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      if (!nir_src_is_const(intr->src[0]))
         return false;
      *ref = PCO_SHARED_LOD_REF(PCO_SHARED_LOD_PUSH, 0);
      return true;

   case nir_intrinsic_load_ubo:
      if (!pco_nir_ubo_load_is_promoted(common, intr) &&
          !ubo_load_promoted_packed(common, intr)) {
         return false;
      }
      *ref = PCO_SHARED_LOD_REF(PCO_SHARED_LOD_UBO, 0);
      return true;

   default:
      return false;
   }
}

/* A uniform LOD or bias is read from a shared register instead of the
 * per-pixel LOD word. Address-override samples keep the per-pixel word: the
 * TPU samples the wrong texels with a shared LOD there.
 */
static void choose_shared_lod(nir_builder *b,
                              pco_smp_params *params,
                              pco_common_data *common)
{
   if (PCO_DEBUG(PPLOD) || PCO_DEBUG(NO_SHARED_LOD) || params->lod_zero ||
       params->lod_ddx || params->addr_lo) {
      return;
   }

   nir_def *v = params->lod_bias ? params->lod_bias : params->lod_replace;
   if (!v)
      return;

   uint32_t ref;
   if (!shared_lod_ref(v, common, &ref))
      return;

   params->lod_shared = true;
   params->lod_shared_ref = ref;
}

static bool lower_tex(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   unsigned tex_desc_set;
   unsigned tex_binding;
   pco_unpack_desc(tex->texture_index, &tex_desc_set, &tex_binding);

   unsigned smp_desc_set;
   unsigned smp_binding;
   pco_unpack_desc(tex->sampler_index, &smp_desc_set, &smp_binding);

   /* 2D arrays index layers in the TPU; others add the layer to the address. */
   bool hw_array_support = PVR_HAS_FEATURE(dev_info, tpu_array_textures) &&
                           tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                           !PCO_DEBUG(TAO_ARRAY);
   bool hw_int_support =
      PCO_DEBUG(INT_SMP)
         ? PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)
         : false;

   b->cursor = nir_before_instr(&tex->instr);

   /* Process tex sources, build up the smp flags and data words. */
   BITSET_DECLARE(tex_src_set, nir_num_tex_src_types) = { 0 };
   nir_def *tex_srcs[nir_num_tex_src_types];
   pco_smp_params params = {
      .dest_type = tex->dest_type,
      .sampler_dim = tex->sampler_dim,
   };

   for (unsigned s = 0; s < nir_num_tex_src_types; ++s)
      if ((tex_srcs[s] = get_src_def(tex, s)) != NULL)
         BITSET_SET(tex_src_set, s);

   nir_def *tex_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend1)) {
      tex_elem = tex_srcs[nir_tex_src_backend1];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend1);
   }

   nir_def *smp_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend2)) {
      smp_elem = tex_srcs[nir_tex_src_backend2];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend2);
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               tex_elem,
                                               .desc_set = tex_desc_set,
                                               .binding = tex_binding);

   nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                             PCO_IMAGE_META_COUNT,
                                             tex_elem,
                                             .desc_set = tex_desc_set,
                                             .binding = tex_binding);

   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod)
      return lower_tex_query_basic(b, tex, tex_state, tex_meta, data);

   /* An explicit LOD of zero or a fetch from level zero samples through a
    * sampler state that pins the LOD, without the per-pixel LOD word.
    */
   int lod_src = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   bool lod_zero =
      !PCO_DEBUG(PPLOD) &&
      (tex->op == nir_texop_txl || tex->op == nir_texop_txf) &&
      lod_src >= 0 && nir_src_is_const(tex->src[lod_src].src) &&
      nir_src_as_uint(tex->src[lod_src].src) == 0 &&
      nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0 &&
      nir_tex_instr_src_index(tex, nir_tex_src_ms_index) < 0 &&
      (!tex->is_array || hw_array_support) &&
      !(data->common.sampler_2d_view_of_3d &&
        tex->sampler_dim == GLSL_SAMPLER_DIM_2D) &&
      !(tex->backend_flags & (PCO_TEX_FLAG_BORDER0 | PCO_TEX_FLAG_CUBE_FACE));

   /* The driver's own samplers have no variants; theirs are fixed states. */
   const bool internal_smp = smp_desc_set == PCO_POINT_SAMPLER ||
                             smp_desc_set == PCO_IA_SAMPLER;
   if (internal_smp && tex->op != nir_texop_txf)
      lod_zero = false;

   /* The second point sampler state pins the LOD at zero. */
   if (lod_zero && smp_desc_set == PCO_POINT_SAMPLER)
      smp_elem = nir_imm_int(b, 1);

   unsigned smp_variant = (tex->op == nir_texop_tg4) |
                          ((tex->backend_flags & PCO_TEX_FLAG_BORDER0) ? 2 : 0);
   if (lod_zero && !internal_smp)
      smp_variant = tex->op == nir_texop_txf ? 5 : 4;
   else if (tex->op == nir_texop_txf && smp_desc_set != PCO_POINT_SAMPLER &&
            smp_desc_set != PCO_IA_SAMPLER)
      smp_variant = 6;

   nir_def *smp_state =
      nir_load_smp_state_pco(b,
                             ROGUE_NUM_TEXSTATE_DWORDS,
                             smp_elem,
                             .desc_set = smp_desc_set,
                             .binding = smp_binding,
                             .flags = smp_variant);

   params.tex_state = tex_state;
   params.smp_state = smp_state;

   bool is_cube_array = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
                        tex->is_array;

   if (tex->backend_flags & PCO_TEX_FLAG_CUBE_FACE) {
      nir_def *coord = tex_srcs[nir_tex_src_coord];
      nir_def *layer = nir_f2i32(b, nir_channel(b, coord, 2));
      if (tex->is_array) {
         nir_def *cube = nir_f2i32_rtne(b, nir_channel(b, coord, 3));
         cube = nir_iclamp(b, cube, nir_imm_int(b, 0),
                           usclib_tex_state_array_max(b, tex_state));
         layer = nir_iadd(b, layer, nir_imul_imm(b, cube, 6));
      }

      nir_def *offset =
         nir_imul(b, layer, nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE));
      nir_def *base = usclib_tex_state_address(b, tex_state);
      nir_def *addr = nir_uadd64_32(b, nir_channel(b, base, 0),
                                    nir_channel(b, base, 1), offset);
      params.addr_lo = nir_channel(b, addr, 0);
      params.addr_hi = nir_channel(b, addr, 1);

      params.tex_state = nir_load_tex_state_pco(b,
                                                ROGUE_NUM_TEXSTATE_DWORDS,
                                                tex_elem,
                                                .desc_set = tex_desc_set,
                                                .binding = tex_binding,
                                                .flags = 1);

      tex_srcs[nir_tex_src_coord] = nir_trim_vector(b, coord, 2);
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->is_array = false;
      params.sampler_dim = tex->sampler_dim;
      is_cube_array = false;
      data->common.uses.usclib = true;
   }
   bool is_2d_view_of_3d = false;

   /* A buffer fetch past the view's last texel reads zero. */
   nir_def *buf_in_bounds = NULL;

   /* Special case, override buffers to be 2D. */
   if ((tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      assert(!tex_src_is_float(tex, nir_tex_src_coord));

      nir_def *buf_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                tex_elem,
                                                .desc_set = tex_desc_set,
                                                .binding = tex_binding);
      buf_in_bounds =
         nir_ult(b,
                 tex_srcs[nir_tex_src_coord],
                 nir_channel(b, buf_meta, PCO_IMAGE_META_BUFFER_ELEMS));

      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      params.sampler_dim = tex->sampler_dim;
      tex_srcs[nir_tex_src_coord] = nir_vec2(
         b,
         nir_umod_imm(b, tex_srcs[nir_tex_src_coord], PVR_BUFFER_VIEW_WIDTH),
         nir_udiv_imm(b, tex_srcs[nir_tex_src_coord], PVR_BUFFER_VIEW_WIDTH));
   } else if (data->common.sampler_2d_view_of_3d && tex->op != nir_texop_lod &&
              tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array) {
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      params.sampler_dim = tex->sampler_dim;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                tex_elem,
                                                .desc_set = tex_desc_set,
                                                .binding = tex_binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      if (tex_src_is_float(tex, nir_tex_src_coord))
         z_slice = nir_i2f32(b, z_slice);

      tex_srcs[nir_tex_src_coord] =
         nir_pad_vector(b, tex_srcs[nir_tex_src_coord], 3);
      tex_srcs[nir_tex_src_coord] =
         nir_vector_insert_imm(b, tex_srcs[nir_tex_src_coord], z_slice, 2);

      is_2d_view_of_3d = true;
   }

   assert((BITSET_TEST(tex_src_set, nir_tex_src_bias) +
           BITSET_TEST(tex_src_set, nir_tex_src_lod) +
           BITSET_TEST(tex_src_set, nir_tex_src_ddx)) < 2);

   bool lod_set = false;
   if (BITSET_TEST(tex_src_set, nir_tex_src_bias)) {
      params.lod_bias = tex_src_is_float(tex, nir_tex_src_bias)
                           ? tex_srcs[nir_tex_src_bias]
                           : nir_i2f32(b, tex_srcs[nir_tex_src_bias]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_bias);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_lod)) {
      params.lod_replace = tex_src_is_float(tex, nir_tex_src_lod)
                              ? tex_srcs[nir_tex_src_lod]
                              : nir_i2f32(b, tex_srcs[nir_tex_src_lod]);
      params.lod_zero = lod_zero;

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_lod);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_ddx)) {
      assert(BITSET_TEST(tex_src_set, nir_tex_src_ddy));
      assert(tex_src_is_float(tex, nir_tex_src_ddx) &&
             tex_src_is_float(tex, nir_tex_src_ddy));

      params.lod_ddx = tex_srcs[nir_tex_src_ddx];
      params.lod_ddy = tex_srcs[nir_tex_src_ddy];

      if (is_2d_view_of_3d) {
         params.lod_ddx = nir_pad_vector(b, params.lod_ddx, 3);
         params.lod_ddx =
            nir_vector_insert_imm(b, params.lod_ddx, nir_imm_int(b, 0), 2);

         params.lod_ddy = nir_pad_vector(b, params.lod_ddy, 3);
         params.lod_ddy =
            nir_vector_insert_imm(b, params.lod_ddy, nir_imm_int(b, 0), 2);
      }

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddx);
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddy);
   }

   /* Disable integer coordinate support if LOD is present due to lack of
    * clamping in this scenario.
    */
   if (lod_set)
      hw_int_support = false;

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   process_coords(b,
                  tex->is_array && tex->op != nir_texop_lod,
                  tex_src_is_float(tex, nir_tex_src_coord),
                  tex_srcs[nir_tex_src_coord],
                  &float_coords,
                  &int_coords,
                  &float_array_index,
                  &int_array_index);

   bool use_int_coords = !tex_src_is_float(tex, nir_tex_src_coord) &&
                         hw_int_support;

   /* robustImageAccess2: a fetch outside the level or the view reads zero. */
   if (data->common.robust_image2 &&
       (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_BUF && int_coords) {
      unsigned dims = glsl_get_sampler_dim_coordinate_components(tex->sampler_dim);
      nir_def *lod = tex_srcs[nir_tex_src_lod] ? tex_srcs[nir_tex_src_lod]
                                               : nir_imm_int(b, 0);
      nir_def *size = usclib_tex_state_size(b,
                                            tex_state,
                                            nir_imm_int(b, dims),
                                            nir_imm_int(b, tex->sampler_dim),
                                            nir_imm_false(b),
                                            nir_imm_false(b),
                                            lod);
      nir_def *fetch = nir_trim_vector(b, int_coords, dims);
      if (tex_srcs[nir_tex_src_offset])
         fetch = nir_iadd(b, fetch,
                          nir_trim_vector(b, tex_srcs[nir_tex_src_offset], dims));
      nir_def *ok = nir_ball(b, nir_ult(b, fetch, nir_trim_vector(b, size, dims)));
      ok = nir_iand(b, ok, nir_ult(b, lod, usclib_tex_state_levels(b, tex_state)));
      buf_in_bounds = buf_in_bounds ? nir_iand(b, buf_in_bounds, ok) : ok;
      data->common.uses.usclib = true;
   }

   params.int_mode = use_int_coords,

   assert(BITSET_TEST(tex_src_set, nir_tex_src_coord));
   if (BITSET_TEST(tex_src_set, nir_tex_src_coord)) {
      params.coords = use_int_coords ? int_coords : float_coords;
      BITSET_CLEAR(tex_src_set, nir_tex_src_coord);
   }

   nir_def *proj = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_projector)) {
      assert(tex_src_is_float(tex, nir_tex_src_projector));
      proj = tex_srcs[nir_tex_src_projector];
      params.proj = use_int_coords ? nir_f2i32(b, proj) : proj;
      BITSET_CLEAR(tex_src_set, nir_tex_src_projector);
   }

   if (tex->op == nir_texop_tg4) {
      assert(!lod_set);
      params.lod_replace = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (!lod_set && is_2d_view_of_3d) {
      params.lod_bias = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (tex->is_array && tex->op != nir_texop_lod) {
      /* A fetch from a layer past the view reads zero (robustImageAccess). */
      if (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) {
         nir_def *layer_ok =
            nir_ult(b,
                    int_array_index,
                    nir_iadd_imm(b, usclib_tex_state_array_max(b, tex_state), 1));
         buf_in_bounds =
            buf_in_bounds ? nir_iand(b, buf_in_bounds, layer_ok) : layer_ok;
         data->common.uses.usclib = true;
      }

      if (hw_array_support) {
         /* The TPU takes the layer as a float. */
         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         nir_def *array_index =
            nir_iclamp(b, int_array_index, nir_imm_int(b, 0), array_max);
         params.array_index = nir_i2f32(b, array_index);
         data->common.uses.usclib = true;
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);
         if (is_cube_array)
            array_index = nir_imul_imm(b, array_index, 6);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   tex_elem,
                                                   .desc_set = tex_desc_set,
                                                   .binding = tex_binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_offset)) {
      params.offset = tex_srcs[nir_tex_src_offset];
      BITSET_CLEAR(tex_src_set, nir_tex_src_offset);
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_ms_index)) {
      params.ms_index = tex_srcs[nir_tex_src_ms_index];
      BITSET_CLEAR(tex_src_set, nir_tex_src_ms_index);
   }

   /* Shadow comparator. */
   nir_def *comparator = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_comparator)) {
      comparator = tex_srcs[nir_tex_src_comparator];

      if (proj)
         comparator = nir_fdiv(b, comparator, proj);

      BITSET_CLEAR(tex_src_set, nir_tex_src_comparator);
   }

   assert(BITSET_IS_EMPTY(tex_src_set));

   nir_def *result;
   nir_intrinsic_instr *smp;
   switch (tex->op) {
   case nir_texop_lod:
      params.sample_coeffs = true;
      smp = pco_emit_nir_smp(b, &params);
      result =
         lower_tex_query_lod(b, float_coords, &smp->def, &params, data, ctx);
      break;

   case nir_texop_txf:
   case nir_texop_txf_ms:
      params.nncoords = !use_int_coords;
      FALLTHROUGH;

   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl: {
      /* Only the channels the shader reads come back from the TPU; trailing
       * unread channels are neither returned nor given registers.
       */
      unsigned read = nir_def_components_read(&tex->def);
      params.sample_components =
         read ? MIN2(util_last_bit(read), tex->def.num_components)
              : tex->def.num_components;
      /* Internal shaders lay out their own shared registers. */
      if (!b->shader->info.internal)
         choose_shared_lod(b, &params, &data->common);
      smp = pco_emit_nir_smp(b, &params);
      result = &smp->def;
      if (result->num_components < tex->def.num_components)
         result = nir_pad_vector(b, result, tex->def.num_components);
      break;
   }

   case nir_texop_tg4:
      params.sample_raw = true;
      params.sample_components = tex->component + 1;
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D) {
         smp = pco_emit_nir_smp(b, &params);
         result = lower_tex_gather(b, tex, &smp->def);
         break;
      }

      /* Only mirrored samplers pay for the remap; smp in both arms keeps
       * this a real branch.
       */
      nir_def *mirror_uv =
         nir_load_smp_meta_pco(b,
                               1,
                               smp_elem,
                               .desc_set = smp_desc_set,
                               .binding = smp_binding,
                               .component = PCO_SAMPLER_META_MIRROR_UV);

      nir_push_if(b, nir_ine_imm(b, mirror_uv, 0));
      {
         pco_smp_params mirror_params = params;
         nir_def *size = usclib_tex_state_size(b,
                                               tex_state,
                                               nir_imm_int(b, 2),
                                               nir_imm_int(b, tex->sampler_dim),
                                               nir_imm_false(b),
                                               nir_imm_false(b),
                                               nir_imm_int(b, 0));
         data->common.uses.usclib = true;

         nir_def *gather_swap[2];
         lower_tex_gather_mirror(b, &mirror_params, mirror_uv, size, gather_swap);

         nir_intrinsic_instr *mirror_smp = pco_emit_nir_smp(b, &mirror_params);
         nir_intrinsic_set_access(mirror_smp, tex_access(tex));
         result = lower_tex_gather(b, tex, &mirror_smp->def);
         result = swap_tex_gather_pairs(b, result, gather_swap);
      }
      nir_push_else(b, NULL);
      nir_def *plain_result;
      {
         smp = pco_emit_nir_smp(b, &params);
         plain_result = lower_tex_gather(b, tex, &smp->def);
      }
      nir_pop_if(b, NULL);
      result = nir_if_phi(b, result, plain_result);
      break;

   default:
      UNREACHABLE("");
   }

   nir_intrinsic_set_access(smp, tex_access(tex));

   if (tex->is_shadow) {
      nir_def *compare_op =
         nir_load_smp_meta_pco(b,
                               1,
                               smp_elem,
                               .desc_set = smp_desc_set,
                               .binding = smp_binding,
                               .component = PCO_SAMPLER_META_COMPARE_OP);

      /*
       * From the Vulkan 1.4.339 spec, 17.2.4. Depth Compare Operation:
       *
       * "If the image being sampled has an unsigned normalized fixed-point
       * format, then Dref is clamped to [0,1] before the compare operation."
       *
       * -> Clamp the comparator to the range 0.0 - 1.0 for unorm formats.
       */

      nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
      nir_def *is_unorm =
         nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_UNORM_OFFSET, 1);
      is_unorm = nir_ine_imm(b, is_unorm, 0);

      comparator = nir_bcsel(b, is_unorm, nir_fsat(b, comparator), comparator);

      result = lower_tex_shadow(b, result, comparator, compare_op);
   }

   if (buf_in_bounds) {
      result = nir_bcsel(b,
                         buf_in_bounds,
                         result,
                         oob_texel(b,
                                   tex_desc_set,
                                   tex_binding,
                                   tex_elem,
                                   result,
                                   nir_alu_type_get_base_type(tex->dest_type)));
   }

   nir_def_rewrite_uses(&tex->def, result);
   return true;
}

/**
 * \brief Texture lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \param[in] ctx PCO compiler context.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_tex(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   return nir_shader_tex_pass(shader,
                              lower_tex,
                              nir_metadata_none,
                              &state);
}

static enum util_format_type nir_type_to_util_type(nir_alu_type nir_type)
{
   switch (nir_alu_type_get_base_type(nir_type)) {
   case nir_type_int:
      return UTIL_FORMAT_TYPE_SIGNED;

   case nir_type_uint:
      return UTIL_FORMAT_TYPE_UNSIGNED;

   case nir_type_float:
      return UTIL_FORMAT_TYPE_FLOAT;

   default:
      break;
   }

   UNREACHABLE("Unsupported nir_alu_type.");
}

static enum pipe_format nir_type_to_pipe_format(nir_alu_type nir_type,
                                                unsigned num_components)
{
   enum util_format_type format_type = nir_type_to_util_type(nir_type);
   unsigned bits = nir_alu_type_get_type_size(nir_type);
   bool pure_integer = format_type != UTIL_FORMAT_TYPE_FLOAT;

   return util_format_get_array(format_type,
                                bits,
                                num_components,
                                false,
                                pure_integer);
}

struct nonatomic_ctx {
   unsigned desc_set;
   unsigned binding;
   bool has_nonatomic_io;
};

static bool check_nonatomic_io(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      break;

   default:
      return false;
   }

   struct nonatomic_ctx *ctx = cb_data;

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);
   if (desc_set != ctx->desc_set)
      return false;

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);
   if (binding != ctx->binding)
      return false;

   ctx->has_nonatomic_io = true;

   return false;
}

static bool
image_desc_has_nonatomic_io(nir_shader *shader, unsigned desc_set, unsigned binding)
{
   struct nonatomic_ctx ctx = {
      .desc_set = desc_set,
      .binding = binding,
      .has_nonatomic_io = false,
   };

   nir_shader_intrinsics_pass(shader,
                              check_nonatomic_io,
                              nir_metadata_none,
                              &ctx);

   return ctx.has_nonatomic_io;
}

/* Image atomics run in the MCU, which TPU loads and stores bypass; coherent
 * 32-bit texels are read and written with DMA so all three meet there.
 */
static bool image_needs_dma(nir_intrinsic_instr *intr)
{
   if (!(nir_intrinsic_access(intr) & (ACCESS_COHERENT | ACCESS_VOLATILE)))
      return false;

   enum pipe_format format = nir_intrinsic_format(intr);
   if (format != PIPE_FORMAT_R32_UINT && format != PIPE_FORMAT_R32_SINT &&
       format != PIPE_FORMAT_R32_FLOAT)
      return false;

   unsigned bit_size = intr->intrinsic == nir_intrinsic_image_deref_store
                          ? intr->src[3].ssa->bit_size
                          : intr->def.bit_size;
   return bit_size == 32;
}

/* A lone channel packed as F111110 lands as an 11-bit float in the low bits;
 * the 10-bit B field has the same exponent and one mantissa bit fewer.
 */
static nir_def *f11_to_f10(nir_builder *b, nir_def *f11)
{
   return nir_ushr_imm(b, f11, 1);
}

/* A lone channel packs as the format's first (10-bit) field; the write keeps
 * word 3's low two bits, so alpha is converted to two bits here.
 */
static nir_def *a2_from_float(nir_builder *b, nir_def *a, bool snorm)
{
   if (snorm) {
      a = nir_fmin(b, nir_fmax(b, a, nir_imm_float(b, -1.0f)), nir_imm_float(b, 1.0f));
      return nir_iand_imm(b, nir_f2i32(b, nir_fround_even(b, a)), 0x3);
   }

   return nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, a), 3.0)));
}

/* Float image atomics have no MCU op: compare-and-swap until the word holds
 * the expected value. The first guess is zero, which saves a load.
 */
static nir_def *emit_float_image_atomic(nir_builder *b,
                                        nir_intrinsic_instr *intr,
                                        nir_def *addr_lo,
                                        nir_def *addr_hi,
                                        nir_def *data)
{
   assert(intr->def.num_components == 1 && intr->def.bit_size == 32);

   nir_def *init = nir_imm_int(b, 0);
   nir_loop *loop = nir_push_loop(b);
   nir_def *xchg;
   {
      nir_phi_instr *phi = nir_phi_instr_create(b->shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, nir_def_block(init), init);
      nir_def *before = &phi->def;

      nir_def *expected =
         nir_build_alu2(b,
                        nir_atomic_op_to_alu(nir_intrinsic_atomic_op(intr)),
                        before,
                        data);
      nir_alu_instr *alu = nir_def_as_alu(expected);
      alu->fp_math_ctrl =
         nir_op_valid_fp_math_ctrl(alu->op, nir_fp_no_fast_math);

      xchg = nir_global_atomic_swap_pco(
         b,
         1,
         nir_vec4(b, addr_lo, addr_hi, before, expected),
         .access = nir_intrinsic_access(intr),
         .atomic_op = nir_atomic_op_cmpxchg);

      nir_break_if(b, nir_ieq(b, xchg, before));
      nir_phi_instr_add_src(phi, nir_loop_last_block(loop), xchg);
      b->cursor = nir_before_block(nir_loop_first_block(loop));
      nir_builder_instr_insert(b, &phi->instr);
   }
   nir_pop_loop(b, loop);

   return xchg;
}

static bool
lower_image(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   b->cursor = nir_before_instr(&intr->instr);

   bool ia = false;
   nir_def *lod = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
      lod = intr->src[3].ssa;
      break;

   case nir_intrinsic_image_deref_store:
      lod = intr->src[4].ssa;
      break;

   case nir_intrinsic_image_deref_size:
      lod = intr->src[1].ssa;
      break;

   case nir_intrinsic_image_deref_samples:
      break;

   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      lod = nir_imm_int(b, 0);
      break;

   case nir_intrinsic_image_deref_input_attachment_load:
   case nir_intrinsic_image_deref_depth_input_attachment_load:
   case nir_intrinsic_image_deref_stencil_input_attachment_load:
      ia = true;
      lod = nir_imm_int(b, 0);
      break;

   default:
      return false;
   }

   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);
   enum pipe_format format = nir_intrinsic_format(intr);

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);

   nir_def *elem = nir_channel(b, intr->src[0].ssa, 2);

   if (intr->intrinsic == nir_intrinsic_image_deref_samples) {
      nir_def *tex_state = nir_load_tex_state_pco(b,
                                                  ROGUE_NUM_TEXSTATE_DWORDS,
                                                  elem,
                                                  .desc_set = desc_set,
                                                  .binding = binding);
      nir_def_rewrite_uses(&intr->def, usclib_tex_state_samples(b, tex_state));
      data->common.uses.usclib = true;
      nir_instr_remove(&intr->instr);
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_image_deref_size) {
      if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(intr->def.num_components == 1);
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         nir_def *buf_elems =
            nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         nir_def_rewrite_uses(&intr->def, buf_elems);
         nir_instr_remove(&intr->instr);
         return true;
      }

      nir_def *tex_state = nir_load_tex_state_pco(b,
                                                  ROGUE_NUM_TEXSTATE_DWORDS,
                                                  elem,
                                                  .desc_set = desc_set,
                                                  .binding = binding);

      nir_def *num_comps = nir_imm_int(b, intr->def.num_components);
      nir_def *dim = nir_imm_int(b, image_dim);
      nir_def *is_array_ = nir_imm_bool(b, is_array);
      nir_def *is_image = nir_imm_bool(b, true);
      nir_def *size_comps = usclib_tex_state_size(b,
                                                  tex_state,
                                                  num_comps,
                                                  dim,
                                                  is_array_,
                                                  is_image,
                                                  lod);

      data->common.uses.usclib = true;

      nir_def *image_size =
         nir_trim_vector(b, size_comps, intr->def.num_components);

      if (data->common.image_sliced_view_of_3d &&
          image_dim == GLSL_SAMPLER_DIM_3D) {
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *z_slice_pck =
            nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
         nir_def *z_count =
            nir_ubitfield_extract_imm(b,
                                      z_slice_pck,
                                      PVR_SLICED_VIEW_COUNT_OFFSET,
                                      PVR_SLICED_VIEW_COUNT_LENGTH);
         image_size = nir_vector_insert_imm(b, image_size, z_count, 2);
      }

      nir_def_rewrite_uses(&intr->def, image_size);
      nir_instr_remove(&intr->instr);
      return true;
   }

   bool is_load = intr->intrinsic == nir_intrinsic_image_deref_load ||
      intr->intrinsic == nir_intrinsic_image_deref_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_depth_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_stencil_input_attachment_load;
   nir_alu_type type = nir_type_invalid;
   if (is_load)
      type = nir_intrinsic_dest_type(intr);
   else if (intr->intrinsic == nir_intrinsic_image_deref_store)
      type = nir_intrinsic_src_type(intr);

   bool msaa = image_dim == GLSL_SAMPLER_DIM_MS ||
               image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;

   nir_def *coords = intr->src[1].ssa;
   nir_def *sample_index = msaa ? intr->src[2].ssa : NULL;

   nir_def *write_data = intr->intrinsic == nir_intrinsic_image_deref_store
                            ? intr->src[3].ssa
                            : NULL;

   bool hw_array_support = false;
   bool hw_int_support =
      PCO_DEBUG(INT_SMP)
         ? PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)
         : false;

    if (data->common.image_sliced_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_3D) {
      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice_pck = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
      nir_def *z_offset =
         nir_ubitfield_extract_imm(b,
               z_slice_pck,
               PVR_SLICED_VIEW_OFFSET_OFFSET,
               PVR_SLICED_VIEW_OFFSET_LENGTH);

      nir_def *z = nir_channel(b, coords, 2);
      z = nir_iadd(b, z, z_offset);
      coords = nir_vector_insert_imm(b, coords, z, 2);
   }

   if (write_data) {
      assert(intr->num_components == 4);
      assert(write_data->num_components == 4);

      /* A declared format of 32 bits per channel needs no packing, and it is
       * what compilers emit when the source names none: the view may well be
       * narrower, so pack by the view's own format at run time.
       */
      if (format != PIPE_FORMAT_NONE &&
          format == nir_type_to_pipe_format(
                       type,
                       util_format_description(format)->nr_channels)) {
         format = PIPE_FORMAT_NONE;
      }

      if (format != PIPE_FORMAT_NONE) {
         const struct util_format_description *desc =
            util_format_description(format);

         enum pipe_format data_format =
            nir_type_to_pipe_format(type, desc->nr_channels);

         if (format != data_format) {
            bool scale = false;
            bool roundzero = false;
            bool split = false;
            enum pco_pck_format pck_format =
               pco_pipe_to_pck_format(format, &scale, &roundzero, &split);

            if (pck_format != ~0) {
               /* A scaled 16-bit pair pack puts channel 0 in both words. */
               if (split && !scale) {
                  nir_def *lower =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b0011),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);
                  nir_def *upper =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b1100),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);

                  write_data = nir_vec4(b,
                                        nir_channel(b, lower, 0),
                                        nir_channel(b, lower, 1),
                                        nir_channel(b, upper, 0),
                                        nir_channel(b, upper, 1));
               } else {
                  /* The write takes one word per channel, so each channel is
                   * converted on its own; a progressive pack over all four
                   * would leave every word holding channel 0.
                   */
                  nir_def *chan[4];
                  for (unsigned c = 0; c < 4; ++c)
                     chan[c] = nir_pck_prog_pco(b,
                                                nir_channel(b, write_data, c),
                                                nir_imm_int(b, pck_format),
                                                .scale = scale,
                                                .roundzero = roundzero);

                  /* The write takes B's 10 bits from word 2's low bits. */
                  if (pck_format == PCO_PCK_FORMAT_F111110)
                     chan[2] = f11_to_f10(b, chan[2]);

                  if (pck_format == PCO_PCK_FORMAT_U1010102 ||
                      pck_format == PCO_PCK_FORMAT_S1010102) {
                     chan[3] = a2_from_float(b, nir_channel(b, write_data, 3),
                                             pck_format == PCO_PCK_FORMAT_S1010102);
                  }

                  write_data = nir_vec4(b, chan[0], chan[1], chan[2], chan[3]);
               }
            }
         }
      } else {
         /* Formatless write. */
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
         nir_def *pck_format =
            nir_ubitfield_extract_imm(b,
                                      pck_info,
                                      PVR_PCK_INFO_FORMAT_OFFSET,
                                      PVR_PCK_INFO_FORMAT_LENGTH);
         nir_def *pck_skip = nir_ieq_imm(b, pck_format, PVR_PCK_FORMAT_INVALID);
         nir_def *pck_split =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SPLIT_OFFSET, 1);
         pck_split = nir_ine_imm(b, pck_split, 0);
         nir_def *pck_scale =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SCALE_OFFSET, 1);
         pck_scale = nir_ine_imm(b, pck_scale, 0);
         /* nir_def *pck_roundzero = nir_ubitfield_extract_imm(b, pck_info,
          * PVR_PCK_INFO_ROUNDZERO_OFFSET,
          * 1); */
         /* pck_roundzero = nir_ine_imm(b, pck_roundzero, 0); */

         /* TODO: ideally would like for only 4 regs to be used, since only one
          * of these code paths is going to be taken... look into conditional
          * execution instead
          */
         /* TODO: probably nicest to do this in uscgen? */

         /* One word per channel, as in the formatted path above. */
         nir_def *chan_scale[4], *chan_noscale[4];
         for (unsigned c = 0; c < 4; ++c) {
            chan_scale[c] = nir_pck_prog_pco(b,
                                             nir_channel(b, write_data, c),
                                             pck_format,
                                             .scale = true);
            chan_noscale[c] = nir_pck_prog_pco(b,
                                               nir_channel(b, write_data, c),
                                               pck_format,
                                               .scale = false);
         }
         chan_noscale[2] =
            nir_bcsel(b,
                      nir_ieq_imm(b, pck_format, PCO_PCK_FORMAT_F111110),
                      f11_to_f10(b, chan_noscale[2]),
                      chan_noscale[2]);

         nir_def *a_u2 = a2_from_float(b, nir_channel(b, write_data, 3), false);
         nir_def *a_s2 = a2_from_float(b, nir_channel(b, write_data, 3), true);
         chan_scale[3] = nir_bcsel(
            b,
            nir_ieq_imm(b, pck_format, PCO_PCK_FORMAT_U1010102),
            a_u2,
            nir_bcsel(b,
                      nir_ieq_imm(b, pck_format, PCO_PCK_FORMAT_S1010102),
                      a_s2,
                      chan_scale[3]));

         nir_def *write_data_scale = nir_vec(b, chan_scale, 4);
         nir_def *write_data_noscale = nir_vec(b, chan_noscale, 4);

         nir_def *split_lower_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b0011),
                             pck_format,
                             .scale = false);
         nir_def *split_upper_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b1100),
                             pck_format,
                             .scale = false);
         nir_def *write_data_split_noscale =
            nir_vec4(b,
                     nir_channel(b, split_lower_noscale, 0),
                     nir_channel(b, split_lower_noscale, 1),
                     nir_channel(b, split_upper_noscale, 0),
                     nir_channel(b, split_upper_noscale, 1));

         nir_def *write_data_unsplit =
            nir_bcsel(b, pck_scale, write_data_scale, write_data_noscale);

         /* Scaled 16-bit formats go one channel per word, as above. */
         nir_def *use_split = nir_iand(b, pck_split, nir_inot(b, pck_scale));

         write_data = nir_bcsel(
            b,
            pck_skip,
            write_data,
            nir_bcsel(b, use_split, write_data_split_noscale, write_data_unsplit));
      }
   }

   if (ia) {
      assert(!is_array);

      bool onchip = intr->src[0].ssa->num_components == 4;

      if (onchip) {
         unsigned ia_idx = nir_src_comp_as_uint(intr->src[0], 3);
         data->fs.uses.onchip_ia = true;
         nir_def *loaded_ia = nir_load_output(b,
                                              intr->def.num_components,
                                              intr->def.bit_size,
                                              nir_imm_int(b, 0),
                                              .base = ia_idx,
                                              .component = 0,
                                              .dest_type = nir_intrinsic_dest_type(intr),
                                              .io_semantics.location = FRAG_RESULT_COLOR,
                                              .io_semantics.num_slots = 1/*,
                                              .io_semantics.fb_fetch_output = true*/);
         nir_def_rewrite_uses(&intr->def, loaded_ia);
         nir_instr_remove(&intr->instr);
         return true;
      }
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               elem,
                                               .desc_set = desc_set,
                                               .binding = binding);

   unsigned num_coord_comps = nir_image_intrinsic_coord_components(intr);
   if (coords)
      coords = nir_trim_vector(b, coords, num_coord_comps);

   bool dma = (intr->intrinsic == nir_intrinsic_image_deref_load ||
               intr->intrinsic == nir_intrinsic_image_deref_store) &&
              image_needs_dma(intr) &&
              (image_dim == GLSL_SAMPLER_DIM_BUF || image_dim == GLSL_SAMPLER_DIM_1D ||
               image_dim == GLSL_SAMPLER_DIM_2D || image_dim == GLSL_SAMPLER_DIM_3D ||
               image_dim == GLSL_SAMPLER_DIM_CUBE);

   if (dma) {
      const unsigned blocksize = sizeof(uint32_t);
      nir_def *offset;
      nir_def *in_bounds;
      /* Addressed as the atomic path does: a cube is a 2D array. */
      enum glsl_sampler_dim dma_dim =
         image_dim == GLSL_SAMPLER_DIM_CUBE ? GLSL_SAMPLER_DIM_2D : image_dim;
      bool dma_array = is_array || image_dim == GLSL_SAMPLER_DIM_CUBE;

      if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         nir_def *buf_elems =
            nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         nir_def *texel = nir_channel(b, coords, 0);
         in_bounds = nir_ult(b, texel, buf_elems);
         offset = nir_imul_imm(b, texel, blocksize);
      } else {
         /* Out-of-bounds texels are skipped (robustImageAccess). */
         unsigned num_comps = (dma_dim == GLSL_SAMPLER_DIM_1D ? 1
                               : dma_dim == GLSL_SAMPLER_DIM_2D ? 2 : 3) +
                              dma_array;
         nir_def *bounds = usclib_tex_state_size(b,
                                                 tex_state,
                                                 nir_imm_int(b, num_comps),
                                                 nir_imm_int(b, dma_dim),
                                                 nir_imm_bool(b, dma_array),
                                                 nir_imm_bool(b, true),
                                                 lod);
         data->common.uses.usclib = true;
         in_bounds = nir_ball(b, nir_ult(b, nir_trim_vector(b, coords, num_comps),
                                         nir_trim_vector(b, bounds, num_comps)));

         if (dma_dim == GLSL_SAMPLER_DIM_1D) {
            offset = nir_imul_imm(b, nir_channel(b, coords, 0), blocksize);
         } else {
            /* Twiddled offset, as the atomic path computes it. */
            nir_def *size_comps =
               usclib_tex_state_size(b,
                                     tex_state,
                                     nir_imm_int(b, dma_dim == GLSL_SAMPLER_DIM_2D ? 2 : 3),
                                     nir_imm_int(b, dma_dim),
                                     nir_imm_bool(b, dma_array),
                                     nir_imm_bool(b, true),
                                     lod);
            offset = dma_dim == GLSL_SAMPLER_DIM_2D
                        ? usclib_twiddle2d(b,
                                           nir_channels(b, coords, 0b11),
                                           nir_channels(b, size_comps, 0b11))
                        : usclib_twiddle3d(b, coords, size_comps);
            offset = nir_imul_imm(b, offset, blocksize);
         }

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         offset = nir_iadd(b, offset,
                           nir_channel(b, tex_meta, PCO_IMAGE_META_LEVEL_OFFSET));

         if (dma_array) {
            nir_def *array_index =
               nir_channel(b, coords, dma_dim == GLSL_SAMPLER_DIM_1D ? 1 : 2);
            nir_def *array_offset =
               nir_imul(b, array_index, nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE));
            offset = nir_iadd(b, offset, array_offset);
         }
      }

      nir_def *zero = nir_imm_int(b, 0);
      nir_def *value = NULL;
      nir_push_if(b, in_bounds);
      {
         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         data->common.uses.usclib = true;

         nir_def *addr = nir_uadd64_32(b,
                                       nir_channel(b, base_addr, 0),
                                       nir_channel(b, base_addr, 1),
                                       offset);
         if (intr->intrinsic == nir_intrinsic_image_deref_store) {
            nir_dma_st_pco(b,
                           nir_vec3(b,
                                    nir_channel(b, addr, 0),
                                    nir_channel(b, addr, 1),
                                    nir_channel(b, intr->src[3].ssa, 0)),
                           .flags = 1);
         } else {
            value = nir_dma_ld_pco(b, 1, addr);
         }
      }
      nir_pop_if(b, NULL);

      if (intr->intrinsic == nir_intrinsic_image_deref_store) {
         nir_instr_remove(&intr->instr);
         return true;
      }

      value = nir_if_phi(b, value, zero);
      nir_def *one = nir_alu_type_get_base_type(type) == nir_type_float
                        ? nir_imm_float(b, 1.0f)
                        : nir_imm_int(b, 1);
      nir_def *texel_value = nir_vec4(b, value, zero, zero, one);
      nir_def_rewrite_uses(&intr->def,
                           nir_trim_vector(b,
                                           texel_value,
                                           intr->def.num_components));
      nir_instr_remove(&intr->instr);
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_image_deref_atomic ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      nir_atomic_op atomic_op = nir_intrinsic_atomic_op(intr);

      assert(util_format_is_plain(format));

      const bool float_op = atomic_op == nir_atomic_op_fadd ||
                            atomic_op == nir_atomic_op_fmin ||
                            atomic_op == nir_atomic_op_fmax;

      /* xchg doesn't care about format/type. */
      assert(util_format_is_pure_integer(format) ||
             atomic_op == nir_atomic_op_xchg ||
             (float_op && util_format_is_float(format)));

      assert(util_format_get_nr_components(format) == 1);
      assert(util_format_get_blockwidth(format) == 1);
      assert(util_format_get_blockheight(format) == 1);
      assert(util_format_get_blockdepth(format) == 1);
      assert(util_format_get_blocksize(format) == sizeof(uint32_t));

      const bool buffer_image = image_dim == GLSL_SAMPLER_DIM_BUF;
      /* A multisampled texel's samples are adjacent, in twiddled order. */
      const bool ms_image = image_dim == GLSL_SAMPLER_DIM_MS;
      if (ms_image) {
         image_dim = GLSL_SAMPLER_DIM_2D;
      } else if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
         image_dim = GLSL_SAMPLER_DIM_2D;
         is_array = true;
      } else if (buffer_image) {
         image_dim = GLSL_SAMPLER_DIM_1D;
      }

      nir_def *twiddled_offset = NULL;
      nir_def *array_index = NULL;
      switch (image_dim) {
      case GLSL_SAMPLER_DIM_1D: {
         twiddled_offset = nir_channel(b, coords, 0);
         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));
         if (is_array)
            array_index = nir_channel(b, coords, 1);
         break;
      }

      case GLSL_SAMPLER_DIM_2D: {
         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 2);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps = usclib_tex_state_size(b,
                                                     tex_state,
                                                     num_comps,
                                                     dim,
                                                     _is_array,
                                                     is_image,
                                                     lod);

         twiddled_offset = usclib_twiddle2d(b,
                                            nir_channels(b, coords, 0b11),
                                            nir_channels(b, size_comps, 0b11));
         data->common.uses.usclib = true;

         if (ms_image) {
            twiddled_offset =
               nir_iadd(b,
                        nir_imul(b,
                                 twiddled_offset,
                                 usclib_tex_state_samples(b, tex_state)),
                        sample_index);
         }

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         if (is_array)
            array_index = nir_channel(b, coords, 2);

         break;
      }

      case GLSL_SAMPLER_DIM_3D: {
         assert(!is_array);

         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 3);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps = usclib_tex_state_size(b,
                                                     tex_state,
                                                     num_comps,
                                                     dim,
                                                     _is_array,
                                                     is_image,
                                                     lod);

         twiddled_offset = usclib_twiddle3d(b, coords, size_comps);
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         break;
      }

      default:
         UNREACHABLE("");
      }

      assert(twiddled_offset);

      if (!buffer_image) {
         nir_def *level_meta = nir_load_tex_meta_pco(b,
                                                     PCO_IMAGE_META_COUNT,
                                                     elem,
                                                     .desc_set = desc_set,
                                                     .binding = binding);
         twiddled_offset =
            nir_iadd(b, twiddled_offset,
                     nir_channel(b, level_meta, PCO_IMAGE_META_LEVEL_OFFSET));
      }

      if (is_array) {
         assert(array_index);
         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);
         twiddled_offset = nir_iadd(b, twiddled_offset, array_offset);
      }

      /* Offset the address by the co-ordinates. */
      nir_def *base_addr = usclib_tex_state_address(b, tex_state);
      nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
      nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

      nir_def *addr =
         nir_uadd64_32(b, base_addr_lo, base_addr_hi, twiddled_offset);

      nir_def *addr_lo = nir_channel(b, addr, 0);
      nir_def *addr_hi = nir_channel(b, addr, 1);

      if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
         nir_def *compare = intr->src[3].ssa;
         nir_def *dma_data = intr->src[4].ssa;

         nir_def *addr_data = nir_vec4(b, addr_lo, addr_hi, compare, dma_data);

         nir_def *atomic_swap = nir_global_atomic_swap_pco(
            b,
            intr->num_components,
            addr_data,
            .access = nir_intrinsic_access(intr),
            .atomic_op = atomic_op);
         nir_def_rewrite_uses(&intr->def, atomic_swap);
         nir_instr_remove(&intr->instr);

         if (image_desc_has_nonatomic_io(b->shader, desc_set, binding))
            nir_dma_flush_pco(b, addr);

         return true;
      }

      nir_def *dma_data = intr->src[3].ssa;

      if (float_op) {
         nir_def *atomic =
            emit_float_image_atomic(b, intr, addr_lo, addr_hi, dma_data);
         nir_def_rewrite_uses(&intr->def, atomic);
         nir_instr_remove(&intr->instr);

         if (image_desc_has_nonatomic_io(b->shader, desc_set, binding))
            nir_dma_flush_pco(b, addr);

         return true;
      }

      nir_def *addr_data = nir_vec3(b, addr_lo, addr_hi, dma_data);

      data->common.uses.usclib = true;

      nir_def *atomic =
         nir_global_atomic_pco(b,
                               intr->num_components,
                               addr_data,
                               .access = nir_intrinsic_access(intr),
                               .atomic_op = atomic_op);
      nir_def_rewrite_uses(&intr->def, atomic);
      nir_instr_remove(&intr->instr);

      if (image_desc_has_nonatomic_io(b->shader, desc_set, binding))
         nir_dma_flush_pco(b, addr);

      return true;
   }

   /* A load of level zero takes the point sampler state that pins the LOD. */
   const bool lod_zero = !write_data && !PCO_DEBUG(PPLOD) && !sample_index &&
                         nir_src_is_const(nir_src_for_ssa(lod)) &&
                         !nir_src_as_uint(nir_src_for_ssa(lod));

   unsigned smp_desc = ia ? PCO_IA_SAMPLER : PCO_POINT_SAMPLER;
   nir_def *smp_state = nir_load_smp_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               nir_imm_int(b, !ia && lod_zero),
                                               .desc_set = smp_desc,
                                               .binding = smp_desc);

   /* A buffer load past the view's last texel reads zero. */
   nir_def *buf_in_bounds = NULL;
   /* A store the hardware would not clip is skipped outside the view. */
   nir_def *store_in_bounds = NULL;

   /* Special case, override buffers to be 2D. */
   if (image_dim == GLSL_SAMPLER_DIM_BUF) {
      if (intr->intrinsic == nir_intrinsic_image_deref_load) {
         nir_def *buf_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         buf_in_bounds =
            nir_ult(b,
                    nir_channel(b, coords, 0),
                    nir_channel(b, buf_meta, PCO_IMAGE_META_BUFFER_ELEMS));
      }

      image_dim = GLSL_SAMPLER_DIM_2D;
      coords = nir_vec2(b,
                        nir_umod_imm(b, coords, PVR_BUFFER_VIEW_WIDTH),
                        nir_udiv_imm(b, coords, PVR_BUFFER_VIEW_WIDTH));
   }
   /* Special case; lower image cube to arrayed 2d textures. */
   else if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      is_array = true;
   } else if (ia) {
      nir_variable *pos = nir_get_variable_with_location(b->shader,
                                                         nir_var_shader_in,
                                                         VARYING_SLOT_POS,
                                                         glsl_vec4_type());
      pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      nir_def *frag_coords = nir_load_input(b,
                                            2,
                                            32,
                                            nir_imm_int(b, 0),
                                            .dest_type = nir_type_float32,
                                            .io_semantics = (nir_io_semantics){
                                               .location = VARYING_SLOT_POS,
                                               .num_slots = 1,
                                            });

      frag_coords = nir_f2i32(b, frag_coords);
      coords = nir_iadd(b, frag_coords, coords);

      nir_def *layer = NULL;

      /* Use the view index instead if we're in multiview. */
      if (!data->common.multiview) {
         if (!data->fs.single_layer)
            layer = nir_load_layer_id(b);
      } else {
         assert(data->fs.view_index_slot >= VARYING_SLOT_VAR0 &&
                data->fs.view_index_slot < VARYING_SLOT_MAX);
         layer = nir_load_input(b,
                                1,
                                32,
                                nir_imm_int(b, 0),
                                .dest_type = nir_type_uint32,
                                .io_semantics = (nir_io_semantics){
                                   .location = data->fs.view_index_slot,
                                   .num_slots = 1,
                                });

         nir_variable *view_index_var =
            nir_get_variable_with_location(b->shader,
                                           nir_var_shader_in,
                                           data->fs.view_index_slot,
                                           glsl_uint_type());

         view_index_var->data.interpolation = INTERP_MODE_FLAT;
      }

      /* Only layer 0 can be rendered: a plain 2D fetch of the view. */
      if (layer) {
         coords = nir_pad_vector(b, coords, 3);
         coords = nir_vector_insert_imm(b, coords, layer, 2);
         is_array = true;
      }
   } else if (data->common.image_2d_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_2D && !is_array) {
      image_dim = GLSL_SAMPLER_DIM_3D;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      /* The 3D write is not clipped to the view's level. */
      if (intr->intrinsic == nir_intrinsic_image_deref_store) {
         nir_def *size = usclib_tex_state_size(b,
                                               tex_state,
                                               nir_imm_int(b, 2),
                                               nir_imm_int(b, GLSL_SAMPLER_DIM_3D),
                                               nir_imm_bool(b, false),
                                               nir_imm_bool(b, true),
                                               lod);
         data->common.uses.usclib = true;
         store_in_bounds =
            nir_ball(b, nir_ult(b, nir_trim_vector(b, coords, 2),
                                nir_trim_vector(b, size, 2)));
      }

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, z_slice, 2);
   }

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   num_coord_comps = process_coords(b,
                                    is_array,
                                    false,
                                    coords,
                                    &float_coords,
                                    &int_coords,
                                    &float_array_index,
                                    &int_array_index);

   pco_smp_params params = {
      .tex_state = tex_state,
      .smp_state = smp_state,

      .dest_type = type,

      .sampler_dim = image_dim,

      .nncoords = !hw_int_support,
      .coords = hw_int_support ? int_coords : float_coords,

      .ms_index = sample_index,

      .write_data = write_data,

      .lod_replace = lod,

      .sample_components = is_load ? intr->def.num_components : 0,
      .int_mode = hw_int_support,
   };

   if (is_array) {
      if (hw_array_support) {
         params.array_index = int_array_index;
         UNREACHABLE("Hardware support for array indexing not implemented");
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         if (intr->intrinsic == nir_intrinsic_image_deref_load) {
            nir_def *layer_ok =
               nir_ult(b, array_index, nir_iadd_imm(b, array_max, 1));
            buf_in_bounds =
               buf_in_bounds ? nir_iand(b, buf_in_bounds, layer_ok) : layer_ok;
         }
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   if (lod_zero && !params.addr_lo)
      params.lod_zero = true;

   /* A sample past the last reads zero and drops writes. */
   if (sample_index) {
      nir_def *samples = usclib_tex_state_samples(b, tex_state);
      nir_def *ok = nir_ult(b, sample_index, samples);
      params.ms_index =
         nir_umin(b, sample_index, nir_iadd_imm(b, samples, -1));
      data->common.uses.usclib = true;

      if (is_load)
         buf_in_bounds = buf_in_bounds ? nir_iand(b, buf_in_bounds, ok) : ok;
      else
         store_in_bounds =
            store_in_bounds ? nir_iand(b, store_in_bounds, ok) : ok;
   }

   if (store_in_bounds)
      nir_push_if(b, store_in_bounds);

   nir_intrinsic_instr *smp = pco_emit_nir_smp(b, &params);

   nir_intrinsic_set_access(smp, nir_intrinsic_access(intr));

   if (store_in_bounds)
      nir_pop_if(b, NULL);

   if (is_load) {
      nir_def *loaded = &smp->def;
      if (buf_in_bounds) {
         loaded = nir_bcsel(
            b,
            buf_in_bounds,
            loaded,
            oob_texel(b,
                      desc_set,
                      binding,
                      elem,
                      loaded,
                      nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr))));
      }
      nir_def_rewrite_uses(&intr->def, loaded);
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_instr_remove(&intr->instr);
   return true;
}

bool pco_nir_lower_images(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   bool progress = nir_shader_intrinsics_pass(shader,
                                              lower_image,
                                              nir_metadata_none,
                                              &state);


   return progress;
}
