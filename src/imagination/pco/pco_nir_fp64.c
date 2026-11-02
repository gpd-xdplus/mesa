/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_fp64.c
 *
 * \brief Software fp64: the USC has no double-precision ALU.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pco.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/ralloc.h"

#include "float64_spv.h"

#define PCO_FP64_LOWER_OPTS                                              \
   (nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq | nir_lower_dsign | \
    nir_lower_dtrunc | nir_lower_dfloor | nir_lower_dceil |              \
    nir_lower_dfract | nir_lower_dround_even | nir_lower_dmod |          \
    nir_lower_dsub | nir_lower_ddiv | nir_lower_fp64_full_software)

static nir_shader *build_fp64_lib(void)
{
   struct spirv_to_nir_options spirv_options = *pco_spirv_options();
   spirv_options.create_library = true;

   nir_shader *nir = spirv_to_nir(float64_spv_source,
                                  ARRAY_SIZE(float64_spv_source),
                                  NULL,
                                  MESA_SHADER_COMPUTE,
                                  "main",
                                  &spirv_options,
                                  pco_nir_options());
   assert(nir);

   /* Local initializers must land in each function before it is inlined. */
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_exported(nir);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_lower_constant_to_temp(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);

   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   /* Returns were lowered into single-trip loops; unroll them here, once,
    * rather than at every inlined call in the shader.
    */
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);

   /* The shader's own optimisation loop would redo this at every inlined
    * call: bring each function to its optimised form once.
    */
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      nir_opt_peephole_select_options peep_opts = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(progress, nir, nir_lower_int64);
      NIR_PASS(progress, nir, nir_lower_64bit_phis);
      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_lower_alu);
      NIR_PASS(progress, nir, nir_lower_pack);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);

   NIR_PASS(_, nir, nir_opt_gcm, true);
   nir_opt_peephole_select_options peep_opts = { .limit = 1 };
   NIR_PASS(_, nir, nir_opt_peephole_select, &peep_opts);
   NIR_PASS(_, nir, nir_opt_dce);

   nir_sweep(nir);
   return nir;
}

static const nir_shader *get_fp64_lib(pco_ctx *ctx)
{
   simple_mtx_lock(&ctx->fp64_lock);
   if (!ctx->fp64_lib) {
      ctx->fp64_lib = build_fp64_lib();
      ralloc_steal(ctx, ctx->fp64_lib);
   }
   simple_mtx_unlock(&ctx->fp64_lock);

   return ctx->fp64_lib;
}

static bool is_fp64_alu(const nir_alu_instr *alu)
{
   const nir_op_info *info = &nir_op_infos[alu->op];

   if (alu->def.bit_size == 64 &&
       nir_alu_type_get_base_type(info->output_type) == nir_type_float) {
      return true;
   }

   for (unsigned s = 0; s < info->num_inputs; ++s) {
      if (nir_src_bit_size(alu->src[s].src) == 64 &&
          nir_alu_type_get_base_type(info->input_types[s]) == nir_type_float) {
         return true;
      }
   }

   return false;
}

static bool shader_has_fp64(nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_alu &&
                is_fp64_alu(nir_instr_as_alu(instr))) {
               return true;
            }
         }
      }
   }

   return false;
}

/* f64 -> f32 rounded to odd, so a following f32 -> f16 rounds only once. */
static nir_def *f2f32_rtodd(nir_builder *b, nir_def *x)
{
   nir_def *y = nir_f2f32(b, x);
   nir_def *d = nir_f2f64(b, y);
   nir_def *away = nir_flt(b, nir_fabs(b, x), nir_fabs(b, d));
   nir_def *inexact = nir_fneu(b, x, d);

   y = nir_bcsel(b, away, nir_iadd_imm(b, y, -1), y);
   return nir_bcsel(b, inexact, nir_ior_imm(b, y, 1), y);
}

static nir_def *fexp2i64(nir_builder *b, nir_def *exp)
{
   return nir_pack_64_2x32_split(b,
                                 nir_imm_int(b, 0),
                                 nir_ishl_imm(b, nir_iadd_imm(b, exp, 1023), 20));
}

/* Conversions the soft library has no entry for: it takes or gives 32 or 64
 * bits only.
 */
static bool is_odd_fp64_conversion(const nir_alu_instr *alu)
{
   const nir_op_info *info = &nir_op_infos[alu->op];
   const unsigned src_bits = nir_src_bit_size(alu->src[0].src);
   const unsigned dst_bits = alu->def.bit_size;
   const nir_alu_type st = nir_alu_type_get_base_type(info->input_types[0]);
   const nir_alu_type dt = nir_alu_type_get_base_type(info->output_type);

   if (!info->is_conversion)
      return false;

   if (st == nir_type_float)
      return src_bits < 32 || dst_bits < 32;

   return (st == nir_type_int || st == nir_type_uint) && src_bits < 32 &&
          dt == nir_type_float;
}

/* Forms nir_lower_doubles has no entry for, rewritten into ones it has. */
static bool prep_fp64_alu(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (!is_fp64_alu(alu))
      return false;

   switch (alu->op) {
   case nir_op_ffma_weak:
   case nir_op_frem:
   case nir_op_ldexp:
   case nir_op_fisnormal:
   case nir_op_fcanonicalize:
   case nir_op_slt:
   case nir_op_sge:
   case nir_op_seq:
   case nir_op_sne:
      break;
   case nir_op_f2f32:
      if (!nir_is_rounding_mode_rtz(b->shader->info.float_controls_execution_mode,
                                    32))
         return false;
      break;
   default:
      if (!is_odd_fp64_conversion(alu))
         return false;
      break;
   }

   const nir_op_info *info = &nir_op_infos[alu->op];
   const unsigned dst_bits = alu->def.bit_size;
   const nir_alu_type st = nir_alu_type_get_base_type(info->input_types[0]);
   const nir_alu_type dt = nir_alu_type_get_base_type(info->output_type);

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *res;

   switch (alu->op) {
   case nir_op_ffma_weak:
      res = nir_fmad(b,
                     x,
                     nir_ssa_for_alu_src(b, alu, 1),
                     nir_ssa_for_alu_src(b, alu, 2));
      break;

   /* Set-on-compare: a soft compare and a select of 1.0 or 0.0. */
   case nir_op_slt:
   case nir_op_sge:
   case nir_op_seq:
   case nir_op_sne: {
      nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *c = alu->op == nir_op_slt   ? nir_flt(b, x, y)
                   : alu->op == nir_op_sge ? nir_fge(b, x, y)
                   : alu->op == nir_op_seq ? nir_feq(b, x, y)
                                           : nir_fneu(b, x, y);
      res = nir_b2fN(b, c, dst_bits);
      break;
   }

   case nir_op_frem: {
      nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
      res = nir_fsub(b, x, nir_fmul(b, y, nir_ftrunc(b, nir_fdiv(b, x, y))));
      break;
   }

   case nir_op_ldexp: {
      nir_def *e = nir_ssa_for_alu_src(b, alu, 1);
      e = nir_imin(b, nir_imax(b, e, nir_imm_int(b, -2046)),
                   nir_imm_int(b, 2046));
      nir_def *e0 = nir_ishr_imm(b, e, 1);
      res = nir_fmul(b, nir_fmul(b, x, fexp2i64(b, e0)),
                     fexp2i64(b, nir_isub(b, e, e0)));
      break;
   }

   case nir_op_fisnormal: {
      nir_def *exp = nir_ubitfield_extract_imm(b,
                                               nir_unpack_64_2x32_split_y(b, x),
                                               20,
                                               11);
      res = nir_iand(b, nir_ine_imm(b, exp, 0), nir_ine_imm(b, exp, 0x7ff));
      break;
   }

   case nir_op_fcanonicalize:
      /* fp64 denormals are always preserved. */
      res = x;
      break;

   case nir_op_f2f32: {
      /* The library rounds to nearest: step back toward zero if it rounded away. */
      nir_def *y = nir_f2f32(b, x);
      nir_def *away = nir_flt(b, nir_fabs(b, x), nir_fabs(b, nir_f2f64(b, y)));
      res = nir_bcsel(b, away, nir_iadd_imm(b, y, -1), y);
      break;
   }

   case nir_op_f2f16:
   case nir_op_f2f16_rtz:
   case nir_op_f2f16_rtne:
      res = nir_build_alu1(b, alu->op, f2f32_rtodd(b, x));
      break;

   default:
      if (st == nir_type_float && dt == nir_type_float) {
         /* f16 -> f64, exact through f32. */
         res = nir_build_alu1(b, alu->op, nir_f2f32(b, x));
      } else if (st == nir_type_float) {
         res = dt == nir_type_int ? nir_i2iN(b, nir_f2i32(b, x), dst_bits)
                                  : nir_u2uN(b, nir_f2u32(b, x), dst_bits);
      } else {
         x = st == nir_type_int ? nir_i2i32(b, x) : nir_u2u32(b, x);
         res = nir_build_alu1(b, alu->op, x);
      }
      break;
   }

   nir_def_replace(&alu->def, res);
   return true;
}

/**
 * \brief Lowers double-precision ALU operations to the software library.
 *
 * \param[in,out] shader NIR shader.
 * \param[in] ctx PCO compiler context.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_fp64(nir_shader *shader, pco_ctx *ctx)
{
   if (!shader_has_fp64(shader))
      return false;

   const nir_shader *lib = get_fp64_lib(ctx);

   NIR_PASS(_, shader, nir_lower_frexp);
   NIR_PASS(_, shader, nir_lower_flrp, 64, false);
   NIR_PASS(_, shader, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_,
            shader,
            nir_shader_alu_pass,
            prep_fp64_alu,
            nir_metadata_control_flow,
            NULL);
   NIR_PASS(_, shader, nir_lower_doubles, lib, PCO_FP64_LOWER_OPTS);

   assert(!shader_has_fp64(shader));
   return true;
}
