/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_alu.c
 *
 * \brief PCO NIR per-ALU instruction pass.
 */
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builder_opcodes.h"
#include "compiler/nir/nir_opcodes.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "nir_defines.h"
#include "pco_internal.h"

/**
 * \brief Lowers ALU instructions with float_controls2 decorations.
 *
 * \param[in,out] b NIR builder.
 * \param[in,out] alu ALU instruction to lower.
 * \param[in,out] cb_data additional data.
 * \return True if the pass made progress.
 */
static bool
pco_nir_lower_alu_instr(nir_builder *b, nir_alu_instr *alu, void *cb_data)
{
   /* The hardware sign tests the sign bit: -0.0 would give -1. Select
    * instead: zeros pass through, NaN gives +0. */
   if (alu->op == nir_op_fsign && alu->def.bit_size <= 32) {
      unsigned bits = alu->def.bit_size;
      uint32_t saved_fp_math_ctrl = b->fp_math_ctrl;
      b->cursor = nir_before_instr(&alu->instr);
      b->fp_math_ctrl = alu->fp_math_ctrl;
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *res =
         nir_bcsel(b,
                   nir_flt(b, nir_imm_floatN_t(b, 0.0, bits), x),
                   nir_imm_floatN_t(b, 1.0, bits),
                   nir_bcsel(b,
                             nir_flt(b, x, nir_imm_floatN_t(b, 0.0, bits)),
                             nir_imm_floatN_t(b, -1.0, bits),
                             nir_bcsel(b,
                                       nir_feq(b, x, nir_imm_floatN_t(b, 0.0, bits)),
                                       x,
                                       nir_imm_floatN_t(b, 0.0, bits))));
      nir_def_replace(&alu->def, res);
      b->fp_math_ctrl = saved_fp_math_ctrl;
      return true;
   }

   if (!nir_alu_instr_is_signed_zero_inf_nan_preserve(alu))
      return false;

   uint32_t old_fp_math_ctrl = b->fp_math_ctrl;
   switch (alu->op) {
   case nir_op_fsign:
      /* Explicitly check for -0.0 as fsign requires that to be the result in
       * case the input is also -0.0.
       */
      if (!nir_alu_instr_is_signed_zero_preserve(alu))
         break;

      b->fp_math_ctrl = alu->fp_math_ctrl;
      b->cursor = nir_after_instr(&alu->instr);
      nir_def *alu_src = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *fsign_sz = nir_bcsel(b,
                                    nir_feq(b, alu_src, nir_imm_float(b, -0.0)),
                                    nir_imm_float(b, -0.0),
                                    &alu->def);
      alu->fp_math_ctrl &= ~nir_fp_preserve_signed_zero;
      nir_def_rewrite_uses_after(&alu->def, fsign_sz);
      b->fp_math_ctrl = old_fp_math_ctrl;
      return true;

   default:
      break;
   }

   return false;
}

/**
 * \brief Pass that lowers ALU instructions based on special conditions.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_alu(nir_shader *shader)
{
   return nir_shader_alu_pass(shader,
                              pco_nir_lower_alu_instr,
                              nir_metadata_control_flow,
                              NULL);
}

/* F16 fma through F32: the product is exact and the sum is rounded to odd,
 * so the one rounding back to F16 gives the fused result.
 */
static bool lower_ffma16(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_ffma || alu->def.bit_size != 16)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *x = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 0));
   nir_def *y = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 1));
   nir_def *z = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 2));

   /* TwoSum: s + e == p + z exactly. */
   nir_def *p = nir_fmul(b, x, y);
   nir_def *s = nir_fadd(b, p, z);
   nir_def *bv = nir_fsub(b, s, p);
   nir_def *e = nir_fadd(b,
                         nir_fsub(b, p, nir_fsub(b, s, bv)),
                         nir_fsub(b, z, bv));

   /* Finite, inexact and even: step one ulp towards the exact sum. */
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *e_pos = nir_flt(b, zero, e);
   nir_def *e_neg = nir_flt(b, e, zero);
   nir_def *bits = s;
   nir_def *finite = nir_ult_imm(b, nir_iand_imm(b, bits, 0x7fffffff), 0x7f800000);
   nir_def *even = nir_ieq_imm(b, nir_iand_imm(b, bits, 1), 0);
   nir_def *adjust = nir_iand(b, nir_iand(b, finite, even), nir_ior(b, e_pos, e_neg));
   nir_def *away = nir_ieq(b, e_pos, nir_flt(b, zero, s));
   nir_def *step = nir_bcsel(b, away, nir_imm_int(b, 1), nir_imm_int(b, -1));
   nir_def *odd = nir_bcsel(b, adjust, nir_iadd(b, bits, step), bits);

   unsigned mode = b->shader->info.float_controls_execution_mode;
   nir_def *res = nir_is_rounding_mode_rtz(mode, 16) ? nir_f2f16_rtz(b, odd)
                                                      : nir_f2f16_rtne(b, odd);
   b->fp_math_ctrl = nir_fp_fast_math;
   nir_def_replace(&alu->def, res);
   return true;
}

/**
 * \brief Lowers F16 fma to F32 operations that keep it fused.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_ffma16(nir_shader *shader)
{
   return nir_shader_alu_pass(shader,
                              lower_ffma16,
                              nir_metadata_control_flow,
                              NULL);
}

/* Conversions between 8/16-bit integers or booleans and F16, and from floats
 * to 8/16-bit integers, have no USC form: route them through 32 bits.
 */
static bool
lower_small_conversion(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   const nir_op_info *info = &nir_op_infos[alu->op];
   if (!info->is_conversion)
      return false;

   const unsigned src_bits = alu->src[0].src.ssa->bit_size;
   const unsigned dst_bits = alu->def.bit_size;
   const nir_alu_type st = nir_alu_type_get_base_type(info->input_types[0]);
   const nir_alu_type dt = nir_alu_type_get_base_type(info->output_type);

   if (src_bits == 64 || dst_bits == 64)
      return false;

   const bool to_f16 = dt == nir_type_float && dst_bits == 16 &&
                       st != nir_type_float;
   const bool from_f16 = st == nir_type_float && src_bits == 16 &&
                         (dt == nir_type_int || dt == nir_type_uint);
   const bool to_small = st == nir_type_float && src_bits == 32 &&
                         dst_bits < 32 &&
                         (dt == nir_type_int || dt == nir_type_uint);
   if (!to_f16 && !from_f16 && !to_small)
      return false;

   /* Copy the source only when lowering: a dead copy restarts the opt loop. */
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *res;

   if (to_f16) {
      nir_def *f = st == nir_type_bool  ? nir_b2f32(b, src)
                   : st == nir_type_int ? nir_i2f32(b, src)
                                        : nir_u2f32(b, src);
      /* The RTZ form, which plain f2f16 translates to anyway: the folds
       * of f2f16(u2f32(x)) back to u2f16(x) would undo this every round. */
      res = nir_f2f16_rtz(b, f);
   } else if (from_f16) {
      res = nir_build_alu1(b, alu->op, nir_f2f32(b, src));
   } else {
      res = dt == nir_type_int ? nir_i2iN(b, nir_f2i32(b, src), dst_bits)
                               : nir_u2uN(b, nir_f2u32(b, src), dst_bits);
   }

   nir_def_replace(&alu->def, res);
   return true;
}

bool pco_nir_lower_small_conversions(nir_shader *shader)
{
   return nir_shader_alu_pass(shader,
                              lower_small_conversion,
                              nir_metadata_control_flow,
                              NULL);
}
