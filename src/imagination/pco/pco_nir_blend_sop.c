/*
 * Copyright 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_blend_sop.c
 *
 * \brief Blending of 8-bit UNORM render targets with F16SOP.
 *
 * The USC's sum-of-products instruction computes, per instruction,
 * j = (a * e) jop (b * f) and k = (c * g) kop (d * h). In its U8 form it
 * reads 8-bit lanes of source 0 directly and writes j and k into two chosen
 * byte lanes of the result, the other lanes being those of source 0. With
 * source 0 holding the packed destination pixel, two instructions blend an
 * RGBA8 pixel: no unpack, no per-channel float ops and no pack.
 *
 * Without blending, the same instruction packs the colour (two SOPs against
 * a four-slot pck for RGBA8), as the DDK does.
 *
 * Targets kept as F16 on chip (RGBA16F, sRGB, RGB10A2) blend with the F16
 * form: one SOP per dword, j and k written as its two halves.
 *
 * Dual-source factors take the second colour's channels as slot operands,
 * so both of a dual-source target's stores are consumed here.
 *
 * Render targets this pass handles have their format cleared in the blend
 * options handed to nir_lower_blend afterwards, which then leaves them alone.
 */

#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "nir/nir_lower_blend.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/format/u_format.h"
#include "util/macros.h"

#include <math.h>
#include <stdbool.h>

/* Operand select codes of the extended/U8 form. */
#define SOP_SEL_ZERO 9U
#define SOP_SEL_S0_U8(lane) (0x18U + (lane))
static const unsigned sop_sel_f32[6] = { 0x12U, 0x02U, 0x13U, 0x14U, 0x07U, 0x08U };

#define SOP_OP_ADD 0U
#define SOP_OP_MIN 2U
#define SOP_OP_MAX 3U
#define SOP_FMT_U8 3U
#define SOP_FMT_F16 0U
/* F16 form: the output half selects that take j and k. */
#define SOP_OUT_JK 2U

/* F16 half selects (e0, e1) of each slot S0..S5. */
static const unsigned sop_sel_f16[6][2] = {
   { 0x00U, 0x01U }, { 0x0aU, 0x0bU }, { 0x03U, 0x04U },
   { 0x05U, 0x06U }, { 0x0cU, 0x0dU }, { 0x10U, 0x11U },
};

/* Operand positions: j = (a * e) jop (b * f), k = (c * g) kop (d * h). */
enum sop_pos { POS_A, POS_E, POS_B, POS_F, POS_C, POS_G, POS_D, POS_H };

struct sop_instr {
   nir_def *slot[6]; /* S1..S5 hold F32 values; S0 is the chain input. */
   unsigned sel[8];
   unsigned oneminus; /* e, f, g, h */
   unsigned clamp; /* a..h */
   unsigned neg; /* a..d */
   unsigned jop, kop, jlane, klane;
};

struct blend_ctx {
   nir_builder *b; /* NULL: dry run, values are placeholders. */
   nir_def *src[4];
   nir_def *src1[4]; /* dual-source colour, or zero */
   nir_def *consts;
   nir_def *const_comp[4]; /* one def per channel, so a slot is shared */
   /* Factors of a colour channel that is a product, for a plain write. */
   nir_def *mul[4][2];
   const nir_lower_blend_rt *rt;
   bool has_alpha;
   bool reads_dst;
   /* F16 on-chip target; unorm: its values are clamped to [0, 1]. */
   bool f16, unorm;
   /* F16: the destination's two dwords, and the one in S0. */
   nir_def *dst_dw[2];
   unsigned cur_dw;
};

/* Distinct keys standing for the colour, constant, destination and
 * dual-source channels in a dry run.
 */
static nir_def dry_values[14];

static nir_def *load_const_comp(struct blend_ctx *ctx, unsigned comp)
{
   if (!ctx->b)
      return &dry_values[4 + comp];

   if (!ctx->consts)
      ctx->consts = nir_load_blend_const_color_rgba(ctx->b);

   if (!ctx->const_comp[comp])
      ctx->const_comp[comp] = nir_channel(ctx->b, ctx->consts, comp);

   return ctx->const_comp[comp];
}

/* Puts an F32 value in a slot (constants prefer S2/S3, which also take
 * shared registers) and returns its select, or ~0 when no slot is free.
 */
static unsigned slot_value(struct sop_instr *in, nir_def *val, bool is_const)
{
   for (unsigned s = 1; s < 6; ++s)
      if (in->slot[s] == val)
         return sop_sel_f32[s];

   static const unsigned pref_const[] = { 2, 3, 1, 4, 5 };
   static const unsigned pref_other[] = { 1, 4, 5, 2, 3 };
   const unsigned *pref = is_const ? pref_const : pref_other;

   for (unsigned u = 0; u < 5; ++u) {
      unsigned s = pref[u];
      if (!in->slot[s]) {
         in->slot[s] = val;
         return sop_sel_f32[s];
      }
   }

   return ~0U;
}

/* Select of a destination channel: a U8 lane of S0, or an F16 half of S0 or
 * of a slot holding the destination's other dword.
 */
static unsigned dst_sel(struct blend_ctx *ctx, struct sop_instr *in, unsigned chan)
{
   if (!ctx->f16)
      return SOP_SEL_S0_U8(chan);

   const unsigned dw = chan / 2, half = chan & 1;
   if (dw == ctx->cur_dw)
      return sop_sel_f16[0][half];

   nir_def *val = ctx->b ? ctx->dst_dw[dw] : &dry_values[8 + dw];
   for (unsigned s = 1; s < 6; ++s)
      if (in->slot[s] == val)
         return sop_sel_f16[s][half];

   static const unsigned pref[] = { 1, 4, 5, 2, 3 };
   for (unsigned u = 0; u < ARRAY_SIZE(pref); ++u) {
      unsigned s = pref[u];
      if (!in->slot[s]) {
         in->slot[s] = val;
         return sop_sel_f16[s][half];
      }
   }

   return ~0U;
}

/* Sets one operand of the instruction from a blend factor. */
static bool set_factor(struct blend_ctx *ctx,
                       struct sop_instr *in,
                       enum sop_pos pos,
                       enum pipe_blendfactor factor,
                       unsigned chan,
                       bool alpha)
{
   bool invert = util_blendfactor_is_inverted(factor);
   enum pipe_blendfactor f = util_blendfactor_without_invert(factor);
   unsigned bit = pos == POS_E ? 0 : pos == POS_F ? 1 : pos == POS_G ? 2 : 3;

   if (alpha) {
      /* The alpha channel reads the alpha counterpart of colour factors. */
      if (f == PIPE_BLENDFACTOR_SRC_COLOR)
         f = PIPE_BLENDFACTOR_SRC_ALPHA;
      else if (f == PIPE_BLENDFACTOR_DST_COLOR)
         f = PIPE_BLENDFACTOR_DST_ALPHA;
      else if (f == PIPE_BLENDFACTOR_CONST_COLOR)
         f = PIPE_BLENDFACTOR_CONST_ALPHA;
      else if (f == PIPE_BLENDFACTOR_SRC1_COLOR)
         f = PIPE_BLENDFACTOR_SRC1_ALPHA;
   }

   if (f == PIPE_BLENDFACTOR_DST_ALPHA && !ctx->has_alpha)
      f = PIPE_BLENDFACTOR_ONE;

   unsigned sel;
   bool clamp = false;
   switch (f) {
   case PIPE_BLENDFACTOR_ONE:
      sel = SOP_SEL_ZERO;
      invert = !invert;
      break;

   case PIPE_BLENDFACTOR_SRC_COLOR:
      sel = slot_value(in, ctx->src[chan], false);
      clamp = true;
      break;

   case PIPE_BLENDFACTOR_SRC_ALPHA:
      sel = slot_value(in, ctx->src[3], false);
      clamp = true;
      break;

   case PIPE_BLENDFACTOR_DST_COLOR:
      sel = dst_sel(ctx, in, chan);
      clamp = ctx->f16;
      break;

   case PIPE_BLENDFACTOR_DST_ALPHA:
      sel = dst_sel(ctx, in, 3);
      clamp = ctx->f16;
      break;

   case PIPE_BLENDFACTOR_CONST_COLOR:
      sel = slot_value(in, load_const_comp(ctx, chan), true);
      clamp = true;
      break;

   case PIPE_BLENDFACTOR_CONST_ALPHA:
      sel = slot_value(in, load_const_comp(ctx, 3), true);
      clamp = true;
      break;

   case PIPE_BLENDFACTOR_SRC1_COLOR:
      sel = slot_value(in, ctx->src1[chan], false);
      clamp = true;
      break;

   case PIPE_BLENDFACTOR_SRC1_ALPHA:
      sel = slot_value(in, ctx->src1[3], false);
      clamp = true;
      break;

   default:
      return false;
   }

   if (sel == ~0U)
      return false;

   /* Float targets take their factors unclamped. */
   if (ctx->f16 && !ctx->unorm)
      clamp = false;

   in->sel[pos] = sel;
   if (invert)
      in->oneminus |= BITFIELD_BIT(bit);
   if (clamp)
      in->clamp |= BITFIELD_BIT(pos == POS_E   ? 4
                                : pos == POS_F ? 5
                                : pos == POS_G ? 6
                                               : 7);
   return true;
}

/* Fills j (hi = false) or k (hi = true) with the blend of one channel. */
static bool set_channel(struct blend_ctx *ctx,
                        struct sop_instr *in,
                        unsigned chan,
                        bool hi)
{
   bool alpha = chan == 3;
   const nir_lower_blend_channel *ch = alpha ? &ctx->rt->alpha : &ctx->rt->rgb;

   enum sop_pos src_pos = hi ? POS_C : POS_A;
   enum sop_pos dst_pos = hi ? POS_D : POS_B;
   enum sop_pos sf_pos = hi ? POS_G : POS_E;
   enum sop_pos df_pos = hi ? POS_H : POS_F;

   /* A plain write of a product multiplies in the SOP itself; the result is
    * clamped, the factors must not be.
    */
   if (ctx->mul[chan][0]) {
      unsigned sel_x = slot_value(in, ctx->mul[chan][0], false);
      unsigned sel_y = slot_value(in, ctx->mul[chan][1], false);
      if (sel_x == ~0U || sel_y == ~0U)
         return false;

      in->sel[src_pos] = sel_x;
      in->sel[sf_pos] = sel_y;
      in->sel[dst_pos] = SOP_SEL_ZERO;
      in->sel[df_pos] = SOP_SEL_ZERO;
      if (hi)
         in->kop = SOP_OP_ADD;
      else
         in->jop = SOP_OP_ADD;

      return true;
   }

   unsigned sel = slot_value(in, ctx->src[chan], false);
   if (sel == ~0U)
      return false;

   in->sel[src_pos] = sel;
   if (!ctx->f16 || ctx->unorm)
      in->clamp |= BITFIELD_BIT(hi ? 2 : 0);

   in->sel[dst_pos] = SOP_SEL_ZERO;
   if (ctx->reads_dst) {
      unsigned dsel = dst_sel(ctx, in, chan);
      if (dsel == ~0U)
         return false;

      in->sel[dst_pos] = dsel;
      /* The tile can hold what a UNORM target cannot. */
      if (ctx->unorm)
         in->clamp |= BITFIELD_BIT(hi ? 3 : 1);
   }

   unsigned op = SOP_OP_ADD;
   enum pipe_blendfactor sf = ch->src_factor, df = ch->dst_factor;
   switch (ch->func) {
   case PIPE_BLEND_ADD:
      break;
   case PIPE_BLEND_SUBTRACT:
      in->neg |= BITFIELD_BIT(hi ? 3 : 1);
      break;
   case PIPE_BLEND_REVERSE_SUBTRACT:
      in->neg |= BITFIELD_BIT(hi ? 2 : 0);
      break;
   case PIPE_BLEND_MIN:
   case PIPE_BLEND_MAX:
      op = ch->func == PIPE_BLEND_MIN ? SOP_OP_MIN : SOP_OP_MAX;
      sf = df = PIPE_BLENDFACTOR_ONE;
      break;
   default:
      return false;
   }

   if (hi)
      in->kop = op;
   else
      in->jop = op;

   return set_factor(ctx, in, sf_pos, sf, chan, alpha) &&
          set_factor(ctx, in, df_pos, df, chan, alpha);
}

/* The SOP's factors are F16: only sampled texels, varyings and constants in
 * its normal range go there (a uniform scale such as 1/65535 flushes to zero).
 */
static bool f16_safe_factor(nir_scalar s)
{
   if (nir_scalar_is_const(s)) {
      float v = fabsf(nir_scalar_as_float(s));
      return v == 0.0f || (v >= 0x1p-14f && v <= 65504.0f);
   }

   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fsat)
      return true;

   if (!nir_scalar_is_intrinsic(s))
      return false;

   switch (nir_scalar_intrinsic_op(s)) {
   case nir_intrinsic_smp_pco:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
      return true;
   default:
      return false;
   }
}

static bool blend_replace(const nir_lower_blend_channel *c)
{
   return c->func == PIPE_BLEND_ADD && c->src_factor == PIPE_BLENDFACTOR_ONE &&
          c->dst_factor == PIPE_BLENDFACTOR_ZERO;
}

/* Whether the blend needs the current pixel (anything but a full write). */
static bool rt_reads_dst(const nir_lower_blend_rt *r, unsigned lanes)
{
   unsigned lanemask = BITFIELD_MASK(lanes);
   return !blend_replace(&r->rgb) || !blend_replace(&r->alpha) ||
          (r->colormask & lanemask) != lanemask;
}

static bool factor_supported(enum pipe_blendfactor factor)
{
   switch (util_blendfactor_without_invert(factor)) {
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE:
      return false;
   default:
      return true;
   }
}

/* Whether a render target's blend can go through SOP, and its lane count. */
static unsigned rt_sop_lanes(const nir_lower_blend_options *opts,
                             unsigned rt,
                             bool *has_alpha,
                             bool *f16,
                             bool *unorm)
{
   *f16 = false;
   *unorm = true;

   const nir_lower_blend_rt *r = &opts->rt[rt];

   if (opts->logicop_enable || r->advanced_blend || !r->colormask)
      return 0;

   if (!factor_supported(r->rgb.src_factor) ||
       !factor_supported(r->rgb.dst_factor) ||
       !factor_supported(r->alpha.src_factor) ||
       !factor_supported(r->alpha.dst_factor))
      return 0;

   /* On-chip layouts (see to_pbe_format): 8-bit lanes in RGBA order. */
   unsigned lanes;
   switch (r->format) {
   case PIPE_FORMAT_R8_UNORM:
      *has_alpha = false;
      lanes = 1;
      break;
   case PIPE_FORMAT_R8G8_UNORM:
      *has_alpha = false;
      lanes = 2;
      break;
   case PIPE_FORMAT_B5G6R5_UNORM:
   case PIPE_FORMAT_R5G6B5_UNORM:
      *has_alpha = false;
      lanes = 3;
      break;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_A4R4G4B4_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_R5G5B5A1_UNORM:
   case PIPE_FORMAT_A1B5G5R5_UNORM:
   case PIPE_FORMAT_A1R5G5B5_UNORM:
      *has_alpha = true;
      lanes = 4;
      break;
   /* F16 on chip; only blends gain over pck. sRGB targets stay on the F32
    * blend: some blend states lose the j half of each dword.
    */
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      *unorm = false;
      FALLTHROUGH;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
      if (PCO_DEBUG(NO_SOP_F16) || !rt_reads_dst(r, 4))
         return 0;
      *has_alpha = true;
      *f16 = true;
      return 4;
   default:
      return 0;
   }

   /* A plain full write packs with two SOPs instead of a four-slot pck;
    * one or two lanes gain nothing over pck.
    */
   if (!rt_reads_dst(r, lanes) && lanes < 3)
      return 0;

   return lanes;
}

/* F16 form: keeps a masked channel's destination half (dst * ONE). */
static bool set_copy(struct blend_ctx *ctx,
                     struct sop_instr *in,
                     unsigned chan,
                     bool hi)
{
   unsigned sel = dst_sel(ctx, in, chan);
   if (sel == ~0U)
      return false;

   in->sel[hi ? POS_C : POS_A] = sel;
   in->sel[hi ? POS_G : POS_E] = SOP_SEL_ZERO;
   in->oneminus |= BITFIELD_BIT(hi ? 2 : 0);
   in->sel[hi ? POS_D : POS_B] = SOP_SEL_ZERO;
   in->sel[hi ? POS_H : POS_F] = SOP_SEL_ZERO;
   return true;
}

static nir_def *
emit_sop(nir_builder *b, nir_def *s0, struct sop_instr *in, unsigned fmt)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *srcs[6] = { s0 };
   unsigned used = BITFIELD_BIT(0);
   for (unsigned s = 1; s < 6; ++s) {
      srcs[s] = in->slot[s] ? in->slot[s] : zero;
      if (in->slot[s])
         used |= BITFIELD_BIT(s);
   }

   unsigned sel0 = in->sel[POS_A] | in->sel[POS_E] << 5 | in->sel[POS_B] << 10 |
                   in->sel[POS_F] << 15;
   unsigned sel1 = in->sel[POS_C] | in->sel[POS_G] << 5 | in->sel[POS_D] << 10 |
                   in->sel[POS_H] << 15;
   unsigned mods = in->oneminus | (in->clamp & 0x3f) << 4 | in->neg << 10 |
                   (in->clamp >> 6) << 14;
   unsigned cfg = in->jop | in->kop << 3 | fmt << 6 | in->jlane << 8 |
                  in->klane << 10 | used << 12;

   return nir_sop_pco(b,
                      srcs[0],
                      srcs[1],
                      srcs[2],
                      srcs[3],
                      srcs[4],
                      srcs[5],
                      .sop_sel0_pco = sel0,
                      .sop_sel1_pco = sel1,
                      .sop_mods_pco = mods,
                      .sop_cfg_pco = cfg);
}

/* Builds the SOP chain for one store; returns the packed pixel or NULL. */
static nir_def *build_blend(struct blend_ctx *ctx, nir_def *dst, unsigned lanes)
{
   unsigned mask = ctx->rt->colormask & BITFIELD_MASK(lanes);
   nir_def *acc = dst;

   if (ctx->f16) {
      nir_def *out[2];
      for (unsigned dw = 0; dw < 2; ++dw) {
         out[dw] = ctx->b ? ctx->dst_dw[dw] : NULL;
         if (!(mask & (0x3U << (2 * dw))))
            continue;

         struct sop_instr in = { 0 };
         in.jlane = SOP_OUT_JK;
         in.klane = SOP_OUT_JK;
         ctx->cur_dw = dw;
         for (unsigned h = 0; h < 2; ++h) {
            unsigned chan = 2 * dw + h;
            bool ok = mask & BITFIELD_BIT(chan)
                         ? set_channel(ctx, &in, chan, h)
                         : set_copy(ctx, &in, chan, h);
            if (!ok)
               return NULL;
         }

         if (ctx->b)
            out[dw] = emit_sop(ctx->b, ctx->dst_dw[dw], &in, SOP_FMT_F16);
      }

      return ctx->b ? nir_vec2(ctx->b, out[0], out[1]) : &dry_values[0];
   }

   for (unsigned pair = 0; pair < lanes; pair += 2) {
      unsigned want[2];
      unsigned n = 0;
      for (unsigned l = pair; l < MIN2(pair + 2, lanes); ++l)
         if (mask & BITFIELD_BIT(l))
            want[n++] = l;

      if (!n)
         continue;

      /* A single lane is computed twice, so j and k agree. */
      if (n == 1)
         want[1] = want[0];

      struct sop_instr in = { 0 };
      in.jlane = want[0];
      in.klane = want[1];
      if (!set_channel(ctx, &in, want[0], false) ||
          !set_channel(ctx, &in, want[1], true))
         return NULL;

      if (ctx->b)
         acc = emit_sop(ctx->b, acc, &in, SOP_FMT_U8);
   }

   return ctx->b ? acc : &dry_values[0];
}

/* Whether a blend of this render target with a colour of num_comps
 * components fits the operand slots: a dry run of build_blend.
 */
static bool rt_fits(const nir_lower_blend_rt *rt,
                    unsigned lanes,
                    bool has_alpha,
                    bool f16,
                    bool unorm,
                    unsigned num_comps)
{
   struct blend_ctx ctx = {
      .rt = rt,
      .has_alpha = has_alpha,
      .reads_dst = rt_reads_dst(rt, lanes),
      .f16 = f16,
      .unorm = unorm,
   };
   for (unsigned c = 0; c < MIN2(num_comps, 4); ++c)
      ctx.src[c] = &dry_values[c];
   for (unsigned c = 0; c < 4; ++c)
      ctx.src1[c] = &dry_values[10 + c];

   return build_blend(&ctx, NULL, lanes) != NULL;
}

static int rt_for_location(gl_frag_result location)
{
   if (location < FRAG_RESULT_DATA0 || location > FRAG_RESULT_DATA7)
      return -1;

   return location - FRAG_RESULT_DATA0;
}

/* The render target a store is the dual-source colour of, or -1. */
static int src1_rt_for_store(const nir_intrinsic_instr *store)
{
   nir_io_semantics sem = nir_intrinsic_io_semantics(store);
   if (sem.location == FRAG_RESULT_DUAL_SRC_BLEND)
      return 0;

   if (sem.dual_source_blend_index)
      return rt_for_location(sem.location);

   return -1;
}

/* The dual-source store of a render target in a block, or NULL. */
static nir_intrinsic_instr *find_src1_store(nir_block *block, int rt)
{
   nir_foreach_instr (instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_store_output &&
          src1_rt_for_store(intr) == rt)
         return intr;
   }

   return NULL;
}

/* A 10:10:10:2 target is F16 on chip, so a blend can read a destination
 * alpha the 2-bit store would not keep: round it to the stored steps.
 */
static nir_def *round_rgb10a2_alpha(nir_builder *b, nir_def *dw)
{
   nir_def *v = nir_unpack_half_2x16(b, dw);
   nir_def *a3 = nir_fmul_imm(b, nir_fsat(b, nir_channel(b, v, 1)), 3.0f);
   nir_def *x = nir_fadd_imm(b, a3, 0.5f);
   nir_def *a = nir_fmul_imm(b, nir_ffloor(b, x), 1.0f / 3.0f);
   return nir_pack_half_2x16(b, nir_vec2(b, nir_channel(b, v, 0), a));
}

/* Whether a blend reads the destination alpha (colour stored as F16 is
 * already within half a 10-bit step).
 */
static bool rt_reads_dst_alpha(const nir_lower_blend_rt *r)
{
   const enum pipe_blendfactor f[] = {
      r->rgb.src_factor,
      r->rgb.dst_factor,
      r->alpha.src_factor,
      r->alpha.dst_factor,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(f); ++i) {
      enum pipe_blendfactor g = util_blendfactor_without_invert(f[i]);
      if (g == PIPE_BLENDFACTOR_DST_ALPHA ||
          g == PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE ||
          (i >= 2 && g == PIPE_BLENDFACTOR_DST_COLOR))
         return true;
   }

   if (!(r->colormask & BITFIELD_BIT(3)))
      return false;

   return r->alpha.func == PIPE_BLEND_MIN || r->alpha.func == PIPE_BLEND_MAX ||
          r->alpha.dst_factor != PIPE_BLENDFACTOR_ZERO;
}

struct pass_state {
   const pco_fs_data *fs;
   nir_lower_blend_options *opts;
   unsigned handled;
};

static bool lower_store(nir_builder *b, nir_intrinsic_instr *store, void *data)
{
   struct pass_state *state = data;

   /* pass_flags marks a store this pass emitted: never blend it again. */
   if (store->intrinsic != nir_intrinsic_store_output ||
       store->instr.pass_flags)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(store);
   int rt = rt_for_location(sem.location);
   if (rt < 0 || src1_rt_for_store(store) >= 0)
      return false;

   if (!(state->handled & BITFIELD_BIT(rt)))
      return false;

   nir_def *src = store->src[0].ssa;
   bool has_alpha = false, f16 = false, unorm = true;
   unsigned lanes = rt_sop_lanes(state->opts, rt, &has_alpha, &f16, &unorm);

   /* The dual-source colour may be stored after this one: blend where both
    * are defined.
    */
   nir_intrinsic_instr *src1_store = find_src1_store(store->instr.block, rt);
   nir_instr *last = &store->instr;
   if (src1_store && src1_store->instr.index > store->instr.index)
      last = &src1_store->instr;

   b->cursor = nir_before_instr(last);

   struct blend_ctx ctx = {
      .b = b,
      .rt = &state->opts->rt[rt],
      .has_alpha = has_alpha,
      .reads_dst = rt_reads_dst(&state->opts->rt[rt], lanes),
      .f16 = f16,
      .unorm = unorm,
   };
   for (unsigned c = 0; c < src->num_components && c < 4; ++c)
      ctx.src[c] = nir_channel(b, src, c);
   for (unsigned c = 0; c < 4; ++c)
      ctx.src1[c] = src1_store ? nir_channel(b, src1_store->src[0].ssa, c)
                               : nir_imm_float(b, 0.0f);

   /* Without blending, a channel that is a product of two values is
    * multiplied by the SOP that packs it: at most four slots for two lanes.
    */
   if (!PCO_DEBUG(NO_SOP_MUL) && !f16 && blend_replace(&ctx.rt->rgb) &&
       blend_replace(&ctx.rt->alpha)) {
      for (unsigned c = 0; c < src->num_components && c < 4; ++c) {
         nir_scalar s = nir_scalar_resolved(src, c);
         if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul ||
             s.def->bit_size != 32 ||
             !f16_safe_factor(nir_scalar_chase_alu_src(s, 0)) ||
             !f16_safe_factor(nir_scalar_chase_alu_src(s, 1))) {
            continue;
         }

         ctx.mul[c][0] = nir_mov_scalar(b, nir_scalar_chase_alu_src(s, 0));
         ctx.mul[c][1] = nir_mov_scalar(b, nir_scalar_chase_alu_src(s, 1));
      }
   }

   /* The destination pixel, packed, as the blend reads it. */
   const enum pipe_format fmt = state->opts->rt[rt].format;
   const bool round_alpha = (fmt == PIPE_FORMAT_R10G10B10A2_UNORM ||
                             fmt == PIPE_FORMAT_B10G10R10A2_UNORM) &&
                            rt_reads_dst_alpha(ctx.rt);
   nir_def *dst = nir_imm_int(b, 0);
   if (ctx.reads_dst) {
      sem.fb_fetch_output = true;
      for (unsigned dw = 0; dw < (f16 ? 2 : 1); ++dw) {
         dst = nir_load_output(b,
                               1,
                               32,
                               nir_imm_int(b, 0),
                               .base = nir_intrinsic_base(store),
                               .component = dw,
                               .dest_type = nir_type_invalid | 32,
                               .io_semantics = sem);
         if (round_alpha && dw == 1)
            dst = round_rgb10a2_alpha(b, dst);
         ctx.dst_dw[dw] = dst;
      }

      b->shader->info.outputs_read |= BITFIELD64_BIT(sem.location);
      b->shader->info.fs.uses_fbfetch_output = true;
      b->shader->info.fs.uses_sample_shading = true;
   }

   nir_def *packed = build_blend(&ctx, dst, lanes);
   assert(packed);

   sem.fb_fetch_output = false;
   nir_intrinsic_instr *packed_store = nir_store_output(b,
                    packed,
                    nir_imm_int(b, 0),
                    .base = nir_intrinsic_base(store),
                    .write_mask = BITFIELD_MASK(packed->num_components),
                    .src_type = nir_type_invalid | 32,
                    .component = 0,
                    .io_semantics = sem,
                    .io_xfb = nir_intrinsic_io_xfb(store));
   packed_store->instr.pass_flags = 1;

   nir_variable *var = nir_find_variable_with_location(b->shader,
                                                        nir_var_shader_out,
                                                        sem.location);
   if (var)
      var->type = glsl_uvec_type(packed->num_components);

   nir_instr_remove(&store->instr);
   if (src1_store)
      nir_instr_remove(&src1_store->instr);
   return true;
}

/**
 * \brief Blends 8-bit UNORM render targets with F16SOP.
 *
 * \param[in,out] shader NIR shader.
 * \param[in] fs Fragment data.
 * \param[in,out] opts Blend options; handled render targets lose their format.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_blend_sop(nir_shader *shader,
                             const pco_fs_data *fs,
                             nir_lower_blend_options *opts)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   if (fs->uses.multisampled || fs->uses.alpha_to_one ||
       fs->meta_present.color_write_enable)
      return false;

   struct pass_state state = { .fs = fs, .opts = opts };
   for (unsigned rt = 0; rt < ARRAY_SIZE(opts->rt); ++rt) {
      bool has_alpha = false, f16 = false, unorm = true;
      unsigned lanes = rt_sop_lanes(opts, rt, &has_alpha, &f16, &unorm);
      if (lanes && rt_fits(&opts->rt[rt], lanes, has_alpha, f16, unorm, 4))
         state.handled |= BITFIELD_BIT(rt);
   }

   if (!state.handled)
      return false;

   /* A render target with any store left unhandled goes to nir_lower_blend
    * whole, so every store of it must qualify: check first. A dual-source
    * colour is taken from the block of the store it blends with.
    */
   struct pass_state check = state;
   nir_foreach_function_impl (impl, shader) {
      nir_metadata_require(impl, nir_metadata_instr_index);
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;
            intr->instr.pass_flags = 0;
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            int src1_rt = src1_rt_for_store(intr);
            if (src1_rt >= 0) {
               nir_def *src1 = intr->src[0].ssa;
               if (src1->bit_size != 32 || src1->num_components != 4 ||
                   nir_intrinsic_write_mask(intr) != 0xf ||
                   find_src1_store(block, src1_rt) != intr)
                  check.handled &= ~BITFIELD_BIT(src1_rt);
               continue;
            }
            int rt = rt_for_location(sem.location);
            if (rt < 0)
               continue;
            nir_def *src = intr->src[0].ssa;
            bool has_alpha = false, f16 = false, unorm = true;
            unsigned lanes =
               rt_sop_lanes(opts, rt, &has_alpha, &f16, &unorm);
            if (src->bit_size != 32 || nir_intrinsic_component(intr) ||
                nir_intrinsic_write_mask(intr) !=
                   BITFIELD_MASK(src->num_components) ||
                src->num_components < (has_alpha ? 4 : lanes) ||
                !rt_fits(&opts->rt[rt],
                         lanes,
                         has_alpha,
                         f16,
                         unorm,
                         src->num_components))
               check.handled &= ~BITFIELD_BIT(rt);
         }
      }
   }

   state.handled = check.handled;
   if (!state.handled)
      return false;

   bool progress = nir_shader_intrinsics_pass(shader,
                                              lower_store,
                                              nir_metadata_control_flow,
                                              &state);

   u_foreach_bit (rt, state.handled)
      opts->rt[rt].format = PIPE_FORMAT_NONE;

   return progress;
}
