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
   nir_def *consts;
   nir_def *const_comp[4]; /* one def per channel, so a slot is shared */
   /* Factors of a colour channel that is a product, for a plain write. */
   nir_def *mul[4][2];
   const nir_lower_blend_rt *rt;
   bool has_alpha;
   bool reads_dst;
};

/* Distinct keys standing for the colour and constant channels in a dry run. */
static nir_def dry_values[8];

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
      sel = SOP_SEL_S0_U8(chan);
      break;

   case PIPE_BLENDFACTOR_DST_ALPHA:
      sel = SOP_SEL_S0_U8(3);
      break;

   case PIPE_BLENDFACTOR_CONST_COLOR:
      sel = slot_value(in, load_const_comp(ctx, chan), true);
      clamp = true;
      break;

   case PIPE_BLENDFACTOR_CONST_ALPHA:
      sel = slot_value(in, load_const_comp(ctx, 3), true);
      clamp = true;
      break;

   default:
      return false;
   }

   if (sel == ~0U)
      return false;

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
   in->clamp |= BITFIELD_BIT(hi ? 2 : 0);
   in->sel[dst_pos] = ctx->reads_dst ? SOP_SEL_S0_U8(chan) : SOP_SEL_ZERO;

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
   case PIPE_BLENDFACTOR_SRC1_COLOR:
   case PIPE_BLENDFACTOR_SRC1_ALPHA:
      return false;
   default:
      return true;
   }
}

/* Whether a render target's blend can go through SOP, and its lane count. */
static unsigned rt_sop_lanes(const nir_lower_blend_options *opts,
                             unsigned rt,
                             bool *has_alpha)
{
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
      *has_alpha = false;
      lanes = 3;
      break;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_A4R4G4B4_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
      *has_alpha = true;
      lanes = 4;
      break;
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

static nir_def *emit_sop(nir_builder *b, nir_def *s0, struct sop_instr *in)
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
   unsigned cfg = in->jop | in->kop << 3 | SOP_FMT_U8 << 6 | in->jlane << 8 |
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
         acc = emit_sop(ctx->b, acc, &in);
   }

   return ctx->b ? acc : &dry_values[0];
}

/* Whether a blend of this render target with a colour of num_comps
 * components fits the operand slots: a dry run of build_blend.
 */
static bool rt_fits(const nir_lower_blend_rt *rt,
                    unsigned lanes,
                    bool has_alpha,
                    unsigned num_comps)
{
   struct blend_ctx ctx = {
      .rt = rt,
      .has_alpha = has_alpha,
      .reads_dst = rt_reads_dst(rt, lanes),
   };
   for (unsigned c = 0; c < MIN2(num_comps, 4); ++c)
      ctx.src[c] = &dry_values[c];

   return build_blend(&ctx, NULL, lanes) != NULL;
}

static int rt_for_location(gl_frag_result location)
{
   if (location < FRAG_RESULT_DATA0 || location > FRAG_RESULT_DATA7)
      return -1;

   return location - FRAG_RESULT_DATA0;
}

struct pass_state {
   const pco_fs_data *fs;
   nir_lower_blend_options *opts;
   unsigned handled;
};

static bool lower_store(nir_builder *b, nir_intrinsic_instr *store, void *data)
{
   struct pass_state *state = data;

   if (store->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(store);
   int rt = rt_for_location(sem.location);
   if (rt < 0 || sem.dual_source_blend_index)
      return false;

   if (!(state->handled & BITFIELD_BIT(rt)))
      return false;

   nir_def *src = store->src[0].ssa;
   bool has_alpha = false;
   unsigned lanes = rt_sop_lanes(state->opts, rt, &has_alpha);

   b->cursor = nir_before_instr(&store->instr);

   struct blend_ctx ctx = {
      .b = b,
      .rt = &state->opts->rt[rt],
      .has_alpha = has_alpha,
      .reads_dst = rt_reads_dst(&state->opts->rt[rt], lanes),
   };
   for (unsigned c = 0; c < src->num_components && c < 4; ++c)
      ctx.src[c] = nir_channel(b, src, c);

   /* Without blending, a channel that is a product of two values is
    * multiplied by the SOP that packs it: at most four slots for two lanes.
    */
   if (!PCO_DEBUG(NO_SOP_MUL) && blend_replace(&ctx.rt->rgb) &&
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
   nir_def *dst = nir_imm_int(b, 0);
   if (ctx.reads_dst) {
      sem.fb_fetch_output = true;
      dst = nir_load_output(b,
                            1,
                            32,
                            nir_imm_int(b, 0),
                            .base = nir_intrinsic_base(store),
                            .component = 0,
                            .dest_type = nir_type_invalid | 32,
                            .io_semantics = sem);

      b->shader->info.outputs_read |= BITFIELD64_BIT(sem.location);
      b->shader->info.fs.uses_fbfetch_output = true;
      b->shader->info.fs.uses_sample_shading = true;
   }

   nir_def *packed = build_blend(&ctx, dst, lanes);
   assert(packed);

   sem.fb_fetch_output = false;
   nir_store_output(b,
                    packed,
                    nir_imm_int(b, 0),
                    .base = nir_intrinsic_base(store),
                    .write_mask = 1,
                    .src_type = nir_type_invalid | 32,
                    .component = 0,
                    .io_semantics = sem,
                    .io_xfb = nir_intrinsic_io_xfb(store));

   nir_variable *var = nir_find_variable_with_location(b->shader,
                                                        nir_var_shader_out,
                                                        sem.location);
   if (var)
      var->type = glsl_uvec_type(1);

   nir_instr_remove(&store->instr);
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
      bool has_alpha = false;
      unsigned lanes = rt_sop_lanes(opts, rt, &has_alpha);
      if (lanes && rt_fits(&opts->rt[rt], lanes, has_alpha, 4))
         state.handled |= BITFIELD_BIT(rt);
   }

   if (!state.handled)
      return false;

   /* A render target with any store left unhandled goes to nir_lower_blend
    * whole, so every store of it must qualify: check first.
    */
   struct pass_state check = state;
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            int rt = rt_for_location(sem.location);
            if (rt < 0)
               continue;
            if (sem.dual_source_blend_index) {
               check.handled &= ~BITFIELD_BIT(rt);
               continue;
            }
            nir_def *src = intr->src[0].ssa;
            bool has_alpha = false;
            unsigned lanes = rt_sop_lanes(opts, rt, &has_alpha);
            if (src->bit_size != 32 || nir_intrinsic_component(intr) ||
                nir_intrinsic_write_mask(intr) !=
                   BITFIELD_MASK(src->num_components) ||
                src->num_components < (has_alpha ? 4 : lanes) ||
                !rt_fits(&opts->rt[rt], lanes, has_alpha, src->num_components))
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
