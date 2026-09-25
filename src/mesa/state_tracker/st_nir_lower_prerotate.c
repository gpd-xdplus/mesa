/*
 * Copyright 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

/**
 * Window pre-rotation: a window framebuffer may be allocated rotated by 90
 * or 270 degrees so that the compositor can scan it out without rotating it.
 * Rendering is rotated with STATE_FB_ROTATION = (a, b, tx, ty):
 *
 *  - the last pre-rasterization stage writes
 *    gl_Position.xy = (a*x + b*y, b*x + a*y), which the viewport (see
 *    st_update_viewport) maps onto the rotated buffer;
 *  - the fragment shader reads gl_FragCoord.xy back as
 *    (a*x + b*y + tx, b*x + a*y + ty) and derivatives as
 *    ddx = a*ddx + b*ddy, ddy = b*ddx + a*ddy.
 *
 * (1, 0, 0, 0) is the identity used for every other framebuffer.
 */

#include "st_nir.h"
#include "nir_builder.h"
#include "program/prog_statevars.h"
#include "program/prog_parameter.h"
#include "util/u_dynarray.h"

static nir_def *
load_rotation(nir_builder *b, struct gl_program *prog)
{
   static const gl_state_index16 tokens[STATE_LENGTH] = { STATE_FB_ROTATION };

   nir_variable *var = NULL;
   nir_foreach_variable_with_modes(v, b->shader, nir_var_uniform) {
      if (v->name && !strcmp(v->name, "gl_FbRotation")) {
         var = v;
         break;
      }
   }

   if (!var) {
      /* The "gl_" prefix gets slot-based state handling in uniform setup. */
      var = nir_state_variable_create(b->shader, glsl_vec4_type(),
                                      "gl_FbRotation", tokens);
      var->data.how_declared = nir_var_hidden;
      _mesa_add_state_reference(prog->Parameters, tokens);
   }

   return nir_load_var(b, var);
}

static nir_def *
rotate_xy(nir_builder *b, nir_def *rot, nir_def *x, nir_def *y, bool offset)
{
   nir_def *a = nir_f2fN(b, nir_channel(b, rot, 0), x->bit_size);
   nir_def *c = nir_f2fN(b, nir_channel(b, rot, 1), x->bit_size);
   nir_def *nx = nir_ffma(b, a, x, nir_fmul(b, c, y));
   nir_def *ny = nir_ffma(b, c, x, nir_fmul(b, a, y));
   if (offset) {
      nx = nir_fadd(b, nx, nir_f2fN(b, nir_channel(b, rot, 2), x->bit_size));
      ny = nir_fadd(b, ny, nir_f2fN(b, nir_channel(b, rot, 3), x->bit_size));
   }
   return nir_vec2(b, nx, ny);
}

/* System values may still be variables when this runs. */
static bool
is_sysval_deref(nir_intrinsic_instr *intr, gl_system_value sv)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;
   nir_variable *var =
      nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
   return var && var->data.mode == nir_var_system_value &&
          var->data.location == sv;
}

static bool
is_frag_coord(nir_intrinsic_instr *intr)
{
   if (is_sysval_deref(intr, SYSTEM_VALUE_FRAG_COORD))
      return true;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_frag_coord_xy:
      return true;
   case nir_intrinsic_load_interpolated_input:
      return nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS;
   default:
      return false;
   }
}

static bool
is_point_coord(nir_intrinsic_instr *intr)
{
   if (is_sysval_deref(intr, SYSTEM_VALUE_POINT_COORD))
      return true;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_point_coord_maybe_flipped:
      return true;
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
      return nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_PNTC;
   default:
      return false;
   }
}

/* First component a load covers; lowered I/O loads may be per component. */
static unsigned
load_component(nir_intrinsic_instr *intr)
{
   return nir_intrinsic_has_component(intr) ? nir_intrinsic_component(intr)
                                            : 0;
}

/* Loads x and y of the same input as intr, as a vec2. */
static nir_def *
load_xy(nir_builder *b, nir_intrinsic_instr *intr)
{
   if (load_component(intr) == 0 && intr->def.num_components >= 2)
      return nir_trim_vector(b, &intr->def, 2);

   nir_intrinsic_instr *xy =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   xy->num_components = 2;
   xy->def.num_components = 2;
   if (nir_intrinsic_has_component(xy))
      nir_intrinsic_set_component(xy, 0);
   nir_builder_instr_insert(b, &xy->instr);
   return &xy->def;
}

/* Replaces the x/y channels intr loads with those of xy. */
static void
replace_xy(nir_builder *b, nir_intrinsic_instr *intr, nir_def *xy)
{
   nir_def *def = &intr->def;
   const unsigned first = load_component(intr);
   nir_def *comps[4];
   for (unsigned i = 0; i < def->num_components; i++) {
      const unsigned c = first + i;
      comps[i] = c < 2 ? nir_channel(b, xy, c) : nir_channel(b, def, i);
   }
   nir_def_rewrite_uses_after(def, nir_vec(b, comps, def->num_components));
}

static bool
is_sample_pos(nir_intrinsic_instr *intr)
{
   return is_sysval_deref(intr, SYSTEM_VALUE_SAMPLE_POS) ||
          intr->intrinsic == nir_intrinsic_load_sample_pos ||
          intr->intrinsic == nir_intrinsic_load_sample_pos_or_center;
}

static bool
is_derivative(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
      return true;
   default:
      return false;
   }
}

static nir_def *
derivative(nir_builder *b, nir_intrinsic_op op, nir_def *v, bool y)
{
   switch (op) {
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy_fine:
      return y ? nir_ddy_fine(b, v) : nir_ddx_fine(b, v);
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy_coarse:
      return y ? nir_ddy_coarse(b, v) : nir_ddx_coarse(b, v);
   default:
      return y ? nir_ddy(b, v) : nir_ddx(b, v);
   }
}

static bool
lower_fs(nir_shader *nir, struct gl_program *prog)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct util_dynarray todo;
   util_dynarray_init(&todo, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (((is_frag_coord(intr) || is_point_coord(intr)) &&
              load_component(intr) < 2) ||
             is_derivative(intr) || is_sample_pos(intr) ||
             intr->intrinsic == nir_intrinsic_load_barycentric_at_offset)
            util_dynarray_append(&todo, intr);
      }
   }

   if (!util_dynarray_num_elements(&todo, nir_intrinsic_instr *)) {
      util_dynarray_fini(&todo);
      return false;
   }

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *rot = load_rotation(&b, prog);

   util_dynarray_foreach(&todo, nir_intrinsic_instr *, pintr) {
      nir_intrinsic_instr *intr = *pintr;
      nir_def *def = &intr->def;

      if (is_frag_coord(intr)) {
         b.cursor = nir_after_instr(&intr->instr);
         nir_def *in = load_xy(&b, intr);
         nir_def *xy = rotate_xy(&b, rot, nir_channel(&b, in, 0),
                                 nir_channel(&b, in, 1), true);
         replace_xy(&b, intr, xy);
         continue;
      }

      if (is_point_coord(intr)) {
         /* Upper-left sprite origin: 90 gives (t, 1 - s), 270 (1 - t, s)
          * (270 checked with dEQP builtin_variable.pointcoord). */
         b.cursor = nir_after_instr(&intr->instr);
         nir_def *in = load_xy(&b, intr);
         nir_def *s = nir_channel(&b, in, 0), *t = nir_channel(&b, in, 1);
         nir_def *a = nir_f2fN(&b, nir_channel(&b, rot, 0), s->bit_size);
         nir_def *c = nir_f2fN(&b, nir_channel(&b, rot, 1), s->bit_size);
         nir_def *zero = nir_imm_floatN_t(&b, 0.0, s->bit_size);
         nir_def *one = nir_imm_floatN_t(&b, 1.0, s->bit_size);
         nir_def *bp = nir_fmax(&b, c, zero);
         nir_def *bn = nir_fmax(&b, nir_fneg(&b, c), zero);
         nir_def *ns = nir_ffma(&b, a, s, nir_ffma(&b, bp, t,
                                nir_fmul(&b, bn, nir_fsub(&b, one, t))));
         nir_def *nt = nir_ffma(&b, a, t, nir_ffma(&b, bp, nir_fsub(&b, one, s),
                                nir_fmul(&b, bn, s)));
         replace_xy(&b, intr, nir_vec2(&b, ns, nt));
         continue;
      }

      if (intr->intrinsic == nir_intrinsic_load_barycentric_at_offset) {
         /* The offset is in window pixels: map it onto the buffer. */
         b.cursor = nir_before_instr(&intr->instr);
         nir_def *off = intr->src[0].ssa;
         nir_def *xy = rotate_xy(&b, rot, nir_channel(&b, off, 0),
                                 nir_channel(&b, off, 1), false);
         nir_src_rewrite(&intr->src[0], xy);
         continue;
      }

      if (is_sample_pos(intr)) {
         /* A position inside the pixel: rotate it about the centre. */
         b.cursor = nir_after_instr(&intr->instr);
         nir_def *half = nir_imm_floatN_t(&b, 0.5, def->bit_size);
         nir_def *p = nir_fsub(&b, nir_trim_vector(&b, def, 2), half);
         nir_def *xy = rotate_xy(&b, rot, nir_channel(&b, p, 0),
                                 nir_channel(&b, p, 1), false);
         nir_def_rewrite_uses_after(def, nir_fadd(&b, xy, half));
         continue;
      }

      const bool is_y = intr->intrinsic == nir_intrinsic_ddy ||
                        intr->intrinsic == nir_intrinsic_ddy_fine ||
                        intr->intrinsic == nir_intrinsic_ddy_coarse;
      b.cursor = nir_before_instr(&intr->instr);
      nir_def *v = intr->src[0].ssa;
      nir_def *dx = derivative(&b, intr->intrinsic, v, false);
      nir_def *dy = derivative(&b, intr->intrinsic, v, true);
      nir_def *a = nir_f2fN(&b, nir_channel(&b, rot, 0), v->bit_size);
      nir_def *c = nir_f2fN(&b, nir_channel(&b, rot, 1), v->bit_size);
      /* ddx = a*dx + b*dy; ddy = b*dx + a*dy */
      nir_def *res = is_y ? nir_ffma(&b, c, dx, nir_fmul(&b, a, dy))
                          : nir_ffma(&b, a, dx, nir_fmul(&b, c, dy));
      nir_def_replace(def, res);
   }

   util_dynarray_fini(&todo);
   return nir_progress(true, impl, nir_metadata_control_flow);
}

static bool
lower_position(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct gl_program *prog = data;

   if (intr->intrinsic != nir_intrinsic_store_output &&
       intr->intrinsic != nir_intrinsic_store_per_view_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_POS || nir_intrinsic_component(intr) != 0)
      return false;

   nir_def *pos = intr->src[0].ssa;
   if (pos->num_components < 2 ||
       (nir_intrinsic_write_mask(intr) & 0x3) != 0x3)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *rot = load_rotation(b, prog);
   nir_def *xy = rotate_xy(b, rot, nir_channel(b, pos, 0),
                           nir_channel(b, pos, 1), false);
   nir_def *comps[4];
   for (unsigned i = 0; i < pos->num_components; i++)
      comps[i] = i < 2 ? nir_channel(b, xy, i) : nir_channel(b, pos, i);
   nir_src_rewrite(&intr->src[0], nir_vec(b, comps, pos->num_components));
   return true;
}

/**
 * \param last_pre_raster Whether this is the last stage before rasterization.
 */
bool
st_nir_lower_prerotate(struct nir_shader *nir, struct gl_program *prog,
                       bool last_pre_raster)
{
   assert(nir->info.io_lowered);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      return lower_fs(nir, prog);

   if (!last_pre_raster)
      return false;

   return nir_shader_intrinsics_pass(nir, lower_position,
                                     nir_metadata_control_flow, prog);
}
