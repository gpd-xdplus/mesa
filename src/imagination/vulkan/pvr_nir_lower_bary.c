/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#include "pvr_nir_lower_bary.h"
#include "pvr_nir_lower_tess.h"

#include "nir_builder.h"
#include "poly/nir/poly_nir.h"
#include "util/bitscan.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

static bool is_bary_sysval(const nir_variable *var)
{
   return var->data.mode == nir_var_system_value &&
          (var->data.location == SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD ||
           var->data.location == SYSTEM_VALUE_BARYCENTRIC_LINEAR_COORD);
}

bool pvr_nir_fs_uses_bary(const nir_shader *fs)
{
   nir_foreach_variable_with_modes (var,
                                    fs,
                                    nir_var_system_value | nir_var_shader_in) {
      if (is_bary_sysval(var) ||
          (var->data.mode == nir_var_shader_in && var->data.per_vertex))
         return true;
   }

   return false;
}

static int alloc_slots(uint64_t *used, unsigned count)
{
   for (unsigned s = VARYING_SLOT_VAR0; s + count <= VARYING_SLOT_VAR31 + 1;
        s++) {
      const uint64_t mask = BITFIELD64_RANGE(s, count);
      if (!(*used & mask)) {
         *used |= mask;
         return s;
      }
   }

   return -1;
}

/* Turns the fragment shader's barycentrics into plain inputs and its
 * per-vertex inputs into flat arrays, in slots the producer leaves free.
 */
bool pvr_nir_lower_bary_fs(nir_shader *fs,
                           uint64_t producer_outputs,
                           struct pvr_bary_plan *plan)
{
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
   uint64_t used = producer_outputs | fs->info.inputs_read;

   plan->count = 0;

   nir_foreach_variable_with_modes (var,
                                    fs,
                                    nir_var_system_value | nir_var_shader_in) {
      const bool per_vertex =
         var->data.mode == nir_var_shader_in && var->data.per_vertex;
      if (!is_bary_sysval(var) && !per_vertex)
         continue;

      if (plan->count == PVR_BARY_MAX_VARS)
         goto fail;

      struct pvr_bary_var *bv = &plan->vars[plan->count++];
      unsigned count = 1;

      if (per_vertex) {
         bv->kind = PVR_BARY_PER_VERTEX;
         bv->type = glsl_get_array_element(var->type);
         bv->src = var->data.location;
         bv->slots = glsl_count_attribute_slots(bv->type, false);
         bv->frac = var->data.location_frac;
         count = 3 * bv->slots;
      } else {
         bv->kind = var->data.location == SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD
                       ? PVR_BARY_PERSP
                       : PVR_BARY_LINEAR;
      }

      const int slot = alloc_slots(&used, count);
      if (slot < 0)
         goto fail;

      bv->slot = slot;

      var->data.mode = nir_var_shader_in;
      var->data.location = slot;
      var->data.per_vertex = false;
      var->data.interpolation = bv->kind == PVR_BARY_PERSP ? INTERP_MODE_SMOOTH
                                : bv->kind == PVR_BARY_LINEAR
                                   ? INTERP_MODE_NOPERSPECTIVE
                                   : INTERP_MODE_FLAT;
   }

   nir_fixup_deref_modes(fs);
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
   return true;

fail:
   mesa_loge("pvr: no free varyings for fragment shader barycentrics");
   plan->count = 0;
   return false;
}

static void add_template(nir_shader *templates,
                         const struct glsl_type *type,
                         unsigned slot,
                         unsigned frac,
                         enum glsl_interp_mode interp)
{
   nir_variable *var =
      nir_variable_create(templates, nir_var_shader_out, type, "pvr_bary");
   var->data.location = slot;
   var->data.location_frac = frac;
   var->data.interpolation = interp;
}

/* One vector per slot: the rasterization shader keeps its variables. */
void pvr_nir_bary_add_templates(nir_shader *templates,
                                const struct pvr_bary_plan *plan)
{
   for (unsigned i = 0; i < plan->count; i++) {
      const struct pvr_bary_var *bv = &plan->vars[i];

      if (bv->kind != PVR_BARY_PER_VERTEX) {
         add_template(templates,
                      glsl_vec_type(3),
                      bv->slot,
                      0,
                      bv->kind == PVR_BARY_PERSP ? INTERP_MODE_SMOOTH
                                                 : INTERP_MODE_NOPERSPECTIVE);
         continue;
      }

      const bool split =
         glsl_type_is_struct_or_ifc(glsl_without_array(bv->type));

      for (unsigned v = 0; v < 3; v++) {
         const unsigned base = bv->slot + v * bv->slots;

         if (!split) {
            add_template(templates, bv->type, base, bv->frac, INTERP_MODE_FLAT);
            continue;
         }

         for (unsigned s = 0; s < bv->slots; s++) {
            unsigned rem;
            const struct glsl_type *leaf =
               pvr_glsl_slot_leaf(bv->type, s, &rem);
            if (!rem)
               add_template(templates, leaf, base + s, 0, INTERP_MODE_FLAT);
         }
      }
   }
}

/* comps components from frac of a slot of a primitive's vertex. */
typedef nir_def *(*bary_load_fn)(nir_builder *b,
                                 void *data,
                                 unsigned vertex,
                                 unsigned slot,
                                 unsigned frac,
                                 unsigned comps);

static void store_slot(nir_builder *b,
                       nir_def *value,
                       unsigned slot,
                       unsigned frac,
                       nir_alu_type type)
{
   nir_store_output(b,
                    value,
                    nir_imm_int(b, 0),
                    .component = frac,
                    .write_mask = nir_component_mask(value->num_components),
                    .src_type = type,
                    .io_semantics.location = slot,
                    .io_semantics.num_slots = 1);
}

/* Writes the extra varyings of a primitive's vertex out of nverts. */
static void bary_store(nir_builder *b,
                       const struct pvr_bary_plan *plan,
                       unsigned vertex,
                       unsigned nverts,
                       bary_load_fn load,
                       void *data)
{
   for (unsigned i = 0; i < plan->count; i++) {
      const struct pvr_bary_var *bv = &plan->vars[i];

      if (bv->kind != PVR_BARY_PER_VERTEX) {
         nir_def *w = nir_imm_vec3(b,
                                   vertex == 0 ? 1.0f : 0.0f,
                                   vertex == 1 ? 1.0f : 0.0f,
                                   vertex == 2 ? 1.0f : 0.0f);
         store_slot(b, w, bv->slot, 0, nir_type_float32);
         continue;
      }

      for (unsigned v = 0; v < 3; v++) {
         const unsigned src_vertex = MIN2(v, nverts - 1);

         for (unsigned s = 0; s < bv->slots; s++) {
            unsigned rem;
            const struct glsl_type *leaf =
               pvr_glsl_slot_leaf(bv->type, s, &rem);
            const unsigned comps = pvr_glsl_slot_words(bv->type, s);
            const nir_alu_type type =
               glsl_type_is_float_16_32(leaf) ? nir_type_float32
                                              : nir_type_uint32;

            nir_def *val =
               load(b, data, src_vertex, bv->src + s, bv->frac, comps);
            store_slot(b, val, bv->slot + v * bv->slots + s, bv->frac, type);
         }
      }
   }
}

static uint64_t plan_outputs(const struct pvr_bary_plan *plan)
{
   uint64_t mask = 0;

   for (unsigned i = 0; i < plan->count; i++) {
      const struct pvr_bary_var *bv = &plan->vars[i];
      const unsigned n = bv->kind == PVR_BARY_PER_VERTEX ? 3 * bv->slots : 1;
      mask |= BITFIELD64_RANGE(bv->slot, n);
   }

   return mask;
}

struct passthrough_ctx {
   const struct poly_passthrough_gs_key *key;
   unsigned start, step;
};

static nir_def *passthrough_load(nir_builder *b,
                                 void *data,
                                 unsigned vertex,
                                 unsigned slot,
                                 unsigned frac,
                                 unsigned comps)
{
   const struct passthrough_ctx *ctx = data;

   if (!(ctx->key->outputs & BITFIELD64_BIT(slot)))
      return nir_imm_zero(b, comps, 32);

   return nir_load_per_vertex_input(
      b,
      comps,
      32,
      nir_imm_int(b, ctx->start + vertex * ctx->step),
      nir_imm_int(b, 0),
      .component = frac,
      .io_semantics.location = slot,
      .io_semantics.num_slots = 1,
      .dest_type = ctx->key->output_types[slot]);
}

/* Adds the extra varyings to poly's passthrough geometry shader, whose
 * vertices are emitted in the input primitive's order.
 */
void pvr_nir_bary_passthrough_gs(nir_shader *gs,
                                 const struct poly_passthrough_gs_key *key,
                                 const struct pvr_bary_plan *plan)
{
   struct passthrough_ctx ctx = {
      .key = key,
      .start = key->prim == MESA_PRIM_LINES_ADJACENCY ? 1 : 0,
      .step = key->prim == MESA_PRIM_TRIANGLES_ADJACENCY ? 2 : 1,
   };
   const unsigned nverts = gs->info.gs.vertices_out;
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   nir_builder b = nir_builder_create(impl);
   unsigned vertex = 0;

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_emit_vertex)
            continue;

         b.cursor = nir_before_instr(instr);
         bary_store(&b, plan, vertex++, nverts, passthrough_load, &ctx);
      }
   }

   gs->info.outputs_written |= plan_outputs(plan);
   nir_progress(true, impl, nir_metadata_control_flow);
}

/* An application geometry shader re-emitted as separate primitives, each
 * vertex carrying its primitive's per-vertex data.
 */
struct api_slot {
   nir_io_semantics sem;
   unsigned offset;
   uint8_t mask;
   bool is_float;
   nir_variable *ring[3];
};

enum { RING_P2, RING_P1, RING_CUR };

struct api_ctx {
   struct api_slot *slots;
   nir_def *odd;
   const uint8_t *order[2];
};

static nir_def *ring_load(nir_builder *b,
                          const struct api_ctx *ctx,
                          unsigned vertex,
                          unsigned slot)
{
   struct api_slot *s = &ctx->slots[slot];
   nir_def *even = nir_load_var(b, s->ring[ctx->order[0][vertex]]);

   if (!ctx->odd)
      return even;

   nir_def *odd = nir_load_var(b, s->ring[ctx->order[1][vertex]]);
   return nir_bcsel(b, ctx->odd, odd, even);
}

static nir_def *api_load(nir_builder *b,
                         void *data,
                         unsigned vertex,
                         unsigned slot,
                         unsigned frac,
                         unsigned comps)
{
   const struct api_ctx *ctx = data;

   if (!ctx->slots[slot].mask)
      return nir_imm_zero(b, comps, 32);

   return nir_channels(b,
                       ring_load(b, ctx, vertex, slot),
                       BITFIELD_RANGE(frac, comps));
}

static void api_emit(nir_builder *b,
                     const struct api_ctx *ctx,
                     const struct pvr_bary_plan *plan,
                     unsigned vertex,
                     unsigned nverts)
{
   for (unsigned slot = 0; slot < NUM_TOTAL_VARYING_SLOTS; slot++) {
      const struct api_slot *s = &ctx->slots[slot];
      if (!s->mask)
         continue;

      nir_def *val = ring_load(b, ctx, vertex, slot);
      u_foreach_bit (c, s->mask) {
         nir_store_output(b,
                          nir_channel(b, val, c),
                          nir_imm_int(b, s->offset),
                          .component = c,
                          .write_mask = 1,
                          .src_type = s->is_float ? nir_type_float32
                                                  : nir_type_uint32,
                          .io_semantics = s->sem);
      }
   }

   bary_store(b, plan, vertex, nverts, api_load, (void *)ctx);
   nir_emit_vertex(b, 0);
}

static void ring_shift(nir_builder *b, struct api_slot *slots)
{
   for (unsigned slot = 0; slot < NUM_TOTAL_VARYING_SLOTS; slot++) {
      struct api_slot *s = &slots[slot];
      if (!s->mask)
         continue;

      nir_copy_var(b, s->ring[RING_P2], s->ring[RING_P1]);
      nir_copy_var(b, s->ring[RING_P1], s->ring[RING_CUR]);
   }
}

bool pvr_nir_lower_bary_api_gs(nir_shader *gs,
                               const struct pvr_bary_plan *plan,
                               bool provoking_last)
{
   if (gs->info.gs.active_stream_mask > 1)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   struct api_slot *slots =
      rzalloc_array(NULL, struct api_slot, NUM_TOTAL_VARYING_SLOTS);
   struct util_dynarray instrs;
   util_dynarray_init(&instrs, NULL);
   bool ok = true;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_emit_vertex ||
             intr->intrinsic == nir_intrinsic_end_primitive) {
            util_dynarray_append(&instrs, intr);
            continue;
         }

         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;

         const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         if (!nir_src_is_const(intr->src[1]) || sem.high_16bits) {
            ok = false;
            continue;
         }

         const unsigned offset = nir_src_as_uint(intr->src[1]);
         struct api_slot *s = &slots[sem.location + offset];
         s->sem = sem;
         s->offset = offset;
         s->mask |= nir_intrinsic_write_mask(intr)
                    << nir_intrinsic_component(intr);
         s->is_float = nir_alu_type_get_base_type(
                          nir_intrinsic_src_type(intr)) == nir_type_float;
         util_dynarray_append(&instrs, intr);
      }
   }

   if (!ok) {
      util_dynarray_fini(&instrs);
      ralloc_free(slots);
      return false;
   }

   for (unsigned slot = 0; slot < NUM_TOTAL_VARYING_SLOTS; slot++) {
      if (!slots[slot].mask)
         continue;

      for (unsigned r = 0; r < 3; r++) {
         slots[slot].ring[r] =
            nir_local_variable_create(impl, glsl_uvec4_type(), "pvr_ring");
      }
   }

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_variable *count =
      nir_local_variable_create(impl, glsl_uint_type(), "pvr_ring_n");
   nir_store_var(&b, count, nir_imm_int(&b, 0), 1);

   const enum mesa_prim out = gs->info.gs.output_primitive;
   const unsigned nverts = out == MESA_PRIM_POINTS ? 1
                           : out == MESA_PRIM_LINE_STRIP ? 2
                                                         : 3;

   /* Vertex order of even and odd strip triangles (or segments), by ring
    * entry; it follows the provoking vertex like the strip's own.
    */
   static const uint8_t tri_even[] = { RING_P2, RING_P1, RING_CUR };
   static const uint8_t tri_odd_first[] = { RING_P2, RING_CUR, RING_P1 };
   static const uint8_t tri_odd_last[] = { RING_P1, RING_P2, RING_CUR };
   static const uint8_t line[] = { RING_P1, RING_CUR };
   static const uint8_t point[] = { RING_CUR };

   util_dynarray_foreach (&instrs, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      b.cursor = nir_before_instr(&intr->instr);

      if (intr->intrinsic == nir_intrinsic_store_output) {
         const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         struct api_slot *s =
            &slots[sem.location + nir_src_as_uint(intr->src[1])];
         nir_def *val = intr->src[0].ssa;
         const unsigned first = nir_intrinsic_component(intr);
         const unsigned mask = nir_intrinsic_write_mask(intr);
         nir_def *chans[4];

         if (val->bit_size != 32)
            val = s->is_float ? nir_f2f32(&b, val) : nir_u2u32(&b, val);

         for (unsigned c = 0; c < 4; c++) {
            chans[c] = (c >= first && (mask & BITFIELD_BIT(c - first)))
                          ? nir_channel(&b, val, c - first)
                          : nir_undef(&b, 1, 32);
         }

         nir_store_var(&b,
                       s->ring[RING_CUR],
                       nir_vec(&b, chans, 4),
                       mask << first);
         nir_instr_remove(&intr->instr);
         continue;
      }

      if (nir_intrinsic_stream_id(intr) != 0)
         continue;

      if (intr->intrinsic == nir_intrinsic_end_primitive) {
         nir_store_var(&b, count, nir_imm_int(&b, 0), 1);
         nir_instr_remove(&intr->instr);
         continue;
      }

      nir_def *n = nir_load_var(&b, count);
      struct api_ctx ctx = { .slots = slots };

      if (nverts == 1) {
         ctx.order[0] = point;
         api_emit(&b, &ctx, plan, 0, 1);
      } else {
         nir_push_if(&b, nir_uge_imm(&b, n, nverts - 1));
         {
            if (nverts == 3) {
               ctx.odd = nir_i2b(&b, nir_iand_imm(&b, n, 1));
               ctx.order[0] = tri_even;
               ctx.order[1] = provoking_last ? tri_odd_last : tri_odd_first;
            } else {
               ctx.order[0] = line;
            }

            for (unsigned v = 0; v < nverts; v++)
               api_emit(&b, &ctx, plan, v, nverts);

            nir_end_primitive(&b, 0);
         }
         nir_pop_if(&b, NULL);
      }

      ring_shift(&b, slots);
      nir_store_var(&b, count, nir_iadd_imm(&b, n, 1), 1);
      nir_instr_remove(&intr->instr);
   }

   const unsigned max = gs->info.gs.vertices_out;
   if (nverts > 1 && max >= nverts)
      gs->info.gs.vertices_out = (max - (nverts - 1)) * nverts;

   gs->info.outputs_written |= plan_outputs(plan);

   util_dynarray_fini(&instrs);
   ralloc_free(slots);

   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, gs, nir_lower_vars_to_ssa);
   return true;
}
