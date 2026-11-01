/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

#include "pvr_nir_lower_tess.h"

#include <stddef.h>

#include "nir_builder.h"
#include "nir_xfb_info.h"
#include "poly/geometry.h"
#include "poly/nir/poly_nir.h"
#include "util/macros.h"
#include "util/ralloc.h"

static nir_def *load_tess_push(nir_builder *b, unsigned bit_size, size_t offset)
{
   unsigned dwords = bit_size / 32;
   nir_def *value =
      nir_load_push_constant(b,
                             dwords,
                             32,
                             nir_imm_int(b, PVR_TESS_PUSH_OFFSET + offset),
                             .base = 0,
                             .range = PVR_TESS_PUSH_END);

   return bit_size == 64 ? nir_pack_64_2x32(b, value) : value;
}

#define TESS_PUSH(b, field)                                                   \
   load_tess_push(b,                                                          \
                  sizeof(((struct pvr_tess_push *)0)->field) * 8,             \
                  offsetof(struct pvr_tess_push, field))

static bool lower_instance_index(nir_builder *b,
                                 nir_intrinsic_instr *intr,
                                 UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_instance_id)
      return false;

   /* The driver's instance ID includes the base; the emulation's does not. */
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *index = nir_iadd(b, &intr->def, nir_load_base_instance(b));
   nir_def_rewrite_uses_after(&intr->def, index);

   return true;
}

bool pvr_nir_lower_instance_index(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir,
                                     lower_instance_index,
                                     nir_metadata_control_flow,
                                     NULL);
}

static bool pull_vertex_attrib(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               void *cb_data)
{
   const struct pvr_tess_attrib *attribs = cb_data;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   gl_vert_attrib location = nir_intrinsic_io_semantics(intr).location;
   assert(location >= VERT_ATTRIB_GENERIC0);

   const struct pvr_tess_attrib *attrib =
      &attribs[location - VERT_ATTRIB_GENERIC0];
   assert(attrib->present);
   assert(intr->def.num_components == 1 && intr->def.bit_size == 32);

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *vb = nir_iadd_imm(b,
                              TESS_PUSH(b, vb_table),
                              attrib->binding * sizeof(struct pvr_tess_vb));
   nir_def *vb_addr = nir_load_global_constant(b,
                                               1,
                                               64,
                                               vb,
                                               .align_mul = 8);
   nir_def *stride_size =
      nir_load_global_constant(b,
                               2,
                               32,
                               nir_iadd_imm(b,
                                            vb,
                                            offsetof(struct pvr_tess_vb,
                                                     stride)),
                               .align_mul = 8);

   nir_def *index;
   if (attrib->per_instance) {
      index = nir_load_base_instance(b);
      if (attrib->divisor) {
         index = nir_iadd(b,
                          index,
                          nir_udiv_imm(b,
                                       nir_load_instance_id(b),
                                       attrib->divisor));
      }
   } else {
      index = nir_load_vertex_id(b);
   }

   const unsigned comp_offset = nir_intrinsic_component(intr) * 4;
   const unsigned offset = attrib->offset + comp_offset;
   /* Formats under 4 bytes end inside the word. */
   const unsigned bytes =
      attrib->size > comp_offset ? MIN2(attrib->size - comp_offset, 4) : 4;
   nir_def *byte_offset =
      nir_iadd_imm(b, nir_imul(b, index, nir_channel(b, stride_size, 0)), offset);

   /* Reads past the bound range return zero. */
   nir_def *in_bounds = nir_ult(b,
                                nir_iadd_imm(b, byte_offset, bytes - 1),
                                nir_channel(b, stride_size, 1));

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *value;
   nir_push_if(b, in_bounds);
   {
      /* Strides and offsets need not be 4-aligned; loads drop the low bits. */
      nir_def *addr = nir_iadd(b, vb_addr, nir_u2u64(b, byte_offset));
      nir_def *lo_addr = nir_iand_imm(b, addr, ~(uint64_t)3);
      nir_def *shift = nir_ishl_imm(b, nir_iand_imm(b, byte_offset, 3), 3);
      nir_def *lo =
         nir_load_global_constant(b, 1, 32, lo_addr, .align_mul = 4);
      nir_def *hi;
      /* The next word only when the attribute reaches into it. */
      nir_push_if(b,
                  nir_ugt_imm(b,
                              nir_iadd_imm(b, nir_iand_imm(b, byte_offset, 3),
                                           bytes),
                              4));
      {
         hi = nir_load_global_constant(b,
                                       1,
                                       32,
                                       nir_iadd_imm(b, lo_addr, 4),
                                       .align_mul = 4);
      }
      nir_pop_if(b, NULL);
      hi = nir_if_phi(b, hi, nir_imm_int(b, 0));
      value = nir_bcsel(b,
                        nir_ieq_imm(b, shift, 0),
                        lo,
                        nir_ior(b,
                                nir_ushr(b, lo, shift),
                                nir_ishl(b, hi, nir_isub_imm(b, 32, shift))));
   }
   nir_pop_if(b, NULL);
   value = nir_if_phi(b, value, zero);

   nir_def_replace(&intr->def, value);

   return true;
}

bool pvr_nir_pull_vertex_attribs(
   nir_shader *nir,
   const struct pvr_tess_attrib attribs[static PVR_TESS_MAX_ATTRIBS])
{
   return nir_shader_intrinsics_pass(nir,
                                     pull_vertex_attrib,
                                     nir_metadata_none,
                                     (void *)attribs);
}

static bool lower_vertex_id_zero_base(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_channel(b, nir_load_global_invocation_id(b, 32), 0));

   return true;
}

bool pvr_nir_lower_vertex_id_zero_base(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir,
                                     lower_vertex_id_zero_base,
                                     nir_metadata_control_flow,
                                     NULL);
}

/* Workgroups round the vertex count up; the extra invocations return. */
void pvr_nir_guard_sw_vs(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *vp = nir_load_vertex_param_buffer_poly(&b);
   nir_def *verts = nir_load_global_constant(
      &b,
      1,
      32,
      nir_iadd_imm(&b,
                   vp,
                   offsetof(struct poly_vertex_params, verts_per_instance)),
      .align_mul = 4);
   nir_def *vertex = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_push_if(&b, nir_uge(&b, vertex, verts));
   {
      nir_jump(&b, nir_jump_return);
   }
   nir_pop_if(&b, NULL);

   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_lower_returns);
}

/* The geometry shader runs per input primitive; rounded-up workgroups
 * return early.
 */
void pvr_nir_guard_gs(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *p = nir_load_geometry_param_buffer_poly(&b);
   nir_def *prims = nir_load_global_constant(
      &b,
      1,
      32,
      nir_iadd_imm(&b, p, offsetof(struct poly_geometry_params, grid)),
      .align_mul = 4);
   nir_def *prim = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_push_if(&b, nir_uge(&b, prim, prims));
   {
      nir_jump(&b, nir_jump_return);
   }
   nir_pop_if(&b, NULL);

   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_lower_returns);
}

static nir_def *load_through(nir_builder *b, nir_def *addr)
{
   return nir_load_global_constant(b, 1, 32, addr, .align_mul = 4);
}

struct tess_sysval_state {
   uint64_t vs_outputs;
   bool provoking_last;
   bool provoking_dynamic;
};

static bool lower_tess_sysval(nir_builder *b,
                              nir_intrinsic_instr *intr,
                              void *cb_data)
{
   const struct tess_sysval_state *state = cb_data;
   bool is_compute = b->shader->info.stage == MESA_SHADER_COMPUTE;
   nir_def *repl;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_geometry_param_buffer_poly:
      repl = TESS_PUSH(b, geometry_params);
      break;

   case nir_intrinsic_load_ro_sink_address_poly:
      repl = TESS_PUSH(b, sink);
      break;

   case nir_intrinsic_ro_to_rw_poly: {
      nir_def *sink = TESS_PUSH(b, sink);
      repl = nir_bcsel(b,
                       nir_ieq(b, intr->src[0].ssa, sink),
                       nir_iadd_imm(b, sink, PVR_SINK_RW_OFFSET),
                       intr->src[0].ssa);
      break;
   }

   case nir_intrinsic_load_stat_query_address_poly:
      repl = nir_load_global_constant(
         b,
         1,
         64,
         nir_iadd_imm(b, TESS_PUSH(b, stats), nir_intrinsic_base(intr) * 8),
         .align_mul = 8);
      break;

   case nir_intrinsic_load_provoking_last:
      if (state->provoking_dynamic) {
         repl = nir_u2uN(b, TESS_PUSH(b, provoking_last), intr->def.bit_size);
      } else {
         repl = nir_imm_intN_t(b, state->provoking_last, intr->def.bit_size);
      }
      break;

   case nir_intrinsic_load_rasterization_stream:
      repl = nir_imm_intN_t(b, 0, intr->def.bit_size);
      break;

   case nir_intrinsic_load_tess_param_buffer_poly:
      repl = TESS_PUSH(b, tess_params);
      break;

   case nir_intrinsic_load_vertex_param_buffer_poly:
      repl = TESS_PUSH(b, vertex_params);
      break;

   case nir_intrinsic_load_vs_outputs_poly:
      repl = nir_imm_int64(b, state->vs_outputs);
      break;

   case nir_intrinsic_load_index_size_poly:
      repl = TESS_PUSH(b, index_size_B);
      break;

   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
      if (!is_compute)
         return false;

      repl = load_through(b, TESS_PUSH(b, first_vertex_addr));
      break;

   case nir_intrinsic_load_base_instance:
      if (!is_compute)
         return false;

      repl = load_through(b, TESS_PUSH(b, base_instance_addr));
      break;

   case nir_intrinsic_load_draw_id:
      if (!is_compute)
         return false;

      repl = TESS_PUSH(b, draw_id);
      break;

   default:
      return false;
   }

   nir_def_replace(&intr->def, repl);

   return true;
}

static bool lower_sw_view_index(nir_builder *b,
                                nir_intrinsic_instr *intr,
                                UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, TESS_PUSH(b, view_index));
   return true;
}

/* Multiview replays a software draw per view: the emulated stages read the
 * replayed view, and the rasterizing stage culls itself in the other views.
 */
bool pvr_nir_lower_sw_view_index(nir_shader *nir, bool rast)
{
   bool progress = nir_shader_intrinsics_pass(nir,
                                              lower_sw_view_index,
                                              nir_metadata_control_flow,
                                              NULL);
   if (!rast)
      return progress;

   nir_variable *pos =
      nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
   if (!pos) {
      pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(),
                                "pos");
      pos->data.location = VARYING_SLOT_POS;
      nir->info.outputs_written |= VARYING_BIT_POS;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_push_if(&b, nir_ine(&b, TESS_PUSH(&b, view_index), nir_load_view_index(&b)));
   {
      nir_store_var(&b, pos, nir_imm_vec4(&b, 2.0f, 2.0f, 0.0f, 1.0f), 0xf);
   }
   nir_pop_if(&b, NULL);

   nir_progress(true, impl, nir_metadata_none);
   return true;
}

bool pvr_nir_lower_tess_sysvals(nir_shader *nir,
                                uint64_t vs_outputs,
                                bool provoking_last,
                                bool provoking_dynamic)
{
   struct tess_sysval_state state = {
      .vs_outputs = vs_outputs,
      .provoking_last = provoking_last,
      .provoking_dynamic = provoking_dynamic,
   };

   return nir_shader_intrinsics_pass(nir,
                                     lower_tess_sysval,
                                     nir_metadata_control_flow,
                                     &state);
}

/* Describes the lowered vertex shader's outputs for poly's passthrough
 * geometry shader, transform feedback included.
 */
struct poly_passthrough_gs_key *
pvr_nir_passthrough_gs_key(void *mem_ctx,
                           const nir_shader *vs,
                           enum mesa_prim prim)
{
   const unsigned xfb_outputs = vs->xfb_info ? vs->xfb_info->output_count : 0;
   struct poly_passthrough_gs_key *key =
      rzalloc_size(mem_ctx, poly_passthrough_gs_key_size(xfb_outputs));

   key->outputs = vs->info.outputs_written;
   key->clip_distance_array_size = vs->info.clip_distance_array_size;
   key->cull_distance_array_size = vs->info.cull_distance_array_size;
   key->prim = prim;

   nir_foreach_function_impl (impl, vs) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;

            const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            const unsigned loc =
               sem.location + nir_src_as_uint(intr->src[1]);
            const unsigned comps = nir_intrinsic_component(intr) +
                                   util_last_bit(nir_intrinsic_write_mask(intr));
            const nir_alu_type base =
               nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));

            key->output_components[loc] =
               MAX2(key->output_components[loc], comps);
            key->output_types[loc] =
               (base == nir_type_float ? nir_type_float : nir_type_uint) | 32;
         }
      }
   }

   if (xfb_outputs) {
      memcpy(&key->xfb_info, vs->xfb_info, nir_xfb_info_size(xfb_outputs));

      for (unsigned i = 0; i < MAX_XFB_BUFFERS; i++)
         key->xfb_stride[i] = vs->xfb_info->buffers[i].stride / 4;
   }

   return key;
}

/* The vector holding a slot of a varying's type; rem is the slot within it,
 * non-zero only for the second slot of a 3- or 4-wide 64-bit vector.
 */
const struct glsl_type *pvr_glsl_slot_leaf(const struct glsl_type *type,
                                           unsigned slot,
                                           unsigned *rem)
{
   if (glsl_type_is_array(type) || glsl_type_is_matrix(type)) {
      const struct glsl_type *elem = glsl_type_is_array(type)
                                        ? glsl_get_array_element(type)
                                        : glsl_get_column_type(type);
      return pvr_glsl_slot_leaf(elem,
                                slot % glsl_count_attribute_slots(elem, false),
                                rem);
   }

   if (glsl_type_is_struct_or_ifc(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         const struct glsl_type *field = glsl_get_struct_field(type, i);
         const unsigned n = glsl_count_attribute_slots(field, false);

         if (slot < n)
            return pvr_glsl_slot_leaf(field, slot, rem);

         slot -= n;
      }
   }

   *rem = slot;
   return type;
}

/* 32-bit words a slot of a varying's type holds. */
unsigned pvr_glsl_slot_words(const struct glsl_type *type, unsigned slot)
{
   unsigned rem;
   const struct glsl_type *leaf = pvr_glsl_slot_leaf(type, slot, &rem);
   const unsigned words = glsl_get_vector_elements(leaf) *
                          (glsl_type_is_64bit(leaf) ? 2 : 1);

   return MIN2(words - 4 * rem, 4);
}

/* The variable holding an output slot and component, cloned from the
 * vertex shader's when first used.
 */
static nir_variable *find_output_var(nir_shader *nir,
                                     const nir_shader *templates,
                                     unsigned location,
                                     unsigned component)
{
   const nir_shader *shaders[] = { nir, templates };

   for (unsigned i = 0; i < ARRAY_SIZE(shaders); i++) {
      nir_foreach_shader_out_variable (var, shaders[i]) {
         const unsigned slots = glsl_count_attribute_slots(var->type, false);

         if (var->data.compact || location < var->data.location ||
             location >= var->data.location + slots ||
             component < var->data.location_frac ||
             component >= var->data.location_frac +
                             pvr_glsl_slot_words(var->type,
                                                 location -
                                                    var->data.location)) {
            continue;
         }

         if (shaders[i] == nir)
            return var;

         /* Capture is memory stores here; unread outputs must be removable. */
         nir_variable *clone = nir_variable_clone(var, nir);

         /* The rasterization shader keeps its variables: no structs. */
         if (glsl_type_is_struct_or_ifc(glsl_without_array(var->type))) {
            unsigned rem;
            clone->type = pvr_glsl_slot_leaf(var->type,
                                             location - var->data.location,
                                             &rem);
            clone->data.location = location - rem;
            clone->num_members = 0;
            clone->members = NULL;
         }

         clone->data.always_active_io = false;
         clone->data.explicit_xfb_buffer = false;
         clone->data.explicit_xfb_stride = false;
         clone->data.explicit_offset = false;
         nir_shader_add_variable(nir, clone);
         return clone;
      }
   }

   /* Only the point size the rasterizer needs has no template. */
   const struct glsl_type *type = location == VARYING_SLOT_PSIZ
                                     ? glsl_float_type()
                                     : glsl_vec4_type();
   nir_variable *var =
      nir_variable_create(nir, nir_var_shader_out, type, NULL);
   var->data.location = location;

   return var;
}

/* Walks arrays, matrix columns and struct members down to the vector that
 * holds a slot; rem is the slot within that vector.
 */
static nir_deref_instr *deref_slot(nir_builder *b,
                                   nir_deref_instr *deref,
                                   unsigned slot,
                                   unsigned *rem)
{
   const struct glsl_type *type = deref->type;

   if (glsl_type_is_array(type) || glsl_type_is_matrix(type)) {
      const struct glsl_type *elem = glsl_type_is_array(type)
                                        ? glsl_get_array_element(type)
                                        : glsl_get_column_type(type);
      const unsigned n = glsl_count_attribute_slots(elem, false);

      return deref_slot(b,
                        nir_build_deref_array_imm(b, deref, slot / n),
                        slot % n,
                        rem);
   }

   if (glsl_type_is_struct_or_ifc(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         const unsigned field =
            glsl_count_attribute_slots(glsl_get_struct_field(type, i), false);

         if (slot < field)
            return deref_slot(b, nir_build_deref_struct(b, deref, i), slot, rem);

         slot -= field;
      }
   }

   *rem = slot;
   return deref;
}

static bool output_to_var(nir_builder *b,
                          nir_intrinsic_instr *intr,
                          void *cb_data)
{
   const nir_shader *templates = cb_data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const unsigned loc = sem.location + nir_src_as_uint(intr->src[1]);
   const unsigned first = nir_intrinsic_component(intr);
   const unsigned mask = nir_intrinsic_write_mask(intr);
   nir_def *value = intr->src[0].ssa;

   b->cursor = nir_before_instr(&intr->instr);

   u_foreach_bit (c, mask) {
      nir_variable *var =
         find_output_var(b->shader, templates, loc, first + c);
      unsigned rem;
      nir_deref_instr *deref = deref_slot(b,
                                          nir_build_deref_var(b, var),
                                          loc - var->data.location,
                                          &rem);
      const unsigned comps = glsl_get_components(deref->type);
      const unsigned bits = glsl_get_bit_size(deref->type);
      unsigned chan = first + c - var->data.location_frac;
      nir_def *chans[NIR_MAX_VEC_COMPONENTS];

      for (unsigned i = 0; i < comps; i++)
         chans[i] = nir_undef(b, 1, bits);

      if (bits == 64) {
         /* Words come in pairs; the odd one went with its even one. */
         const unsigned word = 4 * rem + chan;
         if (word & 1)
            continue;

         nir_def *hi = (mask & BITFIELD_BIT(c + 1))
                          ? nir_channel(b, value, c + 1)
                          : nir_imm_int(b, 0);
         chan = word / 2;
         chans[chan] =
            nir_pack_64_2x32_split(b, nir_channel(b, value, c), hi);
      } else {
         /* A 16-bit output may be stored wide or narrow by now. */
         chans[chan] = nir_channel(b, value, c);
         if (chans[chan]->bit_size != bits) {
            chans[chan] = glsl_type_is_float_16_32_64(deref->type)
                             ? nir_f2fN(b, chans[chan], bits)
                             : nir_u2uN(b, chans[chan], bits);
         }
      }

      nir_store_deref(b, deref, nir_vec(b, chans, comps), BITFIELD_BIT(chan));
   }

   nir_instr_remove(&intr->instr);

   return true;
}

static bool lower_clip_halfz_io(nir_builder *b,
                                nir_intrinsic_instr *intr,
                                UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
      return false;

   nir_def *pos = intr->src[0].ssa;
   if (nir_intrinsic_component(intr) != 0 || pos->num_components != 4 ||
       nir_intrinsic_write_mask(intr) != 0xf) {
      mesa_loge("pvr: partial gl_Position store, clip z not converted");
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *z = nir_fmul_imm(b,
                             nir_fadd(b,
                                      nir_channel(b, pos, 2),
                                      nir_channel(b, pos, 3)),
                             0.5);
   nir_src_rewrite(&intr->src[0], nir_vector_insert_imm(b, pos, z, 2));
   return true;
}

static bool lower_clip_halfz_deref(nir_builder *b,
                                   nir_intrinsic_instr *intr,
                                   UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!nir_deref_mode_is(deref, nir_var_shader_out))
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || var->data.location != VARYING_SLOT_POS ||
       deref->deref_type != nir_deref_type_var ||
       intr->src[1].ssa->num_components != 4)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *pos = intr->src[1].ssa;
   nir_def *z = nir_fmul_imm(b,
                             nir_fadd(b,
                                      nir_channel(b, pos, 2),
                                      nir_channel(b, pos, 3)),
                             0.5);
   nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, pos, z, 2));
   return true;
}

/* nir_lower_clip_halfz for whole stores of the gl_Position variable. */
bool pvr_nir_lower_clip_halfz_deref(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir,
                                     lower_clip_halfz_deref,
                                     nir_metadata_control_flow,
                                     NULL);
}

/* nir_lower_clip_halfz for lowered outputs (whole vec4 stores only). */
bool pvr_nir_lower_clip_halfz_io(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir,
                                     lower_clip_halfz_io,
                                     nir_metadata_control_flow,
                                     NULL);
}

/* poly's rasterization shader comes out with lowered outputs; the vertex
 * pipeline allocates varyings from variables, so rebuild them.
 */
bool pvr_nir_outputs_to_vars(nir_shader *nir, const nir_shader *templates)
{
   bool progress = nir_shader_intrinsics_pass(nir,
                                              output_to_var,
                                              nir_metadata_control_flow,
                                              (void *)templates);

   nir->info.io_lowered = false;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return progress;
}
