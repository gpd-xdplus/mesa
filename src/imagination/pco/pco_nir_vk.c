/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_vk.c
 *
 * \brief PCO NIR Vulkan lowering pass.
 */

#include "nir.h"
#include "nir_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

static void
set_resource_used(pco_common_data *common, unsigned desc_set, unsigned binding)
{
   assert(desc_set < ARRAY_SIZE(common->desc_sets));
   pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   desc_set_data->used = true;

   assert(desc_set_data->bindings && binding < desc_set_data->binding_count);
   pco_binding_data *binding_data = &desc_set_data->bindings[binding];
   binding_data->used = true;
}

/**
 * \brief Lowers vulkan_resource_index.
 *
 * Packs the descriptor set, binding, and array element.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] common Shader common data.
 * \return True if progress was made.
 */
static bool lower_vulkan_resource_index(nir_builder *b,
                                        nir_intrinsic_instr *intr,
                                        pco_common_data *common)
{
   unsigned desc_set = nir_intrinsic_desc_set(intr);
   unsigned binding = nir_intrinsic_binding(intr);
   nir_def *elem = intr->src[0].ssa;

   set_resource_used(common, desc_set, binding);

   uint32_t desc_set_binding = pco_pack_desc(desc_set, binding);
   nir_def *desc_ref =
      nir_vec3(b, nir_imm_int(b, desc_set_binding), elem, nir_imm_int(b, 0));
   nir_def_replace(&intr->def, desc_ref);
   return true;
}

static bool lower_vulkan_resource_reindex(nir_builder *b,
                                          nir_intrinsic_instr *intr)
{
   nir_def *index = intr->src[0].ssa;
   nir_def *elem = nir_iadd(b, nir_channel(b, index, 1), intr->src[1].ssa);
   nir_def *desc_ref = nir_vector_insert_imm(b, index, elem, 1);
   nir_def_replace(&intr->def, desc_ref);
   return true;
}

/* The packed index is the descriptor reference itself. */
static bool lower_load_vulkan_descriptor(nir_intrinsic_instr *intr)
{
   nir_def_replace(&intr->def, intr->src[0].ssa);
   return true;
}

static nir_def *array_elem_from_deref(nir_builder *b, nir_deref_instr *deref)
{
   nir_def *array_elem = nir_imm_int(b, 0);
   if (deref->deref_type != nir_deref_type_var) {
      assert(deref->deref_type == nir_deref_type_array);

      array_elem = deref->arr.index.ssa;

      deref = nir_deref_instr_parent(deref);
   }

   assert(deref->deref_type == nir_deref_type_var);
   return array_elem;
}

static inline bool is_comb_img_smp(unsigned desc_set,
                                   unsigned binding,
                                   const pco_common_data *common)
{
   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   assert(desc_set_data->bindings && binding < desc_set_data->binding_count);

   const pco_binding_data *binding_data = &desc_set_data->bindings[binding];
   return binding_data->is_img_smp;
}

/* An element of a binding of shader-converted YCbCr samplers holds one
 * combined image sampler per plane.
 */
static nir_def *ycbcr_plane_elem(nir_builder *b,
                                 const pco_common_data *common,
                                 unsigned desc_set,
                                 unsigned binding,
                                 nir_def *elem,
                                 nir_def *plane)
{
   if (desc_set >= ARRAY_SIZE(common->desc_sets))
      return elem;

   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   if (!desc_set_data->bindings || binding >= desc_set_data->binding_count)
      return elem;

   unsigned planes = desc_set_data->bindings[binding].ycbcr_planes;
   if (planes < 2)
      return elem;

   elem = nir_imul_imm(b, elem, planes);
   return plane ? nir_iadd(b, elem, plane) : elem;
}

static bool lower_tex_deref_to_binding(nir_builder *b,
                                       nir_tex_instr *tex,
                                       unsigned deref_index,
                                       nir_def *plane,
                                       pco_common_data *common)
{
   nir_tex_src *deref_src = &tex->src[deref_index];
   nir_deref_instr *deref = nir_def_as_deref(deref_src->src.ssa);

   b->cursor = nir_before_instr(&tex->instr);

   nir_variable *var = nir_deref_instr_get_variable(deref);
   assert(var);
   unsigned desc_set = var->data.descriptor_set;
   unsigned binding = var->data.binding;
   nir_def *elem = array_elem_from_deref(b, deref);
   elem = ycbcr_plane_elem(b, common, desc_set, binding, elem, plane);

   set_resource_used(common, desc_set, binding);

   uint32_t desc_set_binding = pco_pack_desc(desc_set, binding);
   if (deref_src->src_type == nir_tex_src_texture_deref) {
      tex->texture_index = desc_set_binding;
      deref_src->src_type = nir_tex_src_backend1;
   } else {
      tex->sampler_index = desc_set_binding;
      deref_src->src_type = nir_tex_src_backend2;
   }

   /* Pass along the access flags via the backend flags */
   tex->backend_flags = var->data.access;

   nir_src_rewrite(&deref_src->src, elem);
   return true;
}

static bool
add_txf_sampler(nir_builder *b, nir_tex_instr *tex, pco_common_data *common)
{
   int deref_index = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
   assert(deref_index >= 0);
   nir_tex_src *deref_src = &tex->src[deref_index];

   unsigned desc_set;
   unsigned binding;
   pco_unpack_desc(tex->texture_index, &desc_set, &binding);
   nir_def *elem = deref_src->src.ssa;

   /* If it's not a combined image/sampler, use the point sampler. */
   if (!is_comb_img_smp(desc_set, binding, common)) {
      desc_set = PCO_POINT_SAMPLER;
      binding = PCO_POINT_SAMPLER;
      elem = nir_imm_int(b, 0);

      common->uses.point_sampler = true;
   }

   tex->sampler_index = pco_pack_desc(desc_set, binding);
   nir_tex_instr_add_src(tex, nir_tex_src_backend2, elem);
   return true;
}

static inline bool
lower_tex_derefs(nir_builder *b, nir_tex_instr *tex, pco_common_data *common)
{
   int deref_index;
   bool progress = false;

   nir_def *plane = nir_steal_tex_src(tex, nir_tex_src_plane);
   progress |= plane != NULL;

   /* The YCbCr lowering queries sizes with no LOD. */
   if (tex->op == nir_texop_txs && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF &&
       nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0) {
      b->cursor = nir_before_instr(&tex->instr);
      nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_int(b, 0));
      progress = true;
   }

   deref_index = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (deref_index >= 0)
      progress |=
         lower_tex_deref_to_binding(b, tex, deref_index, plane, common);

   deref_index = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (deref_index >= 0)
      progress |=
         lower_tex_deref_to_binding(b, tex, deref_index, plane, common);
   else if (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms)
      progress |= add_txf_sampler(b, tex, common);

   return progress;
}

static bool
lower_image_derefs(nir_builder *b, nir_intrinsic_instr *intr, pco_data *data)
{
   nir_src *deref_src = &intr->src[0];
   nir_deref_instr *deref = nir_src_as_deref(*deref_src);
   b->cursor = nir_before_instr(&intr->instr);

   nir_variable *var = nir_deref_instr_get_variable(deref);
   assert(var);

   unsigned desc_set = var->data.descriptor_set;
   unsigned binding = var->data.binding;
   set_resource_used(&data->common, desc_set, binding);

   if (nir_intrinsic_format(intr) == PIPE_FORMAT_NONE)
      nir_intrinsic_set_format(intr, var->data.image.format);

   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   bool ia = image_dim == GLSL_SAMPLER_DIM_SUBPASS ||
             image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;

   if (ia) {
      /* Each element of an array is the next input attachment index; only a
       * constant element names one on-chip location.
       */
      nir_def *ia_elem = array_elem_from_deref(b, deref);
      bool is_array = deref->deref_type == nir_deref_type_array;
      bool const_elem = !is_array || nir_src_is_const(deref->arr.index);
      unsigned ia_idx = var->data.index;
      if (is_array && const_elem)
         ia_idx += nir_src_as_uint(deref->arr.index);

      bool onchip = const_elem && ia_idx < ARRAY_SIZE(data->fs.ia_formats) &&
                    data->fs.ia_formats[ia_idx] != PIPE_FORMAT_NONE;

      bool is_stencil = onchip && (data->fs.ia_has_stencil & BITFIELD_BIT(ia_idx));
      is_stencil &= glsl_get_sampler_result_type(glsl_without_array_or_matrix(
                       var->type)) != GLSL_TYPE_FLOAT;
      onchip &= !is_stencil;
      /* Tile reads return the invocation's own sample: any other goes through
       * the image the render stored.
       */
      if (image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
         nir_intrinsic_instr *sample = nir_src_as_intrinsic(intr->src[2]);
         onchip &= sample && sample->intrinsic == nir_intrinsic_load_sample_id;
      }

      if (onchip) {
         nir_def *index = nir_vec4(b,
                                   nir_imm_int(b, desc_set),
                                   nir_imm_int(b, binding),
                                   ia_elem,
                                   nir_imm_int(b, ia_idx));

         nir_intrinsic_set_access(intr, nir_intrinsic_access(intr) | var->data.access);

         nir_src_rewrite(deref_src, index);

         return true;
      }

      /* Sampler not needed for on-chip input attachments. */
      data->common.uses.ia_sampler = true;
   } else if (intr->intrinsic == nir_intrinsic_image_deref_load ||
              intr->intrinsic == nir_intrinsic_image_deref_store) {
      /* Sampler not needed for other types of image accesses. */
      data->common.uses.point_sampler = true;
   }

   nir_def *elem = array_elem_from_deref(b, deref);
   nir_def *index =
      nir_vec3(b, nir_imm_int(b, desc_set), nir_imm_int(b, binding), elem);

   nir_intrinsic_set_access(intr, nir_intrinsic_access(intr) | var->data.access);

   nir_src_rewrite(deref_src, index);

   return true;
}

static bool lower_is_null_descriptor(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     const pco_common_data *common)
{
   nir_src *deref_src = &intr->src[0];
   nir_deref_instr *deref = nir_src_as_deref(*deref_src);

   /* Will be taken care of by lower_load_vulkan_descriptor. */
   if (!deref)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_variable *var = nir_deref_instr_get_variable(deref);
   assert(var);
   unsigned desc_set = var->data.descriptor_set;
   unsigned binding = var->data.binding;
   nir_def *elem = array_elem_from_deref(b, deref);
   elem = ycbcr_plane_elem(b, common, desc_set, binding, elem, NULL);

   uint32_t desc_set_binding = pco_pack_desc(desc_set, binding);
   nir_def *index = nir_vec2(b, nir_imm_int(b, desc_set_binding), elem);

   nir_src_rewrite(deref_src, index);
   return true;
}

/**
 * \brief Lowers a Vulkan-related texture instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] tex NIR texture instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool lower_vk_tex(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   pco_data *data = cb_data;
   pco_common_data *common = &data->common;
   if (nir_tex_instr_src_index(tex, nir_tex_src_texture_deref) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref) >= 0) {
      return lower_tex_derefs(b, tex, common);
   }
   return false;
}

/**
 * \brief Lowers a Vulkan-related intrinsic instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool
lower_vk_intr(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   pco_data *data = cb_data;
   pco_common_data *common = &data->common;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      return lower_vulkan_resource_index(b, intr, common);

   case nir_intrinsic_vulkan_resource_reindex:
      return lower_vulkan_resource_reindex(b, intr);

   case nir_intrinsic_load_vulkan_descriptor:
      return lower_load_vulkan_descriptor(intr);

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_input_attachment_load:
   case nir_intrinsic_image_deref_depth_input_attachment_load:
   case nir_intrinsic_image_deref_stencil_input_attachment_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
      return lower_image_derefs(b, intr, data);

   case nir_intrinsic_is_null_descriptor:
      return lower_is_null_descriptor(b, intr, common);

   default:
      break;
   }
   return false;
}

#define PCO_MAX_DYN_DESCS 16U

struct dyn_desc_leaves {
   const pco_common_data *common;
   uint32_t descs[PCO_MAX_DYN_DESCS];
   unsigned count;
   nir_phi_instr *phis[PCO_MAX_DYN_DESCS];
   unsigned phi_count;
};

static nir_src *buffer_index_src(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_load_ssbo_address:
   case nir_intrinsic_is_null_descriptor:
      return &intr->src[0];

   case nir_intrinsic_store_ssbo:
      return &intr->src[1];

   default:
      break;
   }

   return NULL;
}

static bool is_used_binding(const pco_common_data *common, uint32_t packed)
{
   unsigned desc_set, binding;
   pco_unpack_desc(packed, &desc_set, &binding);

   if (desc_set >= ARRAY_SIZE(common->desc_sets))
      return false;

   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   return desc_set_data->bindings && binding < desc_set_data->binding_count &&
          desc_set_data->bindings[binding].used;
}

/* Gathers the constant descriptors a variable pointer can select between;
 * the null pointer and unused bindings are dropped.
 */
static bool gather_desc_leaves(nir_scalar s, struct dyn_desc_leaves *leaves)
{
   s = nir_scalar_chase_movs(s);

   if (nir_scalar_is_const(s)) {
      uint32_t packed = nir_scalar_as_uint(s);
      if (!is_used_binding(leaves->common, packed))
         return true;

      for (unsigned u = 0; u < leaves->count; ++u) {
         if (leaves->descs[u] == packed)
            return true;
      }

      if (leaves->count == PCO_MAX_DYN_DESCS)
         return false;

      leaves->descs[leaves->count++] = packed;
      return true;
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      for (unsigned u = 0; u < leaves->phi_count; ++u) {
         if (leaves->phis[u] == phi)
            return true;
      }

      if (leaves->phi_count == PCO_MAX_DYN_DESCS)
         return false;

      leaves->phis[leaves->phi_count++] = phi;

      nir_foreach_phi_src (phi_src, phi) {
         if (!gather_desc_leaves(nir_get_scalar(phi_src->src.ssa, s.comp),
                                 leaves)) {
            return false;
         }
      }

      return true;
   }

   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_bcsel) {
      return gather_desc_leaves(nir_scalar_chase_alu_src(s, 1), leaves) &&
             gather_desc_leaves(nir_scalar_chase_alu_src(s, 2), leaves);
   }

   return false;
}

static nir_def *emit_desc_clone(nir_builder *b,
                                nir_intrinsic_instr *intr,
                                unsigned index_src,
                                uint32_t packed,
                                nir_def *elem)
{
   nir_def *index = nir_vec2(b, nir_imm_int(b, packed), elem);

   nir_intrinsic_instr *clone =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   nir_builder_instr_insert(b, &clone->instr);
   nir_src_rewrite(&clone->src[index_src], index);

   return nir_intrinsic_infos[intr->intrinsic].has_dest ? &clone->def : NULL;
}

/* Selects between the candidate descriptors with an if-ladder; the last one
 * is the fallback.
 */
static nir_def *emit_desc_ladder(nir_builder *b,
                                 nir_intrinsic_instr *intr,
                                 unsigned index_src,
                                 const struct dyn_desc_leaves *leaves,
                                 unsigned leaf,
                                 nir_def *desc,
                                 nir_def *elem)
{
   uint32_t packed = leaves->descs[leaf];
   if (leaf == leaves->count - 1)
      return emit_desc_clone(b, intr, index_src, packed, elem);

   nir_if *nif = nir_push_if(b, nir_ieq_imm(b, desc, packed));
   nir_def *then_def = emit_desc_clone(b, intr, index_src, packed, elem);
   nir_push_else(b, nif);
   nir_def *else_def =
      emit_desc_ladder(b, intr, index_src, leaves, leaf + 1, desc, elem);
   nir_pop_if(b, nif);

   return then_def ? nir_if_phi(b, then_def, else_def) : NULL;
}

/**
 * \brief Lowers buffer accesses through variable pointers.
 *
 * The backend needs a constant descriptor set and binding; only the array
 * element may be dynamic.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool
lower_dyn_buffer_desc(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   nir_src *src = buffer_index_src(intr);
   if (!src)
      return false;

   nir_scalar desc = nir_scalar_resolved(src->ssa, 0);
   if (nir_scalar_is_const(desc))
      return false;

   struct dyn_desc_leaves leaves = { .common = cb_data };
   if (!gather_desc_leaves(desc, &leaves) || !leaves.count)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *desc_def = nir_channel(b, src->ssa, 0);
   nir_def *elem = nir_channel(b, src->ssa, 1);
   unsigned index_src = src - intr->src;

   if (leaves.count == 1) {
      nir_src_rewrite(src, nir_vec2(b, nir_imm_int(b, leaves.descs[0]), elem));
      return true;
   }

   nir_def *def =
      emit_desc_ladder(b, intr, index_src, &leaves, 0, desc_def, elem);
   if (def)
      nir_def_rewrite_uses(&intr->def, def);

   nir_instr_remove(&intr->instr);
   return true;
}

/* The TPU takes one texture state per pixel group, so a texture index that
 * differs within a group cannot index the states directly: branch on each
 * element of the array instead, each branch with a constant index.
 */
#define PCO_NONUNIFORM_MAX_ELEMS 16

static unsigned nonuniform_elems(nir_deref_instr *parent)
{
   unsigned n = glsl_type_is_array(parent->type) ? glsl_get_length(parent->type)
                                                 : 0;
   return n && n <= PCO_NONUNIFORM_MAX_ELEMS ? n : PCO_NONUNIFORM_MAX_ELEMS;
}

static nir_deref_instr *nonuniform_deref(nir_src *src)
{
   nir_deref_instr *deref = nir_src_as_deref(*src);
   if (!deref || deref->deref_type != nir_deref_type_array ||
       nir_src_is_const(deref->arr.index))
      return NULL;

   return deref;
}

static void unroll_nonuniform(nir_builder *b,
                              nir_instr *instr,
                              nir_deref_instr *deref,
                              nir_def *def)
{
   nir_deref_instr *parent = nir_deref_instr_parent(deref);
   nir_def *index = deref->arr.index.ssa;
   unsigned n = nonuniform_elems(parent);

   b->cursor = nir_before_instr(instr);
   nir_def *res = def ? nir_undef(b, def->num_components, def->bit_size) : NULL;

   for (unsigned e = 0; e < n; e++) {
      nir_push_if(b, nir_ieq_imm(b, index, e));
      nir_instr *clone = nir_instr_clone(b->shader, instr);
      nir_deref_instr *elem = nir_build_deref_array_imm(b, parent, e);

      if (clone->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(clone);
         tex->texture_non_uniform = false;
         for (unsigned s = 0; s < tex->num_srcs; s++) {
            if (tex->src[s].src.ssa == &deref->def)
               tex->src[s].src = nir_src_for_ssa(&elem->def);
         }
      } else {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(clone);
         nir_intrinsic_set_access(intr,
                                  nir_intrinsic_access(intr) &
                                     ~ACCESS_NON_UNIFORM);
         intr->src[0] = nir_src_for_ssa(&elem->def);
      }

      nir_builder_instr_insert(b, clone);
      nir_pop_if(b, NULL);

      if (def) {
         nir_def *clone_def = clone->type == nir_instr_type_tex
                                 ? &nir_instr_as_tex(clone)->def
                                 : &nir_instr_as_intrinsic(clone)->def;
         res = nir_if_phi(b, clone_def, res);
      }
   }

   if (def)
      nir_def_rewrite_uses(def, res);
   nir_instr_remove(instr);
}

static bool unroll_nonuniform_instr(nir_builder *b,
                                    nir_instr *instr,
                                    UNUSED void *cb_data)
{
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (!tex->texture_non_uniform)
         return false;

      int s = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      nir_deref_instr *deref = s < 0 ? NULL : nonuniform_deref(&tex->src[s].src);
      if (!deref)
         return false;

      unroll_nonuniform(b, instr, deref, &tex->def);
      return true;
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_input_attachment_load:
   case nir_intrinsic_image_deref_depth_input_attachment_load:
   case nir_intrinsic_image_deref_stencil_input_attachment_load:
      break;
   default:
      return false;
   }

   /* Only texel buffers and input attachments go through the texture state
    * path.
    */
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if (!(nir_intrinsic_access(intr) & ACCESS_NON_UNIFORM) ||
       (dim != GLSL_SAMPLER_DIM_BUF && dim != GLSL_SAMPLER_DIM_SUBPASS &&
        dim != GLSL_SAMPLER_DIM_SUBPASS_MS))
      return false;

   nir_deref_instr *deref = nonuniform_deref(&intr->src[0]);
   if (!deref)
      return false;

   unroll_nonuniform(b,
                     instr,
                     deref,
                     nir_intrinsic_infos[intr->intrinsic].has_dest ? &intr->def
                                                                   : NULL);
   return true;
}

/**
 * \brief Vulkan lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_vk(nir_shader *shader, pco_data *data)
{
   bool progress = false;

   progress |= nir_shader_instructions_pass(shader,
                                            unroll_nonuniform_instr,
                                            nir_metadata_none,
                                            NULL);
   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_vk_intr,
                                          nir_metadata_control_flow,
                                          data);
   progress |= nir_shader_tex_pass(shader,
                                   lower_vk_tex,
                                   nir_metadata_control_flow,
                                   data);
   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_dyn_buffer_desc,
                                          nir_metadata_none,
                                          &data->common);

   return progress;
}
