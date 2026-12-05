/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir.c
 *
 * \brief NIR-specific functions.
 */

#include "nir/nir_builder.h"
#include "nir/nir_builtin_builder.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "pco.h"
#include "pco_internal.h"
#include "pvr_iface.h"
#include "pvr_limits.h"

#include <stdio.h>

/* TODO: Spill only if needed rather than requiring on a threshold. */
/** Shared memory spill threshold (0.0f-1.0f). */
#define PCO_SHMEM_THRESHOLD (0.75f)
#define PCO_LOOP_IF_FLATTEN_LIMIT 8U

/** SPIR-V to NIR options. */
static const struct spirv_to_nir_options spirv_options = {
   .environment = NIR_SPIRV_VULKAN,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .phys_ssbo_addr_format = nir_address_format_64bit_global,
   .push_const_addr_format = nir_address_format_32bit_offset,
   .shared_addr_format = nir_address_format_32bit_offset,

   .min_ubo_alignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
   .min_ssbo_alignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
};

/** NIR options. */
static const nir_shader_compiler_options nir_options = {
   .discard_is_demote = true,
   .has_imad32 = true,
   .float_mul_add32 = nir_float_muladd_support_has_ffma |
                      nir_float_muladd_support_fuse,

   .has_f2i32_rtne = true,
   .has_fused_comp_and_csel = true,

   .instance_id_includes_base_index = true,

   .lower_device_index_to_zero = true,

   .lower_fdiv = true,
   .lower_ffract = true,
   .lower_find_lsb = true,
   .lower_fquantize2f16 = true,
   .lower_flrp32 = true,
   .lower_fminmax_signed_zero = true,
   .lower_fmod = true,
   .lower_fpow = true,
   .lower_fsqrt = true,
   .lower_iadd_sat = true,
   .lower_ifind_msb = true,
   .lower_layer_fs_input_to_sysval = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   .scalarize_ddx = true,

   .lower_int64_options = ~0U,
   .lower_pack_64_2x32 = true,
   .lower_pack_64_4x16 = true,
   .lower_pack_32_2x16 = true,
   .lower_pack_32_2x16_split = true,
   .lower_unpack_32_2x16_split = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,

   .lower_interpolate_at = true,

   .lower_helper_invocation = true,

   .max_unroll_iterations = 16,
   .max_samples = 8,

   .io_options = nir_io_vectorizer_ignores_types,
};

/**
 * \brief Returns the SPIR-V to NIR options.
 *
 * \return The SPIR-V to NIR options.
 */
const struct spirv_to_nir_options *pco_spirv_options(void)
{
   return &spirv_options;
}

/**
 * \brief Returns the NIR options for a PCO compiler
 * context.
 *
 * \return The NIR options.
 */
const nir_shader_compiler_options *pco_nir_options(void)
{
   return &nir_options;
}

/**
 * \brief Returns the GLSL type size.
 *
 * \param[in] type Type.
 * \param[in] bindless Whether the access is bindless.
 * \return The size.
 */
static unsigned glsl_type_size(const struct glsl_type *type, UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/**
 * \brief Returns the vectorization with for a given instruction.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return The vectorization width.
 */
static uint8_t vectorize_filter(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type == nir_instr_type_load_const)
      return 1;

   if (instr->type != nir_instr_type_alu)
      return 0;

   /* TODO */
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   default:
      break;
   }

   /* Basic for now. */
   return 2;
}

/**
 * \brief Filter for fragment shader inputs that need to be scalar.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return True if the instruction was found.
 */
static bool frag_in_scalar_filter(const nir_intrinsic_instr *intr,
                                  const void *data)
{
   nir_shader *nir = (nir_shader *)data;

   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input) {
      return false;
   }

   gl_varying_slot location = nir_intrinsic_io_semantics(intr).location;
   if (location == VARYING_SLOT_POS)
      return true;

   nir_variable *var =
      nir_find_variable_with_location(nir, nir_var_shader_in, location);
   assert(var);

   enum glsl_interp_mode interp_mode = var->data.interpolation;

   if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
      assert(bary);

      interp_mode = nir_intrinsic_interp_mode(bary);
   }

   if (interp_mode == INTERP_MODE_FLAT)
      return true;

   return false;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

/**
 * \brief Gather fragment shader data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_fs_data_pass(struct nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   pco_data *data = cb_data;

   switch (intr->intrinsic) {
   /* Check whether the shader accesses z/w. */
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      unsigned chans = intr->def.num_components;
      assert(component == 2 || chans == 1);

      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component + chans > 3);
      break;
   }

   case nir_intrinsic_load_fs_coeffs_pco: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      b->shader->info.inputs_read |= BITFIELD64_BIT(io_semantics.location);

      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component == 3);
      break;
   }

   case nir_intrinsic_load_blend_const_color_rgba:
   case nir_intrinsic_load_blend_const_color_r_float:
   case nir_intrinsic_load_blend_const_color_g_float:
   case nir_intrinsic_load_blend_const_color_b_float:
   case nir_intrinsic_load_blend_const_color_a_float:
      data->fs.blend_consts_needed |=
         pco_nir_blend_load_to_mask(intr->intrinsic);
      break;

   case nir_intrinsic_store_output:
      if (nir_intrinsic_io_semantics(intr).location >= FRAG_RESULT_DATA0)
         data->fs.uses.visible_output = true;
      break;

   case nir_intrinsic_load_front_face_op_pco:
      BITSET_SET(b->shader->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      break;

   default:
      break;
   }

   return false;
}

/**
 * \brief Gathers fragment shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_fs_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir, gather_fs_data_pass, nir_metadata_all, data);

   /* If any inputs use smooth shading, then w is needed. */
   if (!data->fs.uses.w) {
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.interpolation > INTERP_MODE_SMOOTH)
            continue;

         data->fs.uses.w = true;
         break;
      }
   }

   data->fs.uses.fbfetch = nir->info.fs.uses_fbfetch_output;
   data->fs.uses.fbfetch |= data->fs.meta_present.color_write_enable;
   /* Written back from the tile; the late gather sees only pixel outputs. */
   data->fs.uses.fbfetch |= !!data->fs.unwritten_outputs;
   data->fs.uses.fbfetch |= !!data->fs.unwritten_tile_buffers;

   data->fs.uses.visible_output |= nir->info.writes_memory;

   data->fs.uses.sample_shading |= nir->info.fs.uses_sample_shading;
   data->fs.uses.sample_shading |= data->fs.uses.sample_locations;
}

static void gather_vs_xfb_data(nir_shader *nir, pco_vs_data *vs_data)
{
   if (nir->info.internal)
      return;

   nir_gather_xfb_info_from_intrinsics(nir);
   if (!nir->xfb_info)
      return;

   unsigned xfb_info_size = nir_xfb_info_size(nir->xfb_info->output_count);
   vs_data->xfb_info = rzalloc_size(NULL, xfb_info_size);
   memcpy(vs_data->xfb_info, nir->xfb_info, xfb_info_size);
}

/**
 * \brief Gathers vertex shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_vs_data(nir_shader *nir, pco_data *data)
{
   pco_vs_data *vs_data = &data->vs;
   gather_vs_xfb_data(nir, vs_data);
   data->common.has_xfb_info = vs_data->xfb_info != NULL;

   vs_data->clip_count = nir->info.clip_distance_array_size;
   vs_data->cull_count = nir->info.cull_distance_array_size;
}

/**
 * \brief Gathers compute shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_cs_data(nir_shader *nir, pco_data *data)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->cs.workgroup_size); ++u)
      data->cs.workgroup_size[u] = nir->info.workgroup_size[u];
}

/**
 * \brief Checks whether a NIR intrinsic op is atomic.
 *
 * \param[in] op The NIR intrinsic op.
 * \return True if the intrinsic op is atomic, else false.
 */
/* TODO: what about emulated atomic ops? */
static inline bool intr_op_is_atomic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_global_atomic_pco:
      return true;

   default:
      break;
   }
   return false;
}

static void gather_common_store_data(nir_intrinsic_instr *intr,
                                     pco_common_data *common)
{
   nir_src *offset_src;
   unsigned num_components;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      offset_src = &intr->src[0];
      num_components = intr->def.num_components;
      break;

   default:
      return;
   }

   if (nir_src_is_const(*offset_src)) {
      unsigned end = nir_src_as_uint(*offset_src) + num_components;
      common->push_consts.const_used =
         MAX2(common->push_consts.const_used, end);

      if (common->push_consts.used != ~0U)
         common->push_consts.used = MAX2(common->push_consts.used, end);
   } else {
      common->push_consts.used = ~0U;
   }
}

/**
 * \brief Gather common data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_common_data_pass(UNUSED struct nir_builder *b,
                                    nir_intrinsic_instr *intr,
                                    void *cb_data)
{
   pco_data *data = cb_data;
   data->common.uses.atomics |= intr_op_is_atomic(intr->intrinsic);
   gather_common_store_data(intr, &data->common);

   return false;
}

/**
 * \brief Gathers data common to all shader stages.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_common_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir,
                              gather_common_data_pass,
                              nir_metadata_all,
                              data);

   data->common.scratch = nir->scratch_size;
}

/**
 * \brief Gathers shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_data(nir_shader *nir, pco_data *data)
{
   gather_common_data(nir, data);

   switch (nir->info.stage) {
   case MESA_SHADER_FRAGMENT:
      return gather_fs_data(nir, data);

   case MESA_SHADER_VERTEX:
      return gather_vs_data(nir, data);

   case MESA_SHADER_COMPUTE:
      return gather_cs_data(nir, data);

   default:
      break;
   }

   UNREACHABLE("");
}

static inline bool is_inline_ubo(unsigned desc_set,
                                 unsigned binding,
                                 const pco_common_data *common)
{
   assert(desc_set < ARRAY_SIZE(common->desc_sets));
   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   assert(desc_set_data->bindings && binding < desc_set_data->binding_count);

   const pco_binding_data *binding_data = &desc_set_data->bindings[binding];
   return binding_data->is_inline_ubo;
}

static bool should_vectorize_mem_cb(unsigned align_mul,
                                    unsigned align_offset,
                                    unsigned bit_size,
                                    unsigned num_components,
                                    int64_t hole_size,
                                    nir_intrinsic_instr *low,
                                    nir_intrinsic_instr *high,
                                    void *data)
{
   /* Don't bother with derefs, only try to vectorize after we're lowered. */
   switch (low->intrinsic) {
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_ssbo_atomic:

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ubo:

   case nir_intrinsic_store_global:
   case nir_intrinsic_store_ssbo:
      break;

   default:
      return false;
   }

   if (bit_size > 32 || hole_size > 0)
      return false;

   if (!nir_num_components_valid(num_components))
      return false;

   if (low->intrinsic == nir_intrinsic_load_ubo) {
      const pco_common_data *common = data;
      unsigned desc_set;
      unsigned binding;

      nir_scalar scalar = nir_scalar_resolved(low->src[0].ssa, 0);
      if (!nir_scalar_is_const(scalar))
         return false;

      uint32_t packed_desc = nir_scalar_as_uint(scalar);

      pco_unpack_desc(packed_desc, &desc_set, &binding);
      return !is_inline_ubo(desc_set, binding, common);
   }

   return true;
}

static bool lower_printf(nir_builder *b,
                         nir_intrinsic_instr *intr,
                         UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_printf &&
       intr->intrinsic != nir_intrinsic_printf_abort) {
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);

   /* An abort stops the invocation, so nothing after it runs. */
   if (intr->intrinsic == nir_intrinsic_printf_abort) {
      nir_push_if(b, nir_imm_true(b));
      nir_jump(b, nir_jump_halt);
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_def_replace(&intr->def, nir_imm_int(b, 0));

   return true;
}

static bool pco_nir_lower_printf(nir_shader *nir)
{
   if (!nir_shader_intrinsics_pass(nir, lower_printf, nir_metadata_none, NULL))
      return false;

   NIR_PASS(_, nir, nir_lower_halt_to_return);
   NIR_PASS(_, nir, nir_lower_returns);

   return true;
}

static nir_mem_access_size_align
mem_access_size_align_cb(nir_intrinsic_op intrin,
                         uint8_t bytes,
                         UNUSED uint8_t bit_size,
                         UNUSED uint32_t align_mul,
                         UNUSED uint32_t align_offset,
                         UNUSED bool offset_is_const,
                         UNUSED enum gl_access_qualifier access,
                         UNUSED const void *cb_data)
{
   /* A store may not cover bytes past its own; a sub-dword tail is left to
    * the masked atomic path.
    */
   const bool store = nir_intrinsic_infos[intrin].num_srcs > 0 &&
                      !nir_intrinsic_infos[intrin].has_dest;
   const unsigned dwords = store ? MAX2(bytes / 4, 1) : DIV_ROUND_UP(bytes, 4);

   return (nir_mem_access_size_align){
      .num_components = MIN2(dwords, 4),
      .bit_size = 32,
      .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static inline bool is_small_int(unsigned bit_size)
{
   return bit_size == 8 || bit_size == 16;
}

static unsigned lower_bit_size_cb(const nir_instr *instr, UNUSED void *data);

/* Only the subgroup operations, ahead of their emulation. */
static unsigned lower_subgroup_bit_size_cb(const nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return 0;

   return lower_bit_size_cb(instr, data);
}

static unsigned lower_bit_size_cb(const nir_instr *instr, UNUSED void *data)
{
   if (instr->type == nir_instr_type_phi)
      return is_small_int(nir_instr_as_phi(instr)->def.bit_size) ? 32 : 0;

   /* Subgroup operations work on 32-bit values. */
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      switch (intr->intrinsic) {
      case nir_intrinsic_read_invocation:
      case nir_intrinsic_read_first_invocation:
      case nir_intrinsic_shuffle:
      case nir_intrinsic_shuffle_xor:
      case nir_intrinsic_shuffle_up:
      case nir_intrinsic_shuffle_down:
      case nir_intrinsic_quad_broadcast:
      case nir_intrinsic_quad_swap_horizontal:
      case nir_intrinsic_quad_swap_vertical:
      case nir_intrinsic_quad_swap_diagonal:
      case nir_intrinsic_reduce:
      case nir_intrinsic_inclusive_scan:
      case nir_intrinsic_exclusive_scan: {
         /* F16 sums and products round per step in the emulation. */
         nir_op op = nir_intrinsic_reduction_op(intr);
         if (intr->def.bit_size == 16 &&
             (op == nir_op_fadd || op == nir_op_fmul))
            return 0;
         return is_small_int(intr->def.bit_size) ? 32 : 0;
      }

      case nir_intrinsic_vote_feq:
      case nir_intrinsic_vote_ieq:
         return is_small_int(intr->src[0].ssa->bit_size) ? 32 : 0;

      default:
         return 0;
      }
   }

   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (nir_op_infos[alu->op].is_conversion)
      return 0;

   if (is_small_int(alu->def.bit_size))
      return 32;

   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s)
      if (is_small_int(alu->src[s].src.ssa->bit_size))
         return 32;

   return 0;
}

/* Most invocations one hardware workgroup runs. */
#define PCO_MAX_WORKGROUP_INVOCATIONS 512U

struct split_workgroup_state {
   unsigned old_size[3];
   unsigned new_size[3];
   unsigned shift[3];
   nir_variable *piece;
};

static bool split_workgroup_intr(nir_builder *b,
                                 nir_intrinsic_instr *intr,
                                 void *cb_data)
{
   const struct split_workgroup_state *state = cb_data;

   if (intr->intrinsic != nir_intrinsic_load_local_invocation_index)
      return false;

   /* Position in the hardware workgroup, moved to the current piece's place
    * in the application's workgroup, then flattened with its sizes.
    */
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *piece = nir_load_var(b, state->piece);
   nir_def *rest = &intr->def;
   nir_def *res = nir_imm_int(b, 0);
   unsigned stride = 1;
   unsigned piece_shift = 0;
   for (unsigned u = 0; u < 3; ++u) {
      nir_def *local = u == 2 ? rest : nir_umod_imm(b, rest, state->new_size[u]);
      if (u != 2)
         rest = nir_udiv_imm(b, rest, state->new_size[u]);

      if (state->shift[u]) {
         nir_def *p = nir_iand_imm(b,
                                   nir_ushr_imm(b, piece, piece_shift),
                                   BITFIELD_MASK(state->shift[u]));
         local = nir_iadd(b, local, nir_imul_imm(b, p, state->new_size[u]));
         piece_shift += state->shift[u];
      }

      res = nir_iadd(b, res, nir_imul_imm(b, local, stride));
      stride *= state->old_size[u];
   }

   nir_def_rewrite_uses_after(&intr->def, res);
   return true;
}

/**
 * \brief Runs a workgroup the hardware cannot hold as a loop over pieces.
 *
 * Without shared variables or barriers the invocations of a workgroup are
 * independent, so a group over the hardware's limit is halved along an axis
 * until it fits, and each hardware workgroup runs the shader once per piece.
 * The dispatch keeps the application's workgroup count, so indirect
 * dispatches need nothing extra.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
static bool pco_nir_split_workgroup(nir_shader *shader)
{
   struct split_workgroup_state state = { 0 };
   unsigned invocations = 1;

   if (shader->info.workgroup_size_variable)
      return false;

   for (unsigned u = 0; u < 3; ++u) {
      state.old_size[u] = state.new_size[u] = shader->info.workgroup_size[u];
      invocations *= state.new_size[u];
   }

   if (invocations <= PCO_MAX_WORKGROUP_INVOCATIONS)
      return false;

   nir_foreach_variable_with_modes (var, shader, nir_var_mem_shared)
      return false;

   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_barrier) {
               return false;
            }
         }
      }
   }

   unsigned pieces = 1;
   while (invocations > PCO_MAX_WORKGROUP_INVOCATIONS) {
      /* Halve the longest even axis. */
      int axis = -1;
      for (unsigned u = 0; u < 3; ++u) {
         if (!(state.new_size[u] & 1) &&
             (axis < 0 || state.new_size[u] > state.new_size[axis])) {
            axis = u;
         }
      }

      if (axis < 0)
         return false;

      state.new_size[axis] /= 2;
      state.shift[axis]++;
      invocations /= 2;
      pieces *= 2;
   }

   /* A return must end only the current piece. */
   NIR_PASS(_, shader, nir_lower_returns);

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   state.piece = nir_local_variable_create(impl, glsl_uint_type(), "piece");
   nir_store_var(&b, state.piece, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_cf_reinsert(&body, b.cursor);
      b.cursor = nir_after_cf_list(&loop->body);
      nir_def *next = nir_iadd_imm(&b, nir_load_var(&b, state.piece), 1);
      nir_store_var(&b, state.piece, next, 1);
      nir_break_if(&b, nir_uge_imm(&b, next, pieces));
   }
   nir_pop_loop(&b, loop);
   nir_progress(true, impl, nir_metadata_none);

   nir_shader_intrinsics_pass(shader,
                              split_workgroup_intr,
                              nir_metadata_control_flow,
                              &state);

   for (unsigned u = 0; u < 3; ++u)
      shader->info.workgroup_size[u] = state.new_size[u];

   return true;
}

/* Where each bit of a 32-bit value comes from: a bit of src, or -1 for zero. */
struct bit_perm {
   nir_def *src;
   int8_t bit[32];
};

static bool const_u32(nir_alu_instr *alu, unsigned src, uint32_t *value)
{
   if (!nir_src_is_const(alu->src[src].src))
      return false;

   *value = nir_src_comp_as_uint(alu->src[src].src, alu->src[src].swizzle[0]);
   return true;
}

/* Follows shifts, masks, ors and constant bitfield moves down to one value;
 * an instruction that does not fit, or mixes two values, is that value.
 */
static bool
bit_perm_of(nir_def *def, struct bit_perm *perm, unsigned *budget)
{
   if (def->bit_size != 32 || def->num_components != 1 || !*budget)
      return false;

   --*budget;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      if (nir_instr_as_load_const(instr)->value[0].u32)
         return false;

      memset(perm->bit, -1, sizeof(perm->bit));
      return true;
   }

   struct bit_perm a = { .src = perm->src }, b;
   uint32_t c0, c1;
   nir_alu_instr *alu = instr->type == nir_instr_type_alu ? nir_instr_as_alu(instr)
                                                         : NULL;
   bool ok = false;

   switch (alu ? alu->op : nir_num_opcodes) {
   case nir_op_ishl:
   case nir_op_ushr:
      if (!const_u32(alu, 1, &c0) ||
          !bit_perm_of(alu->src[0].src.ssa, &a, budget)) {
         break;
      }

      c0 &= 31;
      for (int i = 0; i < 32; ++i) {
         int from = alu->op == nir_op_ishl ? i - (int)c0 : i + (int)c0;
         perm->bit[i] = from >= 0 && from < 32 ? a.bit[from] : -1;
      }

      ok = true;
      break;

   case nir_op_iand: {
      unsigned var = const_u32(alu, 1, &c0) ? 0 : 1;
      if (!const_u32(alu, 1 - var, &c0) ||
          !bit_perm_of(alu->src[var].src.ssa, &a, budget)) {
         break;
      }

      for (unsigned i = 0; i < 32; ++i)
         perm->bit[i] = c0 & BITFIELD_BIT(i) ? a.bit[i] : -1;

      ok = true;
      break;
   }

   case nir_op_ior:
      if (!bit_perm_of(alu->src[0].src.ssa, &a, budget))
         break;

      b.src = a.src;
      if (!bit_perm_of(alu->src[1].src.ssa, &b, budget))
         break;

      ok = true;
      for (unsigned i = 0; i < 32 && ok; ++i) {
         ok = a.bit[i] < 0 || b.bit[i] < 0 || a.bit[i] == b.bit[i];
         perm->bit[i] = a.bit[i] < 0 ? b.bit[i] : a.bit[i];
      }

      a.src = b.src;
      break;

   case nir_op_ubitfield_extract:
      if (!const_u32(alu, 1, &c0) || !const_u32(alu, 2, &c1) || !c1 ||
          c0 + c1 > 32 || !bit_perm_of(alu->src[0].src.ssa, &a, budget)) {
         break;
      }

      for (unsigned i = 0; i < 32; ++i)
         perm->bit[i] = i < c1 ? a.bit[i + c0] : -1;

      ok = true;
      break;

   case nir_op_bitfield_insert:
      if (!const_u32(alu, 2, &c0) || !const_u32(alu, 3, &c1) || !c1 ||
          c0 + c1 > 32 || !bit_perm_of(alu->src[0].src.ssa, &a, budget)) {
         break;
      }

      b.src = a.src;
      if (!bit_perm_of(alu->src[1].src.ssa, &b, budget))
         break;

      for (unsigned i = 0; i < 32; ++i)
         perm->bit[i] = i >= c0 && i < c0 + c1 ? b.bit[i - c0] : a.bit[i];

      a.src = b.src;
      ok = true;
      break;

   default:
      break;
   }

   if (ok) {
      perm->src = a.src;
      return true;
   }

   if (perm->src && perm->src != def)
      return false;

   perm->src = def;
   for (unsigned i = 0; i < 32; ++i)
      perm->bit[i] = i;

   return true;
}

/* A hand-written bit reversal (swaps of 1, 2, 4, 8 and 16 bits) is one
 * hardware instruction.
 */
static bool opt_bit_reverse(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_ior)
      return false;

   struct bit_perm perm = { 0 };
   unsigned budget = 256;
   if (!bit_perm_of(&alu->def, &perm, &budget) || !perm.src ||
       perm.src == &alu->def) {
      return false;
   }

   for (unsigned i = 0; i < 32; ++i) {
      if (perm.bit[i] != (int)(31 - i))
         return false;
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_rewrite_uses(&alu->def, nir_bitfield_reverse(b, perm.src));

   return true;
}

static bool pco_nir_opt_bit_reverse(nir_shader *shader)
{
   return nir_shader_alu_pass(shader,
                              opt_bit_reverse,
                              nir_metadata_control_flow,
                              NULL);
}

/* Largest constant array pco_nir_pack_const_int_arrays handles, in words. */
#define PCO_PACKED_ARRAY_MAX_WORDS 4U

struct packed_array {
   nir_variable *var;
   int32_t values[32 * PCO_PACKED_ARRAY_MAX_WORDS];
   BITSET_DECLARE(written, 32 * PCO_PACKED_ARRAY_MAX_WORDS);
   unsigned length;
   bool ok;
};

static struct packed_array *
find_packed_array(struct packed_array *arrays, unsigned count, nir_variable *var)
{
   for (unsigned u = 0; u < count; ++u)
      if (arrays[u].var == var)
         return &arrays[u];

   return NULL;
}

/**
 * \brief Reads small constant integer arrays out of immediates.
 *
 * A local array of 32-bit integers that is only written with constants, once
 * per element, and only read through an index, is otherwise lowered to an
 * if-else tree: one compare and one select per element on every read. Its
 * values, less their minimum, are packed into a few immediate words instead,
 * and a read is a word select, a shift, a mask and an add.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
static bool pco_nir_pack_const_int_arrays(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   struct packed_array *arrays = NULL;
   unsigned count = 0;
   bool progress = false;

   nir_foreach_function_temp_variable (var, impl) {
      const struct glsl_type *type = var->type;
      if (!glsl_type_is_array(type) ||
          !glsl_type_is_scalar(glsl_get_array_element(type)) ||
          !glsl_type_is_integer_32(glsl_get_array_element(type)) ||
          glsl_get_length(type) < 4 ||
          glsl_get_length(type) > 32 * PCO_PACKED_ARRAY_MAX_WORDS) {
         continue;
      }

      arrays = reralloc(shader, arrays, struct packed_array, count + 1);
      arrays[count] = (struct packed_array){
         .var = var,
         .length = glsl_get_length(type),
         .ok = true,
      };
      ++count;
   }

   if (!count)
      return false;

   /* Every deref of a candidate must be var -> array[index] -> load, or a
    * store of a constant to a constant index, each element once and in the
    * start block.
    */
   nir_block *start = nir_start_block(impl);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;

         nir_deref_instr *deref = nir_instr_as_deref(instr);
         nir_variable *var = nir_deref_instr_get_variable(deref);
         struct packed_array *array =
            var ? find_packed_array(arrays, count, var) : NULL;
         if (!array)
            continue;

         if (deref->deref_type == nir_deref_type_var) {
            nir_foreach_use_including_if (use, &deref->def) {
               if (nir_src_is_if(use) ||
                   nir_src_use_instr(use)->type != nir_instr_type_deref ||
                   nir_instr_as_deref(nir_src_use_instr(use))->deref_type !=
                      nir_deref_type_array) {
                  array->ok = false;
               }
            }
            continue;
         }

         if (deref->deref_type != nir_deref_type_array) {
            array->ok = false;
            continue;
         }

         nir_foreach_use_including_if (use, &deref->def) {
            if (nir_src_is_if(use) ||
                nir_src_use_instr(use)->type != nir_instr_type_intrinsic) {
               array->ok = false;
               continue;
            }

            nir_intrinsic_instr *intr =
               nir_instr_as_intrinsic(nir_src_use_instr(use));
            if (intr->intrinsic == nir_intrinsic_load_deref)
               continue;

            if (intr->intrinsic != nir_intrinsic_store_deref ||
                intr->instr.block != start ||
                !nir_src_is_const(deref->arr.index) ||
                !nir_src_is_const(intr->src[1]) ||
                nir_src_as_uint(deref->arr.index) >= array->length ||
                BITSET_TEST(array->written,
                            nir_src_as_uint(deref->arr.index))) {
               array->ok = false;
               continue;
            }

            unsigned index = nir_src_as_uint(deref->arr.index);
            BITSET_SET(array->written, index);
            array->values[index] = nir_src_as_int(intr->src[1]);
         }
      }
   }

   nir_builder b = nir_builder_create(impl);

   for (unsigned u = 0; u < count; ++u) {
      struct packed_array *array = &arrays[u];
      if (!array->ok)
         continue;

      int32_t lo = INT32_MAX, hi = INT32_MIN;
      bool complete = true;
      for (unsigned e = 0; e < array->length; ++e) {
         complete &= BITSET_TEST(array->written, e);
         lo = MIN2(lo, array->values[e]);
         hi = MAX2(hi, array->values[e]);
      }

      uint64_t range = (int64_t)hi - (int64_t)lo;
      if (!complete || range > UINT16_MAX)
         continue;

      /* Field width: a power of two, so the shift is a shift of the index. */
      unsigned bits = MAX2(util_next_power_of_two(util_logbase2_64(range) + 1), 1);
      unsigned per_word = 32 / bits;
      unsigned words = DIV_ROUND_UP(array->length, per_word);
      if (words > PCO_PACKED_ARRAY_MAX_WORDS)
         continue;

      uint32_t packed[PCO_PACKED_ARRAY_MAX_WORDS] = { 0 };
      for (unsigned e = 0; e < array->length; ++e) {
         packed[e / per_word] |= (uint32_t)(array->values[e] - lo)
                                 << ((e % per_word) * bits);
      }

      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_deref &&
                intr->intrinsic != nir_intrinsic_store_deref) {
               continue;
            }

            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (nir_deref_instr_get_variable(deref) != array->var)
               continue;

            if (intr->intrinsic == nir_intrinsic_store_deref) {
               nir_instr_remove(instr);
               continue;
            }

            b.cursor = nir_before_instr(instr);
            nir_def *index = nir_u2u32(&b, deref->arr.index.ssa);
            nir_def *word = nir_imm_int(&b, packed[0]);
            if (words > 1) {
               nir_def *word_index =
                  nir_ushr_imm(&b, index, util_logbase2(per_word));
               for (unsigned w = 1; w < words; ++w) {
                  word = nir_bcsel(&b,
                                   nir_ieq_imm(&b, word_index, w),
                                   nir_imm_int(&b, packed[w]),
                                   word);
               }
            }

            nir_def *shift =
               nir_ishl_imm(&b,
                            nir_iand_imm(&b, index, per_word - 1),
                            util_logbase2(bits));
            nir_def *value =
               nir_iand_imm(&b, nir_ushr(&b, word, shift), BITFIELD_MASK(bits));
            value = nir_iadd_imm(&b, value, lo);

            nir_def_replace(&intr->def, value);
         }
      }

      progress = true;
   }

   ralloc_free(arrays);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* Dword-sized memory access through 2x32 addresses, 32-bit small ints. */
static void lower_mem_access(nir_shader *nir)
{
   NIR_PASS(_, nir, pco_nir_lower_printf);

   NIR_PASS(_,
            nir,
            nir_lower_mem_access_bit_sizes,
            &(nir_lower_mem_access_bit_sizes_options){
               .modes = nir_var_mem_global | nir_var_mem_constant |
                        nir_var_mem_shared | nir_var_function_temp |
                        nir_var_shader_temp | nir_var_mem_ubo |
                        nir_var_mem_ssbo | nir_var_mem_push_const,
               .callback = mem_access_size_align_cb,
               .may_lower_unaligned_stores_to_atomics = true,
            });
   NIR_PASS(_, nir, pco_nir_lower_global_2x32);
   NIR_PASS(_, nir, pco_nir_lower_ffma16);
   NIR_PASS(_, nir, nir_lower_bit_size, lower_bit_size_cb, NULL);
}

static unsigned instr_comps(nir_instr *instr)
{
   nir_def *def = nir_instr_def(instr);
   return def ? def->num_components : 1;
}

/* Scalar work in the branches, plus the selects their phis would become. */
static unsigned if_flatten_cost(nir_if *nif)
{
   unsigned count = 0;
   nir_foreach_block_in_cf_node (block, &nif->cf_node) {
      nir_foreach_instr (instr, block)
         count += instr_comps(instr);
   }

   nir_foreach_phi (phi, nir_cf_node_cf_tree_next(&nif->cf_node))
      count += phi->def.num_components;

   return count;
}

static bool cf_node_in_loop(nir_cf_node *node)
{
   for (nir_cf_node *n = node->parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return true;
   }

   return false;
}

/* In a loop, a branch the whole task skips is cheaper than a flattened
 * body every iteration; keep large ifs there as branches.
 */
static void pco_nir_keep_loop_ifs(nir_shader *nir)
{
   if (PCO_DEBUG(FLATTEN_LOOP_IFS))
      return;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_if *nif = nir_block_get_following_if(block);
         if (!nif || !cf_node_in_loop(&nif->cf_node))
            continue;

         if (if_flatten_cost(nif) > PCO_LOOP_IF_FLATTEN_LIMIT)
            nif->control = nir_selection_control_dont_flatten;
      }
   }
}

static void pco_nir_opt(pco_ctx *ctx, nir_shader *nir, pco_data *data, bool algebraic)
{
   bool progress;

   unsigned count = 0;
   do {
      progress = false;

      if (count++ > 1000) {
         printf("WARNING! Infinite opt loop!\n");
         break;
      }

      NIR_PASS(progress, nir, nir_shrink_vec_array_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_memcpy);

      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);

      if (!nir->info.var_copies_lowered)
         NIR_PASS(progress, nir, nir_opt_find_array_copies);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);

      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      pco_nir_keep_loop_ifs(nir);
      nir_opt_peephole_select_options peep_opts = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peep_opts);

      NIR_PASS(progress, nir, nir_lower_int64);
      NIR_PASS(progress, nir, nir_lower_64bit_phis);

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_lower_alu);
      NIR_PASS(progress, nir, pco_nir_lower_alu);
      NIR_PASS(progress, nir, pco_nir_lower_small_conversions);
      NIR_PASS(progress, nir, nir_lower_pack);

      if (algebraic) {
         NIR_PASS(progress, nir, nir_opt_algebraic);
         NIR_PASS(progress, nir, pco_nir_lower_algebraic);
      }

      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, pco_nir_opt_bit_reverse);

      nir_load_store_vectorize_options vectorize_opts = {
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global,
         .callback = should_vectorize_mem_cb,
         .cb_data = &data->common,
      };

      if (data->common.robust_buffer_access)
         vectorize_opts.robust_modes = nir_var_mem_ubo | nir_var_mem_ssbo;

      NIR_PASS(progress, nir, nir_opt_load_store_vectorize, &vectorize_opts);

      NIR_PASS(progress, nir, nir_opt_shrink_stores, false);
      NIR_PASS(progress, nir, nir_opt_shrink_vectors, true);

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static bool check_mem_writes(nir_builder *b,
                             nir_intrinsic_instr *intr,
                             UNUSED void *cb_data)
{
   b->shader->info.writes_memory |= nir_intrinsic_writes_external_memory(intr);
   return false;
}

static nir_def *
load_tile_colour(nir_builder *b, unsigned rt, nir_alu_type type)
{
   gl_frag_result location = FRAG_RESULT_DATA0 + rt;
   nir_io_semantics sem = {
      .location = location,
      .num_slots = 1,
      .fb_fetch_output = true,
   };

   b->shader->info.outputs_read |= BITFIELD64_BIT(location);
   return nir_load_output(b,
                          4,
                          32,
                          nir_imm_int(b, 0),
                          .dest_type = nir_alu_type_get_base_type(type) | 32,
                          .io_semantics = sem);
}

/* Tile image colour reads are framebuffer fetches of the attachment. */
static bool lower_tile_image(nir_builder *b,
                             nir_intrinsic_instr *intr,
                             void *cb_data)
{
   pco_fs_data *fs = cb_data;

   if (intr->intrinsic != nir_intrinsic_load_tile_image)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   assert(sem.location >= FRAG_RESULT_DATA0);
   const unsigned base_rt = sem.location - FRAG_RESULT_DATA0;
   nir_alu_type type = nir_intrinsic_dest_type(intr);

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *res;
   if (nir_src_is_const(intr->src[0])) {
      res = load_tile_colour(b, base_rt + nir_src_as_uint(intr->src[0]), type);
   } else {
      nir_def *rt = nir_iadd_imm(b, intr->src[0].ssa, base_rt);
      res = nir_undef(b, 4, 32);
      for (unsigned u = base_rt; u < PVR_MAX_COLOR_ATTACHMENTS; ++u) {
         if (fs->output_formats[FRAG_RESULT_DATA0 + u] == PIPE_FORMAT_NONE)
            continue;

         res = nir_bcsel(b,
                         nir_ieq_imm(b, rt, u),
                         load_tile_colour(b, u, type),
                         res);
      }
   }

   res = nir_trim_vector(b, res, intr->def.num_components);
   if (intr->def.bit_size != 32) {
      res = nir_type_convert(b,
                             res,
                             nir_alu_type_get_base_type(type) | 32,
                             type,
                             nir_rounding_mode_undef);
   }

   b->shader->info.fs.uses_fbfetch_output = true;
   fs->uses.fbfetch = true;
   nir_def_replace(&intr->def, res);
   return true;
}

/* Rewrites the tile's value of each colour output the shader never writes. */
static bool pco_nir_write_back_outputs(nir_shader *nir, pco_fs_data *fs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   u_foreach_bit (u, fs->unwritten_outputs) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      enum pipe_format format = fs->output_formats[location];
      nir_alu_type type = util_format_is_pure_uint(format)   ? nir_type_uint32
                          : util_format_is_pure_sint(format) ? nir_type_int32
                                                             : nir_type_float32;

      if (!nir_find_variable_with_location(nir, nir_var_shader_out, location)) {
         nir_variable *var =
            nir_variable_create(nir,
                                nir_var_shader_out,
                                glsl_vector_type(nir_get_glsl_base_type_for_nir_type(type), 4),
                                "unwritten");
         var->data.location = location;
      }

      nir_io_semantics sem = {
         .location = location,
         .num_slots = 1,
         .fb_fetch_output = true,
      };
      nir_def *dst = nir_load_output(&b,
                                     4,
                                     32,
                                     nir_imm_int(&b, 0),
                                     .dest_type = type,
                                     .io_semantics = sem);

      sem.fb_fetch_output = false;
      nir_store_output(&b,
                       dst,
                       nir_imm_int(&b, 0),
                       .write_mask = 0xf,
                       .src_type = type,
                       .io_semantics = sem);

      nir->info.outputs_read |= BITFIELD64_BIT(location);
      nir->info.outputs_written |= BITFIELD64_BIT(location);
      nir->info.fs.uses_fbfetch_output = true;
      fs->uses.fbfetch = true;
   }

   return nir_progress(true, impl, nir_metadata_none);
}

/* A common store write can arrive late or be lost, so a writer reads it back
 * and stores it again until it sticks. Bounded: lanes racing on one word with
 * different values must not spin forever.
 */
#define SHARED_STORE_VERIFY_TRIES 64

static bool verify_shared_store(nir_builder *b,
                                nir_intrinsic_instr *intr,
                                UNUSED void *cb_data)
{
   /* pass_flags marks the re-stores this pass emits. */
   if (intr->intrinsic != nir_intrinsic_store_shared || intr->instr.pass_flags)
      return false;

   nir_def *value = intr->src[0].ssa;
   nir_def *offset = intr->src[1].ssa;
   if (value->num_components != 1 || value->bit_size != 32)
      return false;

   b->cursor = nir_after_instr(&intr->instr);

   nir_variable *tries =
      nir_local_variable_create(b->impl, glsl_uint_type(), "store_tries");
   nir_store_var(b, tries, nir_imm_int(b, 0), 0x1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *n = nir_load_var(b, tries);
      nir_def *seen = nir_load_shared(b,
                                      1,
                                      32,
                                      offset,
                                      .base = nir_intrinsic_base(intr),
                                      .access = ACCESS_VOLATILE);
      nir_break_if(b,
                   nir_ior(b,
                           nir_ieq(b, seen, value),
                           nir_uge_imm(b, n, SHARED_STORE_VERIFY_TRIES)));
      nir_intrinsic_instr *again = nir_store_shared(b,
                                                    value,
                                                    offset,
                                                    .base = nir_intrinsic_base(intr),
                                                    .write_mask = 0x1,
                                                    .access = ACCESS_VOLATILE);
      again->instr.pass_flags = 1;
      nir_store_var(b, tries, nir_iadd_imm(b, n, 1), 0x1);
   }
   nir_pop_loop(b, loop);

   return true;
}

static bool pco_nir_verify_shared_stores(nir_shader *nir)
{
   nir_shader_clear_pass_flags(nir);
   return nir_shader_intrinsics_pass(nir,
                                     verify_shared_store,
                                     nir_metadata_none,
                                     NULL);
}

static bool is_64bit_subgroup_op(const nir_intrinsic_instr *intr,
                                 UNUSED const void *data)
{
   if (!nir_intrinsic_infos[intr->intrinsic].has_dest)
      return false;

   /* Reductions, 64-bit ones too, keep the single-loop emulation. */
   if (intr->intrinsic == nir_intrinsic_reduce ||
       intr->intrinsic == nir_intrinsic_inclusive_scan ||
       intr->intrinsic == nir_intrinsic_exclusive_scan)
      return false;

   if (intr->def.bit_size == 64)
      return true;

   for (unsigned s = 0; s < nir_intrinsic_infos[intr->intrinsic].num_srcs; s++) {
      if (intr->src[s].ssa->bit_size == 64)
         return true;
   }

   return false;
}

static bool is_int_atomic(const nir_instr *instr, UNUSED const void *data)
{
   nir_atomic_op op = nir_intrinsic_atomic_op(nir_instr_as_intrinsic(instr));
   return op != nir_atomic_op_fadd && op != nir_atomic_op_fmin &&
          op != nir_atomic_op_fmax;
}

/**
 * \brief Runs pre-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/* The ALU keeps denormals; a flush-to-zero execution mode is emulated by
 * flushing every float operand and result of the sizes it names.
 */
static nir_def *flush_denorm(nir_builder *b, nir_def *x)
{
   unsigned bits = x->bit_size;
   uint64_t exp_mask = bits == 16   ? 0x7c00
                       : bits == 32 ? 0x7f800000
                                    : 0x7ff0000000000000ull;
   uint64_t sign_mask = 1ull << (bits - 1);

   nir_def *is_denorm = nir_ieq_imm(b, nir_iand_imm(b, x, exp_mask), 0);
   return nir_bcsel(b, is_denorm, nir_iand_imm(b, x, sign_mask), x);
}

static bool lower_ftz_alu(nir_builder *b, nir_alu_instr *alu, void *data)
{
   unsigned mode = *(unsigned *)data;
   const nir_op_info *info = &nir_op_infos[alu->op];
   bool progress = false;

   b->cursor = nir_before_instr(&alu->instr);
   for (unsigned s = 0; s < info->num_inputs; ++s) {
      nir_def *src = alu->src[s].src.ssa;
      if (nir_alu_type_get_base_type(info->input_types[s]) != nir_type_float ||
          !nir_is_denorm_flush_to_zero(mode, src->bit_size))
         continue;

      nir_src_rewrite(&alu->src[s].src, flush_denorm(b, src));
      progress = true;
   }

   if (nir_alu_type_get_base_type(info->output_type) == nir_type_float &&
       nir_is_denorm_flush_to_zero(mode, alu->def.bit_size)) {
      b->cursor = nir_after_instr(&alu->instr);
      nir_def *flushed = flush_denorm(b, &alu->def);
      nir_def_rewrite_uses_after(&alu->def, flushed);
      progress = true;
   }

   return progress;
}

static bool pco_nir_lower_ftz(nir_shader *nir)
{
   unsigned mode = nir->info.float_controls_execution_mode;
   if (!nir_is_denorm_flush_to_zero(mode, 16) &&
       !nir_is_denorm_flush_to_zero(mode, 32) &&
       !nir_is_denorm_flush_to_zero(mode, 64))
      return false;

   return nir_shader_alu_pass(nir, lower_ftz_alu, nir_metadata_control_flow,
                              &mode);
}

void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   bool internal = nir->info.internal;

   NIR_PASS(_, nir, pco_nir_lower_ftz);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      nir_shader_intrinsics_pass(nir, check_mem_writes, nir_metadata_all, NULL);

   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       (!internal || data->cs.instance_check)) {
      NIR_PASS(_, nir, pco_nir_compute_instance_check);
   }

   /* Workgroup variables can only be null-initialised: the dispatch zeroes
    * the whole of shared memory instead.
    */
   nir_foreach_variable_with_modes (var, nir, nir_var_mem_shared) {
      if (var->constant_initializer) {
         var->constant_initializer = NULL;
         nir->info.zero_initialize_shared_memory = true;
      }
   }

   if (internal)
      NIR_PASS(_, nir, nir_lower_returns);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const struct nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .frag_coord = true,
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals_to_varyings);
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);
   }

   NIR_PASS(_, nir, nir_lower_system_values);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_,
               nir,
               nir_lower_compute_system_values,
               &(nir_lower_compute_system_values_options){
                  .lower_cs_local_id_to_index = true,
               });
   }

   if (nir->info.stage == MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, pco_nir_split_workgroup);

   /* The subgroup emulation moves 32-bit words: 64-bit shuffles split, and
    * 64-bit and F16 reductions and scans become shuffles first.
    */
   NIR_PASS(_, nir, nir_lower_subgroups, &(nir_lower_subgroups_options){
         .filter = is_64bit_subgroup_op,
         .subgroup_size = ROGUE_MAX_INSTANCES_PER_TASK,
         .ballot_bit_size = 32,
         .ballot_components = 1,
         .lower_to_scalar = true,
         .lower_shuffle_to_32bit = true,
         .lower_relative_shuffle = true,
         .lower_quad = true,
         .lower_rotate_to_shuffle = true,
         .lower_rotate_clustered_to_shuffle = true,
         .lower_reduce = true,
      });

   NIR_PASS(_, nir, nir_lower_subgroups, &(nir_lower_subgroups_options){
         .subgroup_size = ROGUE_MAX_INSTANCES_PER_TASK,
         .ballot_bit_size = 32,
         .ballot_components = 1,
         .lower_to_scalar = true,
         .lower_vote_feq = true,
         .lower_vote_ieq = true,
         .lower_vote_bool_eq = true,
         .lower_read_first_invocation = true,
         .lower_subgroup_masks = true,
         .lower_relative_shuffle = true,
         .lower_quad_vote = true,
         .lower_quad = true,
         .lower_elect = true,
         .lower_rotate_to_shuffle = true,
         .lower_rotate_clustered_to_shuffle = true,
         .lower_inverse_ballot = true,
         .lower_boolean_reduce = true,
         .lower_boolean_shuffle = true,
      });

   /* The emulation stores whole words: widen narrow values first. */
   NIR_PASS(_, nir, nir_lower_bit_size, lower_subgroup_bit_size_cb, NULL);
   NIR_PASS(_, nir, pco_nir_lower_subgroups);

   NIR_PASS(_,
            nir,
            nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir),
            nir_var_shader_out | nir_var_shader_in);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_,
            nir,
            nir_split_struct_vars,
            nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_,
            nir,
            nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_temp);

   lower_mem_access(nir);

   /* Ahead of the 64-bit integer lowering, which the soft library feeds. */
   NIR_PASS(_, nir, pco_nir_lower_fp64, ctx);

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_shader_in | nir_var_shader_out,
            UINT32_MAX);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);

   const struct nir_lower_var_copies_options var_copies_options = {
      .loop_array_copy_modes = nir_var_all,
      .early_lowering = true
   };
   NIR_PASS(_, nir, nir_lower_var_copies_with_options, &var_copies_options);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_opt_dce);

   pco_nir_opt(ctx, nir, data, true);

   if (!internal) {
      /* Scratch is a memory round trip per invocation; small arrays are far
       * cheaper as if-else trees of selects, so only large ones move.
       */
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_scratch,
               256,
               glsl_get_natural_size_align_bytes,
               glsl_get_word_size_align_bytes);
   }

   NIR_PASS(_, nir, pco_nir_pack_const_int_arrays);

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp,
            UINT32_MAX);

   pco_nir_opt(ctx, nir, data, true);
   NIR_PASS(_, nir, nir_opt_idiv_const, 32);
   NIR_PASS(_,
            nir,
            nir_lower_idiv,
            &(nir_lower_idiv_options){
               .allow_fp16 = false,
            });

   NIR_PASS(_, nir, nir_scale_fdiv);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_flrp, 32, true);

   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_opt_undef);
   NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_,
            nir,
            nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp,
            NULL);

   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io_array_vars_to_elements_no_indirects,
            nir->info.stage == MESA_SHADER_VERTEX);

   pco_nir_opt(ctx, nir, data, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_preprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool can_remove_var(nir_variable *var, UNUSED void *data)
{
   return !var->data.always_active_io;
}

/**
 * \brief Performs linking optimizations on consecutive NIR shader stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 * \param[in,out] producer_data Producer shader data.
 * \param[in,out] consumer_data Consumer shader data.
 */
void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data)
{
   pco_nir_link_multiview(producer, consumer, consumer_data);
   pco_nir_link_clip_cull_vars(producer, consumer);

   nir_lower_io_array_vars_to_elements(producer, consumer);
   nir_validate_shader(producer, "after nir_lower_io_array_vars_to_elements");
   nir_validate_shader(consumer, "after nir_lower_io_array_vars_to_elements");

   NIR_PASS(_, producer, nir_lower_io_vars_to_scalar, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_lower_io_vars_to_scalar, nir_var_shader_in);

   pco_nir_opt(ctx, producer, producer_data, true);
   pco_nir_opt(ctx, consumer, consumer_data, true);

   if (nir_link_opt_varyings(producer, consumer))
      pco_nir_opt(ctx, consumer, consumer_data, true);

   nir_remove_dead_variables_options rdv = {
      .can_remove_var = can_remove_var,
   };

   NIR_PASS(_, producer, nir_remove_dead_variables, nir_var_shader_out, &rdv);
   NIR_PASS(_, consumer, nir_remove_dead_variables, nir_var_shader_in, &rdv);

   bool progress = nir_remove_unused_varyings(producer, consumer);
   nir_compact_varyings(producer, consumer, true);

   if (progress) {
      NIR_PASS(_, producer, nir_lower_global_vars_to_local);
      NIR_PASS(_, consumer, nir_lower_global_vars_to_local);

      NIR_PASS(_,
               producer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);
      NIR_PASS(_,
               consumer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);

      pco_nir_opt(ctx, producer, producer_data, true);
      pco_nir_opt(ctx, consumer, consumer_data, true);
   }

   NIR_PASS(_, producer, nir_opt_vectorize_io_vars, nir_var_shader_out);
   NIR_PASS(_, producer, nir_opt_combine_stores, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_opt_vectorize_io_vars, nir_var_shader_in);

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/**
 * \brief Performs reverse linking optimizations on consecutive NIR shader
 * stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 */
void pco_rev_link_nir(pco_ctx *ctx, nir_shader *producer, nir_shader *consumer)
{
   /* Propagate back/adjust the interpolation qualifiers. */
   nir_foreach_shader_in_variable (in_var, consumer) {
      if (in_var->data.location == VARYING_SLOT_POS ||
          in_var->data.location == VARYING_SLOT_PNTC) {
         in_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      } else if (in_var->data.interpolation == INTERP_MODE_NONE) {
         in_var->data.interpolation = INTERP_MODE_SMOOTH;
      }

      /* By slot: either side may hold a slot as part of a larger type. */
      const unsigned in_slots =
         glsl_count_attribute_slots(in_var->type, false);
      nir_foreach_shader_out_variable (out_var, producer) {
         const unsigned out_slots =
            glsl_count_attribute_slots(out_var->type, false);
         if (out_var->data.compact || in_var->data.compact ||
             out_var->data.location + out_slots <= in_var->data.location ||
             out_var->data.location >= in_var->data.location + in_slots)
            continue;

         out_var->data.interpolation = in_var->data.interpolation;
      }
   }

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_rev_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_rev_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

static bool is_desc_offset(nir_scalar s)
{
   return nir_scalar_is_intrinsic(s) &&
          nir_scalar_intrinsic_op(s) == nir_intrinsic_load_vulkan_descriptor &&
          s.comp == 2;
}

/* Until descriptors are lowered, the offset is the descriptor's own offset
 * component (always zero here) plus constant arithmetic.
 */
static bool ubo_const_byte_offset(nir_scalar s, unsigned depth, unsigned *value)
{
   s = nir_scalar_chase_movs(s);

   if (nir_scalar_is_const(s)) {
      *value = nir_scalar_as_uint(s);
      return true;
   }

   if (is_desc_offset(s)) {
      *value = 0;
      return true;
   }

   if (!depth || !nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_imul && op != nir_op_ishl)
      return false;

   unsigned a, b;
   if (!ubo_const_byte_offset(nir_scalar_chase_alu_src(s, 0), depth - 1, &a) ||
       !ubo_const_byte_offset(nir_scalar_chase_alu_src(s, 1), depth - 1, &b)) {
      return false;
   }

   *value = op == nir_op_iadd ? a + b : op == nir_op_imul ? a * b : a << b;
   return true;
}

/**
 * \brief Resolves a load_ubo, before descriptor lowering, to its descriptor
 * and constant dword offset.
 */
static bool ubo_load_const_ref(const nir_intrinsic_instr *intr,
                               unsigned *desc_set,
                               unsigned *binding,
                               unsigned *elem,
                               unsigned *offset)
{
   unsigned byte_offset;
   if (intr->intrinsic != nir_intrinsic_load_ubo || intr->def.bit_size != 32 ||
       !ubo_const_byte_offset(nir_get_scalar(intr->src[1].ssa, 0),
                              8,
                              &byte_offset)) {
      return false;
   }

   nir_scalar desc = nir_scalar_resolved(intr->src[0].ssa, 0);
   if (!nir_scalar_is_intrinsic(desc) ||
       nir_scalar_intrinsic_op(desc) != nir_intrinsic_load_vulkan_descriptor) {
      return false;
   }

   nir_intrinsic_instr *desc_intr = nir_def_as_intrinsic(desc.def);
   nir_scalar res_scalar = nir_scalar_resolved(desc_intr->src[0].ssa, 0);
   if (!nir_scalar_is_intrinsic(res_scalar) ||
       nir_scalar_intrinsic_op(res_scalar) !=
          nir_intrinsic_vulkan_resource_index) {
      return false;
   }

   nir_intrinsic_instr *res = nir_def_as_intrinsic(res_scalar.def);
   if (!nir_src_is_const(res->src[0]))
      return false;

   if (byte_offset % 4)
      return false;

   *desc_set = nir_intrinsic_desc_set(res);
   *binding = nir_intrinsic_binding(res);
   *elem = nir_src_as_uint(res->src[0]);
   *offset = byte_offset / 4;
   return true;
}

static pco_promoted_ubo *find_promoted_ubo(pco_promoted_ubo_data *promoted,
                                           unsigned desc_set,
                                           unsigned binding,
                                           unsigned elem)
{
   for (unsigned u = 0; u < promoted->count; ++u) {
      pco_promoted_ubo *ubo = &promoted->ubos[u];
      if (ubo->desc_set == desc_set && ubo->binding == binding &&
          ubo->elem == elem) {
         return ubo;
      }
   }

   return NULL;
}

/**
 * \brief Checks whether a load_ubo, before descriptor lowering, reads a
 * promoted range and so needs no memory access.
 */
bool pco_nir_ubo_load_is_promoted(const pco_common_data *common,
                                  const nir_intrinsic_instr *intr)
{
   unsigned desc_set, binding, elem, offset;
   if (!ubo_load_const_ref(intr, &desc_set, &binding, &elem, &offset))
      return false;

   const pco_promoted_ubo *ubo =
      find_promoted_ubo((pco_promoted_ubo_data *)&common->promoted_ubos,
                        desc_set,
                        binding,
                        elem);

   return ubo && ubo->count && offset >= ubo->offset &&
          offset + intr->def.num_components <= ubo->offset + ubo->count;
}

static bool gather_promoted_ubo(UNUSED nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   pco_common_data *common = cb_data;
   unsigned desc_set, binding, elem, start;
   if (!ubo_load_const_ref(intr, &desc_set, &binding, &elem, &start))
      return false;

   if (desc_set >= ARRAY_SIZE(common->desc_sets))
      return false;

   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   if (!desc_set_data->bindings || binding >= desc_set_data->binding_count ||
       desc_set_data->bindings[binding].is_inline_ubo) {
      return false;
   }

   unsigned end = start + intr->def.num_components;
   pco_promoted_ubo_data *promoted = &common->promoted_ubos;
   pco_promoted_ubo *ubo = find_promoted_ubo(promoted, desc_set, binding, elem);

   if (!ubo) {
      if (promoted->count < PCO_MAX_PROMOTED_UBOS) {
         promoted->ubos[promoted->count++] = (pco_promoted_ubo){
            .desc_set = desc_set,
            .binding = binding,
            .elem = elem,
            .offset = start,
            .count = end - start,
         };
      }

      return false;
   }

   /* A zero count marks a binding already rejected as too sparse. */
   if (!ubo->count)
      return false;

   unsigned lo = MIN2(ubo->offset, start);
   unsigned hi = MAX2(ubo->offset + ubo->count, end);
   if (hi - lo > PCO_MAX_PROMOTED_UBO_DWORDS) {
      ubo->count = 0;
      return false;
   }

   ubo->offset = lo;
   ubo->count = hi - lo;
   return false;
}

/**
 * \brief Picks the constant-offset uniform buffer ranges that will be read
 * from the common store; the driver DMAs each one in before the shader runs.
 */
static void pco_nir_promote_ubos(nir_shader *nir, pco_common_data *common)
{
   if (PCO_DEBUG(NO_UBO_PROMOTE) || common->robust_buffer_access ||
       common->descriptor_buffer)
      return;

   nir_shader_intrinsics_pass(nir, gather_promoted_ubo, nir_metadata_all, common);

   unsigned total = 0;
   for (unsigned u = 0; u < common->promoted_ubos.count; ++u) {
      pco_promoted_ubo *ubo = &common->promoted_ubos.ubos[u];
      if (total + ubo->count > PCO_MAX_PROMOTED_UBO_DWORDS)
         ubo->count = 0;

      total += ubo->count;
   }
}

/* Varyings and attributes are 32-bit slots: 16-bit I/O converts at the
 * boundary.
 */
static bool widen_16bit_io(nir_builder *b,
                           nir_intrinsic_instr *intr,
                           UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output: {
      nir_def *value = intr->src[0].ssa;
      if (value->bit_size != 16)
         return false;

      const nir_alu_type base =
         nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));

      b->cursor = nir_before_instr(&intr->instr);
      nir_def *wide = base == nir_type_float ? nir_f2f32(b, value)
                      : base == nir_type_int ? nir_i2i32(b, value)
                                             : nir_u2u32(b, value);
      nir_src_rewrite(&intr->src[0], wide);
      nir_intrinsic_set_src_type(intr, base | 32);
      return true;
   }

   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_output: {
      if (intr->def.bit_size != 16)
         return false;

      const nir_alu_type base =
         nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr));

      intr->def.bit_size = 32;
      nir_intrinsic_set_dest_type(intr, base | 32);

      b->cursor = nir_after_instr(&intr->instr);
      nir_def *narrow = base == nir_type_float ? nir_f2f16(b, &intr->def)
                        : base == nir_type_int ? nir_i2i16(b, &intr->def)
                                               : nir_u2u16(b, &intr->def);
      nir_def_rewrite_uses_after(&intr->def, narrow);
      return true;
   }

   default:
      return false;
   }
}

/* Before descriptor lowering; false if the index is not a direct one. */
static bool
ubo_desc_binding(nir_def *index, unsigned *desc_set, unsigned *binding)
{
   nir_scalar scalar = nir_scalar_resolved(index, 0);
   if (!nir_scalar_is_intrinsic(scalar) ||
       nir_scalar_intrinsic_op(scalar) != nir_intrinsic_load_vulkan_descriptor) {
      return false;
   }

   nir_intrinsic_instr *load_vk_desc = nir_def_as_intrinsic(scalar.def);
   nir_intrinsic_instr *vk_res_idx = nir_src_as_intrinsic(load_vk_desc->src[0]);
   if (!vk_res_idx ||
       vk_res_idx->intrinsic != nir_intrinsic_vulkan_resource_index) {
      return false;
   }

   *desc_set = nir_intrinsic_desc_set(vk_res_idx);
   *binding = nir_intrinsic_binding(vk_res_idx);
   return true;
}

/* robustBufferAccess2: a load past the descriptor's range reads zero. */
static bool lower_robust2_load(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               void *data)
{
   const pco_common_data *common = data;
   bool ubo;

   if (intr->intrinsic == nir_intrinsic_load_ubo && common->robust_ubo2)
      ubo = true;
   else if (intr->intrinsic == nir_intrinsic_load_ssbo && common->robust_ssbo2)
      ubo = false;
   else
      return false;

   if (nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS)
      return false;

   nir_def *index = intr->src[0].ssa;
   unsigned desc_set, binding;
   if (ubo && ubo_desc_binding(index, &desc_set, &binding) &&
       is_inline_ubo(desc_set, binding, common)) {
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *size = ubo ? nir_get_ubo_size(b, 32, index)
                       : nir_get_ssbo_size(b, 32, index);
   const unsigned bytes = intr->def.num_components * intr->def.bit_size / 8;
   nir_def *last = nir_iadd_imm(b, intr->src[1].ssa, bytes - 1);
   nir_def *zero =
      nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);

   nir_push_if(b, nir_ult(b, last, size));
   nir_instr *load = nir_instr_clone(b->shader, &intr->instr);
   nir_intrinsic_instr *clone = nir_instr_as_intrinsic(load);
   nir_intrinsic_set_access(clone, nir_intrinsic_access(clone) | ACCESS_IN_BOUNDS);
   nir_builder_instr_insert(b, load);
   nir_pop_if(b, NULL);

   nir_def_rewrite_uses(&intr->def,
                        nir_if_phi(b, &nir_instr_as_intrinsic(load)->def, zero));
   nir_instr_remove(&intr->instr);

   return true;
}

/* A formatless load's out-of-bounds alpha depends on the view's format,
 * which only the descriptor knows.
 */
static bool robust_formatless_image_load(nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         void *data)
{
   if (intr->intrinsic != nir_intrinsic_image_deref_load ||
       nir_intrinsic_format(intr) != PIPE_FORMAT_NONE ||
       intr->def.num_components < 4)
      return false;

   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);
   unsigned num_coords = nir_image_intrinsic_coord_components(intr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   nir_variable *var = nir_deref_instr_get_variable(deref);

   b->cursor = nir_before_instr(&intr->instr);

   unsigned size_comps = num_coords;
   if (dim == GLSL_SAMPLER_DIM_CUBE && !is_array)
      size_comps -= 1;

   nir_def *size = nir_image_deref_size(b,
                                        size_comps,
                                        32,
                                        intr->src[0].ssa,
                                        nir_imm_int(b, 0),
                                        .image_array = is_array,
                                        .image_dim = dim);
   if (dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *z = is_array ? nir_imul_imm(b, nir_channel(b, size, 2), 6)
                            : nir_imm_int(b, 6);
      size = nir_vec3(b, nir_channel(b, size, 0), nir_channel(b, size, 1), z);
   }

   nir_def *coords = nir_trim_vector(b, intr->src[1].ssa, num_coords);
   nir_def *in_bounds = nir_ball(b, nir_ult(b, coords, size));
   if (dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_image_deref_samples(b,
                                                 32,
                                                 intr->src[0].ssa,
                                                 .image_array = is_array,
                                                 .image_dim = dim);
      in_bounds =
         nir_iand(b, in_bounds, nir_ult(b, intr->src[2].ssa, samples));
   }

   nir_def *elem = deref->deref_type == nir_deref_type_array
                      ? deref->arr.index.ssa
                      : nir_imm_int(b, 0);
   nir_def *meta = nir_load_tex_meta_pco(b,
                                         PCO_IMAGE_META_COUNT,
                                         elem,
                                         .desc_set = var->data.descriptor_set,
                                         .binding = var->data.binding);
   nir_def *no_alpha = nir_test_mask(b,
                                     nir_channel(b, meta, PCO_IMAGE_META_PCK_INFO),
                                     PVR_PCK_INFO_NO_ALPHA_BIT);
   unsigned bit_size = intr->def.bit_size;
   nir_def *zero = nir_imm_zero(b, 1, bit_size);
   nir_def *one = nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) ==
                        nir_type_float
                     ? nir_imm_floatN_t(b, 1.0, bit_size)
                     : nir_imm_intN_t(b, 1, bit_size);
   nir_def *oob = nir_vec4(b, zero, zero, zero, nir_bcsel(b, no_alpha, one, zero));
   oob = nir_pad_vector_imm_int(b, oob, 0, intr->def.num_components);

   nir_push_if(b, in_bounds);
   nir_instr *load = nir_instr_clone(b->shader, &intr->instr);
   nir_builder_instr_insert(b, load);
   nir_pop_if(b, NULL);

   nir_def *res = nir_if_phi(b, &nir_instr_as_intrinsic(load)->def, oob);
   nir_def_rewrite_uses(&intr->def, res);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool robustness_filter(const nir_intrinsic_instr *intr, const void *data)
{
   const pco_common_data *common = data;

   /* Wrapped already, with the view's out-of-bounds value. */
   if (intr->intrinsic == nir_intrinsic_image_deref_load &&
       nir_intrinsic_format(intr) == PIPE_FORMAT_NONE &&
       intr->def.num_components >= 4)
      return false;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
      return common->robust_buffer_access && !common->robust_ssbo2;

   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return common->robust_buffer_access;

   case nir_intrinsic_load_ubo: {
      if (!common->robust_buffer_access || common->robust_ubo2)
         return false;

      unsigned desc_set, binding;
      if (!ubo_desc_binding(intr->src[0].ssa, &desc_set, &binding))
         return true;

      return !is_inline_ubo(desc_set, binding, common);
   }

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      return common->robust_image_access;

   default:
      break;
   }

   return false;
}

/* 64-bit atomic loads and stores become atomics, so they take the lock the
 * other 64-bit atomics on their address take.
 */
static bool
lower_int64_atomic_load_store(nir_builder *b, nir_intrinsic_instr *intr,
                              UNUSED void *cb_data)
{
   if (!nir_intrinsic_has_access(intr) ||
       !(nir_intrinsic_access(intr) & ACCESS_ATOMIC))
      return false;

   const bool store = intr->intrinsic == nir_intrinsic_store_ssbo ||
                      intr->intrinsic == nir_intrinsic_store_global ||
                      intr->intrinsic == nir_intrinsic_store_shared;
   if (!store && intr->intrinsic != nir_intrinsic_load_ssbo &&
       intr->intrinsic != nir_intrinsic_load_global &&
       intr->intrinsic != nir_intrinsic_load_shared)
      return false;

   nir_def *value = store ? intr->src[0].ssa : &intr->def;
   if (value->bit_size != 64)
      return false;

   assert(value->num_components == 1);

   b->cursor = nir_before_instr(&intr->instr);

   /* A load adds zero: the word is read under the lock and not written. */
   nir_atomic_op op = store ? nir_atomic_op_xchg : nir_atomic_op_iadd;
   nir_def *data = store ? value : nir_imm_int64(b, 0);
   enum gl_access_qualifier access =
      nir_intrinsic_access(intr) | ACCESS_COHERENT;

   nir_def *res;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
      res = nir_ssbo_atomic(b,
                            64,
                            intr->src[store].ssa,
                            intr->src[store + 1].ssa,
                            data,
                            .atomic_op = op,
                            .access = access);
      break;

   case nir_intrinsic_load_global:
   case nir_intrinsic_store_global:
      res = nir_global_atomic(b,
                              64,
                              intr->src[store].ssa,
                              data,
                              .atomic_op = op,
                              .access = access);
      break;

   default:
      res = nir_shared_atomic(b,
                              64,
                              intr->src[store].ssa,
                              data,
                              .base = nir_intrinsic_base(intr),
                              .atomic_op = op,
                              .access = access);
      break;
   }

   if (store)
      nir_instr_remove(&intr->instr);
   else
      nir_def_replace(&intr->def, res);

   return true;
}

/* 64-bit shared atomics take the global lock words: shmem goes global. */
static bool has_int64_shared_atomics(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_shared_atomic ||
                 intr->intrinsic == nir_intrinsic_shared_atomic_swap) &&
                intr->def.bit_size == 64)
               return true;
         }
      }
   }

   return false;
}

/**
 * \brief Returns if shared memory should be spilled according to the threshold.
 *
 * \param[in,out] ctx PCO compiler context.
 * \param[in] shared_size The shared memory size in bytes.
 * \return True if shared memory should be spilled, else false.
 */
static inline bool should_spill_shmem(const pco_ctx *ctx, unsigned shared_size)
{
   if (!shared_size)
      return false;

   const unsigned max_shmem_regs =
      ctx->dev_runtime_info->cdm_max_local_mem_size_regs;
   assert(max_shmem_regs);

   /* Dword -> byte granularity. */
   const unsigned max_shmem = max_shmem_regs << 2u;

   return ((float)shared_size / (float)max_shmem) > PCO_SHMEM_THRESHOLD;
}

static void
nir_remove_non_entrypoints_or_preamble(nir_shader *nir)
{
   nir_foreach_function_safe(func, nir) {
      if (!func->is_entrypoint && !func->is_preamble)
         exec_node_remove(&func->node);
   }
}

/* A store to a colour output that has no attachment writes nothing. Output 0
 * stays while alpha to coverage reads its alpha.
 */
static bool drop_unattached_store(UNUSED nir_builder *b,
                                  nir_intrinsic_instr *intr,
                                  void *cb_data)
{
   const pco_fs_data *fs = cb_data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   gl_frag_result location = nir_intrinsic_io_semantics(intr).location;
   if (location < FRAG_RESULT_DATA0 ||
       fs->output_formats[location] != PIPE_FORMAT_NONE) {
      return false;
   }

   if (location == FRAG_RESULT_DATA0 && fs->uses.alpha_to_coverage)
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

/**
 * \brief Lowers a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/* Texture lowering reads descriptor state per sample; inside a loop that
 * state, and arithmetic on it, may be hoisted even past a break.
 */
static bool is_tex_state_read(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_tex_state_pco:
   case nir_intrinsic_load_smp_state_pco:
   case nir_intrinsic_load_tex_meta_pco:
      return true;
   default:
      return false;
   }
}

static bool is_tex_state_derived(nir_instr *instr, unsigned depth)
{
   if (is_tex_state_read(instr))
      return true;

   if (instr->type != nir_instr_type_alu || !depth)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
      if (is_tex_state_derived(nir_def_instr(alu->src[s].src.ssa), depth - 1))
         return true;
   }

   return false;
}

static bool feeds_tex_state(nir_def *def)
{
   nir_foreach_use (src, def) {
      if (is_tex_state_derived(nir_src_use_instr(src), 4))
         return true;
   }

   return false;
}

static bool licm_tex_state_filter(nir_instr *instr,
                                  UNUSED nir_loop *loop,
                                  bool dominates_exit)
{
   if (is_tex_state_read(instr))
      return true;

   if (instr->type == nir_instr_type_load_const)
      return dominates_exit || feeds_tex_state(&nir_instr_as_load_const(instr)->def);

   if (instr->type == nir_instr_type_undef)
      return dominates_exit;

   if (instr->type != nir_instr_type_alu)
      return false;

   /* Speculative hoisting only for state arithmetic; other ALU would
    * stretch live ranges across the loop.
    */
   return dominates_exit || is_tex_state_derived(instr, 4);
}

/* The TPU has no minimum-LOD clamp: apply it to an explicit LOD instead. */
static bool lower_tex_min_lod(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (nir_tex_instr_src_index(tex, nir_tex_src_min_lod) < 0)
      return false;

   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
       tex->op != nir_texop_txl)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   nir_def *lod;
   if (tex->op == nir_texop_txl) {
      lod = nir_steal_tex_src(tex, nir_tex_src_lod);
   } else {
      lod = nir_get_texture_lod(b, tex);

      /* The query carries no comparator. */
      nir_alu_instr *chan = nir_def_as_alu(lod);
      nir_def_as_tex(chan->src[0].src.ssa)->is_shadow = false;
      nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
      if (bias)
         lod = nir_fadd(b, lod, nir_f2fN(b, bias, lod->bit_size));
   }

   nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);
   lod = nir_fmax(b, lod, nir_f2fN(b, min_lod, lod->bit_size));

   nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
   tex->op = nir_texop_txl;
   return true;
}


/* Output stores carry no interpolation: rebuilt output variables take back
 * the qualifiers reverse linking gave them, by slot and component.
 */
static void save_output_interp(nir_shader *nir,
                               uint8_t interp[VARYING_SLOT_MAX][4])
{
   memset(interp, INTERP_MODE_NONE, VARYING_SLOT_MAX * 4);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      return;

   nir_foreach_shader_out_variable (var, nir) {
      if (var->data.location < 0 || var->data.compact)
         continue;

      const struct glsl_type *type = var->type;
      if (nir_is_arrayed_io(var, nir->info.stage))
         type = glsl_get_array_element(type);

      const unsigned slots = glsl_count_attribute_slots(type, false);
      const struct glsl_type *elem = glsl_without_array(type);
      const unsigned comps =
         glsl_get_components(elem) * (glsl_type_is_64bit(elem) ? 2 : 1);
      for (unsigned s = 0; s < slots; s++) {
         const unsigned slot = var->data.location + s;
         if (slot >= VARYING_SLOT_MAX)
            break;

         for (unsigned c = var->data.location_frac;
              c < MIN2(var->data.location_frac + MAX2(comps, 1), 4); c++)
            interp[slot][c] = var->data.interpolation;
      }
   }
}

static void restore_output_interp(nir_shader *nir,
                                  const uint8_t interp[VARYING_SLOT_MAX][4])
{
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      return;

   nir_foreach_shader_out_variable (var, nir) {
      const int slot = var->data.location;

      if (slot < 0 || slot >= VARYING_SLOT_MAX || var->data.compact ||
          var->data.interpolation != INTERP_MODE_NONE)
         continue;

      var->data.interpolation = interp[slot][var->data.location_frac];
   }
}

void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   bool internal = nir->info.internal;

   if (nir->info.stage == MESA_SHADER_VERTEX && nir->xfb_info)
      pco_nir_link_clip_cull_vars(nir, NULL);

   NIR_PASS(_,
            nir,
            nir_opt_access,
            &(nir_opt_access_options){ .is_vulkan = true });

   NIR_PASS(_, nir, nir_opt_barrier_modes);
   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);

   /* Reads the memory barriers that the barrier lowering then removes. */
   NIR_PASS(_, nir, nir_lower_memory_model);
   NIR_PASS(_, nir, pco_nir_lower_barriers, data);

   NIR_PASS(_, nir, nir_opt_licm, NULL);

   NIR_PASS(_, nir, nir_lower_memcpy);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_vectorize_io_vars, nir_var_shader_out);

   NIR_PASS(_, nir, pco_nir_prop_access);

   bool progress = false;
   NIR_PASS(progress,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_vec2_index_32bit_offset);

   if (progress)
      NIR_PASS(_, nir, nir_opt_idiv_const, 32);

   /* 64-bit addresses, so access sizes are lowered before the 2x32 split. */
   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_global,
            nir_address_format_64bit_global);

   nir_move_options move_options = nir_move_load_global | nir_move_load_ubo |
                                   nir_move_load_ssbo | nir_move_load_input |
                                   nir_move_load_frag_coord | nir_move_alu |
                                   nir_move_comparisons | nir_move_copies;

   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   NIR_PASS(_,
            nir,
            nir_lower_vars_to_explicit_types,
            nir_var_mem_shared,
            shared_var_info);

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_push_const | nir_var_mem_shared,
            nir_address_format_32bit_offset);

   NIR_PASS(_,
            nir,
            nir_shader_intrinsics_pass,
            lower_int64_atomic_load_store,
            nir_metadata_control_flow,
            NULL);

   /* Float atomics have no hardware op: compare-and-swap loops. */
   NIR_PASS(_, nir, nir_lower_atomics, is_int_atomic);
   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_mem_push_const | nir_var_mem_shared,
            NULL,
            NULL);

   lower_mem_access(nir);

   if (data->common.robust_ubo2 || data->common.robust_ssbo2) {
      NIR_PASS(_,
               nir,
               nir_shader_intrinsics_pass,
               lower_robust2_load,
               nir_metadata_none,
               &data->common);
   }

   if (data->common.robust_image_access) {
      NIR_PASS(_,
               nir,
               nir_shader_intrinsics_pass,
               robust_formatless_image_load,
               nir_metadata_none,
               NULL);
   }

   if (data->common.robust_buffer_access || data->common.robust_image_access) {
      NIR_PASS(_,
               nir,
               nir_lower_robust_access,
               robustness_filter,
               &data->common);
   }

   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       (PCO_DEBUG(GLOBAL_SHMEM) ||
        should_spill_shmem(ctx, nir->info.shared_size) ||
        has_int64_shared_atomics(nir))) {
      unsigned usc_slots = PVR_GET_FEATURE_VALUE(ctx->dev_info, usc_slots, 0U);
      NIR_PASS(_, nir, pco_nir_lower_shared_io_to_global, usc_slots);
      data->cs.global_shmem = true;
   }

   if (nir->info.stage == MESA_SHADER_COMPUTE && !data->cs.global_shmem) {
      bool verified = false;
      NIR_PASS(verified, nir, pco_nir_verify_shared_stores);
      if (verified)
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   }

   NIR_PASS(_, nir, nir_opt_constant_folding);
   pco_nir_promote_ubos(nir, &data->common);

   if (data->common.null_descriptor) {
      pco_nir_lower_null_descriptor_options options =
         pco_nir_lower_null_descriptor_all;

      if (data->common.null_ubo_zero_page)
         options &= ~pco_nir_lower_null_descriptor_ubo;

      NIR_PASS(_,
               nir,
               pco_nir_lower_null_descriptors,
               options,
               &data->common);
   }

   NIR_PASS(_, nir, pco_nir_lower_vk, data);
   NIR_PASS(_, nir, pco_nir_lower_io, data);

   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   NIR_PASS(_,
            nir,
            nir_shader_intrinsics_pass,
            widen_16bit_io,
            nir_metadata_control_flow,
            NULL);

   nir_variable_mode vec_modes = nir->info.stage == MESA_SHADER_FRAGMENT
                                    ? nir_var_shader_out
                                    : nir_var_shader_in;
   NIR_PASS(_, nir, nir_lower_io_to_scalar, vec_modes, NULL, NULL);

   /* Before texture lowering, while what feeds the stores can still go. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT && !internal) {
      NIR_PASS(_,
               nir,
               nir_shader_intrinsics_pass,
               drop_unattached_store,
               nir_metadata_control_flow,
               &data->fs);
   }

   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_vectorize_io, vec_modes, false);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !internal)
      NIR_PASS(_, nir, nir_lower_helper_writes, true);

   /* Internal shaders will be using invalid32 types at this stage. */
   if (!internal) {
      uint8_t interp[VARYING_SLOT_MAX][4];

      save_output_interp(nir, interp);
      NIR_PASS(_, nir, nir_unlower_io_to_vars, true);
      restore_output_interp(nir, interp);
   }

   if (nir->info.stage == MESA_SHADER_VERTEX && !internal)
      pco_nir_lower_clip_cull_vars(nir);

   NIR_PASS(_, nir, pco_nir_lower_images, data, ctx);
   NIR_PASS(_, nir, pco_nir_lower_atomics, data, ctx);
   NIR_PASS(_,
            nir,
            nir_shader_tex_pass,
            lower_tex_min_lod,
            nir_metadata_control_flow,
            NULL);
   NIR_PASS(_,
            nir,
            nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txd_cube_map = true,
               .lower_txd_clamp = true,
               .lower_tg4_offsets = true,
            });
   NIR_PASS(_, nir, pco_nir_lower_nonseamless_cube, data);
   NIR_PASS(_, nir, pco_nir_lower_tex_border, data);
   NIR_PASS(_, nir, pco_nir_lower_tex, data, ctx);
   NIR_PASS(_, nir, nir_opt_licm, licm_tex_state_filter);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      if (!internal && data->fs.uses.alpha_to_coverage)
         NIR_PASS(_, nir, pco_nir_lower_alpha_to_coverage);

      NIR_PASS(_,
               nir,
               nir_shader_intrinsics_pass,
               lower_tile_image,
               nir_metadata_control_flow,
               &data->fs);

      if (!internal && data->fs.unwritten_outputs)
         NIR_PASS(_, nir, pco_nir_write_back_outputs, &data->fs);

      nir_lower_blend_options blend_opts = data->fs.blend_opts;
      if (!internal && !PCO_DEBUG(NO_SOP))
         NIR_PASS(_, nir, pco_nir_lower_blend_sop, &data->fs, &blend_opts);

      NIR_PASS(_, nir, nir_lower_blend, &blend_opts);

      nir_opt_peephole_select_options peep_opts = {
         .limit = 0,
         .discard_ok = true,
      };
      NIR_PASS(_, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(_, nir, pco_nir_lower_interpolation, &data->fs);
      if (!internal)
         NIR_PASS(_,
                  nir,
                  pco_nir_lower_sample_mask_out,
                  data->fs.uses.partial_sample_mask ||
                     (data->fs.uses.multisampled &&
                      nir->info.fs.uses_sample_shading));
      NIR_PASS(_, nir, pco_nir_pfo, &data->fs);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
      NIR_PASS(_, nir, pco_nir_lower_fs_intrinsics);
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* If needed, duplicate the point size for xfb prior to it being clamped.
       */
      NIR_PASS(_, nir, pco_nir_point_size_xfb);

      NIR_PASS(_,
               nir,
               nir_lower_point_size,
               PVR_POINT_SIZE_RANGE_MIN,
               PVR_POINT_SIZE_RANGE_MAX);

      if (!internal)
         NIR_PASS(_, nir, pco_nir_point_size);

      NIR_PASS(_, nir, pco_nir_pvi, &data->vs);
      NIR_PASS(_, nir, pco_nir_lower_vs_intrinsics);
   }

   if (!nir->info.internal && PCO_DEBUG(PREAMBLE)) {
      NIR_PASS(_, nir, nir_opt_reassociate, nir_reassociate_scalar_math |
                                            nir_reassociate_cse_heuristic);

      NIR_PASS(_, nir, pco_nir_opt_preamble, data);
      NIR_PASS(_, nir, pco_nir_lower_preamble_to_scalar);
   }

   if (data->common.uses.usclib) {
      assert(ctx->usclib);

      nir_link_shader_functions(nir, ctx->usclib);
      NIR_PASS(_, nir, nir_inline_functions);
      nir_remove_non_entrypoints_or_preamble(nir);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_derefs);
      NIR_PASS(_,
               nir,
               nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp,
               NULL);
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_explicit_types,
               nir_var_shader_temp | nir_var_function_temp,
               glsl_get_cl_type_size_align);

      NIR_PASS(_, nir, nir_opt_idiv_const, 32);
      NIR_PASS(_,
               nir,
               nir_lower_idiv,
               &(nir_lower_idiv_options){
                  .allow_fp16 = false,
               });
   }

   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out,
            NULL,
            NULL);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   pco_nir_opt(ctx, nir, data, true);

   NIR_PASS(_, nir, nir_opt_vectorize_io, nir_var_shader_in, false);

   /* Special case for frag coords:
    * - x,y come from (non-consecutive) special regs - always scalar.
    * - z,w are iterated and driver will make sure they're consecutive.
    *   - TODO: keep scalar for now, but add pass to vectorize.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_,
               nir,
               nir_lower_io_to_scalar,
               nir_var_shader_in,
               frag_in_scalar_filter,
               nir);
   }

   pco_nir_opt(ctx, nir, data, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_lower_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool
lower_phi_with_undefs(nir_builder *b, nir_phi_instr *phi, UNUSED void *cb_data)
{
   bool progress = false;
   nir_foreach_phi_src (phi_src, phi) {
      if (nir_src_is_undef(phi_src->src)) {
         b->cursor = nir_after_block(phi_src->pred);
         nir_src_rewrite(&phi_src->src,
                         nir_imm_intN_t(b, 0, phi_src->src.ssa->bit_size));
         progress = true;
      }
   }

   return progress;
}

static bool
remat_load_const(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   if (instr->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *nconst = nir_instr_as_load_const(instr);

   if (list_is_singular(&nconst->def.uses))
      return false;

   nir_foreach_use_safe (src, &nconst->def) {
      nir_instr *use_instr = nir_src_use_instr(src);
      b->cursor = nir_before_instr(use_instr);

      nir_def *remat_const = nir_build_imm(b,
                                           nconst->def.num_components,
                                           nconst->def.bit_size,
                                           nconst->value);

      nir_src_rewrite(src, remat_const);
   }

   nir_instr_remove(instr);

   return true;
}
/**
 * \brief Runs post-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/* Reserves a shared register for each distinct 32-bit constant an ALU
 * instruction reads that has no constant register; the driver places them.
 * PCO_IMM_CONSTS caps the count (0: none).
 */
static void reserve_imm_consts(nir_shader *nir, pco_common_data *common)
{
   unsigned max = debug_get_num_option("PCO_IMM_CONSTS", PCO_MAX_IMM_CONSTS);
   max = MIN2(max, PCO_MAX_IMM_CONSTS);

   uint32_t vals[PCO_MAX_IMM_CONSTS];
   unsigned count = 0;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_load_const)
               continue;

            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.bit_size != 32)
               continue;

            bool alu_use = false;
            nir_foreach_use (src, &lc->def) {
               if (nir_src_use_instr(src)->type == nir_instr_type_alu) {
                  alu_use = true;
                  break;
               }
            }

            if (!alu_use)
               continue;

            for (unsigned c = 0; c < lc->def.num_components; ++c) {
               uint32_t val = lc->value[c].u32;
               if (pco_imm_has_const_reg(val))
                  continue;

               unsigned u;
               for (u = 0; u < count; ++u)
                  if (vals[u] == val)
                     break;

               if (u == count && count < max)
                  vals[count++] = val;
            }
         }
      }
   }

   common->imm_consts.range.count = count;
   common->imm_consts.used = 0;
}

void pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   bool internal = nir->info.internal;

   nir_move_options move_options = nir_move_const_undef | nir_move_copies |
                                   nir_move_comparisons | nir_move_alu;
   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   bool progress;
   do {
      progress = false;

      NIR_PASS(_, nir, nir_opt_algebraic_late);
      NIR_PASS(_, nir, pco_nir_lower_algebraic_late);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
   } while (progress);

   NIR_PASS(_, nir, nir_opt_uadd_carry, 32);

   pco_nir_opt(ctx, nir, data, false);

   NIR_PASS(_, nir, nir_lower_bit_size, lower_bit_size_cb, NULL);
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);

   /* Temporary: lower phi undefs to zero because at this stage we don't want to
    * lower *all* undefs to zero, but still want to avoid undefined behaviour...
    */
   nir_shader_phi_pass(nir,
                       lower_phi_with_undefs,
                       nir_metadata_control_flow,
                       NULL);

   NIR_PASS(_, nir, pco_nir_remat_global_addresses);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, false);
   NIR_PASS(_, nir, nir_opt_dce);

   progress = false;
   NIR_PASS(progress, nir, nir_opt_rematerialize_compares);
   if (progress)
      NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_trivialize_registers);

   if (!internal) {
      nir_shader_instructions_pass(nir,
                                   remat_load_const,
                                   nir_metadata_none,
                                   NULL);

      reserve_imm_consts(nir, &data->common);
   }

   /* Re-index everything. */
   nir_foreach_function_with_impl (_, impl, nir) {
      nir_index_blocks(impl);
      nir_index_instrs(impl);
      nir_index_ssa_defs(impl);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   gather_data(nir, data);

   if (pco_should_print_nir(nir)) {
      puts("after pco_postprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}
