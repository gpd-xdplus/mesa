/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_io.c
 *
 * \brief PCO NIR I/O lowering pass.
 */

#include "nir.h"
#include "nir_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/set.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

static inline bool is_inline_ubo(unsigned desc_set,
                                 unsigned binding,
                                 const pco_common_data *common)
{
   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   assert(desc_set_data->bindings && binding < desc_set_data->binding_count);

   const pco_binding_data *binding_data = &desc_set_data->bindings[binding];
   return binding_data->is_inline_ubo;
}

/**
 * \brief Lowers an I/O instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool
lower_io(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_store_shared:
      break;

   case nir_intrinsic_load_ubo: {
      const pco_common_data *common = cb_data;
      unsigned desc_set;
      unsigned binding;

      nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
      uint32_t packed_desc = nir_scalar_as_uint(scalar);

      pco_unpack_desc(packed_desc, &desc_set, &binding);

      if (!is_inline_ubo(desc_set, binding, common))
         return false;

      break;
   }

   default:
      return false;
   }

   nir_src *offset_src = nir_get_io_offset_src(intr);

   assert(!nir_intrinsic_has_base(intr) || !nir_intrinsic_base(intr));

   /* Byte offset to DWORD offset. */
   nir_src_rewrite(offset_src, nir_ushr_imm(b, offset_src->ssa, 2));

   return true;
}

/**
 * \brief I/O lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_io(nir_shader *shader, pco_data *data)
{
   pco_common_data *common = &data->common;
   bool progress = false;

   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_io,
                                          nir_metadata_control_flow,
                                          common);

   return progress;
}

static bool lower_shared_io_to_global(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      break;

   default:
      return false;
   }

   struct shader_info *info = &b->shader->info;
   unsigned local_size = info->workgroup_size[0] *
                         info->workgroup_size[1] *
                         info->workgroup_size[2];

   unsigned usc_slots = *((unsigned *)cb_data);
   assert(usc_slots);

   b->cursor = nir_before_instr(&intr->instr);

   /* A wg that fits inside a slot runs in one slot, so:
    *
    * wg_idx = (cluster_num * slots_per_cluster) + slot_num
    *
    * A larger one spans slots, and a cluster runs several at once: each takes
    * the region of its flattened workgroup ID, modulo the region count.
    */
   nir_def *wg_idx;
   if (local_size <= ROGUE_MAX_INSTANCES_PER_TASK) {
      wg_idx = nir_imul_imm(b, nir_load_cluster_num_pco(b), usc_slots);
      wg_idx = nir_iadd(b, wg_idx, nir_load_slot_num_pco(b));
   } else {
      nir_def *id = nir_load_workgroup_id(b);
      nir_def *num = nir_load_num_workgroups(b);
      wg_idx = nir_imul(b, nir_channel(b, id, 2), nir_channel(b, num, 1));
      wg_idx = nir_iadd(b, wg_idx, nir_channel(b, id, 1));
      wg_idx = nir_imul(b, wg_idx, nir_channel(b, num, 0));
      wg_idx = nir_iadd(b, wg_idx, nir_channel(b, id, 0));
      wg_idx = nir_umod_imm(b, wg_idx, PCO_GLOBAL_SHMEM_REGIONS);
   }

   nir_src *offset_src = nir_get_io_offset_src(intr);
   nir_def *shmem_buf_offset = nir_imul_imm(b, wg_idx, info->shared_size);
   nir_def *offset = nir_iadd(b, offset_src->ssa, shmem_buf_offset);

   nir_def *shared_base_ptr = nir_load_shared_base_ptr(b, 2, 32);
   nir_def *shared_base_ptr_lo = nir_channel(b, shared_base_ptr, 0);
   nir_def *shared_base_ptr_hi = nir_channel(b, shared_base_ptr, 1);
   nir_def *addr =
      nir_uadd64_32(b, shared_base_ptr_lo, shared_base_ptr_hi, offset);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared: {
      nir_def *repl =
         nir_load_global_2x32(b,
                              intr->def.num_components,
                              intr->def.bit_size,
                              addr,
                              .align_mul = nir_intrinsic_align_mul(intr),
                              .align_offset = nir_intrinsic_align_offset(intr));

      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   case nir_intrinsic_store_shared: {
      /* idf: each store lands before the next instruction, so a barrier's
       * arrival cannot overtake the data it publishes.
       */
      nir_def *value = intr->src[0].ssa;
      if (value->bit_size != 32 ||
          local_size > PCO_GLOBAL_SHMEM_IDF_MAX_LANES) {
         /* Write-through: write-back stores lose data between the tasks. */
         nir_store_global_2x32(b,
                               value,
                               addr,
                               .write_mask = nir_intrinsic_write_mask(intr),
                               .align_mul = nir_intrinsic_align_mul(intr),
                               .align_offset = nir_intrinsic_align_offset(intr),
                               .access = ACCESS_COHERENT);
         nir_instr_remove(&intr->instr);
         break;
      }

      unsigned mask = nir_intrinsic_write_mask(intr);
      if (mask == BITFIELD_MASK(value->num_components)) {
         nir_def *comps[NIR_MAX_VEC_COMPONENTS] = {
            nir_channel(b, addr, 0),
            nir_channel(b, addr, 1),
         };
         for (unsigned c = 0; c < value->num_components; c++)
            comps[2 + c] = nir_channel(b, value, c);
         nir_dma_st_pco(b,
                        nir_vec(b, comps, 2 + value->num_components),
                        .flags = 1);
         nir_instr_remove(&intr->instr);
         break;
      }

      u_foreach_bit (c, mask) {
         nir_def *caddr = nir_uadd64_32(b,
                                        nir_channel(b, addr, 0),
                                        nir_channel(b, addr, 1),
                                        nir_imm_int(b, c * 4));
         nir_dma_st_pco(b,
                        nir_vec3(b,
                                 nir_channel(b, caddr, 0),
                                 nir_channel(b, caddr, 1),
                                 nir_channel(b, value, c)),
                        .flags = 1);
      }

      nir_instr_remove(&intr->instr);
      break;
   }

   case nir_intrinsic_shared_atomic: {
      nir_def *data = intr->src[1].ssa;
      nir_def *repl =
         nir_global_atomic_2x32(b,
                                intr->def.bit_size,
                                addr,
                                data,
                                .atomic_op = nir_intrinsic_atomic_op(intr),
                                .access = nir_intrinsic_access(intr));

      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   case nir_intrinsic_shared_atomic_swap: {
      nir_def *data = intr->src[1].ssa;
      nir_def *data2 = intr->src[2].ssa;
      nir_def *repl =
         nir_global_atomic_swap_2x32(b,
                                     intr->def.bit_size,
                                     addr,
                                     data,
                                     data2,
                                     .atomic_op = nir_intrinsic_atomic_op(intr),
                                     .access = nir_intrinsic_access(intr));

      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   default:
      UNREACHABLE("Unexpected intrinsic.");
   }

   return true;
}

bool pco_nir_lower_shared_io_to_global(nir_shader *shader, unsigned usc_slots)
{
   return nir_shader_intrinsics_pass(shader,
                                     lower_shared_io_to_global,
                                     nir_metadata_control_flow,
                                     &usc_slots);
}

/* 64-bit data through a 2x32 address, as physical storage buffer pointers
 * produce, moves as twice the dwords.
 */
static bool split_global_2x32_64bit(nir_builder *b, nir_intrinsic_instr *intr)
{
   if (intr->intrinsic == nir_intrinsic_load_global_2x32) {
      if (intr->def.bit_size != 64)
         return false;

      const unsigned comps = intr->def.num_components;
      b->cursor = nir_after_instr(&intr->instr);
      intr->def.bit_size = 32;
      intr->def.num_components = comps * 2;
      intr->num_components = comps * 2;

      nir_def *narrow = &intr->def;
      nir_def *wide = nir_extract_bits(b, &narrow, 1, 0, comps, 64);
      nir_def_rewrite_uses_after(&intr->def, wide);
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_store_global_2x32) {
      nir_def *value = intr->src[0].ssa;
      if (value->bit_size != 64)
         return false;

      const unsigned comps = value->num_components;
      const unsigned mask = nir_intrinsic_write_mask(intr);
      unsigned wide_mask = 0;
      u_foreach_bit (c, mask)
         wide_mask |= 3u << (2 * c);

      b->cursor = nir_before_instr(&intr->instr);
      nir_src_rewrite(&intr->src[0],
                      nir_extract_bits(b, &value, 1, 0, comps * 2, 32));
      intr->num_components = comps * 2;
      nir_intrinsic_set_write_mask(intr, wide_mask);
      return true;
   }

   return false;
}

static bool lower_global_2x32(nir_builder *b,
                              nir_intrinsic_instr *intr,
                              UNUSED void *cb_data)
{
   nir_intrinsic_op op;
   unsigned addr_src = 0;
   enum gl_access_qualifier access = 0;

   if (split_global_2x32_64bit(b, intr))
      return true;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
      op = nir_intrinsic_load_global_2x32;
      break;

   case nir_intrinsic_load_global_constant:
      op = nir_intrinsic_load_global_2x32;
      access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
      break;

   case nir_intrinsic_store_global:
      op = nir_intrinsic_store_global_2x32;
      addr_src = 1;
      break;

   case nir_intrinsic_global_atomic:
      op = nir_intrinsic_global_atomic_2x32;
      break;

   case nir_intrinsic_global_atomic_swap:
      op = nir_intrinsic_global_atomic_swap_2x32;
      break;

   default:
      return false;
   }

   nir_def *addr = intr->src[addr_src].ssa;
   assert(addr->bit_size == 64 && addr->num_components == 1);

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[addr_src], nir_unpack_64_2x32(b, addr));

   intr->intrinsic = op;
   if (access)
      nir_intrinsic_set_access(intr, nir_intrinsic_access(intr) | access);

   split_global_2x32_64bit(b, intr);

   return true;
}

/**
 * \brief Lowers global memory access through 64-bit addresses to the 2x32
 * forms.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_global_2x32(nir_shader *shader)
{
   return nir_shader_intrinsics_pass(shader,
                                     lower_global_2x32,
                                     nir_metadata_control_flow,
                                     NULL);
}

/* Clones the ALU chain computing an address, up to a small budget. */
static nir_def *clone_addr_chain(nir_builder *b, nir_def *def, unsigned depth,
                                 unsigned *budget)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      if (!*budget)
         return def;
      --*budget;
      nir_instr *clone = nir_instr_clone(b->shader, instr);
      nir_builder_instr_insert(b, clone);
      return nir_instr_def(clone);
   }

   if (instr->type != nir_instr_type_alu || !depth || !*budget)
      return def;

   --*budget;
   nir_alu_instr *alu = nir_instr_as_alu(nir_instr_clone(b->shader, instr));
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      /* Not inserted yet: its sources join the use lists on insertion. */
      alu->src[i].src.ssa =
         clone_addr_chain(b, alu->src[i].src.ssa, depth - 1, budget);
   }

   nir_builder_instr_insert(b, &alu->instr);
   return &alu->def;
}

static int global_2x32_addr_src(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global_2x32:
   case nir_intrinsic_global_atomic_2x32:
   case nir_intrinsic_global_atomic_swap_2x32:
      return 0;
   case nir_intrinsic_store_global_2x32:
      return 1;
   default:
      return -1;
   }
}

/**
 * \brief Recomputes a global address shared by several accesses next to each
 * later access, so only its base stays live between them.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_remat_global_addresses(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader) {
      struct set *seen = _mesa_pointer_set_create(NULL);
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            int s = global_2x32_addr_src(intr);
            if (s < 0)
               continue;

            nir_def *addr = intr->src[s].ssa;
            if (nir_def_instr(addr)->type != nir_instr_type_alu ||
                list_is_singular(&addr->uses))
               continue;

            if (!_mesa_set_search(seen, addr)) {
               _mesa_set_add(seen, addr);
               continue;
            }

            unsigned budget = 12;
            b.cursor = nir_before_instr(instr);
            nir_def *clone = clone_addr_chain(&b, addr, 5, &budget);
            nir_src_rewrite(&intr->src[s], clone);
            progress = true;
         }
      }

      _mesa_set_destroy(seen, NULL);
      nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

/**
 * \brief Propagages coherent/volatile access qualifiers on deref intrinsics to
 *        the intrinsics respective nir_variable.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool prop_intr_access_to_vars(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      break;

   default:
      return false;
   }

   assert(nir_intrinsic_has_access(intr));

   struct util_dynarray *intrs = cb_data;

   nir_variable *var =
      nir_get_binding_variable(b->shader, nir_chase_binding(intr->src[0]));
   if (!var)
      return false;

   enum gl_access_qualifier intr_access = nir_intrinsic_access(intr);

   util_dynarray_append(intrs, intr);

   bool progress = false;

   if (intr_access & ACCESS_COHERENT) {
      var->data.access |= ACCESS_COHERENT;
      progress = true;
   }

   if (intr_access & ACCESS_VOLATILE) {
      var->data.access |= ACCESS_VOLATILE;
      progress = true;
   }

   return progress;
}

/**
 * \brief Access qualifier propagating pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \return True if the pass made progress.
 */
bool pco_nir_prop_access(nir_shader *shader)
{
   struct util_dynarray intrs = UTIL_DYNARRAY_INIT;

   bool progress = false;

   progress |= nir_shader_intrinsics_pass(shader,
                                          prop_intr_access_to_vars,
                                          nir_metadata_none,
                                          &intrs);

   /* Propagate coherent access qualifier from nir_variable's to their
    * respective deref intrinsics. Avoid propagating any other access
    * qualifiers that could have other effects.
    */
   util_dynarray_foreach (&intrs, nir_intrinsic_instr *, pintr) {
      nir_intrinsic_instr *intr = *pintr;

      nir_variable *var =
         nir_get_binding_variable(shader, nir_chase_binding(intr->src[0]));

      nir_intrinsic_set_access(intr,
                               nir_intrinsic_access(intr) | var->data.access);
      progress = true;
   }

   util_dynarray_fini(&intrs);

   return progress;
}
