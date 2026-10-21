/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_sync.c
 *
 * \brief PCO NIR sync-related passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_usclib.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

/** Context struct for barrier lowering. */
struct pco_barrier_ctx {
   bool *uses_usclib;
   unsigned cnt_seq_offset;
};

/**
 * \brief Lowers a barrier instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool
lower_barrier(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_barrier)
      return false;

   struct shader_info *info = &b->shader->info;

   mesa_scope exec_scope = nir_intrinsic_execution_scope(intr);

   unsigned wg_size = info->workgroup_size[0] * info->workgroup_size[1] *
                      info->workgroup_size[2];

   if (wg_size <= ROGUE_MAX_INSTANCES_PER_TASK || exec_scope == SCOPE_NONE ||
       exec_scope == SCOPE_SUBGROUP) {
      nir_instr_remove(&intr->instr);
      return true;
   }

   struct pco_barrier_ctx *ctx = cb_data;
   if (ctx->cnt_seq_offset == ~0) {
      ctx->cnt_seq_offset = info->shared_size;
      /* Reserve 2x 32-bit coeffs for the barrier and sequence counters. */
      info->shared_size += 2 * sizeof(uint32_t);
      info->zero_initialize_shared_memory = true;
   }

   unsigned counter_offset = ctx->cnt_seq_offset;
   unsigned sequence_offset = counter_offset + sizeof(uint32_t);

   unsigned num_slots = DIV_ROUND_UP(wg_size, ROGUE_MAX_INSTANCES_PER_TASK);

   b->cursor = nir_before_instr(&intr->instr);

   /* No USC mutex: on a multi-cluster core the sleeping tasks never woke.
    * Instance 0 of each task arrives atomically; the last bumps the sequence.
    */
   nir_def *count_addr = nir_imm_int(b, counter_offset);
   nir_def *seq_addr = nir_imm_int(b, sequence_offset);
   nir_def *zero = nir_imm_int(b, 0);

   nir_push_if(b, nir_ieq_imm(b, nir_load_instance_num_pco(b), 0));
   {
      /* Read the sequence before arriving, so its bump cannot be missed. */
      nir_def *seq = nir_shared_atomic(b,
                                       32,
                                       seq_addr,
                                       zero,
                                       .atomic_op = nir_atomic_op_iadd);
      nir_def *arrived = nir_shared_atomic(b,
                                           32,
                                           count_addr,
                                           nir_imm_int(b, 1),
                                           .atomic_op = nir_atomic_op_iadd);

      nir_push_if(b, nir_ieq_imm(b, arrived, num_slots - 1));
      {
         /* Last task: empty the count before releasing the others. */
         nir_shared_atomic(b,
                           32,
                           count_addr,
                           nir_imm_int(b, -(int)num_slots),
                           .atomic_op = nir_atomic_op_iadd);
         nir_shared_atomic(b,
                           32,
                           seq_addr,
                           nir_imm_int(b, 1),
                           .atomic_op = nir_atomic_op_iadd);
      }
      nir_push_else(b, NULL);
      {
         nir_loop *loop = nir_push_loop(b);
         {
            nir_def *cur = nir_shared_atomic(b,
                                             32,
                                             seq_addr,
                                             zero,
                                             .atomic_op = nir_atomic_op_iadd);
            nir_break_if(b, nir_ine(b, cur, seq));
         }
         nir_pop_loop(b, loop);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_instr_remove(&intr->instr);
   return true;
}

/**
 * \brief Barrier lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_barriers(nir_shader *shader, pco_data *data)
{
   struct pco_barrier_ctx ctx = {
      .uses_usclib = &data->common.uses.usclib,
      .cnt_seq_offset = ~0,
   };

   bool progress = nir_shader_intrinsics_pass(shader,
                                              lower_barrier,
                                              nir_metadata_none,
                                              &ctx);

   data->common.uses.barriers |= progress;

   return progress;
}

/* Waiting this many turns means the holder was killed inside its critical
 * section (a GPU reset); take the lock over so the word heals.
 */
#define CAS_LOCK_STEAL_TURNS (1U << 18)

/**
 * \brief Emits an atomic read-modify-write on global memory under a lock word.
 *
 * The DMA atomics have no compare-exchange and nothing 64-bit, and the USC
 * mutex does not exclude the tasks of one workgroup, so the load/op/store runs
 * under a lock word hashed from the address, taken with an MCU exchange. Each
 * turn, every waiting instance tries once; the winner loads, stores only on a
 * change, and releases in the same turn. Nobody holds a lock while waiting for
 * anything, so no instance, task or cluster can wait on one that cannot
 * proceed.
 *
 * \param[in] b NIR builder.
 * \param[in] addr Address of the word (lo, hi).
 * \param[in] op Atomic op.
 * \param[in] data Operand, or swap value for compare-exchange.
 * \param[in] compare Compare value, compare-exchange only.
 * \param[in] lock_base Address of the lock words.
 * \return The value the word held.
 */
static nir_def *emit_locked_atomic(nir_builder *b,
                                   nir_def *addr,
                                   nir_atomic_op op,
                                   nir_def *data,
                                   nir_def *compare,
                                   uint64_t lock_base)
{
   const unsigned bit_size = data->bit_size;
   assert(bit_size == 32 || bit_size == 64);

   nir_variable *done_var =
      nir_local_variable_create(b->impl, glsl_bool_type(), "cas_done");
   nir_variable *result_var =
      nir_local_variable_create(b->impl,
                                bit_size == 64 ? glsl_uint64_t_type()
                                               : glsl_uint_type(),
                                "cas_result");
   nir_variable *turn_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "cas_turn");

   nir_store_var(b, done_var, nir_imm_false(b), 0x1);
   nir_store_var(b, result_var, nir_imm_intN_t(b, 0, bit_size), 0x1);
   nir_store_var(b, turn_var, nir_imm_int(b, 0), 0x1);

   nir_def *addr_lo = nir_channel(b, addr, 0);
   nir_def *addr_hi = nir_channel(b, addr, 1);

   const unsigned word_shift = bit_size == 64 ? 3 : 2;
   nir_def *slot = nir_iand_imm(b,
                                nir_ushr_imm(b, addr_lo, word_shift),
                                PCO_CAS_LOCK_COUNT - 1);
   nir_def *lock_addr = nir_uadd64_32(b,
                                      nir_imm_int(b, (uint32_t)lock_base),
                                      nir_imm_int(b, lock_base >> 32),
                                      nir_ishl_imm(b, slot, 2));
   nir_def *lock_lo = nir_channel(b, lock_addr, 0);
   nir_def *lock_hi = nir_channel(b, lock_addr, 1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_break_if(b, nir_load_var(b, done_var));

      nir_def *turn = nir_iadd_imm(b, nir_load_var(b, turn_var), 1);
      nir_store_var(b, turn_var, turn, 0x1);

      nir_def *prev =
         nir_global_atomic_pco(b,
                               1,
                               nir_vec3(b, lock_lo, lock_hi, nir_imm_int(b, 1)),
                               .access = ACCESS_COHERENT,
                               .atomic_op = nir_atomic_op_xchg);
      nir_def *owned = nir_ior(b,
                               nir_ieq_imm(b, prev, 0),
                               nir_uge_imm(b, turn, CAS_LOCK_STEAL_TURNS));

      nir_push_if(b, owned);
      {
         nir_def *old = nir_dma_ld_pco(b, bit_size / 32, addr);
         if (bit_size == 64)
            old = nir_pack_64_2x32(b, old);

         nir_def *new;
         switch (op) {
         case nir_atomic_op_cmpxchg:
            new = nir_bcsel(b, nir_ieq(b, old, compare), data, old);
            break;
         case nir_atomic_op_xchg:
            new = data;
            break;
         default:
            new = nir_build_alu2(b, nir_atomic_op_to_alu(op), old, data);
            break;
         }

         /* An unchanged word is not written, so it cannot undo another
          * atomic's update of it.
          */
         nir_push_if(b, nir_ine(b, new, old));
         {
            nir_def *words =
               bit_size == 64 ? nir_unpack_64_2x32(b, new) : new;
            nir_def *comps[4] = { addr_lo, addr_hi };
            for (unsigned c = 0; c < words->num_components; c++)
               comps[2 + c] = nir_channel(b, words, c);

            /* idf: the store lands before the lock is released. */
            nir_dma_st_pco(b,
                           nir_vec(b, comps, 2 + words->num_components),
                           .flags = 1);
         }
         nir_pop_if(b, NULL);

         nir_global_atomic_pco(b,
                               1,
                               nir_vec3(b, lock_lo, lock_hi, nir_imm_int(b, 0)),
                               .access = ACCESS_COHERENT,
                               .atomic_op = nir_atomic_op_xchg);

         nir_store_var(b, result_var, old, 0x1);
         nir_store_var(b, done_var, nir_imm_true(b), 0x1);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, loop);

   return nir_load_var(b, result_var);
}

/* 64-bit atomics have no MCU op: all of them run under the lock words. */
static bool
lower_int64_atomic(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_global_atomic_2x32:
   case nir_intrinsic_global_atomic_swap_2x32:
      break;
   default:
      return false;
   }

   if (intr->def.bit_size != 64)
      return false;

   const uint64_t *lock_base = cb_data;
   assert(*lock_base);
   assert(intr->def.num_components == 1);

   b->cursor = nir_before_instr(&intr->instr);

   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   nir_def *addr;
   nir_def *data;
   nir_def *compare = NULL;
   if (intr->intrinsic == nir_intrinsic_ssbo_atomic ||
       intr->intrinsic == nir_intrinsic_ssbo_atomic_swap) {
      addr = nir_load_ssbo_address(b,
                                   2,
                                   32,
                                   intr->src[0].ssa,
                                   intr->src[1].ssa);
      data = intr->src[2].ssa;
      if (intr->intrinsic == nir_intrinsic_ssbo_atomic_swap) {
         compare = data;
         data = intr->src[3].ssa;
      }
   } else {
      addr = intr->src[0].ssa;
      data = intr->src[1].ssa;
      if (intr->intrinsic == nir_intrinsic_global_atomic_swap_2x32) {
         compare = data;
         data = intr->src[2].ssa;
      }
   }

   nir_def *res = emit_locked_atomic(b, addr, op, data, compare, *lock_base);
   nir_def_replace(&intr->def, res);
   return true;
}

struct usclib_atomic_state {
   pco_data *data;
   uint64_t cas_lock_addr;
};

static bool
lower_usclib_atomic(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_ssbo_atomic_swap &&
       intr->intrinsic != nir_intrinsic_global_atomic_swap_pco)
      return false;

   struct usclib_atomic_state *state = cb_data;
   bool *uses_usclib = &state->data->common.uses.usclib;

   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic == nir_intrinsic_ssbo_atomic_swap) {
      nir_def *buffer = intr->src[0].ssa;
      nir_def *offset = intr->src[1].ssa;
      nir_def *value = intr->src[2].ssa;
      nir_def *value_swap = intr->src[3].ssa;

      ASSERTED enum gl_access_qualifier access = nir_intrinsic_access(intr);
      ASSERTED unsigned num_components = intr->def.num_components;
      ASSERTED unsigned bit_size = intr->def.bit_size;
      assert(access & ACCESS_COHERENT);
      assert(num_components == 1 && bit_size == 32);

      nir_def *emulated;
      if (state->cas_lock_addr) {
         nir_def *addr = nir_load_ssbo_address(b, 2, 32, buffer, offset);
         emulated = emit_locked_atomic(b,
                                       addr,
                                       nir_atomic_op_cmpxchg,
                                       value_swap,
                                       value,
                                       state->cas_lock_addr);
      } else {
         *uses_usclib = true;
         emulated = usclib_emu_ssbo_atomic_comp_swap(b,
                                                     buffer,
                                                     offset,
                                                     value,
                                                     value_swap);
      }
      nir_def_rewrite_uses(&intr->def, emulated);
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_def *addr_data = intr->src[0].ssa;
   nir_def *addr = nir_channels(b, addr_data, BITFIELD_RANGE(0, 2));
   nir_def *value = nir_channel(b, addr_data, 2);
   nir_def *value_swap = nir_channel(b, addr_data, 3);

   ASSERTED unsigned num_components = intr->def.num_components;
   ASSERTED unsigned bit_size = intr->def.bit_size;
   assert(num_components == 1 && bit_size == 32);

   nir_def *emulated;
   if (state->cas_lock_addr) {
      emulated = emit_locked_atomic(b,
                                    addr,
                                    nir_atomic_op_cmpxchg,
                                    value_swap,
                                    value,
                                    state->cas_lock_addr);
   } else {
      *uses_usclib = true;
      emulated = usclib_emu_global_atomic_comp_swap(b, addr, value, value_swap);
   }
   nir_def_rewrite_uses(&intr->def, emulated);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_global_atomic_intrinsic(nir_builder *b,
                                          nir_intrinsic_instr *intrin,
                                          UNUSED void *data)
{
   nir_intrinsic_op op;
   bool is_swap = false;
   switch (intrin->intrinsic) {
   case nir_intrinsic_global_atomic_2x32:
      op = nir_intrinsic_global_atomic_pco;
      break;
   case nir_intrinsic_global_atomic_swap_2x32:
      op = nir_intrinsic_global_atomic_swap_pco;
      is_swap = true;
      break;
   default:
      return false;
   }

   nir_src *addr_src = &intrin->src[0];
   nir_src *data_src = &intrin->src[1];
   nir_src *data2_src;
   if (is_swap)
      data2_src = &intrin->src[2];

   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *new_src = nir_pad_vector(b, addr_src->ssa, is_swap ? 4 : 3);
   new_src = nir_vector_insert_imm(b, new_src, data_src->ssa, 2);
   if (is_swap)
      new_src = nir_vector_insert_imm(b, new_src, data2_src->ssa, 3);

   nir_intrinsic_instr *new_intrin = nir_intrinsic_instr_create(b->shader, op);
   new_intrin->num_components = intrin->num_components;
   nir_def_init(&new_intrin->instr,
                &new_intrin->def,
                intrin->def.num_components,
                intrin->def.bit_size);
   new_intrin->src[0] = nir_src_for_ssa(new_src);
   nir_intrinsic_set_access(new_intrin, nir_intrinsic_access(intrin));
   assert(nir_intrinsic_has_atomic_op(intrin));
   nir_intrinsic_set_atomic_op(new_intrin, nir_intrinsic_atomic_op(intrin));

   nir_builder_instr_insert(b, &new_intrin->instr);
   nir_def_rewrite_uses(&intrin->def, &new_intrin->def);
   nir_instr_remove(&intrin->instr);

   return true;
}

/**
 * \brief Atomics lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_atomics(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   bool progress = false;

   uint64_t lock_base = ctx->cas_lock_addr;
   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_int64_atomic,
                                          nir_metadata_none,
                                          &lock_base);
   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_global_atomic_intrinsic,
                                          nir_metadata_control_flow,
                                          NULL);
   struct usclib_atomic_state state = {
      .data = data,
      .cas_lock_addr = PCO_DEBUG(CAS_MUTEX) ? 0 : ctx->cas_lock_addr,
   };
   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_usclib_atomic,
                                          nir_metadata_none,
                                          &state);

   return progress;
}

struct subgroup_state {
   nir_variable *per_subgroup_var;
   nir_variable *per_invoc_var;
   nir_variable *per_invoc_hi_var;
   nir_variable *ballot_var;
};

static nir_variable *
subgroup_var(nir_shader *shader, struct subgroup_state *state, bool per_invoc)
{
   struct shader_info *info = &shader->info;

   unsigned num_invocations =
      info->workgroup_size[0] *
      info->workgroup_size[1] *
      info->workgroup_size[2];

   unsigned num_subgroups =
      DIV_ROUND_UP(num_invocations, ROGUE_MAX_INSTANCES_PER_TASK);

   if (!per_invoc) {
      /* Allocate a 32-bit var for each subgroup. */
      if (!state->per_subgroup_var) {
         const glsl_type *var_type =
            glsl_array_type(glsl_uint_type(), num_subgroups, 0);

         state->per_subgroup_var = nir_variable_create(shader,
                                                       nir_var_mem_shared,
                                                       var_type,
                                                       "per_subgroup_var");
      }

      return state->per_subgroup_var;
   }

   /* Allocate a 32-bit var for each subgroup invocation
    * aligned to the subgroup size.
    */
   if (!state->per_invoc_var) {
      unsigned num_invocations_aligned =
         ALIGN_POT(num_invocations, ROGUE_MAX_INSTANCES_PER_TASK);

      const glsl_type *var_type =
         glsl_array_type(glsl_uint_type(), num_invocations_aligned, 0);

      state->per_invoc_var = nir_variable_create(shader,
                                                 nir_var_mem_shared,
                                                 var_type,
                                                 "per_invoc_var");
   }

   return state->per_invoc_var;
}

/* High words of 64-bit reductions, laid out like the per-invocation var. */
static nir_variable *subgroup_hi_var(nir_shader *shader,
                                     struct subgroup_state *state)
{
   if (!state->per_invoc_hi_var) {
      const glsl_type *var_type = subgroup_var(shader, state, true)->type;
      state->per_invoc_hi_var = nir_variable_create(shader,
                                                    nir_var_mem_shared,
                                                    var_type,
                                                    "per_invoc_hi_var");
   }

   return state->per_invoc_hi_var;
}

/* A common store write can become visible to the other instances after
 * their next reads, so a writer spins until it reads its own value back.
 * The instances leave the loop together; bounded, as lanes racing on one
 * word with different values never all see their own.
 */
static void sg_store(nir_builder *b, nir_deref_instr *deref, nir_def *value)
{
   nir_store_deref_with_access(b, deref, value, 1, ACCESS_VOLATILE);

   nir_variable *tries =
      nir_local_variable_create(b->impl, glsl_uint_type(), "sg_store_tries");
   nir_store_var(b, tries, nir_imm_int(b, 0), 0x1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *n = nir_load_var(b, tries);
      nir_def *seen = nir_load_deref_with_access(b, deref, ACCESS_VOLATILE);
      nir_break_if(b, nir_ior(b, nir_ieq(b, seen, value), nir_uge_imm(b, n, 64)));
      nir_store_var(b, tries, nir_iadd_imm(b, n, 1), 0x1);
   }
   nir_pop_loop(b, loop);
}

static nir_def *
read_invocation_32(nir_builder *b,
                   nir_def *value,
                   nir_def *invoc,
                   struct subgroup_state *state)
{
   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   ROGUE_MAX_INSTANCES_PER_TASK);

   nir_variable *var = subgroup_var(b->shader, state, false);
   nir_deref_instr *deref = nir_build_deref_var(b, var);
   deref = nir_build_deref_array(b, deref, subgroup_id);

   nir_def *invocation_id = nir_load_instance_num_pco(b);

   nir_if *nif = nir_push_if(b, nir_ieq(b, invoc, invocation_id));
   {
      sg_store(b, deref, value);
   }
   nir_pop_if(b, nif);

   /* Retrieve the value. */
   return nir_load_deref(b, deref);
}

static nir_def *
lower_read_invocation(nir_builder *b,
                      nir_intrinsic_instr *intr,
                      struct subgroup_state *state)
{
   nir_def *value = intr->src[0].ssa;
   nir_def *invoc = intr->src[1].ssa;

   if (value->bit_size != 64)
      return read_invocation_32(b, value, invoc, state);

   /* The slots hold words: move 64-bit values in halves. */
   nir_def *lo = nir_unpack_64_2x32_split_x(b, value);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, value);
   return nir_pack_64_2x32_split(b,
                                 read_invocation_32(b, lo, invoc, state),
                                 read_invocation_32(b, hi, invoc, state));
}

static nir_def *ballot_slot(nir_builder *b)
{
   nir_def *subgroup_id = nir_udiv_imm(b,
                                       nir_load_local_invocation_index(b),
                                       ROGUE_MAX_INSTANCES_PER_TASK);
   return nir_iadd(b,
                   nir_imul_imm(b, subgroup_id, ROGUE_MAX_INSTANCES_PER_TASK),
                   nir_load_instance_num_pco(b));
}

/* Each lane owns one ballot slot, zero between ballots: zeroed by its lane at
 * entry and once read. Common store atomics lose updates.
 */
static nir_def *
emit_ballot(nir_builder *b, struct subgroup_state *state, nir_def *pred)
{
   if (!state->ballot_var) {
      struct shader_info *info = &b->shader->info;
      unsigned num_invocations_aligned =
         ALIGN_POT(info->workgroup_size[0] * info->workgroup_size[1] *
                      info->workgroup_size[2],
                   ROGUE_MAX_INSTANCES_PER_TASK);

      state->ballot_var =
         nir_variable_create(b->shader,
                             nir_var_mem_shared,
                             glsl_array_type(glsl_uint_type(),
                                             num_invocations_aligned,
                                             0),
                             "ballot_var");
   }

   nir_def *subgroup_base =
      nir_imul_imm(b,
                   nir_udiv_imm(b,
                                nir_load_local_invocation_index(b),
                                ROGUE_MAX_INSTANCES_PER_TASK),
                   ROGUE_MAX_INSTANCES_PER_TASK);
   nir_def *invocation_id = nir_load_instance_num_pco(b);

   nir_deref_instr *deref = nir_build_deref_var(b, state->ballot_var);
   nir_deref_instr *own = nir_build_deref_array(b, deref, ballot_slot(b));

   sg_store(b, own, nir_ishl(b, nir_b2i32(b, pred), invocation_id));

   nir_def *ballot = nir_imm_int(b, 0);
   for (unsigned i = 0; i < ROGUE_MAX_INSTANCES_PER_TASK; i++) {
      nir_deref_instr *slot =
         nir_build_deref_array(b, deref, nir_iadd_imm(b, subgroup_base, i));
      ballot = nir_ior(b, ballot, nir_load_deref(b, slot));
   }

   sg_store(b, own, nir_imm_int(b, 0));

   return ballot;
}

static nir_def *
lower_ballot(nir_builder *b,
             nir_intrinsic_instr *intr,
             struct subgroup_state *state)
{
   return emit_ballot(b, state, intr->src[0].ssa);
}

static inline nir_def *
reduction_op_init_val(nir_op reduction_op, nir_builder *b, unsigned bit_size)
{
   switch (reduction_op) {
   case nir_op_iadd:
   case nir_op_umax:
      return nir_imm_intN_t(b, 0, bit_size);

   case nir_op_imul:
      return nir_imm_intN_t(b, 1, bit_size);

   case nir_op_imin:
      return nir_imm_intN_t(b, u_intN_max(bit_size), bit_size);

   case nir_op_imax:
      return nir_imm_intN_t(b, u_intN_min(bit_size), bit_size);

   case nir_op_umin:
      return nir_imm_intN_t(b, u_uintN_max(bit_size), bit_size);

   case nir_op_iand:
      return nir_imm_boolN_t(b, true, bit_size);

   case nir_op_ior:
   case nir_op_ixor:
      return nir_imm_boolN_t(b, false, bit_size);

   case nir_op_fadd:
      return nir_imm_floatN_t(b, 0.0f, bit_size);

   case nir_op_fmul:
      return nir_imm_floatN_t(b, 1.0f, bit_size);

   case nir_op_fmin:
      return nir_imm_floatN_t(b, INFINITY, bit_size);

   case nir_op_fmax:
      return nir_imm_floatN_t(b, -INFINITY, bit_size);

   default:
      break;
   }

   UNREACHABLE("Unknown reduction op.");
}

static inline nir_def *
do_reduction_op(nir_builder *b, nir_op op, nir_def *accum, nir_def *value)
{
   switch (op) {
   case nir_op_iadd:
      return nir_iadd(b, accum, value);

   case nir_op_imul:
      return nir_imul(b, accum, value);

   case nir_op_umin:
      return nir_umin(b, accum, value);

   case nir_op_imin:
      return nir_imin(b, accum, value);

   case nir_op_umax:
      return nir_umax(b, accum, value);

   case nir_op_imax:
      return nir_imax(b, accum, value);

   case nir_op_iand:
      return nir_iand(b, accum, value);

   case nir_op_ior:
      return nir_ior(b, accum, value);

   case nir_op_ixor:
      return nir_ixor(b, accum, value);

   case nir_op_fadd:
      return nir_fadd(b, accum, value);

   case nir_op_fmul:
      return nir_fmul(b, accum, value);

   case nir_op_fmin:
      return nir_fmin(b, accum, value);

   case nir_op_fmax:
      return nir_fmax(b, accum, value);

   default:
      break;
   }

   UNREACHABLE("Unknown reduction op.");
}

static nir_def *
lower_reduction(nir_builder *b,
                nir_intrinsic_instr *intr,
                struct subgroup_state *state)
{
   nir_def *value = intr->src[0].ssa;

   nir_op reduction_op = nir_intrinsic_reduction_op(intr);

   /* F16 sums and products accumulate in F32, narrowed toward zero each
    * step like other F16 arithmetic here. */
   bool is_f16 = value->bit_size == 16;
   if (is_f16)
      value = nir_f2f32(b, value);

   unsigned bit_size = value->bit_size;
   assert(bit_size == 32 || bit_size == 64);
   bool is_64 = bit_size == 64;

   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   ROGUE_MAX_INSTANCES_PER_TASK);

   nir_def *invocation_id = nir_load_instance_num_pco(b);

   unsigned cluster_size = intr->intrinsic == nir_intrinsic_reduce ?
      nir_intrinsic_cluster_size(intr) :
      0;

   if (!cluster_size)
      cluster_size = ROGUE_MAX_INSTANCES_PER_TASK;

   assert(cluster_size <= ROGUE_MAX_INSTANCES_PER_TASK);

   nir_def *cluster_num = nir_udiv_imm(b, invocation_id, cluster_size);
   nir_def *cluster_id = nir_umod_imm(b, invocation_id, cluster_size);

   nir_variable *var = subgroup_var(b->shader, state, true);
   nir_deref_instr *deref = nir_build_deref_var(b, var);

   nir_def *reduction_base =
      nir_imul_imm(b, subgroup_id, ROGUE_MAX_INSTANCES_PER_TASK);

   nir_def *init_val = reduction_op_init_val(reduction_op, b, bit_size);

   nir_variable *i_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "reduction_iter");

   /* Slots of inactive lanes hold stale data; only active ones are summed. */
   nir_def *active = emit_ballot(b, state, nir_imm_true(b));
   nir_def *cluster_active =
      nir_ushr(b, active, nir_imul_imm(b, cluster_num, cluster_size));

   /* Have each running invocation store its value. */
   nir_deref_instr *deref_invoc =
      nir_build_deref_array(b,
                            deref,
                            nir_iadd(b, reduction_base, invocation_id));

   nir_deref_instr *deref_hi = NULL;
   if (is_64) {
      deref_hi = nir_build_deref_var(b, subgroup_hi_var(b->shader, state));
      sg_store(b, deref_invoc, nir_unpack_64_2x32_split_x(b, value));
      sg_store(b,
               nir_build_deref_array(b,
                                     deref_hi,
                                     nir_iadd(b, reduction_base, invocation_id)),
               nir_unpack_64_2x32_split_y(b, value));
   } else {
      sg_store(b, deref_invoc, value);
   }

   nir_def *cluster_base = nir_iadd(b,
                                    reduction_base,
                                    nir_imul_imm(b, cluster_num, cluster_size));

   /* Reset iterator. */
   nir_store_var(b, i_var, nir_imm_int(b, 0), 1);

   /* Create accumulator. */
   nir_variable *accum_var =
      nir_local_variable_create(b->impl,
                                is_64 ? glsl_uint64_t_type() : glsl_uint_type(),
                                "reduction_accum");
   nir_store_var(b, accum_var, init_val, 1);

   /* Perform reduction op and accumulate. */
   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, i_var);

      nir_def *break_cond;

      switch (intr->intrinsic) {
      case nir_intrinsic_reduce:
         break_cond = nir_uge_imm(b, i, cluster_size);
         break;

      case nir_intrinsic_inclusive_scan:
         break_cond = nir_uge(b, i, nir_iadd_imm(b, cluster_id, 1));
         break;

      case nir_intrinsic_exclusive_scan:
         break_cond = nir_uge(b, i, cluster_id);
         break;

      default:
         UNREACHABLE("Unexpected intrinsic.");
      }

      nir_break_if(b, break_cond);

      nir_def *accum = nir_load_var(b, accum_var);

      nir_def *invoc_index = nir_iadd(b, cluster_base, i);

      nir_deref_instr *deref_invoc =
         nir_build_deref_array(b, deref, invoc_index);

      nir_def *iter_value = nir_load_deref(b, deref_invoc);
      if (is_64) {
         nir_def *hi =
            nir_load_deref(b, nir_build_deref_array(b, deref_hi, invoc_index));
         iter_value = nir_pack_64_2x32_split(b, iter_value, hi);
      }

      nir_def *lane_active =
         nir_ine_imm(b, nir_iand_imm(b, nir_ushr(b, cluster_active, i), 1), 0);

      nir_def *step = do_reduction_op(b, reduction_op, accum, iter_value);
      if (is_f16)
         step = nir_f2f32(b, nir_f2f16_rtz(b, step));

      accum = nir_bcsel(b, lane_active, step, accum);

      nir_store_var(b, accum_var, accum, 1);

      nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, loop);

   nir_def *res = nir_load_var(b, accum_var);
   return is_f16 ? nir_f2f16_rtz(b, res) : res;
}

static nir_def *
lower_shuffle(nir_builder *b,
              nir_intrinsic_instr *intr,
              struct subgroup_state *state)
{
   nir_def *value = intr->src[0].ssa;
   nir_def *index = intr->src[1].ssa;

   unsigned bit_size = value->bit_size;
   assert(bit_size == 32);

   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   ROGUE_MAX_INSTANCES_PER_TASK);

   nir_def *invocation_id = nir_load_instance_num_pco(b);

   nir_variable *var = subgroup_var(b->shader, state, true);
   nir_deref_instr *deref = nir_build_deref_var(b, var);

   nir_def *subgroup_base =
      nir_imul_imm(b, subgroup_id, ROGUE_MAX_INSTANCES_PER_TASK);

   /* Have each running invocation store its value. */
   nir_deref_instr *deref_invoc =
      nir_build_deref_array(b,
                            deref,
                            nir_iadd(b, subgroup_base, invocation_id));

   sg_store(b, deref_invoc, value);

   /* Load the value from the specified invocation. */
   nir_def *invoc_index = nir_iadd(b, subgroup_base, index);

   deref_invoc = nir_build_deref_array(b, deref, invoc_index);

   nir_def *iter_value = nir_load_deref(b, deref_invoc);

   return iter_value;
}

static bool lower_subgroup_intrinsic(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     void *cb_data)
{
   const struct shader_info *info = &b->shader->info;
   struct subgroup_state *state = cb_data;
   nir_def *new_def;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      new_def = nir_imm_int(b, ROGUE_MAX_INSTANCES_PER_TASK);
      break;

   case nir_intrinsic_load_num_subgroups:
      new_def = nir_imm_int(b,
                            DIV_ROUND_UP(info->workgroup_size[0] *
                                            info->workgroup_size[1] *
                                            info->workgroup_size[2],
                                         ROGUE_MAX_INSTANCES_PER_TASK));
      break;

   case nir_intrinsic_load_subgroup_invocation:
      new_def = nir_load_instance_num_pco(b);
      break;

   case nir_intrinsic_load_subgroup_id:
      new_def = nir_udiv_imm(b,
                             nir_load_local_invocation_index(b),
                             ROGUE_MAX_INSTANCES_PER_TASK);
      break;

   case nir_intrinsic_read_invocation:
      new_def = lower_read_invocation(b, intr, state);
      break;

   case nir_intrinsic_first_invocation:
      /* The link register elect misses every lane in some divergent tasks. */
      if (b->shader->info.stage != MESA_SHADER_COMPUTE)
         return false;

      new_def = nir_find_lsb(b, emit_ballot(b, state, nir_imm_true(b)));
      break;

   case nir_intrinsic_ballot:
   case nir_intrinsic_ballot_relaxed:
      new_def = lower_ballot(b, intr, state);
      break;

   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      new_def = lower_reduction(b, intr, state);
      break;

   case nir_intrinsic_shuffle:
      new_def = lower_shuffle(b, intr, state);
      break;

   /* The hardware votes count lanes that already left a loop: ballot. */
   case nir_intrinsic_vote_any:
      new_def = nir_ine_imm(b, emit_ballot(b, state, intr->src[0].ssa), 0);
      break;

   case nir_intrinsic_vote_all:
      new_def = nir_ieq_imm(
         b, emit_ballot(b, state, nir_inot(b, intr->src[0].ssa)), 0);
      break;

   default:
      return false;
   }

   nir_def_rewrite_uses(&intr->def, new_def);
   nir_instr_remove(&intr->instr);
   assert(intr->def.num_components == 1);
   return true;
}

bool pco_nir_lower_subgroups(nir_shader *shader)
{
   assert(!shader->info.api_subgroup_size ||
          shader->info.api_subgroup_size == ROGUE_MAX_INSTANCES_PER_TASK);

   struct subgroup_state state = { 0 };
   bool progress = nir_shader_intrinsics_pass(shader,
                                              lower_subgroup_intrinsic,
                                              nir_metadata_none,
                                              &state);

   /* Ballot slots start at zero without a coefficient update task. */
   if (state.ballot_var) {
      nir_function_impl *impl = nir_shader_get_entrypoint(shader);
      nir_builder b = nir_builder_at(nir_before_impl(impl));

      nir_deref_instr *own =
         nir_build_deref_array(&b,
                               nir_build_deref_var(&b, state.ballot_var),
                               ballot_slot(&b));
      sg_store(&b, own, nir_imm_int(&b, 0));

      nir_progress(true, impl, nir_metadata_none);
   }

   return progress;
}
