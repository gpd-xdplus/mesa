/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * based in part on asahi driver which is:
 * Copyright 2022 Alyssa Rosenzweig
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_ra.c
 *
 * \brief PCO register allocator.
 */

#include "hwdef/rogue_hw_utils.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/register_allocate.h"
#include "util/set.h"
#include "util/sparse_array.h"
#include "util/u_dynarray.h"
#include "util/u_qsort.h"

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/** Live range of an SSA variable. */
struct live_range {
   unsigned start;
   unsigned end;
};

struct spill_rank {
   float score;
   unsigned index;
};

/* Highest score first, lowest index among equals: the order a repeated
 * best-of scan picks.
 */
static int cmp_spill_rank(const void *a, const void *b)
{
   const struct spill_rank *ra = a, *rb = b;

   if (ra->score != rb->score)
      return ra->score > rb->score ? -1 : 1;

   return ra->index < rb->index ? -1 : ra->index > rb->index ? 1 : 0;
}

static int cmp_live_start(const void *a, const void *b, void *data)
{
   const struct live_range *live_ranges = data;
   const unsigned sa = live_ranges[*(const unsigned *)a].start;
   const unsigned sb = live_ranges[*(const unsigned *)b].start;

   if (sa != sb)
      return sa < sb ? -1 : 1;

   const unsigned va = *(const unsigned *)a;
   const unsigned vb = *(const unsigned *)b;
   return va < vb ? -1 : va > vb;
}

/* A vec source or comp result that can share the registers of the vector at
 * the root of its vec nest, at an offset, instead of having its own; or the
 * result of a plain copy, sharing the registers of what it copies. */
enum coalesce_kind {
   COALESCE_NONE = 0,
   COALESCE_VEC_SRC,
   COALESCE_COMP_DST,
   COALESCE_COPY,
};

struct coalesce_cand {
   pco_ref root;
   unsigned offset;
   enum coalesce_kind kind;
};

/* The coalescing decisions of one allocation round, per SSA value. */
struct coalesce_plan {
   unsigned num_ssas;
   struct coalesce_cand *cands;
   /* Comp results, and vec sources another vec already coalesced. */
   BITSET_WORD *comps;
};

static inline const struct coalesce_cand *
plan_get(const struct coalesce_plan *plan, unsigned ssa)
{
   if (ssa >= plan->num_ssas || plan->cands[ssa].kind == COALESCE_NONE)
      return NULL;

   return &plan->cands[ssa];
}

enum pco_ra_ctx_state {
   PCO_RA_CTX_STATE_OPTIMAL,
   PCO_RA_CTX_STATE_MAXIMUM,
   PCO_RA_CTX_STATE_SPILLING,
   PCO_RA_CTX_STATE_DONE
};

typedef struct _pco_ra_ctx {
   enum pco_ra_ctx_state state;

   unsigned allocable_temps;
   unsigned allocable_vtxins;
   unsigned allocable_interns;

   unsigned temp_alloc_offset;
   unsigned spill_rounds;
   unsigned detach_rounds;
   /* Copies detached at the optimal budget, undone if it still fails. */
   struct util_dynarray *detach_log;
   bool retry_optimal;
   unsigned peak_live; /* Most values live at once, a lower bound on pressure. */
   unsigned spilled_temps;

   pco_ref spill_inst_addr_comps[2];
   pco_ref spill_addr_comps[2];
   pco_ref spill_data;
   pco_ref spill_addr;
   pco_ref spill_addr_data;
} pco_ra_ctx;

/**
 * \brief Checks if a vec has ssa sources that are referenced more than once.
 *
 * \param[in] vec Vec instruction.
 * \return True if the vec has ssa sources that are referenced more than once.
 */
static bool vec_has_repeated_ssas(pco_instr *vec)
{
   assert(vec->op == PCO_OP_VEC);

   pco_foreach_instr_src_ssa (psrc, vec) {
      pco_foreach_instr_src_ssa_from (psrc_inner, vec, psrc) {
         if (psrc_inner->val == psrc->val)
            return true;
      }
   }

   return false;
}

typedef struct _pco_use {
   pco_instr *instr;
   pco_ref *ref;
} pco_use;

static bool preproc_vecs(pco_func *func)
{
   bool progress = false;
   unsigned num_ssas = func->next_ssa;

   void *mem_ctx = ralloc_context(NULL);
   BITSET_WORD *multi_use_elems = rzalloc_array_size(mem_ctx,
                                                     sizeof(*multi_use_elems),
                                                     BITSET_WORDS(num_ssas));
   struct hash_table_u64 *elem_uses = _mesa_hash_table_u64_create(mem_ctx);

   bool needs_reindex = false;
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct util_dynarray *uses =
            _mesa_hash_table_u64_search(elem_uses, psrc->val);
         if (!uses) {
            uses = rzalloc_size(elem_uses, sizeof(*uses));
            util_dynarray_init(uses, uses);
            _mesa_hash_table_u64_insert(elem_uses, psrc->val, uses);
         }

         if (uses->size > 0)
            BITSET_SET(multi_use_elems, psrc->val);

         pco_use use = {
            .instr = instr,
            .ref = psrc,
         };
         util_dynarray_append(uses, use);
      }
   }

   unsigned b;
   BITSET_FOREACH_SET (b, multi_use_elems, num_ssas) {
      struct util_dynarray *uses = _mesa_hash_table_u64_search(elem_uses, b);

      pco_instr *producer = NULL;
      pco_ref var;
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            if (pdest->val == b) {
               producer = instr;
               var = *pdest;
               break;
            }
         }

         if (producer)
            break;
      }
      assert(producer);

      pco_builder b =
         pco_builder_create(func, pco_cursor_after_instr(producer));

      util_dynarray_foreach (uses, pco_use, use) {
         b.cursor = pco_cursor_before_instr(use->instr);
         if (pco_ref_get_chans(var) <= 4) {
            pco_ref dest = pco_ref_new_ssa_clone(func, var);
            pco_mbyp(&b,
                     dest,
                     var,
                     .exec_cnd = pco_instr_has_exec_cnd(producer)
                                    ? pco_instr_get_exec_cnd(producer)
                                    : PCO_EXEC_CND_E1_ZX,
                     .rpt = pco_ref_get_chans(var));
            *use->ref = dest;
            /* The copy must be seen to write before the vec in live ranges. */
            needs_reindex = true;
         } else {
            assert(use->instr->op == PCO_OP_VEC && producer->op == PCO_OP_VEC);

            pco_instr *instr =
               pco_instr_create(func,
                                1,
                                use->instr->num_srcs + producer->num_srcs - 1);
            instr->op = PCO_OP_VEC;

            instr->dest[0] = use->instr->dest[0];

            unsigned num_srcs = 0;
            for (unsigned s = 0; s < use->instr->num_srcs; ++s) {
               if (&use->instr->src[s] != use->ref) {
                  instr->src[num_srcs++] = use->instr->src[s];
               } else {
                  for (unsigned t = 0; t < producer->num_srcs; ++t)
                     instr->src[num_srcs++] = producer->src[t];
               }
            }

            pco_instr_set_exec_cnd(instr, pco_instr_get_exec_cnd(use->instr));
            pco_builder_insert_instr(&b, instr);

            pco_instr_delete(use->instr);
            needs_reindex = true;
         }
         progress = true;
      }
   }

   ralloc_free(mem_ctx);

   if (needs_reindex)
      pco_index(func->parent_shader, false);

   return progress;
}

typedef struct _pco_copy {
   pco_ref src;
   pco_ref dest;
   bool s1;

   bool done;
} pco_copy;

static inline bool
copy_blocked(pco_copy *copy, unsigned *temp_use_counts, unsigned lowest_temp)
{
   return temp_use_counts[pco_ref_get_temp(copy->dest) - lowest_temp] > 0;
}

static inline void
do_copy(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   if (copy->s1)
      pco_movs1(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
   else
      pco_mbyp(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
}

static inline void
do_swap(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   assert(!copy->s1);

   pco_mbyp2(b,
             copy->dest,
             pco_ref_reset_mods(copy->src),
             copy->src,
             copy->dest,
             .exec_cnd = exec_cnd);
}

static void emit_copies(pco_builder *b,
                        struct util_dynarray *copies,
                        enum pco_exec_cnd exec_cnd,
                        unsigned highest_temp,
                        unsigned lowest_temp)
{
   unsigned temp_range = highest_temp - lowest_temp + 1;
   unsigned *temp_use_counts =
      rzalloc_array_size(NULL, sizeof(*temp_use_counts), temp_range);
   pco_copy **temp_writes =
      rzalloc_array_size(NULL, sizeof(*temp_writes), temp_range);

   util_dynarray_foreach (copies, pco_copy, copy) {
      if (pco_ref_is_temp(copy->src))
         ++temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

      temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = copy;
   }

   bool progress = true;
   while (progress) {
      progress = false;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (!copy->done && !copy_blocked(copy, temp_use_counts, lowest_temp)) {
            copy->done = true;
            progress = true;
            do_copy(b, exec_cnd, copy);

            if (pco_ref_is_temp(copy->src))
               --temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

            temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = NULL;
         }
      }

      if (progress)
         continue;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (copy->done)
            continue;

         if (pco_refs_are_equal(copy->src, copy->dest, true)) {
            copy->done = true;
            continue;
         }

         do_swap(b, exec_cnd, copy);
         copy->src = pco_ref_reset_mods(copy->src);

         util_dynarray_foreach (copies, pco_copy, blocking) {
            if (blocking->done)
               continue;

            if (pco_ref_is_temp(blocking->src) &&
                pco_ref_get_temp(blocking->src) >=
                   pco_ref_get_temp(copy->dest) &&
                pco_ref_get_temp(blocking->src) <
                   (pco_ref_get_temp(copy->dest) + 1)) {
               blocking->src = pco_ref_offset(blocking->src,
                                              pco_ref_get_temp(copy->src) -
                                                 pco_ref_get_temp(copy->dest));
            }
         }

         copy->done = true;
      }
   }

   util_dynarray_foreach (copies, pco_copy, copy) {
      assert(copy->done);
   }

   ralloc_free(temp_writes);
   ralloc_free(temp_use_counts);
}

static void setup_spill_base(pco_shader *shader,
                             pco_ref spill_inst_addr_comps[2])
{
   pco_func *entry = pco_entrypoint(shader);
   pco_block *first_block = pco_func_first_block(entry);
   pco_builder b =
      pco_builder_create(entry, pco_cursor_before_block(first_block));

   assert(shader->data.common.spill_info.count > 0);
   unsigned base_addr_lo_idx = shader->data.common.spill_info.start;
   unsigned base_addr_hi_idx = shader->data.common.spill_info.start + 1;
   unsigned block_size_idx = shader->data.common.spill_info.start + 2;

   pco_ref base_addr_lo = pco_ref_hwreg(base_addr_lo_idx, PCO_REG_CLASS_SHARED);
   pco_ref base_addr_hi = pco_ref_hwreg(base_addr_hi_idx, PCO_REG_CLASS_SHARED);
   pco_ref block_size = pco_ref_hwreg(block_size_idx, PCO_REG_CLASS_SHARED);
   pco_ref local_addr_inst_num =
      pco_ref_hwreg(PCO_SR_LOCAL_ADDR_INST_NUM, PCO_REG_CLASS_SPEC);

   pco_imadd64(&b,
               spill_inst_addr_comps[0],
               spill_inst_addr_comps[1],
               block_size,
               local_addr_inst_num,
               base_addr_lo,
               base_addr_hi,
               pco_ref_null());
}

/* A spilled SSA value or vreg: vregs have several defs, each stores. */
static inline bool spill_ref_is(const pco_ref *ref, unsigned index, bool vreg)
{
   return (vreg ? pco_ref_is_vreg(*ref) : pco_ref_is_ssa(*ref)) &&
          ref->val == index;
}

/* Spill stores read the def's result: a DRC op's result needs its wait
 * first, and the scheduler may have sunk that wait to a later use.
 */
static pco_cursor spill_store_cursor(pco_func *func, pco_instr *def)
{
   pco_instr *next_instr = pco_next_instr(def);
   if (next_instr && next_instr->op == PCO_OP_WDF)
      return pco_cursor_after_instr(next_instr);

   pco_foreach_instr_src (psrc, def) {
      if (!pco_ref_is_drc(*psrc))
         continue;

      pco_builder b = pco_builder_create(func, pco_cursor_after_instr(def));
      pco_wdf(&b, *psrc);
      return b.cursor;
   }

   return pco_cursor_after_instr(def);
}

/* An instruction of the store sequence a spilled def is followed by: the
 * address goes through the address registers, a reload's through the data
 * register, so a following reload is not crossed.
 */
static bool is_spill_store_code(const pco_instr *instr, const pco_ra_ctx *ctx)
{
   switch (instr->op) {
   case PCO_OP_WDF:
      return true;

   case PCO_OP_ST32:
      return pco_refs_are_equal(instr->src[0], ctx->spill_data, true);

   case PCO_OP_MBYP:
      return pco_refs_are_equal(instr->dest[0], ctx->spill_data, true);

   case PCO_OP_MOVI32:
   case PCO_OP_IMADD64:
      return pco_refs_are_equal(instr->dest[0], ctx->spill_addr_comps[0], true);

   default:
      return false;
   }
}

/* Spill code for one value at one instruction: a store after each def, a
 * reload before each read.
 */
static void spill_instr(pco_instr *instr, unsigned spill_index, bool vreg,
                        unsigned spill_offset, pco_func *func, pco_ra_ctx *ctx)
{
   pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
   /* Spill code in a predicated body must be predicated like it. */
   enum pco_exec_cnd cnd = pco_instr_has_exec_cnd(instr)
                              ? pco_instr_get_exec_cnd(instr)
                              : PCO_EXEC_CND_E1_ZX;
   pco_foreach_instr_dest (pdest, instr) {
      if (!spill_ref_is(pdest, spill_index, vreg))
         continue;

      bool shared = false;
      pco_foreach_instr_dest (pother, instr) {
         if (pother != pdest &&
             pco_refs_are_equal(*pother, ctx->spill_data, true))
            shared = true;
      }

      if (shared) {
         /* Another def already stores from the data register: this one
          * keeps its own value and copies it in after that store.
          */
         pco_ref fresh = pco_ref_new_ssa_clone(func, *pdest);
         pco_ref_xfer_mods(&fresh, pdest, false);
         *pdest = fresh;

         pco_instr *last = instr;
         for (pco_instr *it = pco_next_instr(last);
              it && it->parent_block == instr->parent_block &&
              is_spill_store_code(it, ctx);
              it = pco_next_instr(last)) {
            last = it;
         }

         b.cursor = pco_cursor_after_instr(last);
         pco_mbyp(&b, ctx->spill_data, fresh, .exec_cnd = cnd);
      } else {
         pco_ref spilled = ctx->spill_data;
         pco_ref_xfer_mods(&spilled, pdest, false);
         *pdest = spilled;

         b.cursor = spill_store_cursor(func, instr);
      }

      /* The address is built after the def: the instruction may still
       * read a value reloaded into the data register. */
      pco_ref imm_off = pco_ref_imm32(spill_offset);
      pco_movi32(&b, ctx->spill_addr_comps[0], imm_off, .exec_cnd = cnd);
      pco_imadd64(&b,
                  ctx->spill_addr_comps[0],
                  ctx->spill_addr_comps[1],
                  ctx->spill_addr_comps[0],
                  pco_4,
                  ctx->spill_inst_addr_comps[0],
                  ctx->spill_inst_addr_comps[1],
                  pco_ref_null(),
                  .exec_cnd = cnd);

      pco_st32(&b,
               ctx->spill_data,
               pco_ref_drc(PCO_DRC_0),
               pco_ref_imm8(1),
               ctx->spill_addr_data,
               pco_ref_null(),
               .exec_cnd = cnd,
               .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH);

      pco_wdf(&b, pco_ref_drc(PCO_DRC_0));

      break;
   }

   b.cursor = pco_cursor_before_instr(instr);
   pco_ref reload = pco_ref_null();
   pco_foreach_instr_src (pdest, instr) {
      if (!spill_ref_is(pdest, spill_index, vreg))
         continue;

      if (pco_ref_is_null(reload)) {
         pco_ref imm_off = pco_ref_imm32(spill_offset);
         pco_movi32(&b, ctx->spill_data, imm_off, .exec_cnd = cnd);
         pco_imadd64(&b,
                     ctx->spill_addr_comps[0],
                     ctx->spill_addr_comps[1],
                     ctx->spill_data,
                     pco_4,
                     ctx->spill_inst_addr_comps[0],
                     ctx->spill_inst_addr_comps[1],
                     pco_ref_null(),
                     .exec_cnd = cnd);

         pco_ld(&b,
                ctx->spill_data,
                pco_ref_drc(PCO_DRC_0),
                pco_ref_imm8(1),
                ctx->spill_addr,
                .exec_cnd = cnd,
                .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);

         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));

         /* Its own value: an instruction may read several spilled
          * values, and every reload comes back through the data register.
          */
         reload = pco_ref_new_ssa_clone(func, *pdest);
         pco_mbyp(&b, reload, ctx->spill_data, .exec_cnd = cnd);
      }

      pco_ref use = reload;
      pco_ref_xfer_mods(&use, pdest, false);
      *pdest = use;
   }
}

/* Spills a batch of values in one sweep of the function, with the same code
 * as spilling them one by one in order: at an instruction the values are
 * taken in pick order.
 */
static void spill_batch(const unsigned *nodes, unsigned count,
                        unsigned num_ssas, unsigned num_vregs, pco_func *func,
                        pco_ra_ctx *ctx)
{
   if (!count)
      return;

   /* Pick order plus one, by SSA index and by vreg index. */
   unsigned *order_ssa = calloc(num_ssas, sizeof(*order_ssa));
   unsigned *order_vreg = calloc(num_vregs, sizeof(*order_vreg));
   unsigned *offsets = malloc(count * sizeof(*offsets));
   for (unsigned i = 0; i < count; ++i) {
      offsets[i] = ctx->spilled_temps++;
      if (nodes[i] >= num_ssas)
         order_vreg[nodes[i] - num_ssas] = i + 1;
      else
         order_ssa[nodes[i]] = i + 1;
   }

   struct util_dynarray hits = UTIL_DYNARRAY_INIT;
   pco_foreach_instr_in_func (instr, func) {
      util_dynarray_clear(&hits);

#define SPILL_HIT(ref)                                                        \
   do {                                                                       \
      unsigned _o = 0;                                                        \
      if (pco_ref_is_ssa(*(ref)) && (ref)->val < num_ssas)                    \
         _o = order_ssa[(ref)->val];                                          \
      else if (pco_ref_is_vreg(*(ref)) && (ref)->val < num_vregs)             \
         _o = order_vreg[(ref)->val];                                         \
      if (_o)                                                                 \
         *(unsigned *)util_dynarray_grow(&hits, unsigned, 1) = _o - 1;                     \
   } while (0)

      pco_foreach_instr_dest (pdest, instr)
         SPILL_HIT(pdest);
      pco_foreach_instr_src (psrc, instr)
         SPILL_HIT(psrc);
#undef SPILL_HIT

      unsigned num_hits = util_dynarray_num_elements(&hits, unsigned);
      if (!num_hits)
         continue;

      unsigned *h = util_dynarray_begin(&hits);
      for (unsigned i = 1; i < num_hits; ++i) {
         for (unsigned j = i; j > 0 && h[j - 1] > h[j]; --j) {
            unsigned t = h[j];
            h[j] = h[j - 1];
            h[j - 1] = t;
         }
      }

      for (unsigned i = 0; i < num_hits; ++i) {
         if (i && h[i] == h[i - 1])
            continue;

         unsigned node = nodes[h[i]];
         bool vreg = node >= num_ssas;
         spill_instr(instr,
                     vreg ? node - num_ssas : node,
                     vreg,
                     offsets[h[i]],
                     func,
                     ctx);
      }
   }
   util_dynarray_fini(&hits);

   free(offsets);
   free(order_vreg);
   free(order_ssa);
}

/* Emits the address of spill slot \p slot into the address registers. */
static void spill_slot_addr(pco_builder *b,
                            pco_ra_ctx *ctx,
                            unsigned slot,
                            enum pco_exec_cnd cnd)
{
   pco_movi32(b, ctx->spill_addr_comps[0], pco_ref_imm32(slot), .exec_cnd = cnd);
   pco_imadd64(b,
               ctx->spill_addr_comps[0],
               ctx->spill_addr_comps[1],
               ctx->spill_addr_comps[0],
               pco_4,
               ctx->spill_inst_addr_comps[0],
               ctx->spill_inst_addr_comps[1],
               pco_ref_null(),
               .exec_cnd = cnd);
}

/* A whole vector reload: one burst load per 16 slots. */
#define SPILL_VEC_BURST 16

/* Spills a vector channel by channel: the def keeps its registers and stores
 * each channel right after it. A component's readers reload its channel, each
 * right before it reads; a whole read reloads every channel into a fresh
 * vector, pinned.
 */
static void spill_vector(unsigned index,
                         unsigned chans,
                         bool comp_only,
                         pco_func *func,
                         pco_ra_ctx *ctx)
{
   unsigned base = ctx->spilled_temps;
   ctx->spilled_temps += chans;

   /* Component results become spilled scalars in the vector's slots. */
   const unsigned num_ssas = func->next_ssa;
   unsigned *comp_slot = calloc(num_ssas, sizeof(*comp_slot));
   pco_foreach_instr_in_func_safe (instr, func) {
      if (instr->op == PCO_OP_COMP && pco_ref_is_ssa(instr->src[0]) &&
          instr->src[0].val == index) {
         comp_slot[instr->dest[0].val] =
            base + pco_ref_get_imm(instr->src[1]) + 1;
         pco_instr_delete(instr);
      }
   }

   /* Reads first, so the stores' own component reads stay as they are. */
   pco_foreach_instr_in_func_safe (instr, func) {
      enum pco_exec_cnd cnd = pco_instr_has_exec_cnd(instr)
                                 ? pco_instr_get_exec_cnd(instr)
                                 : PCO_EXEC_CND_E1_ZX;

      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val < num_ssas && comp_slot[psrc->val]) {
            unsigned d = psrc->val;
            spill_instr(instr, d, false, comp_slot[d] - 1, func, ctx);
         }
      }

      if (comp_only)
         continue;

      pco_ref vec = pco_ref_null();
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != index)
            continue;

         if (pco_ref_is_null(vec)) {
            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            unsigned num_parts = DIV_ROUND_UP(chans, SPILL_VEC_BURST);
            pco_ref parts[DIV_ROUND_UP(32, SPILL_VEC_BURST)];
            assert(num_parts <= ARRAY_SIZE(parts));
            vec = pco_ref_new_ssa(func, pco_ref_get_bits(*psrc), chans);
            for (unsigned p = 0; p < num_parts; ++p) {
               unsigned n = MIN2(chans - p * SPILL_VEC_BURST, SPILL_VEC_BURST);
               parts[p] = num_parts == 1
                             ? vec
                             : pco_ref_new_ssa(func, pco_ref_get_bits(*psrc), n);
               spill_slot_addr(&b, ctx, base + p * SPILL_VEC_BURST, cnd);
               pco_ld(&b,
                      parts[p],
                      pco_ref_drc(PCO_DRC_0),
                      pco_ref_imm8(n),
                      ctx->spill_addr,
                      .exec_cnd = cnd,
                      .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);
               pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
            }
            if (num_parts > 1)
               pco_vec(&b, vec, num_parts, parts, .exec_cnd = cnd);
         }

         pco_ref reload = vec;
         pco_ref_xfer_mods(&reload, psrc, false);
         *psrc = reload;
      }
   }

   free(comp_slot);

   /* Then the def: store every channel once it has landed. */
   pco_foreach_instr_in_func (instr, func) {
      enum pco_exec_cnd cnd = pco_instr_has_exec_cnd(instr)
                                 ? pco_instr_get_exec_cnd(instr)
                                 : PCO_EXEC_CND_E1_ZX;
      bool found = false;
      pco_ref def = pco_ref_null();
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val != index)
            continue;

         def = *pdest;
         found = true;
         break;
      }
      if (!found)
         continue;

      pco_builder b = pco_builder_create(func, spill_store_cursor(func, instr));

      for (unsigned k = 0; k < chans; ++k) {
         pco_ref c = pco_ref_new_ssa32(func);
         pco_comp(&b, c, def, pco_ref_val16(k));
         pco_mbyp(&b, ctx->spill_data, c, .exec_cnd = cnd);
         spill_slot_addr(&b, ctx, base + k, cnd);
         pco_st32(&b,
                  ctx->spill_data,
                  pco_ref_drc(PCO_DRC_0),
                  pco_ref_imm8(1),
                  ctx->spill_addr_data,
                  pco_ref_null(),
                  .exec_cnd = cnd,
                  .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH);
         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
      }
      break;
   }
}

static inline bool is_block_end_ctrl(const pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_CNDST:
   case PCO_OP_CNDEF:
   case PCO_OP_CNDSM:
   case PCO_OP_CNDLT:
   case PCO_OP_CNDEND:
   case PCO_OP_BR:
      return true;

   default:
      return false;
   }
}

/**
 * \brief Gives a comp result registers of its own: a copy of the channel,
 * read by every reader of the result instead.
 *
 * \param[in,out] func PCO function.
 * \param[in] comp Comp instruction.
 * \param[in] vdef Instruction defining the vector.
 * \param[in,out] log Inserted copies, or NULL.
 * \return True if the copy was inserted.
 */
static bool detach_comp(pco_func *func,
                        pco_instr *comp,
                        pco_instr *vdef,
                        struct util_dynarray *log)
{
   /* Copy right before the first reader in this block: past the wait. */
   pco_ref d = comp->dest[0];
   pco_instr *first = NULL;
   list_for_each_entry_from (pco_instr, it, comp, &comp->parent_block->instrs,
                             link) {
      if (it == comp)
         continue;

      pco_foreach_instr_src_ssa (psrc, it) {
         if (psrc->val == d.val) {
            first = it;
            break;
         }
      }

      if (first)
         break;
   }

   pco_cursor cursor;
   if (first) {
      cursor = pco_cursor_before_instr(first);
   } else {
      /* Read only in later blocks: copy at the end of this one, once an
       * asynchronous result has been waited for here.
       */
      if (vdef->parent_block != comp->parent_block)
         return false;

      pco_ref drc = pco_ref_null();
      pco_foreach_instr_src (psrc, vdef) {
         if (pco_ref_is_drc(*psrc))
            drc = *psrc;
      }

      if (!pco_ref_is_null(drc)) {
         bool waited = false;
         list_for_each_entry_from (pco_instr, it, vdef,
                                   &vdef->parent_block->instrs, link) {
            if (it->op == PCO_OP_WDF &&
                pco_refs_are_equal(it->src[0], drc, true)) {
               waited = true;
            }
         }

         if (!waited)
            return false;
      }

      /* Before the mask updates and branch that end the block: after them
       * the copy would run under the next region's mask.
       */
      pco_instr *last = pco_last_instr(comp->parent_block);
      while (last && last != comp && is_block_end_ctrl(last))
         last = pco_prev_instr(last);

      if (!last || last == comp)
         return false;

      cursor = pco_cursor_after_instr(last);
   }

   pco_builder b = pco_builder_create(func, cursor);
   pco_ref copy = pco_ref_new_ssa(func, pco_ref_get_bits(d), 1);
   pco_instr *mov = pco_mov(&b, copy, pco_ref_chans(d, 1));
   if (log)
      util_dynarray_append(log, mov);

   pco_foreach_instr_in_func (it, func) {
      if (it == mov)
         continue;

      pco_foreach_instr_src_ssa (psrc, it) {
         if (psrc->val == d.val)
            psrc->val = copy.val;
      }
   }

   return true;
}

/* Rounds that detach coalesced values before spilling takes over. */
#define RA_MAX_DETACH_ROUNDS 32
/* Detach rounds at the optimal budget, and how far over it they start. */
#define RA_MAX_TIGHTEN_ROUNDS 8
#define RA_TIGHTEN_MARGIN 16
/* What a spill reload costs in detach copies: an address, a load, a wait. */
#define DETACH_COPY_WEIGHT 16.0f
/* How much a vector's relief per reload must exceed the best scalar's. */
#define SPILL_VECTOR_MARGIN 2.0f

struct detach_rank {
   float score;
   unsigned root;
};

static int cmp_detach_rank(const void *a, const void *b)
{
   const struct detach_rank *ra = a, *rb = b;

   if (ra->score != rb->score)
      return ra->score > rb->score ? -1 : 1;

   return ra->root < rb->root ? -1 : ra->root > rb->root ? 1 : 0;
}

static inline bool is_copy(const pco_instr *instr)
{
   return instr && (instr->op == PCO_OP_MBYP || instr->op == PCO_OP_MOV);
}

/* Gives a vec source registers of its own: a copy right before the vec
 * takes its place there, so the source is no longer held in the vector.
 */
static void detach_vec_src(pco_func *func,
                           pco_instr *vec,
                           unsigned ssa,
                           struct util_dynarray *log)
{
   pco_foreach_instr_src_ssa (psrc, vec) {
      if (psrc->val != ssa)
         continue;

      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(vec));
      pco_ref copy = pco_ref_new_ssa_clone(func, *psrc);
      pco_instr *mbyp = pco_mbyp(&b,
                                 copy,
                                 *psrc,
                                 .exec_cnd = pco_instr_get_exec_cnd(vec),
                                 .rpt = pco_ref_get_chans(*psrc));
      if (log)
         util_dynarray_append(log, mbyp);

      *psrc = copy;
      return;
   }
}

/* Removes logged detach copies, newest first: their readers read the
 * copied value again. */
static void undo_detaches(pco_func *func, struct util_dynarray *log)
{
   while (util_dynarray_num_elements(log, pco_instr *)) {
      pco_instr *copy = util_dynarray_pop(log, pco_instr *);
      unsigned from = copy->dest[0].val;
      unsigned to = copy->src[0].val;

      pco_foreach_instr_in_func (it, func) {
         pco_foreach_instr_src_ssa (psrc, it) {
            if (psrc->val == from)
               psrc->val = to;
         }
      }

      pco_instr_delete(copy);
   }
}

/**
 * \brief Detaches the coalesced values of the vectors holding the most
 * registers unread under pressure: each gets registers of its own.
 *
 * \param[in,out] func PCO function.
 * \param[in,out] ctx Register allocation context.
 * \param[in] plan Coalescing plan of the failed round.
 * \param[in] ra_graph Interference graph of the failed round.
 * \param[in] live_ranges Live ranges of the failed round.
 * \return True if anything was detached.
 */
static bool detach_roots(pco_func *func,
                         pco_ra_ctx *ctx,
                         const struct coalesce_plan *plan,
                         struct ra_graph *ra_graph,
                         const struct live_range *live_ranges,
                         unsigned num_vars,
                         unsigned budget)
{
   const unsigned num_ssas = plan->num_ssas;
   void *mem_ctx = ralloc_context(NULL);
   unsigned *def_index = ralloc_array(mem_ctx, unsigned, num_ssas);
   unsigned *last_use = rzalloc_array(mem_ctx, unsigned, num_ssas);
   unsigned *num_uses = rzalloc_array(mem_ctx, unsigned, num_ssas);
   uint8_t *chans = rzalloc_array(mem_ctx, uint8_t, num_ssas);
   pco_instr **def_instr = rzalloc_array(mem_ctx, pco_instr *, num_ssas);
   pco_instr **user = rzalloc_array(mem_ctx, pco_instr *, num_ssas);
   pco_instr **claim = rzalloc_array(mem_ctx, pco_instr *, num_ssas);
   memset(def_index, 0xff, sizeof(*def_index) * num_ssas);

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val >= num_ssas)
            continue;

         def_index[pdest->val] = MIN2(def_index[pdest->val], instr->index);
         def_instr[pdest->val] = instr;
         chans[pdest->val] = pco_ref_get_chans(*pdest);
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val >= num_ssas)
            continue;

         last_use[psrc->val] = MAX2(last_use[psrc->val], instr->index);
         ++num_uses[psrc->val];
         user[psrc->val] = instr;
         /* The plan coalesces a source into the last vec that reads it. */
         if (instr->op == PCO_OP_VEC)
            claim[psrc->val] = instr;
      }
   }

   unsigned v;

   /* Per channel of each root, the span its members and itself are live. */
   unsigned *span_base = ralloc_array(mem_ctx, unsigned, num_ssas);
   unsigned *root_chans = rzalloc_array(mem_ctx, unsigned, num_ssas);
   memset(span_base, 0xff, sizeof(*span_base) * num_ssas);
   struct util_dynarray spans;
   util_dynarray_init(&spans, mem_ctx);
   BITSET_WORD *eligible =
      rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_ssas));

   for (v = 0; v < num_ssas; ++v) {
      const struct coalesce_cand *cand = plan_get(plan, v);
      if (!cand || def_index[v] == ~0U)
         continue;

      const unsigned r = cand->root.val;
      const unsigned rchans = pco_ref_get_chans(cand->root);
      if (span_base[r] == ~0U) {
         span_base[r] = util_dynarray_num_elements(&spans, struct live_range);
         root_chans[r] = rchans;
         for (unsigned c = 0; c < rchans; ++c) {
            struct live_range own = { ~0U, 0 };
            if (def_index[r] != ~0U)
               own = (struct live_range){ def_index[r], last_use[r] };
            util_dynarray_append(&spans, own);
         }
      }

      struct live_range *span =
         util_dynarray_element(&spans, struct live_range, span_base[r]);
      const unsigned start = def_index[v];
      const unsigned end = MAX2(last_use[v], start);
      for (unsigned c = cand->offset;
           c < MIN2(cand->offset + chans[v], rchans);
           ++c) {
         span[c].start = MIN2(span[c].start, start);
         span[c].end = MAX2(span[c].end, end);
      }

      if (cand->kind == COALESCE_COPY) {
         /* Sharing its source's register never holds one longer. */
         continue;
      } else if (cand->kind == COALESCE_VEC_SRC) {
         /* Already a copy made for the vec, or too wide to copy at once. */
         if (!claim[v] || chans[v] > 4 ||
             (is_copy(def_instr[v]) && num_uses[v] == 1))
            continue;
      } else {
         /* Already copied out, or read by the store of a spilled vector. */
         if (!num_uses[v] || (num_uses[v] == 1 && user[v]->op == PCO_OP_MOV))
            continue;

         if (num_uses[v] == 1 && user[v]->op == PCO_OP_MBYP &&
             pco_refs_are_equal(user[v]->dest[0], ctx->spill_data, true))
            continue;

         pco_instr *comp = def_instr[v];
         if (!pco_ref_is_ssa(comp->src[0]) ||
             comp->src[0].val >= num_ssas || !def_instr[comp->src[0].val])
            continue;
      }

      BITSET_SET(eligible, v);
   }

   /* Channels live per instruction: only waste where they exceed the budget
    * stands in the way of colouring.
    */
   unsigned num_instrs = 0;
   pco_foreach_instr_in_func (instr, func)
      num_instrs = MAX2(num_instrs, instr->index + 1);

   int *delta = rzalloc_array(mem_ctx, int, num_instrs + 1);
   for (unsigned n = 0; n < num_vars; ++n) {
      if (live_ranges[n].start == ~0U || (n < num_ssas && plan_get(plan, n)))
         continue;

      const unsigned w = n < num_ssas ? MAX2(chans[n], 1) : 1;
      delta[MIN2(live_ranges[n].start, num_instrs)] += w;
      delta[MIN2(live_ranges[n].end, num_instrs - 1) + 1] -= w;
   }

   unsigned *over = rzalloc_array(mem_ctx, unsigned, num_instrs + 1);
   int pressure = 0;
   for (unsigned i = 0; i < num_instrs; ++i) {
      pressure += delta[i];
      over[i + 1] = over[i] + (pressure > (int)budget);
   }

   /* The best relief per reload a scalar spill would give: a root is worth
    * detaching only if each of its copies relieves as much.
    */
   float spill_best = 0.0f;
   for (unsigned n = 0; n < num_ssas; ++n) {
      if (chans[n] != 1 || !num_uses[n] || plan_get(plan, n) || !def_instr[n])
         continue;

      const pco_instr *d = def_instr[n];
      if (d->op == PCO_OP_MBYP &&
          pco_refs_are_equal(d->src[0], ctx->spill_data, true))
         continue;

      spill_best = MAX2(spill_best,
                        ra_debug_get_spill_benefit(ra_graph, n) / num_uses[n]);
   }

   unsigned *members = rzalloc_array(mem_ctx, unsigned, num_ssas);
   BITSET_FOREACH_SET (v, eligible, num_ssas)
      ++members[plan_get(plan, v)->root.val];

   /* Score the roots: the relief their node gives, by the share wasted. */
   BITSET_WORD *has_eligible =
      rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_ssas));
   BITSET_FOREACH_SET (v, eligible, num_ssas)
      BITSET_SET(has_eligible, plan_get(plan, v)->root.val);

   struct detach_rank *ranks =
      ralloc_array(mem_ctx, struct detach_rank, num_ssas);
   unsigned num_ranks = 0;
   unsigned r;
   BITSET_FOREACH_SET (r, has_eligible, num_ssas) {
      const struct live_range *hull = &live_ranges[r];
      if (hull->start == ~0U || hull->end < hull->start)
         continue;

      const unsigned hend = MIN2(hull->end, num_instrs - 1);
      const unsigned hover = over[hend + 1] - over[MIN2(hull->start, hend)];
      const struct live_range *span =
         util_dynarray_element(&spans, struct live_range, span_base[r]);
      uint64_t waste = 0;
      for (unsigned c = 0; c < root_chans[r]; ++c) {
         unsigned start = MAX2(span[c].start, hull->start);
         unsigned end = MIN2(span[c].end, hend);
         waste += span[c].start == ~0U || end < start
                     ? hover
                     : hover - (over[end + 1] - over[start]);
      }

      if (!waste)
         continue;

      float score = ra_debug_get_spill_benefit(ra_graph, r) * (float)waste /
                    ((float)hover * root_chans[r]);
      if (isfinite(score) && score > 0.0f &&
          score * DETACH_COPY_WEIGHT >= spill_best * members[r])
         ranks[num_ranks++] = (struct detach_rank){ score, r };
   }

   qsort(ranks, num_ranks, sizeof(*ranks), cmp_detach_rank);

   /* A batch per round, doubling: every round rebuilds the graph. */
   const unsigned round = ctx->detach_rounds++;
   const unsigned batch = MIN2(num_ranks, 1u << MIN2(round, 10));
   BITSET_WORD *chosen =
      rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_ssas));
   for (unsigned i = 0; i < batch; ++i)
      BITSET_SET(chosen, ranks[i].root);

   /* Collect first: detaching edits the code the tables describe. */
   struct util_dynarray picks;
   util_dynarray_init(&picks, mem_ctx);
   BITSET_FOREACH_SET (v, eligible, num_ssas) {
      if (BITSET_TEST(chosen, plan_get(plan, v)->root.val))
         util_dynarray_append(&picks, v);
   }

   bool progress = false;
   util_dynarray_foreach (&picks, unsigned, pv) {
      const struct coalesce_cand *cand = plan_get(plan, *pv);
      if (cand->kind == COALESCE_VEC_SRC) {
         detach_vec_src(func, claim[*pv], *pv, ctx->detach_log);
         progress = true;
      } else {
         pco_instr *comp = def_instr[*pv];
         progress |= detach_comp(func,
                                 comp,
                                 def_instr[comp->src[0].val],
                                 ctx->detach_log);
      }
   }

   ralloc_free(mem_ctx);
   return progress;
}

/**
 * \brief Builds the coalescing plan of a function: every vec source and comp
 * result shares the registers of its root vector.
 *
 * \param[in] func PCO function.
 * \param[out] plan Coalescing plan.
 * \param[in] mem_ctx Allocation context.
 */
static void
build_coalesce_plan(pco_func *func, struct coalesce_plan *plan, void *mem_ctx)
{
   const unsigned num_ssas = func->next_ssa;
   plan->num_ssas = num_ssas;
   plan->cands = rzalloc_array(mem_ctx, struct coalesce_cand, num_ssas);
   plan->comps = rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_ssas));

   pco_foreach_instr_in_func_rev (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      /* Can't override vec ssa sources if they're referenced more than once. */
      if (vec_has_repeated_ssas(instr))
         continue;

      pco_ref dest = instr->dest[0];
      unsigned offset = 0;

      const struct coalesce_cand *dest_cand = plan_get(plan, dest.val);
      if (dest_cand) {
         dest = dest_cand->root;
         offset += dest_cand->offset;
      }

      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_ssa(*psrc)) {
            /* Already coalesced into another vec: this one copies it. */
            if (plan_get(plan, psrc->val)) {
               BITSET_SET(plan->comps, psrc->val);
               continue;
            }

            plan->cands[psrc->val] = (struct coalesce_cand){
               .root = dest,
               .offset = offset,
               .kind = COALESCE_VEC_SRC,
            };
         }

         offset += pco_ref_get_chans(*psrc);
      }
   }

   /* A plain scalar copy shares its source's register: the copy goes once
    * allocated. Not a source made by a vec or comp (those are shared the
    * other way), not a result a vec reads (the vec would take it as its own).
    */
   BITSET_WORD *vec_made =
      rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_ssas));
   BITSET_WORD *vec_read =
      rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_ssas));
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_VEC || instr->op == PCO_OP_COMP) {
         pco_foreach_instr_dest_ssa (pdest, instr)
            BITSET_SET(vec_made, pdest->val);
      }

      if (instr->op == PCO_OP_VEC) {
         pco_foreach_instr_src_ssa (psrc, instr)
            BITSET_SET(vec_read, psrc->val);
      }
   }

   pco_foreach_instr_in_func (instr, func) {
      if (!is_copy(instr) || instr->num_dests != 1 || instr->num_srcs != 1 ||
          !pco_instr_has_default_exec(instr))
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];
      if (!pco_ref_is_ssa(dest) || !pco_ref_is_ssa(src) ||
          pco_ref_has_mods_set(dest) || pco_ref_has_mods_set(src) ||
          pco_ref_get_chans(dest) != 1 || pco_ref_get_chans(src) != 1 ||
          pco_ref_get_bits(dest) != pco_ref_get_bits(src))
         continue;

      if (plan_get(plan, dest.val) || plan_get(plan, src.val) ||
          BITSET_TEST(plan->comps, dest.val) ||
          BITSET_TEST(plan->comps, src.val) ||
          BITSET_TEST(vec_made, src.val) || BITSET_TEST(vec_read, dest.val))
         continue;

      plan->cands[dest.val] = (struct coalesce_cand){
         .root = src,
         .offset = 0,
         .kind = COALESCE_COPY,
      };
   }

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];
      unsigned offset = pco_ref_get_imm(instr->src[1]);

      if (!pco_ref_is_ssa(dest))
         continue;

      BITSET_SET(plan->comps, dest.val);

      assert(pco_ref_is_ssa(src));
      assert(pco_ref_is_ssa(dest));

      const struct coalesce_cand *src_cand = plan_get(plan, src.val);
      if (src_cand) {
         src = src_cand->root;
         offset += src_cand->offset;
      }

      plan->cands[dest.val] = (struct coalesce_cand){
         .root = src,
         .offset = offset,
         .kind = COALESCE_COMP_DST,
      };
   }
}

/**
 * \brief Performs register allocation on a function.
 *
 * \param[in,out] func PCO shader.
 * \param[in,out] ctx Register allocation context.
 * \return True if registers were allocated.
 */
static bool pco_ra_func(pco_func *func, pco_ra_ctx *ctx)
{
   /* TODO: support multiple functions and calls. */
   assert(func->type == PCO_FUNC_TYPE_ENTRYPOINT ||
          func->type == PCO_FUNC_TYPE_PREAMBLE);

   /* TODO: loop lifetime extension.
    * TODO: track successors/predecessors.
    */

   unsigned num_rsvd_vtxins = func->parent_shader->data.common.vtxins;
   unsigned num_ssas = func->next_ssa;
   unsigned num_vregs = func->next_vreg;
   unsigned num_vars = num_ssas + num_vregs + num_rsvd_vtxins;

   /* Collect used bit sizes. */
   uint8_t used_bits = 0;
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         used_bits |= (1 << pdest->bits);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      used_bits |= (1 << PCO_BITS_32);
   }

   /* No registers to allocate. */
   if (!used_bits) {
      ctx->state = PCO_RA_CTX_STATE_DONE;
      return false;
   }

   /* 64-bit vars should've been lowered by now. */
   assert(!(used_bits & (1 << PCO_BITS_64)));

   /* TODO: support multiple bit sizes. */
   bool only_32bit = used_bits == (1 << PCO_BITS_32);
   assert(only_32bit);

   struct ra_regs *ra_regs =
      ra_alloc_reg_set(func,
                       ctx->allocable_temps + ctx->allocable_vtxins,
                       !only_32bit);

   struct coalesce_plan plan;
   build_coalesce_plan(func, &plan, ra_regs);
   BITSET_WORD *comps = plan.comps;

   /* Allocate classes. */
   struct hash_table_u64 *ra_classes = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned chans = pco_ref_get_chans(*pdest);
         /* TODO: bitset instead of search? */
         if (_mesa_hash_table_u64_search(ra_classes, chans))
            continue;

         /* Skip if collated. */
         if (plan_get(&plan, pdest->val))
            continue;

         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, chans);
         _mesa_hash_table_u64_insert(ra_classes, chans, ra_class);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      if (!_mesa_hash_table_u64_search(ra_classes, 1)) {
         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, 1);
         _mesa_hash_table_u64_insert(ra_classes, 1, ra_class);
      }
   }

   /* Assign registers to classes. */
   hash_table_u64_foreach (ra_classes, entry) {
      const unsigned stride = entry.key;
      struct ra_class *ra_class = entry.data;

      /* A class wider than the budget has no register: the round fails. */
      for (unsigned t = 0; t + stride <= ctx->allocable_temps; ++t)
         ra_class_add_reg(ra_class, t);

      for (unsigned t = ctx->allocable_temps;
           t + stride <= ctx->allocable_temps + ctx->allocable_vtxins;
           ++t)
         ra_class_add_reg(ra_class, t);
   }

   ra_set_finalize(ra_regs, NULL);

   struct ra_graph *ra_graph = ra_alloc_interference_graph(ra_regs, num_vars);

   /* The n²-bit adjacency table of a huge graph is all cache misses and
    * runs to hundreds of MB; the sweep below adds each pair once anyway.
    */
   if (num_vars > 8192)
      ra_use_list_adjacency(ra_graph);
   ralloc_steal(ra_regs, ra_graph);

   /* Allocate and calculate live ranges. */
   struct live_range *live_ranges =
      rzalloc_array_size(ra_regs, sizeof(*live_ranges), num_vars);

   for (unsigned u = 0; u < num_vars; ++u)
      live_ranges[u].start = ~0U;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_ref dest = *pdest;
         const struct coalesce_cand *override = plan_get(&plan, dest.val);

         if (override)
            dest = override->root;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         if (override)
            continue;

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         ra_set_node_class(ra_graph, dest.val, ra_class);
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         pco_ref src = *psrc;
         const struct coalesce_cand *override = plan_get(&plan, src.val);

         if (override)
            src = override->root;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         pco_ref dest = *pdest;

         /* Place vregs after ssa vars. */
         dest.val += num_ssas;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         ra_set_node_class(ra_graph, dest.val, ra_class);
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         pco_ref src = *psrc;

         /* Place vregs after ssa vars. */
         src.val += num_ssas;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      /* Ensure that vertex input registers with pre-initialised data are not
       * clobbered too early.
       */
      if (ctx->allocable_vtxins > 0) {
         pco_foreach_instr_src_vtxin_reg (psrc, instr) {
            pco_ref src = *psrc;
            unsigned chans = pco_ref_get_chans(src);
            /* Place vtxin regs after ssa vars and vregs. */
            src.val += num_ssas + num_vregs;

            for (unsigned chan = 0; chan < chans; chan++) {
               live_ranges[src.val + chan].end =
                  MAX2(live_ranges[src.val + chan].end, instr->index);
               live_ranges[src.val + chan].start = 0;

               ra_set_node_reg(ra_graph,
                               src.val + chan,
                               psrc->val + chan + ctx->allocable_temps);
            }
         }
      }
   }

   /* An asynchronous instruction (sample, load) reads its sources after
    * issue: keep them live until the wait on its data return counter. Its
    * result lands by then too, so an unread one keeps its registers as long.
    */
   {
      pco_instr *pending[_PCO_DRC_COUNT][32];
      unsigned num_pending[_PCO_DRC_COUNT] = { 0 };

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_WDF) {
            enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
            for (unsigned i = 0; i < num_pending[drc]; i++) {
               pco_foreach_instr_src_ssa (psrc, pending[drc][i]) {
                  pco_ref src = *psrc;
                  const struct coalesce_cand *override = plan_get(&plan, src.val);
                  if (override)
                     src = override->root;
                  live_ranges[src.val].end =
                     MAX2(live_ranges[src.val].end, instr->index);
               }
               pco_foreach_instr_src_vreg (psrc, pending[drc][i]) {
                  unsigned v = psrc->val + num_ssas;
                  live_ranges[v].end = MAX2(live_ranges[v].end, instr->index);
               }
               pco_foreach_instr_dest_ssa (pdest, pending[drc][i]) {
                  pco_ref dest = *pdest;
                  const struct coalesce_cand *override =
                     plan_get(&plan, dest.val);
                  if (override)
                     dest = override->root;
                  live_ranges[dest.val].end =
                     MAX2(live_ranges[dest.val].end, instr->index);
               }
            }
            num_pending[drc] = 0;
            continue;
         }

         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_drc(*psrc))
               continue;
            enum pco_drc drc = pco_ref_get_drc(*psrc);
            if (num_pending[drc] < ARRAY_SIZE(pending[drc]))
               pending[drc][num_pending[drc]++] = instr;
            break;
         }
      }
   }

   /* Per SSA value, its furthest use by an instruction with a plain dest,
    * and the overrides its other users write.
    */
   unsigned *use_end = rzalloc_array(ra_regs, unsigned, num_ssas);
   unsigned *ovr_head = ralloc_array(ra_regs, unsigned, num_ssas);
   memset(ovr_head, 0xff, sizeof(*ovr_head) * num_ssas);
   struct util_dynarray ovr_uses;
   util_dynarray_init(&ovr_uses, ra_regs);

   pco_foreach_instr_in_func (instr, func) {
      unsigned ovr_ref = ~0U;
      bool plain = false;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         const struct coalesce_cand *override = plan_get(&plan, pdest->val);

         if (override) {
            ovr_ref = override->root.val;
            break;
         }

         plain = true;
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         if (plain)
            use_end[psrc->val] = MAX2(use_end[psrc->val], instr->index);

         if (ovr_ref != ~0U) {
            const unsigned idx =
               util_dynarray_num_elements(&ovr_uses, unsigned) / 2;
            util_dynarray_append(&ovr_uses, ovr_ref);
            util_dynarray_append(&ovr_uses, ovr_head[psrc->val]);
            ovr_head[psrc->val] = idx;
         }
      }
   }

   /* Extend lifetimes of non-overriden vecs that have comp instructions. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src_vec = instr->src[0];

      if (!pco_ref_is_ssa(dest))
         continue;

      const struct coalesce_cand *vec_override = plan_get(&plan, src_vec.val);

      /* Already taken care of. */
      if (vec_override) {
         assert(live_ranges[src_vec.val].start == ~0U &&
                live_ranges[src_vec.val].end == 0);
         continue;
      }

      unsigned end = MAX2(live_ranges[src_vec.val].end, use_end[dest.val]);
      const unsigned *uses = util_dynarray_begin(&ovr_uses);
      for (unsigned u = ovr_head[dest.val]; u != ~0U; u = uses[2 * u + 1])
         end = MAX2(end, live_ranges[uses[2 * u]].end);

      live_ranges[src_vec.val].end = end;
   }

   /* Extend lifetimes of vars in loops. */
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue_block =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));

      pco_block *epilogue_block =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));

      unsigned loop_start_index = pco_first_instr(prologue_block)->index;
      unsigned loop_end_index = pco_last_instr(epilogue_block)->index;

      /* If a var is defined before a loop and stops being used during it,
       * extend its lifetime to the end of the loop.
       */

      for (unsigned var = 0; var < num_vars; ++var) {
         if (live_ranges[var].start < loop_start_index &&
             live_ranges[var].end > loop_start_index &&
             live_ranges[var].end < loop_end_index) {
            live_ranges[var].end = loop_end_index;
         }
      }
   }

   /* If there are instructions left with any unused dests that aren't/couldn't
    * be DCEd (e.g. because of side effects), ensure their range ends are setup
    * to avoid missing overlaps and clobbering regs.
    */
   for (unsigned var = 0; var < num_vars; ++var)
      if (live_ranges[var].start != ~0U && live_ranges[var].end == 0)
         live_ranges[var].end = live_ranges[var].start;

   /* Build interference graph from overlapping live ranges, sweeping them in
    * start order against those still live.
    */
   unsigned *by_start = ralloc_array(ra_regs, unsigned, num_vars);
   unsigned *active = ralloc_array(ra_regs, unsigned, num_vars);
   unsigned num_live = 0;
   for (unsigned var = 0; var < num_vars; ++var)
      if (live_ranges[var].start != ~0U)
         by_start[num_live++] = var;

   util_qsort_r(by_start,
                num_live,
                sizeof(*by_start),
                cmp_live_start,
                live_ranges);

   /* More values live at once than registers: the optimal budget cannot fit,
    * so the graph is not worth building.
    */
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL && !PCO_DEBUG(RA_FORCE_SPILL)) {
      unsigned peak = 0;
      unsigned count = 0;
      for (unsigned i = 0; i < num_live; ++i) {
         const struct live_range *lr0 = &live_ranges[by_start[i]];
         unsigned kept = 0;

         for (unsigned a = 0; a < count; ++a) {
            if (live_ranges[active[a]].end > lr0->start)
               active[kept++] = active[a];
         }

         count = kept;
         active[count++] = by_start[i];
         peak = MAX2(peak, count);
      }

      unsigned margin = ctx->detach_log ? RA_TIGHTEN_MARGIN : 0;
      if (peak > ctx->allocable_temps + ctx->allocable_vtxins + margin) {
         ctx->peak_live = peak;
         ralloc_free(ra_regs);
         return false;
      }
   }

   unsigned num_active = 0;
   ctx->peak_live = 0;
   for (unsigned i = 0; i < num_live; ++i) {
      const unsigned var0 = by_start[i];
      const struct live_range *lr0 = &live_ranges[var0];
      unsigned kept = 0;

      for (unsigned a = 0; a < num_active; ++a) {
         const unsigned var1 = active[a];
         const struct live_range *lr1 = &live_ranges[var1];

         if (lr1->end <= lr0->start)
            continue;

         active[kept++] = var1;
         if (lr1->start < lr0->end) {
            ra_add_node_interference_unique(ra_graph,
                                            MIN2(var0, var1),
                                            MAX2(var0, var1));
         }
      }

      num_active = kept;
      active[num_active++] = var0;
      ctx->peak_live = MAX2(ctx->peak_live, num_active);
   }

   pco_foreach_instr_in_func_rev (vec, func) {
      if (vec->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, vec) {
         ra_add_node_interference(ra_graph, vec->dest[0].val, psrc->val);
      }
   }

   /* Make srcs and dests interfere for instructions with repeat > 1. */
   pco_foreach_instr_in_func_rev (instr, func) {
      if (!pco_instr_has_rpt(instr))
         continue;

      if (pco_instr_get_rpt(instr) < 2)
         continue;

      /* A coalesced value is placed by its root, not by its own node. */
      pco_foreach_instr_dest_ssa (pdest, instr) {
         const struct coalesce_cand *dest_cand = plan_get(&plan, pdest->val);
         unsigned dest_node = dest_cand ? dest_cand->root.val : pdest->val;

         pco_foreach_instr_src_ssa (psrc, instr) {
            const struct coalesce_cand *src_cand = plan_get(&plan, psrc->val);
            unsigned src_node = src_cand ? src_cand->root.val : psrc->val;

            if (dest_node != src_node)
               ra_add_node_interference(ra_graph, dest_node, src_node);
         }
      }
   }

   bool force_spill = PCO_DEBUG(RA_FORCE_SPILL);

   /* More values live at once than registers: the optimal budget cannot fit. */
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL && !force_spill &&
       ctx->peak_live > ctx->allocable_temps + ctx->allocable_vtxins +
                           (ctx->detach_log ? RA_TIGHTEN_MARGIN : 0)) {
      ralloc_free(ra_regs);
      return false;
   }

   bool allocated = ra_allocate(ra_graph);
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL && !allocated && !force_spill) {
      /* Detaching may fit the optimal budget; the caller undoes it if not. */
      if (ctx->detach_log && ctx->detach_rounds < RA_MAX_TIGHTEN_ROUNDS &&
          detach_roots(func, ctx, &plan, ra_graph, live_ranges, num_vars,
                       ctx->allocable_temps + ctx->allocable_vtxins)) {
         ctx->retry_optimal = true;
         pco_index(func->parent_shader, false);
      }

      ralloc_free(ra_regs);
      return false;
   }
   /* Over the budget: values held in vectors get registers of their own
    * before anything is spilled.
    */
   if (!allocated && !force_spill &&
       ctx->detach_rounds < RA_MAX_DETACH_ROUNDS &&
       detach_roots(func, ctx, &plan, ra_graph, live_ranges, num_vars,
                    ctx->allocable_temps + ctx->allocable_vtxins)) {
      pco_index(func->parent_shader, false);
      ralloc_free(ra_regs);
      return false;
   }

   if (!allocated || force_spill) {
      if (ctx->state < PCO_RA_CTX_STATE_SPILLING && !ctx->temp_alloc_offset) {
         ctx->spill_inst_addr_comps[0] = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
         ctx->spill_inst_addr_comps[1] = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);

         ctx->spill_addr_comps[0] = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
         ctx->spill_addr_comps[1] = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);

         ctx->spill_data = pco_ref_hwreg(4, PCO_REG_CLASS_TEMP);

         ctx->spill_addr = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 2);
         ctx->spill_addr_data = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 3);

         ctx->allocable_temps -= 5;
         ctx->temp_alloc_offset = 5;

         setup_spill_base(func->parent_shader, ctx->spill_inst_addr_comps);
         ctx->state = PCO_RA_CTX_STATE_SPILLING;
      }

      /* SSA values, then vregs, as nodes are numbered. */
      const unsigned num_spillable = num_ssas + num_vregs;
      unsigned *uses = rzalloc_array_size(ra_regs, sizeof(*uses), num_spillable);
      /* Vector defs: channel count, reads, and reads not through comps. */
      uint8_t *vchans = rzalloc_array_size(ra_regs, sizeof(*vchans), num_ssas);
      unsigned *vuses = rzalloc_array_size(ra_regs, sizeof(*vuses), num_ssas);
      unsigned *vwhole = rzalloc_array_size(ra_regs, sizeof(*vwhole), num_ssas);
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr)
            vchans[pdest->val] = pco_ref_get_chans(*pdest);

         pco_foreach_instr_src_ssa (psrc, instr) {
            if (pco_ref_get_chans(*psrc) > 1 || instr->op == PCO_OP_COMP)
               ++vuses[psrc->val];
            if (instr->op != PCO_OP_COMP)
               ++vwhole[psrc->val];
         }
      }
      BITSET_WORD *pinned = rzalloc_array_size(ra_regs, sizeof(BITSET_WORD), BITSET_WORDS(num_spillable));
      BITSET_WORD *reload_parts =
         rzalloc_array_size(ra_regs, sizeof(BITSET_WORD), BITSET_WORDS(num_ssas));
      pco_foreach_instr_in_func (instr, func) {
         /* A reload's copy, or a value copied into the data register for
          * its store, holds the data register's contents: it stays put.
          */
         if (instr->op == PCO_OP_MBYP) {
            if (pco_refs_are_equal(instr->src[0], ctx->spill_data, true)) {
               pco_foreach_instr_dest_ssa (pdest, instr)
                  BITSET_SET(pinned, pdest->val);
            }
            if (pco_refs_are_equal(instr->dest[0], ctx->spill_data, true)) {
               pco_foreach_instr_src_ssa (psrc, instr)
                  BITSET_SET(pinned, psrc->val);
            }
         }

         /* A whole vector reload, and the vector its parts make. */
         if (instr->op == PCO_OP_LD &&
             pco_refs_are_equal(instr->src[2], ctx->spill_addr, true)) {
            pco_foreach_instr_dest_ssa (pdest, instr) {
               BITSET_SET(pinned, pdest->val);
               BITSET_SET(reload_parts, pdest->val);
            }
         }
         if (instr->op == PCO_OP_VEC) {
            bool parts = true;
            pco_foreach_instr_src (psrc, instr) {
               if (!pco_ref_is_ssa(*psrc) ||
                   !BITSET_TEST(reload_parts, psrc->val))
                  parts = false;
            }
            if (parts)
               BITSET_SET(pinned, instr->dest[0].val);
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            if (pco_ref_get_chans(*psrc) > 1)
               continue;

            ++uses[psrc->val];
         }

         pco_foreach_instr_src_vreg (psrc, instr)
            ++uses[num_ssas + psrc->val];
      }

      /* A spilled vector: its stores copy from comps of it. Indices change
       * every round, so it is found by its code.
       */
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_COMP && pco_ref_is_ssa(instr->src[0]) &&
             BITSET_TEST(pinned, instr->dest[0].val))
            BITSET_SET(pinned, instr->src[0].val);
      }

      /* The execution mask counter is read and written with the predicate
       * ignored by every cndst and cndend: it cannot live in memory.
       */
      if (pco_ref_is_vreg(func->emc))
         BITSET_SET(pinned, num_ssas + func->emc.val);

      for (unsigned u = 0; u < num_spillable; ++u)
         ra_set_node_spill_cost(ra_graph, u,
                                BITSET_TEST(pinned, u) ? -1.0f : (float)uses[u]);

      /* A batch per round, doubling every other round and at least the
       * excess over the budget: every round rebuilds the whole graph.
       */
      unsigned batch = 1u << MIN2(ctx->spill_rounds++ / 2, 8);
      if (ctx->peak_live > ctx->allocable_temps)
         batch = MAX2(batch, 2 * (ctx->peak_live - ctx->allocable_temps));
      BITSET_WORD *done = rzalloc_array_size(ra_regs, sizeof(BITSET_WORD), BITSET_WORDS(num_spillable));
      unsigned *picks = ralloc_array(ra_regs, unsigned, batch);
      unsigned num_picks = ra_get_best_spill_nodes(ra_graph, picks, batch);

      /* One ranking: interference relieved per reload, a vector's reloads
       * counted per channel. The graph names one scalar node a round.
       * Vectors read whole wait until nothing else is left: their reloads
       * need contiguous registers and fragment the budget.
       */
      struct spill_rank *ranks =
         ralloc_array(ra_regs, struct spill_rank, num_spillable);
      unsigned num_ranks = 0;
      unsigned next_rank = 0;
      float best_vec_score = 0.0f;
      unsigned best_vec = ~0;
      float last_vec_score = 0.0f;
      unsigned last_vec = ~0;
      for (unsigned u = 0; u < num_spillable; ++u) {
         if (BITSET_TEST(pinned, u))
            continue;

         if (uses[u]) {
            float score = ra_debug_get_spill_benefit(ra_graph, u) / uses[u];
            if (isfinite(score) && score > 0.0f)
               ranks[num_ranks++] = (struct spill_rank){ score, u };
         } else if (u < num_ssas && vchans[u] > 1 && vchans[u] <= 32 &&
                    vuses[u] && !BITSET_TEST(comps, u) &&
                    !plan_get(&plan, u)) {
            float benefit = ra_debug_get_spill_benefit(ra_graph, u);
            float score = benefit / vuses[u];
            if (isfinite(score) && score > last_vec_score) {
               last_vec_score = score;
               last_vec = u;
            }

            if (vwhole[u])
               continue;

            score = benefit / (float)(vuses[u] * vchans[u]);
            if (isfinite(score) && score > best_vec_score) {
               best_vec_score = score;
               best_vec = u;
            }
         }
      }
      qsort(ranks, num_ranks, sizeof(*ranks), cmp_spill_rank);

      /* A vector goes alone: its spill rewrites its comps and readers. It
       * must clearly beat the best scalar, or be all that is left.
       */
      float best_scalar_score =
         num_picks ? ra_debug_get_spill_benefit(ra_graph, picks[0]) /
                        MAX2(uses[picks[0]], 1u)
         : num_ranks ? ranks[0].score
                     : 0.0f;
      bool only_vectors = !num_picks && !num_ranks;
      if (only_vectors)
         best_vec = last_vec;
      if (best_vec != ~0 &&
          (only_vectors ||
           best_vec_score > best_scalar_score * SPILL_VECTOR_MARGIN)) {
         spill_vector(best_vec, vchans[best_vec], !vwhole[best_vec], func, ctx);
         pco_index(func->parent_shader, false);
         ralloc_free(ra_regs);
         return false;
      }

      unsigned *nodes = ralloc_array(ra_regs, unsigned, batch);
      unsigned num_nodes = 0;
      for (unsigned n = 0; n < batch; ++n) {
         unsigned spill_index = n < num_picks ? picks[n] : ~0;

         while (spill_index == ~0 && next_rank < num_ranks) {
            unsigned u = ranks[next_rank++].index;
            if (!BITSET_TEST(done, u))
               spill_index = u;
         }

         if (spill_index == ~0 || spill_index >= num_spillable)
            break;

         BITSET_SET(done, spill_index);
         nodes[num_nodes++] = spill_index;
         ra_set_node_spill_cost(ra_graph, spill_index, -1.0f);
      }

      if (!num_nodes) {
         unsigned num_pinned = __bitset_count(pinned, BITSET_WORDS(num_spillable));
         fprintf(stderr,
                 "FATAL: Failed to get best spill node: nothing left at %u temps "
                 "(%u of %u values pinned, the rest coalesced or unread).\n",
                 ctx->allocable_temps, num_pinned, num_spillable);
         abort();
      }
      spill_batch(nodes, num_nodes, num_ssas, num_vregs, func, ctx);

      pco_index(func->parent_shader, false);

      ralloc_free(ra_regs);
      return false;
   }

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf("RA live ranges:\n");
      for (unsigned u = 0; u < num_vars; ++u)
         printf("  %c%u: %u, %u\n",
                u >= num_ssas ? '$' : '%',
                u >= num_ssas ? u - num_ssas : u,
                live_ranges[u].start,
                live_ranges[u].end);

      printf("RA overrides:\n");
      for (unsigned u = 0; u < num_ssas; ++u) {
         const struct coalesce_cand *cand = plan_get(&plan, u);
         if (!cand)
            continue;

         printf("  %%%u: ref = ", u);
         pco_print_ref(func->parent_shader, cand->root);
         printf(", offset = %u\n", cand->offset);
      }
      printf("\n");
   }

   /* Replace vars with allocated registers. */
   unsigned temps = 0;
   unsigned vtxins = 0;
   unsigned interns = 0;
   pco_foreach_instr_in_func_safe (instr, func) {
#if 1
      if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA))
         pco_print_shader(func->parent_shader, stdout, "ra debug");
#endif

      /* Insert movs for scalar components of super vecs. */
      if (instr->op == PCO_OP_VEC) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         const struct coalesce_cand *override = plan_get(&plan, instr->dest[0].val);

         unsigned offset = override ? override->offset : 0;

         unsigned temp_dest_base =
            override ? ra_get_node_reg(ra_graph, override->root.val)
                     : ra_get_node_reg(ra_graph, instr->dest[0].val);

         struct util_dynarray copies = UTIL_DYNARRAY_INIT;

         unsigned highest_temp = 0;
         unsigned lowest_temp = ~0;

         enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_ssa(*psrc) ||
                !plan_get(&plan, psrc->val) ||
                BITSET_TEST(comps, psrc->val)) {
               unsigned chans = pco_ref_get_chans(*psrc);

               unsigned temp_src_base = ~0U;
               if (pco_ref_is_ssa(*psrc)) {
                  temp_src_base = ra_get_node_reg(ra_graph, psrc->val);

                  const struct coalesce_cand *src_override = plan_get(&plan, psrc->val);
                  if (src_override) {
                     temp_src_base =
                        ra_get_node_reg(ra_graph, src_override->root.val);
                     temp_src_base += src_override->offset;
                  }
               } else if (pco_ref_is_vreg(*psrc)) {
                  temp_src_base =
                     ra_get_node_reg(ra_graph, psrc->val + num_ssas);
               }

               for (unsigned u = 0; u < chans; ++u) {
                  pco_ref dest;
                  if (temp_dest_base + offset >= ctx->allocable_temps) {
                     dest = pco_ref_hwreg(temp_dest_base + offset -
                                             ctx->allocable_temps,
                                          PCO_REG_CLASS_VTXIN);
                  } else {
                     dest = pco_ref_hwreg(temp_dest_base + offset +
                                             ctx->temp_alloc_offset,
                                          PCO_REG_CLASS_TEMP);
                  }

                  dest = pco_ref_offset(dest, u);

                  pco_ref src;
                  if (pco_ref_is_ssa(*psrc) || pco_ref_is_vreg(*psrc)) {
                     /* Only allocated temps move past the spill registers. */
                     if (temp_src_base >= ctx->allocable_temps) {
                        src =
                           pco_ref_hwreg(temp_src_base - ctx->allocable_temps,
                                         PCO_REG_CLASS_VTXIN);
                     } else {
                        src = pco_ref_hwreg(temp_src_base +
                                               ctx->temp_alloc_offset,
                                            PCO_REG_CLASS_TEMP);
                     }
                  } else {
                     src = pco_ref_chans(*psrc, 1);
                  }

                  src = pco_ref_offset(src, u);

                  pco_ref_xfer_mods(&src, psrc, false);

                  /* if (!pco_refs_are_equal(src, dest, true)) */ {
                     highest_temp =
                        MAX3(highest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : highest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : highest_temp);

                     lowest_temp =
                        MIN3(lowest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : lowest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : lowest_temp);
                     pco_copy copy = {
                        .src = src,
                        .dest = dest,
                        .s1 = pco_ref_is_reg(src) &&
                              pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC,
                     };

                     /*
                     if (pco_ref_is_reg(src) &&
                         pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC) {
                        pco_movs1(&b, dest, src, .exec_cnd = exec_cnd);
                     } else {
                        pco_mbyp(&b, dest, src, .exec_cnd = exec_cnd);
                     }
                     */

                     util_dynarray_append(&copies, copy);
                  }
               }

               temps = MAX2(temps, temp_dest_base + offset + chans);
            }

            offset += pco_ref_get_chans(*psrc);
         }

         /* Emit copies. */
         emit_copies(&b, &copies, exec_cnd, highest_temp, lowest_temp);

         util_dynarray_fini(&copies);

         pco_instr_delete(instr);
         continue;
      } else if (instr->op == PCO_OP_COMP) {
         if (pco_ref_is_ssa(instr->dest[0])) {
            pco_instr_delete(instr);
            continue;
         }
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         const struct coalesce_cand *override = plan_get(&plan, pdest->val);

         unsigned val = ra_get_node_reg(ra_graph, pdest->val);
         unsigned dest_temps = val + pco_ref_get_chans(*pdest);
         if (override) {
            val = ra_get_node_reg(ra_graph, override->root.val);
            dest_temps = val + pco_ref_get_chans(override->root);
            val += override->offset;
         }

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         const struct coalesce_cand *override = plan_get(&plan, psrc->val);

         unsigned val =
            override
               ? ra_get_node_reg(ra_graph, override->root.val) + override->offset
               : ra_get_node_reg(ra_graph, psrc->val);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         unsigned val = ra_get_node_reg(ra_graph, pdest->val + num_ssas);
         unsigned dest_temps = val + 1;

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         unsigned val = ra_get_node_reg(ra_graph, psrc->val + num_ssas);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      /* A repeat copies upwards one register at a time: a destination
       * starting inside the source would read what it has just written.
       */
      if (instr->op == PCO_OP_MBYP && pco_instr_get_rpt(instr) > 1 &&
          pco_ref_is_reg(instr->src[0]) && pco_ref_is_reg(instr->dest[0]) &&
          pco_ref_get_reg_class(instr->src[0]) ==
             pco_ref_get_reg_class(instr->dest[0]) &&
          instr->dest[0].val > instr->src[0].val &&
          instr->dest[0].val < instr->src[0].val + pco_instr_get_rpt(instr)) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         for (unsigned u = pco_instr_get_rpt(instr); u--;) {
            pco_mbyp(&b,
                     pco_ref_offset(pco_ref_chans(instr->dest[0], 1), u),
                     pco_ref_offset(pco_ref_chans(instr->src[0], 1), u),
                     .exec_cnd = pco_instr_get_exec_cnd(instr));
         }

         pco_instr_delete(instr);
         continue;
      }

      /* Drop the scalar copies coalesced into their source: temporaries
       * only, a pixel output copied onto itself is a write-back. */
      if (is_copy(instr) && instr->num_dests == 1 && instr->num_srcs == 1 &&
          pco_instr_has_default_exec(instr) &&
          pco_ref_is_temp(instr->src[0]) &&
          pco_ref_get_chans(instr->dest[0]) == 1 &&
          pco_refs_are_equal(instr->src[0], instr->dest[0], true)) {
         pco_instr_delete(instr);
      }
   }

   ralloc_free(ra_regs);

   func->temps = temps;
   func->vtxins = vtxins;

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf(
         "RA allocated %u (%s) temps, %u vtxins, %u interns from %u SSA vars, %u vregs.\n",
         temps,
         (ctx->state == PCO_RA_CTX_STATE_OPTIMAL ? "opt" : "max"),
         vtxins,
         interns,
         num_ssas,
         num_vregs);
   }

   ctx->state = PCO_RA_CTX_STATE_DONE;
   return true;
}

/* Channels read further than this past their extraction count as long-lived. */
#define SPLIT_COMP_MIN_SPAN 32U
/* Registers below the pressure peak that still count as at the peak. */
#define SPLIT_COMP_PEAK_MARGIN 4

/**
 * \brief Copies the long-lived channels of a vector out of it.
 *
 * A vector result keeps all its registers allocated until its last extracted
 * channel dies. When some channels are unused or die early, copying the
 * long-lived ones into scalars of their own lets the vector die early.
 *
 * \param[in,out] func PCO function, indexed.
 * \return True if any copy was inserted.
 */
static bool split_long_comps(pco_func *func)
{
   const unsigned num_ssas = func->next_ssa;
   void *mem_ctx = ralloc_context(NULL);
   unsigned *def_index = rzalloc_array(mem_ctx, unsigned, num_ssas);
   unsigned *last_use = rzalloc_array(mem_ctx, unsigned, num_ssas);
   uint32_t *long_chans = rzalloc_array(mem_ctx, uint32_t, num_ssas);
   pco_instr **def_instr = rzalloc_array(mem_ctx, pco_instr *, num_ssas);
   BITSET_WORD *other_use =
      rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_ssas));
   bool progress = false;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         def_index[pdest->val] = instr->index;
         def_instr[pdest->val] = instr;
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         last_use[psrc->val] = MAX2(last_use[psrc->val], instr->index);
         if (instr->op != PCO_OP_COMP)
            BITSET_SET(other_use, psrc->val);
      }
   }

   /* A value from before a loop and read in it lives to the loop's end. */
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));
      pco_block *epilogue =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));
      unsigned start = pco_first_instr(prologue)->index;
      unsigned end = pco_last_instr(epilogue)->index;

      for (unsigned v = 0; v < num_ssas; ++v) {
         if (def_instr[v] && def_index[v] < start && last_use[v] > start &&
             last_use[v] < end) {
            last_use[v] = end;
         }
      }
   }

   /* Extracted channels alias their vector: it lives until the last one. */
   unsigned *vec_end = rzalloc_array(mem_ctx, unsigned, num_ssas);
   unsigned *short_end = rzalloc_array(mem_ctx, unsigned, num_ssas);
   unsigned num_instrs = 0;
   pco_foreach_instr_in_func (instr, func) {
      num_instrs = MAX2(num_instrs, instr->index + 1);
      if (instr->op == PCO_OP_COMP && pco_ref_is_ssa(instr->src[0]) &&
          pco_ref_is_ssa(instr->dest[0])) {
         unsigned v = instr->src[0].val;
         vec_end[v] = MAX2(vec_end[v], last_use[instr->dest[0].val]);
      }
   }

   /* Sources of a vec share its registers, as the allocator coalesces them. */
   struct coalesce_plan plan;
   build_coalesce_plan(func, &plan, mem_ctx);
   unsigned *root = ralloc_array(mem_ctx, unsigned, num_ssas);
   for (unsigned v = 0; v < num_ssas; ++v) {
      const struct coalesce_cand *cand = plan_get(&plan, v);
      root[v] = cand && cand->kind == COALESCE_VEC_SRC ? cand->root.val : v;
   }

   unsigned *start = ralloc_array(mem_ctx, unsigned, num_ssas);
   unsigned *end = rzalloc_array(mem_ctx, unsigned, num_ssas);
   unsigned *width = rzalloc_array(mem_ctx, unsigned, num_ssas);
   memset(start, 0xff, sizeof(*start) * num_ssas);
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_COMP)
         continue;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned v = pdest->val;
         unsigned r = root[v];
         start[r] = MIN2(start[r], def_index[v]);
         end[r] = MAX3(end[r], MAX2(last_use[v], vec_end[v]), def_index[v]);
         if (r == v)
            width[r] = pco_ref_get_chans(*pdest);
      }
   }

   /* Register pressure per instruction, as live intervals of whole values. */
   int *delta = rzalloc_array(mem_ctx, int, num_instrs + 1);
   for (unsigned r = 0; r < num_ssas; ++r) {
      if (!width[r] || start[r] == ~0U)
         continue;

      delta[start[r]] += width[r];
      delta[MIN2(end[r], num_instrs - 1) + 1] -= width[r];
   }

   int pressure = 0;
   int peak = 0;
   int *at = rzalloc_array(mem_ctx, int, num_instrs);
   for (unsigned i = 0; i < num_instrs; ++i) {
      pressure += delta[i];
      at[i] = pressure;
      peak = MAX2(peak, pressure);
   }

   /* Below this every task slot fills anyway. */
   const struct pvr_device_info *dev_info = func->parent_shader->ctx->dev_info;
   if (peak <= (int)rogue_get_optimal_temps(dev_info) + 4) {
      ralloc_free(mem_ctx);
      return false;
   }

   /* Prefix count of instructions near the peak. */
   unsigned *near = rzalloc_array(mem_ctx, unsigned, num_instrs + 1);
   for (unsigned i = 0; i < num_instrs; ++i)
      near[i + 1] = near[i] + (at[i] + SPLIT_COMP_PEAK_MARGIN >= peak);

   pco_foreach_instr_in_func (comp, func) {
      if (comp->op != PCO_OP_COMP || !pco_ref_is_ssa(comp->src[0]) ||
          !pco_ref_is_ssa(comp->dest[0]) ||
          pco_ref_get_chans(comp->dest[0]) != 1) {
         continue;
      }

      unsigned d = comp->dest[0].val;
      unsigned offset = pco_ref_get_imm(comp->src[1]);
      if (offset < 32 && last_use[d] > comp->index + SPLIT_COMP_MIN_SPAN)
         long_chans[comp->src[0].val] |= BITFIELD_BIT(offset);
      else
         short_end[comp->src[0].val] =
            MAX2(short_end[comp->src[0].val], MAX2(last_use[d], comp->index));
   }

   pco_foreach_instr_in_func_safe (comp, func) {
      if (comp->op != PCO_OP_COMP || !pco_ref_is_ssa(comp->src[0]) ||
          !pco_ref_is_ssa(comp->dest[0]) ||
          pco_ref_get_chans(comp->dest[0]) != 1) {
         continue;
      }

      unsigned v = comp->src[0].val;
      pco_instr *vdef = def_instr[v];
      if (!vdef || vdef->op == PCO_OP_VEC || BITSET_TEST(other_use, v))
         continue;

      unsigned chans = pco_ref_get_chans(comp->src[0]);
      if (chans < 2 || chans > 32)
         continue;

      /* Worth it only if it frees more registers than it adds copies. */
      unsigned copies = util_bitcount(long_chans[v]);
      if (chans - copies <= copies)
         continue;

      unsigned offset = pco_ref_get_imm(comp->src[1]);
      if (!(long_chans[v] & BITFIELD_BIT(offset)))
         continue;

      /* Only worth a copy if the freed registers were live near the peak. */
      unsigned from = MAX2(short_end[v], def_index[v]) + 1;
      unsigned to = MIN2(vec_end[v], num_instrs - 1);
      if (from > to || near[to + 1] == near[from])
         continue;

      if (!detach_comp(func, comp, vdef, NULL))
         continue;

      progress = true;
   }

   ralloc_free(mem_ctx);
   return progress;
}

/**
 * \brief Register allocation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_ra(pco_shader *shader)
{
   assert(!shader->is_grouped);

   /* Instruction indices need to be ordered for live ranges. */
   pco_index(shader, false);

   bool split = false;
   pco_foreach_func_in_shader (func, shader)
      split |= split_long_comps(func);

   if (split)
      pco_index(shader, false);

   unsigned max_temps = rogue_get_temps(shader->ctx->dev_info);
   unsigned opt_temps = rogue_get_optimal_temps(shader->ctx->dev_info);
   bool alloc_max = PCO_DEBUG(RA_SKIP_OPT);

   if (pco_ra_temps) {
      max_temps = MIN2(max_temps, pco_ra_temps);
      opt_temps = MIN2(opt_temps, max_temps);
   }

   /* If any vertex input registers are already used, round up to the nearest
    * multiple of 4 as vertex input registers are allocated in blocks of 4.
    *
    * This number is used by default as the maximum safe number of vertex input
    * registers that can be used is not currently known.
    */
   unsigned hw_vtxins = ALIGN_POT(shader->data.common.vtxins,
                                  ROGUE_USRM_GRANULARITY_IN_REGISTERS);

   if (shader->stage != MESA_SHADER_FRAGMENT && !shader->is_internal) {
      if (PCO_DEBUG(ALLOC_EXTRA_VTXINS)) {
         hw_vtxins = MAX2(hw_vtxins, rogue_get_vtxins());
      }
   }

   /* FIXME: Temporarily disable vtxin allocation due to vec handling bug. */
   hw_vtxins = 0;

   /* TODO: different number of temps available if preamble/phase change. */
   /* TODO: different number of temps available if barriers are in use. */
   /* TODO: support for internal registers. */
   pco_ra_ctx ctx = {
      .allocable_vtxins = hw_vtxins,
      .allocable_interns = 0,
   };

   if (shader->stage == MESA_SHADER_COMPUTE) {
      unsigned wg_size = shader->data.cs.workgroup_size[0] *
                         shader->data.cs.workgroup_size[1] *
                         shader->data.cs.workgroup_size[2];
      max_temps = rogue_max_wg_temps(shader->ctx->dev_info,
                                     max_temps,
                                     wg_size,
                                     shader->data.common.uses.barriers);
      if (max_temps <= opt_temps)
         alloc_max |= true;
   }

   bool progress = false;

   /* Perform register allocation for the preamble function, if present. */
   pco_func *preamble = pco_preamble(shader);
   if (preamble) {
      /* We don't care about utilization as there's only one instance running,
       * use up to all of the available temps (but only temps).
       */
      pco_ra_ctx preamble_ctx = {
         .state = PCO_RA_CTX_STATE_MAXIMUM,
         .allocable_temps = max_temps,
         .allocable_vtxins = 0u,
         .allocable_interns = 0u,
      };

      progress |= pco_ra_func(preamble, &preamble_ctx);
      assert(preamble_ctx.state == PCO_RA_CTX_STATE_DONE);

      shader->data.common.preamble_temps = preamble->temps;
      assert(!preamble->vtxins);
   }

   /* Perform register allocation for each function. */
   pco_foreach_func_in_shader (func, shader) {
      /* Skip preamble, has its own temps. */
      if (func->type == PCO_FUNC_TYPE_PREAMBLE)
         continue;

      ctx.state = PCO_RA_CTX_STATE_OPTIMAL;
      ctx.allocable_temps = opt_temps;
      if (alloc_max) {
         ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         ctx.allocable_temps = max_temps;
      }
      progress |= preproc_vecs(func);
      struct util_dynarray detach_log;
      util_dynarray_init(&detach_log, NULL);
      ctx.detach_log =
         ctx.state == PCO_RA_CTX_STATE_OPTIMAL ? &detach_log : NULL;
      ctx.detach_rounds = 0;
      while (ctx.state != PCO_RA_CTX_STATE_DONE) {
         ctx.retry_optimal = false;
         progress |= pco_ra_func(func, &ctx);
         if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL && !ctx.retry_optimal) {
            /* Fallback to maximum temp allocation in case optimal allocation
             * fails, without the copies detached for it.
             */
            if (util_dynarray_num_elements(&detach_log, pco_instr *)) {
               undo_detaches(func, &detach_log);
               pco_index(shader, false);
            }

            ctx.detach_log = NULL;
            ctx.detach_rounds = 0;
            ctx.allocable_temps = max_temps;
            ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         }
      }
      ctx.detach_log = NULL;
      util_dynarray_fini(&detach_log);
      shader->data.common.temps = MAX2(shader->data.common.temps, func->temps);
      shader->data.common.vtxins =
         MAX2(shader->data.common.vtxins, func->vtxins);
   }

   shader->data.common.spilled_temps = ctx.spilled_temps;
   return progress;
}
