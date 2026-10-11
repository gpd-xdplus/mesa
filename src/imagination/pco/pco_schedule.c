/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_schedule.c
 *
 * \brief PCO instruction scheduling pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"

#include <stdbool.h>
#include <stdlib.h>

/**
 * \brief Schedules instructions and inserts waits.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
/* SSA values and virtual registers are both scheduling values here. */
static inline bool ref_is_value(pco_ref ref)
{
   return pco_ref_is_ssa(ref) || pco_ref_is_vreg(ref);
}

static inline unsigned ref_key(pco_ref ref)
{
   return pco_ref_is_ssa(ref) ? ref.val : (pco_ref_get_reg_index(ref) | (1u << 31));
}

static bool instr_uses_drc(const pco_instr *instr)
{
   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_drc(*psrc))
         return true;
   }

   return false;
}

static bool instr_touches_vreg(const pco_instr *instr, unsigned index)
{
   pco_foreach_instr_src (psrc, instr) {
      if (ref_is_value(*psrc) && ref_key(*psrc) == index)
         return true;
   }

   pco_foreach_instr_dest (pdest, instr) {
      if (ref_is_value(*pdest) && ref_key(*pdest) == index)
         return true;
   }

   return false;
}

/* Instructions a sample must not be moved across: memory writes, waits,
 * control flow and anything with side effects.
 */
static bool instr_is_barrier(const pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_ST:
   case PCO_OP_ST32:
   case PCO_OP_ST32_REGBL:
   case PCO_OP_ST_REGBL:
   case PCO_OP_ST_TILED:
   case PCO_OP_ATOMIC:
   case PCO_OP_CMPXCHG_ATOMIC:
   case PCO_OP_IADD32_ATOMIC:
   case PCO_OP_LOGICAL_ATOMIC:
   case PCO_OP_MAX_ATOMIC:
   case PCO_OP_MIN_ATOMIC:
   case PCO_OP_XCHG_ATOMIC:
   case PCO_OP_MUTEX:
   case PCO_OP_FENCE:
   case PCO_OP_FLUSH_DMA:
   case PCO_OP_FLUSH_P0:
   case PCO_OP_WDF:
   case PCO_OP_IDF:
   case PCO_OP_DEPTHF:
   case PCO_OP_ALPHAF:
   case PCO_OP_ALPHATST:
   case PCO_OP_EMITPIX:
   case PCO_OP_UVSW_EMIT:
   case PCO_OP_UVSW_EMIT_ENDTASK:
   case PCO_OP_UVSW_ENDTASK:
   case PCO_OP_UVSW_WRITE:
   case PCO_OP_UVSW_WRITE_EMIT_ENDTASK:
   case PCO_OP_SAVL:
   case PCO_OP_SETL:
   case PCO_OP_SAVMSK:
   case PCO_OP_SPILL:
   case PCO_OP_UNSPILL:
   case PCO_OP_SMP_WRT:
   case PCO_OP_SMP_WRT_DYNIDX:
   case PCO_OP_BR:
   case PCO_OP_BR_NEXT:
   case PCO_OP_BR_SKIP_NEXT:
   case PCO_OP_BREAK:
   case PCO_OP_CONTINUE:
   case PCO_OP_CNDST:
   case PCO_OP_CNDEF:
   case PCO_OP_CNDEND:
   case PCO_OP_CNDLT:
   case PCO_OP_CNDSM:
   case PCO_OP_VOTE:
   case PCO_OP_DITR:
   case PCO_OP_DITRP:
   case PCO_OP_DITRP_READ:
   case PCO_OP_DITRP_WRITE:
   case PCO_OP_WOP:
      return true;
   default:
      return false;
   }
}

#define PCO_SCHED_MAX_OUTSTANDING 8
#define PCO_SCHED_MAX_SINK_DWORDS 16

static bool instr_defines_vreg(const pco_instr *instr, unsigned index)
{
   pco_foreach_instr_dest (pdest, instr) {
      if (ref_is_value(*pdest) && ref_key(*pdest) == index)
         return true;
   }

   return false;
}

static void index_block(pco_block *block)
{
   unsigned n = 0;
   pco_foreach_instr_in_block (instr, block)
      instr->index = n++;
}

/* A sample, with the part of its dependency cone that sits after the nearest
 * earlier sample, moves up next to that sample: a run of independent samples
 * then goes out before the first wait.
 */
static bool hoist_samples(pco_func *func)
{
   bool progress = false;

   pco_foreach_block_in_func (block, func) {
      index_block(block);

      pco_foreach_instr_in_block_safe (instr, block) {
         if (instr->op != PCO_OP_SMP && instr->op != PCO_OP_SMP_DYNIDX)
            continue;

         bool vreg_dests = instr->num_dests > 0;
         pco_foreach_instr_dest (pdest, instr) {
            if (!pco_ref_is_null(*pdest) && !ref_is_value(*pdest))
               vreg_dests = false;
         }
         if (!vreg_dests)
            continue;

         /* The nearest earlier sample, with no barrier or other DRC op and
          * at most the outstanding limit of samples in between.
          */
         pco_instr *anchor = NULL;
         unsigned outstanding = 1;
         for (pco_instr *it = list_entry(instr->link.prev, pco_instr, link);
              &it->link != &block->instrs;
              it = list_entry(it->link.prev, pco_instr, link)) {
            if (instr_is_barrier(it))
               break;
            if (!instr_uses_drc(it))
               continue;
            if (it->op != PCO_OP_SMP && it->op != PCO_OP_SMP_DYNIDX)
               break;
            /* Samples still outstanding at it: issued earlier in this
             * stretch with no use of their result before it.
             */
            unsigned run = 1;
            for (pco_instr *jt = list_entry(it->link.prev, pco_instr, link);
                 &jt->link != &block->instrs && !instr_is_barrier(jt);
                 jt = list_entry(jt->link.prev, pco_instr, link)) {
               if (jt->op != PCO_OP_SMP && jt->op != PCO_OP_SMP_DYNIDX)
                  continue;
               bool used = false;
               pco_foreach_instr_dest (pdest, jt) {
                  if (!ref_is_value(*pdest))
                     continue;
                  for (pco_instr *kt = list_entry(jt->link.next, pco_instr, link);
                       kt != it; kt = list_entry(kt->link.next, pco_instr, link)) {
                     if (instr_touches_vreg(kt, ref_key(*pdest)))
                        used = true;
                  }
               }
               if (!used)
                  run++;
            }
            if (run + outstanding > PCO_SCHED_MAX_OUTSTANDING)
               break;
            anchor = it;
            break;
         }
         if (!anchor || anchor->link.next == &instr->link)
            continue;

         /* Cone: instructions between anchor and instr that instr depends on. */
         unsigned lo = anchor->index, hi = instr->index;
         bool ok = true;
         unsigned count = 0;
         /* Mark with a pass over the range in reverse; instr->index is reused
          * as a flag by negating nothing: keep a small bitmap instead.
          */
         bool *in_cone = calloc(hi - lo + 1, sizeof(bool));
         in_cone[hi - lo] = true;
         for (pco_instr *it = instr; it != anchor;
              it = list_entry(it->link.prev, pco_instr, link)) {
            if (!in_cone[it->index - lo])
               continue;
            if (it != instr && (instr_is_barrier(it) || instr_uses_drc(it))) {
               ok = false;
               break;
            }
            /* Only value writes are tracked; a hardware destination pins it. */
            pco_foreach_instr_dest (pdest, it) {
               if (!pco_ref_is_null(*pdest) && !ref_is_value(*pdest))
                  ok = false;
            }
            if (!ok)
               break;
            count++;
            pco_foreach_instr_src (psrc, it) {
               if (!ref_is_value(*psrc))
                  continue;
               unsigned idx = ref_key(*psrc);
               for (pco_instr *jt = list_entry(it->link.prev, pco_instr, link);
                    jt != anchor; jt = list_entry(jt->link.prev, pco_instr, link)) {
                  if (instr_defines_vreg(jt, idx)) {
                     in_cone[jt->index - lo] = true;
                     break;
                  }
               }
               /* A source defined by the anchor itself keeps the order. */
               if (instr_defines_vreg(anchor, idx))
                  ok = false;
            }
         }
         if (ok && count <= 32) {
            /* Move the cone, in order, to just after the anchor. */
            pco_instr *tail = anchor;
            for (pco_instr *it = list_entry(anchor->link.next, pco_instr, link);
                 &it->link != &block->instrs;) {
               pco_instr *next = list_entry(it->link.next, pco_instr, link);
               if (it->index <= hi && in_cone[it->index - lo]) {
                  list_del(&it->link);
                  list_add(&it->link, &tail->link);
                  tail = it;
               }
               if (it == instr)
                  break;
               it = next;
            }
            index_block(block);
            progress = true;
         }
         free(in_cone);
      }
   }

   return progress;
}

/* The wait for a DRC op's result sinks to its first use in the block, so
 * independent work overlaps the latency.
 */
static pco_cursor wait_cursor(pco_instr *instr, pco_ref drc)
{
   pco_block *block = instr->parent_block;
   bool vreg_dests = instr->num_dests > 0;
   bool has_value = false;

   pco_foreach_instr_dest (pdest, instr) {
      if (!pco_ref_is_null(*pdest) && !ref_is_value(*pdest))
         vreg_dests = false;
      if (ref_is_value(*pdest))
         has_value = true;
   }

   /* Feedback and stores (alphaf, depthf, st) have no result to wait for:
    * their wait orders them, so it stays right behind them.
    */
   if (!vreg_dests || !has_value || instr_is_barrier(instr))
      return pco_cursor_after_instr(instr);

   /* The result and every component extracted from it. */
   unsigned keys[64];
   unsigned num_keys = 0;

   pco_foreach_instr_dest (pdest, instr) {
      if (ref_is_value(*pdest) && num_keys < ARRAY_SIZE(keys))
         keys[num_keys++] = ref_key(*pdest);
   }

   pco_instr *last = instr;
   unsigned crossed = 0;
   list_for_each_entry_from (pco_instr, it, instr, &block->instrs, link) {
      if (it == instr)
         continue;

      /* A wait on the same counter ahead of any use already covers this op. */
      if (it->op == PCO_OP_WDF && pco_refs_are_equal(it->src[0], drc, true))
         return pco_cursor_before_instr(it);

      if (it->op == PCO_OP_WDF || it->op == PCO_OP_IDF || instr_is_barrier(it))
         return pco_cursor_after_instr(last);

      /* An unwaited result cannot spill: only so many may be live at once. */
      if (instr_uses_drc(it)) {
         pco_foreach_instr_dest (pdest, it) {
            if (ref_is_value(*pdest))
               crossed += pco_ref_get_chans(*pdest);
         }
         if (crossed > PCO_SCHED_MAX_SINK_DWORDS)
            return pco_cursor_after_instr(last);
      }

      bool touches = false;
      for (unsigned k = 0; k < num_keys && !touches; k++)
         touches = instr_touches_vreg(it, keys[k]);

      /* Extracting a component reads nothing yet: its result is the use. */
      if (touches && it->op == PCO_OP_COMP && it->num_dests == 1 &&
          ref_is_value(it->dest[0]) && num_keys < ARRAY_SIZE(keys)) {
         keys[num_keys++] = ref_key(it->dest[0]);
         last = it;
         continue;
      }

      if (touches)
         return pco_cursor_after_instr(last);

      last = it;
   }

   return pco_cursor_after_instr(last);
}

/* A wait with nothing issued on its counter since the previous wait in the
 * block waits for nothing: two ops sharing one wait each got their own.
 */
static bool drop_empty_waits(pco_func *func)
{
   bool progress = false;

   pco_foreach_block_in_func (block, func) {
      /* Ops from earlier blocks may still be outstanding. */
      bool pending[2] = { true, true };

      pco_foreach_instr_in_block_safe (instr, block) {
         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_drc(*psrc))
               continue;

            unsigned drc = pco_ref_get_drc(*psrc) == PCO_DRC_0 ? 0 : 1;
            if (instr->op != PCO_OP_WDF) {
               pending[drc] = true;
            } else if (pending[drc]) {
               pending[drc] = false;
            } else {
               pco_instr_delete(instr);
               progress = true;
            }

            break;
         }
      }
   }

   return progress;
}

/* An instruction the post-RA pairing can put in a group with another. */
static bool pair_part(const pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_MBYP:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
      break;

   case PCO_OP_FMAD:
      if (pco_instr_get_lp(instr))
         return false;
      break;

   default:
      return false;
   }

   if (pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX ||
       pco_instr_get_rpt(instr) != 1 || pco_instr_get_olchk(instr) ||
       pco_instr_get_atom(instr) || pco_instr_get_end(instr)) {
      return false;
   }

   if (instr->num_dests != 1 || !pco_ref_is_ssa(instr->dest[0]) ||
       pco_ref_get_chans(instr->dest[0]) != 1) {
      return false;
   }

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_vreg(*psrc) || pco_ref_is_drc(*psrc) ||
          pco_ref_get_chans(*psrc) != 1) {
         return false;
      }
   }

   return true;
}

static bool instr_reads_ssa(const pco_instr *instr, unsigned val)
{
   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_ssa(*psrc) && psrc->val == val)
         return true;
   }

   return false;
}

/* Whether a pairable instruction may be moved across another one. */
static bool instr_is_crossable(const pco_instr *instr)
{
   if (instr_is_barrier(instr) || instr_uses_drc(instr))
      return false;

   if (pco_instr_has_exec_cnd(instr) &&
       pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX)
      return false;

   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_vreg(*pdest))
         return false;
   }

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_vreg(*psrc))
         return false;
   }

   return true;
}

#define PAIR_HOIST_WINDOW 12

/**
 * \brief Puts an independent simple ALU instruction behind each one whose
 * successor depends on it.
 *
 * The post-RA pairing only joins neighbours; chains of dependent arithmetic
 * leave every instruction alone in its group. Before RA the nearest later
 * instruction that depends on nothing in between is hoisted up to be the
 * partner, so two chains run interleaved.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any instruction moved.
 */
bool pco_schedule_pairs(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(NO_ALU_PAIR))
      return false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         pco_instr *instr = pco_first_instr(block);
         while (instr && instr->parent_block == block) {
            pco_instr *next = pco_next_instr(instr);
            if (!pair_part(instr) || !next || next->parent_block != block) {
               instr = next;
               continue;
            }

            /* Already has its partner. */
            if (pair_part(next) && !instr_reads_ssa(next, instr->dest[0].val)) {
               instr = pco_next_instr(next);
               continue;
            }

            /* SSA values defined between instr and the candidate. */
            unsigned defs[PAIR_HOIST_WINDOW * 4];
            unsigned num_defs = 0;
            defs[num_defs++] = instr->dest[0].val;

            pco_instr *cand = next;
            for (unsigned w = 0; w < PAIR_HOIST_WINDOW && cand &&
                                 cand->parent_block == block;
                 ++w, cand = pco_next_instr(cand)) {
               if (!instr_is_crossable(cand))
                  break;

               bool independent = pair_part(cand);
               for (unsigned d = 0; d < num_defs && independent; ++d)
                  independent = !instr_reads_ssa(cand, defs[d]);

               if (independent) {
                  list_del(&cand->link);
                  list_add(&cand->link, &instr->link);
                  next = pco_next_instr(cand);
                  progress = true;
                  break;
               }

               pco_foreach_instr_dest (pdest, cand) {
                  if (num_defs == ARRAY_SIZE(defs))
                     break;
                  if (pco_ref_is_ssa(*pdest))
                     defs[num_defs++] = pdest->val;
               }
               if (num_defs == ARRAY_SIZE(defs))
                  break;
            }

            instr = next;
         }
      }
   }

   return progress;
}

bool pco_schedule(pco_shader *shader)
{
   bool progress = false;
   pco_builder b;

   pco_foreach_func_in_shader (func, shader) {
      progress |= hoist_samples(func);

      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op == PCO_OP_WDF || instr->op == PCO_OP_IDF)
            continue;

         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_drc(*psrc))
               continue;

            pco_cursor cursor = wait_cursor(instr, *psrc);
            if (cursor.option == PCO_CURSOR_BEFORE_INSTR &&
                cursor.instr->op == PCO_OP_WDF)
               break;

            b = pco_builder_create(func, cursor);

            if ((instr->op == PCO_OP_ST32 || instr->op == PCO_OP_ST32_REGBL) &&
                pco_instr_get_idf(instr)) {
               pco_ref addr = pco_ref_chans(instr->src[3], 2);
               pco_idf(&b, *psrc, addr);
               pco_instr_set_idf(instr, false);
            }

            pco_wdf(&b, *psrc);

            progress = true;
            break;
         }
      }

      progress |= drop_empty_waits(func);
   }

   return progress;
}
