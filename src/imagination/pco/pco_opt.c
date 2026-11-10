/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_opt.c
 *
 * \brief PCO optimization passes.
 */

#include "pco.h"
#include "pco_builder.h"
#include "util/bitscan.h"
#include <stdio.h>
#include <string.h>
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>

/** Source use. */
struct pco_use {
   pco_instr *instr;
   pco_ref *psrc;
};

/** Shared optimization context. */
struct pco_opt_ctx {
   void *mem_ctx;
   struct util_dynarray mods;
};

/**
 * \brief Prepares modifiers and their users for propagation.
 *
 * Instructions with commutative sources may use a modifier in the source which
 * can't have said modifier applied to it, e.g. fadd can have {abs,neg,flr} set
 * in src0, but src1 only supports abs.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_prep_mods(pco_shader *shader,
                                     struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_init(&ctx->mods, ctx->mem_ctx);

   /* TODO: support for more modifiers/ops. */
   /* TODO: support cases where > 1 modifier can be applied (e.g. .abs.neg),
    * and where modifiers might need to be applied on more than one source.
    */
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (mod, func) {
         if (mod->op != PCO_OP_FNEG && mod->op != PCO_OP_FABS &&
             mod->op != PCO_OP_FFLR)
            continue;

         pco_foreach_instr_in_func_from (instr, mod) {
            /* A csel takes the mod on its tested source as a tcsel, whose
             * true value is then unmodified.
             */
            if (instr->op == PCO_OP_CSEL && mod->op != PCO_OP_FFLR &&
                pco_ref_is_ssa(instr->src[0]) &&
                instr->src[0].val == mod->dest[0].val &&
                !pco_ref_has_mods_set(instr->src[1])) {
               instr->op = PCO_OP_TCSEL;
               progress = true;
               continue;
            }

            if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL)
               continue;

            pco_ref *match_src = NULL;
            pco_ref *other_src = NULL;
            pco_foreach_instr_src (psrc, instr) {
               if (!pco_ref_is_ssa(*psrc) || psrc->val != mod->dest[0].val)
                  other_src = psrc;
               else
                  match_src = psrc;
            }

            /* Instruction doesn't use the mod. */
            if (!match_src)
               continue;

            /* Mod used in *both* sources; swapping would do nothing. */
            if (!other_src)
               continue;

            unsigned match_src_index = match_src - instr->src;
            unsigned other_src_index = other_src - instr->src;

            bool match_has_mod = false;
            bool other_has_mod = false;

            switch (mod->op) {
            case PCO_OP_FNEG:
               match_has_mod = pco_instr_src_has_neg(instr, match_src_index);
               other_has_mod = pco_instr_src_has_neg(instr, other_src_index);
               break;

            case PCO_OP_FABS:
               match_has_mod = pco_instr_src_has_abs(instr, match_src_index);
               other_has_mod = pco_instr_src_has_abs(instr, other_src_index);
               break;

            case PCO_OP_FFLR:
               match_has_mod = pco_instr_src_has_flr(instr, match_src_index);
               other_has_mod = pco_instr_src_has_flr(instr, other_src_index);
               break;

            default:
               UNREACHABLE("");
            }

            /* Source can already have the mod set. */
            if (match_has_mod)
               continue;

            /* Other source can't have the mod set either. */
            if (!other_has_mod)
               continue;

            /* Swap the sources. */
            pco_ref tmp = *match_src;
            *match_src = *other_src;
            *other_src = tmp;

            progress = true;
         }

         /* Rewrite the mod op to a mov. */
         pco_ref src = mod->src[0];
         switch (mod->op) {
         case PCO_OP_FNEG:
            src = pco_ref_neg(src);
            break;

         case PCO_OP_FABS:
            src = pco_ref_abs(src);
            break;

         case PCO_OP_FFLR:
            src = pco_ref_flr(src);
            break;

         default:
            UNREACHABLE("");
         }

         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(mod));
         pco_instr *mov = pco_mov(&b, mod->dest[0], src);
         util_dynarray_append(&ctx->mods, mov);
         pco_instr_delete(mod);

         progress = true;
      }
   }

   return progress;
}

/**
 * \brief Lowers modifiers to hardware instructions.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_lower_mods(pco_shader *shader,
                                      struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_foreach (&ctx->mods, pco_instr *, pmod) {
      pco_instr *mod = *pmod;

      pco_builder b =
         pco_builder_create(mod->parent_func, pco_cursor_before_instr(mod));

      if (mod->src[0].flr)
         pco_fadd(&b, mod->dest[0], mod->src[0], pco_nzero);
      else
         pco_mbyp(&b, mod->dest[0], mod->src[0]);

      pco_instr_delete(mod);

      progress = true;
   }

   return progress;
}

/**
 * \brief Checks if an instruction can be back-propagated.
 *
 * \param[in] to Instruction being back-propagated to.
 * \param[in] from Instruction being back-propagated from.
 * \return True if from can be back-propagated.
 */
static inline bool can_back_prop_instr(const pco_instr *to,
                                       const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Ensure any op mods set in from can also be set in to. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod) &&
          !pco_instr_has_mod(to, mod))
         return false;
   }

   return true;
}

/**
 * \brief Transfers any op mods that have been set.
 *
 * \param[in] to Instruction receiving the op mods.
 * \param[in] from Instruction providing the op mods.
 */
static inline void xfer_set_op_mods(pco_instr *to, const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Transfer set op mods. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod)) {
         assert(pco_instr_has_mod(to, mod));
         pco_instr_set_mod(to, mod, pco_instr_get_mod(from, mod));
      }
   }
}

/**
 * \brief Tries to back-propagate an instruction.
 *
 * \param[in] uses Global list of uses.
 * \param[in] instr Instruction to try and back-propagate.
 * \return True if back-propagation was successful.
 */
static inline bool try_back_prop_instr(struct pco_use *uses, pco_instr *instr)
{
   pco_ref *pdest_to = &instr->dest[0];
   if (instr->num_dests != 1 || !pco_ref_is_ssa(*pdest_to))
      return false;

   struct pco_use *use = &uses[pdest_to->val];
   if (!use->instr)
      return false;

   /* TODO: allow propagating instructions which can have their dest/op
    * modifiers set to perform the same operations as use source modifiers.
    *
    * Make sure to check in can_back_prop_instr when implementing this.
    * We're fine for now since mov has no settable dest mods.
    */
   if (use->instr->op != PCO_OP_MOV || pco_ref_has_mods_set(*use->psrc))
      return false;

   if (!can_back_prop_instr(instr, use->instr))
      return false;

   pco_ref *pdest_from = &use->instr->dest[0];

   if (pco_ref_is_idx_reg(*pdest_from))
      return false;

   /* RA resolves a comp into its vector's registers: no hardware dest. */
   if (instr->op == PCO_OP_COMP && pco_ref_is_reg(*pdest_from))
      return false;

   if (pco_ref_is_reg(*pdest_from) &&
       pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_PIXOUT) {
      /* Only F16SOP writes the pixel output directly. */
      if (instr->op != PCO_OP_SOP)
         return false;

      bool has_isp_fb = false;

      pco_foreach_instr_in_func_from_rev (rev_instr, use->instr) {
         if (rev_instr == instr)
            break;

         if (rev_instr->op == PCO_OP_ALPHAF || rev_instr->op == PCO_OP_DEPTHF) {
            has_isp_fb = true;
            break;
         }
      }

      if (has_isp_fb)
         return false;

      /* Don't move pixout regs into instructions that already use them,
       * F16SOP aside: it may read and write the same one.
       */
      pco_foreach_instr_src (psrc, instr) {
         if (instr->op == PCO_OP_SOP)
            break;

         if (pco_ref_is_reg(*psrc) &&
             pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT) {
            return false;
         }
      }
   }

   assert(pco_ref_get_bits(*pdest_from) == pco_ref_get_bits(*pdest_to));
   assert(pco_ref_get_chans(*pdest_from) == pco_ref_get_chans(*pdest_to));
   assert(!pco_ref_has_mods_set(*pdest_from) &&
          !pco_ref_has_mods_set(*pdest_to));

   /* Propagate the destination and the set op mods. */
   /* TODO: types? */
   *pdest_to = *pdest_from;
   xfer_set_op_mods(instr, use->instr);
   pco_instr_delete(use->instr);

   return true;
}

/**
 * \brief Instruction back-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any back-propagations were performed.
 */
static inline bool pco_opt_back_prop(pco_shader *shader)
{
   bool progress = false;
   struct pco_use *uses;
   BITSET_WORD *multi_uses;

   pco_foreach_func_in_shader_rev (func, shader) {
      uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      multi_uses = rzalloc_array_size(uses,
                                      sizeof(*multi_uses),
                                      BITSET_WORDS(func->next_ssa));

      pco_foreach_instr_in_func_safe_rev (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (BITSET_TEST(multi_uses, psrc->val) || uses[psrc->val].instr) {
               BITSET_SET(multi_uses, psrc->val);
               uses[psrc->val].instr = NULL;
               continue;
            }

            uses[psrc->val] = (struct pco_use){
               .instr = instr,
               .psrc = psrc,
            };
         }

         progress |= try_back_prop_instr(uses, instr);
      }

      ralloc_free(uses);
   }

   return progress;
}

/**
 * \brief Checks if a source can be forward-propagated.
 *
 * \param[in] to_instr Instruction being forward-propagated to.
 * \param[in] to Source being forward-propagated to.
 * \param[in] from Source being forward-propagated from.
 * \return True if from can be forward-propagated.
 */
static inline bool can_fwd_prop_src(const pco_instr *to_instr,
                                    const pco_ref *to,
                                    const pco_ref *from)
{
   /* Check sizes. */
   if (pco_ref_get_bits(*from) != pco_ref_get_bits(*to))
      return false;

   if (pco_ref_get_chans(*from) != pco_ref_get_chans(*to))
      return false;

   /* See if the modifiers can be propagated. */
   unsigned to_src_index = to - to_instr->src;
   if (pco_ref_has_mods_set(*from)) {
      if (from->oneminus && !pco_instr_src_has_oneminus(to_instr, to_src_index))
         return false;
      if (from->clamp && !pco_instr_src_has_clamp(to_instr, to_src_index))
         return false;
      if (from->flr && !pco_instr_src_has_flr(to_instr, to_src_index))
         return false;
      if (from->abs && !pco_instr_src_has_abs(to_instr, to_src_index))
         return false;
      if (from->neg && !pco_instr_src_has_neg(to_instr, to_src_index))
         return false;
      if (from->elem && !pco_instr_src_has_elem(to_instr, to_src_index))
         return false;
   }

   /* TODO: Also need to consider whether the source can be represented in the
    * propagated instruction.
    *  Or, a legalize pass to insert movs; probably better since
    * feature/arch-agnostic.
    */

   /* F16SOP reads the pixel output in its S0 slot directly. */
   if (pco_ref_is_reg(*from) &&
       pco_ref_get_reg_class(*from) == PCO_REG_CLASS_PIXOUT &&
       !(to_instr->op == PCO_OP_SOP && to == &to_instr->src[0])) {
      return false;
   }

   /* Memory accesses stall forever on an operand read from shared registers. */
   if (pco_ref_is_reg(*from) &&
       pco_ref_get_reg_class(*from) == PCO_REG_CLASS_SHARED) {
      /* Past sh255 a shared register is read through an index register,
       * which integer multiply-adds get wrong: only moves read those.
       */
      if (from->val > 255 && to_instr->op != PCO_OP_MBYP &&
          to_instr->op != PCO_OP_VEC) {
         return false;
      }

      switch (to_instr->op) {
      case PCO_OP_LD:
      case PCO_OP_LD_REGBL:
      case PCO_OP_ST:
      case PCO_OP_ST_REGBL:
      case PCO_OP_ST32:
      case PCO_OP_ST32_REGBL:
      case PCO_OP_ATOMIC:
         return false;

      /* The swap value goes through the movc's fte path; a shared register
       * there reads wrong, so the compare never matches.
       */
      case PCO_OP_CMPXCHG_ATOMIC:
         return false;

      case PCO_OP_OP_ATOMIC_OFFSET:
         if (pco_instr_get_atom_op(to_instr) == PCO_ATOM_OP_CMPXCHG)
            return false;
         break;

      default:
         break;
      }
   }

   return true;
}

/**
 * \brief Tries to forward-propagate an instruction.
 *
 * \param[in] writes Global list of writes.
 * \param[in] instr Instruction to try and forward-propagate.
 * \return True if forward-propagation was successful.
 */
static inline bool try_fwd_prop_instr(pco_instr **writes, pco_instr *instr)
{
   bool progress = false;

   pco_foreach_instr_src_ssa (psrc, instr) {
      pco_instr *parent_instr = writes[psrc->val];

      if (!parent_instr || parent_instr->op != PCO_OP_MOV)
         continue;

      if (!can_fwd_prop_src(instr, psrc, &parent_instr->src[0]))
         continue;

      /* Propagate the source. */
      pco_ref repl = parent_instr->src[0];
      if (psrc->flr)
         repl = pco_ref_flr(repl);
      else if (psrc->abs)
         repl = pco_ref_abs(repl);

      repl.neg ^= psrc->neg;

      /* TODO: types? */
      *psrc = repl;

      if (pco_instr_has_olchk(parent_instr) &&
          pco_instr_get_olchk(parent_instr)) {
         assert(pco_instr_has_olchk(instr));
         pco_instr_set_olchk(instr, true);
      }

      progress = true;
   }

   return progress;
}

/**
 * \brief Instruction forward-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any forward-propagations were performed.
 */
static inline bool pco_opt_fwd_prop(pco_shader *shader)
{
   bool progress = false;
   pco_instr **writes;

   pco_foreach_func_in_shader (func, shader) {
      writes = rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         progress |= try_fwd_prop_instr(writes, instr);
      }

      ralloc_free(writes);
   }

   return progress;
}

/**
 * \brief Pass to propagate comp instructions referencing hw registers.
 *
 * One forward walk: each use follows its comp, so sources are rewritten from
 * a table of the comps seen so far.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any hw reg propagations were performed.
 */
static inline bool pco_opt_prop_hw_comps(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_ref *repls = NULL;

      pco_foreach_instr_in_func_safe (instr, func) {
         if (repls) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               pco_ref repl = repls[psrc->val];
               if (pco_ref_is_null(repl))
                  continue;

               if (psrc->flr)
                  repl = pco_ref_flr(repl);
               else if (psrc->abs)
                  repl = pco_ref_abs(repl);

               repl.neg ^= psrc->neg;

               /* TODO: types? */
               *psrc = repl;
               progress = true;
            }
         }

         if (instr->op != PCO_OP_COMP)
            continue;

         pco_ref vec_src = instr->src[0];
         if (pco_ref_is_ssa(vec_src))
            continue;

         pco_ref dest = instr->dest[0];
         assert(pco_ref_is_ssa(dest));

         unsigned offset = pco_ref_get_imm(instr->src[1]);

         /* Construct a replacement scalar reference. */
         pco_ref repl = vec_src;
         repl = pco_ref_chans(repl, 1);
         repl = pco_ref_offset(repl, offset);

         if (!repls) {
            repls = rzalloc_array_size(NULL, sizeof(*repls), func->next_ssa);
            for (unsigned u = 0; u < func->next_ssa; ++u)
               repls[u] = pco_ref_null();
         }
         repls[dest.val] = repl;

         pco_instr_delete(instr);
      }

      ralloc_free(repls);
   }

   return progress;
}

/**
 * \brief Performs shader optimizations.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_opt(pco_shader *shader)
{
   bool progress = false;
   struct pco_opt_ctx ctx = { .mem_ctx = ralloc_context(NULL) };

   PCO_PASS(progress, shader, pco_opt_prep_mods, &ctx);
   PCO_PASS(progress, shader, pco_opt_back_prop);
   PCO_PASS(progress, shader, pco_opt_fwd_prop);
   /* TODO: Track whether there are any comp instructions referencing hw
    * registers resulting from the previous passes, and only run
    * pco_opt_prop_hw_comps if this is the case.
    */

   PCO_PASS(progress, shader, pco_opt_prop_hw_comps);

   PCO_PASS(progress, shader, pco_opt_lower_mods, &ctx);
   ralloc_free(ctx.mem_ctx);
   return progress;
}

/**
 * \brief Checks whether an instruction has side-effects.
 *
 * \param[in] instr Instruction to check.
 * \return True if the instruction has side-effects.
 */
static inline bool instr_has_side_effects(pco_instr *instr)
{
   /* Atomic instructions. */
   if (pco_instr_has_atom(instr) && pco_instr_get_atom(instr))
      return true;

   switch (instr->op) {
   case PCO_OP_ATOMIC:
   case PCO_OP_FDSX:
   case PCO_OP_FDSY:

   /* TODO: we don't really want to mark this as having side-effects, but
    * idfwdf does smp without using the results.
    */
   case PCO_OP_SMP:

   case PCO_OP_IADD32_ATOMIC:
   case PCO_OP_XCHG_ATOMIC:
   case PCO_OP_CMPXCHG_ATOMIC:
   case PCO_OP_MIN_ATOMIC:
   case PCO_OP_MAX_ATOMIC:
   case PCO_OP_LOGICAL_ATOMIC:

   case PCO_OP_OP_ATOMIC_OFFSET:

   case PCO_OP_FLUSH_DMA:

      return true;

   default:
      break;
   }

   /* TODO:
    * - gradient
    * - conditional
    * - sample writes (+ set the destination pointer to point to the write data)
    * - others
    */
   return false;
}

/**
 * \brief Performs DCE.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_dce(pco_shader *shader)
{
   bool progress = false;
   BITSET_WORD *ssa_used;
   BITSET_WORD *vreg_used;

   pco_foreach_func_in_shader (func, shader) {
      ssa_used = rzalloc_array_size(NULL,
                                    sizeof(*ssa_used),
                                    BITSET_WORDS(func->next_ssa));

      vreg_used = rzalloc_array_size(NULL,
                                     sizeof(*vreg_used),
                                     BITSET_WORDS(func->next_vreg));

      /* Collect used SSA/vreg sources. */
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_vreg_ssa (psrc, instr) {
            if (pco_ref_is_ssa(*psrc))
               BITSET_SET(ssa_used, psrc->val);
            else
               BITSET_SET(vreg_used, psrc->val);
         }
      }

      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            BITSET_SET(ssa_used, pif->cond.val);
         else
            BITSET_SET(vreg_used, pif->cond.val);
      }

      /* Remove instructions with unused SSA/vreg destinations (if they also
       * have no side-effects).
       */
      pco_foreach_instr_in_func_safe (instr, func) {
         bool has_dce_dests = false;
         bool dests_used = false;

         pco_foreach_instr_dest_vreg_ssa (pdest, instr) {
            has_dce_dests = true;
            if (pco_ref_is_ssa(*pdest))
               dests_used |= BITSET_TEST(ssa_used, pdest->val);
            else
               dests_used |= BITSET_TEST(vreg_used, pdest->val);
         }

         if (has_dce_dests && !dests_used && !instr_has_side_effects(instr)) {
            pco_instr_delete(instr);
            progress = true;
         }
      }

      ralloc_free(vreg_used);
      ralloc_free(ssa_used);
   }

   return progress;
}

/**
 * \brief Shrinks vectors with unused components.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_shrink_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      /* Highest channel used of each SSA value, plus one; one sweep. */
      unsigned *used = rzalloc_array(NULL, unsigned, func->next_ssa);
      unsigned *remap = ralloc_array(used, unsigned, func->next_ssa);
      bool remapped = false;

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_COMP) {
            pco_ref src = instr->src[0];
            if (pco_ref_is_ssa(src)) {
               unsigned offset = pco_ref_get_imm(instr->src[1]);
               used[src.val] = MAX2(used[src.val], offset + 1);
            }

            continue;
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            used[psrc->val] =
               MAX2(used[psrc->val], pco_ref_get_chans(*psrc));
         }
      }

      for (unsigned i = 0; i < func->next_ssa; ++i)
         remap[i] = i;

      pco_foreach_instr_in_func_safe (vec, func) {
         if (vec->op != PCO_OP_VEC)
            continue;

         pco_ref *pdest = &vec->dest[0];
         unsigned chans = pco_ref_get_chans(*pdest);
         unsigned chans_used = MAX2(used[pdest->val], 1);
         assert(chans_used <= chans);

         /* Keep whole sources, collated or not, up to the last used chan. */
         unsigned srcs_kept = 0;
         unsigned chans_kept = 0;
         while (chans_kept < chans_used)
            chans_kept += pco_ref_get_chans(vec->src[srcs_kept++]);

         /* Update the vec. */
         if (srcs_kept != vec->num_srcs) {
            vec->num_srcs = srcs_kept;
            *pdest = pco_ref_chans(*pdest, chans_kept);
            progress = true;
         }

         /* A vec of one whole SSA source is that source: users read it. */
         pco_ref src = vec->src[0];
         if (vec->num_srcs != 1 || !pco_ref_is_ssa(src) ||
             pco_ref_has_mods_set(src) ||
             pco_ref_get_chans(src) != pco_ref_get_chans(*pdest) ||
             pco_ref_get_bits(src) != pco_ref_get_bits(*pdest)) {
            continue;
         }

         remap[pdest->val] = src.val;
         remapped = true;
         pco_instr_delete(vec);
         progress = true;
      }

      if (remapped) {
         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               while (remap[psrc->val] != psrc->val)
                  psrc->val = remap[psrc->val];
            }
         }
      }

      ralloc_free(used);
   }

   return progress;
}

static bool is_itr(const pco_instr *instr)
{
   return instr->op == PCO_OP_FITR || instr->op == PCO_OP_FITRP;
}

/* Whether b iterates the coefficient sets right after a's, the same way. */
static bool itrs_are_adjacent(const pco_instr *a, const pco_instr *b)
{
   if (a->op != b->op || !pco_ref_is_ssa(b->dest[0]))
      return false;

   if (pco_instr_get_itr_mode(a) != pco_instr_get_itr_mode(b) ||
       pco_instr_get_sat(a) != pco_instr_get_sat(b) ||
       pco_instr_get_exec_cnd(a) != pco_instr_get_exec_cnd(b)) {
      return false;
   }

   unsigned itr_count_src = a->num_srcs - 1;
   for (unsigned s = 0; s < itr_count_src; ++s) {
      if (s != 1 && !pco_refs_are_equal(a->src[s], b->src[s], false))
         return false;
   }

   unsigned count = pco_ref_get_imm(a->src[itr_count_src]) +
                    pco_ref_get_imm(b->src[itr_count_src]);

   return count <= 16 &&
          pco_ref_get_reg_index(a->src[1]) + pco_ref_get_chans(a->src[1]) ==
             pco_ref_get_reg_index(b->src[1]);
}

/* Redefines an iteration result as components of the merged one. */
static void itr_dest_from_merged(pco_builder *b,
                                 pco_ref dest,
                                 pco_ref merged,
                                 unsigned offset)
{
   unsigned chans = pco_ref_get_chans(dest);
   pco_ref comps[16];

   for (unsigned c = 0; c < chans; ++c) {
      comps[c] = pco_ref_new_ssa32(pco_cursor_func(b->cursor));
      pco_comp(b, comps[c], merged, pco_ref_val16(offset + c));
   }

   pco_vec(b, dest, chans, comps);
}

/* Merges the first pair of adjacent iterations in the block, if any. */
static bool merge_itr_pair(pco_func *func, pco_block *block)
{
   pco_foreach_instr_in_block (first, block) {
      if (!is_itr(first) || !pco_ref_is_ssa(first->dest[0]))
         continue;

      pco_instr *second = NULL;
      pco_foreach_instr_in_block (instr, block) {
         if (instr != first && is_itr(instr) &&
             itrs_are_adjacent(first, instr)) {
            second = instr;
            break;
         }
      }

      if (!second)
         continue;

      unsigned itr_count_src = first->num_srcs - 1;
      unsigned first_count = pco_ref_get_imm(first->src[itr_count_src]);
      unsigned count =
         first_count + pco_ref_get_imm(second->src[itr_count_src]);
      pco_ref first_dest = first->dest[0];
      pco_ref second_dest = second->dest[0];
      pco_ref merged = pco_ref_new_ssa(func, 32, count);

      /* The earlier of the two becomes the merged iteration. */
      pco_instr *keep = first;
      pco_foreach_instr_in_block (instr, block) {
         if (instr == first || instr == second) {
            keep = instr;
            break;
         }
      }

      pco_instr *drop = keep == first ? second : first;
      pco_ref coeffs =
         pco_ref_hwreg_vec(pco_ref_get_reg_index(first->src[1]),
                           PCO_REG_CLASS_COEFF,
                           pco_ref_get_chans(first->src[1]) +
                              pco_ref_get_chans(second->src[1]));

      keep->dest[0] = merged;
      keep->src[1] = coeffs;
      keep->src[itr_count_src] = pco_ref_val16(count);

      pco_builder b = pco_builder_create(func, pco_cursor_after_instr(keep));
      itr_dest_from_merged(&b, first_dest, merged, 0);
      itr_dest_from_merged(&b, second_dest, merged, first_count);

      pco_instr_delete(drop);
      return true;
   }

   return false;
}

/**
 * \brief Merges iterations of adjacent coefficient sets into one instruction.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_opt_merge_itrs(pco_shader *shader)
{
   bool progress = false;

   if (shader->stage != MESA_SHADER_FRAGMENT)
      return false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         while (merge_itr_pair(func, block))
            progress = true;
      }
   }

   return progress;
}

bool pco_opt_comp_only_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      /* Per SSA value: its vec, how many comps read it, any other reader. */
      pco_instr **vec_of = rzalloc_array(NULL, pco_instr *, func->next_ssa);
      unsigned *comps = rzalloc_array(vec_of, unsigned, func->next_ssa);
      BITSET_WORD *other_use =
         rzalloc_array(vec_of, BITSET_WORD, BITSET_WORDS(func->next_ssa));

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_VEC && pco_ref_is_ssa(instr->dest[0]))
            vec_of[instr->dest[0].val] = instr;

         if (instr->op == PCO_OP_COMP) {
            if (pco_ref_is_ssa(instr->src[0]))
               ++comps[instr->src[0].val];

            continue;
         }

         pco_foreach_instr_src_ssa (psrc, instr)
            BITSET_SET(other_use, psrc->val);
      }

      pco_foreach_instr_in_func_safe (comp, func) {
         if (comp->op != PCO_OP_COMP || !pco_ref_is_ssa(comp->src[0]))
            continue;

         unsigned val = comp->src[0].val;
         pco_instr *vec = vec_of[val];

         /* Collated vecs (fewer comps than sources) are not handled yet. */
         if (!vec || BITSET_TEST(other_use, val) ||
             comps[val] != vec->num_srcs) {
            continue;
         }

         assert(pco_ref_is_ssa(comp->dest[0]));
         unsigned offset = pco_ref_get_imm(comp->src[1]);
         assert(offset < vec->num_srcs);

         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(comp));
         pco_mov(&b, comp->dest[0], vec->src[offset]);

         pco_instr_delete(comp);
         progress = true;
      }

      ralloc_free(vec_of);
   }

   return progress;
}

/**
 * \brief Whether a move reads a value that cannot change within the shader.
 *
 * \param[in] instr Instruction.
 * \return True if the move's source is an immediate or an invariant register.
 */
static bool is_invariant_move(const pco_instr *instr)
{
   if (instr->op != PCO_OP_MOVI32 && instr->op != PCO_OP_MOVS1 &&
       instr->op != PCO_OP_MBYP)
      return false;

   if (!pco_ref_is_ssa(instr->dest[0]) || !pco_ref_is_scalar(instr->dest[0]))
      return false;

   if (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr))
      return false;

   if (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1)
      return false;

   const pco_ref src = instr->src[0];
   if (instr->op == PCO_OP_MOVI32)
      return pco_ref_is_imm(src);

   if (!pco_ref_is_reg(src) || pco_ref_has_mods_set(src))
      return false;

   switch (pco_ref_get_reg_class(src)) {
   case PCO_REG_CLASS_SHARED:
   case PCO_REG_CLASS_COEFF:
      return true;

   case PCO_REG_CLASS_SPEC:
      return src.val == PCO_SR_X_P || src.val == PCO_SR_Y_P ||
             src.val == PCO_SR_TILE_X_P || src.val == PCO_SR_TILE_Y_P;

   default:
      return false;
   }
}

/**
 * \brief Merges identical moves of immediates and invariant registers within
 * a block; constants and legalization copies are otherwise made per use.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any moves were merged.
 */
bool pco_opt_cse_moves(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_ref *repl = rzalloc_array_size(NULL, sizeof(*repl), func->next_ssa);
      bool *has_repl = rzalloc_array_size(NULL, sizeof(*has_repl), func->next_ssa);
      struct util_dynarray seen = UTIL_DYNARRAY_INIT;

      pco_foreach_block_in_func (block, func) {
         util_dynarray_clear(&seen);

         pco_foreach_instr_in_block_safe (instr, block) {
            if (!is_invariant_move(instr))
               continue;

            pco_instr *first = NULL;
            util_dynarray_foreach (&seen, pco_instr *, s) {
               if ((*s)->op == instr->op &&
                   (!pco_instr_has_exec_cnd(instr) ||
                    pco_instr_get_exec_cnd(*s) == pco_instr_get_exec_cnd(instr)) &&
                   pco_refs_are_equal((*s)->src[0], instr->src[0], true)) {
                  first = *s;
                  break;
               }
            }

            if (!first) {
               util_dynarray_append(&seen, instr);
               continue;
            }

            repl[instr->dest[0].val] = first->dest[0];
            has_repl[instr->dest[0].val] = true;
            pco_instr_delete(instr);
            progress = true;
         }
      }

      if (progress) {
         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               if (!has_repl[psrc->val])
                  continue;

               pco_ref r = repl[psrc->val];
               pco_ref_xfer_mods(&r, psrc, true);
               *psrc = r;
            }
         }
      }

      util_dynarray_fini(&seen);
      ralloc_free(has_repl);
      ralloc_free(repl);
   }

   return progress;
}

static bool is_plain_copy(const pco_instr *instr)
{
   if (instr->op != PCO_OP_MBYP && instr->op != PCO_OP_MOV)
      return false;

   if (pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX)
      return false;

   if (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr))
      return false;

   if (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1)
      return false;

   return pco_ref_get_chans(instr->dest[0]) == 1 &&
          !pco_ref_has_mods_set(instr->src[0]);
}

static bool instr_touches_vreg(pco_instr *instr, unsigned vreg)
{
   pco_foreach_instr_dest_vreg (pdest, instr) {
      if (pdest->val == vreg)
         return true;
   }

   pco_foreach_instr_src_vreg (psrc, instr) {
      if (psrc->val == vreg)
         return true;
   }

   return false;
}

static bool instr_writes_vreg(pco_instr *instr, unsigned vreg)
{
   pco_foreach_instr_dest_vreg (pdest, instr) {
      if (pdest->val == vreg)
         return true;
   }

   return false;
}

#define block_instr_next(instr) list_entry((instr)->link.next, pco_instr, link)
#define block_instr_prev(instr) list_entry((instr)->link.prev, pco_instr, link)
#define block_instr_end(instr, block) (&(instr)->link == &(block)->instrs)

/**
 * \brief Folds copies between SSA values and vregs within a block.
 *
 * Loop-carried values live in vregs, and each read or write of one went
 * through a copy. A result copied into a vreg is written there directly, and
 * a copy out of a vreg is replaced by the vreg, when nothing else reads or
 * writes that vreg in between.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any copies were folded.
 */
bool pco_opt_vreg_copies(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      /* Counted once: folds only ever remove uses, and zero their counts. */
      unsigned *uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ++uses[psrc->val];
         }
      }

      pco_foreach_block_in_func (block, func) {
         pco_foreach_instr_in_block_safe (copy, block) {
            if (!is_plain_copy(copy))
               continue;

            pco_ref dest = copy->dest[0];
            pco_ref src = copy->src[0];

            /* SSA result copied into a vreg: write the vreg directly. */
            if (pco_ref_is_vreg(dest) && pco_ref_is_ssa(src) &&
                pco_ref_get_chans(src) == 1 && uses[src.val] == 1) {
               pco_instr *def = NULL;
               bool clobbered = false;
               for (pco_instr *it = block_instr_prev(copy);
                    !block_instr_end(it, block);
                    it = block_instr_prev(it)) {
                  bool found = false;
                  pco_foreach_instr_dest_ssa (pdest, it) {
                     if (pdest->val == src.val)
                        found = true;
                  }

                  if (found) {
                     def = it;
                     break;
                  }

                  if (instr_touches_vreg(it, dest.val)) {
                     clobbered = true;
                     break;
                  }
               }

               /* Pseudo ops such as comp and vec must keep SSA destinations. */
               if (!def || clobbered || def->num_dests != 1 ||
                   pco_op_info[def->op].type == PCO_OP_TYPE_PSEUDO ||
                   (pco_instr_has_exec_cnd(def) &&
                    pco_instr_get_exec_cnd(def) != PCO_EXEC_CND_E1_ZX) ||
                   (pco_instr_has_rpt(def) && pco_instr_get_rpt(def) > 1))
                  continue;

               /* The def must not also read the vreg it would now write
                * before its other operands are read: harmless, sources are
                * read before the destination is written.
                */
               pco_ref new_dest = dest;
               pco_ref_xfer_mods(&new_dest, &def->dest[0], false);
               def->dest[0] = new_dest;
               pco_instr_delete(copy);
               uses[src.val] = 0;
               progress = true;
               continue;
            }

            /* Copy out of a vreg: read the vreg directly. */
            if (pco_ref_is_ssa(dest) && pco_ref_is_vreg(src)) {
               bool ok = true;
               unsigned remaining = uses[dest.val];
               for (pco_instr *it = block_instr_next(copy);
                    remaining && !block_instr_end(it, block);
                    it = block_instr_next(it)) {
                  pco_foreach_instr_src_ssa (psrc, it) {
                     if (psrc->val == dest.val)
                        --remaining;
                  }

                  /* The last use may write the vreg itself. */
                  if (remaining && instr_writes_vreg(it, src.val)) {
                     ok = false;
                     break;
                  }
               }

               if (!ok || remaining)
                  continue;

               for (pco_instr *it = block_instr_next(copy);
                    !block_instr_end(it, block);
                    it = block_instr_next(it)) {
                  pco_foreach_instr_src_ssa (psrc, it) {
                     if (psrc->val != dest.val)
                        continue;

                     pco_ref r = src;
                     pco_ref_xfer_mods(&r, psrc, true);
                     *psrc = r;
                  }
               }

               pco_instr_delete(copy);
               uses[dest.val] = 0;
               progress = true;
            }
         }
      }

      ralloc_free(uses);
   }

   return progress;
}

/**
 * \brief Folds a saturate into the arithmetic that feeds it.
 *
 * fsat lowers to a saturating add of zero; when its only input is the single
 * use of an add, multiply or multiply-add, that instruction saturates
 * instead. A NaN saturates to zero either way.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any saturate was folded.
 */
bool pco_opt_fold_sat(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      unsigned *uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      pco_instr **defs =
         rzalloc_array_size(NULL, sizeof(*defs), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ++uses[psrc->val];
         }

         if (instr->num_dests == 1 && pco_ref_is_ssa(instr->dest[0]))
            defs[instr->dest[0].val] = instr;
      }

      pco_foreach_instr_in_func_safe (sat, func) {
         if (sat->op != PCO_OP_FADD || !pco_instr_get_sat(sat))
            continue;

         pco_ref src = sat->src[0];
         if (!pco_ref_is_ssa(src) || pco_ref_has_mods_set(src) ||
             !pco_ref_is_reg(sat->src[1]) ||
             pco_ref_get_reg_class(sat->src[1]) != PCO_REG_CLASS_CONST ||
             pco_ref_get_reg_index(sat->src[1]) != 0 || uses[src.val] != 1) {
            continue;
         }

         pco_instr *def = defs[src.val];
         if (!def || pco_ref_get_chans(def->dest[0]) != 1)
            continue;

         switch (def->op) {
         case PCO_OP_FADD:
         case PCO_OP_FMUL:
         case PCO_OP_FMAD:
            break;
         default:
            continue;
         }

         if (pco_instr_get_sat(def) ||
             pco_instr_get_exec_cnd(def) != pco_instr_get_exec_cnd(sat) ||
             pco_instr_get_rpt(def) != 1 || pco_instr_get_rpt(sat) != 1)
            continue;

         pco_instr_set_sat(def, true);
         pco_ref new_dest = sat->dest[0];
         pco_ref_xfer_mods(&new_dest, &def->dest[0], false);
         def->dest[0] = new_dest;
         defs[src.val] = NULL;
         pco_instr_delete(sat);
         progress = true;
      }

      ralloc_free(defs);
      ralloc_free(uses);
   }

   return progress;
}

/* The fused select op "<base>.<p0 op>.<p1 op>", or PCO_OP_NONE. */
static enum pco_op sel_fused_op(enum pco_op base, enum pco_op p0, enum pco_op p1)
{
   char name[64];
   snprintf(name,
            sizeof(name),
            "%s.%s.%s",
            pco_op_info[base].str,
            pco_op_info[p0].str,
            pco_op_info[p1].str);

   for (enum pco_op op = PCO_OP_NONE + 1; op < _PCO_OP_COUNT; ++op) {
      if (pco_op_info[op].str && !strcmp(pco_op_info[op].str, name))
         return op;
   }

   return PCO_OP_NONE;
}

/* The arithmetic defining src, if it can run as a phase of the select. */
static pco_instr *sel_fuse_producer(pco_instr *sel,
                                    pco_ref src,
                                    pco_instr **defs,
                                    unsigned *uses)
{
   if (!pco_ref_is_ssa(src) || uses[src.val] != 1)
      return NULL;

   /* A negated candidate negates the product's first (and last) operand. */
   bool neg = src.neg;
   src.neg = false;
   if (pco_ref_has_mods_set(src))
      return NULL;

   pco_instr *def = defs[src.val];
   if (!def || def->parent_block != sel->parent_block ||
       pco_ref_get_chans(def->dest[0]) != 1)
      return NULL;

   switch (def->op) {
   case PCO_OP_FADD:
      if (neg)
         return NULL;
      break;

   case PCO_OP_FMUL:
      break;

   case PCO_OP_FMAD:
      if (pco_instr_get_lp(def))
         return NULL;
      break;

   default:
      return NULL;
   }

   if (neg && (pco_instr_get_sat(def) || def->src[0].flr ||
               def->src[def->num_srcs - 1].flr))
      return NULL;

   if (pco_instr_get_exec_cnd(def) != pco_instr_get_exec_cnd(sel) ||
       pco_instr_get_rpt(def) != 1 || pco_instr_get_olchk(def) ||
       pco_instr_get_atom(def) || pco_instr_get_end(def))
      return NULL;

   /* The op moves down to the select: its operands must still hold there. */
   pco_foreach_instr_src (psrc, def) {
      if (pco_ref_is_vreg(*psrc) || pco_ref_is_idx_reg(*psrc) ||
          pco_ref_is_drc(*psrc) || pco_ref_get_chans(*psrc) != 1)
         return NULL;

      if (pco_ref_is_reg(*psrc) &&
          pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_INDEX)
         return NULL;
   }

   if (neg) {
      def->src[0].neg = !def->src[0].neg;
      if (def->op == PCO_OP_FMAD)
         def->src[2].neg = !def->src[2].neg;
   }

   return def;
}

/**
 * \brief Runs the arithmetic feeding a select in the select's own group.
 *
 * A min, max or select group copies its two candidates into phases 0 and 1
 * and picks one in phase 2; either phase can be an add, multiply or
 * multiply-add instead, so a single-use producer of a candidate is folded in.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any producer was fused.
 */
bool pco_opt_fuse_sel(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      unsigned *uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      pco_instr **defs =
         rzalloc_array_size(NULL, sizeof(*defs), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ++uses[psrc->val];
         }

         if (instr->num_dests == 1 && pco_ref_is_ssa(instr->dest[0]))
            defs[instr->dest[0].val] = instr;
      }

      /* A select on "integer != 0" tests for zero itself: test the integer. */
      pco_foreach_instr_in_func (sel, func) {
         if (sel->op != PCO_OP_BCSEL || !pco_ref_is_ssa(sel->src[0]))
            continue;

         pco_instr *cmp = defs[sel->src[0].val];
         if (!cmp || cmp->op != PCO_OP_BCMP ||
             !pco_instr_has_default_exec(cmp) ||
             pco_instr_get_tst_op_main(cmp) != PCO_TST_OP_MAIN_NOTEQUAL ||
             (pco_instr_get_tst_type_main(cmp) != PCO_TST_TYPE_MAIN_S32 &&
              pco_instr_get_tst_type_main(cmp) != PCO_TST_TYPE_MAIN_U32))
            continue;

         pco_ref val = cmp->src[0];
         if (!pco_ref_is_ssa(val) || pco_ref_has_mods_set(val) ||
             pco_ref_get_chans(val) != 1 || pco_ref_get_bits(val) != 32 ||
             !pco_refs_are_equal(cmp->src[1], pco_zero, true))
            continue;

         --uses[sel->src[0].val];
         ++uses[val.val];
         sel->src[0] = val;
         progress = true;
      }

      pco_foreach_instr_in_func_safe (sel, func) {
         /* Source indices: phase 0 candidate, phase 1 candidate, pass-through. */
         int p0 = -1, p1 = -1, extra = -1;
         switch (sel->op) {
         case PCO_OP_MIN:
         case PCO_OP_MAX:
            p0 = 0;
            p1 = 1;
            break;

         case PCO_OP_CSEL:
         case PCO_OP_BCSEL:
            p0 = 1;
            p1 = 2;
            extra = 0;
            break;

         case PCO_OP_TCSEL:
            p0 = 0;
            p1 = 2;
            extra = 1;
            break;

         default:
            continue;
         }

         if (pco_instr_get_rpt(sel) != 1)
            continue;

         pco_instr *def0 = sel_fuse_producer(sel, sel->src[p0], defs, uses);
         pco_instr *def1 = sel_fuse_producer(sel, sel->src[p1], defs, uses);
         if (!def0 && !def1)
            continue;

         /* One saturate flag serves both phases. */
         if (def0 && def1 && pco_instr_get_sat(def0) != pco_instr_get_sat(def1))
            def1 = NULL;

         enum pco_op op = sel_fused_op(sel->op,
                                       def0 ? def0->op : PCO_OP_MBYP,
                                       def1 ? def1->op : PCO_OP_MBYP);
         if (op == PCO_OP_NONE)
            continue;

         unsigned n0 = def0 ? def0->num_srcs : 1;
         unsigned n1 = def1 ? def1->num_srcs : 1;
         pco_instr *fused =
            pco_instr_create(func, 1, n0 + n1 + (extra >= 0 ? 1 : 0));
         fused->op = op;
         fused->dest[0] = sel->dest[0];

         unsigned s = 0;
         if (def0) {
            for (unsigned i = 0; i < n0; ++i)
               fused->src[s++] = def0->src[i];
         } else {
            fused->src[s++] = sel->src[p0];
         }

         if (def1) {
            for (unsigned i = 0; i < n1; ++i)
               fused->src[s++] = def1->src[i];
         } else {
            fused->src[s++] = sel->src[p1];
         }

         if (extra >= 0)
            fused->src[s++] = sel->src[extra];

         xfer_set_op_mods(fused, sel);
         pco_instr_set_rpt(fused, 1);
         if (pco_instr_has_sat(fused)) {
            pco_instr_set_sat(fused,
                              (def0 && pco_instr_get_sat(def0)) ||
                                 (def1 && pco_instr_get_sat(def1)));
         }

         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(sel));
         pco_builder_insert_instr(&b, fused);

         defs[sel->dest[0].val] = fused;
         if (def0) {
            uses[def0->dest[0].val] = 0;
            defs[def0->dest[0].val] = NULL;
            pco_instr_delete(def0);
         }
         if (def1) {
            uses[def1->dest[0].val] = 0;
            defs[def1->dest[0].val] = NULL;
            pco_instr_delete(def1);
         }
         pco_instr_delete(sel);

         progress = true;
      }

      ralloc_free(defs);
      ralloc_free(uses);
   }

   return progress;
}

/* The op pairing first (phase 0) with second (phase 1), or PCO_OP_NONE. */
static enum pco_op alu_pair_op(enum pco_op first, enum pco_op second)
{
#define PAIR(a, b, pair) \
   if (first == PCO_OP_##a && second == PCO_OP_##b) \
      return PCO_OP_##pair

   PAIR(MBYP, MBYP, MBYP2);
   PAIR(MBYP, FADD, MBYP_FADD);
   PAIR(MBYP, FMUL, MBYP_FMUL);
   PAIR(MBYP, FMAD, MBYP_FMAD);
   PAIR(FADD, MBYP, FADD_MBYP);
   PAIR(FADD, FADD, FADD_FADD);
   PAIR(FADD, FMUL, FADD_FMUL);
   PAIR(FADD, FMAD, FADD_FMAD);
   PAIR(FMUL, MBYP, FMUL_MBYP);
   PAIR(FMUL, FADD, FMUL_FADD);
   PAIR(FMUL, FMUL, FMUL_FMUL);
   PAIR(FMUL, FMAD, FMUL_FMAD);
   PAIR(FMAD, MBYP, FMAD_MBYP);
   PAIR(FMAD, FADD, FMAD_FADD);
   PAIR(FMAD, FMUL, FMAD_FMUL);
   PAIR(FMAD, FMAD, FMAD_FMAD);
#undef PAIR

   return PCO_OP_NONE;
}

/* Whether an instruction can be one half of a paired group. */
static bool alu_pair_part(const pco_instr *instr)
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

   if (pco_instr_get_rpt(instr) != 1 || pco_instr_get_olchk(instr) ||
       pco_instr_get_atom(instr) || pco_instr_get_end(instr)) {
      return false;
   }

   /* Plain temporaries only: no hardware side effects on either write. */
   if (!pco_ref_is_reg(instr->dest[0]) ||
       pco_ref_get_reg_class(instr->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(instr->dest[0]) != 1) {
      return false;
   }

   pco_foreach_instr_src (psrc, instr) {
      if (!pco_ref_is_reg(*psrc) || pco_ref_get_chans(*psrc) != 1)
         return false;
   }

   return true;
}

static bool alu_pair_reads(const pco_instr *instr, pco_ref dest)
{
   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_TEMP &&
          pco_ref_get_reg_index(*psrc) == pco_ref_get_reg_index(dest)) {
         return true;
      }
   }

   return false;
}

/* Whether the instruction's sources encode in the slots from first_src. */
static bool alu_pair_srcs_fit(const pco_instr *instr, enum pco_io first_src)
{
   pco_foreach_instr_src (psrc, instr) {
      if (!ref_src_map_valid(*psrc, first_src + (psrc - instr->src), NULL))
         return false;
   }

   return true;
}

static pco_instr *alu_pair_try(pco_instr *a, pco_instr *b)
{
   if (pco_instr_get_exec_cnd(a) != pco_instr_get_exec_cnd(b))
      return NULL;

   bool sat = false;
   if (pco_instr_has_sat(a) && pco_instr_has_sat(b)) {
      if (pco_instr_get_sat(a) != pco_instr_get_sat(b))
         return NULL;
   }

   if (pco_instr_has_sat(a))
      sat = pco_instr_get_sat(a);
   else if (pco_instr_has_sat(b))
      sat = pco_instr_get_sat(b);

   /* Both run at once: the second must not read the first's result, and
    * the two results must be distinct.
    */
   if (alu_pair_reads(b, a->dest[0]) ||
       pco_ref_get_reg_index(a->dest[0]) == pco_ref_get_reg_index(b->dest[0])) {
      return NULL;
   }

   pco_instr *first = a;
   pco_instr *second = b;
   if (!alu_pair_srcs_fit(second, PCO_IO_S3)) {
      first = b;
      second = a;

      if (!alu_pair_srcs_fit(first, PCO_IO_S0) ||
          !alu_pair_srcs_fit(second, PCO_IO_S3)) {
         return NULL;
      }
   }

   enum pco_op op = alu_pair_op(first->op, second->op);
   if (op == PCO_OP_NONE)
      return NULL;

   pco_instr *pair = pco_instr_create(a->parent_func,
                                      2,
                                      first->num_srcs + second->num_srcs);
   pair->op = op;
   pair->dest[0] = first->dest[0];
   pair->dest[1] = second->dest[0];
   for (unsigned s = 0; s < first->num_srcs; ++s)
      pair->src[s] = first->src[s];
   for (unsigned s = 0; s < second->num_srcs; ++s)
      pair->src[first->num_srcs + s] = second->src[s];

   pco_instr_set_exec_cnd(pair, pco_instr_get_exec_cnd(a));
   pco_instr_set_rpt(pair, 1);
   if (pco_instr_has_sat(pair))
      pco_instr_set_sat(pair, sat);

   pco_builder builder =
      pco_builder_create(a->parent_func, pco_cursor_before_instr(a));
   pco_builder_insert_instr(&builder, pair);

   pco_instr_delete(a);
   pco_instr_delete(b);

   return pair;
}

static pco_instr *alu_pair_next(pco_block *block, pco_instr *instr)
{
   if (instr->link.next == &block->instrs)
      return NULL;

   return list_entry(instr->link.next, pco_instr, link);
}

/* Whether cand can run where an earlier instruction of its run stands. */
static bool alu_pair_independent(const pco_instr *earlier, const pco_instr *cand)
{
   return !alu_pair_reads(cand, earlier->dest[0]) &&
          !alu_pair_reads(earlier, cand->dest[0]) &&
          pco_ref_get_reg_index(earlier->dest[0]) !=
             pco_ref_get_reg_index(cand->dest[0]);
}

#define ALU_PAIR_WINDOW 8U

/**
 * \brief Runs independent ALU instructions two to a group.
 *
 * A main ALU group executes one instruction in each of phases 0 and 1; after
 * register allocation, an instruction pairs with the first one behind it in
 * the same run of simple ALU instructions that depends on nothing in between.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_opt_pair_alu(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(NO_ALU_PAIR))
      return false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         pco_instr *instr = pco_first_instr(block);

         while (instr) {
            pco_instr *skipped[ALU_PAIR_WINDOW];
            unsigned num_skipped = 0;
            pco_instr *pair = NULL;

            if (!alu_pair_part(instr)) {
               instr = alu_pair_next(block, instr);
               continue;
            }

            for (pco_instr *cand = alu_pair_next(block, instr);
                 cand && alu_pair_part(cand);
                 cand = alu_pair_next(block, cand)) {
               bool independent = true;
               for (unsigned u = 0; u < num_skipped && independent; ++u)
                  independent = alu_pair_independent(skipped[u], cand);

               if (independent)
                  pair = alu_pair_try(instr, cand);

               if (pair || num_skipped == ALU_PAIR_WINDOW)
                  break;

               skipped[num_skipped++] = cand;
            }

            if (pair) {
               progress = true;
               instr = alu_pair_next(block, pair);
            } else {
               instr = alu_pair_next(block, instr);
            }
         }
      }
   }

   return progress;
}

/* One index register of one function: every write a constant set-up, every
 * indexed operand within reach of the lowest of them.
 */
static bool hoist_idx_setups(pco_func *func, unsigned num)
{
   struct idx_use {
      pco_ref *ref;
      unsigned abs;
   };

   struct util_dynarray uses = UTIL_DYNARRAY_INIT;
   struct util_dynarray setups = UTIL_DYNARRAY_INIT;
   unsigned base = ~0u;
   bool ok = true;

   pco_foreach_block_in_func (block, func) {
      bool have_cur = false;
      unsigned cur = 0;

      pco_foreach_instr_in_block (instr, block) {
         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_idx_reg(*psrc) || psrc->idx_reg.num != num)
               continue;

            if (pco_ref_is_self_idx_reg(*psrc) || !have_cur) {
               ok = false;
               continue;
            }

            struct idx_use use = { psrc, cur + psrc->idx_reg.offset };
            util_dynarray_append(&uses, use);
         }

         pco_foreach_instr_dest (pdest, instr) {
            if (!pco_ref_is_idx_reg(*pdest) || pdest->idx_reg.num != num)
               continue;

            if (!pco_ref_is_self_idx_reg(*pdest)) {
               if (!have_cur) {
                  ok = false;
                  continue;
               }

               struct idx_use use = { pdest, cur + pdest->idx_reg.offset };
               util_dynarray_append(&uses, use);
               continue;
            }

            if (instr->op != PCO_OP_MOVI32 || !pco_ref_is_imm(instr->src[0])) {
               ok = false;
               continue;
            }

            cur = pco_ref_get_imm(instr->src[0]);
            have_cur = true;
            base = MIN2(base, cur);
            util_dynarray_append(&setups, instr);
         }
      }
   }

   unsigned num_setups = util_dynarray_num_elements(&setups, pco_instr *);
   ok &= num_setups > 1;

   util_dynarray_foreach (&uses, struct idx_use, use) {
      if (!ok)
         break;

      ok = use->abs - base + pco_ref_get_chans(*use->ref) - 1 <=
           ROGUE_MAX_REG_OFFSET;
   }

   if (ok) {
      util_dynarray_foreach (&uses, struct idx_use, use)
         use->ref->idx_reg.offset = use->abs - base;

      util_dynarray_foreach (&setups, pco_instr *, setup)
         pco_instr_delete(*setup);

      pco_builder b =
         pco_builder_create(func,
                            pco_cursor_before_block(pco_func_first_block(func)));
      pco_movi32(&b,
                 pco_ref_hwreg_idx(num, num, PCO_REG_CLASS_INDEX),
                 pco_ref_imm32(base));
   }

   util_dynarray_fini(&uses);
   util_dynarray_fini(&setups);

   return ok;
}

/**
 * \brief Sets an index register up once per function where all it ever
 * holds is constant bases close enough to share one.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any set-ups were hoisted.
 */
bool pco_opt_idx_setups(pco_shader *shader)
{
   bool progress = false;

   if (list_length(&shader->funcs) != 1)
      return false;

   pco_foreach_func_in_shader (func, shader) {
      for (unsigned num = 0; num < 2; ++num)
         progress |= hoist_idx_setups(func, num);
   }

   return progress;
}
