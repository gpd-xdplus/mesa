/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_debug.c
 *
 * \brief Debug-related functions.
 */

#include "pco.h"
#include "pco_internal.h"
#include "util/os_misc.h"
#include "util/macros.h"
#include "util/u_call_once.h"
#include "util/u_debug.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static const struct debug_named_value pco_debug_options[] = {
   { "val_skip", PCO_DEBUG_VAL_SKIP, "Skip IR validation." },
   { "reindex", PCO_DEBUG_REINDEX, "Reindex IR at the end of each pass." },
   { "no_pred_cf", PCO_DEBUG_NO_PRED_CF, "No predicated execution in CF." },
   { "alloc_extra_vtxins",
     PCO_DEBUG_ALLOC_EXTRA_VTXINS,
     "Allocates additional vertex input registers." },
   { "int_smp",
     PCO_DEBUG_INT_SMP,
     "Enable integer coordinate support for sampler instructions." },
   { "global_shmem",
     PCO_DEBUG_GLOBAL_SHMEM,
     "Force spill shared memory to global memory." },
   { "ra_force_spill",
     PCO_DEBUG_RA_FORCE_SPILL,
     "Force spilling of temps during register allocation." },
   { "ra_skip_opt",
     PCO_DEBUG_RA_SKIP_OPT,
     "Skip attempting to allocate temps with the optimal amount during RA." },
   { "no_dma_cache", PCO_DEBUG_NO_DMA_CACHE, "Disable DMA cache." },
   { "preamble", PCO_DEBUG_PREAMBLE, "Enable preamble shader." },
   { "no_ubo_promote",
     PCO_DEBUG_NO_UBO_PROMOTE,
     "Read uniform buffers from memory, never from the common store." },
   { "no_sop", PCO_DEBUG_NO_SOP, "Blend 8-bit targets in F32, not with F16SOP." },
   { "cas_mutex",
     PCO_DEBUG_CAS_MUTEX,
     "Emulate compare-and-swap under the USC mutex, not the lock words." },
   { "pplod",
     PCO_DEBUG_PPLOD,
     "Pass an explicit LOD of zero per pixel, not through a LOD-pinned sampler." },
   { "no_shared_lod",
     PCO_DEBUG_NO_SHARED_LOD,
     "Pass uniform LODs and biases per pixel, not through a shared register." },
   { "tao_array",
     PCO_DEBUG_TAO_ARRAY,
     "Sample 2D array layers through an address override, not the TPU's layer index." },
   { "no_alu_pair",
     PCO_DEBUG_NO_ALU_PAIR,
     "Give every ALU instruction its own group, never two per group." },
   { "no_border_blend",
     PCO_DEBUG_NO_BORDER_BLEND,
     "No custom border colour emulation for compressed textures." },
   { "no_sop_mul",
     PCO_DEBUG_NO_SOP_MUL,
     "Do not multiply colour products in the SOP that packs them." },
   { "flatten_loop_ifs",
     PCO_DEBUG_FLATTEN_LOOP_IFS,
     "Flatten large ifs inside loops into selects." },
   { "no_pred_cmp",
     PCO_DEBUG_NO_PRED_CMP,
     "Test an if's condition value instead of comparing into the predicate." },
   { "no_sop_f16",
     PCO_DEBUG_NO_SOP_F16,
     "Blend F16 on-chip targets in F32, not with the F16 form of SOP." },
   DEBUG_NAMED_VALUE_END,
};

static const struct debug_named_value pco_debug_print_options[] = {
   { "vs", PCO_DEBUG_PRINT_VS, "Print the IR for vertex shaders." },
   { "fs", PCO_DEBUG_PRINT_FS, "Print the IR for fragment shaders." },
   { "cs", PCO_DEBUG_PRINT_CS, "Print the IR for compute shaders." },
   { "all", PCO_DEBUG_PRINT_ALL, "Print the IR for all shaders." },
   { "internal",
     PCO_DEBUG_PRINT_INTERNAL,
     "Print the IR for internal shader types." },
   { "passes", PCO_DEBUG_PRINT_PASSES, "Print the IR after each pass." },
   { "nir", PCO_DEBUG_PRINT_NIR, "Print the resulting NIR." },
   { "binary", PCO_DEBUG_PRINT_BINARY, "Print the resulting binary." },
   { "verbose", PCO_DEBUG_PRINT_VERBOSE, "Print verbose IR." },
   { "ra", PCO_DEBUG_PRINT_RA, "Print register alloc info." },
   { "stats", PCO_DEBUG_PRINT_STATS, "Print shader stats." },
   DEBUG_NAMED_VALUE_END,
};

DEBUG_GET_ONCE_FLAGS_OPTION(pco_debug, "PCO_DEBUG", pco_debug_options, 0U)
uint64_t pco_debug = 0U;

DEBUG_GET_ONCE_FLAGS_OPTION(pco_debug_print,
                            "PCO_DEBUG_PRINT",
                            pco_debug_print_options,
                            0U)
uint64_t pco_debug_print = 0U;

DEBUG_GET_ONCE_OPTION(pco_skip_passes, "PCO_SKIP_PASSES", "")
const char *pco_skip_passes = "";

DEBUG_GET_ONCE_NUM_OPTION(pco_ra_temps, "PCO_RA_TEMPS", 0)
unsigned pco_ra_temps = 0U;

DEBUG_GET_ONCE_OPTION(pco_color, "PCO_COLOR", NULL)
bool pco_color = false;

static void pco_debug_init_once(void)
{
   /* Get debug flags. */
   pco_debug = debug_get_option_pco_debug();
   pco_debug_print = debug_get_option_pco_debug_print();
   pco_skip_passes = debug_get_option_pco_skip_passes();
   pco_ra_temps = debug_get_option_pco_ra_temps();

   /* Apps have no stdout: PCO_PRINT_FILE sends the prints to a file. */
   const char *print_file = os_get_option("PCO_PRINT_FILE");
   if (print_file && *print_file && freopen(print_file, "a", stdout))
      setvbuf(stdout, NULL, _IOLBF, 0);

   /* Get/parse color option. */
   const char *color_opt = debug_get_option_pco_color();
   if (!color_opt || !strcmp(color_opt, "auto") || !strcmp(color_opt, "a"))
      pco_color = isatty(fileno(stdout));
   else if (!strcmp(color_opt, "on") || !strcmp(color_opt, "1"))
      pco_color = true;
   else if (!strcmp(color_opt, "off") || !strcmp(color_opt, "0"))
      pco_color = false;
}

void pco_debug_init(void)
{
   static util_once_flag flag = UTIL_ONCE_FLAG_INIT;
   util_call_once(&flag, pco_debug_init_once);
}
