/*
 * Copyright © 2023 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

#include "hwdef/rogue_hw_utils.h"
#include "pvr_bo.h"
#include "pvr_border.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_sampler.h"
#include "util/bitset.h"
#include "util/format/u_format.h"
#include "util/format_srgb.h"
#include "util/format/u_formats.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/rounding.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_sampler.h"

struct pvr_border_color_table_value {
   uint8_t value[16];
} PACKED;
static_assert(sizeof(struct pvr_border_color_table_value) ==
                 4 * sizeof(uint32_t),
              "struct pvr_border_color_table_value must be 4 x u32");

struct pvr_border_color_table_entry {
   struct pvr_border_color_table_value values[PVR_TEX_FORMAT_COUNT];
   struct pvr_border_color_table_value compressed_values[PVR_TEX_FORMAT_COUNT];
} PACKED;

/* FIXME: Replace all instances of uint32_t with ROGUE_TEXSTATE_FORMAT or
 * ROGUE_TEXSTATE_FORMAT_COMPRESSED after the pvr_common cleanup is complete.
 */

struct pvr_tex_format_description {
   enum pipe_format pipe_format_int;
   enum pipe_format pipe_format_float;
};

struct pvr_tex_format_compressed_description {
   uint32_t tex_format;
   enum pipe_format pipe_format;
   uint32_t tex_format_simple;
};

#define FORMAT(tex_fmt, pipe_fmt_int, pipe_fmt_float) \
   [ROGUE_TEXSTATE_FORMAT_##tex_fmt] = {                    \
      .desc = {                                             \
         .pipe_format_int = PIPE_FORMAT_##pipe_fmt_int,     \
         .pipe_format_float = PIPE_FORMAT_##pipe_fmt_float, \
      },                                                    \
      .present = true,                                      \
   }

static const struct pvr_tex_format_table_entry {
   struct pvr_tex_format_description desc;
   bool present;
} pvr_tex_format_table[PVR_TEX_FORMAT_COUNT] = {
   /*   0 */ FORMAT(U8, R8_UINT, R8_UNORM),
   /*   1 */ FORMAT(S8, R8_SINT, R8_SNORM),
   /*   2 */ FORMAT(A4R4G4B4, A4R4G4B4_UINT, A4R4G4B4_UNORM),
   /*   4 */ FORMAT(A1R5G5B5, A1R5G5B5_UINT, B5G5R5A1_UNORM),
   /*   5 */ FORMAT(R5G6B5, R5G6B5_UINT, B5G6R5_UNORM),
   /*   7 */ FORMAT(U8U8, R8G8_UINT, R8G8_UNORM),
   /*   8 */ FORMAT(S8S8, R8G8_SINT, R8G8_SNORM),
   /*   9 */ FORMAT(U16, R16_UINT, R16_UNORM),
   /*  10 */ FORMAT(S16, R16_SINT, R16_SNORM),
   /*  11 */ FORMAT(F16, NONE, R16_FLOAT),
   /*  12 */ FORMAT(U8U8U8U8, R8G8B8A8_UINT, R8G8B8A8_UNORM),
   /*  13 */ FORMAT(S8S8S8S8, R8G8B8A8_SINT, R8G8B8A8_SNORM),
   /*  14 */ FORMAT(A2R10B10G10, R10G10B10A2_UINT, R10G10B10A2_UNORM),
   /*  15 */ FORMAT(U16U16, R16G16_UINT, R16G16_UNORM),
   /*  16 */ FORMAT(S16S16, R16G16_SINT, R16G16_SNORM),
   /*  17 */ FORMAT(F16F16, NONE, R16G16_FLOAT),
   /*  18 */ FORMAT(F32, NONE, R32_FLOAT),
   /*  21 */ FORMAT(X8U24, NONE, Z24X8_UNORM),
   /*  22 */ FORMAT(ST8U24, Z24_UNORM_S8_UINT, Z24_UNORM_S8_UINT),
   /*  23 */ FORMAT(U8X24, X24S8_UINT, NONE),
   /*  24 */ FORMAT(U32, R32_UINT, R32_UNORM),
   /*  25 */ FORMAT(S32, R32_SINT, R32_SNORM),
   /*  26 */ FORMAT(SE9995, NONE, R9G9B9E5_FLOAT),
   /*  28 */ FORMAT(F16F16F16F16, NONE, R16G16B16A16_FLOAT),
   /*  29 */ FORMAT(U16U16U16U16, R16G16B16A16_UINT, R16G16B16A16_UNORM),
   /*  30 */ FORMAT(S16S16S16S16, R16G16B16A16_SINT, R16G16B16A16_SNORM),
   /*  31 */ FORMAT(F16F16F16, NONE, R16G16B16_FLOAT),
   /*  32 */ FORMAT(U16U16U16, R16G16B16_UINT, R16G16B16_UNORM),
   /*  33 */ FORMAT(S16S16S16, R16G16B16_SINT, R16G16B16_SNORM),
   /*  34 */ FORMAT(F32F32, NONE, R32G32_FLOAT),
   /*  35 */ FORMAT(U32U32, R32G32_UINT, R32G32_UNORM),
   /*  36 */ FORMAT(S32S32, R32G32_SINT, R32G32_SNORM),
   /*  37 */ FORMAT(X24U8F32, Z32_FLOAT_S8X24_UINT, Z32_FLOAT_S8X24_UINT),
   /*  38 */ FORMAT(X24X8F32, NONE, Z32_FLOAT_S8X24_UINT),
   /*  39 */ FORMAT(X24G8X32, X32_S8X24_UINT, NONE),
   /*  58 */ FORMAT(U8U8U8, R8G8B8_UINT, R8G8B8_UNORM),
   /*  59 */ FORMAT(S8S8S8, R8G8B8_SINT, R8G8B8_SNORM),
   /*  61 */ FORMAT(F32F32F32F32, NONE, R32G32B32A32_FLOAT),
   /*  62 */ FORMAT(U32U32U32U32, R32G32B32A32_UINT, R32G32B32A32_UNORM),
   /*  63 */ FORMAT(S32S32S32S32, R32G32B32A32_SINT, R32G32B32A32_SNORM),
   /*  64 */ FORMAT(F32F32F32, NONE, R32G32B32_FLOAT),
   /*  65 */ FORMAT(U32U32U32, R32G32B32_UINT, R32G32B32_UNORM),
   /*  66 */ FORMAT(S32S32S32, R32G32B32_SINT, R32G32B32_SNORM),
   /*  83 */ FORMAT(R5G5B5A1, NONE, A1B5G5R5_UNORM),
   /*  88 */ FORMAT(F10F11F11, NONE, R11G11B10_FLOAT),
};

#undef FORMAT

#define FORMAT(tex_fmt, pipe_fmt, tex_fmt_simple) \
   [ROGUE_TEXSTATE_FORMAT_COMPRESSED_##tex_fmt] = {                   \
      .desc = {                                                       \
         .tex_format = ROGUE_TEXSTATE_FORMAT_COMPRESSED_##tex_fmt,    \
         .pipe_format = PIPE_FORMAT_##pipe_fmt,                       \
         .tex_format_simple = ROGUE_TEXSTATE_FORMAT_##tex_fmt_simple, \
      },                                                              \
      .present = true,                                                \
   }

static const struct pvr_tex_format_compressed_table_entry {
   struct pvr_tex_format_compressed_description desc;
   bool present;
} pvr_tex_format_compressed_table[PVR_TEX_FORMAT_COUNT] = {
   /*   0 */ FORMAT(ASTC_4X4, ASTC_4x4, U8U8U8U8),
   /*   1 */ FORMAT(ASTC_5X4, ASTC_5x4, U8U8U8U8),
   /*   2 */ FORMAT(ASTC_5X5, ASTC_5x5, U8U8U8U8),
   /*   3 */ FORMAT(ASTC_6X5, ASTC_6x5, U8U8U8U8),
   /*   4 */ FORMAT(ASTC_6X6, ASTC_6x6, U8U8U8U8),
   /*   5 */ FORMAT(ASTC_8X5, ASTC_8x5, U8U8U8U8),
   /*   6 */ FORMAT(ASTC_8X6, ASTC_8x6, U8U8U8U8),
   /*   7 */ FORMAT(ASTC_8X8, ASTC_8x8, U8U8U8U8),
   /*   8 */ FORMAT(ASTC_10X5, ASTC_10x5, U8U8U8U8),
   /*   9 */ FORMAT(ASTC_10X6, ASTC_10x6, U8U8U8U8),
   /*  10 */ FORMAT(ASTC_10X8, ASTC_10x8, U8U8U8U8),
   /*  11 */ FORMAT(ASTC_10X10, ASTC_10x10, U8U8U8U8),
   /*  12 */ FORMAT(ASTC_12X10, ASTC_12x10, U8U8U8U8),
   /*  13 */ FORMAT(ASTC_12X12, ASTC_12x12, U8U8U8U8),
   /*  68 */ FORMAT(ETC2_RGB, ETC2_RGB8, U8U8U8U8),
   /*  69 */ FORMAT(ETC2A_RGBA, ETC2_RGBA8, U8U8U8U8),
   /*  70 */ FORMAT(ETC2_PUNCHTHROUGHA, ETC2_RGB8A1, U8U8U8U8),
   /*  71 */ FORMAT(EAC_R11_UNSIGNED, ETC2_R11_UNORM, U16U16U16U16),
   /*  72 */ FORMAT(EAC_R11_SIGNED, ETC2_R11_SNORM, S16S16S16S16),
   /*  73 */ FORMAT(EAC_RG11_UNSIGNED, ETC2_RG11_UNORM, U16U16U16U16),
   /*  74 */ FORMAT(EAC_RG11_SIGNED, ETC2_RG11_SNORM, S16S16S16S16),
};

#undef FORMAT

static inline bool tex_format_is_supported(const uint32_t tex_format)
{
   return tex_format < ARRAY_SIZE(pvr_tex_format_table) &&
          pvr_tex_format_table[tex_format].present;
}

static inline const struct pvr_tex_format_description *
get_tex_format_description(const uint32_t tex_format)
{
   assert(tex_format_is_supported(tex_format));
   return &pvr_tex_format_table[tex_format].desc;
}

static inline bool tex_format_compressed_is_supported(const uint32_t tex_format)
{
   return tex_format < ARRAY_SIZE(pvr_tex_format_compressed_table) &&
          pvr_tex_format_compressed_table[tex_format].present;
}

static inline const struct pvr_tex_format_compressed_description *
get_tex_format_compressed_description(const uint32_t tex_format)
{
   assert(tex_format_compressed_is_supported(tex_format));
   return &pvr_tex_format_compressed_table[tex_format].desc;
}

static inline void pvr_border_color_table_pack_single(
   struct pvr_border_color_table_value *const dst,
   const union pipe_color_union *const color,
   const struct pvr_tex_format_description *const pvr_tex_fmt_desc,
   const bool is_int,
   const struct pvr_device_info *const dev_info)
{
   enum pipe_format pipe_format = is_int ? pvr_tex_fmt_desc->pipe_format_int
                                         : pvr_tex_fmt_desc->pipe_format_float;

   if (pipe_format == PIPE_FORMAT_NONE)
      return;

   memset(dst->value, 0, sizeof(dst->value));

   if (util_format_is_depth_or_stencil(pipe_format)) {
      if (is_int) {
         const uint8_t s_color[4] = {
            color->ui[0],
            color->ui[1],
            color->ui[2],
            color->ui[3],
         };

         util_format_pack_s_8uint(pipe_format, dst->value, s_color, 1);
      } else {
         float z = color->f[0];

         /* Fixed-point depth packs by truncation and wraps above 1.0. */
         if (!util_format_is_float(pipe_format))
            z = CLAMP(z, 0.0f, 1.0f);

         util_format_pack_z_float(pipe_format, dst->value, &z, 1);
      }
   } else {
      if (PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced)) {
         if (pipe_format == PIPE_FORMAT_R9G9B9E5_FLOAT)
            pipe_format = PIPE_FORMAT_R16G16B16A16_FLOAT;
      }

      util_format_pack_rgba(pipe_format, dst->value, color, 1);
   }
}

static const int8_t pvr_eac_modifiers[16][8] = {
   { -3, -6, -9, -15, 2, 5, 8, 14 },  { -3, -7, -10, -13, 2, 6, 9, 12 },
   { -2, -5, -8, -13, 1, 4, 7, 12 },  { -2, -4, -6, -13, 1, 3, 5, 12 },
   { -3, -6, -8, -12, 2, 5, 7, 11 },  { -3, -7, -9, -11, 2, 6, 8, 10 },
   { -4, -7, -8, -11, 3, 6, 7, 10 },  { -3, -5, -8, -11, 2, 4, 7, 10 },
   { -2, -6, -8, -10, 1, 5, 7, 9 },   { -2, -5, -8, -10, 1, 4, 7, 9 },
   { -2, -4, -8, -10, 1, 3, 7, 9 },   { -2, -5, -7, -10, 1, 4, 6, 9 },
   { -3, -4, -7, -10, 2, 3, 6, 9 },   { -1, -2, -3, -10, 0, 1, 2, 9 },
   { -4, -6, -8, -9, 3, 5, 7, 8 },    { -3, -5, -7, -9, 2, 4, 6, 8 },
};

static const uint8_t pvr_etc1_modifiers[8][2] = {
   { 2, 8 },   { 5, 17 },  { 9, 29 },  { 13, 42 },
   { 18, 60 }, { 24, 80 }, { 33, 106 }, { 47, 183 },
};

static void pvr_eac_set_indices(uint8_t *const block, const uint32_t idx)
{
   uint64_t bits = 0;

   for (uint32_t i = 0; i < 16; i++)
      bits |= (uint64_t)idx << (3 * i);

   for (uint32_t i = 0; i < 6; i++)
      block[2 + i] = bits >> (40 - 8 * i);
}

/* A solid EAC R11 block. Multiplier 0 adds the modifier unscaled, which
 * reaches every 11-bit value.
 */
static void
pvr_eac_r11_solid(uint8_t *const block, const float value, const bool is_signed)
{
   const int target =
      is_signed ? _mesa_lroundevenf(CLAMP(value, -1.0f, 1.0f) * 1023.0f)
                : _mesa_lroundevenf(CLAMP(value, 0.0f, 1.0f) * 2047.0f);
   uint32_t best_err = UINT32_MAX, best_table = 0, best_idx = 0;
   int best_base = 0;

   for (uint32_t t = 0; t < 16; t++) {
      for (uint32_t i = 0; i < 8; i++) {
         const int mod = pvr_eac_modifiers[t][i];
         int base, v;

         if (is_signed) {
            base = CLAMP((int)floorf((target - mod) / 8.0f + 0.5f), -127, 127);
            v = CLAMP(base * 8 + mod, -1023, 1023);
         } else {
            base = CLAMP((int)floorf((target - 4 - mod) / 8.0f + 0.5f), 0, 255);
            v = CLAMP(base * 8 + 4 + mod, 0, 2047);
         }

         if ((uint32_t)abs(v - target) < best_err) {
            best_err = abs(v - target);
            best_base = base;
            best_table = t;
            best_idx = i;
         }
      }
   }

   block[0] = (uint8_t)best_base;
   block[1] = best_table;
   pvr_eac_set_indices(block, best_idx);
}

/* A solid EAC alpha block: table 13 has a zero modifier. */
static void pvr_eac_a8_solid(uint8_t *const block, const uint8_t alpha)
{
   block[0] = alpha;
   block[1] = (1 << 4) | 13;
   pvr_eac_set_indices(block, 4);
}

static uint32_t pvr_etc_expand(const uint32_t v, const uint32_t bits)
{
   return (v << (8 - bits)) | (v >> (2 * bits - 8));
}

/* Per channel, the base closest to rgb once mod is added; the worst error. */
static uint32_t pvr_etc_fit(const uint8_t rgb[3],
                            const int mod,
                            const uint32_t bits[3],
                            uint32_t base[3])
{
   uint32_t max_err = 0;

   for (uint32_t c = 0; c < 3; c++) {
      uint32_t best = UINT32_MAX;

      for (uint32_t b = 0; b < (1U << bits[c]); b++) {
         const int v = CLAMP((int)pvr_etc_expand(b, bits[c]) + mod, 0, 255);
         const uint32_t err = abs(v - rgb[c]);

         if (err < best) {
            best = err;
            base[c] = b;
         }
      }

      max_err = MAX2(max_err, best);
   }

   return max_err;
}

/* Planar mode with O = H = V; the spare bits steer the mode decode. */
static void pvr_etc2_planar_solid(uint8_t *const blk, const uint32_t o[3])
{
   static const int delta[8] = { 0, 1, 2, 3, -4, -3, -2, -1 };
   const uint32_t r = o[0], g = o[1], b = o[2];

   blk[0] = (r << 1) | (g >> 6);
   blk[1] = ((g & 0x3f) << 1) | (b >> 5);
   blk[2] = (b & 0x18) | ((b >> 1) & 0x3);
   blk[3] = ((b & 0x1) << 7) | ((r >> 1) << 2) | 0x2 | (r & 0x1);
   blk[4] = (g << 1) | (b >> 5);
   blk[5] = ((b & 0x1f) << 3) | (r >> 3);
   blk[6] = ((r & 0x7) << 5) | (g >> 2);
   blk[7] = ((g & 0x3) << 6) | b;

   /* R and G must not overflow (T, H modes); B must. */
   if ((blk[0] >> 3) + delta[blk[0] & 0x7] < 0)
      blk[0] |= 0x80;
   if ((blk[1] >> 3) + delta[blk[1] & 0x7] < 0)
      blk[1] |= 0x80;
   if (((blk[2] >> 3) & 0x3) + (blk[2] & 0x3) >= 4)
      blk[2] |= 0xe0;
   else
      blk[2] |= 0x4;
}

/* A solid ETC2 RGB block in the closest of the individual, differential and
 * planar modes. Punch-through blocks have no individual mode.
 */
static void pvr_etc2_rgb_solid(uint8_t *const blk,
                               const uint8_t rgb[3],
                               const bool punchthrough)
{
   static const uint32_t planar_bits[3] = { 6, 7, 6 };
   uint32_t best_base[3], base[3];
   uint32_t best_mode = 2, best_table = 0, best_idx = 0;
   uint32_t best_err = pvr_etc_fit(rgb, 0, planar_bits, best_base);

   for (uint32_t mode = punchthrough ? 1 : 0; mode < 2; mode++) {
      const uint32_t bits[3] = { 4 + mode, 4 + mode, 4 + mode };

      for (uint32_t t = 0; t < 8; t++) {
         for (uint32_t i = 0; i < 4; i++) {
            const int mod = (i & 2 ? -1 : 1) * pvr_etc1_modifiers[t][i & 1];
            const uint32_t err = pvr_etc_fit(rgb, mod, bits, base);

            if (err < best_err) {
               best_err = err;
               best_mode = mode;
               best_table = t;
               best_idx = i;
               memcpy(best_base, base, sizeof(base));
            }
         }
      }
   }

   if (best_mode == 2) {
      pvr_etc2_planar_solid(blk, best_base);
      return;
   }

   for (uint32_t c = 0; c < 3; c++)
      blk[c] = best_mode ? best_base[c] << 3 : best_base[c] * 0x11;

   blk[3] = (best_table << 5) | (best_table << 2) | (best_mode << 1);
   blk[4] = blk[5] = (best_idx & 2) ? 0xff : 0;
   blk[6] = blk[7] = (best_idx & 1) ? 0xff : 0;
}

static inline void pvr_border_color_table_pack_single_compressed(
   struct pvr_border_color_table_value *const dst,
   const union pipe_color_union *const color,
   const struct pvr_tex_format_compressed_description *const pvr_tex_fmt_desc,
   const bool is_int,
   const struct pvr_device_info *const dev_info)
{
   if (PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced)) {
      const struct pvr_tex_format_description *pvr_tex_fmt_desc_simple =
         get_tex_format_description(pvr_tex_fmt_desc->tex_format_simple);

      pvr_border_color_table_pack_single(dst,
                                         color,
                                         pvr_tex_fmt_desc_simple,
                                         is_int,
                                         dev_info);
      return;
   }

   /* The TPU decodes the entry as one block of the texture's format, so the
    * border is a solid block.
    */
   uint8_t *const blk = dst->value;
   const uint8_t rgb[3] = {
      float_to_ubyte(color->f[0]),
      float_to_ubyte(color->f[1]),
      float_to_ubyte(color->f[2]),
   };

   memset(dst->value, 0, sizeof(dst->value));

   if (is_int)
      return;

   switch (pvr_tex_fmt_desc->tex_format) {
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ETC2_RGB:
      pvr_etc2_rgb_solid(blk, rgb, false);
      break;
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ETC2_PUNCHTHROUGHA:
      /* Punch-through alpha is 0 or 1; transparent texels are black. */
      if (color->f[3] >= 0.5f) {
         pvr_etc2_rgb_solid(blk, rgb, true);
      } else {
         blk[4] = 0xff;
         blk[5] = 0xff;
      }
      break;
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ETC2A_RGBA:
      pvr_eac_a8_solid(blk, float_to_ubyte(color->f[3]));
      pvr_etc2_rgb_solid(blk + 8, rgb, false);
      return;
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_R11_UNSIGNED:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_R11_SIGNED:
      pvr_eac_r11_solid(blk,
                        color->f[0],
                        pvr_tex_fmt_desc->tex_format ==
                           ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_R11_SIGNED);
      break;
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_RG11_UNSIGNED:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_RG11_SIGNED: {
      const bool is_signed = pvr_tex_fmt_desc->tex_format ==
                             ROGUE_TEXSTATE_FORMAT_COMPRESSED_EAC_RG11_SIGNED;

      pvr_eac_r11_solid(blk, color->f[0], is_signed);
      pvr_eac_r11_solid(blk + 8, color->f[1], is_signed);
      return;
   }
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_4X4:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_5X4:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_5X5:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_6X5:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_6X6:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_8X5:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_8X6:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_8X8:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_10X5:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_10X6:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_10X8:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_10X10:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_12X10:
   case ROGUE_TEXSTATE_FORMAT_COMPRESSED_ASTC_12X12: {
      /* A 2D LDR void-extent block: one constant UNORM16 colour, the same
       * layout for every footprint.
       */
      static const uint8_t void_extent[8] = {
         0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
      };

      memcpy(blk, void_extent, sizeof(void_extent));
      for (uint32_t c = 0; c < 4; c++) {
         const uint16_t v = (uint16_t)(CLAMP(color->f[c], 0.0f, 1.0f) * 65535.0f + 0.5f);

         blk[8 + 2 * c] = v & 0xff;
         blk[9 + 2 * c] = v >> 8;
      }
      return;
   }
   default:
      return;
   }

   /* A 64-bit block fills both halves of the entry. */
   memcpy(blk + 8, blk, 8);
}

static inline bool pvr_border_color_slot_is_supported(const uint32_t slot)
{
   if (slot < PVR_TEX_FORMAT_COUNT)
      return tex_format_is_supported(slot);

   return tex_format_compressed_is_supported(slot - PVR_TEX_FORMAT_COUNT);
}

static inline struct pvr_border_color_table_value *
pvr_border_color_slot(struct pvr_border_color_table_entry *const entry,
                      const uint32_t slot)
{
   if (slot < PVR_TEX_FORMAT_COUNT)
      return &entry->values[slot];

   return &entry->compressed_values[slot - PVR_TEX_FORMAT_COUNT];
}

struct pvr_border_color_slots {
   BITSET_DECLARE(bits, PVR_BORDER_COLOR_TABLE_NR_SLOTS);
};

/* The slots that views sampled with a border of this format read. Depth and
 * stencil samplers carry the depth- or stencil-only format of the view.
 */
static void pvr_border_color_get_slots(const VkFormat vk_format,
                                       const bool is_int,
                                       struct pvr_border_color_slots *slots)
{
   static const VkFormat ds_formats[] = {
      VK_FORMAT_D16_UNORM,         VK_FORMAT_X8_D24_UNORM_PACK32,
      VK_FORMAT_D32_SFLOAT,        VK_FORMAT_S8_UINT,
      VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT,
   };

   BITSET_ZERO(slots->bits);

   if (vk_format_is_depth_or_stencil(vk_format)) {
      for (uint32_t i = 0; i < ARRAY_SIZE(ds_formats); i++) {
         const VkFormat ds = ds_formats[i];
         uint32_t tex_format = ROGUE_TEXSTATE_FORMAT_INVALID;

         if (is_int && vk_format_has_stencil(ds)) {
            tex_format =
               pvr_arch_get_tex_format_aspect(ds, VK_IMAGE_ASPECT_STENCIL_BIT);
         } else if (!is_int && vk_format_has_depth(ds) &&
                    vk_format_has_depth(vk_format) &&
                    vk_format_depth_only(ds) ==
                       vk_format_depth_only(vk_format)) {
            tex_format =
               pvr_arch_get_tex_format_aspect(ds, VK_IMAGE_ASPECT_DEPTH_BIT);
         }

         if (tex_format_is_supported(tex_format))
            BITSET_SET(slots->bits, tex_format);
      }
   } else if (vk_format != VK_FORMAT_UNDEFINED) {
      const uint32_t tex_format = pvr_arch_get_tex_format(vk_format);
      const uint32_t slot = vk_format_is_compressed(vk_format)
                               ? PVR_TEX_FORMAT_COUNT + tex_format
                               : tex_format;

      if (tex_format != ROGUE_TEXSTATE_FORMAT_INVALID &&
          slot < PVR_BORDER_COLOR_TABLE_NR_SLOTS &&
          pvr_border_color_slot_is_supported(slot)) {
         BITSET_SET(slots->bits, slot);
      }
   }

   /* Anything else takes every slot. */
   if (BITSET_IS_EMPTY(slots->bits)) {
      for (uint32_t s = 0; s < PVR_BORDER_COLOR_TABLE_NR_SLOTS; s++) {
         if (pvr_border_color_slot_is_supported(s))
            BITSET_SET(slots->bits, s);
      }
   }
}

/** Attempt to invert a swizzle.
 *
 * If @param swz contains multiple channels with the same swizzle, this
 * operation will fail and return false. The @param dst should be preloaded
 * with suitable defaults (@var PIPE_SWIZZLE_0 or @var PIPE_SWIZZLE_1) for
 * channels with no source.
 *
 * For a given swizzle S, this function produces an inverse swizzle S' such
 * that for a given input color C:
 *
 *    C * S => C'
 *    C' * S' => C"
 *
 * The unswizzled color C" is a subset of the input color C, where channels not
 * contained in C' (because they weren't included as outputs in S) are set to
 * the defaults specified in S' as described above.
 *
 * @param swz The swizzle to invert
 * @param dst Output
 * @return true if the swizzle is invertible and the operation succeeded.
 */
static bool pvr_invert_swizzle(const unsigned char swz[4], unsigned char dst[4])
{
   bool found[4] = { false };
   unsigned i, c;

   for (i = 0; i < 4; i++) {
      c = swz[i];

      if (c > PIPE_SWIZZLE_W)
         continue;

      if (found[c])
         return false;

      dst[c] = i;
      found[c] = true;
   }

   return true;
}

static inline void pvr_border_color_swizzle_to_tex_format(
   union pipe_color_union *const color,
   const VkFormat vk_format,
   const struct pvr_tex_format_description *const pvr_tex_fmt_desc,
   bool is_int)
{
   const enum pipe_format tex_pipe_format =
      is_int ? pvr_tex_fmt_desc->pipe_format_int
             : pvr_tex_fmt_desc->pipe_format_float;

   const enum pipe_format color_format = vk_format_to_pipe_format(vk_format);
   const struct util_format_description *const color_format_desc =
      util_format_description(color_format);
   const struct util_format_description *const tex_format_desc =
      util_format_description(tex_pipe_format);

   union pipe_color_union swizzled_color;
   unsigned char composed_swizzle[4];
   unsigned char color_unswizzle[4] = {
      PIPE_SWIZZLE_0,
      PIPE_SWIZZLE_0,
      PIPE_SWIZZLE_0,
      PIPE_SWIZZLE_1,
   };
   const unsigned char *tpu_swizzle;

   ASSERTED bool invert_succeeded;

   if (color_format_desc->format == tex_pipe_format)
      return;

   /* Some format pairs (e.g. UNORM vs SRGB) fail the above test but still don't
    * require a re-swizzle.
    */
   if (memcmp(color_format_desc->swizzle,
              tex_format_desc->swizzle,
              sizeof(color_format_desc->swizzle)) == 0) {
      return;
   }

   mesa_logd("Mismatched border pipe formats: vk=%s, tex=%s",
             color_format_desc->short_name,
             tex_format_desc->short_name);

   tpu_swizzle = pvr_get_format_swizzle_for_tpu(color_format_desc);

   /* Any supported format for which this operation is necessary must have an
    * invertible swizzle.
    */
   invert_succeeded = pvr_invert_swizzle(tpu_swizzle, color_unswizzle);
   assert(invert_succeeded);

   util_format_compose_swizzles(color_unswizzle,
                                tex_format_desc->swizzle,
                                composed_swizzle);

   mesa_logd("Applying swizzle: %u%u%u%u",
             composed_swizzle[0],
             composed_swizzle[1],
             composed_swizzle[2],
             composed_swizzle[3]);

   util_format_apply_color_swizzle(&swizzled_color,
                                   color,
                                   composed_swizzle,
                                   is_int);

   *color = swizzled_color;
}

static void pvr_border_color_pack_slot(
   struct pvr_border_color_table_value *const dst,
   const uint32_t slot,
   const VkFormat vk_format,
   const union pipe_color_union *const color,
   const bool is_int,
   const struct pvr_device_info *const dev_info)
{
   memset(dst->value, 0, sizeof(dst->value));

   if (slot >= PVR_TEX_FORMAT_COUNT) {
      pvr_border_color_table_pack_single_compressed(
         dst,
         color,
         get_tex_format_compressed_description(slot - PVR_TEX_FORMAT_COUNT),
         is_int,
         dev_info);
      return;
   }

   const struct pvr_tex_format_description *const pvr_tex_fmt_desc =
      get_tex_format_description(slot);
   union pipe_color_union swizzled_color = *color;

   if (vk_format_is_color(vk_format)) {
      pvr_border_color_swizzle_to_tex_format(&swizzled_color,
                                             vk_format,
                                             pvr_tex_fmt_desc,
                                             is_int);
   }

   pvr_border_color_table_pack_single(dst,
                                      &swizzled_color,
                                      pvr_tex_fmt_desc,
                                      is_int,
                                      dev_info);
}

VkResult pvr_arch_border_color_table_init(struct pvr_device *const device)
{
   struct pvr_border_color_table *table = device->border_color_table =
      vk_zalloc(&device->vk.alloc,
                sizeof(struct pvr_border_color_table),
                8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!table)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const struct pvr_device_info *const dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   const uint32_t table_size = sizeof(struct pvr_border_color_table_entry) *
                               PVR_BORDER_COLOR_TABLE_NR_ENTRIES;

   VkResult result;

   simple_mtx_init(&table->mutex, mtx_plain);

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         table_size,
                         cache_line_size,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &table->table);
   if (result != VK_SUCCESS)
      goto err_out;

   struct pvr_border_color_table_entry *const entries = table->table->bo->map;

   for (uint32_t i = 0; i < PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES; i++) {
      const VkClearColorValue color = vk_border_color_value(i);
      const bool is_int = vk_border_color_is_int(i);

      for (uint32_t s = 0; s < PVR_BORDER_COLOR_TABLE_NR_SLOTS; s++) {
         if (!pvr_border_color_slot_is_supported(s))
            continue;

         pvr_border_color_pack_slot(pvr_border_color_slot(&entries[i], s),
                                    s,
                                    VK_FORMAT_UNDEFINED,
                                    (const union pipe_color_union *)&color,
                                    is_int,
                                    dev_info);
      }
   }

   /* Opaque black again, in a shared entry, for the formats where alpha
    * moves; those slots stay referenced.
    */
   static const VkFormat alt_formats[] = {
      VK_FORMAT_A8_UNORM,
      VK_FORMAT_A4R4G4B4_UNORM_PACK16,
      VK_FORMAT_A4B4G4R4_UNORM_PACK16,
   };
   const VkClearColorValue black =
      vk_border_color_value(VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
   struct pvr_border_color_table_value alt_values[PVR_BORDER_COLOR_TABLE_NR_SLOTS];
   struct pvr_border_color_slots alt_slots;

   BITSET_ZERO(alt_slots.bits);
   for (uint32_t f = 0; f < ARRAY_SIZE(alt_formats); f++) {
      const uint32_t s = PVR_PER_ARCH(get_tex_format)(alt_formats[f]);
      if (!pvr_border_color_slot_is_supported(s))
         continue;

      BITSET_SET(alt_slots.bits, s);
      pvr_border_color_pack_slot(&alt_values[s],
                                 s,
                                 alt_formats[f],
                                 (const union pipe_color_union *)&black,
                                 false,
                                 dev_info);
   }

   const uint32_t alt = PVR_BORDER_COLOR_TABLE_NR_FIXED_ENTRIES;
   uint32_t s;
   BITSET_FOREACH_SET (s, alt_slots.bits, PVR_BORDER_COLOR_TABLE_NR_SLOTS) {
      memcpy(pvr_border_color_slot(&entries[alt], s),
             &alt_values[s],
             sizeof(alt_values[s]));
      memcpy(table->host_values[alt][s], &alt_values[s], sizeof(alt_values[s]));
      table->slot_refs[alt][s]++;
   }
   table->opaque_black_alt = alt;

   pvr_bo_cpu_unmap(device, table->table);

   return VK_SUCCESS;

err_out:
   simple_mtx_destroy(&table->mutex);
   vk_free(&device->vk.alloc, table);

   return result;
}

void pvr_arch_border_color_table_finish(struct pvr_device *const device)
{
#if MESA_DEBUG
   for (uint32_t i = 0; i < PVR_BORDER_COLOR_TABLE_NR_ENTRIES; i++) {
      for (uint32_t s = 0; s < PVR_BORDER_COLOR_TABLE_NR_SLOTS; s++)
         assert(!device->border_color_table->slot_refs[i][s]);
   }
#endif

   pvr_bo_free(device, device->border_color_table->table);
   simple_mtx_destroy(&device->border_color_table->mutex);
   vk_free(&device->vk.alloc, device->border_color_table);
}

/* Whether a colour fits an entry: each slot is unused or holds its value.
 * With shared set, only an entry that already holds all of them fits.
 */
static bool pvr_border_color_entry_fits(
   const struct pvr_border_color_table *const table,
   const uint32_t index,
   const struct pvr_border_color_slots *const slots,
   const struct pvr_border_color_table_value *const values,
   const bool shared)
{
   uint32_t s;

   BITSET_FOREACH_SET (s, slots->bits, PVR_BORDER_COLOR_TABLE_NR_SLOTS) {
      if (!table->slot_refs[index][s]) {
         if (shared)
            return false;
         continue;
      }

      if (memcmp(table->host_values[index][s], &values[s], sizeof(values[s])))
         return false;
   }

   return true;
}

static VkResult pvr_border_color_table_create_custom_entry(
   struct pvr_device *const device,
   const struct pvr_sampler *const sampler,
   struct pvr_border_color_table *const table,
   uint32_t *const index_out)
{
   const struct pvr_device_info *const dev_info = &device->pdevice->dev_info;
   const bool is_int = vk_border_color_is_int(sampler->vk.border_color);
   VkClearColorValue color = sampler->vk.border_color_value;
   const VkFormat vk_format = sampler->vk.format;
   struct pvr_border_color_table_value *values;
   struct pvr_border_color_table_entry *entries;
   struct pvr_border_color_slots slots;
   uint32_t index = PVR_BORDER_COLOR_TABLE_NR_ENTRIES;
   VkResult result;
   bool map_table;
   uint32_t s;

   /* The TPU decodes an sRGB texture's border like its texels. */
   if (!is_int && vk_format_is_srgb(vk_format)) {
      for (uint32_t i = 0; i < 3; i++) {
         color.float32[i] =
            util_format_linear_to_srgb_float(CLAMP(color.float32[i], 0.0f, 1.0f));
      }
   }

   values = vk_alloc(&device->vk.alloc,
                     sizeof(*values) * PVR_BORDER_COLOR_TABLE_NR_SLOTS,
                     8,
                     VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!values)
      return vk_error(sampler, VK_ERROR_OUT_OF_HOST_MEMORY);

   pvr_border_color_get_slots(vk_format, is_int, &slots);

   BITSET_FOREACH_SET (s, slots.bits, PVR_BORDER_COLOR_TABLE_NR_SLOTS) {
      pvr_border_color_pack_slot(&values[s],
                                 s,
                                 vk_format,
                                 (const union pipe_color_union *)&color,
                                 is_int,
                                 dev_info);
   }

   simple_mtx_lock(&table->mutex);

   map_table = !table->table->bo->map;

   if (map_table) {
      result = pvr_bo_cpu_map_unchanged(device, table->table);
      if (result != VK_SUCCESS)
         goto err_unlock;
   }

   entries = table->table->bo->map;

   /* A replayed sampler's captured entry, then one that already holds this
    * colour, then any that fits.
    */
   const uint32_t want = sampler->replay_table_index;
   if (want >= PVR_BORDER_COLOR_TABLE_NR_FIXED_ENTRIES &&
       want < PVR_BORDER_COLOR_TABLE_NR_ENTRIES &&
       pvr_border_color_entry_fits(table, want, &slots, values, false)) {
      index = want;
   }

   for (uint32_t pass = 0;
        index == PVR_BORDER_COLOR_TABLE_NR_ENTRIES && pass < 2;
        pass++) {
      for (uint32_t i = PVR_BORDER_COLOR_TABLE_NR_FIXED_ENTRIES;
           i < PVR_BORDER_COLOR_TABLE_NR_ENTRIES;
           i++) {
         if (pvr_border_color_entry_fits(table,
                                         i,
                                         &slots,
                                         values,
                                         pass == 0)) {
            index = i;
            break;
         }
      }

      if (index < PVR_BORDER_COLOR_TABLE_NR_ENTRIES)
         break;
   }

   if (index < PVR_BORDER_COLOR_TABLE_NR_ENTRIES) {
      BITSET_FOREACH_SET (s, slots.bits, PVR_BORDER_COLOR_TABLE_NR_SLOTS) {
         if (!table->slot_refs[index][s]) {
            memcpy(pvr_border_color_slot(&entries[index], s),
                   &values[s],
                   sizeof(values[s]));
            memcpy(table->host_values[index][s], &values[s], sizeof(values[s]));
         }
      }
   }

   if (map_table)
      pvr_bo_cpu_unmap(device, table->table);

   if (index == PVR_BORDER_COLOR_TABLE_NR_ENTRIES) {
      result = vk_errorf(sampler,
                         VK_ERROR_OUT_OF_DEVICE_MEMORY,
                         "Failed to allocate border color table entry");
      goto err_unlock;
   }

   BITSET_FOREACH_SET (s, slots.bits, PVR_BORDER_COLOR_TABLE_NR_SLOTS)
      table->slot_refs[index][s]++;

   simple_mtx_unlock(&table->mutex);
   vk_free(&device->vk.alloc, values);

   *index_out = index;

   return VK_SUCCESS;

err_unlock:
   simple_mtx_unlock(&table->mutex);
   vk_free(&device->vk.alloc, values);

   return result;
}

VkResult pvr_arch_border_color_table_get_or_create_entry(
   struct pvr_device *const device,
   const struct pvr_sampler *const sampler,
   struct pvr_border_color_table *const table,
   uint32_t *const index_out)
{
   const VkBorderColor vk_type = sampler->vk.border_color;

   if (vk_type <= PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES) {
      *index_out = vk_type;
      return VK_SUCCESS;
   }

   return pvr_border_color_table_create_custom_entry(device,
                                                     sampler,
                                                     table,
                                                     index_out);
}

void pvr_arch_border_color_table_release_entry(
   struct pvr_border_color_table *const table,
   const struct pvr_sampler *const sampler)
{
   const uint32_t index = sampler->border_color_table_index;
   struct pvr_border_color_slots slots;
   uint32_t s;

   if (index < PVR_BORDER_COLOR_TABLE_NR_FIXED_ENTRIES)
      return;

   pvr_border_color_get_slots(sampler->vk.format,
                              vk_border_color_is_int(sampler->vk.border_color),
                              &slots);

   simple_mtx_lock(&table->mutex);
   BITSET_FOREACH_SET (s, slots.bits, PVR_BORDER_COLOR_TABLE_NR_SLOTS) {
      assert(table->slot_refs[index][s] > 0);
      table->slot_refs[index][s]--;
   }
   simple_mtx_unlock(&table->mutex);
}

/* Whether the view's TPU swizzle reads alpha from another channel than its
 * slot's packing holds it in.
 */
bool PVR_PER_ARCH(border_color_view_needs_alt)(VkFormat view_format)
{
   const uint32_t tex_format = PVR_PER_ARCH(get_tex_format)(view_format);
   if (!tex_format_is_supported(tex_format))
      return false;

   /* The alternate entry holds only the A8 and VK 4444 slots; compressed
    * codes overlap the uncompressed ones. */
   if (vk_format_is_compressed(view_format))
      return false;
   if (tex_format != PVR_PER_ARCH(get_tex_format)(VK_FORMAT_A8_UNORM) &&
       tex_format != PVR_PER_ARCH(get_tex_format)(VK_FORMAT_A4R4G4B4_UNORM_PACK16) &&
       tex_format != PVR_PER_ARCH(get_tex_format)(VK_FORMAT_A4B4G4R4_UNORM_PACK16))
      return false;

   const uint8_t a_view = pvr_get_format_swizzle_for_tpu(
      vk_format_description(view_format))[3];
   const uint8_t a_slot = util_format_description(
      pvr_tex_format_table[tex_format].desc.pipe_format_float)->swizzle[3];

   return a_view <= PIPE_SWIZZLE_W && a_view != a_slot;
}
