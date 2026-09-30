/*
 * Copyright © 2026 António Sarmento
 * SPDX-License-Identifier: MIT
 */

/* Serial tessellator against its lanes: every mode, spacing and level mix
 * must give the same points and indices, whatever the lane count and order,
 * and with a workgroup's lanes shared between up to 32 patches.
 */
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "poly/tessellator.h"

typedef unsigned u3 __attribute__((ext_vector_type(3)));

/* OpenCL builtins the tessellator calls, by their mangled names. */
unsigned cl_clz(unsigned x) __asm__("_Z3clzj");
unsigned cl_clz(unsigned x) { return x ? __builtin_clz(x) : 32; }
float cl_mad(float a, float b, float c) __asm__("_Z3madfff");
float cl_mad(float a, float b, float c) { return a * b + c; }
float cl_maxf(float a, float b) __asm__("_Z3maxff");
float cl_maxf(float a, float b) { return fmaxf(a, b); }
int cl_maxi(int a, int b) __asm__("_Z3maxii");
int cl_maxi(int a, int b) { return a > b ? a : b; }
int cl_mini(int a, int b) __asm__("_Z3minii");
int cl_mini(int a, int b) { return a < b ? a : b; }
unsigned cl_minu(unsigned a, unsigned b) __asm__("_Z3minjj");
unsigned cl_minu(unsigned a, unsigned b) { return a < b ? a : b; }
float cl_ceil(float x) __asm__("_Z4ceilf");
float cl_ceil(float x) { return ceilf(x); }
float cl_clamp(float x, float lo, float hi) __asm__("_Z5clampfff");
float cl_clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
unsigned cl_sub_sat(unsigned a, unsigned b) __asm__("_Z7sub_satjj");
unsigned cl_sub_sat(unsigned a, unsigned b) { return a > b ? a - b : 0; }
void cl_vstore3(u3 v, unsigned long o, unsigned *p)
   __asm__("_Z7vstore3Dv3_jmPU9CLgenericj");
void cl_vstore3(u3 v, unsigned long o, unsigned *p)
{
   p[o * 3 + 0] = v.x;
   p[o * 3 + 1] = v.y;
   p[o * 3 + 2] = v.z;
}
unsigned cl_atomic_add(unsigned *p, unsigned v)
   __asm__("_Z16atomic_fetch_addPU9CLgenericVU7_Atomicjj");
unsigned cl_atomic_add(unsigned *p, unsigned v)
{
   unsigned old = *p;
   *p = old + v;
   return old;
}

/* struct poly_heap; geometry.h does not build for the host. */
struct heap {
   uint64_t base;
   uint32_t bottom, size;
};

unsigned tess_patch_stride(void);
unsigned tess_split(unsigned local_id, unsigned wg_lanes, unsigned patches,
                    unsigned *out);
void tess_run(const struct poly_tess_params *p, unsigned prim, unsigned patch,
              unsigned mode, unsigned lanes, unsigned lane, unsigned nr_lanes);

#define MAX_PATCHES 40
#define WG_LANES    32
/* lanes argument: 32 patches per workgroup, lanes split between them */
#define LANES_SPLIT 0xffffu
#define HEAP_B      (64u << 20)

struct run {
   struct heap heap;
   uint8_t *mem;
   float tcs[MAX_PATCHES * 8];
   uint32_t counts[MAX_PATCHES];
   uint32_t coord_allocs[MAX_PATCHES];
   uint32_t npoints[MAX_PATCHES];
   uint32_t draw[5];
   uint32_t statistic;
   struct poly_tess_params p;
};

static void
run_patch(struct run *r, unsigned prim, unsigned patch, unsigned mode,
          unsigned lanes, unsigned lane, unsigned nr_lanes)
{
   uint32_t before = r->statistic;
   tess_run(&r->p, prim, patch, mode, lanes, lane, nr_lanes);
   r->npoints[patch] += r->statistic - before;
}

/* One draw as the driver runs it: count, prefix sum, emit. lanes = 0 is the
 * serial path, LANES_SPLIT the driver's workgroups; reverse runs the lanes
 * last to first.
 */
static void
run_draw(struct run *r, unsigned prim, unsigned partitioning,
         unsigned points_mode, const float *factors, unsigned nr_patches,
         unsigned lanes, bool reverse)
{
   /* Only the previous draw's allocations can be dirty. */
   memset(r->mem, 0xa5, r->heap.bottom);
   r->heap = (struct heap){ .base = (uintptr_t)r->mem, .size = HEAP_B };
   memcpy(r->tcs, factors, sizeof(float) * 8 * nr_patches);
   memset(r->counts, 0xa5, sizeof(r->counts));
   memset(r->coord_allocs, 0xa5, sizeof(r->coord_allocs));
   memset(r->npoints, 0, sizeof(r->npoints));
   r->statistic = 0;

   r->p = (struct poly_tess_params){
      .heap = (uintptr_t)&r->heap,
      .patch_coord_buffer = (uintptr_t)r->mem,
      .coord_allocs = (uintptr_t)r->coord_allocs,
      .out_draws = (uintptr_t)r->draw,
      .tcs_buffer = (uintptr_t)r->tcs,
      .counts = (uintptr_t)r->counts,
      .statistic = (uintptr_t)&r->statistic,
      .tcs_stride_el = 8,
      .nr_patches = nr_patches,
      .partitioning = partitioning,
      .points_mode = points_mode,
      .isolines = prim == 0,
   };

   for (unsigned i = 0; i < nr_patches; ++i)
      run_patch(r, prim, i, POLY_TESS_MODE_COUNT, lanes != 0, 0, 1);

   uint32_t total = 0;
   for (unsigned i = 0; i < nr_patches; ++i) {
      total += r->counts[i];
      r->counts[i] = total;
   }
   uint32_t offs = r->heap.bottom;
   r->heap.bottom += (total * 4 + 15) & ~15u;
   r->p.index_buffer = (uintptr_t)(r->mem + offs);

   if (lanes == LANES_SPLIT) {
      for (unsigned first = 0; first < nr_patches; first += WG_LANES) {
         unsigned patches = MIN2(nr_patches - first, WG_LANES);
         for (unsigned k = 0; k < WG_LANES; ++k) {
            unsigned local = reverse ? WG_LANES - 1 - k : k, out[3];
            if (tess_split(local, WG_LANES, patches, out)) {
               run_patch(r, prim, first + out[0], POLY_TESS_MODE_WITH_COUNTS,
                         1, out[1], out[2]);
            }
         }
      }
      return;
   }

   unsigned n = lanes ? lanes : 1;
   for (unsigned i = 0; i < nr_patches; ++i) {
      for (unsigned k = 0; k < n; ++k) {
         run_patch(r, prim, i, POLY_TESS_MODE_WITH_COUNTS, lanes != 0,
                   reverse ? n - 1 - k : k, n);
      }
   }
}

static const uint32_t *
patch_indices(const struct run *r, unsigned i, uint32_t *n)
{
   uint32_t first = i ? r->counts[i - 1] : 0;
   *n = r->counts[i] - first;
   return (const uint32_t *)(uintptr_t)r->p.index_buffer + first;
}

static const uint32_t *
patch_points(const struct run *r, unsigned i)
{
   return (const uint32_t *)(r->mem + (size_t)r->coord_allocs[i] * 8);
}

static unsigned failures, checks;
static uint64_t total_points, total_indices;

static bool
same(const struct run *a, const struct run *b, unsigned nr_patches)
{
   if (a->statistic != b->statistic)
      return false;

   for (unsigned i = 0; i < nr_patches; ++i) {
      uint32_t na, nb;
      const uint32_t *ia = patch_indices(a, i, &na);
      const uint32_t *ib = patch_indices(b, i, &nb);

      if (na != nb || memcmp(ia, ib, na * 4))
         return false;

      if (a->npoints[i] != b->npoints[i])
         return false;

      if (a->npoints[i] &&
          memcmp(patch_points(a, i), patch_points(b, i), a->npoints[i] * 8))
         return false;
   }

   return true;
}

/* Every index names a point of its own patch and every point was written. */
static bool
sane(const struct run *r, unsigned nr_patches)
{
   for (unsigned i = 0; i < nr_patches; ++i) {
      uint32_t n;
      const uint32_t *idx = patch_indices(r, i, &n);
      uint32_t bias = i * tess_patch_stride();

      for (uint32_t k = 0; k < n; ++k) {
         if (idx[k] < bias || idx[k] - bias >= r->npoints[i])
            return false;
      }

      const uint32_t *pt = patch_points(r, i);
      for (uint32_t k = 0; k < r->npoints[i] * 2; ++k) {
         if (pt[k] > 0x10000)
            return false;
      }

      total_points += r->npoints[i];
      total_indices += n;
   }

   return true;
}

static struct run ref, par;
static const unsigned lane_counts[] = { 1, 3, 32, 64, LANES_SPLIT };
static const char *prim_names[] = { "isolines", "triangles", "quads" };

static void
check(unsigned prim, unsigned part, unsigned points_mode,
      const float *factors, unsigned nr_patches)
{
   run_draw(&ref, prim, part, points_mode, factors, nr_patches, 0, false);

   bool ok = sane(&ref, nr_patches);
   for (unsigned l = 0; ok && l < ARRAY_SIZE(lane_counts); ++l) {
      for (unsigned rev = 0; ok && rev < 2; ++rev) {
         run_draw(&par, prim, part, points_mode, factors, nr_patches,
                  lane_counts[l], rev);
         ok = same(&ref, &par, nr_patches);
      }
   }

   ++checks;
   if (!ok && failures++ < 20) {
      fprintf(stderr, "MISMATCH %s part %u points %u:", prim_names[prim],
              part, points_mode);
      for (unsigned k = 0; k < 6; ++k)
         fprintf(stderr, " %g", factors[k == 5 ? 5 : (k == 4 ? 4 : k)]);
      fprintf(stderr, "\n");
   }
}

static uint32_t rng = 0x12345678;

static uint32_t
next(void)
{
   rng ^= rng << 13;
   rng ^= rng >> 17;
   rng ^= rng << 5;
   return rng;
}

/* Integers 1..64 and the values around the clamps and fractions. */
static float
level(uint32_t x)
{
   static const float odd[] = { -1.0f, 0.0f, 0.5f, 1.0f, 1.0f + 1e-6f,
                                1.5f, 2.5f, 3.3f, 7.75f, 31.5f, 62.9f,
                                63.5f, 64.0f, 65.0f, 100.0f, NAN };
   if (x % 4 == 0)
      return odd[(x / 4) % ARRAY_SIZE(odd)];
   return 1.0f + (float)((x / 4) % 64);
}

int
main(void)
{
   ref.mem = malloc(HEAP_B);
   par.mem = malloc(HEAP_B);
   memset(ref.mem, 0xa5, HEAP_B);
   memset(par.mem, 0xa5, HEAP_B);
   float f[MAX_PATCHES * 8];

   for (unsigned prim = 0; prim < 3; ++prim) {
      for (unsigned part = 0; part < 3; ++part) {
         for (unsigned points_mode = 0; points_mode < 2; ++points_mode) {
            /* Every integer level, all factors equal. */
            for (unsigned l = 1; l <= 64; ++l) {
               for (unsigned k = 0; k < 8; ++k)
                  f[k] = l;
               check(prim, part, points_mode, f, 1);
            }

            /* Inner against outer, integers 1..64 on a grid. */
            for (unsigned i = 1; i <= 64; i += 3) {
               for (unsigned o = 1; o <= 64; o += 3) {
                  for (unsigned k = 0; k < 8; ++k)
                     f[k] = k < 4 ? o : i;
                  f[5] = 65 - i;
                  f[1] = 65 - o;
                  check(prim, part, points_mode, f, 1);
               }
            }

            /* Random mixes, several patches per draw. */
            for (unsigned it = 0; it < 400; ++it) {
               unsigned n = 1 + next() % MAX_PATCHES;
               for (unsigned k = 0; k < n * 8; ++k)
                  f[k] = level(next());
               check(prim, part, points_mode, f, n);
            }

            /* Draws of identical patches (the invariance tests' shape). */
            static const unsigned counts[] = { 2, 3, 5, 31, 33, 40 };
            for (unsigned it = 0; it < 60; ++it) {
               unsigned n = counts[it % ARRAY_SIZE(counts)];
               for (unsigned k = 0; k < 8; ++k)
                  f[k] = level(next());
               for (unsigned q = 1; q < n; ++q)
                  memcpy(&f[q * 8], f, 8 * sizeof(float));
               check(prim, part, points_mode, f, n);
            }
         }
      }
   }

   printf("%u draws, %u mismatches, %llu points, %llu indices\n", checks,
          failures, (unsigned long long)total_points,
          (unsigned long long)total_indices);
   return failures ? 1 : 0;
}
