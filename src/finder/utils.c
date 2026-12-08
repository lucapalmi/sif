/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "utils.h"

#include "sif/core/macros.h"
#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "sif/utils/sort.h"

#include "core/system_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Logical partitioning of the candidate scan. Decoupled from the thread count
 * so the two passes agree on chunk boundaries regardless of the team size. */
#define FINDER_SCAN_CHUNKS 256

/* Parallel, and still the serial sort's order: equal depths are common in
 * float32 and their order decides which of two touching voids is taken. */
SIF_DEFINE_QUICKSORT_PARALLEL(sort_candidates, sif_candidate_t, a.delta < b.delta)

/* --- Fast candidate order --- */

/* Deepest first and, for equal depths, by position: a total order, so that the
 * result is the same whichever way it was reached. The radix sort leaves runs
 * of equal depth to this, and it is the whole sort for a short list. */
SIF_DEFINE_QUICKSORT(sort_candidates_total, sif_candidate_t,
  a.delta < b.delta ||
    (a.delta == b.delta &&
      (a.flat_idx < b.flat_idx ||
        (a.flat_idx == b.flat_idx && a.refined < b.refined))))

/*
 * A depth as an unsigned integer that orders as the depth does: the bits of the
 * float with the sign flipped, and all of them flipped for a negative one. Both
 * zeros are the same key, as they are the same depth to the comparison.
 */
#ifdef SIF_USE_DOUBLE
typedef uint64_t depth_key_t;
#else
typedef uint32_t depth_key_t;
#endif
#define DEPTH_KEY_BITS ((int)(8 * sizeof(depth_key_t)))

static inline depth_key_t depth_key(sif_real depth) {
  depth_key_t u;
  memcpy(&u, &depth, sizeof u);
  if ((u << 1) == 0)
    return (depth_key_t)1 << (DEPTH_KEY_BITS - 1);
  const depth_key_t sign = (depth_key_t)1 << (DEPTH_KEY_BITS - 1);
  return (u & sign) ? ~u : (u | sign);
}

/*
 * Most significant digit radix sort, in place: no second copy of a list that
 * can hold hundreds of millions of candidates. Each level deals the list into
 * RADIX_BUCKETS by the next RADIX_BITS of the key, then sorts every bucket on
 * the bits below. The key is taken from the smallest depth of the list, so the
 * digits start where the depths differ: deepest-first depths all lie within a
 * few binades, and a plain top byte would put the lot in one bucket.
 *
 * A bucket is sorted by a task of its own when it is large enough to be worth
 * one. Past the last digit its depths are equal, and position decides.
 */
#define RADIX_BITS    11
#define RADIX_BUCKETS (1u << RADIX_BITS)
#define RADIX_SMALL   64u

/* A bucket is worth a task of its own from here: the top level deals a list of
 * tens of millions into 2048 buckets of tens of thousands, far under the
 * cutoff of the quicksort, and they are what has to run side by side. */
#define RADIX_TASK_CUTOFF 4096u

static inline uint32_t radix_digit(
  sif_real depth, depth_key_t key_min, int shift) {
  return (uint32_t)(((depth_key(depth) - key_min) >> shift) &
                    (RADIX_BUCKETS - 1u));
}

static void radix_sort_level(
  sif_candidate_t* a, uint64_t n, depth_key_t key_min, int shift) {
  if (n <= RADIX_SMALL) {
    sort_candidates_total(a, n);
    return;
  }

  uint64_t count[RADIX_BUCKETS] = {0};
  uint64_t start[RADIX_BUCKETS];
  uint64_t next[RADIX_BUCKETS];
  for (uint64_t i = 0; i < n; i++)
    count[radix_digit(a[i].delta, key_min, shift)]++;

  uint64_t at = 0;
  for (uint32_t b = 0; b < RADIX_BUCKETS; b++) {
    start[b] = next[b] = at;
    at += count[b];
  }

  /* Every depth in one bucket: nothing to move at this level. */
  const uint32_t first = radix_digit(a[0].delta, key_min, shift);
  if (count[first] != n) {
    /* Each bucket's next free slot is where the element it holds belongs:
     * take what is there, put it in its own bucket, and carry on with what
     * that displaced, until one comes home. */
    for (uint32_t b = 0; b < RADIX_BUCKETS; b++) {
      const uint64_t stop = start[b] + count[b];
      while (next[b] < stop) {
        sif_candidate_t e = a[next[b]];
        uint32_t d = radix_digit(e.delta, key_min, shift);
        while (d != b) {
          const sif_candidate_t displaced = a[next[d]];
          a[next[d]++] = e;
          e = displaced;
          d = radix_digit(e.delta, key_min, shift);
        }
        a[next[b]++] = e;
      }
    }
  }

  const int below = shift >= RADIX_BITS ? shift - RADIX_BITS : 0;
  for (uint32_t b = 0; b < RADIX_BUCKETS; b++) {
    sif_candidate_t* bucket = a + start[b];
    const uint64_t m = count[b];
    if (m < 2)
      continue;
    if (shift == 0) {
      sort_candidates_total(bucket, m);
    } else if (m >= RADIX_TASK_CUTOFF) {
      SIF_PRAGMA_HELPER(omp task untied firstprivate(bucket, m, key_min, below))
      radix_sort_level(bucket, m, key_min, below);
    } else {
      radix_sort_level(bucket, m, key_min, below);
    }
  }
}

/*
 * The first level, and any bucket as large as it, on every thread: the deal
 * into buckets is the one step of the sort that cannot be done in place side
 * by side, so it goes through a second copy of the list.
 *
 * The list is cut into chunks, each counted by a task of its own. A bucket
 * then has room for each chunk's share of it, one after the other, which
 * fixes where every element goes before any of them moves, so the chunks
 * scatter at once and never meet. Each bucket is copied back and sorted by a
 * task of its own, and the largest of them deal themselves again the same
 * way. Every task reads and writes only its own chunk or bucket, so the result
 * is the one the serial level gives.
 *
 * `scratch` is as long as the list, and a bucket's range in it is the range it
 * has in `a`: buckets of one level, and of the levels below, never share one.
 * Called from inside a parallel region, from a task or the single thread
 * that is spawning them.
 */
#define RADIX_PAR_MIN      (1u << 20)
#define RADIX_CHUNK_MIN    (1u << 16)
#define RADIX_CHUNKS_PER_T 8u

static void radix_sort_parallel(sif_candidate_t* a, sif_candidate_t* scratch,
  uint64_t n, depth_key_t key_min, int shift) {

  uint64_t n_chunks = (uint64_t)RADIX_CHUNKS_PER_T *
                      (uint64_t)sif__system_max_threads();
  if (n_chunks > n / RADIX_CHUNK_MIN)
    n_chunks = n / RADIX_CHUNK_MIN;
  if (n_chunks < 1)
    n_chunks = 1;

  uint64_t* hist = calloc(n_chunks * RADIX_BUCKETS, sizeof(*hist));
  if (!hist) {
    radix_sort_level(a, n, key_min, shift);
    return;
  }

  for (uint64_t c = 0; c < n_chunks; c++) {
    const uint64_t lo = n * c / n_chunks;
    const uint64_t hi = n * (c + 1) / n_chunks;
    uint64_t* row = hist + c * RADIX_BUCKETS;
    SIF_PRAGMA_HELPER(
      omp task untied firstprivate(a, lo, hi, row, key_min, shift))
    for (uint64_t i = lo; i < hi; i++)
      row[radix_digit(a[i].delta, key_min, shift)]++;
  }
  SIF_PRAGMA_HELPER(omp taskwait)

  /* Each row becomes where its chunk writes its share of each bucket. */
  uint64_t start[RADIX_BUCKETS];
  uint64_t count[RADIX_BUCKETS];
  uint64_t at = 0;
  for (uint32_t b = 0; b < RADIX_BUCKETS; b++) {
    uint64_t at_b = at;
    for (uint64_t c = 0; c < n_chunks; c++) {
      const uint64_t share = hist[c * RADIX_BUCKETS + b];
      hist[c * RADIX_BUCKETS + b] = at_b;
      at_b += share;
    }
    start[b] = at;
    count[b] = at_b - at;
    at = at_b;
  }

  for (uint64_t c = 0; c < n_chunks; c++) {
    const uint64_t lo = n * c / n_chunks;
    const uint64_t hi = n * (c + 1) / n_chunks;
    uint64_t* row = hist + c * RADIX_BUCKETS;
    SIF_PRAGMA_HELPER(
      omp task untied firstprivate(a, scratch, lo, hi, row, key_min, shift))
    for (uint64_t i = lo; i < hi; i++)
      scratch[row[radix_digit(a[i].delta, key_min, shift)]++] = a[i];
  }
  SIF_PRAGMA_HELPER(omp taskwait)
  free(hist);

  const int below = shift >= RADIX_BITS ? shift - RADIX_BITS : 0;
  for (uint32_t b = 0; b < RADIX_BUCKETS; b++) {
    const uint64_t m = count[b];
    if (m == 0)
      continue;
    sif_candidate_t* bucket = a + start[b];
    sif_candidate_t* spare = scratch + start[b];
    SIF_PRAGMA_HELPER(
      omp task untied firstprivate(bucket, spare, m, key_min, shift, below))
    {
      memcpy(bucket, spare, m * sizeof(*bucket));
      if (m < 2) {
        /* Nothing to order. */
      } else if (shift == 0) {
        sort_candidates_total(bucket, m);
      } else if (m >= RADIX_PAR_MIN) {
        radix_sort_parallel(bucket, spare, m, key_min, below);
      } else {
        radix_sort_level(bucket, m, key_min, below);
      }
    }
  }
}

static void sort_candidates_fast(sif_candidate_t* a, uint64_t n) {
  if (n < 2)
    return;
  if (n <= RADIX_SMALL) {
    sort_candidates_total(a, n);
    return;
  }

  depth_key_t key_min = ~(depth_key_t)0, key_max = 0;
#pragma omp parallel for reduction(min : key_min) reduction(max : key_max) \
  if (n > SIF_QUICKSORT_TASK_CUTOFF)
  for (uint64_t i = 0; i < n; i++) {
    const depth_key_t k = depth_key(a[i].delta);
    key_min = k < key_min ? k : key_min;
    key_max = k > key_max ? k : key_max;
  }

  /* Bits the keys differ in, and the digit that starts at the top of them. */
  int span = 0;
  for (depth_key_t d = key_max - key_min; d; d >>= 1)
    span++;
  const int shift = span > RADIX_BITS ? span - RADIX_BITS : 0;

  if (n <= SIF_QUICKSORT_TASK_CUTOFF) {
    radix_sort_level(a, n, key_min, shift);
    return;
  }

  /* A second copy of the list for the parallel deal; without room for it the
   * deal is done in place, on one thread, and the rest as before. */
  sif_candidate_t* scratch =
    n >= RADIX_PAR_MIN ? sif_malloc_aligned(n * sizeof(*scratch)) : NULL;
  if (!scratch && n >= RADIX_PAR_MIN)
    SIF_LOG_TRACE("finder.exodus",
      "sort: no room for a second copy of %" PRIu64 " candidates; "
      "the first deal is on one thread", n);

  SIF_PRAGMA_HELPER(omp parallel)
  SIF_PRAGMA_HELPER(omp single nowait)
  {
    if (scratch)
      radix_sort_parallel(a, scratch, n, key_min, shift);
    else
      radix_sort_level(a, n, key_min, shift);
  }
  sif_free_aligned(scratch);
}

void sif__finder_sort_candidates(
  sif_candidate_t* items, uint64_t count, sif_candidate_order_t order) {
  if (order == SIF_CANDIDATE_ORDER_FAST)
    sort_candidates_fast(items, count);
  else
    sort_candidates(items, count);
}

/* --- 1. Base Utilities --- */

SIF_PURE_FUNCTION inline uint64_t sif__flat_index(
  uint32_t n, uint32_t ix, uint32_t iy, uint32_t iz) {
  return (uint64_t)ix * n * n + (uint64_t)iy * n + (uint64_t)iz;
}

int sif__finder_check_args(const char* tag, const sif_real* radii,
  uint32_t n_radii, sif_real threshold, sif_real overlap_fraction) {

  if (!radii || n_radii == 0) {
    SIF_LOG_ERROR(tag, "radii: none given");
    return SIF_ERR_INVALID;
  }
  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] > 0.0f) || !isfinite(radii[i])) {
      SIF_LOG_ERROR(
        tag, "radii[%u] = %g: not a positive radius", i, (double)radii[i]);
      return SIF_ERR_INVALID;
    }
  }
  if (!(threshold > -1.0f && threshold < 0.0f)) {
    SIF_LOG_ERROR(tag, "threshold %g: not a density contrast in (-1, 0)",
      (double)threshold);
    return SIF_ERR_INVALID;
  }
  if (!(overlap_fraction >= 0.0f && overlap_fraction <= 1.0f)) {
    SIF_LOG_ERROR(
      tag, "overlap_fraction %g: not in [0, 1]", (double)overlap_fraction);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

/* --- 2. Field preparation --- */

/*
 * Below this many cells per radius the top-hat no longer suppresses the modes
 * the deconvolution amplifies. At two cells the net gain at the Nyquist corner
 * is about 1.1; at one it is several, and the finder would be hunting minima
 * in noise the deconvolution put there itself.
 */
#define FINDER_MIN_CELLS_PER_RADIUS 2.0f

static const char* window_name(int order) {
  static const char* names[] = {"unknown", "NGP", "CIC", "TSC", "PCS"};
  return (order >= 0 && order <= 4) ? names[order] : "unknown";
}

int sif__finder_deconvolve_window(const char* tag, sif_fft_workspace_t* ws,
  const sif_grid_t* grid, sif_real min_radius, sif_option opt) {

  if (opt & SIF_FINDER_KEEP_CIC_WINDOW) {
    SIF_LOG_TRACE(tag, "keeping the assignment window, as requested");
    return SIF_OK;
  }

  const int order = sif__fft_grid_window_order(grid);
  const sif_window_mode_t mode = (opt & SIF_FINDER_ALIASING_WINDOW)
                                   ? SIF__WINDOW_ALIASING
                                   : SIF__WINDOW_FULL;
  const int interlaced = grid->interlaced != 0;

  if (min_radius < FINDER_MIN_CELLS_PER_RADIUS * grid->cell_length) {
    SIF_LOG_WARNING(tag,
      "the smallest radius is %g, under %.0f cells of %g; deconvolving the "
      "%s window multiplies the Nyquist corner by %.3g, more than the top-hat "
      "there suppresses. Refine the grid, drop that radius, or pass "
      "SIF_FINDER_KEEP_CIC_WINDOW",
      (double)min_radius, (double)FINDER_MIN_CELLS_PER_RADIUS,
      (double)grid->cell_length, window_name(order),
      sif__fft_window_corner_gain(order, mode, interlaced));
  }

  if (grid->assignment == SIF_ASSIGNMENT_UNKNOWN)
    SIF_LOG_TRACE(tag, "the grid does not record its assignment; taking CIC");

  const int status =
    sif__fft_set_window_correction(ws, order, mode, interlaced);
  if (status != SIF_OK)
    SIF_LOG_ERROR(tag, "failed to set up the %s window correction",
      window_name(order));

  return status;
}

/* --- 3. Candidate scanning --- */

void sif__candidate_buffer_free(sif_candidate_buffer_t* buf) {
  if (!buf)
    return;
  sif_free_aligned(buf->items);
  buf->items = NULL;
  buf->count = 0;
  buf->capacity = 0;
}

/* Shared predicate for both passes, so they can never disagree. */
static inline uint8_t cell_is_candidate(const sif_real* delta,
  const sif_bitmask_t* mask, uint64_t i, sif_real threshold) {

  return delta[i] <= threshold && !sif_bitmask_get(mask, i);
}

int sif__finder_scan_candidates(const char* tag, const sif_grid_t* grid,
  const sif_bitmask_t* mask, sif_real threshold, sif_candidate_buffer_t* buf) {

  const uint64_t total_cells = grid->total_cells;
  const sif_real* g_delta = SIF_ASSUME_ALIGNED(grid->values);

  buf->count = 0;

  uint64_t chunk_offsets[FINDER_SCAN_CHUNKS] = {0};
  const uint64_t chunk = total_cells / FINDER_SCAN_CHUNKS;

  /* pass 1: count per chunk */
#pragma omp parallel for schedule(static, 1)
  for (int c = 0; c < FINDER_SCAN_CHUNKS; c++) {
    const uint64_t start = (uint64_t)c * chunk;
    const uint64_t end =
      (c == FINDER_SCAN_CHUNKS - 1) ? total_cells : start + chunk;

    uint64_t local = 0;
    for (uint64_t i = start; i < end; i++)
      local += cell_is_candidate(g_delta, mask, i, threshold);
    chunk_offsets[c] = local;
  }

  /* exclusive prefix sum: chunk_offsets[c] becomes that chunk's write cursor */
  uint64_t n_candidates = 0;
  for (int c = 0; c < FINDER_SCAN_CHUNKS; c++) {
    const uint64_t count = chunk_offsets[c];
    chunk_offsets[c] = n_candidates;
    n_candidates += count;
  }

  if (n_candidates == 0)
    return SIF_OK;

  if (n_candidates > buf->capacity) {
    const uint64_t new_capacity = (uint64_t)((double)n_candidates * 1.2) + 1;

    /* Pass 2 rewrites every entry, so nothing in the old buffer is worth
     * carrying over. Releasing it first keeps the high-water mark at one
     * buffer instead of two, which on a 2250^3 grid is the difference between
     * ~10 and ~19 GiB at a 5% candidate rate. The cost is that a failure here
     * leaves the buffer empty rather than stale, so count and capacity are
     * cleared to match: the caller aborts the run either way. */
    sif_free_aligned(buf->items);
    buf->items = NULL;
    buf->capacity = 0;

    sif_candidate_t* items =
      sif_malloc_aligned(new_capacity * sizeof(sif_candidate_t));
    if (!items) {
      SIF_LOG_ERROR(
        tag, "failed to allocate %" PRIu64 " candidates", new_capacity);
      return SIF_ERR_ALLOC;
    }
    buf->items = items;
    buf->capacity = new_capacity;
  }

  sif_candidate_t* candidates = buf->items;

  /* pass 2: write, each chunk into its own reserved span */
#pragma omp parallel for schedule(static, 1)
  for (int c = 0; c < FINDER_SCAN_CHUNKS; c++) {
    const uint64_t start = (uint64_t)c * chunk;
    const uint64_t end =
      (c == FINDER_SCAN_CHUNKS - 1) ? total_cells : start + chunk;

    uint64_t w = chunk_offsets[c];
    for (uint64_t i = start; i < end; i++) {
      if (cell_is_candidate(g_delta, mask, i, threshold)) {
        candidates[w].flat_idx = i;
        candidates[w].delta = g_delta[i];
        candidates[w].refined = 0;
        w++;
      }
    }
  }

  sif__finder_sort_candidates(
    candidates, n_candidates, (sif_candidate_order_t)buf->order);
  buf->count = n_candidates;

  return SIF_OK;
}

/* --- 3b. Minimum scanning --- */

/* How far the Newton step may move a centre off its node, in cells per axis.
 * A discrete minimum is not always within half a cell of the continuous one:
 * in a basin elongated off the axes it can be most of a cell away, and at
 * half a cell a quarter of minima were being sent back to their node. Past
 * one cell the quadratic is being trusted further than the stencil it came
 * from. */
#define MINIMUM_MAX_STEP 1.0


/* Gathers the 27 values around node (ix, iy, iz), s[(a+1)*9 + (b+1)*3 + c+1]
 * holding the one at offset (a, b, c), and the flat indices alongside. */
static SIF_ALWAYS_INLINE void load_stencil(const sif_real* f, uint32_t n,
  uint32_t ix, uint32_t iy, uint32_t iz, sif_real s[27], uint64_t idx[27]) {

  const uint32_t xs[3] = {(ix + n - 1) % n, ix, (ix + 1) % n};
  const uint32_t ys[3] = {(iy + n - 1) % n, iy, (iy + 1) % n};
  const uint32_t zs[3] = {(iz + n - 1) % n, iz, (iz + 1) % n};

  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++)
      for (int c = 0; c < 3; c++) {
        const uint64_t i = ((uint64_t)xs[a] * n + ys[b]) * n + zs[c];
        idx[a * 9 + b * 3 + c] = i;
        s[a * 9 + b * 3 + c] = f[i];
      }
}

/* Strictly below every neighbour, ties broken by flat index: a neighbour at a
 * lower index wins an equal value, so of any run of equal values exactly the
 * lowest-indexed is a minimum. */
static SIF_ALWAYS_INLINE int is_minimum(
  const sif_real s[27], const uint64_t idx[27]) {

  const sif_real v = s[13];
  const uint64_t c = idx[13];
  for (int k = 0; k < 27; k++) {
    if (k == 13)
      continue;
    if (idx[k] < c ? !(v < s[k]) : !(v <= s[k]))
      return 0;
  }
  return 1;
}

/*
 * One Newton step from the node: gradient and Hessian by central differences
 * on the stencil, cross terms included, then d = -H^-1 g by cofactors. Exact
 * for a quadratic, which a basin smoothed well past the cell scale is to
 * within its cubic term. In double, because at a large rung the second
 * differences are small against the values they are taken from.
 *
 * @return 1 with the step in `d` and the depth at its end in `depth`, or 0 if
 * the stencil is not convex or the step goes further than MINIMUM_MAX_STEP.
 */
static SIF_ALWAYS_INLINE int newton_step(
  const sif_real s[27], double d[3], double* depth) {

#define S(a, b, c) ((double)s[((a) + 1) * 9 + ((b) + 1) * 3 + ((c) + 1)])
  const double c0 = S(0, 0, 0);
  const double g0 = 0.5 * (S(1, 0, 0) - S(-1, 0, 0));
  const double g1 = 0.5 * (S(0, 1, 0) - S(0, -1, 0));
  const double g2 = 0.5 * (S(0, 0, 1) - S(0, 0, -1));

  const double h00 = S(1, 0, 0) - 2.0 * c0 + S(-1, 0, 0);
  const double h11 = S(0, 1, 0) - 2.0 * c0 + S(0, -1, 0);
  const double h22 = S(0, 0, 1) - 2.0 * c0 + S(0, 0, -1);
  const double h01 =
    0.25 * (S(1, 1, 0) - S(1, -1, 0) - S(-1, 1, 0) + S(-1, -1, 0));
  const double h02 =
    0.25 * (S(1, 0, 1) - S(1, 0, -1) - S(-1, 0, 1) + S(-1, 0, -1));
  const double h12 =
    0.25 * (S(0, 1, 1) - S(0, 1, -1) - S(0, -1, 1) + S(0, -1, -1));
#undef S

  /* Cofactors of the symmetric H; the determinant expands along row 0. */
  const double k00 = h11 * h22 - h12 * h12;
  const double k01 = h02 * h12 - h01 * h22;
  const double k02 = h01 * h12 - h02 * h11;
  const double k11 = h00 * h22 - h02 * h02;
  const double k12 = h01 * h02 - h00 * h12;
  const double k22 = h00 * h11 - h01 * h01;
  const double det = h00 * k00 + h01 * k01 + h02 * k02;

  /* Positive definite, by Sylvester's leading minors. */
  if (!(h00 > 0.0 && k22 > 0.0 && det > 0.0))
    return 0;

  d[0] = -(k00 * g0 + k01 * g1 + k02 * g2) / det;
  d[1] = -(k01 * g0 + k11 * g1 + k12 * g2) / det;
  d[2] = -(k02 * g0 + k12 * g1 + k22 * g2) / det;

  if (!(fabs(d[0]) <= MINIMUM_MAX_STEP && fabs(d[1]) <= MINIMUM_MAX_STEP &&
        fabs(d[2]) <= MINIMUM_MAX_STEP))
    return 0;

  *depth = c0 + 0.5 * (g0 * d[0] + g1 * d[1] + g2 * d[2]);
  return 1;
}

/* The whole-cell part of a step, rounding half away from nothing: a step of
 * exactly half a cell stays on its node. */
static SIF_ALWAYS_INLINE int32_t step_cells(double d) {
  return d > 0.5 ? 1 : (d < -0.5 ? -1 : 0);
}

/*
 * Moves a minimum by one Newton step on the top-hat stencil `s` around its
 * node (ix, iy, iz): to the node nearest the step's end, with the rest in
 * `off`. The centre has to sit on a candidate cell, or a survey void could be
 * placed on unobserved space; a step that fails, or lands elsewhere, leaves
 * the minimum where it is.
 *
 * @return 1 for a minimum that moved, 0 for one that stayed.
 */
static int refine_newton(const sif_real s[27], const sif_bitmask_t* below,
  uint32_t n, uint32_t ix, uint32_t iy, uint32_t iz, sif_candidate_t* cand,
  sif_offset_t* off) {

  double d[3], depth;
  if (!newton_step(s, d, &depth))
    return 0;

  const int32_t sx = step_cells(d[0]);
  const int32_t sy = step_cells(d[1]);
  const int32_t sz = step_cells(d[2]);
  const uint32_t jx = (uint32_t)(((int64_t)ix + sx + n) % n);
  const uint32_t jy = (uint32_t)(((int64_t)iy + sy + n) % n);
  const uint32_t jz = (uint32_t)(((int64_t)iz + sz + n) % n);
  const uint64_t flat = ((uint64_t)jx * n + jy) * n + jz;
  if (!sif_bitmask_get(below, flat))
    return 0;

  cand->flat_idx = flat;
  off->dx = (sif_real)(d[0] - sx);
  off->dy = (sif_real)(d[1] - sy);
  off->dz = (sif_real)(d[2] - sz);
  return 1;
}

/* A node offset within the search ball of SIF_FINDER_REFINE_GAUSSIAN_GRID. */
typedef struct {
  int32_t d[3];
} ball_offset_t;

/*
 * Moves a minimum of the top-hat field to the minimum of the smoothed field
 * `g` within `ball` (the nodes within the Gaussian's width of its own), placed
 * between the nodes by one Newton step on g there. The minimum it finds has
 * to be one of g's own, below its 26 neighbours: one on the edge of the ball
 * means g goes on falling past it, and the minimum stays where it is. So does
 * one whose final centre is further than `ball_cells` from the node, or not
 * on a candidate cell.
 *
 * @return 1 for a minimum that moved, 0 for one that stayed.
 */
static int refine_gaussian(const sif_real* g, const sif_bitmask_t* below,
  uint32_t n, uint32_t ix, uint32_t iy, uint32_t iz, const ball_offset_t* ball,
  uint64_t n_ball, double ball_cells, sif_candidate_t* cand,
  sif_offset_t* off) {

  /* The lowest node of the ball, equal values going to the lower index. */
  int32_t best[3] = {0, 0, 0};
  uint64_t best_flat = UINT64_MAX;
  sif_real best_g = 0.0f;
  for (uint64_t b = 0; b < n_ball; b++) {
    const uint32_t x = (uint32_t)(((int64_t)ix + ball[b].d[0]) % n + n) % n;
    const uint32_t y = (uint32_t)(((int64_t)iy + ball[b].d[1]) % n + n) % n;
    const uint32_t z = (uint32_t)(((int64_t)iz + ball[b].d[2]) % n + n) % n;
    const uint64_t flat = ((uint64_t)x * n + y) * n + z;
    const sif_real v = g[flat];
    if (best_flat == UINT64_MAX || v < best_g ||
        (v == best_g && flat < best_flat)) {
      best_g = v;
      best_flat = flat;
      for (int a = 0; a < 3; a++)
        best[a] = ball[b].d[a];
    }
  }

  const uint32_t mx = (uint32_t)(((int64_t)ix + best[0]) % n + n) % n;
  const uint32_t my = (uint32_t)(((int64_t)iy + best[1]) % n + n) % n;
  const uint32_t mz = (uint32_t)(((int64_t)iz + best[2]) % n + n) % n;
  sif_real s[27];
  uint64_t idx[27];
  load_stencil(g, n, mx, my, mz, s, idx);
  if (!is_minimum(s, idx))
    return 0;

  double d[3] = {0.0, 0.0, 0.0}, depth;
  if (!newton_step(s, d, &depth))
    d[0] = d[1] = d[2] = 0.0;

  double r2 = 0.0;
  for (int a = 0; a < 3; a++) {
    const double t = (double)best[a] + d[a];
    r2 += t * t;
  }
  if (r2 > ball_cells * ball_cells)
    return 0;

  const int32_t sx = step_cells(d[0]);
  const int32_t sy = step_cells(d[1]);
  const int32_t sz = step_cells(d[2]);
  const uint32_t jx = (uint32_t)(((int64_t)mx + sx + n) % n);
  const uint32_t jy = (uint32_t)(((int64_t)my + sy + n) % n);
  const uint32_t jz = (uint32_t)(((int64_t)mz + sz + n) % n);
  const uint64_t flat = ((uint64_t)jx * n + jy) * n + jz;
  if (!sif_bitmask_get(below, flat))
    return 0;

  cand->flat_idx = flat;
  off->dx = (sif_real)(d[0] - sx);
  off->dy = (sif_real)(d[1] - sy);
  off->dz = (sif_real)(d[2] - sz);
  return 1;
}

/* The node offsets within `radius` cells of the origin, origin included. */
static ball_offset_t* ball_offsets(double radius, uint64_t* count) {
  const int32_t r = (int32_t)floor(radius);
  const uint64_t side = 2u * (uint64_t)r + 1u;
  ball_offset_t* ball = malloc(side * side * side * sizeof(*ball));
  if (!ball)
    return NULL;
  uint64_t k = 0;
  for (int32_t a = -r; a <= r; a++)
    for (int32_t b = -r; b <= r; b++)
      for (int32_t c = -r; c <= r; c++)
        if ((double)(a * a + b * b + c * c) <= radius * radius)
          ball[k++] = (ball_offset_t){{a, b, c}};
  *count = k;
  return ball;
}

/* First word of chunk c, clamped: with fewer words than chunks the tail
 * chunks are empty. */
static inline uint64_t chunk_start(int c, uint64_t chunk, uint64_t n_words) {
  const uint64_t w = (uint64_t)c * chunk;
  return w < n_words ? w : n_words;
}

/* Grows a buffer of `size`-byte items to hold `needed`, discarding what it
 * held: every caller rewrites it whole. */
static int buffer_reserve(const char* tag, void** items, uint64_t* capacity,
  uint64_t needed, size_t size) {
  if (needed <= *capacity)
    return SIF_OK;

  sif_free_aligned(*items);
  *items = NULL;
  *capacity = 0;

  const uint64_t new_capacity = (uint64_t)((double)needed * 1.2) + 1;
  *items = sif_malloc_aligned(new_capacity * size);
  if (!*items) {
    SIF_LOG_ERROR(tag, "failed to allocate %" PRIu64 " entries of %zu bytes",
      new_capacity, size);
    return SIF_ERR_ALLOC;
  }
  *capacity = new_capacity;
  return SIF_OK;
}

void sif__offset_buffer_free(sif_offset_buffer_t* buf) {
  if (!buf)
    return;
  sif_free_aligned(buf->items);
  buf->items = NULL;
  buf->count = 0;
  buf->capacity = 0;
}

int sif__finder_scan_refined(const char* tag, sif_grid_t* grid,
  const sif_bitmask_t* mask, sif_bitmask_t* below, sif_real threshold,
  int survey, int refine, int minima_only, sif_candidate_buffer_t* candidates,
  sif_offset_buffer_t* offsets, sif_refine_stats_t* stats, double ball_cells,
  int (*resmooth)(void*), void* resmooth_arg) {

  (void)survey;
  const uint32_t n = grid->n_cells;
  const uint64_t total_cells = grid->total_cells;
  const sif_real* f = grid->values;

  candidates->count = 0;
  offsets->count = 0;
  stats->n_minima = 0;
  stats->n_fallback = 0;

  /* The candidates, by the plain scan's predicate on the top-hat: a word at a
   * time, so no write needs to be atomic. Bits past the last cell stay
   * clear. */
  const uint64_t n_words = below->n_words;

#pragma omp parallel for schedule(static)
  for (uint64_t w = 0; w < n_words; w++) {
    const uint64_t first = w * 64;
    const uint64_t last = first + 64 < total_cells ? first + 64 : total_cells;
    uint64_t word = 0;
    for (uint64_t i = first; i < last; i++)
      word |= (uint64_t)(f[i] <= threshold) << (i - first);
    below->words[w] = word & ~mask->words[w];
  }

  /* Candidates and minima per chunk of words, both on the top-hat. */
  uint64_t cand_offsets[FINDER_SCAN_CHUNKS] = {0};
  uint64_t min_offsets[FINDER_SCAN_CHUNKS] = {0};
  const uint64_t chunk =
    (n_words + FINDER_SCAN_CHUNKS - 1) / FINDER_SCAN_CHUNKS;

  uint64_t n_below = 0;
#pragma omp parallel for schedule(static) reduction(+ : n_below)
  for (uint64_t w = 0; w < n_words; w++)
    n_below += SIF_POPCOUNT_U64(below->words[w]);

  if (n_below == 0)
    return SIF_OK;

#pragma omp parallel for schedule(static, 1)
  for (int c = 0; c < FINDER_SCAN_CHUNKS; c++) {
    const uint64_t w_end = chunk_start(c + 1, chunk, n_words);
    sif_real s[27];
    uint64_t idx[27];
    uint64_t n_cand = 0, n_min = 0;

    for (uint64_t w = chunk_start(c, chunk, n_words); w < w_end; w++) {
      for (uint64_t b = below->words[w]; b; b &= b - 1) {
        uint32_t ix, iy, iz;
        sif__unflatten_index(grid, w * 64 + SIF_CTZ_U64(b), &ix, &iy, &iz);
        load_stencil(f, n, ix, iy, iz, s, idx);
        n_min += is_minimum(s, idx);
        n_cand++;
      }
    }
    cand_offsets[c] = n_cand;
    min_offsets[c] = n_min;
  }

  /* Under minima_only the minima are the candidates, and each chunk writes
   * as many of one as of the other. */
  uint64_t n_minima = 0;
  n_below = 0;
  for (int c = 0; c < FINDER_SCAN_CHUNKS; c++) {
    const uint64_t nm = min_offsets[c];
    const uint64_t nc = minima_only ? nm : cand_offsets[c];
    cand_offsets[c] = n_below;
    min_offsets[c] = n_minima;
    n_below += nc;
    n_minima += nm;
  }

  /* The index rides in 32 bits next to the depth. Minima are a small
   * fraction of the candidates, and 2^32 of them is past any grid that fits
   * in memory -- but a wrapped index would point at another void's offset. */
  if (refine && n_minima >= UINT32_MAX) {
    SIF_LOG_ERROR(tag, "%" PRIu64 " minima: more than %u can be refined",
      n_minima, UINT32_MAX - 1);
    return SIF_ERR_RANGE;
  }

  int status = buffer_reserve(tag, (void**)&candidates->items,
    &candidates->capacity, n_below, sizeof(sif_candidate_t));
  if (status == SIF_OK && refine)
    status = buffer_reserve(tag, (void**)&offsets->items, &offsets->capacity,
      n_minima, sizeof(sif_offset_t));
  if (status != SIF_OK)
    return status;

  /* Every candidate at its node and its depth on the top-hat. A minimum to be
   * refined takes the next slot of its chunk's span, marked in `refined` until
   * the refinement says whether it moves, so where a slot lands never depends
   * on how its neighbours fared. */
  sif_candidate_t* cand = candidates->items;

#pragma omp parallel for schedule(static, 1)
  for (int c = 0; c < FINDER_SCAN_CHUNKS; c++) {
    const uint64_t w_end = chunk_start(c + 1, chunk, n_words);
    sif_real s[27];
    uint64_t idx[27];
    uint64_t k = cand_offsets[c];
    uint64_t slot = min_offsets[c];

    for (uint64_t w = chunk_start(c, chunk, n_words); w < w_end; w++) {
      for (uint64_t b = below->words[w]; b; b &= b - 1) {
        const uint64_t flat = w * 64 + SIF_CTZ_U64(b);
        uint32_t ix, iy, iz;
        sif__unflatten_index(grid, flat, &ix, &iy, &iz);
        load_stencil(f, n, ix, iy, iz, s, idx);
        const int minimum = is_minimum(s, idx);
        if (minima_only && !minimum)
          continue;
        cand[k].delta = s[13];
        cand[k].flat_idx = flat;
        cand[k].refined = (refine && minimum) ? (uint32_t)(slot + 1) : 0u;
        slot += minimum;
        k++;
      }
    }
  }

  /* Ordered on the top-hat at the nodes, before anything moves: refining
   * places the candidates and changes nothing about which they are or the
   * order they are tried in. */
  sif__finder_sort_candidates(
    cand, n_below, (sif_candidate_order_t)candidates->order);
  candidates->count = n_below;
  stats->n_minima = n_minima;
  if (!refine)
    return SIF_OK;
  offsets->count = n_minima;

  ball_offset_t* ball = NULL;
  uint64_t n_ball = 0;
  if (refine == SIF__FINDER_REFINE_MODE_GAUSSIAN) {
    if (resmooth) {
      status = resmooth(resmooth_arg);
      if (status != SIF_OK)
        return status;
      f = grid->values;
    }
    ball = ball_offsets(ball_cells, &n_ball);
    if (!ball) {
      SIF_LOG_ERROR(tag, "out of memory: search ball of %g cells", ball_cells);
      return SIF_ERR_ALLOC;
    }
  }

  sif_offset_t* off = offsets->items;
  uint64_t n_fallback = 0;

#pragma omp parallel for schedule(dynamic, 256) reduction(+ : n_fallback)
  for (uint64_t k = 0; k < n_below; k++) {
    if (!cand[k].refined)
      continue;
    sif_offset_t* o = &off[cand[k].refined - 1];
    uint32_t ix, iy, iz;
    sif__unflatten_index(grid, cand[k].flat_idx, &ix, &iy, &iz);
    int moved;
    if (refine == SIF__FINDER_REFINE_MODE_GAUSSIAN) {
      moved = refine_gaussian(f, below, n, ix, iy, iz, ball, n_ball,
        ball_cells, &cand[k], o);
    } else {
      sif_real s[27];
      uint64_t idx[27];
      load_stencil(f, n, ix, iy, iz, s, idx);
      moved = refine_newton(s, below, n, ix, iy, iz, &cand[k], o);
    }
    if (!moved) {
      cand[k].refined = 0;
      n_fallback++;
    }
  }

  free(ball);
  stats->n_fallback = n_fallback;
  return SIF_OK;
}

void sif__finder_log_radius(const char* tag, sif_real radius,
  const sif_finder_radius_stats_t* stats, uint64_t total_voids,
  double elapsed_s) {

  SIF_LOG_TRACE(
    tag, "initial candidates:        %7" PRIu64, stats->n_candidates);
  SIF_LOG_TRACE(
    tag, "already masked:            %7" PRIu64, stats->rejected_masked);
  SIF_LOG_TRACE(
    tag, "proxy overlap exclusions:  %7" PRIu64, stats->rejected_proxy);
  SIF_LOG_TRACE(
    tag, "exact overlap exclusions:  %7" PRIu64, stats->rejected_overlap);
  SIF_LOG_TRACE(
    tag, "rescaling failures:        %7" PRIu64, stats->rejected_rescale);
  SIF_LOG_TRACE(
    tag, "proxy re-check exclusions: %7" PRIu64, stats->rejected_proxy_recheck);
  SIF_LOG_TRACE(
    tag, "exact re-check exclusions: %7" PRIu64, stats->rejected_exact);
  if (stats->rejected_witness)
    SIF_LOG_TRACE(
      tag, "collision before rescaling:%7" PRIu64, stats->rejected_witness);
  if (stats->displaced)
    SIF_LOG_TRACE(
      tag, "smaller voids displaced:   %7" PRIu64, stats->displaced);

  SIF_LOG_INFO(tag,
    "r = %6.2f | candidates: %7" PRIu64 " | accepted: %7" PRIu64
    " | total voids: %7" PRIu64 " | time: %6.3fs",
    (double)radius, stats->n_candidates, stats->accepted, total_voids,
    elapsed_s);

  SIF_LOG_FLUSH();
}

/* --- 4. Geometry --- */

/*
 * Cheap rejection probe: samples the mask at the six axis poles of the shrunk
 * sphere. A hit means this candidate reaches into an accepted void, so it can
 * be dropped without the full pairwise test. It is a heuristic, not exact: it
 * can miss overlaps that do not touch a pole, which is why the exact mesh
 * check still runs on everything that survives.
 */
SIF_HOT_LOOP SIF_PURE_FUNCTION uint8_t sif__overlap_quick(
  const sif_bitmask_t* mask, uint32_t n_cells, uint32_t p2_mask, uint32_t ix,
  uint32_t iy, uint32_t iz, uint32_t r) {

  uint32_t x_nord = sif__wrap_pbc(ix + r, n_cells, p2_mask);
  if (sif_bitmask_get(mask, sif__flat_index(n_cells, x_nord, iy, iz)))
    return 1;

  uint32_t x_south = sif__wrap_pbc((int32_t)ix - r, n_cells, p2_mask);
  if (sif_bitmask_get(mask, sif__flat_index(n_cells, x_south, iy, iz)))
    return 1;

  uint32_t y_nord = sif__wrap_pbc(iy + r, n_cells, p2_mask);
  if (sif_bitmask_get(mask, sif__flat_index(n_cells, ix, y_nord, iz)))
    return 1;

  uint32_t y_south = sif__wrap_pbc((int32_t)iy - r, n_cells, p2_mask);
  if (sif_bitmask_get(mask, sif__flat_index(n_cells, ix, y_south, iz)))
    return 1;

  uint32_t z_nord = sif__wrap_pbc(iz + r, n_cells, p2_mask);
  if (sif_bitmask_get(mask, sif__flat_index(n_cells, ix, iy, z_nord)))
    return 1;

  uint32_t z_south = sif__wrap_pbc((int32_t)iz - r, n_cells, p2_mask);
  if (sif_bitmask_get(mask, sif__flat_index(n_cells, ix, iy, z_south)))
    return 1;

  return 0;
}

SIF_HOT_LOOP uint8_t sif__overlap_exact(const sif_catalogue_t* cat, sif_real cx,
  sif_real cy, sif_real cz, sif_real r, sif_real max_r, sif_real box_length,
  const sif_cell_linked_list_t* cll, uint32_t p2_mask,
  sif_real overlap_fraction, sif_real scale) {

  (void)p2_mask; /* the list has its own grid, see cll_mask below */

  const sif_real* cat_cx = SIF_ASSUME_ALIGNED(cat->cx);
  const sif_real* cat_cy = SIF_ASSUME_ALIGNED(cat->cy);
  const sif_real* cat_cz = SIF_ASSUME_ALIGNED(cat->cz);
  const sif_real* cat_r = SIF_ASSUME_ALIGNED(cat->radii);

  sif_real half_box = box_length * 0.5f;

  /* The furthest a colliding void can be: r + r_i - f * min(r, r_i) grows
   * with r_i, so it is largest at r_i = max_r. max_r + r * (1 - f), which
   * this used to be, is that only while r <= max_r -- and a rescaled radius
   * is often past every one accepted so far. At f = 1 a candidate of 60 then
   * missed a void of 10 centred 55 inside it. */
  sif_real search_rad =
    scale * (r + max_r - overlap_fraction * (r < max_r ? r : max_r));

  int32_t ix_min =
    (int32_t)SIF_REAL_FLOOR((cx - search_rad) * cll->inv_cell_length);
  int32_t ix_max =
    (int32_t)SIF_REAL_FLOOR((cx + search_rad) * cll->inv_cell_length);
  int32_t iy_min =
    (int32_t)SIF_REAL_FLOOR((cy - search_rad) * cll->inv_cell_length);
  int32_t iy_max =
    (int32_t)SIF_REAL_FLOOR((cy + search_rad) * cll->inv_cell_length);
  int32_t iz_min =
    (int32_t)SIF_REAL_FLOOR((cz - search_rad) * cll->inv_cell_length);
  int32_t iz_max =
    (int32_t)SIF_REAL_FLOOR((cz + search_rad) * cll->inv_cell_length);

  const int32_t n_cells = (int32_t)cll->n_cells;

  /* The CLL has its OWN grid (coarse_n cells), which is different from the
   * main grid, so it needs a mask derived from its own size. */
  uint32_t cll_mask = 0;
  if (n_cells > 0 && (n_cells & (n_cells - 1)) == 0)
    cll_mask = (uint32_t)n_cells - 1;

  uint8_t is_interior =
    (cx - search_rad >= 0.0f) && (cx + search_rad < box_length) &&
    (cy - search_rad >= 0.0f) && (cy + search_rad < box_length) &&
    (cz - search_rad >= 0.0f) && (cz + search_rad < box_length);

  for (int32_t ix = ix_min; ix <= ix_max; ix++) {
    int32_t wrap_x = sif__wrap_pbc(ix, n_cells, cll_mask);
    for (int32_t iy = iy_min; iy <= iy_max; iy++) {
      int32_t wrap_y = sif__wrap_pbc(iy, n_cells, cll_mask);
      for (int32_t iz = iz_min; iz <= iz_max; iz++) {
        int32_t wrap_z = sif__wrap_pbc(iz, n_cells, cll_mask);

        uint32_t c_flat =
          wrap_x * n_cells * n_cells + wrap_y * n_cells + wrap_z;
        int32_t curr = cll->head[c_flat];

        if (is_interior) {
          while (curr != -1) {
            /* Shrink the collision radius by the smaller of the two, so
             * overlap_fraction means "fraction of the smaller void". */
            sif_real min_r = (r < cat_r[curr]) ? r : cat_r[curr];
            sif_real r_tot =
              scale * (r + cat_r[curr] - overlap_fraction * min_r);

            sif_real r2 = r_tot * r_tot;
            sif_real dx = cx - cat_cx[curr];
            sif_real dy = cy - cat_cy[curr];
            sif_real dz = cz - cat_cz[curr];
            if (dx * dx + dy * dy + dz * dz < r2)
              return 1;
            curr = cll->next[curr];
          }
        } else {
          while (curr != -1) {
            sif_real min_r = (r < cat_r[curr]) ? r : cat_r[curr];
            sif_real r_tot =
              scale * (r + cat_r[curr] - overlap_fraction * min_r);
            sif_real r_tot2 = r_tot * r_tot;

            sif_real dx = SIF_REAL_ABS(cx - cat_cx[curr]);
            dx = (dx > half_box) ? box_length - dx : dx;
            sif_real dx2 = dx * dx;
            if (dx2 >= r_tot2) {
              curr = cll->next[curr];
              continue;
            }

            sif_real dy = SIF_REAL_ABS(cy - cat_cy[curr]);
            dy = (dy > half_box) ? box_length - dy : dy;
            sif_real dy2 = dy * dy;
            if (dx2 + dy2 >= r_tot2) {
              curr = cll->next[curr];
              continue;
            }

            sif_real dz = SIF_REAL_ABS(cz - cat_cz[curr]);
            dz = (dz > half_box) ? box_length - dz : dz;
            if (dx2 + dy2 + dz * dz < r_tot2)
              return 1;

            curr = cll->next[curr];
          }
        }
      }
    }
  }
  return 0;
}

/* --- 5. Marking --- */

/* Sets, or clears, every cell whose centre lies inside the sphere. */
static SIF_ALWAYS_INLINE void paint_sphere(sif_bitmask_t* mask, sif_real cx,
  sif_real cy, sif_real cz, sif_real r_true, uint32_t n_cells, uint32_t p2_mask,
  sif_real cell_length, const int set) {

  const sif_real r2 = r_true * r_true;
  const sif_real inv_cell_length = 1.0f / cell_length;
  const sif_real box_length = (sif_real)n_cells * cell_length;
  const sif_real half_box = box_length * 0.5f;

  const int32_t cell_radius = (int32_t)(r_true * inv_cell_length) + 1;
  const int32_t centre_ix = (int32_t)(cx * inv_cell_length);
  const int32_t centre_iy = (int32_t)(cy * inv_cell_length);
  const int32_t centre_iz = (int32_t)(cz * inv_cell_length);

  const int32_t span = 2 * cell_radius + 1;

  /* Threads write bits that share 64-bit words, so the atomic setter is
   * mandatory here. Setting a bit is idempotent, so the result does not depend
   * on the schedule. */
#pragma omp parallel for schedule(static) if (span > 24)
  for (int32_t dx = -cell_radius; dx <= cell_radius; dx++) {
    const int32_t global_x = centre_ix + dx;
    const sif_real px = (sif_real)global_x * cell_length;
    sif_real dist_x = SIF_REAL_ABS(px - cx);
    dist_x = (dist_x > half_box) ? box_length - dist_x : dist_x;
    const sif_real dx2 = dist_x * dist_x;

    if (dx2 > r2)
      continue;

    const uint32_t wrap_x = sif__wrap_pbc(global_x, n_cells, p2_mask);

    for (int32_t dy = -cell_radius; dy <= cell_radius; dy++) {
      const int32_t global_y = centre_iy + dy;
      const sif_real py = (sif_real)global_y * cell_length;
      sif_real dist_y = SIF_REAL_ABS(py - cy);
      dist_y = (dist_y > half_box) ? box_length - dist_y : dist_y;
      const sif_real dxy2 = dx2 + dist_y * dist_y;

      if (dxy2 > r2)
        continue;

      const uint32_t wrap_y = sif__wrap_pbc(global_y, n_cells, p2_mask);

      for (int32_t dz = -cell_radius; dz <= cell_radius; dz++) {
        const int32_t global_z = centre_iz + dz;
        const sif_real pz = (sif_real)global_z * cell_length;
        sif_real dist_z = SIF_REAL_ABS(pz - cz);
        dist_z = (dist_z > half_box) ? box_length - dist_z : dist_z;

        if (dxy2 + dist_z * dist_z <= r2) {
          const uint32_t wrap_z = sif__wrap_pbc(global_z, n_cells, p2_mask);
          const uint64_t cell =
            sif__flat_index(n_cells, wrap_x, wrap_y, wrap_z);
          if (set)
            sif_bitmask_set_atomic(mask, cell);
          else
            sif_bitmask_unset_atomic(mask, cell);
        }
      }
    }
  }
}

SIF_HOT_LOOP void sif__mark_sphere(sif_bitmask_t* mask, sif_real cx,
  sif_real cy, sif_real cz, sif_real r_true, uint32_t n_cells, uint32_t p2_mask,
  sif_real cell_length) {
  paint_sphere(mask, cx, cy, cz, r_true, n_cells, p2_mask, cell_length, 1);
}

SIF_HOT_LOOP void sif__clear_sphere(sif_bitmask_t* mask, sif_real cx,
  sif_real cy, sif_real cz, sif_real r_true, uint32_t n_cells, uint32_t p2_mask,
  sif_real cell_length) {
  paint_sphere(mask, cx, cy, cz, r_true, n_cells, p2_mask, cell_length, 0);
}
