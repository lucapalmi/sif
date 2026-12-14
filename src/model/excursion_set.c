/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Excursion-set first crossing: the Sheth & van de Weygaert multiplicity
 * function, the Sheth-Mo-Tormen barrier, and the Monte Carlo first crossing of
 * a moving barrier by a correlated random walk.
 */

#include "sif/model/excursion_set.h"

#include "model/ep_internal.h"
#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "sif/utils/random.h"
#include "core/threads_internal.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>

#define TAG "model.ep"

/* Relative jitter added to the diagonal before factorising, so a marginally
 * rank-deficient radius grid does not fail on its last pivot. Far below the
 * precision at which the covariance is meaningful. */
#define EP_JITTER 1e-12

static inline uint64_t roundup(uint64_t v, uint64_t m) {
  return (v + m - 1) / m * m;
}

/* --- The factor --- */

int sif__ep_factor_init(sif_ep_factor_t* f, uint32_t n) {

  f->n = n;
  f->chol = NULL;
  f->n_packed = 0;

  f->row_offset = sif_malloc_aligned(((size_t)n + 1) * sizeof(uint64_t));
  if (!f->row_offset) {
    SIF_LOG_ERROR(TAG, "failed to allocate the factor row offsets");
    return SIF_ERR_ALLOC;
  }

  uint64_t at = 0;
  for (uint32_t j = 0; j < n; j++) {
    f->row_offset[j] = at;
    at += roundup((uint64_t)j + 1, SIF__EP_ROW_PAD);
  }
  f->row_offset[n] = at;
  f->n_packed = at;

  /* Zeroed, not merely allocated: the sweep below writes only as far as each
   * row's diagonal and leaves the padding for this to have cleared. */
  f->chol = sif_calloc_aligned((size_t)at, sizeof(double));
  if (!f->chol) {
    SIF_LOG_ERROR(TAG, "failed to allocate a %llu-entry Cholesky factor",
      (unsigned long long)at);
    return SIF_ERR_ALLOC;
  }

  return SIF_OK;
}

void sif__ep_factor_free(sif_ep_factor_t* f) {
  if (!f)
    return;
  sif_free_aligned(f->chol);
  sif_free_aligned(f->row_offset);
  f->chol = NULL;
  f->row_offset = NULL;
  f->n = 0;
  f->n_packed = 0;
}

static inline double dot(const double* a, const double* b, uint32_t len) {
  double s = 0.0;
  for (uint32_t m = 0; m < len; m++)
    s += a[m] * b[m];
  return s;
}

/* The nearest-neighbour correlation is the number that predicts a failed
 * pivot, so the diagnostic reports it. */
static void report_pivot_failure(const double* cov, const sif_real* radii,
  uint32_t n, uint32_t a, double piv) {

  double worst = 0.0;
  if (a > 0) {
    const double c =
      sif__ep_cov_get(cov, a, a - 1) /
      sqrt(sif__ep_cov_get(cov, a, a) * sif__ep_cov_get(cov, a - 1, a - 1));
    if (fabs(c) > worst)
      worst = fabs(c);
  }
  if (a + 1 < n) {
    const double c =
      sif__ep_cov_get(cov, a + 1, a) /
      sqrt(sif__ep_cov_get(cov, a, a) * sif__ep_cov_get(cov, a + 1, a + 1));
    if (fabs(c) > worst)
      worst = fabs(c);
  }

  if (worst > 1.0) {
    SIF_LOG_ERROR(TAG,
      "the covariance is not positive definite: pivot %g at radius %g (index "
      "%u of %u), whose nearest-neighbour correlation is %.6f. A correlation "
      "above one violates Cauchy-Schwarz, so this matrix is not a covariance "
      "at all; check how it was built",
      piv, (double)radii[a], a, n, worst);
  } else {
    SIF_LOG_ERROR(TAG,
      "the covariance is not positive definite: pivot %g at radius %g (index "
      "%u of %u), whose nearest-neighbour correlation is %.9f. A correlation "
      "this close to one means the radii are sampled more finely than the "
      "covariance can be separated in double precision; use a coarser grid",
      piv, (double)radii[a], a, n, worst);
  }
}

int sif__ep_cholesky(
  sif_ep_factor_t* f, const double* cov, const sif_real* radii, uint32_t n) {

  /* Walk index j is ascending index n - 1 - j, so the walk starts at the
   * largest radius, where sigma is smallest. */
  double trace = 0.0;
  for (uint32_t i = 0; i < n; i++)
    trace += sif__ep_cov_get(cov, i, i);
  const double jitter = EP_JITTER * trace / (double)n;

  for (uint32_t j = 0; j < n; j++) {
    double* Lj = f->chol + f->row_offset[j];
    const uint32_t aj = n - 1 - j;

    for (uint32_t m = 0; m < j; m++) {
      const double* Lm = f->chol + f->row_offset[m];
      const double s = sif__ep_cov_get(cov, aj, n - 1 - m);
      Lj[m] = (s - dot(Lj, Lm, m)) / Lm[m];
    }

    const double piv = sif__ep_cov_get(cov, aj, aj) + jitter - dot(Lj, Lj, j);

    /* A sign check before the sqrt, not an isnan/isinf test after it: the
     * release build carries -ffast-math, under which the compiler may fold
     * those predicates to a constant. */
    if (!(piv > 0.0)) {
      report_pivot_failure(cov, radii, n, aj, piv);
      return SIF_ERR_RANGE;
    }

    Lj[j] = sqrt(piv);
    /* Lj[j+1 ..] is left at the zero the allocation put there. */
  }

  return SIF_OK;
}

/* --- Validation --- */

static int validate(const sif_real* radii, uint32_t n_radii, const double* cov,
  const sif_real* barrier, const sif_real* collapse, uint64_t n_paths) {

  if (!radii || !cov || !barrier) {
    SIF_LOG_ERROR(TAG, "radii, cov and barrier are all required");
    return SIF_ERR_INVALID;
  }

  if (n_radii < 2) {
    SIF_LOG_ERROR(TAG,
      "%u radii; a first-crossing walk needs at least two scales to step "
      "between",
      n_radii);
    return SIF_ERR_INVALID;
  }

  if (n_radii > SIF_COV_MAX_RADII) {
    SIF_LOG_ERROR(
      TAG, "%u radii exceeds the maximum of %d", n_radii, SIF_COV_MAX_RADII);
    return SIF_ERR_INVALID;
  }

  if (n_paths == 0) {
    SIF_LOG_ERROR(TAG, "n_paths is zero; there is nothing to sample");
    return SIF_ERR_INVALID;
  }

  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] > 0.0f)) {
      SIF_LOG_ERROR(
        TAG, "radius %u is %g, must be strictly positive", i, (double)radii[i]);
      return SIF_ERR_INVALID;
    }
    if (i > 0 && !(radii[i] > radii[i - 1])) {
      SIF_LOG_ERROR(TAG,
        "radii are not strictly increasing at index %u (%g after %g); the walk "
        "runs from the largest scale down, but the public order is ascending "
        "like every other entry point",
        i, (double)radii[i], (double)radii[i - 1]);
      return SIF_ERR_INVALID;
    }
    if (!(sif__ep_cov_get(cov, i, i) > 0.0)) {
      SIF_LOG_ERROR(TAG,
        "the covariance diagonal at radius %u (%g) is %g, must be strictly "
        "positive",
        i, (double)radii[i], sif__ep_cov_get(cov, i, i));
      return SIF_ERR_INVALID;
    }
    if (!isfinite((double)barrier[i])) {
      SIF_LOG_ERROR(TAG, "the barrier at radius %u (%g) is not finite", i,
        (double)radii[i]);
      return SIF_ERR_INVALID;
    }
    /* A magnitude, like delta_c itself: the walk is -delta, so collapse is
     * -delta <= -collapse. Zero or below would put half the walks in a cloud
     * on their first step. */
    if (collapse && !(collapse[i] > 0.0f && isfinite((double)collapse[i]))) {
      SIF_LOG_ERROR(TAG,
        "collapse barrier at radius %u (%g): %g (expected positive and "
        "finite)",
        i, (double)radii[i], (double)collapse[i]);
      return SIF_ERR_INVALID;
    }
  }

  /* Positive semi-definiteness is left to the factorisation, which reports
   * the offending scale. */

  return SIF_OK;
}

/* --- The Sheth & van de Weygaert multiplicity function --- */

/* Below this the mode series is replaced by its analytic small-x limit; above
 * it the series converges. Jennings, Li & Hu (2013) eq. (8). */
#define SVDW_X_SWITCH 0.276

/* The Gaussian factor kills the series long before this; the cap only stops a
 * pathological D from spinning. */
#define SVDW_MAX_TERMS 64

static double f_ln_sigma(double sigma, double abs_dv, double dcal) {
  /* D = |delta_v| / (delta_c + |delta_v|), x = (D / |delta_v|) sigma. */
  const double x = dcal / abs_dv * sigma;

  if (x <= SVDW_X_SWITCH) {
    /* The series does not converge as x -> 0: sum_j j sin(j pi D) diverges,
     * so the limit has to come from the analytic form. */
    return sqrt(2.0 / SIF_PI) * (abs_dv / sigma) *
           exp(-0.5 * abs_dv * abs_dv / (sigma * sigma));
  }

  double sum = 0.0;
  for (int j = 1; j <= SVDW_MAX_TERMS; j++) {
    const double jpx = j * SIF_PI * x;
    const double term =
      exp(-0.5 * jpx * jpx) * j * SIF_PI * x * x * sin(j * SIF_PI * dcal);

    sum += term;

    /* The envelope is monotonic past the first term, so once it is negligible
     * everything after it is too, regardless of the sine. */
    if (j > 1 && fabs(exp(-0.5 * jpx * jpx) * j * SIF_PI * x * x) < 1e-16)
      break;
  }

  return 2.0 * sum;
}

sif_real* sif_svdw_multiplicity_function(
  const sif_real* sigma, uint32_t n, sif_real delta_v, sif_real delta_c) {

  if (!sigma || n == 0) {
    SIF_LOG_ERROR(TAG, "invalid arguments to multiplicity_function_svdw");
    return NULL;
  }

  if (!(delta_v < 0.0f)) {
    SIF_LOG_ERROR(
      TAG, "delta_v is %g, must be strictly negative", (double)delta_v);
    return NULL;
  }

  if (!(delta_c > 0.0f)) {
    SIF_LOG_ERROR(
      TAG, "delta_c is %g, must be strictly positive", (double)delta_c);
    return NULL;
  }

  const double abs_dv = fabs((double)delta_v);
  const double dcal = abs_dv / ((double)delta_c + abs_dv);

  if (dcal >= 0.75) {
    SIF_LOG_WARNING(TAG,
      "D = %g exceeds the 3/4 the reference validates; the series is summed to "
      "convergence but the underlying approximation is outside its tested "
      "range",
      dcal);
  }

  sif_real* out = sif_calloc_aligned((size_t)n, sizeof(sif_real));
  if (!out) {
    SIF_LOG_ERROR(TAG, "failed to allocate the multiplicity array");
    return NULL;
  }

  uint32_t n_bad = 0;

#pragma omp parallel for SIF_OMP_TEAM schedule(static) reduction(+ : n_bad)
  for (uint32_t i = 0; i < n; i++) {
    if (!(sigma[i] > 0.0f)) {
      n_bad++;
      continue;
    }
    const double f = f_ln_sigma((double)sigma[i], abs_dv, dcal);
    out[i] = (sif_real)(f > 0.0 ? f : 0.0);
  }

  if (n_bad > 0) {
    SIF_LOG_WARNING(TAG,
      "%u of %u sigma values were not positive and were reported as zero",
      n_bad, n);
  }

  return out;
}

/* --- The Sheth-Mo-Tormen moving barrier --- */

sif_real* sif_ep_barrier_smt(const sif_real* sigma, uint32_t n, sif_real alpha,
  sif_real beta, sif_real gamma) {

  if (!sigma || n == 0) {
    SIF_LOG_ERROR(TAG, "no sigma values to build a barrier over");
    return NULL;
  }

  if (!(alpha > 0.0f)) {
    SIF_LOG_ERROR(TAG, "alpha is %g, must be strictly positive", (double)alpha);
    return NULL;
  }

  /* Strictly positive: (beta/sigma)^gamma is not real for a negative base at
   * the fractional gamma this barrier is always calibrated with. */
  if (!(beta > 0.0f)) {
    SIF_LOG_ERROR(TAG, "beta is %g, must be strictly positive", (double)beta);
    return NULL;
  }

  sif_real* out = sif_calloc_aligned((size_t)n, sizeof(sif_real));
  if (!out) {
    SIF_LOG_ERROR(TAG, "failed to allocate the barrier array");
    return NULL;
  }

  const double a = (double)alpha;
  const double b = (double)beta;
  const double g = (double)gamma;

  uint32_t n_bad = 0;

  for (uint32_t i = 0; i < n; i++) {
    if (!(sigma[i] > 0.0f)) {
      n_bad++;
      continue;
    }
    out[i] = (sif_real)(a * (1.0 + pow(b / (double)sigma[i], g)));
  }

  if (n_bad > 0) {
    SIF_LOG_WARNING(TAG,
      "%u of %u sigma values were not positive; their barriers are zero, which "
      "any walk crosses immediately",
      n_bad, n);
  }

  return out;
}

/* --- The walk --- */

/*
 * Per-path seeding, following fft_seed_mode in src/math/fft.c. Hashing the
 * path index into the seed, rather than drawing from a per-thread stream,
 * makes the counts a pure function of (seed, n_paths).
 */
static inline void ep_seed_path(
  sif_prng_state_t* prng, uint64_t seed, uint64_t p) {

  uint64_t z = seed + p * 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  sif_prng_init(prng, z ^ (z >> 31));
}

uint64_t* sif_ep_first_crossing_counts(const sif_real* radii, uint32_t n_radii,
  const double* cov, const sif_real* barrier, const sif_real* collapse,
  uint64_t n_paths, uint64_t seed, uint64_t* collapse_counts, sif_option opt) {

  (void)opt; /* reserved */

  if (validate(radii, n_radii, cov, barrier, collapse, n_paths) != SIF_OK)
    return NULL;

  const uint32_t n = n_radii;

  sif_ep_factor_t f;
  if (sif__ep_factor_init(&f, n) != SIF_OK) {
    sif__ep_factor_free(&f);
    return NULL;
  }
  if (sif__ep_cholesky(&f, cov, radii, n) != SIF_OK) {
    sif__ep_factor_free(&f);
    return NULL;
  }

  /* Reversed into walk order once, and promoted: they are compared against a
   * double accumulator. Collapse is stored as the level -delta_c the walk of
   * -delta falls to. */
  double* barrier_walk = sif_malloc_aligned((size_t)n * sizeof(double));
  double* collapse_walk = sif_malloc_aligned((size_t)n * sizeof(double));
  uint64_t* total = sif_calloc_aligned((size_t)n, sizeof(uint64_t));
  uint64_t* total_c = sif_calloc_aligned((size_t)n, sizeof(uint64_t));

  if (!barrier_walk || !collapse_walk || !total || !total_c) {
    SIF_LOG_ERROR(TAG, "failed to allocate the walk buffers");
    sif_free_aligned(barrier_walk);
    sif_free_aligned(collapse_walk);
    sif_free_aligned(total);
    sif_free_aligned(total_c);
    sif__ep_factor_free(&f);
    return NULL;
  }

  /* Without a collapse barrier the level is -DBL_MAX, which no walk reaches,
   * so one loop serves both. Not -INFINITY: the release build carries
   * -ffast-math, under which the compiler may assume no infinity appears. */
  for (uint32_t j = 0; j < n; j++) {
    barrier_walk[j] = (double)barrier[n - 1 - j];
    collapse_walk[j] = collapse ? -(double)collapse[n - 1 - j] : -DBL_MAX;
  }

  /* The last row is the longest, and the dot product runs to its padded end. */
  const uint64_t xi_len = roundup((uint64_t)n, SIF__EP_ROW_PAD);

  int alloc_failed = 0;

#pragma omp parallel SIF_OMP_TEAM
  {
    /* Per-thread histogram. The critical section below runs once per thread,
     * not once per path -- do not "fix" it into an atomic in the inner loop. */
    uint64_t* local = calloc((size_t)n, sizeof(uint64_t));
    uint64_t* local_c = calloc((size_t)n, sizeof(uint64_t));
    double* xi = sif_calloc_aligned((size_t)xi_len, sizeof(double));

    if (!local || !local_c || !xi) {
#pragma omp atomic write
      alloc_failed = 1;
    }

    double spare = 0.0;
    int has_spare = 0;

    /* Paths are i.i.d., so equal blocks balance in expectation; static,
     * guided and chunked dynamic measured within a couple of percent of each
     * other. Safe to change at all only because each path seeds itself. */
#pragma omp for schedule(static)
    for (uint64_t p = 0; p < n_paths; p++) {

      /* A thread that failed to allocate still has to reach the worksharing
       * construct, so it enters the loop and declines the body. */
      if (!local || !local_c || !xi)
        continue;

      sif_prng_state_t prng;
      ep_seed_path(&prng, seed, p);

      /* Discarded rather than carried across paths, which would couple them
       * and break the per-path reproducibility. */
      has_spare = 0;

      for (uint32_t j = 0; j < n; j++) {

        /* Lazily drawn: a path crossing at step 5 of 100 pays for six
         * normals, not a hundred. */
        if (has_spare) {
          xi[j] = spare;
          has_spare = 0;
        } else {
          double z0, z1;
          sif_prng_next_gaussian_pair(&prng, &z0, &z1);
          xi[j] = z0;
          spare = z1;
          has_spare = 1;
        }

        const double* Lj = f.chol + f.row_offset[j];
        const uint64_t len = f.row_offset[j + 1] - f.row_offset[j];

        /* Runs past the diagonal to the padded end of the row. Those lanes
         * of the factor are zero, so they contribute nothing regardless of
         * what the previous path left in xi beyond step j. */
        double d = 0.0;
        for (uint64_t m = 0; m < len; m++)
          d += Lj[m] * xi[m];

        if (d >= barrier_walk[j]) {
          local[j]++;
          break;
        }
        /* Void-in-cloud: a walk inside a collapsing region at a larger scale
         * is not a void at any smaller one, whatever it does later. The two
         * tests cannot both hold, so their order is immaterial. */
        if (d <= collapse_walk[j]) {
          local_c[j]++;
          break;
        }
      }
    }

    if (local && local_c) {
#pragma omp critical
      {
        for (uint32_t j = 0; j < n; j++) {
          total[j] += local[j];
          total_c[j] += local_c[j];
        }
      }
    }

    free(local);
    free(local_c);
    sif_free_aligned(xi);
  }

  sif_free_aligned(barrier_walk);
  sif_free_aligned(collapse_walk);
  sif__ep_factor_free(&f);

  if (alloc_failed) {
    SIF_LOG_ERROR(TAG, "a worker failed to allocate its walk buffers");
    sif_free_aligned(total);
    sif_free_aligned(total_c);
    return NULL;
  }

  /* Back to the caller's ascending order. */
  for (uint32_t j = 0; j < n; j++) {
    if (collapse_counts)
      collapse_counts[j] = total_c[n - 1 - j];
  }
  for (uint32_t j = 0; j < n / 2; j++) {
    const uint64_t t = total[j];
    total[j] = total[n - 1 - j];
    total[n - 1 - j] = t;
  }

  sif_free_aligned(total_c);
  return total;
}

/* --- Every count from one set of walks --- */

/* Which of the six counts a walk has settled. Step 2h sees only the even walk
 * steps; the void-in-cloud pair is settled by whichever barrier comes first,
 * the single pair by the void barrier alone. */
enum {
  JOINT_SINGLE = 1u << 0,
  JOINT_SINGLE_2H = 1u << 1,
  JOINT_VIC = 1u << 2,
  JOINT_VIC_2H = 1u << 3,
  JOINT_ALL = (1u << 4) - 1
};

int sif_ep_first_crossing_joint_counts(const sif_real* radii, uint32_t n_radii,
  const double* cov, const sif_real* barrier, const sif_real* collapse,
  uint64_t n_paths, uint64_t seed, uint64_t* out, sif_option opt) {

  (void)opt; /* reserved */

  if (!out) {
    SIF_LOG_ERROR(
      TAG, "out is required (%d x n_radii counts)", SIF_EP_JOINT_ROWS);
    return SIF_ERR_INVALID;
  }

  int rc = validate(radii, n_radii, cov, barrier, collapse, n_paths);
  if (rc != SIF_OK)
    return rc;

  const uint32_t n = n_radii;
  const size_t n_out = (size_t)SIF_EP_JOINT_ROWS * n;

  sif_ep_factor_t f;
  rc = sif__ep_factor_init(&f, n);
  if (rc == SIF_OK)
    rc = sif__ep_cholesky(&f, cov, radii, n);
  if (rc != SIF_OK) {
    sif__ep_factor_free(&f);
    return rc;
  }

  double* barrier_walk = sif_malloc_aligned((size_t)n * sizeof(double));
  double* collapse_walk = sif_malloc_aligned((size_t)n * sizeof(double));
  uint64_t* total = sif_calloc_aligned(n_out, sizeof(uint64_t));

  if (!barrier_walk || !collapse_walk || !total) {
    SIF_LOG_ERROR(TAG, "failed to allocate the walk buffers");
    sif_free_aligned(barrier_walk);
    sif_free_aligned(collapse_walk);
    sif_free_aligned(total);
    sif__ep_factor_free(&f);
    return SIF_ERR_ALLOC;
  }

  for (uint32_t j = 0; j < n; j++) {
    barrier_walk[j] = (double)barrier[n - 1 - j];
    collapse_walk[j] = collapse ? -(double)collapse[n - 1 - j] : -DBL_MAX;
  }

  const uint64_t xi_len = roundup((uint64_t)n, SIF__EP_ROW_PAD);

  int alloc_failed = 0;

#pragma omp parallel SIF_OMP_TEAM
  {
    /* Rows in walk order: local[row * n + j]. */
    uint64_t* local = calloc(n_out, sizeof(uint64_t));
    double* xi = sif_calloc_aligned((size_t)xi_len, sizeof(double));

    if (!local || !xi) {
#pragma omp atomic write
      alloc_failed = 1;
    }

    uint64_t* l_single = local;
    uint64_t* l_single_2h =
      local ? local + (size_t)SIF_EP_JOINT_SINGLE_2H * n : NULL;
    uint64_t* l_vic = local ? local + (size_t)SIF_EP_JOINT_VIC * n : NULL;
    uint64_t* l_vic_2h = local ? local + (size_t)SIF_EP_JOINT_VIC_2H * n : NULL;
    uint64_t* l_cloud = local ? local + (size_t)SIF_EP_JOINT_CLOUD * n : NULL;
    uint64_t* l_cloud_2h =
      local ? local + (size_t)SIF_EP_JOINT_CLOUD_2H * n : NULL;

    double spare = 0.0;
    int has_spare = 0;

#pragma omp for schedule(static)
    for (uint64_t p = 0; p < n_paths; p++) {

      if (!local || !xi)
        continue;

      sif_prng_state_t prng;
      ep_seed_path(&prng, seed, p);
      has_spare = 0;

      /* The draws are those of sif_ep_first_crossing_counts step for step, so
       * the full-lattice rows reproduce its counts exactly for the same seed;
       * the walk only runs on for as long as a count is still open. */
      unsigned done = 0;

      for (uint32_t j = 0; j < n; j++) {

        if (has_spare) {
          xi[j] = spare;
          has_spare = 0;
        } else {
          double z0, z1;
          sif_prng_next_gaussian_pair(&prng, &z0, &z1);
          xi[j] = z0;
          spare = z1;
          has_spare = 1;
        }

        const double* Lj = f.chol + f.row_offset[j];
        const uint64_t len = f.row_offset[j + 1] - f.row_offset[j];

        double d = 0.0;
        for (uint64_t m = 0; m < len; m++)
          d += Lj[m] * xi[m];

        const int up = d >= barrier_walk[j];
        const int down = d <= collapse_walk[j];

        if (!(done & JOINT_SINGLE) && up) {
          l_single[j]++;
          done |= JOINT_SINGLE;
        }
        if (!(done & JOINT_VIC) && (up || down)) {
          if (up)
            l_vic[j]++;
          else
            l_cloud[j]++;
          done |= JOINT_VIC;
        }

        /* The sub-lattice of every second step, starting at the first: what a
         * walk on radii n-1, n-3, ... alone would see. */
        if (!(j & 1u)) {
          if (!(done & JOINT_SINGLE_2H) && up) {
            l_single_2h[j]++;
            done |= JOINT_SINGLE_2H;
          }
          if (!(done & JOINT_VIC_2H) && (up || down)) {
            if (up)
              l_vic_2h[j]++;
            else
              l_cloud_2h[j]++;
            done |= JOINT_VIC_2H;
          }
        }

        if (done == JOINT_ALL)
          break;
      }
    }

    if (local) {
#pragma omp critical
      {
        for (size_t k = 0; k < n_out; k++)
          total[k] += local[k];
      }
    }

    free(local);
    sif_free_aligned(xi);
  }

  sif_free_aligned(barrier_walk);
  sif_free_aligned(collapse_walk);
  sif__ep_factor_free(&f);

  if (alloc_failed) {
    SIF_LOG_ERROR(TAG, "a worker failed to allocate its walk buffers");
    sif_free_aligned(total);
    return SIF_ERR_ALLOC;
  }

  /* Back to the caller's ascending order, row by row. */
  for (uint32_t r = 0; r < SIF_EP_JOINT_ROWS; r++) {
    const uint64_t* src = total + (size_t)r * n;
    uint64_t* dst = out + (size_t)r * n;
    for (uint32_t j = 0; j < n; j++)
      dst[j] = src[n - 1 - j];
  }

  sif_free_aligned(total);
  return SIF_OK;
}

/* --- The multiplicity function --- */

sif_real* sif_ep_multiplicity_function(const sif_real* radii, uint32_t n_radii,
  const double* cov, const sif_real* barrier, const sif_real* collapse,
  uint64_t n_paths, uint64_t seed, uint64_t* counts_out, sif_option opt) {

  uint64_t* counts = sif_ep_first_crossing_counts(
    radii, n_radii, cov, barrier, collapse, n_paths, seed, NULL, opt);
  if (!counts)
    return NULL;

  if (counts_out) {
    for (uint32_t i = 0; i < n_radii; i++)
      counts_out[i] = counts[i];
  }

  const uint32_t n_bins = n_radii - 1;

  sif_real* f = sif_calloc_aligned((size_t)n_bins, sizeof(sif_real));
  if (!f) {
    SIF_LOG_ERROR(TAG, "failed to allocate the multiplicity array");
    sif_free_aligned(counts);
    return NULL;
  }

  uint64_t crossed = 0;
  for (uint32_t i = 0; i < n_radii; i++)
    crossed += counts[i];

  for (uint32_t i = 0; i < n_bins; i++) {
    const double dr = (double)radii[i + 1] - (double)radii[i];
    f[i] = (sif_real)((double)counts[i] / ((double)n_paths * dr));
  }

  if (crossed == 0) {
    SIF_LOG_WARNING(TAG,
      "no path crossed the barrier at any radius, so the multiplicity is "
      "identically zero; the barrier is far above the field or the covariance "
      "is far below it");
  } else {
    /* Crossings at the largest radius happen on the walk's first step, before
     * there is a bin to put them in. A large share of them means the radius
     * grid does not reach far enough out. */
    const uint64_t dropped = counts[n_radii - 1];
    if ((double)dropped > 0.01 * (double)crossed) {
      SIF_LOG_WARNING(TAG,
        "%llu of %llu crossings (%.1f%%) happened on the walk's first step, at "
        "the largest radius %g, and fall outside every bin; extend the radius "
        "grid upward",
        (unsigned long long)dropped, (unsigned long long)crossed,
        100.0 * (double)dropped / (double)crossed, (double)radii[n_radii - 1]);
    }
  }

  sif_free_aligned(counts);
  return f;
}

#undef TAG
