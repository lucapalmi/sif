/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Excursion-set first crossing: the covariance across smoothing scales, the
 * correlated random walk it induces, and the multiplicity function built from
 * them.
 *
 * The walk takes its covariance as an input, which is what lets every check on
 * it run against a hand-built matrix with an exact closed-form answer: no
 * quadrature enters those tests, so a failure there is a bug in the walk, the
 * factorisation or the binning, never a disagreement about an integral.
 *
 * The covariance itself is checked separately, and mostly against properties
 * that hold whatever the quadrature: its diagonal against the independently
 * tested sigma_0, Cauchy-Schwarz, and the exact self-similarity a power-law
 * spectrum has.
 */
#include "model/ep_internal.h"
#include "sif/core/system.h"
#include "sif/model/delta_moments.h"
#include "sif/model/excursion_set.h"
#include "sif/structures/delta_moments.h"
#include "sif/utils/align.h"
#include "sif/utils/random.h"
#include "test_util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#  include <omp.h>
#endif

static int failures = 0;

#define CHECK(cond, msg, ...)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: " msg "\n", ##__VA_ARGS__);                              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

/* Standard normal CDF, for the expected bucket occupancies. */
static double phi(double x) { return 0.5 * erfc(-x / sqrt(2.0)); }

/*
 * The Gaussian generator is the one piece of genuinely new numerical code with
 * no other consumer in the library, so nothing else would catch a bug in it --
 * and it is also the dominant cost of a first-crossing walk, well above the
 * linear algebra, which is why it is worth getting right rather than merely
 * plausible.
 *
 * The seed is fixed, so this test is deterministic: the tolerances below are
 * multiples of the sampling error, but a failure is a real regression and not
 * a bad draw.
 */
#define N_BUCKETS 40
#define BUCKET_LO (-4.0)
#define BUCKET_HI 4.0

static void test_gaussian_generator(void) {
  printf("Gaussian generator\n");

  const uint64_t n_pairs = (uint64_t)SIF_TEST_SCALE(5000000);
  const uint64_t n = 2 * n_pairs;

  sif_prng_state_t prng;
  sif_prng_init(&prng, 20260805u);

  double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
  double cross = 0.0; /* sum of z0 * z1, to catch a correlated pair */
  uint64_t hist[N_BUCKETS] = {0};
  uint64_t outside = 0;
  uint64_t nonfinite = 0;

  const double width = (BUCKET_HI - BUCKET_LO) / N_BUCKETS;

  for (uint64_t p = 0; p < n_pairs; p++) {
    double z[2];
    sif_prng_next_gaussian_pair(&prng, &z[0], &z[1]);

    cross += z[0] * z[1];

    for (int c = 0; c < 2; c++) {
      const double x = z[c];

      if (!isfinite(x)) {
        nonfinite++;
        continue;
      }

      const double x2 = x * x;
      s1 += x;
      s2 += x2;
      s3 += x2 * x;
      s4 += x2 * x2;

      if (x < BUCKET_LO || x >= BUCKET_HI) {
        outside++;
      } else {
        hist[(int)((x - BUCKET_LO) / width)]++;
      }
    }
  }

  CHECK(nonfinite == 0,
    "%llu of %llu deviates were not finite; log(0) is not "
    "being guarded against",
    (unsigned long long)nonfinite, (unsigned long long)n);

  /* Central moments from the raw sums. The mean is O(1/sqrt(n)) from zero, so
   * the subtractions below cancel nothing of consequence. */
  const double dn = (double)n;
  const double mean = s1 / dn;
  const double var = s2 / dn - mean * mean;
  const double m3 = s3 / dn - 3.0 * mean * (s2 / dn) + 2.0 * mean * mean * mean;
  const double m4 = s4 / dn - 4.0 * mean * (s3 / dn) +
                    6.0 * mean * mean * (s2 / dn) -
                    3.0 * mean * mean * mean * mean;
  const double skew = m3 / pow(var, 1.5);
  const double kurt = m4 / (var * var);

  /* Sampling errors for n draws of a standard normal, checked at 5 sigma. */
  const double se_mean = 1.0 / sqrt(dn);
  const double se_var = sqrt(2.0 / dn);
  const double se_skew = sqrt(6.0 / dn);
  const double se_kurt = sqrt(24.0 / dn);

  CHECK(fabs(mean) < 5.0 * se_mean, "mean is %.3e, expected 0 +/- %.3e", mean,
    5.0 * se_mean);
  CHECK(fabs(var - 1.0) < 5.0 * se_var, "variance is %.6f, expected 1 +/- %.3e",
    var, 5.0 * se_var);
  CHECK(fabs(skew) < 5.0 * se_skew, "skewness is %.3e, expected 0 +/- %.3e",
    skew, 5.0 * se_skew);
  CHECK(fabs(kurt - 3.0) < 5.0 * se_kurt,
    "kurtosis is %.6f, expected 3 +/- %.3e", kurt, 5.0 * se_kurt);

  /* The two members of a pair come from the same radius and orthogonal
   * angles, so they must be independent. Reusing one uniform for both, or
   * returning cos twice, shows up here and nowhere in the moments above. */
  const double corr = cross / (double)n_pairs;
  const double se_corr = 1.0 / sqrt((double)n_pairs);
  CHECK(fabs(corr) < 5.0 * se_corr,
    "the two deviates of a pair correlate at %.3e, expected 0 +/- %.3e", corr,
    5.0 * se_corr);

  /* Chi-square over the body of the distribution, plus one category for both
   * tails together. Catches a shape error the first four moments can miss. */
  double chi2 = 0.0;
  for (int b = 0; b < N_BUCKETS; b++) {
    const double lo = BUCKET_LO + b * width;
    const double expect = dn * (phi(lo + width) - phi(lo));
    const double d = (double)hist[b] - expect;
    chi2 += d * d / expect;
  }
  {
    const double expect = dn * (phi(BUCKET_LO) + (1.0 - phi(BUCKET_HI)));
    const double d = (double)outside - expect;
    chi2 += d * d / expect;
  }

  /* 40 degrees of freedom: mean 40, sd sqrt(80) ~ 8.9. 100 is roughly six
   * sigma out, far enough that only a real defect reaches it. */
  CHECK(chi2 < 100.0, "chi-square over %d buckets is %.1f, expected ~%d",
    N_BUCKETS + 1, chi2, N_BUCKETS);

  printf("  n = %llu, mean %.2e, var %.6f, skew %.2e, kurt %.5f, chi2 %.1f\n",
    (unsigned long long)n, mean, var, skew, kurt, chi2);
}

/*
 * A stand-in for the real thing, with the same structure and none of the
 * quadrature: sigma falling as a power of R, and an exponential correlation in
 * ln R. The exponential kernel is positive definite, so this is a legitimate
 * covariance for any correlation length, and raising `corr_length` tightens
 * the neighbour correlation exactly the way sampling the radii more finely
 * would. Caller frees with sif_free_aligned.
 */
static double* model_covariance(
  const sif_real* radii, uint32_t n, double slope, double corr_length) {

  double* cov = sif_malloc_aligned(SIF_COV_SIZE(n) * sizeof(double));
  if (!cov)
    return NULL;

  for (uint32_t i = 0; i < n; i++) {
    for (uint32_t j = 0; j <= i; j++) {
      const double si = pow((double)radii[i], slope);
      const double sj = pow((double)radii[j], slope);
      const double dx = log((double)radii[i]) - log((double)radii[j]);
      cov[SIF_COV_INDEX(i, j)] = si * sj * exp(-fabs(dx) / corr_length);
    }
  }
  return cov;
}

/*
 * The factorisation is the piece with the most invariants worth asserting
 * directly, and the one whose failures would otherwise reach us as a quietly
 * mis-shaped histogram.
 */
static void test_cholesky(void) {
  printf("Cholesky factor\n");

  const uint32_t n = 64;
  sif_real* radii = malloc(n * sizeof(sif_real));
  for (uint32_t i = 0; i < n; i++)
    radii[i] = (sif_real)(2.0 * pow(30.0 / 2.0, (double)i / (n - 1.0)));

  double* cov = model_covariance(radii, n, -0.5, 1.5);

  sif_ep_factor_t f;
  CHECK(sif__ep_factor_init(&f, n) == SIF_OK, "factor allocation failed");
  CHECK(sif__ep_cholesky(&f, cov, radii, n) == SIF_OK,
    "factorisation of a positive definite covariance failed");

  /* Offsets describe the buffer they index. */
  int monotone = 1;
  for (uint32_t j = 0; j < n; j++)
    if (f.row_offset[j + 1] <= f.row_offset[j])
      monotone = 0;
  CHECK(monotone, "row offsets are not strictly increasing");
  CHECK(f.row_offset[n] == f.n_packed,
    "row_offset[n] is %llu but n_packed is %llu",
    (unsigned long long)f.row_offset[n], (unsigned long long)f.n_packed);

  /* A positive diagonal is what makes the back-substitution above it valid. */
  int diag_ok = 1;
  for (uint32_t j = 0; j < n; j++)
    if (!(f.chol[f.row_offset[j] + j] > 0.0))
      diag_ok = 0;
  CHECK(diag_ok, "the factor has a non-positive diagonal entry");

  /*
   * Every padded lane must be exactly zero. The walk runs its dot product past
   * the diagonal to a vector boundary, so a nonzero pad would silently
   * multiply whatever white noise the previous path left in the buffer.
   */
  int pad_ok = 1;
  for (uint32_t j = 0; j < n; j++)
    for (uint64_t m = j + 1; m < f.row_offset[j + 1] - f.row_offset[j]; m++)
      if (f.chol[f.row_offset[j] + m] != 0.0)
        pad_ok = 0;
  CHECK(pad_ok, "the factor has a nonzero entry in its row padding");

  /*
   * L L^T must return the covariance. Row j of the factor is ascending index
   * n - 1 - j, so the reconstruction has to be read back through that
   * reversal -- which is what makes this a test of the ordering as much as of
   * the arithmetic.
   */
  double worst = 0.0;
  for (uint32_t j = 0; j < n; j++) {
    for (uint32_t m = 0; m <= j; m++) {
      const double* Lj = f.chol + f.row_offset[j];
      const double* Lm = f.chol + f.row_offset[m];
      double s = 0.0;
      for (uint32_t q = 0; q <= m; q++)
        s += Lj[q] * Lm[q];

      const uint32_t a = n - 1 - j, b = n - 1 - m;
      const double expect = sif__ep_cov_get(cov, a, b);
      const double scale =
        sqrt(sif__ep_cov_get(cov, a, a) * sif__ep_cov_get(cov, b, b));
      const double rel = fabs(s - expect) / scale;
      if (rel > worst)
        worst = rel;
    }
  }
  CHECK(worst < 1e-10, "L L^T departs from the covariance by %.3e", worst);
  printf("  n = %u, worst reconstruction error %.3e\n", n, worst);

  /*
   * A rank-one covariance must still factorise: that is what the jitter is
   * for, and the degenerate walk it produces is a physically meaningful limit
   * rather than an error.
   */
  {
    const uint32_t m = 8;
    double* ones = sif_malloc_aligned(SIF_COV_SIZE(m) * sizeof(double));
    for (size_t i = 0; i < SIF_COV_SIZE(m); i++)
      ones[i] = 1.0;

    sif_ep_factor_t g;
    sif__ep_factor_init(&g, m);
    CHECK(sif__ep_cholesky(&g, ones, radii, m) == SIF_OK,
      "the jitter failed to rescue a rank-one covariance");
    sif__ep_factor_free(&g);
    sif_free_aligned(ones);
  }

  /*
   * An indefinite covariance must be reported rather than factorised. A
   * correlation above one is beyond anything the jitter can or should paper
   * over.
   */
  {
    double bad[3] = {
      1.0, 2.0, 1.0}; /* [[1, 2], [2, 1]], eigenvalues 3 and -1 */
    const sif_real two_radii[2] = {1.0f, 2.0f};

    sif_ep_factor_t g;
    sif__ep_factor_init(&g, 2);
    CHECK(sif__ep_cholesky(&g, bad, two_radii, 2) == SIF_ERR_RANGE,
      "an indefinite covariance was accepted by the factorisation");
    sif__ep_factor_free(&g);
  }

  sif__ep_factor_free(&f);
  sif_free_aligned(cov);
  free(radii);
}

/* Log-spaced radii; the values are immaterial to a hand-built covariance, but
 * the ordering they declare is not. */
static sif_real* log_radii(uint32_t n, double lo, double hi) {
  sif_real* r = malloc(n * sizeof(sif_real));
  for (uint32_t i = 0; i < n; i++)
    r[i] = (sif_real)(lo * pow(hi / lo, (double)i / (n - 1.0)));
  return r;
}

/* Probability that a standard normal is at or above b. */
static double tail(double b) { return 0.5 * erfc(b / sqrt(2.0)); }

/*
 * Two correlated steps, where the answer is an exact rational.
 *
 * With S = [[1, 1/2], [1/2, 1]] and a barrier at zero, the orthant probability
 * P(X >= 0, Y >= 0) = 1/4 + arcsin(rho) / 2pi is 1/3 at rho = 1/2. So the walk
 * crosses on its first step with probability 1/2, on its second with
 * 1/2 - 1/3 = 1/6, and never with 1/3.
 *
 * This is the only check that exercises the correlated step, the descending
 * walk order and the barrier comparison against a closed form at once, and the
 * exact rationals make a failure unambiguous. The walk starts at the LARGEST
 * radius, so its first step is the LAST entry of an ascending output -- which
 * is the half of this test that catches a missing reversal.
 */
static void test_two_step_exact(void) {
  printf("two correlated steps against the orthant probability\n");

  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(2000000);
  const sif_real radii[2] = {5.0f, 10.0f};
  const double cov[3] = {1.0, 0.5, 1.0};
  const sif_real barrier[2] = {0.0f, 0.0f};

  uint64_t* c = sif_ep_first_crossing_counts(
    radii, 2, cov, barrier, NULL, n_paths, 12345u, NULL, SIF_DEFAULT);
  CHECK(c != NULL, "the walk returned NULL on a valid two-step problem");
  if (!c)
    return;

  const double expect_first = 1.0 / 2.0;  /* at radii[1], the walk's step 0 */
  const double expect_second = 1.0 / 6.0; /* at radii[0], the walk's step 1 */

  const double dn = (double)n_paths;
  const double f1 = (double)c[1] / dn;
  const double f0 = (double)c[0] / dn;

  const double se1 = sqrt(expect_first * (1.0 - expect_first) / dn);
  const double se0 = sqrt(expect_second * (1.0 - expect_second) / dn);

  CHECK(fabs(f1 - expect_first) < 5.0 * se1,
    "first crossing at the largest radius is %.6f, expected %.6f +/- %.3e "
    "(a swapped walk order would put %.6f here)",
    f1, expect_first, 5.0 * se1, expect_second);
  CHECK(fabs(f0 - expect_second) < 5.0 * se0,
    "first crossing at the smallest radius is %.6f, expected %.6f +/- %.3e", f0,
    expect_second, 5.0 * se0);

  const double never = 1.0 - f0 - f1;
  CHECK(fabs(never - 1.0 / 3.0) < 5.0 * (se0 + se1),
    "the never-crossing fraction is %.6f, expected 1/3", never);

  printf("  1/2 -> %.6f, 1/6 -> %.6f, 1/3 -> %.6f\n", f1, f0, never);
  sif_free_aligned(c);
}

/*
 * Independent steps make the walk Markovian again, and the first crossing
 * exactly geometric: P(j) = p (1-p)^j with p the barrier tail. Nothing about
 * the covariance, the ordering or the physics is involved, which makes this
 * the sharpest available test of the kernel, the seeding and the lazy
 * generation.
 */
static void test_geometric(void) {
  printf("independent steps against the geometric distribution\n");

  const uint32_t n = 20;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(2000000);
  const double b = 0.5;
  const double p = tail(b);

  sif_real* radii = log_radii(n, 1.0, 40.0);
  sif_real* barrier = malloc(n * sizeof(sif_real));
  double* cov = sif_calloc_aligned(SIF_COV_SIZE(n), sizeof(double));

  for (uint32_t i = 0; i < n; i++) {
    barrier[i] = (sif_real)b;
    cov[SIF_COV_INDEX(i, i)] = 1.0;
  }

  uint64_t* c = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, n_paths, 777u, NULL, SIF_DEFAULT);
  CHECK(c != NULL, "the walk returned NULL on an identity covariance");

  if (c) {
    double worst_sigma = 0.0;
    for (uint32_t j = 0; j < n; j++) {
      const double expect = (double)n_paths * p * pow(1.0 - p, (double)j);
      const double sd = sqrt(expect * (1.0 - expect / (double)n_paths));
      /* walk step j is ascending index n - 1 - j */
      const double dev = fabs((double)c[n - 1 - j] - expect) / sd;
      if (dev > worst_sigma)
        worst_sigma = dev;
    }
    CHECK(worst_sigma < 4.5,
      "the crossing histogram departs from geometric by %.2f sigma",
      worst_sigma);
    printf("  p = %.4f, worst departure %.2f sigma\n", p, worst_sigma);
    sif_free_aligned(c);
  }

  sif_free_aligned(cov);
  free(barrier);
  free(radii);
}

/*
 * The perfectly correlated limit. With every entry of the covariance equal the
 * matrix is rank one, so the walk has a single degree of freedom: it either
 * clears the barrier on its first step or never moves again. Exercises the
 * jitter, and asserts that the jitter is small enough not to manufacture
 * crossings that the physics does not have.
 */
static void test_degenerate(void) {
  printf("rank-one covariance\n");

  const uint32_t n = 16;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(1000000);
  const double b = 0.3;

  sif_real* radii = log_radii(n, 1.0, 40.0);
  sif_real* barrier = malloc(n * sizeof(sif_real));
  double* cov = sif_malloc_aligned(SIF_COV_SIZE(n) * sizeof(double));

  for (uint32_t i = 0; i < n; i++)
    barrier[i] = (sif_real)b;
  for (size_t i = 0; i < SIF_COV_SIZE(n); i++)
    cov[i] = 1.0;

  uint64_t* c = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, n_paths, 99u, NULL, SIF_DEFAULT);
  CHECK(c != NULL, "the walk returned NULL on a rank-one covariance");

  if (c) {
    const double expect = tail(b);
    const double got = (double)c[n - 1] / (double)n_paths;
    const double se = sqrt(expect * (1.0 - expect) / (double)n_paths);
    CHECK(fabs(got - expect) < 5.0 * se,
      "first-step crossing fraction is %.6f, expected %.6f +/- %.3e", got,
      expect, 5.0 * se);

    uint64_t later = 0;
    for (uint32_t i = 0; i + 1 < n; i++)
      later += c[i];
    CHECK(later < n_paths / 10000,
      "%llu paths crossed after the first step of a rank-one walk; the jitter "
      "is manufacturing degrees of freedom",
      (unsigned long long)later);
    printf("  first step %.6f (expected %.6f), later steps %llu\n", got, expect,
      (unsigned long long)later);
    sif_free_aligned(c);
  }

  sif_free_aligned(cov);
  free(barrier);
  free(radii);
}

/*
 * A barrier of the shape the model actually uses, B = alpha [1 + (beta/sigma)^
 * gamma], rising towards small sigma. Built here rather than in the library
 * because the barrier is the caller's to choose.
 */
static sif_real* model_barrier(
  const double* cov, uint32_t n, double alpha, double beta, double gamma) {

  sif_real* b = malloc(n * sizeof(sif_real));
  for (uint32_t i = 0; i < n; i++) {
    const double sigma = sqrt(sif__ep_cov_get(cov, i, i));
    b[i] = (sif_real)(alpha * (1.0 + pow(beta / sigma, gamma)));
  }
  return b;
}

/*
 * The counts must not depend on how the work was divided. This is the check
 * that the per-path seeding delivers what it promises: bit-identical, not
 * merely statistically compatible, because integer addition of per-thread
 * histograms is exact and every path's stream is a pure function of its index.
 */
static void test_thread_independence(void) {
  printf("reproducibility across thread counts\n");

#ifdef _OPENMP
  const uint32_t n = 32;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(400000);

  sif_real* radii = log_radii(n, 1.0, 40.0);
  double* cov = model_covariance(radii, n, -0.5, 1.5);
  sif_real* barrier = model_barrier(cov, n, 0.2, 0.1, 0.87);

  const int threads[3] = {1, 4, 3};
  uint64_t* ref = NULL;
  int identical = 1;

  for (int t = 0; t < 3; t++) {
    omp_set_num_threads(threads[t]);
    uint64_t* c = sif_ep_first_crossing_counts(
      radii, n, cov, barrier, NULL, n_paths, 2024u, NULL, SIF_DEFAULT);
    CHECK(c != NULL, "the walk returned NULL at %d threads", threads[t]);
    if (!c)
      continue;

    if (!ref) {
      ref = c;
    } else {
      for (uint32_t i = 0; i < n; i++)
        if (c[i] != ref[i])
          identical = 0;
      sif_free_aligned(c);
    }
  }

  CHECK(identical,
    "the counts changed with the thread count; the per-path seeding is not "
    "isolating paths from the schedule");

  uint64_t crossed = 0;
  if (ref)
    for (uint32_t i = 0; i < n; i++)
      crossed += ref[i];
  printf("  identical at 1, 4 and 3 threads; %llu of %llu paths crossed\n",
    (unsigned long long)crossed, (unsigned long long)n_paths);

  omp_set_num_threads(4);
  sif_free_aligned(ref);
  free(barrier);
  sif_free_aligned(cov);
  free(radii);
#else
  printf("  skipped: built without OpenMP\n");
#endif
}

/*
 * Quadrupling the paths must move the answer by no more than the Monte Carlo
 * error allows. Weak next to the closed forms above, but it is the one check
 * that would notice per-path seeds correlating with each other, which no
 * single-N test can see.
 */
static void test_convergence(void) {
  printf("convergence in the number of paths\n");

  const uint32_t n = 24;
  const uint64_t n1 = (uint64_t)SIF_TEST_SCALE(250000);
  const uint64_t n2 = 4 * n1;

  sif_real* radii = log_radii(n, 1.0, 40.0);
  double* cov = model_covariance(radii, n, -0.5, 1.5);
  sif_real* barrier = model_barrier(cov, n, 0.2, 0.1, 0.87);

  uint64_t* a = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, n1, 5u, NULL, SIF_DEFAULT);
  uint64_t* b = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, n2, 5u, NULL, SIF_DEFAULT);

  CHECK(a && b, "the walk returned NULL during the convergence check");

  if (a && b) {
    const double tol = 3.0 * (1.0 / sqrt((double)n1) + 1.0 / sqrt((double)n2));
    double worst = 0.0;
    for (uint32_t i = 0; i < n; i++) {
      const double d =
        fabs((double)a[i] / (double)n1 - (double)b[i] / (double)n2);
      if (d > worst)
        worst = d;
    }
    CHECK(worst < tol, "fractions at N and 4N differ by %.3e, tolerance %.3e",
      worst, tol);
    printf("  worst fractional difference %.3e (tolerance %.3e)\n", worst, tol);
  }

  sif_free_aligned(a);
  sif_free_aligned(b);
  free(barrier);
  sif_free_aligned(cov);
  free(radii);
}

/*
 * An exact inequality that holds for any covariance and any barrier, and so
 * runs on the realistic setup rather than a contrived one.
 *
 * Marginally delta_j is N(0, S_jj), and a walk found above the barrier at step
 * j must have crossed at or before j. So the cumulative crossings down to a
 * radius are at least the one-point tail there. It is the check that would
 * catch a covariance or a barrier off by a constant factor, which every
 * closed-form test above is blind to because they supply both themselves.
 */
static void test_marginal_bound(void) {
  printf("cumulative crossings against the one-point tail\n");

  const uint32_t n = 40;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(500000);

  sif_real* radii = log_radii(n, 1.0, 40.0);
  double* cov = model_covariance(radii, n, -0.5, 1.5);
  sif_real* barrier = model_barrier(cov, n, 0.2, 0.1, 0.87);

  uint64_t* c = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, n_paths, 31337u, NULL, SIF_DEFAULT);
  CHECK(c != NULL, "the walk returned NULL on the realistic setup");

  if (c) {
    int violated = 0;
    double worst = 0.0;

    /* Walk step j is ascending index n - 1 - j, so cumulating over the walk
     * means cumulating downward from the largest radius. */
    uint64_t cum = 0;
    for (uint32_t a = n; a-- > 0;) {
      cum += c[a];

      const double sigma = sqrt(sif__ep_cov_get(cov, a, a));
      const double p = tail((double)barrier[a] / sigma);
      const double expect = (double)n_paths * p;
      const double sd = sqrt(expect * (1.0 - p));

      /* The bound is on the expectation; allow the sample five sigma below. */
      if ((double)cum < expect - 5.0 * sd) {
        violated = 1;
        const double miss = (expect - (double)cum) / (sd > 0.0 ? sd : 1.0);
        if (miss > worst)
          worst = miss;
      }
    }

    CHECK(!violated,
      "cumulative crossings fell %.1f sigma below the one-point tail; the "
      "walk is reaching the barrier less often than its own marginals require",
      worst);
    printf("  %llu of %llu paths crossed; bound holds at every radius\n",
      (unsigned long long)cum, (unsigned long long)n_paths);
    sif_free_aligned(c);
  }

  free(barrier);
  sif_free_aligned(cov);
  free(radii);
}

/*
 * The binning, checked against the counts it was built from. No statistics
 * here: whatever the walk produced, the multiplicity has to be that divided by
 * the bin width, bin for bin, with the largest radius dropped.
 */
static void test_binning(void) {
  printf("multiplicity binning against the raw counts\n");

  const uint32_t n = 32;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(400000);

  sif_real* radii = log_radii(n, 1.0, 40.0);
  double* cov = model_covariance(radii, n, -0.5, 1.5);
  sif_real* barrier = model_barrier(cov, n, 0.2, 0.1, 0.87);

  uint64_t* c = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, n_paths, 4242u, NULL, SIF_DEFAULT);

  uint64_t* c_out = calloc(n, sizeof(uint64_t));
  sif_real* f = sif_ep_multiplicity_function(
    radii, n, cov, barrier, NULL, n_paths, 4242u, c_out, SIF_DEFAULT);

  CHECK(c && c_out && f, "the counts or the multiplicity returned NULL");

  /* The out-parameter exists so nobody has to run the walk twice to see the
   * counts, which makes "it returns what the second run would have" the whole
   * of its contract. Same seed, so this is exact, not statistical. */
  if (c && c_out) {
    uint32_t mismatched = 0;
    for (uint32_t i = 0; i < n; i++)
      if (c[i] != c_out[i])
        mismatched++;
    CHECK(mismatched == 0,
      "the counts out-parameter disagrees with first_crossing_counts_ep at "
      "%u of %u radii",
      mismatched, n);
  }

  if (c && f) {
    /* The two calls share a seed, so they are the same ensemble. */
    uint64_t crossed = 0;
    for (uint32_t i = 0; i < n; i++)
      crossed += c[i];
    CHECK(crossed <= n_paths,
      "%llu crossings recorded from %llu paths; a path crossed twice",
      (unsigned long long)crossed, (unsigned long long)n_paths);

    /*
     * Bin for bin, not just in aggregate: a reversal or an off-by-one would
     * survive a check on the sum and die here. The tolerance is float
     * roundoff on the stored result, not a statistical allowance.
     */
    double worst = 0.0;
    for (uint32_t i = 0; i + 1 < n; i++) {
      const double dr = (double)radii[i + 1] - (double)radii[i];
      const double recovered = (double)f[i] * dr * (double)n_paths;
      const double scale = c[i] > 0 ? (double)c[i] : 1.0;
      const double rel = fabs(recovered - (double)c[i]) / scale;
      if (rel > worst)
        worst = rel;
    }
    CHECK(worst < 1e-5,
      "the multiplicity does not recover its own counts, worst relative "
      "error %.3e",
      worst);

    printf("  %llu crossings, %llu dropped at the largest radius, worst "
           "recovery error %.2e\n",
      (unsigned long long)crossed, (unsigned long long)c[n - 1], worst);
  }

  sif_free_aligned(c);
  free(c_out);
  sif_free_aligned(f);
  free(barrier);
  sif_free_aligned(cov);
  free(radii);
}

/*
 * Invalid input is reported, not asserted on. Every one of these logs an
 * error on the way past, which is the intended behaviour and why the suite is
 * noisier than its pass count suggests.
 */
static void test_guards(void) {
  printf("input validation\n");

  const uint32_t n = 8;
  sif_real* radii = log_radii(n, 1.0, 40.0);
  double* cov = model_covariance(radii, n, -0.5, 1.5);
  sif_real* barrier = model_barrier(cov, n, 0.2, 0.1, 0.87);

  uint64_t* r;

  r = sif_ep_first_crossing_counts(
    NULL, n, cov, barrier, NULL, 100, 1u, NULL, SIF_DEFAULT);
  CHECK(r == NULL, "NULL radii were accepted");
  sif_free_aligned(r);

  r = sif_ep_first_crossing_counts(
    radii, n, NULL, barrier, NULL, 100, 1u, NULL, SIF_DEFAULT);
  CHECK(r == NULL, "a NULL covariance was accepted");
  sif_free_aligned(r);

  r = sif_ep_first_crossing_counts(
    radii, n, cov, NULL, NULL, 100, 1u, NULL, SIF_DEFAULT);
  CHECK(r == NULL, "a NULL barrier was accepted");
  sif_free_aligned(r);

  r = sif_ep_first_crossing_counts(
    radii, 1, cov, barrier, NULL, 100, 1u, NULL, SIF_DEFAULT);
  CHECK(r == NULL, "a single radius was accepted");
  sif_free_aligned(r);

  r = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, 0, 1u, NULL, SIF_DEFAULT);
  CHECK(r == NULL, "zero paths were accepted");
  sif_free_aligned(r);

  {
    sif_real* descending = malloc(n * sizeof(sif_real));
    for (uint32_t i = 0; i < n; i++)
      descending[i] = radii[n - 1 - i];
    r = sif_ep_first_crossing_counts(
      descending, n, cov, barrier, NULL, 100, 1u, NULL, SIF_DEFAULT);
    CHECK(r == NULL,
      "descending radii were accepted; the reference silently produced a "
      "negative multiplicity in exactly this case");
    sif_free_aligned(r);
    free(descending);
  }

  {
    sif_real* zeroed = malloc(n * sizeof(sif_real));
    for (uint32_t i = 0; i < n; i++)
      zeroed[i] = radii[i];
    zeroed[0] = 0.0f;
    r = sif_ep_first_crossing_counts(
      zeroed, n, cov, barrier, NULL, 100, 1u, NULL, SIF_DEFAULT);
    CHECK(r == NULL, "a zero radius was accepted");
    sif_free_aligned(r);
    free(zeroed);
  }

  {
    double* flat = model_covariance(radii, n, -0.5, 1.5);
    flat[SIF_COV_INDEX(0, 0)] = 0.0;
    r = sif_ep_first_crossing_counts(
      radii, n, flat, barrier, NULL, 100, 1u, NULL, SIF_DEFAULT);
    CHECK(r == NULL, "a zero covariance diagonal was accepted");
    sif_free_aligned(r);
    sif_free_aligned(flat);
  }

  {
    /* Indefinite: a correlation above one. Rejected by the factorisation
     * rather than by validation, so this exercises that path end to end. */
    double* bad = model_covariance(radii, n, -0.5, 1.5);
    bad[SIF_COV_INDEX(1, 0)] *= 50.0;
    r = sif_ep_first_crossing_counts(
      radii, n, bad, barrier, NULL, 100, 1u, NULL, SIF_DEFAULT);
    CHECK(r == NULL, "an indefinite covariance was accepted");
    sif_free_aligned(r);
    sif_free_aligned(bad);
  }

  {
    sif_real* f = sif_ep_multiplicity_function(
      radii, 1, cov, barrier, NULL, 100, 1u, NULL, SIF_DEFAULT);
    CHECK(f == NULL, "the multiplicity accepted a single radius");
    sif_free_aligned(f);
  }

  printf("  all guards returned NULL\n");

  free(barrier);
  sif_free_aligned(cov);
  free(radii);
}

/* --- The covariance --- */

/* --- Void-in-cloud: the collapse barrier --- */

/*
 * Independent unit-variance steps against two barriers: each step reaches the
 * void barrier with probability p_v, the collapse level with p_c, and goes on
 * with q = 1 - p_v - p_c, so both histograms are exactly geometric.
 */
static void test_collapse_geometric(void) {
  printf("void-in-cloud: independent steps, two geometric histograms\n");

  const uint32_t n = 20;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(2000000);
  const double b = 0.8, c = 1.2;
  const double pv = tail(b), pc = tail(c), q = 1.0 - pv - pc;

  sif_real* radii = log_radii(n, 1.0, 40.0);
  sif_real* barrier = malloc(n * sizeof(sif_real));
  sif_real* collapse = malloc(n * sizeof(sif_real));
  uint64_t* cc = calloc(n, sizeof(uint64_t));
  double* cov = sif_calloc_aligned(SIF_COV_SIZE(n), sizeof(double));

  for (uint32_t i = 0; i < n; i++) {
    barrier[i] = (sif_real)b;
    collapse[i] = (sif_real)c;
    cov[SIF_COV_INDEX(i, i)] = 1.0;
  }

  uint64_t* cv = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, collapse, n_paths, 4711u, cc, SIF_DEFAULT);
  CHECK(cv != NULL, "the walk returned NULL with a collapse barrier");

  if (cv) {
    double worst = 0.0;
    for (uint32_t j = 0; j < n; j++) {
      const double reach = (double)n_paths * pow(q, (double)j);
      const double ev = reach * pv, ec = reach * pc;
      const double dv = fabs((double)cv[n - 1 - j] - ev) / sqrt(ev);
      const double dc = fabs((double)cc[n - 1 - j] - ec) / sqrt(ec);
      worst = fmax(worst, fmax(dv, dc));
    }
    CHECK(worst < 4.5,
      "the void or collapse histogram departs from geometric by %.2f sigma",
      worst);
    printf(
      "  p_v = %.4f, p_c = %.4f, worst departure %.2f sigma\n", pv, pc, worst);
    sif_free_aligned(cv);
  }

  sif_free_aligned(cov);
  free(cc);
  free(collapse);
  free(barrier);
  free(radii);
}

/*
 * Same seed, same walks: with a collapse barrier the void counts can only
 * fall, by exactly the walks a cloud took first, and a barrier no walk reaches
 * changes nothing at all.
 */
static void test_collapse_pairing(void) {
  printf("void-in-cloud: paired against the single barrier\n");

  const uint32_t n = 48;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(400000);
  sif_real* radii = log_radii(n, 1.0, 60.0);
  double* cov = model_covariance(radii, n, -0.6, 0.5);
  sif_real* barrier = model_barrier(cov, n, 0.3, 0.2, 0.8);
  sif_real* collapse = malloc(n * sizeof(sif_real));
  sif_real* never = malloc(n * sizeof(sif_real));
  uint64_t* cc = calloc(n, sizeof(uint64_t));
  uint64_t* cc_never = calloc(n, sizeof(uint64_t));

  for (uint32_t i = 0; i < n; i++) {
    collapse[i] = 0.6f;
    never[i] = 1e30f;
  }

  uint64_t* one = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, n_paths, 99u, NULL, SIF_DEFAULT);
  uint64_t* far = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, never, n_paths, 99u, cc_never, SIF_DEFAULT);
  uint64_t* two = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, collapse, n_paths, 99u, cc, SIF_DEFAULT);
  CHECK(one && far && two, "the paired walks returned NULL");

  if (one && far && two) {
    int same = 1, never_crushed = 1, fewer = 1;
    uint64_t lost = 0, crushed = 0, voids = 0;
    for (uint32_t i = 0; i < n; i++) {
      same &= one[i] == far[i];
      never_crushed &= cc_never[i] == 0;
      fewer &= two[i] <= one[i];
      lost += one[i] - (two[i] <= one[i] ? two[i] : one[i]);
      crushed += cc[i];
      voids += two[i];
    }
    CHECK(same && never_crushed,
      "a collapse barrier no walk reaches changed the counts");
    CHECK(fewer, "void-in-cloud raised the void count at some radius");
    CHECK(lost > 0 && lost <= crushed,
      "%llu voids lost against %llu walks crushed (expected 0 < lost <= "
      "crushed)",
      (unsigned long long)lost, (unsigned long long)crushed);
    CHECK(voids + crushed <= n_paths,
      "%llu voids and %llu crushed walks exceed the %llu paths",
      (unsigned long long)voids, (unsigned long long)crushed,
      (unsigned long long)n_paths);
    printf("  voids kept %.4f, walks crushed %.4f\n",
      (double)voids / (double)(voids + lost),
      (double)crushed / (double)n_paths);
  }

  sif_free_aligned(one);
  sif_free_aligned(far);
  sif_free_aligned(two);

  /* A magnitude, like delta_c: zero or below is refused. */
  collapse[n / 2] = 0.0f;
  uint64_t* r = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, collapse, 100, 1u, NULL, SIF_DEFAULT);
  CHECK(r == NULL, "a zero collapse barrier was accepted");
  sif_free_aligned(r);

  free(cc_never);
  free(cc);
  free(never);
  free(collapse);
  free(barrier);
  sif_free_aligned(cov);
  free(radii);
}

/* Chi-square of two independent count histograms against each other, over the
 * bins either of them populated. */
static double chi2_counts(const uint64_t* a, uint64_t na, const uint64_t* b,
  uint64_t nb, uint32_t n, uint32_t* dof) {
  double chi2 = 0.0;
  *dof = 0;
  for (uint32_t i = 0; i < n; i++) {
    const double pa = (double)a[i] / (double)na;
    const double pb = (double)b[i] / (double)nb;
    const double var = pa / (double)na + pb / (double)nb;
    if (var > 0.0) {
      chi2 += (pa - pb) * (pa - pb) / var;
      (*dof)++;
    }
  }
  return chi2;
}

/*
 * The joint counts: the full-lattice rows are the existing walk's counts bit
 * for bit (same seed, same draws), and the sub-lattice rows are statistically
 * a walk on every second radius alone.
 */
static void test_joint_counts(void) {
  printf("joint counts: single and void-in-cloud, h and 2h, one pass\n");

  const uint32_t n = 49; /* odd, so the sub-lattice reaches radii[0] */
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(400000);
  sif_real* radii = log_radii(n, 1.0, 60.0);
  double* cov = model_covariance(radii, n, -0.6, 0.5);
  sif_real* barrier = model_barrier(cov, n, 0.3, 0.2, 0.8);
  sif_real* collapse = malloc(n * sizeof(sif_real));
  uint64_t* cc = calloc(n, sizeof(uint64_t));
  uint64_t* joint = calloc((size_t)SIF_EP_JOINT_ROWS * n, sizeof(uint64_t));
  for (uint32_t i = 0; i < n; i++)
    collapse[i] = 0.6f;

  const uint64_t seed = 2024u;
  uint64_t* one = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, n_paths, seed, NULL, SIF_DEFAULT);
  uint64_t* vic = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, collapse, n_paths, seed, cc, SIF_DEFAULT);
  int rc = sif_ep_first_crossing_joint_counts(
    radii, n, cov, barrier, collapse, n_paths, seed, joint, SIF_DEFAULT);
  CHECK(one && vic && rc == SIF_OK, "the walks failed (joint rc %d)", rc);

  const uint64_t* row[SIF_EP_JOINT_ROWS];
  for (int r = 0; r < SIF_EP_JOINT_ROWS; r++)
    row[r] = joint + (size_t)r * n;

  if (one && vic && rc == SIF_OK) {
    int same = 1, off_zero = 1;
    for (uint32_t i = 0; i < n; i++) {
      same &= row[SIF_EP_JOINT_SINGLE][i] == one[i];
      same &= row[SIF_EP_JOINT_VIC][i] == vic[i];
      same &= row[SIF_EP_JOINT_CLOUD][i] == cc[i];
      if ((n - 1 - i) & 1u) {
        off_zero &= row[SIF_EP_JOINT_SINGLE_2H][i] == 0;
        off_zero &= row[SIF_EP_JOINT_VIC_2H][i] == 0;
        off_zero &= row[SIF_EP_JOINT_CLOUD_2H][i] == 0;
      }
    }
    CHECK(same, "the full-lattice rows differ from the separate walks");
    CHECK(off_zero, "a sub-lattice row has counts off the sub-lattice");
  }

  /* Every second radius from the largest, run on its own with another seed. */
  const uint32_t m = (n + 1) / 2;
  sif_real* sub_r = malloc(m * sizeof(sif_real));
  sif_real* sub_b = malloc(m * sizeof(sif_real));
  double* sub_cov = sif_malloc_aligned(SIF_COV_SIZE(m) * sizeof(double));
  for (uint32_t a = 0; a < m; a++) {
    sub_r[a] = radii[2 * a];
    sub_b[a] = barrier[2 * a];
    for (uint32_t b = 0; b <= a; b++)
      sub_cov[SIF_COV_INDEX(a, b)] = sif__ep_cov_get(cov, 2 * a, 2 * b);
  }
  const uint64_t n_sub = 2 * n_paths;
  uint64_t* sub = calloc((size_t)SIF_EP_JOINT_ROWS * m, sizeof(uint64_t));
  uint64_t* want = calloc((size_t)SIF_EP_JOINT_ROWS * m, sizeof(uint64_t));
  rc = sif_ep_first_crossing_joint_counts(
    sub_r, m, sub_cov, sub_b, collapse, n_sub, 77u, sub, SIF_DEFAULT);
  CHECK(rc == SIF_OK, "the sub-lattice walk failed (rc %d)", rc);

  if (rc == SIF_OK) {
    const int rows[3] = {
      SIF_EP_JOINT_SINGLE_2H, SIF_EP_JOINT_VIC_2H, SIF_EP_JOINT_CLOUD_2H};
    const int full[3] = {
      SIF_EP_JOINT_SINGLE, SIF_EP_JOINT_VIC, SIF_EP_JOINT_CLOUD};
    for (int q = 0; q < 3; q++) {
      for (uint32_t a = 0; a < m; a++)
        want[a] = row[rows[q]][2 * a];
      uint32_t dof;
      const double chi2 =
        chi2_counts(want, n_paths, sub + (size_t)full[q] * m, n_sub, m, &dof);
      /* Five standard deviations of a chi-square above its mean. */
      const double cut = dof + 5.0 * sqrt(2.0 * dof);
      CHECK(dof > 5 && chi2 < cut,
        "row %d: chi2 %.1f over %u bins against the walk on the sub-lattice "
        "alone (cut %.1f)",
        rows[q], chi2, dof, cut);
      printf("  2h row %d against the sub-lattice alone: chi2 %.1f / %u\n",
        rows[q], chi2, dof);
    }
  }

  /* Without collapse, void-in-cloud is the single barrier. */
  rc = sif_ep_first_crossing_joint_counts(
    radii, n, cov, barrier, NULL, 20000, 5u, joint, SIF_DEFAULT);
  CHECK(rc == SIF_OK, "the walk without collapse failed (rc %d)", rc);
  if (rc == SIF_OK) {
    int ok = 1;
    for (uint32_t i = 0; i < n; i++) {
      ok &= row[SIF_EP_JOINT_VIC][i] == row[SIF_EP_JOINT_SINGLE][i];
      ok &= row[SIF_EP_JOINT_VIC_2H][i] == row[SIF_EP_JOINT_SINGLE_2H][i];
      ok &=
        row[SIF_EP_JOINT_CLOUD][i] == 0 && row[SIF_EP_JOINT_CLOUD_2H][i] == 0;
    }
    CHECK(ok, "without collapse the void-in-cloud rows differ from single");
  }

  rc = sif_ep_first_crossing_joint_counts(
    radii, n, cov, barrier, NULL, 100, 1u, NULL, SIF_DEFAULT);
  CHECK(rc == SIF_ERR_INVALID, "a NULL out was accepted (rc %d)", rc);

  sif_free_aligned(one);
  sif_free_aligned(vic);
  free(want);
  free(sub);
  sif_free_aligned(sub_cov);
  free(sub_b);
  free(sub_r);
  free(joint);
  free(cc);
  free(collapse);
  free(barrier);
  sif_free_aligned(cov);
  free(radii);
}

/* Probability that a Brownian walk from 0 leaves the strip (-c, b) through b
 * by time S: the image series, Sheth & van de Weygaert (2004). */
static double strip_exit_upper(double S, double b, double c) {
  const double pi = 3.14159265358979323846; /* SIF_PI is a sif_real */
  const double w = b + c;
  double sum = 0.0;
  for (int j = 1; j <= 20000; j++) {
    const double kj = j * pi / w;
    const double lam = 0.5 * kj * kj;
    const double term =
      sin(kj * c) * kj * ((j % 2) ? 1.0 : -1.0) * (1.0 - exp(-lam * S)) / lam;
    sum += term;
    if (j > 50 && fabs(term) < 1e-14)
      break;
  }
  return sum / w;
}

/*
 * The exact two-barrier answer. With cov(i, j) = S at the larger radius the
 * walk is Brownian in S, and for constant barriers the first exit through the
 * void side is the series above. A walk sampled every dS misses crossings
 * between samples, which moves both barriers out by 0.5826 sqrt(dS)
 * (Siegmund); with that shift the two agree to 1e-3 at 300 steps.
 */
static void test_collapse_brownian(void) {
  printf("void-in-cloud: Brownian walk against the exact two-barrier series\n");

  const uint32_t n = 300;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(1000000);
  const double s_max = 9.0, dv = 2.0, dc = 1.686;
  const double ds = s_max / n;

  sif_real* radii = log_radii(n, 1.0, 100.0);
  sif_real* barrier = malloc(n * sizeof(sif_real));
  sif_real* collapse = malloc(n * sizeof(sif_real));
  double* cov = sif_malloc_aligned(SIF_COV_SIZE(n) * sizeof(double));

  /* Ascending radii, so S falls with the index: S_i = s_max - i dS. */
  for (uint32_t i = 0; i < n; i++) {
    barrier[i] = (sif_real)dv;
    collapse[i] = (sif_real)dc;
    for (uint32_t j = 0; j <= i; j++)
      cov[SIF_COV_INDEX(i, j)] = s_max - (double)i * ds;
  }

  uint64_t* one = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, NULL, n_paths, 5150u, NULL, SIF_DEFAULT);
  uint64_t* two = sif_ep_first_crossing_counts(
    radii, n, cov, barrier, collapse, n_paths, 5150u, NULL, SIF_DEFAULT);
  CHECK(one && two, "the Brownian walk returned NULL");

  if (one && two) {
    double n1 = 0.0, n2 = 0.0;
    for (uint32_t i = 0; i < n; i++) {
      n1 += (double)one[i];
      n2 += (double)two[i];
    }
    const double shift = 0.5826 * sqrt(ds);
    const double p1 = erfc((dv + shift) / sqrt(2.0 * s_max));
    const double p2 = strip_exit_upper(s_max, dv + shift, dc + shift);
    const double kept = n2 / n1, kept_exact = p2 / p1;
    /* The same walks in both runs: kept is binomial over the n1 voids. */
    const double sd = sqrt(kept * (1.0 - kept) / n1);
    const double sd1 = sqrt(p1 * (1.0 - p1) / (double)n_paths);
    CHECK(fabs(kept - kept_exact) < 4.0 * sd + 1e-3,
      "voids kept by void-in-cloud %.4f (expected %.4f +- %.4f)", kept,
      kept_exact, sd);
    CHECK(fabs(n1 / (double)n_paths - p1) < 4.0 * sd1 + 1e-3,
      "single-barrier void fraction %.4f (expected %.4f +- %.4f)",
      n1 / (double)n_paths, p1, sd1);
    printf(
      "  voids kept %.4f against %.4f exact (+- %.4f)\n", kept, kept_exact, sd);
  }

  sif_free_aligned(one);
  sif_free_aligned(two);
  sif_free_aligned(cov);
  free(collapse);
  free(barrier);
  free(radii);
}

#define N_K 4000

/* k^slope sampled uniformly in log k over [klo, khi]. */
static void power_law_range(
  sif_real* k, sif_real* pk, uint32_t n, double klo, double khi, double slope) {

  const double lo = log(klo), hi = log(khi);
  for (uint32_t i = 0; i < n; i++) {
    const double lk = lo + (hi - lo) * i / (n - 1.0);
    k[i] = (sif_real)exp(lk);
    pk[i] = (sif_real)pow(exp(lk), slope);
  }
}

static void power_law(sif_real* k, sif_real* pk, double slope) {
  power_law_range(k, pk, N_K, 1e-8, 1e3, slope);
}

/* Worst relative departure of `a` from `b`, entry by entry. */
static double worst_rel(const double* a, const double* b, uint32_t n) {

  double worst = 0.0;
  for (uint32_t i = 0; i < n; i++) {
    const double rel = fabs(a[i] - b[i]) / b[i];
    if (rel > worst)
      worst = rel;
  }
  return worst;
}

/*
 * <(d delta / dS)^2> and sigma at `radii`, from a k^-2 table of `nk` points
 * running up to `khi`. Zero on failure, so the caller reports it once.
 */
static int deriv_from_table(uint32_t nk, double khi, const sif_real* radii,
  uint32_t n, double* dvar, double* sig) {

  sif_real* k = malloc(nk * sizeof(sif_real));
  sif_real* pk = malloc(nk * sizeof(sif_real));
  sif_real* s = malloc(n * sizeof(sif_real));

  if (!k || !pk || !s) {
    free(k);
    free(pk);
    free(s);
    return 0;
  }

  power_law_range(k, pk, nk, 1e-8, khi, -2.0);

  double* cov =
    sif_delta_covariance_pk(k, pk, nk, radii, n, s, NULL, dvar, SIF_DEFAULT);
  const int ok = (cov != NULL);

  if (ok) {
    for (uint32_t i = 0; i < n; i++)
      sig[i] = (double)s[i];
  }

  sif_free_aligned(cov);
  free(s);
  free(pk);
  free(k);
  return ok;
}

/*
 * The check the whole covariance design rests on.
 *
 * S(R, R) is the definition of sigma_0^2(R), so the diagonal has to reproduce
 * what sif_delta_moments_pk already computes. Because both use the same window
 * and the same trapezoid in log k, that agreement is to rounding rather than to
 * quadrature accuracy -- which turns a vague "roughly consistent" into an
 * assertion sharp enough to catch a real defect, and validates the new code
 * against a module that is already independently tested.
 */
static void test_covariance_diagonal(void) {
  printf("covariance diagonal vs sigma_0 from the moments\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  power_law(k, pk, -2.0);

  const uint32_t n = 24;
  sif_real* radii = log_radii(n, 1.0, 40.0);
  sif_real* sigma = malloc(n * sizeof(sif_real));

  const sif_option windows[2] = {
    SIF_DELTA_FILTER_TOP_HAT, SIF_DELTA_FILTER_GAUSSIAN};
  const char* names[2] = {"top-hat", "Gaussian"};

  for (int w = 0; w < 2; w++) {
    double* cov = sif_delta_covariance_pk(
      k, pk, N_K, radii, n, sigma, NULL, NULL, windows[w]);
    sif_delta_moments_t* m =
      sif_delta_moments_pk(k, pk, N_K, radii, n, 0, windows[w]);

    CHECK(cov && m, "%s: covariance or moments returned NULL", names[w]);

    if (cov && m) {
      const sif_real* s0 = sif_delta_moments_sigma(m, 0);
      double worst = 0.0, worst_sigma = 0.0;

      for (uint32_t i = 0; i < n; i++) {
        const double expect = (double)s0[i] * (double)s0[i];
        const double got = cov[SIF_COV_INDEX(i, i)];
        const double rel = fabs(got - expect) / expect;
        if (rel > worst)
          worst = rel;

        /* And the out-param is the sqrt of that same diagonal. */
        const double srel =
          fabs((double)sigma[i] - (double)s0[i]) / (double)s0[i];
        if (srel > worst_sigma)
          worst_sigma = srel;
      }

      /* Loose enough for the float round-trip through sigma_0, tight enough
       * that a different quadrature could not pass. */
      CHECK(worst < 1e-6,
        "%s: the covariance diagonal departs from sigma_0^2 by %.3e", names[w],
        worst);
      CHECK(worst_sigma < 1e-6,
        "%s: the sigma out-param departs from sigma_0 by %.3e", names[w],
        worst_sigma);
      printf("  %-8s diagonal %.2e, sigma out-param %.2e\n", names[w], worst,
        worst_sigma);
    }

    sif_free_aligned(cov);
    sif_delta_moments_free(m);
  }

  free(sigma);
  free(radii);
  free(k);
  free(pk);
}

/*
 * Two properties that hold whatever the quadrature does.
 *
 * Cauchy-Schwarz is necessary for any covariance and catches a packed-index or
 * transposition bug, which is the likeliest defect in a triangular layout. And
 * for P(k) ~ k^n the covariance is homogeneous of degree -(3+n): R enters only
 * through kR, so scaling every radius by lambda scales the whole matrix by a
 * constant, exactly, for any window. That is the only check here that
 * exercises the off-diagonals against an analytic property.
 */
static void test_covariance_properties(void) {
  printf("covariance invariants\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  const double slope = -2.0;
  power_law(k, pk, slope);

  const uint32_t n = 20;
  sif_real* radii = log_radii(n, 4.0, 20.0);
  sif_real* scaled = malloc(n * sizeof(sif_real));
  const double lambda = 2.0;
  for (uint32_t i = 0; i < n; i++)
    scaled[i] = (sif_real)(lambda * (double)radii[i]);

  double* a = sif_delta_covariance_pk(
    k, pk, N_K, radii, n, NULL, NULL, NULL, SIF_DEFAULT);
  double* b = sif_delta_covariance_pk(
    k, pk, N_K, scaled, n, NULL, NULL, NULL, SIF_DEFAULT);

  CHECK(a && b, "the covariance returned NULL");

  if (a && b) {
    /* Cauchy-Schwarz. */
    double worst_cs = 0.0;
    for (uint32_t i = 0; i < n; i++)
      for (uint32_t j = 0; j <= i; j++) {
        const double bound =
          sqrt(a[SIF_COV_INDEX(i, i)] * a[SIF_COV_INDEX(j, j)]);
        const double excess = fabs(a[SIF_COV_INDEX(i, j)]) / bound - 1.0;
        if (excess > worst_cs)
          worst_cs = excess;
      }
    CHECK(worst_cs < 1e-12,
      "an off-diagonal exceeds sqrt(S_ii S_jj) by a relative %.3e", worst_cs);

    /* Self-similarity: every entry scales by the same lambda^-(3+n). */
    const double expect = pow(lambda, -(3.0 + slope));
    double worst_ss = 0.0;
    for (uint32_t i = 0; i < n; i++)
      for (uint32_t j = 0; j <= i; j++) {
        const double ratio = b[SIF_COV_INDEX(i, j)] / a[SIF_COV_INDEX(i, j)];
        const double rel = fabs(ratio - expect) / expect;
        if (rel > worst_ss)
          worst_ss = rel;
      }
    CHECK(worst_ss < 2e-3,
      "scaling the radii by %g did not scale the covariance by %g; worst "
      "relative departure %.3e",
      lambda, expect, worst_ss);

    printf("  Cauchy-Schwarz slack %.2e, self-similarity %.2e (expect ratio "
           "%.4f)\n",
      worst_cs, worst_ss, expect);

    /*
     * And it must factorise. The Gram accumulation makes it positive
     * semi-definite by construction, so this is not a hope but an assertion
     * that the construction is what it claims to be.
     */
    sif_ep_factor_t f;
    sif__ep_factor_init(&f, n);
    CHECK(sif__ep_cholesky(&f, a, radii, n) == SIF_OK,
      "a covariance built from a positive P(k) failed to factorise");
    sif__ep_factor_free(&f);
  }

  sif_free_aligned(a);
  sif_free_aligned(b);
  free(scaled);
  free(radii);
  free(k);
  free(pk);
}

/* --- The barrier --- */

/*
 * The derivative variance, <(d delta / dS)^2>, and the dimensionless quantity
 * it exists to serve:
 *
 *     Gamma^2 = 1 / (4 S <(d delta / dS)^2>)
 *
 * which is the squared correlation between the walk and its own derivative.
 *
 * The point of computing this under the integral rather than differencing the
 * covariance is that the differenced form converges only at second order in
 * the radius spacing, so it reports a property of the caller's grid rather
 * than of the field. All three checks below are about exactly that:
 *
 *   - Gamma^2 is bounded in (0, 1] by Cauchy-Schwarz, since <delta delta'> is
 *     identically 1/2 whatever the spectrum
 *   - for a power-law spectrum the walk is self-similar, so Gamma^2 must not
 *     depend on R at all. No quadrature enters that statement, which makes it
 *     the sharpest available assertion
 *   - the differenced form has to converge TO this one, at second order, or
 *     the two are not computing the same thing
 */
static void test_deriv_variance(void) {
  printf("derivative variance and Gamma^2\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  power_law(k, pk, -2.0);

  /* --- self-similarity, and the bound --- */
  {
    const uint32_t n = 24;
    sif_real* radii = log_radii(n, 2.0, 30.0);
    sif_real* sigma = malloc(n * sizeof(sif_real));
    double* dvar = malloc(n * sizeof(double));

    double* cov = sif_delta_covariance_pk(
      k, pk, N_K, radii, n, sigma, NULL, dvar, SIF_DEFAULT);
    CHECK(cov != NULL, "the covariance returned NULL");

    if (cov) {
      double g_min = 1e300, g_max = -1e300;
      int out_of_range = 0;

      for (uint32_t i = 0; i < n; i++) {
        const double S = (double)sigma[i] * (double)sigma[i];
        const double g2 = 1.0 / (4.0 * S * dvar[i]);
        if (!(g2 > 0.0 && g2 <= 1.0))
          out_of_range++;
        if (g2 < g_min)
          g_min = g2;
        if (g2 > g_max)
          g_max = g2;
      }

      CHECK(out_of_range == 0,
        "Gamma^2 left (0, 1] at %u of %u radii; <delta delta'> is 1/2 exactly, "
        "so Cauchy-Schwarz forbids it",
        out_of_range, n);

      /*
       * Self-similar, so the spread is quadrature error and nothing else. It
       * bottoms out around 7e-4 and does NOT improve with more k samples:
       * <(d delta / dR)^2> weights the integrand by k^4, which pushes its
       * support to where the top-hat oscillates fastest, and past a point the
       * trapezoid is aliasing those oscillations rather than resolving them.
       * sif_delta_covariance_pk now reports that directly -- it warns when
       * more than a tenth of this integral comes from samples too widely
       * spaced to resolve the oscillation -- and the block at the end of this
       * test pins the behaviour the warning exists for. The bound here is set
       * to catch a real defect while sitting above that floor.
       */
      const double spread = (g_max - g_min) / g_max;
      CHECK(spread < 3e-3,
        "Gamma^2 varies by a relative %.3e across the radii of a power-law "
        "spectrum, which is self-similar and must give a constant",
        spread);

      printf("  power law: Gamma^2 = %.6f, spread %.2e over %u radii\n", g_max,
        spread, n);
    }

    sif_free_aligned(cov);
    free(dvar);
    free(sigma);
    free(radii);
  }

  /*
   * The property the exact form exists for: it does not depend on how finely
   * the caller sampled `radii`, and the finite difference it replaces does.
   *
   * The fine grid is chosen so that every fourth of its radii coincides with a
   * coarse one, which makes the comparison exact rather than interpolated.
   */
  {
    const uint32_t n_c = 40;
    const uint32_t n_f = 4 * (n_c - 1) + 1; /* fine[4i] == coarse[i] */

    sif_real* rc = log_radii(n_c, 2.0, 30.0);
    sif_real* rf = log_radii(n_f, 2.0, 30.0);
    sif_real* sc = malloc(n_c * sizeof(sif_real));
    sif_real* sf = malloc(n_f * sizeof(sif_real));
    double* dc = malloc(n_c * sizeof(double));
    double* df = malloc(n_f * sizeof(double));

    double* cc =
      sif_delta_covariance_pk(k, pk, N_K, rc, n_c, sc, NULL, dc, SIF_DEFAULT);
    double* cf =
      sif_delta_covariance_pk(k, pk, N_K, rf, n_f, sf, NULL, df, SIF_DEFAULT);

    CHECK(cc && cf, "the covariance returned NULL");

    if (cc && cf) {
      double worst_exact = 0.0, worst_fd = 0.0;

      for (uint32_t i = 1; i + 1 < n_c; i++) {
        const uint32_t j = 4 * i;

        /* The exact form, coarse against fine at the same radius. */
        const double rel = fabs(dc[i] - df[j]) / df[j];
        if (rel > worst_exact)
          worst_exact = rel;

        /* The differenced form on the coarse grid, against the exact value. */
        const double Sp = (double)sc[i + 1] * (double)sc[i + 1];
        const double Sm = (double)sc[i - 1] * (double)sc[i - 1];
        const double h = Sp - Sm;
        const double fd =
          (Sp + Sm - 2.0 * cc[SIF_COV_INDEX(i + 1, i - 1)]) / (h * h);

        const double rel_fd = fabs(fd - dc[i]) / dc[i];
        if (rel_fd > worst_fd)
          worst_fd = rel_fd;
      }

      CHECK(worst_exact < 2e-3,
        "the derivative variance moved by a relative %.3e when the radius grid "
        "was refined 4x; it is supposed to be a property of the field, not of "
        "the grid",
        worst_exact);

      /*
       * And the converse, which is why this parameter exists at all. The
       * stencil is only first order here whatever the spacing -- the
       * covariance carries a |S1 - S2|^3 term across its diagonal, so the
       * leading error of a mixed second difference does not cancel -- and at
       * a realistic radius count it is wrong by percent. If this check ever
       * starts failing because the two agree, the exact path has probably
       * been quietly replaced by a difference.
       */
      CHECK(worst_fd > 20.0 * worst_exact,
        "the differenced derivative variance is within %.3e of the exact one, "
        "against the exact form's own %.3e grid drift; the two are not "
        "supposed to be this close at %u radii",
        worst_fd, worst_exact, n_c);

      printf("  grid refinement 4x: exact moves %.2e, finite difference is "
             "%.2e off\n",
        worst_exact, worst_fd);
    }

    sif_free_aligned(cc);
    sif_free_aligned(cf);
    free(df);
    free(dc);
    free(sf);
    free(sc);
    free(rf);
    free(rc);
  }

  /*
   * The other grid the answer must not depend on: the P(k) table itself.
   *
   * <(d delta / dR)^2> is far more exposed to it than the covariance is. For a
   * top-hat, dW/dR goes as sin(kR) / k at large k, so its integrand is
   * P(k) sin^2(kR) with nothing from the window damping it, where the one
   * behind sigma^2 carries a further W(kR)^2 ~ 1 / (kR)^4. That leaves two
   * distinct ways to get it wrong -- a table that stops too low in k, and one
   * sampled too coarsely to resolve the oscillation -- and in both the
   * quantity everyone checks, sigma, sails through untouched. Verza et al.
   * (2024), appendix A, is why this matters here: Gamma_dd = S <(d delta /
   * dS)^2> - 1/4 is the whole of the slope scatter in the up-crossing rate,
   * so an error of a few per cent here is an error of a few per cent in the
   * multiplicity function.
   *
   * sif_delta_covariance_pk warns about both. This suite runs at
   * SIF_LOG_LEVEL_ERROR, so nothing is asserted about the warnings themselves;
   * what is pinned here is the numerical behaviour they are calibrated
   * against, which is the part that would break silently.
   */
  {
    const uint32_t n = 24;
    sif_real* radii = log_radii(n, 2.0, 30.0);

    double* d_ref = malloc(n * sizeof(double));
    double* d_own = malloc(n * sizeof(double));
    double* d_short = malloc(n * sizeof(double));
    double* d_coarse = malloc(n * sizeof(double));
    double* s_ref = malloc(n * sizeof(double));
    double* s_own = malloc(n * sizeof(double));
    double* s_short = malloc(n * sizeof(double));
    double* s_coarse = malloc(n * sizeof(double));

    /* Two decades further out in k and four times finer than anything below. */
    const int ok = deriv_from_table(16000, 1e5, radii, n, d_ref, s_ref) &&
                   deriv_from_table(N_K, 1e3, radii, n, d_own, s_own) &&
                   deriv_from_table(N_K, 1e1, radii, n, d_short, s_short) &&
                   deriv_from_table(250, 1e3, radii, n, d_coarse, s_coarse);

    CHECK(ok, "the covariance returned NULL for one of the k tables");

    if (ok) {
      /* First, that the table the rest of this file uses is itself adequate. */
      const double own = worst_rel(d_own, d_ref, n);
      CHECK(own < 3e-3,
        "the derivative variance from the %d-point table of this test moved by "
        "a relative %.3e against a table two decades longer and four times "
        "finer; the tests above are being run on a k grid that no longer "
        "resolves it",
        N_K, own);

      /*
       * Truncation. Stopping at k = 10 rather than 1e3 costs about 8% on the
       * derivative variance and 5e-5 on sigma -- three orders of magnitude
       * apart, which is exactly why sigma's own high-k diagnostic cannot be
       * relied on to cover this one.
       */
      const double d_t = worst_rel(d_short, d_ref, n);
      const double s_t = worst_rel(s_short, s_ref, n);

      CHECK(d_t > 2e-2 && d_t > 100.0 * s_t,
        "cutting the k table at 10 moved the derivative variance by %.3e and "
        "sigma by %.3e; the derivative variance is supposed to be the "
        "sensitive "
        "one, and if it no longer is, this integral is not being computed the "
        "way the up-crossing rate needs",
        d_t, s_t);

      /*
       * Aliasing. Same k range, 250 points instead of 4000: dlnk = 0.10, which
       * leaves about a tenth of the integral on samples spaced more than a
       * quarter period apart. Costs 2.5% on the derivative variance against
       * 1.4e-5 on sigma. Note the failure does not look like truncation --
       * refining the grid makes the value oscillate rather than approach a
       * limit, because each sample reports a phase.
       */
      const double d_a = worst_rel(d_coarse, d_ref, n);
      const double s_a = worst_rel(s_coarse, s_ref, n);

      CHECK(d_a > 1e-2 && d_a > 100.0 * s_a,
        "coarsening the k table to 250 points moved the derivative variance by "
        "%.3e and sigma by %.3e; the sin(kR) oscillation is supposed to be "
        "aliased at this spacing, and the warning that says so is calibrated "
        "against it",
        d_a, s_a);

      printf("  k table: own %.2e, truncated %.2e (sigma %.1e), coarse %.2e "
             "(sigma %.1e)\n",
        own, d_t, s_t, d_a, s_a);
    }

    free(s_coarse);
    free(s_short);
    free(s_own);
    free(s_ref);
    free(d_coarse);
    free(d_short);
    free(d_own);
    free(d_ref);
    free(radii);
  }

  free(pk);
  free(k);
}

static void test_barrier_smt(void) {
  printf("Sheth-Mo-Tormen barrier\n");

  const uint32_t n = 16;
  sif_real* sigma = malloc(n * sizeof(sif_real));
  for (uint32_t i = 0; i < n; i++)
    sigma[i] = (sif_real)(0.1 * pow(30.0, (double)i / (n - 1.0)));

  /* gamma = 0 collapses the bracket to 1 + 1. */
  sif_real* flat = sif_ep_barrier_smt(sigma, n, 0.7f, 0.4f, 0.0f);
  CHECK(flat != NULL, "the barrier returned NULL");
  if (flat) {
    double worst = 0.0;
    for (uint32_t i = 0; i < n; i++) {
      const double rel = fabs((double)flat[i] - 1.4) / 1.4;
      if (rel > worst)
        worst = rel;
    }
    CHECK(
      worst < 1e-6, "gamma = 0 did not give a constant 2 alpha (%.3e)", worst);
  }

  /* With gamma > 0 the barrier falls as sigma rises, towards alpha. */
  const double alpha = 0.7;
  sif_real* moving = sif_ep_barrier_smt(sigma, n, (sif_real)alpha, 0.4f, 0.87f);
  if (moving) {
    int monotone = 1;
    for (uint32_t i = 1; i < n; i++)
      if (!(moving[i] < moving[i - 1]))
        monotone = 0;
    CHECK(monotone,
      "the barrier is not decreasing in sigma; the sign of gamma is inverted");
    CHECK((double)moving[n - 1] > alpha,
      "the barrier fell below alpha, which it approaches from above");
    CHECK(((double)moving[n - 1] - alpha) / alpha < 0.2,
      "the barrier has not approached alpha at the largest sigma");

    /* Against the closed form, at one point, spelled out. */
    const uint32_t mid = n / 2;
    const double expect = alpha * (1.0 + pow(0.4 / (double)sigma[mid], 0.87));
    CHECK(fabs((double)moving[mid] - expect) / expect < 1e-6,
      "barrier at sigma=%g is %g, expected %g", (double)sigma[mid],
      (double)moving[mid], expect);

    printf("  sigma %.3f -> B %.4f, sigma %.3f -> B %.4f (alpha = %.2f)\n",
      (double)sigma[0], (double)moving[0], (double)sigma[n - 1],
      (double)moving[n - 1], alpha);
  }

  /* Guards. */
  sif_real* bad;
  bad = sif_ep_barrier_smt(NULL, n, 0.7f, 0.4f, 0.87f);
  CHECK(bad == NULL, "a NULL sigma was accepted");
  sif_free_aligned(bad);

  bad = sif_ep_barrier_smt(sigma, n, -0.7f, 0.4f, 0.87f);
  CHECK(bad == NULL, "a negative alpha was accepted");
  sif_free_aligned(bad);

  bad = sif_ep_barrier_smt(sigma, n, 0.7f, -0.4f, 0.87f);
  CHECK(bad == NULL,
    "a negative beta was accepted; (beta/sigma)^gamma is not real there");
  sif_free_aligned(bad);

  sif_free_aligned(flat);
  sif_free_aligned(moving);
  free(sigma);
}

/*
 * The whole pipeline, end to end: P(k) to covariance to sigma to barrier to
 * multiplicity. Not a precision test -- each stage has its own above -- but the
 * one check that the pieces actually compose, with the units and orderings
 * they each claim.
 */
static void test_pipeline(void) {
  printf("P(k) -> covariance -> sigma -> barrier -> multiplicity\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  power_law(k, pk, -2.0);

  /* Normalize so sigma lands where a barrier of order unity does something. */
  {
    const sif_real eight[1] = {8.0f};
    sif_real s8[1];
    double* c = sif_delta_covariance_pk(
      k, pk, N_K, eight, 1, s8, NULL, NULL, SIF_DEFAULT);
    if (c) {
      const double scale = (0.8 / (double)s8[0]) * (0.8 / (double)s8[0]);
      for (uint32_t i = 0; i < N_K; i++)
        pk[i] = (sif_real)((double)pk[i] * scale);
      sif_free_aligned(c);
    }
  }

  const uint32_t n = 40;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(400000);

  sif_real* radii = log_radii(n, 1.0, 30.0);
  sif_real* sigma = malloc(n * sizeof(sif_real));

  double* cov = sif_delta_covariance_pk(
    k, pk, N_K, radii, n, sigma, NULL, NULL, SIF_DEFAULT);
  CHECK(cov != NULL, "the covariance returned NULL");

  sif_real* barrier =
    cov ? sif_ep_barrier_smt(sigma, n, 0.3f, 0.2f, 0.87f) : NULL;
  CHECK(barrier != NULL, "the barrier returned NULL");

  if (cov && barrier) {
    /* sigma must fall with radius for a red spectrum. */
    int falling = 1;
    for (uint32_t i = 1; i < n; i++)
      if (!(sigma[i] < sigma[i - 1]))
        falling = 0;
    CHECK(falling, "sigma does not decrease with radius");

    sif_real* f = sif_ep_multiplicity_function(
      radii, n, cov, barrier, NULL, n_paths, 1234u, NULL, SIF_DEFAULT);
    CHECK(f != NULL, "the multiplicity returned NULL on the real pipeline");

    if (f) {
      int any = 0, negative = 0;
      double integral = 0.0;
      for (uint32_t i = 0; i + 1 < n; i++) {
        if (f[i] > 0.0f)
          any = 1;
        if (f[i] < 0.0f)
          negative = 1;
        integral += (double)f[i] * ((double)radii[i + 1] - (double)radii[i]);
      }
      CHECK(any, "the multiplicity is identically zero across every bin");
      CHECK(!negative, "the multiplicity went negative");
      CHECK(integral <= 1.0,
        "the multiplicity integrates to %.4f, above the one path per path it "
        "can possibly represent",
        integral);
      printf("  sigma %.3f..%.3f, B %.3f..%.3f, crossing fraction %.3f\n",
        (double)sigma[n - 1], (double)sigma[0], (double)barrier[n - 1],
        (double)barrier[0], integral);
      sif_free_aligned(f);
    }
  }

  sif_free_aligned(cov);
  sif_free_aligned(barrier);
  free(sigma);
  free(radii);
  free(k);
  free(pk);
}

/*
 * The semi-analytic up-crossing baseline, against the Monte Carlo it
 * approximates.
 *
 * This is the only caller of sif__ep_features_fill and
 * sif__ep_multiplicity_upcrossing in the tree -- the emulator reaches the
 * baseline through the diagonal entry point instead -- so without this the
 * reference the whole emulator corrects would never be evaluated at all.
 *
 * The up-crossing rate is exact only for a high barrier, where a first
 * crossing and any crossing coincide -- keeping the exact scale dependence of
 * <(d delta / dS)^2>, as Verza et al. (2024) eq. (3.15) does and this baseline
 * follows, tightens it but does not remove the approximation. The tolerance
 * below is therefore loose on purpose: what is
 * being pinned is that the baseline is the right shape and the right order of
 * magnitude, not that it agrees to per cent.
 */
static void test_upcrossing_baseline(void) {
  printf("up-crossing baseline vs the Monte Carlo\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  power_law(k, pk, -2.0);

  {
    const sif_real eight[1] = {8.0f};
    sif_real s8[1];
    double* c = sif_delta_covariance_pk(
      k, pk, N_K, eight, 1, s8, NULL, NULL, SIF_DEFAULT);
    if (c) {
      const double scale = (0.8 / (double)s8[0]) * (0.8 / (double)s8[0]);
      for (uint32_t i = 0; i < N_K; i++)
        pk[i] = (sif_real)((double)pk[i] * scale);
      sif_free_aligned(c);
    }
  }

  const uint32_t n = 40;
  const uint64_t n_paths = (uint64_t)SIF_TEST_SCALE(400000);

  sif_real* radii = log_radii(n, 1.0, 30.0);
  sif_real* sigma = malloc(n * sizeof(sif_real));
  double* dv = malloc(n * sizeof(double));

  double* cov =
    sif_delta_covariance_pk(k, pk, N_K, radii, n, sigma, NULL, dv, SIF_DEFAULT);
  CHECK(cov != NULL, "the covariance returned NULL");

  /* A tall barrier, which is the regime the approximation is exact in. */
  sif_real* barrier =
    cov ? sif_ep_barrier_smt(sigma, n, 1.2f, 0.4f, 0.87f) : NULL;
  CHECK(barrier != NULL, "the barrier returned NULL");

  if (cov && barrier) {
    sif_ep_features_t f;
    CHECK(sif__ep_features_init(&f, n) == SIF_OK, "features allocation failed");

    /* The exact derivative variance, so the baseline is not measuring the
     * radius grid. The NULL fallback is exercised separately below. */
    CHECK(sif__ep_features_fill(&f, radii, n, cov, barrier, dv) == SIF_OK,
      "the local description could not be built");

    /* gamma2 is a squared correlation and lives in (0, 1] by
     * Cauchy-Schwarz -- the same inequality fill_core checks. */
    int gamma_ok = 1, rate_ok = 1;
    for (uint32_t i = 0; i < n; i++) {
      if (!(f.gamma2[i] > 0.0 && f.gamma2[i] <= 1.0))
        gamma_ok = 0;
      if (!(f.f_up[i] >= 0.0))
        rate_ok = 0;
    }
    CHECK(gamma_ok, "gamma2 left (0, 1]");
    CHECK(rate_ok, "the up-crossing rate went negative");

    sif_real* base = sif__ep_multiplicity_upcrossing(&f, radii, n);
    CHECK(base != NULL, "the baseline multiplicity returned NULL");

    sif_real* mc = sif_ep_multiplicity_function(
      radii, n, cov, barrier, NULL, n_paths, 4321u, NULL, SIF_DEFAULT);
    CHECK(mc != NULL, "the Monte Carlo returned NULL");

    if (base && mc) {
      double int_base = 0.0, int_mc = 0.0;
      for (uint32_t i = 0; i + 1 < n; i++) {
        const double dr = (double)radii[i + 1] - (double)radii[i];
        int_base += (double)base[i] * dr;
        int_mc += (double)mc[i] * dr;
      }

      CHECK(int_base > 0.0, "the baseline is identically zero");
      CHECK(int_base <= 1.0,
        "the baseline integrates to %.4f, above the one crossing per path it "
        "can represent",
        int_base);

      /* The hazard construction is what bounds this: 1 - exp(-Lambda) cannot
       * leave [0, 1] however the rate behaves. */
      int negative = 0;
      for (uint32_t i = 0; i + 1 < n; i++)
        if (base[i] < 0.0f)
          negative = 1;
      CHECK(!negative, "the baseline went negative");

      const double ratio = int_mc > 0.0 ? int_base / int_mc : 0.0;
      CHECK(ratio > 0.7 && ratio < 1.3,
        "the baseline crossing fraction is %.4f against the Monte Carlo's "
        "%.4f (ratio %.3f); Musso-Sheth should be within tens of per cent "
        "here, not a factor",
        int_base, int_mc, ratio);
      printf("  baseline %.4f, Monte Carlo %.4f, ratio %.3f\n", int_base,
        int_mc, ratio);
    }

    sif_free_aligned(base);
    sif_free_aligned(mc);

    /*
     * The differenced fallback at two radii, which is the degenerate case: no
     * three-point stencil exists, so the derivative variance has to come from
     * the single available pair. The value is asserted rather than merely the
     * determinism, because a buffer left as the allocator returned it is often
     * reproducible -- freshly mapped pages are zero -- and a test that only
     * compared two runs would pass on uninitialised memory.
     */
    sif_ep_features_t g;
    CHECK(sif__ep_features_init(&g, 2) == SIF_OK, "small init failed");

    const sif_real two_r[2] = {radii[0], radii[1]};
    const sif_real two_b[2] = {barrier[0], barrier[1]};
    const double s0 = (double)sigma[0] * (double)sigma[0];
    const double s1 = (double)sigma[1] * (double)sigma[1];
    const double off = 0.5 * (double)sigma[0] * (double)sigma[1];
    double two_cov[3] = {s0, off, s1};

    const int rc = sif__ep_features_fill(&g, two_r, 2, two_cov, two_b, NULL);
    CHECK(rc == SIF_OK, "the two-radius fallback returned %d", rc);

    /* V = (S1 + S0 - 2 S(1,0)) / (S1 - S0)^2, the same one-pair difference the
     * larger grids use, and gamma2 = 1 / (4 S V) follows. */
    const double h = s1 - s0;
    const double v_expect = (s1 + s0 - 2.0 * off) / (h * h);

    for (uint32_t i = 0; i < 2; i++) {
      const double s = (i == 0) ? s0 : s1;
      const double expect = 1.0 / (4.0 * s * v_expect);
      CHECK(fabs(g.gamma2[i] - expect) < 1e-9 * expect,
        "gamma2[%u] from the two-radius fallback is %.12g, expected %.12g", i,
        g.gamma2[i], expect);
    }

    sif__ep_features_free(&g);
    sif__ep_features_free(&f);
  }

  free(dv);
  sif_free_aligned(cov);
  sif_free_aligned(barrier);
  free(sigma);
  free(radii);
  free(k);
  free(pk);
}

static void test_covariance_guards(void) {
  printf("covariance validation\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  power_law(k, pk, -2.0);

  const sif_real radii[3] = {2.0f, 8.0f, 20.0f};
  double* r;

  r = sif_delta_covariance_pk(
    NULL, pk, N_K, radii, 3, NULL, NULL, NULL, SIF_DEFAULT);
  CHECK(r == NULL, "a NULL k was accepted");
  sif_free_aligned(r);

  r =
    sif_delta_covariance_pk(k, pk, N_K, NULL, 3, NULL, NULL, NULL, SIF_DEFAULT);
  CHECK(r == NULL, "NULL radii were accepted");
  sif_free_aligned(r);

  r = sif_delta_covariance_pk(
    k, pk, N_K, radii, 0, NULL, NULL, NULL, SIF_DEFAULT);
  CHECK(r == NULL, "zero radii were accepted");
  sif_free_aligned(r);

  {
    const sif_real bad_radii[3] = {2.0f, 0.0f, 20.0f};
    r = sif_delta_covariance_pk(
      k, pk, N_K, bad_radii, 3, NULL, NULL, NULL, SIF_DEFAULT);
    CHECK(r == NULL, "a zero radius was accepted");
    sif_free_aligned(r);
  }

  {
    /* Stricter than the moments, and deliberately so: the Gram accumulation
     * takes a square root of k^3 P(k). */
    sif_real saved = pk[10];
    pk[10] = -1.0f;
    r = sif_delta_covariance_pk(
      k, pk, N_K, radii, 3, NULL, NULL, NULL, SIF_DEFAULT);
    CHECK(r == NULL, "a negative P(k) was accepted");
    sif_free_aligned(r);
    pk[10] = saved;
  }

  {
    sif_real* k_bad = malloc(N_K * sizeof(sif_real));
    memcpy(k_bad, k, N_K * sizeof(sif_real));
    k_bad[10] = k_bad[9]; /* not strictly increasing */
    r = sif_delta_covariance_pk(
      k_bad, pk, N_K, radii, 3, NULL, NULL, NULL, SIF_DEFAULT);
    CHECK(r == NULL, "a non-increasing k table was accepted");
    sif_free_aligned(r);
    free(k_bad);
  }

  printf("  all guards returned NULL\n");

  free(k);
  free(pk);
}

int main(void) {
  sif_config_t cfg = {
    .fft_config = NULL, .omp_config = NULL, .log_level = SIF_LOG_LEVEL_ERROR};
  if (sif_system_init(&cfg) != SIF_OK) {
    printf("FAIL: sif_system_init\n");
    return 1;
  }

  test_covariance_diagonal();
  test_covariance_properties();
  test_deriv_variance();
  test_barrier_smt();
  test_covariance_guards();

  test_gaussian_generator();
  test_cholesky();
  test_two_step_exact();
  test_geometric();
  test_degenerate();
  test_thread_independence();
  test_convergence();
  test_marginal_bound();
  test_binning();
  test_guards();
  test_collapse_geometric();
  test_collapse_pairing();
  test_collapse_brownian();
  test_joint_counts();
  test_pipeline();
  test_upcrossing_baseline();

  sif_system_finalise();

  if (failures) {
    printf("\n%d check(s) failed\n", failures);
    return 1;
  }

  printf("\nall excursion-set checks passed\n");
  return 0;
}
