/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Spectral moments evaluated from a model power spectrum: the continuum
 * counterpart of the grid estimator in measure/. No box, no realisation, no
 * cosmic variance -- and no FFT, which is why this side of the split carries
 * its own window rather than borrowing the filter machinery.
 */

#include "sif/model/delta_moments.h"

#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "structures/results_internal.h"
#include "utils/log_tally.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define TAG "model.delta"

/* high_k_fraction above this is reported: past it the moment is dominated by
 * the far end of the tabulated k range rather than by the spectrum. */
#define HIGH_K_WARN_LEVEL 0.1

/*
 * The sin^2(kR) in the derivative-variance integrand has period pi / R in k,
 * and a log-spaced table samples it at dk = k dlnk. Below this many samples
 * per period the trapezoid is not integrating the oscillation, it is sampling
 * its phase, and the contribution is counted as aliased. Four is the point
 * where a trapezoid stops meaning anything at all rather than a comfortable
 * margin -- what matters is the weight sitting past it, not the exact cut.
 */
#define ALIAS_MIN_SAMPLES 4.0

/*
 * Measured, not chosen for roundness. Over a CDM-like table refined from
 * dlnk = 0.59 to 0.0045, against a reference at 0.0003, taken at R = 2, 10, 50
 * and 150, the aliased fraction and the error in <(d delta / dR)^2> line up as
 *
 *     aliased      0-5%    5-10%   10-15%   15-25%   25-50%    > 50%
 *     worst error  0.04%   0.28%    0.52%    1.24%    2.98%   46.58%
 *
 * A tenth is the last band that stays under a third of a per cent; past it the
 * cost climbs quickly, and by half the integral it is several per cent. The
 * sign wanders with the phase, which is why refining the grid makes the answer
 * oscillate rather than approach a limit, and why this cannot be caught by
 * comparing two grids at random.
 */
#define ALIAS_WARN_LEVEL 0.1

/* Radii searched by sif_radius_from_peak_height, log spaced: the grid brackets
 * each root, and the bracket is then refined to PEAK_TOL in ln R. */
#define PEAK_R_MIN    0.1
#define PEAK_R_MAX    200.0
#define PEAK_N_GRID   200
#define PEAK_TOL      1e-7
#define PEAK_MAX_ITER 60

static int validate_order(uint8_t order) {
  if (order > SIF_MAX_MOMENT_ORDER) {
    SIF_LOG_ERROR(TAG, "moment order %u exceeds the maximum of %d", order,
      SIF_MAX_MOMENT_ORDER);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

/* Fourier transform of the smoothing window, as a function of x = kR. */
static inline double window(bool gaussian, double x) {
  if (gaussian)
    return exp(-0.5 * x * x);

  /* Top-hat. The series limit avoids the 0/0 at small x, where the naive form
   * loses all its significant digits. */
  if (x < 1e-4)
    return 1.0 - x * x / 10.0;
  return 3.0 * (sin(x) - x * cos(x)) / (x * x * x);
}

static int validate_pk_table(
  const sif_real* k, const sif_real* pk, uint32_t n_points) {

  if (!k || !pk || n_points < 2) {
    SIF_LOG_ERROR(TAG, "the P(k) table needs at least two samples");
    return SIF_ERR_INVALID;
  }

  for (uint32_t i = 0; i < n_points; i++) {
    if (!(k[i] > 0.0f)) {
      SIF_LOG_ERROR(TAG,
        "k[%u] is %g; the quadrature runs in log k, so all wavenumbers must be "
        "strictly positive",
        i, (double)k[i]);
      return SIF_ERR_INVALID;
    }
    if (i > 0 && !(k[i] > k[i - 1])) {
      SIF_LOG_ERROR(TAG, "k is not strictly increasing at index %u", i);
      return SIF_ERR_INVALID;
    }
  }

  return SIF_OK;
}

/*
 * Integrals of k^(2j+2) P(k) W^2(kR) for j < n_moments, as a trapezoid in log k
 * (the factor k of the change of variable included, 1 / 2 pi^2 not). high gets
 * the part from above half the last tabulated k.
 */
static void moment_integrals(const sif_real* k, const sif_real* pk,
  uint32_t n_points, bool gaussian, double R, uint8_t n_moments, double* total,
  double* high) {

  const double k_high = 0.5 * (double)k[n_points - 1];
  double prev[SIF_MAX_MOMENT_ORDER + 1] = {0.0};

  for (uint8_t j = 0; j < n_moments; j++)
    total[j] = high[j] = 0.0;

  for (uint32_t i = 0; i < n_points; i++) {
    const double ki = (double)k[i];
    const double w = window(gaussian, ki * R);

    /* k^2 * P(k) * W^2, times the k from d(ln k); the k^(2j) weight is
     * folded in one order at a time below. */
    const double base = ki * ki * ki * (double)pk[i] * w * w;
    const double dlnk = i > 0 ? log(ki) - log((double)k[i - 1]) : 0.0;

    double k2j = 1.0;
    for (uint8_t j = 0; j < n_moments; j++) {
      const double f = base * k2j;

      if (i > 0) {
        const double piece = 0.5 * (f + prev[j]) * dlnk;
        total[j] += piece;
        if (ki > k_high)
          high[j] += piece;
      }

      prev[j] = f;
      k2j *= ki * ki;
    }
  }
}

sif_delta_moments_t* sif_delta_moments_pk(const sif_real* k, const sif_real* pk,
  uint32_t n_points, const sif_real* radii, uint32_t n_radii, uint8_t order,
  sif_option opt) {

  if (!radii || n_radii == 0) {
    SIF_LOG_ERROR(TAG, "invalid arguments to sif_delta_moments_pk");
    return NULL;
  }

  if (validate_order(order) != SIF_OK)
    return NULL;

  if (validate_pk_table(k, pk, n_points) != SIF_OK)
    return NULL;

  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] > 0.0f)) {
      SIF_LOG_ERROR(
        TAG, "radius %u is %g, must be strictly positive", i, (double)radii[i]);
      return NULL;
    }
  }

  const bool gaussian =
    (opt & SIF__DELTA_FILTER_MASK) == SIF_DELTA_FILTER_GAUSSIAN;

  sif_delta_moments_t* m = sif__delta_moments_alloc(n_radii, order);
  if (!m)
    return NULL;

  memcpy(m->radii, radii, (size_t)n_radii * sizeof(sif_real));

  SIF_LOG_INFO(TAG,
    "sigma_0..sigma_%u: %u radii from a %u-point P(k) (%s window)", order,
    n_radii, n_points, gaussian ? "Gaussian" : "top-hat");

  /* sigma_j^2 = (1 / 2 pi^2) integral dk k^(2j+2) P(k) W^2(kR).
   *
   * Quadratured as a trapezoid in log k, since P(k) tables are sampled that
   * way and a linear-k trapezoid would badly under-resolve the low-k decade.
   * The change of variable contributes the extra factor of k. */
  const double prefactor = 1.0 / (2.0 * SIF_PI * SIF_PI);
  const uint8_t n_moments = m->n_moments;

#pragma omp parallel for schedule(static)
  for (uint32_t r = 0; r < n_radii; r++) {
    const double R = (double)radii[r];

    double total[SIF_MAX_MOMENT_ORDER + 1];
    double high[SIF_MAX_MOMENT_ORDER + 1];
    moment_integrals(k, pk, n_points, gaussian, R, n_moments, total, high);

    for (uint8_t j = 0; j < n_moments; j++) {
      const double s = total[j] * prefactor;
      const size_t at = m->offsets[j] + r;

      m->sigma[at] = (sif_real)(s > 0.0 ? sqrt(s) : 0.0);
      m->high_k_fraction[at] =
        (sif_real)(total[j] > 0.0 ? high[j] / total[j] : 0.0);
    }
  }

  /* The diagnostics run outside the parallel region, so a caller comparing two
   * runs sees the same warnings in the same order rather than in whatever
   * order the threads happened to finish. */
  for (uint8_t j = 0; j < n_moments; j++) {
    sif_log_tally_t zero = {0}, high_k = {0};
    for (uint32_t r = 0; r < n_radii; r++) {
      const size_t at = m->offsets[j] + r;
      if (m->sigma[at] <= 0.0f)
        sif__log_tally_add(&zero, (double)radii[r], 0.0);
      if (m->high_k_fraction[at] > HIGH_K_WARN_LEVEL)
        sif__log_tally_add(
          &high_k, (double)radii[r], (double)m->high_k_fraction[at]);
    }
    if (zero.n)
      SIF_LOG_WARNING(TAG,
        "sigma_%u: integrated to zero at %u of %u radii, R from %g to %g; "
        "check that the P(k) table covers the relevant scales",
        j, zero.n, n_radii, zero.r_min, zero.r_max);
    if (high_k.n)
      SIF_LOG_WARNING(TAG,
        "sigma_%u: up to %.1f%% of the integral from the top half of the "
        "tabulated k range at %u of %u radii, R from %g to %g; the table is "
        "truncating the moment",
        j, 100.0 * high_k.worst, high_k.n, n_radii, high_k.r_min, high_k.r_max);
  }

  return m;
}

/* --- Radius of a peak height --- */

/* sigma_0(R), as sif_delta_moments_pk computes it before rounding. */
static double sigma_at(const sif_real* k, const sif_real* pk, uint32_t n_points,
  bool gaussian, double R, double* high_k_fraction) {

  double total, high;
  moment_integrals(k, pk, n_points, gaussian, R, 1, &total, &high);

  if (high_k_fraction)
    *high_k_fraction = total > 0.0 ? high / total : 0.0;

  return total > 0.0 ? sqrt(total / (2.0 * SIF_PI * SIF_PI)) : 0.0;
}

int sif_sigma_pk(const sif_real* k, const sif_real* pk, uint32_t n_points,
  const sif_real* radii, uint32_t n_radii, sif_real* sigma_out,
  sif_option opt) {

  if (!radii || n_radii == 0 || !sigma_out) {
    SIF_LOG_ERROR(TAG, "invalid arguments to sif_sigma_pk");
    return SIF_ERR_INVALID;
  }

  if (validate_pk_table(k, pk, n_points) != SIF_OK)
    return SIF_ERR_INVALID;

  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] > 0.0f)) {
      SIF_LOG_ERROR(
        TAG, "radius %u is %g, must be strictly positive", i, (double)radii[i]);
      return SIF_ERR_INVALID;
    }
  }

  const bool gaussian =
    (opt & SIF__DELTA_FILTER_MASK) == SIF_DELTA_FILTER_GAUSSIAN;

  /* Warnings are tallied under a lock rather than from a stored array; the
   * tally keeps only a count and extrema, so the order does not matter. */
  sif_log_tally_t zero = {0}, high_k = {0};

#pragma omp parallel for schedule(static) if (n_radii > 1)
  for (uint32_t r = 0; r < n_radii; r++) {
    double fraction;
    const double s =
      sigma_at(k, pk, n_points, gaussian, (double)radii[r], &fraction);
    sigma_out[r] = (sif_real)s;

    if (!(s > 0.0) || fraction > HIGH_K_WARN_LEVEL) {
#pragma omp critical(sif_sigma_pk_tally)
      sif__log_tally_add(
        s > 0.0 ? &high_k : &zero, (double)radii[r], fraction);
    }
  }

  if (zero.n)
    SIF_LOG_WARNING(TAG,
      "sigma: integrated to zero at %u of %u radii, R from %g to %g; check "
      "that the P(k) table covers the relevant scales",
      zero.n, n_radii, zero.r_min, zero.r_max);
  if (high_k.n)
    SIF_LOG_WARNING(TAG,
      "sigma: up to %.1f%% of sigma^2 from the top half of the tabulated k "
      "range at %u of %u radii, R from %g to %g; the table is truncating the "
      "moment",
      100.0 * high_k.worst, high_k.n, n_radii, high_k.r_min, high_k.r_max);

  return SIF_OK;
}

/* Root of ln sigma(R) = ln target in [lo, hi] (in ln R), by the Illinois
 * variant of regula falsi. f_lo >= 0 >= f_hi are the values at the ends. */
static double refine_radius(const sif_real* k, const sif_real* pk,
  uint32_t n_points, bool gaussian, double target, double lo, double hi,
  double f_lo, double f_hi) {

  double x = 0.5 * (lo + hi);
  int side = 0;

  for (int it = 0; it < PEAK_MAX_ITER; it++) {
    const double previous = x;
    x = (f_lo != f_hi) ? lo - f_lo * (hi - lo) / (f_hi - f_lo)
                       : 0.5 * (lo + hi);
    if (it > 0 && fabs(x - previous) < PEAK_TOL)
      break;

    const double s = sigma_at(k, pk, n_points, gaussian, exp(x), NULL);
    const double f = log(s / target);

    if (f > 0.0) {
      lo = x;
      f_lo = f;
      if (side == -1)
        f_hi *= 0.5;
      side = -1;
    } else if (f < 0.0) {
      hi = x;
      f_hi = f;
      if (side == 1)
        f_lo *= 0.5;
      side = 1;
    } else {
      break;
    }
  }

  return exp(x);
}

int sif_radius_from_peak_height(const sif_real* k, const sif_real* pk,
  uint32_t n_points, sif_real delta_linear, const sif_real* nu, uint32_t n_nu,
  const sif_real* radii, uint32_t n_radii, sif_real* r_out, sif_option opt) {

  if (!nu || n_nu == 0 || !r_out) {
    SIF_LOG_ERROR(TAG, "invalid arguments to sif_radius_from_peak_height");
    return SIF_ERR_INVALID;
  }

  if (validate_pk_table(k, pk, n_points) != SIF_OK)
    return SIF_ERR_INVALID;

  const double delta = fabs((double)delta_linear);
  if (!(delta > 0.0) || !isfinite(delta)) {
    SIF_LOG_ERROR(TAG, "delta_linear is %g, must be finite and non-zero",
      (double)delta_linear);
    return SIF_ERR_INVALID;
  }

  for (uint32_t i = 0; i < n_nu; i++) {
    if (!(nu[i] > 0.0f) || !isfinite(nu[i])) {
      SIF_LOG_ERROR(TAG, "nu[%u] is %g, must be finite and strictly positive",
        i, (double)nu[i]);
      return SIF_ERR_INVALID;
    }
  }

  if (radii) {
    if (n_radii < 2) {
      SIF_LOG_ERROR(TAG, "the search grid needs at least two radii");
      return SIF_ERR_INVALID;
    }
    for (uint32_t i = 0; i < n_radii; i++) {
      if (!(radii[i] > 0.0f) || !isfinite(radii[i]) ||
          (i > 0 && !(radii[i] > radii[i - 1]))) {
        SIF_LOG_ERROR(TAG,
          "radii[%u] is %g; the search grid must be positive and strictly "
          "increasing",
          i, (double)radii[i]);
        return SIF_ERR_INVALID;
      }
    }
  }

  const bool gaussian =
    (opt & SIF__DELTA_FILTER_MASK) == SIF_DELTA_FILTER_GAUSSIAN;

  /* ln R and sigma on the search grid, in one block. */
  const uint32_t n_grid = radii ? n_radii : PEAK_N_GRID;
  double* x = malloc(2 * (size_t)n_grid * sizeof(double));
  if (!x) {
    SIF_LOG_ERROR(TAG, "failed to allocate the search grid");
    return SIF_ERR_ALLOC;
  }
  double* sigma = x + n_grid;

  const double x_min = log(PEAK_R_MIN);
  const double step = (log(PEAK_R_MAX) - x_min) / (PEAK_N_GRID - 1);

#pragma omp parallel for schedule(static)
  for (uint32_t g = 0; g < n_grid; g++) {
    x[g] = radii ? log((double)radii[g]) : x_min + step * g;
    sigma[g] = sigma_at(k, pk, n_points, gaussian, exp(x[g]), NULL);
  }

  /* All targets are checked before any radius is written. */
  const double s_max = sigma[0], s_min = sigma[n_grid - 1];
  for (uint32_t i = 0; i < n_nu; i++) {
    const double target = delta / (double)nu[i];
    if (!(s_min > 0.0 && target <= s_max && target >= s_min)) {
      SIF_LOG_ERROR(TAG,
        "nu = %g: no radius in [%g, %g] (expected sigma in [%g, %g], found "
        "%g)",
        (double)nu[i], exp(x[0]), exp(x[n_grid - 1]), s_min, s_max, target);
      free(x);
      return SIF_ERR_RANGE;
    }
  }

#pragma omp parallel for schedule(dynamic) if (n_nu > 1)
  for (uint32_t i = 0; i < n_nu; i++) {
    const double target = delta / (double)nu[i];

    /* First grid interval holding the target; the range check above makes
     * sure there is one. */
    uint32_t g = 0;
    while (g + 2 < n_grid && sigma[g + 1] > target)
      g++;

    r_out[i] = (sif_real)refine_radius(k, pk, n_points, gaussian, target, x[g],
      x[g + 1], log(sigma[g] / target), log(sigma[g + 1] / target));
  }

  free(x);

  sif_log_tally_t high_k = {0};
  for (uint32_t i = 0; i < n_nu; i++) {
    double fraction;
    sigma_at(k, pk, n_points, gaussian, (double)r_out[i], &fraction);
    if (fraction > HIGH_K_WARN_LEVEL)
      sif__log_tally_add(&high_k, (double)r_out[i], fraction);
  }
  if (high_k.n)
    SIF_LOG_WARNING(TAG,
      "radius from peak height: up to %.1f%% of sigma^2 from the top half of "
      "the tabulated k range at %u of %u radii, R from %g to %g; the table is "
      "truncating the moment",
      100.0 * high_k.worst, high_k.n, n_nu, high_k.r_min, high_k.r_max);

  return SIF_OK;
}

/* --- Logarithmic slope of sigma --- */

/*
 * dW/dx at x = kR.
 *
 * The top-hat form has a cubic cancellation in the numerator over x^4, so
 * below the crossover the series is used instead: the closed form loses every
 * significant digit there while the two leading series terms are good to
 * around 1e-10.
 */
static inline double window_slope(bool gaussian, double x) {
  if (gaussian)
    return -x * exp(-0.5 * x * x);

  if (x < 1e-2)
    return -x / 5.0 + x * x * x / 70.0;

  const double x2 = x * x;
  return 3.0 * (x2 * sin(x) - 3.0 * sin(x) + 3.0 * x * cos(x)) / (x2 * x2);
}

sif_real* sif_delta_sigma_slope_pk(const sif_real* k, const sif_real* pk,
  uint32_t n_points, const sif_real* radii, uint32_t n_radii, sif_option opt) {

  if (!radii || n_radii == 0) {
    SIF_LOG_ERROR(TAG, "invalid arguments to sif_delta_sigma_slope_pk");
    return NULL;
  }

  if (validate_pk_table(k, pk, n_points) != SIF_OK)
    return NULL;

  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] > 0.0f)) {
      SIF_LOG_ERROR(
        TAG, "radius %u is %g, must be strictly positive", i, (double)radii[i]);
      return NULL;
    }
  }

  const bool gaussian =
    (opt & SIF__DELTA_FILTER_MASK) == SIF_DELTA_FILTER_GAUSSIAN;

  sif_real* out = sif_calloc_aligned((size_t)n_radii, sizeof(sif_real));
  if (!out) {
    SIF_LOG_ERROR(TAG, "failed to allocate the slope array");
    return NULL;
  }

  /*
   * dln(sigma)/dln(R) = (1/2) dln(sigma^2)/dln(R), and differentiating
   * W^2(kR) under the integral gives 2 W W' (kR). The 1/2 and the 2 cancel,
   * as does the 1/(2 pi^2), leaving a ratio of two integrals over the same
   * measure -- which is why this needs no separate normalisation.
   */
#pragma omp parallel for schedule(static)
  for (uint32_t r = 0; r < n_radii; r++) {
    const double R = (double)radii[r];

    double numerator = 0.0, denominator = 0.0;
    double prev_num = 0.0, prev_den = 0.0;

    for (uint32_t i = 0; i < n_points; i++) {
      const double ki = (double)k[i];
      const double x = ki * R;
      const double w = window(gaussian, x);

      /* k^2 P W^2, times the k from d(ln k). */
      const double base = ki * ki * ki * (double)pk[i];

      const double den = base * w * w;
      const double num = base * w * window_slope(gaussian, x) * x;

      if (i > 0) {
        const double dlnk = log(ki) - log((double)k[i - 1]);
        numerator += 0.5 * (num + prev_num) * dlnk;
        denominator += 0.5 * (den + prev_den) * dlnk;
      }

      prev_num = num;
      prev_den = den;
    }

    out[r] = (sif_real)(denominator > 0.0 ? numerator / denominator : 0.0);
  }

  sif_log_tally_t zero = {0};
  for (uint32_t r = 0; r < n_radii; r++)
    if (out[r] == 0.0f)
      sif__log_tally_add(&zero, (double)radii[r], 0.0);
  if (zero.n)
    SIF_LOG_WARNING(TAG,
      "sigma slope: zero at %u of %u radii, R from %g to %g; the P(k) table "
      "may not cover the relevant scales",
      zero.n, n_radii, zero.r_min, zero.r_max);

  return out;
}

/* --- Covariance across smoothing scales --- */

/* Wavenumbers per pass, so the working set is bounded by the radius count
 * rather than by the length of the P(k) table. */
#define COV_K_BLOCK 512

/* Trapezoid weight of sample m in an integral over log k. Strictly positive
 * for strictly increasing k, which is what makes the Gram form below positive
 * semi-definite. */
static double log_trapezoid_weight(const double* logk, uint32_t n, uint32_t m) {

  const double lo = (m > 0) ? logk[m] - logk[m - 1] : 0.0;
  const double hi = (m + 1 < n) ? logk[m + 1] - logk[m] : 0.0;
  return 0.5 * (lo + hi);
}

double* sif_delta_covariance_pk(const sif_real* k, const sif_real* pk,
  uint32_t n_points, const sif_real* radii, uint32_t n_radii, sif_real* sigma,
  sif_real* high_k_fraction, double* deriv_variance, sif_option opt) {

  if (!radii || n_radii == 0) {
    SIF_LOG_ERROR(TAG, "no radii to evaluate");
    return NULL;
  }

  if (n_radii > SIF_COV_MAX_RADII) {
    SIF_LOG_ERROR(
      TAG, "%u radii exceeds the maximum of %d", n_radii, SIF_COV_MAX_RADII);
    return NULL;
  }

  if (validate_pk_table(k, pk, n_points) != SIF_OK)
    return NULL;

  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] > 0.0f)) {
      SIF_LOG_ERROR(
        TAG, "radius %u is %g, must be strictly positive", i, (double)radii[i]);
      return NULL;
    }
  }

  /* Stricter than sif_delta_moments_pk, which only ever squares the
   * spectrum: the Gram accumulation takes a square root. */
  for (uint32_t i = 0; i < n_points; i++) {
    if (!(pk[i] >= 0.0f)) {
      SIF_LOG_ERROR(TAG,
        "pk[%u] is %g; the covariance is accumulated as a Gram product and "
        "needs a non-negative spectrum",
        i, (double)pk[i]);
      return NULL;
    }
  }

  const bool gaussian =
    (opt & SIF__DELTA_FILTER_MASK) == SIF_DELTA_FILTER_GAUSSIAN;

  SIF_LOG_TRACE(TAG,
    "building a %u x %u covariance from a %u-point P(k) (%s window)", n_radii,
    n_radii, n_points, gaussian ? "Gaussian" : "top-hat");

  double* cov = sif_calloc_aligned(SIF_COV_SIZE(n_radii), sizeof(double));
  double* logk = malloc((size_t)n_points * sizeof(double));
  double* amp = malloc((size_t)n_points * sizeof(double));
  double* block =
    sif_malloc_aligned((size_t)n_radii * COV_K_BLOCK * sizeof(double));
  double* high = calloc((size_t)n_radii, sizeof(double));

  /*
   * The derivative pass. Allocated only when asked for: the block alone is
   * another n_radii x 512 doubles, which at the maximum radius count is not
   * something to carry for callers who never look at it.
   *
   * dblock[i][m] holds amp_m k_m W'(k_m R_i), so that summing dblock against
   * block gives dS/dR and summing it against itself gives <(d delta / dR)^2>,
   * both over the same log-k trapezoid the covariance already uses.
   *
   * high_d is that second sum restricted to the top half of the k range, the
   * same truncation diagnostic `high` carries for sigma^2 but kept separately
   * because the two integrals converge at very different rates -- see the
   * warning at the end of the routine. alias_d is the same sum restricted to
   * the samples where the table is too coarse to resolve the oscillation it is
   * integrating, which is the other way this integral goes wrong.
   */
  double* dblock = NULL;
  double* ds_dr = NULL;
  double* dd_dr2 = NULL;
  double* high_d = NULL;
  double* alias_d = NULL;

  if (deriv_variance) {
    dblock = sif_malloc_aligned((size_t)n_radii * COV_K_BLOCK * sizeof(double));
    ds_dr = calloc((size_t)n_radii, sizeof(double));
    dd_dr2 = calloc((size_t)n_radii, sizeof(double));
    high_d = calloc((size_t)n_radii, sizeof(double));
    alias_d = calloc((size_t)n_radii, sizeof(double));
  }

  if (!cov || !logk || !amp || !block || !high ||
      (deriv_variance &&
        (!dblock || !ds_dr || !dd_dr2 || !high_d || !alias_d))) {
    SIF_LOG_ERROR(TAG, "failed to allocate the covariance workspace");
    sif_free_aligned(cov);
    free(logk);
    free(amp);
    sif_free_aligned(block);
    free(high);
    sif_free_aligned(dblock);
    free(ds_dr);
    free(dd_dr2);
    free(high_d);
    free(alias_d);
    return NULL;
  }

  /*
   * amp[m] = sqrt( w_m k_m^3 P(k_m) / 2 pi^2 ): the whole k-dependent part,
   * hoisted out of the radius loop and square-rooted once, so a window
   * evaluation is all that is left inside. The third power of k is the k^2 of
   * the integral times the change of variable to log k.
   */
  const double prefactor = 1.0 / (2.0 * SIF_PI * SIF_PI);

  for (uint32_t m = 0; m < n_points; m++)
    logk[m] = log((double)k[m]);

  for (uint32_t m = 0; m < n_points; m++) {
    const double ki = (double)k[m];
    const double w = log_trapezoid_weight(logk, n_points, m);
    amp[m] = sqrt(w * ki * ki * ki * (double)pk[m] * prefactor);
  }

  const double k_high = 0.5 * (double)k[n_points - 1];

  for (uint32_t base = 0; base < n_points; base += COV_K_BLOCK) {
    const uint32_t len =
      (n_points - base < COV_K_BLOCK) ? n_points - base : COV_K_BLOCK;

    /* The only transcendentals in the whole routine. */
#pragma omp parallel for schedule(static)
    for (uint32_t i = 0; i < n_radii; i++) {
      const double R = (double)radii[i];
      double* Ai = block + (size_t)i * COV_K_BLOCK;

      for (uint32_t m = 0; m < len; m++)
        Ai[m] = amp[base + m] * window(gaussian, (double)k[base + m] * R);

      if (!deriv_variance)
        continue;

      double* Bi = dblock + (size_t)i * COV_K_BLOCK;
      double sum_cross = 0.0, sum_sq = 0.0;
      double sum_sq_high = 0.0, sum_sq_alias = 0.0;

      for (uint32_t m = 0; m < len; m++) {
        const double ki = (double)k[base + m];
        Bi[m] = amp[base + m] * ki * window_slope(gaussian, ki * R);

        /* d/dR of W^2 is 2 W W', so the cross term carries the factor two. */
        sum_cross += 2.0 * Ai[m] * Bi[m];
        sum_sq += Bi[m] * Bi[m];

        if (ki > k_high)
          sum_sq_high += Bi[m] * Bi[m];

        /*
         * dk = k dlnk here, against the pi / R period of the oscillation. The
         * weight is recomputed rather than stored: it costs two subtractions
         * next to the transcendental above, and the alternative is another
         * n_points array live for the whole routine.
         */
        const double dk = ki * log_trapezoid_weight(logk, n_points, base + m);
        if (dk * R * ALIAS_MIN_SAMPLES > SIF_PI)
          sum_sq_alias += Bi[m] * Bi[m];
      }

      ds_dr[i] += sum_cross;
      dd_dr2[i] += sum_sq;
      high_d[i] += sum_sq_high;
      alias_d[i] += sum_sq_alias;
    }

    /* S += A A^T over this block of k. Rows are uneven because the triangle
     * is packed, hence the dynamic schedule. */
#pragma omp parallel for schedule(dynamic, 4)
    for (uint32_t i = 0; i < n_radii; i++) {
      const double* Ai = block + (size_t)i * COV_K_BLOCK;

      for (uint32_t j = 0; j <= i; j++) {
        const double* Aj = block + (size_t)j * COV_K_BLOCK;

        double s = 0.0;
        for (uint32_t m = 0; m < len; m++)
          s += Ai[m] * Aj[m];

        cov[SIF_COV_INDEX(i, j)] += s;
      }

      /* Diagonal only: the truncation diagnostic is about sigma. */
      for (uint32_t m = 0; m < len; m++)
        if ((double)k[base + m] > k_high)
          high[i] += Ai[m] * Ai[m];
    }
  }

  /* Counted over the radii, and reported once each after the loop. */
  sif_log_tally_t d_high_k = {0}, d_aliased = {0}, zero = {0}, high_k = {0};

  for (uint32_t i = 0; i < n_radii; i++) {
    const double diag = cov[SIF_COV_INDEX(i, i)];

    if (sigma)
      sigma[i] = (sif_real)(diag > 0.0 ? sqrt(diag) : 0.0);
    if (high_k_fraction)
      high_k_fraction[i] = (sif_real)(diag > 0.0 ? high[i] / diag : 0.0);

    if (deriv_variance) {
      /*
       * delta' = (d delta / dR) / (dS / dR) by the chain rule, so its variance
       * is the ratio below. dS/dR is strictly negative for any window that
       * smooths more at larger R, and squaring it drops the sign; it vanishes
       * only if the spectrum has no support at this scale, which the diagonal
       * warning below already reports.
       */
      deriv_variance[i] =
        (ds_dr[i] != 0.0) ? dd_dr2[i] / (ds_dr[i] * ds_dr[i]) : 0.0;

      /*
       * This integral, not sigma^2, is the one a short P(k) table truncates
       * first, so it gets its own diagnostic. For a top-hat, dW/dR goes as
       * sin(kR) / k at large k, leaving the integrand as P(k) sin^2(kR) with
       * no suppression from the window at all: per log k it falls two powers
       * slower than the one sigma^2 accumulates, which carries an extra
       * W(kR)^2 ~ 1 / (kR)^4. Verza et al. (2024), appendix A, is the
       * reference; it is why this quantity is usually dodged with a Gaussian
       * filter and a scale mapping instead of computed.
       *
       * The consequence of getting it wrong is not small. It is the whole of
       * Gamma_dd = S <(d delta / dS)^2> - 1/4, hence of the slope scatter
       * Sigma_slope the up-crossing rate in ep_upcrossing.c is built from, so
       * a table that stops too early moves the multiplicity function while the
       * sigma diagnostic below stays perfectly quiet.
       */
      if (dd_dr2[i] > 0.0 && high_d[i] / dd_dr2[i] > HIGH_K_WARN_LEVEL)
        sif__log_tally_add(&d_high_k, (double)radii[i], high_d[i] / dd_dr2[i]);

      /*
       * Reaching high enough in k is only half of it: the grid also has to be
       * fine enough to see what it is integrating. sin^2(kR) turns over every
       * pi / R in k, so the requirement tightens with radius, and a table that
       * is ample at R = 2 can be aliasing badly at R = 150 -- which is the end
       * of the grid the emulator most depends on. The failure looks nothing
       * like truncation: refining the grid makes the answer jump around rather
       * than approach a limit, because each sample is reporting a phase.
       */
      if (dd_dr2[i] > 0.0 && alias_d[i] / dd_dr2[i] > ALIAS_WARN_LEVEL)
        sif__log_tally_add(
          &d_aliased, (double)radii[i], alias_d[i] / dd_dr2[i]);
    }

    if (!(diag > 0.0))
      sif__log_tally_add(&zero, (double)radii[i], 0.0);
    else if (high[i] / diag > HIGH_K_WARN_LEVEL)
      sif__log_tally_add(&high_k, (double)radii[i], high[i] / diag);
  }

  if (d_high_k.n)
    SIF_LOG_WARNING(TAG,
      "<(d delta / dR)^2>: up to %.1f%% from the top half of the tabulated k "
      "range at %u of %u radii, R from %g to %g; the table is truncating the "
      "derivative variance, which sets the up-crossing rate's slope scatter. "
      "Extend P(k) to higher k -- this integral converges far more slowly "
      "than the covariance itself",
      100.0 * d_high_k.worst, d_high_k.n, n_radii, d_high_k.r_min,
      d_high_k.r_max);
  if (d_aliased.n)
    SIF_LOG_WARNING(TAG,
      "<(d delta / dR)^2>: up to %.1f%% from k samples too widely spaced to "
      "resolve the sin(kR) oscillation (fewer than %g per period) at %u of "
      "%u radii, R from %g to %g; the derivative variance is being aliased "
      "rather than integrated. Sample P(k) more finely in log k -- the "
      "requirement is k dlnk R < pi / %g, so it is the largest radius that "
      "sets it",
      100.0 * d_aliased.worst, ALIAS_MIN_SAMPLES, d_aliased.n, n_radii,
      d_aliased.r_min, d_aliased.r_max, ALIAS_MIN_SAMPLES);
  if (zero.n)
    SIF_LOG_WARNING(TAG,
      "covariance: integrated to zero at %u of %u radii, R from %g to %g; "
      "check that the P(k) table covers the relevant scales",
      zero.n, n_radii, zero.r_min, zero.r_max);
  if (high_k.n)
    SIF_LOG_WARNING(TAG,
      "covariance: up to %.1f%% of the variance from the top half of the "
      "tabulated k range at %u of %u radii, R from %g to %g; the table is "
      "truncating the covariance",
      100.0 * high_k.worst, high_k.n, n_radii, high_k.r_min, high_k.r_max);

  free(logk);
  free(amp);
  sif_free_aligned(block);
  free(high);
  sif_free_aligned(dblock);
  free(ds_dr);
  free(dd_dr2);
  free(high_d);
  free(alias_d);

  SIF_LOG_TRACE(TAG, "covariance over %u radii evaluated from P(k)", n_radii);

  return cov;
}

#undef TAG
#undef HIGH_K_WARN_LEVEL
#undef ALIAS_MIN_SAMPLES
#undef ALIAS_WARN_LEVEL
#undef PEAK_R_MIN
#undef PEAK_R_MAX
#undef PEAK_N_GRID
#undef PEAK_TOL
#undef PEAK_MAX_ITER
#undef COV_K_BLOCK
