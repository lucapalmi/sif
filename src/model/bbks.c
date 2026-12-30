/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Peak statistics of a Gaussian random field, following Bardeen, Bond, Kaiser
 * & Szalay (1986), in the presentation of Wu, Phys. Dark Universe 30 (2020)
 * 100654, eqs. (17)-(19).
 *
 * The number density of maxima depends on the field only through its spectral
 * moments, which is what makes it the natural prediction to hold a
 * phase-randomised surrogate against: everything BBKS knows about a field
 * survives phase randomisation, so any disagreement with a directly counted
 * catalogue is phase information.
 */

#include "sif/model/bbks.h"

#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "sigma_internal.h"
#include "structures/results_internal.h"
#include "utils/log_tally.h"
#include "core/threads_internal.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define TAG "model.bbks"

/* The fit is calibrated for CDM-like spectra; outside this band it degrades. */
#define BBKS_GAMMA_MIN 0.4
#define BBKS_GAMMA_MAX 0.7

/* Simpson intervals for the exact G. The integrand is smooth and the range is
 * scaled to the kernel width, so this is far past converged: doubling it moves
 * the result by less than a part in 10^9. */
#define BBKS_QUAD_INTERVALS 512

/* Half-width of the quadrature range, in units of the kernel's sigma. */
#define BBKS_QUAD_SIGMAS 12.0

/* Simpson intervals for the cumulative integral over nu. */
#define BBKS_NU_INTERVALS 2048

/* --- The fitted form, BBKS eq. (4.4) --- */

static double g_fitted(double g, double w) {
  const double g2 = g * g;

  /* BBKS eq. (4.5). The 9 - 5 gamma^2 denominator stays positive for any
   * gamma in (0, 1), so no guard is needed there. */
  const double d = 9.0 - 5.0 * g2;

  const double a1 = 2.5 / d;
  const double b1 = 432.0 / (sqrt(10.0 * SIF_PI) * d * d * sqrt(d));
  const double c1 = 1.84 + 1.13 * pow(1.0 - g2, 5.72);
  const double c2 = 8.91 + 1.27 * exp(6.51 * g2);
  const double c3 = 2.58 * exp(1.05 * g2);

  /* BBKS eq. (4.4). */
  const double numerator =
    w * w * w - 3.0 * g2 * w + (b1 * w * w + c1) * exp(-a1 * w * w);
  const double denominator = 1.0 + c2 * exp(-c3 * w);

  return numerator / denominator;
}

/* --- The exact form, Wu (2020) eqs. (18)-(19) --- */

/*
 * The curvature weight, Wu (2020) eq. (19). x is the trace of the second
 * derivative tensor in units of sigma_2, and f(0) = 0 exactly: the two
 * constant terms of the exponential bracket cancel.
 */
static inline double bbks_f(double x) {
  static const double root_5_2 = 1.5811388300841898;   /* sqrt(5/2)    */
  static const double root_2_5pi = 0.3568248232305542; /* sqrt(2/(5 pi)) */

  const double x2 = x * x;

  const double polynomial =
    0.5 * (x2 * x - 3.0 * x) * (erf(x * root_5_2) + erf(0.5 * x * root_5_2));

  const double exponential =
    root_2_5pi *
    ((7.75 * x2 + 1.6) * exp(-0.625 * x2) + (0.5 * x2 - 1.6) * exp(-2.5 * x2));

  return polynomial + exponential;
}

static double g_exact(double g, double w) {

  /* Width of the Gaussian kernel in eq. (18). */
  const double s = sqrt(1.0 - g * g);

  /*
   * The integral runs over x > 0 only -- that lower limit is the maximum
   * condition. The upper limit is pushed past where the kernel has died; for
   * w far negative the kernel barely overlaps x > 0 at all, and the remaining
   * sliver near the origin is what the range below still captures.
   */
  const double lo = 0.0;
  double hi = w + BBKS_QUAD_SIGMAS * s;
  if (hi < BBKS_QUAD_SIGMAS * s)
    hi = BBKS_QUAD_SIGMAS * s;

  const int n = BBKS_QUAD_INTERVALS; /* even, so Simpson applies */
  const double h = (hi - lo) / n;
  const double norm = 1.0 / sqrt(2.0 * SIF_PI * (1.0 - g * g));
  const double inv_two_var = 1.0 / (2.0 * (1.0 - g * g));

  double sum = 0.0;

  for (int i = 0; i <= n; i++) {
    const double x = lo + i * h;
    const double d = x - w;
    const double integrand = bbks_f(x) * exp(-d * d * inv_two_var);

    /* Composite Simpson weights: 1, 4, 2, 4, ..., 4, 1. */
    const double weight = (i == 0 || i == n) ? 1.0 : ((i & 1) ? 4.0 : 2.0);

    sum += weight * integrand;
  }

  return norm * sum * h / 3.0;
}

/* --- The spectral parameters --- */

/* What the peak statistics need of the smoothed field at one radius. gamma is
 * 0 where the table does not define it. */
typedef struct {
  double sigma_0;
  double gamma;  /* sigma_1^2 / (sigma_0 sigma_2) */
  double r_star; /* sqrt(3) sigma_1 / sigma_2 */
  double high;   /* fraction of sigma_2^2 from the top half of the table */
} bbks_params_t;

/*
 * The parameters at every radius, or NULL, logged. The window is a Gaussian
 * and not the caller's to choose: a top-hat's W^2 falls only as k^-4, so its
 * sigma_2 grows with the last k of the table for any CDM-like spectrum, and
 * the density with it.
 */
static bbks_params_t* bbks_parameters(const sif_real* k, const sif_real* pk,
  uint32_t n_points, const sif_real* radii, uint32_t n_radii, bool exact) {

  if (!radii || n_radii == 0) {
    SIF_LOG_ERROR(TAG, "no smoothing radii");
    return NULL;
  }
  if (sif__pk_validate(k, pk, n_points) != SIF_OK)
    return NULL;
  for (uint32_t r = 0; r < n_radii; r++) {
    if (!(radii[r] > 0.0f) || !isfinite(radii[r])) {
      SIF_LOG_ERROR(TAG, "radii[%u]: %g (expected finite and positive)", r,
        (double)radii[r]);
      return NULL;
    }
  }

  bbks_params_t* out = calloc(n_radii, sizeof(bbks_params_t));
  if (!out) {
    SIF_LOG_ERROR(TAG, "failed to allocate the spectral parameters");
    return NULL;
  }

#pragma omp parallel for SIF_OMP_TEAM schedule(static) if (n_radii > 1)
  for (uint32_t r = 0; r < n_radii; r++) {
    double s[3], high[3];
    sif__pk_integrals(k, pk, n_points, true, (double)radii[r], 3, s, high);
    if (!(s[0] > 0.0) || !(s[1] > 0.0) || !(s[2] > 0.0))
      continue;

    /* Below 1 by Cauchy-Schwarz, and 1 only for power at a single k. */
    const double gamma = s[1] / sqrt(s[0] * s[2]);
    if (!(gamma < 1.0))
      continue;

    out[r].sigma_0 = sqrt(s[0] / (2.0 * SIF_PI * SIF_PI));
    out[r].gamma = gamma;
    out[r].r_star = sqrt(3.0 * s[1] / s[2]);
    out[r].high = high[2] / s[2];
  }

  sif_log_tally_t undefined = {0}, high_k = {0}, band = {0};
  for (uint32_t r = 0; r < n_radii; r++) {
    const double R = (double)radii[r];
    if (!(out[r].gamma > 0.0)) {
      sif__log_tally_add(&undefined, R, 0.0);
      continue;
    }
    if (out[r].high > SIF__PK_HIGH_K_WARN_LEVEL)
      sif__log_tally_add(&high_k, R, out[r].high);
    if (!exact &&
        (out[r].gamma < BBKS_GAMMA_MIN || out[r].gamma > BBKS_GAMMA_MAX))
      sif__log_tally_add(&band, R, 0.0);
  }

  if (undefined.n)
    SIF_LOG_WARNING(TAG,
      "gamma: P(k) table misses the scales of R from %g to %g (%u of %u "
      "radii), the density is zero there. Extend the table to cover them.",
      undefined.r_min, undefined.r_max, undefined.n, n_radii);
  if (high_k.n)
    SIF_LOG_WARNING(TAG,
      "sigma_2: P(k) table too short for R from %g to %g (%u of %u radii), "
      "gamma and R_star are wrong there. Extend the table to k = %g (10/R) or "
      "drop these radii.",
      high_k.r_min, high_k.r_max, high_k.n, n_radii, 10.0 / high_k.r_min);
  if (band.n)
    SIF_LOG_WARNING(TAG,
      "gamma: outside [%g, %g] for R from %g to %g (%u of %u radii), the "
      "fitted G is less accurate there. Use the exact G.",
      BBKS_GAMMA_MIN, BBKS_GAMMA_MAX, band.r_min, band.r_max, band.n, n_radii);

  return out;
}

/* --- The differential number density of maxima --- */

sif_real* sif_bbks_number_density_differential(const sif_real* k,
  const sif_real* pk, uint32_t n_points, sif_real radius, const sif_real* nu,
  uint32_t n_nu, sif_option opt) {

  if (!nu || n_nu == 0) {
    SIF_LOG_ERROR(TAG, "no peak heights");
    return NULL;
  }
  for (uint32_t i = 0; i < n_nu; i++) {
    if (!isfinite(nu[i])) {
      SIF_LOG_ERROR(TAG, "nu[%u]: %g (expected finite)", i, (double)nu[i]);
      return NULL;
    }
  }

  const bool exact = (opt & SIF__BBKS_G_MASK) == SIF_BBKS_G_EXACT;

  bbks_params_t* p = bbks_parameters(k, pk, n_points, &radius, 1, exact);
  if (!p)
    return NULL;
  const double gm = p->gamma;
  const double rs = p->r_star;
  free(p);

  sif_real* out = sif_calloc_aligned((size_t)n_nu, sizeof(sif_real));
  if (!out) {
    SIF_LOG_ERROR(TAG, "failed to allocate the number density array");
    return NULL;
  }

  /* Undefined parameters, already reported: no density. */
  if (!(gm > 0.0))
    return out;

  const double four_pi_sq = 4.0 * SIF_PI * SIF_PI; /* (2 pi)^2 */

#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint32_t i = 0; i < n_nu; i++) {
    const double n = (double)nu[i];

    /* w = gamma * nu, kept in double throughout. Rounding it to sif_real on
     * the way in would put a float's worth of error into the argument of an
     * expression that is exponentially sensitive to it. */
    const double w = gm * n;

    const double g = exact ? g_exact(gm, w) : g_fitted(gm, w);

    const double density = exp(-0.5 * n * n) / (four_pi_sq * rs * rs * rs) * g;

    /* The fitted G dips slightly negative at nu well below zero, where the
     * exact G is small and positive. A negative number density is not a
     * result, so it is reported as zero. */
    out[i] = (sif_real)(density > 0.0 ? density : 0.0);
  }

  return out;
}

/* --- The cumulative density of maxima above a threshold --- */

/*
 * Width of the nu integral, measured from where the integrand actually peaks.
 *
 * Writing nu = nu_t + u, the Gaussian factor becomes
 * exp(-nu_t^2/2) exp(-nu_t u) exp(-u^2/2), so the decay scale in u is 1/nu_t
 * once nu_t is large and order unity otherwise. Taking the larger of the two
 * covers both regimes.
 */
static inline double bbks_nu_span(double nu_t) {
  const double scale = nu_t > 1.0 ? nu_t : 1.0;
  const double span = 40.0 / scale;
  return span > 12.0 ? span : 12.0;
}

sif_real* sif_bbks_number_density_cumulative(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta, sif_option opt) {

  if (!isfinite(delta)) {
    SIF_LOG_ERROR(TAG, "delta: %g (expected finite)", (double)delta);
    return NULL;
  }

  const bool exact = (opt & SIF__BBKS_G_MASK) == SIF_BBKS_G_EXACT;

  bbks_params_t* p = bbks_parameters(k, pk, n_points, radii, n_radii, exact);
  if (!p)
    return NULL;

  sif_real* out = sif_calloc_aligned((size_t)n_radii, sizeof(sif_real));
  if (!out) {
    SIF_LOG_ERROR(TAG, "failed to allocate the cumulative density array");
    free(p);
    return NULL;
  }

  const double four_pi_sq = 4.0 * SIF_PI * SIF_PI; /* (2 pi)^2 */

#pragma omp parallel for SIF_OMP_TEAM schedule(dynamic)
  for (uint32_t r = 0; r < n_radii; r++) {
    const double s0 = p[r].sigma_0;
    const double g = p[r].gamma;
    const double rs = p[r].r_star;

    /* Undefined parameters, already reported: the density stays zero. */
    if (!(g > 0.0))
      continue;

    /*
     * The threshold enters through its magnitude. BBKS counts maxima, and for
     * a Gaussian field the density of minima below -|delta| equals that of
     * maxima above +|delta|, so one integral serves both signs: a caller
     * passing a void threshold gets the void count without flipping anything.
     * It also keeps nu_t non-negative, which is what lets the quadrature range
     * below be anchored on nu_t alone.
     */
    const double nu_t = fabs((double)delta) / s0;

    const double nu_lo = nu_t;
    const double nu_hi = nu_t + bbks_nu_span(nu_t);

    const int n = BBKS_NU_INTERVALS; /* even, so Simpson applies */
    const double h = (nu_hi - nu_lo) / n;

    double sum = 0.0;

    for (int i = 0; i <= n; i++) {
      const double nu = nu_lo + i * h;
      const double w = g * nu;

      const double gv = exact ? g_exact(g, w) : g_fitted(g, w);

      const double integrand = exp(-0.5 * nu * nu) * gv;

      /* Composite Simpson weights: 1, 4, 2, 4, ..., 4, 1. */
      const double weight = (i == 0 || i == n) ? 1.0 : ((i & 1) ? 4.0 : 2.0);

      sum += weight * integrand;
    }

    const double density = sum * h / 3.0 / (four_pi_sq * rs * rs * rs);

    /* The fitted G goes slightly negative well below zero, which can drag a
     * low-threshold integral down; a negative count is not a result. */
    out[r] = (sif_real)(density > 0.0 ? density : 0.0);
  }

  free(p);

  return out;
}

/* --- The size function implied by the cumulative density --- */

/*
 * Second-order finite difference on a non-uniform grid.
 *
 * Central in the interior, one-sided at the two ends, so the endpoints keep
 * the same order as the rest rather than degrading to first order where the
 * curve is often most interesting.
 */
static void derivative(
  const double* x, const double* y, uint32_t n, double* out) {

  if (n == 2) {
    const double slope = (y[1] - y[0]) / (x[1] - x[0]);
    out[0] = slope;
    out[1] = slope;
    return;
  }

  for (uint32_t i = 1; i + 1 < n; i++) {
    const double h1 = x[i] - x[i - 1];
    const double h2 = x[i + 1] - x[i];

    out[i] = -h2 / (h1 * (h1 + h2)) * y[i - 1] + (h2 - h1) / (h1 * h2) * y[i] +
             h1 / (h2 * (h1 + h2)) * y[i + 1];
  }

  {
    const double h1 = x[1] - x[0];
    const double h2 = x[2] - x[1];
    out[0] = -(2.0 * h1 + h2) / (h1 * (h1 + h2)) * y[0] +
             (h1 + h2) / (h1 * h2) * y[1] - h1 / (h2 * (h1 + h2)) * y[2];
  }

  {
    const uint32_t l = n - 1;
    const double h1 = x[l - 1] - x[l - 2];
    const double h2 = x[l] - x[l - 1];
    out[l] = h2 / (h1 * (h1 + h2)) * y[l - 2] -
             (h1 + h2) / (h1 * h2) * y[l - 1] +
             (2.0 * h2 + h1) / (h2 * (h1 + h2)) * y[l];
  }
}

sif_size_function_t* sif_size_function_bbks(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta, sif_option opt) {

  if (!radii || n_radii < 2) {
    SIF_LOG_ERROR(TAG,
      "the size function is a derivative in R and needs at least two radii");
    return NULL;
  }

  const uint32_t n = n_radii;

  for (uint32_t r = 1; r < n; r++) {
    if (!(radii[r] > radii[r - 1])) {
      SIF_LOG_ERROR(TAG,
        "radii must be strictly increasing to differentiate in R; index %u is "
        "%g after %g",
        r, (double)radii[r], (double)radii[r - 1]);
      return NULL;
    }
  }

  if (n < 5) {
    SIF_LOG_WARNING(TAG,
      "differentiating over only %u radii; the result is a finite difference "
      "on that grid and is no better than the sampling allows",
      n);
  }

  sif_real* cumulative = sif_bbks_number_density_cumulative(
    k, pk, n_points, radii, n_radii, delta, opt);
  if (!cumulative)
    return NULL;

  double* ln_r = malloc((size_t)n * sizeof(double));
  double* ln_c = malloc((size_t)n * sizeof(double));
  double* slope = malloc((size_t)n * sizeof(double));
  sif_size_function_t* out = sif__size_function_alloc(n, false);

  if (!ln_r || !ln_c || !slope || !out) {
    SIF_LOG_ERROR(TAG, "failed to allocate the size function");
    free(ln_r);
    free(ln_c);
    free(slope);
    sif_size_function_free(out);
    sif_free_aligned(cumulative);
    return NULL;
  }

  out->source = SIF_VSF_SOURCE_MODEL;
  out->units = (opt & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LINEAR
                 ? SIF_VSF_UNITS_R
                 : SIF_VSF_UNITS_LN_R;

  memcpy(out->r_centres, radii, (size_t)n * sizeof(sif_real));
  sif__edges_from_centres(radii, n, out->r_edges);

  /*
   * Differentiated as C * dlnC/dlnR rather than by differencing C directly.
   * C falls over many decades, so a finite difference in the raw values is
   * dominated by the largest entry in each stencil and loses the shape.
   *
   * A radius whose C underflowed carries no usable slope, and one bad entry
   * would poison its two neighbours through the stencil. Those are reported
   * as zero rather than propagated.
   */
  uint32_t n_dead = 0;
  for (uint32_t r = 0; r < n; r++) {
    ln_r[r] = log((double)radii[r]);
    if (cumulative[r] > 0.0f) {
      ln_c[r] = log((double)cumulative[r]);
    } else {
      ln_c[r] = 0.0;
      n_dead++;
    }
  }

  if (n_dead == n) {
    SIF_LOG_WARNING(TAG,
      "the cumulative density underflowed at every radius; the size function "
      "is identically zero");
    free(ln_r);
    free(ln_c);
    free(slope);
    sif_free_aligned(cumulative);
    return out;
  }

  derivative(ln_r, ln_c, n, slope);

  const bool per_radius = (opt & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LINEAR;

  for (uint32_t r = 0; r < n; r++) {
    if (!(cumulative[r] > 0.0f))
      continue;

    /* Neighbours of a dead entry would be differenced against a fabricated
     * log, so they are dropped too. */
    const bool touches_dead = (r > 0 && !(cumulative[r - 1] > 0.0f)) ||
                              (r + 1 < n && !(cumulative[r + 1] > 0.0f));
    if (touches_dead)
      continue;

    /* dC/dlnR = C dlnC/dlnR, and dC/dR = (dC/dlnR) / R. The sign is flipped
     * so the result is a positive number density: C decreases with R. */
    double value = -(double)cumulative[r] * slope[r];
    if (per_radius)
      value /= (double)radii[r];

    out->values[r] = (sif_real)(value > 0.0 ? value : 0.0);
  }

  if (n_dead > 0) {
    SIF_LOG_WARNING(TAG,
      "the cumulative density underflowed at %u of %u radii; those entries "
      "and their neighbours are reported as zero",
      n_dead, n);
  }

  free(ln_r);
  free(ln_c);
  free(slope);
  sif_free_aligned(cumulative);

  return out;
}

#undef TAG
