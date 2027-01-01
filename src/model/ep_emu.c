/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The emulated multiplicity function: the semi-analytic up-crossing baseline,
 * corrected per bin by a small trained network.
 *
 * The baseline and the candidate features below are shared verbatim with
 * the code the network was fitted against (tools/ep_model.py), which
 * picks its inputs from them (SIF_EP_EMU_INPUTS). That is the whole
 * correctness argument for this file: a feature computed a little differently
 * here is not an approximation of the trained model, it is a different model.
 * tests/test_ep_emu.c pins every one of them against stored values from the
 * Python reference.
 *
 * Costs a few tens of microseconds against seconds for the Monte Carlo in
 * excursion_set.c, and returns the answer that Monte Carlo CONVERGES to rather
 * than the one it gives on the caller's grid.
 */

#include "sif/model/excursion_set.h"

#include "math/nn.h"
#include "model/ep_emu_vic_weights.h"
#include "model/ep_emu_weights.h"
#include "model/ep_internal.h"
#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "utils/logger_internal.h"

#include <math.h>
#include <stdlib.h>

#define TAG "model.ep"

#if SIF_EP_EMU_VERSION != SIF_EP_VIC_VERSION
#  error "the single-barrier and void-in-cloud weights differ in version"
#endif

uint32_t sif_emulator_version(void) { return SIF_EP_EMU_VERSION; }

/* Column order of the feature matrix: the candidates, in the order of
 * FEATURE_NAMES in tools/ep_model.py. The trained network takes the ones
 * SIF_EP_EMU_INPUTS lists. */
enum {
  F_NU = 0,
  F_GAMMA2,
  F_Y,
  F_DLNNU_DLNS,
  F_NU_BACK,
  F_LAG,
  F_CUM_LAM,
  F_NU_ORIGIN,
  F_GAMMA2_BACK,
  F_NU_MIN,
  F_NU_BACK25,
  F_NU_BACK80,
  F_GAMMA2_BACK25,
  F_Y_BACK,
  F_CUM_LAM_BACK,
  F_HIST_NU,
  F_COUNT
};

_Static_assert(F_COUNT == SIF_EP_EMU_N_CAND,
  "ep_emu.c computes a different list of candidate features than the "
  "generated weights index; regenerate ep_emu_weights.h with "
  "tools/ep_export_c.py");

/* The void-in-cloud candidates: those above, then the collapse side, in the
 * order of VIC_CANDIDATES in tools/ep_model.py. The trained network takes the
 * ones SIF_EP_VIC_INPUTS lists. */
enum {
  V_NU_C = F_COUNT,
  V_NU_C_BACK,
  V_DLNNUC_DLNS,
  V_Y_C,
  V_LOG_CUM_LAM_C,
  V_LOG_LAM_VALUE,
  V_LOG_LAM_COND,
  V_COUNT
};

/* The candidates' names, for warnings. */
static const char* const FEATURE_NAMES[V_COUNT] = {"nu", "gamma2", "y",
  "dlnnu_dlnS", "nu_back", "lag", "cum_lam", "nu_origin", "gamma2_back",
  "nu_min", "nu_back25", "nu_back80", "gamma2_back25", "y_back", "cum_lam_back",
  "hist_nu", "nu_c", "nu_c_back", "dlnnuc_dlnS", "y_c", "log_cum_lam_c",
  "log_lam_value", "log_lam_cond"};

_Static_assert(V_COUNT == SIF_EP_VIC_N_CAND,
  "ep_emu.c computes a different list of void-in-cloud candidates than the "
  "generated weights index; regenerate ep_emu_vic_weights.h");

/* As in ep_model.py: logs of hazards are floored, and the network output is
 * capped before the exponential, as it was in the fit. */
#define VIC_LOG_FLOOR 1e-30
#define VIC_Z_MAX     10.0

/* Bins whose collapse baseline is below this are not checked against the
 * trained region: every training bin with K < 0.999 had Lambda_cond above it,
 * and the network would have to multiply it by e^z > 100 to matter. Without
 * the cut, bins at high nu -- where the lookbacks reach past the trained
 * range and K is 1 to 1e-9 -- flagged sound calls. */
#define VIC_GUARD_LAMBDA 1e-6

/* The same for the single barrier: bins whose up-crossing hazard is below this
 * hold under 1e-6 of the walks and are not checked. It is training's own noise
 * cut. Where a barrier rises steeply inward its slope passes the trained edge
 * only there, which flagged sound calls. */
#define EMU_GUARD_LAMBDA 1e-6

/* An input counts as outside only beyond this fraction of its trained span,
 * for both networks: a hair past the edge is nothing the network can resolve.
 * For a constant collapse barrier d ln nu_c / d ln S is exactly -1/2, the
 * trained edge is -0.5002 from the spacing training used, and a grid only 2x
 * coarser gives -0.5011: 0.17% of the span, below anything the network can
 * resolve. */
#define EMU_GUARD_SLACK 0.01

/* The lookback: nu and gamma^2 where the variance was half its current
 * value. */
#define EP_EMU_LOOKBACK 0.5

/* The other two lookbacks, for a barrier with a minimum in nu. */
#define EP_EMU_LOOKBACK_FAR  0.25
#define EP_EMU_LOOKBACK_NEAR 0.8

/* Ceiling on the log-correction before it is exponentiated. The trained
 * correction lives within a factor of a few of one; e^40 is far outside
 * anything the network produces on real input and still nowhere near
 * overflowing a double, so this bounds a runaway without touching any answer
 * the model actually gives. */
#define EP_EMU_CORR_MAX 40.0

/* --- The network's inputs --- */

/* Position of candidate `cand` among the network's inputs, or -1. */
static int emu_input(uint32_t cand) {
  for (uint32_t k = 0; k < SIF_EP_EMU_N_IN; k++)
    if (SIF_EP_EMU_INPUTS[k] == cand)
      return (int)k;
  return -1;
}

/* Inputs whose upper edge is where training walks started, not a limit of the
 * physics: they pass it only in bins at nu > 4, where under 3e-5 of the walks
 * cross. NO_UPPER and NO_LOWER in tools/ep_model.py. */
static int no_upper_edge(uint32_t cand) {
  return cand == F_NU_BACK || cand == F_NU_BACK25 || cand == F_NU_BACK80 ||
         cand == F_HIST_NU;
}

/* Inputs whose lower edge is the walk's origin, where nothing has crossed yet:
 * training kept no bin there (its noise cut drops bins with a hazard under
 * ~1e-6), so a finer grid's first bins fall below it without being anything
 * the network does not know. */
static int no_lower_edge(uint32_t cand) {
  return cand == F_CUM_LAM || cand == F_CUM_LAM_BACK;
}

/* The trained maximum of nu. Above it nothing crosses (under 1e-8 of the
 * walks), so the domain checks skip those bins. */
static double emu_nu_hi(void) {
  const int k = emu_input(F_NU);
  return k >= 0 ? SIF_EP_EMU_BOX_HI[k] : INFINITY;
}

/* --- Validation --- */

static int validate(const sif_real* radii, uint32_t n_radii,
  const sif_real* sigma, const sif_real* barrier,
  const double* deriv_variance) {

  if (!radii || !sigma || !barrier || !deriv_variance) {
    SIF_LOG_ERROR(TAG,
      "radii, sigma, barrier and deriv_variance are all required; the "
      "derivative variance has no fallback here, since differencing it off a "
      "covariance converges only at first order and would make the result "
      "depend on how finely the radii were sampled");
    return SIF_ERR_INVALID;
  }

  /*
   * Four, not three. The three-point stencil runs over the BIN CENTRES, of
   * which there are n_radii - 1, so three radii leave it two points and it
   * reads off the end. The Python the network was fitted with has the same
   * floor -- numpy's gradient with edge_order=2 refuses two points -- so this
   * is the smallest grid the model is defined on, not merely the smallest one
   * this implementation happens to accept.
   */
  if (n_radii < 4) {
    SIF_LOG_ERROR(TAG,
      "%u radii; the local description differentiates over a three-point "
      "stencil on the %u bin centres, so it needs at least four radii",
      n_radii, n_radii > 0 ? n_radii - 1 : 0);
    return SIF_ERR_INVALID;
  }

  if (n_radii > SIF_COV_MAX_RADII) {
    SIF_LOG_ERROR(
      TAG, "%u radii exceeds the maximum of %d", n_radii, SIF_COV_MAX_RADII);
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
        "radii are not strictly increasing at index %u (%g after %g)", i,
        (double)radii[i], (double)radii[i - 1]);
      return SIF_ERR_INVALID;
    }
    if (!(sigma[i] > 0.0f)) {
      SIF_LOG_ERROR(TAG,
        "sigma at radius %u (%g) is %g, must be strictly "
        "positive",
        i, (double)radii[i], (double)sigma[i]);
      return SIF_ERR_INVALID;
    }
    if (!(deriv_variance[i] > 0.0)) {
      SIF_LOG_ERROR(TAG,
        "the derivative variance at radius %u (%g) is %g, must be strictly "
        "positive",
        i, (double)radii[i], deriv_variance[i]);
      return SIF_ERR_INVALID;
    }
    /*
     * Strictly positive, not merely finite. The features take log(nu) with
     * nu = B / sigma, so a non-positive barrier produces a NaN that travels
     * through the network and out into the multiplicity without tripping
     * anything. The convention here is a positive barrier crossed from below,
     * which is all sif_ep_barrier_smt() ever produces and the only regime the
     * correction was trained over -- its nu box starts at 0.23.
     *
     * The Monte Carlo in excursion_set.c is deliberately looser: it only ever
     * compares the walk against the barrier, so any sign is meaningful there.
     */
    if (!(barrier[i] > 0.0f)) {
      SIF_LOG_ERROR(TAG,
        "the barrier at radius %u (%g) is %g; the emulator needs a strictly "
        "positive barrier, since its features are built from log(B / sigma)",
        i, (double)radii[i], (double)barrier[i]);
      return SIF_ERR_INVALID;
    }
    if (!isfinite((double)barrier[i])) {
      SIF_LOG_ERROR(TAG, "the barrier at radius %u (%g) is not finite", i,
        (double)radii[i]);
      return SIF_ERR_INVALID;
    }
  }

  return SIF_OK;
}

/* The collapse barrier, positive like the void barrier, and the covariance
 * its baseline needs. */
static int validate_collapse(const sif_real* radii, uint32_t n,
  const sif_real* collapse, const double* cov) {

  if (!cov) {
    SIF_LOG_ERROR(TAG,
      "collapse given without cov: the void-in-cloud baseline conditions on "
      "the covariance between scales (pass the packed cov from "
      "sif_delta_covariance_pk)");
    return SIF_ERR_INVALID;
  }
  for (uint32_t i = 0; i < n; i++) {
    if (!(collapse[i] > 0.0f && isfinite((double)collapse[i]))) {
      SIF_LOG_ERROR(TAG,
        "collapse barrier at radius %u (%g): %g (expected positive and "
        "finite)",
        i, (double)radii[i], (double)collapse[i]);
      return SIF_ERR_INVALID;
    }
    if (!(cov[SIF_COV_INDEX(i, i)] > 0.0)) {
      SIF_LOG_ERROR(TAG,
        "cov diagonal at radius %u (%g): %g (expected positive)", i,
        (double)radii[i], cov[SIF_COV_INDEX(i, i)]);
      return SIF_ERR_INVALID;
    }
  }
  return SIF_OK;
}

/* --- The features --- */

/*
 * df/dx on a non-uniform grid, second order, matching numpy's gradient with
 * edge_order=2 -- which is what the trainer used, so the stencil is part of
 * the model rather than a choice made here.
 */
static double grad(const double* fv, const double* x, uint32_t n, uint32_t i) {

  if (i == 0) {
    const double h1 = x[1] - x[0];
    const double h2 = x[2] - x[1];
    return -(2.0 * h1 + h2) / (h1 * (h1 + h2)) * fv[0] +
           (h1 + h2) / (h1 * h2) * fv[1] - h1 / (h2 * (h1 + h2)) * fv[2];
  }

  if (i + 1 == n) {
    const double h1 = x[n - 2] - x[n - 3];
    const double h2 = x[n - 1] - x[n - 2];
    return h2 / (h1 * (h1 + h2)) * fv[n - 3] -
           (h1 + h2) / (h1 * h2) * fv[n - 2] +
           (h1 + 2.0 * h2) / (h2 * (h1 + h2)) * fv[n - 1];
  }

  const double h1 = x[i] - x[i - 1];
  const double h2 = x[i + 1] - x[i];
  return (h1 * h1 * fv[i + 1] - h2 * h2 * fv[i - 1] -
           (h1 * h1 - h2 * h2) * fv[i]) /
         (h1 * h2 * (h1 + h2));
}

/*
 * Linear interpolation of `v` at `t`, where `x` DESCENDS with the index.
 * numpy's interp wants ascending abscissae and the trainer reversed both
 * arrays to get it; walking down from the top here is the same thing without
 * the copies.
 */
static double interp_desc(
  const double* x, const double* v, uint32_t n, double t) {

  if (t >= x[0])
    return v[0];
  if (t <= x[n - 1])
    return v[n - 1];

  uint32_t lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const uint32_t mid = (lo + hi) / 2;
    if (x[mid] >= t)
      lo = mid;
    else
      hi = mid;
  }

  const double span = x[lo] - x[hi];
  const double w = (span != 0.0) ? (t - x[hi]) / span : 0.0;
  return v[hi] + w * (v[lo] - v[hi]);
}

/*
 * The candidate inputs, on the n - 1 bin centres, row-major.
 *
 * Every one of these is a property of the walk rather than of the grid, which
 * is what lets the result be read on any radius sampling. Two first versions
 * were not -- cum_lam stopped at the bin's upper edge and nu_origin was read at
 * the outermost bin centre -- and the answer moved by 0.5% between 65 and 513
 * radii. Taken at the bin centre and at the largest radius, it moves by under
 * 0.05% once the spacing is d ln S <~ 0.02.
 */
static int features(
  const sif_ep_features_t* f, uint32_t n, const double* lam, double* X) {

  const uint32_t n_bins = n - 1;

  /* Bin centres of the per-radius quantities, and of S itself. */
  double* S_mid = malloc((size_t)n_bins * sizeof(double));
  double* nu_mid = malloc((size_t)n_bins * sizeof(double));
  double* ln_nu = malloc((size_t)n_bins * sizeof(double));
  double* ln_S = malloc((size_t)n_bins * sizeof(double));
  double* cum_lam = malloc((size_t)n_bins * sizeof(double));
  double* g2_mid = malloc((size_t)n_bins * sizeof(double));
  double* y_mid = malloc((size_t)n_bins * sizeof(double));

  if (!S_mid || !nu_mid || !ln_nu || !ln_S || !cum_lam || !g2_mid || !y_mid) {
    SIF_LOG_ERROR(TAG, "failed to allocate the feature workspace");
    free(S_mid);
    free(nu_mid);
    free(ln_nu);
    free(ln_S);
    free(cum_lam);
    free(g2_mid);
    free(y_mid);
    return SIF_ERR_ALLOC;
  }

  for (uint32_t i = 0; i < n_bins; i++) {
    S_mid[i] = 0.5 * (f->S[i] + f->S[i + 1]);
    nu_mid[i] = 0.5 * (f->nu[i] + f->nu[i + 1]);
    g2_mid[i] = 0.5 * (f->gamma2[i] + f->gamma2[i + 1]);
    y_mid[i] = 0.5 * (f->y[i] + f->y[i + 1]);
    ln_nu[i] = log(nu_mid[i]);
    ln_S[i] = log(S_mid[i]);
  }

  /* Hazard accumulated up to each bin's CENTRE: everything above the bin plus
   * half the bin. The walk enters at the largest radius (highest index) and
   * works down, so this is a reverse cumulative sum. Measured at the centre,
   * where the other features are; stopping at the bin's upper edge made it,
   * and through it the answer, depend on the bin width. */
  /* In the same pass, the lowest nu so far and the hazard-weighted mean nu:
   * with a barrier whose nu has a minimum, nu alone does not say what the walk
   * went through. */
  double cum = 0.0, cum_nu = 0.0, nu_min = INFINITY;
  for (int32_t i = (int32_t)n_bins - 1; i >= 0; i--) {
    double* row = X + (size_t)i * F_COUNT;
    cum_lam[i] = cum + 0.5 * lam[i];
    cum += lam[i];
    const double w_nu = lam[i] * nu_mid[i];
    row[F_HIST_NU] =
      cum_lam[i] > 0.0 ? (cum_nu + 0.5 * w_nu) / cum_lam[i] : nu_mid[i];
    cum_nu += w_nu;
    nu_min = nu_mid[i] < nu_min ? nu_mid[i] : nu_min;
    row[F_NU_MIN] = nu_min;
  }

  /* The lookback is clamped at the walk's origin, the largest radius. */
  const double S_origin = f->S[n - 1];

  /* nu at the largest RADIUS, where the walk starts. The outermost bin
   * centre sits half a grid step inside it and so moved with the sampling. */
  const double nu_origin = f->nu[n - 1];

  for (uint32_t i = 0; i < n_bins; i++) {
    double* row = X + (size_t)i * F_COUNT;

    const double target = fmax(EP_EMU_LOOKBACK * S_mid[i], S_origin);
    const double far = fmax(EP_EMU_LOOKBACK_FAR * S_mid[i], S_origin);
    const double near = fmax(EP_EMU_LOOKBACK_NEAR * S_mid[i], S_origin);

    row[F_NU] = nu_mid[i];
    row[F_GAMMA2] = g2_mid[i];
    row[F_Y] = y_mid[i];
    row[F_DLNNU_DLNS] = grad(ln_nu, ln_S, n_bins, i);
    row[F_NU_BACK] = interp_desc(S_mid, nu_mid, n_bins, target);
    row[F_LAG] = log(S_mid[i] / target);
    row[F_CUM_LAM] = cum_lam[i];
    row[F_NU_ORIGIN] = nu_origin;
    /* gamma^2 peaks near R ~ 10 Mpc/h, so its local value is reached from two
     * sides; where it was half a variance ago says which side the walk came
     * from. */
    row[F_GAMMA2_BACK] = interp_desc(S_mid, g2_mid, n_bins, target);
    row[F_NU_BACK25] = interp_desc(S_mid, nu_mid, n_bins, far);
    row[F_NU_BACK80] = interp_desc(S_mid, nu_mid, n_bins, near);
    row[F_GAMMA2_BACK25] = interp_desc(S_mid, g2_mid, n_bins, far);
    row[F_Y_BACK] = interp_desc(S_mid, y_mid, n_bins, target);
    row[F_CUM_LAM_BACK] = interp_desc(S_mid, cum_lam, n_bins, target);
  }

  free(y_mid);
  free(g2_mid);
  free(cum_lam);
  free(S_mid);
  free(nu_mid);
  free(ln_nu);
  free(ln_S);

  return SIF_OK;
}

/* --- The domain report --- */

static void report_domain(const double* X, const double* lam,
  const sif_real* radii, uint32_t n_bins, double nu_large,
  sif_emu_domain_t* domain) {

  const double* lo = SIF_EP_EMU_BOX_LO;
  const double* hi = SIF_EP_EMU_BOX_HI;
  const double nu_hi = emu_nu_hi();

  const double first_step = sif__ep_upper_tail(nu_large);

  uint32_t n_outside = 0;
  uint32_t worst = 0;
  double worst_excess = 0.0;
  double worst_value = 0.0;
  uint32_t first_out = 0, last_out = 0;

  for (uint32_t i = 0; i < n_bins; i++) {
    const double* row = X + (size_t)i * F_COUNT;
    /* Above the trained nu nothing crosses (less than 1e-8 of the walks), so
     * whatever the correction does there cannot reach the answer: the network
     * was measured to stay within a few per cent of one out to nu = 50. Such
     * bins are where a grid started further out than training walks; they are
     * not a gap in what the model knows. */
    if (row[F_NU] > nu_hi || lam[i] < EMU_GUARD_LAMBDA)
      continue;
    int out = 0;
    for (uint32_t k = 0; k < SIF_EP_EMU_N_IN; k++) {
      const uint32_t j = SIF_EP_EMU_INPUTS[k];
      /* nu_origin is held at its trained maximum before the network (see the
       * caller), and its low end is the origin check below, reported once,
       * there. */
      if (j == F_NU_ORIGIN)
        continue;
      const int no_upper = no_upper_edge(j);
      const int no_lower = no_lower_edge(j);
      const double span = (hi[k] - lo[k]) > 0.0 ? (hi[k] - lo[k]) : 1.0;
      const double excess =
        (row[j] < lo[k] && !no_lower)
          ? (lo[k] - row[j]) / span
          : ((row[j] > hi[k] && !no_upper) ? (row[j] - hi[k]) / span : 0.0);
      if (excess > EMU_GUARD_SLACK)
        out = 1;
      if (excess > EMU_GUARD_SLACK && excess > worst_excess) {
        worst_excess = excess;
        worst = k;
        worst_value = row[j];
      }
    }
    if (out) {
      if (n_outside == 0)
        first_out = i;
      last_out = i;
      n_outside++;
    }
  }

  const int origin_low = nu_large < SIF_EP_EMU_NU_ORIGIN_MIN;

  if (origin_low) {
    SIF_LOG_WARNING(TAG,
      "radii end too low (nu = %.3f at R = %g, expected >= %.3f), the "
      "emulated multiplicity function is unreliable. Extend the radii "
      "outward.",
      nu_large, (double)radii[n_bins], (double)SIF_EP_EMU_NU_ORIGIN_MIN);
  }

  if (n_outside > 0) {
    SIF_LOG_WARNING(TAG,
      "emulator outside its training range for R from %g to %g (%u of %u "
      "bins; %s = %.4g, trained %.4g to %.4g), the multiplicity function is "
      "extrapolated there. Drop these radii or use the Monte Carlo "
      "multiplicity function.",
      (double)radii[first_out], (double)radii[last_out + 1], n_outside, n_bins,
      FEATURE_NAMES[SIF_EP_EMU_INPUTS[worst]], worst_value, lo[worst],
      hi[worst]);
  }

  if (domain) {
    domain->in_domain = (!origin_low && n_outside == 0) ? 1 : 0;
    domain->n_bins_outside = n_outside;
    domain->nu_origin = (sif_real)nu_large;
    domain->first_step_mass = (sif_real)first_step;
    domain->expected_error =
      (sif_real)(domain->in_domain ? SIF_EP_EMU_ERROR_IN_DOMAIN
                                   : SIF_EP_EMU_ERROR_OUT_DOMAIN);
  }
}

/* --- The density at the radii --- */

/*
 * The first-crossing density per unit R AT each radius, n values:
 *
 *     f(R_i) = r(S_i) * alive(S_i) * |dS/dR|_i
 *
 * with r = f_up * exp(correction) the corrected rate per unit S, alive the
 * fraction of walks not yet crossed -- exact at a grid point, from the same
 * recursion as the bins -- and dS/dR second order in ln S over ln R. The
 * correction is fitted per bin; it is smooth and O(1), so it is carried from
 * the bin centres to the radii linearly in ln S, extrapolated over the half
 * bin at either end. tools/ep_model.py (multiplicity_at_radii) is the
 * reference.
 *
 * `lam` holds the CORRECTED per-bin hazards, `corr` the raw network output.
 */
static int density_at_radii(const sif_ep_features_t* f, const sif_real* radii,
  uint32_t n, const double* corr, const double* lam, const double* ln_k,
  double alive_origin, sif_real* out) {

  const uint32_t n_bins = n - 1;
  double* ln_mid = malloc((size_t)n_bins * sizeof(double));
  double* ln_R = malloc((size_t)n * sizeof(double));
  double* ln_S = malloc((size_t)n * sizeof(double));

  if (!ln_mid || !ln_R || !ln_S) {
    SIF_LOG_ERROR(TAG, "failed to allocate the density workspace");
    free(ln_mid);
    free(ln_R);
    free(ln_S);
    return SIF_ERR_ALLOC;
  }

  for (uint32_t i = 0; i < n_bins; i++)
    ln_mid[i] = log(0.5 * (f->S[i] + f->S[i + 1]));
  for (uint32_t i = 0; i < n; i++) {
    ln_R[i] = log((double)radii[i]);
    ln_S[i] = log(f->S[i]);
  }

  double alive = alive_origin;

  for (int32_t i = (int32_t)n - 1; i >= 0; i--) {
    const uint32_t k = (uint32_t)i;
    const double ln_s = ln_S[k];

    /* Radius k sits between bin centres k (smaller S) and k - 1 (larger S);
     * the first and last radii extrapolate from the two nearest centres. */
    uint32_t a, b;
    if (k == 0) {
      a = 1;
      b = 0;
    } else if (k == n - 1) {
      a = n_bins - 1;
      b = n_bins - 2;
    } else {
      a = k;
      b = k - 1;
    }
    const double c_raw = corr[a] + (corr[b] - corr[a]) /
                                     (ln_mid[b] - ln_mid[a]) *
                                     (ln_s - ln_mid[a]);
    const double c = c_raw < EP_EMU_CORR_MAX ? c_raw : EP_EMU_CORR_MAX;

    if (k < n - 1)
      alive *= exp(-lam[k]);

    /* dS/dR through the logarithms: S is close to a power law in R, and
     * differenced directly it was 0.5% off at 48 radii; this way, 0.007%. */
    const double dS_dR =
      f->S[k] / (double)radii[k] * fabs(grad(ln_S, ln_R, n, k));
    double v = f->f_up[k] * exp(c) * alive * dS_dR;
    if (ln_k) {
      /* Void-in-cloud, carried to the radius as the correction is, and held
       * at or below zero: an extrapolated end must not make K exceed one. */
      const double lk = ln_k[a] + (ln_k[b] - ln_k[a]) /
                                    (ln_mid[b] - ln_mid[a]) *
                                    (ln_s - ln_mid[a]);
      v *= exp(lk < 0.0 ? lk : 0.0);
    }
    out[k] = (sif_real)(v > 0.0 ? v : 0.0);
  }

  free(ln_mid);
  free(ln_R);
  free(ln_S);
  return SIF_OK;
}

/* --- Void-in-cloud --- */

/*
 * ln K per bin: the fraction of voids whose walk was not inside a cloud at a
 * larger radius, emulated as -Lambda_cond exp(z), with Lambda_cond the
 * slope-conditioned collapse hazard (ep_vic.c) and z the network's output.
 * X holds the single-barrier features, as computed -- before the
 * nu_origin hold, as the trainer saw them. Counts the bins whose inputs fall
 * outside the trained region into *n_outside and names the furthest.
 */
static int vic_ln_k(const sif_real* radii, uint32_t n, const double* S,
  const sif_real* barrier, const sif_real* collapse,
  const double* deriv_variance, const double* cov, const double* X,
  double* ln_k, uint32_t* n_outside) {

  const uint32_t n_bins = n - 1;
  int status = SIF_ERR_ALLOC;

  sif_ep_features_t fc;
  if (sif__ep_features_init(&fc, n) != SIF_OK) {
    sif__ep_features_free(&fc);
    return SIF_ERR_ALLOC;
  }

  double* Bd = malloc((size_t)n * sizeof(double));
  double* Cd = malloc((size_t)n * sizeof(double));
  double* hz = malloc((size_t)n * sizeof(double));
  double* hv = malloc((size_t)n * sizeof(double));
  double* lam_c = malloc((size_t)n_bins * sizeof(double));
  double* S_mid = malloc((size_t)n_bins * sizeof(double));
  double* ln_S = malloc((size_t)n_bins * sizeof(double));
  double* nuc = malloc((size_t)n_bins * sizeof(double));
  double* ln_nuc = malloc((size_t)n_bins * sizeof(double));
  double* cand = malloc((size_t)n_bins * V_COUNT * sizeof(double));
  double* Xv = malloc((size_t)n_bins * SIF_EP_VIC_N_IN * sizeof(double));
  double* z = malloc((size_t)n_bins * sizeof(double));

  if (!Bd || !Cd || !hz || !hv || !lam_c || !S_mid || !ln_S || !nuc ||
      !ln_nuc || !cand || !Xv || !z) {
    SIF_LOG_ERROR(TAG, "failed to allocate the void-in-cloud workspace");
    goto done;
  }

  for (uint32_t i = 0; i < n; i++) {
    Bd[i] = (double)barrier[i];
    Cd[i] = (double)collapse[i];
  }

  status =
    sif__ep_features_fill_diag(&fc, radii, n, S, collapse, deriv_variance);
  if (status != SIF_OK)
    goto done;
  sif__ep_hazard_bins(&fc, n, lam_c);

  status = sif__ep_vic_hazard(cov, S, Bd, Cd, deriv_variance, n, hz);
  if (status != SIF_OK)
    goto done;

  /* The value-only baseline is a second O(n^2) pass; only if the network
   * takes it. */
  int want_value = 0;
  for (uint32_t k = 0; k < SIF_EP_VIC_N_IN; k++)
    want_value |= SIF_EP_VIC_INPUTS[k] == V_LOG_LAM_VALUE;
  if (want_value) {
    status = sif__ep_vic_hazard_value(cov, S, Bd, Cd, deriv_variance, n, hv);
    if (status != SIF_OK)
      goto done;
  } else {
    for (uint32_t i = 0; i < n; i++)
      hv[i] = 0.0;
  }

  for (uint32_t i = 0; i < n_bins; i++) {
    S_mid[i] = 0.5 * (S[i] + S[i + 1]);
    ln_S[i] = log(S_mid[i]);
    nuc[i] = 0.5 * (fc.nu[i] + fc.nu[i + 1]);
    ln_nuc[i] = log(nuc[i]);
  }

  /* Collapse hazard accumulated to each bin's centre, as cum_lam is. */
  double cum = 0.0;
  for (int32_t i = (int32_t)n_bins - 1; i >= 0; i--) {
    double* row = cand + (size_t)i * V_COUNT;
    const double c = cum + 0.5 * lam_c[i];
    cum += lam_c[i];
    row[V_LOG_CUM_LAM_C] = log(c > VIC_LOG_FLOOR ? c : VIC_LOG_FLOOR);
  }

  for (uint32_t i = 0; i < n_bins; i++) {
    double* row = cand + (size_t)i * V_COUNT;
    for (uint32_t j = 0; j < F_COUNT; j++)
      row[j] = X[(size_t)i * F_COUNT + j];
    double target = EP_EMU_LOOKBACK * S_mid[i];
    if (target < S[n - 1])
      target = S[n - 1];
    row[V_NU_C] = nuc[i];
    row[V_NU_C_BACK] = interp_desc(S_mid, nuc, n_bins, target);
    row[V_DLNNUC_DLNS] = grad(ln_nuc, ln_S, n_bins, i);
    row[V_Y_C] = 0.5 * (fc.y[i] + fc.y[i + 1]);
    const double lv = 0.5 * (hv[i] + hv[i + 1]);
    const double lc = 0.5 * (hz[i] + hz[i + 1]);
    row[V_LOG_LAM_VALUE] = log(lv > VIC_LOG_FLOOR ? lv : VIC_LOG_FLOOR);
    row[V_LOG_LAM_COND] = log(lc > VIC_LOG_FLOOR ? lc : VIC_LOG_FLOOR);
    for (uint32_t k = 0; k < SIF_EP_VIC_N_IN; k++) {
      double v = row[SIF_EP_VIC_INPUTS[k]];
      /* nu_origin held at the trained maximum, as for the single barrier: a
       * grid started further out is the same walk. Unclamped, K moved by up
       * to 2.7% on a grid started at nu = 7.5. */
      if (SIF_EP_VIC_INPUTS[k] == F_NU_ORIGIN && v > SIF_EP_VIC_BOX_HI[k])
        v = SIF_EP_VIC_BOX_HI[k];
      Xv[(size_t)i * SIF_EP_VIC_N_IN + k] = v;
    }
  }

  status = sif__nn_eval(&SIF_EP_VIC_NN, Xv, n_bins, z);
  if (status != SIF_OK)
    goto done;

  /* Bins where the baseline sees almost no cloud have K = 1 to better than
   * 1e-5 whatever the inputs, and bins above the trained nu nothing crosses:
   * neither is a gap in what the network knows. */
  uint32_t outside = 0, worst = 0, first_out = 0, last_out = 0;
  double worst_excess = 0.0, worst_value = 0.0;
  for (uint32_t i = 0; i < n_bins; i++) {
    const double lc = 0.5 * (hz[i] + hz[i + 1]);
    const double zz = z[i] < VIC_Z_MAX ? z[i] : VIC_Z_MAX;
    ln_k[i] = -lc * exp(zz);
    if (!(lc >= VIC_GUARD_LAMBDA) ||
        X[(size_t)i * F_COUNT + F_NU] > emu_nu_hi())
      continue;
    int out = 0;
    for (uint32_t k = 0; k < SIF_EP_VIC_N_IN; k++) {
      const double v = Xv[(size_t)i * SIF_EP_VIC_N_IN + k];
      const double lo = SIF_EP_VIC_BOX_LO[k], hi = SIF_EP_VIC_BOX_HI[k];
      const double span = hi - lo > 0.0 ? hi - lo : 1.0;
      const uint32_t cand = SIF_EP_VIC_INPUTS[k];
      const int no_upper = no_upper_edge(cand);
      const int no_lower = no_lower_edge(cand);
      const double ex = (v < lo && !no_lower)
                          ? (lo - v) / span
                          : ((v > hi && !no_upper) ? (v - hi) / span : 0.0);
      if (ex > EMU_GUARD_SLACK)
        out = 1;
      if (ex > EMU_GUARD_SLACK && ex > worst_excess) {
        worst_excess = ex;
        worst = k;
        worst_value = v;
      }
    }
    if (out) {
      if (outside == 0)
        first_out = i;
      last_out = i;
      outside++;
    }
  }
  if (outside > 0) {
    SIF_LOG_WARNING(TAG,
      "void-in-cloud emulator outside its training range for R from %g to %g "
      "(%u of %u bins; %s = %.4g, trained %.4g to %.4g), the void-in-cloud "
      "correction is extrapolated there. Drop these radii or use the Monte "
      "Carlo multiplicity function.",
      (double)radii[first_out], (double)radii[last_out + 1], outside, n_bins,
      FEATURE_NAMES[SIF_EP_VIC_INPUTS[worst]], worst_value,
      SIF_EP_VIC_BOX_LO[worst], SIF_EP_VIC_BOX_HI[worst]);
  }
  *n_outside = outside;
  status = SIF_OK;

done:
  free(Bd);
  free(Cd);
  free(hz);
  free(hv);
  free(lam_c);
  free(S_mid);
  free(ln_S);
  free(nuc);
  free(ln_nuc);
  free(cand);
  free(Xv);
  free(z);
  sif__ep_features_free(&fc);
  return status;
}

/* --- The model on a given grid --- */

sif_real* sif__ep_multiplicity_function_emu_grid(const sif_real* radii,
  uint32_t n_radii, const sif_real* sigma, const sif_real* barrier,
  const double* deriv_variance, const sif_real* collapse, const double* cov,
  sif_emu_domain_t* domain, sif_option opt) {

  const int binned = (opt & SIF__EP_EMU_OUTPUT_MASK) == SIF_EP_EMU_BIN_CENTRES;

  if (domain) {
    domain->in_domain = 0;
    domain->n_bins_outside = 0;
    domain->nu_origin = 0.0f;
    domain->first_step_mass = 0.0f;
    domain->expected_error = 0.0f;
    domain->emulator_version = SIF_EP_EMU_VERSION;
  }

  if (validate(radii, n_radii, sigma, barrier, deriv_variance) != SIF_OK ||
      (collapse &&
        validate_collapse(radii, n_radii, collapse, cov) != SIF_OK)) {
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }

  const uint32_t n = n_radii;
  const uint32_t n_bins = n - 1;

  sif_ep_features_t f;
  if (sif__ep_features_init(&f, n) != SIF_OK) {
    sif__ep_features_free(&f);
    return NULL;
  }

  double* S = malloc((size_t)n * sizeof(double));
  double* lam = malloc((size_t)n_bins * sizeof(double));
  double* X = malloc((size_t)n_bins * F_COUNT * sizeof(double));
  double* Xn = malloc((size_t)n_bins * SIF_EP_EMU_N_IN * sizeof(double));
  double* corr = malloc((size_t)n_bins * sizeof(double));
  double* ln_k = collapse ? malloc((size_t)n_bins * sizeof(double)) : NULL;
  sif_real* out =
    sif_calloc_aligned((size_t)(binned ? n_bins : n), sizeof(sif_real));

  if (!S || !lam || !X || !Xn || !corr || !out || (collapse && !ln_k)) {
    SIF_LOG_ERROR(TAG, "failed to allocate the emulator workspace");
    goto fail;
  }

  for (uint32_t i = 0; i < n; i++)
    S[i] = (double)sigma[i] * (double)sigma[i];

  if (sif__ep_features_fill_diag(&f, radii, n, S, barrier, deriv_variance) !=
      SIF_OK)
    goto fail;

  sif__ep_hazard_bins(&f, n, lam);

  if (features(&f, n, lam, X) != SIF_OK)
    goto fail;

  const double nu_large = f.nu[n - 1];
  report_domain(X, lam, radii, n_bins, nu_large, domain);

  uint32_t vic_outside = 0;
  if (collapse && vic_ln_k(radii, n, S, barrier, collapse, deriv_variance, cov,
                    X, ln_k, &vic_outside) != SIF_OK)
    goto fail;
  if (domain && vic_outside > 0) {
    domain->in_domain = 0;
    domain->n_bins_outside += vic_outside;
    domain->expected_error = (sif_real)SIF_EP_EMU_ERROR_OUT_DOMAIN;
  }

  /* A walk starting further out than any training walk is the same walk: above
   * nu ~ 3.5 nothing has crossed, so the Monte Carlo does not depend on where
   * the grid starts. The network was only shown origins up to the trained
   * maximum, and extrapolated past it moves the answer by up to 0.4% at
   * nu_origin = 8; held at the maximum, by under 0.1%. (v3 does not take
   * nu_origin: its walks all started at nu ~ 8.) */
  const int k_origin = emu_input(F_NU_ORIGIN);
  for (uint32_t i = 0; i < n_bins; i++) {
    const double* row = X + (size_t)i * F_COUNT;
    double* in = Xn + (size_t)i * SIF_EP_EMU_N_IN;
    for (uint32_t k = 0; k < SIF_EP_EMU_N_IN; k++)
      in[k] = row[SIF_EP_EMU_INPUTS[k]];
    if (k_origin >= 0 && in[k_origin] > SIF_EP_EMU_BOX_HI[k_origin])
      in[k_origin] = SIF_EP_EMU_BOX_HI[k_origin];
  }

  if (sif__nn_eval(&SIF_EP_EMU_NN, Xn, n_bins, corr) != SIF_OK)
    goto fail;

  /* The correction multiplies the HAZARD. Everything downstream of this line
   * is bounded by construction: 1 - exp(-Lambda) stays in [0, 1] however
   * wrong the network is, so the multiplicity cannot come out negative and
   * cannot integrate above one. */
  for (uint32_t i = 0; i < n_bins; i++) {
    /* Bounded before the exponential, not after it. The network output is
     * unbounded, and testing the product with isfinite() afterwards is exactly
     * the pattern sif__ep_cholesky avoids: the release build carries
     * -ffast-math, under which the compiler may assume no infinity ever
     * appears and fold the predicate away. A ceiling on the exponent cannot be
     * optimised out, and at e^40 the hazard already saturates the survival to
     * one -- so anything above it is the same answer, reached honestly. */
    const double c = corr[i] < EP_EMU_CORR_MAX ? corr[i] : EP_EMU_CORR_MAX;
    const double scaled = lam[i] * exp(c);

    lam[i] = scaled > 0.0 ? scaled : 0.0;
  }

  const double alive_origin = 1.0 - sif__ep_upper_tail(nu_large);

  if (binned) {
    sif__ep_survival(lam, radii, n_bins, alive_origin, out);
    if (ln_k)
      for (uint32_t i = 0; i < n_bins; i++)
        out[i] = (sif_real)((double)out[i] * exp(ln_k[i]));
  } else if (density_at_radii(
               &f, radii, n, corr, lam, ln_k, alive_origin, out) != SIF_OK)
    goto fail;

  free(S);
  free(lam);
  free(X);
  free(Xn);
  free(corr);
  free(ln_k);
  sif__ep_features_free(&f);
  return out;

fail:
  free(S);
  free(lam);
  free(X);
  free(Xn);
  free(corr);
  free(ln_k);
  sif_free_aligned(out);
  sif__ep_features_free(&f);
  return NULL;
}

/* --- The entry point --- */

/*
 * Where the slice of the lattice starts, as B / sigma (and delta_c / sigma
 * with void-in-cloud) at its largest radius. Further out nothing has crossed
 * and the answer does not move, so the margin over the ~3.5 the model needs
 * costs a few lattice points and nothing else; 4.5 is also what a void-in-cloud
 * grid needs not to miss the clouds beyond it.
 */
#define EP_EMU_NU_START 4.5

/* Below this at the end of the lattice, walks start above the barrier in
 * numbers the emulator was measured to mishandle: reported. */
#define EP_EMU_NU_ENOUGH 4.0

/* Spacing in ln k of the table the void-in-cloud covariance is quadratured
 * on: the covariance's integrand carries W^2 ~ (kR)^-4, which converges at
 * far coarser sampling than the derivative variance does. */
#define EP_EMU_COV_DLNK 0.004

static int validate_request(const sif_walk_t* walk, const sif_real* barrier,
  const sif_real* radii, uint32_t n_radii, int binned) {

  if (!walk || !barrier || !radii) {
    SIF_LOG_ERROR(TAG, "walk, barrier and radii are required");
    return SIF_ERR_INVALID;
  }

  if (walk->n_radii < 4) {
    SIF_LOG_ERROR(
      TAG, "walk: %u lattice radii (expected at least 4)", walk->n_radii);
    return SIF_ERR_INVALID;
  }

  if (n_radii < (binned ? 2u : 1u)) {
    SIF_LOG_ERROR(TAG, "radii: %u (expected at least %u%s)", n_radii,
      binned ? 2u : 1u, binned ? " for bin averages" : "");
    return SIF_ERR_INVALID;
  }

  const sif_real lo = walk->radii[0];
  const sif_real hi = walk->radii[walk->n_radii - 1];

  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] >= lo && radii[i] <= hi)) {
      SIF_LOG_ERROR(TAG,
        "radii[%u]: %g (expected within the walk's lattice, %g to %g)", i,
        (double)radii[i], (double)lo, (double)hi);
      return SIF_ERR_INVALID;
    }
    if (i > 0 && !(radii[i] > radii[i - 1])) {
      SIF_LOG_ERROR(TAG,
        "radii[%u]: %g after %g (expected strictly increasing)", i,
        (double)radii[i], (double)radii[i - 1]);
      return SIF_ERR_INVALID;
    }
  }

  return SIF_OK;
}

/*
 * The covariance between the slice's radii, for void-in-cloud. The walk keeps
 * P(k) only at the kernel's nodes, which are too coarse to quadrature the
 * window on directly; between them the spectrum is the cubic in ln P through
 * the four nearest -- in the logarithm here, unlike the kernel, because this
 * is not a linear map and positivity is what the Gram form needs.
 */
static double* slice_covariance(
  const sif_walk_t* walk, uint32_t lo, uint32_t n_slice) {

  const uint32_t n_k = walk->n_k;

  for (uint32_t m = 0; m < n_k; m++) {
    if (!(walk->pk[m] > 0.0f)) {
      SIF_LOG_ERROR(TAG,
        "collapse: pk[%u] at k = %g is %g (expected positive: the "
        "void-in-cloud covariance is interpolated in ln P)",
        m, (double)walk->k[m], (double)walk->pk[m]);
      sif__error_status_set(SIF_ERR_INVALID);
      return NULL;
    }
  }

  const double lk0 = log((double)walk->k[0]);
  const double lk1 = log((double)walk->k[n_k - 1]);
  const uint32_t n_tab = (uint32_t)ceil((lk1 - lk0) / EP_EMU_COV_DLNK) + 1;

  double* lk = malloc((size_t)n_k * sizeof(double));
  double* lp = malloc((size_t)n_k * sizeof(double));
  sif_real* kt = malloc((size_t)n_tab * sizeof(sif_real));
  sif_real* pt = malloc((size_t)n_tab * sizeof(sif_real));
  if (!lk || !lp || !kt || !pt) {
    SIF_LOG_ERROR(TAG, "failed to allocate the void-in-cloud P(k) table");
    free(lk);
    free(lp);
    free(kt);
    free(pt);
    return NULL;
  }

  for (uint32_t m = 0; m < n_k; m++) {
    lk[m] = log((double)walk->k[m]);
    lp[m] = log((double)walk->pk[m]);
  }

  uint32_t iv = 0;
  for (uint32_t i = 0; i < n_tab; i++) {
    /* The ends are the nodes themselves, so the table spans exactly the
     * range the kernel integrated over. */
    const double x = (i + 1 == n_tab)
                       ? lk1
                       : lk0 + (lk1 - lk0) * (double)i / (double)(n_tab - 1);
    while (iv + 2 < n_k && x > lk[iv + 1])
      iv++;

    uint32_t s = (iv > 0) ? iv - 1 : 0;
    if (s + 4 > n_k)
      s = n_k - 4;

    double v = 0.0;
    for (uint32_t p = 0; p < 4; p++) {
      double basis = 1.0;
      for (uint32_t q = 0; q < 4; q++)
        if (q != p)
          basis *= (x - lk[s + q]) / (lk[s + p] - lk[s + q]);
      v += lp[s + p] * basis;
    }

    kt[i] = (i + 1 == n_tab) ? walk->k[n_k - 1]
            : (i == 0)       ? walk->k[0]
                             : (sif_real)exp(x);
    pt[i] = (sif_real)exp(v);
  }

  double* cov = sif_delta_covariance_pk(
    kt, pt, n_tab, walk->radii + lo, n_slice, NULL, NULL, NULL, walk->window);

  free(lk);
  free(lp);
  free(kt);
  free(pt);
  return cov;
}

/*
 * R f at fractional lattice position t of the slice: the cubic through the
 * four nearest values of ln(R f), which is smooth where f itself falls by
 * orders of magnitude, or the straight line between the two nearest where one
 * of the four is not positive.
 */
static double rf_at(
  const double* rf, const double* ln_rf, uint32_t n_slice, double t) {

  int64_t c = (int64_t)floor(t);
  if (c < 0)
    c = 0;
  if (c > (int64_t)n_slice - 2)
    c = (int64_t)n_slice - 2;

  int64_t s = c - 1;
  if (s < 0)
    s = 0;
  if (s + 4 > (int64_t)n_slice)
    s = (int64_t)n_slice - 4;

  int positive = 1;
  for (int64_t p = s; p < s + 4; p++)
    if (!(rf[p] > 0.0))
      positive = 0;

  if (!positive) {
    const double u = t - (double)c;
    return (1.0 - u) * rf[c] + u * rf[c + 1];
  }

  double v = 0.0;
  for (int64_t p = 0; p < 4; p++) {
    double basis = 1.0;
    for (int64_t q = 0; q < 4; q++)
      if (q != p)
        basis *= (t - (double)(s + q)) / (double)(p - q);
    v += ln_rf[s + p] * basis;
  }
  return exp(v);
}

/*
 * The smallest lattice index, at or beyond `hi`, from which `barrier` / sigma
 * stays at or above EP_EMU_NU_START all the way out; the last index if there
 * is none. Searched from the outer end inward: a barrier that rises toward
 * small sigma can have B / sigma high at `hi` and dip below the start again
 * further out, where walks still cross.
 */
static int64_t slice_end(
  const sif_walk_t* walk, const sif_real* barrier, int64_t hi) {

  int64_t end = (int64_t)walk->n_radii;
  while (end > hi && (double)barrier[end - 1] / (double)walk->sigma[end - 1] >=
                       EP_EMU_NU_START)
    end--;
  if (end > (int64_t)walk->n_radii - 1)
    end = (int64_t)walk->n_radii - 1;
  return end;
}

sif_real* sif_ep_multiplicity_function_emu(const sif_walk_t* walk,
  const sif_real* barrier, const sif_real* collapse, const sif_real* radii,
  uint32_t n_radii, sif_emu_domain_t* domain, sif_option opt) {

  const int binned = (opt & SIF__EP_EMU_OUTPUT_MASK) == SIF_EP_EMU_BIN_CENTRES;

  if (domain) {
    domain->in_domain = 0;
    domain->n_bins_outside = 0;
    domain->nu_origin = 0.0f;
    domain->first_step_mass = 0.0f;
    domain->expected_error = 0.0f;
    domain->emulator_version = SIF_EP_EMU_VERSION;
  }

  if (validate_request(walk, barrier, radii, n_radii, binned) != SIF_OK) {
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }

  const uint32_t n = walk->n_radii;
  const double ln_r0 = log((double)walk->radii[0]);
  const double h = (log((double)walk->radii[n - 1]) - ln_r0) / (double)(n - 1);

  /* The slice: one lattice point inside the smallest radius and one beyond
   * the largest, so every requested radius has its four-point stencil, then
   * outward until the walk starts where nothing has crossed yet. */
  int64_t lo = (int64_t)floor((log((double)radii[0]) - ln_r0) / h) - 1;
  int64_t hi = (int64_t)ceil((log((double)radii[n_radii - 1]) - ln_r0) / h) + 1;
  if (lo < 0)
    lo = 0;
  if (hi > (int64_t)n - 1)
    hi = (int64_t)n - 1;

  /* The single-barrier slice, and with void-in-cloud a taller one that also
   * puts the collapse barrier past the start. The answer is anchored on the
   * single-barrier slice, so it is the one a call without collapse returns;
   * the taller slice only supplies the factor K <= 1. Applying a K measured on
   * one grid to a hazard computed on another is what would otherwise let
   * f_vic exceed f_single by up to 0.25% for deep barriers. */
  int64_t hi_one = slice_end(walk, barrier, hi);
  int64_t hi_vic = hi_one;
  if (collapse) {
    const int64_t end = slice_end(walk, collapse, hi);
    if (end > hi_vic)
      hi_vic = end;
  }

  int64_t lo_one = lo;
  while (hi_one - lo_one < 3) {
    if (hi_one < (int64_t)n - 1)
      hi_one++;
    else
      lo_one--;
  }
  while (hi_vic - lo < 3) {
    if (hi_vic < (int64_t)n - 1)
      hi_vic++;
    else
      lo--;
  }
  lo = lo_one < lo ? lo_one : lo;
  if (hi_vic < hi_one)
    hi_vic = hi_one;
  hi = hi_one;

  const double nu_top = (double)barrier[hi] / (double)walk->sigma[hi];
  if (nu_top < EP_EMU_NU_ENOUGH) {
    SIF_LOG_WARNING(TAG,
      "walk too short (B / sigma = %g at R = %g, expected >= %g), the "
      "emulated multiplicity function is unreliable. Build the kernel with a "
      "larger r_max.",
      nu_top, (double)walk->radii[hi], EP_EMU_NU_ENOUGH);
  }

  const uint32_t n_slice = (uint32_t)(hi - lo + 1);
  const sif_real* slice_radii = walk->radii + lo;
  const int taller = collapse && hi_vic > hi;

  double* cov = NULL;
  if (collapse) {
    const uint32_t n_vic = (uint32_t)(hi_vic - lo + 1);
    cov = slice_covariance(walk, (uint32_t)lo, n_vic);
    if (!cov)
      return NULL;
  }

  /* Same slice: one call does both. Taller: the single-barrier answer on its
   * own slice, then K = f_vic / f_one on the taller one. */
  sif_real* f = sif__ep_multiplicity_function_emu_grid(slice_radii, n_slice,
    walk->sigma + lo, barrier + lo, walk->deriv_variance + lo,
    taller ? NULL : (collapse ? collapse + lo : NULL), taller ? NULL : cov,
    taller ? NULL : domain, SIF_EP_EMU_AT_RADII);
  if (f && taller) {
    const uint32_t n_vic = (uint32_t)(hi_vic - lo + 1);
    sif_real* fv = sif__ep_multiplicity_function_emu_grid(slice_radii, n_vic,
      walk->sigma + lo, barrier + lo, walk->deriv_variance + lo, collapse + lo,
      cov, domain, SIF_EP_EMU_AT_RADII);
    sif_real* f1 = sif__ep_multiplicity_function_emu_grid(slice_radii, n_vic,
      walk->sigma + lo, barrier + lo, walk->deriv_variance + lo, NULL, NULL,
      NULL, SIF_EP_EMU_AT_RADII);
    if (!fv || !f1) {
      sif_free_aligned(f);
      f = NULL;
    } else {
      for (uint32_t j = 0; j < n_slice; j++) {
        double k = f1[j] > 0.0f ? (double)fv[j] / (double)f1[j] : 1.0;
        if (k > 1.0)
          k = 1.0;
        f[j] = (sif_real)((double)f[j] * k);
      }
    }
    sif_free_aligned(fv);
    sif_free_aligned(f1);
  }
  sif_free_aligned(cov);
  if (!f)
    return NULL;

  const uint32_t n_out = binned ? n_radii - 1 : n_radii;
  sif_real* out = sif_calloc_aligned((size_t)n_out, sizeof(sif_real));
  double* rf = malloc((size_t)n_slice * sizeof(double));
  double* ln_rf = malloc((size_t)n_slice * sizeof(double));
  if (!out || !rf || !ln_rf) {
    SIF_LOG_ERROR(TAG, "failed to allocate the emulator output");
    sif_free_aligned(f);
    sif_free_aligned(out);
    free(rf);
    free(ln_rf);
    return NULL;
  }

  for (uint32_t j = 0; j < n_slice; j++) {
    rf[j] = (double)slice_radii[j] * (double)f[j];
    ln_rf[j] = rf[j] > 0.0 ? log(rf[j]) : 0.0;
  }
  sif_free_aligned(f);

  /* Lattice position of a radius, counted from the slice's first point. */
  const double t0 = (double)lo;
#define SLICE_T(r) ((log((double)(r)) - ln_r0) / h - t0)

  if (!binned) {
    for (uint32_t i = 0; i < n_radii; i++)
      out[i] = (sif_real)(rf_at(rf, ln_rf, n_slice, SLICE_T(radii[i])) /
                          (double)radii[i]);
  } else {
    /* The integral of f dR over each bin is that of R f over ln R, taken
     * piece by piece between lattice points so each piece sees one cubic. */
    static const double gl_x[4] = {-0.8611363115940526, -0.3399810435848563,
      0.3399810435848563, 0.8611363115940526};
    static const double gl_w[4] = {0.3478548451374538, 0.6521451548625461,
      0.6521451548625461, 0.3478548451374538};

    for (uint32_t i = 0; i + 1 < n_radii; i++) {
      const double ta = SLICE_T(radii[i]);
      const double tb = SLICE_T(radii[i + 1]);
      double integral = 0.0;

      for (double a = ta; a < tb;) {
        double b = floor(a) + 1.0;
        if (b > tb)
          b = tb;
        const double mid = 0.5 * (a + b);
        const double half = 0.5 * (b - a);
        for (int g = 0; g < 4; g++)
          integral +=
            gl_w[g] * half * rf_at(rf, ln_rf, n_slice, mid + half * gl_x[g]);
        a = b;
      }

      out[i] =
        (sif_real)(integral * h / ((double)radii[i + 1] - (double)radii[i]));
    }
  }
#undef SLICE_T

  free(rf);
  free(ln_rf);
  return out;
}

#undef TAG
