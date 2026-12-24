/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Excursion-set void size functions: Sheth & van de Weygaert (2004) and the
 * volume-conserving Vdn variant, in the notation of Jennings, Li & Hu, MNRAS
 * 434 (2013) 2167, arXiv:1304.6087.
 *
 * Both models share one multiplicity function and one Lagrangian abundance.
 * They part company only at the mapping to Eulerian radii: SvdW conserves
 * number, Vdn conserves volume, and in the code that is the single choice of
 * which radius goes into the volume denominator.
 *
 * The EVM model replaces both ends of that chain: a moving barrier calibrated
 * on the z = 99 catalogues, whose first crossing comes from the emulator, and
 * a volume-conserving mapping times a fitted correction.
 */

#include "sif/model/size_function.h"

#include "model/cosmology_internal.h"
#include "sif/model/delta_moments.h"
#include "sif/model/excursion_set.h"
#include "sif/model/variance_kernel.h"
#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "structures/results_internal.h"
#include "utils/logger_internal.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define TAG "model.size_function"

/* --- Spherical evolution --- */

/*
 * Both contrasts are functions of the single parameter eta of the
 * Einstein-de Sitter expansion solution, so converting between them means
 * eliminating eta, which has no closed form.
 */

/* Below this the closed forms lose more than half their digits to
 * cancellation, while the series are exact to double precision. */
#define EDS_SERIES_SWITCH 1e-2

#define EDS_ETA_MIN 1e-8
#define EDS_ETA_MAX 30.0

#define BRENT_TOL      1e-12
#define BRENT_MAX_ITER 100

/* sinh(eta) - eta, whose leading terms cancel exactly. */
static double sinh_minus(double eta) {
  if (eta < EDS_SERIES_SWITCH) {
    const double e2 = eta * eta;
    return eta * e2 / 6.0 * (1.0 + e2 / 20.0 + e2 * e2 / 840.0);
  }
  return sinh(eta) - eta;
}

/* delta_L(eta), decreasing from 0. */
static double eds_linear(double eta, const void* ctx) {
  (void)ctx;
  return -0.15 * pow(6.0 * sinh_minus(eta), 2.0 / 3.0);
}

/* delta_NL(eta), decreasing from 0 to -1. */
static double eds_nonlinear(double eta, const void* ctx) {
  (void)ctx;
  if (eta < EDS_SERIES_SWITCH) {
    /* (9/2) (eta^3/6)^2 / (eta^2/2)^3 is exactly 1, so the ratio is taken
     * between the bracketed corrections rather than the raw differences,
     * which would cancel away nine digits before dividing. */
    const double e2 = eta * eta;
    const double num = 1.0 + e2 / 20.0 + e2 * e2 / 840.0;
    const double den = 1.0 + e2 / 12.0 + e2 * e2 / 360.0;
    return num * num / (den * den * den) - 1.0;
  }
  const double s = sinh(eta) - eta;
  const double c = cosh(eta) - 1.0;
  return 4.5 * s * s / (c * c * c) - 1.0;
}

/* Brent's method on g(x, ctx) == target. Every g here is smooth and strictly
 * monotone. */
static int brent(double (*g)(double, const void*), const void* ctx,
  double target, double lo, double hi, double* root) {

  double a = lo, b = hi;
  double fa = g(a, ctx) - target;
  double fb = g(b, ctx) - target;

  if (!(fa * fb < 0.0))
    return SIF_ERR_RANGE;

  if (fabs(fa) < fabs(fb)) {
    double t = a;
    a = b;
    b = t;
    t = fa;
    fa = fb;
    fb = t;
  }

  double c = a, fc = fa, d = 0.0;
  bool bisected = true;

  for (int it = 0; it < BRENT_MAX_ITER; it++) {
    if (fb == 0.0 || fabs(b - a) < BRENT_TOL * (fabs(b) + 1.0))
      break;

    double s;
    if (fa != fc && fb != fc) {
      s = a * fb * fc / ((fa - fb) * (fa - fc)) +
          b * fa * fc / ((fb - fa) * (fb - fc)) +
          c * fa * fb / ((fc - fa) * (fc - fb));
    } else {
      s = b - fb * (b - a) / (fb - fa);
    }

    const double bound = 0.25 * (3.0 * a + b);
    bool take_bisection = !(s > fmin(bound, b) && s < fmax(bound, b)) ||
                          (bisected && fabs(s - b) >= 0.5 * fabs(b - c)) ||
                          (!bisected && fabs(s - b) >= 0.5 * fabs(c - d)) ||
                          (bisected && fabs(b - c) < BRENT_TOL) ||
                          (!bisected && fabs(c - d) < BRENT_TOL);

    if (take_bisection)
      s = 0.5 * (a + b);
    bisected = take_bisection;

    const double fs = g(s, ctx) - target;
    d = c;
    c = b;
    fc = fb;

    if (fa * fs < 0.0) {
      b = s;
      fb = fs;
    } else {
      a = s;
      fa = fs;
    }

    if (fabs(fa) < fabs(fb)) {
      double t = a;
      a = b;
      b = t;
      t = fa;
      fa = fb;
      fb = t;
    }
  }

  *root = b;
  return SIF_OK;
}

/*
 * The spherical top-hat in the background of a cosmology, without radiation
 * and with a dark energy that does not cluster, in u = ln(1 + delta) and
 * x = ln a, ' = d/dx:
 *
 *     u'' = u'^2 / 3 - q(a) u' + 3/2 Om(a) (e^u - 1),   q = 2 + dlnH/dlna
 *
 * which is delta'' + q delta' - (4/3) delta'^2 / (1 + delta) =
 * (3/2) Om(a) delta (1 + delta) rewritten so that nothing diverges as delta
 * approaches -1. The linear contrast obeys the same equation without its
 * non-linear terms, D'' = -q D' + 3/2 Om(a) D.
 *
 * The epoch of the voids is a = 1: the background is the cosmology as written
 * by an observer there, sif__cosmology_at().
 *
 * Both runs start at the same a0, deep in matter domination, on the growing
 * mode: D = a, and delta to third order in the linear contrast d,
 * delta = d + (17/21) d^2 + (341/567) d^3 (Bernardeau 1992), with d small
 * enough for the next order to be below double precision.
 */

/* Latest start: in flat LambdaCDM (1 / Omega_m - 1) a^3 is then below 1e-9 for
 * Omega_m > 0.5%. Curvature fades only as a, but it changes the two runs
 * alike, and so not their ratio. */
#define SPH_A_START_MAX 1e-3
/* Largest |linear contrast| at the start: the fourth order is ~1e-16. */
#define SPH_D_START_MAX 1e-4
/* RK4 step in ln a: a global error of ~1e-11 on delta_L, measured against
 * an adaptive DOP853 at rtol 1e-12. */
#define SPH_STEP 2e-3
/* The bracket in delta_L the inverse searches: -1e4 is delta_NL ~ -0.99996. */
#define SPH_LINEAR_MIN -1e4

typedef struct {
  /* The background at the epoch of the voids. */
  double m, k, de, w0, wa;
  double a0;     /* start of both runs */
  double growth; /* D(1) on D = a at a0 */
} spherical_ctx_t;

/* Om(a) and q(a) at x = ln a; false where E^2 is not positive. */
static bool spherical_background(
  double x, const spherical_ctx_t* c, double* om, double* q) {
  /* Each density over that of matter today, times a^3. */
  const double a = exp(x);
  const double w = c->w0 + c->wa * (1.0 - a);
  const double k = c->k * a;
  const double de =
    c->de * exp(-3.0 * ((c->w0 + c->wa) * x + c->wa * (1.0 - a)));
  const double total = c->m + k + de;
  *om = c->m / total;
  *q = 2.0 - 0.5 * (3.0 * c->m + 2.0 * k + 3.0 * (1.0 + w) * de) / total;
  return total > 0.0;
}

/* One RK4 step of the non-linear equation, y = (u, u'), or of the linear one,
 * y = (D, D'). */
static void spherical_step(
  double x, double h, const spherical_ctx_t* c, bool linear, double y[2]) {
  double k[4][2], t[2];
  const double xs[4] = {x, x + 0.5 * h, x + 0.5 * h, x + h};
  const double fs[4] = {0.0, 0.5, 0.5, 1.0};
  double om = 0.0, q = 0.0;
  for (int s = 0; s < 4; s++) {
    t[0] = y[0] + (s ? fs[s] * h * k[s - 1][0] : 0.0);
    t[1] = y[1] + (s ? fs[s] * h * k[s - 1][1] : 0.0);
    if (s != 2) /* the two middle stages share their x */
      (void)spherical_background(xs[s], c, &om, &q);
    k[s][0] = t[1];
    k[s][1] = linear ? 1.5 * om * t[0] - q * t[1]
                     : t[1] * t[1] / 3.0 - q * t[1] + 1.5 * om * expm1(t[0]);
  }
  for (int i = 0; i < 2; i++)
    y[i] += h / 6.0 * (k[0][i] + 2.0 * k[1][i] + 2.0 * k[2][i] + k[3][i]);
}

/* From a0 to a = 1, in steps of at most SPH_STEP. */
static void spherical_run(const spherical_ctx_t* c, bool linear, double y[2]) {
  const double x0 = log(c->a0);
  const uint32_t n = (uint32_t)ceil(-x0 / SPH_STEP);
  const double h = -x0 / n;
  for (uint32_t i = 0; i < n; i++)
    spherical_step(x0 + i * h, h, c, linear, y);
}

/* delta_NL at a = 1 of the shell whose linear contrast there is delta_l. */
static double spherical_nonlinear(double delta_l, const void* vctx) {
  const spherical_ctx_t* c = vctx;
  const double d = delta_l * c->a0 / c->growth;
  const double delta0 = d + 17.0 / 21.0 * d * d + 341.0 / 567.0 * d * d * d;
  const double ddelta0 = d + 34.0 / 21.0 * d * d + 341.0 / 189.0 * d * d * d;
  double y[2] = {log1p(delta0), ddelta0 / (1.0 + delta0)};
  spherical_run(c, false, y);
  return expm1(y[0]);
}

/* Start the runs early enough for linear contrasts up to |delta_l|. */
static void spherical_start(spherical_ctx_t* c, double delta_l) {
  c->a0 = SPH_A_START_MAX;
  for (int pass = 0; pass < 2; pass++) {
    double y[2] = {c->a0, c->a0};
    spherical_run(c, true, y);
    c->growth = y[0];
    const double latest = SPH_D_START_MAX * c->growth / fabs(delta_l);
    if (c->a0 <= latest)
      break;
    if (pass == 0)
      c->a0 = 0.99 * latest;
  }
}

/* The background at redshift z; already logged if there is none. */
static int spherical_ctx_init(
  spherical_ctx_t* c, const sif_cosmology_t* cosmo, double z) {
  if (!cosmo) {
    SIF_LOG_ERROR(TAG, "no cosmology, which SIF_SPHERICAL_LCDM needs");
    return SIF_ERR_INVALID;
  }
  /* Dark energy takes the place of radiation. */
  sif_cosmology_t matter = *cosmo, at;
  matter.Omega_r = 0.0;
  const int status = sif__cosmology_at(&matter, z, &at);
  if (status != SIF_OK)
    return status;

  c->m = at.Omega_m;
  c->k = at.Omega_k;
  c->de = sif__cosmology_omega_de(&at);
  c->w0 = at.w0;
  c->wa = at.wa;
  if (!(c->m > 0.0)) {
    SIF_LOG_ERROR(TAG, "Omega_m: %g (expected > 0)", c->m);
    return SIF_ERR_INVALID;
  }
  if (c->de > 0.0 && !(c->w0 + c->wa < 0.0)) {
    SIF_LOG_ERROR(TAG, "w0 + wa: %g (expected < 0)", cosmo->w0 + cosmo->wa);
    return SIF_ERR_INVALID;
  }
  const double x0 = log(SPH_A_START_MAX);
  for (int i = 0; i < 1000; i++) {
    double om, q;
    const double x = x0 * (1.0 - i / 999.0);
    if (!spherical_background(x, c, &om, &q)) {
      SIF_LOG_ERROR(TAG, "E(z)^2: not positive at z = %g (expected > 0)",
        (1.0 + z) * exp(-x) - 1.0);
      return SIF_ERR_RANGE;
    }
  }
  return SIF_OK;
}

sif_real sif_spherical_map_nonlinear(sif_real delta_linear,
  const sif_cosmology_t* cosmo, double z, sif_option opt) {
  const double d = (double)delta_linear;

  if (!(d < 0.0)) {
    SIF_LOG_ERROR(TAG,
      "delta_linear is %g, must be strictly negative; only the expanding "
      "branch of the spherical solution is implemented",
      d);
    return (sif_real)0.0;
  }

  const sif_option method = opt & SIF__SPHERICAL_MASK;

  if (method == SIF_SPHERICAL_B94) {
    const double c = SIF_SPHERICAL_EXPANSION_C;
    return (sif_real)(pow(1.0 - d / c, -c) - 1.0);
  }

  if (method == SIF_SPHERICAL_LCDM) {
    spherical_ctx_t ctx;
    const int status = spherical_ctx_init(&ctx, cosmo, z);
    if (status != SIF_OK) {
      sif__error_status_set(status);
      return (sif_real)0.0;
    }
    spherical_start(&ctx, d);
    return (sif_real)spherical_nonlinear(d, &ctx);
  }

  double eta;
  if (brent(eds_linear, NULL, d, EDS_ETA_MIN, EDS_ETA_MAX, &eta) != SIF_OK) {
    SIF_LOG_ERROR(TAG,
      "delta_linear = %g lies outside the range the parametric solution is "
      "bracketed over",
      d);
    return (sif_real)0.0;
  }

  return (sif_real)eds_nonlinear(eta, NULL);
}

sif_real sif_spherical_map_linear(sif_real delta_nonlinear,
  const sif_cosmology_t* cosmo, double z, sif_option opt) {
  const double d = (double)delta_nonlinear;

  if (!(d < 0.0) || !(d > -1.0)) {
    SIF_LOG_ERROR(TAG,
      "delta_nonlinear is %g, must lie strictly between -1 and 0; -1 is total "
      "evacuation and is reached only asymptotically",
      d);
    return (sif_real)0.0;
  }

  const sif_option method = opt & SIF__SPHERICAL_MASK;

  if (method == SIF_SPHERICAL_B94) {
    const double c = SIF_SPHERICAL_EXPANSION_C;
    return (sif_real)(c * (1.0 - pow(1.0 + d, -1.0 / c)));
  }

  if (method == SIF_SPHERICAL_LCDM) {
    spherical_ctx_t ctx;
    const int status = spherical_ctx_init(&ctx, cosmo, z);
    if (status != SIF_OK) {
      sif__error_status_set(status);
      return (sif_real)0.0;
    }
    /* B94 is within 0.2% of the answer in flat LambdaCDM: a tight bracket
     * first, the whole branch if that misses. */
    const double c = SIF_SPHERICAL_EXPANSION_C;
    const double guess = c * (1.0 - pow(1.0 + d, -1.0 / c));
    double root;
    spherical_start(&ctx, 1.05 * guess);
    if (brent(spherical_nonlinear, &ctx, d, 1.05 * guess, 0.95 * guess,
          &root) == SIF_OK)
      return (sif_real)root;
    spherical_start(&ctx, SPH_LINEAR_MIN);
    if (brent(spherical_nonlinear, &ctx, d, SPH_LINEAR_MIN, 1e-3 * guess,
          &root) == SIF_OK)
      return (sif_real)root;
    SIF_LOG_ERROR(TAG,
      "delta_nonlinear = %g lies outside the range the solution is "
      "bracketed over",
      d);
    return (sif_real)0.0;
  }

  double eta;
  if (brent(eds_nonlinear, NULL, d, EDS_ETA_MIN, EDS_ETA_MAX, &eta) != SIF_OK) {
    SIF_LOG_ERROR(TAG,
      "delta_nonlinear = %g lies outside the range the parametric solution is "
      "bracketed over",
      d);
    return (sif_real)0.0;
  }

  return (sif_real)eds_linear(eta, NULL);
}

/* --- The container --- */

/* Strictly increasing, not merely positive: r_min, r_max and the bin edges are
 * all read off the ends of this array, and sif__edges_from_centres builds an
 * edge grid that assumes it. sif_size_function_bbks() enforces the same thing
 * before it differentiates. */
static int check_radii(const sif_real* radii, uint32_t n_radii) {
  if (!radii || n_radii == 0) {
    SIF_LOG_ERROR(TAG, "no radii to evaluate");
    sif__error_status_set(SIF_ERR_INVALID);
    return SIF_ERR_INVALID;
  }

  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] > 0.0f)) {
      SIF_LOG_ERROR(
        TAG, "radius %u is %g, must be strictly positive", i, (double)radii[i]);
      sif__error_status_set(SIF_ERR_INVALID);
      return SIF_ERR_INVALID;
    }
    if (i > 0 && !(radii[i] > radii[i - 1])) {
      SIF_LOG_ERROR(TAG,
        "radii must be strictly increasing; index %u is %g after %g", i,
        (double)radii[i], (double)radii[i - 1]);
      sif__error_status_set(SIF_ERR_INVALID);
      return SIF_ERR_INVALID;
    }
  }

  return SIF_OK;
}

/* A size function on `radii`, with only the abundance left to fill. */
static sif_size_function_t* alloc_on_radii(
  const sif_real* radii, uint32_t n_radii, sif_option opt) {

  sif_size_function_t* out = sif__size_function_alloc(n_radii);
  if (!out)
    return NULL;

  out->options = opt;
  out->r_min = radii[0];
  out->r_max = radii[n_radii - 1];
  memcpy(out->r_centres, radii, (size_t)n_radii * sizeof(sif_real));
  sif__edges_from_centres(radii, n_radii, out->r_edges);

  return out;
}

/* --- The EVM model's constants --- */

/*
 * The barrier, B(sigma) = alpha [1 + (beta / sigma)^gamma] with
 *
 *     alpha = A |delta_L|^B q^(1 - B),  beta = beta0 q,  gamma = gamma0,
 *
 * and q = sigma12 / sigma12(z = 99): calibrated at z = 99, where q = 1, and
 * carried to any other epoch or cosmology by linear growth rescaling the
 * field. The values are the maximum a posteriori of the calibration chain,
 * whose likelihood couples the bins with a Gaussian copula.
 */
#define EVM_BARRIER_A      1.3237737269865353
#define EVM_BARRIER_B      1.3770824066206153
#define EVM_BARRIER_BETA0  0.013356100838630959
#define EVM_BARRIER_GAMMA0 0.43732816621083126

/* sigma at R = 12 Mpc of the calibration cosmology, at z = 99 and z = 0. They
 * are part of the model: the same two numbers for every cosmology. */
#define EVM_SIGMA12_Z99 0.010642019592327554
#define EVM_SIGMA12_Z0  0.8247254042480003

/* The correction's constants, the maximum a posteriori of their chain, and
 * the ln(nu) its variable u is measured from. */
#define EVM_MAPPING_A   0.19724296888525863
#define EVM_MAPPING_C1  0.23298860436156577
#define EVM_MAPPING_C2  0.7580520892356326
#define EVM_MAPPING_C3  0.77438315490006
#define EVM_MAPPING_C4  1.6591693864417552
#define EVM_LN_NU_PIVOT 0.3483074

/* What the model was fitted over. delta_L at z = 99 is the threshold the
 * barrier was calibrated on; its lower end keeps the 1% margin the fit's own
 * cut allowed. */
#define EVM_SIGMA12_MIN   0.39
#define EVM_SIGMA12_MAX   1.0
#define EVM_DELTA_Z99_MIN 0.00297
#define EVM_DELTA_Z99_MAX 0.045

/* sigma12 is sigma at 12 Mpc, whatever h makes that in Mpc/h. */
#define EVM_SIGMA12_RADIUS_MPC 12.0

/*
 * sigma at a radius inside the walk's lattice: the straight line in ln sigma
 * against ln R. The correction was fitted to sigma interpolated like this, and
 * the lattice is fine enough that a cubic would move it by about 1e-5.
 */
static double walk_sigma_at(const sif_walk_t* walk, double radius) {
  const uint32_t n = walk->n_radii;
  const double ln_r0 = log((double)walk->radii[0]);
  const double step =
    (log((double)walk->radii[n - 1]) - ln_r0) / (double)(n - 1);
  const double t = (log(radius) - ln_r0) / step;

  int64_t c = (int64_t)floor(t);
  if (c < 0)
    c = 0;
  if (c > (int64_t)n - 2)
    c = (int64_t)n - 2;

  const double u = t - (double)c;
  return exp((1.0 - u) * log((double)walk->sigma[c]) +
             u * log((double)walk->sigma[c + 1]));
}

/* --- Where the multiplicity function comes from --- */

/*
 * Every model needs the same quantity from its multiplicity function: dF/dln
 * r_L, the fraction of mass in voids per ln of Lagrangian radius, at the
 * Lagrangian radii. The analytic formula gives it as f(sigma) dln(1/sigma)/dln
 * r_L; the emulator and the Monte Carlo give the density per unit radius, so
 * r_L times that.
 */

/* The void barrier against sigma, positive and crossed upwards: alpha [1 +
 * (beta / sigma)^gamma], or the constant alpha when beta is 0. */
typedef struct {
  double alpha, beta, gamma;
} barrier_t;

/* Lattice the Monte Carlo walks on, and how far beyond the largest radius it
 * starts: where B / sigma is this large, no walk has crossed yet. */
#define MC_DLN_R    0.02
#define MC_NU_START 5.0

static sif_real* barrier_on(
  const sif_real* sigma, uint32_t n, const barrier_t* b) {
  if (b->beta > 0.0)
    return sif_ep_barrier_smt(
      sigma, n, (sif_real)b->alpha, (sif_real)b->beta, (sif_real)b->gamma);

  sif_real* out = sif_malloc_aligned((size_t)n * sizeof(sif_real));
  if (!out) {
    SIF_LOG_ERROR(TAG, "failed to allocate the barrier");
    return NULL;
  }
  for (uint32_t i = 0; i < n; i++)
    out[i] = (sif_real)b->alpha;
  return out;
}

/* The collapse barrier, delta_c at every radius, or NULL without one. */
static int collapse_on(uint32_t n, double delta_c, sif_real** out) {
  *out = NULL;
  if (!(delta_c > 0.0))
    return SIF_OK;
  *out = sif_malloc_aligned((size_t)n * sizeof(sif_real));
  if (!*out) {
    SIF_LOG_ERROR(TAG, "failed to allocate the collapse barrier");
    return SIF_ERR_ALLOC;
  }
  for (uint32_t i = 0; i < n; i++)
    (*out)[i] = (sif_real)delta_c;
  return SIF_OK;
}

static double* alloc_doubles(uint32_t n) {
  double* out = malloc((size_t)n * sizeof(double));
  if (!out)
    SIF_LOG_ERROR(TAG, "failed to allocate the multiplicity function");
  return out;
}

/* Analytic, from the spectrum. */
static double* dfdlnr_analytic_pk(const sif_real* k, const sif_real* pk,
  uint32_t n_points, const sif_real* lagrangian, uint32_t n, sif_real delta_v,
  sif_real delta_c) {

  /* The barriers are calibrated against top-hat smoothing, so the window is
   * not the caller's to choose here. */
  const sif_option moment_opt = SIF_DELTA_FILTER_TOP_HAT;

  sif_delta_moments_t* moments =
    sif_delta_moments_pk(k, pk, n_points, lagrangian, n, 0, moment_opt);
  sif_real* slope =
    sif_delta_sigma_slope_pk(k, pk, n_points, lagrangian, n, moment_opt);
  sif_real* f = NULL;
  double* out = NULL;

  if (moments && slope) {
    const sif_real* sigma = sif_delta_moments_sigma(moments, 0);
    f = sif_svdw_multiplicity_function(sigma, n, delta_v, delta_c);
  }
  if (f && (out = alloc_doubles(n))) {
    /* dln(sigma^-1)/dln r_L = -dln(sigma)/dln r_L, positive since sigma
     * falls with scale. */
    for (uint32_t i = 0; i < n; i++)
      out[i] = (double)f[i] * -(double)slope[i];
  }

  sif_delta_moments_free(moments);
  sif_free_aligned(slope);
  sif_free_aligned(f);
  return out;
}

/* dln sigma / dln R inside the walk's lattice: central differences at the
 * lattice points, joined by straight lines. */
static double walk_slope_at(const sif_walk_t* walk, double radius) {
  const uint32_t n = walk->n_radii;
  const double ln_r0 = log((double)walk->radii[0]);
  const double step =
    (log((double)walk->radii[n - 1]) - ln_r0) / (double)(n - 1);
  const double t = (log(radius) - ln_r0) / step;

  int64_t c = (int64_t)floor(t);
  if (c < 0)
    c = 0;
  if (c > (int64_t)n - 2)
    c = (int64_t)n - 2;

  double d[2];
  for (int e = 0; e < 2; e++) {
    const int64_t j = c + e;
    const int64_t jm = j > 0 ? j - 1 : j;
    const int64_t jp = j < (int64_t)n - 1 ? j + 1 : j;
    d[e] = (log((double)walk->sigma[jp]) - log((double)walk->sigma[jm])) /
           ((double)(jp - jm) * step);
  }

  const double u = t - (double)c;
  return (1.0 - u) * d[0] + u * d[1];
}

/* Analytic, from a walk. */
static double* dfdlnr_analytic_walk(const sif_walk_t* walk,
  const sif_real* lagrangian, uint32_t n, sif_real delta_v, sif_real delta_c) {

  sif_real* sigma = malloc((size_t)n * sizeof(sif_real));
  if (!sigma) {
    SIF_LOG_ERROR(TAG, "failed to allocate sigma");
    return NULL;
  }
  for (uint32_t i = 0; i < n; i++)
    sigma[i] = (sif_real)walk_sigma_at(walk, (double)lagrangian[i]);

  sif_real* f = sif_svdw_multiplicity_function(sigma, n, delta_v, delta_c);
  double* out = f ? alloc_doubles(n) : NULL;
  if (out) {
    for (uint32_t i = 0; i < n; i++)
      out[i] = (double)f[i] * -walk_slope_at(walk, (double)lagrangian[i]);
  }

  free(sigma);
  sif_free_aligned(f);
  return out;
}

/* Emulated, from a walk. */
static double* dfdlnr_emulator(const sif_walk_t* walk, const barrier_t* b,
  double delta_c, const double* r_l, uint32_t n, sif_emu_domain_t* domain) {

  sif_real* barrier = barrier_on(walk->sigma, walk->n_radii, b);
  sif_real* collapse = NULL;
  sif_real* lagrangian = malloc((size_t)n * sizeof(sif_real));
  sif_real* f = NULL;
  double* out = NULL;

  if (!lagrangian)
    SIF_LOG_ERROR(TAG, "failed to allocate the Lagrangian radii");

  if (barrier && lagrangian &&
      collapse_on(walk->n_radii, delta_c, &collapse) == SIF_OK) {
    for (uint32_t i = 0; i < n; i++)
      lagrangian[i] = (sif_real)r_l[i];
    f = sif_ep_multiplicity_function_emu(
      walk, barrier, collapse, lagrangian, n, domain, SIF_EP_EMU_AT_RADII);
  }
  if (f && (out = alloc_doubles(n))) {
    for (uint32_t i = 0; i < n; i++)
      out[i] = (double)f[i] * r_l[i];
  }

  sif_free_aligned(barrier);
  sif_free_aligned(collapse);
  sif_free_aligned(f);
  free(lagrangian);
  return out;
}

/* sigma at one radius, from the spectrum; 0 on failure. */
static double sigma_pk_at(
  const sif_real* k, const sif_real* pk, uint32_t n_points, double radius) {
  const sif_real r = (sif_real)radius;
  sif_delta_moments_t* m =
    sif_delta_moments_pk(k, pk, n_points, &r, 1, 0, SIF_DELTA_FILTER_TOP_HAT);
  const double sigma = m ? (double)sif_delta_moments_sigma(m, 0)[0] : 0.0;
  sif_delta_moments_free(m);
  return sigma;
}

/* Monte Carlo, from the spectrum, on its own lattice: from just inside the
 * smallest bin to where no walk has crossed yet. The walks resolve far finer
 * than the radii asked for, so each radius gets the crossings over its own
 * bin, between the geometric midpoints of its neighbours, as a measured size
 * function would. */
static double* dfdlnr_montecarlo(const sif_real* k, const sif_real* pk,
  uint32_t n_points, const barrier_t* b, double delta_c, const double* r_l,
  uint32_t n, const sif_vsf_montecarlo_t* mc) {

  double* edges = malloc((size_t)(n + 1) * sizeof(double));
  if (!edges) {
    SIF_LOG_ERROR(TAG, "failed to allocate the bin edges");
    return NULL;
  }
  if (n == 1) {
    edges[0] = r_l[0] / 1.1;
    edges[1] = r_l[0] * 1.1;
  } else {
    for (uint32_t i = 1; i < n; i++)
      edges[i] = sqrt(r_l[i - 1] * r_l[i]);
    edges[0] = r_l[0] * r_l[0] / edges[1];
    edges[n] = r_l[n - 1] * r_l[n - 1] / edges[n - 1];
  }

  const double lo = edges[0] * exp(-MC_DLN_R);
  double hi = edges[n] * exp(MC_DLN_R);
  /* The barrier is at least alpha, so B / sigma is at least alpha / sigma. */
  const double max_hi = lo * exp(MC_DLN_R * (double)(SIF_COV_MAX_RADII - 1));
  for (int it = 0; it < 64 && hi < max_hi; it++) {
    const double sigma = sigma_pk_at(k, pk, n_points, hi);
    if (!(sigma > 0.0) || b->alpha / sigma >= MC_NU_START)
      break;
    hi = fmin(1.25 * hi, max_hi);
  }

  const uint32_t n_lat = (uint32_t)ceil(log(hi / lo) / MC_DLN_R) + 1;
  sif_real* lattice = malloc((size_t)n_lat * sizeof(sif_real));
  sif_real* sigma = malloc((size_t)n_lat * sizeof(sif_real));
  if (!lattice || !sigma) {
    SIF_LOG_ERROR(TAG, "failed to allocate the Monte Carlo lattice");
    free(edges);
    free(lattice);
    free(sigma);
    return NULL;
  }
  for (uint32_t j = 0; j < n_lat; j++)
    lattice[j] = (sif_real)(lo * exp(MC_DLN_R * (double)j));

  double* cov = sif_delta_covariance_pk(k, pk, n_points, lattice, n_lat, sigma,
    NULL, NULL, SIF_DELTA_FILTER_TOP_HAT);
  sif_real* barrier = cov ? barrier_on(sigma, n_lat, b) : NULL;
  sif_real* collapse = NULL;
  sif_real* f = NULL;
  double* out = NULL;

  if (barrier && collapse_on(n_lat, delta_c, &collapse) == SIF_OK) {
    f = sif_ep_multiplicity_function(lattice, n_lat, cov, barrier, collapse,
      mc->n_paths, mc->seed, NULL, SIF_DEFAULT);
  }
  if (f && (out = alloc_doubles(n))) {
    /* f is constant over each lattice bin, so the fraction crossing inside a
     * radius's bin is f times the overlap in R; per ln R, divided by the
     * bin's width in ln R. */
    for (uint32_t i = 0; i < n; i++) {
      const double a = edges[i], z = edges[i + 1];
      double crossed = 0.0;
      for (uint32_t j = 0; j + 1 < n_lat; j++) {
        const double l0 = fmax((double)lattice[j], a);
        const double l1 = fmin((double)lattice[j + 1], z);
        if (l1 > l0)
          crossed += (double)f[j] * (l1 - l0);
      }
      out[i] = crossed / log(z / a);
    }
  }

  free(edges);
  free(lattice);
  free(sigma);
  sif_free_aligned(cov);
  sif_free_aligned(barrier);
  sif_free_aligned(collapse);
  sif_free_aligned(f);
  return out;
}

/* The source an option asks for, `fallback` if it names none. */
static sif_option multiplicity_of(sif_option opt, sif_option fallback) {
  const sif_option m = opt & SIF__VSF_MULT_MASK;
  return m == SIF_VSF_MULT_DEFAULT ? fallback : m;
}

static int check_montecarlo(const sif_vsf_montecarlo_t* mc) {
  if (!mc || mc->n_paths == 0) {
    SIF_LOG_ERROR(TAG, "mc: %s (expected n_paths > 0 with SIF_VSF_MULT_MONTECARLO)",
      mc ? "n_paths = 0" : "NULL");
    sif__error_status_set(SIF_ERR_INVALID);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

static int check_walk(const sif_walk_t* walk) {
  if (!walk) {
    SIF_LOG_ERROR(TAG, "walk is required");
    sif__error_status_set(SIF_ERR_INVALID);
    return SIF_ERR_INVALID;
  }
  if ((walk->window & SIF__DELTA_FILTER_MASK) != SIF_DELTA_FILTER_TOP_HAT) {
    SIF_LOG_ERROR(TAG, "walk: Gaussian window (expected top-hat)");
    sif__error_status_set(SIF_ERR_INVALID);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

/* Radii [lo, hi] inside the walk's lattice. */
static int check_on_lattice(const sif_walk_t* walk, double lo, double hi) {
  const double lattice_lo = (double)walk->radii[0];
  const double lattice_hi = (double)walk->radii[walk->n_radii - 1];
  if (!(lo >= lattice_lo && hi <= lattice_hi)) {
    SIF_LOG_ERROR(TAG,
      "Lagrangian radii %g to %g: outside the lattice, %g to %g", lo, hi,
      lattice_lo, lattice_hi);
    sif__error_status_set(SIF_ERR_INVALID);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

/* The lattice sif_size_function_evm builds, which the calibration used too,
 * and the one the emulator gets from a spectrum. */
#define LATTICE_R_MIN 0.3
#define LATTICE_R_MAX 1000.0
#define LATTICE_DLN_R 0.02

/* A walk on that lattice, stretched to cover r_small to r_large. */
static sif_walk_t* walk_covering(const sif_real* k, const sif_real* pk,
  uint32_t n_points, double r_small, double r_large) {

  const double r_min = fmin(LATTICE_R_MIN, 0.9 * r_small);
  const double r_max = fmax(LATTICE_R_MAX, 1.1 * r_large);

  sif_variance_kernel_t* kernel =
    sif_variance_kernel_alloc(k, n_points, (sif_real)r_min, (sif_real)r_max,
      (sif_real)LATTICE_DLN_R, SIF_DELTA_FILTER_TOP_HAT);
  if (!kernel)
    return NULL;

  sif_walk_t* walk = sif_walk_pk(kernel, pk);
  sif_variance_kernel_free(kernel);
  return walk;
}

/* --- The SvdW and Vdn size functions --- */

/*
 * Both models evaluate the Lagrangian abundance
 *
 *     dn_L/dln r_L = dF/dln r_L / V(r_L)
 *
 * at r_L = r / F, and report it against the Eulerian r. SvdW conserves number
 * and leaves the amplitude alone; Vdn conserves volume and therefore divides
 * by V(r) instead of V(r_L). With a constant F the Jacobian dln r_L/dln r is
 * one, so the two differ by exactly F^3.
 *
 * The spectrum comes either as k and pk or as a walk.
 */
static sif_size_function_t* size_function(const sif_real* k, const sif_real* pk,
  uint32_t n_points, const sif_walk_t* walk, const sif_real* radii,
  uint32_t n_radii, sif_real delta_nl, sif_real delta_c,
  const sif_cosmology_t* cosmo, double z, const sif_vsf_montecarlo_t* mc,
  sif_option opt, bool conserve_volume) {

  const sif_option source = multiplicity_of(opt, SIF_VSF_MULT_ANALYTIC);

  if (check_radii(radii, n_radii) != SIF_OK)
    return NULL;
  if (source == SIF_VSF_MULT_MONTECARLO && check_montecarlo(mc) != SIF_OK)
    return NULL;

  /* The barrier the field must cross is the linear contrast of the threshold
   * asked for. */
  const sif_real delta_v = sif_spherical_map_linear(delta_nl, cosmo, z, opt);
  if (!(delta_v < 0.0f)) /* outside the expanding branch; already logged */
    return NULL;

  /* The expansion factor, (1 + delta_NL)^(-1/3): the same mass occupies
   * 1/(1 + delta_NL) times the volume. */
  const double factor = pow(1.0 + (double)delta_nl, -1.0 / 3.0);

  sif_real* lagrangian = malloc((size_t)n_radii * sizeof(sif_real));
  double* r_l = malloc((size_t)n_radii * sizeof(double));
  if (!lagrangian || !r_l) {
    SIF_LOG_ERROR(TAG, "failed to allocate the Lagrangian radii");
    free(lagrangian);
    free(r_l);
    return NULL;
  }
  for (uint32_t i = 0; i < n_radii; i++) {
    lagrangian[i] = (sif_real)((double)radii[i] / factor);
    r_l[i] = (double)lagrangian[i];
  }

  const barrier_t barrier = {-(double)delta_v, 0.0, 0.0};
  sif_emu_domain_t domain = {0};
  sif_walk_t* own_walk = NULL;
  double* dfdlnr = NULL;

  if (source == SIF_VSF_MULT_ANALYTIC) {
    if (!walk)
      dfdlnr = dfdlnr_analytic_pk(
        k, pk, n_points, lagrangian, n_radii, delta_v, delta_c);
    else if (check_on_lattice(walk, r_l[0], r_l[n_radii - 1]) == SIF_OK)
      dfdlnr =
        dfdlnr_analytic_walk(walk, lagrangian, n_radii, delta_v, delta_c);
  } else if (source == SIF_VSF_MULT_EMULATOR) {
    if (!walk)
      walk = own_walk =
        walk_covering(k, pk, n_points, r_l[0], r_l[n_radii - 1]);
    if (walk)
      dfdlnr = dfdlnr_emulator(
        walk, &barrier, (double)delta_c, r_l, n_radii, &domain);
  } else {
    if (walk) {
      k = walk->k;
      pk = walk->pk;
      n_points = walk->n_k;
    }
    dfdlnr = dfdlnr_montecarlo(
      k, pk, n_points, &barrier, (double)delta_c, r_l, n_radii, mc);
  }

  sif_size_function_t* out =
    dfdlnr ? alloc_on_radii(radii, n_radii, opt) : NULL;

  if (out) {
    const bool per_radius = (opt & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LINEAR;
    const double four_thirds_pi = 4.0 / 3.0 * SIF_PI;

    out->has_domain = source == SIF_VSF_MULT_EMULATOR;
    out->domain = domain;

    for (uint32_t i = 0; i < n_radii; i++) {
      const double r_e = (double)radii[i];
      const double volume_radius = conserve_volume ? r_e : r_l[i];
      const double volume =
        four_thirds_pi * volume_radius * volume_radius * volume_radius;

      double value = dfdlnr[i] / volume;
      if (per_radius)
        value /= r_e;

      out->vsf[i] = (sif_real)(value > 0.0 ? value : 0.0);
    }
  }

  free(lagrangian);
  free(r_l);
  free(dfdlnr);
  sif_walk_free(own_walk);
  return out;
}

sif_size_function_t* sif_size_function_svdw(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta_nl, sif_real delta_c,
  const sif_cosmology_t* cosmo, double z, const sif_vsf_montecarlo_t* mc,
  sif_option opt) {

  return size_function(k, pk, n_points, NULL, radii, n_radii, delta_nl, delta_c,
    cosmo, z, mc, opt, false);
}

sif_size_function_t* sif_size_function_svdw_walk(const sif_walk_t* walk,
  const sif_real* radii, uint32_t n_radii, sif_real delta_nl, sif_real delta_c,
  const sif_cosmology_t* cosmo, double z, const sif_vsf_montecarlo_t* mc,
  sif_option opt) {

  if (check_walk(walk) != SIF_OK)
    return NULL;
  return size_function(NULL, NULL, 0, walk, radii, n_radii, delta_nl, delta_c,
    cosmo, z, mc, opt, false);
}

sif_size_function_t* sif_size_function_vdn(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta_nl, sif_real delta_c,
  const sif_cosmology_t* cosmo, double z, const sif_vsf_montecarlo_t* mc,
  sif_option opt) {

  return size_function(k, pk, n_points, NULL, radii, n_radii, delta_nl, delta_c,
    cosmo, z, mc, opt, true);
}

sif_size_function_t* sif_size_function_vdn_walk(const sif_walk_t* walk,
  const sif_real* radii, uint32_t n_radii, sif_real delta_nl, sif_real delta_c,
  const sif_cosmology_t* cosmo, double z, const sif_vsf_montecarlo_t* mc,
  sif_option opt) {

  if (check_walk(walk) != SIF_OK)
    return NULL;
  return size_function(NULL, NULL, 0, walk, radii, n_radii, delta_nl, delta_c,
    cosmo, z, mc, opt, true);
}

/* --- The EVM size function --- */

/*
 * ln T, the correction to the volume-conserving mapping. A symbolic-regression
 * formula rather than a derived law, so its terms have no individual meaning:
 *
 *     u = ln(B / sigma) - pivot, at the Eulerian radius
 *     w = ln(1 + delta_NL)
 *     l = ln(sigma12 / sigma12(z = 0))
 *     s = ln sigma, at the Eulerian radius
 */
static double evm_ln_correction(double u, double w, double l, double s) {
  const double q = w - l * l * w - l * u;
  const double e = u + exp(w - l * (l - q * q));
  const double u2 = u * u;
  const double shape = u2 - e * e * (EVM_MAPPING_C1 * u2 - EVM_MAPPING_C2) *
                              (u2 + u + w - exp(-l * w));
  const double offset = u - exp(w) + EVM_MAPPING_C4;

  return EVM_MAPPING_A *
         (l * (w - l * u * exp(l)) + (l * w + s + EVM_MAPPING_C3) * shape +
           offset * offset);
}

/* The calibration is in Mpc, the spectrum and the radii in Mpc/h. */
static int check_h(const sif_cosmology_t* cosmo) {
  if (!cosmo || !(cosmo->h > 0.0)) {
    if (cosmo)
      SIF_LOG_ERROR(TAG, "cosmology: h %g (expected > 0)", cosmo->h);
    else
      SIF_LOG_ERROR(TAG, "no cosmology, whose h the EVM model needs");
    sif__error_status_set(SIF_ERR_INVALID);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

sif_size_function_t* sif_size_function_evm_walk(const sif_walk_t* walk,
  const sif_real* radii, uint32_t n_radii, sif_real delta_nl,
  const sif_cosmology_t* cosmo, double z, const sif_vsf_montecarlo_t* mc,
  sif_option opt) {

  const sif_option source = multiplicity_of(opt, SIF_VSF_MULT_EMULATOR);

  if (check_walk(walk) != SIF_OK)
    return NULL;
  if (check_radii(radii, n_radii) != SIF_OK)
    return NULL;
  if (source == SIF_VSF_MULT_ANALYTIC) {
    SIF_LOG_ERROR(TAG,
      "multiplicity: analytic (expected the emulator or the Monte Carlo; the "
      "EVM barrier has no closed-form first crossing)");
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if (source == SIF_VSF_MULT_MONTECARLO && check_montecarlo(mc) != SIF_OK)
    return NULL;
  if (check_h(cosmo) != SIF_OK)
    return NULL;

  const double radius12 = EVM_SIGMA12_RADIUS_MPC * cosmo->h;
  const double lattice_lo = (double)walk->radii[0];
  const double lattice_hi = (double)walk->radii[walk->n_radii - 1];

  if (!(radius12 >= lattice_lo && radius12 <= lattice_hi)) {
    SIF_LOG_ERROR(TAG, "12 Mpc = %g Mpc/h: outside the lattice, %g to %g",
      radius12, lattice_lo, lattice_hi);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  /* The correction reads sigma at the Eulerian radii, the larger. */
  if (!((double)radii[n_radii - 1] <= lattice_hi)) {
    SIF_LOG_ERROR(TAG, "radius %g: beyond the lattice, which ends at %g",
      (double)radii[n_radii - 1], lattice_hi);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }

  /* The barrier is the linear contrast of the threshold asked for. */
  const sif_real delta_v = sif_spherical_map_linear(delta_nl, cosmo, z, opt);
  if (!(delta_v < 0.0f)) /* outside the expanding branch; already logged */
    return NULL;

  const double sigma12 = walk_sigma_at(walk, radius12);
  const double q = sigma12 / EVM_SIGMA12_Z99;
  const double depth = -(double)delta_v;

  if (sigma12 < EVM_SIGMA12_MIN || sigma12 > EVM_SIGMA12_MAX) {
    SIF_LOG_WARNING(TAG, "sigma12: %g (calibrated over %g to %g)", sigma12,
      EVM_SIGMA12_MIN, EVM_SIGMA12_MAX);
  }
  if (depth / q < EVM_DELTA_Z99_MIN || depth / q > EVM_DELTA_Z99_MAX) {
    SIF_LOG_WARNING(TAG,
      "delta_v at z = 99: %g (calibrated over %g to %g in magnitude)",
      depth / q, EVM_DELTA_Z99_MIN, EVM_DELTA_Z99_MAX);
  }

  const barrier_t barrier = {
    EVM_BARRIER_A * pow(depth, EVM_BARRIER_B) * pow(q, 1.0 - EVM_BARRIER_B),
    EVM_BARRIER_BETA0 * q, EVM_BARRIER_GAMMA0};

  /* The same mass in a volume 1 / (1 + delta_NL) times larger. */
  const double density = 1.0 + (double)delta_nl;
  const double shrink = cbrt(density);

  double* r_l = malloc((size_t)n_radii * sizeof(double));
  if (!r_l) {
    SIF_LOG_ERROR(TAG, "failed to allocate the Lagrangian radii");
    return NULL;
  }
  for (uint32_t i = 0; i < n_radii; i++)
    r_l[i] = (double)radii[i] * shrink;

  sif_emu_domain_t domain = {0};
  double* dfdlnr =
    source == SIF_VSF_MULT_EMULATOR
      ? dfdlnr_emulator(walk, &barrier, 0.0, r_l, n_radii, &domain)
      : dfdlnr_montecarlo(walk->k, walk->pk, walk->n_k, &barrier, 0.0, r_l,
          n_radii, mc);

  sif_size_function_t* out =
    dfdlnr ? alloc_on_radii(radii, n_radii, opt) : NULL;

  if (out) {
    const bool per_radius = (opt & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LINEAR;
    const double w = log(density);
    const double l = log(sigma12 / EVM_SIGMA12_Z0);

    out->has_domain = source == SIF_VSF_MULT_EMULATOR;
    out->domain = domain;

    for (uint32_t i = 0; i < n_radii; i++) {
      /* Past the last radius the multiplicity resolves it is exactly zero,
       * and ln T has long since left the range it was fitted over: at nu ~ 40
       * it is in the hundreds, which only the Gaussian fall of f holds
       * down. */
      if (!(dfdlnr[i] > 0.0)) {
        out->vsf[i] = 0.0f;
        continue;
      }

      const double r_e = (double)radii[i];
      const double sigma = walk_sigma_at(walk, r_e);
      const double nu =
        barrier.alpha * (1.0 + pow(barrier.beta / sigma, barrier.gamma)) /
        sigma;
      const double ln_t =
        evm_ln_correction(log(nu) - EVM_LN_NU_PIVOT, w, l, log(sigma));

      /* dn/dln R_L = dF/dln R_L / V(R_L), then (1 + delta_NL) for the
       * volume. */
      double value = dfdlnr[i] / (4.0 / 3.0 * SIF_PI * r_l[i] * r_l[i] * r_l[i]) *
                     density * exp(ln_t);
      if (per_radius)
        value /= r_e;

      out->vsf[i] = (sif_real)(value > 0.0 ? value : 0.0);
    }
  }

  free(r_l);
  free(dfdlnr);
  return out;
}

sif_size_function_t* sif_size_function_evm(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta_nl, const sif_cosmology_t* cosmo, double z,
  const sif_vsf_montecarlo_t* mc, sif_option opt) {

  if (check_radii(radii, n_radii) != SIF_OK || check_h(cosmo) != SIF_OK)
    return NULL;

  /* The threshold must be reachable by a void; already logged if not. */
  if (!(sif_spherical_map_linear(delta_nl, cosmo, z, opt) < 0.0f))
    return NULL;

  /* The calibration's lattice, stretched for radii or an h beyond it. */
  const double r_small = (double)radii[0] * cbrt(1.0 + (double)delta_nl);
  const double r_large = (double)radii[n_radii - 1];
  const double radius12 = EVM_SIGMA12_RADIUS_MPC * cosmo->h;

  sif_walk_t* walk = walk_covering(k, pk, n_points, fmin(r_small, radius12),
    fmax(r_large, radius12));
  if (!walk)
    return NULL;

  sif_size_function_t* out = sif_size_function_evm_walk(
    walk, radii, n_radii, delta_nl, cosmo, z, mc, opt);

  sif_walk_free(walk);
  return out;
}

#undef TAG
