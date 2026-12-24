/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/model/cosmology.h"

#include "sif/core/macros.h"
#include "sif/utils/logger.h"

#include "cosmology_internal.h"
#include "core/threads_internal.h"

#include <math.h>
#include <stdlib.h>

#define TAG "model.cosmology"

/* Width of the pieces the integral is split into. The integrand, 1/E(z), is
 * smooth, and eight Gauss-Legendre points integrate a piece this narrow to
 * about machine precision. */
#define PIECE_DZ 0.05

/* Node spacing of the distance table: Hermite error of order dz^4 D'''', some
 * 1e-9 of the distance at this spacing -- two orders below single precision.
 * Stretched for tables reaching very high redshift, to cap their size. */
#define TABLE_DZ       0.005
#define TABLE_MAX_NODE 1000000u

/* Eight-point Gauss-Legendre rule on [-1, 1]. */
static const double GL_X[8] = {-0.9602898564975363, -0.7966664774136267,
  -0.5255324099163290, -0.1834346424956498, 0.1834346424956498,
  0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
static const double GL_W[8] = {0.1012285362903763, 0.2223810344533745,
  0.3137066458778873, 0.3626837833783620, 0.3626837833783620,
  0.3137066458778873, 0.2223810344533745, 0.1012285362903763};

double sif__cosmology_omega_de(const sif_cosmology_t* c) {
  const double de = 1.0 - c->Omega_m - c->Omega_k - c->Omega_r;
  return fabs(de) < 1e-12 ? 0.0 : de;
}

/* E(z)^2 = H(z)^2 / H0^2. */
static double e2(const sif_cosmology_t* c, double z) {
  const double a1 = 1.0 + z;
  const double a2 = a1 * a1;
  const double de = sif__cosmology_omega_de(c) *
                    pow(a1, 3.0 * (1.0 + c->w0 + c->wa)) *
                    exp(-3.0 * c->wa * z / a1);
  return c->Omega_r * a2 * a2 + c->Omega_m * a2 * a1 + c->Omega_k * a2 + de;
}

int sif__cosmology_check(const sif_cosmology_t* c) {
  if (!c) {
    SIF_LOG_ERROR(TAG, "no cosmology");
    return SIF_ERR_INVALID;
  }
  if (!isfinite(c->Omega_m) || !isfinite(c->Omega_k) || !isfinite(c->Omega_r) ||
      !isfinite(c->w0) || !isfinite(c->wa) || !isfinite(c->h)) {
    SIF_LOG_ERROR(TAG, "a cosmological parameter is not a finite number");
    return SIF_ERR_INVALID;
  }
  const double de = sif__cosmology_omega_de(c);
  if (c->Omega_m < 0.0 || c->Omega_r < 0.0 || de < 0.0) {
    SIF_LOG_ERROR(TAG,
      "densities cannot be negative: Omega_m = %g, Omega_r = %g, dark energy "
      "%g (1 - Omega_m - Omega_k - Omega_r)",
      c->Omega_m, c->Omega_r, de);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

int sif__cosmology_at(
  const sif_cosmology_t* c, double z, sif_cosmology_t* out) {

  const int status = sif__cosmology_check(c);
  if (status != SIF_OK)
    return status;
  if (!(z > -1.0) || !isfinite(z)) {
    SIF_LOG_ERROR(TAG, "redshift: %g (expected finite > -1)", z);
    return SIF_ERR_INVALID;
  }
  const double e = e2(c, z);
  if (!(e > 0.0)) {
    SIF_LOG_ERROR(TAG, "E(z)^2: %g at z = %g (expected > 0)", e, z);
    return SIF_ERR_RANGE;
  }

  /* w(a) = w0 + wa (1 - a) in s = a / a_z: the same form, from w(a_z). */
  const double a1 = 1.0 + z, a = 1.0 / a1;
  out->Omega_m = c->Omega_m * a1 * a1 * a1 / e;
  out->Omega_k = c->Omega_k * a1 * a1 / e;
  out->Omega_r = c->Omega_r * a1 * a1 * a1 * a1 / e;
  out->w0 = c->w0 + c->wa * (1.0 - a);
  out->wa = c->wa * a;
  out->h = c->h * sqrt(e);
  return SIF_OK;
}

/* --- functions of redshift --- */

/* H0 / h, in km/s/Mpc. */
#define H100 100.0

static int check_z(double z) {
  if (z > -1.0 && isfinite(z))
    return SIF_OK;
  SIF_LOG_ERROR(TAG, "z: %g (expected finite > -1)", z);
  return SIF_ERR_INVALID;
}

/* The arguments every function of redshift takes. */
static int check_args(
  const sif_cosmology_t* c, const double* z, uint32_t n, const double* out) {
  if (n > 0 && (!z || !out)) {
    SIF_LOG_ERROR(TAG, "%s: NULL", z ? "output" : "z");
    return SIF_ERR_INVALID;
  }
  return sif__cosmology_check(c);
}

static int report_e2(double v, double z) {
  SIF_LOG_ERROR(TAG, "E(z)^2: %g at z = %g (expected finite > 0)", v, z);
  return SIF_ERR_RANGE;
}

int sif_cosmology_expansion_rate(
  const sif_cosmology_t* cosmo, const double* z, uint32_t n, double* e) {

  int status = check_args(cosmo, z, n, e);
  for (uint32_t i = 0; i < n && status == SIF_OK; i++) {
    status = check_z(z[i]);
    if (status != SIF_OK)
      break;
    const double v = e2(cosmo, z[i]);
    if (!(v > 0.0) || !isfinite(v))
      return report_e2(v, z[i]);
    e[i] = sqrt(v);
  }
  return status;
}

int sif_cosmology_hubble_rate(
  const sif_cosmology_t* cosmo, const double* z, uint32_t n, double* rate) {

  const int status = sif_cosmology_expansion_rate(cosmo, z, n, rate);
  if (status != SIF_OK)
    return status;
  if (!(cosmo->h > 0.0)) {
    SIF_LOG_ERROR(TAG, "cosmology: h: %g (expected > 0)", cosmo->h);
    return SIF_ERR_INVALID;
  }
  for (uint32_t i = 0; i < n; i++)
    rate[i] *= H100 * cosmo->h;
  return SIF_OK;
}

int sif_cosmology_Omega_m(
  const sif_cosmology_t* cosmo, const double* z, uint32_t n, double* omega_m) {

  const int status = sif_cosmology_expansion_rate(cosmo, z, n, omega_m);
  for (uint32_t i = 0; i < n && status == SIF_OK; i++) {
    const double a1 = 1.0 + z[i], e = omega_m[i];
    omega_m[i] = cosmo->Omega_m * a1 * a1 * a1 / (e * e);
  }
  return status;
}

/* --- growth --- */

sif__background_t sif__background(const sif_cosmology_t* c) {
  return (sif__background_t){.m = c->Omega_m,
    .k = c->Omega_k,
    .r = c->Omega_r,
    .de = sif__cosmology_omega_de(c),
    .w0 = c->w0,
    .wa = c->wa};
}

bool sif__background_at(
  const sif__background_t* b, double x, double* om, double* q) {
  /* Each density over the critical one today, times a^3. */
  const double a = exp(x);
  const double w = b->w0 + b->wa * (1.0 - a);
  const double k = b->k * a, r = b->r / a;
  const double de =
    b->de * exp(-3.0 * ((b->w0 + b->wa) * x + b->wa * (1.0 - a)));
  const double total = b->m + k + de + r;
  *om = b->m / total;
  *q =
    2.0 - 0.5 * (3.0 * b->m + 2.0 * k + 3.0 * (1.0 + w) * de + 4.0 * r) / total;
  return total > 0.0 && isfinite(total);
}

/*
 * The growing mode, D'' + q D' = (3/2) Omega_m(a) D with ' = d/dln a, solved
 * for g = D / a, which is constant in matter domination:
 *
 *     g'' + (2 + q) g' + (1 + q - (3/2) Omega_m(a)) g = 0
 *
 * It starts from D = a + (2/3) a_eq, exact for matter and radiation, so early
 * that nothing else counts; earlier still, that is the answer.
 *
 * RK4 on a fixed grid in ln a, with one step off it to each epoch asked for:
 * D at one redshift does not depend on the others.
 */
#define GROWTH_A_START 1e-10
/* Relative error on D of ~1e-10 at most, measured against closed forms and an
 * adaptive DOP853 at 1e-13. */
#define GROWTH_STEP 5e-3

typedef struct {
  double x; /* ln a */
  uint32_t i;
} epoch_t;

static int by_epoch(const void* a, const void* b) {
  const double x = ((const epoch_t*)a)->x, y = ((const epoch_t*)b)->x;
  return (x > y) - (x < y);
}

/* One step of g and g'; false where there is no expansion. */
static bool growth_step(
  const sif__background_t* b, double x, double h, double y[2]) {
  static const double at[4] = {0.0, 0.5, 0.5, 1.0};
  double k[4][2] = {{0.0}}, om = 0.0, q = 0.0;
  for (int s = 0; s < 4; s++) {
    const double g = y[0] + (s ? at[s] * h * k[s - 1][0] : 0.0);
    const double dg = y[1] + (s ? at[s] * h * k[s - 1][1] : 0.0);
    /* The two middle stages share their epoch. */
    if (s != 2 && !sif__background_at(b, x + at[s] * h, &om, &q))
      return false;
    k[s][0] = dg;
    k[s][1] = -(2.0 + q) * dg - (1.0 + q - 1.5 * om) * g;
  }
  for (int j = 0; j < 2; j++)
    y[j] += h / 6.0 * (k[0][j] + 2.0 * k[1][j] + 2.0 * k[2][j] + k[3][j]);
  return true;
}

/* D(z) in d and dln D / dln a in f, where not NULL. */
static int growth(const sif_cosmology_t* cosmo, const double* z, uint32_t n,
  bool normalised, double* d, double* f) {

  int status = check_args(cosmo, z, n, d ? d : f);
  if (status != SIF_OK)
    return status;
  if (!(cosmo->Omega_m > 0.0)) {
    SIF_LOG_ERROR(TAG, "Omega_m: %g (expected > 0)", cosmo->Omega_m);
    return SIF_ERR_INVALID;
  }
  const sif__background_t b = sif__background(cosmo);
  if (b.de > 0.0 && !(b.w0 + b.wa < 0.0)) {
    SIF_LOG_ERROR(TAG, "w0 + wa: %g (expected < 0)", b.w0 + b.wa);
    return SIF_ERR_INVALID;
  }
  for (uint32_t i = 0; i < n; i++)
    if ((status = check_z(z[i])) != SIF_OK)
      return status;

  /* Today is one more epoch, the last. */
  const size_t n_epochs = (size_t)n + 1;
  epoch_t* epochs = malloc(n_epochs * sizeof *epochs);
  if (!epochs) {
    SIF_LOG_ERROR(TAG, "failed to allocate %zu epochs", n_epochs);
    return SIF_ERR_ALLOC;
  }
  for (uint32_t i = 0; i < n; i++)
    epochs[i] = (epoch_t){-log1p(z[i]), i};
  epochs[n] = (epoch_t){0.0, n};
  qsort(epochs, n_epochs, sizeof *epochs, by_epoch);

  const double x0 = log(GROWTH_A_START);
  const double early = 2.0 / 3.0 * b.r / b.m; /* (2/3) a_eq */
  double y[2] = {1.0 + early / GROWTH_A_START, -early / GROWTH_A_START};
  double today = 1.0;
  uint64_t node = 0;

  for (size_t e = 0; e < n_epochs; e++) {
    const double x = epochs[e].x;
    const uint32_t i = epochs[e].i;
    double at[2];
    if (x <= x0) {
      at[0] = 1.0 + early * exp(-x);
      at[1] = 1.0 - at[0];
    } else {
      const uint64_t last = (uint64_t)((x - x0) / GROWTH_STEP);
      bool ok = true;
      for (; node < last && ok; node++)
        ok = growth_step(&b, x0 + (double)node * GROWTH_STEP, GROWTH_STEP, y);
      const double from = x0 + (double)last * GROWTH_STEP;
      at[0] = y[0];
      at[1] = y[1];
      if (!ok || !growth_step(&b, from, x - from, at)) {
        free(epochs);
        SIF_LOG_ERROR(TAG,
          "E(z)^2: not finite and positive on the way to z = %g", expm1(-x));
        return SIF_ERR_RANGE;
      }
    }
    if (i == n) {
      today = at[0];
      continue;
    }
    if (d)
      d[i] = at[0] * exp(x);
    if (f)
      f[i] = 1.0 + at[1] / at[0];
  }
  free(epochs);

  if (d && normalised)
    for (uint32_t i = 0; i < n; i++)
      d[i] /= today;
  return SIF_OK;
}

int sif_cosmology_growth_factor(const sif_cosmology_t* cosmo, const double* z,
  uint32_t n, bool normalised, double* d) {
  if (n > 0 && !d)
    return check_args(cosmo, z, n, d);
  return growth(cosmo, z, n, normalised, d, NULL);
}

int sif_cosmology_growth_rate(
  const sif_cosmology_t* cosmo, const double* z, uint32_t n, double* f) {
  return growth(cosmo, z, n, false, NULL, f);
}

#undef GROWTH_A_START
#undef GROWTH_STEP
#undef H100

/* --- distances --- */

/* (c / H0) * integral of dz / E over [a, b], with *bad set if E^2 was not
 * positive at a point it looked at. */
static double integrate(
  const sif_cosmology_t* c, double a, double b, int* bad) {
  const double mid = 0.5 * (a + b), half = 0.5 * (b - a);
  double sum = 0.0;
  for (int i = 0; i < 8; i++) {
    const double v = e2(c, mid + half * GL_X[i]);
    if (!(v > 0.0)) {
      *bad = 1;
      return 0.0;
    }
    sum += GL_W[i] / sqrt(v);
  }
  return SIF_HUBBLE_DISTANCE * half * sum;
}

static int report_no_expansion(double z) {
  SIF_LOG_ERROR(TAG,
    "E(z)^2 is not positive before z = %g: this cosmology has no expansion "
    "history out to there",
    z);
  return SIF_ERR_RANGE;
}

int sif_cosmology_comoving_distance(
  const sif_cosmology_t* cosmo, double z, double* distance) {

  if (!distance) {
    SIF_LOG_ERROR(TAG, "no output for the distance");
    return SIF_ERR_INVALID;
  }
  int status = sif__cosmology_check(cosmo);
  if (status != SIF_OK)
    return status;
  if (!(z >= 0.0) || !isfinite(z)) {
    SIF_LOG_ERROR(
      TAG, "the redshift has to be finite and at least 0, not %g", z);
    return SIF_ERR_INVALID;
  }

  const uint64_t pieces = (uint64_t)ceil(z / PIECE_DZ);
  double d = 0.0;
  int bad = 0;
  for (uint64_t k = 0; k < pieces && !bad; k++) {
    const double a = z * (double)k / (double)pieces;
    const double b = z * (double)(k + 1) / (double)pieces;
    d += integrate(cosmo, a, b, &bad);
  }
  if (bad)
    return report_no_expansion(z);

  *distance = d;
  return SIF_OK;
}

int sif__distance_table_build(
  const sif_cosmology_t* cosmo, double z_max, sif__distance_table_t* t) {

  t->distance = t->slope = NULL;
  t->n = 0;

  int status = sif__cosmology_check(cosmo);
  if (status != SIF_OK)
    return status;
  if (!(z_max >= 0.0) || !isfinite(z_max)) {
    SIF_LOG_ERROR(
      TAG, "the redshift has to be finite and at least 0, not %g", z_max);
    return SIF_ERR_INVALID;
  }

  double dz = TABLE_DZ;
  if (z_max / dz > TABLE_MAX_NODE - 2)
    dz = z_max / (TABLE_MAX_NODE - 2);
  const uint64_t n = (uint64_t)ceil(z_max / dz) + 2;

  double* distance = malloc(n * sizeof(double));
  double* slope = malloc(n * sizeof(double));
  if (!distance || !slope) {
    free(distance);
    free(slope);
    SIF_LOG_ERROR(TAG, "failed to allocate a distance table of %llu nodes",
      (unsigned long long)n);
    return SIF_ERR_ALLOC;
  }

  /* Each piece integrated on its own, in parallel, then summed in order: the
   * table does not depend on the thread count. */
  int bad = 0;
  distance[0] = 0.0;
#pragma omp parallel for SIF_OMP_TEAM schedule(static) reduction(| : bad)
  for (uint64_t i = 1; i < n; i++)
    distance[i] = integrate(cosmo, (double)(i - 1) * dz, (double)i * dz, &bad);
  for (uint64_t i = 1; i < n && !bad; i++)
    distance[i] += distance[i - 1];

#pragma omp parallel for SIF_OMP_TEAM schedule(static) reduction(| : bad)
  for (uint64_t i = 0; i < n; i++) {
    const double v = e2(cosmo, (double)i * dz);
    if (v > 0.0)
      slope[i] = SIF_HUBBLE_DISTANCE / sqrt(v);
    else
      bad = 1;
  }

  if (bad) {
    free(distance);
    free(slope);
    return report_no_expansion(z_max);
  }

  t->dz = dz;
  t->n = n;
  t->distance = distance;
  t->slope = slope;
  return SIF_OK;
}

double sif__distance_table_eval(const sif__distance_table_t* t, double z) {
  uint64_t i = (uint64_t)(z / t->dz);
  if (i > t->n - 2)
    i = t->n - 2;

  const double s = z / t->dz - (double)i;
  const double s2 = s * s, s3 = s2 * s;
  const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
  const double h10 = s3 - 2.0 * s2 + s;
  const double h01 = -2.0 * s3 + 3.0 * s2;
  const double h11 = s3 - s2;

  return h00 * t->distance[i] + h10 * t->dz * t->slope[i] +
         h01 * t->distance[i + 1] + h11 * t->dz * t->slope[i + 1];
}

/* How far out a table is built to find a distance: well past anything a
 * galaxy survey reaches, and short of where the table would stop resolving
 * the integrand. */
#define TABLE_Z_LIMIT 1e4

int sif__distance_table_build_to(
  const sif_cosmology_t* cosmo, double d_max, sif__distance_table_t* t) {

  t->distance = t->slope = NULL;
  t->n = 0;
  if (!(d_max >= 0.0) || !isfinite(d_max)) {
    SIF_LOG_ERROR(
      TAG, "the distance has to be finite and at least 0, not %g", d_max);
    return SIF_ERR_INVALID;
  }

  /* Doubled until the table reaches the distance: a few cheap rebuilds, and
   * no guess at the redshift a distance belongs to. */
  for (double z_max = 1.0; z_max <= TABLE_Z_LIMIT; z_max *= 2.0) {
    const int status = sif__distance_table_build(cosmo, z_max, t);
    if (status != SIF_OK)
      return status;
    if (t->distance[t->n - 1] >= d_max)
      return SIF_OK;
    sif__distance_table_free(t);
  }

  SIF_LOG_ERROR(TAG,
    "a comoving distance of %g Mpc/h is not reached by z = %g in this "
    "cosmology",
    d_max, TABLE_Z_LIMIT);
  return SIF_ERR_RANGE;
}

double sif__distance_table_invert(const sif__distance_table_t* t, double d) {
  if (d <= 0.0)
    return 0.0;

  /* The node interval holding d: the distance only grows with z. */
  uint64_t lo = 0, hi = t->n - 1;
  if (d >= t->distance[hi])
    return (double)hi * t->dz;
  while (hi - lo > 1) {
    const uint64_t mid = lo + (hi - lo) / 2;
    if (t->distance[mid] <= d)
      lo = mid;
    else
      hi = mid;
  }

  /* Newton on the Hermite cubic of that interval, from the linear guess. The
   * cubic is monotonic there -- its end slopes are c / H, positive -- so a
   * few steps reach machine precision. */
  const double d0 = t->distance[lo], d1 = t->distance[lo + 1];
  const double m0 = t->dz * t->slope[lo], m1 = t->dz * t->slope[lo + 1];
  double s = (d - d0) / (d1 - d0);
  for (int it = 0; it < 8; it++) {
    const double s2 = s * s, s3 = s2 * s;
    const double f = (2.0 * s3 - 3.0 * s2 + 1.0) * d0 +
                     (s3 - 2.0 * s2 + s) * m0 + (-2.0 * s3 + 3.0 * s2) * d1 +
                     (s3 - s2) * m1 - d;
    const double df = (6.0 * s2 - 6.0 * s) * d0 +
                      (3.0 * s2 - 4.0 * s + 1.0) * m0 +
                      (-6.0 * s2 + 6.0 * s) * d1 + (3.0 * s2 - 2.0 * s) * m1;
    if (!(df > 0.0))
      break;
    const double step = f / df;
    s -= step;
    if (s < 0.0)
      s = 0.0;
    else if (s > 1.0)
      s = 1.0;
    if (fabs(step) < 1e-15)
      break;
  }
  return ((double)lo + s) * t->dz;
}

void sif__distance_table_free(sif__distance_table_t* t) {
  if (!t)
    return;
  free(t->distance);
  free(t->slope);
  t->distance = t->slope = NULL;
  t->n = 0;
}
