/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Excursion-set void size functions, against Jennings, Li & Hu (2013).
 *
 * Two checks carry the weight and neither involves the quadrature. The
 * logarithmic slope of sigma has a closed form for a power-law spectrum,
 * -(3+n)/2, independent of the window; and with a constant expansion factor
 * the SvdW and Vdn models differ by exactly F^3, since the only thing that
 * changes between them is which radius goes into the volume.
 */
#include "sif/core/system.h"
#include "sif/model/delta_moments.h"
#include "sif/model/excursion_set.h"
#include "sif/model/size_function.h"
#include "sif/model/variance_kernel.h"
#include "sif/structures/delta_moments.h"
#include "sif/structures/size_function.h"
#include "sif/utils/align.h"
#include "test_util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int failures = 0;

#define CHECK(cond, msg, ...)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: " msg "\n", ##__VA_ARGS__);                              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

#define N_K 4000

/*
 * Power-law spectrum. The range has to reach far enough below 1/R that the
 * integral has converged, which for a red slope means much lower than the
 * window scale: sigma^2 picks up k^(2+n) dk, and at n = -2.5 the low-k tail
 * still carries percent-level weight at k = 1e-5.
 */
static void power_law(sif_real* k, sif_real* pk, double slope) {
  const double lo = log(1e-8), hi = log(1e3);
  for (uint32_t i = 0; i < N_K; i++) {
    const double lk = lo + (hi - lo) * i / (N_K - 1.0);
    k[i] = (sif_real)exp(lk);
    pk[i] = (sif_real)pow(exp(lk), slope);
  }
}

/*
 * For P(k) ~ k^n, sigma^2 ~ R^-(3+n) whatever the window, since the window
 * only ever appears as W(kR) and the R dependence factors out of the integral.
 * So dln(sigma)/dln(R) = -(3+n)/2 exactly, at every radius.
 */
static void test_sigma_slope_closed_form(void) {
  printf("sigma slope vs closed form\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  const sif_real radii[4] = {2.0f, 8.0f, 20.0f, 50.0f};

  const double slopes[3] = {-2.5, -2.0, -1.0};
  const sif_option windows[2] = {
    SIF_DELTA_FILTER_TOP_HAT, SIF_DELTA_FILTER_GAUSSIAN};
  const char* names[2] = {"top-hat", "Gaussian"};

  for (int w = 0; w < 2; w++) {
    for (int s = 0; s < 3; s++) {
      power_law(k, pk, slopes[s]);

      sif_real* got =
        sif_delta_sigma_slope_pk(k, pk, N_K, radii, 4, windows[w]);
      CHECK(got != NULL, "slope returned NULL");
      if (!got)
        continue;

      const double expected = -(3.0 + slopes[s]) / 2.0;
      double worst = 0.0;
      for (uint32_t r = 0; r < 4; r++) {
        const double rel = fabs((double)got[r] - expected) / fabs(expected);
        if (rel > worst)
          worst = rel;
      }

      printf("    %s, n=%+.1f:  expected %.4f  worst relative error %.2e\n",
        names[w], slopes[s], expected, worst);

      CHECK(worst < 1e-3, "%s n=%g: slope is off by %.3e from -(3+n)/2",
        names[w], slopes[s], worst);

      sif_free_aligned(got);
    }
  }

  free(k);
  free(pk);
}

/*
 * Rescales a spectrum to a target sigma at R = 8, so the models are exercised
 * where they predict something. An unnormalised power law leaves sigma around
 * 0.03, and exp(-delta_v^2 / 2 sigma^2) then underflows single precision at
 * every radius.
 */
static void normalise(sif_real* k, sif_real* pk, double target) {
  const sif_real eight[1] = {8.0f};
  sif_delta_moments_t* m =
    sif_delta_moments_pk(k, pk, N_K, eight, 1, 0, SIF_DELTA_FILTER_TOP_HAT);
  if (!m)
    return;

  const double s8 = (double)sif_delta_moments_sigma(m, 0)[0];
  sif_delta_moments_free(m);

  if (!(s8 > 0.0))
    return;

  const double scale = (target / s8) * (target / s8);
  for (uint32_t i = 0; i < N_K; i++)
    pk[i] = (sif_real)((double)pk[i] * scale);
}

/* The slope has to agree with a finite difference of sigma itself. */
static void test_sigma_slope_vs_finite_difference(void) {
  printf("sigma slope vs finite difference of sigma\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  power_law(k, pk, -2.0);

  const double r0 = 12.0, h = 1e-3;
  const sif_real probe[3] = {
    (sif_real)(r0 * exp(-h)), (sif_real)r0, (sif_real)(r0 * exp(h))};

  sif_delta_moments_t* m =
    sif_delta_moments_pk(k, pk, N_K, probe, 3, 0, SIF_DELTA_FILTER_TOP_HAT);
  sif_real* slope =
    sif_delta_sigma_slope_pk(k, pk, N_K, probe, 3, SIF_DELTA_FILTER_TOP_HAT);

  CHECK(m && slope, "setup returned NULL");

  if (m && slope) {
    const sif_real* sigma = sif_delta_moments_sigma(m, 0);
    const double fd =
      (log((double)sigma[2]) - log((double)sigma[0])) / (2.0 * h);
    const double rel = fabs(fd - (double)slope[1]) / fabs(fd);

    printf("    analytic %.6f  vs  finite difference %.6f  (rel %.2e)\n",
      (double)slope[1], fd, rel);

    CHECK(rel < 1e-3, "analytic slope %g disagrees with %g (rel %.3e)",
      (double)slope[1], fd, rel);
  }

  sif_delta_moments_free(m);
  sif_free_aligned(slope);
  free(k);
  free(pk);
}

/*
 * The linear/non-linear mapping, both ways and both methods.
 *
 * The round trip is the check that carries the weight: it holds separately for
 * each method, with no reference value to agree on, so it tests the fit and
 * the root-find independently rather than against each other.
 */
static void test_delta_mapping(void) {
  printf("linear <-> non-linear density contrast\n");

  const double barriers[5] = {-2.7, -1.8, -1.24, -0.8, -0.5};
  const sif_option methods[3] = {
    SIF_SPHERICAL_B94, SIF_SPHERICAL_EDS, SIF_SPHERICAL_EXACT};
  /* Only the last reads it. */
  const sif_cosmology_t* cosmo = SIF_COSMOLOGY_FLAT_LCDM(0.31858);
  const char* names[3] = {"B94", "EdS", "LCDM"};

  for (int m = 0; m < 3; m++) {
    double worst_trip = 0.0;

    for (int i = 0; i < 5; i++) {
      const sif_real dnl = sif_spherical_map_nonlinear(
        (sif_real)barriers[i], cosmo, 0.0, methods[m]);

      CHECK(dnl < 0.0f && dnl > -1.0f,
        "%s: delta_L=%g gave delta_NL=%g, outside (-1, 0)", names[m],
        barriers[i], (double)dnl);

      const sif_real back =
        sif_spherical_map_linear(dnl, cosmo, 0.0, methods[m]);
      const double rel = fabs((double)back - barriers[i]) / fabs(barriers[i]);
      if (rel > worst_trip)
        worst_trip = rel;
    }

    CHECK(worst_trip < 1e-5, "%s: the round trip is off by %.3e", names[m],
      worst_trip);
    printf(
      "  %-5s round trip worst relative error %.2e\n", names[m], worst_trip);
  }

  /*
   * The fit against what it is a fit to. Bernardeau quotes 0.2%, and it is
   * quoted on the expansion factor rather than on the contrast, so that is
   * what gets compared.
   */
  double worst_f = 0.0;
  for (int i = 0; i < 5; i++) {
    const double a = (double)sif_spherical_map_nonlinear(
      (sif_real)barriers[i], NULL, 0.0, SIF_SPHERICAL_B94);
    const double b = (double)sif_spherical_map_nonlinear(
      (sif_real)barriers[i], NULL, 0.0, SIF_SPHERICAL_EDS);

    const double fa = pow(1.0 + a, -1.0 / 3.0);
    const double fb = pow(1.0 + b, -1.0 / 3.0);
    const double rel = fabs(fa - fb) / fb;
    if (rel > worst_f)
      worst_f = rel;

    printf("    delta_L=%+.2f  ->  F = %.4f (B94) vs %.4f (EdS)\n",
      barriers[i], fa, fb);
  }
  CHECK(worst_f < 3e-3,
    "the fit and the exact solution disagree by %.3e on the expansion factor, "
    "beyond the 0.2%% the fit claims",
    worst_f);

  /* Shell crossing, the one value the literature pins down. */
  for (int m = 0; m < 3; m++) {
    const double d =
      (double)sif_spherical_map_nonlinear(-2.7f, cosmo, 0.0, methods[m]);
    const double f = pow(1.0 + d, -1.0 / 3.0);
    CHECK(fabs(f - 1.69) < 0.02,
      "%s: shell crossing gave F=%g, expected about 1.69", names[m], f);

    /* And the non-linear contrast the reference implementations default to. */
    CHECK(fabs(d - (-0.795)) < 0.005,
      "%s: shell crossing gave delta_NL=%g, expected about -0.795", names[m],
      d);
  }

  /* The linear limit: a barely underdense region has not evolved. */
  for (int m = 0; m < 3; m++) {
    const double tiny = -1e-4;
    const double d = (double)sif_spherical_map_nonlinear(
      (sif_real)tiny, cosmo, 0.0, methods[m]);
    CHECK(fabs(d - tiny) < 1e-6,
      "%s: delta_L=%g should map to nearly itself, gave %g", names[m], tiny, d);
  }

  /* Out of the expanding branch, both directions, both methods. */
  for (int m = 0; m < 3; m++) {
    CHECK(sif_spherical_map_nonlinear(0.5f, cosmo, 0.0, methods[m]) == 0.0f,
      "%s: a positive linear contrast was accepted", names[m]);
    CHECK(sif_spherical_map_nonlinear(0.0f, cosmo, 0.0, methods[m]) == 0.0f,
      "%s: a zero linear contrast was accepted", names[m]);
    CHECK(sif_spherical_map_linear(-1.0f, cosmo, 0.0, methods[m]) == 0.0f,
      "%s: total evacuation was accepted", names[m]);
    CHECK(sif_spherical_map_linear(0.5f, cosmo, 0.0, methods[m]) == 0.0f,
      "%s: a positive non-linear contrast was accepted", names[m]);
  }
}

/*
 * The flat LambdaCDM integration against an independent one (scipy DOP853 at
 * rtol 1e-13 in u = ln(1 + delta), started at a = 3e-5 on the third-order
 * growing mode), and its Einstein-de Sitter limit against the parametric
 * solution. A start on the linear growing mode alone is off by O(delta) at the
 * start, ~1e-4 on delta_L at delta_NL = -0.95 from a = 1e-5.
 */
static void test_lcdm_mapping(void) {
  printf("spherical evolution in flat LambdaCDM\n");

  const double om[2] = {0.31858, 0.05};
  const double nonlinear[4] = {-0.3, -0.5, -0.8, -0.95};
  const double linear[2][4] = {
    {-0.39941558, -0.86744549, -2.78584771, -8.98988408},
    {-0.39965223, -0.86842134, -2.79255567, -9.02405377}};

  double worst = 0.0;
  for (int o = 0; o < 2; o++) {
    for (int i = 0; i < 4; i++) {
      const double got =
        (double)sif_spherical_map_linear((sif_real)nonlinear[i],
          SIF_COSMOLOGY_FLAT_LCDM(om[o]), 0.0, SIF_SPHERICAL_EXACT);
      const double rel = fabs(got / linear[o][i] - 1.0);
      if (rel > worst)
        worst = rel;
      CHECK(rel < 2e-6, "Omega_m %g, delta_NL %g: delta_L %.8f, expected %.8f",
        om[o], nonlinear[i], got, linear[o][i]);
    }
  }
  printf("  against the reference: worst relative error %.2e\n", worst);

  /* Omega_m = 1 is Einstein-de Sitter. */
  double worst_eds = 0.0;
  for (int i = 0; i < 4; i++) {
    const double a = (double)sif_spherical_map_linear((sif_real)nonlinear[i],
      SIF_COSMOLOGY_FLAT_LCDM(1.0), 0.0, SIF_SPHERICAL_EXACT);
    const double b = (double)sif_spherical_map_linear(
      (sif_real)nonlinear[i], NULL, 0.0, SIF_SPHERICAL_EDS);
    const double rel = fabs(a / b - 1.0);
    if (rel > worst_eds)
      worst_eds = rel;
  }
  CHECK(worst_eds < 2e-6, "Omega_m = 1 differs from EdS by %.2e", worst_eds);
  printf("  Omega_m = 1 against EdS: worst relative error %.2e\n", worst_eds);

  /* Curved and w0waCDM backgrounds at other epochs: the same reference in
   * the full background, from a = 1e-6. */
  const struct {
    double z;
    sif_cosmology_t c;
    double linear; /* of delta_NL = -0.8 */
  } other[] = {{1.0, {0.31, 0.0, 0.0, -1.0, 0.0, 0.0}, -2.78208711},
    {0.0, {0.3, 0.1, 0.0, -1.0, 0.0, 0.0}, -2.79033478},
    {0.5, {0.3, -0.05, 0.0, -1.0, 0.0, 0.0}, -2.78129275},
    {0.0, {0.3, 0.0, 0.0, -0.8, -0.6, 0.0}, -2.78585512},
    {1.0, {0.3, 0.05, 0.0, -0.9, 0.3, 0.0}, -2.78526737}};
  for (size_t i = 0; i < sizeof other / sizeof other[0]; i++) {
    const double got = (double)sif_spherical_map_linear(
      -0.8f, &other[i].c, other[i].z, SIF_SPHERICAL_EXACT);
    CHECK(fabs(got / other[i].linear - 1.0) < 5e-7,
      "background %zu: delta_L %.8f, expected %.8f", i, got, other[i].linear);
  }

  /* What it cannot follow is refused; B94 and EdS never read it. */
  const sif_cosmology_t early = {0.3, 0.0, 0.0, -0.5, 0.6, 0.0};
  CHECK(sif_spherical_map_linear(-0.5f, NULL, 0.0, SIF_SPHERICAL_EXACT) == 0.0f,
    "no cosmology was accepted");
  CHECK(sif_spherical_map_linear(-0.5f, SIF_COSMOLOGY_FLAT_LCDM(0.0), 0.0,
          SIF_SPHERICAL_EXACT) == 0.0f,
    "Omega_m = 0 was accepted");
  CHECK(sif_spherical_map_nonlinear(-1.0f, SIF_COSMOLOGY_FLAT_LCDM(1.5), 0.0,
          SIF_SPHERICAL_EXACT) == 0.0f,
    "Omega_m = 1.5 was accepted");
  CHECK(
    sif_spherical_map_linear(-0.5f, &early, 0.0, SIF_SPHERICAL_EXACT) == 0.0f,
    "an early dark energy was accepted");
  CHECK(sif_spherical_map_linear(-0.5f, SIF_COSMOLOGY_FLAT_LCDM(0.3), -1.0,
          SIF_SPHERICAL_EXACT) == 0.0f,
    "z = -1 was accepted");
  CHECK(sif_spherical_map_linear(-0.5f, NULL, 0.0, SIF_SPHERICAL_EDS) ==
          sif_spherical_map_linear(
            -0.5f, SIF_COSMOLOGY_FLAT_LCDM(0.3), 1.0, SIF_SPHERICAL_EDS),
    "EdS read the cosmology");
}

/* The multiplicity function has to be continuous across its branch. */
static void test_multiplicity_continuity(void) {
  printf("multiplicity function across the x = 0.276 branch\n");

  const sif_real delta_c = 1.686f;
  const double barriers[3] = {-2.7, -1.8, -0.8};

  for (int i = 0; i < 3; i++) {
    const double abs_dv = fabs(barriers[i]);
    const double dcal = abs_dv / ((double)delta_c + abs_dv);

    /* sigma at which x sits exactly on the switch. */
    const double sigma_switch = 0.276 * abs_dv / dcal;

    const sif_real probe[2] = {(sif_real)(sigma_switch * (1.0 - 1e-6)),
      (sif_real)(sigma_switch * (1.0 + 1e-6))};

    sif_real* f =
      sif_svdw_multiplicity_function(probe, 2, (sif_real)barriers[i], delta_c);
    CHECK(f != NULL, "multiplicity returned NULL");

    if (f) {
      const double rel = fabs((double)f[1] - f[0]) / (double)f[0];
      printf("    delta_v=%+.1f  D=%.3f  f(-)=%.5f  f(+)=%.5f  (%.2f%% jump)\n",
        barriers[i], dcal, (double)f[0], (double)f[1], 100.0 * rel);

      /* The two forms are matched at the switch by construction, so the step
       * measures the approximation, not a coding error. */
      CHECK(rel < 0.02, "delta_v=%g: the branch jumps by %.2f%% at x = 0.276",
        barriers[i], 100.0 * rel);

      CHECK(f[0] > 0.0f && f[1] > 0.0f, "the multiplicity went non-positive");
      sif_free_aligned(f);
    }
  }

  /* Guards. */
  const sif_real sigma[1] = {1.0f};
  CHECK(sif_svdw_multiplicity_function(sigma, 1, 2.7f, 1.686f) == NULL,
    "a positive delta_v was accepted");
  CHECK(sif_svdw_multiplicity_function(sigma, 1, -2.7f, -1.0f) == NULL,
    "a negative delta_c was accepted");
}

/*
 * SvdW and Vdn share everything except the volume they divide by, so with a
 * constant expansion factor they differ by exactly F^3 at every radius.
 */
static void test_svdw_vdn_ratio(void) {
  printf("SvdW / Vdn = F^3\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  power_law(k, pk, -2.0);
  normalise(k, pk, 0.8);

  const uint32_t n_r = 30;
  sif_real* radii = malloc(n_r * sizeof(sif_real));
  for (uint32_t i = 0; i < n_r; i++)
    radii[i] =
      (sif_real)exp(log(1.0) + (log(25.0) - log(1.0)) * i / (n_r - 1.0));

  /* The threshold is the non-linear contrast; -2.7 is about its linear one. */
  const sif_real dnl = -0.8f, dc = 1.686f;

  /* The same expansion factor the models derive internally when passed 0. */
  const double f =
    pow(1.0 + (double)dnl, -1.0 / 3.0);

  sif_size_function_t* sw = sif_size_function_svdw(
    k, pk, N_K, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_DEFAULT);
  sif_size_function_t* vdn = sif_size_function_vdn(
    k, pk, N_K, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_DEFAULT);

  CHECK(sw && vdn, "size functions returned NULL");

  if (sw && vdn) {
    const double expected = f * f * f;
    double worst = 0.0;

    for (uint32_t i = 0; i < n_r; i++) {
      CHECK(sw->values[i] > 0.0f && vdn->values[i] > 0.0f,
        "a size function went non-positive at R=%g", (double)radii[i]);

      const double ratio = (double)sw->values[i] / (double)vdn->values[i];
      const double rel = fabs(ratio - expected) / expected;
      if (rel > worst)
        worst = rel;
    }

    printf("    F=%.4f  F^3=%.4f  worst deviation of the ratio %.2e\n", f,
      expected, worst);

    CHECK(worst < 1e-5,
      "SvdW/Vdn is not F^3 = %g at every radius (worst relative %.3e)",
      expected, worst);

    /* Vdn is the smaller of the two, since it divides by the larger volume. */
    CHECK(vdn->values[0] < sw->values[0],
      "Vdn is not below SvdW; the volumes may be swapped");

    /* The container describes itself. */
    CHECK(
      sw->n_bins == n_r && sw->source == SIF_VSF_SOURCE_MODEL && !sw->counts,
      "the size function container is inconsistent");
  }

  /* The linear convention is the log one over R. */
  sif_size_function_t* per_r = sif_size_function_vdn(
    k, pk, N_K, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_VSF_BIN_LINEAR);
  if (per_r && vdn) {
    double worst = 0.0;
    for (uint32_t i = 0; i < n_r; i++) {
      const double expect = (double)vdn->values[i] / (double)radii[i];
      const double rel = fabs((double)per_r->values[i] - expect) / expect;
      if (rel > worst)
        worst = rel;
    }
    CHECK(worst < 1e-5, "dn/dR is not dn/dlnR over R (worst %.3e)", worst);
  }

  /*
   * The spherical-evolution option has to reach the mapping. Both methods
   * agree to well under a percent on the expansion factor, so the two curves
   * must differ -- proving the flag is threaded through -- but only slightly.
   */
  sif_size_function_t* forced = sif_size_function_svdw(
    k, pk, N_K, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_SPHERICAL_EDS);
  if (forced && sw) {
    double worst = 0.0;
    int differs = 0;
    for (uint32_t i = 0; i < n_r; i++) {
      if (forced->values[i] != sw->values[i])
        differs = 1;
      const double rel =
        fabs((double)forced->values[i] - (double)sw->values[i]) / (double)sw->values[i];
      if (rel > worst)
        worst = rel;
    }
    CHECK(differs,
      "SIF_SPHERICAL_EDS gave the same curve as B94; the option is not "
      "reaching the mapping");
    CHECK(worst < 0.02,
      "the two spherical-evolution methods give size functions differing by "
      "%.3e, far more than their agreement on the expansion factor allows",
      worst);
    printf("    B94 vs exact: worst relative difference %.2e\n", worst);
  }

  sif_size_function_free(sw);
  sif_size_function_free(vdn);
  sif_size_function_free(per_r);
  sif_size_function_free(forced);
  free(k);
  free(pk);
  free(radii);
}

/* A CDM-like spectrum through the BBKS transfer, n_s = 0.96, sigma_8 ~ 0.8. */
static double cdm_pk(double k) {
  const double q = k / 0.21;
  const double t = log(1.0 + 2.34 * q) / (2.34 * q) *
                   pow(1.0 + 3.89 * q + pow(16.1 * q, 2.0) +
                         pow(5.46 * q, 3.0) + pow(6.71 * q, 4.0),
                     -0.25);
  return 1.468e6 * pow(k, 0.96) * t * t;
}

/*
 * The agreement with the scripts the model was calibrated with is tested from
 * Python, where those steps can be written out (tests/python/test_emulator.py).
 * Here: the two entry points are one model, the options reach it, its output
 * is well-formed past the emulator's reach, and bad arguments are refused.
 */
static void test_evm(void) {
  printf("EVM size function\n");

  enum { n_k = 600, n_r = 30 };
  sif_real* k = malloc(n_k * sizeof(sif_real));
  sif_real* pk = malloc(n_k * sizeof(sif_real));
  sif_real radii[n_r];

  for (uint32_t i = 0; i < n_k; i++) {
    k[i] =
      (sif_real)(3.1e-4 * exp(log(100.0 / 3.1e-4) * i / (double)(n_k - 1)));
    pk[i] = (sif_real)cdm_pk((double)k[i]);
  }
  for (uint32_t i = 0; i < n_r; i++)
    radii[i] = (sif_real)(6.0 * exp(log(150.0) * i / (double)(n_r - 1)));

  const sif_real dv = -0.5f; /* the non-linear threshold */
  const sif_cosmology_t* cosmo =
    &(sif_cosmology_t){0.31, 0.0, 0.0, -1.0, 0.0, 0.67};

  sif_variance_kernel_t* kernel = sif_variance_kernel_alloc(
    k, n_k, 0.3f, 1000.0f, 0.02f, SIF_DELTA_FILTER_TOP_HAT);
  CHECK(kernel != NULL, "kernel returned NULL");

  sif_walk_t* walk = sif_walk_pk(kernel, pk);
  sif_size_function_t* direct = sif_size_function_evm_walk(
    walk, radii, n_r, dv, cosmo, 0.0, NULL, SIF_DEFAULT);
  sif_size_function_t* wrapped = sif_size_function_evm(
    k, pk, n_k, radii, n_r, dv, cosmo, 0.0, NULL, SIF_DEFAULT);
  sif_size_function_t* per_r = sif_size_function_evm_walk(
    walk, radii, n_r, dv, cosmo, 0.0, NULL, SIF_VSF_BIN_LINEAR);
  sif_size_function_t* exact = sif_size_function_evm_walk(
    walk, radii, n_r, dv, cosmo, 0.0, NULL, SIF_SPHERICAL_EDS);
  sif_size_function_t* shared = sif_size_function_evm_walk(
    walk, radii, n_r, dv, cosmo, 0.0, NULL, SIF_VSF_MULT_EMULATOR);

  CHECK(direct && wrapped && per_r && exact && shared, "EVM returned NULL");

  if (direct && wrapped && per_r && exact && shared) {
    int differs = 0;
    for (uint32_t i = 0; i < n_r; i++) {
      CHECK(wrapped->values[i] == direct->values[i],
        "wrapper and walk versions differ at R = %g", (double)radii[i]);
      CHECK(shared->values[i] == direct->values[i],
        "explicit and default emulator differ at R = %g", (double)radii[i]);
      CHECK(isfinite(direct->values[i]) && direct->values[i] >= 0.0f, "vsf[%u] is %g",
        i, (double)direct->values[i]);

      const double expect = (double)direct->values[i] / (double)radii[i];
      CHECK(fabs((double)per_r->values[i] - expect) <= 1e-5 * expect,
        "dn/dR is not dn/dlnR over R at R = %g", (double)radii[i]);

      if (exact->values[i] != direct->values[i])
        differs = 1;
    }
    CHECK(differs, "SIF_SPHERICAL_EDS is not reaching the mapping");
    CHECK(direct->values[0] > 0.0f && direct->values[n_r - 1] == 0.0f,
      "expected voids at the first radius and none at the last");
    CHECK(direct->n_bins == n_r &&
            direct->source == SIF_VSF_SOURCE_MODEL && !direct->counts,
      "the size function container is inconsistent");
    CHECK(direct->domain && direct->domain->expected_error > 0.0f,
      "the emulator's domain report is missing");
  }

  /* Each refused rather than evaluated. */
  sif_real descending[2] = {20.0f, 10.0f};
  sif_real too_large[2] = {10.0f, 5000.0f};
  sif_variance_kernel_t* gaussian = sif_variance_kernel_alloc(
    k, n_k, 0.3f, 1000.0f, 0.02f, SIF_DELTA_FILTER_GAUSSIAN);

  sif_walk_t* gaussian_walk = sif_walk_pk(gaussian, pk);
  const sif_vsf_montecarlo_t no_paths = {0, 1};

  CHECK(!sif_size_function_evm_walk(
          NULL, radii, n_r, dv, cosmo, 0.0, NULL, SIF_DEFAULT),
    "accepted a NULL walk");
  CHECK(!sif_size_function_evm_walk(
          walk, descending, 2, dv, cosmo, 0.0, NULL, SIF_DEFAULT),
    "accepted descending radii");
  CHECK(!sif_size_function_evm_walk(
          walk, too_large, 2, dv, cosmo, 0.0, NULL, SIF_DEFAULT),
    "accepted a radius beyond the lattice");
  CHECK(!sif_size_function_evm_walk(
          walk, radii, n_r, 0.5f, cosmo, 0.0, NULL, SIF_DEFAULT),
    "accepted a positive delta_nl");
  CHECK(!sif_size_function_evm_walk(
          walk, radii, n_r, -1.0f, cosmo, 0.0, NULL, SIF_DEFAULT),
    "accepted delta_nl = -1");
  CHECK(!sif_size_function_evm_walk(walk, radii, n_r, dv,
          SIF_COSMOLOGY_FLAT_LCDM(0.31), 0.0, NULL, SIF_DEFAULT),
    "accepted a cosmology without h");
  CHECK(!sif_size_function_evm_walk(
          gaussian_walk, radii, n_r, dv, cosmo, 0.0, NULL, SIF_DEFAULT),
    "accepted a Gaussian walk");
  CHECK(!sif_size_function_evm_walk(
          walk, radii, n_r, dv, cosmo, 0.0, NULL, SIF_VSF_MULT_ANALYTIC),
    "accepted the analytic multiplicity");
  CHECK(!sif_size_function_evm_walk(
          walk, radii, n_r, dv, cosmo, 0.0, NULL, SIF_VSF_MULT_MONTECARLO),
    "accepted the Monte Carlo without settings");
  CHECK(!sif_size_function_evm_walk(
          walk, radii, n_r, dv, cosmo, 0.0, &no_paths, SIF_VSF_MULT_MONTECARLO),
    "accepted the Monte Carlo with no walks");

  sif_walk_free(gaussian_walk);
  sif_variance_kernel_free(gaussian);
  sif_walk_free(walk);
  sif_variance_kernel_free(kernel);
  sif_size_function_free(shared);
  sif_size_function_free(direct);
  sif_size_function_free(wrapped);
  sif_size_function_free(per_r);
  sif_size_function_free(exact);
  free(k);
  free(pk);
}

/* Largest relative difference between two size functions over [i0, i1). */
static double worst_relative(const sif_size_function_t* a,
  const sif_size_function_t* b, uint32_t i0, uint32_t i1) {
  double worst = 0.0;
  for (uint32_t i = i0; i < i1; i++) {
    const double rel =
      fabs((double)a->values[i] - (double)b->values[i]) / (double)b->values[i];
    if (rel > worst)
      worst = rel;
  }
  return worst;
}

/* Relative difference of the sums over [i0, i1). */
static double sum_relative(const sif_size_function_t* a,
  const sif_size_function_t* b, uint32_t i0, uint32_t i1) {
  double sa = 0.0, sb = 0.0;
  for (uint32_t i = i0; i < i1; i++) {
    sa += (double)a->values[i];
    sb += (double)b->values[i];
  }
  return fabs(sa - sb) / sb;
}

/*
 * The three sources of the multiplicity function. The analytic one from a
 * walk is the one from the spectrum; the emulator and the Monte Carlo solve
 * the same top-hat problem, so they agree within the Monte Carlo's noise
 * (about 1% on the sums here).
 */
static void test_multiplicity_sources(void) {
  printf("Multiplicity sources\n");

  enum { n_k = 600, n_r = 16 };
  sif_real* k = malloc(n_k * sizeof(sif_real));
  sif_real* pk = malloc(n_k * sizeof(sif_real));
  sif_real radii[n_r];

  for (uint32_t i = 0; i < n_k; i++) {
    k[i] =
      (sif_real)(3.1e-4 * exp(log(100.0 / 3.1e-4) * i / (double)(n_k - 1)));
    pk[i] = (sif_real)cdm_pk((double)k[i]);
  }
  for (uint32_t i = 0; i < n_r; i++)
    radii[i] = (sif_real)(4.0 * exp(log(8.0) * i / (double)(n_r - 1)));

  const sif_real dnl = -0.7f, dc = 1.686f;
  const sif_cosmology_t* cosmo =
    &(sif_cosmology_t){0.31, 0.0, 0.0, -1.0, 0.0, 0.67};
  const sif_vsf_montecarlo_t mc = {200000, 7};

  sif_variance_kernel_t* kernel = sif_variance_kernel_alloc(
    k, n_k, 0.3f, 1000.0f, 0.02f, SIF_DELTA_FILTER_TOP_HAT);
  sif_walk_t* walk = kernel ? sif_walk_pk(kernel, pk) : NULL;
  CHECK(walk != NULL, "walk returned NULL");

  sif_size_function_t* an = sif_size_function_vdn(
    k, pk, n_k, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_DEFAULT);
  sif_size_function_t* an_walk = sif_size_function_vdn_walk(
    walk, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_VSF_MULT_ANALYTIC);
  sif_size_function_t* emu = sif_size_function_vdn(
    k, pk, n_k, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_VSF_MULT_EMULATOR);
  sif_size_function_t* emu_walk = sif_size_function_vdn_walk(
    walk, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_VSF_MULT_EMULATOR);
  sif_size_function_t* mc_pk = sif_size_function_vdn(
    k, pk, n_k, radii, n_r, dnl, dc, NULL, 0.0, &mc, SIF_VSF_MULT_MONTECARLO);
  sif_size_function_t* mc_walk = sif_size_function_vdn_walk(
    walk, radii, n_r, dnl, dc, NULL, 0.0, &mc, SIF_VSF_MULT_MONTECARLO);
  sif_size_function_t* sw_emu = sif_size_function_svdw(
    k, pk, n_k, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_VSF_MULT_EMULATOR);

  CHECK(an && an_walk && emu && emu_walk && mc_pk && mc_walk && sw_emu,
    "a size function returned NULL");

  if (an && an_walk && emu && emu_walk && mc_pk && mc_walk && sw_emu) {
    const double walk_vs_pk = worst_relative(an_walk, an, 0, n_r);
    const double emu_vs_walk = worst_relative(emu, emu_walk, 0, n_r);
    const double mc_vs_emu = sum_relative(mc_pk, emu, 0, n_r);
    const double emu_vs_an = sum_relative(emu, an, 0, n_r);
    printf("    analytic walk vs pk %.2e, emulator pk vs walk %.2e, "
           "Monte Carlo vs emulator %.2e, emulator vs analytic %.2e\n",
      walk_vs_pk, emu_vs_walk, mc_vs_emu, emu_vs_an);

    CHECK(walk_vs_pk < 2e-3,
      "the analytic multiplicity from a walk is %.3e off the spectrum's",
      walk_vs_pk);
    CHECK(emu_vs_walk == 0.0,
      "the emulator from the spectrum is not the emulator from its walk");
    CHECK(mc_vs_emu < 0.04,
      "the Monte Carlo is %.3e off the emulator", mc_vs_emu);
    CHECK(worst_relative(mc_walk, mc_pk, 0, n_r) == 0.0,
      "the Monte Carlo from a walk is not the one from its spectrum");
    /* Different physics, but not a different order of magnitude. */
    CHECK(emu_vs_an > 1e-3 && emu_vs_an < 0.5,
      "the emulator is %.3e off the sharp-k formula", emu_vs_an);

    CHECK(!an->domain && !an_walk->domain && !mc_pk->domain,
      "a domain report without the emulator");
    CHECK(emu->domain && emu->domain->expected_error > 0.0f,
      "the emulator's domain report is missing");

    /* SvdW and Vdn still differ by F^3 with the emulator. */
    const double f3 = 1.0 / (1.0 + (double)dnl);
    double worst = 0.0;
    for (uint32_t i = 0; i < n_r; i++) {
      const double rel =
        fabs((double)sw_emu->values[i] / (double)emu->values[i] - f3) / f3;
      if (rel > worst)
        worst = rel;
    }
    CHECK(worst < 1e-5, "SvdW/Vdn with the emulator is not F^3 (%.3e)", worst);
  }

  /* The Monte Carlo with the EVM barrier, against the emulator. */
  sif_size_function_t* evm_emu = sif_size_function_evm_walk(
    walk, radii, n_r, -0.5f, cosmo, 0.0, NULL, SIF_DEFAULT);
  sif_size_function_t* evm_mc = sif_size_function_evm_walk(
    walk, radii, n_r, -0.5f, cosmo, 0.0, &mc, SIF_VSF_MULT_MONTECARLO);
  CHECK(evm_emu && evm_mc, "EVM returned NULL");
  if (evm_emu && evm_mc) {
    const double rel = sum_relative(evm_mc, evm_emu, 0, n_r);
    printf("    EVM: Monte Carlo vs emulator %.2e\n", rel);
    CHECK(rel < 0.04, "the EVM Monte Carlo is %.3e off the emulator", rel);
    CHECK(!evm_mc->domain, "a domain report without the emulator");
  }

  /* Refused rather than evaluated. */
  const sif_vsf_montecarlo_t no_paths = {0, 1};
  sif_real far[2] = {4.0f, 5000.0f};
  CHECK(!sif_size_function_svdw(k, pk, n_k, radii, n_r, dnl, dc, NULL, 0.0,
          NULL, SIF_VSF_MULT_MONTECARLO),
    "accepted the Monte Carlo without settings");
  CHECK(!sif_size_function_svdw(k, pk, n_k, radii, n_r, dnl, dc, NULL, 0.0,
          &no_paths, SIF_VSF_MULT_MONTECARLO),
    "accepted the Monte Carlo with no walks");
  CHECK(!sif_size_function_svdw_walk(
          NULL, radii, n_r, dnl, dc, NULL, 0.0, NULL, SIF_DEFAULT),
    "accepted a NULL walk");
  CHECK(!sif_size_function_svdw_walk(
          walk, far, 2, dnl, dc, NULL, 0.0, NULL, SIF_DEFAULT),
    "accepted a radius beyond the lattice");

  sif_size_function_free(an);
  sif_size_function_free(an_walk);
  sif_size_function_free(emu);
  sif_size_function_free(emu_walk);
  sif_size_function_free(mc_pk);
  sif_size_function_free(mc_walk);
  sif_size_function_free(sw_emu);
  sif_size_function_free(evm_emu);
  sif_size_function_free(evm_mc);
  sif_walk_free(walk);
  sif_variance_kernel_free(kernel);
  free(k);
  free(pk);
}

/*
 * For P(k) ~ k^n, sigma(R) = sigma(R0) (R / R0)^-(3+n)/2, so the radius of a
 * peak height is known from one sigma.
 */
static void test_radius_from_peak_height(void) {
  printf("radius from peak height\n");

  sif_real* k = malloc(N_K * sizeof(sif_real));
  sif_real* pk = malloc(N_K * sizeof(sif_real));
  power_law(k, pk, -2.0);

  const sif_real r0 = 8.0f, delta = -2.7f;
  const sif_option windows[2] = {
    SIF_DELTA_FILTER_TOP_HAT, SIF_DELTA_FILTER_GAUSSIAN};

  for (int w = 0; w < 2; w++) {
    sif_delta_moments_t* m =
      sif_delta_moments_pk(k, pk, N_K, &r0, 1, 0, windows[w]);
    CHECK(m != NULL, "no moments");
    if (!m)
      continue;
    const double s0 = sif_delta_moments_sigma(m, 0)[0];

    const double want[4] = {0.5, 8.0, 31.0, 150.0};
    sif_real nu[4], got[4];
    for (int i = 0; i < 4; i++)
      nu[i] = (sif_real)(fabs(delta) / (s0 * pow(want[i] / r0, -0.5)));

    CHECK(sif_radius_from_peak_height(
            k, pk, N_K, delta, nu, 4, NULL, 0, got, windows[w]) == SIF_OK,
      "refused valid peak heights");
    for (int i = 0; i < 4; i++)
      CHECK(fabs(got[i] / want[i] - 1.0) < 2e-3, "window %d: R = %g, not %g", w,
        (double)got[i], want[i]);

    sif_delta_moments_free(m);
  }

  const sif_real zero = 0.0f, huge = 1e6f, one = 1.0f;
  sif_real r = -1.0f;
  CHECK(sif_radius_from_peak_height(
          k, pk, N_K, delta, &zero, 1, NULL, 0, &r, SIF_DEFAULT) == SIF_ERR_INVALID,
    "accepted nu = 0");
  CHECK(sif_radius_from_peak_height(
          k, pk, N_K, 0.0f, &one, 1, NULL, 0, &r, SIF_DEFAULT) == SIF_ERR_INVALID,
    "accepted delta = 0");
  CHECK(sif_radius_from_peak_height(
          k, pk, N_K, delta, &huge, 1, NULL, 0, &r, SIF_DEFAULT) == SIF_ERR_RANGE,
    "accepted a radius below the range");
  CHECK(r == -1.0f, "wrote a radius on failure");

  /* sif_sigma_pk is sigma_0 of the moments, to the last bit. */
  const sif_real rs[3] = {2.0f, 8.0f, 40.0f}, negative = -1.0f;
  for (int w = 0; w < 2; w++) {
    sif_real got[3];
    sif_delta_moments_t* mm =
      sif_delta_moments_pk(k, pk, N_K, rs, 3, 0, windows[w]);
    CHECK(mm != NULL, "no moments");
    CHECK(sif_sigma_pk(k, pk, N_K, rs, 3, got, windows[w]) == SIF_OK,
      "refused valid radii");
    for (int i = 0; mm && i < 3; i++)
      CHECK(got[i] == sif_delta_moments_sigma(mm, 0)[i],
        "window %d: sigma %g differs from the moments' %g", w, (double)got[i],
        (double)sif_delta_moments_sigma(mm, 0)[i]);
    sif_delta_moments_free(mm);
  }
  sif_real unused = -1.0f;
  CHECK(sif_sigma_pk(k, pk, N_K, &negative, 1, &unused, SIF_DEFAULT) ==
            SIF_ERR_INVALID &&
          unused == -1.0f,
    "accepted a negative radius");

  /* A caller's grid bounds the search. */
  const sif_real grid[3] = {1.0f, 10.0f, 50.0f}, bad[2] = {10.0f, 1.0f};
  sif_real nu_in, a = 0.0f, b = 0.0f;
  sif_delta_moments_t* m =
    sif_delta_moments_pk(k, pk, N_K, &r0, 1, 0, SIF_DEFAULT);
  CHECK(m != NULL, "no moments");
  if (m) {
    nu_in = (sif_real)(fabs(delta) / sif_delta_moments_sigma(m, 0)[0]);
    CHECK(sif_radius_from_peak_height(
            k, pk, N_K, delta, &nu_in, 1, grid, 3, &a, SIF_DEFAULT) == SIF_OK &&
            fabs(a / r0 - 1.0) < 1e-5,
      "own grid: R = %g, not %g", (double)a, (double)r0);
    CHECK(sif_radius_from_peak_height(k, pk, N_K, delta, &nu_in, 1, grid + 1, 2,
            &b, SIF_DEFAULT) == SIF_ERR_RANGE,
      "found a radius outside the grid");
    CHECK(sif_radius_from_peak_height(k, pk, N_K, delta, &nu_in, 1, bad, 2, &b,
            SIF_DEFAULT) == SIF_ERR_INVALID,
      "accepted a descending grid");
    sif_delta_moments_free(m);
  }

  free(k);
  free(pk);
}

int main(void) {
  if (test_configure("error", true) != 0) {
    return 1;
  }

  test_sigma_slope_closed_form();
  test_sigma_slope_vs_finite_difference();
  test_delta_mapping();
  test_lcdm_mapping();
  test_multiplicity_continuity();
  test_svdw_vdn_ratio();
  test_evm();
  test_multiplicity_sources();
  test_radius_from_peak_height();

  sif_system_finalise();

  if (failures) {
    printf("\n%d check(s) failed\n", failures);
    return 1;
  }

  printf("\nall VSF model checks passed\n");
  return 0;
}
