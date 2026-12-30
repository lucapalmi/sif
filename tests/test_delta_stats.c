/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/* The density-field statistics and the BBKS peak statistics.
 *
 * For the field: the PDF estimator and the phase-shuffle surrogate. The check
 * that carries the weight is that the power in the spectrum equals the
 * variance measured on the real-space field: that single equality pins down
 * the filter normalisation, the Parseval factors, and -- for a shuffled
 * spectrum -- the Hermitian symmetry, which otherwise fails silently by
 * quietly dropping power in the c2r transform.
 *
 * For BBKS: power-law spectra under a Gaussian window, where sigma_0, gamma
 * and R_star are known in closed form. */
#include "math/fft.h"
#include "sif/core/system.h"
#include "sif/measure/delta_distribution.h"
#include "sif/measure/power_spectrum.h"
#include "sif/model/bbks.h"
#include "sif/model/sigma.h"
#include "sif/structures/grid.h"
#include "sif/structures/size_function.h"
#include "sif/utils/align.h"
#include "test_util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, msg, ...)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: " msg "\n", ##__VA_ARGS__);                              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

#define BOX_LENGTH 500.0f

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static double uni(void) {
  rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)((rng_state >> 11) & 0x1FFFFFFFFFFFFFULL) /
         (double)0x20000000000000ULL;
}

static inline uint64_t idx3(uint32_t n, uint32_t i, uint32_t j, uint32_t k) {
  return (uint64_t)i * n * n + (uint64_t)j * n + k;
}

/* One periodic box-average pass of half-width h along one axis. */
static void smooth_pass(
  const sif_real* src, sif_real* dst, uint32_t n, int h, int axis) {
  const double inv = 1.0 / (2 * h + 1);

  for (uint32_t i = 0; i < n; i++) {
    for (uint32_t j = 0; j < n; j++) {
      for (uint32_t k = 0; k < n; k++) {
        double s = 0.0;
        for (int o = -h; o <= h; o++) {
          uint32_t a = i, b = j, c = k;
          uint32_t shifted = (uint32_t)(((int)n * 8 + o) % (int)n);
          if (axis == 0)
            a = (i + shifted) % n;
          else if (axis == 1)
            b = (j + shifted) % n;
          else
            c = (k + shifted) % n;
          s += (double)src[idx3(n, a, b, c)];
        }
        dst[idx3(n, i, j, k)] = (sif_real)(s * inv);
      }
    }
  }
}

/*
 * Deterministic lognormal test field.
 *
 * White noise smoothed into a broadband, near-Gaussian field, then passed
 * through exp(). Two properties matter here and neither is incidental: the
 * field is *broadband*, so a phase-randomised surrogate has enough modes to be
 * driven Gaussian by the central limit theorem, and it is *asymmetric*, so it
 * carries the skewness the surrogate is supposed to destroy. An odd
 * perturbation of a symmetric field (say s + s^3) would have neither.
 */
static void fill_field(sif_real* d, uint32_t n, sif_real box_length) {
  (void)box_length;
  const uint64_t total = (uint64_t)n * n * n;

  sif_real* tmp = malloc(total * sizeof(sif_real));
  if (!tmp)
    return;

  rng_state = 0x9E3779B97F4A7C15ULL;
  for (uint64_t i = 0; i < total; i++)
    d[i] = (sif_real)(uni() - 0.5);

  /* Two passes per axis gives a correlation length of a few cells, which at
   * n=64 in a 500 box is comparable to the radii under test. */
  for (int pass = 0; pass < 2; pass++) {
    for (int axis = 0; axis < 3; axis++) {
      smooth_pass(d, tmp, n, 3, axis);
      memcpy(d, tmp, total * sizeof(sif_real));
    }
  }

  free(tmp);

  /* Standardise the Gaussian field before exponentiating. */
  double mean = 0.0;
  for (uint64_t i = 0; i < total; i++)
    mean += (double)d[i];
  mean /= (double)total;

  double var = 0.0;
  for (uint64_t i = 0; i < total; i++) {
    double t = (double)d[i] - mean;
    var += t * t;
  }
  var /= (double)total;

  const double scale = 0.9 / sqrt(var);

  double sum = 0.0;
  for (uint64_t i = 0; i < total; i++) {
    double g = ((double)d[i] - mean) * scale;
    double v = exp(g);
    d[i] = (sif_real)v;
    sum += v;
  }

  /* Normalize to an overdensity: zero mean by construction. */
  const double inv_mean = (double)total / sum;
  for (uint64_t i = 0; i < total; i++)
    d[i] = (sif_real)((double)d[i] * inv_mean - 1.0);
}

/* Mean and variance of a real-space buffer, in double. */
static void field_moments(
  const sif_real* d, uint64_t n, double* mean, double* var) {
  double s = 0.0;
  for (uint64_t i = 0; i < n; i++)
    s += (double)d[i];
  *mean = s / (double)n;

  double v = 0.0;
  for (uint64_t i = 0; i < n; i++) {
    double t = (double)d[i] - *mean;
    v += t * t;
  }
  *var = v / (double)n;
}

/* Half-complex index, mirroring get_flat_complex_index in fft.c. */
static inline uint64_t cidx(uint32_t ix, uint32_t iy, uint32_t iz, uint32_t n) {
  const uint32_t z_dim = n / 2 + 1;
  return ((uint64_t)ix * n + iy) * z_dim + iz;
}

/* Signed integer wavenumber along one axis. */
static inline int32_t kvec(uint32_t i, uint32_t n) {
  return (i > n / 2) ? (int32_t)i - (int32_t)n : (int32_t)i;
}

/* Variance of the smoothed field, from the spectrum: the sum over k != 0 of
 * |delta_k|^2 W^2(kR) / N^6. */
static double spectral_variance(
  const sif_fft_workspace_t* ws, uint32_t n, bool gaussian, double radius) {
  const double k_unit = 2.0 * SIF_PI / (double)BOX_LENGTH;
  const double n3 = (double)n * n * n;
  double sum = 0.0;

  for (uint32_t ix = 0; ix < n; ix++) {
    const int32_t kx = kvec(ix, n);
    for (uint32_t iy = 0; iy < n; iy++) {
      const int32_t ky = kvec(iy, n);
      for (uint32_t iz = 0; iz < n / 2 + 1; iz++) {
        const int32_t kz = (int32_t)iz;
        const int32_t m2 = kx * kx + ky * ky + kz * kz;
        if (m2 == 0)
          continue;

        const double x = k_unit * sqrt((double)m2) * radius;
        const double w = gaussian ? exp(-0.5 * x * x)
                                  : 3.0 * (sin(x) - x * cos(x)) / (x * x * x);
        const uint64_t i = cidx(ix, iy, iz, n);
        const double re = ws->delta_k[i][0], im = ws->delta_k[i][1];

        /* The layout holds k and -k on the self-redundant planes, one of the
         * two elsewhere. */
        const double weight = ((2 * iz) % n == 0) ? 1.0 : 2.0;
        sum += weight * w * w * (re * re + im * im);
      }
    }
  }
  return sum / (n3 * n3);
}

/*
 * The core invariant, run for every shuffle mode and both windows: the power
 * in the spectrum must be the variance the real-space field actually has. A
 * broken Hermitian plane shows up as a deficit.
 */
static void test_variance_matches_field(
  uint32_t n, sif_option shuffle, const char* label) {
  printf("k-space vs real-space variance, n=%u (%s)\n", n, label);

  /* The library owns the FFTW manager: sif__fft_manager_finalise tears FFTW
   * down process-wide, so a test must never create and destroy one of its own.
   */
  sif_fft_manager_t* mgr = sif__fft_manager();
  sif_grid_t* grid = sif_grid_alloc(n, BOX_LENGTH);
  CHECK(mgr && grid, "setup failed");
  if (!mgr || !grid) {
    if (grid)
      sif_grid_free(grid);
    return;
  }

  fill_field(grid->values, n, BOX_LENGTH);

  sif_fft_workspace_t* ws = sif__fft_workspace_alloc(mgr, n);
  CHECK(ws != NULL, "workspace alloc failed");
  if (!ws) {
    sif_grid_free(grid);
    return;
  }

  sif__fft_grid_forward(ws, grid);

  if (shuffle != SIF_DELTA_SHUFFLE_NONE)
    CHECK(sif__fft_randomise_phases(
            ws, 1234, shuffle == SIF_DELTA_SHUFFLE_GAUSSIAN) == SIF_OK,
      "shuffle failed");

  CHECK(sif__fft_workspace_init_backward(ws, mgr) == SIF_OK,
    "init_backward failed");

  const sif_real radius = 25.0f;
  const uint64_t total = (uint64_t)n * n * n;

  for (int gaussian = 0; gaussian < 2; gaussian++) {
    const char* name = gaussian ? "Gaussian" : "top-hat";
    const double predicted = spectral_variance(ws, n, gaussian, (double)radius);
    CHECK(predicted > 0.0, "%s: no power in the spectrum", name);

    sif_real* f = NULL;
    if (sif__fft_apply_filter(ws,
          gaussian ? SIF__FILTER_GAUSSIAN : SIF__FILTER_TOP_HAT, radius,
          BOX_LENGTH) == SIF_OK)
      f = sif__fft_grid_backward(ws);
    CHECK(f != NULL, "%s: smoothed field failed", name);
    if (!f)
      continue;

    double mean, measured;
    field_moments(f, total, &mean, &measured);
    const double rel = fabs(measured - predicted) / predicted;
    CHECK(rel < 1e-3, "%s variance: k-space %g vs real-space %g (rel %.3e)",
      name, predicted, measured, rel);
  }

  sif__fft_workspace_free(ws);
  sif_grid_free(grid);
}

/*
 * Phase randomisation must preserve the power spectrum exactly in PHASES mode.
 * Checked mode by mode on |delta_k|, which also catches the redundant planes
 * getting their amplitudes rewritten by the conjugate assignment.
 */
static void test_shuffle_preserves_power(uint32_t n) {
  printf("phase shuffle preserves |delta_k|, n=%u\n", n);

  sif_fft_manager_t* mgr = sif__fft_manager();
  sif_grid_t* grid = sif_grid_alloc(n, BOX_LENGTH);
  if (!mgr || !grid) {
    CHECK(0, "setup failed");
    return;
  }

  fill_field(grid->values, n, BOX_LENGTH);

  sif_fft_workspace_t* ws = sif__fft_workspace_alloc(mgr, n);
  CHECK(ws != NULL, "workspace alloc failed");
  if (!ws) {
    sif_grid_free(grid);
    return;
  }

  sif__fft_grid_forward(ws, grid);

  const uint64_t complex_cells = (uint64_t)n * n * (n / 2 + 1);
  double* before = malloc(complex_cells * sizeof(double));
  CHECK(before != NULL, "scratch alloc failed");

  if (before) {
    for (uint64_t i = 0; i < complex_cells; i++) {
      double re = ws->delta_k[i][0], im = ws->delta_k[i][1];
      before[i] = sqrt(re * re + im * im);
    }

    /* Enforcing Hermitian symmetry replaces one member of each conjugate pair
     * on the redundant planes with the other's amplitude. The input only
     * satisfies that symmetry to the transform's round-off, so the tolerance
     * needs an absolute floor set by the scale of the spectrum: a pure
     * relative test would flag the near-zero high-k modes, where the round-off
     * is comparable to the amplitude itself. */
    double power = 0.0;
    for (uint64_t i = 0; i < complex_cells; i++)
      power += before[i] * before[i];
    const double rms = sqrt(power / (double)complex_cells);

    CHECK(sif__fft_randomise_phases(ws, 99, false) == SIF_OK, "shuffle failed");

    uint64_t bad = 0, moved = 0;
    double power_after = 0.0;

    for (uint64_t i = 1; i < complex_cells; i++) {
      double re = ws->delta_k[i][0], im = ws->delta_k[i][1];
      double after = sqrt(re * re + im * im);
      power_after += after * after;

      if (fabs(after - before[i]) > fmax(1e-4 * before[i], 1e-4 * rms))
        bad++;
      /* Modes whose amplitude is numerically zero cannot move anywhere. */
      if (before[i] > 1e-3 * rms && fabs(im) > 1e-9)
        moved++;
    }

    power_after += before[0] * before[0]; /* k=0 is left alone by design */

    CHECK(bad == 0, "%llu of %llu modes changed amplitude",
      (unsigned long long)bad, (unsigned long long)complex_cells);
    CHECK(moved > 0, "no mode acquired an imaginary part; phases did not move");
    CHECK(fabs(power_after - power) / power < 1e-6, "total power moved by %.3e",
      fabs(power_after - power) / power);

    /* The k = 0 mode carries the mean and must survive untouched. */
    CHECK(fabs((double)ws->delta_k[0][1]) < 1e-9,
      "the k=0 mode acquired an imaginary part");

    free(before);
  }

  sif__fft_workspace_free(ws);
  sif_grid_free(grid);
}

/* Mean, variance and third central moment of one row of a distribution. */
static void row_moments(const sif_delta_distribution_t* d, uint32_t row,
  double* integral, double* var, double* mu3) {
  double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
  for (uint32_t b = 0; b < d->n_bins; b++) {
    const double lo = d->delta_edges[b], hi = d->delta_edges[b + 1];
    const double c = 0.5 * (lo + hi);
    const double w = (double)d->distributions[row * d->n_bins + b] * (hi - lo);
    m0 += w;
    m1 += w * c;
    m2 += w * c * c;
    m3 += w * c * c * c;
  }
  *integral = m0;
  *var = m2 - m1 * m1;
  *mu3 = m3 - 3.0 * m1 * m2 + 2.0 * m1 * m1 * m1;
}

/* End-to-end through the public API, including the normalisation convention. */
static void test_stats_api(uint32_t n) {
  printf("delta distribution end to end, n=%u\n", n);

  sif_fft_manager_t* mgr = sif__fft_manager();
  sif_grid_t* grid = sif_grid_alloc(n, BOX_LENGTH);
  sif_fft_workspace_t* ws = mgr ? sif__fft_workspace_alloc(mgr, n) : NULL;
  CHECK(grid && ws, "setup failed");
  if (!grid || !ws) {
    sif_grid_free(grid);
    sif__fft_workspace_free(ws);
    return;
  }

  fill_field(grid->values, n, BOX_LENGTH);
  sif__fft_grid_forward(ws, grid);

  const sif_real radii[3] = {20.0f, 30.0f, 45.0f};
  /* Wide enough that the lognormal tail does not clip: the estimator counts
   * every cell in the normalisation but only histograms the ones in range, so
   * a clipped tail shows up as an integral below one and a depressed sigma. */
  const sif_real bounds[2] = {-8.0f, 64.0f};
  const uint32_t n_bins = 720;

  sif_delta_distribution_t* d = sif_delta_distribution_grid(
    grid, radii, 3, n_bins, bounds, 7, SIF_DELTA_KEEP_CIC_WINDOW);
  CHECK(d != NULL, "computation returned NULL");

  if (d) {
    CHECK(d->n_radii == 3 && d->n_bins == n_bins, "wrong shape");
    CHECK(d->n_samples == grid->total_cells, "wrong sample count");
    CHECK(d->delta_edges[0] == bounds[0] && d->delta_edges[n_bins] == bounds[1],
      "bin edges do not span the requested bounds");

    for (uint32_t k = 0; k < 3; k++) {
      CHECK(d->radii[k] == radii[k], "radius %u was not echoed back", k);

      double integral, var, mu3;
      row_moments(d, k, &integral, &var, &mu3);

      /* The field is well inside the bounds, so the PDF must integrate to 1
       * up to the handful of cells that clip. */
      CHECK(integral > 0.9999 && integral <= 1.0 + 1e-6,
        "row %u integrates to %g, expected ~1", k, integral);

      /* Binning alone costs bin_width^2/12 of variance, so this is loose. */
      const double sigma =
        sqrt(spectral_variance(ws, n, false, (double)radii[k]));
      const double rel = fabs(sqrt(var) - sigma) / sigma;
      CHECK(rel < 0.05,
        "row %u: histogram sigma %g vs spectral sigma %g (rel %.3e)", k,
        sqrt(var), sigma, rel);
    }
    sif_delta_distribution_free(d);
  }

  sif__fft_workspace_free(ws);
  sif_grid_free(grid);
}

/* A shuffled field must keep sigma(R) while losing the skewness that the
 * cubed term put into the original. */
static void test_shuffle_removes_skewness(uint32_t n) {
  printf("shuffle preserves sigma and removes skewness, n=%u\n", n);

  const sif_real radii[1] = {20.0f};
  /* The surrogate is Gaussian and reaches well below delta = -1, which the
   * original lognormal field never does. Both tails have to fit or the
   * skewness comparison is measuring the clip, not the field. */
  const sif_real bounds[2] = {-8.0f, 64.0f};
  const uint32_t n_bins = 720;

  double skew[2] = {0.0, 0.0};
  double sigma[2] = {0.0, 0.0};

  const sif_option modes[2] = {
    SIF_DELTA_SHUFFLE_NONE, SIF_DELTA_SHUFFLE_PHASES};

  for (int m = 0; m < 2; m++) {
    sif_grid_t* grid = sif_grid_alloc(n, BOX_LENGTH);
    if (!grid) {
      CHECK(0, "grid alloc failed");
      return;
    }
    fill_field(grid->values, n, BOX_LENGTH);

    sif_delta_distribution_t* d = sif_delta_distribution_grid(grid, radii, 1,
      n_bins, bounds, 2024, modes[m] | SIF_DELTA_KEEP_CIC_WINDOW);
    CHECK(d != NULL, "computation %d returned NULL", m);

    if (d) {
      double integral, var, mu3;
      row_moments(d, 0, &integral, &var, &mu3);
      sigma[m] = sqrt(var);
      skew[m] = mu3 / (var * sqrt(var));
      sif_delta_distribution_free(d);
    }

    sif_grid_free(grid);
  }

  const double dsigma = fabs(sigma[1] - sigma[0]) / sigma[0];
  CHECK(dsigma < 1e-3, "shuffle changed sigma: %g -> %g (rel %.3e)", sigma[0],
    sigma[1], dsigma);

  CHECK(fabs(skew[0]) > 0.05,
    "the reference field is not skewed (%g); the "
    "test cannot detect anything",
    skew[0]);
  CHECK(fabs(skew[1]) < 0.3 * fabs(skew[0]),
    "the surrogate kept its skewness: %g vs %g", skew[1], skew[0]);

  printf("  skewness %.4f -> %.4f, sigma %.5f -> %.5f\n", skew[0], skew[1],
    sigma[0], sigma[1]);
}

/* Radii below the resolution limit or above half the box must be rejected. */
static void test_radius_guards(uint32_t n) {
  printf("resolution and box-size guards, n=%u\n", n);

  sif_grid_t* grid = sif_grid_alloc(n, BOX_LENGTH);
  if (!grid) {
    CHECK(0, "grid alloc failed");
    return;
  }
  fill_field(grid->values, n, BOX_LENGTH);

  const sif_real bounds[2] = {-3.0f, 3.0f};

  const sif_real too_small[1] = {grid->cell_length};
  sif_delta_distribution_t* d =
    sif_delta_distribution_grid(grid, too_small, 1, 20, bounds, 1, SIF_DEFAULT);
  CHECK(d == NULL, "a sub-resolution radius was accepted");
  sif_delta_distribution_free(d);

  const sif_real too_big[1] = {BOX_LENGTH * 0.75f};
  d = sif_delta_distribution_grid(grid, too_big, 1, 20, bounds, 1, SIF_DEFAULT);
  CHECK(d == NULL, "a radius larger than half the box was accepted");
  sif_delta_distribution_free(d);

  const sif_real ok[1] = {30.0f};
  const sif_real bad_bounds[2] = {2.0f, 1.0f};
  d = sif_delta_distribution_grid(grid, ok, 1, 20, bad_bounds, 1, SIF_DEFAULT);
  CHECK(d == NULL, "inverted delta bounds were accepted");
  sif_delta_distribution_free(d);

  sif_grid_free(grid);
}

/* Whether m2 is a sum of three squares, so that the box has a mode there. */
static bool has_mode(uint32_t m2) {
  while (m2 % 4 == 0)
    m2 /= 4;
  return m2 % 8 != 7;
}

/*
 * The variance of the smoothed field, against the power spectrum measured from
 * its grid.
 *
 * With one bin per distinct |k|, the sum of P W^2 over the modes is the field's
 * variance exactly, up to where the bins stop.
 *
 * sif_sigma_pk() on the default bins cannot do as well: the lowest shells hold
 * a handful of modes each, W^2 and P vary across a bin, and nothing below the
 * first is in the integral. This field, white at large scales, feels it more
 * than a CDM one would. That bound is loose for it; test_sigma_analytic is what
 * pins the normalisation.
 */
static void test_sigma_matches_field(uint32_t n) {
  printf("sigma of the measured P(k) vs the field, n=%u\n", n);

  /* Up to m = 20: k R = 5 at the smaller radius, W^2 = 1e-11. */
  enum { M2_MAX = 400 };
  sif_real edges[M2_MAX + 1];
  uint32_t n_shells = 0;
  const double k_f = 2.0 * SIF_PI / (double)BOX_LENGTH;
  for (uint32_t m2 = 1; m2 <= M2_MAX; m2++)
    if (has_mode(m2))
      edges[n_shells++] = (sif_real)(k_f * sqrt(m2 - 0.5));
  edges[n_shells] = (sif_real)(k_f * sqrt(M2_MAX + 0.5));

  sif_fft_manager_t* mgr = sif__fft_manager();
  sif_grid_t* grid = sif_grid_alloc(n, BOX_LENGTH);
  sif_fft_workspace_t* ws = mgr ? sif__fft_workspace_alloc(mgr, n) : NULL;
  sif_power_spectrum_t *shells = NULL, *binned = NULL;
  CHECK(grid && ws, "setup failed");

  if (grid && ws) {
    fill_field(grid->values, n, BOX_LENGTH);
    grid->content = SIF_GRID_DENSITY_CONTRAST;
    sif__fft_grid_forward(ws, grid);
    shells = sif_power_spectrum_grid(grid, edges, n_shells, 0.0f,
      SIF_PK_UNITS_H, SIF_POWER_SPECTRUM_KEEP_WINDOW);
    binned = sif_power_spectrum_grid(
      grid, NULL, 0, 0.0f, SIF_PK_UNITS_H, SIF_POWER_SPECTRUM_KEEP_WINDOW);
    CHECK(shells && binned, "a power spectrum returned NULL");
  }

  const sif_real radii[2] = {20.0f, 30.0f};
  sif_real sigma[2] = {0.0f, 0.0f};
  if (shells && binned) {
    CHECK(sif_sigma_pk(binned->k, binned->pk, binned->n_k, radii, 2, sigma,
            SIF_DELTA_FILTER_GAUSSIAN) == SIF_OK,
      "sigma failed");

    for (int r = 0; r < 2; r++) {
      const double R = (double)radii[r];
      const double field = sqrt(spectral_variance(ws, n, true, R));

      double sum = 0.0;
      for (uint32_t i = 0; i < shells->n_k; i++) {
        const double x = (double)shells->k[i] * R;
        sum += (double)shells->n_modes[i] * (double)shells->pk[i] * exp(-x * x);
      }
      sum = sqrt(sum / pow((double)BOX_LENGTH, 3.0));

      printf("    R=%2.0f  field=%.6g  mode sum=%.6g  sigma=%.6g\n", R, field,
        sum, (double)sigma[r]);
      CHECK(fabs(sum / field - 1.0) < 1e-4,
        "R=%g: field %g vs sum over the modes %g", R, field, sum);
      CHECK(fabs((double)sigma[r] / field - 1.0) < 0.10,
        "R=%g: field %g vs sigma of the P(k) %g", R, field, (double)sigma[r]);
    }
  }

  sif_power_spectrum_free(shells);
  sif_power_spectrum_free(binned);
  sif__fft_workspace_free(ws);
  sif_grid_free(grid);
}

/* --- Power-law spectra, whose Gaussian-window integrals are known --- */

#define N_TABLE 3000

typedef struct {
  sif_real k[N_TABLE], p[N_TABLE];
} table_t;

/*
 * P(k) = k^slope from k = 1e-12 to k_max. The low end is that far out for the
 * reddest slope below, where sigma_0^2 converges as k^0.4.
 */
static table_t* power_law(double slope, double k_max) {
  table_t* t = malloc(sizeof(table_t));
  if (!t) {
    CHECK(0, "table alloc failed");
    return NULL;
  }
  const double lo = log(1e-12), hi = log(k_max);
  for (uint32_t i = 0; i < N_TABLE; i++) {
    const double k = exp(lo + (hi - lo) * i / (N_TABLE - 1.0));
    t->k[i] = (sif_real)k;
    t->p[i] = (sif_real)pow(k, slope);
  }
  return t;
}

/*
 * With W^2 = exp(-k^2 R^2),
 *
 *   sigma_j^2 = R^-(2j+3+n) Gamma((2j+3+n) / 2) / (4 pi^2)
 *
 * so gamma^2 = (3+n) / (5+n) whatever the radius, and R_star^2 = 6 R^2 / (5+n).
 */
static double sigma_of(double slope, double R) {
  return sqrt(pow(R, -(3.0 + slope)) * tgamma(0.5 * (3.0 + slope))) /
         (2.0 * SIF_PI);
}

static double slope_of(double gamma) {
  return (5.0 * gamma * gamma - 3.0) / (1.0 - gamma * gamma);
}

static double r_star_of(double slope, double R) {
  return R * sqrt(6.0 / (5.0 + slope));
}

static void test_sigma_analytic(void) {
  printf("sigma vs closed form\n");

  const double slope = -1.5;
  table_t* t = power_law(slope, 100.0);
  if (!t)
    return;

  const sif_real radii[3] = {5.0f, 20.0f, 80.0f};
  sif_real got[3];
  CHECK(sif_sigma_pk(t->k, t->p, N_TABLE, radii, 3, got,
          SIF_DELTA_FILTER_GAUSSIAN) == SIF_OK,
    "the analytic table was refused");
  for (int r = 0; r < 3; r++) {
    const double want = sigma_of(slope, (double)radii[r]);
    CHECK(fabs((double)got[r] / want - 1.0) < 1e-4,
      "sigma at R=%g: got %g, closed form %g", (double)radii[r], (double)got[r],
      want);
  }
  free(t);
}

/* sigma must reject a table it cannot integrate. */
static void test_sigma_guards(void) {
  printf("P(k) table guards\n");

  const sif_real radii[1] = {20.0f}, bad_radius[1] = {-1.0f};
  const sif_real good_k[3] = {0.01f, 0.1f, 1.0f};
  const sif_real good_p[3] = {100.0f, 50.0f, 1.0f};
  const sif_real zero_k[3] = {0.0f, 0.1f, 1.0f};
  const sif_real unsorted_k[3] = {0.1f, 0.01f, 1.0f};
  sif_real s = -1.0f;

  CHECK(sif_sigma_pk(zero_k, good_p, 3, radii, 1, &s, 0) == SIF_ERR_INVALID,
    "a table containing k = 0 was accepted");
  CHECK(sif_sigma_pk(unsorted_k, good_p, 3, radii, 1, &s, 0) == SIF_ERR_INVALID,
    "a non-monotonic k table was accepted");
  CHECK(sif_sigma_pk(good_k, good_p, 1, radii, 1, &s, 0) == SIF_ERR_INVALID,
    "a single-point table was accepted");
  CHECK(
    sif_sigma_pk(good_k, good_p, 3, bad_radius, 1, &s, 0) == SIF_ERR_INVALID,
    "a negative radius was accepted");
  CHECK(s == -1.0f, "a refused call wrote its output");

  CHECK(sif_sigma_pk(good_k, good_p, 3, radii, 1, &s,
          SIF_DELTA_FILTER_GAUSSIAN) == SIF_OK &&
          s > 0.0f,
    "a well-formed table gave sigma = %g", (double)s);
}

/* --- BBKS peak statistics --- */

/*
 * G(gamma, w) at n values of nu, read back from the differential density of a
 * power law with that gamma: N = G exp(-nu^2 / 2) / ((2 pi)^2 R_star^3). It
 * goes through sigma_0 to sigma_2 as every caller's does, so an error in any
 * of them is an error here.
 */
static int g_values(
  double gamma, const double* nu, uint32_t n, sif_option mode, double* g) {
  const double slope = slope_of(gamma), R = 1.0;
  table_t* t = power_law(slope, 20.0);
  sif_real* x = malloc(n * sizeof(sif_real));
  sif_real* d = NULL;
  if (t && x) {
    for (uint32_t i = 0; i < n; i++)
      x[i] = (sif_real)nu[i];
    d = sif_bbks_number_density_differential(
      t->k, t->p, N_TABLE, (sif_real)R, x, n, mode);
  }
  CHECK(d != NULL, "gamma=%g: the differential density returned NULL", gamma);
  if (d) {
    const double rs = r_star_of(slope, R);
    for (uint32_t i = 0; i < n; i++)
      g[i] = (double)d[i] * 4.0 * SIF_PI * SIF_PI * rs * rs * rs *
             exp(0.5 * (double)x[i] * (double)x[i]);
  }
  const int ok = d != NULL;
  sif_free_aligned(d);
  free(x);
  free(t);
  return ok;
}

/*
 * For high peaks G tends to w^3 - 3 gamma^2 w, a property of the exact G, not
 * of the fit: both forms must reach it.
 */
static void test_bbks_g_limit(void) {
  printf("BBKS G: high-peak limit\n");

  const double gammas[2] = {0.6, 0.7}, nu[2] = {11.0, 12.0};
  const sif_option modes[2] = {SIF_BBKS_G_FITTED, SIF_BBKS_G_EXACT};

  for (int i = 0; i < 2; i++) {
    for (int m = 0; m < 2; m++) {
      double g[2];
      if (!g_values(gammas[i], nu, 2, modes[m], g))
        continue;
      for (int j = 0; j < 2; j++) {
        const double w = gammas[i] * nu[j];
        const double lead = w * w * w - 3.0 * gammas[i] * gammas[i] * w;
        CHECK(fabs(g[j] / lead - 1.0) < 1e-3,
          "gamma=%g, %s: G(%g) = %g, high-peak limit %g", gammas[i],
          m ? "exact" : "fitted", w, g[j], lead);
      }
    }
  }
}

/*
 * The whole reason to carry both forms: the fit and the defining integral have
 * to agree. They share no code and no coefficients -- one is a closed-form
 * approximation, the other a quadrature of eq. (18) -- so agreement is
 * simultaneous evidence that the five fitted coefficients were transcribed
 * correctly and that f(x) was.
 */
static void test_bbks_g_exact_vs_fit(void) {
  printf("BBKS G: fit vs defining integral\n");

  enum { N_W = 60 };
  double worst = 0.0, worst_g = 0.0, worst_w = 0.0;

  /* The band BBKS calibrated the fit on. */
  for (double gamma = 0.4; gamma < 0.71; gamma += 0.1) {
    double nu[N_W], fit[N_W], exact[N_W];
    for (int i = 0; i < N_W; i++)
      nu[i] = (0.5 + 0.07 * i) / gamma;
    if (!g_values(gamma, nu, N_W, SIF_BBKS_G_FITTED, fit) ||
        !g_values(gamma, nu, N_W, SIF_BBKS_G_EXACT, exact))
      continue;

    for (int i = 0; i < N_W; i++) {
      CHECK(exact[i] > 0.0, "gamma=%g: exact G(%g) = %g is not positive", gamma,
        gamma * nu[i], exact[i]);
      const double rel = fabs(fit[i] - exact[i]) / exact[i];
      if (rel > worst) {
        worst = rel;
        worst_g = gamma;
        worst_w = gamma * nu[i];
      }
    }
  }

  printf("    worst gap %.3f%% at gamma=%.1f, w=%.1f\n", 100.0 * worst, worst_g,
    worst_w);

  /* BBKS quote their fit as good to a few percent in this band. Anything
   * beyond ten would mean a transcription error rather than fit error. */
  CHECK(worst < 0.10,
    "fit and exact G differ by %.1f%% at gamma=%g, w=%g; one of them is wrong",
    100.0 * worst, worst_g, worst_w);

  /* Below zero the exact G is small and positive. */
  const double below = -4.0;
  double g;
  if (g_values(0.5, &below, 1, SIF_BBKS_G_EXACT, &g))
    CHECK(g > 0.0, "exact G at w = -2 is %g, expected a small positive", g);
}

/*
 * The density of all maxima, whatever their height, has a closed form that
 * depends on the field only through R_star, BBKS eq. (4.11b):
 *
 *   n = (29 - 6 sqrt(6)) / (2 (2 pi)^2 5^(3/2) R_star^3)
 *
 * It holds the whole normalisation of G and R_star at once. The exact form
 * meets it at any gamma; the fit only within its band, which is why the exact
 * one exists.
 */
static void test_bbks_total_density(void) {
  printf("BBKS density of all maxima vs closed form\n");

  enum { N_NU = 8001 };
  const double gammas[4] = {0.45, 0.55, 0.65, 0.9};
  sif_real* nu = malloc(N_NU * sizeof(sif_real));
  CHECK(nu != NULL, "sweep alloc failed");
  if (!nu)
    return;
  const double dnu = 20.0 / (N_NU - 1);
  for (int i = 0; i < N_NU; i++)
    nu[i] = (sif_real)(-8.0 + i * dnu);

  for (int i = 0; i < 4; i++) {
    const double slope = slope_of(gammas[i]), rs = r_star_of(slope, 2.0);
    const double want = (29.0 - 6.0 * sqrt(6.0)) /
                        (8.0 * SIF_PI * SIF_PI * pow(5.0, 1.5) * rs * rs * rs);
    table_t* t = power_law(slope, 10.0);
    double rel[2] = {0.0, 0.0};

    for (int m = 0; t && m < 2; m++) {
      sif_real* d = sif_bbks_number_density_differential(t->k, t->p, N_TABLE,
        2.0f, nu, N_NU, m ? SIF_BBKS_G_EXACT : SIF_BBKS_G_FITTED);
      CHECK(d != NULL, "the differential density returned NULL");
      double total = 0.0;
      for (int j = 1; d && j < N_NU; j++)
        total += 0.5 * ((double)d[j] + d[j - 1]) * dnu;
      rel[m] = fabs(total / want - 1.0);
      sif_free_aligned(d);
    }
    free(t);

    printf("    gamma=%.2f  fitted off by %.2e, exact by %.2e\n", gammas[i],
      rel[0], rel[1]);
    CHECK(rel[1] < 1e-3, "gamma=%g: the exact density is off by %.2e",
      gammas[i], rel[1]);
    if (gammas[i] < 0.7)
      CHECK(rel[0] < 0.05, "gamma=%g: the fitted density is off by %.2e",
        gammas[i], rel[0]);
    else
      CHECK(rel[0] > 0.05,
        "gamma=%g: the fit is off by only %.2e; the warning outside its band "
        "may no longer be warranted",
        gammas[i], rel[0]);
  }
  free(nu);
}

/* A power law has one gamma at every radius, so at fixed nu the density goes
 * as R_star^-3, which is R^-3. */
static void test_bbks_radius_scaling(void) {
  printf("BBKS density vs radius\n");

  table_t* t = power_law(-2.0, 10.0);
  if (!t)
    return;
  const sif_real nu = 2.0f;
  sif_real* a =
    sif_bbks_number_density_differential(t->k, t->p, N_TABLE, 10.0f, &nu, 1, 0);
  sif_real* b =
    sif_bbks_number_density_differential(t->k, t->p, N_TABLE, 20.0f, &nu, 1, 0);
  CHECK(a && b, "the differential density returned NULL");
  if (a && b)
    CHECK(fabs((double)a[0] / b[0] - 8.0) < 1e-3,
      "doubling R changed the density by %g, expected a factor 8",
      (double)a[0] / b[0]);
  sif_free_aligned(a);
  sif_free_aligned(b);
  free(t);
}

/* What a top-hat sigma_2 would not survive: the density must not depend on
 * where the table ends, once it covers the radius. */
static void test_bbks_table_end(void) {
  printf("BBKS density vs the end of the table\n");

  const sif_real radius = 5.0f;
  const sif_real delta = (sif_real)(2.0 * sigma_of(-2.0, 5.0));
  double c[2] = {0.0, 0.0};
  for (int i = 0; i < 2; i++) {
    table_t* t = power_law(-2.0, i ? 1000.0 : 2.0); /* 2 is 10 / R */
    sif_real* n = t ? sif_bbks_number_density_cumulative(
                        t->k, t->p, N_TABLE, &radius, 1, delta, 0)
                    : NULL;
    CHECK(n != NULL, "the cumulative density returned NULL");
    c[i] = n ? (double)n[0] : 0.0;
    sif_free_aligned(n);
    free(t);
  }
  CHECK(c[1] > 0.0 && fabs(c[0] / c[1] - 1.0) < 1e-3,
    "extending the table from k = 2 to 1000 moved the density from %g to %g",
    c[0], c[1]);
}

/* Invalid inputs must be rejected; a table with nothing at the radius is
 * reported as no density, not as a NaN. */
static void test_bbks_guards(void) {
  printf("BBKS guards\n");

  const sif_real k[3] = {0.01f, 0.1f, 1.0f}, p[3] = {1.0f, 1.0f, 1.0f};
  const sif_real unsorted[3] = {0.1f, 0.01f, 1.0f}, zero[3] = {0.0f};
  const sif_real good = 20.0f, bad = 0.0f, nu = 1.0f, nan = (sif_real)NAN;

  CHECK(!sif_bbks_number_density_differential(k, p, 3, bad, &nu, 1, 0),
    "R = 0 was accepted");
  CHECK(!sif_bbks_number_density_differential(k, p, 3, good, NULL, 1, 0),
    "a NULL nu array was accepted");
  CHECK(!sif_bbks_number_density_differential(k, p, 3, good, &nan, 1, 0),
    "nu = NaN was accepted");
  CHECK(!sif_bbks_number_density_differential(unsorted, p, 3, good, &nu, 1, 0),
    "an unsorted table was accepted");
  CHECK(!sif_bbks_number_density_cumulative(k, p, 3, NULL, 1, 0.5f, 0),
    "a NULL radius array was accepted");
  CHECK(!sif_bbks_number_density_cumulative(k, NULL, 3, &good, 1, 0.5f, 0),
    "a NULL spectrum was accepted");
  CHECK(!sif_bbks_number_density_cumulative(k, p, 3, &good, 1, nan, 0),
    "delta = NaN was accepted");

  sif_real* c =
    sif_bbks_number_density_cumulative(k, zero, 3, &good, 1, 0.5f, 0);
  CHECK(c && c[0] == 0.0f, "an empty spectrum did not give zero density");
  sif_free_aligned(c);
}

/*
 * The cumulative density has two limits that pin it down from opposite ends,
 * and both are independent of the quadrature that computes it.
 *
 * At zero threshold it is the differential density integrated over nu > 0.
 *
 * Far above it, G tends to (gamma nu)^3 - 3 gamma nu and the integral closes
 * in elementary form,
 *
 *   C -> exp(-nu_t^2/2) [gamma^3 (nu_t^2 + 2) - 3 gamma] / ((2 pi)^2 R_star^3)
 *
 * using integral_a^inf nu exp(-nu^2/2) = exp(-a^2/2) and
 * integral_a^inf nu^3 exp(-nu^2/2) = (a^2 + 2) exp(-a^2/2). Rewritten in terms
 * of sigma_1, sigma_2 and R this is Wu (2020) eq. (21), derived there by a
 * different route, so agreement checks the normalisation against the paper
 * rather than against itself.
 */
static void test_bbks_cumulative(sif_option mode, const char* label) {
  printf("BBKS cumulative density (%s G)\n", label);

  /* gamma = 0.577, inside the band of the fit. */
  const double slope = -2.0;
  const sif_real R = 20.0f;
  const double g = sqrt((3.0 + slope) / (5.0 + slope));
  const double rs = r_star_of(slope, (double)R);
  const double sigma0 = sigma_of(slope, (double)R);

  table_t* t = power_law(slope, 10.0);
  if (!t)
    return;

  /* The threshold enters through its magnitude: the density of minima below
   * -|delta| equals that of maxima above +|delta|, exactly. */
  const double depths[3] = {0.5, 2.0, 5.0};
  for (int i = 0; i < 3; i++) {
    const sif_real delta = (sif_real)(depths[i] * sigma0);
    sif_real* neg = sif_bbks_number_density_cumulative(
      t->k, t->p, N_TABLE, &R, 1, -delta, mode);
    sif_real* pos = sif_bbks_number_density_cumulative(
      t->k, t->p, N_TABLE, &R, 1, delta, mode);
    CHECK(neg && pos, "cumulative returned NULL");
    if (neg && pos)
      CHECK(neg[0] == pos[0], "nu_t=%g: C(-delta) = %g but C(+delta) = %g",
        depths[i], (double)neg[0], (double)pos[0]);
    sif_free_aligned(neg);
    sif_free_aligned(pos);
  }

  /* Limit 1: a second integrator over the same integrand. */
  {
    enum { N_NU = 8001 };
    sif_real* nu = malloc(N_NU * sizeof(sif_real));
    const double dnu = 12.0 / (N_NU - 1);
    for (int i = 0; nu && i < N_NU; i++)
      nu[i] = (sif_real)(i * dnu);
    sif_real* c = sif_bbks_number_density_cumulative(
      t->k, t->p, N_TABLE, &R, 1, 0.0f, mode);
    sif_real* d = nu ? sif_bbks_number_density_differential(
                         t->k, t->p, N_TABLE, R, nu, N_NU, mode)
                     : NULL;
    CHECK(c && d, "the densities returned NULL");
    if (c && d) {
      double integral = 0.0;
      for (int i = 1; i < N_NU; i++)
        integral += 0.5 * ((double)d[i] + d[i - 1]) * dnu;
      CHECK(fabs(integral / c[0] - 1.0) < 1e-3,
        "C(0) = %g, the differential density over nu > 0 gives %g",
        (double)c[0], integral);
    }
    sif_free_aligned(c);
    sif_free_aligned(d);
    free(nu);
  }

  /*
   * Limit 2: the closed form is the leading term of an expansion in
   * 1/(gamma nu), so the two must not agree to a fixed tolerance -- they must
   * *diverge in a specific way*. Dropping the next order leaves a relative
   * error going as (gamma nu)^-2, so rel * (gamma nu)^2 has to settle on a
   * constant. That distinguishes "correct up to the expansion's own
   * truncation" from "wrong by a factor", which a plain tolerance cannot do.
   */
  for (double nu_t = 5.0; nu_t <= 11.0; nu_t += 1.0) {
    sif_real* c = sif_bbks_number_density_cumulative(
      t->k, t->p, N_TABLE, &R, 1, (sif_real)(nu_t * sigma0), mode);
    CHECK(c != NULL, "cumulative density returned NULL at nu_t=%g", nu_t);
    if (!c)
      continue;

    const double expected = exp(-0.5 * nu_t * nu_t) *
                            (g * g * g * (nu_t * nu_t + 2.0) - 3.0 * g) /
                            (4.0 * SIF_PI * SIF_PI * rs * rs * rs);
    const double w = g * nu_t;
    const double scaled = fabs((double)c[0] / expected - 1.0) * w * w;
    CHECK(scaled > 1.0 && scaled < 4.0,
      "nu_t=%g: C = %g vs %g, rel * (gamma nu)^2 = %.3f, expected an O(1) "
      "constant",
      nu_t, (double)c[0], expected, scaled);
    sif_free_aligned(c);
  }

  /* Deepening the threshold cannot add peaks. */
  double prev = 1e30;
  for (double nu_t = 0.0; nu_t <= 5.0; nu_t += 0.5) {
    sif_real* c = sif_bbks_number_density_cumulative(
      t->k, t->p, N_TABLE, &R, 1, (sif_real)(nu_t * sigma0), mode);
    if (!c)
      continue;
    CHECK((double)c[0] <= prev * (1.0 + 1e-6),
      "C rose from %g to %g when the threshold increased to nu_t=%g", prev,
      (double)c[0], nu_t);
    prev = (double)c[0];
    sif_free_aligned(c);
  }

  free(t);
}

/*
 * The size function is the logarithmic derivative of the cumulative density,
 * so it is pinned by two identities that do not involve the differencing
 * scheme at all: integrating it back over ln R has to recover the drop in C,
 * and the two unit conventions have to differ by exactly a factor of R.
 */
static void test_bbks_size_function(sif_option mode, const char* label) {
  printf("BBKS size function (%s G)\n", label);

  enum { N_R = 60 };
  sif_real radii[N_R];
  for (uint32_t i = 0; i < N_R; i++)
    radii[i] =
      (sif_real)exp(log(5.0) + (log(60.0) - log(5.0)) * i / (N_R - 1.0));

  table_t* t = power_law(-2.0, 10.0);
  if (!t)
    return;
  const sif_real delta = (sif_real)(-1.5 * sigma_of(-2.0, 5.0));

  sif_real* c = sif_bbks_number_density_cumulative(
    t->k, t->p, N_TABLE, radii, N_R, delta, mode);
  sif_size_function_t* per_ln = sif_size_function_bbks(
    t->k, t->p, N_TABLE, radii, N_R, delta, mode | SIF_VSF_BIN_LN);
  sif_size_function_t* per_r = sif_size_function_bbks(
    t->k, t->p, N_TABLE, radii, N_R, delta, mode | SIF_VSF_BIN_LINEAR);
  CHECK(c && per_ln && per_r, "size function returned NULL");

  if (c && per_ln && per_r) {
    /* The container has to describe itself: bins, centres, and the units the
     * values are in. */
    CHECK(per_ln->n_bins == N_R, "n_bins is %u, expected %u", per_ln->n_bins,
      (uint32_t)N_R);
    CHECK(
      per_ln->units == SIF_VSF_UNITS_LN_R && per_r->units == SIF_VSF_UNITS_R,
      "the binning convention was not recorded");
    CHECK(per_ln->source == SIF_VSF_SOURCE_MODEL, "not marked as a model");

    /* A model counts nothing and carries no Poisson error. */
    CHECK(!per_ln->counts && !per_ln->poisson_error && !per_ln->covariance,
      "a model carries counts or an error it cannot have");

    double worst = 0.0, recovered = 0.0;
    for (uint32_t r = 0; r < N_R; r++) {
      CHECK(per_ln->r_centres[r] == radii[r],
        "r_centres[%u] is %g, expected %g", r, (double)per_ln->r_centres[r],
        (double)radii[r]);
      CHECK(per_ln->r_edges[r] < per_ln->r_centres[r] &&
              per_ln->r_centres[r] < per_ln->r_edges[r + 1],
        "bin %u: centre %g is not inside [%g, %g]", r,
        (double)per_ln->r_centres[r], (double)per_ln->r_edges[r],
        (double)per_ln->r_edges[r + 1]);
      /* C is strictly falling here, so its slope cannot be zero. */
      CHECK(per_ln->values[r] > 0.0f, "dn/dlnR at R=%g is %g, not positive",
        (double)radii[r], (double)per_ln->values[r]);

      /* dC/dR = (dC/dlnR) / R exactly. */
      const double expect = (double)per_ln->values[r] / (double)radii[r];
      worst = fmax(worst, fabs((double)per_r->values[r] / expect - 1.0));

      if (r > 0)
        recovered += 0.5 * ((double)per_ln->values[r] + per_ln->values[r - 1]) *
                     log((double)radii[r] / (double)radii[r - 1]);
    }
    CHECK(worst < 1e-5, "the two units differ by more than a factor of R (%g)",
      worst);

    /* The endpoints are one-sided, so this is a trapezoid check rather than an
     * identity, but a sign error or a missing factor would blow it apart. */
    const double expected = (double)c[0] - (double)c[N_R - 1];
    const double rel = fabs(recovered / expected - 1.0);
    printf("    integral of dn/dlnR off the drop in C by %.2e\n", rel);
    CHECK(rel < 0.02, "the size function integrates to %.4e, C drops by %.4e",
      recovered, expected);
  }

  sif_free_aligned(c);
  sif_size_function_free(per_ln);
  sif_size_function_free(per_r);

  /* The derivative needs an ordered grid with more than one point. */
  const sif_real backwards[3] = {30.0f, 20.0f, 10.0f};
  CHECK(!sif_size_function_bbks(t->k, t->p, N_TABLE, backwards, 3, delta, mode),
    "a descending radius grid was accepted");
  CHECK(!sif_size_function_bbks(t->k, t->p, N_TABLE, radii, 1, delta, mode),
    "a single radius was accepted");

  free(t);
}

int main(void) {
  if (test_configure("error", true) != 0) {
    return 1;
  }

  /* Not scaled under sanitizers. The radii are physical, 20 to 45 in a box of
   * 500, chosen against cells of about 8; SIF_TEST_SCALE would leave 3 cells
   * per side, finer than none of them, and every check would fail on
   * resolution rather than on anything it tests. A 64^3 transform costs
   * little even instrumented: the expense the scaling exists for is the
   * brute-force references elsewhere, and this file has none. */
  const uint32_t n = 64;

  test_variance_matches_field(n, SIF_DELTA_SHUFFLE_NONE, "unshuffled");
  test_variance_matches_field(n, SIF_DELTA_SHUFFLE_PHASES, "phases");
  test_variance_matches_field(n, SIF_DELTA_SHUFFLE_GAUSSIAN, "gaussian");
  test_shuffle_preserves_power(n);
  test_stats_api(n);
  test_shuffle_removes_skewness(n);
  test_radius_guards(n);
  test_sigma_matches_field(n);
  test_sigma_analytic();
  test_sigma_guards();
  test_bbks_g_limit();
  test_bbks_g_exact_vs_fit();
  test_bbks_total_density();
  test_bbks_radius_scaling();
  test_bbks_table_end();
  test_bbks_guards();
  test_bbks_cumulative(SIF_BBKS_G_FITTED, "fitted");
  test_bbks_cumulative(SIF_BBKS_G_EXACT, "exact");
  test_bbks_size_function(SIF_BBKS_G_FITTED, "fitted");
  test_bbks_size_function(SIF_BBKS_G_EXACT, "exact");

  sif_system_finalise();

  if (failures) {
    printf("\n%d check(s) failed\n", failures);
    return 1;
  }

  printf("\nall delta stats checks passed\n");
  return 0;
}
