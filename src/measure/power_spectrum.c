/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/measure/power_spectrum.h"

#include "math/fft.h"
#include "sif/utils/logger.h"
#include "structures/power_spectrum_internal.h"
#include "utils/logger_internal.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>

#define TAG "measure.power_spectrum"

/* A bin is reported as aliased when white power, P(k) = const, would come out
 * of it this much too high. Aliasing adds the power beyond Nyquist, so the
 * excess depends on a spectrum that is not known; white power is the case that
 * is, and it overstates the others: for a nonlinear matter spectrum at z = 0 on
 * cells of 1 to 2 Mpc/h the excess is a third to two thirds of it. */
#define ALIASING_WARN_LEVEL 0.02

/* Logs, and returns SIF_ERR_INVALID for the caller to pass on. */
#define REFUSE(...)                                                            \
  do {                                                                         \
    SIF_LOG_ERROR(TAG, __VA_ARGS__);                                           \
    return SIF_ERR_INVALID;                                                    \
  } while (0)

static int check_args(const sif_grid_t* grid, const sif_real* k_edges,
  uint32_t n_bins, sif_real z, sif_pk_units_t units, sif_option opt) {

  if (!grid || !grid->values)
    REFUSE("grid: %s", !grid ? "NULL" : "no cell values");
  /* The two contents differ in their normalisation, so unlike the finders this
   * cannot take an unmarked grid for a contrast. */
  if (grid->content != SIF_GRID_DENSITY &&
      grid->content != SIF_GRID_DENSITY_CONTRAST)
    REFUSE("grid: nothing assigned (expected a density or a density contrast)");
  if (units != SIF_PK_UNITS_H && units != SIF_PK_UNITS_PHYSICAL)
    REFUSE("units: %d (expected h or physical)", (int)units);
  if (!(z > -1.0f) || !isfinite((double)z))
    REFUSE("z: %g (expected > -1)", (double)z);
  if (opt & ~SIF_POWER_SPECTRUM_KEEP_WINDOW)
    REFUSE("opt: 0x%x (expected SIF_POWER_SPECTRUM_KEEP_WINDOW or 0)", opt);

  if (!k_edges) {
    if (grid->n_cells < 6)
      REFUSE("grid: %u^3 cells (expected at least 6^3 for the default bins)",
        grid->n_cells);
    return SIF_OK;
  }

  if (n_bins < 2)
    REFUSE("k_edges: %u bins (expected at least 2)", n_bins);
  if (!(k_edges[0] >= 0.0f))
    REFUSE("k_edges[0]: %g (expected 0 or more)", (double)k_edges[0]);
  for (uint32_t b = 1; b <= n_bins; b++)
    if (!(k_edges[b] > k_edges[b - 1]))
      REFUSE("k_edges[%u]: %g after %g (expected increasing)", b,
        (double)k_edges[b], (double)k_edges[b - 1]);

  /* Past Nyquist only the corners of the cube are left, and no bin there is
   * whole. An edge meant to be Nyquist itself went through a float. */
  const double nyquist =
    SIF_PI * (double)grid->n_cells / (double)grid->box_length;
  const double last = (double)k_edges[n_bins];
  if (!(last <= nyquist * (1.0 + 4.0 * FLT_EPSILON)))
    REFUSE("k_edges[%u]: %g, past the Nyquist wavenumber (expected at most %g)",
      n_bins, last, nyquist);
  return SIF_OK;
}

/*
 * The bins, as the squares of integer modes: bin b takes first[b] <= m^2 <
 * first[b + 1], with k = 2 pi m / L.
 *
 * Integers, so that a mode is in one bin and which one does not hang on the
 * last bit of a square root. An edge given as a multiple of the fundamental
 * went through a float and comes back a hair off the integer: the tolerance
 * puts it back, and stays below the 1/4 that half-integer edges are away.
 */
static void bin_modes(const sif_grid_t* grid, const sif_real* k_edges,
  uint32_t n_bins, uint64_t* first) {

  if (!k_edges) {
    /* Edges at b + 1/2, whose square is b (b + 1) + 1/4. */
    for (uint64_t b = 0; b <= n_bins; b++)
      first[b] = b * (b + 1) + 1;
    return;
  }

  const double eps = sizeof(sif_real) == 4 ? FLT_EPSILON : DBL_EPSILON;
  const double fundamental = 2.0 * SIF_PI / (double)grid->box_length;
  for (uint32_t b = 0; b <= n_bins; b++) {
    const double m = (double)k_edges[b] / fundamental;
    const double m2 = m * m;
    const double tol = fmin(4.0 * eps * m2, 0.2);
    /* The last edge is inside. */
    first[b] =
      b < n_bins ? (uint64_t)ceil(m2 - tol) : (uint64_t)floor(m2 + tol) + 1;
  }
  /* The mean of the field is not a mode. */
  if (first[0] == 0)
    first[0] = 1;
  if (first[1] == 0)
    first[1] = 1;
}

/* What goes from |delta_k|^2 to P, V / N^6 for a contrast; a density is also
 * divided by its mean, which is its k = 0 mode. */
static int normalisation(
  const sif_grid_t* grid, const sif_fft_workspace_t* ws, double* norm) {

  const double side = (double)grid->box_length;
  double total = (double)grid->total_cells;
  if (grid->content == SIF_GRID_DENSITY) {
    total = (double)ws->delta_k[0][0];
    if (!(total > 0.0) || !isfinite(total)) {
      SIF_LOG_ERROR(TAG, "grid: mean density %g (expected > 0)",
        total / (double)grid->total_cells);
      return SIF_ERR_RANGE;
    }
  }
  *norm = side * side * side / (total * total);
  return SIF_OK;
}

static void warn_aliased(
  const sif_grid_t* grid, const sif_power_spectrum_t* ps, const double* noise) {
  uint32_t n = 0, first = 0;
  for (uint32_t b = ps->n_k; b-- > 0;)
    if (noise[b] - 1.0 > ALIASING_WARN_LEVEL) {
      n++;
      first = b;
    }
  if (n)
    SIF_LOG_WARNING(TAG,
      "P(k): aliased power for k from %g to %g (%u of %u bins), it is "
      "overestimated there. Assign the grid with %s or stop the bins below.",
      (double)ps->k[first], (double)ps->k[ps->n_k - 1], n, ps->n_k,
      grid->interlaced ? "a higher-order scheme" : "interlacing");
}

/* The spectrum from the transformed grid. */
static int fill(const sif_grid_t* grid, const sif_fft_workspace_t* ws,
  const sif_real* k_edges, sif_real z, bool deconvolve, uint64_t* first,
  double* sums, sif_power_spectrum_t* ps) {

  const uint32_t n = ps->n_k;
  bin_modes(grid, k_edges, n, first);

  double norm;
  int status = normalisation(grid, ws, &norm);
  if (status != SIF_OK)
    return status;

  double *modes = sums, *power = sums + n, *noise = sums + 2 * (size_t)n;
  status =
    sif__fft_binned_power(ws, sif__fft_grid_window_order(grid), deconvolve,
      grid->interlaced != 0, first, n, ps->n_modes, modes, power, noise);
  if (status != SIF_OK)
    return status;

  const double fundamental = 2.0 * SIF_PI / (double)grid->box_length;
  for (uint32_t b = 0; b < n; b++) {
    if (ps->n_modes[b] == 0) {
      SIF_LOG_ERROR(TAG,
        "k_edges: bin %u: no modes from %g to %g (the fundamental is %g)", b,
        (double)k_edges[b], (double)k_edges[b + 1], fundamental);
      return SIF_ERR_INVALID;
    }
    ps->k[b] = (sif_real)(modes[b] * fundamental);
    ps->pk[b] = (sif_real)(power[b] * norm);
    if (ps->shot_noise)
      ps->shot_noise[b] = (sif_real)(noise[b] * (double)grid->shot_noise);
  }
  ps->z[0] = z;

  status = sif_power_spectrum_set_origin(
    ps, "measured", NULL, "sif", SIF_VERSION_STRING);
  if (status == SIF_OK)
    status = sif_power_spectrum_check(ps);
  if (status == SIF_OK && deconvolve)
    warn_aliased(grid, ps, noise);
  return status;
}

sif_power_spectrum_t* sif_power_spectrum_grid(const sif_grid_t* grid,
  const sif_real* k_edges, uint32_t n_bins, sif_real z, sif_pk_units_t units,
  sif_option opt) {

  int status = check_args(grid, k_edges, n_bins, z, units, opt);
  if (status != SIF_OK) {
    sif__error_status_set(status);
    return NULL;
  }
  const bool deconvolve = !(opt & SIF_POWER_SPECTRUM_KEEP_WINDOW);
  if (!k_edges)
    n_bins = grid->n_cells / 2 - 1;

  if (deconvolve && grid->assignment == SIF_ASSIGNMENT_UNKNOWN)
    SIF_LOG_WARNING(TAG,
      "grid: no assignment scheme, it is taken as CIC. Set the scheme or keep "
      "the window.");

  sif_fft_manager_t* fft_mgr = sif__fft_manager();
  if (!fft_mgr)
    return NULL;

  sif_power_spectrum_t* ps = sif_power_spectrum_alloc(n_bins, 1, units);
  uint64_t* first = malloc(((size_t)n_bins + 1) * sizeof(uint64_t));
  double* sums = malloc(3 * (size_t)n_bins * sizeof(double));
  sif_fft_workspace_t* ws = NULL;

  status = SIF_ERR_ALLOC;
  if (ps && (!first || !sums))
    SIF_LOG_ERROR(TAG, "P(k): cannot allocate %u bins", n_bins);
  else if (ps && sif__power_spectrum_reserve_n_modes(ps) == SIF_OK &&
           (!(grid->shot_noise > 0.0f) ||
             sif__power_spectrum_reserve_shot_noise(ps) == SIF_OK)) {
    ws = sif__fft_workspace_alloc(fft_mgr, grid->n_cells);
    if (ws)
      status = sif__fft_grid_forward(ws, grid);
    if (status == SIF_OK)
      status = fill(grid, ws, k_edges, z, deconvolve, first, sums, ps);
  }

  sif__fft_workspace_free(ws);
  free(first);
  free(sums);
  if (status != SIF_OK) {
    sif_power_spectrum_free(ps);
    sif__error_status_set(status);
    return NULL;
  }

  SIF_LOG_INFO(TAG, "P(k): %u bins, k from %g to %g, on a %u^3 grid", ps->n_k,
    (double)ps->k[0], (double)ps->k[ps->n_k - 1], grid->n_cells);
  return ps;
}

#undef REFUSE
#undef TAG
