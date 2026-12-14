/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The effective volume of a survey for voids of radius R: the volume of the
 * points a void could be centred on and still be kept, that is the observed
 * cells whose sphere of radius R has at least a fraction f inside the
 * footprint.
 *
 * The footprint is the survey finder's own: the cells its randoms reach, with
 * the chance holes closed (sif__exodus_survey_occupancy()), on the grid the
 * finder ran on. The fraction is the one the finder reports for a void: the
 * share of its lattice points that land in observed cells, here the mask
 * convolved with the points' count per cell, for subcell^3 centres in each
 * cell -- one pair of transforms each per radius. The counts come back whole
 * to within rounding, where a top-hat filter in Fourier space would ring at
 * the footprint's edge and leave fully observed spheres below 1. The
 * finder drops a candidate centred in an unobserved cell, so those cells
 * never count, whatever their fraction.
 *
 * The transforms are periodic; the survey box is padded so that a sphere
 * around an observed cell never reaches an image of the footprint, and a
 * radius that would is refused rather than measured wrong.
 */

#include "sif/measure/survey_volume.h"

#include "finder/exodus_internal.h"
#include "finder/utils.h"
#include "math/fft.h"
#include "sif/structures/bitmask.h"
#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "core/threads_internal.h"

#include <math.h>
#include <string.h>

#define TAG "measure.survey"

/* How far below f P a count may read and still pass, for a sphere of P
 * lattice points: half a point, which absorbs the transforms' rounding and
 * nothing else. */
#define COUNT_TOLERANCE 0.5

/* The most centres tried per cell along each axis: a void's centre is
 * anywhere in its cell, and a sphere near the footprint's edge passes or fails
 * by where; s per axis bring the edge to within 1/(2s) of a cell, at s^3
 * transforms a radius. */
#define SUBCELL_MAX 8

/*
 * The kernel for a void centred at offset (ox, oy, oz) from its cell's centre,
 * in cells: each cell holds how many of the finder's lattice points inside
 * the sphere land in it (survey_void_footprint() in exodus_survey.c, same
 * spacing and placement), wrapped periodically. The mask convolved with it,
 * over the returned total, is the footprint the finder would report.
 */
static uint64_t fill_lattice(sif_grid_t* kernel, double radius, double cell,
  const double o[3]) {

  const uint32_t n = kernel->n_cells;
  double h = 0.125 * radius;
  if (h < 0.5 * cell)
    h = 0.5 * cell;
  const int32_t half = (int32_t)(2.0 * radius / h) + 1;
  const double r2 = radius * radius;

  memset(kernel->values, 0, kernel->total_cells * sizeof(sif_real));
  uint64_t total = 0;
  for (int32_t a = -half; a < half; a++) {
    const double dx = ((double)a + 0.5) * h;
    const int64_t jx = (int64_t)floor(0.5 + o[0] + dx / cell);
    for (int32_t b = -half; b < half; b++) {
      const double dy = ((double)b + 0.5) * h;
      const int64_t jy = (int64_t)floor(0.5 + o[1] + dy / cell);
      for (int32_t c = -half; c < half; c++) {
        const double dz = ((double)c + 0.5) * h;
        if (dx * dx + dy * dy + dz * dz > r2)
          continue;
        const int64_t jz = (int64_t)floor(0.5 + o[2] + dz / cell);
        kernel->values[sif__flat_index(n, (uint32_t)((jx % n + n) % n),
          (uint32_t)((jy % n + n) % n), (uint32_t)((jz % n + n) % n))] +=
          1.0f;
        total++;
      }
    }
  }
  return total;
}

/* The largest radius whose sphere around an observed cell stays clear of the
 * footprint's periodic images: along each axis the images sit n minus the
 * footprint's extent cells away. */
static double largest_radius(const sif_bitmask_t* occupied, uint32_t n,
  double cell) {

  uint32_t lo[3] = {n, n, n}, hi[3] = {0, 0, 0};

#pragma omp parallel SIF_OMP_TEAM
  {
    uint32_t tlo[3] = {n, n, n}, thi[3] = {0, 0, 0};
#pragma omp for schedule(static) nowait
    for (uint64_t c = 0; c < occupied->n_bits; c++) {
      if (!sif_bitmask_get(occupied, c))
        continue;
      const uint32_t ix = (uint32_t)(c / ((uint64_t)n * n));
      const uint32_t iy = (uint32_t)((c / n) % n);
      const uint32_t iz = (uint32_t)(c % n);
      const uint32_t idx[3] = {ix, iy, iz};
      for (int k = 0; k < 3; k++) {
        if (idx[k] < tlo[k])
          tlo[k] = idx[k];
        if (idx[k] > thi[k])
          thi[k] = idx[k];
      }
    }
#pragma omp critical
    for (int k = 0; k < 3; k++) {
      if (tlo[k] < lo[k])
        lo[k] = tlo[k];
      if (thi[k] > hi[k])
        hi[k] = thi[k];
    }
  }

  uint32_t widest = 0;
  for (int k = 0; k < 3; k++)
    if (hi[k] - lo[k] > widest)
      widest = hi[k] - lo[k];
  return (double)(n - widest) * cell;
}

int sif_survey_effective_volume(const sif_chain_mesh_t* random_mesh,
  const sif_grid_t* grid, const sif_real* radii, uint32_t n_radii,
  sif_real min_footprint, uint32_t subcell, sif_real* volumes) {

  if (!random_mesh || random_mesh->n_particles == 0 || !grid || !radii ||
      n_radii == 0 || !volumes) {
    SIF_LOG_ERROR(TAG, "%s",
      !random_mesh || random_mesh->n_particles == 0 ? "random_mesh: no randoms"
      : !grid                                        ? "grid: NULL"
      : !volumes                                     ? "volumes: NULL"
                                                     : "radii: none given");
    return SIF_ERR_INVALID;
  }
  if (!(min_footprint >= 0.0f && min_footprint <= 1.0f)) {
    SIF_LOG_ERROR(TAG, "min_footprint: %g (expected 0 to 1)",
      (double)min_footprint);
    return SIF_ERR_INVALID;
  }
  if (subcell < 1 || subcell > SUBCELL_MAX) {
    SIF_LOG_ERROR(TAG, "subcell: %u (expected 1 to %d)", subcell, SUBCELL_MAX);
    return SIF_ERR_INVALID;
  }
  if (random_mesh->box_length != grid->box_length) {
    SIF_LOG_ERROR(TAG,
      "random_mesh: box %g (expected the grid's, %g)",
      (double)random_mesh->box_length, (double)grid->box_length);
    return SIF_ERR_INVALID;
  }
  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] > 0.0f) || !isfinite(radii[i])) {
      SIF_LOG_ERROR(
        TAG, "radii[%u] = %g: not a positive radius", i, (double)radii[i]);
      return SIF_ERR_INVALID;
    }
  }

  sif_fft_manager_t* fft_mgr = sif__fft_manager();
  if (!fft_mgr)
    return sif_error_status();

  sif_bitmask_t* occupied = NULL;
  sif_grid_t* mask = NULL;
  sif_fft_workspace_t* ws = NULL;
  sif_grid_t* kernel = NULL;
  sif_fft_workspace_t* kernel_ws = NULL;
  int status = sif__exodus_survey_occupancy(&occupied, random_mesh, grid);
  if (status != SIF_OK)
    goto done;

  const uint32_t n = grid->n_cells;
  const double cell = (double)grid->cell_length;
  const double cell_volume = cell * cell * cell;

  const double r_limit = largest_radius(occupied, n, cell);
  for (uint32_t i = 0; i < n_radii; i++) {
    if (!((double)radii[i] < r_limit)) {
      SIF_LOG_ERROR(TAG,
        "radii[%u] = %g: reaches the footprint's periodic image (expected "
        "below %g; size the box with sif_finder_exodus_survey_box)",
        i, (double)radii[i], r_limit);
      status = SIF_ERR_INVALID;
      goto done;
    }
  }

  mask = sif_grid_alloc(n, grid->box_length);
  if (!mask) {
    status = SIF_ERR_ALLOC;
    goto done;
  }
#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint64_t c = 0; c < mask->total_cells; c++)
    mask->values[c] = (sif_real)sif_bitmask_get(occupied, c);

  ws = sif__fft_workspace_alloc(fft_mgr, n);
  if (!ws || sif__fft_grid_forward(ws, mask) != SIF_OK ||
      sif__fft_workspace_init_backward(ws, fft_mgr) != SIF_OK) {
    SIF_LOG_ERROR(TAG, "failed to transform the footprint");
    status = SIF_ERR_ALLOC;
    goto done;
  }

  kernel = sif_grid_alloc(n, grid->box_length);
  kernel_ws = kernel ? sif__fft_workspace_alloc(fft_mgr, n) : NULL;
  if (!kernel_ws) {
    status = SIF_ERR_ALLOC;
    goto done;
  }

  for (uint32_t i = 0; i < n_radii; i++) {
    uint64_t kept = 0;
    const uint32_t n_centres = subcell * subcell * subcell;
    for (uint32_t s = 0; s < n_centres; s++) {
      double o[3];
      uint32_t m = s;
      for (int k = 0; k < 3; k++, m /= subcell)
        o[k] = ((double)(m % subcell) + 0.5) / (double)subcell - 0.5;

      const uint64_t points = fill_lattice(kernel, (double)radii[i], cell, o);
      const sif_real cut =
        (sif_real)((double)min_footprint * (double)points - COUNT_TOLERANCE);

      status = sif__fft_grid_forward(kernel_ws, kernel);
      if (status == SIF_OK)
        status = sif__fft_apply_kernel(ws, kernel_ws);
      const sif_real* count =
        status == SIF_OK ? sif__fft_grid_backward(ws) : NULL;
      if (!count) {
        SIF_LOG_ERROR(TAG, "radii[%u] = %g: convolving the footprint failed",
          i, (double)radii[i]);
        status = status == SIF_OK ? SIF_ERR_ALLOC : status;
        goto done;
      }

#pragma omp parallel for SIF_OMP_TEAM schedule(static) reduction(+ : kept)
      for (uint64_t c = 0; c < mask->total_cells; c++)
        kept += sif_bitmask_get(occupied, c) && count[c] >= cut;
    }

    volumes[i] = (sif_real)((double)kept * cell_volume / (double)n_centres);
  }

  SIF_LOG_INFO(TAG,
    "effective volume: %u radii %g to %g on a %u^3 grid, footprint >= %g, "
    "%u^3 centres a cell",
    n_radii, (double)radii[0], (double)radii[n_radii - 1], n,
    (double)min_footprint, subcell);

done:
  sif__fft_workspace_free(kernel_ws);
  sif_grid_free(kernel);
  sif__fft_workspace_free(ws);
  sif_grid_free(mask);
  sif_bitmask_free(occupied);
  return status;
}

#undef TAG
