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
 * Measured by trying centres all over the observed cells and asking, for each,
 * the finder's own question: the footprint is the cells its randoms reach,
 * with the chance holes closed (sif__exodus_survey_occupancy()), on the grid
 * it ran on, and the fraction is computed by the very function that wrote
 * Catalogue.footprint (sif__exodus_survey_sphere_footprint()). The finder
 * drops a candidate centred in an unobserved cell, so none is tried there.
 *
 * Why random centres and not every cell at once with a transform: the spheres
 * are lattices of points on a lattice of cells, and centres on a regular
 * lattice of their own beat against both. Tried with up to 6^3 centres a
 * cell, that was off by up to 2% with no convergence, at two transforms of the
 * grid per centre. Here the error is the binomial one, sqrt((1-p) / (p N)) for
 * a share p kept, and the cost does not depend on the grid.
 */

#include "sif/measure/survey_volume.h"

#include "core/threads_internal.h"
#include "finder/exodus_internal.h"
#include "measure/survey_internal.h"
#include "sif/structures/bitmask.h"
#include "sif/utils/logger.h"
#include "sif/utils/random.h"

#include <math.h>
#include <stdlib.h>

#define TAG "measure.survey"

/* Uniform in [0, 1), the k-th number of centre i: the same whatever the
 * threads, and in every call. */
static double centre_uniform(uint64_t i, uint32_t k) {
  uint64_t state = 0x5EF1u + 4 * i + k;
  return (double)(sif__splitmix64(&state) >> 11) * 0x1.0p-53;
}

/* The cell each centre falls in, n of them in increasing order. The observed
 * cells, end to end, are cut into n equal stretches with a centre in each:
 * every part of the footprint gets its share of centres. */
static void draw_cells(const sif_bitmask_t* occupied, uint64_t n_occupied,
  uint64_t* cells, uint32_t n) {

  uint64_t word = 0, before = 0; /* observed cells before this word */
  uint64_t bits = occupied->words[0];
  for (uint32_t i = 0; i < n; i++) {
    uint64_t rank = n == n_occupied
                      ? i
                      : (uint64_t)(((double)i + centre_uniform(i, 0)) /
                                   (double)n * (double)n_occupied);
    if (rank >= n_occupied)
      rank = n_occupied - 1;

    uint64_t held = (uint64_t)__builtin_popcountll(bits);
    while (before + held <= rank) {
      before += held;
      bits = occupied->words[++word];
      held = (uint64_t)__builtin_popcountll(bits);
    }
    uint64_t left = bits;
    for (uint64_t skip = rank - before; skip > 0; skip--)
      left &= left - 1;
    cells[i] = 64 * word + (uint64_t)__builtin_ctzll(left);
  }
}

int sif__survey_mask_open(sif__survey_mask_t* mask,
  const sif_chain_mesh_t* random_mesh, const sif_grid_t* grid) {

  *mask = (sif__survey_mask_t){0};
  if (!random_mesh || random_mesh->n_particles == 0 || !grid) {
    SIF_LOG_ERROR(TAG, "%s", grid ? "random_mesh: no randoms" : "grid: NULL");
    return SIF_ERR_INVALID;
  }
  if (random_mesh->box_length != grid->box_length) {
    SIF_LOG_ERROR(TAG, "random_mesh: box %g (expected the grid's, %g)",
      (double)random_mesh->box_length, (double)grid->box_length);
    return SIF_ERR_INVALID;
  }
  const int status =
    sif__exodus_survey_occupancy(&mask->occupied, random_mesh, grid);
  if (status != SIF_OK)
    return status;
  mask->n_occupied = sif_bitmask_count_set(mask->occupied);
  mask->n_cells = grid->n_cells;
  mask->cell = grid->cell_length;
  mask->box = grid->box_length;
  return SIF_OK;
}

void sif__survey_mask_close(sif__survey_mask_t* mask) {
  sif_bitmask_free(mask->occupied);
  mask->occupied = NULL;
}

int sif__survey_centres_draw(sif__survey_centres_t* centres,
  const sif__survey_mask_t* mask, bool on_nodes, uint32_t n) {

  const bool every_node = on_nodes && mask->n_occupied <= n;
  if (every_node)
    n = (uint32_t)mask->n_occupied;
  const double cell = (double)mask->cell;
  *centres = (sif__survey_centres_t){.n = n,
    .volume = (double)mask->n_occupied * cell * cell * cell / (double)n};

  uint64_t* cells = malloc((size_t)n * sizeof(uint64_t));
  centres->xyz = malloc(3 * (size_t)n * sizeof(sif_real));
  if (!cells || !centres->xyz) {
    SIF_LOG_ERROR(TAG, "failed to allocate %u void centres", n);
    free(cells);
    free(centres->xyz);
    centres->xyz = NULL;
    return SIF_ERR_ALLOC;
  }
  draw_cells(mask->occupied, mask->n_occupied, cells, n);

  const uint64_t side = mask->n_cells;
#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint32_t i = 0; i < n; i++) {
    const uint64_t node[3] = {
      cells[i] / (side * side), (cells[i] / side) % side, cells[i] % side};
    for (uint32_t k = 0; k < 3; k++) {
      const double shift = on_nodes ? 0.0 : centre_uniform(i, k + 1) - 0.5;
      centres->xyz[3 * (size_t)i + k] =
        (sif_real)(((double)node[k] + shift) * cell);
    }
  }
  free(cells);
  return SIF_OK;
}

void sif__survey_centres_try(const sif__survey_mask_t* mask,
  const sif__survey_centres_t* centres, sif_real radius, sif_real min_footprint,
  uint8_t* kept) {
#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint32_t i = 0; i < centres->n; i++)
    kept[i] = sif__exodus_survey_sphere_footprint(mask->occupied, mask->n_cells,
                mask->cell, mask->box, centres->xyz + 3 * (size_t)i,
                radius) >= min_footprint;
}

int sif_survey_effective_volume(const sif_chain_mesh_t* random_mesh,
  const sif_grid_t* grid, const sif_real* radii, uint32_t n_radii,
  sif_real min_footprint, bool on_nodes, uint32_t n_centres,
  sif_real* volumes) {

  if (!radii || n_radii == 0 || !volumes) {
    SIF_LOG_ERROR(TAG, "%s", volumes ? "radii: none given" : "volumes: NULL");
    return SIF_ERR_INVALID;
  }
  if (!(min_footprint >= 0.0f && min_footprint <= 1.0f)) {
    SIF_LOG_ERROR(TAG, "min_footprint: %g (expected 0 to 1)",
      (double)min_footprint);
    return SIF_ERR_INVALID;
  }
  if (n_centres == 0) {
    SIF_LOG_ERROR(TAG, "n_centres: 0 (expected at least 1)");
    return SIF_ERR_INVALID;
  }
  for (uint32_t i = 0; i < n_radii; i++) {
    if (!(radii[i] > 0.0f) || !isfinite(radii[i])) {
      SIF_LOG_ERROR(
        TAG, "radii[%u] = %g: not a positive radius", i, (double)radii[i]);
      return SIF_ERR_INVALID;
    }
  }

  sif__survey_mask_t mask;
  sif__survey_centres_t centres = {0};
  uint8_t* kept = NULL;
  int status = sif__survey_mask_open(&mask, random_mesh, grid);
  if (status == SIF_OK)
    status = sif__survey_centres_draw(&centres, &mask, on_nodes, n_centres);
  if (status == SIF_OK && !(kept = malloc(centres.n))) {
    SIF_LOG_ERROR(TAG, "failed to allocate %u void centres", centres.n);
    status = SIF_ERR_ALLOC;
  }

  /* The same centres at every radius, so that their noise does not make the
   * volume jump from one to the next. */
  for (uint32_t r = 0; status == SIF_OK && r < n_radii; r++) {
    sif__survey_centres_try(&mask, &centres, radii[r], min_footprint, kept);
    uint64_t count = 0;
    for (uint32_t i = 0; i < centres.n; i++)
      count += kept[i];
    volumes[r] = (sif_real)((double)count * centres.volume);
  }

  if (status == SIF_OK)
    SIF_LOG_INFO(TAG,
      "effective volume: %u radii %g to %g on a %u^3 grid, footprint >= %g, "
      "%u centres",
      n_radii, (double)radii[0], (double)radii[n_radii - 1], mask.n_cells,
      (double)min_footprint, centres.n);

  free(kept);
  free(centres.xyz);
  sif__survey_mask_close(&mask);
  return status;
}

#undef TAG
