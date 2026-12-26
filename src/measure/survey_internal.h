/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF__MEASURE_SURVEY_INTERNAL_H
#define SIF__MEASURE_SURVEY_INTERNAL_H

/**
 * @file survey_internal.h
 * @brief Void centres tried over a survey footprint, for the effective volume
 * and the size function weighted by it.
 */

#include "sif/structures/bitmask.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/grid.h"

#include <stdbool.h>
#include <stdint.h>

/** @brief The cells the survey finder takes as observed. */
typedef struct {
  sif_bitmask_t* occupied;
  uint64_t n_occupied;
  uint32_t n_cells;
  sif_real cell;
  sif_real box;
} sif__survey_mask_t;

/** @brief Fills @p mask from the randoms, or logs why it cannot. Closed with
 * sif__survey_mask_close(), whatever is returned. */
SIF_NODISCARD int sif__survey_mask_open(sif__survey_mask_t* mask,
  const sif_chain_mesh_t* random_mesh, const sif_grid_t* grid);

void sif__survey_mask_close(sif__survey_mask_t* mask);

/** @brief Void centres spread evenly over the observed cells. */
typedef struct {
  sif_real* xyz; /**< 3 n */
  uint32_t n;
  double volume; /**< observed volume each stands for */
} sif__survey_centres_t;

/**
 * @brief Draws the centres: anywhere in the observed cells, or @p on_nodes
 * only at their centres, where an unrefined void is; then all of them once
 * if there are no more than @p n. The same centres in every call. Released with
 * free(xyz).
 */
SIF_NODISCARD int sif__survey_centres_draw(sif__survey_centres_t* centres,
  const sif__survey_mask_t* mask, bool on_nodes, uint32_t n);

/** @brief Whether a void of @p radius at each centre would have a footprint of
 * at least @p min_footprint: @p kept, 1 or 0. */
void sif__survey_centres_try(const sif__survey_mask_t* mask,
  const sif__survey_centres_t* centres, sif_real radius, sif_real min_footprint,
  uint8_t* kept);

/** @brief The eigenvalues and unit eigenvectors (vec[k] for val[k]) of the
 * symmetric matrix a. */
void sif__sym3_eigen(const double a[3][3], double val[3], double vec[3][3]);

#endif /* SIF__MEASURE_SURVEY_INTERNAL_H */
