/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file survey_volume.h
 * @brief Comoving volume of a survey from its random catalogue.
 */

#ifndef SIF_MEASURE_SURVEY_VOLUME_H
#define SIF_MEASURE_SURVEY_VOLUME_H

#include <stdbool.h>

#include "sif/core/macros.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"
#include "sif/structures/grid.h"

/**
 * @brief Comoving volume of a survey footprint from its randoms.
 *
 * @param randoms Random catalogue, in Cartesian coordinates; not modified
 * @param observer Observer position; NULL for the origin
 * @param[out] volume Volume, in the cube of the position units
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
SIF_NODISCARD int sif_survey_volume(
  const sif_field_t* randoms, const sif_real observer[3], sif_real* volume);

/**
 * @brief Effective volume of a survey for voids of each radius: the observed
 * cells whose sphere has at least min_footprint of its volume inside the
 * footprint.
 *
 * @param random_mesh Chain mesh of the randoms, as given to the survey finder
 * @param grid The grid the survey finder ran on; only its geometry is read
 * @param radii Void radii, positive
 * @param n_radii Number of radii
 * @param min_footprint Smallest footprint a void is kept with, 0 to 1
 * @param on_nodes Whether voids sit on the grid nodes, as those the finder did
 * not refine, or anywhere
 * @param n_centres Void centres tried: the relative error is
 * sqrt((1 - p) / (p n_centres)) for a share p of them kept
 * @param[out] volumes n_radii volumes, in the cube of the position units
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
SIF_NODISCARD int sif_survey_effective_volume(
  const sif_chain_mesh_t* random_mesh, const sif_grid_t* grid,
  const sif_real* radii, uint32_t n_radii, sif_real min_footprint,
  bool on_nodes, uint32_t n_centres, sif_real* volumes);

#endif /* SIF_MEASURE_SURVEY_VOLUME_H */
