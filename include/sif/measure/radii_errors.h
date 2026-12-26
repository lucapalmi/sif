/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file radii_errors.h
 * @brief Errors of the void radii from the shot noise of the tracers.
 */

#ifndef SIF_MEASURE_RADII_ERRORS_H
#define SIF_MEASURE_RADII_ERRORS_H

#include "sif/core/macros.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"

/**
 * @brief Fills the radii_errors column of a catalogue found in a periodic box:
 * half the range of radii around each void's at which the tracers inside are
 * within their Poisson noise of the threshold.
 *
 * @param catalogue Catalogue, Cartesian, with the radii that enclose the
 * threshold, as from the exodus finder
 * @param mesh Chain mesh of the tracers
 * @param threshold Density contrast threshold of the voids, in (-1, 0)
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input or if most voids do not
 * enclose the threshold in this mesh, SIF_ERR_ALLOC on a failed allocation.
 */
SIF_NODISCARD int sif_radii_errors(
  sif_catalogue_t* catalogue, const sif_chain_mesh_t* mesh, sif_real threshold);

/**
 * @brief Fills the radii_errors column of a catalogue found in a survey, as
 * sif_radii_errors() against the randoms.
 *
 * @param catalogue Catalogue, Cartesian, in the frame the survey finder
 * returned it in
 * @param data_mesh Chain mesh of the data, as given to the survey finder
 * @param random_mesh Chain mesh of the randoms, over the same box
 * @param offset Offset from sif_finder_exodus_survey_box; NULL for none
 * @param threshold Density contrast threshold of the voids, in (-1, 0)
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input or if most voids do not
 * enclose the threshold in these meshes, SIF_ERR_ALLOC on a failed allocation.
 */
SIF_NODISCARD int sif_radii_errors_survey(sif_catalogue_t* catalogue,
  const sif_chain_mesh_t* data_mesh, const sif_chain_mesh_t* random_mesh,
  const sif_real offset[3], sif_real threshold);

#endif /* SIF_MEASURE_RADII_ERRORS_H */
