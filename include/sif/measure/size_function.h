/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file size_function.h
 * @brief Void size function of a catalogue, and merging of size functions.
 */

#ifndef SIF_MEASURE_SIZE_FUNCTION_H
#define SIF_MEASURE_SIZE_FUNCTION_H

#include <stdbool.h>
#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/grid.h"
#include "sif/structures/size_function.h"

/**
 * @brief Void size function of a catalogue.
 *
 * @param cat Catalogue
 * @param box_length Side length of the box
 * @param n_bins Number of radius bins, at least 1
 * @param opt SIF_VSF_BIN_LN (default) or SIF_VSF_BIN_LINEAR
 * @param r_min_in Smallest radius; 0 or less for the catalogue's smallest
 * @param r_max_in Largest radius; 0 or less for the catalogue's largest
 *
 * @return Size function, released with sif_size_function_free, or NULL on
 * invalid input or failure.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_catalogue(
  const sif_catalogue_t* cat, sif_real box_length, uint32_t n_bins,
  sif_option opt, sif_real r_min_in, sif_real r_max_in);

/**
 * @brief Void size function of a survey catalogue: voids with at least
 * min_footprint inside the footprint, each weighted by the effective volume
 * at its radius (sif_survey_effective_volume).
 *
 * Requires sif_system_init().
 *
 * @param cat Catalogue from the survey finder, with footprints
 * @param random_mesh Chain mesh of the randoms, as given to the survey finder
 * @param grid The grid the survey finder ran on; only its geometry is read
 * @param n_bins Number of radius bins, at least 1
 * @param min_footprint Smallest footprint a void is kept with, 0 to 1
 * @param subcell Void centres tried per cell along each axis for the
 * effective volume, 1 to 8; the cost grows as its cube
 * @param opt SIF_VSF_BIN_LN (default) or SIF_VSF_BIN_LINEAR
 * @param r_min_in Smallest radius; 0 or less for the kept voids' smallest
 * @param r_max_in Largest radius; 0 or less for the kept voids' largest
 *
 * @return Size function, released with sif_size_function_free, or NULL on
 * invalid input or failure.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_survey(
  const sif_catalogue_t* cat, const sif_chain_mesh_t* random_mesh,
  const sif_grid_t* grid, uint32_t n_bins, sif_real min_footprint,
  uint32_t subcell, sif_option opt, sif_real r_min_in, sif_real r_max_in);

/**
 * @brief Merges several size functions onto one radius grid.
 *
 * @param vsfs Size functions, all with the same binning convention
 * @param n_vsfs Number of size functions
 * @param master_bins Number of radius bins of the result
 * @param domains Optional radius range of each input; NULL for their full
 * ranges
 * @param opt SIF_VSF_MERGE_MEAN (default), SIF_VSF_MERGE_MEDIAN or
 * SIF_VSF_MERGE_STITCH
 *
 * @return Size function, released with sif_size_function_free, or NULL on
 * invalid input or failure.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_combine(
  const sif_size_function_t** vsfs, uint32_t n_vsfs, uint32_t master_bins,
  const sif_interval_t* domains, sif_option opt);

#endif /* SIF_MEASURE_SIZE_FUNCTION_H */
