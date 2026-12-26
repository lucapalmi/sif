/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file size_function.h
 * @brief Void size function of catalogues.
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
 * @brief Edges of radius bins covering [start, stop], from either the number
 * of bins or their size.
 *
 * The first edge is @p start. With @p n_bins the last is @p stop; with
 * @p bin_size it is the first edge at or past @p stop.
 *
 * @param start Smallest radius; positive for SIF_VSF_BIN_LN, 0 or more for
 * SIF_VSF_BIN_LINEAR
 * @param stop Largest radius, above @p start
 * @param n_bins Number of bins, or 0 to give @p bin_size
 * @param bin_size Size of each bin, in ln R or in R after @p scale, or 0 to
 * give @p n_bins
 * @param scale SIF_VSF_BIN_LN (default) or SIF_VSF_BIN_LINEAR
 * @param[out] n_bins_out Number of bins
 *
 * @return n_bins_out + 1 edges, freed with sif_free_aligned, or NULL on
 * invalid input or failure.
 */
SIF_NODISCARD sif_real* sif_size_function_bins(double start, double stop,
  uint32_t n_bins, double bin_size, sif_option scale, uint32_t* n_bins_out);

/**
 * @brief Void size function of a periodic box, or of several measured as one
 * volume, with Poisson errors.
 *
 * Voids outside the edges are left out; one at the last edge is inside.
 *
 * @param cats Catalogue of each box, n_boxes
 * @param n_boxes Number of boxes, at least 1
 * @param box_length Side length of each box
 * @param r_edges Bin edges, n_bins + 1, increasing; positive for
 * SIF_VSF_UNITS_LN_R, 0 or more for SIF_VSF_UNITS_R
 * @param n_bins Number of radius bins, at least 1
 * @param units SIF_VSF_UNITS_LN_R for dn/dlnR, with the bin centres halfway in
 * ln R, or SIF_VSF_UNITS_R for dn/dR, halfway in R
 * @param join How the boxes are related: SIF_VSF_JOIN_NONE for one box,
 * SIF_VSF_JOIN_INDEPENDENT for two or more, SIF_VSF_JOIN_INVERTED_PHASES for
 * two
 *
 * @return Size function, released with sif_size_function_free, or NULL on
 * invalid input or failure.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_poisson(
  const sif_catalogue_t* const* cats, uint32_t n_boxes, sif_real box_length,
  const sif_real* r_edges, uint32_t n_bins, sif_vsf_units_t units,
  sif_vsf_join_t join);

/**
 * @brief sif_size_function_poisson() with the covariance of the bins too, from
 * a delete-one jackknife over equal cubic regions of the boxes.
 *
 * With SIF_VSF_JOIN_INVERTED_PHASES the same region of the two boxes counts as
 * one.
 *
 * @param cats Catalogue of each box, n_boxes, in Cartesian coordinates
 * @param n_boxes Number of boxes, at least 1
 * @param box_length Side length of each box
 * @param r_edges Bin edges, as for sif_size_function_poisson()
 * @param n_bins Number of radius bins, at least 1
 * @param regions_per_side Regions along each side of a box; at least 2 regions
 * in all
 * @param units SIF_VSF_UNITS_LN_R or SIF_VSF_UNITS_R
 * @param join As for sif_size_function_poisson()
 *
 * @return Size function, released with sif_size_function_free, or NULL on
 * invalid input or failure.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_covariance(
  const sif_catalogue_t* const* cats, uint32_t n_boxes, sif_real box_length,
  const sif_real* r_edges, uint32_t n_bins, uint32_t regions_per_side,
  sif_vsf_units_t units, sif_vsf_join_t join);

/**
 * @brief sif_size_function_covariance() for several size functions of the same
 * boxes, such as different thresholds, with the covariance between them.
 *
 * @param cats Catalogues, n_vsfs x n_boxes: every box of the first size
 * function, then of the second
 * @param n_vsfs Number of size functions, at least 1
 * @param n_boxes Number of boxes, at least 1
 * @param box_length Side length of each box
 * @param r_edges Bin edges of each size function, n_vsfs arrays
 * @param n_bins Number of radius bins of each size function, n_vsfs
 * @param regions_per_side Regions along each side of a box; at least 2 regions
 * in all
 * @param units SIF_VSF_UNITS_LN_R or SIF_VSF_UNITS_R
 * @param join As for sif_size_function_poisson()
 *
 * @return Set, released with sif_size_function_set_free, or NULL on invalid
 * input or failure.
 */
SIF_NODISCARD sif_size_function_set_t* sif_size_function_set_covariance(
  const sif_catalogue_t* const* cats, uint32_t n_vsfs, uint32_t n_boxes,
  sif_real box_length, const sif_real* const* r_edges, const uint32_t* n_bins,
  uint32_t regions_per_side, sif_vsf_units_t units, sif_vsf_join_t join);

/**
 * @brief Void size function of a survey catalogue: voids with at least
 * min_footprint inside the footprint, each weighted by the effective volume
 * at its radius (sif_survey_effective_volume).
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

#endif /* SIF_MEASURE_SIZE_FUNCTION_H */
