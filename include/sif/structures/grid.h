/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file grid.h
 * @brief Cubic grid of a scalar field: mass assignment and density contrast.
 */

#ifndef SIF_STRUCTURES_GRID_H
#define SIF_STRUCTURES_GRID_H

#include "sif/core/macros.h"
#include "sif/structures/field.h"

#include <stdint.h>

/**
 * @brief Content of a grid's cells.
 */
typedef enum {
  /** Zeroed. */
  SIF_GRID_EMPTY = 0,
  /** Deposited weight per unit volume. */
  SIF_GRID_DENSITY,
  /** Density contrast, rho / rho_mean - 1. */
  SIF_GRID_DENSITY_CONTRAST
} sif_grid_content_t;

/**
 * @brief Mass-assignment scheme; the value is the window order. UNKNOWN is
 * treated as CIC.
 */
typedef enum {
  SIF_ASSIGNMENT_UNKNOWN = 0,
  SIF_ASSIGNMENT_NGP = 1, /**< Nearest grid point: 1 cell. */
  SIF_ASSIGNMENT_CIC = 2, /**< Cloud in cell: 2 cells, trilinear. */
  SIF_ASSIGNMENT_TSC = 3, /**< Triangular-shaped cloud: 3 cells. */
  SIF_ASSIGNMENT_PCS = 4  /**< Piecewise cubic spline: 4 cells. */
} sif_assignment_t;

/** Option of sif_grid_assign: interlaced deposit. */
#define SIF_GRID_INTERLACE (1u << 8)

/**
 * @brief Cubic grid over a periodic box.
 */
typedef struct {
  /** Cell values, row-major, z fastest. */
  sif_real* values;

  /** Content of #values. */
  sif_grid_content_t content;

  /** Assignment scheme the cells were deposited with. */
  sif_assignment_t assignment;

  /** 1 if interlaced. */
  uint32_t interlaced;

  /** Poisson shot noise of the particles assigned, box volume * sum(w^2) /
   * sum(w)^2; 0 if unknown. */
  sif_real shot_noise;

  /** Cells per side. */
  uint32_t n_cells;
  /** Total number of cells. */
  uint64_t total_cells;
  /** Box side length. */
  sif_real box_length;
  /** Cell side length. */
  sif_real cell_length;

  /** n_cells - 1 if n_cells is a power of two, else 0. */
  uint32_t p2_mask;
  /** log2(n_cells) if n_cells is a power of two, else 0. */
  uint32_t p2_shift;
} sif_grid_t;

/**
 * @brief Allocates a zeroed grid.
 *
 * @param n_cells Cells per side, positive
 * @param box_length Box side length, positive
 *
 * @return Grid, released with sif_grid_free, or NULL on invalid input or
 * failure.
 */
SIF_NODISCARD sif_grid_t* sif_grid_alloc(uint32_t n_cells, sif_real box_length);

/**
 * @brief Releases a grid. Accepts NULL.
 */
void sif_grid_free(sif_grid_t* grid);

/**
 * @brief Density of a field by mass assignment.
 *
 * @param grid Grid, at least 4 cells per side; overwritten
 * @param field Field, Cartesian, positions in [0, box_length)
 * @param scheme SIF_ASSIGNMENT_NGP, _CIC, _TSC or _PCS
 * @param opt #SIF_GRID_INTERLACE or 0
 *
 * @return As sif_grid_assign_cic.
 */
SIF_NODISCARD int sif_grid_assign(sif_grid_t* grid, const sif_field_t* field,
  sif_assignment_t scheme, sif_option opt);

/**
 * @brief Density of a field by CIC assignment.
 *
 * @param grid Grid; overwritten
 * @param field Field, Cartesian, positions in [0, box_length)
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE for
 * particles outside the box, SIF_ERR_ALLOC on a failed allocation; the grid
 * is unchanged on failure.
 */
SIF_NODISCARD int sif_grid_assign_cic(
  sif_grid_t* grid, const sif_field_t* field);

/**
 * @brief Converts a density grid to the density contrast, in place.
 *
 * @param grid Grid holding a density
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE for a
 * non-positive mean; the grid is unchanged on failure.
 */
SIF_NODISCARD int sif_grid_to_density_contrast(sif_grid_t* grid);

#endif /* SIF_STRUCTURES_GRID_H */
