/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file tessellation.h
 * @brief Voronoi tessellation of a tracer field, measured by random sampling.
 */

#ifndef SIF_STRUCTURES_TESSELLATION_H
#define SIF_STRUCTURES_TESSELLATION_H

#include <math.h>
#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"
#include "sif/structures/grid.h"

/**
 * @brief Sampled Voronoi tessellation.
 */
typedef struct {
  /** Number of tracers. */
  uint64_t n_tracers;
  /** Number of samples. */
  uint64_t n_samples;
  /** Tracers with no sample (zero volume). */
  uint64_t n_empty;
  /** Cells per side of the source mesh. */
  uint32_t n_cells;
  sif_real box_length;
  /** Volume per sample. */
  sif_real sample_volume;

  /** Cell volume of each tracer, in mesh order. */
  sif_real* volumes;

  /** Samples as a field, each with a share of its owner's weight and its
   * velocity. */
  sif_field_t* samples;
} sif_tessellation_t;

/** @brief Default samples per tracer. */
#define SIF_TESSELLATION_DEFAULT_SAMPLES 32u

/**
 * @brief Samples per tracer for a given relative error on a cell volume.
 *
 * @param relative_volume_error Relative error, in (0, 1]; otherwise the
 * default rate
 *
 * @return Samples per tracer, at least 1.
 */
static inline uint32_t sif_tessellation_suggest_samples(
  sif_real relative_volume_error) {

  if (!(relative_volume_error > (sif_real)0.0) ||
      relative_volume_error > (sif_real)1.0)
    return SIF_TESSELLATION_DEFAULT_SAMPLES;

  const double n =
    ceil(1.0 / ((double)relative_volume_error * (double)relative_volume_error));

  return (n < 1.0) ? 1u : (uint32_t)n;
}

/**
 * @brief Samples the Voronoi tessellation of a mesh's tracers.
 *
 * @param mesh Chain mesh of the tracers
 * @param samples_per_tracer Samples per tracer, positive; at least one per
 * mesh cell in all
 * @param seed Random seed
 * @param opt SIF_PBC_PERIODIC or SIF_PBC_OPEN
 *
 * @return Tessellation, released with sif_tessellation_free, or NULL on
 * invalid input or failure.
 */
SIF_NODISCARD sif_tessellation_t* sif_tessellation_alloc(
  const sif_chain_mesh_t* mesh, uint32_t samples_per_tracer, uint64_t seed,
  sif_option opt);

/**
 * @brief Releases a tessellation. Accepts NULL.
 */
void sif_tessellation_free(sif_tessellation_t* tess);

/**
 * @brief Chain mesh of the samples of a tessellation.
 *
 * @param tess Tessellation; not modified
 * @param n_cells Cells per side
 * @param opt As sif_chain_mesh_alloc
 *
 * @return Chain mesh, released with sif_chain_mesh_free, or NULL on invalid
 * input or failure.
 */
SIF_NODISCARD sif_chain_mesh_t* sif_chain_mesh_alloc_tessellation(
  const sif_tessellation_t* tess, uint32_t n_cells, sif_option opt);

/**
 * @brief Chain mesh of the samples of a tessellation, moving them.
 *
 * @param tess Tessellation; its samples are emptied, also on failure
 * @param n_cells Cells per side
 * @param opt As sif_chain_mesh_alloc
 *
 * @return Chain mesh, released with sif_chain_mesh_free, or NULL on invalid
 * input or failure.
 */
SIF_NODISCARD sif_chain_mesh_t* sif_chain_mesh_alloc_tessellation_consume(
  sif_tessellation_t* tess, uint32_t n_cells, sif_option opt);

/**
 * @brief CIC density of the samples of a tessellation.
 *
 * @param grid Grid over the same box; overwritten
 * @param tess Tessellation, with its samples
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, or an error of
 * sif_grid_assign_cic; the grid is unchanged on failure.
 */
SIF_NODISCARD int sif_grid_assign_cic_tessellation(
  sif_grid_t* grid, const sif_tessellation_t* tess);

#endif /* SIF_STRUCTURES_TESSELLATION_H */
