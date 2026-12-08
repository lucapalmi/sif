/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file chain_mesh.h
 * @brief Chain mesh: particles binned into cubic cells over a box, for
 * neighbour queries.
 */

#ifndef SIF_STRUCTURES_CHAIN_MESH_H
#define SIF_STRUCTURES_CHAIN_MESH_H

#include "sif/core/macros.h"
#include "sif/structures/field.h"
#include <stdbool.h>
#include <stdint.h>

/**
 * @brief Chain mesh over the box [0, box_length)^3.
 */
typedef struct {
  /** Cells per side. */
  uint32_t n_cells;
  /** Total number of cells. */
  uint64_t total_cells;
  /** Box side length. */
  sif_real box_length;
  /** Cell side length. */
  sif_real cell_length;

  /** Internal storage of x, y, z. */
  sif_real* _position_block;
  /** Internal storage of vx, vy, vz. */
  sif_real* _velocity_block;

  /** Positions, in cell order. */
  sif_real* x;
  sif_real* y;
  sif_real* z;

  /** Velocities, in cell order; NULL if absent. */
  sif_real* vx;
  sif_real* vy;
  sif_real* vz;

  /** Weights, in cell order; NULL if absent. */
  sif_real* weights;
  /** Sum of the weights, or the particle count if unweighted. */
  double total_weight;
  /** Weight of each cell; NULL if unweighted. */
  sif_real* cell_weights;
  /** Index of each particle in the source field; NULL with
   * #SIF_MESH_DROP_INDICES. */
  uint64_t* original_indices;

  uint64_t n_particles;
  /** Start of each cell's particles, total_cells + 1 entries: cell c holds
   * [cell_offsets[c], cell_offsets[c + 1]). */
  uint64_t* cell_offsets;
} sif_chain_mesh_t;

/**
 * @brief Builds a chain mesh of a field.
 *
 * @param n_cells Cells per side, positive
 * @param box_length Box side length, positive
 * @param field Field, Cartesian, positions in [0, box_length); not modified
 * @param opt #SIF_MESH_DROP_INDICES or #SIF_DEFAULT
 *
 * @return Chain mesh, released with sif_chain_mesh_free, or NULL on invalid
 * input or failure.
 */
SIF_NODISCARD sif_chain_mesh_t* sif_chain_mesh_alloc(uint32_t n_cells,
  sif_real box_length, const sif_field_t* field, sif_option opt);

/**
 * @brief Builds a chain mesh of a field, moving its storage into the mesh.
 *
 * @param n_cells Cells per side, positive
 * @param box_length Box side length, positive
 * @param field Field, emptied (still to be freed by the caller); unchanged
 * only if refused before the move
 * @param opt As sif_chain_mesh_alloc
 *
 * @return Chain mesh, released with sif_chain_mesh_free, or NULL on invalid
 * input or failure.
 */
SIF_NODISCARD sif_chain_mesh_t* sif_chain_mesh_alloc_consume(
  uint32_t n_cells, sif_real box_length, sif_field_t* field, sif_option opt);

/**
 * @brief Releases a chain mesh. Accepts NULL.
 */
void sif_chain_mesh_free(sif_chain_mesh_t* mesh);

/**
 * @brief Index of the particle nearest a point, open boundaries.
 *
 * @param mesh Chain mesh with original_indices
 * @param px Point, x, in [0, box_length)
 * @param py Point, y
 * @param pz Point, z
 *
 * @return Index in the source field, or UINT64_MAX on invalid input.
 */
uint64_t sif_chain_mesh_find_nearest_open(
  const sif_chain_mesh_t* mesh, sif_real px, sif_real py, sif_real pz);

/**
 * @brief Index of the particle nearest a point, periodic boundaries.
 *
 * @param mesh Chain mesh with original_indices
 * @param px Point, x, in [0, box_length)
 * @param py Point, y
 * @param pz Point, z
 *
 * @return Index in the source field, or UINT64_MAX on invalid input.
 */
uint64_t sif_chain_mesh_find_nearest_pbc(
  const sif_chain_mesh_t* mesh, sif_real px, sif_real py, sif_real pz);

#endif /* SIF_STRUCTURES_CHAIN_MESH_H */
