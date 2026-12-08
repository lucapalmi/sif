/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file field.h
 * @brief Particle field: positions, velocities and weights, in structure-of-
 * arrays layout. A field owns all its buffers.
 */

#ifndef SIF_STRUCTURES_FIELD_H
#define SIF_STRUCTURES_FIELD_H

#include "sif/core/macros.h"
#include "sif/model/cosmology.h"
#include <stdint.h>

/**
 * @defgroup field_state Field state flags
 * @brief Bits of sif_field_t::state_flags.
 * @{
 */
/** Arrays are physically ordered along the Morton curve. */
#define SIF_FIELD_STATE_MORTON_SORTED (1u << 0)
/** The cached bounds match the positions. */
#define SIF_FIELD_STATE_BOUNDS_VALID (1u << 1)
/** @} */

/** @brief Bits per axis of the 3D Morton code. */
#define SIF_MORTON_BITS 21

/**
 * @brief Quantises a coordinate onto the Morton grid of the bounding cube.
 *
 * @param p Coordinate
 * @param origin Low corner of the bounding cube
 * @param inv_side 1 / side of the bounding cube
 *
 * @return Quantised coordinate, clamped to the cube.
 */
static inline uint32_t sif_field_quantise(
  sif_real p, sif_real origin, sif_real inv_side) {

  const sif_real t = (p - origin) * inv_side;
  const int32_t q_max = (int32_t)((1u << SIF_MORTON_BITS) - 1u);

  int32_t q = (int32_t)(t * (sif_real)(1u << SIF_MORTON_BITS));
  return (uint32_t)((q < 0) ? 0 : ((q > q_max) ? q_max : q));
}

/**
 * @brief Particle field. Arrays not reserved or assigned are NULL.
 */
typedef struct {
  /** Internal storage of x, y, z. */
  sif_real* _position_block;
  /** Internal storage of vx, vy, vz. */
  sif_real* _velocity_block;

  /** Positions. */
  sif_real* x;
  sif_real* y;
  sif_real* z;

  /** Velocities. */
  sif_real* vx;
  sif_real* vy;
  sif_real* vz;

  /** Weights; NULL for unit weights. */
  sif_real* weights;
  /** Index of each particle before the Morton sort; NULL if unsorted. */
  uint64_t* original_indices;

  /** Lower corner of the bounding box. */
  sif_real min_p[3];
  /** Upper corner of the bounding box. */
  sif_real max_p[3];
  /** Centre of the bounding cube. */
  sif_real centre[3];
  /** Half-side of the bounding cube. */
  sif_real half_span;

  /** SIF_FIELD_STATE_* flags. */
  uint32_t state_flags;
  uint64_t n_particles;

  /** Coordinate system of the positions. */
  sif_coordinates_t units;
} sif_field_t;

/**
 * @brief Allocates a field with no arrays.
 *
 * @param n_particles Number of particles
 *
 * @return Field, released with sif_field_free, or NULL on failure.
 */
SIF_NODISCARD sif_field_t* sif_field_alloc(uint64_t n_particles);

/**
 * @brief Padded length of each array of an x/y/z block.
 *
 * @param n_particles Number of particles
 */
SIF_PURE_FUNCTION uint64_t sif_field_padded_n(uint64_t n_particles);

/**
 * @brief Releases a field and its arrays. Accepts NULL.
 */
void sif_field_free(sif_field_t* field);

/**
 * @brief Allocates the position arrays, unfilled; no-op if present.
 *
 * @param field Field
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
SIF_NODISCARD int sif_field_reserve_positions(sif_field_t* field);

/**
 * @brief Allocates the velocity arrays, unfilled; no-op if present.
 *
 * @param field Field
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
SIF_NODISCARD int sif_field_reserve_velocities(sif_field_t* field);

/**
 * @brief Allocates the weight array, unfilled; no-op if present.
 *
 * @param field Field
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
SIF_NODISCARD int sif_field_reserve_weights(sif_field_t* field);

/**
 * @brief Copies positions into a field.
 *
 * @param field Field
 * @param x x positions
 * @param y y positions
 * @param z z positions
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
SIF_NODISCARD int sif_field_assign_positions(
  sif_field_t* field, const sif_real* x, const sif_real* y, const sif_real* z);

/**
 * @brief Copies velocities into a field.
 *
 * @param field Field
 * @param vx x velocities, in the original particle order
 * @param vy y velocities
 * @param vz z velocities
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
SIF_NODISCARD int sif_field_assign_velocities(sif_field_t* field, const sif_real* vx,
  const sif_real* vy, const sif_real* vz);

/**
 * @brief Copies weights into a field.
 *
 * @param field Field
 * @param weights Weights, in the original particle order
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
SIF_NODISCARD int sif_field_assign_weights(sif_field_t* field, const sif_real* weights);

/**
 * @brief Wraps the positions into [0, box_length).
 *
 * @param field Field
 * @param box_length Side length of the periodic box
 * @param[out] n_boundary Coordinates equal to box_length; NULL to skip
 * @param[out] n_wrapped Coordinates outside the box; NULL to skip
 * @param[out] n_nonfinite Non-finite coordinates, left as they are; NULL to
 * skip
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_field_wrap_periodic(sif_field_t* field,
  sif_real box_length, uint64_t* n_boundary, uint64_t* n_wrapped,
  uint64_t* n_nonfinite);

/**
 * @brief Shifts all positions.
 *
 * @param field Field
 * @param offset Shift in x, y, z
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_field_translate(sif_field_t* field, const sif_real offset[3]);

/**
 * @brief Recomputes the bounding box.
 *
 * @param field Field, Cartesian, with finite positions
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_field_refresh_bounds(sif_field_t* field);

/**
 * @brief Computes the bounding box if not valid.
 *
 * @param field Field
 *
 * @return SIF_OK, or an error code.
 */
SIF_NODISCARD int sif_field_require_bounds(sif_field_t* field);

/**
 * @brief Sorts the particles along a Morton curve, recording the permutation
 * in original_indices.
 *
 * @param field Field, Cartesian, with finite positions
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation; the field is unchanged on failure.
 */
SIF_NODISCARD int sif_field_sort_morton(sif_field_t* field);

/**
 * @brief Morton-sorts the field if not sorted.
 *
 * @param field Field
 *
 * @return SIF_OK, or an error code.
 */
SIF_NODISCARD int sif_field_require_morton(sif_field_t* field);

/**
 * @brief Converts sky coordinates to comoving Cartesian positions in Mpc/h,
 * observer at the origin.
 *
 * @param field Field in #SIF_COORDINATES_SKY: ra, dec in degrees, redshift
 * @param cosmo Cosmology
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE if the
 * cosmology has no expansion history to the largest redshift, SIF_ERR_ALLOC
 * on a failed allocation; the field is unchanged on failure.
 */
SIF_NODISCARD int sif_field_convert_sky_coordinates(
  sif_field_t* field, const sif_cosmology_t* cosmo);

#endif /* SIF_STRUCTURES_FIELD_H */
