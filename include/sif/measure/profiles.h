/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file profiles.h
 * @brief Stacked radial density and velocity profiles of voids.
 */

#ifndef SIF_MEASURE_PROFILES_H
#define SIF_MEASURE_PROFILES_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"

/**
 * @brief Stacked radial density profiles, one row per void.
 */
typedef struct {
  uint64_t n_voids;
  uint32_t n_bins;
  /** Outer edge of the profile, in units of each void's own radius. */
  sif_real ext;
  /** True if bins hold shell contrasts, false if enclosed contrasts. */
  bool differential;
  /** n_bins + 1 bin edges, shared by every row. */
  sif_real* r_edges;
  /** n_voids * n_bins values, row-major. */
  sif_real* profiles;
} sif_density_profiles_t;

/**
 * @brief Radius of a density bin, in units of the void radius.
 *
 * @param profs Profile set
 * @param bin Bin index, in [0, n_bins)
 *
 * @return Bin centre for differential profiles, outer edge for cumulative.
 */
static inline sif_real sif_density_profiles_bin_radius(
  const sif_density_profiles_t* profs, uint32_t bin) {
  SIF_ASSERT(bin < profs->n_bins);

  return profs->differential
           ? (profs->r_edges[bin] + profs->r_edges[bin + 1]) * (sif_real)0.5
           : profs->r_edges[bin + 1];
}

/**
 * @brief Stacked radial velocity profiles, one row per void.
 */
typedef struct {
  uint64_t n_voids;
  uint32_t n_bins;
  /** Outer edge of the profile, in units of each void's own radius. */
  sif_real ext;
  /** n_bins + 1 bin edges, shared by every row. */
  sif_real* r_edges;
  /** n_voids * n_bins values, row-major. */
  sif_real* v_rad;
} sif_velocity_profiles_t;

/**
 * @brief Releases a density profile set. Accepts NULL.
 */
void sif_density_profiles_free(sif_density_profiles_t* profs);

/**
 * @brief Releases a velocity profile set. Accepts NULL.
 */
void sif_velocity_profiles_free(sif_velocity_profiles_t* profs);

/**
 * @brief One void's density profile.
 *
 * @param profs Profile set
 * @param void_idx Void index in the catalogue
 *
 * @return Borrowed pointer to n_bins values.
 */
static inline const sif_real* sif_density_profiles_get(
  const sif_density_profiles_t* profs, uint64_t void_idx) {
  SIF_ASSERT(void_idx < profs->n_voids);
  return &profs->profiles[void_idx * profs->n_bins];
}

/**
 * @brief One void's radial velocity profile.
 *
 * @param profs Profile set
 * @param void_idx Void index in the catalogue
 *
 * @return Borrowed pointer to n_bins values.
 */
static inline const sif_real* sif_velocity_profiles_get(
  const sif_velocity_profiles_t* profs, uint64_t void_idx) {
  SIF_ASSERT(void_idx < profs->n_voids);
  return &profs->v_rad[void_idx * profs->n_bins];
}

/**
 * @brief Default outer edge of a profile, in units of the void radius.
 */
#define SIF_PROFILES_DEFAULT_EXT ((sif_real)5.0)

/**
 * @brief Stacked radial profiles of the voids of a catalogue.
 *
 * @param cat Voids
 * @param mesh Chain mesh of all the tracers
 * @param ext Outer edge, in units of the void radius; 0 or less for
 * #SIF_PROFILES_DEFAULT_EXT
 * @param n_bins Radial bins per profile, at least 1
 * @param opt SIF_PBC_PERIODIC or SIF_PBC_OPEN, SIF_PROFILES_CUMULATIVE or
 * SIF_PROFILES_DIFFERENTIAL, SIF_PROFILES_VELOCITY_NUMBER or
 * SIF_PROFILES_VELOCITY_WEIGHTED
 * @param[in,out] out_dens Density profiles, allocated if it points to NULL;
 * NULL to skip
 * @param[in,out] out_vel Velocity profiles, as out_dens; needs a mesh with
 * velocities
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation. On failure both outputs are NULL.
 */
SIF_NODISCARD int sif_profiles(const sif_catalogue_t* cat,
  const sif_chain_mesh_t* mesh, sif_real ext, uint32_t n_bins, sif_option opt,
  sif_density_profiles_t** out_dens, sif_velocity_profiles_t** out_vel);

/** @brief Tracers per mesh cell of sif_profiles_suggest_mesh_cells. */
#define SIF_PROFILES_MESH_PARTICLES_PER_CELL 36.0

/** @brief Largest mesh resolution sif_profiles_suggest_mesh_cells returns. */
#define SIF_PROFILES_MESH_MAX_CELLS 256u

/**
 * @brief Chain-mesh resolution for sif_profiles.
 *
 * @param n_particles Number of tracers
 *
 * @return Cells per side, at least 1.
 */
static inline uint32_t sif_profiles_suggest_mesh_cells(uint64_t n_particles) {
  if (n_particles == 0)
    return 1;

  const double n =
    cbrt((double)n_particles / SIF_PROFILES_MESH_PARTICLES_PER_CELL);

  if (n >= (double)SIF_PROFILES_MESH_MAX_CELLS)
    return SIF_PROFILES_MESH_MAX_CELLS;
  if (n >= 1.0)
    return (uint32_t)n;

  return 1;
}

#endif /* SIF_MEASURE_PROFILES_H */
