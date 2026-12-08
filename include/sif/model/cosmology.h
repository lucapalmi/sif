/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file cosmology.h
 * @brief Background cosmology and comoving distances, in Mpc/h.
 */

#ifndef SIF_MODEL_COSMOLOGY_H
#define SIF_MODEL_COSMOLOGY_H

#include "sif/core/macros.h"

/**
 * @brief Coordinate system of a set of positions.
 */
typedef enum {
  /** Cartesian x, y, z, in the units of the box. */
  SIF_COORDINATES_CARTESIAN = 0,
  /** Right ascension and declination in degrees (x, y), redshift (z). */
  SIF_COORDINATES_SKY
} sif_coordinates_t;

/** @brief Hubble distance c / H0, in Mpc/h. */
#define SIF_HUBBLE_DISTANCE 2997.92458

/**
 * @brief w0waCDM background; densities today, in units of the critical
 * density. Curvature is 1 minus their sum.
 */
typedef struct {
  /** Matter density. */
  double omega_m;
  /** Dark-energy density. */
  double omega_de;
  /** Radiation density. */
  double omega_r;
  /** Dark-energy equation of state today. */
  double w0;
  /** Its evolution, w(a) = w0 + wa (1 - a). */
  double wa;
} sif_cosmology_t;

/**
 * @brief Pointer to a flat LambdaCDM cosmology with matter density @p om.
 *
 * @warning A compound literal: valid only within the enclosing block.
 */
#define SIF_COSMOLOGY_FLAT_LCDM(om)                                            \
  (&(sif_cosmology_t){.omega_m = (om),                                         \
    .omega_de = 1.0 - (om),                                                    \
    .omega_r = 0.0,                                                            \
    .w0 = -1.0,                                                                \
    .wa = 0.0})

/**
 * @brief Line-of-sight comoving distance to redshift @p z.
 *
 * @param cosmo Cosmology
 * @param z Redshift, at least 0
 * @param[out] distance Comoving distance, in Mpc/h
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE if E(z)^2
 * is not positive on [0, z].
 */
SIF_NODISCARD int sif_cosmology_comoving_distance(
  const sif_cosmology_t* cosmo, double z, double* distance);

#endif /* SIF_MODEL_COSMOLOGY_H */
