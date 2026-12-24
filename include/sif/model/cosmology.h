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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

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
 * @brief w0waCDM cosmology; densities today, in units of the critical
 * density. Dark energy is 1 minus their sum.
 */
typedef struct {
  /** Matter density, neutrinos included. */
  double Omega_m;
  /** Curvature density; 0 for a flat cosmology. */
  double Omega_k;
  /** Radiation density. */
  double Omega_r;
  /** Dark-energy equation of state today. */
  double w0;
  /** Its evolution, w(a) = w0 + wa (1 - a). */
  double wa;
  /** H0 / (100 km/s/Mpc), or 0 if not given; no distance needs it. */
  double h;
} sif_cosmology_t;

/**
 * @brief Pointer to a flat LambdaCDM cosmology with matter density @p om and
 * no h.
 *
 * @warning A compound literal: valid only within the enclosing block.
 */
#define SIF_COSMOLOGY_FLAT_LCDM(om)                                            \
  (&(sif_cosmology_t){.Omega_m = (om),                                         \
    .Omega_k = 0.0,                                                            \
    .Omega_r = 0.0,                                                            \
    .w0 = -1.0,                                                                \
    .wa = 0.0,                                                                 \
    .h = 0.0})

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

/**
 * @brief Expansion rates E(z) = H(z) / H0.
 *
 * @param cosmo Cosmology
 * @param z Redshifts, > -1
 * @param n Number of redshifts
 * @param[out] e E at each redshift
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE if E(z)^2
 * is not positive at one of them.
 */
SIF_NODISCARD int sif_cosmology_expansion_rate(
  const sif_cosmology_t* cosmo, const double* z, uint32_t n, double* e);

/**
 * @brief Hubble rates H(z), in km/s/Mpc.
 *
 * @param cosmo Cosmology, with h
 * @param z Redshifts, > -1
 * @param n Number of redshifts
 * @param[out] rate H at each redshift
 *
 * @return As sif_cosmology_expansion_rate().
 */
SIF_NODISCARD int sif_cosmology_hubble_rate(
  const sif_cosmology_t* cosmo, const double* z, uint32_t n, double* rate);

/**
 * @brief Matter densities Omega_m(z), in units of the critical density at z.
 *
 * @param cosmo Cosmology
 * @param z Redshifts, > -1
 * @param n Number of redshifts
 * @param[out] omega_m Omega_m at each redshift
 *
 * @return As sif_cosmology_expansion_rate().
 */
SIF_NODISCARD int sif_cosmology_Omega_m(
  const sif_cosmology_t* cosmo, const double* z, uint32_t n, double* omega_m);

/**
 * @brief Linear growth factors D(z) of matter.
 *
 * @param cosmo Cosmology, with Omega_m > 0 and w0 + wa < 0
 * @param z Redshifts, > -1
 * @param n Number of redshifts
 * @param normalised true: D(0) = 1; false: D = 1 / (1 + z) in matter
 * domination
 * @param[out] d D at each redshift
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE if E(z)^2
 * is not positive before the last epoch, SIF_ERR_ALLOC.
 */
SIF_NODISCARD int sif_cosmology_growth_factor(const sif_cosmology_t* cosmo,
  const double* z, uint32_t n, bool normalised, double* d);

/**
 * @brief Linear growth rates f(z) = dln D / dln a of matter.
 *
 * @param cosmo Cosmology, with Omega_m > 0 and w0 + wa < 0
 * @param z Redshifts, > -1
 * @param n Number of redshifts
 * @param[out] f f at each redshift
 *
 * @return As sif_cosmology_growth_factor().
 */
SIF_NODISCARD int sif_cosmology_growth_rate(
  const sif_cosmology_t* cosmo, const double* z, uint32_t n, double* f);

/**
 * @defgroup cosmology_params Named cosmological parameters
 * @brief Back pysif and sif-exodus. Not part of the API.
 * @{
 */

/** Densities a cosmology can name, as Omega_* or omega_* = Omega_* h^2. */
typedef enum {
  SIF__DENSITY_M = 0,
  SIF__DENSITY_B,
  SIF__DENSITY_CDM,
  SIF__DENSITY_K,
  SIF__DENSITY_R,
  SIF__N_DENSITIES
} sif__density_t;

/** A parameter as given. */
typedef struct {
  const char* name;
  /** Ignored for text. */
  double value;
  bool is_text;
} sif__cosmology_param_t;

/** What a set of parameters means. */
typedef struct {
  sif_cosmology_t background;
  /** Densities given or derived, in both forms; physical needs h. */
  double fraction[SIF__N_DENSITIES];
  double physical[SIF__N_DENSITIES];
  bool known[SIF__N_DENSITIES];
  /** Sum of the neutrino masses, in eV. */
  double m_nu;
} sif__cosmology_resolved_t;

/**
 * @brief The cosmology of @p n named parameters. Logs nothing.
 *
 * @param need_matter Refuse a cosmology without a matter density; otherwise
 * Omega_m is then 0, and not known
 * @param why Set to the reason of a failure
 *
 * @return SIF_OK, or SIF_ERR_INVALID.
 */
SIF_NODISCARD int sif__cosmology_resolve(const sif__cosmology_param_t* params,
  uint32_t n, bool need_matter, sif__cosmology_resolved_t* out, char* why,
  size_t why_size);

/** @brief Whether @p name is a cosmological parameter. */
bool sif__cosmology_is_param(const char* name);

/** @} */

#endif /* SIF_MODEL_COSMOLOGY_H */
