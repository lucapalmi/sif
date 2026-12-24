/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/* Backgrounds, and a comoving-distance table, for converting many redshifts at
 * once: the distance and its derivative, c / H(z), on an even grid in z,
 * interpolated with cubic Hermite polynomials. Both values at a node are exact
 * to about machine precision, so the interpolation error is the Hermite one, of
 * order dz^4 -- far below single precision at the spacing used. One integral
 * per node rather than one per tracer. */

#ifndef SIF__MODEL_COSMOLOGY_INTERNAL_H
#define SIF__MODEL_COSMOLOGY_INTERNAL_H

#include "sif/model/cosmology.h"

#include <stdbool.h>
#include <stdint.h>

/* The dark-energy density today, which closes the sum; exactly 0 within
 * round-off of it. */
double sif__cosmology_omega_de(const sif_cosmology_t* cosmo);

/* SIF_OK, or SIF_ERR_INVALID with the reason logged. */
int sif__cosmology_check(const sif_cosmology_t* cosmo);

/* The cosmology as an observer at redshift z > -1 would write it: Omega_m(z)
 * and the others, w(z) and its evolution, h(z). Returns SIF_OK,
 * SIF_ERR_INVALID, or SIF_ERR_RANGE where E(z)^2 is not positive. */
int sif__cosmology_at(
  const sif_cosmology_t* cosmo, double z, sif_cosmology_t* out);

/* What the evolution of a perturbation needs of a background: the densities
 * today, dark energy included. */
typedef struct {
  double m, k, r, de, w0, wa;
} sif__background_t;

sif__background_t sif__background(const sif_cosmology_t* cosmo);

/* Omega_m(a) and q(a) = 2 + dln H / dln a at x = ln a; false where E^2 is not
 * positive. Needs Omega_m > 0. */
bool sif__background_at(
  const sif__background_t* b, double x, double* omega_m, double* q);

typedef struct {
  /** Node spacing in z; node i is at i * dz. */
  double dz;
  /** Nodes, at least 2. */
  uint64_t n;
  /** D_C at each node, in Mpc/h. */
  double* distance;
  /** dD_C/dz = c / H(z) at each node, in Mpc/h. */
  double* slope;
} sif__distance_table_t;

/* Build the table from z = 0 to at least z_max. Returns SIF_OK, or as
 * sif_cosmology_comoving_distance() for the parameters and the range, or
 * SIF_ERR_ALLOC; on failure the table holds nothing to free. */
int sif__distance_table_build(
  const sif_cosmology_t* cosmo, double z_max, sif__distance_table_t* table);

/* D_C(z) for z in [0, z_max] of the table. */
double sif__distance_table_eval(const sif__distance_table_t* table, double z);

/* Build the table from z = 0 out to at least the distance d_max, in Mpc/h:
 * the table sif__distance_table_invert() needs. Returns as
 * sif__distance_table_build(), and SIF_ERR_RANGE for a distance the model
 * never reaches -- one past its horizon, or past z = 10^4. */
int sif__distance_table_build_to(
  const sif_cosmology_t* cosmo, double d_max, sif__distance_table_t* table);

/* The redshift at which D_C = d, for d in [0, the table's last distance]:
 * the inverse of sif__distance_table_eval(), on the same cubic, so that the
 * two are each other's inverse to machine precision. */
double sif__distance_table_invert(const sif__distance_table_t* table, double d);

void sif__distance_table_free(sif__distance_table_t* table);

#endif /* SIF__MODEL_COSMOLOGY_INTERNAL_H */
