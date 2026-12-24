/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file size_function.h
 * @brief Model void size functions and the spherical-evolution mapping.
 */

#ifndef SIF_MODEL_SIZE_FUNCTION_H
#define SIF_MODEL_SIZE_FUNCTION_H

#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/model/cosmology.h"
#include "sif/model/variance_kernel.h"
#include "sif/structures/size_function.h"

/* Constant of the Bernardeau (1994) spherical-expansion fit. */
#define SIF_SPHERICAL_EXPANSION_C 1.594

/**
 * @brief Non-linear density contrast of a void from its linear one.
 *
 * @param delta_linear Linear density contrast, negative
 * @param cosmo Cosmology, of Omega_m > 0 and w0 + wa < 0; read only under
 * SIF_SPHERICAL_EXACT, and may be NULL otherwise
 * @param z Redshift of the voids, above -1; read only under
 * SIF_SPHERICAL_EXACT
 * @param opt SIF_SPHERICAL_B94 (default), SIF_SPHERICAL_EDS or
 * SIF_SPHERICAL_EXACT
 *
 * @return Non-linear contrast in (-1, 0), or 0 on invalid input.
 */
sif_real sif_spherical_map_nonlinear(sif_real delta_linear,
  const sif_cosmology_t* cosmo, double z, sif_option opt);

/**
 * @brief Linear density contrast of a void from its non-linear one.
 *
 * @param delta_nonlinear Non-linear density contrast, in (-1, 0)
 * @param cosmo As sif_spherical_map_nonlinear
 * @param z As sif_spherical_map_nonlinear
 * @param opt SIF_SPHERICAL_B94 (default), SIF_SPHERICAL_EDS or
 * SIF_SPHERICAL_EXACT
 *
 * @return Linear contrast, negative, or 0 on invalid input.
 */
sif_real sif_spherical_map_linear(sif_real delta_nonlinear,
  const sif_cosmology_t* cosmo, double z, sif_option opt);

/**
 * @brief Monte Carlo settings of the multiplicity function. Required with
 * SIF_VSF_MULT_MONTECARLO, ignored otherwise.
 */
typedef struct {
  /* Number of walks, positive. */
  uint64_t n_paths;
  /* Random seed. */
  uint64_t seed;
} sif_vsf_montecarlo_t;

/**
 * @brief Sheth & van de Weygaert void size function.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Linear power spectrum at k
 * @param n_points Length of k and pk, at least 2 (4 with
 * SIF_VSF_MULT_EMULATOR)
 * @param radii Eulerian void radii, positive, strictly increasing
 * @param n_radii Number of radii
 * @param delta_nl Non-linear void threshold, in (-1, 0)
 * @param delta_c Collapse barrier, positive
 * @param cosmo As sif_spherical_map_nonlinear
 * @param z As sif_spherical_map_nonlinear
 * @param mc Monte Carlo settings; read only under SIF_VSF_MULT_MONTECARLO
 * @param opt SIF_VSF_MULT_ANALYTIC (default), SIF_VSF_MULT_MONTECARLO or
 * SIF_VSF_MULT_EMULATOR, combined with SIF_VSF_BIN_LN (default) or
 * SIF_VSF_BIN_LINEAR and SIF_SPHERICAL_B94 (default), SIF_SPHERICAL_EDS or
 * SIF_SPHERICAL_EXACT
 *
 * @return Size function with n_bins = n_radii, released with
 * sif_size_function_free, or NULL on invalid input.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_svdw(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta_nl, sif_real delta_c,
  const sif_cosmology_t* cosmo, double z, const sif_vsf_montecarlo_t* mc,
  sif_option opt);

/**
 * @brief Sheth & van de Weygaert void size function from a prebuilt walk.
 *
 * @param walk Walk from sif_walk_pk, top-hat window; not modified
 * @param radii Eulerian void radii, positive, strictly increasing
 * @param n_radii Number of radii
 * @param delta_nl Non-linear void threshold, in (-1, 0)
 * @param delta_c Collapse barrier, positive
 * @param cosmo As sif_spherical_map_nonlinear
 * @param z As sif_spherical_map_nonlinear
 * @param mc As sif_size_function_svdw
 * @param opt As sif_size_function_svdw
 *
 * @return As sif_size_function_svdw.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_svdw_walk(
  const sif_walk_t* walk, const sif_real* radii, uint32_t n_radii,
  sif_real delta_nl, sif_real delta_c, const sif_cosmology_t* cosmo, double z,
  const sif_vsf_montecarlo_t* mc, sif_option opt);

/**
 * @brief Volume-conserving (Vdn) void size function.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Linear power spectrum at k
 * @param n_points Length of k and pk, at least 2 (4 with
 * SIF_VSF_MULT_EMULATOR)
 * @param radii Eulerian void radii, positive, strictly increasing
 * @param n_radii Number of radii
 * @param delta_nl Non-linear void threshold, in (-1, 0)
 * @param delta_c Collapse barrier, positive
 * @param cosmo As sif_spherical_map_nonlinear
 * @param z As sif_spherical_map_nonlinear
 * @param mc Monte Carlo settings; read only under SIF_VSF_MULT_MONTECARLO
 * @param opt As sif_size_function_svdw
 *
 * @return As sif_size_function_svdw.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_vdn(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta_nl, sif_real delta_c,
  const sif_cosmology_t* cosmo, double z, const sif_vsf_montecarlo_t* mc,
  sif_option opt);

/**
 * @brief Volume-conserving (Vdn) void size function from a prebuilt walk.
 *
 * @param walk Walk from sif_walk_pk, top-hat window; not modified
 * @param radii Eulerian void radii, positive, strictly increasing
 * @param n_radii Number of radii
 * @param delta_nl Non-linear void threshold, in (-1, 0)
 * @param delta_c Collapse barrier, positive
 * @param cosmo As sif_spherical_map_nonlinear
 * @param z As sif_spherical_map_nonlinear
 * @param mc As sif_size_function_svdw
 * @param opt As sif_size_function_svdw
 *
 * @return As sif_size_function_svdw.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_vdn_walk(
  const sif_walk_t* walk, const sif_real* radii, uint32_t n_radii,
  sif_real delta_nl, sif_real delta_c, const sif_cosmology_t* cosmo, double z,
  const sif_vsf_montecarlo_t* mc, sif_option opt);

/**
 * @brief EVM void size function.
 *
 * @param k Wavenumbers, positive, strictly increasing, at least 4
 * @param pk Linear power spectrum at k, at the epoch of the voids
 * @param n_points Length of k and pk
 * @param radii Eulerian void radii, positive, strictly increasing
 * @param n_radii Number of radii
 * @param delta_nl Non-linear void threshold, in (-1, 0)
 * @param cosmo Cosmology, with h; the rest as sif_spherical_map_nonlinear
 * @param z As sif_spherical_map_nonlinear
 * @param mc Monte Carlo settings; read only under SIF_VSF_MULT_MONTECARLO
 * @param opt SIF_VSF_MULT_EMULATOR (default) or SIF_VSF_MULT_MONTECARLO,
 * combined with SIF_VSF_BIN_LN (default) or SIF_VSF_BIN_LINEAR and
 * SIF_SPHERICAL_B94 (default), SIF_SPHERICAL_EDS or SIF_SPHERICAL_EXACT
 *
 * @return Size function with n_bins = n_radii, released with
 * sif_size_function_free, or NULL on invalid input.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_evm(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta_nl, const sif_cosmology_t* cosmo, double z,
  const sif_vsf_montecarlo_t* mc, sif_option opt);

/**
 * @brief EVM void size function from a prebuilt walk.
 *
 * @param walk Walk from sif_walk_pk, top-hat window; not modified
 * @param radii Eulerian void radii, positive, strictly increasing
 * @param n_radii Number of radii
 * @param delta_nl Non-linear void threshold, in (-1, 0)
 * @param cosmo Cosmology, with h; the rest as sif_spherical_map_nonlinear
 * @param z As sif_spherical_map_nonlinear
 * @param mc As sif_size_function_evm
 * @param opt As sif_size_function_evm
 *
 * @return As sif_size_function_evm.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_evm_walk(
  const sif_walk_t* walk, const sif_real* radii, uint32_t n_radii,
  sif_real delta_nl, const sif_cosmology_t* cosmo, double z,
  const sif_vsf_montecarlo_t* mc, sif_option opt);

#endif /* SIF_MODEL_SIZE_FUNCTION_H */
