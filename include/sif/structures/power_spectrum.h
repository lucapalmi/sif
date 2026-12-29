/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file power_spectrum.h
 * @brief A tabulated power spectrum, computed at one or more redshifts or
 * measured at one, with the metadata that says what it is: units, kind, the
 * code that computed it and the parameters it was computed with.
 */

#ifndef SIF_STRUCTURES_POWER_SPECTRUM_H
#define SIF_STRUCTURES_POWER_SPECTRUM_H

#include <stddef.h>
#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/core/meta.h"

/** @brief Units of k and P(k). */
typedef enum {
  /** Not known: only as a reader's argument, never in a power spectrum. */
  SIF_PK_UNITS_UNKNOWN = 0,
  /** k in h/Mpc, P in (Mpc/h)^3. */
  SIF_PK_UNITS_H,
  /** k in 1/Mpc, P in Mpc^3. */
  SIF_PK_UNITS_PHYSICAL
} sif_pk_units_t;

/**
 * @brief Power spectrum. Released with sif_power_spectrum_free.
 */
typedef struct {
  /** Wavenumbers, n_k, positive and ascending. */
  uint32_t n_k;
  sif_real* k;

  /** Redshifts, n_z. */
  uint32_t n_z;
  sif_real* z;

  /** P(k), n_z * n_k: pk[iz * n_k + ik]. */
  sif_real* pk;

  /** Number of modes averaged in each bin of k, n_k, with k and -k both
   * counted; NULL if not measured. */
  uint64_t* n_modes;
  /** Poisson shot noise in each bin of k, n_k, not subtracted from #pk; NULL
   * if not measured or unknown. */
  sif_real* shot_noise;

  sif_pk_units_t units;

  /** What the spectrum is ("matter_linear", ...), owned; NULL if unknown. */
  char* kind;
  /** Which matter it is of ("cb", "m"), owned; NULL if unknown. */
  char* species;
  /** The code that computed it, owned; NULL if unknown. */
  char* backend;
  /** Its version, owned; NULL if unknown. */
  char* backend_version;

  /** Internal storage of the parameters. */
  sif_meta_t _params;
} sif_power_spectrum_t;

/**
 * @brief Allocates a power spectrum, its values zero and its metadata unknown.
 *
 * @param n_k Number of wavenumbers, at least 2
 * @param n_z Number of redshifts, at least 1
 * @param units SIF_PK_UNITS_H or SIF_PK_UNITS_PHYSICAL
 *
 * @return Power spectrum, released with sif_power_spectrum_free, or NULL on
 * invalid input or a failed allocation.
 */
SIF_NODISCARD sif_power_spectrum_t* sif_power_spectrum_alloc(
  uint32_t n_k, uint32_t n_z, sif_pk_units_t units);

/**
 * @brief Releases a power spectrum. Accepts NULL.
 */
void sif_power_spectrum_free(sif_power_spectrum_t* ps);

/**
 * @brief Copies k, P(k) and the redshifts into a power spectrum, checked as
 * by sif_power_spectrum_check(). Refused values leave it as it was.
 *
 * @param ps Power spectrum
 * @param k Wavenumbers, n_k, positive and ascending, in the units of @p ps
 * @param pk P(k), n_z * n_k: pk[iz * n_k + ik]
 * @param z Redshifts, n_z, above -1
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_power_spectrum_assign(sif_power_spectrum_t* ps,
  const sif_real* k, const sif_real* pk, const sif_real* z);

/**
 * @brief Sets what the spectrum is and where it came from. Each string is
 * copied; NULL leaves that field unknown.
 *
 * @param ps Power spectrum
 * @param kind Kind ("matter_linear", ...)
 * @param species Species ("cb", "m")
 * @param backend Code that computed it
 * @param backend_version Its version
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_power_spectrum_set_origin(sif_power_spectrum_t* ps, const char* kind,
  const char* species, const char* backend, const char* backend_version);

/**
 * @brief Checks the values: k positive and ascending, z above -1, P finite;
 * modes and shot noise only at one redshift, positive and non-negative.
 *
 * @param ps Power spectrum
 *
 * @return SIF_OK, or SIF_ERR_INVALID (logged).
 */
int sif_power_spectrum_check(const sif_power_spectrum_t* ps);

/**
 * @brief Copies a power spectrum, metadata and parameters included.
 *
 * @param ps Power spectrum
 *
 * @return Copy, released with sif_power_spectrum_free, or NULL on a failed
 * allocation.
 */
SIF_NODISCARD sif_power_spectrum_t* sif_power_spectrum_copy(
  const sif_power_spectrum_t* ps);

/**
 * @brief Converts k and P to other units, in place, with the parameter "h".
 *
 * @param ps Power spectrum
 * @param units SIF_PK_UNITS_H or SIF_PK_UNITS_PHYSICAL
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input or without a positive
 * real "h".
 */
int sif_power_spectrum_convert_units(
  sif_power_spectrum_t* ps, sif_pk_units_t units);

/**
 * @defgroup pk_params Parameters
 * @brief Named values the spectrum was computed with, kept by every writer
 * and reader. Names are identifiers of at most 64 characters,
 * case-insensitive. Densities carry their kind in the name: frac_omega_b for
 * Omega_b, phys_omega_b for Omega_b h^2; a bare omega_* is refused.
 * @{
 */

/**
 * @brief Sets an integer parameter.
 *
 * @param ps Power spectrum
 * @param name Name
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_power_spectrum_param_int_set(
  sif_power_spectrum_t* ps, const char* name, int64_t value);

/**
 * @brief Sets a real parameter, finite.
 *
 * @param ps Power spectrum
 * @param name Name
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_power_spectrum_param_real_set(
  sif_power_spectrum_t* ps, const char* name, double value);

/**
 * @brief Sets a string parameter, without newlines or double quotes.
 *
 * @param ps Power spectrum
 * @param name Name
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_power_spectrum_param_string_set(
  sif_power_spectrum_t* ps, const char* name, const char* value);

/**
 * @brief Type of a parameter, or #SIF_META_MISSING.
 *
 * @param ps Power spectrum
 * @param name Name
 */
sif_meta_kind_t sif_power_spectrum_param_kind(
  const sif_power_spectrum_t* ps, const char* name);

/**
 * @brief Integer parameter; 0 if missing or of another type.
 *
 * @param ps Power spectrum
 * @param name Name
 */
int64_t sif_power_spectrum_param_int_get(
  const sif_power_spectrum_t* ps, const char* name);

/**
 * @brief Integer or real parameter; 0 if missing or a string.
 *
 * @param ps Power spectrum
 * @param name Name
 */
double sif_power_spectrum_param_real_get(
  const sif_power_spectrum_t* ps, const char* name);

/**
 * @brief String parameter, owned by the power spectrum; NULL if missing or
 * of another type.
 *
 * @param ps Power spectrum
 * @param name Name
 */
const char* sif_power_spectrum_param_string_get(
  const sif_power_spectrum_t* ps, const char* name);

/**
 * @brief Number of parameters.
 *
 * @param ps Power spectrum
 */
uint32_t sif_power_spectrum_param_count(const sif_power_spectrum_t* ps);

/**
 * @brief Name of a parameter, in insertion order, owned by the power
 * spectrum; NULL past the end.
 *
 * @param ps Power spectrum
 * @param index Parameter index
 */
const char* sif_power_spectrum_param_name(
  const sif_power_spectrum_t* ps, uint32_t index);

/** @} */

/**
 * @brief P(k) at one redshift.
 *
 * @param ps Power spectrum
 * @param iz Redshift index, below n_z (not checked)
 */
static inline const sif_real* sif_power_spectrum_at(
  const sif_power_spectrum_t* ps, uint32_t iz) {
  SIF_ASSERT(iz < ps->n_z);
  return ps->pk + (size_t)iz * ps->n_k;
}

#endif /* SIF_STRUCTURES_POWER_SPECTRUM_H */
