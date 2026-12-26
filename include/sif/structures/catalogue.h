/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file catalogue.h
 * @brief Void catalogue: centres and radii, Cartesian or on the sky, with
 * optional footprints and metadata.
 */

#ifndef SIF_STRUCTURES_CATALOGUE_H
#define SIF_STRUCTURES_CATALOGUE_H

#include "sif/core/macros.h"
#include "sif/core/meta.h"
#include "sif/model/cosmology.h"

#include <stdint.h>

/**
 * @brief Void catalogue. The column pointers move when the capacity changes.
 */
typedef struct {
  /** Internal storage of the columns. */
  sif_real* _block;

  /** Centres, x (or right ascension). */
  sif_real* cx;
  /** Centres, y (or declination). */
  sif_real* cy;
  /** Centres, z (or redshift). */
  sif_real* cz;
  /** Radii. */
  sif_real* radii;

  /** Errors of the radii from the shot noise of the tracers; NULL if absent,
   * #SIF_CATALOGUE_RADII_ERROR_UNKNOWN if not measured. */
  sif_real* radii_errors;

  /** Internal storage of the footprint columns. */
  sif_real* _footprint_block;

  /** Fraction of each sphere inside the survey footprint; NULL if absent,
   * #SIF_CATALOGUE_FOOTPRINT_UNKNOWN if not measured. */
  sif_real* footprint;
  /** The same, for the shell between one and two radii. */
  sif_real* footprint_shell;

  /** Coordinate system of the centres. */
  sif_coordinates_t units;

  /** Internal storage of the metadata. */
  sif_meta_t _meta;

  /** Number of voids. */
  uint64_t n_voids;
  /** Allocated entries. */
  uint64_t capacity;
} sif_catalogue_t;

/** @brief Footprint value of a void not measured. */
#define SIF_CATALOGUE_FOOTPRINT_UNKNOWN ((sif_real)(-1.0))

/** @brief Radius error of a void not measured. */
#define SIF_CATALOGUE_RADII_ERROR_UNKNOWN ((sif_real)(-1.0))

/**
 * @brief Allocates an empty catalogue.
 *
 * @param initial_capacity Entries to allocate, at least 1
 *
 * @return Catalogue, released with sif_catalogue_free, or NULL on failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_catalogue_alloc(uint64_t initial_capacity);

/**
 * @brief Releases a catalogue. Accepts NULL.
 */
void sif_catalogue_free(sif_catalogue_t* catalogue);

/**
 * @brief Appends a void.
 *
 * @param catalogue Catalogue
 * @param x Centre, x
 * @param y Centre, y
 * @param z Centre, z
 * @param r Radius
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation (the catalogue is unchanged).
 */
int sif_catalogue_append(
  sif_catalogue_t* catalogue, sif_real x, sif_real y, sif_real z, sif_real r);

/**
 * @brief Releases unused capacity.
 *
 * @param catalogue Catalogue
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation (the catalogue is unchanged).
 */
int sif_catalogue_trim(sif_catalogue_t* catalogue);

/**
 * @brief Copies chosen voids into a new catalogue.
 *
 * The copy has the units, the optional columns the catalogue has and the
 * metadata of the original, and its own memory.
 *
 * @param catalogue Catalogue
 * @param indices Voids to copy, in the order wanted; may repeat
 * @param n_indices Number of indices
 *
 * @return Catalogue, released with sif_catalogue_free, or NULL on invalid
 * input (an index past the last void, NULL arguments) or a failed allocation.
 */
SIF_NODISCARD sif_catalogue_t* sif_catalogue_select(
  const sif_catalogue_t* catalogue, const uint64_t* indices, uint64_t n_indices);

/**
 * @brief Shifts all centres.
 *
 * @param catalogue Catalogue, Cartesian
 * @param offset Shift in x, y, z
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
int sif_catalogue_translate(sif_catalogue_t* catalogue, const sif_real offset[3]);

/**
 * @brief Converts Cartesian centres to sky coordinates (ra, dec in degrees,
 * redshift), observer at the origin.
 *
 * @param catalogue Catalogue, Cartesian, in Mpc/h
 * @param cosmo Cosmology
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE for a
 * centre beyond the model's reach, SIF_ERR_ALLOC on a failed allocation; the
 * catalogue is unchanged on failure.
 */
SIF_NODISCARD int sif_catalogue_to_sky(
  sif_catalogue_t* catalogue, const sif_cosmology_t* cosmo);

/**
 * @brief Converts sky centres to comoving Cartesian ones in Mpc/h, observer
 * at the origin.
 *
 * @param catalogue Catalogue on the sky
 * @param cosmo Cosmology
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation; the catalogue is unchanged on failure.
 */
SIF_NODISCARD int sif_catalogue_to_cartesian(
  sif_catalogue_t* catalogue, const sif_cosmology_t* cosmo);

/**
 * @brief Adds the footprint columns, set to #SIF_CATALOGUE_FOOTPRINT_UNKNOWN;
 * no-op if present.
 *
 * @param catalogue Catalogue
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_catalogue_reserve_footprint(sif_catalogue_t* catalogue);

/**
 * @brief Adds the radii_errors column, set to
 * #SIF_CATALOGUE_RADII_ERROR_UNKNOWN; no-op if present.
 *
 * @param catalogue Catalogue
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_catalogue_reserve_radii_errors(sif_catalogue_t* catalogue);

/**
 * @defgroup catalogue_meta Metadata
 * @brief Named values of a catalogue, kept by every writer and reader. Keys
 * are identifiers of at most 64 characters, case-insensitive.
 * @{
 */

/** @brief Type of a metadata value: the names of sif_meta_kind_t. */
typedef sif_meta_kind_t sif_catalogue_meta_kind_t;
#define SIF_CATALOGUE_META_MISSING SIF_META_MISSING
#define SIF_CATALOGUE_META_INT     SIF_META_INT
#define SIF_CATALOGUE_META_REAL    SIF_META_REAL
#define SIF_CATALOGUE_META_STRING  SIF_META_STRING

/**
 * @brief Sets an integer value.
 *
 * @param catalogue Catalogue
 * @param key Key
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_catalogue_meta_int_set(
  sif_catalogue_t* catalogue, const char* key, int64_t value);

/**
 * @brief Sets a real value, finite.
 *
 * @param catalogue Catalogue
 * @param key Key
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_catalogue_meta_real_set(
  sif_catalogue_t* catalogue, const char* key, double value);

/**
 * @brief Sets a string value, without newlines or double quotes.
 *
 * @param catalogue Catalogue
 * @param key Key
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_catalogue_meta_string_set(
  sif_catalogue_t* catalogue, const char* key, const char* value);

/**
 * @brief Removes a key.
 *
 * @param catalogue Catalogue
 * @param key Key
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
int sif_catalogue_meta_remove(sif_catalogue_t* catalogue, const char* key);

/**
 * @brief Type of a key's value, or #SIF_CATALOGUE_META_MISSING.
 *
 * @param catalogue Catalogue
 * @param key Key
 */
sif_catalogue_meta_kind_t sif_catalogue_meta_kind(
  const sif_catalogue_t* catalogue, const char* key);

/**
 * @brief Integer value; 0 if missing or of another type.
 *
 * @param catalogue Catalogue
 * @param key Key
 */
int64_t sif_catalogue_meta_int_get(const sif_catalogue_t* catalogue, const char* key);

/**
 * @brief Integer or real value; 0 if missing or a string.
 *
 * @param catalogue Catalogue
 * @param key Key
 */
double sif_catalogue_meta_real_get(const sif_catalogue_t* catalogue, const char* key);

/**
 * @brief String value, owned by the catalogue; NULL if missing or of another
 * type.
 *
 * @param catalogue Catalogue
 * @param key Key
 */
const char* sif_catalogue_meta_string_get(
  const sif_catalogue_t* catalogue, const char* key);

/**
 * @brief Number of keys.
 *
 * @param catalogue Catalogue
 */
uint32_t sif_catalogue_meta_count(const sif_catalogue_t* catalogue);

/**
 * @brief Name of a key, in insertion order, owned by the catalogue; NULL past
 * the end.
 *
 * @param catalogue Catalogue
 * @param index Key index
 */
const char* sif_catalogue_meta_name(const sif_catalogue_t* catalogue, uint32_t index);

/** @} */

#endif /* SIF_STRUCTURES_CATALOGUE_H */
