/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file fits_io.h
 * @brief FITS input and output: survey tables, void catalogues and their
 * products, header keywords. Without SIF_FITS_SUPPORT, the writers of products
 * fall back to text files next to the path and the rest fails.
 */

#ifndef SIF_IO_FITS_IO_H
#define SIF_IO_FITS_IO_H

#include "sif/core/macros.h"
#include "sif/io/field_io.h"
#include "sif/measure/profiles.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/field.h"
#include "sif/structures/size_function.h"

#include <stdint.h>
#include <stdio.h>

/**
 * @brief Reads FITS tables, one after another, into a field.
 *
 * @param paths Input files
 * @param n_paths Number of files, at least 1
 * @param hdu Table, by EXTNAME or extension number; NULL for the first table
 * @param columns Column names or cfitsio expressions for each part of the
 * field
 * @param where Row filter, a cfitsio expression; NULL to keep every row
 * @param fraction Fraction of the filtered rows to keep, in (0, 1]
 * @param seed Seed of the subsample; unused if fraction is 1
 *
 * @return Field, released with sif_field_free, or NULL on failure.
 */
SIF_NODISCARD sif_field_t* sif_field_read_fits(const char* const* paths,
  uint32_t n_paths, const char* hdu, const sif_field_columns_t* columns,
  const char* where, double fraction, uint64_t seed);

/**
 * @brief Prints the HDUs and table columns of a FITS file.
 *
 * @param path Input file
 * @param stream Output stream
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a read
 * error, SIF_ERR_UNSUPPORTED without FITS support.
 */
int sif_fits_print_summary(const char* path, FILE* stream);

/**
 * @brief sif_fits_print_summary to stdout.
 *
 * @param path Input file
 *
 * @return As sif_fits_print_summary.
 */
int sif_fits_inspect(const char* path);

/**
 * @defgroup fits_products Catalogues and their products
 * @brief Void catalogue (CATALOGUE), profiles (DENSITY_PROFILES,
 * VELOCITY_PROFILES), size function (SIZE_FUNCTION) and set of size functions
 * (SIZE_FUNCTION_SET) as HDUs of one FITS file. Each writer creates the file if
 * missing and replaces only its own HDU; if the file has one of the same name
 * that sif did not write, or is not FITS, the product goes to a text file next
 * to the path.
 * @{
 */

/**
 * @brief Writes a catalogue to the CATALOGUE table.
 *
 * @param filepath Output file
 * @param catalogue Catalogue
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_catalogue_write_fits(const char* filepath, const sif_catalogue_t* catalogue);

/**
 * @brief Reads a catalogue from the CATALOGUE table.
 *
 * @param filepath Input file
 *
 * @return Catalogue, released with sif_catalogue_free, or NULL on failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_catalogue_read_fits(const char* filepath);

/**
 * @brief Writes profiles to DENSITY_PROFILES and VELOCITY_PROFILES.
 *
 * @param filepath Output file
 * @param dens Density profiles; NULL to leave the table as it is
 * @param vel Velocity profiles; NULL to leave the table as it is
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_profiles_write_fits(const char* filepath,
  const sif_density_profiles_t* dens, const sif_velocity_profiles_t* vel);

/**
 * @brief Profile sets present in a file.
 *
 * @param filepath Input file
 * @param[out] out_has_density Non-zero if densities are present
 * @param[out] out_has_velocity Non-zero if velocities are present
 *
 * @return SIF_OK, or SIF_ERR_IO on a read error.
 */
SIF_NODISCARD int sif_profiles_read_header_fits(
  const char* filepath, int* out_has_density, int* out_has_velocity);

/**
 * @brief Reads profiles.
 *
 * @param filepath Input file
 * @param[out] out_dens Density profiles; NULL to skip
 * @param[out] out_vel Velocity profiles; NULL to skip
 *
 * @return SIF_OK, SIF_ERR_INVALID for a set the file lacks, SIF_ERR_IO on a
 * read error, SIF_ERR_ALLOC on a failed allocation.
 */
SIF_NODISCARD int sif_profiles_read_fits(const char* filepath,
  sif_density_profiles_t** out_dens, sif_velocity_profiles_t** out_vel);

/**
 * @brief Writes a size function to SIZE_FUNCTION.
 *
 * @param filepath Output file
 * @param vsf Size function
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_size_function_write_fits(
  const char* filepath, const sif_size_function_t* vsf);

/**
 * @brief Reads a size function from SIZE_FUNCTION.
 *
 * @param filepath Input file
 *
 * @return Size function, released with sif_size_function_free, or NULL on
 * failure.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_read_fits(
  const char* filepath);

/**
 * @brief Writes a set of size functions to SIZE_FUNCTION_SET.
 *
 * @param filepath Output file, created if missing
 * @param set Set
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_size_function_set_write_fits(
  const char* filepath, const sif_size_function_set_t* set);

/**
 * @brief Reads a set of size functions from SIZE_FUNCTION_SET.
 *
 * @param filepath Input file
 *
 * @return Set, released with sif_size_function_set_free, or NULL on failure.
 */
SIF_NODISCARD sif_size_function_set_t* sif_size_function_set_read_fits(
  const char* filepath);

/** @} */

/**
 * @defgroup fits_keys Header keywords
 * @brief Single header keywords, by name. `hdu` is NULL or "" for the primary
 * header, otherwise an extension number or EXTNAME.
 * @{
 */

/** @brief Type of a keyword value. */
typedef enum {
  /** Missing, or without a value. */
  SIF_FITS_KEY_MISSING = 0,
  SIF_FITS_KEY_INT,
  SIF_FITS_KEY_REAL,
  SIF_FITS_KEY_STRING,
  /** T or F. */
  SIF_FITS_KEY_LOGICAL
} sif_fits_key_kind_t;

/**
 * @brief Type of a keyword.
 *
 * @param path Input file
 * @param hdu HDU; NULL for the primary header
 * @param key Keyword name
 *
 * @return Type, or #SIF_FITS_KEY_MISSING.
 */
sif_fits_key_kind_t sif_fits_key_kind(
  const char* path, const char* hdu, const char* key);

/**
 * @brief Value of a numeric or logical keyword.
 *
 * @param path Input file
 * @param hdu HDU; NULL for the primary header
 * @param key Keyword name
 *
 * @return Value, or 0 if missing or not numeric.
 */
double sif_fits_get_key_real(
  const char* path, const char* hdu, const char* key);

/**
 * @brief Value of a keyword as text; "" if missing.
 *
 * @param path Input file
 * @param hdu HDU; NULL for the primary header
 * @param key Keyword name
 * @param[out] buf Output buffer
 * @param len Size of buf
 */
void sif_fits_get_key_string(
  const char* path, const char* hdu, const char* key, char* buf, size_t len);

/**
 * @brief Writes an integer keyword, replacing any of the same name.
 *
 * @param path File, which must exist
 * @param hdu HDU; NULL for the primary header
 * @param key Keyword name
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error, SIF_ERR_UNSUPPORTED without FITS support.
 */
int sif_fits_set_key_int(
  const char* path, const char* hdu, const char* key, int64_t value);

/**
 * @brief Writes a real keyword, replacing any of the same name.
 *
 * @param path File, which must exist
 * @param hdu HDU; NULL for the primary header
 * @param key Keyword name
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error, SIF_ERR_UNSUPPORTED without FITS support.
 */
int sif_fits_set_key_real(
  const char* path, const char* hdu, const char* key, double value);

/**
 * @brief Writes a string keyword, replacing any of the same name.
 *
 * @param path File, which must exist
 * @param hdu HDU; NULL for the primary header
 * @param key Keyword name
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error, SIF_ERR_UNSUPPORTED without FITS support.
 */
int sif_fits_set_key_string(
  const char* path, const char* hdu, const char* key, const char* value);

/** @} */

#endif /* SIF_IO_FITS_IO_H */
