/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file hdf5_io.h
 * @brief HDF5 input and output: void catalogues and their products, particles
 * from any HDF5 file, attributes. Without SIF_HDF5_SUPPORT, writers fall back
 * to text files next to the path and readers return SIF_ERR_UNSUPPORTED. Each
 * writer creates the file if missing and replaces only its own group; if the
 * file has one of the same name that sif did not write, or is not HDF5, the
 * product goes to a text file next to the path.
 */

#ifndef SIF_IO_HDF5_IO_H
#define SIF_IO_HDF5_IO_H

#include "sif/core/macros.h"
#include "sif/io/field_io.h"
#include "sif/measure/profiles.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/power_spectrum.h"
#include "sif/structures/size_function.h"

#include <stddef.h>
#include <stdint.h>

/**
 * @brief Writes a catalogue to /catalogue.
 *
 * @param filepath Output file, created if missing
 * @param catalogue Catalogue
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_catalogue_write_hdf5(const char* filepath, const sif_catalogue_t* catalogue);

/**
 * @brief Reads a catalogue from /catalogue.
 *
 * @param filepath Input file
 *
 * @return Catalogue, released with sif_catalogue_free, or NULL on failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_catalogue_read_hdf5(const char* filepath);

/**
 * @brief Writes profiles to /density_profiles and /velocity_profiles.
 *
 * @param filepath Output file, created if missing
 * @param dens Density profiles; NULL to leave the group as it is
 * @param vel Velocity profiles; NULL to leave the group as it is
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_profiles_write_hdf5(const char* filepath,
  const sif_density_profiles_t* dens, const sif_velocity_profiles_t* vel);

/**
 * @brief Profile sets present in a file.
 *
 * @param filepath Input file
 * @param[out] out_has_density 1 if densities are present; NULL to skip
 * @param[out] out_has_velocity 1 if velocities are present; NULL to skip
 *
 * @return SIF_OK, SIF_ERR_IO on a read error, SIF_ERR_UNSUPPORTED without
 * HDF5 support.
 */
SIF_NODISCARD int sif_profiles_read_header_hdf5(
  const char* filepath, int* out_has_density, int* out_has_velocity);

/**
 * @brief Reads profiles.
 *
 * @param filepath Input file
 * @param[out] out_dens Density profiles; NULL to skip
 * @param[out] out_vel Velocity profiles; NULL to skip
 *
 * @return SIF_OK, SIF_ERR_INVALID for a set the file lacks, SIF_ERR_IO on a
 * read error, SIF_ERR_ALLOC on a failed allocation, SIF_ERR_UNSUPPORTED
 * without HDF5 support. On failure all outputs are NULL.
 */
SIF_NODISCARD int sif_profiles_read_hdf5(const char* filepath,
  sif_density_profiles_t** out_dens, sif_velocity_profiles_t** out_vel);

/**
 * @brief Writes a size function to /size_function.
 *
 * @param filepath Output file, created if missing
 * @param vsf Size function
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_size_function_write_hdf5(
  const char* filepath, const sif_size_function_t* vsf);

/**
 * @brief Reads a size function from /size_function.
 *
 * @param filepath Input file
 *
 * @return Size function, released with sif_size_function_free, or NULL on
 * failure.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_read_hdf5(
  const char* filepath);

/**
 * @brief Writes a set of size functions to /size_function_set.
 *
 * @param filepath Output file, created if missing
 * @param set Set
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_size_function_set_write_hdf5(
  const char* filepath, const sif_size_function_set_t* set);

/**
 * @brief Reads a set of size functions from /size_function_set.
 *
 * @param filepath Input file
 *
 * @return Set, released with sif_size_function_set_free, or NULL on failure.
 */
SIF_NODISCARD sif_size_function_set_t* sif_size_function_set_read_hdf5(
  const char* filepath);

/**
 * @brief Writes a power spectrum to /power_spectrum, its parameters to
 * /power_spectrum/parameters.
 *
 * @param filepath Output file, created if missing
 * @param ps Power spectrum
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_power_spectrum_write_hdf5(
  const char* filepath, const sif_power_spectrum_t* ps);

/**
 * @brief Reads a power spectrum from /power_spectrum.
 *
 * @param filepath Input file
 *
 * @return Power spectrum, released with sif_power_spectrum_free, or NULL on
 * failure.
 */
SIF_NODISCARD sif_power_spectrum_t* sif_power_spectrum_read_hdf5(
  const char* filepath);

/**
 * @brief Reads datasets of HDF5 files, one file after another, into a field.
 *
 * @param paths Input files
 * @param n_paths Number of files, at least 1
 * @param columns Dataset paths for each part of the field;
 * "Group/Dataset[i]" selects column i of a 2D dataset
 * @param length_scale Factor applied to Cartesian positions
 * @param fraction Fraction of the rows to keep, in (0, 1]
 * @param seed Seed of the subsample; unused if fraction is 1
 *
 * @return Field, released with sif_field_free, or NULL on failure.
 */
SIF_NODISCARD sif_field_t* sif_field_read_hdf5(const char* const* paths,
  uint32_t n_paths, const sif_field_columns_t* columns, double length_scale,
  double fraction, uint64_t seed);

/**
 * @defgroup hdf5_attrs Attributes
 * @brief Named scalar attributes of the file (`group` NULL, "" or "/") or of
 * a product's group ("catalogue", "size_function", ...).
 * @{
 */

/** @brief Type of an attribute. */
typedef enum {
  /** Integer. */
  SIF_HDF5_ATTR_INT = 1,
  /** Floating point. */
  SIF_HDF5_ATTR_REAL,
  /** String. */
  SIF_HDF5_ATTR_STRING,
  /** Any other type. */
  SIF_HDF5_ATTR_OTHER
} sif_hdf5_attr_kind_t;

/**
 * @brief Sets an integer attribute.
 *
 * @param filepath File; created if missing when group is the root
 * @param group Group; NULL, "" or "/" for the root
 * @param key Attribute name, not reserved by sif
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_hdf5_set_attr_int(
  const char* filepath, const char* group, const char* key, int64_t value);

/**
 * @brief Sets a real attribute.
 *
 * @param filepath File; created if missing when group is the root
 * @param group Group; NULL, "" or "/" for the root
 * @param key Attribute name, not reserved by sif
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_hdf5_set_attr_real(
  const char* filepath, const char* group, const char* key, double value);

/**
 * @brief Sets a string attribute.
 *
 * @param filepath File; created if missing when group is the root
 * @param group Group; NULL, "" or "/" for the root
 * @param key Attribute name, not reserved by sif
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_hdf5_set_attr_string(
  const char* filepath, const char* group, const char* key, const char* value);

/**
 * @brief Reads an integer attribute.
 *
 * @param filepath Input file
 * @param group Group; NULL, "" or "/" for the root
 * @param key Attribute name
 * @param[out] out Value
 *
 * @return SIF_OK, SIF_ERR_INVALID if missing or of another type, SIF_ERR_IO
 * on a read error, SIF_ERR_UNSUPPORTED without HDF5 support.
 */
SIF_NODISCARD int sif_hdf5_get_attr_int(
  const char* filepath, const char* group, const char* key, int64_t* out);

/**
 * @brief Reads a real or integer attribute.
 *
 * @param filepath Input file
 * @param group Group; NULL, "" or "/" for the root
 * @param key Attribute name
 * @param[out] out Value
 *
 * @return SIF_OK, SIF_ERR_INVALID if missing or of another type, SIF_ERR_IO
 * on a read error, SIF_ERR_UNSUPPORTED without HDF5 support.
 */
SIF_NODISCARD int sif_hdf5_get_attr_real(
  const char* filepath, const char* group, const char* key, double* out);

/**
 * @brief Reads a string attribute.
 *
 * @param filepath Input file
 * @param group Group; NULL, "" or "/" for the root
 * @param key Attribute name
 * @param[out] buf Output buffer
 * @param len Size of buf
 *
 * @return As sif_hdf5_get_attr_int; SIF_ERR_RANGE if truncated.
 */
SIF_NODISCARD int sif_hdf5_get_attr_string(const char* filepath,
  const char* group, const char* key, char* buf, size_t len);

/**
 * @brief Type of an attribute.
 *
 * @param filepath Input file
 * @param group Group; NULL, "" or "/" for the root
 * @param key Attribute name
 * @param[out] out Type
 *
 * @return SIF_OK, SIF_ERR_INVALID if missing, SIF_ERR_IO on a read error,
 * SIF_ERR_UNSUPPORTED without HDF5 support.
 */
SIF_NODISCARD int sif_hdf5_attr_kind(const char* filepath, const char* group,
  const char* key, sif_hdf5_attr_kind_t* out);

/**
 * @brief Number of attributes of a group.
 *
 * @param filepath Input file
 * @param group Group; NULL, "" or "/" for the root
 * @param[out] out Number of attributes
 *
 * @return SIF_OK, SIF_ERR_INVALID for a missing group, SIF_ERR_IO on a read
 * error, SIF_ERR_UNSUPPORTED without HDF5 support.
 */
SIF_NODISCARD int sif_hdf5_attr_count(
  const char* filepath, const char* group, uint32_t* out);

/**
 * @brief Name of an attribute, in alphabetical order.
 *
 * @param filepath Input file
 * @param group Group; NULL, "" or "/" for the root
 * @param index Attribute index, below sif_hdf5_attr_count
 * @param[out] buf Output buffer
 * @param len Size of buf
 *
 * @return As sif_hdf5_get_attr_string.
 */
SIF_NODISCARD int sif_hdf5_attr_name(const char* filepath, const char* group,
  uint32_t index, char* buf, size_t len);

/** @} */

#endif /* SIF_IO_HDF5_IO_H */
