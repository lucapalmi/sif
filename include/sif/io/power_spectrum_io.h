/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file power_spectrum_io.h
 * @brief Power spectra in text files: sif's own, with their metadata, and
 * tables written by other codes.
 */

#ifndef SIF_IO_POWER_SPECTRUM_IO_H
#define SIF_IO_POWER_SPECTRUM_IO_H

#include "sif/core/macros.h"
#include "sif/structures/power_spectrum.h"

/**
 * @brief Writes a power spectrum to a text file: the metadata in a commented
 * header, then one row per k, with k, one P column per redshift and, for a
 * measurement, the modes and the shot noise.
 *
 * @param filepath Output file, overwritten if it exists
 * @param ps Power spectrum
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_power_spectrum_write_ascii(
  const char* filepath, const sif_power_spectrum_t* ps);

/**
 * @brief Reads a power spectrum from a text file.
 *
 * @param filepath Input file
 * @param fmt Column format, e.g. "* k pk pk": one k, one pk per redshift, '*'
 * for a column not read; NULL to read a file sif wrote, from its header
 * @param units Units of the file; required with @p fmt, and with NULL either
 * SIF_PK_UNITS_UNKNOWN or the header's
 * @param z Redshift of each pk column, with @p fmt; NULL otherwise
 * @param n_z Number of redshifts, the number of pk columns in @p fmt
 *
 * @return Power spectrum, released with sif_power_spectrum_free, or NULL on
 * failure.
 */
SIF_NODISCARD sif_power_spectrum_t* sif_power_spectrum_read_ascii(
  const char* filepath, const char* fmt, sif_pk_units_t units,
  const sif_real* z, uint32_t n_z);

#endif /* SIF_IO_POWER_SPECTRUM_IO_H */
