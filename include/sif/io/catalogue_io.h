/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file catalogue_io.h
 * @brief Plain-text void catalogues.
 */

#ifndef SIF_IO_CATALOGUE_IO_H
#define SIF_IO_CATALOGUE_IO_H

#include "sif/core/macros.h"
#include "sif/structures/catalogue.h"

/**
 * @brief Writes a catalogue to a text file.
 *
 * @param filepath Output file, overwritten if it exists
 * @param catalogue Catalogue
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_catalogue_write_ascii(const char* filepath, const sif_catalogue_t* catalogue);

/**
 * @brief Reads a catalogue from a text file.
 *
 * @param filepath Input file
 * @param fmt Column format, e.g. "* x y z * r"; NULL to read the file's own
 * header
 *
 * @return Catalogue, released with sif_catalogue_free, or NULL on failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_catalogue_read_ascii(
  const char* filepath, const char* fmt);

#endif /* SIF_IO_CATALOGUE_IO_H */
