/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file size_function_io.h
 * @brief Size functions, and sets of them, in text files.
 */

#ifndef SIF_IO_SIZE_FUNCTION_IO_H
#define SIF_IO_SIZE_FUNCTION_IO_H

#include "sif/core/macros.h"
#include "sif/structures/size_function.h"

/**
 * @brief Writes a size function to a text file: the metadata in a commented
 * header, then one row per bin.
 *
 * @param filepath Output file, overwritten if it exists
 * @param vsf Size function
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_size_function_write_ascii(
  const char* filepath, const sif_size_function_t* vsf);

/**
 * @brief Reads a size function from a text file.
 *
 * @param filepath Input file
 *
 * @return Size function, released with sif_size_function_free, or NULL on
 * failure.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_read_ascii(
  const char* filepath);

/**
 * @brief Writes a set of size functions to a text file: the metadata in a
 * commented header, then one row per bin, one size function after the other.
 *
 * @param filepath Output file, overwritten if it exists
 * @param set Set
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_size_function_set_write_ascii(
  const char* filepath, const sif_size_function_set_t* set);

/**
 * @brief Reads a set of size functions from a text file.
 *
 * @param filepath Input file
 *
 * @return Set, released with sif_size_function_set_free, or NULL on failure.
 */
SIF_NODISCARD sif_size_function_set_t* sif_size_function_set_read_ascii(
  const char* filepath);

#endif /* SIF_IO_SIZE_FUNCTION_IO_H */
