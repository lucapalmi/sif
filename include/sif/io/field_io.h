/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file field_io.h
 * @brief Particle fields: the .xfield binary format, ASCII and raw binary
 * input.
 */

#ifndef SIF_IO_FIELD_IO_H
#define SIF_IO_FIELD_IO_H

#include "sif/core/macros.h"
#include "sif/structures/field.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

/** @brief Magic number of an .xfield file. */
#define SIF_XFIELD_MAGIC "XFLD"
/** @brief .xfield format version. */
#define SIF_XFIELD_VERSION 2

/**
 * @brief Header of an .xfield file, 64 bytes.
 */
typedef struct {
  /** #SIF_XFIELD_MAGIC. */
  char magic[4];
  /** #SIF_XFIELD_VERSION. */
  uint32_t version;
  /** Number of particles. */
  uint64_t n_particles;
  /** Box side length. */
  double box_length;
  /** 1 if a weight block follows. */
  uint32_t has_weights;
  /** 1 if vx, vy, vz blocks follow. */
  uint32_t has_velocities;
  /** 1 if written with a 64-bit sif_real. */
  uint32_t is_double;
  /** CRC32 of the payload; 0 in version 1. */
  uint32_t crc32;
  /** Reserved. */
  char padding[24];
} sif_xfield_header_t;

/**
 * @brief Reads an .xfield file.
 *
 * @param filepath Input file
 * @param[out] out_box_length Box side length; NULL to skip
 *
 * @return Field, released with sif_field_free, or NULL on failure.
 */
SIF_NODISCARD sif_field_t* sif_field_read(
  const char* filepath, double* out_box_length);

/**
 * @brief Reads an .xfield file into an existing field.
 *
 * @param field Field, with the file's particle count and reserved arrays
 * @param filepath Input file
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a read
 * error or mismatch.
 */
int sif_field_read_into(sif_field_t* field, const char* filepath);

/**
 * @brief Writes a field to an .xfield file.
 *
 * @param filepath Output file
 * @param field Field, with positions
 * @param box_length Box side length
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_field_write(
  const char* filepath, const sif_field_t* field, double box_length);

/**
 * @brief Named file columns for each part of a field, for
 * sif_field_read_fits and sif_field_read_hdf5. Positions are x, y, z or
 * ra, dec, z; unused entries are NULL.
 */
typedef struct {
  /** Cartesian positions. */
  const char* x;
  const char* y;
  /** Sky coordinates in degrees, in place of x and y. */
  const char* ra;
  const char* dec;
  /** Third position, or redshift; required. */
  const char* z;
  /** Velocities: all three or none. */
  const char* vx;
  const char* vy;
  const char* vz;
  /** Weight; NULL for none. */
  const char* w;
} sif_field_columns_t;

/**
 * @defgroup field_format Column formats
 * @brief Column names of the fmt argument of the ASCII and binary readers:
 * `x y z` (positions), `ra dec z` (sky coordinates, degrees and redshift),
 * `vx vy vz` (velocities), `w` (weight), `*` (skipped column; `*N` skips N
 * bytes in binary files). Separators are optional and case is ignored.
 * @{
 */

/**
 * @brief Reads an ASCII table into an existing field.
 *
 * @param field Field; with n_particles 0 it is sized from the file
 * @param filepath Input file
 * @param fmt Column format, e.g. "x y z * w"
 * @param delimiter Column separator; ' ' for whitespace
 * @param skip_header Number of lines to skip before the data
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation, SIF_ERR_IO on a read error or malformed file.
 */
SIF_NODISCARD int sif_field_read_ascii_into(sif_field_t* field,
  const char* filepath, const char* fmt, char delimiter, uint32_t skip_header);

/**
 * @brief Reads an ASCII table.
 *
 * @param filepath Input file
 * @param fmt Column format, with positions, e.g. "x y z * w"
 * @param delimiter Column separator; ' ' for whitespace
 * @param skip_header Number of lines to skip before the data
 *
 * @return Field, released with sif_field_free, or NULL on failure.
 */
SIF_NODISCARD sif_field_t* sif_field_read_ascii(
  const char* filepath, const char* fmt, char delimiter, uint32_t skip_header);

/**
 * @brief Checks that an ASCII table is well formed, logging each problem.
 *
 * @param filepath Input file
 * @param fmt Column format; NULL for a generic check
 * @param delimiter Column separator; '\0' or ' ' for whitespace
 * @param skip_header Number of lines to skip before the data
 * @param report Stream for a summary; NULL for none
 *
 * @return SIF_OK for a well-formed file, SIF_ERR_IO otherwise,
 * SIF_ERR_INVALID on invalid input.
 */
int sif_field_check_ascii(const char* filepath, const char* fmt, char delimiter,
  uint32_t skip_header, FILE* report);

/**
 * @brief Layout of a binary file: one record per particle (ROWS) or one
 * column after another (BLOCKS).
 */
typedef enum { SIF_BINARY_ROWS = 0x100, SIF_BINARY_BLOCKS } sif_binary_layout_t;

/** @brief Precision of the values of a binary file. */
typedef enum {
  SIF_BINARY_FLOAT32 = 0x200,
  SIF_BINARY_FLOAT64
} sif_binary_precision_t;

/** @brief Byte order of a binary file. */
typedef enum {
  /** This machine's byte order. */
  SIF_BINARY_NATIVE = 0x300,
  SIF_BINARY_LITTLE,
  SIF_BINARY_BIG
} sif_binary_endian_t;

/**
 * @brief Reads a raw binary file into an existing field.
 *
 * @param field Field; with n_particles 0 it is sized from the file
 * @param filepath Input file
 * @param fmt Column format, e.g. ``"x y z *8 w"``
 * @param layout SIF_BINARY_ROWS or SIF_BINARY_BLOCKS
 * @param precision SIF_BINARY_FLOAT32 or SIF_BINARY_FLOAT64
 * @param endian SIF_BINARY_NATIVE, SIF_BINARY_LITTLE or SIF_BINARY_BIG
 * @param header_bytes Number of bytes to skip before the data
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation, SIF_ERR_IO on a read error or a size mismatch.
 */
SIF_NODISCARD int sif_field_read_binary_into(sif_field_t* field,
  const char* filepath, const char* fmt, sif_binary_layout_t layout,
  sif_binary_precision_t precision, sif_binary_endian_t endian,
  uint64_t header_bytes);

/**
 * @brief Reads a raw binary file.
 *
 * @param filepath Input file
 * @param fmt Column format, with positions, e.g. ``"x y z *8 w"``
 * @param layout SIF_BINARY_ROWS or SIF_BINARY_BLOCKS
 * @param precision SIF_BINARY_FLOAT32 or SIF_BINARY_FLOAT64
 * @param endian SIF_BINARY_NATIVE, SIF_BINARY_LITTLE or SIF_BINARY_BIG
 * @param header_bytes Number of bytes to skip before the data
 *
 * @return Field, released with sif_field_free, or NULL on failure.
 */
SIF_NODISCARD sif_field_t* sif_field_read_binary(const char* filepath,
  const char* fmt, sif_binary_layout_t layout, sif_binary_precision_t precision,
  sif_binary_endian_t endian, uint64_t header_bytes);

/** @} */

#endif /* SIF_IO_FIELD_IO_H */
