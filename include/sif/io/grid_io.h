/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file grid_io.h
 * @brief The .xgrid binary grid format.
 */

#ifndef SIF_IO_GRID_IO_H
#define SIF_IO_GRID_IO_H

#include "sif/core/macros.h"
#include "sif/structures/grid.h"

#include <stdint.h>

/** @brief Magic number of an .xgrid file. */
#define SIF_XGRID_MAGIC "XGRD"
/** @brief .xgrid format version. */
#define SIF_XGRID_VERSION 2

/**
 * @brief The 64-byte header of an .xgrid file.
 */
typedef struct {
  /** #SIF_XGRID_MAGIC. */
  char magic[4];
  /** #SIF_XGRID_VERSION. */
  uint32_t version;
  /** Cells per side. */
  uint32_t n_cells;
  /** 1 if written with a 64-bit sif_real. */
  uint32_t is_double;
  /** n_cells^3. */
  uint64_t total_cells;
  /** Box side length. */
  double box_length;
  /** CRC32 of the cell data; 0 in version 1. */
  uint32_t crc32;
  /** Cell content, a #sif_grid_content_t. */
  uint32_t content;
  /** Key of the source field, for the CIC cache; zero if not recorded. */
  uint64_t source_key[2];
  /** Assignment scheme (low byte) and interlacing flag (next byte). */
  uint32_t assignment;
  /** Reserved. */
  char padding[4];
} sif_xgrid_header_t;

/**
 * @brief Reads an .xgrid file.
 *
 * @param filepath Input file
 *
 * @return Grid, released with sif_grid_free, or NULL on failure.
 */
SIF_NODISCARD sif_grid_t* sif_grid_read(const char* filepath);

/**
 * @brief Reads an .xgrid file into an existing grid.
 *
 * @param grid Grid, with the file's geometry
 * @param filepath Input file
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a read
 * error or mismatch.
 */
int sif_grid_read_into(sif_grid_t* grid, const char* filepath);

/**
 * @brief Writes a grid to an .xgrid file.
 *
 * @param filepath Output file
 * @param grid Grid, with cell values
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_grid_write(const char* filepath, const sif_grid_t* grid);

#endif /* SIF_IO_GRID_IO_H */
