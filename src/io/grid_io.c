/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/io/grid_io.h"

#include "internal.h"
#include "sif/utils/crc32.h"
#include "sif/utils/logger.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TAG "io.grid"

/* Wrapped in do/while so an unbraced `if` around one of these cannot swallow
 * the failure path. */
#define CHECK_WRITE(ptr, size, count, stream, msg)                             \
  do {                                                                         \
    if (fwrite((ptr), (size), (count), (stream)) != (count)) {                 \
      SIF_LOG_ERROR(TAG, "failed to write %s", (msg));                     \
      fclose(file);                                                            \
      return SIF_ERR_IO;                                                       \
    }                                                                          \
  } while (0)

#define CHECK_PREAD(fd, dest, bytes, offset, msg, file_ptr)                    \
  do {                                                                         \
    if (sif__io_pread_parallel((fd), (dest), (bytes), (offset)) != SIF_OK) {   \
      SIF_LOG_ERROR(TAG, "parallel read error for %s", (msg));             \
      fclose(file_ptr);                                                        \
      return SIF_ERR_IO;                                                       \
    }                                                                          \
  } while (0)

int sif_grid_write(const char* filepath, const sif_grid_t* grid) {
  if (!filepath || !grid)
    return SIF_ERR_INVALID;

  if (!grid->values || grid->total_cells == 0) {
    SIF_LOG_ERROR(TAG, "grid carries no cell values to write");
    return SIF_ERR_INVALID;
  }

  FILE* file = fopen(filepath, "wb");
  if (!file) {
    SIF_LOG_ERROR(TAG, "could not open %s for writing", filepath);
    return SIF_ERR_IO;
  }

  sif_xgrid_header_t header;
  memset(&header, 0, sizeof(sif_xgrid_header_t));

  strncpy(header.magic, SIF_XGRID_MAGIC, 4);
  header.version = SIF_XGRID_VERSION;
  header.n_cells = grid->n_cells;
  header.is_double = (sizeof(sif_real) == 8) ? 1 : 0;
  header.total_cells = grid->total_cells;
  header.box_length = (double)grid->box_length;
  /* What the cells hold travels with them: weights and density contrast are
   * the same bytes, and a reader cannot tell them apart by looking. */
  header.content = (uint32_t)grid->content;
  header.assignment =
    ((uint32_t)grid->assignment & 0xffu) | ((grid->interlaced ? 1u : 0u) << 8);

  const size_t array_bytes = (size_t)grid->total_cells * sizeof(sif_real);
  header.crc32 = sif_crc32(grid->values, array_bytes);

  CHECK_WRITE(&header, sizeof(sif_xgrid_header_t), 1, file, "header");
  CHECK_WRITE(
    grid->values, sizeof(sif_real), grid->total_cells, file, "cell values");

  /* fwrite() succeeding only means the bytes reached the stdio buffer; a full
   * disk surfaces at the flush inside fclose(). */
  const bool ok = (ferror(file) == 0);
  if (fclose(file) != 0 || !ok) {
    SIF_LOG_ERROR(TAG, "failed to flush %s to disk", filepath);
    return SIF_ERR_IO;
  }

  return SIF_OK;
}

/*
 * Rejects a header this build cannot read into any grid.
 *
 * Both readers need it before trusting a single field: sif_grid_read() sizes
 * an allocation from n_cells, and n_cells^3 cells of a file that is not an
 * xgrid is an arbitrary number of gigabytes.
 */
static int header_validate(
  const sif_xgrid_header_t* header, const char* filepath) {
  if (strncmp(header->magic, SIF_XGRID_MAGIC, 4) != 0) {
    SIF_LOG_ERROR(TAG, "%s is not a valid xgrid binary", filepath);
    return SIF_ERR_IO;
  }

  if (header->version > SIF_XGRID_VERSION) {
    SIF_LOG_ERROR(TAG,
      "%s is version %u, but this build reads up to version %u", filepath,
      header->version, (unsigned)SIF_XGRID_VERSION);
    return SIF_ERR_IO;
  }

  /* The payload is raw sif_real, so a precision mismatch is a
   * reinterpretation rather than a conversion. */
  const uint32_t current_is_double = (sizeof(sif_real) == 8) ? 1u : 0u;
  if (header->is_double != current_is_double) {
    SIF_LOG_ERROR(TAG, "%s is %s, this build is %s", filepath,
      header->is_double ? "FP64" : "FP32", current_is_double ? "FP64" : "FP32");
    return SIF_ERR_IO;
  }

  return SIF_OK;
}

int sif_grid_read_into(sif_grid_t* grid, const char* filepath) {
  if (!filepath || !grid)
    return SIF_ERR_INVALID;

  FILE* file = fopen(filepath, "rb");
  if (!file) {
    SIF_LOG_ERROR(TAG, "%s: cannot open: %s", filepath, strerror(errno));
    return SIF_ERR_IO;
  }

  sif_xgrid_header_t header;
  if (fread(&header, sizeof(sif_xgrid_header_t), 1, file) != 1) {
    SIF_LOG_ERROR(TAG, "failed to read header from %s", filepath);
    fclose(file);
    return SIF_ERR_IO;
  }

  if (header_validate(&header, filepath) != SIF_OK) {
    fclose(file);
    return SIF_ERR_IO;
  }

  /* Both halves of the geometry are compared, not just the cell count: a
   * grid of the right resolution over the wrong box is a different field. The box lengths compare
   * exactly because the writer stored a widened sif_real and any grid built
   * from this file gets the same value back, bit for bit. */
  if (header.n_cells != grid->n_cells ||
      header.box_length != (double)grid->box_length) {
    SIF_LOG_WARNING(TAG,
      "%s does not match the target grid geometry, not loading", filepath);
    fclose(file);
    return SIF_ERR_IO;
  }

  /* Hand the descriptor to the parallel reader. pread() carries its own offset
   * and ignores the stream position, so the header bytes stdio has already
   * buffered are of no consequence. */
  int fd = fileno(file);

  const size_t array_bytes = (size_t)grid->total_cells * sizeof(sif_real);
  const off_t current_offset = sizeof(sif_xgrid_header_t);

  CHECK_PREAD(
    fd, grid->values, array_bytes, current_offset, "cell values", file);

  fclose(file);

  grid->content = (sif_grid_content_t)header.content;
  {
    const uint32_t scheme = header.assignment & 0xffu;
    grid->assignment = scheme <= SIF_ASSIGNMENT_PCS ? (sif_assignment_t)scheme
                                                    : SIF_ASSIGNMENT_UNKNOWN;
    grid->interlaced = (header.assignment >> 8) & 1u;
  }

  /* A version 1 file predates the checksum and carries a zero, which is why
   * the version rather than the value decides whether to check. */
  if (header.version >= 2) {
    const uint32_t got = sif_crc32(grid->values, array_bytes);
    if (got != header.crc32) {
      SIF_LOG_ERROR(TAG, "%s is corrupt: checksum %08x, expected %08x",
        filepath, got, header.crc32);
      return SIF_ERR_IO;
    }
  } else {
    SIF_LOG_WARNING(TAG,
      "%s is a version %u file and carries no checksum; contents cannot be "
      "validated",
      filepath, header.version);
  }

  return SIF_OK;
}

sif_grid_t* sif_grid_read(const char* filepath) {
  if (!filepath)
    return NULL;

  FILE* file = fopen(filepath, "rb");
  if (!file) {
    SIF_LOG_ERROR(TAG, "could not open %s for reading", filepath);
    return NULL;
  }

  sif_xgrid_header_t header;
  if (fread(&header, sizeof(sif_xgrid_header_t), 1, file) != 1) {
    SIF_LOG_ERROR(TAG, "failed to read header from %s", filepath);
    fclose(file);
    return NULL;
  }
  fclose(file); /* the reader below opens it again for the payload */

  /* Validated before anything is sized from it -- see header_validate(). */
  if (header_validate(&header, filepath) != SIF_OK)
    return NULL;

  if (header.n_cells == 0) {
    SIF_LOG_ERROR(TAG, "%s describes an empty grid", filepath);
    return NULL;
  }

  sif_grid_t* grid =
    sif_grid_alloc(header.n_cells, (sif_real)header.box_length);
  if (!grid) {
    SIF_LOG_ERROR(TAG, "OOM allocating grid");
    return NULL;
  }

  if (sif_grid_read_into(grid, filepath) != SIF_OK) {
    sif_grid_free(grid);
    return NULL;
  }

  SIF_LOG_INFO(TAG, "%s: %u^3 grid loaded", filepath, header.n_cells);
  return grid;
}
