/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file file_info.h
 * @brief Format-independent description of a file: metadata, tables and arrays.
 */

#ifndef SIF_IO_FILE_INFO_H
#define SIF_IO_FILE_INFO_H

#include "sif/core/macros.h"

#include <stdint.h>
#include <stdio.h>

/** @brief File formats. */
typedef enum {
  /** Unknown format. */
  SIF_FILE_FORMAT_UNKNOWN = 0,
  SIF_FILE_FORMAT_ASCII,
  SIF_FILE_FORMAT_FITS,
  SIF_FILE_FORMAT_HDF5,
  /** GADGET snapshot, any SnapFormat. */
  SIF_FILE_FORMAT_GADGET,
  SIF_FILE_FORMAT_XFIELD,
  SIF_FILE_FORMAT_XGRID,
  /** Exodus checkpoint. */
  SIF_FILE_FORMAT_CHECKPOINT
} sif_file_format_t;

/**
 * @brief Detects the format of a file from its first bytes.
 *
 * @param path File, or base name of a multi-file snapshot
 *
 * @return Format; SIF_FILE_FORMAT_ASCII for a missing file,
 * SIF_FILE_FORMAT_UNKNOWN for an unknown binary.
 */
sif_file_format_t sif_file_format_detect(const char* path);

/**
 * @brief Name of a format: "ascii", "fits", "hdf5", "gadget", "xfield",
 * "xgrid", "checkpoint" or "unknown".
 *
 * @param format Format
 */
const char* sif_file_format_name(sif_file_format_t format);

/**
 * @brief Format of a name from sif_file_format_name.
 *
 * @param name Name
 * @param[out] out Format
 *
 * @return SIF_OK, or SIF_ERR_INVALID for an unknown name.
 */
SIF_NODISCARD int sif_file_format_parse(
  const char* name, sif_file_format_t* out);

/** @brief Type of a metadata value. */
typedef enum {
  SIF_FILE_META_INT,
  SIF_FILE_META_REAL,
  SIF_FILE_META_STRING
} sif_file_meta_kind_t;

/**
 * @brief Metadata entry, key = value; lists are held as strings.
 */
typedef struct {
  const char* key;
  sif_file_meta_kind_t kind;
  /** Value, in the member #kind selects. */
  int64_t i;
  double r;
  const char* s;
} sif_file_meta_t;

/**
 * @brief Column of a table. #type is "int8" to "int64", "uint8" to "uint64",
 * "float32", "float64", "complex64", "complex128", "bool", "string",
 * "number", "text" or "other".
 */
typedef struct {
  const char* name;
  const char* type;
  /** Values per row. */
  uint64_t width;
  /** Unit, or NULL. */
  const char* unit;
} sif_file_column_t;

/** @brief Table of named columns. */
typedef struct {
  /** Name; "" if the format names none. */
  const char* name;
  uint64_t n_rows;
  uint32_t n_columns;
  sif_file_column_t* columns;
  uint32_t n_meta;
  sif_file_meta_t* meta;
} sif_file_table_t;

/** @brief Largest rank of a described array. */
#define SIF_FILE_ARRAY_MAX_RANK 8

/** @brief Dataset that is not a table column. */
typedef struct {
  const char* name;
  /** As sif_file_column_t::type. */
  const char* type;
  /** Rank; 0 for a scalar. */
  uint32_t rank;
  uint64_t dims[SIF_FILE_ARRAY_MAX_RANK];
  uint32_t n_meta;
  sif_file_meta_t* meta;
} sif_file_array_t;

/**
 * @brief Description of a file. Released with sif_file_info_free.
 */
typedef struct {
  /** Path. */
  const char* path;
  sif_file_format_t format;
  /** Format variant, or "". */
  const char* detail;
  /** Number of files. */
  uint32_t n_files;
  /** Total size in bytes. */
  uint64_t size_bytes;

  uint32_t n_meta;
  sif_file_meta_t* meta;
  uint32_t n_tables;
  sif_file_table_t* tables;
  uint32_t n_arrays;
  sif_file_array_t* arrays;
} sif_file_info_t;

/**
 * @brief Describes a file, reading only its headers.
 *
 * @param path File, or base name of a multi-file snapshot
 * @param format File format; SIF_FILE_FORMAT_UNKNOWN to detect it
 *
 * @return Description, released with sif_file_info_free, or NULL on failure.
 */
SIF_NODISCARD sif_file_info_t* sif_file_info_read(
  const char* path, sif_file_format_t format);

/** @brief Releases a description. Accepts NULL. */
void sif_file_info_free(sif_file_info_t* info);

/**
 * @brief Prints a description.
 *
 * @param info Description
 * @param stream Output stream
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_file_info_print(const sif_file_info_t* info, FILE* stream);

#endif /* SIF_IO_FILE_INFO_H */
