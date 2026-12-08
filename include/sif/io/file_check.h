/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file file_check.h
 * @brief Full check of a file's integrity and contents.
 */

#ifndef SIF_IO_FILE_CHECK_H
#define SIF_IO_FILE_CHECK_H

#include "sif/core/macros.h"
#include "sif/io/file_info.h"

#include <stdint.h>
#include <stdio.h>

/** @brief How bad a problem is. */
typedef enum {
  /** Readable, with suspicious contents. */
  SIF_FILE_PROBLEM_WARNING,
  /** Not usable. */
  SIF_FILE_PROBLEM_ERROR
} sif_file_severity_t;

/** @brief A problem found by a check. */
typedef struct {
  sif_file_severity_t severity;
  const char* message;
} sif_file_problem_t;

/** @brief Most problems a check keeps; the rest are only counted. */
#define SIF_FILE_CHECK_PROBLEMS_KEPT 100

/** @brief Statistics of a column or array. */
typedef struct {
  /** Values read; 0 if not read. */
  uint64_t n;
  uint64_t n_nonfinite;
  /** Range of the finite values; NaN if none. */
  double min, max;
} sif_file_stats_t;

/** @brief Result of a file check. */
typedef struct {
  /** File description; NULL if unreadable. */
  sif_file_info_t* info;
  /** Column statistics, [table][column]. */
  sif_file_stats_t** column_stats;
  /** Array statistics, in the order of info->arrays. */
  sif_file_stats_t* array_stats;
  /** Content checked against, e.g. "sif catalogue"; "" for none. */
  const char* content;

  uint64_t n_errors;
  uint64_t n_warnings;
  /** The first SIF_FILE_CHECK_PROBLEMS_KEPT problems. */
  uint32_t n_problems;
  sif_file_problem_t* problems;
} sif_file_check_t;

/**
 * @brief Checks a file, reading all of it.
 *
 * @param path File, or base name of a multi-file snapshot
 * @param format File format; SIF_FILE_FORMAT_UNKNOWN to detect it
 *
 * @return Check, released with sif_file_check_free, or NULL on invalid input
 * or a failed allocation.
 */
SIF_NODISCARD sif_file_check_t* sif_file_check(
  const char* path, sif_file_format_t format);

/** @brief Releases a check. Accepts NULL. */
void sif_file_check_free(sif_file_check_t* check);

/**
 * @brief Prints a check.
 *
 * @param check Check
 * @param stream Output stream
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_file_check_print(const sif_file_check_t* check, FILE* stream);

#endif /* SIF_IO_FILE_CHECK_H */
