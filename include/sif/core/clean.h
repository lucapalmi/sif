/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file clean.h
 * @brief Removal of the files sif leaves on disk: the power spectrum cache
 * and scratch.
 */

#ifndef SIF_CORE_CLEAN_H
#define SIF_CORE_CLEAN_H

#include <stdint.h>

#include "sif/core/macros.h"

/** @brief What sif_clean() removes; combine them with a bitwise or. */
typedef enum {
  /** Power spectra cached by pysif.power, in `pk_cache_directory`. */
  SIF_CLEAN_PK_CACHE = 1u << 0,
  /** Scratch files of save_memory runs, in `scratch_directory`. */
  SIF_CLEAN_SCRATCH = 1u << 1,
} sif_clean_target_t;

/**
 * @brief Remove sif's files not modified for @p max_age_days.
 *
 * Only files named as sif names them are removed, with their unfinished
 * temporaries; nothing else in the directories is touched.
 *
 * @param targets sif_clean_target_t values, combined with a bitwise or.
 * @param max_age_days Age in days; negative for the `cache_max_age_days`
 * setting, 0 for every file.
 * @param[out] n_files Files removed; may be NULL.
 * @param[out] n_bytes Bytes freed; may be NULL.
 * @return SIF_OK; SIF_ERR_INVALID for an unknown target; SIF_ERR_IO if a
 * directory cannot be read or a file removed; SIF_ERR_ALLOC if the settings
 * cannot be loaded.
 */
SIF_NODISCARD int sif_clean(
  unsigned targets, double max_age_days, uint64_t* n_files, uint64_t* n_bytes);

#endif /* SIF_CORE_CLEAN_H */
