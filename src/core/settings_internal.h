/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file settings_internal.h
 * @brief How the library reads its own settings: typed, validated, and with
 * the default coming from the registry in settings.c rather than the call
 * site.
 *
 * Each reader asserts that the key is registered as its kind, and loads the
 * table if it is not loaded (sif__settings_start()). All of them, like the
 * public functions, may be called from any thread, outside parallel regions.
 */

#ifndef SIF__CORE_SETTINGS_INTERNAL_H
#define SIF__CORE_SETTINGS_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>

#include "sif/core/macros.h"

/**
 * @brief A numeric setting. A value that is not a number, or is below the
 * setting's minimum, reads as the default, with a warning naming where the
 * value came from.
 */
double sif__setting_number(const char* key);

/** @brief A flag setting, with the same fallback as sif__setting_number(). */
bool sif__setting_flag(const char* key);

/**
 * @brief A directory setting, created along with any missing parents.
 *
 * Unlike the other readers there is no fallback: a path naming an unset
 * variable, an empty path or one that cannot be created fails, having logged
 * where the value came from, rather than putting data somewhere the user did
 * not say.
 *
 * @param[out] path Receives the expanded path; empty on failure.
 * @param cap Size of @p path; SIF__SETTING_CAP always holds it.
 * @return SIF_OK; SIF_ERR_INVALID for an unusable value; SIF_ERR_IO if the
 * directory cannot be created; or the status of a failed
 * sif__settings_start().
 */
SIF_NODISCARD int sif__setting_directory(
  const char* key, char* path, size_t cap);

/**
 * @brief A registered setting's expanded value, copied into @p out as it is
 * in force, unchecked.
 *
 * @return SIF_OK; SIF_ERR_INVALID if it does not fit in @p cap; or the status
 * of a failed sif__settings_start().
 */
SIF_NODISCARD int sif__setting_copy(const char* key, char* out, size_t cap);

/** @brief Room for any setting's value, its terminator included. */
#define SIF__SETTING_CAP 256

/**
 * @brief Create @p path and every missing component above it, as `mkdir -p`
 * does. Permissions are left to the process umask.
 *
 * @return SIF_OK if the directory exists afterwards; SIF_ERR_INVALID for an
 * empty or over-long path; SIF_ERR_IO, having logged, otherwise.
 */
SIF_NODISCARD int sif__ensure_dir(const char* path);

/**
 * @brief Load the settings table, if it is not loaded: the registry's
 * defaults, the SIF_<KEY> environment variables, and the `config` file in
 * SIF_HOME (else $HOME/.sif). Every accessor calls it, so nothing else has
 * to; from serial code only, the first time.
 *
 * A missing or unreadable file is not an error: the table is then the
 * defaults. A missing one is written here, an unreadable one never. A failed
 * load is not retried until sif__settings_stop().
 *
 * @return SIF_OK; SIF_ERR_INVALID for an over-long SIF_HOME; SIF_ERR_ALLOC.
 */
SIF_NODISCARD int sif__settings_start(void);

/**
 * @brief Write the table back if it changed, creating SIF_HOME, then release
 * it. The next use loads it again.
 */
void sif__settings_stop(void);

#endif /* SIF__CORE_SETTINGS_INTERNAL_H */
