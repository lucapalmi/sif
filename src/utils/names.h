/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file names.h
 * @brief How close two names are, for suggesting the one that was meant.
 * Private.
 */

#ifndef SIF__UTILS_NAMES_H
#define SIF__UTILS_NAMES_H

#include <stddef.h>

/**
 * @brief How many single-character edits -- insertions, deletions,
 * substitutions and swaps of neighbours -- turn @p a into @p b, ignoring case
 * and taking '-' for '_'. Only the first 63 characters count.
 */
size_t sif__name_distance(const char* a, const char* b);

#endif /* SIF__UTILS_NAMES_H */
