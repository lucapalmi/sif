/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file meta.h
 * @brief Named values kept with a structure: a catalogue's metadata, a power
 * spectrum's parameters. Keys are identifiers of at most 64 characters,
 * case-insensitive, kept in lower case.
 */

#ifndef SIF_CORE_META_H
#define SIF_CORE_META_H

#include <stdint.h>

/** @brief Type of a named value. */
typedef enum {
  SIF_META_MISSING = 0,
  SIF_META_INT,
  SIF_META_REAL,
  SIF_META_STRING
} sif_meta_kind_t;

/** @brief Named values. Internal: read and written through the owner's API. */
typedef struct {
  struct sif_meta_entry* _entries;
  uint32_t _n;
} sif_meta_t;

#endif /* SIF_CORE_META_H */
