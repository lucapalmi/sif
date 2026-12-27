/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file meta.h
 * @brief The store behind sif_meta_t, shared by every structure that keeps
 * named values, so that their key rules and value rules cannot drift apart.
 * Private.
 */

#ifndef SIF__UTILS_META_H
#define SIF__UTILS_META_H

#include "sif/core/meta.h"

#include <stdbool.h>
#include <stdint.h>

/** Longest key. */
#define SIF__META_KEY_MAX 64

/** One named value. */
typedef struct sif_meta_entry {
  /** Lower case, owned. */
  char* key;
  sif_meta_kind_t kind;
  int64_t i;
  /** The value as a double, for a real and for an integer alike. */
  double d;
  /** Owned, for a string; NULL otherwise. */
  char* text;
} sif__meta_entry_t;

/** Who owns a store: for messages, and for the keys it reserves. */
typedef struct {
  /** Logger tag. */
  const char* tag;
  /** What a value is called in messages ("catalogue value", ...). */
  const char* what;
  /** Whether a lower-case key is reserved; NULL for none. */
  bool (*reserved)(const char* key);
  /** Which keys are reserved, for the message. */
  const char* reserved_doc;
} sif__meta_owner_t;

/**
 * @brief Whether a lower-case key is one every file sif writes uses for
 * itself: its own mark, and the FITS structural keywords.
 */
bool sif__meta_file_reserved(const char* key);

/** @brief An empty store. */
static inline sif_meta_t sif__meta_empty(void) {
  sif_meta_t m = {0, 0};
  return m;
}

/** @brief Releases every entry; the store is left empty. */
void sif__meta_clear(sif_meta_t* m);

/** @brief Whether the setters would accept @p key, without logging. */
bool sif__meta_key_ok(const sif__meta_owner_t* owner, const char* key);

/* Setters: SIF_OK, SIF_ERR_INVALID for a refused key or value, SIF_ERR_ALLOC;
 * logged under the owner's tag. */
int sif__meta_int_set(
  sif_meta_t* m, const sif__meta_owner_t* owner, const char* key, int64_t v);
int sif__meta_real_set(
  sif_meta_t* m, const sif__meta_owner_t* owner, const char* key, double v);
int sif__meta_string_set(sif_meta_t* m, const sif__meta_owner_t* owner,
  const char* key, const char* v);

/** @brief Removes a key; SIF_OK whether or not it was there. */
void sif__meta_remove(sif_meta_t* m, const char* key);

sif_meta_kind_t sif__meta_kind(const sif_meta_t* m, const char* key);
int64_t sif__meta_int_get(const sif_meta_t* m, const char* key);
double sif__meta_real_get(const sif_meta_t* m, const char* key);
const char* sif__meta_string_get(const sif_meta_t* m, const char* key);
uint32_t sif__meta_count(const sif_meta_t* m);
const char* sif__meta_name(const sif_meta_t* m, uint32_t index);

/** @brief Entry @p index, in insertion order; NULL past the end. */
const sif__meta_entry_t* sif__meta_entry(const sif_meta_t* m, uint32_t index);

/** @brief Sets a key to the value of an entry. */
int sif__meta_put(sif_meta_t* m, const sif__meta_owner_t* owner,
  const char* key, const sif__meta_entry_t* e);

/** @brief Copies every entry of @p from into @p to. */
int sif__meta_copy(
  sif_meta_t* to, const sif__meta_owner_t* owner, const sif_meta_t* from);

#endif /* SIF__UTILS_META_H */
