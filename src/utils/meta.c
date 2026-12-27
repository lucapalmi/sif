/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "utils/meta.h"

#include "sif/core/macros.h"
#include "sif/utils/logger.h"
#include "utils/logger_internal.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Keys are case-insensitive and kept in lower case because the file formats
 * they end up in disagree on case: FITS keywords are upper case whatever was
 * written, HDF5 attributes and text headers keep what they are given. One
 * spelling everywhere is what makes a value written to one format come back
 * under the same name from another.
 */

void sif__meta_clear(sif_meta_t* m) {
  if (!m)
    return;
  for (uint32_t i = 0; i < m->_n; i++) {
    free(m->_entries[i].key);
    free(m->_entries[i].text);
  }
  free(m->_entries);
  m->_entries = NULL;
  m->_n = 0;
}

/*
 * Why `key` cannot name a value, or NULL if it can: one reason, the first
 * that applies, written into `why`. The lower-cased key goes into `out`.
 */
static const char* key_problem(const sif__meta_owner_t* owner, const char* key,
  char out[SIF__META_KEY_MAX + 1], char* why, size_t why_cap) {

  if (!key)
    return "key is NULL";
  if (!key[0])
    return "key is empty";

  size_t i = 0;
  for (; key[i]; i++) {
    const unsigned char c = (unsigned char)key[i];
    if (i == SIF__META_KEY_MAX) {
      snprintf(why, why_cap, "key is %zu characters long (at most %d)",
        strlen(key), SIF__META_KEY_MAX);
      return why;
    }
    if (i == 0 && isdigit(c)) {
      snprintf(why, why_cap,
        "key starts with a digit ('%c'); it must start with a letter or '_'",
        c);
      return why;
    }
    if (!(isalnum(c) || c == '_')) {
      if (isprint(c))
        snprintf(why, why_cap,
          "key has '%c' at character %zu (expected letters, digits and '_')",
          c, i + 1);
      else
        snprintf(why, why_cap,
          "key has byte 0x%02x at character %zu (expected letters, digits and "
          "'_')",
          c, i + 1);
      return why;
    }
    out[i] = (char)tolower(c);
  }
  out[i] = '\0';

  if (owner->reserved && owner->reserved(out)) {
    snprintf(why, why_cap, "key is reserved (%s)",
      owner->reserved_doc ? owner->reserved_doc : "used by the file formats");
    return why;
  }
  return NULL;
}

/* The FITS keywords a table header is made of, with or without a column
 * number after them: a key named like one would be read back as structure,
 * or break the header it was written into. */
static const char* const FITS_STRUCTURAL[] = {"simple", "bitpix", "naxis",
  "extend", "xtension", "pcount", "gcount", "tfields", "ttype", "tform",
  "tunit", "tnull", "tscal", "tzero", "tdisp", "tdim", "tbcol", "theap",
  "extname", "extver", "extlevel", "end", "comment", "history", "continue",
  "checksum", "datasum", "blank", "bscale", "bzero", "bunit", "hierarch", NULL};

bool sif__meta_file_reserved(const char* key) {
  if (strcmp(key, "sif_format") == 0 ||
      strcmp(key, "sif_format_version") == 0 || strcmp(key, "siffmt") == 0)
    return true;
  for (const char* const* s = FITS_STRUCTURAL; *s; s++) {
    const size_t len = strlen(*s);
    if (strncmp(key, *s, len) != 0)
      continue;
    const char* rest = key + len;
    while (isdigit((unsigned char)*rest))
      rest++;
    if (!*rest)
      return true;
  }
  return false;
}

bool sif__meta_key_ok(const sif__meta_owner_t* owner, const char* key) {
  char k[SIF__META_KEY_MAX + 1];
  char why[160];
  return key_problem(owner, key, k, why, sizeof why) == NULL;
}

static int find(const sif_meta_t* m, const char* key) {
  if (!m || !key)
    return -1;
  char k[SIF__META_KEY_MAX + 1];
  size_t i = 0;
  for (; key[i] && i < SIF__META_KEY_MAX; i++)
    k[i] = (char)tolower((unsigned char)key[i]);
  k[i] = '\0';
  for (uint32_t e = 0; e < m->_n; e++)
    if (strcmp(m->_entries[e].key, k) == 0)
      return (int)e;
  return -1;
}

/* The entry for a key, new at the end or the one it already has, emptied of
 * any string it held, into *slot. SIF_ERR_INVALID for a key that is refused,
 * SIF_ERR_ALLOC if the table could not grow; logged either way. */
static int slot(sif_meta_t* m, const sif__meta_owner_t* owner, const char* key,
  sif__meta_entry_t** out) {

  if (!m) {
    SIF_LOG_ERROR(owner->tag, "%s: NULL owner", owner->what);
    return SIF_ERR_INVALID;
  }

  char k[SIF__META_KEY_MAX + 1];
  char why[160];
  const char* problem = key_problem(owner, key, k, why, sizeof why);
  if (problem) {
    if (!key)
      SIF_LOG_ERROR(owner->tag, "%s: %s", owner->what, problem);
    else
      SIF_LOG_ERROR(owner->tag, "%s \"%.*s%s\": %s", owner->what,
        SIF__META_KEY_MAX, key, strlen(key) > SIF__META_KEY_MAX ? "..." : "",
        problem);
    return SIF_ERR_INVALID;
  }

  const int at = find(m, k);
  if (at >= 0) {
    sif__meta_entry_t* e = &m->_entries[at];
    free(e->text);
    e->text = NULL;
    *out = e;
    return SIF_OK;
  }

  sif__meta_entry_t* grown = realloc(m->_entries, (m->_n + 1) * sizeof(*grown));
  if (!grown) {
    SIF_LOG_ERROR(owner->tag, "%s \"%s\": cannot grow the table to %u entries",
      owner->what, k, m->_n + 1);
    return SIF_ERR_ALLOC;
  }
  m->_entries = grown;
  sif__meta_entry_t* e = &m->_entries[m->_n];
  memset(e, 0, sizeof *e);
  e->key = strdup(k);
  if (!e->key) {
    SIF_LOG_ERROR(owner->tag, "%s \"%s\": cannot copy the key", owner->what, k);
    return SIF_ERR_ALLOC;
  }
  m->_n++;
  *out = e;
  return SIF_OK;
}

int sif__meta_int_set(
  sif_meta_t* m, const sif__meta_owner_t* owner, const char* key, int64_t v) {
  sif__meta_entry_t* e = NULL;
  const int status = slot(m, owner, key, &e);
  if (status != SIF_OK)
    return status;
  e->kind = SIF_META_INT;
  e->i = v;
  e->d = (double)v;
  return SIF_OK;
}

int sif__meta_real_set(
  sif_meta_t* m, const sif__meta_owner_t* owner, const char* key, double v) {
  if (!isfinite(v)) {
    SIF_LOG_ERROR(owner->tag,
      "%s \"%s\": %g is not finite (the file formats cannot hold it)",
      owner->what, key ? key : "(null)", v);
    return SIF_ERR_INVALID;
  }
  sif__meta_entry_t* e = NULL;
  const int status = slot(m, owner, key, &e);
  if (status != SIF_OK)
    return status;
  e->kind = SIF_META_REAL;
  e->d = v;
  e->i = 0;
  return SIF_OK;
}

int sif__meta_string_set(sif_meta_t* m, const sif__meta_owner_t* owner,
  const char* key, const char* v) {
  if (!v) {
    SIF_LOG_ERROR(owner->tag, "%s \"%s\": NULL", owner->what,
      key ? key : "(null)");
    return SIF_ERR_INVALID;
  }
  const char* bad = strpbrk(v, "\n\r\"");
  if (bad) {
    SIF_LOG_ERROR(owner->tag,
      "%s \"%s\": contains %s at character %zu (the file formats cannot hold "
      "it)",
      owner->what, key ? key : "(null)",
      *bad == '"' ? "a double quote" : "a line break", (size_t)(bad - v) + 1);
    return SIF_ERR_INVALID;
  }
  char* copy = strdup(v);
  if (!copy) {
    SIF_LOG_ERROR(owner->tag, "%s \"%s\": cannot copy %zu characters",
      owner->what, key ? key : "(null)", strlen(v));
    return SIF_ERR_ALLOC;
  }
  sif__meta_entry_t* e = NULL;
  const int status = slot(m, owner, key, &e);
  if (status != SIF_OK) {
    free(copy);
    return status;
  }
  e->kind = SIF_META_STRING;
  e->text = copy;
  return SIF_OK;
}

void sif__meta_remove(sif_meta_t* m, const char* key) {
  const int at = find(m, key);
  if (at < 0)
    return;
  free(m->_entries[at].key);
  free(m->_entries[at].text);
  memmove(&m->_entries[at], &m->_entries[at + 1],
    (m->_n - (uint32_t)at - 1) * sizeof(*m->_entries));
  m->_n--;
}

sif_meta_kind_t sif__meta_kind(const sif_meta_t* m, const char* key) {
  const int at = find(m, key);
  return at < 0 ? SIF_META_MISSING : m->_entries[at].kind;
}

int64_t sif__meta_int_get(const sif_meta_t* m, const char* key) {
  const int at = find(m, key);
  return at >= 0 && m->_entries[at].kind == SIF_META_INT ? m->_entries[at].i
                                                         : 0;
}

double sif__meta_real_get(const sif_meta_t* m, const char* key) {
  const int at = find(m, key);
  if (at < 0)
    return 0.0;
  const sif_meta_kind_t kind = m->_entries[at].kind;
  return kind == SIF_META_INT || kind == SIF_META_REAL ? m->_entries[at].d
                                                       : 0.0;
}

const char* sif__meta_string_get(const sif_meta_t* m, const char* key) {
  const int at = find(m, key);
  return at >= 0 && m->_entries[at].kind == SIF_META_STRING
           ? m->_entries[at].text
           : NULL;
}

uint32_t sif__meta_count(const sif_meta_t* m) {
  return m ? m->_n : 0;
}

const char* sif__meta_name(const sif_meta_t* m, uint32_t index) {
  return m && index < m->_n ? m->_entries[index].key : NULL;
}

const sif__meta_entry_t* sif__meta_entry(const sif_meta_t* m, uint32_t index) {
  return m && index < m->_n ? &m->_entries[index] : NULL;
}

int sif__meta_put(sif_meta_t* m, const sif__meta_owner_t* owner,
  const char* key, const sif__meta_entry_t* e) {
  switch (e->kind) {
  case SIF_META_INT:
    return sif__meta_int_set(m, owner, key, e->i);
  case SIF_META_REAL:
    return sif__meta_real_set(m, owner, key, e->d);
  case SIF_META_STRING:
    return sif__meta_string_set(m, owner, key, e->text);
  case SIF_META_MISSING:
    break;
  }
  return SIF_OK;
}

int sif__meta_copy(
  sif_meta_t* to, const sif__meta_owner_t* owner, const sif_meta_t* from) {
  for (uint32_t i = 0; i < from->_n; i++) {
    const sif__meta_entry_t* e = &from->_entries[i];
    const int status = sif__meta_put(to, owner, e->key, e);
    if (status != SIF_OK)
      return status;
  }
  return SIF_OK;
}
