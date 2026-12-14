/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * sif_clean(): the files sif leaves behind.
 *
 * Each target is a directory setting and the names sif gives its files there.
 * A name is matched in full, so a user's own file in the same directory is
 * never removed, and a file is removed only when it is a regular file (not a
 * link) unmodified for the given age. The power spectrum cache touches a file
 * on every hit, so its age is the time since last use.
 */
#include "sif/core/clean.h"

#include "sif/core/settings.h"
#include "sif/utils/logger.h"

#include "core/settings_internal.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define TAG "core.clean"

/* Whether s[0, n) are all lowercase hexadecimal digits. */
static bool all_hex(const char* s, size_t n) {
  for (size_t i = 0; i < n; i++)
    if (!isxdigit((unsigned char)s[i]) || isupper((unsigned char)s[i]))
      return false;
  return true;
}

/* A temporary's suffix: ".tmp.<pid>". */
static bool tmp_suffix(const char* s) {
  if (strncmp(s, ".tmp.", 5) != 0 || !s[5])
    return false;
  for (s += 5; *s; s++)
    if (!isdigit((unsigned char)*s))
      return false;
  return true;
}

/* <prefix><n_hex hex digits><ext>, or that followed by ".tmp.<pid>". */
static bool named(
  const char* name, const char* prefix, size_t n_hex, const char* ext) {
  const size_t lp = strlen(prefix), le = strlen(ext);
  if (strncmp(name, prefix, lp) != 0 || strlen(name) < lp + n_hex + le)
    return false;
  name += lp;
  if (!all_hex(name, n_hex) || strncmp(name + n_hex, ext, le) != 0)
    return false;
  name += n_hex + le;
  return !*name || tmp_suffix(name);
}

static bool pk_cache_file(const char* name) {
  return named(name, "", 64, ".npy");
}

static bool scratch_file(const char* name) {
  return named(name, "sif-scratch-", 16, ".bin");
}

static int clean_dir(const char* key, bool (*match)(const char*),
  double max_age_days, uint64_t* n_files, uint64_t* n_bytes) {
  char dir[SIF__SETTING_CAP];
  if (sif__setting_copy(key, dir, sizeof(dir)) != SIF_OK || !*dir)
    return SIF_OK;

  DIR* d = opendir(dir);
  if (!d) {
    if (errno == ENOENT)
      return SIF_OK; /* nothing was ever written there */
    SIF_LOG_ERROR(TAG, "%s (%s): cannot read: %s", dir, key, strerror(errno));
    return SIF_ERR_IO;
  }

  const time_t now = time(NULL);
  int status = SIF_OK;
  char path[4096];
  struct dirent* e;
  while ((e = readdir(d))) {
    if (!match(e->d_name))
      continue;
    if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >=
        (int)sizeof path)
      continue;

    struct stat st;
    if (lstat(path, &st) != 0 || !S_ISREG(st.st_mode))
      continue;
    if (difftime(now, st.st_mtime) < max_age_days * 86400.0)
      continue;

    if (unlink(path) != 0) {
      if (errno != ENOENT) { /* another process got there first */
        SIF_LOG_ERROR(TAG, "%s: cannot remove: %s", path, strerror(errno));
        status = SIF_ERR_IO;
      }
      continue;
    }
    *n_files += 1;
    *n_bytes += (uint64_t)st.st_size;
  }
  closedir(d);
  return status;
}

int sif_clean(
  unsigned targets, double max_age_days, uint64_t* n_files, uint64_t* n_bytes) {
  uint64_t files = 0, bytes = 0;
  if (n_files)
    *n_files = 0;
  if (n_bytes)
    *n_bytes = 0;

  const unsigned known = SIF_CLEAN_PK_CACHE | SIF_CLEAN_SCRATCH;
  if (targets & ~known) {
    SIF_LOG_ERROR(TAG, "targets: 0x%x (expected SIF_CLEAN_* values)", targets);
    return SIF_ERR_INVALID;
  }
  if (max_age_days != max_age_days) {
    SIF_LOG_ERROR(TAG, "max_age_days: nan (expected a number of days)");
    return SIF_ERR_INVALID;
  }
  const int loaded = sif__settings_start();
  if (loaded != SIF_OK)
    return loaded;
  if (max_age_days < 0)
    max_age_days = sif__setting_number("cache_max_age_days");

  int status = SIF_OK, s;
  if (targets & SIF_CLEAN_PK_CACHE) {
    s = clean_dir(
      "pk_cache_directory", pk_cache_file, max_age_days, &files, &bytes);
    status = status != SIF_OK ? status : s;
  }
  if (targets & SIF_CLEAN_SCRATCH) {
    s = clean_dir(
      "scratch_directory", scratch_file, max_age_days, &files, &bytes);
    status = status != SIF_OK ? status : s;
  }

  if (files)
    SIF_LOG_INFO(TAG, "removed %llu file%s, %.1f MiB",
      (unsigned long long)files, files == 1 ? "" : "s",
      (double)bytes / (1024.0 * 1024.0));
  if (n_files)
    *n_files = files;
  if (n_bytes)
    *n_bytes = bytes;
  return status;
}
