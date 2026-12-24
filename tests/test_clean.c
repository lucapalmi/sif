/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * sif_clean(): it removes the files sif names, older than the age, from the
 * targets asked for -- and nothing else: not a user's file beside them, not a
 * link, not a fresh entry, not another target's files, not a grid.
 */
#include "sif/core/clean.h"
#include "sif/core/settings.h"
#include "sif/core/system.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include "test_util.h"

static int failures = 0;

#define CHECK(cond, msg, ...)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: " msg "\n", ##__VA_ARGS__);                              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

#define HASH64                                                                 \
  "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

static char pk_dir[512], scratch_dir[512];

static void make(const char* dir, const char* name, double age_days) {
  char p[1024];
  snprintf(p, sizeof p, "%s/%s", dir, name);
  FILE* f = fopen(p, "w");
  fputs("0123456789", f); /* 10 bytes */
  fclose(f);
  struct timeval t[2];
  gettimeofday(&t[0], NULL);
  t[0].tv_sec -= (time_t)(age_days * 86400.0);
  t[1] = t[0];
  utimes(p, t);
}

static int exists(const char* dir, const char* name) {
  char p[1024];
  struct stat st;
  snprintf(p, sizeof p, "%s/%s", dir, name);
  return lstat(p, &st) == 0;
}

static void test_clean(void) {
  printf("clean: own names, old files, asked-for targets\n");

  make(pk_dir, HASH64 ".npy", 40);           /* old entry */
  make(pk_dir, HASH64 ".npy.tmp.4242", 40);  /* old unfinished write */
  make(pk_dir, "1" HASH64 ".npy", 40);       /* 65 digits: not sif's */
  make(pk_dir, "0123ABCD" HASH64 ".npy", 40); /* not sif's */
  make(pk_dir, "fedcba9876543210fedcba9876543210fedcba9876543210fedcba98765432"
               "10.npy",
    1); /* fresh */
  make(pk_dir, "notes.npy", 40);
  make(pk_dir, ".last_clean", 40);
  char target[1024], link[1024];
  snprintf(target, sizeof target, "%s/notes.npy", pk_dir);
  snprintf(link, sizeof link, "%s/" HASH64 "x.npy", pk_dir);
  CHECK(symlink(target, link) == 0, "symlink made");
  make(scratch_dir, "sif-scratch-0123456789abcdef.bin", 40);
  make(scratch_dir, "grid_0123456789abcdef0123456789abcdef.xgrid", 40);

  uint64_t n = 99, bytes = 99;
  CHECK(sif_clean(SIF_CLEAN_PK_CACHE, -1.0, &n, &bytes) == SIF_OK,
    "a clean should succeed");
  CHECK(n == 2 && bytes == 20, "two old pk files should go: %llu, %llu bytes",
    (unsigned long long)n, (unsigned long long)bytes);
  CHECK(!exists(pk_dir, HASH64 ".npy") &&
          !exists(pk_dir, HASH64 ".npy.tmp.4242"),
    "the old entry and its temporary should be gone");
  CHECK(exists(pk_dir, "1" HASH64 ".npy") &&
          exists(pk_dir, "0123ABCD" HASH64 ".npy") &&
          exists(pk_dir, "notes.npy") && exists(pk_dir, ".last_clean"),
    "files sif did not name should stay");
  CHECK(exists(pk_dir,
          "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
          ".npy"),
    "a fresh entry should stay");
  CHECK(exists(scratch_dir, "sif-scratch-0123456789abcdef.bin"),
    "targets not asked for should stay");

  /* Age 0: everything sif named, fresh included. */
  CHECK(sif_clean(SIF_CLEAN_PK_CACHE | SIF_CLEAN_SCRATCH, 0.0, &n, NULL) ==
            SIF_OK &&
          n == 2,
    "age 0 should take the fresh entry and the scratch file: %llu",
    (unsigned long long)n);
  CHECK(exists(scratch_dir, "grid_0123456789abcdef0123456789abcdef.xgrid"),
    "an old grid cache file is not sif_clean()'s to remove");

  CHECK(sif_clean(1u << 7, 0.0, &n, NULL) == SIF_ERR_INVALID,
    "an unknown target should be refused");
  CHECK(sif_clean(SIF_CLEAN_PK_CACHE, 0.0 / 0.0, &n, NULL) == SIF_ERR_INVALID,
    "a nan age should be refused");

  unlink(link);
  printf("  ok\n");
}

static void setup(const char* base, const char* name, char* out,
  size_t size, const char* key) {
  snprintf(out, size, "%s/%s", base, name);
  mkdir(out, 0700);
  if (sif_setting_set(key, out) != SIF_OK)
    printf("  FAIL: cannot point %s at %s\n", key, out);
}

int main(void) {
  uint64_t n;
  CHECK(sif_clean(SIF_CLEAN_PK_CACHE, 0.0, &n, NULL) == SIF_OK,
    "a first clean should load the settings and run");
  sif_system_finalise();

  if (test_configure("warning", false) != 0) {
    return 1;
  }

  char base[] = "test_clean_XXXXXX";
  if (!mkdtemp(base)) {
    printf("FAIL: mkdtemp\n");
    return 1;
  }
  setup(base, "pk", pk_dir, sizeof pk_dir, "pk_cache_directory");
  setup(base, "scratch", scratch_dir, sizeof scratch_dir, "scratch_directory");

  test_clean();

  sif_system_finalise();
  char cmd[600];
  snprintf(cmd, sizeof cmd, "rm -rf '%s'", base);
  if (system(cmd) != 0)
    printf("%s: not removed\n", base);

  printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
    failures == 1 ? "" : "s");
  return failures != 0;
}
